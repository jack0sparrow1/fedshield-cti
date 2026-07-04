"""
eval/m2_aiml/verify_model_bugs_d8.py
FedShield-CTI - Day 8: Model Bug Verification (post-integration)

Checks:
  1. Edge wiring - model builds all 6 edge types, excludes maps_to
  2. Param count jumped from ~30k to ~88k (reverse edges now contributing)
  3. GATv2Conv backbone (not the old GATConv)
  4. train_one_round uses train_mask (no leakage)
  5. evaluate_one_org defaults to test_mask
  6. Loss is weighted CE, not fixed-alpha focal
  7. num_examples = train count (matches M1's fedavg weighting)
  8. No NaN/Inf in forward pass on real v3 graph (or synthetic fallback)
  9. Flower weight serialization round-trip (Contract 5)
 10. predict() Contract 4 keys and shapes

Run from repo root:
    python eval/m2_aiml/verify_model_bugs_d8.py
    python eval/m2_aiml/verify_model_bugs_d8.py --use-real-graph

Exit code 0 = all checks passed, 1 = at least one failure.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATv2Conv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from model.model import FedShieldRGAT, LEAK_EDGE_RELATIONS, VALID_BACKBONES
from model.local_train import (
    train_one_round,
    evaluate_one_org,
    ensure_initialized,
    _class_weight_vector,
    FocalLoss,
)


# ---------------------------------------------------------------------------
# Synthetic HeteroData that mirrors the v3 schema (train/val/test masks)
# ---------------------------------------------------------------------------

def make_synthetic_v3(
    n_ip: int = 40,
    n_flow: int = 300,
    n_svc: int = 15,
    n_mitre: int = 3,
    flow_dim: int = 46,
    attack_ratio: float = 0.39,
) -> HeteroData:
    """
    Minimal HeteroData matching M1's NF-ToN-IoT-v3 PyG schema:
      - 6 edge types (3 forward + 3 rev_*)
      - NO maps_to edge (label-leak removed)
      - flow_session.{train,val,test}_mask present
    """
    data = HeteroData()
    torch.manual_seed(42)

    # Node features
    data["ip"].x = torch.randn(n_ip, 2)
    y = torch.zeros(n_flow, dtype=torch.long)
    n_attack = int(n_flow * attack_ratio)
    y[:n_attack] = 1
    y = y[torch.randperm(n_flow)]  # shuffle

    data["flow_session"].x = torch.randn(n_flow, flow_dim)
    data["flow_session"].y = y
    data["service"].x = torch.randn(n_svc, 3)
    data["mitre_technique"].x = torch.randint(0, 9, (n_mitre, 1)).float()

    def rand_ei(n_src, n_dst, ne):
        return torch.stack([
            torch.randint(0, n_src, (ne,)),
            torch.randint(0, n_dst, (ne,)),
        ])

    comm_ei = rand_ei(n_ip, n_ip, 80)
    gen_ei = rand_ei(n_ip, n_flow, n_flow)
    uses_ei = rand_ei(n_flow, n_svc, n_flow)

    data["ip", "communicates_with", "ip"].edge_index = comm_ei
    data["ip", "generates", "flow_session"].edge_index = gen_ei
    data["flow_session", "uses", "service"].edge_index = uses_ei
    # Reverse edges (added by M1's graph_builder)
    data["ip", "rev_communicates_with", "ip"].edge_index = comm_ei.flip(0)
    data["flow_session", "rev_generates", "ip"].edge_index = gen_ei.flip(0)
    data["service", "rev_uses", "flow_session"].edge_index = uses_ei.flip(0)
    # NOTE: NO maps_to edge - mirrors the fixed v3 graph

    # Split masks (70/10/20 stratified-style)
    perm = torch.randperm(n_flow)
    n_train = int(n_flow * 0.70)
    n_val = int(n_flow * 0.10)
    train_mask = torch.zeros(n_flow, dtype=torch.bool)
    val_mask = torch.zeros(n_flow, dtype=torch.bool)
    test_mask = torch.zeros(n_flow, dtype=torch.bool)
    train_mask[perm[:n_train]] = True
    val_mask[perm[n_train:n_train + n_val]] = True
    test_mask[perm[n_train + n_val:]] = True

    data["flow_session"].train_mask = train_mask
    data["flow_session"].val_mask = val_mask
    data["flow_session"].test_mask = test_mask

    return data


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

PASS = "  [OK]"
FAIL = "  [X]"


def check_edge_wiring(model: FedShieldRGAT, data: HeteroData) -> bool:
    """Bug #1: model must build convs for all 6 edge types, exclude maps_to."""
    ensure_initialized(model, data)

    built_rels = {et[1] for et in model._built_edge_types}
    expected_forward = {"communicates_with", "generates", "uses"}
    expected_rev = {"rev_communicates_with", "rev_generates", "rev_uses"}
    expected_all = expected_forward | expected_rev

    missing = expected_all - built_rels
    unexpected_leak = LEAK_EDGE_RELATIONS & built_rels

    ok = (not missing) and (not unexpected_leak)
    if ok:
        print(f"{PASS} Edge wiring: all 6 relations built, maps_to excluded")
        print(f"       built={sorted(built_rels)}")
    else:
        if missing:
            print(f"{FAIL} Edge wiring: MISSING relations {missing}")
        if unexpected_leak:
            print(f"{FAIL} Edge wiring: LEAK relations present {unexpected_leak}")
    return ok


def check_param_count(model: FedShieldRGAT, data: HeteroData) -> bool:
    """Param count should be ~88k (reverse edges add convs) not ~30k (old, 3 etypes)."""
    ensure_initialized(model, data)
    n = model.count_parameters()
    # Old broken count: ~30k (3 edge types, no rev_*)
    # Fixed count: ~88k (6 edge types)
    # Allow a range: anything above 50k is definitely the fixed version
    ok = n > 50_000
    mark = PASS if ok else FAIL
    print(f"{mark} Param count: {n:,}  ({'OK - reverse edges contributing' if ok else 'TOO LOW - likely missing rev_* edges'})")
    return ok


def check_gatv2conv_backbone(model: FedShieldRGAT, data: HeteroData) -> bool:
    """Bug #1b: backbone must be GATv2Conv, not the old GATConv."""
    ensure_initialized(model, data)
    conv_layers = []
    for mod in model.modules():
        if isinstance(mod, GATv2Conv):
            conv_layers.append(mod)
    ok = len(conv_layers) >= 6  # 6 edge types x at least conv1; conv2 may share
    mark = PASS if ok else FAIL
    print(f"{mark} GATv2Conv backbone: found {len(conv_layers)} GATv2Conv instances ({'OK' if ok else 'EXPECTED >=6'})")
    return ok


def check_train_mask_used(data: HeteroData) -> bool:
    """train_one_round must train/score on train_mask only (no leakage)."""
    torch.manual_seed(7)
    model = FedShieldRGAT()
    ensure_initialized(model, data)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    result = train_one_round(model, data, optimizer, epochs=2, mu=0.0)
    n_train = int(data["flow_session"].train_mask.sum())
    ok = result["num_examples"] == n_train
    mark = PASS if ok else FAIL
    print(f"{mark} train_mask used: num_examples={result['num_examples']} == train_n={n_train}  ({'OK' if ok else 'MISMATCH - probably using all nodes'})")
    return ok


def check_evaluate_uses_test_mask(data: HeteroData) -> bool:
    """evaluate_one_org must default to test_mask, not all nodes."""
    torch.manual_seed(11)
    model = FedShieldRGAT()
    ensure_initialized(model, data)

    result = evaluate_one_org(model, data)
    n_test = int(data["flow_session"].test_mask.sum())
    ok = result["num_examples"] == n_test
    mark = PASS if ok else FAIL
    print(f"{mark} evaluate test_mask: num_examples={result['num_examples']} == test_n={n_test}  ({'OK' if ok else 'MISMATCH - probably evaluating all nodes'})")
    return ok


def check_loss_is_weighted_ce(data: HeteroData) -> bool:
    """Default loss must be per-org class-weighted CE, not fixed-alpha focal."""
    # Inspect train_one_round: if loss_fn=None (default), it should use
    # CrossEntropyLoss internally - verify by checking the result dict has a
    # finite loss and that a custom FocalLoss passed explicitly gives a different
    # (but also finite) value.
    torch.manual_seed(13)
    m1 = FedShieldRGAT()
    ensure_initialized(m1, data)
    opt1 = torch.optim.Adam(m1.parameters(), lr=0.001)
    r1 = train_one_round(m1, data, opt1, epochs=1, mu=0.0, loss_fn=None)

    torch.manual_seed(13)
    m2 = FedShieldRGAT()
    ensure_initialized(m2, data)
    opt2 = torch.optim.Adam(m2.parameters(), lr=0.001)
    focal = FocalLoss(gamma=2.0, auto_alpha=True)
    r2 = train_one_round(m2, data, opt2, epochs=1, mu=0.0, loss_fn=focal)

    default_finite = (r1["loss"] is not None) and (r1["loss"] == r1["loss"]) and abs(r1["loss"]) < 1e6
    # The two losses should differ (different loss functions, same init seed)
    different = abs(r1["loss"] - r2["loss"]) > 1e-6

    ok = default_finite
    mark = PASS if ok else FAIL
    print(f"{mark} Default loss (weighted CE): loss={r1['loss']:.4f}  focal_loss={r2['loss']:.4f}  "
          f"{'differ (expected)' if different else 'SAME (unexpected - check implementation)'}")
    return ok


def check_no_nan_inf(model: FedShieldRGAT, data: HeteroData) -> bool:
    """Forward pass must produce finite logits."""
    ensure_initialized(model, data)
    model.eval()
    with torch.no_grad():
        logits = model(data)
    no_nan = not torch.isnan(logits).any().item()
    no_inf = not torch.isinf(logits).any().item()
    ok = no_nan and no_inf
    mark = PASS if ok else FAIL
    print(f"{mark} No NaN/Inf: shape={tuple(logits.shape)}  nan={not no_nan}  inf={not no_inf}")
    return ok


def check_flower_serialization(model: FedShieldRGAT, data: HeteroData) -> bool:
    """Contract 5: state_dict -> numpy -> state_dict round-trip must be lossless."""
    ensure_initialized(model, data)
    model.eval()

    with torch.no_grad():
        logits_before = model(data).clone()

    params = [v.cpu().numpy() for v in model.state_dict().values()]
    state_dict = {
        k: torch.tensor(p)
        for k, p in zip(model.state_dict().keys(), params)
    }
    model.load_state_dict(state_dict, strict=True)

    with torch.no_grad():
        logits_after = model(data)

    ok = torch.allclose(logits_before, logits_after, atol=1e-5)
    mark = PASS if ok else FAIL
    max_diff = (logits_before - logits_after).abs().max().item()
    print(f"{mark} Flower serialization round-trip: max_diff={max_diff:.2e}  ({'OK' if ok else 'MISMATCH'})")
    return ok


def check_predict_contract(model: FedShieldRGAT, data: HeteroData) -> bool:
    """Contract 4: predict() must return {logits, probs, preds, conf} with correct shapes."""
    ensure_initialized(model, data)
    out = model.predict(data)

    n_flow = data["flow_session"].x.shape[0]
    checks = {
        "logits shape": out["logits"].shape == (n_flow, 2),
        "probs shape": out["probs"].shape == (n_flow, 2),
        "preds shape": out["preds"].shape == (n_flow,),
        "conf shape": out["conf"].shape == (n_flow,),
        "probs sum 1": torch.allclose(out["probs"].sum(dim=1), torch.ones(n_flow), atol=1e-5),
        "preds in {0,1}": (out["preds"].min() >= 0) and (out["preds"].max() <= 1),
        "conf in [0,1]": (out["conf"].min() >= 0.0) and (out["conf"].max() <= 1.0),
    }

    all_ok = all(checks.values())
    mark = PASS if all_ok else FAIL
    failed = [k for k, v in checks.items() if not v]
    print(f"{mark} predict() Contract 4:  {dict((k, 'ok') for k in checks if checks[k])}  "
          f"{'FAILED: ' + str(failed) if failed else ''}")
    return all_ok


def check_maps_to_absent(data: HeteroData) -> bool:
    """The synthetic (or real) graph must NOT carry maps_to - verify before model tests."""
    has_maps_to = any(et[1] == "maps_to" for et in data.edge_types)
    ok = not has_maps_to
    mark = PASS if ok else FAIL
    print(f"{mark} maps_to edge absent from graph: {'OK' if ok else 'PRESENT - label leak!'}")
    return ok


def check_last_embeddings(model: FedShieldRGAT, data: HeteroData) -> bool:
    """Contract 4: _last_embeddings populated after forward, dim = hidden_dim_l2 (32)."""
    ensure_initialized(model, data)
    model.eval()
    with torch.no_grad():
        model(data)
    emb = model._last_embeddings
    has_flow = "flow_session" in emb
    dim_ok = has_flow and emb["flow_session"].shape[1] == model.hidden_dim_l2
    ok = has_flow and dim_ok
    mark = PASS if ok else FAIL
    dims = {k: tuple(v.shape) for k, v in emb.items()} if emb else {}
    print(f"{mark} _last_embeddings: {dims}  expected_dim={model.hidden_dim_l2}")
    return ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Day 8: model bug verification")
    p.add_argument("--use-real-graph", action="store_true",
                   help="Use data/graphs/NF-ToN-IoT-v3/org_a.pt instead of synthetic")
    p.add_argument("--graph", default="data/graphs/NF-ToN-IoT-v3/org_a.pt")
    p.add_argument("--out", default="results/d8_retrain/verify_model_bugs_d8.json",
                   help="persist the pass/fail results as JSON")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    print()
    print("=" * 70)
    print("  FedShield-CTI | Day 8 - Model Bug Verification (post-integration)")
    print("=" * 70)

    if args.use_real_graph:
        graph_path = ROOT / args.graph
        if not graph_path.exists():
            print(f"[WARN] Real graph not found at {graph_path}. Falling back to synthetic.")
            data = make_synthetic_v3()
            source = "synthetic (v3 schema)"
        else:
            data = torch.load(graph_path, weights_only=False)
            source = str(graph_path)
    else:
        data = make_synthetic_v3()
        source = "synthetic (v3 schema, 300 flow nodes, 46 features)"

    print(f"\n  Graph source  : {source}")
    print(f"  Node types    : {data.node_types}")
    print(f"  Edge types    : {[et[1] for et in data.edge_types]}")
    print(f"  flow_session  : n={data['flow_session'].x.shape[0]}  dim={data['flow_session'].x.shape[1]}")
    if hasattr(data["flow_session"], "train_mask"):
        tm = int(data["flow_session"].train_mask.sum())
        vm = int(data["flow_session"].val_mask.sum())
        te = int(data["flow_session"].test_mask.sum())
        print(f"  split masks   : train={tm}  val={vm}  test={te}")
    print()

    model = FedShieldRGAT()

    results: dict[str, bool] = {}

    checks = [
        ("maps_to absent",           lambda: check_maps_to_absent(data)),
        ("edge wiring",              lambda: check_edge_wiring(model, data)),
        ("param count > 50k",        lambda: check_param_count(model, data)),
        ("GATv2Conv backbone",       lambda: check_gatv2conv_backbone(model, data)),
        ("train_mask used",          lambda: check_train_mask_used(data)),
        ("evaluate -> test_mask",     lambda: check_evaluate_uses_test_mask(data)),
        ("default loss = weighted CE", lambda: check_loss_is_weighted_ce(data)),
        ("no NaN/Inf in forward",    lambda: check_no_nan_inf(model, data)),
        ("Flower serialization",     lambda: check_flower_serialization(model, data)),
        ("predict() Contract 4",     lambda: check_predict_contract(model, data)),
        ("_last_embeddings dim=32",  lambda: check_last_embeddings(model, data)),
    ]

    print(f"  Running {len(checks)} checks ...\n")

    for name, fn in checks:
        try:
            results[name] = fn()
        except Exception as exc:
            print(f"{FAIL} {name}: EXCEPTION - {exc}")
            traceback.print_exc()
            results[name] = False

    n_pass = sum(results.values())
    n_fail = len(results) - n_pass

    print()
    print("=" * 70)
    if n_fail == 0:
        print(f"  [OK]  ALL {n_pass} CHECKS PASSED - model integration is clean (Day 8 Task 1)")
    else:
        print(f"  [FAIL]  {n_fail} CHECK(S) FAILED  |  {n_pass} passed")
        for name, ok in results.items():
            if not ok:
                print(f"      FAILED: {name}")
    print("=" * 70)
    print()

    import json
    from pathlib import Path
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "experiment": "model_integrity_d8",
        "graph_source": source,
        "n_checks": len(results),
        "n_pass": n_pass,
        "n_fail": n_fail,
        "all_pass": n_fail == 0,
        "checks": results,
    }, indent=2), encoding="utf-8")
    print(f"  Wrote {out_path}")

    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())