"""
eval/m2_aiml/retrain_check_d8.py
FedShield-CTI - Day 8: Re-run Training & Weight Corruption Check

Addresses:
  "Re-run training if weights were corrupted during merge"

What this does:
  1. Trains FedShieldRGAT from scratch on org_a (or synthetic) for N rounds
  2. Saves checkpoint to results/d8_retrain/
  3. Reloads checkpoint and verifies logits are identical (not corrupted)
  4. Checks state_dict keys match expected post-fix architecture
     (should have 'conv1', 'conv2', 'input_proj', 'residual_proj', 'classifier')
     and NOT have stale keys from the pre-fix BatchNorm era
     ('input_proj.*.norm_layer.running_mean', etc.)
  5. Verifies param count is consistent across save/reload

Run from repo root:
    python eval/m2_aiml/retrain_check_d8.py
    python eval/m2_aiml/retrain_check_d8.py --use-real-graph --rounds 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from model.model import FedShieldRGAT
from model.local_train import train_one_round, evaluate_one_org, ensure_initialized
from torch_geometric.data import HeteroData


OUT_DIR = ROOT / "results" / "d8_retrain"


# ---------------------------------------------------------------------------
# Synthetic graph (same as verify script - mirrors v3 schema)
# ---------------------------------------------------------------------------

def make_synthetic_v3(n_flow: int = 300, flow_dim: int = 46, seed: int = 42) -> HeteroData:
    torch.manual_seed(seed)
    data = HeteroData()
    n_ip, n_svc, n_mitre = 40, 15, 3

    y = torch.zeros(n_flow, dtype=torch.long)
    y[:int(n_flow * 0.39)] = 1
    y = y[torch.randperm(n_flow, generator=torch.Generator().manual_seed(seed))]

    data["ip"].x = torch.randn(n_ip, 2)
    data["flow_session"].x = torch.randn(n_flow, flow_dim)
    data["flow_session"].y = y
    data["service"].x = torch.randn(n_svc, 3)
    data["mitre_technique"].x = torch.zeros(n_mitre, 1)

    def ei(ns, nd, ne):
        return torch.stack([torch.randint(0, ns, (ne,)), torch.randint(0, nd, (ne,))])

    comm = ei(n_ip, n_ip, 80)
    gen = ei(n_ip, n_flow, n_flow)
    uses = ei(n_flow, n_svc, n_flow)

    data["ip", "communicates_with", "ip"].edge_index = comm
    data["ip", "generates", "flow_session"].edge_index = gen
    data["flow_session", "uses", "service"].edge_index = uses
    data["ip", "rev_communicates_with", "ip"].edge_index = comm.flip(0)
    data["flow_session", "rev_generates", "ip"].edge_index = gen.flip(0)
    data["service", "rev_uses", "flow_session"].edge_index = uses.flip(0)

    perm = torch.randperm(n_flow, generator=torch.Generator().manual_seed(seed + 1))
    n_train = int(n_flow * 0.7)
    n_val = int(n_flow * 0.1)
    tm = torch.zeros(n_flow, dtype=torch.bool)
    vm = torch.zeros(n_flow, dtype=torch.bool)
    te = torch.zeros(n_flow, dtype=torch.bool)
    tm[perm[:n_train]] = True
    vm[perm[n_train:n_train + n_val]] = True
    te[perm[n_train + n_val:]] = True
    data["flow_session"].train_mask = tm
    data["flow_session"].val_mask = vm
    data["flow_session"].test_mask = te
    return data


# ---------------------------------------------------------------------------
# Architecture key checks (detects stale pre-fix checkpoint keys)
# ---------------------------------------------------------------------------

STALE_KEY_PATTERNS = [
    "norm_layer.running_mean",   # old BatchNorm in input_proj
    "norm_layer.running_var",
    "norm_layer.num_batches_tracked",
    "flow_proj",                 # old hand-written per-dim projection
    "ip_proj",
    "svc_proj",
]

REQUIRED_KEY_PREFIXES = [
    "input_proj",
    "conv1",
    "conv2",
    "residual_proj",
    "classifier",
]


def check_state_dict_keys(state_dict: dict) -> tuple[bool, list[str], list[str]]:
    """
    Returns (ok, stale_keys_found, missing_prefixes).
    ok=True means architecture is the post-fix version.
    """
    keys = list(state_dict.keys())

    stale = [k for k in keys if any(pat in k for pat in STALE_KEY_PATTERNS)]

    missing_prefixes = [
        pfx for pfx in REQUIRED_KEY_PREFIXES
        if not any(k.startswith(pfx) for k in keys)
    ]

    ok = (not stale) and (not missing_prefixes)
    return ok, stale, missing_prefixes


# ---------------------------------------------------------------------------
# Main training + checkpoint verification
# ---------------------------------------------------------------------------

def retrain_and_verify(
    data: HeteroData,
    rounds: int,
    epochs_per_round: int,
    seed: int,
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"rounds": [], "checks": {}}

    torch.manual_seed(seed)
    model = FedShieldRGAT()
    ensure_initialized(model, data)

    param_count = model.count_parameters()
    results["param_count"] = param_count
    print(f"\n  Model initialized: {model.count_parameters():,} parameters")
    print(f"  Edge types built : {[et[1] for et in model._built_edge_types]}")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)

    print(f"\n  Training {rounds} round(s), {epochs_per_round} epoch(s)/round ...\n")
    for rnd in range(1, rounds + 1):
        t0 = time.time()
        train_res = train_one_round(model, data, optimizer, epochs=epochs_per_round, mu=0.01)
        eval_res = evaluate_one_org(model, data)
        elapsed = time.time() - t0

        row = {
            "round": rnd,
            "train_loss": round(train_res["loss"], 4),
            "train_f1":   round(train_res["f1"], 4),
            "test_f1":    round(eval_res["f1"], 4),
            "test_auc":   round(eval_res["auc_roc"], 4),
            "elapsed_s":  round(elapsed, 2),
        }
        results["rounds"].append(row)
        print(f"  Round {rnd:02d}/{rounds}  "
              f"train_loss={row['train_loss']:.4f}  "
              f"train_f1={row['train_f1']:.4f}  "
              f"test_f1={row['test_f1']:.4f}  "
              f"test_auc={row['test_auc']:.4f}  "
              f"({row['elapsed_s']:.1f}s)")

    # ---- Save checkpoint ------------------------------------------------
    ckpt_path = out_dir / "model_d8_retrain.pt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"\n  Checkpoint saved -> {ckpt_path}")

    # ---- Architecture key check -----------------------------------------
    sd = model.state_dict()
    arch_ok, stale_keys, missing_pfx = check_state_dict_keys(sd)
    results["checks"]["arch_keys_ok"] = arch_ok
    results["checks"]["stale_keys"] = stale_keys
    results["checks"]["missing_prefixes"] = missing_pfx
    if arch_ok:
        print(f"  [ok] State-dict keys: post-fix architecture ({len(sd)} keys, no stale BN keys)")
    else:
        if stale_keys:
            print(f"  [x] State-dict keys: STALE keys found {stale_keys[:3]}")
        if missing_pfx:
            print(f"  [x] State-dict keys: MISSING prefixes {missing_pfx}")

    # ---- Reload and verify logits are identical -------------------------
    logits_before = model(data).detach().clone()
    model2 = FedShieldRGAT()
    ensure_initialized(model2, data)
    sd_loaded = torch.load(ckpt_path, weights_only=True)
    model2.load_state_dict(sd_loaded, strict=True)
    model2.eval()
    with torch.no_grad():
        logits_after = model2(data)

    logits_match = torch.allclose(logits_before, logits_after, atol=1e-5)
    max_diff = (logits_before - logits_after).abs().max().item()
    results["checks"]["checkpoint_reload_ok"] = bool(logits_match)
    results["checks"]["logit_max_diff"] = float(max_diff)

    if logits_match:
        print(f"  [ok] Checkpoint reload: logits identical (max_diff={max_diff:.2e})")
    else:
        print(f"  [x] Checkpoint reload: logits DIFFER (max_diff={max_diff:.2e}) - CORRUPTED")

    # ---- Param count consistency ----------------------------------------
    param_count_reloaded = model2.count_parameters()
    count_ok = param_count == param_count_reloaded
    results["checks"]["param_count_consistent"] = count_ok

    if count_ok:
        print(f"  [ok] Param count consistent: {param_count:,} == {param_count_reloaded:,}")
    else:
        print(f"  [x] Param count MISMATCH: original={param_count:,}  reloaded={param_count_reloaded:,}")

    # ---- Final training metrics summary ----------------------------------
    final = results["rounds"][-1]
    results["final_test_f1"] = final["test_f1"]
    results["final_test_auc"] = final["test_auc"]

    # ---- Write JSON result -----------------------------------------------
    json_path = out_dir / "retrain_check_d8.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results JSON -> {json_path}")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Day 8: re-train and check weights")
    p.add_argument("--use-real-graph", action="store_true")
    p.add_argument("--graph", default="data/graphs/NF-ToN-IoT-v3/org_a.pt")
    p.add_argument("--rounds", type=int, default=3,
                   help="Federated rounds to simulate (default 3 for smoke; use 20 for real run)")
    p.add_argument("--epochs", type=int, default=5,
                   help="Local epochs per round (default 5)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    return p.parse_args()


def main() -> int:
    args = parse_args()

    print()
    print("=" * 70)
    print("  FedShield-CTI | Day 8 - Retrain & Weight Corruption Check")
    print("=" * 70)

    if args.use_real_graph:
        graph_path = ROOT / args.graph
        if not graph_path.exists():
            print(f"[WARN] {graph_path} not found. Using synthetic graph.")
            data = make_synthetic_v3()
            source = "synthetic"
        else:
            data = torch.load(graph_path, weights_only=False)
            source = str(graph_path)
    else:
        data = make_synthetic_v3()
        source = "synthetic (v3 schema, 300 flows, 46 features)"

    print(f"\n  Graph: {source}")
    print(f"  Rounds: {args.rounds}  Epochs/round: {args.epochs}  Seed: {args.seed}")

    results = retrain_and_verify(
        data,
        rounds=args.rounds,
        epochs_per_round=args.epochs,
        seed=args.seed,
        out_dir=args.out_dir,
    )

    all_checks = results["checks"]
    n_pass = sum(1 for v in all_checks.values() if isinstance(v, bool) and v)
    n_fail = sum(1 for v in all_checks.values() if isinstance(v, bool) and not v)

    print()
    print("=" * 70)
    if n_fail == 0:
        print(f"  [OK]  ALL {n_pass} WEIGHT CHECKS PASSED (Day 8 Task 2)")
        print(f"      final_test_f1={results['final_test_f1']:.4f}  "
              f"final_test_auc={results['final_test_auc']:.4f}")
    else:
        print(f"  [FAIL]  {n_fail} CHECK(S) FAILED - possible merge corruption")
        for k, v in all_checks.items():
            if isinstance(v, bool) and not v:
                print(f"      FAILED: {k}")
    print("=" * 70)
    print()

    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())