# =============================================================================
# FedShield-CTI  |  model/test_model.py
# Member  : M2 · AI/ML
# Day     : 3  (Jun 16 2026)  —  v3: tests for all contract requirements
# Run     : python model/test_model.py
# =============================================================================

import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from model import (
    FedShieldRGAT, FocalLoss,
    FORWARD_EDGE_TYPES, ALL_EDGE_TYPES
)


# =============================================================================
# Dummy HeteroData builder
# Builds graphs matching interface_contracts.md Contract 2 exactly.
# flow_dim param lets us test both NetFlow v2 (38) and v3 (46).
# =============================================================================

def build_dummy_heterodata(
    n_ip:    int = 30,
    n_flow:  int = 80,
    n_svc:   int = 10,
    n_mitre: int = 6,
    flow_dim: int = 46,   # 38 for NF-v2, 46 for NF-v3
) -> HeteroData:
    data = HeteroData()

    data["ip"].x              = torch.abs(torch.randn(n_ip,     2))
    data["flow_session"].x    = torch.abs(torch.randn(n_flow,   flow_dim))
    data["flow_session"].y    = torch.randint(0, 2, (n_flow,),  dtype=torch.long)
    data["service"].x         = torch.abs(torch.randn(n_svc,    3))
    data["mitre_technique"].x = torch.randint(1, 10, (n_mitre, 1), dtype=torch.long)

    def rand_edges(src_n, dst_n, num_edges):
        return torch.stack([
            torch.randint(0, src_n, (num_edges,)),
            torch.randint(0, dst_n, (num_edges,)),
        ])

    data["ip",           "communicates_with", "ip"             ].edge_index = rand_edges(n_ip,   n_ip,    60)
    data["ip",           "generates",         "flow_session"   ].edge_index = rand_edges(n_ip,   n_flow,  n_flow)
    data["flow_session", "uses",              "service"        ].edge_index = rand_edges(n_flow, n_svc,   n_flow)
    data["flow_session", "maps_to",           "mitre_technique"].edge_index = rand_edges(n_flow, n_mitre, int(n_flow * 0.6))

    return data


# =============================================================================
# Tests
# =============================================================================

def test_output_shape(model, data, n_flow):
    model.eval()
    with torch.no_grad():
        logits = model(data)
    assert logits.shape == (n_flow, 2), f"Expected ({n_flow},2) got {logits.shape}"
    print(f"  ✓ Output shape correct                  : {logits.shape}")


def test_no_nan_inf(model, data):
    model.eval()
    with torch.no_grad():
        logits = model(data)
    assert not torch.isnan(logits).any(), "NaN in logits"
    assert not torch.isinf(logits).any(), "Inf in logits"
    print(f"  ✓ No NaN or Inf in logits")


def test_softmax_sums_to_one(model, data, n_flow):
    model.eval()
    with torch.no_grad():
        probs = F.softmax(model(data), dim=1)
    sums = probs.sum(dim=1)
    assert torch.allclose(sums, torch.ones(n_flow), atol=1e-5)
    print(f"  ✓ Softmax probabilities sum to 1.0")


def test_focal_loss(model, data):
    criterion = FocalLoss(gamma=2.0, alpha=0.25)
    model.eval()
    with torch.no_grad():
        logits = model(data)
    loss = criterion(logits, data["flow_session"].y)
    assert not torch.isnan(loss) and not torch.isinf(loss) and loss.item() > 0
    print(f"  ✓ Focal loss computed                   : {loss.item():.6f}")


def test_backward_pass(model, data):
    criterion = FocalLoss(gamma=2.0, alpha=0.25)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
    model.train()
    optimizer.zero_grad()
    loss = criterion(model(data), data["flow_session"].y)
    loss.backward()
    optimizer.step()
    print(f"  ✓ Backward pass + optimizer step        : loss = {loss.item():.6f}")


def test_gradient_flow(model, data):
    """Verifies ALL 7 edge types receive gradients."""
    criterion = FocalLoss(gamma=2.0, alpha=0.25)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    model.train()
    optimizer.zero_grad()
    loss = criterion(model(data), data["flow_session"].y)
    loss.backward()

    grad_norms = {}
    zero_grads = []
    for name, param in model.named_parameters():
        if param.grad is None or param.grad.norm().item() == 0.0:
            zero_grads.append(name)
        else:
            grad_norms[name] = param.grad.norm().item()

    print(f"\n  Gradient norms (first 10):")
    for name, norm in list(grad_norms.items())[:10]:
        bar = "█" * min(int(norm * 15), 25)
        print(f"    {name[-55:]:<55}  {norm:.5f}  {bar}")

    # Check all 7 edge types have gradients in both conv layers
    edge_checks = [
        "ip___communicates_with___ip",
        "ip___generates___flow_session",
        "flow_session___uses___service",
        "flow_session___maps_to___mitre_technique",
        "flow_session___rev_generates___ip",
        "service___rev_uses___flow_session",
        "mitre_technique___rev_maps_to___flow_session",
    ]

    print(f"\n  Edge type gradient check:")
    all_ok = True
    for etype_str in edge_checks:
        has_grad = any(etype_str in name for name in grad_norms)
        mark = "✓" if has_grad else "✗ NO GRAD"
        if not has_grad:
            all_ok = False
        print(f"    {mark}  {etype_str}")

    if zero_grads:
        print(f"\n  ⚠  {len(zero_grads)} params with zero/missing gradients (first 5):")
        for p in zero_grads[:5]:
            print(f"     {p}")
    else:
        print(f"\n  ✓ All {len(grad_norms)} parameters received gradients")

    assert all_ok, "Some edge types still have no gradients"


def test_predict_contract(model, data, n_flow):
    """
    Verifies predict() returns exactly the keys required by Contract 4:
    logits, probs, preds, conf — with correct shapes and value ranges.
    """
    out = model.predict(data)

    # Check all required keys present
    for key in ["logits", "probs", "preds", "conf"]:
        assert key in out, f"Missing key '{key}' in predict() output"

    # Shape checks
    assert out["logits"].shape == (n_flow, 2), f"logits shape wrong: {out['logits'].shape}"
    assert out["probs"].shape  == (n_flow, 2), f"probs shape wrong: {out['probs'].shape}"
    assert out["preds"].shape  == (n_flow,),   f"preds shape wrong: {out['preds'].shape}"
    assert out["conf"].shape   == (n_flow,),   f"conf shape wrong: {out['conf'].shape}"

    # Value checks
    assert torch.allclose(out["probs"].sum(dim=1), torch.ones(n_flow), atol=1e-5), \
        "probs do not sum to 1"
    assert out["preds"].max().item() <= 1 and out["preds"].min().item() >= 0, \
        "preds outside {0, 1}"
    assert out["conf"].min().item() >= 0.0 and out["conf"].max().item() <= 1.0, \
        "conf outside [0, 1]"

    print(f"  ✓ predict() keys correct                : {list(out.keys())}")
    print(f"  ✓ predict() shapes correct              : logits{list(out['logits'].shape)}, "
          f"probs{list(out['probs'].shape)}, preds{list(out['preds'].shape)}, "
          f"conf{list(out['conf'].shape)}")
    print(f"  ✓ predict() values in valid ranges")
    print(f"  ✓ Attack detections in batch            : {out['preds'].sum().item()} / {n_flow}")


def test_last_embeddings_contract(model, data):
    """
    Verifies _last_embeddings is populated after forward() — Contract 4 xAI.
    Must contain all node types with dim = out_dim = 32.
    """
    model.eval()
    with torch.no_grad():
        model(data)

    emb = model._last_embeddings

    assert len(emb) > 0, "_last_embeddings is empty after forward()"

    print(f"  ✓ _last_embeddings populated            : {list(emb.keys())}")
    for ntype, tensor in emb.items():
        assert tensor.shape[1] == model.out_dim, \
            f"{ntype} embedding dim {tensor.shape[1]} != out_dim {model.out_dim}"
        print(f"  ✓ _last_embeddings['{ntype}']  shape: {list(tensor.shape)}")


def test_dynamic_flow_dim():
    """
    Verifies model handles BOTH flow_dim=38 (NF-v2) and flow_dim=46 (NF-v3).
    Uses a FRESH model for each dim — a single model instance supports one dim
    per session (the flow_proj is created on first forward and stays consistent).
    The contract requirement is: the same codebase works for both datasets.
    """
    for flow_dim in [38, 46]:
        fresh_model = FedShieldRGAT(hidden_dim=64, out_dim=32, heads_l1=4, dropout=0.3)
        fresh_model.eval()
        data = build_dummy_heterodata(flow_dim=flow_dim)
        with torch.no_grad():
            logits = fresh_model(data)
        assert logits.shape == (80, 2), \
            f"flow_dim={flow_dim} failed: got {logits.shape}"
        print(f"  ✓ flow_dim={flow_dim} (NF-v{'2' if flow_dim==38 else '3'})  "
              f"→ logits {logits.shape} ✓")


def test_train_eval_mode(model, data):
    model.eval()
    with torch.no_grad():
        o1, o2 = model(data), model(data)
    assert torch.allclose(o1, o2), "eval not deterministic"
    print(f"  ✓ eval mode is deterministic")

    model.train()
    with torch.no_grad():
        o3, o4 = model(data), model(data)
    assert not torch.allclose(o3, o4), "train: dropout not active"
    print(f"  ✓ train mode has active dropout")


def test_parameter_count(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  ✓ Total parameters                      : {total:,}")
    print(f"  ✓ Trainable parameters                  : {trainable:,}")


def test_different_graph_sizes(model):
    """Tests different org sizes — important for federated setting."""
    sizes = [(10, 20, 5, 3), (50, 120, 15, 8), (80, 200, 20, 9)]
    model.eval()
    for n_ip, n_flow, n_svc, n_mitre in sizes:
        data = build_dummy_heterodata(n_ip, n_flow, n_svc, n_mitre)
        with torch.no_grad():
            logits = model(data)
        assert logits.shape == (n_flow, 2)
        print(f"  ✓ ({n_ip:3d} IPs, {n_flow:3d} flows, {n_svc:2d} svcs, "
              f"{n_mitre} mitres) → {logits.shape} ✓")


def test_flower_serialization(model, data):
    """
    Verifies Flower weight serialization round-trip from Contract 4.
    params -> state_dict -> load_state_dict(strict=True)
    Model output must be identical before and after.
    """
    model.eval()
    with torch.no_grad():
        logits_before = model(data)

    # Serialize (as Flower client would)
    params = [val.cpu().numpy() for val in model.state_dict().values()]

    # Deserialize (as Flower client would after receiving global params)
    state_dict = dict(zip(
        model.state_dict().keys(),
        [torch.tensor(p) for p in params]
    ))
    model.load_state_dict(state_dict, strict=True)

    with torch.no_grad():
        logits_after = model(data)

    assert torch.allclose(logits_before, logits_after, atol=1e-5), \
        "Logits changed after Flower serialization round-trip"
    print(f"  ✓ Flower weight serialization round-trip passed")


# =============================================================================
# Main
# =============================================================================

def run_all_tests():
    print()
    print("=" * 66)
    print("  FedShield-CTI  |  model.py Tests  (v3 — all contract checks)")
    print("  M2 · AI/ML  |  Day 3  |  Jun 16 2026")
    print("=" * 66)

    N_FLOW = 80
    model  = FedShieldRGAT(hidden_dim=64, out_dim=32, heads_l1=4, dropout=0.3)

    # Use NF-v3 (dim=46) as default; dynamic dim test covers both
    data = build_dummy_heterodata(n_ip=30, n_flow=N_FLOW, n_svc=10, n_mitre=6, flow_dim=46)

    print(f"\n  Forward edge types : {len(FORWARD_EDGE_TYPES)}")
    print(f"  Total edge types   : {len(ALL_EDGE_TYPES)}  (+ 3 reverse inside model)")
    print(f"  Model config       : hidden={model.hidden_dim}, out={model.out_dim}, "
          f"heads={model.heads_l1}, dropout={model.dropout}")
    print()

    print("── Test 1 : Output shape ────────────────────────────────────────────")
    test_output_shape(model, data, N_FLOW)

    print("\n── Test 2 : No NaN / Inf ────────────────────────────────────────────")
    test_no_nan_inf(model, data)

    print("\n── Test 3 : Softmax sums to 1 ───────────────────────────────────────")
    test_softmax_sums_to_one(model, data, N_FLOW)

    print("\n── Test 4 : Focal loss ──────────────────────────────────────────────")
    test_focal_loss(model, data)

    print("\n── Test 5 : Backward pass ───────────────────────────────────────────")
    test_backward_pass(model, data)

    print("\n── Test 6 : Gradient flow  ◄ all 7 edge types ───────────────────────")
    test_gradient_flow(model, data)

    print("\n── Test 7 : predict() — Contract 4 ─────────────────────────────────")
    test_predict_contract(model, data, N_FLOW)

    print("\n── Test 8 : _last_embeddings — Contract 4 xAI ───────────────────────")
    test_last_embeddings_contract(model, data)

    print("\n── Test 9 : Dynamic flow_dim  ◄ 38 and 46 ──────────────────────────")
    test_dynamic_flow_dim()

    print("\n── Test 10: Train / Eval mode ───────────────────────────────────────")
    test_train_eval_mode(model, data)

    print("\n── Test 11: Parameter count ─────────────────────────────────────────")
    test_parameter_count(model)

    print("\n── Test 12: Different graph sizes (federated orgs) ──────────────────")
    test_different_graph_sizes(model)

    print("\n── Test 13: Flower serialization round-trip — Contract 4 ────────────")
    test_flower_serialization(model, data)

    print()
    print("=" * 66)
    print("  ✓  ALL 13 TESTS PASSED — model.py v3 ready for Day 4")
    print("=" * 66)
    print()


if __name__ == "__main__":
    run_all_tests()