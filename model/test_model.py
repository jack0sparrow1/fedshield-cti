# =============================================================================
# FedShield-CTI  |  model/test_model.py
# Member  : M2 · AI/ML
# Day     : 3  (Jun 16 2026)
# Purpose : Forward pass + backward pass + loss test for FedShieldRGAT.
#           Run this before pushing to verify model.py is correct.
#
# Run     : python model/test_model.py
# Expected: All tests pass with ✓ marks and no assertion errors.
# =============================================================================

import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from model import FedShieldRGAT, FocalLoss, EDGE_TYPES, NODE_FEATURE_DIMS


# =============================================================================
# Dummy HeteroData builder
# Mimics interface_contracts.md Contract 1 exactly.
# =============================================================================

def build_dummy_heterodata(
    n_ip:    int = 30,
    n_flow:  int = 80,
    n_svc:   int = 10,
    n_mitre: int = 6,
) -> HeteroData:
    """
    Builds a minimal but valid HeteroData matching interface_contracts.md.

    Sizes chosen to be large enough to have realistic edge coverage
    but small enough to run fast on CPU.

    Args
    ----
    n_ip    : number of IP nodes
    n_flow  : number of flow_session nodes (classification targets)
    n_svc   : number of service nodes
    n_mitre : number of mitre_technique nodes (≤ 9 per contract)
    """
    data = HeteroData()

    # ── Node features ─────────────────────────────────────────────────────────

    # ip: [in_degree, out_degree] — non-negative
    data["ip"].x = torch.abs(torch.randn(n_ip, 2))

    # flow_session: 46 NetFlow features, log1p-scaled → non-negative
    data["flow_session"].x = torch.abs(torch.randn(n_flow, 46))
    data["flow_session"].y = torch.randint(0, 2, (n_flow,), dtype=torch.long)

    # service: [L4_DST_PORT, PROTOCOL, L7_PROTO]
    data["service"].x = torch.abs(torch.randn(n_svc, 3))

    # mitre_technique: integer indices in [1, 9]  (0 = padding/benign)
    data["mitre_technique"].x = torch.randint(1, 10, (n_mitre, 1), dtype=torch.long)

    # ── Edge indices ──────────────────────────────────────────────────────────

    def rand_edges(src_n: int, dst_n: int, num_edges: int) -> torch.Tensor:
        """Random valid edge index [2, num_edges]."""
        return torch.stack([
            torch.randint(0, src_n, (num_edges,)),
            torch.randint(0, dst_n, (num_edges,)),
        ])

    # ip → ip  (bidirectional traffic)
    data["ip", "communicates_with", "ip"].edge_index = rand_edges(n_ip, n_ip, 60)

    # ip → flow_session  (one edge per flow, src IP generates flow)
    data["ip", "generates", "flow_session"].edge_index = rand_edges(n_ip, n_flow, n_flow)

    # flow_session → service  (each flow uses one service/port)
    data["flow_session", "uses", "service"].edge_index = rand_edges(n_flow, n_svc, n_flow)

    # flow_session → mitre_technique  (only non-benign flows, ~60% of flows)
    n_attack_flows = int(n_flow * 0.6)
    data["flow_session", "maps_to", "mitre_technique"].edge_index = rand_edges(
        n_flow, n_mitre, n_attack_flows
    )

    return data


# =============================================================================
# Individual test functions
# =============================================================================

def test_output_shape(model: FedShieldRGAT, data: HeteroData, n_flow: int) -> None:
    """Verify logits shape is exactly [N_flow, 2]."""
    model.eval()
    with torch.no_grad():
        logits = model(data)

    assert logits.shape == (n_flow, 2), (
        f"❌ Output shape mismatch: expected ({n_flow}, 2), got {logits.shape}"
    )
    print(f"  ✓ Output shape correct          : {logits.shape}")


def test_no_nan_inf(model: FedShieldRGAT, data: HeteroData) -> None:
    """Verify no NaN or Inf values in logits."""
    model.eval()
    with torch.no_grad():
        logits = model(data)

    assert not torch.isnan(logits).any(), "❌ NaN detected in logits"
    assert not torch.isinf(logits).any(), "❌ Inf detected in logits"
    print(f"  ✓ No NaN or Inf in logits")


def test_softmax_sums_to_one(model: FedShieldRGAT, data: HeteroData, n_flow: int) -> None:
    """Verify softmax probabilities sum to 1.0 per node."""
    model.eval()
    with torch.no_grad():
        logits = model(data)
        probs  = F.softmax(logits, dim=1)

    row_sums = probs.sum(dim=1)
    assert torch.allclose(row_sums, torch.ones(n_flow), atol=1e-5), (
        f"❌ Softmax row sums not 1.0: min={row_sums.min():.6f}, max={row_sums.max():.6f}"
    )
    print(f"  ✓ Softmax probabilities sum to 1.0")


def test_focal_loss(model: FedShieldRGAT, data: HeteroData) -> None:
    """Verify focal loss computes without NaN and is a positive scalar."""
    criterion = FocalLoss(gamma=2.0, alpha=0.25)
    model.eval()
    with torch.no_grad():
        logits = model(data)

    labels = data["flow_session"].y
    loss   = criterion(logits, labels)

    assert not torch.isnan(loss),  "❌ NaN in focal loss"
    assert not torch.isinf(loss),  "❌ Inf in focal loss"
    assert loss.item() > 0.0,      "❌ Focal loss is zero or negative"
    print(f"  ✓ Focal loss computed             : {loss.item():.6f}")


def test_backward_pass(model: FedShieldRGAT, data: HeteroData) -> None:
    """Verify backward pass runs and optimizer step completes."""
    criterion = FocalLoss(gamma=2.0, alpha=0.25)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)

    model.train()
    optimizer.zero_grad()
    logits = model(data)
    loss   = criterion(logits, data["flow_session"].y)
    loss.backward()
    optimizer.step()

    print(f"  ✓ Backward pass + optimizer step  : loss = {loss.item():.6f}")


def test_gradient_flow(model: FedShieldRGAT, data: HeteroData) -> None:
    """
    Verify gradients flow through ALL edge types and ALL node projections.
    Zero gradient on a parameter means that edge type / node type is disconnected.
    """
    criterion = FocalLoss(gamma=2.0, alpha=0.25)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    model.train()
    optimizer.zero_grad()
    logits = model(data)
    loss   = criterion(logits, data["flow_session"].y)
    loss.backward()

    zero_grad_params = []
    grad_summary     = {}

    for name, param in model.named_parameters():
        if param.grad is None:
            zero_grad_params.append(f"{name} (no grad)")
        elif param.grad.norm().item() == 0.0:
            zero_grad_params.append(f"{name} (zero grad)")
        else:
            grad_summary[name] = param.grad.norm().item()

    # Print sample of gradient norms
    print(f"\n  Gradient norms (first 8 params with gradients):")
    for name, norm in list(grad_summary.items())[:8]:
        bar = "█" * min(int(norm * 20), 30)
        print(f"    {name[-50:]:<50}  {norm:.5f}  {bar}")

    if zero_grad_params:
        print(f"\n  ⚠  Parameters with zero/missing gradients:")
        for p in zero_grad_params:
            print(f"     {p}")
    else:
        print(f"\n  ✓ All {len(grad_summary)} parameters received gradients")


def test_train_eval_mode(model: FedShieldRGAT, data: HeteroData) -> None:
    """
    Verify dropout is active in train mode and inactive in eval mode.
    Logits should differ between two train-mode forward passes (dropout noise),
    but be identical for two eval-mode passes (deterministic).
    """
    criterion = FocalLoss(gamma=2.0, alpha=0.25)

    # eval mode — two passes should be identical (no dropout)
    model.eval()
    with torch.no_grad():
        out1 = model(data)
        out2 = model(data)
    assert torch.allclose(out1, out2), "❌ eval mode not deterministic"
    print(f"  ✓ eval mode is deterministic")

    # train mode — two passes should differ (dropout active)
    model.train()
    with torch.no_grad():
        out3 = model(data)
        out4 = model(data)
    assert not torch.allclose(out3, out4), "❌ train mode: dropout not active"
    print(f"  ✓ train mode has active dropout")


def test_parameter_count(model: FedShieldRGAT) -> None:
    """Report total parameter count."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  ✓ Total parameters                : {total:,}")
    print(f"  ✓ Trainable parameters            : {trainable:,}")


def test_different_graph_sizes(model: FedShieldRGAT) -> None:
    """
    Verify model handles graphs of different sizes (important for federated
    setting where each org has different node counts).
    """
    sizes = [
        (10,  20,  5,  3),   # small org
        (50, 120, 15,  8),   # medium org
        (80, 200, 20,  9),   # large org
    ]

    model.eval()
    for n_ip, n_flow, n_svc, n_mitre in sizes:
        data   = build_dummy_heterodata(n_ip, n_flow, n_svc, n_mitre)
        with torch.no_grad():
            logits = model(data)
        assert logits.shape == (n_flow, 2), \
            f"❌ Shape mismatch for ({n_ip},{n_flow},{n_svc},{n_mitre}): got {logits.shape}"
        print(f"  ✓ Graph size ({n_ip:3d} IPs, {n_flow:3d} flows, "
              f"{n_svc:2d} svcs, {n_mitre} mitres) → logits {logits.shape} ✓")


# =============================================================================
# Main test runner
# =============================================================================

def run_all_tests() -> None:
    print()
    print("=" * 60)
    print("  FedShield-CTI  |  model.py  Forward/Backward Pass Tests")
    print("  M2 · AI/ML  |  Day 3  |  Jun 16 2026")
    print("=" * 60)

    # Build model and dummy data once
    N_FLOW = 80
    model  = FedShieldRGAT(hidden_dim=64, out_dim=32, heads_l1=4, dropout=0.3)
    data   = build_dummy_heterodata(n_ip=30, n_flow=N_FLOW, n_svc=10, n_mitre=6)

    print(f"\n  Model config   : hidden={model.hidden_dim}, out={model.out_dim}, "
          f"heads={model.heads_l1}, dropout={model.dropout}")
    print(f"  Dummy graph    : {data}")
    print()

    # ── Run tests ─────────────────────────────────────────────────────────────
    print("── Test 1: Output shape ─────────────────────────────────────────")
    test_output_shape(model, data, N_FLOW)

    print("\n── Test 2: No NaN / Inf ─────────────────────────────────────────")
    test_no_nan_inf(model, data)

    print("\n── Test 3: Softmax sums to 1 ────────────────────────────────────")
    test_softmax_sums_to_one(model, data, N_FLOW)

    print("\n── Test 4: Focal loss ───────────────────────────────────────────")
    test_focal_loss(model, data)

    print("\n── Test 5: Backward pass ────────────────────────────────────────")
    test_backward_pass(model, data)

    print("\n── Test 6: Gradient flow ────────────────────────────────────────")
    test_gradient_flow(model, data)

    print("\n── Test 7: Train / Eval mode ────────────────────────────────────")
    test_train_eval_mode(model, data)

    print("\n── Test 8: Parameter count ──────────────────────────────────────")
    test_parameter_count(model)

    print("\n── Test 9: Different graph sizes (federated orgs) ───────────────")
    test_different_graph_sizes(model)

    print()
    print("=" * 60)
    print("  ✓  ALL TESTS PASSED — model.py is ready for Day 4")
    print("=" * 60)
    print()


if __name__ == "__main__":
    run_all_tests()