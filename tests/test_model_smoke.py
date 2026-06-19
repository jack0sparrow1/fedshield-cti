"""
tests/test_model_smoke.py
FedShield-CTI — Smoke test for model.py (Day 4)

Run with:
    python tests/test_model_smoke.py

Does NOT require the actual .pt files. Creates a minimal synthetic HeteroData
that matches M1's NF-ToN-IoT-v2 schema and verifies:
  1. Forward pass produces correct logit shape
  2. predict() returns all 4 required dict keys (Contract 4)
  3. _last_embeddings populated with dim-32 tensors (Contract 4)
  4. state_dict() round-trips cleanly (Contract 5 Flower serialization)
  5. FocalLoss gradients flow (no nan/inf)
  6. train_one_round() returns correct keys (Contract 5)
  7. evaluate_one_org() returns correct keys (Contract 5)
"""

import sys
import torch
import torch.optim as optim
from torch_geometric.data import HeteroData

# Adjust path if running from repo root
sys.path.insert(0, "model")

from model import FedShieldRGAT
from local_train import train_one_round, evaluate_one_org


def make_synthetic_data(
    n_flow: int = 200,
    n_ip: int = 30,
    n_svc: int = 20,
    n_mitre: int = 3,
    flow_dim: int = 38,
) -> HeteroData:
    """Build a minimal HeteroData that mirrors M1's NF-ToN-IoT-v2 schema."""
    data = HeteroData()

    # Node features
    data["ip"].x                    = torch.randn(n_ip, 2)
    data["flow_session"].x          = torch.randn(n_flow, flow_dim)
    data["flow_session"].y          = torch.randint(0, 2, (n_flow,))
    data["service"].x               = torch.randn(n_svc, 3)
    data["mitre_technique"].x       = torch.randn(n_mitre, 1)

    # Edges — random valid indices
    def rnd_edges(n_src, n_dst, n_edges=100):
        return torch.stack([
            torch.randint(0, n_src, (n_edges,)),
            torch.randint(0, n_dst, (n_edges,)),
        ])

    data["ip", "communicates_with", "ip"].edge_index      = rnd_edges(n_ip, n_ip, 50)
    data["ip", "generates", "flow_session"].edge_index    = rnd_edges(n_ip, n_flow, n_flow)
    data["flow_session", "uses", "service"].edge_index    = rnd_edges(n_flow, n_svc, n_flow)
    data["flow_session", "maps_to", "mitre_technique"].edge_index = rnd_edges(n_flow, n_mitre, 80)

    return data


def test_forward_shape():
    data   = make_synthetic_data()
    model  = FedShieldRGAT()
    logits = model(data)
    assert logits.shape == (200, 2), f"Expected [200, 2], got {logits.shape}"
    print(f"  ✓ forward() shape: {logits.shape}")


def test_predict_keys():
    data  = make_synthetic_data()
    model = FedShieldRGAT()
    out   = model.predict(data)
    for key in ("logits", "probs", "preds", "conf"):
        assert key in out, f"Missing key '{key}' in predict() output"
    assert out["probs"].shape  == (200, 2)
    assert out["preds"].shape  == (200,)
    assert out["conf"].shape   == (200,)
    print(f"  ✓ predict() keys: {list(out.keys())}")


def test_last_embeddings():
    data  = make_synthetic_data()
    model = FedShieldRGAT()
    _     = model(data)
    assert "flow_session" in model._last_embeddings
    emb = model._last_embeddings["flow_session"]
    assert emb.shape[1] == 32, f"Expected embedding dim 32, got {emb.shape[1]}"
    print(f"  ✓ _last_embeddings['flow_session'] shape: {emb.shape}")


def test_state_dict_roundtrip():
    """Verify Flower weight serialization contract (Contract 5)."""
    data  = make_synthetic_data()
    model = FedShieldRGAT()
    _     = model(data)   # initialize lazy layers

    # Serialize
    params = [val.cpu().numpy() for val in model.state_dict().values()]

    # Deserialize
    import numpy as np
    state_dict = dict(zip(
        model.state_dict().keys(),
        [torch.tensor(p) for p in params]
    ))
    model.load_state_dict(state_dict, strict=True)
    print(f"  ✓ state_dict round-trip OK ({len(params)} parameter tensors)")


def test_focal_loss_gradients():
    from local_train import FocalLoss
    logits  = torch.randn(50, 2, requires_grad=True)
    targets = torch.randint(0, 2, (50,))
    loss    = FocalLoss()(logits, targets)
    loss.backward()
    assert logits.grad is not None
    assert not torch.isnan(logits.grad).any(), "NaN in focal loss gradient"
    assert not torch.isinf(logits.grad).any(), "Inf in focal loss gradient"
    print(f"  ✓ FocalLoss backward pass clean (loss={loss.item():.4f})")


def test_train_one_round():
    data      = make_synthetic_data()
    model     = FedShieldRGAT()
    _         = model(data)   # lazy init
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
    result    = train_one_round(model, data, optimizer, epochs=2, mu=0.01)
    for key in ("loss", "f1", "num_examples"):
        assert key in result, f"Missing key '{key}' in train_one_round result"
    assert result["num_examples"] == 200
    print(f"  ✓ train_one_round() → loss={result['loss']:.4f}, f1={result['f1']:.4f}, n={result['num_examples']}")


def test_evaluate_one_org():
    data   = make_synthetic_data()
    model  = FedShieldRGAT()
    _      = model(data)
    result = evaluate_one_org(model, data)
    for key in ("f1", "precision", "recall", "auc_roc", "loss", "num_examples"):
        assert key in result, f"Missing key '{key}' in evaluate_one_org result"
    print(f"  ✓ evaluate_one_org() → f1={result['f1']:.4f}, auc={result['auc_roc']:.4f}")


if __name__ == "__main__":
    print("\n=== FedShield-CTI Model Smoke Tests (Day 4) ===\n")
    tests = [
        test_forward_shape,
        test_predict_keys,
        test_last_embeddings,
        test_state_dict_roundtrip,
        test_focal_loss_gradients,
        test_train_one_round,
        test_evaluate_one_org,
    ]
    for t in tests:
        try:
            t()
        except Exception as e:
            print(f"  ✗ {t.__name__} FAILED: {e}")
            sys.exit(1)
    print(f"\n✅ All {len(tests)} tests passed.\n")