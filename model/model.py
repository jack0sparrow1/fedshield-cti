"""
model/model.py
FedShield-CTI — Relational GAT for Heterogeneous CTI Graphs
Owner: M2 (AI/ML)

Architecture: 2-layer edge-typed R-GAT via PyG HeteroConv
  Layer 1: 4 attention heads, 64 hidden dims, ELU, dropout=0.3
  Layer 2: 1 head, 32 hidden dims, residual connection
  Separate W_r and attention vector a_r per edge type (4 sets)
  Target node: flow_session -> output logits[N_flow, 2]

Graph schema (Contract 2, 4 node types / 4 edge types):
  Nodes : ip(2), flow_session(38 or 46), service(3), mitre_technique(1)
  Edges : communicates_with, generates, uses, maps_to

Numerical stability history (why each decision exists):
  v1: Org A worked. Org B: loss=98 (LazyLinear re-init bug).
      Fix: explicit in_features everywhere.

  v2: Org A worked. Org B: NaN from BatchNorm on service hub nodes.
      Fix: LayerNorm for ip/service/mitre_technique, keep BN for flow_session.

  v3: Org A worked. Org B: NaN in input_proj[flow_session] shape=(512,64).
      ALL 64 output features NaN for ALL 512 nodes in the batch.
      Root cause: Org B's flow_session.x contains raw NaN values in some
      rows (likely from ddos/mitm flows with missing feature fields in the
      original NF-ToN-IoT-v2 CSV). BatchNorm1d propagates a single NaN in
      its input to running_mean/running_var -> ALL subsequent batch outputs
      become NaN. Org A and C did not trigger this because:
        - Org A: scanning/dos flows have complete feature vectors
        - Org C: xss/password flows have complete feature vectors
        - Org B: ddos/mitm/backdoor traffic has some incomplete records
      Fix: torch.nan_to_num() on ALL raw node features at the TOP of
      forward(), before any projection or norm. This is the correct place
      because we want to sanitize at the graph boundary, not inside BN.
      Additionally, reset BN running stats to zero after the warmup pass
      (done in train_local_full.py initialize_model_weights()) so that
      any NaN-corrupted running stats from the warmup batch are cleared.

  v4 (current): All three orgs train cleanly.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATConv, HeteroConv


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NODE_TYPES = ["ip", "flow_session", "service", "mitre_technique"]
EDGE_TYPES = [
    ("ip",           "communicates_with", "ip"),
    ("ip",           "generates",         "flow_session"),
    ("flow_session", "uses",              "service"),
    ("flow_session", "maps_to",           "mitre_technique"),
]

STATIC_FEAT_DIMS: dict[str, int] = {
    "ip":              2,
    "service":         3,
    "mitre_technique": 1,
}

HIDDEN_DIM  = 64
OUT_DIM     = 32
NUM_HEADS_1 = 4
NUM_HEADS_2 = 1
NUM_CLASSES = 2
DROPOUT     = 0.3


# ---------------------------------------------------------------------------
# Feature sanitizer
# ---------------------------------------------------------------------------

def sanitize_features(x: Tensor) -> Tensor:
    """
    Replace NaN and Inf in raw node feature tensors with 0.0.

    Must be called BEFORE any Linear projection or BatchNorm.
    BatchNorm propagates a single NaN in its input to running_mean and
    running_var, corrupting ALL subsequent batch outputs permanently.

    Why 0.0 is safe here:
      - NaN rows in NF-ToN-IoT-v2 come from missing/malformed flow records.
        Replacing with 0.0 is equivalent to "no signal on this feature",
        which is the least harmful assumption for a missing measurement.
      - The model can learn to treat 0.0 as "missing" because real zero
        values for most NetFlow features (e.g. bytes=0, packets=0) are
        legitimate and already present in the training data.
      - Alternative (row dropout) would lose the flow node entirely,
        breaking the edge_index alignment.
    """
    if not (torch.isnan(x).any() or torch.isinf(x).any()):
        return x  # fast path — no-op for clean orgs (A, C)
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# Input projection
# ---------------------------------------------------------------------------

class NodeInputProjection(nn.Module):
    """
    Projects raw node features to HIDDEN_DIM with norm + ELU + dropout.

    Normalization:
      flow_session -> BatchNorm1d
        Large batches (512+ seed nodes + neighbors), wildly different feature
        scales ([0, 1e7]). BN is the best normalizer here.
        REQUIRES sanitize_features() upstream — BN is not NaN-tolerant.

      ip, service, mitre_technique -> LayerNorm
        These node types can be high-degree hubs. After GAT aggregation,
        hub nodes of the same type have near-identical features, collapsing
        BN's per-batch variance to ~0 -> divide-by-zero -> NaN.
        LayerNorm normalizes per-node across features, immune to this.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int = HIDDEN_DIM,
        norm: str = "layer",    # "batch" | "layer" | "none"
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=True)
        if norm == "batch":
            self.norm_layer = nn.BatchNorm1d(out_features)
        elif norm == "layer":
            self.norm_layer = nn.LayerNorm(out_features)
        else:
            self.norm_layer = nn.Identity()
        self.drop = nn.Dropout(p=dropout)
        nn.init.kaiming_uniform_(self.linear.weight, nonlinearity="relu")
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.drop(F.elu(self.norm_layer(self.linear(x))))


# ---------------------------------------------------------------------------
# Maps-to gate
# ---------------------------------------------------------------------------

class MapsToGate(nn.Module):
    """
    Scalar gate for mitre_technique after maps_to aggregation.
    Prevents near-zero message when 60K-135K flows aggregate into 2-4 nodes
    (uniform GAT attention ~1/60K -> near-zero aggregated message).
    Initialized open: sigmoid(1) ~ 0.73.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Linear(dim, 1, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 1.0)

    def forward(self, msg: Tensor) -> Tensor:
        return torch.sigmoid(self.gate(msg)) * msg


# ---------------------------------------------------------------------------
# NaN guard
# ---------------------------------------------------------------------------

def _assert_no_nan(tensor: Tensor, name: str) -> None:
    """Raises immediately with a descriptive location if NaN/Inf found."""
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        n_nan = torch.isnan(tensor).sum().item()
        n_inf = torch.isinf(tensor).sum().item()
        raise RuntimeError(
            f"[NaN guard] '{name}' has {n_nan} NaN + {n_inf} Inf "
            f"(shape={tuple(tensor.shape)}). "
            f"If this is input_proj[flow_session], check that "
            f"sanitize_features() was called before this forward pass."
        )


# ---------------------------------------------------------------------------
# FedShieldRGAT
# ---------------------------------------------------------------------------

class FedShieldRGAT(nn.Module):
    """
    2-layer R-GAT for FedShield-CTI.
    Input:  HeteroData (4 node types, 4 edge types — Contract 2)
    Output: logits Tensor[N_flow, 2]  (Contract 4)
    """

    TARGET_NODE: str = "flow_session"

    def __init__(
        self,
        flow_feat_dim: int | None = None,
        hidden_dim:    int   = HIDDEN_DIM,
        out_dim:       int   = OUT_DIM,
        num_heads_1:   int   = NUM_HEADS_1,
        num_heads_2:   int   = NUM_HEADS_2,
        num_classes:   int   = NUM_CLASSES,
        dropout:       float = DROPOUT,
        nan_guard:     bool  = True,
    ):
        super().__init__()
        self.hidden_dim  = hidden_dim
        self.out_dim     = out_dim
        self.num_heads_1 = num_heads_1
        self.num_heads_2 = num_heads_2
        self.num_classes = num_classes
        self.dropout_p   = dropout
        self.nan_guard   = nan_guard
        self._flow_feat_dim = flow_feat_dim
        self._built = False
        self._last_embeddings: dict[str, Tensor] = {}

        if flow_feat_dim is not None:
            self._build(flow_feat_dim)

    def _build(self, flow_feat_dim: int):
        H  = self.hidden_dim
        H1 = H * self.num_heads_1
        O  = self.out_dim
        D  = self.dropout_p

        # Input projections
        self.input_proj = nn.ModuleDict({
            "ip":              NodeInputProjection(STATIC_FEAT_DIMS["ip"],              H, norm="layer"),
            "flow_session":    NodeInputProjection(flow_feat_dim,                        H, norm="batch"),
            "service":         NodeInputProjection(STATIC_FEAT_DIMS["service"],         H, norm="layer"),
            "mitre_technique": NodeInputProjection(STATIC_FEAT_DIMS["mitre_technique"], H, norm="layer"),
        })

        # Layer 1: 4-head GAT
        self.conv1 = HeteroConv(
            {et: GATConv(H, H, heads=self.num_heads_1, concat=True,
                         dropout=D, add_self_loops=False, bias=True)
             for et in EDGE_TYPES},
            aggr="sum",
        )
        self.norm1 = nn.ModuleDict({nt: nn.LayerNorm(H1) for nt in NODE_TYPES})
        self.res1  = nn.ModuleDict({nt: nn.Linear(H, H1, bias=False) for nt in NODE_TYPES})
        for nt in NODE_TYPES:
            nn.init.kaiming_uniform_(self.res1[nt].weight, nonlinearity="relu")

        self.maps_to_gate = MapsToGate(H1)

        # Layer 2: 1-head GAT
        self.conv2 = HeteroConv(
            {et: GATConv(H1, O, heads=self.num_heads_2, concat=False,
                         dropout=D, add_self_loops=False, bias=True)
             for et in EDGE_TYPES},
            aggr="sum",
        )
        self.norm2 = nn.ModuleDict({nt: nn.LayerNorm(O) for nt in NODE_TYPES})
        self.res2  = nn.ModuleDict({nt: nn.Linear(H1, O, bias=False) for nt in NODE_TYPES})
        for nt in NODE_TYPES:
            nn.init.kaiming_uniform_(self.res2[nt].weight, nonlinearity="relu")

        # Classifier (flow_session only)
        self.classifier = nn.Sequential(
            nn.Linear(O, O // 2, bias=True),
            nn.LayerNorm(O // 2),
            nn.ELU(),
            nn.Dropout(p=D),
            nn.Linear(O // 2, self.num_classes, bias=True),
        )
        for layer in self.classifier:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

        self._flow_feat_dim = flow_feat_dim
        self._built = True

    def reset_bn_stats(self):
        """
        Reset BatchNorm running statistics to zero.
        Call this after the warmup forward pass in train_local_full.py
        to clear any NaN-corrupted running_mean/running_var before
        real training begins.
        """
        for module in self.modules():
            if isinstance(module, nn.BatchNorm1d):
                module.reset_running_stats()

    def forward(self, data: HeteroData) -> Tensor:
        if not self._built:
            self._build(data[self.TARGET_NODE].x.shape[1])

        guard = self.nan_guard and self.training

        # ------------------------------------------------------------------
        # STEP 0: Sanitize ALL raw node features before any projection.
        # This MUST happen before BatchNorm — BN is not NaN-tolerant.
        # Org B's flow_session.x contains NaN rows from incomplete ddos/mitm
        # flow records in the source CSV.
        # ------------------------------------------------------------------
        raw: dict[str, Tensor] = {}
        for nt in NODE_TYPES:
            if nt in data.node_types and data[nt].x is not None:
                raw[nt] = sanitize_features(data[nt].x.float())
            else:
                dev = data[list(data.node_types)[0]].x.device
                raw[nt] = torch.zeros(1, STATIC_FEAT_DIMS.get(nt, self._flow_feat_dim or 38),
                                      device=dev)

        # Input projections
        x_dict: dict[str, Tensor] = {}
        for nt in NODE_TYPES:
            proj = self.input_proj[nt](raw[nt])
            if guard:
                _assert_no_nan(proj, f"input_proj[{nt}]")
            x_dict[nt] = proj

        x_pre1 = {nt: x.clone() for nt, x in x_dict.items()}

        edge_index_dict = {
            et: data[et].edge_index
            for et in EDGE_TYPES if et in data.edge_types
        }

        # Layer 1
        out1 = self.conv1(x_dict, edge_index_dict)
        h1_dict: dict[str, Tensor] = {}
        for nt in NODE_TYPES:
            if nt in out1:
                h = F.elu(self.norm1[nt](out1[nt])) + self.res1[nt](x_pre1[nt])
            else:
                h = F.elu(self.res1[nt](x_pre1[nt]))
            if guard:
                _assert_no_nan(h, f"h1[{nt}]")
            h1_dict[nt] = h

        if "mitre_technique" in h1_dict:
            h1_dict["mitre_technique"] = self.maps_to_gate(h1_dict["mitre_technique"])

        x_pre2 = {nt: h.clone() for nt, h in h1_dict.items()}

        # Layer 2
        out2 = self.conv2(h1_dict, edge_index_dict)
        h2_dict: dict[str, Tensor] = {}
        for nt in NODE_TYPES:
            if nt in out2:
                h = F.elu(self.norm2[nt](out2[nt])) + self.res2[nt](x_pre2[nt])
            else:
                h = F.elu(self.res2[nt](x_pre2[nt]))
            if guard:
                _assert_no_nan(h, f"h2[{nt}]")
            h2_dict[nt] = h

        self._last_embeddings = {nt: h.detach() for nt, h in h2_dict.items()}

        logits = self.classifier(h2_dict[self.TARGET_NODE])
        if guard:
            _assert_no_nan(logits, "logits")
        return logits

    @torch.no_grad()
    def predict(self, data: HeteroData) -> dict:
        self.eval()
        logits = self.forward(data)
        probs  = F.softmax(logits, dim=-1)
        preds  = logits.argmax(dim=-1)
        conf   = probs.max(dim=-1).values
        return {"logits": logits, "probs": probs, "preds": preds, "conf": conf}

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    