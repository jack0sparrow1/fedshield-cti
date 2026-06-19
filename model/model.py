"""
model/model.py
FedShield-CTI  —  2-Layer Edge-Typed Relational GAT (R-GAT)
Owner: M2 (AI/ML)

Architecture
------------
Layer 1 : HeteroConv wrapping GATConv per edge type
          4 attention heads, 64 hidden dims/head, ELU, dropout=0.3
Layer 2 : HeteroConv wrapping GATConv per edge type
          1 head, 32 hidden dims, residual from Layer-1 output
Classifier: Linear(32 → 2) on flow_session nodes only
Loss: Focal loss (γ=2, α=0.25) — handled in local_train.py

Key design notes
----------------
* We implement R-GAT-style *per-relation* W_r and attention vector a_r
  by giving each edge type its own GATConv instance inside HeteroConv.
  This is equivalent to the relational variant in Busbridge et al. (2019)
  arXiv:1904.05811, and aligns with HGT-style (Hu et al., 2020
  arXiv:2003.01332) per-type projections.

* Node types present in the ACTUAL M1-built NF-ToN-IoT-v2 graph (4, not 5):
    ip (2), flow_session (38 for v2 / 46 for v3), service (3), mitre_technique (1)
  Feature dims are read dynamically — never hardcoded.

* Edge types present (4, not 5):
    (ip, communicates_with, ip)
    (ip, generates, flow_session)
    (flow_session, uses, service)
    (flow_session, maps_to, mitre_technique)

* _last_embeddings is populated after every forward() call — required by
  Contract 4 (xAI / GNNExplainer) and Contract 9.

Contract refs
-------------
Contract 4  : model.forward(data) → logits Tensor[N_flow, 2]
Contract 4  : model.predict(data) → {logits, probs, preds, conf}
Contract 4  : model._last_embeddings: dict[str, Tensor] — dim 32
Contract 5  : flower weight serialization via state_dict()
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, GATConv, Linear


# ---------------------------------------------------------------------------
# Helper: per-node-type input projection (matches W_r in R-GAT / HGT paper)
# ---------------------------------------------------------------------------

class NodeTypeProjection(nn.Module):
    """
    Projects each node type from its raw feature dim to a shared hidden dim.
    Equivalent to the type-specific linear transformation W_τ in HGT.
    Using a shared hidden dim across all node types allows HeteroConv to
    concatenate/add messages across edge types without shape mismatches.
    """

    def __init__(self, in_dims: dict[str, int], hidden_dim: int):
        """
        Args:
            in_dims   : {node_type: raw_feature_dim}
            hidden_dim: target projection dim (64 for Layer-1 input)
        """
        super().__init__()
        self.projections = nn.ModuleDict({
            ntype: Linear(in_dim, hidden_dim, bias=True)
            for ntype, in_dim in in_dims.items()
        })

    def forward(self, x_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        return {
            ntype: F.elu(self.projections[ntype](x))
            for ntype, x in x_dict.items()
        }


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class FedShieldRGAT(nn.Module):
    """
    2-layer edge-typed Relational GAT for heterogeneous CTI graph classification.

    Node feature dims are inferred dynamically from the input HeteroData at
    first forward() call (lazy init pattern).  After init, dims are fixed.

    Usage
    -----
    >>> model = FedShieldRGAT()
    >>> logits = model(data)                    # Tensor[N_flow, 2]
    >>> out    = model.predict(data)            # dict with logits/probs/preds/conf
    """

    # Edge types present in M1's built graph.
    # ⚠️  If M1 adds domain/CVE/user nodes, update this list and notify M4, M5.
    EDGE_TYPES: list[tuple[str, str, str]] = [
        ("ip",           "communicates_with", "ip"),
        ("ip",           "generates",         "flow_session"),
        ("flow_session", "uses",              "service"),
        ("flow_session", "maps_to",           "mitre_technique"),
    ]

    # Classification target node type (only flow_session nodes get labels)
    TARGET_NODE: str = "flow_session"

    def __init__(
        self,
        hidden_dim_l1: int = 64,   # hidden dim for Layer-1 GATConv
        hidden_dim_l2: int = 32,   # hidden dim for Layer-2 GATConv (= embedding dim)
        heads_l1: int = 4,         # attention heads Layer 1
        heads_l2: int = 1,         # attention heads Layer 2
        dropout: float = 0.3,
        num_classes: int = 2,
    ):
        super().__init__()
        self.hidden_dim_l1 = hidden_dim_l1
        self.hidden_dim_l2 = hidden_dim_l2
        self.heads_l1 = heads_l1
        self.heads_l2 = heads_l2
        self.dropout = dropout
        self.num_classes = num_classes

        # Lazy-init flag: projection + conv layers built on first forward()
        self._initialized = False

        # Populated after every forward() — required by Contract 4 / xAI
        self._last_embeddings: dict[str, Tensor] = {}

    # ------------------------------------------------------------------
    # Lazy initialization: build layers once we know the input feature dims
    # ------------------------------------------------------------------

    def _lazy_init(self, data: HeteroData) -> None:
        """Build projection + HeteroConv layers from actual graph feature dims."""

        in_dims: dict[str, int] = {
            ntype: data[ntype].x.shape[1]
            for ntype in data.node_types
            if hasattr(data[ntype], "x") and data[ntype].x is not None
        }

        # ---- Input projections (one per node type) -------------------------
        # Projects each node type to hidden_dim_l1 so Layer-1 GATConv sees
        # the same width for all node types.
        self.input_proj = NodeTypeProjection(in_dims, self.hidden_dim_l1)

        # ---- Layer 1: 4-head GATConv per edge type -------------------------
        # out_channels = hidden_dim_l1 // heads_l1 so concat output = hidden_dim_l1
        # GATConv with add_self_loops=False because HeteroData src≠dst types for
        # most edge types (self-loops only valid for ip→ip).
        l1_out_per_head = self.hidden_dim_l1 // self.heads_l1   # 16

        self.conv1 = HeteroConv(
            {
                etype: GATConv(
                    in_channels=self.hidden_dim_l1,
                    out_channels=l1_out_per_head,
                    heads=self.heads_l1,
                    dropout=self.dropout,
                    add_self_loops=(etype[0] == etype[2]),  # only ip→ip
                    concat=True,
                )
                for etype in self.EDGE_TYPES
                if etype in data.edge_types
            },
            aggr="sum",
        )
        # After concat: each node type has dim = heads_l1 * l1_out_per_head = hidden_dim_l1

        # ---- Layer 2: 1-head GATConv per edge type -------------------------
        # Residual: Layer-1 output (hidden_dim_l1) is added to Layer-2 output (hidden_dim_l2)
        # We project the residual to match hidden_dim_l2 for the add.
        l2_out = self.hidden_dim_l2   # 32 (single head, no concat inflation)

        self.conv2 = HeteroConv(
            {
                etype: GATConv(
                    in_channels=self.hidden_dim_l1,
                    out_channels=l2_out,
                    heads=self.heads_l2,
                    dropout=self.dropout,
                    add_self_loops=(etype[0] == etype[2]),
                    concat=False,   # single head → output is exactly hidden_dim_l2
                )
                for etype in self.EDGE_TYPES
                if etype in data.edge_types
            },
            aggr="sum",
        )

        # Residual projection: maps hidden_dim_l1 → hidden_dim_l2 for the skip connection
        self.residual_proj = nn.ModuleDict({
            ntype: nn.Linear(self.hidden_dim_l1, self.hidden_dim_l2, bias=False)
            for ntype in in_dims
        })

        # ---- Classifier (flow_session nodes only) ---------------------------
        self.classifier = nn.Linear(self.hidden_dim_l2, self.num_classes)

        # ---- Dropout layer --------------------------------------------------
        self.drop = nn.Dropout(p=self.dropout)

        self._initialized = True

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, data: HeteroData) -> Tensor:
        """
        Args:
            data: PyG HeteroData (M1 Contract 2 schema)

        Returns:
            logits: Tensor[N_flow, 2]  — raw class scores (benign / malicious)
                    These are NOT softmaxed. Pass to F.cross_entropy or focal loss.
        """
        if not self._initialized:
            self._lazy_init(data)
            # Move newly created parameters to the same device as input data
            device = data[self.TARGET_NODE].x.device
            self.to(device)

        # ---- Collect input node features and convert to float32 -----------
        # (mitre_technique nodes may have int64 indices; convert to float)
        x_dict: dict[str, Tensor] = {
            ntype: data[ntype].x.float()
            for ntype in data.node_types
            if hasattr(data[ntype], "x") and data[ntype].x is not None
        }

        edge_index_dict = data.edge_index_dict

        # ---- Input projection ----------------------------------------------
        # Each node type: raw_dim → hidden_dim_l1,  ELU activation
        h = self.input_proj(x_dict)                          # {ntype: [N, 64]}

        # ---- Layer 1 -------------------------------------------------------
        h1 = self.conv1(h, edge_index_dict)                  # {ntype: [N, 64]}

        # Apply ELU + dropout to each node type; keep only types that got messages
        h1 = {
            ntype: self.drop(F.elu(feat))
            for ntype, feat in h1.items()
        }

        # Fill in any node type that received no messages (e.g. mitre_technique
        # in orgs with very few mapped flows) with its Layer-0 projection
        for ntype in h:
            if ntype not in h1:
                h1[ntype] = h[ntype]

        # ---- Layer 2 -------------------------------------------------------
        h2 = self.conv2(h1, edge_index_dict)                 # {ntype: [N, 32]}

        # Residual connection: project h1 → 32 dims, add to h2
        h2_out: dict[str, Tensor] = {}
        for ntype in h1:
            if ntype in h2:
                res = self.residual_proj[ntype](h1[ntype])   # [N, 32]
                h2_out[ntype] = F.elu(h2[ntype] + res)
            else:
                # No messages received in Layer 2 either — use residual only
                h2_out[ntype] = F.elu(self.residual_proj[ntype](h1[ntype]))

        # ---- Store embeddings for xAI (Contract 4) -------------------------
        self._last_embeddings = {
            ntype: emb.detach()
            for ntype, emb in h2_out.items()
        }

        # ---- Classify flow_session nodes ------------------------------------
        flow_emb = h2_out[self.TARGET_NODE]                  # [N_flow, 32]
        logits = self.classifier(flow_emb)                   # [N_flow, 2]

        return logits

    # ------------------------------------------------------------------
    # Prediction helper  (Contract 4)
    # ------------------------------------------------------------------

    def predict(self, data: HeteroData) -> dict:
        """
        Run forward pass and return a structured prediction dict.

        Returns:
            {
                "logits": Tensor[N_flow, 2],   # raw scores (not softmaxed)
                "probs":  Tensor[N_flow, 2],   # softmax probabilities
                "preds":  Tensor[N_flow],      # 0=benign, 1=malicious
                "conf":   Tensor[N_flow],      # max probability per flow
            }
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(data)
            probs  = F.softmax(logits, dim=-1)
            preds  = logits.argmax(dim=-1)
            conf   = probs.max(dim=-1).values

        return {
            "logits": logits,
            "probs":  probs,
            "preds":  preds,
            "conf":   conf,
        }

    # ------------------------------------------------------------------
    # Utility: count trainable parameters
    # ------------------------------------------------------------------

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ------------------------------------------------------------------
    # String repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        if not self._initialized:
            return (
                f"FedShieldRGAT(hidden_l1={self.hidden_dim_l1}, "
                f"hidden_l2={self.hidden_dim_l2}, heads=[{self.heads_l1},{self.heads_l2}]"
                f" — NOT YET INITIALIZED)"
            )
        return (
            f"FedShieldRGAT(\n"
            f"  hidden_l1={self.hidden_dim_l1}, heads_l1={self.heads_l1}\n"
            f"  hidden_l2={self.hidden_dim_l2}, heads_l2={self.heads_l2}\n"
            f"  dropout={self.dropout}\n"
            f"  edge_types={[et[1] for et in self.EDGE_TYPES]}\n"
            f"  params={self.count_parameters():,}\n"
            f")"
        )