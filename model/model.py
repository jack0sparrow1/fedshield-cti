# =============================================================================
# FedShield-CTI  |  model/model.py
# Member  : M2 · AI/ML
# Day     : 3  (Jun 16 2026)
# Purpose : 2-layer edge-typed Relational GAT (R-GAT) for federated CTI
#           intrusion detection on heterogeneous threat graphs.
#
# Schema source : interface_contracts.md  (Contract 1 + Contract 2)
# Node types    : ip(2), flow_session(46), service(3), mitre_technique(1→emb)
# Edge types    : communicates_with, generates, uses, maps_to
# Output        : logits Tensor[N_flow, 2]  — raw scores, NOT softmax
#
# Design choice : GATv2Conv over GATConv
#   Reason — GATv2 fixes the static-attention problem in original GAT.
#   Original GAT: e_ij = a^T · LeakyReLU(W·[h_i || h_j])
#     → attention ranking of neighbors is static regardless of query h_i
#   GATv2:        e_ij = a^T · LeakyReLU(W_l·h_i + W_r·h_j)
#     → attention is dynamic; query node h_i genuinely changes which
#       neighbor scores highest. Better for CTI where the same IP can
#       be relevant differently depending on which flow is querying it.
#   Reference: Brody et al., ICLR 2022 — https://arxiv.org/abs/2105.14491
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATv2Conv, Linear
from torch_geometric.data import HeteroData
from typing import Dict, Tuple


# ── Schema constants (must stay in sync with interface_contracts.md) ──────────

NODE_FEATURE_DIMS: Dict[str, int] = {
    "ip":              2,    # [in_degree, out_degree]
    "flow_session":    46,   # 46 NetFlow feature cols, log1p-scaled float32
    "service":         3,    # [L4_DST_PORT, PROTOCOL, L7_PROTO]
    "mitre_technique": 1,    # integer technique index → embedding (NOT raw float)
}

# Edge types as (src_node_type, relation, dst_node_type) tuples
EDGE_TYPES: list = [
    ("ip",           "communicates_with", "ip"),
    ("ip",           "generates",         "flow_session"),
    ("flow_session", "uses",              "service"),
    ("flow_session", "maps_to",           "mitre_technique"),
]

# MITRE technique embedding config
# N_mitre ≤ 9 per interface_contracts (one per non-benign attack type)
# +1 for padding index 0 (benign flows have no maps_to edge, but index 0 reserved)
MITRE_NUM_TECHNIQUES: int = 10   # indices 0–9
MITRE_EMBED_DIM:      int = 16   # richer than 8 — 9 distinct techniques warrant 16 dims


# =============================================================================
# FedShieldRGAT
# =============================================================================

class FedShieldRGAT(nn.Module):
    """
    2-layer edge-typed Relational GAT for FedShield-CTI.

    Architecture
    ------------
    Input projections  : per-node-type Linear → hidden_dim (64)
                         mitre_technique: Embedding(10, 16) → Linear(16 → 64)
    Layer 1 (conv1)    : HeteroConv { each edge_type → GATv2Conv(64→64, heads=4,
                         concat=True) } → output dim = 64*4 = 256 per node
    Activation         : ELU + Dropout(0.3)
    Layer 2 (conv2)    : HeteroConv { each edge_type → GATv2Conv(256→32, heads=1,
                         concat=False) } → output dim = 32 per node
    Residual           : input_proj output (64) → Linear(64→32) added to conv2 output
    Classifier         : Linear(32→2) on flow_session nodes only

    Forward pass output
    -------------------
    logits : Tensor[N_flow, 2]   — raw class scores (benign=0, malicious=1)
                                   apply F.softmax(logits, dim=1) for probabilities

    Parameters
    ----------
    hidden_dim : int   — dimension after input projection and conv1 per head (default 64)
    out_dim    : int   — dimension after conv2 / residual (default 32)
    heads_l1   : int   — number of attention heads in Layer 1 (default 4)
    dropout    : float — dropout probability after Layer 1 (default 0.3)
    """

    def __init__(
        self,
        hidden_dim: int   = 64,
        out_dim:    int   = 32,
        heads_l1:   int   = 4,
        dropout:    float = 0.3,
    ) -> None:
        super().__init__()

        self.hidden_dim = hidden_dim
        self.out_dim    = out_dim
        self.heads_l1   = heads_l1
        self.dropout    = dropout

        # ── (A) MITRE technique embedding ─────────────────────────────────────
        # mitre_technique.x is int64 index, NOT a continuous feature.
        # An Embedding layer maps discrete indices to dense vectors.
        # padding_idx=0 keeps index-0 vector as all-zeros (reserved for benign).
        self.mitre_embedding = nn.Embedding(
            num_embeddings = MITRE_NUM_TECHNIQUES,
            embedding_dim  = MITRE_EMBED_DIM,
            padding_idx    = 0,
        )

        # ── (B) Input projections — map each node type to hidden_dim ──────────
        # Using PyG Linear (handles lazy init; safer than nn.Linear for hetero graphs)
        self.input_proj = nn.ModuleDict({
            "ip":              Linear(NODE_FEATURE_DIMS["ip"],           hidden_dim),
            "flow_session":    Linear(NODE_FEATURE_DIMS["flow_session"],  hidden_dim),
            "service":         Linear(NODE_FEATURE_DIMS["service"],       hidden_dim),
            "mitre_technique": Linear(MITRE_EMBED_DIM,                   hidden_dim),
        })

        # ── (C) Layer 1: HeteroConv with GATv2Conv per edge type ──────────────
        # concat=True  → output dim per node = hidden_dim * heads_l1 = 64*4 = 256
        # add_self_loops=False — hetero graphs: src and dst node types differ for
        #   most edge types, so self-loops are not valid.
        # share_weights=False — separate W_l and W_r per GATv2Conv instance,
        #   which combined with HeteroConv gives separate params per relation type.
        self.conv1 = HeteroConv(
            {
                etype: GATv2Conv(
                    in_channels   = hidden_dim,
                    out_channels  = hidden_dim,
                    heads         = heads_l1,
                    dropout       = dropout,
                    add_self_loops= False,
                    concat        = True,        # 64 * 4 = 256 output
                    share_weights = False,
                )
                for etype in EDGE_TYPES
            },
            aggr = "sum",   # sum contributions from different edge types arriving
                            # at the same node (e.g. flow_session receives from
                            # 'generates' and outputs to 'uses'/'maps_to')
        )
        # After conv1: every node type has dim = hidden_dim * heads_l1 = 256

        # ── (D) Layer 2: HeteroConv — 1 head, 32 dims ─────────────────────────
        # concat=False with heads=1 → output dim = out_dim = 32
        self.conv2 = HeteroConv(
            {
                etype: GATv2Conv(
                    in_channels   = hidden_dim * heads_l1,   # 256
                    out_channels  = out_dim,                  # 32
                    heads         = 1,
                    dropout       = dropout,
                    add_self_loops= False,
                    concat        = False,
                    share_weights = False,
                )
                for etype in EDGE_TYPES
            },
            aggr = "sum",
        )

        # ── (E) Residual projections ───────────────────────────────────────────
        # Skip connection: input_proj output (hidden_dim=64) → out_dim (32)
        # Added to conv2 output before classifier.
        # Helps gradient flow and prevents over-smoothing across 2 conv layers.
        self.residual_proj = nn.ModuleDict({
            node_type: Linear(hidden_dim, out_dim)
            for node_type in NODE_FEATURE_DIMS.keys()
        })

        # ── (F) Classifier head ────────────────────────────────────────────────
        # Applied only on flow_session nodes — the classification target.
        # Outputs raw logits [benign_score, malicious_score].
        self.classifier = Linear(out_dim, 2)

        # Weight initialization
        self._init_weights()

    # ──────────────────────────────────────────────────────────────────────────

    def _init_weights(self) -> None:
        """Xavier uniform init for all nn.Linear and PyG Linear layers."""
        for module in self.modules():
            if isinstance(module, (nn.Linear, Linear)):
                if hasattr(module, "weight") and module.weight is not None:
                    nn.init.xavier_uniform_(module.weight)
                if hasattr(module, "bias") and module.bias is not None:
                    nn.init.zeros_(module.bias)

    # ──────────────────────────────────────────────────────────────────────────

    def _build_x_dict(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        """
        Step 1 — Build initial node feature dict.
        Projects each node type's raw features to hidden_dim.
        Handles mitre_technique integer index via embedding.
        """
        x_dict: Dict[str, torch.Tensor] = {}

        # ip, flow_session, service — direct linear projection
        for ntype in ["ip", "flow_session", "service"]:
            if ntype in data.node_types:
                x_dict[ntype] = self.input_proj[ntype](
                    data[ntype].x.float()
                )

        # mitre_technique — integer index → embedding → linear projection
        if "mitre_technique" in data.node_types:
            idx = data["mitre_technique"].x.long().squeeze(-1)  # [N_mitre]
            emb = self.mitre_embedding(idx)                      # [N_mitre, 16]
            x_dict["mitre_technique"] = self.input_proj["mitre_technique"](emb)

        return x_dict

    # ──────────────────────────────────────────────────────────────────────────

    def _build_edge_index_dict(
        self, data: HeteroData
    ) -> Dict[Tuple, torch.Tensor]:
        """
        Step 2 — Build edge_index dict, only including edge types
        that are actually present in this graph instance.
        (Some orgs may have sparse mitre_technique coverage.)
        """
        return {
            etype: data[etype].edge_index
            for etype in EDGE_TYPES
            if etype in data.edge_types
        }

    # ──────────────────────────────────────────────────────────────────────────

    def forward(self, data: HeteroData) -> torch.Tensor:
        """
        Forward pass of FedShield-CTI R-GAT.

        Args
        ----
        data : HeteroData
            Must conform to interface_contracts.md Contract 1.
            Required keys:
              data['ip'].x                Tensor[N_ip, 2]
              data['flow_session'].x      Tensor[N_flow, 46]
              data['flow_session'].y      Tensor[N_flow]        (labels — used in loss)
              data['service'].x           Tensor[N_svc, 3]
              data['mitre_technique'].x   Tensor[N_mitre, 1]   (int64 indices)
              data[edge_type].edge_index  Tensor[2, E]         (for each EDGE_TYPE)

        Returns
        -------
        logits : Tensor[N_flow, 2]
            Raw class scores. NOT softmax. Pass through F.softmax(dim=1) for
            probabilities, or use directly with FocalLoss.
        """

        # ── Step 1: Project all node features to hidden_dim ───────────────────
        x_dict         = self._build_x_dict(data)
        edge_index_dict = self._build_edge_index_dict(data)

        # ── Step 2: Save residual before convolutions ──────────────────────────
        # Project hidden_dim (64) → out_dim (32) for the skip connection.
        residual_dict = {
            ntype: self.residual_proj[ntype](feat)
            for ntype, feat in x_dict.items()
        }

        # ── Step 3: Layer 1 — relational GATv2 attention ──────────────────────
        # HeteroConv applies the correct GATv2Conv for each edge type.
        # Each edge type has its own W_l, W_r, attention vector a → separate W_r.
        x_dict = self.conv1(x_dict, edge_index_dict)
        # x_dict[ntype] shape: [N_ntype, hidden_dim * heads_l1] = [N, 256]

        # ELU activation (smoother than ReLU for attention networks)
        # Dropout for regularization — applied after activation, before Layer 2
        x_dict = {
            ntype: F.dropout(
                F.elu(feat),
                p        = self.dropout,
                training = self.training,
            )
            for ntype, feat in x_dict.items()
        }

        # ── Step 4: Layer 2 — relational GATv2 attention ──────────────────────
        x_dict = self.conv2(x_dict, edge_index_dict)
        # x_dict[ntype] shape: [N_ntype, out_dim] = [N, 32]

        # ── Step 5: Residual connection ────────────────────────────────────────
        # Add skip connection from input projection to Layer 2 output.
        # Only add residual for node types that survived both conv layers.
        x_dict = {
            ntype: feat + residual_dict[ntype]
            for ntype, feat in x_dict.items()
            if ntype in residual_dict
        }

        # ── Step 6: Classify flow_session nodes ───────────────────────────────
        # Only flow_session nodes are the classification target (per contract).
        flow_emb = x_dict["flow_session"]    # [N_flow, out_dim=32]
        logits   = self.classifier(flow_emb) # [N_flow, 2]

        return logits


# =============================================================================
# FocalLoss
# =============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for binary classification on imbalanced CTI data.

    Motivation
    ----------
    NF-ToN-IoT-v2 has 63.99% attack / 36.01% benign distribution.
    Standard cross-entropy is dominated by the easy majority class.
    Focal loss down-weights well-classified examples so the model
    focuses training on hard, misclassified samples (rare attack types
    like scanning and infiltration).

    Formula
    -------
    FL(p_t) = -α_t · (1 - p_t)^γ · log(p_t)

    where:
        p_t   = predicted probability for the true class
        γ     = focusing parameter (higher → more focus on hard examples)
        α_t   = class balance weight (α for attack, 1-α for benign)

    Args
    ----
    gamma     : float — focusing parameter (default 2.0, per working plan)
    alpha     : float — weight for the positive/attack class (default 0.25)
    reduction : str   — 'mean' | 'sum' | 'none'

    Reference
    ---------
    Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
    https://arxiv.org/abs/1708.02002
    """

    def __init__(
        self,
        gamma:     float = 2.0,
        alpha:     float = 0.25,
        reduction: str   = "mean",
    ) -> None:
        super().__init__()
        self.gamma     = gamma
        self.alpha     = alpha
        self.reduction = reduction

    def forward(
        self,
        logits:  torch.Tensor,   # [N, 2] — raw scores from FedShieldRGAT
        targets: torch.Tensor,   # [N]    — int64 labels {0=benign, 1=attack}
    ) -> torch.Tensor:
        """
        Args
        ----
        logits  : Tensor[N, 2]  — raw class scores (NOT softmax)
        targets : Tensor[N]     — int64 binary labels (0=benign, 1=attack)

        Returns
        -------
        loss : scalar Tensor
        """
        # Step 1 — Probability of the TRUE class
        probs   = F.softmax(logits, dim=1)                          # [N, 2]
        probs_t = probs.gather(1, targets.view(-1, 1)).squeeze(1)   # [N]

        # Step 2 — Alpha weight per sample
        # Attack class (1) gets weight α, benign class (0) gets weight (1-α)
        alpha_t = torch.where(
            targets == 1,
            torch.full_like(probs_t, self.alpha),
            torch.full_like(probs_t, 1.0 - self.alpha),
        )

        # Step 3 — Focal modulating factor: (1 - p_t)^γ
        # When p_t is high (easy example) → factor is near 0 → low loss contribution
        # When p_t is low (hard example)  → factor is near 1 → full loss contribution
        focal_weight = (1.0 - probs_t).pow(self.gamma)

        # Step 4 — Stable cross-entropy using log_softmax
        log_probs = F.log_softmax(logits, dim=1)                    # [N, 2]
        ce        = -log_probs.gather(1, targets.view(-1, 1)).squeeze(1)  # [N]

        # Step 5 — Final focal loss per sample
        loss = alpha_t * focal_weight * ce                          # [N]

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss   # 'none' → return per-sample losses