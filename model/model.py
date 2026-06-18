# =============================================================================
# FedShield-CTI  |  model/model.py
# Member  : M2 · AI/ML
# Day     : 3  (Jun 16 2026)  —  v3 final: all contract fixes applied
#
# Contracts implemented
# ---------------------
# Contract 4 (M2 owner):
#   - forward()         → logits: Tensor[N_flow, 2]
#   - predict()         → {logits, probs, preds, conf}   ← NEW in v3
#   - _last_embeddings  → dict[str, Tensor] after every forward()  ← NEW in v3
#   - Flower weight serialization via state_dict()
#
# Schema source : interface_contracts.md  Contract 2
# Node types    : ip(2), flow_session(38 or 46), service(3), mitre_technique(1→emb)
# Edge types    : communicates_with, generates, uses, maps_to
#                 + rev_generates, rev_uses, rev_maps_to  (built inside model)
# Output        : logits Tensor[N_flow, 2]  — raw scores, NOT softmax
#
# Key design decisions
# --------------------
# 1. GATv2Conv over GATConv
#    Original GAT has static attention — neighbor ranking doesn't change with
#    the query node. GATv2 fixes this with dynamic attention. Strictly better
#    for CTI graphs where the same IP is relevant differently per flow context.
#    Ref: Brody et al., ICLR 2022  https://arxiv.org/abs/2105.14491
#
# 2. flow_session dim is DYNAMIC — never hardcoded
#    Contract says: 38 for NetFlow v2, 46 for NetFlow v3.
#    Implemented via PyG lazy Linear (in_channels=-1).
#    Infers correct dim at first forward() from actual data.
#
# 3. Reverse edges (inside model — M1 graph unchanged)
#    Without reverse edges, uses/maps_to edge params get zero gradients because
#    they update service/mitre nodes which are never in the loss.
#    Fix: flip edge_index for generates, uses, maps_to inside model only.
#
# 4. _last_embeddings populated after every forward()
#    Stores final per-node embeddings (dim=32) required by Contract 4 xAI.
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATv2Conv, Linear
from torch_geometric.data import HeteroData
from typing import Dict, List, Tuple


# ── Schema constants ──────────────────────────────────────────────────────────
# flow_session dim intentionally NOT here — read dynamically from data.
# See: interface_contracts.md Feature Dimension Quick Reference

STATIC_NODE_DIMS: Dict[str, int] = {
    "ip":              2,   # [in_degree, out_degree]
    "service":         3,   # [L4_DST_PORT, PROTOCOL, mode(L7_PROTO)]
    "mitre_technique": 1,   # integer technique index → embedding
}

# Forward edge types — exactly as in interface_contracts.md Contract 2
FORWARD_EDGE_TYPES: List[Tuple] = [
    ("ip",           "communicates_with", "ip"),
    ("ip",           "generates",         "flow_session"),
    ("flow_session", "uses",              "service"),
    ("flow_session", "maps_to",           "mitre_technique"),
]

# Reverse edge types — created inside model by flipping edge_index
# Allows service and mitre_technique to send messages back to flow_session
# so their parameters receive gradients. M1 does NOT add these to the graph.
REVERSE_EDGE_TYPES: List[Tuple] = [
    ("flow_session",    "rev_generates", "ip"),
    ("service",         "rev_uses",      "flow_session"),
    ("mitre_technique", "rev_maps_to",   "flow_session"),
]

ALL_EDGE_TYPES: List[Tuple] = FORWARD_EDGE_TYPES + REVERSE_EDGE_TYPES

# Map from forward etype → reverse etype for edge_index flipping
_REVERSE_MAP: Dict[Tuple, Tuple] = {
    ("ip",           "generates", "flow_session"  ): ("flow_session",    "rev_generates", "ip"),
    ("flow_session", "uses",      "service"        ): ("service",         "rev_uses",      "flow_session"),
    ("flow_session", "maps_to",   "mitre_technique"): ("mitre_technique", "rev_maps_to",   "flow_session"),
}

# MITRE technique embedding config
MITRE_NUM_TECHNIQUES: int = 10   # indices 0-9; 0 = padding (benign, no technique)
MITRE_EMBED_DIM:      int = 16   # 16 dims cleanly separates 9 attack categories


# =============================================================================
# FedShieldRGAT
# =============================================================================

class FedShieldRGAT(nn.Module):
    """
    2-layer edge-typed Relational GAT (R-GAT) for FedShield-CTI.

    Architecture
    ------------
    Input projections:
        ip              : Linear(2 -> hidden_dim)
        flow_session    : Linear(-1 -> hidden_dim)   lazy — inferred at first forward()
        service         : Linear(3 -> hidden_dim)
        mitre_technique : Embedding(10, 16) -> Linear(16 -> hidden_dim)

    Layer 1 (conv1):
        HeteroConv over 7 edge types
        GATv2Conv(hidden_dim -> hidden_dim, heads=4, concat=True)
        Output dim = hidden_dim * heads_l1 = 256

    Activation: ELU + Dropout(0.3)

    Layer 2 (conv2):
        HeteroConv over 7 edge types
        GATv2Conv(256 -> out_dim, heads=1, concat=False)
        Output dim = out_dim = 32

    Residual:
        Linear(hidden_dim -> out_dim) added to conv2 output

    Classifier:
        Linear(out_dim -> 2) on flow_session nodes only

    Contract 4 outputs after every forward():
        self._last_embeddings : dict[str, Tensor[N, 32]]

    Parameters
    ----------
    hidden_dim : int   — dim after input projection (default 64)
    out_dim    : int   — dim after conv2 (default 32)
    heads_l1   : int   — attention heads in Layer 1 (default 4)
    dropout    : float — dropout after Layer 1 (default 0.3)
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

        # Populated after every forward() — required by Contract 4 for xAI
        self._last_embeddings: Dict[str, torch.Tensor] = {}

        # ── (A) MITRE embedding ───────────────────────────────────────────────
        # mitre_technique.x is int64 index — Embedding, NOT Linear
        # padding_idx=0 keeps index-0 as all-zeros (benign flows)
        self.mitre_embedding = nn.Embedding(
            num_embeddings = MITRE_NUM_TECHNIQUES,
            embedding_dim  = MITRE_EMBED_DIM,
            padding_idx    = 0,
        )

        # ── (B) Input projections ─────────────────────────────────────────────
        # ip, service, mitre_technique have fixed dims — created at init.
        # flow_session is NOT created here because its dim is 38 (NF-v2) or
        # 46 (NF-v3). It is created dynamically on first forward() call once
        # we read data["flow_session"].x.shape[1] from the actual data.
        # Using nn.Linear (not PyG lazy Linear) avoids the lock-to-first-dim bug.
        self.input_proj = nn.ModuleDict({
            "ip":              Linear(STATIC_NODE_DIMS["ip"],      hidden_dim),
            "service":         Linear(STATIC_NODE_DIMS["service"], hidden_dim),
            "mitre_technique": Linear(MITRE_EMBED_DIM,             hidden_dim),
        })
        # flow_session projection — created on first forward(), stored here.
        self._flow_proj: nn.Linear | None = None

        # ── (C) Layer 1: HeteroConv — 7 edge types, 4 heads ──────────────────
        # share_weights=False -> separate W_l, W_r per instance = separate W_r per relation
        # add_self_loops=False -> src/dst types differ across most edge types
        # concat=True -> output = hidden_dim * heads_l1 = 256
        self.conv1 = HeteroConv(
            {
                etype: GATv2Conv(
                    in_channels    = hidden_dim,
                    out_channels   = hidden_dim,
                    heads          = heads_l1,
                    dropout        = dropout,
                    add_self_loops = False,
                    concat         = True,
                    share_weights  = False,
                )
                for etype in ALL_EDGE_TYPES
            },
            aggr = "sum",
        )

        # ── (D) Layer 2: HeteroConv — 7 edge types, 1 head ───────────────────
        # concat=False, heads=1 -> output = out_dim = 32
        self.conv2 = HeteroConv(
            {
                etype: GATv2Conv(
                    in_channels    = hidden_dim * heads_l1,  # 256
                    out_channels   = out_dim,                 # 32
                    heads          = 1,
                    dropout        = dropout,
                    add_self_loops = False,
                    concat         = False,
                    share_weights  = False,
                )
                for etype in ALL_EDGE_TYPES
            },
            aggr = "mean",   # mean prevents dead-node zero-sum silencing gradients
        )

        # ── (E) Residual projections ──────────────────────────────────────────
        # Skip from input_proj output (hidden_dim) to conv2 output (out_dim)
        self.residual_proj = nn.ModuleDict({
            "ip":              Linear(hidden_dim, out_dim),
            "flow_session":    Linear(hidden_dim, out_dim),
            "service":         Linear(hidden_dim, out_dim),
            "mitre_technique": Linear(hidden_dim, out_dim),
        })

        # ── (F) Classifier — flow_session nodes only ──────────────────────────
        self.classifier = Linear(out_dim, 2)

        self._init_weights()

    # ─────────────────────────────────────────────────────────────────────────

    def _init_weights(self) -> None:
        """
        Xavier uniform for all initialized Linear layers.
        Skips lazy Linear layers (UninitializedParameter) — called at __init__
        for all non-lazy layers. Called ONCE more after first forward() to
        initialize the flow_session lazy Linear after it materializes.
        Uses _lazy_initialized flag so it never runs mid-graph (avoids inplace
        modification of tensors needed for autograd backward pass).
        """
        from torch.nn.parameter import UninitializedParameter
        for module in self.modules():
            if isinstance(module, (nn.Linear, Linear)):
                w = getattr(module, "weight", None)
                b = getattr(module, "bias",   None)
                if w is None or isinstance(w, UninitializedParameter):
                    continue
                nn.init.xavier_uniform_(w)
                if b is not None and not isinstance(b, UninitializedParameter):
                    nn.init.zeros_(b)

    def _build_x_dict(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        """
        Project all node features to hidden_dim.

        flow_session projection is created dynamically on first call using
        the actual feature dim from data (38 for NF-v2, 46 for NF-v3).
        Recreated if the dim changes (e.g. switching datasets mid-session).
        Uses nn.Linear — not PyG lazy Linear — to avoid the lock-to-first-dim bug.
        """
        x_dict: Dict[str, torch.Tensor] = {}

        # ip and service — static dims, projection always exists
        for ntype in ["ip", "service"]:
            if ntype in data.node_types:
                x_dict[ntype] = self.input_proj[ntype](data[ntype].x.float())

        # flow_session — dynamic dim: create or recreate projection if dim changed
        if "flow_session" in data.node_types:
            flow_x   = data["flow_session"].x.float()
            flow_dim = flow_x.shape[1]  # 38 or 46

            # Create projection if it does not exist or dim has changed
            if self._flow_proj is None or self._flow_proj.in_features != flow_dim:
                device = next(self.parameters()).device
                self._flow_proj = nn.Linear(flow_dim, self.hidden_dim, bias=True).to(device)
                nn.init.xavier_uniform_(self._flow_proj.weight)
                nn.init.zeros_(self._flow_proj.bias)

            x_dict["flow_session"] = self._flow_proj(flow_x)

        # mitre_technique — integer index → embedding → projection
        if "mitre_technique" in data.node_types:
            idx = data["mitre_technique"].x.long().squeeze(-1)  # [N_mitre]
            emb = self.mitre_embedding(idx)                      # [N_mitre, 16]
            x_dict["mitre_technique"] = self.input_proj["mitre_technique"](emb)

        return x_dict

    def _build_edge_index_dict(
        self, data: HeteroData
    ) -> Dict[Tuple, torch.Tensor]:
        """
        Build edge_index dict with forward + reverse edges.
        Forward: taken from data. Reverse: flipped edge_index, built here.
        """
        edge_dict: Dict[Tuple, torch.Tensor] = {}

        for etype in FORWARD_EDGE_TYPES:
            if etype in data.edge_types:
                edge_dict[etype] = data[etype].edge_index

        for fwd_etype, rev_etype in _REVERSE_MAP.items():
            if fwd_etype in data.edge_types:
                edge_dict[rev_etype] = data[fwd_etype].edge_index.flip(0)

        return edge_dict

    # ── forward() ─────────────────────────────────────────────────────────────

    def forward(self, data: HeteroData) -> torch.Tensor:
        """
        Forward pass.

        Args
        ----
        data : HeteroData conforming to interface_contracts.md Contract 2.
            data["ip"].x                 Tensor[N_ip, 2]
            data["flow_session"].x       Tensor[N_flow, 38 or 46]
            data["flow_session"].y       Tensor[N_flow]  int64
            data["service"].x            Tensor[N_svc, 3]
            data["mitre_technique"].x    Tensor[N_mitre, 1]  int64
            data[etype].edge_index       Tensor[2, E]  for each FORWARD_EDGE_TYPE

        Returns
        -------
        logits : Tensor[N_flow, 2]  — raw scores, NOT softmax

        Side effect
        -----------
        self._last_embeddings populated with Tensor[N, 32] per node type.
        Required by Contract 4 for xAI (GNNExplainer, Day 10).
        """

        # Step 1: Project node features to hidden_dim
        x_dict          = self._build_x_dict(data)
        edge_index_dict = self._build_edge_index_dict(data)

        # Step 2: Save residual (hidden_dim -> out_dim projection)
        residual_dict: Dict[str, torch.Tensor] = {
            ntype: self.residual_proj[ntype](feat)
            for ntype, feat in x_dict.items()
        }

        # Step 3: Layer 1 — relational GATv2 over 7 edge types
        x_dict = self.conv1(x_dict, edge_index_dict)
        # -> [N_ntype, hidden_dim * heads_l1] = [N, 256]

        # ELU + Dropout
        x_dict = {
            ntype: F.dropout(F.elu(feat), p=self.dropout, training=self.training)
            for ntype, feat in x_dict.items()
        }

        # Step 4: Layer 2 — relational GATv2 over 7 edge types
        x_dict = self.conv2(x_dict, edge_index_dict)
        # -> [N_ntype, out_dim] = [N, 32]

        # Step 5: Residual connection
        x_dict = {
            ntype: feat + residual_dict[ntype]
            for ntype, feat in x_dict.items()
            if ntype in residual_dict
        }

        # Step 6: Store final embeddings for xAI — Contract 4 requirement
        self._last_embeddings = {
            ntype: feat.detach()
            for ntype, feat in x_dict.items()
        }

        # Step 7: Classify flow_session nodes only
        logits = self.classifier(x_dict["flow_session"])  # [N_flow, 2]

        return logits

    # ── predict() — Contract 4 required ──────────────────────────────────────

    def predict(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        """
        Prediction helper. Required by Contract 4.

        Runs in eval mode with no_grad. Also populates self._last_embeddings.

        Args
        ----
        data : HeteroData — same schema as forward()

        Returns
        -------
        {
            "logits" : Tensor[N_flow, 2]  — raw scores, not softmax
            "probs"  : Tensor[N_flow, 2]  — softmax probabilities
            "preds"  : Tensor[N_flow]     — 0=benign, 1=malicious
            "conf"   : Tensor[N_flow]     — max probability (confidence score)
        }
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(data)

        probs = F.softmax(logits, dim=1)    # [N_flow, 2]
        preds = logits.argmax(dim=1)        # [N_flow]
        conf  = probs.max(dim=1).values     # [N_flow]

        return {
            "logits": logits,
            "probs":  probs,
            "preds":  preds,
            "conf":   conf,
        }


# =============================================================================
# FocalLoss
# =============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for binary classification on imbalanced CTI data.

    NF-ToN-IoT-v2: 63.99% attack / 36.01% benign.
    Down-weights easy well-classified examples so the model focuses
    on hard, rare attack types (scanning, infiltration, fuzzing).

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Parameters
    ----------
    gamma     : focusing parameter — higher = more focus on hard examples (default 2.0)
    alpha     : weight for attack/positive class (default 0.25)
    reduction : 'mean' | 'sum' | 'none'

    Reference
    ---------
    Lin et al., Focal Loss for Dense Object Detection, ICCV 2017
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
        targets: torch.Tensor,   # [N]    — int64 {0=benign, 1=attack}
    ) -> torch.Tensor:

        probs   = F.softmax(logits, dim=1)
        probs_t = probs.gather(1, targets.view(-1, 1)).squeeze(1)     # [N]

        alpha_t = torch.where(
            targets == 1,
            torch.full_like(probs_t, self.alpha),
            torch.full_like(probs_t, 1.0 - self.alpha),
        )

        focal_weight = (1.0 - probs_t).pow(self.gamma)

        log_probs = F.log_softmax(logits, dim=1)
        ce        = -log_probs.gather(1, targets.view(-1, 1)).squeeze(1)

        loss = alpha_t * focal_weight * ce

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss