"""
model.py  —  FedShield-CTI  |  Relational GAT
M2 (AI/ML)  |  Updated: Jun 15 2026

═══════════════════════════════════════════════════════════════════════════════
SCHEMA  (source of truth: interface_contracts.md)
═══════════════════════════════════════════════════════════════════════════════
Node types
    ip               →  x: Tensor[N_ip,    2]   float32  (in_degree, out_degree)
    flow_session     →  x: Tensor[N_flow,  46]  float32  (FLOW_FEATURE_COLS, log1p-scaled)
                        y: Tensor[N_flow]        int64    (0=benign, 1=attack)  ← LABELS HERE
    service          →  x: Tensor[N_svc,   3]   float32  (L4_DST_PORT, PROTOCOL, L7_PROTO)
    mitre_technique  →  x: Tensor[N_mitre, 1]   int64    (technique index, N_mitre ≤ 9)

Edge types
    (ip,           communicates_with,  ip)               [src_ip,  dst_ip]
    (ip,           generates,          flow_session)      [src_ip,  flow_idx]
    (flow_session, uses,               service)           [flow_idx, svc_idx]
    (flow_session, maps_to,            mitre_technique)   [flow_idx, mitre_idx]
                                                          ↑ benign flows excluded

═══════════════════════════════════════════════════════════════════════════════
ARCHITECTURE
═══════════════════════════════════════════════════════════════════════════════
  raw features (per node type, variable dims)
      │
      ▼
  Input Projection  →  all node types projected to hidden_dim=64
  (Linear + ELU per type; mitre_technique uses nn.Embedding instead)
      │
      ▼
  Layer 1 — HeteroConv
  (separate GATConv per edge type, 4 heads × 64 dims → 256, concat)
      │
      ▼
  Projection + ELU + Dropout(0.3)  →  hidden_dim=64
      │  (save as h1 for residual)
      ▼
  Layer 2 — HeteroConv
  (separate GATConv per edge type, 1 head × 32 dims)
      │
      ▼
  Residual Add:  ELU( h2 + Linear(h1 → 32) )
      │
      ▼
  Classifier  →  Dropout(0.3) → Linear(32 → 2)
  applied to flow_session nodes only  (they carry labels)
      │
      ▼
  logits: Tensor[N_flow, 2]          ← CONTRACT: raw scores, NOT softmax

═══════════════════════════════════════════════════════════════════════════════
CONTRACT COMPLIANCE  (interface_contracts.md §Contract 2)
═══════════════════════════════════════════════════════════════════════════════
  forward()  returns  logits: Tensor[N_flow, 2]   (raw, no softmax)
  loss()     takes    logits + data['flow_session'].y
  predict()  returns  {'preds', 'probs', 'conf'}  (for xAI threshold 0.85)

═══════════════════════════════════════════════════════════════════════════════
IMPORTANT NOTES
═══════════════════════════════════════════════════════════════════════════════
  1.  mitre_technique uses nn.Embedding (NOT Linear).
      Integer index 7 ≠ "7× more" than index 1.
      Embedding learns a dense vector per ATT&CK technique (meaningful to GAT).
      num_mitre_techniques=10 covers all 9 attack categories + 0 padding.

  2.  Benign flows have NO maps_to edge (interface_contracts.md).
      build_hetero_conv() skips missing edge types gracefully — no crash.

  3.  Classification target is flow_session, NOT ip.
      ip has only 2 features (degree counts) — insufficient for classification.
      flow_session has 46 traffic features + ground-truth labels.
      IP context reaches flow_session via 'generates' edge in Layer 1.

  4.  PyTorch + PyG are NOT in requirements.txt (oversight — add before Day 3):
          torch>=2.2.0
          torch_geometric>=2.5.0
      Install:
          pip install torch==2.2.0
          pip install torch_geometric

  5.  forward() returns raw logits (not dict) to match Contract 2 exactly.
      embeddings are stored as self._last_embeddings for GNNExplainer (Day 10).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATConv, Linear
from torch_geometric.data import HeteroData


# ══════════════════════════════════════════════════════════════════════════════
# Schema constants  —  must stay in sync with interface_contracts.md
# ══════════════════════════════════════════════════════════════════════════════

NODE_TYPES = ["ip", "flow_session", "service", "mitre_technique"]

EDGE_TYPES = [
    ("ip",           "communicates_with", "ip"),
    ("ip",           "generates",         "flow_session"),
    ("flow_session", "uses",              "service"),
    ("flow_session", "maps_to",           "mitre_technique"),
]

# Raw feature dims for node types that use Linear projection
# mitre_technique is excluded here — it uses nn.Embedding (see below)
NODE_FEATURE_DIMS = {
    "ip":           2,   # in_degree, out_degree
    "flow_session": 46,  # FLOW_FEATURE_COLS (log1p-scaled float32)
    "service":      3,   # L4_DST_PORT, PROTOCOL, L7_PROTO
}

# Node type whose embeddings are classified  (carries .y labels)
CLASSIFY_NODE = "flow_session"

# Vocabulary for mitre_technique embedding
# N_mitre ≤ 9 per interface_contracts.md  →  10 covers all + index 0 (padding)
NUM_MITRE_TECHNIQUES = 10


# ══════════════════════════════════════════════════════════════════════════════
# Focal Loss
# ══════════════════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    """
    Focal Loss for binary node classification.

    Motivation (from gap analysis):
      - NF-ToN-IoT-v2 is 63.99% attack / 36.01% benign  →  class imbalance
      - FedGATSage achieves F1 < 0.20 on scanning attacks  →  rare class problem
      - Standard CrossEntropy is dominated by easy DoS examples
      Focal Loss adds (1 - p_t)^gamma to down-weight easy examples and
      force the model to focus on hard/rare misclassified samples.

    Args:
        gamma (float) : focusing parameter. 0 = standard CrossEntropy.
                        γ=2 per Lin et al. (RetinaNet, ICCV 2017).
        alpha (float) : weight for the malicious (positive) class.
                        α=0.25 balances the 63/36 split.
        reduction     : 'mean' | 'sum' | 'none'

    Reference:
        Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
        https://arxiv.org/abs/1708.02002
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma     = gamma
        self.alpha     = alpha
        self.reduction = reduction

    def forward(
        self,
        logits:  torch.Tensor,   # (N, 2)  raw classifier scores
        targets: torch.Tensor,   # (N,)    int64  {0=benign, 1=malicious}
    ) -> torch.Tensor:
        """
        Returns scalar focal loss (if reduction='mean').
        """
        # Per-sample cross-entropy, no reduction
        ce = F.cross_entropy(logits, targets, reduction="none")   # (N,)

        # Softmax probability of the ground-truth class
        probs = F.softmax(logits, dim=-1)                         # (N, 2)
        p_t   = probs.gather(1, targets.unsqueeze(1)).squeeze(1)  # (N,)

        # Alpha weight:  alpha for malicious (1),  1-alpha for benign (0)
        alpha_t = torch.where(
            targets == 1,
            torch.full_like(p_t, self.alpha),
            torch.full_like(p_t, 1.0 - self.alpha),
        )

        # Focal weight: down-weight easy (high p_t) samples
        loss = alpha_t * (1.0 - p_t) ** self.gamma * ce          # (N,)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss                                                # (N,)


# ══════════════════════════════════════════════════════════════════════════════
# HeteroConv builder
# ══════════════════════════════════════════════════════════════════════════════

def _build_hetero_conv(
    in_dims:    dict,   # {node_type: feature_dim}  for source nodes
    out_dim:    int,    # output dim PER HEAD
    heads:      int,
    edge_types: list,
    attn_drop:  float = 0.0,
) -> HeteroConv:
    """
    Build one HeteroConv layer: a separate GATConv per edge type.

    Skips any edge type whose source node type is absent from in_dims
    (handles benign flows having no maps_to edge cleanly).

    aggr="sum":
        When a node receives messages from multiple edge types simultaneously,
        their contributions are summed.  "mean" would lose magnitude signal;
        "cat" would double dims at each layer.  Sum is standard for CTI graphs.
    """
    conv_dict = {}
    for (src, rel, dst) in edge_types:
        if src not in in_dims:
            continue
        conv_dict[(src, rel, dst)] = GATConv(
            in_channels   = in_dims[src],
            out_channels  = out_dim,
            heads         = heads,
            dropout       = attn_drop,
            add_self_loops= False,   # no self-loops across heterogeneous types
            concat        = True,    # concat heads  →  out_dim * heads
        )
    return HeteroConv(conv_dict, aggr="sum")


# ══════════════════════════════════════════════════════════════════════════════
# Main Model
# ══════════════════════════════════════════════════════════════════════════════

class FedShieldRGAT(nn.Module):
    """
    2-layer edge-typed Relational GAT for heterogeneous CTI node classification.

    Classifies flow_session nodes as benign (0) or malicious (1).

    Args:
        num_mitre_techniques (int) : embedding vocabulary size.
                                     Default 10  (9 attack types + 0 padding).
                                     Confirm with M1 after graph construction.
        hidden_dim (int)           : projected dim + per-head dim in Layer 1 (default 64)
        out_dim (int)              : output dim after Layer 2 (default 32)
        heads (int)                : attention heads in Layer 1 (default 4)
        dropout (float)            : feature dropout rate (default 0.3)
        num_classes (int)          : 2  (benign / malicious)
    """

    def __init__(
        self,
        num_mitre_techniques: int   = NUM_MITRE_TECHNIQUES,
        hidden_dim:           int   = 64,
        out_dim:              int   = 32,
        heads:                int   = 4,
        dropout:              float = 0.3,
        num_classes:          int   = 2,
    ):
        super().__init__()

        self.dropout    = dropout
        self.hidden_dim = hidden_dim
        self.out_dim    = out_dim

        # ── mitre_technique Embedding ────────────────────────────────────────
        # Integer index → dense vector of size hidden_dim.
        # Must use Embedding, not Linear:
        #   - index 7 does NOT mean "7× more malicious" than index 1
        #   - Embedding learns a distinct representation per ATT&CK technique
        # padding_idx=0 → technique index 0 maps to all-zeros (reserved for
        # "unknown / benign" — benign flows have no maps_to edge anyway)
        self.mitre_embedding = nn.Embedding(
            num_embeddings = num_mitre_techniques,
            embedding_dim  = hidden_dim,
            padding_idx    = 0,
        )

        # ── Input Projections ────────────────────────────────────────────────
        # Each node type has a different raw feature dim (2 / 46 / 3).
        # Project all to hidden_dim (64) so GATConv sees a uniform input size.
        # mitre_technique is handled by the Embedding above.
        self.input_proj = nn.ModuleDict({
            ntype: nn.Sequential(
                Linear(fdim, hidden_dim, bias=True),
                nn.ELU(),
            )
            for ntype, fdim in NODE_FEATURE_DIMS.items()
        })

        # After projection / embedding: all node types → hidden_dim (64)
        proj_dims = {ntype: hidden_dim for ntype in NODE_TYPES}

        # ── Layer 1: 4-head HeteroConv ───────────────────────────────────────
        # Output per node type:  hidden_dim * heads  =  64 * 4  =  256
        self.conv1 = _build_hetero_conv(
            in_dims    = proj_dims,
            out_dim    = hidden_dim,      # per head
            heads      = heads,
            edge_types = EDGE_TYPES,
            attn_drop  = 0.1,            # light attention dropout inside GAT
        )
        conv1_out_dim = hidden_dim * heads   # 256

        # Project conv1 output → hidden_dim (64)
        # Needed for: (a) Layer 2 input, (b) residual connection
        self.proj1 = nn.ModuleDict({
            ntype: nn.Sequential(
                Linear(conv1_out_dim, hidden_dim, bias=False),
                nn.ELU(),
            )
            for ntype in NODE_TYPES
        })

        # ── Layer 2: 1-head HeteroConv ───────────────────────────────────────
        # Output per node type:  out_dim * 1  =  32
        self.conv2 = _build_hetero_conv(
            in_dims    = {ntype: hidden_dim for ntype in NODE_TYPES},
            out_dim    = out_dim,
            heads      = 1,
            edge_types = EDGE_TYPES,
            attn_drop  = 0.0,
        )

        # ── Residual Projection ──────────────────────────────────────────────
        # Project h1 (hidden_dim=64) → out_dim (32) to match h2 for residual add
        self.res_proj = nn.ModuleDict({
            ntype: Linear(hidden_dim, out_dim, bias=False)
            for ntype in NODE_TYPES
        })

        # ── Classifier Head ──────────────────────────────────────────────────
        # Applied to flow_session nodes only.
        # Contract: outputs raw logits (N_flow, 2) — caller applies softmax.
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            Linear(out_dim, num_classes),
        )

        # ── Loss ─────────────────────────────────────────────────────────────
        self.focal_loss = FocalLoss(gamma=2.0, alpha=0.25)

        # Storage for last-run embeddings (used by GNNExplainer on Day 10)
        # Populated in forward(), read by xai_explain.py
        self._last_embeddings: dict = {}

    # ── Forward Pass ─────────────────────────────────────────────────────────

    def forward(self, data: HeteroData) -> torch.Tensor:
        """
        Forward pass through 2-layer R-GAT.

        CONTRACT (interface_contracts.md §Contract 2):
            Returns logits: Tensor[N_flow, 2]  — raw scores, NOT softmax.
            Caller applies F.softmax(logits, dim=1) for probabilities.

        Args:
            data (HeteroData) : output of graph_builder.py.
                Required tensors:
                    data['ip'].x                                    (N_ip, 2)
                    data['flow_session'].x                          (N_flow, 46)
                    data['service'].x                               (N_svc, 3)
                    data['mitre_technique'].x                       (N_mitre, 1)  int64
                    data['ip','communicates_with','ip'].edge_index  (2, E1)
                    data['ip','generates','flow_session'].edge_index(2, E2)
                    data['flow_session','uses','service'].edge_index(2, E3)
                    data['flow_session','maps_to','mitre_technique'].edge_index (2, E4)
                        ↑ may be absent if all flows in batch are benign — handled

        Returns:
            logits : Tensor[N_flow, 2]   raw classifier scores
        """

        # ── Step 1: Project all node types to hidden_dim (64) ────────────────

        x_dict: dict[str, torch.Tensor] = {}

        # Linear-projected node types
        for ntype, proj in self.input_proj.items():
            if ntype in data.node_types:
                x_dict[ntype] = proj(data[ntype].x.float())    # (N, 64)

        # mitre_technique: embedding lookup
        if "mitre_technique" in data.node_types:
            idx = data["mitre_technique"].x.long().squeeze(-1)  # (N_mitre,)
            x_dict["mitre_technique"] = self.mitre_embedding(idx)  # (N_mitre, 64)

        # ── Step 2: Collect edge indices for present edge types ───────────────
        # Gracefully skips missing edge types (e.g. maps_to absent for benign-only batches)

        edge_index_dict: dict = {}
        for key in EDGE_TYPES:
            if key in data.edge_types:
                edge_index_dict[key] = data[key].edge_index

        # ── Step 3: Layer 1  —  4-head HeteroConv ────────────────────────────

        h1_raw = self.conv1(x_dict, edge_index_dict)           # {ntype: (N, 256)}

        h1_dict: dict[str, torch.Tensor] = {}
        for ntype, h in h1_raw.items():
            h1_dict[ntype] = F.dropout(
                self.proj1[ntype](h),                          # (N, 64)
                p        = self.dropout,
                training = self.training,
            )

        # ── Step 4: Layer 2  —  1-head HeteroConv ────────────────────────────

        h2_dict = self.conv2(h1_dict, edge_index_dict)         # {ntype: (N, 32)}

        # ── Step 5: Residual connection ───────────────────────────────────────
        #   out = ELU( h2  +  proj(h1) )
        # Residual preserves gradient flow and stabilises training depth-2 graphs.

        out_dict: dict[str, torch.Tensor] = {}
        for ntype, h2 in h2_dict.items():
            if ntype in h1_dict:
                res = self.res_proj[ntype](h1_dict[ntype])     # (N, 32)
                out_dict[ntype] = F.elu(h2 + res)
            else:
                out_dict[ntype] = F.elu(h2)

        # Cache embeddings for GNNExplainer (Day 10 — xai_explain.py)
        self._last_embeddings = out_dict

        # ── Step 6: Classify flow_session nodes ───────────────────────────────

        logits = self.classifier(out_dict[CLASSIFY_NODE])      # (N_flow, 2)

        return logits   # raw scores — caller applies softmax if needed

    # ── Loss ─────────────────────────────────────────────────────────────────

    def loss(self, logits: torch.Tensor, data: HeteroData) -> torch.Tensor:
        """
        Compute focal loss using labels from data['flow_session'].y.

        Labels are read from the HeteroData object directly (as per Contract 1:
        flow_session.y is int64, 0=benign, 1=attack).

        Args:
            logits : Tensor[N_flow, 2]  from forward()
            data   : HeteroData         same object passed to forward()
        Returns:
            scalar focal loss
        """
        labels = data[CLASSIFY_NODE].y.long()    # (N_flow,)  int64
        return self.focal_loss(logits, labels)

    # ── Inference Helper ──────────────────────────────────────────────────────

    @torch.no_grad()
    def predict(self, data: HeteroData) -> dict:
        """
        Inference-only forward pass.

        Used by:
          - eval scripts  (baseline_eval.py, federated_eval.py)
          - xAI module    (xai_explain.py, Day 10) via conf > 0.85 threshold

        Returns:
            dict with keys:
                'logits' : Tensor[N_flow, 2]   raw scores
                'probs'  : Tensor[N_flow, 2]   softmax probabilities
                'preds'  : Tensor[N_flow]       predicted class {0, 1}
                'conf'   : Tensor[N_flow]       confidence of predicted class
                                                 used by xAI: conf > 0.85
        """
        self.eval()
        logits = self.forward(data)                             # (N_flow, 2)
        probs  = F.softmax(logits, dim=-1)                     # (N_flow, 2)
        preds  = probs.argmax(dim=-1)                          # (N_flow,)
        conf   = probs.max(dim=-1).values                      # (N_flow,)
        return {
            "logits": logits,
            "probs":  probs,
            "preds":  preds,
            "conf":   conf,
        }

    # ── Utility: parameter count ──────────────────────────────────────────────

    def count_parameters(self) -> int:
        """Returns total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ══════════════════════════════════════════════════════════════════════════════
# Smoke Test
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Smoke test using dummy HeteroData that matches interface_contracts.md exactly.

    Run:
        python model/model.py

    Expected output (values will vary):
        Model instantiated OK
        Trainable parameters: <int>
        ── Forward pass ──
        Logits shape  : torch.Size([200, 2])    ← N_flow=200, 2 classes
        Loss          : <float>
        ── Inference ──
        Preds shape   : torch.Size([200])
        High-conf malicious nodes (conf > 0.85): <int>
        ── Embeddings (for xAI) ──
        flow_session embed shape: torch.Size([200, 32])
        ── All checks passed ──
    """

    print("Building dummy HeteroData (matching interface_contracts.md)...")

    data = HeteroData()

    # ── Node features ─────────────────────────────────────────────────────────
    N_ip, N_flow, N_svc, N_mitre = 150, 200, 30, 9

    data["ip"].x              = torch.randn(N_ip,   2)                    # float32
    data["flow_session"].x    = torch.randn(N_flow, 46)                   # float32, log1p-scaled
    data["flow_session"].y    = torch.randint(0, 2, (N_flow,))            # int64 labels
    data["service"].x         = torch.randn(N_svc,  3)                    # float32
    data["mitre_technique"].x = torch.randint(1, N_mitre + 1, (N_mitre, 1))  # int64 indices

    # ── Edge indices ──────────────────────────────────────────────────────────
    # communicates_with: ip → ip
    data["ip", "communicates_with", "ip"].edge_index = torch.stack([
        torch.randint(0, N_ip,   (400,)),
        torch.randint(0, N_ip,   (400,)),
    ])

    # generates: ip → flow_session  (one edge per flow)
    data["ip", "generates", "flow_session"].edge_index = torch.stack([
        torch.randint(0, N_ip,   (N_flow,)),
        torch.arange(N_flow),                  # each flow has exactly one source IP
    ])

    # uses: flow_session → service  (one edge per flow)
    data["flow_session", "uses", "service"].edge_index = torch.stack([
        torch.arange(N_flow),
        torch.randint(0, N_svc, (N_flow,)),
    ])

    # maps_to: flow_session → mitre_technique  (attack flows only — ~64% of flows)
    n_attack = int(N_flow * 0.64)
    attack_flow_idx = torch.randperm(N_flow)[:n_attack]
    data["flow_session", "maps_to", "mitre_technique"].edge_index = torch.stack([
        attack_flow_idx,
        torch.randint(0, N_mitre, (n_attack,)),
    ])

    # ── Instantiate model ─────────────────────────────────────────────────────
    model = FedShieldRGAT(
        num_mitre_techniques = 10,
        hidden_dim           = 64,
        out_dim              = 32,
        heads                = 4,
        dropout              = 0.3,
    )
    print("Model instantiated OK")
    print(f"Trainable parameters: {model.count_parameters():,}")

    # ── Forward pass ──────────────────────────────────────────────────────────
    model.train()
    logits = model.forward(data)
    print("\n── Forward pass ──")
    print("Logits shape  :", logits.shape)                     # (200, 2)
    assert logits.shape == (N_flow, 2), "Logits shape mismatch!"

    loss_val = model.loss(logits, data)
    print("Loss          :", round(loss_val.item(), 4))

    # ── Backward pass (gradient check) ───────────────────────────────────────
    loss_val.backward()
    print("Backward pass : OK  (gradients computed)")

    # ── Inference ─────────────────────────────────────────────────────────────
    out = model.predict(data)
    print("\n── Inference ──")
    print("Preds shape   :", out["preds"].shape)               # (200,)
    high_conf = (out["conf"] > 0.85).sum().item()
    print(f"High-conf malicious nodes (conf > 0.85): {high_conf}")

    # ── Embeddings for xAI ────────────────────────────────────────────────────
    print("\n── Embeddings (for xAI, Day 10) ──")
    for ntype, emb in model._last_embeddings.items():
        print(f"  {ntype:20s}: {emb.shape}")

    print("\n── All checks passed ──")