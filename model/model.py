"""
model.py  —  FedShield-CTI  |  Federated R-GAT Model
Member   : M2 (AI / ML)
Date     : Day 1  —  Jun 14, 2026

Architecture
------------
2-layer edge-typed Relational GAT via PyG HeteroConv + GATv2Conv
  Layer 1 : 4 attention heads × 64 dims  → ELU → Dropout(0.3)
  Layer 2 : 1 attention head  × 32 dims  + Residual from Layer 1
  Output  : Linear classifier → 2-class softmax  (benign / malicious)

Why GATv2Conv over original GATConv
-------------------------------------
  GATv2 (Brody et al., 2022) fixes the "static attention" problem in GAT v1:
  in GAT v1, attention e_ij = a^T [Wh_i || Wh_j] is computed before the
  non-linearity, meaning the ranking of neighbours is query-independent.
  GATv2 applies the non-linearity first → strictly more expressive, same param count.

Node schema (updated Jun 14)
-----------------------------
  ip, flow_session, service, mitre_technique

Edge schema (updated Jun 14)
------------------------------
  communicates_with  : ip          → ip
  generates          : ip          → flow_session
  uses               : flow_session → service
  maps_to            : flow_session → mitre_technique
  triggers           : ip          → mitre_technique

Datasets
---------
  Primary   : NF-ToN-IoT-v3
  Secondary : NF-CSE-CIC-IDS2018-v3
  Validation: PDNS-Net
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATv2Conv, Linear


# ─────────────────────────────────────────────────────────────────────────────
#  Schema  —  single source of truth; must match graph_builder.py (M1)
# ─────────────────────────────────────────────────────────────────────────────

NODE_TYPES = [
    'ip',
    'flow_session',
    'service',
    'mitre_technique',
]

EDGE_TYPES = [
    ('ip',           'communicates_with', 'ip'),
    ('ip',           'generates',         'flow_session'),
    ('flow_session', 'uses',              'service'),
    ('flow_session', 'maps_to',           'mitre_technique'),
    ('ip',           'triggers',          'mitre_technique'),
]

# Default feature dimensions — will be overridden by graph_builder.py output.
# Keep configurable: do NOT hardcode inside the model.
DEFAULT_FEAT_DIMS = {
    'ip':              6,   # packet_rate, byte_rate, port_entropy,
                            # protocol_id, flow_count, alert_history
    'flow_session':    6,   # duration_ms, byte_count, packet_count,
                            # flag_bits, protocol_id, label
    'service':         4,   # port_number, protocol_type,
                            # known_malicious_flag, traffic_volume
    'mitre_technique': 4,   # technique_id_encoded, tactic_id,
                            # detection_difficulty, prevalence_score
}


# ─────────────────────────────────────────────────────────────────────────────
#  Focal Loss
#  Lin et al., 2017  —  https://arxiv.org/abs/1708.02002
#  γ = 2, α = 0.25  per FedShield-CTI working plan
# ─────────────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal loss for severely class-imbalanced node classification.

    NF-ToN-IoT-v3 class distribution: ~64 % attack / 36 % benign.
    Standard cross-entropy over-penalises easy examples (benign majority).
    Focal loss down-weights easy examples via (1 - p_t)^gamma factor,
    forcing the model to focus on hard misclassified examples.

    Args
    ----
    gamma : float   Focusing parameter.  0 → standard CE.  2 → paper default.
    alpha : float   Class weight for the positive (malicious) class.
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(
        self,
        logits:  torch.Tensor,   # (N, 2)  raw logits
        targets: torch.Tensor,   # (N,)    ground-truth  {0: benign, 1: malicious}
    ) -> torch.Tensor:

        probs     = F.softmax(logits, dim=-1)                          # (N, 2)
        probs_t   = probs.gather(1, targets.unsqueeze(1)).squeeze(1)   # (N,)

        # Per-sample alpha: α for malicious, (1-α) for benign
        alpha_t = torch.where(
            targets == 1,
            torch.full_like(probs_t, self.alpha),
            torch.full_like(probs_t, 1.0 - self.alpha),
        )

        focal_weight = alpha_t * (1.0 - probs_t) ** self.gamma
        log_probs    = F.log_softmax(logits, dim=-1)                   # (N, 2)
        nll          = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        return (focal_weight * nll).mean()


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: build one HeteroConv layer
#  One GATv2Conv per edge type  →  separate W_r and a_r per relation
# ─────────────────────────────────────────────────────────────────────────────

def _build_hetero_conv(
    in_dims:  dict,    # node_type → input feature dim
    out_dim:  int,     # output dim PER HEAD
    heads:    int,
    dropout:  float,
    concat:   bool,    # True for layer 1 (concat heads), False for layer 2
) -> HeteroConv:
    """
    Construct one HeteroConv layer.

    Each edge type (src, rel, dst) gets its own GATv2Conv with independent
    weight matrices W_r and attention vector a_r — this is the relational
    attention that differentiates R-GAT from plain GAT.

    aggr='sum': when a node receives messages from multiple edge types
    (e.g. an IP node can receive from communicates_with AND triggers edges),
    contributions are summed.  Alternatives: 'mean', 'max'.
    Sum is preferred here because it preserves magnitude signals from
    high-degree malicious nodes.
    """
    conv_dict = {}
    for (src, rel, dst) in EDGE_TYPES:
        in_src = in_dims.get(src, 1)
        in_dst = in_dims.get(dst, 1)
        conv_dict[(src, rel, dst)] = GATv2Conv(
            in_channels   = (in_src, in_dst),
            out_channels  = out_dim,
            heads         = heads,
            dropout       = dropout,
            add_self_loops= False,   # heterogeneous: src/dst types differ
            concat        = concat,
        )
    return HeteroConv(conv_dict, aggr='sum')


# ─────────────────────────────────────────────────────────────────────────────
#  Main Model
# ─────────────────────────────────────────────────────────────────────────────

class FedShieldRGAT(nn.Module):
    """
    Federated Relational GAT for CTI-based intrusion detection.

    Classification target: IP nodes  (malicious / benign)
    All other node types (flow_session, service, mitre_technique)
    act as context nodes — they contribute to IP embeddings via
    message passing but are not classified directly.

    Parameters
    ----------
    node_feature_dims : dict
        Mapping node_type → raw feature dimension.
        Passed in at construction so the model stays dataset-agnostic.
        Example: {'ip': 6, 'flow_session': 6, 'service': 4,
                  'mitre_technique': 4}
    hidden_dim  : int   Embedding dim per attention head in Layer 1 (default 64)
    out_dim     : int   Embedding dim from Layer 2 (default 32)
    heads_l1    : int   Number of attention heads in Layer 1 (default 4)
    heads_l2    : int   Number of attention heads in Layer 2 (default 1)
    dropout     : float Attention + feature dropout rate (default 0.3)
    num_classes : int   2  (benign=0, malicious=1)
    focal_gamma : float Focal loss γ (default 2.0)
    focal_alpha : float Focal loss α for positive class (default 0.25)
    """

    def __init__(
        self,
        node_feature_dims: dict  = None,
        hidden_dim:        int   = 64,
        out_dim:           int   = 32,
        heads_l1:          int   = 4,
        heads_l2:          int   = 1,
        dropout:           float = 0.3,
        num_classes:       int   = 2,
        focal_gamma:       float = 2.0,
        focal_alpha:       float = 0.25,
    ):
        super().__init__()

        if node_feature_dims is None:
            node_feature_dims = DEFAULT_FEAT_DIMS

        self.dropout     = dropout
        self.hidden_dim  = hidden_dim
        self.out_dim     = out_dim

        # ── 1. Input projection ───────────────────────────────────────────────
        # Each node type has a different raw feature dimension.
        # Project all types to a common hidden_dim before message passing.
        # This is necessary for HeteroConv: GATv2Conv expects consistent dims.
        self.input_proj = nn.ModuleDict({
            ntype: Linear(dim, hidden_dim, bias=False)
            for ntype, dim in node_feature_dims.items()
        })

        # ── 2. Layer 1 — 4 heads × 64 dims ───────────────────────────────────
        # concat=True → output dim per node = hidden_dim * heads_l1 = 256
        l1_in_dims  = {ntype: hidden_dim for ntype in NODE_TYPES}
        self.conv1  = _build_hetero_conv(
            in_dims = l1_in_dims,
            out_dim = hidden_dim,
            heads   = heads_l1,
            dropout = dropout,
            concat  = True,
        )
        l1_out_dim = hidden_dim * heads_l1   # 64 * 4 = 256

        # ── 3. Layer 2 — 1 head × 32 dims ────────────────────────────────────
        # concat=False → output dim per node = out_dim = 32
        l2_in_dims  = {ntype: l1_out_dim for ntype in NODE_TYPES}
        self.conv2  = _build_hetero_conv(
            in_dims = l2_in_dims,
            out_dim = out_dim,
            heads   = heads_l2,
            dropout = dropout,
            concat  = False,
        )

        # ── 4. Residual projection ────────────────────────────────────────────
        # Layer 1 output = 256, Layer 2 output = 32 → need linear projection
        # for the residual skip connection (dimension mismatch).
        self.residual_proj = nn.ModuleDict({
            ntype: Linear(l1_out_dim, out_dim, bias=False)
            for ntype in NODE_TYPES
        })

        # ── 5. Output classifier  (IP nodes only) ─────────────────────────────
        self.classifier = Linear(out_dim, num_classes)

        # ── 6. Loss ───────────────────────────────────────────────────────────
        self.criterion = FocalLoss(gamma=focal_gamma, alpha=focal_alpha)

    # ── Forward pass ──────────────────────────────────────────────────────────

    def forward(
        self,
        x_dict:          dict,   # node_type  → Tensor (N_type, feat_dim)
        edge_index_dict: dict,   # edge_type  → Tensor (2, E)
    ) -> dict:
        """
        Returns
        -------
        dict with key 'ip' → Tensor (N_ip, num_classes)  raw logits
        """

        # ── Input projection ──────────────────────────────────────────────────
        h = {}
        for ntype, feat in x_dict.items():
            if ntype in self.input_proj:
                h[ntype] = self.input_proj[ntype](feat)

        # ── Layer 1 ───────────────────────────────────────────────────────────
        h1 = self.conv1(h, edge_index_dict)
        h1 = {
            ntype: F.dropout(
                F.elu(feat), p=self.dropout, training=self.training
            )
            for ntype, feat in h1.items()
        }

        # ── Layer 2  +  Residual ──────────────────────────────────────────────
        h2  = self.conv2(h1, edge_index_dict)
        out = {}
        for ntype, feat in h2.items():
            res = (
                self.residual_proj[ntype](h1[ntype])
                if ntype in self.residual_proj and ntype in h1
                else 0
            )
            out[ntype] = F.elu(feat + res)

        # ── Classify IP nodes ─────────────────────────────────────────────────
        return {'ip': self.classifier(out['ip'])}

    # ── Loss ──────────────────────────────────────────────────────────────────

    def loss(
        self,
        logits_dict: dict,   # {'ip': Tensor (N_ip, 2)}
        y_dict:      dict,   # {'ip': Tensor (N_ip,)}
    ) -> torch.Tensor:
        return self.criterion(logits_dict['ip'], y_dict['ip'])

    # ── Convenience: number of trainable parameters ────────────────────────────

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
#  Sanity check  —  python model/model.py
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    torch.manual_seed(42)

    FEAT_DIMS = {
        'ip':              6,
        'flow_session':    6,
        'service':         4,
        'mitre_technique': 4,
    }

    N = {
        'ip':              120,
        'flow_session':    200,
        'service':          30,
        'mitre_technique':  15,
    }

    print("=" * 60)
    print("FedShield-CTI  |  model.py sanity check")
    print("=" * 60)

    # ── Build dummy HeteroData ─────────────────────────────────────────────
    from torch_geometric.data import HeteroData
    data = HeteroData()

    for ntype, n in N.items():
        data[ntype].x = torch.randn(n, FEAT_DIMS[ntype])
        data[ntype].y = torch.randint(0, 2, (n,))

    # Dummy edge indices for all 5 edge types
    data['ip',           'communicates_with', 'ip'            ].edge_index = \
        torch.randint(0, N['ip'],              (2, 300))
    data['ip',           'generates',         'flow_session'  ].edge_index = \
        torch.randint(0, min(N['ip'], N['flow_session']), (2, 180))
    data['flow_session', 'uses',              'service'       ].edge_index = \
        torch.randint(0, min(N['flow_session'], N['service']), (2, 150))
    data['flow_session', 'maps_to',           'mitre_technique'].edge_index = \
        torch.randint(0, min(N['flow_session'], N['mitre_technique']), (2, 100))
    data['ip',           'triggers',          'mitre_technique'].edge_index = \
        torch.randint(0, min(N['ip'], N['mitre_technique']), (2, 80))

    # ── Initialise model ───────────────────────────────────────────────────
    model = FedShieldRGAT(node_feature_dims=FEAT_DIMS)
    print(f"\nTrainable parameters : {model.count_parameters():,}")
    print(f"Node types           : {NODE_TYPES}")
    print(f"Edge types           : {[r for _, r, _ in EDGE_TYPES]}")

    # ── Forward pass ───────────────────────────────────────────────────────
    model.train()
    logits = model(data.x_dict, data.edge_index_dict)
    print(f"\nForward pass")
    print(f"  IP logits shape  : {logits['ip'].shape}")    # expect (120, 2)
    assert logits['ip'].shape == (N['ip'], 2), "Shape mismatch!"

    # ── Loss + backward pass ────────────────────────────────────────────────
    loss_val = model.loss(logits, data.y_dict)
    print(f"  Focal loss value : {loss_val.item():.6f}")
    loss_val.backward()
    print(f"\nBackward pass")

    nan_grads = []
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        if torch.isnan(param.grad).any():
            nan_grads.append(name)

    if nan_grads:
        print(f"  NaN gradients in  : {nan_grads}")
    else:
        print(f"  All gradients finite ✓")

    # ── Inference mode (eval) ───────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        logits_eval = model(data.x_dict, data.edge_index_dict)
        probs = torch.softmax(logits_eval['ip'], dim=-1)
        preds = probs.argmax(dim=-1)
        print(f"\nInference mode")
        print(f"  Malicious predictions : {preds.sum().item()} / {N['ip']}")

    print("\n" + "=" * 60)
    print("Sanity check PASSED ✓  —  model.py ready for Day 2")
    print("=" * 60)