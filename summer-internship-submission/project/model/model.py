"""
model/model.py
FedShield-CTI  —  2-Layer Edge-Typed Relational GNN (backbone-parameterized)
Owner: M2 (AI/ML)

Architecture
------------
Layer 1 : HeteroConv wrapping {GATv2Conv | SAGEConv | GraphConv} per edge type
          R-GAT: 4 attention heads, 64 hidden dims/head, ELU, dropout=0.3
          GCN/SAGE: 64 hidden dims (no heads), ELU, dropout=0.3
Layer 2 : HeteroConv wrapping the same backbone per edge type
          R-GAT: 1 head, 32 hidden dims, residual from Layer-1 output
          GCN/SAGE: 32 hidden dims, residual from Layer-1 output
Classifier: Linear(32 → 2) on flow_session nodes only
Loss: per-org class-weighted cross-entropy — handled in local_train.py
      (matches M1's baseline/federated eval; auto-alpha focal is kept available
       in local_train.py but is no longer the default)

Key design notes
----------------
* `backbone` param ("gat" | "sage" | "gcn") selects the per-edge-type conv
  operator. The surrounding skeleton (input projection, 2-layer HeteroConv,
  residual, classifier, dropout, hidden dims) is held IDENTICAL across
  backbones so that Day-7 ablation results isolate the conv operator as the
  only variable. Do not introduce backbone-specific hidden-dim or dropout
  changes without updating all three in eval/m2_aiml/backbone_ablation.py.

* R-GAT ("gat", default) implements per-relation W_r and attention vector
  a_r by giving each edge type its own GATv2Conv instance inside HeteroConv.
  GATv2 (Brody et al., 2022, arXiv:2105.14491) provides *dynamic* attention
  (strictly more expressive than GAT v1's static attention) and matches the
  GATv2Conv backbone M1 uses in eval/m1_cyber/baseline_eval.py. Equivalent to
  the relational variant in Busbridge et al. (2019) arXiv:1904.05811, aligned
  with HGT-style (Hu et al., 2020 arXiv:2003.01332) per-type projections.

* "sage" uses GraphSAGE (Hamilton et al., 2017, arXiv:1706.02216) mean
  aggregation per edge type — no attention, no heads.

* "gcn" uses GraphConv (Morris et al., 2019, arXiv:1810.02244) — a
  non-attention, fixed-weight neighbor-sum operator — as the no-attention
  baseline per edge type. PyG's literal GCNConv cannot run on this graph at
  all: it hard-rejects bipartite/cross-node-type message passing, and 3 of
  our 4 edge types are cross-type. GraphConv is PyG's own recommended
  substitute in that situation and is the standard "vanilla GCN-style"
  baseline used for heterogeneous graphs in the GNN literature.

* Node types in M1's built graph (4): ip (2), flow_session (46 for v3 / 38 for
  v2), service (3), mitre_technique (1, edge-less / aux). Feature dims are read
  dynamically — never hardcoded.

* Edge types are read from the graph at runtime, NOT hardcoded. M1's v3 graph
  carries 3 semantic relations plus their reverses (so flow nodes can aggregate
  from shared IPs and services — only `generates` points into flows otherwise):
    (ip, communicates_with, ip)      (ip, rev_communicates_with, ip)
    (ip, generates, flow_session)    (flow_session, rev_generates, ip)
    (flow_session, uses, service)    (service, rev_uses, flow_session)
  The label-leak edge (flow_session, maps_to, mitre_technique) is NOT a model
  input (see LEAK_EDGE_RELATIONS); MITRE nodes are feature-only with no edges.

* _last_embeddings is populated after every forward() call — required by
  Contract 4 (xAI / GNNExplainer) and Contract 9. NOTE: xAI (GNNExplainer)
  is only meaningful run against the "gat" backbone since attention-based
  edge masks are the explanation mechanism — GCN/SAGE backbones are for
  Table 2 ablation only, not for xAI handoff.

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
from torch_geometric.nn import HeteroConv, GATv2Conv, SAGEConv, GraphConv, Linear

VALID_BACKBONES = ("gat", "sage", "gcn")

# Relation names (edge_type[1]) that must NEVER be a model input because they leak
# the label into message passing. `maps_to` (flow -> MITRE) had exactly one edge
# per attack flow and none for benign flows, so the topology encodes the label.
# M1's PyG v3 graph already excludes it; denying it here keeps the model safe even
# if pointed at an older graph that still carries it.
LEAK_EDGE_RELATIONS = {"maps_to"}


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
    2-layer edge-typed relational GNN for heterogeneous CTI graph classification.
    Backbone-parameterized: "gat" (default, R-GAT / Contract-4 production model),
    "sage" (GraphSAGE), or "gcn" (vanilla GCN) — for Day-7 backbone ablation
    (Table 2). Class name kept as FedShieldRGAT for backward compatibility with
    Contract 4/5/6 callers; the production federated pipeline always uses the
    default backbone="gat".

    Node feature dims are inferred dynamically from the input HeteroData at
    first forward() call (lazy init pattern).  After init, dims are fixed.

    Usage
    -----
    >>> model = FedShieldRGAT()                      # backbone="gat" (production)
    >>> model_sage = FedShieldRGAT(backbone="sage")   # ablation
    >>> model_gcn  = FedShieldRGAT(backbone="gcn")    # ablation
    >>> logits = model(data)                    # Tensor[N_flow, 2]
    >>> out    = model.predict(data)            # dict with logits/probs/preds/conf
    """

    # Reference list of the semantic model relations (DOCUMENTATION ONLY). The
    # model builds convs from the graph's ACTUAL edge_types at runtime (see
    # _make_conv_dict), so reverse edges (rev_*) added by M1's graph_builder are
    # picked up automatically and the label-leak `maps_to` edge is excluded via
    # LEAK_EDGE_RELATIONS — no need to edit this list when the schema changes.
    # ⚠️  If M1 adds node/edge types, just notify M4/M5; nothing here must change.
    MODEL_RELATIONS: tuple[str, ...] = ("communicates_with", "generates", "uses")

    # Classification target node type (only flow_session nodes get labels)
    TARGET_NODE: str = "flow_session"

    def __init__(
        self,
        hidden_dim_l1: int = 64,   # hidden dim for Layer-1 conv
        hidden_dim_l2: int = 32,   # hidden dim for Layer-2 conv (= embedding dim)
        heads_l1: int = 4,         # attention heads Layer 1 (GAT backbone only)
        heads_l2: int = 1,         # attention heads Layer 2 (GAT backbone only)
        dropout: float = 0.3,
        num_classes: int = 2,
        backbone: str = "gat",     # "gat" | "sage" | "gcn" — Day-7 ablation switch
    ):
        super().__init__()
        if backbone not in VALID_BACKBONES:
            raise ValueError(
                f"backbone must be one of {VALID_BACKBONES}, got {backbone!r}"
            )
        self.hidden_dim_l1 = hidden_dim_l1
        self.hidden_dim_l2 = hidden_dim_l2
        self.heads_l1 = heads_l1
        self.heads_l2 = heads_l2
        self.dropout = dropout
        self.num_classes = num_classes
        self.backbone = backbone

        # Lazy-init flag: projection + conv layers built on first forward()
        self._initialized = False

        # Populated after every forward() — required by Contract 4 / xAI
        self._last_embeddings: dict[str, Tensor] = {}

    # ------------------------------------------------------------------
    # Lazy initialization: build layers once we know the input feature dims
    # ------------------------------------------------------------------

    def _make_conv_dict(self, in_dim: int, out_dim: int, heads: int, concat: bool) -> dict:
        """
        Build the {edge_type: conv_layer} dict for one HeteroConv layer,
        branching on self.backbone. Kept as one helper so Layer 1 and
        Layer 2 construction can't drift out of sync with each other.

        Args:
            in_dim : input channels for this layer (same for all edge types,
                     since input_proj / Layer-1 output is a shared width)
            out_dim: out_channels PER HEAD for "gat" (so concat output =
                     out_dim * heads); out_channels directly for "sage"/"gcn"
                     (no heads concept)
            heads  : attention heads (ignored for "sage"/"gcn")
            concat : whether GAT concatenates head outputs (ignored for
                     "sage"/"gcn", which have a single implicit "head")
        """
        conv_dict = {}
        # Build a conv for every edge type ACTUALLY present in the graph (so the
        # rev_* edges M1 added are used), skipping any label-leak relation. Sorted
        # for deterministic module ordering across runs.
        for etype in sorted(self._edge_types_present):
            if etype[1] in LEAK_EDGE_RELATIONS:
                continue
            same_type = (etype[0] == etype[2])  # self-loops only valid same→same

            if self.backbone == "gat":
                conv_dict[etype] = GATv2Conv(
                    in_channels=in_dim,
                    out_channels=out_dim,
                    heads=heads,
                    dropout=self.dropout,
                    add_self_loops=same_type,
                    concat=concat,
                )
            elif self.backbone == "sage":
                # SAGEConv has no heads/concat/add_self_loops args — mean
                # aggregation over neighbors is the GraphSAGE default and
                # is left at its PyG default ("mean").
                conv_dict[etype] = SAGEConv(
                    in_channels=in_dim,
                    out_channels=out_dim,
                )
            elif self.backbone == "gcn":
                # NOTE: PyG's GCNConv hard-rejects bipartite (cross-node-type)
                # message passing — it raises ValueError on tuple input,
                # regardless of add_self_loops. Since 3 of our 4 edge types
                # are cross-type (ip->flow_session, flow_session->service,
                # flow_session->mitre_technique), literal GCNConv cannot run
                # on this graph at all. We use GraphConv (Morris et al. 2019,
                # arXiv:1810.02244) instead: a non-attention, fixed-weight
                # neighbor-sum aggregation — the standard PyG substitute for
                # GCN-style baselines on heterogeneous/bipartite graphs, and
                # what PyG itself recommends when GCNConv rejects an edge
                # type. This keeps the "gcn" arm a true no-attention control
                # while preserving the identical-skeleton requirement across
                # all three backbones (PyG's GCNConv would otherwise force a
                # crippled subgraph, invalidating the ablation).
                conv_dict[etype] = GraphConv(
                    in_channels=in_dim,
                    out_channels=out_dim,
                    aggr="add",
                )
            else:  # pragma: no cover — guarded in __init__
                raise ValueError(f"Unknown backbone {self.backbone!r}")
        return conv_dict

    def _lazy_init(self, data: HeteroData) -> None:
        """Build projection + HeteroConv layers from actual graph feature dims."""

        in_dims: dict[str, int] = {
            ntype: data[ntype].x.shape[1]
            for ntype in data.node_types
            if hasattr(data[ntype], "x") and data[ntype].x is not None
        }
        self._edge_types_present = set(data.edge_types)
        # Edge types the model actually message-passes over (present minus leaks).
        self._built_edge_types = [
            et for et in sorted(self._edge_types_present)
            if et[1] not in LEAK_EDGE_RELATIONS
        ]

        # ---- Input projections (one per node type) -------------------------
        # Projects each node type to hidden_dim_l1 so Layer-1 conv sees
        # the same width for all node types, regardless of backbone.
        self.input_proj = NodeTypeProjection(in_dims, self.hidden_dim_l1)

        # ---- Layer 1 ---------------------------------------------------------
        if self.backbone == "gat":
            # out_channels per head so concat output = hidden_dim_l1
            l1_out = self.hidden_dim_l1 // self.heads_l1   # 16
            l1_heads, l1_concat = self.heads_l1, True
        else:
            # sage/gcn: out_channels IS the layer width directly, no heads
            l1_out = self.hidden_dim_l1                    # 64
            l1_heads, l1_concat = 1, False

        self.conv1 = HeteroConv(
            self._make_conv_dict(self.hidden_dim_l1, l1_out, l1_heads, l1_concat),
            aggr="sum",
        )
        # After Layer 1: every node type has dim = hidden_dim_l1 regardless
        # of backbone (concat=True recovers this for GAT; sage/gcn already
        # output hidden_dim_l1 directly).

        # ---- Layer 2 -----------------------------------------------------
        # Residual: Layer-1 output (hidden_dim_l1) is added to Layer-2 output
        # (hidden_dim_l2). We project the residual to match hidden_dim_l2.
        if self.backbone == "gat":
            l2_out = self.hidden_dim_l2                    # 32, single head, no concat inflation
            l2_heads, l2_concat = self.heads_l2, False
        else:
            l2_out = self.hidden_dim_l2                    # 32
            l2_heads, l2_concat = 1, False

        self.conv2 = HeteroConv(
            self._make_conv_dict(self.hidden_dim_l1, l2_out, l2_heads, l2_concat),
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

        # ---- Collect input node features -----------------------------------
        # M1's v3 graph already stores all node features as float32 (ip degrees
        # log1p+z-scored, flow features z-scored, service z-scored). The .float()
        # cast is a harmless safety net (no-op on float input) that also keeps
        # the model robust to older int64-feature graphs.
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
                f"FedShieldRGAT(backbone={self.backbone}, hidden_l1={self.hidden_dim_l1}, "
                f"hidden_l2={self.hidden_dim_l2}, heads=[{self.heads_l1},{self.heads_l2}]"
                f" — NOT YET INITIALIZED)"
            )
        return (
            f"FedShieldRGAT(\n"
            f"  backbone={self.backbone}\n"
            f"  hidden_l1={self.hidden_dim_l1}, heads_l1={self.heads_l1 if self.backbone == 'gat' else 'n/a'}\n"
            f"  hidden_l2={self.hidden_dim_l2}, heads_l2={self.heads_l2 if self.backbone == 'gat' else 'n/a'}\n"
            f"  dropout={self.dropout}\n"
            f"  edge_types={[et[1] for et in self._built_edge_types]}\n"
            f"  params={self.count_parameters():,}\n"
            f")"
        )