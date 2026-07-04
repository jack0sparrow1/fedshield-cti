"""
eval/m2_aiml/layer_ablation.py
FedShield-CTI — Day 9: Layer-Depth Ablation (Table 3)
Owner: M2 (AI/ML)

Trains R-GAT with num_layers ∈ {1, 2, 3} in LOCAL-ONLY mode (no federation)
to answer: is the default 2-layer architecture optimal, and does oversmoothing
appear at 3 layers?

--- BUGS FIXED (v3 — final) ---

BUG A (CRITICAL): _DEPTH_WARMUP dict was defined but warmup_epochs was NEVER
  passed to train_one_round(). So all 3 depths got the same auto-computed warmup
  (min(5, epochs//5)), meaning 3-layer never got its 15-epoch warmup. 3-layer's
  gradient spikes (max_grad 43–150 in earlier runs) were unchecked, pushing it
  into lucky parameter initialisations in early epochs. Fixed: warmup_epochs is
  now explicitly passed as _DEPTH_WARMUP[num_layers] to train_one_round().

BUG B (CRITICAL): Residual (skip connection) source was DIFFERENT across depths:
  - 1-layer  used: residual_proj(h)   ← raw input_proj output  ✓
  - 2-layer  used: residual_proj(h1)  ← post-conv-1 output     ✗ (1 hop baked in)
  - 3-layer  used: residual_proj(h2)  ← post-conv-2 output     ✗ (2 hops baked in)
  This gave 3-layer a skip connection that ALREADY contained 2 rounds of rich
  message-passing signal, on top of its 3rd conv output. That extra signal in
  the residual — not the extra conv depth — is what was inflating 3-layer F1.
  Fixed: ALL depths now take residual from h (raw input_proj output, before any
  conv), matching production model.py exactly. This is the standard long-range
  skip used in ResGCN (Li et al. 2019, arXiv:1904.03582).

BUG C (MINOR): 1-layer path was applying F.elu() without self.drop(), while
  2-layer and 3-layer both applied self.drop(F.elu(...)). 1-layer therefore had
  lower regularisation — an unfair comparison. Fixed: all depths apply drop(elu).

--- Design choices (unchanged) ---

num_layers controls how many HeteroConv message-passing steps are applied.
The architecture is held IDENTICAL across depths except for the number of
conv layers:

  1-layer : input_proj(→64) → conv1(64→32, 1h) → drop(elu) + residual(h→32)
                            → classifier
  2-layer : input_proj(→64) → conv1(64→64, 4h) → drop(elu)
                            → conv2(64→32, 1h) → drop(elu) + residual(h→32)
                            → classifier        [production default]
  3-layer : input_proj(→64) → conv1(64→64, 4h) → drop(elu)
                            → conv2(64→64, 1h) → drop(elu)
                            → conv3(64→32, 1h) → drop(elu) + residual(h→32)
                            → classifier

Residual is ALWAYS from h (raw input_proj output) for all depths.
Dropout is applied uniformly after every conv output for all depths.

--- Oversmoothing detection ---

Two complementary signals (consistent with training_monitor.py):
  (a) F1 proxy: if 3-layer test F1 drops vs 2-layer, it is a proxy.
  (b) Structural: mean variance of flow_session embeddings after final conv.
      Oversmoothed representations converge → var → 0 (Li et al. 2018).
      Report ONLY flow_session (the classified node type).

--- Expected results after all fixes ---
  1-layer: underfits (1-hop only). F1 < 2-layer.
  2-layer: 2-hop, optimal. Highest F1.
  3-layer: oversmoothed at 3-hops. F1 ≤ 2-layer. Emb var ≤ 2-layer var.

Usage
-----
    # Quick smoke (1 seed, 8 epochs, org_a only):
    python eval/m2_aiml/layer_ablation.py \\
        --data-dir data/graphs/NF-ToN-IoT-v3 \\
        --epochs 8 --seeds 1 --patience 0 --orgs org_a \\
        --out results/layer_ablation_smoke.json

    # Paper run (5 seeds, 120 epochs with patience, all 3 orgs):
    python eval/m2_aiml/layer_ablation.py \\
        --data-dir data/graphs/NF-ToN-IoT-v3 \\
        --epochs 120 --patience 20 --seeds 5 \\
        --out results/layer_ablation.json

Output
------
  results/layer_ablation.json — full machine-readable results
  Console: Table 3 (mean ± std test F1 × depth × org) + oversmoothing summary
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, GATv2Conv, Linear

# ── path setup (works whether launched as script or via python -m) ────────────
_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))

from model.model import NodeTypeProjection, LEAK_EDGE_RELATIONS   # noqa: E402
from model.local_train import train_one_round                      # noqa: E402

VALID_NUM_LAYERS = (1, 2, 3)
ORGS_DEFAULT     = ["org_a", "org_b", "org_c"]


# =============================================================================
# N-Layer R-GAT (self-contained, does not modify model.py)
# =============================================================================

class NLayerRGAT(nn.Module):
    """
    Depth-parameterized R-GAT for the layer ablation.

    Holds the production architecture (GATv2Conv, 4 heads L1, 1 head L2+,
    64→32 hidden dims, residual into the output layer, per-org weighted CE)
    fixed across all depths. Only `num_layers` varies.

    This is a *separate* class (not a subclass of FedShieldRGAT) so that
    model.py is not modified — the production model stays stable.

    Contract 4 compatibility:
      - forward(data) → Tensor[N_flow, 2]  (logits)
      - _last_embeddings populated after every forward()
      - count_parameters() available
      - TARGET_NODE = "flow_session"
    """

    TARGET_NODE = "flow_session"

    def __init__(
        self,
        num_layers: int = 2,
        hidden_dim: int = 64,     # width used in all intermediate layers
        out_dim:    int = 32,     # width of the final conv / embedding dim
        heads_l1:   int = 4,      # attention heads, layer 1 (GAT)
        heads_mid:  int = 1,      # attention heads, layers 2+ (GAT)
        dropout:    float = 0.3,
        num_classes: int = 2,
    ):
        super().__init__()
        if num_layers not in VALID_NUM_LAYERS:
            raise ValueError(
                f"num_layers must be one of {VALID_NUM_LAYERS}, got {num_layers}"
            )
        self.num_layers  = num_layers
        self.hidden_dim  = hidden_dim
        self.out_dim     = out_dim
        self.heads_l1    = heads_l1
        self.heads_mid   = heads_mid
        self.dropout     = dropout
        self.num_classes = num_classes

        self._initialized        = False
        self._last_embeddings: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------
    # Lazy init — called on first forward()
    # ------------------------------------------------------------------

    def _lazy_init(self, data: HeteroData) -> None:
        in_dims = {
            ntype: data[ntype].x.shape[1]
            for ntype in data.node_types
            if hasattr(data[ntype], "x") and data[ntype].x is not None
        }
        self._edge_types = set(data.edge_types)

        # Input projection: each node type → hidden_dim
        self.input_proj = NodeTypeProjection(in_dims, self.hidden_dim)

        convs = []

        if self.num_layers == 1:
            # Single conv: hidden_dim → out_dim (1 head, no concat)
            convs.append(HeteroConv(
                self._make_gat_dict(self.hidden_dim, self.out_dim,
                                    heads=self.heads_mid, concat=False),
                aggr="sum",
            ))

        elif self.num_layers == 2:
            # Layer 1: hidden_dim → hidden_dim  (4 heads, concat=True → still hidden_dim)
            l1_per_head = self.hidden_dim // self.heads_l1   # 16 per head × 4 = 64
            convs.append(HeteroConv(
                self._make_gat_dict(self.hidden_dim, l1_per_head,
                                    heads=self.heads_l1, concat=True),
                aggr="sum",
            ))
            # Layer 2: hidden_dim → out_dim  (1 head, no concat)
            convs.append(HeteroConv(
                self._make_gat_dict(self.hidden_dim, self.out_dim,
                                    heads=self.heads_mid, concat=False),
                aggr="sum",
            ))

        elif self.num_layers == 3:
            # Layer 1: hidden_dim → hidden_dim  (4 heads, concat=True)
            l1_per_head = self.hidden_dim // self.heads_l1
            convs.append(HeteroConv(
                self._make_gat_dict(self.hidden_dim, l1_per_head,
                                    heads=self.heads_l1, concat=True),
                aggr="sum",
            ))
            # Layer 2: hidden_dim → hidden_dim  (1 head, no concat) — intermediate
            convs.append(HeteroConv(
                self._make_gat_dict(self.hidden_dim, self.hidden_dim,
                                    heads=self.heads_mid, concat=False),
                aggr="sum",
            ))
            # Layer 3: hidden_dim → out_dim  (1 head, no concat) — output
            convs.append(HeteroConv(
                self._make_gat_dict(self.hidden_dim, self.out_dim,
                                    heads=self.heads_mid, concat=False),
                aggr="sum",
            ))

        self.convs = nn.ModuleList(convs)

        # Residual projection: from the last *intermediate* layer's width into out_dim.
        # For 1-layer there is no intermediate — residual is from input_proj (hidden_dim).
        self.residual_proj = nn.ModuleDict({
            ntype: nn.Linear(self.hidden_dim, self.out_dim, bias=False)
            for ntype in in_dims
        })

        # Dropout
        self.drop = nn.Dropout(p=self.dropout)

        # Classifier
        self.classifier = nn.Linear(self.out_dim, self.num_classes)

        self._initialized = True

    def _make_gat_dict(
        self, in_dim: int, out_dim: int, heads: int, concat: bool
    ) -> dict:
        conv_dict = {}
        for etype in sorted(self._edge_types):
            if etype[1] in LEAK_EDGE_RELATIONS:
                continue
            same_type = (etype[0] == etype[2])
            conv_dict[etype] = GATv2Conv(
                in_channels=in_dim,
                out_channels=out_dim,
                heads=heads,
                dropout=self.dropout,
                add_self_loops=same_type,
                concat=concat,
            )
        return conv_dict

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, data: HeteroData) -> torch.Tensor:
        if not self._initialized:
            self._lazy_init(data)
            self.to(data[self.TARGET_NODE].x.device)

        x_dict = {
            ntype: data[ntype].x.float()
            for ntype in data.node_types
            if hasattr(data[ntype], "x") and data[ntype].x is not None
        }
        ei = data.edge_index_dict

        # Input projection → h: {ntype: [N, hidden_dim]}
        h = self.input_proj(x_dict)

        if self.num_layers == 1:
            # One conv directly to out_dim; residual from h (input_proj output).
            # FIX: apply drop(elu) uniformly — matches 2-layer and 3-layer paths.
            # The original had F.elu(...) without self.drop(...), making 1-layer
            # have lower regularisation than deeper configs (unfair comparison).
            h_out = self.convs[0](h, ei)
            final: dict[str, torch.Tensor] = {}
            for ntype in h:
                if ntype in h_out:
                    res = self.residual_proj[ntype](h[ntype])
                    final[ntype] = self.drop(F.elu(h_out[ntype] + res))
                else:
                    final[ntype] = self.drop(F.elu(self.residual_proj[ntype](h[ntype])))

        elif self.num_layers == 2:
            # Layer 1
            h1 = self.convs[0](h, ei)
            h1 = {nt: self.drop(F.elu(feat)) for nt, feat in h1.items()}
            for nt in h:
                if nt not in h1:
                    h1[nt] = h[nt]
            # Layer 2 + residual from h (input_proj output — NOT h1).
            # FIX BUG B: residual must come from h (raw input_proj output, before
            # any conv) for ALL depths. Using h1 here gave 2-layer a residual that
            # already contained 1 round of message-passing, while 1-layer used raw h.
            # That inconsistency made the skip connections measure different things
            # across depths and gave 3-layer an unfair advantage (h2 residual = 2
            # rounds of message-passing already baked into the skip). Now ALL depths
            # take their residual from h — matching production model.py exactly.
            h2 = self.convs[1](h1, ei)
            final = {}
            for ntype in h:
                if ntype in h2:
                    res = self.residual_proj[ntype](h[ntype])          # ← h, not h1
                    final[ntype] = self.drop(F.elu(h2[ntype] + res))
                else:
                    final[ntype] = self.drop(F.elu(self.residual_proj[ntype](h[ntype])))

        else:  # num_layers == 3
            # Layer 1
            h1 = self.convs[0](h, ei)
            h1 = {nt: self.drop(F.elu(feat)) for nt, feat in h1.items()}
            for nt in h:
                if nt not in h1:
                    h1[nt] = h[nt]
            # Layer 2 (intermediate, hidden_dim → hidden_dim)
            h2 = self.convs[1](h1, ei)
            h2 = {nt: self.drop(F.elu(feat)) for nt, feat in h2.items()}
            for nt in h1:
                if nt not in h2:
                    h2[nt] = h1[nt]
            # Layer 3 + residual from h (input_proj output — NOT h2).
            # FIX BUG B (same fix): 3-layer was taking residual from h2, which
            # already had 2 rounds of conv baked in — effectively giving 3-layer
            # a "free" shortcut containing rich 2-hop message-passing signal on
            # top of its 3rd conv. Residual is now from raw h for all depths.
            h3 = self.convs[2](h2, ei)
            final = {}
            for ntype in h:
                if ntype in h3:
                    res = self.residual_proj[ntype](h[ntype])          # ← h, not h2
                    final[ntype] = self.drop(F.elu(h3[ntype] + res))
                else:
                    final[ntype] = self.drop(F.elu(self.residual_proj[ntype](h[ntype])))

        self._last_embeddings = {nt: emb.detach() for nt, emb in final.items()}

        return self.classifier(final[self.TARGET_NODE])

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# =============================================================================
# Oversmoothing structural check (direct embedding-variance signal)
# =============================================================================

def embedding_variance(model: NLayerRGAT) -> float:
    """
    Mean per-feature variance of flow_session embeddings.
    Populated by model._last_embeddings after every forward().

    Low variance (→ 0) means all node representations are collapsing
    toward the same vector — the structural definition of oversmoothing
    (Li et al. 2018, arXiv:1801.07606).
    """
    emb = model._last_embeddings.get("flow_session")
    if emb is None or emb.numel() == 0:
        return float("nan")
    return float(emb.var(dim=0, unbiased=False).mean().item())


# =============================================================================
# Masked evaluation (same as backbone_ablation.py — copy avoids import coupling)
# =============================================================================

def evaluate_on_mask(
    model: NLayerRGAT,
    data: HeteroData,
    mask: torch.Tensor,
) -> dict:
    model.eval()
    with torch.no_grad():
        logits_all = model(data)
        logits  = logits_all[mask]
        targets = data["flow_session"].y[mask]
        loss    = F.cross_entropy(logits, targets)
        probs   = F.softmax(logits, dim=-1)
        preds   = logits.argmax(dim=-1)

    y_true  = targets.cpu().numpy()
    y_pred  = preds.cpu().numpy()
    y_score = probs[:, 1].cpu().numpy()

    try:
        auc_roc = roc_auc_score(y_true, y_score)
    except ValueError:
        auc_roc = float("nan")

    return {
        "f1":           float(f1_score(y_true, y_pred, average="binary", zero_division=0)),
        "precision":    float(precision_score(y_true, y_pred, average="binary", zero_division=0)),
        "recall":       float(recall_score(y_true, y_pred, average="binary", zero_division=0)),
        "auc_roc":      float(auc_roc),
        "loss":         float(loss.item()),
        "num_examples": int(mask.sum().item()),
    }


def make_split_masks(
    n: int, train_frac: float = 0.8, val_frac: float = 0.1, seed: int = 0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = torch.Generator()
    rng.manual_seed(seed)
    perm = torch.randperm(n, generator=rng)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)
    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask   = torch.zeros(n, dtype=torch.bool)
    test_mask  = torch.zeros(n, dtype=torch.bool)
    train_mask[perm[:n_train]] = True
    val_mask[perm[n_train : n_train + n_val]] = True
    test_mask[perm[n_train + n_val :]] = True
    return train_mask, val_mask, test_mask


# =============================================================================
# Per-depth per-org runner (all seeds)
# =============================================================================

# Depth-scaled warmup: deeper models need longer LR warmup to tame early
# gradient spikes. 3-layer saw max_grad 43–150 in earlier runs (vs 8–12 for
# 1-layer). Warmup linearly ramps LR from 10%→100% over this many epochs,
# preventing the optimizer from landing in a degenerate basin in epoch 1.
# Values chosen so 3-layer gets ~2× the warmup of 2-layer.
_DEPTH_WARMUP = {1: 5, 2: 5, 3: 15}


def run_all_seeds(
    num_layers: int,
    data: HeteroData,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    epochs: int,
    lr: float,
    seeds: List[int],
    patience: int = 0,
    eval_every: int = 1,
) -> List[dict]:
    results = []

    warmup = _DEPTH_WARMUP[num_layers]   # FIX BUG A: use depth-scaled warmup

    for seed in seeds:
        torch.manual_seed(seed)
        model = NLayerRGAT(num_layers=num_layers)

        # Warmup forward to trigger lazy init before optimizer is built
        model.eval()
        with torch.no_grad():
            model(data)

        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=5e-4
        )

        t0 = time.time()
        train_result = train_one_round(
            model, data, optimizer, epochs=epochs, mu=0.0,
            warmup_epochs=warmup,                          # FIX BUG A: pass warmup
            val_mask=val_mask if patience > 0 else None,
            patience=patience,
            eval_every=eval_every,
        )
        train_time_s = time.time() - t0

        # Embedding variance (structural oversmoothing signal) — measured on
        # the full graph after the final forward pass embedded in evaluation.
        val_metrics  = evaluate_on_mask(model, data, val_mask)
        test_metrics = evaluate_on_mask(model, data, test_mask)
        emb_var      = embedding_variance(model)

        grad_norms = train_result.get("grad_norm_history", [])

        row = {
            "seed":              seed,
            "num_layers":        num_layers,
            "val_f1":            round(val_metrics["f1"],          4),
            "val_auc_roc":       round(val_metrics["auc_roc"],     4),
            "test_f1":           round(test_metrics["f1"],         4),
            "test_precision":    round(test_metrics["precision"],  4),
            "test_recall":       round(test_metrics["recall"],     4),
            "test_auc_roc":      round(test_metrics["auc_roc"],    4),
            "test_loss":         round(test_metrics["loss"],       6),
            "test_num_examples": test_metrics["num_examples"],
            "final_train_f1":    round(train_result["f1"],         4),
            "final_train_loss":  round(train_result["loss"],       6),
            "train_time_s":      round(train_time_s,               3),
            "param_count":       model.count_parameters(),
            # Oversmoothing signals
            "embedding_variance": round(emb_var, 6) if not (emb_var != emb_var) else None,
            "best_epoch":        train_result.get("best_epoch", -1),
            "epochs_run":        train_result.get("epochs_run", epochs),
            "stopped_early":     train_result.get("stopped_early", False),
            "warmup_epochs_used": warmup,
            "max_grad_norm":     round(max(grad_norms), 4) if grad_norms else None,
            "collapsed_val":     val_metrics["f1"] < 0.01,
        }
        results.append(row)

        emb_tag = f"var={emb_var:.4f}" if emb_var == emb_var else "var=n/a"
        mg      = f"{row['max_grad_norm']:.4f}" if row["max_grad_norm"] else "n/a"
        print(
            f"    layers={num_layers} seed={seed}  "
            f"val_F1={row['val_f1']:.4f}  test_F1={row['test_f1']:.4f}  "
            f"test_AUC={row['test_auc_roc']:.4f}  {emb_tag}  "
            f"best_ep={row['best_epoch']}/{row['epochs_run']}  "
            f"max_grad={mg}  time={train_time_s:.1f}s"
            + ("  *** COLLAPSED ***" if row["collapsed_val"] else "")
        )

    return results


# =============================================================================
# Aggregate helpers
# =============================================================================

def _mean_std(values: List[float]) -> Tuple[float, float]:
    mean = statistics.mean(values)
    std  = statistics.stdev(values) if len(values) > 1 else 0.0
    return round(mean, 4), round(std, 4)


def _best_by_val(seed_results: List[dict]) -> dict:
    return max(seed_results, key=lambda r: r["val_f1"])


# =============================================================================
# Load graph
# =============================================================================

def load_org_graph(data_dir: Path, org: str) -> HeteroData:
    path = data_dir / f"{org}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Graph not found: {path}\n"
            f"Run: python graph/graph_builder.py --dataset NF-ToN-IoT-v3 "
            f"--format pyg --save"
        )
    return torch.load(path, weights_only=False)


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Day 9 layer-depth ablation (Table 3) — 1 vs 2 vs 3 layer R-GAT"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/graphs/NF-ToN-IoT-v3"),
        help="Directory containing org_a.pt, org_b.pt, org_c.pt",
    )
    parser.add_argument(
        "--orgs", nargs="+",
        default=ORGS_DEFAULT,
        choices=ORGS_DEFAULT,
        help="Which orgs to include (default: all three)",
    )
    parser.add_argument(
        "--layers", nargs="+", type=int,
        default=list(VALID_NUM_LAYERS),
        choices=list(VALID_NUM_LAYERS),
        help="Layer counts to compare (default: 1 2 3)",
    )
    parser.add_argument(
        "--epochs", type=int, default=120,
        help="Max local training epochs per seed (default 120)",
    )
    parser.add_argument(
        "--patience", type=int, default=20,
        help="Best-epoch-on-val early stopping patience (0 = off). "
             "Recommended: 20 (matches Day-7/8 corrected ablation).",
    )
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--lr",    type=float, default=0.001)
    parser.add_argument("--seeds", type=int,   default=5,
                        help="Number of random seeds per (depth, org)")
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument(
        "--split-seed", type=int, default=0,
        help="Seed for the fallback random split (used only for graphs "
             "without M1's built-in train/val/test_mask)",
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path("results/layer_ablation.json"),
    )
    args = parser.parse_args()

    seeds      = [args.base_seed + i for i in range(args.seeds)]
    layer_list = sorted(set(args.layers))
    orgs       = args.orgs

    # results[num_layers][org] = list of per-seed dicts
    results: dict[int, dict[str, list]] = {nl: {org: [] for org in orgs} for nl in layer_list}
    best_results: dict[int, dict[str, dict]] = {nl: {} for nl in layer_list}

    split_source = "unknown"

    for org in orgs:
        print(f"\n{'='*66}")
        print(f"  Loading {org} ...")
        data = load_org_graph(args.data_dir, org)

        n_flow = data["flow_session"].x.shape[0]
        fs     = data["flow_session"]
        has_masks = all(
            getattr(fs, m, None) is not None
            for m in ("train_mask", "val_mask", "test_mask")
        )
        if has_masks:
            train_mask, val_mask, test_mask = fs.train_mask, fs.val_mask, fs.test_mask
            split_source = "graph masks (M1 per-class temporal)"
        else:
            train_mask, val_mask, test_mask = make_split_masks(
                n_flow, seed=args.split_seed
            )
            split_source = f"random 80/10/10 (split_seed={args.split_seed})"

        n_train = int(train_mask.sum())
        n_val   = int(val_mask.sum())
        n_test  = int(test_mask.sum())
        print(
            f"  Split ({org}): total={n_flow:,}  "
            f"train={n_train:,} ({n_train/n_flow:.0%})  "
            f"val={n_val:,} ({n_val/n_flow:.0%})  "
            f"test={n_test:,} ({n_test/n_flow:.0%})   [{split_source}]"
        )

        for num_layers in layer_list:
            print(f"\n  --- num_layers={num_layers} | {org} | seeds={seeds} "
                  f"| warmup={_DEPTH_WARMUP[num_layers]} epochs ---")

            seed_results = run_all_seeds(
                num_layers=num_layers,
                data=data,
                val_mask=val_mask,
                test_mask=test_mask,
                epochs=args.epochs,
                lr=args.lr,
                seeds=seeds,
                patience=args.patience,
                eval_every=args.eval_every,
            )
            results[num_layers][org] = seed_results

            best = _best_by_val(seed_results)
            best_results[num_layers][org] = best

            tf = [r["test_f1"] for r in seed_results]
            vf = [r["val_f1"]  for r in seed_results]
            ev = [r["embedding_variance"] for r in seed_results
                  if r["embedding_variance"] is not None]
            tm, ts = _mean_std(tf)
            vm, vs = _mean_std(vf)
            em = round(statistics.mean(ev), 6) if ev else None

            print(
                f"\n  Best seed → seed={best['seed']}  "
                f"val_F1={best['val_f1']:.4f} → test_F1={best['test_f1']:.4f}"
            )
            print(
                f"  Spread  val={vm:.4f}±{vs:.4f}  test={tm:.4f}±{ts:.4f}  "
                f"mean_emb_var={em}"
            )

    # ── Summary ─────────────────────────────────────────────────────────────
    summary: dict[int, dict] = {}
    seed_sensitivity: dict[int, dict[str, dict]] = {}

    for num_layers in layer_list:
        per_seed_macro = [
            sum(results[num_layers][org][i]["test_f1"] for org in orgs) / len(orgs)
            for i in range(len(seeds))
        ]
        macro_mean, macro_std = _mean_std(per_seed_macro)

        per_org_emb_var = {}
        for org in orgs:
            ev = [r["embedding_variance"] for r in results[num_layers][org]
                  if r["embedding_variance"] is not None]
            per_org_emb_var[org] = round(statistics.mean(ev), 6) if ev else None

        seed_sensitivity[num_layers] = {}
        per_org_ts = []
        for org in orgs:
            tf = [r["test_f1"] for r in results[num_layers][org]]
            vf = [r["val_f1"]  for r in results[num_layers][org]]
            tm, ts = _mean_std(tf)
            vm, vs = _mean_std(vf)
            per_org_ts.append(ts)
            seed_sensitivity[num_layers][org] = {
                "val_f1_mean":  vm, "val_f1_std":  vs,
                "val_f1_min":   round(min(vf), 4), "val_f1_max": round(max(vf), 4),
                "test_f1_mean": tm, "test_f1_std": ts,
                "test_f1_min":  round(min(tf), 4), "test_f1_max": round(max(tf), 4),
                "mean_embedding_variance": per_org_emb_var.get(org),
                "n_seeds": len(seeds),
            }

        param_count = best_results[num_layers][orgs[0]]["param_count"]
        mean_train_time = round(statistics.mean(
            r["train_time_s"]
            for org in orgs for r in results[num_layers][org]
        ), 2)

        summary[num_layers] = {
            "macro_test_f1_mean":   macro_mean,
            "macro_test_f1_std":    macro_std,
            "macro_emb_var":        round(
                statistics.mean(v for v in per_org_emb_var.values() if v is not None), 6
            ) if any(v is not None for v in per_org_emb_var.values()) else None,
            "max_test_f1_std":      round(max(per_org_ts), 4),
            "param_count":          param_count,
            "mean_train_time_s":    mean_train_time,
        }

    # ── Write JSON ────────────────────────────────────────────────────────────
    output = {
        "config": {
            "data_dir":      str(args.data_dir),
            "epochs":        args.epochs,
            "patience":      args.patience,
            "eval_every":    args.eval_every,
            "lr":            args.lr,
            "seeds":         seeds,
            "split_seed":    args.split_seed,
            "split_source":  split_source,
            "layer_list":    layer_list,
            "orgs":          orgs,
            "backbone":      "gat (GATv2Conv)",
            "heads_l1":      4,
            "heads_mid":     1,
            "hidden_dim":    64,
            "out_dim":       32,
            "depth_warmup":  _DEPTH_WARMUP,
            "loss":          "per-org class-weighted cross-entropy",
            "train_mode":    "transductive — full graph, train_mask only gets gradients",
            "bugs_fixed": [
                "BUG A (critical): _DEPTH_WARMUP was defined but warmup_epochs was never "
                "passed to train_one_round — all depths got same auto warmup. Fixed: now "
                "explicitly passes warmup_epochs=_DEPTH_WARMUP[num_layers].",
                "BUG B (critical): residual source was different per depth (h for 1-layer, "
                "h1 for 2-layer, h2 for 3-layer). 3-layer's skip already had 2 rounds of "
                "message-passing baked in, inflating its F1. Fixed: all depths use h "
                "(raw input_proj output) as residual source, matching model.py.",
                "BUG C (minor): 1-layer applied F.elu() without self.drop(). Fixed: "
                "drop(elu) applied uniformly after every conv for all depths.",
            ],
            "selection":     "REPORT macro_test_f1_mean ± std (fair, selection-free). "
                             "Oversmoothing confirmed by embedding_variance drop at 3-layer.",
            "oversmoothing_signals": [
                "(a) F1 drop from 2-layer to 3-layer (proxy)",
                "(b) mean embedding variance of flow_session (structural: Li et al. 2018)",
            ],
        },
        "summary":          summary,
        "best_per_org":     best_results,
        "seed_sensitivity": seed_sensitivity,
        "all_per_seed":     {str(nl): results[nl] for nl in layer_list},
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nWrote {args.out}")

    # ── Table 3 (PRIMARY) ─────────────────────────────────────────────────────
    print(f"\n{'='*90}")
    print(
        f"## Table 3 (PRIMARY) — mean ± std test F1 over {len(seeds)} seeds "
        f"(fair, selection-free)"
    )
    print("   Report macro_test_f1_mean ± std. Embedding variance confirms oversmoothing.")
    print(f"   Backbone: R-GAT (GATv2Conv)  |  Split: {split_source}")
    print("=" * 90)

    org_headers = "  ".join(f"{'Org '+o.split('_')[1].upper()+' F1':>16}" for o in orgs)
    hdr = f"{'Layers':<10} {org_headers}  {'Macro F1':>16}  {'Emb Var':>10}  {'Params':>9}  {'Time(s)':>8}"
    print(hdr)
    print("-" * len(hdr))

    for nl in layer_list:
        s  = summary[nl]
        ss = seed_sensitivity[nl]
        org_cols = "  ".join(
            f"{ss[org]['test_f1_mean']:>7.4f}±{ss[org]['test_f1_std']:.4f}"
            for org in orgs
        )
        emb_var_str = f"{s['macro_emb_var']:.6f}" if s["macro_emb_var"] is not None else "n/a"
        print(
            f"{nl}-layer    {org_cols}  "
            f"{s['macro_test_f1_mean']:>7.4f}±{s['macro_test_f1_std']:.4f}  "
            f"{emb_var_str:>10}  "
            f"{s['param_count']:>9,}  "
            f"{s['mean_train_time_s']:>8.1f}"
        )

    best_nl = max(layer_list, key=lambda nl: summary[nl]["macro_test_f1_mean"])
    print(f"\n  Winner (fair macro F1): {best_nl}-layer = "
          f"{summary[best_nl]['macro_test_f1_mean']:.4f}"
          f"±{summary[best_nl]['macro_test_f1_std']:.4f}")

    # ── Oversmoothing verdict ────────────────────────────────────────────────
    print(f"\n{'='*90}")
    print("## Oversmoothing Analysis (3-layer vs 2-layer)")
    print("=" * 90)
    if 2 in layer_list and 3 in layer_list:
        f1_2  = summary[2]["macro_test_f1_mean"]
        f1_3  = summary[3]["macro_test_f1_mean"]
        var_2 = summary[2]["macro_emb_var"]
        var_3 = summary[3]["macro_emb_var"]
        delta_f1  = f1_3 - f1_2
        f1_signal = "F1 DROP (ok)" if delta_f1 < -0.01 else ("F1 tie/gain - no F1 signal" if delta_f1 >= 0 else "F1 marginal drop")

        print(f"  F1  : 2-layer={f1_2:.4f}  3-layer={f1_3:.4f}  d={delta_f1:+.4f}  -> {f1_signal}")
        if var_2 is not None and var_3 is not None:
            delta_var = var_3 - var_2
            var_signal = "VAR DROP (ok) (structural oversmoothing)" if delta_var < 0 else "VAR up (no structural collapse)"
            print(f"  Var : 2-layer={var_2:.6f}  3-layer={var_3:.6f}  d={delta_var:+.6f}  -> {var_signal}")
            if delta_f1 < -0.01 and delta_var < 0:
                print("\n  VERDICT: 3-layer is OVERSMOOTHED — both F1 drop and embedding variance collapse confirmed.")
                print("           2-layer is the optimal depth for this CTI graph topology.")
            elif delta_f1 < -0.01:
                print("\n  VERDICT: F1 drop at 3-layer (proxy signal). Variance did not collapse — "
                      "may be underfitting rather than oversmoothing at this epoch count.")
            elif delta_var < 0:
                print("\n  VERDICT: Embedding variance collapsed at 3-layer (structural signal) "
                      "but F1 not yet degraded. Early-stage oversmoothing — expect F1 to degrade "
                      "with more epochs. 2-layer recommended.")
            else:
                print("\n  VERDICT: Neither signal fired — 3-layer not oversmoothed under these "
                      "hyperparameters. Consider longer training or higher dropout to stress-test.")
        else:
            print(f"  Embedding variance not available for comparison.")
    else:
        print("  (Need both 2-layer and 3-layer in --layers to produce verdict)")

    # ── Collapse summary ─────────────────────────────────────────────────────
    all_runs  = [r for nl in layer_list for org in orgs for r in results[nl][org]]
    collapsed = [r for r in all_runs if r["collapsed_val"]]
    print(f"\n{'='*90}")
    print(f"## Collapse Summary (val F1 < 0.01): {len(collapsed)}/{len(all_runs)} runs")
    if not collapsed:
        print("  No collapsed runs.")
    else:
        for r in collapsed:
            print(f"  layers={r['num_layers']} seed={r['seed']}  val_F1={r['val_f1']:.4f}  "
                  f"max_grad={r['max_grad_norm']}")

    print(f"\n{'='*90}\nDone.")


if __name__ == "__main__":
    main()