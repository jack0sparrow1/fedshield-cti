"""
eval/m2_aiml/backbone_ablation.py
FedShield-CTI — Day 7: Backbone Ablation (Table 2)
Owner: M2 (AI/ML)

Trains FedShieldRGAT with each of {gat, sage, gcn} backbones in LOCAL-ONLY
mode (no federation — isolates the conv operator, not the federated protocol).

--- Split design (transductive GNN, correct approach) ---
We do NOT filter the graph or pass subgraphs to train_one_round(). PyG conv
layers require edge_index to point to valid rows in the full feature matrix —
filtering flow_session.x to N_train rows while keeping edge_index with original
N_total indices raises an IndexError. So the FULL graph (all nodes, all edges)
is always passed in; the split is applied via masks, not by slicing the graph.

Split source (D8): by default we use M1's built-in per-class **temporal** masks
(`flow_session.{train,val,test}_mask`) carried in the v3 .pt files, so this
ablation matches the rest of the pipeline. If a graph lacks those masks (e.g. an
old v2 graph), we fall back to a random 80/10/10 split (make_split_masks).

Correct transductive approach:
  - train_one_round() receives the FULL graph and trains on the **train_mask**
    nodes only (it reads the mask internally — no test/val leakage), with per-org
    class-weighted CE.
  - evaluate_on_mask() runs the full forward pass, then computes metrics ONLY on
    the masked subset (val or test).
  - "Best-of-N" seed selection uses val-mask F1. Table 2 reports test-mask F1.

Why this is valid for the paper:
  Transductive training on the train split then evaluating on a held-out split is
  standard in GNN literature (Kipf & Welling 2017, Velickovic et al. 2018). The
  mask ensures the REPORTED metric is not inflated by in-sample evaluation.

--- GCN note ---
  "gcn" uses GraphConv (Morris et al. 2019), not PyG's GCNConv. GCNConv
  hard-rejects bipartite/cross-type edges; 3 of our 4 edge types are cross-type.
  Documented in paper as "GCN-style (GraphConv)".

--- Known limitation (reported honestly) ---
  R-GAT F1 is seed-sensitive (up to ±0.23 F1 on org_a). Inherent to multi-head
  attention under full-batch GD. Reported in Seed Sensitivity table.

Usage
-----
    python eval/m2_aiml/backbone_ablation.py \
        --data-dir data/graphs/NF-ToN-IoT-v2 \
        --epochs 120 \
        --seeds 5 \
        --split-seed 0 \
        --out results/backbone_ablation.json

Output
------
  - Table 2: best-of-N-val test F1/AUC per backbone × org + macro averages
  - Seed Sensitivity table: all per-seed val+test F1, honest variance reporting
  - Collapse summary: any run with val F1 < 0.01
  - results/backbone_ablation.json: full machine-readable output
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch_geometric.data import HeteroData

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "model"))
from model import FedShieldRGAT, VALID_BACKBONES          # noqa: E402
from local_train import train_one_round                    # noqa: E402

ORGS = ["org_a", "org_b", "org_c"]


# ---------------------------------------------------------------------------
# 1. 80/10/10 train/val/test split — index masks only, graph untouched
# ---------------------------------------------------------------------------

def make_split_masks(
    n: int,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (train_mask, val_mask, test_mask) boolean tensors of length n.

    IMPORTANT: these masks are used ONLY for metric computation inside
    evaluate_on_mask(). The graph passed to train_one_round() is ALWAYS
    the full unmodified graph — masking the graph itself would break
    edge_index validity (PyG requirement: all edge_index entries must be
    < number of rows in the corresponding node feature matrix).

    split_seed is SEPARATE from model init seeds so the split is identical
    across all backbone × model-seed combinations.
    """
    rng = torch.Generator()
    rng.manual_seed(seed)
    perm = torch.randperm(n, generator=rng)

    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)

    train_idx = perm[:n_train]
    val_idx   = perm[n_train : n_train + n_val]
    test_idx  = perm[n_train + n_val :]

    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask   = torch.zeros(n, dtype=torch.bool)
    test_mask  = torch.zeros(n, dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx]     = True
    test_mask[test_idx]   = True

    return train_mask, val_mask, test_mask


# ---------------------------------------------------------------------------
# 2. Masked evaluation — full forward pass, metrics on mask subset only
# ---------------------------------------------------------------------------

def evaluate_on_mask(
    model: FedShieldRGAT,
    data: HeteroData,
    mask: torch.Tensor,
) -> dict:
    """
    Runs the FULL forward pass on data (all nodes, all edges — graph untouched),
    then computes F1/precision/recall/AUC/loss on the rows selected by mask.

    This is the correct transductive eval pattern:
      - GNN embeddings computed for all nodes (full topology used)
      - Metrics reported only for the held-out subset (mask)

    Returns same keys as evaluate_one_org() for drop-in compatibility:
      {f1, precision, recall, auc_roc, loss, num_examples}
    """
    model.eval()

    with torch.no_grad():
        logits_all = model(data)              # [N_flow_total, 2]  — full graph
        logits  = logits_all[mask]            # [N_masked, 2]
        targets = data["flow_session"].y[mask] # [N_masked]

        # Plain CE for a comparable, stable reported loss (training uses per-org
        # weighted CE in local_train.train_one_round; metrics below are the headline).
        loss  = F.cross_entropy(logits, targets)
        probs = F.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)

    y_true  = targets.cpu().numpy()
    y_pred  = preds.cpu().numpy()
    y_score = probs[:, 1].cpu().numpy()

    f1        = f1_score(y_true, y_pred, average="binary", zero_division=0)
    precision = precision_score(y_true, y_pred, average="binary", zero_division=0)
    recall    = recall_score(y_true, y_pred, average="binary", zero_division=0)
    try:
        auc_roc = roc_auc_score(y_true, y_score)
    except ValueError:
        auc_roc = float("nan")

    return {
        "f1":           float(f1),
        "precision":    float(precision),
        "recall":       float(recall),
        "auc_roc":      float(auc_roc),
        "loss":         float(loss.item()),
        "num_examples": int(mask.sum().item()),
    }


# ---------------------------------------------------------------------------
# 3. Per-backbone-per-org runner: all seeds, returns list of per-seed dicts
# ---------------------------------------------------------------------------

def run_all_seeds(
    backbone: str,
    data: HeteroData,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    epochs: int,
    lr: float,
    seeds: list[int],
    mu: float = 0.0,
    patience: int = 0,
    eval_every: int = 1,
) -> list[dict]:
    """
    For each seed:
      1. Init model with that seed
      2. train_one_round() on the FULL graph (transductive, no masking)
      3. evaluate_on_mask() on val_mask  → seed selection criterion
      4. evaluate_on_mask() on test_mask → reported metric (only for best seed)

    Returns list of per-seed result dicts.
    """
    results = []

    for seed in seeds:
        torch.manual_seed(seed)
        model = FedShieldRGAT(backbone=backbone)

        # Warmup forward with full graph — triggers lazy init before optimizer
        model.eval()
        with torch.no_grad():
            model(data)

        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=5e-4
        )

        # --- Train on FULL graph (transductive, standard for GNN node classification)
        # When patience>0 we pass val_mask so train_one_round keeps the best-val
        # epoch and stops on plateau — each backbone is scored at its OWN best epoch
        # (fixes the fixed-120-epoch overfit that made R-GAT look worst on org_a).
        t0 = time.time()
        train_result = train_one_round(
            model, data, optimizer, epochs=epochs, mu=mu,
            val_mask=val_mask if patience > 0 else None,
            patience=patience,
            eval_every=eval_every,
        )
        train_time_s = time.time() - t0

        # --- Score on val/test masks (full forward pass, masked metric computation)
        val_metrics  = evaluate_on_mask(model, data, val_mask)
        test_metrics = evaluate_on_mask(model, data, test_mask)

        grad_norms = train_result.get("grad_norm_history", [])

        row = {
            "seed":              seed,
            # Val F1 — used for best-seed selection ONLY, not reported in Table 2
            "val_f1":            round(val_metrics["f1"],        4),
            "val_auc_roc":       round(val_metrics["auc_roc"],   4),
            # Test metrics — reported in Table 2 for the best-val seed only
            "test_f1":           round(test_metrics["f1"],       4),
            "test_precision":    round(test_metrics["precision"], 4),
            "test_recall":       round(test_metrics["recall"],   4),
            "test_auc_roc":      round(test_metrics["auc_roc"],  4),
            "test_loss":         round(test_metrics["loss"],     6),
            "test_num_examples": test_metrics["num_examples"],
            # Training diagnostics
            "final_train_loss":  round(train_result["loss"],     6),
            "final_train_f1":    round(train_result["f1"],       4),
            "train_time_s":      round(train_time_s,             3),
            "param_count":       model.count_parameters(),
            "warmup_epochs":     train_result.get("warmup_epochs", 0),
            "max_grad_norm":     round(max(grad_norms), 4) if grad_norms else None,
            "final_grad_norm":   round(grad_norms[-1],  4) if grad_norms else None,
            # Early-stop diagnostics: which epoch the reported (best-val) model is from.
            "best_epoch":        train_result.get("best_epoch", -1),
            "epochs_run":        train_result.get("epochs_run", epochs),
            "stopped_early":     train_result.get("stopped_early", False),
            "collapsed_val":     val_metrics["f1"] < 0.01,
        }
        results.append(row)

        collapse_flag = "  *** COLLAPSED (val_F1<0.01) ***" if row["collapsed_val"] else ""
        mg = f"{row['max_grad_norm']:.4f}" if row["max_grad_norm"] is not None else "n/a"
        print(
            f"    seed={seed}  "
            f"val_F1={row['val_f1']:.4f}  "
            f"test_F1={row['test_f1']:.4f}  "
            f"test_AUC={row['test_auc_roc']:.4f}  "
            f"best_ep={row['best_epoch']}/{row['epochs_run']}  "
            f"max_grad={mg}  "
            f"params={row['param_count']:,}  "
            f"time={train_time_s:.1f}s"
            f"{collapse_flag}"
        )

    return results


# ---------------------------------------------------------------------------
# 4. Best-of-N: pick seed with highest val_f1 (NO test data used here)
# ---------------------------------------------------------------------------

def select_best_seed(seed_results: list[dict]) -> dict:
    """
    Returns the per-seed result dict with the highest val_f1.
    Tie-break: first occurrence (lower seed number).
    Test metrics are NOT examined here — pure val-set selection.
    """
    return max(seed_results, key=lambda r: r["val_f1"])


# ---------------------------------------------------------------------------
# 5. Aggregate helpers
# ---------------------------------------------------------------------------

def _mean_std(values: list[float]) -> tuple[float, float]:
    mean = statistics.mean(values)
    std  = statistics.stdev(values) if len(values) > 1 else 0.0
    return round(mean, 4), round(std, 4)


def _macro(per_org_best: dict[str, dict], key: str) -> float:
    return round(sum(per_org_best[org][key] for org in ORGS) / len(ORGS), 4)


# ---------------------------------------------------------------------------
# 6. Graph loading
# ---------------------------------------------------------------------------

def load_org_graph(data_dir: Path, org: str) -> HeteroData:
    path = data_dir / f"{org}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}.\n"
            f"Run:  python graph/graph_builder.py --format pyg --save  (M1 Contract 2)"
        )
    return torch.load(path, weights_only=False)


# ---------------------------------------------------------------------------
# 7. Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Day 7 backbone ablation (Table 2) — best-of-N val selection"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/graphs/NF-ToN-IoT-v3"),
        help="Directory containing org_a.pt, org_b.pt, org_c.pt (v3 = primary)"
    )
    parser.add_argument(
        "--epochs", type=int, default=120,
        help="MAX local training epochs per seed (LOCAL-ONLY, no federation). "
             "With --patience>0 this is an upper bound; each run stops at its "
             "best-val epoch."
    )
    parser.add_argument(
        "--patience", type=int, default=0,
        help="Best-epoch-on-val early stopping: stop a run after this many "
             "non-improving val checks (0 = OFF = fixed --epochs, the old "
             "final-epoch behavior that overfits org_a). Recommended: 20."
    )
    parser.add_argument(
        "--eval-every", type=int, default=1,
        help="Run a validation check every N epochs (only used when --patience>0)."
    )
    parser.add_argument("--lr",  type=float, default=0.001)
    parser.add_argument(
        "--mu", type=float, default=0.0,
        help="FedProx mu; 0.0 = plain local training (correct for this ablation)"
    )
    parser.add_argument(
        "--seeds", type=int, default=5,
        help="Number of random seeds per (backbone, org). Default 5."
    )
    parser.add_argument(
        "--base-seed", type=int, default=42,
        help="Seeds are base_seed, base_seed+1, ..., base_seed+N-1"
    )
    parser.add_argument(
        "--split-seed", type=int, default=0,
        help="Separate RNG seed for the 80/10/10 split. Kept separate from "
             "model init seeds so the split is identical across all backbone × seed combos."
    )
    parser.add_argument(
        "--train-frac", type=float, default=0.8,
        help="Fraction of flow_session nodes for training (default 0.80)"
    )
    parser.add_argument(
        "--val-frac", type=float, default=0.1,
        help="Fraction of flow_session nodes for validation (default 0.10)"
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results/backbone_ablation.json")
    )
    args = parser.parse_args()

    seeds = [args.base_seed + i for i in range(args.seeds)]

    # results[backbone][org] = list of per-seed dicts
    results: dict[str, dict[str, list[dict]]] = {
        bb: {org: [] for org in ORGS} for bb in VALID_BACKBONES
    }
    # best_results[backbone][org] = single best-val-seed dict
    best_results: dict[str, dict[str, dict]] = {
        bb: {} for bb in VALID_BACKBONES
    }

    split_source = "unknown"  # set per-org below; identical across orgs

    for org in ORGS:
        print(f"\n{'='*62}")
        print(f"  Loading {org} ...")
        data = load_org_graph(args.data_dir, org)

        n_flow = data["flow_session"].x.shape[0]
        fs = data["flow_session"]
        has_masks = all(
            getattr(fs, m, None) is not None
            for m in ("train_mask", "val_mask", "test_mask")
        )
        if has_masks:
            # M1's per-class temporal split shipped in the v3 .pt — matches the
            # rest of the pipeline. train_one_round reads train_mask internally.
            train_mask, val_mask, test_mask = fs.train_mask, fs.val_mask, fs.test_mask
            split_source = "graph masks (M1 per-class temporal)"
        else:
            # Fallback for graphs without masks (e.g. old v2): random 80/10/10.
            train_mask, val_mask, test_mask = make_split_masks(
                n_flow,
                train_frac=args.train_frac,
                val_frac=args.val_frac,
                seed=args.split_seed,
            )
            split_source = (
                f"random {args.train_frac:.0%}/{args.val_frac:.0%} "
                f"(split_seed={args.split_seed})"
            )
        n_train = int(train_mask.sum())
        n_val   = int(val_mask.sum())
        n_test  = int(test_mask.sum())
        print(
            f"  Split ({org}): total={n_flow:,}  "
            f"train={n_train:,} ({n_train/n_flow:.0%})  "
            f"val={n_val:,} ({n_val/n_flow:.0%})  "
            f"test={n_test:,} ({n_test/n_flow:.0%})   [{split_source}]"
        )
        print(
            f"  NOTE: full graph passed to train_one_round(); it trains on the "
            f"train_mask nodes ({n_train:,}); val/test masks score metrics only."
        )

        for backbone in VALID_BACKBONES:
            print(f"\n  --- backbone={backbone} | {org} | seeds={seeds} ---")

            seed_results = run_all_seeds(
                backbone=backbone,
                data=data,
                val_mask=val_mask,
                test_mask=test_mask,
                epochs=args.epochs,
                lr=args.lr,
                seeds=seeds,
                mu=args.mu,
                patience=args.patience,
                eval_every=args.eval_every,
            )
            results[backbone][org] = seed_results

            best = select_best_seed(seed_results)
            best_results[backbone][org] = best

            val_f1s  = [r["val_f1"]  for r in seed_results]
            test_f1s = [r["test_f1"] for r in seed_results]
            vm, vs = _mean_std(val_f1s)
            tm, ts = _mean_std(test_f1s)

            print(
                f"\n  Best seed -> seed={best['seed']}  "
                f"val_F1={best['val_f1']:.4f} -> test_F1={best['test_f1']:.4f}"
            )
            print(
                f"  Seed spread  val F1: {vm:.4f}+/-{vs:.4f}  |  "
                f"test F1: {tm:.4f}+/-{ts:.4f}"
            )

    # ---- Build summary (macro averages over orgs) ----
    summary: dict[str, dict] = {}
    seed_sensitivity: dict[str, dict[str, dict]] = {}

    for backbone in VALID_BACKBONES:
        macro_f1        = _macro(best_results[backbone], "test_f1")
        macro_auc       = _macro(best_results[backbone], "test_auc_roc")
        macro_precision = _macro(best_results[backbone], "test_precision")
        macro_recall    = _macro(best_results[backbone], "test_recall")

        per_org_test_stds = []
        per_org_val_stds  = []
        seed_sensitivity[backbone] = {}

        for org in ORGS:
            tf = [r["test_f1"] for r in results[backbone][org]]
            vf = [r["val_f1"]  for r in results[backbone][org]]
            tm, ts = _mean_std(tf)
            vm, vs = _mean_std(vf)
            per_org_test_stds.append(ts)
            per_org_val_stds.append(vs)
            seed_sensitivity[backbone][org] = {
                "val_f1_mean":  vm, "val_f1_std":  vs,
                "val_f1_min":   round(min(vf), 4),
                "val_f1_max":   round(max(vf), 4),
                "test_f1_mean": tm, "test_f1_std": ts,
                "test_f1_min":  round(min(tf), 4),
                "test_f1_max":  round(max(tf), 4),
                "n_seeds":      len(seeds),
            }

        # FAIR macro (the number to report): average the three orgs' test F1
        # within each seed, then take mean+/-std across seeds. This is
        # selection-free — unlike macro_test_f1 below, it does NOT cherry-pick the
        # best-val seed, so it is not inflated by Org A's val-vs-test seed lottery.
        per_seed_macro = [
            sum(results[backbone][org][i]["test_f1"] for org in ORGS) / len(ORGS)
            for i in range(len(seeds))
        ]
        macro_mean, macro_std = _mean_std(per_seed_macro)

        summary[backbone] = {
            # Headline, fair, selection-free:
            "macro_test_f1_mean":   macro_mean,
            "macro_test_f1_std":    macro_std,
            # Best-of-N (selection-amplified — reference only, do NOT report as headline):
            "macro_test_f1":        macro_f1,
            "macro_test_auc_roc":   macro_auc,
            "macro_test_precision": macro_precision,
            "macro_test_recall":    macro_recall,
            "max_test_f1_std":      round(max(per_org_test_stds), 4),
            "max_val_f1_std":       round(max(per_org_val_stds),  4),
            "param_count":          best_results[backbone][ORGS[0]]["param_count"],
            "best_seeds":           {org: best_results[backbone][org]["seed"] for org in ORGS},
        }

    # ---- Write JSON ----
    output = {
        "config": {
            "data_dir":    str(args.data_dir),
            "epochs":      args.epochs,
            "patience":    args.patience,
            "eval_every":  args.eval_every,
            "early_stopping": (
                f"best-epoch-on-val, patience={args.patience}, eval_every={args.eval_every} "
                f"(max_epochs={args.epochs})" if args.patience > 0
                else f"OFF — fixed {args.epochs} epochs (final-epoch eval)"
            ),
            "lr":          args.lr,
            "mu":          args.mu,
            "seeds":       seeds,
            "split_seed":  args.split_seed,
            "train_frac":  args.train_frac,
            "val_frac":    args.val_frac,
            "test_frac":   round(1.0 - args.train_frac - args.val_frac, 2),
            "loss":        "per-org class-weighted cross-entropy (binary)",
            "split_source": split_source,
            "selection":   "REPORT macro_test_f1_mean +/- macro_test_f1_std (fair, "
                           "selection-free mean over seeds). macro_test_f1 (best-of-N "
                           "by val_f1) is kept for reference only — on this temporal "
                           "split val does NOT track test on Org A, so best-of-N just "
                           "amplifies Org A seed-luck and must NOT be the headline.",
            "train_mode":  "transductive — full graph passed to train_one_round(), which "
                           "trains on train_mask only; val/test masks score metrics.",
            "gcn_note":    "backbone='gcn' uses GraphConv, not GCNConv (GCNConv rejects "
                           "bipartite edges; 3 of 4 edge types are cross-type)",
            "limitation":  "R-GAT seed-sensitivity (±0.23 F1) was observed PRE-FIX on the "
                           "deleted v2 graph with reverse edges dropped — re-evaluate on v3 "
                           "with reverse edges before reporting; see seed_sensitivity table.",
        },
        "summary_best_of_N":    summary,
        "best_per_org":         best_results,
        "seed_sensitivity":     seed_sensitivity,
        "all_per_seed_results": results,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nWrote {args.out}")

    display = {"gat": "R-GAT (ours)", "sage": "GraphSAGE", "gcn": "GCN-style (GraphConv)"}

    def _ms(mean: float, std: float) -> str:
        return f"{mean:.4f}+/-{std:.4f}"

    # ---- Table 2 (PRIMARY): fair, selection-free mean +/- std over seeds ----
    # This is the headline. It averages every seed (no best-of-N cherry-pick), so
    # it is NOT inflated by Org A's val-vs-test seed lottery. Report THIS.
    print(f"\n{'='*92}")
    print(
        f"## Table 2 (PRIMARY) - mean +/- std test F1 over {len(seeds)} seeds "
        f"(fair, selection-free)"
    )
    print("   >>> THIS is the table to report. <<<")
    print(f"   Split: {split_source}  |  train_mode=transductive (full graph)")
    print("=" * 92)

    fhdr = (
        f"{'Backbone':<24} {'Org A F1':>16} {'Org B F1':>16} {'Org C F1':>16}"
        f" {'Macro F1':>16}"
    )
    print(fhdr)
    print("-" * len(fhdr))
    # Rank backbones by the fair macro mean so the winner is unambiguous.
    for bb in sorted(VALID_BACKBONES, key=lambda b: summary[b]["macro_test_f1_mean"], reverse=True):
        s  = summary[bb]
        ss = seed_sensitivity[bb]
        print(
            f"{display[bb]:<24} "
            f"{_ms(ss['org_a']['test_f1_mean'], ss['org_a']['test_f1_std']):>16} "
            f"{_ms(ss['org_b']['test_f1_mean'], ss['org_b']['test_f1_std']):>16} "
            f"{_ms(ss['org_c']['test_f1_mean'], ss['org_c']['test_f1_std']):>16} "
            f"{_ms(s['macro_test_f1_mean'], s['macro_test_f1_std']):>16}"
        )
    _winner = max(VALID_BACKBONES, key=lambda b: summary[b]["macro_test_f1_mean"])
    print(
        f"\n  Winner (fair macro): {display[_winner]} = "
        f"{summary[_winner]['macro_test_f1_mean']:.4f}"
        f"+/-{summary[_winner]['macro_test_f1_std']:.4f}"
    )

    # ---- Table 2 (REFERENCE ONLY): best-of-N by val — do NOT report ----
    # Kept for traceability. On this temporal split val does not track test on
    # Org A, so best-of-N just amplifies which seed got lucky there. Misleading
    # as a headline (it can crown GCN purely by seed-luck) — see PRIMARY above.
    print(f"\n{'='*80}")
    print(
        f"## Table 2 (REFERENCE ONLY - best-of-{len(seeds)} by val) - do NOT report as headline"
    )
    print("   best-of-N amplifies Org A's val-vs-test seed lottery; use the PRIMARY table.")
    print("=" * 80)

    hdr = (
        f"{'Backbone':<26} {'Org A F1':>9} {'Org B F1':>9} {'Org C F1':>9}"
        f" {'MacroF1':>9} {'MacroAUC':>9} {'Params':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for bb in VALID_BACKBONES:
        s  = summary[bb]
        br = best_results[bb]
        print(
            f"{display[bb]:<26} "
            f"{br['org_a']['test_f1']:>9.4f} "
            f"{br['org_b']['test_f1']:>9.4f} "
            f"{br['org_c']['test_f1']:>9.4f} "
            f"{s['macro_test_f1']:>9.4f} "
            f"{s['macro_test_auc_roc']:>9.4f} "
            f"{s['param_count']:>9,}"
        )

    # ---- Seed Sensitivity Table ----
    print(f"\n{'='*80}")
    print(f"## Seed Sensitivity (all {len(seeds)} seeds) - report this as a limitation\n")
    for bb in VALID_BACKBONES:
        print(f"  backbone = {display[bb]}")
        print(
            f"  {'Org':<8} {'val mean+/-std':>16} {'val [min,max]':>16}"
            f" {'test mean+/-std':>16} {'test [min,max]':>16} {'best_seed':>10}"
        )
        print("  " + "-" * 87)
        for org in ORGS:
            ss = seed_sensitivity[bb][org]
            bs = best_results[bb][org]["seed"]
            print(
                f"  {org:<8} "
                f"{ss['val_f1_mean']:>8.4f}+/-{ss['val_f1_std']:.4f}  "
                f"[{ss['val_f1_min']:.4f},{ss['val_f1_max']:.4f}]  "
                f"{ss['test_f1_mean']:>8.4f}+/-{ss['test_f1_std']:.4f}  "
                f"[{ss['test_f1_min']:.4f},{ss['test_f1_max']:.4f}]  "
                f"{bs:>10}"
            )
        print()

    # ---- Collapse summary ----
    all_runs  = [r for bb in VALID_BACKBONES for org in ORGS for r in results[bb][org]]
    collapsed = [r for r in all_runs if r["collapsed_val"]]
    total     = len(all_runs)

    print(f"{'='*80}")
    print(f"## Collapse Summary (val F1 < 0.01): {len(collapsed)}/{total} runs")
    if collapsed:
        print(f"\n  {'BB':<6} {'Org':<8} {'Seed':>6} {'val F1':>8} {'max_grad':>10}")
        print("  " + "-" * 45)
        for bb in VALID_BACKBONES:
            for org in ORGS:
                for r in results[bb][org]:
                    if r["collapsed_val"]:
                        mg = f"{r['max_grad_norm']:.4f}" if r["max_grad_norm"] else "n/a"
                        print(f"  {bb:<6} {org:<8} {r['seed']:>6} {r['val_f1']:>8.4f} {mg:>10}")
    else:
        print("  No collapsed runs. Warmup + auto-alpha fix is holding.")

    print(f"\n{'='*80}")
    print("Done.")


if __name__ == "__main__":
    main()