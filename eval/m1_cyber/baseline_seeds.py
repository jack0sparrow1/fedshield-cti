"""
Multi-seed local baseline for FedShield-CTI -> error bars on the headline detection numbers.

Runs the exact `baseline_eval` local-only training (`train_one_org`) over several seeds and
reports **mean +/- std** per org and macro, so the primary detection table (RESULTS Section 1.1)
carries error bars. This matters specifically because Org A is seed-sensitive (the d8 stability
check measured F1 std ~0.24 on Org A), so a single-seed headline number is the weakest line in
the results -- mean +/- std is the honest, reviewer-expected form.

Reuses `baseline_eval` exactly (same model, masks, loss, optimizer, and the balanced-accuracy /
PR-AUC metrics), loading each org graph once and re-seeding before each per-seed training run.

Examples:
  python eval/m1_cyber/baseline_seeds.py                              # v3, seeds 42-46
  python eval/m1_cyber/baseline_seeds.py --dataset NF-ToN-IoT-v2 --out eval/m1_cyber/baseline_seeds_results_v2.json
  python eval/m1_cyber/baseline_seeds.py --seeds 42 43 44
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(REPO_ROOT / "graph"))

import baseline_eval as base  # noqa: E402
import graph_schema as gs  # noqa: E402

METRIC_KEYS = ("f1", "precision", "recall", "auc_roc", "pr_auc", "accuracy", "balanced_accuracy")


def _mean_std(vals: List[float]):
    v = [x for x in vals if x is not None]
    if not v:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4), "n": len(v)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-seed local baseline (error bars on Section 1.1)")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition", default="attack_family", choices=("attack_family", "dirichlet"))
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("baseline_seeds_results.json"))
    return p.parse_args()


def main() -> None:
    torch, _, _ = base._import_torch()
    args = parse_args()

    cfg = gs.get_config(args.dataset)
    suffix = gs.partition_label(args.partition, args.dirichlet_alpha)
    graph_dir = cfg.graph_dir(args.data_dir).parent / f"{cfg.name}{suffix}"
    if not graph_dir.exists():
        raise FileNotFoundError(f"Graph dir not found: {graph_dir}. Build graphs first.")
    device = torch.device(args.device)

    print(f"Multi-seed baseline on {cfg.name} [{args.partition}{suffix}]  seeds={args.seeds}")

    # load each org graph once; reuse across seeds (training reads masks, never mutates labels)
    org_graphs = {o: base.load_org_graph(graph_dir, o) for o in gs.ORG_IDS}

    # per_seed[seed][org] = metrics dict
    per_seed: Dict[int, Dict[str, Dict]] = {}
    t_all = time.time()
    for seed in args.seeds:
        print(f"\n  === seed {seed} ===")
        per_seed[seed] = {}
        for org in gs.ORG_IDS:
            torch.manual_seed(seed)
            np.random.seed(seed)
            t0 = time.time()
            # a per-seed shim so train_one_org's args.seed/args carry the current seed
            run_args = argparse.Namespace(**{**vars(args), "seed": seed})
            metrics = base.train_one_org(org_graphs[org], run_args, device)
            metrics["seconds"] = round(time.time() - t0, 1)
            per_seed[seed][org] = metrics
            print(f"    Org {org}: f1={metrics['f1']:.4f} bal_acc={metrics['balanced_accuracy']:.4f} "
                  f"pr_auc={metrics['pr_auc']:.4f} ({metrics['seconds']}s)")

    # aggregate: per org mean/std of each metric; macro (per-seed org-mean) mean/std
    per_org_stats: Dict[str, Dict[str, Dict]] = {}
    for org in gs.ORG_IDS:
        per_org_stats[org] = {
            m: _mean_std([per_seed[s][org][m] for s in args.seeds]) for m in METRIC_KEYS
        }
    macro_per_seed = {
        m: [float(np.mean([per_seed[s][o][m] for o in gs.ORG_IDS
                           if per_seed[s][o][m] is not None])) for s in args.seeds]
        for m in METRIC_KEYS
    }
    macro_stats = {m: _mean_std(macro_per_seed[m]) for m in METRIC_KEYS}

    results = {
        "experiment": "non_federated_local_baseline_multiseed",
        "role": "lower_bound_with_error_bars",
        "dataset": cfg.name,
        "partition_mode": args.partition,
        "seeds": args.seeds,
        "model": "HeteroGATv2 (to_hetero, 2 layers)",
        "hyperparams": {
            "epochs": args.epochs, "patience": args.patience, "hidden": args.hidden,
            "heads": args.heads, "dropout": args.dropout, "lr": args.lr,
            "weight_decay": args.weight_decay,
            "loss": "per-org class-weighted cross-entropy", "device": args.device,
        },
        "per_org_mean_std": per_org_stats,
        "macro_mean_std": macro_stats,
        "per_seed": {str(s): {o: {m: per_seed[s][o][m] for m in METRIC_KEYS}
                              for o in gs.ORG_IDS} for s in args.seeds},
        "total_seconds": round(time.time() - t_all, 1),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n  === F1 mean +/- std over seeds ===")
    for org in gs.ORG_IDS:
        s = per_org_stats[org]["f1"]
        print(f"    Org {org}: {s['mean']} +/- {s['std']}")
    ms = macro_stats["f1"]
    print(f"    Macro : {ms['mean']} +/- {ms['std']}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
