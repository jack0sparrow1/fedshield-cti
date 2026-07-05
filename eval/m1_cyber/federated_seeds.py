"""
Multi-seed in-process federated (FedAvg) eval -> error bars on the federation numbers.

Runs the exact `federated_eval` in-process FedAvg (`federated_train`) over several seeds and
reports **mean +/- std** of the global model's per-org and pooled test F1. Pairs with
`baseline_seeds.py` (local error bars) so the headline federation uplift can be stated with
variance, not a single seed.

Reuses `federated_eval` exactly (same FedAvg harness, masks, loss). Loads each org graph once
and re-seeds before each per-seed federated run.

Examples:
  python eval/m1_cyber/federated_seeds.py                              # v3, seeds 42-46, 30 rounds
  python eval/m1_cyber/federated_seeds.py --dataset NF-ToN-IoT-v2 --out eval/m1_cyber/federated_seeds_results_v2.json
  python eval/m1_cyber/federated_seeds.py --seeds 42 43 44 --rounds 30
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
import federated_eval as fed  # noqa: E402
import graph_schema as gs  # noqa: E402

METRIC_KEYS = ("f1", "precision", "recall", "auc_roc", "accuracy")


def _mean_std(vals: List[float]):
    v = [x for x in vals if x is not None]
    if not v:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4), "n": len(v)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-seed in-process FedAvg (error bars on federation)")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition", default="attack_family", choices=("attack_family", "dirichlet"))
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--local-epochs", type=int, default=3)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("federated_seeds_results.json"))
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

    print(f"Multi-seed in-process FedAvg on {cfg.name} [{args.partition}{suffix}]  seeds={args.seeds}")
    org_data = {o: base.load_org_graph(graph_dir, o).to(device) for o in gs.ORG_IDS}

    # --- resume: reload any seeds already computed in a prior (possibly killed) run ---
    per_seed: Dict[int, Dict] = {}
    if args.out.exists():
        try:
            prev = json.loads(args.out.read_text(encoding="utf-8"))
            per_seed = {int(k): v for k, v in prev.get("per_seed_full", {}).items()}
            if per_seed:
                print(f"  resuming: {sorted(per_seed)} already done, will skip them")
        except Exception:
            per_seed = {}

    def _write():
        done = sorted(per_seed)
        per_org_stats = {
            o: {m: _mean_std([per_seed[s]["per_org"][o][m] for s in done]) for m in METRIC_KEYS}
            for o in gs.ORG_IDS
        }
        pooled_stats = {m: _mean_std([per_seed[s]["pooled"][m] for s in done]) for m in METRIC_KEYS}
        results = {
            "experiment": "in_process_fedavg_multiseed",
            "role": "federated_with_error_bars",
            "dataset": cfg.name,
            "partition_mode": args.partition,
            "seeds": args.seeds,
            "seeds_completed": done,
            "model": "HeteroGATv2 (to_hetero, 2 layers), in-process FedAvg over 3 orgs",
            "hyperparams": {
                "rounds": args.rounds, "local_epochs": args.local_epochs, "hidden": args.hidden,
                "heads": args.heads, "dropout": args.dropout, "lr": args.lr,
                "weight_decay": args.weight_decay,
                "global_selection": "best pooled-val F1", "device": args.device,
            },
            "per_org_test_mean_std": per_org_stats,
            "pooled_test_mean_std": pooled_stats,
            "per_seed": {str(s): {"per_org_f1": {o: per_seed[s]["per_org"][o]["f1"] for o in gs.ORG_IDS},
                                  "pooled_f1": per_seed[s]["pooled"]["f1"],
                                  "best_round": per_seed[s]["best_round"]} for s in done},
            "per_seed_full": {str(s): per_seed[s] for s in done},  # for resume
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    t_all = time.time()
    for seed in args.seeds:
        if seed in per_seed:
            print(f"  seed {seed}: already done, skipping")
            continue
        print(f"\n  === seed {seed} ===")
        torch.manual_seed(seed)
        np.random.seed(seed)
        run_args = argparse.Namespace(**{**vars(args), "seed": seed})
        t0 = time.time()
        model, best_round, best_val = fed.federated_train(org_data, run_args, device)
        per_org = {o: fed.metrics_from_arrays(*fed._org_arrays(model, org_data[o], "test_mask"))
                   for o in gs.ORG_IDS}
        pooled = fed.metrics_from_arrays(*fed._pooled_arrays(model, org_data, "test_mask"))
        per_seed[seed] = {"per_org": per_org, "pooled": pooled,
                          "best_round": best_round, "seconds": round(time.time() - t0, 1)}
        _write()  # checkpoint after every seed so a kill only loses the in-progress seed
        print(f"    seed {seed}: per-org F1 "
              + " ".join(f"{o}={per_org[o]['f1']:.4f}" for o in gs.ORG_IDS)
              + f"  pooled={pooled['f1']:.4f}  (best@r{best_round}, {per_seed[seed]['seconds']}s) [checkpointed]")

    _write()

    done = sorted(per_seed)
    print("\n  === federated test F1 mean +/- std over seeds ===")
    for o in gs.ORG_IDS:
        s = _mean_std([per_seed[sd]["per_org"][o]["f1"] for sd in done])
        print(f"    Org {o}: {s['mean']} +/- {s['std']}")
    ps = _mean_std([per_seed[sd]["pooled"]["f1"] for sd in done])
    print(f"    Pooled: {ps['mean']} +/- {ps['std']}  (seeds {done}, total {round(time.time()-t_all,1)}s)")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
