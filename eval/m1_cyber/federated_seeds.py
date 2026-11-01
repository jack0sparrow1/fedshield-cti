"""
Five-seed FedAvg runner for the FedShield-CTI paper.

Runs the frozen FedAvg protocol for seeds 42-46:
  * 30 communication rounds x 3 local epochs;
  * a fresh local Adam per client per round;
  * the same seed-specific initialization as the local-only arm;
  * final global state evaluated; no best-round selection.

Output: ``results/paper/fedavg_5seed.json`` by default, checkpointed after every
seed.

Example:
  python eval/m1_cyber/federated_seeds.py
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
import paper_common as pc  # noqa: E402


def _mean_std(values: List[float]):
    vals = [x for x in values if x is not None]
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": round(float(np.mean(vals)), 4),
        "std": round(float(np.std(vals)), 4),
        "n": len(vals),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Five-seed FedAvg paper arm")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition", default="attack_family", choices=("attack_family", "dirichlet"))
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    p.add_argument("--seeds", type=int, nargs="+", default=list(pc.SEEDS))
    p.add_argument("--rounds", type=int, default=pc.FEDAVG_ROUNDS)
    p.add_argument("--local-epochs", type=int, default=pc.FEDAVG_LOCAL_EPOCHS)
    p.add_argument("--hidden", type=int, default=pc.HIDDEN)
    p.add_argument("--heads", type=int, default=pc.HEADS)
    p.add_argument("--dropout", type=float, default=pc.DROPOUT)
    p.add_argument("--lr", type=float, default=pc.LR)
    p.add_argument("--weight-decay", type=float, default=pc.WEIGHT_DECAY)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results" / "paper" / "fedavg_5seed.json",
    )
    return p.parse_args()


def main() -> None:
    torch, _, _ = base._import_torch()
    args = parse_args()
    device = pc.require_device(args.device)
    env_info = pc.environment_info(device)

    cfg = gs.get_config(args.dataset)
    suffix = gs.partition_label(args.partition, args.dirichlet_alpha)
    graph_dir = cfg.graph_dir(args.data_dir).parent / f"{cfg.name}{suffix}"
    if not graph_dir.exists():
        raise FileNotFoundError(f"Graph dir not found: {graph_dir}. Build split graphs first.")

    print(f"FedAvg five-seed runner on {cfg.name} [{args.partition}{suffix}]")
    print(f"  device: {device}  GPU: {env_info.get('device_name')}")
    print(
        f"  environment: python {env_info['python']}  torch {env_info['torch']}  "
        f"CUDA {env_info['torch_cuda_build']}  PyG {env_info['torch_geometric']}  "
        f"driver {env_info.get('driver_version')}"
    )

    graphs = pc.load_all_split_graphs(graph_dir, device)
    for org in gs.ORG_IDS:
        for split in pc.SPLIT_NAMES:
            pc.verify_graph_device(graphs[org][split], device)
    train_graphs = {org: graphs[org]["train"] for org in gs.ORG_IDS}
    val_graphs = {org: graphs[org]["val"] for org in gs.ORG_IDS}

    per_seed: Dict[int, Dict] = {}
    if args.out.exists():
        try:
            previous = json.loads(args.out.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"Cannot read existing results {args.out}; refusing to overwrite them."
            ) from exc
        pc.assert_resume_device(previous, device, args.out)
        for seed_str, rec in previous.get("per_seed", {}).items():
            seed = int(seed_str)
            if seed in args.seeds and rec.get("complete"):
                per_seed[seed] = rec
        if per_seed:
            print(f"  resuming: {sorted(per_seed)} already complete on {device}")

    def _write():
        done = sorted(per_seed)
        aggregate = {
            "organization_mean_f1": _mean_std(
                [per_seed[s]["organization_mean_f1"] for s in done]
            ),
            "pooled_f1": _mean_std([per_seed[s]["pooled_f1"] for s in done]),
            "class_macro_f1": _mean_std([per_seed[s]["class_macro_f1"] for s in done]),
            "per_org_f1": {
                org: _mean_std([per_seed[s]["orgs"][org]["f1"] for s in done])
                for org in gs.ORG_IDS
            },
        }
        payload = {
            "experiment": "fedavg_5seed",
            "protocol": pc.protocol_metadata(),
            "dataset": cfg.name,
            "partition_mode": args.partition,
            "seeds": args.seeds,
            "seeds_completed": done,
            "device": pc.device_provenance(device),
            "environment": env_info,
            "model": pc.MODEL_DESCRIPTION,
            "parameter_count": next(
                (per_seed[s].get("parameter_count") for s in done if per_seed[s].get("parameter_count")),
                None,
            ),
            "initialization_hashes": {
                str(s): per_seed[s]["initialization"]["state_hash"] for s in done
            },
            "per_seed": {str(s): per_seed[s] for s in done},
            "aggregate": aggregate,
            "total_seconds": round(
                float(sum(per_seed[s].get("seconds", 0.0) for s in done)), 1
            ),
        }
        pc.write_json(args.out, payload)

    t_all = time.time()
    for seed in args.seeds:
        if seed in per_seed:
            print(f"  seed {seed}: already complete, skipping")
            continue
        print(f"\n  === seed {seed} ===")
        pc.set_seed(seed)
        pc.reset_peak_memory_stats(device)
        t0 = time.time()
        init_state, init_hash, param_count, _ = pc.make_initial_state(
            seed, args.hidden, args.heads, args.dropout, device
        )
        global_model, fed_info = pc.fedavg_train(
            train_graphs,
            init_state,
            val_graphs=val_graphs,
            rounds=args.rounds,
            local_epochs=args.local_epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            hidden=args.hidden,
            heads=args.heads,
            dropout=args.dropout,
            device=device,
        )
        pc.verify_model_device(global_model, device)
        evaluation = pc.evaluate_models(
            {org: global_model for org in gs.ORG_IDS}, graphs, "test"
        )
        peak_memory = pc.device_memory_stats(device)
        final_round = fed_info["round_info"][-1] if fed_info["round_info"] else {}
        final_val = final_round.get("val", {})
        for org in gs.ORG_IDS:
            evaluation["per_org"][org]["val"] = final_val.get("per_org", {}).get(org)
        per_seed[seed] = {
            "complete": True,
            "seed": seed,
            "device": device,
            "device_type": env_info["device_type"],
            "initialization": {
                "scheme": "same seed-specific state dict as the local-only arm",
                "state_hash": init_hash,
            },
            "parameter_count": param_count,
            "orgs": evaluation["per_org"],
            "organization_mean_f1": evaluation["organization_mean_f1"],
            "pooled": evaluation["pooled"],
            "pooled_f1": evaluation["pooled"]["f1"],
            "class_macro_f1": evaluation["class_macro_f1"],
            "fedavg": fed_info,
            "peak_memory": peak_memory,
            "seconds": round(time.time() - t0, 1),
        }
        _write()
        print(
            f"    organization_mean_f1={evaluation['organization_mean_f1']:.4f}  "
            f"pooled_f1={evaluation['pooled']['f1']:.4f}  "
            f"class_macro_f1={evaluation['class_macro_f1']:.4f}  "
            f"({per_seed[seed]['seconds']}s) [checkpointed]"
        )

    _write()
    done = sorted(per_seed)
    print("\n  === FedAvg aggregate ===")
    for org in gs.ORG_IDS:
        stat = _mean_std([per_seed[s]["orgs"][org]["f1"] for s in done])
        print(f"    Org {org} F1: {stat['mean']} +/- {stat['std']}")
    stat = _mean_std([per_seed[s]["organization_mean_f1"] for s in done])
    print(f"    organization_mean_f1: {stat['mean']} +/- {stat['std']}")
    print(f"    seeds: {done}  total: {round(time.time() - t_all, 1)}s")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
