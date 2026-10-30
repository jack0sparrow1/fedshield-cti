"""
Paper campaign orchestrator for FedShield-CTI.

Modes:
  smoke  one seed, deliberately tiny budgets, wiring validation only. Writes
         only to ``results/paper/smoke/`` and never touches paper result files.
  full   exactly the frozen five-seed local-only and FedAvg campaigns. Requires
         Gate 1 to have passed; writes ``results/paper/local_only_5seed.json``
         and ``results/paper/fedavg_5seed.json``.

The full campaign does not add seeds, models, datasets, ablations, or
hyperparameter search. It calls the same frozen runners used by the paper.

Examples:
  python eval/paper/run_campaign.py --mode smoke --seed 42
  python eval/paper/run_campaign.py --mode full
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "eval" / "m1_cyber"))
sys.path.insert(0, str(REPO_ROOT / "graph"))

import graph_schema as gs  # noqa: E402
import paper_common as pc  # noqa: E402

SMOKE_DIR = REPO_ROOT / "results" / "paper" / "smoke"
PAPER_DIR = REPO_ROOT / "results" / "paper"


def _graph_dir(cfg, data_dir: Path, partition: str, alpha: float) -> Path:
    suffix = gs.partition_label(partition, alpha)
    return cfg.graph_dir(data_dir).parent / f"{cfg.name}{suffix}"


def _check_graphs(graph_dir: Path) -> None:
    missing = [
        f"org_{org.lower()}_{split}.pt"
        for org in gs.ORG_IDS
        for split in pc.SPLIT_NAMES
        if not (graph_dir / f"org_{org.lower()}_{split}.pt").exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing split-isolated graphs in {graph_dir}: {missing}. "
            "Build with graph/graph_builder.py --split-mode isolated."
        )
    stats = graph_dir / "graph_stats.json"
    if not stats.exists():
        raise FileNotFoundError(f"Missing graph manifest: {stats}")
    manifest = json.loads(stats.read_text(encoding="utf-8"))
    if manifest.get("fit_split") != "train":
        raise ValueError("graph_stats.json does not declare fit_split='train'")


def _smoke(args) -> int:
    import torch

    cfg = gs.get_config(args.dataset)
    graph_dir = _graph_dir(cfg, args.data_dir, args.partition, args.dirichlet_alpha)
    _check_graphs(graph_dir)

    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    device = args.device
    print(f"SMOKE campaign on {cfg.name}  seed={args.seed}  graphs={graph_dir}")
    print(
        f"  smoke budgets: local-only {args.smoke_local_epochs} epochs; "
        f"FedAvg {args.smoke_rounds} rounds x {args.smoke_fedavg_local_epochs} local epochs"
    )

    graphs = pc.load_all_split_graphs(graph_dir, device)
    train_graphs = {org: graphs[org]["train"] for org in gs.ORG_IDS}
    val_graphs = {org: graphs[org]["val"] for org in gs.ORG_IDS}

    pc.set_seed(args.seed)
    init_state, init_hash, param_count, _ = pc.make_initial_state(
        args.seed, args.hidden, args.heads, args.dropout, device
    )

    t0 = time.time()
    local_models, local_diag = pc.train_local_only(
        train_graphs,
        init_state,
        val_graphs=val_graphs,
        epochs=args.smoke_local_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden=args.hidden,
        heads=args.heads,
        dropout=args.dropout,
        device=device,
    )
    local_eval = pc.evaluate_models(local_models, graphs, "test")
    local_payload = {
        "smoke": True,
        "not_paper_results": True,
        "purpose": "wiring validation only",
        "protocol_version": pc.PROTOCOL_VERSION,
        "seed": args.seed,
        "model": pc.MODEL_DESCRIPTION,
        "parameter_count": param_count,
        "initialization": {"state_hash": init_hash, "scheme": "seed-specific matched init"},
        "budget": {
            "epochs": args.smoke_local_epochs,
            "optimizer": "one persistent Adam",
            "optimizer_steps_per_org": args.smoke_local_epochs,
            "matches_full_budget": args.smoke_local_epochs == pc.LOCAL_ONLY_EPOCHS,
        },
        "orgs": local_eval["per_org"],
        "organization_mean_f1": local_eval["organization_mean_f1"],
        "pooled": local_eval["pooled"],
        "pooled_f1": local_eval["pooled"]["f1"],
        "class_macro_f1": local_eval["class_macro_f1"],
        "diagnostics": local_diag,
        "seconds": round(time.time() - t0, 1),
    }
    pc.write_json(SMOKE_DIR / "local_only_smoke.json", local_payload)

    t0 = time.time()
    global_model, fed_info = pc.fedavg_train(
        train_graphs,
        init_state,
        val_graphs=val_graphs,
        rounds=args.smoke_rounds,
        local_epochs=args.smoke_fedavg_local_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden=args.hidden,
        heads=args.heads,
        dropout=args.dropout,
        device=device,
    )
    fed_eval = pc.evaluate_models(
        {org: global_model for org in gs.ORG_IDS}, graphs, "test"
    )
    fed_payload = {
        "smoke": True,
        "not_paper_results": True,
        "purpose": "wiring validation only",
        "protocol_version": pc.PROTOCOL_VERSION,
        "seed": args.seed,
        "model": pc.MODEL_DESCRIPTION,
        "parameter_count": param_count,
        "initialization": {"state_hash": init_hash, "scheme": "seed-specific matched init"},
        "budget": {
            "rounds": args.smoke_rounds,
            "local_epochs": args.smoke_fedavg_local_epochs,
            "optimizer": "fresh Adam per client per round",
            "optimizer_steps_per_org": args.smoke_rounds * args.smoke_fedavg_local_epochs,
            "matches_full_budget": (
                args.smoke_rounds == pc.FEDAVG_ROUNDS
                and args.smoke_fedavg_local_epochs == pc.FEDAVG_LOCAL_EPOCHS
            ),
        },
        "fedavg": fed_info,
        "orgs": fed_eval["per_org"],
        "organization_mean_f1": fed_eval["organization_mean_f1"],
        "pooled": fed_eval["pooled"],
        "pooled_f1": fed_eval["pooled"]["f1"],
        "class_macro_f1": fed_eval["class_macro_f1"],
        "seconds": round(time.time() - t0, 1),
    }
    pc.write_json(SMOKE_DIR / "fedavg_smoke.json", fed_payload)

    summary = {
        "smoke": True,
        "not_paper_results": True,
        "seed": args.seed,
        "graph_dir": str(graph_dir),
        "parameter_count": param_count,
        "initialization_hashes": {
            "local_only": local_payload["initialization"]["state_hash"],
            "fedavg": fed_payload["initialization"]["state_hash"],
            "match": (
                local_payload["initialization"]["state_hash"]
                == fed_payload["initialization"]["state_hash"]
            ),
        },
        "budgets": {
            "local_only": local_payload["budget"],
            "fedavg": fed_payload["budget"],
            "same_updates_per_org": (
                local_payload["budget"]["optimizer_steps_per_org"]
                == fed_payload["budget"]["optimizer_steps_per_org"]
            ),
        },
        "local_only": {
            "organization_mean_f1": local_payload["organization_mean_f1"],
            "pooled_f1": local_payload["pooled_f1"],
            "class_macro_f1": local_payload["class_macro_f1"],
            "seconds": local_payload["seconds"],
        },
        "fedavg": {
            "organization_mean_f1": fed_payload["organization_mean_f1"],
            "pooled_f1": fed_payload["pooled_f1"],
            "class_macro_f1": fed_payload["class_macro_f1"],
            "seconds": fed_payload["seconds"],
        },
        "artifacts": {
            "local_only": str(SMOKE_DIR / "local_only_smoke.json"),
            "fedavg": str(SMOKE_DIR / "fedavg_smoke.json"),
        },
    }
    pc.write_json(SMOKE_DIR / "smoke_summary.json", summary)
    print("\n  === smoke summary ===")
    print(f"  init hashes match: {summary['initialization_hashes']['match']}")
    print(f"  same updates per org: {summary['budgets']['same_updates_per_org']}")
    print(
        f"  local-only: org_mean_f1={summary['local_only']['organization_mean_f1']:.4f} "
        f"pooled_f1={summary['local_only']['pooled_f1']:.4f} "
        f"({summary['local_only']['seconds']}s)"
    )
    print(
        f"  FedAvg:     org_mean_f1={summary['fedavg']['organization_mean_f1']:.4f} "
        f"pooled_f1={summary['fedavg']['pooled_f1']:.4f} "
        f"({summary['fedavg']['seconds']}s)"
    )
    print(f"\nWrote {SMOKE_DIR / 'smoke_summary.json'}")
    return 0


def _full(args) -> int:
    if tuple(args.seeds) != pc.SEEDS:
        raise ValueError(
            f"Full campaign requires exactly seeds {list(pc.SEEDS)}; got {args.seeds}"
        )
    cfg = gs.get_config(args.dataset)
    graph_dir = _graph_dir(cfg, args.data_dir, args.partition, args.dirichlet_alpha)
    _check_graphs(graph_dir)
    PAPER_DIR.mkdir(parents=True, exist_ok=True)

    common = [
        "--dataset", args.dataset,
        "--partition", args.partition,
        "--data-dir", str(args.data_dir),
        "--device", args.device,
    ]
    local_cmd = [
        sys.executable,
        str(REPO_ROOT / "eval" / "m1_cyber" / "baseline_seeds.py"),
        *common,
        "--seeds", *[str(s) for s in pc.SEEDS],
        "--epochs", str(pc.LOCAL_ONLY_EPOCHS),
        "--out", str(PAPER_DIR / "local_only_5seed.json"),
    ]
    fed_cmd = [
        sys.executable,
        str(REPO_ROOT / "eval" / "m1_cyber" / "federated_seeds.py"),
        *common,
        "--seeds", *[str(s) for s in pc.SEEDS],
        "--rounds", str(pc.FEDAVG_ROUNDS),
        "--local-epochs", str(pc.FEDAVG_LOCAL_EPOCHS),
        "--out", str(PAPER_DIR / "fedavg_5seed.json"),
    ]

    print("FULL campaign: local-only seeds 42-46")
    subprocess.run(local_cmd, check=True)
    print("FULL campaign: FedAvg seeds 42-46")
    subprocess.run(fed_cmd, check=True)
    print("\nFull campaign complete. Run eval/paper/analyze.py for paired analysis.")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FedShield-CTI paper campaign orchestrator")
    p.add_argument("--mode", choices=("smoke", "full"), required=True)
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition", default="attack_family", choices=("attack_family", "dirichlet"))
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=pc.SEEDS[0], help="smoke seed only")
    p.add_argument("--seeds", type=int, nargs="+", default=list(pc.SEEDS), help="full-mode seeds")
    p.add_argument("--hidden", type=int, default=pc.HIDDEN)
    p.add_argument("--heads", type=int, default=pc.HEADS)
    p.add_argument("--dropout", type=float, default=pc.DROPOUT)
    p.add_argument("--lr", type=float, default=pc.LR)
    p.add_argument("--weight-decay", type=float, default=pc.WEIGHT_DECAY)
    p.add_argument("--smoke-local-epochs", type=int, default=2)
    p.add_argument("--smoke-rounds", type=int, default=2)
    p.add_argument("--smoke-fedavg-local-epochs", type=int, default=1)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "smoke":
        raise SystemExit(_smoke(args))
    raise SystemExit(_full(args))


if __name__ == "__main__":
    main()
