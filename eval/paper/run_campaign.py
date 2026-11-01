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
  python eval/paper/run_campaign.py --mode smoke --seed 42 --device cuda --smoke-dir results/paper/gpu_smoke
  python eval/paper/run_campaign.py --mode full --device cuda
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


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _smoke_dir(args) -> Path:
    path = Path(args.smoke_dir)
    if not path.is_absolute():
        path = (REPO_ROOT / path).resolve()
    return path


def _check_smoke_dir_device(smoke_dir: Path, device_type: str) -> None:
    summary_path = smoke_dir / "smoke_summary.json"
    if not summary_path.exists():
        return
    previous = pc.read_json(summary_path)
    previous_type = (previous.get("environment") or {}).get("device_type", "cpu")
    if previous_type != device_type:
        raise RuntimeError(
            f"Refusing to write {device_type!r} smoke results into {smoke_dir}: "
            f"existing smoke summary used {previous_type!r}. Use a separate "
            "--smoke-dir so CPU and GPU smoke artifacts stay isolated."
        )


def _check_output_device(path: Path, device_type: str) -> None:
    if not path.exists():
        return
    previous = pc.read_json(path)
    previous_type = (previous.get("environment") or {}).get("device_type", "cpu")
    if previous_type != device_type:
        raise RuntimeError(
            f"Refusing to overwrite {path}: existing results used device type "
            f"{previous_type!r}, requested {device_type!r}. Preserve the old file "
            "and choose a separate output path."
        )


def _verify_result_device(path: Path, device_type: str) -> Dict:
    if not path.exists():
        raise RuntimeError(f"Expected result file was not written: {path}")
    payload = pc.read_json(path)
    actual = (payload.get("environment") or {}).get("device_type", "cpu")
    if actual != device_type:
        raise RuntimeError(
            f"Result {path} records device type {actual!r}, expected {device_type!r}."
        )
    return payload


def _start_manifest(
    args,
    env_info: Dict,
    graph_dir: Path,
    local_out: Path,
    fed_out: Path,
    local_cmd,
    fed_cmd,
) -> Dict:
    path = PAPER_DIR / "campaign_manifest.json"
    attempts = []
    if path.exists():
        previous = pc.read_json(path)
        previous_type = (previous.get("environment") or {}).get("device_type", "cpu")
        if previous_type != env_info["device_type"]:
            raise RuntimeError(
                f"Refusing to reuse {path}: existing manifest records device type "
                f"{previous_type!r}, requested {env_info['device_type']!r}."
            )
        attempts = list(previous.get("attempts", []))

    attempt = {
        "attempt": len(attempts) + 1,
        "started_at_utc": _utc_now(),
        "status": "running",
        "device": pc.device_provenance(env_info["resolved_device"]),
        "commands": {"local_only": local_cmd, "fedavg": fed_cmd},
        "outputs": {"local_only": str(local_out), "fedavg": str(fed_out)},
        "arm_status": {"local_only": "pending", "fedavg": "pending"},
    }
    payload = {
        "campaign": "FedShield-CTI paper finalization",
        "mode": "full",
        "protocol_version": pc.PROTOCOL_VERSION,
        "dataset": args.dataset,
        "partition": args.partition,
        "dirichlet_alpha": args.dirichlet_alpha,
        "graph_dir": str(graph_dir),
        "seeds": list(pc.SEEDS),
        "device": pc.device_provenance(env_info["resolved_device"]),
        "environment": env_info,
        "protocol": pc.protocol_metadata(),
        "attempts": attempts + [attempt],
    }
    pc.write_json(path, payload)
    return path


def _update_manifest(path: Path, **updates) -> None:
    payload = pc.read_json(path)
    payload["attempts"][-1].update(updates)
    payload["updated_at_utc"] = _utc_now()
    pc.write_json(path, payload)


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

    device = pc.require_device(args.device)
    env_info = pc.environment_info(device)
    smoke_dir = _smoke_dir(args)
    _check_smoke_dir_device(smoke_dir, env_info["device_type"])
    smoke_dir.mkdir(parents=True, exist_ok=True)

    print(f"SMOKE campaign on {cfg.name}  seed={args.seed}  graphs={graph_dir}")
    print(f"  device: {device}  GPU: {env_info.get('device_name')}")
    print(
        f"  environment: python {env_info['python']}  torch {env_info['torch']}  "
        f"CUDA {env_info['torch_cuda_build']}  PyG {env_info['torch_geometric']}  "
        f"driver {env_info.get('driver_version')}"
    )
    print(
        f"  smoke budgets: local-only {args.smoke_local_epochs} epochs; "
        f"FedAvg {args.smoke_rounds} rounds x {args.smoke_fedavg_local_epochs} local epochs"
    )

    graphs = pc.load_all_split_graphs(graph_dir, device)
    graph_device = {
        org: {
            split: pc.verify_graph_device(graphs[org][split], device)
            for split in pc.SPLIT_NAMES
        }
        for org in gs.ORG_IDS
    }
    train_graphs = {org: graphs[org]["train"] for org in gs.ORG_IDS}
    val_graphs = {org: graphs[org]["val"] for org in gs.ORG_IDS}

    pc.set_seed(args.seed)
    init_state, init_hash, param_count, _ = pc.make_initial_state(
        args.seed, args.hidden, args.heads, args.dropout, device
    )

    pc.reset_peak_memory_stats(device)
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
    local_seconds = time.time() - t0
    local_peak = pc.device_memory_stats(device)
    local_model_device = {
        org: pc.verify_model_device(model, device) for org, model in local_models.items()
    }
    local_payload = {
        "smoke": True,
        "not_paper_results": True,
        "purpose": "wiring validation only",
        "protocol_version": pc.PROTOCOL_VERSION,
        "seed": args.seed,
        "model": pc.MODEL_DESCRIPTION,
        "parameter_count": param_count,
        "device": pc.device_provenance(device),
        "environment": env_info,
        "model_device": {
            "per_org": local_model_device,
            "all_models_verified": True,
        },
        "graph_device": {
            "all_graphs_verified": True,
            "graphs": graph_device,
        },
        "peak_memory": local_peak,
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
        "runtime_seconds": round(local_seconds, 3),
        "seconds": round(local_seconds, 1),
    }
    pc.write_json(smoke_dir / "local_only_smoke.json", local_payload)

    pc.reset_peak_memory_stats(device)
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
    fed_seconds = time.time() - t0
    fed_peak = pc.device_memory_stats(device)
    fed_model_device = pc.verify_model_device(global_model, device)
    fed_payload = {
        "smoke": True,
        "not_paper_results": True,
        "purpose": "wiring validation only",
        "protocol_version": pc.PROTOCOL_VERSION,
        "seed": args.seed,
        "model": pc.MODEL_DESCRIPTION,
        "parameter_count": param_count,
        "device": pc.device_provenance(device),
        "environment": env_info,
        "model_device": {
            "global_model": fed_model_device,
            "all_models_verified": True,
        },
        "graph_device": {
            "all_graphs_verified": True,
            "graphs": graph_device,
        },
        "peak_memory": fed_peak,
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
        "runtime_seconds": round(fed_seconds, 3),
        "seconds": round(fed_seconds, 1),
    }
    pc.write_json(smoke_dir / "fedavg_smoke.json", fed_payload)

    hashes_match = (
        local_payload["initialization"]["state_hash"]
        == fed_payload["initialization"]["state_hash"]
    )
    same_updates = (
        local_payload["budget"]["optimizer_steps_per_org"]
        == fed_payload["budget"]["optimizer_steps_per_org"]
    )
    all_models_verified = bool(
        local_payload["model_device"]["all_models_verified"]
        and fed_payload["model_device"]["all_models_verified"]
    )
    all_graphs_verified = all(
        info["all_tensors_on_device"]
        for org in graph_device
        for info in graph_device[org].values()
    )
    if not hashes_match:
        raise RuntimeError("Smoke failed: local-only and FedAvg initialization hashes differ")
    if not same_updates:
        raise RuntimeError("Smoke failed: arms used different local update budgets")
    if not all_models_verified:
        raise RuntimeError("Smoke failed: a model was not fully on the requested device")
    if not all_graphs_verified:
        raise RuntimeError("Smoke failed: a graph tensor was not on the requested device")

    summary = {
        "smoke": True,
        "not_paper_results": True,
        "seed": args.seed,
        "graph_dir": str(graph_dir),
        "device": pc.device_provenance(device),
        "environment": env_info,
        "parameter_count": param_count,
        "initialization_hashes": {
            "local_only": local_payload["initialization"]["state_hash"],
            "fedavg": fed_payload["initialization"]["state_hash"],
            "match": hashes_match,
        },
        "budgets": {
            "local_only": local_payload["budget"],
            "fedavg": fed_payload["budget"],
            "same_updates_per_org": same_updates,
        },
        "device_verification": {
            "models_all_verified": all_models_verified,
            "graphs_all_verified": all_graphs_verified,
        },
        "peak_memory": {
            "local_only": local_peak,
            "fedavg": fed_peak,
        },
        "runtime_seconds": {
            "local_only": round(local_seconds, 3),
            "fedavg": round(fed_seconds, 3),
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
            "local_only": str(smoke_dir / "local_only_smoke.json"),
            "fedavg": str(smoke_dir / "fedavg_smoke.json"),
        },
    }
    pc.write_json(smoke_dir / "smoke_summary.json", summary)
    print("\n  === smoke summary ===")
    print(f"  device: {device}  model tensors verified: {all_models_verified}")
    print(f"  graph tensors verified: {all_graphs_verified}")
    print(f"  init hashes match: {hashes_match}")
    print(f"  same updates per org: {same_updates}")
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
    if env_info["device_type"] == "cuda":
        print(
            f"  peak memory: local-only {local_peak['peak_allocated_bytes'] / 1024**2:.1f} MiB "
            f"allocated / {local_peak['peak_reserved_bytes'] / 1024**2:.1f} MiB reserved; "
            f"FedAvg {fed_peak['peak_allocated_bytes'] / 1024**2:.1f} MiB allocated / "
            f"{fed_peak['peak_reserved_bytes'] / 1024**2:.1f} MiB reserved"
        )
    print(f"\nWrote {smoke_dir / 'smoke_summary.json'}")
    return 0


def _full(args) -> int:
    if tuple(args.seeds) != pc.SEEDS:
        raise ValueError(
            f"Full campaign requires exactly seeds {list(pc.SEEDS)}; got {args.seeds}"
        )
    cfg = gs.get_config(args.dataset)
    graph_dir = _graph_dir(cfg, args.data_dir, args.partition, args.dirichlet_alpha)
    _check_graphs(graph_dir)
    device = pc.require_device(args.device)
    env_info = pc.environment_info(device)
    PAPER_DIR.mkdir(parents=True, exist_ok=True)

    local_out = PAPER_DIR / "local_only_5seed.json"
    fed_out = PAPER_DIR / "fedavg_5seed.json"
    _check_output_device(local_out, env_info["device_type"])
    _check_output_device(fed_out, env_info["device_type"])

    common = [
        "--dataset", args.dataset,
        "--partition", args.partition,
        "--data-dir", str(args.data_dir),
        "--device", device,
    ]
    local_cmd = [
        sys.executable,
        str(REPO_ROOT / "eval" / "m1_cyber" / "baseline_seeds.py"),
        *common,
        "--seeds", *[str(s) for s in pc.SEEDS],
        "--epochs", str(pc.LOCAL_ONLY_EPOCHS),
        "--out", str(local_out),
    ]
    fed_cmd = [
        sys.executable,
        str(REPO_ROOT / "eval" / "m1_cyber" / "federated_seeds.py"),
        *common,
        "--seeds", *[str(s) for s in pc.SEEDS],
        "--rounds", str(pc.FEDAVG_ROUNDS),
        "--local-epochs", str(pc.FEDAVG_LOCAL_EPOCHS),
        "--out", str(fed_out),
    ]

    manifest_path = _start_manifest(
        args, env_info, graph_dir, local_out, fed_out, local_cmd, fed_cmd
    )
    print("FULL campaign: local-only seeds 42-46")
    print(f"  device: {device}  GPU: {env_info.get('device_name')}")
    print(
        f"  environment: python {env_info['python']}  torch {env_info['torch']}  "
        f"CUDA {env_info['torch_cuda_build']}  PyG {env_info['torch_geometric']}  "
        f"driver {env_info.get('driver_version')}"
    )
    print(f"  manifest: {manifest_path}")
    try:
        _update_manifest(
            manifest_path,
            arm_status={"local_only": "running", "fedavg": "pending"},
        )
        subprocess.run(local_cmd, check=True)
        local_payload = _verify_result_device(local_out, env_info["device_type"])
        _update_manifest(
            manifest_path,
            arm_status={"local_only": "complete", "fedavg": "running"},
            result_summary={
                "local_only": {
                    "seeds_completed": local_payload.get("seeds_completed"),
                    "aggregate": local_payload.get("aggregate"),
                }
            },
        )

        print("FULL campaign: FedAvg seeds 42-46")
        subprocess.run(fed_cmd, check=True)
        fed_payload = _verify_result_device(fed_out, env_info["device_type"])
        _update_manifest(
            manifest_path,
            status="complete",
            finished_at_utc=_utc_now(),
            arm_status={"local_only": "complete", "fedavg": "complete"},
            result_summary={
                "local_only": {
                    "seeds_completed": local_payload.get("seeds_completed"),
                    "aggregate": local_payload.get("aggregate"),
                },
                "fedavg": {
                    "seeds_completed": fed_payload.get("seeds_completed"),
                    "aggregate": fed_payload.get("aggregate"),
                },
            },
        )
    except Exception as exc:
        try:
            _update_manifest(
                manifest_path,
                status="failed",
                finished_at_utc=_utc_now(),
                error=repr(exc),
            )
        except Exception:
            pass
        raise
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
    p.add_argument(
        "--smoke-dir",
        type=Path,
        default=SMOKE_DIR,
        help="smoke output directory (default: results/paper/smoke)",
    )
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
