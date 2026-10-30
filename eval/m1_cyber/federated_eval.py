"""
FedAvg arm for the FedShield-CTI paper.

In-process FedAvg over the three organization train graphs:
  * 30 communication rounds x 3 local epochs;
  * a fresh local Adam optimizer per client per round;
  * size-weighted weight averaging by local train-row count;
  * no raw-data pooling, no Flower, no FedProx, no SecAgg;
  * no early stopping and no best-round selection: the state after round 30 is
    evaluated;
  * validation is diagnostic only.

The same seed-specific initial state as the local-only arm is loaded into the
global model and every client. All data, model, loss, and optimizer
hyperparameters match the local-only arm; only the optimizer-state lifecycle
differs by algorithm.

Legacy full-graph helpers used by other analysis modules (``_predict``,
``_org_arrays``, ``_pooled_arrays``, ``metrics_from_arrays``) are retained.

Examples:
  python eval/m1_cyber/federated_eval.py --seed 42
  python eval/m1_cyber/federated_eval.py --seed 42 --out results/paper/fedavg_42.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(REPO_ROOT / "graph"))

import baseline_eval as base  # noqa: E402
import graph_schema as gs  # noqa: E402
import paper_common as pc  # noqa: E402


# Legacy prediction/metric helpers --------------------------------------------

def _predict(model, data):
    """One forward pass -> (preds, prob_of_class1) for flow_session."""
    torch, _, _ = base._import_torch()
    model.eval()
    with torch.no_grad():
        logits = model(data.x_dict, data.edge_index_dict)
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = logits.argmax(dim=1)
    return preds, probs


def _org_arrays(model, data, mask_name: str):
    """(y_true, y_pred, y_prob) for one org under the given mask."""
    fs = data["flow_session"]
    mask = getattr(fs, mask_name)
    preds, probs = _predict(model, data)
    return (
        fs.y[mask].cpu().numpy(),
        preds[mask].cpu().numpy(),
        probs[mask].cpu().numpy(),
    )


def _pooled_arrays(model, org_data: Dict, mask_name: str):
    """Concatenate (y_true, y_pred, y_prob) across all orgs under one model."""
    yt, yp, ypr = [], [], []
    for org in gs.ORG_IDS:
        a, b, c = _org_arrays(model, org_data[org], mask_name)
        yt.append(a)
        yp.append(b)
        ypr.append(c)
    return np.concatenate(yt), np.concatenate(yp), np.concatenate(ypr)


def metrics_from_arrays(y_true, y_pred, y_prob) -> Dict:
    return pc.metrics_from_arrays(y_true, y_pred, y_prob)


# Paper arm -------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FedAvg split-isolated GATv2 arm (paper)")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition", default="attack_family", choices=("attack_family", "dirichlet"))
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    p.add_argument("--rounds", type=int, default=pc.FEDAVG_ROUNDS, help="FedAvg communication rounds")
    p.add_argument(
        "--local-epochs",
        type=int,
        default=pc.FEDAVG_LOCAL_EPOCHS,
        help="local full-batch epochs per client per round",
    )
    p.add_argument("--hidden", type=int, default=pc.HIDDEN)
    p.add_argument("--heads", type=int, default=pc.HEADS)
    p.add_argument("--dropout", type=float, default=pc.DROPOUT)
    p.add_argument("--lr", type=float, default=pc.LR)
    p.add_argument("--weight-decay", type=float, default=pc.WEIGHT_DECAY)
    p.add_argument("--seed", type=int, default=gs.RANDOM_SEED)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).with_name("federated_results.json"),
    )
    return p.parse_args()


def main() -> None:
    torch, _, _ = base._import_torch()
    args = parse_args()
    device = pc.require_device(args.device)
    env_info = pc.environment_info(device)
    pc.set_seed(args.seed)

    cfg = gs.get_config(args.dataset)
    suffix = gs.partition_label(args.partition, args.dirichlet_alpha)
    graph_dir = cfg.graph_dir(args.data_dir).parent / f"{cfg.name}{suffix}"
    if not graph_dir.exists():
        raise FileNotFoundError(
            f"Graph dir not found: {graph_dir}. Build split graphs with "
            "graph/graph_builder.py --split-mode isolated first."
        )

    print(f"FedAvg paper arm on {cfg.name} [{args.partition}{suffix}]")
    print(f"  graphs: {graph_dir}")
    print(
        f"  device: {device}  GPU: {env_info.get('device_name')}  rounds: {args.rounds}  "
        f"local_epochs: {args.local_epochs}  hidden: {args.hidden}  "
        f"heads: {args.heads}  seed: {args.seed}"
    )
    print(
        f"  environment: python {env_info['python']}  torch {env_info['torch']}  "
        f"CUDA {env_info['torch_cuda_build']}  PyG {env_info['torch_geometric']}  "
        f"driver {env_info.get('driver_version')}"
    )

    t_all = time.time()
    graphs = pc.load_all_split_graphs(graph_dir, device)
    for org in gs.ORG_IDS:
        for split in pc.SPLIT_NAMES:
            pc.verify_graph_device(graphs[org][split], device)
    init_state, init_hash, param_count, _ = pc.make_initial_state(
        args.seed, args.hidden, args.heads, args.dropout, device
    )
    print(f"  initial state: {init_hash[:16]}...  parameters: {param_count:,}")

    train_graphs = {org: graphs[org]["train"] for org in gs.ORG_IDS}
    val_graphs = {org: graphs[org]["val"] for org in gs.ORG_IDS}

    pc.reset_peak_memory_stats(device)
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
    model_device = pc.verify_model_device(global_model, device)
    evaluation = pc.evaluate_models(
        {org: global_model for org in gs.ORG_IDS}, graphs, "test"
    )
    peak_memory = pc.device_memory_stats(device)

    final_round = fed_info["round_info"][-1] if fed_info["round_info"] else {}
    final_val = final_round.get("val", {})
    for org in gs.ORG_IDS:
        evaluation["per_org"][org]["val"] = final_val.get("per_org", {}).get(org)
        evaluation["per_org"][org]["global_model"] = "shared FedAvg global model"

    results = {
        "experiment": "fedavg_split_isolated",
        "protocol": pc.protocol_metadata(),
        "dataset": cfg.name,
        "partition_mode": args.partition,
        "dirichlet_alpha": args.dirichlet_alpha if args.partition == "dirichlet" else None,
        "model": pc.MODEL_DESCRIPTION,
        "device": pc.device_provenance(device),
        "environment": env_info,
        "model_device": {"global_model": model_device, "all_models_verified": True},
        "peak_memory": peak_memory,
        "architecture": {
            "layers": 2,
            "layer_type": "GATv2Conv",
            "lifting": "to_hetero(..., aggr='sum')",
            "hidden": args.hidden,
            "heads": args.heads,
            "dropout": args.dropout,
            "classifier": "Linear(hidden, 2)",
            "flow_features": len(cfg.flow_feature_cols),
            "node_types": ["ip", "flow_session", "service"],
            "edge_types": [list(e) for e in gs.MODEL_EDGE_TYPES]
            + [
                ["ip", "rev_communicates_with", "ip"],
                ["flow_session", "rev_generates", "ip"],
                ["service", "rev_uses", "flow_session"],
            ],
        },
        "parameter_count": param_count,
        "initialization": {
            "scheme": "same seed-specific state dict as the local-only arm",
            "seed": args.seed,
            "state_hash": init_hash,
        },
        "hyperparams": {
            "rounds": args.rounds,
            "local_epochs": args.local_epochs,
            "optimizer": "Adam, freshly constructed per client per round",
            "optimizer_steps_per_org": args.rounds * args.local_epochs,
            "hidden": args.hidden,
            "heads": args.heads,
            "dropout": args.dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "loss": "per-org class-weighted cross-entropy from train labels only",
            "batch": "full-batch",
            "aggregation": "size-weighted by local train rows",
            "early_stopping": False,
            "best_round_selection": False,
            "device": device,
        },
        "fedavg": fed_info,
        "orgs": evaluation["per_org"],
        "organization_mean_f1": evaluation["organization_mean_f1"],
        "pooled": evaluation["pooled"],
        "pooled_f1": evaluation["pooled"]["f1"],
        "class_macro_f1": evaluation["class_macro_f1"],
        "seconds": round(time.time() - t_all, 1),
    }

    pc.write_json(args.out, results)
    print("\n  === summary ===")
    print(
        "  per-org test F1: "
        + ", ".join(f"{o}={evaluation['per_org'][o]['f1']:.4f}" for o in gs.ORG_IDS)
    )
    print(f"  organization_mean_f1: {evaluation['organization_mean_f1']:.4f}")
    print(f"  pooled_f1: {evaluation['pooled']['f1']:.4f}")
    print(f"  class_macro_f1: {evaluation['class_macro_f1']:.4f}")
    print(f"  seconds: {results['seconds']}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
