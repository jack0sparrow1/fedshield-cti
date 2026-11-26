"""
Minimal FedAvg + MLP baseline for FedShield-CTI.

This is a new, isolated experiment. It does not modify the frozen paper
implementation. It loads the frozen split-isolated NF-ToN-IoT-v3 graphs,
trains a pre-specified MLP under the frozen FedAvg protocol, and writes
only under ``results/competitive/``.

Protocol match with ``paper/PROTOCOL.md`` / ``paper_common.py``:

  * full-batch training;
  * per-organization class-weighted cross-entropy from local train labels;
  * Adam, lr=0.005, weight_decay=5e-4;
  * no LR schedule, no gradient clipping, no early stopping;
  * 30 communication rounds x 3 local epochs = 90 local updates per org;
  * fresh Adam per client per round;
  * size-weighted FedAvg aggregation;
  * final global state evaluated; validation diagnostic only.

The model is an MLP, so no graph structure or edge tensors are used.

Usage:
  python eval/competitive/fedavg_mlp.py --mode preflight --device cuda
  python eval/competitive/fedavg_mlp.py --mode full --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT / "eval" / "m1_cyber", REPO_ROOT / "graph"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import torch
import torch.nn.functional as F
from torch import nn

import graph_schema as gs
import paper_common as pc

# Frozen experiment constants. Do not add seeds or tune these values.
SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
ROUNDS = 30
LOCAL_EPOCHS = 3
LR = 0.005
WEIGHT_DECAY = 5e-4
DROPOUT = 0.5
HIDDEN = 64
BOTTLENECK = 32
IN_DIM = 46
EXPECTED_PARAMS = 15_522

OUT_DIR = REPO_ROOT / "results" / "competitive"
OUT_JSON = OUT_DIR / "fedavg_mlp_5seed.json"
PREFLIGHT_JSON = OUT_DIR / "preflight.json"
LOG_PATH = OUT_DIR / "fedavg_mlp_5seed.log"
PROVENANCE_JSON = REPO_ROOT / "results" / "paper" / "graph_provenance.json"

EXPECTED_SPLIT_COUNTS = {
    "A": {"train": 192_804, "val": 27_542, "test": 55_091},
    "B": {"train": 192_803, "val": 27_542, "test": 55_091},
    "C": {"train": 192_804, "val": 27_542, "test": 55_090},
}

MODEL_DESCRIPTION = "MLP (46-64-64-32-2, residual, dropout 0.5)"


class MLPBaseline(nn.Module):
    """Pre-specified feed-forward baseline: no graph message passing.

    The skeleton follows the prior controlled MLP arm (input projection,
    two 64-wide blocks, 32-wide bottleneck, residual from the projection,
    linear classifier). Dropout, learning rate, and weight decay are taken
    from the frozen paper protocol. This is not a tuned architecture.
    """

    def __init__(
        self,
        in_dim: int = IN_DIM,
        hidden: int = HIDDEN,
        bottleneck: int = BOTTLENECK,
        dropout: float = DROPOUT,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.proj = nn.Linear(self.in_dim, hidden)
        self.body = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ELU(),
            nn.Dropout(dropout),
        )
        self.down = nn.Linear(hidden, bottleneck)
        self.residual = nn.Linear(hidden, bottleneck, bias=False)
        self.classifier = nn.Linear(bottleneck, num_classes)

    def forward(self, x_dict: Dict[str, torch.Tensor], edge_index_dict=None) -> torch.Tensor:
        # ``edge_index_dict`` is accepted only so the frozen metric/training
        # helpers can call this model with the same signature as the GNN.
        del edge_index_dict
        x = x_dict["flow_session"]
        if x.size(1) != self.in_dim:
            raise ValueError(
                f"Expected {self.in_dim} flow features, got {x.size(1)}"
            )
        h = F.elu(self.proj(x))
        z = self.body(h)
        out = F.elu(self.down(z) + self.residual(h))
        return self.classifier(out)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clone_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def make_model(device: str) -> MLPBaseline:
    model = MLPBaseline().to(device)
    count = pc.parameter_count(model)
    if count != EXPECTED_PARAMS:
        raise RuntimeError(
            f"MLP parameter count is {count}, expected {EXPECTED_PARAMS}"
        )
    return model


def assert_graph_contract(
    graphs: Dict[str, Dict[str, object]],
    device: str,
) -> Dict:
    checks: Dict = {
        "feature_dim_46": True,
        "model_node_types": None,
        "model_edge_types": None,
        "split_counts": {},
        "total_rows": 0,
        "binary_coverage": {},
        "graph_devices": {},
    }
    total_rows = 0
    for org in gs.ORG_IDS:
        for split in pc.SPLIT_NAMES:
            data = graphs[org][split]
            fs = data["flow_session"]
            n = int(fs.num_nodes)
            total_rows += n
            expected = EXPECTED_SPLIT_COUNTS[org][split]
            if n != expected:
                raise RuntimeError(
                    f"{org}/{split}: {n} flow_session nodes, expected {expected}"
                )
            checks["split_counts"][f"{org}_{split}"] = n
            if fs.x.size(1) != IN_DIM:
                checks["feature_dim_46"] = False
                raise RuntimeError(
                    f"{org}/{split}: {fs.x.size(1)} features, expected {IN_DIM}"
                )
            labels = torch.unique(fs.y).detach().cpu().tolist()
            if labels != [0, 1]:
                raise RuntimeError(
                    f"{org}/{split}: labels {labels}, expected both 0 and 1"
                )
            checks["binary_coverage"][f"{org}_{split}"] = labels
            checks["graph_devices"][f"{org}_{split}"] = pc.verify_graph_device(
                data, device
            )
        metadata = pc.model_metadata(data)
        checks["model_node_types"] = list(metadata[0])
        checks["model_edge_types"] = [list(et) for et in metadata[1]]
        if sorted(metadata[0]) != ["flow_session", "ip", "service"]:
            raise RuntimeError(f"{org}: unexpected model node types {metadata[0]}")
        if len(metadata[1]) != 6:
            raise RuntimeError(f"{org}: expected 6 model edge types, got {len(metadata[1])}")
    checks["total_rows"] = total_rows
    if total_rows != 826_309:
        raise RuntimeError(f"Total rows {total_rows}, expected 826,309")
    return checks


def verify_provenance(
    graph_dir: Path,
) -> Dict:
    if not PROVENANCE_JSON.exists():
        raise FileNotFoundError(f"Missing frozen graph provenance: {PROVENANCE_JSON}")
    provenance = pc.read_json(PROVENANCE_JSON)
    frozen = provenance.get("graphs", {})
    checks = {}
    all_match = True
    for org in gs.ORG_IDS:
        for split in pc.SPLIT_NAMES:
            key = f"{org}_{split}"
            record = frozen.get(key)
            if record is None:
                raise RuntimeError(f"Provenance missing graph entry {key}")
            path = graph_dir / f"org_{org.lower()}_{split}.pt"
            actual = sha256_file(path)
            expected = record.get("file_sha256")
            match = actual == expected
            all_match = all_match and match
            checks[key] = {
                "path": str(path),
                "file_sha256": actual,
                "expected_file_sha256": expected,
                "match": bool(match),
            }
    if not all_match:
        raise RuntimeError("One or more graph files do not match frozen provenance")
    return checks


def run_preflight(args: argparse.Namespace) -> Dict:
    device = pc.require_device(args.device)
    env = pc.environment_info(device)
    cfg = gs.get_config(args.dataset)
    graph_dir = gs.graph_dir(Path(args.data_dir), cfg)
    if not graph_dir.exists():
        raise FileNotFoundError(f"Graph directory not found: {graph_dir}")

    t0 = time.perf_counter()
    graphs = pc.load_all_split_graphs(graph_dir, device)
    data_load_seconds = time.perf_counter() - t0

    checks = assert_graph_contract(graphs, device)
    provenance_checks = verify_provenance(graph_dir)

    pc.set_seed(SEEDS[0])
    model = make_model(device)
    pc.verify_model_device(model, device)
    init_state = clone_state(model)
    init_hash = pc.state_dict_hash(init_state)

    # Wiring check: one forward/backward per organization. This is not an
    # evidence run; the model is discarded and its weights are not reported.
    wiring = {}
    for org in gs.ORG_IDS:
        model.load_state_dict(init_state)
        model.train()
        criterion = nn.CrossEntropyLoss(
            weight=pc.class_weights_tensor_from_train(graphs[org]["train"], device)
        )
        optimizer = torch.optim.Adam(
            model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
        )
        optimizer.zero_grad()
        train_graph = graphs[org]["train"]
        fs = train_graph["flow_session"]
        logits = model(train_graph.x_dict, train_graph.edge_index_dict)
        loss = criterion(logits[fs.train_mask], fs.y[fs.train_mask])
        loss.backward()
        finite_grads = all(
            bool(torch.isfinite(p.grad).all())
            for p in model.parameters()
            if p.grad is not None
        )
        wiring[org] = {
            "loss": float(loss.item()),
            "loss_finite": bool(torch.isfinite(loss).item()),
            "grads_finite": bool(finite_grads),
        }
        optimizer.zero_grad()
        if not (torch.isfinite(loss).item() and finite_grads):
            raise RuntimeError(f"Non-finite preflight loss/gradient on org {org}")

    check_names = [
        "feature_dim_46",
        "total_rows",
        "model_node_types",
        "model_edge_types",
        "binary_coverage",
        "split_counts",
        "graph_devices",
    ]
    status = "pass"
    if not checks["feature_dim_46"] or checks["total_rows"] != 826_309:
        status = "fail"
    if not all(v["match"] for v in provenance_checks.values()):
        status = "fail"
    if not all(v["loss_finite"] and v["grads_finite"] for v in wiring.values()):
        status = "fail"

    payload = {
        "status": status,
        "generated_at_utc": utc_now(),
        "git_commit": git_commit(),
        "dataset": cfg.name,
        "graph_dir": str(graph_dir),
        "device": pc.device_provenance(device),
        "environment": env,
        "model": MODEL_DESCRIPTION,
        "parameter_count": pc.parameter_count(model),
        "initialization_hash": init_hash,
        "seeds": list(SEEDS),
        "data_load_seconds": round(data_load_seconds, 3),
        "checks": checks,
        "provenance": provenance_checks,
        "wiring": wiring,
        "notes": [
            "Preflight only; no evidence run was performed.",
            "Graph files are read-only and must match the frozen provenance.",
            "One forward/backward per organization checks shapes and finiteness only.",
        ],
    }
    pc.write_json(PREFLIGHT_JSON, payload)
    print(json.dumps(payload, indent=2))
    if status != "pass":
        raise SystemExit("Preflight failed; refusing to run the full campaign.")
    return payload


def _aggregate(values: List[float]) -> Dict:
    return {
        "mean": float(statistics.mean(values)),
        "sample_sd": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "population_sd": float(statistics.pstdev(values)),
        "n": len(values),
        "values": [float(v) for v in values],
        "ddof": 1,
    }


def build_payload(
    per_seed: Dict[str, Dict],
    env: Dict,
    device: str,
    cfg,
    data_load_seconds: float,
    wall_clock_seconds: float,
) -> Dict:
    completed = sorted(int(seed) for seed in per_seed)
    org_mean = [per_seed[str(s)]["organization_mean_f1"] for s in completed]
    pooled = [per_seed[str(s)]["pooled_f1"] for s in completed]
    macro = [per_seed[str(s)]["class_macro_f1"] for s in completed]
    per_org = {
        org: [
            per_seed[str(s)]["orgs"][org]["f1"] for s in completed
        ]
        for org in gs.ORG_IDS
    }
    aggregate = {
        "organization_mean_f1": _aggregate(org_mean),
        "pooled_f1": _aggregate(pooled),
        "class_macro_f1": _aggregate(macro),
        "per_org_f1": {org: _aggregate(values) for org, values in per_org.items()},
    }
    total_seconds = float(sum(per_seed[str(s)]["seconds"] for s in completed))
    return {
        "experiment": "fedavg_mlp_5seed",
        "protocol_version": pc.PROTOCOL_VERSION,
        "model": MODEL_DESCRIPTION,
        "parameter_count": EXPECTED_PARAMS,
        "seeds": list(SEEDS),
        "seeds_completed": completed,
        "dataset": cfg.name,
        "partition_mode": "attack_family",
        "device": pc.device_provenance(device),
        "environment": env,
        "protocol": {
            "protocol_version": pc.PROTOCOL_VERSION,
            "model": MODEL_DESCRIPTION,
            "seed_list": list(SEEDS),
            "fedavg_rounds": ROUNDS,
            "fedavg_local_epochs": LOCAL_EPOCHS,
            "total_local_updates_per_org": ROUNDS * LOCAL_EPOCHS,
            "optimizer_state_lifecycle": {
                "fedavg": "fresh Adam per client per round (30 rounds x 3 epochs)"
            },
            "hyperparams": {
                "hidden": HIDDEN,
                "bottleneck": BOTTLENECK,
                "dropout": DROPOUT,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "loss": "per-organization class-weighted cross-entropy from train labels only",
                "batch": "full-batch",
                "gradient_clipping": False,
                "lr_schedule": False,
            },
            "selection": "none; final round state evaluated; validation diagnostic only",
            "primary_metric": (
                "organization_mean_f1 (unweighted mean of per-org attack-positive F1)"
            ),
            "secondary_metrics": ["pooled_f1", "class_macro_f1", "per-org metrics"],
            "split": {
                "unit": "organization x Attack category (including Benign)",
                "protocol": "class-conditional sequential temporal",
                "ratios": {"train": 0.7, "val": 0.1, "test": 0.2},
                "ordering": "timestamp ascending, stable source row index tie-breaker",
                "global_chronology_claimed": False,
            },
            "excluded": [
                "local-only MLP arm",
                "FedGATSage implementation",
                "E-GraphSAGE implementation",
                "extra seeds",
                "hyperparameter search",
                "new datasets",
            ],
        },
        "per_seed": per_seed,
        "aggregate": aggregate,
        "data_load_seconds": round(float(data_load_seconds), 3),
        "total_seconds": round(total_seconds, 3),
        "wall_clock_seconds": round(float(wall_clock_seconds), 3),
        "notes": [
            "Five new independent FedAvg+MLP runs; no prior FedAvg-MLP results reused.",
            "The MLP has 15,522 parameters; hetero-GATv2 has 256,130. They are not parameter-matched.",
            "No hyperparameter tuning, no extra seeds, no additional architectures.",
            "Validation metrics are diagnostic only and are never used for selection.",
            "Test-test edges are irrelevant to this model; no graph structure is used.",
        ],
    }


def run_full(args: argparse.Namespace) -> None:
    if not PREFLIGHT_JSON.exists():
        raise SystemExit(
            f"Preflight file missing: {PREFLIGHT_JSON}. Run --mode preflight first."
        )
    preflight = pc.read_json(PREFLIGHT_JSON)
    if preflight.get("status") != "pass":
        raise SystemExit("Preflight status is not 'pass'; refusing to run.")
    if preflight.get("git_commit") != git_commit():
        raise SystemExit(
            "Preflight git commit does not match current HEAD; rerun preflight."
        )

    if OUT_JSON.exists() and not args.overwrite:
        raise SystemExit(
            f"Refusing to overwrite existing results: {OUT_JSON}. "
            "Use a new output path or explicitly --overwrite."
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = pc.require_device(args.device)
    env = pc.environment_info(device)
    cfg = gs.get_config(args.dataset)
    graph_dir = gs.graph_dir(Path(args.data_dir), cfg)

    log_handle = LOG_PATH.open("w", encoding="utf-8")

    def log(message: str) -> None:
        print(message, flush=True)
        log_handle.write(message + "\n")
        log_handle.flush()

    log(f"FedAvg+MLP five-seed campaign on {cfg.name} [attack_family]")
    log(f"  device: {device}  torch: {torch.__version__}")
    log(f"  seeds: {list(SEEDS)}  rounds: {ROUNDS} x local_epochs: {LOCAL_EPOCHS}")
    log(f"  model: {MODEL_DESCRIPTION}  parameters: {EXPECTED_PARAMS:,}")

    t_load = time.perf_counter()
    graphs = pc.load_all_split_graphs(graph_dir, device)
    data_load_seconds = time.perf_counter() - t_load
    assert_graph_contract(graphs, device)

    train_graphs = {org: graphs[org]["train"] for org in gs.ORG_IDS}
    val_graphs = {org: graphs[org]["val"] for org in gs.ORG_IDS}
    nested_val = {org: {"val": graphs[org]["val"]} for org in gs.ORG_IDS}

    per_seed: Dict[str, Dict] = {}
    t_all = time.perf_counter()
    for seed in SEEDS:
        log(f"\n=== seed {seed} ===")
        pc.set_seed(seed)
        model = make_model(device)
        init_state = clone_state(model)
        init_hash = pc.state_dict_hash(init_state)
        global_state = init_state

        train_n = {
            org: int(train_graphs[org]["flow_session"].train_mask.sum())
            for org in gs.ORG_IDS
        }
        total_n = float(sum(train_n.values()))
        weights = {org: train_n[org] / total_n for org in gs.ORG_IDS}
        criteria = {
            org: nn.CrossEntropyLoss(
                weight=pc.class_weights_tensor_from_train(train_graphs[org], device)
            )
            for org in gs.ORG_IDS
        }

        pc.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        round_info: List[Dict] = []
        for rnd in range(1, ROUNDS + 1):
            client_states: Dict[str, Dict[str, torch.Tensor]] = {}
            client_losses: Dict[str, float] = {}
            for org in gs.ORG_IDS:
                model.load_state_dict(global_state)
                optimizer = torch.optim.Adam(
                    model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
                )
                losses = pc.train_epochs(
                    model,
                    train_graphs[org],
                    optimizer,
                    criteria[org],
                    LOCAL_EPOCHS,
                )
                client_losses[org] = float(losses[-1])
                client_states[org] = clone_state(model)

            global_state = pc._average_states(
                client_states, weights, global_state
            )
            model.load_state_dict(global_state)

            info: Dict = {
                "round": rnd,
                "client_final_loss": client_losses,
            }
            if rnd in (1, 5, 10, 15, 20, 25, 30):
                info["val"] = pc.evaluate_models(
                    {org: model for org in gs.ORG_IDS},
                    nested_val,
                    "val",
                )
            round_info.append(info)

        pc.verify_model_device(model, device)
        evaluation = pc.evaluate_models(
            {org: model for org in gs.ORG_IDS}, graphs, "test"
        )
        peak_memory = pc.device_memory_stats(device)
        final_val = round_info[-1].get("val", {}) if round_info else {}
        for org in gs.ORG_IDS:
            evaluation["per_org"][org]["val"] = final_val.get("per_org", {}).get(org)

        seconds = round(time.perf_counter() - t0, 3)
        per_seed[str(seed)] = {
            "complete": True,
            "seed": seed,
            "device": device,
            "device_type": env["device_type"],
            "initialization": {
                "scheme": "seed-specific MLP initialization, broadcast to all clients",
                "state_hash": init_hash,
            },
            "parameter_count": pc.parameter_count(model),
            "orgs": evaluation["per_org"],
            "organization_mean_f1": evaluation["organization_mean_f1"],
            "pooled": evaluation["pooled"],
            "pooled_f1": evaluation["pooled"]["f1"],
            "class_macro_f1": evaluation["class_macro_f1"],
            "training": {
                "rounds": ROUNDS,
                "local_epochs": LOCAL_EPOCHS,
                "optimizer": "fresh Adam per client per round",
                "optimizer_steps_per_org": ROUNDS * LOCAL_EPOCHS,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "dropout": DROPOUT,
                "loss": "per-organization class-weighted cross-entropy",
                "batch": "full-batch",
                "gradient_clipping": False,
                "lr_schedule": False,
                "early_stopping": False,
                "selection": "none; final round evaluated",
                "train_n": train_n,
                "aggregation_weights": {
                    org: round(weights[org], 8) for org in gs.ORG_IDS
                },
                "round_info": round_info,
            },
            "peak_memory": peak_memory,
            "seconds": seconds,
        }

        payload = build_payload(
            per_seed, env, device, cfg, data_load_seconds,
            time.perf_counter() - t_all,
        )
        pc.write_json(OUT_JSON, payload)
        log(
            f"  organization_mean_f1={evaluation['organization_mean_f1']:.6f}  "
            f"pooled_f1={evaluation['pooled']['f1']:.6f}  "
            f"class_macro_f1={evaluation['class_macro_f1']:.6f}  "
            f"({seconds:.3f}s) [checkpointed]"
        )

    payload = build_payload(
        per_seed, env, device, cfg, data_load_seconds,
        time.perf_counter() - t_all,
    )
    pc.write_json(OUT_JSON, payload)
    log("\n=== five-seed aggregate ===")
    for metric in ("organization_mean_f1", "pooled_f1", "class_macro_f1"):
        agg = payload["aggregate"][metric]
        log(
            f"  {metric}: {agg['mean']:.9f} +/- {agg['sample_sd']:.9f} "
            f"(sample SD, n={agg['n']})"
        )
    for org in gs.ORG_IDS:
        agg = payload["aggregate"]["per_org_f1"][org]
        log(
            f"  org {org} F1: {agg['mean']:.9f} +/- {agg['sample_sd']:.9f}"
        )
    log(
        f"  data load: {payload['data_load_seconds']:.3f}s  "
        f"training+eval: {payload['total_seconds']:.3f}s  "
        f"wall clock: {payload['wall_clock_seconds']:.3f}s"
    )
    log(f"\nWrote {OUT_JSON}")
    log_handle.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FedAvg+MLP five-seed baseline")
    parser.add_argument("--mode", choices=("preflight", "full"), required=True)
    parser.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    parser.add_argument("--partition", default="attack_family", choices=("attack_family",))
    parser.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Only use if intentionally replacing this experiment's outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "preflight":
        run_preflight(args)
    else:
        run_full(args)


if __name__ == "__main__":
    main()
