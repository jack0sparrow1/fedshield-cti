"""
Federated evaluation for FedShield-CTI (M1 Day 6, federated midpoint).

Trains a single *global* model with an in-process **FedAvg simulation** over the
3 org graphs -- round-based weight averaging, **no raw-data pooling, no Flower** --
and measures the **federated uplift** over the local-only baseline
(``baseline_eval.py``).

This is the M1-scoped placeholder for the federated regime: M3 replaces it with
the production Flower + FedProx + SecAgg stack (``federated/server/server.py``).
The model is graph-agnostic (takes ``x_dict``/``edge_index_dict``), so the same
trained model is run on every org graph -- which is how the pooled-global and
cross-org evaluations are computed without merging graphs.

Why three evaluation views: under the ``attack_family`` partition each org is a
*specialist* (Org A only sees scanning/dos, etc.), so the global model on an
org's own narrow test set may show small/mixed uplift. Federation's value shows
up across orgs -- a local specialist collapses on other orgs' attack families,
while the global model handles them all. So we report:
  - per-org test (global model on each org),
  - pooled-global test (union of all 3 test sets),
  - a cross-org matrix (local model i on org j's test set).

Reuses ``baseline_eval.py`` helpers (build_model, load_org_graph,
class_weights_tensor, evaluate) so the GAT, masks, loss, and optimizer match the
baseline exactly.

Examples:
  python eval/m1_cyber/federated_eval.py                       # v3 attack_family
  python eval/m1_cyber/federated_eval.py --dataset NF-ToN-IoT-v2
  python eval/m1_cyber/federated_eval.py --rounds 40 --local-epochs 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(REPO_ROOT / "graph"))

import baseline_eval as base  # noqa: E402  (reuse model + helpers)
import graph_schema as gs  # noqa: E402

METRICS = ("f1", "precision", "recall", "auc_roc", "accuracy")


# Prediction / metric helpers --------------------------------------------------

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
    """Binary detection metrics from raw arrays (works per-org and pooled)."""
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    auc = (
        float(roc_auc_score(y_true, y_prob))
        if len(np.unique(y_true)) > 1
        else None
    )
    return {
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "auc_roc": auc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


# Local-only model (same regime as the baseline, but returns the model) --------

def train_local_model(data, args, device):
    """Mirror baseline.train_one_org's training loop but return the trained model
    (the baseline returns metrics only; we need the model for the cross-org matrix)."""
    torch, _, _ = base._import_torch()
    from torch import nn

    fs = data["flow_session"]
    train_mask = fs.train_mask
    val_mask = fs.val_mask

    model = base.build_model(data.metadata(), args.hidden, args.heads, args.dropout).to(device)
    with torch.no_grad():  # materialize lazy GATv2 params
        model(data.x_dict, data.edge_index_dict)

    weight = base.class_weights_tensor(fs.y, fs.train_mask).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_f1, best_state, best_epoch, patience = -1.0, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x_dict, data.edge_index_dict)
        loss = criterion(logits[train_mask], fs.y[train_mask])
        loss.backward()
        optimizer.step()

        vm = base.evaluate(model, data, val_mask, device)
        if vm["f1"] > best_val_f1:
            best_val_f1 = vm["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience = 0
        else:
            patience += 1
        if patience >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"      local best val_f1 {best_val_f1:.4f} @ epoch {best_epoch}")
    return model


# FedAvg simulation ------------------------------------------------------------

def _local_steps(model, data, weight, lr, weight_decay, epochs) -> float:
    """A client's local update: `epochs` full-batch steps from the current state."""
    torch, _, _ = base._import_torch()
    from torch import nn

    fs = data["flow_session"]
    train_mask = fs.train_mask
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    last = float("nan")
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(data.x_dict, data.edge_index_dict)
        loss = criterion(logits[train_mask], fs.y[train_mask])
        loss.backward()
        optimizer.step()
        last = float(loss.item())
    return last


def federated_train(org_data: Dict, args, device) -> Tuple[object, int, float]:
    """In-process FedAvg: each round, every org trains locally from the broadcast
    global state; client states are size-weighted-averaged into the new global.
    Keeps the global state with the best pooled-validation F1."""
    torch, _, _ = base._import_torch()

    metadata = org_data["A"].metadata()
    model = base.build_model(metadata, args.hidden, args.heads, args.dropout).to(device)
    with torch.no_grad():  # Org A has every node/edge type -> full lazy-param materialize
        model(org_data["A"].x_dict, org_data["A"].edge_index_dict)
    global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_n = {
        org: int(org_data[org]["flow_session"].train_mask.sum()) for org in gs.ORG_IDS
    }
    total = sum(train_n.values())
    weights = {
        org: base.class_weights_tensor(
            org_data[org]["flow_session"].y, org_data[org]["flow_session"].train_mask
        ).to(device)
        for org in gs.ORG_IDS
    }

    best_val_f1, best_state, best_round = -1.0, None, 0
    for rnd in range(1, args.rounds + 1):
        client_states = {}
        last_loss = float("nan")
        for org in gs.ORG_IDS:
            model.load_state_dict(global_state)
            last_loss = _local_steps(
                model, org_data[org], weights[org], args.lr, args.weight_decay, args.local_epochs
            )
            client_states[org] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # size-weighted FedAvg (float params only; pass non-float buffers through)
        new_state = {}
        for k, ref in global_state.items():
            if ref.is_floating_point():
                acc = torch.zeros_like(ref, dtype=torch.float64)
                for org in gs.ORG_IDS:
                    acc += (train_n[org] / total) * client_states[org][k].to(torch.float64)
                new_state[k] = acc.to(ref.dtype)
            else:
                new_state[k] = client_states[gs.ORG_IDS[0]][k].clone()
        global_state = new_state

        model.load_state_dict(global_state)
        yt, yp, _ = _pooled_arrays(model, org_data, "val_mask")
        from sklearn.metrics import f1_score

        val_f1 = float(f1_score(yt, yp, pos_label=1, zero_division=0))
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in global_state.items()}
            best_round = rnd
        if rnd == 1 or rnd % 5 == 0:
            print(f"      round {rnd:3d}  local_loss~{last_loss:.4f}  pooled_val_f1 {val_f1:.4f}")

    model.load_state_dict(best_state if best_state is not None else global_state)
    print(f"      best pooled_val_f1 {best_val_f1:.4f} @ round {best_round}")
    return model, best_round, best_val_f1


# CLI -------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Federated (FedAvg sim) eval + uplift (M1 Day 6)")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition", default="attack_family", choices=("attack_family", "dirichlet"))
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    p.add_argument("--rounds", type=int, default=30, help="FedAvg communication rounds")
    p.add_argument("--local-epochs", type=int, default=3, help="local steps per client per round")
    p.add_argument("--epochs", type=int, default=80, help="epoch budget for the local-only models")
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=gs.RANDOM_SEED)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--baseline-results",
        type=Path,
        default=Path(__file__).with_name("baseline_results.json"),
        help="Local-only baseline to cross-check the diagonal against.",
    )
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("federated_results.json"))
    return p.parse_args()


def _delta(a: Dict, b: Dict) -> Dict:
    return {
        m: (round(a[m] - b[m], 4) if a.get(m) is not None and b.get(m) is not None else None)
        for m in METRICS
    }


def _mean_metric(per_model: Dict[str, Dict], metric: str):
    vals = [per_model[o][metric] for o in gs.ORG_IDS if per_model[o].get(metric) is not None]
    return round(float(np.mean(vals)), 4) if vals else None


def _macro_f1(per_org: Dict[str, Dict]) -> float:
    return round(float(np.mean([per_org[o]["f1"] for o in gs.ORG_IDS])), 4)


def main() -> None:
    torch, _, _ = base._import_torch()
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = gs.get_config(args.dataset)
    suffix = gs.partition_label(args.partition, args.dirichlet_alpha)
    graph_dir = cfg.graph_dir(args.data_dir).parent / f"{cfg.name}{suffix}"
    if not graph_dir.exists():
        raise FileNotFoundError(
            f"Graph dir not found: {graph_dir}. Build graphs with graph/graph_builder.py first."
        )

    device = torch.device(args.device)
    print(f"Federated eval (FedAvg sim) on {cfg.name} [{args.partition}{suffix}]")
    print(f"  graphs: {graph_dir}")
    print(f"  device: {args.device}  rounds {args.rounds}  local_epochs {args.local_epochs}")

    org_data = {org: base.load_org_graph(graph_dir, org).to(device) for org in gs.ORG_IDS}

    # 1. local-only models (trained first so RNG matches the baseline -> clean crosscheck)
    print("\n  --- local-only models ---")
    local_models = {}
    for org in gs.ORG_IDS:
        print(f"    Org {org}:")
        start = time.time()
        local_models[org] = train_local_model(org_data[org], args, device)
        print(f"      ({time.time() - start:.1f}s)")

    # 2. federated global model
    print("\n  --- FedAvg simulation ---")
    start = time.time()
    global_model, best_round, best_val_f1 = federated_train(org_data, args, device)
    fed_seconds = round(time.time() - start, 1)

    # 3. evaluate ----------------------------------------------------------------
    # federated: per-org test + pooled-global test
    fed_per_org = {
        org: metrics_from_arrays(*_org_arrays(global_model, org_data[org], "test_mask"))
        for org in gs.ORG_IDS
    }
    for org in gs.ORG_IDS:
        fed_per_org[org]["test_n"] = int(org_data[org]["flow_session"].test_mask.sum())
    fed_pooled = metrics_from_arrays(*_pooled_arrays(global_model, org_data, "test_mask"))
    fed_pooled["test_n"] = sum(fed_per_org[o]["test_n"] for o in gs.ORG_IDS)

    # cross-org matrix: local model i on org j's test set
    cross = {
        i: {j: metrics_from_arrays(*_org_arrays(local_models[i], org_data[j], "test_mask"))
            for j in gs.ORG_IDS}
        for i in gs.ORG_IDS
    }
    local_per_org = {org: dict(cross[org][org]) for org in gs.ORG_IDS}  # diagonal = self-test
    for org in gs.ORG_IDS:
        local_per_org[org]["test_n"] = fed_per_org[org]["test_n"]

    # each local model on the pooled test set (a specialist faced with all families)
    local_pooled_per_model = {
        org: metrics_from_arrays(*_pooled_arrays(local_models[org], org_data, "test_mask"))
        for org in gs.ORG_IDS
    }
    local_pooled_mean = {m: _mean_metric(local_pooled_per_model, m) for m in METRICS}
    best_local_org = max(gs.ORG_IDS, key=lambda o: local_pooled_per_model[o]["f1"])
    local_pooled_best = dict(local_pooled_per_model[best_local_org])
    local_pooled_best["org"] = best_local_org

    # 4. uplift ------------------------------------------------------------------
    uplift_per_org = {org: _delta(fed_per_org[org], local_per_org[org]) for org in gs.ORG_IDS}
    macro_f1_fed = _macro_f1(fed_per_org)
    macro_f1_local = _macro_f1(local_per_org)
    pooled_f1_fed = fed_pooled["f1"]
    pooled_f1_local_mean = local_pooled_mean["f1"]

    # baseline crosscheck (diagonal should reproduce baseline_results.json)
    crosscheck = None
    if args.baseline_results.exists():
        b = json.loads(args.baseline_results.read_text(encoding="utf-8"))
        if b.get("dataset") == cfg.name and b.get("partition_mode") == args.partition:
            crosscheck = {
                org: {
                    "local_diag_f1": round(local_per_org[org]["f1"], 4),
                    "baseline_f1": b["orgs"][org]["f1"],
                    "abs_diff": round(abs(local_per_org[org]["f1"] - b["orgs"][org]["f1"]), 4),
                }
                for org in gs.ORG_IDS
                if org in b.get("orgs", {})
            }
        else:
            print(
                f"  [warn] {args.baseline_results} is dataset={b.get('dataset')} "
                f"partition={b.get('partition_mode')}, not {cfg.name}/{args.partition} -- skip crosscheck"
            )

    results = {
        "experiment": "fedavg_simulation",
        "role": "federated_midpoint",
        "note": (
            "In-process FedAvg (size-weighted weight averaging) over 3 org graphs; "
            "no raw-data pooling, no Flower. M1-scoped placeholder -- M3 replaces with "
            "Flower + FedProx + SecAgg (federated/server/server.py). Local-only numbers "
            "are the lower bound; uplift = federated - local-only."
        ),
        "dataset": cfg.name,
        "partition_mode": args.partition,
        "dirichlet_alpha": args.dirichlet_alpha if args.partition == "dirichlet" else None,
        "model": "HeteroGATv2 (to_hetero, 2 layers), FedAvg over 3 orgs",
        "hyperparams": {
            "rounds": args.rounds,
            "local_epochs": args.local_epochs,
            "local_model_epochs": args.epochs,
            "patience": args.patience,
            "hidden": args.hidden,
            "heads": args.heads,
            "dropout": args.dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "loss": "per-org class-weighted cross-entropy",
            "fedavg_weighting": "by local train_n",
            "global_selection": "best pooled-val F1",
            "seed": args.seed,
            "device": args.device,
        },
        "federated": {
            "per_org_test": fed_per_org,
            "pooled_test": fed_pooled,
            "best_round": best_round,
            "best_pooled_val_f1": round(best_val_f1, 4),
            "seconds": fed_seconds,
        },
        "local_only": {
            "per_org_test": local_per_org,
            "pooled_test_per_model": local_pooled_per_model,
            "pooled_test_mean": local_pooled_mean,
            "pooled_test_best": local_pooled_best,
        },
        "cross_org_matrix": {
            "note": "matrix[i][j] = local model i evaluated on org j's test set; diagonal = self-test",
            "matrix": cross,
        },
        "uplift": {
            "note": "uplift = federated - local-only (positive => federation helps)",
            "per_org": uplift_per_org,
            "macro_f1_fed": macro_f1_fed,
            "macro_f1_local": macro_f1_local,
            "macro_f1_uplift": round(macro_f1_fed - macro_f1_local, 4),
            "pooled_f1_fed": round(pooled_f1_fed, 4),
            "pooled_f1_local_mean": pooled_f1_local_mean,
            "pooled_f1_uplift": (
                round(pooled_f1_fed - pooled_f1_local_mean, 4)
                if pooled_f1_local_mean is not None
                else None
            ),
        },
        "baseline_crosscheck": crosscheck,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n  === summary ===")
    print(f"  federated  per-org test F1: " + ", ".join(f"{o}={fed_per_org[o]['f1']:.4f}" for o in gs.ORG_IDS))
    print(f"  federated  pooled test:  F1={fed_pooled['f1']:.4f} AUC={fed_pooled['auc_roc']}")
    print(f"  local-only pooled (mean): F1={pooled_f1_local_mean}")
    print(f"  macro-F1 uplift (per-org): {results['uplift']['macro_f1_uplift']}")
    print(f"  pooled-F1 uplift (headline): {results['uplift']['pooled_f1_uplift']}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
