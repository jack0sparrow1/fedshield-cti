"""
Attack-category breakdown for FedShield-CTI (M1 Day 7).

The D5/D6 models are *binary* detectors (benign vs attack), so every attack type
collapses to ``attack=1`` -- you cannot read off F1 per attack type and focal loss
cannot target rare *types*. D7 therefore trains a **multi-class attack-type typing
model** (10 classes) on the auxiliary target ``flow_session.attack_type`` and
answers three questions:

  1. Per-attack-category F1 (true per-class F1, on the pooled test set).
  2. Which attack types benefit most from federation vs. local training
     (federated per-class F1 minus the best local typer's per-class F1).
  3. Does class-balanced focal loss (gamma=2) help the rare types? -- the
     federated typer is trained twice (class-weighted CE vs focal) and compared,
     focused on the genuinely rare classes here: **mitm** and **ransomware**
     (both floored to ~500 rows, ~100 test). NOTE: the task template's
     "scanning / infiltration" does not apply -- scanning is large in v3 (1.36M)
     and infiltration is not a NF-ToN-IoT class.

This parallels ``federated_eval.py`` (same GAT, FedAvg simulation, masks, optimizer)
but swaps in a multi-class head, the ``attack_type`` label, and two losses. It
reuses ``baseline_eval.py``'s graph loader and lazy-import helpers and leaves all
D5/D6 files and their JSONs untouched.

Under the ``attack_family`` partition each org is a specialist (Org A={dos,
scanning}, B={ddos,backdoor,mitm}, C={xss,injection,password,ransomware}; benign
in all), so a *local* typer can only label its own org's classes -- no single org
can build a full 10-way typer. Federation reconstructs it.

Examples:
  python eval/m1_cyber/attack_breakdown_eval.py                       # v3 attack_family
  python eval/m1_cyber/attack_breakdown_eval.py --dataset NF-ToN-IoT-v2
  python eval/m1_cyber/attack_breakdown_eval.py --gamma 2.0 --rounds 30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(REPO_ROOT / "graph"))

import baseline_eval as base  # noqa: E402  (reuse graph loader + lazy torch import)
import graph_schema as gs  # noqa: E402


# Model -----------------------------------------------------------------------

def build_model_mc(metadata, hidden: int, heads: int, dropout: float, num_classes: int):
    """The baseline 2-layer GATv2 (to_hetero) with a multi-class typing head.

    Identical message-passing body to ``baseline_eval.build_model`` -- only the
    head width changes (2 -> num_classes). Kept here so baseline_eval stays
    binary/untouched.
    """
    torch, GATv2Conv, to_hetero = base._import_torch()
    import torch.nn.functional as F
    from torch import nn

    class GAT(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = GATv2Conv(
                (-1, -1), hidden, heads=heads, dropout=dropout, add_self_loops=False
            )
            self.conv2 = GATv2Conv(
                (-1, -1), hidden, heads=1, concat=False, dropout=dropout, add_self_loops=False
            )

        def forward(self, x, edge_index):
            x = F.elu(self.conv1(x, edge_index))
            x = self.conv2(x, edge_index)
            return x

    gnn = to_hetero(GAT(), metadata, aggr="sum")

    class HeteroTyper(nn.Module):
        def __init__(self):
            super().__init__()
            self.gnn = gnn
            self.head = nn.Linear(hidden, num_classes)

        def forward(self, x_dict, edge_index_dict):
            h = self.gnn(x_dict, edge_index_dict)
            return self.head(h["flow_session"])

    return HeteroTyper()


# Labels, weights, losses ------------------------------------------------------

def class_weights_vec(attack_type, train_mask, num_classes, device, dampen=None):
    """Length-``num_classes`` inverse-frequency weight vector for one client.

    ``gs.class_weights`` only returns weights for classes present in the client's
    train split; classes absent from this org get weight 0.0 (the client has no
    examples of them, so they contribute nothing -- correct for FedAvg).
    """
    torch, _, _ = base._import_torch()
    y = attack_type[train_mask].tolist()
    weights = gs.class_weights(y, dampen=dampen)
    vec = torch.zeros(num_classes, dtype=torch.float32)
    for cls, w in weights.items():
        vec[int(cls)] = float(w)
    return vec.to(device)


def make_loss(loss_kind: str, weight, gamma: float):
    """Return loss_fn(logits, target). ``ce`` = class-weighted CE; ``focal`` =
    class-balanced focal: FL = -w_c * (1 - p_t)^gamma * log p_t."""
    torch, _, _ = base._import_torch()
    import torch.nn.functional as F
    from torch import nn

    if loss_kind == "ce":
        ce = nn.CrossEntropyLoss(weight=weight)
        return lambda logits, target: ce(logits, target)

    if loss_kind == "focal":
        def focal(logits, target):
            log_probs = F.log_softmax(logits, dim=1)
            logpt = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
            pt = logpt.exp()
            w = weight.gather(0, target)  # per-sample class weight
            return (-w * (1.0 - pt) ** gamma * logpt).mean()

        return focal

    raise ValueError(f"unknown loss_kind {loss_kind!r}")


# Prediction / metric helpers --------------------------------------------------

def _predict_mc(model, data):
    torch, _, _ = base._import_torch()
    model.eval()
    with torch.no_grad():
        logits = model(data.x_dict, data.edge_index_dict)
        preds = logits.argmax(dim=1)
    return preds


def _org_arrays_mc(model, data, mask_name: str):
    """(y_true, y_pred) of attack-type codes for one org under the given mask."""
    fs = data["flow_session"]
    mask = getattr(fs, mask_name)
    preds = _predict_mc(model, data)
    return fs.attack_type[mask].cpu().numpy(), preds[mask].cpu().numpy()


def _pooled_arrays_mc(model, org_data: Dict, mask_name: str):
    yt, yp = [], []
    for org in gs.ORG_IDS:
        a, b = _org_arrays_mc(model, org_data[org], mask_name)
        yt.append(a)
        yp.append(b)
    return np.concatenate(yt), np.concatenate(yp)


def _macro_f1(y_true, y_pred, labels) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def macro_f1_present(y_true, y_pred) -> float:
    """Macro-F1 over classes actually present in y_true (local-typer val signal)."""
    present = sorted(set(int(c) for c in np.unique(y_true)))
    return _macro_f1(y_true, y_pred, present) if present else 0.0


def _binary_vs_benign(y_true, y_pred, class_names: List[str]) -> Dict:
    """Collapse the multi-class prediction to benign(negative) vs any-attack(positive)
    and report the IDS-style confusion matrix + false-alarm/false-negative rates.

    This mirrors the FP/FN/FPR/FNR definitions in ``baseline_eval.evaluate()`` so the
    two evaluators stay consistent. It is the metric FedGATSage reports as its overall
    "FPR/FNR" (Table 1) -- a benign-vs-attack view of a multi-class detector.
    """
    benign = class_names.index("benign")
    yt_atk = (y_true != benign).astype(int)  # 1 = attack (positive)
    yp_atk = (y_pred != benign).astype(int)
    tp = int(((yp_atk == 1) & (yt_atk == 1)).sum())
    tn = int(((yp_atk == 0) & (yt_atk == 0)).sum())
    fp = int(((yp_atk == 1) & (yt_atk == 0)).sum())
    fn = int(((yp_atk == 0) & (yt_atk == 1)).sum())
    fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0  # benign flagged as attack
    fnr = float(fn / (fn + tp)) if (fn + tp) else 0.0  # attack missed (labelled benign)
    return {
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
    }


def per_class_metrics(y_true, y_pred, class_names: List[str]) -> Dict:
    """Per-class F1/precision/recall/support + macro-F1 + accuracy + balanced accuracy
    + benign-vs-attack FPR/FNR on the full label space."""
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
        precision_score,
        recall_score,
    )

    labels = list(range(len(class_names)))
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    prec = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class = {
        class_names[c]: {
            "code": c,
            "f1": round(float(f1[c]), 4),
            "precision": round(float(prec[c]), 4),
            "recall": round(float(rec[c]), 4),
            "support": int((y_true == c).sum()),
        }
        for c in labels
    }
    return {
        "per_class": per_class,
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        # balanced accuracy = mean per-class recall (over classes present in y_true);
        # this is FedGATSage's headline "balanced accuracy" metric.
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "binary_vs_benign": _binary_vs_benign(y_true, y_pred, class_names),
    }


# Training ---------------------------------------------------------------------

def _local_steps_mc(model, data, loss_fn, lr, weight_decay, epochs) -> float:
    torch, _, _ = base._import_torch()

    fs = data["flow_session"]
    train_mask = fs.train_mask
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    last = float("nan")
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(data.x_dict, data.edge_index_dict)
        loss = loss_fn(logits[train_mask], fs.attack_type[train_mask])
        loss.backward()
        optimizer.step()
        last = float(loss.item())
    return last


def train_local_typer(data, args, device, num_classes: int):
    """Local-only multi-class typer for one org (class-weighted CE, val-macro-F1
    early stopping over the org's *present* classes)."""
    torch, _, _ = base._import_torch()

    fs = data["flow_session"]
    train_mask = fs.train_mask

    model = build_model_mc(data.metadata(), args.hidden, args.heads, args.dropout, num_classes).to(device)
    with torch.no_grad():  # materialize lazy GATv2 params
        model(data.x_dict, data.edge_index_dict)

    weight = class_weights_vec(fs.attack_type, fs.train_mask, num_classes, device, dampen=args.weight_dampen)
    loss_fn = make_loss("ce", weight, args.gamma)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val, best_state, best_epoch, patience = -1.0, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x_dict, data.edge_index_dict)
        loss = loss_fn(logits[train_mask], fs.attack_type[train_mask])
        loss.backward()
        optimizer.step()

        yt, yp = _org_arrays_mc(model, data, "val_mask")
        vmf1 = macro_f1_present(yt, yp)
        if vmf1 > best_val:
            best_val = vmf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience = 0
        else:
            patience += 1
        if patience >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"      local best val_macroF1 {best_val:.4f} @ epoch {best_epoch}")
    return model


def federated_train_mc(org_data: Dict, args, device, num_classes: int, loss_kind: str):
    """In-process FedAvg over the 3 orgs for the multi-class typer; global state
    selected by best pooled-val macro-F1 (over all classes)."""
    torch, _, _ = base._import_torch()

    metadata = org_data["A"].metadata()
    model = build_model_mc(metadata, args.hidden, args.heads, args.dropout, num_classes).to(device)
    with torch.no_grad():  # Org A has every node/edge type -> full lazy-param materialize
        model(org_data["A"].x_dict, org_data["A"].edge_index_dict)
    global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_n = {org: int(org_data[org]["flow_session"].train_mask.sum()) for org in gs.ORG_IDS}
    total = sum(train_n.values())
    weights = {
        org: class_weights_vec(
            org_data[org]["flow_session"].attack_type,
            org_data[org]["flow_session"].train_mask,
            num_classes,
            device,
            dampen=args.weight_dampen,
        )
        for org in gs.ORG_IDS
    }
    loss_fns = {org: make_loss(loss_kind, weights[org], args.gamma) for org in gs.ORG_IDS}
    labels = list(range(num_classes))

    best_val, best_state, best_round = -1.0, None, 0
    for rnd in range(1, args.rounds + 1):
        client_states = {}
        last_loss = float("nan")
        for org in gs.ORG_IDS:
            model.load_state_dict(global_state)
            last_loss = _local_steps_mc(
                model, org_data[org], loss_fns[org], args.lr, args.weight_decay, args.local_epochs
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
        yt, yp = _pooled_arrays_mc(model, org_data, "val_mask")
        val_mf1 = _macro_f1(yt, yp, labels)
        if val_mf1 > best_val:
            best_val = val_mf1
            best_state = {k: v.clone() for k, v in global_state.items()}
            best_round = rnd
        if rnd == 1 or rnd % 5 == 0:
            print(f"      [{loss_kind}] round {rnd:3d}  local_loss~{last_loss:.4f}  pooled_val_macroF1 {val_mf1:.4f}")

    model.load_state_dict(best_state if best_state is not None else global_state)
    print(f"      [{loss_kind}] best pooled_val_macroF1 {best_val:.4f} @ round {best_round}")
    return model, best_round, round(best_val, 4)


# Markdown table ---------------------------------------------------------------

def render_table(
    class_names: List[str],
    fed_ce: Dict,
    fed_focal: Dict,
    best_local: Dict,
    uplift: Dict,
    focal_delta: Dict,
    cfg_name: str,
    partition: str,
) -> str:
    lines = [
        f"# M1 D7 - Per-attack-category F1 ({cfg_name}, {partition})",
        "",
        "Multi-class (10-way) attack-type typing on the pooled test set. "
        "`best-local` = best of the 3 local org typers (each can only label its own "
        "org's classes). `uplift` = federated(CE) - best-local. `focal-CE` = "
        "federated(focal gamma=2) - federated(CE).",
        "",
        "| Attack type | Support | Best-local F1 (org) | Federated F1 (CE) | Uplift | Federated F1 (focal) | focal-CE |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for name in class_names:
        ce = fed_ce["per_class"][name]
        fo = fed_focal["per_class"][name]
        bl = best_local[name]
        lines.append(
            f"| {name} | {ce['support']:,} | {bl['f1']:.4f} ({bl['org']}) | "
            f"{ce['f1']:.4f} | {uplift[name]:+.4f} | {fo['f1']:.4f} | {focal_delta[name]:+.4f} |"
        )
    lines += [
        f"| **macro-F1** | | {best_local['__macro__']:.4f} | {fed_ce['macro_f1']:.4f} | "
        f"{round(fed_ce['macro_f1'] - best_local['__macro__'], 4):+.4f} | {fed_focal['macro_f1']:.4f} | "
        f"{round(fed_focal['macro_f1'] - fed_ce['macro_f1'], 4):+.4f} |",
        "",
        "Rare-class caveat: mitm and ransomware are floored to ~500 rows (~100 test), "
        "so their per-class F1 (and the focal-CE delta) are noisy point estimates.",
    ]
    return "\n".join(lines)


# CLI -------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Attack-category breakdown + focal validation (M1 Day 7)")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition", default="attack_family", choices=("attack_family", "dirichlet"))
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    p.add_argument("--rounds", type=int, default=30, help="FedAvg communication rounds")
    p.add_argument("--local-epochs", type=int, default=3, help="local steps per client per round")
    p.add_argument("--epochs", type=int, default=80, help="epoch budget for the local-only typers")
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=2.0, help="focal-loss focusing parameter")
    p.add_argument("--weight-dampen", default=None, choices=(None, "sqrt"),
                    help="dampen the raw inverse-frequency class weight (see graph_schema.class_weights)")
    p.add_argument("--seed", type=int, default=gs.RANDOM_SEED)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("attack_breakdown_results.json"))
    p.add_argument("--table-out", type=Path, default=Path(__file__).with_name("attack_breakdown_table.md"))
    return p.parse_args()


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

    # Global attack-type label space (stable across orgs/datasets).
    class_names: List[str] = [""] * len(gs.ATTACK_TYPE_INDEX)
    for label, idx in gs.ATTACK_TYPE_INDEX.items():
        class_names[idx] = label
    num_classes = len(class_names)
    rare = ["mitm", "ransomware"]

    device = torch.device(args.device)
    print(f"Attack-category breakdown (multi-class typer) on {cfg.name} [{args.partition}{suffix}]")
    print(f"  graphs: {graph_dir}")
    print(f"  device: {args.device}  classes {num_classes}  rounds {args.rounds}  local_epochs {args.local_epochs}  gamma {args.gamma}")

    org_data = {org: base.load_org_graph(graph_dir, org).to(device) for org in gs.ORG_IDS}

    # 1. local-only typers (trained first so RNG matches the federated run start)
    print("\n  --- local-only typers ---")
    local_models = {}
    for org in gs.ORG_IDS:
        print(f"    Org {org}:")
        start = time.time()
        local_models[org] = train_local_typer(org_data[org], args, device, num_classes)
        print(f"      ({time.time() - start:.1f}s)")

    # 2. federated typers: class-weighted CE and class-balanced focal
    print("\n  --- FedAvg typer (class-weighted CE) ---")
    start = time.time()
    fed_ce_model, ce_round, ce_val = federated_train_mc(org_data, args, device, num_classes, "ce")
    ce_seconds = round(time.time() - start, 1)

    print("\n  --- FedAvg typer (class-balanced focal) ---")
    start = time.time()
    fed_focal_model, focal_round, focal_val = federated_train_mc(org_data, args, device, num_classes, "focal")
    focal_seconds = round(time.time() - start, 1)

    # 3. evaluate on the pooled test set ----------------------------------------
    fed_ce = per_class_metrics(*_pooled_arrays_mc(fed_ce_model, org_data, "test_mask"), class_names)
    fed_focal = per_class_metrics(*_pooled_arrays_mc(fed_focal_model, org_data, "test_mask"), class_names)
    local_metrics = {
        org: per_class_metrics(*_pooled_arrays_mc(local_models[org], org_data, "test_mask"), class_names)
        for org in gs.ORG_IDS
    }

    # best local typer per class (which org's specialist labels that class best)
    best_local: Dict = {}
    for name in class_names:
        best_org = max(gs.ORG_IDS, key=lambda o: local_metrics[o]["per_class"][name]["f1"])
        bm = local_metrics[best_org]["per_class"][name]
        best_local[name] = {
            "f1": bm["f1"],
            "precision": bm["precision"],
            "recall": bm["recall"],
            "support": bm["support"],
            "org": best_org,
        }
    best_local["__macro__"] = round(
        float(np.mean([best_local[n]["f1"] for n in class_names])), 4
    )

    # 4. federation uplift + focal validation -----------------------------------
    uplift = {name: round(fed_ce["per_class"][name]["f1"] - best_local[name]["f1"], 4) for name in class_names}
    ranked = sorted(uplift.items(), key=lambda kv: kv[1], reverse=True)
    focal_delta = {
        name: round(fed_focal["per_class"][name]["f1"] - fed_ce["per_class"][name]["f1"], 4)
        for name in class_names
    }
    rare_summary = {
        name: {
            "support": fed_ce["per_class"][name]["support"],
            "fed_ce_f1": fed_ce["per_class"][name]["f1"],
            "fed_focal_f1": fed_focal["per_class"][name]["f1"],
            "delta": focal_delta[name],
        }
        for name in rare
    }

    results = {
        "experiment": "attack_category_breakdown",
        "role": "per_attack_type_typing",
        "note": (
            "Multi-class (10-way) attack-type typer on flow_session.attack_type. "
            "In-process FedAvg (size-weighted) over 3 org graphs vs local-only typers; "
            "no raw-data pooling, no Flower (M1 placeholder, M3 -> Flower+FedProx+SecAgg). "
            "All metrics on the pooled test set (union of the 3 org test sets)."
        ),
        "dataset": cfg.name,
        "partition_mode": args.partition,
        "dirichlet_alpha": args.dirichlet_alpha if args.partition == "dirichlet" else None,
        "model": "HeteroGATv2 (to_hetero, 2 layers) + Linear typing head, FedAvg over 3 orgs",
        "num_classes": num_classes,
        "class_index": {str(i): class_names[i] for i in range(num_classes)},
        "rare_classes": rare,
        "hyperparams": {
            "rounds": args.rounds,
            "local_epochs": args.local_epochs,
            "local_typer_epochs": args.epochs,
            "patience": args.patience,
            "hidden": args.hidden,
            "heads": args.heads,
            "dropout": args.dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "gamma": args.gamma,
            "weight_dampen": args.weight_dampen,
            "losses": {"ce": "class-weighted cross-entropy", "focal": "class-balanced focal (gamma)"},
            "fedavg_weighting": "by local train_n",
            "global_selection": "best pooled-val macro-F1",
            "local_selection": "best org-val macro-F1 (present classes)",
            "seed": args.seed,
            "device": args.device,
        },
        "federated": {
            "ce": {
                "per_class": fed_ce["per_class"],
                "macro_f1": fed_ce["macro_f1"],
                "accuracy": fed_ce["accuracy"],
                "balanced_accuracy": fed_ce["balanced_accuracy"],
                "binary_vs_benign": fed_ce["binary_vs_benign"],
                "best_round": ce_round,
                "best_pooled_val_macro_f1": ce_val,
                "seconds": ce_seconds,
            },
            "focal": {
                "per_class": fed_focal["per_class"],
                "macro_f1": fed_focal["macro_f1"],
                "accuracy": fed_focal["accuracy"],
                "balanced_accuracy": fed_focal["balanced_accuracy"],
                "binary_vs_benign": fed_focal["binary_vs_benign"],
                "best_round": focal_round,
                "best_pooled_val_macro_f1": focal_val,
                "seconds": focal_seconds,
            },
        },
        "local_only": {
            "per_org": {
                org: {"per_class": local_metrics[org]["per_class"], "macro_f1": local_metrics[org]["macro_f1"]}
                for org in gs.ORG_IDS
            },
            "best_local_per_class": best_local,
        },
        "federation_uplift": {
            "note": "uplift = federated(CE) per-class F1 - best local typer per-class F1",
            "per_class": uplift,
            "ranked": ranked,
            "macro_f1_fed_ce": fed_ce["macro_f1"],
            "macro_f1_best_local": best_local["__macro__"],
            "macro_f1_uplift": round(fed_ce["macro_f1"] - best_local["__macro__"], 4),
        },
        "focal_validation": {
            "note": "delta = federated(focal gamma) per-class F1 - federated(CE) per-class F1",
            "per_class_delta": focal_delta,
            "rare_classes": rare_summary,
            "macro_f1_ce": fed_ce["macro_f1"],
            "macro_f1_focal": fed_focal["macro_f1"],
            "macro_f1_delta": round(fed_focal["macro_f1"] - fed_ce["macro_f1"], 4),
            "caveat": "rare classes (mitm, ransomware) ~100 test rows -> noisy point estimates",
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    table = render_table(
        class_names, fed_ce, fed_focal, best_local, uplift, focal_delta, cfg.name, args.partition
    )
    args.table_out.write_text(table + "\n", encoding="utf-8")

    print("\n  === per-attack-category F1 (pooled test) ===")
    print(table)
    print(f"\n  federation macro-F1 uplift: {results['federation_uplift']['macro_f1_uplift']:+.4f} "
          f"(fed CE {fed_ce['macro_f1']:.4f} vs best-local {best_local['__macro__']:.4f})")
    print(f"  focal macro-F1 delta:       {results['focal_validation']['macro_f1_delta']:+.4f} "
          f"(focal {fed_focal['macro_f1']:.4f} vs CE {fed_ce['macro_f1']:.4f})")
    for name in rare:
        rs = rare_summary[name]
        print(f"    rare {name:<10} (n={rs['support']:>4}): CE {rs['fed_ce_f1']:.4f} -> focal {rs['fed_focal_f1']:.4f}  ({rs['delta']:+.4f})")
    print(f"\nWrote {args.out}")
    print(f"Wrote {args.table_out}")


if __name__ == "__main__":
    main()
