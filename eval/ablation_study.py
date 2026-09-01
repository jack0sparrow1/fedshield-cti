"""
eval/ablation_study.py -- Unified leave-one-out system ablation (Panel A: detection utility).

Every prior FedShield-CTI ablation lived in its own script, at its own regime (some
local-only, some federated), with its own seed count -- so there was no single table
answering the reviewer question "remove component X from the *full deployed system*;
what happens to detection F1?".  This script answers exactly that: ONE harness, ONE
reference config, ONE set of seeds, and one arm per removed component.

Reference config (arm ``full``) = the deployed FedShield-CTI detector:
  heterogeneous CTI graph + edge-typed R-GAT (per-relation GATv2, 2 layers, residual)
  + FedProx (mu=0.1) over 3 non-IID orgs + per-org class-weighted cross-entropy.

Arms (each removes exactly ONE component from ``full``; everything else is held fixed):

  full                 -- reference (nothing removed)
  no_graph             -- message passing removed: MLP on flow_session.x only
  no_heterogeneity     -- node/edge typing removed: graph collapsed to ONE untyped node
                          set and ONE untyped edge set (features zero-padded to a common
                          width), single shared conv
  no_edge_typing       -- per-relation parameters removed: node types kept, but ONE conv
                          instance is SHARED across all edge types (no per-relation W_r/a_r)
  no_attention         -- attention removed: GraphConv (fixed-weight neighbour sum) backbone
  no_depth             -- second message-passing hop removed: 1-layer instead of 2
  no_federation        -- federation removed: each org trains alone (local-only)
  no_fedprox           -- proximal term removed: mu = 0 (plain FedAvg)
  no_class_weighting   -- imbalance correction removed: uniform cross-entropy

Held fixed across every arm: graph build, org partition, train/val/test masks, hidden
widths, dropout, lr, weight decay, optimizer, round/epoch budget, global-model selection
rule (best pooled-val F1), seeds, and the metric code.  Only the named component moves.

Panel B (SecAgg+ / on-chain audit / FLTrust) is NOT in this script: removing those does
not move F1, it removes a *guarantee*.  Those arms are assembled in ABLATION.md from
their own evaluations (privacy/DLG, audit backend benchmark, byzantine_detection.py).

Examples:
  python eval/ablation_study.py                                  # all arms, v3, seeds 42-44
  python eval/ablation_study.py --arms full,no_graph --seeds 42
  python eval/ablation_study.py --dataset NF-ToN-IoT-v2 --out results/ablation_v2.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "graph"))
sys.path.insert(0, str(REPO_ROOT / "eval" / "m1_cyber"))

import graph_schema as gs  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402
from torch_geometric.data import HeteroData  # noqa: F401,E402  (needed to unpickle .pt)
from torch_geometric.nn import GATv2Conv, GraphConv  # noqa: E402

TARGET_NODE = "flow_session"
LEAK_RELATIONS = {"maps_to"}

# arm -> (structure_mode, backbone, num_layers, federated, mu, class_weighted)
#   structure_mode: "typed" | "shared_relation" | "homogeneous" | "mlp"
ARMS: Dict[str, Dict] = {
    "full":               dict(structure="typed",           backbone="gat", layers=2, federated=True,  mu=0.1, weighted=True),
    "no_graph":           dict(structure="mlp",             backbone="gat", layers=2, federated=True,  mu=0.1, weighted=True),
    "no_heterogeneity":   dict(structure="homogeneous",     backbone="gat", layers=2, federated=True,  mu=0.1, weighted=True),
    "no_edge_typing":     dict(structure="shared_relation", backbone="gat", layers=2, federated=True,  mu=0.1, weighted=True),
    "no_attention":       dict(structure="typed",           backbone="gcn", layers=2, federated=True,  mu=0.1, weighted=True),
    "no_depth":           dict(structure="typed",           backbone="gat", layers=1, federated=True,  mu=0.1, weighted=True),
    "no_federation":      dict(structure="typed",           backbone="gat", layers=2, federated=False, mu=0.1, weighted=True),
    "no_fedprox":         dict(structure="typed",           backbone="gat", layers=2, federated=True,  mu=0.0, weighted=True),
    "no_class_weighting": dict(structure="typed",           backbone="gat", layers=2, federated=True,  mu=0.1, weighted=False),
}

ARM_REMOVES: Dict[str, str] = {
    "full": "-- (reference: full FedShield-CTI detector)",
    "no_graph": "message passing (MLP on flow features only)",
    "no_heterogeneity": "node/edge typing (single untyped node + edge set)",
    "no_edge_typing": "per-relation parameters (one conv shared by all edge types)",
    "no_attention": "attention (GraphConv fixed-weight neighbour sum)",
    "no_depth": "second message-passing hop (1 layer)",
    "no_federation": "federation (each org trains alone)",
    "no_fedprox": "FedProx proximal term (mu = 0, plain FedAvg)",
    "no_class_weighting": "class-imbalance correction (uniform CE)",
}


# ---------------------------------------------------------------------------
# Graph preparation -- one prepared blob per arm structure mode
# ---------------------------------------------------------------------------

def load_org_graph(graph_dir: Path, org: str) -> HeteroData:
    data = torch.load(graph_dir / f"org_{org.lower()}.pt", weights_only=False)
    # MITRE nodes are edge-less/aux; drop so every arm sees the same node set.
    if "mitre_technique" in data.node_types:
        del data["mitre_technique"]
    return data


def _model_edge_types(data: HeteroData) -> List[Tuple[str, str, str]]:
    """Edge types the model may message-pass over (label-leak relations excluded)."""
    return [et for et in sorted(data.edge_types) if et[1] not in LEAK_RELATIONS]


def prepare(data: HeteroData, structure: str) -> Dict:
    """Turn a HeteroData into the arm-specific input blob. Masks/labels are identical
    across arms -- only the *structure the model may exploit* changes."""
    fs = data[TARGET_NODE]
    common = {
        "y": fs.y,
        "train_mask": fs.train_mask,
        "val_mask": fs.val_mask,
        "test_mask": fs.test_mask,
        "n_flow": fs.x.shape[0],
    }

    if structure == "mlp":
        return {**common, "mode": "mlp", "x": fs.x.float()}

    if structure == "homogeneous":
        # Collapse to ONE untyped node set and ONE untyped edge set.
        # flow_session nodes are placed FIRST so flow indices stay 0..n_flow-1.
        ntypes = [TARGET_NODE] + [nt for nt in sorted(data.node_types) if nt != TARGET_NODE]
        dims = {nt: data[nt].x.shape[1] for nt in ntypes}
        width = max(dims.values())
        offset, xs = {}, []
        cursor = 0
        for nt in ntypes:
            offset[nt] = cursor
            x = data[nt].x.float()
            if x.shape[1] < width:  # zero-pad: untyped model gets one shared feature space
                x = F.pad(x, (0, width - x.shape[1]))
            xs.append(x)
            cursor += x.shape[0]
        edges = []
        for et in _model_edge_types(data):
            src, _, dst = et
            ei = data[et].edge_index
            edges.append(torch.stack([ei[0] + offset[src], ei[1] + offset[dst]]))
        return {
            **common,
            "mode": "homogeneous",
            "x": torch.cat(xs, dim=0),
            "edge_index": torch.cat(edges, dim=1),
        }

    # "typed" and "shared_relation" both keep the heterogeneous graph
    return {
        **common,
        "mode": "typed",
        "x_dict": {nt: data[nt].x.float() for nt in data.node_types},
        "edge_index_dict": {et: data[et].edge_index for et in _model_edge_types(data)},
    }


# ---------------------------------------------------------------------------
# Model -- ONE class, identical skeleton, structure/backbone/depth switchable
# ---------------------------------------------------------------------------

def _conv(backbone: str, in_dim: int, out_dim: int, heads: int, concat: bool, dropout: float,
          self_loops: bool):
    if backbone == "gat":
        return GATv2Conv(in_dim, out_dim, heads=heads, dropout=dropout,
                         add_self_loops=self_loops, concat=concat)
    return GraphConv(in_dim, out_dim, aggr="add")


class AblationModel(nn.Module):
    """Input projection -> L message-passing layers -> residual from raw projection ->
    linear classifier on flow_session. The skeleton (widths, dropout, activation,
    residual source, classifier) is IDENTICAL for every arm; only the structure the
    convs are allowed to exploit, the conv operator, and the depth change.

    structure:
      "typed"           -- one conv instance PER edge type (per-relation W_r / a_r)
      "shared_relation" -- ONE conv instance shared by ALL edge types
      "homogeneous"     -- one conv over a single untyped edge set
      "mlp"             -- no convs at all
    """

    def __init__(self, blob: Dict, structure: str, backbone: str = "gat", layers: int = 2,
                 hidden_l1: int = 64, hidden_l2: int = 32, heads_l1: int = 4,
                 dropout: float = 0.3, num_classes: int = 2):
        super().__init__()
        self.structure = structure
        self.backbone = backbone
        self.layers = layers
        self.hidden_l1, self.hidden_l2 = hidden_l1, hidden_l2
        self.dropout = dropout
        self.drop = nn.Dropout(dropout)

        if structure == "mlp":
            # Capacity-matched to the GNN skeleton: same widths, same depth of
            # nonlinearity -- the ONLY difference is that no message passing happens.
            in_dim = blob["x"].shape[1]
            self.proj = nn.Linear(in_dim, hidden_l1)
            body = []
            for _ in range(layers):
                body += [nn.Linear(hidden_l1, hidden_l1), nn.ELU(), nn.Dropout(dropout)]
            self.body = nn.Sequential(*body)
            self.down = nn.Linear(hidden_l1, hidden_l2)
            self.residual = nn.Linear(hidden_l1, hidden_l2, bias=False)
            self.classifier = nn.Linear(hidden_l2, num_classes)
            return

        if structure == "homogeneous":
            self.proj = nn.Linear(blob["x"].shape[1], hidden_l1)
            self.node_types = None
        else:
            # per-node-type input projection (W_tau) -- kept for BOTH typed and
            # shared_relation so the only delta in no_edge_typing is the conv sharing
            self.node_types = sorted(blob["x_dict"].keys())
            self.proj_dict = nn.ModuleDict({
                nt: nn.Linear(blob["x_dict"][nt].shape[1], hidden_l1) for nt in self.node_types
            })
            self.edge_types = sorted(blob["edge_index_dict"].keys())

        # ---- message-passing layers -------------------------------------------------
        # Layer i out-width: hidden_l1 for all but the last, hidden_l2 for the last.
        self.convs = nn.ModuleList()
        self.shared = (structure == "shared_relation")
        for i in range(layers):
            last = (i == layers - 1)
            width = hidden_l2 if last else hidden_l1
            if backbone == "gat" and not last:
                out, heads, concat = width // heads_l1, heads_l1, True
            else:
                out, heads, concat = width, 1, False

            if structure == "homogeneous":
                self.convs.append(_conv(backbone, hidden_l1, out, heads, concat, dropout, True))
            elif self.shared:
                # ONE conv instance reused for every edge type -> no per-relation params
                self.convs.append(_conv(backbone, hidden_l1, out, heads, concat, dropout, False))
            else:
                self.convs.append(nn.ModuleDict({
                    "|".join(et): _conv(backbone, hidden_l1, out, heads, concat, dropout,
                                        et[0] == et[2])
                    for et in self.edge_types
                }))

        # Residual is ALWAYS taken from the raw input projection h, for every depth
        # and every structure (matches the depth-ablation fix in layer_ablation.py).
        if structure == "homogeneous":
            self.residual = nn.Linear(hidden_l1, hidden_l2, bias=False)
        else:
            self.residual = nn.ModuleDict({
                nt: nn.Linear(hidden_l1, hidden_l2, bias=False) for nt in self.node_types
            })
        self.classifier = nn.Linear(hidden_l2, num_classes)

    # ------------------------------------------------------------------
    def forward(self, blob: Dict) -> torch.Tensor:
        if self.structure == "mlp":
            h = F.elu(self.proj(blob["x"]))
            z = self.body(h)
            out = F.elu(self.down(z) + self.residual(h))
            return self.classifier(out)

        if self.structure == "homogeneous":
            ei = blob["edge_index"]
            h = F.elu(self.proj(blob["x"]))
            z = h
            for i, conv in enumerate(self.convs):
                z = conv(z, ei)
                z = self.drop(F.elu(z))
            out = F.elu(z + self.residual(h))
            return self.classifier(out[: blob["n_flow"]])

        # typed / shared_relation
        x_dict, ei_dict = blob["x_dict"], blob["edge_index_dict"]
        h = {nt: F.elu(self.proj_dict[nt](x)) for nt, x in x_dict.items()}
        z = h
        for i, conv in enumerate(self.convs):
            agg: Dict[str, torch.Tensor] = {}
            for et in self.edge_types:
                src, _, dst = et
                layer = conv if self.shared else conv["|".join(et)]
                msg = layer((z[src], z[dst]), ei_dict[et]) if src != dst else layer(z[src], ei_dict[et])
                agg[dst] = msg if dst not in agg else agg[dst] + msg
            # node types that received no message keep their previous representation
            z = {nt: (self.drop(F.elu(agg[nt])) if nt in agg else z[nt]) for nt in z}
        out = F.elu(z[TARGET_NODE] + self.residual[TARGET_NODE](h[TARGET_NODE]))
        return self.classifier(out)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def metrics_from_arrays(y_true, y_pred, y_prob) -> Dict:
    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 balanced_accuracy_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    both = len(np.unique(y_true)) > 1
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return {
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "auc_roc": float(roc_auc_score(y_true, y_prob)) if both else None,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if both else None,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "false_alarm_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
    }


def _arrays(model, blob, mask_name: str):
    model.eval()
    with torch.no_grad():
        logits = model(blob)
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = logits.argmax(dim=1)
    m = blob[mask_name]
    return (blob["y"][m].cpu().numpy(), preds[m].cpu().numpy(), probs[m].cpu().numpy())


def _pooled(model, blobs: Dict[str, Dict], mask_name: str):
    yt, yp, ypr = [], [], []
    for org in gs.ORG_IDS:
        a, b, c = _arrays(model, blobs[org], mask_name)
        yt.append(a); yp.append(b); ypr.append(c)
    return np.concatenate(yt), np.concatenate(yp), np.concatenate(ypr)


def class_weights(blob, weighted: bool):
    if not weighted:
        return None  # uniform CE -- the no_class_weighting arm
    y = blob["y"][blob["train_mask"]].tolist()
    w = gs.class_weights(y)
    return torch.tensor([w.get(0, 1.0), w.get(1, 1.0)], dtype=torch.float32)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _local_steps(model, blob, weight, global_params, mu: float, args) -> float:
    """One client's local update: `local_epochs` full-batch steps, with the FedProx
    proximal term (mu/2)*||w - w_global||^2 when mu > 0."""
    criterion = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    model.train()
    last = float("nan")
    for _ in range(args.local_epochs):
        opt.zero_grad()
        logits = model(blob)
        loss = criterion(logits[blob["train_mask"]], blob["y"][blob["train_mask"]])
        if mu > 0 and global_params is not None:
            prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
            loss = loss + (mu / 2.0) * prox
        loss.backward()
        opt.step()
        last = float(loss.item())
    return last


def train_federated(blobs, cfg, args, log) -> Tuple[nn.Module, Dict]:
    """In-process FedProx: broadcast -> local steps -> size-weighted average.
    Global model selected by best pooled-validation F1 (identical rule for every arm)."""
    from sklearn.metrics import f1_score

    model = AblationModel(blobs["A"], cfg["structure"], cfg["backbone"], cfg["layers"],
                          dropout=args.dropout)
    with torch.no_grad():
        model(blobs["A"])  # materialise any lazy params
    n_params = model.count_parameters()
    gstate = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_n = {o: int(blobs[o]["train_mask"].sum()) for o in gs.ORG_IDS}
    total = sum(train_n.values())
    weights = {o: class_weights(blobs[o], cfg["weighted"]) for o in gs.ORG_IDS}

    best_f1, best_state, best_round = -1.0, None, 0
    for rnd in range(1, args.rounds + 1):
        client_states = {}
        for org in gs.ORG_IDS:
            model.load_state_dict(gstate)
            gparams = [p.detach().clone() for p in model.parameters()] if cfg["mu"] > 0 else None
            _local_steps(model, blobs[org], weights[org], gparams, cfg["mu"], args)
            client_states[org] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        new_state = {}
        for k, ref in gstate.items():
            if ref.is_floating_point():
                acc = torch.zeros_like(ref, dtype=torch.float64)
                for org in gs.ORG_IDS:
                    acc += (train_n[org] / total) * client_states[org][k].to(torch.float64)
                new_state[k] = acc.to(ref.dtype)
            else:
                new_state[k] = client_states[gs.ORG_IDS[0]][k].clone()
        gstate = new_state

        model.load_state_dict(gstate)
        yt, yp, _ = _pooled(model, blobs, "val_mask")
        val_f1 = float(f1_score(yt, yp, pos_label=1, zero_division=0))
        if val_f1 > best_f1:
            best_f1, best_round = val_f1, rnd
            best_state = {k: v.clone() for k, v in gstate.items()}
        if rnd == 1 or rnd % 5 == 0:
            log(f"      round {rnd:3d}  pooled_val_f1 {val_f1:.4f}")

    model.load_state_dict(best_state if best_state is not None else gstate)
    return model, {"best_round": best_round, "best_pooled_val_f1": round(best_f1, 4),
                   "params": n_params}


def train_local(blob, cfg, args, log) -> Tuple[nn.Module, Dict]:
    """The no_federation arm: one org, alone, best-epoch-on-val selection."""
    model = AblationModel(blob, cfg["structure"], cfg["backbone"], cfg["layers"],
                          dropout=args.dropout)
    with torch.no_grad():
        model(blob)
    weight = class_weights(blob, cfg["weighted"])
    criterion = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    from sklearn.metrics import f1_score

    best_f1, best_state, best_epoch, patience = -1.0, None, 0, 0
    for epoch in range(1, args.local_only_epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(blob)
        loss = criterion(logits[blob["train_mask"]], blob["y"][blob["train_mask"]])
        loss.backward()
        opt.step()
        yt, yp, _ = _arrays(model, blob, "val_mask")
        val_f1 = float(f1_score(yt, yp, pos_label=1, zero_division=0))
        if val_f1 > best_f1:
            best_f1, best_epoch, patience = val_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        if patience >= args.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    log(f"      local best val_f1 {best_f1:.4f} @ epoch {best_epoch}")
    return model, {"best_epoch": best_epoch, "best_val_f1": round(best_f1, 4),
                   "params": model.count_parameters()}


# ---------------------------------------------------------------------------
# One (arm, seed) run
# ---------------------------------------------------------------------------

def run_arm_seed(arm: str, seed: int, graph_dir: Path, args, log) -> Dict:
    cfg = ARMS[arm]
    torch.manual_seed(seed)
    np.random.seed(seed)

    raw = {o: load_org_graph(graph_dir, o) for o in gs.ORG_IDS}
    blobs = {o: prepare(raw[o], cfg["structure"]) for o in gs.ORG_IDS}
    del raw

    t0 = time.time()
    if cfg["federated"]:
        model, info = train_federated(blobs, cfg, args, log)
        per_org = {o: metrics_from_arrays(*_arrays(model, blobs[o], "test_mask")) for o in gs.ORG_IDS}
        pooled = metrics_from_arrays(*_pooled(model, blobs, "test_mask"))
    else:
        # local-only: one model per org. per-org = its own test set; pooled = the
        # mean over each local specialist scored on the FULL pooled test set
        # (mean-local, the same lower-bound convention Table 1 uses).
        models, info = {}, {}
        for org in gs.ORG_IDS:
            log(f"    Org {org}:")
            models[org], info[org] = train_local(blobs[org], cfg, args, log)
        per_org = {o: metrics_from_arrays(*_arrays(models[o], blobs[o], "test_mask")) for o in gs.ORG_IDS}
        pooled_each = {o: metrics_from_arrays(*_pooled(models[o], blobs, "test_mask")) for o in gs.ORG_IDS}
        pooled = {k: (float(np.mean([pooled_each[o][k] for o in gs.ORG_IDS]))
                      if isinstance(pooled_each["A"][k], (int, float)) else None)
                  for k in pooled_each["A"] if k not in ("confusion_matrix",)}
        pooled["note"] = "mean-local: each local specialist scored on the pooled test set, averaged"
        info = {"per_org": info, "params": info["A"]["params"]}

    macro_f1 = float(np.mean([per_org[o]["f1"] for o in gs.ORG_IDS]))
    return {
        "arm": arm, "seed": seed, "removed": ARM_REMOVES[arm], "config": cfg,
        "per_org_test": per_org, "pooled_test": pooled,
        "macro_f1": round(macro_f1, 4), "pooled_f1": round(pooled["f1"], 4),
        "train_info": info, "seconds": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified leave-one-out system ablation (Panel A)")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition", default="attack_family", choices=("attack_family", "dirichlet"))
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    p.add_argument("--arms", default="all", help="comma-separated arm names, or 'all'")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local-epochs", type=int, default=3)
    p.add_argument("--local-only-epochs", type=int, default=80, help="epoch budget for no_federation")
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = leave default)")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "ablation_study.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    arms = list(ARMS) if args.arms == "all" else [a.strip() for a in args.arms.split(",")]
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        raise SystemExit(f"Unknown arm(s): {unknown}. Choose from {list(ARMS)}")
    seeds = [int(s) for s in args.seeds.split(",")]

    cfg_ds = gs.get_config(args.dataset)
    suffix = gs.partition_label(args.partition, args.dirichlet_alpha)
    graph_dir = cfg_ds.graph_dir(args.data_dir).parent / f"{cfg_ds.name}{suffix}"
    if not graph_dir.exists():
        raise FileNotFoundError(f"Graph dir not found: {graph_dir}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.out.with_suffix(".log")

    def log(msg: str) -> None:
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    log(f"Leave-one-out system ablation on {cfg_ds.name} [{args.partition}{suffix}]")
    log(f"  arms  : {arms}")
    log(f"  seeds : {seeds}   rounds {args.rounds} x local_epochs {args.local_epochs}")
    log(f"  threads: {torch.get_num_threads()}")

    runs: List[Dict] = []
    for arm in arms:
        for seed in seeds:
            log(f"\n  === arm={arm} seed={seed} (removes: {ARM_REMOVES[arm]}) ===")
            rec = run_arm_seed(arm, seed, graph_dir, args, log)
            runs.append(rec)
            log(f"    pooled_f1={rec['pooled_f1']:.4f}  macro_f1={rec['macro_f1']:.4f}  "
                f"({rec['seconds']:.0f}s)")
            # checkpoint after every run so a crash never loses finished work
            _write(args, cfg_ds, arms, seeds, runs)

    _write(args, cfg_ds, arms, seeds, runs)
    log(f"\nWrote {args.out}")


def _aggregate(runs: List[Dict]) -> Dict:
    """arm -> mean/std over seeds for the headline metrics."""
    out: Dict[str, Dict] = {}
    for arm in dict.fromkeys(r["arm"] for r in runs):
        rs = [r for r in runs if r["arm"] == arm]
        def ms(fn):
            v = [fn(r) for r in rs if fn(r) is not None]
            return (round(float(np.mean(v)), 4), round(float(np.std(v)), 4)) if v else (None, None)
        pf1, pf1s = ms(lambda r: r["pooled_f1"])
        mf1, mf1s = ms(lambda r: r["macro_f1"])
        ba, bas = ms(lambda r: r["pooled_test"].get("balanced_accuracy"))
        pr, prs = ms(lambda r: r["pooled_test"].get("pr_auc"))
        per_org = {}
        for o in gs.ORG_IDS:
            v = [r["per_org_test"][o]["f1"] for r in rs]
            per_org[o] = {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)}
        out[arm] = {
            "removed": ARM_REMOVES[arm], "n_seeds": len(rs),
            "pooled_f1": {"mean": pf1, "std": pf1s},
            "macro_f1": {"mean": mf1, "std": mf1s},
            "pooled_balanced_accuracy": {"mean": ba, "std": bas},
            "pooled_pr_auc": {"mean": pr, "std": prs},
            "per_org_f1": per_org,
            "params": rs[0]["train_info"].get("params"),
            "seconds_mean": round(float(np.mean([r["seconds"] for r in rs])), 1),
            "pooled_f1_seeds": [r["pooled_f1"] for r in rs],
            "macro_f1_seeds": [r["macro_f1"] for r in rs],
        }
    # deltas vs the reference arm
    if "full" in out:
        ref_p = out["full"]["pooled_f1"]["mean"]
        ref_m = out["full"]["macro_f1"]["mean"]
        for arm, rec in out.items():
            rec["delta_pooled_f1_vs_full"] = round(rec["pooled_f1"]["mean"] - ref_p, 4)
            rec["delta_macro_f1_vs_full"] = round(rec["macro_f1"]["mean"] - ref_m, 4)
    return out


def _write(args, cfg_ds, arms, seeds, runs) -> None:
    payload = {
        "experiment": "leave_one_out_system_ablation",
        "panel": "A -- detection utility (delta F1 when one component is removed)",
        "note": ("Every arm removes exactly ONE component from the `full` reference. Graph build, "
                 "org partition, masks, widths, dropout, lr, weight decay, optimizer, round/epoch "
                 "budget, model-selection rule (best pooled-val F1), seeds and metric code are "
                 "IDENTICAL across arms. Panel B (SecAgg+, on-chain audit, FLTrust) is assembled "
                 "in ABLATION.md -- removing those changes a guarantee, not F1."),
        "dataset": cfg_ds.name,
        "partition_mode": args.partition,
        "dirichlet_alpha": args.dirichlet_alpha if args.partition == "dirichlet" else None,
        "reference_arm": "full",
        "hyperparams": {
            "rounds": args.rounds, "local_epochs": args.local_epochs,
            "local_only_epochs": args.local_only_epochs, "patience": args.patience,
            "hidden_l1": 64, "hidden_l2": 32, "heads_l1": 4, "dropout": args.dropout,
            "lr": args.lr, "weight_decay": args.weight_decay,
            "fedprox_mu": 0.1, "global_selection": "best pooled-val F1",
        },
        "arms_run": arms, "seeds": seeds,
        "summary": _aggregate(runs),
        "runs": runs,
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
