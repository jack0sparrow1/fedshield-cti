"""
eval/m2_aiml/gnn_explainer.py
FedShield-CTI — Day 10: xAI (GNNExplainer) on flagged malicious flows  [M2]
Owner: M2 (AI/ML) — Contract 4 (xAI handoff)

Trains the production R-GAT (``FedShieldRGAT(backbone="gat")``) on one org's
heterogeneous CTI graph, picks the flows it flags as malicious with high
confidence (true positives, conf > 0.85), and runs **GNNExplainer** on each to
produce, per flagged flow:

  * top-3 **node-feature importances** (which NetFlow features drove the alert), and
  * top-3 **edge masks** (which graph edges drove the alert),

plus the resolved **source IP** of the flow. This is the data behind the paper's
explainability story; M1's ``eval/m1_cyber/structured_alerts.py`` consumes the
JSON written here to validate the features against known attack indicators and to
write the 3 structured alert examples (Figure 3).

Why the gat backbone only: ``model/model.py`` documents that GNNExplainer is only
meaningful against the attention backbone (attention-based edge masks ARE the
explanation mechanism); sage/gcn exist for the Table-2 ablation only.

Why Org A by default: under the attack_family partition Org A is the
scanning+dos specialist, and scanning/dos are exactly the attacks whose
signatures are *high packet rate* and *source-port spread* — so the explanations
line up with the indicators M1 validates. Override with ``--org``.

No model checkpoint is shipped, so this trains the R-GAT in-process using the
exact production loop (model/local_train.py::train_one_round, with warmup +
grad-clip + best-val early stopping) — identical to the backbone ablation.

GNNExplainer runs on the heterogeneous model via a thin dict-forward adapter.
Self-loops on the same-type GAT convs are disabled for the attribution pass only
(they carry just the node's own retained features — already captured by the
node-feature mask — and otherwise cause an edge-mask/self-loop size mismatch in
GNNExplainer). The reported ``confidence`` is from the UNMODIFIED model. If the
hetero GNNExplainer path raises for a node, the script falls back to
input x gradient saliency (features) + edge occlusion (edges) for that node and
records ``method`` accordingly, so the deliverable is never blocked.

Examples:
  python eval/m2_aiml/gnn_explainer.py                 # v3, Org A, 5 nodes
  python eval/m2_aiml/gnn_explainer.py --org B --num-nodes 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent          # eval/m2_aiml
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "graph"))
sys.path.insert(0, str(REPO_ROOT / "model"))

import graph_schema as gs                            # noqa: E402
import torch                                         # noqa: E402
from torch_geometric.data import HeteroData          # noqa: E402
from torch_geometric.explain import Explainer, GNNExplainer  # noqa: E402

from model import FedShieldRGAT                       # noqa: E402  (model/model.py)
from local_train import ensure_initialized, train_one_round  # noqa: E402


# --- graph loading -----------------------------------------------------------

def graph_dir_for(cfg, data_dir: Path, partition: str, alpha: float) -> Path:
    suffix = gs.partition_label(partition, alpha)
    return cfg.graph_dir(data_dir).parent / f"{cfg.name}{suffix}"


def load_org_graph(graph_dir: Path, org: str):
    """Load the org's PyG graph and drop the edge-less mitre_technique node.

    mitre nodes carry no edges (schema completeness only) so they never affect a
    flow's logit; dropping them keeps the model inputs clean and sidesteps the
    long-dtype feature mask quirk in GNNExplainer.
    """
    data = torch.load(graph_dir / f"org_{org.lower()}.pt", weights_only=False)
    if "mitre_technique" in data.node_types:
        del data["mitre_technique"]
    return data


def load_ip_index(graph_dir: Path, org: str) -> Optional[List[str]]:
    """ip node index -> real IP string (side-car written by graph/export_ip_index.py)."""
    path = graph_dir / f"org_{org.lower()}.ip_index.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("ip_address")


# --- training ----------------------------------------------------------------

def train_rgat(data, args, device):
    """Train FedShieldRGAT(gat) with the production loop; return the trained model."""
    fs = data["flow_session"]
    model = FedShieldRGAT(
        hidden_dim_l1=args.hidden,
        heads_l1=args.heads,
        dropout=args.dropout,
        backbone="gat",
    ).to(device)
    ensure_initialized(model, data)  # materialize lazy params before the optimizer
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    info = train_one_round(
        model,
        data,
        optimizer,
        epochs=args.epochs,
        val_mask=fs.val_mask.to(device),
        patience=args.patience,
        eval_every=1,
        restore_best=True,
    )
    print(
        f"    trained R-GAT: best_val_f1={info['best_val_f1']:.4f} @ epoch "
        f"{info['best_epoch']}  (ran {info['epochs_run']} ep, "
        f"stopped_early={info['stopped_early']})"
    )
    return model


# --- node selection ----------------------------------------------------------

def select_target_nodes(model, data, conf_threshold: float, num_nodes: int):
    """Pick flow_session indices: true-positive (pred=1 & y=1), conf>threshold.

    Prefer held-out test_mask, then top up from val_mask, then train_mask. Returns
    a list of (flow_idx, mask_source) and prints per-mask qualifying counts.
    """
    out = model.predict(data)
    preds = out["preds"].cpu()
    conf = out["conf"].cpu()
    fs = data["flow_session"]
    y = fs.y.cpu()

    qualify = (preds == 1) & (y == 1) & (conf > conf_threshold)

    masks = {
        "test": fs.test_mask.cpu(),
        "val": fs.val_mask.cpu(),
        "train": fs.train_mask.cpu(),
    }
    print(f"  qualifying TP malicious flows (conf>{conf_threshold:.2f}):")
    chosen: List[tuple] = []
    for name in ("test", "val", "train"):
        idx = torch.nonzero(qualify & masks[name], as_tuple=True)[0]
        # rank by confidence (most confident first) for a clean Figure-3 set
        idx = idx[torch.argsort(conf[idx], descending=True)]
        print(f"    {name:<5}: {idx.numel()}")
        for i in idx.tolist():
            if len(chosen) < num_nodes:
                chosen.append((int(i), name))
    return chosen, out


# --- GNNExplainer (primary) --------------------------------------------------

class DictForward(torch.nn.Module):
    """Adapter so PyG's hetero Explainer can drive FedShieldRGAT.

    PyG's Explainer calls ``model(x_dict, edge_index_dict)`` and injects feature/
    edge masks; FedShieldRGAT.forward takes a HeteroData. This rebuilds a
    HeteroData from the (masked) dicts each call so masks flow through unchanged.
    """

    def __init__(self, model, node_types, edge_types):
        super().__init__()
        self.model = model
        self.node_types = list(node_types)
        self.edge_types = list(edge_types)

    def forward(self, x_dict, edge_index_dict):
        data = HeteroData()
        for nt in self.node_types:
            if nt in x_dict:
                data[nt].x = x_dict[nt]
        for et in self.edge_types:
            if et in edge_index_dict:
                data[et].edge_index = edge_index_dict[et]
        return self.model(data)


def _disable_self_loops(model) -> None:
    """Disable add_self_loops on the same-type GAT convs for the attribution pass."""
    for conv in (model.conv1, model.conv2):
        for sub in conv.convs.values():
            if hasattr(sub, "add_self_loops"):
                sub.add_self_loops = False


def explain_gnnexplainer(explainer, data, flow_idx, feat_names):
    """Run GNNExplainer for one flow node -> (top3_features, top3_edges)."""
    explanation = explainer(
        data.x_dict, data.edge_index_dict, index=flow_idx
    )
    # --- node-feature importance (target flow row) ---
    node_mask = explanation.node_mask_dict["flow_session"].detach().cpu().numpy()
    row = node_mask[flow_idx] if node_mask.shape[0] > 1 else node_mask[0]
    top3_features = _top3_features(row, feat_names)

    # --- edge importance (global top-3 by mask weight; mask concentrates on the
    #     target's computation subgraph) ---
    edges = []
    for et, em in explanation.edge_mask_dict.items():
        ei = data[et].edge_index
        em = em.detach().cpu().numpy()
        for j in range(em.shape[0]):
            edges.append((et, int(ei[0, j]), int(ei[1, j]), float(em[j])))
    edges.sort(key=lambda e: e[3], reverse=True)
    return top3_features, edges[:3]


# --- fallback (saliency + occlusion) ----------------------------------------

def explain_saliency(wrapper, data, flow_idx, feat_names, base_p):
    """Fallback: input x gradient (features) + 1-hop edge occlusion (edges)."""
    wrapper.eval()
    x_dict = {
        nt: data[nt].x.detach().clone().float()
        for nt in data.node_types
        if hasattr(data[nt], "x") and data[nt].x is not None
    }
    x_dict["flow_session"].requires_grad_(True)
    logits = wrapper(x_dict, data.edge_index_dict)
    score = logits[flow_idx, 1]
    score.backward()
    grad = x_dict["flow_session"].grad[flow_idx].detach().cpu().numpy()
    x = x_dict["flow_session"][flow_idx].detach().cpu().numpy()
    top3_features = _top3_features(np.abs(grad * x), feat_names)

    # edge occlusion: drop in P(malicious) when an incident edge is removed
    edges = []
    with torch.no_grad():
        for et in data.edge_types:
            ei = data[et].edge_index
            cols = set()
            if et[0] == "flow_session":
                cols |= set(torch.nonzero(ei[0] == flow_idx, as_tuple=True)[0].tolist())
            if et[2] == "flow_session":
                cols |= set(torch.nonzero(ei[1] == flow_idx, as_tuple=True)[0].tolist())
            for c in cols:
                keep = torch.ones(ei.shape[1], dtype=torch.bool)
                keep[c] = False
                eid = dict(data.edge_index_dict)
                eid[et] = ei[:, keep]
                p_new = torch.softmax(wrapper(data.x_dict, eid), dim=-1)[flow_idx, 1]
                edges.append((et, int(ei[0, c]), int(ei[1, c]), float(base_p - p_new)))
    edges.sort(key=lambda e: e[3], reverse=True)
    return top3_features, edges[:3]


# --- shared helpers ----------------------------------------------------------

def _top3_features(importance: np.ndarray, feat_names: List[str]) -> List[dict]:
    order = np.argsort(importance)[::-1][:3]
    return [
        {"name": feat_names[int(i)], "feature_index": int(i),
         "importance": round(float(importance[int(i)]), 6)}
        for i in order
    ]


def _node_label(ntype: str, idx: int, ip_index: Optional[List[str]]) -> str:
    if ntype == "ip" and ip_index is not None and idx < len(ip_index):
        return f"ip[{idx}]={ip_index[idx]}"
    return f"{ntype}[{idx}]"


def _format_edges(edges, ip_index) -> List[dict]:
    out = []
    for (src_t, rel, dst_t), s, d, w in edges:
        out.append({
            "edge_type": f"{src_t}--{rel}-->{dst_t}",
            "src": _node_label(src_t, s, ip_index),
            "dst": _node_label(dst_t, d, ip_index),
            "weight": round(float(w), 6),
        })
    return out


def source_ip_of(data, flow_idx: int, ip_index: Optional[List[str]]):
    """Resolve the flow's source IP by walking the ip->generates->flow edge."""
    et = ("ip", "generates", "flow_session")
    if et not in data.edge_types:
        return None, None
    ei = data[et].edge_index
    cols = torch.nonzero(ei[1] == flow_idx, as_tuple=True)[0]
    if cols.numel() == 0:
        return None, None
    ip_idx = int(ei[0, cols[0]])
    ip_str = ip_index[ip_idx] if (ip_index and ip_idx < len(ip_index)) else None
    return ip_idx, ip_str


# --- CLI ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GNNExplainer on flagged malicious flows (M2, Day 10)")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition", default="attack_family", choices=("attack_family", "dirichlet"))
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    p.add_argument("--org", default="A", choices=gs.ORG_IDS)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--conf-threshold", type=float, default=0.85)
    p.add_argument("--num-nodes", type=int, default=5)
    p.add_argument("--explainer-epochs", type=int, default=200)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=gs.RANDOM_SEED)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=EVAL_DIR / "xai_explanations.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = gs.get_config(args.dataset)
    device = torch.device(args.device)
    graph_dir = graph_dir_for(cfg, args.data_dir, args.partition, args.dirichlet_alpha)
    if not graph_dir.exists():
        raise FileNotFoundError(
            f"Graph dir not found: {graph_dir}. Build graphs with graph/graph_builder.py first."
        )

    feat_names = list(cfg.flow_feature_cols)
    idx_to_attack = {v: k for k, v in gs.ATTACK_TYPE_INDEX.items()}

    print(f"xAI / GNNExplainer on {cfg.name} Org {args.org} [{args.partition}]")
    print(f"  graphs: {graph_dir}  device: {args.device}  seed: {args.seed}")

    data = load_org_graph(graph_dir, args.org).to(device)
    ip_index = load_ip_index(graph_dir, args.org)

    # 1. train the production R-GAT
    print("\n  --- training R-GAT (gat backbone) ---")
    start = time.time()
    model = train_rgat(data, args, device)
    train_secs = round(time.time() - start, 1)

    # 2. select target nodes from the UNMODIFIED model (true confidence)
    print("\n  --- selecting flagged malicious flows ---")
    targets, pred_out = select_target_nodes(model, data, args.conf_threshold, args.num_nodes)
    probs = pred_out["probs"].detach().cpu()
    if len(targets) < args.num_nodes:
        print(
            f"  [warn] only {len(targets)} qualifying nodes on Org {args.org} "
            f"(wanted {args.num_nodes}); explaining what we have. "
            f"Try a different --org (B/C are near-solved)."
        )

    # 3. explain each node (GNNExplainer primary; saliency/occlusion fallback)
    print("\n  --- explaining ---")
    wrapper = DictForward(model, data.node_types, data.edge_types).to(device)
    wrapper.eval()
    _disable_self_loops(model)  # attribution pass only (see module docstring)
    explainer = Explainer(
        model=wrapper,
        algorithm=GNNExplainer(epochs=args.explainer_epochs),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="multiclass_classification",
            task_level="node",
            return_type="raw",
        ),
    )

    records = []
    for flow_idx, mask_source in targets:
        conf = float(probs[flow_idx, 1])
        attack_code = int(data["flow_session"].attack_type[flow_idx])
        attack_label = idx_to_attack.get(attack_code, str(attack_code))
        ip_idx, ip_str = source_ip_of(data, flow_idx, ip_index)
        method = "gnnexplainer"
        try:
            top3_feat, top3_edges = explain_gnnexplainer(explainer, data, flow_idx, feat_names)
        except Exception as exc:  # noqa: BLE001 — explainer must never block the deliverable
            method = "saliency_occlusion"
            print(f"    node {flow_idx}: GNNExplainer failed ({type(exc).__name__}: {exc}); using fallback")
            top3_feat, top3_edges = explain_saliency(wrapper, data, flow_idx, feat_names, conf)

        rec = {
            "node_id": int(flow_idx),
            "node_type": "flow_session",
            "mask_source": mask_source,
            "attack_label": attack_label,
            "true_label": int(data["flow_session"].y[flow_idx]),
            "pred": 1,
            "confidence": round(conf, 6),
            "source_ip": ip_str,
            "source_ip_node": ip_idx,
            "top3_features": top3_feat,
            "top3_edges": _format_edges(top3_edges, ip_index),
            "method": method,
        }
        records.append(rec)
        feats = ", ".join(f["name"] for f in top3_feat)
        print(f"    node {flow_idx} [{attack_label}] conf={conf:.3f} via {method} | top feats: {feats}")

    # 4. write artifact (M1 structured_alerts.py consumes this)
    results = {
        "experiment": "gnnexplainer_xai",
        "role": "explainability",
        "note": (
            "GNNExplainer on flow_session nodes flagged malicious by the production "
            "R-GAT (FedShieldRGAT backbone=gat). Per node: top-3 NetFlow feature "
            "importances + top-3 edge masks + resolved source IP. Self-loops on "
            "same-type GAT convs are disabled for the attribution pass only; reported "
            "confidence is from the unmodified model. Fallback (saliency + edge "
            "occlusion) is used per-node only if the hetero GNNExplainer path raises."
        ),
        "dataset": cfg.name,
        "org": args.org,
        "partition_mode": args.partition,
        "model": "FedShieldRGAT (backbone=gat, R-GAT) — local specialist",
        "xai_method": "GNNExplainer (torch_geometric.explain)",
        "hyperparams": {
            "epochs": args.epochs,
            "patience": args.patience,
            "hidden": args.hidden,
            "heads": args.heads,
            "dropout": args.dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "conf_threshold": args.conf_threshold,
            "explainer_epochs": args.explainer_epochs,
            "seed": args.seed,
            "device": args.device,
            "train_seconds": train_secs,
        },
        "num_flagged_nodes": len(records),
        "node_explanations": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out}  ({len(records)} node explanations)")


if __name__ == "__main__":
    main()
