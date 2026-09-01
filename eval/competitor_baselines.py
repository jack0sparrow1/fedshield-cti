"""
eval/competitor_baselines.py -- competitor METHODS re-implemented on OUR data.

competitive-analysis/COMPARISON.md compares reported numbers on each paper's own
dataset, which is honest but not apples-to-apples: different data, different splits,
different task granularity. This script closes that gap by re-implementing each
competitor's *design* and running it under FedShield-CTI's identical org partition,
train/val/test masks, seeds, round budget and metric code -- so the resulting table is
a controlled comparison rather than a cross-dataset scalar juxtaposition.

These are RE-IMPLEMENTATIONS, not the authors' code. Each arm's docstring states
exactly which design elements were reproduced and which were not, and why. Where a
paper's construction does not scale to our graph (notably FedGAT-ID's dense all-pairs
flow-similarity adjacency) the deviation is documented in `deviations` in the output
JSON and must be reported alongside the numbers.

Arms
----
  fedshield      Ours. Imported verbatim from eval/ablation_study.py's `full` arm so
                 the "ours" row is literally the same code path as the ablation
                 reference -- no separately-tuned home-team configuration.
  fedgatsage     Al Tfaily et al., Sci. Reports 15:41264 (2025). Homogeneous IP-node
                 graph (flows as edges), Louvain communities + modularity-vitality
                 node feature, GAT node embeddings, flow embedding built from BOTH
                 endpoints as [h_src || h_dst || h_src*h_dst || |h_src-h_dst| || flow
                 features], performance-weighted aggregation w_k = a+(1-a)*norm(acc),
                 a = 0.2.
  fedgat_id      Alom et al., QPAIN 2025. Flow-as-node graph with cosine-similarity
                 edges (S_ij >= tau), min-max scaled features, GAT 8 heads x 64 ->
                 1 head x 128, dense 128->64->32->1, weighted BCE, drift-aware
                 aggregation w_k = 1/(1+KL(P_k||P_g)).
  fedgnnldp      Liu et al., Computers & Security 161:104757 (2026). GCN (2 layers,
                 hidden 16) over the graph with the multi-bit local-DP mechanism of
                 Sajadmanesh & Gatica-Perez (2021) applied to NODE FEATURES, FedAvg.
                 Swept over the paper's privacy budgets eps in {0.01, 0.1, 1, 2}.
  graphfedai     Anjum et al., Sci. Reports 15:28050 (2025). Pearson-correlation-
                 guided feature selection + session graph + federated GNN.
  fedavg_mlp     The standard non-graph FL-IDS reference (appears as a baseline in
                 FedGAT-ID Table II and throughout the FL-IDS literature).
  rf / gbdt      Classical per-org IDS references (RandomForest / gradient boosting),
                 trained per org without federation.

Examples:
  python eval/competitor_baselines.py --methods all --seeds 42,43,44
  python eval/competitor_baselines.py --methods fedgatsage --seeds 42
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "graph"))
sys.path.insert(0, str(REPO_ROOT / "eval"))

import graph_schema as gs  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402
from torch_geometric.data import HeteroData  # noqa: F401,E402
from torch_geometric.nn import GATConv, GATv2Conv, GraphConv  # noqa: E402

from ablation_study import (  # noqa: E402
    ARMS, AblationModel, load_org_graph, metrics_from_arrays, prepare as ab_prepare,
    train_federated as ab_train_federated, _arrays, _pooled,
)

TARGET = "flow_session"


# ===========================================================================
# Shared federated driver (aggregation rule is the method-specific part)
# ===========================================================================

def _inv_freq_weight(blob) -> torch.Tensor:
    y = blob["y"][blob["train_mask"]].tolist()
    w = gs.class_weights(y)
    return torch.tensor([w.get(0, 1.0), w.get(1, 1.0)], dtype=torch.float32)


def _local_acc(model, blob) -> float:
    """Local validation accuracy -- FedGATSage's client-performance signal."""
    from sklearn.metrics import accuracy_score
    yt, yp, _ = _arrays(model, blob, "val_mask")
    return float(accuracy_score(yt, yp))


def _softmax_dist(model, blob) -> np.ndarray:
    """Mean softmax output over the val mask -- FedGAT-ID's drift signal P_k."""
    model.eval()
    with torch.no_grad():
        p = torch.softmax(model(blob), dim=1)[blob["val_mask"]]
    return p.mean(dim=0).cpu().numpy()


def _kl(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(p, 1e-12, None); q = np.clip(q, 1e-12, None)
    p = p / p.sum(); q = q / q.sum()
    return float((p * np.log(p / q)).sum())


def federated_run(blobs: Dict, make_model, args, aggregation: str, log,
                  mu: float = 0.0) -> Tuple[nn.Module, Dict]:
    """Round loop shared by every federated arm. `aggregation` selects the paper's
    own server rule: 'size' (FedAvg), 'performance' (FedGATSage eq. 4),
    'drift' (FedGAT-ID eq. 14-16)."""
    from sklearn.metrics import f1_score

    model = make_model(blobs["A"])
    with torch.no_grad():
        model(blobs["A"])
    gstate = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_n = {o: int(blobs[o]["train_mask"].sum()) for o in gs.ORG_IDS}
    total_n = sum(train_n.values())
    weights = {o: _inv_freq_weight(blobs[o]) for o in gs.ORG_IDS}

    best_f1, best_state, best_round = -1.0, None, 0
    agg_trace: List[Dict] = []

    for rnd in range(1, args.rounds + 1):
        client_states, client_acc, client_dist = {}, {}, {}
        for org in gs.ORG_IDS:
            model.load_state_dict(gstate)
            gparams = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
            crit = nn.CrossEntropyLoss(weight=weights[org])
            opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                                   weight_decay=args.weight_decay)
            model.train()
            for _ in range(args.local_epochs):
                opt.zero_grad()
                logits = model(blobs[org])
                loss = crit(logits[blobs[org]["train_mask"]],
                            blobs[org]["y"][blobs[org]["train_mask"]])
                if gparams is not None:
                    loss = loss + (mu / 2.0) * sum(
                        ((p - g) ** 2).sum() for p, g in zip(model.parameters(), gparams))
                loss.backward()
                opt.step()
            client_states[org] = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
            if aggregation == "performance":
                client_acc[org] = _local_acc(model, blobs[org])
            elif aggregation == "drift":
                client_dist[org] = _softmax_dist(model, blobs[org])

        # ---- server aggregation rule -------------------------------------------
        if aggregation == "size":                      # standard FedAvg
            coef = {o: train_n[o] / total_n for o in gs.ORG_IDS}
        elif aggregation == "performance":             # FedGATSage eq. (4), alpha=0.2
            a_min, a_max = min(client_acc.values()), max(client_acc.values())
            span = (a_max - a_min) or 1.0
            raw = {o: args.fedgatsage_alpha + (1 - args.fedgatsage_alpha) *
                   ((client_acc[o] - a_min) / span) for o in gs.ORG_IDS}
            s = sum(raw.values())
            coef = {o: raw[o] / s for o in gs.ORG_IDS}
        elif aggregation == "drift":                   # FedGAT-ID eq. (14)-(16)
            model.load_state_dict(gstate)
            p_g = _softmax_dist(model, blobs["A"])     # global model's distribution
            raw = {o: 1.0 / (1.0 + _kl(client_dist[o], p_g)) for o in gs.ORG_IDS}
            s = sum(raw.values())
            coef = {o: raw[o] / s for o in gs.ORG_IDS}
        else:
            raise ValueError(f"unknown aggregation {aggregation!r}")
        agg_trace.append({o: round(coef[o], 4) for o in gs.ORG_IDS})

        new_state = {}
        for k, ref in gstate.items():
            if ref.is_floating_point():
                acc = torch.zeros_like(ref, dtype=torch.float64)
                for org in gs.ORG_IDS:
                    acc += coef[org] * client_states[org][k].to(torch.float64)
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
                   "params": sum(p.numel() for p in model.parameters()),
                   "final_agg_coefficients": agg_trace[-1] if agg_trace else None}


# ===========================================================================
# FedGATSage (Al Tfaily et al., Sci. Reports 15:41264, 2025)
# ===========================================================================

def _endpoints(graph_dir: Path, org: str, n_flow: int) -> Tuple[np.ndarray, np.ndarray]:
    """Recover (src_ip_idx, dst_ip_idx) per flow.

    Our HeteroData keeps only the src endpoint (`ip -generates-> flow_session`), but
    FedGATSage's flow embedding needs BOTH endpoints. The partition CSV rows are in
    the same order as flow_session nodes (graph_builder iterates the same frame) and
    org_*.ip_index.json maps ip.x row i -> IP string, so both endpoints are exactly
    recoverable rather than approximated."""
    import pandas as pd

    idx = json.loads((graph_dir / f"org_{org.lower()}.ip_index.json").read_text(encoding="utf-8"))
    ip_to_row = {ip: i for i, ip in enumerate(idx["ip_address"])}
    csv = Path(idx["source_csv"])
    if not csv.exists():  # fall back to the repo-relative partition path
        csv = REPO_ROOT / "data" / "partitions" / graph_dir.name / f"org_{org.lower()}.csv"
    df = pd.read_csv(csv, usecols=["IPV4_SRC_ADDR", "IPV4_DST_ADDR"])
    if len(df) != n_flow:
        raise RuntimeError(
            f"org {org}: CSV rows {len(df)} != flow_session nodes {n_flow}; "
            "endpoint recovery would be misaligned -- refusing to guess.")
    src = df["IPV4_SRC_ADDR"].map(ip_to_row).to_numpy()
    dst = df["IPV4_DST_ADDR"].map(ip_to_row).to_numpy()
    if np.isnan(src).any() or np.isnan(dst).any():
        raise RuntimeError(f"org {org}: unmapped IP addresses in endpoint recovery")
    return src.astype(np.int64), dst.astype(np.int64)


def _louvain_features(ip_edge_index: np.ndarray, n_ip: int, seed: int) -> np.ndarray:
    """Louvain communities + per-node modularity vitality + PageRank + degree
    centrality -- FedGATSage Algorithm 1 steps 1-2 ("ExtractNodeFeatures" +
    "ComputeModularityVitality"). Modularity vitality is Q(G) - Q(G \\ {v})."""
    import networkx as nx
    from networkx.algorithms.community import louvain_communities, modularity

    G = nx.Graph()
    G.add_nodes_from(range(n_ip))
    G.add_edges_from(zip(ip_edge_index[0].tolist(), ip_edge_index[1].tolist()))
    G.remove_edges_from(nx.selfloop_edges(G))

    comms = louvain_communities(G, seed=seed)
    q_full = modularity(G, comms)
    node_comm = {v: ci for ci, c in enumerate(comms) for v in c}

    pr = nx.pagerank(G) if G.number_of_edges() else {v: 1.0 / n_ip for v in G}
    deg = nx.degree_centrality(G)

    # Modularity vitality: recomputing modularity from scratch per node is O(V*E);
    # at |V| ~ 1.3k that is cheap and exact, so no approximation is used.
    vitality = np.zeros(n_ip, dtype=np.float32)
    for v in range(n_ip):
        if G.degree(v) == 0:
            continue
        H = G.copy()
        H.remove_node(v)
        sub = [c - {v} for c in comms]
        sub = [c for c in sub if c]
        vitality[v] = q_full - (modularity(H, sub) if H.number_of_edges() else 0.0)

    feats = np.stack([
        np.array([pr.get(v, 0.0) for v in range(n_ip)], dtype=np.float32),
        np.array([deg.get(v, 0.0) for v in range(n_ip)], dtype=np.float32),
        vitality,
        np.array([node_comm.get(v, -1) for v in range(n_ip)], dtype=np.float32),
    ], axis=1)
    return feats


class FedGATSageNet(nn.Module):
    """Client-side GAT over the IP graph + FedGATSage's flow-embedding construction.

    Reproduced: IP-node/flow-edge graph, Louvain + modularity-vitality features, GAT
    node embeddings, flow embedding = [h_src || h_dst || h_src*h_dst || |h_src-h_dst|
    || traffic features], performance-weighted server aggregation.

    NOT reproduced (stated in `deviations`): the three specialised Temporal/Content/
    Behavioural GAT variants with Random-Forest fusion, and the server-side GraphSAGE
    overlay graph. Both are multi-class attack-typing machinery -- the variants are
    selected per attack category and fused by predicted class -- and neither changes
    the binary benign/attack decision this table measures. The community abstraction
    itself IS reproduced, because it is the privacy mechanism we compare against."""

    def __init__(self, n_ip_feat: int, n_flow_feat: int, hidden: int = 64, heads: int = 4,
                 dropout: float = 0.3):
        super().__init__()
        self.gat1 = GATv2Conv(n_ip_feat, hidden // heads, heads=heads, dropout=dropout)
        self.gat2 = GATv2Conv(hidden, hidden, heads=1, concat=False, dropout=dropout)
        emb = 4 * hidden + n_flow_feat  # concat || hadamard || absdiff || raw flow feats
        self.head = nn.Sequential(
            nn.Linear(emb, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 2),
        )

    def forward(self, blob):
        h = F.elu(self.gat1(blob["ip_x"], blob["ip_edge_index"]))
        h = F.elu(self.gat2(h, blob["ip_edge_index"]))
        hs, hd = h[blob["src"]], h[blob["dst"]]
        z = torch.cat([hs, hd, hs * hd, (hs - hd).abs(), blob["flow_x"]], dim=1)
        return self.head(z)


def prep_fedgatsage(data, graph_dir: Path, org: str, seed: int) -> Dict:
    fs = data[TARGET]
    n_flow = fs.x.shape[0]
    src, dst = _endpoints(graph_dir, org, n_flow)
    ip_ei = data["ip", "communicates_with", "ip"].edge_index.numpy()
    n_ip = data["ip"].x.shape[0]
    extra = _louvain_features(ip_ei, n_ip, seed)
    ip_x = torch.cat([data["ip"].x.float(), torch.from_numpy(extra)], dim=1)
    # undirected IP graph (their communities are undirected)
    ei = torch.from_numpy(np.concatenate([ip_ei, ip_ei[::-1]], axis=1).copy())
    return {
        "ip_x": ip_x, "ip_edge_index": ei,
        "src": torch.from_numpy(src), "dst": torch.from_numpy(dst),
        "flow_x": fs.x.float(),
        "y": fs.y, "train_mask": fs.train_mask, "val_mask": fs.val_mask,
        "test_mask": fs.test_mask, "n_flow": n_flow,
    }


# ===========================================================================
# FedGAT-ID (Alom et al., QPAIN 2025)
# ===========================================================================

def _knn_cosine_graph(x: torch.Tensor, tau: float, k: int, chunk: int = 256) -> torch.Tensor:
    """Edges between flows with cosine similarity >= tau, capped at the k most similar
    neighbours per flow.

    FedGAT-ID builds the FULL N x N cosine adjacency (their eq. 3/6). At our scale
    N = 275k that is 7.6e10 pairs and cannot be materialised, so we compute exact
    cosine similarity in chunks and keep each node's top-k neighbours above tau. This
    is an exact top-k of their similarity function under a degree cap -- a scalability
    deviation, recorded in `deviations`, not a change to the similarity criterion."""
    xn = F.normalize(x, p=2, dim=1)
    n = xn.shape[0]
    rows, cols = [], []
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        sim = xn[start:stop] @ xn.T                     # [chunk, N]
        sim[torch.arange(stop - start), torch.arange(start, stop)] = -1.0  # drop self
        vals, idx = torch.topk(sim, k=k, dim=1)
        keep = vals >= tau
        r = (torch.arange(start, stop).unsqueeze(1).expand_as(idx))[keep]
        rows.append(r)
        cols.append(idx[keep])
    ei = torch.stack([torch.cat(rows), torch.cat(cols)])
    return torch.cat([ei, ei.flip(0)], dim=1)           # undirected


class FedGATIDNet(nn.Module):
    """FedGAT-ID local client model, Table I of the paper: GAT layer 1 (8 heads x 64
    units, LeakyReLU), GAT layer 2 (1 head, 128 units), then dense 128->64->32->out.

    Reproduced: the architecture, the flow-similarity graph, the inverse-frequency
    weighted loss, and the drift-aware (KL-divergence) server aggregation.
    Deviation: their final layer is a 1-unit sigmoid with BCE; we emit 2 logits with
    weighted cross-entropy so the loss, the class weighting and the metric code are
    identical to every other arm in this table. These are equivalent parameterisations
    of binary classification and the change favours neither side."""

    def __init__(self, in_dim: int, heads: int = 8, h1: int = 64, h2: int = 128,
                 dropout: float = 0.3):
        super().__init__()
        self.gat1 = GATConv(in_dim, h1, heads=heads, dropout=dropout,
                            negative_slope=0.2)
        self.gat2 = GATConv(h1 * heads, h2, heads=1, concat=False, dropout=dropout,
                            negative_slope=0.2)
        self.head = nn.Sequential(
            nn.Linear(h2, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, blob):
        h = F.leaky_relu(self.gat1(blob["x"], blob["edge_index"]), 0.2)
        h = F.leaky_relu(self.gat2(h, blob["edge_index"]), 0.2)
        return self.head(h)


def _minmax(x: torch.Tensor) -> torch.Tensor:
    """FedGAT-ID eq. (2): min-max scale every feature to [0, 1]."""
    lo = x.min(dim=0, keepdim=True).values
    hi = x.max(dim=0, keepdim=True).values
    return (x - lo) / (hi - lo).clamp(min=1e-8)


def prep_fedgat_id(data, args, org: str, cache_dir: Path) -> Dict:
    fs = data[TARGET]
    x = _minmax(fs.x.float())
    cache = cache_dir / f"fedgatid_knn_{org}_tau{args.fedgatid_tau}_k{args.fedgatid_k}.pt"
    if cache.exists():
        ei = torch.load(cache, weights_only=True)
    else:
        t0 = time.time()
        ei = _knn_cosine_graph(x, args.fedgatid_tau, args.fedgatid_k)
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ei, cache)
        print(f"      built kNN graph org {org}: {ei.shape[1]} directed edges "
              f"({time.time() - t0:.0f}s)", flush=True)
    return {"x": x, "edge_index": ei, "y": fs.y, "train_mask": fs.train_mask,
            "val_mask": fs.val_mask, "test_mask": fs.test_mask,
            "n_flow": x.shape[0], "n_edges": int(ei.shape[1])}


# ===========================================================================
# FedGNNLDP (Liu et al., Computers & Security 161:104757, 2026)
# ===========================================================================

def multibit_ldp(x: torch.Tensor, eps: float, generator: torch.Generator) -> torch.Tensor:
    """Multi-bit local-DP mechanism of Sajadmanesh & Gatica-Perez (2021), which is the
    mechanism FedGNNLDP cites and applies to node features.

    Features are assumed min-max scaled to [0,1]. Each node samples m of d dimensions,
    reports a single perturbed bit per sampled dimension, and the estimator rescales to
    stay unbiased. eps is the per-node privacy budget."""
    n, d = x.shape
    m = max(1, min(d, int(eps / 2.18)))
    eps_p = eps / m
    # sample which m dimensions each node reports
    sel = torch.zeros(n, d, dtype=torch.bool)
    idx = torch.rand(n, d, generator=generator).argsort(dim=1)[:, :m]
    sel.scatter_(1, idx, True)
    # P(t=1) = 1/(e^eps'+1) + x * (e^eps'-1)/(e^eps'+1)
    e = float(np.exp(eps_p))
    p1 = 1.0 / (e + 1.0) + x * ((e - 1.0) / (e + 1.0))
    t = torch.where(torch.rand(n, d, generator=generator) < p1,
                    torch.ones_like(x), -torch.ones_like(x))
    scale = (d * (e + 1.0)) / (2.0 * m * (e - 1.0))
    return torch.where(sel, scale * t, torch.zeros_like(x))


class GCNNet(nn.Module):
    """FedGNNLDP's model: a 2-layer GCN with hidden dimension 16 (their Section 4.1),
    cross-entropy loss, Adam. GraphConv is used in place of GCNConv because our graph
    is bipartite across node types; the homogeneous collapse we feed it keeps a single
    untyped node set, so this is a standard GCN-style neighbour aggregation."""

    def __init__(self, in_dim: int, hidden: int = 16, dropout: float = 0.5):
        super().__init__()
        self.c1 = GraphConv(in_dim, hidden, aggr="add")
        self.c2 = GraphConv(hidden, hidden, aggr="add")
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 2)

    def forward(self, blob):
        h = F.relu(self.c1(blob["x"], blob["edge_index"]))
        h = self.drop(h)
        h = F.relu(self.c2(h, blob["edge_index"]))
        return self.out(h[: blob["n_flow"]])


def prep_fedgnnldp(data, eps: float, seed: int) -> Dict:
    """Homogeneous collapse (as in FedGNNLDP's single-node-type subgraphs) with the
    multi-bit LDP mechanism applied to node features before any training."""
    blob = ab_prepare(data, "homogeneous")
    g = torch.Generator().manual_seed(seed)
    x01 = _minmax(blob["x"])
    blob["x"] = multibit_ldp(x01, eps, g)
    return blob


# ===========================================================================
# GraphFedAI (Anjum et al., Sci. Reports 15:28050, 2025)
# ===========================================================================

def prep_graphfedai(data, args) -> Dict:
    """Pearson-correlation-guided feature selection (their stated pre-pass) over the
    session graph, then a federated GNN.

    NOT reproduced (stated in `deviations`): the temporal interpolation module and the
    gradient-compression module. Both target streaming IoT sessions with missing
    time-slices; our split is static, so there is nothing for interpolation to restore.
    Their own ablation attributes 3.8 accuracy points to interpolation and 1.6 to
    compression, so this arm should be read as GraphFedAI's graph+FL core, not its full
    published system."""
    blob = ab_prepare(data, "typed")
    fx = blob["x_dict"][TARGET]
    y = blob["y"].float()
    tr = blob["train_mask"]
    xs, ys = fx[tr], y[tr]
    xc = xs - xs.mean(0, keepdim=True)
    yc = ys - ys.mean()
    denom = (xc.norm(dim=0) * yc.norm()).clamp(min=1e-8)
    corr = ((xc * yc.unsqueeze(1)).sum(0) / denom).abs()
    k = max(4, int(round(args.graphfedai_keep * fx.shape[1])))
    keep = torch.topk(corr, k=k).indices.sort().values
    blob["x_dict"] = dict(blob["x_dict"])
    blob["x_dict"][TARGET] = fx[:, keep]
    blob["selected_features"] = keep.tolist()
    return blob


# ===========================================================================
# Classical per-org references
# ===========================================================================

def run_tree_baseline(kind: str, graph_dir: Path, seed: int, log) -> Dict:
    """RandomForest / gradient-boosting on flow features, trained per org WITHOUT
    federation -- the classical IDS reference. No graph, no weight sharing.

    Pooling convention matters here and is the one place these rows are NOT directly
    comparable to the federated rows, so both conventions are computed:

      * `pooled_test` (own-org routing) concatenates each org's model scored on its OWN
        test set. This is the realistic single-site deployment, but it hands the baseline
        an oracle every federated arm is denied: the right specialist for every flow.
      * `pooled_test_crossorg` (mean-local) scores each org's model on the FULL pooled
        test set and averages -- the same convention `eval/ablation_study.py` uses for its
        `no_federation` arm, and the apples-to-apples number against a single global model.

    The gap between the two IS the cross-org generalisation the baseline cannot do.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

    # One pass to fit, keeping only the fitted estimators; the X matrices for scoring are
    # re-read per org afterwards so at most one graph is resident at a time (16 GB box).
    clfs, test_sets = {}, {}
    for org in gs.ORG_IDS:
        data = load_org_graph(graph_dir, org)
        fs = data[TARGET]
        X = fs.x.numpy(); y = fs.y.numpy()
        tr, te = fs.train_mask.numpy(), fs.test_mask.numpy()
        if kind == "rf":
            clf = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                         n_jobs=-1, random_state=seed)
        else:
            clf = HistGradientBoostingClassifier(max_iter=150, random_state=seed,
                                                 class_weight="balanced")
        t0 = time.time()
        clf.fit(X[tr], y[tr])
        clfs[org] = clf
        test_sets[org] = (X[te].copy(), y[te].copy())
        log(f"      org {org}: fitted ({time.time() - t0:.0f}s)")
        del data, X, y

    def _score(clf, X, y):
        prob = clf.predict_proba(X)[:, 1]
        return y, (prob >= 0.5).astype(int), prob

    # own-org routing
    per_org, parts = {}, {"y": [], "p": [], "s": []}
    for org in gs.ORG_IDS:
        yt, yp, ys = _score(clfs[org], *test_sets[org])
        per_org[org] = metrics_from_arrays(yt, yp, ys)
        log(f"      org {org}: f1={per_org[org]['f1']:.4f}")
        parts["y"].append(yt); parts["p"].append(yp); parts["s"].append(ys)
    pooled = metrics_from_arrays(*(np.concatenate(parts[k]) for k in ("y", "p", "s")))

    # mean-local: every org's model against the union of all three test sets
    cross_each = {}
    for org in gs.ORG_IDS:
        yy, pp, ss = [], [], []
        for other in gs.ORG_IDS:
            yt, yp, ys = _score(clfs[org], *test_sets[other])
            yy.append(yt); pp.append(yp); ss.append(ys)
        cross_each[org] = metrics_from_arrays(*(np.concatenate(v) for v in (yy, pp, ss)))
    cross = {k: (float(np.mean([cross_each[o][k] for o in gs.ORG_IDS]))
                 if isinstance(cross_each["A"][k], (int, float)) else None)
             for k in cross_each["A"] if k != "confusion_matrix"}
    log(f"      cross-org (mean-local) pooled f1={cross['f1']:.4f} "
        f"vs own-org routed {pooled['f1']:.4f}")

    return {"per_org_test": per_org, "pooled_test": pooled,
            "pooled_test_crossorg": cross,
            "pooled_f1_crossorg": round(cross["f1"], 4),
            "note": "per-org model, no federation (classical IDS reference); "
                    "pooled_test uses own-org routing, pooled_test_crossorg uses mean-local"}


# ===========================================================================
# Method dispatch
# ===========================================================================

def run_method(method: str, seed: int, graph_dir: Path, args, log) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    deviations: List[str] = []
    extra: Dict = {}

    if method in ("rf", "gbdt"):
        res = run_tree_baseline(method, graph_dir, seed, log)
        res.update({"method": method, "seed": seed, "seconds": round(time.time() - t0, 1),
                    "deviations": ["no federation: trained per org, as in the classical "
                                   "centralised-per-site IDS setting"]})
        res["pooled_f1"] = round(res["pooled_test"]["f1"], 4)
        res["macro_f1"] = round(float(np.mean([res["per_org_test"][o]["f1"]
                                               for o in gs.ORG_IDS])), 4)
        return res

    def prep_all(fn) -> Dict:
        """Load and prepare one org at a time, releasing each source graph immediately.
        Three 275k-node HeteroData objects plus three prepared blobs do not comfortably
        coexist on a 16 GB box, and this stage is memory-bound rather than CPU-bound."""
        out = {}
        for o in gs.ORG_IDS:
            g = load_org_graph(graph_dir, o)
            out[o] = fn(g, o)
            del g
        return out

    if method == "fedshield":
        cfg = ARMS["full"]
        blobs = prep_all(lambda g, o: ab_prepare(g, cfg["structure"]))
        model, info = ab_train_federated(blobs, cfg, args, log)

    elif method == "fedgatsage":
        blobs = prep_all(lambda g, o: prep_fedgatsage(g, graph_dir, o, seed))
        n_ip_f = blobs["A"]["ip_x"].shape[1]
        n_fl_f = blobs["A"]["flow_x"].shape[1]
        model, info = federated_run(
            blobs, lambda b: FedGATSageNet(n_ip_f, n_fl_f, dropout=args.dropout),
            args, "performance", log)
        deviations += [
            "three specialised Temporal/Content/Behavioural GAT variants + Random-Forest "
            "fusion not reproduced: they are per-attack-category machinery for multi-class "
            "typing and do not change the binary decision measured here",
            "server-side GraphSAGE overlay over community nodes not reproduced; the "
            "community abstraction (Louvain + modularity vitality) and the performance-"
            "weighted aggregation ARE reproduced",
        ]

    elif method == "fedgat_id":
        cache = REPO_ROOT / "results" / "cache"
        blobs = prep_all(lambda g, o: prep_fedgat_id(g, args, o, cache))
        in_dim = blobs["A"]["x"].shape[1]
        extra["knn_edges"] = {o: blobs[o]["n_edges"] for o in gs.ORG_IDS}
        model, info = federated_run(
            blobs, lambda b: FedGATIDNet(in_dim, heads=args.fedgatid_heads,
                                         dropout=args.dropout),
            args, "drift", log)
        deviations += [
            f"dense all-pairs cosine adjacency (their eq. 3/6) is 7.6e10 pairs at our "
            f"N=275k and cannot be materialised; we keep the exact top-{args.fedgatid_k} "
            f"neighbours per flow above their tau={args.fedgatid_tau}",
            "1-unit sigmoid + BCE replaced by 2-logit weighted cross-entropy so loss, "
            "class weighting and metric code match every other arm",
        ]

    elif method.startswith("fedgnnldp"):
        eps = float(method.split("@")[1]) if "@" in method else args.ldp_eps
        blobs = prep_all(lambda g, o: prep_fedgnnldp(g, eps, seed))
        in_dim = blobs["A"]["x"].shape[1]
        extra["ldp_epsilon"] = eps
        model, info = federated_run(
            blobs, lambda b: GCNNet(in_dim, dropout=args.dropout), args, "size", log)
        deviations += [
            "their reported experiments are node classification / link prediction on "
            "Cora / CiteSeer / PubMed / Ciao; we transplant the MECHANISM (multi-bit LDP "
            "on node features + FedAvg GCN) onto our IDS task, which is the only way to "
            "price their privacy choice against ours on identical data",
        ]

    elif method == "graphfedai":
        blobs = prep_all(lambda g, o: prep_graphfedai(g, args))
        extra["selected_features"] = blobs["A"]["selected_features"]
        cfg = dict(ARMS["full"])
        model, info = federated_run(
            blobs, lambda b: AblationModel(b, "typed", "gat", 2, dropout=args.dropout),
            args, "size", log)
        deviations += [
            "temporal interpolation and gradient-compression modules not reproduced "
            "(they target streaming IoT sessions; our split is static). Their own "
            "ablation attributes 3.8 accuracy points to interpolation and 1.6 to "
            "compression, so this is GraphFedAI's graph+FL core, not its full system",
        ]

    elif method == "fedavg_mlp":
        blobs = prep_all(lambda g, o: ab_prepare(g, "mlp"))
        model, info = federated_run(
            blobs, lambda b: AblationModel(b, "mlp", "gat", 2, dropout=args.dropout),
            args, "size", log)

    else:
        raise ValueError(f"unknown method {method!r}")

    per_org = {o: metrics_from_arrays(*_arrays(model, blobs[o], "test_mask"))
               for o in gs.ORG_IDS}
    pooled = metrics_from_arrays(*_pooled(model, blobs, "test_mask"))
    return {
        "method": method, "seed": seed, "per_org_test": per_org, "pooled_test": pooled,
        "pooled_f1": round(pooled["f1"], 4),
        "macro_f1": round(float(np.mean([per_org[o]["f1"] for o in gs.ORG_IDS])), 4),
        "train_info": info, "deviations": deviations, **extra,
        "seconds": round(time.time() - t0, 1),
    }


ALL_METHODS = ["fedshield", "fedgatsage", "fedgat_id", "fedgnnldp", "graphfedai",
               "fedavg_mlp", "rf", "gbdt"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Competitor methods re-implemented on our data")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition", default="attack_family", choices=("attack_family", "dirichlet"))
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    p.add_argument("--methods", default="all",
                   help=f"comma-separated from {ALL_METHODS}, 'all', or fedgnnldp@<eps>")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--local-epochs", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--fedgatsage-alpha", type=float, default=0.2, help="FedGATSage eq.(4) alpha")
    p.add_argument("--fedgatid-tau", type=float, default=0.85, help="FedGAT-ID cosine threshold")
    p.add_argument("--fedgatid-k", type=int, default=5, help="degree cap for the kNN rendering")
    p.add_argument("--fedgatid-heads", type=int, default=8)
    p.add_argument("--ldp-eps", type=float, default=1.0)
    p.add_argument("--graphfedai-keep", type=float, default=0.6,
                   help="fraction of features kept by Pearson selection")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "competitor_baselines.json")
    return p.parse_args()


def _aggregate(runs: List[Dict]) -> Dict:
    out: Dict[str, Dict] = {}
    for m in dict.fromkeys(r["method"] for r in runs):
        rs = [r for r in runs if r["method"] == m]
        def ms(fn):
            v = [fn(r) for r in rs if fn(r) is not None]
            return {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)} if v else None
        out[m] = {
            "n_seeds": len(rs),
            "pooled_f1": ms(lambda r: r["pooled_f1"]),
            "macro_f1": ms(lambda r: r["macro_f1"]),
            "pooled_balanced_accuracy": ms(lambda r: r["pooled_test"].get("balanced_accuracy")),
            "pooled_pr_auc": ms(lambda r: r["pooled_test"].get("pr_auc")),
            "pooled_auc_roc": ms(lambda r: r["pooled_test"].get("auc_roc")),
            "pooled_false_alarm_rate": ms(lambda r: r["pooled_test"].get("false_alarm_rate")),
            "pooled_recall": ms(lambda r: r["pooled_test"].get("recall")),
            "per_org_f1": {o: {"mean": round(float(np.mean([r["per_org_test"][o]["f1"] for r in rs])), 4),
                               "std": round(float(np.std([r["per_org_test"][o]["f1"] for r in rs])), 4)}
                           for o in gs.ORG_IDS},
            # non-federated rows only: mean-local pooling, the convention that matches a
            # single global model (see run_tree_baseline). None for every federated arm.
            "pooled_f1_crossorg": ms(lambda r: r.get("pooled_f1_crossorg")),
            "pooled_f1_seeds": [r["pooled_f1"] for r in rs],
            "params": rs[0].get("train_info", {}).get("params"),
            "seconds_mean": round(float(np.mean([r["seconds"] for r in rs])), 1),
            "deviations": rs[0].get("deviations", []),
        }
    if "fedshield" in out:
        ref = out["fedshield"]["pooled_f1"]["mean"]
        for m, rec in out.items():
            rec["delta_pooled_f1_vs_fedshield"] = round(rec["pooled_f1"]["mean"] - ref, 4)
    return out


def main() -> None:
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    methods = ALL_METHODS if args.methods == "all" else [m.strip() for m in args.methods.split(",")]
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

    log(f"Competitor re-implementations on {cfg_ds.name} [{args.partition}{suffix}]")
    log(f"  methods: {methods}")
    log(f"  seeds  : {seeds}   rounds {args.rounds} x local_epochs {args.local_epochs}")

    runs: List[Dict] = []
    for method in methods:
        for seed in seeds:
            log(f"\n  === {method} seed={seed} ===")
            try:
                rec = run_method(method, seed, graph_dir, args, log)
            except Exception as exc:  # keep the table alive if one arm fails
                log(f"    !! {method} seed {seed} FAILED: {type(exc).__name__}: {exc}")
                continue
            runs.append(rec)
            log(f"    pooled_f1={rec['pooled_f1']:.4f}  macro_f1={rec['macro_f1']:.4f}  "
                f"({rec['seconds']:.0f}s)")
            _write(args, cfg_ds, methods, seeds, runs)

    _write(args, cfg_ds, methods, seeds, runs)
    log(f"\nWrote {args.out}")


def _write(args, cfg_ds, methods, seeds, runs) -> None:
    payload = {
        "experiment": "competitor_methods_reimplemented_on_our_data",
        "note": ("Competitor DESIGNS re-implemented and run under FedShield-CTI's identical "
                 "org partition, masks, seeds, round budget and metric code. These are "
                 "re-implementations, not the authors' code; per-arm `deviations` list every "
                 "design element not reproduced and why. Cross-dataset numbers as reported by "
                 "each paper remain in competitive-analysis/COMPARISON.md section 3."),
        "dataset": cfg_ds.name,
        "partition_mode": args.partition,
        "reference_method": "fedshield",
        "hyperparams": {
            "rounds": args.rounds, "local_epochs": args.local_epochs, "lr": args.lr,
            "weight_decay": args.weight_decay, "dropout": args.dropout,
            "fedgatsage_alpha": args.fedgatsage_alpha,
            "fedgatid_tau": args.fedgatid_tau, "fedgatid_k": args.fedgatid_k,
            "fedgatid_heads": args.fedgatid_heads,
            "ldp_eps_default": args.ldp_eps, "graphfedai_keep": args.graphfedai_keep,
            "global_selection": "best pooled-val F1 (identical for every arm)",
        },
        "methods_run": methods, "seeds": seeds,
        "summary": _aggregate(runs), "runs": runs,
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
