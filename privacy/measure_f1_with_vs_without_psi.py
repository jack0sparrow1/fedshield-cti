"""
measure_f1_with_vs_without_psi.py — PSI uplift, measured correctly.

The previous design trained BOTH arms on the org's own graph (PSI only selected
node ids that were re-sliced from the SAME org), so ΔF1 was structurally ~0. This
rewrite makes PSI actually change the training signal, two ways:

  --mode corroboration   (default, privacy-faithful, what the Flower client uses)
      Append a {0,1} `corroborated_by_peer` feature to the org's `ip` nodes for IPs
      that a peer org also has (real-IP PSI via M1's sidecar). The GNN propagates
      this to the flows those IPs generate. ONLY set-membership crosses orgs — the
      one bit PSI already reveals. WITHOUT-PSI = same graph, flag all-zero.

  --mode payload         (offline ablation / upper bound; NOT used in live FL)
      For each shared IP, splice the peer org's incident flows (features + labels +
      edges) into the local TRAIN set. Genuinely more data → upper-bound uplift, at
      the cost of sending raw features/labels across orgs.

Both arms: same architecture (M2's FedShieldRGAT) + same training (train_one_round),
full graph with masks preserved, F1 reported on the held-out test_mask. The only
difference between arms is the PSI augmentation, so ΔF1 isolates PSI's effect.

Usage
-----
    python -m privacy.measure_f1_with_vs_without_psi                       # corroboration, full graph
    python -m privacy.measure_f1_with_vs_without_psi --max-flow-nodes 5000 # fast iteration
    python -m privacy.measure_f1_with_vs_without_psi --mode payload        # upper-bound ablation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set

import torch

from model.model import FedShieldRGAT
from model.local_train import train_one_round, evaluate_one_org
from privacy.psi import BLOOM_PARAMS, ROUND_SALT, compute_intersection, hash_nodes
from privacy.real_identity import (
    DEFAULT_DATASET,
    apply_corroboration_flag,
    corroborated_count,
    load_ip_index,
    psi_node_ids,
    resolve_graph_dir,
    shared_ips_from_node_ids,
)

ORGS = ("A", "B", "C")
SEED = 42


# ---------------------------------------------------------------------------
# Loading / PSI
# ---------------------------------------------------------------------------

def load_org_graph(org_id: str, graph_dir: Path):
    path = graph_dir / f"org_{org_id.lower()}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    data = torch.load(path, weights_only=False)
    # MITRE nodes are edge-less aux with non-tensor list attrs (technique_id/name)
    # that break HeteroData.subgraph and contribute nothing to flow logits — drop
    # them, mirroring M1's eval/m1_cyber/baseline_eval.load_org_graph.
    if "mitre_technique" in data.node_types:
        del data["mitre_technique"]
    return data


def shared_ips_for_org(org_id: str, ip_ids: Dict[str, List[str]]) -> Set[str]:
    """Real IPs of `org_id` corroborated by at least one peer (Bloom-filter PSI)."""
    local = ip_ids[org_id]
    shared_node_ids: Set[str] = set()
    for peer in ORGS:
        if peer == org_id:
            continue
        peer_bloom = hash_nodes(ip_ids[peer], params=BLOOM_PARAMS, salt=ROUND_SALT)
        shared_node_ids |= compute_intersection(local, peer_bloom, params=BLOOM_PARAMS, salt=ROUND_SALT)
    return shared_ips_from_node_ids(shared_node_ids)


def cap_graph(data, max_flow_nodes: int):
    """Down-sample flow_session nodes (seeded) for fast iteration, keeping all
    ip/service/mitre nodes. Masks/labels/edges are sliced + relabeled by PyG, so
    the held-out test_mask survives. Applied identically to both arms."""
    n_flow = int(data["flow_session"].x.shape[0])
    if max_flow_nodes is None or max_flow_nodes >= n_flow:
        return data
    g = torch.Generator().manual_seed(SEED)
    keep = torch.randperm(n_flow, generator=g)[:max_flow_nodes].sort().values
    subset = {nt: torch.arange(data[nt].x.shape[0]) for nt in data.node_types if "x" in data[nt]}
    subset["flow_session"] = keep
    return data.subgraph(subset)


# ---------------------------------------------------------------------------
# Payload merge (offline ablation)
# ---------------------------------------------------------------------------

# IPs that are not real cross-org indicators (null route / broadcast); they
# generate huge flow counts and would flood the payload merge.
DEGENERATE_IPS = {"0.0.0.0", "255.255.255.255"}


def payload_augment(org_id: str, data, all_graphs: Dict[str, "object"], graph_dir: Path,
                    max_per_ip: int = 25, total_budget: int = 20000):
    """Append peer flows incident to shared IPs into the local TRAIN set (UPPER BOUND).

    For each shared IP, find the flows that IP *generates* in each peer graph and
    add them as new flow_session nodes (features + labels) with train_mask=True
    (val/test=False), wired via `generates` / `rev_generates` to the local ip node.
    Bounded by `max_per_ip` peer flows per shared IP and `total_budget` overall, and
    degenerate hub IPs are skipped, so the merge is a sane upper bound rather than a
    distribution-flooding dump. Returns (augmented graph, n flows added)."""
    local_ipidx = {ip: i for i, ip in enumerate(load_ip_index(org_id, graph_dir=graph_dir))}

    fs = data["flow_session"]
    base_x, base_y = fs.x, fs.y
    feat_dim = base_x.shape[1]
    add_x, add_y, add_srcip, add_dstflow = [], [], [], []
    next_flow = int(base_x.shape[0])
    total = 0

    for peer in ORGS:
        if peer == org_id or total >= total_budget:
            continue
        pg = all_graphs[peer]
        peer_local = {ip: i for i, ip in enumerate(load_ip_index(peer, graph_dir=graph_dir))}
        shared = (set(local_ipidx) & set(peer_local)) - DEGENERATE_IPS
        if not shared or ("ip", "generates", "flow_session") not in pg.edge_index_dict:
            continue
        gen = pg["ip", "generates", "flow_session"].edge_index  # [2, E]
        peer_fx, peer_fy = pg["flow_session"].x, pg["flow_session"].y
        if peer_fx.shape[1] != feat_dim:
            continue  # schema mismatch guard
        # group peer flows by source ip index
        by_src: Dict[int, List[int]] = {}
        for s, d in zip(gen[0].tolist(), gen[1].tolist()):
            by_src.setdefault(s, []).append(d)
        for ip in shared:
            if total >= total_budget:
                break
            a_idx = local_ipidx[ip]
            for d in by_src.get(peer_local[ip], [])[:max_per_ip]:
                add_x.append(peer_fx[d]); add_y.append(int(peer_fy[d]))
                add_srcip.append(a_idx); add_dstflow.append(next_flow)
                next_flow += 1; total += 1
                if total >= total_budget:
                    break

    if not add_x:
        return data, 0

    new_x = torch.stack(add_x, dim=0)
    new_y = torch.tensor(add_y, dtype=base_y.dtype)
    fs.x = torch.cat([base_x, new_x], dim=0)
    fs.y = torch.cat([base_y, new_y], dim=0)
    # New flows are train-only extra supervision; never evaluated.
    n_added = new_x.shape[0]
    for name, val in (("train_mask", True), ("val_mask", False), ("test_mask", False)):
        m = getattr(fs, name, None)
        if m is not None:
            setattr(fs, name, torch.cat([m, torch.full((n_added,), val, dtype=m.dtype)]))

    et = ("ip", "generates", "flow_session")
    extra = torch.tensor([add_srcip, add_dstflow], dtype=torch.long)
    data[et].edge_index = torch.cat([data[et].edge_index, extra], dim=1)
    ret = ("flow_session", "rev_generates", "ip")
    if ret in data.edge_index_dict:
        data[ret].edge_index = torch.cat([data[ret].edge_index, extra.flip(0)], dim=1)
    return data, n_added


# ---------------------------------------------------------------------------
# Train + eval one arm
# ---------------------------------------------------------------------------

def train_and_eval(data, epochs: int, mu: float) -> Dict[str, float]:
    torch.manual_seed(SEED)
    model = FedShieldRGAT()
    with torch.no_grad():
        model(data)  # lazy-init layers to the (possibly +1) input dims
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
    train_one_round(model=model, data=data, optimizer=optimizer, epochs=epochs, mu=mu)
    test = evaluate_one_org(model, data)  # scores test_mask
    return {"f1": test["f1"], "loss": test["loss"], "auc_roc": test["auc_roc"]}


def measure(mode: str, epochs: int, mu: float, max_flow_nodes, graph_dir: Path) -> Dict[str, dict]:
    print(f"\nLoading real org graphs from {graph_dir} ...")
    graphs = {o: load_org_graph(o, graph_dir) for o in ORGS}
    for o in ORGS:
        print(f"  Org {o}: {graphs[o]['flow_session'].x.shape[0]:,} flows, "
              f"{graphs[o]['ip'].x.shape[0]:,} ips")

    ip_ids = {o: psi_node_ids(None, o, graph_dir=graph_dir) for o in ORGS}
    results: Dict[str, dict] = {}

    for o in ORGS:
        shared = shared_ips_for_org(o, ip_ids)
        print(f"\nOrg {o}: {len(shared)} corroborated IPs (PSI with peers)")

        # WITHOUT PSI
        base = cap_graph(load_org_graph(o, graph_dir), max_flow_nodes)
        apply_corroboration_flag(base, set(), o, graph_dir=graph_dir)
        m_without = train_and_eval(base, epochs, mu)

        # WITH PSI
        withg = cap_graph(load_org_graph(o, graph_dir), max_flow_nodes)
        added = 0
        if mode == "payload":
            withg, added = payload_augment(o, withg, graphs, graph_dir)
            apply_corroboration_flag(withg, set(), o, graph_dir=graph_dir)  # keep dims equal
        else:
            apply_corroboration_flag(withg, shared, o, graph_dir=graph_dir)
        flagged = corroborated_count(withg)
        m_with = train_and_eval(withg, epochs, mu)

        uplift = round(m_with["f1"] - m_without["f1"], 4)
        print(f"  WITHOUT f1={m_without['f1']:.4f}  WITH f1={m_with['f1']:.4f}  "
              f"uplift={uplift:+.4f}  (flagged_ips={flagged} payload_flows={added})")
        results[f"org_{o.lower()}"] = {
            "mode": mode,
            "shared_ips": len(shared),
            "corroborated_ips_flagged": int(flagged),
            "payload_flows_added": int(added),
            "f1_without_psi": m_without["f1"],
            "f1_with_psi": m_with["f1"],
            "f1_uplift": uplift,
            "auc_without_psi": m_without["auc_roc"],
            "auc_with_psi": m_with["auc_roc"],
        }
    return results


def aggregate(results: Dict[str, dict]) -> Dict[str, float]:
    fw = [r["f1_without_psi"] for r in results.values()]
    fp = [r["f1_with_psi"] for r in results.values()]
    return {
        "f1_without_psi": round(sum(fw) / len(fw), 4),
        "f1_with_psi": round(sum(fp) / len(fp), 4),
        "psi_uplift": round(sum(fp) / len(fp) - sum(fw) / len(fw), 4),
    }


def save_results(results, summary, mode, max_flow_nodes, out_path: Path) -> None:
    existing = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    existing["f1_with_psi"] = summary["f1_with_psi"]
    existing["f1_without_psi"] = summary["f1_without_psi"]
    existing["psi_uplift"] = summary["psi_uplift"]
    existing["f1_per_org"] = results
    existing["f1_mode"] = mode
    existing["f1_model_is_real"] = True
    existing["f1_graph_is_real"] = True
    existing["f1_flow_nodes_capped_at"] = max_flow_nodes
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"\n  Saved → {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Measure F1 with vs without PSI")
    p.add_argument("--mode", choices=("corroboration", "payload"), default="corroboration")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--mu", type=float, default=0.0)
    p.add_argument("--max-flow-nodes", type=int, default=None,
                   help="Down-sample flows per org for fast iteration (full graph if omitted)")
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--graph-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("eval/m5_privacy/results/psi_results.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    graph_dir = resolve_graph_dir(args.dataset, args.graph_dir)
    results = measure(args.mode, args.epochs, args.mu, args.max_flow_nodes, graph_dir)
    summary = aggregate(results)
    print("\n" + "=" * 60)
    print(f"PSI uplift ({args.mode}): WITHOUT={summary['f1_without_psi']:.4f}  "
          f"WITH={summary['f1_with_psi']:.4f}  Δ={summary['psi_uplift']:+.4f}")
    print("=" * 60)
    save_results(results, summary, args.mode, args.max_flow_nodes, args.out)


if __name__ == "__main__":
    main()
