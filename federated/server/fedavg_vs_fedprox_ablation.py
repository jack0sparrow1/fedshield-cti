"""
fedavg_vs_fedprox_ablation.py

Day 7, Task 1 — Run FedAvg ablation (FedAvg instead of FedProx).

KEY INSIGHT (verified against Flower's actual source): Flower's FedProx
strategy IS FedAvg's aggregation algorithm, plus a client-side proximal
penalty controlled by `proximal_mu`. The SERVER-side weight averaging
math is byte-for-byte identical between FedAvg and FedProx — FedProx's
aggregate_fit() literally calls FedAvg's aggregate_fit() internally.

  proximal_mu = 0.0   →  no penalty in train_one_round  →  FedAvg behaviour
  proximal_mu > 0.0   →  proximal penalty applied        →  FedProx behaviour

So this ablation does NOT need a second server strategy class. It reuses
M4's real `build_strategy()` / `FedShieldStrategy` and M2's real
`train_one_round()`, run twice with different `mu`, across the SAME
non-IID org partitions (so the only variable that changes is mu).

Why this matters for non-IID data: with mu=0 (FedAvg), client A's
locally-trained weights can drift far from the global average each round
(since org A's flow_session features have a different distribution from
B and C — confirmed non-IID per Jensen-Shannon distance in M1's
partition_stats). FedProx's proximal term pulls local updates back toward
the global model, which should reduce per-org variance and (often)
improve global F1 on non-IID partitions specifically.

Usage
-----
    python -m federated.server.fedavg_vs_fedprox_ablation --simulate --rounds 5
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Dict, List

import torch
from torch_geometric.data import HeteroData

from model.model import FedShieldRGAT
from model.local_train import train_one_round, ensure_initialized, FocalLoss
from model.training_monitor import LocalTrainingMonitor
from federated.server.server import build_strategy


# ---------------------------------------------------------------------------
# Synthetic non-IID org graphs
#
# Org A: heavily attack-skewed (mirrors real dos/scanning org from M1's
#        partitioner — high attack ratio)
# Org B: balanced
# Org C: heavily benign-skewed (mirrors xss/password/ransomware org)
#
# This deliberately creates label-distribution skew across orgs — the
# actual non-IID condition FedProx is designed to help with.
# ---------------------------------------------------------------------------

GRAPH_DIR = Path("data/graphs/NF-ToN-IoT-v2")


def load_org_graph(org_id: str, max_flow_nodes: int = None) -> HeteroData:
    """
    Load the real org graph saved by M1's graph_builder.py (via M2's Day 6 PR).

    If max_flow_nodes is set, truncates flow_session nodes (and their
    incident edges) to the first N — for fast local iteration on the real
    ~169K-node graphs. Remove the cap for final paper numbers.
    """
    path = GRAPH_DIR / f"org_{org_id.lower()}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Pull M2's PR branch first:\n"
            f"  git checkout origin/feature/m2-model -- data/graphs/NF-ToN-IoT-v2/"
        )
    data = torch.load(path, weights_only=False)

    if max_flow_nodes is not None and data["flow_session"].x.shape[0] > max_flow_nodes:
        keep = torch.arange(max_flow_nodes)
        old_to_new = {int(old): new for new, old in enumerate(keep.tolist())}

        new_data = HeteroData()
        new_data["ip"].x = data["ip"].x
        new_data["service"].x = data["service"].x
        new_data["mitre_technique"].x = data["mitre_technique"].x
        new_data["flow_session"].x = data["flow_session"].x[keep]
        new_data["flow_session"].y = data["flow_session"].y[keep]

        for edge_key in [
            ("ip", "communicates_with", "ip"),
            ("ip", "generates", "flow_session"),
            ("flow_session", "uses", "service"),
            ("flow_session", "maps_to", "mitre_technique"),
        ]:
            if edge_key not in data.edge_index_dict:
                continue
            edge_index = data.edge_index_dict[edge_key]
            src_type, _, dst_type = edge_key

            kept_src, kept_dst = [], []
            for src_idx, dst_idx in edge_index.t().tolist():
                if dst_type == "flow_session" and dst_idx not in old_to_new:
                    continue
                if src_type == "flow_session" and src_idx not in old_to_new:
                    continue
                new_src = old_to_new[src_idx] if src_type == "flow_session" else src_idx
                new_dst = old_to_new[dst_idx] if dst_type == "flow_session" else dst_idx
                kept_src.append(new_src)
                kept_dst.append(new_dst)

            new_data[edge_key].edge_index = (
                torch.tensor([kept_src, kept_dst], dtype=torch.long)
                if kept_src else torch.empty((2, 0), dtype=torch.long)
            )

        return new_data

    return data


# ---------------------------------------------------------------------------
# Aggregation — real averaging math, same as FedAvg/FedProx server-side
# ---------------------------------------------------------------------------

def fedavg_aggregate(client_state_dicts: List[Dict[str, torch.Tensor]],
                      client_num_examples: List[int]) -> Dict[str, torch.Tensor]:
    """
    Weighted average of client state_dicts by num_examples — this IS what
    Flower's FedAvg.aggregate_fit() does internally, and what FedProx's
    aggregate_fit() calls under the hood (verified against flwr source).
    """
    total_examples = sum(client_num_examples)
    keys = client_state_dicts[0].keys()

    averaged = {}
    for key in keys:
        weighted_sum = sum(
            sd[key].float() * (n / total_examples)
            for sd, n in zip(client_state_dicts, client_num_examples)
        )
        averaged[key] = weighted_sum

    return averaged


# ---------------------------------------------------------------------------
# One ablation run: N rounds, fixed mu
# ---------------------------------------------------------------------------

def run_federated_simulation(mu: float, num_rounds: int, strategy_label: str,
                              max_flow_nodes: int = None,
                              org_graphs: Dict[str, HeteroData] = None) -> Dict[str, list]:
    """
    Simulate `num_rounds` of federated training across orgs A, B, C with a
    fixed proximal_mu. Uses M4's real build_strategy() to get the same
    fit_metrics_aggregation_fn the real server would use, and M2's real
    train_one_round() for local training.

    org_graphs is loaded ONCE by the caller and passed in, so both the
    FedAvg and FedProx arms train on the exact same real data — only mu
    differs between runs.
    """
    print(f"\n{'='*68}")
    print(f"Simulation: {strategy_label} (proximal_mu={mu})")
    print(f"{'='*68}")

    # Real strategy object — confirms config matches the actual server
    strategy = build_strategy(proximal_mu=mu, min_clients=3)
    aggregation_fn = strategy.fit_metrics_aggregation_fn

    if org_graphs is None:
        org_graphs = {org_id: load_org_graph(org_id, max_flow_nodes=max_flow_nodes)
                      for org_id in ("A", "B", "C")}

    # Initialize one global model, shared starting point for both ablation arms
    torch.manual_seed(42)
    global_model = FedShieldRGAT()
    ensure_initialized(global_model, org_graphs["A"])
    global_state = {k: v.clone() for k, v in global_model.state_dict().items()}

    round_history = {"rounds": [], "global_f1": [], "per_org_f1": [], "per_org_variance": []}

    for round_num in range(1, num_rounds + 1):
        client_states = []
        client_num_examples = []
        client_metrics = []

        for org_id, data in org_graphs.items():
            # Each client starts from the current global weights
            model = FedShieldRGAT()
            ensure_initialized(model, data)
            model.load_state_dict(global_state)

            optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
            monitor = LocalTrainingMonitor(org=org_id, round_id=round_num)

            metrics = train_one_round(
                model=model, data=data, optimizer=optimizer,
                epochs=5, mu=mu, monitor=monitor,
            )

            client_states.append({k: v.clone() for k, v in model.state_dict().items()})
            client_num_examples.append(metrics["num_examples"])
            client_metrics.append((org_id, {"f1": metrics["f1"], "loss": metrics["loss"]}))

        # Aggregate — same weighted-average math as the real server
        global_state = fedavg_aggregate(client_states, client_num_examples)

        # Use M4's REAL aggregation_fn to compute global_f1 — exact same
        # function the actual Flower server would call
        agg_result = aggregation_fn(client_metrics)
        global_f1 = agg_result["global_f1"]

        per_org_f1 = {org_id: m["f1"] for org_id, m in client_metrics}
        variance = statistics.variance(per_org_f1.values()) if len(per_org_f1) > 1 else 0.0

        round_history["rounds"].append(round_num)
        round_history["global_f1"].append(global_f1)
        round_history["per_org_f1"].append(per_org_f1)
        round_history["per_org_variance"].append(variance)

        print(f"  Round {round_num}: global_f1={global_f1:.4f}  "
              f"per_org={[(k, round(v,4)) for k,v in per_org_f1.items()]}  "
              f"variance={variance:.6f}")

    return round_history


# ---------------------------------------------------------------------------
# Main ablation
# ---------------------------------------------------------------------------

def run_ablation(num_rounds: int, fedprox_mu: float, max_flow_nodes: int = None) -> Dict[str, dict]:
    print("\nLoading real org graphs once (shared across both FedAvg and FedProx arms,"
          " so only mu differs)...")
    org_graphs = {org_id: load_org_graph(org_id, max_flow_nodes=max_flow_nodes)
                  for org_id in ("A", "B", "C")}
    for org_id, g in org_graphs.items():
        n = g["flow_session"].x.shape[0]
        attack_pct = float(g["flow_session"].y.float().mean()) * 100
        print(f"  Org {org_id}: {n:,} flow_session nodes, {attack_pct:.1f}% attack")

    fedavg_history = run_federated_simulation(
        mu=0.0, num_rounds=num_rounds, strategy_label="FedAvg (mu=0)",
        org_graphs=org_graphs,
    )
    fedprox_history = run_federated_simulation(
        mu=fedprox_mu, num_rounds=num_rounds, strategy_label=f"FedProx (mu={fedprox_mu})",
        org_graphs=org_graphs,
    )

    return {"fedavg": fedavg_history, "fedprox": fedprox_history, "fedprox_mu": fedprox_mu}


def print_comparison(results: Dict[str, dict]) -> None:
    fedavg = results["fedavg"]
    fedprox = results["fedprox"]
    mu = results["fedprox_mu"]

    print(f"\n{'='*68}")
    print("FedAvg vs FedProx — Full Round History")
    print(f"{'='*68}")

    print(f"\n  {'Round':<7} {'FedAvg F1':>10} {'FedAvg Var':>11} "
          f"{'FedProx F1':>11} {'FedProx Var':>12}")
    print(f"  {'-'*7} {'-'*10} {'-'*11} {'-'*11} {'-'*12}")
    for i, round_num in enumerate(fedavg["rounds"]):
        print(f"  {round_num:<7} {fedavg['global_f1'][i]:>10.4f} {fedavg['per_org_variance'][i]:>11.6f} "
              f"{fedprox['global_f1'][i]:>11.4f} {fedprox['per_org_variance'][i]:>12.6f}")

    print(f"\n{'='*68}")
    print("Final Round + Aggregate Summary")
    print(f"{'='*68}")
    print(f"\n  {'Metric':<25} {'FedAvg (mu=0)':>15} {'FedProx (mu='+str(mu)+')':>18}")
    print(f"  {'-'*25} {'-'*15} {'-'*18}")
    print(f"  {'Final global F1':<25} {fedavg['global_f1'][-1]:>15.4f} {fedprox['global_f1'][-1]:>18.4f}")
    print(f"  {'Final per-org variance':<25} {fedavg['per_org_variance'][-1]:>15.6f} {fedprox['per_org_variance'][-1]:>18.6f}")
    print(f"  {'Mean global F1 (all rds)':<25} {statistics.mean(fedavg['global_f1']):>15.4f} {statistics.mean(fedprox['global_f1']):>18.4f}")
    print(f"  {'Mean variance (all rds)':<25} {statistics.mean(fedavg['per_org_variance']):>15.6f} {statistics.mean(fedprox['per_org_variance']):>18.6f}")

    f1_delta = fedprox['global_f1'][-1] - fedavg['global_f1'][-1]
    var_delta = fedprox['per_org_variance'][-1] - fedavg['per_org_variance'][-1]
    print(f"\n  FedProx vs FedAvg — Final F1 delta     : {f1_delta:+.4f}")
    print(f"  FedProx vs FedAvg — Final variance delta: {var_delta:+.6f}  "
          f"({'lower (better)' if var_delta < 0 else 'higher (worse)' if var_delta > 0 else 'no change'})")
    print(f"{'='*68}")


def save_results(results: Dict[str, dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n  Saved → {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FedAvg vs FedProx ablation")
    parser.add_argument("--real", action="store_true",
                         help="Use real org_a/b/c.pt graphs (default behavior now)")
    parser.add_argument("--simulate", action="store_true",
                         help="(Deprecated) synthetic graphs no longer supported")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--mu", type=float, default=0.01,
                         help="FedProx proximal_mu (project default from server.py is 0.01). "
                              "NOTE: at low local-epoch counts the proximal effect may be small "
                              "since w starts equal to w_global each round — try --mu 0.1 or "
                              "higher with more local epochs to see a clearer separation.")
    parser.add_argument("--max-flow-nodes", type=int, default=None,
                         help="Cap flow_session nodes per org for fast local iteration "
                              "(real graphs have ~169K nodes)")
    parser.add_argument(
        "--out", type=Path,
        default=Path("eval/m5_privacy/results/fedavg_vs_fedprox.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.simulate:
        print("⚠ --simulate is deprecated now that real .pt files are available. Using --real instead.")

    results = run_ablation(num_rounds=args.rounds, fedprox_mu=args.mu, max_flow_nodes=args.max_flow_nodes)
    print_comparison(results)
    save_results(results, args.out)


if __name__ == "__main__":
    main()