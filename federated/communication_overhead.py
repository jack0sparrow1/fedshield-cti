"""
Communication-overhead accounting for FedShield-CTI (Day 8 M4 deliverable).

Reports bytes transmitted per federated round and compares FedShield-CTI's
privacy+verifiability stack against a vanilla FedAvg baseline. This is an
*analytical* model of the wire cost (no training) grounded in what the code
actually transmits:

  * ``federated/client/org_client.py::get_parameters`` sends the model
    ``state_dict`` as a list of float32 ndarrays -> P * 4 bytes per direction.
  * FedProx adds only a scalar ``proximal_mu`` in the fit config (the proximal
    term is computed *locally*), so its wire cost equals FedAvg's.
  * SecAgg+ masks are element-wise additive over the same tensors -> they do
    NOT change the payload size; only a tiny pairwise seed exchange is added.
  * The C4 audit commits one SHA-256 (32 bytes) per round on-chain, plus a
    small tx envelope (server -> chain, once per round).

Conclusion the table makes precise: FedShield-CTI's security layer costs a
*negligible* fraction over FedAvg on the wire -- the model weights dominate.

Param counts are the measured production R-GAT values (source:
``results/backbone_ablation.json`` / ``results/layer_ablation.json``):
v3 = 87,874 params (46 flow features), v2 = 87,362 (38 features).

Run:
  python -m federated.communication_overhead                       # v3
  python -m federated.communication_overhead --dataset NF-ToN-IoT-v2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Measured production R-GAT (2-layer GATv2) trainable-parameter counts.
PARAM_COUNTS = {"NF-ToN-IoT-v3": 87_874, "NF-ToN-IoT-v2": 87_362}
BYTES_PER_FLOAT32 = 4
SHA256_BYTES = 32
TX_ENVELOPE_BYTES = 200      # typical Ethereum tx envelope (nonce/gas/sig/etc.)
DH_SEED_BYTES = 32           # per SecAgg pairwise mask seed (Diffie-Hellman share)


def _fmt_kb(b: float) -> str:
    return f"{b / 1024:.1f} KB"


def _fmt_mb(b: float) -> str:
    return f"{b / (1024 * 1024):.3f} MB"


def compute(params: int, n_clients: int, rounds: int) -> dict:
    model_bytes = params * BYTES_PER_FLOAT32              # one direction, one client
    per_client_round = 2 * model_bytes                   # upload + download
    fedavg_round = n_clients * per_client_round           # all clients, one round

    # FedShield adds: SecAgg pairwise seeds (once, negligible per round when amortized,
    # counted per round here as the conservative upper bound) + on-chain commit tx.
    secagg_seed_bytes = (n_clients * (n_clients - 1) // 2) * DH_SEED_BYTES
    onchain_round = SHA256_BYTES + TX_ENVELOPE_BYTES
    fedshield_round = fedavg_round + secagg_seed_bytes + onchain_round

    overhead_bytes = fedshield_round - fedavg_round
    overhead_pct = 100.0 * overhead_bytes / fedavg_round

    return {
        "params": params,
        "n_clients": n_clients,
        "rounds": rounds,
        "bytes_per_float32": BYTES_PER_FLOAT32,
        "model_payload_bytes_one_direction": model_bytes,
        "per_client_per_round_bytes": per_client_round,
        "fedavg_per_round_bytes": fedavg_round,
        "fedprox_per_round_bytes": fedavg_round,  # identical wire cost (mu is a scalar)
        "secagg_seed_bytes_per_round": secagg_seed_bytes,
        "onchain_commit_bytes_per_round": onchain_round,
        "fedshield_per_round_bytes": fedshield_round,
        "overhead_vs_fedavg_bytes_per_round": overhead_bytes,
        "overhead_vs_fedavg_pct": round(overhead_pct, 4),
        "fedavg_total_bytes": fedavg_round * rounds,
        "fedshield_total_bytes": fedshield_round * rounds,
    }


def render_table(r: dict, dataset: str) -> str:
    lines = [
        f"# Communication Overhead - FedShield-CTI vs FedAvg ({dataset})",
        "",
        f"Model: production R-GAT, {r['params']:,} float32 params "
        f"({_fmt_kb(r['model_payload_bytes_one_direction'])} / direction / client). "
        f"{r['n_clients']} clients, {r['rounds']} rounds.",
        "",
        "| Scheme | Per round | 20-round total | Overhead vs FedAvg |",
        "|---|---|---|---|",
        f"| FedAvg (baseline) | {_fmt_mb(r['fedavg_per_round_bytes'])} | "
        f"{_fmt_mb(r['fedavg_total_bytes'])} | - |",
        f"| FedProx (mu scalar only) | {_fmt_mb(r['fedprox_per_round_bytes'])} | "
        f"{_fmt_mb(r['fedprox_per_round_bytes'] * r['rounds'])} | +0.0000% |",
        f"| **FedShield-CTI (SecAgg+ + on-chain)** | {_fmt_mb(r['fedshield_per_round_bytes'])} | "
        f"{_fmt_mb(r['fedshield_total_bytes'])} | **+{r['overhead_vs_fedavg_pct']:.4f}%** |",
        "",
        f"Added bytes/round: SecAgg pairwise seeds {r['secagg_seed_bytes_per_round']} B + "
        f"on-chain commit {r['onchain_commit_bytes_per_round']} B = "
        f"{r['overhead_vs_fedavg_bytes_per_round']} B "
        f"({r['overhead_vs_fedavg_pct']:.4f}% of the FedAvg round).",
        "",
        "Takeaway: the model weights dominate the wire; FedShield-CTI's privacy "
        "(SecAgg+ additive masks are same-size) and verifiability (a single 32-byte "
        "SHA-256 commitment per round) add a negligible fraction over vanilla FedAvg.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="FedShield-CTI communication-overhead table")
    ap.add_argument("--dataset", default="NF-ToN-IoT-v3", choices=sorted(PARAM_COUNTS))
    ap.add_argument("--params", type=int, default=None, help="override measured param count")
    ap.add_argument("--n-clients", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--out-json", type=Path,
                    default=REPO_ROOT / "eval" / "m4_server" / "communication_overhead.json")
    ap.add_argument("--out-md", type=Path,
                    default=REPO_ROOT / "eval" / "m4_server" / "communication_overhead.md")
    args = ap.parse_args()

    params = args.params or PARAM_COUNTS[args.dataset]
    r = compute(params, args.n_clients, args.rounds)
    r["dataset"] = args.dataset
    r["param_source"] = "results/backbone_ablation.json (measured production R-GAT)"

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(r, indent=2), encoding="utf-8")
    args.out_md.write_text(render_table(r, args.dataset), encoding="utf-8")

    print(f"Communication overhead [{args.dataset}], {params:,} params, "
          f"{args.n_clients} clients x {args.rounds} rounds:")
    print(f"  FedAvg      : {_fmt_mb(r['fedavg_per_round_bytes'])}/round")
    print(f"  FedShield   : {_fmt_mb(r['fedshield_per_round_bytes'])}/round "
          f"(+{r['overhead_vs_fedavg_pct']:.4f}% vs FedAvg)")
    print(f"  Wrote {args.out_json}")
    print(f"  Wrote {args.out_md}")


if __name__ == "__main__":
    main()
