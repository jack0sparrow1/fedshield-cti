"""
Stratified sampling and non-IID org partitioning for NF-ToN-IoT-v2.

The current primary dataset is NF-ToN-IoT-v2. We sample 3% from each Attack
class, preserving the natural class imbalance while keeping enough rare-class
examples for focal loss to learn from.

Outputs:
  data/partitions/NF-ToN-IoT-v2/org_a.csv
  data/partitions/NF-ToN-IoT-v2/org_b.csv
  data/partitions/NF-ToN-IoT-v2/org_c.csv
  graph/partition_stats-NF-ToN-IoT-v2.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

try:
    from graph_schema import (
        ATTACK_COL,
        DATASET_NAME,
        LABEL_COL,
        ORG_IDS,
        RANDOM_SEED,
        STRATIFIED_SAMPLE_FRAC,
        csv_path,
        default_data_dir,
        is_benign_attack,
        org_for_attack,
        partition_dir,
    )
except ImportError:  # pragma: no cover - package-style imports
    from .graph_schema import (
        ATTACK_COL,
        DATASET_NAME,
        LABEL_COL,
        ORG_IDS,
        RANDOM_SEED,
        STRATIFIED_SAMPLE_FRAC,
        csv_path,
        default_data_dir,
        is_benign_attack,
        org_for_attack,
        partition_dir,
    )


def load_and_sample(
    input_csv: Path,
    frac: float = STRATIFIED_SAMPLE_FRAC,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Load NF-ToN-IoT-v2 and take a stratified sample by Attack label."""
    print(f"Loading {DATASET_NAME} from {input_csv} ...")
    df = pd.read_csv(input_csv)
    print(f"  Loaded {len(df):,} rows")
    print(f"  Stratified sample fraction: {frac:.2%}")

    sampled = (
        df.groupby(ATTACK_COL, group_keys=False)[df.columns.tolist()]
        .apply(lambda group: group.sample(frac=frac, random_state=seed))
        .reset_index(drop=True)
    )
    sampled = sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    print(f"  Sampled {len(sampled):,} rows")
    print("  Sample distribution:")
    for attack, count in sampled[ATTACK_COL].value_counts().items():
        print(f"    {attack:<12} {count:>8,}")

    return sampled


def _target_org_sizes(total_rows: int) -> Dict[str, int]:
    base = total_rows // len(ORG_IDS)
    remainder = total_rows % len(ORG_IDS)
    return {
        org: base + (1 if idx < remainder else 0)
        for idx, org in enumerate(ORG_IDS)
    }


def assign_org(df: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Assign attack rows by traffic category, then use benign rows to balance orgs.

    Attack categories stay non-IID:
      Org A: dos, scanning
      Org B: ddos, backdoor, mitm
      Org C: xss, injection, password, ransomware

    Benign rows are allocated after attack assignment to bring each org close to
    one third of the sampled rows.
    """
    df = df.copy()
    df["org"] = df[ATTACK_COL].map(lambda attack: org_for_attack(attack))

    attack_mask = ~df[ATTACK_COL].map(is_benign_attack)
    unresolved = sorted(df.loc[attack_mask & df["org"].isna(), ATTACK_COL].unique())
    if unresolved:
        raise ValueError(f"Could not assign org for attack labels: {unresolved}")

    target_sizes = _target_org_sizes(len(df))
    attack_counts_by_org = (
        df.loc[attack_mask, "org"].value_counts().reindex(ORG_IDS, fill_value=0).to_dict()
    )

    benign_idx = df.index[df[ATTACK_COL].map(is_benign_attack)].to_numpy()
    rng = np.random.default_rng(seed)
    rng.shuffle(benign_idx)

    benign_needs = {
        org: max(0, target_sizes[org] - int(attack_counts_by_org.get(org, 0)))
        for org in ORG_IDS
    }

    cursor = 0
    for org in ORG_IDS:
        take = min(benign_needs[org], len(benign_idx) - cursor)
        selected = benign_idx[cursor : cursor + take]
        df.loc[selected, "org"] = org
        cursor += take

    # If attack-heavy orgs made exact thirds impossible, distribute any remaining
    # benign rows to the smallest orgs.
    remaining = benign_idx[cursor:]
    for idx in remaining:
        current_sizes = df["org"].value_counts().reindex(ORG_IDS, fill_value=0)
        smallest_org = str(current_sizes.idxmin())
        df.loc[idx, "org"] = smallest_org

    missing_org = df["org"].isna()
    if missing_org.any():
        labels = sorted(df.loc[missing_org, ATTACK_COL].astype(str).unique())
        raise ValueError(f"Rows left without org assignment: {labels}")

    return df


def split_orgs(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    return {
        org: df[df["org"] == org].drop(columns=["org"]).reset_index(drop=True)
        for org in ORG_IDS
    }


def _jensen_shannon_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Compute Jensen-Shannon distance without requiring scipy at runtime."""
    p = p.astype(float)
    q = q.astype(float)
    p = p / p.sum() if p.sum() else p
    q = q / q.sum() if q.sum() else q
    m = 0.5 * (p + q)

    def kl_divergence(a: np.ndarray, b: np.ndarray) -> float:
        mask = (a > 0) & (b > 0)
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return float(np.sqrt(0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)))


def compute_stats(orgs: Dict[str, pd.DataFrame], seed: int, frac: float) -> dict:
    """Compute per-org distribution and Jensen-Shannon distances."""
    all_attacks = sorted(
        {
            str(attack)
            for data in orgs.values()
            for attack in data[ATTACK_COL].unique()
        }
    )

    distributions = {}
    for org, data in orgs.items():
        counts = data[ATTACK_COL].value_counts().to_dict()
        total = len(data)
        distributions[org] = {
            attack: counts.get(attack, 0) / total if total else 0.0
            for attack in all_attacks
        }

    def jsd(org1: str, org2: str) -> float:
        p = np.array([distributions[org1][attack] for attack in all_attacks])
        q = np.array([distributions[org2][attack] for attack in all_attacks])
        return round(_jensen_shannon_distance(p, q), 4)

    stats = {
        "dataset": DATASET_NAME,
        "random_seed": seed,
        "stratified_sample_frac": frac,
        "total_sampled": sum(len(data) for data in orgs.values()),
        "orgs": {
            org: {
                "rows": len(data),
                "label_distribution": data[LABEL_COL].value_counts().to_dict(),
                "attack_distribution": data[ATTACK_COL].value_counts().to_dict(),
                "unique_src_ips": int(data["IPV4_SRC_ADDR"].nunique()),
                "unique_dst_ips": int(data["IPV4_DST_ADDR"].nunique()),
            }
            for org, data in orgs.items()
        },
        "jensen_shannon_divergence": {
            "A_vs_B": jsd("A", "B"),
            "A_vs_C": jsd("A", "C"),
            "B_vs_C": jsd("B", "C"),
        },
    }
    return stats


def save_partitions(orgs: Dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for org, data in orgs.items():
        path = out_dir / f"org_{org.lower()}.csv"
        data.to_csv(path, index=False)
        print(f"  Saved {len(data):,} rows -> {path}")


def save_stats(stats: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"  Stats -> {out_path}")


def print_summary(stats: dict) -> None:
    print("\nPartition summary")
    print("-" * 72)
    print(f"  Dataset: {stats['dataset']}")
    print(f"  Stratified sample fraction: {stats['stratified_sample_frac']:.2%}")
    print(f"  Total sampled: {stats['total_sampled']:,}")
    for org, info in stats["orgs"].items():
        print(f"\n  Org {org} ({info['rows']:,} rows)")
        for attack, count in sorted(
            info["attack_distribution"].items(),
            key=lambda item: (-item[1], item[0]),
        ):
            pct = count / info["rows"] * 100 if info["rows"] else 0.0
            print(f"    {attack:<12} {count:>8,} ({pct:5.1f}%)")

    jsd = stats["jensen_shannon_divergence"]
    print("\n  Jensen-Shannon distance (higher = more non-IID):")
    print(f"    A vs B: {jsd['A_vs_B']:.4f}")
    print(f"    A vs C: {jsd['A_vs_C']:.4f}")
    print(f"    B vs C: {jsd['B_vs_C']:.4f}")
    print("-" * 72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create NF-ToN-IoT-v2 org CSV partitions")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--stats-path", type=Path)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--frac", type=float, default=STRATIFIED_SAMPLE_FRAC)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_csv = csv_path(args.data_dir)
    output_dir = args.output_dir or partition_dir(args.data_dir)
    stats_path = args.stats_path or Path(__file__).with_name(
        f"partition_stats-{DATASET_NAME}.json"
    )

    if not input_csv.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {input_csv}")
    if not (0 < args.frac <= 1):
        raise ValueError("--frac must be in the range (0, 1]")

    df = load_and_sample(input_csv, frac=args.frac, seed=args.seed)
    df = assign_org(df, seed=args.seed)
    orgs = split_orgs(df)

    print("\nSaving partitions ...")
    save_partitions(orgs, output_dir)

    stats = compute_stats(orgs, seed=args.seed, frac=args.frac)
    save_stats(stats, stats_path)
    print_summary(stats)
    print("\nDone.")


if __name__ == "__main__":
    main()
