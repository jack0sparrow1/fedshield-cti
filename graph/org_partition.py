"""
Stratified sampling and non-IID org partitioning for supported NetFlow datasets.

Examples:
  python graph/org_partition.py --dataset NF-ToN-IoT-v3
  python graph/org_partition.py --dataset NF-CICIDS2018-v2 --seed 7

Outputs:
  data/partitions/<dataset>/org_a.csv
  data/partitions/<dataset>/org_b.csv
  data/partitions/<dataset>/org_c.csv
  graph/partition_stats-<dataset>.json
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
        DEFAULT_DATASET,
        LABEL_COL,
        ORG_BENIGN_SPLIT,
        default_data_dir,
        get_dataset_spec,
        is_benign_attack,
        list_datasets,
        org_for_attack,
        sample_size_for_attack,
    )
except ImportError:  # pragma: no cover - package-style imports
    from .graph_schema import (
        ATTACK_COL,
        DEFAULT_DATASET,
        LABEL_COL,
        ORG_BENIGN_SPLIT,
        default_data_dir,
        get_dataset_spec,
        is_benign_attack,
        list_datasets,
        org_for_attack,
        sample_size_for_attack,
    )


ORG_IDS = ("A", "B", "C")
DEFAULT_RANDOM_SEED = 42


def count_attacks(csv_path: Path, chunksize: int = 1_000_000) -> Dict[str, int]:
    """Count Attack labels without loading the full CSV into memory."""
    counts: Dict[str, int] = {}
    for chunk in pd.read_csv(csv_path, usecols=[ATTACK_COL], chunksize=chunksize):
        for attack, count in chunk[ATTACK_COL].value_counts(dropna=False).items():
            attack_key = str(attack)
            counts[attack_key] = counts.get(attack_key, 0) + int(count)
    return counts


def load_and_sample(
    csv_path: Path,
    dataset_name: str,
    seed: int,
    chunksize: int = 250_000,
) -> pd.DataFrame:
    """Stream a dataset CSV and stratified-sample each Attack class."""
    print(f"Loading {dataset_name} from {csv_path} ...")

    present_attacks = count_attacks(csv_path)
    print(f"  Found {sum(present_attacks.values()):,} rows")

    keep_targets: Dict[str, int] = {}
    for attack, total in present_attacks.items():
        target_n = sample_size_for_attack(attack, dataset_name)
        keep_targets[attack] = total if target_n is None else min(total, target_n)
        print(f"  {attack:<28} keep {keep_targets[attack]:>9,} / {total:>9,}")

    rng = np.random.default_rng(seed)
    reservoirs: Dict[str, pd.DataFrame] = {
        attack: pd.DataFrame()
        for attack in present_attacks
    }

    for chunk_num, chunk in enumerate(pd.read_csv(csv_path, chunksize=chunksize), start=1):
        chunk = chunk.copy()
        chunk["_sample_key"] = rng.random(len(chunk))

        for attack, target_n in keep_targets.items():
            if target_n == 0:
                continue

            subset = chunk[chunk[ATTACK_COL].astype(str) == attack]
            if subset.empty:
                continue

            combined = pd.concat([reservoirs[attack], subset], ignore_index=True)
            if len(combined) > target_n:
                combined = combined.nsmallest(target_n, "_sample_key")
            reservoirs[attack] = combined.reset_index(drop=True)

        if chunk_num % 10 == 0:
            kept_so_far = sum(len(data) for data in reservoirs.values())
            print(f"  Scanned {chunk_num * chunksize:,} rows, retained {kept_so_far:,}")

    sampled_parts = [
        data.drop(columns=["_sample_key"])
        for data in reservoirs.values()
        if not data.empty
    ]
    result = pd.concat(sampled_parts, ignore_index=True)
    result = result.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    print(f"  Sampled {len(result):,} rows")
    return result


def assign_org(df: pd.DataFrame, dataset_name: str, seed: int) -> pd.DataFrame:
    """Add an org column.

    Attack rows use dataset-specific non-IID attack grouping. Benign rows are
    split across all orgs using ORG_BENIGN_SPLIT.
    """
    df = df.copy()
    df["org"] = df[ATTACK_COL].map(lambda attack: org_for_attack(attack, dataset_name))

    unresolved = sorted(
        {
            str(attack)
            for attack, org in zip(df[ATTACK_COL], df["org"])
            if org is None and not is_benign_attack(attack)
        }
    )
    if unresolved:
        raise ValueError(f"Could not assign org for attack labels: {unresolved}")

    benign_mask = df[ATTACK_COL].map(is_benign_attack)
    benign_idx = df.index[benign_mask].to_numpy()

    rng = np.random.default_rng(seed)
    rng.shuffle(benign_idx)

    n_benign = len(benign_idx)
    cut_a = int(n_benign * ORG_BENIGN_SPLIT["A"])
    cut_b = cut_a + int(n_benign * ORG_BENIGN_SPLIT["B"])

    df.loc[benign_idx[:cut_a], "org"] = "A"
    df.loc[benign_idx[cut_a:cut_b], "org"] = "B"
    df.loc[benign_idx[cut_b:], "org"] = "C"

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


def compute_stats(orgs: Dict[str, pd.DataFrame], dataset_name: str, seed: int) -> dict:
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
        "dataset": dataset_name,
        "random_seed": seed,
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
    print(f"  Total sampled: {stats['total_sampled']:,}")
    for org, info in stats["orgs"].items():
        print(f"\n  Org {org} ({info['rows']:,} rows)")
        for attack, count in sorted(
            info["attack_distribution"].items(),
            key=lambda item: (-item[1], item[0]),
        ):
            pct = count / info["rows"] * 100 if info["rows"] else 0.0
            print(f"    {attack:<28} {count:>9,} ({pct:5.1f}%)")
    jsd = stats["jensen_shannon_divergence"]
    print("\n  Jensen-Shannon distance (higher = more non-IID):")
    print(f"    A vs B: {jsd['A_vs_B']:.4f}")
    print(f"    A vs C: {jsd['A_vs_C']:.4f}")
    print(f"    B vs C: {jsd['B_vs_C']:.4f}")
    print("-" * 72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create non-IID org CSV partitions")
    parser.add_argument("--dataset", choices=list_datasets(), default=DEFAULT_DATASET)
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--stats-path", type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = get_dataset_spec(args.dataset)
    csv_path = spec.csv_path(args.data_dir)
    output_dir = args.output_dir or args.data_dir / "partitions" / args.dataset
    stats_path = args.stats_path or Path(__file__).with_name(
        f"partition_stats-{args.dataset}.json"
    )

    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")

    df = load_and_sample(csv_path, args.dataset, args.seed)
    df = assign_org(df, args.dataset, args.seed)
    orgs = split_orgs(df)

    print("\nSaving partitions ...")
    save_partitions(orgs, output_dir)

    stats = compute_stats(orgs, args.dataset, args.seed)
    save_stats(stats, stats_path)
    print_summary(stats)
    print("\nDone.")


if __name__ == "__main__":
    main()
