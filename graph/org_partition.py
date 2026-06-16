"""
Stratified sampling + non-IID org partitioning for NF-ToN-IoT-v3.

Produces:
  data/partitions/org_a.csv   — IoT sensors  (dos, scanning)
  data/partitions/org_b.csv   — Network devs (ddos, Backdoor, mitm)
  data/partitions/org_c.csv   — Compute devs (xss, injection, password, ransomware)
  graph/partition_stats.json  — counts, distributions, Jensen-Shannon divergence
"""

import json
import os
import pathlib

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

# ── Paths ─────────────────────────────────────────────────────────────────────

if os.name == "nt":
    DATA_DIR = pathlib.Path(r"C:\Users\cherr\Documents\PROJECTS\summer-internship\fedshield-cti\data")
else:
    DATA_DIR = pathlib.Path("/data")

CSV_PATH        = DATA_DIR / "NF-ToN-IoT-v3" / "data" / "NF-ToN-IoT-v3.csv"
PARTITION_DIR   = DATA_DIR / "partitions"
STATS_PATH      = pathlib.Path(__file__).parent / "partition_stats.json"

RANDOM_SEED = 42

# ── Sampling targets per attack class ─────────────────────────────────────────
# Rare classes (mitm, ransomware) are kept in full.
# Common classes are capped to keep total ~760K rows.

ATTACK_SAMPLE_SIZES = {
    "Benign":    200_000,
    "ddos":      100_000,
    "xss":       100_000,
    "password":  100_000,
    "scanning":  100_000,
    "injection":  50_000,
    "dos":        50_000,
    "Backdoor":   50_000,
    "mitm":       None,   # keep all (~6K)
    "ransomware": None,   # keep all (~4K)
}

# ── Org assignment by attack type ─────────────────────────────────────────────
# Non-IID split matching device-category → attack-type from system design.
# Benign traffic is distributed across orgs (see assign_org).

ATTACK_TO_ORG = {
    "dos":       "A",
    "scanning":  "A",
    "ddos":      "B",
    "Backdoor":  "B",
    "mitm":      "B",
    "xss":       "C",
    "injection": "C",
    "password":  "C",
    "ransomware":"C",
}

ORG_BENIGN_SPLIT = {"A": 0.34, "B": 0.33, "C": 0.33}


def load_and_sample(csv_path: pathlib.Path) -> pd.DataFrame:
    """Read CSV in chunks, stratified-sample each attack class."""
    print(f"Loading {csv_path} ...")
    chunks = []
    rng = np.random.default_rng(RANDOM_SEED)

    for chunk in pd.read_csv(csv_path, chunksize=500_000):
        chunks.append(chunk)

    df = pd.concat(chunks, ignore_index=True)
    print(f"  Loaded {len(df):,} rows")

    sampled_parts = []
    for attack, target_n in ATTACK_SAMPLE_SIZES.items():
        subset = df[df["Attack"] == attack]
        if target_n is None or len(subset) <= target_n:
            sampled_parts.append(subset)
        else:
            sampled_parts.append(subset.sample(n=target_n, random_state=RANDOM_SEED))

    result = pd.concat(sampled_parts, ignore_index=True)
    print(f"  Sampled {len(result):,} rows")
    return result


def assign_org(df: pd.DataFrame) -> pd.DataFrame:
    """Add an 'org' column: attack rows go to their designated org, benign rows split evenly."""
    df = df.copy()
    df["org"] = df["Attack"].map(ATTACK_TO_ORG)

    # Distribute benign rows across orgs
    benign_mask = df["Attack"] == "Benign"
    benign_idx  = df.index[benign_mask].tolist()
    rng = np.random.default_rng(RANDOM_SEED)
    rng.shuffle(benign_idx)

    n = len(benign_idx)
    cutA = int(n * ORG_BENIGN_SPLIT["A"])
    cutB = cutA + int(n * ORG_BENIGN_SPLIT["B"])

    df.loc[benign_idx[:cutA],    "org"] = "A"
    df.loc[benign_idx[cutA:cutB],"org"] = "B"
    df.loc[benign_idx[cutB:],    "org"] = "C"

    return df


def split_orgs(df: pd.DataFrame) -> dict:
    return {org: df[df["org"] == org].drop(columns=["org"]) for org in ("A", "B", "C")}


def compute_stats(orgs: dict) -> dict:
    """Compute per-org distribution and Jensen-Shannon divergence."""
    all_attacks = sorted(ATTACK_SAMPLE_SIZES.keys())

    distributions = {}
    for org, data in orgs.items():
        counts = data["Attack"].value_counts().to_dict()
        total  = len(data)
        distributions[org] = {a: counts.get(a, 0) / total for a in all_attacks}

    def jsd(org1, org2):
        p = np.array([distributions[org1][a] for a in all_attacks])
        q = np.array([distributions[org2][a] for a in all_attacks])
        return float(round(jensenshannon(p, q), 4))

    stats = {
        "total_sampled": sum(len(d) for d in orgs.values()),
        "orgs": {
            org: {
                "rows":                len(data),
                "attack_distribution": data["Attack"].value_counts().to_dict(),
                "unique_src_ips":      int(data["IPV4_SRC_ADDR"].nunique()),
                "unique_dst_ips":      int(data["IPV4_DST_ADDR"].nunique()),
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


def save_partitions(orgs: dict, out_dir: pathlib.Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for org, data in orgs.items():
        path = out_dir / f"org_{org.lower()}.csv"
        data.to_csv(path, index=False)
        print(f"  Saved {len(data):,} rows → {path}")


def save_stats(stats: dict, out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Stats → {out_path}")


def print_summary(stats: dict) -> None:
    print("\n── Partition summary ──────────────────────────────")
    print(f"  Total sampled: {stats['total_sampled']:,}")
    for org, info in stats["orgs"].items():
        print(f"\n  Org {org}  ({info['rows']:,} rows)")
        for attack, count in sorted(info["attack_distribution"].items(), key=lambda x: -x[1]):
            pct = count / info["rows"] * 100
            print(f"    {attack:<12} {count:>7,}  ({pct:.1f}%)")
    jsd = stats["jensen_shannon_divergence"]
    print(f"\n  Jensen-Shannon divergence (higher = more non-IID):")
    print(f"    A vs B: {jsd['A_vs_B']:.4f}")
    print(f"    A vs C: {jsd['A_vs_C']:.4f}")
    print(f"    B vs C: {jsd['B_vs_C']:.4f}")
    print("────────────────────────────────────────────────────")


def main():
    df   = load_and_sample(CSV_PATH)
    df   = assign_org(df)
    orgs = split_orgs(df)

    print("\nSaving partitions ...")
    save_partitions(orgs, PARTITION_DIR)

    stats = compute_stats(orgs)
    save_stats(stats, STATS_PATH)
    print_summary(stats)
    print("\nDone.")


if __name__ == "__main__":
    main()
