"""
Stratified sampling and non-IID org partitioning for NF-ToN-IoT (v2/v3).

Two partition modes:
  attack_family  each attack family is assigned to one org (threat-specialization
                 scenario); benign rows balance org sizes. High attack-class skew.
  dirichlet      every org sees every class, with per-class proportions drawn from
                 Dir(alpha). Tunable, controlled non-IID for the FedProx ablation.

Each org's rows also get a per-client train/val/test ``split`` column:
  v3 (has timestamps)  class-conditional sequential temporal split
                       (per organization x Attack category, timestamp order,
                       stable source row index as tie-breaker, 70/10/20)
  v2 (no timestamps)   stratified-random split by Attack

The temporal split unit is ``organization x Attack`` including benign traffic. It is
deliberately *not* a global chronological split: attack families occupy different time
windows, and a global cutoff leaves some organization/split cells without one binary
class. The paper therefore calls this "class-conditional sequential temporal splitting"
and does not claim a common future test window across organizations.

Outputs (attack_family / v3 example):
  data/partitions/NF-ToN-IoT-v3/org_{a,b,c}.csv
  graph/partition_stats-NF-ToN-IoT-v3.json
Dirichlet outputs are written to a "-dirichlet-a<alpha>" suffixed location.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

try:
    import graph_schema as gs
except ImportError:  # pragma: no cover - package-style imports
    from . import graph_schema as gs

ATTACK_COL = gs.ATTACK_COL
LABEL_COL = gs.LABEL_COL
ORG_IDS = gs.ORG_IDS
IP_SRC_COL = gs.IP_SRC_COL
IP_DST_COL = gs.IP_DST_COL

SPLIT_RATIOS = {"train": 0.7, "val": 0.1, "test": 0.2}

# Rows per read_csv chunk. The full v3 CSV (27.5M rows x 55 cols) is ~10 GB if
# materialized at once, so we stream it and stratify-sample each chunk.
CHUNK_ROWS = 1_000_000


# Sampling --------------------------------------------------------------------

def _sample_group(group: pd.DataFrame, eff_frac: Dict[str, float], frac: float, seed: int) -> pd.DataFrame:
    label = group.name
    return group.sample(frac=eff_frac.get(label, frac), random_state=seed)


def _effective_fracs(cfg: gs.DatasetConfig, frac: float, min_class_rows: int) -> Dict[str, float]:
    """Per-class sample fraction: keep `frac` for common classes, but sample
    rare classes (true count too small for `frac` to clear `min_class_rows`)
    at a higher rate, up to 1.0 (keep everything available)."""
    return {
        attack: min(1.0, max(frac, min_class_rows / count)) if count else frac
        for attack, count in cfg.attack_counts.items()
    }


def load_and_sample(
    input_csv: Path,
    cfg: gs.DatasetConfig,
    frac: float,
    seed: int,
    min_class_rows: int = gs.MIN_CLASS_ROWS,
) -> pd.DataFrame:
    """Stream the dataset in chunks and take a stratified sample by Attack label.

    Sampling per chunk keeps peak memory bounded (one chunk + the ~frac-sized
    accumulator) while still yielding an Attack-stratified ~frac sample overall.
    Classes whose true global count (`cfg.attack_counts`) is rare enough that
    `frac` alone would leave fewer than `min_class_rows` are sampled at a
    higher per-class rate so per-class test-split metrics stay meaningful.
    """
    eff_frac = _effective_fracs(cfg, frac, min_class_rows)
    print(f"Loading {cfg.name} from {input_csv} (chunked) ...")
    print(f"  Stratified sample fraction: {frac:.2%} (floor {min_class_rows} rows/class)")
    boosted = {a: f for a, f in eff_frac.items() if f > frac}
    if boosted:
        print(f"  Boosted fractions for thin classes: {boosted}")

    sampled_chunks: List[pd.DataFrame] = []
    total_rows = 0
    for chunk_id, chunk in enumerate(pd.read_csv(input_csv, chunksize=CHUNK_ROWS)):
        total_rows += len(chunk)
        sampled_chunks.append(
            chunk.groupby(ATTACK_COL, group_keys=False)[chunk.columns.tolist()]
            .apply(_sample_group, eff_frac=eff_frac, frac=frac, seed=seed + chunk_id)
        )
        if (chunk_id + 1) % 5 == 0:
            print(f"    streamed {total_rows:,} rows ...")

    sampled = pd.concat(sampled_chunks, ignore_index=True)
    sampled = sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    print(f"  Loaded {total_rows:,} rows")
    print(f"  Sampled {len(sampled):,} rows")
    print("  Sample distribution:")
    for attack, count in sampled[ATTACK_COL].value_counts().items():
        print(f"    {attack:<12} {count:>8,}")

    return sampled


# Org assignment --------------------------------------------------------------

def _target_org_sizes(total_rows: int) -> Dict[str, int]:
    base = total_rows // len(ORG_IDS)
    remainder = total_rows % len(ORG_IDS)
    return {
        org: base + (1 if idx < remainder else 0)
        for idx, org in enumerate(ORG_IDS)
    }


def assign_org_attack_family(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Assign attack rows by traffic category, balance org sizes with benign rows.

      Org A: dos, scanning
      Org B: ddos, backdoor, mitm
      Org C: xss, injection, password, ransomware

    Synthetic-partition assumption: this is a controlled construction, not an
    exogenous sample of real organizations. Attack rows are assigned by family;
    benign rows are allocated so total organization sizes are approximately equal.

    The benign allocation uses ``attack_counts_by_org`` computed over the full
    sample, which includes validation/test attack labels. Under the per-class
    70/10/20 sequential split this is algebraically equivalent to using train-only
    attack counts scaled by the inverse train fraction, up to integer rounding
    (preflight: +0.4/+0.7/+0.9 benign rows for A/B/C). No validation/test
    *features* or individual labels are used, and the partition is fixed before
    training. The assumption is documented rather than silently changed.
    """
    df = df.copy()
    df["org"] = df[ATTACK_COL].map(gs.org_for_attack)

    attack_mask = ~df[ATTACK_COL].map(gs.is_benign_attack)
    unresolved = sorted(df.loc[attack_mask & df["org"].isna(), ATTACK_COL].unique())
    if unresolved:
        raise ValueError(f"Could not assign org for attack labels: {unresolved}")

    target_sizes = _target_org_sizes(len(df))
    attack_counts_by_org = (
        df.loc[attack_mask, "org"].value_counts().reindex(ORG_IDS, fill_value=0).to_dict()
    )

    benign_idx = df.index[df[ATTACK_COL].map(gs.is_benign_attack)].to_numpy()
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

    remaining = benign_idx[cursor:]
    for idx in remaining:
        current_sizes = df["org"].value_counts().reindex(ORG_IDS, fill_value=0)
        smallest_org = str(current_sizes.idxmin())
        df.loc[idx, "org"] = smallest_org

    if df["org"].isna().any():
        labels = sorted(df.loc[df["org"].isna(), ATTACK_COL].astype(str).unique())
        raise ValueError(f"Rows left without org assignment: {labels}")
    return df


def assign_org_dirichlet(df: pd.DataFrame, seed: int, alpha: float) -> pd.DataFrame:
    """Assign rows so each class is spread across orgs with Dir(alpha) proportions.

    Every org sees every class, but in skewed proportions. Smaller alpha => more
    skew (closer to one-class-per-org); larger alpha => closer to IID.

    Benign rows (~60% of all rows) use a fixed, near-IID `gs.BENIGN_ALPHA`
    instead of the swept `alpha`: drawing the dominant class at the same low
    alpha as attack classes can collapse one org's total size (observed:
    13.6x size gap at alpha=0.3) and confound the label-skew signal the sweep
    is meant to isolate.
    """
    df = df.copy().reset_index(drop=True)
    org_series = pd.Series(index=df.index, dtype=object)
    rng = np.random.default_rng(seed)

    for _attack, grp_index in df.groupby(ATTACK_COL).groups.items():
        grp_index = np.array(grp_index)
        rng.shuffle(grp_index)
        class_alpha = gs.BENIGN_ALPHA if gs.is_benign_attack(_attack) else alpha
        proportions = rng.dirichlet([class_alpha] * len(ORG_IDS))
        counts = np.floor(proportions * len(grp_index)).astype(int)
        while counts.sum() < len(grp_index):
            counts[rng.integers(len(ORG_IDS))] += 1

        pos = 0
        for org_idx, org in enumerate(ORG_IDS):
            chunk = grp_index[pos : pos + counts[org_idx]]
            org_series.loc[chunk] = org
            pos += counts[org_idx]

    df["org"] = org_series
    if df["org"].isna().any():
        raise ValueError("Dirichlet assignment left rows without an org")
    return df


def assign_org(df: pd.DataFrame, mode: str, seed: int, alpha: float) -> pd.DataFrame:
    if mode == "attack_family":
        return assign_org_attack_family(df, seed)
    if mode == "dirichlet":
        return assign_org_dirichlet(df, seed, alpha)
    raise ValueError(f"Unknown partition mode: {mode}")


def split_orgs(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    return {
        org: df[df["org"] == org].drop(columns=["org"]).reset_index(drop=True)
        for org in ORG_IDS
    }


# Per-client train/val/test split ---------------------------------------------

def _assign_temporal_split(data: pd.DataFrame, ts_col: str, seed: int = 0) -> pd.DataFrame:
    """Class-conditional sequential temporal split.

    The split unit is ``organization x Attack`` (including benign traffic). The
    caller passes one organization's rows; this function splits each ``Attack``
    group independently.

    Within each group, rows are sorted by timestamp ascending with the stable
    source row index ascending as a tie-breaker. The first 70% is train, the next
    10% is validation, and the final 20% is test. There is no shuffling.

    This is not global chronological splitting. Attack families occupy different
    time windows, so a global cutoff would leave some organization/split cells
    with zero attack flows and an undefined binary F1. The paper describes this
    protocol as "class-conditional sequential temporal splitting" and reports
    global timestamp overlap as a limitation.

    ``seed`` is accepted for API compatibility with the stratified splitter but
    is not used: the result is fully deterministic.
    """
    del seed  # deterministic; kept for a stable call signature
    data = data.reset_index(drop=True)
    split = np.array(["train"] * len(data), dtype=object)
    timestamps = pd.to_numeric(data[ts_col], errors="coerce").to_numpy(dtype=np.float64)
    # NaT/NaN cannot be chronologically ordered; keep them last, tie-broken by
    # source row index. Real NF-ToN-IoT-v3 rows have non-null timestamps.
    timestamps = np.where(np.isnan(timestamps), np.inf, timestamps)
    row_index = data.index.to_numpy()

    for _attack, grp_index in data.groupby(ATTACK_COL, sort=True).groups.items():
        grp_index = np.asarray(grp_index)
        # Primary: timestamp ascending. Secondary: stable source row index.
        order = grp_index[np.lexsort((grp_index, timestamps[grp_index]))]
        n = len(order)
        n_train = int(n * SPLIT_RATIOS["train"])
        n_val = int(n * SPLIT_RATIOS["val"])
        split[order[:n_train]] = "train"
        split[order[n_train : n_train + n_val]] = "val"
        split[order[n_train + n_val :]] = "test"

    data["split"] = split
    return data


def _assign_stratified_split(data: pd.DataFrame, seed: int) -> pd.DataFrame:
    data = data.reset_index(drop=True)
    split = np.array(["train"] * len(data), dtype=object)
    rng = np.random.default_rng(seed)
    for _attack, grp_index in data.groupby(ATTACK_COL).groups.items():
        grp_index = np.array(grp_index)
        rng.shuffle(grp_index)
        n = len(grp_index)
        n_train = int(n * SPLIT_RATIOS["train"])
        n_val = int(n * SPLIT_RATIOS["val"])
        split[grp_index[n_train : n_train + n_val]] = "val"
        split[grp_index[n_train + n_val :]] = "test"
    data["split"] = split
    return data


def assign_splits(
    orgs: Dict[str, pd.DataFrame],
    cfg: gs.DatasetConfig,
    seed: int,
) -> Dict[str, pd.DataFrame]:
    """Add a per-org ``split`` column.

    v3 uses the class-conditional sequential temporal splitter; v2 keeps the
    stratified-random split because it has no timestamps.
    """
    out: Dict[str, pd.DataFrame] = {}
    for org, data in orgs.items():
        if cfg.has_timestamps:
            out[org] = _assign_temporal_split(data, cfg.timestamp_cols[0], seed)
        else:
            out[org] = _assign_stratified_split(data, seed)
    return out


# Stats -----------------------------------------------------------------------

def _jensen_shannon_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon distance (base 2), no scipy dependency."""
    p = p.astype(float)
    q = q.astype(float)
    p = p / p.sum() if p.sum() else p
    q = q / q.sum() if q.sum() else q
    m = 0.5 * (p + q)

    def kl_divergence(a: np.ndarray, b: np.ndarray) -> float:
        mask = (a > 0) & (b > 0)
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return float(np.sqrt(0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)))


def compute_stats(
    orgs: Dict[str, pd.DataFrame],
    cfg: gs.DatasetConfig,
    seed: int,
    frac: float,
    mode: str,
    alpha: float,
    min_class_rows: int = gs.MIN_CLASS_ROWS,
) -> dict:
    """Per-org distributions + attack-class AND binary-label JSD + class weights."""
    all_attacks = sorted(
        {str(attack) for data in orgs.values() for attack in data[ATTACK_COL].unique()}
    )

    attack_dist: Dict[str, Dict[str, float]] = {}
    binary_dist: Dict[str, np.ndarray] = {}
    for org, data in orgs.items():
        counts = data[ATTACK_COL].value_counts().to_dict()
        total = len(data)
        attack_dist[org] = {
            attack: counts.get(attack, 0) / total if total else 0.0
            for attack in all_attacks
        }
        benign = int((data[LABEL_COL] == 0).sum())
        attack_n = int((data[LABEL_COL] == 1).sum())
        binary_dist[org] = np.array(
            [benign / total if total else 0.0, attack_n / total if total else 0.0]
        )

    def attack_jsd(o1: str, o2: str) -> float:
        p = np.array([attack_dist[o1][a] for a in all_attacks])
        q = np.array([attack_dist[o2][a] for a in all_attacks])
        return round(_jensen_shannon_distance(p, q), 4)

    def binary_jsd(o1: str, o2: str) -> float:
        return round(_jensen_shannon_distance(binary_dist[o1], binary_dist[o2]), 4)

    return {
        "dataset": cfg.name,
        "partition_mode": mode,
        "dirichlet_alpha": alpha if mode == "dirichlet" else None,
        "dirichlet_benign_alpha": gs.BENIGN_ALPHA if mode == "dirichlet" else None,
        "random_seed": seed,
        "stratified_sample_frac": frac,
        "min_class_rows": min_class_rows,
        "split_ratios": SPLIT_RATIOS,
        "split_protocol": {
            "unit": "organization x Attack category (including Benign)",
            "method": (
                "class_conditional_sequential_temporal"
                if cfg.has_timestamps
                else "stratified_random"
            ),
            "timestamp_col": cfg.timestamp_cols[0] if cfg.has_timestamps else None,
            "ordering": (
                "FLOW_START_MILLISECONDS ascending; stable source row index ascending "
                "as tie-breaker"
                if cfg.has_timestamps
                else "seeded random shuffle within Attack category"
            ),
            "global_chronology_claimed": False,
        },
        "partition_assumption": {
            "construction": "synthetic_attack_family",
            "attack_assignment": "attack family -> organization (label-based by design)",
            "benign_allocation": (
                "full-sample attack counts balance organization sizes; under per-class "
                "70/10/20 this is rounding-level equivalent to train-only scaling, but "
                "the formal future-label dependence is documented"
            ),
            "future_label_dependence": "formal, rounding-level; no validation/test features used",
        },
        "total_sampled": sum(len(data) for data in orgs.values()),
        "orgs": {
            org: {
                "rows": len(data),
                "label_distribution": {
                    str(k): int(v) for k, v in data[LABEL_COL].value_counts().items()
                },
                "attack_distribution": {
                    str(k): int(v) for k, v in data[ATTACK_COL].value_counts().items()
                },
                "split_counts": {
                    str(k): int(v) for k, v in data["split"].value_counts().items()
                },
                "binary_class_weights": {
                    str(k): round(v, 4) for k, v in gs.class_weights(data[LABEL_COL]).items()
                },
                "unique_src_ips": int(data[IP_SRC_COL].nunique()),
                "unique_dst_ips": int(data[IP_DST_COL].nunique()),
            }
            for org, data in orgs.items()
        },
        "attack_class_jsd": {
            "A_vs_B": attack_jsd("A", "B"),
            "A_vs_C": attack_jsd("A", "C"),
            "B_vs_C": attack_jsd("B", "C"),
        },
        "binary_label_jsd": {
            "A_vs_B": binary_jsd("A", "B"),
            "A_vs_C": binary_jsd("A", "C"),
            "B_vs_C": binary_jsd("B", "C"),
        },
    }


# IO --------------------------------------------------------------------------

def save_partitions(orgs: Dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for org, data in orgs.items():
        path = out_dir / f"org_{org.lower()}.csv"
        data.to_csv(path, index=False)
        print(f"  Saved {len(data):,} rows -> {path}")


def rebuild_splits_from_dir(
    input_dir: Path,
    output_dir: Path,
    cfg: gs.DatasetConfig,
    seed: int = 0,
    frac: float = gs.STRATIFIED_SAMPLE_FRAC,
) -> tuple[Dict[str, pd.DataFrame], dict]:
    """Recompute only the ``split`` column from existing organization CSVs.

    This is the paper's no-resampling path. It reads the existing
    ``org_{a,b,c}.csv`` files, validates their schema, drops any previous
    ``split`` column, applies :func:`assign_splits`, and writes new CSVs to a
    different directory so the source artifacts are preserved.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError(
            "input_dir and output_dir must differ; preserve the source partition CSVs"
        )

    orgs: Dict[str, pd.DataFrame] = {}
    for org in ORG_IDS:
        path = input_dir / f"org_{org.lower()}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Partition CSV not found: {path}")
        data = pd.read_csv(path)
        cfg.validate_columns(data.columns)
        if "split" in data.columns:
            data = data.drop(columns=["split"])
        orgs[org] = data.reset_index(drop=True)
        print(f"  Loaded {len(data):,} rows <- {path}")

    out = assign_splits(orgs, cfg, seed=seed)
    if sum(len(data) for data in out.values()) != sum(
        len(data) for data in orgs.values()
    ):
        raise AssertionError("split rebuild changed the row count")

    save_partitions(out, output_dir)
    stats = compute_stats(
        out,
        cfg,
        seed=seed,
        frac=frac,
        mode="attack_family",
        alpha=0.0,
    )
    stats["split_only_rebuild"] = True
    stats["resampled"] = False
    stats["source_partition_dir"] = str(input_dir)
    stats["source_rows"] = {org: int(len(data)) for org, data in orgs.items()}
    return out, stats


def save_stats(stats: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"  Stats -> {out_path}")


def print_summary(stats: dict) -> None:
    print("\nPartition summary")
    print("-" * 72)
    print(f"  Dataset: {stats['dataset']}  mode: {stats['partition_mode']}", end="")
    if stats["partition_mode"] == "dirichlet":
        print(f"  alpha: {stats['dirichlet_alpha']}", end="")
    print()
    print(f"  Total sampled: {stats['total_sampled']:,}")
    for org, info in stats["orgs"].items():
        print(f"\n  Org {org} ({info['rows']:,} rows)  splits={info['split_counts']}")
        for attack, count in sorted(
            info["attack_distribution"].items(), key=lambda item: (-item[1], item[0])
        ):
            pct = count / info["rows"] * 100 if info["rows"] else 0.0
            print(f"    {attack:<12} {count:>8,} ({pct:5.1f}%)")

    print("\n  Attack-class JSD (family-level non-IID):")
    for pair, value in stats["attack_class_jsd"].items():
        print(f"    {pair}: {value:.4f}")
    print("  Binary-label JSD (benign-vs-attack non-IID):")
    for pair, value in stats["binary_label_jsd"].items():
        print(f"    {pair}: {value:.4f}")
    print("-" * 72)


# CLI -------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create NF-ToN-IoT org CSV partitions")
    parser.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    parser.add_argument(
        "--partition",
        default="attack_family",
        choices=("attack_family", "dirichlet"),
    )
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3)
    parser.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--stats-path", type=Path)
    parser.add_argument("--seed", type=int, default=gs.RANDOM_SEED)
    parser.add_argument("--frac", type=float, default=gs.STRATIFIED_SAMPLE_FRAC)
    parser.add_argument("--min-class-rows", type=int, default=gs.MIN_CLASS_ROWS)
    parser.add_argument(
        "--splits-only",
        action="store_true",
        help="Recompute only the split column from existing org_*.csv files (no resampling).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="Existing partition directory for --splits-only (must differ from --output-dir).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = gs.get_config(args.dataset)
    suffix = gs.partition_label(args.partition, args.dirichlet_alpha)

    output_dir = args.output_dir or (
        cfg.partition_dir(args.data_dir).parent / f"{cfg.name}{suffix}"
    )
    if args.stats_path is not None:
        stats_path = args.stats_path
    elif args.splits_only:
        stats_path = Path(__file__).with_name(
            f"partition_stats-{cfg.name}{suffix}-paper.json"
        )
    else:
        stats_path = Path(__file__).with_name(f"partition_stats-{cfg.name}{suffix}.json")

    if args.splits_only:
        if args.input_dir is None:
            raise ValueError("--splits-only requires --input-dir")
        if args.partition != "attack_family":
            raise ValueError("--splits-only currently supports attack_family only")
        print(f"Recomputing splits only (no resampling) from {args.input_dir} ...")
        _orgs, stats = rebuild_splits_from_dir(
            args.input_dir,
            output_dir,
            cfg,
            seed=args.seed,
            frac=args.frac,
        )
        save_stats(stats, stats_path)
        print_summary(stats)
        print("\nDone.")
        return

    input_csv = cfg.csv_path(args.data_dir)
    if not input_csv.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {input_csv}")
    if not (0 < args.frac <= 1):
        raise ValueError("--frac must be in the range (0, 1]")

    df = load_and_sample(
        input_csv, cfg, frac=args.frac, seed=args.seed, min_class_rows=args.min_class_rows
    )
    df = assign_org(df, mode=args.partition, seed=args.seed, alpha=args.dirichlet_alpha)
    orgs = split_orgs(df)
    orgs = assign_splits(orgs, cfg, seed=args.seed)

    print("\nSaving partitions ...")
    save_partitions(orgs, output_dir)

    stats = compute_stats(
        orgs,
        cfg,
        seed=args.seed,
        frac=args.frac,
        mode=args.partition,
        alpha=args.dirichlet_alpha,
        min_class_rows=args.min_class_rows,
    )
    save_stats(stats, stats_path)
    print_summary(stats)
    print("\nDone.")


if __name__ == "__main__":
    main()
