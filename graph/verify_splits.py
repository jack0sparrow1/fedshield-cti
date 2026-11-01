"""
Read-only temporal-split audit for FedShield-CTI organization partitions.

Checks the frozen paper protocol:

  * split unit is organization x Attack category (including benign traffic);
  * within each unit, train -> validation -> test is sequential by
    ``FLOW_START_MILLISECONDS`` with a stable source-row-index tie-breaker;
  * the stored ``split`` column is exactly reproducible from the timestamps;
  * every organization/split has both benign and attack flows.

The script never writes to the partition directory. It exits non-zero if any
acceptance check fails.

Example:
  python graph/verify_splits.py --partition-dir data/partitions/NF-ToN-IoT-v3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

try:
    import graph_schema as gs
    from org_partition import SPLIT_RATIOS, assign_splits
except ImportError:  # pragma: no cover - package-style imports
    from . import graph_schema as gs
    from .org_partition import SPLIT_RATIOS, assign_splits

ATTACK_COL = gs.ATTACK_COL
LABEL_COL = gs.LABEL_COL
ORG_IDS = gs.ORG_IDS
SPLIT_NAMES = ("train", "val", "test")


def _sha256_column(values) -> str:
    payload = "\n".join(str(v) for v in values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _ordered_bounds(grp: pd.DataFrame, split: str, ts_col: str):
    part = grp[grp["split"] == split][ts_col]
    if part.empty:
        return None, None
    return float(part.min()), float(part.max())


def audit_org(data: pd.DataFrame, org: str, cfg: gs.DatasetConfig) -> Dict:
    ts_col = cfg.timestamp_cols[0]
    rec: Dict = {
        "organization": org,
        "rows": int(len(data)),
        "split_counts": {str(k): int(v) for k, v in data["split"].value_counts().items()},
        "binary_by_split": {},
        "per_class": {},
        "checks": {},
    }

    for split in SPLIT_NAMES:
        part = data[data["split"] == split]
        rec["binary_by_split"][split] = {
            "benign": int((part[LABEL_COL] == 0).sum()),
            "attack": int((part[LABEL_COL] == 1).sum()),
        }

    order_ok = True
    for attack, grp in data.groupby(ATTACK_COL, sort=True):
        tr_min, tr_max = _ordered_bounds(grp, "train", ts_col)
        va_min, va_max = _ordered_bounds(grp, "val", ts_col)
        te_min, te_max = _ordered_bounds(grp, "test", ts_col)
        train_before_val = (
            tr_max is not None and va_min is not None and tr_max <= va_min
        )
        val_before_test = (
            va_max is not None and te_min is not None and va_max <= te_min
        )
        class_ok = bool(train_before_val and val_before_test)
        order_ok = order_ok and class_ok
        rec["per_class"][str(attack)] = {
            "n": int(len(grp)),
            "split_counts": {
                split: int((grp["split"] == split).sum()) for split in SPLIT_NAMES
            },
            "train_min": tr_min,
            "train_max": tr_max,
            "val_min": va_min,
            "val_max": va_max,
            "test_min": te_min,
            "test_max": te_max,
            "train_before_val": bool(train_before_val),
            "val_before_test": bool(val_before_test),
            "order_ok": class_ok,
        }

    coverage = {
        split: {
            "benign": rec["binary_by_split"][split]["benign"],
            "attack": rec["binary_by_split"][split]["attack"],
        }
        for split in SPLIT_NAMES
    }
    coverage_ok = all(
        coverage[split]["benign"] > 0 and coverage[split]["attack"] > 0
        for split in SPLIT_NAMES
    )

    # Recompute the stored split from timestamps. The source row index is the
    # stable tie-breaker; reading the CSV preserves row order.
    no_split = data.drop(columns=["split"]).reset_index(drop=True)
    expected = assign_splits({org: no_split}, cfg, seed=0)[org]["split"].to_numpy()
    actual = data["split"].astype(str).to_numpy()
    deterministic = bool(np.array_equal(expected, actual))

    global_tr_max = float(data[data["split"] == "train"][ts_col].max())
    global_va = data[data["split"] == "val"][ts_col]
    global_te = data[data["split"] == "test"][ts_col]
    global_overlap = bool(
        global_tr_max > float(global_va.min())
        or float(global_va.max()) > float(global_te.min())
    )

    rec["checks"] = {
        "per_class_order_ok": bool(order_ok),
        "binary_coverage_ok": bool(coverage_ok),
        "reproducible_from_timestamps": deterministic,
        "global_chronology_claimed": False,
        "global_timestamp_overlap_present": global_overlap,
        "split_hash": _sha256_column(actual),
    }
    rec["ok"] = bool(order_ok and coverage_ok and deterministic)
    return rec


def audit_partition_dir(partition_dir: Path, cfg: gs.DatasetConfig) -> Dict:
    partition_dir = Path(partition_dir)
    if not partition_dir.is_dir():
        raise FileNotFoundError(f"Partition directory not found: {partition_dir}")

    report: Dict = {
        "partition_dir": str(partition_dir),
        "dataset": cfg.name,
        "split_unit": "organization x Attack category (including Benign)",
        "split_ratios": SPLIT_RATIOS,
        "ordering": "timestamp ascending; stable source row index ascending as tie-breaker",
        "organizations": {},
    }
    total = 0
    for org in ORG_IDS:
        path = partition_dir / f"org_{org.lower()}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Partition CSV not found: {path}")
        data = pd.read_csv(path)
        cfg.validate_columns(data.columns)
        if "split" not in data.columns:
            raise ValueError(f"{path} has no 'split' column")
        bad = set(data["split"].astype(str).unique()) - set(SPLIT_NAMES)
        if bad:
            raise ValueError(f"{path} has unknown split values: {sorted(bad)}")
        report["organizations"][org] = audit_org(data, org, cfg)
        total += len(data)

    report["total_rows"] = total
    report["ok"] = all(r["ok"] for r in report["organizations"].values())
    report["limitation"] = (
        "Class-conditional sequential splitting does not imply global chronological "
        "ordering or a common future test window across organizations/classes."
    )
    return report


def print_report(report: Dict) -> None:
    print(f"\nSplit audit: {report['partition_dir']}  ({report['total_rows']:,} rows)")
    print("-" * 78)
    for org, rec in report["organizations"].items():
        checks = rec["checks"]
        status = "OK" if rec["ok"] else "FAIL"
        print(f"Org {org}: {status}  rows={rec['rows']:,}  splits={rec['split_counts']}")
        print(
            "  per-class order={per_class_order_ok}  binary coverage={binary_coverage_ok}  "
            "reproducible={reproducible_from_timestamps}  global overlap={global_timestamp_overlap_present}".format(
                **checks
            )
        )
        for split in SPLIT_NAMES:
            b = rec["binary_by_split"][split]
            print(f"    {split:<5} benign={b['benign']:>7,} attack={b['attack']:>7,}")
    print("-" * 78)
    print(f"Overall: {'PASS' if report['ok'] else 'FAIL'}")
    print(report["limitation"])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit FedShield-CTI temporal splits (read-only)")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition-dir", type=Path, required=True)
    p.add_argument("--json-out", type=Path)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = gs.get_config(args.dataset)
    if not cfg.has_timestamps:
        raise ValueError(f"{cfg.name} has no timestamp columns; temporal audit is invalid")
    report = audit_partition_dir(args.partition_dir, cfg)
    print_report(report)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote {args.json_out}")
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
