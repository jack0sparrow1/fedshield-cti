"""
Regression tests for the frozen class-conditional sequential temporal split.

Protocol: within each organization x Attack category (including Benign), rows
are sorted by FLOW_START_MILLISECONDS ascending with the stable source row index
as tie-breaker, then cut 70/10/20 into train/val/test. No shuffling.

These tests also pin the documented limitation: the split does not imply global
chronological ordering or a common future test window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import graph_schema as gs
from org_partition import _assign_temporal_split, assign_splits
from verify_splits import audit_partition_dir

TS = gs.V3_TIMESTAMP_COLS[0]
SPLITS = ("train", "val", "test")


def _single_class_frame(timestamps, attack: str = "dos", label: int = 1) -> pd.DataFrame:
    return pd.DataFrame(
        {
            gs.ATTACK_COL: attack,
            gs.LABEL_COL: label,
            TS: timestamps,
        }
    )


def test_per_class_chronology_ratios_and_row_count(v3_config, make_org_frame):
    frame = make_org_frame()
    out = _assign_temporal_split(frame, TS, seed=0)

    assert len(out) == len(frame)
    assert set(out["split"].unique()) <= set(SPLITS)

    for _attack, grp in out.groupby(gs.ATTACK_COL, sort=True):
        tr = grp.loc[grp["split"] == "train", TS]
        va = grp.loc[grp["split"] == "val", TS]
        te = grp.loc[grp["split"] == "test", TS]
        n = len(grp)
        assert len(tr) == int(n * 0.7)
        assert len(va) == int(n * 0.1)
        assert len(tr) + len(va) + len(te) == n
        assert len(tr) > 0 and len(va) > 0 and len(te) > 0
        assert float(tr.max()) <= float(va.min())
        assert float(va.max()) <= float(te.min())


def test_stable_row_index_breaks_timestamp_ties(v3_config):
    # Identical timestamps: the stable source row index decides the order.
    frame = _single_class_frame([1000] * 100)
    out = _assign_temporal_split(frame, TS, seed=0)
    expected = ["train"] * 70 + ["val"] * 10 + ["test"] * 20
    assert out["split"].tolist() == expected


def test_timestamps_dominate_source_row_index(v3_config):
    # Row 0 is the latest flow, so it must land in test despite its index.
    timestamps = [9, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    frame = _single_class_frame(timestamps)
    out = _assign_temporal_split(frame, TS, seed=0)
    by_ts = dict(zip(timestamps, out["split"]))
    assert by_ts[9] == "test"
    assert by_ts[8] == "test"
    assert by_ts[7] == "val"
    assert all(by_ts[t] == "train" for t in range(7))


def test_splitter_is_deterministic_and_ignores_seed(v3_config, make_org_frame):
    frame = make_org_frame()
    a = _assign_temporal_split(frame, TS, seed=0)["split"].to_numpy()
    b = _assign_temporal_split(frame, TS, seed=0)["split"].to_numpy()
    c = _assign_temporal_split(frame, TS, seed=999)["split"].to_numpy()
    assert np.array_equal(a, b)
    assert np.array_equal(a, c)


def test_class_conditional_is_not_global_chronology(v3_config, make_org_frame):
    # Class windows are interleaved: per-class order holds, but the global
    # train maximum is later than the global validation minimum. This is the
    # documented limitation, not a failure.
    frame = make_org_frame(
        per_class_rows={"Benign": 100, "dos": 100},
        start_ts=0,
    )
    # Move the dos window before the benign window so row order and class
    # order disagree globally.
    dos_mask = frame[gs.ATTACK_COL] == "dos"
    frame.loc[dos_mask, TS] = np.arange(int(dos_mask.sum()))
    frame.loc[~dos_mask, TS] = 10_000 + np.arange(int((~dos_mask).sum()))

    out = _assign_temporal_split(frame, TS, seed=0)
    for _attack, grp in out.groupby(gs.ATTACK_COL):
        tr = grp.loc[grp["split"] == "train", TS]
        va = grp.loc[grp["split"] == "val", TS]
        te = grp.loc[grp["split"] == "test", TS]
        assert tr.max() <= va.min()
        assert va.max() <= te.min()

    global_train_max = out.loc[out["split"] == "train", TS].max()
    global_val_min = out.loc[out["split"] == "val", TS].min()
    assert global_train_max > global_val_min


def test_organizations_are_split_independently(v3_config, make_org_frame):
    org_a = make_org_frame()
    org_b = make_org_frame(
        per_class_rows={"Benign": 30, "ddos": 40, "backdoor": 10}, start_ts=5_000
    )
    first = assign_splits({"A": org_a.copy(), "B": org_b.copy()}, v3_config, seed=0)
    mutated_b = org_b.copy()
    mutated_b.loc[mutated_b.index[:5], gs.LABEL_COL] = 1
    second = assign_splits({"A": org_a.copy(), "B": mutated_b}, v3_config, seed=0)
    assert np.array_equal(
        first["A"]["split"].to_numpy(), second["A"]["split"].to_numpy()
    )


def test_real_partition_audit_passes():
    from pathlib import Path

    partition_dir = (
        Path(__file__).resolve().parents[1] / "data" / "partitions" / "NF-ToN-IoT-v3"
    )
    if not partition_dir.exists():
        import pytest

        pytest.skip(f"real partition directory not available: {partition_dir}")

    cfg = gs.get_config("NF-ToN-IoT-v3")
    report = audit_partition_dir(partition_dir, cfg)

    assert report["ok"] is True
    assert report["total_rows"] == 826_309
    for org, rec in report["organizations"].items():
        assert rec["checks"]["per_class_order_ok"], org
        assert rec["checks"]["binary_coverage_ok"], org
        assert rec["checks"]["reproducible_from_timestamps"], org
        for attack, class_rec in rec["per_class"].items():
            assert class_rec["train_before_val"], (org, attack)
            assert class_rec["val_before_test"], (org, attack)
