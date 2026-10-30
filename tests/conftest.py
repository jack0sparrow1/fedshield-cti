"""Shared pytest configuration and fixtures for the FedShield-CTI paper tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT, REPO_ROOT / "graph", REPO_ROOT / "eval" / "m1_cyber"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


@pytest.fixture(scope="session")
def v3_config():
    import graph_schema as gs

    return gs.get_config("NF-ToN-IoT-v3")


@pytest.fixture(scope="session")
def make_org_frame(v3_config):
    """Factory for a small schema-complete NF-ToN-IoT-v3 organization frame.

    Every required column is present. Attack classes receive disjoint,
    increasing timestamp windows so class-conditional ordering is easy to
    assert while global ordering is deliberately not claimed.
    """

    def _make(per_class_rows=None, start_ts: int = 0) -> pd.DataFrame:
        import graph_schema as gs

        per_class_rows = per_class_rows or {"Benign": 70, "dos": 20, "scanning": 10}
        frames = []
        for class_idx, (attack, n_rows) in enumerate(per_class_rows.items()):
            data = pd.DataFrame(
                0.0, index=range(n_rows), columns=list(v3_config.required_cols)
            )
            data[gs.IP_SRC_COL] = [
                f"10.0.{class_idx}.{row % 5 + 1}" for row in range(n_rows)
            ]
            data[gs.IP_DST_COL] = [
                f"10.1.{class_idx}.{row % 7 + 1}" for row in range(n_rows)
            ]
            data["L4_DST_PORT"] = [80 + (row % 3) for row in range(n_rows)]
            data["PROTOCOL"] = 6
            data["L7_PROTO"] = 0
            base = start_ts + class_idx * 1_000_000
            data[v3_config.timestamp_cols[0]] = base + np.arange(n_rows)
            data[gs.ATTACK_COL] = attack
            data[gs.LABEL_COL] = 0 if attack == "Benign" else 1
            frames.append(data)
        return pd.concat(frames, ignore_index=True)

    return _make
