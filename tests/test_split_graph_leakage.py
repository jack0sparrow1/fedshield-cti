"""
Regression tests for split-isolated graph construction.

Gate 1 requirements covered here:
  * the train graph contains only train flow IDs;
  * validation/test flow IDs never appear in the train graph;
  * mutating validation/test rows (features, IPs, services, labels, timestamps)
    does not change the train graph;
  * all preprocessing (flow/IP/service scalers, service vocabulary) is fitted on
    train only;
  * every node and edge type is present for schema consistency;
  * real saved split graphs are disjoint and declare fit_split="train".
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import graph_schema as gs
from graph_builder import (
    OTHER_PORT,
    UNKNOWN_PROTOCOL,
    _map_service_keys,
    build_split_graph,
    fit_split_preprocessing,
    graph_fingerprint,
)
from org_partition import _assign_temporal_split

TS = gs.V3_TIMESTAMP_COLS[0]
SPLIT_NAMES = ("train", "val", "test")
NODE_TYPES = {"ip", "flow_session", "service"}
EDGE_TYPES = {
    ("ip", "communicates_with", "ip"),
    ("ip", "generates", "flow_session"),
    ("flow_session", "uses", "service"),
    ("ip", "rev_communicates_with", "ip"),
    ("flow_session", "rev_generates", "ip"),
    ("service", "rev_uses", "flow_session"),
}


def _build_org(cfg, frame):
    frame = _assign_temporal_split(frame, TS, seed=0)
    pre = fit_split_preprocessing(frame, cfg)
    graphs = {split: build_split_graph(frame, split, pre, cfg) for split in SPLIT_NAMES}
    return frame, pre, graphs


def test_train_graph_contains_only_train_flow_ids(v3_config, make_org_frame):
    frame, _pre, graphs = _build_org(v3_config, make_org_frame())

    train_ids = set(graphs["train"]["flow_session"].flow_id.tolist())
    expected_train_ids = set(frame.index[frame["split"] == "train"].tolist())
    assert train_ids == expected_train_ids

    for split in ("val", "test"):
        other_ids = set(graphs[split]["flow_session"].flow_id.tolist())
        assert other_ids.isdisjoint(train_ids)
        assert other_ids == set(frame.index[frame["split"] == split].tolist())


def test_flow_id_is_stable_source_row_index(v3_config, make_org_frame):
    frame, _pre, graphs = _build_org(v3_config, make_org_frame())
    for split in SPLIT_NAMES:
        expected = frame.index[frame["split"] == split].tolist()
        actual = graphs[split]["flow_session"].flow_id.tolist()
        assert actual == expected


def test_mutating_val_test_cannot_change_train_graph(v3_config, make_org_frame):
    frame, pre, graphs = _build_org(v3_config, make_org_frame())
    before = graph_fingerprint(graphs["train"])

    mutated = frame.copy()
    heldout = mutated["split"] != "train"
    assert heldout.any()
    for col in v3_config.flow_feature_cols:
        mutated.loc[heldout, col] = 12_345.0
    mutated.loc[heldout, gs.IP_SRC_COL] = "192.0.2.99"
    mutated.loc[heldout, gs.IP_DST_COL] = "192.0.2.100"
    mutated.loc[heldout, "L4_DST_PORT"] = 55_555
    mutated.loc[heldout, "L7_PROTO"] = 999
    mutated.loc[heldout, TS] = mutated.loc[heldout, TS] + 10**9
    mutated.loc[heldout, gs.LABEL_COL] = 1 - mutated.loc[heldout, gs.LABEL_COL]
    mutated.loc[heldout, gs.ATTACK_COL] = "ddos"

    mutated_pre = fit_split_preprocessing(mutated, v3_config)
    rebuilt = build_split_graph(mutated, "train", mutated_pre, v3_config)

    assert graph_fingerprint(rebuilt) == before
    assert np.array_equal(pre["flow_mu"], mutated_pre["flow_mu"])
    assert np.array_equal(pre["flow_sd"], mutated_pre["flow_sd"])
    assert np.array_equal(pre["ip_mu"], mutated_pre["ip_mu"])
    assert np.array_equal(pre["ip_sd"], mutated_pre["ip_sd"])
    assert pre["keep_set"] == mutated_pre["keep_set"]
    assert pre["service_keys"] == mutated_pre["service_keys"]


def test_validation_only_service_maps_to_unknown_bucket(v3_config, make_org_frame):
    frame = make_org_frame()
    frame = _assign_temporal_split(frame, TS, seed=0)
    # Introduce a validation-only port and protocol combination.
    val_mask = frame["split"] == "val"
    frame.loc[val_mask, "L4_DST_PORT"] = 55_555
    frame.loc[val_mask, "PROTOCOL"] = 6

    pre = fit_split_preprocessing(frame, v3_config)
    assert 55_555 not in pre["keep_set"]

    val_part = frame[frame["split"] == "val"]
    mapped = _map_service_keys(val_part, pre["keep_set"], pre["service_keys"])
    assert all(key in pre["service_keys"] for key in mapped)
    assert (55_555, 6) not in mapped
    assert (OTHER_PORT, UNKNOWN_PROTOCOL) in pre["service_keys"]


def test_all_node_and_edge_types_present(v3_config, make_org_frame):
    _frame, _pre, graphs = _build_org(
        v3_config,
        make_org_frame(per_class_rows={"Benign": 35, "dos": 15, "scanning": 10}),
    )
    for split, graph in graphs.items():
        assert set(graph.node_types) == NODE_TYPES | {"mitre_technique"}, split
        assert "mitre_technique" not in {
            node for edge in graph.edge_types for node in (edge[0], edge[2])
        }
        assert set(graph.edge_types) == EDGE_TYPES, split
        for edge_type in EDGE_TYPES:
            edge_index = graph[edge_type].edge_index
            assert edge_index.shape[0] == 2
        assert graph.split_name == split
        assert graph.fit_split == "train"


def test_real_split_graphs_are_disjoint_and_train_fitted():
    repo_root = Path(__file__).resolve().parents[1]
    graph_dir = repo_root / "data" / "graphs" / "NF-ToN-IoT-v3"
    stats_path = graph_dir / "graph_stats.json"
    if not graph_dir.exists() or not stats_path.exists():
        pytest.skip(f"real split graphs not available: {graph_dir}")

    import torch

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["fit_split"] == "train"
    assert stats["split_protocol"] == "class_conditional_sequential_temporal"

    ids = {}
    for split in SPLIT_NAMES:
        graph = torch.load(
            graph_dir / f"org_a_{split}.pt", weights_only=False
        )
        assert graph.fit_split == "train"
        assert graph.split_name == split
        ids[split] = set(graph["flow_session"].flow_id.tolist())
        assert len(ids[split]) == graph["flow_session"].num_nodes
        assert (
            len(ids[split])
            == stats["organizations"]["A"]["splits"][split]["rows"]
        )
    assert ids["train"].isdisjoint(ids["val"])
    assert ids["train"].isdisjoint(ids["test"])
    assert ids["val"].isdisjoint(ids["test"])
