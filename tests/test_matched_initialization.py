"""
Regression tests for seed-specific matched initialization and arm budgets.

Gate 1 requirements covered here:
  * one canonical seed-specific initial state is reused by every organization
    and by both paper arms;
  * initialization is reproducible within a seed and distinct across seeds;
  * the architecture snapshot matches the frozen protocol;
  * local-only runs its epochs with one persistent Adam per organization while
    FedAvg runs rounds x local epochs with a fresh Adam per client per round;
  * both arms consume the same number of local updates.
"""

from __future__ import annotations

import numpy as np

import graph_schema as gs
import paper_common as pc
from graph_builder import build_split_graph, fit_split_preprocessing
from org_partition import _assign_temporal_split

TS = gs.V3_TIMESTAMP_COLS[0]


def test_seed_specific_initialization_is_reproducible():
    _state_1, hash_1, count_1, metadata_1 = pc.make_initial_state(42)
    _state_2, hash_2, count_2, metadata_2 = pc.make_initial_state(42)
    _state_3, hash_3, _count_3, _metadata_3 = pc.make_initial_state(43)

    assert hash_1 == hash_2
    assert count_1 == count_2
    assert metadata_1 == metadata_2
    assert hash_3 != hash_1


def test_architecture_snapshot_matches_frozen_protocol():
    _state, _hash, param_count, metadata = pc.make_initial_state(42)
    node_types, edge_types = metadata
    assert param_count == 256_130
    assert set(node_types) == {"ip", "flow_session", "service"}
    assert len(edge_types) == 6
    assert pc.HIDDEN == 64
    assert pc.HEADS == 4
    assert pc.DROPOUT == 0.5


def test_both_arms_load_the_identical_initial_state(v3_config, make_org_frame):
    init_state, init_hash, _count, _metadata = pc.make_initial_state(42)

    frame = _assign_temporal_split(make_org_frame(), TS, seed=0)
    pre = fit_split_preprocessing(frame, v3_config)
    train_graph = build_split_graph(frame, "train", pre, v3_config)

    # Local-only organization model.
    local_model = pc.build_model_for_metadata(pc.model_metadata(train_graph))
    pc.materialize_and_load(local_model, train_graph, init_state)
    assert pc.state_dict_hash(local_model.state_dict()) == init_hash

    # FedAvg global model (same canonical metadata and state).
    global_model = pc.build_model_for_metadata(pc.model_metadata(train_graph))
    pc.materialize_and_load(global_model, train_graph, init_state)
    assert pc.state_dict_hash(global_model.state_dict()) == init_hash

    for key in init_state:
        assert np.array_equal(
            local_model.state_dict()[key].detach().numpy(),
            global_model.state_dict()[key].detach().numpy(),
        )


def test_arms_run_matched_update_budgets_and_fedavg_validates(
    v3_config, make_org_frame
):
    init_state, _init_hash, _count, _metadata = pc.make_initial_state(42)

    train_graphs = {}
    val_graphs = {}
    for org in gs.ORG_IDS:
        frame = _assign_temporal_split(
            make_org_frame(
                per_class_rows={"Benign": 40, "dos": 20, "scanning": 10},
                start_ts=ord(org) * 1000,
            ),
            TS,
            seed=0,
        )
        pre = fit_split_preprocessing(frame, v3_config)
        train_graphs[org] = build_split_graph(frame, "train", pre, v3_config)
        val_graphs[org] = build_split_graph(frame, "val", pre, v3_config)

    local_epochs = 2
    local_models, local_diag = pc.train_local_only(
        train_graphs,
        init_state,
        val_graphs=val_graphs,
        epochs=local_epochs,
        device="cpu",
    )
    assert set(local_models) == set(gs.ORG_IDS)
    for org in gs.ORG_IDS:
        diag = local_diag[org]
        assert diag["optimizer_steps"] == local_epochs
        assert "persistent" in diag["optimizer"]
        assert diag["val"] is not None

    fed_rounds, fed_local_epochs = 2, 1
    _global_model, fed_info = pc.fedavg_train(
        train_graphs,
        init_state,
        val_graphs=val_graphs,
        rounds=fed_rounds,
        local_epochs=fed_local_epochs,
        device="cpu",
    )
    assert fed_info["optimizer_steps_per_org"] == fed_rounds * fed_local_epochs
    assert fed_info["optimizer_steps_per_org"] == local_epochs
    assert "fresh" in fed_info["optimizer"]
    # Round-1 validation exercises the nested val-graph evaluation path.
    assert fed_info["round_info"][0]["val"]["organization_mean_f1"] is not None
    assert fed_info["round_info"][-1]["round"] == fed_rounds
