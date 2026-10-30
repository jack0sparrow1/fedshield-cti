"""
Regression tests for the frozen metric definitions.

Primary metric: ``organization_mean_f1`` = unweighted mean of the three
per-organization attack-positive test F1 values. Secondary: pooled
attack-positive F1 and conventional two-class macro F1 over pooled predictions.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import f1_score

import graph_schema as gs
import paper_common as pc


def test_organization_mean_f1_is_unweighted():
    per_org = {
        "A": {"f1": 1.0, "n": 100_000},
        "B": {"f1": 0.0, "n": 10},
        "C": {"f1": 0.5, "n": 5},
    }
    assert pc.organization_mean_f1(per_org) == pytest.approx(0.5)

    # A support-weighted mean would be dominated by organization A and must
    # not be reported as the primary number.
    support_weighted = sum(per_org[o]["f1"] * per_org[o]["n"] for o in per_org) / sum(
        per_org[o]["n"] for o in per_org
    )
    assert support_weighted != pytest.approx(0.5, abs=1e-3)
    assert list(per_org) == list(gs.ORG_IDS)


def test_attack_positive_f1_uses_pos_label_one():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 0])
    metrics = pc.metrics_from_arrays(y_true, y_pred, np.array([0.1, 0.2, 0.8, 0.4]))
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(0.5)


def test_class_macro_f1_is_conventional_two_class_macro():
    y_true = np.array([0, 0, 0, 1])
    y_pred = np.array([0, 0, 1, 1])
    # Class 0 F1 = 0.8, class 1 F1 = 2/3 -> macro = 11/15.
    # The attack-positive F1 is 2/3, so the two secondary numbers differ.
    assert pc.class_macro_f1(y_true, y_pred) == pytest.approx(11 / 15)
    assert f1_score(y_true, y_pred, pos_label=1, zero_division=0) == pytest.approx(
        2 / 3
    )


def test_zero_division_policy_for_all_benign_predictions():
    y_true = np.array([0, 0, 1])
    y_pred = np.zeros(3, dtype=int)
    metrics = pc.metrics_from_arrays(y_true, y_pred, np.array([0.1, 0.2, 0.3]))
    assert metrics["f1"] == 0.0
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["n"] == 3
    assert metrics["benign_n"] == 2
    assert metrics["attack_n"] == 1


def test_pooled_f1_is_not_the_organization_mean():
    # Organization A is large and mostly benign with a strong attack F1; B is
    # small with a weak attack F1. Pooled F1 is dominated by A, while the
    # organizational mean weights both equally.
    y_true_a = np.array([0] * 90 + [1] * 10)
    y_pred_a = np.array([0] * 90 + [1] * 10)
    prob_a = np.array([0.1] * 90 + [0.9] * 10)
    y_true_b = np.array([0] * 5 + [1] * 5)
    y_pred_b = np.array([1] * 5 + [0] * 5)
    prob_b = np.array([0.9] * 5 + [0.1] * 5)

    per_org = {
        "A": pc.metrics_from_arrays(y_true_a, y_pred_a, prob_a),
        "B": pc.metrics_from_arrays(y_true_b, y_pred_b, prob_b),
        "C": pc.metrics_from_arrays(y_true_a, y_pred_a, prob_a),
    }
    org_mean = pc.organization_mean_f1(per_org)

    y_true = np.concatenate([y_true_a, y_true_b, y_true_a])
    y_pred = np.concatenate([y_pred_a, y_pred_b, y_pred_a])
    y_prob = np.concatenate([prob_a, prob_b, prob_a])
    pooled = pc.metrics_from_arrays(y_true, y_pred, y_prob)

    assert pooled["f1"] == pytest.approx(
        f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    )
    assert pooled["f1"] > org_mean
    assert org_mean == pytest.approx((1.0 + 0.0 + 1.0) / 3)


def test_protocol_declares_matched_update_budgets():
    meta = pc.protocol_metadata()
    assert meta["local_only_epochs"] == 90
    assert meta["fedavg_rounds"] == 30
    assert meta["fedavg_local_epochs"] == 3
    assert (
        meta["fedavg_rounds"] * meta["fedavg_local_epochs"]
        == meta["local_only_epochs"]
        == meta["total_local_updates_per_org"]
    )
    assert tuple(meta["seed_list"]) == (42, 43, 44, 45, 46)
    assert "organization_mean_f1" in meta["primary_metric"]
    assert "pooled_f1" in meta["secondary_metrics"]
