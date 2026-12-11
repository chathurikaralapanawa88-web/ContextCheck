import itertools

import numpy as np
import pytest

from contextcheck.metrics import (
    confidence_risk_coverage_curve,
    expected_calibration_error,
    forced_metrics,
    select_forced_threshold,
)
from contextcheck.selective import (
    ABSTAIN,
    ACCEPT,
    FLAG,
    SelectiveThresholds,
    select_asymmetric_thresholds,
    selective_decisions,
    selective_metrics,
)


def test_threshold_boundaries_are_explicit():
    thresholds = SelectiveThresholds(lower=0.3, upper=0.7)
    scores = np.array([0.0, 0.2999999, 0.3, 0.5, 0.7, 0.7000001, 1.0])
    assert selective_decisions(scores, thresholds).tolist() == [
        ACCEPT, ACCEPT, ABSTAIN, ABSTAIN, ABSTAIN, FLAG, FLAG,
    ]


def test_equal_thresholds_abstain_only_at_the_shared_value():
    thresholds = SelectiveThresholds(lower=0.5, upper=0.5)
    assert selective_decisions(np.array([0.49, 0.5, 0.51]), thresholds).tolist() == [ACCEPT, ABSTAIN, FLAG]


def test_inverted_thresholds_are_rejected():
    with pytest.raises(ValueError):
        SelectiveThresholds(lower=0.8, upper=0.2)


def test_selective_metrics_hand_computed():
    labels = np.array([False, False, True, True, False, True])
    decisions = np.array([ACCEPT, ACCEPT, FLAG, ACCEPT, ABSTAIN, ABSTAIN], dtype=object)
    m = selective_metrics(labels, decisions)
    assert (m["accept_count"], m["flag_count"], m["abstain_count"]) == (3, 1, 2)
    assert m["false_accept_count"] == 1 and m["false_flag_count"] == 0
    assert m["coverage"] == pytest.approx(4 / 6)
    assert m["selective_risk"] == pytest.approx(1 / 4)
    assert m["abstention_rate"] == pytest.approx(2 / 6)
    assert m["human_review_workload"] == pytest.approx((1 + 2) / 6)
    assert m["accepted_error_rate"] == pytest.approx(1 / 3)
    # Workload and abstention are different quantities.
    assert m["human_review_workload"] != m["abstention_rate"]


def test_false_flag_counts_originals_that_were_flagged():
    labels = np.array([False, True])
    decisions = np.array([FLAG, FLAG], dtype=object)
    m = selective_metrics(labels, decisions)
    assert m["false_flag_count"] == 1 and m["selective_risk"] == pytest.approx(0.5)


def test_zero_coverage_is_explicit_not_a_division_error():
    labels = np.array([True, False, True])
    m = selective_metrics(labels, np.array([ABSTAIN] * 3, dtype=object))
    assert m["coverage"] == 0.0 and m["zero_coverage"] is True
    assert m["selective_risk"] is None and m["accepted_error_rate"] is None
    assert m["human_review_workload"] == 1.0 and m["abstention_rate"] == 1.0


def test_infeasible_target_is_reported_honestly():
    # Scores are perfectly inverted, so every non-empty region has 100% error.
    scores = np.array([0.2, 0.3, 0.7, 0.8])
    labels = np.array([True, True, False, False])
    result = select_asymmetric_thresholds(scores, labels, 0.05)
    assert result.feasible is False and result.thresholds is None
    assert result.validation_metrics["coverage"] == 0.0
    assert result.validation_metrics["abstain_count"] == 4
    assert selective_decisions(scores, result.thresholds).tolist() == [ABSTAIN] * 4


def _brute_force_best_coverage(scores, labels, target):
    values = np.unique(scores)
    mids = (values[1:] + values[:-1]) / 2
    candidates = np.unique(np.concatenate(([0.0, 1.0, -1e-9, 1 + 1e-9], values, mids)))
    best = 0
    for lower, upper in itertools.product(candidates, candidates):
        if lower > upper:
            continue
        m = selective_metrics(labels, selective_decisions(scores, SelectiveThresholds(lower, upper)))
        covered = m["accept_count"] + m["flag_count"]
        if covered and (m["false_accept_count"] + m["false_flag_count"]) <= target * covered + 1e-12:
            best = max(best, covered)
    return best


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("target", [0.05, 0.10, 0.25])
def test_threshold_search_matches_brute_force(seed, target):
    rng = np.random.default_rng(seed)
    labels = rng.random(14) < 0.5
    scores = np.round(np.clip(0.5 * labels + rng.normal(0.25, 0.25, 14), 0, 1), 1)  # ties on purpose
    if labels.all() or not labels.any():
        labels[0], labels[1] = True, False
    result = select_asymmetric_thresholds(scores, labels, target)
    expected = _brute_force_best_coverage(scores, labels, target)
    achieved = result.validation_metrics["accept_count"] + result.validation_metrics["flag_count"]
    assert achieved == expected
    if result.feasible:
        assert result.validation_metrics["selective_risk"] <= target + 1e-12
        assert result.thresholds.lower <= result.thresholds.upper
    else:
        assert expected == 0


def test_selected_thresholds_never_split_tied_scores():
    scores = np.array([0.1, 0.1, 0.1, 0.9, 0.9, 0.5])
    labels = np.array([False, False, False, True, True, True])
    result = select_asymmetric_thresholds(scores, labels, 0.05)
    decisions = selective_decisions(scores, result.thresholds)
    assert len(set(decisions[:3])) == 1 and len(set(decisions[3:5])) == 1


def test_forced_threshold_matches_brute_force_and_uses_validation_criterion():
    rng = np.random.default_rng(5)
    labels = rng.random(40) < 0.5
    scores = np.round(np.clip(0.4 * labels + rng.normal(0.3, 0.2, 40), 0, 1), 2)
    selected = select_forced_threshold(scores, labels)
    values = np.unique(scores)
    candidates = np.concatenate(([values[0]], (values[1:] + values[:-1]) / 2, [values[-1] + 1e-6]))

    def balanced(t):
        predicted = scores >= t
        return (predicted[labels].mean() + (~predicted[~labels]).mean()) / 2

    assert balanced(selected["threshold"]) == pytest.approx(max(balanced(t) for t in candidates))
    assert selected["validation_balanced_accuracy"] == pytest.approx(balanced(selected["threshold"]))
    assert "validation" in selected["criterion"]


def test_forced_metrics_confusion_matrix():
    labels = np.array([True, True, False, False])
    scores = np.array([0.9, 0.4, 0.6, 0.1])
    m = forced_metrics(labels, scores, 0.5)
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["accuracy"] == 0.5 and m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["specificity"] == 0.5 and m["f1"] == 0.5
    assert 0.0 <= m["roc_auc"] <= 1.0


def test_ece_is_zero_for_perfect_calibration_and_large_for_overconfidence():
    labels = np.array([False] * 50 + [True] * 50)
    assert expected_calibration_error(np.where(labels, 1.0, 0.0), labels) == pytest.approx(0.0)
    assert expected_calibration_error(np.full(100, 0.99), labels) == pytest.approx(0.49, abs=1e-9)


def test_confidence_curve_and_aurc_are_distinct_from_operating_points():
    scores = np.array([0.05, 0.1, 0.9, 0.95, 0.55])
    labels = np.array([False, False, True, True, False])
    curve = confidence_risk_coverage_curve(scores, labels, 0.5)
    assert curve["coverage"][-1] == 1.0
    assert curve["risk"][-1] == pytest.approx(1 / 5)
    assert 0.0 <= curve["aurc"] <= 1.0
    assert curve["risk"][0] == 0.0
