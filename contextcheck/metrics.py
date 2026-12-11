from collections.abc import Iterable
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def classification_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    mismatch_probabilities: np.ndarray,
) -> dict[str, float]:
    return {
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "roc_auc": float(roc_auc_score(labels, mismatch_probabilities)),
        "brier_score": float(brier_score_loss(labels, mismatch_probabilities)),
    }


def risk_coverage(
    labels: np.ndarray,
    predictions: np.ndarray,
    confidence: np.ndarray,
    thresholds: Iterable[float],
) -> list[dict[str, float]]:
    points: list[dict[str, float]] = []
    for threshold in thresholds:
        accepted = confidence >= threshold
        coverage = float(accepted.mean())
        risk = float((predictions[accepted] != labels[accepted]).mean()) if accepted.any() else float("nan")
        points.append({"threshold": float(threshold), "coverage": coverage, "risk": risk})
    return points


def select_forced_threshold(scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Pick the forced-classification threshold on VALIDATION scores only.

    Criterion: maximize balanced accuracy (mean of recall and specificity) over
    midpoints between distinct sorted scores. Mismatch is predicted when score >= t.
    The first (lowest-threshold) maximizer wins ties.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    if scores.shape != labels.shape or scores.ndim != 1 or scores.size == 0:
        raise ValueError("scores and labels must be equal-length non-empty vectors")
    positives_total = int(labels.sum())
    negatives_total = labels.size - positives_total
    if positives_total == 0 or negatives_total == 0:
        raise ValueError("both classes are required to select a threshold")
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order].astype(np.int64)
    inner = np.flatnonzero(sorted_scores[1:] > sorted_scores[:-1]) + 1
    cuts = np.concatenate(([0], inner, [scores.size]))
    positive_prefix = np.concatenate(([0], np.cumsum(sorted_labels)))[cuts]
    negative_prefix = cuts - positive_prefix
    # Predicted mismatch = items at or above the cut.
    recall = (positives_total - positive_prefix) / positives_total
    specificity = negative_prefix / negatives_total
    balanced = (recall + specificity) / 2.0
    best = int(np.argmax(balanced))
    cut = int(cuts[best])
    if cut == 0:
        threshold = float(sorted_scores[0])
    elif cut == scores.size:
        threshold = float(np.nextafter(sorted_scores[-1], 2.0))
    else:
        threshold = float((sorted_scores[cut - 1] + sorted_scores[cut]) / 2.0)
        if not sorted_scores[cut - 1] < threshold <= sorted_scores[cut]:
            threshold = float(sorted_scores[cut])
    return {
        "threshold": threshold,
        "criterion": "maximize validation balanced accuracy; predict mismatch when score >= threshold",
        "validation_balanced_accuracy": float(balanced[best]),
    }


def forced_metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Forced binary metrics. Positive class = falsified (mismatch)."""
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=np.float64)
    predictions = scores >= threshold
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(labels, predictions, labels=[False, True]).ravel())
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )
    both_classes = labels.any() and (~labels).any()
    return {
        "n": int(labels.size),
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / labels.size),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "roc_auc": float(roc_auc_score(labels, scores)) if both_classes else None,
        "average_precision": float(average_precision_score(labels, scores)) if both_classes else None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def reliability_bins(
    probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> list[dict[str, Any]]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.clip(np.digitize(probabilities, edges[1:-1], right=False), 0, n_bins - 1)
    bins = []
    for index in range(n_bins):
        mask = indices == index
        count = int(mask.sum())
        bins.append(
            {
                "bin": index,
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "count": count,
                "mean_predicted": float(probabilities[mask].mean()) if count else None,
                "observed_rate": float(labels[mask].mean()) if count else None,
            }
        )
    return bins


def expected_calibration_error(
    probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """Equal-width-bin ECE on P(mismatch)."""
    total = len(labels)
    ece = 0.0
    for item in reliability_bins(probabilities, labels, n_bins):
        if item["count"]:
            ece += item["count"] / total * abs(item["observed_rate"] - item["mean_predicted"])
    return float(ece)


def probability_metrics(
    probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> dict[str, float]:
    return {
        "brier_score": float(brier_score_loss(np.asarray(labels).astype(bool), probabilities)),
        "ece": expected_calibration_error(probabilities, labels, n_bins),
        "ece_bins": n_bins,
    }


def confidence_risk_coverage_curve(
    scores: np.ndarray, labels: np.ndarray, forced_threshold: float
) -> dict[str, Any]:
    """Confidence-ranked risk-coverage diagnostic (NOT an asymmetric operating point).

    Confidence = |score - forced_threshold|. Cases are accepted in decreasing
    confidence; ties keep input order. Risk at coverage k/n is the error rate of the
    forced predictions among the k most confident cases. AURC = mean of those risks.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    predictions = scores >= forced_threshold
    confidence = np.abs(scores - forced_threshold)
    order = np.argsort(-confidence, kind="stable")
    errors = (predictions != labels)[order].astype(np.float64)
    count = np.arange(1, errors.size + 1)
    risk = np.cumsum(errors) / count
    return {
        "coverage": (count / errors.size).tolist(),
        "risk": risk.tolist(),
        "aurc": float(risk.mean()),
        "overall_risk_at_full_coverage": float(risk[-1]),
    }


