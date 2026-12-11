"""Asymmetric selective prediction: ACCEPT / FLAG / ABSTAIN.

Scores are mismatch-oriented (higher means more likely falsified) and lie in [0, 1].
The positive class is falsified=True.

Boundary convention (explicit, tested):
    ACCEPT   if score <  lower
    FLAG     if score >  upper
    ABSTAIN  if lower <= score <= upper
"""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

ACCEPT = "ACCEPT"
FLAG = "FLAG"
ABSTAIN = "ABSTAIN"
DECISIONS = (ACCEPT, FLAG, ABSTAIN)


@dataclass(frozen=True)
class SelectiveThresholds:
    lower: float
    upper: float

    def __post_init__(self) -> None:
        if not (np.isfinite(self.lower) and np.isfinite(self.upper)):
            raise ValueError("thresholds must be finite")
        if self.lower > self.upper:
            raise ValueError("lower threshold must not exceed upper threshold")


@dataclass(frozen=True)
class SelectionResult:
    target_risk: float
    feasible: bool
    thresholds: SelectiveThresholds | None
    validation_metrics: dict[str, Any]
    note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_risk": self.target_risk,
            "feasible": self.feasible,
            "thresholds": asdict(self.thresholds) if self.thresholds else None,
            "validation_metrics": self.validation_metrics,
            "note": self.note,
        }


def selective_decisions(
    scores: np.ndarray, thresholds: SelectiveThresholds | None
) -> np.ndarray:
    """Map scores to decisions. ``None`` thresholds (infeasible target) abstain on all."""
    scores = np.asarray(scores, dtype=np.float64)
    if thresholds is None:
        return np.full(scores.shape, ABSTAIN, dtype=object)
    decisions = np.full(scores.shape, ABSTAIN, dtype=object)
    decisions[scores < thresholds.lower] = ACCEPT
    decisions[scores > thresholds.upper] = FLAG
    return decisions


def _ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else float(numerator / denominator)


def selective_metrics(labels: np.ndarray, decisions: np.ndarray) -> dict[str, Any]:
    """Selective-prediction metrics. Undefined ratios are reported as None."""
    labels = np.asarray(labels).astype(bool)
    decisions = np.asarray(decisions, dtype=object)
    total = int(labels.size)
    if total == 0:
        raise ValueError("cannot compute selective metrics on zero examples")
    accepted = decisions == ACCEPT
    flagged = decisions == FLAG
    abstained = decisions == ABSTAIN
    n_accept, n_flag, n_abstain = (int(m.sum()) for m in (accepted, flagged, abstained))
    false_accept = int((accepted & labels).sum())
    false_flag = int((flagged & ~labels).sum())
    non_abstained = n_accept + n_flag
    return {
        "total": total,
        "accept_count": n_accept,
        "flag_count": n_flag,
        "abstain_count": n_abstain,
        "false_accept_count": false_accept,
        "false_flag_count": false_flag,
        "true_accept_count": n_accept - false_accept,
        "true_flag_count": n_flag - false_flag,
        "coverage": float(non_abstained / total),
        "selective_risk": _ratio(false_accept + false_flag, non_abstained),
        "abstention_rate": float(n_abstain / total),
        "human_review_workload": float((n_flag + n_abstain) / total),
        "accepted_error_rate": _ratio(false_accept, n_accept),
        "flag_precision": _ratio(n_flag - false_flag, n_flag),
        "zero_coverage": non_abstained == 0,
    }


def _cut_candidates(sorted_scores: np.ndarray) -> np.ndarray:
    """Cut positions that do not split a run of tied scores."""
    inner = np.flatnonzero(sorted_scores[1:] > sorted_scores[:-1]) + 1
    return np.concatenate(([0], inner, [sorted_scores.size])).astype(np.int64)


def _lower_threshold(sorted_scores: np.ndarray, cut: int) -> float:
    n = sorted_scores.size
    if cut == 0:
        return 0.0
    if cut == n:
        return float(np.nextafter(1.0, 2.0))
    candidate = (sorted_scores[cut - 1] + sorted_scores[cut]) / 2.0
    if not sorted_scores[cut - 1] < candidate <= sorted_scores[cut]:
        candidate = sorted_scores[cut]
    return float(candidate)


def _upper_threshold(sorted_scores: np.ndarray, cut: int) -> float:
    n = sorted_scores.size
    if cut == n:
        return 1.0
    if cut == 0:
        return float(np.nextafter(0.0, -1.0))
    candidate = (sorted_scores[cut - 1] + sorted_scores[cut]) / 2.0
    if not sorted_scores[cut - 1] <= candidate < sorted_scores[cut]:
        candidate = sorted_scores[cut - 1]
    return float(candidate)


def select_asymmetric_thresholds(
    scores: np.ndarray, labels: np.ndarray, target_risk: float
) -> SelectionResult:
    """Maximize coverage subject to empirical selective risk <= target_risk.

    Intended for VALIDATION data only. ACCEPT takes a prefix of the sorted scores and
    FLAG a suffix; the search is exhaustive over tie-respecting cut positions. Among
    equal-coverage solutions the lowest empirical risk wins, then the first found.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    if scores.shape != labels.shape or scores.ndim != 1 or scores.size == 0:
        raise ValueError("scores and labels must be equal-length non-empty vectors")
    if not 0.0 < target_risk < 1.0:
        raise ValueError("target_risk must be in (0, 1)")
    if not np.all(np.isfinite(scores)) or scores.min() < 0.0 or scores.max() > 1.0:
        raise ValueError("scores must be finite and within [0, 1]")

    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    positives = labels[order].astype(np.int64)
    n = sorted_scores.size
    positive_prefix = np.concatenate(([0], np.cumsum(positives)))
    total_positive = int(positive_prefix[-1])
    cuts = _cut_candidates(sorted_scores)
    accept_count = cuts
    accept_error = positive_prefix[cuts]
    flag_count = n - cuts
    flag_error = flag_count - (total_positive - positive_prefix[cuts])

    best: tuple[int, int, int, int] | None = None  # coverage, errors, a_cut, b_cut
    for index in range(cuts.size):
        coverage = accept_count[index] + flag_count[index:]
        errors = accept_error[index] + flag_error[index:]
        feasible = (coverage > 0) & (errors <= target_risk * coverage + 1e-12)
        if not feasible.any():
            continue
        masked = np.where(feasible, coverage, -1)
        top = masked.max()
        tied = np.flatnonzero(masked == top)
        pick = tied[np.argmin(errors[tied])]
        candidate = (int(top), int(errors[pick]), int(cuts[index]), int(cuts[index + pick]))
        if best is None or candidate[0] > best[0] or (
            candidate[0] == best[0] and candidate[1] < best[1]
        ):
            best = candidate

    if best is None:
        return SelectionResult(
            target_risk=target_risk,
            feasible=False,
            thresholds=None,
            validation_metrics=selective_metrics(labels, selective_decisions(scores, None)),
            note=(
                "Infeasible: no ACCEPT/FLAG region with non-zero coverage meets the "
                "validation selective-risk target; all cases abstain."
            ),
        )

    coverage, errors, accept_cut, flag_cut = best
    lower = _lower_threshold(sorted_scores, accept_cut)
    upper = _upper_threshold(sorted_scores, flag_cut)
    if lower > upper:
        # Only possible when everything is accepted or everything is flagged.
        if accept_cut == n:
            upper = lower
        else:
            lower = upper
    thresholds = SelectiveThresholds(lower=lower, upper=upper)
    metrics = selective_metrics(labels, selective_decisions(scores, thresholds))
    realized_errors = metrics["false_accept_count"] + metrics["false_flag_count"]
    realized_coverage = metrics["accept_count"] + metrics["flag_count"]
    if (realized_coverage, realized_errors) != (coverage, errors):
        raise RuntimeError("threshold realization disagrees with the exhaustive search")
    return SelectionResult(
        target_risk=target_risk,
        feasible=True,
        thresholds=thresholds,
        validation_metrics=metrics,
        note="Maximum validation coverage subject to the empirical risk constraint.",
    )
