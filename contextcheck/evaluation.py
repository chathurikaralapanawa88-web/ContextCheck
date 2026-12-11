"""Evaluation helpers: per-method metric bundles, subgroup diagnostics, pair bootstrap."""

from typing import Any, Mapping

import numpy as np

from contextcheck.metrics import forced_metrics
from contextcheck.selective import (
    SelectiveThresholds,
    selective_decisions,
    selective_metrics,
)


def thresholds_from_frozen(entry: Mapping[str, Any]) -> SelectiveThresholds | None:
    values = entry.get("thresholds")
    if not entry.get("feasible") or values is None:
        return None
    return SelectiveThresholds(lower=float(values["lower"]), upper=float(values["upper"]))


def evaluate_scores(
    scores: np.ndarray,
    labels: np.ndarray,
    forced_threshold: float,
    selective_entries: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Forced and selective metrics using FROZEN thresholds."""
    result: dict[str, Any] = {"forced": forced_metrics(labels, scores, forced_threshold), "selective": {}}
    for key, entry in selective_entries.items():
        thresholds = thresholds_from_frozen(entry)
        decisions = selective_decisions(scores, thresholds)
        metrics = selective_metrics(labels, decisions)
        metrics["thresholds"] = (
            None if thresholds is None else {"lower": thresholds.lower, "upper": thresholds.upper}
        )
        metrics["target_risk"] = entry["target_risk"]
        metrics["target_feasible_on_validation"] = bool(entry["feasible"])
        result["selective"][key] = metrics
    return result


def subgroup_evaluation(
    scores: np.ndarray,
    labels: np.ndarray,
    source_dataset: np.ndarray,
    source_names: Mapping[str, str],
    forced_threshold: float,
    selective_entries: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Diagnostic only: global frozen thresholds applied within each source_dataset."""
    groups: dict[str, Any] = {}
    for value in sorted(int(v) for v in np.unique(source_dataset)):
        mask = source_dataset == value
        entry = evaluate_scores(scores[mask], labels[mask], forced_threshold, selective_entries)
        entry["n"] = int(mask.sum())
        entry["n_mismatch"] = int(labels[mask].sum())
        entry["n_original"] = int((~labels[mask]).sum())
        entry["source_name"] = source_names.get(str(value), str(value))
        groups[str(value)] = entry
    return groups


def _bootstrap_statistic(
    scores: np.ndarray,
    labels: np.ndarray,
    forced_threshold: float,
    selective_entries: Mapping[str, Mapping[str, Any]],
) -> dict[str, float]:
    evaluated = evaluate_scores(scores, labels, forced_threshold, selective_entries)
    stats = {
        "roc_auc": evaluated["forced"]["roc_auc"],
        "average_precision": evaluated["forced"]["average_precision"],
        "accuracy": evaluated["forced"]["accuracy"],
        "f1": evaluated["forced"]["f1"],
    }
    for key, metrics in evaluated["selective"].items():
        stats[f"{key}_coverage"] = metrics["coverage"]
        stats[f"{key}_selective_risk"] = metrics["selective_risk"]
        stats[f"{key}_human_review_workload"] = metrics["human_review_workload"]
    return {name: (np.nan if value is None else float(value)) for name, value in stats.items()}


def _interval(values: np.ndarray) -> dict[str, Any]:
    values = values[~np.isnan(values)]
    if values.size == 0:
        return {"mean": None, "ci95_low": None, "ci95_high": None, "n_valid": 0}
    low, high = np.percentile(values, [2.5, 97.5])
    return {
        "mean": float(values.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n_valid": int(values.size),
    }


def pair_bootstrap(
    method_inputs: Mapping[str, Mapping[str, Any]],
    labels: np.ndarray,
    pair_ids: np.ndarray,
    resamples: int,
    seed: int,
    baseline: str = "cosine_baseline",
    contender: str = "logreg",
) -> dict[str, Any]:
    """Pair-grouped bootstrap with FROZEN thresholds (nothing is re-tuned).

    Whole caption pairs are resampled so an original and its mismatch stay together.
    Returns 95% percentile intervals per method and the paired difference
    contender - baseline.
    """
    rng = np.random.default_rng(seed)
    unique_pairs, inverse = np.unique(pair_ids, return_inverse=True)
    row_order = np.argsort(inverse, kind="stable")
    boundaries = np.concatenate(([0], np.cumsum(np.bincount(inverse))))
    samples: dict[str, list[dict[str, float]]] = {name: [] for name in method_inputs}
    for _ in range(resamples):
        chosen = rng.integers(0, unique_pairs.size, size=unique_pairs.size)
        rows = np.concatenate([row_order[boundaries[g] : boundaries[g + 1]] for g in chosen])
        if labels[rows].all() or (~labels[rows]).all():
            continue
        for name, spec in method_inputs.items():
            samples[name].append(
                _bootstrap_statistic(
                    spec["scores"][rows], labels[rows], spec["forced_threshold"], spec["selective_entries"]
                )
            )

    report: dict[str, Any] = {
        "resamples_requested": resamples,
        "seed": seed,
        "unit": "caption pair (id)",
        "thresholds": "frozen validation-selected thresholds; not re-tuned",
        "methods": {},
        "paired_difference": {},
    }
    for name, rows in samples.items():
        report["methods"][name] = (
            {metric: _interval(np.array([row[metric] for row in rows])) for metric in rows[0]}
            if rows
            else {}
        )
    if baseline in samples and contender in samples and samples[baseline]:
        for metric in samples[baseline][0]:
            difference = np.array(
                [b[metric] - a[metric] for a, b in zip(samples[baseline], samples[contender])]
            )
            report["paired_difference"][f"{contender}_minus_{baseline}:{metric}"] = _interval(difference)
    return report
