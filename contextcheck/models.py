"""Model definitions: CLIP cosine baseline and interaction-feature logistic regression."""

import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from contextcheck.config import ExperimentConfig
from contextcheck.features import mismatch_score_from_cosine, normalized_cosine
from contextcheck.metrics import expected_calibration_error
from sklearn.metrics import brier_score_loss, log_loss


class ClipCosineBaseline:
    """Training-free baseline: score = (1 - cosine) / 2. Higher means more mismatch.

    The score is a monotone ranking score. It is not a calibrated probability.
    """

    name = "cosine_baseline"

    def score(self, image_normalized: np.ndarray, text_normalized: np.ndarray) -> np.ndarray:
        return mismatch_score_from_cosine(normalized_cosine(image_normalized, text_normalized))


def build_logistic_pipeline(c_value: float, config: ExperimentConfig) -> Pipeline:
    """Scaler and classifier in one pipeline so the scaler is fit on training rows only."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=c_value,
                    penalty="l2",
                    solver="lbfgs",
                    max_iter=config.max_iter,
                    random_state=config.seed,
                ),
            ),
        ]
    )


def _fit_recording_convergence(
    pipeline: Pipeline, features: np.ndarray, labels: np.ndarray
) -> dict[str, Any]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        started = time.perf_counter()
        pipeline.fit(features, labels)
        duration = time.perf_counter() - started
    classifier = pipeline.named_steps["classifier"]
    n_iter = int(np.max(classifier.n_iter_))
    return {
        "n_iter": n_iter,
        "max_iter": int(classifier.max_iter),
        "converged": n_iter < classifier.max_iter
        and not any(issubclass(w.category, ConvergenceWarning) for w in caught),
        "convergence_warnings": [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)],
        "fit_seconds": duration,
    }


def mismatch_probability(pipeline: Pipeline, features: np.ndarray) -> np.ndarray:
    """P(falsified=True) as float64."""
    classes = list(pipeline.named_steps["classifier"].classes_)
    return pipeline.predict_proba(features)[:, classes.index(True)].astype(np.float64)


def mismatch_logit(pipeline: Pipeline, features: np.ndarray) -> np.ndarray:
    return pipeline.decision_function(features).astype(np.float64)


@dataclass
class LogisticTrainingResult:
    pipeline: Pipeline
    selected_c: float
    cv_results: list[dict[str, Any]]
    fit_info: dict[str, Any]
    out_of_fold_logits: np.ndarray
    training_seconds: float
    config: dict[str, Any] = field(default_factory=dict)


def train_logistic_regression(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    config: ExperimentConfig,
) -> LogisticTrainingResult:
    """Prespecified C grid with pair-grouped CV on TRAINING data only.

    Selection: lowest pooled out-of-fold log-loss; ties go to the smaller C.
    Groups are caption pair IDs, so an original and its mismatch never straddle folds.
    """
    labels = np.asarray(labels).astype(bool)
    started = time.perf_counter()
    folds = list(GroupKFold(n_splits=config.cv_folds).split(features, labels, groups))
    cv_results: list[dict[str, Any]] = []
    oof_by_c: dict[float, np.ndarray] = {}
    for c_value in config.c_grid:
        oof_logit = np.zeros(labels.size, dtype=np.float64)
        oof_probability = np.zeros(labels.size, dtype=np.float64)
        fold_info = []
        for train_index, test_index in folds:
            pipeline = build_logistic_pipeline(c_value, config)
            fold_info.append(_fit_recording_convergence(pipeline, features[train_index], labels[train_index]))
            oof_logit[test_index] = mismatch_logit(pipeline, features[test_index])
            oof_probability[test_index] = mismatch_probability(pipeline, features[test_index])
            del pipeline
        oof_by_c[c_value] = oof_logit
        cv_results.append(
            {
                "C": c_value,
                "oof_log_loss": float(log_loss(labels, oof_probability, labels=[False, True])),
                "oof_brier": float(brier_score_loss(labels, oof_probability)),
                "oof_accuracy_at_0.5": float(((oof_probability >= 0.5) == labels).mean()),
                "all_folds_converged": bool(all(item["converged"] for item in fold_info)),
                "fold_n_iter": [item["n_iter"] for item in fold_info],
                "fold_fit_seconds": [item["fit_seconds"] for item in fold_info],
            }
        )
    best = min(cv_results, key=lambda item: (round(item["oof_log_loss"], 12), item["C"]))
    selected_c = float(best["C"])
    final = build_logistic_pipeline(selected_c, config)
    fit_info = _fit_recording_convergence(final, features, labels)
    return LogisticTrainingResult(
        pipeline=final,
        selected_c=selected_c,
        cv_results=cv_results,
        fit_info=fit_info,
        out_of_fold_logits=oof_by_c[selected_c],
        training_seconds=time.perf_counter() - started,
        config={
            "model": "StandardScaler + LogisticRegression",
            "penalty": "l2",
            "solver": "lbfgs",
            "max_iter": config.max_iter,
            "random_state": config.seed,
            "c_grid": list(config.c_grid),
            "cv": f"GroupKFold(n_splits={config.cv_folds}) grouped by caption pair id",
            "selection_criterion": "lowest pooled out-of-fold log-loss; ties to smaller C",
            "class_weight": None,
        },
    )


@dataclass
class PlattCalibrator:
    """Monotone logistic recalibration of a logit. Fitted without validation/test data."""

    slope: float
    intercept: float

    def predict(self, logits: np.ndarray) -> np.ndarray:
        z = self.slope * np.asarray(logits, dtype=np.float64) + self.intercept
        return 1.0 / (1.0 + np.exp(-z))

    @classmethod
    def fit(cls, logits: np.ndarray, labels: np.ndarray, seed: int) -> "PlattCalibrator":
        model = LogisticRegression(C=1e6, solver="lbfgs", random_state=seed, max_iter=1000)
        model.fit(np.asarray(logits, dtype=np.float64).reshape(-1, 1), np.asarray(labels).astype(bool))
        return cls(slope=float(model.coef_[0, 0]), intercept=float(model.intercept_[0]))


def decide_calibration(
    validation_probabilities: np.ndarray,
    calibrated_validation_probabilities: np.ndarray,
    validation_labels: np.ndarray,
    n_bins: int,
) -> dict[str, Any]:
    """Adopt Platt scaling only if validation Brier AND ECE both improve."""
    labels = np.asarray(validation_labels).astype(bool)
    raw = {
        "brier": float(brier_score_loss(labels, validation_probabilities)),
        "ece": expected_calibration_error(validation_probabilities, labels, n_bins),
    }
    platt = {
        "brier": float(brier_score_loss(labels, calibrated_validation_probabilities)),
        "ece": expected_calibration_error(calibrated_validation_probabilities, labels, n_bins),
    }
    adopt = platt["brier"] < raw["brier"] and platt["ece"] < raw["ece"]
    return {"adopt_platt": bool(adopt), "validation_raw": raw, "validation_platt": platt}
