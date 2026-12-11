"""End-to-end experiment: validation-only selection, freeze, then one test evaluation."""

import hashlib
import json
import logging
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd

from contextcheck.config import PROJECT_ROOT, RESULTS_DIR, ExperimentConfig
from contextcheck.data import SplitData, load_split
from contextcheck.evaluation import (
    evaluate_scores,
    pair_bootstrap,
    subgroup_evaluation,
    thresholds_from_frozen,
)
from contextcheck.features import build_interaction_features
from contextcheck.figures import make_all_figures
from contextcheck.leakage import assert_model_features_are_safe
from contextcheck.metrics import (
    confidence_risk_coverage_curve,
    probability_metrics,
    reliability_bins,
    select_forced_threshold,
)
from contextcheck.models import (
    ClipCosineBaseline,
    PlattCalibrator,
    decide_calibration,
    mismatch_logit,
    mismatch_probability,
    train_logistic_regression,
)
from contextcheck.provenance import verify_embedding_provenance
from contextcheck.reporting import render_markdown
from contextcheck.selective import select_asymmetric_thresholds, selective_decisions

LOGGER = logging.getLogger("contextcheck")
METHODS = ("cosine_baseline", "logreg")
FEATURE_COLUMNS = ("abs_diff", "product", "cosine_similarity")


def risk_key(target: float) -> str:
    return f"risk_{round(target * 100, 3):g}pct"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value)}")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)
        handle.write("\n")


def _sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dependency_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib", "pytest"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def check_split_integrity(split: SplitData, expected_count: int, expected_dimension: int) -> dict[str, Any]:
    """Counts, dimensions and original/mismatch pair preservation. Raises on any defect."""
    if len(split) != expected_count:
        raise ValueError(f"{split.name}: expected {expected_count} rows, found {len(split)}")
    for name, array in (("image", split.image_normalized), ("text", split.text_normalized)):
        if array.shape != (expected_count, expected_dimension):
            raise ValueError(f"{split.name}/{name}: unexpected shape {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"{split.name}/{name}: non-finite values")
    frame = pd.DataFrame({"pair": split.pair_ids, "label": split.labels})
    grouped = frame.groupby("pair")["label"].agg(["size", "sum"])
    if not ((grouped["size"] == 2) & (grouped["sum"] == 1)).all():
        raise ValueError(f"{split.name}: original/mismatch pair structure is not preserved")
    return {
        "split": split.name,
        "rows": len(split),
        "pairs": int(grouped.shape[0]),
        "mismatch_rows": int(split.labels.sum()),
        "original_rows": int((~split.labels).sum()),
    }


def _archive_existing(results_dir: Path) -> str | None:
    """Preserve any earlier results directory instead of overwriting it."""
    if results_dir.exists() and any(results_dir.iterdir()):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        archive = results_dir.parent / f"{results_dir.name}_archive_{stamp}"
        shutil.move(str(results_dir), str(archive))
        return str(archive)
    return None


def select_on_validation(scores: np.ndarray, labels: np.ndarray, config: ExperimentConfig) -> dict[str, Any]:
    """Forced threshold and every asymmetric risk-target selection, from validation only."""
    return {
        "forced": select_forced_threshold(scores, labels),
        "selections": {
            risk_key(target): select_asymmetric_thresholds(scores, labels, target).to_dict()
            for target in config.risk_target_grid
        },
    }


def _bundle(
    scores: np.ndarray, labels: np.ndarray, frozen_method: dict[str, Any], config: ExperimentConfig
) -> tuple[dict[str, Any], dict[str, Any]]:
    forced_threshold = frozen_method["forced"]["threshold"]
    selections = frozen_method["selections"]
    primary = {risk_key(t): selections[risk_key(t)] for t in config.primary_risk_targets}
    evaluated = evaluate_scores(scores, labels, forced_threshold, primary)
    evaluated["grid"] = evaluate_scores(scores, labels, forced_threshold, selections)["selective"]
    curve = confidence_risk_coverage_curve(scores, labels, forced_threshold)
    evaluated["aurc"] = curve["aurc"]
    evaluated["risk_at_full_coverage"] = curve["overall_risk_at_full_coverage"]
    return evaluated, curve


def _primary_entries(frozen_method: dict[str, Any], config: ExperimentConfig) -> dict[str, Any]:
    return {risk_key(t): frozen_method["selections"][risk_key(t)] for t in config.primary_risk_targets}


def _predictions_frame(
    split: SplitData, scores: dict[str, np.ndarray], frozen_methods: dict[str, Any], config: ExperimentConfig
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "split": split.name,
            "pair_id": split.pair_ids,
            "image_id": split.image_ids,
            "source_dataset": split.source_dataset,
            "label_falsified": split.labels,
        }
    )
    for method in METHODS:
        frame[f"{method}_score"] = scores[method]
        frame[f"{method}_forced_prediction_mismatch"] = scores[method] >= frozen_methods[method]["forced"]["threshold"]
        for target in config.primary_risk_targets:
            thresholds = thresholds_from_frozen(frozen_methods[method]["selections"][risk_key(target)])
            frame[f"{method}_decision_{risk_key(target)}"] = selective_decisions(scores[method], thresholds)
    return frame


def run_experiment(
    config: ExperimentConfig | None = None,
    results_dir: Path | str = RESULTS_DIR,
    loader: Callable[[str, int], SplitData] | None = None,
    verify_provenance_fn: Callable[[], dict[str, Any]] | None = None,
    source_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run the full pipeline.

    Order of operations (recorded in logs/events.json):
      provenance -> load train/val -> fit and select on train/val -> freeze to disk ->
      load test -> evaluate once with frozen settings -> figures and summaries.
    The test split is never passed to any fitting or selection routine.
    """
    config = config or ExperimentConfig()
    loader = loader or (lambda name, dimension: load_split(name, dimension))
    if verify_provenance_fn is None:
        verify_provenance_fn = lambda: verify_embedding_provenance(PROJECT_ROOT)  # noqa: E731
    source_names = source_names or {}
    results_dir = Path(results_dir)
    expected_counts = dict(config.expected_counts)
    dimension = config.embedding_dimension

    archived = _archive_existing(results_dir)
    for sub in ("provenance", "frozen", "models", "metrics", "predictions", "figures", "logs"):
        (results_dir / sub).mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(results_dir / "logs" / "experiment.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    events: list[dict[str, str]] = []

    def event(name: str, **details: Any) -> None:
        events.append({"time": _now(), "event": name, **{k: str(v) for k, v in details.items()}})
        LOGGER.info("%s %s", name, details or "")

    run_started = time.perf_counter()
    try:
        assert_model_features_are_safe(list(FEATURE_COLUMNS))
        if archived:
            event("archived_previous_results", destination=archived)

        # 1. Provenance gate: nothing is deserialized unless all six files match.
        provenance = verify_provenance_fn()
        if not provenance.get("all_verified"):
            raise RuntimeError("provenance verification failed; refusing to continue")
        _write_json(results_dir / "provenance" / "provenance_verification.json", {"verified_at": _now(), **provenance})
        event("provenance_verified")

        # 2. Training and validation data only.
        train = loader("train", dimension)
        val = loader("val", dimension)
        event("train_val_loaded", train_rows=len(train), val_rows=len(val))
        integrity = {
            "train": check_split_integrity(train, expected_counts["train"], dimension),
            "val": check_split_integrity(val, expected_counts["val"], dimension),
        }
        seen_pairs = set(train.pair_ids.tolist())
        val_pairs = set(val.pair_ids.tolist())
        if seen_pairs & val_pairs:
            raise ValueError("train and validation share caption pair ids")

        baseline = ClipCosineBaseline()
        val_scores = {"cosine_baseline": baseline.score(val.image_normalized, val.text_normalized)}

        # 3. Logistic regression, fit on training data only.
        train_features = build_interaction_features(train.image_normalized, train.text_normalized)
        val_features = build_interaction_features(val.image_normalized, val.text_normalized)
        feature_dimension = 2 * dimension + 1
        if train_features.shape[1] != feature_dimension:
            raise AssertionError("unexpected feature dimension")
        train_labels, train_groups, train_size = train.labels.copy(), train.pair_ids.copy(), len(train)
        del train
        event("logreg_training_started", features=feature_dimension)
        training = train_logistic_regression(train_features, train_labels, train_groups, config)
        del train_features
        event("logreg_training_finished", seconds=f"{training.training_seconds:.1f}", selected_c=training.selected_c)

        val_raw_probability = mismatch_probability(training.pipeline, val_features)
        val_logit = mismatch_logit(training.pipeline, val_features)
        platt = PlattCalibrator.fit(training.out_of_fold_logits, train_labels, config.seed)
        val_platt_probability = platt.predict(val_logit)
        calibration_decision = decide_calibration(
            val_raw_probability, val_platt_probability, val.labels, config.ece_bins
        )
        adopt_platt = calibration_decision["adopt_platt"]
        val_scores["logreg"] = val_platt_probability if adopt_platt else val_raw_probability
        event("calibration_decision", adopt_platt=adopt_platt)

        # 4. Validation-only threshold selection, then freeze.
        frozen_methods = {m: select_on_validation(val_scores[m], val.labels, config) for m in METHODS}
        frozen_methods["cosine_baseline"]["score_definition"] = (
            "(1 - cosine_similarity) / 2; ranking score, not a probability"
        )
        frozen_methods["logreg"]["score_definition"] = (
            "P(mismatch) from " + ("Platt-recalibrated" if adopt_platt else "raw")
            + " logistic regression; calibration is evaluated, not assumed"
        )
        model_path = results_dir / "models" / "logreg_pipeline.joblib"
        joblib.dump({"pipeline": training.pipeline, "platt": platt, "adopt_platt": adopt_platt}, model_path)
        frozen = {
            "frozen_at": _now(),
            "seed": config.seed,
            "experiment_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in config.__dict__.items()},
            "feature_layout": {
                "blocks": ["abs_diff(u,v)", "u*v", "cosine(u,v)"],
                "dimensions": [dimension, dimension, 1],
                "total": feature_dimension,
                "inputs": "L2-normalized CLIP image and text embeddings only",
            },
            "logistic_regression": {
                "selected_C": training.selected_c,
                "config": training.config,
                "platt": {"slope": platt.slope, "intercept": platt.intercept, "adopted": adopt_platt},
                "model_file": "models/logreg_pipeline.joblib",
                "model_sha256": _sha256_path(model_path),
            },
            "methods": frozen_methods,
            "forced_threshold_criterion": frozen_methods["cosine_baseline"]["forced"]["criterion"],
            "primary_risk_targets": list(config.primary_risk_targets),
        }
        frozen_path = results_dir / "frozen" / "frozen_config.json"
        _write_json(frozen_path, frozen)
        frozen_hash = _sha256_path(frozen_path)
        (results_dir / "frozen" / "frozen_config.sha256").write_text(frozen_hash + "\n", encoding="utf-8")
        event("settings_frozen", sha256=frozen_hash)

        # 5. Validation metrics (still no test data).
        validation_metrics: dict[str, Any] = {}
        rc_curves: dict[str, dict[str, Any]] = {"val": {}, "test": {}}
        for method in METHODS:
            bundle, curve = _bundle(val_scores[method], val.labels, frozen_methods[method], config)
            bundle["subgroups"] = subgroup_evaluation(
                val_scores[method], val.labels, val.source_dataset, source_names,
                frozen_methods[method]["forced"]["threshold"], _primary_entries(frozen_methods[method], config),
            )
            validation_metrics[method] = bundle
            rc_curves["val"][method] = curve
        val_quality = {
            "raw": probability_metrics(val_raw_probability, val.labels, config.ece_bins),
            "platt_candidate": probability_metrics(val_platt_probability, val.labels, config.ece_bins),
            "used_for_decisions": "platt_candidate" if adopt_platt else "raw",
        }
        validation_metrics["logreg"]["probability_quality"] = val_quality
        _predictions_frame(val, val_scores, frozen_methods, config).to_csv(
            results_dir / "predictions" / "validation_predictions.csv", index=False
        )
        val_labels, val_source = val.labels.copy(), val.source_dataset.copy()
        event("validation_evaluated")

        # 6. Test split: loaded only now, after the frozen configuration is on disk.
        if not frozen_path.exists():
            raise RuntimeError("frozen configuration must exist before the test split is loaded")
        test = loader("test", dimension)
        event("test_loaded_after_freeze", rows=len(test))
        integrity["test"] = check_split_integrity(test, expected_counts["test"], dimension)
        if (seen_pairs | val_pairs) & set(test.pair_ids.tolist()):
            raise ValueError("test shares caption pair ids with train or validation")

        evaluation_started = time.perf_counter()
        test_features = build_interaction_features(test.image_normalized, test.text_normalized)
        test_raw_probability = mismatch_probability(training.pipeline, test_features)
        test_platt_probability = platt.predict(mismatch_logit(training.pipeline, test_features))
        test_scores = {
            "cosine_baseline": baseline.score(test.image_normalized, test.text_normalized),
            "logreg": test_platt_probability if adopt_platt else test_raw_probability,
        }
        test_metrics: dict[str, Any] = {}
        for method in METHODS:
            bundle, curve = _bundle(test_scores[method], test.labels, frozen_methods[method], config)
            bundle["subgroups"] = subgroup_evaluation(
                test_scores[method], test.labels, test.source_dataset, source_names,
                frozen_methods[method]["forced"]["threshold"], _primary_entries(frozen_methods[method], config),
            )
            test_metrics[method] = bundle
            rc_curves["test"][method] = curve
        test_quality = {
            "raw": probability_metrics(test_raw_probability, test.labels, config.ece_bins),
            "platt_candidate": probability_metrics(test_platt_probability, test.labels, config.ece_bins),
            "used_for_decisions": val_quality["used_for_decisions"],
        }
        test_metrics["logreg"]["probability_quality"] = test_quality
        bootstrap = pair_bootstrap(
            {
                method: {
                    "scores": test_scores[method],
                    "forced_threshold": frozen_methods[method]["forced"]["threshold"],
                    "selective_entries": _primary_entries(frozen_methods[method], config),
                }
                for method in METHODS
            },
            test.labels, test.pair_ids, config.bootstrap_resamples, config.seed,
        )
        evaluation_seconds = time.perf_counter() - evaluation_started
        event("test_evaluated", seconds=f"{evaluation_seconds:.1f}")
        if _sha256_path(frozen_path) != frozen_hash:
            raise RuntimeError("frozen configuration changed after the test split was loaded")
        _predictions_frame(test, test_scores, frozen_methods, config).to_csv(
            results_dir / "predictions" / "test_predictions.csv", index=False
        )

        # 7. Reliability data, curves, figures, summaries.
        reliability: dict[str, Any] = {}
        for split_name, labels, raw_p, platt_p, quality in (
            ("val", val_labels, val_raw_probability, val_platt_probability, val_quality),
            ("test", test.labels, test_raw_probability, test_platt_probability, test_quality),
        ):
            reliability[split_name] = {
                "raw": {
                    "label": "Raw logistic regression" + (" (not used)" if adopt_platt else " (used)"),
                    "bins": reliability_bins(raw_p, labels, config.ece_bins),
                    **quality["raw"],
                },
                "platt": {
                    "label": "Platt recalibration" + (" (used)" if adopt_platt else " (candidate, not adopted)"),
                    "bins": reliability_bins(platt_p, labels, config.ece_bins),
                    **quality["platt_candidate"],
                },
            }
        for split_name, curves in rc_curves.items():
            for method, curve in curves.items():
                pd.DataFrame({"coverage": curve["coverage"], "risk": curve["risk"]}).to_csv(
                    results_dir / "metrics" / f"risk_coverage_{method}_{split_name}.csv", index=False
                )
        _write_json(results_dir / "metrics" / "validation_metrics.json", validation_metrics)
        _write_json(results_dir / "metrics" / "test_metrics.json", test_metrics)
        _write_json(results_dir / "metrics" / "test_bootstrap.json", bootstrap)
        _write_json(results_dir / "metrics" / "calibration.json", {"decision": calibration_decision, "reliability_bins": reliability})
        _write_json(results_dir / "metrics" / "logreg_cv_results.json", training.cv_results)

        figure_files: dict[str, list[str]] = {}
        if config.make_figures:
            context = {
                "frozen": frozen_methods,
                "splits": {
                    "val": {"labels": val_labels, "scores": val_scores, "source": val_source},
                    "test": {"labels": test.labels, "scores": test_scores, "source": test.source_dataset},
                },
                "metrics": {"val": validation_metrics, "test": test_metrics},
                "rc_curves": rc_curves,
                "reliability": reliability,
                "bootstrap": bootstrap,
            }
            figure_files = make_all_figures(context, results_dir / "figures", config.figure_dpi)
            event("figures_written", count=len(figure_files))

        event("complete")
        summary = {
            "project": "ContextCheck — Evidence-Aware Image-Caption Mismatch Triage",
            "generated_at": _now(),
            "archived_previous_results": archived,
            "provenance": {
                "repository": provenance.get("repository"),
                "revision": provenance.get("revision"),
                "all_verified": provenance.get("all_verified"),
            },
            "dataset_integrity": integrity,
            "seed": config.seed,
            "dependencies": dependency_versions(),
            "feature_layout": frozen["feature_layout"],
            "logistic_regression": {
                **frozen["logistic_regression"],
                "cv_results": training.cv_results,
                "final_fit": training.fit_info,
                "training_rows": train_size,
            },
            "calibration_decision": calibration_decision,
            "frozen_config_sha256": frozen_hash,
            "frozen_thresholds": {
                m: {"forced": frozen_methods[m]["forced"], "selections": frozen_methods[m]["selections"]}
                for m in METHODS
            },
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "bootstrap": bootstrap,
            "runtime_seconds": {
                "logistic_regression_training_including_cv": training.training_seconds,
                "test_evaluation_including_bootstrap": evaluation_seconds,
                "total_pipeline": time.perf_counter() - run_started,
            },
            "figures": figure_files,
            "events": events,
        }
        _write_json(results_dir / "logs" / "events.json", events)
        _write_json(results_dir / "experiment_summary.json", summary)
        (results_dir / "RESULTS_SUMMARY.md").write_text(render_markdown(summary, config), encoding="utf-8")
        return summary
    finally:
        LOGGER.removeHandler(handler)
        handler.close()
