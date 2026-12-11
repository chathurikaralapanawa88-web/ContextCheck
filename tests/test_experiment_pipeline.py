import json
from pathlib import Path

import numpy as np
import pytest

from contextcheck.config import ExperimentConfig
from contextcheck.data import SplitData
from contextcheck.experiment import run_experiment
from contextcheck.features import l2_normalize

DIMENSION = 16
SIZES = {"train": 150, "val": 100, "test": 100}  # caption pairs per split
OK_PROVENANCE = {"all_verified": True, "repository": "synthetic", "revision": "synthetic", "files": []}


def make_split(name: str, pairs: int, seed: int, id_offset: int, flip_test_labels: bool = False) -> SplitData:
    rng = np.random.default_rng(seed)
    text = rng.normal(size=(pairs, DIMENSION))
    matched_image = text + 0.8 * rng.normal(size=(pairs, DIMENSION))
    mismatched_image = rng.normal(size=(pairs, DIMENSION))
    image = np.empty((2 * pairs, DIMENSION))
    image[0::2], image[1::2] = matched_image, mismatched_image
    caption = np.repeat(text, 2, axis=0)
    labels = np.tile([False, True], pairs)
    pair_ids = np.repeat(np.arange(pairs) + id_offset, 2)
    image_ids = pair_ids.copy()
    image_ids[1::2] += 10_000
    if flip_test_labels:
        labels = ~labels
    return SplitData(
        name, l2_normalize(image.astype(np.float32)), l2_normalize(caption.astype(np.float32)),
        labels, pair_ids, image_ids, (np.arange(2 * pairs) // 2 % 4).astype(np.int64),
    )


def make_config() -> ExperimentConfig:
    return ExperimentConfig(
        embedding_dimension=DIMENSION,
        expected_counts=tuple((k, 2 * v) for k, v in SIZES.items()),
        c_grid=(0.1, 1.0),
        cv_folds=3,
        bootstrap_resamples=15,
        make_figures=False,
    )


class RecordingLoader:
    def __init__(self, results_dir: Path, test_seed: int = 3, flip_test_labels: bool = False):
        self.results_dir, self.calls, self.frozen_existed_at_test_load = results_dir, [], None
        self.test_seed, self.flip = test_seed, flip_test_labels

    def __call__(self, name: str, dimension: int) -> SplitData:
        self.calls.append(name)
        if name == "test":
            self.frozen_existed_at_test_load = (self.results_dir / "frozen" / "frozen_config.json").exists()
            return make_split("test", SIZES["test"], self.test_seed, 200_000, self.flip)
        offsets = {"train": 0, "val": 100_000}
        return make_split(name, SIZES[name], {"train": 1, "val": 2}[name], offsets[name])


def run(tmp_path: Path, name: str, **loader_kwargs):
    results = tmp_path / name
    loader = RecordingLoader(results, **loader_kwargs)
    summary = run_experiment(make_config(), results, loader=loader, verify_provenance_fn=lambda: OK_PROVENANCE)
    return results, loader, summary


def load_frozen(results: Path) -> dict:
    frozen = json.loads((results / "frozen" / "frozen_config.json").read_text(encoding="utf-8"))
    frozen.pop("frozen_at")
    frozen["logistic_regression"].pop("model_sha256")  # serialized bytes may differ; parameters are compared below
    return frozen


def test_test_split_is_loaded_last_and_only_after_freezing(tmp_path):
    results, loader, _ = run(tmp_path, "a")
    assert loader.calls == ["train", "val", "test"]
    assert loader.frozen_existed_at_test_load is True
    events = [e["event"] for e in json.loads((results / "logs" / "events.json").read_text())]
    assert events.index("settings_frozen") < events.index("test_loaded_after_freeze")
    assert events.index("validation_evaluated") < events.index("test_loaded_after_freeze")


def test_frozen_settings_do_not_depend_on_test_data(tmp_path):
    results_a, _, _ = run(tmp_path, "a", test_seed=3)
    results_b, _, _ = run(tmp_path, "b", test_seed=99, flip_test_labels=True)
    assert load_frozen(results_a) == load_frozen(results_b)


def test_runs_are_reproducible(tmp_path):
    results_a, _, summary_a = run(tmp_path, "a")
    results_b, _, summary_b = run(tmp_path, "b")
    assert load_frozen(results_a) == load_frozen(results_b)
    assert (results_a / "predictions" / "test_predictions.csv").read_text() == (
        results_b / "predictions" / "test_predictions.csv"
    ).read_text()
    assert summary_a["test_metrics"] == summary_b["test_metrics"]


def test_thresholds_are_selected_on_validation_data(tmp_path):
    from contextcheck.metrics import select_forced_threshold
    import pandas as pd

    results, _, summary = run(tmp_path, "a")
    val = pd.read_csv(results / "predictions" / "validation_predictions.csv")
    for method in ("cosine_baseline", "logreg"):
        expected = select_forced_threshold(val[f"{method}_score"].to_numpy(), val["label_falsified"].to_numpy())
        assert summary["frozen_thresholds"][method]["forced"]["threshold"] == pytest.approx(expected["threshold"])


def test_scores_point_toward_mismatch_and_outputs_are_complete(tmp_path):
    import pandas as pd

    results, _, summary = run(tmp_path, "a")
    for method in ("cosine_baseline", "logreg"):
        assert summary["test_metrics"][method]["forced"]["roc_auc"] > 0.7
    test = pd.read_csv(results / "predictions" / "test_predictions.csv")
    assert set(test["cosine_baseline_decision_risk_5pct"]) <= {"ACCEPT", "FLAG", "ABSTAIN"}
    for relative in ("RESULTS_SUMMARY.md", "experiment_summary.json", "metrics/test_metrics.json",
                     "metrics/validation_metrics.json", "frozen/frozen_config.sha256", "logs/experiment.log",
                     "provenance/provenance_verification.json"):
        assert (results / relative).is_file(), relative
    metrics = summary["test_metrics"]["logreg"]["selective"]["risk_5pct"]
    assert metrics["total"] == 2 * SIZES["test"]
    assert metrics["accept_count"] + metrics["flag_count"] + metrics["abstain_count"] == metrics["total"]


def test_provenance_failure_stops_before_any_data_is_loaded(tmp_path):
    results = tmp_path / "blocked"
    loader = RecordingLoader(results)
    with pytest.raises(RuntimeError, match="provenance"):
        run_experiment(make_config(), results, loader=loader,
                       verify_provenance_fn=lambda: {"all_verified": False})
    assert loader.calls == []


def test_existing_results_are_archived_not_overwritten(tmp_path):
    results, _, _ = run(tmp_path, "a")
    marker = results / "marker.txt"
    marker.write_text("keep me")
    run(tmp_path, "a")
    archives = list(tmp_path.glob("a_archive_*"))
    assert len(archives) == 1 and (archives[0] / "marker.txt").read_text() == "keep me"


def test_figures_are_generated_from_measured_results(tmp_path):
    results = tmp_path / "fig"
    config = make_config()
    config = ExperimentConfig(**{**config.__dict__, "make_figures": True, "figure_dpi": 60})
    loader = RecordingLoader(results)
    summary = run_experiment(config, results, loader=loader, verify_provenance_fn=lambda: OK_PROVENANCE,
                             source_names={"0": "a", "1": "b", "2": "c", "3": "d"})
    assert len(summary["figures"]) == 9
    for paths in summary["figures"].values():
        for path in paths:
            assert Path(path).stat().st_size > 0
