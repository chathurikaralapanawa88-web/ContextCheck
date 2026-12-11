from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANNOTATION_DIR = PROJECT_ROOT / "Assignment3_Data" / "merged_balanced"
EMBEDDING_DIR = PROJECT_ROOT / "news_clippings" / "embeddings"
CHECKSUM_MANIFEST = PROJECT_ROOT / "artifacts" / "embedding_sha256.json"
RESULTS_ROOT = PROJECT_ROOT / "results"
RESULTS_DIR = RESULTS_ROOT / "phase2"

SPLITS = ("train", "val", "test")
EXPECTED_COUNTS = {"train": 71_072, "val": 7_024, "test": 7_264}
EXPECTED_EMBEDDING_DIMENSION = 512

SEED = 761
METHODS = ("cosine_baseline", "logreg")


@dataclass(frozen=True)
class ExperimentConfig:
    """Prespecified experiment settings. Nothing here is tuned on test data."""

    seed: int = SEED
    embedding_dimension: int = EXPECTED_EMBEDDING_DIMENSION
    expected_counts: tuple[tuple[str, int], ...] = tuple(EXPECTED_COUNTS.items())
    c_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    cv_folds: int = 3
    max_iter: int = 1000
    primary_risk_targets: tuple[float, ...] = (0.05, 0.10)
    risk_target_grid: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20)
    ece_bins: int = 15
    bootstrap_resamples: int = 1000
    figure_dpi: int = 300
    make_figures: bool = True

