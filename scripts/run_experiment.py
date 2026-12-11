"""Run the complete ContextCheck Phase 2 experiment.

Usage (from the project root, with the project virtual environment):
    python -m scripts.run_experiment
"""

import argparse
import json
import sys

from contextcheck.annotations import load_annotations
from contextcheck.config import ANNOTATION_DIR, RESULTS_DIR, ExperimentConfig
from contextcheck.experiment import run_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    source_names = load_annotations(ANNOTATION_DIR / "train.json").source_datasets
    config = ExperimentConfig(make_figures=not args.no_figures)
    summary = run_experiment(config, args.results_dir, source_names=source_names)
    print(json.dumps({"results_dir": args.results_dir, "runtime_seconds": summary["runtime_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
