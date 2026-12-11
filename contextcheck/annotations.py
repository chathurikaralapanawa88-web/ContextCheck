import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_numeric_dtype


REQUIRED_ANNOTATION_COLUMNS = {
    "id",
    "image_id",
    "similarity_score",
    "source_dataset",
    "falsified",
}


@dataclass(frozen=True)
class AnnotationData:
    annotations: pd.DataFrame
    source_datasets: dict[str, str]
    source_path: Path


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_annotation_schema(
    payload: Mapping[str, Any], source_path: Path | str
) -> None:
    path = Path(source_path)
    _require(isinstance(payload, dict), f"{path}: root must be a JSON object")
    _require("annotations" in payload, f"{path}: missing 'annotations'")
    _require("source_datasets" in payload, f"{path}: missing 'source_datasets'")
    _require(
        isinstance(payload["annotations"], list),
        f"{path}: 'annotations' must be a list",
    )
    _require(
        isinstance(payload["source_datasets"], dict),
        f"{path}: 'source_datasets' must be an object",
    )
    _require(
        all(isinstance(row, dict) for row in payload["annotations"]),
        f"{path}: every annotation must be an object",
    )
    for index, row in enumerate(payload["annotations"]):
        missing = REQUIRED_ANNOTATION_COLUMNS - row.keys()
        extra = row.keys() - REQUIRED_ANNOTATION_COLUMNS
        _require(not missing, f"{path}: annotation {index} missing {sorted(missing)}")
        _require(not extra, f"{path}: annotation {index} has unsupported {sorted(extra)}")


def validate_annotation_frame(
    frame: pd.DataFrame, source_datasets: Mapping[str, str]
) -> None:
    missing = REQUIRED_ANNOTATION_COLUMNS - set(frame.columns)
    extra = set(frame.columns) - REQUIRED_ANNOTATION_COLUMNS
    _require(not missing, f"annotation frame missing columns: {sorted(missing)}")
    _require(not extra, f"annotation frame has unsupported columns: {sorted(extra)}")
    _require(is_integer_dtype(frame["id"].dtype), "'id' must contain integers")
    _require(
        is_integer_dtype(frame["image_id"].dtype), "'image_id' must contain integers"
    )
    _require(
        is_bool_dtype(frame["falsified"].dtype), "'falsified' must contain booleans"
    )
    _require(
        is_numeric_dtype(frame["similarity_score"].dtype),
        "'similarity_score' must be numeric",
    )
    scores = frame["similarity_score"].to_numpy(dtype=float)
    _require((scores == scores).all(), "'similarity_score' contains NaN values")
    _require(
        (abs(scores) != float("inf")).all(),
        "'similarity_score' contains infinite values",
    )
    valid_sources = {int(key) for key in source_datasets}
    _require(
        set(frame["source_dataset"].unique()).issubset(valid_sources),
        "'source_dataset' contains an unknown split",
    )


def load_annotations(path: Path | str) -> AnnotationData:
    source_path = Path(path)
    with source_path.open("r", encoding="utf-8") as handle:
        payload: Mapping[str, Any] = json.load(handle)
    validate_annotation_schema(payload, source_path)
    frame = pd.DataFrame.from_records(payload["annotations"])
    source_datasets = {str(key): str(value) for key, value in payload["source_datasets"].items()}
    validate_annotation_frame(frame, source_datasets)
    return AnnotationData(frame, source_datasets, source_path)

