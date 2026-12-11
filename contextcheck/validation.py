import gc
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from .annotations import AnnotationData, load_annotations
from .config import EXPECTED_COUNTS, EXPECTED_EMBEDDING_DIMENSION, SPLITS
from .embeddings import (
    EmbeddingFileReport,
    inspect_embeddings,
    load_verified_embeddings,
)


@dataclass(frozen=True)
class AnnotationSplitReport:
    split: str
    annotation_count: int
    pristine_count: int
    falsified_count: int
    duplicate_annotation_rows: int
    caption_group_count: int
    malformed_pair_groups: int
    source_dataset_counts: dict[str, int]


@dataclass(frozen=True)
class JoinReport:
    split: str
    text_embedding_keys: int
    image_embedding_keys: int
    required_text_keys: int
    required_image_keys: int
    missing_text_keys: int
    missing_image_keys: int
    joined_pairs: int


@dataclass(frozen=True)
class ValidationReport:
    annotation_total: int
    official_counts_match: bool
    cross_split_caption_id_overlap: int
    splits: list[AnnotationSplitReport]
    joins: list[JoinReport]
    embedding_files: list[EmbeddingFileReport]


def validate_pair_preservation(frame: pd.DataFrame) -> int:
    malformed = 0
    for _, group in frame.groupby("id", sort=False):
        labels = group["falsified"].tolist()
        pristine = group.loc[~group["falsified"]]
        mismatch = group.loc[group["falsified"]]
        valid = (
            len(group) == 2
            and labels.count(False) == 1
            and labels.count(True) == 1
            and len(pristine) == 1
            and int(pristine.iloc[0]["image_id"]) == int(pristine.iloc[0]["id"])
            and len(mismatch) == 1
            and int(mismatch.iloc[0]["image_id"]) != int(mismatch.iloc[0]["id"])
        )
        if not valid:
            malformed += 1
    return malformed


def validate_annotation_data(
    data_by_split: Mapping[str, AnnotationData],
) -> list[AnnotationSplitReport]:
    reports: list[AnnotationSplitReport] = []
    for split in SPLITS:
        frame = data_by_split[split].annotations
        labels = frame["falsified"].value_counts()
        source_counts = frame["source_dataset"].value_counts().sort_index()
        reports.append(
            AnnotationSplitReport(
                split=split,
                annotation_count=len(frame),
                pristine_count=int(labels.get(False, 0)),
                falsified_count=int(labels.get(True, 0)),
                duplicate_annotation_rows=int(
                    frame.duplicated(["id", "image_id"]).sum()
                ),
                caption_group_count=int(frame["id"].nunique()),
                malformed_pair_groups=validate_pair_preservation(frame),
                source_dataset_counts={
                    str(int(index)): int(count)
                    for index, count in source_counts.items()
                },
            )
        )
    return reports


def cross_split_caption_overlap(data_by_split: Mapping[str, AnnotationData]) -> int:
    overlap = 0
    ids: dict[str, set[int]] = {
        split: set(data_by_split[split].annotations["id"].astype(int))
        for split in SPLITS
    }
    for position, first in enumerate(SPLITS):
        for second in SPLITS[position + 1 :]:
            overlap += len(ids[first] & ids[second])
    return overlap


def _validate_embedding_file(
    relative_path: Path,
    absolute_path: Path,
    expected_sha256: str,
    required_keys: set[int],
) -> tuple[EmbeddingFileReport, int, set[int]]:
    embeddings = load_verified_embeddings(absolute_path, expected_sha256)
    report = inspect_embeddings(
        embeddings, relative_path, EXPECTED_EMBEDDING_DIMENSION
    )
    key_set = set(embeddings)
    missing = required_keys - key_set
    entry_count = len(key_set)
    del embeddings
    gc.collect()
    return report, entry_count, missing


def validate_project_data(
    annotation_dir: Path,
    embedding_dir: Path,
    checksum_manifest: Mapping[str, str],
) -> ValidationReport:
    data_by_split = {
        split: load_annotations(annotation_dir / f"{split}.json") for split in SPLITS
    }
    annotation_reports = validate_annotation_data(data_by_split)
    joins: list[JoinReport] = []
    embedding_reports: list[EmbeddingFileReport] = []

    for split in SPLITS:
        frame = data_by_split[split].annotations
        required_text = set(frame["id"].astype(int))
        required_image = set(frame["image_id"].astype(int))
        split_reports: dict[str, EmbeddingFileReport] = {}
        counts: dict[str, int] = {}
        missing: dict[str, set[int]] = {}

        for kind, required in (("text", required_text), ("image", required_image)):
            relative = Path(
                "news_clippings",
                "embeddings",
                f"clip_{kind}_embeddings",
                f"clip_{kind}_embeddings_{split}.pkl",
            )
            relative_key = relative.as_posix()
            if relative_key not in checksum_manifest:
                raise KeyError(f"checksum manifest is missing {relative_key}")
            absolute = embedding_dir / f"clip_{kind}_embeddings" / f"clip_{kind}_embeddings_{split}.pkl"
            report, entry_count, missing_keys = _validate_embedding_file(
                relative, absolute, checksum_manifest[relative_key], required
            )
            split_reports[kind] = report
            counts[kind] = entry_count
            missing[kind] = missing_keys
            embedding_reports.append(report)

        joins.append(
            JoinReport(
                split=split,
                text_embedding_keys=counts["text"],
                image_embedding_keys=counts["image"],
                required_text_keys=len(required_text),
                required_image_keys=len(required_image),
                missing_text_keys=len(missing["text"]),
                missing_image_keys=len(missing["image"]),
                joined_pairs=int(
                    (
                        ~frame["id"].isin(missing["text"])
                        & ~frame["image_id"].isin(missing["image"])
                    ).sum()
                ),
            )
        )

    counts_match = all(
        report.annotation_count == EXPECTED_COUNTS[report.split]
        for report in annotation_reports
    )
    return ValidationReport(
        annotation_total=sum(report.annotation_count for report in annotation_reports),
        official_counts_match=counts_match,
        cross_split_caption_id_overlap=cross_split_caption_overlap(data_by_split),
        splits=annotation_reports,
        joins=joins,
        embedding_files=embedding_reports,
    )


def report_to_dict(report: ValidationReport) -> dict[str, Any]:
    return asdict(report)


def require_valid_report(report: ValidationReport) -> None:
    errors: list[str] = []
    expected_total = sum(EXPECTED_COUNTS.values())
    if report.annotation_total != expected_total:
        errors.append(
            f"annotation total {report.annotation_total} != expected {expected_total}"
        )
    if not report.official_counts_match:
        errors.append("official split counts do not match")
    if report.cross_split_caption_id_overlap:
        errors.append(
            f"caption IDs overlap across splits: {report.cross_split_caption_id_overlap}"
        )
    for split in report.splits:
        expected_class_count = EXPECTED_COUNTS[split.split] // 2
        if split.pristine_count != expected_class_count:
            errors.append(f"{split.split}: unexpected pristine count")
        if split.falsified_count != expected_class_count:
            errors.append(f"{split.split}: unexpected falsified count")
        if split.duplicate_annotation_rows:
            errors.append(f"{split.split}: duplicate annotation rows")
        if split.malformed_pair_groups:
            errors.append(f"{split.split}: malformed original/mismatch groups")
    for join in report.joins:
        if join.missing_text_keys or join.missing_image_keys:
            errors.append(f"{join.split}: missing embedding joins")
        if join.joined_pairs != EXPECTED_COUNTS[join.split]:
            errors.append(f"{join.split}: not all annotation pairs joined")
    for embedding in report.embedding_files:
        if embedding.invalid_key_count or embedding.invalid_value_count:
            errors.append(f"{embedding.path}: invalid embedding keys or values")
        if embedding.non_finite_count or embedding.zero_vector_count:
            errors.append(f"{embedding.path}: non-finite or zero vectors")
        if embedding.dimension_counts != {
            EXPECTED_EMBEDDING_DIMENSION: embedding.entry_count
        }:
            errors.append(f"{embedding.path}: unexpected embedding dimensions")
    if errors:
        raise ValueError("data validation failed: " + "; ".join(errors))


def write_report(report: ValidationReport, path: Path | str) -> None:
    require_valid_report(report)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(report_to_dict(report), handle, indent=2)

