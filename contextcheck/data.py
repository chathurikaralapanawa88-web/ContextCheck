"""Memory-efficient split loading: annotation rows joined to normalized embeddings."""

import gc
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from contextcheck.annotations import load_annotations
from contextcheck.config import ANNOTATION_DIR, PROJECT_ROOT
from contextcheck.embeddings import load_verified_embeddings
from contextcheck.features import l2_normalize
from contextcheck.provenance import OFFICIAL_EMBEDDING_ARTIFACTS

IMAGE_TEMPLATE = "news_clippings/embeddings/clip_image_embeddings/clip_image_embeddings_{}.pkl"
TEXT_TEMPLATE = "news_clippings/embeddings/clip_text_embeddings/clip_text_embeddings_{}.pkl"


@dataclass
class SplitData:
    """One official split. Model inputs are image_normalized/text_normalized only.

    pair_ids (caption id), image_ids and source_dataset are carried for joining,
    grouping and subgroup diagnostics. They are never model features.
    """

    name: str
    image_normalized: np.ndarray
    text_normalized: np.ndarray
    labels: np.ndarray
    pair_ids: np.ndarray
    image_ids: np.ndarray
    source_dataset: np.ndarray

    def __len__(self) -> int:
        return int(self.labels.size)


def gather_rows(
    embeddings: dict[int, np.ndarray], keys: np.ndarray, expected_dimension: int, label: str
) -> np.ndarray:
    """Stack the rows for ``keys``. Missing keys and malformed vectors raise."""
    missing = [int(key) for key in np.unique(keys) if int(key) not in embeddings]
    if missing:
        raise KeyError(f"{label}: {len(missing)} required embeddings are missing, e.g. {missing[:5]}")
    matrix = np.empty((keys.size, expected_dimension), dtype=np.float32)
    for row, key in enumerate(keys):
        vector = embeddings[int(key)]
        if not isinstance(vector, np.ndarray) or vector.shape != (expected_dimension,):
            raise ValueError(f"{label}: embedding {int(key)} has an invalid shape")
        matrix[row] = vector
    if not np.isfinite(matrix).all():
        raise ValueError(f"{label}: non-finite embedding values")
    if (np.linalg.norm(matrix.astype(np.float64), axis=1) == 0).any():
        raise ValueError(f"{label}: zero-vector embeddings")
    return matrix


def build_split(
    name: str,
    annotations: pd.DataFrame,
    image_embeddings: dict[int, np.ndarray],
    text_embeddings: dict[int, np.ndarray],
    expected_dimension: int,
) -> SplitData:
    """Join annotation rows to embeddings: text by caption id, image by image_id."""
    pair_ids = annotations["id"].to_numpy(dtype=np.int64)
    image_ids = annotations["image_id"].to_numpy(dtype=np.int64)
    text = gather_rows(text_embeddings, pair_ids, expected_dimension, f"{name}/text")
    image = gather_rows(image_embeddings, image_ids, expected_dimension, f"{name}/image")
    return SplitData(
        name=name,
        image_normalized=l2_normalize(image),
        text_normalized=l2_normalize(text),
        labels=annotations["falsified"].to_numpy(dtype=bool),
        pair_ids=pair_ids,
        image_ids=image_ids,
        source_dataset=annotations["source_dataset"].to_numpy(dtype=np.int64),
    )


def load_split(
    name: str,
    expected_dimension: int = 512,
    project_root: Path = PROJECT_ROOT,
    annotation_dir: Path = ANNOTATION_DIR,
) -> SplitData:
    """Load a split. Each pickle is SHA-256 verified before restricted deserialization,
    and only one embedding dictionary is held in memory at a time."""
    annotations = load_annotations(annotation_dir / f"{name}.json").annotations
    gathered: dict[str, np.ndarray] = {}
    for kind, template, key_column in (
        ("text", TEXT_TEMPLATE, "id"),
        ("image", IMAGE_TEMPLATE, "image_id"),
    ):
        relative = template.format(name)
        embeddings = load_verified_embeddings(
            project_root / Path(relative), OFFICIAL_EMBEDDING_ARTIFACTS[relative]["sha256"]
        )
        keys = annotations[key_column].to_numpy(dtype=np.int64)
        gathered[kind] = gather_rows(embeddings, keys, expected_dimension, f"{name}/{kind}")
        del embeddings
        gc.collect()
    return SplitData(
        name=name,
        image_normalized=l2_normalize(gathered["image"]),
        text_normalized=l2_normalize(gathered["text"]),
        labels=annotations["falsified"].to_numpy(dtype=bool),
        pair_ids=annotations["id"].to_numpy(dtype=np.int64),
        image_ids=annotations["image_id"].to_numpy(dtype=np.int64),
        source_dataset=annotations["source_dataset"].to_numpy(dtype=np.int64),
    )
