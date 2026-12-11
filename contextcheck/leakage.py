from collections.abc import Iterable

import pandas as pd


LEAKAGE_COLUMNS = frozenset(
    {
        "similarity_score",
        "id",
        "image_id",
        "source_dataset",
        "caption_id",
        "falsified",
    }
)


def assert_model_features_are_safe(columns: Iterable[str]) -> None:
    forbidden = LEAKAGE_COLUMNS.intersection(columns)
    if forbidden:
        raise ValueError(f"forbidden model features: {sorted(forbidden)}")


def feature_frame_from_embeddings(
    features: pd.DataFrame,
) -> pd.DataFrame:
    assert_model_features_are_safe(features.columns)
    return features.copy()

