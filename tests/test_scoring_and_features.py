import numpy as np
import pytest

from contextcheck.data import SplitData, build_split, gather_rows
from contextcheck.features import (
    build_interaction_features,
    l2_normalize,
    mismatch_score_from_cosine,
    normalized_cosine,
)
from contextcheck.leakage import assert_model_features_are_safe
from contextcheck.models import ClipCosineBaseline


def test_cosine_matches_manual_computation():
    rng = np.random.default_rng(0)
    u, v = rng.normal(size=(5, 512)), rng.normal(size=(5, 512))
    expected = np.array([a @ b / (np.linalg.norm(a) * np.linalg.norm(b)) for a, b in zip(u, v)])
    actual = normalized_cosine(l2_normalize(u.astype(np.float32)), l2_normalize(v.astype(np.float32)))
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_score_direction_higher_means_more_mismatch():
    u = l2_normalize(np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32))
    v = l2_normalize(np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32))
    scores = ClipCosineBaseline().score(u, v)
    np.testing.assert_allclose(scores, [0.0, 0.5, 1.0], atol=1e-7)
    assert scores[0] < scores[1] < scores[2]
    assert mismatch_score_from_cosine(np.array([1.0, -1.0])).tolist() == [0.0, 1.0]


def test_interaction_feature_dimensions_and_layout():
    rng = np.random.default_rng(1)
    u = l2_normalize(rng.normal(size=(4, 512)).astype(np.float32))
    v = l2_normalize(rng.normal(size=(4, 512)).astype(np.float32))
    features = build_interaction_features(u, v)
    assert features.shape == (4, 1025)
    assert features.dtype == np.float32
    np.testing.assert_allclose(features[:, :512], np.abs(u - v), atol=1e-7)
    np.testing.assert_allclose(features[:, 512:1024], u * v, atol=1e-7)
    np.testing.assert_allclose(features[:, 1024], normalized_cosine(u, v), atol=1e-6)


def test_features_depend_only_on_embeddings_not_metadata():
    rng = np.random.default_rng(2)
    image = l2_normalize(rng.normal(size=(6, 8)).astype(np.float32))
    text = l2_normalize(rng.normal(size=(6, 8)).astype(np.float32))
    labels = np.array([False, True] * 3)

    def make(pair_ids, image_ids, sources):
        return SplitData("x", image, text, labels, pair_ids, image_ids, sources)

    first = make(np.arange(6), np.arange(6) + 100, np.zeros(6, dtype=np.int64))
    second = make(np.arange(6)[::-1].copy(), np.arange(6) + 999, np.arange(6, dtype=np.int64))
    np.testing.assert_array_equal(
        build_interaction_features(first.image_normalized, first.text_normalized),
        build_interaction_features(second.image_normalized, second.text_normalized),
    )
    assert_model_features_are_safe(["abs_diff", "product", "cosine_similarity"])
    with pytest.raises(ValueError):
        assert_model_features_are_safe(["abs_diff", "source_dataset"])


def test_gather_rows_detects_missing_and_invalid_embeddings():
    good = {1: np.ones(4, dtype=np.float32), 2: np.full(4, 2.0, dtype=np.float32)}
    matrix = gather_rows(good, np.array([2, 1, 2]), 4, "t")
    assert matrix.shape == (3, 4) and matrix[0, 0] == 2.0
    with pytest.raises(KeyError, match="missing"):
        gather_rows(good, np.array([1, 3]), 4, "t")
    with pytest.raises(ValueError, match="zero"):
        gather_rows({1: np.zeros(4, dtype=np.float32)}, np.array([1]), 4, "t")
    with pytest.raises(ValueError, match="non-finite"):
        gather_rows({1: np.array([1, np.nan, 1, 1], dtype=np.float32)}, np.array([1]), 4, "t")
    with pytest.raises(ValueError, match="invalid shape"):
        gather_rows({1: np.ones(3, dtype=np.float32)}, np.array([1]), 4, "t")


def test_build_split_joins_text_by_caption_id_and_image_by_image_id():
    import pandas as pd

    annotations = pd.DataFrame(
        {
            "id": [10, 10],
            "image_id": [10, 77],
            "similarity_score": [0.9, 0.8],
            "source_dataset": [0, 0],
            "falsified": [False, True],
        }
    )
    text = {10: np.array([1, 0, 0, 0], dtype=np.float32)}
    image = {10: np.array([1, 0, 0, 0], dtype=np.float32), 77: np.array([0, 1, 0, 0], dtype=np.float32)}
    split = build_split("t", annotations, image, text, 4)
    scores = ClipCosineBaseline().score(split.image_normalized, split.text_normalized)
    assert scores[0] < scores[1]
    assert split.labels.tolist() == [False, True]
    assert split.pair_ids.tolist() == [10, 10]
