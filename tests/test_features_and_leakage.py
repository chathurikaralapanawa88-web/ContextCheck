import numpy as np
import pandas as pd
import pytest

from contextcheck.features import clip_interaction_features, cosine_similarity
from contextcheck.leakage import assert_model_features_are_safe
from contextcheck.metrics import risk_coverage
from contextcheck.selective import SelectiveThresholds, selective_decisions


def test_cosine_and_interaction_features():
    image = np.array([[1.0, 0.0], [0.0, 2.0]])
    text = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert cosine_similarity(image, text).tolist() == [1.0, 1.0]
    np.testing.assert_array_equal(
        clip_interaction_features(image, text),
        np.array([[1.0, 0.0], [0.0, 2.0]]),
    )


@pytest.mark.parametrize(
    "column",
    ["similarity_score", "id", "image_id", "source_dataset", "falsified"],
)
def test_leakage_columns_are_rejected(column):
    with pytest.raises(ValueError, match="forbidden model features"):
        assert_model_features_are_safe([column])


def test_selective_decisions_and_risk_coverage_use_the_phase2_api():
    # Phase 1 placeholder labels were replaced by ACCEPT / FLAG / ABSTAIN in Phase 2.
    thresholds = SelectiveThresholds(lower=0.25, upper=0.75)
    decisions = selective_decisions(np.array([0.1, 0.5, 0.9]), thresholds)
    assert decisions.tolist() == ["ACCEPT", "ABSTAIN", "FLAG"]
    curve = risk_coverage(
        np.array([0, 1]),
        np.array([0, 0]),
        np.array([0.9, 0.5]),
        [0.5],
    )
    assert curve[0]["coverage"] == 1.0
    assert curve[0]["risk"] == 0.5

