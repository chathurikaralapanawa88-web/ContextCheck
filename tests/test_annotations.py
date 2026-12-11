import json

import pandas as pd
import pytest

from contextcheck.annotations import load_annotations
from contextcheck.validation import validate_pair_preservation


def write_annotations(tmp_path, rows):
    path = tmp_path / "split.json"
    path.write_text(
        json.dumps(
            {
                "source_datasets": {"0": "test_source"},
                "annotations": rows,
            }
        ),
        encoding="utf-8",
    )
    return path


def valid_pair():
    return [
        {
            "id": 10,
            "image_id": 10,
            "similarity_score": 1.0,
            "source_dataset": 0,
            "falsified": False,
        },
        {
            "id": 10,
            "image_id": 20,
            "similarity_score": 0.7,
            "source_dataset": 0,
            "falsified": True,
        },
    ]


def test_loads_schema_and_valid_pair(tmp_path):
    data = load_annotations(write_annotations(tmp_path, valid_pair()))
    assert len(data.annotations) == 2
    assert validate_pair_preservation(data.annotations) == 0


def test_rejects_missing_schema_field(tmp_path):
    rows = valid_pair()
    del rows[0]["source_dataset"]
    with pytest.raises(ValueError, match="source_dataset"):
        load_annotations(write_annotations(tmp_path, rows))


def test_detects_broken_original_mismatch_pair():
    rows = valid_pair()
    rows[1]["falsified"] = False
    assert validate_pair_preservation(pd.DataFrame(rows)) == 1

