from dataclasses import replace

import pytest

from contextcheck.validation import (
    AnnotationSplitReport,
    JoinReport,
    ValidationReport,
    require_valid_report,
)


def valid_report():
    splits = [
        AnnotationSplitReport(
            split="train",
            annotation_count=71_072,
            pristine_count=35_536,
            falsified_count=35_536,
            duplicate_annotation_rows=0,
            caption_group_count=35_536,
            malformed_pair_groups=0,
            source_dataset_counts={},
        ),
        AnnotationSplitReport(
            split="val",
            annotation_count=7_024,
            pristine_count=3_512,
            falsified_count=3_512,
            duplicate_annotation_rows=0,
            caption_group_count=3_512,
            malformed_pair_groups=0,
            source_dataset_counts={},
        ),
        AnnotationSplitReport(
            split="test",
            annotation_count=7_264,
            pristine_count=3_632,
            falsified_count=3_632,
            duplicate_annotation_rows=0,
            caption_group_count=3_632,
            malformed_pair_groups=0,
            source_dataset_counts={},
        ),
    ]
    joins = [
        JoinReport(split, 1, 1, 1, 1, 0, 0, count)
        for split, count in (("train", 71_072), ("val", 7_024), ("test", 7_264))
    ]
    return ValidationReport(85_360, True, 0, splits, joins, [])


def test_integrity_gate_accepts_valid_summary():
    require_valid_report(valid_report())


def test_integrity_gate_rejects_missing_join():
    report = valid_report()
    joins = [
        replace(report.joins[0], missing_text_keys=1, joined_pairs=71_071),
        *report.joins[1:],
    ]
    invalid_report = replace(report, joins=joins)
    with pytest.raises(ValueError, match="missing embedding joins"):
        require_valid_report(invalid_report)

