from pathlib import Path

from contextcheck.config import (
    ANNOTATION_DIR,
    CHECKSUM_MANIFEST,
    EMBEDDING_DIR,
    PROJECT_ROOT,
)
from contextcheck.embeddings import load_checksum_manifest
from contextcheck.validation import validate_project_data, write_report


def main() -> None:
    report = validate_project_data(
        ANNOTATION_DIR,
        EMBEDDING_DIR,
        load_checksum_manifest(CHECKSUM_MANIFEST),
    )
    output = PROJECT_ROOT / "reports" / "phase1_data_validation.json"
    write_report(report, output)
    print(f"Validation report written to {output}")


if __name__ == "__main__":
    main()

