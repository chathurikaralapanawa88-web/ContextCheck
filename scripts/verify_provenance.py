import argparse
import json
import sys

from contextcheck.config import CHECKSUM_MANIFEST, PROJECT_ROOT
from contextcheck.provenance import (
    ProvenanceError,
    verify_embedding_provenance,
    write_pinned_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="rewrite artifacts/embedding_sha256.json only if all files match",
    )
    args = parser.parse_args()
    try:
        report = verify_embedding_provenance(PROJECT_ROOT)
    except ProvenanceError as error:
        print(f"PROVENANCE FAILURE: {error}")
        return 1
    print(json.dumps(report, indent=2))
    if args.write_manifest:
        write_pinned_manifest(CHECKSUM_MANIFEST)
        print(f"Manifest updated: {CHECKSUM_MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
