"""Pinned official provenance for the CLIP embedding artifacts.

The values below were verified in an earlier session against the pinned
Hugging Face artifact metadata. They are compared against local files before
any pickle is deserialized.
"""

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any, Mapping

from .embeddings import sha256_file

OFFICIAL_REPOSITORY = "g-luo/news-clippings"
OFFICIAL_REVISION = "a2bbe9a8125f47a5c26338125c71e05be0266cf7"

_IMAGE = "news_clippings/embeddings/clip_image_embeddings/clip_image_embeddings_{}.pkl"
_TEXT = "news_clippings/embeddings/clip_text_embeddings/clip_text_embeddings_{}.pkl"

OFFICIAL_EMBEDDING_ARTIFACTS: dict[str, dict[str, Any]] = {
    _IMAGE.format("train"): {
        "size": 1001241371,
        "sha256": "3aac46a94b64cc79a8217093c0e60a9cee23a04e8454310d6455d9e7c41c0f33",
    },
    _IMAGE.format("val"): {
        "size": 105641474,
        "sha256": "70b9c3efeac45d7a5a8a73a9025cdb62abe40fb6d6809b9fc842bc299f4fd669",
    },
    _IMAGE.format("test"): {
        "size": 105640860,
        "sha256": "408aa7ad2f7319a18b51412985d65535d1945f4155742aa4889536cb90514570",
    },
    _TEXT.format("train"): {
        "size": 815540133,
        "sha256": "b214e318254bf03d5978f9ff83ff48f5b908e3c9b9f21fcbceffe22ae81b6a0b",
    },
    _TEXT.format("val"): {
        "size": 86261352,
        "sha256": "3b345116bfc30d5d7bc3179e4d17b41853e7de0776f6a1f80b1a9be0a023124f",
    },
    _TEXT.format("test"): {
        "size": 86368983,
        "sha256": "7e4c96f98952b57d3d2ebd83476db3f1bb5202ac54dedcdb94e0a04defcfa438",
    },
}


class ProvenanceError(RuntimeError):
    """Raised when a local file does not match the pinned official metadata."""


def build_pinned_manifest(
    artifacts: Mapping[str, Mapping[str, Any]] = OFFICIAL_EMBEDDING_ARTIFACTS,
) -> dict[str, Any]:
    return {
        "source": {
            "repository": OFFICIAL_REPOSITORY,
            "revision": OFFICIAL_REVISION,
            "basis": (
                "Hashes and sizes were verified in an earlier session against the "
                "pinned official Hugging Face artifact metadata; this session did not "
                "re-fetch the metadata or re-download the files."
            ),
        },
        "files": {
            path: {"size": int(entry["size"]), "sha256": str(entry["sha256"]).lower()}
            for path, entry in sorted(artifacts.items())
        },
    }


def write_pinned_manifest(path: Path | str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(build_pinned_manifest(), handle, indent=2)
        handle.write("\n")


def verify_embedding_provenance(
    project_root: Path | str,
    artifacts: Mapping[str, Mapping[str, Any]] = OFFICIAL_EMBEDDING_ARTIFACTS,
    hash_function=sha256_file,
) -> dict[str, Any]:
    """Compare size and SHA-256 of every local file. Never deserializes anything."""
    root = Path(project_root)
    rows: list[dict[str, Any]] = []
    for relative_path, expected in sorted(artifacts.items()):
        local = root / Path(relative_path)
        row: dict[str, Any] = {
            "path": relative_path,
            "expected_size": int(expected["size"]),
            "expected_sha256": str(expected["sha256"]).lower(),
            "exists": local.is_file(),
        }
        if not row["exists"]:
            row.update(actual_size=None, actual_sha256=None, size_match=False, sha256_match=False)
        else:
            row["actual_size"] = local.stat().st_size
            row["size_match"] = row["actual_size"] == row["expected_size"]
            row["actual_sha256"] = hash_function(local) if row["size_match"] else None
            row["sha256_match"] = bool(
                row["actual_sha256"]
                and hmac.compare_digest(row["actual_sha256"], row["expected_sha256"])
            )
        row["verified"] = bool(row["size_match"] and row["sha256_match"])
        rows.append(row)
    report = {
        "repository": OFFICIAL_REPOSITORY,
        "revision": OFFICIAL_REVISION,
        "files": rows,
        "all_verified": all(row["verified"] for row in rows),
    }
    failed = [row["path"] for row in rows if not row["verified"]]
    if failed:
        raise ProvenanceError(f"provenance mismatch, refusing to deserialize: {failed}")
    return report


def digest_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
