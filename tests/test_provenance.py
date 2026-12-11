import json

import pytest

from contextcheck.config import CHECKSUM_MANIFEST
from contextcheck.embeddings import load_checksum_manifest
from contextcheck.provenance import (
    OFFICIAL_EMBEDDING_ARTIFACTS,
    OFFICIAL_REPOSITORY,
    OFFICIAL_REVISION,
    ProvenanceError,
    build_pinned_manifest,
    verify_embedding_provenance,
)


def test_pinned_values_cover_six_files_with_expected_hashes():
    assert len(OFFICIAL_EMBEDDING_ARTIFACTS) == 6
    assert OFFICIAL_REPOSITORY == "g-luo/news-clippings"
    assert OFFICIAL_REVISION == "a2bbe9a8125f47a5c26338125c71e05be0266cf7"
    train_image = OFFICIAL_EMBEDDING_ARTIFACTS["news_clippings/embeddings/clip_image_embeddings/clip_image_embeddings_train.pkl"]
    assert train_image == {
        "size": 1001241371,
        "sha256": "3aac46a94b64cc79a8217093c0e60a9cee23a04e8454310d6455d9e7c41c0f33",
    }


def test_written_manifest_matches_pinned_constants():
    on_disk = json.loads(CHECKSUM_MANIFEST.read_text(encoding="utf-8"))
    assert on_disk == build_pinned_manifest()
    assert on_disk["source"]["revision"] == OFFICIAL_REVISION
    flat = load_checksum_manifest(CHECKSUM_MANIFEST)
    assert flat == {p: e["sha256"] for p, e in OFFICIAL_EMBEDDING_ARTIFACTS.items()}


def test_provenance_accepts_matching_and_rejects_mismatching_files(tmp_path):
    payload = b"abc"
    relative = "data/file.pkl"
    (tmp_path / "data").mkdir()
    (tmp_path / relative).write_bytes(payload)
    import hashlib

    digest = hashlib.sha256(payload).hexdigest()
    good = {relative: {"size": 3, "sha256": digest}}
    assert verify_embedding_provenance(tmp_path, good)["all_verified"] is True
    with pytest.raises(ProvenanceError):
        verify_embedding_provenance(tmp_path, {relative: {"size": 3, "sha256": "0" * 64}})
    with pytest.raises(ProvenanceError):
        verify_embedding_provenance(tmp_path, {relative: {"size": 4, "sha256": digest}})
    with pytest.raises(ProvenanceError):
        verify_embedding_provenance(tmp_path, {"missing.pkl": {"size": 3, "sha256": digest}})
