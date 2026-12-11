import pickle

import numpy as np
import pytest

from contextcheck.embeddings import (
    inspect_embeddings,
    load_checksum_manifest,
    load_verified_embeddings,
    sha256_file,
)


def test_verified_numpy_pickle_loads_and_is_inspected(tmp_path):
    path = tmp_path / "embedding.pkl"
    with path.open("wb") as handle:
        pickle.dump({7: np.ones(2, dtype=np.float32)}, handle)

    loaded = load_verified_embeddings(path, sha256_file(path))
    report = inspect_embeddings(loaded, path, expected_dimension=2)
    assert report.entry_count == 1
    assert report.dimension_counts == {2: 1}
    assert report.zero_vector_count == 0


def test_checksum_mismatch_is_rejected_before_unpickling(tmp_path):
    path = tmp_path / "embedding.pkl"
    path.write_bytes(pickle.dumps({1: np.ones(1)}))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_verified_embeddings(path, "0" * 64)


def test_unexpected_pickle_global_is_rejected(tmp_path):
    path = tmp_path / "unsafe.pkl"
    path.write_bytes(pickle.dumps({"value": range(2)}))
    with pytest.raises(pickle.UnpicklingError, match="not allowlisted"):
        load_verified_embeddings(path, sha256_file(path))


def test_manifest_rejects_malformed_digest(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text('{"file.pkl": "not-a-hash"}', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid checksum"):
        load_checksum_manifest(path)

