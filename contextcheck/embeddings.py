import hashlib
import hmac
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


ALLOWED_PICKLE_GLOBALS = frozenset(
    {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }
)


class RestrictedNumpyUnpickler(pickle.Unpickler):
    """Allow only the globals used by the official NumPy array dictionaries."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in ALLOWED_PICKLE_GLOBALS:
            raise pickle.UnpicklingError(f"pickle global is not allowlisted: {module}.{name}")
        return super().find_class(module, name)

    def persistent_load(self, pid: Any) -> Any:
        raise pickle.UnpicklingError("persistent pickle references are not supported")


@dataclass(frozen=True)
class EmbeddingFileReport:
    path: str
    sha256: str
    entry_count: int
    dimension_counts: dict[int, int]
    dtypes: dict[str, int]
    invalid_key_count: int
    invalid_value_count: int
    non_finite_count: int
    zero_vector_count: int


def sha256_file(path: Path | str, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_checksum_manifest(path: Path | str) -> dict[str, str]:
    """Return {relative_path: sha256}. Accepts flat or pinned-source manifests."""
    with Path(path).open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("checksum manifest must be a non-empty JSON object")
    if "files" in manifest:
        files = manifest["files"]
        if not isinstance(files, dict) or not files:
            raise ValueError("checksum manifest 'files' must be a non-empty object")
        manifest = {
            relative_path: entry.get("sha256") if isinstance(entry, dict) else None
            for relative_path, entry in files.items()
        }
    normalized: dict[str, str] = {}
    for relative_path, digest in manifest.items():
        if (
            not isinstance(relative_path, str)
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in digest)
        ):
            raise ValueError(f"invalid checksum manifest entry: {relative_path!r}")
        normalized[relative_path] = digest.lower()
    return normalized


def restricted_load(path: Path | str) -> Any:
    with Path(path).open("rb") as handle:
        return RestrictedNumpyUnpickler(handle).load()


def load_verified_embeddings(
    path: Path | str,
    expected_sha256: str,
) -> dict[int, np.ndarray]:
    source_path = Path(path)
    actual_sha256 = sha256_file(source_path)
    if not hmac.compare_digest(actual_sha256, expected_sha256.lower()):
        raise ValueError(
            f"SHA-256 mismatch for {source_path}: "
            f"expected {expected_sha256.lower()}, got {actual_sha256}"
        )
    value = restricted_load(source_path)
    if not isinstance(value, dict):
        raise TypeError(f"{source_path}: embedding pickle root is not a dictionary")
    return value


def inspect_embeddings(
    embeddings: dict[int, np.ndarray],
    path: Path | str,
    expected_dimension: int,
) -> EmbeddingFileReport:
    dimension_counts: dict[int, int] = {}
    dtypes: dict[str, int] = {}
    invalid_key_count = 0
    invalid_value_count = 0
    non_finite_count = 0
    zero_vector_count = 0

    for key, value in embeddings.items():
        if isinstance(key, bool) or not isinstance(key, int):
            invalid_key_count += 1
        if (
            not isinstance(value, np.ndarray)
            or value.ndim != 1
            or value.shape != (expected_dimension,)
        ):
            invalid_value_count += 1
            continue
        dimension_counts[value.shape[0]] = dimension_counts.get(value.shape[0], 0) + 1
        dtype_name = str(value.dtype)
        dtypes[dtype_name] = dtypes.get(dtype_name, 0) + 1
        if not np.isfinite(value).all():
            non_finite_count += 1
        if np.linalg.norm(value) == 0:
            zero_vector_count += 1

    return EmbeddingFileReport(
        path=str(path),
        sha256=sha256_file(path),
        entry_count=len(embeddings),
        dimension_counts=dimension_counts,
        dtypes=dtypes,
        invalid_key_count=invalid_key_count,
        invalid_value_count=invalid_value_count,
        non_finite_count=non_finite_count,
        zero_vector_count=zero_vector_count,
    )

