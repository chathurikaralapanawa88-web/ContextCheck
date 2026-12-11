from typing import Literal

import numpy as np


def cosine_similarity(image: np.ndarray, text: np.ndarray) -> np.ndarray:
    image_norm = np.linalg.norm(image, axis=-1)
    text_norm = np.linalg.norm(text, axis=-1)
    denominator = image_norm * text_norm
    if np.any(denominator == 0):
        raise ValueError("cosine similarity is undefined for zero vectors")
    return np.sum(image * text, axis=-1) / denominator


def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings.astype(np.float64), axis=-1, keepdims=True)
    if np.any(norms == 0) or not np.all(np.isfinite(norms)):
        raise ValueError("cannot normalize zero or non-finite vectors")
    return (embeddings / norms).astype(np.float32)


def normalized_cosine(image_normalized: np.ndarray, text_normalized: np.ndarray) -> np.ndarray:
    """Cosine of already-normalized rows, accumulated in float64."""
    product = image_normalized.astype(np.float64) * text_normalized.astype(np.float64)
    return np.clip(product.sum(axis=-1), -1.0, 1.0)


def mismatch_score_from_cosine(cosine: np.ndarray) -> np.ndarray:
    """Rank score in [0, 1]; higher means a more likely mismatch.

    This is a monotone transform of cosine similarity, not a probability.
    """
    return (1.0 - np.asarray(cosine, dtype=np.float64)) / 2.0


def feature_names(embedding_dimension: int) -> list[str]:
    names = [f"abs_diff_{index}" for index in range(embedding_dimension)]
    names += [f"product_{index}" for index in range(embedding_dimension)]
    names.append("cosine_similarity")
    return names


def build_interaction_features(
    image_normalized: np.ndarray, text_normalized: np.ndarray
) -> np.ndarray:
    """[|u - v|, u * v, cos(u, v)] from L2-normalized embeddings (float32).

    Only embeddings enter this function; no identifiers or metadata can leak in.
    """
    if image_normalized.shape != text_normalized.shape or image_normalized.ndim != 2:
        raise ValueError("image and text must be equal two-dimensional arrays")
    rows, dimension = image_normalized.shape
    features = np.empty((rows, 2 * dimension + 1), dtype=np.float32)
    features[:, :dimension] = np.abs(image_normalized - text_normalized)
    features[:, dimension : 2 * dimension] = image_normalized * text_normalized
    features[:, -1] = normalized_cosine(image_normalized, text_normalized)
    return features


def clip_interaction_features(
    image: np.ndarray,
    text: np.ndarray,
    interaction: Literal["elementwise_product", "absolute_difference"] = (
        "elementwise_product"
    ),
) -> np.ndarray:
    if image.shape != text.shape or image.ndim != 2:
        raise ValueError("image and text must be equal two-dimensional arrays")
    if interaction == "elementwise_product":
        return image * text
    if interaction == "absolute_difference":
        return np.abs(image - text)
    raise ValueError(f"unsupported interaction: {interaction}")

