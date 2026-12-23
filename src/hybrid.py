"""Hybrid recommendation using user-based CF, item-item CF and popularity.

The bundled dataset has ratings but no item metadata. Therefore the item-item component
uses interaction vectors (not descriptive content features); this distinction is explicit.
"""
from __future__ import annotations

import numpy as np

from .collaborative import recommend as user_based_recommend
from .similarity import cosine_similarity


def _minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    result = np.zeros_like(values, dtype=float)
    if not finite.any():
        return result
    low, high = values[finite].min(), values[finite].max()
    if high > low:
        result[finite] = (values[finite] - low) / (high - low)
    elif high > 0:
        result[finite] = 1.0
    return result


def recommend_hybrid(
    user_item_matrix,
    user_index: int,
    top_k: int = 5,
    collaborative_weight: float = 0.55,
) -> list[tuple[int, float, str]]:
    """Return (item_index, normalized_score, explanation) for one known user.

    A user with no history receives a popularity fallback. Candidates already rated by
    the user are excluded. The collaborative component uses similar users; the item
    component uses item-item cosine similarity over user interaction vectors.
    """
    matrix = np.asarray(user_item_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        return []
    if not 0 <= user_index < matrix.shape[0]:
        raise IndexError("user_index is outside the user-item matrix")
    if top_k <= 0:
        return []
    if not 0.0 <= collaborative_weight <= 1.0:
        raise ValueError("collaborative_weight must be between 0 and 1")

    seen = matrix[user_index] > 0
    candidates = np.flatnonzero(~seen)
    if not len(candidates):
        return []

    popularity_raw = (matrix > 0).sum(axis=0).astype(float)
    popularity = _minmax(popularity_raw)

    if not seen.any():
        order = sorted(candidates, key=lambda i: (-popularity[i], int(i)))[:top_k]
        return [(int(i), float(popularity[i]), "popular among other users (cold-start fallback)")
                for i in order]

    user_scores = np.full(matrix.shape[1], -np.inf, dtype=float)
    for item_index, score in user_based_recommend(matrix, user_index, top_k=matrix.shape[1]):
        user_scores[item_index] = score
    user_scores = _minmax(user_scores)

    item_similarity = cosine_similarity(matrix.T)
    rated_items = np.flatnonzero(seen)
    rated_values = matrix[user_index, rated_items]
    item_scores = np.zeros(matrix.shape[1], dtype=float)
    for item_index in candidates:
        weights = item_similarity[item_index, rated_items]
        denominator = np.abs(weights).sum()
        item_scores[item_index] = (
            float(np.dot(weights, rated_values) / denominator) if denominator > 0 else 0.0
        )
    item_scores = _minmax(item_scores)

    combined = (
        collaborative_weight * user_scores
        + (1.0 - collaborative_weight) * item_scores
    )
    # A small popularity tie-breaker helps when collaborative evidence is sparse.
    combined = 0.95 * combined + 0.05 * popularity

    results = []
    for item_index in candidates:
        components = {
            "similar users": user_scores[item_index],
            "similar items": item_scores[item_index],
            "popularity": popularity[item_index],
        }
        strongest = max(components, key=components.get)
        results.append((int(item_index), float(combined[item_index]), f"recommended from {strongest}"))
    return sorted(results, key=lambda row: (-row[1], row[0]))[:top_k]
