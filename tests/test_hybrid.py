import numpy as np

from src.hybrid import recommend_hybrid


def test_hybrid_excludes_items_already_rated():
    matrix = np.array([
        [5, 4, 0, 0],
        [5, 4, 3, 0],
        [0, 0, 4, 5],
    ], dtype=float)
    results = recommend_hybrid(matrix, user_index=0, top_k=3)
    recommended = [item for item, _, _ in results]
    assert 0 not in recommended
    assert 1 not in recommended
    assert recommended


def test_hybrid_cold_start_returns_popular_items():
    matrix = np.array([
        [0, 0, 0],
        [5, 0, 0],
        [4, 3, 0],
    ], dtype=float)
    results = recommend_hybrid(matrix, user_index=0, top_k=2)
    assert results[0][0] == 0
    assert "cold-start" in results[0][2]


def test_hybrid_weight_validation():
    matrix = np.array([[5, 0], [4, 3]], dtype=float)
    try:
        recommend_hybrid(matrix, user_index=0, collaborative_weight=1.5)
    except ValueError as exc:
        assert "between 0 and 1" in str(exc)
    else:
        raise AssertionError("Expected invalid weight to raise ValueError")
