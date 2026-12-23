from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["service"] == "hybrid-recommendation-api"


def test_known_user_gets_unseen_recommendations():
    response = client.get("/recommendations/user_0?top_k=5")
    assert response.status_code == 200
    payload = response.json()
    assert payload["cold_start"] is False
    assert len(payload["recommendations"]) <= 5
    assert all(item["item_id"] not in {"item_1", "item_5", "item_6"} for item in payload["recommendations"])


def test_unknown_user_uses_popularity_fallback():
    response = client.get("/recommendations/new_user?top_k=3")
    assert response.status_code == 200
    payload = response.json()
    assert payload["cold_start"] is True
    assert payload["strategy"] == "popularity_cold_start"
    assert len(payload["recommendations"]) == 3


def test_evaluation_endpoint():
    response = client.get("/evaluation?top_k=5")
    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset_users"] == 60
    assert payload["dataset_items"] == 45
    assert "collaborative" in payload["hit_rate_at_k"]
    assert "popularity_baseline" in payload["hit_rate_at_k"]
    assert "hybrid" in payload["hit_rate_at_k"]
