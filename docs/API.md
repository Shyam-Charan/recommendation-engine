# Hybrid Recommendation API

## Run locally

```bash
python -m pip install -r requirements-api.txt
uvicorn api.main:app --reload
```

OpenAPI UI: `http://127.0.0.1:8000/docs`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/recommendations/{user_id}` | Return top-K unseen items |
| GET | `/evaluation` | Run leave-one-out Hit Rate@K evaluation |

### Recommendation strategy

For known users, the hybrid score combines:
- User-based collaborative filtering (similar users' ratings).
- Item-item collaborative similarity (items represented by their user-rating vectors).
- A small popularity tie-breaker.

The `collaborative_weight` query parameter controls the balance between user-based
and item-item signals. Already-rated items are excluded.

For unknown users, the API returns a popularity-based fallback. This handles new-user
cold start; it does not claim to solve new-item cold start because the supplied dataset
contains no descriptive metadata for unseen items.

Scores are normalized ranking signals, not rating predictions or probabilities.

## Evaluation and limitations

The evaluation endpoint uses the repository's existing deterministic leave-one-out
split and reports Hit Rate@K for user-based collaborative filtering and the popularity
baseline. The synthetic dataset contains 60 users, 45 items and 631 ratings with
constructed preference groups. Results demonstrate the implementation pipeline only;
they are not evidence of real-world recommendation quality.

The item-item component is interaction-based collaborative filtering, not metadata-driven
content-based filtering. A future extension can add item descriptions/tags and a genuine
content-based representation.
