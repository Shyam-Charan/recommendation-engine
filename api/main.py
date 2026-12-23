"""FastAPI interface for the hybrid recommendation engine."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.collaborative import recommend as collaborative_recommend
from src.data import load_ratings
from src.evaluate import evaluate, leave_one_out
from src.hybrid import recommend_hybrid

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "sample_data.json"
USERS, ITEMS, MATRIX = load_ratings(DATA_PATH)
USER_INDEX = {user: index for index, user in enumerate(USERS)}

app = FastAPI(
    title="Hybrid Recommendation API",
    description="Hybrid ranking using similar users, similar items and a popularity fallback.",
    version="2.0.0",
)


class Recommendation(BaseModel):
    item_id: str
    score: float
    reason: str


class RecommendationResponse(BaseModel):
    user_id: str
    strategy: str
    cold_start: bool
    recommendations: list[Recommendation]
    note: str


class EvaluationResponse(BaseModel):
    dataset_users: int
    dataset_items: int
    ratings: int
    top_k: int
    hit_rate_at_k: dict[str, float]
    dataset_note: str


@app.get("/health")
def health():
    return {"status": "ok", "service": "hybrid-recommendation-api", "version": app.version}


@app.get("/recommendations/{user_id}", response_model=RecommendationResponse)
def recommendations(
    user_id: str,
    top_k: int = Query(default=5, ge=1, le=10),
    collaborative_weight: float = Query(default=0.55, ge=0.0, le=1.0),
):
    """Return top-K unseen items. Unknown/new users receive a popularity fallback."""
    known = user_id in USER_INDEX
    if known:
        rows = recommend_hybrid(
            MATRIX, USER_INDEX[user_id], top_k=top_k,
            collaborative_weight=collaborative_weight,
        )
    else:
        popularity = (MATRIX > 0).sum(axis=0).astype(float)
        order = sorted(range(len(ITEMS)), key=lambda i: (-popularity[i], i))[:top_k]
        maximum = float(popularity.max()) if len(popularity) else 1.0
        rows = [
            (i, float(popularity[i] / maximum) if maximum else 0.0,
             "popular among existing users (new-user fallback)")
            for i in order
        ]

    return RecommendationResponse(
        user_id=user_id,
        strategy="hybrid_user_item_popularity" if known else "popularity_cold_start",
        cold_start=not known,
        recommendations=[
            Recommendation(item_id=ITEMS[index], score=round(score, 4), reason=reason)
            for index, score, reason in rows
        ],
        note="Scores are normalized ranking signals, not predicted ratings or probabilities. The bundled dataset is synthetic.",
    )


@app.get("/evaluation", response_model=EvaluationResponse)
def evaluation(top_k: int = Query(default=5, ge=1, le=10)):
    """Run reproducible leave-one-out evaluation against the popularity baseline."""
    metrics = evaluate(MATRIX, top_k=top_k, seed=0)
    train, hidden = leave_one_out(MATRIX, seed=0)
    hybrid_hits = sum(
        1 for user_index, hidden_item in hidden.items()
        if hidden_item in [item for item, _, _ in recommend_hybrid(train, user_index, top_k=top_k)]
    )
    metrics["hybrid"] = hybrid_hits / len(hidden) if hidden else 0.0
    return EvaluationResponse(
        dataset_users=len(USERS),
        dataset_items=len(ITEMS),
        ratings=int((MATRIX > 0).sum()),
        top_k=top_k,
        hit_rate_at_k=metrics,
        dataset_note="Synthetic dataset with clustered preferences; this is a pipeline demonstration, not a real-world benchmark.",
    )
