"""FastAPI serving layer for sub-50ms p99 ARAM bench-draft recommendations (DESIGN §7)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from aram_optimizer import __version__
from aram_optimizer.ml.recommender import DraftRecommender


class DraftRecommendRequest(BaseModel):
    """Input contract for ARAM bench-draft swap recommendations (DESIGN §7)."""

    user_champion_id: int = Field(..., ge=1)
    teammate_champion_ids: list[int] = Field(..., min_length=4, max_length=4)
    eligible_bench_champion_ids: list[int] = Field(default_factory=list, max_length=10)
    mode: Literal["solo_swap", "full_swap"] = "solo_swap"
    side: Literal["blue", "red", "unknown"] = "unknown"
    top_k: int = Field(default=5, ge=1, le=20)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str = __version__
    model_loaded: bool = False


def create_app(
    *,
    recommender: DraftRecommender | None = None,
    synergy_graph_path: Path | None = None,
):
    """Construct the FastAPI app with optional injected recommender for zero-disk tests."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    loaded_recommender = recommender
    if loaded_recommender is None:
        artifact_env = os.environ.get("ARAM_MODEL_ARTIFACT_PATH", "").strip()
        if artifact_env and Path(artifact_env).exists():
            loaded_recommender = DraftRecommender.from_artifact_file(Path(artifact_env))

    graph_path = synergy_graph_path
    if graph_path is None:
        graph_env = os.environ.get("ARAM_SYNERGY_GRAPH_PATH", "").strip()
        if graph_env:
            graph_path = Path(graph_env)

    static_dir = Path(__file__).resolve().parent / "static"
    static_index = static_dir / "index.html"
    app = FastAPI(title="ARAM Bench-Draft & Synergy Optimizer", version=__version__)
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        if not static_index.exists():
            raise HTTPException(status_code=404, detail="UI bundle not found")
        return FileResponse(static_index)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(model_loaded=loaded_recommender is not None)

    @app.post("/v1/recommend")
    def recommend(request: DraftRecommendRequest) -> dict[str, object]:
        if loaded_recommender is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "No model artifact loaded. Train a model via jobs/run_train_model.py "
                    "and set ARAM_MODEL_ARTIFACT_PATH."
                ),
            )
        try:
            result = loaded_recommender.recommend(
                user_champion_id=request.user_champion_id,
                teammate_champion_ids=request.teammate_champion_ids,
                eligible_bench_champion_ids=request.eligible_bench_champion_ids,
                mode=request.mode,
                side=request.side,
                top_k=request.top_k,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return asdict(result)

    @app.get("/v1/synergy-graph")
    def synergy_graph() -> dict[str, object]:
        if graph_path is None or not graph_path.exists():
            raise HTTPException(
                status_code=404,
                detail="synergy_graph.json not found. Export via jobs/run_train_model.py.",
            )
        return json.loads(graph_path.read_text(encoding="utf-8"))

    return app
