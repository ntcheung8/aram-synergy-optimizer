"""Unit tests for the vectorized NumPy DraftRecommender and FastAPI endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from aram_optimizer.ml.datasets import build_synthetic_training_dataset
from aram_optimizer.ml.export import export_model_artifact, export_synergy_graph_json
from aram_optimizer.ml.recommender import DraftRecommender
from aram_optimizer.ml.train import run_ablation_and_bootstrap


@pytest.fixture
def trained_artifacts(tmp_path: Path) -> tuple[DraftRecommender, Path]:
    dataset, profiles, metadata = build_synthetic_training_dataset(num_matches=240, seed=55)
    report, selected_params, _ = run_ablation_and_bootstrap(
        dataset,
        embedding_dim=4,
        num_bootstraps=4,
        epochs=25,
        bootstrap_epochs=10,
        seed=55,
    )
    artifact_path = export_model_artifact(
        tmp_path / "model_artifact.json",
        canonical=selected_params,
        uncertainty=report.uncertainty,
        champion_ids=dataset.champion_ids,
        active_patch="14.23",
        active_patch_idx=1,
        patch_mean_score=0.0,
        role_profiles=profiles,
        champion_metadata=metadata,
        model_spec="M3",
    )
    graph_path = export_synergy_graph_json(
        tmp_path / "synergy_graph.json",
        canonical=selected_params,
        uncertainty=report.uncertainty,
        champion_ids=dataset.champion_ids,
        pick_weights=dataset.pick_weights,
        active_patch="14.23",
        active_patch_idx=1,
        champion_metadata=metadata,
    )
    return DraftRecommender.from_artifact_file(artifact_path), graph_path


@pytest.mark.unit
def test_recommender_solo_swap_and_full_swap_3003_candidates(
    trained_artifacts: tuple[DraftRecommender, Path],
) -> None:
    recommender, _ = trained_artifacts
    pool = list(recommender.champion_ids[:15])
    user_champ = pool[0]
    teammates = pool[1:5]
    bench = pool[5:15]  # 10 bench champions -> C(15, 5) = 3,003 full-swap candidates

    solo_res = recommender.recommend(
        user_champion_id=user_champ,
        teammate_champion_ids=teammates,
        eligible_bench_champion_ids=bench,
        mode="solo_swap",
        side="unknown",
        top_k=5,
    )
    assert solo_res.candidates_evaluated == 11
    assert len(solo_res.recommendations) == 5

    # Exact additive log-odds explainability invariant (§7.3)
    for rec in solo_res.recommendations:
        part_sum = rec.solo_delta_logit + rec.pair_delta_logit + rec.macro_delta_logit
        assert np.isclose(part_sum, rec.total_delta_logit, atol=1e-12)

    # Full-swap enumerates all 3,003 combinations
    full_res = recommender.recommend(
        user_champion_id=user_champ,
        teammate_champion_ids=teammates,
        eligible_bench_champion_ids=bench,
        mode="full_swap",
        side="blue",
        top_k=3,
    )
    assert full_res.candidates_evaluated == 3003
    assert len(full_res.recommendations) == 3

    # Side convention: beta_side never alters candidate ranking
    red_res = recommender.recommend(
        user_champion_id=user_champ,
        teammate_champion_ids=teammates,
        eligible_bench_champion_ids=bench,
        mode="solo_swap",
        side="red",
        top_k=5,
    )
    assert [r.team_champion_ids for r in red_res.recommendations] == [
        r.team_champion_ids for r in solo_res.recommendations
    ]


@pytest.mark.unit
def test_fastapi_endpoints_health_recommend_and_synergy_graph(
    trained_artifacts: tuple[DraftRecommender, Path],
) -> None:
    recommender, graph_path = trained_artifacts
    app = create_app(recommender=recommender, synergy_graph_path=graph_path)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    pool = list(recommender.champion_ids[:10])
    resp = client.post(
        "/v1/recommend",
        json={
            "user_champion_id": pool[0],
            "teammate_champion_ids": pool[1:5],
            "eligible_bench_champion_ids": pool[5:10],
            "mode": "solo_swap",
            "side": "blue",
            "top_k": 3,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["candidates_evaluated"] == 6
    assert len(body["recommendations"]) == 3

    graph_resp = client.get("/v1/synergy-graph")
    assert graph_resp.status_code == 200
    graph_body = graph_resp.json()
    assert len(graph_body["nodes"]) == 20
    assert all("community_id" in n for n in graph_body["nodes"])
    assert json.loads(graph_path.read_text(encoding="utf-8"))["patch"] == "14.23"

    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "ARAM Champion Synergy Network" in ui_resp.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/js/main.js").status_code == 200


@pytest.mark.unit
def test_inprocess_load_test_runs_solo_and_full_swap(
    trained_artifacts: tuple[DraftRecommender, Path],
) -> None:
    from jobs.run_load_test import format_latency_markdown, run_inprocess_load_test

    recommender, _ = trained_artifacts
    summaries = run_inprocess_load_test(recommender, num_requests=5, seed=7)
    assert [s.mode for s in summaries] == ["solo_swap", "full_swap"]
    assert summaries[0].candidates_per_request == 11
    assert summaries[1].candidates_per_request == 3003
    md = format_latency_markdown(summaries)
    assert "| `solo_swap` |" in md
    assert "| `full_swap` |" in md
