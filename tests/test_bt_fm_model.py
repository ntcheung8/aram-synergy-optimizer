"""Unit tests for Bradley-Terry FM canonical gauge fixing, Procrustes, and ablation ladder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from aram_optimizer.ml.datasets import build_synthetic_training_dataset
from aram_optimizer.ml.export import export_model_artifact, export_synergy_graph_json
from aram_optimizer.ml.model import (
    canonicalize_parameters,
    procrustes_align_embeddings,
    score_matchup_counters_numpy,
    score_teams_numpy,
)
from aram_optimizer.ml.train import run_ablation_and_bootstrap


@pytest.mark.unit
def test_canonicalization_preserves_predictions_within_1e6_and_is_gauge_invariant() -> None:
    rng = np.random.default_rng(123)
    n_patches, n_champs, k, n_macro = 3, 20, 6, 4

    w = rng.normal(0.0, 0.4, size=(n_patches, n_champs))
    v = rng.normal(0.0, 0.3, size=(n_champs, k))
    a_ctr = rng.normal(0.0, 0.25, size=(n_champs, 4))
    b_ctr = rng.normal(0.0, 0.25, size=(n_champs, 4))
    u = rng.normal(0.0, 0.2, size=n_macro)
    beta_side = 0.07
    pick_weights = rng.uniform(0.2, 1.0, size=n_champs)
    pick_weights /= pick_weights.sum()

    # Random gauge transformation: constant shift + embedding translation + orthogonal rotation
    c_shift = rng.normal(0.0, 2.0, size=(n_patches, 1))
    mu_shift = rng.normal(0.0, 1.5, size=(1, k))
    q_rot, _ = np.linalg.qr(rng.normal(size=(k, k)))

    v_shifted = (v + mu_shift) @ q_rot
    # Fold exact translation offset back into w so the transformed model has identical predictions
    w_shifted = w + c_shift - 4.0 * (v @ mu_shift.ravel())[None, :]

    canon_orig = canonicalize_parameters(
        w=w, v=v, a_ctr=a_ctr, b_ctr=b_ctr, u=u, beta_side=beta_side, pick_weights=pick_weights
    )
    canon_gauge = canonicalize_parameters(
        w=w_shifted,
        v=v_shifted,
        a_ctr=a_ctr,
        b_ctr=b_ctr,
        u=u,
        beta_side=beta_side,
        pick_weights=pick_weights,
    )

    # Exact skew-symmetry & zero pick-rate-weighted row mean on canonical counter matrix
    assert np.allclose(canon_orig.counter_matrix, -canon_orig.counter_matrix.T, atol=1e-12)
    assert np.allclose(canon_orig.counter_matrix @ pick_weights, 0.0, atol=1e-12)

    # 1. Predictions before and after canonicalization match to well within 1e-6
    n_eval = 100
    teams_a = np.array([np.sort(rng.choice(n_champs, 5, replace=False)) for _ in range(n_eval)])
    teams_b = np.array([np.sort(rng.choice(n_champs, 5, replace=False)) for _ in range(n_eval)])
    macro_a = rng.normal(size=(n_eval, n_macro))
    macro_b = rng.normal(size=(n_eval, n_macro))

    raw_pair = v @ v.T
    raw_ctr = a_ctr @ b_ctr.T - b_ctr @ a_ctr.T
    for p_idx in range(n_patches):
        raw_logits = (
            score_teams_numpy(
                teams_a, solo_w=w[p_idx], pair_matrix=raw_pair, macro_x=macro_a, macro_u=u
            )
            - score_teams_numpy(
                teams_b, solo_w=w[p_idx], pair_matrix=raw_pair, macro_x=macro_b, macro_u=u
            )
            + score_matchup_counters_numpy(teams_a, teams_b, counter_matrix=raw_ctr)
            + beta_side
        )
        canon_logits = (
            score_teams_numpy(
                teams_a,
                solo_w=canon_orig.solo_weights[p_idx],
                pair_matrix=canon_orig.pair_matrix,
                macro_x=macro_a,
                macro_u=canon_orig.macro_weights,
            )
            - score_teams_numpy(
                teams_b,
                solo_w=canon_orig.solo_weights[p_idx],
                pair_matrix=canon_orig.pair_matrix,
                macro_x=macro_b,
                macro_u=canon_orig.macro_weights,
            )
            + score_matchup_counters_numpy(
                teams_a, teams_b, counter_matrix=canon_orig.counter_matrix
            )
            + canon_orig.beta_side
        )
        assert np.max(np.abs(raw_logits - canon_logits)) < 1e-6

    # 2. Canonical solo and pair terms are strictly invariant under translation + rotation + shift
    assert np.allclose(canon_orig.pair_matrix, canon_gauge.pair_matrix, atol=1e-10)
    assert np.allclose(canon_orig.solo_weights, canon_gauge.solo_weights, atol=1e-10)

    # 3. Procrustes recovers exact orthogonal rotation and preserves inner products
    aligned = procrustes_align_embeddings(canon_gauge.embeddings, canon_orig.embeddings)
    assert np.allclose(aligned, canon_orig.embeddings, atol=1e-10)
    assert np.allclose(aligned @ aligned.T, canon_orig.pair_matrix, atol=1e-10)


@pytest.mark.unit
def test_temporal_ablation_bootstrap_and_exports(tmp_path: Path) -> None:
    dataset, profiles, metadata = build_synthetic_training_dataset(num_matches=300, seed=99)

    report, selected_params, _ = run_ablation_and_bootstrap(
        dataset,
        embedding_dim=4,
        num_bootstraps=4,
        epochs=30,
        bootstrap_epochs=15,
        seed=99,
    )

    assert set(report.metrics_by_model.keys()) == {
        "M0",
        "M1",
        "M2",
        "M3",
        "M3_prime_cold_start",
    }
    assert report.recommended_model in ("M2", "M3")
    assert report.uncertainty.pair_ci_low.shape == (20, 20)
    assert np.all(report.uncertainty.pair_ci_low <= report.uncertainty.pair_ci_high + 1e-12)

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
        model_spec=report.recommended_model,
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

    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    assert artifact_path.exists()
    assert len(graph["nodes"]) == 20
    assert len(graph["edges"]) == 190  # C(20, 2)
    assert len(graph["counters"]) == 190  # C(20, 2) antisymmetric matchups
