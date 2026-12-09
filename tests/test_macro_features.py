"""Unit tests for §6.4 non-linear macro features and the R² > 0.95 collinearity CI guard."""

from __future__ import annotations

import numpy as np
import pytest

from aram_optimizer.features.macro import (
    MACRO_FEATURE_NAMES,
    check_macro_collinearity,
    compute_batch_macro_features,
)
from aram_optimizer.ml.datasets import build_synthetic_training_dataset


@pytest.mark.unit
def test_allowed_non_linear_macro_features_pass_collinearity_guard() -> None:
    dataset, _, _ = build_synthetic_training_dataset(num_matches=400, seed=7)
    all_teams = np.vstack([dataset.team_a, dataset.team_b])
    all_macro = np.vstack([dataset.macro_a, dataset.macro_b])

    r2_scores = check_macro_collinearity(
        all_teams,
        all_macro,
        num_champions=len(dataset.champion_ids),
        feature_names=MACRO_FEATURE_NAMES,
        max_r2=0.95,
    )
    assert set(r2_scores.keys()) == set(MACRO_FEATURE_NAMES)
    assert all(r2 <= 0.95 for r2 in r2_scores.values())


@pytest.mark.unit
def test_linear_role_count_fails_collinearity_guard_loudly() -> None:
    dataset, profiles, _ = build_synthetic_training_dataset(num_matches=200, seed=11)
    all_teams = np.vstack([dataset.team_a, dataset.team_b])
    id_lookup = np.asarray(dataset.champion_ids, dtype=np.int64)

    # Deliberately construct a forbidden linear role count: num_frontline
    frontline_flag = np.array(
        [1.0 if profiles[int(cid)].is_frontline else 0.0 for cid in id_lookup],
        dtype=np.float64,
    )
    num_frontline = frontline_flag[all_teams].sum(axis=1, keepdims=True)
    bad_macro = np.hstack(
        [compute_batch_macro_features(id_lookup[all_teams], profiles), num_frontline]
    )

    with pytest.raises(ValueError, match="num_frontline"):
        check_macro_collinearity(
            all_teams,
            bad_macro,
            num_champions=len(dataset.champion_ids),
            feature_names=[*MACRO_FEATURE_NAMES, "num_frontline"],
            max_r2=0.95,
        )
