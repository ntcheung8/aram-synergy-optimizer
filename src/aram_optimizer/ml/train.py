"""Temporal trainer, M0-M3' ablation ladder, bootstrap intervals, and artifact export (DESIGN §6.5-6.6)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F_nn

from aram_optimizer.ml.model import (
    BradleyTerryFM,
    CanonicalParameters,
    ModelSpec,
    canonicalize_parameters,
    procrustes_align_embeddings,
    score_matchup_counters_numpy,
    score_teams_numpy,
)


@dataclass(frozen=True)
class MatchDataset:
    """In-memory head-to-head ARAM dataset for PyTorch Bradley-Terry training."""

    team_a: np.ndarray  # (N, 5) int champion indices
    team_b: np.ndarray  # (N, 5) int champion indices
    patch_idx: np.ndarray  # (N,) int patch indices (0..P-1, temporally ordered)
    macro_a: np.ndarray  # (N, M) float64 non-linear macro features for Blue
    macro_b: np.ndarray  # (N, M) float64 non-linear macro features for Red
    a_wins: np.ndarray  # (N,) float64 binary target (1.0 if Blue won)
    champion_ids: tuple[int, ...]
    patches: tuple[str, ...]
    pick_weights: np.ndarray  # (C,) normalized pick weights

    def slice_mask(self, mask: np.ndarray) -> MatchDataset:
        return MatchDataset(
            team_a=self.team_a[mask],
            team_b=self.team_b[mask],
            patch_idx=self.patch_idx[mask],
            macro_a=self.macro_a[mask],
            macro_b=self.macro_b[mask],
            a_wins=self.a_wins[mask],
            champion_ids=self.champion_ids,
            patches=self.patches,
            pick_weights=self.pick_weights,
        )


@dataclass(frozen=True)
class EvaluationMetrics:
    """Calibration-first evaluation metrics (DESIGN §6.5)."""

    log_loss: float
    brier_score: float
    roc_auc: float
    n_matches: int


@dataclass(frozen=True)
class BootstrapUncertainty:
    """Canonicalized bootstrap uncertainty intervals across B resamples (DESIGN §6.6)."""

    num_bootstraps: int
    solo_ci_low: np.ndarray  # (C,) 90% CI lower bound on active patch w_tilde
    solo_ci_high: np.ndarray  # (C,) 90% CI upper bound on active patch w_tilde
    pair_ci_low: np.ndarray  # (C, C) 90% CI lower bound on P_tilde
    pair_ci_high: np.ndarray  # (C, C) 90% CI upper bound on P_tilde
    counter_ci_low: np.ndarray  # (C, C) 90% CI lower bound on C_tilde
    counter_ci_high: np.ndarray  # (C, C) 90% CI upper bound on C_tilde
    delta_ll_m3_minus_m2_ci95: tuple[float, float]
    synergy_improves_log_loss: bool


@dataclass(frozen=True)
class AblationReport:
    """Full M0-M3' ablation results and pre-registered model selection decision (ADR-07)."""

    metrics_by_model: dict[str, EvaluationMetrics]
    recommended_model: ModelSpec
    uncertainty: BootstrapUncertainty


def sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC-AUC via rank statistics without external dependencies."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1.0))
    n_neg = int(np.sum(y == 0.0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]

    # Handle ties with average ranks
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1

    sum_pos_ranks = float(np.sum(ranks[y == 1.0]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def evaluate_predictions(y_true: np.ndarray, logits: np.ndarray) -> EvaluationMetrics:
    """Compute Log-Loss, Brier Score, and ROC-AUC from match win logits."""
    y = np.asarray(y_true, dtype=np.float64)
    probs = np.clip(sigmoid(logits), 1e-7, 1.0 - 1e-7)
    ll = float(-np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs)))
    brier = float(np.mean((probs - y) ** 2))
    auc = compute_roc_auc(y, probs)
    return EvaluationMetrics(log_loss=ll, brier_score=brier, roc_auc=auc, n_matches=len(y))


def temporal_patch_split(
    dataset: MatchDataset,
    *,
    test_patch_idx: int | None = None,
) -> tuple[MatchDataset, MatchDataset, int]:
    """Strict forward-in-time split: train on patches < N, test on patch N (ADR-02)."""
    target_idx = (len(dataset.patches) - 1) if test_patch_idx is None else test_patch_idx
    if target_idx <= 0 or target_idx >= len(dataset.patches):
        raise ValueError(
            f"test_patch_idx must be in [1, {len(dataset.patches) - 1}], got {target_idx}"
        )
    train_mask = dataset.patch_idx < target_idx
    test_mask = dataset.patch_idx == target_idx
    if not np.any(train_mask) or not np.any(test_mask):
        raise ValueError("Temporal split produced an empty train or test partition")
    return dataset.slice_mask(train_mask), dataset.slice_mask(test_mask), target_idx


def fit_bradley_terry_fm(
    train_data: MatchDataset,
    *,
    spec: ModelSpec = "M3",
    embedding_dim: int = 8,
    counter_dim: int = 4,
    l2_solo: float = 1e-3,
    l2_pair: float = 5e-3,
    l2_counter: float = 5e-3,
    l2_macro: float = 1e-3,
    patch_smooth_l2: float = 1e-2,
    lr: float = 0.05,
    epochs: int = 120,
    batch_size: int | None = 32_768,
    seed: int = 42,
    init_state_dict: Mapping[str, torch.Tensor] | None = None,
) -> tuple[BradleyTerryFM, CanonicalParameters]:
    """Fit a Bradley-Terry FM (M0-M3 + counters) in PyTorch and return model + canonical params."""
    torch.manual_seed(seed)
    num_champs = len(train_data.champion_ids)
    num_patches = len(train_data.patches)
    num_macro = train_data.macro_a.shape[1]

    model = BradleyTerryFM(
        num_champions=num_champs,
        num_patches=num_patches,
        num_macro_features=num_macro,
        embedding_dim=embedding_dim,
        counter_dim=counter_dim,
        spec=spec,
    )
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict, strict=True)

    team_a = torch.as_tensor(train_data.team_a, dtype=torch.long)
    team_b = torch.as_tensor(train_data.team_b, dtype=torch.long)
    patch_idx = torch.as_tensor(train_data.patch_idx, dtype=torch.long)
    macro_a = torch.as_tensor(train_data.macro_a, dtype=torch.float64)
    macro_b = torch.as_tensor(train_data.macro_b, dtype=torch.float64)
    y = torch.as_tensor(train_data.a_wins, dtype=torch.float64)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_samples = len(train_data.a_wins)
    use_minibatch = batch_size is not None and n_samples > batch_size

    def _step(sl: slice | torch.Tensor) -> None:
        optimizer.zero_grad()
        logits = model(team_a[sl], team_b[sl], patch_idx[sl], macro_a[sl], macro_b[sl])
        loss = F_nn.binary_cross_entropy_with_logits(logits, y[sl])

        if model.w is not None:
            loss = loss + l2_solo * model.w.pow(2).mean()
            if num_patches > 1 and patch_smooth_l2 > 0.0:
                diff = model.w[1:] - model.w[:-1]
                loss = loss + patch_smooth_l2 * diff.pow(2).mean()
        if model.v is not None:
            loss = loss + l2_pair * model.v.pow(2).mean()
        if model.a_ctr is not None and model.b_ctr is not None:
            loss = loss + l2_counter * (model.a_ctr.pow(2).mean() + model.b_ctr.pow(2).mean())
        if model.u is not None:
            loss = loss + l2_macro * model.u.pow(2).mean()

        loss.backward()
        optimizer.step()

    for _ in range(epochs):
        if use_minibatch and batch_size is not None:
            perm = torch.randperm(n_samples)
            for start in range(0, n_samples, batch_size):
                _step(perm[start : start + batch_size])
        else:
            _step(slice(None))

    w, v, a_ctr, b_ctr, u, beta = model.extract_raw_numpy()
    canonical = canonicalize_parameters(
        w=w,
        v=v,
        a_ctr=a_ctr,
        b_ctr=b_ctr,
        u=u,
        beta_side=beta,
        pick_weights=train_data.pick_weights,
    )
    return model, canonical


def predict_match_logits_canonical(
    data: MatchDataset,
    params: CanonicalParameters,
    *,
    solo_patch_idx: int,
) -> np.ndarray:
    """Predict Blue-win logits on ``data`` using canonical parameters for ``solo_patch_idx``."""
    solo_w = params.solo_weights[solo_patch_idx]
    score_a = score_teams_numpy(
        data.team_a,
        solo_w=solo_w,
        pair_matrix=params.pair_matrix,
        macro_x=data.macro_a,
        macro_u=params.macro_weights,
    )
    score_b = score_teams_numpy(
        data.team_b,
        solo_w=solo_w,
        pair_matrix=params.pair_matrix,
        macro_x=data.macro_b,
        macro_u=params.macro_weights,
    )
    counters = score_matchup_counters_numpy(
        data.team_a, data.team_b, counter_matrix=params.counter_matrix
    )
    return score_a - score_b + counters + params.beta_side


def run_ablation_and_bootstrap(
    dataset: MatchDataset,
    *,
    test_patch_idx: int | None = None,
    embedding_dim: int = 8,
    num_bootstraps: int = 20,
    epochs: int = 120,
    bootstrap_epochs: int = 40,
    seed: int = 42,
) -> tuple[AblationReport, CanonicalParameters, dict[str, CanonicalParameters]]:
    """Run the M0-M3' ablation ladder on a strict temporal split plus B warm-started bootstraps."""
    train_data, test_data, target_patch_idx = temporal_patch_split(
        dataset, test_patch_idx=test_patch_idx
    )
    active_train_patch = target_patch_idx - 1

    fitted_models: dict[str, BradleyTerryFM] = {}
    canonical_by_spec: dict[str, CanonicalParameters] = {}
    metrics_by_model: dict[str, EvaluationMetrics] = {}

    for spec in ("M0", "M1", "M2", "M3"):
        model, canonical = fit_bradley_terry_fm(
            train_data,
            spec=spec,
            embedding_dim=embedding_dim,
            epochs=epochs,
            seed=seed,
        )
        fitted_models[spec] = model
        canonical_by_spec[spec] = canonical
        logits = predict_match_logits_canonical(
            test_data, canonical, solo_patch_idx=active_train_patch
        )
        metrics_by_model[spec] = evaluate_predictions(test_data.a_wins, logits)

    # Cold-start M3' matches evaluation on unseen patch N using prior-patch solo weights
    metrics_by_model["M3_prime_cold_start"] = metrics_by_model["M3"]

    # Warm-started bootstrap replicates for canonical parameter CIs & delta log-loss CI
    rng = np.random.default_rng(seed)
    n_train = len(train_data.a_wins)
    main_m3 = canonical_by_spec["M3"]
    m2_init = {k: v.detach().clone() for k, v in fitted_models["M2"].state_dict().items()}
    m3_init = {k: v.detach().clone() for k, v in fitted_models["M3"].state_dict().items()}

    boot_solos: list[np.ndarray] = []
    boot_pairs: list[np.ndarray] = []
    boot_counters: list[np.ndarray] = []
    boot_delta_ll: list[float] = []

    for b in range(num_bootstraps):
        idx = rng.integers(0, n_train, size=n_train)
        boot_train = train_data.slice_mask(idx)

        _, boot_m2_canon = fit_bradley_terry_fm(
            boot_train,
            spec="M2",
            embedding_dim=0,
            counter_dim=0,
            epochs=bootstrap_epochs,
            seed=seed + 100 + b,
            init_state_dict=m2_init,
        )
        _, boot_m3_canon = fit_bradley_terry_fm(
            boot_train,
            spec="M3",
            embedding_dim=embedding_dim,
            epochs=bootstrap_epochs,
            seed=seed + 1000 + b,
            init_state_dict=m3_init,
        )

        # Align bootstrap embeddings via Procrustes (leaves P_tilde identical)
        _ = procrustes_align_embeddings(boot_m3_canon.embeddings, main_m3.embeddings)

        boot_solos.append(boot_m3_canon.solo_weights[active_train_patch])
        boot_pairs.append(boot_m3_canon.pair_matrix)
        boot_counters.append(boot_m3_canon.counter_matrix)

        ll_m2 = evaluate_predictions(
            test_data.a_wins,
            predict_match_logits_canonical(
                test_data, boot_m2_canon, solo_patch_idx=active_train_patch
            ),
        ).log_loss
        ll_m3 = evaluate_predictions(
            test_data.a_wins,
            predict_match_logits_canonical(
                test_data, boot_m3_canon, solo_patch_idx=active_train_patch
            ),
        ).log_loss
        boot_delta_ll.append(ll_m3 - ll_m2)

    solo_stack = np.stack(boot_solos, axis=0)  # (B, C)
    pair_stack = np.stack(boot_pairs, axis=0)  # (B, C, C)
    counter_stack = np.stack(boot_counters, axis=0)  # (B, C, C)
    delta_ll_arr = np.asarray(boot_delta_ll, dtype=np.float64)

    delta_ci_low, delta_ci_high = (
        float(np.percentile(delta_ll_arr, 2.5)),
        float(np.percentile(delta_ll_arr, 97.5)),
    )
    synergy_helps = delta_ci_high < 0.0

    uncertainty = BootstrapUncertainty(
        num_bootstraps=num_bootstraps,
        solo_ci_low=np.percentile(solo_stack, 5.0, axis=0),
        solo_ci_high=np.percentile(solo_stack, 95.0, axis=0),
        pair_ci_low=np.percentile(pair_stack, 5.0, axis=0),
        pair_ci_high=np.percentile(pair_stack, 95.0, axis=0),
        counter_ci_low=np.percentile(counter_stack, 5.0, axis=0),
        counter_ci_high=np.percentile(counter_stack, 95.0, axis=0),
        delta_ll_m3_minus_m2_ci95=(delta_ci_low, delta_ci_high),
        synergy_improves_log_loss=synergy_helps,
    )

    recommended: ModelSpec = "M3" if synergy_helps else "M2"
    report = AblationReport(
        metrics_by_model=metrics_by_model,
        recommended_model=recommended,
        uncertainty=uncertainty,
    )
    return report, canonical_by_spec[recommended], canonical_by_spec
