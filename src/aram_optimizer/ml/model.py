"""Bradley-Terry Factorization Machine with skew-symmetric counters, exact gauge fixing, and Procrustes (DESIGN §6.4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import nn

ModelSpec = Literal["M0", "M1", "M2", "M3"]


@dataclass(frozen=True)
class CanonicalParameters:
    """Gauge-fixed, prediction-preserving parameters ready for export and bootstrap intervals."""

    solo_weights: np.ndarray  # (num_patches, num_champions), weighted-mean 0 per patch
    pair_matrix: np.ndarray  # (num_champions, num_champions), symmetric double-centered P_tilde
    counter_matrix: (
        np.ndarray
    )  # (num_champions, num_champions), skew-symmetric C_tilde (C_ij = -C_ji)
    embeddings: np.ndarray  # (num_champions, k), weighted-mean 0 (and Procrustes-aligned)
    macro_weights: np.ndarray  # (num_macro_features,)
    beta_side: float


class BradleyTerryFM(nn.Module):
    """Head-to-head ARAM win-probability model supporting ablation ladder M0 -> M3 + counters.

    Convention: A = Blue (team 100), B = Red (team 200), so ``beta_side > 0``
    indicates a Blue-side advantage:

        logit P(A beats B) = S(A) - S(B) + sum_{i in A, j in B} C_ij + beta_side
        S(T) = sum_{i in T} w_{i,p} + sum_{i<j in T} <v_i, v_j> + u^T f_macro(T)
        C_ij = <a_i, b_j> - <a_j, b_i>  (exact skew-symmetry: C_ij = -C_ji)
    """

    def __init__(
        self,
        *,
        num_champions: int,
        num_patches: int,
        num_macro_features: int,
        embedding_dim: int = 8,
        counter_dim: int = 4,
        spec: ModelSpec = "M3",
    ) -> None:
        super().__init__()
        self.num_champions = num_champions
        self.num_patches = num_patches
        self.num_macro_features = num_macro_features
        self.embedding_dim = embedding_dim if spec == "M3" else 0
        self.counter_dim = counter_dim if spec == "M3" else 0
        self.spec: ModelSpec = spec

        self.beta_side = nn.Parameter(torch.zeros(1, dtype=torch.float64))

        if spec in ("M1", "M2", "M3"):
            self.w = nn.Parameter(torch.zeros((num_patches, num_champions), dtype=torch.float64))
        else:
            self.register_parameter("w", None)

        if spec in ("M2", "M3") and num_macro_features > 0:
            self.u = nn.Parameter(torch.zeros(num_macro_features, dtype=torch.float64))
        else:
            self.register_parameter("u", None)

        if spec == "M3" and embedding_dim > 0:
            self.v = nn.Parameter(
                torch.randn((num_champions, embedding_dim), dtype=torch.float64) * 0.05
            )
        else:
            self.register_parameter("v", None)

        if spec == "M3" and counter_dim > 0:
            self.a_ctr = nn.Parameter(
                torch.randn((num_champions, counter_dim), dtype=torch.float64) * 0.05
            )
            self.b_ctr = nn.Parameter(
                torch.randn((num_champions, counter_dim), dtype=torch.float64) * 0.05
            )
        else:
            self.register_parameter("a_ctr", None)
            self.register_parameter("b_ctr", None)

    def team_score(
        self,
        team_idx: torch.Tensor,
        patch_idx: torch.Tensor,
        macro_x: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute additive score ``S(T)`` for a batch of 5-champion teams."""
        batch_size = team_idx.shape[0]
        score = torch.zeros(batch_size, dtype=torch.float64, device=team_idx.device)

        if self.w is not None:
            score = score + self.w[patch_idx[:, None], team_idx].sum(dim=1)

        if self.v is not None:
            # Exact FM identity: sum_{a<b} <v_a, v_b> = 0.5 * (||sum v_a||^2 - sum ||v_a||^2)
            emb = self.v[team_idx]  # (B, 5, K)
            sum_sq = emb.sum(dim=1).pow(2).sum(dim=1)
            sq_sum = emb.pow(2).sum(dim=(1, 2))
            score = score + 0.5 * (sum_sq - sq_sum)

        if self.u is not None and macro_x is not None:
            score = score + (macro_x * self.u).sum(dim=1)

        return score

    def matchup_counter_score(
        self,
        team_a: torch.Tensor,
        team_b: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact O(5D) skew-symmetric cross-team counter sum ``sum_{i in A, j in B} C_ij``."""
        if self.a_ctr is None or self.b_ctr is None:
            return torch.zeros(team_a.shape[0], dtype=torch.float64, device=team_a.device)

        sum_a_team_a = self.a_ctr[team_a].sum(dim=1)  # (B, D)
        sum_b_team_b = self.b_ctr[team_b].sum(dim=1)  # (B, D)
        sum_b_team_a = self.b_ctr[team_a].sum(dim=1)  # (B, D)
        sum_a_team_b = self.a_ctr[team_b].sum(dim=1)  # (B, D)
        return (sum_a_team_a * sum_b_team_b - sum_b_team_a * sum_a_team_b).sum(dim=1)

    def forward(
        self,
        team_a: torch.Tensor,
        team_b: torch.Tensor,
        patch_idx: torch.Tensor,
        macro_a: torch.Tensor | None = None,
        macro_b: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return match-level Blue-win log-odds ``S(A) - S(B) + C(A, B) + beta_side``."""
        return (
            self.team_score(team_a, patch_idx, macro_a)
            - self.team_score(team_b, patch_idx, macro_b)
            + self.matchup_counter_score(team_a, team_b)
            + self.beta_side
        )

    def extract_raw_numpy(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Export raw parameter tensors as float64 NumPy arrays."""
        with torch.no_grad():
            w = (
                self.w.detach().cpu().numpy().copy()
                if self.w is not None
                else np.zeros((self.num_patches, self.num_champions), dtype=np.float64)
            )
            v = (
                self.v.detach().cpu().numpy().copy()
                if self.v is not None
                else np.zeros((self.num_champions, 0), dtype=np.float64)
            )
            a_ctr = (
                self.a_ctr.detach().cpu().numpy().copy()
                if self.a_ctr is not None
                else np.zeros((self.num_champions, 0), dtype=np.float64)
            )
            b_ctr = (
                self.b_ctr.detach().cpu().numpy().copy()
                if self.b_ctr is not None
                else np.zeros((self.num_champions, 0), dtype=np.float64)
            )
            u = (
                self.u.detach().cpu().numpy().copy()
                if self.u is not None
                else np.zeros(self.num_macro_features, dtype=np.float64)
            )
            beta = float(self.beta_side.detach().cpu().item())
        return w, v, a_ctr, b_ctr, u, beta


def canonicalize_parameters(
    *,
    w: np.ndarray,
    v: np.ndarray,
    u: np.ndarray,
    beta_side: float,
    pick_weights: np.ndarray,
    a_ctr: np.ndarray | None = None,
    b_ctr: np.ndarray | None = None,
) -> CanonicalParameters:
    """Map raw Bradley-Terry FM + Counter parameters to exact canonical, prediction-preserving form.

    Uses pick-rate weights ``p`` summing to 1 over all champions (including ``j = i``):
      * Synergy: ``v_tilde_i = v_i - sum_j p_j v_j``, ``P_tilde = v_tilde @ v_tilde.T``
      * Counters: ``C = A B^T - B A^T``, ``c_i = sum_j p_j C_ij``, ``C_tilde_ij = C_ij - c_i + c_j``
      * Solo fold-back: ``w_tilde_{p,i} = w_{p,i} + 4*(r_i - r_bar) + 5*c_i``, centered per patch

    Every match prediction ``S(A) - S(B) + C(A, B) + beta_side`` is preserved identically.
    """
    p = np.asarray(pick_weights, dtype=np.float64)
    p_sum = float(np.sum(p))
    p = np.full(w.shape[1], 1.0 / w.shape[1], dtype=np.float64) if p_sum <= 0.0 else p / p_sum

    num_champs = w.shape[1]
    if v.size > 0 and v.shape[1] > 0:
        v_bar = p @ v  # (K,)
        v_tilde = v - v_bar[None, :]
        r = v @ v_bar  # (C,)
        r_bar = float(np.dot(v_bar, v_bar))
        p_tilde = v_tilde @ v_tilde.T
    else:
        v_tilde = np.zeros((num_champs, 0), dtype=np.float64)
        r = np.zeros(num_champs, dtype=np.float64)
        r_bar = 0.0
        p_tilde = np.zeros((num_champs, num_champs), dtype=np.float64)

    # Exact skew-symmetric counter canonicalization: C_tilde_ij = C_ij - c_i + c_j
    if a_ctr is not None and b_ctr is not None and a_ctr.size > 0 and a_ctr.shape[1] > 0:
        c_raw = a_ctr @ b_ctr.T - b_ctr @ a_ctr.T
        c_row = c_raw @ p  # (C,), weighted mean counter strength vs. field (sum_i p_i c_i = 0)
        c_tilde = c_raw - c_row[:, None] + c_row[None, :]
        np.fill_diagonal(c_tilde, 0.0)
    else:
        c_row = np.zeros(num_champs, dtype=np.float64)
        c_tilde = np.zeros((num_champs, num_champs), dtype=np.float64)

    # Fold synergy (4x) and counter (5x) row offsets into solo terms, then center per patch
    w_folded = w + 4.0 * (r - r_bar)[None, :] + 5.0 * c_row[None, :]
    patch_means = w_folded @ p  # (P,)
    w_tilde = w_folded - patch_means[:, None]

    return CanonicalParameters(
        solo_weights=w_tilde,
        pair_matrix=p_tilde,
        counter_matrix=c_tilde,
        embeddings=v_tilde,
        macro_weights=np.asarray(u, dtype=np.float64).copy(),
        beta_side=float(beta_side),
    )


def procrustes_align_embeddings(
    source_v: np.ndarray,
    target_v: np.ndarray,
) -> np.ndarray:
    """Orthogonally align centered ``source_v`` to ``target_v`` via SVD Procrustes (DESIGN §6.4)."""
    if source_v.size == 0 or source_v.shape[1] == 0:
        return source_v.copy()
    cross = source_v.T @ target_v
    u_mat, _, vt_mat = np.linalg.svd(cross)
    rot = u_mat @ vt_mat
    return source_v @ rot


def score_teams_components_numpy(
    teams: np.ndarray,
    *,
    solo_w: np.ndarray,
    pair_matrix: np.ndarray,
    macro_x: np.ndarray | None = None,
    macro_u: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized NumPy team scorer returning ``(solo, pair, macro)`` component arrays."""
    solo = solo_w[teams].sum(axis=1)
    idx_a = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 3])
    idx_b = np.array([1, 2, 3, 4, 2, 3, 4, 3, 4, 4])
    pair = pair_matrix[teams[:, idx_a], teams[:, idx_b]].sum(axis=1)
    if macro_x is not None and macro_u is not None and macro_u.size > 0:
        macro = macro_x @ macro_u
    else:
        macro = np.zeros(len(teams), dtype=np.float64)
    return solo, pair, macro


def score_teams_numpy(
    teams: np.ndarray,
    *,
    solo_w: np.ndarray,
    pair_matrix: np.ndarray,
    macro_x: np.ndarray | None = None,
    macro_u: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized NumPy team scorer returning total additive score ``S(T)``."""
    solo, pair, macro = score_teams_components_numpy(
        teams,
        solo_w=solo_w,
        pair_matrix=pair_matrix,
        macro_x=macro_x,
        macro_u=macro_u,
    )
    return solo + pair + macro


def score_matchup_counters_numpy(
    team_a: np.ndarray,
    team_b: np.ndarray,
    *,
    counter_matrix: np.ndarray,
) -> np.ndarray:
    """Vectorized NumPy cross-team counter sum ``sum_{i in A, j in B} C_ij``."""
    # team_a: (N, 5), team_b: (N, 5) -> gather (N, 5, 5) and sum over last two axes
    return counter_matrix[team_a[:, :, None], team_b[:, None, :]].sum(axis=(1, 2))
