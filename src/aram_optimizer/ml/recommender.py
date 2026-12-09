"""Pure-NumPy vectorized ARAM bench-draft recommender with typed ModelArtifact contract (DESIGN §7)."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from aram_optimizer.features.macro import ChampionRoleProfile, compute_batch_macro_features
from aram_optimizer.ml.export import ModelArtifact
from aram_optimizer.ml.model import score_teams_components_numpy


def _sigmoid_scalar(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


@dataclass(frozen=True)
class PairContribution:
    c1: int
    c2: int
    c1_name: str
    c2_name: str
    pair_logit: float
    ci90: tuple[float, float]


@dataclass(frozen=True)
class RankedCandidate:
    rank: int
    team_champion_ids: list[int]
    team_champion_names: list[str]
    swaps: list[dict[str, Any]]
    win_prob: float
    win_prob_delta_pp: float
    total_delta_logit: float
    solo_delta_logit: float
    pair_delta_logit: float
    macro_delta_logit: float
    top_pairs_gained: list[PairContribution]
    top_pairs_lost: list[PairContribution]


@dataclass(frozen=True)
class RecommendationResponse:
    model_spec: str
    active_patch: str
    mode: Literal["solo_swap", "full_swap"]
    side: Literal["blue", "red", "unknown"]
    candidates_evaluated: int
    current_team_ids: list[int]
    current_win_prob: float
    recommendations: list[RankedCandidate]


class DraftRecommender:
    """Stateless in-memory NumPy recommender (zero Spark/PyTorch runtime dependencies)."""

    def __init__(self, artifact: ModelArtifact | dict[str, Any]) -> None:
        parsed = (
            artifact
            if isinstance(artifact, ModelArtifact)
            else ModelArtifact.model_validate(artifact)
        )
        self.model_spec = parsed.model_spec
        self.active_patch = parsed.active_patch
        self.patch_mean_score = parsed.patch_mean_score
        self.beta_side = parsed.beta_side

        self.champion_ids: tuple[int, ...] = tuple(parsed.champion_ids)
        self.id_to_idx: dict[int, int] = {cid: i for i, cid in enumerate(self.champion_ids)}

        self.solo_weights = np.asarray(parsed.solo_weights, dtype=np.float64)
        self.pair_matrix = np.asarray(parsed.pair_matrix, dtype=np.float64)
        self.pair_ci_low = np.asarray(parsed.pair_ci_low, dtype=np.float64)
        self.pair_ci_high = np.asarray(parsed.pair_ci_high, dtype=np.float64)
        self.macro_weights = np.asarray(parsed.macro_weights, dtype=np.float64)

        self.role_profiles: dict[int, ChampionRoleProfile] = {
            int(k): ChampionRoleProfile(**v) for k, v in parsed.role_profiles.items()
        }
        self.champion_names: dict[int, str] = {
            int(k): entry.name for k, entry in parsed.champion_metadata.items()
        }

    @classmethod
    def from_artifact_file(cls, path: Path) -> DraftRecommender:
        return cls(ModelArtifact.model_validate_json(path.read_text(encoding="utf-8")))

    def _name(self, cid: int) -> str:
        return self.champion_names.get(cid, str(cid))

    def _side_offset(self, side: Literal["blue", "red", "unknown"]) -> float:
        if side == "blue":
            return self.beta_side
        if side == "red":
            return -self.beta_side
        return 0.0

    def _pair_set(self, champ_ids: Sequence[int]) -> set[tuple[int, int]]:
        ordered = sorted(champ_ids)
        return {(ordered[a], ordered[b]) for a in range(5) for b in range(a + 1, 5)}

    def _pair_contrib(self, c1: int, c2: int) -> PairContribution:
        i, j = self.id_to_idx[c1], self.id_to_idx[c2]
        return PairContribution(
            c1=c1,
            c2=c2,
            c1_name=self._name(c1),
            c2_name=self._name(c2),
            pair_logit=float(self.pair_matrix[i, j]),
            ci90=(float(self.pair_ci_low[i, j]), float(self.pair_ci_high[i, j])),
        )

    def recommend(
        self,
        *,
        user_champion_id: int,
        teammate_champion_ids: Sequence[int],
        eligible_bench_champion_ids: Sequence[int],
        mode: Literal["solo_swap", "full_swap"] = "solo_swap",
        side: Literal["blue", "red", "unknown"] = "unknown",
        top_k: int = 5,
    ) -> RecommendationResponse:
        """Rank candidate bench swaps in a single vectorized NumPy pass (DESIGN §7)."""
        current_team = [user_champion_id, *teammate_champion_ids]
        if len(set(current_team)) != 5:
            raise ValueError("Current 5-champion team must contain 5 distinct champion IDs")

        bench_clean = [
            c for c in dict.fromkeys(eligible_bench_champion_ids) if c not in current_team
        ]
        unknown = sorted((set(current_team) | set(bench_clean)) - set(self.id_to_idx.keys()))
        if unknown:
            raise ValueError(f"Unknown champion IDs not in model artifact: {unknown}")

        if mode == "solo_swap":
            candidate_teams = [current_team] + [
                [bench_cid, *teammate_champion_ids] for bench_cid in bench_clean
            ]
        else:
            pool = current_team + bench_clean
            candidate_teams = [list(combo) for combo in itertools.combinations(pool, 5)]

        # Index 0 is always current_team in both solo_swap and combinations(current_team + bench, 5)
        cand_id_arr = np.asarray(candidate_teams, dtype=np.int64)
        cand_idx_arr = np.vectorize(self.id_to_idx.__getitem__)(cand_id_arr)
        cand_macro = (
            compute_batch_macro_features(cand_id_arr, self.role_profiles)
            if self.macro_weights.size > 0
            else None
        )
        solo_arr, pair_arr, macro_arr = score_teams_components_numpy(
            cand_idx_arr,
            solo_w=self.solo_weights,
            pair_matrix=self.pair_matrix,
            macro_x=cand_macro,
            macro_u=self.macro_weights,
        )
        totals = solo_arr + pair_arr + macro_arr

        side_offset = self._side_offset(side)
        cur_solo, cur_pair, cur_macro = float(solo_arr[0]), float(pair_arr[0]), float(macro_arr[0])
        cur_score = float(totals[0])
        cur_prob = _sigmoid_scalar(cur_score - self.patch_mean_score + side_offset)
        cur_pairs = self._pair_set(current_team)
        cur_set = set(current_team)

        top_indices = np.argsort(-totals)[: min(top_k, len(candidate_teams))]
        ranked: list[RankedCandidate] = []

        for rank, idx in enumerate(top_indices, start=1):
            i = int(idx)
            team = candidate_teams[i]
            solo, pair, macro, total = (
                float(solo_arr[i]),
                float(pair_arr[i]),
                float(macro_arr[i]),
                float(totals[i]),
            )
            prob = _sigmoid_scalar(total - self.patch_mean_score + side_offset)

            team_set = set(team)
            swaps = [
                {
                    "drop_champion_id": d,
                    "drop_champion_name": self._name(d),
                    "pick_champion_id": p,
                    "pick_champion_name": self._name(p),
                }
                for d, p in zip(sorted(cur_set - team_set), sorted(team_set - cur_set), strict=True)
            ]

            new_pairs = self._pair_set(team)
            gained = sorted(
                (self._pair_contrib(c1, c2) for (c1, c2) in (new_pairs - cur_pairs)),
                key=lambda x: x.pair_logit,
                reverse=True,
            )[:3]
            lost = sorted(
                (self._pair_contrib(c1, c2) for (c1, c2) in (cur_pairs - new_pairs)),
                key=lambda x: x.pair_logit,
                reverse=True,
            )[:3]

            ranked.append(
                RankedCandidate(
                    rank=rank,
                    team_champion_ids=team,
                    team_champion_names=[self._name(c) for c in team],
                    swaps=swaps,
                    win_prob=prob,
                    win_prob_delta_pp=(prob - cur_prob) * 100.0,
                    total_delta_logit=total - cur_score,
                    solo_delta_logit=solo - cur_solo,
                    pair_delta_logit=pair - cur_pair,
                    macro_delta_logit=macro - cur_macro,
                    top_pairs_gained=gained,
                    top_pairs_lost=lost,
                )
            )

        return RecommendationResponse(
            model_spec=self.model_spec,
            active_patch=self.active_patch,
            mode=mode,
            side=side,
            candidates_evaluated=len(candidate_teams),
            current_team_ids=current_team,
            current_win_prob=cur_prob,
            recommendations=ranked,
        )
