"""Statistical power check gate on real Gold pair counts (DESIGN §3 & §11 Phase 3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from pyspark.sql import DataFrame


@dataclass(frozen=True)
class PowerCheckReport:
    """Empirical power summary determining whether to ship M3 (FM synergy) or pivot to M2."""

    total_matches: int
    total_team_rows: int
    total_pair_observations: int
    observed_unique_pairs: int
    mean_games_per_pair: float
    median_games_per_pair: float
    p90_games_per_pair: float
    pairs_ge_2000: int
    pairs_ge_4900: int
    min_pairs_gate: int
    gate_passed: bool
    recommended_path: Literal["M3_FM_SYNERGY", "M2_SOLO_MACRO_FIRST"]


def evaluate_power_from_pair_counts(
    pair_counts: Sequence[int],
    *,
    total_matches: int,
    min_pairs_ge_2000: int = 200,
) -> PowerCheckReport:
    """Evaluate the §3 statistical power gate from pooled per-pair game counts."""
    counts = np.asarray([int(c) for c in pair_counts if c > 0], dtype=np.int64)
    total_teams = total_matches * 2

    if counts.size == 0:
        return PowerCheckReport(
            total_matches=total_matches,
            total_team_rows=total_teams,
            total_pair_observations=0,
            observed_unique_pairs=0,
            mean_games_per_pair=0.0,
            median_games_per_pair=0.0,
            p90_games_per_pair=0.0,
            pairs_ge_2000=0,
            pairs_ge_4900=0,
            min_pairs_gate=min_pairs_ge_2000,
            gate_passed=False,
            recommended_path="M2_SOLO_MACRO_FIRST",
        )

    pairs_ge_2000 = int(np.sum(counts >= 2000))
    pairs_ge_4900 = int(np.sum(counts >= 4900))
    gate_passed = pairs_ge_2000 >= min_pairs_ge_2000

    return PowerCheckReport(
        total_matches=total_matches,
        total_team_rows=total_teams,
        total_pair_observations=int(np.sum(counts)),
        observed_unique_pairs=int(counts.size),
        mean_games_per_pair=float(np.mean(counts)),
        median_games_per_pair=float(np.median(counts)),
        p90_games_per_pair=float(np.percentile(counts, 90)),
        pairs_ge_2000=pairs_ge_2000,
        pairs_ge_4900=pairs_ge_4900,
        min_pairs_gate=min_pairs_ge_2000,
        gate_passed=gate_passed,
        recommended_path="M3_FM_SYNERGY" if gate_passed else "M2_SOLO_MACRO_FIRST",
    )


def evaluate_power_from_gold(
    pair_diagnostics_df: DataFrame,
    *,
    total_matches: int,
    min_pairs_ge_2000: int = 200,
) -> PowerCheckReport:
    """Pool ``gold_champion_pair_diagnostics`` across patches by ``(c1, c2)`` and run §3 gate."""
    from pyspark.sql import functions as F

    pooled = pair_diagnostics_df.groupBy("c1", "c2").agg(F.sum("games").alias("total_games"))
    counts = [int(row["total_games"]) for row in pooled.select("total_games").collect()]
    return evaluate_power_from_pair_counts(
        counts,
        total_matches=total_matches,
        min_pairs_ge_2000=min_pairs_ge_2000,
    )
