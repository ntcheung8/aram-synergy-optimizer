"""Silver -> Gold analytics, diagnostics, and head-to-head ML feature tables (DESIGN §6.1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from aram_optimizer.quality.contracts import TEAM_BLUE_ID, TEAM_RED_ID
from aram_optimizer.spark.delta import write_delta_table
from aram_optimizer.transformations.pairs import generate_team_pairs

if TYPE_CHECKING:
    from pyspark.sql import DataFrame


@dataclass(frozen=True)
class GoldTables:
    """Container for Phase 3 Gold-layer outputs."""

    champion_solo_stats: DataFrame
    champion_pair_diagnostics: DataFrame
    team_match_features: DataFrame


def build_champion_solo_stats(
    team_comps_df: DataFrame,
    *,
    prior_strength: float = 50.0,
) -> DataFrame:
    """Compute per-patch pick rate, raw win rate, and Empirical Bayes smoothed win rate.

    Uses a symmetric Beta(m/2, m/2) prior centered at 0.50 with total pseudo-count
    ``m = prior_strength`` so low-sample picks shrink smoothly toward 50%.
    """
    from pyspark.sql import functions as F

    alpha0 = prior_strength / 2.0
    patch_matches = team_comps_df.groupBy("patch_version").agg(
        F.countDistinct("match_id").alias("_patch_matches")
    )

    exploded = team_comps_df.select(
        "match_id",
        "patch_version",
        "win",
        F.explode("champ_ids").alias("champion_id"),
    )

    agg = exploded.groupBy("patch_version", "champion_id").agg(
        F.count(F.lit(1)).alias("games"),
        F.sum(F.col("win").cast("long")).alias("wins"),
    )

    return (
        agg.join(patch_matches, on="patch_version", how="inner")
        .withColumn("pick_rate", F.col("games") / F.col("_patch_matches"))
        .withColumn("raw_win_rate", F.col("wins") / F.col("games"))
        .withColumn(
            "eb_win_rate",
            (F.col("wins") + F.lit(alpha0)) / (F.col("games") + F.lit(prior_strength)),
        )
        .withColumn(
            "solo_logit",
            F.log(F.col("eb_win_rate") / (F.lit(1.0) - F.col("eb_win_rate"))),
        )
        .select(
            "patch_version",
            "champion_id",
            "games",
            "wins",
            "pick_rate",
            "raw_win_rate",
            "eb_win_rate",
            "solo_logit",
        )
    )


def build_champion_pair_diagnostics(
    team_comps_df: DataFrame,
    solo_stats_df: DataFrame,
    *,
    pair_prior_strength: float = 200.0,
    validate_pairs: bool = True,
) -> DataFrame:
    """Compute same-team pair counts and Empirical-Bayes-shrunk log-odds lift (DESIGN §6.2).

    Uses the zero-join in-row array explode. This table is a validation diagnostic
    for the Bradley-Terry FM pair terms, not the user-facing synergy source.
    """
    from pyspark.sql import functions as F

    pairs_df = generate_team_pairs(team_comps_df, validate=validate_pairs)

    pair_agg = pairs_df.groupBy("patch_version", "c1", "c2").agg(
        F.count(F.lit(1)).alias("games"),
        F.sum(F.col("win").cast("long")).alias("wins"),
    )

    solo_c1 = solo_stats_df.select(
        "patch_version",
        F.col("champion_id").alias("c1"),
        F.col("solo_logit").alias("_w_c1"),
    )
    solo_c2 = solo_stats_df.select(
        "patch_version",
        F.col("champion_id").alias("c2"),
        F.col("solo_logit").alias("_w_c2"),
    )

    # Laplace-smoothed pair probability avoids log(0) on 0% / 100% small-n pairs.
    p_laplace = (F.col("wins") + F.lit(1.0)) / (F.col("games") + F.lit(2.0))
    raw_lift = F.log(p_laplace / (F.lit(1.0) - p_laplace)) - (
        F.coalesce(F.col("_w_c1"), F.lit(0.0)) + F.coalesce(F.col("_w_c2"), F.lit(0.0))
    )
    shrink = F.col("games") / (F.col("games") + F.lit(pair_prior_strength))

    return (
        pair_agg.join(F.broadcast(solo_c1), on=["patch_version", "c1"], how="left")
        .join(F.broadcast(solo_c2), on=["patch_version", "c2"], how="left")
        .withColumn("raw_win_rate", F.col("wins") / F.col("games"))
        .withColumn("raw_lift_logit", raw_lift)
        .withColumn("shrunk_lift_logit", shrink * raw_lift)
        .withColumn("shrunk_lift_pp_approx", F.lit(25.0) * (shrink * raw_lift))
        .withColumn("se_win_rate", F.sqrt(F.lit(0.25) / F.col("games")))
        .select(
            "patch_version",
            "c1",
            "c2",
            "games",
            "wins",
            "raw_win_rate",
            "raw_lift_logit",
            "shrunk_lift_logit",
            "shrunk_lift_pp_approx",
            "se_win_rate",
        )
    )


def build_team_match_features(
    team_comps_df: DataFrame,
    participants_df: DataFrame,
) -> DataFrame:
    """Build one head-to-head row per match (A = Blue 100, B = Red 200) for Bradley-Terry training."""
    from pyspark.sql import functions as F

    # Aggregate team damage shares from participants (ratio features, non-linear in champ one-hots)
    dmg_agg = participants_df.groupBy("match_id", "team_id").agg(
        F.sum(F.coalesce(F.col("physical_damage_dealt"), F.lit(0))).alias("_phys"),
        F.sum(F.coalesce(F.col("magic_damage_dealt"), F.lit(0))).alias("_magic"),
        F.sum(F.coalesce(F.col("true_damage_dealt"), F.lit(0))).alias("_true"),
        F.sum(F.coalesce(F.col("cc_score"), F.lit(0))).alias("team_cc_score"),
    )
    total_dmg = F.greatest(
        F.col("_phys") + F.col("_magic") + F.col("_true"),
        F.lit(1),
    )
    team_dmg = (
        dmg_agg.withColumn("ad_share", F.col("_phys") / total_dmg)
        .withColumn("ap_share", F.col("_magic") / total_dmg)
        .withColumn("true_damage_share", F.col("_true") / total_dmg)
        .withColumn("ap_ad_balance", F.lit(1.0) - F.abs(F.col("ap_share") - F.col("ad_share")))
        .select(
            "match_id",
            "team_id",
            "ad_share",
            "ap_share",
            "true_damage_share",
            "ap_ad_balance",
            "team_cc_score",
        )
    )

    enriched = team_comps_df.join(team_dmg, on=["match_id", "team_id"], how="left")

    team_a = enriched.filter(F.col("team_id") == F.lit(TEAM_BLUE_ID)).select(
        "match_id",
        "patch_version",
        "map_variant",
        "region",
        F.col("champ_ids").alias("team_a_champs"),
        F.col("win").cast("int").alias("a_wins"),
        F.col("ap_share").alias("team_a_ap_share"),
        F.col("ad_share").alias("team_a_ad_share"),
        F.col("true_damage_share").alias("team_a_true_damage_share"),
        F.col("ap_ad_balance").alias("team_a_ap_ad_balance"),
    )

    team_b = enriched.filter(F.col("team_id") == F.lit(TEAM_RED_ID)).select(
        "match_id",
        F.col("champ_ids").alias("team_b_champs"),
        F.col("ap_share").alias("team_b_ap_share"),
        F.col("ad_share").alias("team_b_ad_share"),
        F.col("true_damage_share").alias("team_b_true_damage_share"),
        F.col("ap_ad_balance").alias("team_b_ap_ad_balance"),
    )

    return team_a.join(team_b, on="match_id", how="inner")


def build_gold_tables(
    team_comps_df: DataFrame,
    participants_df: DataFrame,
    *,
    solo_prior_strength: float = 50.0,
    pair_prior_strength: float = 200.0,
    validate_pairs: bool = True,
) -> GoldTables:
    """Build all Phase 3 Gold DataFrames from Silver tables."""
    solo = build_champion_solo_stats(team_comps_df, prior_strength=solo_prior_strength)
    pairs = build_champion_pair_diagnostics(
        team_comps_df,
        solo,
        pair_prior_strength=pair_prior_strength,
        validate_pairs=validate_pairs,
    )
    match_features = build_team_match_features(team_comps_df, participants_df)
    return GoldTables(
        champion_solo_stats=solo,
        champion_pair_diagnostics=pairs,
        team_match_features=match_features,
    )


def write_gold_delta_tables(
    tables: GoldTables,
    output_root: Path,
    *,
    mode: Literal["merge", "overwrite"] = "overwrite",
) -> None:
    """Persist Gold DataFrames as Delta Lake tables under ``output_root``."""
    output_root.mkdir(parents=True, exist_ok=True)
    specs: tuple[tuple[str, DataFrame, str], ...] = (
        (
            "gold_champion_solo_stats",
            tables.champion_solo_stats,
            "t.patch_version = s.patch_version AND t.champion_id = s.champion_id",
        ),
        (
            "gold_champion_pair_diagnostics",
            tables.champion_pair_diagnostics,
            "t.patch_version = s.patch_version AND t.c1 = s.c1 AND t.c2 = s.c2",
        ),
        (
            "gold_team_match_features",
            tables.team_match_features,
            "t.match_id = s.match_id",
        ),
    )

    for name, df, merge_cond in specs:
        write_delta_table(df, output_root / name, merge_cond, mode=mode)
