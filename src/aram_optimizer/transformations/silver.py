"""Bronze -> Silver normalization, whole-match quarantine, and Delta MERGE writers (DESIGN-v2 §6.1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from aram_optimizer.quality.contracts import (
    ARAM_QUEUE_ID,
    EXPECTED_PARTICIPANTS,
    EXPECTED_TEAM_SIZE,
    TEAM_BLUE_ID,
    TEAM_RED_ID,
    QuarantineReason,
)
from aram_optimizer.spark.delta import write_delta_table

if TYPE_CHECKING:
    from pyspark.sql import DataFrame


@dataclass(frozen=True)
class SilverTables:
    """Container for all Silver-layer outputs produced from Bronze raw matches."""

    matches: DataFrame
    quarantine: DataFrame
    participants: DataFrame
    team_compositions: DataFrame


def build_silver_tables(
    raw_matches_df: DataFrame,
    *,
    min_duration_sec: int = 300,
) -> SilverTables:
    """Normalize raw Riot match-v5 rows into Silver tables with whole-match quarantine.

    Any match violating §6.1 invariants (wrong queue, remake, short duration,
    missing/null participants, wrong team size, intra-team duplicate, cross-team
    duplicate, or inconsistent win outcome) is quarantined in full—neither of its
    teams enters ``silver_team_compositions``.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    # Deduplicate idempotently by matchId, keeping the most recent ingestion record.
    dedup_window = Window.partitionBy(F.col("metadata.matchId")).orderBy(
        F.col("_ingested_at").desc_nulls_last()
    )
    deduped = (
        raw_matches_df.withColumn("_rn", F.row_number().over(dedup_window))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )

    patch_expr = F.when(
        F.regexp_extract(F.coalesce(F.col("info.gameVersion"), F.lit("")), r"^(\d+\.\d+)", 1) != "",
        F.regexp_extract(F.col("info.gameVersion"), r"^(\d+\.\d+)", 1),
    ).otherwise(F.lit("unknown"))

    mutators = F.coalesce(F.col("info.gameModeMutators"), F.array().cast("array<string>"))
    map_variant_expr = (
        F.when(F.array_contains(mutators, F.lit("mapskin_map12_bloom")), F.lit("koeshins_crossing"))
        .when(
            F.array_contains(mutators, F.lit("mapskin_ha_bilgewater"))
            | (F.col("info.mapId") == F.lit(14)),
            F.lit("butchers_bridge"),
        )
        .when(F.col("info.mapId") == F.lit(12), F.lit("howling_abyss"))
        .when(F.col("info.mapId").isNotNull(), F.concat(F.lit("map_"), F.col("info.mapId")))
        .otherwise(F.lit("unknown"))
    )

    annotated = (
        deduped.withColumn("match_id", F.col("metadata.matchId"))
        .withColumn("patch_version", patch_expr)
        .withColumn(
            "region",
            F.coalesce(F.col("_region"), F.col("info.platformId"), F.lit("unknown")),
        )
        .withColumn("routing", F.coalesce(F.col("_routing"), F.lit("unknown")))
        .withColumn("map_variant", map_variant_expr)
        .withColumn("game_duration_sec", F.col("info.gameDuration"))
        .withColumn("game_creation_ts", F.to_timestamp(F.col("info.gameCreation") / F.lit(1000.0)))
        .withColumn(
            "_has_early_surrender",
            F.when(
                F.col("info.participants").isNotNull(),
                F.expr(
                    "exists(info.participants, p -> coalesce(p.gameEndedInEarlySurrender, false))"
                ),
            ).otherwise(F.lit(False)),
        )
        .withColumn(
            "_has_null_champ",
            F.when(
                F.col("info.participants").isNotNull(),
                F.expr("exists(info.participants, p -> p.championId IS NULL)"),
            ).otherwise(F.lit(False)),
        )
        .withColumn(
            "_blue_champs",
            F.when(
                F.col("info.participants").isNotNull(),
                F.expr(
                    f"transform(filter(info.participants, p -> p.teamId = {TEAM_BLUE_ID}), p -> p.championId)"
                ),
            ),
        )
        .withColumn(
            "_red_champs",
            F.when(
                F.col("info.participants").isNotNull(),
                F.expr(
                    f"transform(filter(info.participants, p -> p.teamId = {TEAM_RED_ID}), p -> p.championId)"
                ),
            ),
        )
        .withColumn(
            "_blue_wins",
            F.when(
                F.col("info.participants").isNotNull(),
                F.expr(
                    f"size(filter(info.participants, p -> p.teamId = {TEAM_BLUE_ID} AND coalesce(p.win, false)))"
                ),
            ).otherwise(F.lit(0)),
        )
        .withColumn(
            "_red_wins",
            F.when(
                F.col("info.participants").isNotNull(),
                F.expr(
                    f"size(filter(info.participants, p -> p.teamId = {TEAM_RED_ID} AND coalesce(p.win, false)))"
                ),
            ).otherwise(F.lit(0)),
        )
    )

    valid_outcome_expr = (
        (F.col("_blue_wins") == F.lit(EXPECTED_TEAM_SIZE)) & (F.col("_red_wins") == F.lit(0))
    ) | ((F.col("_blue_wins") == F.lit(0)) & (F.col("_red_wins") == F.lit(EXPECTED_TEAM_SIZE)))

    quarantine_reason_expr = (
        F.when(
            F.col("info.queueId").isNull() | (F.col("info.queueId") != F.lit(ARAM_QUEUE_ID)),
            F.lit(QuarantineReason.WRONG_QUEUE.value),
        )
        .when(
            F.col("info.participants").isNull(),
            F.lit(QuarantineReason.BAD_PARTICIPANT_COUNT.value),
        )
        .when(
            (F.coalesce(F.col("info.endOfGameResult"), F.lit("")) == F.lit("Abort_Early"))
            | F.col("_has_early_surrender"),
            F.lit(QuarantineReason.REMAKE.value),
        )
        .when(
            F.col("game_duration_sec").isNull()
            | (F.col("game_duration_sec") < F.lit(min_duration_sec)),
            F.lit(QuarantineReason.SHORT_GAME.value),
        )
        .when(
            F.size(F.col("info.participants")) != F.lit(EXPECTED_PARTICIPANTS),
            F.lit(QuarantineReason.BAD_PARTICIPANT_COUNT.value),
        )
        .when(F.col("_has_null_champ"), F.lit(QuarantineReason.NULL_CHAMPION.value))
        .when(
            (F.size(F.col("_blue_champs")) != F.lit(EXPECTED_TEAM_SIZE))
            | (F.size(F.col("_red_champs")) != F.lit(EXPECTED_TEAM_SIZE)),
            F.lit(QuarantineReason.BAD_TEAM_SIZE.value),
        )
        .when(
            (F.size(F.array_distinct(F.col("_blue_champs"))) != F.lit(EXPECTED_TEAM_SIZE))
            | (F.size(F.array_distinct(F.col("_red_champs"))) != F.lit(EXPECTED_TEAM_SIZE)),
            F.lit(QuarantineReason.DUPLICATE_CHAMPION.value),
        )
        .when(
            F.size(F.array_intersect(F.col("_blue_champs"), F.col("_red_champs"))) > F.lit(0),
            F.lit(QuarantineReason.CROSS_TEAM_DUPLICATE.value),
        )
        .when(~valid_outcome_expr, F.lit(QuarantineReason.BAD_OUTCOME.value))
        .otherwise(F.lit(None).cast("string"))
    )

    classified = annotated.withColumn("_quarantine_reason", quarantine_reason_expr)

    quarantine_df = classified.filter(F.col("_quarantine_reason").isNotNull()).select(
        "match_id",
        "patch_version",
        "region",
        "game_duration_sec",
        "_quarantine_reason",
        "_ingested_at",
    )

    valid = classified.filter(F.col("_quarantine_reason").isNull())

    participants_df = valid.select(
        "match_id",
        "patch_version",
        "region",
        "map_variant",
        F.explode("info.participants").alias("p"),
    ).select(
        "match_id",
        F.col("p.teamId").cast("int").alias("team_id"),
        F.sha2(F.coalesce(F.col("p.puuid"), F.lit("")), 256).alias("puuid_hash"),
        F.col("p.championId").cast("int").alias("champion_id"),
        F.col("p.win").cast("boolean").alias("win"),
        F.col("p.physicalDamageDealtToChampions").cast("long").alias("physical_damage_dealt"),
        F.col("p.magicDamageDealtToChampions").cast("long").alias("magic_damage_dealt"),
        F.col("p.trueDamageDealtToChampions").cast("long").alias("true_damage_dealt"),
        F.col("p.totalDamageTaken").cast("long").alias("damage_taken"),
        F.col("p.timeCCingOthers").cast("int").alias("cc_score"),
        F.col("p.goldEarned").cast("int").alias("gold_earned"),
        "patch_version",
        "region",
        "map_variant",
    )

    winning_team_df = (
        participants_df.filter(F.col("win"))
        .groupBy("match_id")
        .agg(F.first("team_id").alias("winning_team_id"))
    )

    matches_df = valid.join(winning_team_df, on="match_id", how="left").select(
        "match_id",
        "patch_version",
        "region",
        "routing",
        "map_variant",
        "game_duration_sec",
        "winning_team_id",
        "game_creation_ts",
        "_ingested_at",
    )

    team_compositions_df = participants_df.groupBy(
        "match_id", "team_id", "patch_version", "map_variant", "region"
    ).agg(
        F.array_sort(F.collect_list("champion_id")).alias("champ_ids"),
        F.max(F.col("win").cast("int")).alias("win"),
    )

    return SilverTables(
        matches=matches_df,
        quarantine=quarantine_df,
        participants=participants_df,
        team_compositions=team_compositions_df,
    )


def write_silver_delta_tables(
    tables: SilverTables,
    output_root: Path,
    *,
    mode: Literal["merge", "overwrite"] = "merge",
) -> None:
    """Persist Silver DataFrames as Delta Lake tables under ``output_root``."""
    specs: tuple[tuple[str, DataFrame, str], ...] = (
        ("silver_matches", tables.matches, "t.match_id = s.match_id"),
        ("silver_matches_quarantine", tables.quarantine, "t.match_id = s.match_id"),
        (
            "silver_match_participants",
            tables.participants,
            "t.match_id = s.match_id AND t.puuid_hash = s.puuid_hash",
        ),
        (
            "silver_team_compositions",
            tables.team_compositions,
            "t.match_id = s.match_id AND t.team_id = s.team_id",
        ),
    )
    for name, df, merge_cond in specs:
        write_delta_table(df, output_root / name, merge_cond, mode=mode)
