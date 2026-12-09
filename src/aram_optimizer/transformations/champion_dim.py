"""Silver patch-versioned champion dimension joined with ARAM balance modifiers (DESIGN §6.1)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from aram_optimizer.spark.delta import write_delta_table

if TYPE_CHECKING:
    from pyspark.sql import DataFrame


def build_champion_patch_dim(
    ddragon_champions_df: DataFrame,
    modifiers_df: DataFrame | None = None,
) -> DataFrame:
    """Build ``silver_champion_patch_dim`` by joining Data Dragon metadata with ARAM modifiers.

    Champions without an explicit row in ``modifiers_df`` for a given patch receive
    neutral default modifiers (``1.0`` for multiplicative scalars, ``0.0`` for
    additive stats such as ability haste and tenacity) so downstream ML features
    never contain ``NULL`` modifier values.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    # Deduplicate Data Dragon rows by (patch_version, champion_id), keeping newest version.
    dedup_window = Window.partitionBy("patch_version", "champion_id").orderBy(
        F.col("ddragon_version").desc_nulls_last()
    )
    base = (
        ddragon_champions_df.withColumn("_rn", F.row_number().over(dedup_window))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )

    if modifiers_df is not None:
        mods = modifiers_df.select(
            F.col("patch_version").cast("string").alias("patch_version"),
            F.col("champion_id").cast("int").alias("champion_id"),
            F.col("aram_dmg_dealt_mod").cast("double").alias("aram_dmg_dealt_mod"),
            F.col("aram_dmg_taken_mod").cast("double").alias("aram_dmg_taken_mod"),
            F.col("aram_ability_haste").cast("double").alias("aram_ability_haste"),
            F.col("aram_tenacity").cast("double").alias("aram_tenacity"),
            F.col("aram_healing_mod").cast("double").alias("aram_healing_mod"),
            F.col("aram_shielding_mod").cast("double").alias("aram_shielding_mod"),
        )
        joined = base.join(mods, on=["patch_version", "champion_id"], how="left")
    else:
        joined = (
            base.withColumn("aram_dmg_dealt_mod", F.lit(None).cast("double"))
            .withColumn("aram_dmg_taken_mod", F.lit(None).cast("double"))
            .withColumn("aram_ability_haste", F.lit(None).cast("double"))
            .withColumn("aram_tenacity", F.lit(None).cast("double"))
            .withColumn("aram_healing_mod", F.lit(None).cast("double"))
            .withColumn("aram_shielding_mod", F.lit(None).cast("double"))
        )

    return joined.select(
        F.col("patch_version").cast("string").alias("patch_version"),
        F.col("ddragon_version").cast("string").alias("ddragon_version"),
        F.col("champion_id").cast("int").alias("champion_id"),
        F.col("champion_key").cast("string").alias("champion_key"),
        F.col("name").cast("string").alias("name"),
        F.col("primary_role").cast("string").alias("primary_role"),
        F.col("roles"),
        F.col("partype").cast("string").alias("partype"),
        F.col("portrait_url").cast("string").alias("portrait_url"),
        F.col("info_attack").cast("int").alias("info_attack"),
        F.col("info_defense").cast("int").alias("info_defense"),
        F.col("info_magic").cast("int").alias("info_magic"),
        F.col("info_difficulty").cast("int").alias("info_difficulty"),
        F.coalesce(F.col("aram_dmg_dealt_mod"), F.lit(1.0)).alias("aram_dmg_dealt_mod"),
        F.coalesce(F.col("aram_dmg_taken_mod"), F.lit(1.0)).alias("aram_dmg_taken_mod"),
        F.coalesce(F.col("aram_ability_haste"), F.lit(0.0)).alias("aram_ability_haste"),
        F.coalesce(F.col("aram_tenacity"), F.lit(0.0)).alias("aram_tenacity"),
        F.coalesce(F.col("aram_healing_mod"), F.lit(1.0)).alias("aram_healing_mod"),
        F.coalesce(F.col("aram_shielding_mod"), F.lit(1.0)).alias("aram_shielding_mod"),
    )


def write_champion_patch_dim_delta(
    dim_df: DataFrame,
    output_root: Path,
    *,
    mode: Literal["merge", "overwrite"] = "merge",
) -> None:
    """Persist ``silver_champion_patch_dim`` as a Delta table (idempotent MERGE by default)."""
    write_delta_table(
        dim_df,
        output_root / "silver_champion_patch_dim",
        "t.patch_version = s.patch_version AND t.champion_id = s.champion_id",
        mode=mode,
    )
