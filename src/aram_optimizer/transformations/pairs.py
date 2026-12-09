"""Zero-join in-row champion pair generation with defensive contract guards (DESIGN-v2 §6.2)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from aram_optimizer.quality.contracts import EXPECTED_PAIRS_PER_TEAM, EXPECTED_TEAM_SIZE

if TYPE_CHECKING:
    from pyspark.sql import DataFrame


def generate_team_pairs(
    team_comps_df: DataFrame,
    *,
    validate: bool = True,
) -> DataFrame:
    """Explode each 5-champion team row into its C(5, 2) = 10 ordered pairs (c1 < c2).

    Uses an in-row Spark SQL ``transform`` + ``sequence`` expression to avoid any
    join shuffle. When ``validate=True``, verifies input and output contracts in
    two single-pass ``agg`` scans rather than multiple ``count`` actions.
    """
    from pyspark.sql import functions as F

    input_count: int | None = None
    if validate:
        in_stats = team_comps_df.agg(
            F.count(F.lit(1)).alias("n_rows"),
            F.sum(
                F.when(
                    F.col("champ_ids").isNull()
                    | (F.size(F.col("champ_ids")) != F.lit(EXPECTED_TEAM_SIZE))
                    | F.expr("exists(champ_ids, x -> x IS NULL)")
                    | (F.size(F.array_distinct(F.col("champ_ids"))) != F.lit(EXPECTED_TEAM_SIZE)),
                    F.lit(1),
                ).otherwise(F.lit(0))
            ).alias("bad_rows"),
        ).first()
        bad_rows = int(in_stats["bad_rows"] or 0) if in_stats is not None else 0
        if bad_rows > 0:
            raise ValueError(
                f"generate_team_pairs contract violation: {bad_rows} input team row(s) "
                f"do not have exactly {EXPECTED_TEAM_SIZE} distinct, non-null champion IDs."
            )
        input_count = int(in_stats["n_rows"] or 0) if in_stats is not None else 0

    pairs_df = (
        team_comps_df.withColumn("_sorted_champs", F.array_sort(F.col("champ_ids")))
        .select(
            "match_id",
            "team_id",
            "win",
            "patch_version",
            F.explode(
                F.expr(
                    """
                    flatten(transform(sequence(0, 3), i ->
                        transform(sequence(i + 1, 4), j ->
                            named_struct('c1', _sorted_champs[i], 'c2', _sorted_champs[j]))))
                    """
                )
            ).alias("pair"),
        )
        .select("match_id", "team_id", "win", "patch_version", "pair.c1", "pair.c2")
    )

    if validate and input_count is not None:
        out_stats = pairs_df.agg(
            F.count(F.lit(1)).alias("n_pairs"),
            F.sum(
                F.when(F.col("c1").isNull() | F.col("c2").isNull(), F.lit(1)).otherwise(F.lit(0))
            ).alias("null_pairs"),
        ).first()
        output_count = int(out_stats["n_pairs"] or 0) if out_stats is not None else 0
        null_pairs = int(out_stats["null_pairs"] or 0) if out_stats is not None else 0
        expected_count = input_count * EXPECTED_PAIRS_PER_TEAM
        if output_count != expected_count:
            raise ValueError(
                f"generate_team_pairs output count mismatch: expected {expected_count} "
                f"({EXPECTED_PAIRS_PER_TEAM} * {input_count}), got {output_count}."
            )
        if null_pairs > 0:
            raise ValueError(
                f"generate_team_pairs emitted {null_pairs} row(s) with NULL champion IDs."
            )

    return pairs_df
