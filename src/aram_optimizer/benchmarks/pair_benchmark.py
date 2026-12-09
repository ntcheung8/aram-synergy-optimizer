"""§5.1 Engineering Benchmark: Spark Self-Join vs. In-Row Explode vs. DuckDB."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from aram_optimizer.transformations.pairs import generate_team_pairs

if TYPE_CHECKING:
    from pyspark.sql import DataFrame


@dataclass(frozen=True)
class BenchmarkResult:
    """Wall-clock timing and row-count parity summary for one pair-generation strategy."""

    method: str
    wall_clock_sec: float
    unique_pairs: int
    total_pair_observations: int


def _spark_self_join_pairs(team_comps_df: DataFrame) -> DataFrame:
    """Baseline Strategy 1: Explode team members and self-join on (match_id, team_id) with c1 < c2."""
    from pyspark.sql import functions as F

    exploded = team_comps_df.select(
        "match_id",
        "team_id",
        "win",
        F.explode("champ_ids").alias("champ_id"),
    )
    left = exploded.alias("a")
    right = exploded.select("match_id", "team_id", F.col("champ_id").alias("c2")).alias("b")

    return (
        left.join(
            right,
            on=(
                (F.col("a.match_id") == F.col("b.match_id"))
                & (F.col("a.team_id") == F.col("b.team_id"))
                & (F.col("a.champ_id") < F.col("b.c2"))
            ),
            how="inner",
        )
        .groupBy(F.col("a.champ_id").alias("c1"), F.col("b.c2").alias("c2"))
        .agg(
            F.count(F.lit(1)).alias("games"),
            F.sum(F.col("a.win").cast("long")).alias("wins"),
        )
    )


def _spark_in_row_explode_pairs(team_comps_df: DataFrame) -> DataFrame:
    """Strategy 2: Zero-join in-row array explode (§6.2) followed by groupBy(c1, c2)."""
    from pyspark.sql import functions as F

    pairs = generate_team_pairs(team_comps_df, validate=False)
    return pairs.groupBy("c1", "c2").agg(
        F.count(F.lit(1)).alias("games"),
        F.sum(F.col("win").cast("long")).alias("wins"),
    )


def _duckdb_pair_aggregation(parquet_dir: Path) -> tuple[int, int]:
    """Strategy 3: Single-node DuckDB SQL equivalent over the materialized Parquet files."""
    import duckdb

    glob_path = str((parquet_dir / "*.parquet").resolve())
    con = duckdb.connect(database=":memory:")
    try:
        row = con.execute(
            f"""
            WITH comps AS (
                SELECT match_id, team_id, win, list_sort(champ_ids) AS c
                FROM read_parquet('{glob_path}')
            ),
            pairs AS (
                SELECT c[i] AS c1, c[j] AS c2, win
                FROM comps,
                     range(1, 5) AS r1(i),
                     range(2, 6) AS r2(j)
                WHERE i < j
            ),
            agg AS (
                SELECT c1, c2, COUNT(*) AS games, SUM(win) AS wins
                FROM pairs
                GROUP BY c1, c2
            )
            SELECT COUNT(*) AS unique_pairs, COALESCE(SUM(games), 0) AS total_obs
            FROM agg
            """
        ).fetchone()
        if row is None:
            return 0, 0
        return int(row[0]), int(row[1])
    finally:
        con.close()


def run_pair_generation_benchmark(
    team_comps_df: DataFrame,
    work_dir: Path,
    *,
    include_duckdb: bool = True,
) -> list[BenchmarkResult]:
    """Benchmark all three §5.1 pair-generation strategies on the same input dataset."""
    from pyspark.sql import functions as F

    parquet_dir = work_dir / "bench_team_comps_parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    team_comps_df.select("match_id", "team_id", "win", "patch_version", "champ_ids").write.mode(
        "overwrite"
    ).parquet(str(parquet_dir))

    # Read from the exact same Parquet files for fair apples-to-apples I/O across Spark & DuckDB
    spark_input = team_comps_df.sparkSession.read.parquet(str(parquet_dir))

    results: list[BenchmarkResult] = []

    # 1. Spark Self-Join
    t0 = time.perf_counter()
    sj_agg = _spark_self_join_pairs(spark_input)
    sj_stats = sj_agg.agg(
        F.count(F.lit(1)).alias("unique_pairs"),
        F.coalesce(F.sum("games"), F.lit(0)).alias("total_obs"),
    ).first()
    t1 = time.perf_counter()
    results.append(
        BenchmarkResult(
            method="spark_self_join",
            wall_clock_sec=round(t1 - t0, 4),
            unique_pairs=int(sj_stats["unique_pairs"]) if sj_stats else 0,
            total_pair_observations=int(sj_stats["total_obs"]) if sj_stats else 0,
        )
    )

    # 2. Spark In-Row Explode
    t0 = time.perf_counter()
    ex_agg = _spark_in_row_explode_pairs(spark_input)
    ex_stats = ex_agg.agg(
        F.count(F.lit(1)).alias("unique_pairs"),
        F.coalesce(F.sum("games"), F.lit(0)).alias("total_obs"),
    ).first()
    t1 = time.perf_counter()
    results.append(
        BenchmarkResult(
            method="spark_in_row_explode",
            wall_clock_sec=round(t1 - t0, 4),
            unique_pairs=int(ex_stats["unique_pairs"]) if ex_stats else 0,
            total_pair_observations=int(ex_stats["total_obs"]) if ex_stats else 0,
        )
    )

    # 3. DuckDB Single-Node
    if include_duckdb:
        t0 = time.perf_counter()
        unique_pairs, total_obs = _duckdb_pair_aggregation(parquet_dir)
        t1 = time.perf_counter()
        results.append(
            BenchmarkResult(
                method="duckdb_single_node",
                wall_clock_sec=round(t1 - t0, 4),
                unique_pairs=unique_pairs,
                total_pair_observations=total_obs,
            )
        )

    # Parity invariant: all strategies must produce identical unique_pairs and total_obs
    unique_set = {r.unique_pairs for r in results}
    obs_set = {r.total_pair_observations for r in results}
    if len(unique_set) != 1 or len(obs_set) != 1:
        raise AssertionError(f"Benchmark parity mismatch across strategies: {results}")

    return results


def format_benchmark_markdown(results: list[BenchmarkResult]) -> str:
    """Format §5.1 benchmark results as a Markdown table ready for README.md."""
    lines = [
        "| Strategy | Wall Clock (s) | Unique Pairs | Pair Observations |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r.method}` | {r.wall_clock_sec:.4f} | {r.unique_pairs:,} | {r.total_pair_observations:,} |"
        )
    return "\n".join(lines)
