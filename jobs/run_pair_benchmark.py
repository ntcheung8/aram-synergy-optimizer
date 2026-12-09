"""CLI entry point for the §5.1 Spark Self-Join vs. In-Row Explode vs. DuckDB benchmark."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from aram_optimizer.benchmarks.pair_benchmark import (
    format_benchmark_markdown,
    run_pair_generation_benchmark,
)
from aram_optimizer.config import get_settings
from aram_optimizer.ingestion.synthetic import generate_synthetic_dataset, write_jsonl
from aram_optimizer.schemas import raw_match_v5_schema
from aram_optimizer.spark.session import get_or_create_spark_session
from aram_optimizer.transformations.silver import build_silver_tables


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run §5.1 pair-generation benchmark")
    parser.add_argument(
        "--silver-root",
        type=Path,
        default=None,
        help="Optional Silver Delta root directory containing silver_team_compositions",
    )
    parser.add_argument(
        "--synthetic-matches",
        type=int,
        default=2000,
        help="Number of synthetic ARAM matches to generate if --silver-root is omitted",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    settings = get_settings()

    spark, created_locally = get_or_create_spark_session(
        app_name="aram-pair-benchmark",
        master=settings.spark_master,
        shuffle_partitions=settings.spark_shuffle_partitions,
    )
    try:
        with tempfile.TemporaryDirectory(prefix="aram_bench_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            if args.silver_root is not None:
                team_comps_df = spark.read.format("delta").load(
                    str(args.silver_root / "silver_team_compositions")
                )
            else:
                records = generate_synthetic_dataset(
                    num_valid=args.synthetic_matches,
                    include_quarantine_cases=False,
                    include_duplicate_match_id=False,
                )
                jsonl_path = write_jsonl(tmp_path / "synthetic_matches.jsonl", records)
                raw_df = spark.read.schema(raw_match_v5_schema()).json(str(jsonl_path))
                team_comps_df = build_silver_tables(raw_df).team_compositions

            results = run_pair_generation_benchmark(team_comps_df, tmp_path, include_duckdb=True)
            print(format_benchmark_markdown(results))
    finally:
        if created_locally:
            spark.stop()


if __name__ == "__main__":
    main()
