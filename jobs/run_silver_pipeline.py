"""Thin Databricks / CLI entry point for the Bronze -> Silver Delta pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from aram_optimizer.config import get_settings
from aram_optimizer.schemas import raw_match_v5_schema
from aram_optimizer.spark.session import get_or_create_spark_session
from aram_optimizer.transformations.silver import build_silver_tables, write_silver_delta_tables


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ARAM Bronze -> Silver pipeline")
    parser.add_argument("--landing-path", type=Path, required=True, help="Input JSONL/JSON path")
    parser.add_argument(
        "--output-root", type=Path, required=True, help="Output Delta root directory"
    )
    parser.add_argument(
        "--min-duration-sec",
        type=int,
        default=None,
        help="Minimum valid ARAM match duration in seconds",
    )
    parser.add_argument(
        "--write-mode",
        choices=["merge", "overwrite"],
        default="merge",
        help="Delta write strategy (default: idempotent merge upsert)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    settings = get_settings()
    min_duration = args.min_duration_sec or settings.min_game_duration_sec

    spark, created_locally = get_or_create_spark_session(
        app_name="aram-silver-pipeline",
        master=settings.spark_master,
        shuffle_partitions=settings.spark_shuffle_partitions,
    )
    try:
        raw_df = spark.read.schema(raw_match_v5_schema()).json(str(args.landing_path))
        silver_tables = build_silver_tables(raw_df, min_duration_sec=min_duration)
        write_silver_delta_tables(silver_tables, args.output_root, mode=args.write_mode)
    finally:
        if created_locally:
            spark.stop()


if __name__ == "__main__":
    main()
