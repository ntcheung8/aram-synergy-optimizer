"""Thin Databricks / CLI entry point to build silver_champion_patch_dim."""

from __future__ import annotations

import argparse
from pathlib import Path

from aram_optimizer.config import get_settings
from aram_optimizer.spark.session import get_or_create_spark_session
from aram_optimizer.transformations.champion_dim import (
    build_champion_patch_dim,
    write_champion_patch_dim_delta,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build silver_champion_patch_dim Delta table")
    parser.add_argument(
        "--ddragon-path",
        type=Path,
        required=True,
        help="Path or glob to normalized Data Dragon champions_*.jsonl files",
    )
    parser.add_argument(
        "--modifiers-csv",
        type=Path,
        default=Path("data/reference/aram_balance_modifiers.csv"),
        help="Path to curated ARAM balance modifiers CSV",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Output Silver Delta root directory",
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

    spark, created_locally = get_or_create_spark_session(
        app_name="aram-champion-dim",
        master=settings.spark_master,
        shuffle_partitions=settings.spark_shuffle_partitions,
    )
    try:
        ddragon_df = spark.read.json(str(args.ddragon_path))
        modifiers_df = None
        if args.modifiers_csv and args.modifiers_csv.exists():
            modifiers_df = spark.read.option("header", "true").csv(str(args.modifiers_csv))

        dim_df = build_champion_patch_dim(ddragon_df, modifiers_df)
        write_champion_patch_dim_delta(dim_df, args.output_root, mode=args.write_mode)
    finally:
        if created_locally:
            spark.stop()


if __name__ == "__main__":
    main()
