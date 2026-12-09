"""Thin Databricks / CLI entry point for Silver -> Gold Delta tables and §3 Power Check Gate."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from aram_optimizer.config import get_settings
from aram_optimizer.quality.power_check import evaluate_power_from_gold
from aram_optimizer.spark.session import get_or_create_spark_session
from aram_optimizer.transformations.gold import build_gold_tables, write_gold_delta_tables


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ARAM Silver -> Gold pipeline & Power Check")
    parser.add_argument(
        "--silver-root",
        type=Path,
        required=True,
        help="Input Silver Delta root directory",
    )
    parser.add_argument(
        "--gold-root",
        type=Path,
        required=True,
        help="Output Gold Delta root directory",
    )
    parser.add_argument(
        "--solo-prior-strength",
        type=float,
        default=50.0,
        help="Beta prior pseudo-count for Empirical Bayes solo win rates",
    )
    parser.add_argument(
        "--pair-prior-strength",
        type=float,
        default=200.0,
        help="Shrinkage prior pseudo-count for diagnostic pair lift",
    )
    parser.add_argument(
        "--write-mode",
        choices=["merge", "overwrite"],
        default="overwrite",
        help="Delta write mode for Gold tables (default: overwrite)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    settings = get_settings()

    spark, created_locally = get_or_create_spark_session(
        app_name="aram-gold-pipeline",
        master=settings.spark_master,
        shuffle_partitions=settings.spark_shuffle_partitions,
    )
    try:
        matches_df = spark.read.format("delta").load(str(args.silver_root / "silver_matches"))
        team_comps_df = spark.read.format("delta").load(
            str(args.silver_root / "silver_team_compositions")
        )
        participants_df = spark.read.format("delta").load(
            str(args.silver_root / "silver_match_participants")
        )

        gold_tables = build_gold_tables(
            team_comps_df,
            participants_df,
            solo_prior_strength=args.solo_prior_strength,
            pair_prior_strength=args.pair_prior_strength,
            validate_pairs=True,
        )
        write_gold_delta_tables(gold_tables, args.gold_root, mode=args.write_mode)

        total_matches = matches_df.count()
        reloaded_pairs = spark.read.format("delta").load(
            str(args.gold_root / "gold_champion_pair_diagnostics")
        )
        power_report = evaluate_power_from_gold(reloaded_pairs, total_matches=total_matches)
        print(json.dumps(asdict(power_report), indent=2))
    finally:
        if created_locally:
            spark.stop()


if __name__ == "__main__":
    main()
