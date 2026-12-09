"""Unit and Spark/DuckDB tests for §3 Power Check Gate and §5.1 pair benchmark."""

from __future__ import annotations

from pathlib import Path

import pytest

from aram_optimizer.benchmarks.pair_benchmark import (
    BenchmarkResult,
    format_benchmark_markdown,
    run_pair_generation_benchmark,
)
from aram_optimizer.ingestion.synthetic import generate_synthetic_dataset, write_jsonl
from aram_optimizer.quality.power_check import evaluate_power_from_pair_counts
from aram_optimizer.schemas import raw_match_v5_schema
from aram_optimizer.transformations.silver import build_silver_tables


@pytest.mark.unit
def test_power_check_recommends_m2_when_below_gate() -> None:
    report = evaluate_power_from_pair_counts(
        [100] * 100 + [2500] * 50,
        total_matches=10_000,
        min_pairs_ge_2000=200,
    )
    assert report.gate_passed is False
    assert report.pairs_ge_2000 == 50
    assert report.pairs_ge_4900 == 0
    assert report.recommended_path == "M2_SOLO_MACRO_FIRST"


@pytest.mark.unit
def test_power_check_passes_gate_when_sufficient_high_n_pairs() -> None:
    report = evaluate_power_from_pair_counts(
        [2200] * 210 + [5100] * 15,
        total_matches=300_000,
        min_pairs_ge_2000=200,
    )
    assert report.gate_passed is True
    assert report.pairs_ge_2000 == 225
    assert report.pairs_ge_4900 == 15
    assert report.recommended_path == "M3_FM_SYNERGY"


@pytest.mark.unit
def test_power_check_handles_empty_counts() -> None:
    report = evaluate_power_from_pair_counts([], total_matches=0)
    assert report.observed_unique_pairs == 0
    assert report.gate_passed is False
    assert report.recommended_path == "M2_SOLO_MACRO_FIRST"


@pytest.mark.unit
def test_format_benchmark_markdown() -> None:
    md = format_benchmark_markdown(
        [
            BenchmarkResult("spark_self_join", 1.25, 190, 2000),
            BenchmarkResult("spark_in_row_explode", 0.42, 190, 2000),
            BenchmarkResult("duckdb_single_node", 0.08, 190, 2000),
        ]
    )
    assert "| `spark_self_join` | 1.2500 | 190 | 2,000 |" in md
    assert "| `duckdb_single_node` | 0.0800 | 190 | 2,000 |" in md


@pytest.mark.spark
def test_pair_benchmark_three_way_parity_across_spark_and_duckdb(spark, tmp_path: Path) -> None:
    records = generate_synthetic_dataset(
        num_valid=30,
        include_quarantine_cases=False,
        include_duplicate_match_id=False,
    )
    jsonl_path = write_jsonl(tmp_path / "matches.jsonl", records)
    raw_df = spark.read.schema(raw_match_v5_schema()).json(str(jsonl_path))
    team_comps = build_silver_tables(raw_df).team_compositions

    results = run_pair_generation_benchmark(team_comps, tmp_path / "bench", include_duckdb=True)
    assert [r.method for r in results] == [
        "spark_self_join",
        "spark_in_row_explode",
        "duckdb_single_node",
    ]
    # 30 matches * 2 teams * 10 pairs = 600 pair observations
    for r in results:
        assert r.total_pair_observations == 600
        assert r.unique_pairs > 0
        assert r.wall_clock_sec >= 0.0
