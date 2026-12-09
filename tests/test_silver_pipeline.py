"""Local PySpark + Delta Lake integration tests for Bronze -> Silver normalization."""

from __future__ import annotations

from pathlib import Path

import pytest

from aram_optimizer.ingestion.synthetic import (
    build_quarantine_edge_cases,
    generate_synthetic_dataset,
    write_jsonl,
)
from aram_optimizer.quality.contracts import QuarantineReason
from aram_optimizer.schemas import raw_match_v5_schema
from aram_optimizer.transformations.silver import build_silver_tables, write_silver_delta_tables


@pytest.mark.spark
def test_silver_pipeline_deduplicates_quarantines_and_writes_delta(spark, tmp_path: Path) -> None:
    records = generate_synthetic_dataset(
        num_valid=4,
        include_quarantine_cases=True,
        include_duplicate_match_id=True,
    )
    landing_file = write_jsonl(tmp_path / "landing" / "aram_batch.jsonl", records)

    raw_df = spark.read.schema(raw_match_v5_schema()).json(str(landing_file))
    tables = build_silver_tables(raw_df, min_duration_sec=300)

    # 4 unique valid matches (duplicate NA1_VALID_0000 collapsed to 1)
    assert tables.matches.count() == 4
    assert tables.participants.count() == 40
    assert tables.team_compositions.count() == 8

    # All 7 malformed matches routed to quarantine with exact matching reason codes
    quarantine_rows = {
        row["match_id"]: row["_quarantine_reason"] for row in tables.quarantine.collect()
    }
    expected_cases = {
        payload["metadata"]["matchId"]: reason.value
        for reason, payload in build_quarantine_edge_cases().items()
    }
    assert quarantine_rows == expected_cases
    assert set(quarantine_rows.values()) == {r.value for r in QuarantineReason}

    # Whole-match quarantine invariant: zero quarantined match_ids in silver_team_compositions
    valid_match_ids = {
        row["match_id"] for row in tables.team_compositions.select("match_id").collect()
    }
    assert valid_match_ids.isdisjoint(set(quarantine_rows.keys()))

    # Every Silver team composition has 5 sorted, distinct, non-null champion IDs
    for row in tables.team_compositions.collect():
        champs = row["champ_ids"]
        assert len(champs) == 5
        assert all(c is not None for c in champs)
        assert champs == sorted(set(champs))

    # PUUIDs are SHA-256 hashed (64 hex chars), never raw
    sample_hash = tables.participants.select("puuid_hash").first()["puuid_hash"]
    assert len(sample_hash) == 64
    assert not sample_hash.startswith("puuid-")

    # Round-trip Delta Lake write & read verification
    delta_root = tmp_path / "delta_silver"
    write_silver_delta_tables(tables, delta_root, mode="merge")
    reloaded = spark.read.format("delta").load(str(delta_root / "silver_team_compositions"))
    assert reloaded.count() == 8


@pytest.mark.spark
def test_silver_job_entrypoint_is_idempotent_with_delta_merge(spark, tmp_path: Path) -> None:
    from aram_optimizer.ingestion.synthetic import build_synthetic_match
    from jobs.run_silver_pipeline import main as run_silver_main

    batch_1 = write_jsonl(
        tmp_path / "batch1.jsonl",
        [
            build_synthetic_match("NA1_INC_0001", seed=201),
            build_synthetic_match("NA1_INC_0002", seed=202),
        ],
    )
    # Batch 2 overlaps NA1_INC_0002 and adds NA1_INC_0003
    batch_2 = write_jsonl(
        tmp_path / "batch2.jsonl",
        [
            build_synthetic_match("NA1_INC_0002", seed=202, ingested_at="2026-12-08T13:00:00Z"),
            build_synthetic_match("NA1_INC_0003", seed=203, ingested_at="2026-12-08T13:00:00Z"),
        ],
    )
    delta_root = tmp_path / "delta_incremental"

    run_silver_main(["--landing-path", str(batch_1), "--output-root", str(delta_root)])
    run_silver_main(["--landing-path", str(batch_2), "--output-root", str(delta_root)])

    # Active SparkSession must not have been stopped by the job entry point
    matches_df = spark.read.format("delta").load(str(delta_root / "silver_matches"))
    comps_df = spark.read.format("delta").load(str(delta_root / "silver_team_compositions"))
    assert matches_df.count() == 3
    assert comps_df.count() == 6
