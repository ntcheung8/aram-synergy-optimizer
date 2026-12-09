"""Unit tests for synthetic match-v5 fixtures and §6.1 quarantine contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aram_optimizer.ingestion.synthetic import (
    build_quarantine_edge_cases,
    build_synthetic_match,
    generate_synthetic_dataset,
    write_jsonl,
)
from aram_optimizer.quality.contracts import (
    TEAM_BLUE_ID,
    TEAM_RED_ID,
    QuarantineReason,
    classify_match_quarantine_reason,
    extract_patch_version,
)


@pytest.mark.unit
def test_extract_patch_version() -> None:
    assert extract_patch_version("14.23.635.1234") == "14.23"
    assert extract_patch_version("15.1.100.1") == "15.1"
    assert extract_patch_version(None) == "unknown"
    assert extract_patch_version("malformed") == "unknown"


@pytest.mark.unit
def test_synthetic_valid_match_is_deterministic_and_clean() -> None:
    match_a = build_synthetic_match("NA1_TEST_1", seed=77)
    match_b = build_synthetic_match("NA1_TEST_1", seed=77)
    assert match_a == match_b
    assert classify_match_quarantine_reason(match_a) is None

    participants = match_a["info"]["participants"]
    blue = {p["championId"] for p in participants if p["teamId"] == TEAM_BLUE_ID}
    red = {p["championId"] for p in participants if p["teamId"] == TEAM_RED_ID}
    assert len(blue) == 5
    assert len(red) == 5
    assert blue.isdisjoint(red)


@pytest.mark.unit
def test_all_quarantine_reason_codes_are_covered_and_classified() -> None:
    cases = build_quarantine_edge_cases()
    assert set(cases.keys()) == set(QuarantineReason)

    for expected_reason, payload in cases.items():
        actual = classify_match_quarantine_reason(payload, min_duration_sec=300)
        assert actual is expected_reason, f"Expected {expected_reason}, got {actual}"


@pytest.mark.unit
def test_generate_dataset_and_jsonl_roundtrip(tmp_path: Path) -> None:
    records = generate_synthetic_dataset(
        num_valid=4,
        include_quarantine_cases=True,
        include_duplicate_match_id=True,
    )
    # 4 valid + 1 duplicate match_id + all QuarantineReason edge cases
    expected_total = 4 + 1 + len(QuarantineReason)
    assert len(records) == expected_total

    out_file = write_jsonl(tmp_path / "matches.jsonl", records)
    loaded = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(loaded) == expected_total
    assert loaded[0]["metadata"]["matchId"] == "NA1_VALID_0000"
