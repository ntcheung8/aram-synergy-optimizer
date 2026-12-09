"""Local PySpark tests for §6.2 zero-join in-row pair generation and guards."""

from __future__ import annotations

import pytest

from aram_optimizer.transformations.pairs import generate_team_pairs


@pytest.mark.spark
def test_generate_team_pairs_emits_exact_ten_ordered_pairs(spark) -> None:
    df = spark.createDataFrame(
        [
            ("NA1_1", 100, 1, "14.23", [54, 21, 117, 32, 61]),
            ("NA1_1", 200, 0, "14.23", [51, 57, 99, 101, 222]),
        ],
        schema="match_id string, team_id int, win int, patch_version string, champ_ids array<int>",
    )

    pairs_df = generate_team_pairs(df, validate=True)
    rows = pairs_df.collect()
    assert len(rows) == 20

    blue_pairs = {(r["c1"], r["c2"]) for r in rows if r["team_id"] == 100}
    expected_blue = {
        (21, 32),
        (21, 54),
        (21, 61),
        (21, 117),
        (32, 54),
        (32, 61),
        (32, 117),
        (54, 61),
        (54, 117),
        (61, 117),
    }
    assert blue_pairs == expected_blue
    assert all(r["c1"] < r["c2"] for r in rows)


@pytest.mark.spark
@pytest.mark.parametrize(
    "bad_champs",
    [
        [21, 32, 54, 61],  # Only 4 champions
        [21, 32, 54, 61, None],  # Null champion
        [21, 21, 54, 61, 117],  # Duplicate champion
    ],
)
def test_generate_team_pairs_fails_loudly_on_contract_violation(spark, bad_champs) -> None:
    df = spark.createDataFrame(
        [("NA1_BAD", 100, 1, "14.23", bad_champs)],
        schema="match_id string, team_id int, win int, patch_version string, champ_ids array<int>",
    )

    with pytest.raises(ValueError, match="generate_team_pairs contract violation"):
        generate_team_pairs(df, validate=True)
