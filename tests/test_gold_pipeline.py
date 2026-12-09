"""End-to-end local PySpark + Delta Lake tests for Silver -> Gold pipeline (Phase 3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from aram_optimizer.ingestion.synthetic import generate_synthetic_dataset, write_jsonl
from aram_optimizer.quality.power_check import evaluate_power_from_gold
from jobs.run_gold_pipeline import main as run_gold_main
from jobs.run_silver_pipeline import main as run_silver_main


@pytest.mark.spark
def test_end_to_end_silver_to_gold_delta_pipeline(spark, tmp_path: Path) -> None:
    records = generate_synthetic_dataset(
        num_valid=16,
        include_quarantine_cases=True,
        include_duplicate_match_id=True,
    )
    landing_file = write_jsonl(tmp_path / "landing.jsonl", records)
    silver_root = tmp_path / "silver"
    gold_root = tmp_path / "gold"

    run_silver_main(["--landing-path", str(landing_file), "--output-root", str(silver_root)])
    run_gold_main(["--silver-root", str(silver_root), "--gold-root", str(gold_root)])

    solo_df = spark.read.format("delta").load(str(gold_root / "gold_champion_solo_stats"))
    pairs_df = spark.read.format("delta").load(str(gold_root / "gold_champion_pair_diagnostics"))
    match_feat_df = spark.read.format("delta").load(str(gold_root / "gold_team_match_features"))

    # 1. Solo stats: Empirical Bayes win rate always shrinks toward 0.50
    solo_rows = solo_df.collect()
    assert len(solo_rows) > 0
    for r in solo_rows:
        assert 0.0 < r["pick_rate"] <= 1.0
        if r["raw_win_rate"] > 0.5:
            assert 0.5 < r["eb_win_rate"] < r["raw_win_rate"]
        elif r["raw_win_rate"] < 0.5:
            assert r["raw_win_rate"] < r["eb_win_rate"] < 0.5
        else:
            assert r["eb_win_rate"] == pytest.approx(0.5)

    # 2. Pair diagnostics: 16 valid matches * 2 teams * 10 pairs = 320 total pair observations
    pair_rows = pairs_df.collect()
    assert sum(int(r["games"]) for r in pair_rows) == 320
    assert all(r["c1"] < r["c2"] for r in pair_rows)
    assert all(r["shrunk_lift_logit"] is not None for r in pair_rows)

    # 3. Head-to-head match features: exactly 1 row per valid match (16 rows)
    feat_rows = match_feat_df.collect()
    assert len(feat_rows) == 16
    for r in feat_rows:
        assert len(r["team_a_champs"]) == 5
        assert len(r["team_b_champs"]) == 5
        assert r["a_wins"] in (0, 1)
        assert 0.0 <= r["team_a_ap_ad_balance"] <= 1.0
        assert 0.0 <= r["team_b_ap_ad_balance"] <= 1.0

    # 4. Power Check Gate runs cleanly on Gold Delta table
    power = evaluate_power_from_gold(pairs_df, total_matches=16)
    assert power.total_pair_observations == 320
    assert power.gate_passed is False
    assert power.recommended_path == "M2_SOLO_MACRO_FIRST"

    # 5. Real-Gold training entry point reads Gold Delta directly and exports serving artifacts
    from jobs.run_train_model import main as run_train_main

    artifacts_dir = tmp_path / "artifacts"
    run_train_main(
        [
            "--gold-root",
            str(gold_root),
            "--output-dir",
            str(artifacts_dir),
            "--bootstraps",
            "3",
            "--epochs",
            "10",
        ]
    )
    assert (artifacts_dir / "model_artifact.json").exists()
    assert (artifacts_dir / "synergy_graph.json").exists()
