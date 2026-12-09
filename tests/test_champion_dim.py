"""Local PySpark + Delta Lake tests for silver_champion_patch_dim (DESIGN §6.1)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from aram_optimizer.ingestion.ddragon import ChampionMetadataRecord
from jobs.run_champion_dim import main as run_champion_dim_main


def _sample_records(patch: str, version: str) -> list[dict[str, object]]:
    return [
        asdict(
            ChampionMetadataRecord(
                patch_version=patch,
                ddragon_version=version,
                champion_id=147,
                champion_key="Seraphine",
                name="Seraphine",
                primary_role="Support",
                roles=["Support", "Mage"],
                partype="Mana",
                portrait_url=f"https://ddragon.leagueoflegends.com/cdn/{version}/img/champion/Seraphine.png",
                info_attack=0,
                info_defense=0,
                info_magic=0,
                info_difficulty=0,
            )
        ),
        asdict(
            ChampionMetadataRecord(
                patch_version=patch,
                ddragon_version=version,
                champion_id=902,
                champion_key="Milio",
                name="Milio",
                primary_role="Support",
                roles=["Support", "Mage"],
                partype="Mana",
                portrait_url=f"https://ddragon.leagueoflegends.com/cdn/{version}/img/champion/Milio.png",
                info_attack=1,
                info_defense=4,
                info_magic=8,
                info_difficulty=5,
            )
        ),
    ]


@pytest.mark.spark
def test_champion_patch_dim_joins_modifiers_applies_defaults_and_merges(
    spark, tmp_path: Path
) -> None:
    dd_14_23 = tmp_path / "champions_14.23.1.jsonl"
    dd_14_23.write_text(
        "\n".join(json.dumps(r) for r in _sample_records("14.23", "14.23.1")) + "\n",
        encoding="utf-8",
    )
    dd_14_24 = tmp_path / "champions_14.24.1.jsonl"
    dd_14_24.write_text(
        "\n".join(json.dumps(r) for r in _sample_records("14.24", "14.24.1")) + "\n",
        encoding="utf-8",
    )

    modifiers_csv = (
        Path(__file__).resolve().parents[1] / "data" / "reference" / "aram_balance_modifiers.csv"
    )
    delta_root = tmp_path / "silver_delta"

    # Run patch 14.23, then incrementally MERGE patch 14.24
    run_champion_dim_main(
        [
            "--ddragon-path",
            str(dd_14_23),
            "--modifiers-csv",
            str(modifiers_csv),
            "--output-root",
            str(delta_root),
        ]
    )
    run_champion_dim_main(
        [
            "--ddragon-path",
            str(dd_14_24),
            "--modifiers-csv",
            str(modifiers_csv),
            "--output-root",
            str(delta_root),
        ]
    )

    dim_df = spark.read.format("delta").load(str(delta_root / "silver_champion_patch_dim"))
    rows = {(r["patch_version"], r["champion_id"]): r for r in dim_df.collect()}
    assert len(rows) == 4

    # Seraphine has curated ARAM nerfs on 14.23
    sera = rows[("14.23", 147)]
    assert sera["aram_dmg_dealt_mod"] == pytest.approx(0.85)
    assert sera["aram_dmg_taken_mod"] == pytest.approx(1.20)
    assert sera["aram_ability_haste"] == pytest.approx(-20.0)

    # Milio is not in the curated CSV -> receives neutral 1.0 / 0.0 defaults (no NULLs)
    milio = rows[("14.23", 902)]
    assert milio["aram_dmg_dealt_mod"] == pytest.approx(1.0)
    assert milio["aram_dmg_taken_mod"] == pytest.approx(1.0)
    assert milio["aram_ability_haste"] == pytest.approx(0.0)
    assert milio["aram_healing_mod"] == pytest.approx(1.0)
