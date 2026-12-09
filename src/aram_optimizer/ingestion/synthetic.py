"""Deterministic synthetic Riot match-v5 ARAM fixtures for offline development and CI.

Generates valid Standard ARAM (Queue 450) match payloads plus explicit malformed
matches covering every §6.1 QuarantineReason code so tests never depend on live
Riot API calls or credentials.
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any

from aram_optimizer.quality.contracts import (
    ARAM_QUEUE_ID,
    TEAM_BLUE_ID,
    TEAM_RED_ID,
    QuarantineReason,
)

SAMPLE_CHAMPION_POOL: tuple[tuple[int, str], ...] = (
    (32, "Amumu"),
    (21, "MissFortune"),
    (61, "Orianna"),
    (63, "Brand"),
    (54, "Malphite"),
    (117, "Lulu"),
    (222, "Jinx"),
    (96, "KogMaw"),
    (902, "Milio"),
    (147, "Seraphine"),
    (57, "Maokai"),
    (99, "Lux"),
    (101, "Xerath"),
    (51, "Caitlyn"),
    (157, "Yasuo"),
    (131, "Diana"),
    (526, "Rell"),
    (111, "Nautilus"),
    (201, "Braum"),
    (360, "Samira"),
)


def _make_participant(
    rng: random.Random,
    *,
    idx: int,
    match_id: str,
    team_id: int,
    champion_id: int | None,
    champion_name: str,
    win: bool,
    early_surrender: bool = False,
) -> dict[str, Any]:
    return {
        "puuid": f"puuid-{match_id}-{idx}",
        "teamId": team_id,
        "championId": champion_id,
        "championName": champion_name,
        "win": win,
        "gameEndedInEarlySurrender": early_surrender,
        "physicalDamageDealtToChampions": rng.randint(4_000, 32_000),
        "magicDamageDealtToChampions": rng.randint(4_000, 32_000),
        "trueDamageDealtToChampions": rng.randint(200, 4_000),
        "totalDamageTaken": rng.randint(12_000, 45_000),
        "timeCCingOthers": rng.randint(5, 65),
        "goldEarned": rng.randint(9_000, 19_000),
    }


def build_synthetic_match(
    match_id: str,
    *,
    seed: int = 42,
    game_version: str = "14.23.635.1234",
    game_duration: int = 1_140,
    map_id: int = 12,
    blue_wins: bool = True,
    region: str = "NA1",
    routing: str = "americas",
    ingested_at: str = "2026-12-08T12:00:00Z",
) -> dict[str, Any]:
    """Build one valid synthetic Standard ARAM (Queue 450) match-v5 payload."""
    rng = random.Random(seed)
    chosen = rng.sample(SAMPLE_CHAMPION_POOL, 10)
    participants: list[dict[str, Any]] = []

    for idx, (champ_id, champ_name) in enumerate(chosen):
        is_blue = idx < 5
        participants.append(
            _make_participant(
                rng,
                idx=idx,
                match_id=match_id,
                team_id=TEAM_BLUE_ID if is_blue else TEAM_RED_ID,
                champion_id=champ_id,
                champion_name=champ_name,
                win=blue_wins if is_blue else (not blue_wins),
            )
        )

    return {
        "metadata": {
            "matchId": match_id,
            "dataVersion": "2",
        },
        "info": {
            "queueId": ARAM_QUEUE_ID,
            "mapId": map_id,
            "gameVersion": game_version,
            "gameDuration": game_duration,
            "gameCreation": 1_765_200_000_000,
            "endOfGameResult": "GameComplete",
            "platformId": region,
            "participants": participants,
        },
        "_region": region,
        "_routing": routing,
        "_ingested_at": ingested_at,
    }


def build_quarantine_edge_cases() -> dict[QuarantineReason, dict[str, Any]]:
    """Build one explicit malformed payload per §6.1 QuarantineReason code."""
    cases: dict[QuarantineReason, dict[str, Any]] = {}

    # 1. WRONG_QUEUE (e.g., Summoner's Rift Ranked 420 instead of ARAM 450)
    wrong_queue = build_synthetic_match("NA1_CASE_WRONG_QUEUE", seed=100)
    wrong_queue["info"]["queueId"] = 420
    cases[QuarantineReason.WRONG_QUEUE] = wrong_queue

    # 2. REMAKE
    remake = build_synthetic_match("NA1_CASE_REMAKE", seed=101, game_duration=210)
    remake["info"]["participants"][0]["gameEndedInEarlySurrender"] = True
    cases[QuarantineReason.REMAKE] = remake

    # 3. SHORT_GAME
    short_game = build_synthetic_match("NA1_CASE_SHORT", seed=102, game_duration=240)
    cases[QuarantineReason.SHORT_GAME] = short_game

    # 4. BAD_PARTICIPANT_COUNT
    bad_count = build_synthetic_match("NA1_CASE_BAD_COUNT", seed=103)
    bad_count["info"]["participants"] = bad_count["info"]["participants"][:9]
    cases[QuarantineReason.BAD_PARTICIPANT_COUNT] = bad_count

    # 5. NULL_CHAMPION
    null_champ = build_synthetic_match("NA1_CASE_NULL_CHAMP", seed=104)
    null_champ["info"]["participants"][3]["championId"] = None
    cases[QuarantineReason.NULL_CHAMPION] = null_champ

    # 6. BAD_TEAM_SIZE (6 Blue, 4 Red)
    bad_team = build_synthetic_match("NA1_CASE_BAD_TEAM", seed=105)
    bad_team["info"]["participants"][5]["teamId"] = TEAM_BLUE_ID
    cases[QuarantineReason.BAD_TEAM_SIZE] = bad_team

    # 7. DUPLICATE_CHAMPION (same champion twice on Blue)
    dup_champ = build_synthetic_match("NA1_CASE_DUP_CHAMP", seed=106)
    dup_champ["info"]["participants"][1]["championId"] = dup_champ["info"]["participants"][0][
        "championId"
    ]
    cases[QuarantineReason.DUPLICATE_CHAMPION] = dup_champ

    # 8. CROSS_TEAM_DUPLICATE (same champion on both Blue and Red)
    cross_dup = build_synthetic_match("NA1_CASE_CROSS_DUP", seed=107)
    cross_dup["info"]["participants"][5]["championId"] = cross_dup["info"]["participants"][0][
        "championId"
    ]
    cases[QuarantineReason.CROSS_TEAM_DUPLICATE] = cross_dup

    # 9. BAD_OUTCOME (neither team recorded 5 wins)
    bad_outcome = build_synthetic_match("NA1_CASE_BAD_OUTCOME", seed=108)
    for participant in bad_outcome["info"]["participants"]:
        participant["win"] = False
    cases[QuarantineReason.BAD_OUTCOME] = bad_outcome

    return cases


def generate_synthetic_dataset(
    num_valid: int = 5,
    *,
    include_quarantine_cases: bool = True,
    include_duplicate_match_id: bool = True,
) -> list[dict[str, Any]]:
    """Create a complete synthetic Bronze batch with valid, duplicate, and invalid matches."""
    records: list[dict[str, Any]] = [
        build_synthetic_match(
            f"NA1_VALID_{i:04d}",
            seed=1000 + i,
            blue_wins=(i % 2 == 0),
            map_id=12 if i % 3 != 0 else 14,
            game_version="14.23.635.1234" if i % 2 == 0 else "14.24.100.5678",
        )
        for i in range(num_valid)
    ]

    if include_duplicate_match_id and records:
        older_dup = copy.deepcopy(records[0])
        older_dup["_ingested_at"] = "2026-12-08T11:00:00Z"
        records.append(older_dup)

    if include_quarantine_cases:
        records.extend(build_quarantine_edge_cases().values())

    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    """Write match records as newline-delimited JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")
    return path
