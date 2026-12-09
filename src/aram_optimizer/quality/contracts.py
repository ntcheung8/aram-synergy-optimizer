"""Shared Silver-layer data contracts and quarantine reason codes (DESIGN-v2 §6.1)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

ARAM_QUEUE_ID = 450
TEAM_BLUE_ID = 100
TEAM_RED_ID = 200
EXPECTED_TEAM_SIZE = 5
EXPECTED_PARTICIPANTS = 10
EXPECTED_PAIRS_PER_TEAM = 10


class QuarantineReason(StrEnum):
    """Deterministic Silver-layer quarantine reason codes for invalid ARAM matches."""

    WRONG_QUEUE = "WRONG_QUEUE"
    REMAKE = "REMAKE"
    SHORT_GAME = "SHORT_GAME"
    BAD_PARTICIPANT_COUNT = "BAD_PARTICIPANT_COUNT"
    NULL_CHAMPION = "NULL_CHAMPION"
    BAD_TEAM_SIZE = "BAD_TEAM_SIZE"
    DUPLICATE_CHAMPION = "DUPLICATE_CHAMPION"
    CROSS_TEAM_DUPLICATE = "CROSS_TEAM_DUPLICATE"
    BAD_OUTCOME = "BAD_OUTCOME"


def extract_patch_version(game_version: str | None) -> str:
    """Extract major.minor patch string (e.g., '14.23.635.1234' -> '14.23')."""
    if not game_version:
        return "unknown"
    parts = game_version.strip().split(".")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return f"{parts[0]}.{parts[1]}"
    return "unknown"


def classify_match_quarantine_reason(
    payload: dict[str, Any],
    *,
    min_duration_sec: int = 300,
) -> QuarantineReason | None:
    """Reference pure-Python implementation of the §6.1 whole-match quarantine rules.

    Precedence matches the PySpark Silver pipeline exactly so unit tests can
    verify parity between Python fixtures and Spark DataFrame transformations.
    """
    info = payload.get("info") or {}

    # 1. Queue guard: Standard ARAM (Queue 450) only
    if info.get("queueId") != ARAM_QUEUE_ID:
        return QuarantineReason.WRONG_QUEUE

    participants = info.get("participants")
    if not isinstance(participants, list):
        return QuarantineReason.BAD_PARTICIPANT_COUNT

    # 2. Remake detection
    end_result = str(info.get("endOfGameResult") or "")
    is_remake = end_result == "Abort_Early" or any(
        bool(p.get("gameEndedInEarlySurrender")) for p in participants if isinstance(p, dict)
    )
    if is_remake:
        return QuarantineReason.REMAKE

    # 3. Short game detection
    duration = info.get("gameDuration")
    if duration is None or duration < min_duration_sec:
        return QuarantineReason.SHORT_GAME

    # 4. Exact 10 participants
    if len(participants) != EXPECTED_PARTICIPANTS:
        return QuarantineReason.BAD_PARTICIPANT_COUNT

    # 5. Non-null champion IDs
    if any(not isinstance(p, dict) or p.get("championId") is None for p in participants):
        return QuarantineReason.NULL_CHAMPION

    # 6. Exact 5 Blue (100) and 5 Red (200) participants
    blue_participants = [p for p in participants if p.get("teamId") == TEAM_BLUE_ID]
    red_participants = [p for p in participants if p.get("teamId") == TEAM_RED_ID]
    if len(blue_participants) != EXPECTED_TEAM_SIZE or len(red_participants) != EXPECTED_TEAM_SIZE:
        return QuarantineReason.BAD_TEAM_SIZE

    blue_champs = [p["championId"] for p in blue_participants]
    red_champs = [p["championId"] for p in red_participants]

    # 7. 5 distinct champions within each team
    blue_set = set(blue_champs)
    red_set = set(red_champs)
    if len(blue_set) != EXPECTED_TEAM_SIZE or len(red_set) != EXPECTED_TEAM_SIZE:
        return QuarantineReason.DUPLICATE_CHAMPION

    # 8. Disjoint champion pools across Blue and Red (no mirrors in ARAM)
    if blue_set & red_set:
        return QuarantineReason.CROSS_TEAM_DUPLICATE

    # 9. Outcome integrity: exactly one team of 5 won and the other team of 5 lost
    blue_wins = sum(1 for p in blue_participants if p.get("win") is True)
    red_wins = sum(1 for p in red_participants if p.get("win") is True)
    valid_outcome = (blue_wins == EXPECTED_TEAM_SIZE and red_wins == 0) or (
        blue_wins == 0 and red_wins == EXPECTED_TEAM_SIZE
    )
    if not valid_outcome:
        return QuarantineReason.BAD_OUTCOME

    return None
