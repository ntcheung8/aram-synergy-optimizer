"""Unit tests for typed configuration and API request schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.main import DraftRecommendRequest
from aram_optimizer.config import AppSettings


@pytest.mark.unit
def test_default_settings_are_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ARAM_ENV", raising=False)
    monkeypatch.delenv("ARAM_ROUTING_REGIONS", raising=False)

    settings = AppSettings(_env_file=None)
    assert settings.env == "local"
    assert settings.min_game_duration_sec == 300
    assert settings.routing_regions == ("americas", "europe", "asia")


@pytest.mark.unit
def test_routing_regions_accepts_csv_and_normalizes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARAM_ROUTING_REGIONS", " Americas , EUROPE ")

    settings = AppSettings(_env_file=None)
    assert settings.routing_regions == ("americas", "europe")


@pytest.mark.unit
def test_routing_regions_rejects_unknown_region() -> None:
    with pytest.raises(ValidationError, match="Invalid Riot routing regions"):
        AppSettings(_env_file=None, routing_regions=("americas", "mars"))


@pytest.mark.unit
def test_draft_recommend_request_enforces_team_and_bench_bounds() -> None:
    req = DraftRecommendRequest(
        user_champion_id=32,
        teammate_champion_ids=[21, 61, 63, 117],
        eligible_bench_champion_ids=[54, 222],
    )
    assert req.mode == "solo_swap"
    assert req.side == "unknown"

    with pytest.raises(ValidationError):
        DraftRecommendRequest(
            user_champion_id=32,
            teammate_champion_ids=[21, 61],  # Must be 4 teammates
        )
