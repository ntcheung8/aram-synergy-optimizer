"""Unit tests for the dual-window rate limiter and SQLite crawler checkpoint store."""

from __future__ import annotations

from pathlib import Path

import pytest

from aram_optimizer.ingestion.rate_limit import DualWindowRateLimiter
from aram_optimizer.ingestion.state import CrawlerStateStore


@pytest.mark.unit
def test_dual_window_rate_limiter_enforces_short_long_and_retry_after() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    limiter = DualWindowRateLimiter(
        short_limit=2,
        short_window_sec=1.0,
        long_limit=3,
        long_window_sec=10.0,
        clock=fake_clock,
        sleeper=fake_sleep,
    )

    # First two slots immediate
    limiter.acquire()
    limiter.acquire()
    assert sleeps == []

    # Third call hits short window (waits 1.0s)
    limiter.acquire()
    assert sleeps == [1.0]

    # Fourth call hits long window (10.0s after first call at t=0.0 -> wait 9.0s)
    limiter.acquire()
    assert sleeps[-1] == pytest.approx(9.0)

    # 429 penalty enforces Retry-After
    limiter.penalize(5.0)
    limiter.acquire()
    assert sleeps[-1] == pytest.approx(5.0)


@pytest.mark.unit
def test_crawler_state_store_deduplicates_caps_puuids_and_computes_diagnostics(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "crawler_state.db"
    with CrawlerStateStore(db_path) as store:
        assert store.seed_puuids("americas", ["p_seed_1", "p_seed_1"]) == 1
        assert store.pop_next_puuid("americas", max_matches_per_puuid=2) == ("p_seed_1", 0)

        # Match 1 has p_seed_1 + 2 unique players
        store.record_match(
            match_id="NA1_1",
            routing="americas",
            region="NA1",
            patch_version="14.23",
            participant_puuids=["p_seed_1", "p_a", "p_b"],
            discovered_depth=1,
            max_matches_per_puuid=2,
        )
        # Match 2 has completely disjoint players (100% single-appearance match)
        store.record_match(
            match_id="EUW1_1",
            routing="europe",
            region="EUW1",
            patch_version="14.23",
            participant_puuids=["p_c", "p_d"],
            discovered_depth=1,
            max_matches_per_puuid=2,
        )
        # Match 3 reuses p_seed_1 -> hits cap=2
        store.record_match(
            match_id="NA1_2",
            routing="americas",
            region="NA1",
            patch_version="14.23",
            participant_puuids=["p_seed_1", "p_e"],
            discovered_depth=1,
            max_matches_per_puuid=2,
        )

        assert store.filter_unseen_matches(["NA1_1", "NA1_99", "NA1_99", "EUW1_1"]) == ["NA1_99"]
        # p_seed_1 reached cap=2, so next popped PUUID in americas must be depth-1 p_a
        assert store.pop_next_puuid("americas", max_matches_per_puuid=2) == ("p_a", 1)

        diag = store.compute_diagnostics()
        assert diag.total_matches == 3
        assert diag.matches_by_routing == {"americas": 2, "europe": 1}
        assert diag.matches_by_region == {"EUW1": 1, "NA1": 2}
        assert diag.unique_players == 6
        assert diag.max_matches_per_player == 2
        assert diag.median_matches_per_player == 1.0
        # Only EUW1_1 has all participants appearing once -> 1/3
        assert diag.single_appearance_match_share == pytest.approx(1 / 3)
