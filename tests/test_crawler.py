"""Unit tests for the multi-region Riot match-v5 BFS crawler."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from aram_optimizer.ingestion.crawler import (
    RiotAramCrawler,
    RiotAuthError,
    inspect_map_variant_fields,
)
from aram_optimizer.ingestion.rate_limit import DualWindowRateLimiter
from aram_optimizer.ingestion.state import CrawlerStateStore
from aram_optimizer.ingestion.synthetic import build_synthetic_match


def _fast_limiter() -> DualWindowRateLimiter:
    now = [0.0]

    def clock() -> float:
        return now[0]

    def sleep(s: float) -> None:
        now[0] += s

    return DualWindowRateLimiter(
        short_limit=100,
        short_window_sec=1.0,
        long_limit=1000,
        long_window_sec=120.0,
        clock=clock,
        sleeper=sleep,
    )


@pytest.mark.unit
def test_crawler_fetches_multi_region_handles_429_and_is_resumable(tmp_path: Path) -> None:
    na_match = build_synthetic_match("NA1_5001", seed=11, region="NA1", routing="americas")
    na_match["info"]["mapSkinMutator"] = "mapskin_map12_bloom"
    euw_match = build_synthetic_match("EUW1_6001", seed=12, region="EUW1", routing="europe")

    attempts_429 = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("X-Riot-Token") == "RGAPI-test-valid-key"
        path = request.url.path
        if path.endswith("/by-puuid/seed_na/ids"):
            return httpx.Response(200, json=["NA1_5001"])
        if path.endswith("/by-puuid/seed_euw/ids"):
            return httpx.Response(200, json=["EUW1_6001"])
        if path.endswith("/matches/NA1_5001"):
            if attempts_429[0] == 0:
                attempts_429[0] += 1
                return httpx.Response(429, headers={"Retry-After": "2"})
            return httpx.Response(200, json=na_match)
        if path.endswith("/matches/EUW1_6001"):
            return httpx.Response(200, json=euw_match)
        return httpx.Response(200, json=[])

    db_path = tmp_path / "state.db"
    out_dir = tmp_path / "raw"

    with (
        CrawlerStateStore(db_path) as state,
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
    ):
        state.seed_puuids("americas", ["seed_na"])
        state.seed_puuids("europe", ["seed_euw"])

        crawler = RiotAramCrawler(
            api_key="RGAPI-test-valid-key",
            state=state,
            output_dir=out_dir,
            client=client,
            rate_limiters={"americas": _fast_limiter(), "europe": _fast_limiter()},
            batch_flush_size=10,
        )
        results = crawler.crawl_regions(["americas", "europe"], max_new_matches_per_region=5)

        assert results["americas"].matches_fetched == 1
        assert results["europe"].matches_fetched == 1
        assert attempts_429[0] == 1

        # Verify map_variant inspection captured the mutator field
        inspected = results["americas"].sample_map_inspection
        assert inspected is not None
        assert inspected["mapId"] == 12
        assert inspected["extra_map_or_mutator_fields"]["mapSkinMutator"] == "mapskin_map12_bloom"

        # Verify JSONL batch written with Bronze audit fields
        na_file = results["americas"].batch_files_written[0]
        written = json.loads(na_file.read_text(encoding="utf-8").splitlines()[0])
        assert written["_routing"] == "americas"
        assert written["_region"] == "NA1"
        assert "_ingested_at" in written

        # Second run with the same seen matches fetches 0 duplicates
        state.seed_puuids("americas", ["seed_na"])
        second = crawler.crawl_region("americas", max_new_matches=5)
        assert second.matches_fetched == 0


@pytest.mark.unit
def test_crawler_raises_clear_auth_error_on_403(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403)

    with (
        CrawlerStateStore(tmp_path / "state.db") as state,
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
    ):
        state.seed_puuids("americas", ["seed_na"])
        crawler = RiotAramCrawler(
            api_key="RGAPI-expired",
            state=state,
            output_dir=tmp_path / "raw",
            client=client,
            rate_limiters={"americas": _fast_limiter()},
        )
        with pytest.raises(RiotAuthError, match="HTTP 403"):
            crawler.crawl_region("americas", max_new_matches=1)


@pytest.mark.unit
def test_inspect_map_variant_fields_handles_clean_payload() -> None:
    match = build_synthetic_match("NA1_CLEAN", seed=5, map_id=14)
    summary = inspect_map_variant_fields(match)
    assert summary["mapId"] == 14
    assert summary["patch_version"] == "14.23"
    assert summary["extra_map_or_mutator_fields"] == {}


@pytest.mark.unit
def test_resolve_puuid_by_riot_id(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.raw_path == b"/riot/account/v1/accounts/by-riot-id/My%20Name/NA1":
            return httpx.Response(200, json={"puuid": "resolved-puuid-123"})
        return httpx.Response(404)

    with (
        CrawlerStateStore(tmp_path / "state.db") as state,
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
    ):
        crawler = RiotAramCrawler(
            api_key="RGAPI-test-valid-key",
            state=state,
            output_dir=tmp_path / "raw",
            client=client,
            rate_limiters={"americas": _fast_limiter()},
        )
        assert (
            crawler.resolve_puuid_by_riot_id("americas", "My Name", "NA1") == "resolved-puuid-123"
        )
