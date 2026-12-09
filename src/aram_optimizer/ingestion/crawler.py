"""Multi-region rate-limited Riot match-v5 ARAM (Queue 450) BFS crawler (DESIGN §2)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from aram_optimizer.ingestion.rate_limit import DualWindowRateLimiter
from aram_optimizer.ingestion.state import CrawlerStateStore
from aram_optimizer.quality.contracts import ARAM_QUEUE_ID, extract_patch_version


class RiotAuthError(RuntimeError):
    """Raised when Riot rejects the API key (HTTP 401/403)."""


@dataclass
class CrawlRegionResult:
    """Summary of one regional crawl run."""

    routing: str
    matches_fetched: int = 0
    puuids_expanded: int = 0
    batch_files_written: list[Path] = field(default_factory=list)
    sample_map_inspection: dict[str, Any] | None = None


def inspect_map_variant_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract map-identifying fields from a live match-v5 payload (DESIGN §6.1 / §13 #1)."""
    info = payload.get("info") or {}
    extra_map_keys = {
        k: v
        for k, v in info.items()
        if any(token in k.lower() for token in ("map", "mutator", "skin", "bloom")) and k != "mapId"
    }
    return {
        "matchId": (payload.get("metadata") or {}).get("matchId"),
        "queueId": info.get("queueId"),
        "mapId": info.get("mapId"),
        "gameMode": info.get("gameMode"),
        "gameType": info.get("gameType"),
        "patch_version": extract_patch_version(info.get("gameVersion")),
        "extra_map_or_mutator_fields": extra_map_keys,
    }


class RiotAramCrawler:
    """Polite, checkpointed BFS crawler for Standard ARAM (Queue 450) across Riot regions."""

    def __init__(
        self,
        *,
        api_key: str,
        state: CrawlerStateStore,
        output_dir: Path,
        client: httpx.Client | None = None,
        rate_limiters: dict[str, DualWindowRateLimiter] | None = None,
        max_matches_per_puuid: int = 20,
        ids_per_puuid: int = 100,
        batch_flush_size: int = 250,
        max_retries_429: int = 4,
    ) -> None:
        if not api_key or api_key == "RGAPI-replace-me":
            raise ValueError("A valid Riot API key is required for crawling")
        self.api_key = api_key
        self.state = state
        self.output_dir = output_dir
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=20.0)
        self._limiters = dict(rate_limiters or {})
        self.max_matches_per_puuid = max_matches_per_puuid
        self.ids_per_puuid = min(100, max(1, ids_per_puuid))
        self.batch_flush_size = max(1, batch_flush_size)
        self.max_retries_429 = max(1, max_retries_429)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> RiotAramCrawler:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _limiter_for(self, routing: str) -> DualWindowRateLimiter:
        if routing not in self._limiters:
            self._limiters[routing] = DualWindowRateLimiter()
        return self._limiters[routing]

    def _request_json(self, routing: str, url: str) -> Any | None:
        limiter = self._limiter_for(routing)
        headers = {"X-Riot-Token": self.api_key}

        for attempt in range(self.max_retries_429 + 1):
            limiter.acquire()
            resp = self._client.get(url, headers=headers)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 404:
                return None
            if resp.status_code in (401, 403):
                raise RiotAuthError(
                    f"Riot API rejected key with HTTP {resp.status_code} on {url}. "
                    "If using a 24h Development key, regenerate it in the Riot Developer Portal."
                )
            if resp.status_code == 429 and attempt < self.max_retries_429:
                retry_after = float(resp.headers.get("Retry-After", 2 ** (attempt + 1)))
                limiter.penalize(retry_after)
                continue
            resp.raise_for_status()

        return None

    def resolve_puuid_by_riot_id(self, routing: str, game_name: str, tag_line: str) -> str:
        """Resolve a Riot ID (``GameName#TAG``) to its PUUID via ``account-v1``."""
        from urllib.parse import quote

        url = (
            f"https://{routing}.api.riotgames.com/riot/account/v1/accounts/"
            f"by-riot-id/{quote(game_name, safe='')}/{quote(tag_line, safe='')}"
        )
        data = self._request_json(routing, url)
        if not isinstance(data, dict) or not data.get("puuid"):
            raise ValueError(f"Could not resolve Riot ID {game_name}#{tag_line} on {routing}")
        return str(data["puuid"])

    def fetch_aram_match_ids(self, routing: str, puuid: str) -> list[str]:
        """Fetch recent Queue 450 (ARAM) match IDs for a PUUID."""
        url = (
            f"https://{routing}.api.riotgames.com/lol/match/v5/matches/"
            f"by-puuid/{puuid}/ids?queue={ARAM_QUEUE_ID}&count={self.ids_per_puuid}"
        )
        data = self._request_json(routing, url)
        if not isinstance(data, list):
            return []
        return [str(mid) for mid in data]

    def fetch_match_payload(self, routing: str, match_id: str) -> dict[str, Any] | None:
        """Fetch a single match-v5 payload and attach Bronze audit fields."""
        url = f"https://{routing}.api.riotgames.com/lol/match/v5/matches/{match_id}"
        payload = self._request_json(routing, url)
        if not isinstance(payload, dict):
            return None
        info = payload.get("info") or {}
        payload["_region"] = str(info.get("platformId") or match_id.split("_")[0])
        payload["_routing"] = routing
        payload["_ingested_at"] = datetime.now(UTC).isoformat()
        return payload

    def _flush_batch(
        self, routing: str, buffer: list[dict[str, Any]], batch_idx: int
    ) -> Path | None:
        if not buffer:
            return None
        region_dir = self.output_dir / routing
        region_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        out_path = region_dir / f"aram_{routing}_{stamp}_{batch_idx:04d}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for record in buffer:
                fh.write(json.dumps(record) + "\n")
        buffer.clear()
        return out_path

    def crawl_region(self, routing: str, *, max_new_matches: int) -> CrawlRegionResult:
        """Crawl up to ``max_new_matches`` unseen ARAM matches for one routing region."""
        result = CrawlRegionResult(routing=routing)
        buffer: list[dict[str, Any]] = []
        batch_idx = 0

        while result.matches_fetched < max_new_matches:
            next_item = self.state.pop_next_puuid(
                routing, max_matches_per_puuid=self.max_matches_per_puuid
            )
            if next_item is None:
                break

            puuid, depth = next_item
            match_ids = self.fetch_aram_match_ids(routing, puuid)
            unseen = self.state.filter_unseen_matches(match_ids)

            fetched_for_puuid = 0
            for match_id in unseen:
                if result.matches_fetched >= max_new_matches:
                    break
                if fetched_for_puuid >= self.max_matches_per_puuid:
                    break

                payload = self.fetch_match_payload(routing, match_id)
                if payload is None:
                    continue

                if result.sample_map_inspection is None:
                    result.sample_map_inspection = inspect_map_variant_fields(payload)

                info = payload.get("info") or {}
                participants = info.get("participants") or []
                participant_puuids = [
                    str(p["puuid"]) for p in participants if isinstance(p, dict) and p.get("puuid")
                ]

                self.state.record_match(
                    match_id=match_id,
                    routing=routing,
                    region=str(payload["_region"]),
                    patch_version=extract_patch_version(info.get("gameVersion")),
                    participant_puuids=participant_puuids,
                    discovered_depth=depth + 1,
                    max_matches_per_puuid=self.max_matches_per_puuid,
                    fetched_at=str(payload["_ingested_at"]),
                )
                buffer.append(payload)
                result.matches_fetched += 1
                fetched_for_puuid += 1

                if len(buffer) >= self.batch_flush_size:
                    flushed = self._flush_batch(routing, buffer, batch_idx)
                    if flushed is not None:
                        result.batch_files_written.append(flushed)
                        batch_idx += 1

            self.state.mark_puuid_expanded(routing, puuid, newly_collected=fetched_for_puuid)
            result.puuids_expanded += 1

        flushed = self._flush_batch(routing, buffer, batch_idx)
        if flushed is not None:
            result.batch_files_written.append(flushed)

        return result

    def crawl_regions(
        self,
        routings: Sequence[str],
        *,
        max_new_matches_per_region: int,
        parallel: bool = True,
    ) -> dict[str, CrawlRegionResult]:
        """Crawl multiple routing regions concurrently using independent per-region rate limiters."""
        unique_routings = list(dict.fromkeys(routings))
        if not parallel or len(unique_routings) <= 1:
            return {
                r: self.crawl_region(r, max_new_matches=max_new_matches_per_region)
                for r in unique_routings
            }

        with ThreadPoolExecutor(max_workers=len(unique_routings)) as pool:
            futures = {
                r: pool.submit(self.crawl_region, r, max_new_matches=max_new_matches_per_region)
                for r in unique_routings
            }
            return {r: fut.result() for r, fut in futures.items()}
