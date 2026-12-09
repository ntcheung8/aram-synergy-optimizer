"""Ingestion clients, rate limiting, checkpoint state, and synthetic fixtures."""

from aram_optimizer.ingestion.crawler import (
    CrawlRegionResult,
    RiotAramCrawler,
    RiotAuthError,
    inspect_map_variant_fields,
)
from aram_optimizer.ingestion.ddragon import (
    ChampionMetadataRecord,
    parse_ddragon_champions,
    sync_ddragon_patch,
)
from aram_optimizer.ingestion.rate_limit import DualWindowRateLimiter
from aram_optimizer.ingestion.state import CrawlDiagnostics, CrawlerStateStore, hash_puuid
from aram_optimizer.ingestion.synthetic import (
    build_quarantine_edge_cases,
    build_synthetic_match,
    generate_synthetic_dataset,
    write_jsonl,
)

__all__ = [
    "ChampionMetadataRecord",
    "CrawlDiagnostics",
    "CrawlRegionResult",
    "CrawlerStateStore",
    "DualWindowRateLimiter",
    "RiotAramCrawler",
    "RiotAuthError",
    "build_quarantine_edge_cases",
    "build_synthetic_match",
    "generate_synthetic_dataset",
    "hash_puuid",
    "inspect_map_variant_fields",
    "parse_ddragon_champions",
    "sync_ddragon_patch",
    "write_jsonl",
]
