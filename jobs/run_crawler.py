"""CLI entry point for the multi-region rate-limited ARAM match-v5 BFS crawler."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from aram_optimizer.config import get_settings
from aram_optimizer.ingestion.crawler import RiotAramCrawler
from aram_optimizer.ingestion.state import CrawlerStateStore


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crawl Standard ARAM (Queue 450) match-v5 data")
    parser.add_argument(
        "--routing",
        action="append",
        dest="routings",
        help="Routing region to crawl (repeatable; defaults to ARAM_ROUTING_REGIONS)",
    )
    parser.add_argument(
        "--seed-puuid",
        action="append",
        default=[],
        help="Seed PUUID in '<routing>:<puuid>' format (repeatable)",
    )
    parser.add_argument(
        "--seed-riot-id",
        action="append",
        default=[],
        help="Seed Riot ID in '<routing>:<GameName>#<TagLine>' format (resolved via account-v1)",
    )
    parser.add_argument(
        "--max-matches-per-region",
        type=int,
        default=100,
        help="Maximum new matches to fetch per routing region in this run",
    )
    parser.add_argument(
        "--max-matches-per-puuid",
        type=int,
        default=20,
        help="Per-PUUID cap to reduce snowball sampling bias (DESIGN §2)",
    )
    parser.add_argument(
        "--state-db",
        type=Path,
        default=Path("data/crawler_state.db"),
        help="SQLite checkpoint database path",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw/aram_matches"),
        help="Output directory for batched raw JSONL match files",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    settings = get_settings()
    api_key = settings.riot_api_key.get_secret_value().strip() if settings.riot_api_key else ""
    routings = args.routings or list(settings.routing_regions)

    with CrawlerStateStore(args.state_db) as state:
        for entry in args.seed_puuid:
            if ":" not in entry:
                raise ValueError(f"Expected '--seed-puuid routing:puuid', got: {entry!r}")
            routing, puuid = entry.split(":", 1)
            state.seed_puuids(routing.strip().lower(), [puuid.strip()])

        with RiotAramCrawler(
            api_key=api_key,
            state=state,
            output_dir=args.output_dir,
            max_matches_per_puuid=args.max_matches_per_puuid,
        ) as crawler:
            for entry in args.seed_riot_id:
                if ":" not in entry or "#" not in entry:
                    raise ValueError(
                        f"Expected '--seed-riot-id routing:GameName#TagLine', got: {entry!r}"
                    )
                routing, riot_id = entry.split(":", 1)
                game_name, tag_line = riot_id.rsplit("#", 1)
                puuid = crawler.resolve_puuid_by_riot_id(
                    routing.strip().lower(), game_name.strip(), tag_line.strip()
                )
                state.seed_puuids(routing.strip().lower(), [puuid])

            results = crawler.crawl_regions(
                routings,
                max_new_matches_per_region=args.max_matches_per_region,
            )

        diagnostics = state.compute_diagnostics()

    report = {
        "regions": {
            routing: {
                "matches_fetched": res.matches_fetched,
                "puuids_expanded": res.puuids_expanded,
                "batch_files": [str(p) for p in res.batch_files_written],
                "sample_map_inspection": res.sample_map_inspection,
            }
            for routing, res in results.items()
        },
        "diagnostics": asdict(diagnostics),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
