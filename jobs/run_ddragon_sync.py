"""CLI entry point to sync Riot Data Dragon per-patch champion metadata."""

from __future__ import annotations

import argparse
from pathlib import Path

from aram_optimizer.ingestion.ddragon import sync_ddragon_patch


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sync Data Dragon champion metadata")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/ddragon"),
        help="Target directory for raw and normalized Data Dragon files",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Optional explicit Data Dragon version (defaults to latest)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    raw_path, norm_path, records = sync_ddragon_patch(
        args.output_dir,
        ddragon_version=args.version,
    )
    print(f"Synced {len(records)} champions -> {norm_path} (raw: {raw_path})")


if __name__ == "__main__":
    main()
