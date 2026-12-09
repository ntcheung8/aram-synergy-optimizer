"""Riot Data Dragon client for per-patch champion metadata and portrait URLs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from aram_optimizer.quality.contracts import extract_patch_version

DDRAGON_BASE_URL = "https://ddragon.leagueoflegends.com"


@dataclass(frozen=True)
class ChampionMetadataRecord:
    """Normalized per-patch champion record extracted from Data Dragon."""

    patch_version: str
    ddragon_version: str
    champion_id: int
    champion_key: str
    name: str
    primary_role: str
    roles: list[str]
    partype: str
    portrait_url: str
    info_attack: int
    info_defense: int
    info_magic: int
    info_difficulty: int


def fetch_latest_ddragon_version(client: httpx.Client) -> str:
    """Fetch the newest Data Dragon version string (e.g. '14.23.1')."""
    resp = client.get(f"{DDRAGON_BASE_URL}/api/versions.json", timeout=15.0)
    resp.raise_for_status()
    versions = resp.json()
    if not isinstance(versions, list) or not versions:
        raise ValueError("Data Dragon versions.json returned an empty or invalid payload")
    return str(versions[0])


def fetch_raw_ddragon_champions(
    client: httpx.Client,
    *,
    ddragon_version: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Fetch raw ``champion.json`` from Data Dragon for the requested (or latest) version."""
    version = ddragon_version or fetch_latest_ddragon_version(client)
    url = f"{DDRAGON_BASE_URL}/cdn/{version}/data/en_US/champion.json"
    resp = client.get(url, timeout=30.0)
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
        raise ValueError(f"Unexpected Data Dragon champion.json format for version {version}")
    return version, payload


def parse_ddragon_champions(
    raw_payload: dict[str, Any],
    *,
    ddragon_version: str | None = None,
) -> list[ChampionMetadataRecord]:
    """Parse raw Data Dragon ``champion.json`` into normalized ``ChampionMetadataRecord`` rows."""
    version = ddragon_version or str(raw_payload.get("version") or "unknown")
    patch = extract_patch_version(version)
    data = raw_payload.get("data") or {}

    records: list[ChampionMetadataRecord] = []
    for champ_key, champ in sorted(data.items()):
        tags = [str(t) for t in (champ.get("tags") or [])]
        info = champ.get("info") or {}
        image_full = (champ.get("image") or {}).get("full") or f"{champ_key}.png"
        records.append(
            ChampionMetadataRecord(
                patch_version=patch,
                ddragon_version=version,
                champion_id=int(champ["key"]),
                champion_key=str(champ.get("id") or champ_key),
                name=str(champ.get("name") or champ_key),
                primary_role=tags[0] if tags else "Unknown",
                roles=tags,
                partype=str(champ.get("partype") or ""),
                portrait_url=f"{DDRAGON_BASE_URL}/cdn/{version}/img/champion/{image_full}",
                info_attack=int(info.get("attack", 0)),
                info_defense=int(info.get("defense", 0)),
                info_magic=int(info.get("magic", 0)),
                info_difficulty=int(info.get("difficulty", 0)),
            )
        )
    return records


def sync_ddragon_patch(
    output_dir: Path,
    *,
    ddragon_version: str | None = None,
    client: httpx.Client | None = None,
) -> tuple[Path, Path, list[ChampionMetadataRecord]]:
    """Download raw Data Dragon champion.json and write Bronze raw + normalized JSONL files."""
    owns_client = client is None
    http = client or httpx.Client()
    try:
        version, raw_payload = fetch_raw_ddragon_champions(http, ddragon_version=ddragon_version)
    finally:
        if owns_client:
            http.close()

    records = parse_ddragon_champions(raw_payload, ddragon_version=version)
    patch = extract_patch_version(version)

    patch_dir = output_dir / patch
    patch_dir.mkdir(parents=True, exist_ok=True)

    raw_path = patch_dir / f"champion_{version}.raw.json"
    raw_path.write_text(json.dumps(raw_payload, indent=2), encoding="utf-8")

    normalized_path = patch_dir / f"champions_{version}.jsonl"
    with normalized_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(asdict(rec)) + "\n")

    return raw_path, normalized_path, records
