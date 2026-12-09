"""Unit tests for the Riot Data Dragon sync client using mocked HTTP transport."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from aram_optimizer.ingestion.ddragon import sync_ddragon_patch

MOCK_CHAMPION_PAYLOAD = {
    "type": "champion",
    "version": "14.23.1",
    "data": {
        "Amumu": {
            "id": "Amumu",
            "key": "32",
            "name": "Amumu",
            "tags": ["Tank", "Support"],
            "partype": "Mana",
            "info": {"attack": 2, "defense": 6, "magic": 8, "difficulty": 3},
            "image": {"full": "Amumu.png"},
        },
        "Seraphine": {
            "id": "Seraphine",
            "key": "147",
            "name": "Seraphine",
            "tags": ["Support", "Mage"],
            "partype": "Mana",
            "info": {"attack": 0, "defense": 0, "magic": 0, "difficulty": 0},
            "image": {"full": "Seraphine.png"},
        },
    },
}


@pytest.mark.unit
def test_sync_ddragon_patch_resolves_latest_version_and_writes_files(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/versions.json":
            return httpx.Response(200, json=["14.23.1", "14.22.1"])
        if request.url.path == "/cdn/14.23.1/data/en_US/champion.json":
            return httpx.Response(200, json=MOCK_CHAMPION_PAYLOAD)
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        raw_path, norm_path, records = sync_ddragon_patch(tmp_path / "ddragon", client=client)

    assert raw_path.exists()
    assert norm_path.exists()
    assert len(records) == 2

    by_id = {r.champion_id: r for r in records}
    assert by_id[32].patch_version == "14.23"
    assert by_id[32].primary_role == "Tank"
    assert by_id[32].portrait_url.endswith("/cdn/14.23.1/img/champion/Amumu.png")

    lines = [json.loads(line) for line in norm_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert {row["champion_id"] for row in lines} == {32, 147}
