"""SQLite checkpoint store for resumable multi-region ARAM match crawling (DESIGN §2)."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class CrawlDiagnostics:
    """Sampling-bias and coverage summary reported after a crawl (DESIGN §2)."""

    total_matches: int
    matches_by_routing: dict[str, int]
    matches_by_region: dict[str, int]
    unique_players: int
    max_matches_per_player: int
    median_matches_per_player: float
    single_appearance_match_share: float


def hash_puuid(puuid: str) -> str:
    """Return a hex SHA-256 hash matching Spark's ``F.sha2(puuid, 256)``."""
    return hashlib.sha256(puuid.encode("utf-8")).hexdigest()


class CrawlerStateStore:
    """Crash-safe SQLite checkpoint store for seen matches, BFS queue, and per-PUUID caps."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS seen_matches (
                    match_id TEXT PRIMARY KEY,
                    routing TEXT NOT NULL,
                    region TEXT NOT NULL,
                    patch_version TEXT NOT NULL,
                    fetched_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS puuid_queue (
                    puuid TEXT NOT NULL,
                    routing TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    matches_collected INTEGER NOT NULL DEFAULT 0,
                    depth INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (puuid, routing)
                );

                CREATE INDEX IF NOT EXISTS idx_puuid_queue_pop
                    ON puuid_queue (routing, status, depth, matches_collected);

                CREATE TABLE IF NOT EXISTS match_players (
                    match_id TEXT NOT NULL,
                    puuid_hash TEXT NOT NULL,
                    routing TEXT NOT NULL,
                    PRIMARY KEY (match_id, puuid_hash)
                );

                CREATE INDEX IF NOT EXISTS idx_match_players_puuid
                    ON match_players (puuid_hash);
                """
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> CrawlerStateStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def seed_puuids(self, routing: str, puuids: list[str], *, depth: int = 0) -> int:
        """Insert seed PUUIDs into the BFS queue for ``routing`` (ignores duplicates)."""
        rows = [(p.strip(), routing, "pending", 0, depth) for p in puuids if p.strip()]
        if not rows:
            return 0
        with self._lock, self._conn:
            cur = self._conn.executemany(
                """
                INSERT OR IGNORE INTO puuid_queue (puuid, routing, status, matches_collected, depth)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )
            return cur.rowcount

    def pop_next_puuid(self, routing: str, *, max_matches_per_puuid: int) -> tuple[str, int] | None:
        """Return the next eligible ``(puuid, depth)`` under the per-PUUID cap, or ``None``."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT puuid, depth
                FROM puuid_queue
                WHERE routing = ?
                  AND status = 'pending'
                  AND matches_collected < ?
                ORDER BY depth ASC, matches_collected ASC, puuid ASC
                LIMIT 1
                """,
                (routing, max_matches_per_puuid),
            ).fetchone()
        if row is None:
            return None
        return str(row["puuid"]), int(row["depth"])

    def mark_puuid_expanded(self, routing: str, puuid: str, *, newly_collected: int = 0) -> None:
        """Mark a PUUID as expanded and increment its collected-match counter."""
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE puuid_queue
                SET status = 'expanded',
                    matches_collected = matches_collected + ?
                WHERE routing = ? AND puuid = ?
                """,
                (newly_collected, routing, puuid),
            )

    def filter_unseen_matches(self, match_ids: list[str]) -> list[str]:
        """Return only match IDs not yet recorded in ``seen_matches`` (preserving order)."""
        unique_ordered = list(dict.fromkeys(m for m in match_ids if m))
        if not unique_ordered:
            return []

        placeholders = ",".join("?" for _ in unique_ordered)
        with self._lock:
            existing = {
                row["match_id"]
                for row in self._conn.execute(
                    f"SELECT match_id FROM seen_matches WHERE match_id IN ({placeholders})",
                    unique_ordered,
                ).fetchall()
            }
        return [m for m in unique_ordered if m not in existing]

    def record_match(
        self,
        *,
        match_id: str,
        routing: str,
        region: str,
        patch_version: str,
        participant_puuids: list[str],
        discovered_depth: int,
        max_matches_per_puuid: int,
        fetched_at: str | None = None,
    ) -> None:
        """Atomically record a fetched match, its hashed participants, and new BFS frontier PUUIDs."""
        ts = fetched_at or datetime.now(UTC).isoformat()
        clean_puuids = [p for p in participant_puuids if p]
        player_rows = [(match_id, hash_puuid(p), routing) for p in clean_puuids]
        frontier_rows = [(p, routing, "pending", 0, discovered_depth) for p in clean_puuids]

        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO seen_matches (match_id, routing, region, patch_version, fetched_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (match_id, routing, region, patch_version, ts),
            )
            if player_rows:
                self._conn.executemany(
                    """
                    INSERT OR IGNORE INTO match_players (match_id, puuid_hash, routing)
                    VALUES (?, ?, ?)
                    """,
                    player_rows,
                )
            if frontier_rows:
                self._conn.executemany(
                    """
                    INSERT OR IGNORE INTO puuid_queue (puuid, routing, status, matches_collected, depth)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    frontier_rows,
                )
                # Increment match appearance count for participants already in queue
                self._conn.executemany(
                    """
                    UPDATE puuid_queue
                    SET matches_collected = matches_collected + 1,
                        status = CASE
                            WHEN matches_collected + 1 >= ? THEN 'capped'
                            ELSE status
                        END
                    WHERE routing = ? AND puuid = ?
                    """,
                    [(max_matches_per_puuid, routing, p) for p in clean_puuids],
                )

    def total_seen_matches(self, routing: str | None = None) -> int:
        if routing is None:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM seen_matches").fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM seen_matches WHERE routing = ?", (routing,)
            ).fetchone()
        return int(row["n"]) if row is not None else 0

    def compute_diagnostics(self) -> CrawlDiagnostics:
        """Compute §2 crawl diagnostics (region mix, matches/player, single-appearance share)."""
        total = self.total_seen_matches()
        by_routing = {
            str(r["routing"]): int(r["n"])
            for r in self._conn.execute(
                "SELECT routing, COUNT(*) AS n FROM seen_matches GROUP BY routing ORDER BY routing"
            ).fetchall()
        }
        by_region = {
            str(r["region"]): int(r["n"])
            for r in self._conn.execute(
                "SELECT region, COUNT(*) AS n FROM seen_matches GROUP BY region ORDER BY region"
            ).fetchall()
        }

        player_counts = [
            int(r["n"])
            for r in self._conn.execute(
                "SELECT COUNT(*) AS n FROM match_players GROUP BY puuid_hash ORDER BY n ASC"
            ).fetchall()
        ]
        unique_players = len(player_counts)
        if unique_players == 0:
            return CrawlDiagnostics(
                total_matches=total,
                matches_by_routing=by_routing,
                matches_by_region=by_region,
                unique_players=0,
                max_matches_per_player=0,
                median_matches_per_player=0.0,
                single_appearance_match_share=0.0,
            )

        mid = unique_players // 2
        if unique_players % 2 == 1:
            median = float(player_counts[mid])
        else:
            median = (player_counts[mid - 1] + player_counts[mid]) / 2.0

        # Share of matches where every recorded participant appeared in only 1 crawled match
        single_row = self._conn.execute(
            """
            WITH player_freq AS (
                SELECT puuid_hash, COUNT(*) AS freq
                FROM match_players
                GROUP BY puuid_hash
            ),
            match_max_freq AS (
                SELECT mp.match_id, MAX(pf.freq) AS max_freq
                FROM match_players mp
                JOIN player_freq pf ON mp.puuid_hash = pf.puuid_hash
                GROUP BY mp.match_id
            )
            SELECT COUNT(*) AS single_only FROM match_max_freq WHERE max_freq = 1
            """
        ).fetchone()
        single_only = int(single_row["single_only"]) if single_row is not None else 0
        single_share = (single_only / total) if total > 0 else 0.0

        return CrawlDiagnostics(
            total_matches=total,
            matches_by_routing=by_routing,
            matches_by_region=by_region,
            unique_players=unique_players,
            max_matches_per_player=player_counts[-1],
            median_matches_per_player=median,
            single_appearance_match_share=single_share,
        )
