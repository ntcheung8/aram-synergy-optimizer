"""§7.2 End-to-end FastAPI latency load test (Solo-Swap & 3,003-candidate Full-Swap)."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.main import create_app
from aram_optimizer.ml.recommender import DraftRecommender


@dataclass(frozen=True)
class LatencySummary:
    mode: str
    requests: int
    candidates_per_request: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    meets_50ms_p99: bool


def run_inprocess_load_test(
    recommender: DraftRecommender,
    *,
    num_requests: int = 50,
    seed: int = 42,
) -> list[LatencySummary]:
    """Measure end-to-end FastAPI request latency (validation + NumPy scoring + serialization)."""
    app = create_app(recommender=recommender)
    client = TestClient(app)
    rng = np.random.default_rng(seed)
    champ_ids = list(recommender.champion_ids)
    if len(champ_ids) < 15:
        raise ValueError("Need at least 15 champions in artifact to benchmark 3,003-comp lobbies")

    summaries: list[LatencySummary] = []
    for mode in ("solo_swap", "full_swap"):
        latencies_ms: list[float] = []
        last_candidates = 0
        for _ in range(num_requests):
            draw = [int(c) for c in rng.choice(champ_ids, size=15, replace=False)]
            payload = {
                "user_champion_id": draw[0],
                "teammate_champion_ids": draw[1:5],
                "eligible_bench_champion_ids": draw[5:15],
                "mode": mode,
                "side": "blue",
                "top_k": 5,
            }
            t0 = time.perf_counter()
            resp = client.post("/v1/recommend", json=payload)
            t1 = time.perf_counter()
            if resp.status_code != 200:
                raise RuntimeError(f"Load test request failed: {resp.status_code} {resp.text}")
            last_candidates = int(resp.json()["candidates_evaluated"])
            latencies_ms.append((t1 - t0) * 1000.0)

        arr = np.asarray(latencies_ms, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        p99 = float(np.percentile(arr, 99))
        summaries.append(
            LatencySummary(
                mode=mode,
                requests=num_requests,
                candidates_per_request=last_candidates,
                p50_ms=round(p50, 2),
                p95_ms=round(p95, 2),
                p99_ms=round(p99, 2),
                meets_50ms_p99=p99 < 50.0,
            )
        )
    return summaries


def format_latency_markdown(summaries: list[LatencySummary]) -> str:
    lines = [
        "| Mode | Requests | Candidates / Req | p50 (ms) | p95 (ms) | p99 (ms) | < 50 ms SLA |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for s in summaries:
        status = "PASS" if s.meets_50ms_p99 else "FAIL"
        lines.append(
            f"| `{s.mode}` | {s.requests} | {s.candidates_per_request:,} | "
            f"{s.p50_ms:.2f} | {s.p95_ms:.2f} | {s.p99_ms:.2f} | {status} |"
        )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run §7.2 FastAPI recommender latency load test")
    parser.add_argument(
        "--artifact-path",
        type=Path,
        default=Path("data/artifacts/model_artifact.json"),
        help="Path to exported model_artifact.json",
    )
    parser.add_argument("--requests", type=int, default=50)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    recommender = DraftRecommender.from_artifact_file(args.artifact_path)
    summaries = run_inprocess_load_test(recommender, num_requests=args.requests)
    print(format_latency_markdown(summaries))


if __name__ == "__main__":
    main()
