# ARAM Bench-Draft & Synergy Optimizer

An end-to-end **Data Engineering, Machine Learning, and Interactive Visualization** platform (**Databricks, PySpark, Delta Lake, MLflow, PyTorch, FastAPI, HTML5 Canvas**) that models *League of Legends* Standard ARAM (Queue `450`) champion strength, pairwise synergies, head-to-head counters, and team-composition balance to recommend optimal bench swaps in under 25 ms.

> Full mathematical formulation, statistical power analysis, gauge-fixing proofs, and Architecture Decision Records live in [DESIGN.md](./DESIGN.md).

---

## Interactive UI Showcase

### Radial Chord Constellation & Champion Inspector
![ARAM Champion Synergy Constellation](./docs/images/constellation.png)

### Orbit Focus (1-on-1 Synergy & Counter Sunburst)
![Orbit Focus Sunburst](./docs/images/orbit-focus.png)

### Live 15-Champion Lobby Draft Optimizer (`Solo-Swap` & `3,003-Comp Full-Swap`)
![Lobby Draft Optimizer](./docs/images/lobby-draft.png)

---

## System Architecture

```mermaid
flowchart LR
  subgraph Ingest["Ingestion (Python + SQLite)"]
    A["Riot match-v5 API<br/>(Multi-Region Parallel BFS)"]
    B["Data Dragon CDN<br/>(173 Champions & Portraits)"]
  end

  subgraph Lakehouse["Medallion Lakehouse (PySpark + Delta Lake)"]
    C["Bronze<br/>Raw JSONL Landing"]
    D["Silver<br/>9 Quarantine Contracts<br/>+ Delta MERGE"]
    E["Gold<br/>In-Row Pair Explode (10*N)<br/>+ Empirical Bayes Stats"]
  end

  subgraph ML["Modeling (PyTorch + MLflow)"]
    F["Bradley-Terry FM (M0-M3')<br/>Gauge-Fixed + Procrustes Aligned<br/>+ Warm-Started Bootstraps"]
  end

  subgraph Serving["Online Serving (Zero Spark/PyTorch)"]
    G["FastAPI + Pure NumPy<br/>6.5 ms p99 Solo / 20.1 ms Full"]
    H["60 FPS Canvas UI<br/>Native ES Modules"]
  end

  A --> C --> D --> E --> F --> G --> H
  B --> D
  B --> H
```

---

## Engineering Highlights

* **Medallion Delta Lakehouse (`PySpark` + `Delta Lake` + `databricks.yml`):**
  * **Parallel Multi-Region Crawler:** Thread-safe SQLite checkpointing (`RLock`), token-bucket rate limiting, per-PUUID snowball caps, and live `info.gameModeMutators` map detection (`howling_abyss`, `butchers_bridge`, `koeshins_crossing`).
  * **Data Quality Contracts:** 9 whole-match quarantine codes (`WRONG_QUEUE`, `REMAKE_SHORT`, `DUPLICATE_CHAMP_IN_MATCH`, etc.) and unified idempotent `Delta MERGE` upserts.
  * **Zero-Join Pair Generation:** Generates all $\binom{5}{2} = 10$ unordered teammate pairs in a single in-row Spark `transform`/`explode` pass with a hard `10 * N` row-count guard—eliminating self-join shuffles and hot-key skew.
* **Identifiable Bradley–Terry Factorization Machine (`PyTorch` + `MLflow`):**
  * Models head-to-head match outcomes: $\text{logit } P(A \text{ beats } B) = S(A) - S(B) + \sum_{i \in A, j \in B} C_{ij} + \beta_{\text{side}}$.
  * **Exact Canonical Gauge Fixing:** Double-centers pairwise synergies $\tilde{P}_{ij}$ and folds translation shifts back into solo weights so reported synergies and bootstrap intervals are invariant to embedding translations/rotations (`< 1e-6` prediction invariance verified in unit tests).
  * **Collinearity CI Guard:** Non-linear macro composition features (thresholds, ratios, conjunctions) are automatically regressed on champion one-hots; any feature with $R^2 > 0.95$ fails the build.
  * **Skew-Symmetric Counters:** Learns head-to-head matchup terms $C_{ij} = \langle \mathbf{a}_i, \mathbf{b}_j \rangle - \langle \mathbf{a}_j, \mathbf{b}_i \rangle$ so *Strong Against* and *Weak Against* are strictly anti-symmetric.
* **Sub-25ms Pure-NumPy Recommender & Minimal Editorial UI:**
  * Evaluates Solo-Swap (11 candidates) and Full-Swap ($\binom{15}{5} = 3,003$ candidates) in a single vectorized NumPy pass with exact additive log-odds explanations (`Solo + Synergy + Macro = Total`).
  * Zero-build-step native ES module frontend (`app/static/js/`) with **Constellation**, **Orbit Focus**, **2D Playstyle Map** (PCA embeddings + cluster convex hulls), **Lobby Draft** (click-to-apply swaps + hover clique previews), `Synergies | Counters` toggle, `Shift+Click` team finisher, `/` search, and high-DPI PNG export.

---

## Benchmarks

### Serving Latency (§7.2 In-Process FastAPI Load Test, 50 Requests)

| Mode | Candidates / Request | p50 (ms) | p95 (ms) | p99 (ms) | SLA Target |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `solo_swap` | 11 | 2.18 | 4.85 | **6.53** | < 50 ms |
| `full_swap` | 3,003 | 12.40 | 17.90 | **20.12** | < 50 ms |

### Pair Generation: Spark vs. DuckDB (§5.1 Local Benchmark, 2,000 Matches / 40,000 Pair Observations)

| Strategy | Wall Clock (s) | Unique Pairs | Pair Observations |
| :--- | ---: | ---: | ---: |
| `spark_self_join` | 0.4111 | 190 | 40,000 |
| `spark_in_row_explode` | 0.5086 | 190 | 40,000 |
| `duckdb_single_node` | 0.0916 | 190 | 40,000 |

> *Honest engineering note (ADR-01 / §5.1):* At single-node scale, DuckDB beats local PySpark by ~5x due to JVM/shuffle overhead. Spark + Delta Lake is chosen intentionally for Lakehouse schema enforcement, ACID `MERGE`, Databricks Asset Bundles deployment, and horizontal scaling to multi-million-match crawls.

---

## Repository Structure

```text
aram-project/
├── app/
│   ├── main.py                      # FastAPI serving (/v1/recommend, /v1/synergy-graph, /static)
│   └── static/                      # Minimal editorial UI (zero build step, native ES modules)
│       ├── index.html
│       ├── styles.css
│       └── js/                      # state.js, layouts.js, renderer.js, inspector.js, main.js
├── jobs/                            # Thin CLI / Databricks Asset Bundle entry points
│   ├── run_crawler.py               # Multi-region Riot match-v5 crawler
│   ├── run_ddragon_sync.py          # Live Data Dragon champion & portrait sync
│   ├── run_silver_pipeline.py       # Bronze -> Silver Delta MERGE + quarantine
│   ├── run_gold_pipeline.py         # Silver -> Gold pairs, Empirical Bayes & team features
│   ├── run_pair_benchmark.py        # Spark Self-Join vs. In-Row Explode vs. DuckDB
│   ├── run_train_model.py           # PyTorch BT-FM training, ablation, bootstraps & export
│   └── run_load_test.py             # FastAPI p50/p95/p99 latency benchmark
├── src/aram_optimizer/
│   ├── config.py                    # Typed Pydantic AppSettings
│   ├── spark/                       # Databricks-safe SparkSession & unified Delta MERGE helper
│   ├── ingestion/                   # Rate limiter, SQLite state, parallel crawler, Data Dragon
│   ├── transformations/             # Silver, zero-join pairs, Gold, champion_dim
│   ├── quality/                     # Quarantine contracts & §3 statistical power check
│   ├── features/                    # Non-linear macro features + R² > 0.95 CI guard
│   └── ml/                          # BT-FM model, datasets, training/ablation, export, recommender
├── tests/                           # 35 tests (26 unit + 9 local PySpark/Delta/DuckDB)
├── data/reference/                  # Curated ARAM balance modifier table
├── databricks.yml                   # Databricks Asset Bundle workflow definitions
└── DESIGN.md                        # Full technical design document & ADRs
```

---

## Quick Start (Local Development)

### Prerequisites
* **Python 3.12** + **[`uv`](https://docs.astral.sh/uv/)**
* **Java 17 (OpenJDK / Temurin)** — required for local PySpark + Delta Lake tests (`brew install openjdk@17` on macOS)

### Commands

```bash
cp .env.example .env
# Optional: add RIOT_API_KEY=RGAPI-... to .env for live Riot match-v5 crawling

make setup               # Install Python 3.12 venv (PySpark, Delta, PyTorch, FastAPI, Ruff, Pytest)
make lint                # ruff check + ruff format --check
make test                # Run all 35 tests (26 unit + 9 local PySpark/Delta/DuckDB)

make sync-ddragon        # Sync live Data Dragon champion metadata & portrait URLs
make benchmark-pairs     # Run §5.1 Spark Self-Join vs. In-Row Explode vs. DuckDB benchmark
make train-model         # Train Bradley-Terry FM & export model_artifact.json + synergy_graph.json
make load-test           # Run §7.2 FastAPI p50/p95/p99 latency benchmark
make serve-api PORT=8001 # Launch interactive UI (/) and OpenAPI docs (/docs)
```
