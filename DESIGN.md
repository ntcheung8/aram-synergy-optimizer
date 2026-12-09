# Design Document: ARAM Bench-Draft & Synergy Optimizer

- **Status:** v2.2 (Phases 1–5 Implemented & Verified; Phase 6 Stretch Optional)
- **Domain:** *League of Legends*, Standard ARAM (Queue `450`)
- **Primary Stack:** Databricks, PySpark, Delta Lake, MLflow, Python, FastAPI, HTML5 Canvas + `d3-force`

---

## 1. Problem Statement & Goals

In ARAM champion select, each of the 5 players on a team is assigned a random champion. Rerolled champions go to a shared **bench** of up to 10, so up to 15 champions are visible. Players have about 60 seconds to decide whether to keep their champion or swap with the bench, without knowing the enemy team.

### Project Goals
1. **Offline Lakehouse & ML Pipeline:** Ingest historical Standard ARAM match data. Model per-patch champion strength, pairwise synergy and macro composition balance. Train a **calibrated** win-probability model, and measure honestly how much pairwise synergy adds beyond solo strength.
2. **Champ-Select Recommender:** Given the current team and bench, return ranked swap recommendations for the *user's own slot*, with additive, human-readable explanations. Respect constraints such as bench ownership.
3. **Synergy Network Visualization:** Render an interactive force-directed graph of champion synergies. Draw only edges whose evidence clears an uncertainty threshold.
4. **(Stretch) Team Soundtrack:** a playlist card in champion select, driven by the team's champions and play style (§9).

### Non-Goals
* **Not an in-game client overlay or automated lobby tool.** The serving layer is a standalone web API and UI that takes manual or test inputs, which avoids hooking into the Riot client.
* **Not targeting *ARAM: Mayhem*.** Mayhem is a separate queue that adds four or more augment selections per player per game. Augments multiply the effective feature space (champion × augment combinations) and change from patch to patch. That would dilute an already sample-limited synergy signal. Standard ARAM remains a separate, active queue.
* **Not running Spark in the request path.** Spark is used only for offline batch ETL, aggregation and feature generation.
* **Not modelling individual player skill** beyond naming it as a confounder (see §6.3).

---

## 2. Data Sources & Collection

| Source | Endpoint / Interface | Role | Refresh Cadence |
| :--- | :--- | :--- | :--- |
| **Riot `match-v5` API** | `by-puuid/{puuid}/ids?queue=450`, `matches/{matchId}` | Match outcomes, 10 participants, damage profiles, CC, patch, map | Incremental daily crawl |
| **Riot Data Dragon** | Static JSON per patch | Champion roster, IDs, class tags | Per patch (~every 2 weeks) |
| **ARAM balance modifiers** | Curated table from patch notes and the community wiki | Per-champion ARAM damage dealt and taken modifiers, and other mode-specific adjustments | Per patch, published before the patch goes live |
| **`champion-mastery-v4`** *(subsample only)* | Mastery by PUUID and champion | Proxy for player familiarity, used in the selection-bias sensitivity study (§6.3) | One-off sample |

### Rate Limits & Throughput
* The baseline application limit is **20 requests / 1 s** and **100 requests / 2 min**, which comes to about 3,000 requests per hour **per routing region**.
* Development keys expire every 24 hours, so a multi-day crawl requires a **Personal API key** (same limits, no daily expiry).
* About 99% of requests go to individual match payloads (one request per match). One ID-list request returns up to 100 IDs.
* **Parallel regional crawls:** limits apply per routing value (`americas`, `europe`, `asia`, `sea`), so crawling 3 regions in parallel gives roughly **9,000 matches per hour**.
* **Target:** about **500k–700k matches** over 3–4 patches. Region is stored as a column and tested as a fixed effect, since metas can differ between regions.
* **Checkpoint state:** The crawler persists `seen_match_ids`, `puuid_match_counts`, and the per-region BFS frontier in a lightweight local **SQLite** database (`data/crawler_state.db`) so restarts or 24-hour Development key rotations resume cleanly with zero duplicate API calls.

### Sampling Bias
BFS snowball crawling over-samples very active players and their friend groups. Mitigations:
* Seed from many unrelated players spread across ranks and regions.
* Cap the number of matches taken per PUUID.
* Report the distribution of matches per player and the share of matches whose players appear only once.

---

## 3. Scale & Statistical Power Analysis

This section decides whether the synergy half of the project is feasible, so it comes before any architecture.

| Quantity | Estimate (at 300k matches) |
| :--- | :--- |
| Team rows | 600k |
| Same-team pair observations | 600k × C(5,2) = **6M** |
| Unordered champion pairs (~170 champions) | C(170,2) = **14,365** |
| Mean games per pair (all patches) | ≈ **420** (median much lower, because pick rates are skewed) |
| Standard error of a win rate at n = 420 | ≈ 2.4 percentage points, so a 95% interval of about **±4.8 pp** |
| Games needed to detect a **2 pp** lift (α = 0.05, power 0.8) | ≈ **4,900** |
| Games needed to detect a **3 pp** lift | ≈ **2,200** |

**Implications**
1. Raw per-pair lift is too noisy for most pairs. Only a few hundred high-pick-rate pairs will reach the sample sizes above.
2. The FM embeddings are the main hope for generalising synergy, because they pool information across champions that share kit traits.
3. **Pre-registered outcome:** if pairwise terms do not improve held-out log-loss over the solo + macro model (§6.4), the project reports that as a finding. The product then pivots to solo strength + composition balance, which is still useful, and the synergy graph shows only the pairs that clear the evidence threshold.

---

## 4. System Architecture

```mermaid
flowchart TD
    riotApi["Riot match-v5 API and Data Dragon"] --> crawler["Python Rate-Limited Multi-Region Crawler"]
    modifiers["Curated ARAM Balance Modifiers"] --> silver
    crawler --> landing["Landing Storage - Batched Raw JSON"]
    landing --> bronze["Bronze Delta Tables - Raw Immutable"]
    bronze --> silver["Silver Delta Tables - Normalized and Patch SCD"]
    silver --> quarantine["Silver Quarantine - Remakes and Invalid"]
    silver --> gold["Gold Delta Tables - Solo, Pair Diagnostics, ML Features"]
    gold --> mlflow["MLflow Training - Bradley-Terry Factorization Machine"]
    mlflow --> exports["Exported Weights, Bootstrap Intervals, synergy_graph.json"]
    exports --> api["FastAPI Recommender - NumPy Scoring"]
    api --> ui["Draft UI and Synergy Network Graph"]
```

---

## 5. Tech Stack & Rationale

| Layer | Technology | Rationale | Alternatives Considered |
| :--- | :--- | :--- | :--- |
| **API Ingestion** | Python (`httpx`, a token bucket per region, `Retry-After` handling) | Stateful crawling, `seen_match_id` deduplication and checkpointing, without paying for cluster time while waiting on rate limits | Crawling inside Spark executors wastes cluster time sleeping on `429` responses. |
| **Storage Format** | **Delta Lake** | ACID `MERGE` for incremental deduplication, schema evolution across Riot payload changes, time travel | Plain Parquet has no atomic upserts. |
| **ETL** | **PySpark** on **Databricks** | **Honest framing:** the curated dataset (millions of rows) fits on one node. Spark is a deliberate learning and portfolio choice, and the medallion layout, Delta and job orchestration are worth the overhead in that setting. | **DuckDB** would be faster on this volume. It is kept as a benchmark baseline (§5.1), not dismissed. |
| **Catalog** | **Unity Catalog** | `bronze` / `silver` / `gold` lineage and governance | Ad-hoc DBFS paths have no table-level lineage. |
| **ML & Registry** | **MLflow** + **PyTorch** | Custom Bradley–Terry FM loss, temporal validation tracking, versioned artifacts and bootstrap runs | Unmanaged pickle files make rollback error-prone. |
| **Online Serving** | **FastAPI** + **NumPy** | Additive model weights load into memory, and scoring is a small vectorised gather-and-sum | Calling Spark or SQL per request adds seconds of latency. |
| **Visualization** | **HTML5 Canvas + `d3-force`** (or **Sigma.js**) | Interactive 60 FPS portrait graph, animated Force ↔ UMAP morph, lobby clique overlay, and static `synergy_graph.json` hosting | Static tables or raw DOM SVGs lag with ~170 portraits, cluster hulls, and pan/zoom transitions. |
| **IaC & Testing** | **Databricks Asset Bundles**, **`pytest`**, **`ruff`** | Version-controlled jobs and local CI with `pyspark` + `delta-spark` | Notebook-only workflows cannot run in GitHub Actions. |

### 5.1 Engineering Benchmark (replaces "skew salting" as the Spark showcase)
Generate same-team pairs three ways on the same data and report wall-clock time, shuffle bytes and the Spark UI stage DAG for each:
1. **Self-join** on `(match_id, team_id)` with `c1 < c2`, with and without AQE skew handling and salting.
2. **In-row explode** of the sorted `champ_ids` array (§6.2), which needs no shuffle for pair generation.
3. **DuckDB** single-node equivalent.

The expected result, that the in-row explode wins and DuckDB is competitive, is itself the lesson: choosing the right query shape beats tuning the wrong one.

**Optional scale stretch:** ingest **match timelines** (per-minute frames, far larger than match payloads) for a subset of matches. This would add genuine Spark-scale volume and enable features such as early teamfight gold swings.

---

## 6. Data Model, Modeling & Validation

### 6.1 Medallion Data Model

**Bronze (raw, append-only)**
* `bronze_aram_matches_raw`: raw JSON plus `_ingested_at`, `_region`, `_routing` and `patch_version`.
* `bronze_ddragon_champions`: raw per-patch Data Dragon payloads.

**Silver (cleaned, normalized, deduplicated — written via idempotent Delta `MERGE`)**
* `silver_matches`: one row per `match_id` (`patch_version`, `region`, `map_variant`, `game_duration_sec`, `winning_team_id`, `game_creation_ts`).
  * **`map_variant`:** Verified on live Queue `450` payloads—all three ARAM maps report `mapId: 12` and are cleanly distinguished by `info.gameModeMutators`: `[]` (`howling_abyss`), `["mapskin_ha_bilgewater"]` (`butchers_bridge`, also `mapId: 14`), and `["mapskin_map12_bloom"]` (`koeshins_crossing`).
* `silver_matches_quarantine`: remakes, games under 300 seconds and malformed matches, each with an explicit `_quarantine_reason`. Reason codes include `WRONG_QUEUE` (`queueId != 450`), `REMAKE`, `SHORT_GAME`, `BAD_PARTICIPANT_COUNT`, `NULL_CHAMPION` (`exists(champ_ids, x -> x IS NULL)`), `BAD_TEAM_SIZE` (a team row where `size(champ_ids) != 5`), `DUPLICATE_CHAMPION` (`size(array_distinct(champ_ids)) != 5`), `CROSS_TEAM_DUPLICATE` (the same champion on both teams, which cannot happen in ARAM) and `BAD_OUTCOME` (must have exactly 5 winners on one team and 0 on the other). A whole match is quarantined if either of its team rows fails.
* `silver_match_participants`: 10 rows per match (`match_id`, `team_id`, `puuid_hash`, `champion_id`, `win`, damage by type, damage taken, CC score, gold, `patch_version`).
* `silver_team_compositions`: 2 rows per match (`match_id`, `team_id`, sorted `champ_ids: array<int>`, `win`, `patch_version`, `map_variant`, `region`).
* `silver_champion_patch_dim`: patch-versioned champion dimension, joined with the curated **ARAM balance modifiers** (`aram_dmg_dealt_mod`, `aram_dmg_taken_mod`, plus other mode adjustments).

**Gold (analytics, diagnostics, ML features)**
* `gold_champion_solo_stats`: per-patch pick rate, raw win rate and an Empirical Bayes (Beta-prior) smoothed win rate.
* `gold_champion_pair_diagnostics`: same-team pair counts and **Empirical-Bayes-shrunk log-odds lift**. **This table is for diagnostics only.** It validates the model's pair terms on high-n pairs and is not the synergy source shown to users.
* `gold_team_match_features`: one row per match with both teams side by side (`team_a_champs`, `team_b_champs`, macro features for each side, `a_wins`) for head-to-head training.

### 6.2 Pair Generation Without a Join
`champ_ids` is sorted and always has length 5, so all 10 pairs can be generated inside each row:

```python
pairs = (
    team_comps
    .select(
        "match_id", "team_id", "win", "patch_version",
        F.explode(F.expr("""
            flatten(transform(sequence(0, 3), i ->
                transform(sequence(i + 1, 4), j ->
                    named_struct('c1', champ_ids[i], 'c2', champ_ids[j]))))
        """)).alias("pair"),
    )
    .select("*", "pair.c1", "pair.c2").drop("pair")
)
# Then aggregate by (patch_version, c1, c2). The only shuffle is the final groupBy,
# whose keys are evenly spread compared with a join keyed on match.
```

**Upstream guard:** Spark SQL array subscripts are 0-based, so the expression indexes `champ_ids[0..4]` and emits exactly 10 pairs, *provided* every row has 5 distinct, non-null, sorted IDs. That contract is enforced in Silver (§6.1 quarantine codes), not assumed. The pair job also asserts it defensively (`size(champ_ids) = 5` on every input row, and pair count = 10 × input rows) and fails loudly rather than emitting `null` pairs. Under ANSI mode an out-of-range subscript would throw; without ANSI it would silently return `null`, which is exactly why the check lives upstream.

**Lift definition (log-odds, additive):**
`lift(c1, c2) = logit(P̂(win | c1, c2)) − [b + w_c1 + w_c2]`, shrunk toward 0 with a prior whose strength is tuned by marginal likelihood.

### 6.3 Confounders & Threats to Validity
| Threat | Why it matters | Mitigation |
| :--- | :--- | :--- |
| **Bench selection bias** | Assignment is random, but rerolls and bench swaps are not. Players reroll champions they dislike and take ones they main. A recommended swap's win rate partly reflects main-player skill that the user won't have. | `match-v5` does not appear to record whether a champion was rolled or taken from the bench. Run a **mastery sensitivity study**: on a subsample of about 20k participants, fetch `champion-mastery-v4` and compare effects for low-mastery and high-mastery players. Report how much each champion's effect shrinks for low-mastery players, and optionally show a "familiarity caveat" in the UI. |
| **Snowball sampling** | Over-represents heavy players and premade groups | Diverse seeds and a per-PUUID cap (§2) |
| **Map variant** | Champion strength may differ by map | `map_variant` as a feature or stratum, once identifiable |
| **Region** | Metas may differ between regions | Region fixed effect, tested for significance |
| **Patch drift** | Balance changes every ~2 weeks | Per-patch solo terms and modifier features (§6.4) |

### 6.4 Win-Probability Model: Bradley–Terry Factorization Machine

Each match pits two observed teams against each other. Rather than predicting each team's win against an unseen average field, we model the head-to-head directly:

$$\text{logit}\,P(A \text{ beats } B) = S(A) - S(B) + \beta_{\text{side}}$$

$$S(T) = \sum_{i \in T} w_{i,p} + \sum_{i<j \in T} \langle \mathbf{v}_i, \mathbf{v}_j \rangle + \mathbf{u}^\top \mathbf{f}_{\text{macro}}(T)$$

* **$w_{i,p}$**: champion $i$'s solo strength on patch $p$, with a hierarchical prior across patches:
  $w_{i,p} \sim \mathcal{N}\!\left(w_{i,p-1} + \boldsymbol{\gamma}^\top \Delta\mathbf{m}_{i,p},\ \sigma_w^2\right)$,
  where $\Delta\mathbf{m}_{i,p}$ is the change in ARAM balance modifiers. Because modifiers are known before a patch ships, this gives a **cold-start estimate for the new patch**.
* **$\langle \mathbf{v}_i, \mathbf{v}_j \rangle$**: pairwise synergy from $k$-dimensional embeddings (k ∈ {4, 8, 16}, tuned), **shared across a longer window (4+ patches)**, since interactions between champion kits drift more slowly than balance numbers. L2 regularisation is tuned on validation.
* **$\mathbf{f}_{\text{macro}}(T)$**: composition balance, restricted to features that are **not** linear in champion indicators. A linear role count such as `num_tanks` $= \sum_{i \in T} \mathbb{1}[\text{tank}_i]$ is an exact linear combination of the champion one-hots, so it would be absorbed by the solo terms and M2 would collapse into M1 (apart from regularization). Quadratic counts are not safe either: $\text{num\_tanks}^2$ expands into pairwise indicator products, which overlap with the FM pair terms. Allowed feature families:
  * **Thresholds:** `zero_frontline = I(frontline == 0)`, `excess_marksmen = max(0, marksmen − 2)`, `no_hard_engage = I(engage == 0)`.
  * **Ratios and balance:** `ap_share`, `ap_ad_balance = 1 − |ap_share − ad_share|`, `true_damage_share`.
  * **Conjunctions:** `engage_and_followup = I(engage ≥ 1 ∧ aoe_followup ≥ 1)`, `carry_and_peel = I(hypercarry ≥ 1 ∧ peel ≥ 1)`.
  * **CI check:** for each macro feature, fit a least-squares regression of the feature on the champion one-hots over the training team rows. If $R^2 > 0.95$, the feature is effectively linear in champions and fails the build.
* **$\beta_{\text{side}}$**: side effect, with the convention **A = Blue (team 100), B = Red (team 200)**, so $\beta_{\text{side}} > 0$ means a blue-side advantage. ARAM bases are not perfectly symmetric. $\beta_{\text{side}}$ never affects the *ranking* of candidates for one team. For the *displayed* probability, add $+\beta_{\text{side}}$ (blue) or $-\beta_{\text{side}}$ (red) when the user's side is known; otherwise omit it, which is the average of the two sides to first order.
* Each match is **one training example** (A vs. B), so the two team rows are no longer treated as independent observations.

**Serving:** the enemy team is unknown and random, so candidates are ranked by $S(T)$. Displayed win probability is $\sigma(S(T) - \bar{S}_p)$, where $\bar{S}_p$ is the mean team score on the current patch, checked by calibration against the observed field.

**Identifiability and gauge fixing.** Several reparameterizations leave every prediction unchanged, so individual terms are not identified without a convention:
1. **Constant shift of solo terms:** $w_{i,p} \to w_{i,p} + c$ adds $5c$ to both $S(A)$ and $S(B)$ and cancels.
2. **Translation of embeddings:** $\mathbf{v}_i \to \mathbf{v}_i + \boldsymbol{\mu}$ changes a team's pair sum by $4\langle \boldsymbol{\mu}, \sum_{i \in T}\mathbf{v}_i \rangle + 10\|\boldsymbol{\mu}\|^2$, since each champion appears in 4 of the team's 10 pairs. That is exactly the same as adding $4\langle \boldsymbol{\mu}, \mathbf{v}_i \rangle$ to each $w_i$ (the constant cancels), so credit moves between solo and pair terms.
3. **Rotation of embeddings:** $\mathbf{v}_i \to R\mathbf{v}_i$ for orthogonal $R$ leaves every inner product unchanged.

L2 regularization picks out a unique optimum in principle, but it is a weak anchor and differs between bootstrap replicates. So every fitted model (the main fit and each bootstrap replicate) is mapped to a **canonical, prediction-preserving form** before anything is exported:
* **Pair terms (double-centered):** let $P_{ij} = \langle \mathbf{v}_i, \mathbf{v}_j \rangle$, let $r_i = \sum_j p_j P_{ij}$ be the pick-rate-weighted mean over **all $j$ (including $j = i$)**, and let $\bar{r} = \sum_i p_i r_i$. Report $\tilde{P}_{ij} = P_{ij} - r_i - r_j + \bar{r}$, which is algebraically identical to centering the embeddings first ($\tilde{\mathbf{v}}_i = \mathbf{v}_i - \bar{\mathbf{v}}_p$) and taking $\langle \tilde{\mathbf{v}}_i, \tilde{\mathbf{v}}_j \rangle$. This quantity is **exactly** invariant to translations (2) and rotations (3) of the embeddings, so it is the synergy reported in the UI, the graph and the intervals (while $S(T)$ still sums only $i < j$).
* **Solo terms:** to preserve predictions, fold the removed row means into the solo terms, $\tilde{w}_{i,p} = w_{i,p} + 4(r_i - \bar{r})$, then subtract the pick-rate-weighted mean per patch (gauge 1). Per team, the sum of the canonical terms differs from the original only by a constant, which cancels in $S(A) - S(B)$.
* **$\bar{S}_p$** is recomputed from the canonical terms, so the displayed probability is unchanged.
* **Embeddings** used directly (the embedding view in §8 and the soundtrack in §9) are mean-centered and then **Procrustes-aligned** to the main fit before any comparison or averaging across replicates.

Unit test: for random teams, check that predictions before and after canonicalization agree to within $10^{-6}$.

### 6.5 Validation Strategy
* **Strict temporal split:** train on patches ≤ N−1 (solo terms exponentially weighted by recency), test on patch N. Random splits are prohibited because they leak patch-specific balance.
* **Metrics:** log-loss and Brier score first (with reliability diagrams), then ROC-AUC. Player skill dominates individual games, so **expect modest AUC** (a guess: high 0.5s). That is fine as long as the model is calibrated.
* **Ablation ladder** (all evaluated on patch N):

| Model | Terms |
| :--- | :--- |
| M0 | Constant (side effect only) |
| M1 | + solo $w_{i,p}$ |
| M2 | + macro $\mathbf{f}_{\text{macro}}$ |
| M3 | + pairwise FM terms |
| M3′ | M3 with cold-start solo terms (modifier prior only, no patch-N data) |

* **Success criteria (pre-registered):** M3 must improve log-loss over M2 on patch N, with a bootstrap 95% interval on ΔLL excluding 0. FM pair terms must also agree with the empirical shrunk lift on pairs with n ≥ 2,000 (Spearman ρ > 0.3, reported).
* **If those criteria fail:** ship M2 (solo + macro) as the recommender, keep the graph limited to high-evidence pairs, and document the null result in the README.

### 6.6 Uncertainty
Fit **B = 20–50 bootstrap replicates** (resampling matches) of the final model. **Canonicalize each replicate (§6.4) before computing any interval**, so arbitrary gauge offsets don't inflate the variance of individual terms. Intervals are computed on $\tilde{w}_{i,p}$, $\tilde{P}_{ij}$ and on whole-team score differences (which are gauge-invariant anyway). Export per-pair-term and per-recommendation intervals. These drive the edge thresholds in the graph and the "confidence" shown in the UI.

---

## 7. Serving & Recommendation

### 7.1 Modes
* **Solo-Swap (default):** hold the 4 teammates fixed and score `1 + |eligible bench|` options for the user's slot.
* **Bench eligibility:** the UI lets the user mark which bench champions they can take. The working assumption is that only owned champions can be taken from the bench; Phase 4 should confirm the current rule.
* **Full-Swap (advisory):** enumerate up to C(15,5) = 3,003 teams to show the theoretical best composition and which teammate swaps would get there. It is clearly labelled as requiring teammate coordination.

### 7.2 Performance
Scoring is a gather-and-sum over 5 solo terms, 10 pair terms and a small macro vector. For 3,003 candidates that takes **microseconds** in NumPy, so latency is not a headline metric. The **target is end-to-end API p99 < 50 ms** (including validation and serialisation), measured with a load test and reported in the README.

### 7.3 Explainability
Each recommendation's delta is decomposed **in log-odds space**, using the canonical terms $\tilde{w}$ and $\tilde{P}$ from §6.4 so the split between solo and pair credit is well defined, into **Solo Strength**, **Top Pair Terms** (gained and lost), **Composition Balance** and the bootstrap interval. The parts are added in log-odds, and only the total is converted into a probability delta for display. A per-term percentage breakdown would not add up correctly.

---

## 8. Visualization: Champion Synergy Network Graph

**Single source of truth:** edges come from the model's canonical (double-centered) pair terms $\tilde{P}_{ij}$ (§6.4), the same quantity used in the draft explanations, so the graph and recommender never disagree.

### 8.1 Visual Encoding & Statistical Honesty
* **Nodes:** Circular **Data Dragon champion portraits** rendered inside role-coloured rings and sized by ARAM pick rate.
* **Archetype Community Hulls:** Run community detection (Louvain/Leiden) on the positive $\tilde{P}_{ij}$ matrix and draw soft, translucent convex hulls behind emergent clusters (e.g., *AoE Wombo Engage*, *Protect-the-Carry*, *Artillery Siege*).
* **Confidence-Encoded Edges:**
  * Solid green: positive pair term whose bootstrap 90% interval **excludes 0**.
  * Dashed red: negative pair term whose interval excludes 0 (anti-synergy).
  * Map bootstrap stability / $|\tilde{P}_{ij}| / \text{SE}$ to edge opacity and thickness. The threshold slider filters on effect size, and uncertain edges are hidden by default (with an optional *"Show uncertain pairs"* ghost toggle for exploratory inspection).
* **Tooltips & Edge Inspector:** Pair term in log-odds and approximate percentage points, bootstrap 90% interval, co-occurrence count $n$, and the empirical diagnostic lift from `gold_champion_pair_diagnostics` for comparison.

### 8.2 Interactive Modes
* **Animated Layout Morph (Force Graph ↔ 2D Playstyle Map):** A single toggle smoothly interpolates the same ~170 portrait nodes between:
  * *Synergy Network View:* Force-directed layout driven by $\tilde{P}_{ij}$ (who wins **together**).
  * *Latent Playstyle Map:* 2D UMAP/PCA projection of the centered, Procrustes-aligned embeddings $\tilde{\mathbf{v}}_i$ (who plays **alike**), visually proving the Factorization Machine recovered champion archetypes from outcomes alone.
* **Live "Lobby Clique" Mode (Unifies Graph + Recommender):** Enter or randomize **5 locked + 10 bench champions** directly in the graph:
  * Fades the remaining ~155 champions to low opacity and illuminates the **15-champion lobby subgraph**.
  * Outlines the current 5-champion team as a glowing 5-node polygon; hovering a bench swap previews the rewired 5-champion clique and live win-rate swing.
* **"Complete My Team" Pathfinder:** Click 2–4 locked teammates to highlight and rank the strongest 4th/5th picks across the graph with candidate beams.
* **Patch Time-Travel Slider:** Scrub across recent Delta Lake patch snapshots (`N-3 → N`); nodes pulse green/red by solo strength shift $\Delta \tilde{w}_{i,p}$ after ARAM balance buffs/nerfs.
* **Standard Controls:** Role filters, effect-size slider, node drag, pan/zoom, and 1-hop ego-network isolation for a selected champion's best and worst partners.

### 8.3 Rendering Stack & Static Hosting
* Rendered on **HTML5 Canvas + `d3-force`** (or **Sigma.js / WebGL**) for 60 FPS pan/zoom, image caching, and smooth Force ↔ UMAP interpolation.
* Powered by a lightweight exported `synergy_graph.json` (~200–400 KB) containing per-patch canonical $\tilde{w}_{i,p}$, $\tilde{P}_{ij}$, bootstrap intervals, 2D embedding coordinates, community IDs, and diagnostic counts—allowing instant deployment as a static demo (GitHub Pages / Vercel / Databricks App) linked directly from the README.

---

## 9. Stretch Feature: Team Soundtrack

### 9.1 Goal
During champion select, show a **"team soundtrack" card** next to the swap recommendations: a short playlist that reflects the champions on the team and how the team plays. It updates live as swaps change the composition. The aim is a playful, shareable hook (like a mastery bubble) that sits on top of the serious model without competing with it for scope.

### 9.2 Scope & Non-Goals
* **In scope (v1):** curated champion-to-mood mapping, official Riot music, team-level blending, a playlist card with outbound links.
* **Later:** creating a playlist in the user's own Spotify account (OAuth); music intensity that adapts during the game.
* **Non-goals:** hosting or streaming audio (link out only); relying on Spotify's audio-features or recommendations endpoints, which have been restricted for new apps (check the current docs before building).

### 9.3 Data Sources
| Source | Role |
| :--- | :--- |
| **Official Riot music** | Champion themes and the virtual bands (K/DA, Pentakill, True Damage, HEARTSTEEL) mapped to their member champions. These are the first-choice picks. |
| **`champion_vibe_dim` (curated)** | Per-champion mood vector, e.g. `energy`, `darkness`, `tempo`, `chaos`, `elegance` (each 0–1), plus genre tags. An LLM drafts the first pass from class, kit and lore; a human curates it. Versioned in Delta like any other dimension. |
| **`track_catalog` (curated)** | A few hundred tracks with the same mood axes and genre tags, plus outbound URLs (Spotify / YouTube). Tags can be seeded from open sources such as Last.fm and then hand-checked. |

### 9.4 How It Uses the Model
The soundtrack is driven by the same representation as the recommender, so it reads as part of the system rather than a bolt-on:

1. **Champion layer:** start from each champion's curated mood vector $\mathbf{m}_i$.
2. **Composition layer:** compute a team "play-style" signal from the macro features $\mathbf{f}_{\text{macro}}(T)$ and the FM embeddings $\mathbf{v}_i$ (centered and Procrustes-aligned, §6.4, so the vibe doesn't change when the model is retrained). Examples: engage/all-in density pushes `energy` and `tempo` up; poke/siege pushes toward slow-building tension; protect-the-carry pushes toward an anthemic or "hero" feel.
3. **Team vibe:** $\mathbf{m}_T = \alpha \cdot \tfrac{1}{5}\sum_{i \in T} \mathbf{m}_i + (1-\alpha) \cdot g(\mathbf{f}_{\text{macro}}(T), \{\mathbf{v}_i\})$, where $g$ is a small hand-tuned (or lightly learned) mapping into mood space.
4. **Track selection:** take official tracks for any champions on the team first, then fill the rest by nearest-neighbour search on $\mathbf{m}_T$ over `track_catalog`, with a diversity penalty (no two tracks from the same artist in a row).

### 9.5 UI
* **Team Soundtrack card:** title generated from the dominant vibe (e.g. "Full-Send Engage", "Slow-Burn Siege"), 8–10 tracks, the champion each official track came from, and a "why" line that ties back to the comp ("3 hard engagers → high tempo").
* **Live update:** when the user previews or makes a swap, the card animates to the new vibe along with the win-probability delta.
* **Share:** export the card as an image for screenshots and social posts.

### 9.6 Success Criteria
* The card updates in the same request as the recommendation (no noticeable added latency).
* Informal user test: at least 70% of testers rate the soundtrack as "fits my team" on a handful of sample comps.
* No audio hosted by the app; all playback is through outbound links or official embeds.

---

## 10. Architecture Decision Records (ADRs)

1. **ADR-01: Offline Spark, online NumPy.** Spark handles batch ETL. FastAPI + NumPy serves in-memory additive weights with no cluster dependency.
2. **ADR-02: Temporal patch splits.** Forward-in-time validation mirrors deployment on a newly released patch.
3. **ADR-03: Local-first testability.** Transformations live in `src/` modules that accept an injected `SparkSession`. `pytest` runs locally and in CI with `delta-spark`.
4. **ADR-04: In-row pair generation over a self-join.** Generating pairs from the sorted array avoids the join and its skew. The self-join is kept only as a benchmark baseline.
5. **ADR-05: Head-to-head (Bradley–Terry) training objective.** Uses both observed teams per match, treats each match as one example, and still ranks candidates by $S(T)$ at serving time.
6. **ADR-06: One synergy definition.** Model pair terms drive both the UI and the graph. Empirical lift is a diagnostic only.
7. **ADR-07: Pre-registered success criteria.** The value of pairwise terms is tested with an ablation, and the project has a defined pivot if they don't help.

---

## 11. Implementation Roadmap

1. **Phase 1: Foundation & Local Harness (`Done`).** Scaffold (`src/`, `tests/`, `jobs/`, `app/`, `databricks.yml`), Databricks-safe `SparkSession` + Delta factory, incremental Delta `MERGE` Silver pipeline with all 9 quarantine codes, single-pass guarded in-row pair explode, synthetic `match-v5` fixtures, `pytest` + `ruff` CI.
2. **Phase 2: Ingestion & Bronze/Silver (`Done`).** Multi-region checkpointed crawler (SQLite state, per-PUUID caps, `--seed-riot-id`), Data Dragon sync, curated balance-modifier table, `silver_champion_patch_dim`, and live `gameModeMutators` verification (`howling_abyss`, `butchers_bridge`, `koeshins_crossing`).
3. **Phase 3: Gold & Power Check (`Done`).** Empirical Bayes solo stats, pair diagnostics via in-row explode, `gold_team_match_features`, §5.1 3-way Spark vs. DuckDB benchmark, and §3 Power Check Gate.
4. **Phase 4: Model & Recommender (`Done`).** Non-linear macro features + `R² > 0.95` CI guard, PyTorch Bradley–Terry FM (`M0–M3′`), exact canonical gauge fixing (`< 1e-6` invariance), Procrustes alignment, warm-started bootstraps, MLflow export, and pure-NumPy FastAPI Solo-Swap / Full-Swap recommender.
5. **Phase 5: Visualization, Load Test & Polish (`Done`).** Community-detected `synergy_graph.json`, interactive 60 FPS Canvas UI (`app/static/index.html`) with Data Dragon portraits, archetype hulls, Force ↔ 2D Playstyle Map morph, Live 15-Champ Lobby Clique previews, §7.2 latency load test (`jobs/run_load_test.py`), and README polish.
6. **Phase 6 (Stretch): Team Soundtrack.** Curate `champion_vibe_dim` and `track_catalog`, map official Riot music to champions, implement the team-vibe blend and nearest-neighbour track picker, add the live soundtrack card with image export, and run a small user test (§9.6). Spotify OAuth playlist creation comes only after that.

---

## 12. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
| :--- | :--- | :--- | :--- |
| Pairwise terms add no measurable signal | Medium–High | Graph and synergy explanations are weak | Pre-registered pivot to M2; evidence-thresholded graph |
| Bench selection bias inflates swap gains | High | Overconfident recommendations | Mastery sensitivity study; UI caveat |
| Standard ARAM volume falls as Mayhem stays popular | Medium | Lower crawl yield per request | Multi-region crawl; monitor matches per hour |
| Riot payload or schema changes | Low–Medium | Bronze → Silver breaks | Delta schema evolution; contract tests on fixtures |
| API policy or key constraints | Low | Crawl stalls | Personal key, polite limits, compliance with Riot developer policies |
| Soundtrack scope creep or music API limits | Medium | Distracts from the core model | Kept as Phase 6 stretch; curated catalog with link-out only; no dependence on restricted Spotify endpoints |

---

## 13. Open Questions for Review

**Resolved in v2**
* *Swap mode default:* Solo-Swap (§7.1).
* *Minimum pair sample threshold:* replaced by shrinkage plus interval-based edge display (§6.6, §8). A hard $n_{\min}$ is used only for the diagnostic agreement check.
* *Patch window:* per-patch solo terms with a hierarchical prior; embeddings shared over 4+ patches (§6.4).
* *ARAM balance modifiers:* explicit features that also give a cold-start prior for the new patch (§6.4).
* *Map variant identifiability (resolved in Phase 2):* verified on live Queue `450` `match-v5` payloads via `info.gameModeMutators` (`[]` → `howling_abyss`, `mapskin_ha_bilgewater` → `butchers_bridge`, `mapskin_map12_bloom` → `koeshins_crossing`).

**Still open**
1. **Bench rules:** confirm the current ownership and eligibility rules for taking champions from the ARAM bench.
2. **Regional pooling:** pool all regions with a fixed effect, or fit separate solo terms per region?
3. **Bootstrap budget:** is B = 20 enough for stable edge decisions, or should we use a Laplace or variational approximation instead?
4. **Embedding dimension vs. data size:** at roughly 500k matches, does k > 8 overfit even with regularisation?
5. **Soundtrack catalog size:** how many curated tracks are needed before team soundtracks stop feeling repetitive (estimate: 300–500)?

---

## Appendix: Revision History (v1 → v2.2)

| Area | Earlier Design (v1) | Current Design (v2.2) |
| :--- | :--- | :--- |
| Pair generation | Skewed self-join, mitigated with AQE and salting | In-row explode of each team's sorted champion array: no join and no skew. Self-join kept only as a benchmark baseline |
| Model formulation | Team vs. an unseen average field | Bradley–Terry head-to-head: `logit P(A beats B) = S(A) − S(B)`, using both teams per match |
| Statistical power | Asserted ("hundreds of thousands of matches") | Explicit power analysis, ablation ladder (`M0–M3′`), and pre-registered success/pivot criteria |
| Synergy definition | Empirical lift (graph) + FM term (explanations) | Single source of truth: exact double-centered FM pair term $\tilde{P}_{ij} = \langle \tilde{\mathbf{v}}_i, \tilde{\mathbf{v}}_j \rangle$; empirical lift kept as diagnostic only |
| Confounders | Not discussed | Bench selection bias, snowball-crawl bias, and map variants named with mitigations |
| Spark rationale | "Showcase Spark tuning" | Honest: dataset fits on one node; Spark is a deliberate portfolio/Lakehouse choice benchmarked against DuckDB |
| Model identifiability | Not addressed | Non-linear macro features (`R² > 0.95` CI guard), exact gauge fixing (all $j$ including $j = i$), Procrustes-aligned embeddings, explicit Blue/Red side convention |
| Data contracts | Basic remake filter | 9 whole-match quarantine codes (`WRONG_QUEUE` through `BAD_OUTCOME`), incremental Delta `MERGE`, and single-pass `10*N` pair-explode guard |
| Visualization (§8) | Basic force graph | Project centerpiece: Data Dragon portraits, Louvain/Leiden archetype hulls, animated Force ↔ Playstyle Map morph, 15-champ Lobby Clique mode, Patch Time-Travel, static `synergy_graph.json` hosting |
| Team Soundtrack | Not present | Phase 6 stretch feature (§9) driven by the same model embeddings |
