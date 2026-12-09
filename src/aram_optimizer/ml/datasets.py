"""Training dataset loaders (real Gold Delta tables + vectorized synthetic generator)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from aram_optimizer.config import get_settings
from aram_optimizer.features.macro import (
    ChampionRoleProfile,
    compute_batch_macro_features,
    default_role_profile_from_tags,
)
from aram_optimizer.ingestion.synthetic import SAMPLE_CHAMPION_POOL
from aram_optimizer.ml.model import score_matchup_counters_numpy, score_teams_numpy
from aram_optimizer.ml.train import MatchDataset
from aram_optimizer.spark.session import get_or_create_spark_session


def _patch_sort_key(patch: str) -> tuple[int, int, str]:
    parts = patch.split(".")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return (int(parts[0]), int(parts[1]), patch)
    return (0, 0, patch)


def load_ddragon_metadata(
    ddragon_path: Path | None,
) -> tuple[dict[int, ChampionRoleProfile], dict[int, dict[str, Any]]]:
    """Load champion role profiles and portrait URLs from normalized Data Dragon JSONL file(s)."""
    profiles: dict[int, ChampionRoleProfile] = {}
    metadata: dict[int, dict[str, Any]] = {}
    if ddragon_path is None or not ddragon_path.exists():
        return profiles, metadata

    files = (
        sorted(ddragon_path.rglob("champions_*.jsonl")) if ddragon_path.is_dir() else [ddragon_path]
    )
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            cid = int(row["champion_id"])
            roles = [str(r) for r in (row.get("roles") or [])]
            profiles[cid] = default_role_profile_from_tags(
                cid,
                roles,
                info_attack=int(row.get("info_attack", 5)),
                info_magic=int(row.get("info_magic", 5)),
                info_defense=int(row.get("info_defense", 5)),
            )
            metadata[cid] = {
                "name": str(row.get("name", cid)),
                "primary_role": str(row.get("primary_role", "Unknown")),
                "portrait_url": str(row.get("portrait_url", "")),
            }
    return profiles, metadata


def load_gold_training_dataset(
    gold_root: Path,
    *,
    ddragon_path: Path | None = None,
) -> tuple[
    MatchDataset,
    dict[int, ChampionRoleProfile],
    dict[int, dict[str, Any]],
    dict[tuple[int, int], dict[str, Any]],
]:
    """Load real head-to-head ARAM matches and pair diagnostics from Gold Delta tables."""
    settings = get_settings()
    profiles, metadata = load_ddragon_metadata(ddragon_path)

    spark, created_locally = get_or_create_spark_session(
        app_name="aram-train-loader",
        master=settings.spark_master,
        shuffle_partitions=settings.spark_shuffle_partitions,
    )
    try:
        feat_df = spark.read.format("delta").load(str(gold_root / "gold_team_match_features"))
        match_rows = feat_df.select(
            "match_id", "patch_version", "team_a_champs", "team_b_champs", "a_wins"
        ).collect()

        diag_stats: dict[tuple[int, int], dict[str, Any]] = {}
        diag_path = gold_root / "gold_champion_pair_diagnostics"
        if diag_path.exists():
            from pyspark.sql import functions as F

            diag_df = (
                spark.read.format("delta")
                .load(str(diag_path))
                .groupBy("c1", "c2")
                .agg(
                    F.sum("games").alias("games"),
                    F.avg("shrunk_lift_logit").alias("shrunk_lift_logit"),
                )
            )
            for row in diag_df.collect():
                diag_stats[(int(row["c1"]), int(row["c2"]))] = {
                    "games": int(row["games"]),
                    "shrunk_lift_logit": (
                        float(row["shrunk_lift_logit"])
                        if row["shrunk_lift_logit"] is not None
                        else None
                    ),
                }
    finally:
        if created_locally:
            spark.stop()

    if not match_rows:
        raise ValueError(f"No rows found in {gold_root / 'gold_team_match_features'}")

    observed_champs: set[int] = set()
    observed_patches: set[str] = set()
    for row in match_rows:
        observed_champs.update(int(c) for c in row["team_a_champs"])
        observed_champs.update(int(c) for c in row["team_b_champs"])
        observed_patches.add(str(row["patch_version"]))

    champ_ids = tuple(sorted(observed_champs))
    id_to_idx = {cid: idx for idx, cid in enumerate(champ_ids)}
    patches = tuple(sorted(observed_patches, key=_patch_sort_key))

    if len(patches) == 1:
        ordered_rows = sorted(match_rows, key=lambda r: str(r["match_id"]))
        split_at = max(1, int(len(ordered_rows) * 0.8))
        patches = (f"{patches[0]}_train", f"{patches[0]}_val")
        patch_indices = [0 if i < split_at else 1 for i in range(len(ordered_rows))]
    else:
        ordered_rows = list(match_rows)
        patch_to_idx = {p: idx for idx, p in enumerate(patches)}
        patch_indices = [patch_to_idx[str(r["patch_version"])] for r in ordered_rows]

    n_matches = len(ordered_rows)
    team_a = np.empty((n_matches, 5), dtype=np.int64)
    team_b = np.empty((n_matches, 5), dtype=np.int64)
    a_wins = np.empty(n_matches, dtype=np.float64)

    for i, row in enumerate(ordered_rows):
        team_a[i] = [id_to_idx[int(c)] for c in row["team_a_champs"]]
        team_b[i] = [id_to_idx[int(c)] for c in row["team_b_champs"]]
        a_wins[i] = float(row["a_wins"])

    id_lookup = np.asarray(champ_ids, dtype=np.int64)
    macro_a = compute_batch_macro_features(id_lookup[team_a], profiles)
    macro_b = compute_batch_macro_features(id_lookup[team_b], profiles)

    counts = np.bincount(np.concatenate([team_a.ravel(), team_b.ravel()]), minlength=len(champ_ids))
    pick_weights = counts / max(1, int(np.sum(counts)))

    dataset = MatchDataset(
        team_a=team_a,
        team_b=team_b,
        patch_idx=np.asarray(patch_indices, dtype=np.int64),
        macro_a=macro_a,
        macro_b=macro_b,
        a_wins=a_wins,
        champion_ids=champ_ids,
        patches=patches,
        pick_weights=pick_weights,
    )
    return dataset, profiles, metadata, diag_stats


def build_synthetic_training_dataset(
    *,
    num_matches: int = 1200,
    seed: int = 42,
    ddragon_path: Path | None = None,
) -> tuple[MatchDataset, dict[int, ChampionRoleProfile], dict[int, dict[str, Any]]]:
    """Generate a vectorized multi-patch synthetic dataset with planted synergies and counters."""
    rng = np.random.default_rng(seed)
    patches = ("14.22", "14.23", "14.24")

    profiles: dict[int, ChampionRoleProfile] = {}
    metadata: dict[int, dict[str, Any]] = {}

    if ddragon_path is not None and ddragon_path.exists():
        loaded_profiles, loaded_meta = load_ddragon_metadata(ddragon_path)
        if len(loaded_profiles) >= 20:
            profiles = loaded_profiles
            metadata = dict(loaded_meta)
            champ_ids = tuple(sorted(profiles.keys()))

    if not profiles:
        champ_ids = tuple(cid for cid, _ in SAMPLE_CHAMPION_POOL)
        role_tags = [
            ["Tank", "Support"],
            ["Marksman"],
            ["Mage"],
            ["Mage"],
            ["Tank", "Fighter"],
            ["Support", "Mage"],
            ["Marksman"],
            ["Marksman"],
            ["Support"],
            ["Support", "Mage"],
            ["Tank", "Mage"],
            ["Mage", "Support"],
            ["Mage"],
            ["Marksman"],
            ["Fighter", "Assassin"],
            ["Fighter", "Mage"],
            ["Tank", "Support"],
            ["Tank", "Support"],
            ["Tank", "Support"],
            ["Marksman"],
        ]
        for idx, (cid, name) in enumerate(SAMPLE_CHAMPION_POOL):
            tags = role_tags[idx % len(role_tags)]
            profiles[cid] = default_role_profile_from_tags(cid, tags)
            metadata[cid] = {
                "name": name,
                "primary_role": tags[0],
                "portrait_url": f"https://ddragon.leagueoflegends.com/cdn/14.23.1/img/champion/{name}.png",
            }

    n_champs = len(champ_ids)
    true_w = rng.normal(0.0, 0.22, size=n_champs)
    true_v = np.zeros((n_champs, 4), dtype=np.float64)
    role_to_cluster = {
        "Tank": 0,
        "Fighter": 0,
        "Marksman": 1,
        "Support": 1,
        "Mage": 2,
        "Assassin": 3,
    }
    for idx, cid in enumerate(champ_ids):
        role = str(metadata[cid].get("primary_role", "Mage"))
        cluster = role_to_cluster.get(role, idx % 4)
        true_v[idx, cluster] = 0.55
        true_v[idx] += rng.normal(0.0, 0.12, size=4)
    true_pair = true_v @ true_v.T
    np.fill_diagonal(true_pair, 0.0)

    role_list = [str(metadata[cid].get("primary_role", "Mage")) for cid in champ_ids]
    true_counter = np.zeros((n_champs, n_champs), dtype=np.float64)
    triangle = {
        ("Tank", "Assassin"): 0.22,
        ("Fighter", "Assassin"): 0.18,
        ("Marksman", "Tank"): 0.20,
        ("Marksman", "Fighter"): 0.16,
        ("Assassin", "Marksman"): 0.24,
        ("Assassin", "Mage"): 0.20,
        ("Mage", "Support"): 0.14,
        ("Support", "Assassin"): 0.16,
    }
    for i in range(n_champs):
        for j in range(i + 1, n_champs):
            adv = triangle.get((role_list[i], role_list[j]), 0.0) - triangle.get(
                (role_list[j], role_list[i]), 0.0
            )
            if adv != 0.0:
                val = adv + float(rng.normal(0.0, 0.04))
                true_counter[i, j] = val
                true_counter[j, i] = -val

    team_a = np.empty((num_matches, 5), dtype=np.int64)
    team_b = np.empty((num_matches, 5), dtype=np.int64)
    for start in range(0, num_matches, 25_000):
        end = min(num_matches, start + 25_000)
        draws = rng.random((end - start, n_champs)).argpartition(10, axis=1)[:, :10]
        team_a[start:end] = np.sort(draws[:, :5], axis=1)
        team_b[start:end] = np.sort(draws[:, 5:], axis=1)

    patch_idx = np.arange(num_matches, dtype=np.int64) % len(patches)
    id_lookup = np.asarray(champ_ids, dtype=np.int64)
    macro_a = compute_batch_macro_features(id_lookup[team_a], profiles)
    macro_b = compute_batch_macro_features(id_lookup[team_b], profiles)

    score_a = score_teams_numpy(team_a, solo_w=true_w, pair_matrix=true_pair)
    score_b = score_teams_numpy(team_b, solo_w=true_w, pair_matrix=true_pair)
    counter_ab = score_matchup_counters_numpy(team_a, team_b, counter_matrix=true_counter)
    probs = 1.0 / (1.0 + np.exp(-np.clip(score_a - score_b + counter_ab + 0.05, -25.0, 25.0)))
    a_wins = (rng.random(num_matches) < probs).astype(np.float64)

    counts = np.bincount(np.concatenate([team_a.ravel(), team_b.ravel()]), minlength=n_champs)
    pick_weights = counts / np.sum(counts)

    dataset = MatchDataset(
        team_a=team_a,
        team_b=team_b,
        patch_idx=patch_idx,
        macro_a=macro_a,
        macro_b=macro_b,
        a_wins=a_wins,
        champion_ids=champ_ids,
        patches=patches,
        pick_weights=pick_weights,
    )
    return dataset, profiles, metadata
