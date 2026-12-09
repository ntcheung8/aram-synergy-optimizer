"""Typed ModelArtifact contract, community detection, 2D PCA projection, and JSON exporters."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from aram_optimizer.features.macro import MACRO_FEATURE_NAMES, ChampionRoleProfile
from aram_optimizer.ml.model import CanonicalParameters, ModelSpec
from aram_optimizer.ml.train import BootstrapUncertainty


class ChampionMetadataEntry(BaseModel):
    name: str
    primary_role: str = "Unknown"
    portrait_url: str = ""


class ModelArtifact(BaseModel):
    """Explicit typed contract shared between offline export and online FastAPI serving."""

    model_spec: ModelSpec
    active_patch: str
    patch_mean_score: float
    beta_side: float
    macro_feature_names: list[str]
    macro_weights: list[float]
    champion_ids: list[int]
    solo_weights: list[float]
    solo_ci_low: list[float]
    solo_ci_high: list[float]
    pair_matrix: list[list[float]]
    pair_ci_low: list[list[float]]
    pair_ci_high: list[list[float]]
    embeddings_2d: list[list[float]]
    role_profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)
    champion_metadata: dict[str, ChampionMetadataEntry] = Field(default_factory=dict)


def project_embeddings_2d_pca(embeddings: np.ndarray) -> np.ndarray:
    """Project centered embeddings (C, K) to 2D via SVD PCA for §8 Playstyle Map."""
    n = embeddings.shape[0]
    if embeddings.size == 0 or embeddings.shape[1] == 0:
        return np.zeros((n, 2), dtype=np.float64)
    centered = embeddings - np.mean(embeddings, axis=0, keepdims=True)
    u_mat, s_vals, _ = np.linalg.svd(centered, full_matrices=False)
    coords = u_mat[:, : min(2, u_mat.shape[1])] * s_vals[: min(2, len(s_vals))]
    if coords.shape[1] < 2:
        coords = np.pad(coords, ((0, 0), (0, 2 - coords.shape[1])))
    return coords


def detect_synergy_communities(
    pair_matrix: np.ndarray,
    *,
    max_iters: int = 25,
) -> list[int]:
    """Weighted label-propagation community detection on positive canonical pair weights."""
    n = pair_matrix.shape[0]
    if n == 0:
        return []

    weights = np.maximum(0.0, pair_matrix.copy())
    np.fill_diagonal(weights, 0.0)
    labels = list(range(n))

    for _ in range(max_iters):
        changed = False
        for i in range(n):
            row = weights[i]
            if float(np.max(row)) <= 1e-9:
                continue
            scores: dict[int, float] = {}
            for j in range(n):
                w_ij = float(row[j])
                if w_ij > 1e-9:
                    lbl = labels[j]
                    scores[lbl] = scores.get(lbl, 0.0) + w_ij
            if scores:
                best_lbl = max(sorted(scores.keys()), key=lambda k: scores[k])
                if best_lbl != labels[i]:
                    labels[i] = best_lbl
                    changed = True
        if not changed:
            break

    counts: dict[int, int] = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    ordered = sorted(counts.keys(), key=lambda k: (-counts[k], k))
    remap = {old: new_idx for new_idx, old in enumerate(ordered)}
    return [remap[lbl] for lbl in labels]


def export_model_artifact(
    output_path: Path,
    *,
    canonical: CanonicalParameters,
    uncertainty: BootstrapUncertainty,
    champion_ids: tuple[int, ...],
    active_patch: str,
    active_patch_idx: int,
    patch_mean_score: float,
    role_profiles: Mapping[int, ChampionRoleProfile],
    champion_metadata: Mapping[int, dict[str, Any]] | None = None,
    model_spec: ModelSpec = "M3",
) -> Path:
    """Validate and export canonical NumPy weights and intervals via ``ModelArtifact``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    meta = champion_metadata or {}
    artifact = ModelArtifact(
        model_spec=model_spec,
        active_patch=active_patch,
        patch_mean_score=float(patch_mean_score),
        beta_side=float(canonical.beta_side),
        macro_feature_names=list(MACRO_FEATURE_NAMES),
        macro_weights=canonical.macro_weights.tolist(),
        champion_ids=list(champion_ids),
        solo_weights=canonical.solo_weights[active_patch_idx].tolist(),
        solo_ci_low=uncertainty.solo_ci_low.tolist(),
        solo_ci_high=uncertainty.solo_ci_high.tolist(),
        pair_matrix=canonical.pair_matrix.tolist(),
        pair_ci_low=uncertainty.pair_ci_low.tolist(),
        pair_ci_high=uncertainty.pair_ci_high.tolist(),
        embeddings_2d=project_embeddings_2d_pca(canonical.embeddings).tolist(),
        role_profiles={
            str(cid): asdict(role_profiles.get(cid, ChampionRoleProfile(champion_id=cid)))
            for cid in champion_ids
        },
        champion_metadata={
            str(cid): ChampionMetadataEntry.model_validate(meta.get(cid, {"name": str(cid)}))
            for cid in champion_ids
        },
    )
    output_path.write_text(artifact.model_dump_json(indent=2), encoding="utf-8")
    return output_path


def export_synergy_graph_json(
    output_path: Path,
    *,
    canonical: CanonicalParameters,
    uncertainty: BootstrapUncertainty,
    champion_ids: tuple[int, ...],
    pick_weights: np.ndarray,
    active_patch: str,
    active_patch_idx: int,
    recommended_model: ModelSpec = "M3",
    champion_metadata: Mapping[int, dict[str, Any]] | None = None,
    diagnostic_pair_stats: Mapping[tuple[int, int], dict[str, Any]] | None = None,
) -> Path:
    """Export ``synergy_graph.json`` driving the §8 interactive Constellation & Orbit UI."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    meta = champion_metadata or {}
    diag = diagnostic_pair_stats or {}
    coords_2d = project_embeddings_2d_pca(canonical.embeddings)
    solo_w = canonical.solo_weights[active_patch_idx]
    communities = detect_synergy_communities(canonical.pair_matrix)

    nodes = [
        {
            "id": cid,
            "name": meta.get(cid, {}).get("name", str(cid)),
            "primary_role": meta.get(cid, {}).get("primary_role", "Unknown"),
            "portrait_url": meta.get(cid, {}).get("portrait_url", ""),
            "pick_weight": float(pick_weights[idx]),
            "solo_logit": float(solo_w[idx]),
            "solo_ci90": [
                float(uncertainty.solo_ci_low[idx]),
                float(uncertainty.solo_ci_high[idx]),
            ],
            "community_id": int(communities[idx]),
            "umap_x": float(coords_2d[idx, 0]),
            "umap_y": float(coords_2d[idx, 1]),
        }
        for idx, cid in enumerate(champion_ids)
    ]

    edges = []
    counters = []
    n_champs = len(champion_ids)
    for i in range(n_champs):
        for j in range(i + 1, n_champs):
            lo = float(uncertainty.pair_ci_low[i, j])
            hi = float(uncertainty.pair_ci_high[i, j])
            val = float(canonical.pair_matrix[i, j])
            c1, c2 = sorted((champion_ids[i], champion_ids[j]))
            d = diag.get((c1, c2), {})
            edges.append(
                {
                    "source": c1,
                    "target": c2,
                    "pair_logit": val,
                    "approx_pp": float(25.0 * val),
                    "ci90": [lo, hi],
                    "excludes_zero": (lo > 0.0) or (hi < 0.0),
                    "games": int(d.get("games", 0)),
                    "diagnostic_lift_logit": d.get("shrunk_lift_logit"),
                }
            )

            c_val = float(canonical.counter_matrix[i, j])
            c_lo = float(uncertainty.counter_ci_low[i, j])
            c_hi = float(uncertainty.counter_ci_high[i, j])
            counters.append(
                {
                    "source": champion_ids[i],
                    "target": champion_ids[j],
                    "counter_logit": c_val,
                    "approx_pp": float(25.0 * c_val),
                    "ci90": [c_lo, c_hi],
                    "excludes_zero": (c_lo > 0.0) or (c_hi < 0.0),
                }
            )

    graph_payload = {
        "patch": active_patch,
        "recommended_model": recommended_model,
        "exploratory_m3": recommended_model != "M3",
        "nodes": nodes,
        "edges": edges,
        "counters": counters,
    }
    output_path.write_text(json.dumps(graph_payload, indent=2), encoding="utf-8")
    return output_path
