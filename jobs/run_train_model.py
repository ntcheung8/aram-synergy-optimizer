"""Thin CLI entry point for Bradley-Terry FM training, ablation ladder, MLflow, and export."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from aram_optimizer.features.macro import check_macro_collinearity
from aram_optimizer.ml.datasets import (
    build_synthetic_training_dataset,
    load_gold_training_dataset,
)
from aram_optimizer.ml.export import export_model_artifact, export_synergy_graph_json
from aram_optimizer.ml.model import score_teams_numpy
from aram_optimizer.ml.train import run_ablation_and_bootstrap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Bradley-Terry FM & export artifacts")
    parser.add_argument("--gold-root", type=Path, default=None)
    parser.add_argument("--ddragon-path", type=Path, default=Path("data/ddragon"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--synthetic-matches", type=int, default=1200)
    parser.add_argument("--embedding-dim", type=int, default=4)
    parser.add_argument("--bootstraps", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--mlflow-experiment", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    diag_stats: dict[tuple[int, int], dict[str, Any]] | None = None

    if args.gold_root is not None:
        dataset, profiles, metadata, diag_stats = load_gold_training_dataset(
            args.gold_root, ddragon_path=args.ddragon_path
        )
        data_source = f"gold_delta:{args.gold_root}"
    else:
        dataset, profiles, metadata = build_synthetic_training_dataset(
            num_matches=args.synthetic_matches, ddragon_path=args.ddragon_path
        )
        data_source = f"synthetic:{args.synthetic_matches}"

    all_teams = np.vstack([dataset.team_a, dataset.team_b])
    all_macro = np.vstack([dataset.macro_a, dataset.macro_b])
    r2_scores: dict[str, float] | str
    if all_teams.shape[0] >= 3 * len(dataset.champion_ids):
        r2_scores = check_macro_collinearity(
            all_teams, all_macro, num_champions=len(dataset.champion_ids), max_r2=0.95
        )
    else:
        r2_scores = (
            f"skipped (need >= {3 * len(dataset.champion_ids)} rows, have {all_teams.shape[0]})"
        )

    report, selected_params, canonical_by_spec = run_ablation_and_bootstrap(
        dataset,
        embedding_dim=args.embedding_dim,
        num_bootstraps=args.bootstraps,
        epochs=args.epochs,
    )

    active_patch_idx = len(dataset.patches) - 2
    active_patch = dataset.patches[active_patch_idx]
    patch_mean_score = float(
        np.mean(
            score_teams_numpy(
                all_teams,
                solo_w=selected_params.solo_weights[active_patch_idx],
                pair_matrix=selected_params.pair_matrix,
                macro_x=all_macro,
                macro_u=selected_params.macro_weights,
            )
        )
    )

    artifact_path = export_model_artifact(
        args.output_dir / "model_artifact.json",
        canonical=selected_params,
        uncertainty=report.uncertainty,
        champion_ids=dataset.champion_ids,
        active_patch=active_patch,
        active_patch_idx=active_patch_idx,
        patch_mean_score=patch_mean_score,
        role_profiles=profiles,
        champion_metadata=metadata,
        model_spec=report.recommended_model,
    )
    graph_path = export_synergy_graph_json(
        args.output_dir / "synergy_graph.json",
        canonical=canonical_by_spec["M3"],
        uncertainty=report.uncertainty,
        champion_ids=dataset.champion_ids,
        pick_weights=dataset.pick_weights,
        active_patch=active_patch,
        active_patch_idx=active_patch_idx,
        recommended_model=report.recommended_model,
        champion_metadata=metadata,
        diagnostic_pair_stats=diag_stats,
    )

    if args.mlflow_experiment:
        import mlflow

        mlflow.set_experiment(args.mlflow_experiment)
        with mlflow.start_run(run_name=f"bt_fm_{active_patch}"):
            mlflow.log_params(
                {
                    "data_source": data_source,
                    "embedding_dim": args.embedding_dim,
                    "bootstraps": args.bootstraps,
                    "recommended_model": report.recommended_model,
                }
            )
            for name, m in report.metrics_by_model.items():
                mlflow.log_metric(f"{name}_log_loss", m.log_loss)
                mlflow.log_metric(f"{name}_brier", m.brier_score)
                mlflow.log_metric(f"{name}_auc", m.roc_auc)
            mlflow.log_artifact(str(artifact_path))
            mlflow.log_artifact(str(graph_path))

    print(
        json.dumps(
            {
                "data_source": data_source,
                "matches_loaded": len(dataset.a_wins),
                "unique_champions": len(dataset.champion_ids),
                "patches": list(dataset.patches),
                "recommended_model": report.recommended_model,
                "macro_collinearity_r2": r2_scores,
                "ablation_metrics": {k: asdict(v) for k, v in report.metrics_by_model.items()},
                "delta_ll_m3_minus_m2_ci95": list(report.uncertainty.delta_ll_m3_minus_m2_ci95),
                "artifact_path": str(artifact_path),
                "synergy_graph_path": str(graph_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
