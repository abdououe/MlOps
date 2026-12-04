"""MLflow tracking helpers for OPCVM benchmark runs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_EXPERIMENT_NAME = "marocfinwatch-opcvm"
METRIC_COLUMNS = {
    "precision_synthetique": "precision",
    "rappel_synthetique": "recall",
    "f1_synthetique": "f1",
    "taux_alerte_non_modifie": "alert_rate_unmodified",
}


def log_benchmark_run(
    report: pd.DataFrame,
    predictions: pd.DataFrame,
    report_path: Path,
    predictions_path: Path,
    parameters: dict[str, Any],
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
) -> str:
    """Log aggregate benchmark metrics and output CSVs as one MLflow run."""
    for artifact in (report_path, predictions_path):
        if not artifact.is_file():
            raise FileNotFoundError(f"Fichier d'artefact MLflow introuvable : {artifact}")

    import mlflow

    resolved_tracking_uri = (
        tracking_uri
        or os.environ.get("MLFLOW_TRACKING_URI")
        or (
            "sqlite:///"
            + str(
                (Path(__file__).resolve().parents[1] / "mlflow.db")
                .resolve()
                .as_posix()
            )
        )
    )
    mlflow.set_tracking_uri(resolved_tracking_uri)
    mlflow.set_experiment(experiment_name)

    series_count = (
        predictions[["categorie", "tableau", "indicateur"]]
        .drop_duplicates()
        .shape[0]
    )
    run_parameters = {
        **parameters,
        "observations": len(predictions),
        "series": series_count,
        "models": ",".join(sorted(report["modele"].dropna().unique())),
    }

    with mlflow.start_run(run_name="opcvm-benchmark") as active_run:
        mlflow.set_tags(
            {
                "project": "MarocFinWatch",
                "evaluation": "synthetic_anomalies",
                "model_role": "benchmark_summary",
            }
        )
        mlflow.log_params(
            {name: str(value) for name, value in run_parameters.items()}
        )
        mlflow.log_metric(
            "series_evaluated",
            report[["categorie", "tableau", "indicateur"]].drop_duplicates().shape[0],
        )
        mlflow.log_metric("benchmark_trials", len(report))
        mlflow.log_metric(
            "benchmark_failures", int(report["statut"].eq("echec").sum())
        )

        for model_name, model_report in report.groupby("modele", sort=True):
            successful = model_report.loc[model_report["statut"].eq("ok")]
            prefix = str(model_name)
            mlflow.log_metric(f"{prefix}_series_succeeded", len(successful))
            mlflow.log_metric(f"{prefix}_series_failed", len(model_report) - len(successful))
            for column, metric_name in METRIC_COLUMNS.items():
                values = pd.to_numeric(successful[column], errors="coerce").dropna()
                if not values.empty:
                    mlflow.log_metric(
                        f"{prefix}_{metric_name}_macro",
                        float(values.mean()),
                    )

        mlflow.log_artifact(str(report_path), artifact_path="reports")
        mlflow.log_artifact(str(predictions_path), artifact_path="predictions")
        benchmark_run_id = active_run.info.run_id

    for model_name, model_report in report.groupby("modele", sort=True):
        successful = model_report.loc[model_report["statut"].eq("ok")]
        model_run_parameters = {
            **parameters,
            "model_name": str(model_name),
            "observations": len(predictions),
            "series": series_count,
        }

        with mlflow.start_run(run_name=f"benchmark-{model_name}"):
            mlflow.set_tags(
                {
                    "project": "MarocFinWatch",
                    "evaluation": "synthetic_anomalies",
                    "model_role": "benchmark_candidate",
                    "model_name": str(model_name),
                    "benchmark_run_id": benchmark_run_id,
                }
            )
            mlflow.log_params(
                {name: str(value) for name, value in model_run_parameters.items()}
            )
            mlflow.log_metrics(
                {
                    "benchmark_trials": len(model_report),
                    "series_succeeded": len(successful),
                    "series_failed": len(model_report) - len(successful),
                }
            )
            for column, metric_name in METRIC_COLUMNS.items():
                values = pd.to_numeric(successful[column], errors="coerce").dropna()
                if not values.empty:
                    mlflow.log_metric(f"{metric_name}_macro", float(values.mean()))

    return benchmark_run_id
