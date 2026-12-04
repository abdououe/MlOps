"""Fit and serve the benchmark's best synthetic-label model by OPCVM series."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from ml.benchmark import (
    FEATURE_COLUMNS,
    MIN_GROUP_ROWS,
    SERIES_COLUMNS,
    SUPERVISED_MODELS,
    _make_supervised_models,
    _time_split,
    _training_set,
    prepare_model_features,
)
from preprocessing.features import build_features

logger = logging.getLogger(__name__)
MODEL_VERSION = 1
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "production_model.joblib"


class UnknownSeriesError(ValueError):
    """Raised when no production model exists for an OPCVM series."""


def select_best_supervised_model(report: pd.DataFrame) -> tuple[str, float]:
    """Choose the supervised model with the highest macro synthetic F1."""
    required = {"modele", "statut", "f1_synthetique"}
    missing = required.difference(report.columns)
    if missing:
        raise ValueError(f"Colonnes du rapport manquantes : {', '.join(sorted(missing))}")

    candidates = report.loc[
        report["modele"].isin(SUPERVISED_MODELS) & report["statut"].eq("ok")
    ].copy()
    candidates["f1_synthetique"] = pd.to_numeric(
        candidates["f1_synthetique"], errors="coerce"
    )
    candidates = candidates.dropna(subset=["f1_synthetique"])
    if candidates.empty:
        raise ValueError("Aucun modèle supervisé n'a de score F1 synthétique exploitable.")

    scores = candidates.groupby("modele", sort=True)["f1_synthetique"].mean()
    winner = str(scores.idxmax())
    return winner, float(scores.loc[winner])


def fit_production_bundle(
    features: pd.DataFrame,
    benchmark_report: pd.DataFrame,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit the selected model family on all available history, separately per series."""
    model_name, macro_f1 = select_best_supervised_model(benchmark_report)
    data = prepare_model_features(features)
    feature_columns = [
        column
        for column in FEATURE_COLUMNS
        if column in data.columns and data[column].notna().any()
    ]
    if not feature_columns:
        raise ValueError("Aucune caractéristique numérique exploitable.")

    series_models: dict[tuple[str, str, str], dict[str, Any]] = {}
    skipped_series: list[dict[str, str]] = []
    for group_number, (series_key, group) in enumerate(
        data.groupby(list(SERIES_COLUMNS), sort=True), start=1
    ):
        category, table, indicator = (str(value) for value in series_key)
        if len(group) < MIN_GROUP_ROWS or _time_split(group) is None:
            skipped_series.append(
                {
                    "categorie": category,
                    "tableau": table,
                    "indicateur": indicator,
                    "raison": "Historique insuffisant pour le minimum du benchmark.",
                }
            )
            continue

        group_features = [
            column for column in feature_columns if group[column].notna().any()
        ]
        if not group_features:
            skipped_series.append(
                {
                    "categorie": category,
                    "tableau": table,
                    "indicateur": indicator,
                    "raison": "Aucune caractéristique numérique disponible.",
                }
            )
            continue

        train_x, train_labels = _training_set(
            group,
            group_features,
            seed + 1000 + group_number,
        )
        if np.unique(train_labels).size < 2:
            skipped_series.append(
                {
                    "categorie": category,
                    "tableau": table,
                    "indicateur": indicator,
                    "raison": "Les exemples synthétiques ne contiennent pas deux classes.",
                }
            )
            continue

        estimator = _make_supervised_models(seed + group_number)[model_name]
        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            RobustScaler(),
            estimator,
        )
        try:
            pipeline.fit(train_x, train_labels)
        except (ValueError, np.linalg.LinAlgError) as error:
            skipped_series.append(
                {
                    "categorie": category,
                    "tableau": table,
                    "indicateur": indicator,
                    "raison": f"{type(error).__name__}: {error}",
                }
            )
            continue

        series_models[(category, table, indicator)] = {
            "pipeline": pipeline,
            "features": group_features,
        }

    if not series_models:
        raise ValueError("Aucun modèle de production n'a pu être entraîné.")

    return {
        "version": MODEL_VERSION,
        "model_name": model_name,
        "selection_metric": "macro_f1_synthetic",
        "selection_score": macro_f1,
        "seed": seed,
        "series_models": series_models,
        "skipped_series": skipped_series,
    }


def predict_observation(
    bundle: dict[str, Any],
    history: pd.DataFrame,
    observation: dict[str, Any],
) -> dict[str, Any]:
    """Score one future observation using its trained series model and history."""
    required = {"date", *SERIES_COLUMNS, "valeur"}
    missing = required.difference(observation)
    if missing:
        raise ValueError(f"Champs de prédiction manquants : {', '.join(sorted(missing))}")

    category, table, indicator = (
        str(observation[column]).strip() for column in SERIES_COLUMNS
    )
    series_key = (category, table, indicator)
    model_entry = bundle["series_models"].get(series_key)
    if model_entry is None:
        raise UnknownSeriesError(
            "Aucun modèle de production n'est disponible pour cette série."
        )

    date = pd.to_datetime(observation["date"], errors="coerce")
    if pd.isna(date):
        raise ValueError("La date de prédiction est invalide.")
    category_history = history.loc[
        history["categorie"].astype("string").str.strip().eq(category)
    ].copy()
    if table == "souscriptions_rachats" and indicator == "flux_net":
        flow_history = category_history.loc[
            (
                category_history["tableau"].eq("souscriptions_rachats")
                & category_history["indicateur"].isin(
                    ["volume_souscriptions", "volume_rachats"]
                )
            )
            | (
                category_history["tableau"].eq("actif_net")
                & category_history["indicateur"].eq("actif_net")
            )
        ].copy()
        if flow_history.empty:
            raise ValueError("Aucun historique de souscriptions/rachats trouvé.")
        series_history = build_features(flow_history)
        series_history = series_history.loc[
            series_history["tableau"].eq(table)
            & series_history["indicateur"].eq(indicator)
        ].copy()
        base_history = flow_history
    else:
        series_history = category_history.loc[
            category_history["tableau"].eq(table)
            & category_history["indicateur"].eq(indicator)
        ].copy()
        base_history = series_history
    if series_history.empty:
        raise ValueError("Aucun historique trouvé pour cette série.")
    series_history["date"] = pd.to_datetime(series_history["date"], errors="coerce")
    if series_history["date"].isna().any():
        raise ValueError("L'historique contient une date invalide.")
    if date <= series_history["date"].max():
        raise ValueError("La date doit être postérieure à la dernière observation.")

    new_row = {column: observation[column] for column in required}
    new_row["date"] = date
    new_row["categorie"] = category
    new_row["tableau"] = table
    new_row["indicateur"] = indicator
    if "fichier_source" in series_history.columns:
        new_row["fichier_source"] = "prediction_manuelle"

    augmented = pd.concat(
        [base_history, pd.DataFrame([new_row])],
        ignore_index=True,
        sort=False,
    )
    feature_frame = prepare_model_features(build_features(augmented))
    match = feature_frame.loc[
        feature_frame["date"].eq(date)
        & feature_frame["categorie"].eq(category)
        & feature_frame["tableau"].eq(table)
        & feature_frame["indicateur"].eq(indicator)
    ]
    if len(match) != 1:
        raise ValueError("Impossible de construire une ligne unique pour la prédiction.")

    model = model_entry["pipeline"]
    row_features = match[model_entry["features"]]
    anomaly_probability = float(model.predict_proba(row_features)[0, 1])
    return {
        "date": date.strftime("%Y-%m-%d"),
        "categorie": category,
        "tableau": table,
        "indicateur": indicator,
        "valeur": float(observation["valeur"]),
        "modele": bundle["model_name"],
        "anomalie": bool(model.predict(row_features)[0]),
        "probabilite_anomalie_synthetique": anomaly_probability,
        "features": {
            name: (
                None if pd.isna(match.iloc[0][name]) else float(match.iloc[0][name])
            )
            for name in model_entry["features"]
        },
    }


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Entraîne le meilleur modèle supervisé du benchmark pour chaque série."
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=project_dir / "data" / "processed" / "opcvm_features.csv",
    )
    parser.add_argument(
        "--benchmark-report",
        type=Path,
        default=project_dir / "reports" / "model_benchmark.csv",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--experiment-name", default="marocfinwatch-opcvm")
    args = parser.parse_args()

    features = pd.read_csv(args.features, encoding="utf-8-sig")
    report = pd.read_csv(args.benchmark_report, encoding="utf-8-sig")
    bundle = fit_production_bundle(features, report, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output)

    tracking_uri = (
        args.tracking_uri
        or os.environ.get("MLFLOW_TRACKING_URI")
        or "sqlite:///" + str((project_dir / "mlflow.db").resolve().as_posix())
    )
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment_name)
    with mlflow.start_run(run_name="opcvm-production-model") as run:
        mlflow.set_tags(
            {
                "project": "MarocFinWatch",
                "model_role": "production_candidate",
                "evaluation": "synthetic_anomalies",
            }
        )
        mlflow.log_params(
            {
                "model_name": bundle["model_name"],
                "selection_metric": bundle["selection_metric"],
                "seed": args.seed,
                "trained_series": len(bundle["series_models"]),
                "skipped_series": len(bundle["skipped_series"]),
            }
        )
        mlflow.log_metric("benchmark_macro_f1_synthetic", bundle["selection_score"])
        mlflow.log_artifact(str(args.output), artifact_path="production")
        logger.info("Run MLflow production : %s", run.info.run_id)

    logger.info(
        "Modèle %s entraîné pour %d séries (F1 synthétique macro %.4f) : %s",
        bundle["model_name"],
        len(bundle["series_models"]),
        bundle["selection_score"],
        args.output.resolve(),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
