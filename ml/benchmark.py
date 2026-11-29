"""Compare anomaly detectors using chronological and synthetic-anomaly tests."""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = (
    "variation_pct_calculee",
    "score_robuste_4",
    "score_robuste_8",
    "ecart_relatif_median_8",
    "volatilite_relative_8",
    "jours_depuis_observation_precedente",
    "flux_net_pct_actif_precedent",
)
REQUIRED_COLUMNS = (
    "date",
    "categorie",
    "tableau",
    "indicateur",
    "valeur",
    "variation_pct_calculee",
    "score_robuste_4",
    "score_robuste_8",
    "mediane_glissante_8",
    "ecart_type_glissant_8",
    "jours_depuis_observation_precedente",
)
UNSUPERVISED_MODELS = (
    "isolation_forest",
    "local_outlier_factor",
    "one_class_svm",
    "kmeans_distance",
)
SUPERVISED_MODELS = (
    "random_forest_synthetic",
    "hist_gradient_boosting_synthetic",
    "stacking_rf_hgb_synthetic",
)
ALL_MODELS = ("stat_mad", *UNSUPERVISED_MODELS, *SUPERVISED_MODELS)
MIN_GROUP_ROWS = 40
TEST_FRACTION = 0.30
SYNTHETIC_TRAIN_FRACTION = 0.15
SYNTHETIC_TEST_FRACTION = 0.10
MAD_THRESHOLD = 3.5
CONTAMINATION = 0.03


def prepare_model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate feature data and derive scale-independent model inputs."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Colonnes requises manquantes : {', '.join(missing_columns)}")
    if frame.empty:
        raise ValueError("Le fichier d'entrée ne contient aucune ligne.")

    data = frame.copy().reset_index(drop=True)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    if data["date"].isna().any():
        raise ValueError("La colonne « date » contient une date invalide.")

    for column in SERIES_COLUMNS:
        data[column] = data[column].astype("string").str.strip()
        if data[column].isna().any() or data[column].eq("").any():
            raise ValueError(f"La colonne « {column} » contient une valeur vide.")

    duplicate_keys = ["date", *SERIES_COLUMNS]
    if data.duplicated(duplicate_keys).any():
        raise ValueError("Le fichier contient des observations de série dupliquées.")

    for column in (
        "valeur",
        "variation_pct_calculee",
        "score_robuste_4",
        "score_robuste_8",
        "mediane_glissante_8",
        "ecart_type_glissant_8",
        "jours_depuis_observation_precedente",
        "flux_net_pct_actif_precedent",
    ):
        if column in data.columns:
            original_values = data[column]
            numeric_values = pd.to_numeric(original_values, errors="coerce")
            invalid_values = original_values.notna() & numeric_values.isna()
            if invalid_values.any():
                raise ValueError(f"La colonne « {column} » contient une valeur non numérique.")
            if np.isinf(numeric_values.dropna().to_numpy(dtype=float)).any():
                raise ValueError(f"La colonne « {column} » contient une valeur infinie.")
            data[column] = numeric_values

    median_scale = data["mediane_glissante_8"].abs().replace(0, np.nan)
    data["ecart_relatif_median_8"] = (
        (data["valeur"] - data["mediane_glissante_8"]).div(median_scale).mul(100)
    )
    data["volatilite_relative_8"] = (
        data["ecart_type_glissant_8"].div(median_scale).mul(100)
    )
    return data


SERIES_COLUMNS = ("categorie", "tableau", "indicateur")


def _time_split(group: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    dates = pd.Index(group["date"].drop_duplicates().sort_values())
    if len(dates) < 10:
        return None

    split_position = min(max(math.floor(len(dates) * (1 - TEST_FRACTION)), 1), len(dates) - 1)
    cutoff = dates[split_position]
    train = group.loc[group["date"] < cutoff]
    test = group.loc[group["date"] >= cutoff]
    if len(train) < MIN_GROUP_ROWS or len(test) < 2:
        return None
    return train, test


def _inject_synthetic_anomalies(
    frame: pd.DataFrame,
    fraction: float,
    seed: int,
) -> pd.DataFrame:
    """Perturb raw values and recompute their time-dependent features."""
    if frame.empty:
        return frame.copy()

    candidates = frame.loc[
        frame["valeur"].notna()
        & frame["mediane_glissante_8"].notna()
        & frame["observations_historiques_8"].ge(3)
    ].reset_index(drop=True)
    if candidates.empty:
        return candidates

    count = max(1, min(len(candidates), math.ceil(len(candidates) * fraction)))
    generator = np.random.default_rng(seed)
    positions = generator.choice(len(candidates), size=count, replace=False)
    anomalies = candidates.iloc[positions].copy().reset_index(drop=True)
    for column in anomalies.select_dtypes(include="number").columns:
        anomalies[column] = pd.to_numeric(anomalies[column], errors="raise").astype(float)

    for row_index in range(len(anomalies)):
        row = anomalies.iloc[row_index].copy()
        current_value = float(row["valeur"])
        historical_median = float(row["mediane_glissante_8"])
        historical_mad = row["mad_glissante_8"]
        mad_scale = (
            1.4826 * float(historical_mad)
            if pd.notna(historical_mad) and float(historical_mad) > 0
            else 0.0
        )
        reference_scale = max(abs(historical_median), abs(current_value), 1.0)
        delta = max(
            mad_scale * generator.uniform(4.0, 6.0),
            reference_scale * generator.uniform(0.10, 0.25),
        )
        direction = float(generator.choice(np.array([-1.0, 1.0])))
        indicator = str(row["indicateur"])
        is_signed = "variation" in indicator or indicator == "flux_net"
        anomalous_value = historical_median + direction * delta
        if not is_signed:
            anomalous_value = max(0.0, anomalous_value)

        row["valeur"] = anomalous_value
        previous_value = row["valeur_precedente"]
        if pd.notna(previous_value):
            row["variation_absolue"] = anomalous_value - float(previous_value)
            if float(previous_value) != 0:
                row["variation_pct_calculee"] = (
                    anomalous_value / float(previous_value) - 1
                ) * 100
            else:
                row["variation_pct_calculee"] = np.nan

        for window in (4, 8):
            median = row[f"mediane_glissante_{window}"]
            mad = row[f"mad_glissante_{window}"]
            observations = row[f"observations_historiques_{window}"]
            score_column = f"score_robuste_{window}"
            if (
                pd.notna(median)
                and pd.notna(mad)
                and float(mad) > 0
                and pd.notna(observations)
                and float(observations) >= 3
            ):
                row[score_column] = (
                    anomalous_value - float(median)
                ) / (1.4826 * float(mad))
            else:
                row[score_column] = np.nan

        if pd.notna(row["mediane_glissante_8"]):
            median = float(row["mediane_glissante_8"])
            row["ecart_relatif_median_8"] = (
                (anomalous_value - median) / abs(median) * 100
                if median != 0
                else np.nan
            )
        if indicator == "flux_net" and pd.notna(row["flux_net_pct_actif_precedent"]):
            if current_value != 0:
                row["flux_net_pct_actif_precedent"] = (
                    float(row["flux_net_pct_actif_precedent"])
                    * anomalous_value
                    / current_value
                )
            else:
                row["flux_net_pct_actif_precedent"] = np.nan
        anomalies.iloc[row_index] = row

    anomalies["label_anomalie_synthetique"] = 1
    return anomalies


def _labeled_test_set(
    frame: pd.DataFrame, feature_columns: list[str], seed: int
) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    anomalies = _inject_synthetic_anomalies(
        frame, SYNTHETIC_TEST_FRACTION, seed
    )
    normals = frame.copy()
    normals["label_anomalie_synthetique"] = 0
    labeled = pd.concat([normals, anomalies], ignore_index=True, sort=False)
    labels = labeled.pop("label_anomalie_synthetique").to_numpy(dtype=int)
    robust_scores = pd.to_numeric(labeled["score_robuste_8"], errors="coerce")
    return labeled[feature_columns], labels, robust_scores


def _training_set(
    frame: pd.DataFrame, feature_columns: list[str], seed: int
) -> tuple[pd.DataFrame, np.ndarray]:
    anomalies = _inject_synthetic_anomalies(
        frame, SYNTHETIC_TRAIN_FRACTION, seed
    )
    normals = frame.copy()
    normals["label_anomalie_synthetique"] = 0
    labeled = pd.concat([normals, anomalies], ignore_index=True, sort=False)
    labels = labeled.pop("label_anomalie_synthetique").to_numpy(dtype=int)
    return labeled[feature_columns], labels


def _make_unsupervised_models(train_size: int, seed: int) -> dict[str, Any]:
    neighbors = min(20, train_size - 1)
    return {
        "isolation_forest": IsolationForest(
            n_estimators=200,
            contamination=CONTAMINATION,
            random_state=seed,
            n_jobs=1,
        ),
        "local_outlier_factor": LocalOutlierFactor(
            n_neighbors=neighbors,
            contamination=CONTAMINATION,
            novelty=True,
        ),
        "one_class_svm": OneClassSVM(nu=CONTAMINATION, kernel="rbf", gamma="scale"),
        "kmeans_distance": KMeans(
            n_clusters=2,
            n_init=10,
            random_state=seed,
        ),
    }


def _make_supervised_models(seed: int) -> dict[str, Any]:
    random_forest = RandomForestClassifier(
        n_estimators=120,
        max_depth=6,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
    )
    boosted_trees = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.08,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=seed,
    )
    stacking = StackingClassifier(
        estimators=[
            ("random_forest", random_forest),
            ("hist_gradient_boosting", boosted_trees),
        ],
        final_estimator=LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=seed
        ),
        cv=3,
        n_jobs=1,
    )
    return {
        "random_forest_synthetic": random_forest,
        "hist_gradient_boosting_synthetic": boosted_trees,
        "stacking_rf_hgb_synthetic": stacking,
    }


def _metric_row(
    category: str,
    table: str,
    indicator: str,
    model_name: str,
    truth: np.ndarray,
    predictions: np.ndarray,
    normal_count: int,
    train_count: int,
    test_count: int,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
) -> dict[str, Any]:
    return {
        "categorie": category,
        "tableau": table,
        "indicateur": indicator,
        "modele": model_name,
        "statut": "ok",
        "train_observations": train_count,
        "test_observations_non_modifiees": test_count,
        "anomalies_synthetiques_test": int(truth.sum()),
        "precision_synthetique": precision_score(truth, predictions, zero_division=0),
        "rappel_synthetique": recall_score(truth, predictions, zero_division=0),
        "f1_synthetique": f1_score(truth, predictions, zero_division=0),
        "taux_alerte_non_modifie": float(predictions[:normal_count].mean()),
        "debut_test": test_start.strftime("%Y-%m-%d"),
        "fin_test": test_end.strftime("%Y-%m-%d"),
        "erreur": "",
    }


def _failure_row(
    category: str,
    table: str,
    indicator: str,
    model_name: str,
    train_count: int,
    test_count: int,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    error: Exception,
) -> dict[str, Any]:
    return {
        "categorie": category,
        "tableau": table,
        "indicateur": indicator,
        "modele": model_name,
        "statut": "echec",
        "train_observations": train_count,
        "test_observations_non_modifiees": test_count,
        "anomalies_synthetiques_test": 0,
        "precision_synthetique": np.nan,
        "rappel_synthetique": np.nan,
        "f1_synthetique": np.nan,
        "taux_alerte_non_modifie": np.nan,
        "debut_test": test_start.strftime("%Y-%m-%d"),
        "fin_test": test_end.strftime("%Y-%m-%d"),
        "erreur": f"{type(error).__name__}: {error}",
    }


def _score_column(model_name: str) -> str:
    return f"score_{model_name}"


def _alert_column(model_name: str) -> str:
    return f"anomalie_{model_name}"


def run_benchmark(
    frame: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate models on a chronological holdout with injected test anomalies."""
    data = prepare_model_features(frame)
    feature_columns = [
        column
        for column in FEATURE_COLUMNS
        if column in data.columns and data[column].notna().any()
    ]
    if not feature_columns:
        raise ValueError("Aucune caractéristique numérique exploitable.")

    predictions = data.copy()
    predictions["modele_hors_echantillon"] = False
    for model_name in ALL_MODELS:
        predictions[_score_column(model_name)] = np.nan
        predictions[_alert_column(model_name)] = pd.Series(
            pd.NA, index=predictions.index, dtype="boolean"
        )

    report_rows: list[dict[str, Any]] = []
    for group_number, (series_key, group) in enumerate(
        data.groupby(list(SERIES_COLUMNS), sort=True), start=1
    ):
        category, table, indicator = series_key
        split = _time_split(group)
        if split is None:
            logger.warning(
                "Série %s/%s/%s ignorée : historique insuffisant pour un découpage temporel.",
                category,
                table,
                indicator,
            )
            continue

        train, test = split
        group_features = [
            column for column in feature_columns if train[column].notna().any()
        ]
        if not group_features:
            logger.warning(
                "Série %s/%s/%s ignorée : aucune feature dans l'historique.",
                category,
                table,
                indicator,
            )
            continue

        train_x = train[group_features]
        test_x = test[group_features]
        test_x_labeled, test_labels, synthetic_robust_score = _labeled_test_set(
            test, group_features, seed + group_number
        )
        test_normal_count = len(test_x)
        test_start = test["date"].min()
        test_end = test["date"].max()
        predictions.loc[test.index, "modele_hors_echantillon"] = True

        robust_score = pd.to_numeric(test["score_robuste_8"], errors="coerce")
        mad_alerts = robust_score.abs().ge(MAD_THRESHOLD).fillna(False).to_numpy()
        mad_test_predictions = (
            synthetic_robust_score.abs().ge(MAD_THRESHOLD).fillna(False).to_numpy()
        )
        predictions.loc[test.index, _score_column("stat_mad")] = robust_score.abs().to_numpy()
        predictions.loc[test.index, _alert_column("stat_mad")] = mad_alerts
        report_rows.append(
            _metric_row(
                category,
                table,
                indicator,
                "stat_mad",
                test_labels,
                mad_test_predictions,
                test_normal_count,
                len(train),
                test_normal_count,
                test_start,
                test_end,
            )
        )

        unsupervised_models = _make_unsupervised_models(len(train_x), seed + group_number)
        for model_name, estimator in unsupervised_models.items():
            pipeline = make_pipeline(
                SimpleImputer(strategy="median"),
                RobustScaler(),
                estimator,
            )
            try:
                pipeline.fit(train_x)
                if model_name == "kmeans_distance":
                    train_transformed = pipeline[:-1].transform(train_x)
                    train_distances = pipeline[-1].transform(train_transformed).min(axis=1)
                    threshold = float(np.quantile(train_distances, 1 - CONTAMINATION))

                    def anomaly_scores(values: pd.DataFrame) -> np.ndarray:
                        transformed = pipeline[:-1].transform(values)
                        return pipeline[-1].transform(transformed).min(axis=1)

                    test_scores = anomaly_scores(test_x_labeled)
                    actual_scores = anomaly_scores(test_x)
                    test_predictions = test_scores >= threshold
                    actual_predictions = actual_scores >= threshold
                else:
                    test_predictions = pipeline.predict(test_x_labeled) == -1
                    test_scores = -pipeline.decision_function(test_x_labeled)
                    actual_predictions = pipeline.predict(test_x) == -1
                    actual_scores = -pipeline.decision_function(test_x)
                predictions.loc[test.index, _score_column(model_name)] = actual_scores
                predictions.loc[test.index, _alert_column(model_name)] = actual_predictions
                report_rows.append(
                    _metric_row(
                        category,
                        table,
                        indicator,
                        model_name,
                        test_labels,
                        test_predictions,
                        test_normal_count,
                        len(train),
                        test_normal_count,
                        test_start,
                        test_end,
                    )
                )
            except (ValueError, np.linalg.LinAlgError) as error:
                logger.warning(
                    "%s échoue pour %s : %s", model_name, indicator, error
                )
                report_rows.append(
                    _failure_row(
                        category,
                        table,
                        indicator,
                        model_name,
                        len(train),
                        test_normal_count,
                        test_start,
                        test_end,
                        error,
                    )
                )

        train_x_labeled, train_labels = _training_set(
            train, group_features, seed + 1000 + group_number
        )
        supervised_models = _make_supervised_models(seed + group_number)
        if np.unique(train_labels).size < 2:
            error = ValueError(
                "Les données d'entraînement ne contiennent pas les deux classes synthétiques."
            )
            logger.warning(
                "Modèles supervisés ignorés pour %s/%s/%s : %s",
                category,
                table,
                indicator,
                error,
            )
            for model_name in supervised_models:
                report_rows.append(
                    _failure_row(
                        category,
                        table,
                        indicator,
                        model_name,
                        len(train),
                        test_normal_count,
                        test_start,
                        test_end,
                        error,
                    )
                )
            continue

        for model_name, estimator in supervised_models.items():
            pipeline = make_pipeline(
                SimpleImputer(strategy="median"),
                RobustScaler(),
                estimator,
            )
            try:
                pipeline.fit(train_x_labeled, train_labels)
                test_predictions = pipeline.predict(test_x_labeled).astype(bool)
                actual_predictions = pipeline.predict(test_x).astype(bool)
                actual_probabilities = pipeline.predict_proba(test_x)[:, 1]
                predictions.loc[test.index, _score_column(model_name)] = actual_probabilities
                predictions.loc[test.index, _alert_column(model_name)] = actual_predictions
                report_rows.append(
                    _metric_row(
                        category,
                        table,
                        indicator,
                        model_name,
                        test_labels,
                        test_predictions,
                        test_normal_count,
                        len(train),
                        test_normal_count,
                        test_start,
                        test_end,
                    )
                )
            except (ValueError, np.linalg.LinAlgError) as error:
                logger.warning(
                    "%s échoue pour %s : %s", model_name, indicator, error
                )
                report_rows.append(
                    _failure_row(
                        category,
                        table,
                        indicator,
                        model_name,
                        len(train),
                        test_normal_count,
                        test_start,
                        test_end,
                        error,
                    )
                )

    report = pd.DataFrame(report_rows)
    if report.empty:
        raise ValueError("Aucun indicateur ne possède assez d'historique pour l'évaluation.")
    return predictions, report


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    from ml.tracking import DEFAULT_EXPERIMENT_NAME, log_benchmark_run

    parser = argparse.ArgumentParser(
        description="Compare les détecteurs OPCVM avec un test chronologique synthétique."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=project_dir / "data" / "processed" / "opcvm_features.csv",
        help="CSV enrichi produit par preprocessing.features.",
    )
    parser.add_argument(
        "--predictions-output",
        type=Path,
        default=project_dir / "data" / "processed" / "opcvm_anomalies.csv",
        help="CSV des scores et alertes hors échantillon.",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=project_dir / "reports" / "model_benchmark.csv",
        help="CSV des métriques sur les anomalies artificielles.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Graine aléatoire.")
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="URI du serveur MLflow (défaut : MLFLOW_TRACKING_URI ou mlruns local).",
    )
    parser.add_argument(
        "--experiment-name",
        default=DEFAULT_EXPERIMENT_NAME,
        help="Nom de l'expérience MLflow.",
    )
    args = parser.parse_args()

    source = pd.read_csv(args.input, encoding="utf-8-sig")
    predictions, report = run_benchmark(source, seed=args.seed)
    args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(
        args.predictions_output,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d",
    )
    report.to_csv(args.report_output, index=False, encoding="utf-8-sig")

    run_id = log_benchmark_run(
        report=report,
        predictions=predictions,
        report_path=args.report_output,
        predictions_path=args.predictions_output,
        parameters={
            "seed": args.seed,
            "split_strategy": "chronological_70_30",
            "min_group_rows": MIN_GROUP_ROWS,
            "test_fraction": TEST_FRACTION,
            "synthetic_train_fraction": SYNTHETIC_TRAIN_FRACTION,
            "synthetic_test_fraction": SYNTHETIC_TEST_FRACTION,
            "mad_threshold": MAD_THRESHOLD,
            "contamination": CONTAMINATION,
            "feature_columns": ",".join(FEATURE_COLUMNS),
            "data_start": str(pd.to_datetime(source["date"]).min().date()),
            "data_end": str(pd.to_datetime(source["date"]).max().date()),
        },
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
    )

    failures = int(report["statut"].eq("echec").sum())
    logger.info(
        "Prédictions : %d lignes → %s",
        len(predictions),
        args.predictions_output.resolve(),
    )
    logger.info(
        "Benchmark : %d essais, %d échecs → %s",
        len(report),
        failures,
        args.report_output.resolve(),
    )
    logger.info("MLflow run : %s", run_id)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
