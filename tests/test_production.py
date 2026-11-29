import unittest

import numpy as np
import pandas as pd

from ml.benchmark import SUPERVISED_MODELS
from ml.production import (
    fit_production_bundle,
    predict_observation,
    select_best_supervised_model,
)
from preprocessing.features import build_features


class ProductionModelTests(unittest.TestCase):
    def test_selects_highest_macro_f1_supervised_model(self) -> None:
        report = pd.DataFrame(
            [
                {"modele": "random_forest_synthetic", "statut": "ok", "f1_synthetique": 0.7},
                {"modele": "stacking_rf_hgb_synthetic", "statut": "ok", "f1_synthetique": 0.8},
                {"modele": "hist_gradient_boosting_synthetic", "statut": "echec", "f1_synthetique": 0.99},
                {"modele": "stat_mad", "statut": "ok", "f1_synthetique": 1.0},
            ]
        )

        model_name, score = select_best_supervised_model(report)

        self.assertIn(model_name, SUPERVISED_MODELS)
        self.assertEqual(model_name, "stacking_rf_hgb_synthetic")
        self.assertEqual(score, 0.8)

    def test_fits_selected_model_and_scores_a_future_observation(self) -> None:
        dates = pd.date_range("2024-01-05", periods=100, freq="7D")
        source = pd.DataFrame(
            {
                "date": dates,
                "categorie": "Actions",
                "tableau": "actif_net",
                "indicateur": "actif_net",
                "valeur": [
                    1000 + index * 2 + np.sin(index / 3) * 10
                    for index in range(len(dates))
                ],
            }
        )
        features = build_features(source)
        report = pd.DataFrame(
            [
                {
                    "modele": model,
                    "statut": "ok",
                    "f1_synthetique": 0.8 if model == "random_forest_synthetic" else 0.6,
                }
                for model in SUPERVISED_MODELS
            ]
        )
        bundle = fit_production_bundle(features, report, seed=5)

        result = predict_observation(
            bundle,
            source,
            {
                "date": (dates[-1] + pd.Timedelta(days=7)).date().isoformat(),
                "categorie": "Actions",
                "tableau": "actif_net",
                "indicateur": "actif_net",
                "valeur": 2500.0,
            },
        )

        self.assertEqual(result["modele"], "random_forest_synthetic")
        self.assertIsInstance(result["anomalie"], bool)
        self.assertGreaterEqual(result["probabilite_anomalie_synthetique"], 0.0)
        self.assertLessEqual(result["probabilite_anomalie_synthetique"], 1.0)

    def test_rejects_prediction_date_inside_observed_history(self) -> None:
        dates = pd.date_range("2024-01-05", periods=100, freq="7D")
        source = pd.DataFrame(
            {
                "date": dates,
                "categorie": "Actions",
                "tableau": "actif_net",
                "indicateur": "actif_net",
                "valeur": np.linspace(1000, 1200, len(dates)),
            }
        )
        features = build_features(source)
        report = pd.DataFrame(
            [
                {"modele": model, "statut": "ok", "f1_synthetique": 0.8}
                for model in SUPERVISED_MODELS
            ]
        )
        bundle = fit_production_bundle(features, report, seed=7)

        with self.assertRaisesRegex(ValueError, "postérieure"):
            predict_observation(
                bundle,
                source,
                {
                    "date": dates[-1].date().isoformat(),
                    "categorie": "Actions",
                    "tableau": "actif_net",
                    "indicateur": "actif_net",
                    "valeur": 1201.0,
                },
            )

    def test_predicts_net_flow_from_its_source_series_history(self) -> None:
        dates = pd.date_range("2024-01-05", periods=100, freq="7D")
        rows = []
        for index, observed_date in enumerate(dates):
            rows.extend(
                [
                    {
                        "date": observed_date,
                        "categorie": "Actions",
                        "tableau": "actif_net",
                        "indicateur": "actif_net",
                        "valeur": 1_000_000 + index * 1_000,
                    },
                    {
                        "date": observed_date,
                        "categorie": "Actions",
                        "tableau": "souscriptions_rachats",
                        "indicateur": "volume_souscriptions",
                        "valeur": 10_000 + index * 100,
                    },
                    {
                        "date": observed_date,
                        "categorie": "Actions",
                        "tableau": "souscriptions_rachats",
                        "indicateur": "volume_rachats",
                        "valeur": 9_000 + index * 50,
                    },
                ]
            )
        source = pd.DataFrame(rows)
        features = build_features(source)
        report = pd.DataFrame(
            [
                {
                    "modele": model,
                    "statut": "ok",
                    "f1_synthetique": 0.8 if model == "random_forest_synthetic" else 0.6,
                }
                for model in SUPERVISED_MODELS
            ]
        )
        bundle = fit_production_bundle(features, report, seed=13)

        result = predict_observation(
            bundle,
            source,
            {
                "date": (dates[-1] + pd.Timedelta(days=7)).date().isoformat(),
                "categorie": "Actions",
                "tableau": "souscriptions_rachats",
                "indicateur": "flux_net",
                "valeur": 5_000.0,
            },
        )

        self.assertEqual(result["indicateur"], "flux_net")
        self.assertEqual(result["valeur"], 5_000.0)
        self.assertIn("flux_net_pct_actif_precedent", result["features"])


if __name__ == "__main__":
    unittest.main()
