import unittest

import numpy as np
import pandas as pd

from ml.benchmark import ALL_MODELS, SUPERVISED_MODELS, run_benchmark
from preprocessing.features import build_features


class MlBenchmarkTests(unittest.TestCase):
    def test_benchmark_splits_time_and_keeps_each_series_separate(self) -> None:
        dates = pd.date_range("2024-01-05", periods=80, freq="7D")
        frames = []
        for category, start, slope in (
            ("Actions", 1000, 2),
            ("Obligations CT", 5000, 7),
        ):
            frames.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "categorie": category,
                        "tableau": "actif_net",
                        "indicateur": "actif_net",
                        "valeur": [
                            start + index * slope + np.sin(index / 3) * 8
                            for index in range(len(dates))
                        ],
                        "fichier_source": [
                            f"{category}-{index}.xlsx" for index in range(len(dates))
                        ],
                    }
                )
            )
        source = pd.concat(frames, ignore_index=True)
        features = build_features(source, windows=(4, 8))

        predictions, report = run_benchmark(features, seed=7)

        holdout = predictions["modele_hors_echantillon"]
        self.assertTrue(holdout.any())
        self.assertTrue((~holdout).any())
        self.assertGreater(
            predictions.loc[holdout, "date"].min(),
            predictions.loc[~holdout, "date"].max(),
        )
        self.assertEqual(set(report["modele"]), set(ALL_MODELS))
        self.assertEqual(len(report), 2 * len(ALL_MODELS))
        self.assertEqual(set(report["categorie"]), {"Actions", "Obligations CT"})
        self.assertEqual(set(report["tableau"]), {"actif_net"})
        self.assertTrue(report["anomalies_synthetiques_test"].gt(0).all())
        self.assertTrue(
            predictions.loc[~holdout, "anomalie_isolation_forest"].isna().all()
        )
        self.assertTrue(
            predictions.loc[holdout, "anomalie_isolation_forest"].notna().all()
        )
        expected_mad_alerts = (
            predictions.loc[holdout, "score_robuste_8"].abs().ge(3.5).fillna(False)
        )
        np.testing.assert_array_equal(
            predictions.loc[holdout, "anomalie_stat_mad"].to_numpy(dtype=bool),
            expected_mad_alerts.to_numpy(dtype=bool),
        )

    def test_benchmark_handles_series_without_robust_scores(self) -> None:
        dates = pd.date_range("2024-01-05", periods=80, freq="7D")
        source = pd.DataFrame(
            {
                "date": dates,
                "categorie": "Actions",
                "tableau": "actif_net",
                "indicateur": "actif_net",
                "valeur": 1000,
            }
        )

        predictions, report = run_benchmark(build_features(source), seed=11)

        self.assertEqual(len(report), len(ALL_MODELS))
        self.assertTrue(report["anomalies_synthetiques_test"].gt(0).all())
        self.assertTrue(
            predictions.loc[
                predictions["modele_hors_echantillon"], "anomalie_stat_mad"
            ].notna().all()
        )

    def test_benchmark_reports_supervised_models_without_training_labels(self) -> None:
        dates = pd.date_range("2024-01-05", periods=80, freq="7D")
        source = pd.DataFrame(
            {
                "date": dates,
                "categorie": "Actions",
                "tableau": "actif_net",
                "indicateur": "actif_net",
                "valeur": np.nan,
            }
        )

        _, report = run_benchmark(build_features(source), seed=13)

        supervised = report.loc[report["modele"].isin(SUPERVISED_MODELS)]
        self.assertEqual(len(supervised), len(SUPERVISED_MODELS))
        self.assertTrue(supervised["statut"].eq("echec").all())
        self.assertTrue(supervised["erreur"].str.contains("deux classes").all())


if __name__ == "__main__":
    unittest.main()
