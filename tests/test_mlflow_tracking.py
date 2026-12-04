import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from mlflow.tracking._tracking_service.utils import _get_store

from ml.tracking import log_benchmark_run


class MlflowTrackingTests(unittest.TestCase):
    def test_logs_parameters_metrics_and_benchmark_artifacts(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            report_path = root / "model_benchmark.csv"
            predictions_path = root / "opcvm_anomalies.csv"
            report = pd.DataFrame(
                [
                    {
                        "categorie": "Actions",
                        "tableau": "actif_net",
                        "indicateur": "actif_net",
                        "modele": "random_forest_synthetic",
                        "statut": "ok",
                        "precision_synthetique": 0.8,
                        "rappel_synthetique": 0.6,
                        "f1_synthetique": 0.7,
                        "taux_alerte_non_modifie": 0.1,
                    },
                    {
                        "categorie": "Actions",
                        "tableau": "actif_net",
                        "indicateur": "actif_net",
                        "modele": "random_forest_synthetic",
                        "statut": "echec",
                        "precision_synthetique": float("nan"),
                        "rappel_synthetique": float("nan"),
                        "f1_synthetique": float("nan"),
                        "taux_alerte_non_modifie": float("nan"),
                    },
                    {
                        "categorie": "Actions",
                        "tableau": "actif_net",
                        "indicateur": "actif_net",
                        "modele": "isolation_forest",
                        "statut": "ok",
                        "precision_synthetique": 0.75,
                        "rappel_synthetique": 0.5,
                        "f1_synthetique": 0.6,
                        "taux_alerte_non_modifie": 0.08,
                    },
                ]
            )
            predictions = pd.DataFrame(
                [
                    {
                        "date": "2025-01-03",
                        "categorie": "Actions",
                        "tableau": "actif_net",
                        "indicateur": "actif_net",
                    }
                ]
            )
            report.to_csv(report_path, index=False)
            predictions.to_csv(predictions_path, index=False)

            previous_tracking_uri = mlflow.get_tracking_uri()
            tracking_uri = f"sqlite:///{(root / 'tracking.db').as_posix()}"
            try:
                run_id = log_benchmark_run(
                    report=report,
                    predictions=predictions,
                    report_path=report_path,
                    predictions_path=predictions_path,
                    parameters={"seed": 42, "test_fraction": 0.3},
                    tracking_uri=tracking_uri,
                    experiment_name="mlflow-tracking-test",
                )
                client = MlflowClient(tracking_uri=tracking_uri)
                run = client.get_run(run_id)
                experiment = client.get_experiment_by_name("mlflow-tracking-test")
                experiment_runs = client.search_runs([experiment.experiment_id])
                artifacts = client.list_artifacts(run_id)
                report_artifacts = client.list_artifacts(run_id, "reports")
                prediction_artifacts = client.list_artifacts(run_id, "predictions")
            finally:
                _get_store(tracking_uri)._dispose_engine()
                mlflow.set_tracking_uri(previous_tracking_uri)

            self.assertEqual(run.data.params["seed"], "42")
            self.assertEqual(run.data.metrics["benchmark_failures"], 1)
            self.assertEqual(
                run.data.metrics["random_forest_synthetic_series_succeeded"], 1
            )
            self.assertEqual(
                run.data.metrics["random_forest_synthetic_series_failed"], 1
            )
            self.assertAlmostEqual(
                run.data.metrics["random_forest_synthetic_f1_macro"], 0.7
            )
            self.assertEqual({artifact.path for artifact in artifacts}, {"reports", "predictions"})
            self.assertEqual(
                [artifact.path for artifact in report_artifacts],
                ["reports/model_benchmark.csv"],
            )
            self.assertEqual(
                [artifact.path for artifact in prediction_artifacts],
                ["predictions/opcvm_anomalies.csv"],
            )
            candidate_runs = [
                candidate
                for candidate in experiment_runs
                if candidate.data.tags.get("model_role") == "benchmark_candidate"
            ]
            self.assertEqual(
                {candidate.data.tags["model_name"] for candidate in candidate_runs},
                {"random_forest_synthetic", "isolation_forest"},
            )
            isolation_forest_run = next(
                candidate
                for candidate in candidate_runs
                if candidate.data.tags["model_name"] == "isolation_forest"
            )
            self.assertAlmostEqual(isolation_forest_run.data.metrics["f1_macro"], 0.6)
            self.assertEqual(
                isolation_forest_run.data.tags["benchmark_run_id"], run_id
            )


if __name__ == "__main__":
    unittest.main()
