import unittest

from fastapi.testclient import TestClient

from api.main import app, load_resources


class PredictionApiTests(unittest.TestCase):
    def setUp(self) -> None:
        load_resources()
        self.client = TestClient(app)

    def test_health_and_series_endpoints(self) -> None:
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

        series = self.client.get("/series")
        self.assertEqual(series.status_code, 200)
        self.assertGreater(series.json()["count"], 0)

    def test_prediction_endpoint_rejects_unknown_series(self) -> None:
        response = self.client.post(
            "/predict",
            json={
                "date": "2026-01-02",
                "categorie": "Serie inconnue",
                "tableau": "actif_net",
                "indicateur": "actif_net",
                "valeur": 1000.0,
            },
        )
        self.assertEqual(response.status_code, 422)
        self.assertIn("Aucun modèle", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
