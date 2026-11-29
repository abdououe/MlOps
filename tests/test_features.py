import unittest

import pandas as pd

from preprocessing.features import build_features


def sample_data() -> pd.DataFrame:
    rows = []
    weekly_values = [
        ("2025-01-03", 100.0, 10.0, 4.0),
        ("2025-01-10", 101.0, 12.0, 5.0),
        ("2025-01-17", 99.0, 10.0, 3.0),
        ("2025-01-24", 130.0, 20.0, 7.0),
    ]
    for date, active_net, subscriptions, redemptions in weekly_values:
        for indicator, value in (
            ("actif_net", active_net),
            ("volume_souscriptions", subscriptions),
            ("volume_rachats", redemptions),
        ):
            table = "actif_net" if indicator == "actif_net" else "souscriptions_rachats"
            rows.append(
                {
                    "date": date,
                    "categorie": "Actions",
                    "tableau": table,
                    "indicateur": indicator,
                    "valeur": value,
                    "fichier_source": f"source-{date}.xlsx",
                }
            )
    return pd.DataFrame(rows)


class BuildFeaturesTests(unittest.TestCase):
    def test_builds_past_only_statistics_and_net_flow_features(self) -> None:
        source = sample_data()
        original = source.copy(deep=True)

        result = build_features(source, windows=(3,))

        active = result.loc[
            (result["tableau"] == "actif_net")
            & (result["indicateur"] == "actif_net")
        ].sort_values("date")
        latest = active.iloc[-1]
        self.assertEqual(latest["valeur_precedente"], 99.0)
        self.assertEqual(latest["variation_absolue"], 31.0)
        self.assertAlmostEqual(latest["mediane_glissante_3"], 100.0)
        self.assertAlmostEqual(latest["mad_glissante_3"], 1.0)
        self.assertAlmostEqual(latest["score_robuste_3"], 30.0 / 1.4826)

        net_flow = result.loc[result["indicateur"] == "flux_net"].sort_values("date")
        self.assertEqual(net_flow.iloc[1]["valeur"], 7.0)
        self.assertAlmostEqual(net_flow.iloc[1]["flux_net_pct_actif_precedent"], 7.0)
        pd.testing.assert_frame_equal(source, original)

    def test_does_not_calculate_percentage_from_zero_previous_value(self) -> None:
        source = sample_data()
        source.loc[
            (source["date"] == "2025-01-03") & (source["indicateur"] == "actif_net"),
            "valeur",
        ] = 0.0

        result = build_features(source, windows=(2,))
        active = result.loc[
            (result["tableau"] == "actif_net")
            & (result["indicateur"] == "actif_net")
        ].sort_values("date")

        self.assertTrue(pd.isna(active.iloc[1]["variation_pct_calculee"]))
        self.assertTrue(pd.isna(active.iloc[1]["score_robuste_2"]))

    def test_rejects_duplicate_series_observations(self) -> None:
        source = sample_data()
        duplicated = pd.concat([source, source.iloc[[0]]], ignore_index=True)

        with self.assertRaisesRegex(ValueError, "dupliquée"):
            build_features(duplicated)

    def test_rejects_invalid_window_sizes(self) -> None:
        with self.assertRaisesRegex(ValueError, "fenêtres"):
            build_features(sample_data(), windows=(0, 4))


if __name__ == "__main__":
    unittest.main()
