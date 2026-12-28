
import unittest

import pandas as pd

from ab_statistics import calculate_ab_statistics


class TestABStatistics(unittest.TestCase):

    def setUp(self):

        self.data = pd.DataFrame({
            "experiment_id": [
                "test_experiment",
                "test_experiment",
                "test_experiment",
                "test_experiment",
                "test_experiment",
            ],

            "ab_testing_enabled": [
                True, True, True, True, True
            ],

            "ab_group": [
                "A", "A", "A", "B", "B"
            ],

            "model_version": [
                "1", "1", "1", "3", "3"
            ],

            "model_stage": [
                "Production",
                "Production",
                "Production",
                "Staging",
                "Staging",
            ],

            "prediction": [
                True, False, True, True, False
            ],

            "purchase_probability": [
                0.8, 0.2, 0.7, 0.9, 0.3
            ],

            "latency_ms": [
                20.0, 30.0, 40.0, 25.0, 35.0
            ],
        })

        self.statistics = calculate_ab_statistics(
            self.data
        )

        self.group_a = self.statistics[
            self.statistics["ab_group"] == "A"
        ].iloc[0]

        self.group_b = self.statistics[
            self.statistics["ab_group"] == "B"
        ].iloc[0]

    def test_group_count(self):

        self.assertEqual(
            len(self.statistics), 2
        )

    def test_total_predictions(self):

        self.assertEqual(
            self.group_a["total_predictions"], 3
        )

        self.assertEqual(
            self.group_b["total_predictions"], 2
        )

    def test_positive_predictions(self):

        self.assertEqual(
            self.group_a["positive_predictions"], 2
        )

        self.assertEqual(
            self.group_b["positive_predictions"], 1
        )

    def test_negative_predictions(self):

        self.assertEqual(
            self.group_a["negative_predictions"], 1
        )

        self.assertEqual(
            self.group_b["negative_predictions"], 1
        )

    def test_positive_prediction_rate(self):

        self.assertAlmostEqual(
            self.group_a["positive_prediction_rate"],
            0.6667,
        )

        self.assertAlmostEqual(
            self.group_b["positive_prediction_rate"],
            0.5,
        )

    def test_average_probability(self):

        self.assertAlmostEqual(
            self.group_a["average_probability"],
            0.5667,
        )

        self.assertAlmostEqual(
            self.group_b["average_probability"],
            0.6,
        )

    def test_average_latency(self):

        self.assertEqual(
            self.group_a["average_latency_ms"], 30.0
        )

        self.assertEqual(
            self.group_b["average_latency_ms"], 30.0
        )

    def test_median_latency(self):

        self.assertEqual(
            self.group_a["median_latency_ms"], 30.0
        )

    def test_p95_latency(self):

        self.assertAlmostEqual(
            self.group_a["p95_latency_ms"], 39.0
        )

        self.assertAlmostEqual(
            self.group_b["p95_latency_ms"], 34.5
        )

    def test_min_max_latency(self):

        self.assertEqual(
            self.group_a["min_latency_ms"], 20.0
        )

        self.assertEqual(
            self.group_a["max_latency_ms"], 40.0
        )

    def test_model_versions(self):

        self.assertEqual(
            self.group_a["model_version"], "1"
        )

        self.assertEqual(
            self.group_b["model_version"], "3"
        )

    def test_empty_data(self):

        result = calculate_ab_statistics(
            self.data.iloc[0:0]
        )

        self.assertTrue(result.empty)

    def test_production_only(self):

        data = self.data[
            self.data["ab_group"] == "A"
        ].copy()

        data["ab_testing_enabled"] = False

        data["experiment_id"] = "production_only"

        result = calculate_ab_statistics(data)

        self.assertEqual(len(result), 1)

        self.assertFalse(
            result.iloc[0]["ab_testing_enabled"]
        )

        self.assertEqual(
            result.iloc[0]["experiment_id"],
            "production_only",
        )

        self.assertEqual(
            result.iloc[0]["ab_group"], "A"
        )

    def test_experiment_separation(self):

        additional = self.data.iloc[[0]].copy()

        additional["experiment_id"] = "another_experiment"

        combined = pd.concat(
            [self.data, additional],
            ignore_index=True,
        )

        result = calculate_ab_statistics(combined)

        self.assertEqual(len(result), 3)

        self.assertEqual(
            result["experiment_id"].nunique(), 2
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
