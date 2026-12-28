import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from drift_decision import (
    make_drift_decision,
    EXPECTED_FEATURES,
    THRESHOLD,
)


class TestDriftDecision(unittest.TestCase):

    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.report_path = (
            Path(self.temp_dir.name) / "drift_report.csv"
        )

        self.report = pd.DataFrame({
            "feature": sorted(EXPECTED_FEATURES),
            "psi": 0.01,
            "status": "Stable",
        })

    def save_report(self):
        self.report.to_csv(
            self.report_path,
            index=False,
        )

    def test_stable_data(self):
        self.save_report()

        result = make_drift_decision(self.report_path)

        self.assertEqual(
            result["decision"],
            "SKIP_RETRAINING",
        )

    def test_moderate_drift(self):
        self.report.loc[0, "psi"] = 0.15
        self.save_report()

        result = make_drift_decision(self.report_path)

        self.assertEqual(
            result["decision"],
            "SKIP_RETRAINING",
        )

    def test_significant_drift(self):
        self.report.loc[0, "psi"] = 0.35
        self.save_report()

        result = make_drift_decision(self.report_path)

        self.assertEqual(
            result["decision"],
            "RETRAIN",
        )

    def test_exact_threshold(self):
        self.report.loc[0, "psi"] = THRESHOLD
        self.save_report()

        result = make_drift_decision(self.report_path)

        self.assertEqual(
            result["decision"],
            "RETRAIN",
        )

    def test_below_threshold(self):
        self.report.loc[0, "psi"] = 0.1999
        self.save_report()

        result = make_drift_decision(self.report_path)

        self.assertEqual(
            result["decision"],
            "SKIP_RETRAINING",
        )

    def test_multiple_drifted_features(self):
        self.report.loc[0, "psi"] = 0.30
        self.report.loc[1, "psi"] = 0.40
        self.save_report()

        result = make_drift_decision(self.report_path)

        self.assertEqual(
            len(result["significant_features"]),
            2,
        )

    def test_maximum_psi(self):
        self.report.loc[0, "psi"] = 0.45
        self.save_report()

        result = make_drift_decision(self.report_path)

        self.assertAlmostEqual(
            result["max_psi"],
            0.45,
        )

    def test_missing_report(self):
        with self.assertRaises(FileNotFoundError):
            make_drift_decision(self.report_path)

    def test_empty_report(self):
        self.report = self.report.iloc[0:0]
        self.save_report()

        with self.assertRaises(ValueError):
            make_drift_decision(self.report_path)

    def test_missing_column(self):
        self.report = self.report.drop(columns=["psi"])
        self.save_report()

        with self.assertRaises(ValueError):
            make_drift_decision(self.report_path)

    def test_missing_feature(self):
        self.report = self.report.iloc[1:]
        self.save_report()

        with self.assertRaises(ValueError):
            make_drift_decision(self.report_path)

    def test_duplicate_feature(self):
        self.report = pd.concat(
            [self.report, self.report.iloc[[0]]],
            ignore_index=True,
        )
        self.save_report()

        with self.assertRaises(ValueError):
            make_drift_decision(self.report_path)

    def test_negative_psi(self):
        self.report.loc[0, "psi"] = -0.1
        self.save_report()

        with self.assertRaises(ValueError):
            make_drift_decision(self.report_path)

    def test_nan_psi(self):
        self.report.loc[0, "psi"] = np.nan
        self.save_report()

        with self.assertRaises(ValueError):
            make_drift_decision(self.report_path)

    def test_infinite_psi(self):
        self.report.loc[0, "psi"] = np.inf
        self.save_report()

        with self.assertRaises(ValueError):
            make_drift_decision(self.report_path)

    def test_invalid_psi(self):
        self.report["psi"] = self.report["psi"].astype(object)
        self.report.loc[0, "psi"] = "invalid"
        self.save_report()

        with self.assertRaises(ValueError):
            make_drift_decision(self.report_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
