
import csv
import unittest
import tempfile

from pathlib import Path
from datetime import datetime
from unittest.mock import patch

import ab_logger


class TestABLogger(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()

        self.addCleanup(self.temp_dir.cleanup)

        self.logs_path = Path(self.temp_dir.name)

        self.csv_path = (
            self.logs_path / "ab_experiments.csv"
        )

        logs_patch = patch.object(
            ab_logger,
            "LOGS_PATH",
            self.logs_path,
        )

        csv_patch = patch.object(
            ab_logger,
            "AB_LOG_PATH",
            self.csv_path,
        )

        logs_patch.start()
        csv_patch.start()

        self.addCleanup(logs_patch.stop)
        self.addCleanup(csv_patch.stop)

    def create_prediction(self, **overrides):

        data = {
            "request_id": "test-request-001",
            "experiment_id": "production_only",
            "ab_group": "A",
            "ab_testing_enabled": False,
            "model_version": "1",
            "model_stage": "Production",
            "prediction": True,
            "purchase_probability": 0.6098194156,
            "latency_ms": 22.5554,
        }

        data.update(overrides)

        return ab_logger.log_ab_prediction(**data)

    def read_records(self):

        with self.csv_path.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:

            return list(csv.DictReader(file))

    def test_file_creation(self):

        self.create_prediction()

        self.assertTrue(self.csv_path.exists())

    def test_csv_header(self):

        self.create_prediction()

        with self.csv_path.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:

            reader = csv.DictReader(file)

            self.assertEqual(
                reader.fieldnames,
                ab_logger.FIELDS,
            )

    def test_prediction_values(self):

        self.create_prediction()

        record = self.read_records()[0]

        self.assertEqual(
            record["experiment_id"],
            "production_only",
        )

        self.assertEqual(record["ab_group"], "A")

        self.assertEqual(
            record["ab_testing_enabled"],
            "False",
        )

        self.assertEqual(record["model_version"], "1")

        self.assertEqual(
            record["model_stage"],
            "Production",
        )

        self.assertEqual(record["prediction"], "True")

        self.assertAlmostEqual(
            float(record["purchase_probability"]),
            0.6098194156,
        )

    def test_request_id_preserved(self):

        request_id = self.create_prediction()

        record = self.read_records()[0]

        self.assertEqual(
            request_id,
            "test-request-001",
        )

        self.assertEqual(
            record["request_id"],
            request_id,
        )

    def test_append_records(self):

        for i in range(3):

            self.create_prediction(
                request_id=f"test-request-{i}",
            )

        self.assertEqual(
            len(self.read_records()),
            3,
        )

    def test_timestamp(self):

        self.create_prediction()

        record = self.read_records()[0]

        timestamp = datetime.fromisoformat(
            record["timestamp"]
        )

        self.assertIsNotNone(timestamp.tzinfo)

        self.assertEqual(
            timestamp.utcoffset().total_seconds(),
            0,
        )

    def test_latency_rounding(self):

        self.create_prediction()

        record = self.read_records()[0]

        self.assertEqual(
            float(record["latency_ms"]),
            22.555,
        )

    def test_invalid_group(self):

        with self.assertRaises(ValueError):

            self.create_prediction(ab_group="C")

    def test_group_b_when_disabled(self):

        with self.assertRaises(ValueError):

            self.create_prediction(
                ab_group="B",
                ab_testing_enabled=False,
            )

        self.assertFalse(self.csv_path.exists())

    def test_group_b_when_enabled(self):

        self.create_prediction(
            experiment_id="test_experiment",
            ab_group="B",
            ab_testing_enabled=True,
            model_version="99",
            model_stage="Staging",
        )

        record = self.read_records()[0]

        self.assertEqual(record["ab_group"], "B")

        self.assertEqual(
            record["ab_testing_enabled"],
            "True",
        )

    def test_empty_request_id(self):

        with self.assertRaises(ValueError):

            self.create_prediction(request_id="")

    def test_invalid_testing_status(self):

        with self.assertRaises(ValueError):

            self.create_prediction(
                ab_testing_enabled="yes",
            )


if __name__ == "__main__":

    unittest.main(verbosity=2)
