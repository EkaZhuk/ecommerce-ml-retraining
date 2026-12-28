
import csv
import unittest
import tempfile
import uuid

from pathlib import Path
from datetime import datetime
from unittest.mock import patch

import prediction_logger


class TestPredictionLogger(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()

        self.addCleanup(self.temp_dir.cleanup)

        self.logs_path = Path(self.temp_dir.name)

        self.csv_path = self.logs_path / "predictions.csv"

        logs_patch = patch.object(
            prediction_logger,
            "LOGS_PATH",
            self.logs_path,
        )

        csv_patch = patch.object(
            prediction_logger,
            "PREDICTIONS_PATH",
            self.csv_path,
        )

        logs_patch.start()
        csv_patch.start()

        self.addCleanup(logs_patch.stop)
        self.addCleanup(csv_patch.stop)

    def create_prediction(self):

        return prediction_logger.log_prediction(
            model_name="ecommerce_purchase_classifier",
            model_version="1",
            model_stage="Production",
            prediction=True,
            purchase_probability=0.6098194156,
            latency_ms=25.1234,
        )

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
                prediction_logger.FIELDS,
            )

    def test_prediction_values(self):

        request_id = self.create_prediction()

        record = self.read_records()[0]

        self.assertEqual(record["request_id"], request_id)

        self.assertEqual(
            record["model_name"],
            "ecommerce_purchase_classifier",
        )

        self.assertEqual(record["model_version"], "1")

        self.assertEqual(record["model_stage"], "Production")

        self.assertEqual(record["prediction"], "True")

        self.assertAlmostEqual(
            float(record["purchase_probability"]),
            0.6098194156,
        )

    def test_append_records(self):

        self.create_prediction()
        self.create_prediction()
        self.create_prediction()

        records = self.read_records()

        self.assertEqual(len(records), 3)

    def test_unique_request_id(self):

        first_id = self.create_prediction()

        second_id = self.create_prediction()

        self.assertNotEqual(first_id, second_id)

        uuid.UUID(first_id)
        uuid.UUID(second_id)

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
            25.123,
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
