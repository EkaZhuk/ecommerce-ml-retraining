
import unittest

from validation import validate_input


VALID_DATA = {
    "Administrative": 2,
    "Administrative_Duration": 64.0,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "ProductRelated": 25,
    "ProductRelated_Duration": 850.0,
    "BounceRates": 0.02,
    "ExitRates": 0.04,
    "PageValues": 15.5,
    "SpecialDay": 0.0,
    "Month": "May",
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 2,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


class TestValidation(unittest.TestCase):

    def setUp(self):
        self.data = VALID_DATA.copy()

    def test_valid_data(self):
        self.assertEqual(
            validate_input(self.data),
            {},
        )

    def test_missing_feature(self):
        del self.data["Administrative"]

        self.assertIn(
            "Administrative",
            validate_input(self.data),
        )

    def test_unexpected_feature(self):
        self.data["Revenue"] = True

        self.assertIn(
            "Revenue",
            validate_input(self.data),
        )

    def test_null_value(self):
        self.data["PageValues"] = None

        self.assertIn(
            "PageValues",
            validate_input(self.data),
        )

    def test_negative_integer(self):
        self.data["Administrative"] = -5

        self.assertIn(
            "Administrative",
            validate_input(self.data),
        )

    def test_invalid_numeric_type(self):
        self.data["ProductRelated"] = "abc"

        self.assertIn(
            "ProductRelated",
            validate_input(self.data),
        )

    def test_negative_duration(self):
        self.data["ProductRelated_Duration"] = -100.0

        self.assertIn(
            "ProductRelated_Duration",
            validate_input(self.data),
        )

    def test_invalid_rate(self):
        self.data["BounceRates"] = 1.5

        self.assertIn(
            "BounceRates",
            validate_input(self.data),
        )

    def test_invalid_month(self):
        self.data["Month"] = "Unknown"

        self.assertIn(
            "Month",
            validate_input(self.data),
        )

    def test_invalid_visitor_type(self):
        self.data["VisitorType"] = "Unknown"

        self.assertIn(
            "VisitorType",
            validate_input(self.data),
        )

    def test_invalid_category(self):
        self.data["Browser"] = 99

        self.assertIn(
            "Browser",
            validate_input(self.data),
        )

    def test_invalid_weekend(self):
        self.data["Weekend"] = 123

        self.assertIn(
            "Weekend",
            validate_input(self.data),
        )

    def test_nan_value(self):
        self.data["PageValues"] = float("nan")

        self.assertIn(
            "PageValues",
            validate_input(self.data),
        )

    def test_infinity_value(self):
        self.data["PageValues"] = float("inf")

        self.assertIn(
            "PageValues",
            validate_input(self.data),
        )

    def test_boolean_as_integer(self):
        self.data["Administrative"] = True

        self.assertIn(
            "Administrative",
            validate_input(self.data),
        )

    def test_invalid_request(self):
        self.assertIn(
            "request",
            validate_input([]),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
