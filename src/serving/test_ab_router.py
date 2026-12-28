
import unittest

from ab_router import select_model


class TestABRouter(unittest.TestCase):

    def test_candidate_unavailable(self):

        for i in range(100):

            result = select_model(
                assignment_id=f"user_{i}",
                candidate_available=False,
                candidate_ratio=0.10,
            )

            self.assertEqual(result, "A")

    def test_zero_candidate_ratio(self):

        for i in range(100):

            result = select_model(
                assignment_id=f"user_{i}",
                candidate_available=True,
                candidate_ratio=0.0,
            )

            self.assertEqual(result, "A")

    def test_full_candidate_ratio(self):

        for i in range(100):

            result = select_model(
                assignment_id=f"user_{i}",
                candidate_available=True,
                candidate_ratio=1.0,
            )

            self.assertEqual(result, "B")

    def test_stable_assignment(self):

        first_result = select_model(
            assignment_id="visitor_123",
            candidate_available=True,
        )

        for _ in range(100):

            result = select_model(
                assignment_id="visitor_123",
                candidate_available=True,
            )

            self.assertEqual(result, first_result)

    def test_traffic_distribution(self):

        total = 10000

        group_a = 0
        group_b = 0

        for i in range(total):

            result = select_model(
                assignment_id=f"user_{i}",
                candidate_available=True,
                candidate_ratio=0.10,
            )

            if result == "A":
                group_a += 1
            else:
                group_b += 1

        actual_ratio = group_b / total

        print("\nA/B DISTRIBUTION")
        print(f"Total users: {total}")
        print(f"Group A: {group_a}")
        print(f"Group B: {group_b}")
        print(f"Candidate ratio: {actual_ratio:.2%}")

        self.assertEqual(
            group_a + group_b,
            total,
        )

        self.assertAlmostEqual(
            actual_ratio,
            0.10,
            delta=0.02,
        )

    def test_negative_ratio(self):

        with self.assertRaises(ValueError):

            select_model(
                "user_1",
                candidate_ratio=-0.1,
            )

    def test_ratio_above_one(self):

        with self.assertRaises(ValueError):

            select_model(
                "user_1",
                candidate_ratio=1.5,
            )

    def test_invalid_ratio_type(self):

        with self.assertRaises(ValueError):

            select_model(
                "user_1",
                candidate_ratio="0.10",
            )

    def test_empty_assignment_id(self):

        with self.assertRaises(ValueError):

            select_model("")

    def test_invalid_assignment_id(self):

        with self.assertRaises(ValueError):

            select_model(123)

    def test_invalid_candidate_availability(self):

        with self.assertRaises(ValueError):

            select_model(
                "user_1",
                candidate_available="yes",
            )

    def test_unavailable_candidate_full_ratio(self):

        result = select_model(
            assignment_id="user_1",
            candidate_available=False,
            candidate_ratio=1.0,
        )

        self.assertEqual(result, "A")


if __name__ == "__main__":

    unittest.main(verbosity=2)
