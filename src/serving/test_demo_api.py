from collections import Counter
from uuid import uuid4

import requests


BASE_URL = "http://127.0.0.1:5001"

TEST_ID = uuid4().hex[:8]

FEATURES = {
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


def update_config(enabled, ratio):

    response = requests.post(
        f"{BASE_URL}/ab/config",
        json={
            "enabled": enabled,
            "candidate_ratio": ratio,
        },
        timeout=30,
    )

    response.raise_for_status()

    return response.json()


def predict(visitor_id):

    response = requests.post(
        f"{BASE_URL}/predict",
        json=FEATURES,
        headers={"X-Visitor-ID": visitor_id},
        timeout=30,
    )

    response.raise_for_status()

    result = response.json()

    assert result["status"] == "SUCCESS"
    assert result["request_id"]

    group = result["ab_group"]

    assert group in ("A", "B")

    if group == "A":
        assert result["model_version"] == "1"
        assert result["model_stage"] == "Production"
    else:
        assert result["model_version"] == "2"
        assert result["model_stage"] == "Staging"

    assert 0 <= result["purchase_probability"] <= 1

    return result


def test_distribution(name, enabled, ratio, count):

    config = update_config(enabled, ratio)

    groups = Counter()

    print(f"\n{name}")
    print("-" * 50)

    for i in range(count):

        visitor_id = f"smoke_{TEST_ID}_{name}_{i}"

        result = predict(visitor_id)

        assert result["config_revision"] == config["config_revision"]

        groups[result["ab_group"]] += 1

    print(f"Total requests: {count}")

    for group in ("A", "B"):

        total = groups[group]

        print(
            f"Group {group}: {total} "
            f"({total / count:.1%})"
        )

    if not enabled:
        assert groups["B"] == 0
    else:
        assert groups["A"] > 0
        assert groups["B"] > 0

    print("TEST PASSED")


def main():

    print("DEMONSTRATION A/B API TEST")
    print("=" * 50)

    try:

        test_distribution(
            "TRAFFIC_90_10", True, 0.10, 100
        )

        test_distribution(
            "TRAFFIC_50_50", True, 0.50, 100
        )

        test_distribution(
            "AB_DISABLED", False, 0.50, 10
        )

        update_config(True, 0.10)

        visitor_id = f"smoke_{TEST_ID}_stable"

        results = [
            predict(visitor_id)
            for _ in range(5)
        ]

        assert len({
            item["ab_group"]
            for item in results
        }) == 1

        print("\nSTABLE VISITOR ASSIGNMENT")
        print("TEST PASSED")

        print("\nALL A/B API TESTS PASSED")

    finally:

        config = update_config(True, 0.10)

        print("\nORIGINAL CONFIG RESTORED")
        print(f"Traffic A: {config['effective_traffic_a']:.0%}")
        print(f"Traffic B: {config['effective_traffic_b']:.0%}")


if __name__ == "__main__":

    main()
