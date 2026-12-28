
import math


INTEGER_FEATURES = [
    "Administrative",
    "Informational",
    "ProductRelated",
]

NON_NEGATIVE_FEATURES = [
    "Administrative_Duration",
    "Informational_Duration",
    "ProductRelated_Duration",
    "PageValues",
]

RATE_FEATURES = [
    "BounceRates",
    "ExitRates",
    "SpecialDay",
]

CATEGORICAL_INTEGER_FEATURES = {
    "OperatingSystems": set(range(1, 9)),
    "Browser": set(range(1, 14)),
    "Region": set(range(1, 10)),
    "TrafficType": set(range(1, 21)) - {12},
}

CATEGORICAL_STRING_FEATURES = {
    "Month": {
        "Aug", "Dec", "Feb", "Jul", "June",
        "Mar", "May", "Nov", "Oct", "Sep",
    },

    "VisitorType": {
        "New_Visitor",
        "Other",
        "Returning_Visitor",
    },
}


FEATURES = (
    INTEGER_FEATURES
    + NON_NEGATIVE_FEATURES
    + RATE_FEATURES
    + list(CATEGORICAL_INTEGER_FEATURES)
    + list(CATEGORICAL_STRING_FEATURES)
    + ["Weekend"]
)


def is_valid_number(value):

    if type(value) not in (int, float):
        return False

    try:
        return math.isfinite(value)

    except OverflowError:
        return False


def validate_input(data):

    errors = {}

    if not isinstance(data, dict):
        return {"request": "A JSON object is required."}

    for feature in FEATURES:

        if feature not in data:
            errors[feature] = "Required feature is missing."

        elif data[feature] is None:
            errors[feature] = "Null values are not allowed."

    for feature in data:

        if feature not in FEATURES:
            errors[feature] = "Unexpected feature."

    for feature in INTEGER_FEATURES:

        if feature in errors:
            continue

        value = data[feature]

        if type(value) is not int or value < 0:

            errors[feature] = (
                "Must be a non-negative integer."
            )

    for feature in NON_NEGATIVE_FEATURES:

        if feature in errors:
            continue

        value = data[feature]

        if not is_valid_number(value) or value < 0:

            errors[feature] = (
                "Must be a finite non-negative number."
            )

    for feature in RATE_FEATURES:

        if feature in errors:
            continue

        value = data[feature]

        if (
            not is_valid_number(value)
            or not 0 <= value <= 1
        ):

            errors[feature] = (
                "Must be a number between 0 and 1."
            )

    for feature, allowed in CATEGORICAL_INTEGER_FEATURES.items():

        if feature in errors:
            continue

        value = data[feature]

        if type(value) is not int or value not in allowed:

            errors[feature] = (
                f"Allowed values: {sorted(allowed)}."
            )

    for feature, allowed in CATEGORICAL_STRING_FEATURES.items():

        if feature in errors:
            continue

        value = data[feature]

        if not isinstance(value, str) or value not in allowed:

            errors[feature] = (
                f"Allowed values: {sorted(allowed)}."
            )

    if "Weekend" not in errors:

        if type(data["Weekend"]) is not bool:

            errors["Weekend"] = (
                "Must be true or false."
            )

    return errors
