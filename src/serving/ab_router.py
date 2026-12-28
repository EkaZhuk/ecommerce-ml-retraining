
import hashlib


DEFAULT_CANDIDATE_RATIO = 0.10


def select_model(
    assignment_id,
    candidate_available=False,
    candidate_ratio=DEFAULT_CANDIDATE_RATIO,
):

    if type(candidate_ratio) not in (int, float):

        raise ValueError(
            "Candidate ratio must be numeric."
        )

    if not 0 <= candidate_ratio <= 1:

        raise ValueError(
            "Candidate ratio must be between 0 and 1."
        )

    if not isinstance(assignment_id, str):

        raise ValueError(
            "Assignment ID must be a string."
        )

    if not assignment_id.strip():

        raise ValueError(
            "Assignment ID must not be empty."
        )

    if type(candidate_available) is not bool:

        raise ValueError(
            "Candidate availability must be boolean."
        )

    if not candidate_available:

        return "A"

    hash_value = hashlib.sha256(
        assignment_id.encode("utf-8")
    ).hexdigest()

    bucket = int(
        hash_value[:16],
        16,
    )

    threshold = int(
        candidate_ratio * (2 ** 64)
    )

    if bucket < threshold:

        return "B"

    return "A"
