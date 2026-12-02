"""Exact multiobjective dominance and nondominated front construction."""

import math


OBJECTIVES = (
    ("ap", -1),
    ("f1", -1),
    ("distribution_bytes", 1),
    ("p95_ns", 1),
    ("peak_rss_bytes", 1),
)


def objective_vector(candidate):
    values = []

    for field, direction in OBJECTIVES:
        value = candidate[field]

        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Invalid objective: {field}")

        if value < 0 or (field in ("ap", "f1") and value > 1):
            raise ValueError(f"Invalid objective domain: {field}")

        values.append(direction * value)

    return tuple(values)


def dominates(first, second):
    a = objective_vector(first)
    b = objective_vector(second)

    return (
        all(x <= y for x, y in zip(a, b))
        and any(x < y for x, y in zip(a, b))
    )


def pareto_front(candidates):
    candidates = list(candidates)
    ids = [item["experiment_id"] for item in candidates]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate candidate")

    for candidate in candidates:
        objective_vector(candidate)

    return sorted(
        [
            candidate
            for candidate in candidates
            if not any(
                other["experiment_id"] != candidate["experiment_id"]
                and dominates(other, candidate)
                for other in candidates
            )
        ],
        key=lambda item: item["experiment_id"],
    )
