"""Provisional validation-only feasibility and model ranking."""

import math

from pareto import pareto_front, objective_vector


RULES = (
    ("coverage", "minimum_coverage", "min"),
    ("f1", "minimum_f1", "min"),
    ("recall", "minimum_recall", "min"),
    ("model_package_bytes", "maximum_model_package_bytes", "max"),
    ("distribution_bytes", "maximum_distribution_bytes", "max"),
    ("p95_ns", "maximum_p95_ns", "max"),
    ("peak_rss_bytes", "maximum_peak_rss_bytes", "max"),
)


def feasibility(candidate, limits):
    failures = []

    for field, limit, direction in RULES:
        value = candidate.get(field)

        if type(value) not in (int, float) or not math.isfinite(value):
            failures.append(f"{field}:missing_or_invalid")
            continue

        if value < 0:
            failures.append(f"{field}:invalid_domain")
            continue

        if field in ("coverage", "f1", "recall") and value > 1:
            failures.append(f"{field}:invalid_domain")
            continue

        if direction == "min" and value < limits[limit]:
            failures.append(field)

        if direction == "max" and value > limits[limit]:
            failures.append(field)

    if limits["native_parity_required"]:
        if candidate.get("native_parity") is not True:
            failures.append("native_parity")

    if limits["offline_runtime_required"]:
        if candidate.get("offline_runtime") is not True:
            failures.append("offline_runtime")

    return failures


def select(candidates, policy):
    candidates = list(candidates)

    if policy["selection_split"] != "primary_validation":
        raise ValueError("Selection must use primary validation")

    if policy["test_access"] is not False:
        raise ValueError("Test access forbidden")

    identities = [c["experiment_id"] for c in candidates]

    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate model identity")

    if set(identities) != set(policy["models"]):
        raise ValueError("Incomplete or unexpected model population")

    exclusions = {}
    complete = []
    feasible = []

    for candidate in candidates:
        model = candidate["experiment_id"]

        if candidate.get("split") != "primary_validation":
            raise ValueError("Unexpected candidate partition")

        failures = feasibility(candidate, policy["feasibility"])

        try:
            objective_vector(candidate)
        except (KeyError, ValueError):
            failures.append("incomplete_objectives")
        else:
            complete.append(candidate)

        exclusions[model] = failures

        if not failures:
            feasible.append(candidate)

    all_front = pareto_front(complete)
    feasible_front = pareto_front(feasible)

    eligible = []

    if feasible:
        best_ap = max(candidate["ap"] for candidate in feasible)
        margin = policy["selection"]["ap_indifference_margin"]

        if not math.isfinite(margin) or not 0 <= margin <= 1:
            raise ValueError("Invalid AP indifference margin")

        eligible = [
            candidate for candidate in feasible_front
            if best_ap - candidate["ap"] <= margin
        ]

        eligible.sort(
            key=lambda c: (
                c["p95_ns"],
                c["distribution_bytes"],
                c["peak_rss_bytes"],
                -c["f1"],
                c["experiment_id"],
            )
        )

    return {
        "status": "provisional_analysis_only",
        "policy_status": policy["status"],
        "split": "primary_validation",
        "test_used": False,
        "winner": eligible[0]["experiment_id"] if eligible else None,
        "all_pareto_front": [c["experiment_id"] for c in all_front],
        "feasible_pareto_front": [c["experiment_id"] for c in feasible_front],
        "eligible_ranked": [c["experiment_id"] for c in eligible],
        "exclusions": exclusions,
        "selection_frozen": False,
        "test_access_authorized": False,
    }
