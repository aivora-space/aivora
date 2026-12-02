"""Predefined scientific segmentation without threshold optimization."""

import math

import numpy as np

from metrics import evaluate


def segment_labels(tokens_a, tokens_b, lexical_score, policy):
    if type(tokens_a) is not int or type(tokens_b) is not int:
        raise ValueError("Invalid token count type")

    if min(tokens_a, tokens_b) < 0:
        raise ValueError("Invalid token count")

    if not math.isfinite(lexical_score) or not 0 <= lexical_score <= 1:
        raise ValueError("Invalid lexical similarity")

    length = max(tokens_a, tokens_b)
    limits = policy["length_tokens"]

    if length <= limits["short_max"]:
        length_group = "short"
    elif length <= limits["medium_max"]:
        length_group = "medium"
    elif length <= limits["long_max"]:
        length_group = "long"
    else:
        length_group = "very_long"

    lexical = policy["lexical_similarity"]

    if lexical_score < lexical["low_upper"]:
        similarity_group = "low"
    elif lexical_score < lexical["medium_upper"]:
        similarity_group = "medium"
    else:
        similarity_group = "high"

    truncated = (
        length > policy["truncation"]["maximum_retained_tokens"]
    )

    return {
        "length": length_group,
        "lexical_similarity": similarity_group,
        "truncation": "truncated" if truncated else "not_truncated",
    }


def evaluate_segments(labels, scores, threshold, metadata, policy):
    if len(labels) != len(scores) or len(labels) != len(metadata):
        raise ValueError("Segment population mismatch")

    y = np.asarray(labels)
    s = np.asarray(scores, dtype=np.float64)

    groups = {
        "length": {},
        "lexical_similarity": {},
        "truncation": {},
    }

    for index, row in enumerate(metadata):
        assignment = segment_labels(
            row["code1_tokens"],
            row["code2_tokens"],
            row["F01"],
            policy,
        )

        for dimension, category in assignment.items():
            groups[dimension].setdefault(category, []).append(index)

    output = {}

    for dimension, categories in groups.items():
        output[dimension] = {}

        for category, indices in sorted(categories.items()):
            indices = np.asarray(indices, dtype=np.int64)

            result = evaluate(
                y[indices],
                s[indices],
                threshold,
            )

            result["population"] = int(len(indices))
            result["positive_pairs"] = int((y[indices] == 1).sum())
            result["negative_pairs"] = int((y[indices] == 0).sum())

            output[dimension][category] = result

    return output
