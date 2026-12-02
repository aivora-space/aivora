"""Paired group bootstrap for binary similarity models."""

from itertools import combinations

import numpy as np
from sklearn.metrics import average_precision_score


def group_indices(group_a, group_b):
    a = np.asarray(group_a)
    b = np.asarray(group_b)

    if a.ndim != 1 or a.shape != b.shape or not len(a):
        raise ValueError("Invalid group dimensions")

    if a.dtype.kind not in "iu" or b.dtype.kind not in "iu":
        raise ValueError("Group identifiers must be integers")

    groups, inverse = np.unique(
        np.concatenate([a, b]),
        return_inverse=True,
    )

    return groups, inverse[:len(a)], inverse[len(a):]


def group_weights(rng, group_count, index_a, index_b):
    counts = np.bincount(
        rng.integers(0, group_count, size=group_count),
        minlength=group_count,
    )

    return counts[index_a] * counts[index_b]


def interval(values, confidence=0.95):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]

    if not len(values):
        return {"lower": None, "upper": None, "valid": 0}

    alpha = (1 - confidence) / 2

    lower, upper = np.quantile(values, [alpha, 1-alpha])

    return {
        "lower": float(lower),
        "upper": float(upper),
        "valid": int(len(values)),
    }


def paired_bootstrap(
    y_true,
    scores,
    thresholds,
    group_a,
    group_b,
    replicates=2000,
    seed=2026,
):
    y = np.asarray(y_true)

    if y.ndim != 1 or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid labels")

    if type(replicates) is not int or replicates <= 0:
        raise ValueError("Invalid replicate count")

    groups, ia, ib = group_indices(group_a, group_b)

    if len(ia) != len(y) or len(groups) < 2:
        raise ValueError("Invalid group population")

    models = sorted(scores)

    if not models or set(models) != set(thresholds):
        raise ValueError("Model identity mismatch")

    arrays = {}
    predictions = {}

    for model in models:
        s = np.asarray(scores[model], dtype=np.float64)
        threshold = thresholds[model]

        if s.shape != y.shape or not np.isfinite(s).all():
            raise ValueError("Bootstrap requires complete predictions")

        if ((s < 0) | (s > 1)).any():
            raise ValueError("Invalid scores")

        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Invalid threshold")

        arrays[model] = s
        predictions[model] = s >= threshold

    positive = y == 1
    negative = ~positive

    rng = np.random.default_rng(seed)

    samples = {
        m: {
            "ap": np.full(replicates, np.nan),
            "f1": np.full(replicates, np.nan),
        }
        for m in models
    }

    discarded = 0

    for index in range(replicates):
        w = group_weights(rng, len(groups), ia, ib)
        active = w > 0

        if not (positive & active).any() or not (negative & active).any():
            discarded += 1
            continue

        for model in models:
            pred = predictions[model]

            tp = w[positive & pred].sum()
            fp = w[negative & pred].sum()
            fn = w[positive & ~pred].sum()

            samples[model]["ap"][index] = average_precision_score(
                y[active],
                arrays[model][active],
                sample_weight=w[active],
            )

            samples[model]["f1"][index] = (
                2 * tp / (2 * tp + fp + fn)
            )

    individual = {
        model: {
            metric: interval(values)
            for metric, values in measures.items()
        }
        for model, measures in samples.items()
    }

    paired = {}

    for a, b in combinations(models, 2):
        paired[f"{a}-{b}"] = {
            metric: interval(samples[a][metric] - samples[b][metric])
            for metric in ("ap", "f1")
        }

    return {
        "method": "group_multiplicity_product",
        "seed": seed,
        "replicates": replicates,
        "groups": int(len(groups)),
        "discarded_replicates": discarded,
        "valid_replicates": replicates - discarded,
        "confidence": 0.95,
        "individual": individual,
        "paired_differences": paired,
    }
