"""Integrate predictive analysis on aligned validation identities."""

import numpy as np

from bootstrap import paired_bootstrap
from collectors import reconcile_predictions
from metrics import evaluate
from segments import evaluate_segments


def analyze(
    records,
    metadata,
    thresholds,
    segmentation_policy,
    repetitions=3,
    replicates=2000,
    seed=2026,
):
    rows = list(metadata)

    by_hash = {
        row["pair_hash"]: row for row in rows
    }

    if not rows or len(by_hash) != len(rows):
        raise ValueError("Invalid metadata population")

    if any(row.get("split") != "primary_validation" for row in rows):
        raise ValueError("Forbidden analysis partition")

    if any(row["y_true"] not in (0, 1) for row in rows):
        raise ValueError("Invalid reference label")

    identities = sorted(by_hash)

    ordered = [
        by_hash[pair] for pair in identities
    ]

    labels = {
        pair: by_hash[pair]["y_true"]
        for pair in identities
    }

    predictions = reconcile_predictions(
        records,
        labels,
        thresholds,
        repetitions,
    )

    prediction_map = {
        (row["experiment_id"], row["pair_hash"]): row
        for row in predictions
    }

    y = np.asarray(
        [labels[pair] for pair in identities],
        dtype=np.uint8,
    )

    group_a = [
        row["code1_group"] for row in ordered
    ]

    group_b = [
        row["code2_group"] for row in ordered
    ]

    report = {
        "schema_version": 1,
        "status": "analysis_only",
        "split": "primary_validation",
        "test_used": False,
        "selection_frozen": False,
        "rows": len(identities),
        "models": {},
    }

    bootstrap_scores = {}
    bootstrap_thresholds = {}

    for model, threshold in sorted(thresholds.items()):
        model_predictions = [
            prediction_map[(model, pair)]
            for pair in identities
        ]

        scores = np.asarray(
            [
                row["score"]
                if row["status"] == "ok"
                else np.nan
                for row in model_predictions
            ],
            dtype=np.float64,
        )

        measures = evaluate(
            y,
            scores,
            threshold,
        )

        report["models"][model] = {
            "metrics": measures,
            "segments": evaluate_segments(
                y,
                scores,
                threshold,
                ordered,
                segmentation_policy,
            ),
        }

        if measures["coverage"] == 1.0:
            bootstrap_scores[model] = scores
            bootstrap_thresholds[model] = threshold

    if bootstrap_scores:
        report["bootstrap"] = paired_bootstrap(
            y,
            bootstrap_scores,
            bootstrap_thresholds,
            group_a,
            group_b,
            replicates=replicates,
            seed=seed,
        )
    else:
        report["bootstrap"] = None

    report["bootstrap_excluded_models"] = sorted(
        set(thresholds) - set(bootstrap_scores)
    )

    return report, predictions
