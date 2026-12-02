"""Strict repeated-prediction reconciliation and timing validation."""

import math
from collections import defaultdict


def reconcile_predictions(
    records,
    pair_labels,
    thresholds,
    repetitions=3,
):
    if type(repetitions) is not int or not 1 <= repetitions <= 99:
        raise ValueError("Invalid repetition count")

    if not pair_labels or not thresholds:
        raise ValueError("Empty experimental population")

    runs = {f"r{i:02d}" for i in range(1, repetitions + 1)}

    expected = {
        (model, run, pair)
        for model in thresholds
        for run in runs
        for pair in pair_labels
    }

    seen = set()
    grouped = defaultdict(list)

    for row in records:
        model = row["experiment_id"]
        pair = row["pair_hash"]
        run = row["run_id"]

        key = (model, run, pair)

        if key not in expected or key in seen:
            raise ValueError("Unexpected or duplicate prediction")

        seen.add(key)

        if row["split"] != "primary_validation":
            raise ValueError("Forbidden prediction partition")

        if row["y_true"] != pair_labels[pair]:
            raise ValueError("Label identity mismatch")

        if row["threshold"] != thresholds[model]:
            raise ValueError("Threshold identity mismatch")

        if row["status"] not in ("ok", "error"):
            raise ValueError("Invalid prediction status")

        if row["status"] == "ok":
            score = row["score"]
            logit = row["logit"]

            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError("Invalid score")

            if type(logit) not in (int, float) or not math.isfinite(logit):
                raise ValueError("Invalid logit")

            if not 0 <= score <= 1:
                raise ValueError("Invalid score domain")

            if type(row["y_pred"]) is not int:
                raise ValueError("Invalid predicted label")

            if row["y_pred"] != int(score >= thresholds[model]):
                raise ValueError("Invalid classification")

            if row["error_code"] is not None:
                raise ValueError("Unexpected error code")

        else:
            if any(row[field] is not None for field in (
                "score", "logit", "y_pred"
            )):
                raise ValueError("Failed prediction contains values")

            if not isinstance(row["error_code"], str) or not row["error_code"]:
                raise ValueError("Missing error code")

        grouped[(model, pair)].append(row)

    if seen != expected:
        raise ValueError("Incomplete prediction population")

    output = []

    for (model, pair), rows in sorted(grouped.items()):
        successful = [
            row for row in rows if row["status"] == "ok"
        ]

        result = {
            "experiment_id": model,
            "split": "primary_validation",
            "pair_hash": pair,
            "y_true": pair_labels[pair],
            "threshold": thresholds[model],
            "repetitions": repetitions,
            "successful_repetitions": len(successful),
            "score": None,
            "logit": None,
            "y_pred": None,
            "status": "error",
            "error_code": None,
        }

        if len(successful) != repetitions:
            result["error_code"] = "INCOMPLETE_REPETITIONS"

        else:
            first = successful[0]

            identical = all(
                row[field] == first[field]
                for row in successful
                for field in ("score", "logit", "y_pred")
            )

            if not identical:
                result["error_code"] = "NONDETERMINISTIC_PREDICTION"

            else:
                result.update(
                    score=first["score"],
                    logit=first["logit"],
                    y_pred=first["y_pred"],
                    status="ok",
                    error_code=None,
                )

        output.append(result)

    return output


def validate_timing_population(predictions, timings):
    prediction_keys = {}

    for row in predictions:
        key = (
            row["experiment_id"],
            row["run_id"],
            row["pair_hash"],
        )

        if key in prediction_keys:
            raise ValueError("Duplicate prediction identity")

        prediction_keys[key] = row

    grouped = defaultdict(dict)

    stages = {"validate", "represent", "infer", "total"}

    for row in timings:
        key = (
            row["experiment_id"],
            row["run_id"],
            row["pair_hash"],
        )

        if key not in prediction_keys:
            raise ValueError("Unexpected timing identity")

        stage = row["stage"]

        if stage not in stages or stage in grouped[key]:
            raise ValueError("Unknown or duplicate timing stage")

        elapsed = row["elapsed_ns"]

        if type(elapsed) is not int or not 0 <= elapsed < 2**63:
            raise ValueError("Invalid timing value")

        original = prediction_keys[key]

        for field in ("status", "error_code", "split"):
            if row[field] != original[field]:
                raise ValueError("Timing metadata mismatch")

        grouped[key][stage] = elapsed

    for key, prediction in prediction_keys.items():
        values = grouped.get(key, {})

        if prediction["status"] == "ok":
            if set(values) != stages:
                raise ValueError("Missing successful timing stage")

        if values:
            if "total" not in values:
                raise ValueError("Missing total timing")

            if values["total"] < sum(
                value for stage, value in values.items()
                if stage != "total"
            ):
                raise ValueError("Invalid stage accounting")

    return True
