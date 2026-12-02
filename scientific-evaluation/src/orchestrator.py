"""Synthetic-only campaign orchestration and strict prediction collection."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from protocol import (
    validate_request,
    validate_response,
    encode_record,
    decode_record,
)


def campaign_plan(pair_hashes, models, repetitions=3, seed=2026):
    pairs = sorted(pair_hashes)
    models = sorted(models)

    if not pairs or len(pairs) != len(set(pairs)):
        raise ValueError("Invalid pair population")

    if not models or len(models) != len(set(models)):
        raise ValueError("Invalid model population")

    if type(repetitions) is not int or not 1 <= repetitions <= 99:
        raise ValueError("Invalid repetition count")

    rng = np.random.default_rng(seed)
    initial = list(rng.permutation(models))

    for index in range(repetitions):
        order = list(rng.permutation(pairs))
        rotation = index % len(initial)

        model_order = initial[rotation:] + initial[:rotation]

        for model in model_order:
            yield {
                "experiment_id": str(model),
                "run_id": f"r{index + 1:02d}",
                "pair_hashes": [str(value) for value in order],
            }


def run_synthetic(rows, thresholds, adapter, repetitions=3, seed=2026):
    rows = list(rows)
    by_hash = {row["pair_hash"]: row for row in rows}

    if len(by_hash) != len(rows):
        raise ValueError("Duplicate source identity")

    if any(row.get("synthetic") is not True for row in rows):
        raise ValueError("Only synthetic fixtures are accepted")

    if any(row["y_true"] not in (0, 1) for row in rows):
        raise ValueError("Invalid labels")

    predictions = []
    timings = []
    seen = set()

    for block in campaign_plan(
        by_hash, thresholds, repetitions, seed
    ):
        model = block["experiment_id"]
        run = block["run_id"]
        threshold = thresholds[model]

        for pair_hash in block["pair_hashes"]:
            row = by_hash[pair_hash]

            request = validate_request({
                "schema_version": 1,
                "pair_hash": pair_hash,
                "split": "primary_validation",
                "run_id": run,
                "code1": row["code1"],
                "code2": row["code2"],
            })

            response = decode_record(
                adapter(
                    model,
                    threshold,
                    encode_record(request),
                )
            )

            validate_response(response, request, model, threshold)

            key = (model, run, pair_hash)

            if key in seen:
                raise ValueError("Duplicate prediction")

            seen.add(key)

            predictions.append({
                "experiment_id": model,
                "split": request["split"],
                "run_id": run,
                "pair_hash": pair_hash,
                "y_true": int(row["y_true"]),
                "status": response["status"],
                "error_code": response["error_code"],
                "logit": response["logit"],
                "score": response["score"],
                "threshold": threshold,
                "y_pred": response["y_pred"],
                "synthetic": True,
            })

            for stage, elapsed in sorted(response["timings_ns"].items()):
                timings.append({
                    "experiment_id": model,
                    "split": request["split"],
                    "run_id": run,
                    "pair_hash": pair_hash,
                    "stage": stage,
                    "elapsed_ns": elapsed,
                    "status": response["status"],
                    "error_code": response["error_code"],
                    "synthetic": True,
                })

    expected = len(rows) * len(thresholds) * repetitions

    if len(predictions) != expected:
        raise ValueError("Incomplete campaign")

    return predictions, timings


def persist_synthetic(output, predictions, timings):
    output = Path(output)

    output.mkdir(parents=True, exist_ok=False)

    if not predictions or not timings:
        raise ValueError("Empty campaign")

    if any(
        row.get("synthetic") is not True
        for row in predictions + timings
    ):
        raise ValueError("Non-synthetic record")

    prediction_schema = pa.schema([
        ("experiment_id", pa.string()),
        ("split", pa.string()),
        ("run_id", pa.string()),
        ("pair_hash", pa.string()),
        ("y_true", pa.uint8()),
        ("status", pa.string()),
        ("error_code", pa.string()),
        ("logit", pa.float64()),
        ("score", pa.float64()),
        ("threshold", pa.float64()),
        ("y_pred", pa.uint8()),
        ("synthetic", pa.bool_()),
    ])

    benchmark_schema = pa.schema([
        ("experiment_id", pa.string()),
        ("split", pa.string()),
        ("run_id", pa.string()),
        ("pair_hash", pa.string()),
        ("stage", pa.string()),
        ("elapsed_ns", pa.int64()),
        ("status", pa.string()),
        ("error_code", pa.string()),
        ("synthetic", pa.bool_()),
    ])

    pq.write_table(
        pa.Table.from_pylist(predictions, schema=prediction_schema),
        output / "predictions.synthetic.parquet",
    )

    pq.write_table(
        pa.Table.from_pylist(timings, schema=benchmark_schema),
        output / "benchmarks.synthetic.parquet",
    )
