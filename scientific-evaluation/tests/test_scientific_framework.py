import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from metrics import evaluate
from bootstrap import paired_bootstrap, group_weights
from resources import latency_summary, rss_summary
from pareto import dominates, pareto_front
from selection import select
from protocol import (
    validate_request,
    validate_response,
    encode_record,
    decode_record,
)
from orchestrator import (
    campaign_plan,
    run_synthetic,
    persist_synthetic,
)


ROOT = Path(__file__).resolve().parents[1]


def policy():
    value = json.loads(
        (ROOT / "config/benchmark_policy.json").read_text()
    )

    value["models"] = ["E01", "E02", "E03"]

    return value


def candidate(model, ap=0.95, latency=1000000):
    return {
        "experiment_id": model,
        "split": "primary_validation",
        "ap": ap,
        "f1": 0.90,
        "recall": 0.90,
        "coverage": 1.0,
        "model_package_bytes": 1000,
        "distribution_bytes": 1000000,
        "p95_ns": latency,
        "peak_rss_bytes": 10000000,
        "native_parity": True,
        "offline_runtime": True,
    }


def test_perfect_predictions():
    result = evaluate([0, 0, 1, 1], [0, 0, 1, 1], 0.5)

    for metric in (
        "ap", "roc_auc", "precision", "recall", "specificity",
        "f1", "accuracy", "balanced_accuracy", "coverage"
    ):
        assert result[metric] == 1

    assert result["brier"] == 0
    assert result["tp"] == 2
    assert result["tn"] == 2
    assert result["fp"] == 0
    assert result["fn"] == 0


def test_threshold_inclusive():
    result = evaluate([0, 1], [0.49, 0.5], 0.5)
    assert result["accuracy"] == 1


def test_tied_scores():
    result = evaluate([0, 1, 0, 1], [0.5] * 4, 0.5)
    assert result["ap"] == pytest.approx(0.5)
    assert result["roc_auc"] == pytest.approx(0.5)


def test_failed_predictions_are_counted():
    result = evaluate([0, 1, 1, 0], [0.1, 0.9, np.nan, 0.1], 0.5)

    assert result["coverage"] == 0.75
    assert result["requested"] == 4
    assert result["successful"] == 3
    assert result["failed"] == 1


def test_all_predictions_failed():
    result = evaluate([0, 1], [np.nan, np.nan], 0.5)

    assert result["coverage"] == 0
    assert result["ap"] is None
    assert result["f1"] is None


def test_single_class():
    result = evaluate([0, 0], [0.2, 0.3], 0.5)

    assert result["ap"] is None
    assert result["roc_auc"] is None
    assert result["recall"] is None
    assert result["precision"] is None
    assert result["specificity"] == 1


@pytest.mark.parametrize(
    "labels,scores,threshold",
    [
        ([0, 2], [0.1, 0.9], 0.5),
        ([0, 1], [0.1], 0.5),
        ([0, 1], [-0.1, 0.9], 0.5),
        ([0, 1], [0.1, 1.1], 0.5),
        ([0, 1], [0.1, np.inf], 0.5),
        ([0, 1], [0.1, 0.9], np.nan),
        ([0, 1], [0.1, 0.9], 1.1),
    ],
)
def test_invalid_predictions(labels, scores, threshold):
    with pytest.raises(ValueError):
        evaluate(labels, scores, threshold)


def test_invalid_weights():
    with pytest.raises(ValueError):
        evaluate([0, 1], [0.1, 0.9], 0.5, [1, -1])


def test_weighted_metrics():
    result = evaluate([0, 1], [0.9, 0.9], 0.5, [3, 1])

    assert result["precision"] == 0.25
    assert result["recall"] == 1


def test_bootstrap_reproducible_and_paired():
    y = np.array([0, 1, 0, 1, 0, 1])
    s = np.array([0.1, 0.8, 0.3, 0.9, 0.2, 0.7])

    inputs = (
        y,
        {"E01": s, "E02": s.copy()},
        {"E01": 0.5, "E02": 0.5},
        [1, 1, 2, 2, 3, 3],
        [2, 3, 3, 1, 1, 2],
    )

    first = paired_bootstrap(*inputs, replicates=100)
    second = paired_bootstrap(*inputs, replicates=100)

    assert first == second
    assert first["valid_replicates"] > 0

    for metric in ("ap", "f1"):
        interval = first["paired_differences"]["E01-E02"][metric]

        assert interval["lower"] == 0
        assert interval["upper"] == 0

    assert first["valid_replicates"] + first["discarded_replicates"] == 100


def test_group_multiplicity_product():
    rng = np.random.default_rng(42)

    a = np.array([0, 1, 0, 1])
    b = np.array([0, 1, 1, 0])

    weights = group_weights(rng, 2, a, b)

    assert weights[2] == weights[3]
    assert weights[2] ** 2 == weights[0] * weights[1]


def test_bootstrap_rejects_incomplete_predictions():
    with pytest.raises(ValueError):
        paired_bootstrap(
            [0, 1],
            {"E01": [0.1, np.nan]},
            {"E01": 0.5},
            [1, 2],
            [2, 1],
            replicates=10,
        )


def test_latency_summary():
    result = latency_summary([100, 200, 300, 400, 500])
    assert result["median_ns"] == 300
    assert result["p95_ns"] == pytest.approx(480)
    assert result["p99_ns"] == pytest.approx(496)


def test_empty_resources():
    assert latency_summary([])["p95_ns"] is None
    assert rss_summary([])["maximum_peak_rss_bytes"] is None


def test_invalid_resources():
    with pytest.raises(ValueError):
        latency_summary([1, -1])

    with pytest.raises(ValueError):
        rss_summary([0])


def test_rss_summary():
    result = rss_summary([100, 200, 300])
    assert result["maximum_peak_rss_bytes"] == 300
    assert result["median_peak_rss_bytes"] == 200


def test_pareto_dominance():
    a = candidate("E01", 0.95, 100)
    b = candidate("E02", 0.94, 200)

    assert dominates(a, b)
    assert not dominates(b, a)

    assert pareto_front([a, b]) == [a]


def test_pareto_tradeoff():
    a = candidate("E01", 0.95, 200)
    b = candidate("E02", 0.94, 100)

    assert len(pareto_front([a, b])) == 2


def test_pareto_exact_ties():
    a = candidate("E01")
    b = candidate("E02")

    assert not dominates(a, b)
    assert len(pareto_front([a, b])) == 2


def test_pareto_duplicate_rejected():
    with pytest.raises(ValueError):
        pareto_front([candidate("E01"), candidate("E01")])


def test_selection_tradeoff():
    a = candidate("E01", 0.950, 2000000)
    b = candidate("E02", 0.945, 1000000)
    c = candidate("E03", 0.920, 100000)

    result = select([a, b, c], policy())

    assert result["winner"] == "E02"
    assert result["selection_frozen"] is False
    assert result["test_access_authorized"] is False


def test_selection_infeasible():
    candidates = [
        candidate("E01"), candidate("E02"), candidate("E03")
    ]

    for item in candidates:
        item["coverage"] = 0.99

    result = select(candidates, policy())

    assert result["winner"] is None
    assert result["feasible_pareto_front"] == []


def test_missing_measurement_excluded():
    a = candidate("E01")
    b = candidate("E02")
    c = candidate("E03")

    a["peak_rss_bytes"] = None

    result = select([a, b, c], policy())

    assert result["winner"] == "E02"
    assert "incomplete_objectives" in result["exclusions"]["E01"]


def test_incomplete_candidate_population():
    with pytest.raises(ValueError):
        select([candidate("E01")], policy())


def test_selection_rejects_test():
    a = candidate("E01")
    a["split"] = "primary_test"

    with pytest.raises(ValueError):
        select(
            [a, candidate("E02"), candidate("E03")],
            policy(),
        )


def fixture_request():
    return {
        "schema_version": 1,
        "pair_hash": "a" * 64,
        "split": "primary_validation",
        "run_id": "r01",
        "code1": "x = 1",
        "code2": "y = 1",
    }


def fixture_response(request, model="E01", threshold=0.5):
    return {
        "schema_version": 1,
        "experiment_id": model,
        "pair_hash": request["pair_hash"],
        "run_id": request["run_id"],
        "status": "ok",
        "logit": 0.0,
        "score": 0.5,
        "threshold": threshold,
        "y_pred": int(0.5 >= threshold),
        "error_code": None,
        "timings_ns": {
            "validate": 1,
            "represent": 2,
            "infer": 3,
            "total": 6,
        },
    }


def test_ndjson_roundtrip():
    request = fixture_request()

    assert decode_record(encode_record(request)) == request
    assert validate_request(request) == request

    response = fixture_response(request)

    assert validate_response(
        response, request, "E01", 0.5
    ) == response


def test_request_rejects_test():
    request = fixture_request()
    request["split"] = "primary_test"

    with pytest.raises(ValueError):
        validate_request(request)


def test_request_rejects_label_leakage():
    request = fixture_request()
    request["y_true"] = 1

    with pytest.raises(ValueError):
        validate_request(request)


def test_duplicate_json_keys():
    with pytest.raises(ValueError):
        decode_record(b'{"a":1,"a":2}\n')


def test_nonfinite_json():
    with pytest.raises(ValueError):
        decode_record(b'{"score":NaN}\n')


@pytest.mark.parametrize(
    "field,value",
    [
        ("pair_hash", "b" * 64),
        ("run_id", "r99"),
        ("experiment_id", "E02"),
        ("score", 1.1),
        ("logit", float("inf")),
        ("y_pred", 0),
        ("threshold", 0.6),
        ("error_code", "UNEXPECTED_ERROR"),
        ("timings_ns", {"total": -1}),
    ],
)
def test_invalid_response(field, value):
    request = fixture_request()
    response = fixture_response(request)
    response[field] = value

    with pytest.raises(ValueError):
        validate_response(response, request, "E01", 0.5)


def test_campaign_reproducible():
    pairs = ["a" * 64, "b" * 64, "c" * 64]
    models = ["E01", "E02", "E03"]

    first = list(campaign_plan(pairs, models, 3))
    second = list(campaign_plan(pairs, models, 3))

    assert first == second
    assert len(first) == 9

    for item in first:
        assert set(item["pair_hashes"]) == set(pairs)


def test_campaign_duplicate_rejected():
    with pytest.raises(ValueError):
        list(campaign_plan(["a", "a"], ["E01"]))


def synthetic_adapter(model, threshold, payload):
    request = decode_record(payload)

    return encode_record(
        fixture_response(request, model, threshold)
    )


def synthetic_rows():
    return [
        {
            "pair_hash": hashlib.sha256(str(i).encode()).hexdigest(),
            "code1": f"x = {i}",
            "code2": f"y = {i}",
            "y_true": i % 2,
            "synthetic": True,
        }
        for i in range(20)
    ]


def test_synthetic_campaign_and_persistence(tmp_path):
    models = {f"E{i:02d}": 0.5 for i in range(1, 11)}

    predictions, timings = run_synthetic(
        synthetic_rows(), models, synthetic_adapter
    )

    assert len(predictions) == 600
    assert len(timings) == 2400

    output = tmp_path / "synthetic"

    persist_synthetic(output, predictions, timings)

    assert pq.read_table(
        output / "predictions.synthetic.parquet"
    ).num_rows == 600

    assert pq.read_table(
        output / "benchmarks.synthetic.parquet"
    ).num_rows == 2400


def test_campaign_rejects_nonsynthetic_data():
    rows = synthetic_rows()
    rows[0]["synthetic"] = False

    with pytest.raises(ValueError):
        run_synthetic(rows, {"E01": 0.5}, synthetic_adapter)


def test_campaign_preserves_errors():
    def failing_adapter(model, threshold, payload):
        request = decode_record(payload)
        response = fixture_response(request, model, threshold)

        response.update(
            status="error",
            error_code="SYNTHETIC_FAILURE",
            logit=None,
            score=None,
            threshold=None,
            y_pred=None,
            timings_ns={"total": 5},
        )

        return encode_record(response)

    predictions, timings = run_synthetic(
        synthetic_rows(),
        {"E01": 0.5},
        failing_adapter,
    )

    assert len(predictions) == 60
    assert len(timings) == 60
    assert all(p["status"] == "error" for p in predictions)
    assert all(p["score"] is None for p in predictions)
