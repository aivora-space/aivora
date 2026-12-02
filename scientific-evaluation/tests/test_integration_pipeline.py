import hashlib
import json
import sys
from pathlib import Path

import pytest

from analysis_pipeline import analyze
from collectors import (
    reconcile_predictions,
    validate_timing_population,
)
from orchestrator import run_synthetic
from protocol import decode_record, encode_record
from segments import segment_labels
from transport import (
    NativeTransport,
    TransportError,
    WatchdogTimeout,
)


ROOT = Path(__file__).resolve().parents[1]


def segmentation_policy():
    return json.loads(
        (ROOT / "config/segmentation_policy.json").read_text()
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


def fixture_response(request, model, threshold):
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


def test_persistent_subprocess():
    code = """
import json
import sys
for line in sys.stdin:
    request = json.loads(line)
    response = {
        "schema_version": 1,
        "experiment_id": "E01",
        "pair_hash": request["pair_hash"],
        "run_id": request["run_id"],
        "status": "ok",
        "logit": 0.0,
        "score": 0.5,
        "threshold": 0.5,
        "y_pred": 1,
        "error_code": None,
        "timings_ns": {
            "validate": 1,
            "represent": 2,
            "infer": 3,
            "total": 6
        }
    }
    print(json.dumps(response), flush=True)
"""

    with NativeTransport(
        [sys.executable, "-u", "-c", code],
        timeout=2,
    ) as client:
        for _ in range(3):
            response = client.request(
                "E01", 0.5, fixture_request()
            )

            assert response["score"] == 0.5
            assert response["y_pred"] == 1

        assert client.requests == 3


def test_watchdog():
    code = "import time; time.sleep(10)"

    with NativeTransport(
        [sys.executable, "-u", "-c", code],
        timeout=0.15,
    ) as client:
        with pytest.raises(WatchdogTimeout):
            client.exchange(b"{}\n")

        assert client.process is None


def test_unexpected_eof():
    with NativeTransport(
        [sys.executable, "-c", "pass"],
        timeout=2,
    ) as client:
        with pytest.raises((TransportError, OSError)):
            client.exchange(b"{}\n")


def test_oversized_response():
    code = "import sys; sys.stdin.readline(); print('a' * 4096)"

    with NativeTransport(
        [sys.executable, "-u", "-c", code],
        timeout=2,
        max_bytes=512,
    ) as client:
        with pytest.raises(TransportError):
            client.exchange(b"{}\n")


def test_invalid_json_response():
    code = "import sys; sys.stdin.readline(); print('invalid', flush=True)"

    with NativeTransport(
        [sys.executable, "-u", "-c", code],
        timeout=2,
    ) as client:
        with pytest.raises(ValueError):
            client.request("E01", 0.5, fixture_request())

        assert client.process is None


def synthetic_population():
    sources = []
    metadata = []

    for i in range(24):
        pair = hashlib.sha256(str(i).encode()).hexdigest()

        sources.append({
            "pair_hash": pair,
            "code1": f"x = {i}",
            "code2": f"y = {i}",
            "y_true": i % 2,
            "synthetic": True,
        })

        metadata.append({
            "pair_hash": pair,
            "split": "primary_validation",
            "y_true": i % 2,
            "code1_group": i % 4,
            "code2_group": (i + 1) % 4,
            "code1_tokens": 10 + i * 50,
            "code2_tokens": 20 + i * 30,
            "F01": i / 24,
        })

    return sources, metadata


def adapter(model, threshold, payload):
    request = decode_record(payload)

    return encode_record(
        fixture_response(request, model, threshold)
    )


def campaign():
    sources, metadata = synthetic_population()

    thresholds = {
        "E01": 0.5,
        "E02": 0.5,
    }

    predictions, timings = run_synthetic(
        sources, thresholds, adapter
    )

    labels = {
        row["pair_hash"]: row["y_true"]
        for row in metadata
    }

    return predictions, timings, metadata, labels, thresholds


def test_repeated_predictions():
    predictions, _, _, labels, thresholds = campaign()

    result = reconcile_predictions(
        predictions, labels, thresholds
    )

    assert len(predictions) == 144
    assert len(result) == 48
    assert all(row["status"] == "ok" for row in result)


def test_missing_prediction():
    predictions, _, _, labels, thresholds = campaign()

    with pytest.raises(ValueError):
        reconcile_predictions(
            predictions[:-1], labels, thresholds
        )


def test_duplicate_prediction():
    predictions, _, _, labels, thresholds = campaign()

    with pytest.raises(ValueError):
        reconcile_predictions(
            predictions + [predictions[0]],
            labels,
            thresholds,
        )


def test_nondeterministic_prediction():
    predictions, _, _, labels, thresholds = campaign()

    predictions[0]["score"] = 0.6

    result = reconcile_predictions(
        predictions, labels, thresholds
    )

    failures = [
        row for row in result if row["status"] == "error"
    ]

    assert len(failures) == 1

    assert failures[0]["error_code"] == (
        "NONDETERMINISTIC_PREDICTION"
    )


def test_failed_repetition():
    predictions, _, _, labels, thresholds = campaign()

    predictions[0].update(
        status="error",
        error_code="SYNTHETIC_FAILURE",
        score=None,
        logit=None,
        y_pred=None,
    )

    result = reconcile_predictions(
        predictions, labels, thresholds
    )

    failures = [
        row for row in result if row["status"] == "error"
    ]

    assert len(failures) == 1
    assert failures[0]["successful_repetitions"] == 2
    assert failures[0]["score"] is None


def test_timing_population():
    predictions, timings, _, _, _ = campaign()

    assert validate_timing_population(predictions, timings)


def test_missing_timing():
    predictions, timings, _, _, _ = campaign()

    with pytest.raises(ValueError):
        validate_timing_population(predictions, timings[:-1])


def test_duplicate_timing():
    predictions, timings, _, _, _ = campaign()

    with pytest.raises(ValueError):
        validate_timing_population(
            predictions,
            timings + [timings[0]],
        )


@pytest.mark.parametrize(
    "tokens,expected",
    [
        (128, "short"),
        (129, "medium"),
        (512, "medium"),
        (513, "long"),
        (1024, "long"),
        (1025, "very_long"),
    ],
)
def test_segment_boundaries(tokens, expected):
    result = segment_labels(
        tokens, 0, 0.5, segmentation_policy()
    )

    assert result["length"] == expected
    assert result["truncation"] == (
        "truncated" if tokens > 1024 else "not_truncated"
    )


def test_complete_analysis_pipeline():
    predictions, timings, metadata, _, thresholds = campaign()

    assert validate_timing_population(predictions, timings)

    report, reconciled = analyze(
        predictions,
        metadata,
        thresholds,
        segmentation_policy(),
        replicates=100,
    )

    assert report["rows"] == 24
    assert len(reconciled) == 48
    assert report["test_used"] is False
    assert report["selection_frozen"] is False

    for result in report["models"].values():
        assert result["metrics"]["coverage"] == 1
        assert result["metrics"]["ap"] == pytest.approx(0.5)

    assert report["bootstrap"]["valid_replicates"] > 0

    difference = report["bootstrap"]["paired_differences"]["E01-E02"]["ap"]

    assert difference["lower"] == 0
    assert difference["upper"] == 0


def test_pipeline_rejects_test():
    predictions, _, metadata, _, thresholds = campaign()

    metadata[0]["split"] = "primary_test"

    with pytest.raises(ValueError):
        analyze(
            predictions,
            metadata,
            thresholds,
            segmentation_policy(),
            replicates=10,
        )
