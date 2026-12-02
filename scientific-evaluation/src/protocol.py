"""Provisional version-one NDJSON validation contract."""

import json
import math
import re


MODELS = {f"E{i:02d}" for i in range(1, 11)}
STAGES = {"validate", "represent", "infer", "total"}

REQUEST_FIELDS = {
    "schema_version", "pair_hash", "split",
    "run_id", "code1", "code2",
}

RESPONSE_FIELDS = {
    "schema_version", "experiment_id", "pair_hash",
    "run_id", "status", "logit", "score",
    "threshold", "y_pred", "error_code", "timings_ns",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    result = {}

    for key, value in pairs:
        require(key not in result, "Duplicate JSON field")
        result[key] = value

    return result


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def encode_record(record):
    return (
        json.dumps(
            record,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8") + b"\n"
    )


def decode_record(payload):
    require(isinstance(payload, bytes), "Expected bytes")
    require(len(payload) <= 1024 * 1024, "Record exceeds size limit")
    require(payload.endswith(b"\n"), "Missing NDJSON delimiter")
    require(payload.count(b"\n") == 1, "Unexpected record framing")

    return json.loads(
        payload.decode("utf-8"),
        object_pairs_hook=unique_object,
        parse_constant=reject_constant,
    )


def validate_request(request):
    require(type(request) is dict, "Invalid request")
    require(set(request) == REQUEST_FIELDS, "Request schema mismatch")
    require(type(request["schema_version"]) is int, "Invalid schema type")
    require(request["schema_version"] == 1, "Unsupported schema version")
    require(request["split"] == "primary_validation", "Forbidden partition")

    require(
        type(request["pair_hash"]) is str
        and re.fullmatch(r"[0-9a-f]{64}", request["pair_hash"]) is not None,
        "Invalid pair identity",
    )

    require(
        type(request["run_id"]) is str
        and re.fullmatch(r"r[0-9]{2}", request["run_id"]) is not None,
        "Invalid run identity",
    )

    for field in ("code1", "code2"):
        value = request[field]

        require(type(value) is str, "Source must be text")
        require(
            0 < len(value.encode("utf-8")) <= 65536,
            "Source exceeds canonical limits",
        )

    require(len(encode_record(request)) <= 1024 * 1024, "Oversized request")

    return request


def validate_response(response, request, experiment_id, threshold):
    require(type(response) is dict, "Invalid response")
    require(set(response) == RESPONSE_FIELDS, "Response schema mismatch")

    require(
        type(response["schema_version"]) is int
        and response["schema_version"] == 1,
        "Invalid response version",
    )

    require(experiment_id in MODELS, "Unknown experiment")
    require(response["experiment_id"] == experiment_id, "Experiment mismatch")

    for field in ("pair_hash", "run_id"):
        require(response[field] == request[field], "Response correlation mismatch")

    status = response["status"]

    require(status in ("ok", "error"), "Invalid response status")

    timings = response["timings_ns"]

    require(type(timings) is dict, "Invalid timings")

    if status == "ok":
        require(set(timings) == STAGES, "Incomplete stage timings")

        for field in ("logit", "score", "threshold"):
            value = response[field]

            require(
                type(value) in (int, float)
                and math.isfinite(value),
                "Nonfinite prediction",
            )

        require(0 <= response["score"] <= 1, "Invalid score")
        require(0 <= response["threshold"] <= 1, "Invalid threshold")
        require(response["threshold"] == threshold, "Threshold mismatch")
        require(type(response["y_pred"]) is int, "Invalid label type")

        require(
            response["y_pred"] == int(response["score"] >= threshold),
            "Invalid decision semantics",
        )

        require(response["error_code"] is None, "Unexpected error code")

    else:
        require("total" in timings, "Missing total timing")
        require(set(timings) <= STAGES, "Unknown timing stage")

        require(
            type(response["error_code"]) is str
            and bool(response["error_code"]),
            "Missing error code",
        )

        require(
            all(response[k] is None for k in (
                "logit", "score", "threshold", "y_pred"
            )),
            "Error response contains prediction",
        )

    for value in timings.values():
        require(type(value) is int and value >= 0, "Invalid stage duration")

    require(
        timings["total"] >= sum(
            value for name, value in timings.items()
            if name != "total"
        ),
        "Inconsistent stage timings",
    )

    return response
