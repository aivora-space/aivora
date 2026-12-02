"""Canonical AIVPAR01/AIVRES01 binary transport (no inference)."""
import hashlib
import struct
import subprocess
from pathlib import Path

import numpy as np

REQUEST_MAGIC = b"AIVPAR01"
RESPONSE_MAGIC = b"AIVRES01"
HEADER = struct.Struct("<8sBBHI")
HEADER_BYTES = 16
MAX_ROWS = 10000
MAX_ORIGINAL_TOKENS = 65536
SEQUENCE_LENGTH = 1024
WINDOW_COUNT = 1022
CNN_RECORD_BYTES = 4100
RESPONSE_RECORD_BYTES = 17
RESPONSE_DTYPE = np.dtype([("logit", "<f8"), ("score", "<f8"),
                           ("label", "u1")], align=False)
EXPERIMENTS = {f"E{i:02d}": i for i in range(1, 11)}
REPRESENTATIONS = {m: min((i-1)//3, 3) for m, i in EXPERIMENTS.items()}
FEATURE_COUNTS = {m: 11 if i <= 6 else 22
                  for m, i in EXPERIMENTS.items() if i < 10}


class ProtocolError(RuntimeError):
    """Transport or native process failure."""


def require(condition, message):
    if not condition:
        raise ProtocolError(message)


def make_header(model_id, rows):
    require(model_id in EXPERIMENTS, "Unknown experiment")
    require(isinstance(rows, (int, np.integer)) and
            not isinstance(rows, (bool, np.bool_)), "Invalid row type")
    require(1 <= rows <= MAX_ROWS, "Invalid row count")
    return HEADER.pack(REQUEST_MAGIC, EXPERIMENTS[model_id],
                       REPRESENTATIONS[model_id], 0, rows)


def encode_numerical(model_id, features):
    x = np.asarray(features)
    require(model_id in FEATURE_COUNTS and x.ndim == 2 and
            x.shape[1] == FEATURE_COUNTS[model_id], "Invalid feature shape")
    require(x.dtype.kind == "f" and x.dtype.itemsize == 8, "Expected f64")
    require(np.isfinite(x).all() and ((x >= 0) & (x <= 1)).all(),
            "Invalid feature domain")
    return make_header(model_id, len(x)) + x.astype("<f8", copy=False).tobytes()


def encode_sequences(ids_a, ids_b, mask_a, mask_b,
                     original_count_a, original_count_b):
    a = np.asarray(ids_a)
    require(a.ndim == 2, "Invalid sequence rank")
    rows = len(a)
    header = make_header("E10", rows)
    records = np.empty((rows, CNN_RECORD_BYTES), dtype=np.uint8)
    for values, start in ((original_count_a, 0), (original_count_b, 4)):
        x = np.asarray(values)
        require(x.shape == (rows,) and x.dtype.kind in "iu" and
                ((x >= 0) & (x <= MAX_ORIGINAL_TOKENS)).all(),
                "Invalid original counts")
        records[:, start:start+4] = np.ascontiguousarray(
            x, dtype="<u4").view(np.uint8).reshape(rows, 4)
    for values, start in ((a, 8), (ids_b, 1032)):
        x = np.asarray(values)
        require(x.shape == (rows, 1024) and x.dtype == np.uint8 and
                (x < 128).all(), "Invalid token identifiers")
        records[:, start:start+1024] = x
    for values, start in ((mask_a, 2056), (mask_b, 3078)):
        x = np.asarray(values)
        require(x.shape == (rows, 1022) and x.dtype in (np.bool_, np.uint8)
                and np.isin(x, [0, 1]).all(), "Invalid window masks")
        records[:, start:start+1022] = x
    return header + records.tobytes()


def decode_response(response, model_id, expected_rows, threshold):
    expected = RESPONSE_MAGIC + make_header(model_id, expected_rows)[8:]
    require(np.isfinite(threshold) and 0 <= threshold <= 1, "Invalid threshold")
    require(len(response) == 16 + 17*expected_rows, "Response size mismatch")
    require(response[:16] == expected, "Response header mismatch")
    result = np.frombuffer(response, dtype=RESPONSE_DTYPE, offset=16).copy()
    scores = result["score"]
    require(np.isfinite(result["logit"]).all(), "Nonfinite logits")
    require(np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all(),
            "Invalid scores")
    require(np.array_equal(result["label"], scores >= threshold),
            "Invalid classification or threshold semantics")
    return result


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def native_predict(binary, artifact, model_id, expected_sha256, threshold,
                   request, vocabulary=None, timeout=180):
    binary, artifact = Path(binary).resolve(), Path(artifact).resolve()
    require(binary.is_file() and artifact.is_file(), "Missing executable/artifact")
    require(sha256_file(artifact) == expected_sha256, "Artifact digest mismatch")
    require(len(request) >= 16, "Truncated request")
    rows = HEADER.unpack_from(request)[4]
    require(request[:16] == make_header(model_id, rows), "Request header mismatch")
    width = 4100 if model_id == "E10" else FEATURE_COUNTS[model_id]*8
    require(len(request) == 16 + rows*width, "Request payload size mismatch")
    args = [str(binary), str(artifact), expected_sha256, model_id]
    require((vocabulary is not None) == (model_id == "E10"), "Vocabulary mismatch")
    if vocabulary is not None:
        args.append(str(Path(vocabulary).resolve()))
    try:
        process = subprocess.run(args, input=request, capture_output=True,
                                 timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ProtocolError(f"{model_id}: execution failed: {error}") from error
    require(process.returncode == 0, f"{model_id}: {process.stderr.decode(errors='replace')}")
    return decode_response(process.stdout, model_id, rows, threshold)
