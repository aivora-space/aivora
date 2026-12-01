import argparse
import hashlib
import json
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

from dataset import FrozenDataset
from models import MODEL_REGISTRY
from train import atomic_json


ROOT = Path(__file__).resolve().parents[1]
SELECTED = ROOT / "artifacts/selected"

POLICY = json.loads(
    (ROOT / "config/experiment_policy.json").read_text()
)

VOCABULARY = (
    "60d68c2a01c2f1f57ba5ca937af0d13a1ff445d19732688de964798d4e3852cc"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def make_request(model_id, dataset):
    if model_id != "E10":
        data = dataset.numerical(
            model_id, "validation"
        )

        return (
            struct.pack("<I", len(data.y))
            + np.asarray(data.x, dtype="<f8").tobytes(),
            data,
        )

    data = dataset.sequences("validation")

    count = len(data.y)

    packed = np.empty(
        (count, 4092),
        dtype=np.uint8,
    )

    packed[:, :1024] = data.a
    packed[:, 1024:2048] = data.b
    packed[:, 2048:3070] = data.mask_a
    packed[:, 3070:4092] = data.mask_b

    return (
        struct.pack("<I", count)
        + packed.tobytes(),
        data,
    )


def native_predict(binary, artifact, metadata, request):
    require(
        hashlib.sha256(artifact.read_bytes()).hexdigest()
        == metadata["sha256"],
        "Artifact fingerprint mismatch",
    )

    vocabulary = (
        VOCABULARY
        if metadata["model"] == "E10"
        else "0" * 64
    )

    process = subprocess.run(
        [
            str(binary),
            str(artifact),
            metadata["sha256"],
            vocabulary,
        ],
        input=request,
        capture_output=True,
        timeout=180,
        check=True,
    )

    response = process.stdout

    require(len(response) >= 4, "Truncated native response")

    count = struct.unpack_from("<I", response)[0]

    require(
        len(response) == 4 + count * 9,
        "Invalid native response size",
    )

    records = np.frombuffer(
        response,
        dtype=np.dtype([
            ("score", "<f8"),
            ("label", "u1"),
        ]),
        offset=4,
    )

    require(
        np.isfinite(records["score"]).all(),
        "Nonfinite native score",
    )

    require(
        ((records["score"] >= 0)
         & (records["score"] <= 1)).all(),
        "Invalid native score",
    )

    require(
        np.isin(records["label"], [0, 1]).all(),
        "Invalid native classification",
    )

    return records


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--binary",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    binary = args.binary.resolve()

    require(binary.is_file(), "Missing parity binary")

    manifest = json.loads(
        (SELECTED / "model_manifest.json").read_text()
    )

    dataset = FrozenDataset()

    report = {
        "schema_version": 1,
        "status": "running",
        "partition": "primary_validation",
        "binary_sha256": hashlib.sha256(
            binary.read_bytes()
        ).hexdigest(),
        "models": {},
    }

    start = time.monotonic()

    for model_id in sorted(MODEL_REGISTRY):
        model_start = time.monotonic()

        metadata = manifest["models"][model_id]
        family, _ = MODEL_REGISTRY[model_id]

        request, data = make_request(
            model_id, dataset
        )

        reference = np.load(
            SELECTED / f"{model_id}.validation.npy",
            allow_pickle=False,
        )

        records = native_predict(
            binary,
            SELECTED / metadata["filename"],
            metadata,
            request,
        )

        require(
            len(records) == len(reference) == len(data.y) == 9579,
            "Prediction population mismatch",
        )

        scores = records["score"]

        errors = np.abs(reference - scores)

        tolerance = POLICY["parity"][family]

        threshold = metadata["threshold"]

        reference_classes = reference >= threshold
        native_classes = records["label"].astype(bool)

        require(
            np.array_equal(
                native_classes, scores >= threshold
            ),
            "Native threshold semantics mismatch",
        )

        numerical_failures = int(
            np.count_nonzero(errors > tolerance)
        )

        mismatches = np.flatnonzero(
            reference_classes != native_classes
        )

        result = {
            "model": model_id,
            "rows": len(reference),
            "tolerance": tolerance,
            "maximum_absolute_error": float(errors.max()),
            "mean_absolute_error": float(errors.mean()),
            "p99_absolute_error": float(
                np.quantile(errors, 0.99)
            ),
            "numerical_failures": numerical_failures,
            "classification_mismatches": len(mismatches),
            "classification_agreement": (
                1.0 - len(mismatches) / len(reference)
            ),
            "threshold": threshold,
            "elapsed_seconds": time.monotonic() - model_start,
            "mismatch_examples": [
                {
                    "pair_hash": data.hashes[int(index)],
                    "python_score": float(reference[index]),
                    "rust_score": float(scores[index]),
                    "absolute_error": float(errors[index]),
                }
                for index in mismatches[:10]
            ],
        }

        report["models"][model_id] = result

        print(
            json.dumps(result, allow_nan=False),
            flush=True,
        )

        atomic_json(
            SELECTED / "parity_report.json",
            report,
        )

        del request, data, records

    report["total_predictions"] = sum(
        item["rows"] for item in report["models"].values()
    )

    report["total_numerical_failures"] = sum(
        item["numerical_failures"]
        for item in report["models"].values()
    )

    report["total_classification_mismatches"] = sum(
        item["classification_mismatches"]
        for item in report["models"].values()
    )

    report["elapsed_seconds"] = time.monotonic() - start

    passed = (
        report["total_predictions"] == 95790
        and report["total_numerical_failures"] == 0
        and report["total_classification_mismatches"] == 0
    )

    report["status"] = "passed" if passed else "failed"

    atomic_json(
        SELECTED / "parity_report.json",
        report,
    )

    print("TOTAL_PREDICTIONS", report["total_predictions"])
    print("NUMERICAL_FAILURES", report["total_numerical_failures"])
    print(
        "CLASSIFICATION_MISMATCHES",
        report["total_classification_mismatches"],
    )
    print("PARITY_SECONDS", report["elapsed_seconds"])

    require(passed, "Native prediction parity failed")

    print("G4_FULL_NATIVE_PARITY=PASS")


if __name__ == "__main__":
    main()
