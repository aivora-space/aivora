"""Verify trained-model decision boundaries and encoded-pair symmetry."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from dataset import FrozenDataset, FREEZE_SHA
from parity_protocol import (
    encode_numerical,
    encode_sequences,
    native_predict,
    sha256_file,
)
from stabilize_canonical_threshold import replace_threshold

ROOT = Path(__file__).resolve().parents[1]


def request_for(model_id, data, indices, reverse=False):
    if model_id == "E10":
        a, b = data.a, data.b
        ma, mb = data.mask_a, data.mask_b
        ca, cb = data.original_count_a, data.original_count_b

        if reverse:
            a, b = b, a
            ma, mb = mb, ma
            ca, cb = cb, ca

        return encode_sequences(
            a[indices],
            b[indices],
            ma[indices],
            mb[indices],
            ca[indices],
            cb[indices],
        )

    if reverse:
        raise ValueError("Numerical symmetry requires source re-extraction")

    return encode_numerical(model_id, data.x[indices])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(args.output)

    deployment = ROOT / "deployment-canonical-v2"

    inventory = json.loads(
        (ROOT / "src/g4_reference_inventory_v2.json").read_text()
    )

    dataset = FrozenDataset()

    report = {
        "schema_version": 1,
        "split": "primary_validation",
        "test_used": False,
        "freeze_sha256": FREEZE_SHA,
        "binary_sha256": sha256_file(args.binary),
        "manifest_sha256": sha256_file(deployment / "model_manifest.json"),
        "models": {},
        "source_level_symmetry_verified": False,
    }

    for model_id, entry in sorted(inventory.items()):
        sequential = model_id == "E10"

        data = (
            dataset.sequences("validation")
            if sequential
            else dataset.numerical(model_id, "validation")
        )

        path = deployment / f"{model_id}.bin"
        threshold = entry["threshold"]

        if sha256_file(path) != entry["canonical_sha256"]:
            raise RuntimeError("Artifact identity mismatch")

        vocabulary = (
            deployment / "vocabulary.json"
            if sequential
            else None
        )

        indices = np.arange(len(data.y))

        original = native_predict(
            args.binary,
            path,
            model_id,
            entry["canonical_sha256"],
            threshold,
            request_for(model_id, data, indices),
            vocabulary,
        )

        if len(original) != 9579:
            raise RuntimeError("Validation population mismatch")

        positive = np.flatnonzero(original["score"] >= threshold)
        negative = np.flatnonzero(original["score"] < threshold)

        if not len(positive) or not len(negative):
            raise RuntimeError("Missing decision class")

        nearest_positive = int(
            positive[np.argmin(original["score"][positive])]
        )

        nearest_negative = int(
            negative[np.argmax(original["score"][negative])]
        )

        boundary_cases = []

        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory) / f"{model_id}.bin"

            for index in (nearest_negative, nearest_positive):
                score = float(original["score"][index])

                if not 0 < score < 1:
                    raise RuntimeError("Unsuitable boundary fixture")

                cases = [
                    ("below_score", float(np.nextafter(score, 0.0)), 1),
                    ("equal_to_score", score, 1),
                    ("above_score", float(np.nextafter(score, 1.0)), 0),
                ]

                for name, candidate, expected in cases:
                    revised = replace_threshold(
                        model_id,
                        path.read_bytes(),
                        candidate,
                    )

                    temporary.write_bytes(revised)

                    prediction = native_predict(
                        args.binary,
                        temporary,
                        model_id,
                        sha256_file(temporary),
                        candidate,
                        request_for(model_id, data, [index]),
                        vocabulary,
                    )

                    actual_score = float(prediction["score"][0])
                    actual_logit = float(prediction["logit"][0])
                    actual_label = int(prediction["label"][0])

                    if actual_score != score:
                        raise RuntimeError("Threshold affected score")

                    if actual_logit != float(original["logit"][index]):
                        raise RuntimeError("Threshold affected logit")

                    if actual_label != expected:
                        raise RuntimeError("Boundary semantics mismatch")

                    boundary_cases.append({
                        "pair_hash": data.hashes[index],
                        "case": name,
                        "score": actual_score,
                        "threshold": candidate,
                        "expected_class": expected,
                        "actual_class": actual_label,
                        "passed": True,
                    })

        model_report = {
            "artifact_sha256": entry["canonical_sha256"],
            "validation_rows": 9579,
            "boundary_cases": boundary_cases,
            "boundary_passed": True,
        }

        if sequential:
            reversed_result = native_predict(
                args.binary,
                path,
                model_id,
                entry["canonical_sha256"],
                threshold,
                request_for(model_id, data, indices, reverse=True),
                vocabulary,
            )

            score_error = np.abs(
                original["score"] - reversed_result["score"]
            )

            logit_error = np.abs(
                original["logit"] - reversed_result["logit"]
            )

            mismatches = int(
                np.count_nonzero(
                    original["label"] != reversed_result["label"]
                )
            )

            passed = bool(
                (score_error <= 1e-5).all()
                and (logit_error <= 1e-5).all()
                and mismatches == 0
            )

            model_report["encoded_pair_symmetry"] = {
                "rows": 9579,
                "max_score_error": float(score_error.max()),
                "max_logit_error": float(logit_error.max()),
                "class_mismatches": mismatches,
                "passed": passed,
            }

            if not passed:
                raise RuntimeError("E10 encoded-pair symmetry failed")

        report["models"][model_id] = model_report

        print(model_id, "BOUNDARY_CASES", len(boundary_cases), "PASS")

    report["boundary_cases"] = sum(
        len(model["boundary_cases"])
        for model in report["models"].values()
    )

    report["boundary_passed"] = True
    report["encoded_pair_symmetry_passed"] = True

    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")

    print("BOUNDARY_CASES", report["boundary_cases"])
    print("TRAINED_MODEL_BOUNDARIES=PASS")
    print("E10_ENCODED_PAIR_SYMMETRY=PASS")
    print("SOURCE_LEVEL_SYMMETRY=PENDING")
    print("TEST_USED=NO")


if __name__ == "__main__":
    main()
