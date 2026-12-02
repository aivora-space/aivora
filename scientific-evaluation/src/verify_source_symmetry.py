"""Validate source-level representation parity and trained-model symmetry."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "model-training"
DEPLOYMENT = TRAINING / "deployment-canonical-v2"
ENGINE = ROOT / "feature-extraction/aivora-sovereign-engine"

sys.path.insert(0, str(TRAINING / "src"))
sys.path.insert(0, str(ROOT / "data-cleaning/scripts"))

from dataset import FrozenDataset, FREEZE_SHA, require
from canonical_feature_client import CanonicalFeatureClient, source_hash
from canonical_sequence_client import CanonicalSequenceClient
from parity_protocol import (
    encode_numerical,
    encode_sequences,
    native_predict,
    sha256_file,
)

ROWS = 9579
FEATURE_TOLERANCE = 1e-12


def extract_hybrid(worker, first, second, identifier):
    payload = json.dumps(
        {
            "id": identifier,
            "code1": first,
            "code2": second,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8") + b"\n"

    require(len(payload) <= 1024 * 1024, "Request too large")

    response = worker._exchange(payload)

    require(
        type(response) is dict
        and set(response) == {"id", "features"}
        and response["id"] == identifier,
        "Invalid hybrid response",
    )

    values = response["features"]

    require(
        type(values) is list
        and len(values) == 22
        and all(
            type(value) in (int, float)
            and math.isfinite(value)
            and 0 <= value <= 1
            for value in values
        ),
        "Invalid feature vector",
    )

    return np.asarray(values, dtype=np.float64)


def compare_numeric(first, second, tolerance):
    require(first.shape == second.shape, "Shape mismatch")

    errors = np.abs(first - second)

    require(np.isfinite(errors).all(), "Nonfinite comparison")

    return {
        "max_absolute_error": float(errors.max()),
        "mean_absolute_error": float(errors.mean()),
        "exact_values": int(np.count_nonzero(errors == 0)),
        "compared_values": int(errors.size),
        "outside_tolerance": int(np.count_nonzero(errors > tolerance)),
        "tolerance": tolerance,
        "passed": bool((errors <= tolerance).all()),
    }


def compare_predictions(first, second, tolerance):
    logit = compare_numeric(first["logit"], second["logit"], tolerance)
    score = compare_numeric(first["score"], second["score"], tolerance)

    mismatches = int(
        np.count_nonzero(first["label"] != second["label"])
    )

    return {
        "rows": len(first),
        "logit": logit,
        "score": score,
        "class_mismatches": mismatches,
        "passed": logit["passed"] and score["passed"] and mismatches == 0,
    }


def sequence_arrays():
    return (
        np.empty((ROWS, 1024), dtype=np.uint8),
        np.empty((ROWS, 1024), dtype=np.uint8),
        np.empty((ROWS, 1022), dtype=np.bool_),
        np.empty((ROWS, 1022), dtype=np.bool_),
        np.empty(ROWS, dtype=np.uint32),
        np.empty(ROWS, dtype=np.uint32),
    )


def store_pair(target, index, first, second):
    target[0][index] = first["ids"]
    target[1][index] = second["ids"]
    target[2][index] = first["window_mask"]
    target[3][index] = second["window_mask"]
    target[4][index] = first["original_tokens"]
    target[5][index] = second["original_tokens"]


def compare_sequences(first, second):
    names = [
        "ids_a", "ids_b", "mask_a", "mask_b",
        "original_count_a", "original_count_b",
    ]

    mismatches = {
        name: int(np.count_nonzero(a != b))
        for name, a, b in zip(names, first, second)
    }

    return {
        "mismatches": mismatches,
        "passed": all(value == 0 for value in mismatches.values()),
    }


def write_report(path, report):
    with path.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--binary-dir", required=True, type=Path)
    parser.add_argument("--parity-report", required=True, type=Path)
    args = parser.parse_args()

    require(not args.output.exists(), "Output already exists")

    started = time.perf_counter()

    report = {
        "schema_version": 1,
        "split": "primary_validation",
        "test_used": False,
        "freeze_sha256": FREEZE_SHA,
        "status": "failed",
        "models": {},
    }

    try:
        dataset = FrozenDataset()

        cohort_path = dataset.verified_path(
            "cohorts/primary_validation.parquet"
        )

        feature_path = dataset.verified_path(
            "features/features_primary_validation.parquet"
        )

        sequence_path = dataset.verified_path(
            "sequences/sequences_primary_validation.parquet"
        )

        vocabulary_path = DEPLOYMENT / "vocabulary.json"

        frozen_vocabulary = dataset.verified_path(
            "native_vocabulary/vocabulary.json"
        )

        require(
            sha256_file(vocabulary_path) == sha256_file(frozen_vocabulary),
            "Vocabulary mismatch",
        )

        vocabulary = json.loads(vocabulary_path.read_text())

        digest = vocabulary["sha256"]
        assigned = {entry["id"] for entry in vocabulary["entries"]}

        feature_binary = args.binary_dir / "aivora-hybrid-extractor"
        sequence_binary = args.binary_dir / "aivora-sequence-extractor"
        parity_binary = args.binary_dir / "aivora-parity"

        inventory_path = TRAINING / "src/g4_reference_inventory_v2.json"
        inventory = json.loads(inventory_path.read_text())

        manifest_path = DEPLOYMENT / "model_manifest.json"
        manifest = json.loads(manifest_path.read_text())

        parity_report = json.loads(args.parity_report.read_text())

        require(parity_report["passed"], "Revised parity not accepted")
        require(parity_report["test_used"] is False, "Invalid parity split")
        require(parity_report["compared_predictions"] == 95790, "Incomplete parity")
        require(parity_report["freeze_sha256"] == FREEZE_SHA, "Parity freeze mismatch")
        require(parity_report["manifest_sha256"] == sha256_file(manifest_path), "Manifest mismatch")
        require(parity_report["binary_sha256"] == sha256_file(parity_binary), "Binary mismatch")
        require(parity_report["inventory_sha256"] == sha256_file(inventory_path), "Inventory mismatch")
        require(set(inventory) == {f"E{i:02d}" for i in range(1, 11)}, "Invalid inventory")

        report["inputs"] = {
            "cohort_sha256": sha256_file(cohort_path),
            "features_sha256": sha256_file(feature_path),
            "sequences_sha256": sha256_file(sequence_path),
            "vocabulary_sha256": sha256_file(vocabulary_path),
            "inventory_sha256": sha256_file(inventory_path),
            "manifest_sha256": sha256_file(manifest_path),
            "parity_report_sha256": sha256_file(args.parity_report),
        }

        report["binaries"] = {
            path.name: sha256_file(path)
            for path in (feature_binary, sequence_binary, parity_binary)
        }

        numerical = dataset.numerical("E07", "validation")
        sequential = dataset.sequences("validation")

        require(len(numerical.y) == ROWS, "Numerical row mismatch")
        require(len(sequential.y) == ROWS, "Sequence row mismatch")
        require(numerical.hashes == sequential.hashes, "Identity mismatch")
        require(np.array_equal(numerical.y, sequential.y), "Label mismatch")

        columns = [
            "pair_hash", "similar", "source_file", "source_row",
            "code1", "code2",
            "code1_sha256", "code2_sha256",
            "code1_tokens", "code2_tokens",
        ]

        source = pq.ParquetFile(cohort_path)

        frozen_identity = pq.read_table(
            feature_path,
            columns=["pair_hash", "source_file", "source_row"],
        ).to_pylist()

        sequence_identity = pq.read_table(
            sequence_path,
            columns=["pair_hash", "source_file", "source_row"],
        ).to_pylist()

        require(frozen_identity == sequence_identity, "Frozen identity mismatch")
        require(source.metadata.num_rows == ROWS, "Cohort population mismatch")

        forward = np.empty((ROWS, 22), dtype=np.float64)
        reverse = np.empty((ROWS, 22), dtype=np.float64)

        seq_forward = sequence_arrays()
        seq_reverse = sequence_arrays()

        count = 0

        with CanonicalFeatureClient(feature_binary) as features:
            with CanonicalSequenceClient(
                sequence_binary,
                vocabulary_path,
                digest,
                assigned,
            ) as sequences:

                for batch in source.iter_batches(
                    batch_size=250,
                    columns=columns,
                ):
                    for row in batch.to_pylist():
                        require(count < ROWS, "Excess cohort rows")

                        identity = frozen_identity[count]

                        require(
                            all(row[key] == identity[key] for key in identity),
                            "Cohort provenance mismatch",
                        )

                        require(row["pair_hash"] == numerical.hashes[count], "Pair mismatch")
                        require(row["similar"] == numerical.y[count], "Label mismatch")

                        a, b = row["code1"], row["code2"]
                        ha, hb = row["code1_sha256"], row["code2_sha256"]
                        ca, cb = row["code1_tokens"], row["code2_tokens"]

                        require(source_hash(a) == ha, "Code A hash mismatch")
                        require(source_hash(b) == hb, "Code B hash mismatch")

                        forward[count] = extract_hybrid(
                            features, a, b, f"ab-{count}"
                        )

                        reverse[count] = extract_hybrid(
                            features, b, a, f"ba-{count}"
                        )

                        sa = sequences.extract(a, ha, ca)
                        sb = sequences.extract(b, hb, cb)

                        store_pair(seq_forward, count, sa, sb)

                        rb = sequences.extract(b, hb, cb)
                        ra = sequences.extract(a, ha, ca)

                        store_pair(seq_reverse, count, rb, ra)

                        count += 1

                    if count % 1000 == 0 or count == ROWS:
                        print("EXTRACTED", count, "/", ROWS, flush=True)

                report["sequence_extraction_requests"] = sequences.requests

        require(count == ROWS, "Incomplete extraction")

        report["pairs_verified"] = count
        report["hybrid_extraction_requests"] = count * 2

        report["numerical_forward_parity"] = compare_numeric(
            forward, numerical.x, FEATURE_TOLERANCE
        )

        report["numerical_reverse_parity"] = compare_numeric(
            reverse, numerical.x, FEATURE_TOLERANCE
        )

        report["numerical_symmetry"] = compare_numeric(
            forward, reverse, FEATURE_TOLERANCE
        )

        frozen = (
            sequential.a,
            sequential.b,
            sequential.mask_a,
            sequential.mask_b,
            sequential.original_count_a,
            sequential.original_count_b,
        )

        swapped = (
            frozen[1], frozen[0],
            frozen[3], frozen[2],
            frozen[5], frozen[4],
        )

        report["sequence_forward_parity"] = compare_sequences(
            seq_forward, frozen
        )

        report["sequence_reverse_parity"] = compare_sequences(
            seq_reverse, swapped
        )

        representation_checks = [
            "numerical_forward_parity",
            "numerical_reverse_parity",
            "numerical_symmetry",
            "sequence_forward_parity",
            "sequence_reverse_parity",
        ]

        for name in representation_checks:
            require(report[name]["passed"], name + " failed")

        for model_id, entry in sorted(inventory.items()):
            artifact = DEPLOYMENT / f"{model_id}.bin"
            threshold = entry["threshold"]

            require(
                manifest["models"][model_id]["sha256"] == entry["canonical_sha256"],
                "Artifact manifest mismatch",
            )

            require(
                parity_report["models"][model_id]["artifact_sha256"]
                == entry["canonical_sha256"],
                "Parity artifact mismatch",
            )

            if model_id == "E10":
                request_ab = encode_sequences(*seq_forward)
                request_ba = encode_sequences(*seq_reverse)
                request_frozen = encode_sequences(*frozen)
                vocab = vocabulary_path
            else:
                number = int(model_id[1:])
                region = (
                    slice(0, 11) if number <= 3
                    else slice(11, 22) if number <= 6
                    else slice(0, 22)
                )

                request_ab = encode_numerical(model_id, forward[:, region])
                request_ba = encode_numerical(model_id, reverse[:, region])
                request_frozen = encode_numerical(model_id, numerical.x[:, region])
                vocab = None

            def predict(request):
                return native_predict(
                    parity_binary,
                    artifact,
                    model_id,
                    entry["canonical_sha256"],
                    threshold,
                    request,
                    vocab,
                )

            pred_ab = predict(request_ab)
            pred_ba = predict(request_ba)
            pred_frozen = predict(request_frozen)

            tolerance = (
                1e-5 if model_id in ("E03", "E06", "E09", "E10")
                else 1e-8
            )

            result = {
                "artifact_sha256": entry["canonical_sha256"],
                "threshold": threshold,
                "symmetry": compare_predictions(
                    pred_ab, pred_ba, tolerance
                ),
                "forward_frozen_parity": compare_predictions(
                    pred_ab, pred_frozen, tolerance
                ),
                "reverse_frozen_parity": compare_predictions(
                    pred_ba, pred_frozen, tolerance
                ),
            }

            result["passed"] = all(
                result[name]["passed"]
                for name in (
                    "symmetry",
                    "forward_frozen_parity",
                    "reverse_frozen_parity",
                )
            )

            report["models"][model_id] = result

            print(
                model_id,
                "SOURCE_SYMMETRY",
                "PASS" if result["passed"] else "FAIL",
                "MAX_SCORE_ERROR",
                result["symmetry"]["score"]["max_absolute_error"],
                "CLASS_MISMATCHES",
                result["symmetry"]["class_mismatches"],
                flush=True,
            )

        require(
            all(value["passed"] for value in report["models"].values()),
            "Model symmetry failed",
        )

        require(
            all(
                sha256_file(path) == report["binaries"][path.name]
                for path in (feature_binary, sequence_binary, parity_binary)
            ),
            "Executable changed during validation",
        )

        for path, key in (
            (cohort_path, "cohort_sha256"),
            (feature_path, "features_sha256"),
            (sequence_path, "sequences_sha256"),
            (vocabulary_path, "vocabulary_sha256"),
            (inventory_path, "inventory_sha256"),
            (manifest_path, "manifest_sha256"),
        ):
            require(
                sha256_file(path) == report["inputs"][key],
                "Input changed during validation",
            )

        report["native_predictions"] = ROWS * 10 * 3
        report["symmetry_comparisons"] = ROWS * 10
        report["frozen_prediction_comparisons"] = ROWS * 10 * 2
        report["status"] = "passed"

    except BaseException as error:
        report["failure_type"] = type(error).__name__
        report["failure"] = str(error)
        raise

    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        write_report(args.output, report)

    print("SOURCE_REPRESENTATION_PARITY=PASS")
    print("SOURCE_LEVEL_SYMMETRY=PASS")
    print("SOURCE_LEVEL_MODELS", len(report["models"]))
    print("NATIVE_PREDICTIONS", report["native_predictions"])
    print("TEST_USED=NO")
    print("L1_SOURCE_VALIDATION=PASS")


if __name__ == "__main__":
    main()
