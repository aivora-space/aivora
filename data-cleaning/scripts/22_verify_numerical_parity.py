import json
import math
import subprocess
import time

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from canonical_feature_client import (
    CanonicalFeatureClient,
    sha256_file,
    source_hash,
    require,
)

ROOT = Path(__file__).resolve().parents[2]

ENGINE = ROOT / "feature-extraction/aivora-sovereign-engine"

BASE = ROOT / "data-cleaning/data/canonical/v2"

EVIDENCE = ROOT / "docs/evidence/g3"

BINARY = ENGINE / "target/release/aivora-hybrid-extractor"

SPLITS = ("train", "validation", "test")

FEATURES = [
    f"F{number:02d}"
    for number in range(1, 23)
]

EXPECTED = {
    "train": 92253,
    "validation": 9579,
    "test": 9497,
}

TOLERANCE = 1e-12


def main():
    started = time.perf_counter()

    output = BASE / "numerical_parity_report.json"

    require(
        not output.exists(),
        "Numerical parity report already exists",
    )

    cohort_path = BASE / "cohorts/cohort_manifest.json"

    feature_path = BASE / "features/feature_manifest.json"

    require(
        sha256_file(cohort_path)
        == sha256_file(
            EVIDENCE / "cohorts/cohort_manifest.json"
        ),
        "Cohort manifest mismatch",
    )

    require(
        sha256_file(feature_path)
        == sha256_file(
            EVIDENCE / "features/feature_manifest.json"
        ),
        "Feature manifest mismatch",
    )

    cohorts = json.loads(cohort_path.read_text())

    features = json.loads(feature_path.read_text())

    binary_hash = sha256_file(BINARY)

    report = {
        "status": "passed",
        "base_git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip(),
        "binary_sha256": binary_hash,
        "implementation_sha256": sha256_file(
            Path(__file__)
        ),
        "cargo_lock_sha256": sha256_file(
            ENGINE / "Cargo.lock"
        ),
        "cohort_manifest_sha256": sha256_file(
            cohort_path
        ),
        "feature_manifest_sha256": sha256_file(
            feature_path
        ),
        "tolerance": TOLERANCE,
        "feature_count": 22,
        "splits": {},
        "training_started": False,
    }

    total_pairs = 0

    global_maximum = 0.0

    for split in SPLITS:

        source = (
            BASE / "cohorts"
            / f"primary_{split}.parquet"
        )

        reference = (
            BASE / "features"
            / f"features_primary_{split}.parquet"
        )

        source_digest = sha256_file(source)

        reference_digest = sha256_file(reference)

        require(
            source_digest
            == cohorts["primary"][split]["output_sha256"],
            "Cohort artifact mismatch",
        )

        require(
            reference_digest
            == features["splits"][split][
                "primary_output_sha256"
            ],
            "Feature artifact mismatch",
        )

        original = pq.ParquetFile(source)

        historical = pq.read_table(reference)

        require(
            original.metadata.num_rows
            == historical.num_rows
            == EXPECTED[split],
            "Population mismatch",
        )

        reference_values = np.column_stack([
            historical[name].to_numpy()
            for name in FEATURES
        ])

        require(
            np.isfinite(reference_values).all(),
            "Nonfinite historical values",
        )

        identities = historical.select([
            "pair_hash",
            "source_file",
            "source_row",
            "split",
            "y",
        ]).to_pylist()

        maximum = np.zeros(22, dtype=np.float64)

        exact_values = 0

        pairs = 0

        with CanonicalFeatureClient(BINARY) as worker:

            require(
                worker.binary_sha256 == binary_hash,
                "Worker identity mismatch",
            )

            for batch in original.iter_batches(
                batch_size=1000,
                columns=[
                    "pair_hash",
                    "source_file",
                    "source_row",
                    "similar",
                    "code1",
                    "code2",
                    "code1_sha256",
                    "code2_sha256",
                ],
            ):

                for row in batch.to_pylist():

                    expected = identities[pairs]

                    require(
                        row["pair_hash"]
                        == expected["pair_hash"]
                        and row["source_file"]
                        == expected["source_file"]
                        and row["source_row"]
                        == expected["source_row"]
                        and row["similar"]
                        == expected["y"]
                        and expected["split"] == split,
                        "Reference identity mismatch",
                    )

                    for side in ("code1", "code2"):
                        require(
                            source_hash(row[side])
                            == row[f"{side}_sha256"],
                            "Source fingerprint mismatch",
                        )

                    identifier = f"{split}-{pairs + 1}"

                    payload = json.dumps(
                        {
                            "id": identifier,
                            "code1": row["code1"],
                            "code2": row["code2"],
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    ).encode("utf-8") + b"\n"

                    require(
                        len(payload) <= 1024 * 1024,
                        "Request exceeds transport limit",
                    )

                    try:
                        response = worker._exchange(payload)

                        require(
                            type(response) is dict
                            and set(response)
                            == {"id", "features"}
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
                            "Invalid hybrid feature vector",
                        )

                        actual = np.asarray(
                            values,
                            dtype=np.float64,
                        )

                        errors = np.abs(
                            actual - reference_values[pairs]
                        )

                        require(
                            np.all(errors <= TOLERANCE),
                            f"Numerical parity failure: {identifier}",
                        )

                        maximum = np.maximum(
                            maximum,
                            errors,
                        )

                        exact_values += int(
                            np.count_nonzero(errors == 0)
                        )

                    except BaseException:
                        worker.close(force=True)
                        raise

                    pairs += 1

                if pairs % 5000 == 0 or pairs == EXPECTED[split]:
                    print(
                        split,
                        f"{pairs:,}/{EXPECTED[split]:,}",
                        "MAX_ERROR:",
                        float(maximum.max()),
                        flush=True,
                    )

        require(
            pairs == EXPECTED[split],
            "Incomplete numerical validation",
        )

        require(
            sha256_file(source) == source_digest
            and sha256_file(reference) == reference_digest,
            "Input artifact changed",
        )

        total_pairs += pairs

        global_maximum = max(
            global_maximum,
            float(maximum.max()),
        )

        report["splits"][split] = {
            "pairs_verified": pairs,
            "feature_values_verified": pairs * 22,
            "exact_feature_values": exact_values,
            "maximum_absolute_error": float(maximum.max()),
            "maximum_error_by_feature": {
                name: float(value)
                for name, value in zip(FEATURES, maximum)
            },
            "cohort_sha256": source_digest,
            "reference_sha256": reference_digest,
            "operational_failures": 0,
            "identity_parity": True,
        }

        print(
            split,
            "NUMERICAL_PARITY=PASS",
            flush=True,
        )

    require(
        total_pairs == 111329,
        "Incomplete population verification",
    )

    require(
        sha256_file(BINARY) == binary_hash,
        "Hybrid binary changed",
    )

    report["pairs_verified"] = total_pairs

    report["feature_values_verified"] = total_pairs * 22

    report["maximum_absolute_error"] = global_maximum

    report["operational_failures"] = 0

    report["elapsed_seconds"] = round(
        time.perf_counter() - started,
        6,
    )

    with output.open("x", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )
        file.write("\n")

    print(json.dumps(report, indent=4))

    print("G2_FULL_NUMERICAL_PARITY=PASS")


if __name__ == "__main__":
    main()
