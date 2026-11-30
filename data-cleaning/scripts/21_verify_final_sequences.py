import json
import time

from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from canonical_feature_client import sha256_file

from sequence_persistence import (
    SCHEMA,
    verify_parquet,
    require,
)

ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "data-cleaning/data/canonical/v2"

EVIDENCE = ROOT / "docs/evidence/g3"

SPLITS = ("train", "validation", "test")

COHORTS = ("primary", "sensitivity")

IDENTITY = [
    "pair_hash",
    "source_file",
    "source_row",
    "split",
    "y",
]

SIDES = ("code1", "code2")

STATISTICS = {
    "pairs": "pairs",
    "fragments": "fragment_occurrences",
    "original_tokens": "original_tokens",
    "retained_tokens": "retained_tokens",
    "discarded_tokens": "discarded_tokens",
    "padding_tokens": "padding_positions",
    "unknown_tokens": "retained_unknown_tokens",
    "truncated_fragments": "truncated_fragments",
    "truncated_pairs": "truncated_pairs",
    "valid_windows": "valid_windows_expected",
    "invalid_windows": "invalid_windows_expected",
    "fragments_without_valid_windows":
        "fragments_without_valid_window",
    "positive_pairs": "positive_pairs",
    "negative_pairs": "negative_pairs",
}


def read_json(path):
    return json.loads(path.read_text())


def measure(path):

    statistics = Counter()

    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=1000
    ):
        rows = batch.num_rows

        statistics["pairs"] += rows

        labels = batch.column(
            batch.schema.get_field_index("y")
        ).to_numpy()

        statistics["positive_pairs"] += int(
            np.count_nonzero(labels == 1)
        )

        statistics["negative_pairs"] += int(
            np.count_nonzero(labels == 0)
        )

        pair_truncation = np.zeros(
            rows,
            dtype=bool,
        )

        for side in SIDES:

            def column(suffix):
                return batch.column(
                    batch.schema.get_field_index(
                        f"{side}_{suffix}"
                    )
                )

            original = column(
                "original_tokens"
            ).to_numpy().astype(np.int64)

            retained = column(
                "retained_tokens"
            ).to_numpy().astype(np.int64)

            truncated = column(
                "truncated"
            ).to_numpy(zero_copy_only=False)

            ids = column("ids").flatten().to_numpy().reshape(
                rows, 1024
            )

            mask = column(
                "window_mask"
            ).flatten().to_numpy(
                zero_copy_only=False
            ).reshape(rows, 1022)

            valid = mask.sum(axis=1)

            statistics["fragments"] += rows

            statistics["original_tokens"] += int(
                original.sum()
            )

            statistics["retained_tokens"] += int(
                retained.sum()
            )

            statistics["discarded_tokens"] += int(
                (original - retained).sum()
            )

            statistics["padding_tokens"] += int(
                (1024 - retained).sum()
            )

            statistics["unknown_tokens"] += int(
                np.count_nonzero(ids == 1)
            )

            statistics["truncated_fragments"] += int(
                truncated.sum()
            )

            statistics["valid_windows"] += int(
                valid.sum()
            )

            statistics["invalid_windows"] += int(
                (1022 - valid).sum()
            )

            statistics["fragments_without_valid_windows"] += int(
                np.count_nonzero(valid == 0)
            )

            pair_truncation |= truncated

        statistics["truncated_pairs"] += int(
            pair_truncation.sum()
        )

    return dict(
        (name, statistics[name])
        for name in STATISTICS
    )


def verify_subset(primary_path, sensitivity_path):

    primary = pq.ParquetFile(primary_path)
    sensitivity = pq.ParquetFile(sensitivity_path)

    keys = pq.read_table(
        sensitivity_path,
        columns=["pair_hash"],
    )["pair_hash"].to_pylist()

    key_set = set(keys)

    require(
        len(keys) == len(key_set),
        "Duplicate sensitivity identities",
    )

    offset = 0

    reader = iter(
        sensitivity.iter_batches(batch_size=1000)
    )

    pending = None

    for batch in primary.iter_batches(
        batch_size=1000
    ):
        hashes = batch.column(
            batch.schema.get_field_index("pair_hash")
        ).to_pylist()

        indices = [
            position
            for position, digest in enumerate(hashes)
            if digest in key_set
        ]

        if not indices:
            continue

        selected = pa.Table.from_batches([
            batch
        ]).take(indices)

        cursor = 0

        while cursor < selected.num_rows:

            if pending is None or pending.num_rows == 0:
                pending = pa.Table.from_batches([
                    next(reader)
                ])

            size = min(
                selected.num_rows - cursor,
                pending.num_rows,
            )

            require(
                selected.slice(cursor, size).equals(
                    pending.slice(0, size)
                ),
                "Sensitivity sequence mismatch",
            )

            pending = pending.slice(size)

            cursor += size

            offset += size

    require(
        offset == len(keys),
        "Sensitivity row count mismatch",
    )

    require(
        pending is None or pending.num_rows == 0,
        "Unexpected remaining sensitivity records",
    )

    require(
        next(reader, None) is None,
        "Unexpected sensitivity batch",
    )

    return offset


def main():

    started = time.perf_counter()

    coverage_path = (
        BASE / "vocabulary_coverage"
        / "vocabulary_coverage_report.json"
    )

    historical_coverage = (
        EVIDENCE / "preintegration"
        / "vocabulary_coverage_report.json"
    )

    require(
        sha256_file(coverage_path)
        == sha256_file(historical_coverage),
        "Historical coverage mismatch",
    )

    coverage = read_json(coverage_path)

    sequence_path = (
        BASE / "sequences/sequence_manifest.json"
    )

    sequence_manifest = read_json(sequence_path)

    vocabulary_path = (
        BASE / "native_vocabulary/vocabulary.json"
    )

    vocabulary = read_json(vocabulary_path)

    vocabulary_manifest_path = (
        BASE / "native_vocabulary"
        / "native_vocabulary_manifest.json"
    )

    vocabulary_manifest = read_json(
        vocabulary_manifest_path
    )

    require(
        sha256_file(vocabulary_path)
        == vocabulary_manifest["vocabulary_sha256"]
        == sequence_manifest["vocabulary_sha256"],
        "Vocabulary file integrity mismatch",
    )

    require(
        vocabulary["sha256"]
        == vocabulary_manifest["vocabulary_digest"]
        == sequence_manifest["vocabulary_digest"],
        "Vocabulary digest mismatch",
    )

    require(
        sha256_file(vocabulary_manifest_path)
        == sequence_manifest[
            "native_vocabulary_manifest_sha256"
        ],
        "Vocabulary manifest mismatch",
    )

    assigned = {
        entry["id"]
        for entry in vocabulary["entries"]
    }

    require(
        assigned == set(range(2, 83)),
        "Unexpected vocabulary identifiers",
    )

    feature_manifest_path = (
        BASE / "features/feature_manifest.json"
    )

    require(
        sha256_file(feature_manifest_path)
        == sha256_file(
            EVIDENCE / "features/feature_manifest.json"
        ),
        "Numerical feature manifest mismatch",
    )

    feature_manifest = read_json(
        feature_manifest_path
    )

    cohort_manifest_path = (
        BASE / "cohorts/cohort_manifest.json"
    )

    require(
        sha256_file(cohort_manifest_path)
        == sha256_file(
            EVIDENCE / "cohorts/cohort_manifest.json"
        )
        == sequence_manifest["cohort_manifest_sha256"],
        "Cohort manifest mismatch",
    )

    cohort_manifest = read_json(
        cohort_manifest_path
    )

    report = {
        "status": "passed",
        "g2_encoder_validated": True,
        "dataset_frozen": False,
        "training_started": False,
        "sequence_manifest_sha256": sha256_file(
            sequence_path
        ),
        "native_vocabulary_manifest_sha256": sha256_file(
            vocabulary_manifest_path
        ),
        "splits": {},
    }

    seen = {
        cohort: set()
        for cohort in COHORTS
    }

    seen_sources = {
        cohort: set()
        for cohort in COHORTS
    }

    for split in SPLITS:

        report["splits"][split] = {}

        paths = {}

        for cohort in COHORTS:

            path = (
                BASE / "sequences"
                / f"sequences_{cohort}_{split}.parquet"
            )

            paths[cohort] = path

            digest = sha256_file(path)

            require(
                digest == sequence_manifest["splits"][split][
                    f"{cohort}_output_sha256"
                ],
                "Sequence artifact fingerprint mismatch",
            )

            expected = coverage["splits"][split][cohort]

            require(
                verify_parquet(path, assigned)
                == expected["pairs"],
                "Sequence artifact validation failed",
            )

            statistics = measure(path)

            for name, historical in STATISTICS.items():

                require(
                    statistics[name] == expected[historical],
                    f"{cohort}/{split}: {name} mismatch",
                )

            features = (
                BASE / "features"
                / f"features_{cohort}_{split}.parquet"
            )

            require(
                sha256_file(features)
                == feature_manifest["splits"][split][
                    f"{cohort}_output_sha256"
                ],
                "Numerical artifact fingerprint mismatch",
            )

            original = (
                BASE / "cohorts"
                / f"{cohort}_{split}.parquet"
            )

            require(
                sha256_file(original)
                == cohort_manifest[cohort][split][
                    "output_sha256"
                ],
                "Original cohort fingerprint mismatch",
            )

            left = pq.read_table(
                features,
                columns=IDENTITY,
            )

            right = pq.read_table(
                path,
                columns=IDENTITY,
            )

            require(
                left.to_pylist() == right.to_pylist(),
                "Numerical and sequence identity mismatch",
            )

            hashes = right["pair_hash"].to_pylist()

            sources = list(zip(
                right["source_file"].to_pylist(),
                right["source_row"].to_pylist(),
            ))

            require(
                not seen[cohort].intersection(hashes),
                "Cross-partition pair overlap",
            )

            require(
                not seen_sources[cohort].intersection(sources),
                "Cross-partition source overlap",
            )

            seen[cohort].update(hashes)

            seen_sources[cohort].update(sources)

            report["splits"][split][cohort] = {
                "sha256": digest,
                "statistics": statistics,
                "historical_statistics_parity": True,
                "numerical_identity_parity": True,
            }

            print(
                cohort,
                split,
                "FINAL_SEQUENCE_VALIDATION=PASS",
                flush=True,
            )

        require(
            verify_subset(
                paths["primary"],
                paths["sensitivity"],
            )
            == coverage["splits"][split]["sensitivity"]["pairs"],
            "Sensitivity parity failure",
        )

        print(
            split,
            "SENSITIVITY_SEQUENCE_PARITY=PASS",
            flush=True,
        )

    require(
        len(seen["primary"]) == 111329,
        "Primary population mismatch",
    )

    require(
        len(seen["sensitivity"]) == 111230,
        "Sensitivity population mismatch",
    )

    report["primary_pairs"] = len(seen["primary"])

    report["sensitivity_pairs"] = len(seen["sensitivity"])

    report["sequence_artifacts_verified"] = 6

    report["elapsed_seconds"] = round(
        time.perf_counter() - started,
        6,
    )

    output = BASE / "final_sequence_validation.json"

    with output.open("x", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )
        file.write("\n")

    print(json.dumps(report, indent=4))

    print("FINAL_SEQUENCE_VALIDATION=PASS")


if __name__ == "__main__":
    main()
