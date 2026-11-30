import json
import subprocess
import tempfile
import time

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from canonical_feature_client import (
    CanonicalFeatureClient,
    PROTOCOL_ID,
    PROTOCOL_VERSION,
    MEMORY_BYTES,
    STACK_BYTES,
    TIMEOUT_SECONDS,
    FEATURE_COUNT,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[2]

ENGINE = (
    ROOT
    / "feature-extraction/aivora-sovereign-engine"
)

BINARY = (
    ENGINE
    / "target/release/aivora-feature-extractor"
)

COHORTS = (
    ROOT
    / "data-cleaning/data/canonical/v2/cohorts"
)

OUTPUT = (
    ROOT
    / "data-cleaning/data/canonical/v2/features"
)

EVIDENCE = ROOT / "docs/evidence/g3/cohorts"

EXPECTED_BINARY_SHA256 = (
    "45b7b3d65bab32f6028f9164713e92b2d"
    "736cf20ef71694d0e06100fe54a5564"
)

SPLITS = ("train", "validation", "test")

BATCH_SIZE = 1000
WORKERS = 3

FEATURE_NAMES = [
    f"F{number:02d}"
    for number in range(1, FEATURE_COUNT + 1)
]

METADATA_COLUMNS = [
    "pair_hash",
    "source_file",
    "source_row",
    "split",
    "y",
]

SCHEMA = pa.schema([
    pa.field("pair_hash", pa.string(), nullable=False),
    pa.field("source_file", pa.string(), nullable=False),
    pa.field("source_row", pa.int64(), nullable=False),
    pa.field("split", pa.string(), nullable=False),
    pa.field("y", pa.uint8(), nullable=False),
    *[
        pa.field(name, pa.float64(), nullable=False)
        for name in FEATURE_NAMES
    ],
])

INPUT_COLUMNS = [
    "pair_hash",
    "source_file",
    "source_row",
    "similar",
    "code1",
    "code2",
    "code1_sha256",
    "code2_sha256",
]


def load_json(path):
    return json.loads(path.read_text())


def identities(table):
    return list(zip(
        table["source_file"].to_pylist(),
        table["source_row"].to_pylist(),
    ))


def verify_features(table):
    assert table.schema.equals(SCHEMA)

    assert table.num_columns == 27
    assert table.num_rows > 0

    assert all(
        table[name].null_count == 0
        for name in table.column_names
    )

    assert (
        len(set(identities(table)))
        == table.num_rows
    )

    assert (
        len(set(table["pair_hash"].to_pylist()))
        == table.num_rows
    )

    assert set(table["y"].to_pylist()) == {0, 1}

    for name in FEATURE_NAMES:
        values = table[name].to_numpy()

        assert np.all(np.isfinite(values))
        assert np.all(values >= 0.0)
        assert np.all(values <= 1.0)


def verify_identity(features, source, split):
    assert features.num_rows == source.num_rows

    assert identities(features) == identities(source)

    assert (
        features["pair_hash"].to_pylist()
        == source["pair_hash"].to_pylist()
    )

    assert (
        features["y"].to_pylist()
        == source["similar"].to_pylist()
    )

    assert set(features["split"].to_pylist()) == {split}


def summarize_features(table):
    result = {}

    for name in FEATURE_NAMES:
        values = table[name].to_numpy()

        result[name] = {
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "zero_count": int(np.sum(values == 0.0)),
            "one_count": int(np.sum(values == 1.0)),
        }

    return result


def extract_split(split, manifest, destination):
    started = time.perf_counter()

    primary_path = COHORTS / f"primary_{split}.parquet"

    sensitivity_path = (
        COHORTS / f"sensitivity_{split}.parquet"
    )

    expected_primary = manifest["primary"][split]

    expected_sensitivity = manifest["sensitivity"][split]

    assert (
        sha256_file(primary_path)
        == expected_primary["output_sha256"]
    )

    assert (
        sha256_file(sensitivity_path)
        == expected_sensitivity["output_sha256"]
    )

    primary_output = (
        destination / f"features_primary_{split}.parquet"
    )

    sensitivity_output = (
        destination / f"features_sensitivity_{split}.parquet"
    )

    source = pq.ParquetFile(primary_path)

    assert (
        source.metadata.num_rows
        == expected_primary["retained_pairs"]
    )

    processed = 0

    with CanonicalFeatureClient(BINARY) as client:
        assert (
            client.binary_sha256
            == EXPECTED_BINARY_SHA256
        )

        with pq.ParquetWriter(
            primary_output,
            SCHEMA,
            compression="zstd",
        ) as writer:

            for batch in source.iter_batches(
                batch_size=BATCH_SIZE,
                columns=INPUT_COLUMNS,
            ):
                records = []

                for row in batch.to_pylist():
                    assert row["similar"] in (0, 1)

                    try:
                        features = client.extract(
                            row["code1"],
                            row["code2"],
                            expected_first=row["code1_sha256"],
                            expected_second=row["code2_sha256"],
                        )
                    except Exception as error:
                        raise RuntimeError(
                            f"{split}: feature extraction "
                            f"failed for {row['pair_hash']}"
                        ) from error

                    record = {
                        "pair_hash": row["pair_hash"],
                        "source_file": row["source_file"],
                        "source_row": row["source_row"],
                        "split": split,
                        "y": row["similar"],
                    }

                    record.update(zip(
                        FEATURE_NAMES,
                        features,
                        strict=True,
                    ))

                    records.append(record)

                table = pa.Table.from_pylist(
                    records,
                    schema=SCHEMA,
                )

                writer.write_table(table)

                processed += table.num_rows

                if (
                    processed % 10000 == 0
                    or processed
                    == source.metadata.num_rows
                ):
                    print(
                        split,
                        f"{processed:,}/"
                        f"{source.metadata.num_rows:,}",
                        flush=True,
                    )

        assert client.requests == processed

        rust_requests = client.requests

    primary = pq.read_table(primary_output)

    primary_source = pq.read_table(
        primary_path,
        columns=[
            "pair_hash",
            "source_file",
            "source_row",
            "similar",
        ],
    )

    verify_features(primary)

    verify_identity(
        primary,
        primary_source,
        split,
    )

    sensitivity_source = pq.read_table(
        sensitivity_path,
        columns=[
            "pair_hash",
            "source_file",
            "source_row",
            "similar",
        ],
    )

    index = {
        identity: position
        for position, identity in enumerate(
            identities(primary)
        )
    }

    sensitivity_indices = [
        index[identity]
        for identity in identities(sensitivity_source)
    ]

    assert (
        len(set(sensitivity_indices))
        == len(sensitivity_indices)
    )

    sensitivity = primary.take(
        pa.array(
            sensitivity_indices,
            type=pa.int64(),
        )
    )

    verify_features(sensitivity)

    verify_identity(
        sensitivity,
        sensitivity_source,
        split,
    )

    pq.write_table(
        sensitivity,
        sensitivity_output,
        compression="zstd",
    )

    assert pq.read_table(
        sensitivity_output
    ).equals(sensitivity)

    if split == "train":
        assert primary.equals(sensitivity)

    assert (
        sensitivity.num_rows
        == expected_sensitivity["retained_pairs"]
    )

    assert (
        sha256_file(primary_path)
        == expected_primary["output_sha256"]
    )

    assert (
        sha256_file(sensitivity_path)
        == expected_sensitivity["output_sha256"]
    )

    result = {
        "primary_pairs": primary.num_rows,
        "sensitivity_pairs": sensitivity.num_rows,
        "rust_requests": rust_requests,
        "operational_failures": 0,
        "primary_input_sha256": (
            expected_primary["output_sha256"]
        ),
        "sensitivity_input_sha256": (
            expected_sensitivity["output_sha256"]
        ),
        "primary_output_sha256": sha256_file(
            primary_output
        ),
        "sensitivity_output_sha256": sha256_file(
            sensitivity_output
        ),
        "primary_output_bytes": (
            primary_output.stat().st_size
        ),
        "sensitivity_output_bytes": (
            sensitivity_output.stat().st_size
        ),
        "primary_feature_statistics": (
            summarize_features(primary)
        ),
        "sensitivity_feature_statistics": (
            summarize_features(sensitivity)
        ),
        "elapsed_seconds": round(
            time.perf_counter() - started,
            6,
        ),
    }

    print(
        split,
        "FEATURE_EXTRACTION=PASS",
        flush=True,
    )

    return result


def main():
    started = time.perf_counter()

    if OUTPUT.exists():
        raise RuntimeError(
            "Feature output already exists; refusing overwrite"
        )

    manifest_path = COHORTS / "cohort_manifest.json"

    assert (
        sha256_file(manifest_path)
        == sha256_file(
            EVIDENCE / "cohort_manifest.json"
        )
    )

    assert (
        sha256_file(BINARY)
        == EXPECTED_BINARY_SHA256
    )

    manifest = load_json(manifest_path)

    assert manifest["status"] == "passed"
    assert manifest["total_primary_pairs"] == 111329
    assert manifest["total_sensitivity_pairs"] == 111230

    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=".features-",
        dir=OUTPUT.parent,
    ) as temporary:

        destination = Path(temporary) / "results"
        destination.mkdir()

        with ProcessPoolExecutor(
            max_workers=WORKERS
        ) as executor:

            futures = {
                split: executor.submit(
                    extract_split,
                    split,
                    manifest,
                    destination,
                )
                for split in SPLITS
            }

            reports = {
                split: futures[split].result()
                for split in SPLITS
            }

        total_primary = sum(
            values["primary_pairs"]
            for values in reports.values()
        )

        total_sensitivity = sum(
            values["sensitivity_pairs"]
            for values in reports.values()
        )

        total_requests = sum(
            values["rust_requests"]
            for values in reports.values()
        )

        assert total_primary == 111329
        assert total_sensitivity == 111230
        assert total_requests == total_primary

        assert (
            sha256_file(BINARY)
            == EXPECTED_BINARY_SHA256
        )

        for cohort in ("primary", "sensitivity"):
            seen = set()

            for split in SPLITS:
                table = pq.read_table(
                    destination
                    / f"features_{cohort}_{split}.parquet",
                    columns=[
                        "source_file",
                        "source_row",
                    ],
                )

                current = set(identities(table))

                assert not current.intersection(seen)

                seen.update(current)

        report = {
            "status": "passed",
            "protocol": PROTOCOL_ID,
            "protocol_version": PROTOCOL_VERSION,
            "base_git_revision": revision,
            "binary_sha256": EXPECTED_BINARY_SHA256,
            "rust_source_sha256": sha256_file(
                ENGINE
                / "apps/aivora-extractor/src/bin"
                / "aivora-feature-extractor.rs"
            ),
            "cargo_lock_sha256": sha256_file(
                ENGINE / "Cargo.lock"
            ),
            "implementation_sha256": {
                Path(__file__).name: sha256_file(
                    Path(__file__)
                ),
                "canonical_feature_client.py": sha256_file(
                    Path(__file__).with_name(
                        "canonical_feature_client.py"
                    )
                ),
            },
            "cohort_manifest_sha256": sha256_file(
                manifest_path
            ),
            "feature_count": FEATURE_COUNT,
            "feature_order": FEATURE_NAMES,
            "feature_dtype": "float64",
            "metadata_columns": METADATA_COLUMNS,
            "memory_bytes": MEMORY_BYTES,
            "stack_bytes": STACK_BYTES,
            "request_timeout_seconds": TIMEOUT_SECONDS,
            "workers": WORKERS,
            "batch_size": BATCH_SIZE,
            "pair_cache_enabled": False,
            "automatic_retries": False,
            "total_primary_pairs": total_primary,
            "total_sensitivity_pairs": total_sensitivity,
            "total_rust_requests": total_requests,
            "total_primary_feature_values": (
                total_primary * FEATURE_COUNT
            ),
            "total_sensitivity_feature_values": (
                total_sensitivity * FEATURE_COUNT
            ),
            "sensitivity_features_reused": True,
            "cohort_membership_modified": False,
            "operational_failures": 0,
            "dataset_frozen": False,
            "training_started": False,
            "splits": reports,
            "elapsed_seconds": round(
                time.perf_counter() - started,
                6,
            ),
        }

        (destination / "feature_manifest.json").write_text(
            json.dumps(
                report,
                indent=4,
                allow_nan=False,
            ) + "\n"
        )

        destination.rename(OUTPUT)

    print(json.dumps({
        key: value
        for key, value in report.items()
        if key != "splits"
    }, indent=4))

    print("CANONICAL_FEATURE_EXTRACTION=PASS")


if __name__ == "__main__":
    main()
