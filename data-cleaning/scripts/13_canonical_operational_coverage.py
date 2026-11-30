import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import time

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from supervised_audit_client import (
    ResourcePolicy,
    SupervisedAuditClient,
)


ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data-cleaning/data/candidates/poolc_v2"

OUTPUT = ROOT / "data-cleaning/data/canonical/v2/coverage"

HISTORICAL = (
    ROOT
    / "data-cleaning/reports/validation_v2"
    / "operational_coverage_report.json"
)

BINARY = (
    ROOT
    / "feature-extraction/aivora-sovereign-engine"
    / "target/release/aivora-extractor"
)

EXPECTED_BINARY_SHA256 = (
    "36f1561aab56d1f10b9e21e1f5f2313f"
    "ba8861e481ed10afc11bc8e1444a713f"
)

SPLITS = {
    "train": 100_000,
    "validation": 15_000,
    "test": 15_000,
}

BATCH_SIZE = 2000
PARALLEL_WORKERS = 3
MAX_CONSECUTIVE_FAILURES = 10

POLICY = ResourcePolicy()

STATUSES = (
    "compatible",
    "incompatible",
    "operational_failure",
)


AUDIT_FIELDS = (
    ("status", pa.string()),
    ("sha256", pa.string()),
    ("bytes", pa.int64()),
    ("tokens", pa.int64()),
    ("normalized_sha256", pa.string()),
    ("ast_nodes", pa.int64()),
    ("ast_depth", pa.int64()),
    ("error_code", pa.string()),
    ("error_category", pa.string()),
    ("failure_code", pa.string()),
    ("return_code", pa.int64()),
    ("signal_name", pa.string()),
    ("origin", pa.string()),
)


SCHEMA = pa.schema([
    pa.field("pair_id", pa.int64(), nullable=True),
    pa.field("source_file", pa.string(), nullable=False),
    pa.field("source_row", pa.int64(), nullable=False),
    pa.field("split", pa.string(), nullable=False),
    pa.field("similar", pa.int64(), nullable=False),
    pa.field("pair_status", pa.string(), nullable=False),
] + [
    pa.field(f"{side}_{name}", dtype)
    for side in ("code1", "code2")
    for name, dtype in AUDIT_FIELDS
])


def sha256_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def length_bucket(size):
    for limit in (
        256, 512, 1024, 2048, 4096,
        8192, 16384, 65536,
    ):
        if size <= limit:
            return f"le_{limit}"

    return "over_65536"


def summarize(counter):
    total = sum(counter.values())
    supported = counter["compatible"]
    incompatible = counter["incompatible"]
    failures = counter["operational_failure"]

    assert total == supported + incompatible + failures

    return {
        "total": total,
        "supported": supported,
        "incompatible": incompatible,
        "operational_failures": failures,
        "unsupported": total - supported,
        "coverage": supported / total if total else None,
    }


def pair_status(first, second):
    statuses = {first.status, second.status}

    if "operational_failure" in statuses:
        return "operational_failure"

    if "incompatible" in statuses:
        return "incompatible"

    if statuses == {"compatible"}:
        return "compatible"

    raise RuntimeError("Unknown pair status")


def flatten(side, outcome):
    response = outcome.response or {}

    values = {
        "status": outcome.status,
        "sha256": outcome.source_sha256,
        "bytes": outcome.byte_count,
        "tokens": response.get("token_count"),
        "normalized_sha256": response.get(
            "normalized_sha256"
        ),
        "ast_nodes": response.get("ast_node_count"),
        "ast_depth": response.get("ast_max_depth"),
        "error_code": response.get("error_code"),
        "error_category": response.get("error_category"),
        "failure_code": outcome.failure_code,
        "return_code": outcome.return_code,
        "signal_name": outcome.signal_name,
        "origin": outcome.origin,
    }

    return {
        f"{side}_{key}": value
        for key, value in values.items()
    }


def analyze_split(split, destination, expected_hash):
    started = time.perf_counter()

    source = INPUT / f"candidate_{split}.parquet"

    output = (
        Path(destination)
        / f"coverage_{split}.parquet"
    )

    source_hash = sha256_file(source)

    if source_hash != expected_hash:
        raise RuntimeError(
            f"{split}: historical input hash mismatch"
        )

    parquet = pq.ParquetFile(source)

    expected_rows = SPLITS[split]

    if parquet.metadata.num_rows != expected_rows:
        raise RuntimeError(
            f"{split}: unexpected input row count"
        )

    pairs = Counter()
    fragments = Counter()
    errors = Counter()
    failures = Counter()
    signals = Counter()

    classes = defaultdict(Counter)
    lengths = defaultdict(Counter)

    identifiers = set()

    consecutive_failures = 0
    processed = 0

    with SupervisedAuditClient(
        BINARY, POLICY
    ) as client:

        if client.binary_sha256 != EXPECTED_BINARY_SHA256:
            raise RuntimeError("Extractor fingerprint mismatch")

        with pq.ParquetWriter(
            output,
            SCHEMA,
            compression="zstd",
        ) as writer:

            for batch in parquet.iter_batches(
                batch_size=BATCH_SIZE,
                columns=[
                    "pair_id",
                    "source_file",
                    "source_row",
                    "code1",
                    "code2",
                    "similar",
                ],
            ):
                records = []

                for row in batch.to_pylist():
                    pair_id = row["pair_id"]
                    label = row["similar"]

                    if pair_id is not None and type(pair_id) is not int:
                        raise RuntimeError("Invalid pair identifier")

                    source_file = row["source_file"]
                    source_row = row["source_row"]

                    if not isinstance(source_file, str) or not source_file:
                        raise RuntimeError("Invalid source file")

                    if type(source_row) is not int or source_row < 0:
                        raise RuntimeError("Invalid source row")

                    identity = (source_file, source_row)

                    if type(label) is not int or label not in (0, 1):
                        raise RuntimeError("Invalid binary label")

                    if identity in identifiers:
                        raise RuntimeError(
                            f"{split}: duplicate pair identifier"
                        )

                    identifiers.add(identity)

                    outcomes = []

                    for column in ("code1", "code2"):
                        outcome = client.audit(row[column])

                        if outcome.status not in STATUSES:
                            raise RuntimeError(
                                "Unknown fragment status"
                            )

                        fragments[outcome.status] += 1

                        if outcome.status == "operational_failure":
                            failures[outcome.failure_code] += 1
                            consecutive_failures += 1

                            if outcome.signal_name:
                                signals[outcome.signal_name] += 1
                        else:
                            consecutive_failures = 0

                        if (
                            consecutive_failures
                            >= MAX_CONSECUTIVE_FAILURES
                        ):
                            raise RuntimeError(
                                "Consecutive operational failure limit"
                            )

                        if outcome.status == "incompatible":
                            errors[
                                outcome.response["error_code"]
                            ] += 1

                        outcomes.append(outcome)

                    first, second = outcomes

                    status = pair_status(first, second)

                    bucket = length_bucket(
                        max(
                            first.byte_count,
                            second.byte_count,
                        )
                    )

                    pairs[status] += 1
                    classes[str(label)][status] += 1
                    lengths[bucket][status] += 1

                    record = {
                        "pair_id": pair_id,
                        "source_file": source_file,
                        "source_row": source_row,
                        "split": split,
                        "similar": label,
                        "pair_status": status,
                    }

                    record.update(flatten("code1", first))
                    record.update(flatten("code2", second))

                    records.append(record)

                    processed += 1

                writer.write_table(
                    pa.Table.from_pylist(
                        records,
                        schema=SCHEMA,
                    )
                )

                print(
                    f"{split}: "
                    f"{processed:,}/{expected_rows:,} "
                    f"compatible={pairs['compatible']:,} "
                    f"operational_failures="
                    f"{fragments['operational_failure']:,}",
                    flush=True,
                )

        statistics = client.summary()

    assert processed == expected_rows
    assert len(identifiers) == expected_rows
    assert sum(pairs.values()) == expected_rows
    assert sum(fragments.values()) == expected_rows * 2

    assert (
        statistics["audit_calls"]
        == expected_rows * 2
    )

    assert (
        statistics.get("compatible", 0)
        == fragments["compatible"]
    )

    assert (
        statistics.get("compatibility_rejections", 0)
        == fragments["incompatible"]
    )

    assert (
        statistics.get("operational_failures", 0)
        == fragments["operational_failure"]
    )

    assert (
        statistics.get("rust_requests", 0)
        + statistics.get("cache_hits", 0)
        + statistics.get("local_size_rejections", 0)
        == expected_rows * 2
    )

    assert (
        sum(errors.values())
        == fragments["incompatible"]
    )

    assert (
        sum(failures.values())
        == fragments["operational_failure"]
    )

    assert (
        pq.ParquetFile(output).metadata.num_rows
        == expected_rows
    )

    assert sha256_file(source) == source_hash

    return {
        "input_sha256": source_hash,
        "output_file": output.name,
        "output_sha256": sha256_file(output),
        "pairs": summarize(pairs),
        "fragment_occurrences": summarize(fragments),
        "coverage_by_class": {
            key: summarize(value)
            for key, value in sorted(classes.items())
        },
        "coverage_by_max_fragment_bytes": {
            key: summarize(value)
            for key, value in sorted(lengths.items())
        },
        "fragment_errors": dict(sorted(errors.items())),
        "operational_failure_codes": dict(
            sorted(failures.items())
        ),
        "worker_signals": dict(sorted(signals.items())),
        "supervisor_statistics": statistics,
        "elapsed_seconds": round(
            time.perf_counter() - started, 6
        ),
    }


def aggregate(reports, field):
    counter = Counter()

    for report in reports.values():
        values = report[field]

        counter["compatible"] += values["supported"]
        counter["incompatible"] += values["incompatible"]

        counter["operational_failure"] += (
            values["operational_failures"]
        )

    return summarize(counter)


def aggregate_errors(reports, field):
    counter = Counter()

    for report in reports.values():
        counter.update(report[field])

    return dict(sorted(counter.items()))


def verify_output_identity(destination):
    global_identifiers = set()

    for split, expected_rows in SPLITS.items():
        original = pq.read_table(
            INPUT / f"candidate_{split}.parquet",
            columns=["pair_id", "similar", "source_file", "source_row"],
        )

        observed = pq.read_table(
            destination / f"coverage_{split}.parquet",
            columns=["pair_id", "similar", "split", "source_file", "source_row"],
        )

        assert original.num_rows == expected_rows
        assert observed.num_rows == expected_rows

        assert (
            original["pair_id"].to_pylist()
            == observed["pair_id"].to_pylist()
        )

        assert (
            original["similar"].to_pylist()
            == observed["similar"].to_pylist()
        )

        assert set(observed["split"].to_pylist()) == {split}

        for field in ("source_file", "source_row"):
            assert (
                original[field].to_pylist()
                == observed[field].to_pylist()
            )

        current = set(zip(
            observed["source_file"].to_pylist(),
            observed["source_row"].to_pylist(),
        ))

        assert len(current) == expected_rows
        assert not global_identifiers.intersection(current)

        global_identifiers.update(current)

    assert len(global_identifiers) == 130_000


def main():
    started = time.perf_counter()

    if OUTPUT.exists():
        raise RuntimeError(
            "Coverage output already exists; refusing overwrite"
        )

    if sha256_file(BINARY) != EXPECTED_BINARY_SHA256:
        raise RuntimeError("Unexpected extractor binary")

    historical = json.loads(
        HISTORICAL.read_text()
    )

    assert historical["overall_pairs"]["total"] == 130_000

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
        prefix=".coverage-",
        dir=OUTPUT.parent,
    ) as temporary:
        destination = Path(temporary) / "results"
        destination.mkdir()

        with ProcessPoolExecutor(
            max_workers=PARALLEL_WORKERS
        ) as executor:
            futures = {
                split: executor.submit(
                    analyze_split,
                    split,
                    destination,
                    historical["splits"][split]["input_sha256"],
                )
                for split in SPLITS
            }

            reports = {
                split: futures[split].result()
                for split in SPLITS
            }

        verify_output_identity(destination)

        overall_pairs = aggregate(reports, "pairs")

        overall_fragments = aggregate(
            reports,
            "fragment_occurrences",
        )

        assert overall_pairs["total"] == 130_000
        assert overall_fragments["total"] == 260_000

        assert sha256_file(BINARY) == EXPECTED_BINARY_SHA256

        result = {
            "status": "completed",
            "scope": "original_sampled_candidates",
            "protocol": "EXTRACTOR-01",
            "protocol_version": 1,
            "isolation_policy": "ISOLATION-01",
            "coverage_type": "canonical_lexical_and_structural",
            "base_git_revision": revision,
            "rust_binary_sha256": EXPECTED_BINARY_SHA256,
            "historical_report_sha256": sha256_file(
                HISTORICAL
            ),
            "implementation_sha256": {
                name: sha256_file(
                    Path(__file__).parent / name
                )
                for name in (
                    "13_canonical_operational_coverage.py",
                    "canonical_audit_client.py",
                    "supervised_audit_client.py",
                )
            },
            "python_version": platform.python_version(),
            "pyarrow_version": pa.__version__,
            "resource_policy": asdict(POLICY),
            "parallel_workers": PARALLEL_WORKERS,
            "batch_size": BATCH_SIZE,
            "max_consecutive_failures": (
                MAX_CONSECUTIVE_FAILURES
            ),
            "pair_operational_failure_precedence": True,
            "historical_exclusions_applied": False,
            "deduplication_applied": False,
            "cohorts_modified": False,
            "row_identity_fields": ["source_file", "source_row"],
            "original_pair_id_nullable": True,
            "dataset_frozen": False,
            "training_started": False,
            "overall_pairs": overall_pairs,
            "overall_fragment_occurrences": overall_fragments,
            "overall_fragment_errors": aggregate_errors(
                reports,
                "fragment_errors",
            ),
            "overall_operational_failure_codes": (
                aggregate_errors(
                    reports,
                    "operational_failure_codes",
                )
            ),
            "overall_worker_signals": aggregate_errors(
                reports,
                "worker_signals",
            ),
            "historical_comparison": {
                "historical_supported_pairs": (
                    historical["overall_pairs"]["supported"]
                ),
                "canonical_supported_pairs": (
                    overall_pairs["supported"]
                ),
                "pair_coverage_change_percentage_points": (
                    100 * (
                        overall_pairs["coverage"]
                        - historical["overall_pairs"]["coverage"]
                    )
                ),
            },
            "splits": reports,
            "elapsed_seconds": round(
                time.perf_counter() - started, 6
            ),
        }

        report = destination / "coverage_report.json"

        report.write_text(
            json.dumps(
                result,
                indent=4,
                allow_nan=False,
            ) + chr(10),
            encoding="utf-8",
        )

        destination.rename(OUTPUT)

    print(json.dumps(result, indent=4))
    print("CANONICAL_COVERAGE=PASS")


if __name__ == "__main__":
    main()
