import json
import hashlib
import time

from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from rust_audit_client import RustAuditClient


ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data-cleaning/data/candidates/poolc_v2"
OUTPUT = ROOT / "data-cleaning/reports/validation_v2"
BINARY = ROOT / "rust/representation/target/release/dataset-audit"

SPLITS = ("train", "validation", "test")
BATCH_SIZE = 2000


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def length_bucket(size):
    for limit in (
        256, 512, 1024, 2048, 4096,
        8192, 16384, 65536,
    ):
        if size <= limit:
            return f"le_{limit}"

    return "over_65536"


def summarize(counts):
    total = counts["total"]
    supported = counts["supported"]

    return {
        "total": total,
        "supported": supported,
        "unsupported": total - supported,
        "coverage": supported / total if total else None,
    }


def analyze_split(split, client):
    path = INPUT / f"candidate_{split}.parquet"

    parquet = pq.ParquetFile(path)

    counts = Counter()
    fragments = Counter()
    errors = Counter()
    classes = {}
    lengths = {}

    initial_requests = client.requests
    initial_hits = client.cache_hits

    started = time.perf_counter()

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=["code1", "code2", "similar"],
    ):
        for row in batch.to_pylist():
            label = str(row["similar"])

            size = max(
                len(row["code1"].encode("utf-8")),
                len(row["code2"].encode("utf-8")),
            )

            bucket = length_bucket(size)

            a = client.audit(row["code1"])
            b = client.audit(row["code2"])

            supported = a["valid"] and b["valid"]

            class_counts = classes.setdefault(
                label, Counter()
            )

            length_counts = lengths.setdefault(
                bucket, Counter()
            )

            for counter in (
                counts, class_counts, length_counts
            ):
                counter["total"] += 1
                counter["supported"] += int(supported)

            for result in (a, b):
                fragments["total"] += 1
                fragments["supported"] += int(
                    result["valid"]
                )

                if not result["valid"]:
                    errors[result["error_code"]] += 1

        print(
            f"{split}: "
            f"{counts['total']:,}/"
            f"{parquet.metadata.num_rows:,}",
            flush=True,
        )

    if counts["total"] != parquet.metadata.num_rows:
        raise RuntimeError(f"{split}: row count mismatch")

    return {
        "input_sha256": sha256_file(path),
        "pairs": summarize(counts),
        "fragment_occurrences": summarize(fragments),
        "coverage_by_class": {
            key: summarize(value)
            for key, value in sorted(classes.items())
        },
        "coverage_by_max_fragment_bytes": {
            key: summarize(value)
            for key, value in lengths.items()
        },
        "fragment_errors": dict(errors),
        "rust_requests": client.requests - initial_requests,
        "cache_hits": client.cache_hits - initial_hits,
        "elapsed_seconds": round(
            time.perf_counter() - started, 6
        ),
    }


def main():
    validation = json.loads(
        (OUTPUT / "validation_manifest.json").read_text()
    )

    binary_hash = sha256_file(BINARY)

    if binary_hash != validation["rust_binary_sha256"]:
        raise RuntimeError("Rust auditor binary mismatch")

    started = time.perf_counter()

    reports = {}

    with RustAuditClient(
        BINARY,
        timeout=2.0,
        cache_size=100_000,
    ) as client:
        for split in SPLITS:
            reports[split] = analyze_split(split, client)

    total = Counter()
    fragment_total = Counter()
    error_total = Counter()

    for report in reports.values():
        total.update({
            key: report["pairs"][key]
            for key in ("total", "supported")
        })

        fragment_total.update({
            key: report["fragment_occurrences"][key]
            for key in ("total", "supported")
        })

        error_total.update(report["fragment_errors"])

    if total["total"] != 130000:
        raise RuntimeError("Unexpected candidate count")

    result = {
        "status": "completed",
        "scope": "original_sampled_candidates",
        "coverage_type": "lexical_and_syntactic",
        "parser_version": "0.4.0",
        "rust_binary_sha256": binary_hash,
        "timeout_seconds": 2.0,
        "virtual_memory_limit_mib": 512,
        "historical_exclusions_applied": False,
        "deduplication_applied": False,
        "cohorts_modified": False,
        "overall_pairs": summarize(total),
        "overall_fragment_occurrences": summarize(
            fragment_total
        ),
        "overall_fragment_errors": dict(error_total),
        "splits": reports,
        "elapsed_seconds": round(
            time.perf_counter() - started, 6
        ),
    }

    content = json.dumps(result, indent=4)

    (OUTPUT / "operational_coverage_report.json").write_text(
        content,
        encoding="utf-8",
    )

    print(content)


if __name__ == "__main__":
    main()
