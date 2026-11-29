import hashlib
import json
import time

from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from rust_audit_client import RustAuditClient


ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data-cleaning/data/interim/poolc_exact_v1"
OUTPUT = ROOT / "data-cleaning/data/interim/poolc_syntax_v2"
BINARY = ROOT / "rust/representation/target/release/dataset-audit"

SPLITS = ("train", "validation", "test")
BATCH_SIZE = 2000
TIMEOUT = 2.0
CACHE_SIZE = 100_000


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def validate_split(split, client):
    input_path = INPUT / f"clean_{split}.parquet"
    output_path = OUTPUT / f"validated_{split}.parquet"
    temporary_path = output_path.with_suffix(".parquet.tmp")
    rejection_path = OUTPUT / f"rejected_{split}.jsonl"

    parquet = pq.ParquetFile(input_path)

    schema = parquet.schema_arrow

    for name, dtype in (
        ("code1_tokens", pa.int64()),
        ("code2_tokens", pa.int64()),
        ("code1_normalized_sha256", pa.string()),
        ("code2_normalized_sha256", pa.string()),
    ):
        schema = schema.append(pa.field(name, dtype))

    counts = Counter()
    input_labels = Counter()
    valid_labels = Counter()
    rejected_labels = Counter()
    errors = Counter()

    started = time.perf_counter()
    initial_requests = client.requests
    initial_hits = client.cache_hits

    with pq.ParquetWriter(
        temporary_path,
        schema,
        compression="zstd",
    ) as writer, rejection_path.open(
        "w",
        encoding="utf-8",
    ) as rejection_file:

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE
        ):
            accepted = []

            for row in batch.to_pylist():
                label = int(row["similar"])

                counts["total_pairs"] += 1
                input_labels[label] += 1

                a = client.audit(
                    row["code1"],
                    row["code1_sha256"],
                )

                b = client.audit(
                    row["code2"],
                    row["code2_sha256"],
                )

                if a["valid"] and b["valid"]:
                    row["code1_tokens"] = a["token_count"]
                    row["code2_tokens"] = b["token_count"]

                    row["code1_normalized_sha256"] = (
                        a["normalized_sha256"]
                    )

                    row["code2_normalized_sha256"] = (
                        b["normalized_sha256"]
                    )

                    accepted.append(row)

                    counts["valid_pairs"] += 1
                    valid_labels[label] += 1

                else:
                    counts["rejected_pairs"] += 1
                    rejected_labels[label] += 1

                    failures = []

                    for side, result in (
                        ("code1", a),
                        ("code2", b),
                    ):
                        if not result["valid"]:
                            errors[result["error_code"]] += 1

                            failures.append({
                                "fragment": side,
                                "error_code": result["error_code"],
                                "error_detail": result["error_detail"],
                            })

                    rejection_file.write(
                        json.dumps({
                            "split": split,
                            "pair_hash": row["pair_hash"],
                            "similar": label,
                            "source_file": row["source_file"],
                            "source_row": row["source_row"],
                            "failures": failures,
                        }, ensure_ascii=True) + "\n"
                    )

            if accepted:
                writer.write_table(
                    pa.Table.from_pylist(
                        accepted,
                        schema=schema,
                    )
                )

            print(
                f"{split}: "
                f"{counts['total_pairs']:,}/"
                f"{parquet.metadata.num_rows:,} | "
                f"valid={counts['valid_pairs']:,} | "
                f"rejected={counts['rejected_pairs']:,}",
                flush=True,
            )

    assert counts["total_pairs"] == parquet.metadata.num_rows

    assert counts["total_pairs"] == (
        counts["valid_pairs"] +
        counts["rejected_pairs"]
    )

    assert pq.ParquetFile(
        temporary_path
    ).metadata.num_rows == counts["valid_pairs"]

    if set(valid_labels) != {0, 1}:
        raise RuntimeError(
            f"{split}: missing binary class"
        )

    temporary_path.replace(output_path)

    return {
        "split": split,
        "input_sha256": sha256_file(input_path),
        "output_sha256": sha256_file(output_path),
        "rejections_sha256": sha256_file(rejection_path),
        "counts": dict(counts),
        "input_labels": dict(input_labels),
        "valid_labels": dict(valid_labels),
        "rejected_labels": dict(rejected_labels),
        "errors": dict(errors),
        "retention": (
            counts["valid_pairs"] /
            counts["total_pairs"]
        ),
        "rust_requests": client.requests - initial_requests,
        "cache_hits": client.cache_hits - initial_hits,
        "elapsed_seconds": round(
            time.perf_counter() - started,
            6,
        ),
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)

    started = time.perf_counter()
    reports = {}

    with RustAuditClient(
        BINARY,
        timeout=TIMEOUT,
        cache_size=CACHE_SIZE,
    ) as client:

        for split in SPLITS:
            reports[split] = validate_split(
                split,
                client,
            )

        manifest = {
            "status": "syntax_validation_complete",
            "parser_version": "0.4.0",
            "rust_binary_sha256": sha256_file(BINARY),
            "cargo_lock_sha256": sha256_file(
                ROOT / "rust/representation/Cargo.lock"
            ),
            "timeout_seconds": TIMEOUT,
            "cache_size": CACHE_SIZE,
            "virtual_memory_limit_mib": 512,
            "normalized_hash": (
                "sha256_u64le_length_prefixed_tokens"
            ),
            "splits": reports,
            "total_input_pairs": sum(
                report["counts"]["total_pairs"]
                for report in reports.values()
            ),
            "total_valid_pairs": sum(
                report["counts"]["valid_pairs"]
                for report in reports.values()
            ),
            "total_rejected_pairs": sum(
                report["counts"].get("rejected_pairs", 0)
                for report in reports.values()
            ),
            "rust_requests": client.requests,
            "cache_hits": client.cache_hits,
            "elapsed_seconds": round(
                time.perf_counter() - started,
                6,
            ),
        }

    manifest_path = OUTPUT / "validation_manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    print(json.dumps(manifest, indent=4))


if __name__ == "__main__":
    main()
