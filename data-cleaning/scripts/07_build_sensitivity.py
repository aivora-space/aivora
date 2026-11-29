import json
import hashlib

from pathlib import Path
from itertools import combinations
from collections import Counter

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data-cleaning/data/interim/poolc_syntax_v2"
OUTPUT = ROOT / "data-cleaning/data/interim/poolc_sensitivity_v2"
REPORTS = ROOT / "data-cleaning/reports/validation_v2"

SPLITS = ("train", "validation", "test")

A = "code1_normalized_sha256"
B = "code2_normalized_sha256"


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def normalized_hashes(table):
    return (
        set(table[A].to_pylist())
        | set(table[B].to_pylist())
    )


def labels(table):
    return dict(Counter(table["similar"].to_pylist()))


def main():
    manifest = json.loads(
        (INPUT / "validation_manifest.json").read_text()
    )

    leakage = json.loads(
        (REPORTS / "leakage_report.json").read_text()
    )

    if leakage["status"] != "passed":
        raise RuntimeError("Primary leakage audit failed")

    OUTPUT.mkdir(parents=True, exist_ok=False)

    seen = set()
    retained_hashes = {}
    reports = {}

    for split in SPLITS:
        input_path = INPUT / f"validated_{split}.parquet"

        expected = manifest["splits"][split]["output_sha256"]

        if sha256_file(input_path) != expected:
            raise RuntimeError(f"{split}: hash mismatch")

        table = pq.read_table(input_path)

        if seen:
            forbidden = pa.array(sorted(seen), type=pa.string())

            excluded = pc.or_(
                pc.is_in(table[A], value_set=forbidden),
                pc.is_in(table[B], value_set=forbidden),
            )

            retained = table.filter(pc.invert(excluded))
            rejected = table.filter(excluded)
        else:
            retained = table
            rejected = table.slice(0, 0)

        if set(labels(retained)) != {0, 1}:
            raise RuntimeError(f"{split}: missing class")

        hashes = normalized_hashes(retained)

        if hashes & seen:
            raise RuntimeError(f"{split}: normalized leakage")

        retained_hashes[split] = hashes
        seen.update(hashes)

        output_path = OUTPUT / f"sensitivity_{split}.parquet"

        pq.write_table(
            retained,
            output_path,
            compression="zstd",
        )

        rejected_path = OUTPUT / f"excluded_{split}.jsonl"

        with rejected_path.open("w") as file:
            for row in rejected.select(
                ["pair_hash", "similar", A, B]
            ).to_pylist():
                file.write(json.dumps(row) + "\n")

        reports[split] = {
            "input_pairs": table.num_rows,
            "retained_pairs": retained.num_rows,
            "excluded_pairs": rejected.num_rows,
            "input_labels": labels(table),
            "retained_labels": labels(retained),
            "excluded_labels": labels(rejected),
            "input_sha256": expected,
            "output_sha256": sha256_file(output_path),
            "exclusions_sha256": sha256_file(rejected_path),
            "unique_normalized_hashes": len(hashes),
        }

    intersections = {}

    for a, b in combinations(SPLITS, 2):
        count = len(
            retained_hashes[a] & retained_hashes[b]
        )

        intersections[f"{a}_vs_{b}"] = count

        if count:
            raise RuntimeError(
                "Normalized intersection detected"
            )

    report = {
        "status": "passed",
        "policy": "train_then_validation_then_test",
        "primary_cohort_modified": False,
        "splits": reports,
        "intersections": intersections,
        "total_input_pairs": sum(
            r["input_pairs"] for r in reports.values()
        ),
        "total_retained_pairs": sum(
            r["retained_pairs"] for r in reports.values()
        ),
        "total_excluded_pairs": sum(
            r["excluded_pairs"] for r in reports.values()
        ),
    }

    content = json.dumps(report, indent=4)

    (OUTPUT / "sensitivity_manifest.json").write_text(
        content
    )

    (REPORTS / "sensitivity_report.json").write_text(
        content
    )

    print(content)


if __name__ == "__main__":
    main()
