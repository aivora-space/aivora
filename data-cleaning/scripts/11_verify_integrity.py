import hashlib
import json
import sys

from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data-cleaning"
REPORTS = BASE / "reports"
CLEANING = REPORTS / "cleaning_v1"
VALIDATION = REPORTS / "validation_v2"

SPLITS = ("train", "validation", "test")

checks = []


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def check(name, actual, expected):
    passed = actual == expected

    checks.append({
        "check": name,
        "status": "passed" if passed else "failed",
        "actual": actual,
        "expected": expected,
    })

    print(
        f"[{'PASS' if passed else 'FAIL'}] {name}",
        flush=True,
    )


def verify_file(path, expected):
    name = str(path.relative_to(ROOT))

    actual = sha256_file(path) if path.is_file() else None

    check(name, actual, expected)


def verify_parquet(path, expected_hash, expected_rows):
    verify_file(path, expected_hash)

    actual_rows = (
        pq.ParquetFile(path).metadata.num_rows
        if path.is_file()
        else None
    )

    check(
        f"{path.relative_to(ROOT)}: row count",
        actual_rows,
        expected_rows,
    )


def main():
    acquisition = load(REPORTS / "dataset_manifest.json")
    raw_audit = load(REPORTS / "raw_audit.json")
    candidates = load(REPORTS / "candidate_manifest.json")
    cleaning = load(CLEANING / "cleaning_manifest.json")
    validation = load(VALIDATION / "validation_manifest.json")
    sensitivity = load(VALIDATION / "sensitivity_report.json")
    checkpoint = load(VALIDATION / "dataset_checkpoint.json")

    for item in acquisition["files"]:
        path = BASE / item["local_path"]

        if "rows" in item:
            verify_parquet(
                path,
                item["sha256"],
                item["rows"],
            )
        else:
            verify_file(path, item["sha256"])

    verify_file(
        REPORTS / "dataset_manifest.json",
        raw_audit["manifest_sha256"],
    )

    verify_file(
        REPORTS / "dataset_manifest.json",
        candidates["protocol"]["manifest_sha256"],
    )

    verify_file(
        REPORTS / "raw_audit.json",
        candidates["protocol"]["audit_sha256"],
    )

    verify_file(
        BASE / "config/group_assignment.json",
        candidates["assignment_sha256"],
    )

    verify_file(
        REPORTS / "candidate_manifest.json",
        cleaning["inputs_sha256"]["candidate_manifest"],
    )

    verify_file(
        BASE / "config/group_assignment.json",
        cleaning["inputs_sha256"]["group_assignment"],
    )

    for name, artifact in cleaning["artifacts"].items():
        if "path" not in artifact:
            verify_file(
                CLEANING / name,
                artifact["sha256"],
            )

    for split in SPLITS:
        candidate = candidates["splits"][split]
        cleaned = cleaning["artifacts"][f"clean_{split}.parquet"]
        validated = validation["splits"][split]
        sensitive = sensitivity["splits"][split]

        verify_parquet(
            BASE / candidate["path"],
            candidate["sha256"],
            candidate["rows"],
        )

        verify_parquet(
            BASE / cleaned["path"],
            cleaned["sha256"],
            cleaned["rows"],
        )

        check(
            f"{split}: cleaning to validation hash",
            cleaned["sha256"],
            validated["input_sha256"],
        )

        check(
            f"{split}: validation to sensitivity hash",
            validated["output_sha256"],
            sensitive["input_sha256"],
        )

        check(
            f"{split}: candidate to cleaning rows",
            candidate["rows"],
            cleaning["splits"][split]["before"]["rows"],
        )

        check(
            f"{split}: cleaning to validation rows",
            cleaned["rows"],
            validated["counts"]["total_pairs"],
        )

        check(
            f"{split}: validation to sensitivity rows",
            validated["counts"]["valid_pairs"],
            sensitive["input_pairs"],
        )

        verify_file(
            BASE / f"data/interim/poolc_syntax_v2/rejected_{split}.jsonl",
            validated["rejections_sha256"],
        )

        verify_file(
            BASE / f"data/interim/poolc_sensitivity_v2/excluded_{split}.jsonl",
            sensitive["exclusions_sha256"],
        )

        for name, expected in (
            ("primary", validated["output_sha256"]),
            ("sensitivity", sensitive["output_sha256"]),
        ):
            artifact = checkpoint["cohorts"][name]["splits"][split]

            check(
                f"{name}/{split}: checkpoint hash",
                artifact["sha256"],
                expected,
            )

            verify_parquet(
                ROOT / artifact["path"],
                artifact["sha256"],
                artifact["pairs"],
            )

    for artifact in checkpoint["reports"].values():
        verify_file(
            ROOT / artifact["path"],
            artifact["sha256"],
        )

    verify_file(
        ROOT / "rust/representation/Cargo.lock",
        validation["cargo_lock_sha256"],
    )

    baseline = ROOT / "baseline/v1"

    for line in (baseline / "SHA256SUMS.txt").read_text().splitlines():
        if line.strip():
            expected, filename = line.split(maxsplit=1)

            verify_file(
                ROOT / filename.lstrip("*"),
                expected,
            )

    failed = sum(
        item["status"] == "failed"
        for item in checks
    )

    report = {
        "status": "passed" if failed == 0 else "failed",
        "total_checks": len(checks),
        "passed_checks": len(checks) - failed,
        "failed_checks": failed,
        "checks": checks,
    }

    path = VALIDATION / "integrity_report.json"

    path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print(json.dumps({
        key: value
        for key, value in report.items()
        if key != "checks"
    }, indent=4))

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
