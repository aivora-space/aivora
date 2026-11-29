import json
import hashlib
import subprocess

from pathlib import Path
from datetime import datetime, timezone

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data-cleaning/data/interim"
REPORTS = ROOT / "data-cleaning/reports/validation_v2"

SPLITS = ("train", "validation", "test")

COHORTS = {
    "primary": (
        "poolc_syntax_v2",
        "validated",
    ),
    "sensitivity": (
        "poolc_sensitivity_v2",
        "sensitivity",
    ),
}


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    cohorts = {}

    for name, (directory, prefix) in COHORTS.items():
        splits = {}

        for split in SPLITS:
            path = DATA / directory / f"{prefix}_{split}.parquet"

            parquet = pq.ParquetFile(path)

            splits[split] = {
                "path": str(path.relative_to(ROOT)),
                "pairs": parquet.metadata.num_rows,
                "columns": parquet.metadata.num_columns,
                "sha256": sha256_file(path),
            }

        cohorts[name] = {
            "splits": splits,
            "total_pairs": sum(
                item["pairs"] for item in splits.values()
            ),
        }

    reports = {}

    for name in (
        "validation_manifest.json",
        "leakage_report.json",
        "sensitivity_report.json",
        "dataset_statistics.json",
        "label_audit_manifest.json",
    ):
        path = REPORTS / name

        reports[name] = {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256_file(path),
        }

    manifest = {
        "project": "Aivora Sovereign Engine V2",
        "phase": 4,
        "status": "provisional_validated",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_revision": "c90e5302f9a4d306bacf278c08c043d5d7fa3e81",
        "rust_version": subprocess.check_output(
            ["rustc", "--version"],
            cwd=ROOT / "rust/representation",
            text=True,
        ).strip(),
        "parser_version": "0.4.0",
        "cohorts": cohorts,
        "reports": reports,
        "dataset_frozen": False,
        "training_started": False,
        "pending": [
            "canonical_ast_projection",
            "ast_depth_and_node_limits",
            "structural_extractor_coverage",
            "human_label_review",
            "dataset_permissions_verification",
            "final_cohort_freeze",
        ],
    }

    path = REPORTS / "dataset_checkpoint.json"

    content = json.dumps(manifest, indent=4)

    path.write_text(content, encoding="utf-8")

    print(content)


if __name__ == "__main__":
    main()
