"""Prepare a selection review record without authorizing test access."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


REQUIRED_INPUTS = {
    "benchmark_policy",
    "segmentation_policy",
    "dataset_freeze",
    "model_manifest",
    "artifact_checksums",
    "parity_report",
    "source_symmetry",
    "scientific_provenance",
    "validation_predictions",
    "validation_benchmarks",
    "validation_analysis",
    "pareto_results",
    "native_build_inventory",
}


def prepare_review(selection, evidence, output):
    if selection.get("split") != "primary_validation":
        raise ValueError("Invalid selection partition")

    if selection.get("test_used") is not False:
        raise ValueError("Test use is forbidden")

    if selection.get("selection_frozen") is not False:
        raise ValueError("Selection is already frozen")

    if selection.get("test_access_authorized") is not False:
        raise ValueError("Unexpected test authorization")

    if set(evidence) != REQUIRED_INPUTS:
        raise ValueError("Incomplete evidence inventory")

    inventory = {}

    for name, path in sorted(evidence.items()):
        path = Path(path)

        if not path.is_file():
            raise ValueError(f"Missing evidence: {name}")

        with path.open("rb") as stream:
            digest = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()

        inventory[name] = {
            "filename": path.name,
            "bytes": path.stat().st_size,
            "sha256": digest,
        }

    document = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "draft_pending_joint_review",
        "selection_frozen": False,
        "test_access_authorized": False,
        "test_used": False,
        "selection": selection,
        "evidence": inventory,
        "approvals": [],
        "official_selection": None,
    }

    with Path(output).open("x", encoding="utf-8") as stream:
        json.dump(
            document,
            stream,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )

        stream.write("\n")

    return document
