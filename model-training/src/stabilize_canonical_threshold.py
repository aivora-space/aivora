"""Apply the approved E09 canonical decision-boundary amendment."""

import argparse
import hashlib
import json
import shutil
import struct
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from native_export import (
    HEADER_SIZE,
    MAGIC,
    FORMAT,
    encode_artifact,
    require,
)
from parity_protocol import sha256_file

ROOT = Path(__file__).resolve().parents[1]

MODEL = "E09"
OLD_THRESHOLD = 0.458985298871994
NEW_THRESHOLD = 0.4586002379655838

EXPECTED_SOURCE_SHA = (
    "7b071f24a979b59d85566e4e289e5eea1d9ee8555ceefe2950d5ed8726d4f618"
)

EXPECTED_REVISED_SHA = (
    "aa34d4fff4afd8c5f06572c6bb64feaca2104878df84168d0a9be84f2ccb3a54"
)

EXPECTED_BASELINE_REPORT_SHA = (
    "6e5cbe9f64f1f19c08cba56a22de3e189617cc09ea20afc15de9c43e959d4486"
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def replace_threshold(model_id, original, threshold):
    require(original[:8] == MAGIC, "Invalid canonical magic")
    require(len(original) >= HEADER_SIZE + 32, "Truncated artifact")
    require(
        digest(original[:-32]) == original[-32:].hex(),
        "Embedded digest mismatch",
    )

    old_threshold = struct.unpack_from("<d", original, 48)[0]
    payload = original[HEADER_SIZE:-32]
    vocabulary = original[56:88]

    reconstructed = encode_artifact(
        model_id,
        payload,
        old_threshold,
        vocabulary,
    )

    require(
        reconstructed == original,
        "Noncanonical original artifact",
    )

    revised = encode_artifact(
        model_id,
        payload,
        threshold,
        vocabulary,
    )

    require(len(original) == len(revised), "Artifact size changed")
    require(original[:48] == revised[:48], "Header identity changed")
    require(original[56:-32] == revised[56:-32], "Parameters changed")
    require(
        original[HEADER_SIZE:-32] == revised[HEADER_SIZE:-32],
        "Learned parameter bytes changed",
    )
    require(
        struct.unpack_from("<d", revised, 48)[0] == threshold,
        "Threshold serialization mismatch",
    )

    return revised


def validate_proposal(proposal):
    require(proposal["model"] == MODEL, "Unexpected model")
    require(proposal["split"] == "primary_validation", "Invalid split")
    require(proposal["test_used"] is False, "Test access detected")
    require(proposal["rows"] == 9579, "Invalid population")
    require(proposal["original_threshold"] == OLD_THRESHOLD, "Old threshold mismatch")
    require(proposal["proposed_threshold"] == NEW_THRESHOLD, "Unapproved threshold")
    require(proposal["weights_modified"] is False, "Weights modified")
    require(proposal["historical_classification_changes"] == 0, "Decisions changed")
    require(proposal["original_artifact_sha256"] == EXPECTED_SOURCE_SHA, "Source mismatch")
    require(proposal["proposed_artifact_sha256"] == EXPECTED_REVISED_SHA, "Revised mismatch")

    bounds = proposal["source_bounds"]

    require(
        set(bounds) == {"archived", "reconstructed", "native"},
        "Incomplete score sources",
    )

    lower = max(item["highest_negative"] for item in bounds.values())
    upper = min(item["lowest_positive"] for item in bounds.values())

    require(lower == proposal["common_lower_bound_exclusive"], "Lower bound mismatch")
    require(upper == proposal["common_upper_bound_inclusive"], "Upper bound mismatch")
    require(lower < NEW_THRESHOLD < upper, "Unsafe threshold")

    margin = min(NEW_THRESHOLD - lower, upper - NEW_THRESHOLD)

    require(margin > 0, "No safety margin")
    require(margin == proposal["minimum_safety_margin"], "Margin mismatch")

    return lower, upper, margin


def migrate_approved(proposal_path, baseline_report):
    proposal_path = Path(proposal_path)
    baseline_report = Path(baseline_report)

    source = ROOT / "deployment-canonical"
    destination = ROOT / "deployment-canonical-v2"

    inventory_path = ROOT / "src/g4_reference_inventory.json"
    revised_inventory_path = ROOT / "src/g4_reference_inventory_v2.json"

    require(not destination.exists(), "Destination already exists")
    require(not revised_inventory_path.exists(), "Revised inventory already exists")

    proposal = json.loads(proposal_path.read_text())
    lower, upper, margin = validate_proposal(proposal)

    require(
        sha256_file(baseline_report) == EXPECTED_BASELINE_REPORT_SHA,
        "Baseline report mismatch",
    )

    require(
        proposal["baseline_parity_report_sha256"] == EXPECTED_BASELINE_REPORT_SHA,
        "Proposal report identity mismatch",
    )

    inventory = json.loads(inventory_path.read_text())
    manifest = json.loads((source / "model_manifest.json").read_text())

    require(manifest["format"] == FORMAT, "Unexpected manifest format")
    require(manifest["test_used"] is False, "Test used")
    require(set(manifest["models"]) == set(inventory), "Model inventory mismatch")

    originals = {}

    for model_id, entry in sorted(inventory.items()):
        path = source / f"{model_id}.bin"
        data = path.read_bytes()

        require(digest(data) == entry["canonical_sha256"], "Original artifact mismatch")
        require(manifest["models"][model_id]["sha256"] == digest(data), "Manifest mismatch")
        require(
            struct.unpack_from("<d", data, 48)[0] == entry["threshold"],
            "Original threshold mismatch",
        )

        originals[model_id] = data

    vocabulary = source / "vocabulary.json"
    vocabulary_sha = sha256_file(vocabulary)

    require(
        vocabulary_sha ==
        "0aa71aa95d3ddeae44ad5ea83f36c2a52aab93b25f0acb7d01a70bf9a2b021f1",
        "Frozen vocabulary mismatch",
    )

    entry = inventory[MODEL]

    require(entry["threshold"] == OLD_THRESHOLD, "Inventory threshold mismatch")

    run = ROOT / "runs" / entry["run_id"]

    for filename, expected in entry["files"].items():
        require(
            sha256_file(run / filename) == expected,
            f"Original reference mismatch: {filename}",
        )

    archived = np.load(
        run / "validation_scores.npy",
        allow_pickle=False,
    )

    require(archived.shape == (9579,), "Invalid archived scores")
    require(np.isfinite(archived).all(), "Nonfinite scores")

    require(
        np.array_equal(
            archived >= OLD_THRESHOLD,
            archived >= NEW_THRESHOLD,
        ),
        "Historical classification changed",
    )

    revised = replace_threshold(
        MODEL,
        originals[MODEL],
        NEW_THRESHOLD,
    )

    require(digest(revised) == EXPECTED_REVISED_SHA, "Unexpected revised artifact")

    amendment = {
        "schema_version": 1,
        "amendment_id": "E09-CANONICAL-THRESHOLD-01",
        "status": "approved_pending_revalidation",
        "approval_recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "approval_source": "Joint team approval communicated by the research owner",
        "model": MODEL,
        "run_id": entry["run_id"],
        "split": "primary_validation",
        "test_used": False,
        "validation_rows": 9579,
        "original_threshold": OLD_THRESHOLD,
        "revised_threshold": NEW_THRESHOLD,
        "common_lower_bound_exclusive": lower,
        "common_upper_bound_inclusive": upper,
        "minimum_safety_margin": margin,
        "original_artifact_sha256": EXPECTED_SOURCE_SHA,
        "revised_artifact_sha256": EXPECTED_REVISED_SHA,
        "original_manifest_sha256": sha256_file(source / "model_manifest.json"),
        "original_inventory_sha256": sha256_file(inventory_path),
        "proposal_sha256": sha256_file(proposal_path),
        "baseline_parity_report_sha256": EXPECTED_BASELINE_REPORT_SHA,
        "learned_parameters_sha256": digest(originals[MODEL][HEADER_SIZE:-32]),
        "weights_modified": False,
        "historical_classification_changes": 0,
        "other_models_modified": False,
        "unseen_classifications_may_change": True,
    }

    revised_inventory = json.loads(json.dumps(inventory))
    revised_inventory[MODEL]["canonical_sha256"] = EXPECTED_REVISED_SHA
    revised_inventory[MODEL]["threshold"] = NEW_THRESHOLD

    metadata = manifest["models"][MODEL]

    metadata["sha256"] = EXPECTED_REVISED_SHA
    metadata["threshold"] = NEW_THRESHOLD
    metadata["optimized_metrics"]["threshold"] = NEW_THRESHOLD
    metadata["canonical_threshold_amendment"] = amendment

    manifest["deployment_revision"] = 2
    manifest["canonical_threshold_amendment"] = amendment

    destination.mkdir(exist_ok=False)

    try:
        for model_id, data in originals.items():
            output = revised if model_id == MODEL else data
            (destination / f"{model_id}.bin").write_bytes(output)

        shutil.copyfile(
            vocabulary,
            destination / "vocabulary.json",
        )

        write_json(destination / "model_manifest.json", manifest)
        write_json(destination / "threshold_amendment.json", amendment)

        files = sorted(
            path for path in destination.iterdir()
            if path.is_file()
        )

        with (destination / "artifacts.sha256").open("x") as stream:
            for path in files:
                stream.write(f"{sha256_file(path)}  {path.name}\n")

        write_json(revised_inventory_path, revised_inventory)

    except BaseException:
        shutil.rmtree(destination)
        revised_inventory_path.unlink(missing_ok=True)
        raise

    for model_id, original in originals.items():
        require(
            (source / f"{model_id}.bin").read_bytes() == original,
            "Original deployment modified",
        )

        if model_id != MODEL:
            require(
                (destination / f"{model_id}.bin").read_bytes() == original,
                "Unrelated model modified",
            )

    print(json.dumps(amendment, indent=2))
    print("ORIGINAL_DEPLOYMENT_PRESERVED=PASS")
    print("LEARNED_PARAMETERS_IDENTITY=PASS")
    print("UNRELATED_MODELS_IDENTITY=PASS")
    print("HISTORICAL_DECISIONS_PRESERVED=PASS")
    print("E09_CANONICAL_AMENDMENT=PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", required=True, type=Path)
    parser.add_argument("--baseline-report", required=True, type=Path)
    args = parser.parse_args()

    migrate_approved(args.proposal, args.baseline_report)


if __name__ == "__main__":
    main()
