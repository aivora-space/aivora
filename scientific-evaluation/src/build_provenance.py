"""Reconcile immutable G4 evidence and canonical scientific amendments."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy
import pandas
import pyarrow
import scipy
import sklearn
import torch

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "model-training"
G4 = ROOT / "docs/evidence/g4"
ENGINE = ROOT / "feature-extraction/aivora-sovereign-engine"

sys.path.insert(0, str(TRAINING / "src"))

from dataset import FrozenDataset, FREEZE_SHA, require
from parity_protocol import sha256_file

G4_COMMIT = "49850fa3a8bd8045a07870f806bf65ea8acf489d"
BASE_COMMIT = "b046f3d75423465cbd30c71db1ab79ca2407f300"


def read_json(path):
    return json.loads(path.read_text())


def command(*args):
    return subprocess.check_output(
        args, cwd=ROOT, text=True
    ).strip()


def historical_bytes(path):
    return subprocess.check_output(
        ["git", "show", f"{G4_COMMIT}:{path}"],
        cwd=ROOT,
    )


def historical_digest(path):
    return hashlib.sha256(historical_bytes(path)).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    require(not args.output.exists(), "Output already exists")

    evidence = args.evidence

    FrozenDataset()

    ledger_path = G4 / "final/compute_ledger.json"
    hpo_path = G4 / "final/hpo_report.json"
    final_path = G4 / "final/finalization_ledger.json"

    ledger = read_json(ledger_path)
    hpo = read_json(hpo_path)
    finalization = read_json(final_path)

    runs = ledger["runs"]

    require(len(runs) == 92, "Training fit count mismatch")
    require(len({run["run_id"] for run in runs}) == 92, "Duplicate run")
    require(hpo["status"] == "completed", "Incomplete HPO")
    require(hpo["completed_fits"] == 92, "HPO count mismatch")

    by_id = {run["run_id"]: run for run in runs}

    statuses = Counter(run["status"] for run in runs)

    require(statuses == {"completed": 92}, "Unexpected fit status")

    families = {}

    for run in runs:
        item = families.setdefault(
            run["family"],
            {
                "fits": 0,
                "charged_seconds": 0.0,
                "maximum_sampled_rss_bytes": 0,
            },
        )

        item["fits"] += 1
        item["charged_seconds"] += run["charged_seconds"]

        item["maximum_sampled_rss_bytes"] = max(
            item["maximum_sampled_rss_bytes"],
            run["peak_sampled_rss_bytes"],
        )

    exploration = sum(
        len(entry["exploration"])
        for entry in hpo["models"].values()
    )

    confirmation = sum(
        len(item["seeds"]) - 1
        for entry in hpo["models"].values()
        for item in entry["confirmation"]
    )

    require(exploration == 64, "Exploration count mismatch")
    require(confirmation == 28, "Confirmation count mismatch")
    require(exploration + confirmation == len(runs), "Fit reconciliation mismatch")

    require(
        sum(run["seed"] == 42 for run in runs) == exploration,
        "Exploration seed mismatch",
    )

    for model_id, entry in hpo["models"].items():
        for item in entry["exploration"]:
            run_id = f"{model_id}-{item['configuration_id']}-seed42"
            require(run_id in by_id, "Missing exploratory fit")

        for item in entry["confirmation"]:
            for seed in item["seeds"]:
                run_id = f"{model_id}-{item['configuration_id']}-seed{seed}"
                require(run_id in by_id, "Missing confirmation fit")

    training_seconds = (
        ledger["initial_setup_compute_seconds"]
        + sum(run["charged_seconds"] for run in runs)
    )

    final_seconds = sum(
        item["charged_seconds"] for item in finalization
    )

    total_seconds = training_seconds + final_seconds

    require(
        abs(training_seconds - hpo["charged_compute_seconds"]) <= 1e-8,
        "Charged compute mismatch",
    )

    policy = read_json(TRAINING / "config/experiment_policy.json")

    require(total_seconds <= policy["maximum_compute_seconds"], "Compute budget exceeded")

    protocol = {}

    for line in (G4 / "experimental_protocol.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        name = name.strip()

        historical = historical_digest(name)

        require(historical == expected, "Historical protocol mismatch: " + name)

        current = sha256_file(ROOT / name)

        protocol[name] = {
            "original_sha256": historical,
            "current_sha256": current,
            "changed_since_training": historical != current,
        }

    original_inventory = read_json(
        TRAINING / "src/g4_reference_inventory.json"
    )

    revised_inventory = read_json(
        TRAINING / "src/g4_reference_inventory_v2.json"
    )

    expected_inventory = json.loads(json.dumps(original_inventory))
    expected_inventory["E09"]["threshold"] = 0.4586002379655838
    expected_inventory["E09"]["canonical_sha256"] = (
        "aa34d4fff4afd8c5f06572c6bb64feaca2104878df84168d0a9be84f2ccb3a54"
    )

    require(revised_inventory == expected_inventory, "Unauthorized inventory change")

    references = {}

    for model_id, entry in sorted(original_inventory.items()):
        require(entry["run_id"] in by_id, "Unknown selected run")

        parts = entry["run_id"].split("-")
        configuration = parts[1]
        seed = int(parts[2].removeprefix("seed"))

        candidates = hpo["models"][model_id]["confirmation"]

        selected = sorted(
            candidates,
            key=lambda value: (
                -value["mean_ap"],
                value["complexity_proxy"],
                value["configuration_id"],
            ),
        )[0]

        require(selected["configuration_id"] == configuration, "Selected configuration mismatch")

        pairs = list(zip(selected["seeds"], selected["validation_ap"]))
        median = float(numpy.median(selected["validation_ap"]))

        representative = min(
            pairs,
            key=lambda value: (abs(value[1] - median), value[0]),
        )

        require(seed == representative[0], "Representative seed mismatch")

        verified = {}

        for filename, expected in entry["files"].items():
            path = TRAINING / "runs" / entry["run_id"] / filename

            actual = sha256_file(path)

            require(actual == expected, "Reference mismatch: " + str(path))

            verified[filename] = actual

        old_artifact = TRAINING / "deployment-canonical" / f"{model_id}.bin"
        new_artifact = TRAINING / "deployment-canonical-v2" / f"{model_id}.bin"

        require(
            sha256_file(old_artifact) == entry["canonical_sha256"],
            "Original canonical artifact mismatch",
        )

        require(
            sha256_file(new_artifact) == revised_inventory[model_id]["canonical_sha256"],
            "Revised artifact mismatch",
        )

        references[model_id] = {
            "run_id": entry["run_id"],
            "configuration_id": configuration,
            "representative_seed": seed,
            "mean_validation_ap": selected["mean_ap"],
            "sample_sd_validation_ap": (
                selected["std_ap"] if len(pairs) > 1 else None
            ),
            "representative_validation_ap": representative[1],
            "confirmation_seeds": selected["seeds"],
            "original_reference_files": verified,
            "legacy_sha256": entry["legacy_sha256"],
            "canonical_original_sha256": entry["canonical_sha256"],
            "canonical_revised_sha256": revised_inventory[model_id]["canonical_sha256"],
            "original_canonical_threshold": entry["threshold"],
            "revised_canonical_threshold": revised_inventory[model_id]["threshold"],
        }

    parity_path = evidence / "09-parity-canonical-v2.json"
    boundaries_path = evidence / "10-boundaries-and-encoded-symmetry.json"
    symmetry_path = evidence / "13-source-symmetry.json"

    parity = read_json(parity_path)
    boundaries = read_json(boundaries_path)
    symmetry = read_json(symmetry_path)

    require(parity["passed"] and parity["compared_predictions"] == 95790, "Parity incomplete")
    require(boundaries["boundary_passed"] and boundaries["boundary_cases"] == 60, "Boundary validation incomplete")
    require(boundaries["encoded_pair_symmetry_passed"], "Encoded symmetry incomplete")
    require(symmetry["status"] == "passed", "Source symmetry incomplete")
    require(symmetry["pairs_verified"] == 9579, "Source population mismatch")
    require(set(symmetry["models"]) == set(references), "Source model mismatch")

    for report in (parity, boundaries, symmetry):
        require(report["test_used"] is False, "Test access detected")

    manifest_path = TRAINING / "deployment-canonical-v2/model_manifest.json"
    manifest_sha = sha256_file(manifest_path)

    require(parity["manifest_sha256"] == manifest_sha, "Parity manifest mismatch")
    require(boundaries["manifest_sha256"] == manifest_sha, "Boundary manifest mismatch")
    require(symmetry["inputs"]["manifest_sha256"] == manifest_sha, "Symmetry manifest mismatch")

    require(
        symmetry["binaries"]["aivora-parity"] == parity["binary_sha256"],
        "Inference executable identity mismatch",
    )

    evidence_files = [
        ledger_path,
        hpo_path,
        final_path,
        TRAINING / "parity_report_canonical.json",
        TRAINING / "src/g4_reference_inventory.json",
        TRAINING / "src/g4_reference_inventory_v2.json",
        TRAINING / "deployment-canonical/model_manifest.json",
        manifest_path,
        TRAINING / "deployment-canonical-v2/threshold_amendment.json",
        TRAINING / "deployment-canonical-v2/artifacts.sha256",
        evidence / "05-parity-wsl-original.json",
        evidence / "06-e09-stabilization-proposal.json",
        parity_path,
        boundaries_path,
        symmetry_path,
    ]

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "technical_evidence_reconciled",
        "review_status": "pending_team_review",
        "test_used": False,
        "dataset_freeze_sha256": FREEZE_SHA,
        "original_g4_commit": G4_COMMIT,
        "canonical_integration_commit": BASE_COMMIT,
        "current_base_commit": command("git", "rev-parse", "HEAD"),
        "branch": command("git", "branch", "--show-current"),
        "training": {
            "historical_proposed_fits": 189,
            "reduced_protocol_fits": policy["maximum_planned_fits"],
            "executed_fits": len(runs),
            "exploratory_fits": exploration,
            "additional_confirmation_fits": confirmation,
            "fit_statuses": dict(statuses),
            "families": families,
            "initial_setup_estimate_seconds": ledger["initial_setup_compute_seconds"],
            "training_charged_seconds": training_seconds,
            "finalization_charged_seconds": final_seconds,
            "total_charged_seconds": total_seconds,
            "maximum_compute_seconds": policy["maximum_compute_seconds"],
            "budget_utilization": total_seconds / policy["maximum_compute_seconds"],
            "finalization_events": finalization,
        },
        "historical_protocol": protocol,
        "selected_references": references,
        "amendments": {
            "E10": {
                "original_threshold": 0.4819321930408478,
                "revised_threshold": 0.48151377759127,
                "post_hoc_validation_stabilization": True,
            },
            "E09": read_json(
                TRAINING / "deployment-canonical-v2/threshold_amendment.json"
            ),
        },
        "verification_environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scipy": scipy.__version__,
            "pyarrow": pyarrow.__version__,
            "sklearn": sklearn.__version__,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "rustc": command("rustc", "-Vv"),
            "cargo": command("cargo", "--version"),
            "cpu": command("lscpu"),
            "cargo_lock_sha256": sha256_file(ENGINE / "Cargo.lock"),
            "python_lock_sha256": sha256_file(TRAINING / "requirements.lock.txt"),
            "parity_binary_sha256": parity["binary_sha256"],
        },
        "historical_macos_environment": read_json(
            TRAINING / "parity_report_canonical.json"
        )["environment"],
        "evidence_sha256": {
            str(path.relative_to(ROOT))
            if path.is_relative_to(ROOT)
            else "external_evidence/" + path.name:
            sha256_file(path)
            for path in evidence_files
        },
        "limitations": [
            "Four baseline fits preceded the complete HPO grid freeze.",
            "The original larger research protocol was reduced to 92 fits.",
            "Historical timing of protocol approval requires documentary reconciliation.",
            "Gradient boosting tie-breaking used a maximum-node complexity proxy.",
            "Logistic regression used one seed.",
            "Neural stability was evaluated using only three confirmation seeds.",
            "Family-specific compute allocations were not independently enforced.",
            "The initial 60-second setup charge was estimated.",
            "Engineering and compilation costs were not exhaustively charged.",
            "Sampled host RSS was not a continuous memory measurement.",
            "Allocated CUDA memory did not represent total device utilization.",
            "The proposed GPU memory ceiling was not independently enforced.",
            "E09 and E10 thresholds were stabilized after observing validation parity failures.",
            "Equivalent validation decisions do not guarantee unchanged unseen decisions.",
            "Validation metrics are subject to model-selection optimism.",
            "Similarity scores are not established calibrated plagiarism probabilities.",
            "Statistical superiority has not been established.",
            "Operational latency, memory and distribution size remain unmeasured.",
            "Current WSL verification environment is not independent proof of the historical training environment.",
            "Canonical v2 parity on macOS remains pending.",
            "Public distribution authorization remains pending.",
        ],
    }

    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")

    print("HISTORICAL_PROTOCOL_FILES", len(protocol))
    print("EXPLORATORY_FITS", exploration)
    print("CONFIRMATION_FITS", confirmation)
    print("COMPLETED_TRAINING_FITS", len(runs))

    for family, item in sorted(families.items()):
        print(family, json.dumps(item))

    print("TRAINING_CHARGED_SECONDS", training_seconds)
    print("FINALIZATION_CHARGED_SECONDS", final_seconds)
    print("TOTAL_G4_CHARGED_SECONDS", total_seconds)
    print("COMPUTE_BUDGET_UTILIZATION", total_seconds / policy["maximum_compute_seconds"])
    print("SELECTED_REFERENCES_VERIFIED", len(references))
    print("EVIDENCE_FILES_HASHED", len(evidence_files))
    print("PROVENANCE_REPORT", args.output)
    print("TEST_USED=NO")
    print("L2_TECHNICAL_PROVENANCE=PASS")


if __name__ == "__main__":
    main()
