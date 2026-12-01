import hashlib
import json
import shutil
import struct
from pathlib import Path

import numpy as np

from dataset import FrozenDataset
from select_models import threshold_metrics
from verify_parity import make_request, native_predict
from train import atomic_json


ROOT = Path(__file__).resolve().parents[1]
SELECTED = ROOT / "artifacts/selected"

BINARY = (
    ROOT.parent
    / "feature-extraction/aivora-sovereign-engine"
    / "target/release/aivora-parity"
)

BACKUP = ROOT / "artifacts/pre-stabilization"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    manifest_path = SELECTED / "model_manifest.json"
    report_path = SELECTED / "parity_report.json"

    manifest = json.loads(manifest_path.read_text())
    report = json.loads(report_path.read_text())

    require(
        report["total_predictions"] == 95790,
        "Unexpected prediction population",
    )

    require(
        report["total_numerical_failures"] == 0,
        "Numerical parity failure",
    )

    require(
        report["total_classification_mismatches"] == 1,
        "Unexpected mismatch population",
    )

    require(
        report["models"]["E10"]["classification_mismatches"] == 1,
        "Unexpected affected model",
    )

    require(
        hashlib.sha256(BINARY.read_bytes()).hexdigest()
        == report["binary_sha256"],
        "Parity executable changed",
    )

    metadata = manifest["models"]["E10"]

    artifact = SELECTED / metadata["filename"]

    original = artifact.read_bytes()

    original_sha256 = hashlib.sha256(original).hexdigest()

    require(
        original_sha256 == metadata["sha256"],
        "Artifact fingerprint mismatch",
    )

    old_threshold = metadata["threshold"]

    require(
        struct.unpack_from("<d", original, 16)[0]
        == old_threshold,
        "Threshold mismatch",
    )

    dataset = FrozenDataset()

    request, data = make_request("E10", dataset)

    reference = np.load(
        SELECTED / "E10.validation.npy",
        allow_pickle=False,
    )

    records = native_predict(
        BINARY,
        artifact,
        metadata,
        request,
    )

    native = records["score"]

    require(
        len(native) == len(reference) == len(data.y) == 9579,
        "Invalid population",
    )

    require(
        np.isfinite(reference).all(),
        "Invalid reference scores",
    )

    require(
        np.max(np.abs(reference - native)) <= 1e-5,
        "Numerical tolerance exceeded",
    )

    original_classes = reference >= old_threshold

    require(
        original_classes.any()
        and (~original_classes).any(),
        "Missing decision groups",
    )

    lower = max(
        float(reference[~original_classes].max()),
        float(native[~original_classes].max()),
    )

    upper = min(
        float(reference[original_classes].min()),
        float(native[original_classes].min()),
    )

    print("ORIGINAL_THRESHOLD", repr(old_threshold))
    print("LOWER_BOUND", repr(lower))
    print("UPPER_BOUND", repr(upper))
    print("FEASIBLE_INTERVAL_WIDTH", repr(upper - lower))

    require(
        lower < upper,
        "No common decision interval exists",
    )

    threshold = lower + (upper - lower) / 2

    require(
        lower < threshold < upper,
        "No representable interior threshold",
    )

    require(
        np.array_equal(
            reference >= threshold,
            original_classes,
        ),
        "Python decisions changed",
    )

    require(
        np.array_equal(
            native >= threshold,
            original_classes,
        ),
        "Native decisions do not match",
    )

    before = threshold_metrics(
        data.y, reference, old_threshold
    )

    after = threshold_metrics(
        data.y, reference, threshold
    )

    require(
        before == metadata["optimized_metrics"],
        "Original metrics mismatch",
    )

    for key in before:
        if key != "threshold":
            require(
                before[key] == after[key],
                f"Metric changed: {key}",
            )

    require(
        not BACKUP.exists(),
        "Original evidence backup already exists",
    )

    BACKUP.mkdir(parents=True)

    for path in (artifact, manifest_path, report_path):
        shutil.copy2(path, BACKUP / path.name)

    revised = bytearray(original)

    struct.pack_into("<d", revised, 16, threshold)

    require(
        revised[:16] == original[:16]
        and revised[24:] == original[24:],
        "Unexpected artifact mutation",
    )

    new_sha256 = hashlib.sha256(revised).hexdigest()

    metadata["threshold"] = threshold
    metadata["sha256"] = new_sha256
    metadata["optimized_metrics"] = after

    amendment = {
        "schema_version": 1,
        "model": "E10",
        "reason": "Cross-runtime decision boundary stabilization",
        "partition": "primary_validation",
        "test_used": False,
        "original_threshold": old_threshold,
        "stabilized_threshold": threshold,
        "lower_bound_exclusive": lower,
        "upper_bound_inclusive": upper,
        "original_artifact_sha256": original_sha256,
        "stabilized_artifact_sha256": new_sha256,
        "original_parity_report_sha256": hashlib.sha256(
            report_path.read_bytes()
        ).hexdigest(),
        "weights_modified": False,
        "python_classification_changes": 0,
        "expected_native_classification_mismatches": 0,
        "validation_rows": len(reference),
        "metrics_before": before,
        "metrics_after": after,
    }

    metadata["threshold_stabilization"] = amendment

    temporary = artifact.with_suffix(".tmp")

    temporary.write_bytes(revised)
    temporary.replace(artifact)

    atomic_json(manifest_path, manifest)

    atomic_json(
        SELECTED / "threshold_stabilization.json",
        amendment,
    )

    print(json.dumps(amendment, indent=2))

    print("G4_THRESHOLD_STABILIZATION=PASS")


if __name__ == "__main__":
    main()
