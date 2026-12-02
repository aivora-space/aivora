"""Compare the frozen primary validation cohort against original G4 models."""
import argparse
import json
import platform
import struct
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sklearn
import torch

from dataset import FrozenDataset, FREEZE_SHA
from native_export import FORMAT
from parity_protocol import (encode_numerical, encode_sequences, native_predict,
                             sha256_file)
from reference_predictions import INVENTORY, reference_predictions, require

ROOT = Path(__file__).resolve().parents[1]


from parity_comparison import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--deployment", type=Path, default=ROOT/"deployment-canonical")
    parser.add_argument("--output", type=Path, default=ROOT/"parity_report_canonical.json")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument(
        "--inventory-version",
        choices=("original", "v2"),
        default="original",
    )
    args = parser.parse_args()
    active_inventory = INVENTORY
    if args.inventory_version == "v2":
        inventory_path = ROOT / "src/g4_reference_inventory_v2.json"
        active_inventory = json.loads(inventory_path.read_text())
        expected = json.loads(json.dumps(INVENTORY))
        expected["E09"]["threshold"] = 0.4586002379655838
        expected["E09"]["canonical_sha256"] = (
            "aa34d4fff4afd8c5f06572c6bb64feaca2104878df84168d0a9be84f2ccb3a54"
        )
        require(
            active_inventory == expected,
            "Unauthorized inventory amendment",
        )
    require(not args.output.exists(), "Output already exists; choose a new report path")
    torch.set_num_threads(1)
    dataset = FrozenDataset()
    manifest_path = args.deployment/"model_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    require(manifest["format"] == FORMAT and manifest["test_used"] is False and
            manifest["selection_partition"] == "primary_validation" and
            manifest["validation_rows"] == 9579 and
            set(manifest["models"]) == set(INVENTORY), "Unexpected deployment manifest")
    vocabulary = args.deployment/"vocabulary.json"
    require(sha256_file(vocabulary) == dataset.manifest["artifacts"][
        "native_vocabulary/vocabulary.json"]["sha256"], "Vocabulary file mismatch")
    cohort = pq.read_table(dataset.verified_path("cohorts/primary_validation.parquet"),
                           columns=["pair_hash", "similar"])
    hashes = tuple(cohort["pair_hash"].to_pylist())
    labels = cohort["similar"].to_numpy()
    require(len(hashes) == len(set(hashes)) == 9579 and
            np.isin(labels, [0, 1]).all(), "Invalid cohort")
    report = {"schema_version": 1, "split": "primary_validation", "test_used": False,
              "freeze_sha256": FREEZE_SHA, "binary_sha256": sha256_file(args.binary),
              "manifest_sha256": sha256_file(manifest_path),
              "environment": {"python": platform.python_version(), "platform": platform.platform(),
                              "numpy": np.__version__, "sklearn": sklearn.__version__,
                              "torch": torch.__version__}, "models": {}}
    for model_id, entry in active_inventory.items():
        try:
            meta = manifest["models"][model_id]
            artifact = args.deployment/f"{model_id}.bin"
            require(meta["sha256"] == entry["canonical_sha256"] and
                    meta["run_id"] == entry["run_id"] and
                    meta["threshold"] == entry["threshold"], "Deployment identity mismatch")
            require(sha256_file(artifact) == entry["canonical_sha256"], "Artifact mismatch")
            threshold = entry["threshold"]
            require(struct.unpack_from("<d", artifact.read_bytes(), 48)[0] == threshold,
                    "Artifact threshold mismatch")
            if model_id == "E10":
                data = dataset.sequences("validation")
                request = encode_sequences(data.a, data.b, data.mask_a, data.mask_b,
                                           data.original_count_a, data.original_count_b)
            else:
                data = dataset.numerical(model_id, "validation")
                request = encode_numerical(model_id, data.x)
            require(data.hashes == hashes and np.array_equal(data.y, labels),
                    "Cohort alignment mismatch")
            logits, scores, archived, warnings = reference_predictions(
                model_id, ROOT/"runs", data)
            native = native_predict(args.binary, artifact, model_id,
                                    entry["canonical_sha256"], threshold, request,
                                    vocabulary if model_id == "E10" else None, args.timeout)
            tolerance = 1e-5 if model_id in ("E03", "E06", "E09", "E10") else 1e-8
            result = compare(native, logits, scores, archived, threshold, tolerance)
            result.update(rows=len(data.y), threshold=threshold,
                          artifact_sha256=entry["canonical_sha256"],
                          run_id=entry["run_id"], reference_warnings=warnings)
            result["failing_pair_hashes"] = [hashes[i] for i in result["failing_row_indices"]]
        except Exception as error:
            result = {"passed": False, "rows": 0, "error": f"{type(error).__name__}: {error}"}
        report["models"][model_id] = result
        print(model_id, "PASS" if result["passed"] else "FAIL", result.get("error", ""), flush=True)
    report["inventory_version"] = args.inventory_version
    report["inventory_sha256"] = sha256_file(
        ROOT / "src" / (
            "g4_reference_inventory_v2.json"
            if args.inventory_version == "v2"
            else "g4_reference_inventory.json"
        )
    )
    report["compared_predictions"] = sum(v["rows"] for v in report["models"].values())
    report["passed"] = (report["compared_predictions"] == 95790 and
                        all(v["passed"] for v in report["models"].values()))
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("VALIDATION_PARITY=" + ("PASS" if report["passed"] else "FAIL"))
    print("REPORT:", args.output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
