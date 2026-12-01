import hashlib
import json
import statistics
from pathlib import Path

import joblib
import numpy as np
import torch

from dataset import FrozenDataset
from models import MODEL_REGISTRY
from native_export import write_artifact
from train import atomic_json, metrics


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUTPUT = ROOT / "artifacts/selected"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text())


def select_threshold(y, scores):
    y = np.asarray(y, dtype=np.uint8)
    scores = np.asarray(scores, dtype=np.float64)

    require(y.shape == scores.shape, "Shape mismatch")
    require(np.isin(y, [0, 1]).all(), "Invalid labels")
    require(np.isfinite(scores).all(), "Nonfinite scores")
    require(((scores >= 0) & (scores <= 1)).all(), "Invalid scores")

    positives = int(y.sum())

    require(positives > 0, "Missing positive labels")

    order = np.argsort(-scores, kind="stable")

    sorted_scores = scores[order]
    sorted_labels = y[order]

    boundaries = np.flatnonzero(
        np.r_[sorted_scores[:-1] != sorted_scores[1:], True]
    )

    cumulative_tp = np.cumsum(
        sorted_labels, dtype=np.int64
    )

    tp = cumulative_tp[boundaries]
    predicted = boundaries + 1

    candidates = []

    for threshold, true_positive, predicted_positive in zip(
        sorted_scores[boundaries], tp, predicted
    ):
        f1 = 2 * int(true_positive) / (
            int(predicted_positive) + positives
        )

        recall = int(true_positive) / positives

        candidates.append((
            float(f1),
            float(recall),
            float(threshold),
        ))

    for threshold in (0.0, 1.0):
        predictions = scores >= threshold

        true_positive = int(
            np.sum(predictions & (y == 1))
        )

        predicted_positive = int(predictions.sum())

        candidates.append((
            2 * true_positive / (predicted_positive + positives),
            true_positive / positives,
            threshold,
        ))

    best = max(
        candidates,
        key=lambda item: (
            item[0],
            item[1],
            -abs(item[2] - 0.5),
            -item[2],
        ),
    )

    return best[2]


def threshold_metrics(y, scores, threshold):
    predictions = scores >= threshold

    tp = int(np.sum(predictions & (y == 1)))
    fp = int(np.sum(predictions & (y == 0)))
    tn = int(np.sum(~predictions & (y == 0)))
    fn = int(np.sum(~predictions & (y == 1)))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn
        else 0.0
    )

    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / len(y),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def select_seed(winner):
    seeds = winner["seeds"]
    scores = winner["validation_ap"]

    median = statistics.median(scores)

    return min(
        zip(seeds, scores),
        key=lambda item: (
            abs(item[1] - median),
            item[0],
        ),
    )[0]


def main():
    report = read_json(RUNS / "hpo_report.json")
    ledger = read_json(RUNS / "compute_ledger.json")

    require(report["status"] == "completed", "HPO is incomplete")
    require(report["completed_fits"] == 92, "Incomplete fit population")
    require(len(ledger["runs"]) == 92, "Unexpected fit population")

    require(
        all(run["status"] == "completed" for run in ledger["runs"]),
        "Incomplete experimental run",
    )

    require(
        set(report["models"]) == set(MODEL_REGISTRY),
        "Incomplete model population",
    )

    require(not OUTPUT.exists(), "Selected output already exists")

    dataset = FrozenDataset()
    validation = dataset.numerical("E07", "validation")

    temporary = OUTPUT.with_name("selected.tmp")

    temporary.mkdir(parents=True, exist_ok=False)

    manifest = {
        "schema_version": 1,
        "format": "AIVORA-MODEL-01",
        "selection_partition": "primary_validation",
        "validation_rows": len(validation.y),
        "test_used": False,
        "hpo_report_sha256": hashlib.sha256(
            (RUNS / "hpo_report.json").read_bytes()
        ).hexdigest(),
        "models": {},
    }

    for model_id in sorted(MODEL_REGISTRY):
        family, _ = MODEL_REGISTRY[model_id]

        winner = report["models"][model_id]["confirmation"][0]

        config_id = winner["configuration_id"]
        seed = select_seed(winner)

        run_id = f"{model_id}-{config_id}-seed{seed}"
        directory = RUNS / run_id

        result = read_json(directory / "result.json")

        require(result["model"] == model_id, "Model mismatch")
        require(result["seed"] == seed, "Seed mismatch")
        require(result["status"] == "completed", "Incomplete run")

        require(
            result["configuration"] == winner["configuration"],
            "Configuration mismatch",
        )

        identities = read_json(
            directory / "validation_identity.json"
        )

        require(
            tuple(identities) == validation.hashes,
            "Validation identity mismatch",
        )

        scores = np.load(
            directory / "validation_scores.npy",
            allow_pickle=False,
        )

        require(
            scores.shape == validation.y.shape,
            "Prediction shape mismatch",
        )

        threshold = select_threshold(validation.y, scores)

        if family in ("lr", "gb"):
            trained_path = directory / "model.joblib"

            model = joblib.load(trained_path)
        else:
            trained_path = directory / "checkpoint.pt"

            model = torch.load(
                trained_path,
                map_location="cpu",
                weights_only=True,
            )

        metadata = write_artifact(
            temporary / f"{model_id}.bin",
            model_id,
            model,
            threshold,
        )

        metadata.update({
            "family": family,
            "run_id": run_id,
            "configuration_id": config_id,
            "configuration": winner["configuration"],
            "seed": seed,
            "confirmation_seeds": winner["seeds"],
            "confirmation_mean_ap": winner["mean_ap"],
            "confirmation_std_ap": winner["std_ap"],
            "validation_metrics": metrics(validation.y, scores),
            "optimized_metrics": threshold_metrics(
                validation.y, scores, threshold
            ),
            "training_artifact_sha256": hashlib.sha256(
                trained_path.read_bytes()
            ).hexdigest(),
        })

        manifest["models"][model_id] = metadata

        np.save(
            temporary / f"{model_id}.validation.npy",
            scores,
        )

        print(
            model_id,
            config_id,
            f"SEED={seed}",
            f"AP={metadata['validation_metrics']['average_precision']:.8f}",
            f"F1={metadata['optimized_metrics']['f1']:.8f}",
            f"THRESHOLD={threshold:.10f}",
            f"BYTES={metadata['bytes']}",
            flush=True,
        )

    atomic_json(
        temporary / "model_manifest.json",
        manifest,
    )

    temporary.rename(OUTPUT)

    print("SELECTED_MODELS", len(manifest["models"]))
    print("G4_MODEL_SELECTION_AND_EXPORT=PASS")


if __name__ == "__main__":
    main()
