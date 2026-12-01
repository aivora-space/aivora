import argparse
import copy
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import joblib
import numpy as np
import psutil
import torch

from torch import nn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
)
from threadpoolctl import threadpool_limits

from dataset import FrozenDataset
from models import MODEL_REGISTRY, create_model


ROOT = Path(__file__).resolve().parents[1]

POLICY = json.loads(
    (ROOT / "config/experiment_policy.json").read_text()
)


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )

    temporary.replace(path)


def metrics(y, scores):
    scores = np.asarray(scores, dtype=np.float64)

    if not np.isfinite(scores).all():
        raise RuntimeError("Nonfinite predictions")

    if not ((scores >= 0) & (scores <= 1)).all():
        raise RuntimeError("Invalid probability range")

    predictions = scores >= 0.5

    return {
        "average_precision": float(
            average_precision_score(y, scores)
        ),
        "roc_auc": float(roc_auc_score(y, scores)),
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "log_loss": float(log_loss(y, scores, labels=[0, 1])),
        "evaluation_threshold": 0.5,
    }


def make_tensors(data, family, device):
    if family == "cnn":
        values = [
            data.a,
            data.b,
            data.mask_a,
            data.mask_b,
        ]
    else:
        values = [
            data.x.astype(np.float32, copy=False)
        ]

    inputs = tuple(
        torch.from_numpy(np.ascontiguousarray(v)).to(device)
        for v in values
    )

    labels = torch.from_numpy(
        data.y.astype(np.float32)
    ).to(device)

    return inputs, labels


def batches(inputs, labels, indices, batch_size):
    for start in range(0, len(indices), batch_size):
        selected = indices[start:start + batch_size]

        yield (
            tuple(x[selected] for x in inputs),
            labels[selected],
        )


@torch.no_grad()
def evaluate(model, inputs, labels, batch_size):
    model.eval()

    device = labels.device

    indices = torch.arange(len(labels), device=device)

    total_loss = 0.0
    outputs = []

    for values, target in batches(
        inputs, labels, indices, batch_size
    ):
        logits = model(*values)

        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, target, reduction="sum"
        )

        total_loss += float(loss.item())

        outputs.append(torch.sigmoid(logits).cpu().numpy())

    scores = np.concatenate(outputs)

    return total_loss / len(labels), scores


def fit_neural(
    model,
    family,
    training,
    validation,
    config,
    seed,
    directory,
):
    device = torch.device(
        "cuda:0" if family == "cnn" else "cpu"
    )

    if family == "cnn" and not torch.cuda.is_available():
        raise RuntimeError("CNN requires CUDA")

    torch.set_num_threads(4)

    torch.use_deterministic_algorithms(True)

    limits = POLICY["families"][family]

    batch_size = limits["batch_size"]
    maximum_epochs = limits["maximum_epochs"]
    patience = limits["patience"]

    model.to(device)

    train_x, train_y = make_tensors(training, family, device)
    val_x, val_y = make_tensors(validation, family, device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.get("learning_rate", 0.001),
        weight_decay=config.get("weight_decay", 0.0),
    )

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    best_loss = float("inf")
    best_state = None
    best_epoch = None
    stale_epochs = 0
    history = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, maximum_epochs + 1):
        start = time.monotonic()

        model.train()

        indices = torch.randperm(
            len(train_y),
            generator=generator,
            device=device,
        )

        train_loss = torch.zeros((), device=device)

        for values, target in batches(
            train_x, train_y, indices, batch_size
        ):
            optimizer.zero_grad(set_to_none=True)

            logits = model(*values)

            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, target
            )

            loss.backward()
            optimizer.step()

            train_loss += loss.detach() * len(target)

        val_loss, scores = evaluate(
            model, val_x, val_y, batch_size
        )

        training_loss = float(
            train_loss.item() / len(train_y)
        )

        if not np.isfinite([training_loss, val_loss]).all():
            raise RuntimeError("Nonfinite training loss")

        record = {
            "epoch": epoch,
            "train_loss": training_loss,
            "validation_loss": val_loss,
            "validation_ap": float(
                average_precision_score(validation.y, scores)
            ),
            "seconds": time.monotonic() - start,
        }

        history.append(record)

        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0

            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

            temporary = directory / "checkpoint.tmp"

            torch.save(best_state, temporary)

            temporary.replace(directory / "checkpoint.pt")
        else:
            stale_epochs += 1

        atomic_json(directory / "history.json", history)

        print(json.dumps(record), flush=True)

        if stale_epochs >= patience:
            break

    if best_state is None:
        raise RuntimeError("No successful checkpoint")

    model.load_state_dict(best_state)

    _, scores = evaluate(model, val_x, val_y, batch_size)

    peak_vram = (
        torch.cuda.max_memory_allocated()
        if device.type == "cuda"
        else 0
    )

    return scores, {
        "device": str(device),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "peak_allocated_vram_bytes": peak_vram,
        "parameter_count": sum(
            p.numel() for p in model.parameters()
        ),
    }


def run(args):
    start = time.monotonic()

    config = json.loads(args.config)

    directory = Path(args.output).resolve()
    directory.mkdir(parents=True, exist_ok=False)

    dataset = FrozenDataset()

    family, dimension = MODEL_REGISTRY[args.model]

    if family == "cnn":
        training = dataset.sequences("train")
        validation = dataset.sequences("validation")
    else:
        training = dataset.numerical(args.model, "train")
        validation = dataset.numerical(args.model, "validation")

    if set(training.hashes) & set(validation.hashes):
        raise RuntimeError("Cross-partition pair overlap")

    model = create_model(
        args.model,
        config=config,
        seed=args.seed,
    )

    if family in ("lr", "gb"):
        with threadpool_limits(limits=4):
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(training.x, training.y)

            scores = model.predict_proba(validation.x)[:, 1]

        joblib.dump(
            model,
            directory / "model.joblib",
        )

        details = {
            "device": "cpu",
            "input_dimension": dimension,
        }
    else:
        scores, details = fit_neural(
            model,
            family,
            training,
            validation,
            config,
            args.seed,
            directory,
        )

    scores = np.asarray(scores, dtype=np.float64)

    np.save(directory / "validation_scores.npy", scores)

    atomic_json(
        directory / "validation_identity.json",
        list(validation.hashes),
    )

    result = {
        "status": "completed",
        "model": args.model,
        "family": family,
        "seed": args.seed,
        "configuration": config,
        "training_rows": len(training.y),
        "validation_rows": len(validation.y),
        "metrics": metrics(validation.y, scores),
        "details": details,
        "elapsed_seconds": time.monotonic() - start,
        "final_rss_bytes": psutil.Process().memory_info().rss,
    }

    atomic_json(directory / "result.json", result)

    print(json.dumps(result, indent=2), flush=True)

    print("G4_TRAINING_RUN=PASS", flush=True)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=sorted(MODEL_REGISTRY),
        required=True,
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="{}")
    parser.add_argument("--output", required=True)

    run(parser.parse_args())


if __name__ == "__main__":
    main()
