"""Restore original G4 checkpoints and evaluate without fitting."""
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.exceptions import InconsistentVersionWarning
import warnings

from models import MODEL_REGISTRY, create_model
from parity_protocol import sha256_file

INVENTORY = json.loads(Path(__file__).with_name(
    "g4_reference_inventory.json").read_text())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def reference_predictions(model_id, runs, data):
    """Return independent logits, regenerated scores and archived scores."""
    entry = INVENTORY[model_id]
    directory = Path(runs) / entry["run_id"]
    for name, digest in entry["files"].items():
        require(sha256_file(directory / name) == digest,
                f"{model_id}: reference digest mismatch: {name}")
    require(tuple(json.loads((directory / "validation_identity.json").read_text()))
            == data.hashes, f"{model_id}: validation order mismatch")
    archived = np.load(directory / "validation_scores.npy", allow_pickle=False)
    family, _ = MODEL_REGISTRY[model_id]
    if family in ("lr", "gb"):
        # Only deserialize the trusted, checksum-verified original checkpoint.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", InconsistentVersionWarning)
            model = joblib.load(directory / "model.joblib")
        version_warnings = [str(w.message) for w in caught]
        require(np.array_equal(model.classes_, [0, 1]), "Class order mismatch")
        logits = model.decision_function(data.x)
        scores = model.predict_proba(data.x)[:, 1]
    else:
        version_warnings = []
        model = create_model(model_id)
        state = torch.load(directory / "checkpoint.pt", map_location="cpu",
                           weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        logits, scores = [], []
        with torch.inference_mode():
            for start in range(0, len(data.y), 64):
                sl = slice(start, start+64)
                if family == "cnn":
                    result = model(*(torch.from_numpy(np.array(x[sl], copy=True))
                                     for x in (data.a, data.b, data.mask_a,
                                               data.mask_b)))
                else:
                    result = model(torch.from_numpy(data.x[sl].astype(np.float32)))
                logits.append(result.numpy().astype(np.float64))
                scores.append(torch.sigmoid(result).numpy().astype(np.float64))
        logits, scores = np.concatenate(logits), np.concatenate(scores)
    logits, scores = np.asarray(logits, dtype=np.float64), np.asarray(scores, dtype=np.float64)
    for values in (logits, scores, archived):
        require(values.shape == data.y.shape and np.isfinite(values).all(),
                f"{model_id}: invalid reference array")
    for values in (scores, archived):
        require(((values >= 0) & (values <= 1)).all(), "Invalid reference score")
    return logits, scores, archived, version_warnings
