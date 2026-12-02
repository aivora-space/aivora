"""Independent absolute-error and classification acceptance rules."""
import numpy as np


def compare(native, logits, scores, archived, threshold, tolerance):
    """Apply absolute tolerances and exact classification agreement."""
    errors = {"logit": np.abs(native["logit"]-logits),
              "score": np.abs(native["score"]-scores),
              "historical_score": np.abs(native["score"]-archived),
              "reference_replay": np.abs(scores-archived)}
    stats = {key: {"max": float(e.max()), "mean": float(e.mean()),
                   "p99": float(np.quantile(e, .99)),
                   "outside_tolerance": int(np.count_nonzero(e > tolerance))}
             for key, e in errors.items()}
    mismatch = native["label"] != (scores >= threshold)
    historical = native["label"] != (archived >= threshold)
    bad = mismatch | historical
    for e in errors.values():
        bad |= e > tolerance
    return {"tolerance": tolerance, "errors": stats,
            "reference_class_mismatches": int(mismatch.sum()),
            "historical_class_mismatches": int(historical.sum()),
            "failing_row_indices": np.flatnonzero(bad).tolist(),
            "passed": not bool(bad.any())}

