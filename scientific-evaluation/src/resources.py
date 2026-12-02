"""Summarize operational measurements without inventing missing values."""

import numpy as np


def latency_summary(values):
    array = np.asarray(values)

    if array.ndim != 1:
        raise ValueError("Invalid latency dimensions")

    if not len(array):
        return {
            "count": 0,
            "mean_ns": None,
            "median_ns": None,
            "p95_ns": None,
            "p99_ns": None,
            "minimum_ns": None,
            "maximum_ns": None,
        }

    if array.dtype.kind not in "iuf":
        raise ValueError("Invalid latency type")

    array = array.astype(np.float64)

    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError("Invalid latency value")

    return {
        "count": int(len(array)),
        "mean_ns": float(array.mean()),
        "median_ns": float(np.quantile(array, 0.50)),
        "p95_ns": float(np.quantile(array, 0.95)),
        "p99_ns": float(np.quantile(array, 0.99)),
        "minimum_ns": float(array.min()),
        "maximum_ns": float(array.max()),
    }


def rss_summary(values):
    if any(type(v) is not int or v <= 0 for v in values):
        raise ValueError("Invalid RSS measurement")

    if not values:
        return {
            "trials": 0,
            "maximum_peak_rss_bytes": None,
            "median_peak_rss_bytes": None,
        }

    return {
        "trials": len(values),
        "maximum_peak_rss_bytes": max(values),
        "median_peak_rss_bytes": float(np.median(values)),
    }
