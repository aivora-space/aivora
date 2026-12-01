import numpy as np
import pytest

from select_models import (
    select_threshold,
    threshold_metrics,
    select_seed,
)


def brute_force(y, scores):
    candidates = np.unique(
        np.concatenate([scores, [0.0, 1.0]])
    )

    def key(threshold):
        result = threshold_metrics(y, scores, threshold)

        return (
            result["f1"],
            result["recall"],
            -abs(threshold - 0.5),
            -threshold,
        )

    return max(candidates, key=key)


@pytest.mark.parametrize("seed", range(20))
def test_threshold_matches_brute_force(seed):
    rng = np.random.default_rng(seed)

    y = rng.integers(0, 2, 100, dtype=np.uint8)

    scores = np.round(rng.random(100), 2)

    assert select_threshold(y, scores) == brute_force(y, scores)


def test_perfect_classifier():
    y = np.array([0, 0, 1, 1], dtype=np.uint8)

    scores = np.array([0.1, 0.2, 0.8, 0.9])

    threshold = select_threshold(y, scores)

    assert threshold_metrics(y, scores, threshold)["f1"] == 1.0


def test_repeated_scores():
    y = np.array([0, 1, 0, 1], dtype=np.uint8)

    scores = np.full(4, 0.5)

    assert select_threshold(y, scores) == 0.5


def test_median_seed():
    winner = {
        "seeds": [42, 43, 44],
        "validation_ap": [0.92, 0.94, 0.93],
    }

    assert select_seed(winner) == 44


def test_seed_tie():
    winner = {
        "seeds": [42, 43, 44],
        "validation_ap": [0.93, 0.93, 0.93],
    }

    assert select_seed(winner) == 42


def test_single_seed():
    winner = {
        "seeds": [42],
        "validation_ap": [0.93],
    }

    assert select_seed(winner) == 42


def test_invalid_scores():
    y = np.array([0, 1], dtype=np.uint8)

    scores = np.array([0.1, np.nan])

    with pytest.raises(RuntimeError):
        select_threshold(y, scores)
