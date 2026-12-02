"""Regression tests for canonical threshold-only amendments."""

import hashlib
import struct

import pytest

from native_export import encode_artifact
from stabilize_canonical_threshold import replace_threshold


@pytest.fixture
def artifact():
    payload = struct.pack("<513f", *([0.125] * 513))
    return encode_artifact("E09", payload, 0.45)


def test_threshold_only_replacement(artifact):
    revised = replace_threshold("E09", artifact, 0.46)

    assert len(revised) == len(artifact)
    assert revised[:48] == artifact[:48]
    assert revised[56:-32] == artifact[56:-32]
    assert revised[128:-32] == artifact[128:-32]
    assert struct.unpack_from("<d", revised, 48)[0] == 0.46
    assert revised[-32:] == hashlib.sha256(revised[:-32]).digest()


def test_deterministic_replacement(artifact):
    assert (
        replace_threshold("E09", artifact, 0.46)
        == replace_threshold("E09", artifact, 0.46)
    )


def test_same_threshold_is_identical(artifact):
    assert replace_threshold("E09", artifact, 0.45) == artifact


@pytest.mark.parametrize(
    "threshold",
    [-0.01, 1.01, float("nan"), float("inf")],
)
def test_invalid_threshold(artifact, threshold):
    with pytest.raises(ValueError):
        replace_threshold("E09", artifact, threshold)


def test_corrupted_digest(artifact):
    corrupted = artifact[:-1] + bytes([artifact[-1] ^ 1])

    with pytest.raises(ValueError):
        replace_threshold("E09", corrupted, 0.46)


def test_wrong_experiment(artifact):
    with pytest.raises(ValueError):
        replace_threshold("E03", artifact, 0.46)


def test_truncated_artifact(artifact):
    with pytest.raises(ValueError):
        replace_threshold("E09", artifact[:40], 0.46)


def test_legacy_artifact_rejected():
    with pytest.raises(ValueError):
        replace_threshold("E09", b"AIVMOD01" + bytes(200), 0.46)


def test_noncanonical_resealed_header(artifact):
    corrupted = bytearray(artifact[:-32])
    corrupted[120] = 1
    corrupted = bytes(corrupted)
    corrupted += hashlib.sha256(corrupted).digest()

    with pytest.raises(ValueError):
        replace_threshold("E09", corrupted, 0.46)
