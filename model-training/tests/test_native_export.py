import struct

import numpy as np
import pytest

from models import MODEL_REGISTRY, create_model

from native_export import (
    serialize,
    HEADER_SIZE,
    MAGIC,
    VOCABULARY_DIGEST,
)


def trained_model(model_id):
    family, inputs = MODEL_REGISTRY[model_id]

    model = create_model(model_id)

    if family in ("lr", "gb"):
        rng = np.random.default_rng(42)

        x = rng.random((100, inputs))
        y = (x[:, 0] > 0.5).astype(np.uint8)

        model.fit(x, y)

        return model

    return model.state_dict()


@pytest.mark.parametrize(
    "model_id",
    sorted(MODEL_REGISTRY),
)
def test_native_header(model_id):
    data = serialize(
        model_id,
        trained_model(model_id),
        0.5,
    )

    header = struct.unpack(
        "<8sHBBId32s",
        data[:HEADER_SIZE],
    )

    magic, version, identifier, family, length, threshold, vocab = header

    assert magic == MAGIC
    assert version == 1
    assert identifier == int(model_id[1:])
    assert 1 <= family <= 4
    assert length == len(data) - HEADER_SIZE
    assert threshold == 0.5

    if model_id == "E10":
        assert vocab == VOCABULARY_DIGEST
    else:
        assert vocab == bytes(32)


@pytest.mark.parametrize(
    "model_id, expected",
    [
        ("E01", 152),
        ("E04", 152),
        ("E07", 240),
        ("E03", 1404),
        ("E06", 1404),
        ("E09", 2108),
        ("E10", 14652),
    ],
)
def test_native_artifact_size(model_id, expected):
    data = serialize(
        model_id,
        trained_model(model_id),
        0.5,
    )

    assert len(data) == expected


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_threshold(threshold):
    model = trained_model("E01")

    with pytest.raises(ValueError):
        serialize("E01", model, threshold)


def test_nonfinite_parameter():
    model = trained_model("E01")

    model.coef_[0, 0] = float("nan")

    with pytest.raises(ValueError):
        serialize("E01", model, 0.5)


def test_invalid_padding_embedding():
    state = trained_model("E10")

    state["embedding.weight"][0, 0] = 1.0

    with pytest.raises(ValueError):
        serialize("E10", state, 0.5)


def test_deterministic_serialization():
    state = trained_model("E10")

    first = serialize("E10", state, 0.5)
    second = serialize("E10", state, 0.5)

    assert first == second
