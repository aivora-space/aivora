"""Independent wire-format and fitted-model export fixtures."""

import hashlib
import struct

import numpy as np
import pytest

from models import MODEL_REGISTRY, create_model
from native_export import (
    FORMAT, VOCABULARY_DIGEST, encode_artifact, schema_digest, serialize,
    write_artifact,
)


@pytest.fixture(scope="module", params=sorted(MODEL_REGISTRY))
def fitted(request):
    model_id = request.param
    family, inputs = MODEL_REGISTRY[model_id]
    model = create_model(model_id)
    if family in ("lr", "gb"):
        x = np.random.default_rng(42).random((100, inputs))
        model.fit(x, (x[:, 0] > 0.5).astype(np.uint8))
    else:
        model = model.state_dict()
    return model_id, model


def test_wire_header(fitted):
    model_id, model = fitted
    data = serialize(model_id, model, 0.5)
    number = int(model_id[1:])
    family, dimension = MODEL_REGISTRY[model_id]
    assert data[:8] == b"AIVORAML"
    assert struct.unpack_from("<III", data, 8) == (1, 1, 1)
    assert data[20:24] == bytes((number, (number - 1) % 3 if number < 10 else 3,
                                (number - 1) // 3, 2 if family in ("lr", "gb") else 1))
    features, count, offset, length, threshold = struct.unpack_from("<IIQQd", data, 24)
    assert features == (0 if family == "cnn" else dimension)
    assert (offset, length, threshold) == (128, len(data) - 160, 0.5)
    assert data[56:88] == (VOCABULARY_DIGEST if family == "cnn" else bytes(32))
    assert data[88:120] == schema_digest()
    assert data[120:128] == bytes(8)
    assert data[-32:] == hashlib.sha256(data[:-32]).digest()
    sizes = {"E01": 256, "E04": 256, "E07": 344, "E03": 1508,
             "E06": 1508, "E09": 2212, "E10": 14756}
    if family == "gb":
        trees = model.estimators_[:, 0]
        nodes = sum(tree.tree_.node_count for tree in trees)
        assert count == nodes + 2
        assert len(data) == 180 + 4 * len(trees) + 24 * nodes
    else:
        assert len(data) == sizes[model_id]
        assert count * (8 if family == "lr" else 4) == length
    assert serialize(model_id, model, 0.5) == data


def test_independent_logistic_fixture():
    payload = struct.pack("<12d", *([-0.0] * 11), 0.25)
    expected_header = bytearray(128)
    expected_header[:8] = b"AIVORAML"
    struct.pack_into("<III", expected_header, 8, 1, 1, 1)
    expected_header[20:24] = bytes((1, 0, 0, 2))
    struct.pack_into("<IIQQd", expected_header, 24, 11, 12, 128, 96, 0.5)
    expected_header[88:120] = hashlib.sha256(
        b"AIVORA-SCHEMA-01\0"
        + struct.pack("<Q", len(b"aivora-inference-2026-11-30"))
        + b"aivora-inference-2026-11-30"
        + struct.pack("<Q", len(b"aivora-representation-2026-11-29"))
        + b"aivora-representation-2026-11-29"
    ).digest()
    body = bytes(expected_header) + payload
    assert encode_artifact("E01", payload, 0.5) == body + hashlib.sha256(body).digest()


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        encode_artifact("E01", bytes(96), threshold)


@pytest.mark.parametrize("payload", [bytes(95), bytes(97), struct.pack("<d", float("nan")) + bytes(88)])
def test_invalid_logistic_payload(payload):
    with pytest.raises(ValueError):
        encode_artifact("E01", payload, 0.5)


def test_padding_and_vocabulary():
    state = create_model("E10").state_dict()
    state["embedding.weight"][0, 0] = 1.0
    with pytest.raises(ValueError):
        serialize("E10", state, 0.5)
    with pytest.raises(ValueError):
        encode_artifact("E01", bytes(96), 0.5, VOCABULARY_DIGEST)
    with pytest.raises(ValueError):
        encode_artifact("E10", bytes(14596), 0.5, bytes(32))


def test_mlp_parameter_order():
    state = create_model("E03").state_dict()
    expected = b"".join(state[name].numpy().astype("<f4").tobytes() for name in (
        "network.0.weight", "network.0.bias", "network.2.weight", "network.2.bias",
        "network.4.weight", "network.4.bias",
    ))
    assert serialize("E03", state, 0.5)[128:-32] == expected
    state["network.0.weight"] = state["network.0.weight"].double()
    with pytest.raises(ValueError):
        serialize("E03", state, 0.5)


@pytest.mark.parametrize("left,right", [(0, 2), (1, 1), (1, 3)])
def test_invalid_tree(left, right):
    payload = struct.pack("<ddII", 0.0, 0.1, 1, 3)
    payload += struct.pack("<B3xIIId", 0, 0, left, right, 0.5)
    payload += struct.pack("<B3xIIId", 1, 0, 0, 0, -1.0) * 2
    with pytest.raises(ValueError):
        encode_artifact("E02", payload, 0.5)


def test_write_artifact(tmp_path):
    path = tmp_path / "E03.bin"
    state = create_model("E03").state_dict()
    metadata = write_artifact(path, "E03", state, 0.5)
    original = path.read_bytes()
    assert metadata["sha256"] == hashlib.sha256(original).hexdigest()
    assert metadata["format"] == FORMAT
    with pytest.raises(ValueError):
        write_artifact(path, "E03", state, float("nan"))
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
