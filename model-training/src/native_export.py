import hashlib
import math
import struct
from pathlib import Path

import numpy as np

from models import MODEL_REGISTRY


MAGIC = b"AIVMOD01"
VERSION = 1
HEADER_SIZE = 56
MAX_ARTIFACT_SIZE = 256 * 1024

FAMILY_IDS = {
    "lr": 1,
    "gb": 2,
    "mlp": 3,
    "cnn": 4,
}

VOCABULARY_DIGEST = bytes.fromhex(
    "60d68c2a01c2f1f57ba5ca937af0d13a1ff445d19732688de964798d4e3852cc"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def array_bytes(values, shape, dtype):
    array = np.asarray(values, dtype=dtype)

    require(array.shape == shape, "Invalid tensor shape")
    require(np.isfinite(array).all(), "Nonfinite parameter")

    return array.tobytes(order="C")


def export_logistic(model, inputs):
    require(
        np.array_equal(model.classes_, [0, 1]),
        "Invalid class ordering",
    )

    require(
        model.n_features_in_ == inputs,
        "Invalid input dimension",
    )

    return (
        array_bytes(model.intercept_, (1,), "<f8")
        + array_bytes(model.coef_, (1, inputs), "<f8")
    )


def export_boosting(model, inputs):
    require(
        np.array_equal(model.classes_, [0, 1]),
        "Invalid class ordering",
    )

    require(
        model.n_features_in_ == inputs,
        "Invalid input dimension",
    )

    require(
        model.estimators_.shape[1] == 1,
        "Invalid boosting output dimension",
    )

    initial_scores = np.asarray(
        model._raw_predict_init(
            np.zeros((2, inputs), dtype=np.float32)
        ),
        dtype=np.float64,
    )

    require(
        initial_scores.shape == (2, 1),
        "Invalid initial score shape",
    )

    require(
        np.isfinite(initial_scores).all(),
        "Nonfinite initial score",
    )

    require(
        initial_scores[0, 0] == initial_scores[1, 0],
        "Initial score is not constant",
    )

    initial = float(initial_scores[0, 0])

    trees = model.estimators_[:, 0]

    require(
        1 <= len(trees) <= 128,
        "Invalid tree count",
    )

    learning_rate = float(model.learning_rate)

    require(
        math.isfinite(learning_rate)
        and 0 < learning_rate <= 1,
        "Invalid learning rate",
    )

    payload = bytearray(
        struct.pack(
            "<ddH",
            initial,
            learning_rate,
            len(trees),
        )
    )

    for estimator in trees:
        tree = estimator.tree_

        require(
            1 <= tree.node_count <= 31,
            "Invalid node count",
        )

        require(
            tree.max_depth <= 4,
            "Invalid tree depth",
        )

        payload.extend(
            struct.pack("<H", tree.node_count)
        )

        for index in range(tree.node_count):
            left = int(tree.children_left[index])
            right = int(tree.children_right[index])

            if left == -1 and right == -1:
                feature = -1
                left = 65535
                right = 65535
                threshold = 0.0
                value = float(
                    tree.value[index, 0, 0]
                )
            else:
                feature = int(tree.feature[index])

                require(
                    0 <= feature < inputs,
                    "Invalid split feature",
                )

                require(
                    index < left < tree.node_count
                    and index < right < tree.node_count
                    and left != right,
                    "Invalid child reference",
                )

                threshold = float(tree.threshold[index])
                value = 0.0

            require(
                math.isfinite(threshold)
                and math.isfinite(value),
                "Nonfinite tree node",
            )

            payload.extend(
                struct.pack(
                    "<hHHHdd",
                    feature,
                    left,
                    right,
                    0,
                    threshold,
                    value,
                )
            )

    return bytes(payload)


def tensor_bytes(state, name, shape):
    tensor = state[name]

    return array_bytes(
        tensor.detach().cpu().numpy(),
        shape,
        "<f4",
    )


def export_mlp(state, inputs):
    layout = [
        ("network.0.weight", (16, inputs)),
        ("network.0.bias", (16,)),
        ("network.2.weight", (8, 16)),
        ("network.2.bias", (8,)),
        ("network.4.weight", (1, 8)),
        ("network.4.bias", (1,)),
    ]

    require(
        set(state) == {name for name, _ in layout},
        "Unexpected MLP parameters",
    )

    return b"".join(
        tensor_bytes(state, name, shape)
        for name, shape in layout
    )


def export_cnn(state):
    layout = [
        ("embedding.weight", (128, 16)),
        ("conv.weight", (32, 16, 3)),
        ("conv.bias", (32,)),
        ("output.weight", (1, 32)),
        ("output.bias", (1,)),
    ]

    require(
        set(state) == {name for name, _ in layout},
        "Unexpected CNN parameters",
    )

    padding = state["embedding.weight"][0]

    require(
        bool((padding == 0).all()),
        "Invalid PAD embedding",
    )

    return b"".join(
        tensor_bytes(state, name, shape)
        for name, shape in layout
    )


def serialize(model_id, model, threshold):
    family, inputs = MODEL_REGISTRY[model_id]

    threshold = float(threshold)

    require(
        math.isfinite(threshold)
        and 0 <= threshold <= 1,
        "Invalid classification threshold",
    )

    if family == "lr":
        payload = export_logistic(model, inputs)
    elif family == "gb":
        payload = export_boosting(model, inputs)
    elif family == "mlp":
        payload = export_mlp(model, inputs)
    elif family == "cnn":
        payload = export_cnn(model)
    else:
        raise ValueError("Unsupported algorithm")

    vocabulary = (
        VOCABULARY_DIGEST
        if family == "cnn"
        else bytes(32)
    )

    header = struct.pack(
        "<8sHBBId32s",
        MAGIC,
        VERSION,
        int(model_id[1:]),
        FAMILY_IDS[family],
        len(payload),
        threshold,
        vocabulary,
    )

    require(
        len(header) == HEADER_SIZE,
        "Invalid header size",
    )

    artifact = header + payload

    require(
        len(artifact) <= MAX_ARTIFACT_SIZE,
        "Artifact size limit exceeded",
    )

    return artifact


def write_artifact(path, model_id, model, threshold):
    path = Path(path)

    data = serialize(model_id, model, threshold)

    temporary = path.with_suffix(".tmp")

    temporary.write_bytes(data)
    temporary.replace(path)

    return {
        "model": model_id,
        "filename": path.name,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "threshold": float(threshold),
        "format": "AIVORA-MODEL-01",
    }
