"""Canonical AIVORAML v1 export for Aivora's Rust inference runtime.

All wire integers and floats are little-endian. Training frameworks are
used only when exporting fitted parameters, not when validating payloads.
"""

import hashlib
import math
import os
import struct
import tempfile
from pathlib import Path

MAGIC = b"AIVORAML"
VERSION = 1
FORMAT = "AIVORAML-1"
HEADER = struct.Struct("<8sIIIBBBBIIQQd32s32s8s")
HEADER_SIZE = HEADER.size
DIGEST_SIZE = 32
MAX_ARTIFACT_SIZE = 1024 * 1024
FAMILY_IDS = {"lr": 0, "gb": 1, "mlp": 2, "cnn": 3}
INFERENCE_SCHEMA = b"aivora-inference-2026-11-30"
REPRESENTATION_SCHEMA = b"aivora-representation-2026-11-29"
VOCABULARY_DIGEST = bytes.fromhex(
    "60d68c2a01c2f1f57ba5ca937af0d13a1ff445d19732688de964798d4e3852cc"
)
NODE = struct.Struct("<B3sIIId")
EXPERIMENTS = {
    f"E{3 * rep + family + 1:02d}": (name, 11 if rep < 2 else 22, rep)
    for rep in range(3)
    for family, name in enumerate(("lr", "gb", "mlp"))
}
EXPERIMENTS["E10"] = ("cnn", 0, 3)


def require(condition, message):
    """Raise a validation error even under optimized Python execution."""
    if not condition:
        raise ValueError(message)


def schema_digest():
    """Return the canonical Rust schema identity, not a file hash."""
    return hashlib.sha256(
        b"AIVORA-SCHEMA-01\0"
        + struct.pack("<Q", len(INFERENCE_SCHEMA)) + INFERENCE_SCHEMA
        + struct.pack("<Q", len(REPRESENTATION_SCHEMA))
        + REPRESENTATION_SCHEMA
    ).digest()


def specification(model_id):
    """Return family, feature count and representation wire identifier."""
    require(model_id in EXPERIMENTS, f"Unknown experiment: {model_id}")
    return EXPERIMENTS[model_id]


class Reader:
    """Bounded decoder for already size-limited immutable payloads."""

    def __init__(self, data):
        self.data = data
        self.offset = 0

    def read(self, fmt):
        layout = struct.Struct(fmt)
        require(self.offset + layout.size <= len(self.data),
                "Truncated payload")
        values = layout.unpack_from(self.data, self.offset)
        self.offset += layout.size
        return values

    def finish(self):
        require(self.offset == len(self.data), "Trailing payload bytes")


def validate_tree(nodes, inputs):
    """Require one rooted binary tree, with depth at most four."""
    require(1 <= len(nodes) <= 31, "Invalid node count")
    seen = set()
    pending = [(0, 0)]
    while pending:
        index, depth = pending.pop()
        require(0 <= index < len(nodes), "Invalid child index")
        require(index not in seen, "Cycle or multiple parents")
        require(depth <= 4, "Tree depth exceeds four")
        seen.add(index)
        tag, reserved, feature, left, right, value = nodes[index]
        require(reserved == bytes(3), "Invalid node reserved bytes")
        require(math.isfinite(value), "Nonfinite node parameter")
        if tag == 0:
            require(0 <= feature < inputs and left != right,
                    "Invalid split")
            pending.extend(((left, depth + 1), (right, depth + 1)))
        else:
            require(tag == 1 and feature == left == right == 0,
                    "Invalid leaf")
    require(len(seen) == len(nodes), "Unreachable node")


def validate_payload(model_id, payload):
    """Validate canonical parameters and return their numerical count."""
    family, inputs, _ = specification(model_id)
    require(isinstance(payload, bytes), "Payload must be immutable bytes")
    require(len(payload) <= MAX_ARTIFACT_SIZE - HEADER_SIZE - DIGEST_SIZE,
            "Payload too large")
    if family != "gb":
        count = {"lr": inputs + 1, "mlp": 16 * inputs + 161,
                 "cnn": 3649}[family]
        fmt = "<d" if family == "lr" else "<f"
        require(len(payload) == count * struct.calcsize(fmt),
                "Invalid fixed payload length")
        require(all(math.isfinite(v) for (v,) in struct.iter_unpack(fmt, payload)),
                "Nonfinite parameter")
        if family == "cnn":
            require(all(v == 0 for v in struct.unpack_from("<16f", payload)),
                    "Invalid PAD embedding")
        return count

    reader = Reader(payload)
    initial, rate, trees = reader.read("<ddI")
    require(math.isfinite(initial) and math.isfinite(rate) and 0 < rate <= 1,
            "Invalid boosting globals")
    require(1 <= trees <= 128, "Invalid tree count")
    count = 2
    for _ in range(trees):
        (size,) = reader.read("<I")
        require(1 <= size <= 31, "Invalid node count")
        nodes = [reader.read(NODE.format) for _ in range(size)]
        validate_tree(nodes, inputs)
        count += size
    reader.finish()
    require(count <= 3970, "Ensemble exceeds research limits")
    return count


def encode_artifact(model_id, payload, threshold, vocabulary_digest=None):
    """Serialize validated canonical bytes; shared by export and migration.

    E10 defaults to the frozen research vocabulary identity. A caller using
    another vocabulary must explicitly supply its independently verified digest.
    """
    family, inputs, rep = specification(model_id)
    threshold = float(threshold)
    require(math.isfinite(threshold) and 0 <= threshold <= 1,
            "Invalid threshold")
    if vocabulary_digest is None:
        vocabulary_digest = VOCABULARY_DIGEST if family == "cnn" else bytes(32)
    require(isinstance(vocabulary_digest, bytes) and len(vocabulary_digest) == 32,
            "Invalid vocabulary digest")
    require((vocabulary_digest != bytes(32)) == (family == "cnn"),
            "Unexpected vocabulary identity")
    count = validate_payload(model_id, payload)
    header = HEADER.pack(
        MAGIC, VERSION, 1, 1, int(model_id[1:]), FAMILY_IDS[family],
        rep, 2 if family in ("lr", "gb") else 1, inputs, count,
        HEADER_SIZE, len(payload), threshold, vocabulary_digest,
        schema_digest(), bytes(8),
    )
    body = header + payload
    return body + hashlib.sha256(body).digest()


def array_bytes(values, shape, dtype):
    """Serialize a finite tensor without silently reducing precision."""
    import numpy as np

    array = np.asarray(values)
    target = np.dtype(dtype)
    require(array.shape == shape, f"Expected tensor shape {shape}")
    require(array.dtype.kind == "f" and array.dtype.itemsize == target.itemsize,
            f"Expected {target.itemsize * 8}-bit floating-point parameters")
    require(np.isfinite(array).all(), "Nonfinite parameter")
    return array.astype(target, copy=False).tobytes(order="C")


def export_logistic(model, inputs):
    """Encode sklearn binary logistic parameters in weights-bias order."""
    import numpy as np

    require(np.array_equal(model.classes_, [0, 1]), "Invalid classes")
    require(model.n_features_in_ == inputs, "Invalid input dimension")
    return (array_bytes(model.coef_, (1, inputs), "<f8")
            + array_bytes(model.intercept_, (1,), "<f8"))


def export_boosting(model, inputs):
    """Encode the canonical constant-initial-score log-loss ensemble."""
    import numpy as np

    require(np.array_equal(model.classes_, [0, 1]), "Invalid classes")
    require(model.n_features_in_ == inputs, "Invalid input dimension")
    require(model.loss == "log_loss", "Unsupported boosting loss")
    require(model.init is None or model.init == "zero",
            "Unsupported custom initial estimator")
    trees = model.estimators_
    require(trees.ndim == 2 and trees.shape[1] == 1,
            "Invalid boosting output dimension")
    require(1 <= len(trees) <= 128, "Invalid tree count")
    initial = model._raw_predict_init(np.zeros((1, inputs), dtype=np.float32))
    require(initial.shape == (1, 1), "Invalid initial score shape")
    payload = bytearray(struct.pack("<ddI", float(initial[0, 0]),
                                    float(model.learning_rate), len(trees)))
    for estimator in trees[:, 0]:
        tree = estimator.tree_
        require(1 <= tree.node_count <= 31 and tree.max_depth <= 4,
                "Invalid tree dimensions")
        payload.extend(struct.pack("<I", tree.node_count))
        for i in range(tree.node_count):
            left, right = int(tree.children_left[i]), int(tree.children_right[i])
            if left == right == -1:
                record = (1, bytes(3), 0, 0, 0, float(tree.value[i, 0, 0]))
            else:
                feature = int(tree.feature[i])
                require(0 <= feature < inputs and 0 <= left < tree.node_count
                        and 0 <= right < tree.node_count, "Invalid split")
                record = (0, bytes(3), feature, left, right,
                          float(tree.threshold[i]))
            payload.extend(NODE.pack(*record))
    return bytes(payload)


def tensor_payload(state, layout):
    require(set(state) == {name for name, _ in layout}, "Unexpected tensors")
    return b"".join(array_bytes(state[name].detach().cpu().numpy(), shape, "<f4")
                    for name, shape in layout)


def export_mlp(state, inputs):
    """Encode dense tensors in canonical output-major order."""
    return tensor_payload(state, [
        ("network.0.weight", (16, inputs)), ("network.0.bias", (16,)),
        ("network.2.weight", (8, 16)), ("network.2.bias", (8,)),
        ("network.4.weight", (1, 8)), ("network.4.bias", (1,)),
    ])


def export_cnn(state):
    """Encode the shared embedding, convolution and classification head."""
    return tensor_payload(state, [
        ("embedding.weight", (128, 16)), ("conv.weight", (32, 16, 3)),
        ("conv.bias", (32,)), ("output.weight", (1, 32)),
        ("output.bias", (1,)),
    ])


def serialize(model_id, model, threshold, *, vocabulary_digest=None):
    """Export a fitted sklearn model or PyTorch state dictionary."""
    family, inputs, _ = specification(model_id)
    if family == "cnn":
        payload = export_cnn(model)
    else:
        exporter = {"lr": export_logistic, "gb": export_boosting,
                    "mlp": export_mlp}[family]
        payload = exporter(model, inputs)
    return encode_artifact(model_id, payload, threshold, vocabulary_digest)


def artifact_metadata(path, model_id, data):
    """Describe a canonical artifact produced by encode_artifact."""
    return {"model": model_id, "filename": Path(path).name,
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "threshold": struct.unpack_from("<d", data, 48)[0],
            "format": FORMAT}


def write_artifact(path, model_id, model, threshold, *, vocabulary_digest=None):
    """Atomically publish one artifact using a unique sibling temporary file."""
    path = Path(path)
    data = serialize(model_id, model, threshold,
                     vocabulary_digest=vocabulary_digest)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return artifact_metadata(path, model_id, data)
