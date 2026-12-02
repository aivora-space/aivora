"""Migrate a complete frozen AIVMOD01 deployment without retraining.

Run as a script with source and new destination directories. No training
framework is needed. Historical checksums and metrics are not rewritten.
"""

import argparse
import hashlib
import json
import math
import shutil
import struct
from pathlib import Path

from native_export import (
    EXPERIMENTS, FAMILY_IDS, FORMAT, NODE, Reader, VOCABULARY_DIGEST,
    artifact_metadata, encode_artifact, require, specification,
)

LEGACY_HEADER = struct.Struct("<8sHBBId32s")
LEGACY_FORMAT = "AIVORA-MODEL-01"
LEGACY_LIMIT = 256 * 1024
MANIFEST = "model_manifest.json"
CHECKSUMS = "artifacts.sha256"
VOCABULARY = "vocabulary.json"
FILES = {f"{name}.bin" for name in EXPERIMENTS} | {MANIFEST, VOCABULARY}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_bounded(path, maximum=1024 * 1024):
    with path.open("rb") as stream:
        data = stream.read(maximum + 1)
    require(len(data) <= maximum, f"File too large: {path.name}")
    return data


def vocabulary_identity(data):
    """Recompute the exact canonical vocabulary identity of this campaign."""
    doc = json.loads(data)
    require((doc["schema_version"], doc["lexical_spec"], doc["vocabulary_size"],
             doc["pad_id"], doc["unk_id"]) ==
            (1, "aivora-lexical-2026-11-29", 128, 0, 1),
            "Invalid vocabulary schema")
    spec = doc["lexical_spec"].encode("utf-8")
    entries = doc["entries"]
    require(len(entries) <= 126, "Too many vocabulary entries")
    body = bytearray(b"AIVORA-VOCAB-01\0" + struct.pack("<II", 1, len(spec))
                     + spec + struct.pack("<IBBI", 128, 0, 1, len(entries)))
    seen = set()
    for index, entry in enumerate(entries, 2):
        token = bytes.fromhex(entry["token_hex"])
        frequency = entry["frequency"]
        require(entry["id"] == index and token and token not in seen
                and type(frequency) is int and 0 < frequency < 2**64,
                "Invalid vocabulary entry")
        seen.add(token)
        body.extend(struct.pack("<BQI", index, frequency, len(token)) + token)
    identity = hashlib.sha256(body).digest()
    require(doc["sha256"] == identity.hex() and identity == VOCABULARY_DIGEST,
            "Frozen vocabulary identity mismatch")
    return identity


def convert_boosting(payload, inputs):
    """Translate topology while preserving each active numerical parameter."""
    reader = Reader(payload)
    initial, rate, trees = reader.read("<ddH")
    require(1 <= trees <= 128, "Invalid legacy tree count")
    result = bytearray(struct.pack("<ddI", initial, rate, trees))
    for _ in range(trees):
        (size,) = reader.read("<H")
        require(1 <= size <= 31, "Invalid legacy node count")
        result.extend(struct.pack("<I", size))
        for i in range(size):
            feature, left, right, reserved, threshold, value = reader.read("<hHHHdd")
            require(reserved == 0 and math.isfinite(threshold)
                    and math.isfinite(value), "Invalid legacy node")
            if feature == -1:
                require(left == right == 65535 and threshold == 0,
                        "Invalid legacy leaf")
                node = (1, bytes(3), 0, 0, 0, value)
            else:
                require(0 <= feature < inputs and i < left < size
                        and i < right < size and left != right and value == 0,
                        "Invalid legacy split")
                node = (0, bytes(3), feature, left, right, threshold)
            result.extend(NODE.pack(*node))
    reader.finish()
    return bytes(result)


def convert_artifact(data, model_id, expected_sha256, vocabulary_digest):
    """Convert one verified legacy file to the canonical binary format."""
    require(LEGACY_HEADER.size <= len(data) <= LEGACY_LIMIT, "Invalid legacy size")
    require(digest(data) == expected_sha256, "Legacy digest mismatch")
    magic, version, identifier, family_id, length, threshold, vocab = (
        LEGACY_HEADER.unpack_from(data)
    )
    family, inputs, _ = specification(model_id)
    require((magic, version, identifier, family_id) ==
            (b"AIVMOD01", 1, int(model_id[1:]), FAMILY_IDS[family] + 1),
            "Legacy experiment or format mismatch")
    require(vocab == (vocabulary_digest if family == "cnn" else bytes(32)),
            "Legacy vocabulary mismatch")
    payload = data[LEGACY_HEADER.size:]
    require(len(payload) == length, "Legacy payload length mismatch")
    if family == "lr":
        require(len(payload) == 8 * (inputs + 1), "Invalid logistic payload")
        payload = payload[8:] + payload[:8]
    elif family == "gb":
        payload = convert_boosting(payload, inputs)
    return encode_artifact(model_id, payload, threshold, vocab)


def migrate(source, destination):
    """Verify all source evidence before creating a new deployment directory."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    require(not destination.exists() and not destination.is_relative_to(source),
            "Destination must be new and outside the source directory")
    checksums = {}
    for line in read_bounded(source / CHECKSUMS).decode("ascii").splitlines():
        parts = line.split()
        require(len(parts) == 2, "Malformed checksum line")
        checksum, name = parts
        require(name in FILES and name not in checksums, "Unexpected checksum file")
        checksums[name] = checksum
    require(set(checksums) == FILES, "Incomplete checksum inventory")
    original = {}
    for name in sorted(FILES):
        data = read_bounded(source / name)
        require(digest(data) == checksums[name], f"Checksum mismatch: {name}")
        original[name] = data
    vocab = vocabulary_identity(original[VOCABULARY])
    manifest = json.loads(original[MANIFEST])
    require(manifest["format"] == LEGACY_FORMAT and manifest["schema_version"] == 1
            and set(manifest["models"]) == set(EXPERIMENTS), "Invalid manifest")
    output = {VOCABULARY: original[VOCABULARY]}
    for model_id in sorted(EXPERIMENTS):
        name = f"{model_id}.bin"
        meta = manifest["models"][model_id]
        data = original[name]
        require(meta["model"] == model_id and meta["filename"] == name
                and meta["family"] == specification(model_id)[0]
                and meta["format"] == LEGACY_FORMAT
                and meta["sha256"] == checksums[name] and meta["bytes"] == len(data),
                f"Manifest mismatch: {model_id}")
        converted = convert_artifact(data, model_id, checksums[name], vocab)
        require(struct.pack("<d", meta["threshold"]) == converted[48:56],
                f"Threshold mismatch: {model_id}")
        meta["artifact_migration"] = {"source_format": LEGACY_FORMAT,
                                      "source_sha256": meta["sha256"],
                                      "source_bytes": meta["bytes"],
                                      "native_parity_verified": False}
        meta.update(artifact_metadata(name, model_id, converted))
        output[name] = converted
    manifest["format"] = FORMAT
    manifest["artifact_migration"] = {
        "source_manifest_sha256": checksums[MANIFEST],
        "source_format": LEGACY_FORMAT,
        "native_parity_verified": False,
        "historical_metrics_and_threshold_evidence_preserved": True,
    }
    output[MANIFEST] = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()
    output[CHECKSUMS] = "".join(f"{digest(data)}  {name}\n"
                                 for name, data in sorted(output.items())).encode()
    # Exclusive creation prevents accidental replacement. On failure remove
    # only the newly created output directory; never touch the source.
    destination.mkdir(parents=False, exist_ok=False)
    try:
        for name, data in output.items():
            with (destination / name).open("xb") as stream:
                stream.write(data)
    except BaseException:
        shutil.rmtree(destination)
        raise
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    manifest = migrate(args.source, args.destination)
    for name, metadata in sorted(manifest["models"].items()):
        print(name, metadata["bytes"], metadata["sha256"])
    print("ARTIFACT_MIGRATION=PASS (native parity pending)")


if __name__ == "__main__":
    main()
