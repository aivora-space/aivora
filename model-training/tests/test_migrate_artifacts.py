"""Lossless migration, provenance and failure-boundary tests."""

import hashlib
import json
import struct
from pathlib import Path

import pytest

import migrate_artifacts as migration
from native_export import EXPERIMENTS, VOCABULARY_DIGEST


def legacy_fixture(model_id, vocabulary=VOCABULARY_DIGEST):
    number = int(model_id[1:])
    family, dimension, _ = EXPERIMENTS[model_id]
    if family == "lr":
        payload = struct.pack("<d", -0.25) + struct.pack(f"<{dimension}d", *([-0.0] * dimension))
    elif family == "gb":
        payload = struct.pack("<ddHH", -0.25, 0.125, 1, 3)
        payload += struct.pack("<hHHHdd", 0, 1, 2, 0, 0.5, 0.0)
        payload += struct.pack("<hHHHdd", -1, 65535, 65535, 0, 0.0, -2.0)
        payload += struct.pack("<hHHHdd", -1, 65535, 65535, 0, 0.0, 2.0)
    elif family == "mlp":
        payload = struct.pack(f"<{16 * dimension + 161}f", *([0.125] * (16 * dimension + 161)))
    else:
        payload = bytes(64) + struct.pack("<3633f", *([0.125] * 3633))
    return struct.pack("<8sHBBId32s", b"AIVMOD01", 1, number,
                       (number - 1) % 3 + 1 if number < 10 else 4,
                       len(payload), 0.625, vocabulary if family == "cnn" else bytes(32)) + payload


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("model_id", sorted(EXPERIMENTS))
def test_lossless_parameters(model_id):
    original = legacy_fixture(model_id)
    data = migration.convert_artifact(original, model_id, sha(original), VOCABULARY_DIGEST)
    assert data[:8] == b"AIVORAML"
    assert data[48:56] == original[16:24]
    assert data[56:88] == original[24:56]
    assert data[-32:] == hashlib.sha256(data[:-32]).digest()
    old, new = original[56:], data[128:-32]
    family = EXPERIMENTS[model_id][0]
    if family == "lr":
        assert new[-8:] + new[:-8] == old
    elif family == "gb":
        assert new[:16] == old[:16]
        assert struct.unpack_from("<II", new, 16) == (1, 3)
        assert struct.unpack_from("<B3xIIId", new, 24) == (0, 0, 1, 2, 0.5)
        assert struct.unpack_from("<B3xIIId", new, 48) == (1, 0, 0, 0, -2.0)
        assert struct.unpack_from("<B3xIIId", new, 72) == (1, 0, 0, 0, 2.0)
    else:
        assert new == old


@pytest.mark.parametrize("mutation", ["magic", "version", "family", "length", "threshold", "node", "trailing"])
def test_resealed_malformed_artifact(mutation):
    data = bytearray(legacy_fixture("E02"))
    if mutation == "magic":
        data[0] ^= 1
    elif mutation == "version":
        data[8] = 2
    elif mutation == "family":
        data[11] = 4
    elif mutation == "length":
        data[12] ^= 1
    elif mutation == "threshold":
        struct.pack_into("<d", data, 16, float("nan"))
    elif mutation == "node":
        # First legacy node starts at 56 + 18 + 2.
        struct.pack_into("<H", data, 78, 0)
    else:
        data.append(0)
    data = bytes(data)
    with pytest.raises(ValueError):
        migration.convert_artifact(data, "E02", sha(data), VOCABULARY_DIGEST)


def test_digest_and_identity_mismatch():
    data = legacy_fixture("E01")
    with pytest.raises(ValueError):
        migration.convert_artifact(data, "E01", "0" * 64, VOCABULARY_DIGEST)
    with pytest.raises(ValueError):
        migration.convert_artifact(data, "E04", sha(data), VOCABULARY_DIGEST)
    data = legacy_fixture("E10")
    with pytest.raises(ValueError):
        migration.convert_artifact(data, "E10", sha(data), bytes(32))


@pytest.fixture
def deployment(tmp_path):
    # Use the actual frozen vocabulary supplied with the research project.
    vocab_path = Path(__file__).resolve().parents[1] / "deployment/vocabulary.json"
    source = tmp_path / "legacy"
    source.mkdir()
    (source / migration.VOCABULARY).write_bytes(vocab_path.read_bytes())
    manifest = {"schema_version": 1, "format": migration.LEGACY_FORMAT, "models": {}}
    for model_id, (family, _, _) in EXPERIMENTS.items():
        data = legacy_fixture(model_id)
        name = f"{model_id}.bin"
        (source / name).write_bytes(data)
        manifest["models"][model_id] = {
            "model": model_id, "family": family, "filename": name,
            "format": migration.LEGACY_FORMAT, "bytes": len(data),
            "sha256": sha(data), "threshold": 0.625,
            "optimized_metrics": {"f1": 0.8},
        }
    (source / migration.MANIFEST).write_text(json.dumps(manifest))
    (source / migration.CHECKSUMS).write_text("".join(
        f"{sha(path.read_bytes())}  {path.name}\n" for path in sorted(source.iterdir())
    ))
    return source


def test_complete_deployment(deployment, tmp_path):
    before = {p.name: p.read_bytes() for p in deployment.iterdir()}
    target = tmp_path / "canonical"
    manifest = migration.migrate(deployment, target)
    assert {p.name: p.read_bytes() for p in deployment.iterdir()} == before
    assert manifest["format"] == "AIVORAML-1"
    assert not manifest["artifact_migration"]["native_parity_verified"]
    for model_id, meta in manifest["models"].items():
        assert meta["sha256"] == sha((target / meta["filename"]).read_bytes())
        assert meta["artifact_migration"]["source_sha256"] == sha(before[meta["filename"]])
        assert meta["optimized_metrics"] == {"f1": 0.8}
    for line in (target / migration.CHECKSUMS).read_text().splitlines():
        digest, name = line.split()
        assert sha((target / name).read_bytes()) == digest
    with pytest.raises(ValueError):
        migration.migrate(deployment, target)


def test_corruption_does_not_create_destination(deployment, tmp_path):
    (deployment / "E01.bin").write_bytes(b"corrupt")
    target = tmp_path / "canonical"
    with pytest.raises(ValueError):
        migration.migrate(deployment, target)
    assert not target.exists()
