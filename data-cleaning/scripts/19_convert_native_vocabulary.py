import json
import subprocess
import tempfile

from pathlib import Path

from canonical_feature_client import sha256_file

ROOT = Path(__file__).resolve().parents[2]

ENGINE = (
    ROOT
    / "feature-extraction/aivora-sovereign-engine"
)

BASE = ROOT / "data-cleaning/data/canonical/v2"

SOURCE = BASE / "vocabulary"
OUTPUT = BASE / "native_vocabulary"

BUILDER = (
    ENGINE
    / "target/release/aivora-vocabulary-builder"
)

EVIDENCE = (
    ROOT
    / "docs/evidence/g3/vocabulary"
    / "vocabulary_manifest.json"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    require(
        not OUTPUT.exists(),
        "Native vocabulary already exists",
    )

    manifest_path = SOURCE / "vocabulary_manifest.json"

    require(
        sha256_file(manifest_path) == sha256_file(EVIDENCE),
        "Historical manifest mismatch",
    )

    manifest = json.loads(manifest_path.read_text())

    require(
        manifest["status"] == "passed"
        and manifest["source_partition"] == "train"
        and manifest["source_cohort"] == "primary"
        and manifest["validation_used_for_fit"] is False
        and manifest["test_used_for_fit"] is False,
        "Invalid training provenance",
    )

    vocabulary_path = SOURCE / "vocabulary.json"
    frequencies_path = SOURCE / "token_frequencies.json"

    require(
        sha256_file(vocabulary_path)
        == manifest["vocabulary_sha256"],
        "Historical vocabulary mismatch",
    )

    require(
        sha256_file(frequencies_path)
        == manifest["frequency_report_sha256"],
        "Historical frequencies mismatch",
    )

    train = BASE / "cohorts/primary_train.parquet"

    require(
        sha256_file(train)
        == manifest["training_input_sha256"],
        "Training cohort mismatch",
    )

    historical = json.loads(vocabulary_path.read_text())
    frequencies = json.loads(frequencies_path.read_text())

    require(
        historical["format"] == "AIVORA-VOCAB-01"
        and historical["version"] == 1
        and historical["capacity"] == 128
        and historical["pad_id"] == 0
        and historical["unk_id"] == 1,
        "Historical vocabulary schema mismatch",
    )

    require(
        len(frequencies) == 81
        and len(historical["entries"]) == 81,
        "Unexpected vocabulary cardinality",
    )

    require(
        sum(row["frequency"] for row in frequencies)
        == manifest["total_token_occurrences"]
        == 23238754,
        "Training frequency accounting mismatch",
    )

    require(
        len({
            row["token_hex"]
            for row in frequencies
        }) == 81,
        "Duplicate training token",
    )

    require(
        all(
            row["selected"] is True
            and type(row["frequency"]) is int
            and row["frequency"] > 0
            for row in frequencies
        ),
        "Invalid frequency records",
    )

    observations = [
        {
            "token_hex": row["token_hex"],
            "frequency": row["frequency"],
        }
        for row in frequencies
    ]

    binary_hash = sha256_file(BUILDER)

    def build(rows):
        return subprocess.check_output(
            [
                "/usr/bin/prlimit",
                "--as=536870912",
                "--stack=8388608",
                "--core=0:0",
                "--",
                str(BUILDER),
            ],
            input=json.dumps(rows).encode("utf-8"),
            timeout=10,
        )

    artifact = build(observations)

    require(
        artifact == build(list(reversed(observations))),
        "Native vocabulary is not deterministic",
    )

    native = json.loads(artifact)

    require(
        native["schema_version"] == 1
        and native["vocabulary_size"] == 128
        and native["pad_id"] == 0
        and native["unk_id"] == 1,
        "Native vocabulary schema mismatch",
    )

    actual_entries = [
        {
            "id": entry["id"],
            "token_hex": entry["token_hex"],
        }
        for entry in native["entries"]
    ]

    require(
        actual_entries == historical["entries"],
        "Canonical token identifier mismatch",
    )

    expected_frequencies = {
        row["token_hex"]: row["frequency"]
        for row in frequencies
    }

    require(
        all(
            entry["frequency"]
            == expected_frequencies[entry["token_hex"]]
            for entry in native["entries"]
        ),
        "Native token frequency mismatch",
    )

    require(
        sha256_file(BUILDER) == binary_hash,
        "Builder identity changed",
    )

    with tempfile.TemporaryDirectory(
        prefix=".native-vocabulary-",
        dir=BASE,
    ) as temporary:
        destination = Path(temporary) / "results"
        destination.mkdir()

        target = destination / "vocabulary.json"
        target.write_bytes(artifact)

        report = {
            "status": "passed",
            "schema_version": native["schema_version"],
            "lexical_spec": native["lexical_spec"],
            "vocabulary_digest": native["sha256"],
            "vocabulary_sha256": sha256_file(target),
            "builder_sha256": binary_hash,
            "cargo_lock_sha256": sha256_file(
                ENGINE / "Cargo.lock"
            ),
            "historical_manifest_sha256": sha256_file(
                manifest_path
            ),
            "historical_vocabulary_sha256": sha256_file(
                vocabulary_path
            ),
            "historical_frequencies_sha256": sha256_file(
                frequencies_path
            ),
            "training_input_sha256": manifest[
                "training_input_sha256"
            ],
            "source_partition": "train",
            "source_cohort": "primary",
            "training_token_occurrences": 23238754,
            "learned_tokens": 81,
            "unused_slots": 45,
            "identifier_parity": True,
            "frequency_parity": True,
            "deterministic_serialization": True,
            "dataset_frozen": False,
            "training_started": False,
        }

        (destination / "native_vocabulary_manifest.json").write_text(
            json.dumps(report, indent=4) + "\n",
            encoding="utf-8",
        )

        destination.rename(OUTPUT)

    print(json.dumps(report, indent=4))
    print("NATIVE_VOCABULARY_CONVERSION=PASS")


if __name__ == "__main__":
    main()
