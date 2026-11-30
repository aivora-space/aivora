import hashlib
import json
import subprocess

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data-cleaning/data/canonical/v2"

EVIDENCE = ROOT / "docs/evidence/g3"

SPLITS = ("train", "validation", "test")

COHORTS = ("primary", "sensitivity")

FEATURES = [
    f"F{number:02d}"
    for number in range(1, 23)
]

EXPECTED = {
    "primary": {
        "train": 92253,
        "validation": 9579,
        "test": 9497,
    },
    "sensitivity": {
        "train": 92253,
        "validation": 9510,
        "test": 9467,
    },
}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def identities(table):
    return list(zip(
        table["source_file"].to_pylist(),
        table["source_row"].to_pylist(),
    ))


def verify_manifest(name, filename):
    local = DATA / name / filename

    committed = EVIDENCE / name / filename

    assert digest(local) == digest(committed)

    report = read_json(local)

    assert report["status"] == "passed"

    return report


def verify_population(
    cohort,
    split,
    cohort_manifest,
    feature_manifest,
):
    cohort_path = (
        DATA / "cohorts"
        / f"{cohort}_{split}.parquet"
    )

    feature_path = (
        DATA / "features"
        / f"features_{cohort}_{split}.parquet"
    )

    assert digest(cohort_path) == (
        cohort_manifest[cohort][split]["output_sha256"]
    )

    assert digest(feature_path) == (
        feature_manifest["splits"][split][
            f"{cohort}_output_sha256"
        ]
    )

    source = pq.read_table(
        cohort_path,
        columns=[
            "source_file",
            "source_row",
            "pair_hash",
            "similar",
        ],
    )

    features = pq.read_table(feature_path)

    expected = EXPECTED[cohort][split]

    assert source.num_rows == expected
    assert features.num_rows == expected

    assert features.num_columns == 27

    assert features.column_names == [
        "pair_hash",
        "source_file",
        "source_row",
        "split",
        "y",
        *FEATURES,
    ]

    assert identities(source) == identities(features)

    assert len(set(identities(source))) == expected

    assert (
        source["pair_hash"].to_pylist()
        == features["pair_hash"].to_pylist()
    )

    assert len(set(
        source["pair_hash"].to_pylist()
    )) == expected

    assert (
        source["similar"].to_pylist()
        == features["y"].to_pylist()
    )

    assert set(features["y"].to_pylist()) == {0, 1}

    assert set(features["split"].to_pylist()) == {split}

    for name in features.column_names:
        assert features[name].null_count == 0

    for name in FEATURES:
        assert str(features.schema.field(name).type) == "double"

        values = features[name].to_numpy()

        assert np.all(np.isfinite(values))
        assert np.all(values >= 0)
        assert np.all(values <= 1)

    print(
        cohort,
        split,
        f"{expected:,}",
        "POPULATION_INTEGRITY=PASS",
    )

    return features


def verify_historical_manifest(manifest, revision):
    relative = manifest.relative_to(ROOT).as_posix()

    committed_manifest = subprocess.check_output(
        ["git", "show", f"{revision}:{relative}"],
        cwd=ROOT,
    )

    assert manifest.read_bytes() == committed_manifest

    for line in committed_manifest.decode("utf-8").splitlines():
        expected, filename = line.split(maxsplit=1)

        filename = filename.lstrip("*")

        content = subprocess.check_output(
            ["git", "show", f"{revision}:{filename}"],
            cwd=ROOT,
        )

        actual = hashlib.sha256(content).hexdigest()

        assert actual == expected, filename

        print(filename, "HISTORICAL_INTEGRITY=PASS")


def main():
    for name in (
        "baseline",
        "extractor",
        "isolation",
        "coverage",
        "cohorts",
        "features",
        "vocabulary",
    ):
        manifest = EVIDENCE / name / "artifacts.sha256"

        if name == "extractor":
            verify_historical_manifest(
                manifest,
                "d3365da0e53edc44849f0fd7fc406929da997c2e",
            )
        elif manifest.exists():
            subprocess.run(
                ["sha256sum", "-c", str(manifest)],
                cwd=ROOT,
                check=True,
            )

    cohorts = verify_manifest(
        "cohorts",
        "cohort_manifest.json",
    )

    features = verify_manifest(
        "features",
        "feature_manifest.json",
    )

    vocabulary = verify_manifest(
        "vocabulary",
        "vocabulary_manifest.json",
    )

    coverage_path = (
        DATA / "vocabulary_coverage"
        / "vocabulary_coverage_report.json"
    )

    coverage = read_json(coverage_path)

    assert coverage["status"] == "passed"

    assert digest(
        ROOT / "data-cleaning/scripts/"
        "17_audit_vocabulary_coverage.py"
    ) == coverage["implementation_sha256"]

    cohort_path = (
        DATA / "cohorts/cohort_manifest.json"
    )

    vocabulary_manifest_path = (
        DATA / "vocabulary/vocabulary_manifest.json"
    )

    assert digest(cohort_path) == (
        features["cohort_manifest_sha256"]
    )

    assert digest(cohort_path) == (
        vocabulary["cohort_manifest_sha256"]
    )

    assert digest(cohort_path) == (
        coverage["cohort_manifest_sha256"]
    )

    assert digest(vocabulary_manifest_path) == (
        coverage["vocabulary_manifest_sha256"]
    )

    vocabulary_path = (
        DATA / "vocabulary/vocabulary.json"
    )

    assert digest(vocabulary_path) == (
        vocabulary["vocabulary_sha256"]
    )

    assert digest(vocabulary_path) == (
        coverage["vocabulary_sha256"]
    )

    assert digest(
        DATA / "vocabulary/token_frequencies.json"
    ) == vocabulary["frequency_report_sha256"]

    assert vocabulary["source_partition"] == "train"

    assert vocabulary["validation_used_for_fit"] is False
    assert vocabulary["test_used_for_fit"] is False

    assert vocabulary["training_input_sha256"] == (
        cohorts["primary"]["train"]["output_sha256"]
    )

    assert coverage["vocabulary_modified"] is False

    artifact = read_json(vocabulary_path)

    assert artifact["capacity"] == 128
    assert artifact["pad_id"] == 0
    assert artifact["unk_id"] == 1

    assert len(artifact["entries"]) == 81

    assert [
        entry["id"]
        for entry in artifact["entries"]
    ] == list(range(2, 83))

    seen = {
        cohort: set()
        for cohort in COHORTS
    }

    seen_pairs = {
        cohort: set()
        for cohort in COHORTS
    }

    for split in SPLITS:
        tables = {}

        for cohort in COHORTS:
            table = verify_population(
                cohort,
                split,
                cohorts,
                features,
            )

            current = set(identities(table))

            pairs = set(
                table["pair_hash"].to_pylist()
            )

            assert not seen[cohort].intersection(
                current
            )

            assert not seen_pairs[cohort].intersection(
                pairs
            )

            seen[cohort].update(current)

            seen_pairs[cohort].update(pairs)

            tables[cohort] = table

            measured = coverage["splits"][split][cohort]

            assert measured["pairs"] == (
                EXPECTED[cohort][split]
            )

            assert measured["unknown_tokens"] == 0

            assert measured["vocabulary_coverage"] == 1.0

        primary = tables["primary"]
        sensitivity = tables["sensitivity"]

        index = {
            identity: position
            for position, identity in enumerate(
                identities(primary)
            )
        }

        selected = primary.take([
            index[identity]
            for identity in identities(sensitivity)
        ])

        assert selected.equals(sensitivity)

        if split == "train":
            assert primary.equals(sensitivity)

        print(
            split,
            "SENSITIVITY_FEATURE_PARITY=PASS",
        )

    assert len(seen["primary"]) == 111329
    assert len(seen["sensitivity"]) == 111230

    assert all(
        value == 0
        for group in cohorts["sensitivity_leakage"].values()
        for value in group.values()
    )

    for report in (
        cohorts,
        features,
        vocabulary,
        coverage,
    ):
        assert report["dataset_frozen"] is False
        assert report["training_started"] is False

    tracked_data = subprocess.check_output(
        ["git", "ls-files", "data-cleaning/data"],
        cwd=ROOT,
        text=True,
    )

    assert not tracked_data.strip()

    result = {
        "status": "preintegration_validated",
        "primary_pairs": 111329,
        "sensitivity_pairs": 111230,
        "numerical_features": 22,
        "numerical_artifacts_verified": 6,
        "vocabulary_capacity": 128,
        "learned_token_types": 81,
        "vocabulary_coverage": 1.0,
        "g2_encoder_validated": False,
        "sequence_artifacts_verified": 0,
        "dataset_frozen": False,
        "training_started": False,
        "manifest_sha256": {
            "cohorts": digest(cohort_path),
            "features": digest(
                DATA / "features/feature_manifest.json"
            ),
            "vocabulary": digest(
                vocabulary_manifest_path
            ),
            "vocabulary_coverage": digest(
                coverage_path
            ),
        },
    }

    destination = (
        DATA / "preintegration_validation.json"
    )

    destination.write_text(
        json.dumps(
            result,
            indent=4,
            allow_nan=False,
        ) + "\n"
    )

    print(json.dumps(result, indent=4))

    print("PREINTEGRATION_INTEGRITY=PASS")


if __name__ == "__main__":
    main()
