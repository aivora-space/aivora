import json
import subprocess

from datetime import datetime, timezone
from pathlib import Path

from canonical_feature_client import sha256_file

ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "data-cleaning/data/canonical/v2"

EVIDENCE = ROOT / "docs/evidence/g3/final"

SPLITS = ("train", "validation", "test")

COHORTS = ("primary", "sensitivity")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text())


def main():

    output = BASE / "dataset_freeze.json"

    require(
        not output.exists(),
        "Dataset freeze already exists",
    )

    require(
        not (EVIDENCE / "dataset_freeze.json").exists(),
        "Committed freeze record already exists",
    )

    final = read_json(
        BASE / "final_sequence_validation.json"
    )

    numerical = read_json(
        BASE / "numerical_parity_report.json"
    )

    vocabulary = read_json(
        BASE / "native_vocabulary/native_vocabulary_manifest.json"
    )

    sequences = read_json(
        BASE / "sequences/sequence_manifest.json"
    )

    features = read_json(
        BASE / "features/feature_manifest.json"
    )

    cohorts = read_json(
        BASE / "cohorts/cohort_manifest.json"
    )

    for report in (
        final,
        numerical,
        vocabulary,
        sequences,
        features,
        cohorts,
    ):
        require(
            report["status"] == "passed",
            "Unvalidated prerequisite",
        )

        require(
            report["training_started"] is False,
            "Training already started",
        )

    require(
        final["g2_encoder_validated"] is True
        and final["sequence_artifacts_verified"] == 6
        and final["primary_pairs"] == 111329
        and final["sensitivity_pairs"] == 111230,
        "Invalid sequence validation",
    )

    require(
        numerical["pairs_verified"] == 111329
        and numerical["feature_values_verified"] == 2449238
        and numerical["maximum_absolute_error"] == 0.0
        and numerical["operational_failures"] == 0,
        "Numerical parity prerequisite failed",
    )

    require(
        vocabulary["identifier_parity"] is True
        and vocabulary["frequency_parity"] is True
        and vocabulary["deterministic_serialization"] is True
        and vocabulary["source_partition"] == "train",
        "Invalid native vocabulary provenance",
    )

    require(
        sequences["operational_failures"] == 0,
        "Sequence extraction failures",
    )

    require(
        sha256_file(BASE / "sequences/sequence_manifest.json")
        == final["sequence_manifest_sha256"],
        "Sequence manifest identity mismatch",
    )

    require(
        sha256_file(BASE / "features/feature_manifest.json")
        == numerical["feature_manifest_sha256"],
        "Numerical manifest identity mismatch",
    )

    require(
        sha256_file(BASE / "cohorts/cohort_manifest.json")
        == numerical["cohort_manifest_sha256"]
        == sequences["cohort_manifest_sha256"],
        "Cohort manifest identity mismatch",
    )

    require(
        sha256_file(
            BASE / "native_vocabulary/native_vocabulary_manifest.json"
        )
        == final["native_vocabulary_manifest_sha256"]
        == sequences["native_vocabulary_manifest_sha256"],
        "Vocabulary manifest identity mismatch",
    )

    require(
        all(
            value == 0
            for group in cohorts["sensitivity_leakage"].values()
            for value in group.values()
        ),
        "Sensitivity leakage prerequisite failed",
    )

    artifacts = {}

    def register(path, expected=None):

        digest = sha256_file(path)

        require(
            expected is None or digest == expected,
            f"Artifact fingerprint mismatch: {path.name}",
        )

        artifacts[path.relative_to(BASE).as_posix()] = {
            "sha256": digest,
            "bytes": path.stat().st_size,
        }

    for split in SPLITS:

        for cohort in COHORTS:

            register(
                BASE / "cohorts" / f"{cohort}_{split}.parquet",
                cohorts[cohort][split]["output_sha256"],
            )

            register(
                BASE / "features"
                / f"features_{cohort}_{split}.parquet",
                features["splits"][split][
                    f"{cohort}_output_sha256"
                ],
            )

            register(
                BASE / "sequences"
                / f"sequences_{cohort}_{split}.parquet",
                sequences["splits"][split][
                    f"{cohort}_output_sha256"
                ],
            )

            require(
                final["splits"][split][cohort][
                    "historical_statistics_parity"
                ] is True,
                "Missing historical statistics parity",
            )

            require(
                final["splits"][split][cohort][
                    "numerical_identity_parity"
                ] is True,
                "Missing numerical identity parity",
            )

    register(
        BASE / "native_vocabulary/vocabulary.json",
        vocabulary["vocabulary_sha256"],
    )

    for name in (
        "cohorts/cohort_manifest.json",
        "features/feature_manifest.json",
        "vocabulary/vocabulary_manifest.json",
        "vocabulary_coverage/vocabulary_coverage_report.json",
        "native_vocabulary/native_vocabulary_manifest.json",
        "sequences/sequence_manifest.json",
        "final_sequence_validation.json",
        "numerical_parity_report.json",
    ):
        register(BASE / name)

    tracked = subprocess.check_output(
        ["git", "ls-files", "data-cleaning/data"],
        cwd=ROOT,
        text=True,
    )

    require(
        not tracked.strip(),
        "Experimental data must not be tracked",
    )

    report = {
        "schema_version": 1,
        "dataset": "Aivora Canonical Dataset V2",
        "status": "frozen",
        "frozen_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "base_git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip(),
        "dataset_frozen": True,
        "training_started": False,
        "project_owner_confirmation": {
            "dataset_use_authorized": True,
            "human_label_review_completed": True,
            "confirmation_source": "project owner declaration",
            "independent_license_verification": False,
            "reviewer_agreement_metrics_verified": False,
        },
        "primary_pairs": 111329,
        "sensitivity_pairs": 111230,
        "numerical_features": 22,
        "numerical_values_verified": 2449238,
        "maximum_numerical_error": 0.0,
        "sequence_length": 1024,
        "window_mask_length": 1022,
        "vocabulary_capacity": 128,
        "learned_token_types": 81,
        "vocabulary_digest": vocabulary["vocabulary_digest"],
        "vocabulary_fitted_on": "primary_train",
        "model_selection_partition": "validation",
        "test_partition_reserved_for_final_evaluation": True,
        "operational_failures": 0,
        "artifacts": artifacts,
    }

    content = json.dumps(
        report,
        indent=4,
        allow_nan=False,
    ) + "\n"

    with output.open("x", encoding="utf-8") as file:
        file.write(content)

    with (EVIDENCE / "dataset_freeze.json").open(
        "x",
        encoding="utf-8",
    ) as file:
        file.write(content)

    print(content)

    print("FROZEN_ARTIFACTS", len(artifacts))

    print("DATASET_FREEZE_SHA256", sha256_file(output))

    print("G3_DATASET_FREEZE=PASS")


if __name__ == "__main__":
    main()
