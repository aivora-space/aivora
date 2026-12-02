"""Verified validation and training warmup access."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "model-training/src"))

from dataset import FrozenDataset, FREEZE_SHA


VALIDATION_ROWS = 9579
TRAINING_ROWS = 92253


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_sha256(source):
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def validate_source(row):
    for side in ("code1", "code2"):
        value = row[side]

        require(
            type(value) is str
            and 0 < len(value.encode("utf-8")) <= 65536,
            "Invalid source",
        )

        require(
            source_sha256(value) == row[f"{side}_sha256"],
            "Source identity mismatch",
        )


def load_validation():
    dataset = FrozenDataset()

    cohort = dataset.verified_path(
        "cohorts/primary_validation.parquet"
    )

    features = dataset.verified_path(
        "features/features_primary_validation.parquet"
    )

    sequences = dataset.verified_path(
        "sequences/sequences_primary_validation.parquet"
    )

    columns = [
        "pair_hash",
        "source_file",
        "source_row",
        "similar",
        "code1",
        "code2",
        "code1_sha256",
        "code2_sha256",
        "code1_group",
        "code2_group",
        "code1_tokens",
        "code2_tokens",
    ]

    source = pq.read_table(
        cohort,
        columns=columns,
    ).to_pylist()

    identity = [
        "pair_hash", "source_file", "source_row", "split", "y"
    ]

    lexical = pq.read_table(
        features,
        columns=identity + ["F01"],
    ).to_pylist()

    sequential = pq.read_table(
        sequences,
        columns=identity + [
            "code1_original_tokens",
            "code2_original_tokens",
            "code1_truncated",
            "code2_truncated",
        ],
    ).to_pylist()

    require(
        len(source) == len(lexical) == len(sequential)
        == VALIDATION_ROWS,
        "Validation population mismatch",
    )

    sources = []
    metadata = []
    seen = set()

    for row, feature, sequence in zip(
        source, lexical, sequential
    ):
        pair = row["pair_hash"]

        require(pair not in seen, "Duplicate pair")
        seen.add(pair)

        require(
            all(feature[k] == sequence[k] for k in identity),
            "Representation identity mismatch",
        )

        require(
            all(row[k] == feature[k] for k in (
                "pair_hash", "source_file", "source_row"
            )),
            "Cohort identity mismatch",
        )

        require(
            feature["split"] == "validation",
            "Invalid partition",
        )

        require(
            row["similar"] == feature["y"]
            and row["similar"] in (0, 1),
            "Label mismatch",
        )

        validate_source(row)

        for side in ("code1", "code2"):
            require(
                row[f"{side}_tokens"]
                == sequence[f"{side}_original_tokens"],
                "Token count mismatch",
            )

            require(
                sequence[f"{side}_truncated"]
                == (row[f"{side}_tokens"] > 1024),
                "Truncation mismatch",
            )

        require(
            np.isfinite(feature["F01"])
            and 0 <= feature["F01"] <= 1,
            "Invalid lexical feature",
        )

        sources.append({
            "pair_hash": pair,
            "code1": row["code1"],
            "code2": row["code2"],
            "y_true": row["similar"],
            "synthetic": False,
        })

        metadata.append({
            "pair_hash": pair,
            "split": "primary_validation",
            "y_true": row["similar"],
            "code1_group": row["code1_group"],
            "code2_group": row["code2_group"],
            "code1_tokens": row["code1_tokens"],
            "code2_tokens": row["code2_tokens"],
            "F01": feature["F01"],
        })

    return sources, metadata


def load_warmup(count=200, seed=2026):
    require(
        type(count) is int and 1 <= count <= TRAINING_ROWS,
        "Invalid warmup count",
    )

    dataset = FrozenDataset()

    path = dataset.verified_path(
        "cohorts/primary_train.parquet"
    )

    table = pq.read_table(
        path,
        columns=[
            "pair_hash",
            "code1",
            "code2",
            "code1_sha256",
            "code2_sha256",
        ],
    )

    require(
        table.num_rows == TRAINING_ROWS,
        "Training population mismatch",
    )

    rng = np.random.default_rng(seed)

    indices = rng.choice(
        table.num_rows,
        size=count,
        replace=False,
    )

    rows = table.take(indices).to_pylist()

    output = []

    for row in rows:
        validate_source(row)

        output.append({
            "pair_hash": row["pair_hash"],
            "code1": row["code1"],
            "code2": row["code2"],
        })

    require(
        len({row["pair_hash"] for row in output}) == count,
        "Duplicate warmup pair",
    )

    return output
