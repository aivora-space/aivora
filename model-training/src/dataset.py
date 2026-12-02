import hashlib
import json
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data-cleaning/data/canonical/v2"
FREEZE_SHA = "68f8eda17b4eed1f6726127a619dff0a586d0ce0aeaaf0ada86e9b6659926b84"

FEATURES = tuple(f"F{i:02d}" for i in range(1, 23))

MODEL_FEATURES = {
    **{m: FEATURES[:11] for m in ("E01", "E02", "E03")},
    **{m: FEATURES[11:] for m in ("E04", "E05", "E06")},
    **{m: FEATURES for m in ("E07", "E08", "E09")},
}

EXPECTED_ROWS = {
    ("primary", "train"): 92253,
    ("primary", "validation"): 9579,
    ("sensitivity", "train"): 92253,
    ("sensitivity", "validation"): 9510,
}

IDENTITY = ["pair_hash", "split", "y"]


class DatasetError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise DatasetError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class NumericalData:
    x: np.ndarray
    y: np.ndarray
    hashes: tuple
    features: tuple


@dataclass(frozen=True)
class SequenceData:
    a: np.ndarray
    b: np.ndarray
    mask_a: np.ndarray
    mask_b: np.ndarray
    y: np.ndarray
    hashes: tuple
    original_count_a: np.ndarray
    original_count_b: np.ndarray


class FrozenDataset:
    def __init__(self):
        local = BASE / "dataset_freeze.json"
        committed = ROOT / "docs/evidence/g3/final/dataset_freeze.json"

        require(sha256(local) == FREEZE_SHA, "Local freeze mismatch")
        require(sha256(committed) == FREEZE_SHA, "Committed freeze mismatch")

        self.manifest = json.loads(local.read_text())

        require(self.manifest["status"] == "frozen", "Invalid freeze status")
        require(self.manifest["dataset_frozen"] is True, "Not frozen")
        require(len(self.manifest["artifacts"]) == 27, "Artifact count mismatch")

    def verified_path(self, relative):
        require(
            relative in self.manifest["artifacts"],
            "Unregistered artifact",
        )

        path = BASE / relative
        expected = self.manifest["artifacts"][relative]

        require(path.is_file(), f"Missing artifact: {relative}")
        require(path.stat().st_size == expected["bytes"], "Size mismatch")
        require(sha256(path) == expected["sha256"], "SHA-256 mismatch")

        return path

    def read(self, kind, split, cohort, columns):
        require(
            (cohort, split) in EXPECTED_ROWS,
            f"Forbidden partition or cohort: {cohort}/{split}",
        )

        relative = f"{kind}/{kind}_{cohort}_{split}.parquet"
        path = self.verified_path(relative)
        table = pq.read_table(path, columns=columns)

        require(
            table.num_rows == EXPECTED_ROWS[(cohort, split)],
            "Population mismatch",
        )

        require(
            all(table[c].null_count == 0 for c in columns),
            "Unexpected null values",
        )

        require(
            set(table["split"].to_pylist()) == {split},
            "Split mismatch",
        )

        hashes = tuple(table["pair_hash"].to_pylist())

        require(len(set(hashes)) == len(hashes), "Duplicate pair")

        y = table["y"].to_numpy()

        require(np.isin(y, [0, 1]).all(), "Invalid labels")

        return table, np.array(y, dtype=np.uint8), hashes

    def numerical(self, model, split, cohort="primary"):
        require(model in MODEL_FEATURES, "Unknown numerical model")

        features = MODEL_FEATURES[model]

        table, y, hashes = self.read(
            "features", split, cohort, IDENTITY + list(features)
        )

        require(
            all(str(table.schema.field(f).type) == "double" for f in features),
            "Invalid feature dtype",
        )

        x = np.ascontiguousarray(
            np.column_stack([table[f].to_numpy() for f in features]),
            dtype=np.float64,
        )

        require(np.isfinite(x).all(), "Nonfinite features")
        require(((x >= 0) & (x <= 1)).all(), "Features outside range")

        return NumericalData(x, y, hashes, features)

    def sequences(self, split, cohort="primary"):
        names = [
            "code1_ids",
            "code2_ids",
            "code1_window_mask",
            "code2_window_mask",
        ]

        table, y, hashes = self.read(
            "sequences", split, cohort, IDENTITY + names + ["code1_original_tokens", "code2_original_tokens"]
        )

        arrays = []

        for index, name in enumerate(names):
            width = 1024 if index < 2 else 1022
            dtype = np.uint8 if index < 2 else np.bool_

            column = table[name].combine_chunks()

            require(column.type.list_size == width, "Sequence width mismatch")

            flat = column.flatten()

            require(flat.null_count == 0, "Null sequence element")

            values = flat.to_numpy(zero_copy_only=False)

            require(values.dtype == dtype, "Sequence dtype mismatch")

            values = np.array(values.reshape(len(y), width), copy=True)

            if index < 2:
                require((values < 128).all(), "Token out of range")

            arrays.append(values)

        counts = []
        for name in ("code1_original_tokens", "code2_original_tokens"):
            values = table[name].to_numpy()
            require(values.dtype == np.uint32, "Invalid original count dtype")
            require((values <= 65536).all(), "Original count exceeds limit")
            counts.append(np.array(values, copy=True))

        return SequenceData(*arrays, y, hashes, *counts)


if __name__ == "__main__":
    dataset = FrozenDataset()

    for split in ("train", "validation"):
        for model in ("E01", "E04", "E07"):
            data = dataset.numerical(model, split)
            print(model, split, data.x.shape, data.x.dtype)

        seq = dataset.sequences(split)

        require(seq.hashes == data.hashes, "Pair identity mismatch")
        require(np.array_equal(seq.y, data.y), "Label mismatch")

        print("E10", split, seq.a.shape, seq.mask_a.shape)

        del seq

    try:
        dataset.numerical("E07", "test")
    except DatasetError:
        print("TEST_ACCESS=REJECTED")
    else:
        raise RuntimeError("Test access was not blocked")

    print("G4_DATASET_LOADER=PASS")
