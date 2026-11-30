import copy
import hashlib
import json
import sys
import tempfile
import unittest

from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "scripts"),
)

from sequence_persistence import (
    SCHEMA,
    make_table,
    validate_record,
    verify_parquet,
    write_batch,
)


FIXTURES = ROOT / "tests/fixtures/g2-integration"

CASES = json.loads(
    (FIXTURES / "sequence-fixtures.json").read_text()
)

ASSIGNED = {2, 3, 4}


def synthetic_record(case, index=1):
    ids = list(case["expected_prefix"])

    ids.extend(
        case.get("expected_suffix", [])
    )

    ids.extend(
        [0] * case["expected_padding"]
    )

    original = case["original_tokens"]

    retained = min(original, 1024)

    invalid = set(
        case.get(
            "expected_invalid_window_indices",
            [],
        )
    )

    mask = [
        position + 3 <= retained
        and position not in invalid
        for position in range(1022)
    ]

    assert sum(mask) == (
        case["expected_valid_windows"]
    )

    assert ids.count(1) == (
        case["expected_unknown_retained"]
    )

    record = {
        "pair_hash": hashlib.sha256(
            str(index).encode()
        ).hexdigest(),
        "source_file": "synthetic",
        "source_row": index,
        "split": "train",
        "y": index % 2,
    }

    for side in ("code1", "code2"):
        record[f"{side}_ids"] = list(ids)

        record[f"{side}_window_mask"] = list(mask)

        record[f"{side}_original_tokens"] = original

        record[f"{side}_retained_tokens"] = retained

        record[f"{side}_truncated"] = (
            case["expected_truncated"]
        )

    return record


class SequencePersistenceTests(unittest.TestCase):

    def setUp(self):
        self.records = [
            synthetic_record(case, index)
            for index, case in enumerate(
                CASES, start=1
            )
        ]

    def test_all_boundary_fixtures(self):
        for record in self.records:
            validate_record(record, ASSIGNED)

    def test_schema_dimensions(self):
        table = make_table(
            self.records,
            ASSIGNED,
        )

        self.assertEqual(table.num_rows, 9)
        self.assertEqual(table.num_columns, 15)
        self.assertTrue(table.schema.equals(SCHEMA))

    def test_parquet_roundtrip(self):
        table = make_table(
            self.records,
            ASSIGNED,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sequences.parquet"

            with pq.ParquetWriter(
                path,
                SCHEMA,
                compression="zstd",
            ) as writer:
                write_batch(
                    writer,
                    self.records[:4],
                    ASSIGNED,
                )

                write_batch(
                    writer,
                    self.records[4:],
                    ASSIGNED,
                )

            self.assertEqual(
                verify_parquet(path, ASSIGNED),
                9,
            )

            self.assertTrue(
                pq.read_table(path).equals(table)
            )

    def test_unknown_is_valid(self):
        record = self.records[3]

        self.assertIn(
            1,
            record["code1_ids"][:3],
        )

        self.assertTrue(
            record["code1_window_mask"][0]
        )

        validate_record(record, ASSIGNED)

    def test_invalid_identifier(self):
        record = copy.deepcopy(self.records[2])

        record["code1_ids"][0] = 128

        with self.assertRaises(ValueError):
            validate_record(record, ASSIGNED)

    def test_unassigned_identifier(self):
        record = copy.deepcopy(self.records[2])

        record["code1_ids"][0] = 127

        with self.assertRaises(ValueError):
            validate_record(record, ASSIGNED)

    def test_padding_inside_sequence(self):
        record = copy.deepcopy(self.records[2])

        record["code1_ids"][0] = 0

        with self.assertRaises(ValueError):
            validate_record(record, ASSIGNED)

    def test_nonzero_padding(self):
        record = copy.deepcopy(self.records[2])

        record["code1_ids"][-1] = 2

        with self.assertRaises(ValueError):
            validate_record(record, ASSIGNED)

    def test_invalid_padding_window(self):
        record = copy.deepcopy(self.records[2])

        record["code1_window_mask"][1] = True

        with self.assertRaises(ValueError):
            validate_record(record, ASSIGNED)

    def test_invalid_seam_window(self):
        record = copy.deepcopy(self.records[-1])

        record["code1_window_mask"][510] = True

        with self.assertRaises(ValueError):
            validate_record(record, ASSIGNED)

    def test_invalid_second_seam_window(self):
        record = copy.deepcopy(self.records[-1])

        record["code1_window_mask"][511] = True

        with self.assertRaises(ValueError):
            validate_record(record, ASSIGNED)

    def test_wrong_truncation_metadata(self):
        record = copy.deepcopy(self.records[-1])

        record["code1_truncated"] = False

        with self.assertRaises(ValueError):
            validate_record(record, ASSIGNED)

    def test_wrong_retained_count(self):
        record = copy.deepcopy(self.records[2])

        record["code1_retained_tokens"] = 2

        with self.assertRaises(ValueError):
            validate_record(record, ASSIGNED)

    def test_invalid_label(self):
        record = copy.deepcopy(self.records[2])

        record["y"] = 2

        with self.assertRaises(ValueError):
            validate_record(record, ASSIGNED)

    def test_invalid_partition(self):
        record = copy.deepcopy(self.records[2])

        record["split"] = "unknown"

        with self.assertRaises(ValueError):
            validate_record(record, ASSIGNED)

    def test_duplicate_identity(self):
        record = self.records[0]

        with self.assertRaises(ValueError):
            make_table(
                [record, record],
                ASSIGNED,
            )

    def test_duplicate_across_batches(self):
        record = self.records[0]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicates.parquet"

            with pq.ParquetWriter(
                path,
                SCHEMA,
            ) as writer:
                write_batch(
                    writer,
                    [record],
                    ASSIGNED,
                )

                write_batch(
                    writer,
                    [record],
                    ASSIGNED,
                )

            with self.assertRaises(ValueError):
                verify_parquet(path, ASSIGNED)

    def test_invalid_sequence_length(self):
        record = copy.deepcopy(self.records[2])

        record["code1_ids"].pop()

        with self.assertRaises(ValueError):
            validate_record(record, ASSIGNED)

    def test_invalid_mask_length(self):
        record = copy.deepcopy(self.records[2])

        record["code1_window_mask"].pop()

        with self.assertRaises(ValueError):
            validate_record(record, ASSIGNED)


if __name__ == "__main__":
    unittest.main()
