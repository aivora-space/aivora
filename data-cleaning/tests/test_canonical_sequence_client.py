import copy
import json
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "data-cleaning/scripts"),
)

from canonical_sequence_client import (
    CanonicalSequenceClient,
    validate_response,
)

RELEASE = (
    ROOT
    / "feature-extraction/aivora-sovereign-engine"
    / "target/release"
)

BUILDER = RELEASE / "aivora-vocabulary-builder"
EXTRACTOR = RELEASE / "aivora-sequence-extractor"


class SequenceClientTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.path = (
            Path(cls.temporary.name)
            / "vocabulary.json"
        )

        observations = [
            {
                "token_hex": b"IDENT".hex(),
                "frequency": 100,
            },
            {
                "token_hex": b"NUMBER".hex(),
                "frequency": 50,
            },
            {
                "token_hex": b"=".hex(),
                "frequency": 25,
            },
        ]

        artifact = subprocess.check_output(
            [str(BUILDER)],
            input=json.dumps(observations).encode(),
            timeout=10,
        )

        cls.path.write_bytes(artifact)

        vocabulary = json.loads(artifact)

        cls.digest = vocabulary["sha256"]

        cls.assigned = {
            entry["id"]
            for entry in vocabulary["entries"]
        }

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def client(self):
        return CanonicalSequenceClient(
            EXTRACTOR,
            self.path,
            self.digest,
            self.assigned,
        )

    def baseline(self):
        with self.client() as client:
            return client.extract(
                "x = 1",
                expected_count=3,
            )

    def validate(self, response):
        return validate_response(
            response,
            "sequence-1",
            "x = 1",
            self.digest,
            self.assigned,
            3,
        )

    def test_minimum_sequence(self):
        response = self.baseline()

        self.assertEqual(
            response["ids"],
            [2, 4, 3] + [0] * 1021,
        )

        self.assertEqual(
            response["window_mask"],
            [True] + [False] * 1021,
        )

    def test_persistent_worker(self):
        with self.client() as client:
            for _ in range(10):
                result = client.extract("x = 1")
                self.assertTrue(result["valid"])

            self.assertEqual(client.requests, 10)

    def test_unknown_token(self):
        with self.client() as client:
            result = client.extract("x + 1")

            self.assertEqual(result["ids"][:3], [2, 1, 3])
            self.assertEqual(result["unknown_tokens"], 1)
            self.assertTrue(result["window_mask"][0])

    def test_boundaries(self):
        with self.client() as client:
            for count in (1, 2, 3, 512, 1023, 1024):
                source = " ".join(["x"] * count)

                result = client.extract(
                    source,
                    expected_count=count,
                )

                self.assertEqual(
                    result["ids"],
                    [2] * count + [0] * (1024 - count),
                )

                self.assertEqual(
                    sum(result["window_mask"]),
                    max(0, count - 2),
                )

                self.assertFalse(result["truncated"])

    def test_truncation(self):
        with self.client() as client:
            for discarded in (1, 432):
                source = " ".join(
                    ["x"] * 512
                    + ["+"] * discarded
                    + ["1"] * 512
                )

                result = client.extract(
                    source,
                    expected_count=1024 + discarded,
                )

                self.assertEqual(
                    result["ids"],
                    [2] * 512 + [3] * 512,
                )

                self.assertTrue(result["truncated"])
                self.assertEqual(result["unknown_tokens"], 0)

                self.assertEqual(
                    sum(result["window_mask"]),
                    1020,
                )

                self.assertFalse(result["window_mask"][510])
                self.assertFalse(result["window_mask"][511])

    def test_source_hash_mismatch(self):
        with self.client() as client:
            with self.assertRaises(ValueError):
                client.extract(
                    "x = 1",
                    expected_exact="0" * 64,
                )

            self.assertEqual(client.requests, 0)

    def test_count_mismatch_closes_worker(self):
        with self.client() as client:
            with self.assertRaises(ValueError):
                client.extract(
                    "x = 1",
                    expected_count=4,
                )

            self.assertIsNone(client.process)

    def test_cleanup(self):
        client = self.client()

        with client:
            process = client.process
            client.extract("x = 1")

        self.assertIsNone(client.process)
        self.assertEqual(process.returncode, 0)

    def test_corrupt_responses(self):
        baseline = self.baseline()

        changes = [
            ("protocol", "invalid"),
            ("version", True),
            ("operation", "invalid"),
            ("id", "wrong-id"),
            ("valid", False),
            ("error_code", "failure"),
            ("source_sha256", "0" * 64),
            ("vocabulary_digest", "0" * 64),
            ("original_tokens", 4),
            ("retained_tokens", 4),
            ("truncated", True),
            ("unknown_tokens", 1),
        ]

        for key, value in changes:
            with self.subTest(field=key):
                corrupt = copy.deepcopy(baseline)
                corrupt[key] = value

                with self.assertRaises(ValueError):
                    self.validate(corrupt)

    def test_invalid_id(self):
        corrupt = self.baseline()
        corrupt["ids"][0] = 127

        with self.assertRaises(ValueError):
            self.validate(corrupt)

    def test_invalid_mask(self):
        corrupt = self.baseline()
        corrupt["window_mask"][0] = False

        with self.assertRaises(ValueError):
            self.validate(corrupt)

    def test_missing_field(self):
        corrupt = self.baseline()
        del corrupt["unknown_tokens"]

        with self.assertRaises(ValueError):
            self.validate(corrupt)

    def test_extra_field(self):
        corrupt = self.baseline()
        corrupt["extra"] = True

        with self.assertRaises(ValueError):
            self.validate(corrupt)


if __name__ == "__main__":
    unittest.main()
