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

from canonical_sequence_client import CanonicalSequenceClient

from test_sequence_persistence import (
    CASES,
    ASSIGNED,
    synthetic_record,
)

RELEASE = (
    ROOT
    / "feature-extraction/aivora-sovereign-engine"
    / "target/release"
)


class OriginalFixtureParityTests(unittest.TestCase):

    def test_all_original_fixtures(self):

        observations = [
            {"token_hex": b"IDENT".hex(), "frequency": 3},
            {"token_hex": b"NUMBER".hex(), "frequency": 2},
            {"token_hex": b"=".hex(), "frequency": 1},
        ]

        artifact = subprocess.check_output(
            [str(RELEASE / "aivora-vocabulary-builder")],
            input=json.dumps(observations).encode(),
            timeout=10,
        )

        vocabulary = json.loads(artifact)

        sources = [
            "pass",
            "return x",
            "x = 1",
            "x + 1",
            " ".join(["x"] * 512),
            " ".join(["x"] * 1023),
            " ".join(["x"] * 1024),
            " ".join(
                ["x"] * 512
                + ["+"]
                + ["1"] * 512
            ),
            " ".join(
                ["x"] * 512
                + ["+"] * 432
                + ["1"] * 512
            ),
        ]

        self.assertEqual(len(CASES), 9)

        self.assertEqual(len(sources), len(CASES))

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "vocabulary.json"

            path.write_bytes(artifact)

            with CanonicalSequenceClient(
                RELEASE / "aivora-sequence-extractor",
                path,
                vocabulary["sha256"],
                ASSIGNED,
            ) as client:

                for index, (case, source) in enumerate(
                    zip(CASES, sources),
                    start=1,
                ):

                    with self.subTest(fixture=index):

                        expected = synthetic_record(
                            case,
                            index,
                        )

                        actual = client.extract(
                            source,
                            expected_count=case["original_tokens"],
                        )

                        self.assertEqual(
                            actual["ids"],
                            expected["code1_ids"],
                        )

                        self.assertEqual(
                            actual["window_mask"],
                            expected["code1_window_mask"],
                        )

                        self.assertEqual(
                            actual["original_tokens"],
                            expected["code1_original_tokens"],
                        )

                        self.assertEqual(
                            actual["retained_tokens"],
                            expected["code1_retained_tokens"],
                        )

                        self.assertEqual(
                            actual["truncated"],
                            expected["code1_truncated"],
                        )

                        self.assertEqual(
                            actual["unknown_tokens"],
                            case["expected_unknown_retained"],
                        )

                        print(
                            f"ORIGINAL_FIXTURE_{index}=PASS",
                            flush=True,
                        )


if __name__ == "__main__":
    unittest.main()
