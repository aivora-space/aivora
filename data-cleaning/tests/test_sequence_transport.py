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

RELEASE = (
    ROOT
    / "feature-extraction/aivora-sovereign-engine"
    / "target/release"
)


class SequenceTransportTests(unittest.TestCase):

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()

        self.root = Path(self.temporary.name)

        self.vocabulary = self.root / "vocabulary.json"

        observations = [
            {"token_hex": b"IDENT".hex(), "frequency": 100},
            {"token_hex": b"NUMBER".hex(), "frequency": 50},
            {"token_hex": b"=".hex(), "frequency": 25},
        ]

        artifact = subprocess.check_output(
            [str(RELEASE / "aivora-vocabulary-builder")],
            input=json.dumps(observations).encode(),
            timeout=10,
        )

        self.vocabulary.write_bytes(artifact)

        vocabulary = json.loads(artifact)

        self.digest = vocabulary["sha256"]

        self.assigned = {
            entry["id"]
            for entry in vocabulary["entries"]
        }

    def tearDown(self):
        self.temporary.cleanup()

    def worker(self, body):
        path = self.root / "worker"

        path.write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            "import time\n"
            "sys.stdin.readline()\n"
            + body
            + "\n"
        )

        path.chmod(0o700)

        return path

    def assert_rejected(self, body):
        client = CanonicalSequenceClient(
            self.worker(body),
            self.vocabulary,
            self.digest,
            self.assigned,
            timeout=0.25,
        )

        with client:
            process = client.process

            with self.assertRaises(ValueError):
                client.extract("x = 1")

            self.assertIsNone(client.process)
            self.assertIsNotNone(process.poll())
            self.assertEqual(client.requests, 1)

    def test_timeout(self):
        self.assert_rejected(
            "time.sleep(10)"
        )

    def test_partial_response_timeout(self):
        self.assert_rejected(
            "sys.stdout.write('{')\n"
            "sys.stdout.flush()\n"
            "time.sleep(10)"
        )

    def test_worker_exit(self):
        self.assert_rejected(
            "sys.exit(1)"
        )

    def test_unexpected_clean_exit(self):
        self.assert_rejected(
            "sys.exit(0)"
        )

    def test_oversized_response(self):
        self.assert_rejected(
            "print('x' * 20000, flush=True)"
        )

    def test_malformed_json(self):
        self.assert_rejected(
            "print('{invalid}', flush=True)"
        )

    def test_multiple_responses(self):
        self.assert_rejected(
            "sys.stdout.write('{}\\n{}\\n')\n"
            "sys.stdout.flush()"
        )

    def test_nonfinite_json(self):
        self.assert_rejected(
            """print('{"value":NaN}', flush=True)"""
        )

    def test_duplicate_fields(self):
        self.assert_rejected(
            """print('{"id":1,"id":2}', flush=True)"""
        )


if __name__ == "__main__":
    unittest.main()
