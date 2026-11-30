import sys
import tempfile
import unittest

from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "scripts"),
)

from canonical_feature_client import (
    CanonicalFeatureClient,
    FeatureExtractionError,
    unique_json_object,
    reject_constant,
)


class FeatureClientTransportTests(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()

        self.addCleanup(self.directory.cleanup)

    def create_worker(self, behavior):
        path = Path(self.directory.name) / "worker"

        path.write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            "import time\n"
            "sys.stdin.readline()\n"
            + behavior
            + "\n"
        )

        path.chmod(0o700)

        return path

    def assert_worker_failure(self, behavior, message):
        binary = self.create_worker(behavior)

        with CanonicalFeatureClient(
            binary,
            timeout=0.5,
        ) as client:

            process = client.process

            with self.assertRaisesRegex(
                FeatureExtractionError,
                message,
            ):
                client.extract("x = 1", "y = 2")

            self.assertIsNone(client.process)
            self.assertIsNotNone(process.poll())
            self.assertEqual(client.requests, 1)

    def test_timeout(self):
        self.assert_worker_failure(
            "time.sleep(60)",
            "deadline exceeded",
        )

    def test_partial_response_timeout(self):
        self.assert_worker_failure(
            "print('{', end='', flush=True)\n"
            "time.sleep(60)",
            "deadline exceeded",
        )

    def test_worker_exit(self):
        self.assert_worker_failure(
            "sys.exit(7)",
            "output closed",
        )

    def test_clean_unexpected_exit(self):
        self.assert_worker_failure(
            "sys.exit(0)",
            "output closed",
        )

    def test_oversized_response(self):
        self.assert_worker_failure(
            "print('x' * 9000, flush=True)",
            "exceeds transport limit",
        )

    def test_duplicate_response_fields(self):
        self.assert_worker_failure(
            """print('{"version":1,"version":2}', flush=True)""",
            "Duplicate JSON response field",
        )

    def test_nonfinite_json_response(self):
        self.assert_worker_failure(
            """print('{"features":NaN}', flush=True)""",
            "Invalid JSON constant",
        )

    def test_multiple_responses(self):
        self.assert_worker_failure(
            """print('{}\\n{}', flush=True)""",
            "additional response bytes",
        )

    def test_duplicate_json_helper(self):
        with self.assertRaises(FeatureExtractionError):
            unique_json_object([
                ("version", 1),
                ("version", 2),
            ])

    def test_nonfinite_constant_helper(self):
        for value in ("NaN", "Infinity", "-Infinity"):
            with self.assertRaises(FeatureExtractionError):
                reject_constant(value)


if __name__ == "__main__":
    unittest.main()
