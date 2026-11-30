import hashlib
import sys
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "data-cleaning/scripts"),
)

from canonical_audit_client import (
    AuditOperationalError,
    AuditProtocolError,
    AuditTransportError,
    CanonicalAuditClient,
    validate_response,
)

BINARY = (
    ROOT
    / "feature-extraction/aivora-sovereign-engine"
    / "target/release/aivora-extractor"
)


class CanonicalAuditClientTests(unittest.TestCase):

    def test_valid_source(self):
        with CanonicalAuditClient(BINARY) as client:
            response = client.audit("x = 1")

            self.assertTrue(response["valid"])
            self.assertEqual(response["byte_count"], 5)
            self.assertEqual(response["token_count"], 3)
            self.assertEqual(response["ast_node_count"], 4)
            self.assertEqual(response["ast_max_depth"], 2)

    def test_known_fingerprints(self):
        with CanonicalAuditClient(BINARY) as client:
            response = client.audit("x = 1")

            self.assertEqual(
                response["exact_sha256"],
                "8ff436def1451285599a1b1ad70800493b8dcafde2912e1a38345633054e4c26",
            )

            self.assertEqual(
                response["normalized_sha256"],
                "f0d8e2c01d9ad98ed0527c87c31325461f7a22994ef3e2c7c5d3f88552a7cb3f",
            )

    def test_unicode_source(self):
        source = "nombre = 'México 🦀'"

        with CanonicalAuditClient(BINARY) as client:
            response = client.audit(source)

            self.assertTrue(response["valid"])

            self.assertEqual(
                response["byte_count"],
                len(source.encode("utf-8")),
            )

            self.assertEqual(
                response["exact_sha256"],
                hashlib.sha256(
                    source.encode("utf-8")
                ).hexdigest(),
            )

    def test_invalid_syntax(self):
        with CanonicalAuditClient(BINARY) as client:
            response = client.audit("def broken(")

            self.assertFalse(response["valid"])
            self.assertEqual(
                response["error_code"], "invalid_syntax"
            )

            self.assertEqual(
                response["error_category"], "compatibility"
            )

            self.assertIsNotNone(response["exact_sha256"])
            self.assertIsNone(response["ast_node_count"])

    def test_empty_tokens(self):
        with CanonicalAuditClient(BINARY) as client:
            response = client.audit("")

            self.assertFalse(response["valid"])

            self.assertEqual(
                response["error_code"], "empty_tokens"
            )

    def test_oversized_source(self):
        with CanonicalAuditClient(BINARY) as client:
            response = client.audit("x" * 65_537)

            self.assertFalse(response["valid"])

            self.assertEqual(
                response["error_code"], "source_too_large"
            )

    def test_persistent_process(self):
        with CanonicalAuditClient(BINARY) as client:
            pid = client.process.pid

            self.assertTrue(client.audit("pass")["valid"])

            self.assertFalse(
                client.audit("def broken(")["valid"]
            )

            self.assertTrue(
                client.audit("x = 1")["valid"]
            )

            self.assertEqual(client.process.pid, pid)
            self.assertEqual(client.requests, 3)

    def test_expected_hash_mismatch(self):
        with CanonicalAuditClient(BINARY) as client:
            with self.assertRaises(ValueError):
                client.audit(
                    "pass",
                    expected_hash="0" * 64,
                )

            self.assertEqual(client.requests, 0)

    def test_cache_hit(self):
        with CanonicalAuditClient(BINARY) as client:
            first = client.audit("pass")
            second = client.audit("pass")

            self.assertEqual(first, second)
            self.assertEqual(client.requests, 1)
            self.assertEqual(client.cache_hits, 1)

    def test_cache_eviction(self):
        with CanonicalAuditClient(
            BINARY, cache_size=1
        ) as client:
            client.audit("pass")
            client.audit("x = 1")
            client.audit("pass")

            self.assertEqual(client.requests, 3)
            self.assertEqual(client.cache_hits, 0)
            self.assertEqual(len(client.cache), 1)

    def test_cache_disabled(self):
        with CanonicalAuditClient(
            BINARY, cache_size=0
        ) as client:
            client.audit("pass")
            client.audit("pass")

            self.assertEqual(client.requests, 2)
            self.assertEqual(client.cache_hits, 0)

    def test_cache_mutation_isolation(self):
        with CanonicalAuditClient(BINARY) as client:
            response = client.audit("pass")
            response["valid"] = False

            cached = client.audit("pass")

            self.assertTrue(cached["valid"])

    def test_binary_identity(self):
        with CanonicalAuditClient(BINARY) as client:
            with BINARY.open("rb") as file:
                expected = hashlib.file_digest(
                    file, "sha256"
                ).hexdigest()

            self.assertEqual(
                client.binary_sha256, expected
            )

            client.audit("pass")
            key = next(iter(client.cache))

            self.assertEqual(key[0], expected)
            self.assertEqual(key[1], 1)

    def test_response_fingerprint_mismatch(self):
        with CanonicalAuditClient(BINARY) as client:
            response = client.audit("pass")
            response["exact_sha256"] = "0" * 64

            with self.assertRaises(AuditProtocolError):
                validate_response(
                    response, response["id"], 4
                )

    def test_response_internal_error(self):
        with CanonicalAuditClient(BINARY) as client:
            response = client.audit("pass")

            response.update({
                "valid": False,
                "ast_node_count": None,
                "ast_max_depth": None,
                "error_code": "internal_error",
                "error_category": "internal",
                "error_detail": "Synthetic internal failure",
            })

            with self.assertRaises(AuditOperationalError):
                validate_response(
                    response, response["id"], 4
                )

    def test_response_resource_error(self):
        with CanonicalAuditClient(BINARY) as client:
            response = client.audit("pass")

            response.update({
                "valid": False,
                "ast_node_count": None,
                "ast_max_depth": None,
                "error_code": "allocation_failed",
                "error_category": "resource",
                "error_detail": "Synthetic allocation failure",
            })

            with self.assertRaises(AuditOperationalError):
                validate_response(
                    response, response["id"], 4
                )

    def test_encoded_request_limit(self):
        with CanonicalAuditClient(BINARY) as client:
            with self.assertRaises(AuditProtocolError):
                client.audit(chr(0) * 100_000)

            self.assertEqual(client.requests, 0)
            self.assertTrue(client.audit("pass")["valid"])

    def test_process_cleanup(self):
        with CanonicalAuditClient(BINARY) as client:
            process = client.process
            client.audit("pass")

        self.assertIsNone(client.process)
        self.assertIsNotNone(process.poll())

        with self.assertRaises(AuditTransportError):
            client.audit("pass")


if __name__ == "__main__":
    unittest.main()
