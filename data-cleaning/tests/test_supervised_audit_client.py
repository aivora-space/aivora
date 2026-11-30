import hashlib
import json
import resource
import signal
import sys
import tempfile
import time
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "data-cleaning/scripts"),
)

from canonical_audit_client import (
    AuditProtocolError,
    AuditOperationalError,
)

from supervised_audit_client import (
    ResourcePolicy,
    SupervisedAuditClient,
    classify_exit,
    signal_name,
)

BINARY = (
    ROOT
    / "feature-extraction/aivora-sovereign-engine"
    / "target/release/aivora-extractor"
)

WORKER_CODE = '''
import hashlib
import json
import os
import resource
import signal
import sys
import time

for line in sys.stdin:
    request = json.loads(line)
    source = request["source"]
    raw = source.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()

    if source == "TIMEOUT":
        time.sleep(60)

    if source == "SIGKILL":
        os.kill(os.getpid(), signal.SIGKILL)

    if source == "SIGABRT":
        os.abort()

    if source == "EXIT_ZERO":
        sys.exit(0)

    if source == "EXIT_NONZERO":
        sys.exit(7)

    if source == "BAD_JSON":
        print("{invalid", flush=True)
        continue

    if source == "DUPLICATE_JSON":
        print('{"version":1,"version":1}', flush=True)
        continue

    if source == "NONFINITE_JSON":
        print('{"version":NaN}', flush=True)
        continue

    if source == "OVERSIZED_RESPONSE":
        print("x" * 9000, flush=True)
        continue

    if source == "PARTIAL_RESPONSE":
        sys.stdout.write("{")
        sys.stdout.flush()
        time.sleep(60)

    response = {
        "version": 1,
        "operation": "audit",
        "id": request["id"],
        "valid": True,
        "byte_count": len(raw),
        "token_count": 1,
        "exact_sha256": digest,
        "normalized_sha256": digest,
        "ast_node_count": 2,
        "ast_max_depth": 1,
        "error_code": None,
        "error_category": None,
        "error_detail": None,
    }

    if source == "LIMIT_CHECK":
        assert resource.getrlimit(
            resource.RLIMIT_AS
        ) == (134217728, 134217728)

        assert resource.getrlimit(
            resource.RLIMIT_STACK
        ) == (8388608, 8388608)

        assert resource.getrlimit(
            resource.RLIMIT_CORE
        ) == (0, 0)

    if source == "MEMORY":
        try:
            allocation = bytearray(
                256 * 1024 * 1024
            )
        except MemoryError:
            response.update({
                "valid": False,
                "token_count": None,
                "exact_sha256": None,
                "normalized_sha256": None,
                "ast_node_count": None,
                "ast_max_depth": None,
                "error_code": "allocation_failed",
                "error_category": "resource",
                "error_detail": "Synthetic allocation failure",
            })
        else:
            sys.exit(99)

    if source == "INTERNAL":
        response.update({
            "valid": False,
            "ast_node_count": None,
            "ast_max_depth": None,
            "error_code": "internal_error",
            "error_category": "internal",
            "error_detail": "Synthetic internal failure",
        })

    if source == "BAD_HASH":
        response["exact_sha256"] = "0" * 64

    if source == "BAD_ID":
        response["id"] = "incorrect"

    print(json.dumps(response), flush=True)
'''


class SupervisedAuditTests(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

        self.worker = (
            Path(self.directory.name) / "worker"
        )

        self.worker.write_text(
            "#!" + sys.executable
            + chr(10)
            + WORKER_CODE
        )

        self.worker.chmod(0o700)

        self.policy = ResourcePolicy(
            memory_bytes=128 * 1024 * 1024,
            timeout=0.5,
            cache_size=8,
        )

    def synthetic(self):
        return SupervisedAuditClient(
            self.worker,
            self.policy,
        )

    def test_real_extractor(self):
        with SupervisedAuditClient(BINARY) as client:
            result = client.audit("x = 1")
            self.assertEqual(result.status, "compatible")
            self.assertEqual(
                result.response["ast_node_count"], 4
            )

    def test_real_worker_limits(self):
        with SupervisedAuditClient(BINARY) as client:
            client.audit("pass")
            pid = client.client.process.pid

            for limit, expected in (
                (
                    resource.RLIMIT_AS,
                    client.policy.memory_bytes,
                ),
                (
                    resource.RLIMIT_STACK,
                    client.policy.stack_bytes,
                ),
                (resource.RLIMIT_CORE, 0),
            ):
                self.assertEqual(
                    resource.prlimit(pid, limit),
                    (expected, expected),
                )

    def test_real_incompatible_source(self):
        with SupervisedAuditClient(BINARY) as client:
            result = client.audit("def broken(")

            self.assertEqual(
                result.status, "incompatible"
            )

            self.assertEqual(
                result.response["error_code"],
                "invalid_syntax",
            )

            self.assertEqual(
                client.statistics["operational_failures"],
                0,
            )

    def test_preflight_without_worker(self):
        with SupervisedAuditClient(BINARY) as client:
            source = chr(0) * 100_000
            result = client.audit(source)

            self.assertEqual(
                result.status, "incompatible"
            )

            self.assertEqual(
                result.origin, "supervisor_preflight"
            )

            self.assertEqual(
                result.response["error_code"],
                "source_too_large",
            )

            self.assertEqual(
                client.statistics["workers_started"], 0
            )

            self.assertEqual(
                client.statistics["rust_requests"], 0
            )

    def test_unicode_preflight_uses_bytes(self):
        with SupervisedAuditClient(BINARY) as client:
            result = client.audit("é" * 32_769)

            self.assertEqual(
                result.byte_count, 65_538
            )

            self.assertEqual(
                result.status, "incompatible"
            )

    def test_cache_accounting(self):
        with SupervisedAuditClient(BINARY) as client:
            first = client.audit("pass")
            second = client.audit("pass")

            self.assertEqual(first, second)
            self.assertEqual(
                client.statistics["rust_requests"], 1
            )
            self.assertEqual(
                client.statistics["cache_hits"], 1
            )

    def test_limits_inside_synthetic_worker(self):
        with self.synthetic() as client:
            result = client.audit("LIMIT_CHECK")

            self.assertEqual(
                result.status, "compatible"
            )

    def test_memory_limit_enforcement(self):
        with self.synthetic() as client:
            result = client.audit("MEMORY")

            self.assertEqual(
                result.status, "operational_failure"
            )

            self.assertEqual(
                result.failure_code, "allocation_failed"
            )

            self.assertIsNone(client.client)

    def test_memory_failure_recovery(self):
        with self.synthetic() as client:
            client.audit("MEMORY")
            result = client.audit("NORMAL")

            self.assertEqual(
                result.status, "compatible"
            )

            self.assertEqual(
                client.statistics["workers_started"], 2
            )

    def test_timeout_enforcement(self):
        with self.synthetic() as client:
            started = time.monotonic()
            result = client.audit("TIMEOUT")
            elapsed = time.monotonic() - started

            self.assertEqual(
                result.status, "operational_failure"
            )

            self.assertEqual(
                result.failure_code, "timeout"
            )

            self.assertGreaterEqual(elapsed, 0.4)
            self.assertLess(elapsed, 3.0)
            self.assertIsNone(client.client)

    def test_partial_response_timeout(self):
        with self.synthetic() as client:
            result = client.audit(
                "PARTIAL_RESPONSE"
            )

            self.assertEqual(
                result.failure_code, "timeout"
            )

    def test_timeout_no_automatic_retry(self):
        with self.synthetic() as client:
            client.audit("TIMEOUT")

            self.assertEqual(
                client.statistics["workers_started"], 1
            )

            self.assertEqual(
                client.statistics["rust_requests"], 1
            )

    def test_timeout_worker_recovery(self):
        with self.synthetic() as client:
            client.audit("NORMAL")
            process = client.client.process

            client.audit("TIMEOUT")

            self.assertIsNotNone(process.poll())

            result = client.audit("NORMAL")

            self.assertEqual(
                result.status, "compatible"
            )

            self.assertEqual(
                client.statistics["workers_started"], 2
            )

            self.assertEqual(
                client.statistics["rust_requests"], 3
            )

    def test_sigkill_classification(self):
        with self.synthetic() as client:
            result = client.audit("SIGKILL")

            self.assertEqual(
                result.status, "operational_failure"
            )

            self.assertEqual(
                result.return_code, -9
            )

            self.assertEqual(
                result.signal_name, "SIGKILL"
            )

    def test_sigabrt_classification(self):
        with self.synthetic() as client:
            result = client.audit("SIGABRT")

            self.assertEqual(
                result.status, "operational_failure"
            )

            self.assertEqual(
                result.return_code,
                -int(signal.SIGABRT),
            )

            self.assertEqual(
                result.signal_name, "SIGABRT"
            )

    def test_unexpected_clean_exit(self):
        with self.synthetic() as client:
            result = client.audit("EXIT_ZERO")

            self.assertEqual(
                result.failure_code,
                "worker_unexpected_exit",
            )

    def test_nonzero_exit(self):
        with self.synthetic() as client:
            result = client.audit("EXIT_NONZERO")

            self.assertEqual(
                result.failure_code,
                "worker_nonzero_exit",
            )

            self.assertEqual(
                result.return_code, 7
            )

    def test_idle_worker_replacement(self):
        with self.synthetic() as client:
            client.audit("NORMAL")

            process = client.client.process
            process.kill()
            process.wait(timeout=3)

            result = client.audit("NEXT")

            self.assertEqual(
                result.status, "compatible"
            )

            self.assertEqual(
                client.statistics["idle_worker_exits"], 1
            )

            self.assertEqual(
                client.statistics["workers_started"], 2
            )

    def test_malformed_response_is_fatal(self):
        with self.synthetic() as client:
            with self.assertRaises(
                AuditProtocolError
            ):
                client.audit("BAD_JSON")

            self.assertFalse(client.active)

    def test_duplicate_fields_are_fatal(self):
        with self.synthetic() as client:
            with self.assertRaises(
                AuditProtocolError
            ):
                client.audit("DUPLICATE_JSON")

            self.assertFalse(client.active)

    def test_nonfinite_json_is_fatal(self):
        with self.synthetic() as client:
            with self.assertRaises(
                AuditProtocolError
            ):
                client.audit("NONFINITE_JSON")

            self.assertFalse(client.active)

    def test_oversized_response_is_fatal(self):
        from canonical_audit_client import (
            AuditTransportError,
        )

        with self.synthetic() as client:
            with self.assertRaises(
                AuditTransportError
            ):
                client.audit("OVERSIZED_RESPONSE")

            self.assertFalse(client.active)

    def test_hash_mismatch_is_fatal(self):
        with self.synthetic() as client:
            with self.assertRaises(
                AuditProtocolError
            ):
                client.audit("BAD_HASH")

            self.assertFalse(client.active)

    def test_identifier_mismatch_is_fatal(self):
        with self.synthetic() as client:
            with self.assertRaises(
                AuditProtocolError
            ):
                client.audit("BAD_ID")

            self.assertFalse(client.active)

    def test_internal_error_is_fatal(self):
        with self.synthetic() as client:
            with self.assertRaises(
                AuditOperationalError
            ):
                client.audit("INTERNAL")

            self.assertFalse(client.active)

    def test_cleanup(self):
        with self.synthetic() as client:
            client.audit("NORMAL")
            process = client.client.process

        self.assertIsNotNone(process.poll())
        self.assertFalse(client.active)

    def test_outcome_accounting(self):
        with self.synthetic() as client:
            client.audit("NORMAL")
            client.audit("NORMAL")
            client.audit("MEMORY")
            client.audit("NEXT")
            client.audit("x" * 65_537)

            stats = client.statistics

            self.assertEqual(
                stats["audit_calls"],
                stats["compatible"]
                + stats["compatibility_rejections"]
                + stats["operational_failures"],
            )

            self.assertEqual(
                stats["audit_calls"], 5
            )

            self.assertEqual(
                stats["rust_requests"], 3
            )

            self.assertEqual(
                stats["cache_hits"], 1
            )

    def test_exit_classification(self):
        self.assertEqual(
            classify_exit(None), "worker_output_closed"
        )

        self.assertEqual(
            classify_exit(-9), "worker_signaled"
        )

        self.assertEqual(
            classify_exit(0), "worker_unexpected_exit"
        )

        self.assertEqual(
            classify_exit(7), "worker_nonzero_exit"
        )

        self.assertEqual(
            signal_name(-9), "SIGKILL"
        )

    def test_invalid_resource_policy(self):
        for values in (
            {"memory_bytes": 0},
            {"stack_bytes": 0},
            {"timeout": 0},
            {"timeout": float("nan")},
            {"cache_size": -1},
        ):
            with self.assertRaises(ValueError):
                ResourcePolicy(**values)


if __name__ == "__main__":
    unittest.main()
