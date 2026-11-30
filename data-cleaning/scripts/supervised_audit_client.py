import hashlib
import math
import os
import signal
import subprocess

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from canonical_audit_client import (
    PROTOCOL_VERSION,
    MAX_SOURCE_BYTES,
    AuditOperationalError,
    AuditProtocolError,
    AuditTransportError,
    AuditTimeoutError,
    AuditWorkerExitError,
    CanonicalAuditClient,
    validate_response,
)


POLICY_ID = "ISOLATION-01"

DEFAULT_MEMORY_BYTES = 512 * 1024 * 1024
DEFAULT_STACK_BYTES = 8 * 1024 * 1024
DEFAULT_TIMEOUT = 2.0
DEFAULT_CACHE_SIZE = 4096


@dataclass(frozen=True, slots=True)
class ResourcePolicy:
    memory_bytes: int = DEFAULT_MEMORY_BYTES
    stack_bytes: int = DEFAULT_STACK_BYTES
    timeout: float = DEFAULT_TIMEOUT
    cache_size: int = DEFAULT_CACHE_SIZE

    def __post_init__(self):
        for value in (self.memory_bytes, self.stack_bytes):
            if type(value) is not int or value <= 0:
                raise ValueError("Invalid resource limit")

        if self.stack_bytes >= self.memory_bytes:
            raise ValueError("Stack limit exceeds address space")

        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Invalid request deadline")

        if type(self.cache_size) is not int or self.cache_size < 0:
            raise ValueError("Invalid cache size")


@dataclass(frozen=True, slots=True)
class AuditOutcome:
    status: str
    source_sha256: str
    byte_count: int
    response: dict | None = None
    failure_code: str | None = None
    return_code: int | None = None
    signal_name: str | None = None
    origin: str = "extractor"


class IsolatedAuditClient(CanonicalAuditClient):

    def __init__(self, binary, policy, prlimit):
        super().__init__(
            binary=Path(binary),
            timeout=policy.timeout,
            cache_size=policy.cache_size,
        )

        self.policy = policy
        self.prlimit = Path(prlimit).resolve()
        self.observed_return_code = None

    def _worker_command(self):
        memory = self.policy.memory_bytes
        stack = self.policy.stack_bytes

        return [
            str(self.prlimit),
            f"--as={memory}:{memory}",
            f"--stack={stack}:{stack}",
            "--core=0:0",
            "--",
            str(self.binary),
        ]

    def _exchange(self, payload):
        try:
            return super()._exchange(payload)
        except AuditWorkerExitError:
            try:
                self.process.wait(timeout=0.05)
            except subprocess.TimeoutExpired:
                pass

            raise

        except OSError as error:
            try:
                self.process.wait(timeout=0.05)
            except subprocess.TimeoutExpired:
                pass

            raise AuditTransportError(
                "Worker pipe communication failed"
            ) from error

    def close(self, force=False):
        if self.process is not None:
            self.observed_return_code = self.process.poll()

        super().close(force=force)


def signal_name(return_code):
    if return_code is None or return_code >= 0:
        return None

    try:
        return signal.Signals(-return_code).name
    except ValueError:
        return f"SIGNAL_{-return_code}"


def classify_exit(return_code):
    if return_code is None:
        return "worker_output_closed"

    if return_code < 0:
        return "worker_signaled"

    if return_code == 0:
        return "worker_unexpected_exit"

    return "worker_nonzero_exit"


def oversized_response(digest, byte_count):
    response = {
        "version": PROTOCOL_VERSION,
        "operation": "audit",
        "id": digest,
        "valid": False,
        "byte_count": byte_count,
        "token_count": None,
        "exact_sha256": None,
        "normalized_sha256": None,
        "ast_node_count": None,
        "ast_max_depth": None,
        "error_code": "source_too_large",
        "error_category": "compatibility",
        "error_detail": "Source exceeds canonical byte limit",
    }

    return validate_response(
        response,
        digest,
        byte_count,
    )


class SupervisedAuditClient:

    def __init__(
        self,
        binary,
        policy=None,
        prlimit="/usr/bin/prlimit",
    ):
        self.binary = Path(binary).resolve()

        self.policy = (
            policy if policy is not None else ResourcePolicy()
        )

        self.prlimit = Path(prlimit).resolve()
        self.client = None
        self.active = False
        self.binary_sha256 = None
        self.statistics = Counter()

    def __enter__(self):
        if self.active:
            raise RuntimeError("Supervisor already active")

        if not os.access(self.binary, os.X_OK):
            raise RuntimeError("Extractor is not executable")

        if not os.access(self.prlimit, os.X_OK):
            raise RuntimeError("prlimit is not executable")

        with self.binary.open("rb") as file:
            self.binary_sha256 = hashlib.file_digest(
                file, "sha256"
            ).hexdigest()

        self.statistics.clear()
        self.active = True

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        try:
            self._retire_worker()
        finally:
            self.active = False

    def _retire_worker(self):
        client = self.client
        self.client = None

        if client is not None:
            client.close(force=True)
            self.statistics["workers_retired"] += 1

    def _start_worker(self):
        client = IsolatedAuditClient(
            binary=self.binary,
            policy=self.policy,
            prlimit=self.prlimit,
        )

        client.__enter__()

        if client.binary_sha256 != self.binary_sha256:
            client.close(force=True)

            raise AuditProtocolError(
                "Extractor binary changed during session"
            )

        self.client = client
        self.statistics["workers_started"] += 1

        return client

    def _worker(self):
        if self.client is not None:
            if self.client.process is None:
                self._retire_worker()
            elif self.client.process.poll() is not None:
                self.statistics["idle_worker_exits"] += 1
                self._retire_worker()

        if self.client is None:
            return self._start_worker()

        return self.client

    def _operational_failure(self, digest, size, code, client):
        return_code = client.observed_return_code

        self.statistics["operational_failures"] += 1
        self.statistics[f"failure:{code}"] += 1

        self._retire_worker()

        return AuditOutcome(
            status="operational_failure",
            source_sha256=digest,
            byte_count=size,
            failure_code=code,
            return_code=return_code,
            signal_name=signal_name(return_code),
            origin="supervisor",
        )

    def audit(self, source, expected_hash=None):
        if not self.active:
            raise RuntimeError("Supervisor is not active")

        if not isinstance(source, str):
            raise TypeError("Source must be a string")

        raw = source.encode("utf-8")
        size = len(raw)
        digest = hashlib.sha256(raw).hexdigest()

        if expected_hash is not None and digest != expected_hash:
            raise ValueError("Input SHA-256 mismatch")

        self.statistics["audit_calls"] += 1

        if size > MAX_SOURCE_BYTES:
            response = oversized_response(digest, size)

            self.statistics["local_size_rejections"] += 1
            self.statistics["compatibility_rejections"] += 1
            self.statistics["rejection:source_too_large"] += 1

            return AuditOutcome(
                status="incompatible",
                source_sha256=digest,
                byte_count=size,
                response=response,
                origin="supervisor_preflight",
            )

        try:
            client = self._worker()
        except BaseException:
            self.statistics["fatal_failures"] += 1
            self.close()
            raise

        previous_requests = client.requests
        previous_hits = client.cache_hits

        try:
            response = client.audit(
                source,
                expected_hash=digest,
            )

        except AuditTimeoutError:
            return self._operational_failure(
                digest, size, "timeout", client
            )

        except AuditWorkerExitError:
            return self._operational_failure(
                digest,
                size,
                classify_exit(client.observed_return_code),
                client,
            )

        except AuditOperationalError as error:
            if str(error) == "allocation_failed":
                return self._operational_failure(
                    digest, size, "allocation_failed", client
                )

            self.statistics["fatal_failures"] += 1
            self.close()
            raise

        except AuditTransportError as error:
            if (
                isinstance(error.__cause__, OSError)
                or client.observed_return_code is not None
            ):
                return self._operational_failure(
                    digest, size, "transport_failure", client
                )

            self.statistics["fatal_failures"] += 1
            self.close()
            raise

        except BaseException:
            self.statistics["fatal_failures"] += 1
            self.close()
            raise

        finally:
            self.statistics["rust_requests"] += (
                client.requests - previous_requests
            )

            self.statistics["cache_hits"] += (
                client.cache_hits - previous_hits
            )

        if response["valid"]:
            self.statistics["compatible"] += 1

            return AuditOutcome(
                status="compatible",
                source_sha256=digest,
                byte_count=size,
                response=response,
            )

        code = response["error_code"]

        self.statistics["compatibility_rejections"] += 1
        self.statistics[f"rejection:{code}"] += 1

        return AuditOutcome(
            status="incompatible",
            source_sha256=digest,
            byte_count=size,
            response=response,
        )

    def summary(self):
        return dict(sorted(self.statistics.items()))
