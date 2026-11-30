import hashlib
import json
import math
import os
import select
import subprocess
import time

from collections import OrderedDict
from pathlib import Path


PROTOCOL_VERSION = 1
MAX_REQUEST_BYTES = 512 * 1024
MAX_RESPONSE_BYTES = 8 * 1024
MAX_ERROR_DETAIL_BYTES = 512

MAX_SOURCE_BYTES = 65_536
MAX_CANONICAL_NODES = 65_536
MAX_CANONICAL_DEPTH = 256

RESPONSE_FIELDS = frozenset({
    "version",
    "operation",
    "id",
    "valid",
    "byte_count",
    "token_count",
    "exact_sha256",
    "normalized_sha256",
    "ast_node_count",
    "ast_max_depth",
    "error_code",
    "error_category",
    "error_detail",
})

COMPATIBILITY_ERRORS = frozenset({
    "source_too_large",
    "invalid_utf8",
    "empty_tokens",
    "empty_source",
    "empty_module",
    "invalid_syntax",
    "node_limit_exceeded",
    "depth_limit_exceeded",
    "unsupported_node",
})

PROTOCOL_ERRORS = frozenset({
    "invalid_request",
    "unsupported_version",
    "unsupported_operation",
    "invalid_id",
    "request_too_large",
})

RESOURCE_ERRORS = frozenset({
    "allocation_failed",
})

INTERNAL_ERRORS = frozenset({
    "invalid_representation",
    "invalid_tree",
    "internal_error",
})


class AuditProtocolError(RuntimeError):
    pass


class AuditTransportError(RuntimeError):
    pass


class AuditTimeoutError(AuditTransportError):
    pass


class AuditWorkerExitError(AuditTransportError):
    pass


class AuditOperationalError(RuntimeError):
    pass


def require(condition, detail):
    if not condition:
        raise AuditProtocolError(detail)


def unique_json_object(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise AuditProtocolError(
                "Duplicate JSON response field"
            )

        result[key] = value

    return result


def reject_json_constant(value):
    raise AuditProtocolError(
        "Non-finite JSON response constant"
    )


def is_digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def is_integer(value):
    return type(value) is int


def validate_response(response, expected_hash, byte_count):
    require(
        isinstance(response, dict),
        "Response is not a JSON object",
    )

    require(
        response.keys() == RESPONSE_FIELDS,
        "Unexpected response schema",
    )

    require(
        is_integer(response["version"])
        and response["version"] == PROTOCOL_VERSION,
        "Protocol version mismatch",
    )

    require(
        response["operation"] == "audit",
        "Operation mismatch",
    )

    require(
        response["id"] == expected_hash,
        "Request correlation mismatch",
    )

    require(
        is_integer(response["byte_count"])
        and response["byte_count"] == byte_count,
        "Source byte count mismatch",
    )

    require(
        type(response["valid"]) is bool,
        "Invalid compatibility result",
    )

    lexical = (
        response["token_count"],
        response["exact_sha256"],
        response["normalized_sha256"],
    )

    lexical_present = all(
        value is not None for value in lexical
    )

    require(
        lexical_present
        or all(value is None for value in lexical),
        "Incomplete lexical measurements",
    )

    if lexical_present:
        require(
            is_integer(response["token_count"])
            and 1 <= response["token_count"] <= byte_count,
            "Invalid token count",
        )

        require(
            response["exact_sha256"] == expected_hash,
            "Exact source fingerprint mismatch",
        )

        require(
            is_digest(response["normalized_sha256"]),
            "Invalid normalized fingerprint",
        )

    nodes = response["ast_node_count"]
    depth = response["ast_max_depth"]

    code = response["error_code"]
    category = response["error_category"]
    detail = response["error_detail"]

    if response["valid"]:
        require(
            code is None
            and category is None
            and detail is None,
            "Successful response contains an error",
        )

        require(
            0 < byte_count <= MAX_SOURCE_BYTES,
            "Successful source exceeds source bounds",
        )

        require(
            lexical_present,
            "Missing lexical measurements",
        )

        require(
            is_integer(nodes)
            and 2 <= nodes <= MAX_CANONICAL_NODES,
            "Invalid canonical node count",
        )

        require(
            is_integer(depth)
            and 1 <= depth <= MAX_CANONICAL_DEPTH
            and depth < nodes,
            "Invalid canonical depth",
        )

        return response

    require(
        nodes is None and depth is None,
        "Rejected response contains structural measurements",
    )

    require(
        isinstance(code, str)
        and isinstance(category, str),
        "Missing rejection classification",
    )

    require(
        isinstance(detail, str)
        and len(detail.encode("utf-8")) <= MAX_ERROR_DETAIL_BYTES,
        "Invalid diagnostic detail",
    )

    if code in RESOURCE_ERRORS:
        require(
            category == "resource",
            "Resource error category mismatch",
        )
        raise AuditOperationalError(code)

    if code in INTERNAL_ERRORS:
        require(
            category == "internal",
            "Internal error category mismatch",
        )
        raise AuditOperationalError(code)

    if code in PROTOCOL_ERRORS:
        raise AuditProtocolError(code)

    require(
        code in COMPATIBILITY_ERRORS
        and category == "compatibility",
        "Unknown compatibility error",
    )

    if code in {"source_too_large", "empty_tokens"}:
        require(
            not lexical_present,
            "Unexpected lexical measurements",
        )

    if code in {
        "invalid_syntax",
        "empty_module",
        "node_limit_exceeded",
        "depth_limit_exceeded",
        "unsupported_node",
    }:
        require(
            lexical_present,
            "Missing completed lexical measurements",
        )

    if code == "source_too_large":
        require(
            byte_count > MAX_SOURCE_BYTES,
            "Unexpected source size rejection",
        )

    return response


class CanonicalAuditClient:

    def __init__(
        self,
        binary: Path,
        timeout: float = 2.0,
        cache_size: int = 4096,
    ):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Invalid communication timeout")

        if type(cache_size) is not int or cache_size < 0:
            raise ValueError("Invalid cache size")

        self.binary = Path(binary).resolve()
        self.timeout = timeout
        self.cache_size = cache_size

        self.binary_sha256 = None
        self.process = None
        self.cache = OrderedDict()

        self.requests = 0
        self.cache_hits = 0

    def _worker_command(self):
        return [str(self.binary)]

    def __enter__(self):
        if self.process is not None:
            raise RuntimeError("Audit client is already active")

        with self.binary.open("rb") as file:
            self.binary_sha256 = hashlib.file_digest(
                file, "sha256"
            ).hexdigest()

        self.cache.clear()
        self.requests = 0
        self.cache_hits = 0

        self.process = subprocess.Popen(
            self._worker_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )

        try:
            os.set_blocking(
                self.process.stdin.fileno(), False
            )
            os.set_blocking(
                self.process.stdout.fileno(), False
            )
        except BaseException:
            self.close(force=True)
            raise

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close(force=exc_type is not None)

    def close(self, force=False):
        process = self.process
        self.process = None

        if process is None:
            return

        try:
            if force and process.poll() is None:
                process.kill()

            process.stdin.close()

            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        finally:
            process.stdout.close()

    def _exchange(self, payload):
        process = self.process

        if process is None:
            raise AuditTransportError(
                "Audit client is not active"
            )

        stdin_fd = process.stdin.fileno()
        stdout_fd = process.stdout.fileno()

        deadline = time.monotonic() + self.timeout
        sent = 0
        buffer = bytearray()

        while True:
            remaining = deadline - time.monotonic()

            if remaining <= 0:
                raise AuditTimeoutError(
                    "Audit communication timeout"
                )

            readable, writable, _ = select.select(
                [stdout_fd],
                [stdin_fd] if sent < len(payload) else [],
                [],
                remaining,
            )

            if stdin_fd in writable:
                try:
                    count = os.write(
                        stdin_fd, memoryview(payload)[sent:]
                    )
                except BlockingIOError:
                    count = 0

                sent += count

            if stdout_fd in readable:
                capacity = (
                    MAX_RESPONSE_BYTES + 1 - len(buffer)
                )

                try:
                    chunk = os.read(stdout_fd, capacity)
                except BlockingIOError:
                    continue

                if not chunk:
                    raise AuditWorkerExitError(
                        "Extractor closed its output stream"
                    )

                buffer.extend(chunk)

                if 10 in buffer:
                    line, _, rest = buffer.partition(
                        bytes([10])
                    )

                    if rest or sent != len(payload):
                        raise AuditTransportError(
                            "Unexpected response framing"
                        )

                    if len(line) > MAX_RESPONSE_BYTES:
                        raise AuditTransportError(
                            "Response exceeds transport limit"
                        )

                    try:
                        return json.loads(
                            line.decode("utf-8"),
                            object_pairs_hook=unique_json_object,
                            parse_constant=reject_json_constant,
                        )
                    except (ValueError, UnicodeError) as error:
                        raise AuditProtocolError(
                            "Invalid JSON response"
                        ) from error

                if len(buffer) > MAX_RESPONSE_BYTES:
                    raise AuditTransportError(
                        "Response exceeds transport limit"
                    )

    def audit(self, source, expected_hash=None):
        if self.process is None:
            raise AuditTransportError(
                "Audit client is not active"
            )

        if not isinstance(source, str):
            raise TypeError("Source must be a string")

        raw = source.encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()

        if expected_hash is not None:
            if digest != expected_hash:
                raise ValueError(
                    "Input SHA-256 mismatch"
                )

        key = (
            self.binary_sha256,
            PROTOCOL_VERSION,
            digest,
        )

        if key in self.cache:
            self.cache_hits += 1
            self.cache.move_to_end(key)
            return self.cache[key].copy()

        if len(raw) > MAX_REQUEST_BYTES:
            raise AuditProtocolError(
                "Source cannot fit the request transport"
            )

        payload = json.dumps(
            {
                "version": PROTOCOL_VERSION,
                "operation": "audit",
                "id": digest,
                "source": source,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8") + bytes([10])

        if len(payload) - 1 > MAX_REQUEST_BYTES:
            raise AuditProtocolError(
                "Encoded request exceeds transport limit"
            )

        self.requests += 1

        try:
            response = self._exchange(payload)

            response = validate_response(
                response,
                digest,
                len(raw),
            )
        except BaseException:
            self.close(force=True)
            raise

        if self.cache_size:
            self.cache[key] = response.copy()

            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)

        return response
