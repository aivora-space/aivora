import hashlib
import json
import math
import os
import select
import subprocess
import time

from pathlib import Path


PROTOCOL_ID = "FEATURES-01"
PROTOCOL_VERSION = 1

FEATURE_COUNT = 22

MAX_SOURCE_BYTES = 65536
MAX_REQUEST_BYTES = 1024 * 1024
MAX_RESPONSE_BYTES = 8 * 1024

MEMORY_BYTES = 512 * 1024 * 1024
STACK_BYTES = 8 * 1024 * 1024
TIMEOUT_SECONDS = 2.0

RESPONSE_FIELDS = {
    "protocol",
    "version",
    "operation",
    "id",
    "valid",
    "code1_sha256",
    "code2_sha256",
    "features",
    "error_code",
}


class FeatureExtractionError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise FeatureExtractionError(message)


def sha256_file(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def source_hash(source):
    return hashlib.sha256(
        source.encode("utf-8")
    ).hexdigest()


def unique_json_object(items):
    result = {}

    for key, value in items:
        require(
            key not in result,
            "Duplicate JSON response field",
        )

        result[key] = value

    return result


def reject_constant(value):
    raise FeatureExtractionError(
        f"Invalid JSON constant: {value}"
    )


def validate_response(response, identifier, first, second):
    require(
        type(response) is dict,
        "Expected JSON response object",
    )

    require(
        set(response) == RESPONSE_FIELDS,
        "Unexpected response schema",
    )

    require(
        response["protocol"] == PROTOCOL_ID,
        "Protocol mismatch",
    )

    require(
        type(response["version"]) is int
        and response["version"] == PROTOCOL_VERSION,
        "Protocol version mismatch",
    )

    require(
        response["operation"] == "features",
        "Operation mismatch",
    )

    require(
        response["id"] == identifier,
        "Response correlation mismatch",
    )

    require(
        type(response["valid"]) is bool,
        "Invalid response status",
    )

    if not response["valid"]:
        raise FeatureExtractionError(
            "Extractor rejected pair: "
            + str(response["error_code"])
        )

    require(
        response["error_code"] is None,
        "Successful response contains an error",
    )

    require(
        response["code1_sha256"] == first,
        "First source fingerprint mismatch",
    )

    require(
        response["code2_sha256"] == second,
        "Second source fingerprint mismatch",
    )

    values = response["features"]

    require(
        type(values) is list
        and len(values) == FEATURE_COUNT,
        "Invalid feature vector dimensions",
    )

    for value in values:
        require(
            type(value) in (float, int),
            "Invalid feature value type",
        )

        require(
            math.isfinite(value)
            and 0.0 <= value <= 1.0,
            "Invalid numerical feature value",
        )

    return tuple(float(value) for value in values)


class CanonicalFeatureClient:
    def __init__(
        self,
        binary,
        timeout=TIMEOUT_SECONDS,
    ):
        self.binary = Path(binary).resolve()

        require(
            type(timeout) in (float, int)
            and math.isfinite(timeout)
            and timeout > 0,
            "Invalid timeout",
        )

        self.timeout = timeout
        self.process = None
        self.binary_sha256 = None
        self.requests = 0

    def __enter__(self):
        require(
            self.process is None,
            "Feature client already active",
        )

        require(
            self.binary.is_file()
            and os.access(self.binary, os.X_OK),
            "Invalid feature extractor binary",
        )

        self.binary_sha256 = sha256_file(self.binary)
        self.requests = 0

        self.process = subprocess.Popen(
            [
                "/usr/bin/prlimit",
                f"--as={MEMORY_BYTES}:{MEMORY_BYTES}",
                f"--stack={STACK_BYTES}:{STACK_BYTES}",
                "--core=0:0",
                "--",
                str(self.binary),
            ],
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

            if not force:
                require(
                    process.returncode == 0,
                    "Extractor did not exit cleanly",
                )
        finally:
            process.stdout.close()

    def _exchange(self, payload):
        process = self.process

        require(
            process is not None,
            "Inactive feature extractor",
        )

        require(
            process.poll() is None,
            "Feature extractor exited unexpectedly",
        )

        reader = process.stdout.fileno()
        writer = process.stdin.fileno()

        sent = 0
        received = bytearray()

        deadline = time.monotonic() + self.timeout

        while True:
            remaining = deadline - time.monotonic()

            require(
                remaining > 0,
                "Feature extraction deadline exceeded",
            )

            readable, writable, _ = select.select(
                [reader],
                [writer] if sent < len(payload) else [],
                [],
                remaining,
            )

            if writable:
                try:
                    count = os.write(
                        writer,
                        payload[sent:],
                    )
                except BlockingIOError:
                    count = 0

                sent += count

            if readable:
                try:
                    chunk = os.read(reader, 8192)
                except BlockingIOError:
                    continue

                require(
                    bool(chunk),
                    "Feature extractor output closed",
                )

                received.extend(chunk)

                require(
                    len(received)
                    <= MAX_RESPONSE_BYTES + 1,
                    "Feature response exceeds transport limit",
                )

                if b"\n" in received:
                    record, remainder = received.split(
                        b"\n", 1
                    )

                    require(
                        not remainder,
                        "Unexpected additional response bytes",
                    )

                    require(
                        sent == len(payload),
                        "Premature feature response",
                    )

                    return json.loads(
                        record.decode("utf-8"),
                        object_pairs_hook=unique_json_object,
                        parse_constant=reject_constant,
                    )

    def extract(
        self,
        code1,
        code2,
        expected_first=None,
        expected_second=None,
    ):
        require(
            type(code1) is str
            and type(code2) is str,
            "Source code must contain strings",
        )

        first_bytes = code1.encode("utf-8")
        second_bytes = code2.encode("utf-8")

        require(
            0 < len(first_bytes) <= MAX_SOURCE_BYTES
            and 0 < len(second_bytes) <= MAX_SOURCE_BYTES,
            "Source exceeds canonical byte constraints",
        )

        first = hashlib.sha256(
            first_bytes
        ).hexdigest()

        second = hashlib.sha256(
            second_bytes
        ).hexdigest()

        require(
            expected_first is None
            or expected_first == first,
            "First input fingerprint mismatch",
        )

        require(
            expected_second is None
            or expected_second == second,
            "Second input fingerprint mismatch",
        )

        identifier = f"pair-{self.requests + 1}"

        payload = json.dumps(
            {
                "version": PROTOCOL_VERSION,
                "operation": "features",
                "id": identifier,
                "code1": code1,
                "code2": code2,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        require(
            len(payload) <= MAX_REQUEST_BYTES,
            "Feature request exceeds transport limit",
        )

        self.requests += 1

        try:
            response = self._exchange(
                payload + b"\n"
            )

            return validate_response(
                response,
                identifier,
                first,
                second,
            )
        except BaseException:
            self.close(force=True)
            raise
