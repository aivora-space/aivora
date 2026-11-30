import json
import os
import re
import select
import subprocess
import time

from pathlib import Path

from canonical_feature_client import (
    FeatureExtractionError,
    sha256_file,
    source_hash,
    unique_json_object,
    reject_constant,
    MEMORY_BYTES,
    STACK_BYTES,
    TIMEOUT_SECONDS,
)

from sequence_persistence import (
    require,
    validate_fragment,
)

PROTOCOL = "AIVORA-SEQUENCES-01"
VERSION = 1

MAX_REQUEST_BYTES = 512 * 1024
MAX_RESPONSE_BYTES = 16 * 1024
MAX_SOURCE_BYTES = 65536

RESPONSE_FIELDS = {
    "protocol",
    "version",
    "operation",
    "id",
    "valid",
    "source_sha256",
    "vocabulary_digest",
    "ids",
    "window_mask",
    "original_tokens",
    "retained_tokens",
    "truncated",
    "unknown_tokens",
    "error_code",
}


def validate_response(
    response,
    identifier,
    source,
    vocabulary_digest,
    assigned_ids,
    expected_count=None,
):
    require(
        type(response) is dict
        and set(response) == RESPONSE_FIELDS,
        "Invalid sequence response schema",
    )

    require(
        response["protocol"] == PROTOCOL,
        "Protocol mismatch",
    )

    require(
        type(response["version"]) is int
        and response["version"] == VERSION,
        "Version mismatch",
    )

    require(
        response["operation"] == "encode",
        "Operation mismatch",
    )

    require(
        response["id"] == identifier,
        "Correlation mismatch",
    )

    require(
        response["valid"] is True,
        "Sequence rejected: "
        + str(response["error_code"]),
    )

    require(
        response["error_code"] is None,
        "Unexpected sequence error",
    )

    require(
        response["source_sha256"] == source_hash(source),
        "Source fingerprint mismatch",
    )

    require(
        response["vocabulary_digest"] == vocabulary_digest,
        "Vocabulary identity mismatch",
    )

    original = response["original_tokens"]
    retained = response["retained_tokens"]

    require(
        type(original) is int
        and original <= len(source.encode("utf-8")),
        "Invalid original token count",
    )

    require(
        expected_count is None
        or original == expected_count,
        "Canonical token count mismatch",
    )

    ids = response["ids"]
    mask = response["window_mask"]

    require(
        type(ids) is list and type(mask) is list,
        "Invalid sequence payload",
    )

    validate_fragment(
        ids,
        mask,
        original,
        retained,
        response["truncated"],
        assigned_ids,
    )

    require(
        type(response["unknown_tokens"]) is int
        and response["unknown_tokens"] == ids[:retained].count(1),
        "Unknown token count mismatch",
    )

    return response


class CanonicalSequenceClient:

    def __init__(
        self,
        binary,
        vocabulary,
        vocabulary_digest,
        assigned_ids,
        timeout=TIMEOUT_SECONDS,
    ):
        self.binary = Path(binary).resolve()
        self.vocabulary = Path(vocabulary).resolve()

        require(
            type(vocabulary_digest) is str
            and re.fullmatch(
                r"[0-9a-f]{64}",
                vocabulary_digest,
            ) is not None,
            "Invalid vocabulary digest",
        )

        self.vocabulary_digest = vocabulary_digest
        self.assigned_ids = frozenset(assigned_ids)

        require(
            all(
                type(value) is int
                and 2 <= value < 128
                for value in self.assigned_ids
            ),
            "Invalid vocabulary identifiers",
        )

        require(
            0 < timeout <= TIMEOUT_SECONDS,
            "Invalid timeout",
        )

        self.timeout = timeout
        self.process = None
        self.requests = 0
        self.binary_sha256 = None
        self.vocabulary_sha256 = None

    def __enter__(self):
        require(
            self.process is None,
            "Worker already active",
        )

        self.binary_sha256 = sha256_file(self.binary)
        self.vocabulary_sha256 = sha256_file(self.vocabulary)

        self.process = subprocess.Popen(
            [
                "/usr/bin/prlimit",
                f"--as={MEMORY_BYTES}",
                f"--stack={STACK_BYTES}",
                "--core=0:0",
                "--",
                str(self.binary),
                str(self.vocabulary),
                self.vocabulary_digest,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )

        try:
            os.set_blocking(
                self.process.stdin.fileno(),
                False,
            )

            os.set_blocking(
                self.process.stdout.fileno(),
                False,
            )

            return self
        except BaseException:
            self.close(force=True)
            raise

    def close(self, force=False):
        process = self.process

        if process is None:
            return

        self.process = None

        try:
            if force and process.poll() is None:
                process.kill()

            if process.stdin is not None:
                process.stdin.close()

            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1)

            if not force:
                require(
                    process.returncode == 0,
                    "Worker exited unsuccessfully",
                )
        finally:
            if process.stdout is not None:
                process.stdout.close()

    def __exit__(self, exc_type, exc, traceback):
        self.close(force=exc_type is not None)

    def _exchange(self, payload):
        process = self.process

        require(
            process is not None
            and process.poll() is None,
            "Sequence worker is inactive",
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
                "Sequence extraction deadline exceeded",
            )

            readable, writable, _ = select.select(
                [reader],
                [writer] if sent < len(payload) else [],
                [],
                remaining,
            )

            if writable:
                try:
                    sent += os.write(
                        writer,
                        payload[sent:],
                    )
                except BlockingIOError:
                    pass

            if readable:
                try:
                    chunk = os.read(reader, 16384)
                except BlockingIOError:
                    continue

                require(
                    bool(chunk),
                    "Sequence worker output closed",
                )

                received.extend(chunk)

                require(
                    len(received) <= MAX_RESPONSE_BYTES,
                    "Sequence response exceeds limit",
                )

                if b"\n" in chunk:
                    record, remainder = received.split(
                        b"\n", 1
                    )

                    require(
                        not remainder
                        and sent == len(payload),
                        "Invalid response framing",
                    )

                    try:
                        return json.loads(
                            record.decode("utf-8"),
                            object_pairs_hook=unique_json_object,
                            parse_constant=reject_constant,
                        )
                    except FeatureExtractionError as error:
                        raise ValueError(
                            "Invalid sequence JSON: " + str(error)
                        ) from error

    def extract(
        self,
        source,
        expected_exact=None,
        expected_count=None,
    ):
        require(
            type(source) is str,
            "Source must be a string",
        )

        require(
            0 < len(source.encode("utf-8"))
            <= MAX_SOURCE_BYTES,
            "Source violates byte constraints",
        )

        require(
            expected_exact is None
            or source_hash(source) == expected_exact,
            "Input fingerprint mismatch",
        )

        identifier = f"sequence-{self.requests + 1}"

        payload = json.dumps(
            {
                "version": VERSION,
                "operation": "encode",
                "id": identifier,
                "source": source,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8") + b"\n"

        require(
            len(payload) <= MAX_REQUEST_BYTES,
            "Request exceeds transport limit",
        )

        self.requests += 1

        try:
            return validate_response(
                self._exchange(payload),
                identifier,
                source,
                self.vocabulary_digest,
                self.assigned_ids,
                expected_count,
            )
        except BaseException:
            self.close(force=True)
            raise
