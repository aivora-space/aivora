import hashlib
import json
import os
import select
import time

from canonical_feature_client import (
    CanonicalFeatureClient,
    require,
    source_hash,
    unique_json_object,
    reject_constant,
)


PROTOCOL_ID = "TOKENS-01"
PROTOCOL_VERSION = 1

MAX_SOURCE_BYTES = 65536
MAX_REQUEST_BYTES = 512 * 1024
MAX_RESPONSE_BYTES = 2 * 1024 * 1024

FIELDS = {
    "protocol",
    "version",
    "operation",
    "id",
    "valid",
    "byte_count",
    "token_count",
    "exact_sha256",
    "normalized_sha256",
    "tokens_hex",
    "error_code",
}


def fingerprint(tokens):
    digest = hashlib.sha256()

    for token in tokens:
        digest.update(
            len(token).to_bytes(8, "little")
        )

        digest.update(token)

    return digest.hexdigest()


def validate_response(
    response,
    identifier,
    source,
    expected_normalized=None,
    expected_count=None,
):
    require(
        type(response) is dict,
        "Invalid token response object",
    )

    require(
        set(response) == FIELDS,
        "Invalid token response schema",
    )

    require(
        response["protocol"] == PROTOCOL_ID,
        "Token protocol mismatch",
    )

    require(
        type(response["version"]) is int
        and response["version"] == PROTOCOL_VERSION,
        "Token protocol version mismatch",
    )

    require(
        response["operation"] == "tokens",
        "Token operation mismatch",
    )

    require(
        response["id"] == identifier,
        "Token correlation mismatch",
    )

    require(
        response["valid"] is True,
        "Token extraction rejected: "
        + str(response["error_code"]),
    )

    require(
        response["error_code"] is None,
        "Unexpected token extraction error",
    )

    require(
        response["exact_sha256"] == source_hash(source),
        "Exact source fingerprint mismatch",
    )

    require(
        type(response["byte_count"]) is int
        and response["byte_count"]
        == len(source.encode("utf-8")),
        "Source byte count mismatch",
    )

    encoded = response["tokens_hex"]

    require(
        type(encoded) is list and bool(encoded),
        "Invalid token sequence",
    )

    require(
        type(response["token_count"]) is int
        and response["token_count"] == len(encoded)
        and len(encoded) <= response["byte_count"],
        "Token count mismatch",
    )

    tokens = []

    for value in encoded:
        require(
            type(value) is str
            and bool(value)
            and len(value) % 2 == 0,
            "Invalid hexadecimal token",
        )

        token = bytes.fromhex(value)

        require(
            token.hex() == value,
            "Noncanonical hexadecimal token",
        )

        tokens.append(token)

    result = tuple(tokens)

    normalized = fingerprint(result)

    require(
        normalized == response["normalized_sha256"],
        "Normalized fingerprint mismatch",
    )

    require(
        expected_normalized is None
        or normalized == expected_normalized,
        "Historical canonical fingerprint mismatch",
    )

    require(
        expected_count is None
        or len(result) == expected_count,
        "Canonical token count mismatch",
    )

    return result


class CanonicalTokenClient(CanonicalFeatureClient):

    def _exchange(self, payload):
        process = self.process

        require(
            process is not None
            and process.poll() is None,
            "Token extractor is inactive",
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
                "Token extraction deadline exceeded",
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
                    chunk = os.read(reader, 65536)
                except BlockingIOError:
                    continue

                require(
                    bool(chunk),
                    "Token extractor output closed",
                )

                received.extend(chunk)

                require(
                    len(received) <= MAX_RESPONSE_BYTES + 1,
                    "Token response exceeds transport limit",
                )

                if b"\n" in chunk:
                    record, remainder = received.split(
                        b"\n", 1
                    )

                    require(
                        not remainder
                        and sent == len(payload),
                        "Invalid token response framing",
                    )

                    return json.loads(
                        record.decode("utf-8"),
                        object_pairs_hook=unique_json_object,
                        parse_constant=reject_constant,
                    )

    def extract(
        self,
        source,
        expected_exact=None,
        expected_normalized=None,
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

        exact = source_hash(source)

        require(
            expected_exact is None
            or exact == expected_exact,
            "Input fingerprint mismatch",
        )

        identifier = f"source-{self.requests + 1}"

        payload = json.dumps(
            {
                "version": PROTOCOL_VERSION,
                "operation": "tokens",
                "id": identifier,
                "source": source,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        require(
            len(payload) <= MAX_REQUEST_BYTES,
            "Token request exceeds transport limit",
        )

        self.requests += 1

        try:
            response = self._exchange(
                payload + b"\n"
            )

            return validate_response(
                response,
                identifier,
                source,
                expected_normalized,
                expected_count,
            )
        except BaseException:
            self.close(force=True)
            raise
