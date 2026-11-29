import hashlib
import json
import os
import select
import resource
import subprocess
import time

from pathlib import Path
from collections import OrderedDict


class RustAuditClient:

    def __init__(
        self,
        binary: Path,
        timeout: float = 2.0,
        cache_size: int = 100_000,
    ):
        self.binary = binary.resolve()
        self.timeout = timeout
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.requests = 0
        self.cache_hits = 0
        self.process = None
        self.buffer = bytearray()

    def __enter__(self):
        self.process = subprocess.Popen(
            [str(self.binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )

        resource.prlimit(
            self.process.pid,
            resource.RLIMIT_AS,
            (512 * 1024**2, 512 * 1024**2),
        )

        os.set_blocking(self.process.stdin.fileno(), False)
        os.set_blocking(self.process.stdout.fileno(), False)

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()

                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()

            self.process.stdin.close()
            self.process.stdout.close()

    def _exchange(self, request):
        payload = (
            json.dumps(request, ensure_ascii=True) + "\n"
        ).encode("utf-8")

        stdin_fd = self.process.stdin.fileno()
        stdout_fd = self.process.stdout.fileno()

        deadline = time.monotonic() + self.timeout
        sent = 0

        while True:
            remaining = deadline - time.monotonic()

            if remaining <= 0:
                raise TimeoutError(
                    f"Rust audit timeout: {request['id']}"
                )

            readable, writable, _ = select.select(
                [stdout_fd],
                [stdin_fd] if sent < len(payload) else [],
                [],
                remaining,
            )

            if stdin_fd in writable:
                sent += os.write(
                    stdin_fd,
                    payload[sent:],
                )

            if stdout_fd in readable:
                chunk = os.read(stdout_fd, 65536)

                if not chunk:
                    raise RuntimeError(
                        "Rust audit process closed stdout"
                    )

                self.buffer.extend(chunk)

                if b"\n" in self.buffer:
                    line, _, rest = self.buffer.partition(b"\n")
                    self.buffer = bytearray(rest)

                    return json.loads(line)

    def audit(self, source, expected_hash=None):
        exact_hash = hashlib.sha256(
            source.encode("utf-8")
        ).hexdigest()

        if expected_hash is not None:
            if exact_hash != expected_hash:
                raise ValueError(
                    "Input SHA-256 mismatch"
                )

        if exact_hash in self.cache:
            self.cache_hits += 1
            self.cache.move_to_end(exact_hash)

            return self.cache[exact_hash]

        self.requests += 1

        response = self._exchange({
            "id": exact_hash,
            "source": source,
        })

        if response["id"] != exact_hash:
            raise RuntimeError(
                "Rust response ID mismatch"
            )

        if response["error_code"] == "invalid_request":
            raise RuntimeError(
                response["error_detail"]
            )

        if response["byte_count"] != len(
            source.encode("utf-8")
        ):
            raise RuntimeError(
                "Rust byte count mismatch"
            )

        returned_hash = response["exact_sha256"]

        if returned_hash is not None:
            if returned_hash != exact_hash:
                raise RuntimeError(
                    "Rust SHA-256 mismatch"
                )

        if response["valid"]:
            if returned_hash != exact_hash:
                raise RuntimeError(
                    "Missing exact SHA-256"
                )

            if not response["normalized_sha256"]:
                raise RuntimeError(
                    "Missing normalized SHA-256"
                )

            if not response["token_count"]:
                raise RuntimeError(
                    "Invalid token count"
                )

        self.cache[exact_hash] = response

        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)

        return response
