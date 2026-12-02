"""Bounded persistent subprocess transport for NDJSON records."""

import math
import os
import selectors
import signal
import subprocess
import time

from protocol import (
    encode_record,
    decode_record,
    validate_request,
    validate_response,
)


class TransportError(RuntimeError):
    pass


class WatchdogTimeout(TransportError):
    pass


class NativeTransport:
    def __init__(self, command, timeout=1.0, max_bytes=1024 * 1024, stderr_path=None):
        if not command or isinstance(command, (str, bytes)):
            raise ValueError("Invalid executable command")

        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Invalid watchdog timeout")

        if type(max_bytes) is not int or not 1 <= max_bytes <= 1024 * 1024:
            raise ValueError("Invalid transport limit")

        self.command = list(command)
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.process = None
        self.requests = 0
        self.stderr_path = stderr_path
        self.stderr_stream = None

    def __enter__(self):
        if self.process is not None:
            raise TransportError("Transport already active")

        if self.stderr_path is not None:
            self.stderr_stream = open(self.stderr_path, 'xb')

        try:
            self.process = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=(self.stderr_stream if self.stderr_stream is not None else subprocess.DEVNULL),
                bufsize=0,
                start_new_session=True,
            )
        except BaseException:
            if self.stderr_stream is not None:
                self.stderr_stream.close()
                self.stderr_stream = None
            raise

        try:
            os.set_blocking(self.process.stdin.fileno(), False)
            os.set_blocking(self.process.stdout.fileno(), False)
        except BaseException:
            self.close(force=True)
            raise

        self.requests = 0
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close(force=exc_type is not None)

    def close(self, force=False):
        process = self.process
        self.process = None

        if process is None:
            return

        try:
            if force:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

            process.stdin.close()

            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

                process.wait(timeout=1)

                if not force:
                    raise TransportError("Worker shutdown timeout")

            if not force and process.returncode != 0:
                raise TransportError("Worker exited unsuccessfully")

        finally:
            process.stdout.close()
            if self.stderr_stream is not None:
                self.stderr_stream.close()
                self.stderr_stream = None

    def exchange(self, payload):
        process = self.process

        if process is None or process.poll() is not None:
            raise TransportError("Worker is inactive")

        if not isinstance(payload, bytes):
            raise TransportError("Invalid request payload")

        if len(payload) > self.max_bytes:
            raise TransportError("Request exceeds transport limit")

        reader = process.stdout.fileno()
        writer = process.stdin.fileno()

        deadline = time.monotonic() + self.timeout
        sent = 0
        received = bytearray()

        try:
            with selectors.DefaultSelector() as selector:
                selector.register(reader, selectors.EVENT_READ)
                selector.register(writer, selectors.EVENT_WRITE)

                while True:
                    remaining = deadline - time.monotonic()

                    if remaining <= 0:
                        raise WatchdogTimeout("Request deadline exceeded")

                    events = selector.select(remaining)

                    if not events:
                        raise WatchdogTimeout("Request deadline exceeded")

                    for key, event in events:
                        if event & selectors.EVENT_WRITE:
                            try:
                                sent += os.write(writer, payload[sent:])
                            except BlockingIOError:
                                continue

                            if sent == len(payload):
                                selector.unregister(writer)

                        if event & selectors.EVENT_READ:
                            try:
                                chunk = os.read(reader, 8192)
                            except BlockingIOError:
                                continue

                            if not chunk:
                                raise TransportError("Unexpected worker EOF")

                            received.extend(chunk)

                            if len(received) > self.max_bytes:
                                raise TransportError("Response exceeds limit")

                            if b"\n" in received:
                                record, remainder = received.split(b"\n", 1)

                                if remainder or sent != len(payload):
                                    raise TransportError("Invalid response framing")

                                self.requests += 1

                                return bytes(record) + b"\n"

        except BaseException:
            self.close(force=True)
            raise

    def request(self, experiment_id, threshold, request):
        validate_request(request)

        try:
            response = decode_record(
                self.exchange(encode_record(request))
            )

            return validate_response(
                response,
                request,
                experiment_id,
                threshold,
            )

        except BaseException:
            self.close(force=True)
            raise
