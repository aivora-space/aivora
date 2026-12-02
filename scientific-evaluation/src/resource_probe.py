"""Isolated Linux process measurements and package inventories."""

import hashlib
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def package_inventory(directory):
    root = Path(directory).resolve()

    if not root.is_dir():
        raise ValueError("Package directory not found")

    files = []

    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symbolic links are forbidden")

        if path.is_file():
            files.append({
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            })

    if not files:
        raise ValueError("Empty package")

    return {
        "files": files,
        "total_bytes": sum(row["bytes"] for row in files),
    }


def isolated_probe(command, payload=b"", timeout=10):
    if not command or isinstance(command, (str, bytes)):
        raise ValueError("Invalid command")

    if not isinstance(payload, bytes):
        raise ValueError("Invalid payload")

    if not 0 < timeout <= 300:
        raise ValueError("Invalid timeout")

    timer = Path("/usr/bin/time")

    if not timer.is_file():
        raise RuntimeError("GNU time is unavailable")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        measurement = root / "measurement.txt"

        env = os.environ.copy()
        env["LC_ALL"] = "C"

        started = time.perf_counter_ns()

        with (root / "stdout").open("wb") as stdout:
            with (root / "stderr").open("wb") as stderr:
                process = subprocess.Popen(
                    [
                        str(timer),
                        "-f", "%M",
                        "-o", str(measurement),
                        "--",
                        *command,
                    ],
                    stdin=subprocess.PIPE,
                    stdout=stdout,
                    stderr=stderr,
                    env=env,
                    start_new_session=True,
                )

                timed_out = False

                try:
                    process.communicate(
                        input=payload,
                        timeout=timeout,
                    )
                except subprocess.TimeoutExpired:
                    timed_out = True

                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

                    process.communicate()

        elapsed = time.perf_counter_ns() - started

        rss = None

        if (
            not timed_out
            and process.returncode == 0
            and measurement.is_file()
        ):
            value = measurement.read_text().strip()

            if value.isdecimal() and int(value) > 0:
                rss = int(value) * 1024

        return {
            "status": (
                "ok" if rss is not None else "error"
            ),
            "timed_out": timed_out,
            "returncode": process.returncode,
            "process_wall_ns": elapsed,
            "peak_rss_bytes": rss,
            "stdout_bytes": (root / "stdout").stat().st_size,
            "stderr_bytes": (root / "stderr").stat().st_size,
            "measurement_method": "gnu_time_max_rss",
        }
