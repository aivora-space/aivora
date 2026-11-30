import subprocess
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

WORKSPACE = (
    ROOT
    / "feature-extraction/aivora-sovereign-engine"
)

sys.path.insert(
    0,
    str(ROOT / "data-cleaning/scripts"),
)

import canonical_audit_client as client

NAMES = (
    "PROTOCOL_VERSION",
    "MAX_REQUEST_BYTES",
    "MAX_RESPONSE_BYTES",
    "MAX_ERROR_DETAIL_BYTES",
    "MAX_SOURCE_BYTES",
    "MAX_CANONICAL_NODES",
    "MAX_CANONICAL_DEPTH",
)

result = subprocess.run(
    [
        "cargo",
        "test",
        "-p",
        "aivora-extractor",
        "--test",
        "contract_constants",
        "--locked",
        "--offline",
        "--",
        "--nocapture",
    ],
    cwd=WORKSPACE,
    capture_output=True,
    text=True,
    check=True,
)

observed = {}

for line in result.stdout.splitlines():
    name, separator, value = line.partition("=")

    if separator and name in NAMES:
        if name in observed:
            raise RuntimeError(
                f"Duplicate Rust constant: {name}"
            )

        observed[name] = int(value)

assert set(observed) == set(NAMES)

for name in NAMES:
    rust_value = observed[name]
    python_value = getattr(client, name)

    assert rust_value == python_value, (
        name,
        rust_value,
        python_value,
    )

    print(
        f"PASS {name}: "
        f"Rust={rust_value} Python={python_value}"
    )

print(f"CONTRACT_CONSTANTS_VERIFIED={len(NAMES)}")
print("CANONICAL_CONTRACT_PARITY=PASS")
