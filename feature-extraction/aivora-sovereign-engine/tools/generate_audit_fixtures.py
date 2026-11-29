import hashlib
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT
    / "apps/aivora-extractor/tests/fixtures/lexical-audit.tsv"
)

FIXTURES = (
    ("L01", "x = 1", (b"IDENT", b"=", b"NUMBER")),
    ("L02", "y = 999", (b"IDENT", b"=", b"NUMBER")),
    ("L03", "x + y", (b"IDENT", b"+", b"IDENT")),
    ("L04", "x - y", (b"IDENT", b"-", b"IDENT")),
    ("L05", "pass", (b"pass",)),
    (
        "L06",
        "nombre = 'México'",
        (b"IDENT", b"=", b"STRING"),
    ),
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

lines = [
    "fixture\tbytes\ttokens\texact_sha256\tnormalized_sha256"
]

for name, source, tokens in FIXTURES:
    raw = source.encode("utf-8")

    serialized = b"".join(
        struct.pack("<Q", len(token)) + token
        for token in tokens
    )

    exact = hashlib.sha256(raw).hexdigest()
    normalized = hashlib.sha256(serialized).hexdigest()

    lines.append(
        f"{name}\t{len(raw)}\t{len(tokens)}"
        f"\t{exact}\t{normalized}"
    )

OUTPUT.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8",
)

print(OUTPUT.read_text(), end="")
print(f"FIXTURES_GENERATED={len(FIXTURES)}")
