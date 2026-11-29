import hashlib
import struct

DOMAIN = b"AST-01\x00"

def encode_label(label):
    data = label.encode("utf-8")
    return struct.pack("<I", len(data)) + data

def fingerprint(label, children=()):
    payload = (
        DOMAIN
        + encode_label(label)
        + struct.pack("<I", len(children))
    )

    for field, child_hash in children:
        payload += encode_label(field) + child_hash

    return hashlib.sha256(payload).digest()

name = fingerprint("Name")
add = fingerprint("Add")
constant = fingerprint("Constant:Int")

binop = fingerprint(
    "BinOp",
    (
        ("left", name),
        ("op", add),
        ("right", constant),
    ),
)

expr = fingerprint("Expr", (("value", binop),))
module = fingerprint("Module", (("body", expr),))

fixtures = [
    ("Module", module),
    ("Expr", expr),
    ("BinOp", binop),
    ("Name", name),
    ("Add", add),
    ("Constant:Int", constant),
    ("Pass", fingerprint("Pass")),
    ("EmptyModule", fingerprint("Module")),
]

for label, value in fixtures:
    print(label, value.hex())
