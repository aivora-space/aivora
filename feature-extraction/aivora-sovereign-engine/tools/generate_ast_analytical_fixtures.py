import hashlib
import math
import struct
from collections import Counter
from pathlib import Path

BRANCHES = {
    "If", "IfExp", "Match", "Try",
    "TryStar", "ExceptHandler",
}

LOOPS = {
    "For", "AsyncFor", "While", "Comprehension",
}

OPERATORS = {
    "Add", "Sub", "Mult", "MatMult", "Div",
    "Mod", "Pow", "LShift", "RShift", "BitOr",
    "BitXor", "BitAnd", "FloorDiv",
    "And", "Or", "Invert", "Not", "UAdd", "USub",
    "Eq", "NotEq", "Lt", "LtE", "Gt", "GtE",
    "Is", "IsNot", "In", "NotIn",
}

def node(label, *children):
    return label, children

def module(*statements):
    return node(
        "Module",
        *(("body", statement) for statement in statements),
    )

def expression(value):
    return node("Expr", ("value", value))

def binary(operator):
    return node(
        "BinOp",
        ("left", node("Name")),
        ("op", node(operator)),
        ("right", node("Constant:Int")),
    )

def assignment(constant="Constant:Int"):
    return node(
        "Assign",
        ("targets", node("Name")),
        ("value", node(constant)),
    )

def control(label, otherwise=False):
    children = [
        ("test", node("Name")),
        ("body", node("Pass")),
    ]

    if otherwise:
        children.append(("orelse", node("Pass")))

    return node(label, *children)

def encode_label(label):
    data = label.encode("utf-8")
    return struct.pack("<I", len(data)) + data

def fingerprint(tree):
    label, children = tree

    payload = (
        b"AST-01\x00"
        + encode_label(label)
        + struct.pack("<I", len(children))
    )

    for field, child in children:
        payload += encode_label(field)
        payload += fingerprint(child)

    return hashlib.sha256(payload).digest()

def profile(tree):
    result = {
        "nodes": Counter(),
        "edges": Counter(),
        "paths": Counter(),
        "depths": Counter(),
        "branches": Counter(),
        "loops": Counter(),
        "operators": Counter(),
        "subtrees": set(),
    }

    def visit(current, depth, ancestors):
        label, children = current

        result["nodes"][label] += 1
        result["depths"][depth] += 1
        result["subtrees"].add(fingerprint(current))

        signature = (
            label,
            tuple(
                (field, child[0])
                for field, child in children
            ),
        )

        if label in BRANCHES:
            result["branches"][signature] += 1

        if label in LOOPS:
            result["loops"][signature] += 1

        if label in OPERATORS:
            result["operators"][label] += 1

        if len(ancestors) >= 2:
            grandparent, first_field = ancestors[-2]
            parent, second_field = ancestors[-1]

            path = (
                grandparent,
                first_field,
                parent,
                second_field,
                label,
            )

            result["paths"][path] += 1

        for field, child in children:
            result["edges"][
                (label, field, child[0])
            ] += 1

            visit(
                child,
                depth + 1,
                ancestors + ((label, field),),
            )

    visit(tree, 0, ())

    result["node_count"] = sum(result["nodes"].values())
    result["max_depth"] = max(result["depths"])

    return result

def cosine(left, right):
    keys = sorted(set(left) | set(right))

    dot = sum(left[k] * right[k] for k in keys)

    norm_left = math.sqrt(sum(v * v for v in left.values()))
    norm_right = math.sqrt(sum(v * v for v in right.values()))

    if norm_left == 0 or norm_right == 0:
        return 0.0

    return min(1.0, dot / (norm_left * norm_right))

def jaccard(left, right):
    left = set(left)
    right = set(right)

    union = left | right

    if not union:
        return 1.0

    return len(left & right) / len(union)

def difference(left, right):
    return abs(left - right) / max(1, left, right)

def features(left_tree, right_tree):
    left = profile(left_tree)
    right = profile(right_tree)

    return [
        cosine(left["nodes"], right["nodes"]),
        jaccard(left["nodes"], right["nodes"]),
        cosine(left["edges"], right["edges"]),
        jaccard(left["subtrees"], right["subtrees"]),
        cosine(left["paths"], right["paths"]),
        cosine(left["depths"], right["depths"]),
        difference(left["node_count"], right["node_count"]),
        difference(left["max_depth"], right["max_depth"]),
        cosine(left["branches"], right["branches"]),
        cosine(left["loops"], right["loops"]),
        cosine(left["operators"], right["operators"]),
    ]

CASES = [
    (
        "A01",
        module(expression(binary("Add"))),
        module(expression(binary("Add"))),
    ),
    (
        "A02",
        module(expression(binary("Add"))),
        module(expression(binary("Sub"))),
    ),
    (
        "A03",
        module(node("Pass")),
        module(node("Pass"), node("Pass")),
    ),
    (
        "A04",
        module(control("If")),
        module(control("While")),
    ),
    (
        "A05",
        module(control("If")),
        module(control("If", otherwise=True)),
    ),
    (
        "A06",
        module(node("Pass")),
        module(control("If")),
    ),
    (
        "A07",
        module(assignment(), node("Pass")),
        module(node("Pass"), assignment()),
    ),
    (
        "A08",
        module(assignment("Constant:Int")),
        module(assignment("Constant:Float")),
    ),
]

output = Path(
    "creates/aivora-ast/tests/fixtures/analytical.tsv"
)

header = ["fixture"] + [
    f"F{number:02d}"
    for number in range(12, 23)
]

lines = ["\t".join(header)]

for fixture, left, right in CASES:
    values = features(left, right)

    assert len(values) == 11
    assert all(math.isfinite(v) for v in values)
    assert all(0.0 <= v <= 1.0 for v in values)

    lines.append(
        "\t".join(
            [fixture] + [format(v, ".17g") for v in values]
        )
    )

output.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8",
)

print(output.read_text(), end="")
print("Fixtures:", len(CASES))
print("Expected feature values:", len(CASES) * 11)
