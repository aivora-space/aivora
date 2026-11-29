import argparse
import hashlib
import re
from pathlib import Path

EXPECTED_SHA256 = (
    "4fba18cd0c58cf765cd5d8df754add33c"
    "317c029855586dbcc6a2ff749bcae7a"
)

EXCLUDED_STRUCTURES = {
    "ModInteractive",
    "ModExpression",
    "ModFunctionType",
    "PythonArguments",
    "TypeIgnoreTypeIgnore",
}

SPECIAL_FIELDS = {
    ("ExprConstant", "value"): "constant_label",
    ("PatternMatchSingleton", "value"): "constant_child",
    ("ExprDict", "keys"): "optional_list_with_missing_key",
    ("StmtAnnAssign", "simple"): "simple_flag",
    ("Comprehension", "is_async"): "async_flag",
    ("ExprFormattedValue", "conversion"): "conversion_flag",
    ("StmtImportFrom", "level"): "import_level",
}

IGNORED_FIELDS = {
    "range",
    "ctx",
    "type_comment",
    "type_ignores",
    "kind",
}

NODE_TYPES = {
    "Stmt",
    "Expr",
    "Arguments",
    "ArgWithDefault",
    "Arg",
    "Keyword",
    "Alias",
    "WithItem",
    "MatchCase",
    "Pattern",
    "TypeParam",
    "Comprehension",
    "ExceptHandler",
}

OPERATOR_TYPES = {
    "Operator",
    "BoolOp",
    "UnaryOp",
    "CmpOp",
}

OPERATOR_CATEGORIES = [
    "BoolOp",
    "Operator",
    "UnaryOp",
    "CmpOp",
]

def canonical_label(name):
    if name == "ModModule":
        return "Module"

    if name == "ExceptHandlerExceptHandler":
        return "ExceptHandler"

    if name == "ExprConstant":
        return "Constant:<type>"

    for prefix in ("Stmt", "Expr", "Pattern", "TypeParam"):
        if name.startswith(prefix):
            return name[len(prefix):]

    return name

def classify_field(structure, field, field_type):
    special = SPECIAL_FIELDS.get((structure, field))

    if special is not None:
        return special

    if field in IGNORED_FIELDS:
        return "ignore"

    if field_type == "Identifier":
        return "ignore_identifier"

    if field_type == "Option<Identifier>":
        return "optional_identifier"

    if field_type == "Vec<Identifier>":
        return "identifier_list"

    if field_type in OPERATOR_TYPES:
        return "operator"

    for operator in OPERATOR_TYPES:
        if field_type == f"Vec<{operator}>":
            return "operator_list"

    for node_type in NODE_TYPES:
        base = f"{node_type}<R>"

        if field_type in {base, f"Box<{base}>"}:
            return "child"

        if field_type in {
            f"Option<{base}>",
            f"Option<Box<{base}>>",
        }:
            return "optional_child"

        if field_type == f"Vec<{base}>":
            return "child_list"

    raise ValueError(
        f"Unclassified field: {structure}.{field}: {field_type}"
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/AST-01-PROJECTION-CATALOG.md"),
    )
    args = parser.parse_args()

    raw = args.source.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()

    if checksum != EXPECTED_SHA256:
        raise ValueError(f"Unexpected source checksum: {checksum}")

    source = raw.decode("utf-8")

    pattern = re.compile(
        r"^pub struct (\w+)(?:<[^>]+>)? \{(.*?)^\}",
        re.MULTILINE | re.DOTALL,
    )

    lines = [
        "# AST-01 — Canonical Projection Catalog",
        "",
        "Parser: rustpython-parser 0.4.0.",
        "",
        "AST definitions: rustpython-ast 0.4.0.",
        "",
        f"Upstream source SHA-256: `{checksum}`",
        "",
        "Fields are evaluated in upstream declaration order.",
        "Ignored fields do not generate canonical nodes.",
        "",
    ]

    structures = 0
    fields = 0
    excluded = 0
    operator_count = 0

    for name, body in pattern.findall(source):
        if name in EXCLUDED_STRUCTURES:
            excluded += 1
            continue

        label = canonical_label(name)

        lines.extend([
            f"## {name}",
            "",
            f"Canonical label: `{label}`",
            "",
            "| Field | Upstream type | Projection rule |",
            "|---|---|---|",
        ])

        for field, field_type in re.findall(
            r"^\s*pub (\w+): (.+),$",
            body,
            re.MULTILINE,
        ):
            rule = classify_field(name, field, field_type)
            canonical_field = "type" if field == "type_" else field

            lines.append(
                f"| `{canonical_field}` | "
                f"`{field_type}` | `{rule}` |"
            )

            fields += 1

        lines.append("")
        structures += 1

    lines.extend([
        "## Explicit operator labels",
        "",
    ])

    for category in OPERATOR_CATEGORIES:
        match = re.search(
            rf"^pub enum {category} \{{(.*?)^\}}",
            source,
            re.MULTILINE | re.DOTALL,
        )

        if match is None:
            raise ValueError(f"Missing operator enum: {category}")

        variants = [
            value.strip()
            for value in match.group(1).split(",")
            if value.strip()
        ]

        for variant in variants:
            if not re.fullmatch(r"\w+", variant):
                raise ValueError(f"Unexpected operator: {variant}")

        lines.append(
            f"- {category}: "
            + ", ".join(f"`{v}`" for v in variants)
        )

        operator_count += len(variants)

    lines.extend([
        "",
        "## Explicit constant labels",
        "",
    ])

    for variant in (
        "None", "Bool", "Str", "Bytes", "Int",
        "Tuple", "Float", "Complex", "Ellipsis",
    ):
        lines.append(f"- `Constant:{variant}`")

    lines.extend([
        "",
        "## Synthetic labels",
        "",
        "- `Identifier`",
        "- `MissingKey`",
        "- `Async`",
        "- `Sync`",
        "- `Simple`",
        "- `NonSimple`",
        "- `Conversion:None`",
        "- `Conversion:Str`",
        "- `Conversion:Ascii`",
        "- `Conversion:Repr`",
        "- `ImportLevel:Absent`",
        "- `ImportLevel:N`",
        "",
        "## Excluded upstream structures",
        "",
    ])

    for name in sorted(EXCLUDED_STRUCTURES):
        lines.append(f"- `{name}`")

    assert structures + excluded == 81
    assert excluded == len(EXCLUDED_STRUCTURES)
    assert operator_count == 29

    args.output.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("Projected structures:", structures)
    print("Classified fields:", fields)
    print("Excluded structures:", excluded)
    print("Explicit operators:", operator_count)
    print("Output:", args.output)

if __name__ == "__main__":
    main()
