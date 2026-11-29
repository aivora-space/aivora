import argparse
import hashlib
import re
from pathlib import Path

from generate_ast_catalog import (
    EXPECTED_SHA256,
    canonical_label,
    classify_field,
)

ENUM_TYPES = [
    "Stmt",
    "Expr",
    "Pattern",
    "TypeParam",
    "ExceptHandler",
]

STRUCT_TYPES = [
    "Arguments",
    "ArgWithDefault",
    "Arg",
    "Keyword",
    "Alias",
    "WithItem",
    "MatchCase",
    "Comprehension",
]

OPERATOR_TYPES = [
    "Operator",
    "BoolOp",
    "UnaryOp",
    "CmpOp",
]

CONSTANT_TYPES = [
    "None",
    "Bool",
    "Str",
    "Bytes",
    "Int",
    "Tuple",
    "Float",
    "Complex",
    "Ellipsis",
]

def parse_source(source):
    structures = {}
    enums = {}

    pattern = re.compile(
        r"^pub (struct|enum) (\w+)(?:<[^>]+>)? \{(.*?)^\}",
        re.MULTILINE | re.DOTALL,
    )

    for kind, name, body in pattern.findall(source):
        if kind == "struct":
            structures[name] = re.findall(
                r"^\s*pub (\w+): (.+),$",
                body,
                re.MULTILINE,
            )
        else:
            body = re.sub(r"#\[[^\n]+\]", "", body)
            enums[name] = [
                value.strip()
                for value in body.split(",")
                if value.strip()
            ]

    return structures, enums

def node_type(field_type):
    match = re.search(r"(\w+)<R>", field_type)

    if match is None:
        raise ValueError(field_type)

    return match.group(1)

def leaf(label):
    return f'PendingNode::Leaf(Cow::Borrowed({label}))'

def emit_field(structure, field, field_type):
    rule = classify_field(structure, field, field_type)
    name = "type" if field == "type_" else field
    access = f"node.{field}"

    def push(value):
        return (
            f'push(stack, parent, "{name}", {value})?;'
        )

    if rule in {
        "ignore",
        "ignore_identifier",
        "constant_label",
    }:
        return []

    if rule == "child":
        kind = node_type(field_type)
        value = (
            f"{access}.as_ref()"
            if field_type.startswith("Box<")
            else f"&{access}"
        )
        return [push(f"PendingNode::{kind}({value})")]

    if rule == "optional_child":
        kind = node_type(field_type)
        method = (
            "as_deref"
            if "Box<" in field_type
            else "as_ref"
        )
        return [
            f"if let Some(value) = {access}.{method}() {{",
            "    " + push(f"PendingNode::{kind}(value)"),
            "}",
        ]

    if rule == "child_list":
        kind = node_type(field_type)

        return [
            f"for value in {access}.iter().rev() {{",
            "    " + push(f"PendingNode::{kind}(value)"),
            "}",
        ]

    if rule == "operator":
        return [
            push(f"PendingNode::{field_type}(&{access})")
        ]

    if rule == "operator_list":
        kind = field_type[4:-1]

        return [
            f"for value in {access}.iter().rev() {{",
            "    " + push(f"PendingNode::{kind}(value)"),
            "}",
        ]

    if rule == "optional_identifier":
        return [
            f"if {access}.is_some() {{",
            "    " + push(leaf('"Identifier"')),
            "}",
        ]

    if rule == "identifier_list":
        return [
            f"for _ in &{access} {{",
            "    " + push(leaf('"Identifier"')),
            "}",
        ]

    if rule == "constant_child":
        return [
            push(leaf(f"constant_label(&{access})"))
        ]

    if rule == "optional_list_with_missing_key":
        return [
            f"for value in {access}.iter().rev() {{",
            "    let pending = match value {",
            "        Some(expr) => PendingNode::Expr(expr),",
            '        None => PendingNode::Leaf(Cow::Borrowed("MissingKey")),',
            "    };",
            "    " + push("pending"),
            "}",
        ]

    if rule == "simple_flag":
        return [
            f'let label = if {access} {{ "Simple" }} else {{ "NonSimple" }};',
            push(leaf("label")),
        ]

    if rule == "async_flag":
        return [
            f'let label = if {access} {{ "Async" }} else {{ "Sync" }};',
            push(leaf("label")),
        ]

    if rule == "conversion_flag":
        return [
            f"let label = match {access} {{",
            '    ast::ConversionFlag::None => "Conversion:None",',
            '    ast::ConversionFlag::Str => "Conversion:Str",',
            '    ast::ConversionFlag::Ascii => "Conversion:Ascii",',
            '    ast::ConversionFlag::Repr => "Conversion:Repr",',
            "};",
            push(leaf("label")),
        ]

    if rule == "import_level":
        return [
            f"let label = match {access}.as_ref() {{",
            '    Some(level) => Cow::Owned(format!("ImportLevel:{}", level.to_u32())),',
            '    None => Cow::Borrowed("ImportLevel:Absent"),',
            "};",
            push("PendingNode::Leaf(label)"),
        ]

    raise ValueError(
        f"Unsupported rule: {structure}.{field}: {rule}"
    )

def emit_children(structure, structures):
    lines = []

    for field, field_type in reversed(structures[structure]):
        lines.extend(
            emit_field(structure, field, field_type)
        )

    return lines

def emit_node(structure, structures):
    lines = []

    if structure == "ExprDict":
        lines.extend([
            "if node.keys.len() != node.values.len() {",
            "    return Err(AstError::InvalidTree);",
            "}",
        ])

    if structure == "ExprCompare":
        lines.extend([
            "if node.ops.len() != node.comparators.len() {",
            "    return Err(AstError::InvalidTree);",
            "}",
        ])

    if structure == "PatternMatchMapping":
        lines.extend([
            "if node.keys.len() != node.patterns.len() {",
            "    return Err(AstError::InvalidTree);",
            "}",
        ])

    if structure == "PatternMatchClass":
        lines.extend([
            "if node.kwd_attrs.len() != node.kwd_patterns.len() {",
            "    return Err(AstError::InvalidTree);",
            "}",
        ])

    label = (
        "constant_label(&node.value)"
        if structure == "ExprConstant"
        else f'"{canonical_label(structure)}"'
    )

    children = emit_children(structure, structures)

    if children:
        lines.append(
            f"let parent = tree.add_child(parent, field, {label})?;"
        )
    else:
        lines.append(
            f"tree.add_child(parent, field, {label})?;"
        )

    lines.extend(children)

    return lines

def indent(lines, spaces):
    return [" " * spaces + line for line in lines]

def generate(structures, enums):
    lines = [
        "use std::borrow::Cow;",
        "",
        "use rustpython_parser::ast;",
        "",
        "use crate::error::{AstError, AstResult};",
        "use crate::node::{CanonicalTree, NodeId};",
        "",
        "enum PendingNode<'a> {",
    ]

    for kind in ENUM_TYPES + STRUCT_TYPES + OPERATOR_TYPES:
        lines.append(
            f"    {kind}(&'a ast::{kind}),"
        )

    lines.extend([
        "    Leaf(Cow<'static, str>),",
        "}",
        "",
        "struct Pending<'a> {",
        "    parent: NodeId,",
        "    field: &'static str,",
        "    node: PendingNode<'a>,",
        "}",
        "",
        "fn push<'a>(",
        "    stack: &mut Vec<Pending<'a>>,",
        "    parent: NodeId,",
        "    field: &'static str,",
        "    node: PendingNode<'a>,",
        ") -> AstResult<()> {",
        "    stack.try_reserve(1)?;",
        "    stack.push(Pending { parent, field, node });",
        "    Ok(())",
        "}",
        "",
        "fn constant_label(value: &ast::Constant) -> &'static str {",
        "    match value {",
    ])

    for kind in CONSTANT_TYPES:
        pattern = {
            "None": "None",
            "Ellipsis": "Ellipsis",
            "Complex": "Complex { .. }",
        }.get(kind, f"{kind}(_)")

        lines.append(
            f'        ast::Constant::{pattern} => "Constant:{kind}",'
        )

    lines.extend([
        "    }",
        "}",
        "",
        "fn visit<'a>(",
        "    tree: &mut CanonicalTree,",
        "    stack: &mut Vec<Pending<'a>>,",
        "    item: Pending<'a>,",
        ") -> AstResult<()> {",
        "    let Pending { parent, field, node } = item;",
        "    match node {",
    ])


    projected = 0

    for kind in ENUM_TYPES:
        lines.append(
            f"        PendingNode::{kind}(node) => match node {{"
        )

        for variant in enums[kind]:
            match = re.fullmatch(
                r"(\w+)\((\w+)<R>\)",
                variant,
            )

            if match is None:
                raise ValueError(variant)

            name, structure = match.groups()

            uses_node = bool(
                emit_children(structure, structures)
            ) or structure == "ExprConstant"

            binding = "node" if uses_node else "_"

            lines.append(
                f"            ast::{kind}::{name}({binding}) => {{"
            )

            lines.extend(
                indent(emit_node(structure, structures), 16)
            )

            lines.append("            }")
            projected += 1

        lines.append("        },")

    for kind in STRUCT_TYPES:
        lines.append(
            f"        PendingNode::{kind}(node) => {{"
        )

        lines.extend(
            indent(emit_node(kind, structures), 12)
        )

        lines.append("        }")
        projected += 1

    operator_count = 0

    for kind in OPERATOR_TYPES:
        lines.extend([
            f"        PendingNode::{kind}(node) => {{",
            "            let label = match node {",
        ])

        for variant in enums[kind]:
            if not re.fullmatch(r"\w+", variant):
                raise ValueError(variant)

            lines.append(
                f'                ast::{kind}::{variant} => "{variant}",'
            )

            operator_count += 1

        lines.extend([
            "            };",
            "            tree.add_child(parent, field, label)?;",
            "        }",
        ])

    lines.extend([
        "        PendingNode::Leaf(label) => {",
        "            tree.add_child(parent, field, label)?;",
        "        }",
        "    }",
        "    Ok(())",
        "}",
        "",
        '#[doc = "Projects a nonempty RustPython module into its AST-01 canonical tree."]',
        "pub fn project_suite(suite: &ast::Suite) -> AstResult<CanonicalTree> {",
        "    if suite.is_empty() {",
        "        return Err(AstError::EmptyModule);",
        "    }",
        "",
        "    let mut tree = CanonicalTree::try_new()?;",
        "    let mut stack = Vec::new();",
        "",
        "    for statement in suite.iter().rev() {",
        '        push(&mut stack, tree.root(), "body", PendingNode::Stmt(statement))?;',
        "    }",
        "",
        "    while let Some(item) = stack.pop() {",
        "        visit(&mut tree, &mut stack, item)?;",
        "    }",
        "",
        "    Ok(tree)",
        "}",
    ])

    assert projected == 75, projected
    assert operator_count == 29, operator_count

    print("Projected non-root structures:", projected)
    print("Explicit operators:", operator_count)

    return "\n".join(lines) + "\n"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("creates/aivora-ast/src/traversal.rs"),
    )

    args = parser.parse_args()
    raw = args.source.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()

    if checksum != EXPECTED_SHA256:
        raise ValueError(f"Unexpected source checksum: {checksum}")

    structures, enums = parse_source(raw.decode("utf-8"))

    result = generate(structures, enums)

    args.output.write_text(result, encoding="utf-8")

    print("Generated lines:", len(result.splitlines()))
    print("Output:", args.output)

if __name__ == "__main__":
    main()
