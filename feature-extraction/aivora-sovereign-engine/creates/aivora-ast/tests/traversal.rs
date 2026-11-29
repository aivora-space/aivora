use aivora_ast::{
    AstError, CanonicalTree, NodeId, parse_module, parse_module_bytes,
};

fn labels(tree: &CanonicalTree) -> Vec<&str> {
    tree.nodes().iter().map(|node| node.label()).collect()
}

fn find_node(tree: &CanonicalTree, label: &str) -> NodeId {
    tree.iter()
        .find(|(_, node)| node.label() == label)
        .map(|(id, _)| id)
        .unwrap()
}

fn children(tree: &CanonicalTree, parent: NodeId) -> Vec<(&str, &str)> {
    tree.node(parent)
        .unwrap()
        .children()
        .iter()
        .map(|edge| (edge.field(), tree.node(edge.child()).unwrap().label()))
        .collect()
}

#[test]
fn analytical_binary_expression() {
    let tree = parse_module("x + 1").unwrap();

    assert_eq!(
        labels(&tree),
        ["Module", "Expr", "BinOp", "Name", "Add", "Constant:Int",]
    );

    assert_eq!(tree.node_count(), 6);
    assert_eq!(tree.max_depth(), 3);

    assert_eq!(
        children(&tree, find_node(&tree, "BinOp")),
        [("left", "Name"), ("op", "Add"), ("right", "Constant:Int"),]
    );

    let depths: Vec<_> = tree.nodes().iter().map(|node| node.depth()).collect();

    assert_eq!(depths, [0, 1, 2, 3, 3, 3]);
}

#[test]
fn analytical_assignment() {
    let tree = parse_module("x = 42").unwrap();

    assert_eq!(labels(&tree), ["Module", "Assign", "Name", "Constant:Int"]);

    assert_eq!(
        children(&tree, find_node(&tree, "Assign")),
        [("targets", "Name"), ("value", "Constant:Int"),]
    );

    assert_eq!(tree.node_count(), 4);
    assert_eq!(tree.max_depth(), 2);
}

#[test]
fn identifier_normalization() {
    let first = parse_module("def square(x):\n    return x * x\n").unwrap();

    let second =
        parse_module("def calculate(number):\n    return number * number\n")
            .unwrap();

    assert_eq!(first, second);
}

#[test]
fn literal_normalization() {
    let first = parse_module("x = 42").unwrap();
    let second = parse_module("y = 900").unwrap();
    let third = parse_module("x = 42.0").unwrap();

    assert_eq!(first, second);
    assert_ne!(first, third);
}

#[test]
fn constant_type_labels() {
    let cases = [
        ("None", "Constant:None"),
        ("True", "Constant:Bool"),
        ("False", "Constant:Bool"),
        ("42", "Constant:Int"),
        ("3.14", "Constant:Float"),
        ("2j", "Constant:Complex"),
        ("'hello'", "Constant:Str"),
        ("b'hello'", "Constant:Bytes"),
        ("...", "Constant:Ellipsis"),
    ];

    for (source, expected) in cases {
        let tree = parse_module(source).unwrap();
        assert_eq!(labels(&tree), ["Module", "Expr", expected]);
    }
}

#[test]
fn statement_order_preservation() {
    let first = parse_module("x = 1\npass").unwrap();
    let second = parse_module("pass\nx = 1").unwrap();

    assert_eq!(
        children(&first, first.root()),
        [("body", "Assign"), ("body", "Pass")]
    );

    assert_eq!(
        children(&second, second.root()),
        [("body", "Pass"), ("body", "Assign")]
    );

    assert_ne!(first, second);
}

#[test]
fn dictionary_missing_key_positions() {
    let first = parse_module("{**data, 'x': 1}").unwrap();
    let second = parse_module("{'x': 1, **data}").unwrap();

    assert_eq!(
        children(&first, find_node(&first, "Dict")),
        [
            ("keys", "MissingKey"),
            ("keys", "Constant:Str"),
            ("values", "Name"),
            ("values", "Constant:Int"),
        ]
    );

    assert_eq!(
        children(&second, find_node(&second, "Dict")),
        [
            ("keys", "Constant:Str"),
            ("keys", "MissingKey"),
            ("values", "Constant:Int"),
            ("values", "Name"),
        ]
    );

    assert_ne!(first, second);
}

#[test]
fn argument_categories_and_defaults() {
    let source = "def f(a, /, b=1, *args, c=2, **kwargs):\n    pass\n";

    let tree = parse_module(source).unwrap();
    let arguments = find_node(&tree, "Arguments");

    assert_eq!(
        children(&tree, arguments),
        [
            ("posonlyargs", "ArgWithDefault"),
            ("args", "ArgWithDefault"),
            ("vararg", "Arg"),
            ("kwonlyargs", "ArgWithDefault"),
            ("kwarg", "Arg"),
        ]
    );

    let argument_nodes = tree.node(arguments).unwrap().children();

    assert_eq!(children(&tree, argument_nodes[0].child()), [("def", "Arg")]);

    assert_eq!(
        children(&tree, argument_nodes[1].child()),
        [("def", "Arg"), ("default", "Constant:Int"),]
    );

    assert_eq!(
        children(&tree, argument_nodes[3].child()),
        [("def", "Arg"), ("default", "Constant:Int"),]
    );
}

#[test]
fn explicit_operator_coverage() {
    let cases = [
        ("a + b", "Add"),
        ("a - b", "Sub"),
        ("a * b", "Mult"),
        ("a @ b", "MatMult"),
        ("a / b", "Div"),
        ("a % b", "Mod"),
        ("a ** b", "Pow"),
        ("a << b", "LShift"),
        ("a >> b", "RShift"),
        ("a | b", "BitOr"),
        ("a ^ b", "BitXor"),
        ("a & b", "BitAnd"),
        ("a // b", "FloorDiv"),
        ("a and b", "And"),
        ("a or b", "Or"),
        ("~a", "Invert"),
        ("not a", "Not"),
        ("+a", "UAdd"),
        ("-a", "USub"),
        ("a == b", "Eq"),
        ("a != b", "NotEq"),
        ("a < b", "Lt"),
        ("a <= b", "LtE"),
        ("a > b", "Gt"),
        ("a >= b", "GtE"),
        ("a is b", "Is"),
        ("a is not b", "IsNot"),
        ("a in b", "In"),
        ("a not in b", "NotIn"),
    ];

    assert_eq!(cases.len(), 29);

    for (source, operator) in cases {
        let tree = parse_module(source).unwrap();
        let node = tree.node(find_node(&tree, operator)).unwrap();

        assert_eq!(node.label(), operator);
        assert!(node.is_leaf());
    }
}

#[test]
fn comprehension_projection() {
    let tree = parse_module("[x for x in items if x > 0]").unwrap();

    assert_eq!(
        children(&tree, find_node(&tree, "Comprehension")),
        [
            ("target", "Name"),
            ("iter", "Name"),
            ("ifs", "Compare"),
            ("is_async", "Sync"),
        ]
    );

    let source = "async def f(items):\n    return [x async for x in items]\n";

    let asynchronous = parse_module(source).unwrap();

    assert_eq!(
        children(&asynchronous, find_node(&asynchronous, "Comprehension")),
        [("target", "Name"), ("iter", "Name"), ("is_async", "Async"),]
    );
}

#[test]
fn exception_projection() {
    let ordinary =
        parse_module("try:\n    pass\nexcept Exception:\n    pass\n").unwrap();

    let grouped =
        parse_module("try:\n    pass\nexcept* Exception:\n    pass\n").unwrap();

    assert_eq!(children(&ordinary, ordinary.root()), [("body", "Try")]);

    assert_eq!(children(&grouped, grouped.root()), [("body", "TryStar")]);

    assert_eq!(
        children(&ordinary, find_node(&ordinary, "ExceptHandler")),
        [("type", "Name"), ("body", "Pass")]
    );

    assert_ne!(ordinary, grouped);
}

#[test]
fn singleton_pattern_projection() {
    let tree =
        parse_module("match x:\n    case None:\n        pass\n").unwrap();

    assert_eq!(
        children(&tree, find_node(&tree, "Match")),
        [("subject", "Name"), ("cases", "MatchCase")]
    );

    assert_eq!(
        children(&tree, find_node(&tree, "MatchSingleton")),
        [("value", "Constant:None")]
    );
}

#[test]
fn formatted_value_conversion() {
    let cases = [
        ("f'{x}'", "Conversion:None"),
        ("f'{x!s}'", "Conversion:Str"),
        ("f'{x!a}'", "Conversion:Ascii"),
        ("f'{x!r}'", "Conversion:Repr"),
    ];

    for (source, conversion) in cases {
        let tree = parse_module(source).unwrap();

        assert_eq!(
            children(&tree, find_node(&tree, "FormattedValue")),
            [("value", "Name"), ("conversion", conversion)]
        );
    }
}

#[test]
fn relative_import_level() {
    let tree = parse_module("from ..module import value").unwrap();

    assert_eq!(
        children(&tree, find_node(&tree, "ImportFrom")),
        [
            ("module", "Identifier"),
            ("names", "Alias"),
            ("level", "ImportLevel:2"),
        ]
    );
}

#[test]
fn comments_and_whitespace_invariance() {
    let first = parse_module("x=1+2").unwrap();
    let second = parse_module("x = 1 + 2\n\n# ignored\n").unwrap();

    assert_eq!(first, second);
}

#[test]
fn deterministic_projection() {
    let source = "def f(x):\n    return [y * 2 for y in x if y > 0]\n";

    let expected = parse_module(source).unwrap();

    for _ in 0..32 {
        assert_eq!(parse_module(source).unwrap(), expected);
    }
}

#[test]
fn bytes_and_text_projection_parity() {
    let source = "nombre = 'México'";

    assert_eq!(
        parse_module(source).unwrap(),
        parse_module_bytes(source.as_bytes()).unwrap()
    );
}

#[test]
fn invalid_input_propagation() {
    assert!(matches!(
        parse_module("def broken("),
        Err(AstError::InvalidSyntax(_))
    ));

    assert!(matches!(parse_module(""), Err(AstError::EmptySource)));

    assert!(matches!(
        parse_module("# comment"),
        Err(AstError::EmptyModule)
    ));

    assert!(matches!(
        parse_module_bytes(&[0xff]),
        Err(AstError::InvalidSource(_))
    ));
}
