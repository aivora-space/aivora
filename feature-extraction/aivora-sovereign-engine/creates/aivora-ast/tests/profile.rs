use std::collections::BTreeMap;

use aivora_ast::{
    AstError, LocalSignature, build_profile, build_profile_from_bytes,
    build_profile_from_source, parse_module, total_frequency,
};

#[test]
fn analytical_node_histogram() {
    let profile = build_profile_from_source("x + 1").unwrap();

    let expected = BTreeMap::from([
        ("Module".to_owned(), 1),
        ("Expr".to_owned(), 1),
        ("BinOp".to_owned(), 1),
        ("Name".to_owned(), 1),
        ("Add".to_owned(), 1),
        ("Constant:Int".to_owned(), 1),
    ]);

    assert_eq!(profile.nodes(), &expected);
    assert_eq!(profile.node_count(), 6);
    assert_eq!(profile.max_depth(), 3);
}

#[test]
fn analytical_edge_histogram() {
    let profile = build_profile_from_source("x + 1").unwrap();

    let expected = BTreeMap::from([
        (("Module".to_owned(), "body", "Expr".to_owned()), 1),
        (("Expr".to_owned(), "value", "BinOp".to_owned()), 1),
        (("BinOp".to_owned(), "left", "Name".to_owned()), 1),
        (("BinOp".to_owned(), "op", "Add".to_owned()), 1),
        (("BinOp".to_owned(), "right", "Constant:Int".to_owned()), 1),
    ]);

    assert_eq!(profile.edges(), &expected);
    assert_eq!(total_frequency(profile.edges()).unwrap(), 5);
}

#[test]
fn analytical_path_histogram() {
    let profile = build_profile_from_source("x + 1").unwrap();

    let expected = BTreeMap::from([
        (
            (
                "Module".to_owned(),
                "body",
                "Expr".to_owned(),
                "value",
                "BinOp".to_owned(),
            ),
            1,
        ),
        (
            (
                "Expr".to_owned(),
                "value",
                "BinOp".to_owned(),
                "left",
                "Name".to_owned(),
            ),
            1,
        ),
        (
            (
                "Expr".to_owned(),
                "value",
                "BinOp".to_owned(),
                "op",
                "Add".to_owned(),
            ),
            1,
        ),
        (
            (
                "Expr".to_owned(),
                "value",
                "BinOp".to_owned(),
                "right",
                "Constant:Int".to_owned(),
            ),
            1,
        ),
    ]);

    assert_eq!(profile.paths(), &expected);
    assert_eq!(total_frequency(profile.paths()).unwrap(), 4);
}

#[test]
fn analytical_depth_histogram() {
    let profile = build_profile_from_source("x + 1").unwrap();

    let expected = BTreeMap::from([(0, 1), (1, 1), (2, 1), (3, 3)]);

    assert_eq!(profile.depths(), &expected);
}

#[test]
fn analytical_subtree_set() {
    let profile = build_profile_from_source("x + 1").unwrap();

    assert_eq!(profile.subtrees().len(), 6);
}

#[test]
fn repeated_subtrees_are_deduplicated() {
    let profile = build_profile_from_source("pass\npass").unwrap();

    assert_eq!(profile.node_count(), 3);
    assert_eq!(profile.nodes().get("Pass"), Some(&2));
    assert_eq!(profile.subtrees().len(), 2);
}

#[test]
fn analytical_operator_histogram() {
    let profile = build_profile_from_source("x + x + 1").unwrap();

    assert_eq!(
        profile.operators(),
        &BTreeMap::from([("Add".to_owned(), 2)])
    );
}

#[test]
fn empty_control_flow_histograms() {
    let profile = build_profile_from_source("x + 1").unwrap();

    assert!(profile.branches().is_empty());
    assert!(profile.loops().is_empty());
}

#[test]
fn analytical_branch_signature() {
    let profile =
        build_profile_from_source("if x:\n    pass\nelse:\n    pass\n")
            .unwrap();

    let expected = LocalSignature::new(
        "If".to_owned(),
        vec![
            ("test", "Name".to_owned()),
            ("body", "Pass".to_owned()),
            ("orelse", "Pass".to_owned()),
        ],
    );

    assert_eq!(profile.branches(), &BTreeMap::from([(expected, 1)]));
}

#[test]
fn analytical_loop_signature() {
    let profile = build_profile_from_source("while x:\n    pass\n").unwrap();

    let expected = LocalSignature::new(
        "While".to_owned(),
        vec![("test", "Name".to_owned()), ("body", "Pass".to_owned())],
    );

    assert_eq!(profile.loops(), &BTreeMap::from([(expected, 1)]));
}

#[test]
fn comprehension_loop_signature() {
    let profile = build_profile_from_source("[x for x in items]").unwrap();

    let expected = LocalSignature::new(
        "Comprehension".to_owned(),
        vec![
            ("target", "Name".to_owned()),
            ("iter", "Name".to_owned()),
            ("is_async", "Sync".to_owned()),
        ],
    );

    assert_eq!(profile.loops(), &BTreeMap::from([(expected, 1)]));
}

#[test]
fn normalization_invariance() {
    let first = build_profile_from_source("x + 1").unwrap();
    let second = build_profile_from_source("y + 900").unwrap();

    assert_eq!(first, second);
}

#[test]
fn profile_construction_parity() {
    let source = "x = 1\n";

    let tree = parse_module(source).unwrap();

    let first = build_profile(&tree).unwrap();
    let second = build_profile_from_source(source).unwrap();
    let third = build_profile_from_bytes(source.as_bytes()).unwrap();

    assert_eq!(first, second);
    assert_eq!(second, third);
}

#[test]
fn structural_count_invariants() {
    let source = "def f(x):\n    return [y * 2 for y in x if y > 0]\n";

    let profile = build_profile_from_source(source).unwrap();

    assert_eq!(
        total_frequency(profile.nodes()).unwrap(),
        profile.node_count()
    );

    assert_eq!(
        total_frequency(profile.depths()).unwrap(),
        profile.node_count()
    );

    assert_eq!(
        total_frequency(profile.edges()).unwrap(),
        profile.node_count() - 1
    );

    assert!(profile.subtrees().len() as u64 <= profile.node_count());

    assert_eq!(
        profile.depths().last_key_value().unwrap().0,
        &(profile.max_depth() as usize)
    );

    let expected_paths = profile.node_count()
        - 1
        - profile.depths().get(&1).copied().unwrap_or(0);

    assert_eq!(total_frequency(profile.paths()).unwrap(), expected_paths);
}

#[test]
fn profile_determinism() {
    let source = "def f(x):\n    return x * x + 1\n";

    let expected = build_profile_from_source(source).unwrap();

    for _ in 0..32 {
        assert_eq!(build_profile_from_source(source).unwrap(), expected);
    }
}

#[test]
fn invalid_input_propagation() {
    assert!(matches!(
        build_profile_from_source("def broken("),
        Err(AstError::InvalidSyntax(_))
    ));

    assert!(matches!(
        build_profile_from_source(""),
        Err(AstError::EmptySource)
    ));

    assert!(matches!(
        build_profile_from_bytes(&[0xff]),
        Err(AstError::InvalidSource(_))
    ));
}
