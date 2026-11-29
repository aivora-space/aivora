use aivora_ast::{
    AstError, Histogram, LocalSignature, increment, is_branch, is_loop,
    is_operator, total_frequency,
};

#[test]
fn histogram_frequency() {
    let mut histogram = Histogram::new();

    increment(&mut histogram, "Name").unwrap();
    increment(&mut histogram, "Name").unwrap();
    increment(&mut histogram, "Add").unwrap();

    assert_eq!(histogram.len(), 2);
    assert_eq!(histogram.get("Name"), Some(&2));
    assert_eq!(histogram.get("Add"), Some(&1));
    assert_eq!(total_frequency(&histogram).unwrap(), 3);
}

#[test]
fn empty_histogram_frequency() {
    let histogram = Histogram::<String>::new();

    assert_eq!(total_frequency(&histogram).unwrap(), 0);
}

#[test]
fn histogram_increment_overflow() {
    let mut histogram = Histogram::new();

    histogram.insert("Name", u64::MAX);

    assert!(matches!(
        increment(&mut histogram, "Name"),
        Err(AstError::HistogramCountOverflow)
    ));

    assert_eq!(histogram.get("Name"), Some(&u64::MAX));
}

#[test]
fn histogram_total_overflow() {
    let mut histogram = Histogram::new();

    histogram.insert("Name", u64::MAX);
    histogram.insert("Add", 1);

    assert!(matches!(
        total_frequency(&histogram),
        Err(AstError::HistogramCountOverflow)
    ));
}

#[test]
fn branch_classification() {
    for label in ["If", "IfExp", "Match", "Try", "TryStar", "ExceptHandler"] {
        assert!(is_branch(label));
    }

    for label in ["For", "While", "Name", "MatchCase", "Assert", "Module"] {
        assert!(!is_branch(label));
    }
}

#[test]
fn loop_classification() {
    for label in ["For", "AsyncFor", "While", "Comprehension"] {
        assert!(is_loop(label));
    }

    for label in [
        "ListComp",
        "SetComp",
        "DictComp",
        "GeneratorExp",
        "If",
        "Sync",
        "Async",
    ] {
        assert!(!is_loop(label));
    }
}

#[test]
fn operator_classification() {
    let operators = [
        "Add", "Sub", "Mult", "MatMult", "Div", "Mod", "Pow", "LShift",
        "RShift", "BitOr", "BitXor", "BitAnd", "FloorDiv", "And", "Or",
        "Invert", "Not", "UAdd", "USub", "Eq", "NotEq", "Lt", "LtE", "Gt",
        "GtE", "Is", "IsNot", "In", "NotIn",
    ];

    assert_eq!(operators.len(), 29);

    for operator in operators {
        assert!(is_operator(operator));
    }

    for label in [
        "BinOp",
        "BoolOp",
        "UnaryOp",
        "Compare",
        "Constant:Int",
        "Identifier",
        "Async",
        "Conversion:Repr",
    ] {
        assert!(!is_operator(label));
    }
}

#[test]
fn local_signature_order_sensitivity() {
    let first = LocalSignature::new(
        "If".to_owned(),
        vec![("test", "Name".to_owned()), ("body", "Pass".to_owned())],
    );

    let second = LocalSignature::new(
        "If".to_owned(),
        vec![("body", "Pass".to_owned()), ("test", "Name".to_owned())],
    );

    assert_ne!(first, second);
    assert_eq!(first.label(), "If");
    assert_eq!(first.children().len(), 2);
}
