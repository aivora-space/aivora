use aivora_ast::{FEATURE_COUNT, FEATURE_PARITY_TOLERANCE, extract_features};

const FIXTURES: &str = include_str!("fixtures/analytical.tsv");

fn verify(id: &str, left: &str, right: &str) {
    let row = FIXTURES
        .lines()
        .skip(1)
        .find(|line| line.split('\t').next() == Some(id))
        .unwrap();

    let expected: Vec<f64> = row
        .split('\t')
        .skip(1)
        .map(|value| value.parse::<f64>().unwrap())
        .collect();

    assert_eq!(expected.len(), FEATURE_COUNT);

    let forward = extract_features(left, right).unwrap();
    let reverse = extract_features(right, left).unwrap();

    for (index, expected) in expected.iter().enumerate() {
        for actual in [forward.as_array()[index], reverse.as_array()[index]] {
            let difference = (actual - expected).abs();

            assert!(
                difference <= FEATURE_PARITY_TOLERANCE,
                "{id} F{:02}: actual={actual}, expected={expected}, difference={difference}",
                index + 12,
            );
        }
    }
}

#[test]
fn a01_identifier_and_literal_normalization() {
    verify("A01", "x + 1", "y + 900");
}

#[test]
fn a02_operator_substitution() {
    verify("A02", "x + 1", "x - 1");
}

#[test]
fn a03_statement_multiplicity() {
    verify("A03", "pass", "pass\npass");
}

#[test]
fn a04_branch_to_loop_substitution() {
    verify("A04", "if x:\n    pass\n", "while x:\n    pass\n");
}

#[test]
fn a05_else_block_insertion() {
    verify(
        "A05",
        "if x:\n    pass\n",
        "if x:\n    pass\nelse:\n    pass\n",
    );
}

#[test]
fn a06_depth_change() {
    verify("A06", "pass", "if x:\n    pass\n");
}

#[test]
fn a07_statement_reordering() {
    verify("A07", "x = 1\npass", "pass\nx = 1");
}

#[test]
fn a08_literal_type_change() {
    verify("A08", "x = 1", "x = 1.0");
}

#[test]
fn analytical_fixture_schema() {
    let mut lines = FIXTURES.lines();

    let header: Vec<_> = lines.next().unwrap().split('\t').collect();

    assert_eq!(
        header,
        [
            "fixture", "F12", "F13", "F14", "F15", "F16", "F17", "F18", "F19",
            "F20", "F21", "F22",
        ]
    );

    let mut count = 0;

    for line in lines {
        let fields: Vec<_> = line.split('\t').collect();

        assert_eq!(fields.len(), FEATURE_COUNT + 1);

        count += 1;

        assert_eq!(fields[0], format!("A{count:02}"));

        for field in &fields[1..] {
            let value = field.parse::<f64>().unwrap();

            assert!(value.is_finite());
            assert!((0.0..=1.0).contains(&value));
        }
    }

    assert_eq!(count, 8);
}
