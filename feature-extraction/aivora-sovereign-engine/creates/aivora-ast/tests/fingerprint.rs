use aivora_ast::{
    CanonicalTree, FINGERPRINT_BYTES, FINGERPRINT_DOMAIN, Fingerprint,
    compute_fingerprints, parse_module, root_fingerprint,
};

fn to_hex(hash: &Fingerprint) -> String {
    use std::fmt::Write;

    let mut result = String::with_capacity(64);

    for byte in hash {
        write!(&mut result, "{byte:02x}").unwrap();
    }

    result
}

#[test]
fn fingerprint_metadata() {
    assert_eq!(FINGERPRINT_BYTES, 32);
    assert_eq!(FINGERPRINT_DOMAIN, b"AST-01\0");
    assert_eq!(core::mem::size_of::<Fingerprint>(), 32);
}

#[test]
fn independent_analytical_fixture() {
    let tree = parse_module("x + 1").unwrap();
    let fingerprints = compute_fingerprints(&tree).unwrap();

    let expected = [
        "cda52df1aeb76ba98b6f9df4bef96a62aae6885ff9605b2162ecaffd6c59c203",
        "46bf86b58b9f057edc67e4e12b279f7ea7831a5e9340c4f7df6e8f3ed51c71b9",
        "0030bfdeb9dc713b77f3194572e0c311a71523c9972401b5dccc0856f727e719",
        "a0234212454363c3dd6a654935c0f0b4d0d75c9c3168859018163c29a94cffc0",
        "2d7b59ded9f18bcc3a86f96374af957715ab6bcf5481d696d8caff92f5dead28",
        "3f61ab21b3148f67d20ffdf93b27a520ba12c099d598b3b624ee0cc84f8bf37d",
    ];

    assert_eq!(fingerprints.len(), expected.len());

    for (actual, expected) in fingerprints.iter().zip(expected) {
        assert_eq!(to_hex(actual), expected);
    }
}

#[test]
fn independent_empty_root_fixture() {
    let tree = CanonicalTree::try_new().unwrap();

    assert_eq!(
        to_hex(&root_fingerprint(&tree).unwrap()),
        "ba2e1087433214f64418fd37663fd9dd554cd2f54c84b7230096c441cb00d95f"
    );
}

#[test]
fn root_fingerprint_consistency() {
    let tree = parse_module("x + 1").unwrap();
    let fingerprints = compute_fingerprints(&tree).unwrap();

    assert_eq!(
        root_fingerprint(&tree).unwrap(),
        fingerprints[tree.root().index()]
    );
}

#[test]
fn normalization_invariance() {
    let first = parse_module("x + 1").unwrap();
    let second = parse_module("y + 900").unwrap();

    assert_eq!(
        compute_fingerprints(&first).unwrap(),
        compute_fingerprints(&second).unwrap()
    );
}

#[test]
fn operator_sensitivity() {
    let first = parse_module("x + 1").unwrap();
    let second = parse_module("x - 1").unwrap();

    assert_ne!(
        root_fingerprint(&first).unwrap(),
        root_fingerprint(&second).unwrap()
    );
}

#[test]
fn constant_type_sensitivity() {
    let first = parse_module("x + 1").unwrap();
    let second = parse_module("x + 1.0").unwrap();

    assert_ne!(
        root_fingerprint(&first).unwrap(),
        root_fingerprint(&second).unwrap()
    );
}

#[test]
fn child_order_sensitivity() {
    let first = parse_module("x + 1").unwrap();
    let second = parse_module("1 + x").unwrap();

    assert_ne!(
        root_fingerprint(&first).unwrap(),
        root_fingerprint(&second).unwrap()
    );
}

#[test]
fn field_label_sensitivity() {
    let mut first = CanonicalTree::try_new().unwrap();
    let mut second = CanonicalTree::try_new().unwrap();

    first.add_child(first.root(), "left", "Name").unwrap();
    second.add_child(second.root(), "right", "Name").unwrap();

    assert_ne!(
        root_fingerprint(&first).unwrap(),
        root_fingerprint(&second).unwrap()
    );
}

#[test]
fn repeated_subtree_identity() {
    let tree = parse_module("pass\npass").unwrap();
    let fingerprints = compute_fingerprints(&tree).unwrap();

    assert_eq!(fingerprints.len(), 3);
    assert_eq!(fingerprints[1], fingerprints[2]);

    assert_eq!(
        to_hex(&fingerprints[1]),
        "89cfe951d16f240f6913282de2550194f92d7194116b6ae393d24ea78900691e"
    );
}

#[test]
fn subtree_multiplicity_sensitivity() {
    let first = parse_module("pass").unwrap();
    let second = parse_module("pass\npass").unwrap();

    assert_ne!(
        root_fingerprint(&first).unwrap(),
        root_fingerprint(&second).unwrap()
    );
}

#[test]
fn fingerprint_determinism() {
    let tree =
        parse_module("def f(x):\n    return [y * 2 for y in x]\n").unwrap();

    let expected = compute_fingerprints(&tree).unwrap();

    for _ in 0..32 {
        assert_eq!(compute_fingerprints(&tree).unwrap(), expected);
    }
}
