use aivora_ast::{
    AstError, CanonicalTree, MAX_CANONICAL_DEPTH, MAX_CANONICAL_NODES,
};

#[test]
fn canonical_module_root() {
    let tree = CanonicalTree::try_new().unwrap();

    assert_eq!(tree.root().index(), 0);
    assert_eq!(tree.node_count(), 1);
    assert_eq!(tree.max_depth(), 0);

    let root = tree.node(tree.root()).unwrap();

    assert_eq!(root.label(), "Module");
    assert_eq!(root.depth(), 0);
    assert!(root.is_leaf());
}

#[test]
fn analytical_binary_expression() {
    let mut tree = CanonicalTree::try_new().unwrap();

    let root = tree.root();
    let expr = tree.add_child(root, "body", "Expr").unwrap();
    let binop = tree.add_child(expr, "value", "BinOp").unwrap();

    let left = tree.add_child(binop, "left", "Name").unwrap();
    let op = tree.add_child(binop, "op", "Add").unwrap();

    let right = tree.add_child(binop, "right", "Constant:Int").unwrap();

    assert_eq!(tree.node_count(), 6);
    assert_eq!(tree.max_depth(), 3);

    let node = tree.node(binop).unwrap();
    let children = node.children();

    assert_eq!(children.len(), 3);
    assert_eq!(children[0].field(), "left");
    assert_eq!(children[1].field(), "op");
    assert_eq!(children[2].field(), "right");

    assert_eq!(children[0].child(), left);
    assert_eq!(children[1].child(), op);
    assert_eq!(children[2].child(), right);

    assert_eq!(tree.node(left).unwrap().depth(), 3);
    assert_eq!(tree.node(op).unwrap().label(), "Add");
    assert_eq!(tree.node(right).unwrap().label(), "Constant:Int");
}

#[test]
fn preserves_child_order() {
    let mut tree = CanonicalTree::try_new().unwrap();
    let root = tree.root();

    let first = tree.add_child(root, "body", "Assign").unwrap();
    let second = tree.add_child(root, "body", "Return").unwrap();
    let third = tree.add_child(root, "body", "Pass").unwrap();

    let children = tree.node(root).unwrap().children();

    assert_eq!(children[0].child(), first);
    assert_eq!(children[1].child(), second);
    assert_eq!(children[2].child(), third);
}

#[test]
fn parent_precedes_children() {
    let mut tree = CanonicalTree::try_new().unwrap();
    let root = tree.root();

    let parent = tree.add_child(root, "body", "If").unwrap();
    tree.add_child(parent, "test", "Name").unwrap();
    tree.add_child(parent, "body", "Pass").unwrap();

    for (id, node) in tree.iter() {
        for edge in node.children() {
            assert!(id.index() < edge.child().index());
        }
    }
}

#[test]
fn rejects_empty_field() {
    let mut tree = CanonicalTree::try_new().unwrap();

    let result = tree.add_child(tree.root(), "", "Name");

    assert!(matches!(result, Err(AstError::InvalidTree)));
    assert_eq!(tree.node_count(), 1);
}

#[test]
fn rejects_empty_label() {
    let mut tree = CanonicalTree::try_new().unwrap();

    let result = tree.add_child(tree.root(), "body", "");

    assert!(matches!(result, Err(AstError::InvalidTree)));
    assert_eq!(tree.node_count(), 1);
}

#[test]
fn supports_owned_labels() {
    let mut tree = CanonicalTree::try_new().unwrap();

    let child = tree
        .add_child(tree.root(), "level", String::from("ImportLevel:2"))
        .unwrap();

    assert_eq!(tree.node(child).unwrap().label(), "ImportLevel:2");
}

#[test]
fn depth_limit_boundary() {
    let mut tree = CanonicalTree::try_new().unwrap();
    let mut parent = tree.root();

    for _ in 0..MAX_CANONICAL_DEPTH {
        parent = tree.add_child(parent, "body", "If").unwrap();
    }

    assert_eq!(tree.max_depth(), MAX_CANONICAL_DEPTH);

    let result = tree.add_child(parent, "body", "Pass");

    assert!(matches!(result, Err(AstError::DepthLimitExceeded)));

    assert_eq!(tree.node_count(), MAX_CANONICAL_DEPTH + 1);
}

#[test]
fn node_limit_boundary() {
    let mut tree = CanonicalTree::try_new().unwrap();
    let root = tree.root();

    for _ in 1..MAX_CANONICAL_NODES {
        tree.add_child(root, "body", "Pass").unwrap();
    }

    assert_eq!(tree.node_count(), MAX_CANONICAL_NODES);

    let result = tree.add_child(root, "body", "Pass");

    assert!(matches!(result, Err(AstError::NodeLimitExceeded)));

    assert_eq!(tree.node_count(), MAX_CANONICAL_NODES);
}

#[test]
fn reverse_iteration_contract() {
    let mut tree = CanonicalTree::try_new().unwrap();
    let root = tree.root();

    tree.add_child(root, "body", "Pass").unwrap();

    let mut nodes = tree.iter().rev();

    assert_eq!(nodes.len(), 2);
    assert_eq!(nodes.next().unwrap().1.label(), "Pass");
    assert_eq!(nodes.next().unwrap().1.label(), "Module");
    assert!(nodes.next().is_none());
}
