use std::collections::BTreeSet;

use crate::error::{AstError, AstResult};
use crate::fingerprint::{Fingerprint, compute_fingerprints};
use crate::histogram::{
    BranchHistogram, DepthHistogram, EdgeHistogram, LocalSignature,
    LoopHistogram, NodeHistogram, OperatorHistogram, PathHistogram, increment,
    is_branch, is_loop, is_operator,
};
use crate::node::{CanonicalNode, CanonicalTree};
use crate::parser::{parse_module, parse_module_bytes};

#[doc = "Complete statistical representation of an AST-01 canonical tree."]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuralProfile {
    nodes: NodeHistogram,
    edges: EdgeHistogram,
    subtrees: BTreeSet<Fingerprint>,
    paths: PathHistogram,
    depths: DepthHistogram,
    branches: BranchHistogram,
    loops: LoopHistogram,
    operators: OperatorHistogram,
    node_count: u64,
    max_depth: u64,
}

impl StructuralProfile {
    #[doc = "Returns the canonical node frequency distribution."]
    pub const fn nodes(&self) -> &NodeHistogram {
        &self.nodes
    }

    #[doc = "Returns the canonical edge frequency distribution."]
    pub const fn edges(&self) -> &EdgeHistogram {
        &self.edges
    }

    #[doc = "Returns the set of unique subtree fingerprints."]
    pub const fn subtrees(&self) -> &BTreeSet<Fingerprint> {
        &self.subtrees
    }

    #[doc = "Returns the three-node path frequency distribution."]
    pub const fn paths(&self) -> &PathHistogram {
        &self.paths
    }

    #[doc = "Returns the node depth frequency distribution."]
    pub const fn depths(&self) -> &DepthHistogram {
        &self.depths
    }

    #[doc = "Returns the local branch signature distribution."]
    pub const fn branches(&self) -> &BranchHistogram {
        &self.branches
    }

    #[doc = "Returns the local loop signature distribution."]
    pub const fn loops(&self) -> &LoopHistogram {
        &self.loops
    }

    #[doc = "Returns the explicit operator frequency distribution."]
    pub const fn operators(&self) -> &OperatorHistogram {
        &self.operators
    }

    #[doc = "Returns the total canonical node count."]
    pub const fn node_count(&self) -> u64 {
        self.node_count
    }

    #[doc = "Returns the maximum canonical tree depth."]
    pub const fn max_depth(&self) -> u64 {
        self.max_depth
    }
}

fn local_signature(
    tree: &CanonicalTree,
    node: &CanonicalNode,
) -> AstResult<LocalSignature> {
    let mut children = Vec::new();

    children.try_reserve_exact(node.children().len())?;

    for edge in node.children() {
        let child = tree.node(edge.child()).ok_or(AstError::InvalidTree)?;

        children.push((edge.field(), child.label().to_owned()));
    }

    Ok(LocalSignature::new(node.label().to_owned(), children))
}

#[doc = "Builds a complete structural profile from a canonical tree."]
pub fn build_profile(tree: &CanonicalTree) -> AstResult<StructuralProfile> {
    let mut profile = StructuralProfile {
        nodes: NodeHistogram::new(),
        edges: EdgeHistogram::new(),
        subtrees: compute_fingerprints(tree)?.into_iter().collect(),
        paths: PathHistogram::new(),
        depths: DepthHistogram::new(),
        branches: BranchHistogram::new(),
        loops: LoopHistogram::new(),
        operators: OperatorHistogram::new(),
        node_count: u64::try_from(tree.node_count())
            .map_err(|_| AstError::InvalidTree)?,
        max_depth: u64::try_from(tree.max_depth())
            .map_err(|_| AstError::InvalidTree)?,
    };

    for (_, node) in tree.iter() {
        let label = node.label();

        increment(&mut profile.nodes, label.to_owned())?;

        increment(&mut profile.depths, node.depth())?;

        if is_branch(label) {
            increment(&mut profile.branches, local_signature(tree, node)?)?;
        }

        if is_loop(label) {
            increment(&mut profile.loops, local_signature(tree, node)?)?;
        }

        if is_operator(label) {
            increment(&mut profile.operators, label.to_owned())?;
        }

        for edge in node.children() {
            let child = tree.node(edge.child()).ok_or(AstError::InvalidTree)?;

            increment(
                &mut profile.edges,
                (label.to_owned(), edge.field(), child.label().to_owned()),
            )?;

            for next_edge in child.children() {
                let grandchild = tree
                    .node(next_edge.child())
                    .ok_or(AstError::InvalidTree)?;

                increment(
                    &mut profile.paths,
                    (
                        label.to_owned(),
                        edge.field(),
                        child.label().to_owned(),
                        next_edge.field(),
                        grandchild.label().to_owned(),
                    ),
                )?;
            }
        }
    }

    Ok(profile)
}

#[doc = "Parses Python source and constructs its structural profile."]
pub fn build_profile_from_source(source: &str) -> AstResult<StructuralProfile> {
    let tree = parse_module(source)?;

    build_profile(&tree)
}

#[doc = "Parses UTF-8 Python bytes and constructs their structural profile."]
pub fn build_profile_from_bytes(source: &[u8]) -> AstResult<StructuralProfile> {
    let tree = parse_module_bytes(source)?;

    build_profile(&tree)
}
