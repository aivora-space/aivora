use std::borrow::Cow;

use crate::error::{AstError, AstResult};
use crate::parser::{MAX_CANONICAL_DEPTH, MAX_CANONICAL_NODES};

#[doc = "Index identifying a node within a canonical tree."]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(usize);

impl NodeId {
    #[doc = "Returns the underlying node index."]
    pub const fn index(self) -> usize {
        self.0
    }
}

#[doc = "An ordered field-labelled edge to a child node."]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalEdge {
    field: &'static str,
    child: NodeId,
}

impl CanonicalEdge {
    #[doc = "Returns the grammatical field label."]
    pub const fn field(&self) -> &'static str {
        self.field
    }

    #[doc = "Returns the child node identifier."]
    pub const fn child(&self) -> NodeId {
        self.child
    }
}

#[doc = "A node in the canonical structural representation."]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalNode {
    label: Cow<'static, str>,
    depth: usize,
    children: Vec<CanonicalEdge>,
}

impl CanonicalNode {
    #[doc = "Returns the canonical node label."]
    pub fn label(&self) -> &str {
        self.label.as_ref()
    }

    #[doc = "Returns the node depth relative to the module root."]
    pub const fn depth(&self) -> usize {
        self.depth
    }

    #[doc = "Returns the ordered child edges."]
    pub fn children(&self) -> &[CanonicalEdge] {
        &self.children
    }

    #[doc = "Returns whether the node has no children."]
    pub fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }
}

#[doc = "An arena-backed rooted and ordered canonical structural tree."]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalTree {
    nodes: Vec<CanonicalNode>,
    max_depth: usize,
}

impl CanonicalTree {
    #[doc = "Creates a tree containing only the canonical module root."]
    pub fn try_new() -> AstResult<Self> {
        let mut nodes = Vec::new();
        nodes.try_reserve(1)?;

        nodes.push(CanonicalNode {
            label: Cow::Borrowed("Module"),
            depth: 0,
            children: Vec::new(),
        });

        Ok(Self {
            nodes,
            max_depth: 0,
        })
    }

    #[doc = "Returns the canonical module root identifier."]
    pub const fn root(&self) -> NodeId {
        NodeId(0)
    }

    #[doc = "Returns the node identified by the supplied index."]
    pub fn node(&self, id: NodeId) -> Option<&CanonicalNode> {
        self.nodes.get(id.index())
    }

    #[doc = "Returns all nodes in arena insertion order."]
    pub fn nodes(&self) -> &[CanonicalNode] {
        &self.nodes
    }

    #[doc = "Returns the total number of canonical nodes."]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[doc = "Returns the maximum canonical tree depth."]
    pub const fn max_depth(&self) -> usize {
        self.max_depth
    }

    #[doc = "Iterates over node identities and nodes in arena order."]
    pub fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = (NodeId, &CanonicalNode)> + DoubleEndedIterator
    {
        self.nodes
            .iter()
            .enumerate()
            .map(|(index, node)| (NodeId(index), node))
    }

    #[doc = "Appends a new child while enforcing tree resource limits."]
    pub fn add_child(
        &mut self,
        parent: NodeId,
        field: &'static str,
        label: impl Into<Cow<'static, str>>,
    ) -> AstResult<NodeId> {
        let label = label.into();

        if field.is_empty() || label.is_empty() {
            return Err(AstError::InvalidTree);
        }

        let parent_node = self
            .nodes
            .get(parent.index())
            .ok_or(AstError::InvalidTree)?;

        let depth = parent_node.depth + 1;

        if depth > MAX_CANONICAL_DEPTH {
            return Err(AstError::DepthLimitExceeded);
        }

        if self.nodes.len() >= MAX_CANONICAL_NODES {
            return Err(AstError::NodeLimitExceeded);
        }

        self.nodes.try_reserve(1)?;

        self.nodes[parent.index()].children.try_reserve(1)?;

        let child = NodeId(self.nodes.len());

        self.nodes.push(CanonicalNode {
            label,
            depth,
            children: Vec::new(),
        });

        self.nodes[parent.index()]
            .children
            .push(CanonicalEdge { field, child });

        self.max_depth = self.max_depth.max(depth);

        Ok(child)
    }
}
