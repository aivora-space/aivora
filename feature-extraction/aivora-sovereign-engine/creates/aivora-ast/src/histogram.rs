use std::collections::BTreeMap;

use crate::error::{AstError, AstResult};

#[doc = "Deterministically ordered frequency distribution."]
pub type Histogram<K> = BTreeMap<K, u64>;

#[doc = "Canonical node label frequency distribution."]
pub type NodeHistogram = Histogram<String>;

#[doc = "Parent label, field label and child label."]
pub type EdgeSignature = (String, &'static str, String);

#[doc = "Canonical edge frequency distribution."]
pub type EdgeHistogram = Histogram<EdgeSignature>;

#[doc = "Three-node descending path with both grammatical fields."]
pub type PathSignature = (String, &'static str, String, &'static str, String);

#[doc = "Canonical three-node path frequency distribution."]
pub type PathHistogram = Histogram<PathSignature>;

#[doc = "Canonical node depth frequency distribution."]
pub type DepthHistogram = Histogram<usize>;

#[doc = "Ordered immediate structural signature of a canonical node."]
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalSignature {
    label: String,
    children: Vec<(&'static str, String)>,
}

impl LocalSignature {
    #[doc = "Creates an ordered local structural signature."]
    pub fn new(label: String, children: Vec<(&'static str, String)>) -> Self {
        Self { label, children }
    }

    #[doc = "Returns the canonical node label."]
    pub fn label(&self) -> &str {
        &self.label
    }

    #[doc = "Returns the ordered field and child label pairs."]
    pub fn children(&self) -> &[(&'static str, String)] {
        &self.children
    }
}

#[doc = "Canonical branch signature frequency distribution."]
pub type BranchHistogram = Histogram<LocalSignature>;

#[doc = "Canonical loop signature frequency distribution."]
pub type LoopHistogram = Histogram<LocalSignature>;

#[doc = "Canonical operator frequency distribution."]
pub type OperatorHistogram = Histogram<String>;

#[doc = "Increments a histogram entry with overflow checking."]
pub fn increment<K: Ord>(
    histogram: &mut Histogram<K>,
    key: K,
) -> AstResult<()> {
    let count = histogram.entry(key).or_insert(0);

    *count = count
        .checked_add(1)
        .ok_or(AstError::HistogramCountOverflow)?;

    Ok(())
}

#[doc = "Returns the total histogram frequency with overflow checking."]
pub fn total_frequency<K: Ord>(histogram: &Histogram<K>) -> AstResult<u64> {
    histogram.values().try_fold(0u64, |total, count| {
        total
            .checked_add(*count)
            .ok_or(AstError::HistogramCountOverflow)
    })
}

#[doc = "Identifies canonical branch nodes."]
pub fn is_branch(label: &str) -> bool {
    matches!(
        label,
        "If" | "IfExp" | "Match" | "Try" | "TryStar" | "ExceptHandler"
    )
}

#[doc = "Identifies canonical loop and comprehension nodes."]
pub fn is_loop(label: &str) -> bool {
    matches!(label, "For" | "AsyncFor" | "While" | "Comprehension")
}

#[doc = "Identifies the explicit AST-01 operator labels."]
pub fn is_operator(label: &str) -> bool {
    matches!(
        label,
        "Add"
            | "Sub"
            | "Mult"
            | "MatMult"
            | "Div"
            | "Mod"
            | "Pow"
            | "LShift"
            | "RShift"
            | "BitOr"
            | "BitXor"
            | "BitAnd"
            | "FloorDiv"
            | "And"
            | "Or"
            | "Invert"
            | "Not"
            | "UAdd"
            | "USub"
            | "Eq"
            | "NotEq"
            | "Lt"
            | "LtE"
            | "Gt"
            | "GtE"
            | "Is"
            | "IsNot"
            | "In"
            | "NotIn"
    )
}
