use sha2::{Digest, Sha256};

use crate::error::{AstError, AstResult};
use crate::node::CanonicalTree;

#[doc = "Size of a SHA-256 structural fingerprint in bytes."]
pub const FINGERPRINT_BYTES: usize = 32;

#[doc = "Domain separator for AST-01 structural fingerprints."]
pub const FINGERPRINT_DOMAIN: &[u8] = b"AST-01\0";

#[doc = "Binary SHA-256 fingerprint of a canonical rooted subtree."]
pub type Fingerprint = [u8; FINGERPRINT_BYTES];

fn update_length(hasher: &mut Sha256, length: usize) -> AstResult<()> {
    let length = u32::try_from(length).map_err(|_| AstError::InvalidTree)?;

    hasher.update(length.to_le_bytes());

    Ok(())
}

fn update_label(hasher: &mut Sha256, label: &str) -> AstResult<()> {
    update_length(hasher, label.len())?;
    hasher.update(label.as_bytes());

    Ok(())
}

#[doc = "Computes one SHA-256 subtree fingerprint per canonical node in arena order."]
pub fn compute_fingerprints(
    tree: &CanonicalTree,
) -> AstResult<Vec<Fingerprint>> {
    let mut fingerprints = Vec::new();

    fingerprints.try_reserve_exact(tree.node_count())?;
    fingerprints.resize(tree.node_count(), [0; FINGERPRINT_BYTES]);

    for (id, node) in tree.iter().rev() {
        let mut hasher = Sha256::new();

        hasher.update(FINGERPRINT_DOMAIN);

        update_label(&mut hasher, node.label())?;
        update_length(&mut hasher, node.children().len())?;

        for edge in node.children() {
            let child_index = edge.child().index();

            if child_index <= id.index() {
                return Err(AstError::InvalidTree);
            }

            let child_hash =
                fingerprints.get(child_index).ok_or(AstError::InvalidTree)?;

            update_label(&mut hasher, edge.field())?;
            hasher.update(child_hash);
        }

        fingerprints[id.index()] = hasher.finalize().into();
    }

    Ok(fingerprints)
}

#[doc = "Computes the fingerprint of the complete canonical module."]
pub fn root_fingerprint(tree: &CanonicalTree) -> AstResult<Fingerprint> {
    let fingerprints = compute_fingerprints(tree)?;

    fingerprints.first().copied().ok_or(AstError::InvalidTree)
}
