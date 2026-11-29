use aivora_lexer::{validate_source, validate_source_bytes};
use rustpython_parser::{Parse, ast};

use crate::error::{AstError, AstResult};

#[doc = "Version of the canonical Python syntax parser."]
pub const PARSER_VERSION: &str = "0.4.0";

#[doc = "Maximum number of nodes in a canonical structural tree."]
pub const MAX_CANONICAL_NODES: usize = 65_536;

#[doc = "Maximum permitted canonical tree depth."]
pub const MAX_CANONICAL_DEPTH: usize = 256;

#[doc = "Parses validated Python source into a nonempty module without execution. This function does not enforce canonical tree limits or provide process isolation."]
pub fn parse_python(source: &str) -> AstResult<ast::Suite> {
    validate_source(source)?;

    if source.trim().is_empty() {
        return Err(AstError::EmptySource);
    }

    let module = ast::Suite::parse(source, "<snippet>")
        .map_err(|error| AstError::InvalidSyntax(error.to_string()))?;

    if module.is_empty() {
        return Err(AstError::EmptyModule);
    }

    Ok(module)
}

#[doc = "Validates UTF-8 source bytes and parses a nonempty Python module."]
pub fn parse_python_bytes(source: &[u8]) -> AstResult<ast::Suite> {
    let source = validate_source_bytes(source)?;
    parse_python(source)
}

#[doc = "Parses Python source and projects its AST into the canonical structural tree."]
pub fn parse_module(source: &str) -> AstResult<crate::node::CanonicalTree> {
    let suite = parse_python(source)?;
    crate::traversal::project_suite(&suite)
}

#[doc = "Parses UTF-8 source bytes into the canonical structural tree."]
pub fn parse_module_bytes(
    source: &[u8],
) -> AstResult<crate::node::CanonicalTree> {
    let suite = parse_python_bytes(source)?;
    crate::traversal::project_suite(&suite)
}
