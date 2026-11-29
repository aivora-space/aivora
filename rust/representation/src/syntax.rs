use rustpython_parser::{ast, Parse};

pub const MAX_SOURCE_BYTES: usize = 65_536;

#[derive(Debug, PartialEq, Eq)]
pub enum SyntaxError {
    EmptySource,
    SourceTooLarge,
    EmptyModule,
    InvalidSyntax(String),
}

pub fn parse_python(source: &str) -> Result<ast::Suite, SyntaxError> {
    if source.len() > MAX_SOURCE_BYTES {
        return Err(SyntaxError::SourceTooLarge);
    }

    if source.trim().is_empty() {
        return Err(SyntaxError::EmptySource);
    }

    let tree = ast::Suite::parse(source, "<snippet>")
        .map_err(|err| SyntaxError::InvalidSyntax(err.to_string()))?;

    if tree.is_empty() {
        return Err(SyntaxError::EmptyModule);
    }

    Ok(tree)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_assignment() {
        assert!(parse_python("x = 10").is_ok());
    }

    #[test]
    fn valid_function() {
        let source = "def square(x):\n    return x * x\n";
        assert!(parse_python(source).is_ok());
    }

    #[test]
    fn invalid_syntax() {
        assert!(matches!(
            parse_python("def broken("),
            Err(SyntaxError::InvalidSyntax(_))
        ));
    }

    #[test]
    fn empty_source() {
        assert!(matches!(
            parse_python("  \n\t"),
            Err(SyntaxError::EmptySource)
        ));
    }

    #[test]
    fn comments_only() {
        assert!(matches!(
            parse_python("# comment\n"),
            Err(SyntaxError::EmptyModule)
        ));
    }

    #[test]
    fn oversized_source() {
        let source = "x".repeat(MAX_SOURCE_BYTES + 1);
        assert!(matches!(
            parse_python(&source),
            Err(SyntaxError::SourceTooLarge)
        ));
    }

    #[test]
    fn unicode_source() {
        assert!(parse_python("nombre = 'México'").is_ok());
    }
}
