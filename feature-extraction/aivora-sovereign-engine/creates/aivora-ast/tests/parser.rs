use aivora_ast::{
    AstError, MAX_CANONICAL_DEPTH, MAX_CANONICAL_NODES, MAX_SOURCE_BYTES,
    PARSER_VERSION, parse_python, parse_python_bytes,
};

#[test]
fn parser_metadata() {
    assert_eq!(PARSER_VERSION, "0.4.0");
    assert_eq!(MAX_SOURCE_BYTES, 65_536);
    assert_eq!(MAX_CANONICAL_NODES, 65_536);
    assert_eq!(MAX_CANONICAL_DEPTH, 256);
}

#[test]
fn valid_assignment() {
    let module = parse_python("x = 10").unwrap();
    assert_eq!(module.len(), 1);
    assert!(module[0].is_assign_stmt());
}

#[test]
fn valid_function() {
    let source = "def square(x):\n    return x * x\n";
    let module = parse_python(source).unwrap();

    assert_eq!(module.len(), 1);
    assert!(module[0].is_function_def_stmt());
}

#[test]
fn valid_unicode() {
    assert!(parse_python("nombre = 'México'").is_ok());
}

#[test]
fn valid_multiple_statements() {
    let module = parse_python("x = 1\ny = 2\n").unwrap();
    assert_eq!(module.len(), 2);
}

#[test]
fn invalid_syntax() {
    let error = parse_python("def broken(").unwrap_err();

    assert!(matches!(error, AstError::InvalidSyntax(_)));
    assert_eq!(error.code(), "invalid_syntax");
}

#[test]
fn empty_source() {
    let error = parse_python("").unwrap_err();

    assert!(matches!(error, AstError::EmptySource));
    assert_eq!(error.code(), "empty_source");
}

#[test]
fn whitespace_only_source() {
    let error = parse_python(" \n\t").unwrap_err();
    assert!(matches!(error, AstError::EmptySource));
}

#[test]
fn empty_module() {
    let error = parse_python("# comment\n").unwrap_err();

    assert!(matches!(error, AstError::EmptyModule));
    assert_eq!(error.code(), "empty_module");
}

#[test]
fn source_size_boundary() {
    let source = format!("x = 1\n#{}", "a".repeat(MAX_SOURCE_BYTES - 7));

    assert_eq!(source.len(), MAX_SOURCE_BYTES);
    assert!(parse_python(&source).is_ok());
}

#[test]
fn oversized_source() {
    let source = "x".repeat(MAX_SOURCE_BYTES + 1);
    let error = parse_python(&source).unwrap_err();

    assert!(matches!(error, AstError::InvalidSource(_)));
    assert_eq!(error.code(), "invalid_source");
}

#[test]
fn invalid_utf8() {
    let source = [0xff, 0xfe];
    let error = parse_python_bytes(&source).unwrap_err();

    assert!(matches!(error, AstError::InvalidSource(_)));
}

#[test]
fn bytes_and_text_parity() {
    let source = "x = 1\n";

    let text_module = parse_python(source).unwrap();
    let bytes_module = parse_python_bytes(source.as_bytes()).unwrap();

    assert_eq!(text_module, bytes_module);
}

#[test]
fn valid_match_statement() {
    let source = "match x:\n    case 1:\n        pass\n";
    let module = parse_python(source).unwrap();

    assert!(module[0].is_match_stmt());
}

#[test]
fn valid_try_star_statement() {
    let source = "try:\n    pass\nexcept* Exception:\n    pass\n";
    let module = parse_python(source).unwrap();

    assert!(module[0].is_try_star_stmt());
}

#[test]
fn parsing_does_not_execute_source() {
    let source = "raise RuntimeError('not executed')";
    assert!(parse_python(source).is_ok());
}
