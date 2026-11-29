//! Native scanner for the canonical Aivora lexical representation.
//!
//! Aivora AI - Sovereign Engine / Research Division
//!
//! # Specification
//!
//! Implements the recognition and line metadata contract in LEX-01.
//! Recognition is Python-inspired, not a substitute for a parser.
//! The grammar module owns token boundaries and vocabulary; this module
//! owns traversal, string bodies, comments and representation storage.
//!
//! # Memory and execution
//!
//! The source is borrowed. Tokens contain slices into that source;
//! only token and line descriptor vectors allocate memory. Vector
//! growth uses fallible reservations. No Python code is executed.
//! The scanner introduces no dependencies beyond the grammar module.
//!
//! # Lexical lines
//!
//! LF, CR and CRLF outside strings terminate lexical lines. CRLF is
//! consumed atomically. Empty and comment-only lines are omitted.
//! Leading spaces, tabs and form feeds contribute 1, 4 and 1 units.
//! Newlines consumed inside strings do not terminate lexical lines.
//! Bracket nesting and explicit continuations outside strings do not
//! suppress line boundaries; these are lexical, not Python logical lines.
//!
//! # String policy
//!
//! Supported prefixes are included in the borrowed string lexeme.
//! Raw and ordinary strings both use backslash to protect the next
//! scalar from delimiter recognition. This is boundary recognition,
//! not escape decoding. Escaped CRLF is consumed as a single unit.
//! Unescaped newline terminates an incomplete single-delimited string;
//! triple-delimited strings can extend through EOF. Formatted strings
//! are opaque: nested interpolation and reused quotes are not parsed.
//!
//! # Complexity
//!
//! For n source bytes, t tokens and l nonempty lexical lines, traversal
//! takes amortized O(n) time with O(t + l) descriptor storage and O(1)
//! auxiliary scanner state. Grammar vocabulary and Unicode tables are
//! fixed. These are analytical bounds, not benchmark results.

use crate::error::{LexerResult, validate_source, validate_source_bytes};
use crate::grammar::{self, StringOpening};
use crate::representation::{LexicalLine, LexicalRepresentation};
use crate::token::{Token, TokenKind};

/// Scans a validated UTF-8 source fragment into borrowed tokens and lines.
///
/// Empty, whitespace-only and comment-only inputs are accepted.
/// The original byte count includes ignored comments and whitespace.
///
/// # Errors
///
/// Returns an error for oversized input, failed fallible reservations,
/// or invalid representation construction. Syntax is not validated.
///
/// # Examples
///
/// ```
/// use aivora_lexer::tokenize;
/// let result = tokenize("return café + 1e-3").unwrap();
/// let expected: [&[u8]; 4] = [b"return", b"IDENT", b"+", b"NUMBER"];
/// assert!(result.normalized_tokens().eq(expected));
/// assert_eq!(result.line_count(), 1);
/// ```
pub fn tokenize(source: &str) -> LexerResult<LexicalRepresentation<'_>> {
    validate_source(source)?;
    Scanner::new(source).scan()
}

/// Validates a byte buffer and scans it without copying its contents.
///
/// Size validation precedes UTF-8 validation. Both public entry points
/// use the same scanner and produce identical representations.
///
/// # Errors
///
/// Returns an error for invalid UTF-8, oversized input, failed fallible
/// reservations or invalid representation construction.
///
/// # Examples
///
/// ```
/// use aivora_lexer::{LexerError, tokenize_bytes};
/// assert!(matches!(tokenize_bytes(&[0xff]), Err(LexerError::InvalidUtf8(_))));
/// assert_eq!(tokenize_bytes(b"x = .5").unwrap().token_count(), 3);
/// ```
pub fn tokenize_bytes(source: &[u8]) -> LexerResult<LexicalRepresentation<'_>> {
    Scanner::new(validate_source_bytes(source)?).scan()
}

/// Mutable traversal state over an immutable UTF-8 source.
///
/// The position is always a character boundary. Completed line ranges
/// partition the emitted tokens before `line_start`. Each scan iteration
/// consumes a nonempty prefix or propagates an error.
struct Scanner<'src> {
    source: &'src str,
    position: usize,
    tokens: Vec<Token<'src>>,
    lines: Vec<LexicalLine>,
    line_start: usize,
    indentation: u32,
}

impl<'src> Scanner<'src> {
    /// Constructs scanner state without allocating descriptor storage.
    fn new(source: &'src str) -> Self {
        Self {
            source,
            position: 0,
            tokens: Vec::new(),
            lines: Vec::new(),
            line_start: 0,
            indentation: 0,
        }
    }

    /// Traverses the source and validates the completed representation.
    fn scan(mut self) -> LexerResult<LexicalRepresentation<'src>> {
        while self.position < self.source.len() {
            let remaining = &self.source.as_bytes()[self.position..];
            let byte = remaining[0];
            let newline = newline_length(remaining);
            if newline != 0 {
                self.finish_line()?;
                self.position += newline;
            } else if grammar::is_inline_whitespace(byte) {
                if self.tokens.len() == self.line_start {
                    self.indentation += grammar::indentation_width(byte);
                }
                self.position += 1;
            } else if grammar::is_comment_start(byte) {
                self.consume_comment();
            } else {
                self.consume_token()?;
            }
        }
        self.finish_line()?;
        Ok(LexicalRepresentation::try_new(
            self.source.len(),
            self.tokens,
            self.lines,
        )?)
    }

    /// Skips comment bytes up to, but not including, the line ending.
    /// ASCII CR and LF cannot occur inside a UTF-8 multibyte scalar.
    fn consume_comment(&mut self) {
        let remaining = &self.source.as_bytes()[self.position..];
        self.position += remaining
            .iter()
            .position(|&byte| grammar::is_line_ending(byte))
            .unwrap_or(remaining.len());
    }

    /// Recognizes a token and reserves descriptor space before emission.
    fn consume_token(&mut self) -> LexerResult<()> {
        let remaining = &self.source[self.position..];
        let (kind, length) = recognize(remaining);
        debug_assert!(length > 0 && remaining.is_char_boundary(length));
        let token = Token::new(kind, &remaining.as_bytes()[..length]);
        if self.tokens.len() == self.tokens.capacity() {
            self.tokens.try_reserve(1)?;
        }
        self.tokens.push(token);
        self.position += length;
        Ok(())
    }

    /// Records nonempty lines and resets the indentation accumulator.
    fn finish_line(&mut self) -> LexerResult<()> {
        let end = self.tokens.len();
        if let Some(line) =
            LexicalLine::new(self.line_start, end, self.indentation)
        {
            if self.lines.len() == self.lines.capacity() {
                self.lines.try_reserve(1)?;
            }
            self.lines.push(line);
        }
        self.line_start = end;
        self.indentation = 0;
        Ok(())
    }
}

/// Recognizes one token from a nonempty UTF-8 suffix.
///
/// Prefix-aware strings precede identifiers; numbers precede symbols
/// so that a leading decimal point is not incorrectly split.
/// All returned lengths count bytes and end on a character boundary.
fn recognize(input: &str) -> (TokenKind, usize) {
    let bytes = input.as_bytes();
    if let Some(opening) = grammar::string_opening(bytes) {
        return (TokenKind::String, string_length(input, opening));
    }
    let number = grammar::number_length(bytes);
    if number != 0 {
        return (TokenKind::Number, number);
    }
    let identifier = grammar::identifier_length(input);
    if identifier != 0 {
        return (
            grammar::classify_identifier(&bytes[..identifier]),
            identifier,
        );
    }
    let symbol = grammar::symbol_length(input);
    (grammar::classify_symbol(&bytes[..symbol]), symbol)
}

/// Returns the length of a line ending at the start of a byte slice.
fn newline_length(input: &[u8]) -> usize {
    match input {
        [b'\r', b'\n', ..] => 2,
        [b'\r' | b'\n', ..] => 1,
        _ => 0,
    }
}

/// Recognizes the entire string token, including prefix and delimiters.
///
/// The opening has already been validated by the grammar module.
/// No interpolation, decoding or value construction is performed.
fn string_length(input: &str, opening: StringOpening) -> usize {
    let bytes = input.as_bytes();
    let quotes = [opening.quote(); 3];
    let delimiter = &quotes[..opening.delimiter_len()];
    let mut end = opening.byte_len();
    while end < bytes.len() {
        let remaining = &bytes[end..];
        if remaining.starts_with(delimiter) {
            return end + delimiter.len();
        }
        if grammar::is_escape_marker(remaining[0]) {
            end += 1;
            let escaped = &input[end..];
            let newline = newline_length(escaped.as_bytes());
            if newline != 0 {
                end += newline;
            } else if let Some(ch) = escaped.chars().next() {
                end += ch.len_utf8();
            }
            continue;
        }
        if delimiter.len() == 1 && newline_length(remaining) != 0 {
            return end;
        }
        // ASCII fast path; decode only non-ASCII scalar boundaries.
        if remaining[0].is_ascii() {
            end += 1;
        } else {
            end += input[end..].chars().next().map_or(0, char::len_utf8);
        }
    }
    end
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{LexerError, MAX_SOURCE_BYTES};

    /// Checks exact projections and byte counts against independent fixtures.
    fn projections(source: &str, raw: &[&[u8]], normalized: &[&[u8]]) {
        let result = tokenize(source).unwrap();
        assert!(result.raw_tokens().eq(raw.iter().copied()), "{source:?}");
        assert!(result.normalized_tokens().eq(normalized.iter().copied()));
        assert_eq!(result.source_byte_len(), source.len());
        coverage(source, &result);
    }

    /// Checks complete line coverage and borrowed UTF-8 token boundaries.
    fn coverage(source: &str, result: &LexicalRepresentation<'_>) {
        let mut next = 0;
        for line in result.lines() {
            assert_eq!(line.start(), next);
            assert!(line.end() > next);
            next = line.end();
            assert!(next <= result.token_count());
        }
        assert_eq!(next, result.token_count());
        let base = source.as_ptr() as usize;
        let mut previous_end = 0;
        for token in result.tokens() {
            let lexeme = token.lexeme();
            let start = (lexeme.as_ptr() as usize).checked_sub(base).unwrap();
            let end = start + lexeme.len();
            assert!(start >= previous_end && end <= source.len());
            assert!(!lexeme.is_empty());
            assert!(source.is_char_boundary(start));
            assert!(source.is_char_boundary(end));
            assert_eq!(lexeme, &source.as_bytes()[start..end]);
            previous_end = end;
        }
    }

    #[test]
    fn ignored_inputs() {
        for source in ["", " \t\r\n\x0c", "# café", "\n # x\r\n"] {
            projections(source, &[], &[]);
            assert_eq!(tokenize(source).unwrap().line_count(), 0);
        }
    }

    #[test]
    fn reserved_words() {
        for &keyword in grammar::KEYWORDS {
            projections(
                std::str::from_utf8(keyword).unwrap(),
                &[keyword],
                &[keyword],
            );
        }
    }

    #[test]
    fn unicode_identifiers_and_fallback() {
        projections(
            "café 变量 e\u{301} 😀",
            &[
                "café".as_bytes(),
                "变量".as_bytes(),
                "e\u{301}".as_bytes(),
                "😀".as_bytes(),
            ],
            &[b"IDENT", b"IDENT", b"IDENT", "😀".as_bytes()],
        );
    }

    #[test]
    fn soft_keywords() {
        projections(
            "match case type",
            &[b"match", b"case", b"type"],
            &[b"IDENT", b"IDENT", b"IDENT"],
        );
    }

    #[test]
    fn numeric_forms() {
        for source in [
            "0",
            "42",
            "1e-3",
            ".5",
            "1.",
            "0x_FF",
            "0b101_0",
            "0o755",
            "1_000.2_5",
            ".5e2j",
            "3J",
            "1E+2",
        ] {
            projections(source, &[b"NUMBER"], &[b"NUMBER"]);
            assert_eq!(
                tokenize(source).unwrap().tokens()[0].lexeme(),
                source.as_bytes(),
            );
        }
    }

    #[test]
    fn numeric_boundaries() {
        projections(
            "-1e-3+.5",
            &[b"-", b"NUMBER", b"+", b"NUMBER"],
            &[b"-", b"NUMBER", b"+", b"NUMBER"],
        );
        projections("123abc", &[b"NUMBER", b"abc"], &[b"NUMBER", b"IDENT"]);
        projections(
            "1e-",
            &[b"NUMBER", b"e", b"-"],
            &[b"NUMBER", b"IDENT", b"-"],
        );
    }

    #[test]
    fn every_operator() {
        for &operator in grammar::MULTI_BYTE_OPERATORS {
            projections(
                std::str::from_utf8(operator).unwrap(),
                &[operator],
                &[operator],
            );
        }
    }

    #[test]
    fn operator_precedence() {
        projections(
            "x**=2 ...",
            &[b"x", b"**=", b"NUMBER", b"..."],
            &[b"IDENT", b"**=", b"NUMBER", b"..."],
        );
        // A decimal point belongs to a preceding decimal literal.
        projections("2...", &[b"NUMBER", b".", b"."], &[b"NUMBER", b".", b"."]);
    }

    #[test]
    fn prefixed_strings() {
        for prefix in [
            "", "r", "u", "b", "f", "br", "rb", "fr", "rf", "R", "U", "B", "F",
            "Br", "rB", "Fr", "rF",
        ] {
            for quote in ["'", "\"", "'''", "\"\"\""] {
                let source = format!("{prefix}{quote}text{quote}");
                projections(&source, &[b"STRING"], &[b"STRING"]);
                assert_eq!(
                    tokenize(&source).unwrap().tokens()[0].lexeme(),
                    source.as_bytes(),
                );
            }
        }
    }

    #[test]
    fn invalid_prefix_remains_identifier() {
        projections("rr'x'", &[b"rr", b"STRING"], &[b"IDENT", b"STRING"]);
        projections("name'x'", &[b"name", b"STRING"], &[b"IDENT", b"STRING"]);
    }

    #[test]
    fn escaped_strings() {
        for source in [
            r#""a\"b""#,
            r#"r"a\"b""#,
            "'a\\😀b'",
            "'a\\\r\nb'",
            "'a\\\nb'",
            "'a\\",
            "'''a\r\nb'''",
            "f'hello {name}'",
        ] {
            projections(source, &[b"STRING"], &[b"STRING"]);
            assert_eq!(tokenize(source).unwrap().line_count(), 1);
        }
    }

    #[test]
    fn incomplete_single_string() {
        let source = "'abc\r\nx";
        projections(source, &[b"STRING", b"x"], &[b"STRING", b"IDENT"]);
        let result = tokenize(source).unwrap();
        assert_eq!(result.line_count(), 2);
        assert_eq!(result.tokens()[0].lexeme(), b"'abc");
    }

    #[test]
    fn incomplete_triple_string() {
        projections("'''abc\nxyz", &[b"STRING"], &[b"STRING"]);
    }

    #[test]
    fn comment_and_string_precedence() {
        projections(
            "'# not comment' # ignored 😀\r\nx",
            &[b"STRING", b"x"],
            &[b"STRING", b"IDENT"],
        );
    }

    #[test]
    fn line_metadata() {
        let source = "# ignored\r\n\t x\r\n\x0c  y\rz\n\n";
        let result = tokenize(source).unwrap();
        assert_eq!(result.line_count(), 3);
        assert!(result.indentation_levels().eq([5, 3, 0]));
        coverage(source, &result);
    }

    #[test]
    fn multiline_string_metadata() {
        let source = "  x = '''a\r\nb''' + y\r\n\tz";
        let result = tokenize(source).unwrap();
        assert_eq!(result.line_count(), 2);
        assert!(result.indentation_levels().eq([2, 4]));
        assert_eq!(result.lines()[0].range(), 0..5);
        coverage(source, &result);
    }

    #[test]
    fn continuation_outside_string_policy() {
        let result = tokenize("x = (\n  y)\n x\\\n  z").unwrap();
        assert_eq!(result.line_count(), 4);
        assert!(result.indentation_levels().eq([0, 2, 1, 2]));
    }

    #[test]
    fn raw_and_normalized_invariance() {
        let a = tokenize("def f(x): return x + 1e-3").unwrap();
        let b = tokenize("def g(y): return y + .5").unwrap();
        assert!(a.normalized_tokens().eq(b.normalized_tokens()));
        assert!(!a.raw_tokens().eq(b.raw_tokens()));
    }

    #[test]
    fn source_interfaces_agree() {
        let source = "def café(x):\r\n\treturn rf'abc' + x";
        assert_eq!(
            tokenize(source).unwrap(),
            tokenize_bytes(source.as_bytes()).unwrap(),
        );
    }

    #[test]
    fn invalid_input_and_size_precedence() {
        assert!(matches!(
            tokenize_bytes(&[0xff]),
            Err(LexerError::InvalidUtf8(_))
        ));
        let bytes = vec![0xff; MAX_SOURCE_BYTES + 1];
        assert!(matches!(
            tokenize_bytes(&bytes),
            Err(LexerError::SourceTooLarge { .. })
        ));
    }

    #[test]
    fn maximum_size_and_descriptor_growth() {
        let source = "(".repeat(MAX_SOURCE_BYTES);
        let result = tokenize(&source).unwrap();
        assert_eq!(result.token_count(), MAX_SOURCE_BYTES);
        coverage(&source, &result);
        let source = "x\n".repeat(MAX_SOURCE_BYTES / 2);
        let result = tokenize(&source).unwrap();
        assert_eq!(result.line_count(), MAX_SOURCE_BYTES / 2);
        coverage(&source, &result);
    }

    #[test]
    fn maximum_indentation() {
        let mut source = "\t".repeat(MAX_SOURCE_BYTES - 1);
        source.push('x');
        assert!(
            tokenize(&source)
                .unwrap()
                .indentation_levels()
                .eq([(MAX_SOURCE_BYTES as u32 - 1) * 4])
        );
    }

    #[test]
    fn exhaustive_ascii_pairs() {
        for a in 0..=127u8 {
            for b in 0..=127u8 {
                let bytes = [a, b];
                let source = std::str::from_utf8(&bytes).unwrap();
                coverage(source, &tokenize(source).unwrap());
            }
        }
    }

    #[test]
    fn exhaustive_single_unicode_scalars() {
        for value in 0..=0x10ffff {
            if let Some(ch) = char::from_u32(value) {
                let mut buffer = [0; 4];
                let source = ch.encode_utf8(&mut buffer);
                coverage(source, &tokenize(source).unwrap());
            }
        }
    }

    #[test]
    fn complete_function() {
        let source = "def f(x):\r\n\treturn x + 42";
        let raw: [&[u8]; 10] = [
            b"def", b"f", b"(", b"x", b")", b":", b"return", b"x", b"+",
            b"NUMBER",
        ];
        let normalized: [&[u8]; 10] = [
            b"def", b"IDENT", b"(", b"IDENT", b")", b":", b"return", b"IDENT",
            b"+", b"NUMBER",
        ];
        projections(source, &raw, &normalized);
        let result = tokenize(source).unwrap();
        assert_eq!(result.lines()[0].range(), 0..6);
        assert_eq!(result.lines()[1].range(), 6..10);
        assert!(result.indentation_levels().eq([0, 4]));
    }

    #[test]
    fn raw_unicode_spelling_is_preserved() {
        let a = tokenize("é").unwrap();
        let b = tokenize("e\u{301}").unwrap();
        assert!(a.normalized_tokens().eq(b.normalized_tokens()));
        assert!(!a.raw_tokens().eq(b.raw_tokens()));
    }

    #[test]
    fn escaped_backslash_does_not_escape_next_quote() {
        projections(
            r#"r"a\\" + x"#,
            &[b"STRING", b"+", b"x"],
            &[b"STRING", b"+", b"IDENT"],
        );
    }

    #[test]
    fn adjacent_strings_are_not_implicitly_concatenated() {
        projections(
            "'a' r'b'",
            &[b"STRING", b"STRING"],
            &[b"STRING", b"STRING"],
        );
    }

    #[test]
    fn token_classification() {
        let result = tokenize("return x + .5, f'a' 😀").unwrap();
        let expected = [
            TokenKind::Keyword,
            TokenKind::Identifier,
            TokenKind::Operator,
            TokenKind::Number,
            TokenKind::Punctuation,
            TokenKind::String,
            TokenKind::Other,
        ];
        assert!(result.tokens().iter().map(Token::kind).eq(expected));
    }

    #[test]
    fn no_trailing_empty_line() {
        for source in ["x", "x\n", "x\r", "x\r\n", "x\n# ignored"] {
            let result = tokenize(source).unwrap();
            assert_eq!(result.line_count(), 1);
            assert_eq!(result.lines()[0].range(), 0..1);
        }
    }

    #[test]
    fn deterministic_repeated_scanning() {
        let source = "# comment\r\ndef café(x):\n\treturn x + 1e-3";
        let expected = tokenize(source).unwrap();
        for _ in 0..32 {
            assert_eq!(tokenize(source).unwrap(), expected);
        }
    }

    #[test]
    fn malformed_syntax_remains_lexically_representable() {
        projections("def ( =", &[b"def", b"(", b"="], &[b"def", b"(", b"="]);
    }

    #[test]
    fn incomplete_utf8_is_rejected() {
        assert!(matches!(
            tokenize_bytes(&[0xe2, 0x82]),
            Err(LexerError::InvalidUtf8(_))
        ));
    }

    #[test]
    fn oversized_string_is_rejected() {
        let source = "x".repeat(MAX_SOURCE_BYTES + 1);
        assert!(matches!(
            tokenize(&source),
            Err(LexerError::SourceTooLarge { .. })
        ));
    }
}
