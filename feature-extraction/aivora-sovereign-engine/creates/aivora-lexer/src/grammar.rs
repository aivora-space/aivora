//! Canonical lexical recognition rules for Python source fragments.
//!
//! Aivora AI - Sovereign Engine / Research Division
//!
//! This module defines the stateless lexical recognition primitives
//! shared by handcrafted and learned source-code representations.
//! Python 3.12 lexical conventions inform the supported subset.
//!
//! # Research Context
//!
//! Token boundaries determine frequencies, n-grams, lexical lines,
//! and the input sequences consumed by learned models. The canonical
//! rules must be frozen before cohort generation and training.
//!
//! # Architectural Boundaries
//!
//! This module recognizes lexical prefixes and classifies symbols.
//! The scanner owns traversal, token storage, comments, line endings,
//! string-body recognition, and malformed-input recovery. The AST
//! parser owns grammatical validation. No source code is executed.
//!
//! # Representation Conventions
//!
//! - Reserved words are recognized by exact byte spelling.
//! - Soft keywords remain identifiers outside parser context.
//! - Identifiers use Unicode XID properties and an ASCII fast path.
//! - Raw identifier bytes are preserved without NFKC normalization.
//! - Numerical boundaries are recognized without evaluating values.
//! - Supported string prefixes are included in their literal token.
//! - Operators use longest-first, bounded prefix dispatch.
//! - Spaces and form feeds contribute one indentation unit; tabs four.
//!
//! # Limitations
//!
//! This is not a fully conformant Python tokenizer. The Unicode
//! tables are independently versioned and need not match CPython's.
//! Numerical recovery may accept invalid leading-zero integers.
//! Formatted strings are intended as opaque literals; nested quote
//! reuse and interpolation require special scanner handling and are
//! not covered by opening recognition. Indentation is a measurement,
//! not Python's INDENT/DEDENT or tab-stop algorithm.
//!
//! # Implementation Guarantees
//!
//! - No heap allocations in recognition primitives.
//! - No unsafe code in this module or mutable global state.
//! - Deterministic recognition for a fixed Unicode table version.
//! - Linear identifier and numerical prefix recognition.
//! - Constant bounded lookahead for operators and string openings.
//! - One compiled dependency for Unicode XID classification.
//!
//! # Reference
//!
//! <https://docs.python.org/3.12/reference/lexical_analysis.html>

use crate::token::TokenKind;

/// Identifier of the canonical lexical specification.
///
/// Record this value with the source revision, dependency lockfile,
/// and Unicode table version in the experimental manifest. Changes
/// to token boundaries require a new specification identifier.
pub const LEXICAL_SPEC_ID: &str = "aivora-lexical-2026-11-29";

/// Unicode data version used by the identifier predicates.
pub const UNICODE_VERSION: (u8, u8, u8) = unicode_ident::UNICODE_VERSION;

// ================================================================
// Canonical Lexical Vocabulary
// ================================================================

/// Canonical reserved keyword vocabulary.
///
/// The vocabulary contains 35 recognized Python keywords.
///
/// # Compatibility
///
/// Context-sensitive keywords such as `match`, `case`, and `type`
/// are intentionally excluded.
///
/// They are classified as identifiers by the lexical representation.
/// The soft keyword `_` is likewise treated as an identifier.
///
/// # Ordering
///
/// Entries are stored in ascending lexicographical byte order,
/// allowing keyword recognition through binary search.
///
/// The test suite validates both ordering and uniqueness.
///
/// # Research Considerations
///
/// Changing this vocabulary changes the normalized representation
/// and may invalidate previously extracted features and trained
/// model artifacts.
///
/// Vocabulary changes must therefore be explicitly versioned.
pub const KEYWORDS: &[&[u8]] = &[
    b"False",
    b"None",
    b"True",
    b"and",
    b"as",
    b"assert",
    b"async",
    b"await",
    b"break",
    b"class",
    b"continue",
    b"def",
    b"del",
    b"elif",
    b"else",
    b"except",
    b"finally",
    b"for",
    b"from",
    b"global",
    b"if",
    b"import",
    b"in",
    b"is",
    b"lambda",
    b"nonlocal",
    b"not",
    b"or",
    b"pass",
    b"raise",
    b"return",
    b"try",
    b"while",
    b"with",
    b"yield",
];

/// Canonical multi-byte lexical elements.
///
/// The table contains 24 operators and delimiters.
///
/// The ellipsis delimiter is recognized through the same multi-byte
/// matching mechanism.
///
/// # Ordering
///
/// Entries are arranged in descending byte-length order.
///
/// The relative order of equally sized entries does not affect
/// recognition because their complete byte sequences are distinct.
///
/// # Compatibility
///
/// This table defines the fixed operator vocabulary of the experiment.
///
/// Additional Python operators or alternative token boundaries
/// must not be introduced silently during the primary experiment.
pub const MULTI_BYTE_OPERATORS: &[&[u8]] = &[
    b"**=", b"//=", b"<<=", b">>=", b"...", b"==", b"!=", b"<=", b">=", b"**",
    b"//", b"<<", b">>", b":=", b"->", b"+=", b"-=", b"*=", b"/=", b"%=",
    b"&=", b"|=", b"^=", b"@=",
];

/// Maximum length of a recognized multi-byte lexical element.
pub const MAX_OPERATOR_LENGTH: usize = 3;

// ================================================================
// Whitespace and Delimiter Constants
// ================================================================

/// Indentation units contributed by an ASCII space.
pub const SPACE_INDENT_WIDTH: u32 = 1;

/// Indentation units contributed by an ASCII horizontal tab.
///
/// The lexical specification assigns four units to every tab.
///
/// This is not equivalent to Python's official tab-stop expansion.
pub const TAB_INDENT_WIDTH: u32 = 4;

/// Indentation units contributed by an ASCII form feed.
///
/// This is a research convention, not Python indentation semantics.
pub const FORM_FEED_INDENT_WIDTH: u32 = 1;

/// ASCII byte introducing a comment outside a string literal.
pub const COMMENT_MARKER: u8 = b'#';

/// ASCII byte introducing an escaped byte inside a string literal.
///
/// Interpretation of escape sequences remains the responsibility
/// of the stateful scanner.
pub const ESCAPE_MARKER: u8 = b'\\';

/// ASCII single-quote delimiter.
pub const SINGLE_QUOTE: u8 = b'\'';

/// ASCII double-quote delimiter.
pub const DOUBLE_QUOTE: u8 = b'"';

// ================================================================
// Keyword Recognition
// ================================================================

/// Reports whether a complete byte sequence is a recognized keyword.
///
/// Recognition is case-sensitive and requires an exact match against
/// the canonical keyword vocabulary.
///
/// # Arguments
///
/// - `lexeme`: Complete candidate identifier bytes.
///
/// # Returns
///
/// Returns `true` when the supplied sequence exactly matches an
/// entry in [`KEYWORDS`].
///
/// Partial prefixes, empty sequences, and identifiers containing
/// keyword substrings return `false`.
///
/// # Complexity
///
/// Let `k` denote the number of recognized keywords.
///
/// - Time: `O(log k)` lexical comparisons.
/// - Auxiliary space: `O(1)`.
/// - Heap allocations: none.
///
/// The cost of individual byte-sequence comparisons is bounded by
/// the compared keyword lengths.
///
/// The current vocabulary contains a fixed number of entries.
///
/// # Examples
///
/// ```
/// use aivora_lexer::grammar::is_keyword;
///
/// assert!(is_keyword(b"return"));
/// assert!(is_keyword(b"False"));
///
/// assert!(!is_keyword(b"Return"));
/// assert!(!is_keyword(b"return_value"));
/// assert!(!is_keyword(b"match"));
/// ```
#[must_use]
pub fn is_keyword(lexeme: &[u8]) -> bool {
    KEYWORDS.binary_search(&lexeme).is_ok()
}

/// Classifies an identifier-like lexical fragment.
///
/// Recognized keywords receive [`TokenKind::Keyword`].
///
/// Other supplied fragments receive [`TokenKind::Identifier`].
///
/// # Validation
///
/// The scanner must establish the candidate's lexical boundaries
/// before invoking this function.
///
/// This function does not independently verify that the supplied
/// bytes constitute a valid Python identifier.
///
/// # Complexity
///
/// Equivalent to [`is_keyword`], with no heap allocations.
///
/// # Examples
///
/// ```
/// use aivora_lexer::TokenKind;
/// use aivora_lexer::grammar::classify_identifier;
///
/// assert_eq!(
///     classify_identifier(b"while"),
///     TokenKind::Keyword,
/// );
///
/// assert_eq!(
///     classify_identifier(b"counter"),
///     TokenKind::Identifier,
/// );
/// ```
#[must_use]
pub fn classify_identifier(lexeme: &[u8]) -> TokenKind {
    if is_keyword(lexeme) {
        TokenKind::Keyword
    } else {
        TokenKind::Identifier
    }
}

// ================================================================
// Identifier Recognition
// ================================================================

/// Reports whether an ASCII byte can begin an identifier.
///
/// Accepted bytes are ASCII letters and underscore. Non-ASCII bytes
/// return false: they cannot be classified independently of their
/// UTF-8 scalar. Use [`identifier_length`] for complete recognition.
///
/// # Complexity
///
/// Constant time and auxiliary space, with no heap allocations.
///
/// # Examples
///
/// ```
/// use aivora_lexer::grammar::is_identifier_start;
/// assert!(is_identifier_start(b'a'));
/// assert!(is_identifier_start(b'_'));
/// assert!(!is_identifier_start(b'7'));
/// assert!(!is_identifier_start(0xC3));
/// ```
#[must_use]
pub const fn is_identifier_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_'
}

/// Reports whether an ASCII byte can continue an identifier.
///
/// Includes ASCII identifier-start bytes and decimal digits. Use
/// [`is_identifier_continue_char`] for decoded Unicode scalars.
///
/// # Complexity
///
/// Constant time and auxiliary space, with no heap allocations.
///
/// ```
/// use aivora_lexer::grammar::is_identifier_continue;
/// assert!(is_identifier_continue(b'7'));
/// assert!(!is_identifier_continue(b'.'));
/// ```
#[must_use]
pub const fn is_identifier_continue(byte: u8) -> bool {
    is_identifier_start(byte) || byte.is_ascii_digit()
}

/// Reports whether a Unicode scalar can begin an identifier.
///
/// Uses the pinned Unicode XID_Start table and explicitly permits
/// underscore. This does not normalize spelling or validate syntax.
///
/// ```
/// use aivora_lexer::grammar::is_identifier_start_char;
/// assert!(is_identifier_start_char('é'));
/// assert!(is_identifier_start_char('_'));
/// assert!(!is_identifier_start_char('😀'));
/// ```
#[must_use]
pub fn is_identifier_start_char(ch: char) -> bool {
    ch == '_' || unicode_ident::is_xid_start(ch)
}

/// Reports whether a Unicode scalar can continue an identifier.
///
/// Uses the pinned Unicode XID_Continue table, including combining
/// marks where permitted. The first character must separately pass
/// [`is_identifier_start_char`].
///
/// ```
/// use aivora_lexer::grammar::is_identifier_continue_char;
/// assert!(is_identifier_continue_char('7'));
/// assert!(is_identifier_continue_char('\u{301}'));
/// assert!(!is_identifier_continue_char('😀'));
/// ```
#[must_use]
pub fn is_identifier_continue_char(ch: char) -> bool {
    ch == '_' || unicode_ident::is_xid_continue(ch)
}

/// Returns the byte length of an identifier prefix, or zero if absent.
///
/// ASCII bytes are classified directly. Non-ASCII characters are decoded
/// only as encountered, avoiding repeated validation of the source tail.
/// The input is already valid UTF-8 by virtue of its `str` type.
///
/// # Complexity
///
/// Linear in the consumed byte prefix, with constant auxiliary space.
/// The result is always a valid UTF-8 boundary. No allocation occurs.
///
/// ```
/// use aivora_lexer::grammar::identifier_length;
/// assert_eq!(identifier_length("café+1"), 5);
/// assert_eq!(identifier_length("x😀"), 1);
/// assert_eq!(identifier_length("42"), 0);
/// ```
#[must_use]
pub fn identifier_length(input: &str) -> usize {
    let bytes = input.as_bytes();
    let mut end = 0;
    while let Some(&byte) = bytes.get(end) {
        if byte.is_ascii() {
            let accepted = if end == 0 {
                is_identifier_start(byte)
            } else {
                is_identifier_continue(byte)
            };
            if !accepted {
                break;
            }
            end += 1;
        } else {
            // end is always a UTF-8 character boundary.
            let Some(ch) = input[end..].chars().next() else {
                break;
            };
            let accepted = if end == 0 {
                is_identifier_start_char(ch)
            } else {
                is_identifier_continue_char(ch)
            };
            if !accepted {
                break;
            }
            end += ch.len_utf8();
        }
    }
    end
}

// ================================================================
// Numerical Recognition
// ================================================================

/// Reports whether a byte begins a digit-led numerical candidate.
///
/// A leading decimal point may also start a number when followed
/// by a digit. Use [`number_length`] for complete prefix recognition.
/// Unary signs are always separate lexical elements.
///
/// ```
/// use aivora_lexer::grammar::is_number_start;
/// assert!(is_number_start(b'9'));
/// assert!(!is_number_start(b'-'));
/// assert!(!is_number_start(b'.'));
/// ```
#[must_use]
pub const fn is_number_start(byte: u8) -> bool {
    byte.is_ascii_digit()
}

/// Tests an ASCII digit against the supported numerical radix.
fn digit_in_radix(byte: u8, radix: u32) -> bool {
    match radix {
        2 => matches!(byte, b'0' | b'1'),
        8 => matches!(byte, b'0'..=b'7'),
        10 => byte.is_ascii_digit(),
        16 => byte.is_ascii_hexdigit(),
        _ => false,
    }
}

/// Consumes a digit run with optional single underscores between digits.
/// The caller specifies the radix. No numerical value is computed.
fn digit_run(input: &[u8], start: usize, radix: u32) -> usize {
    let mut end = start;
    while let Some(&byte) = input.get(end) {
        if digit_in_radix(byte, radix) {
            end += 1;
        } else if byte == b'_'
            && end > start
            && input
                .get(end + 1)
                .is_some_and(|&next| digit_in_radix(next, radix))
        {
            end += 2;
        } else {
            break;
        }
    }
    end
}

/// Returns the byte length of a numerical prefix, or zero if absent.
///
/// Recognizes decimal integers, decimal floating-point forms, exponent
/// signs, imaginary suffixes, and binary/octal/hexadecimal integers.
/// A leading unary sign is never part of a numerical token.
///
/// Malformed suffixes remain unconsumed. This is boundary recognition,
/// not complete literal validation: decimal integers with leading zeros
/// may be recognized and subsequently rejected by the structural parser.
/// No literal is converted to a machine numerical value.
///
/// # Complexity
///
/// Time is linear in the inspected prefix (including a tentative
/// exponent), with constant auxiliary space and no heap allocations.
///
/// # Scanner Contract
///
/// Call at a token boundary. A nonzero result includes only ASCII
/// bytes and is safe to use as a UTF-8 slice boundary. A zero result
/// means no numerical prefix is present. The caller must continue
/// recognition rather than emitting a zero-length token.
///
/// ```
/// use aivora_lexer::grammar::number_length;
/// assert_eq!(number_length(b"1e-3+2"), 4);
/// assert_eq!(number_length(b".5j"), 3);
/// assert_eq!(number_length(b"0x_FF"), 5);
/// assert_eq!(number_length(b"-42"), 0);
/// ```
#[must_use]
pub fn number_length(input: &[u8]) -> usize {
    match input {
        [first, ..] if is_number_start(*first) => {}
        [b'.', second, ..] if second.is_ascii_digit() => {}
        _ => return 0,
    }

    if let [b'0', prefix, ..] = input {
        let radix = match prefix {
            b'b' | b'B' => 2,
            b'o' | b'O' => 8,
            b'x' | b'X' => 16,
            _ => 0,
        };
        if radix != 0 {
            let start = if input.get(2) == Some(&b'_') { 3 } else { 2 };
            let end = digit_run(input, start, radix);
            if end > start {
                return end;
            }
            // An incomplete radix prefix leaves only the initial zero.
            return 1;
        }
    }

    let mut end = digit_run(input, 0, 10);
    if input.get(end) == Some(&b'.') {
        let fraction = digit_run(input, end + 1, 10);
        if end > 0 || fraction > end + 1 {
            end = fraction;
        }
    }
    if end == 0 {
        return 0;
    }

    if matches!(input.get(end), Some(b'e' | b'E')) {
        let mut exponent = end + 1;
        if matches!(input.get(exponent), Some(b'+' | b'-')) {
            exponent += 1;
        }
        let exponent_end = digit_run(input, exponent, 10);
        if exponent_end > exponent {
            end = exponent_end;
        }
    }
    if matches!(input.get(end), Some(b'j' | b'J')) {
        end += 1;
    }
    end
}

// ================================================================
// Whitespace and Line Recognition
// ================================================================

/// Reports whether a byte represents a recognized line ending.
///
/// The canonical scanner recognizes both ASCII line feed and
/// ASCII carriage return.
///
/// # Compatibility
///
/// Each line-ending byte is recognized independently. The scanner
/// should consume CRLF as one boundary and omit empty lexical lines.
///
/// # Complexity
///
/// Constant time and auxiliary space, with no heap allocations.
///
/// # Examples
///
/// ```
/// use aivora_lexer::grammar::is_line_ending;
///
/// assert!(is_line_ending(b'\n'));
/// assert!(is_line_ending(b'\r'));
///
/// assert!(!is_line_ending(b'\t'));
/// assert!(!is_line_ending(b' '));
/// ```
#[must_use]
pub const fn is_line_ending(byte: u8) -> bool {
    matches!(byte, b'\n' | b'\r')
}

/// Reports whether a byte represents ignored inline whitespace.
///
/// The canonical scanner recognizes exactly three inline
/// whitespace bytes:
///
/// - ASCII space.
/// - ASCII horizontal tab.
/// - ASCII form feed.
///
/// Line endings are recognized separately.
///
/// Vertical tabs and other whitespace categories are not silently
/// discarded by this predicate.
///
/// # Complexity
///
/// Constant time and auxiliary space, with no heap allocations.
///
/// # Examples
///
/// ```
/// use aivora_lexer::grammar::is_inline_whitespace;
///
/// assert!(is_inline_whitespace(b' '));
/// assert!(is_inline_whitespace(b'\t'));
/// assert!(is_inline_whitespace(0x0C));
///
/// assert!(!is_inline_whitespace(b'\n'));
/// assert!(!is_inline_whitespace(0x0B));
/// ```
#[must_use]
pub const fn is_inline_whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | 0x0C)
}

/// Returns the indentation contribution of an individual byte.
///
/// # Numerical Conventions
///
/// - ASCII space contributes one unit.
/// - ASCII horizontal tab contributes four units.
/// - ASCII form feed contributes one unit.
/// - Other bytes contribute zero units.
///
/// This operation does not determine whether a byte occurs at the
/// beginning of a source line. The scanner maintains that state.
///
/// # Complexity
///
/// Constant time and auxiliary space, with no heap allocations.
///
/// # Examples
///
/// ```
/// use aivora_lexer::grammar::indentation_width;
///
/// assert_eq!(indentation_width(b' '), 1);
/// assert_eq!(indentation_width(b'\t'), 4);
/// assert_eq!(indentation_width(0x0C), 1);
/// assert_eq!(indentation_width(b'x'), 0);
/// ```
#[must_use]
pub const fn indentation_width(byte: u8) -> u32 {
    match byte {
        b' ' => SPACE_INDENT_WIDTH,
        b'\t' => TAB_INDENT_WIDTH,
        0x0C => FORM_FEED_INDENT_WIDTH,
        _ => 0,
    }
}

// ================================================================
// Comment and String Recognition
// ================================================================

/// Reports whether a byte introduces a comment.
///
/// This predicate does not determine whether the scanner is
/// currently inside a string literal.
///
/// The caller must apply the appropriate lexical context.
///
/// # Complexity
///
/// Constant time and auxiliary space, with no heap allocations.
#[must_use]
pub const fn is_comment_start(byte: u8) -> bool {
    byte == COMMENT_MARKER
}

/// Reports whether a byte is a recognized string delimiter.
///
/// Both single and double ASCII quotes are recognized.
///
/// This predicate recognizes quote bytes only. Use [`string_opening`]
/// to recognize a complete opening including a supported prefix.
///
/// # Complexity
///
/// Constant time and auxiliary space, with no heap allocations.
///
/// # Examples
///
/// ```
/// use aivora_lexer::grammar::is_string_delimiter;
///
/// assert!(is_string_delimiter(b'\''));
/// assert!(is_string_delimiter(b'"'));
///
/// assert!(!is_string_delimiter(b'f'));
/// assert!(!is_string_delimiter(b'`'));
/// ```
#[must_use]
pub const fn is_string_delimiter(byte: u8) -> bool {
    matches!(byte, SINGLE_QUOTE | DOUBLE_QUOTE)
}

/// Reports whether a byte introduces an escape sequence.
///
/// Escape processing applies within the scanner's string state.
///
/// The predicate does not interpret escape semantics.
///
/// # Complexity
///
/// Constant time and auxiliary space, with no heap allocations.
#[must_use]
pub const fn is_escape_marker(byte: u8) -> bool {
    byte == ESCAPE_MARKER
}

/// Determines the opening string-delimiter length.
///
/// The supplied slice must begin at the candidate opening quote.
///
/// # Returns
///
/// - `Some(3)` for three consecutive matching quote bytes.
/// - `Some(1)` for a single recognized opening quote.
/// - `None` for empty input or a non-quote starting byte.
///
/// Two consecutive quotes select a one-byte opening delimiter.
/// The second quote can close an empty string.
///
/// This function identifies the opening delimiter only. It does
/// not search for a closing delimiter or validate the literal.
///
/// # Complexity
///
/// - Time: `O(1)`, inspecting at most three bytes.
/// - Auxiliary space: `O(1)`.
/// - Heap allocations: none.
///
/// # Examples
///
/// ```
/// use aivora_lexer::grammar::string_delimiter_length;
///
/// assert_eq!(string_delimiter_length(b"\"hello\""), Some(1));
/// assert_eq!(string_delimiter_length(b"\"\"\""), Some(3));
/// assert_eq!(string_delimiter_length(b"'''"), Some(3));
/// assert_eq!(string_delimiter_length(b"\"\""), Some(1));
///
/// assert_eq!(string_delimiter_length(b"f\"hello\""), None);
/// assert_eq!(string_delimiter_length(b""), None);
/// ```
#[must_use]
pub fn string_delimiter_length(input: &[u8]) -> Option<usize> {
    let quote = *input.first()?;

    if !is_string_delimiter(quote) {
        return None;
    }

    if input.starts_with(&[quote; 3]) {
        Some(3)
    } else {
        Some(1)
    }
}

/// Description of a recognized string opening.
///
/// Prefixes and delimiters belong to the same lexical token. The scanner
/// uses this metadata to find the end of the literal without decoding it.
/// Values returned by [`string_opening`] have a prefix length of 0–2
/// and a delimiter length of 1 or 3. Private fields preserve these
/// invariants. A raw prefix does not disable quote escaping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StringOpening {
    /// Number of prefix bytes (zero, one, or two).
    prefix_len: usize,
    /// Opening quote byte.
    quote: u8,
    /// Number of opening quotes (one or three).
    delimiter_len: usize,
    /// Whether the prefix includes the raw-string modifier.
    raw: bool,
    /// Whether the prefix includes the formatted-string modifier.
    formatted: bool,
}

impl StringOpening {
    /// Returns the number of prefix bytes, excluding the quotes.
    #[must_use]
    pub const fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    /// Returns the ASCII opening quote byte.
    #[must_use]
    pub const fn quote(&self) -> u8 {
        self.quote
    }

    /// Returns the number of opening quotes (one or three).
    #[must_use]
    pub const fn delimiter_len(&self) -> usize {
        self.delimiter_len
    }

    /// Reports whether the literal has a raw-string modifier.
    ///
    /// A raw prefix does not eliminate lexical quote escaping.
    #[must_use]
    pub const fn is_raw(&self) -> bool {
        self.raw
    }

    /// Reports whether the literal has a formatted-string modifier.
    #[must_use]
    pub const fn is_formatted(&self) -> bool {
        self.formatted
    }

    /// Total number of bytes in the opening prefix and quote delimiter.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.prefix_len + self.delimiter_len
    }
}

/// Recognizes an ordinary or prefixed Python 3.12 string opening.
///
/// Recognized prefixes are r, u, b, f, br, rb, fr and rf, case insensitive.
/// The opening must be immediately followed by a single or triple quote.
/// Call only at a token boundary, before identifier recognition.
///
/// This function does not parse interpolation or find closing quotes.
/// Raw-string delimiters can still be escaped. The scanner must
/// handle this without interpreting the literal's value.
///
/// # Complexity
///
/// Constant time and auxiliary space, inspecting at most five bytes.
/// No heap allocations are performed.
///
/// ```
/// use aivora_lexer::grammar::string_opening;
/// let opening = string_opening(b"RF'''text'''").unwrap();
/// assert_eq!(opening.byte_len(), 5);
/// assert!(opening.is_raw() && opening.is_formatted());
/// assert!(string_opening(b"foo").is_none());
/// ```
#[must_use]
pub fn string_opening(input: &[u8]) -> Option<StringOpening> {
    let first = input.first()?.to_ascii_lowercase();
    let second = input.get(1).map(u8::to_ascii_lowercase);
    let prefix_len = if is_string_delimiter(first) {
        0
    } else if matches!(
        (first, second),
        (b'b' | b'f', Some(b'r')) | (b'r', Some(b'b' | b'f'))
    ) && input.get(2).is_some_and(|&b| is_string_delimiter(b))
    {
        2
    } else if matches!(first, b'r' | b'u' | b'b' | b'f')
        && input.get(1).is_some_and(|&b| is_string_delimiter(b))
    {
        1
    } else {
        return None;
    };
    let prefix = &input[..prefix_len];
    let quote = input[prefix_len];
    let delimiter_len = string_delimiter_length(&input[prefix_len..])?;
    Some(StringOpening {
        prefix_len,
        quote,
        delimiter_len,
        raw: prefix.iter().any(|b| b.eq_ignore_ascii_case(&b'r')),
        formatted: prefix.iter().any(|b| b.eq_ignore_ascii_case(&b'f')),
    })
}

// ================================================================
// Operator and Punctuation Recognition
// ================================================================

/// Returns the length of the longest recognized multi-byte element.
///
/// Recognition uses direct slice-pattern dispatch. Three-byte
/// patterns precede two-byte patterns, preserving maximal munch.
/// The public vocabulary is independently used by exhaustive tests
/// to check the dispatcher rather than by the hot recognition path.
///
/// # Returns
///
/// Returns the matched byte length, or `None` if no multi-byte
/// element begins at the supplied position.
///
/// # Complexity
///
/// Constant bounded lookahead (at most three bytes), constant
/// auxiliary space and no heap allocations. Actual latency depends
/// on compiler code generation and workload.
///
/// # Examples
///
/// ```
/// use aivora_lexer::grammar::match_multi_byte_operator;
/// assert_eq!(match_multi_byte_operator(b"**=2"), Some(3));
/// assert_eq!(match_multi_byte_operator(b"**2"), Some(2));
/// assert_eq!(match_multi_byte_operator(b"..."), Some(3));
/// assert_eq!(match_multi_byte_operator(b"*2"), None);
/// assert_eq!(match_multi_byte_operator(b""), None);
/// ```
#[must_use]
pub fn match_multi_byte_operator(input: &[u8]) -> Option<usize> {
    match input {
        [b'*', b'*', b'=', ..]
        | [b'/', b'/', b'=', ..]
        | [b'<', b'<', b'=', ..]
        | [b'>', b'>', b'=', ..]
        | [b'.', b'.', b'.', ..] => Some(3),
        [b'*', b'*', ..]
        | [b'/', b'/', ..]
        | [b'<', b'<', ..]
        | [b'>', b'>', ..]
        | [b'-', b'>', ..]
        | [
            b'=' | b'!' | b'<' | b'>' | b':' | b'+' | b'-' | b'*' | b'/' | b'%'
            | b'&' | b'|' | b'^' | b'@',
            b'=',
            ..,
        ] => Some(2),
        _ => None,
    }
}

/// Reports whether a byte is classified as a single-byte operator.
///
/// Operator, punctuation and unknown-symbol categories preserve
/// their bytes in both raw and normalized token projections.
///
/// # Complexity
///
/// Constant time and auxiliary space, with no heap allocations.
///
/// # Examples
///
/// ```
/// use aivora_lexer::grammar::is_single_byte_operator;
///
/// assert!(is_single_byte_operator(b'+'));
/// assert!(is_single_byte_operator(b'*'));
/// assert!(is_single_byte_operator(b'='));
///
/// assert!(!is_single_byte_operator(b'('));
/// assert!(!is_single_byte_operator(b'a'));
/// ```
#[must_use]
pub const fn is_single_byte_operator(byte: u8) -> bool {
    matches!(
        byte,
        b'+' | b'-'
            | b'*'
            | b'/'
            | b'%'
            | b'@'
            | b'&'
            | b'|'
            | b'^'
            | b'~'
            | b'<'
            | b'>'
            | b'='
    )
}

/// Reports whether a byte is classified as punctuation.
///
/// Punctuation includes common Python delimiters and separators.
///
/// Punctuation preserves its bytes in both lexical projections.
///
/// # Complexity
///
/// Constant time and auxiliary space, with no heap allocations.
#[must_use]
pub const fn is_punctuation(byte: u8) -> bool {
    matches!(
        byte,
        b'(' | b')' | b'[' | b']' | b'{' | b'}' | b':' | b',' | b';' | b'.'
    )
}

/// Classifies a lexical element emitted through the fallback path.
///
/// The caller must first process identifiers, numerical literals,
/// string literals, comments, and whitespace.
///
/// # Classification Rules
///
/// - Recognized multi-byte operators receive `Operator`.
/// - The ellipsis delimiter receives `Punctuation`.
/// - Recognized single-byte operators receive `Operator`.
/// - Recognized single-byte punctuation receives `Punctuation`.
/// - Other supplied fragments receive `Other`.
///
/// # Compatibility
///
/// All three categories preserve their original bytes in both
/// lexical projections, maintaining the representation contract.
///
/// # Validation
///
/// The scanner remains responsible for selecting the correct
/// lexical boundaries before invoking this function.
///
/// Empty or unrecognized fragments receive `Other`.
///
/// # Complexity
///
/// Constant time relative to the fixed lexical vocabulary.
///
/// No heap allocations are performed.
///
/// # Examples
///
/// ```
/// use aivora_lexer::TokenKind;
/// use aivora_lexer::grammar::classify_symbol;
///
/// assert_eq!(classify_symbol(b"+="), TokenKind::Operator);
/// assert_eq!(classify_symbol(b"("), TokenKind::Punctuation);
/// assert_eq!(classify_symbol(b"..."), TokenKind::Punctuation);
/// assert_eq!(classify_symbol(b"$"), TokenKind::Other);
/// ```
#[must_use]
pub fn classify_symbol(lexeme: &[u8]) -> TokenKind {
    match lexeme {
        b"..." => TokenKind::Punctuation,

        [byte] if is_single_byte_operator(*byte) => TokenKind::Operator,

        [byte] if is_punctuation(*byte) => TokenKind::Punctuation,

        _ if match_multi_byte_operator(lexeme) == Some(lexeme.len()) => {
            TokenKind::Operator
        }

        _ => TokenKind::Other,
    }
}

/// Returns the length of the next fallback lexical element.
///
/// Recognized multi-byte elements take precedence. Otherwise one
/// complete Unicode scalar is consumed instead of a single byte.
/// This preserves valid UTF-8 boundaries for unknown symbols.
///
/// # Returns
///
/// Zero for empty input; otherwise a positive byte length that
/// never exceeds the supplied string length. The result is always
/// a valid UTF-8 character boundary.
///
/// # Complexity
///
/// Constant bounded lookahead, constant auxiliary space, and no
/// heap allocations.
///
/// # Examples
///
/// ```
/// use aivora_lexer::grammar::symbol_length;
/// assert_eq!(symbol_length("**=2"), 3);
/// assert_eq!(symbol_length("==2"), 2);
/// assert_eq!(symbol_length("+2"), 1);
/// assert_eq!(symbol_length("😀x"), 4);
/// assert_eq!(symbol_length(""), 0);
/// ```
#[must_use]
pub fn symbol_length(input: &str) -> usize {
    match_multi_byte_operator(input.as_bytes())
        .unwrap_or_else(|| input.chars().next().map_or(0, char::len_utf8))
}

// ================================================================
// Validation Suite
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::token::Token;

    // ------------------------------------------------------------
    // Canonical Vocabulary Validation
    // ------------------------------------------------------------

    #[test]
    fn keyword_vocabulary_size() {
        assert_eq!(KEYWORDS.len(), 35);
    }

    #[test]
    fn keyword_vocabulary_is_sorted_and_unique() {
        for pair in KEYWORDS.windows(2) {
            assert!(pair[0] < pair[1]);
        }
    }

    #[test]
    fn every_keyword_is_recognized() {
        for &keyword in KEYWORDS {
            assert!(is_keyword(keyword));
        }
    }

    #[test]
    fn keyword_recognition_is_case_sensitive() {
        assert!(is_keyword(b"False"));
        assert!(is_keyword(b"True"));
        assert!(is_keyword(b"None"));

        assert!(!is_keyword(b"false"));
        assert!(!is_keyword(b"true"));
        assert!(!is_keyword(b"none"));
        assert!(!is_keyword(b"RETURN"));
    }

    #[test]
    fn keyword_prefixes_are_not_keywords() {
        assert!(!is_keyword(b"retur"));
        assert!(!is_keyword(b"whil"));
        assert!(!is_keyword(b"defin"));
    }

    #[test]
    fn keyword_substrings_are_not_keywords() {
        assert!(!is_keyword(b"return_value"));
        assert!(!is_keyword(b"my_class"));
        assert!(!is_keyword(b"before_if"));
    }

    #[test]
    fn contextual_keywords_remain_identifiers() {
        for lexeme in [b"match".as_slice(), b"case", b"type", b"_"] {
            assert!(!is_keyword(lexeme));

            assert_eq!(classify_identifier(lexeme), TokenKind::Identifier,);
        }
    }

    #[test]
    fn asynchronous_keywords_are_preserved() {
        assert!(is_keyword(b"async"));
        assert!(is_keyword(b"await"));
    }

    #[test]
    fn empty_keyword_candidate() {
        assert!(!is_keyword(b""));
    }

    #[test]
    fn arbitrary_bytes_are_not_keywords() {
        assert!(!is_keyword(&[0xFF, 0xFE]));
    }

    #[test]
    fn identifier_classification() {
        assert_eq!(classify_identifier(b"return"), TokenKind::Keyword,);

        assert_eq!(classify_identifier(b"calculate"), TokenKind::Identifier,);
    }

    // ------------------------------------------------------------
    // Identifier Byte Classification
    // ------------------------------------------------------------

    #[test]
    fn ascii_letters_begin_identifiers() {
        for byte in b'a'..=b'z' {
            assert!(is_identifier_start(byte));
        }

        for byte in b'A'..=b'Z' {
            assert!(is_identifier_start(byte));
        }
    }

    #[test]
    fn underscore_begins_identifiers() {
        assert!(is_identifier_start(b'_'));
    }

    #[test]
    fn digits_do_not_begin_identifiers() {
        for byte in b'0'..=b'9' {
            assert!(!is_identifier_start(byte));
        }
    }

    #[test]
    fn digits_continue_identifiers() {
        for byte in b'0'..=b'9' {
            assert!(is_identifier_continue(byte));
        }
    }

    #[test]
    fn non_ascii_bytes_require_scalar_decoding() {
        for byte in 128_u8..=255 {
            assert!(!is_identifier_start(byte));
            assert!(!is_identifier_continue(byte));
        }
    }

    #[test]
    fn punctuation_does_not_continue_identifiers() {
        for &byte in b".,:()+" {
            assert!(!is_identifier_continue(byte));
        }
    }
    #[test]
    fn exhaustive_identifier_byte_classification() {
        // Independent ASCII range specification.
        for byte in u8::MIN..=u8::MAX {
            let expected_start = matches!(
                byte,
                65..=90 | 97..=122 | 95
            );

            let expected_continue = expected_start || matches!(byte, 48..=57);

            assert_eq!(
                is_identifier_start(byte),
                expected_start,
                "Identifier-start mismatch for byte {byte}",
            );

            assert_eq!(
                is_identifier_continue(byte),
                expected_continue,
                "Identifier-continuation mismatch for byte {byte}",
            );
        }
    }

    #[test]
    fn unicode_identifier_boundaries() {
        for (source, expected) in [
            ("café+1", "café"),
            ("变量_2", "变量_2"),
            ("x😀", "x"),
            ("e\u{301}", "e\u{301}"),
            ("_42", "_42"),
            ("😀x", ""),
            ("\u{301}x", ""),
            ("42abc", ""),
            ("", ""),
            ("a.b", "a"),
        ] {
            let length = identifier_length(source);
            assert!(source.is_char_boundary(length));
            assert_eq!(&source[..length], expected);
        }
    }

    #[test]
    fn ascii_and_unicode_predicates_agree_on_ascii() {
        for byte in 0_u8..=127 {
            let ch = char::from(byte);
            assert_eq!(is_identifier_start(byte), is_identifier_start_char(ch));
            assert_eq!(
                is_identifier_continue(byte),
                is_identifier_continue_char(ch)
            );
        }
    }

    #[test]
    fn unicode_identifier_preserves_raw_spelling() {
        let source = "e\u{301}";
        let length = identifier_length(source);
        let bytes = &source.as_bytes()[..length];
        let token = Token::new(classify_identifier(bytes), bytes);
        assert_eq!(token.raw(), source.as_bytes());
        assert_eq!(token.normalized(), b"IDENT");
    }

    #[test]
    fn unicode_identifier_does_not_absorb_invalid_scalars() {
        assert_eq!(identifier_length("π😀"), "π".len());
        assert_eq!(identifier_length("a\u{200B}b"), 1);
        assert_eq!(identifier_length("\u{301}"), 0);
    }

    // ------------------------------------------------------------
    // Numerical Byte Classification
    // ------------------------------------------------------------

    #[test]
    fn decimal_digits_begin_numbers() {
        for byte in b'0'..=b'9' {
            assert!(is_number_start(byte));
        }
    }

    #[test]
    fn leading_signs_do_not_begin_numbers() {
        assert!(!is_number_start(b'+'));
        assert!(!is_number_start(b'-'));
    }

    #[test]
    fn leading_decimal_point_requires_a_digit() {
        assert!(!is_number_start(b'.'));
        assert_eq!(number_length(b".5"), 2);
        assert_eq!(number_length(b"."), 0);
        assert_eq!(number_length(b"..."), 0);
    }

    #[test]
    fn exhaustive_numerical_start_classification() {
        for byte in u8::MIN..=u8::MAX {
            assert_eq!(is_number_start(byte), matches!(byte, 48..=57));
            let expected = if byte.is_ascii_digit() { 1 } else { 0 };
            assert_eq!(number_length(&[byte]), expected);
        }
    }

    fn assert_number(source: &str, expected: &str) {
        let length = number_length(source.as_bytes());
        assert!(source.is_char_boundary(length));
        assert_eq!(&source[..length], expected, "input: {source:?}");
    }

    #[test]
    fn decimal_integer_boundaries() {
        for (source, expected) in [
            ("42+7", "42"),
            ("0", "0"),
            ("000", "000"),
            ("0123", "0123"),
            ("1_000", "1_000"),
            ("123abc", "123"),
            ("9é", "9"),
        ] {
            assert_number(source, expected);
        }
    }

    #[test]
    fn decimal_fraction_boundaries() {
        for (source, expected) in [
            (".5", ".5"),
            ("1.", "1."),
            ("1.25", "1.25"),
            ("1_000.2_5", "1_000.2_5"),
            (".5_2", ".5_2"),
            ("1..2", "1."),
            ("1._2", "1."),
            (".x", ""),
            ("._2", ""),
        ] {
            assert_number(source, expected);
        }
    }

    #[test]
    fn signed_exponents_are_recognized() {
        for (source, expected) in [
            ("1e-3+2", "1e-3"),
            ("1E+03", "1E+03"),
            (".5e2", ".5e2"),
            ("1.e-2", "1.e-2"),
            ("1_0e1_2", "1_0e1_2"),
            ("1e0", "1e0"),
        ] {
            assert_number(source, expected);
        }
    }

    #[test]
    fn malformed_exponents_leave_suffix_unconsumed() {
        for (source, expected) in [
            ("1e", "1"),
            ("1e-", "1"),
            ("1e+", "1"),
            ("1e_2", "1"),
            ("1e--3", "1"),
            ("1e+_2", "1"),
            ("1e2_", "1e2"),
        ] {
            assert_number(source, expected);
        }
    }

    #[test]
    fn binary_integer_boundaries() {
        for (source, expected) in [
            ("0b101_010", "0b101_010"),
            ("0B_1", "0B_1"),
            ("0b102", "0b10"),
            ("0b2", "0"),
            ("0b_", "0"),
        ] {
            assert_number(source, expected);
        }
    }

    #[test]
    fn octal_integer_boundaries() {
        for (source, expected) in [
            ("0o755", "0o755"),
            ("0O_7", "0O_7"),
            ("0o78", "0o7"),
            ("0o8", "0"),
            ("0o", "0"),
        ] {
            assert_number(source, expected);
        }
    }

    #[test]
    fn hexadecimal_integer_boundaries() {
        for (source, expected) in [
            ("0x_FF", "0x_FF"),
            ("0XfE", "0XfE"),
            ("0xffj", "0xff"),
            ("0x1.2", "0x1"),
            ("0xG", "0"),
            ("0x", "0"),
            ("0x__1", "0"),
        ] {
            assert_number(source, expected);
        }
    }

    #[test]
    fn imaginary_suffix_boundaries() {
        for (source, expected) in [
            ("2j", "2j"),
            ("2J", "2J"),
            (".5e2j", ".5e2j"),
            ("1.j", "1.j"),
            ("2+3j", "2"),
            ("0b1j", "0b1"),
            ("1jj", "1j"),
        ] {
            assert_number(source, expected);
        }
    }

    #[test]
    fn malformed_underscore_boundaries() {
        for (source, expected) in [
            ("1__2", "1"),
            ("1_", "1"),
            ("_1", ""),
            ("0x1__2", "0x1"),
            (".5_", ".5"),
        ] {
            assert_number(source, expected);
        }
    }

    #[test]
    fn unary_signs_and_empty_input_are_not_numbers() {
        for source in ["", "+42", "-42", "😀", "é", "j"] {
            assert_number(source, "");
        }
    }

    #[test]
    fn maximum_length_number_does_not_require_value_conversion() {
        let source = "9".repeat(65_536);
        assert_eq!(number_length(source.as_bytes()), source.len());
    }

    #[test]
    fn numerical_prefix_length_is_bounded_for_all_byte_pairs() {
        for first in u8::MIN..=u8::MAX {
            for second in u8::MIN..=u8::MAX {
                let input = [first, second];
                let length = number_length(&input);
                assert!(length <= input.len());
                assert!(input[..length].is_ascii());
            }
        }
    }

    // ------------------------------------------------------------
    // Whitespace and Indentation
    // ------------------------------------------------------------

    #[test]
    fn recognized_line_endings() {
        assert!(is_line_ending(b'\n'));
        assert!(is_line_ending(b'\r'));
    }

    #[test]
    fn inline_whitespace_excludes_line_endings() {
        assert!(!is_inline_whitespace(b'\n'));
        assert!(!is_inline_whitespace(b'\r'));
    }

    #[test]
    fn recognized_inline_whitespace() {
        assert!(is_inline_whitespace(b' '));
        assert!(is_inline_whitespace(b'\t'));
        assert!(is_inline_whitespace(0x0C));
    }

    #[test]
    fn vertical_tab_is_not_ignored_whitespace() {
        assert!(!is_inline_whitespace(0x0B));
    }

    #[test]
    fn space_indentation_width() {
        assert_eq!(indentation_width(b' '), 1);
    }

    #[test]
    fn tab_indentation_width() {
        assert_eq!(indentation_width(b'\t'), 4);
    }

    #[test]
    fn form_feed_indentation_width() {
        assert_eq!(indentation_width(0x0C), 1);
    }

    #[test]
    fn mixed_indentation_width() {
        let bytes = b" \t  ";

        let width: u32 = bytes.iter().copied().map(indentation_width).sum();

        assert_eq!(width, 7);
    }

    #[test]
    fn exhaustive_whitespace_classification() {
        for byte in u8::MIN..=u8::MAX {
            assert_eq!(is_line_ending(byte), matches!(byte, 10 | 13),);

            assert_eq!(is_inline_whitespace(byte), matches!(byte, 32 | 9 | 12),);

            let expected_width = match byte {
                9 => 4,
                32 | 12 => 1,
                _ => 0,
            };

            assert_eq!(indentation_width(byte), expected_width,);
        }
    }

    // ------------------------------------------------------------
    // Comments and String Delimiters
    // ------------------------------------------------------------

    #[test]
    fn comment_marker_recognition() {
        assert!(is_comment_start(b'#'));

        assert!(!is_comment_start(b'/'));
        assert!(!is_comment_start(b';'));
    }

    #[test]
    fn escape_marker_recognition() {
        assert!(is_escape_marker(b'\\'));

        assert!(!is_escape_marker(b'/'));
        assert!(!is_escape_marker(b'n'));
    }

    #[test]
    fn recognized_string_delimiters() {
        assert!(is_string_delimiter(b'\''));
        assert!(is_string_delimiter(b'"'));

        assert!(!is_string_delimiter(b'`'));
    }

    #[test]
    fn single_quote_delimiter_length() {
        assert_eq!(string_delimiter_length(b"'hello'"), Some(1),);
    }

    #[test]
    fn double_quote_delimiter_length() {
        assert_eq!(string_delimiter_length(b"\"hello\""), Some(1),);
    }

    #[test]
    fn triple_single_quote_delimiter_length() {
        assert_eq!(string_delimiter_length(b"'''hello'''"), Some(3),);
    }

    #[test]
    fn triple_double_quote_delimiter_length() {
        assert_eq!(string_delimiter_length(b"\"\"\"hello\"\"\""), Some(3),);
    }

    #[test]
    fn two_quotes_select_single_delimiter() {
        assert_eq!(string_delimiter_length(b"''"), Some(1),);

        assert_eq!(string_delimiter_length(b"\"\""), Some(1),);
    }

    #[test]
    fn lone_quote_is_recognized() {
        assert_eq!(string_delimiter_length(b"'"), Some(1),);
    }

    #[test]
    fn mixed_quotes_do_not_form_triple_delimiter() {
        assert_eq!(string_delimiter_length(b"'\"'"), Some(1),);
    }

    #[test]
    fn quote_only_recognizer_excludes_string_prefixes() {
        assert_eq!(string_delimiter_length(b"f\"hello\""), None,);

        assert_eq!(string_delimiter_length(b"r\"hello\""), None,);

        assert_eq!(string_delimiter_length(b"b\"hello\""), None,);
    }

    #[test]
    fn empty_string_delimiter_candidate() {
        assert_eq!(string_delimiter_length(b""), None);
    }

    #[test]
    fn exhaustive_delimiter_byte_classification() {
        for byte in u8::MIN..=u8::MAX {
            assert_eq!(is_comment_start(byte), byte == 35);
            assert_eq!(is_escape_marker(byte), byte == 92);

            assert_eq!(is_string_delimiter(byte), matches!(byte, 34 | 39),);
        }
    }

    #[test]
    fn all_supported_string_prefix_case_combinations() {
        let prefixes = [
            "", "r", "R", "u", "U", "b", "B", "f", "F", "br", "bR", "Br", "BR",
            "rb", "rB", "Rb", "RB", "fr", "fR", "Fr", "FR", "rf", "rF", "Rf",
            "RF",
        ];
        for prefix in prefixes {
            for delimiter in ["'", "\"", "'''", "\"\"\""] {
                let source = format!("{prefix}{delimiter}text");
                let opening = string_opening(source.as_bytes()).unwrap();
                assert_eq!(opening.prefix_len(), prefix.len());
                assert_eq!(opening.quote(), delimiter.as_bytes()[0]);
                assert_eq!(opening.delimiter_len(), delimiter.len());
                assert_eq!(opening.byte_len(), prefix.len() + delimiter.len(),);
                let lower = prefix.to_ascii_lowercase();
                assert_eq!(opening.is_raw(), lower.contains('r'));
                assert_eq!(opening.is_formatted(), lower.contains('f'));
            }
        }
    }

    #[test]
    fn unsupported_and_incomplete_string_prefixes_are_rejected() {
        for source in [
            "", "r", "rf", "foo'", "ur'", "bf'", "rr'", "r '", "t'", "bfr'",
            "fu'", "é'",
        ] {
            assert!(
                string_opening(source.as_bytes()).is_none(),
                "input: {source:?}"
            );
        }
    }

    #[test]
    fn prefixed_empty_and_truncated_string_openings() {
        assert_eq!(string_opening(b"r''").unwrap().byte_len(), 2);
        assert_eq!(string_opening(b"RF'").unwrap().byte_len(), 3);
        assert_eq!(string_opening(b"RF\"\"\"").unwrap().byte_len(), 5);
    }

    #[test]
    fn string_opening_length_is_bounded_for_all_byte_pairs() {
        for first in u8::MIN..=u8::MAX {
            for second in u8::MIN..=u8::MAX {
                let input = [first, second];
                if let Some(opening) = string_opening(&input) {
                    assert!(opening.byte_len() <= input.len());
                    assert!(matches!(opening.delimiter_len(), 1 | 3));
                    assert!(is_string_delimiter(opening.quote()));
                }
            }
        }
    }

    // ------------------------------------------------------------
    // Multi-byte Operator Recognition
    // ------------------------------------------------------------

    #[test]
    fn multi_byte_operator_vocabulary_size() {
        assert_eq!(MULTI_BYTE_OPERATORS.len(), 24);
    }

    #[test]
    fn operators_are_ordered_by_descending_length() {
        for pair in MULTI_BYTE_OPERATORS.windows(2) {
            assert!(pair[0].len() >= pair[1].len());
        }
    }

    #[test]
    fn operator_vocabulary_contains_no_duplicates() {
        for (index, operator) in MULTI_BYTE_OPERATORS.iter().enumerate() {
            assert!(!MULTI_BYTE_OPERATORS[index + 1..].contains(operator));
        }
    }

    #[test]
    fn operator_lengths_match_declared_bounds() {
        for operator in MULTI_BYTE_OPERATORS {
            assert!((2..=MAX_OPERATOR_LENGTH).contains(&operator.len()));
        }

        assert_eq!(
            MULTI_BYTE_OPERATORS
                .iter()
                .map(|operator| operator.len())
                .max(),
            Some(MAX_OPERATOR_LENGTH),
        );
    }

    #[test]
    fn every_multi_byte_operator_is_recognized() {
        for &operator in MULTI_BYTE_OPERATORS {
            assert_eq!(
                match_multi_byte_operator(operator),
                Some(operator.len()),
            );
        }
    }

    #[test]
    fn power_assignment_prefers_longest_match() {
        assert_eq!(match_multi_byte_operator(b"**=2"), Some(3),);
    }

    #[test]
    fn floor_division_assignment_prefers_longest_match() {
        assert_eq!(match_multi_byte_operator(b"//=2"), Some(3),);
    }

    #[test]
    fn shift_assignments_prefer_longest_match() {
        assert_eq!(match_multi_byte_operator(b"<<=2"), Some(3),);

        assert_eq!(match_multi_byte_operator(b">>=2"), Some(3),);
    }

    #[test]
    fn ordinary_two_byte_operators() {
        for operator in [b"==", b"!=", b"**", b"//", b":="] {
            assert_eq!(match_multi_byte_operator(operator), Some(2),);
        }
    }

    #[test]
    fn ellipsis_recognition() {
        assert_eq!(match_multi_byte_operator(b"..."), Some(3),);
    }

    #[test]
    fn operators_only_match_at_start_of_slice() {
        assert_eq!(match_multi_byte_operator(b"x==1"), None,);
    }

    #[test]
    fn incomplete_operator_prefix() {
        assert_eq!(match_multi_byte_operator(b"*"), None,);

        assert_eq!(match_multi_byte_operator(b".."), None,);
    }

    #[test]
    fn empty_operator_candidate() {
        assert_eq!(match_multi_byte_operator(b""), None);
    }

    #[test]
    fn unrecognized_operator_sequence() {
        assert_eq!(match_multi_byte_operator(b"&&"), None,);

        assert_eq!(match_multi_byte_operator(b"++"), None,);
    }

    #[test]
    fn exhaustive_two_byte_operator_recognition() {
        // Evaluate every possible two-byte prefix against an
        // independent longest-match selection over the vocabulary.
        for first in u8::MIN..=u8::MAX {
            for second in u8::MIN..=u8::MAX {
                let input = [first, second];

                let expected = MULTI_BYTE_OPERATORS
                    .iter()
                    .filter(|operator| input.starts_with(operator))
                    .map(|operator| operator.len())
                    .max();

                assert_eq!(
                    match_multi_byte_operator(&input),
                    expected,
                    "Operator mismatch for prefix {input:?}",
                );
            }
        }
    }

    #[test]
    fn every_operator_preserves_matching_with_suffixes() {
        // Appending arbitrary bytes must not truncate a complete
        // recognized operator when no longer match exists.
        for &operator in MULTI_BYTE_OPERATORS {
            for suffix in u8::MIN..=u8::MAX {
                let mut input = [0_u8; 4];

                let length = operator.len();

                input[..length].copy_from_slice(operator);
                input[length] = suffix;

                let candidate = &input[..length + 1];

                let expected = MULTI_BYTE_OPERATORS
                    .iter()
                    .filter(|entry| candidate.starts_with(entry))
                    .map(|entry| entry.len())
                    .max();

                assert_eq!(match_multi_byte_operator(candidate), expected,);
            }
        }
    }

    // ------------------------------------------------------------
    // Symbol Classification and Fallback
    // ------------------------------------------------------------

    #[test]
    fn single_byte_operator_classification() {
        for &byte in b"+-*/%@&|^~<>=" {
            assert!(is_single_byte_operator(byte));

            assert_eq!(classify_symbol(&[byte]), TokenKind::Operator,);
        }
    }

    #[test]
    fn punctuation_classification() {
        for &byte in b"()[]{}:,;." {
            assert!(is_punctuation(byte));

            assert_eq!(classify_symbol(&[byte]), TokenKind::Punctuation,);
        }
    }

    #[test]
    fn operator_and_punctuation_categories_are_disjoint() {
        for byte in u8::MIN..=u8::MAX {
            assert!(!(is_single_byte_operator(byte) && is_punctuation(byte)));
        }
    }

    #[test]
    fn multi_byte_operator_classification() {
        for &operator in MULTI_BYTE_OPERATORS {
            if operator == b"..." {
                assert_eq!(classify_symbol(operator), TokenKind::Punctuation,);
            } else {
                assert_eq!(classify_symbol(operator), TokenKind::Operator,);
            }
        }
    }

    #[test]
    fn unknown_symbol_classification() {
        assert_eq!(classify_symbol(b"$"), TokenKind::Other,);

        assert_eq!(classify_symbol(b"!"), TokenKind::Other,);

        assert_eq!(classify_symbol(b""), TokenKind::Other,);
    }

    #[test]
    fn empty_input_has_zero_symbol_length() {
        assert_eq!(symbol_length(""), 0);
    }

    #[test]
    fn single_byte_fallback_preserves_progress() {
        for byte in 0_u8..=127 {
            let input = [byte];
            let text = std::str::from_utf8(&input).unwrap();
            assert_eq!(symbol_length(text), 1);
        }
    }

    #[test]
    fn recognized_operator_symbol_lengths() {
        for &operator in MULTI_BYTE_OPERATORS {
            let text = std::str::from_utf8(operator).unwrap();
            assert_eq!(symbol_length(text), operator.len());
        }
    }

    #[test]
    fn unrecognized_sequence_consumes_one_scalar() {
        assert_eq!(symbol_length("&&"), 1);
        assert_eq!(symbol_length("++"), 1);
        assert_eq!(symbol_length("$$"), 1);
        assert_eq!(symbol_length("😀x"), 4);
        assert_eq!(symbol_length("éx"), 2);
    }

    #[test]
    fn symbol_length_never_exceeds_available_input() {
        for first in u8::MIN..=u8::MAX {
            for second in u8::MIN..=u8::MAX {
                let input = [first, second];
                if let Ok(text) = std::str::from_utf8(&input) {
                    let length = symbol_length(text);
                    assert!((1..=input.len()).contains(&length));
                    assert!(text.is_char_boundary(length));
                }
            }
        }
    }

    #[test]
    fn all_unicode_scalars_preserve_fallback_boundaries() {
        let mut buffer = [0_u8; 4];
        for value in 0..=0x10_FFFF {
            if let Some(ch) = char::from_u32(value) {
                let text = ch.encode_utf8(&mut buffer);
                assert_eq!(symbol_length(text), ch.len_utf8());
            }
        }
    }

    #[test]
    fn incomplete_and_overlong_symbols_are_not_operators() {
        for symbol in [b"**=x".as_slice(), b"==x", b"....", b"&&"] {
            assert_eq!(classify_symbol(symbol), TokenKind::Other);
        }
    }

    // ------------------------------------------------------------
    // Token Integration and Projection Compatibility
    // ------------------------------------------------------------

    #[test]
    fn keywords_preserve_both_projections() {
        for &keyword in KEYWORDS {
            let token = Token::new(classify_identifier(keyword), keyword);

            assert_eq!(token.raw(), keyword);
            assert_eq!(token.normalized(), keyword);
        }
    }

    #[test]
    fn contextual_keywords_normalize_as_identifiers() {
        for lexeme in [b"match".as_slice(), b"case", b"type", b"_"] {
            let token = Token::new(classify_identifier(lexeme), lexeme);

            assert_eq!(token.raw(), lexeme);
            assert_eq!(token.normalized(), b"IDENT");
        }
    }

    #[test]
    fn multi_byte_elements_preserve_projections() {
        for &operator in MULTI_BYTE_OPERATORS {
            let token = Token::new(classify_symbol(operator), operator);

            assert_eq!(token.raw(), operator);
            assert_eq!(token.normalized(), operator);
        }
    }

    #[test]
    fn fallback_categories_preserve_original_bytes() {
        for byte in u8::MIN..=u8::MAX {
            let lexeme = [byte];

            let token = Token::new(classify_symbol(&lexeme), &lexeme);

            assert_eq!(token.raw(), &lexeme);
            assert_eq!(token.normalized(), &lexeme);
        }
    }

    #[test]
    fn recognized_number_normalizes_without_value_conversion() {
        for source in ["1e-3", ".5", "0x_FF", "2j", "1_000"] {
            let length = number_length(source.as_bytes());
            assert_eq!(length, source.len());
            let token = Token::new(TokenKind::Number, source.as_bytes());
            assert_eq!(token.raw(), b"NUMBER");
            assert_eq!(token.normalized(), b"NUMBER");
        }
    }

    #[test]
    fn unicode_fallback_preserves_original_scalar_bytes() {
        let source = "😀x";
        let length = symbol_length(source);
        let bytes = &source.as_bytes()[..length];
        let token = Token::new(classify_symbol(bytes), bytes);
        assert_eq!(token.kind(), TokenKind::Other);
        assert_eq!(token.raw(), "😀".as_bytes());
        assert_eq!(token.normalized(), "😀".as_bytes());
    }

    #[test]
    fn compile_time_byte_classification() {
        const IDENTIFIER: bool = is_identifier_start(b'a');
        const NUMBER: bool = is_number_start(b'7');
        const INDENTATION: u32 = indentation_width(b'\t');

        // Runtime black-box boundaries prevent constant assertions
        // from becoming unnecessary compile-time-only checks.
        assert!(std::hint::black_box(IDENTIFIER));
        assert!(std::hint::black_box(NUMBER));
        assert_eq!(INDENTATION, 4);
    }
}
