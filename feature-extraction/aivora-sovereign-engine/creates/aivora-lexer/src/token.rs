//! Canonical token representation for lexical source-code analysis.
//!
//! Aivora AI - Sovereign Engine / Research Division
//!
//! This module defines the fundamental lexical data structures used
//! by Aivora Sovereign Engine V2.
//!
//! Tokens provide a lightweight, borrowed representation of source
//! code, exposing raw and normalized lexical views without requiring
//! independent allocations for either representation.
//!
//! # Research Context
//!
//! Lexical representations constitute one of the principal information
//! channels evaluated in the Aivora V2 experimental protocol.
//!
//! The token model supports two independent downstream approaches:
//!
//! - Handcrafted lexical feature extraction.
//! - Learned sequence representations through a Siamese CNN.
//!
//! The representation preserves the normalization conventions of the
//! original Aivora lexical engine, subject to reference validation.
//!
//! # Architectural Boundaries
//!
//! This module defines token storage, classification, and projection.
//! It does not perform source-code scanning, grammatical validation,
//! frequency analysis, vocabulary fitting, or model inference.
//!
//! Token classification is the responsibility of the lexical scanner.
//!
//! # Memory Model
//!
//! Each token borrows its original lexical bytes from the source
//! buffer. Canonical categories are represented using static byte
//! slices shared across all token instances.
//!
//! Rust's lifetime system prevents borrowed tokens from outliving
//! the source data from which they were constructed.
//!
//! # Implementation Guarantees
//!
//! - No third-party dependencies.
//! - No heap allocations during token construction or projection.
//! - No source-byte cloning.
//! - No unsafe code.
//! - Immutable lexical representations.
//! - Explicit raw and normalized token semantics.
//! - Constant-time token projection.

/// Canonical representation of a normalized identifier.
///
/// All recognized identifiers project to this byte sequence in the
/// normalized lexical representation.
///
/// The original identifier remains available through the raw
/// representation.
pub const IDENTIFIER_TOKEN: &[u8] = b"IDENT";

/// Canonical representation of a numerical literal.
///
/// Both raw and normalized lexical representations replace numerical
/// literal contents with this category.
///
/// This convention preserves the established Aivora V1 representation
/// while reducing sensitivity to changes in numerical values.
pub const NUMBER_TOKEN: &[u8] = b"NUMBER";

/// Canonical representation of a string literal.
///
/// Both raw and normalized lexical representations replace string
/// literal contents with this category.
///
/// The original literal remains available through the source lexeme,
/// but is not included in either canonical lexical projection.
pub const STRING_TOKEN: &[u8] = b"STRING";

/// Classification of an individual lexical token.
///
/// Token categories describe the lexical role assigned to a source
/// fragment by the scanner.
///
/// They do not constitute grammatical or semantic validation.
///
/// # Representation
///
/// The enumeration uses an explicit `u8` representation to provide
/// a compact, fixed-width category discriminant.
///
/// The complete size of a token also depends on its borrowed slice,
/// alignment requirements, and target architecture.
///
/// # Compatibility
///
/// Token categories are internal lexical classifications. Their
/// discriminants are not a trained vocabulary and must not be used
/// directly as machine learning token identifiers.
///
/// # Examples
///
/// ```
/// use aivora_lexer::TokenKind;
///
/// let kind = TokenKind::Identifier;
///
/// assert_eq!(kind, TokenKind::Identifier);
/// assert_ne!(kind, TokenKind::Keyword);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum TokenKind {
    /// A recognized language keyword.
    ///
    /// Examples include `def`, `return`, `if`, and `while`.
    ///
    /// Both lexical projections preserve the original bytes.
    Keyword = 0,

    /// A recognized source-code identifier.
    ///
    /// Examples include variable names, function names, and
    /// parameter names.
    ///
    /// The raw projection preserves the original identifier.
    /// The normalized projection returns [`IDENTIFIER_TOKEN`].
    Identifier = 1,

    /// A recognized numerical literal.
    ///
    /// Both lexical projections return [`NUMBER_TOKEN`],
    /// independently of the original numerical value.
    Number = 2,

    /// A recognized string literal.
    ///
    /// Both lexical projections return [`STRING_TOKEN`],
    /// independently of the original literal contents.
    String = 3,

    /// A recognized lexical operator.
    ///
    /// Examples include `+`, `*`, `==`, and `+=`.
    ///
    /// Both lexical projections preserve the original bytes.
    Operator = 4,

    /// A recognized punctuation or delimiter token.
    ///
    /// Examples include parentheses, brackets, colons, and commas.
    ///
    /// Both lexical projections preserve the original bytes.
    Punctuation = 5,

    /// A source fragment emitted through the scanner's fallback rules.
    ///
    /// This category supports approximate lexical scanning without
    /// claiming complete conformance to the Python lexical grammar.
    ///
    /// Both lexical projections preserve the emitted bytes.
    Other = 6,
}

/// Selects the lexical projection exposed by a token.
///
/// Raw and normalized representations share the same underlying
/// token objects but differ in their treatment of identifiers.
///
/// Numerical and string literals are canonicalized in both views.
///
/// # Examples
///
/// ```
/// use aivora_lexer::{Token, TokenKind, TokenView};
///
/// let token = Token::new(TokenKind::Identifier, b"calculate");
///
/// assert_eq!(token.project(TokenView::Raw), b"calculate");
/// assert_eq!(token.project(TokenView::Normalized), b"IDENT");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TokenView {
    /// Preserves identifiers while canonicalizing literal values.
    Raw = 0,

    /// Canonicalizes identifiers and literal values.
    Normalized = 1,
}

/// An immutable lexical token borrowing its original source bytes.
///
/// A token associates a lexical classification with a borrowed byte
/// slice representing its original source fragment.
///
/// It exposes two canonical lexical projections without allocating
/// additional strings or copying source bytes.
///
/// # Lifetime
///
/// The lifetime parameter `'src` represents the lifetime of the
/// underlying source buffer.
///
/// A token cannot outlive the source bytes that it references.
///
/// Static canonical representations, such as `IDENT`, `NUMBER`,
/// and `STRING`, can safely be returned within the same lifetime.
///
/// # Memory Management
///
/// The token stores only its category and a borrowed byte slice.
///
/// Copying a token copies its descriptor rather than the source
/// bytes referenced by that descriptor.
///
/// Token construction does not allocate memory.
///
/// # Equality and Ordering
///
/// Derived equality, hashing, and ordering operate on both the
/// token category and its original lexical bytes.
///
/// They do not represent normalized lexical equality.
///
/// Downstream feature extractors must compare the appropriate
/// projected byte sequences instead of using complete token
/// objects as canonical feature identifiers.
///
/// # Validity
///
/// Construction does not establish that the supplied bytes form a
/// valid Python token. Classification and source validation remain
/// the responsibility of the lexical scanner.
///
/// Empty or otherwise unclassified byte slices can be represented
/// at this level. The canonical scanner determines which tokens
/// are permitted in its output.
///
/// # Examples
///
/// ```
/// use aivora_lexer::{Token, TokenKind};
///
/// let source = String::from("calculate");
///
/// let token = Token::new(
///     TokenKind::Identifier,
///     source.as_bytes(),
/// );
///
/// assert_eq!(token.lexeme(), b"calculate");
/// assert_eq!(token.raw(), b"calculate");
/// assert_eq!(token.normalized(), b"IDENT");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Token<'src> {
    kind: TokenKind,
    lexeme: &'src [u8],
}

impl<'src> Token<'src> {
    /// Constructs a token from its category and original lexical bytes.
    ///
    /// The supplied byte slice is borrowed rather than copied.
    ///
    /// # Arguments
    ///
    /// - `kind`: Lexical category assigned by the scanner.
    /// - `lexeme`: Original bytes associated with the token.
    ///
    /// # Returns
    ///
    /// An immutable token referencing the supplied source bytes.
    ///
    /// # Complexity
    ///
    /// - Time: `O(1)`.
    /// - Auxiliary space: `O(1)`.
    /// - Heap allocations: none.
    ///
    /// # Validation
    ///
    /// This constructor does not verify that the supplied category
    /// correctly describes the byte sequence.
    ///
    /// The caller is responsible for lexical classification.
    ///
    /// # Examples
    ///
    /// ```
    /// use aivora_lexer::{Token, TokenKind};
    ///
    /// let token = Token::new(TokenKind::Keyword, b"return");
    ///
    /// assert_eq!(token.kind(), TokenKind::Keyword);
    /// assert_eq!(token.lexeme(), b"return");
    /// ```
    #[must_use]
    pub const fn new(kind: TokenKind, lexeme: &'src [u8]) -> Self {
        Self { kind, lexeme }
    }

    /// Returns the lexical category assigned to this token.
    ///
    /// The operation copies only the category discriminant.
    ///
    /// # Complexity
    ///
    /// Constant time, with no heap allocations.
    #[must_use]
    pub const fn kind(&self) -> TokenKind {
        self.kind
    }

    /// Returns the original lexical bytes.
    ///
    /// Unlike the raw and normalized projections, this method
    /// preserves the source fragment supplied during construction.
    ///
    /// String and numerical literal contents are therefore retained
    /// when they were included in the original borrowed slice.
    ///
    /// # Privacy Considerations
    ///
    /// Original lexical bytes may contain sensitive identifiers,
    /// embedded credentials, or other confidential information.
    ///
    /// Consumers must not log or transmit this representation
    /// without an appropriate data-handling policy.
    ///
    /// # Complexity
    ///
    /// Constant time, with no heap allocations.
    #[must_use]
    pub const fn lexeme(&self) -> &'src [u8] {
        self.lexeme
    }

    /// Returns the raw lexical projection.
    ///
    /// The raw representation preserves recognized identifiers,
    /// keywords, operators, punctuation, and fallback bytes.
    ///
    /// Numerical and string literals are replaced with their
    /// corresponding canonical categories.
    ///
    /// # Projection Rules
    ///
    /// | Token category | Raw projection |
    /// |---|---|
    /// | Keyword | Original lexical bytes |
    /// | Identifier | Original lexical bytes |
    /// | Number | `NUMBER` |
    /// | String | `STRING` |
    /// | Operator | Original lexical bytes |
    /// | Punctuation | Original lexical bytes |
    /// | Other | Original lexical bytes |
    ///
    /// # Complexity
    ///
    /// - Time: `O(1)`.
    /// - Auxiliary space: `O(1)`.
    /// - Heap allocations: none.
    ///
    /// # Examples
    ///
    /// ```
    /// use aivora_lexer::{Token, TokenKind};
    ///
    /// let identifier = Token::new(
    ///     TokenKind::Identifier,
    ///     b"calculate",
    /// );
    ///
    /// let number = Token::new(TokenKind::Number, b"42");
    ///
    /// assert_eq!(identifier.raw(), b"calculate");
    /// assert_eq!(number.raw(), b"NUMBER");
    /// ```
    #[must_use]
    pub const fn raw(&self) -> &'src [u8] {
        match self.kind {
            TokenKind::Number => NUMBER_TOKEN,
            TokenKind::String => STRING_TOKEN,
            TokenKind::Keyword
            | TokenKind::Identifier
            | TokenKind::Operator
            | TokenKind::Punctuation
            | TokenKind::Other => self.lexeme,
        }
    }

    /// Returns the normalized lexical projection.
    ///
    /// Normalization reduces lexical variability by replacing
    /// identifiers and literal values with canonical categories.
    ///
    /// Recognized keywords, operators, punctuation, and fallback
    /// bytes remain unchanged.
    ///
    /// # Projection Rules
    ///
    /// | Token category | Normalized projection |
    /// |---|---|
    /// | Keyword | Original lexical bytes |
    /// | Identifier | `IDENT` |
    /// | Number | `NUMBER` |
    /// | String | `STRING` |
    /// | Operator | Original lexical bytes |
    /// | Punctuation | Original lexical bytes |
    /// | Other | Original lexical bytes |
    ///
    /// # Research Limitations
    ///
    /// Normalization intentionally discards identifier and literal
    /// distinctions.
    ///
    /// Consequently, identical normalized representations do not
    /// establish equivalent program behavior or common authorship.
    ///
    /// # Complexity
    ///
    /// - Time: `O(1)`.
    /// - Auxiliary space: `O(1)`.
    /// - Heap allocations: none.
    ///
    /// # Examples
    ///
    /// ```
    /// use aivora_lexer::{Token, TokenKind};
    ///
    /// let a = Token::new(TokenKind::Identifier, b"square");
    /// let b = Token::new(TokenKind::Identifier, b"power");
    ///
    /// assert_ne!(a.raw(), b.raw());
    /// assert_eq!(a.normalized(), b.normalized());
    /// assert_eq!(a.normalized(), b"IDENT");
    /// ```
    #[must_use]
    pub const fn normalized(&self) -> &'src [u8] {
        match self.kind {
            TokenKind::Identifier => IDENTIFIER_TOKEN,
            TokenKind::Number => NUMBER_TOKEN,
            TokenKind::String => STRING_TOKEN,
            TokenKind::Keyword
            | TokenKind::Operator
            | TokenKind::Punctuation
            | TokenKind::Other => self.lexeme,
        }
    }

    /// Returns the token representation selected by the caller.
    ///
    /// This interface allows downstream components to select raw
    /// or normalized lexical processing through a shared projection
    /// contract.
    ///
    /// # Arguments
    ///
    /// - `view`: The requested lexical representation.
    ///
    /// # Complexity
    ///
    /// Constant time, with no heap allocations.
    ///
    /// # Examples
    ///
    /// ```
    /// use aivora_lexer::{Token, TokenKind, TokenView};
    ///
    /// let token = Token::new(TokenKind::Identifier, b"value");
    ///
    /// assert_eq!(token.project(TokenView::Raw), b"value");
    /// assert_eq!(token.project(TokenView::Normalized), b"IDENT");
    /// ```
    #[must_use]
    pub const fn project(&self, view: TokenView) -> &'src [u8] {
        match view {
            TokenView::Raw => self.raw(),
            TokenView::Normalized => self.normalized(),
        }
    }

    /// Returns the original lexical fragment length in bytes.
    ///
    /// This value describes the original source slice rather than
    /// the length of either canonical lexical projection.
    ///
    /// UTF-8 multibyte characters contribute their encoded byte
    /// length rather than their Unicode character count.
    ///
    /// # Complexity
    ///
    /// Constant time, with no heap allocations.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.lexeme.len()
    }

    /// Reports whether the original lexical fragment is empty.
    ///
    /// This operation describes the borrowed source slice and
    /// does not evaluate the canonical projection.
    ///
    /// Empty lexical fragments are representable at this layer.
    /// The scanner is responsible for excluding them when required
    /// by the canonical tokenization contract.
    ///
    /// # Complexity
    ///
    /// Constant time, with no heap allocations.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.lexeme.is_empty()
    }

    /// Reports whether the token represents a literal category.
    ///
    /// Numerical and string literals return `true`.
    ///
    /// All other token categories return `false`.
    ///
    /// # Complexity
    ///
    /// Constant time, with no heap allocations.
    #[must_use]
    pub const fn is_literal(&self) -> bool {
        matches!(self.kind, TokenKind::Number | TokenKind::String)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_identifier_constant() {
        assert_eq!(IDENTIFIER_TOKEN, b"IDENT");
    }

    #[test]
    fn canonical_number_constant() {
        assert_eq!(NUMBER_TOKEN, b"NUMBER");
    }

    #[test]
    fn canonical_string_constant() {
        assert_eq!(STRING_TOKEN, b"STRING");
    }

    #[test]
    fn keyword_preserves_original_bytes() {
        let token = Token::new(TokenKind::Keyword, b"return");

        assert_eq!(token.kind(), TokenKind::Keyword);
        assert_eq!(token.lexeme(), b"return");
        assert_eq!(token.raw(), b"return");
        assert_eq!(token.normalized(), b"return");
    }

    #[test]
    fn identifier_raw_projection() {
        let token = Token::new(TokenKind::Identifier, b"calculate");

        assert_eq!(token.raw(), b"calculate");
    }

    #[test]
    fn identifier_normalized_projection() {
        let token = Token::new(TokenKind::Identifier, b"calculate");

        assert_eq!(token.normalized(), IDENTIFIER_TOKEN);
    }

    #[test]
    fn identifier_renaming_preserves_normalization() {
        let a = Token::new(TokenKind::Identifier, b"square");
        let b = Token::new(TokenKind::Identifier, b"power");

        assert_ne!(a.raw(), b.raw());
        assert_eq!(a.normalized(), b.normalized());
    }

    #[test]
    fn numerical_literal_projection() {
        let token = Token::new(TokenKind::Number, b"42");

        assert_eq!(token.lexeme(), b"42");
        assert_eq!(token.raw(), NUMBER_TOKEN);
        assert_eq!(token.normalized(), NUMBER_TOKEN);
    }

    #[test]
    fn numerical_value_changes_preserve_projection() {
        let a = Token::new(TokenKind::Number, b"42");
        let b = Token::new(TokenKind::Number, b"1024");

        assert_ne!(a.lexeme(), b.lexeme());
        assert_eq!(a.raw(), b.raw());
        assert_eq!(a.normalized(), b.normalized());
    }

    #[test]
    fn string_literal_projection() {
        let token = Token::new(TokenKind::String, b"\"hello\"");

        assert_eq!(token.lexeme(), b"\"hello\"");
        assert_eq!(token.raw(), STRING_TOKEN);
        assert_eq!(token.normalized(), STRING_TOKEN);
    }

    #[test]
    fn string_value_changes_preserve_projection() {
        let a = Token::new(TokenKind::String, b"\"alpha\"");
        let b = Token::new(TokenKind::String, b"\"beta\"");

        assert_ne!(a.lexeme(), b.lexeme());
        assert_eq!(a.raw(), b.raw());
        assert_eq!(a.normalized(), b.normalized());
    }

    #[test]
    fn single_character_operator_projection() {
        let token = Token::new(TokenKind::Operator, b"+");

        assert_eq!(token.raw(), b"+");
        assert_eq!(token.normalized(), b"+");
    }

    #[test]
    fn multi_character_operator_projection() {
        let token = Token::new(TokenKind::Operator, b"+=");

        assert_eq!(token.raw(), b"+=");
        assert_eq!(token.normalized(), b"+=");
    }

    #[test]
    fn distinct_operators_remain_distinct() {
        let a = Token::new(TokenKind::Operator, b"+");
        let b = Token::new(TokenKind::Operator, b"-");

        assert_ne!(a.raw(), b.raw());
        assert_ne!(a.normalized(), b.normalized());
    }

    #[test]
    fn punctuation_projection() {
        let token = Token::new(TokenKind::Punctuation, b"(");

        assert_eq!(token.raw(), b"(");
        assert_eq!(token.normalized(), b"(");
    }

    #[test]
    fn fallback_projection() {
        let token = Token::new(TokenKind::Other, b"$");

        assert_eq!(token.raw(), b"$");
        assert_eq!(token.normalized(), b"$");
    }

    #[test]
    fn fallback_preserves_arbitrary_bytes() {
        let bytes = [0xFF_u8, 0xFE];

        let token = Token::new(TokenKind::Other, &bytes);

        assert_eq!(token.raw(), &bytes);
        assert_eq!(token.normalized(), &bytes);
    }

    #[test]
    fn raw_view_selection() {
        let token = Token::new(TokenKind::Identifier, b"value");

        assert_eq!(token.project(TokenView::Raw), token.raw());
    }

    #[test]
    fn normalized_view_selection() {
        let token = Token::new(TokenKind::Identifier, b"value");

        assert_eq!(token.project(TokenView::Normalized), token.normalized(),);
    }

    #[test]
    fn original_byte_length() {
        let token = Token::new(TokenKind::Identifier, b"calculate");

        assert_eq!(token.byte_len(), 9);
        assert!(!token.is_empty());
    }

    #[test]
    fn original_length_differs_from_projection_length() {
        let token = Token::new(TokenKind::Number, b"42");

        assert_eq!(token.byte_len(), 2);
        assert_eq!(token.raw().len(), 6);
        assert_eq!(token.normalized().len(), 6);
    }

    #[test]
    fn empty_lexical_fragment() {
        let token = Token::new(TokenKind::Other, b"");

        assert!(token.is_empty());
        assert_eq!(token.byte_len(), 0);
        assert!(token.raw().is_empty());
        assert!(token.normalized().is_empty());
    }

    #[test]
    fn numerical_literal_classification() {
        let token = Token::new(TokenKind::Number, b"100");

        assert!(token.is_literal());
    }

    #[test]
    fn string_literal_classification() {
        let token = Token::new(TokenKind::String, b"\"hello\"");

        assert!(token.is_literal());
    }

    #[test]
    fn non_literal_classification() {
        let categories = [
            TokenKind::Keyword,
            TokenKind::Identifier,
            TokenKind::Operator,
            TokenKind::Punctuation,
            TokenKind::Other,
        ];

        for kind in categories {
            let token = Token::new(kind, b"x");

            assert!(!token.is_literal());
        }
    }

    #[test]
    fn source_bytes_are_borrowed() {
        let source = String::from("calculate");

        let token = Token::new(TokenKind::Identifier, source.as_bytes());

        assert_eq!(token.lexeme().as_ptr(), source.as_bytes().as_ptr(),);

        assert_eq!(token.raw().as_ptr(), source.as_bytes().as_ptr(),);
    }

    #[test]
    fn copied_token_preserves_source_reference() {
        let source = String::from("calculate");

        let original = Token::new(TokenKind::Identifier, source.as_bytes());

        let copied = original;

        assert_eq!(original, copied);

        assert_eq!(original.lexeme().as_ptr(), copied.lexeme().as_ptr(),);
    }

    #[test]
    fn canonical_identifier_storage_is_shared() {
        let a = Token::new(TokenKind::Identifier, b"alpha");
        let b = Token::new(TokenKind::Identifier, b"beta");

        assert_eq!(a.normalized().as_ptr(), b.normalized().as_ptr(),);
    }

    #[test]
    fn unicode_byte_length() {
        let source = "café";

        let token = Token::new(TokenKind::Identifier, source.as_bytes());

        assert_eq!(token.byte_len(), 5);
        assert_eq!(token.raw(), source.as_bytes());
        assert_eq!(token.normalized(), IDENTIFIER_TOKEN);
    }

    #[test]
    fn token_equality_preserves_original_lexeme() {
        let a = Token::new(TokenKind::Identifier, b"alpha");
        let b = Token::new(TokenKind::Identifier, b"beta");

        assert_ne!(a, b);
        assert_eq!(a.normalized(), b.normalized());
    }

    #[test]
    fn token_equality_preserves_category() {
        let a = Token::new(TokenKind::Keyword, b"value");
        let b = Token::new(TokenKind::Identifier, b"value");

        assert_ne!(a, b);
    }

    #[test]
    fn token_category_uses_one_byte() {
        assert_eq!(std::mem::size_of::<TokenKind>(), 1);
        assert_eq!(std::mem::size_of::<TokenView>(), 1);
    }

    #[test]
    fn constant_token_construction() {
        const TOKEN: Token<'static> = Token::new(TokenKind::Keyword, b"return");

        const RAW: &[u8] = TOKEN.raw();
        const NORMALIZED: &[u8] = TOKEN.normalized();

        assert_eq!(RAW, b"return");
        assert_eq!(NORMALIZED, b"return");
    }

    #[test]
    fn complete_projection_contract() {
        type ProjectionCase<'a> = (TokenKind, &'a [u8], &'a [u8], &'a [u8]);

        // Exercise every token category through both lexical views.
        let cases: [ProjectionCase<'_>; 7] = [
            (TokenKind::Keyword, b"return", b"return", b"return"),
            (TokenKind::Identifier, b"value", b"value", b"IDENT"),
            (TokenKind::Number, b"42", b"NUMBER", b"NUMBER"),
            (TokenKind::String, b"\"hello\"", b"STRING", b"STRING"),
            (TokenKind::Operator, b"+=", b"+=", b"+="),
            (TokenKind::Punctuation, b"(", b"(", b"("),
            (TokenKind::Other, b"$", b"$", b"$"),
        ];

        for (kind, lexeme, raw, normalized) in cases {
            let token = Token::new(kind, lexeme);

            assert_eq!(token.raw(), raw);
            assert_eq!(token.normalized(), normalized);
            assert_eq!(token.project(TokenView::Raw), raw);
            assert_eq!(token.project(TokenView::Normalized), normalized,);
        }
    }
}
