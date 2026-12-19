//! WGSL lexer and numeric literal parsing.
//!
//! This module is the first slice of the phase-2 WGSL front end. It turns WGSL
//! source text into a flat token stream and parses WGSL numeric literals into
//! typed values. It is a port of naga's WGSL lexer
//! (`naga/src/front/wgsl/parse/lexer.rs`) and number parser
//! (`naga/src/front/wgsl/parse/number.rs`) at wgpu pin
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`, plus the WGSL keyword, reserved
//! word and syntactic token tables (WGSL 1.0 / draft, spec sections "Keyword
//! Summary" and "Syntactic Tokens").
//!
//! # What is covered
//!
//! * All 26 WGSL keywords ([`Keyword`]) and all 146 reserved words
//!   ([`RESERVED_WORDS`]).
//! * Unicode identifiers following the WGSL XID_Start / XID_Continue rule.
//! * All WGSL numeric literal forms: decimal and hexadecimal integers
//!   (abstract, `i`/`u`, and the naga `li`/`lu` extensions), decimal and
//!   hexadecimal floating point literals (abstract, `h`/`f`/`lf` suffixes),
//!   parsed to [`Number`] with WGSL/naga overflow and exactness rules.
//! * Every syntactic token in the WGSL spec: delimiters, `->`, `==`, `!=`,
//!   `<=`, `>=`, `&&`, `||`, `<<`, `>>`, all compound assignments, `++`, `--`,
//!   `_`, `@`, and the template-list variants [`Punct::TemplateArgsStart`] /
//!   [`Punct::TemplateArgsEnd`].
//! * Line comments, nested block comments, doc comments (`///`, `/**`) and
//!   module doc comments (`//!`, `/*!`), plus all Unicode blankspace and line
//!   break code points WGSL defines.
//! * The WGSL template list discovery algorithm (see [`LexOptions`]), so that
//!   nested generic types such as `array<vec4<f32>>` lex as two template ends
//!   rather than a `>>` shift operator.
//! * Byte spans ([`Span`]), 1-based line/column positions ([`SourcePosition`],
//!   [`position_at`]), and lexical errors with spans ([`LexError`]).
//! * WGSL has no string literals; as a naga-compatible extension the
//!   `debugPrintf` string form `"..."` is recognised as
//!   [`TokenKind::StringLiteral`]. See "Deviations" below.
//!
//! # API overview
//!
//! ```
//! use wgpu_rattle::wgsl_lexer::{lex, Keyword, Punct, TokenKind};
//!
//! let tokens = lex("let x: i32 = 0x2a;").unwrap();
//! assert_eq!(tokens[0].kind, TokenKind::Keyword(Keyword::Let));
//! assert_eq!(tokens[1].kind, TokenKind::Identifier("x".to_string()));
//! assert_eq!(tokens[4].kind, TokenKind::Punct(Punct::Equal));
//! assert_eq!(tokens[5].text("let x: i32 = 0x2a;"), "0x2a");
//! ```
//!
//! There are two layers:
//!
//! * [`lex`] / [`lex_with_options`] tokenize a whole `&str` and return
//!   `Result<Vec<Token>, LexError>`. This is the convenient entry point for a
//!   parser that wants an indexable token buffer.
//! * [`Lexer`] is the streaming form: [`Lexer::new`], [`Lexer::with_options`]
//!   and [`Lexer::next_token`] yield `Result<Option<Token>, LexError>`.
//!   `Ok(None)` marks end of input. A lexical error is sticky: once an error
//!   has been returned, later calls return the same error again.
//!
//! Tokens are owned ([`TokenKind::Identifier`] carries a `String`) so a parser
//! can keep them without borrowing the source. `Token::text(source)` (or
//! `span.text(source)`) recovers the exact source spelling for diagnostics.
//!
//! By default whitespace and comments are dropped (they are trivia) and doc
//! comments are dropped as well. [`LexOptions`] can keep trivia
//! ([`TokenKind::Whitespace`], [`TokenKind::Comment`]) and/or doc comments
//! ([`TokenKind::DocComment`], [`TokenKind::ModuleDocComment`]).
//!
//! `true` and `false` are WGSL keywords, so they lex as
//! `TokenKind::Keyword(Keyword::True)` / `Keyword::False`; use
//! [`TokenKind::as_bool`] if a boolean value is wanted.
//!
//! # Deviations from naga
//!
//! * naga returns `Token::Unknown(c)` for invalid characters, `Token::Number(Err(..))`
//!   for invalid numbers and `Token::UnterminatedBlockComment` for an unclosed
//!   block comment, leaving the diagnosis to the parser. This module reports
//!   those as [`LexError`] values with spans instead ([`LexErrorKind`] keeps
//!   the distinction, e.g. [`NumberError::Invalid`] vs
//!   [`NumberError::NotRepresentable`]).
//! * naga's lexer returns `Word` for keywords and reserved words and lets the
//!   parser sort them out. Here they are classified as
//!   [`TokenKind::Keyword`] / [`TokenKind::ReservedWord`]; a bare `_` is
//!   [`Punct::Underscore`] (the spec lists `_` as a syntactic token) rather
//!   than `Word("_")`. Identifier validity helpers ([`is_valid_identifier`])
//!   cover the `__` prefix and keyword/reserved-word rules.
//! * Template list discovery is implemented as in naga and is **on** by
//!   default (naga's lexer always does it). Pass
//!   `LexOptions { template_lists: false, .. }` for a raw lexer that always
//!   produces `<`, `>`, `<<`, `>>`, `<=`, `>=`, `<<=`, `>>=`. With discovery
//!   on, `>` tokens that close a template list are split when necessary, so
//!   `array<vec4<f32>>` has two [`Punct::TemplateArgsEnd`] tokens and
//!   `foo<T>=x` has `TemplateArgsEnd` followed by `=`.
//! * naga's pin returns `NumberError::NotRepresentable` for hexadecimal
//!   floating point literals with the `h` (f16) suffix (a `TODO` in
//!   `number.rs`). This port implements f16 conversion for both decimal and
//!   hexadecimal literals. It also handles hex mantissas longer than 128
//!   bits: all-zero dropped digits shift the exponent (`0x1` followed by 40
//!   zeros is a power of two), while a nonzero dropped digit is
//!   `NotRepresentable` (naga's pin wraps silently in `u128`).
//! * A string literal uses naga's `debugPrintf` extension: raw content between
//!   quotes is returned without escape decoding. An unterminated string is a
//!   [`LexErrorKind::UnterminatedStringLiteral`] error (naga emits
//!   `Unknown('"')` and continues).
//! * Doc comments are skipped by default (as naga's parser does); with
//!   `include_doc_comments` they carry their full source text including the
//!   `///`, `/**`, `//!` or `/*!` introducer, like naga.
//! * Identifier Unicode tables are generated from the XID_Start/XID_Continue
//!   properties of Python 3.9's Unicode 13.0 database; naga links the
//!   `unicode-ident` crate, which tracks a newer Unicode release. The
//!   difference is confined to code points added after Unicode 13.
//! * There is no `End` token: [`Lexer::next_token`] returns `Ok(None)`.
//!
//! `#[must_use]`/`Display`/`std::error::Error` are deliberately not
//! implemented; [`LexError::message`] returns a static description instead.
//!
//! # Rattle
//!
//! This file is written for the Rattle Rust dialect: no closures, no iterator
//! adapters, no `unsafe`, no `format!`, no `unwrap`/`expect`/`panic!`, and
//! only `Vec`/`String` methods (`new`, `push`, `push_str`, `len`, indexing,
//! `truncate`) plus plain loops. Standalone numeric helpers return
//! [`NumberError`] rather than panicking.

// ===========================================================================
// Spans and source positions
// ===========================================================================

/// A half-open byte range `[start, end)` into a WGSL source string.
///
/// Spans are byte offsets, exactly like Rust string indices and naga's `Span`.
/// Use [`Span::text`] to recover the covered source text, and
/// [`Span::start_position`] / [`Span::end_position`] for 1-based line/column
/// diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Span {
    /// Byte offset of the first byte of the span.
    pub start: usize,
    /// Byte offset one past the last byte of the span.
    pub end: usize,
}

impl Span {
    /// Construct a span from a byte range. The range is not validated here;
    /// out-of-range spans simply return the empty string from [`Span::text`].
    pub fn new(start: usize, end: usize) -> Self {
        Span { start, end }
    }

    /// Number of bytes covered. Returns 0 for an inverted range.
    pub fn len(&self) -> usize {
        if self.end >= self.start {
            self.end - self.start
        } else {
            0
        }
    }

    /// Whether the span covers no bytes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether `offset` lies in the half-open range `[start, end)`.
    pub fn contains(&self, offset: usize) -> bool {
        offset >= self.start && offset < self.end
    }

    /// The smallest span covering both `self` and `other`.
    pub fn merge(&self, other: &Span) -> Span {
        let start = if self.start < other.start {
            self.start
        } else {
            other.start
        };
        let end = if self.end > other.end {
            self.end
        } else {
            other.end
        };
        Span { start, end }
    }

    /// The source text covered by this span, or `""` when the span is out of
    /// range or does not lie on UTF-8 character boundaries.
    pub fn text<'a>(&self, source: &'a str) -> &'a str {
        text_between(source, self.start, self.end)
    }

    /// 1-based line/column of the first byte of the span.
    pub fn start_position(&self, source: &str) -> SourcePosition {
        position_at(source, self.start)
    }

    /// 1-based line/column of the end of the span (the byte just past it).
    pub fn end_position(&self, source: &str) -> SourcePosition {
        position_at(source, self.end)
    }
}

/// A location in WGSL source text: byte offset plus 1-based line and column.
///
/// `column` counts Unicode scalar values (not bytes and not UTF-16 units), so a
/// multi-byte character advances the column by one. A tab counts as one
/// column. Lines are separated by WGSL line breaks: LF, VT, FF, CR (alone or
/// followed by LF), NEL (U+0085), LS (U+2028) and PS (U+2029).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SourcePosition {
    /// Clamped byte offset this position refers to.
    pub offset: usize,
    /// 1-based line number.
    pub line: u32,
    /// 1-based column number, counted in Unicode scalar values.
    pub column: u32,
}

impl SourcePosition {
    /// Construct a source position.
    pub fn new(offset: usize, line: u32, column: u32) -> Self {
        SourcePosition {
            offset,
            line,
            column,
        }
    }
}

/// Compute the 1-based line and column of a byte offset in `source`.
///
/// `offset` is clamped to `source.len()`. Offsets inside a multi-byte UTF-8
/// scalar are reported at the scalar's start. Columns count Unicode scalar
/// values. CRLF counts as a single line break (see [`SourcePosition`]).
pub fn position_at(source: &str, offset: usize) -> SourcePosition {
    let bytes = source.as_bytes();
    let limit = if offset < bytes.len() {
        offset
    } else {
        bytes.len()
    };
    let mut i: usize = 0;
    let mut line: u32 = 1;
    let mut column: u32 = 1;
    while i < limit {
        let (code, width) = decode_scalar(bytes, i);
        if i + width > limit {
            break;
        }
        if code == 0x0D && i + 1 < bytes.len() && bytes[i + 1] == 0x0A {
            // CRLF is a single line break. If the offset falls inside the
            // pair (between CR and LF), report the position before the break.
            if i + 2 > limit {
                break;
            }
            line += 1;
            column = 1;
            i += 2;
        } else if is_line_break_code(code) {
            line += 1;
            column = 1;
            i += width;
        } else {
            column += 1;
            i += width;
        }
    }
    SourcePosition {
        offset: limit,
        line,
        column,
    }
}

// ===========================================================================
// Keywords and reserved words
// ===========================================================================

/// The 26 WGSL keywords (WGSL spec section "Keyword Summary").
///
/// `true` and `false` are keywords in WGSL; use [`TokenKind::as_bool`] to read
/// them as boolean literals. Keywords are never valid identifiers; see
/// [`is_valid_identifier`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Keyword {
    Alias,
    Break,
    Case,
    Const,
    ConstAssert,
    Continue,
    Continuing,
    Default,
    Diagnostic,
    Discard,
    Else,
    Enable,
    False,
    Fn,
    For,
    If,
    Let,
    Loop,
    Override,
    Requires,
    Return,
    Struct,
    Switch,
    True,
    Var,
    While,
}

impl Keyword {
    /// The source spelling of this keyword.
    pub fn as_str(self) -> &'static str {
        match self {
            Keyword::Alias => "alias",
            Keyword::Break => "break",
            Keyword::Case => "case",
            Keyword::Const => "const",
            Keyword::ConstAssert => "const_assert",
            Keyword::Continue => "continue",
            Keyword::Continuing => "continuing",
            Keyword::Default => "default",
            Keyword::Diagnostic => "diagnostic",
            Keyword::Discard => "discard",
            Keyword::Else => "else",
            Keyword::Enable => "enable",
            Keyword::False => "false",
            Keyword::Fn => "fn",
            Keyword::For => "for",
            Keyword::If => "if",
            Keyword::Let => "let",
            Keyword::Loop => "loop",
            Keyword::Override => "override",
            Keyword::Requires => "requires",
            Keyword::Return => "return",
            Keyword::Struct => "struct",
            Keyword::Switch => "switch",
            Keyword::True => "true",
            Keyword::Var => "var",
            Keyword::While => "while",
        }
    }

    /// Look up the keyword with the given spelling, if any.
    pub fn lookup(word: &str) -> Option<Keyword> {
        match word {
            "alias" => Some(Keyword::Alias),
            "break" => Some(Keyword::Break),
            "case" => Some(Keyword::Case),
            "const" => Some(Keyword::Const),
            "const_assert" => Some(Keyword::ConstAssert),
            "continue" => Some(Keyword::Continue),
            "continuing" => Some(Keyword::Continuing),
            "default" => Some(Keyword::Default),
            "diagnostic" => Some(Keyword::Diagnostic),
            "discard" => Some(Keyword::Discard),
            "else" => Some(Keyword::Else),
            "enable" => Some(Keyword::Enable),
            "false" => Some(Keyword::False),
            "fn" => Some(Keyword::Fn),
            "for" => Some(Keyword::For),
            "if" => Some(Keyword::If),
            "let" => Some(Keyword::Let),
            "loop" => Some(Keyword::Loop),
            "override" => Some(Keyword::Override),
            "requires" => Some(Keyword::Requires),
            "return" => Some(Keyword::Return),
            "struct" => Some(Keyword::Struct),
            "switch" => Some(Keyword::Switch),
            "true" => Some(Keyword::True),
            "var" => Some(Keyword::Var),
            "while" => Some(Keyword::While),
            _ => None,
        }
    }

    /// Every keyword in WGSL spec order.
    pub fn all() -> Vec<Keyword> {
        let mut all = Vec::new();
        all.push(Keyword::Alias);
        all.push(Keyword::Break);
        all.push(Keyword::Case);
        all.push(Keyword::Const);
        all.push(Keyword::ConstAssert);
        all.push(Keyword::Continue);
        all.push(Keyword::Continuing);
        all.push(Keyword::Default);
        all.push(Keyword::Diagnostic);
        all.push(Keyword::Discard);
        all.push(Keyword::Else);
        all.push(Keyword::Enable);
        all.push(Keyword::False);
        all.push(Keyword::Fn);
        all.push(Keyword::For);
        all.push(Keyword::If);
        all.push(Keyword::Let);
        all.push(Keyword::Loop);
        all.push(Keyword::Override);
        all.push(Keyword::Requires);
        all.push(Keyword::Return);
        all.push(Keyword::Struct);
        all.push(Keyword::Switch);
        all.push(Keyword::True);
        all.push(Keyword::Var);
        all.push(Keyword::While);
        all
    }
}

/// The 26 WGSL keyword spellings, in the order of [`Keyword`].
pub const KEYWORDS: &[&str; 26] = &[
    "alias",
    "break",
    "case",
    "const",
    "const_assert",
    "continue",
    "continuing",
    "default",
    "diagnostic",
    "discard",
    "else",
    "enable",
    "false",
    "fn",
    "for",
    "if",
    "let",
    "loop",
    "override",
    "requires",
    "return",
    "struct",
    "switch",
    "true",
    "var",
    "while",
];

/// The 146 WGSL reserved words (WGSL spec section "Reserved Words", sorted by
/// byte order so binary search can be used).
///
/// A WGSL module must not contain a reserved word. The lexer emits them as
/// [`TokenKind::ReservedWord`] instead of failing, matching naga where the
/// parser rejects them; [`is_valid_identifier`] also rejects them.
pub const RESERVED_WORDS: &[&str; 146] = &[
    "NULL",
    "Self",
    "abstract",
    "active",
    "alignas",
    "alignof",
    "as",
    "asm",
    "asm_fragment",
    "async",
    "attribute",
    "auto",
    "await",
    "become",
    "cast",
    "catch",
    "class",
    "co_await",
    "co_return",
    "co_yield",
    "coherent",
    "column_major",
    "common",
    "compile",
    "compile_fragment",
    "concept",
    "const_cast",
    "consteval",
    "constexpr",
    "constinit",
    "crate",
    "debugger",
    "decltype",
    "delete",
    "demote",
    "demote_to_helper",
    "do",
    "dynamic_cast",
    "enum",
    "explicit",
    "export",
    "extends",
    "extern",
    "external",
    "fallthrough",
    "filter",
    "final",
    "finally",
    "friend",
    "from",
    "fxgroup",
    "get",
    "goto",
    "groupshared",
    "highp",
    "impl",
    "implements",
    "import",
    "inline",
    "instanceof",
    "interface",
    "layout",
    "lowp",
    "macro",
    "macro_rules",
    "match",
    "mediump",
    "meta",
    "mod",
    "module",
    "move",
    "mut",
    "mutable",
    "namespace",
    "new",
    "nil",
    "noexcept",
    "noinline",
    "nointerpolation",
    "non_coherent",
    "noncoherent",
    "noperspective",
    "null",
    "nullptr",
    "of",
    "operator",
    "package",
    "packoffset",
    "partition",
    "pass",
    "patch",
    "pixelfragment",
    "precise",
    "precision",
    "premerge",
    "priv",
    "protected",
    "pub",
    "public",
    "readonly",
    "ref",
    "regardless",
    "register",
    "reinterpret_cast",
    "require",
    "resource",
    "restrict",
    "self",
    "set",
    "shared",
    "sizeof",
    "smooth",
    "snorm",
    "static",
    "static_assert",
    "static_cast",
    "std",
    "subroutine",
    "super",
    "target",
    "template",
    "this",
    "thread_local",
    "throw",
    "trait",
    "try",
    "type",
    "typedef",
    "typeid",
    "typename",
    "typeof",
    "union",
    "unless",
    "unorm",
    "unsafe",
    "unsized",
    "use",
    "using",
    "varying",
    "virtual",
    "volatile",
    "wgsl",
    "where",
    "with",
    "writeonly",
    "yield",
];

/// Whether `word` is one of the 26 WGSL keywords.
pub fn is_keyword(word: &str) -> bool {
    match Keyword::lookup(word) {
        Some(_) => true,
        None => false,
    }
}

/// Whether `word` is one of the 146 WGSL reserved words.
pub fn is_reserved_word(word: &str) -> bool {
    sorted_str_contains(RESERVED_WORDS, word)
}

/// Whether `word` is a WGSL keyword or reserved word (naga's `RESERVED` set).
pub fn is_reserved_or_keyword(word: &str) -> bool {
    is_keyword(word) || is_reserved_word(word)
}

fn sorted_str_contains(words: &[&str], word: &str) -> bool {
    let mut lo: usize = 0;
    let mut hi: usize = words.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let cmp = cmp_str(word, words[mid]);
        if cmp < 0 {
            hi = mid;
        } else if cmp > 0 {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    false
}

fn cmp_str(a: &str, b: &str) -> i32 {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let mut i: usize = 0;
    while i < ab.len() && i < bb.len() {
        if ab[i] < bb[i] {
            return -1;
        }
        if ab[i] > bb[i] {
            return 1;
        }
        i += 1;
    }
    if ab.len() < bb.len() {
        -1
    } else if ab.len() > bb.len() {
        1
    } else {
        0
    }
}

/// Whether `text` is a valid WGSL identifier.
///
/// This applies the complete WGSL identifier rule: the first scalar must be
/// XID_Start or `_`, the rest XID_Continue; it must not be `_`, must not start
/// with two underscores (`__` is reserved for the implementation), and must
/// not be a keyword or reserved word. Note that the lexer itself still emits
/// `__foo` as an identifier token and reserved words as
/// [`TokenKind::ReservedWord`]; this helper is for the parser's declaration
/// and reference checks.
pub fn is_valid_identifier(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() == 0 {
        return false;
    }
    if text == "_" {
        return false;
    }
    if bytes.len() >= 2 && bytes[0] == b'_' && bytes[1] == b'_' {
        return false;
    }
    if is_reserved_or_keyword(text) {
        return false;
    }
    let mut i: usize = 0;
    while i < bytes.len() {
        let (code, width) = decode_scalar(bytes, i);
        if i == 0 {
            if !is_word_start_code(code) {
                return false;
            }
        } else if !is_word_continue_code(code) {
            return false;
        }
        i += width;
    }
    true
}

/// Whether `c` may start a WGSL identifier (XID_Start or `_`).
pub fn is_identifier_start(c: char) -> bool {
    is_word_start_code(c as u32)
}

/// Whether `c` may continue a WGSL identifier (XID_Continue).
pub fn is_identifier_continue(c: char) -> bool {
    is_word_continue_code(c as u32)
}

// ===========================================================================
// Syntactic tokens
// ===========================================================================

/// Every WGSL syntactic token (punctuation and operator).
///
/// The two template variants are produced only by template list discovery
/// (see [`LexOptions::template_lists`]); in raw mode `<` is always
/// [`Punct::LessThan`] and `>` is always [`Punct::GreaterThan`] or part of a
/// longer operator. [`Punct::as_str`] returns the source spelling for all
/// variants (`"<"` and `">"` for the template variants).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Punct {
    // Delimiters.
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    // Punctuation.
    At,
    Colon,
    Comma,
    Semicolon,
    Period,
    Underscore,
    // Single-character operators.
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Tilde,
    Caret,
    Ampersand,
    Pipe,
    Bang,
    Equal,
    LessThan,
    GreaterThan,
    // Increment / decrement.
    PlusPlus,
    MinusMinus,
    // Compound assignment.
    PlusEqual,
    MinusEqual,
    StarEqual,
    SlashEqual,
    PercentEqual,
    CaretEqual,
    AmpersandEqual,
    PipeEqual,
    // Comparisons and logical operators.
    EqualEqual,
    BangEqual,
    LessThanEqual,
    GreaterThanEqual,
    AndAnd,
    PipePipe,
    // Shifts.
    ShiftLeft,
    ShiftRight,
    ShiftLeftEqual,
    ShiftRightEqual,
    // Arrow.
    Arrow,
    // Template list discovery results (textually `<` and `>`).
    TemplateArgsStart,
    TemplateArgsEnd,
}

impl Punct {
    /// The source spelling of this token. The template variants spell `<` and
    /// `>`.
    pub fn as_str(self) -> &'static str {
        match self {
            Punct::LParen => "(",
            Punct::RParen => ")",
            Punct::LBracket => "[",
            Punct::RBracket => "]",
            Punct::LBrace => "{",
            Punct::RBrace => "}",
            Punct::At => "@",
            Punct::Colon => ":",
            Punct::Comma => ",",
            Punct::Semicolon => ";",
            Punct::Period => ".",
            Punct::Underscore => "_",
            Punct::Plus => "+",
            Punct::Minus => "-",
            Punct::Star => "*",
            Punct::Slash => "/",
            Punct::Percent => "%",
            Punct::Tilde => "~",
            Punct::Caret => "^",
            Punct::Ampersand => "&",
            Punct::Pipe => "|",
            Punct::Bang => "!",
            Punct::Equal => "=",
            Punct::LessThan => "<",
            Punct::GreaterThan => ">",
            Punct::PlusPlus => "++",
            Punct::MinusMinus => "--",
            Punct::PlusEqual => "+=",
            Punct::MinusEqual => "-=",
            Punct::StarEqual => "*=",
            Punct::SlashEqual => "/=",
            Punct::PercentEqual => "%=",
            Punct::CaretEqual => "^=",
            Punct::AmpersandEqual => "&=",
            Punct::PipeEqual => "|=",
            Punct::EqualEqual => "==",
            Punct::BangEqual => "!=",
            Punct::LessThanEqual => "<=",
            Punct::GreaterThanEqual => ">=",
            Punct::AndAnd => "&&",
            Punct::PipePipe => "||",
            Punct::ShiftLeft => "<<",
            Punct::ShiftRight => ">>",
            Punct::ShiftLeftEqual => "<<=",
            Punct::ShiftRightEqual => ">>=",
            Punct::Arrow => "->",
            Punct::TemplateArgsStart => "<",
            Punct::TemplateArgsEnd => ">",
        }
    }

    /// Look up the raw syntactic token with the given spelling.
    ///
    /// This never returns the template variants: `"<"` maps to
    /// [`Punct::LessThan`] and `">"` maps to [`Punct::GreaterThan`]. Returns
    /// `None` for any text that is not a single WGSL syntactic token.
    pub fn lookup(text: &str) -> Option<Punct> {
        match text {
            "(" => Some(Punct::LParen),
            ")" => Some(Punct::RParen),
            "[" => Some(Punct::LBracket),
            "]" => Some(Punct::RBracket),
            "{" => Some(Punct::LBrace),
            "}" => Some(Punct::RBrace),
            "@" => Some(Punct::At),
            ":" => Some(Punct::Colon),
            "," => Some(Punct::Comma),
            ";" => Some(Punct::Semicolon),
            "." => Some(Punct::Period),
            "_" => Some(Punct::Underscore),
            "+" => Some(Punct::Plus),
            "-" => Some(Punct::Minus),
            "*" => Some(Punct::Star),
            "/" => Some(Punct::Slash),
            "%" => Some(Punct::Percent),
            "~" => Some(Punct::Tilde),
            "^" => Some(Punct::Caret),
            "&" => Some(Punct::Ampersand),
            "|" => Some(Punct::Pipe),
            "!" => Some(Punct::Bang),
            "=" => Some(Punct::Equal),
            "<" => Some(Punct::LessThan),
            ">" => Some(Punct::GreaterThan),
            "++" => Some(Punct::PlusPlus),
            "--" => Some(Punct::MinusMinus),
            "+=" => Some(Punct::PlusEqual),
            "-=" => Some(Punct::MinusEqual),
            "*=" => Some(Punct::StarEqual),
            "/=" => Some(Punct::SlashEqual),
            "%=" => Some(Punct::PercentEqual),
            "^=" => Some(Punct::CaretEqual),
            "&=" => Some(Punct::AmpersandEqual),
            "|=" => Some(Punct::PipeEqual),
            "==" => Some(Punct::EqualEqual),
            "!=" => Some(Punct::BangEqual),
            "<=" => Some(Punct::LessThanEqual),
            ">=" => Some(Punct::GreaterThanEqual),
            "&&" => Some(Punct::AndAnd),
            "||" => Some(Punct::PipePipe),
            "<<" => Some(Punct::ShiftLeft),
            ">>" => Some(Punct::ShiftRight),
            "<<=" => Some(Punct::ShiftLeftEqual),
            ">>=" => Some(Punct::ShiftRightEqual),
            "->" => Some(Punct::Arrow),
            _ => None,
        }
    }

    /// Every syntactic token in enum order.
    pub fn all() -> Vec<Punct> {
        let mut all = Vec::new();
        all.push(Punct::LParen);
        all.push(Punct::RParen);
        all.push(Punct::LBracket);
        all.push(Punct::RBracket);
        all.push(Punct::LBrace);
        all.push(Punct::RBrace);
        all.push(Punct::At);
        all.push(Punct::Colon);
        all.push(Punct::Comma);
        all.push(Punct::Semicolon);
        all.push(Punct::Period);
        all.push(Punct::Underscore);
        all.push(Punct::Plus);
        all.push(Punct::Minus);
        all.push(Punct::Star);
        all.push(Punct::Slash);
        all.push(Punct::Percent);
        all.push(Punct::Tilde);
        all.push(Punct::Caret);
        all.push(Punct::Ampersand);
        all.push(Punct::Pipe);
        all.push(Punct::Bang);
        all.push(Punct::Equal);
        all.push(Punct::LessThan);
        all.push(Punct::GreaterThan);
        all.push(Punct::PlusPlus);
        all.push(Punct::MinusMinus);
        all.push(Punct::PlusEqual);
        all.push(Punct::MinusEqual);
        all.push(Punct::StarEqual);
        all.push(Punct::SlashEqual);
        all.push(Punct::PercentEqual);
        all.push(Punct::CaretEqual);
        all.push(Punct::AmpersandEqual);
        all.push(Punct::PipeEqual);
        all.push(Punct::EqualEqual);
        all.push(Punct::BangEqual);
        all.push(Punct::LessThanEqual);
        all.push(Punct::GreaterThanEqual);
        all.push(Punct::AndAnd);
        all.push(Punct::PipePipe);
        all.push(Punct::ShiftLeft);
        all.push(Punct::ShiftRight);
        all.push(Punct::ShiftLeftEqual);
        all.push(Punct::ShiftRightEqual);
        all.push(Punct::Arrow);
        all.push(Punct::TemplateArgsStart);
        all.push(Punct::TemplateArgsEnd);
        all
    }
}

// ===========================================================================
// Numeric literals
// ===========================================================================

/// Why a numeric literal could not be parsed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NumberError {
    /// The text is not a number in the WGSL grammar (for example `0x`, `1e`,
    /// `00` or `0x1.2p`).
    Invalid,
    /// The text is syntactically a literal but its value is not representable
    /// in the requested type (overflow), or a hexadecimal floating point
    /// literal is not exactly representable in the requested format.
    NotRepresentable,
}

impl NumberError {
    /// A short static description of the error.
    pub fn message(self) -> &'static str {
        match self {
            NumberError::Invalid => "invalid numeric literal",
            NumberError::NotRepresentable => "numeric literal is not representable",
        }
    }
}

/// An IEEE 754 binary16 (WGSL `f16`) value stored as its 16-bit encoding.
///
/// WGSL's `f16` extension is not part of Rust's primitive types, and this
/// crate has no `half` dependency, so the lexer carries a small self-contained
/// `F16`. Conversions round to nearest, ties to even, and preserve signed zero,
/// infinities and NaN.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct F16(pub u16);

impl F16 {
    /// Construct from the raw 16-bit IEEE binary16 encoding.
    pub fn from_bits(bits: u16) -> Self {
        F16(bits)
    }

    /// The raw 16-bit IEEE binary16 encoding.
    pub fn to_bits(self) -> u16 {
        self.0
    }

    /// Convert an `f32` to binary16 with round-to-nearest, ties-to-even.
    pub fn from_f32(value: f32) -> Self {
        F16::from_f64(value as f64)
    }

    /// Convert an `f64` to binary16 with round-to-nearest, ties-to-even.
    ///
    /// Values too large for binary16 become infinity (and are rejected by the
    /// literal parser through [`F16::is_finite`]); values too small round to
    /// (possibly signed) zero or a subnormal.
    pub fn from_f64(value: f64) -> Self {
        let bits = value.to_bits();
        let sign: u16 = if (bits >> 63) != 0 { 0x8000 } else { 0 };
        let exponent: u32 = ((bits >> 52) & 0x7FF) as u32;
        let fraction: u64 = bits & 0x000F_FFFF_FFFF_FFFF;
        if exponent == 0x7FF {
            if fraction != 0 {
                return F16(sign | 0x7E00);
            }
            return F16(sign | 0x7C00);
        }
        if exponent == 0 {
            // Zero or an f64 subnormal; both are far below binary16's range.
            return F16(sign);
        }
        let mantissa: u64 = fraction | 0x0010_0000_0000_0000;
        let exp: i32 = exponent as i32 - 1023;
        if exp > 15 {
            return F16(sign | 0x7C00);
        }
        if exp >= -14 {
            let mut rounded: u64 = round_shift_right_u64(mantissa, 42);
            let mut normal_exp: i32 = exp;
            if rounded == 2048 {
                rounded = 1024;
                normal_exp += 1;
            }
            if normal_exp > 15 {
                return F16(sign | 0x7C00);
            }
            let exp_field: u16 = (normal_exp + 15) as u16;
            let frac_field: u16 = (rounded - 1024) as u16;
            return F16(sign | (exp_field << 10) | frac_field);
        }
        // Subnormal binary16: units of 2^-24. The value is mantissa * 2^(exp-52).
        let shift: i32 = 28 - exp;
        let rounded: u64 = if shift >= 64 {
            0
        } else {
            round_shift_right_u64(mantissa, shift)
        };
        if rounded == 0 {
            return F16(sign);
        }
        if rounded >= 1024 {
            // Rounded up to the smallest normal binary16.
            return F16(sign | 0x0400);
        }
        F16(sign | (rounded as u16))
    }

    /// Convert to `f32` (exact; every binary16 value is an `f32` value).
    pub fn to_f32(self) -> f32 {
        let bits = self.0;
        let sign: u32 = ((bits & 0x8000) as u32) << 16;
        let exp: u32 = ((bits >> 10) & 0x1F) as u32;
        let frac: u32 = (bits & 0x03FF) as u32;
        if exp == 0 {
            if frac == 0 {
                return f32::from_bits(sign);
            }
            let mut mantissa = frac;
            let mut exponent: i32 = -14;
            while (mantissa & 0x0400) == 0 {
                mantissa <<= 1;
                exponent -= 1;
            }
            mantissa &= 0x03FF;
            let f32_exp: u32 = (exponent + 127) as u32;
            return f32::from_bits(sign | (f32_exp << 23) | (mantissa << 13));
        }
        if exp == 31 {
            if frac == 0 {
                return f32::from_bits(sign | 0x7F80_0000);
            }
            return f32::from_bits(sign | 0x7FC0_0000 | (frac << 13));
        }
        let f32_exp: u32 = (exp as i32 - 15 + 127) as u32;
        f32::from_bits(sign | (f32_exp << 23) | (frac << 13))
    }

    /// Convert to `f64` through the exact `f32` value.
    pub fn to_f64(self) -> f64 {
        self.to_f32() as f64
    }

    /// Whether this is a finite value (not infinity or NaN).
    pub fn is_finite(self) -> bool {
        ((self.0 >> 10) & 0x1F) != 0x1F
    }

    /// Whether this is NaN.
    pub fn is_nan(self) -> bool {
        ((self.0 >> 10) & 0x1F) == 0x1F && (self.0 & 0x03FF) != 0
    }

    /// Whether this is positive or negative infinity.
    pub fn is_infinite(self) -> bool {
        ((self.0 >> 10) & 0x1F) == 0x1F && (self.0 & 0x03FF) == 0
    }

    /// Whether this is zero (positive or negative).
    pub fn is_zero(self) -> bool {
        (self.0 & 0x7FFF) == 0
    }

    /// Whether the sign bit is set.
    pub fn is_sign_negative(self) -> bool {
        (self.0 & 0x8000) != 0
    }
}

/// Which optional WGSL extension a numeric literal's type needs (`f16`,
/// `f64`, or 64-bit integers), matching naga's `requires_enable_extension`.
/// The lexer does not enforce extension enabling; the parser/validator can.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NumberExtension {
    F16,
    F64,
    Int64,
}

/// A parsed WGSL numeric literal, mirroring naga's `Number` enum.
///
/// Unsuffixed literals are abstract: integers become [`Number::AbstractInt`]
/// and any literal with a decimal point or exponent becomes
/// [`Number::AbstractFloat`]. Suffixes select the concrete type:
/// `i` → [`Number::I32`], `u` → [`Number::U32`], `li` → [`Number::I64`],
/// `lu` → [`Number::U64`], `h` → [`Number::F16`], `f` → [`Number::F32`],
/// `lf` → [`Number::F64`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Number {
    /// Abstract integer, `-2^63 <= i < 2^63` (WGSL abstract-int).
    AbstractInt(i64),
    /// Abstract float, IEEE-754 binary64 (WGSL abstract-float).
    AbstractFloat(f64),
    /// Concrete `i32` (`i` suffix).
    I32(i32),
    /// Concrete `u32` (`u` suffix).
    U32(u32),
    /// Concrete `i64` (`li` suffix; wgpu `wgpu_int64` extension).
    I64(i64),
    /// Concrete `u64` (`lu` suffix; wgpu `wgpu_int64` extension).
    U64(u64),
    /// Concrete `f16` (`h` suffix; WGSL `f16` extension).
    F16(F16),
    /// Concrete `f32` (`f` suffix).
    F32(f32),
    /// Concrete `f64` (`lf` suffix; wgpu `wgpu_f64` extension).
    F64(f64),
}

impl Number {
    /// Whether this is an integer literal type (abstract or concrete).
    pub fn is_int(self) -> bool {
        match self {
            Number::AbstractInt(_)
            | Number::I32(_)
            | Number::U32(_)
            | Number::I64(_)
            | Number::U64(_) => true,
            _ => false,
        }
    }

    /// Whether this is a floating point literal type (abstract or concrete).
    pub fn is_float(self) -> bool {
        !self.is_int()
    }

    /// Whether this is an abstract (unsuffixed) literal.
    pub fn is_abstract(self) -> bool {
        match self {
            Number::AbstractInt(_) | Number::AbstractFloat(_) => true,
            _ => false,
        }
    }

    /// The numeric value widened to `f64`, when the conversion is meaningful.
    ///
    /// `u64` and `i64` values above 2^53 lose precision in `f64`; this is
    /// intended for tests and diagnostics, not for validation of exact values.
    pub fn as_f64(self) -> Option<f64> {
        match self {
            Number::AbstractInt(value) => Some(value as f64),
            Number::AbstractFloat(value) => Some(value),
            Number::I32(value) => Some(value as f64),
            Number::U32(value) => Some(value as f64),
            Number::I64(value) => Some(value as f64),
            Number::U64(value) => Some(value as f64),
            Number::F16(value) => Some(value.to_f64()),
            Number::F32(value) => Some(value as f64),
            Number::F64(value) => Some(value),
        }
    }

    /// The naga-style extension required to use this literal's type, if any.
    pub fn required_extension(self) -> Option<NumberExtension> {
        match self {
            Number::F16(_) => Some(NumberExtension::F16),
            Number::F64(_) => Some(NumberExtension::F64),
            Number::I64(_) | Number::U64(_) => Some(NumberExtension::Int64),
            _ => None,
        }
    }
}

/// Parse a complete WGSL numeric literal, including its optional type suffix.
///
/// Leading signs are not part of a WGSL literal (they are unary operators), so
/// `parse_number("-1")` is [`NumberError::Invalid`]. The whole string must be
/// consumed; surrounding whitespace and trailing text are invalid.
///
/// ```
/// use wgpu_rattle::wgsl_lexer::{parse_number, Number};
/// assert_eq!(parse_number("0x2a").unwrap(), Number::AbstractInt(42));
/// assert_eq!(parse_number("1.5f").unwrap(), Number::F32(1.5));
/// ```
pub fn parse_number(text: &str) -> Result<Number, NumberError> {
    let bytes = text.as_bytes();
    if bytes.len() == 0 {
        return Err(NumberError::Invalid);
    }
    let first = bytes[0];
    let starts_literal = is_dec_digit(first)
        || (first == b'.' && bytes.len() > 1 && is_dec_digit(bytes[1]));
    if !starts_literal {
        return Err(NumberError::Invalid);
    }
    let (result, end) = parse_number_prefix(text, 0);
    if end != bytes.len() {
        return Err(NumberError::Invalid);
    }
    result
}

/// Parse a complete integer literal (abstract, `i`, `u`, `li` or `lu`),
/// rejecting floating point literals.
pub fn parse_int_literal(text: &str) -> Result<Number, NumberError> {
    let number = parse_number(text)?;
    if number.is_int() {
        Ok(number)
    } else {
        Err(NumberError::Invalid)
    }
}

/// Parse a complete floating point literal (abstract, `h`, `f` or `lf`),
/// rejecting integer literals.
pub fn parse_float_literal(text: &str) -> Result<Number, NumberError> {
    let number = parse_number(text)?;
    if number.is_float() {
        Ok(number)
    } else {
        Err(NumberError::Invalid)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IntKind {
    I32,
    U32,
    I64,
    U64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FloatKind {
    F16,
    F32,
    F64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LiteralKind {
    Int(IntKind),
    Float(FloatKind),
}

/// A hexadecimal floating point format description for [`convert_hex_float`].
#[derive(Clone, Copy)]
struct HexFloatFormat {
    mant_bits: usize,
    precision: usize,
    bias: i32,
    max_exp: i32,
    exp_bits: usize,
    min_norm_exp: i32,
}

fn format_f16() -> HexFloatFormat {
    HexFloatFormat {
        mant_bits: 10,
        precision: 11,
        bias: 15,
        max_exp: 15,
        exp_bits: 5,
        min_norm_exp: -14,
    }
}

fn format_f32() -> HexFloatFormat {
    HexFloatFormat {
        mant_bits: 23,
        precision: 24,
        bias: 127,
        max_exp: 127,
        exp_bits: 8,
        min_norm_exp: -126,
    }
}

fn format_f64() -> HexFloatFormat {
    HexFloatFormat {
        mant_bits: 52,
        precision: 53,
        bias: 1023,
        max_exp: 1023,
        exp_bits: 11,
        min_norm_exp: -1022,
    }
}

/// Consume one optional floating point suffix at `pos`.
///
/// `h` → f16, `f` → f32, `lf` → f64. A lone `l` is not consumed.
fn take_float_suffix(bytes: &[u8], pos: usize) -> (Option<FloatKind>, usize) {
    if pos < bytes.len() {
        if bytes[pos] == b'h' {
            return (Some(FloatKind::F16), pos + 1);
        }
        if bytes[pos] == b'f' {
            return (Some(FloatKind::F32), pos + 1);
        }
        if bytes[pos] == b'l' && pos + 1 < bytes.len() && bytes[pos + 1] == b'f' {
            return (Some(FloatKind::F64), pos + 2);
        }
    }
    (None, pos)
}

/// Consume one optional integer suffix on a hexadecimal integer: `i`, `u`,
/// `li` or `lu`. A lone `l` is not consumed.
fn take_int_suffix(bytes: &[u8], pos: usize) -> (Option<IntKind>, usize) {
    if pos < bytes.len() {
        if bytes[pos] == b'i' {
            return (Some(IntKind::I32), pos + 1);
        }
        if bytes[pos] == b'u' {
            return (Some(IntKind::U32), pos + 1);
        }
        if bytes[pos] == b'l' && pos + 1 < bytes.len() {
            if bytes[pos + 1] == b'i' {
                return (Some(IntKind::I64), pos + 2);
            }
            if bytes[pos + 1] == b'u' {
                return (Some(IntKind::U64), pos + 2);
            }
        }
    }
    (None, pos)
}

/// Consume one optional suffix on an unsuffixed decimal integer token (no dot
/// and no exponent): `i`, `u`, `li`, `lu`, `h`, `f` or `lf`. In WGSL, `h`/`f`/
/// `lf` on an integer spelling produce floating point values (`0h`, `10f`).
fn take_dec_suffix(bytes: &[u8], pos: usize) -> (Option<LiteralKind>, usize) {
    if pos < bytes.len() {
        let first = bytes[pos];
        if first == b'i' {
            return (Some(LiteralKind::Int(IntKind::I32)), pos + 1);
        }
        if first == b'u' {
            return (Some(LiteralKind::Int(IntKind::U32)), pos + 1);
        }
        if first == b'l' && pos + 1 < bytes.len() {
            let second = bytes[pos + 1];
            if second == b'i' {
                return (Some(LiteralKind::Int(IntKind::I64)), pos + 2);
            }
            if second == b'u' {
                return (Some(LiteralKind::Int(IntKind::U64)), pos + 2);
            }
            if second == b'f' {
                return (Some(LiteralKind::Float(FloatKind::F64)), pos + 2);
            }
        }
        if first == b'h' {
            return (Some(LiteralKind::Float(FloatKind::F16)), pos + 1);
        }
        if first == b'f' {
            return (Some(LiteralKind::Float(FloatKind::F32)), pos + 1);
        }
    }
    (None, pos)
}

/// Scan a numeric literal starting at `start`, mirroring naga's `number::parse`.
///
/// Returns the parse result and the byte offset just past everything the
/// literal consumed (including its suffix). On a syntactically invalid literal
/// the end offset covers the attempted literal, exactly like naga's remaining
/// input does. Leading `.` is only reached when followed by a digit.
fn parse_number_prefix(source: &str, start: usize) -> (Result<Number, NumberError>, usize) {
    let bytes = source.as_bytes();
    let len = bytes.len();
    if start >= len {
        return (Err(NumberError::Invalid), start);
    }

    // Hexadecimal literal: 0x / 0X.
    if bytes[start] == b'0'
        && start + 1 < len
        && (bytes[start + 1] == b'x' || bytes[start + 1] == b'X')
    {
        let digits_start = start + 2;
        let mut pos = digits_start;
        while pos < len && is_hex_digit(bytes[pos]) {
            pos += 1;
        }
        let int_digits = pos - digits_start;

        if pos < len && bytes[pos] == b'.' {
            pos += 1;
            let frac_start = pos;
            while pos < len && is_hex_digit(bytes[pos]) {
                pos += 1;
            }
            let frac_digits = pos - frac_start;
            if int_digits + frac_digits == 0 {
                return (Err(NumberError::Invalid), pos);
            }
            if pos < len && (bytes[pos] == b'p' || bytes[pos] == b'P') {
                pos += 1;
                if pos < len && (bytes[pos] == b'+' || bytes[pos] == b'-') {
                    pos += 1;
                }
                let exp_start = pos;
                while pos < len && is_dec_digit(bytes[pos]) {
                    pos += 1;
                }
                if pos == exp_start {
                    return (Err(NumberError::Invalid), pos);
                }
                let number_end = pos;
                let (kind, suffix_end) = take_float_suffix(bytes, pos);
                pos = suffix_end;
                let text = text_between(source, start, number_end);
                return (parse_hex_float(text, kind), pos);
            }
            let text = text_between(source, start, pos);
            return (parse_hex_float_missing_exponent(text, None), pos);
        }

        if int_digits == 0 {
            return (Err(NumberError::Invalid), pos);
        }
        let significand_end = pos;
        if pos < len && (bytes[pos] == b'p' || bytes[pos] == b'P') {
            let marker = pos;
            pos += 1;
            if pos < len && (bytes[pos] == b'+' || bytes[pos] == b'-') {
                pos += 1;
            }
            let exp_start = pos;
            while pos < len && is_dec_digit(bytes[pos]) {
                pos += 1;
            }
            if pos == exp_start {
                return (Err(NumberError::Invalid), pos);
            }
            let exponent_end = pos;
            let (kind, suffix_end) = take_float_suffix(bytes, pos);
            pos = suffix_end;
            let significand = text_between(source, start, marker);
            let exponent = text_between(source, marker, exponent_end);
            return (parse_hex_float_missing_period(significand, exponent, kind), pos);
        }
        let digits = text_between(source, digits_start, significand_end);
        let (kind, suffix_end) = take_int_suffix(bytes, pos);
        pos = suffix_end;
        return (parse_hex_int(digits, kind), pos);
    }

    // Decimal literal.
    let is_first_zero = bytes[start] == b'0';
    let mut pos = start;
    while pos < len && is_dec_digit(bytes[pos]) {
        pos += 1;
    }
    let int_digits = pos - start;

    if pos < len && bytes[pos] == b'.' {
        pos += 1;
        let frac_start = pos;
        while pos < len && is_dec_digit(bytes[pos]) {
            pos += 1;
        }
        let frac_digits = pos - frac_start;
        if int_digits + frac_digits == 0 {
            return (Err(NumberError::Invalid), pos);
        }
        if pos < len && (bytes[pos] == b'e' || bytes[pos] == b'E') {
            pos += 1;
            if pos < len && (bytes[pos] == b'+' || bytes[pos] == b'-') {
                pos += 1;
            }
            let exp_start = pos;
            while pos < len && is_dec_digit(bytes[pos]) {
                pos += 1;
            }
            if pos == exp_start {
                return (Err(NumberError::Invalid), pos);
            }
        }
        let number_end = pos;
        let (kind, suffix_end) = take_float_suffix(bytes, pos);
        pos = suffix_end;
        let text = text_between(source, start, number_end);
        return (parse_dec_float(text, kind), pos);
    }

    if int_digits == 0 {
        return (Err(NumberError::Invalid), pos);
    }

    if pos < len && (bytes[pos] == b'e' || bytes[pos] == b'E') {
        pos += 1;
        if pos < len && (bytes[pos] == b'+' || bytes[pos] == b'-') {
            pos += 1;
        }
        let exp_start = pos;
        while pos < len && is_dec_digit(bytes[pos]) {
            pos += 1;
        }
        if pos == exp_start {
            return (Err(NumberError::Invalid), pos);
        }
        let number_end = pos;
        let (kind, suffix_end) = take_float_suffix(bytes, pos);
        pos = suffix_end;
        let text = text_between(source, start, number_end);
        return (parse_dec_float(text, kind), pos);
    }

    // Multi-digit decimal integers must not have a leading zero.
    if int_digits > 1 && is_first_zero {
        return (Err(NumberError::Invalid), pos);
    }

    let digits = text_between(source, start, pos);
    let (kind, suffix_end) = take_dec_suffix(bytes, pos);
    pos = suffix_end;
    (parse_dec(digits, kind), pos)
}

/// Parse a decimal integer or float whose digits contain no dot or exponent.
fn parse_dec(digits: &str, kind: Option<LiteralKind>) -> Result<Number, NumberError> {
    match kind {
        None => parse_int_value(digits, None, 10),
        Some(LiteralKind::Int(int_kind)) => parse_int_value(digits, Some(int_kind), 10),
        Some(LiteralKind::Float(float_kind)) => parse_dec_float(digits, Some(float_kind)),
    }
}

fn parse_hex_int(digits: &str, kind: Option<IntKind>) -> Result<Number, NumberError> {
    parse_int_value(digits, kind, 16)
}

fn parse_int_value(
    digits: &str,
    kind: Option<IntKind>,
    radix: u32,
) -> Result<Number, NumberError> {
    let limit: u64 = match kind {
        None => i64::MAX as u64,
        Some(IntKind::I32) => i32::MAX as u64,
        Some(IntKind::U32) => u32::MAX as u64,
        Some(IntKind::I64) => i64::MAX as u64,
        Some(IntKind::U64) => u64::MAX,
    };
    let value = parse_digits_u64(digits, radix, limit)?;
    match kind {
        None => Ok(Number::AbstractInt(value as i64)),
        Some(IntKind::I32) => Ok(Number::I32(value as i32)),
        Some(IntKind::U32) => Ok(Number::U32(value as u32)),
        Some(IntKind::I64) => Ok(Number::I64(value as i64)),
        Some(IntKind::U64) => Ok(Number::U64(value)),
    }
}

/// Accumulate decimal/hex digits into a `u64`, reporting [`NumberError::NotRepresentable`]
/// on overflow past `limit` (so no debug-build panic and no silent wrap).
fn parse_digits_u64(digits: &str, radix: u32, limit: u64) -> Result<u64, NumberError> {
    let bytes = digits.as_bytes();
    let radix64 = radix as u64;
    let mut value: u64 = 0;
    let mut i: usize = 0;
    while i < bytes.len() {
        let digit = match digit_value(bytes[i], radix) {
            Some(d) => d as u64,
            None => return Err(NumberError::Invalid),
        };
        if value > (limit - digit) / radix64 {
            return Err(NumberError::NotRepresentable);
        }
        value = value * radix64 + digit;
        i += 1;
    }
    Ok(value)
}

/// Parse a decimal floating point literal into abstract, f16, f32 or f64.
///
/// Rust's correctly rounded decimal parser does the hard part, as in naga.
/// Decimal overflow is an error (WGSL requires it); underflow to zero is not.
fn parse_dec_float(input: &str, kind: Option<FloatKind>) -> Result<Number, NumberError> {
    match kind {
        None => match input.parse::<f64>() {
            Ok(num) => {
                if num.is_finite() {
                    Ok(Number::AbstractFloat(num))
                } else {
                    Err(NumberError::NotRepresentable)
                }
            }
            Err(_) => Err(NumberError::Invalid),
        },
        Some(FloatKind::F16) => match input.parse::<f64>() {
            Ok(num) => {
                let value = F16::from_f64(num);
                if value.is_finite() {
                    Ok(Number::F16(value))
                } else {
                    Err(NumberError::NotRepresentable)
                }
            }
            Err(_) => Err(NumberError::Invalid),
        },
        Some(FloatKind::F32) => match input.parse::<f32>() {
            Ok(num) => {
                if num.is_finite() {
                    Ok(Number::F32(num))
                } else {
                    Err(NumberError::NotRepresentable)
                }
            }
            Err(_) => Err(NumberError::Invalid),
        },
        Some(FloatKind::F64) => match input.parse::<f64>() {
            Ok(num) => {
                if num.is_finite() {
                    Ok(Number::F64(num))
                } else {
                    Err(NumberError::NotRepresentable)
                }
            }
            Err(_) => Err(NumberError::Invalid),
        },
    }
}

/// Parse a normalized hexadecimal floating point literal
/// (`0x…[…].[…][p…]`, as produced by `parse_number_prefix`).
///
/// As WGSL requires for hex floats, overflow and *inexact* values are errors:
/// the significand's bits must fit the target format exactly.
fn parse_hex_float(input: &str, kind: Option<FloatKind>) -> Result<Number, NumberError> {
    let (negative, mantissa, exponent) = parse_hex_float_parts(input.as_bytes())?;
    match kind {
        None => {
            let bits = convert_hex_float(negative, mantissa, exponent, format_f64())?;
            Ok(Number::AbstractFloat(f64::from_bits(bits)))
        }
        Some(FloatKind::F16) => {
            let bits = convert_hex_float(negative, mantissa, exponent, format_f16())?;
            Ok(Number::F16(F16::from_bits(bits as u16)))
        }
        Some(FloatKind::F32) => {
            let bits = convert_hex_float(negative, mantissa, exponent, format_f32())?;
            Ok(Number::F32(f32::from_bits(bits as u32)))
        }
        Some(FloatKind::F64) => {
            let bits = convert_hex_float(negative, mantissa, exponent, format_f64())?;
            Ok(Number::F64(f64::from_bits(bits)))
        }
    }
}

/// Hex float with an explicit `.` fraction but no `p` exponent: the exponent is
/// zero (`0x1.8` is `1.5`).
fn parse_hex_float_missing_exponent(
    significand: &str,
    kind: Option<FloatKind>,
) -> Result<Number, NumberError> {
    let mut text = String::new();
    text.push_str(significand);
    text.push_str("p0");
    parse_hex_float(&text, kind)
}

/// Hex float with a `p` exponent but no `.` fraction: insert an empty fraction
/// (`0x3p+2` becomes `0x3.p+2`).
fn parse_hex_float_missing_period(
    significand: &str,
    exponent: &str,
    kind: Option<FloatKind>,
) -> Result<Number, NumberError> {
    let mut text = String::new();
    text.push_str(significand);
    text.push('.');
    text.push_str(exponent);
    parse_hex_float(&text, kind)
}

/// Split a hexadecimal floating point literal into sign, integer mantissa and
/// binary exponent. Ported from naga's `parse_hex_float_parts` (itself derived
/// from `hexf-parse`), with an explicit accumulation-overflow check.
fn parse_hex_float_parts(s: &[u8]) -> Result<(bool, u64, i32), NumberError> {
    let len = s.len();
    let mut i: usize = 0;
    let mut negative = false;
    if i < len && (s[i] == b'+' || s[i] == b'-') {
        negative = s[i] == b'-';
        i += 1;
    }
    if i + 1 >= len || s[i] != b'0' || (s[i + 1] != b'x' && s[i + 1] != b'X') {
        return Err(NumberError::Invalid);
    }
    i += 2;

    // Digits that no longer fit the 128-bit accumulator are not silently
    // dropped: all-zero dropped digits only shift the exponent (`0x1` followed
    // by 40 zeros is an exact power of two), while a nonzero dropped digit
    // means the significand cannot fit any supported format exactly.
    let mut acc: u128 = 0;
    let mut dropped_digits: i32 = 0;
    let mut dropped_nonzero = false;
    let mut digit_seen = false;
    while i < len {
        let digit = match hex_digit_value(s[i]) {
            Some(d) => d as u128,
            None => break,
        };
        if acc > (u128::MAX >> 4) {
            dropped_digits = match dropped_digits.checked_add(1) {
                Some(v) => v,
                None => return Err(NumberError::NotRepresentable),
            };
            if digit != 0 {
                dropped_nonzero = true;
            }
        } else {
            acc = (acc << 4) | digit;
        }
        digit_seen = true;
        i += 1;
    }

    let mut nfracs: i32 = 0;
    let mut frac_seen = false;
    if i < len && s[i] == b'.' {
        i += 1;
        while i < len {
            let digit = match hex_digit_value(s[i]) {
                Some(d) => d as u128,
                None => break,
            };
            if acc > (u128::MAX >> 4) {
                dropped_digits = match dropped_digits.checked_add(1) {
                    Some(v) => v,
                    None => return Err(NumberError::NotRepresentable),
                };
                if digit != 0 {
                    dropped_nonzero = true;
                }
            } else {
                acc = (acc << 4) | digit;
            }
            frac_seen = true;
            nfracs = match nfracs.checked_add(1) {
                Some(v) => v,
                None => return Err(NumberError::NotRepresentable),
            };
            i += 1;
        }
    }
    if !digit_seen && !frac_seen {
        return Err(NumberError::Invalid);
    }
    if i >= len || (s[i] != b'p' && s[i] != b'P') {
        return Err(NumberError::Invalid);
    }
    i += 1;
    let mut negative_exponent = false;
    if i < len && (s[i] == b'+' || s[i] == b'-') {
        negative_exponent = s[i] == b'-';
        i += 1;
    }
    let mut exponent_digit_seen = false;
    let mut exponent: i32 = 0;
    while i < len {
        if !is_dec_digit(s[i]) {
            return Err(NumberError::Invalid);
        }
        let digit = (s[i] - b'0') as i32;
        // naga only accumulates the exponent while the mantissa is non-zero,
        // so an all-zero significand may carry an arbitrarily large exponent.
        if acc != 0 {
            exponent = match exponent.checked_mul(10) {
                Some(v) => v,
                None => return Err(NumberError::NotRepresentable),
            };
            exponent = match exponent.checked_add(digit) {
                Some(v) => v,
                None => return Err(NumberError::NotRepresentable),
            };
        }
        exponent_digit_seen = true;
        i += 1;
    }
    if !exponent_digit_seen {
        return Err(NumberError::Invalid);
    }
    if negative_exponent {
        exponent = -exponent;
    }
    if acc == 0 {
        return Ok((negative, 0, 0));
    }
    if dropped_nonzero {
        // More than 128 significant bits were needed; no supported format
        // (f16/f32/f64, or an abstract float) can represent this exactly.
        return Err(NumberError::NotRepresentable);
    }

    // Every fractional hex digit contributes a factor of 2^-4.
    let exp_adj = match nfracs.checked_mul(4) {
        Some(v) => v,
        None => return Err(NumberError::NotRepresentable),
    };
    exponent = match exponent.checked_sub(exp_adj) {
        Some(v) => v,
        None => return Err(NumberError::NotRepresentable),
    };
    // Whole zero digits dropped from the accumulator still shift the value.
    let dropped_shift = match dropped_digits.checked_mul(4) {
        Some(v) => v,
        None => return Err(NumberError::NotRepresentable),
    };
    exponent = match exponent.checked_add(dropped_shift) {
        Some(v) => v,
        None => return Err(NumberError::NotRepresentable),
    };

    // Remove trailing hex zeros (they are part of the binary exponent).
    let mut mantissa = acc;
    let mut extra_shift: i32 = 0;
    while mantissa > 0 && (mantissa & 0xF) == 0 {
        mantissa >>= 4;
        extra_shift = match extra_shift.checked_add(4) {
            Some(v) => v,
            None => return Err(NumberError::NotRepresentable),
        };
    }
    if mantissa > (u64::MAX as u128) {
        return Err(NumberError::NotRepresentable);
    }
    exponent = match exponent.checked_add(extra_shift) {
        Some(v) => v,
        None => return Err(NumberError::NotRepresentable),
    };
    Ok((negative, mantissa as u64, exponent))
}

/// Convert a sign/mantissa/exponent triple to the raw bits of `fmt`,
/// rejecting overflow and inexact values. Ported from naga's
/// `convert_hex_float`; extended with the binary16 format.
fn convert_hex_float(
    negative: bool,
    mantissa: u64,
    exponent: i32,
    fmt: HexFloatFormat,
) -> Result<u64, NumberError> {
    let sign_shift = fmt.mant_bits + fmt.exp_bits;
    let sign: u64 = if negative { 1u64 << sign_shift } else { 0 };
    if mantissa == 0 {
        return Ok(sign);
    }
    let top_bit: i32 = 63 - mantissa.leading_zeros() as i32;
    let normal_exp = match exponent.checked_add(top_bit) {
        Some(v) => v,
        None => return Err(NumberError::NotRepresentable),
    };
    if normal_exp > fmt.max_exp {
        return Err(NumberError::NotRepresentable);
    }

    let shift: i32 = top_bit - (fmt.precision as i32 - 1);
    let mut mantissa_field: u64;
    if normal_exp >= fmt.min_norm_exp {
        // Normal number: align the mantissa to `precision` bits.
        if shift > 0 {
            if shift >= 64 || (mantissa & ((1u64 << shift) - 1)) != 0 {
                return Err(NumberError::NotRepresentable);
            }
            mantissa_field = mantissa >> shift;
        } else {
            mantissa_field = mantissa << ((-shift) as u32);
        }
        mantissa_field &= (1u64 << fmt.mant_bits) - 1;
        let expo_field = (normal_exp + fmt.bias) as u64;
        Ok(sign | (expo_field << fmt.mant_bits) | mantissa_field)
    } else {
        // Subnormal: place the mantissa in units of the smallest subnormal.
        let shift_sub = exponent - (fmt.min_norm_exp - (fmt.precision as i32 - 1));
        if shift_sub < 0 {
            let right_shift = (-shift_sub) as usize;
            if right_shift >= 64 || (mantissa & ((1u64 << right_shift) - 1)) != 0 {
                return Err(NumberError::NotRepresentable);
            }
            mantissa_field = mantissa >> right_shift;
        } else {
            if shift_sub >= 64 {
                return Err(NumberError::NotRepresentable);
            }
            mantissa_field = mantissa << (shift_sub as u32);
            if (mantissa_field >> fmt.mant_bits) != 0 {
                return Err(NumberError::NotRepresentable);
            }
        }
        if mantissa_field == 0 {
            return Err(NumberError::NotRepresentable);
        }
        Ok(sign | (mantissa_field & ((1u64 << fmt.mant_bits) - 1)))
    }
}

/// Round `value >> shift` to nearest, ties to even, saturating at zero for
/// shifts of 64 or more.
fn round_shift_right_u64(value: u64, shift: i32) -> u64 {
    if shift <= 0 {
        return value << ((-shift) as u32);
    }
    if shift >= 64 {
        return 0;
    }
    let amount = shift as u32;
    let quotient = value >> amount;
    let remainder_mask = (1u64 << amount) - 1;
    let remainder = value & remainder_mask;
    let half = 1u64 << (amount - 1);
    if remainder > half || (remainder == half && (quotient & 1) == 1) {
        quotient + 1
    } else {
        quotient
    }
}

// ===========================================================================
// Tokens and lexical errors
// ===========================================================================

/// The kind (and payload) of a WGSL token.
///
/// Whitespace, comments and doc comments only appear when requested through
/// [`LexOptions`]. `true`/`false` are [`Keyword`] variants; see
/// [`TokenKind::as_bool`].
#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    /// An ordinary identifier (not a keyword or reserved word). `_` alone is
    /// [`Punct::Underscore`], not an identifier. The identifier may still be
    /// an invalid `__`-prefixed reserved identifier; see [`is_valid_identifier`].
    Identifier(String),
    /// One of the 26 WGSL keywords.
    Keyword(Keyword),
    /// One of the 146 WGSL reserved words.
    ReservedWord(String),
    /// A numeric literal with its parsed value and type suffix.
    Number(Number),
    /// A `"..."` string literal (naga `debugPrintf` extension). The payload is
    /// the raw text between the quotes with no escape decoding.
    StringLiteral(String),
    /// Punctuation or an operator.
    Punct(Punct),
    /// A run of blankspace (only with [`LexOptions::include_trivia`]).
    Whitespace,
    /// A line or block comment, including doc comments when doc-comment
    /// tokens are not requested (only with [`LexOptions::include_trivia`]).
    Comment,
    /// A doc comment (`///` or `/**`); payload is the full comment text
    /// including its introducer (only with [`LexOptions::include_doc_comments`]).
    DocComment(String),
    /// A module doc comment (`//!` or `/*!`); payload is the full comment text
    /// including its introducer (only with [`LexOptions::include_doc_comments`]).
    ModuleDocComment(String),
}

impl TokenKind {
    /// Whether this is ignorable whitespace or an ordinary comment.
    pub fn is_trivia(&self) -> bool {
        match self {
            TokenKind::Whitespace | TokenKind::Comment => true,
            _ => false,
        }
    }

    /// Whether this is whitespace or any comment, including doc comments.
    /// Used internally by template list discovery, where comments are
    /// transparent.
    pub fn is_comment_or_whitespace(&self) -> bool {
        match self {
            TokenKind::Whitespace
            | TokenKind::Comment
            | TokenKind::DocComment(_)
            | TokenKind::ModuleDocComment(_) => true,
            _ => false,
        }
    }

    /// The identifier text, if this is an ordinary identifier.
    pub fn identifier(&self) -> Option<&str> {
        match self {
            TokenKind::Identifier(name) => Some(name),
            _ => None,
        }
    }

    /// The keyword, if this is a keyword.
    pub fn keyword(&self) -> Option<Keyword> {
        match self {
            TokenKind::Keyword(keyword) => Some(*keyword),
            _ => None,
        }
    }

    /// The numeric value, if this is a numeric literal.
    pub fn number(&self) -> Option<Number> {
        match self {
            TokenKind::Number(number) => Some(*number),
            _ => None,
        }
    }

    /// The punctuation token, if this is punctuation or an operator.
    pub fn punct(&self) -> Option<Punct> {
        match self {
            TokenKind::Punct(punct) => Some(*punct),
            _ => None,
        }
    }

    /// The boolean value, if this is the `true` or `false` keyword.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            TokenKind::Keyword(Keyword::True) => Some(true),
            TokenKind::Keyword(Keyword::False) => Some(false),
            _ => None,
        }
    }

    /// Whether this is exactly the given keyword.
    pub fn is_keyword(&self, keyword: Keyword) -> bool {
        match self {
            TokenKind::Keyword(found) => *found == keyword,
            _ => false,
        }
    }

    /// Whether this is exactly the given punctuation token.
    pub fn is_punct(&self, punct: Punct) -> bool {
        match self {
            TokenKind::Punct(found) => *found == punct,
            _ => false,
        }
    }
}

/// A token: its [`TokenKind`] and the [`Span`] of source text it came from.
#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    /// What kind of token this is (with its payload).
    pub kind: TokenKind,
    /// Byte span of the token's exact source spelling.
    pub span: Span,
}

impl Token {
    /// Construct a token from a kind and span.
    pub fn new(kind: TokenKind, span: Span) -> Self {
        Token { kind, span }
    }

    /// The exact source spelling of this token.
    pub fn text<'a>(&self, source: &'a str) -> &'a str {
        self.span.text(source)
    }

    /// Whether this token is exactly the given keyword.
    pub fn is_keyword(&self, keyword: Keyword) -> bool {
        self.kind.is_keyword(keyword)
    }

    /// Whether this token is exactly the given punctuation token.
    pub fn is_punct(&self, punct: Punct) -> bool {
        self.kind.is_punct(punct)
    }

    /// The numeric value, if this is a numeric literal.
    pub fn number(&self) -> Option<Number> {
        self.kind.number()
    }

    /// The keyword, if this is a keyword.
    pub fn keyword(&self) -> Option<Keyword> {
        self.kind.keyword()
    }

    /// The punctuation token, if this is punctuation or an operator.
    pub fn punct(&self) -> Option<Punct> {
        self.kind.punct()
    }

    /// The identifier text, if this is an ordinary identifier.
    pub fn identifier(&self) -> Option<&str> {
        self.kind.identifier()
    }
}

/// What kind of lexical error occurred. See [`LexError`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LexErrorKind {
    /// A code point that cannot start any WGSL token (WGSL has no character
    /// literals or string literals; strings are a naga extension).
    InvalidCharacter(char),
    /// A numeric literal that is malformed or not representable.
    ///
    /// The error span covers the literal prefix the naga number parser would
    /// consume before reporting the error. This is normally the whole bad
    /// literal, but for `0xg` it is `0x` and for `0x1p+q` it is `0x1p+`.
    InvalidNumber(NumberError),
    /// A block comment (possibly nested) that reaches end of input before
    /// being closed with `*/`.
    UnterminatedBlockComment,
    /// A `"` string literal (naga `debugPrintf` extension) that reaches end of
    /// input before a closing unescaped `"`.
    UnterminatedStringLiteral,
}

/// A lexical error: a [`LexErrorKind`] and the [`Span`] of the offending text.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LexError {
    /// What went wrong.
    pub kind: LexErrorKind,
    /// Byte span of the offending source text.
    pub span: Span,
}

impl LexError {
    /// Construct a lexical error.
    pub fn new(kind: LexErrorKind, span: Span) -> Self {
        LexError { kind, span }
    }

    /// A short static description of this error.
    pub fn message(&self) -> &'static str {
        match self.kind {
            LexErrorKind::InvalidCharacter(_) => "invalid character",
            LexErrorKind::InvalidNumber(error) => error.message(),
            LexErrorKind::UnterminatedBlockComment => "unterminated block comment",
            LexErrorKind::UnterminatedStringLiteral => "unterminated string literal",
        }
    }

    /// 1-based line/column of the start of the offending span.
    pub fn position(&self, source: &str) -> SourcePosition {
        self.span.start_position(source)
    }
}

/// Options controlling tokenization. [`Default`] is the parser-oriented
/// configuration: template lists discovered, trivia and doc comments dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LexOptions {
    /// Apply WGSL template list discovery: a `<` that follows a word and is
    /// matched by a `>` at the same parenthesis/bracket nesting depth becomes
    /// [`Punct::TemplateArgsStart`] / [`Punct::TemplateArgsEnd`]; `>>` is split
    /// when it closes two nested template lists and `>=` is split when the
    /// first `>` closes a template list. Default: `true`.
    pub template_lists: bool,
    /// Emit [`TokenKind::Whitespace`] and [`TokenKind::Comment`] tokens
    /// instead of dropping trivia. Default: `false`.
    pub include_trivia: bool,
    /// Emit [`TokenKind::DocComment`] and [`TokenKind::ModuleDocComment`]
    /// tokens. When `false`, doc comments are treated like ordinary comments
    /// (dropped, or `Comment` when `include_trivia` is set). Default: `false`.
    pub include_doc_comments: bool,
}

impl Default for LexOptions {
    fn default() -> Self {
        LexOptions {
            template_lists: true,
            include_trivia: false,
            include_doc_comments: false,
        }
    }
}

impl LexOptions {
    /// The default options: template lists on, trivia and doc comments off.
    pub fn new() -> Self {
        LexOptions::default()
    }
}

// ===========================================================================
// Streaming lexer
// ===========================================================================

/// One buffered token (or error) plus the byte offset just past it.
#[derive(Clone)]
struct BufferedItem {
    token: Result<Token, LexError>,
    after: usize,
}

/// A template-list candidate: the index in the current chunk of the `<` token
/// that might become [`Punct::TemplateArgsStart`], and the bracket depth at
/// which it was seen.
#[derive(Clone, Copy)]
struct PendingCandidate {
    index: usize,
    depth: usize,
}

/// The streaming WGSL lexer.
///
/// `Lexer` scans source text on demand. Use [`Lexer::next_token`] until it
/// returns `Ok(None)`, or [`Lexer::tokenize`] to collect everything.
///
/// ```
/// use wgpu_rattle::wgsl_lexer::{Keyword, Lexer, TokenKind};
///
/// let mut lexer = Lexer::new("var x: i32;");
/// let first = lexer.next_token().unwrap().unwrap();
/// assert_eq!(first.kind, TokenKind::Keyword(Keyword::Var));
/// assert_eq!(lexer.byte_offset(), 3);
/// ```
pub struct Lexer<'a> {
    source: &'a str,
    options: LexOptions,
    /// Byte offset of the next unconsumed byte in the current discovery chunk
    /// (or, when no chunk is buffered, the start of the next token).
    pos: usize,
    /// Tokens (and at most one error) discovered in the current lookahead chunk,
    /// in source order.
    chunk: Vec<BufferedItem>,
    /// Next index to read from `chunk`.
    chunk_pos: usize,
    /// Sticky lexical error: once reported, every later call repeats it.
    error: Option<LexError>,
}

impl<'a> Lexer<'a> {
    /// Create a lexer with the default [`LexOptions`].
    pub fn new(source: &'a str) -> Self {
        Lexer::with_options(source, LexOptions::default())
    }

    /// Create a lexer with explicit options.
    pub fn with_options(source: &'a str, options: LexOptions) -> Self {
        Lexer {
            source,
            options,
            pos: 0,
            chunk: Vec::new(),
            chunk_pos: 0,
            error: None,
        }
    }

    /// The full source text passed to this lexer.
    pub fn source(&self) -> &'a str {
        self.source
    }

    /// The options this lexer was created with.
    pub fn options(&self) -> LexOptions {
        self.options
    }

    /// Byte offset just past the most recently returned token (or 0 before the
    /// first token). This is also the start of the token that will be returned
    /// next when no lookahead chunk is buffered.
    pub fn byte_offset(&self) -> usize {
        self.pos
    }

    /// 1-based line/column of [`Lexer::byte_offset`].
    pub fn position(&self) -> SourcePosition {
        position_at(self.source, self.pos)
    }

    /// Return the next non-trivia token, or `Ok(None)` at end of input.
    ///
    /// A lexical error is sticky: after returning `Err(error)`, every later
    /// call returns the same error. Tokens before the error are still returned
    /// first (template list discovery may have scanned past them).
    pub fn next_token(&mut self) -> Result<Option<Token>, LexError> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        loop {
            if self.chunk_pos >= self.chunk.len() {
                self.refill();
                if self.chunk_pos >= self.chunk.len() {
                    return Ok(None);
                }
            }
            let index = self.chunk_pos;
            self.chunk_pos += 1;
            let item = self.chunk[index].clone();
            self.pos = item.after;
            match item.token {
                Ok(token) => {
                    if token.kind.is_trivia() && !self.options.include_trivia {
                        continue;
                    }
                    return Ok(Some(token));
                }
                Err(error) => {
                    self.chunk = Vec::new();
                    self.chunk_pos = 0;
                    self.error = Some(error.clone());
                    return Err(error);
                }
            }
        }
    }

    /// Collect every token from the current position to end of input.
    ///
    /// On a lexical error, tokens are discarded and the error is returned.
    pub fn tokenize(&mut self) -> Result<Vec<Token>, LexError> {
        let mut tokens = Vec::new();
        loop {
            match self.next_token() {
                Ok(Some(token)) => tokens.push(token),
                Ok(None) => break,
                Err(error) => return Err(error),
            }
        }
        Ok(tokens)
    }

    /// Scan the next lookahead chunk into `self.chunk`.
    ///
    /// With template lists off this is a single raw token. With template lists
    /// on this is a port of naga's `discover_template_lists`: scan tokens
    /// (passing `waiting_for_template_end` so a `>` that must close a template
    /// list is consumed one character at a time), change the matching `<` to
    /// [`Punct::TemplateArgsStart`] once its `>` is seen, and stop as soon as
    /// no template candidate is pending.
    fn refill(&mut self) {
        let source = self.source;
        let include_doc_comments = self.options.include_doc_comments;
        if !self.options.template_lists {
            let mut chunk: Vec<BufferedItem> = Vec::new();
            match scan_token(source, self.pos, false, include_doc_comments) {
                Some(item) => chunk.push(item),
                None => {}
            }
            self.chunk = chunk;
            self.chunk_pos = 0;
            return;
        }

        let mut scanned: Vec<BufferedItem> = Vec::new();
        let mut pending: Vec<PendingCandidate> = Vec::new();
        let mut depth: usize = 0;
        let mut looking_for_template_start = false;
        let mut scan_pos = self.pos;
        loop {
            let waiting_for_template_end = if pending.len() == 0 {
                false
            } else {
                pending[pending.len() - 1].depth == depth
            };
            let item = match scan_token(
                source,
                scan_pos,
                waiting_for_template_end,
                include_doc_comments,
            ) {
                Some(item) => item,
                None => break,
            };
            let after = item.after;
            let is_error = match &item.token {
                Ok(_) => false,
                Err(_) => true,
            };
            scanned.push(item);
            if is_error {
                break;
            }
            let index = scanned.len() - 1;
            let action = match &scanned[index].token {
                Ok(token) => discovery_action(&token.kind),
                Err(_) => break,
            };
            match action {
                DiscoveryAction::Word => {
                    // A word followed by trivia then `<` may start a template
                    // list; keep looking without requiring a pending candidate.
                    looking_for_template_start = true;
                    scan_pos = after;
                    continue;
                }
                DiscoveryAction::TriviaOrComment => {
                    if looking_for_template_start {
                        scan_pos = after;
                        continue;
                    }
                }
                DiscoveryAction::LessThan => {
                    if looking_for_template_start {
                        pending.push(PendingCandidate {
                            index,
                            depth,
                        });
                    }
                }
                DiscoveryAction::TemplateEnd => {
                    match pending_pop(&mut pending) {
                        Some(candidate) => {
                            match &mut scanned[candidate.index].token {
                                Ok(token) => {
                                    token.kind = TokenKind::Punct(Punct::TemplateArgsStart);
                                }
                                Err(_) => {}
                            }
                        }
                        None => {}
                    }
                }
                DiscoveryAction::OpenBracket => {
                    depth += 1;
                }
                DiscoveryAction::CloseBracket => {
                    pop_pending_until(&mut pending, depth);
                    if depth > 0 {
                        depth -= 1;
                    }
                }
                DiscoveryAction::Reset => {
                    pending.truncate(0);
                    depth = 0;
                }
                DiscoveryAction::PopAtDepth => {
                    pop_pending_until(&mut pending, depth);
                }
                DiscoveryAction::Other => {}
            }
            looking_for_template_start = false;
            scan_pos = after;
            if pending.len() == 0 {
                break;
            }
        }
        self.chunk = scanned;
        self.chunk_pos = 0;
    }
}

/// How a token affects template list discovery (see `Lexer::refill`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiscoveryAction {
    Word,
    TriviaOrComment,
    LessThan,
    TemplateEnd,
    OpenBracket,
    CloseBracket,
    Reset,
    PopAtDepth,
    Other,
}

fn discovery_action(kind: &TokenKind) -> DiscoveryAction {
    match kind {
        TokenKind::Identifier(_) | TokenKind::Keyword(_) | TokenKind::ReservedWord(_) => {
            DiscoveryAction::Word
        }
        TokenKind::Whitespace
        | TokenKind::Comment
        | TokenKind::DocComment(_)
        | TokenKind::ModuleDocComment(_) => DiscoveryAction::TriviaOrComment,
        TokenKind::Punct(punct) => match punct {
            Punct::LessThan => DiscoveryAction::LessThan,
            Punct::TemplateArgsEnd => DiscoveryAction::TemplateEnd,
            Punct::LParen | Punct::LBracket => DiscoveryAction::OpenBracket,
            Punct::RParen | Punct::RBracket => DiscoveryAction::CloseBracket,
            Punct::Equal | Punct::Colon | Punct::Semicolon | Punct::LBrace => {
                DiscoveryAction::Reset
            }
            Punct::AndAnd | Punct::PipePipe => DiscoveryAction::PopAtDepth,
            _ => DiscoveryAction::Other,
        },
        _ => DiscoveryAction::Other,
    }
}

fn pending_pop(pending: &mut Vec<PendingCandidate>) -> Option<PendingCandidate> {
    let len = pending.len();
    if len == 0 {
        return None;
    }
    let item = pending[len - 1];
    pending.truncate(len - 1);
    Some(item)
}

fn pop_pending_until(pending: &mut Vec<PendingCandidate>, depth: usize) {
    while pending.len() > 0 {
        let top = pending[pending.len() - 1].depth;
        if top >= depth {
            pending.truncate(pending.len() - 1);
        } else {
            break;
        }
    }
}

/// Tokenize `source` with the default [`LexOptions`].
///
/// Returns every non-trivia token in source order, or the first lexical error.
/// Template list discovery is enabled, so `array<vec4<f32>>` yields two
/// [`Punct::TemplateArgsEnd`] tokens.
pub fn lex(source: &str) -> Result<Vec<Token>, LexError> {
    Lexer::new(source).tokenize()
}

/// Tokenize `source` with explicit [`LexOptions`].
pub fn lex_with_options(source: &str, options: LexOptions) -> Result<Vec<Token>, LexError> {
    Lexer::with_options(source, options).tokenize()
}

// ===========================================================================
// Raw token scanner
// ===========================================================================

fn make_token(kind: TokenKind, start: usize, end: usize) -> BufferedItem {
    BufferedItem {
        token: Ok(Token {
            kind,
            span: Span::new(start, end),
        }),
        after: end,
    }
}

fn make_punct(punct: Punct, start: usize, end: usize) -> BufferedItem {
    make_token(TokenKind::Punct(punct), start, end)
}

fn make_error(kind: LexErrorKind, start: usize, end: usize) -> BufferedItem {
    BufferedItem {
        token: Err(LexError {
            kind,
            span: Span::new(start, end),
        }),
        after: end,
    }
}

/// Scan one token (including trivia/comments) starting at `start`.
///
/// `waiting_for_template_end` mirrors naga's flag: when true a leading `>` is
/// emitted as a single-character [`Punct::TemplateArgsEnd`] and other
/// `>`-prefixed operators are not recognised at this position (the caller
/// rescans from the next byte). Returns `None` at end of input and always makes
/// progress otherwise.
fn scan_token(
    source: &str,
    start: usize,
    waiting_for_template_end: bool,
    include_doc_comments: bool,
) -> Option<BufferedItem> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    if start >= len {
        return None;
    }
    let b = bytes[start];
    let has_next = start + 1 < len;
    let next = if has_next { bytes[start + 1] } else { 0 };
    let has_next2 = start + 2 < len;
    let next2 = if has_next2 { bytes[start + 2] } else { 0 };
    match b {
        b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C => {
            let end = scan_blankspace(bytes, start);
            Some(make_token(TokenKind::Whitespace, start, end))
        }
        b'"' => Some(scan_string(source, start)),
        b':' => Some(make_punct(Punct::Colon, start, start + 1)),
        b';' => Some(make_punct(Punct::Semicolon, start, start + 1)),
        b',' => Some(make_punct(Punct::Comma, start, start + 1)),
        b'@' => Some(make_punct(Punct::At, start, start + 1)),
        b'(' => Some(make_punct(Punct::LParen, start, start + 1)),
        b')' => Some(make_punct(Punct::RParen, start, start + 1)),
        b'[' => Some(make_punct(Punct::LBracket, start, start + 1)),
        b']' => Some(make_punct(Punct::RBracket, start, start + 1)),
        b'{' => Some(make_punct(Punct::LBrace, start, start + 1)),
        b'}' => Some(make_punct(Punct::RBrace, start, start + 1)),
        b'~' => Some(make_punct(Punct::Tilde, start, start + 1)),
        b'.' => {
            if has_next && is_dec_digit(next) {
                Some(scan_number(source, start))
            } else {
                Some(make_punct(Punct::Period, start, start + 1))
            }
        }
        b'0'..=b'9' => Some(scan_number(source, start)),
        b'/' => {
            if has_next && next == b'/' {
                Some(scan_line_comment(source, start, include_doc_comments))
            } else if has_next && next == b'*' {
                Some(scan_block_comment(source, start, include_doc_comments))
            } else if has_next && next == b'=' {
                Some(make_punct(Punct::SlashEqual, start, start + 2))
            } else {
                Some(make_punct(Punct::Slash, start, start + 1))
            }
        }
        b'<' => {
            if has_next && next == b'=' {
                Some(make_punct(Punct::LessThanEqual, start, start + 2))
            } else if has_next && next == b'<' {
                if has_next2 && next2 == b'=' {
                    Some(make_punct(Punct::ShiftLeftEqual, start, start + 3))
                } else {
                    Some(make_punct(Punct::ShiftLeft, start, start + 2))
                }
            } else {
                Some(make_punct(Punct::LessThan, start, start + 1))
            }
        }
        b'>' => {
            if waiting_for_template_end {
                Some(make_punct(Punct::TemplateArgsEnd, start, start + 1))
            } else if has_next && next == b'=' {
                Some(make_punct(Punct::GreaterThanEqual, start, start + 2))
            } else if has_next && next == b'>' {
                if has_next2 && next2 == b'=' {
                    Some(make_punct(Punct::ShiftRightEqual, start, start + 3))
                } else {
                    Some(make_punct(Punct::ShiftRight, start, start + 2))
                }
            } else {
                Some(make_punct(Punct::GreaterThan, start, start + 1))
            }
        }
        b'=' => {
            if has_next && next == b'=' {
                Some(make_punct(Punct::EqualEqual, start, start + 2))
            } else {
                Some(make_punct(Punct::Equal, start, start + 1))
            }
        }
        b'!' => {
            if has_next && next == b'=' {
                Some(make_punct(Punct::BangEqual, start, start + 2))
            } else {
                Some(make_punct(Punct::Bang, start, start + 1))
            }
        }
        b'&' => {
            if has_next && next == b'&' {
                Some(make_punct(Punct::AndAnd, start, start + 2))
            } else if has_next && next == b'=' {
                Some(make_punct(Punct::AmpersandEqual, start, start + 2))
            } else {
                Some(make_punct(Punct::Ampersand, start, start + 1))
            }
        }
        b'|' => {
            if has_next && next == b'|' {
                Some(make_punct(Punct::PipePipe, start, start + 2))
            } else if has_next && next == b'=' {
                Some(make_punct(Punct::PipeEqual, start, start + 2))
            } else {
                Some(make_punct(Punct::Pipe, start, start + 1))
            }
        }
        b'+' => {
            if has_next && next == b'+' {
                Some(make_punct(Punct::PlusPlus, start, start + 2))
            } else if has_next && next == b'=' {
                Some(make_punct(Punct::PlusEqual, start, start + 2))
            } else {
                Some(make_punct(Punct::Plus, start, start + 1))
            }
        }
        b'-' => {
            if has_next && next == b'>' {
                Some(make_punct(Punct::Arrow, start, start + 2))
            } else if has_next && next == b'-' {
                Some(make_punct(Punct::MinusMinus, start, start + 2))
            } else if has_next && next == b'=' {
                Some(make_punct(Punct::MinusEqual, start, start + 2))
            } else {
                Some(make_punct(Punct::Minus, start, start + 1))
            }
        }
        b'*' => {
            if has_next && next == b'=' {
                Some(make_punct(Punct::StarEqual, start, start + 2))
            } else {
                Some(make_punct(Punct::Star, start, start + 1))
            }
        }
        b'%' => {
            if has_next && next == b'=' {
                Some(make_punct(Punct::PercentEqual, start, start + 2))
            } else {
                Some(make_punct(Punct::Percent, start, start + 1))
            }
        }
        b'^' => {
            if has_next && next == b'=' {
                Some(make_punct(Punct::CaretEqual, start, start + 2))
            } else {
                Some(make_punct(Punct::Caret, start, start + 1))
            }
        }
        _ => {
            let (code, width) = decode_scalar(bytes, start);
            if is_blankspace_code(code) {
                let end = scan_blankspace(bytes, start);
                Some(make_token(TokenKind::Whitespace, start, end))
            } else if is_word_start_code(code) {
                Some(scan_word(source, start))
            } else {
                Some(make_error(
                    LexErrorKind::InvalidCharacter(char_from_code(code)),
                    start,
                    start + width,
                ))
            }
        }
    }
}

fn scan_blankspace(bytes: &[u8], start: usize) -> usize {
    let mut pos = start;
    while pos < bytes.len() {
        let (code, width) = decode_scalar(bytes, pos);
        if is_blankspace_code(code) {
            pos += width;
        } else {
            break;
        }
    }
    pos
}

/// Scan an identifier-like word (XID_Start/_ followed by XID_Continue) and
/// classify it as `_`, keyword, reserved word or identifier.
fn scan_word(source: &str, start: usize) -> BufferedItem {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut pos = start;
    let mut first = true;
    while pos < len {
        let (code, width) = decode_scalar(bytes, pos);
        let ok = if first {
            is_word_start_code(code)
        } else {
            is_word_continue_code(code)
        };
        if ok {
            pos += width;
            first = false;
        } else {
            break;
        }
    }
    let word = text_between(source, start, pos);
    if word == "_" {
        return make_punct(Punct::Underscore, start, pos);
    }
    match Keyword::lookup(word) {
        Some(keyword) => make_token(TokenKind::Keyword(keyword), start, pos),
        None => {
            if is_reserved_word(word) {
                make_token(TokenKind::ReservedWord(copy_text(word)), start, pos)
            } else {
                make_token(TokenKind::Identifier(copy_text(word)), start, pos)
            }
        }
    }
}

fn scan_number(source: &str, start: usize) -> BufferedItem {
    let (result, end) = parse_number_prefix(source, start);
    if end <= start {
        // Defensive: never make a zero-length/backwards token.
        return make_error(
            LexErrorKind::InvalidNumber(NumberError::Invalid),
            start,
            start + 1,
        );
    }
    match result {
        Ok(number) => make_token(TokenKind::Number(number), start, end),
        Err(error) => make_error(LexErrorKind::InvalidNumber(error), start, end),
    }
}

/// Scan a `"..."` string literal (naga `debugPrintf` extension). The content
/// is raw (no escape decoding); backslash escapes the following character when
/// searching for the closing quote.
fn scan_string(source: &str, start: usize) -> BufferedItem {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut pos = start + 1;
    let mut escaped = false;
    while pos < len {
        let c = bytes[pos];
        if escaped {
            escaped = false;
            pos += 1;
            continue;
        }
        if c == b'\\' {
            escaped = true;
            pos += 1;
            continue;
        }
        if c == b'"' {
            let content = copy_text(text_between(source, start + 1, pos));
            return make_token(TokenKind::StringLiteral(content), start, pos + 1);
        }
        pos += 1;
    }
    make_error(LexErrorKind::UnterminatedStringLiteral, start, len)
}

/// Scan a `//` line comment. The span ends just before the line break (which is
/// left for the whitespace token), like naga.
fn scan_line_comment(source: &str, start: usize, include_doc_comments: bool) -> BufferedItem {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let third = if start + 2 < len { bytes[start + 2] } else { 0 };
    let mut pos = start + 2;
    while pos < len {
        let (code, width) = decode_scalar(bytes, pos);
        if is_line_break_code(code) {
            break;
        }
        pos += width;
    }
    let end = pos;
    let mut mode: u8 = 0;
    if include_doc_comments {
        if third == b'/' {
            mode = 1;
        } else if third == b'!' {
            mode = 2;
        }
    }
    make_comment_token(source, start, end, mode)
}

/// Scan a (possibly nested) `/* ... */` block comment. An unclosed comment is
/// [`LexErrorKind::UnterminatedBlockComment`] with a span from the opening
/// `/*` to end of input.
fn scan_block_comment(source: &str, start: usize, include_doc_comments: bool) -> BufferedItem {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let third = if start + 2 < len { bytes[start + 2] } else { 0 };
    let mut pos = start + 2;
    let mut depth: usize = 1;
    let mut prev: u8 = 0;
    while pos < len {
        let c = bytes[pos];
        if prev == b'*' && c == b'/' {
            depth -= 1;
            if depth == 0 {
                let end = pos + 1;
                let mut mode: u8 = 0;
                if include_doc_comments {
                    if third == b'*' {
                        mode = 1;
                    } else if third == b'!' {
                        mode = 2;
                    }
                }
                return make_comment_token(source, start, end, mode);
            }
            prev = 0;
            pos += 1;
            continue;
        }
        if prev == b'/' && c == b'*' {
            depth += 1;
            prev = 0;
            pos += 1;
            continue;
        }
        prev = c;
        pos += 1;
    }
    make_error(LexErrorKind::UnterminatedBlockComment, start, len)
}

/// Build a comment/doc-comment token. `mode`: 0 ordinary comment, 1 doc
/// comment, 2 module doc comment.
fn make_comment_token(source: &str, start: usize, end: usize, mode: u8) -> BufferedItem {
    if mode == 1 {
        let text = copy_text(text_between(source, start, end));
        return make_token(TokenKind::DocComment(text), start, end);
    }
    if mode == 2 {
        let text = copy_text(text_between(source, start, end));
        return make_token(TokenKind::ModuleDocComment(text), start, end);
    }
    make_token(TokenKind::Comment, start, end)
}

// ===========================================================================
// Small text/character helpers
// ===========================================================================

fn text_between<'a>(source: &'a str, start: usize, end: usize) -> &'a str {
    let bytes = source.as_bytes();
    if start <= end && end <= bytes.len() {
        match core::str::from_utf8(&bytes[start..end]) {
            Ok(text) => text,
            Err(_) => "",
        }
    } else {
        ""
    }
}

fn copy_text(text: &str) -> String {
    let mut copy = String::new();
    copy.push_str(text);
    copy
}

fn char_from_code(code: u32) -> char {
    match char::from_u32(code) {
        Some(c) => c,
        None => '\u{FFFD}',
    }
}

fn is_dec_digit(byte: u8) -> bool {
    byte >= b'0' && byte <= b'9'
}

fn is_hex_digit(byte: u8) -> bool {
    (byte >= b'0' && byte <= b'9')
        || (byte >= b'a' && byte <= b'f')
        || (byte >= b'A' && byte <= b'F')
}

fn hex_digit_value(byte: u8) -> Option<u32> {
    if byte >= b'0' && byte <= b'9' {
        Some((byte - b'0') as u32)
    } else if byte >= b'a' && byte <= b'f' {
        Some((byte - b'a' + 10) as u32)
    } else if byte >= b'A' && byte <= b'F' {
        Some((byte - b'A' + 10) as u32)
    } else {
        None
    }
}

fn digit_value(byte: u8, radix: u32) -> Option<u32> {
    if byte >= b'0' && byte <= b'9' {
        let value = (byte - b'0') as u32;
        if value < radix {
            return Some(value);
        }
        return None;
    }
    if radix == 16 {
        if byte >= b'a' && byte <= b'f' {
            return Some((byte - b'a' + 10) as u32);
        }
        if byte >= b'A' && byte <= b'F' {
            return Some((byte - b'A' + 10) as u32);
        }
    }
    None
}

/// Decode the UTF-8 scalar starting at `pos`, returning its code point and
/// byte width. `source` is a `&str`, so the input is valid UTF-8; malformed
/// sequences (which cannot occur) fall back to U+FFFD with width 1.
fn decode_scalar(bytes: &[u8], pos: usize) -> (u32, usize) {
    if pos >= bytes.len() {
        return (0xFFFD, 0);
    }
    let first = bytes[pos];
    if first < 0x80 {
        return (first as u32, 1);
    }
    let (mut code, width): (u32, usize) = if first & 0xE0 == 0xC0 {
        ((first & 0x1F) as u32, 2)
    } else if first & 0xF0 == 0xE0 {
        ((first & 0x0F) as u32, 3)
    } else if first & 0xF8 == 0xF0 {
        ((first & 0x07) as u32, 4)
    } else {
        return (0xFFFD, 1);
    };
    if pos + width > bytes.len() {
        return (0xFFFD, 1);
    }
    let mut i: usize = 1;
    while i < width {
        let b = bytes[pos + i];
        if b & 0xC0 != 0x80 {
            return (0xFFFD, 1);
        }
        code = (code << 6) | ((b & 0x3F) as u32);
        i += 1;
    }
    (code, width)
}

/// WGSL blankspace = Unicode Pattern_White_Space: U+0020, U+0009..U+000D,
/// U+0085, U+200E, U+200F, U+2028, U+2029.
fn is_blankspace_code(code: u32) -> bool {
    code == 0x20
        || (code >= 0x09 && code <= 0x0D)
        || code == 0x85
        || code == 0x200E
        || code == 0x200F
        || code == 0x2028
        || code == 0x2029
}

/// WGSL line break: LF, VT, FF, CR, NEL, LS, PS (CRLF is a single break, but
/// for commenting purposes both code points still terminate the line).
fn is_line_break_code(code: u32) -> bool {
    code == 0x0A
        || code == 0x0B
        || code == 0x0C
        || code == 0x0D
        || code == 0x85
        || code == 0x2028
        || code == 0x2029
}

// ===========================================================================
// Unicode XID_Start / XID_Continue tables
// ===========================================================================

// The two tables below are generated from Python 3.9's Unicode 13.0 database:
// `XID_START_RANGES` lists every inclusive range of code points for which
// `str.isidentifier()` is true (excluding `_`, which is handled separately);
// `XID_CONTINUE_EXTRA` lists the additional ranges for which `('a' + c)`
// is an identifier (i.e. XID_Continue but not XID_Start). Each `u64` packs an
// inclusive `(start, end)` range as `(start << 32) | end`.
//
// XID_Start is a subset of XID_Continue, so `is_word_continue_code` checks the
// start table first and then the extra table. ASCII has fast paths in
// `is_word_start_code` / `is_word_continue_code`.

const XID_START_RANGES: &[u64; 629] = &[
    0x000000410000005a,
    0x000000610000007a,
    0x000000aa000000aa,
    0x000000b5000000b5,
    0x000000ba000000ba,
    0x000000c0000000d6,
    0x000000d8000000f6,
    0x000000f8000002c1,
    0x000002c6000002d1,
    0x000002e0000002e4,
    0x000002ec000002ec,
    0x000002ee000002ee,
    0x0000037000000374,
    0x0000037600000377,
    0x0000037b0000037d,
    0x0000037f0000037f,
    0x0000038600000386,
    0x000003880000038a,
    0x0000038c0000038c,
    0x0000038e000003a1,
    0x000003a3000003f5,
    0x000003f700000481,
    0x0000048a0000052f,
    0x0000053100000556,
    0x0000055900000559,
    0x0000056000000588,
    0x000005d0000005ea,
    0x000005ef000005f2,
    0x000006200000064a,
    0x0000066e0000066f,
    0x00000671000006d3,
    0x000006d5000006d5,
    0x000006e5000006e6,
    0x000006ee000006ef,
    0x000006fa000006fc,
    0x000006ff000006ff,
    0x0000071000000710,
    0x000007120000072f,
    0x0000074d000007a5,
    0x000007b1000007b1,
    0x000007ca000007ea,
    0x000007f4000007f5,
    0x000007fa000007fa,
    0x0000080000000815,
    0x0000081a0000081a,
    0x0000082400000824,
    0x0000082800000828,
    0x0000084000000858,
    0x000008600000086a,
    0x000008a0000008b4,
    0x000008b6000008c7,
    0x0000090400000939,
    0x0000093d0000093d,
    0x0000095000000950,
    0x0000095800000961,
    0x0000097100000980,
    0x000009850000098c,
    0x0000098f00000990,
    0x00000993000009a8,
    0x000009aa000009b0,
    0x000009b2000009b2,
    0x000009b6000009b9,
    0x000009bd000009bd,
    0x000009ce000009ce,
    0x000009dc000009dd,
    0x000009df000009e1,
    0x000009f0000009f1,
    0x000009fc000009fc,
    0x00000a0500000a0a,
    0x00000a0f00000a10,
    0x00000a1300000a28,
    0x00000a2a00000a30,
    0x00000a3200000a33,
    0x00000a3500000a36,
    0x00000a3800000a39,
    0x00000a5900000a5c,
    0x00000a5e00000a5e,
    0x00000a7200000a74,
    0x00000a8500000a8d,
    0x00000a8f00000a91,
    0x00000a9300000aa8,
    0x00000aaa00000ab0,
    0x00000ab200000ab3,
    0x00000ab500000ab9,
    0x00000abd00000abd,
    0x00000ad000000ad0,
    0x00000ae000000ae1,
    0x00000af900000af9,
    0x00000b0500000b0c,
    0x00000b0f00000b10,
    0x00000b1300000b28,
    0x00000b2a00000b30,
    0x00000b3200000b33,
    0x00000b3500000b39,
    0x00000b3d00000b3d,
    0x00000b5c00000b5d,
    0x00000b5f00000b61,
    0x00000b7100000b71,
    0x00000b8300000b83,
    0x00000b8500000b8a,
    0x00000b8e00000b90,
    0x00000b9200000b95,
    0x00000b9900000b9a,
    0x00000b9c00000b9c,
    0x00000b9e00000b9f,
    0x00000ba300000ba4,
    0x00000ba800000baa,
    0x00000bae00000bb9,
    0x00000bd000000bd0,
    0x00000c0500000c0c,
    0x00000c0e00000c10,
    0x00000c1200000c28,
    0x00000c2a00000c39,
    0x00000c3d00000c3d,
    0x00000c5800000c5a,
    0x00000c6000000c61,
    0x00000c8000000c80,
    0x00000c8500000c8c,
    0x00000c8e00000c90,
    0x00000c9200000ca8,
    0x00000caa00000cb3,
    0x00000cb500000cb9,
    0x00000cbd00000cbd,
    0x00000cde00000cde,
    0x00000ce000000ce1,
    0x00000cf100000cf2,
    0x00000d0400000d0c,
    0x00000d0e00000d10,
    0x00000d1200000d3a,
    0x00000d3d00000d3d,
    0x00000d4e00000d4e,
    0x00000d5400000d56,
    0x00000d5f00000d61,
    0x00000d7a00000d7f,
    0x00000d8500000d96,
    0x00000d9a00000db1,
    0x00000db300000dbb,
    0x00000dbd00000dbd,
    0x00000dc000000dc6,
    0x00000e0100000e30,
    0x00000e3200000e32,
    0x00000e4000000e46,
    0x00000e8100000e82,
    0x00000e8400000e84,
    0x00000e8600000e8a,
    0x00000e8c00000ea3,
    0x00000ea500000ea5,
    0x00000ea700000eb0,
    0x00000eb200000eb2,
    0x00000ebd00000ebd,
    0x00000ec000000ec4,
    0x00000ec600000ec6,
    0x00000edc00000edf,
    0x00000f0000000f00,
    0x00000f4000000f47,
    0x00000f4900000f6c,
    0x00000f8800000f8c,
    0x000010000000102a,
    0x0000103f0000103f,
    0x0000105000001055,
    0x0000105a0000105d,
    0x0000106100001061,
    0x0000106500001066,
    0x0000106e00001070,
    0x0000107500001081,
    0x0000108e0000108e,
    0x000010a0000010c5,
    0x000010c7000010c7,
    0x000010cd000010cd,
    0x000010d0000010fa,
    0x000010fc00001248,
    0x0000124a0000124d,
    0x0000125000001256,
    0x0000125800001258,
    0x0000125a0000125d,
    0x0000126000001288,
    0x0000128a0000128d,
    0x00001290000012b0,
    0x000012b2000012b5,
    0x000012b8000012be,
    0x000012c0000012c0,
    0x000012c2000012c5,
    0x000012c8000012d6,
    0x000012d800001310,
    0x0000131200001315,
    0x000013180000135a,
    0x000013800000138f,
    0x000013a0000013f5,
    0x000013f8000013fd,
    0x000014010000166c,
    0x0000166f0000167f,
    0x000016810000169a,
    0x000016a0000016ea,
    0x000016ee000016f8,
    0x000017000000170c,
    0x0000170e00001711,
    0x0000172000001731,
    0x0000174000001751,
    0x000017600000176c,
    0x0000176e00001770,
    0x00001780000017b3,
    0x000017d7000017d7,
    0x000017dc000017dc,
    0x0000182000001878,
    0x00001880000018a8,
    0x000018aa000018aa,
    0x000018b0000018f5,
    0x000019000000191e,
    0x000019500000196d,
    0x0000197000001974,
    0x00001980000019ab,
    0x000019b0000019c9,
    0x00001a0000001a16,
    0x00001a2000001a54,
    0x00001aa700001aa7,
    0x00001b0500001b33,
    0x00001b4500001b4b,
    0x00001b8300001ba0,
    0x00001bae00001baf,
    0x00001bba00001be5,
    0x00001c0000001c23,
    0x00001c4d00001c4f,
    0x00001c5a00001c7d,
    0x00001c8000001c88,
    0x00001c9000001cba,
    0x00001cbd00001cbf,
    0x00001ce900001cec,
    0x00001cee00001cf3,
    0x00001cf500001cf6,
    0x00001cfa00001cfa,
    0x00001d0000001dbf,
    0x00001e0000001f15,
    0x00001f1800001f1d,
    0x00001f2000001f45,
    0x00001f4800001f4d,
    0x00001f5000001f57,
    0x00001f5900001f59,
    0x00001f5b00001f5b,
    0x00001f5d00001f5d,
    0x00001f5f00001f7d,
    0x00001f8000001fb4,
    0x00001fb600001fbc,
    0x00001fbe00001fbe,
    0x00001fc200001fc4,
    0x00001fc600001fcc,
    0x00001fd000001fd3,
    0x00001fd600001fdb,
    0x00001fe000001fec,
    0x00001ff200001ff4,
    0x00001ff600001ffc,
    0x0000207100002071,
    0x0000207f0000207f,
    0x000020900000209c,
    0x0000210200002102,
    0x0000210700002107,
    0x0000210a00002113,
    0x0000211500002115,
    0x000021180000211d,
    0x0000212400002124,
    0x0000212600002126,
    0x0000212800002128,
    0x0000212a00002139,
    0x0000213c0000213f,
    0x0000214500002149,
    0x0000214e0000214e,
    0x0000216000002188,
    0x00002c0000002c2e,
    0x00002c3000002c5e,
    0x00002c6000002ce4,
    0x00002ceb00002cee,
    0x00002cf200002cf3,
    0x00002d0000002d25,
    0x00002d2700002d27,
    0x00002d2d00002d2d,
    0x00002d3000002d67,
    0x00002d6f00002d6f,
    0x00002d8000002d96,
    0x00002da000002da6,
    0x00002da800002dae,
    0x00002db000002db6,
    0x00002db800002dbe,
    0x00002dc000002dc6,
    0x00002dc800002dce,
    0x00002dd000002dd6,
    0x00002dd800002dde,
    0x0000300500003007,
    0x0000302100003029,
    0x0000303100003035,
    0x000030380000303c,
    0x0000304100003096,
    0x0000309d0000309f,
    0x000030a1000030fa,
    0x000030fc000030ff,
    0x000031050000312f,
    0x000031310000318e,
    0x000031a0000031bf,
    0x000031f0000031ff,
    0x0000340000004dbf,
    0x00004e0000009ffc,
    0x0000a0000000a48c,
    0x0000a4d00000a4fd,
    0x0000a5000000a60c,
    0x0000a6100000a61f,
    0x0000a62a0000a62b,
    0x0000a6400000a66e,
    0x0000a67f0000a69d,
    0x0000a6a00000a6ef,
    0x0000a7170000a71f,
    0x0000a7220000a788,
    0x0000a78b0000a7bf,
    0x0000a7c20000a7ca,
    0x0000a7f50000a801,
    0x0000a8030000a805,
    0x0000a8070000a80a,
    0x0000a80c0000a822,
    0x0000a8400000a873,
    0x0000a8820000a8b3,
    0x0000a8f20000a8f7,
    0x0000a8fb0000a8fb,
    0x0000a8fd0000a8fe,
    0x0000a90a0000a925,
    0x0000a9300000a946,
    0x0000a9600000a97c,
    0x0000a9840000a9b2,
    0x0000a9cf0000a9cf,
    0x0000a9e00000a9e4,
    0x0000a9e60000a9ef,
    0x0000a9fa0000a9fe,
    0x0000aa000000aa28,
    0x0000aa400000aa42,
    0x0000aa440000aa4b,
    0x0000aa600000aa76,
    0x0000aa7a0000aa7a,
    0x0000aa7e0000aaaf,
    0x0000aab10000aab1,
    0x0000aab50000aab6,
    0x0000aab90000aabd,
    0x0000aac00000aac0,
    0x0000aac20000aac2,
    0x0000aadb0000aadd,
    0x0000aae00000aaea,
    0x0000aaf20000aaf4,
    0x0000ab010000ab06,
    0x0000ab090000ab0e,
    0x0000ab110000ab16,
    0x0000ab200000ab26,
    0x0000ab280000ab2e,
    0x0000ab300000ab5a,
    0x0000ab5c0000ab69,
    0x0000ab700000abe2,
    0x0000ac000000d7a3,
    0x0000d7b00000d7c6,
    0x0000d7cb0000d7fb,
    0x0000f9000000fa6d,
    0x0000fa700000fad9,
    0x0000fb000000fb06,
    0x0000fb130000fb17,
    0x0000fb1d0000fb1d,
    0x0000fb1f0000fb28,
    0x0000fb2a0000fb36,
    0x0000fb380000fb3c,
    0x0000fb3e0000fb3e,
    0x0000fb400000fb41,
    0x0000fb430000fb44,
    0x0000fb460000fbb1,
    0x0000fbd30000fc5d,
    0x0000fc640000fd3d,
    0x0000fd500000fd8f,
    0x0000fd920000fdc7,
    0x0000fdf00000fdf9,
    0x0000fe710000fe71,
    0x0000fe730000fe73,
    0x0000fe770000fe77,
    0x0000fe790000fe79,
    0x0000fe7b0000fe7b,
    0x0000fe7d0000fe7d,
    0x0000fe7f0000fefc,
    0x0000ff210000ff3a,
    0x0000ff410000ff5a,
    0x0000ff660000ff9d,
    0x0000ffa00000ffbe,
    0x0000ffc20000ffc7,
    0x0000ffca0000ffcf,
    0x0000ffd20000ffd7,
    0x0000ffda0000ffdc,
    0x000100000001000b,
    0x0001000d00010026,
    0x000100280001003a,
    0x0001003c0001003d,
    0x0001003f0001004d,
    0x000100500001005d,
    0x00010080000100fa,
    0x0001014000010174,
    0x000102800001029c,
    0x000102a0000102d0,
    0x000103000001031f,
    0x0001032d0001034a,
    0x0001035000010375,
    0x000103800001039d,
    0x000103a0000103c3,
    0x000103c8000103cf,
    0x000103d1000103d5,
    0x000104000001049d,
    0x000104b0000104d3,
    0x000104d8000104fb,
    0x0001050000010527,
    0x0001053000010563,
    0x0001060000010736,
    0x0001074000010755,
    0x0001076000010767,
    0x0001080000010805,
    0x0001080800010808,
    0x0001080a00010835,
    0x0001083700010838,
    0x0001083c0001083c,
    0x0001083f00010855,
    0x0001086000010876,
    0x000108800001089e,
    0x000108e0000108f2,
    0x000108f4000108f5,
    0x0001090000010915,
    0x0001092000010939,
    0x00010980000109b7,
    0x000109be000109bf,
    0x00010a0000010a00,
    0x00010a1000010a13,
    0x00010a1500010a17,
    0x00010a1900010a35,
    0x00010a6000010a7c,
    0x00010a8000010a9c,
    0x00010ac000010ac7,
    0x00010ac900010ae4,
    0x00010b0000010b35,
    0x00010b4000010b55,
    0x00010b6000010b72,
    0x00010b8000010b91,
    0x00010c0000010c48,
    0x00010c8000010cb2,
    0x00010cc000010cf2,
    0x00010d0000010d23,
    0x00010e8000010ea9,
    0x00010eb000010eb1,
    0x00010f0000010f1c,
    0x00010f2700010f27,
    0x00010f3000010f45,
    0x00010fb000010fc4,
    0x00010fe000010ff6,
    0x0001100300011037,
    0x00011083000110af,
    0x000110d0000110e8,
    0x0001110300011126,
    0x0001114400011144,
    0x0001114700011147,
    0x0001115000011172,
    0x0001117600011176,
    0x00011183000111b2,
    0x000111c1000111c4,
    0x000111da000111da,
    0x000111dc000111dc,
    0x0001120000011211,
    0x000112130001122b,
    0x0001128000011286,
    0x0001128800011288,
    0x0001128a0001128d,
    0x0001128f0001129d,
    0x0001129f000112a8,
    0x000112b0000112de,
    0x000113050001130c,
    0x0001130f00011310,
    0x0001131300011328,
    0x0001132a00011330,
    0x0001133200011333,
    0x0001133500011339,
    0x0001133d0001133d,
    0x0001135000011350,
    0x0001135d00011361,
    0x0001140000011434,
    0x000114470001144a,
    0x0001145f00011461,
    0x00011480000114af,
    0x000114c4000114c5,
    0x000114c7000114c7,
    0x00011580000115ae,
    0x000115d8000115db,
    0x000116000001162f,
    0x0001164400011644,
    0x00011680000116aa,
    0x000116b8000116b8,
    0x000117000001171a,
    0x000118000001182b,
    0x000118a0000118df,
    0x000118ff00011906,
    0x0001190900011909,
    0x0001190c00011913,
    0x0001191500011916,
    0x000119180001192f,
    0x0001193f0001193f,
    0x0001194100011941,
    0x000119a0000119a7,
    0x000119aa000119d0,
    0x000119e1000119e1,
    0x000119e3000119e3,
    0x00011a0000011a00,
    0x00011a0b00011a32,
    0x00011a3a00011a3a,
    0x00011a5000011a50,
    0x00011a5c00011a89,
    0x00011a9d00011a9d,
    0x00011ac000011af8,
    0x00011c0000011c08,
    0x00011c0a00011c2e,
    0x00011c4000011c40,
    0x00011c7200011c8f,
    0x00011d0000011d06,
    0x00011d0800011d09,
    0x00011d0b00011d30,
    0x00011d4600011d46,
    0x00011d6000011d65,
    0x00011d6700011d68,
    0x00011d6a00011d89,
    0x00011d9800011d98,
    0x00011ee000011ef2,
    0x00011fb000011fb0,
    0x0001200000012399,
    0x000124000001246e,
    0x0001248000012543,
    0x000130000001342e,
    0x0001440000014646,
    0x0001680000016a38,
    0x00016a4000016a5e,
    0x00016ad000016aed,
    0x00016b0000016b2f,
    0x00016b4000016b43,
    0x00016b6300016b77,
    0x00016b7d00016b8f,
    0x00016e4000016e7f,
    0x00016f0000016f4a,
    0x00016f5000016f50,
    0x00016f9300016f9f,
    0x00016fe000016fe1,
    0x00016fe300016fe3,
    0x00017000000187f7,
    0x0001880000018cd5,
    0x00018d0000018d08,
    0x0001b0000001b11e,
    0x0001b1500001b152,
    0x0001b1640001b167,
    0x0001b1700001b2fb,
    0x0001bc000001bc6a,
    0x0001bc700001bc7c,
    0x0001bc800001bc88,
    0x0001bc900001bc99,
    0x0001d4000001d454,
    0x0001d4560001d49c,
    0x0001d49e0001d49f,
    0x0001d4a20001d4a2,
    0x0001d4a50001d4a6,
    0x0001d4a90001d4ac,
    0x0001d4ae0001d4b9,
    0x0001d4bb0001d4bb,
    0x0001d4bd0001d4c3,
    0x0001d4c50001d505,
    0x0001d5070001d50a,
    0x0001d50d0001d514,
    0x0001d5160001d51c,
    0x0001d51e0001d539,
    0x0001d53b0001d53e,
    0x0001d5400001d544,
    0x0001d5460001d546,
    0x0001d54a0001d550,
    0x0001d5520001d6a5,
    0x0001d6a80001d6c0,
    0x0001d6c20001d6da,
    0x0001d6dc0001d6fa,
    0x0001d6fc0001d714,
    0x0001d7160001d734,
    0x0001d7360001d74e,
    0x0001d7500001d76e,
    0x0001d7700001d788,
    0x0001d78a0001d7a8,
    0x0001d7aa0001d7c2,
    0x0001d7c40001d7cb,
    0x0001e1000001e12c,
    0x0001e1370001e13d,
    0x0001e14e0001e14e,
    0x0001e2c00001e2eb,
    0x0001e8000001e8c4,
    0x0001e9000001e943,
    0x0001e94b0001e94b,
    0x0001ee000001ee03,
    0x0001ee050001ee1f,
    0x0001ee210001ee22,
    0x0001ee240001ee24,
    0x0001ee270001ee27,
    0x0001ee290001ee32,
    0x0001ee340001ee37,
    0x0001ee390001ee39,
    0x0001ee3b0001ee3b,
    0x0001ee420001ee42,
    0x0001ee470001ee47,
    0x0001ee490001ee49,
    0x0001ee4b0001ee4b,
    0x0001ee4d0001ee4f,
    0x0001ee510001ee52,
    0x0001ee540001ee54,
    0x0001ee570001ee57,
    0x0001ee590001ee59,
    0x0001ee5b0001ee5b,
    0x0001ee5d0001ee5d,
    0x0001ee5f0001ee5f,
    0x0001ee610001ee62,
    0x0001ee640001ee64,
    0x0001ee670001ee6a,
    0x0001ee6c0001ee72,
    0x0001ee740001ee77,
    0x0001ee790001ee7c,
    0x0001ee7e0001ee7e,
    0x0001ee800001ee89,
    0x0001ee8b0001ee9b,
    0x0001eea10001eea3,
    0x0001eea50001eea9,
    0x0001eeab0001eebb,
    0x000200000002a6dd,
    0x0002a7000002b734,
    0x0002b7400002b81d,
    0x0002b8200002cea1,
    0x0002ceb00002ebe0,
    0x0002f8000002fa1d,
    0x000300000003134a,
];

const XID_CONTINUE_EXTRA: &[u64; 355] = &[
    0x0000003000000039,
    0x0000005f0000005f,
    0x000000b7000000b7,
    0x000003000000036f,
    0x0000038700000387,
    0x0000048300000487,
    0x00000591000005bd,
    0x000005bf000005bf,
    0x000005c1000005c2,
    0x000005c4000005c5,
    0x000005c7000005c7,
    0x000006100000061a,
    0x0000064b00000669,
    0x0000067000000670,
    0x000006d6000006dc,
    0x000006df000006e4,
    0x000006e7000006e8,
    0x000006ea000006ed,
    0x000006f0000006f9,
    0x0000071100000711,
    0x000007300000074a,
    0x000007a6000007b0,
    0x000007c0000007c9,
    0x000007eb000007f3,
    0x000007fd000007fd,
    0x0000081600000819,
    0x0000081b00000823,
    0x0000082500000827,
    0x000008290000082d,
    0x000008590000085b,
    0x000008d3000008e1,
    0x000008e300000903,
    0x0000093a0000093c,
    0x0000093e0000094f,
    0x0000095100000957,
    0x0000096200000963,
    0x000009660000096f,
    0x0000098100000983,
    0x000009bc000009bc,
    0x000009be000009c4,
    0x000009c7000009c8,
    0x000009cb000009cd,
    0x000009d7000009d7,
    0x000009e2000009e3,
    0x000009e6000009ef,
    0x000009fe000009fe,
    0x00000a0100000a03,
    0x00000a3c00000a3c,
    0x00000a3e00000a42,
    0x00000a4700000a48,
    0x00000a4b00000a4d,
    0x00000a5100000a51,
    0x00000a6600000a71,
    0x00000a7500000a75,
    0x00000a8100000a83,
    0x00000abc00000abc,
    0x00000abe00000ac5,
    0x00000ac700000ac9,
    0x00000acb00000acd,
    0x00000ae200000ae3,
    0x00000ae600000aef,
    0x00000afa00000aff,
    0x00000b0100000b03,
    0x00000b3c00000b3c,
    0x00000b3e00000b44,
    0x00000b4700000b48,
    0x00000b4b00000b4d,
    0x00000b5500000b57,
    0x00000b6200000b63,
    0x00000b6600000b6f,
    0x00000b8200000b82,
    0x00000bbe00000bc2,
    0x00000bc600000bc8,
    0x00000bca00000bcd,
    0x00000bd700000bd7,
    0x00000be600000bef,
    0x00000c0000000c04,
    0x00000c3e00000c44,
    0x00000c4600000c48,
    0x00000c4a00000c4d,
    0x00000c5500000c56,
    0x00000c6200000c63,
    0x00000c6600000c6f,
    0x00000c8100000c83,
    0x00000cbc00000cbc,
    0x00000cbe00000cc4,
    0x00000cc600000cc8,
    0x00000cca00000ccd,
    0x00000cd500000cd6,
    0x00000ce200000ce3,
    0x00000ce600000cef,
    0x00000d0000000d03,
    0x00000d3b00000d3c,
    0x00000d3e00000d44,
    0x00000d4600000d48,
    0x00000d4a00000d4d,
    0x00000d5700000d57,
    0x00000d6200000d63,
    0x00000d6600000d6f,
    0x00000d8100000d83,
    0x00000dca00000dca,
    0x00000dcf00000dd4,
    0x00000dd600000dd6,
    0x00000dd800000ddf,
    0x00000de600000def,
    0x00000df200000df3,
    0x00000e3100000e31,
    0x00000e3300000e3a,
    0x00000e4700000e4e,
    0x00000e5000000e59,
    0x00000eb100000eb1,
    0x00000eb300000ebc,
    0x00000ec800000ecd,
    0x00000ed000000ed9,
    0x00000f1800000f19,
    0x00000f2000000f29,
    0x00000f3500000f35,
    0x00000f3700000f37,
    0x00000f3900000f39,
    0x00000f3e00000f3f,
    0x00000f7100000f84,
    0x00000f8600000f87,
    0x00000f8d00000f97,
    0x00000f9900000fbc,
    0x00000fc600000fc6,
    0x0000102b0000103e,
    0x0000104000001049,
    0x0000105600001059,
    0x0000105e00001060,
    0x0000106200001064,
    0x000010670000106d,
    0x0000107100001074,
    0x000010820000108d,
    0x0000108f0000109d,
    0x0000135d0000135f,
    0x0000136900001371,
    0x0000171200001714,
    0x0000173200001734,
    0x0000175200001753,
    0x0000177200001773,
    0x000017b4000017d3,
    0x000017dd000017dd,
    0x000017e0000017e9,
    0x0000180b0000180d,
    0x0000181000001819,
    0x000018a9000018a9,
    0x000019200000192b,
    0x000019300000193b,
    0x000019460000194f,
    0x000019d0000019da,
    0x00001a1700001a1b,
    0x00001a5500001a5e,
    0x00001a6000001a7c,
    0x00001a7f00001a89,
    0x00001a9000001a99,
    0x00001ab000001abd,
    0x00001abf00001ac0,
    0x00001b0000001b04,
    0x00001b3400001b44,
    0x00001b5000001b59,
    0x00001b6b00001b73,
    0x00001b8000001b82,
    0x00001ba100001bad,
    0x00001bb000001bb9,
    0x00001be600001bf3,
    0x00001c2400001c37,
    0x00001c4000001c49,
    0x00001c5000001c59,
    0x00001cd000001cd2,
    0x00001cd400001ce8,
    0x00001ced00001ced,
    0x00001cf400001cf4,
    0x00001cf700001cf9,
    0x00001dc000001df9,
    0x00001dfb00001dff,
    0x0000203f00002040,
    0x0000205400002054,
    0x000020d0000020dc,
    0x000020e1000020e1,
    0x000020e5000020f0,
    0x00002cef00002cf1,
    0x00002d7f00002d7f,
    0x00002de000002dff,
    0x0000302a0000302f,
    0x000030990000309a,
    0x0000a6200000a629,
    0x0000a66f0000a66f,
    0x0000a6740000a67d,
    0x0000a69e0000a69f,
    0x0000a6f00000a6f1,
    0x0000a8020000a802,
    0x0000a8060000a806,
    0x0000a80b0000a80b,
    0x0000a8230000a827,
    0x0000a82c0000a82c,
    0x0000a8800000a881,
    0x0000a8b40000a8c5,
    0x0000a8d00000a8d9,
    0x0000a8e00000a8f1,
    0x0000a8ff0000a909,
    0x0000a9260000a92d,
    0x0000a9470000a953,
    0x0000a9800000a983,
    0x0000a9b30000a9c0,
    0x0000a9d00000a9d9,
    0x0000a9e50000a9e5,
    0x0000a9f00000a9f9,
    0x0000aa290000aa36,
    0x0000aa430000aa43,
    0x0000aa4c0000aa4d,
    0x0000aa500000aa59,
    0x0000aa7b0000aa7d,
    0x0000aab00000aab0,
    0x0000aab20000aab4,
    0x0000aab70000aab8,
    0x0000aabe0000aabf,
    0x0000aac10000aac1,
    0x0000aaeb0000aaef,
    0x0000aaf50000aaf6,
    0x0000abe30000abea,
    0x0000abec0000abed,
    0x0000abf00000abf9,
    0x0000fb1e0000fb1e,
    0x0000fe000000fe0f,
    0x0000fe200000fe2f,
    0x0000fe330000fe34,
    0x0000fe4d0000fe4f,
    0x0000ff100000ff19,
    0x0000ff3f0000ff3f,
    0x0000ff9e0000ff9f,
    0x000101fd000101fd,
    0x000102e0000102e0,
    0x000103760001037a,
    0x000104a0000104a9,
    0x00010a0100010a03,
    0x00010a0500010a06,
    0x00010a0c00010a0f,
    0x00010a3800010a3a,
    0x00010a3f00010a3f,
    0x00010ae500010ae6,
    0x00010d2400010d27,
    0x00010d3000010d39,
    0x00010eab00010eac,
    0x00010f4600010f50,
    0x0001100000011002,
    0x0001103800011046,
    0x000110660001106f,
    0x0001107f00011082,
    0x000110b0000110ba,
    0x000110f0000110f9,
    0x0001110000011102,
    0x0001112700011134,
    0x000111360001113f,
    0x0001114500011146,
    0x0001117300011173,
    0x0001118000011182,
    0x000111b3000111c0,
    0x000111c9000111cc,
    0x000111ce000111d9,
    0x0001122c00011237,
    0x0001123e0001123e,
    0x000112df000112ea,
    0x000112f0000112f9,
    0x0001130000011303,
    0x0001133b0001133c,
    0x0001133e00011344,
    0x0001134700011348,
    0x0001134b0001134d,
    0x0001135700011357,
    0x0001136200011363,
    0x000113660001136c,
    0x0001137000011374,
    0x0001143500011446,
    0x0001145000011459,
    0x0001145e0001145e,
    0x000114b0000114c3,
    0x000114d0000114d9,
    0x000115af000115b5,
    0x000115b8000115c0,
    0x000115dc000115dd,
    0x0001163000011640,
    0x0001165000011659,
    0x000116ab000116b7,
    0x000116c0000116c9,
    0x0001171d0001172b,
    0x0001173000011739,
    0x0001182c0001183a,
    0x000118e0000118e9,
    0x0001193000011935,
    0x0001193700011938,
    0x0001193b0001193e,
    0x0001194000011940,
    0x0001194200011943,
    0x0001195000011959,
    0x000119d1000119d7,
    0x000119da000119e0,
    0x000119e4000119e4,
    0x00011a0100011a0a,
    0x00011a3300011a39,
    0x00011a3b00011a3e,
    0x00011a4700011a47,
    0x00011a5100011a5b,
    0x00011a8a00011a99,
    0x00011c2f00011c36,
    0x00011c3800011c3f,
    0x00011c5000011c59,
    0x00011c9200011ca7,
    0x00011ca900011cb6,
    0x00011d3100011d36,
    0x00011d3a00011d3a,
    0x00011d3c00011d3d,
    0x00011d3f00011d45,
    0x00011d4700011d47,
    0x00011d5000011d59,
    0x00011d8a00011d8e,
    0x00011d9000011d91,
    0x00011d9300011d97,
    0x00011da000011da9,
    0x00011ef300011ef6,
    0x00016a6000016a69,
    0x00016af000016af4,
    0x00016b3000016b36,
    0x00016b5000016b59,
    0x00016f4f00016f4f,
    0x00016f5100016f87,
    0x00016f8f00016f92,
    0x00016fe400016fe4,
    0x00016ff000016ff1,
    0x0001bc9d0001bc9e,
    0x0001d1650001d169,
    0x0001d16d0001d172,
    0x0001d17b0001d182,
    0x0001d1850001d18b,
    0x0001d1aa0001d1ad,
    0x0001d2420001d244,
    0x0001d7ce0001d7ff,
    0x0001da000001da36,
    0x0001da3b0001da6c,
    0x0001da750001da75,
    0x0001da840001da84,
    0x0001da9b0001da9f,
    0x0001daa10001daaf,
    0x0001e0000001e006,
    0x0001e0080001e018,
    0x0001e01b0001e021,
    0x0001e0230001e024,
    0x0001e0260001e02a,
    0x0001e1300001e136,
    0x0001e1400001e149,
    0x0001e2ec0001e2f9,
    0x0001e8d00001e8d6,
    0x0001e9440001e94a,
    0x0001e9500001e959,
    0x0001fbf00001fbf9,
    0x000e0100000e01ef,
];

fn is_word_start_code(code: u32) -> bool {
    if code < 0x80 {
        return (code >= 0x41 && code <= 0x5A)
            || (code >= 0x61 && code <= 0x7A)
            || code == 0x5F;
    }
    in_range_table(XID_START_RANGES, code)
}

fn is_word_continue_code(code: u32) -> bool {
    if code < 0x80 {
        return (code >= 0x41 && code <= 0x5A)
            || (code >= 0x61 && code <= 0x7A)
            || (code >= 0x30 && code <= 0x39)
            || code == 0x5F;
    }
    if in_range_table(XID_START_RANGES, code) {
        return true;
    }
    in_range_table(XID_CONTINUE_EXTRA, code)
}

/// Binary search a sorted table of inclusive `(start << 32) | end` range pairs.
fn in_range_table(ranges: &[u64], code: u32) -> bool {
    let mut lo: usize = 0;
    let mut hi: usize = ranges.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let entry = ranges[mid];
        let start = (entry >> 32) as u32;
        let end = entry as u32;
        if code < start {
            hi = mid;
        } else if code > end {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    false
}
