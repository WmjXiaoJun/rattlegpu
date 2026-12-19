//! Tests for the phase-2 WGSL lexer and numeric literal parser.
//!
//! The test vectors follow naga's own WGSL lexer/number tests at wgpu pin
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`, the WGSL spec syntax tables,
//! and additional edge cases for spans, positions, template list discovery,
//! doc comments and Unicode identifiers.

use wgpu_rattle::wgsl_lexer::{
    is_identifier_continue, is_identifier_start, is_keyword, is_reserved_or_keyword,
    is_reserved_word, is_valid_identifier, lex, lex_with_options, parse_float_literal,
    parse_int_literal, parse_number, position_at, F16, Keyword, LexError, LexErrorKind, LexOptions,
    Lexer, Number, NumberError, NumberExtension, Punct, SourcePosition, Span, Token, TokenKind,
    KEYWORDS, RESERVED_WORDS,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn lex_ok(source: &str) -> Vec<Token> {
    match lex(source) {
        Ok(tokens) => tokens,
        Err(error) => panic!("lex({:?}) failed: {:?}", source, error),
    }
}

fn only_token(source: &str) -> Token {
    let tokens = lex_ok(source);
    assert_eq!(tokens.len(), 1, "expected one token for {:?}", source);
    tokens[0].clone()
}

fn only_kind(source: &str) -> TokenKind {
    only_token(source).kind
}

fn only_number(source: &str) -> Number {
    match only_token(source).kind {
        TokenKind::Number(number) => number,
        other => panic!("expected a number for {:?}, got {:?}", source, other),
    }
}

fn id(name: &str) -> TokenKind {
    TokenKind::Identifier(name.to_string())
}

fn kw(keyword: Keyword) -> TokenKind {
    TokenKind::Keyword(keyword)
}

fn punct(p: Punct) -> TokenKind {
    TokenKind::Punct(p)
}

fn num(number: Number) -> TokenKind {
    TokenKind::Number(number)
}

fn lexemes(source: &str) -> Vec<String> {
    lex_ok(source)
        .iter()
        .map(|token| token.text(source).to_string())
        .collect()
}

/// Assert the lexeme stream of `source`, written as whitespace-separated token
/// spellings (none of the sources used here contain whitespace inside tokens).
fn expect_lexemes(source: &str, expected: &str) {
    let actual = lexemes(source);
    let expected_tokens: Vec<String> = expected
        .split_whitespace()
        .map(|text| text.to_string())
        .collect();
    assert_eq!(actual, expected_tokens, "lexemes for {:?}", source);
}

fn expect_lex_error(source: &str) -> LexError {
    match lex(source) {
        Ok(tokens) => panic!("expected a lex error for {:?}, got {:?}", source, tokens),
        Err(error) => error,
    }
}

fn expect_invalid_number(source: &str, expected: NumberError) -> LexError {
    let error = expect_lex_error(source);
    assert_eq!(
        error.kind,
        LexErrorKind::InvalidNumber(expected),
        "error kind for {:?}",
        source
    );
    assert_eq!(error.span.text(source), source, "error span for {:?}", source);
    assert_eq!(error.span.start, 0, "error span start for {:?}", source);
    assert_eq!(error.span.end, source.len(), "error span end for {:?}", source);
    error
}

fn expect_not_representable(source: &str) {
    expect_invalid_number(source, NumberError::NotRepresentable);
}

fn f32_bits(source: &str) -> u32 {
    match only_number(source) {
        Number::F32(value) => value.to_bits(),
        other => panic!("expected F32 for {:?}, got {:?}", source, other),
    }
}

fn f16_bits(source: &str) -> u16 {
    match only_number(source) {
        Number::F16(value) => value.to_bits(),
        other => panic!("expected F16 for {:?}, got {:?}", source, other),
    }
}

fn expect_position(source: &str, offset: usize, line: u32, column: u32) {
    assert_eq!(
        position_at(source, offset),
        SourcePosition {
            offset,
            line,
            column
        },
        "position at offset {} of {:?}",
        offset,
        source
    );
}

fn assert_spans_well_formed(source: &str, tokens: &[Token]) {
    let mut previous_end = 0usize;
    for (index, token) in tokens.iter().enumerate() {
        assert!(
            token.span.start >= previous_end,
            "token {} overlaps the previous token in {:?}",
            index,
            source
        );
        assert!(
            token.span.end > token.span.start,
            "token {} is empty in {:?}",
            index,
            source
        );
        assert_eq!(
            token.text(source),
            &source[token.span.start..token.span.end],
            "token {} text in {:?}",
            index,
            source
        );
        previous_end = token.span.end;
    }
}

// ---------------------------------------------------------------------------
// Basic lexing, whitespace, trivia
// ---------------------------------------------------------------------------

#[test]
fn empty_and_whitespace_only_sources_have_no_tokens() {
    assert_eq!(lex_ok("").len(), 0);
    assert_eq!(lex_ok("   \t\n\r\n  ").len(), 0);
    assert_eq!(lex_ok("\u{2028}\u{2029}\u{0085}\u{200E}\u{200F}").len(), 0);
    let mut lexer = Lexer::new("");
    assert_eq!(lexer.next_token(), Ok(None));
    assert_eq!(lexer.next_token(), Ok(None));
}

#[test]
fn all_wgsl_blankspace_is_trivia() {
    // All Pattern_White_Space code points, contiguously.
    let source = "\u{0020}\u{0009}\u{000A}\u{000B}\u{000C}\u{000D}\u{0085}\u{200E}\u{200F}\u{2028}\u{2029}";
    assert_eq!(lex_ok(source).len(), 0);

    let mut options = LexOptions::default();
    options.include_trivia = true;
    let tokens = lex_with_options(source, options).unwrap();
    assert_eq!(tokens.len(), 1);
    assert_eq!(tokens[0].kind, TokenKind::Whitespace);
    assert_eq!(tokens[0].span, Span::new(0, source.len()));
    assert_eq!(tokens[0].text(source), source);
}

#[test]
fn lexer_streams_tokens_and_reaches_eof() {
    let source = "var x: i32;";
    let mut lexer = Lexer::new(source);
    let mut tokens: Vec<Token> = Vec::new();
    loop {
        match lexer.next_token().unwrap() {
            Some(token) => tokens.push(token),
            None => break,
        }
    }
    assert_eq!(tokens, lex_ok(source));
    assert_eq!(lexer.next_token(), Ok(None));
    assert_eq!(lexer.next_token(), Ok(None));
    assert_eq!(lexer.byte_offset(), source.len());
}

#[test]
fn lexer_byte_offset_and_position_track_tokens() {
    let source = "let x: i32;\n  return x;";
    let mut lexer = Lexer::new(source);
    assert_eq!(lexer.byte_offset(), 0);
    assert_eq!(lexer.position(), SourcePosition::new(0, 1, 1));
    assert_eq!(lexer.source(), source);
    assert_eq!(lexer.options(), LexOptions::default());

    let expected_offsets = [3usize, 5, 6, 10, 11, 20, 22, 23];
    let mut index = 0usize;
    while let Some(token) = lexer.next_token().unwrap() {
        assert_eq!(lexer.byte_offset(), token.span.end);
        if index < expected_offsets.len() {
            assert_eq!(token.span.end, expected_offsets[index], "token {}", index);
        }
        index += 1;
    }
    assert_eq!(index, expected_offsets.len());
    assert_eq!(lexer.byte_offset(), source.len());
    assert_eq!(lexer.position(), SourcePosition::new(source.len(), 2, 12));
}

#[test]
fn trivia_tokens_carry_exact_spans() {
    let source = " \tvar\r\nx // hi\n";
    let mut options = LexOptions::default();
    options.include_trivia = true;
    let tokens = lex_with_options(source, options).unwrap();
    let kinds: Vec<TokenKind> = tokens.iter().map(|token| token.kind.clone()).collect();
    assert_eq!(
        kinds,
        vec![
            TokenKind::Whitespace,
            TokenKind::Keyword(Keyword::Var),
            TokenKind::Whitespace,
            TokenKind::Identifier("x".to_string()),
            TokenKind::Whitespace,
            TokenKind::Comment,
            TokenKind::Whitespace,
        ]
    );
    assert_eq!(
        tokens
            .iter()
            .map(|token| token.text(source))
            .collect::<Vec<&str>>(),
        vec![" \t", "var", "\r\n", "x", " ", "// hi", "\n"]
    );
    assert_eq!(tokens[5].span, Span::new(9, 14));
    assert_spans_well_formed(source, &tokens);
}

#[test]
fn comments_separate_tokens() {
    expect_lexemes("a/*x*/b", "a b");
    expect_lexemes("a//x\nb", "a b");
    expect_lexemes("1/*x*/2", "1 2");
    expect_lexemes("let/*c*/x=1;", "let x = 1 ;");
    expect_lexemes("/* lead */ var x/*mid*/: i32; /* tail */", "var x : i32 ;");
}

#[test]
fn line_comments_end_at_every_wgsl_line_break() {
    // LF, CRLF, CR, VT, FF, NEL, LS, PS all terminate a line comment.
    let source = "//a\n1 //b\r\n2 //c\r3 //d\u{000B}4 //e\u{000C}5 //f\u{0085}6 //g\u{2028}7 //h\u{2029}8";
    let tokens = lex_ok(source);
    let numbers: Vec<Number> = tokens
        .iter()
        .map(|token| token.number().expect("number token"))
        .collect();
    let expected: Vec<Number> = (1..=8).map(Number::AbstractInt).collect();
    assert_eq!(numbers, expected);

    // A line comment with no trailing line break, and comment-only input.
    expect_lexemes("x //", "x");
    assert_eq!(lex_ok("// only a comment").len(), 0);
    assert_eq!(lex_ok("/// doc only").len(), 0);
}

#[test]
fn block_comments_nest() {
    assert_eq!(lex_ok("/* simple */").len(), 0);
    expect_lexemes("a /* x /* y */ z */ b", "a b");
    expect_lexemes("a/*/*/*deep*/*/*/b", "a b");
    expect_lexemes("/* /* */ */ x", "x");
    expect_lexemes("a/*/ x */b", "a b");
    assert_eq!(lex_ok("/**/").len(), 0);
    assert_eq!(lex_ok("/***/").len(), 0);
    // A star before the slash is not a nesting marker, and vice versa.
    expect_lexemes("/* ** / * */x", "x");
}

#[test]
fn unterminated_block_comment_is_an_error() {
    let error = expect_lex_error("a /* b");
    assert_eq!(error.kind, LexErrorKind::UnterminatedBlockComment);
    assert_eq!(error.span, Span::new(2, 6));
    assert_eq!(error.span.text("a /* b"), "/* b");

    let error = expect_lex_error("/* /* */");
    assert_eq!(error.kind, LexErrorKind::UnterminatedBlockComment);
    assert_eq!(error.span, Span::new(0, 8));

    let error = expect_lex_error("/*");
    assert_eq!(error.kind, LexErrorKind::UnterminatedBlockComment);
    assert_eq!(error.span, Span::new(0, 2));

    let error = expect_lex_error("/*!");
    assert_eq!(error.kind, LexErrorKind::UnterminatedBlockComment);
    assert_eq!(error.span, Span::new(0, 3));

    // The lexer yields the tokens before the bad comment and then the error.
    let mut lexer = Lexer::new("var x; /* nope");
    assert_eq!(lexer.next_token().unwrap().unwrap().kind, kw(Keyword::Var));
    assert_eq!(lexer.next_token().unwrap().unwrap().kind, id("x"));
    assert_eq!(lexer.next_token().unwrap().unwrap().kind, punct(Punct::Semicolon));
    assert_eq!(lexer.next_token().unwrap_err().kind, LexErrorKind::UnterminatedBlockComment);
}

// ---------------------------------------------------------------------------
// Keywords and reserved words
// ---------------------------------------------------------------------------

#[test]
fn every_keyword_lexes_and_round_trips() {
    assert_eq!(Keyword::all().len(), 26);
    assert_eq!(KEYWORDS.len(), 26);
    let all = Keyword::all();
    for (index, keyword) in all.iter().enumerate() {
        let spelling = keyword.as_str();
        assert_eq!(spelling, KEYWORDS[index]);
        assert_eq!(Keyword::lookup(spelling), Some(*keyword));
        assert_eq!(only_kind(spelling), kw(*keyword));
        assert_eq!(only_token(spelling).text(spelling), spelling);
        assert!(is_keyword(spelling));
        assert!(!is_reserved_word(spelling));
        assert!(is_reserved_or_keyword(spelling));
        assert!(!is_valid_identifier(spelling));
    }
    // Duplicate-free and every spelling in KEYWORDS is a keyword.
    for index in 0..all.len() {
        let mut other = index + 1;
        while other < all.len() {
            assert_ne!(all[index], all[other]);
            other += 1;
        }
        assert!(Keyword::lookup(KEYWORDS[index]).is_some());
    }
    assert_eq!(Keyword::lookup("not_a_keyword"), None);
    assert_eq!(Keyword::lookup("Var"), None); // keywords are case-sensitive
}

#[test]
fn every_reserved_word_lexes_and_round_trips() {
    assert_eq!(RESERVED_WORDS.len(), 146);
    for &word in RESERVED_WORDS.iter() {
        assert_eq!(
            only_kind(word),
            TokenKind::ReservedWord(word.to_string()),
            "reserved word {:?}",
            word
        );
        assert_eq!(only_token(word).text(word), word);
        assert!(is_reserved_word(word));
        assert!(is_reserved_or_keyword(word));
        assert!(!is_keyword(word));
        assert_eq!(Keyword::lookup(word), None);
        assert!(!is_valid_identifier(word));
    }
    // The table is sorted (binary search depends on it) and duplicate-free.
    for index in 1..RESERVED_WORDS.len() {
        assert!(
            RESERVED_WORDS[index - 1] < RESERVED_WORDS[index],
            "RESERVED_WORDS is not sorted at {}: {:?} then {:?}",
            index,
            RESERVED_WORDS[index - 1],
            RESERVED_WORDS[index]
        );
    }
    assert!(!is_reserved_word("not_reserved"));
    assert!(!is_reserved_word(""));
    assert!(!is_reserved_word("Var"));
    // Spot checks against the spec's reserved-word list.
    for word in ["NULL", "Self", "attribute", "goto", "nullptr", "yield", "wgsl", "type"] {
        assert!(is_reserved_word(word), "{:?} should be reserved", word);
    }
    // Keywords are not part of the reserved-word table itself.
    assert!(!is_reserved_word("fn"));
    assert!(is_reserved_or_keyword("fn"));
}

#[test]
fn true_and_false_are_keywords_and_boolean_literals() {
    let tokens = lex_ok("true false");
    assert_eq!(tokens.len(), 2);
    assert_eq!(tokens[0].kind, kw(Keyword::True));
    assert_eq!(tokens[1].kind, kw(Keyword::False));
    assert_eq!(tokens[0].kind.as_bool(), Some(true));
    assert_eq!(tokens[1].kind.as_bool(), Some(false));
    assert_eq!(tokens[0].kind.keyword(), Some(Keyword::True));
    assert_eq!(tokens[0].kind.number(), None);
    assert_eq!(lex_ok("true_ falsehood")[0].kind, id("true_"));
    assert_eq!(lex_ok("true_ falsehood")[1].kind, id("falsehood"));
}

// ---------------------------------------------------------------------------
// Identifiers and Unicode
// ---------------------------------------------------------------------------

#[test]
fn basic_identifiers() {
    expect_lexemes(
        "id123_OK _x x_ _foo_bar __reserved x1y2 a_b_c",
        "id123_OK _x x_ _foo_bar __reserved x1y2 a_b_c",
    );
    assert_eq!(only_kind("id123_OK"), id("id123_OK"));
    assert_eq!(only_kind("_x"), id("_x"));
    assert_eq!(only_kind("x_"), id("x_"));
    assert_eq!(only_kind("__reserved"), id("__reserved"));
    // A word is maximal: underscores and digits are part of it.
    let tokens = lex_ok("abc123def");
    assert_eq!(tokens.len(), 1);
    assert_eq!(tokens[0].kind, id("abc123def"));
    // Identifiers are case-sensitive and keywords only match exactly.
    assert_eq!(only_kind("Var"), id("Var"));
    assert_eq!(only_kind("varx"), id("varx"));
    assert_eq!(only_kind("variable"), id("variable"));
}

#[test]
fn underscore_is_a_syntactic_token_not_an_identifier() {
    assert_eq!(only_kind("_"), punct(Punct::Underscore));
    assert_eq!(Punct::lookup("_"), Some(Punct::Underscore));
    // Even adjacent to other tokens, `_` stays a separate token.
    expect_lexemes("_ _x x_ x _1 __", "_ _x x_ x _1 __");
    assert_eq!(lex_ok("_ _x x_ x _1 __")[0].kind, punct(Punct::Underscore));
    assert_eq!(lex_ok("_ _x x_ x _1 __")[4].kind, id("_1"));
    assert_eq!(lex_ok("_ _x x_ x _1 __")[5].kind, id("__"));
    assert!(!is_valid_identifier("_"));
    assert!(is_valid_identifier("_x"));
}

#[test]
fn unicode_identifiers_follow_xid_rules() {
    // Greek, Chinese, Latin accents, non-BMP math letter, combining marks.
    for word in ["αβγ", "变量", "café", "π", "𝒙", "x_é", "hello世界"] {
        let tokens = lex_ok(word);
        assert_eq!(tokens.len(), 1, "unicode word {:?}", word);
        assert_eq!(tokens[0].kind, id(word), "unicode word {:?}", word);
        assert_eq!(tokens[0].text(word), word);
        assert!(is_valid_identifier(word), "unicode word {:?}", word);
    }
    // Combining mark continues an identifier.
    let combining = "a\u{0301}";
    assert_eq!(only_kind(combining), id(combining));
    assert!(is_identifier_continue('\u{0301}'));
    assert!(!is_identifier_start('\u{0301}'));
    // Non-ASCII digits are not valid starts but can continue.
    assert!(is_identifier_continue('٣'));
    assert!(!is_identifier_start('٣'));
    assert_eq!(only_kind("a٣"), id("a٣"));
    // Keywords in unicode context are still just ascii keywords.
    expect_lexemes("let café = αβ;", "let café = αβ ;");
    assert_eq!(lex_ok("let café = αβ;")[1].kind, id("café"));
    assert_eq!(lex_ok("let café = αβ;")[3].kind, id("αβ"));
}

#[test]
fn identifier_start_and_continue_helpers() {
    assert!(is_identifier_start('_'));
    assert!(is_identifier_start('a'));
    assert!(is_identifier_start('Z'));
    assert!(is_identifier_start('α'));
    assert!(is_identifier_start('𝒙'));
    assert!(!is_identifier_start('0'));
    assert!(!is_identifier_start('-'));
    assert!(!is_identifier_start(' '));
    assert!(!is_identifier_start('😀'));

    assert!(is_identifier_continue('_'));
    assert!(is_identifier_continue('a'));
    assert!(is_identifier_continue('Z'));
    assert!(is_identifier_continue('0'));
    assert!(is_identifier_continue('9'));
    assert!(is_identifier_continue('α'));
    assert!(is_identifier_continue('\u{0301}'));
    assert!(!is_identifier_continue('-'));
    assert!(!is_identifier_continue(' '));
}

#[test]
fn identifier_validity_helper() {
    for good in ["x", "abc", "_x", "x1", "_0", "café", "αβ", "a_b_c"] {
        assert!(is_valid_identifier(good), "{:?} should be valid", good);
    }
    for bad in [
        "",
        "_",
        "__x",
        "__",
        "x y",
        "1x",
        "x-y",
        "x.y",
        "x y",
        "fn",
        "true",
        "while",
        "NULL",
        "yield",
        "attribute",
        "π fn",
        "😀",
    ] {
        assert!(!is_valid_identifier(bad), "{:?} should be invalid", bad);
    }
    // `__` prefix is lexed as an identifier; the parser rejects it via this helper.
    assert_eq!(only_kind("__x"), id("__x"));
    assert!(!is_valid_identifier("__x"));
}

// ---------------------------------------------------------------------------
// Punctuation and operators
// ---------------------------------------------------------------------------

#[test]
fn every_punct_lexes_from_its_spelling() {
    let all = Punct::all();
    assert_eq!(all.len(), 48);
    for &p in all.iter() {
        if p == Punct::TemplateArgsStart || p == Punct::TemplateArgsEnd {
            // These spellings are produced only by template list discovery.
            assert_eq!(p.as_str(), if p == Punct::TemplateArgsStart { "<" } else { ">" });
            continue;
        }
        let spelling = p.as_str();
        assert_eq!(Punct::lookup(spelling), Some(p), "lookup {:?}", spelling);
        let token = only_token(spelling);
        assert_eq!(token.kind, punct(p), "spelling {:?}", spelling);
        assert_eq!(token.text(spelling), spelling);
        assert_eq!(token.span, Span::new(0, spelling.len()));
    }
    assert_eq!(Punct::lookup("not a punct"), None);
    assert_eq!(Punct::lookup(""), None);
    assert_eq!(Punct::lookup("&&&"), None);
    // `<` and `>` spell the raw comparison tokens, never the template variants.
    assert_eq!(Punct::lookup("<"), Some(Punct::LessThan));
    assert_eq!(Punct::lookup(">"), Some(Punct::GreaterThan));
}

#[test]
fn maximal_munch_for_multi_character_operators() {
    let cases: &[(&str, &str)] = &[
        ("a->b", "a -> b"),
        ("a==b", "a == b"),
        ("a!=b", "a != b"),
        ("a<=b", "a <= b"),
        ("a>=b", "a >= b"),
        ("a&&b", "a && b"),
        ("a||b", "a || b"),
        ("a<<b", "a << b"),
        ("a>>b", "a >> b"),
        ("a+=b", "a += b"),
        ("a-=b", "a -= b"),
        ("a*=b", "a *= b"),
        ("a/=b", "a /= b"),
        ("a%=b", "a %= b"),
        ("a&=b", "a &= b"),
        ("a|=b", "a |= b"),
        ("a^=b", "a ^= b"),
        ("a<<=b", "a <<= b"),
        ("a>>=b", "a >>= b"),
        ("a++b", "a ++ b"),
        ("a--b", "a -- b"),
        ("a->b", "a -> b"),
        ("a=b", "a = b"),
        ("a<b", "a < b"),
        ("a>b", "a > b"),
        ("a+b", "a + b"),
        ("a-b", "a - b"),
        ("a*b", "a * b"),
        ("a/b", "a / b"),
        ("a%b", "a % b"),
        ("a&b", "a & b"),
        ("a|b", "a | b"),
        ("a^b", "a ^ b"),
        ("a!b", "a ! b"),
        ("a~b", "a ~ b"),
    ];
    for &(source, expected) in cases {
        expect_lexemes(source, expected);
    }
}

#[test]
fn adjacent_operators_split_by_maximal_munch() {
    expect_lexemes("a+++b", "a ++ + b");
    expect_lexemes("a---b", "a -- - b");
    expect_lexemes("a<--b", "a < -- b");
    expect_lexemes("a<==b", "a <= = b");
    expect_lexemes("a>>=b", "a >>= b");
    expect_lexemes("a>>>=b", "a >> >= b");
    expect_lexemes("a<<=b", "a <<= b");
    expect_lexemes("a~~~b", "a ~ ~ ~ b");
    expect_lexemes("a&&&b", "a && & b");
    expect_lexemes("a|||b", "a || | b");
    expect_lexemes("a==-b", "a == - b");
    expect_lexemes("a!=-b", "a != - b");
    expect_lexemes("a<<-b", "a << - b");
    expect_lexemes("a-->b", "a -- > b");
}

#[test]
fn delimiters_and_separators() {
    expect_lexemes("()[]{}:;,.\u{40}", "( ) [ ] { } : ; , . @");
    expect_lexemes("fn f() -> i32 { return 1; }", "fn f ( ) -> i32 { return 1 ; }");
    expect_lexemes("a[i].xy = b;", "a [ i ] . xy = b ;");
    // A dot not followed by a digit is Period; `.5` is a number.
    expect_lexemes(".5 . .x", ".5 . . x");
    assert_eq!(only_kind("."), punct(Punct::Period));
    assert_eq!(only_kind(".5"), num(Number::AbstractFloat(0.5)));
}

// ---------------------------------------------------------------------------
// Doc comments
// ---------------------------------------------------------------------------

#[test]
fn doc_comments_are_skipped_by_default() {
    let source = "/// line doc\n/** block doc */\n//! module line\n/*! module block */\nvar x: i32;";
    let tokens = lex_ok(source);
    assert_eq!(tokens.len(), 5);
    assert_eq!(tokens[0].kind, kw(Keyword::Var));
    assert_eq!(tokens[2].kind, punct(Punct::Colon));
}

#[test]
fn doc_comment_tokens_are_available_as_an_option() {
    let source = "/// line doc\n/** block doc */\n//! module line\n/*! module block */\nvar x: i32;";
    let mut options = LexOptions::default();
    options.include_doc_comments = true;
    let tokens = lex_with_options(source, options).unwrap();
    assert_eq!(tokens.len(), 9);
    assert_eq!(
        tokens[0].kind,
        TokenKind::DocComment("/// line doc".to_string())
    );
    assert_eq!(
        tokens[1].kind,
        TokenKind::DocComment("/** block doc */".to_string())
    );
    assert_eq!(
        tokens[2].kind,
        TokenKind::ModuleDocComment("//! module line".to_string())
    );
    assert_eq!(
        tokens[3].kind,
        TokenKind::ModuleDocComment("/*! module block */".to_string())
    );
    assert_eq!(tokens[4].kind, kw(Keyword::Var));
    assert_eq!(tokens[0].text(source), "/// line doc");
    assert_eq!(tokens[1].text(source), "/** block doc */");
    assert_eq!(tokens[2].text(source), "//! module line");
    assert_eq!(tokens[3].text(source), "/*! module block */");
    assert_spans_well_formed(source, &tokens);
}

#[test]
fn doc_comment_classification_edge_cases() {
    let mut options = LexOptions::default();
    options.include_doc_comments = true;
    options.include_trivia = true;

    // `////` is a doc comment (the third character decides), `//*` is not.
    let tokens = lex_with_options("//// four\n//* plain\n//! module\n", options).unwrap();
    assert_eq!(
        tokens[0].kind,
        TokenKind::DocComment("//// four".to_string())
    );
    assert_eq!(tokens[1].kind, TokenKind::Whitespace);
    assert_eq!(tokens[2].kind, TokenKind::Comment);
    assert_eq!(tokens[3].kind, TokenKind::Whitespace);
    assert_eq!(
        tokens[4].kind,
        TokenKind::ModuleDocComment("//! module".to_string())
    );

    // `/**/` counts as a block doc comment in naga, `/*!*/` as module doc.
    let tokens = lex_with_options("/**/ /*!*/ /** x */ /*! x */", options).unwrap();
    assert_eq!(tokens[0].kind, TokenKind::DocComment("/**/".to_string()));
    assert_eq!(tokens[1].kind, TokenKind::Whitespace);
    assert_eq!(
        tokens[2].kind,
        TokenKind::ModuleDocComment("/*!*/".to_string())
    );
    assert_eq!(tokens[3].kind, TokenKind::Whitespace);
    assert_eq!(tokens[4].kind, TokenKind::DocComment("/** x */".to_string()));
    assert_eq!(tokens[5].kind, TokenKind::Whitespace);
    assert_eq!(
        tokens[6].kind,
        TokenKind::ModuleDocComment("/*! x */".to_string())
    );

    // Nested block doc comment is one token.
    let tokens = lex_with_options("/** outer /* inner */ tail */", options).unwrap();
    assert_eq!(tokens.len(), 1);
    assert_eq!(
        tokens[0].kind,
        TokenKind::DocComment("/** outer /* inner */ tail */".to_string())
    );

    // A plain block comment (third char is not `*` or `!`).
    let tokens = lex_with_options("/* plain */", options).unwrap();
    assert_eq!(tokens.len(), 1);
    assert_eq!(tokens[0].kind, TokenKind::Comment);
}

#[test]
fn doc_comments_become_plain_comments_when_only_trivia_is_requested() {
    let source = "/// doc\nvar x;";
    let mut options = LexOptions::default();
    options.include_trivia = true;
    let tokens = lex_with_options(source, options).unwrap();
    assert_eq!(tokens[0].kind, TokenKind::Comment);
    assert_eq!(tokens[0].text(source), "/// doc");
    assert_eq!(tokens[1].kind, TokenKind::Whitespace);
    assert_eq!(tokens[2].kind, kw(Keyword::Var));
}

#[test]
fn include_doc_comments_without_trivia() {
    let source = "/// doc\nvar x;";
    let mut options = LexOptions::default();
    options.include_doc_comments = true;
    let tokens = lex_with_options(source, options).unwrap();
    assert_eq!(tokens.len(), 4);
    assert_eq!(tokens[0].kind, TokenKind::DocComment("/// doc".to_string()));
    assert_eq!(tokens[1].kind, kw(Keyword::Var));
    assert_eq!(tokens[2].kind, id("x"));
    assert_eq!(tokens[3].kind, punct(Punct::Semicolon));
}

// ---------------------------------------------------------------------------
// Strings (naga debugPrintf extension)
// ---------------------------------------------------------------------------

#[test]
fn string_literals_are_a_debug_printf_extension() {
    let token = only_token("\"hello\"");
    assert_eq!(token.kind, TokenKind::StringLiteral("hello".to_string()));
    assert_eq!(token.text("\"hello\""), "\"hello\"");
    assert_eq!(token.span, Span::new(0, 7));

    // Raw content: escapes are not decoded, and `\"` does not close the string.
    let source = "\"a\\\"b\\\\c\"";
    let token = only_token(source);
    match token.kind {
        TokenKind::StringLiteral(content) => assert_eq!(content, "a\\\"b\\\\c"),
        other => panic!("expected string literal, got {:?}", other),
    }

    // Multibyte content is kept intact.
    let token = only_token("\"héllo 😀\"");
    assert_eq!(token.kind, TokenKind::StringLiteral("héllo 😀".to_string()));

    // Usable as a call argument in debugPrintf-style code.
    let tokens = lex_ok("debugPrintf(\"%d\", 1);");
    assert_eq!(tokens[0].kind, id("debugPrintf"));
    assert_eq!(tokens[2].kind, TokenKind::StringLiteral("%d".to_string()));
    assert_eq!(tokens[3].kind, punct(Punct::Comma));
}

#[test]
fn unterminated_string_is_an_error() {
    let error = expect_lex_error("var x = \"oops");
    assert_eq!(error.kind, LexErrorKind::UnterminatedStringLiteral);
    assert_eq!(error.span.text("var x = \"oops"), "\"oops");

    // A trailing escaped quote does not close the literal.
    let source = "\"abc\\\"";
    let error = expect_lex_error(source);
    assert_eq!(error.kind, LexErrorKind::UnterminatedStringLiteral);
    assert_eq!(error.span, Span::new(0, source.len()));
}

// ---------------------------------------------------------------------------
// Spans and source positions
// ---------------------------------------------------------------------------

#[test]
fn spans_are_exact_byte_ranges() {
    let source = "var x: i32 = 1;";
    let tokens = lex_ok(source);
    let expected: &[(&str, usize, usize)] = &[
        ("var", 0, 3),
        ("x", 4, 5),
        (":", 5, 6),
        ("i32", 7, 10),
        ("=", 11, 12),
        ("1", 13, 14),
        (";", 14, 15),
    ];
    assert_eq!(tokens.len(), expected.len());
    for index in 0..expected.len() {
        let (text, start, end) = expected[index];
        assert_eq!(tokens[index].text(source), text, "token {}", index);
        assert_eq!(tokens[index].span, Span::new(start, end), "token {}", index);
        assert_eq!(tokens[index].span.text(source), text);
        assert_eq!(tokens[index].span.len(), end - start);
        assert!(!tokens[index].span.is_empty());
    }
    assert_spans_well_formed(source, &tokens);
}

#[test]
fn spans_are_exact_across_multiline_source() {
    let source = "fn f() {\n  return 1;\n}\n";
    let tokens = lex_ok(source);
    let expected: &[(&str, usize, usize)] = &[
        ("fn", 0, 2),
        ("f", 3, 4),
        ("(", 4, 5),
        (")", 5, 6),
        ("{", 7, 8),
        ("return", 11, 17),
        ("1", 18, 19),
        (";", 19, 20),
        ("}", 21, 22),
    ];
    assert_eq!(tokens.len(), expected.len());
    for index in 0..expected.len() {
        let (text, start, end) = expected[index];
        assert_eq!(tokens[index].text(source), text);
        assert_eq!(tokens[index].span, Span::new(start, end));
    }
    assert_eq!(tokens[5].span.start_position(source), SourcePosition::new(11, 2, 3));
    assert_eq!(tokens[5].span.end_position(source), SourcePosition::new(17, 2, 9));
    assert_eq!(tokens[8].span.start_position(source), SourcePosition::new(21, 3, 1));
    assert_spans_well_formed(source, &tokens);
}

#[test]
fn span_methods() {
    let span = Span::new(2, 5);
    assert_eq!(span.len(), 3);
    assert!(!span.is_empty());
    assert!(span.contains(2));
    assert!(span.contains(4));
    assert!(!span.contains(5));
    assert!(!span.contains(1));
    assert_eq!(span.text("abcdef"), "cde");
    assert_eq!(span.text("ab"), ""); // out of range
    assert_eq!(Span::new(5, 2).len(), 0);
    assert!(Span::new(5, 2).is_empty());
    assert_eq!(Span::new(5, 2).text("abcdef"), "");
    assert_eq!(Span::new(2, 5).merge(&Span::new(4, 8)), Span::new(2, 8));
    assert_eq!(Span::new(2, 5).merge(&Span::new(0, 3)), Span::new(0, 5));
    assert_eq!(Span::default(), Span::new(0, 0));
    assert_eq!(Span::new(2, 5).start_position("ab\ncdef"), SourcePosition::new(2, 1, 3));
    assert_eq!(Span::new(2, 5).end_position("ab\ncdef"), SourcePosition::new(5, 2, 3));
}

#[test]
fn position_at_handles_all_line_breaks() {
    let source = "a\nb\r\nc\rd\u{2028}e\u{0085}f\u{000B}g\u{000C}h";
    // offsets: a=0, \n=1, b=2, \r=3, \n=4, c=5, \r=6, d=7, LS=8..11, e=11,
    // NEL=12..14, f=14, VT=15, g=16, FF=17, h=18.
    expect_position(source, 0, 1, 1);
    expect_position(source, 2, 2, 1);
    expect_position(source, 5, 3, 1);
    expect_position(source, 7, 4, 1);
    expect_position(source, 11, 5, 1);
    expect_position(source, 14, 6, 1);
    expect_position(source, 16, 7, 1);
    expect_position(source, 18, 8, 1);
    expect_position(source, source.len(), 8, 2);
    // Mid-line columns.
    expect_position(source, 1, 1, 2); // at the LF
    expect_position(source, 3, 2, 2); // at the CR of CRLF (before the break)
    expect_position(source, 4, 2, 2); // at the LF of CRLF (still inside the break)
    expect_position(source, 6, 3, 2);
    // Out-of-range offsets clamp to the end (the reported offset is clamped).
    assert_eq!(
        position_at(source, 9999),
        SourcePosition::new(source.len(), 8, 2)
    );
}

#[test]
fn position_at_counts_unicode_scalar_columns() {
    let source = "let α = 1;";
    // bytes: l0 e1 t2 space3 α4-5 space6 =7 space8 1=9 ;=10
    expect_position(source, 4, 1, 5); // α starts at column 5
    expect_position(source, 6, 1, 6); // after α
    expect_position(source, 7, 1, 7); // the '=' token
    let tokens = lex_ok(source);
    assert_eq!(tokens[2].text(source), "=");
    assert_eq!(tokens[2].span.start_position(source), SourcePosition::new(7, 1, 7));
    // A combining mark is its own scalar column.
    let combining = "a\u{0301}b";
    expect_position(combining, combining.len(), 1, 4);
    // Empty source.
    assert_eq!(position_at("", 0), SourcePosition::new(0, 1, 1));
    assert_eq!(SourcePosition::new(3, 2, 4).offset, 3);
}

#[test]
fn lex_error_position_is_available() {
    let source = "var x;\n  $;";
    let error = expect_lex_error(source);
    assert_eq!(error.kind, LexErrorKind::InvalidCharacter('$'));
    assert_eq!(error.span, Span::new(9, 10));
    assert_eq!(error.position(source), SourcePosition::new(9, 2, 3));
    assert_eq!(error.message(), "invalid character");
}

// ---------------------------------------------------------------------------
// Invalid characters
// ---------------------------------------------------------------------------

#[test]
fn invalid_characters_have_spans() {
    let error = expect_lex_error("$");
    assert_eq!(error.kind, LexErrorKind::InvalidCharacter('$'));
    assert_eq!(error.span, Span::new(0, 1));

    let error = expect_lex_error("var x = 1; ?");
    assert_eq!(error.kind, LexErrorKind::InvalidCharacter('?'));
    assert_eq!(error.span, Span::new(11, 12));
    assert_eq!(error.span.text("var x = 1; ?"), "?");

    let error = expect_lex_error("a # b");
    assert_eq!(error.kind, LexErrorKind::InvalidCharacter('#'));
    assert_eq!(error.span, Span::new(2, 3));

    for (source, ch) in [
        ("`", '`'),
        ("\\", '\\'),
        ("'", '\''),
        ("$", '$'),
        ("?", '?'),
        ("#", '#'),
        ("\u{00A0}", '\u{00A0}'), // NBSP is not WGSL blankspace
        ("\u{200B}", '\u{200B}'), // zero width space
        ("\u{FEFF}x", '\u{FEFF}'), // BOM
    ] {
        let error = expect_lex_error(source);
        match error.kind {
            LexErrorKind::InvalidCharacter(found) => assert_eq!(found, ch, "for {:?}", source),
            other => panic!("expected invalid character for {:?}, got {:?}", source, other),
        }
    }

    // A multi-byte invalid scalar has a span covering all of its UTF-8 bytes.
    let error = expect_lex_error("a😀b");
    assert_eq!(error.kind, LexErrorKind::InvalidCharacter('😀'));
    assert_eq!(error.span, Span::new(1, 5));
    assert_eq!(error.span.text("a😀b"), "😀");

    let mut lexer = Lexer::new("a😀b");
    let first = lexer.next_token().unwrap().unwrap();
    assert_eq!(first.kind, id("a"));
    let error = lexer.next_token().unwrap_err();
    assert_eq!(error.kind, LexErrorKind::InvalidCharacter('😀'));
    assert_eq!(error.span, Span::new(1, 5));
}

#[test]
fn lexer_errors_are_sticky() {
    let mut lexer = Lexer::new("1e");
    let error = lexer.next_token().unwrap_err();
    assert_eq!(error.kind, LexErrorKind::InvalidNumber(NumberError::Invalid));
    assert_eq!(lexer.next_token().unwrap_err(), error);
    assert_eq!(lexer.next_token().unwrap_err(), error);
    assert_eq!(lexer.tokenize().unwrap_err(), error);
}

#[test]
fn lexer_returns_tokens_before_an_error() {
    let source = "var x = $;";
    let mut lexer = Lexer::new(source);
    assert_eq!(lexer.next_token().unwrap().unwrap().kind, kw(Keyword::Var));
    assert_eq!(lexer.next_token().unwrap().unwrap().kind, id("x"));
    assert_eq!(lexer.next_token().unwrap().unwrap().kind, punct(Punct::Equal));
    let error = lexer.next_token().unwrap_err();
    assert_eq!(error.kind, LexErrorKind::InvalidCharacter('$'));
    assert_eq!(error.span, Span::new(8, 9));
    // `lex` returns only the error, not the prefix tokens.
    assert!(lex(source).is_err());
}

// ---------------------------------------------------------------------------
// Numeric literals: integers
// ---------------------------------------------------------------------------

#[test]
fn decimal_integer_literals() {
    let cases: &[(&str, Number)] = &[
        ("0", Number::AbstractInt(0)),
        ("1", Number::AbstractInt(1)),
        ("123", Number::AbstractInt(123)),
        ("0i", Number::I32(0)),
        ("1i", Number::I32(1)),
        ("1u", Number::U32(1)),
        ("2147483647i", Number::I32(i32::MAX)),
        ("4294967295u", Number::U32(u32::MAX)),
        ("0li", Number::I64(0)),
        ("1li", Number::I64(1)),
        ("9223372036854775807li", Number::I64(i64::MAX)),
        ("0lu", Number::U64(0)),
        ("18446744073709551615lu", Number::U64(u64::MAX)),
        ("9223372036854775807", Number::AbstractInt(i64::MAX)),
    ];
    for &(source, expected) in cases {
        assert_eq!(only_number(source), expected, "literal {:?}", source);
        assert_eq!(parse_number(source), Ok(expected), "parse_number {:?}", source);
        assert_eq!(
            only_token(source).text(source),
            source,
            "spelling {:?}",
            source
        );
        assert_eq!(only_kind(source), num(expected));
    }
    // No leading signs: `-1` is unary minus plus a literal.
    expect_lexemes("-1", "- 1");
    assert_eq!(lex_ok("-1")[1].kind, num(Number::AbstractInt(1)));
}

#[test]
fn hexadecimal_integer_literals() {
    let cases: &[(&str, Number)] = &[
        ("0x0", Number::AbstractInt(0)),
        ("0x123", Number::AbstractInt(0x123)),
        ("0X123u", Number::U32(0x123)),
        ("0x3f", Number::AbstractInt(0x3f)),
        ("0xDEADBEEF", Number::AbstractInt(0xDEADBEEF)),
        ("0x0i", Number::I32(0)),
        ("0x7FFFFFFFi", Number::I32(i32::MAX)),
        ("0xFFFFFFFFu", Number::U32(u32::MAX)),
        ("0x7fffffffffffffff", Number::AbstractInt(i64::MAX)),
        ("0x0li", Number::I64(0)),
        ("0x7FFFFFFFFFFFFFFFli", Number::I64(i64::MAX)),
        ("0xFFFFFFFFFFFFFFFFlu", Number::U64(u64::MAX)),
        ("0XfF", Number::AbstractInt(255)),
    ];
    for &(source, expected) in cases {
        assert_eq!(only_number(source), expected, "literal {:?}", source);
        assert_eq!(parse_number(source), Ok(expected), "parse_number {:?}", source);
    }
    // A trailing hex letter is part of the digits, not an `f`/`h` suffix.
    assert_eq!(only_number("0x1f"), Number::AbstractInt(31));
    assert_eq!(lex_ok("0x1h")[0].number(), Some(Number::AbstractInt(1)));
    expect_lexemes("0x1h", "0x1 h");
}

#[test]
fn integer_literals_not_representable() {
    for source in [
        "2147483648i",
        "4294967296u",
        "9223372036854775808",
        "9223372036854775808li",
        "18446744073709551616lu",
        "0x80000000i",
        "0x100000000u",
        "0x8000000000000000",
        "0x10000000000000000",
        "0xFFFFFFFFFFFFFFFFli",
    ] {
        expect_not_representable(source);
        assert_eq!(
            parse_number(source),
            Err(NumberError::NotRepresentable),
            "parse_number {:?}",
            source
        );
    }
}

// ---------------------------------------------------------------------------
// Numeric literals: decimal floats
// ---------------------------------------------------------------------------

#[test]
fn decimal_float_literals() {
    let cases: &[(&str, Number)] = &[
        ("0.", Number::AbstractFloat(0.0)),
        ("01.", Number::AbstractFloat(1.0)),
        (".01", Number::AbstractFloat(0.01)),
        ("12.34", Number::AbstractFloat(12.34)),
        (".5", Number::AbstractFloat(0.5)),
        ("1e-3", Number::AbstractFloat(0.001)),
        ("1E+3", Number::AbstractFloat(1000.0)),
        ("1e3", Number::AbstractFloat(1000.0)),
        ("1.5f", Number::F32(1.5)),
        ("0.e+4f", Number::F32(0.0)),
        ("01.5f", Number::F32(1.5)),
        (".25f", Number::F32(0.25)),
        ("10f", Number::F32(10.0)),
        ("1e2f", Number::F32(100.0)),
        ("1.5h", Number::F16(F16::from_f32(1.5))),
        ("0h", Number::F16(F16::from_f32(0.0))),
        ("1e2h", Number::F16(F16::from_f32(100.0))),
        ("1.5lf", Number::F64(1.5)),
        ("10lf", Number::F64(10.0)),
        ("625e-4lf", Number::F64(0.0625)),
        ("0.0625lf", Number::F64(0.0625)),
        ("1e3lf", Number::F64(1000.0)),
    ];
    for &(source, expected) in cases {
        assert_eq!(only_number(source), expected, "literal {:?}", source);
        assert_eq!(parse_number(source), Ok(expected), "parse_number {:?}", source);
    }
    // A float can start with `.` immediately after an operator.
    expect_lexemes("x=.5", "x = .5");
    assert_eq!(lex_ok("x=.5")[2].kind, num(Number::AbstractFloat(0.5)));
}

#[test]
fn decimal_f32_boundaries() {
    // 1e-45 rounds to the smallest positive f32 subnormal (2^-149).
    assert_eq!(f32_bits("1e-45f"), 1);
    assert_eq!(f32_bits("1.1754942e-38f"), 0x007F_FFFF);
    assert_eq!(f32_bits("1.17549435e-38f"), 0x0080_0000);
    assert_eq!(f32_bits("0.99999994f"), 0x3F7F_FFFF);
    assert_eq!(f32_bits("1.0000001f"), 0x3F80_0001);
    assert_eq!(f32_bits("3.40282347e+38f"), f32::MAX.to_bits());
    expect_not_representable("3.40282367e+38f");
    expect_not_representable("1e39f");
    expect_not_representable("1e400");
    // Decimal underflow to zero is not an error in WGSL/naga.
    assert_eq!(only_number("1e-50f"), Number::F32(0.0));
    assert_eq!(only_number("1e-400"), Number::AbstractFloat(0.0));
    assert_eq!(only_number("1e-400lf"), Number::F64(0.0));
}

#[test]
fn decimal_f16_boundaries() {
    assert_eq!(f16_bits("65504h"), 0x7BFF);
    assert_eq!(f16_bits("65519h"), 0x7BFF);
    expect_not_representable("65520h");
    expect_not_representable("65536h");
    expect_not_representable("1e10h");
    // Minimum normal, minimum subnormal, half of it (ties to even -> zero).
    assert_eq!(f16_bits("0.00006103515625h"), 0x0400); // 2^-14
    assert_eq!(f16_bits("0.000000059604645h"), 0x0001); // ~2^-24
    assert_eq!(f16_bits("1e-8h"), 0x0000);
    assert_eq!(f16_bits("6e-8h"), 0x0001);
    assert_eq!(f16_bits("1h"), 0x3C00);
    assert_eq!(f16_bits("2h"), 0x4000);
    assert_eq!(f16_bits("0.5h"), 0x3800);
    assert_eq!(f16_bits("100h"), 0x5640);
}

#[test]
fn decimal_f64_literals() {
    assert_eq!(only_number("0.1lf"), Number::F64(0.1));
    assert_eq!(only_number("0.1"), Number::AbstractFloat(0.1));
    assert_eq!(only_number("0.1f"), Number::F32(0.1));
    expect_not_representable("1.8e308lf");
    assert_eq!(only_number("1.7976931348623157e308lf"), Number::F64(f64::MAX));
}

// ---------------------------------------------------------------------------
// Numeric literals: hex floats
// ---------------------------------------------------------------------------

#[test]
fn hex_float_literals() {
    let cases: &[(&str, Number)] = &[
        ("0xa.fp+2", Number::AbstractFloat(43.75)),
        ("0X.3", Number::AbstractFloat(0.1875)),
        ("0X1.fp-4", Number::AbstractFloat(0.12109375)),
        ("0x1.2p4", Number::AbstractFloat(18.0)),
        ("0x.8p1", Number::AbstractFloat(1.0)),
        ("0x3.p2", Number::AbstractFloat(12.0)),
        ("0x1P+4f", Number::F32(16.0)),
        ("0x1.2p4f", Number::F32(18.0)),
        ("0x3.2p+2h", Number::F16(F16::from_f32(12.5))),
        ("0x3p+2h", Number::F16(F16::from_f32(12.0))),
        ("0x1.2p4lf", Number::F64(18.0)),
        ("0x1p8lf", Number::F64(256.0)),
        ("0x1.0000000000001p0lf", Number::F64(1.0 + 2f64.powi(-52))),
    ];
    for &(source, expected) in cases {
        assert_eq!(only_number(source), expected, "literal {:?}", source);
        assert_eq!(parse_number(source), Ok(expected), "parse_number {:?}", source);
        assert_eq!(only_token(source).text(source), source);
    }
}

#[test]
fn hex_float_f32_boundaries() {
    assert_eq!(f32_bits("0x1p-149f"), 1);
    assert_eq!(f32_bits("0x7FFFFFp-149f"), 0x007F_FFFF);
    assert_eq!(f32_bits("0x1p-126f"), 0x0080_0000);
    assert_eq!(f32_bits("0xFFFFFFp-24f"), 0x3F7F_FFFF);
    assert_eq!(f32_bits("0x800001p-23f"), 0x3F80_0001);
    assert_eq!(f32_bits("0xFFFFFFp+104f"), f32::MAX.to_bits());
    expect_not_representable("0x1p128f");
    // Not exactly representable in f32 (needs 24 fraction bits).
    expect_not_representable("0x1.000001p0f");
    // ... but the same value is exact in f64 (and as an abstract float).
    assert_eq!(
        only_number("0x1.000001p0lf"),
        Number::F64(1.0 + 2f64.powi(-24))
    );
    assert_eq!(
        only_number("0x1.000001p0"),
        Number::AbstractFloat(1.0 + 2f64.powi(-24))
    );
}

#[test]
fn hex_float_f16_boundaries() {
    // Minimum subnormal and minimum normal binary16 values.
    assert_eq!(f16_bits("0x1p-24h"), 0x0001);
    assert_eq!(f16_bits("0x2p-24h"), 0x0002);
    assert_eq!(f16_bits("0x1p-14h"), 0x0400);
    assert_eq!(f16_bits("0x1.ffcp+15h"), 0x7BFF);
    // Inexact hex floats are errors, even for subnormals.
    expect_not_representable("0x1p-25h");
    expect_not_representable("0x1.8p-24h");
    expect_not_representable("0x1p16h");
    expect_not_representable("0x1.001p0h");
    // 0x3.2p+2 = 12.5 is exact in f16 (naga's pin TODO returns an error
    // here; this port implements the f16 conversion as WGSL requires).
    assert_eq!(f16_bits("0x3.2p+2h"), 0x4A40);
    assert_eq!(f16_bits("0x3p+2h"), 0x4A00);
}

#[test]
fn hex_float_f64_and_abstract_boundaries() {
    assert_eq!(
        only_number("0x1.fffffffffffffp+1023"),
        Number::AbstractFloat(f64::MAX)
    );
    assert_eq!(
        only_number("0x1.fffffffffffffp+1023lf"),
        Number::F64(f64::MAX)
    );
    assert_eq!(only_number("0x1p-1074"), Number::AbstractFloat(f64::from_bits(1)));
    assert_eq!(
        only_number("0x1p-1074lf"),
        Number::F64(f64::from_bits(1))
    );
    expect_not_representable("0x1p1024");
    expect_not_representable("0x1p1024lf");
    expect_not_representable("0x1p-1075");
    // 1 + 2^-53 needs 54 bits: inexact for f64.
    expect_not_representable("0x1.00000000000008p0lf");
}

#[test]
fn hex_float_overflow_and_large_exponents() {
    // 33 hex digits exceed a u128 accumulator. Here all dropped digits are
    // zero, so the value is the exact power of two 2^128 (naga's pin silently
    // wraps this to 0.0; this port shifts the exponent instead).
    let two_to_128 = "0x1".to_string() + &"0".repeat(32) + "p0";
    assert_eq!(
        only_number(&two_to_128),
        Number::AbstractFloat(f64::from_bits(0x47F0_0000_0000_0000))
    );
    assert_eq!(
        only_number(&two_to_128),
        Number::AbstractFloat(2f64.powi(128))
    );
    // A long zero-padded fraction is exactly 1.0 despite exceeding u128.
    let padded = "0x1.".to_string() + &"0".repeat(40) + "p0";
    assert_eq!(only_number(&padded), Number::AbstractFloat(1.0));
    // A 33-digit all-ones significand needs more bits than any format has.
    let all_ones = "0x".to_string() + &"f".repeat(33);
    expect_not_representable(&all_ones);
    // 2^128 + 1 is not exactly representable in f64 (needs 129 bits).
    let plus_one = "0x1".to_string() + &"0".repeat(32) + "1p0";
    expect_not_representable(&plus_one);
    // Exponent accumulation still overflows cleanly.
    expect_not_representable("0x1p999999999999999999");
    expect_not_representable("0x1p-999999999999999999");
    // An all-zero significand ignores an arbitrarily large exponent, like naga.
    assert_eq!(only_number("0x0p999999999999999999"), Number::AbstractFloat(0.0));
    assert_eq!(only_number("0x0.0p999999999999999999"), Number::AbstractFloat(0.0));
    assert_eq!(only_number("0x0.0p-999999999999999999"), Number::AbstractFloat(0.0));
}

// ---------------------------------------------------------------------------
// Invalid numeric literals
// ---------------------------------------------------------------------------

#[test]
fn malformed_numbers_are_lex_errors_with_full_spans() {
    // `0x.p1`: like naga, the malformed prefix `0x.` is reported and `p1`
    // would remain unscanned (the lexer aborts at the error).
    let error = expect_lex_error("0x.p1");
    assert_eq!(error.kind, LexErrorKind::InvalidNumber(NumberError::Invalid));
    assert_eq!(error.span.text("0x.p1"), "0x.");

    // `0xg`: `0x` has no hex digits; the `g` is not part of the bad prefix.
    let error = expect_lex_error("0xg");
    assert_eq!(error.kind, LexErrorKind::InvalidNumber(NumberError::Invalid));
    assert_eq!(error.span.text("0xg"), "0x");

    // Missing exponent digits: only the malformed exponent prefix is consumed,
    // matching naga's remaining input (`q`, `i` and `u` are left over there).
    for (source, bad_prefix) in [
        ("0x1p+q", "0x1p+"),
        ("00i", "00"),
        ("00u", "00"),
    ] {
        let error = expect_lex_error(source);
        assert_eq!(error.kind, LexErrorKind::InvalidNumber(NumberError::Invalid));
        assert_eq!(error.span.text(source), bad_prefix, "source {:?}", source);
    }

    let invalid = [
        "0x",
        "0X",
        "0x.",
        "0x1.p",
        "0x1.p+",
        "0x1p",
        "0x1p+",
        "0x1p-",
        "0x1.2p",
        "0x1.2p+",
        "0x1.2p-",
        "1e",
        "1e+",
        "1e-",
        "1.2e",
        "1.e",
        ".5e",
        ".5e+",
        "00",
        "00.5e",
    ];
    for source in invalid {
        expect_invalid_number(source, NumberError::Invalid);
        assert_eq!(
            parse_number(source),
            Err(NumberError::Invalid),
            "parse_number {:?}",
            source
        );
    }
}

#[test]
fn invalid_number_span_excludes_surrounding_tokens() {
    let source = "var x = 1e;";
    let error = expect_lex_error(source);
    assert_eq!(error.kind, LexErrorKind::InvalidNumber(NumberError::Invalid));
    assert_eq!(error.span, Span::new(8, 10));
    assert_eq!(error.span.text(source), "1e");

    let source = "let a = 0xZZ;";
    let error = expect_lex_error(source);
    assert_eq!(error.kind, LexErrorKind::InvalidNumber(NumberError::Invalid));
    assert_eq!(error.span, Span::new(8, 10));
    assert_eq!(error.span.text(source), "0x");

    let source = "  2147483648i";
    let error = expect_lex_error(source);
    assert_eq!(
        error.kind,
        LexErrorKind::InvalidNumber(NumberError::NotRepresentable)
    );
    assert_eq!(error.span.text(source), "2147483648i");

    let mut lexer = Lexer::new("x = 00");
    assert_eq!(lexer.next_token().unwrap().unwrap().kind, id("x"));
    assert_eq!(lexer.next_token().unwrap().unwrap().kind, punct(Punct::Equal));
    let error = lexer.next_token().unwrap_err();
    assert_eq!(error.kind, LexErrorKind::InvalidNumber(NumberError::Invalid));
    assert_eq!(error.span, Span::new(4, 6));
}

#[test]
fn things_that_look_almost_like_numbers_but_are_not() {
    // `10l`: a lone `l` is not a suffix.
    expect_lexemes("10l", "10 l");
    assert_eq!(lex_ok("10l")[0].kind, num(Number::AbstractInt(10)));
    assert_eq!(lex_ok("10l")[1].kind, id("l"));
    expect_lexemes("10L", "10 L");
    // A suffix doesn't swallow following digits.
    expect_lexemes("1f32", "1f 32");
    assert_eq!(lex_ok("1f32")[0].kind, num(Number::F32(1.0)));
    assert_eq!(lex_ok("1f32")[1].kind, num(Number::AbstractInt(32)));
    expect_lexemes("1u32", "1u 32");
    assert_eq!(lex_ok("1u32")[0].kind, num(Number::U32(1)));
    // Hex float/int suffixes.
    expect_lexemes("1e2l", "1e2 l");
    expect_lexemes("0x1p2u", "0x1p2 u");
    assert_eq!(lex_ok("0x1p2u")[0].kind, num(Number::AbstractFloat(4.0)));
    // `0x1.2e3` is a hex float: `e` is a hex digit, not a decimal exponent.
    // 0x1.2e3 = 1 + 0x2e3 / 0x1000 = 1 + 739 / 4096 = 1.180419921875.
    assert_eq!(only_kind("0x1.2e3"), num(Number::AbstractFloat(1.180419921875)));
    // `0x1e+2` is hex int `0x1e` + `+` + 2 (hex needs `p` for exponents).
    expect_lexemes("0x1e+2", "0x1e + 2");
    // `0x1.2.3` splits after the hex float; `.3` is a decimal float.
    expect_lexemes("0x1.2.3", "0x1.2 .3");
    // `1_000` has no digit separators in WGSL.
    expect_lexemes("1_000", "1 _000");
    // `NaN`, `inf` are identifiers, not literals.
    assert_eq!(only_kind("NaN"), id("NaN"));
    assert_eq!(only_kind("inf"), id("inf"));
}

#[test]
fn parse_number_requires_the_whole_literal() {
    for bad in [
        "",
        " ",
        " 1",
        "1 ",
        "+1",
        "-1",
        "1abc",
        "1.0.0",
        "0x",
        "00",
        "NaN",
        "inf",
        "1f ",
        "0x1g",
        ".",
    ] {
        assert_eq!(parse_number(bad), Err(NumberError::Invalid), "parse_number {:?}", bad);
    }
    // `parse_number` agrees with single-token lexing for valid literals.
    for good in [
        "0",
        "1i",
        "1u",
        "0x2a",
        "1.5",
        "1.5f",
        "1.5h",
        "1.5lf",
        "1e-3",
        "0x1.8p1",
        "0x1p-149f",
    ] {
        let tokens = lex_ok(good);
        assert_eq!(tokens.len(), 1, "valid literal {:?}", good);
        assert_eq!(parse_number(good), Ok(tokens[0].number().unwrap()));
    }
}

#[test]
fn int_and_float_literal_helpers() {
    assert_eq!(parse_int_literal("1"), Ok(Number::AbstractInt(1)));
    assert_eq!(parse_int_literal("1i"), Ok(Number::I32(1)));
    assert_eq!(parse_int_literal("0x10u"), Ok(Number::U32(16)));
    assert_eq!(parse_int_literal("1li"), Ok(Number::I64(1)));
    assert_eq!(parse_int_literal("1lu"), Ok(Number::U64(1)));
    assert_eq!(parse_int_literal("1.0"), Err(NumberError::Invalid));
    assert_eq!(parse_int_literal("1f"), Err(NumberError::Invalid));
    assert_eq!(parse_int_literal("1h"), Err(NumberError::Invalid));
    assert_eq!(parse_int_literal("0x1p0"), Err(NumberError::Invalid));

    assert_eq!(parse_float_literal("1.0"), Ok(Number::AbstractFloat(1.0)));
    assert_eq!(parse_float_literal("1f"), Ok(Number::F32(1.0)));
    assert_eq!(parse_float_literal("1h"), Ok(Number::F16(F16::from_f32(1.0))));
    assert_eq!(parse_float_literal("1lf"), Ok(Number::F64(1.0)));
    assert_eq!(parse_float_literal("1e3"), Ok(Number::AbstractFloat(1000.0)));
    assert_eq!(parse_float_literal("0x1p0"), Ok(Number::AbstractFloat(1.0)));
    assert_eq!(parse_float_literal("1"), Err(NumberError::Invalid));
    assert_eq!(parse_float_literal("1i"), Err(NumberError::Invalid));
    assert_eq!(parse_float_literal("0x10u"), Err(NumberError::Invalid));
}

#[test]
fn number_helper_methods() {
    assert!(Number::AbstractInt(1).is_int());
    assert!(Number::I32(1).is_int());
    assert!(Number::U32(1).is_int());
    assert!(Number::I64(1).is_int());
    assert!(Number::U64(1).is_int());
    assert!(!Number::I32(1).is_float());
    assert!(Number::AbstractFloat(1.0).is_float());
    assert!(Number::F16(F16::from_f32(1.0)).is_float());
    assert!(Number::F32(1.0).is_float());
    assert!(Number::F64(1.0).is_float());
    assert!(Number::AbstractInt(1).is_abstract());
    assert!(Number::AbstractFloat(1.0).is_abstract());
    assert!(!Number::I32(1).is_abstract());
    assert_eq!(Number::AbstractInt(3).as_f64(), Some(3.0));
    assert_eq!(Number::I32(-2).as_f64(), Some(-2.0));
    assert_eq!(Number::U32(2).as_f64(), Some(2.0));
    assert_eq!(Number::F32(0.5).as_f64(), Some(0.5));
    assert_eq!(Number::F64(0.25).as_f64(), Some(0.25));
    assert_eq!(Number::F16(F16::from_f32(1.5)).as_f64(), Some(1.5));

    assert_eq!(Number::AbstractInt(1).required_extension(), None);
    assert_eq!(Number::I32(1).required_extension(), None);
    assert_eq!(Number::F32(1.0).required_extension(), None);
    assert_eq!(
        Number::F16(F16::from_f32(1.0)).required_extension(),
        Some(NumberExtension::F16)
    );
    assert_eq!(Number::F64(1.0).required_extension(), Some(NumberExtension::F64));
    assert_eq!(Number::I64(1).required_extension(), Some(NumberExtension::Int64));
    assert_eq!(Number::U64(1).required_extension(), Some(NumberExtension::Int64));

    assert_eq!(NumberError::Invalid.message(), "invalid numeric literal");
    assert_eq!(
        NumberError::NotRepresentable.message(),
        "numeric literal is not representable"
    );
}

// ---------------------------------------------------------------------------
// F16 conversions
// ---------------------------------------------------------------------------

#[test]
fn f16_bits_and_basic_conversions() {
    assert_eq!(F16::from_bits(0x3C00).to_bits(), 0x3C00);
    assert_eq!(F16::from_bits(0x3C00).to_f32(), 1.0);
    assert_eq!(F16::from_f32(1.0).to_bits(), 0x3C00);
    assert_eq!(F16::from_f32(2.0).to_bits(), 0x4000);
    assert_eq!(F16::from_f32(0.5).to_bits(), 0x3800);
    assert_eq!(F16::from_f32(-1.0).to_bits(), 0xBC00);
    assert_eq!(F16::from_f32(0.0).to_bits(), 0x0000);
    assert_eq!(F16::from_f32(-0.0).to_bits(), 0x8000);
    assert!(F16::from_bits(0x8000).is_zero());
    assert!(F16::from_bits(0x8000).is_sign_negative());
    assert_eq!(F16::from_f32(65504.0).to_bits(), 0x7BFF);
    assert_eq!(F16::from_f32(65504.0).to_f32(), 65504.0);
    assert_eq!(F16::from_f32(1.0).to_f64(), 1.0);
    assert_eq!(F16::from_bits(0x3C00).to_bits(), 0x3C00);
}

#[test]
fn f16_rounds_to_nearest_ties_to_even() {
    // Halfway between 1.0 (0x3C00) and 1 + 2^-10 (0x3C01): ties to even.
    assert_eq!(F16::from_f32(1.0 + 2f32.powi(-11)).to_bits(), 0x3C00);
    // Halfway between 0x3C01 and 0x3C02: ties to even (0x3C02).
    assert_eq!(
        F16::from_f32(1.0 + 2f32.powi(-10) + 2f32.powi(-11)).to_bits(),
        0x3C02
    );
    // Just above a tie rounds up; just below rounds down.
    assert_eq!(F16::from_f32(65519.0).to_bits(), 0x7BFF);
    // 65520 is the tie between 65504 (odd mantissa) and 2^16: rounds to inf.
    assert_eq!(F16::from_f32(65520.0).to_bits(), 0x7C00);
    assert!(F16::from_f32(65520.0).is_infinite());
    // Smallest subnormal and the tie at half of it (2^-25 -> zero, even).
    assert_eq!(F16::from_f32(2f32.powi(-24)).to_bits(), 0x0001);
    assert_eq!(F16::from_f32(2f32.powi(-25)).to_bits(), 0x0000);
    assert_eq!(F16::from_f32(3.0 * 2f32.powi(-26)).to_bits(), 0x0001);
    // Rounding up from the largest subnormal to the smallest normal.
    assert_eq!(F16::from_f32(0.00006103515625 * 0.9999999).to_bits(), 0x0400);
    assert_eq!(F16::from_bits(0x03FF).to_f32(), 6.097555e-5);
}

#[test]
fn f16_special_values_and_roundtrip() {
    assert_eq!(F16::from_f32(f32::INFINITY).to_bits(), 0x7C00);
    assert_eq!(F16::from_f32(f32::NEG_INFINITY).to_bits(), 0xFC00);
    assert!(F16::from_bits(0x7C00).is_infinite());
    assert!(!F16::from_bits(0x7C00).is_finite());
    assert_eq!(F16::from_bits(0x7C00).to_f32(), f32::INFINITY);
    assert_eq!(F16::from_bits(0xFC00).to_f32(), f32::NEG_INFINITY);
    assert!(F16::from_f32(f32::NAN).is_nan());
    assert!(!F16::from_f32(f32::NAN).is_finite());
    assert!(F16::from_bits(0x7E00).is_nan());
    assert!(F16::from_bits(0x7E00).to_f32().is_nan());
    assert!(F16::from_f64(f64::NAN).is_nan());
    assert!(F16::from_f64(f64::INFINITY).is_infinite());
    assert_eq!(F16::from_f64(-1.5).to_bits(), F16::from_f32(-1.5).to_bits());

    // Every non-NaN binary16 value round-trips through f32 exactly.
    let mut bits: u32 = 0;
    while bits < 0x10000 {
        let value = F16::from_bits(bits as u16);
        if !value.is_nan() {
            let roundtrip = F16::from_f32(value.to_f32());
            assert_eq!(roundtrip.to_bits(), bits as u16, "roundtrip of 0x{:04x}", bits);
        }
        bits += 1;
    }
}

// ---------------------------------------------------------------------------
// Template list discovery
// ---------------------------------------------------------------------------

#[test]
fn template_discovery_nested_generic_types() {
    let source = "array<vec4<f32>>";
    let tokens = lex_ok(source);
    let expected = [
        id("array"),
        punct(Punct::TemplateArgsStart),
        id("vec4"),
        punct(Punct::TemplateArgsStart),
        id("f32"),
        punct(Punct::TemplateArgsEnd),
        punct(Punct::TemplateArgsEnd),
    ];
    assert_eq!(tokens.len(), expected.len());
    for index in 0..expected.len() {
        assert_eq!(tokens[index].kind, expected[index], "token {}", index);
    }
    assert_eq!(lexemes(source), vec!["array", "<", "vec4", "<", "f32", ">", ">"]);
    // The template-end spans are single `>` characters, not one `>>` span.
    assert_eq!(tokens[5].span, Span::new(source.len() - 2, source.len() - 1));
    assert_eq!(tokens[6].span, Span::new(source.len() - 1, source.len()));

    // With arguments after the nested type.
    let source = "array<vec4<f32>, 4>";
    let tokens = lex_ok(source);
    assert_eq!(tokens[5].kind, punct(Punct::TemplateArgsEnd));
    assert_eq!(tokens[6].kind, punct(Punct::Comma));
    assert_eq!(tokens[7].kind, num(Number::AbstractInt(4)));
    assert_eq!(tokens[8].kind, punct(Punct::TemplateArgsEnd));

    // Three nested template ends in a row: `>>>` splits into three tokens.
    let source = "T<A<B<C>>>";
    let tokens = lex_ok(source);
    let kinds: Vec<TokenKind> = tokens.iter().map(|token| token.kind.clone()).collect();
    assert_eq!(
        kinds,
        vec![
            id("T"),
            punct(Punct::TemplateArgsStart),
            id("A"),
            punct(Punct::TemplateArgsStart),
            id("B"),
            punct(Punct::TemplateArgsStart),
            id("C"),
            punct(Punct::TemplateArgsEnd),
            punct(Punct::TemplateArgsEnd),
            punct(Punct::TemplateArgsEnd),
        ]
    );
    assert_eq!(tokens[7].span.start, source.len() - 3);
    assert_eq!(tokens[8].span.start, source.len() - 2);
    assert_eq!(tokens[9].span.start, source.len() - 1);

    // Several declarations at the same depth.
    let source = "array<array<vec4<f32>, 4>, 8>";
    let kinds: Vec<TokenKind> = lex_ok(source).iter().map(|token| token.kind.clone()).collect();
    assert_eq!(
        kinds,
        vec![
            id("array"),
            punct(Punct::TemplateArgsStart),
            id("array"),
            punct(Punct::TemplateArgsStart),
            id("vec4"),
            punct(Punct::TemplateArgsStart),
            id("f32"),
            punct(Punct::TemplateArgsEnd),
            punct(Punct::Comma),
            num(Number::AbstractInt(4)),
            punct(Punct::TemplateArgsEnd),
            punct(Punct::Comma),
            num(Number::AbstractInt(8)),
            punct(Punct::TemplateArgsEnd),
        ]
    );
}

#[test]
fn template_discovery_distinguishes_comparisons() {
    // Comparisons are not template lists: a terminator closes the candidate.
    let source = "let x = a < b;";
    let tokens = lex_ok(source);
    assert_eq!(tokens[3].kind, id("a"));
    assert_eq!(tokens[4].kind, punct(Punct::LessThan));
    assert_eq!(tokens[5].kind, id("b"));
    assert_eq!(tokens[6].kind, punct(Punct::Semicolon));

    assert_eq!(
        lex_ok("if (a < b) { }")[3].kind,
        punct(Punct::LessThan)
    );
    assert_eq!(
        lex_ok("for (var i = 0; i < n; i++) { }")[8].kind,
        punct(Punct::LessThan)
    );
    assert_eq!(lex_ok("f(a < b)")[3].kind, punct(Punct::LessThan));
    assert_eq!(lex_ok("xs[i < n]")[3].kind, punct(Punct::LessThan));
    assert_eq!(lex_ok("a < b && c > d")[1].kind, punct(Punct::LessThan));
    assert_eq!(lex_ok("a < b && c > d")[5].kind, punct(Punct::GreaterThan));
    assert_eq!(lex_ok("a < b || c > d")[1].kind, punct(Punct::LessThan));
    assert_eq!(lex_ok("a < b || c > d")[5].kind, punct(Punct::GreaterThan));
    // Comma is allowed in a template list, so `a < b, c > d` resolves as one.
    let comma = lex_ok("a < b, c > d");
    assert_eq!(comma[1].kind, punct(Punct::TemplateArgsStart));
    assert_eq!(comma[3].kind, punct(Punct::Comma));
    assert_eq!(comma[5].kind, punct(Punct::TemplateArgsEnd));
    // A `>` with no matching candidate is a plain comparison.
    assert_eq!(lex_ok("a > b")[1].kind, punct(Punct::GreaterThan));
    // Unclosed at EOF: the `<` remains a comparison.
    let eof = lex_ok("a < b");
    assert_eq!(eof.len(), 3);
    assert_eq!(eof[1].kind, punct(Punct::LessThan));
    // `<=` and `<<` are never template starts.
    assert_eq!(lex_ok("a <= b")[1].kind, punct(Punct::LessThanEqual));
    assert_eq!(lex_ok("a << b")[1].kind, punct(Punct::ShiftLeft));
    // Per WGSL's discovery algorithm, a word, `<`, word, `>` is a template list.
    let discovered = lex_ok("a < b > c");
    assert_eq!(discovered[1].kind, punct(Punct::TemplateArgsStart));
    assert_eq!(discovered[3].kind, punct(Punct::TemplateArgsEnd));
    assert_eq!(discovered[4].kind, id("c"));
}

#[test]
fn template_discovery_splits_shift_and_assignment_tokens() {
    // `foo<bar>=baz`: the `>` closes the template list, then `=` is separate.
    let kinds: Vec<TokenKind> = lex_ok("foo<bar>=baz")
        .iter()
        .map(|token| token.kind.clone())
        .collect();
    assert_eq!(
        kinds,
        vec![
            id("foo"),
            punct(Punct::TemplateArgsStart),
            id("bar"),
            punct(Punct::TemplateArgsEnd),
            punct(Punct::Equal),
            id("baz"),
        ]
    );

    // Two nested closes from a `>>` followed by `=`.
    let kinds: Vec<TokenKind> = lex_ok("T<U<V>>=x")
        .iter()
        .map(|token| token.kind.clone())
        .collect();
    assert_eq!(
        kinds,
        vec![
            id("T"),
            punct(Punct::TemplateArgsStart),
            id("U"),
            punct(Punct::TemplateArgsStart),
            id("V"),
            punct(Punct::TemplateArgsEnd),
            punct(Punct::TemplateArgsEnd),
            punct(Punct::Equal),
            id("x"),
        ]
    );

    // `foo<bar>>=baz`: after the template closes, the remaining `>=` is one token.
    let kinds: Vec<TokenKind> = lex_ok("foo<bar>>=baz")
        .iter()
        .map(|token| token.kind.clone())
        .collect();
    assert_eq!(
        kinds,
        vec![
            id("foo"),
            punct(Punct::TemplateArgsStart),
            id("bar"),
            punct(Punct::TemplateArgsEnd),
            punct(Punct::GreaterThanEqual),
            id("baz"),
        ]
    );

    // ... and `foo<bar>>baz` leaves a single `>` after the template closes.
    let kinds: Vec<TokenKind> = lex_ok("foo<bar>>baz")
        .iter()
        .map(|token| token.kind.clone())
        .collect();
    assert_eq!(
        kinds,
        vec![
            id("foo"),
            punct(Punct::TemplateArgsStart),
            id("bar"),
            punct(Punct::TemplateArgsEnd),
            punct(Punct::GreaterThan),
            id("baz"),
        ]
    );

    // Outside template context, shifts and shift assignments are untouched.
    assert_eq!(lex_ok("a >> b")[1].kind, punct(Punct::ShiftRight));
    assert_eq!(lex_ok("a >>= b")[1].kind, punct(Punct::ShiftRightEqual));
    assert_eq!(lex_ok("a << b")[1].kind, punct(Punct::ShiftLeft));
    assert_eq!(lex_ok("a <<= b")[1].kind, punct(Punct::ShiftLeftEqual));
    assert_eq!(lex_ok("a >= b")[1].kind, punct(Punct::GreaterThanEqual));
}

#[test]
fn template_discovery_handles_brackets_and_resets() {
    // A template list nested in call parentheses still resolves.
    let source = "vec4<f32>(a < b)";
    let tokens = lex_ok(source);
    assert_eq!(tokens[1].kind, punct(Punct::TemplateArgsStart));
    assert_eq!(tokens[3].kind, punct(Punct::TemplateArgsEnd));
    // Inside the parens, `<` is a comparison because `)` pops the candidate.
    let less = tokens
        .iter()
        .position(|token| token.kind == punct(Punct::LessThan))
        .expect("comparison token");
    assert_eq!(tokens[less].text(source), "<");

    // `{`, `;`, `:`, `=` reset pending template candidates.
    assert_eq!(lex_ok("{ a < b }")[2].kind, punct(Punct::LessThan));
    assert_eq!(lex_ok("a < b; c > d")[1].kind, punct(Punct::LessThan));
    assert_eq!(lex_ok("x = a < b")[3].kind, punct(Punct::LessThan));
    assert_eq!(lex_ok("a < b : c > d")[1].kind, punct(Punct::LessThan));

    // Logical operators pop candidates at the current depth.
    let tokens = lex_ok("a < b && c > d");
    assert_eq!(tokens[1].kind, punct(Punct::LessThan));
    assert_eq!(tokens[5].kind, punct(Punct::GreaterThan));

    // The algorithm is per chunk; a comparison after a semicolon is not
    // affected by an earlier template list.
    let tokens = lex_ok("let v = array<vec4<f32>>; if (x < y) { }");
    let less = tokens
        .iter()
        .position(|token| token.kind == punct(Punct::LessThan))
        .expect("comparison token");
    assert_eq!(tokens[less].text("let v = array<vec4<f32>>; if (x < y) { }"), "<");
}

#[test]
fn template_discovery_can_be_disabled() {
    let mut options = LexOptions::default();
    options.template_lists = false;
    let source = "array<vec4<f32>>";
    let tokens = lex_with_options(source, options).unwrap();
    let kinds: Vec<TokenKind> = tokens.iter().map(|token| token.kind.clone()).collect();
    assert_eq!(
        kinds,
        vec![
            id("array"),
            punct(Punct::LessThan),
            id("vec4"),
            punct(Punct::LessThan),
            id("f32"),
            punct(Punct::ShiftRight),
        ]
    );
    let tokens = lex_with_options("foo<bar>=baz", options).unwrap();
    let kinds: Vec<TokenKind> = tokens.iter().map(|token| token.kind.clone()).collect();
    assert_eq!(
        kinds,
        vec![
            id("foo"),
            punct(Punct::LessThan),
            id("bar"),
            punct(Punct::GreaterThanEqual),
            id("baz"),
        ]
    );
    // Raw mode has no template tokens at all: `>>>` is `>>` then `>`.
    assert_eq!(lex_with_options("T<U<V>>>", options).unwrap().len(), 7);
    // And template discovery off does not change normal operators.
    assert_eq!(
        lex_with_options("a >>= b", options).unwrap()[1].kind,
        punct(Punct::ShiftRightEqual)
    );
}

#[test]
fn template_discovery_ignores_trivia_and_comments() {
    let mut options = LexOptions::default();
    options.include_trivia = true;
    let source = "foo /* c */ < bar >";
    let tokens = lex_with_options(source, options).unwrap();
    let kinds: Vec<TokenKind> = tokens.iter().map(|token| token.kind.clone()).collect();
    assert_eq!(
        kinds,
        vec![
            id("foo"),
            TokenKind::Whitespace,
            TokenKind::Comment,
            TokenKind::Whitespace,
            punct(Punct::TemplateArgsStart),
            TokenKind::Whitespace,
            id("bar"),
            TokenKind::Whitespace,
            punct(Punct::TemplateArgsEnd),
        ]
    );
}

// ---------------------------------------------------------------------------
// Sample shaders: token stream snapshots and span checks
// ---------------------------------------------------------------------------

const VERTEX_SHADER: &str = r#"struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
};
@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var out: VertexOutput;
    let angle = f32(vertex_index) * 0.5;
    let pos = vec4<f32>(0.0, 0.0, 0.5, 1.0);
    out.position = pos;
    out.color = vec4<f32>(1.0, 0.5, 0.25, 1.0);
    return out;
}
"#;

const VERTEX_EXPECTED: &str = r#"
struct VertexOutput { @ builtin ( position ) position : vec4 < f32 > , @ location ( 0 ) color : vec4 < f32 > , } ;
@ vertex fn vs_main ( @ builtin ( vertex_index ) vertex_index : u32 ) -> VertexOutput {
var out : VertexOutput ; let angle = f32 ( vertex_index ) * 0.5 ;
let pos = vec4 < f32 > ( 0.0 , 0.0 , 0.5 , 1.0 ) ; out . position = pos ;
out . color = vec4 < f32 > ( 1.0 , 0.5 , 0.25 , 1.0 ) ; return out ; }
"#;

#[test]
fn vertex_shader_token_stream_snapshot() {
    expect_lexemes(VERTEX_SHADER, VERTEX_EXPECTED);
    let tokens = lex_ok(VERTEX_SHADER);
    assert!(tokens.len() > 60);
    assert_eq!(tokens[0].kind, kw(Keyword::Struct));
    assert_eq!(tokens[1].kind, id("VertexOutput"));
    assert!(tokens.iter().any(|token| token.is_punct(Punct::TemplateArgsStart)));
    assert!(tokens.iter().any(|token| token.is_punct(Punct::TemplateArgsEnd)));
    assert!(tokens.iter().any(|token| token.is_keyword(Keyword::Return)));
    assert!(tokens.iter().any(|token| token.kind == num(Number::AbstractFloat(0.5))));
    assert!(tokens.iter().any(|token| token.kind == num(Number::AbstractFloat(0.25))));
    assert_spans_well_formed(VERTEX_SHADER, &tokens);
}

const FRAGMENT_SHADER: &str = r#"// fragment shader
@fragment
fn fs_main(
    @location(0) color: vec4<f32>,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    var result = color;
    /* premultiply, nested /* block */ comment */
    if (front_facing) {
        result = result * vec4<f32>(0.5, 0.5, 0.5, 1.0);
    } else {
        result = vec4<f32>(0x1.0p0, 2.0, 0.25f, 1u);
    }
    return result;
}
"#;

const FRAGMENT_EXPECTED: &str = r#"
@ fragment fn fs_main ( @ location ( 0 ) color : vec4 < f32 > , @ builtin ( front_facing ) front_facing : bool , )
-> @ location ( 0 ) vec4 < f32 > { var result = color ;
if ( front_facing ) { result = result * vec4 < f32 > ( 0.5 , 0.5 , 0.5 , 1.0 ) ; }
else { result = vec4 < f32 > ( 0x1.0p0 , 2.0 , 0.25f , 1u ) ; }
return result ; }
"#;

#[test]
fn fragment_shader_token_stream_snapshot() {
    expect_lexemes(FRAGMENT_SHADER, FRAGMENT_EXPECTED);
    let tokens = lex_ok(FRAGMENT_SHADER);
    assert_eq!(tokens[0].kind, punct(Punct::At));
    assert_eq!(tokens[1].kind, id("fragment"));
    assert!(tokens.iter().any(|token| token.is_keyword(Keyword::If)));
    assert!(tokens.iter().any(|token| token.is_keyword(Keyword::Else)));
    assert!(tokens.iter().any(|token| token.is_keyword(Keyword::Var)));
    assert!(tokens.iter().any(|token| token.kind == num(Number::AbstractFloat(2.0))));
    assert!(tokens.iter().any(|token| token.kind == num(Number::F32(0.25))));
    assert!(tokens.iter().any(|token| token.kind == num(Number::U32(1))));
    assert!(tokens.iter().all(|token| token.kind != TokenKind::Comment));
    assert_spans_well_formed(FRAGMENT_SHADER, &tokens);
}

const COMPUTE_SHADER: &str = r#"@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 8u;
    data[i] = data[i] + 1u;
}
"#;

const COMPUTE_EXPECTED: &str = r#"
@ group ( 0 ) @ binding ( 0 ) var < storage , read_write > data : array < u32 > ;
@ compute @ workgroup_size ( 8 , 8 , 1 ) fn main ( @ builtin ( global_invocation_id ) id : vec3 < u32 > ) {
let i = id . x + id . y * 8u ; data [ i ] = data [ i ] + 1u ; }
"#;

#[test]
fn compute_shader_token_stream_snapshot() {
    expect_lexemes(COMPUTE_SHADER, COMPUTE_EXPECTED);
    let tokens = lex_ok(COMPUTE_SHADER);
    assert_eq!(tokens[0].kind, punct(Punct::At));
    assert_eq!(tokens[1].kind, id("group"));
    assert!(tokens.iter().any(|token| token.is_punct(Punct::TemplateArgsStart)));
    assert!(tokens.iter().any(|token| token.kind == num(Number::U32(8))));
    assert!(tokens.iter().any(|token| token.kind == num(Number::U32(1))));
    assert!(tokens.iter().any(|token| token.is_keyword(Keyword::Let)));
    assert_spans_well_formed(COMPUTE_SHADER, &tokens);
}

#[test]
fn sample_shaders_have_contiguous_spans_under_trivia() {
    // With trivia included, every byte of each shader belongs to a token.
    let mut options = LexOptions::default();
    options.include_trivia = true;
    for source in [VERTEX_SHADER, FRAGMENT_SHADER, COMPUTE_SHADER] {
        let tokens = lex_with_options(source, options).unwrap();
        let mut expected_start = 0usize;
        for token in &tokens {
            assert_eq!(token.span.start, expected_start, "gap or overlap in {:?}", source);
            assert!(token.span.end > token.span.start);
            expected_start = token.span.end;
        }
        assert_eq!(expected_start, source.len());
    }
}

// ---------------------------------------------------------------------------
// Upstream naga lexer test vectors
// ---------------------------------------------------------------------------

#[test]
fn naga_word_and_number_boundary_vectors() {
    // From naga's `test_tokens` at the pinned commit.
    expect_lexemes("92No", "92 No");
    let tokens = lex_ok("92No");
    assert_eq!(tokens[0].kind, num(Number::AbstractInt(92)));
    assert_eq!(tokens[1].kind, id("No"));

    expect_lexemes("2u3o", "2u 3 o");
    let tokens = lex_ok("2u3o");
    assert_eq!(tokens[0].kind, num(Number::U32(2)));
    assert_eq!(tokens[1].kind, num(Number::AbstractInt(3)));
    assert_eq!(tokens[2].kind, id("o"));

    expect_lexemes("2.4f44po", "2.4f 44 po");
    let tokens = lex_ok("2.4f44po");
    assert_eq!(tokens[0].kind, num(Number::F32(2.4)));
    assert_eq!(tokens[1].kind, num(Number::AbstractInt(44)));
    assert_eq!(tokens[2].kind, id("po"));

    // A non-XID character such as `¾` is not part of a word.
    let error = expect_lex_error("No¾");
    assert_eq!(error.kind, LexErrorKind::InvalidCharacter('¾'));
    assert_eq!(error.span, Span::new(2, 4));
    expect_lexemes("No好", "No好");
    expect_lexemes("æNoø", "æNoø");
    expect_lexemes("_No", "_No");
    assert_eq!(only_kind("_No"), id("_No"));
}

#[test]
fn naga_unicode_identifier_vectors() {
    let words = [
        "Δέλτα",
        "réflexion",
        "Кызыл",
        "𐰓𐰏𐰇",
        "朝焼け",
        "سلام",
        "검정",
        "שָׁלוֹם",
        "गुलाबी",
        "փիրուզ",
    ];
    for word in words {
        assert_eq!(only_kind(word), id(word), "word {:?}", word);
        assert!(is_valid_identifier(word), "word {:?}", word);
    }
    // All ten words separated by spaces lex as ten identifiers.
    let joined = words.join(" ");
    let tokens = lex_ok(&joined);
    assert_eq!(tokens.len(), words.len());
    for index in 0..words.len() {
        assert_eq!(tokens[index].kind, id(words[index]));
    }
}

#[test]
fn naga_hex_float_suffix_vectors() {
    // Type suffixes on hex floats require a `p` exponent: otherwise `f`/`h`/
    // `lf` are not suffixes and `f` is even a hex digit.
    let source = "0x1.2f 0x1.2f 0x1.2h 0x1.2H 0x1.2lf";
    let tokens = lex_ok(source);
    let expected = [
        num(Number::AbstractFloat(1.0 + 47.0 / 256.0)),
        num(Number::AbstractFloat(1.0 + 47.0 / 256.0)),
        num(Number::AbstractFloat(1.125)),
        id("h"),
        num(Number::AbstractFloat(1.125)),
        id("H"),
        num(Number::AbstractFloat(1.125)),
        id("lf"),
    ];
    assert_eq!(tokens.len(), expected.len());
    for index in 0..expected.len() {
        assert_eq!(tokens[index].kind, expected[index], "token {}", index);
    }
    assert_eq!(tokens[0].text(source), "0x1.2f");
    assert_eq!(tokens[2].text(source), "0x1.2");
}

#[test]
fn naga_template_list_discovery_vectors() {
    // `||` pops the candidate: this is a comparison, not a template list.
    let kinds: Vec<TokenKind> = lex_ok("A<B||C>D").iter().map(|t| t.kind.clone()).collect();
    assert_eq!(
        kinds,
        vec![
            id("A"),
            punct(Punct::LessThan),
            id("B"),
            punct(Punct::PipePipe),
            id("C"),
            punct(Punct::GreaterThan),
            id("D"),
        ]
    );

    // A template list inside call parentheses.
    let kinds: Vec<TokenKind> = lex_ok("A(B<C,D>(E))").iter().map(|t| t.kind.clone()).collect();
    assert_eq!(
        kinds,
        vec![
            id("A"),
            punct(Punct::LParen),
            id("B"),
            punct(Punct::TemplateArgsStart),
            id("C"),
            punct(Punct::Comma),
            id("D"),
            punct(Punct::TemplateArgsEnd),
            punct(Punct::LParen),
            id("E"),
            punct(Punct::RParen),
            punct(Punct::RParen),
        ]
    );

    // A `>` inside parentheses at a deeper depth does not close the list.
    let kinds: Vec<TokenKind> = lex_ok("array<i32,select(2,3,A>B)>")
        .iter()
        .map(|t| t.kind.clone())
        .collect();
    assert_eq!(
        kinds,
        vec![
            id("array"),
            punct(Punct::TemplateArgsStart),
            id("i32"),
            punct(Punct::Comma),
            id("select"),
            punct(Punct::LParen),
            num(Number::AbstractInt(2)),
            punct(Punct::Comma),
            num(Number::AbstractInt(3)),
            punct(Punct::Comma),
            id("A"),
            punct(Punct::GreaterThan),
            id("B"),
            punct(Punct::RParen),
            punct(Punct::TemplateArgsEnd),
        ]
    );

    // A closing `]` pops the candidate, so `>` stays a comparison.
    let kinds: Vec<TokenKind> = lex_ok("A[B<C]>D").iter().map(|t| t.kind.clone()).collect();
    assert_eq!(
        kinds,
        vec![
            id("A"),
            punct(Punct::LBracket),
            id("B"),
            punct(Punct::LessThan),
            id("C"),
            punct(Punct::RBracket),
            punct(Punct::GreaterThan),
            id("D"),
        ]
    );

    // `<<` is not a template start.
    let kinds: Vec<TokenKind> = lex_ok("A<B<<C>").iter().map(|t| t.kind.clone()).collect();
    assert_eq!(
        kinds,
        vec![
            id("A"),
            punct(Punct::TemplateArgsStart),
            id("B"),
            punct(Punct::ShiftLeft),
            id("C"),
            punct(Punct::TemplateArgsEnd),
        ]
    );

    // `>=` at a deeper paren depth is a comparison; the outer `>` closes.
    let kinds: Vec<TokenKind> = lex_ok("A<(B>=C)>").iter().map(|t| t.kind.clone()).collect();
    assert_eq!(
        kinds,
        vec![
            id("A"),
            punct(Punct::TemplateArgsStart),
            punct(Punct::LParen),
            id("B"),
            punct(Punct::GreaterThanEqual),
            id("C"),
            punct(Punct::RParen),
            punct(Punct::TemplateArgsEnd),
        ]
    );

    // After the template closes, `=` is separate and the last `>` is a comparison.
    let kinds: Vec<TokenKind> = lex_ok("A<B>=C>").iter().map(|t| t.kind.clone()).collect();
    assert_eq!(
        kinds,
        vec![
            id("A"),
            punct(Punct::TemplateArgsStart),
            id("B"),
            punct(Punct::TemplateArgsEnd),
            punct(Punct::Equal),
            id("C"),
            punct(Punct::GreaterThan),
        ]
    );

    // Whitespace inside template brackets does not matter.
    let tokens = lex_ok("@group(0 ) var< uniform> texture: texture_multisampled_2d <f32 >;");
    let starts = tokens
        .iter()
        .filter(|token| token.kind == punct(Punct::TemplateArgsStart))
        .count();
    let ends = tokens
        .iter()
        .filter(|token| token.kind == punct(Punct::TemplateArgsEnd))
        .count();
    assert_eq!(starts, 2);
    assert_eq!(ends, 2);
}

#[test]
fn naga_doc_comment_edge_vector() {
    // From naga's `test_tokens`: a normal block comment, then `/=` and a block
    // doc comment, then a lone `/`.
    let mut options = LexOptions::default();
    options.include_doc_comments = true;
    let source = "*/*/***/*//=/*****//";
    let tokens = lex_with_options(source, options).unwrap();
    let kinds: Vec<TokenKind> = tokens.iter().map(|token| token.kind.clone()).collect();
    assert_eq!(
        kinds,
        vec![
            punct(Punct::Star),
            punct(Punct::SlashEqual),
            TokenKind::DocComment("/*****/".to_string()),
            punct(Punct::Slash),
        ]
    );
    assert_eq!(tokens[2].text(source), "/*****/");
}

#[test]
fn naga_doc_comment_multiline_and_nested_vectors() {
    let mut options = LexOptions::default();
    options.include_doc_comments = true;

    let doc = "/** multi\n    line\n    comment */";
    let tokens = lex_with_options(doc, options).unwrap();
    assert_eq!(tokens.len(), 1);
    assert_eq!(tokens[0].kind, TokenKind::DocComment(doc.to_string()));

    let nested = "/**\n    a comment with nested one /**\n        nested comment\n    */\n    */\n    const a : i32 = 2;";
    let tokens = lex_with_options(nested, options).unwrap();
    match &tokens[0].kind {
        TokenKind::DocComment(text) => {
            assert!(text.starts_with("/**\n    a comment with nested one /**"));
            assert!(text.ends_with("    */"));
            assert_eq!(
                text,
                "/**\n    a comment with nested one /**\n        nested comment\n    */\n    */"
            );
        }
        other => panic!("expected doc comment, got {:?}", other),
    }
    assert_eq!(tokens[1].kind, kw(Keyword::Const));
    assert_eq!(tokens[2].kind, id("a"));
    assert_eq!(tokens[6].kind, num(Number::AbstractInt(2)));
    assert_eq!(tokens[7].kind, punct(Punct::Semicolon));

    // An unclosed block doc comment is the same error as any block comment.
    let error = expect_lex_error("/** Unclosed Doc Comment");
    assert_eq!(error.kind, LexErrorKind::UnterminatedBlockComment);
    assert_eq!(error.span.text("/** Unclosed Doc Comment"), "/** Unclosed Doc Comment");

    // Unicode and punctuation in doc comments are preserved verbatim.
    let unicode_doc = "/// π/2\n///     D(𝐡) = ───────────────────────────────────────────────────\nconst a : i32 = 2;";
    let tokens = lex_with_options(unicode_doc, options).unwrap();
    assert_eq!(
        tokens[0].kind,
        TokenKind::DocComment("/// π/2".to_string())
    );
    match &tokens[1].kind {
        TokenKind::DocComment(text) => {
            assert!(text.starts_with("///     D(𝐡) = "));
            assert!(text.ends_with("───"));
        }
        other => panic!("expected second doc comment, got {:?}", other),
    }
    assert_eq!(tokens[2].kind, kw(Keyword::Const));
}

// ---------------------------------------------------------------------------
// Options, token helpers, misc
// ---------------------------------------------------------------------------

#[test]
fn lex_and_lexer_agree() {
    for source in [VERTEX_SHADER, FRAGMENT_SHADER, COMPUTE_SHADER, "", "// only"] {
        let mut lexer = Lexer::new(source);
        let from_lexer = lexer.tokenize().unwrap();
        let from_lex = lex(source).unwrap();
        assert_eq!(from_lexer, from_lex);
        assert_eq!(lexer.byte_offset(), source.len());
        let mut options = LexOptions::default();
        options.include_trivia = true;
        options.include_doc_comments = true;
        let mut lexer = Lexer::with_options(source, options);
        assert_eq!(lexer.tokenize().unwrap(), lex_with_options(source, options).unwrap());
        assert_eq!(lexer.byte_offset(), source.len());
    }
}

#[test]
fn lex_options_defaults_and_construction() {
    let options = LexOptions::default();
    assert!(options.template_lists);
    assert!(!options.include_trivia);
    assert!(!options.include_doc_comments);
    assert_eq!(LexOptions::new(), options);
    let options = LexOptions {
        template_lists: false,
        include_trivia: true,
        include_doc_comments: true,
    };
    assert!(!options.template_lists);
    assert!(options.include_trivia);
    assert!(options.include_doc_comments);
}

#[test]
fn token_kind_and_token_helper_methods() {
    assert_eq!(id("x").identifier(), Some("x"));
    assert_eq!(id("x").keyword(), None);
    assert_eq!(id("x").number(), None);
    assert_eq!(id("x").punct(), None);
    assert_eq!(id("x").as_bool(), None);
    assert!(!id("x").is_trivia());
    assert!(!id("x").is_comment_or_whitespace());

    let keyword = kw(Keyword::If);
    assert_eq!(keyword.keyword(), Some(Keyword::If));
    assert_eq!(keyword.identifier(), None);
    assert!(keyword.is_keyword(Keyword::If));
    assert!(!keyword.is_keyword(Keyword::Else));
    assert!(kw(Keyword::True).as_bool() == Some(true));
    assert!(kw(Keyword::False).as_bool() == Some(false));
    assert_eq!(kw(Keyword::Var).as_bool(), None);

    let punct_token = punct(Punct::ShiftLeftEqual);
    assert_eq!(punct_token.punct(), Some(Punct::ShiftLeftEqual));
    assert!(punct_token.is_punct(Punct::ShiftLeftEqual));
    assert!(!punct_token.is_punct(Punct::ShiftLeft));
    assert_eq!(punct_token.number(), None);

    let number_token = num(Number::AbstractInt(7));
    assert_eq!(number_token.number(), Some(Number::AbstractInt(7)));
    assert_eq!(number_token.keyword(), None);

    assert!(TokenKind::Whitespace.is_trivia());
    assert!(TokenKind::Comment.is_trivia());
    assert!(!TokenKind::DocComment("x".to_string()).is_trivia());
    assert!(TokenKind::DocComment("x".to_string()).is_comment_or_whitespace());
    assert!(TokenKind::ModuleDocComment("x".to_string()).is_comment_or_whitespace());
    assert!(!TokenKind::ReservedWord("yield".to_string()).is_trivia());

    let source = "var x";
    let token = only_token("var");
    assert_eq!(token.keyword(), Some(Keyword::Var));
    assert!(token.is_keyword(Keyword::Var));
    assert!(!token.is_punct(Punct::Equal));
    assert_eq!(token.punct(), None);
    assert_eq!(token.number(), None);
    assert_eq!(token.identifier(), None);
    let tokens = lex_ok(source);
    let x = &tokens[1];
    assert_eq!(x.identifier(), Some("x"));
    assert_eq!(x.text(source), "x");
    let constructed = Token::new(kw(Keyword::Var), Span::new(1, 4));
    assert_eq!(constructed.text(" var"), "var");
    assert_ne!(constructed, token);
    assert_eq!(Token::new(kw(Keyword::Var), Span::new(0, 3)), token);
}

#[test]
fn keyword_and_punct_lookup_tables_are_consistent() {
    assert_eq!(Keyword::lookup(Keyword::Var.as_str()), Some(Keyword::Var));
    assert_eq!(Punct::lookup(Punct::Arrow.as_str()), Some(Punct::Arrow));
    assert_eq!(Punct::lookup(Punct::ShiftRightEqual.as_str()), Some(Punct::ShiftRightEqual));
    // Every keyword spelling appears in KEYWORDS exactly once.
    let mut index = 0usize;
    while index < KEYWORDS.len() {
        let mut count = 0usize;
        let mut other = 0usize;
        while other < KEYWORDS.len() {
            if KEYWORDS[other] == KEYWORDS[index] {
                count += 1;
            }
            other += 1;
        }
        assert_eq!(count, 1, "keyword {:?}", KEYWORDS[index]);
        index += 1;
    }
}

#[test]
fn deep_nesting_and_long_inputs_are_handled_without_panicking() {
    // 100 nested block comments.
    let mut source = String::new();
    let mut i = 0;
    while i < 100 {
        source.push_str("/*");
        i += 1;
    }
    let mut i = 0;
    while i < 100 {
        source.push_str("*/");
        i += 1;
    }
    source.push('x');
    let tokens = lex_ok(&source);
    assert_eq!(tokens.len(), 1);
    assert_eq!(tokens[0].kind, id("x"));

    // 50 nested template lists.
    let mut source = String::new();
    let mut i = 0;
    while i < 50 {
        source.push_str("array<");
        i += 1;
    }
    source.push_str("f32");
    let mut i = 0;
    while i < 50 {
        source.push('>');
        i += 1;
    }
    let tokens = lex_ok(&source);
    assert_eq!(tokens.len(), 151); // 50 arrays + 50 starts + f32 + 50 ends
    let mut starts = 0usize;
    let mut ends = 0usize;
    for token in &tokens {
        if token.kind == punct(Punct::TemplateArgsStart) {
            starts += 1;
        }
        if token.kind == punct(Punct::TemplateArgsEnd) {
            ends += 1;
        }
    }
    assert_eq!(starts, 50);
    assert_eq!(ends, 50);

    // A very long identifier.
    let long_name = "a".repeat(10_000);
    assert_eq!(lex_ok(&long_name).len(), 1);
    assert_eq!(lex_ok(&long_name)[0].kind, id(&long_name));

    // A very long integer overflows cleanly.
    let long_number = "9".repeat(100);
    let error = expect_lex_error(&long_number);
    assert_eq!(
        error.kind,
        LexErrorKind::InvalidNumber(NumberError::NotRepresentable)
    );
    assert_eq!(error.span, Span::new(0, 100));
}

#[test]
fn lex_does_not_accept_a_second_call_after_success() {
    // `tokenize` leaves the lexer at EOF.
    let mut lexer = Lexer::new("var x;");
    assert_eq!(lexer.tokenize().unwrap().len(), 3);
    assert_eq!(lexer.next_token(), Ok(None));
    assert_eq!(lexer.tokenize(), Ok(Vec::new()));
}
