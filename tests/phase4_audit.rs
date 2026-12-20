//! Independent auditor probes for the phase-4 batch:
//! `wgsl_lexer.rs` (WGSL lexer + numeric literals), `pass_query.rs`
//! (pass-level query state machine), `pipeline_limits.rs` (vertex-pipeline
//! resource-count limits) and the `command.rs` mesh/task additions.
//!
//! The lexer vectors are transcribed from naga's own lexer tests at the pinned
//! wgpu commit (`/tmp/wgpu-src/naga-wgsl-lexer.rs`, `#[test] fn test_numbers`,
//! `double_floats`, `test_tokens`, `test_variable_decl`, `test_template_list`,
//! `test_doc_comments*`, ...), mapped onto this crate's token kinds. Number
//! boundary values come from the same upstream test file. The two deliberate
//! naga-pin deviations (hex `f16` and >128-bit hex mantissas, both documented
//! in the module header) are checked as the port's documented behaviour, not as
//! naga's `NotRepresentable`.
//!
//! The state-machine / limit probes are hand-written from the pinned upstream
//! sources (render.rs / compute.rs / query.rs / pass.rs / resource.rs /
//! validation.rs), not from the port's documentation.

use wgpu_rattle::bind_group::{BindGroupLayoutEntry, BindingType, ShaderStages};
use wgpu_rattle::binding::BufferBindingType;
use wgpu_rattle::command::{
    get_src_stride_of_indirect_args, validate_draw_mesh_tasks,
    validate_draw_mesh_tasks_indirect, validate_mesh_draw_multiview,
    validate_multi_draw_mesh_tasks_indirect, validate_multi_draw_mesh_tasks_indirect_count,
    BufferMetadata, CommandCapability, CommandStateCapabilities, CommandStateContext,
    CommandStateError, DrawCommandFamily, InvalidWorkgroupSizeError, WorkgroupSizeCheck,
};
use wgpu_rattle::flags::{BufferUsages, DownlevelFlags};
use wgpu_rattle::limits::Limits;
use wgpu_rattle::pass_query::{
    ActiveQuery, PassKind, PassQueryError, PassQueryState, PassQueryTimestampWrites, QuerySetRef,
};
use wgpu_rattle::pipeline_layout::{
    validate_pipeline_layout, BindGroupLayoutSummary, PipelineLayoutDescriptor, PipelineLayoutInfo,
    PipelineLayoutValidationContext,
};
use wgpu_rattle::pipeline_limits::{
    validate_render_pipeline_resource_limits, validate_vertex_pipeline_resource_limits,
    PipelineLimitsContext, PipelineLimitsError, PipelineResourceCounts, PipelineVertexProcessor,
};
use wgpu_rattle::query::{
    PipelineStatisticsTypes, QueryFeature, QueryFeatureToggles, QueryType, QueryUseError,
    SimplifiedQueryType, TimestampWritesError,
};
use wgpu_rattle::wgsl_parser::{
    parse_expression, parse_module, parse_type, BinaryOp, Expr, ExprKind, Literal, ModuleItem,
    ParseErrorKind, Scalar, ShaderStage, StatementKind, TemplateArg, TypeKind, UnaryOp,
};
use wgpu_rattle::wgsl_lexer::{
    is_identifier_continue, is_identifier_start, is_keyword, is_reserved_or_keyword,
    is_reserved_word, is_valid_identifier, lex, lex_with_options, parse_float_literal,
    parse_int_literal, parse_number, position_at, F16, Keyword, LexErrorKind, LexOptions, Lexer,
    Number, NumberError, Punct, SourcePosition, Span, TokenKind, KEYWORDS, RESERVED_WORDS,
};

// ===========================================================================
// wgsl_lexer helpers
// ===========================================================================

fn kinds(source: &str) -> Vec<TokenKind> {
    match lex(source) {
        Ok(tokens) => tokens.into_iter().map(|t| t.kind).collect(),
        Err(error) => panic!("lex({source:?}) failed: {error:?}"),
    }
}

fn one(source: &str) -> TokenKind {
    let mut k = kinds(source);
    assert_eq!(k.len(), 1, "expected one token for {source:?}: {k:?}");
    k.remove(0)
}

fn w(name: &str) -> TokenKind {
    TokenKind::Identifier(name.to_string())
}

fn kw(keyword: Keyword) -> TokenKind {
    TokenKind::Keyword(keyword)
}

fn p(punct: Punct) -> TokenKind {
    TokenKind::Punct(punct)
}

fn n(number: Number) -> TokenKind {
    TokenKind::Number(number)
}

fn f32n(value: f32) -> TokenKind {
    n(Number::F32(value))
}

fn af(value: f64) -> TokenKind {
    n(Number::AbstractFloat(value))
}

fn ai(value: i64) -> TokenKind {
    n(Number::AbstractInt(value))
}

fn tokens_with(source: &str, options: LexOptions) -> Vec<TokenKind> {
    match lex_with_options(source, options) {
        Ok(tokens) => tokens.into_iter().map(|t| t.kind).collect(),
        Err(error) => panic!("lex_with_options({source:?}) failed: {error:?}"),
    }
}

fn doc_options() -> LexOptions {
    LexOptions {
        include_doc_comments: true,
        ..LexOptions::default()
    }
}

// ===========================================================================
// 1. wgsl_lexer — naga's own test vectors, mapped to this port's token kinds
// ===========================================================================

#[test]
fn wgsl_lexer_matches_upstream_naga_vectors() {
    // test_numbers: WGSL spec examples (decimal + hex integers, decimal/hex
    // floats). naga's two `NotRepresentable` hex-f16 cases are checked in
    // `wgsl_lexer_numbers_*` as the port's documented deviation instead.
    assert_eq!(
        kinds("0x123 0X123u 1u 123 0 0i 0x3f"),
        vec![
            ai(291),
            n(Number::U32(291)),
            n(Number::U32(1)),
            ai(123),
            ai(0),
            n(Number::I32(0)),
            ai(63),
        ]
    );
    assert_eq!(
        kinds("0.e+4f 01. .01 12.34 .0f 0h 1e-3 0xa.fp+2 0x1P+4f 0X.3 0X1.fp-4"),
        vec![
            f32n(0.0),
            af(1.0),
            af(0.01),
            af(12.34),
            f32n(0.0),
            n(Number::F16(F16::from_f32(0.0))),
            af(0.001),
            af(43.75),
            f32n(16.0),
            af(0.1875),
            af(0.12109375),
        ]
    );

    // test_tokens: numbers are consumed greedily, then a word follows.
    assert_eq!(kinds("92No"), vec![ai(92), w("No")]);
    assert_eq!(
        kinds("2u3o"),
        vec![n(Number::U32(2)), ai(3), w("o")]
    );
    assert_eq!(
        kinds("2.4f44po"),
        vec![f32n(2.4), ai(44), w("po")]
    );

    // Unicode identifiers (XID_Start/XID_Continue).
    assert_eq!(
        kinds("Δέλτα réflexion Кызыл 𐰓𐰏𐰇 朝焼け سلام 검정 שָׁלוֹם गुलाबी փիրուզ"),
        vec![
            w("Δέλτα"),
            w("réflexion"),
            w("Кызыл"),
            w("𐰓𐰏𐰇"),
            w("朝焼け"),
            w("سلام"),
            w("검정"),
            w("שָׁלוֹם"),
            w("गुलाबी"),
            w("փիրուզ"),
        ]
    );
    assert_eq!(kinds("æNoø"), vec![w("æNoø")]);
    assert_eq!(kinds("No好"), vec![w("No好")]);
    assert_eq!(kinds("_No"), vec![w("_No")]);

    // String literals are naga's debugPrintf extension; no escape decoding.
    assert_eq!(
        kinds(r#""debug \"value\": %d", next"#),
        vec![
            TokenKind::StringLiteral(r#"debug \"value\": %d"#.to_string()),
            p(Punct::Comma),
            w("next"),
        ]
    );
    assert_eq!(
        kinds(r#""debug\\", next"#),
        vec![
            TokenKind::StringLiteral(r#"debug\\"#.to_string()),
            p(Punct::Comma),
            w("next"),
        ]
    );

    // Doc comments are skipped by default; `*/*/***/*//=/*****//` becomes
    // `*`, `/=`, `*/`-style comment, `/` with doc comments included.
    assert_eq!(
        kinds("*/*/***/*//=/*****//"),
        vec![p(Punct::Star), p(Punct::SlashEqual), p(Punct::Slash)]
    );
    assert_eq!(
        tokens_with("*/*/***/*//=/*****//", doc_options()),
        vec![
            p(Punct::Star),
            p(Punct::SlashEqual),
            TokenKind::DocComment("/*****/".to_string()),
            p(Punct::Slash),
        ]
    );

    // Type suffixes are only float suffixes on hex literals with an exponent;
    // otherwise `f` etc. are hex digits / a following word.
    assert_eq!(
        kinds("0x1.2f 0x1.2f 0x1.2h 0x1.2H 0x1.2lf"),
        vec![
            af(1.0 + 0x2f as f64 / 256.0),
            af(1.0 + 0x2f as f64 / 256.0),
            af(1.125),
            w("h"),
            af(1.125),
            w("H"),
            af(1.125),
            w("lf"),
        ]
    );

    // test_variable_decl: template-list discovery on `< ... >` following a
    // word. Note naga emits Word for keywords; the port classifies keywords.
    assert_eq!(
        kinds("@group(0 ) var< uniform> texture:   texture_multisampled_2d <f32 >;"),
        vec![
            p(Punct::At),
            w("group"),
            p(Punct::LParen),
            ai(0),
            p(Punct::RParen),
            kw(Keyword::Var),
            p(Punct::TemplateArgsStart),
            w("uniform"),
            p(Punct::TemplateArgsEnd),
            w("texture"),
            p(Punct::Colon),
            w("texture_multisampled_2d"),
            p(Punct::TemplateArgsStart),
            w("f32"),
            p(Punct::TemplateArgsEnd),
            p(Punct::Semicolon),
        ]
    );
    assert_eq!(
        kinds("var<storage,read_write> buffer: array<u32>;"),
        vec![
            kw(Keyword::Var),
            p(Punct::TemplateArgsStart),
            w("storage"),
            p(Punct::Comma),
            w("read_write"),
            p(Punct::TemplateArgsEnd),
            w("buffer"),
            p(Punct::Colon),
            w("array"),
            p(Punct::TemplateArgsStart),
            w("u32"),
            p(Punct::TemplateArgsEnd),
            p(Punct::Semicolon),
        ]
    );

    // test_template_list: all seven template-list discovery cases.
    assert_eq!(
        kinds("A<B||C>D"),
        vec![
            w("A"),
            p(Punct::LessThan),
            w("B"),
            p(Punct::PipePipe),
            w("C"),
            p(Punct::GreaterThan),
            w("D"),
        ]
    );
    assert_eq!(
        kinds("A(B<C,D>(E))"),
        vec![
            w("A"),
            p(Punct::LParen),
            w("B"),
            p(Punct::TemplateArgsStart),
            w("C"),
            p(Punct::Comma),
            w("D"),
            p(Punct::TemplateArgsEnd),
            p(Punct::LParen),
            w("E"),
            p(Punct::RParen),
            p(Punct::RParen),
        ]
    );
    assert_eq!(
        kinds("array<i32,select(2,3,A>B)>"),
        vec![
            w("array"),
            p(Punct::TemplateArgsStart),
            w("i32"),
            p(Punct::Comma),
            w("select"),
            p(Punct::LParen),
            ai(2),
            p(Punct::Comma),
            ai(3),
            p(Punct::Comma),
            w("A"),
            p(Punct::GreaterThan),
            w("B"),
            p(Punct::RParen),
            p(Punct::TemplateArgsEnd),
        ]
    );
    assert_eq!(
        kinds("A[B<C]>D"),
        vec![
            w("A"),
            p(Punct::LBracket),
            w("B"),
            p(Punct::LessThan),
            w("C"),
            p(Punct::RBracket),
            p(Punct::GreaterThan),
            w("D"),
        ]
    );
    assert_eq!(
        kinds("A<B<<C>"),
        vec![
            w("A"),
            p(Punct::TemplateArgsStart),
            w("B"),
            p(Punct::ShiftLeft),
            w("C"),
            p(Punct::TemplateArgsEnd),
        ]
    );
    assert_eq!(
        kinds("A<(B>=C)>"),
        vec![
            w("A"),
            p(Punct::TemplateArgsStart),
            p(Punct::LParen),
            w("B"),
            p(Punct::GreaterThanEqual),
            w("C"),
            p(Punct::RParen),
            p(Punct::TemplateArgsEnd),
        ]
    );
    assert_eq!(
        kinds("A<B>=C>"),
        vec![
            w("A"),
            p(Punct::TemplateArgsStart),
            w("B"),
            p(Punct::TemplateArgsEnd),
            p(Punct::Equal),
            w("C"),
            p(Punct::GreaterThan),
        ]
    );

    // test_comments.
    assert!(kinds("// Single comment").is_empty());
    assert!(kinds("/* multi\n    line\n    comment */").is_empty());
    assert!(kinds("/* multi\n    line\n    comment */\n    // and another").is_empty());

    // test_doc_comments.
    assert!(kinds("/// Single comment").is_empty());
    assert_eq!(
        tokens_with("/// Single comment", doc_options()),
        vec![TokenKind::DocComment("/// Single comment".to_string())]
    );
    let multi = "/** multi\n    line\n    comment */";
    assert_eq!(
        tokens_with(multi, doc_options()),
        vec![TokenKind::DocComment(multi.to_string())]
    );
    let two = "/** multi\n    line\n    comment */\n    /// and another";
    assert_eq!(
        tokens_with(two, doc_options()),
        vec![
            TokenKind::DocComment("/** multi\n    line\n    comment */".to_string()),
            TokenKind::DocComment("/// and another".to_string()),
        ]
    );

    // test_doc_comment_nested: nested `/** ... */` inside a doc comment.
    let nested = "/**\n    a comment with nested one /**\n        nested comment\n    */\n    */\n    const a : i32 = 2;";
    assert_eq!(
        tokens_with(nested, doc_options()),
        vec![
            TokenKind::DocComment(
                "/**\n    a comment with nested one /**\n        nested comment\n    */\n    */"
                    .to_string()
            ),
            kw(Keyword::Const),
            w("a"),
            p(Punct::Colon),
            w("i32"),
            p(Punct::Equal),
            ai(2),
            p(Punct::Semicolon),
        ]
    );

    // test_doc_comment_long_character: three line doc comments with unicode.
    let long = "/// π/2\n        ///     D(𝐡) = ───────────────────────────────────────────────────\n///            παₜα_b((𝐡 ⋅ 𝐭)² / αₜ²) + (𝐡 ⋅ 𝐛)² / α_b² +`\n    const a : i32 = 2;";
    assert_eq!(
        tokens_with(long, doc_options()),
        vec![
            TokenKind::DocComment("/// π/2".to_string()),
            TokenKind::DocComment(
                "///     D(𝐡) = ───────────────────────────────────────────────────".to_string()
            ),
            TokenKind::DocComment(
                "///            παₜα_b((𝐡 ⋅ 𝐭)² / αₜ²) + (𝐡 ⋅ 𝐛)² / α_b² +`".to_string()
            ),
            kw(Keyword::Const),
            w("a"),
            p(Punct::Colon),
            w("i32"),
            p(Punct::Equal),
            ai(2),
            p(Punct::Semicolon),
        ]
    );

    // test_doc_comments_module.
    let module = "//! Comment Module\n        //! Another one.\n        /*! Different module comment */\n        /// Trying to break module comment\n        // Trying to break module comment again\n        //! After a regular comment is ok.\n        /*! Different module comment again */\n\n        //! After a break is supported.\n        const\n        //! After anything else is not.";
    assert_eq!(
        tokens_with(module, doc_options()),
        vec![
            TokenKind::ModuleDocComment("//! Comment Module".to_string()),
            TokenKind::ModuleDocComment("//! Another one.".to_string()),
            TokenKind::ModuleDocComment("/*! Different module comment */".to_string()),
            TokenKind::DocComment("/// Trying to break module comment".to_string()),
            TokenKind::ModuleDocComment("//! After a regular comment is ok.".to_string()),
            TokenKind::ModuleDocComment("/*! Different module comment again */".to_string()),
            TokenKind::ModuleDocComment("//! After a break is supported.".to_string()),
            kw(Keyword::Const),
            TokenKind::ModuleDocComment("//! After anything else is not.".to_string()),
        ]
    );
}

// ===========================================================================
// 2. wgsl_lexer — numeric boundary values (upstream number tests)
// ===========================================================================

#[test]
fn wgsl_lexer_numbers_match_naga_boundaries() {
    // Integer min / max (decimal and hexadecimal).
    assert_eq!(parse_number("0i"), Ok(Number::I32(0)));
    assert_eq!(parse_number("2147483647i"), Ok(Number::I32(i32::MAX)));
    assert_eq!(
        parse_number("2147483648i"),
        Err(NumberError::NotRepresentable)
    );
    assert_eq!(parse_number("0u"), Ok(Number::U32(0)));
    assert_eq!(parse_number("4294967295u"), Ok(Number::U32(u32::MAX)));
    assert_eq!(
        parse_number("4294967296u"),
        Err(NumberError::NotRepresentable)
    );
    assert_eq!(parse_number("0x7FFFFFFFi"), Ok(Number::I32(i32::MAX)));
    assert_eq!(
        parse_number("0x80000000i"),
        Err(NumberError::NotRepresentable)
    );
    assert_eq!(parse_number("0xFFFFFFFFu"), Ok(Number::U32(u32::MAX)));
    assert_eq!(
        parse_number("0x100000000u"),
        Err(NumberError::NotRepresentable)
    );
    assert_eq!(
        parse_number("9223372036854775807"),
        Ok(Number::AbstractInt(i64::MAX))
    );
    assert_eq!(
        parse_number("9223372036854775808"),
        Err(NumberError::NotRepresentable)
    );
    assert_eq!(
        parse_number("0x7fffffffffffffff"),
        Ok(Number::AbstractInt(i64::MAX))
    );
    assert_eq!(
        parse_number("0x8000000000000000"),
        Err(NumberError::NotRepresentable)
    );

    // f32 decimal boundaries from naga's `test_numbers`.
    assert_eq!(parse_number("1e-45f"), Ok(Number::F32(1e-45f32)));
    assert_eq!(
        parse_number("1.1754942e-38f"),
        Ok(Number::F32(1.1754942e-38f32))
    );
    assert_eq!(
        parse_number("1.17549435e-38f"),
        Ok(Number::F32(1.17549435e-38f32))
    );
    assert_eq!(
        parse_number("0.99999994f"),
        Ok(Number::F32(0.99999994f32))
    );
    assert_eq!(
        parse_number("1.0000001f"),
        Ok(Number::F32(1.0000001f32))
    );
    assert_eq!(
        parse_number("3.40282347e+38f"),
        Ok(Number::F32(3.40282347e+38f32))
    );
    assert_eq!(
        parse_number("3.40282367e+38f"),
        Err(NumberError::NotRepresentable)
    );

    // f32 hexadecimal boundaries (naga's `test_numbers`).
    assert_eq!(parse_number("0x1p-149f"), Ok(Number::F32(1e-45f32)));
    assert_eq!(
        parse_number("0x7FFFFFp-149f"),
        Ok(Number::F32(1.1754942e-38f32))
    );
    assert_eq!(
        parse_number("0x1p-126f"),
        Ok(Number::F32(f32::MIN_POSITIVE))
    );
    assert_eq!(
        parse_number("0xFFFFFFp-24f"),
        Ok(Number::F32(0.99999994f32))
    );
    assert_eq!(
        parse_number("0x800001p-23f"),
        Ok(Number::F32(1.0000001f32))
    );
    assert_eq!(
        parse_number("0xFFFFFFp+104f"),
        Ok(Number::F32(f32::MAX))
    );
    assert_eq!(
        parse_number("0x1p128f"),
        Err(NumberError::NotRepresentable)
    );
    assert_eq!(
        parse_number("0x1.000001p0f"),
        Err(NumberError::NotRepresentable)
    );

    // f64 extension values.
    assert_eq!(parse_number("0x1.2p4lf"), Ok(Number::F64(18.0)));
    assert_eq!(parse_number("0x1p8lf"), Ok(Number::F64(256.0)));
    assert_eq!(parse_number("0.0625lf"), Ok(Number::F64(0.0625)));
    assert_eq!(parse_number("625e-4lf"), Ok(Number::F64(0.0625)));
    assert_eq!(parse_number("10lf"), Ok(Number::F64(10.0)));
    // `10l` is not a float suffix: `10` then the word `l`.
    assert_eq!(kinds("10l"), vec![ai(10), w("l")]);

    // Malformed forms -> Invalid.
    for bad in [
        "0x", "1e", "00", "0x1.2p", "0x1.2p+", "0x1.2p+q", "0b101", "1.2.3", "1e+", "0x.",
    ] {
        assert_eq!(
            parse_number(bad),
            Err(NumberError::Invalid),
            "parse_number({bad:?})"
        );
    }
    // Complete-literal helpers reject the other family.
    assert_eq!(parse_int_literal("1.5"), Err(NumberError::Invalid));
    assert_eq!(parse_float_literal("1"), Err(NumberError::Invalid));
    assert_eq!(parse_float_literal("1f"), Ok(Number::F32(1.0)));
    assert_eq!(parse_int_literal("1i"), Ok(Number::I32(1)));

    // Hex floating point is accepted without an exponent in the significand,
    // with the implicit `p0` (naga's `parse_hex_float_missing_exponent`).
    assert_eq!(parse_number("0x1.8"), Ok(Number::AbstractFloat(1.5)));
    assert_eq!(parse_number("0x.8"), Ok(Number::AbstractFloat(0.5)));
    assert_eq!(parse_number("0xA.fp+2"), Ok(Number::AbstractFloat(43.75)));

    // Decimal floats may have leading zeros; only multi-digit *integers* may
    // not (naga checks `is_first_zero` in the integer branch only).
    assert_eq!(parse_number("01."), Ok(Number::AbstractFloat(1.0)));
    assert_eq!(parse_number("00.5"), Ok(Number::AbstractFloat(0.5)));
    assert_eq!(parse_number("00"), Err(NumberError::Invalid));
    assert_eq!(parse_number("01"), Err(NumberError::Invalid));

    // The WGSL spec regexes allow a trailing-dot form and a leading-dot form.
    assert_eq!(parse_number(".5"), Ok(Number::AbstractFloat(0.5)));
    assert_eq!(parse_number("1."), Ok(Number::AbstractFloat(1.0)));
    assert_eq!(parse_number("1.e2"), Ok(Number::AbstractFloat(100.0)));
    assert_eq!(parse_number("1e2"), Ok(Number::AbstractFloat(100.0)));

    // Documented deviation from the naga pin (issue #7046): the pin returns
    // NotRepresentable for *every* hex f16 literal; the port implements f16.
    assert_eq!(
        parse_number("0x3p+2h"),
        Ok(Number::F16(F16::from_f32(12.0)))
    );
    assert_eq!(
        parse_number("0x3.2p+2h"),
        Ok(Number::F16(F16::from_f32(12.5)))
    );
    assert_eq!(F16::from_f32(12.5).to_bits(), 0x4A40);
    assert_eq!(F16::from_f32(12.0).to_bits(), 0x4A00);
    // Decimal f16 follows naga.
    assert_eq!(parse_number("0h"), Ok(Number::F16(F16::from_f32(0.0))));
    assert_eq!(parse_number("1e2h"), Ok(Number::F16(F16::from_f32(100.0))));
}

// ===========================================================================
// 3. wgsl_lexer — tables, punctuation, options, spans, positions, errors
// ===========================================================================

#[test]
fn wgsl_lexer_tables_options_spans_errors() {
    // Keyword / reserved-word tables.
    assert_eq!(KEYWORDS.len(), 26);
    assert_eq!(RESERVED_WORDS.len(), 146);
    for k in KEYWORDS {
        assert!(is_keyword(k), "keyword {k}");
        assert!(is_reserved_or_keyword(k));
        assert!(!is_reserved_word(k), "{k} must not be reserved");
        assert!(!is_valid_identifier(k), "{k} must not be an identifier");
        assert_eq!(
            one(k),
            kw(Keyword::lookup(k).expect("keyword lookup")),
            "lex({k:?})"
        );
    }
    for r in RESERVED_WORDS {
        assert!(is_reserved_word(r), "reserved {r}");
        assert!(is_reserved_or_keyword(r));
        assert!(!is_keyword(r), "{r} must not be a keyword");
        assert!(!is_valid_identifier(r), "{r} must not be an identifier");
        assert_eq!(one(r), TokenKind::ReservedWord(r.to_string()), "lex({r:?})");
    }
    // The tables must be sorted and duplicate-free (binary search relies on it).
    let mut prev: Option<&&str> = None;
    for k in KEYWORDS {
        if let Some(p) = prev {
            assert!(p < k, "KEYWORDS order at {k}");
        }
        prev = Some(k);
    }
    let mut prev: Option<&&str> = None;
    for r in RESERVED_WORDS {
        if let Some(p) = prev {
            assert!(p < r, "RESERVED_WORDS order at {r}");
        }
        prev = Some(r);
    }
    assert!(!is_keyword("not_a_keyword"));
    assert!(!is_reserved_word("not_a_reserved_word"));

    // Identifier rules.
    for ok in ["foo", "_x", "_No", "No好", "x1", "æNoø"] {
        assert!(is_valid_identifier(ok), "{ok:?} should be valid");
    }
    for bad in ["", "_", "__x", "1abc", "fn", "let", "asm", "NULL", "self"] {
        assert!(!is_valid_identifier(bad), "{bad:?} should be invalid");
    }
    assert!(is_identifier_start('a'));
    assert!(is_identifier_start('_'));
    assert!(!is_identifier_start('0'));
    assert!(is_identifier_continue('0'));
    assert!(is_identifier_continue('_'));

    // Every syntactic token in one stream; `<`/`>` survive as plain tokens
    // because no word precedes them (template discovery does not apply).
    let all = "( ) [ ] { } @ : , ; . _ + - * / % ~ ^ & | ! = < > ++ -- += -= *= /= %= ^= &= |= == != <= >= && || << >> <<= >>= ->";
    assert_eq!(
        kinds(all),
        vec![
            p(Punct::LParen),
            p(Punct::RParen),
            p(Punct::LBracket),
            p(Punct::RBracket),
            p(Punct::LBrace),
            p(Punct::RBrace),
            p(Punct::At),
            p(Punct::Colon),
            p(Punct::Comma),
            p(Punct::Semicolon),
            p(Punct::Period),
            p(Punct::Underscore),
            p(Punct::Plus),
            p(Punct::Minus),
            p(Punct::Star),
            p(Punct::Slash),
            p(Punct::Percent),
            p(Punct::Tilde),
            p(Punct::Caret),
            p(Punct::Ampersand),
            p(Punct::Pipe),
            p(Punct::Bang),
            p(Punct::Equal),
            p(Punct::LessThan),
            p(Punct::GreaterThan),
            p(Punct::PlusPlus),
            p(Punct::MinusMinus),
            p(Punct::PlusEqual),
            p(Punct::MinusEqual),
            p(Punct::StarEqual),
            p(Punct::SlashEqual),
            p(Punct::PercentEqual),
            p(Punct::CaretEqual),
            p(Punct::AmpersandEqual),
            p(Punct::PipeEqual),
            p(Punct::EqualEqual),
            p(Punct::BangEqual),
            p(Punct::LessThanEqual),
            p(Punct::GreaterThanEqual),
            p(Punct::AndAnd),
            p(Punct::PipePipe),
            p(Punct::ShiftLeft),
            p(Punct::ShiftRight),
            p(Punct::ShiftLeftEqual),
            p(Punct::ShiftRightEqual),
            p(Punct::Arrow),
        ]
    );

    // Template-list discovery can be switched off: raw `<`, `>`, `>>`.
    let raw = LexOptions {
        template_lists: false,
        ..LexOptions::default()
    };
    assert_eq!(
        tokens_with("array<vec4<f32>>", raw),
        vec![
            w("array"),
            p(Punct::LessThan),
            w("vec4"),
            p(Punct::LessThan),
            w("f32"),
            p(Punct::ShiftRight),
        ],
        "raw mode still folds >> into a shift token; it only disables template discovery"
    );
    assert_eq!(
        kinds("array<vec4<f32>>"),
        vec![
            w("array"),
            p(Punct::TemplateArgsStart),
            w("vec4"),
            p(Punct::TemplateArgsStart),
            w("f32"),
            p(Punct::TemplateArgsEnd),
            p(Punct::TemplateArgsEnd),
        ]
    );

    // Trivia (with doc comments retained as Comment) must reconstruct the
    // source exactly through `Token::text`.
    let src = "a // c\nb /* x */ c\n/// d\nlet y = 1;";
    let trivia = LexOptions {
        include_trivia: true,
        ..LexOptions::default()
    };
    let tokens = lex_with_options(src, trivia).expect("trivia lex");
    let rebuilt: String = tokens.iter().map(|t| t.text(src)).collect();
    assert_eq!(rebuilt, src);
    // The doc comment is a plain Comment when doc comments are not requested.
    assert!(tokens
        .iter()
        .any(|t| t.kind == TokenKind::Comment && t.text(src) == "/// d"));

    // With doc comments on and trivia off, whitespace/comments disappear but
    // the doc comment is a token.
    assert_eq!(
        tokens_with("/// doc\nlet x = 1;", doc_options()),
        vec![
            TokenKind::DocComment("/// doc".to_string()),
            kw(Keyword::Let),
            w("x"),
            p(Punct::Equal),
            ai(1),
            p(Punct::Semicolon),
        ]
    );

    // Spans are byte offsets; `text` recovers the source lexeme.
    let src = "let x = 0x2a;\n  y";
    let tokens = lex(src).expect("lex");
    let x = tokens.iter().find(|t| t.kind == w("x")).unwrap();
    assert_eq!(x.span.text(src), "x");
    assert_eq!(x.span.start, 4);
    assert_eq!(x.span.end, 5);
    let num = tokens.iter().find(|t| t.kind == ai(42)).unwrap();
    assert_eq!(num.span.text(src), "0x2a");
    assert_eq!(x.span.start_position(src), SourcePosition::new(4, 1, 5));
    let y = tokens.last().unwrap();
    assert_eq!(y.span.text(src), "y");
    assert_eq!(y.span.start_position(src), SourcePosition::new(16, 2, 3));
    assert_eq!(y.span.end_position(src), SourcePosition::new(17, 2, 4));

    // position_at: CRLF is one line break, columns count scalar values.
    assert_eq!(position_at("a\nb", 2), SourcePosition::new(2, 2, 1));
    assert_eq!(position_at("a\r\nb", 3), SourcePosition::new(3, 2, 1));
    assert_eq!(position_at("a\r\nb", 2), SourcePosition::new(2, 1, 2));
    assert_eq!(position_at("abc", 1), SourcePosition::new(1, 1, 2));
    assert_eq!(position_at("abc", 99), SourcePosition::new(3, 1, 4));
    let emoji = "é😀x";
    let x_off = "é😀".len();
    assert_eq!(position_at(emoji, x_off), SourcePosition::new(x_off, 1, 3));

    // Lexical errors: invalid character with span + position.
    let err = lex("let x = ¾;").unwrap_err();
    assert_eq!(err.kind, LexErrorKind::InvalidCharacter('¾'));
    assert_eq!(err.span.text("let x = ¾;"), "¾");
    assert_eq!(err.position("let x = ¾;"), SourcePosition::new(8, 1, 9));
    let err = lex("a\nb ¾").unwrap_err();
    assert_eq!(err.kind, LexErrorKind::InvalidCharacter('¾'));
    assert_eq!(err.position("a\nb ¾"), SourcePosition::new(4, 2, 3));

    // Unterminated block comment and string literal.
    let err = lex("a /* b").unwrap_err();
    assert_eq!(err.kind, LexErrorKind::UnterminatedBlockComment);
    assert_eq!(err.span.text("a /* b"), "/* b");
    let err = lex("var x = \"oops").unwrap_err();
    assert_eq!(err.kind, LexErrorKind::UnterminatedStringLiteral);
    assert_eq!(err.span.text("var x = \"oops"), "\"oops");

    // Invalid number: error span covers the consumed literal prefix.
    let err = lex("1e").unwrap_err();
    assert_eq!(err.kind, LexErrorKind::InvalidNumber(NumberError::Invalid));
    assert_eq!(err.span.text("1e"), "1e");
    let err = lex("00").unwrap_err();
    assert_eq!(err.kind, LexErrorKind::InvalidNumber(NumberError::Invalid));
    assert_eq!(err.span.text("00"), "00");
    let err = lex("0xg").unwrap_err();
    assert_eq!(err.kind, LexErrorKind::InvalidNumber(NumberError::Invalid));
    assert_eq!(err.span.text("0xg"), "0x");
    let err = lex("0x1p+q").unwrap_err();
    assert_eq!(err.kind, LexErrorKind::InvalidNumber(NumberError::Invalid));
    assert_eq!(err.span.text("0x1p+q"), "0x1p+");
    let err = lex("1e400").unwrap_err();
    assert_eq!(
        err.kind,
        LexErrorKind::InvalidNumber(NumberError::NotRepresentable)
    );

    // Empty input -> no tokens; lexer streaming and sticky errors.
    assert!(lex("").unwrap().is_empty());
    assert!(lex("   \n\t").unwrap().is_empty());
    let mut lx = Lexer::new("let x");
    assert_eq!(lx.next_token().unwrap().unwrap().kind, kw(Keyword::Let));
    assert_eq!(lx.next_token().unwrap().unwrap().kind, w("x"));
    assert!(lx.next_token().unwrap().is_none());
    let mut lx = Lexer::new("¾");
    assert_eq!(
        lx.next_token().unwrap_err().kind,
        LexErrorKind::InvalidCharacter('¾')
    );
    assert_eq!(
        lx.next_token().unwrap_err().kind,
        LexErrorKind::InvalidCharacter('¾'),
        "lexical errors are sticky"
    );
}

// ===========================================================================
// 4. pass_query.rs — render-pass state machine
// ===========================================================================

fn all() -> QueryFeatureToggles {
    QueryFeatureToggles::ALL
}

fn qr(id: u64, ty: QueryType, count: u32) -> QuerySetRef {
    QuerySetRef::from_type_count(id, ty, count)
}

fn ptw(
    set: QuerySetRef,
    begin: Option<u32>,
    end: Option<u32>,
) -> PassQueryTimestampWrites {
    PassQueryTimestampWrites::new(set, begin, end)
}

fn occl_query() -> QuerySetRef {
    qr(1, QueryType::Occlusion, 4)
}

fn ts_query(id: u64) -> QuerySetRef {
    qr(id, QueryType::Timestamp, 4)
}

fn ps_query(id: u64) -> QuerySetRef {
    qr(
        id,
        QueryType::PipelineStatistics(PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS),
        2,
    )
}

#[test]
fn pass_query_render_state_machine_probes() {
    // Occlusion: begin marks the slot, a second begin clears the active slot
    // and reports AlreadyStarted (after marking the new slot); end with no
    // active query is AlreadyStopped; a used slot cannot be begun again.
    let occ = occl_query();
    let mut st = PassQueryState::new_render(all(), Some(occ)).expect("render state");
    assert_eq!(st.kind(), PassKind::Render);
    assert!(st.begin_occlusion_query(0).is_ok());
    assert_eq!(
        st.active_occlusion_query(),
        Some(ActiveQuery {
            query_set: occ,
            query_index: 0
        })
    );
    assert_eq!(
        st.begin_occlusion_query(1),
        Err(PassQueryError::QueryUse(QueryUseError::AlreadyStarted {
            active_query_index: 0,
            new_query_index: 1
        }))
    );
    assert_eq!(
        st.active_occlusion_query(),
        None,
        "the old active query is taken before AlreadyStarted is returned"
    );
    assert_eq!(
        st.end_occlusion_query(),
        Err(PassQueryError::QueryUse(QueryUseError::AlreadyStopped))
    );
    assert_eq!(
        st.begin_occlusion_query(0),
        Err(PassQueryError::QueryUse(
            QueryUseError::UsedTwiceInsideRenderpass { query_index: 0 }
        )),
        "slot 0 was marked by the first begin"
    );
    assert_eq!(st.used_query_count(&occ), 2, "slots 0 and 1 are marked");
    assert_eq!(st.used_query_set_count(), 1);

    // No occlusion query set attached -> MissingOcclusionQuerySet, before any
    // used-map interaction.
    let mut st = PassQueryState::new_render(all(), None).expect("no set is fine");
    assert_eq!(
        st.begin_occlusion_query(0),
        Err(PassQueryError::MissingOcclusionQuerySet)
    );
    assert_eq!(
        st.end_occlusion_query(),
        Err(PassQueryError::QueryUse(QueryUseError::AlreadyStopped))
    );

    // A non-occlusion set at pass creation is rejected like fill_arc_desc.
    let ts = ts_query(2);
    assert_eq!(
        PassQueryState::new_render(all(), Some(ts)),
        Err(PassQueryError::QueryUse(QueryUseError::IncompatibleType {
            set_type: SimplifiedQueryType::Timestamp,
            query_type: SimplifiedQueryType::Occlusion,
        }))
    );

    // fill_arc_desc order: timestamp writes are validated before the
    // occlusion query-set type check.
    let equal = ptw(ts, Some(0), Some(0));
    assert_eq!(
        PassQueryState::new_render_with_timestamp_writes(all(), Some(ts), Some(equal)),
        Err(PassQueryError::TimestampWrites(
            TimestampWritesError::IndicesEqual { idx: 0 }
        ))
    );

    // Pass timestamp writes mark beginning and end slots in the render map;
    // a later in-pass timestamp/begin on the same set+index is UsedTwice.
    let ts5 = ts_query(5);
    let mut st = PassQueryState::new_render_with_timestamp_writes(
        all(),
        None,
        Some(ptw(ts5, Some(0), Some(2))),
    )
    .expect("valid timestamp writes");
    assert_eq!(st.used_query_count(&ts5), 2);
    assert_eq!(
        st.write_timestamp(&ts5, 0),
        Err(PassQueryError::QueryUse(
            QueryUseError::UsedTwiceInsideRenderpass { query_index: 0 }
        ))
    );
    assert!(st.write_timestamp(&ts5, 1).is_ok());
    assert_eq!(
        st.write_timestamp(&ts5, 1),
        Err(PassQueryError::QueryUse(
            QueryUseError::UsedTwiceInsideRenderpass { query_index: 1 }
        ))
    );
    // A distinct set with the same type/count but a different id is separate.
    let ts6 = ts_query(6);
    assert!(st.write_timestamp(&ts6, 0).is_ok());

    // apply_pass_timestamp_writes: an invalid write marks nothing; a valid
    // one marks both indices and re-applying ignores the already-set flags.
    let mut st = PassQueryState::new_render(all(), None).expect("render state");
    assert_eq!(
        st.apply_pass_timestamp_writes(&ptw(ts5, Some(0), Some(0))),
        Err(PassQueryError::TimestampWrites(
            TimestampWritesError::IndicesEqual { idx: 0 }
        ))
    );
    assert_eq!(st.used_query_count(&ts5), 0);
    assert!(st.apply_pass_timestamp_writes(&ptw(ts5, Some(0), None)).is_ok());
    assert_eq!(st.used_query_count(&ts5), 1);
    assert!(st.apply_pass_timestamp_writes(&ptw(ts5, Some(0), None)).is_ok());
    assert_eq!(st.used_query_count(&ts5), 1);

    // In-pass write_timestamp gates: upstream requires
    // TIMESTAMP_QUERY_INSIDE_PASSES; the port additionally re-checks
    // TIMESTAMP_QUERY for unvalidated query sets (documented port addition).
    let ts7 = ts_query(7);
    let only_query = QueryFeatureToggles {
        timestamp_query: true,
        ..QueryFeatureToggles::NONE
    };
    let only_passes = QueryFeatureToggles {
        timestamp_query_inside_passes: true,
        ..QueryFeatureToggles::NONE
    };
    let mut st = PassQueryState::new_render(only_query, None).expect("render state");
    assert_eq!(
        st.write_timestamp(&ts7, 0),
        Err(PassQueryError::MissingFeatures(
            QueryFeature::TimestampQueryInsidePasses
        ))
    );
    let mut st = PassQueryState::new_render(only_passes, None).expect("render state");
    assert_eq!(
        st.write_timestamp(&ts7, 0),
        Err(PassQueryError::MissingFeatures(
            QueryFeature::TimestampQuery
        )),
        "port addition: inside_passes without timestamp_query is rejected"
    );

    // write_timestamp: bounds -> mark -> type. The mark is kept after a type
    // failure; an out-of-bounds use marks nothing.
    let mut st = PassQueryState::new_render(all(), None).expect("render state");
    let ts8 = ts_query(8);
    assert_eq!(
        st.write_timestamp(&ts8, 4),
        Err(PassQueryError::QueryUse(QueryUseError::OutOfBounds {
            query_index: 4,
            query_set_size: 4
        }))
    );
    assert_eq!(st.used_query_count(&ts8), 0, "out of bounds never marks");

    let mut st = PassQueryState::new_render(all(), Some(occl_query())).expect("render state");
    assert_eq!(
        st.write_timestamp(&occl_query(), 0),
        Err(PassQueryError::QueryUse(QueryUseError::IncompatibleType {
            set_type: SimplifiedQueryType::Occlusion,
            query_type: SimplifiedQueryType::Timestamp,
        }))
    );
    assert_eq!(
        st.used_query_count(&occl_query()),
        1,
        "the mark survives the type failure"
    );
    assert_eq!(
        st.write_timestamp(&occl_query(), 0),
        Err(PassQueryError::QueryUse(
            QueryUseError::UsedTwiceInsideRenderpass { query_index: 0 }
        ))
    );
}

// ===========================================================================
// 5. pass_query.rs — compute pass, finish order, timestamp-write gates
// ===========================================================================

#[test]
fn pass_query_compute_and_pass_finish_probes() {
    let ts = ts_query(2);
    let ps = ps_query(3);
    let occ = occl_query();

    // Compute pass: no occlusion API, no used-query map, no MissingEnd check
    // at finish (pinned upstream encode_compute_pass has none).
    let mut cp = PassQueryState::new_compute(all());
    assert_eq!(cp.kind(), PassKind::Compute);
    assert_eq!(
        cp.begin_occlusion_query(0),
        Err(PassQueryError::OcclusionQueryNotSupportedInComputePass)
    );
    assert_eq!(
        cp.end_occlusion_query(),
        Err(PassQueryError::OcclusionQueryNotSupportedInComputePass)
    );
    assert!(cp.write_timestamp(&ts, 0).is_ok());
    assert!(
        cp.write_timestamp(&ts, 0).is_ok(),
        "compute write_timestamp has no used-query map"
    );
    assert_eq!(cp.used_query_count(&ts), 0);
    assert_eq!(cp.used_query_set_count(), 0);

    assert!(cp.begin_pipeline_statistics_query(&ps, 0).is_ok());
    assert_eq!(
        cp.begin_pipeline_statistics_query(&ps, 0),
        Err(PassQueryError::QueryUse(QueryUseError::AlreadyStarted {
            active_query_index: 0,
            new_query_index: 0
        }))
    );
    assert_eq!(
        cp.active_pipeline_statistics_query(),
        None,
        "AlreadyStarted takes/clears the old active query"
    );
    assert_eq!(
        cp.end_pipeline_statistics_query(),
        Err(PassQueryError::QueryUse(QueryUseError::AlreadyStopped))
    );
    assert!(cp.begin_pipeline_statistics_query(&ps, 1).is_ok());
    assert_eq!(
        cp.finish(),
        Ok(()),
        "pinned upstream compute pass has no MissingEnd check"
    );
    assert_eq!(
        cp.active_pipeline_statistics_query(),
        Some(ActiveQuery {
            query_set: ps,
            query_index: 1
        })
    );
    assert!(cp.end_pipeline_statistics_query().is_ok());
    assert_eq!(cp.finish(), Ok(()));
    // Type mismatch on compute: no mark is written.
    assert_eq!(
        cp.begin_pipeline_statistics_query(&ts, 0),
        Err(PassQueryError::QueryUse(QueryUseError::IncompatibleType {
            set_type: SimplifiedQueryType::Timestamp,
            query_type: SimplifiedQueryType::PipelineStatistics,
        }))
    );
    assert_eq!(cp.used_query_count(&ts), 0);
    assert_eq!(cp.used_query_set_count(), 0);

    // Compute pass timestamp writes validate but mark nothing: the same slot
    // may be written in-pass afterwards.
    let mut cpw = PassQueryState::new_compute_with_timestamp_writes(
        all(),
        Some(ptw(ts, Some(0), Some(1))),
    )
    .expect("valid compute timestamp writes");
    assert_eq!(cpw.used_query_set_count(), 0);
    assert!(cpw.write_timestamp(&ts, 0).is_ok());
    assert!(cpw.write_timestamp(&ts, 0).is_ok());
    assert_eq!(
        PassQueryState::new_compute_with_timestamp_writes(
            all(),
            Some(ptw(ts, Some(0), Some(0)))
        ),
        Err(PassQueryError::TimestampWrites(
            TimestampWritesError::IndicesEqual { idx: 0 }
        ))
    );
    assert_eq!(
        PassQueryState::new_compute_with_timestamp_writes(
            all(),
            Some(ptw(ts, None, None))
        ),
        Err(PassQueryError::TimestampWrites(
            TimestampWritesError::IndicesMissing
        ))
    );

    // Render finish: occlusion MissingEnd first, then pipeline statistics.
    let mut r = PassQueryState::new_render(all(), Some(occ)).expect("render");
    assert!(r.begin_occlusion_query(0).is_ok());
    assert!(r.begin_pipeline_statistics_query(&ps, 0).is_ok());
    assert_eq!(
        r.finish(),
        Err(PassQueryError::QueryUse(QueryUseError::MissingEnd {
            query_type: SimplifiedQueryType::Occlusion
        }))
    );
    assert!(r.end_occlusion_query().is_ok());
    assert_eq!(
        r.finish(),
        Err(PassQueryError::QueryUse(QueryUseError::MissingEnd {
            query_type: SimplifiedQueryType::PipelineStatistics
        }))
    );
    assert!(r.end_pipeline_statistics_query().is_ok());
    assert_eq!(r.finish(), Ok(()));

    // Ending the other kind leaves the active query untouched.
    let mut r = PassQueryState::new_render(all(), Some(occ)).expect("render");
    assert!(r.begin_pipeline_statistics_query(&ps, 1).is_ok());
    assert_eq!(
        r.end_occlusion_query(),
        Err(PassQueryError::QueryUse(QueryUseError::AlreadyStopped))
    );
    assert_eq!(
        r.active_pipeline_statistics_query(),
        Some(ActiveQuery {
            query_set: ps,
            query_index: 1
        })
    );

    // Render begin_pipeline_statistics_query with a timestamp set marks the
    // slot before the type comparison and keeps the mark.
    let mut r = PassQueryState::new_render(all(), None).expect("render");
    assert_eq!(
        r.begin_pipeline_statistics_query(&ts, 0),
        Err(PassQueryError::QueryUse(QueryUseError::IncompatibleType {
            set_type: SimplifiedQueryType::Timestamp,
            query_type: SimplifiedQueryType::PipelineStatistics,
        }))
    );
    assert_eq!(r.used_query_count(&ts), 1);

    // Pass timestamp writes require TIMESTAMP_QUERY; inside-passes alone is
    // not enough (upstream validate_pass_timestamp_writes).
    let only_passes = QueryFeatureToggles {
        timestamp_query_inside_passes: true,
        ..QueryFeatureToggles::NONE
    };
    let mut r = PassQueryState::new_render(only_passes, None).expect("render");
    assert_eq!(
        r.apply_pass_timestamp_writes(&ptw(ts, Some(0), Some(1))),
        Err(PassQueryError::MissingFeatures(
            QueryFeature::TimestampQuery
        ))
    );
    assert_eq!(r.used_query_count(&ts), 0);
}

// ===========================================================================
// 6. pipeline_limits.rs
// ===========================================================================

fn vertex_uniform(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::VERTEX,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn vertex_storage(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::VERTEX,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_layout_info(
    layouts: Vec<Option<BindGroupLayoutSummary>>,
) -> PipelineLayoutInfo {
    let desc = PipelineLayoutDescriptor::new(layouts, 0);
    validate_pipeline_layout(&desc, &PipelineLayoutValidationContext::default())
        .expect("pipeline layout")
}

/// Three layout slots: [two vertex buffers, None, empty] -> len 3,
/// vertex-stage buffers/accel count 2.
fn info3() -> PipelineLayoutInfo {
    let two = BindGroupLayoutSummary::from_entries(vec![
        vertex_uniform(0),
        vertex_storage(1),
    ]);
    make_layout_info(vec![
        Some(two),
        None,
        Some(BindGroupLayoutSummary::empty()),
    ])
}

fn info1() -> PipelineLayoutInfo {
    make_layout_info(vec![Some(BindGroupLayoutSummary::from_entries(vec![
        vertex_uniform(0),
    ]))])
}

#[test]
fn pipeline_limits_order_boundaries_and_totalization_probes() {
    let info = info3();
    // Upstream's pipeline_layout.bind_group_layouts.len() includes None and
    // empty slots; the vertex-stage count is the merged validator's count (2).
    assert_eq!(info.bind_group_layouts.len(), 3);
    assert_eq!(info.buffers_and_acceleration_structures_in_vertex_stage, 2);

    // Equality is allowed at both limits (3 + 2 = 5; 2 + 2 = 4).
    let mut limits = Limits::defaults();
    limits.max_bind_groups_plus_vertex_buffers = 5;
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 4;
    let ctx = PipelineLimitsContext::new(limits.clone());
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&info, 2, &ctx),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 5,
            buffers_and_acceleration_structures_in_vertex_stage: 4,
        })
    );

    // Check 1 first: 3 + 3 = 6 > 5.
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&info, 3, &ctx),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: 6,
            limit: 5
        })
    );

    // Check 2: with the first limit raised, 2 + 3 = 5 > 4.
    let mut limits2 = Limits::defaults();
    limits2.max_bind_groups_plus_vertex_buffers = 100;
    limits2.max_buffers_and_acceleration_structures_per_shader_stage = 4;
    assert_eq!(
        validate_vertex_pipeline_resource_limits(
            &info,
            3,
            &PipelineLimitsContext::new(limits2.clone())
        ),
        Err(
            PipelineLimitsError::TooManyBuffersAndAccelerationStructuresInVertexStage {
                given: 5,
                limit: 4
            }
        )
    );
    // strict_webgpu_compliance skips only the second check.
    assert_eq!(
        validate_vertex_pipeline_resource_limits(
            &info,
            3,
            &PipelineLimitsContext::new(limits2.clone()).with_strict_webgpu_compliance(true)
        ),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 6,
            buffers_and_acceleration_structures_in_vertex_stage: 5,
        })
    );
    let mut strict_first = Limits::defaults();
    strict_first.max_bind_groups_plus_vertex_buffers = 1;
    assert_eq!(
        validate_vertex_pipeline_resource_limits(
            &info,
            0,
            &PipelineLimitsContext::new(strict_first.clone()).with_strict_webgpu_compliance(true)
        ),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: 3,
            limit: 1
        }),
        "strict compliance does not skip the bind-groups-plus-vertex-buffers check"
    );

    // Mesh-shader pipelines skip both checks entirely, even with zero limits.
    let zero_limits = Limits::defaults();
    let mut z = zero_limits.clone();
    z.max_bind_groups_plus_vertex_buffers = 0;
    z.max_buffers_and_acceleration_structures_per_shader_stage = 0;
    assert_eq!(
        validate_render_pipeline_resource_limits(
            &info,
            PipelineVertexProcessor::Mesh,
            &PipelineLimitsContext::new(z.clone())
        ),
        Ok(None)
    );
    // The Vertex processor wrapper applies the checks.
    assert_eq!(
        validate_render_pipeline_resource_limits(
            &info,
            PipelineVertexProcessor::Vertex {
                vertex_buffer_count: 0
            },
            &PipelineLimitsContext::new(z.clone())
        ),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: 3,
            limit: 0
        })
    );
    assert_eq!(
        validate_render_pipeline_resource_limits(
            &info,
            PipelineVertexProcessor::Vertex {
                vertex_buffer_count: 2
            },
            &PipelineLimitsContext::new(limits.clone())
        ),
        Ok(Some(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 5,
            buffers_and_acceleration_structures_in_vertex_stage: 4,
        }))
    );

    // Documented totalization: the first sum clamps at u32::MAX (upstream's
    // `u32::try_from(..).unwrap()` would panic for a synthetic 1 + u32::MAX);
    // the second uses saturating_add like upstream.
    let one = info1();
    assert_eq!(one.bind_group_layouts.len(), 1);
    let mut sat = Limits::defaults();
    sat.max_bind_groups_plus_vertex_buffers = u32::MAX;
    sat.max_buffers_and_acceleration_structures_per_shader_stage = u32::MAX;
    let counts =
        validate_vertex_pipeline_resource_limits(&one, u32::MAX, &PipelineLimitsContext::new(sat.clone()))
            .expect("saturated given == limit passes");
    assert_eq!(counts.bind_groups_plus_vertex_buffers, u32::MAX);
    assert_eq!(
        counts.buffers_and_acceleration_structures_in_vertex_stage,
        u32::MAX
    );
    let mut low_bg = sat.clone();
    low_bg.max_bind_groups_plus_vertex_buffers = u32::MAX - 1;
    assert_eq!(
        validate_vertex_pipeline_resource_limits(
            &one,
            u32::MAX,
            &PipelineLimitsContext::new(low_bg)
        ),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: u32::MAX,
            limit: u32::MAX - 1
        })
    );
    let mut low_buf = sat.clone();
    low_buf.max_buffers_and_acceleration_structures_per_shader_stage = u32::MAX - 1;
    assert_eq!(
        validate_vertex_pipeline_resource_limits(
            &one,
            u32::MAX,
            &PipelineLimitsContext::new(low_buf)
        ),
        Err(
            PipelineLimitsError::TooManyBuffersAndAccelerationStructuresInVertexStage {
                given: u32::MAX,
                limit: u32::MAX - 1
            }
        )
    );
}

// ===========================================================================
// 7. command.rs — mesh/task additions
// ===========================================================================

fn mesh_ctx(
    mesh_dim: u32,
    mesh_total: u32,
    task_dim: u32,
    task_total: u32,
    mv_limit: u32,
) -> CommandStateContext {
    let mut limits = Limits::defaults();
    limits.max_mesh_workgroups_per_dimension = mesh_dim;
    limits.max_mesh_workgroup_total_count = mesh_total;
    limits.max_task_workgroups_per_dimension = task_dim;
    limits.max_task_workgroup_total_count = task_total;
    limits.max_mesh_multiview_view_count = mv_limit;
    let mut ctx = CommandStateContext::default();
    ctx.limits = limits;
    ctx
}

#[test]
fn command_mesh_task_probes() {
    assert_eq!(
        get_src_stride_of_indirect_args(DrawCommandFamily::DrawMeshTasks),
        12
    );

    // Mesh multiview gate: None always passes; a mask needs both the
    // capability and highest_view_index < max_mesh_multiview_view_count;
    // missing feature and out-of-range index give the same error. Some(0) is
    // a port totalization of upstream's NonZeroU32 (treated as None).
    let plain = CommandStateContext::default();
    assert_eq!(validate_mesh_draw_multiview(None, &plain), Ok(()));
    assert_eq!(validate_mesh_draw_multiview(Some(0), &plain), Ok(()));
    assert_eq!(
        validate_mesh_draw_multiview(Some(1), &plain),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 0,
            max_multiviews: 0
        })
    );
    let mut mc = mesh_ctx(4, 8, 2, 3, 2);
    mc.capabilities.experimental_mesh_shader_multiview = true;
    assert_eq!(validate_mesh_draw_multiview(Some(0), &mc), Ok(()));
    assert_eq!(validate_mesh_draw_multiview(Some(1), &mc), Ok(()));
    assert_eq!(validate_mesh_draw_multiview(Some(2), &mc), Ok(()));
    assert_eq!(
        validate_mesh_draw_multiview(Some(4), &mc),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 2,
            max_multiviews: 2
        })
    );

    // draw_mesh_tasks: multiview gate before workgroup limits; mesh-only uses
    // the mesh pair, has_task_shader uses the task pair.
    assert_eq!(validate_draw_mesh_tasks([4, 1, 2], false, None, &mc), Ok(8));
    assert_eq!(validate_draw_mesh_tasks([2, 1, 1], true, None, &mc), Ok(2));
    assert_eq!(
        validate_draw_mesh_tasks([3, 1, 1], true, None, &mc),
        Err(CommandStateError::InvalidWorkgroupSize(
            InvalidWorkgroupSizeError::LimitExceeded {
                dimensions: [3, 1, 1],
                per_dimension_limits: [2, 2, 2],
                per_dimension_limits_desc: "max_task_mesh_workgroups_per_dimension",
                total: 3,
                total_limit: 3,
                total_limit_desc: "max_task_mesh_workgroup_total_count",
            }
        ))
    );
    assert_eq!(
        validate_draw_mesh_tasks([4, 4, 1], false, None, &mc),
        Err(CommandStateError::InvalidWorkgroupSize(
            InvalidWorkgroupSizeError::LimitExceeded {
                dimensions: [4, 4, 1],
                per_dimension_limits: [4, 4, 4],
                per_dimension_limits_desc: "max_task_mesh_workgroups_per_dimension",
                total: 16,
                total_limit: 8,
                total_limit_desc: "max_task_mesh_workgroup_total_count",
            }
        ))
    );
    assert_eq!(
        validate_draw_mesh_tasks([5, 1, 1], false, None, &mc),
        Err(CommandStateError::InvalidWorkgroupSize(
            InvalidWorkgroupSizeError::LimitExceeded {
                dimensions: [5, 1, 1],
                per_dimension_limits: [4, 4, 4],
                per_dimension_limits_desc: "max_task_mesh_workgroups_per_dimension",
                total: 5,
                total_limit: 8,
                total_limit_desc: "max_task_mesh_workgroup_total_count",
            }
        ))
    );
    // Defaults: all four limits are 0 -> [0,0,0] passes, any nonzero dim fails.
    let zero_ctx = CommandStateContext::default();
    assert_eq!(validate_draw_mesh_tasks([0, 0, 0], false, None, &zero_ctx), Ok(0));
    assert_eq!(
        validate_draw_mesh_tasks([1, 0, 0], false, None, &zero_ctx),
        Err(CommandStateError::InvalidWorkgroupSize(
            InvalidWorkgroupSizeError::LimitExceeded {
                dimensions: [1, 0, 0],
                per_dimension_limits: [0, 0, 0],
                per_dimension_limits_desc: "max_task_mesh_workgroups_per_dimension",
                total: 0,
                total_limit: 0,
                total_limit_desc: "max_task_mesh_workgroup_total_count",
            }
        )),
        "the total is saturating and can be 0 while a dimension already exceeds its limit"
    );
    // Multiview gate is checked before the workgroup limit.
    let off = mesh_ctx(4, 8, 2, 3, 2);
    assert_eq!(
        validate_draw_mesh_tasks([9, 9, 9], false, Some(1), &off),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 0,
            max_multiviews: 2
        })
    );

    // WorkgroupSizeCheck: saturating total, <= boundaries, zero allowed.
    let ok_check = WorkgroupSizeCheck {
        dimensions: [u32::MAX, u32::MAX, 2],
        per_dimension_limits: [u32::MAX; 3],
        per_dimension_limits_desc: "d",
        total_limit: u32::MAX,
        total_limit_desc: "t",
    };
    assert_eq!(ok_check.check_and_compute_total_invocations(), Ok(u32::MAX));
    let z_check = WorkgroupSizeCheck {
        dimensions: [0, 5, 7],
        per_dimension_limits: [4; 3],
        per_dimension_limits_desc: "d",
        total_limit: 2,
        total_limit_desc: "t",
    };
    assert!(z_check.check_and_compute_total_invocations().is_err());

    // Mesh/task indirect: mesh multiview gate first, then the common indirect
    // checks with a 12-byte stride.
    let ind = BufferUsages::INDIRECT;
    let mut ic = mesh_ctx(4, 8, 2, 3, 2);
    ic.capabilities = CommandStateCapabilities::all();
    ic.downlevel = DownlevelFlags::INDIRECT_EXECUTION;
    let meta12 = BufferMetadata::new(12, ind);
    let info = validate_draw_mesh_tasks_indirect(&meta12, 0, None, &ic).expect("mesh indirect");
    assert_eq!(info.family, DrawCommandFamily::DrawMeshTasks);
    assert_eq!(info.stride, 12);
    assert_eq!(info.args_size, 12);
    assert_eq!(info.count, 1);
    let multi = validate_multi_draw_mesh_tasks_indirect(&meta12, 0, 1, None, &ic)
        .expect("multi mesh indirect");
    assert_eq!(multi.stride, 12);
    assert_eq!(multi.count, 1);

    // Missing capability/limits: mask error wins over downlevel/usage.
    let empty_buf = BufferMetadata::new(0, BufferUsages::empty());
    assert_eq!(
        validate_draw_mesh_tasks_indirect(&empty_buf, 1, Some(1), &off),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 0,
            max_multiviews: 2
        })
    );
    assert_eq!(
        validate_draw_mesh_tasks_indirect(&empty_buf, 1, None, &off),
        Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );
    // 12-byte bound.
    assert_eq!(
        validate_draw_mesh_tasks_indirect(&BufferMetadata::new(11, ind), 0, None, &ic),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 0,
            args_size: 12,
            buffer_size: 11
        })
    );
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect(&BufferMetadata::new(23, ind), 0, 2, None, &ic),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 2,
            offset: 0,
            args_size: 24,
            buffer_size: 23
        })
    );

    // Mesh count variant: mesh gate before MULTI_DRAW_INDIRECT_COUNT; with no
    // mask it needs the capability; then 12-byte args and the 4-byte count.
    let count_buf = BufferMetadata::new(4, ind);
    let off = mesh_ctx(4, 8, 2, 3, 2);
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &meta12,
            0,
            &count_buf,
            0,
            1,
            Some(1),
            &off
        ),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 0,
            max_multiviews: 2
        })
    );
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(&meta12, 0, &count_buf, 0, 1, None, &off),
        Err(CommandStateError::MissingCapability(
            CommandCapability::MultiDrawIndirectCount
        ))
    );
    let okc = validate_multi_draw_mesh_tasks_indirect_count(
        &BufferMetadata::new(24, ind),
        0,
        &count_buf,
        0,
        2,
        None,
        &ic,
    )
    .expect("mesh count valid");
    assert_eq!(okc.family, DrawCommandFamily::DrawMeshTasks);
    assert_eq!(okc.stride, 12);
    assert_eq!(okc.args_size, 24);
    assert_eq!(okc.count_bytes, 4);
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &BufferMetadata::new(24, ind),
            0,
            &BufferMetadata::new(3, ind),
            0,
            2,
            None,
            &ic
        ),
        Err(CommandStateError::IndirectCountBufferOverrun {
            begin_count_offset: 0,
            count_bytes: 4,
            count_buffer_size: 3
        })
    );
}

// ===========================================================================
// 8. wgsl_parser.rs — module structure, types, entry points
// ===========================================================================

fn parse_ok(source: &str) -> wgpu_rattle::wgsl_parser::Module {
    match parse_module(source) {
        Ok(module) => module,
        Err(error) => panic!("parse_module failed: {error:?}\n--- source ---\n{source}"),
    }
}

fn expr_ok(source: &str) -> Expr {
    match parse_expression(source) {
        Ok(expr) => expr,
        Err(error) => panic!("parse_expression({source:?}) failed: {error:?}"),
    }
}

fn expr_err(source: &str) -> wgpu_rattle::wgsl_parser::ParseError {
    match parse_expression(source) {
        Ok(expr) => panic!("parse_expression({source:?}) unexpectedly ok: {expr:?}"),
        Err(error) => error,
    }
}

fn type_ok(source: &str) -> TypeKind {
    match parse_type(source) {
        Ok(ty) => ty.kind,
        Err(error) => panic!("parse_type({source:?}) failed: {error:?}"),
    }
}

fn binary(e: &Expr) -> (BinaryOp, &Expr, &Expr) {
    match &e.kind {
        ExprKind::Binary { op, left, right } => (*op, left.as_ref(), right.as_ref()),
        other => panic!("expected binary, got {other:?}"),
    }
}

fn lit_num(e: &Expr) -> Number {
    match &e.kind {
        ExprKind::Literal(Literal::Number(n)) => *n,
        other => panic!("expected number literal, got {other:?}"),
    }
}

fn ident_name(e: &Expr) -> &str {
    match &e.kind {
        ExprKind::Ident { name, .. } => name.as_str(),
        other => panic!("expected identifier, got {other:?}"),
    }
}

#[test]
fn wgsl_parser_module_and_types_probes() {
    let src = r#"struct VertexOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
}
alias Vec4 = vec4<f32>;
@group(0) @binding(0) var<uniform> params: array<vec4<f32>, 4>;
const N: u32 = 4u;
override scale: f32 = 1.0;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  var out: VertexOut;
  out.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  return out.pos;
}
@fragment fn fs(@location(0) c: vec4<f32>) -> @location(0) vec4<f32> { return c; }
@compute @workgroup_size(8, 4, 2) fn cs() { }
"#;
    let m = parse_ok(src);
    assert_eq!(m.items.len(), 8);
    assert_eq!(m.span.text(src), src);

    let st = m.find_struct("VertexOut").expect("struct");
    assert_eq!(st.members.len(), 2);
    assert_eq!(st.members[0].name, "pos");
    assert!(st.members[0].attributes[0].is("builtin"));
    assert_eq!(ident_name(st.members[0].attributes[0].arg(0).unwrap()), "position");
    match &st.members[0].ty.kind {
        TypeKind::Vector { size, element } => {
            assert_eq!(*size, 4);
            assert_eq!(element.kind, TypeKind::Scalar(Scalar::F32));
        }
        other => panic!("pos: {other:?}"),
    }
    assert!(st.members[1].attributes[0].is("location"));
    assert_eq!(st.members[1].name, "color");

    let alias = match &m.items[1] {
        ModuleItem::Alias(a) => a,
        other => panic!("alias item: {other:?}"),
    };
    assert_eq!(alias.name, "Vec4");
    assert!(matches!(&alias.ty.kind, TypeKind::Vector { size: 4, .. }));
    assert_eq!(&src[alias.span.start..alias.span.end], "alias Vec4 = vec4<f32>");

    let var = m.find_global_var("params").expect("global var");
    assert_eq!(var.address_space.as_deref(), Some("uniform"));
    assert_eq!(var.access_mode, None);
    assert_eq!(var.attributes.len(), 2);
    assert!(var.attributes[0].is("group"));
    assert_eq!(lit_num(var.attributes[0].arg(0).unwrap()), Number::AbstractInt(0));
    assert!(var.attributes[1].is("binding"));
    match &var.ty.as_ref().unwrap().kind {
        TypeKind::Array { element, count } => {
            match &element.kind {
                TypeKind::Vector { size, element } => {
                    assert_eq!(*size, 4);
                    assert_eq!(element.kind, TypeKind::Scalar(Scalar::F32));
                }
                other => panic!("array element: {other:?}"),
            }
            assert_eq!(lit_num(count.as_ref().unwrap()), Number::AbstractInt(4));
        }
        other => panic!("params type: {other:?}"),
    }

    let c = match &m.items[3] {
        ModuleItem::Const(c) => c,
        other => panic!("const item: {other:?}"),
    };
    assert_eq!(c.name, "N");
    assert_eq!(c.ty.as_ref().unwrap().kind, TypeKind::Scalar(Scalar::U32));
    assert_eq!(lit_num(&c.init), Number::U32(4));

    let ov = match &m.items[4] {
        ModuleItem::Override(o) => o,
        other => panic!("override item: {other:?}"),
    };
    assert_eq!(ov.name, "scale");
    assert_eq!(ov.ty.as_ref().unwrap().kind, TypeKind::Scalar(Scalar::F32));
    assert!(matches!(lit_num(ov.init.as_ref().unwrap()), Number::AbstractFloat(v) if v == 1.0));

    // Entry points: order, stages, workgroup_size arguments.
    let eps = m.entry_points();
    assert_eq!(eps.len(), 3);
    assert_eq!(eps[0].name, "vs");
    assert_eq!(eps[0].stage, ShaderStage::Vertex);
    assert!(eps[0].workgroup_size.is_none());
    assert_eq!(eps[1].name, "fs");
    assert_eq!(eps[1].stage, ShaderStage::Fragment);
    assert_eq!(eps[2].name, "cs");
    assert_eq!(eps[2].stage, ShaderStage::Compute);
    let wg = eps[2].workgroup_size.as_ref().expect("workgroup_size");
    assert_eq!(lit_num(&wg.x), Number::AbstractInt(8));
    assert_eq!(lit_num(wg.y.as_ref().unwrap()), Number::AbstractInt(4));
    assert_eq!(lit_num(wg.z.as_ref().unwrap()), Number::AbstractInt(2));

    // Function shapes: parameter/result attributes, spans, find_function.
    let vs = m.find_function("vs").expect("vs");
    assert_eq!(vs.params.len(), 1);
    assert!(vs.params[0].attributes[0].is("builtin"));
    assert_eq!(ident_name(vs.params[0].attributes[0].arg(0).unwrap()), "vertex_index");
    let res = vs.result.as_ref().expect("result");
    assert!(res.attributes[0].is("builtin"));
    assert_eq!(ident_name(res.attributes[0].arg(0).unwrap()), "position");
    assert!(matches!(&res.ty.kind, TypeKind::Vector { size: 4, .. }));
    assert_eq!(&src[vs.span.start..vs.span.start + 7], "@vertex", "decl span starts at the attribute");
    assert_eq!(&src[vs.body.span.start..vs.body.span.start + 1], "{");
    assert_eq!(&src[vs.body.span.end - 1..vs.body.span.end], "}");
    let fs = m.find_function("fs").expect("fs");
    assert_eq!(fs.params[0].name, "c");
    assert!(fs.result.as_ref().unwrap().attributes[0].is("location"));
    assert_eq!(vs.stage(), Some(ShaderStage::Vertex));
    assert_eq!(fs.stage(), Some(ShaderStage::Fragment));
    assert_eq!(m.find_function("nope"), None);

    // Empty and stray-semicolon modules.
    assert!(parse_ok("").items.is_empty());
    assert!(parse_ok("; ; ;").items.is_empty());

    // ---- parse_type ----
    assert_eq!(type_ok("f32"), TypeKind::Scalar(Scalar::F32));
    assert_eq!(type_ok("bool"), TypeKind::Scalar(Scalar::Bool));
    match type_ok("vec3<f32>") {
        TypeKind::Vector { size, element } => {
            assert_eq!(size, 3);
            assert_eq!(element.kind, TypeKind::Scalar(Scalar::F32));
        }
        other => panic!("vec3: {other:?}"),
    }
    match type_ok("mat2x4<f16>") {
        TypeKind::Matrix { columns, rows, element } => {
            assert_eq!((columns, rows), (2, 4));
            assert_eq!(element.kind, TypeKind::Scalar(Scalar::F16));
        }
        other => panic!("mat: {other:?}"),
    }
    match type_ok("array<f32>") {
        TypeKind::Array { element, count } => {
            assert_eq!(element.kind, TypeKind::Scalar(Scalar::F32));
            assert!(count.is_none());
        }
        other => panic!("array: {other:?}"),
    }
    match type_ok("array<vec4<f32>, 4>") {
        TypeKind::Array { element, count } => {
            assert!(matches!(&element.kind, TypeKind::Vector { size: 4, .. }));
            assert_eq!(lit_num(count.as_ref().unwrap()), Number::AbstractInt(4));
        }
        other => panic!("array: {other:?}"),
    }
    match type_ok("atomic<u32>") {
        TypeKind::Atomic { element } => assert_eq!(element.kind, TypeKind::Scalar(Scalar::U32)),
        other => panic!("atomic: {other:?}"),
    }
    match type_ok("ptr<function, f32>") {
        TypeKind::Pointer { address_space, target, access_mode, .. } => {
            assert_eq!(address_space, "function");
            assert_eq!(target.kind, TypeKind::Scalar(Scalar::F32));
            assert_eq!(access_mode, None);
        }
        other => panic!("ptr: {other:?}"),
    }
    match type_ok("ptr<storage, array<u32>, read_write>") {
        TypeKind::Pointer { address_space, target, access_mode, .. } => {
            assert_eq!(address_space, "storage");
            assert!(matches!(&target.kind, TypeKind::Array { .. }));
            assert_eq!(access_mode.as_deref(), Some("read_write"));
        }
        other => panic!("ptr storage: {other:?}"),
    }
    match type_ok("texture_2d<f32>") {
        TypeKind::Generic { name, args, .. } => {
            assert_eq!(name, "texture_2d");
            assert_eq!(args.len(), 1);
            assert!(matches!(&args[0], TemplateArg::Type(t) if t.kind == TypeKind::Scalar(Scalar::F32)));
        }
        other => panic!("texture_2d: {other:?}"),
    }
    match type_ok("texture_storage_2d<rgba8unorm, write>") {
        TypeKind::Generic { name, args, .. } => {
            assert_eq!(name, "texture_storage_2d");
            assert_eq!(args.len(), 2);
            match &args[0] {
                TemplateArg::Expr(e) => assert_eq!(ident_name(e), "rgba8unorm"),
                other => panic!("texel format arg: {other:?}"),
            }
            match &args[1] {
                TemplateArg::Expr(e) => assert_eq!(ident_name(e), "write"),
                other => panic!("access arg: {other:?}"),
            }
        }
        other => panic!("texture_storage_2d: {other:?}"),
    }
    match type_ok("binding_array<texture_2d<f32>, 4>") {
        TypeKind::Generic { name, args, .. } => {
            assert_eq!(name, "binding_array");
            assert_eq!(args.len(), 2);
            assert!(matches!(&args[0], TemplateArg::Type(t) if matches!(&t.kind, TypeKind::Generic { name, .. } if name == "texture_2d")));
            match &args[1] {
                TemplateArg::Expr(e) => assert_eq!(lit_num(e), Number::AbstractInt(4)),
                other => panic!("binding array count: {other:?}"),
            }
        }
        other => panic!("binding_array: {other:?}"),
    }
    assert_eq!(
        type_ok("sampler"),
        TypeKind::Named {
            name: "sampler".to_string(),
            name_span: Span::new(0, 7)
        }
    );
    assert!(matches!(type_ok("MyStruct"), TypeKind::Named { .. }));

    // Type errors: no template list on a scalar, vec without args, bad arity.
    assert_eq!(parse_type("vec2").unwrap_err().kind, ParseErrorKind::ExpectedType);
    assert_eq!(parse_type("f32<u32>").unwrap_err().kind, ParseErrorKind::TemplateList);
    assert_eq!(parse_type("vec2<f32, f32>").unwrap_err().kind, ParseErrorKind::TemplateList);
    assert_eq!(parse_type("+").unwrap_err().kind, ParseErrorKind::ExpectedType);
    assert_eq!(parse_type("f32 extra").unwrap_err().kind, ParseErrorKind::UnexpectedToken);
}

// ===========================================================================
// 9. wgsl_parser.rs — expression precedence / associativity
// ===========================================================================

#[test]
fn wgsl_parser_expression_precedence_probes() {
    // Multiplicative over additive.
    let e = expr_ok("1 + 2 * 3");
    let (op, l, r) = binary(&e);
    assert_eq!(op, BinaryOp::Add);
    assert_eq!(lit_num(l), Number::AbstractInt(1));
    assert_eq!(binary(r).0, BinaryOp::Multiply);
    let e = expr_ok("1 * 2 + 3");
    assert_eq!(binary(&e).0, BinaryOp::Add);
    assert_eq!(binary(binary(&e).1).0, BinaryOp::Multiply);

    // Left associativity of same-level operators.
    let e = expr_ok("1 - 2 - 3");
    let (op, l, r) = binary(&e);
    assert_eq!(op, BinaryOp::Subtract);
    assert_eq!(binary(l).0, BinaryOp::Subtract);
    assert_eq!(lit_num(r), Number::AbstractInt(3));
    let e = expr_ok("1 / 2 / 3");
    assert_eq!(binary(&e).0, BinaryOp::Divide);
    assert_eq!(binary(binary(&e).1).0, BinaryOp::Divide);

    // Shift is weaker than additive.
    let e = expr_ok("1 << 2 + 3");
    let (op, l, r) = binary(&e);
    assert_eq!(op, BinaryOp::ShiftLeft);
    assert_eq!(lit_num(l), Number::AbstractInt(1));
    let (rop, rl, rr) = binary(r);
    assert_eq!(rop, BinaryOp::Add);
    assert_eq!(lit_num(rl), Number::AbstractInt(2));
    assert_eq!(lit_num(rr), Number::AbstractInt(3));
    // `a + b << c` -> (a + b) << c.
    let e = expr_ok("a + b << c");
    let (op, l, r) = binary(&e);
    assert_eq!(op, BinaryOp::ShiftLeft);
    assert_eq!(binary(l).0, BinaryOp::Add);
    assert_eq!(ident_name(r), "c");

    // Bitwise operators are weaker than relational/equality:
    // `a & b == c` -> a & (b == c);  `a == b & c` -> (a == b) & c.
    let e = expr_ok("a & b == c");
    let (op, l, r) = binary(&e);
    assert_eq!(op, BinaryOp::BitAnd);
    assert_eq!(ident_name(l), "a");
    assert_eq!(binary(r).0, BinaryOp::Equal);
    let e = expr_ok("a == b & c");
    let (op, l, r) = binary(&e);
    assert_eq!(op, BinaryOp::BitAnd);
    assert_eq!(binary(l).0, BinaryOp::Equal);
    assert_eq!(ident_name(r), "c");

    // `|` < `^` < `&`; `&&` < `||`.
    let e = expr_ok("a | b ^ c & d");
    let (op, l, r) = binary(&e);
    assert_eq!(op, BinaryOp::BitOr);
    assert_eq!(ident_name(l), "a");
    let (op2, l2, r2) = binary(r);
    assert_eq!(op2, BinaryOp::BitXor);
    assert_eq!(ident_name(l2), "b");
    assert_eq!(binary(r2).0, BinaryOp::BitAnd);
    let e = expr_ok("a || b && c");
    let (op, l, r) = binary(&e);
    assert_eq!(op, BinaryOp::Or);
    assert_eq!(ident_name(l), "a");
    assert_eq!(binary(r).0, BinaryOp::And);
    let e = expr_ok("a && b || c");
    assert_eq!(binary(&e).0, BinaryOp::Or);
    assert_eq!(binary(binary(&e).1).0, BinaryOp::And);

    // Unary binds tighter than binary, postfix binds tighter than unary.
    let e = expr_ok("!a && b");
    assert_eq!(binary(&e).0, BinaryOp::And);
    assert!(matches!(&binary(&e).1.kind, ExprKind::Unary { op: UnaryOp::Not, .. }));
    let e = expr_ok("-a.b");
    match &e.kind {
        ExprKind::Unary { op: UnaryOp::Negate, operand } => {
            assert!(matches!(&operand.kind, ExprKind::Member { field, .. } if field == "b"));
        }
        other => panic!("-a.b: {other:?}"),
    }
    let e = expr_ok("&a[i]");
    match &e.kind {
        ExprKind::Unary { op: UnaryOp::AddrOf, operand } => {
            assert!(matches!(&operand.kind, ExprKind::Index { .. }));
        }
        other => panic!("&a[i]: {other:?}"),
    }

    // Postfix chains: member, index, call.
    let e = expr_ok("f(x)[0].y");
    match &e.kind {
        ExprKind::Member { base, field, .. } => {
            assert_eq!(field, "y");
            assert!(matches!(&base.kind, ExprKind::Index { .. }));
            match &base.kind {
                ExprKind::Index { base, index } => {
                    assert!(matches!(&base.kind, ExprKind::Call { .. }));
                    assert_eq!(lit_num(index), Number::AbstractInt(0));
                }
                _ => unreachable!(),
            }
        }
        other => panic!("f(x)[0].y: {other:?}"),
    }
    let e = expr_ok("a.b.c");
    match &e.kind {
        ExprKind::Member { field, base, .. } => {
            assert_eq!(field, "c");
            match &base.kind {
                ExprKind::Member { field, .. } => assert_eq!(field, "b"),
                other => panic!("a.b: {other:?}"),
            }
        }
        other => panic!("a.b.c: {other:?}"),
    }

    // Generic call: callee ident with template args + arguments.
    let e = expr_ok("vec3<f32>(1.0, 2.0, 3.0)");
    match &e.kind {
        ExprKind::Call { callee, args } => {
            assert_eq!(args.len(), 3);
            match &callee.kind {
                ExprKind::Ident { name, template_args, .. } => {
                    assert_eq!(name, "vec3");
                    assert_eq!(template_args.len(), 1);
                    assert!(matches!(&template_args[0], TemplateArg::Type(t) if t.kind == TypeKind::Scalar(Scalar::F32)));
                }
                other => panic!("callee: {other:?}"),
            }
        }
        other => panic!("vec3 call: {other:?}"),
    }

    // Parentheses are preserved as nodes (and restore associativity).
    let e = expr_ok("(a + b) * c");
    let (op, l, _r) = binary(&e);
    assert_eq!(op, BinaryOp::Multiply);
    assert!(matches!(&l.kind, ExprKind::Paren { .. }));

    // WGSL: chain of relational/equality or shift operators requires parens.
    assert_eq!(expr_err("a < b < c").kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(expr_err("a == b == c").kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(expr_err("a < b == c").kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(expr_err("a == b < c").kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(expr_err("a << b << c").kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(expr_err("a << b >> c").kind, ParseErrorKind::UnexpectedToken);
    assert!(parse_expression("(a < b) < c").is_ok());
    assert!(parse_expression("(a == b) == c").is_ok());
    assert!(parse_expression("(a << b) << c").is_ok());

    // Errors: trailing tokens, missing operand, empty input.
    assert_eq!(expr_err("1 2").kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(expr_err("1 +").kind, ParseErrorKind::UnexpectedEndOfInput);
    assert_eq!(expr_err("").kind, ParseErrorKind::UnexpectedEndOfInput);
    assert_eq!(expr_err("+ 1").kind, ParseErrorKind::ExpectedExpression);

    // Spans: whole expression.
    let e = expr_ok("a + b");
    assert_eq!(e.span, Span::new(0, 5));
}

// ===========================================================================
// 10. wgsl_parser.rs — statements, loop/continuing, errors, recursion guard
// ===========================================================================

#[test]
fn wgsl_parser_statement_and_error_probes() {
    // if / else if / else, with else-if represented as a single nested If.
    let m = parse_ok("fn f() { if a { } else if b { } else { } }");
    let f = m.find_function("f").unwrap();
    match &f.body.statements[0].kind {
        StatementKind::If { condition, then_block, else_block } => {
            assert_eq!(ident_name(condition), "a");
            assert!(then_block.statements.is_empty());
            let eb = else_block.as_ref().expect("else");
            assert_eq!(eb.statements.len(), 1);
            match &eb.statements[0].kind {
                StatementKind::If { condition, else_block, .. } => {
                    assert_eq!(ident_name(condition), "b");
                    assert!(else_block.as_ref().unwrap().statements.is_empty());
                }
                other => panic!("nested if: {other:?}"),
            }
        }
        other => panic!("if: {other:?}"),
    }

    // for: var init, condition, update; empty for clauses.
    let m = parse_ok("fn f() { for (var i = 0; i < 4; i++) { } for (;;) { } }");
    let f = m.find_function("f").unwrap();
    match &f.body.statements[0].kind {
        StatementKind::For { init, condition, update, body } => {
            assert!(matches!(&init.as_ref().unwrap().kind, StatementKind::Var(v) if v.name == "i"));
            assert_eq!(binary(condition.as_ref().unwrap()).0, BinaryOp::LessThan);
            assert!(matches!(&update.as_ref().unwrap().kind, StatementKind::Increment(_)));
            assert!(body.statements.is_empty());
        }
        other => panic!("for: {other:?}"),
    }
    match &f.body.statements[1].kind {
        StatementKind::For { init, condition, update, .. } => {
            assert!(init.is_none() && condition.is_none() && update.is_none());
        }
        other => panic!("for(;;): {other:?}"),
    }

    // while / loop / continuing / break if.
    let m = parse_ok(
        "fn f() { while a < b { break; } loop { if a { continue; } continuing { x = 1; break if x > 2; } } }",
    );
    let f = m.find_function("f").unwrap();
    assert!(matches!(&f.body.statements[0].kind, StatementKind::While { .. }));
    match &f.body.statements[1].kind {
        StatementKind::Loop { body, continuing } => {
            assert_eq!(body.statements.len(), 1);
            let c = continuing.as_ref().expect("continuing");
            assert_eq!(c.block.statements.len(), 1);
            assert_eq!(binary(c.break_if.as_ref().unwrap()).0, BinaryOp::GreaterThan);
            // loop body span includes the continuing block (ends at the final `}`).
            let loop_text = "fn f() { while a < b { break; } loop { if a { continue; } continuing { x = 1; break if x > 2; } } }";
            let end = f.body.statements[1].span.end;
            assert_eq!(&loop_text[end - 1..end], "}");
        }
        other => panic!("loop: {other:?}"),
    }
    let m = parse_ok("fn f() { loop { continuing { } } }");
    let f = m.find_function("f").unwrap();
    match &f.body.statements[0].kind {
        StatementKind::Loop { continuing, .. } => {
            let c = continuing.as_ref().unwrap();
            assert!(c.break_if.is_none());
            assert!(c.block.statements.is_empty());
        }
        other => panic!("loop: {other:?}"),
    }

    // Assignments, compound assignments, increment/decrement, phony.
    let m = parse_ok("fn f() { x = 1; x += 2; x <<= 1; x++; x--; _ = g(1); }");
    let f = m.find_function("f").unwrap();
    let kinds: Vec<&StatementKind> = f.body.statements.iter().map(|s| &s.kind).collect();
    assert!(matches!(kinds[0], StatementKind::Assign { op: None, .. }));
    assert!(matches!(kinds[1], StatementKind::Assign { op: Some(BinaryOp::Add), .. }));
    assert!(matches!(kinds[2], StatementKind::Assign { op: Some(BinaryOp::ShiftLeft), .. }));
    assert!(matches!(kinds[3], StatementKind::Increment(_)));
    assert!(matches!(kinds[4], StatementKind::Decrement(_)));
    assert!(matches!(kinds[5], StatementKind::Phony(_)));
    // Statement spans include the terminating `;`; for-loop headers do not.
    let st = &f.body.statements[0];
    assert_eq!(st.span.end - st.span.start, "x = 1;".len());

    // return / discard / const_assert / nested block.
    let m = parse_ok(
        "fn f() -> i32 { { } ; return 1; } fn g() { return; } fn h() { discard; } fn i() { const_assert 1 < 2; }",
    );
    let f = m.find_function("f").unwrap();
    assert!(matches!(f.body.statements[0].kind, StatementKind::Block(_)));
    assert!(matches!(f.body.statements[1].kind, StatementKind::Empty));
    assert!(matches!(f.body.statements[2].kind, StatementKind::Return(Some(_))));
    assert!(matches!(m.find_function("g").unwrap().body.statements[0].kind, StatementKind::Return(None)));
    assert!(matches!(m.find_function("h").unwrap().body.statements[0].kind, StatementKind::Discard));
    assert!(matches!(m.find_function("i").unwrap().body.statements[0].kind, StatementKind::ConstAssert(_)));

    // `switch` is supported now: it parses into a Switch with case selectors,
    // default clause, spans and blocks. (The old UnsupportedConstruct probe
    // for `switch` was replaced when switch support landed.)
    let m = parse_ok(
        "fn f(x: i32) { switch x { case 0, 1: { break; } default { break; } } }",
    );
    let f = m.find_function("f").unwrap();
    match &f.body.statements[0].kind {
        StatementKind::Switch { selector, cases } => {
            assert_eq!(ident_name(selector), "x");
            assert_eq!(cases.len(), 2);
            assert_eq!(cases[0].selectors.len(), 2);
            assert!(matches!(
                cases[1].selectors[0],
                wgpu_rattle::wgsl_parser::SwitchSelector::Default(_)
            ));
            assert_eq!(cases[0].body.statements.len(), 1);
            assert_eq!(cases[1].body.statements.len(), 1);
        }
        other => panic!("switch: {other:?}"),
    }
    // Module directives are supported since v0.8.0 (the old UnsupportedConstruct
    // probe was replaced). `enable`/`requires`/`diagnostic` parse into
    // `Module::directives`; ordering and malformed directives are parse errors
    // while unknown extension names are semantic errors.
    let m = parse_module(
        "enable primitive_index;\nrequires packed_4x8_integer_dot_product;\ndiagnostic(off, derivative_uniformity);",
    )
    .expect("directives parse");
    assert_eq!(m.directives.len(), 3);
    assert_eq!(m.directives[0].name, "primitive_index");
    assert_eq!(m.directives[1].name, "packed_4x8_integer_dot_product");
    assert_eq!(m.directives[2].name, "derivative_uniformity");
    assert_eq!(
        parse_module("fn f() {} enable f16;").unwrap_err().kind,
        ParseErrorKind::MisplacedDirective
    );
    assert_eq!(
        parse_module("diagnostic(verbose, derivative_uniformity);").unwrap_err().kind,
        ParseErrorKind::InvalidModuleDirective
    );

    // break if outside a continuing block / not last / loop body after continuing.
    assert_eq!(
        parse_module("fn f() { loop { break if a; } }").unwrap_err().kind,
        ParseErrorKind::UnexpectedToken
    );
    assert_eq!(
        parse_module("fn f() { loop { continuing { break if a; x = 1; } } }").unwrap_err().kind,
        ParseErrorKind::UnexpectedToken
    );
    assert_eq!(
        parse_module("fn f() { loop { continuing { } x = 1; } }").unwrap_err().kind,
        ParseErrorKind::UnexpectedToken
    );
    assert_eq!(
        parse_module("fn f() { loop { continuing { } continuing { } } }").unwrap_err().kind,
        ParseErrorKind::UnexpectedToken
    );

    // Expected-token / end-of-input errors and positions.
    assert_eq!(parse_module("fn f() {").unwrap_err().kind, ParseErrorKind::UnexpectedEndOfInput);
    assert_eq!(parse_module("var x: i32").unwrap_err().kind, ParseErrorKind::UnexpectedEndOfInput);
    assert_eq!(parse_module("fn f() -> { }").unwrap_err().kind, ParseErrorKind::ExpectedType);
    assert_eq!(parse_module("fn 123() {}").unwrap_err().kind, ParseErrorKind::ExpectedIdentifier);
    assert_eq!(parse_module("x = 1;").unwrap_err().kind, ParseErrorKind::ExpectedModuleItem);
    assert_eq!(parse_module("fn f() { x = y = 1; }").unwrap_err().kind, ParseErrorKind::UnexpectedToken);
    let err = parse_module("fn f() {\n  var x: i32 = ;\n}").unwrap_err();
    assert_eq!(err.kind, ParseErrorKind::ExpectedExpression);
    let pos = err.position("fn f() {\n  var x: i32 = ;\n}");
    assert_eq!((pos.line, pos.column), (2, 16));

    // Lexical errors are surfaced with the original LexErrorKind and span.
    let err = parse_module("fn f() { let x = ¾; }").unwrap_err();
    assert_eq!(err.kind, ParseErrorKind::Lex(LexErrorKind::InvalidCharacter('¾')));
    assert_eq!(err.span.text("fn f() { let x = ¾; }"), "¾");
    let err = parse_module("fn f() { let x = 1e; }").unwrap_err();
    assert_eq!(
        err.kind,
        ParseErrorKind::Lex(LexErrorKind::InvalidNumber(NumberError::Invalid))
    );

    // The recursion guard turns deep nesting into an error, not a stack overflow.
    let mut deep = String::new();
    let mut i = 0;
    while i < 400 {
        deep.push('(');
        i += 1;
    }
    deep.push_str("1");
    i = 0;
    while i < 400 {
        deep.push(')');
        i += 1;
    }
    assert_eq!(parse_expression(&deep).unwrap_err().kind, ParseErrorKind::RecursionLimitExceeded);

    // Parser::new + incremental API and the whole-input requirement.
    let mut p = wgpu_rattle::wgsl_parser::Parser::new("1 + 2").unwrap();
    assert!(p.parse_expression().is_ok());
    let mut p = wgpu_rattle::wgsl_parser::Parser::new("1 2").unwrap();
    assert_eq!(p.parse_expression().unwrap_err().kind, ParseErrorKind::UnexpectedToken);
    let mut p = wgpu_rattle::wgsl_parser::Parser::new("vec2<f32>").unwrap();
    assert!(p.parse_type().is_ok());
    let m = wgpu_rattle::wgsl_parser::Parser::new("fn a() {}").unwrap().parse_module().unwrap();
    assert_eq!(m.items.len(), 1);
}
