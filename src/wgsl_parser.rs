//! WGSL parser and abstract syntax tree (phase-2 front end, on top of
//! [`crate::wgsl_lexer`]).
//!
//! This module is a hand-written recursive-descent parser for a substantial
//! WGSL subset. It consumes the token stream produced by
//! [`crate::wgsl_lexer::lex`] (with template-list discovery enabled, the
//! default) and produces an owned, span-carrying [`Module`] AST. It is a
//! *syntax-only* front end: it does not resolve names, type-check, validate
//! attributes, or lower to naga IR.
//!
//! # Entry points
//!
//! * [`parse_module`] parses a complete WGSL source string into a [`Module`].
//! * [`parse_expression`] and [`parse_type`] parse a single expression or
//!   type specifier; they require the whole input to be consumed.
//! * [`Parser::new`] exposes the same parser incrementally:
//!   [`Parser::parse_module`], [`Parser::parse_expression`] and
//!   [`Parser::parse_type`]. [`Parser::from_tokens`] can be used when the
//!   token stream comes from a caller-supplied lexer run.
//! * [`Module::entry_points`] lists the `@vertex` / `@fragment` / `@compute`
//!   functions (with their `@workgroup_size` expression arguments), and
//!   [`Module::find_function`] / [`Module::find_struct`] /
//!   [`Module::find_global_var`] look declarations up by name.
//!
//! ```
//! use wgpu_rattle::wgsl_parser::{parse_module, ModuleItem};
//!
//! let module = parse_module("@compute @workgroup_size(8) fn main() {}").unwrap();
//! assert_eq!(module.items.len(), 1);
//! match &module.items[0] {
//!     ModuleItem::Function(function) => assert_eq!(function.name, "main"),
//!     _ => panic!("expected a function"),
//! }
//! let entry_points = module.entry_points();
//! assert_eq!(entry_points.len(), 1);
//! assert_eq!(entry_points[0].name, "main");
//! ```
//!
//! # Supported grammar
//!
//! Module directives (`Module::directives`, [`ModuleDirective`]) may appear
//! before all declarations and `const_assert` statements:
//!
//! * `enable ext;` and `requires ext;` where `ext` is an extension name, or a
//!   comma-separated list `enable a, b;` (optional trailing comma). Each
//!   listed name becomes one [`ModuleDirective`] in list order; every entry
//!   keeps the span of the whole directive. As a lenient alias extension this
//!   parser also joins hyphenated WebGPU-feature-style names
//!   (`primitive-index`, `dual-source-blending`, `shader-f16`) into one
//!   extension name; WGSL itself spells names with underscores.
//! * `diagnostic(severity, rule);` where `severity` is `error`, `warning`,
//!   `info` or `off`, and `rule` is one context-dependent name token or a
//!   namespaced `namespace.rule` pair (optional trailing comma). A malformed
//!   or unknown severity is `ParseErrorKind::InvalidModuleDirective`.
//!
//! A directive after the first declaration is rejected with
//! `ParseErrorKind::MisplacedDirective`. The parser does not decide whether
//! an extension name is known (or whether a directive is duplicated): that is
//! the semantic layer's job (see [`crate::wgsl_semantics`]). The known
//! extension names and aliases are in [`ENABLE_EXTENSIONS`],
//! [`LANGUAGE_EXTENSIONS`] and [`canonical_extension_name`]; the standard
//! diagnostic rule names are in [`DIAGNOSTIC_RULES`].
//!
//! Module items (`ModuleItem`):
//!
//! * `struct Name { @attr member: Type, ... }` with member attributes and an
//!   optional trailing comma; a stray `;` after the closing brace is accepted
//!   (module-level empty declarations are skipped).
//! * `alias Name = Type;`
//! * `const Name : Type = expr;` at module scope and inside functions.
//! * `override Name : Type = expr;` (initializer optional), with attributes
//!   such as `@id(0)`.
//! * `var<address_space, access_mode> Name : Type = expr;` both globally and
//!   inside functions. The address space and access mode are kept as
//!   identifier strings plus spans; their values are not validated.
//! * `fn name(@attr p: T, ...) -> @attr T { ... }` with attributes before the
//!   function, on parameters, and before a return type.
//! * `const_assert expr;`
//!
//! Attributes (`Attribute`) are parsed generically: `@name`, `@name(expr,
//! ...)` with an optional trailing comma. The name, name span, argument
//! expressions and whole-attribute span are stored. Attribute placement,
//! arity and argument values are *not* validated; for example
//! `@workgroup_size(8, 8, 1)`, `@group(0)`, `@binding(0)`, `@location(0)`,
//! `@builtin(position)`, `@interpolate(flat, either)`, `@align(16)`,
//! `@size(16)`, `@id(0)`, `@must_use`, `@invariant`, `@blend_src(0)` and
//! `@vertex` / `@fragment` / `@compute` all parse through the same path.
//!
//! Types (`Type`, `TypeKind`):
//!
//! * scalar types `bool`, `i32`, `u32`, `f16`, `f32`, `f64`, `i64`, `u64`
//!   (`TypeKind::Scalar`);
//! * `vec2<T>`, `vec3<T>`, `vec4<T>` (`TypeKind::Vector`);
//! * `mat2x2<T>` through `mat4x4<T>` (`TypeKind::Matrix`, columns x rows);
//! * `array<T>` / `array<T, N>` where `N` is kept as an expression
//!   (`TypeKind::Array`);
//! * `atomic<T>` (`TypeKind::Atomic`);
//! * `ptr<ADDRESS_SPACE, T[, ACCESS_MODE]>` (`TypeKind::Pointer`);
//! * any other named type (`sampler`, `sampler_comparison`, a struct or an
//!   alias) is `TypeKind::Named`; any other generic type spelling is
//!   `TypeKind::Generic` with its template arguments in source order, e.g.
//!   `texture_2d<f32>`, `texture_storage_2d<rgba8unorm, write>` or
//!   `binding_array<T, 4>`.
//!
//! Statements (`StatementKind`): empty `;`, compound blocks, `var` / `let` /
//! `const` declarations, `return [expr];`, `if` / `else if` / `else`, `for`,
//! `while`, `loop` with an optional `continuing { ... }` block and optional
//! `break if expr;`, `break`, `continue`, `discard`, `switch` / `case` /
//! `default`, `const_assert expr;`, assignments (`=` and all compound
//! assignments), `++` / `--`, phony `_ = expr;` assignments, expression
//! statements, and call statements. A `for` initializer may be a
//! variable/value declaration, an assignment / increment / decrement, or a
//! call expression; its update may be any assignment, increment / decrement,
//! call expression, or (leniently) a compound block. `else if` is
//! represented as an `else` block containing a single nested `If` statement,
//! mirroring naga's block-based AST.
//!
//! A `switch` statement is `switch selector { <clause>+ }` where a clause is
//! `case <selector>, ... [: ]? compound_statement` or
//! `default [: ]? compound_statement` (WGSL makes the colon after the
//! selector list and after `default` optional, and requires a brace-delimited
//! compound statement as the clause body). It is represented as
//! `StatementKind::Switch { selector, cases }`; each [`SwitchCase`] keeps its
//! source-order `selectors` — [`SwitchSelector::Expr`] for a const-expression
//! selector and [`SwitchSelector::Default`] for the `default` keyword — plus
//! its `body` block and its span. Multiple selectors (`case 1, 2 { ... }`),
//! an optional trailing comma, and `default` used as one of several case
//! selectors (`case 1, default { ... }`) are all preserved literally. The
//! grammar requires at least one clause; the semantic layer checks that
//! selectors are constant integers, that exactly one default clause exists
//! and that clause bodies are well-typed.
//!
//! Expressions (`Expr`, `ExprKind`): boolean, numeric (typed through the
//! lexer's [`Number`]) and debug-printf string literals; identifiers and
//! template-elaborated identifiers; parenthesized expressions (parentheses
//! are preserved as `ExprKind::Paren`); unary `-`, `!`, `~`, `*` (dereference)
//! and `&` (address-of); all binary operators; calls and constructor calls;
//! generic calls (`vec3<f32>(...)`, `array<f32, 4>(...)`,
//! `bitcast<u32>(x)`); indexing `a[i]`; and member access `a.x`.
//!
//! # Precedence and associativity
//!
//! Binary operators follow the WGSL precedence table, strongest to weakest:
//!
//! | level | operators |
//! |---|---|
//! | 9 | `*` `/` `%` |
//! | 8 | `+` `-` |
//! | 7 | `<<` `>>` |
//! | 6 | `<` `>` `<=` `>=` `==` `!=` |
//! | 5 | `&` |
//! | 4 | `^` |
//! | 3 | `\|` |
//! | 2 | `&&` |
//! | 1 | `\|\|` |
//!
//! All binary operators are left-associative (`a - b - c` is `(a - b) - c`).
//! Postfix operators (call, index, member) bind tighter than unary operators,
//! and unary operators bind tighter than every binary operator. WGSL requires
//! parentheses when chaining shift (`<<` / `>>`) or relational / equality
//! operators; this parser enforces that (`a < b < c` and `a << b << c` are
//! syntax errors, while `(a < b) < c` and `(a << b) << c` parse). Unary minus
//! is kept as an operator (`ExprKind::Unary`), it is not folded into a
//! literal.
//!
//! # Template lists
//!
//! The parser expects the lexer's default template-list discovery (see
//! [`crate::wgsl_lexer::LexOptions::template_lists`]), so `Punct::TemplateArgsStart`
//! and `Punct::TemplateArgsEnd` delimit template lists and nested closes such
//! as `array<vec4<f32>>` arrive as two separate `TemplateArgsEnd` tokens.
//! Template arguments are represented by [`TemplateArg`]: arguments in type
//! positions (vector/matrix element types, array element types, pointer
//! target types, `bitcast<T>`, the first argument of `array` / `binding_array`
//! or an unknown generic) become `TemplateArg::Type`; constant arguments
//! (array lengths, pointer address spaces and access modes, texel formats,
//! storage access modes, arbitrary generic constants) become
//! `TemplateArg::Expr`. A trailing comma in a template list is accepted, as
//! the WGSL grammar allows. Raw lexing (`template_lists = false`) is not
//! supported for generic syntax.
//!
//! # Spans and errors
//!
//! Every AST node has a byte [`Span`] into the source. Identifier names keep
//! their own spans (`name_span` fields, `ExprKind::Ident::name_span`,
//! `TypeKind::Named::name_span`, ...). Declaration spans run from the first
//! leading attribute (if any) or keyword through the last token of the
//! declaration (the terminating `;` is not part of a declaration span, but a
//! statement span includes its terminating `;`). Block spans include their
//! braces. In a `loop`, `body.span` covers the whole `{ ... }` body including
//! the `continuing` block, whose own span is `Continuing::span`.
//!
//! Parsing stops at the first error and returns a [`ParseError`] with a
//! [`ParseErrorKind`], a human-readable `message` and the offending `span`
//! (`ParseError::position` maps the span to a 1-based line/column). Lexical
//! errors from the lexer are surfaced as `ParseErrorKind::Lex` with the
//! original [`LexErrorKind`] and span. There is no error recovery.
//!
//! # Deliberate omissions
//!
//! * Module directives are parsed and recorded, but their semantic effect is
//!   limited to what the later layers implement: the parser does not check
//!   extension names or duplicates, and `@diagnostic(...)` is still stored as
//!   an ordinary generic attribute with no effect.
//! * Attributes on statements, blocks, `if`/`loop`/`while` and functions'
//!   inner statements are not parsed.
//! * No name resolution, type checking, const-expression evaluation, entry
//!   point interface validation, duplicate-declaration detection, address
//!   space/access-mode validation or attribute validation. Those belong to a
//!   later semantic layer; this parser accepts syntactically well-formed but
//!   semantically invalid modules.
//! * No error recovery or multi-error reporting.
//! * No naga AST fidelity: there are no arenas or handles, dependency
//!   indexes, diagnostic filter trees, doc comments, or lowering. Parentheses
//!   are represented explicitly and unary minus is not folded.
//! * `_` is only recognised in the phony assignment statement `_ = expr;`,
//!   not as a general expression.
//! * `for` update blocks are accepted as a lenient extension (current WGSL
//!   allows only updating statements and calls there).
//!
//! # Rattle
//!
//! This file is written for the Rattle Rust dialect: no closures, no iterator
//! adapters, no `unsafe`, no `format!`, no `unwrap`/`expect`/`panic!`. `Vec`,
//! `String`, `Box` and recursion (with an explicit
//! [`MAX_RECURSION_DEPTH`] guard) are used; all loops are plain `loop` /
//! `while` loops with explicit indexing.

use crate::wgsl_lexer::{
    lex, Keyword, LexError, LexErrorKind, Number, Punct, SourcePosition, Span, Token, TokenKind,
};

/// Maximum nesting depth accepted by the parser for types, expressions and
/// statements. Exceeding it returns [`ParseErrorKind::RecursionLimitExceeded`]
/// instead of overflowing the call stack.
pub const MAX_RECURSION_DEPTH: usize = 128;

// ===========================================================================
// Small shared helpers
// ===========================================================================

fn copy_text(text: &str) -> String {
    let mut owned = String::new();
    owned.push_str(text);
    owned
}

fn first_attr_start(attributes: &[Attribute], fallback: usize) -> usize {
    if attributes.len() > 0 {
        attributes[0].span.start
    } else {
        fallback
    }
}

fn compound_assignment_op(punct: Punct) -> Option<BinaryOp> {
    match punct {
        Punct::PlusEqual => Some(BinaryOp::Add),
        Punct::MinusEqual => Some(BinaryOp::Subtract),
        Punct::StarEqual => Some(BinaryOp::Multiply),
        Punct::SlashEqual => Some(BinaryOp::Divide),
        Punct::PercentEqual => Some(BinaryOp::Remainder),
        Punct::CaretEqual => Some(BinaryOp::BitXor),
        Punct::AmpersandEqual => Some(BinaryOp::BitAnd),
        Punct::PipeEqual => Some(BinaryOp::BitOr),
        Punct::ShiftLeftEqual => Some(BinaryOp::ShiftLeft),
        Punct::ShiftRightEqual => Some(BinaryOp::ShiftRight),
        _ => None,
    }
}

fn binary_op(punct: Punct) -> Option<BinaryOp> {
    match punct {
        Punct::Plus => Some(BinaryOp::Add),
        Punct::Minus => Some(BinaryOp::Subtract),
        Punct::Star => Some(BinaryOp::Multiply),
        Punct::Slash => Some(BinaryOp::Divide),
        Punct::Percent => Some(BinaryOp::Remainder),
        Punct::ShiftLeft => Some(BinaryOp::ShiftLeft),
        Punct::ShiftRight => Some(BinaryOp::ShiftRight),
        Punct::LessThan => Some(BinaryOp::LessThan),
        Punct::GreaterThan => Some(BinaryOp::GreaterThan),
        Punct::LessThanEqual => Some(BinaryOp::LessThanEqual),
        Punct::GreaterThanEqual => Some(BinaryOp::GreaterThanEqual),
        Punct::EqualEqual => Some(BinaryOp::Equal),
        Punct::BangEqual => Some(BinaryOp::NotEqual),
        Punct::Ampersand => Some(BinaryOp::BitAnd),
        Punct::Caret => Some(BinaryOp::BitXor),
        Punct::Pipe => Some(BinaryOp::BitOr),
        Punct::AndAnd => Some(BinaryOp::And),
        Punct::PipePipe => Some(BinaryOp::Or),
        _ => None,
    }
}

/// The WGSL matrix type-generator shape for names `mat2x2` .. `mat4x4`.
fn matrix_shape(name: &str) -> Option<(u8, u8)> {
    match name {
        "mat2x2" => Some((2, 2)),
        "mat2x3" => Some((2, 3)),
        "mat2x4" => Some((2, 4)),
        "mat3x2" => Some((3, 2)),
        "mat3x3" => Some((3, 3)),
        "mat3x4" => Some((3, 4)),
        "mat4x2" => Some((4, 2)),
        "mat4x3" => Some((4, 3)),
        "mat4x4" => Some((4, 4)),
        _ => None,
    }
}

fn vector_size(name: &str) -> Option<u8> {
    match name {
        "vec2" => Some(2),
        "vec3" => Some(3),
        "vec4" => Some(4),
        _ => None,
    }
}

// ===========================================================================
// Scalar types, operators, stages
// ===========================================================================

/// The predeclared WGSL scalar types recognised in type position.
///
/// `f16`, `f64`, `i64` and `u64` are the extension scalar types accepted by
/// the lexer's number parser; the parser does not check whether the matching
/// extension is enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scalar {
    Bool,
    I32,
    U32,
    F16,
    F32,
    F64,
    I64,
    U64,
}

impl Scalar {
    /// The source spelling of the scalar type.
    pub fn as_str(self) -> &'static str {
        match self {
            Scalar::Bool => "bool",
            Scalar::I32 => "i32",
            Scalar::U32 => "u32",
            Scalar::F16 => "f16",
            Scalar::F32 => "f32",
            Scalar::F64 => "f64",
            Scalar::I64 => "i64",
            Scalar::U64 => "u64",
        }
    }

    /// Map a predeclared scalar type name to its [`Scalar`].
    pub fn from_name(name: &str) -> Option<Scalar> {
        match name {
            "bool" => Some(Scalar::Bool),
            "i32" => Some(Scalar::I32),
            "u32" => Some(Scalar::U32),
            "f16" => Some(Scalar::F16),
            "f32" => Some(Scalar::F32),
            "f64" => Some(Scalar::F64),
            "i64" => Some(Scalar::I64),
            "u64" => Some(Scalar::U64),
            _ => None,
        }
    }
}

/// A WGSL unary operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    /// `-x` (negation).
    Negate,
    /// `!x` (logical not).
    Not,
    /// `~x` (bitwise not).
    BitNot,
    /// `*x` (pointer dereference).
    Deref,
    /// `&x` (address-of).
    AddrOf,
}

impl UnaryOp {
    /// The source spelling of the operator.
    pub fn as_str(self) -> &'static str {
        match self {
            UnaryOp::Negate => "-",
            UnaryOp::Not => "!",
            UnaryOp::BitNot => "~",
            UnaryOp::Deref => "*",
            UnaryOp::AddrOf => "&",
        }
    }
}

/// A WGSL binary operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    Remainder,
    ShiftLeft,
    ShiftRight,
    LessThan,
    GreaterThan,
    LessThanEqual,
    GreaterThanEqual,
    Equal,
    NotEqual,
    BitAnd,
    BitXor,
    BitOr,
    And,
    Or,
}

impl BinaryOp {
    /// The source spelling of the operator.
    pub fn as_str(self) -> &'static str {
        match self {
            BinaryOp::Add => "+",
            BinaryOp::Subtract => "-",
            BinaryOp::Multiply => "*",
            BinaryOp::Divide => "/",
            BinaryOp::Remainder => "%",
            BinaryOp::ShiftLeft => "<<",
            BinaryOp::ShiftRight => ">>",
            BinaryOp::LessThan => "<",
            BinaryOp::GreaterThan => ">",
            BinaryOp::LessThanEqual => "<=",
            BinaryOp::GreaterThanEqual => ">=",
            BinaryOp::Equal => "==",
            BinaryOp::NotEqual => "!=",
            BinaryOp::BitAnd => "&",
            BinaryOp::BitXor => "^",
            BinaryOp::BitOr => "|",
            BinaryOp::And => "&&",
            BinaryOp::Or => "||",
        }
    }

    /// Precedence level, from 1 (weakest, `||`) to 9 (strongest, `*` `/` `%`).
    pub fn precedence(self) -> u8 {
        match self {
            BinaryOp::Or => 1,
            BinaryOp::And => 2,
            BinaryOp::BitOr => 3,
            BinaryOp::BitXor => 4,
            BinaryOp::BitAnd => 5,
            BinaryOp::LessThan
            | BinaryOp::GreaterThan
            | BinaryOp::LessThanEqual
            | BinaryOp::GreaterThanEqual
            | BinaryOp::Equal
            | BinaryOp::NotEqual => 6,
            BinaryOp::ShiftLeft | BinaryOp::ShiftRight => 7,
            BinaryOp::Add | BinaryOp::Subtract => 8,
            BinaryOp::Multiply | BinaryOp::Divide | BinaryOp::Remainder => 9,
        }
    }

    /// Whether this is a shift operator (`<<`, `>>`).
    pub fn is_shift(self) -> bool {
        match self {
            BinaryOp::ShiftLeft | BinaryOp::ShiftRight => true,
            _ => false,
        }
    }

    /// Whether this is a relational or equality operator (`<`, `>`, `<=`,
    /// `>=`, `==`, `!=`). WGSL groups all six at one precedence level.
    pub fn is_relational(self) -> bool {
        match self {
            BinaryOp::LessThan
            | BinaryOp::GreaterThan
            | BinaryOp::LessThanEqual
            | BinaryOp::GreaterThanEqual
            | BinaryOp::Equal
            | BinaryOp::NotEqual => true,
            _ => false,
        }
    }
}

/// The shader stage of an entry point, from its `@vertex` / `@fragment` /
/// `@compute` attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Compute,
}

impl ShaderStage {
    /// The attribute spelling of the stage (`"vertex"`, `"fragment"`,
    /// `"compute"`).
    pub fn as_str(self) -> &'static str {
        match self {
            ShaderStage::Vertex => "vertex",
            ShaderStage::Fragment => "fragment",
            ShaderStage::Compute => "compute",
        }
    }
}

// ===========================================================================
// Module directives and the extension registry
// ===========================================================================

/// The kind of a [`ModuleDirective`].
///
/// WGSL module directives (`enable`, `requires`, `diagnostic`) must appear
/// before every declaration and `const_assert`; the parser enforces that
/// ordering. A comma-separated extension list such as `enable f16, subgroups;`
/// is flattened into one [`ModuleDirective`] per extension name, in list
/// order (all entries keep the span of the whole directive).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModuleDirectiveKind {
    /// `enable ext;` turns on support for an enable-extension.
    Enable,
    /// `requires ext;` documents the program's use of a language extension.
    Requires,
    /// `diagnostic(severity, rule);` sets a global diagnostic filter.
    Diagnostic,
}

impl ModuleDirectiveKind {
    /// The WGSL keyword spelling (`"enable"`, `"requires"`, `"diagnostic"`).
    pub fn as_str(self) -> &'static str {
        match self {
            ModuleDirectiveKind::Enable => "enable",
            ModuleDirectiveKind::Requires => "requires",
            ModuleDirectiveKind::Diagnostic => "diagnostic",
        }
    }
}

/// The severity of a `diagnostic` directive or a `@diagnostic(...)` attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DiagnosticSeverity {
    /// `error`.
    Error,
    /// `warning`.
    Warning,
    /// `info`.
    Info,
    /// `off`.
    Off,
}

impl DiagnosticSeverity {
    /// The WGSL spelling (`"error"`, `"warning"`, `"info"`, `"off"`).
    pub fn as_str(self) -> &'static str {
        match self {
            DiagnosticSeverity::Error => "error",
            DiagnosticSeverity::Warning => "warning",
            DiagnosticSeverity::Info => "info",
            DiagnosticSeverity::Off => "off",
        }
    }

    /// Parse a severity control name, returning `None` for an unknown name.
    pub fn from_name(name: &str) -> Option<DiagnosticSeverity> {
        match name {
            "error" => Some(DiagnosticSeverity::Error),
            "warning" => Some(DiagnosticSeverity::Warning),
            "info" => Some(DiagnosticSeverity::Info),
            "off" => Some(DiagnosticSeverity::Off),
            _ => None,
        }
    }
}

/// One module directive.
///
/// `name` is the primary name of the directive: the extension name for
/// `enable` / `requires`, or the diagnostic rule name for `diagnostic`.
/// `rule` repeats the diagnostic rule for `diagnostic` directives (and is
/// `None` otherwise), while `severity` is only set for `diagnostic`.
///
/// The whole-directive `span` runs from the directive keyword through the
/// terminating `;`. `name_span` covers the extension / rule name token (for a
/// dotted diagnostic rule it covers both tokens and the `.`), and
/// `severity_span` covers the severity token of a `diagnostic` directive.
#[derive(Clone, Debug, PartialEq)]
pub struct ModuleDirective {
    /// The directive kind: `enable`, `requires` or `diagnostic`.
    pub kind: ModuleDirectiveKind,
    /// Extension name (`enable` / `requires`) or diagnostic rule name.
    pub name: String,
    /// Diagnostic severity for `diagnostic`; `None` for other directives.
    pub severity: Option<DiagnosticSeverity>,
    /// Diagnostic rule name for `diagnostic`; `None` for other directives.
    pub rule: Option<String>,
    /// Span of the whole directive, including the terminating `;`.
    pub span: Span,
    /// Span of the extension name token / diagnostic rule name.
    pub name_span: Span,
    /// Span of the diagnostic severity token (`diagnostic` only).
    pub severity_span: Option<Span>,
}

impl ModuleDirective {
    /// Whether this is an `enable` directive.
    pub fn is_enable(&self) -> bool {
        self.kind == ModuleDirectiveKind::Enable
    }

    /// Whether this is a `requires` directive.
    pub fn is_requires(&self) -> bool {
        self.kind == ModuleDirectiveKind::Requires
    }

    /// Whether this is a `diagnostic` directive.
    pub fn is_diagnostic(&self) -> bool {
        self.kind == ModuleDirectiveKind::Diagnostic
    }

    /// The extension name of an `enable` / `requires` directive.
    pub fn extension_name(&self) -> Option<&str> {
        match self.kind {
            ModuleDirectiveKind::Enable | ModuleDirectiveKind::Requires => {
                Some(self.name.as_str())
            }
            ModuleDirectiveKind::Diagnostic => None,
        }
    }

    /// The diagnostic rule name of a `diagnostic` directive.
    pub fn diagnostic_rule(&self) -> Option<&str> {
        match self.kind {
            ModuleDirectiveKind::Diagnostic => match &self.rule {
                Some(rule) => Some(rule.as_str()),
                None => Some(self.name.as_str()),
            },
            _ => None,
        }
    }

    /// The diagnostic severity of a `diagnostic` directive.
    pub fn diagnostic_severity(&self) -> Option<DiagnosticSeverity> {
        match self.kind {
            ModuleDirectiveKind::Diagnostic => self.severity,
            _ => None,
        }
    }
}

/// The kind of a known WGSL extension name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExtensionKind {
    /// An enable-extension, requested with `enable`.
    Enable,
    /// A language extension, documented with `requires`.
    Language,
}

/// WGSL enable-extension names known to this port, in canonical spelling.
///
/// `primitive_index`, `clip_distances`, `subgroups`, `f16` and
/// `dual_source_blending` are WGSL enable-extensions. `linear_indexing` and
/// `f64` are accepted by this port's registry for forward compatibility even
/// though they are not ratified WGSL enable-extension names in every spec
/// revision.
pub const ENABLE_EXTENSIONS: [&str; 7] = [
    "primitive_index",
    "clip_distances",
    "linear_indexing",
    "subgroups",
    "f16",
    "f64",
    "dual_source_blending",
];

/// WGSL language-extension names known to this port, in canonical spelling.
pub const LANGUAGE_EXTENSIONS: [&str; 4] = [
    "packed_4x8_integer_dot_product",
    "unrestricted_pointer_parameters",
    "pointer_composite_access",
    "readonly_and_readwrite_storage_textures",
];

/// Standard WGSL diagnostic rule names known to this port.
///
/// A diagnostic rule name may also be a namespaced `namespace.rule` pair (two
/// diagnostic name tokens separated by a `.`); see
/// [`is_valid_diagnostic_rule`].
pub const DIAGNOSTIC_RULES: [&str; 2] = ["derivative_uniformity", "subgroup_uniformity"];

/// Look up an extension name in the canonical (or explicitly aliased) table.
fn lookup_extension_name(name: &str) -> Option<&'static str> {
    let mut i = 0;
    while i < ENABLE_EXTENSIONS.len() {
        if ENABLE_EXTENSIONS[i] == name {
            return Some(ENABLE_EXTENSIONS[i]);
        }
        i += 1;
    }
    i = 0;
    while i < LANGUAGE_EXTENSIONS.len() {
        if LANGUAGE_EXTENSIONS[i] == name {
            return Some(LANGUAGE_EXTENSIONS[i]);
        }
        i += 1;
    }
    // Aliases: the WebGPU feature-style spellings and `shader-f16` /
    // `shader-f64`. Hyphenated names are also normalized before this lookup
    // by `canonical_extension_name`.
    if name == "shader_f16" {
        return Some("f16");
    }
    if name == "shader_f64" {
        return Some("f64");
    }
    None
}

/// The canonical spelling of a known extension name, if `name` is known.
///
/// Aliases accepted: `shader-f16` / `shader_f16` for `f16`, `shader-f64` /
/// `shader_f64` for `f64`, and any hyphenated WebGPU-feature-style spelling
/// (for example `dual-source-blending` or `primitive-index`) of a known name.
pub fn canonical_extension_name(name: &str) -> Option<&'static str> {
    if let Some(canonical) = lookup_extension_name(name) {
        return Some(canonical);
    }
    // Retry after replacing `-` with `_` (WebGPU feature names use hyphens).
    let bytes = name.as_bytes();
    let mut normalized = String::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'-' {
            normalized.push('_');
        } else {
            normalized.push(bytes[i] as char);
        }
        i += 1;
    }
    lookup_extension_name(normalized.as_str())
}

/// Whether `name` is a known extension name or alias.
pub fn is_known_extension(name: &str) -> bool {
    canonical_extension_name(name).is_some()
}

/// The kind (enable-extension or language extension) of a known extension name.
pub fn extension_kind(name: &str) -> Option<ExtensionKind> {
    let canonical = match canonical_extension_name(name) {
        Some(value) => value,
        None => return None,
    };
    let mut i = 0;
    while i < LANGUAGE_EXTENSIONS.len() {
        if LANGUAGE_EXTENSIONS[i] == canonical {
            return Some(ExtensionKind::Language);
        }
        i += 1;
    }
    Some(ExtensionKind::Enable)
}

/// Normalize an extension name for set comparisons: the canonical spelling
/// for a known name (so aliases compare equal), otherwise the input unchanged.
pub fn normalize_extension_name<'a>(name: &'a str) -> &'a str {
    match canonical_extension_name(name) {
        Some(canonical) => canonical,
        None => name,
    }
}

/// Whether `rule` is a valid diagnostic rule name: a standard rule from
/// [`DIAGNOSTIC_RULES`], or a namespaced `namespace.rule` pair of non-empty
/// diagnostic name tokens.
pub fn is_valid_diagnostic_rule(rule: &str) -> bool {
    let mut i = 0;
    while i < DIAGNOSTIC_RULES.len() {
        if DIAGNOSTIC_RULES[i] == rule {
            return true;
        }
        i += 1;
    }
    let bytes = rule.as_bytes();
    let mut dots: usize = 0;
    let mut dot_index: usize = 0;
    i = 0;
    while i < bytes.len() {
        if bytes[i] == b'.' {
            dots += 1;
            dot_index = i;
        }
        i += 1;
    }
    dots == 1 && dot_index > 0 && dot_index + 1 < bytes.len()
}

/// The extension required by an extension-gated `@builtin` value name.
///
/// Returns `None` for core built-ins and unknown names. The table mirrors the
/// WGSL §13.3.1.1 built-in value table used by
/// [`crate::wgsl_interface::Builtin::required_extension`]:
///
/// * `primitive_index` -> `primitive_index`
/// * `clip_distances` -> `clip_distances`
/// * `global_invocation_index`, `workgroup_index` -> `linear_indexing`
/// * `subgroup_invocation_id`, `subgroup_size`, `subgroup_id`,
///   `num_subgroups` -> `subgroups`
pub fn builtin_required_extension(name: &str) -> Option<&'static str> {
    match name {
        "primitive_index" => Some("primitive_index"),
        "clip_distances" => Some("clip_distances"),
        "global_invocation_index" | "workgroup_index" => Some("linear_indexing"),
        "subgroup_invocation_id" | "subgroup_size" | "subgroup_id" | "num_subgroups" => {
            Some("subgroups")
        }
        _ => None,
    }
}

// ===========================================================================
// Abstract syntax tree: module, attributes, declarations
// ===========================================================================

/// A parsed WGSL module: a sequence of module-level items.
#[derive(Clone, Debug, PartialEq)]
pub struct Module {
    /// Module directives (`enable`, `requires`, `diagnostic`) in source order.
    ///
    /// Directives always precede [`Module::items`]. A comma-separated
    /// extension list produces one entry per name, in list order; all entries
    /// carry the span of the whole directive.
    pub directives: Vec<ModuleDirective>,
    /// The module-level declarations in source order. Empty `;` declarations
    /// are skipped and do not produce items.
    pub items: Vec<ModuleItem>,
    /// The span of the whole source text (`0..source.len()`).
    pub span: Span,
}

/// A module-level declaration.
#[derive(Clone, Debug, PartialEq)]
pub enum ModuleItem {
    Struct(StructDecl),
    Alias(AliasDecl),
    GlobalVar(VarDecl),
    Const(ConstDecl),
    Override(OverrideDecl),
    Function(FunctionDecl),
    ConstAssert(ConstAssert),
}

/// One attribute: `@name` or `@name(arg, ...)`.
///
/// Attribute names and arguments are stored as written; no attribute name,
/// placement or arity validation is performed.
#[derive(Clone, Debug, PartialEq)]
pub struct Attribute {
    /// The attribute name without the leading `@` (for example
    /// `"workgroup_size"` or `"builtin"`).
    pub name: String,
    /// Span of the name token only.
    pub name_span: Span,
    /// Argument expressions in source order (`@name` has no arguments).
    pub args: Vec<Expr>,
    /// Span from the `@` through the closing `)` (or through the name for an
    /// attribute without arguments).
    pub span: Span,
}

impl Attribute {
    /// Whether this attribute is named `name`.
    pub fn is(&self, name: &str) -> bool {
        self.name.as_str() == name
    }

    /// The argument expression at `index`, if present.
    pub fn arg(&self, index: usize) -> Option<&Expr> {
        if index < self.args.len() {
            Some(&self.args[index])
        } else {
            None
        }
    }
}

/// Find the first attribute named `name` in `attributes`.
pub fn find_attribute<'a>(attributes: &'a [Attribute], name: &str) -> Option<&'a Attribute> {
    let mut i: usize = 0;
    while i < attributes.len() {
        if attributes[i].name.as_str() == name {
            return Some(&attributes[i]);
        }
        i += 1;
    }
    None
}

/// `struct Name { ... }`.
#[derive(Clone, Debug, PartialEq)]
pub struct StructDecl {
    /// Struct-level attributes (parsed generically; WGSL does not define any
    /// struct attributes, but the parser accepts and records them).
    pub attributes: Vec<Attribute>,
    pub name: String,
    pub name_span: Span,
    pub members: Vec<StructMember>,
    /// From the first leading attribute (or `struct`) through `}`.
    pub span: Span,
}

/// One member of a [`StructDecl`].
#[derive(Clone, Debug, PartialEq)]
pub struct StructMember {
    pub attributes: Vec<Attribute>,
    pub name: String,
    pub name_span: Span,
    pub ty: Type,
    /// From the first member attribute (or the member name) through the type.
    pub span: Span,
}

/// `alias Name = Type;`.
#[derive(Clone, Debug, PartialEq)]
pub struct AliasDecl {
    pub attributes: Vec<Attribute>,
    pub name: String,
    pub name_span: Span,
    pub ty: Type,
    /// From the first leading attribute (or `alias`) through the type; the
    /// terminating `;` is not included.
    pub span: Span,
}

/// A `var` declaration, used at module scope and inside functions.
#[derive(Clone, Debug, PartialEq)]
pub struct VarDecl {
    /// Attributes preceding the declaration (always empty for local `var`).
    pub attributes: Vec<Attribute>,
    pub name: String,
    pub name_span: Span,
    /// The optional `var<address_space, ...>` template list: the first word.
    /// Its value is not validated.
    pub address_space: Option<String>,
    pub address_space_span: Option<Span>,
    /// The optional second template-list word (access mode, e.g.
    /// `"read_write"`). Its value is not validated.
    pub access_mode: Option<String>,
    pub access_mode_span: Option<Span>,
    /// The declared type, if a `: Type` annotation is present.
    pub ty: Option<Type>,
    /// The initializer, if `= expr` is present.
    pub init: Option<Expr>,
    /// From the first attribute (or `var`) through the type / initializer.
    pub span: Span,
}

/// A `let` declaration (function scope only).
#[derive(Clone, Debug, PartialEq)]
pub struct LetDecl {
    pub name: String,
    pub name_span: Span,
    pub ty: Option<Type>,
    pub init: Expr,
    /// From `let` through the initializer expression.
    pub span: Span,
}

/// A `const` declaration, used at module scope and inside functions.
#[derive(Clone, Debug, PartialEq)]
pub struct ConstDecl {
    /// Attributes preceding the declaration (always empty for local `const`).
    pub attributes: Vec<Attribute>,
    pub name: String,
    pub name_span: Span,
    pub ty: Option<Type>,
    pub init: Expr,
    /// From the first attribute (or `const`) through the initializer.
    pub span: Span,
}

/// An `override` declaration.
#[derive(Clone, Debug, PartialEq)]
pub struct OverrideDecl {
    pub attributes: Vec<Attribute>,
    pub name: String,
    pub name_span: Span,
    pub ty: Option<Type>,
    pub init: Option<Expr>,
    /// From the first attribute (or `override`) through the type / initializer.
    pub span: Span,
}

/// A `const_assert expr;` declaration.
#[derive(Clone, Debug, PartialEq)]
pub struct ConstAssert {
    pub expr: Expr,
    /// From `const_assert` through the expression (the `;` is not included).
    pub span: Span,
}

/// A function declaration.
#[derive(Clone, Debug, PartialEq)]
pub struct FunctionDecl {
    /// Attributes preceding `fn` (`@vertex`, `@fragment`, `@compute`,
    /// `@workgroup_size(...)`, `@must_use`, ...).
    pub attributes: Vec<Attribute>,
    pub name: String,
    pub name_span: Span,
    pub params: Vec<Param>,
    /// The optional `-> @attr Type` return type.
    pub result: Option<FunctionResult>,
    pub body: Block,
    /// From the first leading attribute (or `fn`) through the closing `}` of
    /// the body.
    pub span: Span,
}

/// One formal parameter of a [`FunctionDecl`].
#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub attributes: Vec<Attribute>,
    pub name: String,
    pub name_span: Span,
    pub ty: Type,
    /// From the first parameter attribute (or the parameter name) through the
    /// type.
    pub span: Span,
}

/// The return type of a function together with its preceding attributes
/// (`-> @location(0) vec4<f32>`, `-> @builtin(position) vec4<f32>`, ...).
#[derive(Clone, Debug, PartialEq)]
pub struct FunctionResult {
    pub attributes: Vec<Attribute>,
    pub ty: Type,
    /// From the first return-type attribute (or the type) through the type.
    pub span: Span,
}

/// A list of entry points extracted from a [`Module`].
#[derive(Clone, Debug, PartialEq)]
pub struct EntryPoint {
    /// The function name.
    pub name: String,
    /// The stage from the function's `@vertex` / `@fragment` / `@compute`
    /// attribute.
    pub stage: ShaderStage,
    /// Index of the function in [`Module::items`].
    pub function_index: usize,
    /// The arguments of the function's `@workgroup_size(...)` attribute, if
    /// it has one with one to three arguments.
    pub workgroup_size: Option<WorkgroupSize>,
    /// The function's span.
    pub span: Span,
}

/// The expression arguments of `@workgroup_size(x[, y[, z]])`.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkgroupSize {
    /// The first (x) argument. Always present when a `WorkgroupSize` exists.
    pub x: Expr,
    /// The optional second (y) argument.
    pub y: Option<Expr>,
    /// The optional third (z) argument.
    pub z: Option<Expr>,
    /// The span of the `@workgroup_size(...)` attribute.
    pub span: Span,
}

impl FunctionDecl {
    /// Find the first attribute named `name` on the function.
    pub fn attribute(&self, name: &str) -> Option<&Attribute> {
        find_attribute(&self.attributes, name)
    }

    /// Whether the function carries an attribute named `name`.
    pub fn has_attribute(&self, name: &str) -> bool {
        match self.attribute(name) {
            Some(_) => true,
            None => false,
        }
    }

    /// The shader stage from the first `@vertex` / `@fragment` / `@compute`
    /// attribute, if the function is an entry point.
    pub fn stage(&self) -> Option<ShaderStage> {
        let mut i: usize = 0;
        while i < self.attributes.len() {
            let name = self.attributes[i].name.as_str();
            if name == "vertex" {
                return Some(ShaderStage::Vertex);
            }
            if name == "fragment" {
                return Some(ShaderStage::Fragment);
            }
            if name == "compute" {
                return Some(ShaderStage::Compute);
            }
            i += 1;
        }
        None
    }
}

impl Module {
    /// The canonical names of the extensions enabled by `enable` directives,
    /// in directive order (duplicates removed, aliases normalized).
    pub fn enabled_extensions(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut i = 0;
        while i < self.directives.len() {
            if self.directives[i].kind == ModuleDirectiveKind::Enable {
                let name = normalize_extension_name(self.directives[i].name.as_str());
                let mut owned = String::new();
                owned.push_str(name);
                if !out.contains(&owned) {
                    out.push(owned);
                }
            }
            i += 1;
        }
        out
    }

    /// The canonical names of the extensions named by `requires`
    /// directives, in directive order (duplicates removed, aliases
    /// normalized).
    pub fn required_extensions(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut i = 0;
        while i < self.directives.len() {
            if self.directives[i].kind == ModuleDirectiveKind::Requires {
                let name = normalize_extension_name(self.directives[i].name.as_str());
                let mut owned = String::new();
                owned.push_str(name);
                if !out.contains(&owned) {
                    out.push(owned);
                }
            }
            i += 1;
        }
        out
    }

    /// Whether an `enable` directive enables `name` (aliases accepted).
    pub fn is_extension_enabled(&self, name: &str) -> bool {
        let wanted = normalize_extension_name(name);
        let mut i = 0;
        while i < self.directives.len() {
            if self.directives[i].kind == ModuleDirectiveKind::Enable
                && normalize_extension_name(self.directives[i].name.as_str()) == wanted
            {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Whether a `requires` directive names `name` (aliases accepted).
    pub fn is_extension_required(&self, name: &str) -> bool {
        let wanted = normalize_extension_name(name);
        let mut i = 0;
        while i < self.directives.len() {
            if self.directives[i].kind == ModuleDirectiveKind::Requires
                && normalize_extension_name(self.directives[i].name.as_str()) == wanted
            {
                return true;
            }
            i += 1;
        }
        false
    }

    /// List the entry points (`@vertex` / `@fragment` / `@compute` functions)
    /// in item order. A function with more than one stage attribute is listed
    /// once, under the first stage attribute in source order.
    pub fn entry_points(&self) -> Vec<EntryPoint> {
        let mut entry_points: Vec<EntryPoint> = Vec::new();
        let mut i: usize = 0;
        while i < self.items.len() {
            if let ModuleItem::Function(function) = &self.items[i] {
                if let Some(stage) = function.stage() {
                    let mut workgroup_size: Option<WorkgroupSize> = None;
                    if let Some(attribute) = function.attribute("workgroup_size") {
                        workgroup_size = workgroup_size_from_attribute(attribute);
                    }
                    let mut name = String::new();
                    name.push_str(&function.name);
                    entry_points.push(EntryPoint {
                        name,
                        stage,
                        function_index: i,
                        workgroup_size,
                        span: function.span,
                    });
                }
            }
            i += 1;
        }
        entry_points
    }

    /// Find a function declaration by name.
    pub fn find_function(&self, name: &str) -> Option<&FunctionDecl> {
        let mut i: usize = 0;
        while i < self.items.len() {
            if let ModuleItem::Function(function) = &self.items[i] {
                if function.name.as_str() == name {
                    return Some(function);
                }
            }
            i += 1;
        }
        None
    }

    /// Find a struct declaration by name.
    pub fn find_struct(&self, name: &str) -> Option<&StructDecl> {
        let mut i: usize = 0;
        while i < self.items.len() {
            if let ModuleItem::Struct(decl) = &self.items[i] {
                if decl.name.as_str() == name {
                    return Some(decl);
                }
            }
            i += 1;
        }
        None
    }

    /// Find a module-scope `var` declaration by name.
    pub fn find_global_var(&self, name: &str) -> Option<&VarDecl> {
        let mut i: usize = 0;
        while i < self.items.len() {
            if let ModuleItem::GlobalVar(decl) = &self.items[i] {
                if decl.name.as_str() == name {
                    return Some(decl);
                }
            }
            i += 1;
        }
        None
    }
}

fn workgroup_size_from_attribute(attribute: &Attribute) -> Option<WorkgroupSize> {
    let count = attribute.args.len();
    if count < 1 || count > 3 {
        return None;
    }
    let x = attribute.args[0].clone();
    let mut y: Option<Expr> = None;
    let mut z: Option<Expr> = None;
    if count >= 2 {
        y = Some(attribute.args[1].clone());
    }
    if count >= 3 {
        z = Some(attribute.args[2].clone());
    }
    Some(WorkgroupSize {
        x,
        y,
        z,
        span: attribute.span,
    })
}

// ===========================================================================
// Abstract syntax tree: types
// ===========================================================================

/// A WGSL type specifier with its source span.
#[derive(Clone, Debug, PartialEq)]
pub struct Type {
    pub kind: TypeKind,
    /// Span of the whole type specifier (from its first name token through
    /// the closing `>` for a generic type).
    pub span: Span,
}

/// The shape of a [`Type`].
#[derive(Clone, Debug, PartialEq)]
pub enum TypeKind {
    /// A predeclared scalar type (`f32`, `i32`, `u32`, `bool`, ...).
    Scalar(Scalar),
    /// `vec2<T>`, `vec3<T>` or `vec4<T>`; `size` is 2, 3 or 4.
    Vector { size: u8, element: Box<Type> },
    /// `matCxR<T>`; `columns` is C and `rows` is R (each 2..=4).
    Matrix {
        columns: u8,
        rows: u8,
        element: Box<Type>,
    },
    /// `array<T>` (no count) or `array<T, N>` (`count` is the N expression).
    Array {
        element: Box<Type>,
        count: Option<Box<Expr>>,
    },
    /// `atomic<T>`.
    Atomic { element: Box<Type> },
    /// `ptr<address_space, target[, access_mode]>`.
    Pointer {
        address_space: String,
        address_space_span: Span,
        target: Box<Type>,
        access_mode: Option<String>,
        access_mode_span: Option<Span>,
    },
    /// A plain named type: a struct, an alias, `sampler`,
    /// `sampler_comparison`, a non-generic texture type, or any unresolved
    /// name.
    Named { name: String, name_span: Span },
    /// Any other generic type application, with arguments in source order.
    /// This includes sampled and storage texture types
    /// (`texture_2d<f32>`, `texture_storage_2d<rgba8unorm, write>`),
    /// `binding_array<T[, N]>` and unknown generic names.
    Generic {
        name: String,
        name_span: Span,
        args: Vec<TemplateArg>,
    },
}

impl Type {
    /// The scalar type, if this is a predeclared scalar directly. Aliases are
    /// `TypeKind::Named` and are not resolved.
    pub fn as_scalar(&self) -> Option<Scalar> {
        match self.kind {
            TypeKind::Scalar(scalar) => Some(scalar),
            _ => None,
        }
    }

    /// The name of a named or generic type (`Named` / `Generic`), if any.
    pub fn name(&self) -> Option<&str> {
        match &self.kind {
            TypeKind::Named { name, .. } => Some(name.as_str()),
            TypeKind::Generic { name, .. } => Some(name.as_str()),
            _ => None,
        }
    }
}

/// One template-list argument.
///
/// WGSL syntactically treats every template argument as an expression; this
/// AST distinguishes the type arguments that type generators expect (for
/// example the `f32` in `vec3<f32>` or the `vec4<f32>` in
/// `array<vec4<f32>>`) from constant expressions (for example the `4` in
/// `array<f32, 4>`).
#[derive(Clone, Debug, PartialEq)]
pub enum TemplateArg {
    Type(Type),
    Expr(Expr),
}

// ===========================================================================
// Abstract syntax tree: statements and expressions
// ===========================================================================

/// A brace-delimited sequence of statements.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub statements: Vec<Statement>,
    /// Span from the opening `{` through the closing `}`.
    pub span: Span,
}

/// A statement together with its span (including the terminating `;` for
/// statements that have one).
#[derive(Clone, Debug, PartialEq)]
pub struct Statement {
    pub kind: StatementKind,
    pub span: Span,
}

/// A `loop`'s optional `continuing { ... }` block.
#[derive(Clone, Debug, PartialEq)]
pub struct Continuing {
    /// The statements of the `continuing` block (excluding `break if`, which
    /// is stored separately in `break_if`).
    pub block: Block,
    /// The condition of a trailing `break if expr;`, if present.
    pub break_if: Option<Expr>,
    /// Span from the `continuing` keyword through the closing `}`.
    pub span: Span,
}

/// One selector of a `switch` case clause.
///
/// WGSL writes a case clause as `case <selector>, ... { ... }`, where each
/// selector is either a const expression or the `default` keyword (a
/// `default` selector makes the clause the switch's default clause). The
/// parser keeps the selectors in source order and does not evaluate them.
#[derive(Clone, Debug, PartialEq)]
pub enum SwitchSelector {
    /// A const-expression selector (evaluated and validated by the semantic
    /// layer).
    Expr(Expr),
    /// The `default` keyword, with its own span. It may appear alone
    /// (`default: { ... }`) or as one of several selectors
    /// (`case 1, default: { ... }`).
    Default(Span),
}

/// One `case ... { ... }` or `default ... { ... }` clause of a `switch`.
///
/// The clause body is always a brace-delimited [`Block`] (the WGSL grammar
/// uses a `compound_statement`); the colon after the selector list is
/// optional in WGSL and is not represented in the AST.
#[derive(Clone, Debug, PartialEq)]
pub struct SwitchCase {
    /// The clause's selectors in source order. A `default`-alone clause has
    /// exactly one [`SwitchSelector::Default`]; a `case` clause has one or
    /// more selectors (possibly including `default`).
    pub selectors: Vec<SwitchSelector>,
    /// Body of the clause.
    pub body: Block,
    /// Span from the `case` / `default` keyword through the closing `}` of
    /// the body.
    pub span: Span,
}

/// The kind of a [`Statement`].
#[derive(Clone, Debug, PartialEq)]
pub enum StatementKind {
    /// `;`
    Empty,
    /// `{ ... }`
    Block(Block),
    /// A local `var` declaration (without its terminating `;`).
    Var(VarDecl),
    /// A local `let` declaration.
    Let(LetDecl),
    /// A local `const` declaration.
    Const(ConstDecl),
    /// `return;` or `return expr;`.
    Return(Option<Expr>),
    /// `if condition { ... } else if ... else { ... }`.
    ///
    /// An `else if` chain is represented as an `else_block` containing a
    /// single nested `If` statement.
    If {
        condition: Expr,
        then_block: Block,
        else_block: Option<Block>,
    },
    /// `for (init; condition; update) { ... }`.
    ///
    /// `init` and `update` are statements without a terminating `;` (they may
    /// be `Var` / `Let` / `Const`, `Assign`, `Increment`, `Decrement`, `Expr`
    /// or — for `update` — `Block`). They are `None` when omitted.
    For {
        init: Option<Box<Statement>>,
        condition: Option<Expr>,
        update: Option<Box<Statement>>,
        body: Block,
    },
    /// `while condition { ... }`.
    While { condition: Expr, body: Block },
    /// `loop { ... continuing { ... break if ...; } }`.
    ///
    /// `body.statements` holds the statements before the optional
    /// `continuing` block; `body.span` covers the entire brace-delimited loop
    /// body including the `continuing` block.
    Loop {
        body: Block,
        continuing: Option<Continuing>,
    },
    /// `switch selector { case <selectors>: { ... } default: { ... } }`.
    ///
    /// `cases` preserves the source order of the clauses. The colon after a
    /// selector list and after `default` is optional in WGSL and is not
    /// stored. Multi-selector clauses (`case 1, 2: { ... }`) and a `default`
    /// selector combined with case selectors (`case 3, default: { ... }`) are
    /// kept literally; the semantic layer expands/validates them.
    Switch {
        /// Selector expression (the value branched on).
        selector: Expr,
        /// `case` / `default` clauses in source order (at least one, as
        /// required by the grammar).
        cases: Vec<SwitchCase>,
    },
    /// `break;`
    Break,
    /// `continue;`
    Continue,
    /// `discard;`
    Discard,
    /// `const_assert expr;`
    ConstAssert(Expr),
    /// `_ = expr;` (phony assignment).
    Phony(Expr),
    /// `target = value;` or `target op= value;` (`op` is `None` for `=` and
    /// `Some(op)` for the compound assignment forms).
    Assign {
        target: Expr,
        op: Option<BinaryOp>,
        value: Expr,
    },
    /// `target++;`
    Increment(Expr),
    /// `target--;`
    Decrement(Expr),
    /// An expression statement (in practice a function call).
    Expr(Expr),
}

/// An expression together with its source span.
#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    /// Span of the whole expression.
    pub span: Span,
}

/// The kind of an [`Expr`].
#[derive(Clone, Debug, PartialEq)]
pub enum ExprKind {
    /// A boolean, numeric or string literal.
    Literal(Literal),
    /// An identifier, optionally followed by a template list
    /// (`vec3<f32>`, `bitcast<u32>`, `N`).
    Ident {
        name: String,
        name_span: Span,
        template_args: Vec<TemplateArg>,
        /// Span of the template list including `<` and `>`, if present.
        template_span: Option<Span>,
    },
    /// A unary operator application.
    Unary { op: UnaryOp, operand: Box<Expr> },
    /// A binary operator application.
    Binary {
        op: BinaryOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    /// A call or constructor expression `callee(args...)`.
    Call { callee: Box<Expr>, args: Vec<Expr> },
    /// An index expression `base[index]`.
    Index { base: Box<Expr>, index: Box<Expr> },
    /// A member access expression `base.field`.
    Member {
        base: Box<Expr>,
        field: String,
        field_span: Span,
    },
    /// A parenthesized expression `(inner)`; parentheses are preserved.
    Paren { inner: Box<Expr> },
}

/// A literal value expression.
#[derive(Clone, Debug, PartialEq)]
pub enum Literal {
    Bool(bool),
    /// A numeric literal as parsed by the lexer (with its suffix and
    /// abstract/concrete type information).
    Number(Number),
    /// A debug-printf string literal (a naga extension recognised by the
    /// lexer). The content is the raw text between the quotes.
    String(String),
}

// ===========================================================================
// Errors
// ===========================================================================

/// The category of a [`ParseError`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ParseErrorKind {
    /// The lexer rejected the source; the original lexical error kind is
    /// preserved.
    Lex(LexErrorKind),
    /// A token was found where a different token, keyword or punctuation was
    /// required.
    UnexpectedToken,
    /// The input ended before a required construct was complete.
    UnexpectedEndOfInput,
    /// An identifier was required (keywords, reserved words and punctuation
    /// are not identifiers).
    ExpectedIdentifier,
    /// A type specifier was required.
    ExpectedType,
    /// An expression was required.
    ExpectedExpression,
    /// A statement was required.
    ExpectedStatement,
    /// A module-level declaration was required.
    ExpectedModuleItem,
    /// A module directive (`enable`, `requires`, `diagnostic`) appears after
    /// a declaration or `const_assert`. WGSL requires every directive to
    /// precede all declarations.
    MisplacedDirective,
    /// A module directive is malformed: a missing extension name, an unknown
    /// diagnostic severity, or a malformed `diagnostic(...)` control.
    InvalidModuleDirective,
    /// A template list was malformed (empty, unterminated, or with an
    /// unexpected argument).
    TemplateList,
    /// A construct that this parser subset deliberately omits (attributes on
    /// `const_assert`).
    UnsupportedConstruct,
    /// Nesting exceeded [`MAX_RECURSION_DEPTH`].
    RecursionLimitExceeded,
}

/// A syntax error with a source span.
///
/// The parser reports the first error only. `message` is a human-readable
/// description such as ``expected `;`, found `}` ``; `position` maps `span` to
/// a 1-based line/column. Like [`crate::wgsl_lexer::LexError`], this type does
/// not implement `Display` or `std::error::Error`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ParseError {
    /// The category of the error.
    pub kind: ParseErrorKind,
    /// A human-readable description of what was expected and what was found.
    pub message: String,
    /// Byte span of the offending token (or the insertion point at end of
    /// input).
    pub span: Span,
}

impl ParseError {
    /// Construct an error from a kind, message and span.
    pub fn new(kind: ParseErrorKind, message: &str, span: Span) -> Self {
        ParseError {
            kind,
            message: copy_text(message),
            span,
        }
    }

    /// The human-readable message (same as the `message` field).
    pub fn message(&self) -> &str {
        self.message.as_str()
    }

    /// The 1-based line and column of the start of the offending span.
    pub fn position(&self, source: &str) -> SourcePosition {
        self.span.start_position(source)
    }
}

fn error_from_lex(error: &LexError) -> ParseError {
    let mut message = String::new();
    message.push_str("lexical error: ");
    message.push_str(error.message());
    ParseError {
        kind: ParseErrorKind::Lex(error.kind.clone()),
        message,
        span: error.span,
    }
}

// ===========================================================================
// Parser state
// ===========================================================================

/// The recursive-descent WGSL parser.
///
/// A `Parser` owns the token buffer produced by [`crate::wgsl_lexer::lex`] and
/// borrows the source text for diagnostics. After a parse error the parser is
/// not expected to produce meaningful results; create a new parser instead.
pub struct Parser<'a> {
    source: &'a str,
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    /// Lex `source` and construct a parser over the resulting token stream.
    ///
    /// Lexical errors are returned immediately as
    /// `ParseErrorKind::Lex`.
    pub fn new(source: &'a str) -> Result<Parser<'a>, ParseError> {
        let tokens = match lex(source) {
            Ok(tokens) => tokens,
            Err(error) => return Err(error_from_lex(&error)),
        };
        Ok(Parser {
            source,
            tokens,
            pos: 0,
            depth: 0,
        })
    }

    /// Construct a parser over a caller-supplied token stream.
    ///
    /// The token stream must come from lexing `source` with template-list
    /// discovery enabled (the default of [`crate::wgsl_lexer::lex`]); the
    /// parser relies on `Punct::TemplateArgsStart` / `Punct::TemplateArgsEnd`
    /// for generic syntax. No validation of the tokens against `source` is
    /// performed.
    pub fn from_tokens(source: &'a str, tokens: Vec<Token>) -> Parser<'a> {
        Parser {
            source,
            tokens,
            pos: 0,
            depth: 0,
        }
    }

    /// The source text this parser was created from.
    pub fn source(&self) -> &'a str {
        self.source
    }

    /// Parse the complete source as a WGSL module.
    ///
    /// This is the method form of [`parse_module`]; it parses from the
    /// current position to end of input. In normal use the parser is freshly
    /// created and the returned [`Module::span`] is
    /// `0..source.len()`.
    pub fn parse_module(&mut self) -> Result<Module, ParseError> {
        self.parse_module_inner()
    }

    /// Parse a standalone expression (for example in a test or tool) and
    /// require the whole input to be consumed.
    pub fn parse_expression(&mut self) -> Result<Expr, ParseError> {
        let expr = self.parse_expr()?;
        self.expect_end("end of input after the expression")?;
        Ok(expr)
    }

    /// Parse a standalone type specifier and require the whole input to be
    /// consumed.
    pub fn parse_type(&mut self) -> Result<Type, ParseError> {
        let ty = self.parse_type_specifier()?;
        self.expect_end("end of input after the type")?;
        Ok(ty)
    }

    // -----------------------------------------------------------------------
    // Token access helpers
    // -----------------------------------------------------------------------

    fn at_end(&self) -> bool {
        self.pos >= self.tokens.len()
    }

    fn peek(&self) -> Option<Token> {
        if self.pos < self.tokens.len() {
            Some(self.tokens[self.pos].clone())
        } else {
            None
        }
    }

    fn peek_n(&self, offset: usize) -> Option<Token> {
        let index = self.pos + offset;
        if index < self.tokens.len() {
            Some(self.tokens[index].clone())
        } else {
            None
        }
    }

    fn at_punct(&self, punct: Punct) -> bool {
        if let Some(token) = self.peek() {
            token.is_punct(punct)
        } else {
            false
        }
    }

    fn at_keyword(&self, keyword: Keyword) -> bool {
        if let Some(token) = self.peek() {
            token.is_keyword(keyword)
        } else {
            false
        }
    }

    fn at_template_start(&self) -> bool {
        self.at_punct(Punct::TemplateArgsStart)
    }

    fn at_template_end(&self) -> bool {
        self.at_punct(Punct::TemplateArgsEnd)
    }

    fn current_start(&self) -> usize {
        if let Some(token) = self.peek() {
            token.span.start
        } else {
            self.source.len()
        }
    }

    fn current_span_or_eof(&self) -> Span {
        if let Some(token) = self.peek() {
            token.span
        } else {
            Span::new(self.source.len(), self.source.len())
        }
    }

    // -----------------------------------------------------------------------
    // Error construction
    // -----------------------------------------------------------------------

    fn describe_token(&self, token: &Token) -> String {
        let mut out = String::new();
        match &token.kind {
            TokenKind::Identifier(name) => {
                out.push_str("identifier `");
                out.push_str(name);
                out.push('`');
            }
            TokenKind::Keyword(keyword) => {
                out.push_str("keyword `");
                out.push_str(keyword.as_str());
                out.push('`');
            }
            TokenKind::ReservedWord(name) => {
                out.push_str("reserved word `");
                out.push_str(name);
                out.push('`');
            }
            TokenKind::Number(_) => {
                out.push_str("number `");
                out.push_str(token.text(self.source));
                out.push('`');
            }
            TokenKind::StringLiteral(_) => {
                out.push_str("string literal");
            }
            TokenKind::Punct(punct) => {
                out.push('`');
                out.push_str(punct.as_str());
                out.push('`');
            }
            _ => {
                out.push_str("token");
            }
        }
        out
    }

    fn expected_error(&self, kind: ParseErrorKind, what: &str) -> ParseError {
        let mut message = String::new();
        message.push_str("expected ");
        message.push_str(what);
        message.push_str(", found ");
        if let Some(token) = self.peek() {
            let described = self.describe_token(&token);
            message.push_str(&described);
        } else {
            message.push_str("end of input");
        }
        let span = self.current_span_or_eof();
        let actual_kind = if self.at_end() {
            ParseErrorKind::UnexpectedEndOfInput
        } else {
            kind
        };
        ParseError {
            kind: actual_kind,
            message,
            span,
        }
    }

    fn error_here(&self, kind: ParseErrorKind, message: &str) -> ParseError {
        ParseError::new(kind, message, self.current_span_or_eof())
    }

    fn error_at(&self, kind: ParseErrorKind, message: &str, span: Span) -> ParseError {
        ParseError::new(kind, message, span)
    }

    fn unsupported_here(&self, message: &str) -> ParseError {
        self.error_here(ParseErrorKind::UnsupportedConstruct, message)
    }

    fn expected_punct_error(&self, punct: Punct) -> ParseError {
        let mut what = String::new();
        what.push('`');
        what.push_str(punct.as_str());
        what.push('`');
        self.expected_error(ParseErrorKind::UnexpectedToken, &what)
    }

    fn expect_punct(&mut self, punct: Punct) -> Result<Token, ParseError> {
        if let Some(token) = self.peek() {
            if token.is_punct(punct) {
                self.pos += 1;
                return Ok(token);
            }
        }
        Err(self.expected_punct_error(punct))
    }

    fn expect_keyword(&mut self, keyword: Keyword) -> Result<Token, ParseError> {
        if let Some(token) = self.peek() {
            if token.is_keyword(keyword) {
                self.pos += 1;
                return Ok(token);
            }
        }
        let mut what = String::new();
        what.push('`');
        what.push_str(keyword.as_str());
        what.push('`');
        Err(self.expected_error(ParseErrorKind::UnexpectedToken, &what))
    }

    fn expect_identifier(&mut self, what: &str) -> Result<(String, Span), ParseError> {
        if let Some(token) = self.peek() {
            if let TokenKind::Identifier(name) = &token.kind {
                let owned = copy_text(name);
                let span = token.span;
                self.pos += 1;
                return Ok((owned, span));
            }
        }
        Err(self.expected_error(ParseErrorKind::ExpectedIdentifier, what))
    }

    fn expect_word(&mut self, what: &str) -> Result<(String, Span), ParseError> {
        if let Some(token) = self.peek() {
            match &token.kind {
                TokenKind::Identifier(name) => {
                    let owned = copy_text(name);
                    let span = token.span;
                    self.pos += 1;
                    return Ok((owned, span));
                }
                TokenKind::Keyword(keyword) => {
                    let owned = copy_text(keyword.as_str());
                    let span = token.span;
                    self.pos += 1;
                    return Ok((owned, span));
                }
                _ => {}
            }
        }
        Err(self.expected_error(ParseErrorKind::ExpectedIdentifier, what))
    }

    fn expect_template_start(&mut self) -> Result<Token, ParseError> {
        if let Some(token) = self.peek() {
            if token.is_punct(Punct::TemplateArgsStart) {
                self.pos += 1;
                return Ok(token);
            }
        }
        Err(self.expected_error(
            ParseErrorKind::TemplateList,
            "`<` to start a template list",
        ))
    }

    fn expect_template_end(&mut self) -> Result<Token, ParseError> {
        if let Some(token) = self.peek() {
            if token.is_punct(Punct::TemplateArgsEnd) {
                self.pos += 1;
                return Ok(token);
            }
        }
        Err(self.expected_error(
            ParseErrorKind::TemplateList,
            "`>` to close a template list",
        ))
    }

    fn expect_end(&mut self, what: &str) -> Result<(), ParseError> {
        if self.at_end() {
            Ok(())
        } else {
            Err(self.expected_error(ParseErrorKind::UnexpectedToken, what))
        }
    }

    // -----------------------------------------------------------------------
    // Recursion guard
    // -----------------------------------------------------------------------

    fn enter_depth(&mut self) -> Result<(), ParseError> {
        if self.depth >= MAX_RECURSION_DEPTH {
            return Err(ParseError::new(
                ParseErrorKind::RecursionLimitExceeded,
                "parser recursion limit exceeded",
                self.current_span_or_eof(),
            ));
        }
        self.depth += 1;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Attributes
    // -----------------------------------------------------------------------

    fn parse_attributes(&mut self) -> Result<Vec<Attribute>, ParseError> {
        let mut attributes: Vec<Attribute> = Vec::new();
        while self.at_punct(Punct::At) {
            let attribute = self.parse_attribute()?;
            attributes.push(attribute);
        }
        Ok(attributes)
    }

    fn parse_attribute(&mut self) -> Result<Attribute, ParseError> {
        let at = self.expect_punct(Punct::At)?;
        let (name, name_span) = self.expect_word("an attribute name")?;
        let mut args: Vec<Expr> = Vec::new();
        let mut end = name_span;
        if self.at_punct(Punct::LParen) {
            self.pos += 1;
            if self.at_punct(Punct::RParen) {
                end = self.expect_punct(Punct::RParen)?.span;
            } else {
                loop {
                    let arg = self.parse_expr()?;
                    args.push(arg);
                    if self.at_punct(Punct::Comma) {
                        self.pos += 1;
                        if self.at_punct(Punct::RParen) {
                            break;
                        }
                        continue;
                    }
                    break;
                }
                end = self.expect_punct(Punct::RParen)?.span;
            }
        }
        let span = Span::new(at.span.start, end.end);
        Ok(Attribute {
            name,
            name_span,
            args,
            span,
        })
    }

    // -----------------------------------------------------------------------
    // Module-level declarations
    // -----------------------------------------------------------------------

    /// Read an extension name / diagnostic rule / severity token.
    ///
    /// WGSL extension names and diagnostic names are context-dependent names:
    /// they may be spelled like a keyword or a reserved word, in which case
    /// they are not interpreted as that keyword. This helper therefore accepts
    /// identifiers, keywords and reserved words.
    fn expect_directive_name(&mut self, what: &str) -> Result<(String, Span), ParseError> {
        if let Some(token) = self.peek() {
            match &token.kind {
                TokenKind::Identifier(name) => {
                    let owned = copy_text(name);
                    let span = token.span;
                    self.pos += 1;
                    return Ok((owned, span));
                }
                TokenKind::Keyword(keyword) => {
                    let owned = copy_text(keyword.as_str());
                    let span = token.span;
                    self.pos += 1;
                    return Ok((owned, span));
                }
                TokenKind::ReservedWord(name) => {
                    let owned = copy_text(name);
                    let span = token.span;
                    self.pos += 1;
                    return Ok((owned, span));
                }
                _ => {}
            }
        }
        Err(self.expected_error(ParseErrorKind::ExpectedIdentifier, what))
    }

    /// Parse `'enable' enable_extension_list ';'` or
    /// `'requires' language_extension_list ';'` and append one
    /// [`ModuleDirective`] per listed extension name.
    fn parse_extension_directive(
        &mut self,
        kind: ModuleDirectiveKind,
        directives: &mut Vec<ModuleDirective>,
    ) -> Result<(), ParseError> {
        let keyword = match kind {
            ModuleDirectiveKind::Enable => Keyword::Enable,
            ModuleDirectiveKind::Requires => Keyword::Requires,
            ModuleDirectiveKind::Diagnostic => Keyword::Diagnostic,
        };
        let start_token = self.expect_keyword(keyword)?;
        let mut names: Vec<(String, Span)> = Vec::new();
        loop {
            let (name, name_span) = self.expect_extension_name()?;
            names.push((name, name_span));
            if self.at_punct(Punct::Comma) {
                self.pos += 1;
                // The grammar allows a trailing comma before `;`.
                if self.at_punct(Punct::Semicolon) {
                    break;
                }
                continue;
            }
            break;
        }
        let semicolon = self.expect_punct(Punct::Semicolon)?;
        let span = Span::new(start_token.span.start, semicolon.span.end);
        let mut i = 0;
        while i < names.len() {
            directives.push(ModuleDirective {
                kind,
                name: names[i].0.clone(),
                severity: None,
                rule: None,
                span,
                name_span: names[i].1,
                severity_span: None,
            });
            i += 1;
        }
        Ok(())
    }

    /// Read an extension name in a directive.
    ///
    /// In addition to a single context-dependent name token (identifier,
    /// keyword or reserved word), this parser also accepts the hyphenated
    /// WebGPU-feature-style spelling of a known extension (`primitive-index`,
    /// `dual-source-blending`, `shader-f16`) by joining
    /// `word '-' word` tokens. WGSL itself only spells extension names with
    /// underscores; the hyphenated forms are a lenient alias accepted by this
    /// subset's extension registry. The returned name keeps the source
    /// spelling (including hyphens); [`canonical_extension_name`] normalizes
    /// it for set comparisons.
    fn expect_extension_name(&mut self) -> Result<(String, Span), ParseError> {
        let (first, first_span) = self.expect_directive_name("an extension name")?;
        let mut name = first;
        let mut span = first_span;
        loop {
            if !self.at_punct(Punct::Minus) {
                break;
            }
            // Only join when a word token follows the `-`; otherwise leave the
            // `-` for the caller (which produces the usual expected-`;` error).
            let follows_word = match self.peek_n(1) {
                Some(token) => match &token.kind {
                    TokenKind::Identifier(_)
                    | TokenKind::Keyword(_)
                    | TokenKind::ReservedWord(_) => true,
                    _ => false,
                },
                None => false,
            };
            if !follows_word {
                break;
            }
            self.pos += 1;
            let (next, next_span) = self.expect_directive_name("an extension name after `-`")?;
            name.push('-');
            name.push_str(next.as_str());
            span = Span::new(span.start, next_span.end);
        }
        Ok((name, span))
    }

    /// Parse a diagnostic rule name: one context-dependent name token, or two
    /// separated by a `.` (a namespaced `namespace.rule` name).
    fn parse_diagnostic_rule_name(&mut self) -> Result<(String, Span), ParseError> {
        let (first, first_span) = self.expect_directive_name("a diagnostic rule name")?;
        if self.at_punct(Punct::Period) {
            self.pos += 1;
            let (second, second_span) =
                self.expect_directive_name("a diagnostic rule name after `.`")?;
            let mut rule = String::new();
            rule.push_str(first.as_str());
            rule.push('.');
            rule.push_str(second.as_str());
            return Ok((rule, Span::new(first_span.start, second_span.end)));
        }
        Ok((first, first_span))
    }

    /// Parse `diagnostic ( severity , rule [,] ) ;`.
    fn parse_diagnostic_directive(
        &mut self,
        directives: &mut Vec<ModuleDirective>,
    ) -> Result<(), ParseError> {
        let start_token = self.expect_keyword(Keyword::Diagnostic)?;
        self.expect_punct(Punct::LParen)?;
        let (severity_name, severity_span) =
            self.expect_directive_name("a diagnostic severity (`error`, `warning`, `info` or `off`)")?;
        let severity = match DiagnosticSeverity::from_name(severity_name.as_str()) {
            Some(value) => value,
            None => {
                let mut message = String::new();
                message.push_str("unknown diagnostic severity `");
                message.push_str(severity_name.as_str());
                message.push_str("`; expected `error`, `warning`, `info` or `off`");
                return Err(ParseError::new(
                    ParseErrorKind::InvalidModuleDirective,
                    message.as_str(),
                    severity_span,
                ));
            }
        };
        self.expect_punct(Punct::Comma)?;
        let (rule, name_span) = self.parse_diagnostic_rule_name()?;
        // The grammar allows an optional trailing comma before `)`.
        if self.at_punct(Punct::Comma) {
            self.pos += 1;
        }
        self.expect_punct(Punct::RParen)?;
        let semicolon = self.expect_punct(Punct::Semicolon)?;
        let span = Span::new(start_token.span.start, semicolon.span.end);
        directives.push(ModuleDirective {
            kind: ModuleDirectiveKind::Diagnostic,
            name: rule.clone(),
            severity: Some(severity),
            rule: Some(rule),
            span,
            name_span,
            severity_span: Some(severity_span),
        });
        Ok(())
    }

    fn parse_module_inner(&mut self) -> Result<Module, ParseError> {
        let mut directives: Vec<ModuleDirective> = Vec::new();
        let mut items: Vec<ModuleItem> = Vec::new();

        // Phase 1: module directives. Only directives and stray `;` may
        // appear before the first declaration.
        loop {
            if self.at_end() {
                break;
            }
            if self.at_punct(Punct::Semicolon) {
                self.pos += 1;
                continue;
            }
            let keyword = match self.peek() {
                Some(token) => token.keyword(),
                None => None,
            };
            if keyword == Some(Keyword::Enable) {
                self.parse_extension_directive(ModuleDirectiveKind::Enable, &mut directives)?;
            } else if keyword == Some(Keyword::Requires) {
                self.parse_extension_directive(ModuleDirectiveKind::Requires, &mut directives)?;
            } else if keyword == Some(Keyword::Diagnostic) {
                self.parse_diagnostic_directive(&mut directives)?;
            } else {
                break;
            }
        }

        // Phase 2: module-level declarations.
        loop {
            if self.at_end() {
                break;
            }
            if self.at_punct(Punct::Semicolon) {
                self.pos += 1;
                continue;
            }
            let attributes = self.parse_attributes()?;
            let keyword = match self.peek() {
                Some(token) => token.keyword(),
                None => None,
            };
            if keyword == Some(Keyword::Struct) {
                let decl = self.parse_struct_decl(attributes)?;
                items.push(ModuleItem::Struct(decl));
            } else if keyword == Some(Keyword::Alias) {
                let decl = self.parse_alias_decl(attributes)?;
                self.expect_punct(Punct::Semicolon)?;
                items.push(ModuleItem::Alias(decl));
            } else if keyword == Some(Keyword::Var) {
                let decl = self.parse_var_decl(attributes)?;
                self.expect_punct(Punct::Semicolon)?;
                items.push(ModuleItem::GlobalVar(decl));
            } else if keyword == Some(Keyword::Const) {
                let decl = self.parse_const_decl(attributes)?;
                self.expect_punct(Punct::Semicolon)?;
                items.push(ModuleItem::Const(decl));
            } else if keyword == Some(Keyword::Override) {
                let decl = self.parse_override_decl(attributes)?;
                self.expect_punct(Punct::Semicolon)?;
                items.push(ModuleItem::Override(decl));
            } else if keyword == Some(Keyword::Fn) {
                let decl = self.parse_function_decl(attributes)?;
                items.push(ModuleItem::Function(decl));
            } else if keyword == Some(Keyword::ConstAssert) {
                if attributes.len() > 0 {
                    return Err(self.error_here(
                        ParseErrorKind::UnsupportedConstruct,
                        "attributes on `const_assert` are not supported",
                    ));
                }
                let decl = self.parse_const_assert()?;
                self.expect_punct(Punct::Semicolon)?;
                items.push(ModuleItem::ConstAssert(decl));
            } else if keyword == Some(Keyword::Enable)
                || keyword == Some(Keyword::Requires)
                || keyword == Some(Keyword::Diagnostic)
            {
                return Err(ParseError::new(
                    ParseErrorKind::MisplacedDirective,
                    "module directives (`enable`, `requires`, `diagnostic`) must appear before all declarations",
                    self.current_span_or_eof(),
                ));
            } else {
                return Err(self.expected_error(
                    ParseErrorKind::ExpectedModuleItem,
                    "a module-level declaration (`struct`, `alias`, `var`, `const`, `override`, `fn` or `const_assert`)",
                ));
            }
        }
        Ok(Module {
            directives,
            items,
            span: Span::new(0, self.source.len()),
        })
    }

    fn parse_struct_decl(&mut self, attributes: Vec<Attribute>) -> Result<StructDecl, ParseError> {
        let keyword = self.expect_keyword(Keyword::Struct)?;
        let start = first_attr_start(&attributes, keyword.span.start);
        let (name, name_span) = self.expect_identifier("a struct name")?;
        self.expect_punct(Punct::LBrace)?;
        let mut members: Vec<StructMember> = Vec::new();
        loop {
            if self.at_end() {
                return Err(self.expected_error(
                    ParseErrorKind::UnexpectedToken,
                    "`}` to close the struct body",
                ));
            }
            if self.at_punct(Punct::RBrace) {
                break;
            }
            let member_attributes = self.parse_attributes()?;
            let member_start = first_attr_start(&member_attributes, self.current_start());
            let (member_name, member_name_span) = self.expect_identifier("a struct member name")?;
            self.expect_punct(Punct::Colon)?;
            let ty = self.parse_type_specifier()?;
            let member_span = Span::new(member_start, ty.span.end);
            members.push(StructMember {
                attributes: member_attributes,
                name: member_name,
                name_span: member_name_span,
                ty,
                span: member_span,
            });
            if self.at_punct(Punct::Comma) {
                self.pos += 1;
                continue;
            }
            if self.at_punct(Punct::RBrace) {
                break;
            }
            return Err(self.expected_error(
                ParseErrorKind::UnexpectedToken,
                "`,` or `}` after a struct member",
            ));
        }
        let close = self.expect_punct(Punct::RBrace)?;
        let span = Span::new(start, close.span.end);
        Ok(StructDecl {
            attributes,
            name,
            name_span,
            members,
            span,
        })
    }

    fn parse_alias_decl(&mut self, attributes: Vec<Attribute>) -> Result<AliasDecl, ParseError> {
        let keyword = self.expect_keyword(Keyword::Alias)?;
        let start = first_attr_start(&attributes, keyword.span.start);
        let (name, name_span) = self.expect_identifier("an alias name")?;
        self.expect_punct(Punct::Equal)?;
        let ty = self.parse_type_specifier()?;
        let span = Span::new(start, ty.span.end);
        Ok(AliasDecl {
            attributes,
            name,
            name_span,
            ty,
            span,
        })
    }

    fn parse_var_decl(&mut self, attributes: Vec<Attribute>) -> Result<VarDecl, ParseError> {
        let keyword = self.expect_keyword(Keyword::Var)?;
        let start = first_attr_start(&attributes, keyword.span.start);
        let mut address_space: Option<String> = None;
        let mut address_space_span: Option<Span> = None;
        let mut access_mode: Option<String> = None;
        let mut access_mode_span: Option<Span> = None;
        if self.at_template_start() {
            self.pos += 1;
            if self.at_template_end() {
                return Err(self.error_here(
                    ParseErrorKind::TemplateList,
                    "a `var` template list must name an address space",
                ));
            }
            let (space, space_span) = self.expect_identifier("an address space")?;
            address_space = Some(space);
            address_space_span = Some(space_span);
            if self.at_punct(Punct::Comma) {
                self.pos += 1;
                if !self.at_template_end() {
                    let (mode, mode_span) = self.expect_identifier("an access mode")?;
                    access_mode = Some(mode);
                    access_mode_span = Some(mode_span);
                    if self.at_punct(Punct::Comma) {
                        self.pos += 1;
                    }
                }
            }
            self.expect_template_end()?;
        }
        let (name, name_span) = self.expect_identifier("a variable name")?;
        let mut end = name_span.end;
        let mut ty: Option<Type> = None;
        if self.at_punct(Punct::Colon) {
            self.pos += 1;
            let parsed = self.parse_type_specifier()?;
            end = parsed.span.end;
            ty = Some(parsed);
        }
        let mut init: Option<Expr> = None;
        if self.at_punct(Punct::Equal) {
            self.pos += 1;
            let value = self.parse_expr()?;
            end = value.span.end;
            init = Some(value);
        }
        Ok(VarDecl {
            attributes,
            name,
            name_span,
            address_space,
            address_space_span,
            access_mode,
            access_mode_span,
            ty,
            init,
            span: Span::new(start, end),
        })
    }

    fn parse_const_decl(&mut self, attributes: Vec<Attribute>) -> Result<ConstDecl, ParseError> {
        let keyword = self.expect_keyword(Keyword::Const)?;
        let start = first_attr_start(&attributes, keyword.span.start);
        let (name, name_span) = self.expect_identifier("a constant name")?;
        let mut ty: Option<Type> = None;
        if self.at_punct(Punct::Colon) {
            self.pos += 1;
            ty = Some(self.parse_type_specifier()?);
        }
        self.expect_punct(Punct::Equal)?;
        let init = self.parse_expr()?;
        let span = Span::new(start, init.span.end);
        Ok(ConstDecl {
            attributes,
            name,
            name_span,
            ty,
            init,
            span,
        })
    }

    fn parse_override_decl(
        &mut self,
        attributes: Vec<Attribute>,
    ) -> Result<OverrideDecl, ParseError> {
        let keyword = self.expect_keyword(Keyword::Override)?;
        let start = first_attr_start(&attributes, keyword.span.start);
        let (name, name_span) = self.expect_identifier("an override name")?;
        let mut end = name_span.end;
        let mut ty: Option<Type> = None;
        if self.at_punct(Punct::Colon) {
            self.pos += 1;
            let parsed = self.parse_type_specifier()?;
            end = parsed.span.end;
            ty = Some(parsed);
        }
        let mut init: Option<Expr> = None;
        if self.at_punct(Punct::Equal) {
            self.pos += 1;
            let value = self.parse_expr()?;
            end = value.span.end;
            init = Some(value);
        }
        Ok(OverrideDecl {
            attributes,
            name,
            name_span,
            ty,
            init,
            span: Span::new(start, end),
        })
    }

    fn parse_const_assert(&mut self) -> Result<ConstAssert, ParseError> {
        let keyword = self.expect_keyword(Keyword::ConstAssert)?;
        let expr = self.parse_expr()?;
        let span = Span::new(keyword.span.start, expr.span.end);
        Ok(ConstAssert { expr, span })
    }

    fn parse_function_decl(
        &mut self,
        attributes: Vec<Attribute>,
    ) -> Result<FunctionDecl, ParseError> {
        let keyword = self.expect_keyword(Keyword::Fn)?;
        let start = first_attr_start(&attributes, keyword.span.start);
        let (name, name_span) = self.expect_identifier("a function name")?;
        self.expect_punct(Punct::LParen)?;
        let mut params: Vec<Param> = Vec::new();
        if !self.at_punct(Punct::RParen) {
            loop {
                let param_attributes = self.parse_attributes()?;
                let param_start = first_attr_start(&param_attributes, self.current_start());
                let (param_name, param_name_span) =
                    self.expect_identifier("a parameter name")?;
                self.expect_punct(Punct::Colon)?;
                let ty = self.parse_type_specifier()?;
                let param_span = Span::new(param_start, ty.span.end);
                params.push(Param {
                    attributes: param_attributes,
                    name: param_name,
                    name_span: param_name_span,
                    ty,
                    span: param_span,
                });
                if self.at_punct(Punct::Comma) {
                    self.pos += 1;
                    if self.at_punct(Punct::RParen) {
                        break;
                    }
                    continue;
                }
                break;
            }
        }
        self.expect_punct(Punct::RParen)?;
        let mut result: Option<FunctionResult> = None;
        if self.at_punct(Punct::Arrow) {
            self.pos += 1;
            let result_attributes = self.parse_attributes()?;
            let result_start = first_attr_start(&result_attributes, self.current_start());
            let ty = self.parse_type_specifier()?;
            let result_span = Span::new(result_start, ty.span.end);
            result = Some(FunctionResult {
                attributes: result_attributes,
                ty,
                span: result_span,
            });
        }
        let body = self.parse_block()?;
        let span = Span::new(start, body.span.end);
        Ok(FunctionDecl {
            attributes,
            name,
            name_span,
            params,
            result,
            body,
            span,
        })
    }

    // -----------------------------------------------------------------------
    // Blocks and statements
    // -----------------------------------------------------------------------

    fn parse_block(&mut self) -> Result<Block, ParseError> {
        let open = self.expect_punct(Punct::LBrace)?;
        let mut statements: Vec<Statement> = Vec::new();
        loop {
            if self.at_end() {
                return Err(self.expected_error(
                    ParseErrorKind::UnexpectedToken,
                    "`}` to close the block",
                ));
            }
            if self.at_punct(Punct::RBrace) {
                break;
            }
            let statement = self.parse_statement()?;
            statements.push(statement);
        }
        let close = self.expect_punct(Punct::RBrace)?;
        Ok(Block {
            statements,
            span: open.span.merge(&close.span),
        })
    }

    fn parse_statement(&mut self) -> Result<Statement, ParseError> {
        self.enter_depth()?;
        let result = self.parse_statement_inner();
        self.depth -= 1;
        result
    }

    fn parse_statement_inner(&mut self) -> Result<Statement, ParseError> {
        let token = match self.peek() {
            Some(token) => token,
            None => {
                return Err(self.expected_error(ParseErrorKind::ExpectedStatement, "a statement"))
            }
        };
        if token.is_punct(Punct::LBrace) {
            let block = self.parse_block()?;
            let span = block.span;
            return Ok(Statement {
                kind: StatementKind::Block(block),
                span,
            });
        }
        if token.is_punct(Punct::Semicolon) {
            self.pos += 1;
            return Ok(Statement {
                kind: StatementKind::Empty,
                span: token.span,
            });
        }
        match token.keyword() {
            Some(Keyword::Var) => {
                let decl = self.parse_var_decl(Vec::new())?;
                let span = decl.span;
                return self.finish_decl_statement(StatementKind::Var(decl), span);
            }
            Some(Keyword::Let) => {
                let decl = self.parse_let_decl()?;
                let span = decl.span;
                return self.finish_decl_statement(StatementKind::Let(decl), span);
            }
            Some(Keyword::Const) => {
                let decl = self.parse_const_decl(Vec::new())?;
                let span = decl.span;
                return self.finish_decl_statement(StatementKind::Const(decl), span);
            }
            Some(Keyword::Return) => {
                return self.parse_return_statement();
            }
            Some(Keyword::If) => {
                return self.parse_if_statement();
            }
            Some(Keyword::For) => {
                return self.parse_for_statement();
            }
            Some(Keyword::While) => {
                return self.parse_while_statement();
            }
            Some(Keyword::Loop) => {
                return self.parse_loop_statement();
            }
            Some(Keyword::Break) => {
                return self.parse_break_statement();
            }
            Some(Keyword::Continue) => {
                let start = token.span.start;
                self.pos += 1;
                let semi = self.expect_punct(Punct::Semicolon)?;
                return Ok(Statement {
                    kind: StatementKind::Continue,
                    span: Span::new(start, semi.span.end),
                });
            }
            Some(Keyword::Discard) => {
                let start = token.span.start;
                self.pos += 1;
                let semi = self.expect_punct(Punct::Semicolon)?;
                return Ok(Statement {
                    kind: StatementKind::Discard,
                    span: Span::new(start, semi.span.end),
                });
            }
            Some(Keyword::ConstAssert) => {
                let decl = self.parse_const_assert()?;
                let semi = self.expect_punct(Punct::Semicolon)?;
                return Ok(Statement {
                    kind: StatementKind::ConstAssert(decl.expr),
                    span: Span::new(decl.span.start, semi.span.end),
                });
            }
            Some(Keyword::Switch) => {
                return self.parse_switch_statement();
            }
            Some(Keyword::True) | Some(Keyword::False) => {
                // Boolean literals start expression statements.
            }
            Some(_) => {
                return Err(self.expected_error(ParseErrorKind::ExpectedStatement, "a statement"));
            }
            None => {
                // Identifiers, literals, parentheses, unary operators, ...
                // start an expression, assignment or update statement.
            }
        }
        self.parse_expression_or_update_statement()
    }

    fn finish_decl_statement(
        &mut self,
        kind: StatementKind,
        decl_span: Span,
    ) -> Result<Statement, ParseError> {
        let semi = self.expect_punct(Punct::Semicolon)?;
        Ok(Statement {
            kind,
            span: Span::new(decl_span.start, semi.span.end),
        })
    }

    fn parse_let_decl(&mut self) -> Result<LetDecl, ParseError> {
        let keyword = self.expect_keyword(Keyword::Let)?;
        let (name, name_span) = self.expect_identifier("a `let` binding name")?;
        let mut ty: Option<Type> = None;
        if self.at_punct(Punct::Colon) {
            self.pos += 1;
            ty = Some(self.parse_type_specifier()?);
        }
        self.expect_punct(Punct::Equal)?;
        let init = self.parse_expr()?;
        let span = Span::new(keyword.span.start, init.span.end);
        Ok(LetDecl {
            name,
            name_span,
            ty,
            init,
            span,
        })
    }

    fn parse_return_statement(&mut self) -> Result<Statement, ParseError> {
        let keyword = self.expect_keyword(Keyword::Return)?;
        let mut value: Option<Expr> = None;
        if !self.at_punct(Punct::Semicolon)
            && !self.at_punct(Punct::RBrace)
            && !self.at_end()
        {
            value = Some(self.parse_expr()?);
        }
        let semi = self.expect_punct(Punct::Semicolon)?;
        Ok(Statement {
            kind: StatementKind::Return(value),
            span: Span::new(keyword.span.start, semi.span.end),
        })
    }

    fn parse_if_statement(&mut self) -> Result<Statement, ParseError> {
        let keyword = self.expect_keyword(Keyword::If)?;
        let condition = self.parse_expr()?;
        let then_block = self.parse_block()?;
        let mut end = then_block.span.end;
        let mut else_block: Option<Block> = None;
        if self.at_keyword(Keyword::Else) {
            self.pos += 1;
            if self.at_keyword(Keyword::If) {
                let nested = self.parse_statement()?;
                let nested_span = nested.span;
                end = nested_span.end;
                let mut statements: Vec<Statement> = Vec::new();
                statements.push(nested);
                else_block = Some(Block {
                    statements,
                    span: nested_span,
                });
            } else {
                let block = self.parse_block()?;
                end = block.span.end;
                else_block = Some(block);
            }
        }
        Ok(Statement {
            kind: StatementKind::If {
                condition,
                then_block,
                else_block,
            },
            span: Span::new(keyword.span.start, end),
        })
    }

    fn parse_for_statement(&mut self) -> Result<Statement, ParseError> {
        let keyword = self.expect_keyword(Keyword::For)?;
        self.expect_punct(Punct::LParen)?;
        let mut init: Option<Box<Statement>> = None;
        if !self.at_punct(Punct::Semicolon) {
            init = Some(Box::new(self.parse_for_init()?));
        }
        self.expect_punct(Punct::Semicolon)?;
        let mut condition: Option<Expr> = None;
        if !self.at_punct(Punct::Semicolon) {
            condition = Some(self.parse_expr()?);
        }
        self.expect_punct(Punct::Semicolon)?;
        let mut update: Option<Box<Statement>> = None;
        if !self.at_punct(Punct::RParen) {
            if self.at_punct(Punct::LBrace) {
                // Lenient extension: older WGSL revisions allowed a compound
                // update block.
                let block = self.parse_block()?;
                let span = block.span;
                update = Some(Box::new(Statement {
                    kind: StatementKind::Block(block),
                    span,
                }));
            } else {
                update = Some(Box::new(self.parse_expression_or_update()?));
            }
        }
        self.expect_punct(Punct::RParen)?;
        let body = self.parse_block()?;
        let span = Span::new(keyword.span.start, body.span.end);
        Ok(Statement {
            kind: StatementKind::For {
                init,
                condition,
                update,
                body,
            },
            span,
        })
    }

    fn parse_for_init(&mut self) -> Result<Statement, ParseError> {
        let keyword = match self.peek() {
            Some(token) => token.keyword(),
            None => None,
        };
        if keyword == Some(Keyword::Var) {
            let decl = self.parse_var_decl(Vec::new())?;
            let span = decl.span;
            return Ok(Statement {
                kind: StatementKind::Var(decl),
                span,
            });
        }
        if keyword == Some(Keyword::Let) {
            let decl = self.parse_let_decl()?;
            let span = decl.span;
            return Ok(Statement {
                kind: StatementKind::Let(decl),
                span,
            });
        }
        if keyword == Some(Keyword::Const) {
            let decl = self.parse_const_decl(Vec::new())?;
            let span = decl.span;
            return Ok(Statement {
                kind: StatementKind::Const(decl),
                span,
            });
        }
        self.parse_expression_or_update()
    }

    fn parse_while_statement(&mut self) -> Result<Statement, ParseError> {
        let keyword = self.expect_keyword(Keyword::While)?;
        let condition = self.parse_expr()?;
        let body = self.parse_block()?;
        let span = Span::new(keyword.span.start, body.span.end);
        Ok(Statement {
            kind: StatementKind::While { condition, body },
            span,
        })
    }

    fn parse_loop_statement(&mut self) -> Result<Statement, ParseError> {
        let keyword = self.expect_keyword(Keyword::Loop)?;
        let open = self.expect_punct(Punct::LBrace)?;
        let mut statements: Vec<Statement> = Vec::new();
        let mut continuing: Option<Continuing> = None;
        loop {
            if self.at_end() {
                return Err(self.expected_error(
                    ParseErrorKind::UnexpectedToken,
                    "`}` to close the loop body",
                ));
            }
            if self.at_punct(Punct::RBrace) {
                break;
            }
            if self.at_keyword(Keyword::Continuing) {
                if let Some(_) = &continuing {
                    return Err(self.error_here(
                        ParseErrorKind::UnexpectedToken,
                        "a loop may have only one `continuing` block",
                    ));
                }
                let parsed = self.parse_continuing()?;
                continuing = Some(parsed);
                if !self.at_punct(Punct::RBrace) {
                    return Err(self.expected_error(
                        ParseErrorKind::UnexpectedToken,
                        "`}` after the `continuing` block",
                    ));
                }
                continue;
            }
            let statement = self.parse_statement()?;
            statements.push(statement);
        }
        let close = self.expect_punct(Punct::RBrace)?;
        let body = Block {
            statements,
            span: open.span.merge(&close.span),
        };
        let span = Span::new(keyword.span.start, close.span.end);
        Ok(Statement {
            kind: StatementKind::Loop { body, continuing },
            span,
        })
    }

    fn parse_continuing(&mut self) -> Result<Continuing, ParseError> {
        let keyword = self.expect_keyword(Keyword::Continuing)?;
        let open = self.expect_punct(Punct::LBrace)?;
        let mut statements: Vec<Statement> = Vec::new();
        let mut break_if: Option<Expr> = None;
        loop {
            if self.at_end() {
                return Err(self.expected_error(
                    ParseErrorKind::UnexpectedToken,
                    "`}` to close the `continuing` block",
                ));
            }
            if self.at_punct(Punct::RBrace) {
                break;
            }
            if self.at_keyword(Keyword::Break) {
                let next_is_if = match self.peek_n(1) {
                    Some(next) => next.is_keyword(Keyword::If),
                    None => false,
                };
                if next_is_if {
                    if let Some(_) = &break_if {
                        return Err(self.error_here(
                            ParseErrorKind::UnexpectedToken,
                            "duplicate `break if` statement in a `continuing` block",
                        ));
                    }
                    self.pos += 2;
                    let condition = self.parse_expr()?;
                    self.expect_punct(Punct::Semicolon)?;
                    if !self.at_punct(Punct::RBrace) {
                        return Err(self.error_here(
                            ParseErrorKind::UnexpectedToken,
                            "`break if` must be the last statement in a `continuing` block",
                        ));
                    }
                    break_if = Some(condition);
                    continue;
                }
            }
            let statement = self.parse_statement()?;
            statements.push(statement);
        }
        let close = self.expect_punct(Punct::RBrace)?;
        let block = Block {
            statements,
            span: open.span.merge(&close.span),
        };
        Ok(Continuing {
            block,
            break_if,
            span: keyword.span.merge(&close.span),
        })
    }

    fn parse_break_statement(&mut self) -> Result<Statement, ParseError> {
        let keyword = self.expect_keyword(Keyword::Break)?;
        let next_is_if = match self.peek() {
            Some(next) => next.is_keyword(Keyword::If),
            None => false,
        };
        if next_is_if {
            return Err(self.error_here(
                ParseErrorKind::UnexpectedToken,
                "`break if` is only allowed as the last statement of a `continuing` block",
            ));
        }
        let semi = self.expect_punct(Punct::Semicolon)?;
        Ok(Statement {
            kind: StatementKind::Break,
            span: Span::new(keyword.span.start, semi.span.end),
        })
    }

    fn parse_switch_statement(&mut self) -> Result<Statement, ParseError> {
        let keyword = self.expect_keyword(Keyword::Switch)?;
        let selector = self.parse_expr()?;
        self.expect_punct(Punct::LBrace)?;
        if self.at_punct(Punct::RBrace) {
            return Err(self.expected_error(
                ParseErrorKind::UnexpectedToken,
                "at least one `case` or `default` clause",
            ));
        }
        let mut cases: Vec<SwitchCase> = Vec::new();
        loop {
            if self.at_end() {
                return Err(self.expected_error(
                    ParseErrorKind::UnexpectedToken,
                    "`}` to close the switch body",
                ));
            }
            if self.at_punct(Punct::RBrace) {
                break;
            }
            let clause = self.parse_switch_case()?;
            cases.push(clause);
        }
        let close = self.expect_punct(Punct::RBrace)?;
        Ok(Statement {
            kind: StatementKind::Switch { selector, cases },
            span: Span::new(keyword.span.start, close.span.end),
        })
    }

    fn parse_switch_case(&mut self) -> Result<SwitchCase, ParseError> {
        let start_token = match self.peek() {
            Some(token) => token,
            None => {
                return Err(self.expected_error(
                    ParseErrorKind::UnexpectedToken,
                    "`case` or `default`",
                ))
            }
        };
        let mut selectors: Vec<SwitchSelector> = Vec::new();
        if start_token.is_keyword(Keyword::Case) {
            self.pos += 1;
            loop {
                if self.at_keyword(Keyword::Default) {
                    let span = self.current_span_or_eof();
                    self.pos += 1;
                    selectors.push(SwitchSelector::Default(span));
                } else if self.at_punct(Punct::Colon) || self.at_punct(Punct::LBrace) {
                    return Err(self.expected_error(
                        ParseErrorKind::ExpectedExpression,
                        "a case selector expression",
                    ));
                } else {
                    let expr = self.parse_expr()?;
                    selectors.push(SwitchSelector::Expr(expr));
                }
                if self.at_punct(Punct::Comma) {
                    self.pos += 1;
                    // WGSL allows an optional trailing comma in the selector
                    // list, before the optional colon / the clause body.
                    if self.at_punct(Punct::Colon) || self.at_punct(Punct::LBrace) {
                        break;
                    }
                    continue;
                }
                break;
            }
        } else if start_token.is_keyword(Keyword::Default) {
            let span = self.current_span_or_eof();
            self.pos += 1;
            selectors.push(SwitchSelector::Default(span));
        } else {
            return Err(self.expected_error(
                ParseErrorKind::UnexpectedToken,
                "`case` or `default`",
            ));
        }
        if self.at_punct(Punct::Colon) {
            self.pos += 1;
        }
        let body = self.parse_block()?;
        let span = Span::new(start_token.span.start, body.span.end);
        Ok(SwitchCase {
            selectors,
            body,
            span,
        })
    }

    fn parse_expression_or_update_statement(&mut self) -> Result<Statement, ParseError> {
        let mut statement = self.parse_expression_or_update()?;
        let semi = self.expect_punct(Punct::Semicolon)?;
        statement.span = Span::new(statement.span.start, semi.span.end);
        Ok(statement)
    }

    /// Parse the body of an expression / assignment / increment statement
    /// without consuming a trailing `;`.
    fn parse_expression_or_update(&mut self) -> Result<Statement, ParseError> {
        if self.at_punct(Punct::Underscore) {
            let next_is_equal = match self.peek_n(1) {
                Some(next) => next.is_punct(Punct::Equal),
                None => false,
            };
            if next_is_equal {
                let start = self.current_start();
                self.pos += 2;
                let value = self.parse_expr()?;
                let span = Span::new(start, value.span.end);
                return Ok(Statement {
                    kind: StatementKind::Phony(value),
                    span,
                });
            }
        }
        let start = self.current_start();
        let lhs = self.parse_expr()?;
        let next = self.peek();
        let next_punct = match &next {
            Some(token) => token.punct(),
            None => None,
        };
        let mut is_assignment = false;
        let mut assignment_op: Option<BinaryOp> = None;
        if next_punct == Some(Punct::Equal) {
            is_assignment = true;
        } else if let Some(punct) = next_punct {
            if let Some(op) = compound_assignment_op(punct) {
                is_assignment = true;
                assignment_op = Some(op);
            }
        }
        if is_assignment {
            self.pos += 1;
            let value = self.parse_expr()?;
            let span = Span::new(start, value.span.end);
            return Ok(Statement {
                kind: StatementKind::Assign {
                    target: lhs,
                    op: assignment_op,
                    value,
                },
                span,
            });
        }
        if next_punct == Some(Punct::PlusPlus) {
            if let Some(operator) = next {
                self.pos += 1;
                return Ok(Statement {
                    kind: StatementKind::Increment(lhs),
                    span: Span::new(start, operator.span.end),
                });
            }
        }
        if next_punct == Some(Punct::MinusMinus) {
            if let Some(operator) = next {
                self.pos += 1;
                return Ok(Statement {
                    kind: StatementKind::Decrement(lhs),
                    span: Span::new(start, operator.span.end),
                });
            }
        }
        let span = lhs.span;
        Ok(Statement {
            kind: StatementKind::Expr(lhs),
            span,
        })
    }

    // -----------------------------------------------------------------------
    // Types
    // -----------------------------------------------------------------------

    fn parse_type_specifier(&mut self) -> Result<Type, ParseError> {
        self.enter_depth()?;
        let result = self.parse_type_specifier_inner();
        self.depth -= 1;
        result
    }

    fn parse_type_specifier_inner(&mut self) -> Result<Type, ParseError> {
        let token = match self.peek() {
            Some(token) => token,
            None => return Err(self.expected_error(ParseErrorKind::ExpectedType, "a type")),
        };
        let name = match &token.kind {
            TokenKind::Identifier(text) => copy_text(text),
            _ => return Err(self.expected_error(ParseErrorKind::ExpectedType, "a type")),
        };
        let name_span = token.span;
        self.pos += 1;

        if let Some(scalar) = Scalar::from_name(&name) {
            if self.at_template_start() {
                return Err(self.error_here(
                    ParseErrorKind::TemplateList,
                    "a scalar type does not take template arguments",
                ));
            }
            return Ok(Type {
                kind: TypeKind::Scalar(scalar),
                span: name_span,
            });
        }

        if let Some(size) = vector_size(&name) {
            if !self.at_template_start() {
                return Err(self.error_at(
                    ParseErrorKind::ExpectedType,
                    "a vector type requires a template argument list (`vecN<T>`)",
                    name_span,
                ));
            }
            self.pos += 1;
            let element = self.parse_type_specifier()?;
            if self.at_punct(Punct::Comma) {
                self.pos += 1;
            }
            let close = self.expect_template_end()?;
            return Ok(Type {
                kind: TypeKind::Vector {
                    size,
                    element: Box::new(element),
                },
                span: Span::new(name_span.start, close.span.end),
            });
        }

        if let Some(shape) = matrix_shape(&name) {
            if !self.at_template_start() {
                return Err(self.error_at(
                    ParseErrorKind::ExpectedType,
                    "a matrix type requires a template argument list (`matCxR<T>`)",
                    name_span,
                ));
            }
            self.pos += 1;
            let element = self.parse_type_specifier()?;
            if self.at_punct(Punct::Comma) {
                self.pos += 1;
            }
            let close = self.expect_template_end()?;
            return Ok(Type {
                kind: TypeKind::Matrix {
                    columns: shape.0,
                    rows: shape.1,
                    element: Box::new(element),
                },
                span: Span::new(name_span.start, close.span.end),
            });
        }

        if name.as_str() == "array" {
            if !self.at_template_start() {
                return Err(self.error_at(
                    ParseErrorKind::ExpectedType,
                    "an `array` type requires a template argument list",
                    name_span,
                ));
            }
            self.pos += 1;
            if self.at_template_end() {
                return Err(self.error_here(
                    ParseErrorKind::TemplateList,
                    "an `array` template list must name an element type",
                ));
            }
            let element = self.parse_type_specifier()?;
            let mut count: Option<Box<Expr>> = None;
            if self.at_punct(Punct::Comma) {
                self.pos += 1;
                if !self.at_template_end() {
                    let parsed = self.parse_expr()?;
                    count = Some(Box::new(parsed));
                }
            }
            let close = self.expect_template_end()?;
            return Ok(Type {
                kind: TypeKind::Array {
                    element: Box::new(element),
                    count,
                },
                span: Span::new(name_span.start, close.span.end),
            });
        }

        if name.as_str() == "atomic" {
            if !self.at_template_start() {
                return Err(self.error_at(
                    ParseErrorKind::ExpectedType,
                    "an `atomic` type requires a template argument list (`atomic<T>`)",
                    name_span,
                ));
            }
            self.pos += 1;
            if self.at_template_end() {
                return Err(self.error_here(
                    ParseErrorKind::TemplateList,
                    "an `atomic` template list must name an element type",
                ));
            }
            let element = self.parse_type_specifier()?;
            if self.at_punct(Punct::Comma) {
                self.pos += 1;
            }
            let close = self.expect_template_end()?;
            return Ok(Type {
                kind: TypeKind::Atomic {
                    element: Box::new(element),
                },
                span: Span::new(name_span.start, close.span.end),
            });
        }

        if name.as_str() == "ptr" {
            if !self.at_template_start() {
                return Err(self.error_at(
                    ParseErrorKind::ExpectedType,
                    "a `ptr` type requires a template argument list (`ptr<address_space, T>`)",
                    name_span,
                ));
            }
            self.pos += 1;
            if self.at_template_end() {
                return Err(self.error_here(
                    ParseErrorKind::TemplateList,
                    "a `ptr` template list must name an address space and a target type",
                ));
            }
            let (address_space, address_space_span) =
                self.expect_identifier("an address space")?;
            self.expect_punct(Punct::Comma)?;
            let target = self.parse_type_specifier()?;
            let mut access_mode: Option<String> = None;
            let mut access_mode_span: Option<Span> = None;
            if self.at_punct(Punct::Comma) {
                self.pos += 1;
                if !self.at_template_end() {
                    let (mode, mode_span) = self.expect_identifier("an access mode")?;
                    access_mode = Some(mode);
                    access_mode_span = Some(mode_span);
                    if self.at_punct(Punct::Comma) {
                        self.pos += 1;
                    }
                }
            }
            let close = self.expect_template_end()?;
            return Ok(Type {
                kind: TypeKind::Pointer {
                    address_space,
                    address_space_span,
                    target: Box::new(target),
                    access_mode,
                    access_mode_span,
                },
                span: Span::new(name_span.start, close.span.end),
            });
        }

        if self.at_template_start() {
            let (args, template_span) = self.parse_template_args_for(&name)?;
            return Ok(Type {
                kind: TypeKind::Generic {
                    name,
                    name_span,
                    args,
                },
                span: Span::new(name_span.start, template_span.end),
            });
        }

        Ok(Type {
            kind: TypeKind::Named { name, name_span },
            span: name_span,
        })
    }

    // -----------------------------------------------------------------------
    // Template lists
    // -----------------------------------------------------------------------

    fn parse_template_args_for(
        &mut self,
        name: &str,
    ) -> Result<(Vec<TemplateArg>, Span), ParseError> {
        let open = self.expect_template_start()?;
        if self.at_template_end() {
            return Err(self.error_here(
                ParseErrorKind::TemplateList,
                "template argument list cannot be empty",
            ));
        }
        let mut args: Vec<TemplateArg> = Vec::new();
        loop {
            let expected = template_argument_kind(name, args.len());
            let arg = match expected {
                TemplateArgumentKind::Type => TemplateArg::Type(self.parse_type_specifier()?),
                TemplateArgumentKind::Expr => TemplateArg::Expr(self.parse_expr()?),
                TemplateArgumentKind::Any => self.parse_any_template_arg()?,
            };
            args.push(arg);
            if self.at_punct(Punct::Comma) {
                self.pos += 1;
                if self.at_template_end() {
                    break;
                }
                continue;
            }
            break;
        }
        let close = self.expect_template_end()?;
        Ok((args, open.span.merge(&close.span)))
    }

    fn parse_any_template_arg(&mut self) -> Result<TemplateArg, ParseError> {
        let token = match self.peek() {
            Some(token) => token,
            None => {
                return Err(self.expected_error(
                    ParseErrorKind::TemplateList,
                    "a template argument",
                ))
            }
        };
        if let TokenKind::Identifier(name) = &token.kind {
            if let Some(_) = Scalar::from_name(name) {
                return Ok(TemplateArg::Type(self.parse_type_specifier()?));
            }
            let next_is_template = match self.peek_n(1) {
                Some(next) => next.is_punct(Punct::TemplateArgsStart),
                None => false,
            };
            if next_is_template {
                return Ok(TemplateArg::Type(self.parse_type_specifier()?));
            }
        }
        let expr = self.parse_expr()?;
        Ok(TemplateArg::Expr(expr))
    }

    // -----------------------------------------------------------------------
    // Expressions
    // -----------------------------------------------------------------------

    fn parse_expr(&mut self) -> Result<Expr, ParseError> {
        self.enter_depth()?;
        let result = self.parse_binary_expr(1);
        self.depth -= 1;
        result
    }

    fn parse_binary_expr(&mut self, min_precedence: u8) -> Result<Expr, ParseError> {
        let mut left = self.parse_unary_expr()?;
        // 0 = no previous operator at this level, 1 = previous was a shift,
        // 2 = previous was relational/equality. WGSL requires parentheses when
        // chaining two operators of the same restricted group.
        let mut previous_group: u8 = 0;
        loop {
            let op = match self.peek() {
                Some(token) => match token.punct() {
                    Some(punct) => binary_op(punct),
                    None => None,
                },
                None => None,
            };
            let op = match op {
                Some(op) => op,
                None => break,
            };
            let precedence = op.precedence();
            if precedence < min_precedence {
                break;
            }
            let mut group: u8 = 0;
            if op.is_shift() {
                group = 1;
            } else if op.is_relational() {
                group = 2;
            }
            if group != 0 && group == previous_group {
                return Err(self.error_here(
                    ParseErrorKind::UnexpectedToken,
                    "shift and relational operators require parentheses when chained",
                ));
            }
            self.pos += 1;
            let right = self.parse_binary_expr(precedence + 1)?;
            let span = left.span.merge(&right.span);
            left = Expr {
                kind: ExprKind::Binary {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                span,
            };
            previous_group = group;
        }
        Ok(left)
    }

    fn parse_unary_expr(&mut self) -> Result<Expr, ParseError> {
        self.enter_depth()?;
        let result = self.parse_unary_expr_inner();
        self.depth -= 1;
        result
    }

    fn parse_unary_expr_inner(&mut self) -> Result<Expr, ParseError> {
        let token = match self.peek() {
            Some(token) => token,
            None => {
                return Err(self.expected_error(ParseErrorKind::ExpectedExpression, "an expression"))
            }
        };
        let mut op: Option<UnaryOp> = None;
        match token.punct() {
            Some(Punct::Minus) => op = Some(UnaryOp::Negate),
            Some(Punct::Bang) => op = Some(UnaryOp::Not),
            Some(Punct::Tilde) => op = Some(UnaryOp::BitNot),
            Some(Punct::Star) => op = Some(UnaryOp::Deref),
            Some(Punct::Ampersand) => op = Some(UnaryOp::AddrOf),
            _ => {}
        }
        if let Some(op) = op {
            self.pos += 1;
            let operand = self.parse_unary_expr()?;
            let span = Span::new(token.span.start, operand.span.end);
            return Ok(Expr {
                kind: ExprKind::Unary {
                    op,
                    operand: Box::new(operand),
                },
                span,
            });
        }
        self.parse_postfix_expr()
    }

    fn parse_postfix_expr(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_primary_expr()?;
        loop {
            let next = match self.peek() {
                Some(token) => token,
                None => break,
            };
            if next.is_punct(Punct::Period) {
                self.pos += 1;
                let (field, field_span) = self.expect_identifier("a member name after `.`")?;
                let span = Span::new(expr.span.start, field_span.end);
                expr = Expr {
                    kind: ExprKind::Member {
                        base: Box::new(expr),
                        field,
                        field_span,
                    },
                    span,
                };
            } else if next.is_punct(Punct::LBracket) {
                self.pos += 1;
                let index = self.parse_expr()?;
                let close = self.expect_punct(Punct::RBracket)?;
                let span = Span::new(expr.span.start, close.span.end);
                expr = Expr {
                    kind: ExprKind::Index {
                        base: Box::new(expr),
                        index: Box::new(index),
                    },
                    span,
                };
            } else if next.is_punct(Punct::LParen) {
                let (args, argument_span) = self.parse_argument_list()?;
                let span = Span::new(expr.span.start, argument_span.end);
                expr = Expr {
                    kind: ExprKind::Call {
                        callee: Box::new(expr),
                        args,
                    },
                    span,
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_argument_list(&mut self) -> Result<(Vec<Expr>, Span), ParseError> {
        let open = self.expect_punct(Punct::LParen)?;
        let mut args: Vec<Expr> = Vec::new();
        if !self.at_punct(Punct::RParen) {
            loop {
                let arg = self.parse_expr()?;
                args.push(arg);
                if self.at_punct(Punct::Comma) {
                    self.pos += 1;
                    if self.at_punct(Punct::RParen) {
                        break;
                    }
                    continue;
                }
                break;
            }
        }
        let close = self.expect_punct(Punct::RParen)?;
        Ok((args, open.span.merge(&close.span)))
    }

    fn parse_primary_expr(&mut self) -> Result<Expr, ParseError> {
        let token = match self.peek() {
            Some(token) => token,
            None => {
                return Err(self.expected_error(ParseErrorKind::ExpectedExpression, "an expression"))
            }
        };
        match token.kind.clone() {
            TokenKind::Number(number) => {
                self.pos += 1;
                Ok(Expr {
                    kind: ExprKind::Literal(Literal::Number(number)),
                    span: token.span,
                })
            }
            TokenKind::Keyword(Keyword::True) => {
                self.pos += 1;
                Ok(Expr {
                    kind: ExprKind::Literal(Literal::Bool(true)),
                    span: token.span,
                })
            }
            TokenKind::Keyword(Keyword::False) => {
                self.pos += 1;
                Ok(Expr {
                    kind: ExprKind::Literal(Literal::Bool(false)),
                    span: token.span,
                })
            }
            TokenKind::StringLiteral(text) => {
                self.pos += 1;
                Ok(Expr {
                    kind: ExprKind::Literal(Literal::String(text)),
                    span: token.span,
                })
            }
            TokenKind::Identifier(name) => {
                self.pos += 1;
                let mut template_args: Vec<TemplateArg> = Vec::new();
                let mut template_span: Option<Span> = None;
                let mut end = token.span.end;
                if self.at_template_start() {
                    let (args, span) = self.parse_template_args_for(&name)?;
                    template_args = args;
                    template_span = Some(span);
                    end = span.end;
                }
                Ok(Expr {
                    kind: ExprKind::Ident {
                        name,
                        name_span: token.span,
                        template_args,
                        template_span,
                    },
                    span: Span::new(token.span.start, end),
                })
            }
            TokenKind::Punct(Punct::LParen) => {
                self.pos += 1;
                let inner = self.parse_expr()?;
                let close = self.expect_punct(Punct::RParen)?;
                Ok(Expr {
                    kind: ExprKind::Paren {
                        inner: Box::new(inner),
                    },
                    span: token.span.merge(&close.span),
                })
            }
            _ => Err(self.expected_error(ParseErrorKind::ExpectedExpression, "an expression")),
        }
    }
}

// ===========================================================================
// Template argument classification
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TemplateArgumentKind {
    Type,
    Expr,
    Any,
}

fn template_argument_kind(name: &str, index: usize) -> TemplateArgumentKind {
    if let Some(_) = vector_size(name) {
        return TemplateArgumentKind::Type;
    }
    if let Some(_) = matrix_shape(name) {
        return TemplateArgumentKind::Type;
    }
    match name {
        "atomic" | "bitcast" => TemplateArgumentKind::Type,
        "array" | "binding_array" => {
            if index == 0 {
                TemplateArgumentKind::Type
            } else {
                TemplateArgumentKind::Expr
            }
        }
        "ptr" => {
            if index == 1 {
                TemplateArgumentKind::Type
            } else {
                TemplateArgumentKind::Expr
            }
        }
        _ => TemplateArgumentKind::Any,
    }
}

// ===========================================================================
// Convenience entry points
// ===========================================================================

/// Parse a complete WGSL module.
///
/// Returns the first lexical or syntax error. This is the main entry point of
/// the module.
pub fn parse_module(source: &str) -> Result<Module, ParseError> {
    let mut parser = Parser::new(source)?;
    parser.parse_module()
}

/// Parse a single expression and require the whole input to be consumed.
pub fn parse_expression(source: &str) -> Result<Expr, ParseError> {
    let mut parser = Parser::new(source)?;
    parser.parse_expression()
}

/// Parse a single type specifier and require the whole input to be consumed.
pub fn parse_type(source: &str) -> Result<Type, ParseError> {
    let mut parser = Parser::new(source)?;
    parser.parse_type()
}

/// List the entry points of `module` (the free-function form of
/// [`Module::entry_points`]).
pub fn entry_points(module: &Module) -> Vec<EntryPoint> {
    module.entry_points()
}
