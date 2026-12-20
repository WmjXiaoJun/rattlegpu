//! Tests for the phase-2 WGSL parser and AST.
//!
//! Coverage follows the WGSL grammar (WGSL 1.0 / current spec) and the naga
//! AST shape: module declarations, attributes, type generators, statements,
//! precedence-correct expressions, template-list token handling, spans and
//! errors, plus complete vertex/fragment and compute shaders.

use wgpu_rattle::wgsl_lexer::{
    LexErrorKind, Number, Punct, SourcePosition, Span, Token, TokenKind,
};
use wgpu_rattle::wgsl_parser::{
    builtin_required_extension, canonical_extension_name, extension_kind, find_attribute,
    is_known_extension, is_valid_diagnostic_rule, parse_expression, parse_module, parse_type,
    Attribute, BinaryOp, Block, DiagnosticSeverity, Expr, ExprKind, ExtensionKind, FunctionDecl,
    Literal, Module, ModuleDirectiveKind, ModuleItem, ParseError, ParseErrorKind, Parser, Scalar,
    ShaderStage, StatementKind, StructDecl, SwitchSelector, TemplateArg, Type, TypeKind, UnaryOp,
    VarDecl, DIAGNOSTIC_RULES, ENABLE_EXTENSIONS, LANGUAGE_EXTENSIONS,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn parse_ok(source: &str) -> Module {
    match parse_module(source) {
        Ok(module) => module,
        Err(error) => panic!(
            "parse_module failed for {:?}: {:?} at {}..{} ({:?})",
            source,
            error,
            error.span.start,
            error.span.end,
            error.span.text(source)
        ),
    }
}

fn parse_err(source: &str) -> ParseError {
    match parse_module(source) {
        Ok(module) => panic!("expected a parse error for {:?}, got {:?}", source, module),
        Err(error) => error,
    }
}

fn expr_ok(source: &str) -> Expr {
    match parse_expression(source) {
        Ok(expr) => expr,
        Err(error) => panic!("parse_expression failed for {:?}: {:?}", source, error),
    }
}

fn expr_err(source: &str) -> ParseError {
    match parse_expression(source) {
        Ok(expr) => panic!("expected an expression error for {:?}, got {:?}", source, expr),
        Err(error) => error,
    }
}

fn type_ok(source: &str) -> Type {
    match parse_type(source) {
        Ok(ty) => ty,
        Err(error) => panic!("parse_type failed for {:?}: {:?}", source, error),
    }
}

fn type_err(source: &str) -> ParseError {
    match parse_type(source) {
        Ok(ty) => panic!("expected a type error for {:?}, got {:?}", source, ty),
        Err(error) => error,
    }
}

fn only_item(module: &Module) -> &ModuleItem {
    assert_eq!(module.items.len(), 1, "expected exactly one module item");
    &module.items[0]
}

fn only_function(module: &Module) -> &FunctionDecl {
    match only_item(module) {
        ModuleItem::Function(function) => function,
        other => panic!("expected a function, got {:?}", other),
    }
}

fn only_struct(module: &Module) -> &StructDecl {
    match only_item(module) {
        ModuleItem::Struct(decl) => decl,
        other => panic!("expected a struct, got {:?}", other),
    }
}

fn only_var(module: &Module) -> &VarDecl {
    match only_item(module) {
        ModuleItem::GlobalVar(decl) => decl,
        other => panic!("expected a global var, got {:?}", other),
    }
}

fn attr_names(attributes: &[Attribute]) -> Vec<&str> {
    let mut names = Vec::new();
    for attribute in attributes {
        names.push(attribute.name.as_str());
    }
    names
}

fn number_text(number: Number) -> String {
    match number {
        Number::AbstractInt(v) => format!("int({})", v),
        Number::AbstractFloat(v) => format!("float({})", v),
        Number::I32(v) => format!("i32({})", v),
        Number::U32(v) => format!("u32({})", v),
        Number::F32(v) => format!("f32({})", v),
        Number::F16(v) => format!("f16({})", v.to_bits()),
        Number::F64(v) => format!("f64({})", v),
        Number::I64(v) => format!("i64({})", v),
        Number::U64(v) => format!("u64({})", v),
    }
}

fn dump_template_args(args: &[TemplateArg]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for arg in args {
        match arg {
            TemplateArg::Type(ty) => parts.push(dump_type(ty)),
            TemplateArg::Expr(expr) => parts.push(dump_expr(expr)),
        }
    }
    parts.join(", ")
}

fn dump_type(ty: &Type) -> String {
    match &ty.kind {
        TypeKind::Scalar(scalar) => scalar.as_str().to_string(),
        TypeKind::Vector { size, element } => {
            format!("vec{}<{}>", size, dump_type(element))
        }
        TypeKind::Matrix {
            columns,
            rows,
            element,
        } => format!("mat{}x{}<{}>", columns, rows, dump_type(element)),
        TypeKind::Array { element, count } => match count {
            Some(count) => format!("array<{}, {}>", dump_type(element), dump_expr(count)),
            None => format!("array<{}>", dump_type(element)),
        },
        TypeKind::Atomic { element } => format!("atomic<{}>", dump_type(element)),
        TypeKind::Pointer {
            address_space,
            target,
            access_mode,
            ..
        } => match access_mode {
            Some(mode) => format!("ptr<{}, {}, {}>", address_space, dump_type(target), mode),
            None => format!("ptr<{}, {}>", address_space, dump_type(target)),
        },
        TypeKind::Named { name, .. } => name.clone(),
        TypeKind::Generic { name, args, .. } => {
            format!("{}<{}>", name, dump_template_args(args))
        }
    }
}

fn dump_expr(expr: &Expr) -> String {
    match &expr.kind {
        ExprKind::Literal(literal) => match literal {
            Literal::Bool(value) => {
                if *value {
                    "true".to_string()
                } else {
                    "false".to_string()
                }
            }
            Literal::Number(number) => number_text(*number),
            Literal::String(text) => format!("{:?}", text),
        },
        ExprKind::Ident {
            name,
            template_args,
            ..
        } => {
            if template_args.is_empty() {
                name.clone()
            } else {
                format!("{}<{}>", name, dump_template_args(template_args))
            }
        }
        ExprKind::Unary { op, operand } => format!("({} {})", op.as_str(), dump_expr(operand)),
        ExprKind::Binary { op, left, right } => {
            format!("({} {} {})", op.as_str(), dump_expr(left), dump_expr(right))
        }
        ExprKind::Call { callee, args } => {
            let mut out = String::new();
            out.push_str("(call ");
            out.push_str(&dump_expr(callee));
            for arg in args {
                out.push(' ');
                out.push_str(&dump_expr(arg));
            }
            out.push(')');
            out
        }
        ExprKind::Index { base, index } => {
            format!("(index {} {})", dump_expr(base), dump_expr(index))
        }
        ExprKind::Member { base, field, .. } => {
            format!("(member {} {})", dump_expr(base), field)
        }
        ExprKind::Paren { inner } => format!("(paren {})", dump_expr(inner)),
    }
}

fn expr_dump(source: &str) -> String {
    dump_expr(&expr_ok(source))
}

fn statement_kinds(block: &Block) -> Vec<&'static str> {
    let mut kinds = Vec::new();
    for statement in &block.statements {
        kinds.push(statement_kind_name(&statement.kind));
    }
    kinds
}

fn statement_kind_name(kind: &StatementKind) -> &'static str {
    match kind {
        StatementKind::Empty => "empty",
        StatementKind::Block(_) => "block",
        StatementKind::Var(_) => "var",
        StatementKind::Let(_) => "let",
        StatementKind::Const(_) => "const",
        StatementKind::Return(_) => "return",
        StatementKind::If { .. } => "if",
        StatementKind::For { .. } => "for",
        StatementKind::While { .. } => "while",
        StatementKind::Loop { .. } => "loop",
        StatementKind::Switch { .. } => "switch",
        StatementKind::Break => "break",
        StatementKind::Continue => "continue",
        StatementKind::Discard => "discard",
        StatementKind::ConstAssert(_) => "const_assert",
        StatementKind::Phony(_) => "phony",
        StatementKind::Assign { .. } => "assign",
        StatementKind::Increment(_) => "increment",
        StatementKind::Decrement(_) => "decrement",
        StatementKind::Expr(_) => "expr",
    }
}

fn body_of(source: &str) -> Block {
    let module = parse_ok(source);
    module.items.len();
    match module.items[0].clone() {
        ModuleItem::Function(function) => function.body,
        other => panic!("expected a function body, got {:?}", other),
    }
}

// ---------------------------------------------------------------------------
// Module structure, comments, spans
// ---------------------------------------------------------------------------

#[test]
fn empty_module_and_empty_global_declarations() {
    let module = parse_ok("");
    assert!(module.items.is_empty());
    assert_eq!(module.span.start, 0);
    assert_eq!(module.span.end, 0);

    let source = "  ;; // nothing here\n/* block */ ;";
    let module = parse_ok(source);
    assert!(module.items.is_empty());
    assert_eq!(module.span, wgpu_rattle::wgsl_lexer::Span::new(0, source.len()));
}

#[test]
fn module_span_covers_whole_source() {
    let source = "// leading\nconst N = 1;\n";
    let module = parse_ok(source);
    assert_eq!(module.span.start, 0);
    assert_eq!(module.span.end, source.len());
    assert_eq!(module.span.text(source), source);
}

#[test]
fn module_item_order_is_preserved() {
    let source = r#"
        struct S { a: f32 }
        alias A = f32;
        const C = 1;
        override O: i32 = 2;
        var<private> v: i32;
        fn f() {}
        const_assert C > 0;
    "#;
    let module = parse_ok(source);
    assert_eq!(module.items.len(), 7);
    assert!(matches!(module.items[0], ModuleItem::Struct(_)));
    assert!(matches!(module.items[1], ModuleItem::Alias(_)));
    assert!(matches!(module.items[2], ModuleItem::Const(_)));
    assert!(matches!(module.items[3], ModuleItem::Override(_)));
    assert!(matches!(module.items[4], ModuleItem::GlobalVar(_)));
    assert!(matches!(module.items[5], ModuleItem::Function(_)));
    assert!(matches!(module.items[6], ModuleItem::ConstAssert(_)));
}

// ---------------------------------------------------------------------------
// Structs and aliases
// ---------------------------------------------------------------------------

#[test]
fn struct_with_member_attributes_and_type_generators() {
    let source = r#"struct Vertex {
    @location(0) position: vec3<f32>,
    @location(1) @interpolate(flat, either) color: vec4<f32>,
    @builtin(position) clip: vec4<f32>
}"#;
    let module = parse_ok(source);
    let decl = only_struct(&module);
    assert_eq!(decl.name, "Vertex");
    assert_eq!(decl.name_span.text(source), "Vertex");
    assert_eq!(decl.name_span.start, 7);
    assert_eq!(decl.name_span.end, 13);
    assert_eq!(decl.span.text(source), source);
    assert_eq!(decl.members.len(), 3);

    let position = &decl.members[0];
    assert_eq!(position.name, "position");
    assert_eq!(attr_names(&position.attributes), ["location"]);
    assert_eq!(position.attributes[0].span.text(source), "@location(0)");
    assert_eq!(position.span.text(source), "@location(0) position: vec3<f32>");
    assert_eq!(dump_type(&position.ty), "vec3<f32>");
    assert_eq!(position.ty.span.text(source), "vec3<f32>");
    match &position.ty.kind {
        TypeKind::Vector { size, element } => {
            assert_eq!(*size, 3);
            assert_eq!(element.as_scalar(), Some(Scalar::F32));
        }
        other => panic!("expected a vector type, got {:?}", other),
    }

    let color = &decl.members[1];
    assert_eq!(attr_names(&color.attributes), ["location", "interpolate"]);
    assert_eq!(color.attributes[1].span.text(source), "@interpolate(flat, either)");
    assert_eq!(color.attributes[1].args.len(), 2);
    assert_eq!(dump_expr(&color.attributes[1].args[0]), "flat");
    assert_eq!(dump_expr(&color.attributes[1].args[1]), "either");
    assert_eq!(dump_type(&color.ty), "vec4<f32>");

    let clip = &decl.members[2];
    assert_eq!(attr_names(&clip.attributes), ["builtin"]);
    assert_eq!(dump_expr(&clip.attributes[0].args[0]), "position");
    assert_eq!(dump_type(&clip.ty), "vec4<f32>");
    assert_eq!(decl.members[2].span.text(source), "@builtin(position) clip: vec4<f32>");
}

#[test]
fn struct_trailing_comma_empty_and_optional_semicolon() {
    let decl = only_struct(&parse_ok("struct Empty {}")).clone();
    assert!(decl.members.is_empty());
    assert_eq!(decl.span.text("struct Empty {}"), "struct Empty {}");

    let decl = only_struct(&parse_ok("struct One { a: f32, };")).clone();
    assert_eq!(decl.members.len(), 1);
    assert_eq!(decl.members[0].name, "a");

    // Stray semicolons after declarations are accepted as empty global
    // declarations.
    let module = parse_ok("struct S { a: f32 }; struct T { b: i32 };");
    assert_eq!(module.items.len(), 2);

    // A missing comma between members is an error at the second member name.
    let source = "struct S { a: f32 b: f32 }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "b");
    assert!(error.message.contains("expected `,` or `}`"));
}

#[test]
fn struct_member_missing_colon_or_name() {
    let source = "struct S { @align(16) a f32 }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "f32");
    assert!(error.message.contains("expected `:`"));

    let source = "struct { a: f32 }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedIdentifier);
    assert_eq!(error.span.text(source), "{");

    let source = "struct S { a: }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedType);
    assert_eq!(error.span.text(source), "}");
}

#[test]
fn struct_span_includes_leading_attributes() {
    let source = "@foo struct S { a: f32 }";
    let decl = only_struct(&parse_ok(source)).clone();
    assert_eq!(decl.span.text(source), source);
    assert_eq!(attr_names(&decl.attributes), ["foo"]);
}

#[test]
fn alias_declaration() {
    let source = "alias Vec3f = vec3<f32>;";
    let module = parse_ok(source);
    match only_item(&module) {
        ModuleItem::Alias(alias) => {
            assert_eq!(alias.name, "Vec3f");
            assert_eq!(alias.name_span.text(source), "Vec3f");
            assert_eq!(dump_type(&alias.ty), "vec3<f32>");
            assert_eq!(alias.ty.span.text(source), "vec3<f32>");
            assert_eq!(alias.span.text(source), "alias Vec3f = vec3<f32>");
        }
        other => panic!("expected an alias, got {:?}", other),
    }

    let error = parse_err("alias Vec3f vec3<f32>;");
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text("alias Vec3f vec3<f32>;"), "vec3");
}

// ---------------------------------------------------------------------------
// Global variables, consts, overrides
// ---------------------------------------------------------------------------

#[test]
fn global_var_with_group_binding_and_storage_template() {
    let source = "@group(0) @binding(1) var<storage, read_write> data: array<u32>;";
    let decl = only_var(&parse_ok(source)).clone();
    assert_eq!(attr_names(&decl.attributes), ["group", "binding"]);
    assert_eq!(decl.attributes[0].span.text(source), "@group(0)");
    assert_eq!(decl.attributes[1].span.text(source), "@binding(1)");
    assert_eq!(dump_expr(&decl.attributes[0].args[0]), "int(0)");
    assert_eq!(dump_expr(&decl.attributes[1].args[0]), "int(1)");
    assert_eq!(decl.name, "data");
    assert_eq!(decl.name_span.text(source), "data");
    assert_eq!(decl.address_space.as_deref(), Some("storage"));
    assert_eq!(decl.access_mode.as_deref(), Some("read_write"));
    assert_eq!(
        decl.address_space_span.unwrap().text(source),
        "storage"
    );
    assert_eq!(decl.access_mode_span.unwrap().text(source), "read_write");
    assert_eq!(dump_type(decl.ty.as_ref().unwrap()), "array<u32>");
    assert!(decl.init.is_none());
    assert_eq!(
        decl.span.text(source),
        source.trim_end_matches(';')
    );
}

#[test]
fn global_var_uniform_private_workgroup_forms() {
    let source = "@group(2) @binding(3) var<uniform> uniforms: Uniforms;";
    let decl = only_var(&parse_ok(source)).clone();
    assert_eq!(decl.address_space.as_deref(), Some("uniform"));
    assert!(decl.access_mode.is_none());
    assert!(decl.access_mode_span.is_none());
    assert_eq!(dump_type(decl.ty.as_ref().unwrap()), "Uniforms");
    match &decl.ty.as_ref().unwrap().kind {
        TypeKind::Named { name, name_span } => {
            assert_eq!(name, "Uniforms");
            assert_eq!(name_span.text(source), "Uniforms");
        }
        other => panic!("expected a named type, got {:?}", other),
    }

    let decl = only_var(&parse_ok("var<private> counter: i32 = 0;")).clone();
    assert_eq!(decl.address_space.as_deref(), Some("private"));
    assert_eq!(dump_expr(decl.init.as_ref().unwrap()), "int(0)");
    assert_eq!(decl.span.text("var<private> counter: i32 = 0;"), "var<private> counter: i32 = 0");

    let decl = only_var(&parse_ok("var<workgroup> tile: array<f32, 64>;")).clone();
    assert_eq!(decl.address_space.as_deref(), Some("workgroup"));
    assert_eq!(dump_type(decl.ty.as_ref().unwrap()), "array<f32, int(64)>");
}

#[test]
fn global_var_initializer_without_type_and_with_texture_type() {
    let decl = only_var(&parse_ok("var<private> v = vec3<f32>(1.0, 2.0, 3.0);")).clone();
    assert!(decl.ty.is_none());
    assert_eq!(
        dump_expr(decl.init.as_ref().unwrap()),
        "(call vec3<f32> float(1) float(2) float(3))"
    );

    let decl = only_var(&parse_ok("var tex: texture_2d<f32>;")).clone();
    assert_eq!(dump_type(decl.ty.as_ref().unwrap()), "texture_2d<f32>");
    assert!(decl.address_space.is_none());

    let decl = only_var(&parse_ok("var storage_tex: texture_storage_2d<rgba8unorm, write>;")).clone();
    assert_eq!(
        dump_type(decl.ty.as_ref().unwrap()),
        "texture_storage_2d<rgba8unorm, write>"
    );
}

#[test]
fn var_template_errors() {
    let source = "var<> x: i32;";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::TemplateList);
    assert_eq!(error.span.text(source), ">");

    let source = "var<storage, read_write, extra> x: i32;";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::TemplateList);
    assert_eq!(error.span.text(source), "extra");

    let source = "var<17> x: i32;";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedIdentifier);
    assert_eq!(error.span.text(source), "17");

    // With template discovery on, an unmatched `<` after `array` is not a
    // template start at all: the lexer emits `LessThan`, so `array` is
    // reported as missing its template argument list.
    let source = "var x: array<u32";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedType);
    assert_eq!(error.span.text(source), "array");
    assert!(error.message.contains("requires a template argument list"));
}

#[test]
fn module_const_and_override_declarations() {
    let source = r#"
        const N: u32 = 4u;
        const M = N * 2u;
        @id(7) override SCALE: f32 = 1.0;
        @id(1) override COUNT: u32;
    "#;
    let module = parse_ok(source);
    assert_eq!(module.items.len(), 4);

    match &module.items[0] {
        ModuleItem::Const(decl) => {
            assert_eq!(decl.name, "N");
            assert_eq!(decl.name_span.text(source), "N");
            assert_eq!(decl.ty.as_ref().unwrap().as_scalar(), Some(Scalar::U32));
            assert_eq!(dump_expr(&decl.init), "u32(4)");
            assert_eq!(decl.span.text(source), "const N: u32 = 4u");
        }
        other => panic!("expected a const, got {:?}", other),
    }
    match &module.items[1] {
        ModuleItem::Const(decl) => {
            assert_eq!(decl.name, "M");
            assert!(decl.ty.is_none());
            assert_eq!(dump_expr(&decl.init), "(* N u32(2))");
        }
        other => panic!("expected a const, got {:?}", other),
    }
    match &module.items[2] {
        ModuleItem::Override(decl) => {
            assert_eq!(decl.name, "SCALE");
            assert_eq!(attr_names(&decl.attributes), ["id"]);
            assert_eq!(decl.attributes[0].span.text(source), "@id(7)");
            assert_eq!(decl.ty.as_ref().unwrap().as_scalar(), Some(Scalar::F32));
            assert_eq!(dump_expr(decl.init.as_ref().unwrap()), "float(1)");
            assert_eq!(
                decl.span.text(source),
                "@id(7) override SCALE: f32 = 1.0"
            );
        }
        other => panic!("expected an override, got {:?}", other),
    }
    match &module.items[3] {
        ModuleItem::Override(decl) => {
            assert_eq!(decl.name, "COUNT");
            assert!(decl.init.is_none());
            assert_eq!(dump_type(decl.ty.as_ref().unwrap()), "u32");
        }
        other => panic!("expected an override, got {:?}", other),
    }
}

#[test]
fn module_const_assert_and_local_const_assert() {
    let source = "const N = 4; const_assert N > 0;";
    let module = parse_ok(source);
    assert_eq!(module.items.len(), 2);
    match &module.items[1] {
        ModuleItem::ConstAssert(assertion) => {
            assert_eq!(dump_expr(&assertion.expr), "(> N int(0))");
            assert_eq!(assertion.span.text(source), "const_assert N > 0");
        }
        other => panic!("expected a const_assert, got {:?}", other),
    }

    let block = body_of("fn f() { const_assert 1 < 2; }");
    assert_eq!(statement_kinds(&block), ["const_assert"]);
    match &block.statements[0].kind {
        StatementKind::ConstAssert(expr) => assert_eq!(dump_expr(expr), "(< int(1) int(2))"),
        other => panic!("expected const_assert, got {:?}", other),
    }
}

#[test]
fn module_attribute_helpers_and_lookup() {
    let source = r#"
        struct VertexInput { @location(0) position: vec3<f32> }
        @group(0) @binding(0) var<uniform> uniforms: VertexInput;
        fn helper() -> f32 { return 1.0; }
        @compute @workgroup_size(8, 4, 2) fn main() {}
    "#;
    let module = parse_ok(source);
    assert!(module.find_struct("VertexInput").is_some());
    assert!(module.find_struct("Missing").is_none());
    assert!(module.find_global_var("uniforms").is_some());
    assert!(module.find_global_var("VertexInput").is_none());
    assert!(module.find_function("helper").is_some());
    assert!(module.find_function("main").is_some());
    assert!(module.find_function("nope").is_none());

    let helper = module.find_function("helper").unwrap();
    assert!(!helper.has_attribute("vertex"));
    assert_eq!(helper.stage(), None);
    let main = module.find_function("main").unwrap();
    assert!(main.has_attribute("compute"));
    assert_eq!(main.stage(), Some(ShaderStage::Compute));
    assert!(main.attribute("workgroup_size").is_some());
    assert!(main.attribute("vertex").is_none());
    let wg = main.attribute("workgroup_size").unwrap();
    assert!(wg.is("workgroup_size"));
    assert_eq!(wg.arg(0).map(dump_expr), Some("int(8)".to_string()));
    assert_eq!(wg.arg(1).map(dump_expr), Some("int(4)".to_string()));
    assert_eq!(wg.arg(2).map(dump_expr), Some("int(2)".to_string()));
    assert_eq!(wg.arg(3).map(dump_expr), None);

    let uniforms_attr = find_attribute(&module.find_global_var("uniforms").unwrap().attributes, "binding");
    assert!(uniforms_attr.is_some());
    assert_eq!(uniforms_attr.unwrap().arg(0).map(dump_expr), Some("int(0)".to_string()));
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

#[test]
fn scalar_types() {
    let cases = [
        ("bool", Scalar::Bool),
        ("i32", Scalar::I32),
        ("u32", Scalar::U32),
        ("f16", Scalar::F16),
        ("f32", Scalar::F32),
        ("f64", Scalar::F64),
        ("i64", Scalar::I64),
        ("u64", Scalar::U64),
    ];
    for (name, scalar) in cases {
        let ty = type_ok(name);
        assert_eq!(ty.kind, TypeKind::Scalar(scalar));
        assert_eq!(ty.as_scalar(), Some(scalar));
        assert_eq!(ty.span.text(name), name);
        assert_eq!(scalar.as_str(), name);
        assert_eq!(Scalar::from_name(name), Some(scalar));
    }
    assert_eq!(Scalar::from_name("f32x"), None);
}

#[test]
fn vector_types() {
    for (name, size) in [("vec2<f32>", 2u8), ("vec3<i32>", 3), ("vec4<bool>", 4)] {
        let ty = type_ok(name);
        assert_eq!(ty.span.text(name), name);
        match &ty.kind {
            TypeKind::Vector { size: found, element } => {
                assert_eq!(*found, size);
                assert!(element.as_scalar().is_some());
            }
            other => panic!("expected vector for {:?}, got {:?}", name, other),
        }
        assert_eq!(dump_type(&ty), name);
    }
    let ty = type_ok("vec3<vec3<f32>>");
    assert_eq!(dump_type(&ty), "vec3<vec3<f32>>");

    let error = type_err("vec3");
    assert_eq!(error.kind, ParseErrorKind::ExpectedType);
    assert_eq!(error.span.text("vec3"), "vec3");
    assert!(error.message.contains("template argument list"));

    let error = type_err("vec3<f32, f32>");
    assert_eq!(error.kind, ParseErrorKind::TemplateList);
    assert_eq!(error.span.text("vec3<f32, f32>"), "f32");

    // Unknown generic type names are preserved as `Generic`; no semantic
    // validation of type-generator names is performed.
    let ty = type_ok("vec5<f32>");
    assert_eq!(dump_type(&ty), "vec5<f32>");
}

#[test]
fn matrix_types_all_shapes() {
    let shapes = [
        ("mat2x2", 2u8, 2u8),
        ("mat2x3", 2, 3),
        ("mat2x4", 2, 4),
        ("mat3x2", 3, 2),
        ("mat3x3", 3, 3),
        ("mat3x4", 3, 4),
        ("mat4x2", 4, 2),
        ("mat4x3", 4, 3),
        ("mat4x4", 4, 4),
    ];
    for (name, columns, rows) in shapes {
        let source = format!("{}<f32>", name);
        let ty = type_ok(&source);
        match &ty.kind {
            TypeKind::Matrix {
                columns: found_columns,
                rows: found_rows,
                element,
            } => {
                assert_eq!(*found_columns, columns);
                assert_eq!(*found_rows, rows);
                assert_eq!(element.as_scalar(), Some(Scalar::F32));
            }
            other => panic!("expected matrix for {:?}, got {:?}", source, other),
        }
        assert_eq!(ty.span.text(&source), source);
    }

    let error = type_err("mat4x4");
    assert_eq!(error.kind, ParseErrorKind::ExpectedType);
    assert_eq!(error.span.text("mat4x4"), "mat4x4");
}

#[test]
fn array_types_with_and_without_count() {
    let ty = type_ok("array<vec4<f32>>");
    assert_eq!(dump_type(&ty), "array<vec4<f32>>");
    assert_eq!(ty.span.text("array<vec4<f32>>"), "array<vec4<f32>>");
    match &ty.kind {
        TypeKind::Array { element, count } => {
            assert!(count.is_none());
            assert_eq!(dump_type(element), "vec4<f32>");
        }
        other => panic!("expected an array, got {:?}", other),
    }

    let source = "array<f32, 4>";
    let ty = type_ok(source);
    assert_eq!(dump_type(&ty), "array<f32, int(4)>");
    assert_eq!(ty.span.text(source), source);
    match &ty.kind {
        TypeKind::Array { count, .. } => {
            assert_eq!(dump_expr(count.as_ref().unwrap()), "int(4)");
        }
        other => panic!("expected an array, got {:?}", other),
    }

    let ty = type_ok("array<vec3<f32>, N * 2>");
    assert_eq!(dump_type(&ty), "array<vec3<f32>, (* N int(2))>");

    let ty = type_ok("array<array<f32, 4>, 2>");
    assert_eq!(dump_type(&ty), "array<array<f32, int(4)>, int(2)>");

    let error = type_err("array<>");
    assert_eq!(error.kind, ParseErrorKind::TemplateList);
    assert_eq!(error.span.text("array<>"), ">");
    let error = type_err("array");
    assert_eq!(error.kind, ParseErrorKind::ExpectedType);
    assert_eq!(error.span.text("array"), "array");
}

#[test]
fn atomic_pointer_and_named_types() {
    let ty = type_ok("atomic<u32>");
    assert_eq!(dump_type(&ty), "atomic<u32>");
    match &ty.kind {
        TypeKind::Atomic { element } => assert_eq!(element.as_scalar(), Some(Scalar::U32)),
        other => panic!("expected atomic, got {:?}", other),
    }

    let source = "ptr<function, f32>";
    let ty = type_ok(source);
    assert_eq!(dump_type(&ty), "ptr<function, f32>");
    assert_eq!(ty.span.text(source), source);
    match &ty.kind {
        TypeKind::Pointer {
            address_space,
            address_space_span,
            target,
            access_mode,
            access_mode_span,
        } => {
            assert_eq!(address_space, "function");
            assert_eq!(address_space_span.text(source), "function");
            assert_eq!(target.as_scalar(), Some(Scalar::F32));
            assert!(access_mode.is_none());
            assert!(access_mode_span.is_none());
        }
        other => panic!("expected a pointer, got {:?}", other),
    }

    let source = "ptr<storage, array<vec4<f32>>, read_write>";
    let ty = type_ok(source);
    assert_eq!(dump_type(&ty), "ptr<storage, array<vec4<f32>>, read_write>");
    assert_eq!(ty.span.text(source), source);
    match &ty.kind {
        TypeKind::Pointer {
            address_space,
            target,
            access_mode,
            access_mode_span,
            ..
        } => {
            assert_eq!(address_space, "storage");
            assert_eq!(dump_type(target), "array<vec4<f32>>");
            assert_eq!(access_mode.as_deref(), Some("read_write"));
            assert_eq!(access_mode_span.unwrap().text(source), "read_write");
        }
        other => panic!("expected a pointer, got {:?}", other),
    }

    for name in ["sampler", "sampler_comparison", "MyStruct", "texture_depth_2d"] {
        let ty = type_ok(name);
        match &ty.kind {
            TypeKind::Named { name: found, .. } => assert_eq!(found, name),
            other => panic!("expected named type {:?}, got {:?}", name, other),
        }
        assert_eq!(ty.name(), Some(name));
    }
}

#[test]
fn generic_texture_and_binding_array_types() {
    let ty = type_ok("texture_2d<f32>");
    assert_eq!(dump_type(&ty), "texture_2d<f32>");
    match &ty.kind {
        TypeKind::Generic { name, args, .. } => {
            assert_eq!(name, "texture_2d");
            assert_eq!(args.len(), 1);
            match &args[0] {
                TemplateArg::Type(inner) => assert_eq!(inner.as_scalar(), Some(Scalar::F32)),
                other => panic!("expected a type argument, got {:?}", other),
            }
        }
        other => panic!("expected a generic type, got {:?}", other),
    }

    let source = "texture_storage_2d<rgba8unorm, write>";
    let ty = type_ok(source);
    assert_eq!(dump_type(&ty), "texture_storage_2d<rgba8unorm, write>");
    match &ty.kind {
        TypeKind::Generic { name, args, .. } => {
            assert_eq!(name, "texture_storage_2d");
            assert_eq!(args.len(), 2);
            match &args[0] {
                TemplateArg::Expr(expr) => assert_eq!(dump_expr(expr), "rgba8unorm"),
                other => panic!("expected an expression argument, got {:?}", other),
            }
            match &args[1] {
                TemplateArg::Expr(expr) => assert_eq!(dump_expr(expr), "write"),
                other => panic!("expected an expression argument, got {:?}", other),
            }
        }
        other => panic!("expected a generic type, got {:?}", other),
    }

    let ty = type_ok("binding_array<f32, 4>");
    assert_eq!(dump_type(&ty), "binding_array<f32, int(4)>");
    let ty = type_ok("binding_array<MyStruct>");
    assert_eq!(dump_type(&ty), "binding_array<MyStruct>");
}

#[test]
fn type_errors_have_spans() {
    let source = "ptr<function>";
    let error = type_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), ">");
    assert!(error.message.contains("expected `,`"));

    let source = "ptr<function, f32, read_write, extra>";
    let error = type_err(source);
    assert_eq!(error.kind, ParseErrorKind::TemplateList);
    assert_eq!(error.span.text(source), "extra");

    let source = "atomic<>";
    let error = type_err(source);
    assert_eq!(error.kind, ParseErrorKind::TemplateList);
    assert_eq!(error.span.text(source), ">");

    let source = "f32<i32>";
    let error = type_err(source);
    assert_eq!(error.kind, ParseErrorKind::TemplateList);
    assert_eq!(error.span.text(source), "<");

    // An unmatched `<` is a comparison token, not a template-list start, so
    // `vec3` is reported as a vector type missing its template argument list.
    let source = "vec3<f32";
    let error = type_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedType);
    assert_eq!(error.span.text(source), "vec3");
    assert!(error.message.contains("requires a template argument list"));

    let source = "f32 x";
    let error = type_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "x");
    assert!(error.message.contains("expected end of input"));

    let source = "let x = 1";
    let error = type_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedType);
    assert_eq!(error.span.text(source), "let");
}

// ---------------------------------------------------------------------------
// Expressions: literals, precedence, associativity
// ---------------------------------------------------------------------------

#[test]
fn literal_expressions() {
    assert_eq!(dump_expr(&expr_ok("true")), "true");
    assert_eq!(dump_expr(&expr_ok("false")), "false");
    assert_eq!(dump_expr(&expr_ok("42")), "int(42)");
    assert_eq!(dump_expr(&expr_ok("42u")), "u32(42)");
    assert_eq!(dump_expr(&expr_ok("7i")), "i32(7)");
    assert_eq!(dump_expr(&expr_ok("1.5f")), "f32(1.5)");
    assert_eq!(dump_expr(&expr_ok("0x2a")), "int(42)");
    assert_eq!(dump_expr(&expr_ok("0x1p2")), "float(4)");
    assert_eq!(dump_expr(&expr_ok("1e3")), "float(1000)");
    assert_eq!(dump_expr(&expr_ok("\"hello\"")), "\"hello\"");

    let expr = expr_ok("42u");
    assert_eq!(expr.span.text("42u"), "42u");
    match expr.kind {
        ExprKind::Literal(Literal::Number(Number::U32(value))) => assert_eq!(value, 42),
        other => panic!("expected a u32 literal, got {:?}", other),
    }

    // Unary minus is an operator, not part of the numeric literal.
    let expr = expr_ok("-1");
    assert_eq!(dump_expr(&expr), "(- int(1))");
    match expr.kind {
        ExprKind::Unary { op, .. } => assert_eq!(op, UnaryOp::Negate),
        other => panic!("expected a unary expression, got {:?}", other),
    }
}

#[test]
fn binary_precedence_matches_wgsl_table() {
    let cases = [
        ("a || b && c", "(|| a (&& b c))"),
        ("a && b || c", "(|| (&& a b) c)"),
        ("a | b ^ c & d", "(| a (^ b (& c d)))"),
        ("a & b == c", "(& a (== b c))"),
        ("a == b && c != d", "(&& (== a b) (!= c d))"),
        ("a + b * c", "(+ a (* b c))"),
        ("a * b + c", "(+ (* a b) c)"),
        ("a - b - c", "(- (- a b) c)"),
        ("a / b % c", "(% (/ a b) c)"),
        ("a * b / c", "(/ (* a b) c)"),
        ("a << b + c", "(<< a (+ b c))"),
        ("a + b << c", "(<< (+ a b) c)"),
        ("a < b + c", "(< a (+ b c))"),
        ("a < b && c < d", "(&& (< a b) (< c d))"),
        ("a || b || c", "(|| (|| a b) c)"),
        ("a ^ b | c ^ d", "(| (^ a b) (^ c d))"),
        ("a & b | c & d", "(| (& a b) (& c d))"),
        ("a & b ^ c | d", "(| (^ (& a b) c) d)"),
        ("a == b", "(== a b)"),
        ("a != b", "(!= a b)"),
        ("a <= b", "(<= a b)"),
        ("a >= b", "(>= a b)"),
        ("a > b", "(> a b)"),
        ("a < b", "(< a b)"),
    ];
    for (source, expected) in cases {
        assert_eq!(expr_dump(source), expected, "source {:?}", source);
    }
}

#[test]
fn parentheses_preserve_grouping() {
    assert_eq!(expr_dump("(a + b) * c"), "(* (paren (+ a b)) c)");
    assert_eq!(expr_dump("a + (b * c)"), "(+ a (paren (* b c)))");
    assert_eq!(expr_dump("((a))"), "(paren (paren a))");
    assert_eq!(expr_dump("(a << b) << c"), "(<< (paren (<< a b)) c)");
    assert_eq!(expr_dump("(a < b) < c"), "(< (paren (< a b)) c)");
    assert_eq!(expr_dump("a < (b < c)"), "(< a (paren (< b c)))");

    let source = "(a + b) * c";
    let expr = expr_ok(source);
    assert_eq!(expr.span.text(source), source);
    match &expr.kind {
        ExprKind::Binary { op, left, .. } => {
            assert_eq!(*op, BinaryOp::Multiply);
            assert_eq!(left.span.text(source), "(a + b)");
            match &left.kind {
                ExprKind::Paren { inner } => assert_eq!(inner.span.text(source), "a + b"),
                other => panic!("expected parens, got {:?}", other),
            }
        }
        other => panic!("expected a binary expression, got {:?}", other),
    }
}

#[test]
fn chained_shift_and_relational_operators_require_parentheses() {
    let cases = [
        ("a < b < c", "<"),
        ("a <= b >= c", ">="),
        ("a == b == c", "=="),
        ("a < b == c", "=="),
        ("a << b << c", "<<"),
        ("a >> b << c", "<<"),
        ("a << b >> c", ">>"),
    ];
    for (source, offending) in cases {
        let error = expr_err(source);
        assert_eq!(error.kind, ParseErrorKind::UnexpectedToken, "source {:?}", source);
        assert_eq!(error.span.text(source), offending, "source {:?}", source);
        assert!(error.message.contains("parentheses"), "source {:?}", source);
    }
}

#[test]
fn unary_and_postfix_binding() {
    let cases = [
        ("-a * b", "(* (- a) b)"),
        ("!a && b", "(&& (! a) b)"),
        ("~a | b", "(| (~ a) b)"),
        ("-a.b", "(- (member a b))"),
        ("*p.x", "(* (member p x))"),
        ("&arr[i]", "(& (index arr i))"),
        ("-a[i](b).c", "(- (member (call (index a i) b) c))"),
        ("- -a", "(- (- a))"),
        ("!!a", "(! (! a))"),
        ("-a + b", "(+ (- a) b)"),
        ("a * -b", "(* a (- b))"),
        ("&*p", "(& (* p))"),
        ("*&a", "(* (& a))"),
    ];
    for (source, expected) in cases {
        assert_eq!(expr_dump(source), expected, "source {:?}", source);
    }
}

#[test]
fn calls_indexing_and_member_access() {
    assert_eq!(expr_dump("foo()"), "(call foo)");
    assert_eq!(
        expr_dump("foo(a, b, 1.0,)"),
        "(call foo a b float(1))"
    );
    assert_eq!(
        expr_dump("vec3<f32>(1.0, 2.0, 3.0)"),
        "(call vec3<f32> float(1) float(2) float(3))"
    );
    assert_eq!(
        expr_dump("mat4x4<f32>(a, b, c, d)"),
        "(call mat4x4<f32> a b c d)"
    );
    assert_eq!(
        expr_dump("bitcast<vec4<f32>>(x)"),
        "(call bitcast<vec4<f32>> x)"
    );
    assert_eq!(
        expr_dump("array<f32, 4>(1.0, 2.0, 3.0, 4.0)"),
        "(call array<f32, int(4)> float(1) float(2) float(3) float(4))"
    );
    assert_eq!(
        expr_dump("textureSample(tex, samp, uv)"),
        "(call textureSample tex samp uv)"
    );
    assert_eq!(expr_dump("a[i]"), "(index a i)");
    assert_eq!(expr_dump("a[i + 1]"), "(index a (+ i int(1)))");
    assert_eq!(expr_dump("a.b.c"), "(member (member a b) c)");
    assert_eq!(expr_dump("a.b[0]"), "(index (member a b) int(0))");
    assert_eq!(expr_dump("(a + b).x"), "(member (paren (+ a b)) x)");
    assert_eq!(expr_dump("foo().bar"), "(member (call foo) bar)");
    assert_eq!(
        expr_dump("foo(a).bar[1](b)"),
        "(call (index (member (call foo a) bar) int(1)) b)"
    );

    // Generic call with a trailing comma in the template list.
    assert_eq!(
        expr_dump("vec3<f32,>(1.0, 2.0, 3.0)"),
        "(call vec3<f32> float(1) float(2) float(3))"
    );
}

#[test]
fn generic_identifier_and_template_argument_spans() {
    let source = "vec3<f32>";
    let expr = expr_ok(source);
    assert_eq!(expr.span.text(source), source);
    match &expr.kind {
        ExprKind::Ident {
            name,
            name_span,
            template_args,
            template_span,
        } => {
            assert_eq!(name, "vec3");
            assert_eq!(name_span.text(source), "vec3");
            assert_eq!(template_args.len(), 1);
            assert_eq!(template_span.unwrap().text(source), "<f32>");
            match &template_args[0] {
                TemplateArg::Type(ty) => {
                    assert_eq!(dump_type(ty), "f32");
                    assert_eq!(ty.span.text(source), "f32");
                }
                other => panic!("expected a type argument, got {:?}", other),
            }
        }
        other => panic!("expected an identifier expression, got {:?}", other),
    }

    let source = "array<vec4<f32>, 2>";
    let expr = expr_ok(source);
    match &expr.kind {
        ExprKind::Ident {
            template_args,
            template_span,
            ..
        } => {
            assert_eq!(template_span.unwrap().text(source), "<vec4<f32>, 2>");
            assert_eq!(template_args.len(), 2);
            match &template_args[0] {
                TemplateArg::Type(ty) => assert_eq!(dump_type(ty), "vec4<f32>"),
                other => panic!("expected a type argument, got {:?}", other),
            }
            match &template_args[1] {
                TemplateArg::Expr(expr) => assert_eq!(dump_expr(expr), "int(2)"),
                other => panic!("expected an expression argument, got {:?}", other),
            }
        }
        other => panic!("expected an identifier expression, got {:?}", other),
    }

    let source = "texture_storage_2d<rgba8unorm, write>";
    let expr = expr_ok(source);
    match &expr.kind {
        ExprKind::Ident { template_args, .. } => {
            assert_eq!(template_args.len(), 2);
            match &template_args[0] {
                TemplateArg::Expr(expr) => assert_eq!(dump_expr(expr), "rgba8unorm"),
                other => panic!("expected an expression argument, got {:?}", other),
            }
        }
        other => panic!("expected an identifier expression, got {:?}", other),
    }
}

#[test]
fn comparison_operators_are_not_template_lists() {
    assert_eq!(expr_dump("a < b"), "(< a b)");
    assert_eq!(expr_dump("a > b"), "(> a b)");
    assert_eq!(expr_dump("a < b && c > d"), "(&& (< a b) (> c d))");
    assert_eq!(expr_dump("a <= b || c >= d"), "(|| (<= a b) (>= c d))");
    // In a non-template context `a < b` must remain a comparison even when a
    // `>` appears later in a separate expression clause.
    let source =
        "fn f(a: i32, b: i32) -> bool { if (a < b) { return true; } return a > b; }";
    let module = parse_ok(source);
    let function = only_function(&module);
    match &function.body.statements[0].kind {
        StatementKind::If { condition, .. } => {
            assert_eq!(dump_expr(condition), "(paren (< a b))")
        }
        other => panic!("expected an if statement, got {:?}", other),
    }
}

#[test]
fn expression_spans_cover_their_tokens() {
    let source = "foo.bar(1, 2).baz[0]";
    let expr = expr_ok(source);
    assert_eq!(expr.span.text(source), source);
    match &expr.kind {
        ExprKind::Index { base, index } => {
            assert_eq!(base.span.text(source), "foo.bar(1, 2).baz");
            assert_eq!(index.span.text(source), "0");
            match &base.kind {
                ExprKind::Member {
                    base: inner,
                    field,
                    field_span,
                } => {
                    assert_eq!(field, "baz");
                    assert_eq!(field_span.text(source), "baz");
                    assert_eq!(inner.span.text(source), "foo.bar(1, 2)");
                    match &inner.kind {
                        ExprKind::Call { callee, args } => {
                            assert_eq!(callee.span.text(source), "foo.bar");
                            assert_eq!(args.len(), 2);
                            assert_eq!(args[0].span.text(source), "1");
                            assert_eq!(args[1].span.text(source), "2");
                            match &callee.kind {
                                ExprKind::Member {
                                    base: object,
                                    field: member_field,
                                    field_span: member_span,
                                } => {
                                    assert_eq!(object.span.text(source), "foo");
                                    assert_eq!(member_field, "bar");
                                    assert_eq!(member_span.text(source), "bar");
                                }
                                other => panic!("expected a member access, got {:?}", other),
                            }
                        }
                        other => panic!("expected a call, got {:?}", other),
                    }
                }
                other => panic!("expected a member access, got {:?}", other),
            }
        }
        other => panic!("expected an index expression, got {:?}", other),
    }

    let source = "a + b * c";
    let expr = expr_ok(source);
    assert_eq!(expr.span.start, 0);
    assert_eq!(expr.span.end, source.len());
    match &expr.kind {
        ExprKind::Binary { left, right, .. } => {
            assert_eq!(left.span.text(source), "a");
            assert_eq!(right.span.text(source), "b * c");
            match &right.kind {
                ExprKind::Binary { left: inner_left, right: inner_right, .. } => {
                    assert_eq!(inner_left.span.text(source), "b");
                    assert_eq!(inner_right.span.text(source), "c");
                }
                other => panic!("expected a binary expression, got {:?}", other),
            }
        }
        other => panic!("expected a binary expression, got {:?}", other),
    }

    let expr = expr_ok("&a[0]");
    assert_eq!(expr.span.text("&a[0]"), "&a[0]");
    match &expr.kind {
        ExprKind::Unary { operand, .. } => {
            assert_eq!(operand.span.text("&a[0]"), "a[0]");
        }
        other => panic!("expected a unary expression, got {:?}", other),
    }
}

#[test]
fn expression_errors() {
    let error = expr_err("");
    assert_eq!(error.kind, ParseErrorKind::UnexpectedEndOfInput);
    assert_eq!(error.span.start, 0);

    let source = "a +";
    let error = expr_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedEndOfInput);
    assert_eq!(error.span.start, source.len());

    let source = "a b";
    let error = expr_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "b");

    let source = "(a + b";
    let error = expr_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedEndOfInput);
    assert!(error.message.contains("expected `)`"));

    let source = "foo(,)";
    let error = expr_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedExpression);
    assert_eq!(error.span.text(source), ",");

    let source = "a.";
    let error = expr_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedEndOfInput);
    assert!(error.message.contains("member name"));

    let source = "a[]";
    let error = expr_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedExpression);
    assert_eq!(error.span.text(source), "]");

    let source = "vec3<>";
    let error = expr_err(source);
    assert_eq!(error.kind, ParseErrorKind::TemplateList);
    assert_eq!(error.span.text(source), ">");

    let source = "a + *";
    let error = expr_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedEndOfInput);

    let source = "true false";
    let error = expr_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "false");
}

#[test]
fn recursion_limit_is_reported_not_overflowed() {
    let mut source = String::from("fn f() { let x = ");
    let mut i: usize = 0;
    while i < 400 {
        source.push('(');
        i += 1;
    }
    source.push('1');
    i = 0;
    while i < 400 {
        source.push(')');
        i += 1;
    }
    source.push_str("; }");
    let error = parse_err(&source);
    assert_eq!(error.kind, ParseErrorKind::RecursionLimitExceeded);
    assert!(error.message.contains("recursion limit"));
    assert!(error.span.start <= source.len());

    let mut deep_type = String::new();
    i = 0;
    while i < 300 {
        deep_type.push_str("array<");
        i += 1;
    }
    deep_type.push_str("f32");
    i = 0;
    while i < 300 {
        deep_type.push('>');
        i += 1;
    }
    let error = type_err(&deep_type);
    assert_eq!(error.kind, ParseErrorKind::RecursionLimitExceeded);
    assert!(error.span.end <= deep_type.len());
}

// ---------------------------------------------------------------------------
// Statements: declarations, control flow, assignments
// ---------------------------------------------------------------------------

#[test]
fn local_var_let_const_declarations() {
    let source = r#"fn f() {
    var x: i32 = 0;
    let y = x + 1;
    let z: f32 = 2.0;
    const C: u32 = 3u;
    var untyped = vec2<f32>(1.0, 2.0);
}"#;
    let module = parse_ok(source);
    let block = &only_function(&module).body;
    assert_eq!(statement_kinds(block), ["var", "let", "let", "const", "var"]);

    match &block.statements[0].kind {
        StatementKind::Var(decl) => {
            assert_eq!(decl.name, "x");
            assert_eq!(decl.name_span.text(source), "x");
            assert_eq!(decl.ty.as_ref().unwrap().as_scalar(), Some(Scalar::I32));
            assert_eq!(dump_expr(decl.init.as_ref().unwrap()), "int(0)");
            assert_eq!(decl.span.text(source), "var x: i32 = 0");
            assert_eq!(block.statements[0].span.text(source), "var x: i32 = 0;");
        }
        other => panic!("expected var, got {:?}", other),
    }
    match &block.statements[1].kind {
        StatementKind::Let(decl) => {
            assert_eq!(decl.name, "y");
            assert!(decl.ty.is_none());
            assert_eq!(dump_expr(&decl.init), "(+ x int(1))");
        }
        other => panic!("expected let, got {:?}", other),
    }
    match &block.statements[2].kind {
        StatementKind::Let(decl) => {
            assert_eq!(decl.ty.as_ref().unwrap().as_scalar(), Some(Scalar::F32));
            assert_eq!(dump_expr(&decl.init), "float(2)");
        }
        other => panic!("expected let, got {:?}", other),
    }
    match &block.statements[3].kind {
        StatementKind::Const(decl) => {
            assert_eq!(decl.name, "C");
            assert_eq!(decl.ty.as_ref().unwrap().as_scalar(), Some(Scalar::U32));
            assert_eq!(dump_expr(&decl.init), "u32(3)");
        }
        other => panic!("expected const, got {:?}", other),
    }
    match &block.statements[4].kind {
        StatementKind::Var(decl) => {
            assert!(decl.ty.is_none());
            assert_eq!(dump_expr(decl.init.as_ref().unwrap()), "(call vec2<f32> float(1) float(2))");
        }
        other => panic!("expected var, got {:?}", other),
    }
}

#[test]
fn local_var_with_template_list() {
    let block = body_of("fn f() { var<function> x: i32 = 1; }");
    match &block.statements[0].kind {
        StatementKind::Var(decl) => {
            assert_eq!(decl.address_space.as_deref(), Some("function"));
            assert_eq!(dump_expr(decl.init.as_ref().unwrap()), "int(1)");
        }
        other => panic!("expected var, got {:?}", other),
    }
}

#[test]
fn return_statements_with_and_without_value() {
    let block = body_of("fn f() { return; return 1; return a + b * c; }");
    assert_eq!(statement_kinds(&block), ["return", "return", "return"]);
    match &block.statements[0].kind {
        StatementKind::Return(value) => assert!(value.is_none()),
        other => panic!("expected return, got {:?}", other),
    }
    match &block.statements[1].kind {
        StatementKind::Return(value) => assert_eq!(dump_expr(value.as_ref().unwrap()), "int(1)"),
        other => panic!("expected return, got {:?}", other),
    }
    match &block.statements[2].kind {
        StatementKind::Return(value) => {
            assert_eq!(dump_expr(value.as_ref().unwrap()), "(+ a (* b c))");
        }
        other => panic!("expected return, got {:?}", other),
    }

    let source = "fn f() { return 1 }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "}");
    assert!(error.message.contains("expected `;`"));

    let source = "fn f() { return }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "}");
    assert!(error.message.contains("expected `;`"));
}

#[test]
fn if_else_if_else_structure() {
    let source = r#"fn sign(x: i32) -> i32 {
    if (x < 0) {
        return -1;
    } else if (x == 0) {
        return 0;
    } else {
        return 1;
    }
}"#;
    let module = parse_ok(source);
    let block = &only_function(&module).body;
    assert_eq!(statement_kinds(block), ["if"]);
    let outer = &block.statements[0];
    assert!(outer.span.text(source).starts_with("if (x < 0)"));
    assert!(outer.span.text(source).ends_with('}'));
    match &outer.kind {
        StatementKind::If {
            condition,
            then_block,
            else_block,
        } => {
            assert_eq!(dump_expr(condition), "(paren (< x int(0)))");
            assert_eq!(statement_kinds(then_block), ["return"]);
            let else_block = else_block.as_ref().expect("else block");
            assert_eq!(statement_kinds(else_block), ["if"]);
            match &else_block.statements[0].kind {
                StatementKind::If {
                    condition: second_condition,
                    then_block: second_then,
                    else_block: second_else,
                } => {
                    assert_eq!(dump_expr(second_condition), "(paren (== x int(0)))");
                    assert_eq!(statement_kinds(second_then), ["return"]);
                    let second_else = second_else.as_ref().expect("final else");
                    assert_eq!(statement_kinds(second_else), ["return"]);
                }
                other => panic!("expected nested if, got {:?}", other),
            }
        }
        other => panic!("expected if, got {:?}", other),
    }

    let block = body_of("fn f() { if (a) { } }");
    match &block.statements[0].kind {
        StatementKind::If { else_block, .. } => assert!(else_block.is_none()),
        other => panic!("expected if, got {:?}", other),
    }
}

#[test]
fn while_and_for_statements() {
    let source = r#"fn f(n: i32) {
    while (n > 0) { n = n - 1; }
    for (var i: i32 = 0; i < 4; i++) { n += i; }
    for (var j = 0; j < 8; j = j + 1) { n -= 1; }
    for (;;) { break; }
    for (n = 0; n < 2; n++) { continue; }
}"#;
    let module = parse_ok(source);
    let block = &only_function(&module).body;
    assert_eq!(statement_kinds(block), ["while", "for", "for", "for", "for"]);

    match &block.statements[0].kind {
        StatementKind::While { condition, body } => {
            assert_eq!(dump_expr(condition), "(paren (> n int(0)))");
            assert_eq!(statement_kinds(body), ["assign"]);
        }
        other => panic!("expected while, got {:?}", other),
    }
    match &block.statements[1].kind {
        StatementKind::For {
            init,
            condition,
            update,
            body,
        } => {
            let init = init.as_ref().expect("init");
            assert_eq!(statement_kind_name(&init.kind), "var");
            match &init.kind {
                StatementKind::Var(decl) => {
                    assert_eq!(decl.name, "i");
                    assert_eq!(decl.ty.as_ref().unwrap().as_scalar(), Some(Scalar::I32));
                }
                other => panic!("expected var init, got {:?}", other),
            }
            assert_eq!(dump_expr(condition.as_ref().unwrap()), "(< i int(4))");
            let update = update.as_ref().expect("update");
            assert_eq!(statement_kind_name(&update.kind), "increment");
            assert_eq!(statement_kinds(body), ["assign"]);
        }
        other => panic!("expected for, got {:?}", other),
    }
    match &block.statements[2].kind {
        StatementKind::For { update, .. } => {
            assert_eq!(statement_kind_name(&update.as_ref().unwrap().kind), "assign");
        }
        other => panic!("expected for, got {:?}", other),
    }
    match &block.statements[3].kind {
        StatementKind::For {
            init,
            condition,
            update,
            body,
        } => {
            assert!(init.is_none());
            assert!(condition.is_none());
            assert!(update.is_none());
            assert_eq!(statement_kinds(body), ["break"]);
        }
        other => panic!("expected for, got {:?}", other),
    }
    match &block.statements[4].kind {
        StatementKind::For { init, update, .. } => {
            assert_eq!(statement_kind_name(&init.as_ref().unwrap().kind), "assign");
            assert_eq!(statement_kind_name(&update.as_ref().unwrap().kind), "increment");
        }
        other => panic!("expected for, got {:?}", other),
    }
}

#[test]
fn for_with_block_update_and_calls() {
    let source = "fn f() { for (init(); cond(); { tick(); }) { step(); } }";
    let block = body_of(source);
    match &block.statements[0].kind {
        StatementKind::For {
            init,
            condition,
            update,
            body,
        } => {
            assert_eq!(statement_kind_name(&init.as_ref().unwrap().kind), "expr");
            assert_eq!(dump_expr(condition.as_ref().unwrap()), "(call cond)");
            match &update.as_ref().unwrap().kind {
                StatementKind::Block(block) => assert_eq!(statement_kinds(block), ["expr"]),
                other => panic!("expected block update, got {:?}", other),
            }
            assert_eq!(statement_kinds(body), ["expr"]);
        }
        other => panic!("expected for, got {:?}", other),
    }

    let block = body_of("fn f() { for (var i = 0; ; i++) { } }");
    match &block.statements[0].kind {
        StatementKind::For { condition, .. } => assert!(condition.is_none()),
        other => panic!("expected for, got {:?}", other),
    }
}

#[test]
fn loop_with_continuing_and_break_if() {
    let source = r#"fn f() {
    var i: i32 = 0;
    loop {
        if (i >= 4) {
            break;
        }
        i++;
        continuing {
            i += 1;
            break if i > 10;
        }
    }
}"#;
    let module = parse_ok(source);
    let block = &only_function(&module).body;
    assert_eq!(statement_kinds(block), ["var", "loop"]);
    let loop_statement = &block.statements[1];
    match &loop_statement.kind {
        StatementKind::Loop { body, continuing } => {
            assert_eq!(statement_kinds(body), ["if", "increment"]);
            let continuing = continuing.as_ref().expect("continuing block");
            assert_eq!(statement_kinds(&continuing.block), ["assign"]);
            assert_eq!(dump_expr(continuing.break_if.as_ref().unwrap()), "(> i int(10))");
            assert_eq!(
                continuing.span.text(source),
                "continuing {\n            i += 1;\n            break if i > 10;\n        }"
            );
            // The body span covers the whole loop body, including the
            // continuing block.
            assert!(body.span.end >= continuing.span.end);
        }
        other => panic!("expected loop, got {:?}", other),
    }

    let block = body_of("fn f() { loop { break; } }");
    match &block.statements[0].kind {
        StatementKind::Loop { body, continuing } => {
            assert_eq!(statement_kinds(body), ["break"]);
            assert!(continuing.is_none());
        }
        other => panic!("expected loop, got {:?}", other),
    }

    let block = body_of("fn f() { loop { continuing { break if a; } } }");
    match &block.statements[0].kind {
        StatementKind::Loop { body, continuing } => {
            assert!(body.statements.is_empty());
            let continuing = continuing.as_ref().unwrap();
            assert_eq!(dump_expr(continuing.break_if.as_ref().unwrap()), "a");
        }
        other => panic!("expected loop, got {:?}", other),
    }
}

#[test]
fn switch_statement_parses_clauses_selectors_and_bodies() {
    let source = r#"fn f(x: i32) {
    switch x {
        case 0: {
            a = 1;
        }
        default {
            a = 2;
        }
        case 1, 2, {
            a = 3;
        }
        case 3, default {
            a = 4;
        }
    }
}"#;
    let module = parse_ok(source);
    let block = &only_function(&module).body;
    assert_eq!(statement_kinds(block), ["switch"]);
    match &block.statements[0].kind {
        StatementKind::Switch { selector, cases } => {
            assert_eq!(dump_expr(selector), "x");
            assert_eq!(cases.len(), 4);

            // `case 0: { ... }`
            assert_eq!(cases[0].selectors.len(), 1);
            match &cases[0].selectors[0] {
                SwitchSelector::Expr(expr) => assert_eq!(dump_expr(expr), "int(0)"),
                other => panic!("expected a case expression, got {:?}", other),
            }
            assert_eq!(statement_kinds(&cases[0].body), ["assign"]);
            assert!(cases[0].span.text(source).starts_with("case 0: {"));
            assert!(cases[0].span.text(source).ends_with("}"));

            // `default { ... }`: the colon is optional.
            assert_eq!(cases[1].selectors.len(), 1);
            match &cases[1].selectors[0] {
                SwitchSelector::Default(span) => assert_eq!(span.text(source), "default"),
                other => panic!("expected a default selector, got {:?}", other),
            }
            assert_eq!(statement_kinds(&cases[1].body), ["assign"]);
            assert!(cases[1].span.text(source).starts_with("default {"));

            // `case 1, 2, { ... }`: multiple selectors and a trailing comma.
            assert_eq!(cases[2].selectors.len(), 2);
            match &cases[2].selectors[0] {
                SwitchSelector::Expr(expr) => assert_eq!(dump_expr(expr), "int(1)"),
                other => panic!("expected a case expression, got {:?}", other),
            }
            match &cases[2].selectors[1] {
                SwitchSelector::Expr(expr) => assert_eq!(dump_expr(expr), "int(2)"),
                other => panic!("expected a case expression, got {:?}", other),
            }
            assert!(cases[2].span.text(source).starts_with("case 1, 2, {"));

            // `case 3, default { ... }`: `default` among several selectors.
            assert_eq!(cases[3].selectors.len(), 2);
            match &cases[3].selectors[0] {
                SwitchSelector::Expr(expr) => assert_eq!(dump_expr(expr), "int(3)"),
                other => panic!("expected a case expression, got {:?}", other),
            }
            match &cases[3].selectors[1] {
                SwitchSelector::Default(span) => assert_eq!(span.text(source), "default"),
                other => panic!("expected a default selector, got {:?}", other),
            }
            assert!(cases[3].span.text(source).starts_with("case 3, default {"));
        }
        other => panic!("expected switch, got {:?}", other),
    }
}

#[test]
fn switch_selectors_are_expressions_constants_and_parenthesized() {
    let source = r#"fn f(x: i32) {
    switch (x + 1) {
        case 0 { }
        case 1 + 2, 4 - 1 { }
        case 3 : { }
        case default { }
    }
}"#;
    let module = parse_ok(source);
    let block = &only_function(&module).body;
    match &block.statements[0].kind {
        StatementKind::Switch { selector, cases } => {
            assert_eq!(dump_expr(selector), "(paren (+ x int(1)))");
            assert_eq!(cases.len(), 4);
            assert!(cases[0].body.statements.is_empty());
            assert_eq!(cases[1].selectors.len(), 2);
            match &cases[1].selectors[0] {
                SwitchSelector::Expr(expr) => assert_eq!(dump_expr(expr), "(+ int(1) int(2))"),
                other => panic!("expected a case expression, got {:?}", other),
            }
            match &cases[1].selectors[1] {
                SwitchSelector::Expr(expr) => assert_eq!(dump_expr(expr), "(- int(4) int(1))"),
                other => panic!("expected a case expression, got {:?}", other),
            }
            // `case 3 : { }` (optional colon after a selector list).
            match &cases[2].selectors[0] {
                SwitchSelector::Expr(expr) => assert_eq!(dump_expr(expr), "int(3)"),
                other => panic!("expected a case expression, got {:?}", other),
            }
            assert!(cases[2].body.statements.is_empty());
            // `case default { }` is a case clause whose only selector is
            // `default`; it is syntactically the switch's default clause.
            assert_eq!(cases[3].selectors.len(), 1);
            match &cases[3].selectors[0] {
                SwitchSelector::Default(_) => {}
                other => panic!("expected a default selector, got {:?}", other),
            }
        }
        other => panic!("expected switch, got {:?}", other),
    }

    // A switch may appear in any statement position, including nested in a
    // loop body and inside another switch's clause body.
    let block = body_of(
        "fn f() { loop { switch x { case 0: { switch y { default: { break; } } } default: { continue; } } } }",
    );
    assert_eq!(statement_kinds(&block), ["loop"]);
    match &block.statements[0].kind {
        StatementKind::Loop { body, .. } => {
            assert_eq!(statement_kinds(body), ["switch"]);
            match &body.statements[0].kind {
                StatementKind::Switch { cases, .. } => {
                    assert_eq!(cases.len(), 2);
                    assert_eq!(statement_kinds(&cases[0].body), ["switch"]);
                    assert_eq!(statement_kinds(&cases[1].body), ["continue"]);
                }
                other => panic!("expected switch, got {:?}", other),
            }
        }
        other => panic!("expected loop, got {:?}", other),
    }
}

#[test]
fn switch_statement_and_clause_spans() {
    let source = "fn f() { switch x { case 0: { break; } default: { break; } } }";
    let module = parse_ok(source);
    let block = &only_function(&module).body;
    let statement = &block.statements[0];
    assert_eq!(
        statement.span.text(source),
        "switch x { case 0: { break; } default: { break; } }"
    );
    match &statement.kind {
        StatementKind::Switch { selector, cases } => {
            assert_eq!(selector.span.text(source), "x");
            assert_eq!(cases[0].span.text(source), "case 0: { break; }");
            assert_eq!(cases[0].body.span.text(source), "{ break; }");
            assert_eq!(cases[1].span.text(source), "default: { break; }");
            match &cases[1].selectors[0] {
                SwitchSelector::Default(span) => {
                    assert_eq!(span.text(source), "default");
                    assert_eq!(span.start, statement.span.text(source).find("default").unwrap() + statement.span.start);
                }
                other => panic!("expected a default selector, got {:?}", other),
            }
        }
        other => panic!("expected switch, got {:?}", other),
    }
}

#[test]
fn switch_syntax_errors_have_precise_spans() {
    // At least one `case` / `default` clause is required.
    let source = "fn f() { switch x { } }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "}");
    assert!(error.message.contains("case"));

    // A `case` clause needs at least one selector.
    let source = "fn f() { switch x { case : {} } }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedExpression);
    assert_eq!(error.span.text(source), ":");

    let source = "fn f() { switch x { case default, : {} } }";
    assert!(parse_module(source).is_ok());

    // Selectors must be comma-separated.
    let source = "fn f() { switch x { case 1 2: {} } }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "2");
    assert!(error.message.contains("expected `{`"));

    // Clauses start with `case` or `default`.
    let source = "fn f() { switch x { 1: {} } }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "1");
    assert!(error.message.contains("`case` or `default`"));

    // `default` alone cannot be followed by more selectors.
    let source = "fn f() { switch x { default, 1: {} } }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), ",");
    assert!(error.message.contains("expected `{`"));

    // Every clause body is a brace-delimited block.
    let source = "fn f() { switch x { default: 1 } }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "1");
    assert!(error.message.contains("expected `{`"));

    // A missing switch selector is an expression error.
    let source = "fn f() { switch { default: {} } }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedExpression);
    assert_eq!(error.span.text(source), "{");

    // A trailing `case` with no selector or body.
    let source = "fn f() { switch x { default: {} case } }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedExpression);
    assert_eq!(error.span.text(source), "}");
    assert!(error.message.contains("expression"));

    // Unterminated switch body.
    let source = "fn f() { switch x { case 1: {}";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedEndOfInput);
    assert!(error.message.contains("switch body"));
    assert_eq!(error.span.start, source.len());
}

#[test]
fn break_continue_discard_and_nested_blocks() {
    let source = r#"fn f() {
    ;
    {
        let inner = 1;
        if (inner > 0) { continue; }
    }
    while (true) {
        if (a) { break; }
        if (b) { discard; }
    }
}"#;
    let module = parse_ok(source);
    let block = &only_function(&module).body;
    assert_eq!(statement_kinds(block), ["empty", "block", "while"]);
    match &block.statements[1].kind {
        StatementKind::Block(inner) => {
            assert_eq!(statement_kinds(inner), ["let", "if"]);
            match &inner.statements[1].kind {
                StatementKind::If { then_block, .. } => {
                    assert_eq!(statement_kinds(then_block), ["continue"]);
                }
                other => panic!("expected if, got {:?}", other),
            }
        }
        other => panic!("expected block, got {:?}", other),
    }
    match &block.statements[2].kind {
        StatementKind::While { body, .. } => {
            assert_eq!(statement_kinds(body), ["if", "if"]);
            match &body.statements[0].kind {
                StatementKind::If { then_block, .. } => {
                    assert_eq!(statement_kinds(then_block), ["break"]);
                }
                other => panic!("expected if, got {:?}", other),
            }
            match &body.statements[1].kind {
                StatementKind::If { then_block, .. } => {
                    assert_eq!(statement_kinds(then_block), ["discard"]);
                }
                other => panic!("expected if, got {:?}", other),
            }
        }
        other => panic!("expected while, got {:?}", other),
    }
}

#[test]
fn assignment_and_compound_assignment_operators() {
    let source = r#"fn f() {
    var x: i32 = 0;
    x = 1;
    x += 2;
    x -= 3;
    x *= 4;
    x /= 5;
    x %= 6;
    x &= 7;
    x |= 8;
    x ^= 9;
    x <<= 1;
    x >>= 2;
}"#;
    let module = parse_ok(source);
    let block = &only_function(&module).body;
    let expected = [
        None,
        Some(BinaryOp::Add),
        Some(BinaryOp::Subtract),
        Some(BinaryOp::Multiply),
        Some(BinaryOp::Divide),
        Some(BinaryOp::Remainder),
        Some(BinaryOp::BitAnd),
        Some(BinaryOp::BitOr),
        Some(BinaryOp::BitXor),
        Some(BinaryOp::ShiftLeft),
        Some(BinaryOp::ShiftRight),
    ];
    assert_eq!(block.statements.len(), 1 + expected.len());
    let expected_values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2];
    let mut i: usize = 0;
    while i < expected.len() {
        let statement = &block.statements[i + 1];
        match &statement.kind {
            StatementKind::Assign { target, op, value } => {
                assert_eq!(*op, expected[i], "statement {}", i);
                assert_eq!(dump_expr(target), "x");
                assert_eq!(dump_expr(value), format!("int({})", expected_values[i]));
                assert_eq!(statement.span.text(source), statement.span.text(source).trim());
                assert!(statement.span.text(source).ends_with(';'));
            }
            other => panic!("expected assignment at {}, got {:?}", i, other),
        }
        i += 1;
    }

    let source = "fn f() { arr[0].x = 1; *p = 2; (*p) += 3; }";
    let module = parse_ok(source);
    let block = &only_function(&module).body;
    assert_eq!(statement_kinds(block), ["assign", "assign", "assign"]);
    match &block.statements[0].kind {
        StatementKind::Assign { target, .. } => {
            assert_eq!(dump_expr(target), "(member (index arr int(0)) x)");
        }
        other => panic!("expected assign, got {:?}", other),
    }
    match &block.statements[1].kind {
        StatementKind::Assign { target, .. } => assert_eq!(dump_expr(target), "(* p)"),
        other => panic!("expected assign, got {:?}", other),
    }
}

#[test]
fn increment_decrement_phony_and_expression_statements() {
    let source = r#"fn f() {
    var i: i32 = 0;
    i++;
    i--;
    foo(1, 2);
    bar();
    _ = baz();
    _ = i;
}"#;
    let module = parse_ok(source);
    let block = &only_function(&module).body;
    assert_eq!(
        statement_kinds(block),
        ["var", "increment", "decrement", "expr", "expr", "phony", "phony"]
    );
    match &block.statements[1].kind {
        StatementKind::Increment(expr) => assert_eq!(dump_expr(expr), "i"),
        other => panic!("expected increment, got {:?}", other),
    }
    match &block.statements[2].kind {
        StatementKind::Decrement(expr) => assert_eq!(dump_expr(expr), "i"),
        other => panic!("expected decrement, got {:?}", other),
    }
    match &block.statements[3].kind {
        StatementKind::Expr(expr) => assert_eq!(dump_expr(expr), "(call foo int(1) int(2))"),
        other => panic!("expected expression statement, got {:?}", other),
    }
    match &block.statements[5].kind {
        StatementKind::Phony(expr) => assert_eq!(dump_expr(expr), "(call baz)"),
        other => panic!("expected phony statement, got {:?}", other),
    }
    match &block.statements[6].kind {
        StatementKind::Phony(expr) => assert_eq!(dump_expr(expr), "i"),
        other => panic!("expected phony statement, got {:?}", other),
    }
    assert!(block.statements[1].span.text(source).ends_with("i++;"));
    assert!(block.statements[5].span.text(source).ends_with("_ = baz();"));
}

#[test]
fn statement_span_includes_semicolon_and_block_braces() {
    let source = "fn f() { { let x = 1; } if (a) { b(); } }";
    let module = parse_ok(source);
    let block = &only_function(&module).body;
    assert_eq!(block.span.text(source), "{ { let x = 1; } if (a) { b(); } }");
    assert_eq!(block.statements[0].span.text(source), "{ let x = 1; }");
    match &block.statements[0].kind {
        StatementKind::Block(inner) => {
            assert_eq!(inner.span.text(source), "{ let x = 1; }");
            assert_eq!(inner.statements[0].span.text(source), "let x = 1;");
        }
        other => panic!("expected block, got {:?}", other),
    }
    assert_eq!(block.statements[1].span.text(source), "if (a) { b(); }");

    let function = only_function(&module);
    assert_eq!(function.span.text(source), source);
    assert_eq!(function.name_span.text(source), "f");
}

#[test]
fn statement_syntax_errors() {
    // `switch` is parsed; an empty switch body is still a syntax error
    // because the WGSL grammar requires at least one switch clause.
    let source = "fn f() { switch x { } }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "}");
    assert!(error.message.contains("case"));

    let source = "fn f() { break if x; }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "if");
    assert!(error.message.contains("continuing"));

    let source = "fn f() { loop { continuing { } continuing { } } }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "continuing");
    assert!(error.message.contains("after the `continuing` block"));

    let source = "fn f() { loop { continuing { } return; } }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "return");
    assert!(error.message.contains("after the `continuing` block"));

    let source = "fn f() { loop { continuing { break if a; b(); } } }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "b");
    assert!(error.message.contains("`break if` must be the last"));

    let source = "fn f() { loop { continuing { break if a; break if b; } } }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert!(error.message.contains("last statement"));
}

// ---------------------------------------------------------------------------
// Errors: syntax, spans, positions, lexer integration
// ---------------------------------------------------------------------------

#[test]
fn missing_semicolon_and_missing_operands_have_expected_spans() {
    let source = "fn f() { let x = 1 }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "}");
    assert_eq!(error.span.start, source.len() - 1);
    assert!(error.message.contains("expected `;`"));
    assert!(error.message.contains("found `}`"));

    let source = "fn f() { let x = ; }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedExpression);
    assert_eq!(error.span.text(source), ";");
    assert!(error.message.contains("expected an expression"));

    let source = "fn f() { let x = 1; }";
    assert!(parse_module(source).is_ok());

    let source = "fn f() { x = ; }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedExpression);
    assert_eq!(error.span.text(source), ";");
}

#[test]
fn malformed_declarations_report_precise_spans() {
    let source = "struct { }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedIdentifier);
    assert_eq!(error.span.text(source), "{");

    let source = "fn f( { }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedIdentifier);
    assert_eq!(error.span.text(source), "{");

    let source = "fn f() -> { }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedType);
    assert_eq!(error.span.text(source), "{");

    let source = "var x: = 1;";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedType);
    assert_eq!(error.span.text(source), "=");

    let source = "var fn: i32;";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedIdentifier);
    assert_eq!(error.span.text(source), "fn");

    let source = "fn f() { let as = 1; }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedIdentifier);
    assert_eq!(error.span.text(source), "as");
    assert!(error.message.contains("reserved word `as`"));

    let source = "const C: i32;";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), ";");
    assert!(error.message.contains("expected `=`"));

    let source = "fn f() { let x: i32 1; }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "1");
    assert!(error.message.contains("expected `=`"));

    let source = "fn f() { var x: i32 = 1 }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "}");
}

#[test]
fn unexpected_module_item_reports_expected_module_item() {
    let source = "let x = 1;";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedModuleItem);
    assert_eq!(error.span.text(source), "let");
    assert!(error.message.contains("module-level declaration"));

    let source = "fn f() {} let x = 1;";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedModuleItem);
    assert_eq!(error.span.text(source), "let");

    let source = "42;";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedModuleItem);
    assert_eq!(error.span.text(source), "42");
}

#[test]
fn module_directives_parse_before_declarations() {
    let source = "enable primitive_index;\nrequires packed_4x8_integer_dot_product;\ndiagnostic(off, derivative_uniformity);\n@compute @workgroup_size(1) fn main() {}";
    let module = parse_ok(source);
    assert_eq!(module.directives.len(), 3);
    assert_eq!(module.items.len(), 1);
    assert_eq!(module.span, Span::new(0, source.len()));

    let enable = &module.directives[0];
    assert_eq!(enable.kind, ModuleDirectiveKind::Enable);
    assert_eq!(enable.name, "primitive_index");
    assert_eq!(enable.severity, None);
    assert_eq!(enable.rule, None);
    assert_eq!(enable.span.text(source), "enable primitive_index;");
    assert_eq!(enable.name_span.text(source), "primitive_index");
    assert_eq!(enable.extension_name(), Some("primitive_index"));
    assert!(enable.is_enable());

    let requires = &module.directives[1];
    assert_eq!(requires.kind, ModuleDirectiveKind::Requires);
    assert_eq!(requires.name, "packed_4x8_integer_dot_product");
    assert_eq!(requires.span.text(source), "requires packed_4x8_integer_dot_product;");
    assert_eq!(requires.name_span.text(source), "packed_4x8_integer_dot_product");
    assert!(requires.is_requires());

    let diagnostic = &module.directives[2];
    assert_eq!(diagnostic.kind, ModuleDirectiveKind::Diagnostic);
    assert_eq!(diagnostic.name, "derivative_uniformity");
    assert_eq!(diagnostic.rule.as_deref(), Some("derivative_uniformity"));
    assert_eq!(diagnostic.severity, Some(DiagnosticSeverity::Off));
    assert_eq!(diagnostic.span.text(source), "diagnostic(off, derivative_uniformity);");
    assert_eq!(diagnostic.name_span.text(source), "derivative_uniformity");
    assert_eq!(diagnostic.severity_span.unwrap().text(source), "off");
    assert_eq!(diagnostic.diagnostic_rule(), Some("derivative_uniformity"));
    assert_eq!(diagnostic.diagnostic_severity(), Some(DiagnosticSeverity::Off));
    assert!(diagnostic.is_diagnostic());

    assert_eq!(module.enabled_extensions(), vec!["primitive_index".to_string()]);
    assert_eq!(
        module.required_extensions(),
        vec!["packed_4x8_integer_dot_product".to_string()]
    );
    assert!(module.is_extension_enabled("primitive_index"));
    assert!(!module.is_extension_enabled("subgroups"));
    assert!(module.is_extension_required("packed_4x8_integer_dot_product"));
    assert!(!module.is_extension_required("primitive_index"));
}

#[test]
fn module_directive_lists_trailing_commas_and_context_names() {
    let source = "enable f16, subgroups,;\nrequires packed_4x8_integer_dot_product, unrestricted_pointer_parameters;\n@compute @workgroup_size(1) fn main() {}";
    let module = parse_ok(source);
    assert_eq!(module.directives.len(), 4);
    assert_eq!(module.directives[0].name, "f16");
    assert_eq!(module.directives[1].name, "subgroups");
    assert_eq!(module.directives[2].name, "packed_4x8_integer_dot_product");
    assert_eq!(module.directives[3].name, "unrestricted_pointer_parameters");
    // Every name from a comma-separated list keeps the span of the whole
    // directive; its name_span points at the name token.
    assert_eq!(module.directives[0].span.text(source), "enable f16, subgroups,;");
    assert_eq!(module.directives[1].span.text(source), "enable f16, subgroups,;");
    assert_eq!(module.directives[0].name_span.text(source), "f16");
    assert_eq!(module.directives[1].name_span.text(source), "subgroups");
    assert_eq!(module.enabled_extensions(), vec!["f16".to_string(), "subgroups".to_string()]);
    assert_eq!(
        module.required_extensions(),
        vec![
            "packed_4x8_integer_dot_product".to_string(),
            "unrestricted_pointer_parameters".to_string()
        ]
    );

    // A namespaced diagnostic rule name (two name tokens separated by `.`).
    let source = "diagnostic(warning, my_ns.my_rule);\n@compute @workgroup_size(1) fn main() {}";
    let module = parse_ok(source);
    let diagnostic = &module.directives[0];
    assert_eq!(diagnostic.name, "my_ns.my_rule");
    assert_eq!(diagnostic.rule.as_deref(), Some("my_ns.my_rule"));
    assert_eq!(diagnostic.severity, Some(DiagnosticSeverity::Warning));
    assert_eq!(diagnostic.name_span.text(source), "my_ns.my_rule");
    assert_eq!(diagnostic.span.text(source), "diagnostic(warning, my_ns.my_rule);");

    // Trailing comma before `)` in a diagnostic control.
    let source = "diagnostic(info, derivative_uniformity,);\n@compute @workgroup_size(1) fn main() {}";
    let module = parse_ok(source);
    assert_eq!(module.directives[0].severity, Some(DiagnosticSeverity::Info));
    assert_eq!(module.directives[0].name, "derivative_uniformity");

    // Hyphenated WebGPU-feature-style extension aliases are joined into one
    // name (and normalized by enabled_extensions()).
    let source = "enable primitive-index, dual-source-blending;\n@compute @workgroup_size(1) fn main() {}";
    let module = parse_ok(source);
    assert_eq!(module.directives.len(), 2);
    assert_eq!(module.directives[0].name, "primitive-index");
    assert_eq!(module.directives[0].name_span.text(source), "primitive-index");
    assert_eq!(module.directives[1].name, "dual-source-blending");
    assert_eq!(module.directives[1].name_span.text(source), "dual-source-blending");
    assert_eq!(
        module.enabled_extensions(),
        vec!["primitive_index".to_string(), "dual_source_blending".to_string()]
    );
    assert!(module.is_extension_enabled("primitive_index"));
    assert!(module.is_extension_enabled("dual_source_blending"));

    // Extension / diagnostic names are context-dependent names: keywords and
    // reserved words are accepted as names and are not interpreted as such.
    let module = parse_ok("enable requires;\nenable struct,;\n@compute @workgroup_size(1) fn main() {}");
    assert_eq!(module.directives[0].name, "requires");
    assert_eq!(module.directives[1].name, "struct");

    // Stray `;` between directives does not end the directive section.
    let module = parse_ok("; ; enable f16; ;\n@compute @workgroup_size(1) fn main() {}");
    assert_eq!(module.enabled_extensions(), vec!["f16".to_string()]);
    assert_eq!(module.items.len(), 1);

    // A module that consists only of directives has no items.
    let module = parse_ok("enable f16;");
    assert_eq!(module.directives.len(), 1);
    assert_eq!(module.items.len(), 0);
}

#[test]
fn module_directive_ordering_is_enforced() {
    let cases = [
        ("fn f() {} enable f16;", "enable"),
        ("struct S { a: f32 }\nrequires f16;", "requires"),
        ("const_assert 1 < 2;\ndiagnostic(off, derivative_uniformity);", "diagnostic"),
        ("var x: i32 = 1;\nenable f16;", "enable"),
        ("alias A = f32;\nrequires packed_4x8_integer_dot_product;", "requires"),
        ("@must_use enable f16;", "enable"),
    ];
    for (source, keyword) in cases {
        let error = parse_err(source);
        assert_eq!(
            error.kind,
            ParseErrorKind::MisplacedDirective,
            "source {:?}: {:?}",
            source,
            error
        );
        assert_eq!(error.span.text(source), keyword, "source {:?}", source);
        assert!(error.message.contains("before all declarations"));
    }
}

#[test]
fn malformed_module_directives_are_rejected() {
    let source = "enable;";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedIdentifier);
    assert_eq!(error.span.text(source), ";");
    assert!(error.message.contains("extension name"));

    let source = "requires;";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedIdentifier);
    assert_eq!(error.span.text(source), ";");

    let source = "enable f16";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedEndOfInput);
    assert_eq!(error.span.start, source.len());

    let source = "enable , f16;";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedIdentifier);
    assert_eq!(error.span.text(source), ",");

    let source = "enable f16,, subgroups;";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedIdentifier);
    assert_eq!(error.span.text(source), ",");

    let source = "diagnostic(verbose, derivative_uniformity);";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::InvalidModuleDirective);
    assert_eq!(error.span.text(source), "verbose");
    assert!(error.message.contains("unknown diagnostic severity"));

    let source = "diagnostic(off);";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), ")");

    let source = "diagnostic(off, derivative_uniformity";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedEndOfInput);
    assert_eq!(error.span.start, source.len());

    let source = "diagnostic(off, derivative_uniformity, extra);";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "extra");

    let source = "diagnostic(off, a.b.c);";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), ".");

    let source = "diagnostic(off derivative_uniformity);";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "derivative_uniformity");

    let source = "diagnostic();";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedIdentifier);
    assert_eq!(error.span.text(source), ")");

    let source = "diagnostic off, derivative_uniformity);";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "off");
}

#[test]
fn extension_registry_helpers() {
    assert_eq!(ENABLE_EXTENSIONS.len(), 7);
    assert_eq!(LANGUAGE_EXTENSIONS.len(), 4);
    assert_eq!(DIAGNOSTIC_RULES.len(), 2);
    assert_eq!(canonical_extension_name("primitive_index"), Some("primitive_index"));
    assert_eq!(canonical_extension_name("primitive-index"), Some("primitive_index"));
    assert_eq!(canonical_extension_name("dual-source-blending"), Some("dual_source_blending"));
    assert_eq!(canonical_extension_name("shader-f16"), Some("f16"));
    assert_eq!(canonical_extension_name("shader_f64"), Some("f64"));
    assert_eq!(canonical_extension_name("linear_indexing"), Some("linear_indexing"));
    assert_eq!(canonical_extension_name("f64"), Some("f64"));
    assert_eq!(
        canonical_extension_name("packed_4x8_integer_dot_product"),
        Some("packed_4x8_integer_dot_product")
    );
    assert_eq!(canonical_extension_name("not_an_extension"), None);
    assert_eq!(canonical_extension_name(""), None);
    assert!(is_known_extension("subgroups"));
    assert!(!is_known_extension("not_an_extension"));
    assert_eq!(extension_kind("f16"), Some(ExtensionKind::Enable));
    assert_eq!(
        extension_kind("packed_4x8_integer_dot_product"),
        Some(ExtensionKind::Language)
    );
    assert_eq!(extension_kind("not_an_extension"), None);

    assert!(is_valid_diagnostic_rule("derivative_uniformity"));
    assert!(is_valid_diagnostic_rule("subgroup_uniformity"));
    assert!(is_valid_diagnostic_rule("my_ns.my_rule"));
    assert!(!is_valid_diagnostic_rule("bogus"));
    assert!(!is_valid_diagnostic_rule("a.b.c"));
    assert!(!is_valid_diagnostic_rule(".rule"));
    assert!(!is_valid_diagnostic_rule("rule."));

    assert_eq!(builtin_required_extension("primitive_index"), Some("primitive_index"));
    assert_eq!(builtin_required_extension("clip_distances"), Some("clip_distances"));
    assert_eq!(builtin_required_extension("global_invocation_index"), Some("linear_indexing"));
    assert_eq!(builtin_required_extension("workgroup_index"), Some("linear_indexing"));
    assert_eq!(builtin_required_extension("subgroup_size"), Some("subgroups"));
    assert_eq!(builtin_required_extension("num_subgroups"), Some("subgroups"));
    assert_eq!(builtin_required_extension("position"), None);
    assert_eq!(builtin_required_extension("vertex_index"), None);
}

#[test]
fn lexical_errors_are_wrapped_with_original_kind_and_span() {
    let source = "fn f() { let x = #; }";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::Lex(LexErrorKind::InvalidCharacter('#')));
    assert_eq!(error.span.text(source), "#");
    assert!(error.message.starts_with("lexical error:"));

    let source = "fn f() { let x = 0x; }";
    let error = parse_err(source);
    match &error.kind {
        ParseErrorKind::Lex(LexErrorKind::InvalidNumber(inner)) => {
            assert_eq!(*inner, wgpu_rattle::wgsl_lexer::NumberError::Invalid);
        }
        other => panic!("expected an invalid-number lex error, got {:?}", other),
    }
    assert_eq!(error.span.text(source), "0x");

    let source = "/* unterminated";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::Lex(LexErrorKind::UnterminatedBlockComment));
    assert_eq!(error.span.text(source), source);

    let source = "fn f() { let s = \"unterminated; }";
    let error = parse_err(source);
    assert_eq!(
        error.kind,
        ParseErrorKind::Lex(LexErrorKind::UnterminatedStringLiteral)
    );
    assert_eq!(error.span.text(source).starts_with("\"unterminated"), true);

    // Lexer errors come from Parser::new as well.
    let error = match Parser::new("fn f() { # }") {
        Ok(_) => panic!("expected a lexical error"),
        Err(error) => error,
    };
    assert_eq!(error.kind, ParseErrorKind::Lex(LexErrorKind::InvalidCharacter('#')));
    assert_eq!(error.span.start, 9);
}

#[test]
fn unexpected_end_of_input_spans_point_at_eof() {
    let cases = [
        "fn f() {",
        "fn f() { let x = 1",
        "struct S { a: f32",
        "fn f() ->",
        "fn f() { if (a) {",
        "const N =",
        "fn f(a: i32",
    ];
    for source in cases {
        let error = parse_err(source);
        assert_eq!(error.kind, ParseErrorKind::UnexpectedEndOfInput, "source {:?}", source);
        assert_eq!(error.span.start, source.len(), "source {:?}", source);
        assert_eq!(error.span.end, source.len(), "source {:?}", source);
        assert!(error.message.contains("found end of input"), "source {:?}: {}", source, error.message);
    }
}

#[test]
fn error_positions_are_line_and_column_aware() {
    let source = "fn f() {\n    let x = 1\n}\n";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);
    assert_eq!(error.span.text(source), "}");
    let position = error.position(source);
    assert_eq!(position.line, 3);
    assert_eq!(position.column, 1);
    assert_eq!(position.offset, source.find('}').unwrap());
    assert_eq!(
        position,
        SourcePosition::new(source.find('}').unwrap(), 3, 1)
    );
    assert_eq!(error.span.start_position(source).line, 3);
    assert_eq!(error.span.end_position(source).column, 2);

    let source = "fn f() { let x = 1; }\nfn g() {\n    var y: = 2;\n}";
    let error = parse_err(source);
    assert_eq!(error.kind, ParseErrorKind::ExpectedType);
    let position = error.position(source);
    assert_eq!(position.line, 3);
    assert_eq!(position.column, 12);
    assert_eq!(error.span.text(source), "=");
}

#[test]
fn messages_are_human_readable_without_panicking() {
    let error = parse_err("fn f() { let x = 1 }");
    assert!(error.message.contains("expected `;`"));
    assert!(error.message.contains("found `}`"));
    assert_eq!(error.message(), error.message.as_str());

    let constructed = ParseError::new(ParseErrorKind::ExpectedType, "custom message", wgpu_rattle::wgsl_lexer::Span::new(1, 2));
    assert_eq!(constructed.message, "custom message");
    assert_eq!(constructed.message(), "custom message");
    assert_eq!(constructed.kind, ParseErrorKind::ExpectedType);
}

// ---------------------------------------------------------------------------
// Parser API
// ---------------------------------------------------------------------------

#[test]
fn parser_new_source_and_full_input_methods() {
    let mut parser = Parser::new("a + b * c").unwrap();
    assert_eq!(parser.source(), "a + b * c");
    let expr = parser.parse_expression().unwrap();
    assert_eq!(dump_expr(&expr), "(+ a (* b c))");

    let mut parser = Parser::new("array<vec3<f32>, 4>").unwrap();
    let ty = parser.parse_type().unwrap();
    assert_eq!(dump_type(&ty), "array<vec3<f32>, int(4)>");

    let mut parser = Parser::new("const N = 1;").unwrap();
    let module = parser.parse_module().unwrap();
    assert_eq!(module.items.len(), 1);

    let mut parser = Parser::new("a b").unwrap();
    let error = parser.parse_expression().unwrap_err();
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);

    let mut parser = Parser::new("f32 x").unwrap();
    let error = parser.parse_type().unwrap_err();
    assert_eq!(error.kind, ParseErrorKind::UnexpectedToken);

    let mut parser = Parser::new("fn f() { let x = 1; } trailing").unwrap();
    let error = parser.parse_module().unwrap_err();
    assert_eq!(error.kind, ParseErrorKind::ExpectedModuleItem);
    assert_eq!(error.span.text("fn f() { let x = 1; } trailing"), "trailing");
}

#[test]
fn parser_from_tokens_accepts_a_caller_supplied_lexer_run() {
    let source = "@group(0) @binding(0) var<uniform> u: Uniforms;";
    let tokens = wgpu_rattle::wgsl_lexer::lex(source).unwrap();
    let mut parser = Parser::from_tokens(source, tokens);
    let module = parser.parse_module().unwrap();
    let decl = only_var(&module);
    assert_eq!(decl.name, "u");
    assert_eq!(decl.address_space.as_deref(), Some("uniform"));
    assert_eq!(decl.attributes.len(), 2);
}

#[test]
fn template_list_eof_is_reported_for_crafted_token_streams() {
    // The default lexer only emits TemplateArgsStart when a matching `>` was
    // found, so an unterminated template list cannot come from `lex`. The
    // parser still handles a truncated caller-supplied stream gracefully.
    let source = "vec3<f32";
    let tokens = vec![
        Token::new(TokenKind::Identifier("vec3".to_string()), Span::new(0, 4)),
        Token::new(TokenKind::Punct(Punct::TemplateArgsStart), Span::new(4, 5)),
        Token::new(TokenKind::Identifier("f32".to_string()), Span::new(5, 8)),
    ];
    let mut parser = Parser::from_tokens(source, tokens);
    let error = parser.parse_expression().unwrap_err();
    assert_eq!(error.kind, ParseErrorKind::UnexpectedEndOfInput);
    assert_eq!(error.span.start, source.len());
    assert!(error.message.contains("`>` to close a template list"));
}

#[test]
fn entry_points_are_listed_with_stages_and_workgroup_sizes() {
    let source = r#"
        @vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
        fn helper() -> f32 { return 1.0; }
        @fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
        @compute @workgroup_size(8) fn cs_one() {}
        @compute @workgroup_size(8, 4) fn cs_two() {}
        @compute @workgroup_size(8, 4, 1) fn cs_three() {}
        @compute @workgroup_size(N, M, 1, 2) fn cs_bad() {}
    "#;
    let module = parse_ok(source);
    let entries = module.entry_points();
    assert_eq!(entries.len(), 6);

    assert_eq!(entries[0].name, "vs_main");
    assert_eq!(entries[0].stage, ShaderStage::Vertex);
    assert_eq!(entries[0].function_index, 0);
    assert!(entries[0].workgroup_size.is_none());
    assert_eq!(entries[0].span.text(source).starts_with("@vertex fn vs_main"), true);

    assert_eq!(entries[1].name, "fs_main");
    assert_eq!(entries[1].stage, ShaderStage::Fragment);
    assert_eq!(entries[1].function_index, 2);
    assert!(entries[1].workgroup_size.is_none());

    assert_eq!(entries[2].name, "cs_one");
    assert_eq!(entries[2].stage, ShaderStage::Compute);
    let wg = entries[2].workgroup_size.as_ref().unwrap();
    assert_eq!(dump_expr(&wg.x), "int(8)");
    assert!(wg.y.is_none());
    assert!(wg.z.is_none());

    let wg = entries[3].workgroup_size.as_ref().unwrap();
    assert_eq!(dump_expr(&wg.x), "int(8)");
    assert_eq!(dump_expr(wg.y.as_ref().unwrap()), "int(4)");
    assert!(wg.z.is_none());

    let wg = entries[4].workgroup_size.as_ref().unwrap();
    assert_eq!(dump_expr(&wg.x), "int(8)");
    assert_eq!(dump_expr(wg.y.as_ref().unwrap()), "int(4)");
    assert_eq!(dump_expr(wg.z.as_ref().unwrap()), "int(1)");

    // Four workgroup_size arguments are syntactically valid attribute
    // arguments but cannot be represented as a WorkgroupSize, so the entry
    // point is still listed and the helper stores None.
    assert_eq!(entries[5].name, "cs_bad");
    assert!(entries[5].workgroup_size.is_none());
}

#[test]
fn entry_point_and_stage_helpers() {
    let source = "@vertex fn vs() {} @fragment fn fs() {} @compute fn cs() {} fn plain() {}";
    let module = parse_ok(source);
    assert_eq!(module.find_function("vs").unwrap().stage(), Some(ShaderStage::Vertex));
    assert_eq!(module.find_function("fs").unwrap().stage(), Some(ShaderStage::Fragment));
    assert_eq!(module.find_function("cs").unwrap().stage(), Some(ShaderStage::Compute));
    assert_eq!(module.find_function("plain").unwrap().stage(), None);
    assert_eq!(ShaderStage::Vertex.as_str(), "vertex");
    assert_eq!(ShaderStage::Fragment.as_str(), "fragment");
    assert_eq!(ShaderStage::Compute.as_str(), "compute");
}

// ---------------------------------------------------------------------------
// Complete shaders
// ---------------------------------------------------------------------------

const VERTEX_FRAGMENT_SHADER: &str = r#"// A small textured, lit vertex/fragment shader pair.
struct Uniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
}

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_normal: vec3<f32>,
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(1) @binding(0) var diffuse_texture: texture_2d<f32>;
@group(1) @binding(1) var diffuse_sampler: sampler;

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    let world_position = uniforms.model * vec4<f32>(input.position, 1.0);
    output.clip_position = uniforms.view_proj * world_position;
    output.uv = input.uv;
    output.world_normal = (uniforms.model * vec4<f32>(input.normal, 0.0)).xyz;
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let base_color = textureSample(diffuse_texture, diffuse_sampler, input.uv);
    let light_dir = normalize(vec3<f32>(0.0, 0.0, 1.0));
    let lighting = max(dot(normalize(input.world_normal), light_dir), 0.0);
    if (lighting < 0.01) {
        discard;
    }
    return vec4<f32>(base_color.rgb * lighting, base_color.a);
}
"#;

#[test]
fn real_vertex_fragment_shader_parses() {
    let module = parse_ok(VERTEX_FRAGMENT_SHADER);
    assert_eq!(module.items.len(), 8);

    // Structs and their interface attributes.
    let uniforms = module.find_struct("Uniforms").unwrap();
    assert_eq!(uniforms.members.len(), 2);
    assert_eq!(uniforms.members[0].name, "view_proj");
    assert_eq!(dump_type(&uniforms.members[0].ty), "mat4x4<f32>");
    assert_eq!(uniforms.members[1].name, "model");

    let vertex_input = module.find_struct("VertexInput").unwrap();
    assert_eq!(vertex_input.members.len(), 3);
    assert_eq!(attr_names(&vertex_input.members[0].attributes), ["location"]);
    assert_eq!(dump_type(&vertex_input.members[0].ty), "vec3<f32>");
    assert_eq!(vertex_input.members[2].name, "uv");
    assert_eq!(dump_type(&vertex_input.members[2].ty), "vec2<f32>");

    let vertex_output = module.find_struct("VertexOutput").unwrap();
    assert_eq!(vertex_output.members.len(), 3);
    assert_eq!(attr_names(&vertex_output.members[0].attributes), ["builtin"]);
    assert_eq!(
        dump_expr(&vertex_output.members[0].attributes[0].args[0]),
        "position"
    );
    assert_eq!(dump_type(&vertex_output.members[0].ty), "vec4<f32>");

    // Globals: uniform buffer, sampled texture and sampler.
    let uniforms_var = module.find_global_var("uniforms").unwrap();
    assert_eq!(attr_names(&uniforms_var.attributes), ["group", "binding"]);
    assert_eq!(uniforms_var.address_space.as_deref(), Some("uniform"));
    assert_eq!(dump_type(uniforms_var.ty.as_ref().unwrap()), "Uniforms");
    let texture = module.find_global_var("diffuse_texture").unwrap();
    assert_eq!(attr_names(&texture.attributes), ["group", "binding"]);
    assert_eq!(dump_type(texture.ty.as_ref().unwrap()), "texture_2d<f32>");
    assert!(texture.address_space.is_none());
    let sampler = module.find_global_var("diffuse_sampler").unwrap();
    assert_eq!(dump_type(sampler.ty.as_ref().unwrap()), "sampler");

    // Entry points.
    let entries = module.entry_points();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].name, "vs_main");
    assert_eq!(entries[0].stage, ShaderStage::Vertex);
    assert_eq!(entries[1].name, "fs_main");
    assert_eq!(entries[1].stage, ShaderStage::Fragment);

    let vs = module.find_function("vs_main").unwrap();
    assert_eq!(vs.params.len(), 1);
    assert_eq!(vs.params[0].name, "input");
    assert_eq!(dump_type(&vs.params[0].ty), "VertexInput");
    assert_eq!(dump_type(&vs.result.as_ref().unwrap().ty), "VertexOutput");
    assert_eq!(
        statement_kinds(&vs.body),
        ["var", "let", "assign", "assign", "assign", "return"]
    );
    match &vs.body.statements[1].kind {
        StatementKind::Let(decl) => {
            assert_eq!(decl.name, "world_position");
            assert_eq!(
                dump_expr(&decl.init),
                "(* (member uniforms model) (call vec4<f32> (member input position) float(1)))"
            );
        }
        other => panic!("expected let, got {:?}", other),
    }
    match &vs.body.statements[4].kind {
        StatementKind::Assign { target, op, value } => {
            assert!(op.is_none());
            assert_eq!(dump_expr(target), "(member output world_normal)");
            assert_eq!(
                dump_expr(value),
                "(member (paren (* (member uniforms model) (call vec4<f32> (member input normal) float(0)))) xyz)"
            );
        }
        other => panic!("expected assignment, got {:?}", other),
    }

    let fs = module.find_function("fs_main").unwrap();
    assert_eq!(fs.params.len(), 1);
    let result = fs.result.as_ref().unwrap();
    assert_eq!(attr_names(&result.attributes), ["location"]);
    assert_eq!(dump_expr(&result.attributes[0].args[0]), "int(0)");
    assert_eq!(dump_type(&result.ty), "vec4<f32>");
    assert_eq!(
        statement_kinds(&fs.body),
        ["let", "let", "let", "if", "return"]
    );
    match &fs.body.statements[0].kind {
        StatementKind::Let(decl) => {
            assert_eq!(decl.name, "base_color");
            assert_eq!(
                dump_expr(&decl.init),
                "(call textureSample diffuse_texture diffuse_sampler (member input uv))"
            );
        }
        other => panic!("expected let, got {:?}", other),
    }
    match &fs.body.statements[3].kind {
        StatementKind::If {
            condition,
            then_block,
            else_block,
        } => {
            assert_eq!(dump_expr(condition), "(paren (< lighting float(0.01)))");
            assert_eq!(statement_kinds(then_block), ["discard"]);
            assert!(else_block.is_none());
        }
        other => panic!("expected if, got {:?}", other),
    }

    // Every function is either an entry point or absent from the list.
    assert!(module.find_function("vs_main").unwrap().has_attribute("vertex"));
    assert!(!module.find_function("vs_main").unwrap().has_attribute("fragment"));
    assert_eq!(module.find_function("fs_main").unwrap().stage(), Some(ShaderStage::Fragment));
}

const COMPUTE_SHADER: &str = r#"// A particle simulation compute shader.
struct Params {
    count: u32,
    scale: f32,
};

struct Particle {
    position: vec2<f32>,
    velocity: vec2<f32>,
    color: vec4<f32>,
};

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<uniform> params: Params;

const WORKGROUP_SIZE: u32 = 64u;
const PI_OVER_2: f32 = 1.5707964;

@compute @workgroup_size(WORKGROUP_SIZE, 1)
fn simulate(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= params.count) {
        return;
    }

    var particle = particles[index];
    let dt = 0.016f;
    particle.position = particle.position + particle.velocity * dt;
    if (particle.position.x > 1.0 || particle.position.x < -1.0) {
        particle.velocity.x = -particle.velocity.x;
    }
    particles[index] = particle;

    var accumulator = 0.0;
    for (var i: i32 = 0; i < 4; i++) {
        accumulator += f32(i) * 0.25;
    }
    while (accumulator > 1.0) {
        accumulator *= 0.5;
    }

    var k: i32 = 0;
    loop {
        if (k >= 3) {
            break;
        }
        accumulator += 0.1;
        k++;
        continuing {
            k += 1;
            break if k > 10;
        }
    }

    let mask = (1u << 3u) | 0x4u;
    let flag = (mask & 1u) != 0u && index < params.count;
    if (flag) {
        particles[index].color = vec4<f32>(accumulator, PI_OVER_2, 0.0, 1.0);
    } else {
        particles[index].color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    const EXTRA: u32 = 1u;
    let bumped = index + EXTRA;
    _ = bumped;
}
"#;

#[test]
fn real_compute_shader_parses() {
    let module = parse_ok(COMPUTE_SHADER);
    assert_eq!(module.items.len(), 7);

    let params = module.find_struct("Params").unwrap();
    assert_eq!(params.members.len(), 2);
    assert_eq!(params.members[0].name, "count");
    assert_eq!(params.members[0].ty.as_scalar(), Some(Scalar::U32));
    assert_eq!(params.members[1].name, "scale");
    assert_eq!(params.members[1].ty.as_scalar(), Some(Scalar::F32));

    let particle = module.find_struct("Particle").unwrap();
    assert_eq!(particle.members.len(), 3);
    assert_eq!(dump_type(&particle.members[0].ty), "vec2<f32>");
    assert_eq!(dump_type(&particle.members[2].ty), "vec4<f32>");

    let particles = module.find_global_var("particles").unwrap();
    assert_eq!(attr_names(&particles.attributes), ["group", "binding"]);
    assert_eq!(particles.address_space.as_deref(), Some("storage"));
    assert_eq!(particles.access_mode.as_deref(), Some("read_write"));
    assert_eq!(dump_type(particles.ty.as_ref().unwrap()), "array<Particle>");

    let params_var = module.find_global_var("params").unwrap();
    assert_eq!(params_var.address_space.as_deref(), Some("uniform"));
    assert_eq!(dump_type(params_var.ty.as_ref().unwrap()), "Params");

    let workgroup_const = match &module.items[4] {
        ModuleItem::Const(decl) => decl,
        other => panic!("expected WORKGROUP_SIZE const, got {:?}", other),
    };
    assert_eq!(workgroup_const.name, "WORKGROUP_SIZE");
    assert_eq!(workgroup_const.ty.as_ref().unwrap().as_scalar(), Some(Scalar::U32));
    assert_eq!(dump_expr(&workgroup_const.init), "u32(64)");
    let pi_const = match &module.items[5] {
        ModuleItem::Const(decl) => decl,
        other => panic!("expected PI_OVER_2 const, got {:?}", other),
    };
    assert_eq!(pi_const.name, "PI_OVER_2");
    assert_eq!(dump_expr(&pi_const.init), "float(1.5707964)");

    let entries = module.entry_points();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].name, "simulate");
    assert_eq!(entries[0].stage, ShaderStage::Compute);
    assert_eq!(entries[0].function_index, 6);
    let wg = entries[0].workgroup_size.as_ref().unwrap();
    assert_eq!(dump_expr(&wg.x), "WORKGROUP_SIZE");
    assert_eq!(dump_expr(wg.y.as_ref().unwrap()), "int(1)");
    assert!(wg.z.is_none());

    let simulate = module.find_function("simulate").unwrap();
    assert_eq!(simulate.params.len(), 1);
    assert_eq!(attr_names(&simulate.params[0].attributes), ["builtin"]);
    assert_eq!(
        dump_expr(&simulate.params[0].attributes[0].args[0]),
        "global_invocation_id"
    );
    assert_eq!(dump_type(&simulate.params[0].ty), "vec3<u32>");
    assert!(simulate.result.is_none());

    assert_eq!(
        statement_kinds(&simulate.body),
        [
            "let", "if", "var", "let", "assign", "if", "assign", "var", "for", "while",
            "var", "loop", "let", "let", "if", "const", "let", "phony"
        ]
    );

    // `let index = global_id.x;`
    match &simulate.body.statements[0].kind {
        StatementKind::Let(decl) => {
            assert_eq!(decl.name, "index");
            assert_eq!(dump_expr(&decl.init), "(member global_id x)");
        }
        other => panic!("expected let, got {:?}", other),
    }
    // `if (index >= params.count) { return; }`
    match &simulate.body.statements[1].kind {
        StatementKind::If {
            condition,
            then_block,
            else_block,
        } => {
            assert_eq!(
                dump_expr(condition),
                "(paren (>= index (member params count)))"
            );
            assert_eq!(statement_kinds(then_block), ["return"]);
            assert!(else_block.is_none());
        }
        other => panic!("expected if, got {:?}", other),
    }
    // `var particle = particles[index];`
    match &simulate.body.statements[2].kind {
        StatementKind::Var(decl) => {
            assert_eq!(decl.name, "particle");
            assert_eq!(dump_expr(decl.init.as_ref().unwrap()), "(index particles index)");
        }
        other => panic!("expected var, got {:?}", other),
    }
    // `let dt = 0.016f;`
    match &simulate.body.statements[3].kind {
        StatementKind::Let(decl) => assert_eq!(decl.name, "dt"),
        other => panic!("expected let, got {:?}", other),
    }
    // `particle.position = particle.position + particle.velocity * dt;`
    match &simulate.body.statements[4].kind {
        StatementKind::Assign { target, op, value } => {
            assert!(op.is_none());
            assert_eq!(dump_expr(target), "(member particle position)");
            assert_eq!(
                dump_expr(value),
                "(+ (member particle position) (* (member particle velocity) dt))"
            );
        }
        other => panic!("expected assign, got {:?}", other),
    }
    // `if (particle.position.x > 1.0 || particle.position.x < -1.0) ...`
    match &simulate.body.statements[5].kind {
        StatementKind::If {
            condition,
            then_block,
            ..
        } => {
            assert_eq!(
                dump_expr(condition),
                "(paren (|| (> (member (member particle position) x) float(1)) (< (member (member particle position) x) (- float(1)))))"
            );
            assert_eq!(statement_kinds(then_block), ["assign"]);
        }
        other => panic!("expected if, got {:?}", other),
    }
    // `for (var i: i32 = 0; i < 4; i++) { accumulator += f32(i) * 0.25; }`
    match &simulate.body.statements[8].kind {
        StatementKind::For {
            init,
            condition,
            update,
            body,
        } => {
            match &init.as_ref().unwrap().kind {
                StatementKind::Var(decl) => assert_eq!(decl.name, "i"),
                other => panic!("expected var init, got {:?}", other),
            }
            assert_eq!(dump_expr(condition.as_ref().unwrap()), "(< i int(4))");
            match &update.as_ref().unwrap().kind {
                StatementKind::Increment(expr) => assert_eq!(dump_expr(expr), "i"),
                other => panic!("expected increment update, got {:?}", other),
            }
            assert_eq!(statement_kinds(body), ["assign"]);
            match &body.statements[0].kind {
                StatementKind::Assign { op, value, .. } => {
                    assert_eq!(*op, Some(BinaryOp::Add));
                    assert_eq!(dump_expr(value), "(* (call f32 i) float(0.25))");
                }
                other => panic!("expected assign, got {:?}", other),
            }
        }
        other => panic!("expected for, got {:?}", other),
    }
    // `while (accumulator > 1.0) { accumulator *= 0.5; }`
    match &simulate.body.statements[9].kind {
        StatementKind::While { condition, body } => {
            assert_eq!(
                dump_expr(condition),
                "(paren (> accumulator float(1)))"
            );
            match &body.statements[0].kind {
                StatementKind::Assign { op, .. } => assert_eq!(*op, Some(BinaryOp::Multiply)),
                other => panic!("expected assign, got {:?}", other),
            }
        }
        other => panic!("expected while, got {:?}", other),
    }
    // loop with continuing and break if.
    match &simulate.body.statements[11].kind {
        StatementKind::Loop { body, continuing } => {
            assert_eq!(statement_kinds(body), ["if", "assign", "increment"]);
            let continuing = continuing.as_ref().unwrap();
            assert_eq!(statement_kinds(&continuing.block), ["assign"]);
            assert_eq!(
                dump_expr(continuing.break_if.as_ref().unwrap()),
                "(> k int(10))"
            );
        }
        other => panic!("expected loop, got {:?}", other),
    }
    // `let mask = (1u << 3u) | 0x4u;`
    match &simulate.body.statements[12].kind {
        StatementKind::Let(decl) => {
            assert_eq!(decl.name, "mask");
            assert_eq!(dump_expr(&decl.init), "(| (paren (<< u32(1) u32(3))) u32(4))");
        }
        other => panic!("expected let, got {:?}", other),
    }
    // `let flag = (mask & 1u) != 0u && index < params.count;`
    match &simulate.body.statements[13].kind {
        StatementKind::Let(decl) => {
            assert_eq!(decl.name, "flag");
            assert_eq!(
                dump_expr(&decl.init),
                "(&& (!= (paren (& mask u32(1))) u32(0)) (< index (member params count)))"
            );
        }
        other => panic!("expected let, got {:?}", other),
    }
    // `const EXTRA: u32 = 1u;` and `_ = bumped;`
    match &simulate.body.statements[15].kind {
        StatementKind::Const(decl) => {
            assert_eq!(decl.name, "EXTRA");
            assert_eq!(decl.ty.as_ref().unwrap().as_scalar(), Some(Scalar::U32));
        }
        other => panic!("expected const, got {:?}", other),
    }
    match &simulate.body.statements[17].kind {
        StatementKind::Phony(expr) => assert_eq!(dump_expr(expr), "bumped"),
        other => panic!("expected phony, got {:?}", other),
    }
}

#[test]
fn complex_nested_control_flow_and_expressions_parse() {
    let source = r#"fn complex(a: i32, b: i32, c: bool) -> i32 {
    var result = 0;
    for (var i = 0; i < a; i += 1) {
        if (c && (a & b) == 0) {
            result = result + i * 2;
        } else if (a | b) != 0 {
            result -= i;
        } else {
            result ^= i;
        }
    }
    let mixed = a << 2 | b & 3 ^ 1;
    {
        let inner = mixed + 1;
        result += inner;
    }
    return result;
}"#;
    let module = parse_ok(source);
    let function = only_function(&module);
    assert_eq!(
        statement_kinds(&function.body),
        ["var", "for", "let", "block", "return"]
    );
    match &function.body.statements[1].kind {
        StatementKind::For { body, .. } => {
            assert_eq!(statement_kinds(body), ["if"]);
            match &body.statements[0].kind {
                StatementKind::If { else_block, .. } => {
                    let else_block = else_block.as_ref().unwrap();
                    match &else_block.statements[0].kind {
                        StatementKind::If { else_block: inner_else, .. } => {
                            assert!(inner_else.is_some());
                        }
                        other => panic!("expected else-if, got {:?}", other),
                    }
                }
                other => panic!("expected if, got {:?}", other),
            }
        }
        other => panic!("expected for, got {:?}", other),
    }
    match &function.body.statements[2].kind {
        StatementKind::Let(decl) => {
            assert_eq!(decl.name, "mixed");
            assert_eq!(
                dump_expr(&decl.init),
                "(| (<< a int(2)) (^ (& b int(3)) int(1)))"
            );
        }
        other => panic!("expected let, got {:?}", other),
    }
}

// ---------------------------------------------------------------------------
// Misc API surface
// ---------------------------------------------------------------------------

#[test]
fn operators_expose_spellings_and_precedence() {
    assert_eq!(UnaryOp::Negate.as_str(), "-");
    assert_eq!(UnaryOp::Not.as_str(), "!");
    assert_eq!(UnaryOp::BitNot.as_str(), "~");
    assert_eq!(UnaryOp::Deref.as_str(), "*");
    assert_eq!(UnaryOp::AddrOf.as_str(), "&");

    assert_eq!(BinaryOp::Or.precedence(), 1);
    assert_eq!(BinaryOp::And.precedence(), 2);
    assert_eq!(BinaryOp::BitOr.precedence(), 3);
    assert_eq!(BinaryOp::BitXor.precedence(), 4);
    assert_eq!(BinaryOp::BitAnd.precedence(), 5);
    assert_eq!(BinaryOp::Equal.precedence(), 6);
    assert_eq!(BinaryOp::LessThan.precedence(), 6);
    assert_eq!(BinaryOp::ShiftLeft.precedence(), 7);
    assert_eq!(BinaryOp::Add.precedence(), 8);
    assert_eq!(BinaryOp::Multiply.precedence(), 9);
    assert_eq!(BinaryOp::Remainder.precedence(), 9);
    assert!(BinaryOp::ShiftLeft.is_shift());
    assert!(!BinaryOp::Add.is_shift());
    assert!(BinaryOp::NotEqual.is_relational());
    assert!(!BinaryOp::And.is_relational());
    assert_eq!(BinaryOp::Add.as_str(), "+");
    assert_eq!(BinaryOp::And.as_str(), "&&");
    assert_eq!(BinaryOp::ShiftRight.as_str(), ">>");
    assert_eq!(BinaryOp::GreaterThanEqual.as_str(), ">=");
}

#[test]
fn attribute_arguments_are_full_expressions() {
    let source = "@workgroup_size(1 + 2, N * 4, compute_size()) @compute fn main() {}";
    let module = parse_ok(source);
    let function = only_function(&module);
    assert_eq!(attr_names(&function.attributes), ["workgroup_size", "compute"]);
    let attribute = &function.attributes[0];
    assert_eq!(attribute.args.len(), 3);
    assert_eq!(dump_expr(&attribute.args[0]), "(+ int(1) int(2))");
    assert_eq!(dump_expr(&attribute.args[1]), "(* N int(4))");
    assert_eq!(dump_expr(&attribute.args[2]), "(call compute_size)");

    // Attributes may be attached to members and parameters; all are stored
    // in source order.
    let source = "struct S { @align(16) @size(4) a: f32 } fn f(@location(0) @interpolate(flat) x: f32) {}";
    let module = parse_ok(source);
    let decl = module.find_struct("S").unwrap();
    assert_eq!(attr_names(&decl.members[0].attributes), ["align", "size"]);
    let function = module.find_function("f").unwrap();
    assert_eq!(
        attr_names(&function.params[0].attributes),
        ["location", "interpolate"]
    );
}
