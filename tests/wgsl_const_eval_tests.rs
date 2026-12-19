//! Tests for the phase-2 WGSL constant evaluator in `src/wgsl_const_eval.rs`.
//!
//! The tests are organised by concern:
//!
//! * the value/type/environment model and the literal mapping from
//!   `wgsl_lexer::Number`;
//! * operator precedence and unary/binary/logical/bitwise semantics;
//! * integer and floating-point boundaries (checked overflow, division by
//!   zero, shifts, conversion ranges, `f16` rounding);
//! * abstract numeric conversion rules, scalar/vector constructors and
//!   `bitcast`;
//! * pure builtins (`select`, `min`/`max`/`clamp`, rounding, `mix`/`step`/
//!   `smoothstep`, geometry, `all`/`any`, bit counts);
//! * module-level `const`/`override`/`alias`/`const_assert` evaluation:
//!   dependency order, cycles, duplicate declarations, non-constant
//!   references, override defaults and supplied overrides, real shaders;
//! * `eval_array_length` and `eval_workgroup_size` and their diagnostics;
//! * error spans, positions and messages.
//!
//! Expected values are hand-written from the documented subset and WGSL
//! semantics; no upstream naga constant-evaluator oracle is used (the parser
//! and lexer are this crate's own, and the evaluator is a documented
//! simplification rather than a naga port).

use wgpu_rattle::wgsl_const_eval::{
    eval_array_length, eval_array_length_expr, eval_const_type, eval_function_workgroup_size,
    eval_workgroup_size, eval_workgroup_size_exprs, evaluate_expr, evaluate_module_constants,
    evaluate_module_constants_with_overrides, ConstEnv, ConstEvalError, ConstEvalErrorKind,
    ConstScalar, ConstType, ConstValue, ModuleConstants, ScalarValue, WorkgroupSizeValue,
};
use wgpu_rattle::wgsl_lexer::{F16, Number, Span};
use wgpu_rattle::wgsl_parser::{
    parse_expression, parse_module, parse_type, Expr, Module,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn parse_expr(source: &str) -> Expr {
    match parse_expression(source) {
        Ok(expr) => expr,
        Err(error) => panic!(
            "parse_expression failed for {:?}: {:?} at {}..{} ({:?})",
            source,
            error,
            error.span.start,
            error.span.end,
            error.span.text(source)
        ),
    }
}

fn eval_with(source: &str, env: &ConstEnv) -> ConstValue {
    let expr = parse_expr(source);
    match evaluate_expr(&expr, env) {
        Ok(value) => value,
        Err(error) => panic!(
            "evaluate_expr failed for {:?}: {:?} at {:?} ({}..{}): {}",
            source,
            error.kind,
            error.span.text(source),
            error.span.start,
            error.span.end,
            error.message
        ),
    }
}

fn eval(source: &str) -> ConstValue {
    eval_with(source, &ConstEnv::new())
}

fn eval_err_with(source: &str, env: &ConstEnv) -> ConstEvalError {
    let expr = parse_expr(source);
    match evaluate_expr(&expr, env) {
        Ok(value) => panic!("expected an error for {:?}, got {:?}", source, value),
        Err(error) => {
            assert!(!error.message.is_empty(), "error message must not be empty");
            error
        }
    }
}

fn eval_err(source: &str) -> ConstEvalError {
    eval_err_with(source, &ConstEnv::new())
}

fn expect_err(source: &str, kind: ConstEvalErrorKind) -> ConstEvalError {
    let error = eval_err(source);
    assert_eq!(
        error.kind, kind,
        "source {:?}: unexpected error {:?} ({})",
        source, error.kind, error.message
    );
    assert!(!error.message.is_empty());
    error
}

fn expect_err_with(source: &str, env: &ConstEnv, kind: ConstEvalErrorKind) -> ConstEvalError {
    let error = eval_err_with(source, env);
    assert_eq!(
        error.kind, kind,
        "source {:?}: unexpected error {:?} ({})",
        source, error.kind, error.message
    );
    assert!(!error.message.is_empty());
    error
}

fn module_ok(source: &str) -> Module {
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

fn module_eval_with(source: &str, overrides: &ConstEnv) -> ModuleConstants {
    let module = module_ok(source);
    match evaluate_module_constants_with_overrides(&module, overrides) {
        Ok(result) => result,
        Err(error) => panic!(
            "evaluate_module_constants failed for {:?}: {:?} at {:?}: {}",
            source,
            error.kind,
            error.span.text(source),
            error.message
        ),
    }
}

fn module_eval(source: &str) -> ModuleConstants {
    module_eval_with(source, &ConstEnv::new())
}

fn module_err_with(source: &str, overrides: &ConstEnv) -> ConstEvalError {
    let module = module_ok(source);
    match evaluate_module_constants_with_overrides(&module, overrides) {
        Ok(result) => panic!("expected an error for {:?}, got {:?}", source, result),
        Err(error) => {
            assert!(!error.message.is_empty(), "error message must not be empty");
            error
        }
    }
}

fn module_err(source: &str) -> ConstEvalError {
    module_err_with(source, &ConstEnv::new())
}

fn expect_module_err(source: &str, kind: ConstEvalErrorKind) -> ConstEvalError {
    let error = module_err(source);
    assert_eq!(
        error.kind, kind,
        "source {:?}: unexpected error {:?} ({})",
        source, error.kind, error.message
    );
    error
}

fn ai(value: i64) -> ConstValue {
    ConstValue::abstract_int(value)
}

fn af(value: f64) -> ConstValue {
    ConstValue::abstract_float(value)
}

fn i32v(value: i32) -> ConstValue {
    ConstValue::i32(value)
}

fn u32v(value: u32) -> ConstValue {
    ConstValue::u32(value)
}

fn i64v(value: i64) -> ConstValue {
    ConstValue::i64(value)
}

fn u64v(value: u64) -> ConstValue {
    ConstValue::u64(value)
}

fn f32v(value: f32) -> ConstValue {
    ConstValue::f32(value)
}

fn f64v(value: f64) -> ConstValue {
    ConstValue::f64(value)
}

fn boolv(value: bool) -> ConstValue {
    ConstValue::bool(value)
}

fn ai_vec(values: &[i64]) -> ConstValue {
    let mut out: Vec<ScalarValue> = Vec::new();
    let mut i = 0;
    while i < values.len() {
        out.push(ScalarValue::AbstractInt(values[i]));
        i += 1;
    }
    ConstValue::Vector(out)
}

fn i32_vec(values: &[i32]) -> ConstValue {
    let mut out: Vec<ScalarValue> = Vec::new();
    let mut i = 0;
    while i < values.len() {
        out.push(ScalarValue::I32(values[i]));
        i += 1;
    }
    ConstValue::Vector(out)
}

fn u32_vec(values: &[u32]) -> ConstValue {
    let mut out: Vec<ScalarValue> = Vec::new();
    let mut i = 0;
    while i < values.len() {
        out.push(ScalarValue::U32(values[i]));
        i += 1;
    }
    ConstValue::Vector(out)
}

fn f32_vec(values: &[f32]) -> ConstValue {
    let mut out: Vec<ScalarValue> = Vec::new();
    let mut i = 0;
    while i < values.len() {
        out.push(ScalarValue::F32(values[i]));
        i += 1;
    }
    ConstValue::Vector(out)
}

fn af_vec(values: &[f64]) -> ConstValue {
    let mut out: Vec<ScalarValue> = Vec::new();
    let mut i = 0;
    while i < values.len() {
        out.push(ScalarValue::AbstractFloat(values[i]));
        i += 1;
    }
    ConstValue::Vector(out)
}

fn bool_vec(values: &[bool]) -> ConstValue {
    let mut out: Vec<ScalarValue> = Vec::new();
    let mut i = 0;
    while i < values.len() {
        out.push(ScalarValue::Bool(values[i]));
        i += 1;
    }
    ConstValue::Vector(out)
}

fn f16_scalar(value: f32) -> ScalarValue {
    ScalarValue::F16(F16::from_f32(value))
}

// ---------------------------------------------------------------------------
// Value model, literals and the environment
// ---------------------------------------------------------------------------

#[test]
fn integer_literal_values_keep_their_literal_type() {
    assert_eq!(eval("42"), ai(42));
    assert_eq!(eval("-42"), ai(-42));
    assert_eq!(eval("0x2a"), ai(42));
    assert_eq!(eval("0XFF"), ai(255));
    assert_eq!(eval("0x7fffffffffffffff"), ai(i64::MAX));
    assert_eq!(eval("7i"), i32v(7));
    assert_eq!(eval("-7i"), i32v(-7));
    assert_eq!(eval("7u"), u32v(7));
    assert_eq!(eval("0xFFFFFFFFu"), u32v(u32::MAX));
    assert_eq!(eval("7li"), i64v(7));
    assert_eq!(eval("7lu"), u64v(7));
    assert_eq!(eval("0xFFFFFFFFFFFFFFFFlu"), u64v(u64::MAX));
}

#[test]
fn float_literal_values_keep_their_literal_type() {
    assert_eq!(eval("1.5"), af(1.5));
    assert_eq!(eval("1e3"), af(1000.0));
    assert_eq!(eval(".5"), af(0.5));
    assert_eq!(eval("0x1.8p1"), af(3.0));
    assert_eq!(eval("1.5f"), f32v(1.5));
    assert_eq!(eval("1.5h"), ConstValue::f16(F16::from_f32(1.5)));
    assert_eq!(eval("1.5lf"), f64v(1.5));
    assert_eq!(eval("10f"), f32v(10.0));
    assert_eq!(eval("10lf"), f64v(10.0));
    assert_eq!(eval("625e-4h"), ConstValue::f16(F16::from_f32(0.0625)));
}

#[test]
fn boolean_literals_and_literal_types() {
    assert_eq!(eval("true"), boolv(true));
    assert_eq!(eval("false"), boolv(false));

    assert_eq!(eval("42").ty(), ConstType::Scalar(ConstScalar::AbstractInt));
    assert_eq!(eval("42").ty(), ConstType::scalar(ConstScalar::AbstractInt));
    assert_eq!(eval("1.5").ty(), ConstType::Scalar(ConstScalar::AbstractFloat));
    assert_eq!(eval("7i").ty(), ConstType::Scalar(ConstScalar::I32));
    assert_eq!(eval("7u").ty(), ConstType::Scalar(ConstScalar::U32));
    assert_eq!(eval("7li").ty(), ConstType::Scalar(ConstScalar::I64));
    assert_eq!(eval("7lu").ty(), ConstType::Scalar(ConstScalar::U64));
    assert_eq!(eval("1.5h").ty(), ConstType::Scalar(ConstScalar::F16));
    assert_eq!(eval("1.5f").ty(), ConstType::Scalar(ConstScalar::F32));
    assert_eq!(eval("1.5lf").ty(), ConstType::Scalar(ConstScalar::F64));
    assert_eq!(eval("true").ty(), ConstType::Scalar(ConstScalar::Bool));
    assert_eq!(eval("true").type_name(), "bool");
    assert_eq!(eval("1.5f").type_name(), "f32");
    assert_eq!(eval("vec3(1, 2, 3)").type_name(), "vec3<abstract-int>");
    assert_eq!(eval("vec2<f32>(1.0, 2.0)").type_name(), "vec2<f32>");
}

#[test]
fn number_to_const_value_maps_every_number_variant() {
    assert_eq!(
        ConstValue::from_number(Number::AbstractInt(1)),
        ai(1)
    );
    assert_eq!(ConstValue::from_number(Number::AbstractFloat(2.5)), af(2.5));
    assert_eq!(ConstValue::from_number(Number::I32(-3)), i32v(-3));
    assert_eq!(ConstValue::from_number(Number::U32(3)), u32v(3));
    assert_eq!(ConstValue::from_number(Number::I64(-4)), i64v(-4));
    assert_eq!(ConstValue::from_number(Number::U64(4)), u64v(4));
    assert_eq!(
        ConstValue::from_number(Number::F16(F16::from_f32(0.5))),
        ConstValue::f16(F16::from_f32(0.5))
    );
    assert_eq!(ConstValue::from_number(Number::F32(0.5)), f32v(0.5));
    assert_eq!(ConstValue::from_number(Number::F64(0.5)), f64v(0.5));
}

#[test]
fn scalar_value_accessors_are_type_strict() {
    assert_eq!(ScalarValue::AbstractInt(5).scalar(), ConstScalar::AbstractInt);
    assert_eq!(ScalarValue::AbstractInt(5).type_name(), "abstract-int");
    assert_eq!(ScalarValue::F32(1.0).type_name(), "f32");
    assert!(ScalarValue::AbstractInt(5).is_abstract());
    assert!(ScalarValue::AbstractInt(5).is_numeric());
    assert!(!ScalarValue::Bool(true).is_numeric());
    assert_eq!(ScalarValue::I32(-2).as_i32(), Some(-2));
    assert_eq!(ScalarValue::I32(-2).as_i64(), None);
    assert_eq!(ScalarValue::U32(2).as_u32(), Some(2));
    assert_eq!(ScalarValue::I64(-3).as_i64(), Some(-3));
    assert_eq!(ScalarValue::U64(3).as_u64(), Some(3));
    assert_eq!(ScalarValue::F32(1.25).as_f32(), Some(1.25));
    assert_eq!(ScalarValue::F64(2.5).as_f64(), Some(2.5));
    assert_eq!(ScalarValue::AbstractInt(9).as_abstract_int(), Some(9));
    assert_eq!(ScalarValue::AbstractFloat(0.5).as_abstract_float(), Some(0.5));
    assert_eq!(ScalarValue::Bool(true).as_bool(), Some(true));
    assert_eq!(
        ScalarValue::F16(F16::from_f32(1.5)).as_f16(),
        Some(F16::from_f32(1.5))
    );
    assert_eq!(ScalarValue::Bool(true).as_i32(), None);
    assert_eq!(ScalarValue::F32(1.0).as_u32(), None);
}

#[test]
fn const_value_constructors_and_accessors() {
    let v2 = ConstValue::vector2(ScalarValue::I32(1), ScalarValue::I32(2));
    let v3 = ConstValue::vector3(
        ScalarValue::F32(1.0),
        ScalarValue::F32(2.0),
        ScalarValue::F32(3.0),
    );
    let v4 = ConstValue::vector4(
        ScalarValue::U32(1),
        ScalarValue::U32(2),
        ScalarValue::U32(3),
        ScalarValue::U32(4),
    );
    assert_eq!(v2.component_count(), 2);
    assert_eq!(v3.component_count(), 3);
    assert_eq!(v4.component_count(), 4);
    assert!(v2.is_vector());
    assert!(!v2.is_scalar());
    assert_eq!(v2.as_scalar(), None);
    assert_eq!(v2.as_vector().unwrap().len(), 2);
    assert_eq!(
        v3.ty(),
        ConstType::Vector {
            size: 3,
            element: ConstScalar::F32
        }
    );
    assert_eq!(v3.ty(), ConstType::vector(3, ConstScalar::F32));
    assert_eq!(v3.ty().element_type(), ConstScalar::F32);
    assert_eq!(v3.ty().component_count(), 3);
    assert_eq!(v3.type_name(), "vec3<f32>");
    assert_eq!(
        ConstValue::vector(vec![ScalarValue::Bool(true), ScalarValue::Bool(false)]),
        bool_vec(&[true, false])
    );

    let scalar = i32v(7);
    assert!(scalar.is_scalar());
    assert!(!scalar.is_vector());
    assert_eq!(scalar.component_count(), 1);
    assert_eq!(scalar.as_scalar(), Some(ScalarValue::I32(7)));
    assert_eq!(scalar.as_vector(), None);
    assert_eq!(scalar.as_i32(), Some(7));
    assert_eq!(scalar.as_u32(), None);
    assert_eq!(scalar.as_bool(), None);
    assert_eq!(i32v(7).ty(), ConstType::scalar(ConstScalar::I32));
    assert_eq!(f64v(1.0).as_f64(), Some(1.0));
    assert_eq!(u64v(1).as_u64(), Some(1));
    assert_eq!(i64v(1).as_i64(), Some(1));
    assert_eq!(f32v(1.0).as_f32(), Some(1.0));
    assert_eq!(ai(1).as_abstract_int(), Some(1));
    assert_eq!(af(1.0).as_abstract_float(), Some(1.0));
    assert_eq!(boolv(true).as_bool(), Some(true));
    assert!(ConstValue::vector(vec![]).as_vector().is_some());
}

#[test]
fn const_scalar_and_type_names_and_properties() {
    assert_eq!(ConstScalar::AbstractInt.name(), "abstract-int");
    assert_eq!(ConstScalar::AbstractFloat.name(), "abstract-float");
    assert_eq!(ConstScalar::Bool.name(), "bool");
    assert_eq!(ConstScalar::I32.name(), "i32");
    assert_eq!(ConstScalar::U32.name(), "u32");
    assert_eq!(ConstScalar::I64.name(), "i64");
    assert_eq!(ConstScalar::U64.name(), "u64");
    assert_eq!(ConstScalar::F16.name(), "f16");
    assert_eq!(ConstScalar::F32.name(), "f32");
    assert_eq!(ConstScalar::F64.name(), "f64");

    assert!(ConstScalar::AbstractInt.is_integer());
    assert!(ConstScalar::AbstractInt.is_signed_integer());
    assert!(!ConstScalar::AbstractInt.is_float());
    assert!(ConstScalar::AbstractFloat.is_float());
    assert!(ConstScalar::AbstractFloat.is_numeric());
    assert!(ConstScalar::F16.is_float());
    assert!(ConstScalar::U32.is_unsigned_integer());
    assert!(!ConstScalar::U32.is_signed_integer());
    assert!(ConstScalar::Bool.is_bool());
    assert!(!ConstScalar::Bool.is_numeric());
    assert_eq!(ConstScalar::F16.bit_width(), Some(16));
    assert_eq!(ConstScalar::I32.bit_width(), Some(32));
    assert_eq!(ConstScalar::AbstractInt.bit_width(), Some(64));
    assert_eq!(ConstScalar::AbstractFloat.bit_width(), Some(64));
    assert_eq!(ConstScalar::Bool.bit_width(), None);
    assert_eq!(ConstScalar::F32.to_scalar(), Some(wgpu_rattle::wgsl_parser::Scalar::F32));
    assert_eq!(ConstScalar::from_scalar(wgpu_rattle::wgsl_parser::Scalar::U64), ConstScalar::U64);
    assert_eq!(ConstScalar::AbstractInt.to_scalar(), None);

    assert_eq!(ConstType::Scalar(ConstScalar::U32).name(), "u32");
    assert_eq!(
        ConstType::Vector {
            size: 4,
            element: ConstScalar::AbstractFloat
        }
        .name(),
        "vec4<abstract-float>"
    );
    assert!(ConstType::Scalar(ConstScalar::I32).is_scalar());
    assert!(!ConstType::Scalar(ConstScalar::I32).is_vector());
    assert!(ConstType::vector(2, ConstScalar::Bool).is_vector());
    assert_eq!(ConstType::scalar(ConstScalar::I32).component_count(), 1);
}

#[test]
fn const_env_insert_replace_lookup_and_aliases() {
    let mut env = ConstEnv::new();
    assert!(env.is_empty());
    assert_eq!(env.len(), 0);
    assert_eq!(env.get("N"), None);
    assert_eq!(env.insert("N", i32v(1)), None);
    assert_eq!(env.insert("N", i32v(2)), Some(i32v(1)));
    assert_eq!(env.insert("M", u32v(3)), None);
    assert_eq!(env.get("N"), Some(&i32v(2)));
    assert!(env.contains("N"));
    assert!(!env.contains("missing"));
    assert_eq!(env.len(), 2);
    assert_eq!(env.names(), vec!["N", "M"]);
    assert_eq!(env.get_alias("V"), None);

    assert_eq!(env.insert_alias("V", ConstType::vector(3, ConstScalar::F32)), None);
    assert_eq!(
        env.insert_alias("V", ConstType::scalar(ConstScalar::I32)),
        Some(ConstType::vector(3, ConstScalar::F32))
    );
    assert_eq!(env.get_alias("V"), Some(ConstType::scalar(ConstScalar::I32)));
    assert_eq!(env.alias_names(), vec!["V"]);

    let built = ConstEnv::new()
        .with("A", ai(10))
        .with("B", ai(20))
        .with_alias("F", ConstType::scalar(ConstScalar::F32));
    assert_eq!(built.len(), 2);
    assert_eq!(built.get("A"), Some(&ai(10)));
    assert_eq!(built.get("B"), Some(&ai(20)));
    assert_eq!(built.get_alias("F"), Some(ConstType::scalar(ConstScalar::F32)));
    assert!(ConstEnv::new().is_empty());
}

#[test]
fn evaluate_expr_uses_identifiers_and_aliases_from_env() {
    let env = ConstEnv::new()
        .with("N", u32v(7))
        .with("SCALE", f32v(0.5))
        .with("V", i32_vec(&[3, 4]))
        .with_alias("I", ConstType::scalar(ConstScalar::I32))
        .with_alias("V3", ConstType::vector(3, ConstScalar::F32));
    assert_eq!(eval_with("N * 3u", &env), u32v(21));
    assert_eq!(eval_with("SCALE * 4.0f", &env), f32v(2.0));
    assert_eq!(eval_with("V.x + V.y", &env), i32v(7));
    assert_eq!(eval_with("V[1]", &env), i32v(4));
    assert_eq!(eval_with("I(2.9)", &env), i32v(2));
    assert_eq!(
        eval_with("V3(1.0, 2.0, 3.0)", &env),
        f32_vec(&[1.0, 2.0, 3.0])
    );
    assert_eq!(
        eval_with("vec3<I>(1.0, 2.0, 3.0)", &env),
        i32_vec(&[1, 2, 3])
    );
}

#[test]
fn whitespace_parentheses_and_nested_expressions() {
    assert_eq!(eval("  (  ( 1 ) + ( 2 ) )  "), ai(3));
    assert_eq!(eval("(((1)))"), ai(1));
    assert_eq!(eval("1+2*3-4/2"), ai(5));
    assert_eq!(eval("((1 + 2) * (3 + 4))"), ai(21));
}

// ---------------------------------------------------------------------------
// Precedence and unary operators
// ---------------------------------------------------------------------------

#[test]
fn arithmetic_precedence_and_associativity() {
    assert_eq!(eval("1 + 2 * 3"), ai(7));
    assert_eq!(eval("(1 + 2) * 3"), ai(9));
    assert_eq!(eval("2 * 3 + 4 * 5"), ai(26));
    assert_eq!(eval("10 - 3 - 2"), ai(5));
    assert_eq!(eval("10 - (3 - 2)"), ai(9));
    assert_eq!(eval("24 / 3 / 2"), ai(4));
    assert_eq!(eval("24 / (3 / 2)"), ai(24));
    assert_eq!(eval("7 % 4 % 2"), ai(1));
    assert_eq!(eval("-2 * 3"), ai(-6));
    assert_eq!(eval("2 * -3"), ai(-6));
    assert_eq!(eval("-(-2)"), ai(2));
    assert_eq!(eval("-2 + 3"), ai(1));
    assert_eq!(eval("1 + -2 * 3"), ai(-5));
}

#[test]
fn shift_and_bitwise_precedence() {
    // WGSL: additive binds tighter than shift, shift tighter than relational.
    assert_eq!(eval("1 << 2 + 1"), ai(8));
    assert_eq!(eval("(1 << 2) + 1"), ai(5));
    assert_eq!(eval("16 >> 1 + 1"), ai(4));
    assert_eq!(eval("2 + 2 << 1"), ai(8));

    // & binds tighter than ^, which binds tighter than |.
    assert_eq!(eval("3 & 1 | 4"), ai(5));
    assert_eq!(eval("3 ^ 1 & 1"), ai(2));
    assert_eq!(eval("1 | 2 ^ 3 & 1"), ai(3));
    assert_eq!(eval("(1 | 2) ^ (3 & 1)"), ai(2));

    // Relational binds tighter than bitwise.
    assert_eq!(eval("1 < 2 & true"), boolv(true));
    assert_eq!(eval("(1 < 2) == true"), boolv(true));
    assert_eq!(eval("(2 == 2) & (3 != 4)"), boolv(true));
}

#[test]
fn logical_precedence_and_short_circuit() {
    assert_eq!(eval("false || true && false"), boolv(false));
    assert_eq!(eval("true || false && false"), boolv(true));
    assert_eq!(eval("(false || true) && false"), boolv(false));
    assert_eq!(eval("1 < 2 && 2 < 3"), boolv(true));
    assert_eq!(eval("1 < 2 || 2 > 3"), boolv(true));
    assert_eq!(eval("!(1 < 2)"), boolv(false));
    assert_eq!(eval("!false && true"), boolv(true));
    assert_eq!(eval("!true || !false"), boolv(true));

    // `&&` / `||` short-circuit: the right side is not evaluated when the left
    // side decides the result.
    assert_eq!(eval("false && (1 / 0 == 0)"), boolv(false));
    assert_eq!(eval("true || (1 / 0 == 0)"), boolv(true));
    assert_eq!(
        eval_err("true && (1 / 0 == 0)").kind,
        ConstEvalErrorKind::DivisionByZero
    );
    assert_eq!(
        eval_err("false || (1 / 0 == 0)").kind,
        ConstEvalErrorKind::DivisionByZero
    );
    assert_eq!(
        expect_err("1 && true", ConstEvalErrorKind::TypeMismatch).span.text("1 && true"),
        "1"
    );
    expect_err("true && 1", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(true, true) && true", ConstEvalErrorKind::TypeMismatch);
    expect_err("true && 1", ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn unary_negate_not_and_bitnot() {
    assert_eq!(eval("-5"), ai(-5));
    assert_eq!(eval("-5i"), i32v(-5));
    assert_eq!(eval("-5.5f"), f32v(-5.5));
    assert_eq!(eval("-5.5"), af(-5.5));
    assert_eq!(eval("-5.5lf"), f64v(-5.5));
    assert_eq!(eval("-1.5h"), ConstValue::f16(F16::from_f32(-1.5)));
    assert_eq!(eval("!true"), boolv(false));
    assert_eq!(eval("!false"), boolv(true));
    assert_eq!(eval("!!true"), boolv(true));
    assert_eq!(eval("~0u"), u32v(u32::MAX));
    assert_eq!(eval("~0i"), i32v(-1));
    assert_eq!(eval("~0"), ai(-1));
    assert_eq!(eval("~0lu"), u64v(u64::MAX));
    assert_eq!(eval("~0li"), i64v(-1));
    assert_eq!(eval("~0x0f0fu"), u32v(!0x0f0fu32));

    assert_eq!(eval("-vec2(1, 2)"), ai_vec(&[-1, -2]));
    assert_eq!(eval("!vec3(true, false, true)"), bool_vec(&[false, true, false]));
    assert_eq!(eval("~vec2(0u, 1u)"), u32_vec(&[u32::MAX, u32::MAX - 1]));
    assert_eq!(eval("-vec2<f32>(1.5, 2.5)"), f32_vec(&[-1.5, -2.5]));
}

#[test]
fn unary_operator_type_errors() {
    expect_err("-1u", ConstEvalErrorKind::TypeMismatch);
    expect_err("-1lu", ConstEvalErrorKind::TypeMismatch);
    expect_err("-true", ConstEvalErrorKind::TypeMismatch);
    expect_err("!1", ConstEvalErrorKind::TypeMismatch);
    expect_err("!1i", ConstEvalErrorKind::TypeMismatch);
    expect_err("!vec2(1, 2)", ConstEvalErrorKind::TypeMismatch);
    expect_err("~1.0f", ConstEvalErrorKind::TypeMismatch);
    expect_err("~true", ConstEvalErrorKind::TypeMismatch);
    expect_err("~vec2(true, false)", ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn negation_of_minimum_signed_values_overflows() {
    let env = ConstEnv::new()
        .with("I32_MIN", i32v(i32::MIN))
        .with("I64_MIN", i64v(i64::MIN));
    expect_err_with("-I32_MIN", &env, ConstEvalErrorKind::Overflow);
    expect_err_with("-I64_MIN", &env, ConstEvalErrorKind::Overflow);
    expect_err("-( -2147483647i - 1i )", ConstEvalErrorKind::Overflow);
    assert_eq!(eval("-9223372036854775807li - 1li"), i64v(i64::MIN));
}

#[test]
fn pointer_unary_operators_are_non_constant() {
    let env = ConstEnv::new().with("X", i32v(1));
    let deref = expect_err_with("*X", &env, ConstEvalErrorKind::NonConstExpression);
    assert_eq!(deref.span.text("*X"), "*X");
    let addr = expect_err_with("&X", &env, ConstEvalErrorKind::NonConstExpression);
    assert_eq!(addr.span.text("&X"), "&X");
}

// ---------------------------------------------------------------------------
// Comparison and bitwise / boolean operators
// ---------------------------------------------------------------------------

#[test]
fn scalar_comparison_operators() {
    assert_eq!(eval("1 < 2"), boolv(true));
    assert_eq!(eval("2 < 1"), boolv(false));
    assert_eq!(eval("2 > 1"), boolv(true));
    assert_eq!(eval("2 <= 2"), boolv(true));
    assert_eq!(eval("2 >= 3"), boolv(false));
    assert_eq!(eval("3 == 3"), boolv(true));
    assert_eq!(eval("3 != 3"), boolv(false));
    assert_eq!(eval("3 != 4"), boolv(true));
    assert_eq!(eval("3 == 4"), boolv(false));

    assert_eq!(eval("4294967295u > 0u"), boolv(true));
    assert_eq!(eval("0u < 4294967295u"), boolv(true));
    assert_eq!(eval("-1i < 1i"), boolv(true));
    assert_eq!(eval("0u <= 0u"), boolv(true));
    assert_eq!(eval("0xFFFFFFFFFFFFFFFFlu > 0lu"), boolv(true));
    assert_eq!(eval("1.5f < 2.5f"), boolv(true));
    assert_eq!(eval("1.5f >= 1.5f"), boolv(true));
    assert_eq!(eval("-2.5 < -1.5"), boolv(true));
    assert_eq!(eval("true == true"), boolv(true));
    assert_eq!(eval("true != false"), boolv(true));
}

#[test]
fn comparison_needs_common_operand_types() {
    expect_err("1i < 2u", ConstEvalErrorKind::TypeMismatch);
    expect_err("1u < 2i", ConstEvalErrorKind::TypeMismatch);
    expect_err("1i < 2.0f", ConstEvalErrorKind::TypeMismatch);
    expect_err("1u == 2.0", ConstEvalErrorKind::TypeMismatch);
    expect_err("1.0f == 1.0lf", ConstEvalErrorKind::TypeMismatch);
    expect_err("true < false", ConstEvalErrorKind::TypeMismatch);
    expect_err("true == 1", ConstEvalErrorKind::TypeMismatch);
    expect_err("1 == true", ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn vector_comparison_operators_are_component_wise() {
    assert_eq!(
        eval("vec3(1, 2, 3) < vec3(3, 2, 1)"),
        bool_vec(&[true, false, false])
    );
    assert_eq!(
        eval("vec2(1, 2) <= vec2(1, 3)"),
        bool_vec(&[true, true])
    );
    assert_eq!(
        eval("vec2(1, 2) > vec2(0, 2)"),
        bool_vec(&[true, false])
    );
    assert_eq!(
        eval("vec2(1, 2) == vec2(1, 2)"),
        bool_vec(&[true, true])
    );
    assert_eq!(
        eval("vec2(1, 2) != vec2(1, 3)"),
        bool_vec(&[false, true])
    );
    assert_eq!(
        eval("vec2(true, false) == vec2(true, false)"),
        bool_vec(&[true, true])
    );
    assert_eq!(
        eval("vec2(true, false) != vec2(true, true)"),
        bool_vec(&[false, true])
    );
    assert_eq!(
        eval("vec2<f32>(1.0, 2.0) < vec2(2.0, 2.0)"),
        bool_vec(&[true, false])
    );

    expect_err("vec2(1, 2) < 2", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(1, 2) < vec3(1, 2, 3)", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(1i, 2i) < vec2(1u, 2u)", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(true, false) < vec2(true, true)", ConstEvalErrorKind::TypeMismatch);
    assert_eq!(eval("vec2(1, 2) == vec2(1u, 2u)"), bool_vec(&[true, true]));
}

#[test]
fn boolean_bitwise_and_or_are_logical_but_xor_is_integer_only() {
    assert_eq!(eval("true & false"), boolv(false));
    assert_eq!(eval("true & true"), boolv(true));
    assert_eq!(eval("true | false"), boolv(true));
    assert_eq!(eval("false | false"), boolv(false));
    assert_eq!(
        eval("vec2(true, false) & vec2(true, true)"),
        bool_vec(&[true, false])
    );
    assert_eq!(
        eval("vec2(true, false) | vec2(false, false)"),
        bool_vec(&[true, false])
    );
    assert_eq!(
        eval("vec3(true, true, false) & vec3(true, false, true)"),
        bool_vec(&[true, false, false])
    );
    assert_eq!(
        eval("vec3(true, false, false) | vec3(false, false, true)"),
        bool_vec(&[true, false, true])
    );

    // WGSL: `^` is an integer-only bitwise operator; `&` and `|` are the only
    // bitwise operators that also accept bool / vecN<bool>.
    for source in [
        "true ^ false",
        "true ^ true",
        "false ^ true",
        "vec2(true, false) ^ vec2(true, true)",
        "vec3(true, true, false) ^ vec3(true, false, false)",
    ] {
        expect_err(source, ConstEvalErrorKind::TypeMismatch);
    }

    // `&` and `|` do not short-circuit (they are component-wise).
    assert_eq!(
        expect_err("false & (1 / 0 == 0)", ConstEvalErrorKind::DivisionByZero).kind,
        ConstEvalErrorKind::DivisionByZero
    );
    assert_eq!(
        expect_err("true | (1 / 0 == 0)", ConstEvalErrorKind::DivisionByZero).kind,
        ConstEvalErrorKind::DivisionByZero
    );
    expect_err("1u & true", ConstEvalErrorKind::TypeMismatch);
    expect_err("true | 1u", ConstEvalErrorKind::TypeMismatch);
    expect_err("1.0f & 1.0f", ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn integer_bitwise_operators() {
    assert_eq!(eval("0xf0u & 0x3cu"), u32v(0x30));
    assert_eq!(eval("0xf0u | 0x0fu"), u32v(0xff));
    assert_eq!(eval("0xffu ^ 0x0fu"), u32v(0xf0));
    assert_eq!(eval("-1i & 0xffi"), i32v(0xff));
    assert_eq!(eval("-1i | 0i"), i32v(-1));
    assert_eq!(eval("0x0f0f0f0fu & 0x00ff00ffu"), u32v(0x000f000f));
    assert_eq!(eval("0xfffffffffffffffflu ^ 0xfffffffffffffffflu"), u64v(0));
    assert_eq!(
        eval("vec2(0xf0u, 0x0fu) & vec2(0x3cu, 0xffu)"),
        u32_vec(&[0x30, 0x0f])
    );
    assert_eq!(eval("vec2(0x0fu, 0xf0u) | vec2(0xf0u, 0x0fu)"), u32_vec(&[0xff, 0xff]));

    expect_err("1.0f & 1", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(1u, 2u) & vec3(1u, 2u, 3u)", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(1u, 2u) & 1u", ConstEvalErrorKind::TypeMismatch);
}

// ---------------------------------------------------------------------------
// Integer boundaries
// ---------------------------------------------------------------------------

#[test]
fn i32_checked_arithmetic_boundaries() {
    assert_eq!(eval("2147483647i + 0i"), i32v(i32::MAX));
    assert_eq!(eval("2147483647i * 1i"), i32v(i32::MAX));
    assert_eq!(eval("(-2147483647i - 1i) + 0i"), i32v(i32::MIN));
    assert_eq!(eval("-2147483647i - 1i"), i32v(i32::MIN));
    assert_eq!(eval("2147483647i - 1i"), i32v(2147483646));

    for source in [
        "2147483647i + 1i",
        "-2147483647i - 2i",
        "2147483647i * 2i",
        "(-2147483647i - 1i) - 1i",
        "(-2147483647i - 1i) * -1i",
        "100000i * 100000i",
    ] {
        let error = expect_err(source, ConstEvalErrorKind::Overflow);
        assert!(
            error.message.contains("overflow"),
            "source {:?}: {}",
            source,
            error.message
        );
    }

    assert_eq!(eval("2147483647 + 0i"), i32v(i32::MAX));
    assert_eq!(eval("2147483647 + 1"), ai(2147483648));
    expect_err("2147483647 + 1i", ConstEvalErrorKind::Overflow);
    expect_err("2147483648 + 1i", ConstEvalErrorKind::NotRepresentable);
}

#[test]
fn u32_checked_arithmetic_boundaries() {
    assert_eq!(eval("4294967295u + 0u"), u32v(u32::MAX));
    assert_eq!(eval("4294967294u + 1u"), u32v(u32::MAX));
    assert_eq!(eval("65535u * 65535u"), u32v(4294836225));
    assert_eq!(eval("0u - 0u"), u32v(0));
    assert_eq!(eval("1u - 1u"), u32v(0));

    for source in [
        "4294967295u + 1u",
        "0u - 1u",
        "1u - 2u",
        "4294967295u * 2u",
        "65536u * 65536u",
    ] {
        expect_err(source, ConstEvalErrorKind::Overflow);
    }
}

#[test]
fn i64_and_u64_checked_arithmetic_boundaries() {
    assert_eq!(eval("9223372036854775807li + 0li"), i64v(i64::MAX));
    assert_eq!(eval("9223372036854775806li + 1li"), i64v(i64::MAX));
    assert_eq!(eval("9223372036854775807li - 1li"), i64v(i64::MAX - 1));
    assert_eq!(eval("-9223372036854775807li - 1li"), i64v(i64::MIN));
    assert_eq!(eval("18446744073709551615lu + 0lu"), u64v(u64::MAX));
    assert_eq!(eval("18446744073709551614lu + 1lu"), u64v(u64::MAX));
    assert_eq!(eval("18446744073709551615lu - 1lu"), u64v(u64::MAX - 1));

    expect_err("9223372036854775807li + 1li", ConstEvalErrorKind::Overflow);
    expect_err("-9223372036854775807li - 2li", ConstEvalErrorKind::Overflow);
    expect_err("9223372036854775807li * 2li", ConstEvalErrorKind::Overflow);
    expect_err("18446744073709551615lu + 1lu", ConstEvalErrorKind::Overflow);
    expect_err("0lu - 1lu", ConstEvalErrorKind::Overflow);
    expect_err("18446744073709551615lu * 2lu", ConstEvalErrorKind::Overflow);
}

#[test]
fn abstract_int_arithmetic_is_i64_checked() {
    assert_eq!(eval("9223372036854775807 + 0"), ai(i64::MAX));
    assert_eq!(eval("-9223372036854775807 - 1"), ai(i64::MIN));
    assert_eq!(eval("-4611686018427387904 * 2"), ai(i64::MIN));
    expect_err("9223372036854775807 + 1", ConstEvalErrorKind::Overflow);
    expect_err("(-9223372036854775807 - 1) - 1", ConstEvalErrorKind::Overflow);
    expect_err("9223372036854775807 * 2", ConstEvalErrorKind::Overflow);
}

#[test]
fn integer_division_and_remainder_truncate_toward_zero() {
    assert_eq!(eval("7i / 2i"), i32v(3));
    assert_eq!(eval("-7i / 2i"), i32v(-3));
    assert_eq!(eval("7i / -2i"), i32v(-3));
    assert_eq!(eval("-7i / -2i"), i32v(3));
    assert_eq!(eval("7i % 3i"), i32v(1));
    assert_eq!(eval("-7i % 3i"), i32v(-1));
    assert_eq!(eval("7i % -3i"), i32v(1));
    assert_eq!(eval("-7i % -3i"), i32v(-1));
    assert_eq!(eval("7 / 2"), ai(3));
    assert_eq!(eval("-7 / 2"), ai(-3));
    assert_eq!(eval("7u / 2u"), u32v(3));
    assert_eq!(eval("7u % 2u"), u32v(1));
    assert_eq!(eval("7li / 2li"), i64v(3));
    assert_eq!(eval("7lu % 4lu"), u64v(3));
    assert_eq!(eval("6i / 3i"), i32v(2));
    assert_eq!(eval("1i % 5i"), i32v(1));
}

#[test]
fn division_and_remainder_by_zero_are_errors() {
    for source in [
        "1i / 0i",
        "1u / 0u",
        "1li / 0li",
        "1lu / 0lu",
        "1 / 0",
        "1u / 0",
        "1i % 0i",
        "1u % 0u",
        "1li % 0li",
        "1lu % 0lu",
        "1 % 0",
        "1u % 0",
    ] {
        let error = expect_err(source, ConstEvalErrorKind::DivisionByZero);
        assert!(
            error.message.contains("zero"),
            "source {:?}: {}",
            source,
            error.message
        );
    }
}

#[test]
fn division_overflow_min_divided_by_negative_one() {
    expect_err(
        "(-2147483647i - 1i) / -1i",
        ConstEvalErrorKind::Overflow,
    );
    expect_err(
        "(-2147483647i - 1i) % -1i",
        ConstEvalErrorKind::Overflow,
    );
    expect_err(
        "(-9223372036854775807li - 1li) / -1li",
        ConstEvalErrorKind::Overflow,
    );
    assert_eq!(eval("(-2147483647i - 1i) / 1i"), i32v(i32::MIN));
    assert_eq!(eval("(-2147483647i - 1i) / 2i"), i32v(-1073741824));
}

#[test]
fn left_shift_wraps_bits_and_saturates_shift_count() {
    assert_eq!(eval("1u << 0u"), u32v(1));
    assert_eq!(eval("1u << 31u"), u32v(0x80000000));
    assert_eq!(eval("1u << 32u"), u32v(0));
    assert_eq!(eval("1u << 100u"), u32v(0));
    assert_eq!(eval("3u << 31u"), u32v(0x80000000));
    assert_eq!(eval("1i << 31u"), i32v(i32::MIN));
    assert_eq!(eval("1i << 32u"), i32v(0));
    assert_eq!(eval("2i << 30"), i32v(i32::MIN));
    assert_eq!(eval("1li << 63u"), i64v(i64::MIN));
    assert_eq!(eval("1li << 64u"), i64v(0));
    assert_eq!(eval("1lu << 63u"), u64v(0x8000000000000000));
    assert_eq!(eval("1lu << 64u"), u64v(0));
    assert_eq!(eval("1 << 63"), ai(i64::MIN));
    assert_eq!(eval("1 << 64"), ai(0));
    assert_eq!(eval("1 << 100"), ai(0));
}

#[test]
fn right_shift_is_arithmetic_for_signed_and_logical_for_unsigned() {
    assert_eq!(eval("-8i >> 1u"), i32v(-4));
    assert_eq!(eval("-1i >> 31u"), i32v(-1));
    assert_eq!(eval("-1i >> 32u"), i32v(-1));
    assert_eq!(eval("-1i >> 100u"), i32v(-1));
    assert_eq!(eval("8i >> 32u"), i32v(0));
    assert_eq!(eval("8i >> 2u"), i32v(2));
    assert_eq!(eval("0x80000000u >> 31u"), u32v(1));
    assert_eq!(eval("0x80000000u >> 32u"), u32v(0));
    assert_eq!(eval("0xffffffffu >> 4u"), u32v(0x0fffffff));
    assert_eq!(eval("0x8000000000000000lu >> 63u"), u64v(1));
    assert_eq!(eval("-5 >> 1"), ai(-3));
    assert_eq!(eval("-1 >> 100"), ai(-1));
    assert_eq!(eval("8 >> 100"), ai(0));
    assert_eq!(
        eval("(-9223372036854775807li - 1li) >> 63u"),
        i64v(-1)
    );
    assert_eq!(
        eval("(-9223372036854775807li - 1li) >> 63"),
        i64v(-1)
    );
}

#[test]
fn shift_amount_must_be_u32_or_abstract_int() {
    // A u32 shift amount is accepted for any integer left operand.
    assert_eq!(eval("1u << 2u"), u32v(4));
    assert_eq!(eval("8i >> 1u"), i32v(4));
    assert_eq!(eval("1li << 2u"), i64v(4));
    assert_eq!(eval("1 << 1u"), ai(2));
    assert_eq!(eval("1lu << 1u"), u64v(2));
    // An abstract-int shift amount is accepted too (and may be a vector).
    assert_eq!(eval("16u >> 2"), u32v(4));
    assert_eq!(eval("1u << 2"), u32v(4));
    assert_eq!(eval("vec2(1u, 2u) << vec2(1u, 1u)"), u32_vec(&[2, 4]));
    assert_eq!(eval("vec2(8u, 16u) >> vec2(1u, 2u)"), u32_vec(&[4, 4]));
    assert_eq!(
        eval("vec3(1i, 2i, 3i) << vec3(0, 1, 2)"),
        i32_vec(&[1, 4, 12])
    );
    // A u32 amount at u32::MAX is representable (and out of width -> 0).
    assert_eq!(eval("1u << 4294967295u"), u32v(0));
    assert_eq!(eval("1u << 4294967295"), u32v(0));

    // WGSL: the shift amount must be u32 or abstract-int; signed and 64-bit
    // integer shift amounts are invalid.
    for source in [
        "1u << 1i",
        "1i << 1i",
        "1 << 1i",
        "1u << 1li",
        "1u << 1lu",
        "1u >> 1i",
        "1i << (0i - 1i)",
        "1li >> -5li",
        "vec2(8u, 16u) >> vec2(1i, 2i)",
    ] {
        expect_err(source, ConstEvalErrorKind::TypeMismatch);
    }
    // An abstract amount outside u32 is not representable.
    expect_err("1u << 4294967296", ConstEvalErrorKind::NotRepresentable);
    expect_err("1 << 4294967296", ConstEvalErrorKind::NotRepresentable);
}

#[test]
fn invalid_shift_amounts_and_operands() {
    for source in ["1 << -1", "1 >> -1", "vec2(1u, 2u) << vec2(-1, 0)"] {
        expect_err(source, ConstEvalErrorKind::InvalidShift);
    }
    expect_err("1u << 1.0f", ConstEvalErrorKind::TypeMismatch);
    expect_err("1u << 1.0", ConstEvalErrorKind::TypeMismatch);
    expect_err("1u << true", ConstEvalErrorKind::TypeMismatch);
    expect_err("1.0f << 1", ConstEvalErrorKind::TypeMismatch);
    expect_err("1.0 << 1", ConstEvalErrorKind::TypeMismatch);
    expect_err("true >> 1", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(1u, 2u) << 1u", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(1u, 2u) << vec3(1u, 1u, 1u)", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(1u, 2u) << vec2(1.0f, 1.0f)", ConstEvalErrorKind::TypeMismatch);
}

// ---------------------------------------------------------------------------
// Floating-point semantics
// ---------------------------------------------------------------------------

#[test]
fn f32_arithmetic_matches_rust_single_precision() {
    assert_eq!(eval("1.5f + 2.25f"), f32v(3.75));
    assert_eq!(eval("1.0f - 2.5f"), f32v(-1.5));
    assert_eq!(eval("2.0f * 3.0f"), f32v(6.0));
    assert_eq!(eval("1.0f / 4.0f"), f32v(0.25));
    assert_eq!(eval("0.1f + 0.2f"), f32v(0.1f32 + 0.2f32));
    assert_eq!(eval("1.0f / 3.0f"), f32v(1.0f32 / 3.0f32));
    assert_eq!(eval("2.5f * 2.0f"), f32v(5.0));
    assert_eq!(eval("-1.5f + 1.5f"), f32v(0.0));
}

#[test]
fn abstract_float_arithmetic_is_f64() {
    assert_eq!(eval("1.5 + 2.25"), af(3.75));
    assert_eq!(eval("1.0 - 0.25"), af(0.75));
    assert_eq!(eval("2.0 * 3.0"), af(6.0));
    assert_eq!(eval("1.0 / 4.0"), af(0.25));
    assert_eq!(eval("0.1 + 0.2"), af(0.1f64 + 0.2f64));
    assert_eq!(eval("1.0 / 3.0"), af(1.0f64 / 3.0f64));
    assert_eq!(eval("1e300 + 1e300"), af(2.0e300));
}

#[test]
fn f64_and_f16_arithmetic() {
    assert_eq!(eval("0.1lf + 0.2lf"), f64v(0.1f64 + 0.2f64));
    assert_eq!(eval("1.5lf * 2.0lf"), f64v(3.0));
    assert_eq!(eval("1.5h + 2.25h"), ConstValue::f16(F16::from_f32(3.75)));
    let expected_sum = F16::from_f64(
        F16::from_f32(0.1).to_f64() + F16::from_f32(0.2).to_f64(),
    );
    assert_eq!(
        eval("0.1h + 0.2h"),
        ConstValue::Scalar(ScalarValue::F16(expected_sum))
    );
    let expected_product = F16::from_f64(
        F16::from_f32(1.25).to_f64() * F16::from_f32(3.0).to_f64(),
    );
    assert_eq!(
        eval("1.25h * 3.0h"),
        ConstValue::Scalar(ScalarValue::F16(expected_product))
    );
    assert_eq!(eval("1.5h - 1.5h"), ConstValue::f16(F16::from_f32(0.0)));
}

#[test]
fn floating_point_division_by_zero_is_an_error() {
    for source in [
        "1.0f / 0.0f",
        "0.0f / 0.0f",
        "1.0 / 0.0",
        "1.0lf / 0.0lf",
        "1.0h / 0.0h",
        "1.0f / -0.0f",
        "vec2(1.0f, 2.0f) / vec2(1.0f, 0.0f)",
    ] {
        let error = expect_err(source, ConstEvalErrorKind::DivisionByZero);
        assert!(
            error.message.contains("zero"),
            "source {:?}: {}",
            source,
            error.message
        );
    }
}

#[test]
fn floating_point_overflow_and_nan_are_errors() {
    for source in [
        "3.0e38f * 2.0f",
        "3.0e38f + 3.0e38f",
        "1.0e308 * 10.0",
        "1.0e308lf + 1.0e308lf",
        "65504.0h * 2.0h",
        "60000.0h + 10000.0h",
    ] {
        let error = expect_err(source, ConstEvalErrorKind::Overflow);
        assert!(
            error.message.contains("overflow") || error.message.contains("infinite"),
            "source {:?}: {}",
            source,
            error.message
        );
    }
    // A NaN produced by a builtin (sqrt of a negative value) is not a valid
    // finite constant either.
    let error = expect_err("sqrt(-1.0f)", ConstEvalErrorKind::NotRepresentable);
    assert!(error.message.contains("negative") || error.message.contains("NaN"));
}

#[test]
fn abstract_int_and_float_mix_in_binary_operators() {
    assert_eq!(eval("1 + 2.0"), af(3.0));
    assert_eq!(eval("2.0 + 1"), af(3.0));
    assert_eq!(eval("10 - 2.5"), af(7.5));
    assert_eq!(eval("1 + 2.5f"), f32v(3.5));
    assert_eq!(eval("2.5f + 1"), f32v(3.5));
    assert_eq!(eval("1 + 2.5h"), ConstValue::f16(F16::from_f32(3.5)));
    assert_eq!(eval("1 + 2.5lf"), f64v(3.5));
    assert_eq!(eval("1 + 2.5f * 2.0"), f32v(6.0));
    assert_eq!(eval("1.0f + 2.0"), f32v(3.0));
    assert_eq!(eval("2.0 + 1.0f"), f32v(3.0));
    assert_eq!(eval("0.5 + 0.25f"), f32v(0.75));
}

#[test]
fn abstract_values_convert_to_the_concrete_operand_type() {
    assert_eq!(eval("1 + 2u"), u32v(3));
    assert_eq!(eval("2u + 1"), u32v(3));
    assert_eq!(eval("1 + 2i"), i32v(3));
    assert_eq!(eval("2i - 1"), i32v(1));
    assert_eq!(eval("1 + 2li"), i64v(3));
    assert_eq!(eval("1 + 2lu"), u64v(3));
    assert_eq!(eval("8i / 2"), i32v(4));
    assert_eq!(eval("vec2<f32>(1.0, 2.0) * vec2(2, 2)"), f32_vec(&[2.0, 4.0]));
}

#[test]
fn abstract_conversion_representability_is_checked() {
    let env = ConstEnv::new()
        .with("BIG", ai(4294967296))
        .with("NEG", ai(-1))
        .with("BIG_FLOAT", af(1.0e300));
    assert_eq!(eval_with("BIG + 1lu", &env), u64v(4294967297));
    assert_eq!(eval_with("BIG + 1.0f", &env), f32v(4294967296.0));
    expect_err_with("BIG + 1u", &env, ConstEvalErrorKind::NotRepresentable);
    expect_err_with("BIG + 1i", &env, ConstEvalErrorKind::NotRepresentable);
    expect_err_with("NEG + 1u", &env, ConstEvalErrorKind::NotRepresentable);
    expect_err_with("BIG_FLOAT + 1.0f", &env, ConstEvalErrorKind::NotRepresentable);
    assert_eq!(eval_with("BIG_FLOAT + 1.0lf", &env), f64v(1.0e300));
    expect_err_with("2147483648 + 1i", &env, ConstEvalErrorKind::NotRepresentable);
}

#[test]
fn concrete_numeric_types_do_not_mix_implicitly() {
    expect_err("1i + 2u", ConstEvalErrorKind::TypeMismatch);
    expect_err("1u + 2li", ConstEvalErrorKind::TypeMismatch);
    expect_err("1i + 2li", ConstEvalErrorKind::TypeMismatch);
    expect_err("1u + 2lu", ConstEvalErrorKind::TypeMismatch);
    expect_err("1i + 2.0f", ConstEvalErrorKind::TypeMismatch);
    expect_err("1u + 2.0f", ConstEvalErrorKind::TypeMismatch);
    expect_err("1i + 2.0", ConstEvalErrorKind::TypeMismatch);
    expect_err("1u - 2.0f", ConstEvalErrorKind::TypeMismatch);
    expect_err("1.0f + 1.0lf", ConstEvalErrorKind::TypeMismatch);
    expect_err("1.0h + 1.0f", ConstEvalErrorKind::TypeMismatch);
    expect_err("1i * 2.0f", ConstEvalErrorKind::TypeMismatch);
    expect_err("1i / 2u", ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn float_negation_signed_zero_and_nan_comparisons() {
    assert_eq!(eval("-1.5f"), f32v(-1.5));
    assert_eq!(eval("-1.5"), af(-1.5));
    assert_eq!(eval("-0.0f").as_f32().unwrap().to_bits(), (-0.0f32).to_bits());
    assert_eq!(eval("-0.0").as_abstract_float().unwrap().to_bits(), (-0.0f64).to_bits());
    assert_eq!(eval("0.0f == -0.0f"), boolv(true));
    assert_eq!(eval("-(-0.0f)").as_f32().unwrap().to_bits(), 0.0f32.to_bits());

    let env = ConstEnv::new()
        .with("NAN_F32", ConstValue::f32(f32::NAN))
        .with("INF_F32", ConstValue::f32(f32::INFINITY))
        .with("NAN_F64", ConstValue::f64(f64::NAN));
    assert_eq!(eval_with("NAN_F32 == NAN_F32", &env), boolv(false));
    assert_eq!(eval_with("NAN_F32 != NAN_F32", &env), boolv(true));
    assert_eq!(eval_with("NAN_F32 < 1.0f", &env), boolv(false));
    assert_eq!(eval_with("NAN_F32 >= NAN_F32", &env), boolv(false));
    assert_eq!(eval_with("NAN_F64 == NAN_F64", &env), boolv(false));
    assert_eq!(eval_with("INF_F32 > 1.0e38f", &env), boolv(true));
    assert_eq!(eval_with("INF_F32 == INF_F32", &env), boolv(true));
    assert_eq!(eval_with("NAN_F32 != 1.0f", &env), boolv(true));
}

#[test]
fn float_remainder_follows_the_trunc_definition() {
    // WGSL: for floating-point T, e1 % e2 == e1 - e2 * trunc(e1 / e2).
    assert_eq!(eval("1.0 % 1.0"), af(0.0));
    assert_eq!(eval("1.5 % 1.0"), af(0.5));
    assert_eq!(eval("7.5 % 2.0"), af(1.5));
    assert_eq!(eval("-7.5 % 2.0"), af(-1.5));
    assert_eq!(eval("7.5 % -2.0"), af(1.5));
    assert_eq!(eval("-7.5 % -2.0"), af(-1.5));
    assert_eq!(eval("5 % 2.5"), af(0.0));
    assert_eq!(eval("1.5f % 1.0f"), f32v(0.5));
    assert_eq!(eval("1.5f % 1.0"), f32v(0.5));
    assert_eq!(eval("1.5lf % 1.0lf"), f64v(0.5));
    assert_eq!(eval("1.25h % 0.5h"), ConstValue::f16(F16::from_f32(0.25)));
    assert_eq!(
        eval("7.5f % 2.0f"),
        f32v((7.5f64 - 2.0f64 * (7.5f64 / 2.0f64).trunc()) as f32)
    );

    // Floating-point remainder also broadcasts a scalar operand.
    assert_eq!(eval("vec2<f32>(1.5, 2.5) % 1.0"), f32_vec(&[0.5, 0.5]));
    assert_eq!(
        eval("vec2(1.5, 2.5) % vec2(1.0, 2.0)"),
        af_vec(&[0.5, 0.5])
    );
    assert_eq!(eval("7.5 % vec2(2.0, 5.0)"), af_vec(&[1.5, 2.5]));

    expect_err("1.0f % 0.0f", ConstEvalErrorKind::DivisionByZero);
    expect_err("1.0 % 0.0", ConstEvalErrorKind::DivisionByZero);
    expect_err("1.0lf % 0.0lf", ConstEvalErrorKind::DivisionByZero);
    expect_err("1.0h % 0.0h", ConstEvalErrorKind::DivisionByZero);
    expect_err("vec2(1.0f, 2.0f) % 0.0f", ConstEvalErrorKind::DivisionByZero);
    expect_err("1.0f % 1i", ConstEvalErrorKind::TypeMismatch);
    expect_err("1.0f % 2.0lf", ConstEvalErrorKind::TypeMismatch);
    expect_err("1.0f % true", ConstEvalErrorKind::TypeMismatch);
}

// ---------------------------------------------------------------------------
// Vector constructors
// ---------------------------------------------------------------------------

#[test]
fn vector_constructors_with_explicit_element_type() {
    assert_eq!(eval("vec3<f32>(1.0, 2.0, 3.0)"), f32_vec(&[1.0, 2.0, 3.0]));
    assert_eq!(eval("vec2<i32>(1, 2)"), i32_vec(&[1, 2]));
    assert_eq!(eval("vec4<u32>(1, 2, 3, 4)"), u32_vec(&[1, 2, 3, 4]));
    assert_eq!(eval("vec2<bool>(true, false)"), bool_vec(&[true, false]));
    assert_eq!(eval("vec3<i32>(7)"), i32_vec(&[7, 7, 7]));
    assert_eq!(eval("vec3<f32>(1)"), f32_vec(&[1.0, 1.0, 1.0]));
    assert_eq!(eval("vec2<f32>(1i, 2u)"), f32_vec(&[1.0, 2.0]));
    assert_eq!(eval("vec2<f32>(vec2<i32>(1, 2))"), f32_vec(&[1.0, 2.0]));
    assert_eq!(
        eval("vec3<f32>(vec2<f32>(1.0, 2.0), 3.0)"),
        f32_vec(&[1.0, 2.0, 3.0])
    );
    assert_eq!(eval("vec2<f32>(vec2<f32>(1.0, 2.0))"), f32_vec(&[1.0, 2.0]));
    assert_eq!(
        eval("vec2<f16>(1.0, 2.0)"),
        ConstValue::vector(vec![f16_scalar(1.0), f16_scalar(2.0)])
    );
    assert_eq!(
        eval("vec2<f64>(1, 2)"),
        ConstValue::vector(vec![ScalarValue::F64(1.0), ScalarValue::F64(2.0)])
    );
    assert_eq!(
        eval("vec2<i64>(1, 2)"),
        ConstValue::vector(vec![ScalarValue::I64(1), ScalarValue::I64(2)])
    );
    assert_eq!(
        eval("vec2<u64>(3, 4)"),
        ConstValue::vector(vec![ScalarValue::U64(3), ScalarValue::U64(4)])
    );
}

#[test]
fn vector_constructors_with_inferred_element_type() {
    assert_eq!(eval("vec2(1, 2)"), ai_vec(&[1, 2]));
    assert_eq!(eval("vec3(1.0, 2.0, 3.0)"), af_vec(&[1.0, 2.0, 3.0]));
    assert_eq!(eval("vec2(1, 2.0)"), af_vec(&[1.0, 2.0]));
    assert_eq!(eval("vec2(1, 2u)"), u32_vec(&[1, 2]));
    assert_eq!(eval("vec2(1i, 2)"), i32_vec(&[1, 2]));
    assert_eq!(eval("vec3(1, 2, 3u)"), u32_vec(&[1, 2, 3]));
    assert_eq!(eval("vec3(5)"), ai_vec(&[5, 5, 5]));
    assert_eq!(eval("vec3(5.0f)"), f32_vec(&[5.0, 5.0, 5.0]));
    assert_eq!(eval("vec2(true)"), bool_vec(&[true, true]));
    assert_eq!(eval("vec2(vec2(1, 2))"), ai_vec(&[1, 2]));
    assert_eq!(eval("vec3(vec2(1, 2), 3)"), ai_vec(&[1, 2, 3]));
    assert_eq!(
        eval("vec4(vec2(1.0, 2.0), vec2(3.0, 4.0))"),
        af_vec(&[1.0, 2.0, 3.0, 4.0])
    );
    expect_err("vec2(vec3(1.0, 2.0, 3.0))", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(1i, 2.0f)", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(1i, 2u)", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(true, 1)", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec3(1, 2)", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(1.0, 2.0, 3.0)", ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn vector_zero_values_and_constructor_errors() {
    assert_eq!(eval("vec3<f32>()"), f32_vec(&[0.0, 0.0, 0.0]));
    assert_eq!(eval("vec2<i32>()"), i32_vec(&[0, 0]));
    assert_eq!(eval("vec4<bool>()"), bool_vec(&[false, false, false, false]));
    expect_err("vec3()", ConstEvalErrorKind::ArityMismatch);
    expect_err("vec3<f32, f32>(1.0, 2.0, 3.0)", ConstEvalErrorKind::ArityMismatch);
    expect_err("vec3<f32>(1.0, 2.0)", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2<f32>(1.0, 2.0, 3.0)", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec3<f32>(vec2<f32>(1.0, 2.0))", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec3<NoSuchType>(1.0, 2.0, 3.0)", ConstEvalErrorKind::UnknownType);
    expect_err("vec3<f32>(1.0, true, 3.0)", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2<f32>(1, 2, 3)", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2<f32>(1.0, vec2<f32>(2.0, 3.0))", ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn vector_arithmetic_is_component_wise() {
    assert_eq!(eval("vec2(1, 2) + vec2(3, 4)"), ai_vec(&[4, 6]));
    assert_eq!(eval("vec3(10, 20, 30) - vec3(1, 2, 3)"), ai_vec(&[9, 18, 27]));
    assert_eq!(eval("vec2(2, 3) * vec2(4, 5)"), ai_vec(&[8, 15]));
    assert_eq!(eval("vec2(10, 9) / vec2(2, 3)"), ai_vec(&[5, 3]));
    assert_eq!(eval("vec2(10, 9) % vec2(3, 4)"), ai_vec(&[1, 1]));
    assert_eq!(
        eval("vec2<f32>(1.5, 2.5) + vec2<f32>(0.5, 0.5)"),
        f32_vec(&[2.0, 3.0])
    );
    assert_eq!(eval("vec2(1, 2) + vec2<f32>(1.0, 2.0)"), f32_vec(&[2.0, 4.0]));
    assert_eq!(eval("vec2(1, 2) + vec2(3u, 4u)"), u32_vec(&[4, 6]));
    assert_eq!(
        eval("vec3(1.0, 2.0, 3.0) * vec3(2.0, 2.0, 2.0)"),
        af_vec(&[2.0, 4.0, 6.0])
    );
    assert_eq!(
        eval("vec2<f32>(1.0, 2.0) * vec2(2, 2)"),
        f32_vec(&[2.0, 4.0])
    );
    assert_eq!(
        eval("vec2(0xffffffffu, 1u) & vec2(0x0fffffffu, 3u)"),
        u32_vec(&[0x0fffffff, 1])
    );

    expect_err("vec2(1, 2) + vec3(1, 2, 3)", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(1, 2) + true", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(true, false) + true", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(1i, 2i) + 1u", ConstEvalErrorKind::TypeMismatch);
    expect_err("1i + vec2(1u, 2u)", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2<f32>(1.0, 2.0) + 1i", ConstEvalErrorKind::TypeMismatch);
    expect_err("1.0f + vec2(1i, 2i)", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(1, 2) / vec2(0, 1)", ConstEvalErrorKind::DivisionByZero);
    expect_err("vec2(1, 2) / 0", ConstEvalErrorKind::DivisionByZero);
    expect_err(
        "vec2(2147483647i, 0i) + vec2(1i, 0i)",
        ConstEvalErrorKind::Overflow,
    );
    expect_err("vec2(2147483647i, 0i) + 1i", ConstEvalErrorKind::Overflow);
    expect_err("vec2(0u, 1u) - vec2(1u, 0u)", ConstEvalErrorKind::Overflow);
    expect_err("vec2(0u, 1u) - 1u", ConstEvalErrorKind::Overflow);
    // Comparisons and bitwise operators do not broadcast a scalar operand.
    expect_err("vec2(1, 2) == 1", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec2(1u, 2u) & 1u", ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn mixed_scalar_vector_arithmetic_broadcasts_scalar() {
    // WGSL mixed scalar/vector arithmetic: ev op es, es op ev for + - * / and
    // %; the numeric scalar is replicated to every component.
    let mixed = [
        ("vec2<f32>(1.0, 2.0) * 2.0", f32_vec(&[2.0, 4.0])),
        ("2.0 * vec2<f32>(1.0, 2.0)", f32_vec(&[2.0, 4.0])),
        ("vec2<f32>(1.0, 2.0) + 1.0", f32_vec(&[2.0, 3.0])),
        ("1.0 + vec2<f32>(1.0, 2.0)", f32_vec(&[2.0, 3.0])),
        ("vec2<f32>(1.0, 2.0) - 1.0", f32_vec(&[0.0, 1.0])),
        ("2.0 - vec2<f32>(1.0, 2.0)", f32_vec(&[1.0, 0.0])),
        ("vec2<f32>(1.0, 2.0) / 2.0", f32_vec(&[0.5, 1.0])),
        ("2.0 / vec2<f32>(1.0, 2.0)", f32_vec(&[2.0, 1.0])),
    ];
    for (source, expected) in mixed {
        assert_eq!(eval(source), expected, "source {:?}", source);
    }

    // Integer and abstract operands broadcast in both orders as well.
    assert_eq!(eval("vec2(1, 2) + 1"), ai_vec(&[2, 3]));
    assert_eq!(eval("1 + vec2(1, 2)"), ai_vec(&[2, 3]));
    assert_eq!(eval("vec2(1, 2) - 1"), ai_vec(&[0, 1]));
    assert_eq!(eval("1 - vec2(1, 2)"), ai_vec(&[0, -1]));
    assert_eq!(eval("vec2(1, 2) * 2"), ai_vec(&[2, 4]));
    assert_eq!(eval("2 * vec2(1, 2)"), ai_vec(&[2, 4]));
    assert_eq!(eval("vec2(2, 4) / 2"), ai_vec(&[1, 2]));
    assert_eq!(eval("12 / vec2(2, 4)"), ai_vec(&[6, 3]));
    assert_eq!(eval("vec2(10, 9) % 4"), ai_vec(&[2, 1]));
    assert_eq!(eval("10 % vec2(3, 4)"), ai_vec(&[1, 2]));
    assert_eq!(eval("vec2(1, 2) * 2u"), u32_vec(&[2, 4]));
    assert_eq!(eval("2u * vec2(1, 2)"), u32_vec(&[2, 4]));
    assert_eq!(eval("vec2(1, 2) + 0.5"), af_vec(&[1.5, 2.5]));
    assert_eq!(eval("0.5 + vec2(1, 2)"), af_vec(&[1.5, 2.5]));
    assert_eq!(eval("vec2<f32>(1.0, 2.0) * 2"), f32_vec(&[2.0, 4.0]));
    assert_eq!(eval("vec3(1u, 2u, 3u) - 1"), u32_vec(&[0, 1, 2]));
    assert_eq!(eval("vec2(1i, 2i) * 3"), i32_vec(&[3, 6]));
    assert_eq!(
        eval("vec3(1.0, 2.0, 3.0) / vec3(2.0, 2.0, 2.0)"),
        af_vec(&[0.5, 1.0, 1.5])
    );
    // The result adopts the vector's shape and the unified element type.
    assert_eq!(eval("vec2<f32>(1.0, 2.0) - vec2(0, 1)"), f32_vec(&[1.0, 1.0]));
}

#[test]
fn module_constants_follow_wgsl_operator_rules() {
    // The user-visible consequence from the F1 audit: valid WGSL mixed
    // scalar/vector arithmetic, floating-point remainder and integer dot.
    let source = r#"
const V = vec2<f32>(1.0, 2.0) * 2.0;
const R = 1.5 % 1.0;
const D = dot(vec2(1, 2), vec2(3, 4));
const SD: i32 = dot(vec2(1, 2), vec2(3, 4));
const UD: u32 = dot(vec2(1u, 2u), vec2(3u, 4u));
const_assert D == 11;
const_assert R == 0.5;
"#;
    let constants = module_eval(source);
    assert_eq!(constants.get("V"), Some(&f32_vec(&[2.0, 4.0])));
    assert_eq!(constants.get("R"), Some(&af(0.5)));
    assert_eq!(constants.get("D"), Some(&ai(11)));
    assert_eq!(constants.get("SD"), Some(&i32v(11)));
    assert_eq!(constants.get("UD"), Some(&u32v(11)));
    assert_eq!(constants.asserts_checked, 2);
    assert_eq!(
        constants.binding("D").unwrap().ty,
        ConstType::scalar(ConstScalar::AbstractInt)
    );
    assert_eq!(
        constants.binding("SD").unwrap().ty,
        ConstType::scalar(ConstScalar::I32)
    );

    // Invalid WGSL under the corrected rules is rejected at module level too.
    expect_module_err("const S = 1u << 1i;", ConstEvalErrorKind::TypeMismatch);
    expect_module_err("const B = true ^ false;", ConstEvalErrorKind::TypeMismatch);
    expect_module_err("const X = vec2(1, 2) + vec3(1, 2, 3);", ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn vector_indexing_requires_constant_integer_indices() {
    assert_eq!(eval("vec3(10, 20, 30)[0]"), ai(10));
    assert_eq!(eval("vec3(10, 20, 30)[2]"), ai(30));
    assert_eq!(eval("vec2<f32>(1.5, 2.5)[1]"), f32v(2.5));
    assert_eq!(eval("vec4(true, false, true, false)[2]"), boolv(true));
    assert_eq!(eval("vec2(5, 6)[1u]"), ai(6));
    assert_eq!(eval("vec2(5, 6)[(1i)]"), ai(6));
    assert_eq!(
        eval_with("vec2(5, 6)[I]", &ConstEnv::new().with("I", u32v(1))),
        ai(6)
    );

    let error = expect_err("vec3(1, 2, 3)[3]", ConstEvalErrorKind::InvalidIndex);
    assert_eq!(error.span.text("vec3(1, 2, 3)[3]"), "vec3(1, 2, 3)[3]");
    expect_err("vec3(1, 2, 3)[-1]", ConstEvalErrorKind::InvalidIndex);
    expect_err("vec2(1, 2)[2u]", ConstEvalErrorKind::InvalidIndex);
    expect_err("vec3(1, 2, 3)[true]", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec3(1, 2, 3)[1.0]", ConstEvalErrorKind::TypeMismatch);
    expect_err("vec3(1, 2, 3)[vec2(0, 1)]", ConstEvalErrorKind::TypeMismatch);
    expect_err("42[0]", ConstEvalErrorKind::Unsupported);
}

#[test]
fn vector_swizzles() {
    assert_eq!(eval("vec4(1, 2, 3, 4).x"), ai(1));
    assert_eq!(eval("vec4(1, 2, 3, 4).w"), ai(4));
    assert_eq!(eval("vec4(1, 2, 3, 4).xy"), ai_vec(&[1, 2]));
    assert_eq!(eval("vec4(1, 2, 3, 4).yz"), ai_vec(&[2, 3]));
    assert_eq!(eval("vec4(1, 2, 3, 4).xyz"), ai_vec(&[1, 2, 3]));
    assert_eq!(eval("vec4(1, 2, 3, 4).zyx"), ai_vec(&[3, 2, 1]));
    assert_eq!(eval("vec4(1, 2, 3, 4).xx"), ai_vec(&[1, 1]));
    assert_eq!(eval("vec4(1, 2, 3, 4).rgba"), ai_vec(&[1, 2, 3, 4]));
    assert_eq!(eval("vec4(1, 2, 3, 4).bgra"), ai_vec(&[3, 2, 1, 4]));
    assert_eq!(eval("vec4(1, 2, 3, 4).rgb"), ai_vec(&[1, 2, 3]));
    assert_eq!(eval("vec4(1, 2, 3, 4).a"), ai(4));
    assert_eq!(eval("vec2(1, 2).xy.x"), ai(1));
    assert_eq!(eval("vec2<f32>(1.5, 2.5).yx"), f32_vec(&[2.5, 1.5]));
    assert_eq!(eval("vec3(true, false, true).zy"), bool_vec(&[true, false]));
    assert_eq!(eval("vec3(1, 2, 3).xy + vec2(10, 20)"), ai_vec(&[11, 22]));

    let error = expect_err("vec3(1, 2, 3).w", ConstEvalErrorKind::UnknownMember);
    assert_eq!(error.span.text("vec3(1, 2, 3).w"), "w");
    expect_err("vec3(1, 2, 3).xq", ConstEvalErrorKind::UnknownMember);
    expect_err("vec3(1, 2, 3).xg", ConstEvalErrorKind::UnknownMember);
    expect_err("vec2(1, 2).xyz", ConstEvalErrorKind::UnknownMember);
    expect_err("vec2(1, 2).xyzw", ConstEvalErrorKind::UnknownMember);
    expect_err("vec2(1, 2).X", ConstEvalErrorKind::UnknownMember);
    expect_err("vec3(1, 2, 3).xxxxx", ConstEvalErrorKind::UnknownMember);
    expect_err_with("X.x", &ConstEnv::new().with("X", i32v(1)), ConstEvalErrorKind::Unsupported);
}

// ---------------------------------------------------------------------------
// Conversions and constructors
// ---------------------------------------------------------------------------

#[test]
fn scalar_constructor_conversions() {
    assert_eq!(eval("i32(1u)"), i32v(1));
    assert_eq!(eval("u32(1i)"), u32v(1));
    assert_eq!(eval("u32(-1i)"), u32v(u32::MAX));
    assert_eq!(eval("i32(0xffffffffu)"), i32v(-1));
    assert_eq!(eval("i32(4294967296lu)"), i32v(0));
    assert_eq!(eval("i32(0xfffffffffffffffflu)"), i32v(-1));
    assert_eq!(eval("u64(-1i)"), u64v(u64::MAX));
    assert_eq!(eval("u32(4294967296li)"), u32v(0));
    assert_eq!(eval("i64(0xffffffffu)"), i64v(4294967295));
    assert_eq!(eval("i32(0xfffffffflu)"), i32v(-1));
    assert_eq!(eval("i64(4294967295u)"), i64v(4294967295));
    assert_eq!(eval("u32(9223372036854775807li)"), u32v(u32::MAX));
    assert_eq!(eval("f32(1i)"), f32v(1.0));
    assert_eq!(eval("f32(-1i)"), f32v(-1.0));
    assert_eq!(eval("f64(1lu)"), f64v(1.0));
    expect_err("i32(true)", ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn scalar_zero_value_constructors() {
    assert_eq!(eval("i32()"), i32v(0));
    assert_eq!(eval("u32()"), u32v(0));
    assert_eq!(eval("i64()"), i64v(0));
    assert_eq!(eval("u64()"), u64v(0));
    assert_eq!(eval("f32()"), f32v(0.0));
    assert_eq!(eval("f64()"), f64v(0.0));
    assert_eq!(eval("f16()"), ConstValue::f16(F16::from_f32(0.0)));
    assert_eq!(eval("bool()"), boolv(false));
    assert_eq!(eval("bool(true)"), boolv(true));
    assert_eq!(eval("bool(false)"), boolv(false));
}

#[test]
fn explicit_float_to_integer_conversions_truncate_and_range_check() {
    assert_eq!(eval("i32(1.9)"), i32v(1));
    assert_eq!(eval("i32(-1.9)"), i32v(-1));
    assert_eq!(eval("u32(1.9)"), u32v(1));
    assert_eq!(eval("i32(-0.5)"), i32v(0));
    assert_eq!(eval("i32(2147483647.0)"), i32v(i32::MAX));
    assert_eq!(eval("i32(-2147483648.0)"), i32v(i32::MIN));
    assert_eq!(eval("u32(4294967295.0)"), u32v(u32::MAX));
    assert_eq!(eval("i32(1.5f)"), i32v(1));
    assert_eq!(eval("i32(-1.5f)"), i32v(-1));
    assert_eq!(eval("u32(2.9f)"), u32v(2));
    assert_eq!(eval("i64(2.9)"), i64v(2));
    assert_eq!(eval("u64(2.9)"), u64v(2));

    for source in [
        "i32(2147483648.0)",
        "i32(-2147483649.0)",
        "u32(-1.0)",
        "u32(4294967296.0)",
        "i32(1e30)",
        "i64(9223372036854775807.0)",
        "u64(-1.0)",
    ] {
        expect_err(source, ConstEvalErrorKind::NotRepresentable);
    }
    for source in ["i32(1i, 2i)", "f32(1.0, 2.0)"] {
        expect_err(source, ConstEvalErrorKind::ArityMismatch);
    }
    expect_err("i32(vec2(1, 2))", ConstEvalErrorKind::TypeMismatch);
    expect_err("i32(true)", ConstEvalErrorKind::TypeMismatch);
    expect_err("bool(1)", ConstEvalErrorKind::TypeMismatch);
    expect_err("f32(true)", ConstEvalErrorKind::TypeMismatch);
    expect_err("i32(2147483648)", ConstEvalErrorKind::NotRepresentable);
    expect_err("u32(-1)", ConstEvalErrorKind::NotRepresentable);
    expect_err("i32(4294967296)", ConstEvalErrorKind::NotRepresentable);
    expect_err("u32(4294967296)", ConstEvalErrorKind::NotRepresentable);
    expect_err("u64(-1)", ConstEvalErrorKind::NotRepresentable);
}

#[test]
fn explicit_float_conversions_round_to_the_destination() {
    assert_eq!(eval("f32(16777217)"), f32v(16777216.0));
    assert_eq!(eval("f32(0.1)"), f32v(0.1f32));
    assert_eq!(eval("f64(0.1)"), f64v(0.1f64));
    assert_eq!(eval("f64(2.5f)"), f64v(2.5));
    assert_eq!(eval("f32(1.0lf)"), f32v(1.0));
    assert_eq!(eval("f16(1.5)"), ConstValue::f16(F16::from_f32(1.5)));
    assert_eq!(eval("f16(1.0lf)"), ConstValue::f16(F16::from_f32(1.0)));
    assert_eq!(eval("f32(1.0h)"), f32v(1.0));
    assert_eq!(eval("f64(9007199254740993)"), f64v(9007199254740992.0));
    assert_eq!(
        eval("f16(65504)"),
        ConstValue::f16(F16::from_f32(65504.0))
    );
    expect_err("f32(1e40)", ConstEvalErrorKind::NotRepresentable);
    expect_err("f16(70000)", ConstEvalErrorKind::NotRepresentable);
    expect_err("f16(1e10)", ConstEvalErrorKind::NotRepresentable);
}

#[test]
fn bitcast_between_scalar_types() {
    assert_eq!(eval("bitcast<u32>(1.0f)"), u32v(0x3f800000));
    assert_eq!(eval("bitcast<f32>(0x3f800000u)"), f32v(1.0));
    assert_eq!(eval("bitcast<i32>(0xffffffffu)"), i32v(-1));
    assert_eq!(eval("bitcast<u32>(-1i)"), u32v(u32::MAX));
    assert_eq!(eval("bitcast<u32>(-1.0f)"), u32v(0xbf800000));
    assert_eq!(eval("bitcast<f32>(0x7f800000u)"), f32v(f32::INFINITY));
    assert_eq!(eval("bitcast<u32>(bitcast<f32>(0x7f800000u))"), u32v(0x7f800000));
    assert_eq!(eval("bitcast<u32>(0x3f800000u)"), u32v(0x3f800000));
    assert_eq!(eval("bitcast<f32>(1.0f)"), f32v(1.0));
    assert_eq!(eval("bitcast<i32>(1i)"), i32v(1));
    assert_eq!(eval("bitcast<u64>(1.0lf)"), u64v(0x3ff0000000000000));
    assert_eq!(
        eval("bitcast<f64>(0x3ff0000000000000lu)"),
        f64v(1.0)
    );
    assert_eq!(eval("bitcast<i64>(0xfffffffffffffffflu)"), i64v(-1));
    assert_eq!(eval("bitcast<u64>(-1li)"), u64v(u64::MAX));
    assert_eq!(
        eval("bitcast<f16>(1.5h)"),
        ConstValue::f16(F16::from_f32(1.5))
    );
}

#[test]
fn bitcast_between_vectors_and_shape_rules() {
    assert_eq!(
        eval("bitcast<vec2<u32>>(vec2<f32>(1.0, 2.0))"),
        u32_vec(&[0x3f800000, 0x40000000])
    );
    assert_eq!(
        eval("bitcast<vec3<f32>>(vec3<i32>(0x3f800000i, 0i, 0i))"),
        f32_vec(&[1.0, 0.0, 0.0])
    );
    assert_eq!(
        eval("bitcast<vec2<i32>>(vec2<u32>(0xffffffffu, 1u))"),
        i32_vec(&[-1, 1])
    );

    for source in [
        "bitcast<u32>(1.0)",
        "bitcast<u32>(true)",
        "bitcast<f64>(1.0f)",
        "bitcast<f32>(1.0lf)",
        "bitcast<vec2<u32>>(vec3<f32>(1.0, 2.0, 3.0))",
        "bitcast<u32>(vec2<f32>(1.0, 2.0))",
        "bitcast<vec2<f16>>(vec3<f16>(1.0, 2.0, 3.0))",
    ] {
        expect_err(source, ConstEvalErrorKind::TypeMismatch);
    }
    expect_err("bitcast<f32>(1.0f, 2.0f)", ConstEvalErrorKind::ArityMismatch);
    expect_err("bitcast(1.0f)", ConstEvalErrorKind::ArityMismatch);
    expect_err("bitcast<f32, u32>(1.0f)", ConstEvalErrorKind::ArityMismatch);
    expect_err("bitcast<NoSuchType>(1.0f)", ConstEvalErrorKind::UnknownType);
}

// ---------------------------------------------------------------------------
// Builtins: select, min/max/clamp, abs/sign, rounding
// ---------------------------------------------------------------------------

#[test]
fn builtin_select() {
    assert_eq!(eval("select(1i, 2i, true)"), i32v(2));
    assert_eq!(eval("select(1i, 2i, false)"), i32v(1));
    assert_eq!(eval("select(1, 2, true)"), ai(2));
    assert_eq!(eval("select(true, false, true)"), boolv(false));
    assert_eq!(eval("select(true, false, false)"), boolv(true));
    assert_eq!(eval("select(vec2(1, 2), vec2(3, 4), true)"), ai_vec(&[3, 4]));
    assert_eq!(eval("select(vec2(1, 2), vec2(3, 4), false)"), ai_vec(&[1, 2]));
    assert_eq!(
        eval("select(vec2(1, 2), vec2(3, 4), vec2(true, false))"),
        ai_vec(&[3, 2])
    );
    assert_eq!(
        eval("select(vec2(1.0, 2.0), vec2(3.0, 4.0), vec2(true, false))"),
        af_vec(&[3.0, 2.0])
    );
    assert_eq!(
        eval("select(vec2<f32>(1.0, 2.0), vec2<f32>(3.0, 4.0), vec2(false, true))"),
        f32_vec(&[1.0, 4.0])
    );
    assert_eq!(
        eval("select(vec2(1, 2), vec2<f32>(3.0, 4.0), vec2(true, false))"),
        f32_vec(&[3.0, 2.0])
    );

    expect_err("select(1i, 2i)", ConstEvalErrorKind::ArityMismatch);
    expect_err("select(1i, 2i, vec2(true, false))", ConstEvalErrorKind::TypeMismatch);
    expect_err("select(1i, 2i, 1)", ConstEvalErrorKind::TypeMismatch);
    expect_err("select(1i, 2u, true)", ConstEvalErrorKind::TypeMismatch);
    expect_err(
        "select(vec2(1, 2), vec2(3, 4), vec3(true, true, true))",
        ConstEvalErrorKind::TypeMismatch,
    );
    expect_err(
        "select(vec2(1, 2), vec2(3, 4), vec2(true, 1))",
        ConstEvalErrorKind::TypeMismatch,
    );
    expect_err(
        "select(vec2(1, 2), vec3(3, 4, 5), true)",
        ConstEvalErrorKind::TypeMismatch,
    );
}

#[test]
fn builtin_min_and_max() {
    assert_eq!(eval("min(3i, 7i)"), i32v(3));
    assert_eq!(eval("max(3i, 7i)"), i32v(7));
    assert_eq!(eval("min(7, 3)"), ai(3));
    assert_eq!(eval("max(-5, -2)"), ai(-2));
    assert_eq!(eval("min(1.5f, 2.5f)"), f32v(1.5));
    assert_eq!(eval("max(1.5f, 2.5f)"), f32v(2.5));
    assert_eq!(eval("min(-1.5, -2.5)"), af(-2.5));
    assert_eq!(eval("max(1, 2u)"), u32v(2));
    assert_eq!(eval("min(0xffffffffu, 1u)"), u32v(1));
    assert_eq!(
        eval("max(0xfffffffffffffffflu, 0lu)"),
        u64v(u64::MAX)
    );
    assert_eq!(eval("min(vec2(1, 5), vec2(3, 2))"), ai_vec(&[1, 2]));
    assert_eq!(
        eval("max(vec2<f32>(1.0, 5.0), vec2<f32>(3.0, 2.0))"),
        f32_vec(&[3.0, 5.0])
    );
    assert_eq!(eval("min(1.0f, 2.0)"), f32v(1.0));
    assert_eq!(eval("min(-0.0f, 0.0f)").as_f32().unwrap().to_bits(), 0x80000000);

    let env = ConstEnv::new().with("NAN", ConstValue::f32(f32::NAN));
    assert_eq!(eval_with("min(NAN, 1.0f)", &env), f32v(1.0));
    assert_eq!(eval_with("max(1.0f, NAN)", &env), f32v(1.0));
    assert_eq!(eval_with("min(1.0f, NAN)", &env), f32v(1.0));
    expect_err_with("min(NAN, NAN)", &env, ConstEvalErrorKind::NotRepresentable);

    expect_err("min(1i)", ConstEvalErrorKind::ArityMismatch);
    expect_err("min(1i, 2i, 3i)", ConstEvalErrorKind::ArityMismatch);
    expect_err("min(1i, 2u)", ConstEvalErrorKind::TypeMismatch);
    expect_err("min(1i, 2.0f)", ConstEvalErrorKind::TypeMismatch);
    expect_err("min(true, false)", ConstEvalErrorKind::TypeMismatch);
    expect_err("min(vec2(1, 2), 1)", ConstEvalErrorKind::TypeMismatch);
    expect_err("min(vec2(1, 2), vec3(1, 2, 3))", ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn builtin_clamp() {
    assert_eq!(eval("clamp(5i, 0i, 3i)"), i32v(3));
    assert_eq!(eval("clamp(-5i, 0i, 10i)"), i32v(0));
    assert_eq!(eval("clamp(2i, 0i, 10i)"), i32v(2));
    assert_eq!(eval("clamp(5, 0, 3)"), ai(3));
    assert_eq!(eval("clamp(2.5f, 0.0f, 1.0f)"), f32v(1.0));
    assert_eq!(eval("clamp(-0.5, 0.0, 1.0)"), af(0.0));
    assert_eq!(eval("clamp(0.5, 0.0, 1.0)"), af(0.5));
    assert_eq!(eval("clamp(5u, 1u, 3u)"), u32v(3));
    assert_eq!(
        eval("clamp(vec2(0, 5), vec2(1, 1), vec2(3, 3))"),
        ai_vec(&[1, 3])
    );
    assert_eq!(
        eval("clamp(vec2<f32>(0.5, 2.0), vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0))"),
        f32_vec(&[0.5, 1.0])
    );

    expect_err("clamp(1i, 0i)", ConstEvalErrorKind::ArityMismatch);
    expect_err("clamp(1i, 0i, 2i, 3i)", ConstEvalErrorKind::ArityMismatch);
    expect_err("clamp(1i, 0u, 2i)", ConstEvalErrorKind::TypeMismatch);
    expect_err("clamp(true, false, true)", ConstEvalErrorKind::TypeMismatch);
    expect_err("clamp(vec2(1, 2), 0, 1)", ConstEvalErrorKind::TypeMismatch);
    expect_err("clamp(1.0lf, 0.0f, 2.0f)", ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn builtin_abs_and_sign() {
    assert_eq!(eval("abs(-5i)"), i32v(5));
    assert_eq!(eval("abs(5i)"), i32v(5));
    assert_eq!(eval("abs(-5)"), ai(5));
    assert_eq!(eval("abs(-2.5f)"), f32v(2.5));
    assert_eq!(eval("abs(-2.5)"), af(2.5));
    assert_eq!(eval("abs(-2.5lf)"), f64v(2.5));
    assert_eq!(eval("abs(-2.5h)"), ConstValue::f16(F16::from_f32(2.5)));
    assert_eq!(eval("abs(vec2(-1i, 2i))"), i32_vec(&[1, 2]));
    assert_eq!(eval("abs(vec2(-1.5f, 2.5f))"), f32_vec(&[1.5, 2.5]));
    expect_err("abs(0u)", ConstEvalErrorKind::TypeMismatch);
    assert_eq!(eval("abs(-0.0f)").as_f32().unwrap().to_bits(), 0);

    let env = ConstEnv::new()
        .with("I32_MIN", i32v(i32::MIN))
        .with("I64_MIN", i64v(i64::MIN));
    expect_err_with("abs(I32_MIN)", &env, ConstEvalErrorKind::Overflow);
    expect_err_with("abs(I64_MIN)", &env, ConstEvalErrorKind::Overflow);
    expect_err("abs(1u)", ConstEvalErrorKind::TypeMismatch);
    expect_err("abs(true)", ConstEvalErrorKind::TypeMismatch);
    expect_err("abs()", ConstEvalErrorKind::ArityMismatch);
    expect_err("abs(1i, 2i)", ConstEvalErrorKind::ArityMismatch);

    assert_eq!(eval("sign(-3i)"), i32v(-1));
    assert_eq!(eval("sign(0i)"), i32v(0));
    assert_eq!(eval("sign(3i)"), i32v(1));
    assert_eq!(eval("sign(-3)"), ai(-1));
    assert_eq!(eval("sign(0)"), ai(0));
    assert_eq!(eval("sign(2.5f)"), f32v(1.0));
    assert_eq!(eval("sign(-2.5f)"), f32v(-1.0));
    assert_eq!(eval("sign(0.0f)"), f32v(0.0));
    assert_eq!(eval("sign(-0.0f)").as_f32().unwrap().to_bits(), 0);
    assert_eq!(eval("sign(vec2(-5i, 7i))"), i32_vec(&[-1, 1]));
    assert_eq!(
        eval("sign(vec3(-1.0f, 0.0f, 1.0f))"),
        f32_vec(&[-1.0, 0.0, 1.0])
    );
    expect_err("sign(1u)", ConstEvalErrorKind::TypeMismatch);
    expect_err("sign(true)", ConstEvalErrorKind::TypeMismatch);
    expect_err("sign()", ConstEvalErrorKind::ArityMismatch);
}

#[test]
fn builtin_float_rounding() {
    assert_eq!(eval("floor(1.5f)"), f32v(1.0));
    assert_eq!(eval("floor(-1.5f)"), f32v(-2.0));
    assert_eq!(eval("floor(2.0f)"), f32v(2.0));
    assert_eq!(eval("ceil(1.5f)"), f32v(2.0));
    assert_eq!(eval("ceil(-1.5f)"), f32v(-1.0));
    assert_eq!(eval("trunc(1.7f)"), f32v(1.0));
    assert_eq!(eval("trunc(-1.7f)"), f32v(-1.0));
    assert_eq!(eval("round(2.5f)"), f32v(2.0));
    assert_eq!(eval("round(3.5f)"), f32v(4.0));
    assert_eq!(eval("round(-2.5f)"), f32v(-2.0));
    assert_eq!(eval("round(-3.5f)"), f32v(-4.0));
    assert_eq!(eval("round(2.4f)"), f32v(2.0));
    assert_eq!(eval("fract(1.25f)"), f32v(0.25));
    assert_eq!(eval("fract(-1.25f)"), f32v(0.75));
    assert_eq!(eval("fract(-0.25f)"), f32v(0.75));
    assert_eq!(eval("fract(2.0f)"), f32v(0.0));
    assert_eq!(eval("saturate(1.5f)"), f32v(1.0));
    assert_eq!(eval("saturate(-0.5f)"), f32v(0.0));
    assert_eq!(eval("saturate(0.25f)"), f32v(0.25));

    assert_eq!(eval("floor(vec2(1.5, -1.5))"), af_vec(&[1.0, -2.0]));
    assert_eq!(eval("round(vec2<f32>(2.5, 3.5))"), f32_vec(&[2.0, 4.0]));
    assert_eq!(eval("fract(vec2<f32>(-1.25, 1.25))"), f32_vec(&[0.75, 0.25]));
    assert_eq!(eval("saturate(vec2<f32>(-1.0, 2.0))"), f32_vec(&[0.0, 1.0]));
    // Abstract integers convert to abstract floats for float-only builtins.
    assert_eq!(eval("floor(2)"), af(2.0));
    assert_eq!(eval("round(3)"), af(3.0));

    expect_err("floor(2i)", ConstEvalErrorKind::TypeMismatch);
    expect_err("floor(true)", ConstEvalErrorKind::TypeMismatch);
    expect_err("round()", ConstEvalErrorKind::ArityMismatch);
    expect_err("floor(1.0f, 2.0f)", ConstEvalErrorKind::ArityMismatch);
    expect_err("saturate(1i)", ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn builtin_degrees_and_radians() {
    assert_eq!(
        eval("degrees(3.141592653589793)"),
        af(std::f64::consts::PI.to_degrees())
    );
    assert_eq!(eval("degrees(0.0)"), af(0.0));
    assert_eq!(
        eval("radians(180.0f)"),
        f32v(180.0f64.to_radians() as f32)
    );
    assert_eq!(
        eval("radians(vec2(0.0, 180.0))"),
        af_vec(&[0.0, 180.0f64.to_radians()])
    );
    assert_eq!(
        eval("degrees(vec2(0.0, 3.141592653589793))"),
        af_vec(&[0.0, std::f64::consts::PI.to_degrees()])
    );
    expect_err("degrees(180i)", ConstEvalErrorKind::TypeMismatch);
    expect_err("radians(true)", ConstEvalErrorKind::TypeMismatch);
    expect_err("degrees()", ConstEvalErrorKind::ArityMismatch);
}

// ---------------------------------------------------------------------------
// Builtins: sqrt, mix/step/smoothstep, geometry, all/any, bit operations
// ---------------------------------------------------------------------------

#[test]
fn builtin_sqrt_and_inverse_sqrt() {
    assert_eq!(eval("sqrt(9.0)"), af(3.0));
    assert_eq!(eval("sqrt(9)"), af(3.0));
    assert_eq!(eval("sqrt(0.0f)"), f32v(0.0));
    assert_eq!(eval("sqrt(2.0f)"), f32v(2.0f32.sqrt()));
    assert_eq!(eval("sqrt(4.0lf)"), f64v(2.0));
    assert_eq!(eval("sqrt(vec2(9.0, 16.0))"), af_vec(&[3.0, 4.0]));
    assert_eq!(eval("sqrt(vec2<f32>(9.0, 16.0))"), f32_vec(&[3.0, 4.0]));
    assert_eq!(eval("inverseSqrt(4.0f)"), f32v(0.5));
    assert_eq!(eval("inverseSqrt(1.0)"), af(1.0));
    assert_eq!(eval("inverseSqrt(0.25)"), af(2.0));
    assert_eq!(
        eval("inverseSqrt(vec2(4.0f, 16.0f))"),
        f32_vec(&[0.5, 0.25])
    );

    expect_err("sqrt(-1.0f)", ConstEvalErrorKind::NotRepresentable);
    expect_err("sqrt(-1.0)", ConstEvalErrorKind::NotRepresentable);
    expect_err("inverseSqrt(0.0f)", ConstEvalErrorKind::DivisionByZero);
    expect_err("inverseSqrt(-1.0)", ConstEvalErrorKind::NotRepresentable);
    expect_err("sqrt(4u)", ConstEvalErrorKind::TypeMismatch);
    expect_err("sqrt(4i)", ConstEvalErrorKind::TypeMismatch);
    expect_err("sqrt(true)", ConstEvalErrorKind::TypeMismatch);
    expect_err("sqrt(4.0f, 1.0f)", ConstEvalErrorKind::ArityMismatch);
}

#[test]
fn builtin_mix() {
    assert_eq!(eval("mix(1.0f, 3.0f, 0.5f)"), f32v(2.0));
    assert_eq!(eval("mix(1.0, 3.0, 0.5)"), af(2.0));
    assert_eq!(eval("mix(0.0f, 10.0f, 0.25f)"), f32v(2.5));
    assert_eq!(eval("mix(0.0, 10.0, 0.25)"), af(2.5));
    assert_eq!(eval("mix(1.0f, 3.0f, 2.0f)"), f32v(5.0));
    assert_eq!(
        eval("mix(vec2(0.0, 2.0), vec2(10.0, 20.0), 0.5)"),
        af_vec(&[5.0, 11.0])
    );
    assert_eq!(
        eval("mix(vec2<f32>(0.0, 2.0), vec2<f32>(10.0, 20.0), 0.5f)"),
        f32_vec(&[5.0, 11.0])
    );
    assert_eq!(
        eval("mix(vec2<f32>(0.0, 2.0), vec2<f32>(10.0, 20.0), vec2<f32>(0.5, 1.0))"),
        f32_vec(&[5.0, 20.0])
    );

    expect_err("mix(1.0f, 2.0f, 3.0f, 4.0f)", ConstEvalErrorKind::ArityMismatch);
    expect_err("mix(1.0f, 2.0f)", ConstEvalErrorKind::ArityMismatch);
    expect_err("mix(1i, 2i, 1i)", ConstEvalErrorKind::TypeMismatch);
    expect_err(
        "mix(vec2(1.0, 2.0), vec2(3.0, 4.0), vec2(0.5, 0.5, 0.5))",
        ConstEvalErrorKind::TypeMismatch,
    );
    expect_err(
        "mix(1.0, 2.0, vec2(0.5, 0.5))",
        ConstEvalErrorKind::TypeMismatch,
    );
    expect_err(
        "mix(vec2(1.0, 2.0), vec3(3.0, 4.0, 5.0), 0.5)",
        ConstEvalErrorKind::TypeMismatch,
    );
}

#[test]
fn builtin_step() {
    assert_eq!(eval("step(0.5f, 0.75f)"), f32v(1.0));
    assert_eq!(eval("step(0.5f, 0.25f)"), f32v(0.0));
    assert_eq!(eval("step(0.5f, 0.5f)"), f32v(1.0));
    assert_eq!(eval("step(0.0, 2.0)"), af(1.0));
    assert_eq!(eval("step(1, 2)"), af(1.0));
    assert_eq!(eval("step(vec2(0.5, 1.5), vec2(1.0, 1.0))"), af_vec(&[1.0, 0.0]));
    assert_eq!(
        eval("step(0.5f, vec2<f32>(0.25, 0.75))"),
        f32_vec(&[0.0, 1.0])
    );
    assert_eq!(
        eval("step(vec2<f32>(0.5, 0.5), vec2<f32>(0.5, 0.4))"),
        f32_vec(&[1.0, 0.0])
    );

    expect_err("step(0.5f)", ConstEvalErrorKind::ArityMismatch);
    expect_err("step(vec2(0.5, 0.5), 1.0f)", ConstEvalErrorKind::TypeMismatch);
    expect_err("step(vec2(0.5, 0.5), vec3(1.0, 1.0, 1.0))", ConstEvalErrorKind::TypeMismatch);
    expect_err("step(true, 1.0)", ConstEvalErrorKind::TypeMismatch);
    expect_err("step(1i, 2i)", ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn builtin_smoothstep() {
    assert_eq!(eval("smoothstep(0.0, 1.0, 0.5)"), af(0.5));
    assert_eq!(eval("smoothstep(0.0f, 1.0f, 0.25f)"), f32v(0.15625));
    assert_eq!(eval("smoothstep(0.0f, 1.0f, -1.0f)"), f32v(0.0));
    assert_eq!(eval("smoothstep(0.0f, 1.0f, 2.0f)"), f32v(1.0));
    assert_eq!(eval("smoothstep(0.0f, 1.0f, 0.0f)"), f32v(0.0));
    assert_eq!(eval("smoothstep(0.0f, 1.0f, 1.0f)"), f32v(1.0));
    assert_eq!(
        eval("smoothstep(0.0, 1.0, vec2(0.25, 0.5))"),
        af_vec(&[0.15625, 0.5])
    );
    assert_eq!(
        eval("smoothstep(vec2(0.0, 0.0), vec2(1.0, 2.0), vec2(0.5, 1.0))"),
        af_vec(&[0.5, 0.5])
    );

    expect_err("smoothstep(0.0, 1.0)", ConstEvalErrorKind::ArityMismatch);
    expect_err(
        "smoothstep(1.0, 1.0, 0.5)",
        ConstEvalErrorKind::DivisionByZero,
    );
    expect_err(
        "smoothstep(0i, 1i, 0.5f)",
        ConstEvalErrorKind::TypeMismatch,
    );
    expect_err(
        "smoothstep(vec2(0.0, 0.0), vec2(1.0, 1.0), 0.5)",
        ConstEvalErrorKind::TypeMismatch,
    );
    expect_err("smoothstep(true, false, true)", ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn builtin_dot_length_distance() {
    assert_eq!(
        eval("dot(vec2<f32>(1.0, 2.0), vec2<f32>(3.0, 4.0))"),
        f32v(11.0)
    );
    assert_eq!(eval("dot(vec2(1.0, 2.0), vec2(3.0, 4.0))"), af(11.0));
    assert_eq!(eval("dot(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0))"), af(0.0));
    assert_eq!(eval("length(vec2(3.0, 4.0))"), af(5.0));
    assert_eq!(eval("length(vec2<f32>(3.0, 4.0))"), f32v(5.0));
    assert_eq!(eval("length(3.0f)"), f32v(3.0));
    assert_eq!(eval("length(-3.0f)"), f32v(3.0));
    assert_eq!(eval("length(vec3(1.0, 2.0, 2.0))"), af(3.0));
    assert_eq!(eval("length(vec2(0.0, 0.0))"), af(0.0));
    assert_eq!(
        eval("distance(vec2<f32>(0.0, 0.0), vec2<f32>(3.0, 4.0))"),
        f32v(5.0)
    );
    assert_eq!(eval("distance(1.0f, 4.0f)"), f32v(3.0));
    assert_eq!(eval("distance(vec2(1.0, 1.0), vec2(1.0, 1.0))"), af(0.0));

    // Integer vectors keep their integer element type (WGSL dot -> T).
    assert_eq!(eval("dot(vec2(1, 2), vec2(3, 4))"), ai(11));
    assert_eq!(eval("dot(vec3(1, 2, 3), vec3(4, 5, 6))"), ai(32));
    assert_eq!(eval("dot(vec2(1i, 2i), vec2(3i, 4i))"), i32v(11));
    assert_eq!(eval("dot(vec2(1u, 2u), vec2(3u, 4u))"), u32v(11));
    assert_eq!(eval("dot(vec2(1i, 2i), vec2(3, 4))"), i32v(11));
    assert_eq!(eval("dot(vec2(1u, 2u), vec2(3, 4))"), u32v(11));
    assert_eq!(eval("dot(vec2(1.0, 2.0), vec2(3, 4))"), af(11.0));
    assert_eq!(
        eval("dot(vec2<f64>(1.0, 2.0), vec2<f64>(3.0, 4.0))"),
        f64v(11.0)
    );
    expect_err(
        "dot(vec2(2147483647i, 1i), vec2(1i, 1i))",
        ConstEvalErrorKind::Overflow,
    );
    expect_err(
        "dot(vec2(0xffffffffu, 1u), vec2(2u, 1u))",
        ConstEvalErrorKind::Overflow,
    );
    expect_err("dot(vec2(1i, 2i), vec2(3u, 4u))", ConstEvalErrorKind::TypeMismatch);
    expect_err("dot(vec2(true, false), vec2(true, false))", ConstEvalErrorKind::TypeMismatch);
    expect_err("dot(1.0, 2.0)", ConstEvalErrorKind::TypeMismatch);
    expect_err("dot(vec2(1.0, 2.0), vec3(1.0, 2.0, 3.0))", ConstEvalErrorKind::TypeMismatch);
    expect_err("dot(vec2(1.0, 2.0))", ConstEvalErrorKind::ArityMismatch);
    expect_err("length(vec2(1i, 2i))", ConstEvalErrorKind::TypeMismatch);
    expect_err("length()", ConstEvalErrorKind::ArityMismatch);
    expect_err("distance(vec2(1.0, 2.0), vec3(1.0, 2.0, 3.0))", ConstEvalErrorKind::TypeMismatch);
    expect_err("distance(vec2(1i, 2i), vec2(3i, 4i))", ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn builtin_normalize_and_cross() {
    assert_eq!(eval("normalize(vec2(3.0, 4.0))"), af_vec(&[0.6, 0.8]));
    assert_eq!(
        eval("normalize(vec2<f32>(3.0, 4.0))"),
        f32_vec(&[0.6f32, 0.8f32])
    );
    assert_eq!(
        eval("normalize(vec3(0.0, 3.0, 4.0))"),
        af_vec(&[0.0, 0.6, 0.8])
    );
    assert_eq!(
        eval("cross(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0))"),
        f32_vec(&[0.0, 0.0, 1.0])
    );
    assert_eq!(
        eval("cross(vec3(1.0, 2.0, 3.0), vec3(4.0, 5.0, 6.0))"),
        af_vec(&[-3.0, 6.0, -3.0])
    );
    assert_eq!(
        eval("cross(vec3(1.0, 0.0, 0.0), vec3(1.0, 0.0, 0.0))"),
        af_vec(&[0.0, 0.0, 0.0])
    );

    expect_err("normalize(vec2(0.0, 0.0))", ConstEvalErrorKind::DivisionByZero);
    expect_err("normalize(1.0f)", ConstEvalErrorKind::TypeMismatch);
    expect_err("normalize(vec2(1i, 2i))", ConstEvalErrorKind::TypeMismatch);
    expect_err("normalize()", ConstEvalErrorKind::ArityMismatch);
    expect_err(
        "cross(vec2<f32>(1.0, 2.0), vec2<f32>(3.0, 4.0))",
        ConstEvalErrorKind::TypeMismatch,
    );
    expect_err(
        "cross(vec3(1i, 0i, 0i), vec3(0i, 1i, 0i))",
        ConstEvalErrorKind::TypeMismatch,
    );
    expect_err("cross(vec3(1.0, 0.0, 0.0))", ConstEvalErrorKind::ArityMismatch);
}

#[test]
fn builtin_all_and_any() {
    assert_eq!(eval("all(vec3(true, true, true))"), boolv(true));
    assert_eq!(eval("all(vec3(true, false, true))"), boolv(false));
    assert_eq!(eval("any(vec2(false, true))"), boolv(true));
    assert_eq!(eval("any(vec2(false, false))"), boolv(false));
    assert_eq!(eval("all(true)"), boolv(true));
    assert_eq!(eval("all(false)"), boolv(false));
    assert_eq!(eval("any(true)"), boolv(true));
    assert_eq!(eval("any(false)"), boolv(false));

    expect_err("all(1)", ConstEvalErrorKind::TypeMismatch);
    expect_err("any(vec2(true, 1))", ConstEvalErrorKind::TypeMismatch);
    expect_err("all()", ConstEvalErrorKind::ArityMismatch);
    expect_err("any(true, false)", ConstEvalErrorKind::ArityMismatch);
}

#[test]
fn builtin_count_one_bits_and_reverse_bits() {
    assert_eq!(eval("countOneBits(0xf0f0u)"), u32v(8));
    assert_eq!(eval("countOneBits(-1i)"), i32v(32));
    assert_eq!(eval("countOneBits(0)"), ai(0));
    assert_eq!(eval("countOneBits(0xfffffffffffffffflu)"), u64v(64));
    assert_eq!(eval("countOneBits(vec2(0u, 7u))"), u32_vec(&[0, 3]));
    assert_eq!(eval("reverseBits(1u)"), u32v(0x80000000));
    assert_eq!(eval("reverseBits(0x80000000u)"), u32v(1));
    assert_eq!(eval("reverseBits(1i)"), i32v(i32::MIN));
    assert_eq!(eval("reverseBits(1)"), ai(i64::MIN));
    assert_eq!(
        eval("reverseBits(vec2(1u, 2u))"),
        u32_vec(&[0x80000000, 0x40000000])
    );
    assert_eq!(eval("reverseBits(0x8000000000000000lu)"), u64v(1));

    expect_err("countOneBits(1.0f)", ConstEvalErrorKind::TypeMismatch);
    expect_err("reverseBits(true)", ConstEvalErrorKind::TypeMismatch);
    expect_err("countOneBits()", ConstEvalErrorKind::ArityMismatch);
    expect_err("countOneBits(1u, 2u)", ConstEvalErrorKind::ArityMismatch);
}

#[test]
fn unsupported_and_unknown_calls() {
    for source in [
        "sin(1.0)",
        "cos(1.0)",
        "exp(1.0f)",
        "pow(2.0, 3.0)",
        "extractBits(1u, 0u, 1u)",
        "arrayLength(vec2(1, 2))",
        "textureSample(t, s, v)",
        "atomicAdd(x, 1u)",
        "workgroupBarrier()",
    ] {
        expect_err(source, ConstEvalErrorKind::Unsupported);
    }
    for source in [
        "frobnicate(1)",
        "my_function()",
        "my_function(1, 2, 3)",
    ] {
        expect_err(source, ConstEvalErrorKind::NonConstExpression);
    }
    expect_err("(1)(2)", ConstEvalErrorKind::NonConstExpression);
    expect_err("array<f32, 4>(1.0)", ConstEvalErrorKind::Unsupported);
    expect_err("mat2x2<f32>(1.0)", ConstEvalErrorKind::Unsupported);
}

// ---------------------------------------------------------------------------
// Module-level constants: order, dependencies, typing
// ---------------------------------------------------------------------------

#[test]
fn module_forward_references_and_dependency_chains() {
    let source = "const C = B + 1;\nconst B = A * 2;\nconst A = 5;\n";
    let constants = module_eval(source);
    assert_eq!(constants.get("A"), Some(&ai(5)));
    assert_eq!(constants.get("B"), Some(&ai(10)));
    assert_eq!(constants.get("C"), Some(&ai(11)));
    // Bindings are reported in module source order.
    assert_eq!(constants.consts.len(), 3);
    assert_eq!(constants.consts[0].name, "C");
    assert_eq!(constants.consts[1].name, "B");
    assert_eq!(constants.consts[2].name, "A");
    assert_eq!(constants.consts[0].value, ai(11));
    assert_eq!(constants.consts[1].span.text(source), "const B = A * 2");
    assert_eq!(constants.overrides.len(), 0);
    assert_eq!(constants.asserts_checked, 0);
    assert_eq!(constants.env.len(), 3);

    let chain = module_eval("const A = B + 1; const B = C + 1; const C = 1;");
    assert_eq!(chain.get("A"), Some(&ai(3)));
    assert_eq!(chain.get("B"), Some(&ai(2)));
    assert_eq!(chain.get("C"), Some(&ai(1)));

    let mixed = module_eval("const N: u32 = 4; const M = N * 2u; const F: u64 = 8;");
    assert_eq!(mixed.get("N"), Some(&u32v(4)));
    assert_eq!(mixed.get("M"), Some(&u32v(8)));
    assert_eq!(mixed.get("F"), Some(&u64v(8)));
}

#[test]
fn module_untyped_const_keeps_inferred_abstract_type() {
    let source = "const N = 4;\nconst F = 2.5;\nconst V = vec2(1, 2);\nconst B = true;\n";
    let constants = module_eval(source);
    assert_eq!(constants.get("N"), Some(&ai(4)));
    assert_eq!(constants.get("F"), Some(&af(2.5)));
    assert_eq!(constants.get("V"), Some(&ai_vec(&[1, 2])));
    assert_eq!(constants.get("B"), Some(&boolv(true)));
    assert_eq!(constants.binding("N").unwrap().ty, ConstType::scalar(ConstScalar::AbstractInt));
    assert_eq!(constants.binding("F").unwrap().ty, ConstType::scalar(ConstScalar::AbstractFloat));
    assert_eq!(
        constants.binding("V").unwrap().ty,
        ConstType::vector(2, ConstScalar::AbstractInt)
    );
    assert_eq!(
        constants.env.get("N"),
        Some(&ai(4)),
    );
    // Abstract constants remain usable as concrete typed values later.
    let env = constants.env;
    assert_eq!(eval_with("N + 1u", &env), u32v(5));
    assert_eq!(eval_with("F + 0.5f", &env), f32v(3.0));
    assert_eq!(eval_with("V + vec2<f32>(0.5, 0.5)", &env), f32_vec(&[1.5, 2.5]));
}

#[test]
fn module_typed_const_initializers_are_implicitly_converted() {
    let source = r#"
const N: u32 = 4;
const M: i32 = 5;
const F: f32 = 1;
const G: f32 = 2.5;
const B: bool = true;
const V: vec3<f32> = vec3(1, 2, 3);
const D: f64 = 2.5;
const H: f16 = 1.5;
const I: i64 = 7;
const U: u64 = 8;
const W: vec2<u32> = vec2(1, 2);
"#;
    let constants = module_eval(source);
    assert_eq!(constants.get("N"), Some(&u32v(4)));
    assert_eq!(constants.get("M"), Some(&i32v(5)));
    assert_eq!(constants.get("F"), Some(&f32v(1.0)));
    assert_eq!(constants.get("G"), Some(&f32v(2.5)));
    assert_eq!(constants.get("B"), Some(&boolv(true)));
    assert_eq!(constants.get("V"), Some(&f32_vec(&[1.0, 2.0, 3.0])));
    assert_eq!(constants.get("D"), Some(&f64v(2.5)));
    assert_eq!(constants.get("H"), Some(&ConstValue::f16(F16::from_f32(1.5))));
    assert_eq!(constants.get("I"), Some(&i64v(7)));
    assert_eq!(constants.get("U"), Some(&u64v(8)));
    assert_eq!(constants.get("W"), Some(&u32_vec(&[1, 2])));
    assert_eq!(
        constants.binding("N").unwrap().ty,
        ConstType::scalar(ConstScalar::U32)
    );
    assert_eq!(
        constants.binding("V").unwrap().ty,
        ConstType::vector(3, ConstScalar::F32)
    );
    assert_eq!(
        constants.binding("W").unwrap().ty,
        ConstType::vector(2, ConstScalar::U32)
    );
    assert_eq!(constants.binding("B").unwrap().ty, ConstType::scalar(ConstScalar::Bool));
}

#[test]
fn module_typed_initializers_reject_non_implicit_conversions() {
    expect_module_err("const X: u32 = -1;", ConstEvalErrorKind::NotRepresentable);
    expect_module_err("const X: i32 = 4294967295;", ConstEvalErrorKind::NotRepresentable);
    expect_module_err("const X: f32 = 1e40;", ConstEvalErrorKind::NotRepresentable);
    expect_module_err("const X: f16 = 70000;", ConstEvalErrorKind::NotRepresentable);
    expect_module_err("const X: bool = 1;", ConstEvalErrorKind::TypeMismatch);
    expect_module_err("const X: u32 = 4i;", ConstEvalErrorKind::TypeMismatch);
    expect_module_err("const X: f32 = 1.0lf;", ConstEvalErrorKind::TypeMismatch);
    expect_module_err("const X: f64 = 1.0f;", ConstEvalErrorKind::TypeMismatch);
    expect_module_err("const X: i32 = 1.0;", ConstEvalErrorKind::TypeMismatch);
    expect_module_err("const X: vec3<f32> = vec3(1, 2);", ConstEvalErrorKind::TypeMismatch);
    expect_module_err("const X: vec2<f32> = vec3(1.0, 2.0, 3.0);", ConstEvalErrorKind::TypeMismatch);
    expect_module_err("const X: Vec = 1;", ConstEvalErrorKind::UnknownType);
    expect_module_err("const X: array<f32, 4> = 1;", ConstEvalErrorKind::Unsupported);
}

#[test]
fn module_duplicate_declarations_are_rejected() {
    let source = "const A = 1;\nconst A = 2;\n";
    let error = expect_module_err(source, ConstEvalErrorKind::DuplicateDeclaration);
    assert_eq!(error.span.text(source), "A");
    assert_eq!(error.position(source).line, 2);
    assert!(error.message.contains("A"));

    expect_module_err("const A = 1; override A = 2;", ConstEvalErrorKind::DuplicateDeclaration);
    expect_module_err("override A = 1; const A = 2;", ConstEvalErrorKind::DuplicateDeclaration);
    expect_module_err("override A = 1; override A = 2;", ConstEvalErrorKind::DuplicateDeclaration);
    let alias_source = "alias A = i32;\nalias A = u32;\n";
    let error = expect_module_err(alias_source, ConstEvalErrorKind::DuplicateDeclaration);
    assert_eq!(error.span.text(alias_source), "A");
    assert_eq!(error.position(alias_source).line, 2);

    // Distinct names (const, override, alias) may coexist without conflict.
    let ok = module_eval("const A = 1; override B: u32 = 2u; alias C = f32; const D = C(1);");
    assert_eq!(ok.get("A"), Some(&ai(1)));
    assert_eq!(ok.get("B"), Some(&u32v(2)));
    assert_eq!(ok.get("D"), Some(&f32v(1.0)));
}

// ---------------------------------------------------------------------------
// Overrides: defaults, supplied values, unresolved overrides
// ---------------------------------------------------------------------------

#[test]
fn module_override_initializers_are_defaults() {
    let source = r#"
override WG: u32 = 8u;
const TILE = 4u;
const SIZE = WG * TILE;
"#;
    let constants = module_eval(source);
    assert_eq!(constants.get("WG"), Some(&u32v(8)));
    assert_eq!(constants.get("SIZE"), Some(&u32v(32)));
    assert_eq!(constants.overrides.len(), 1);
    assert_eq!(constants.overrides[0].name, "WG");
    assert!(constants.overrides[0].is_override);
    assert_eq!(
        constants.overrides[0].ty,
        ConstType::scalar(ConstScalar::U32)
    );
    assert_eq!(constants.overrides[0].span.text(source), "override WG: u32 = 8u");
    assert_eq!(constants.binding("WG").unwrap().is_override, true);
    assert_eq!(constants.binding("SIZE").unwrap().is_override, false);

    // A supplied override value wins over the initializer.
    let supplied = ConstEnv::new().with("WG", u32v(16));
    let constants = module_eval_with(source, &supplied);
    assert_eq!(constants.get("WG"), Some(&u32v(16)));
    assert_eq!(constants.get("SIZE"), Some(&u32v(64)));
    assert_eq!(constants.overrides[0].value, u32v(16));

    // Abstract and i32 supplied values are implicitly converted to the
    // declared u32 type.
    let abstract_supplied = ConstEnv::new().with("WG", ai(16));
    let constants = module_eval_with(source, &abstract_supplied);
    assert_eq!(constants.get("WG"), Some(&u32v(16)));
    assert_eq!(constants.get("SIZE"), Some(&u32v(64)));
}

#[test]
fn module_supplied_override_values_are_type_checked() {
    let source = "override WG: u32 = 8u; const SIZE = WG * 2u;";
    let wrong = ConstEnv::new().with("WG", i32v(16));
    let error = module_err_with(source, &wrong);
    assert_eq!(error.kind, ConstEvalErrorKind::TypeMismatch);
    let error = module_err_with(source, &ConstEnv::new().with("WG", f32v(16.0)));
    assert_eq!(error.kind, ConstEvalErrorKind::TypeMismatch);
    let error = module_err_with(source, &ConstEnv::new().with("WG", ai(-1)));
    assert_eq!(error.kind, ConstEvalErrorKind::NotRepresentable);

    // Extra entries in the override environment are ignored.
    let extras = ConstEnv::new()
        .with("WG", u32v(2))
        .with("NOT_AN_OVERRIDE", i32v(99));
    let constants = module_eval_with(source, &extras);
    assert_eq!(constants.get("WG"), Some(&u32v(2)));
    assert_eq!(constants.get("SIZE"), Some(&u32v(4)));
    assert_eq!(constants.get("NOT_AN_OVERRIDE"), None);
}

#[test]
fn module_override_without_initializer_is_unresolved_until_supplied() {
    let source = "override COUNT: u32;\nconst ONE = 1;\n";
    let constants = module_eval(source);
    assert_eq!(constants.get("COUNT"), None);
    assert_eq!(constants.unresolved_overrides, vec!["COUNT"]);
    assert_eq!(constants.overrides.len(), 0);
    assert_eq!(constants.binding("COUNT"), None);
    assert_eq!(constants.get("ONE"), Some(&ai(1)));

    let supplied = ConstEnv::new().with("COUNT", u32v(5));
    let constants = module_eval_with(source, &supplied);
    assert_eq!(constants.get("COUNT"), Some(&u32v(5)));
    assert_eq!(constants.unresolved_overrides.len(), 0);
    assert_eq!(constants.overrides.len(), 1);
    assert_eq!(constants.overrides[0].span.text(source), "override COUNT: u32");

    // Referencing a valueless override is an error at the identifier.
    let dependent = "override COUNT: u32;\nconst TWICE = COUNT * 2u;\n";
    let error = expect_module_err(dependent, ConstEvalErrorKind::MissingOverrideValue);
    assert_eq!(error.span.text(dependent), "COUNT");
    assert_eq!(error.position(dependent).line, 2);
    assert!(error.message.contains("COUNT"));

    let supplied = ConstEnv::new().with("COUNT", u32v(5));
    let constants = module_eval_with(dependent, &supplied);
    assert_eq!(constants.get("TWICE"), Some(&u32v(10)));
}

#[test]
fn module_untyped_overrides_are_materialized_to_concrete_types() {
    let source = "override N = 4;\noverride F = 2.5;\noverride V = vec2(1, 2);\n";
    let constants = module_eval(source);
    assert_eq!(constants.get("N"), Some(&i32v(4)));
    assert_eq!(constants.get("F"), Some(&f32v(2.5)));
    assert_eq!(constants.get("V"), Some(&i32_vec(&[1, 2])));
    assert_eq!(constants.binding("N").unwrap().ty, ConstType::scalar(ConstScalar::I32));
    assert_eq!(constants.binding("F").unwrap().ty, ConstType::scalar(ConstScalar::F32));
    assert_eq!(
        constants.binding("V").unwrap().ty,
        ConstType::vector(2, ConstScalar::I32)
    );

    expect_module_err("override BIG = 4294967296;", ConstEvalErrorKind::NotRepresentable);
    expect_module_err("override F = 1e40;", ConstEvalErrorKind::NotRepresentable);

    // A supplied value for an untyped override is materialized too, but keeps
    // an already-concrete type.
    let supplied = ConstEnv::new().with("N", u32v(9));
    let constants = module_eval_with("override N = 4;", &supplied);
    assert_eq!(constants.get("N"), Some(&u32v(9)));
    assert_eq!(constants.binding("N").unwrap().ty, ConstType::scalar(ConstScalar::U32));
    let abstract_supplied = ConstEnv::new().with("N", ai(9));
    let constants = module_eval_with("override N = 4;", &abstract_supplied);
    assert_eq!(constants.get("N"), Some(&i32v(9)));
}

#[test]
fn supplied_override_value_skips_the_default_initializer() {
    let source = "override BAD: u32 = 1 / 0;\nconst OK = 1;\n";
    let error = module_err(source);
    assert_eq!(error.kind, ConstEvalErrorKind::DivisionByZero);
    let supplied = ConstEnv::new().with("BAD", u32v(3));
    let constants = module_eval_with(source, &supplied);
    assert_eq!(constants.get("BAD"), Some(&u32v(3)));
    assert_eq!(constants.get("OK"), Some(&ai(1)));
    assert_eq!(constants.overrides.len(), 1);
}

#[test]
fn supplied_overrides_only_apply_to_override_declarations() {
    let source = "const N = 1;\noverride M: u32 = 2u;\n";
    let supplied = ConstEnv::new()
        .with("N", u32v(9))
        .with("M", u32v(4));
    let constants = module_eval_with(source, &supplied);
    assert_eq!(constants.get("N"), Some(&ai(1)));
    assert_eq!(constants.get("M"), Some(&u32v(4)));
}

#[test]
fn module_same_concrete_type_annotations_are_accepted() {
    let constants = module_eval(
        "const N: u32 = 4u;\nconst M: u32 = N;\nconst B: bool = true;\nconst C: bool = B;\n",
    );
    assert_eq!(constants.get("M"), Some(&u32v(4)));
    assert_eq!(constants.get("C"), Some(&boolv(true)));
}

#[test]
fn module_override_cycle_is_a_dependency_cycle() {
    let source = "override A: u32 = B;\noverride B: u32 = A;\n";
    let error = expect_module_err(source, ConstEvalErrorKind::DependencyCycle);
    assert!(error.message.contains("A -> B -> A"), "{}", error.message);
    assert_eq!(error.span.text(source), "A");
    assert_eq!(error.position(source).line, 2);
    let supplied = ConstEnv::new().with("A", u32v(1)).with("B", u32v(2));
    let constants = module_eval_with(source, &supplied);
    assert_eq!(constants.get("A"), Some(&u32v(1)));
    assert_eq!(constants.get("B"), Some(&u32v(2)));
}

// ---------------------------------------------------------------------------
// Module errors: cycles, unknown identifiers, non-constant references
// ---------------------------------------------------------------------------

#[test]
fn module_self_cycle_and_multi_name_cycles() {
    let source = "const A = A + 1;";
    let error = expect_module_err(source, ConstEvalErrorKind::DependencyCycle);
    assert!(error.message.contains("A -> A"), "{}", error.message);
    assert_eq!(error.span.text(source), "A");
    assert_eq!(error.position(source).line, 1);

    let source = "const A = B + 1;\nconst B = A + 1;\n";
    let error = expect_module_err(source, ConstEvalErrorKind::DependencyCycle);
    assert!(error.message.contains("A -> B -> A"), "{}", error.message);
    assert_eq!(error.span.text(source), "A");
    assert_eq!(error.span.start, source.rfind("A + 1").unwrap());
    assert_eq!(error.position(source).line, 2);

    let source = "const A = B;\nconst B = C;\nconst C = A;\n";
    let error = expect_module_err(source, ConstEvalErrorKind::DependencyCycle);
    assert!(error.message.contains("A -> B -> C -> A"), "{}", error.message);
    assert_eq!(error.span.text(source), "A");
    assert_eq!(error.position(source).line, 3);

    let source = "const OK = 1;\nconst A = B;\nconst B = C;\nconst C = A;\n";
    let error = expect_module_err(source, ConstEvalErrorKind::DependencyCycle);
    assert_eq!(error.position(source).line, 4);
    assert!(error.message.contains("A -> B -> C -> A"), "{}", error.message);

    // A cycle reached through a callee identifier is still a cycle.
    let error = expect_module_err("const A = A(1);", ConstEvalErrorKind::DependencyCycle);
    assert!(error.message.contains("A -> A"), "{}", error.message);
}

#[test]
fn module_unknown_identifiers_report_identifier_spans() {
    let source = "const A = 1;\nconst B = A + MISSING;\n";
    let error = expect_module_err(source, ConstEvalErrorKind::UnknownIdentifier);
    assert_eq!(error.span.text(source), "MISSING");
    assert_eq!(error.span.start, source.find("MISSING").unwrap());
    assert_eq!(error.position(source).line, 2);
    assert_eq!(error.position(source).column, 15);
    assert!(error.message.contains("MISSING"));

    let error = expect_module_err("const A = B;", ConstEvalErrorKind::UnknownIdentifier);
    assert_eq!(error.span.text("const A = B;"), "B");

    let error = expect_module_err(
        "const_assert NOPE > 0;",
        ConstEvalErrorKind::UnknownIdentifier,
    );
    assert_eq!(error.span.text("const_assert NOPE > 0;"), "NOPE");
}

#[test]
fn module_non_constant_references_are_rejected() {
    let source = "var<private> counter: i32 = 0;\nconst A = counter;\n";
    let error = expect_module_err(source, ConstEvalErrorKind::NonConstExpression);
    assert_eq!(error.span.text(source), "counter");
    assert_eq!(error.position(source).line, 2);
    assert!(error.message.contains("counter"));
    assert!(error.message.contains("module-scope var"));

    let source = "fn helper() -> i32 { return 1; }\nconst A = helper();\n";
    let error = expect_module_err(source, ConstEvalErrorKind::NonConstExpression);
    assert_eq!(error.span.text(source), "helper");
    assert!(error.message.contains("function"));

    let source = "fn helper() -> i32 { return 1; }\nconst A = helper(1, 2);\n";
    let error = expect_module_err(source, ConstEvalErrorKind::NonConstExpression);
    assert_eq!(error.span.text(source), "helper");

    let source = "struct S { x: i32 }\nconst A = S;\n";
    let error = expect_module_err(source, ConstEvalErrorKind::NonConstExpression);
    assert_eq!(error.span.text(source), "S");
    assert!(error.message.contains("struct"));

    let source = "struct S { x: i32 }\nconst A = S(1);\n";
    let error = expect_module_err(source, ConstEvalErrorKind::NonConstExpression);
    assert_eq!(error.span.text(source), "S");

    let source = "var<private> g: i32 = 1;\nconst_assert g > 0;\n";
    let error = expect_module_err(source, ConstEvalErrorKind::NonConstExpression);
    assert_eq!(error.span.text(source), "g");

    // A call to an unknown name in a const initializer is non-constant too.
    let source = "const A = missing(1);";
    let error = expect_module_err(source, ConstEvalErrorKind::NonConstExpression);
    assert_eq!(error.span.text(source), "missing(1)");
    assert!(error.message.contains("missing"));

    // Merely reading pointers is not constant either.
    let source = "var<private> g: i32 = 1;\nconst A = g + 1;\n";
    let error = expect_module_err(source, ConstEvalErrorKind::NonConstExpression);
    assert_eq!(error.span.text(source), "g");
}

// ---------------------------------------------------------------------------
// Module const_assert, aliases and bindings
// ---------------------------------------------------------------------------

#[test]
fn module_const_assert_checks() {
    let constants = module_eval("const N = 4;\nconst_assert N > 0;\n");
    assert_eq!(constants.asserts_checked, 1);
    assert_eq!(constants.get("N"), Some(&ai(4)));

    // const_assert may refer to constants declared later in the module.
    let constants = module_eval("const_assert N == 4;\nconst N = 4;\n");
    assert_eq!(constants.asserts_checked, 1);

    let constants = module_eval("const_assert true;\nconst_assert 1 < 2;\nconst_assert all(vec2(true, true));");
    assert_eq!(constants.asserts_checked, 3);

    let source = "const N = 4;\nconst_assert N < 0;\n";
    let error = expect_module_err(source, ConstEvalErrorKind::ConstAssertFailed);
    assert_eq!(error.span.text(source), "const_assert N < 0");
    assert_eq!(error.position(source).line, 2);
    assert!(error.message.contains("const_assert"));

    let error = expect_module_err("const_assert 1;", ConstEvalErrorKind::TypeMismatch);
    assert_eq!(error.span.text("const_assert 1;"), "1");
    let error = expect_module_err(
        "const_assert vec2(true, false);",
        ConstEvalErrorKind::TypeMismatch,
    );
    assert_eq!(error.span.text("const_assert vec2(true, false);"), "vec2(true, false)");
    expect_module_err("const N = 4; const_assert N;", ConstEvalErrorKind::TypeMismatch);

    let source = "override N: u32;\nconst_assert N > 0u;\n";
    let error = expect_module_err(source, ConstEvalErrorKind::MissingOverrideValue);
    assert_eq!(error.span.text(source), "N");
    let supplied = ConstEnv::new().with("N", u32v(2));
    let constants = module_eval_with(source, &supplied);
    assert_eq!(constants.asserts_checked, 1);
    let supplied = ConstEnv::new().with("N", u32v(0));
    let error = module_err_with(source, &supplied);
    assert_eq!(error.kind, ConstEvalErrorKind::ConstAssertFailed);

    // Function-local const_assert statements are not visited.
    let constants = module_eval("fn f() { const_assert false; } const N = 1;");
    assert_eq!(constants.asserts_checked, 0);
    assert_eq!(constants.get("N"), Some(&ai(1)));
}

#[test]
fn module_scalar_and_vector_aliases_resolve() {
    let source = r#"
alias Scalar = f32;
alias Vec3 = vec3<Scalar>;
alias Int = i32;
const ONE: Scalar = 1;
const AXIS: Vec3 = Vec3(1, 0, 0);
const FOUR = Int(4);
const SPLAT = Vec3(2.0);
"#;
    let constants = module_eval(source);
    assert_eq!(constants.get("ONE"), Some(&f32v(1.0)));
    assert_eq!(constants.get("AXIS"), Some(&f32_vec(&[1.0, 0.0, 0.0])));
    assert_eq!(constants.get("FOUR"), Some(&i32v(4)));
    assert_eq!(constants.get("SPLAT"), Some(&f32_vec(&[2.0, 2.0, 2.0])));
    assert_eq!(
        constants.env.get_alias("Scalar"),
        Some(ConstType::scalar(ConstScalar::F32))
    );
    assert_eq!(
        constants.env.get_alias("Vec3"),
        Some(ConstType::vector(3, ConstScalar::F32))
    );
    assert_eq!(
        constants.env.get_alias("Int"),
        Some(ConstType::scalar(ConstScalar::I32))
    );
    let mut names = constants.env.alias_names();
    names.sort();
    assert_eq!(names, vec!["Int", "Scalar", "Vec3"]);

    // Alias chains resolve in either declaration order.
    let constants = module_eval("alias A = B; alias B = vec2<f32>; const V = A(1.0, 2.0);");
    assert_eq!(constants.get("V"), Some(&f32_vec(&[1.0, 2.0])));
    assert_eq!(
        constants.env.get_alias("A"),
        Some(ConstType::vector(2, ConstScalar::F32))
    );

    // An alias name is looked up before the shape-based matrix fallback.
    let constants = module_eval("alias mat_scale = f32; const X = mat_scale(2);");
    assert_eq!(constants.get("X"), Some(&f32v(2.0)));
    assert_eq!(
        constants.env.get_alias("mat_scale"),
        Some(ConstType::scalar(ConstScalar::F32))
    );
}

#[test]
fn module_alias_cycles_duplicates_and_unsupported_targets() {
    let source = "alias A = B;\nalias B = A;\n";
    let error = expect_module_err(source, ConstEvalErrorKind::DependencyCycle);
    assert!(error.message.contains("A -> B -> A"), "{}", error.message);
    assert_eq!(error.span.text(source), "A");
    assert_eq!(error.position(source).line, 2);

    let error = expect_module_err("alias A = A;", ConstEvalErrorKind::DependencyCycle);
    assert!(error.message.contains("A -> A"), "{}", error.message);

    // Aliases to non-scalar/vector types are ignored, so they are not usable
    // as constructors or const annotations.
    let error = expect_module_err(
        "alias Arr = array<f32, 4>;\nconst X: Arr = 1;",
        ConstEvalErrorKind::UnknownType,
    );
    assert_eq!(error.span.text("alias Arr = array<f32, 4>;\nconst X: Arr = 1;"), "Arr");
    expect_module_err(
        "alias Arr = array<f32, 4>;\nconst X = Arr(1);",
        ConstEvalErrorKind::NonConstExpression,
    );
    // An alias to an unknown named type is ignored as well.
    let constants = module_eval("alias UnknownAlias = SomeStruct; const X = 1;");
    assert_eq!(constants.get("X"), Some(&ai(1)));
    assert_eq!(constants.env.get_alias("UnknownAlias"), None);

    let error = expect_module_err(
        "alias V = vec3<f32>;\nalias W = V;\nconst X: W = 1;",
        ConstEvalErrorKind::TypeMismatch,
    );
    assert!(error.message.contains("vec3<f32>"));
    assert_eq!(error.kind, ConstEvalErrorKind::TypeMismatch);
}

#[test]
fn module_bindings_expose_names_values_types_and_spans() {
    let source = "const A = 1;\noverride B: u32 = 2u;\nconst C = A + 3;\n";
    let constants = module_eval(source);
    assert_eq!(constants.consts.len(), 2);
    assert_eq!(constants.overrides.len(), 1);
    assert_eq!(constants.consts[0].name, "A");
    assert_eq!(constants.consts[1].name, "C");
    assert_eq!(constants.overrides[0].name, "B");

    let a = constants.binding("A").unwrap();
    assert_eq!(a.value, ai(1));
    assert_eq!(a.ty, ConstType::scalar(ConstScalar::AbstractInt));
    assert_eq!(a.is_override, false);
    assert_eq!(a.span.text(source), "const A = 1");

    let b = constants.binding("B").unwrap();
    assert_eq!(b.value, u32v(2));
    assert_eq!(b.ty, ConstType::scalar(ConstScalar::U32));
    assert_eq!(b.is_override, true);
    assert_eq!(b.span.text(source), "override B: u32 = 2u");

    let c = constants.binding("C").unwrap();
    assert_eq!(c.value, ai(4));
    assert_eq!(c.is_override, false);
    assert_eq!(c.span.text(source), "const C = A + 3");

    assert_eq!(constants.binding("missing"), None);
    assert_eq!(constants.get("missing"), None);
    assert_eq!(constants.env.contains("A"), true);
    assert_eq!(constants.env.contains("B"), true);
    assert_eq!(constants.env.contains("C"), true);
    assert_eq!(constants.env.len(), 3);
}

#[test]
fn module_environment_can_drive_further_evaluation() {
    let source = r#"
const TILE = 16u;
const TILE_AREA = TILE * TILE;
override FACTOR: u32 = 2u;
const TOTAL: u32 = TILE_AREA * FACTOR;
"#;
    let constants = module_eval(source);
    let env = &constants.env;

    assert_eq!(eval_with("TOTAL / 4u", env), u32v(128));
    assert_eq!(eval_with("TILE_AREA + 1u", env), u32v(257));

    let array_ty = parse_type("array<f32, TILE_AREA>").unwrap();
    assert_eq!(eval_array_length(&array_ty, env).unwrap(), 256);

    let module = module_ok("@compute @workgroup_size(TILE / 4u, FACTOR) fn main() {}");
    let function = module.find_function("main").unwrap();
    let size = eval_function_workgroup_size(function, env).unwrap().unwrap();
    assert_eq!(size, WorkgroupSizeValue::new(4, 2, 1));
    assert_eq!(size.total(), 8);
}

// ---------------------------------------------------------------------------
// Array lengths
// ---------------------------------------------------------------------------

#[test]
fn eval_array_length_expr_accepts_any_positive_integer_type() {
    assert_eq!(eval_array_length_expr(&parse_expr("4"), &ConstEnv::new()).unwrap(), 4);
    assert_eq!(eval_array_length_expr(&parse_expr("2 + 2"), &ConstEnv::new()).unwrap(), 4);
    assert_eq!(eval_array_length_expr(&parse_expr("2u * 8u"), &ConstEnv::new()).unwrap(), 16);
    assert_eq!(eval_array_length_expr(&parse_expr("1u << 4u"), &ConstEnv::new()).unwrap(), 16);
    assert_eq!(eval_array_length_expr(&parse_expr("0x10"), &ConstEnv::new()).unwrap(), 16);
    assert_eq!(eval_array_length_expr(&parse_expr("16li"), &ConstEnv::new()).unwrap(), 16);
    assert_eq!(eval_array_length_expr(&parse_expr("16lu"), &ConstEnv::new()).unwrap(), 16);
    assert_eq!(eval_array_length_expr(&parse_expr("1i"), &ConstEnv::new()).unwrap(), 1);
    assert_eq!(
        eval_array_length_expr(&parse_expr("4294967295u"), &ConstEnv::new()).unwrap(),
        u32::MAX
    );
    let env = ConstEnv::new().with("N", u32v(5)).with("TILE", ai(16));
    assert_eq!(eval_array_length_expr(&parse_expr("N + 1"), &env).unwrap(), 6);
    assert_eq!(eval_array_length_expr(&parse_expr("TILE * 2"), &env).unwrap(), 32);
}

#[test]
fn eval_array_length_from_parsed_types() {
    let env = ConstEnv::new().with("N", u32v(8));
    assert_eq!(
        eval_array_length(&parse_type("array<f32, 4>").unwrap(), &env).unwrap(),
        4
    );
    assert_eq!(
        eval_array_length(&parse_type("array<vec4<f32>, 2 * 3>").unwrap(), &env).unwrap(),
        6
    );
    assert_eq!(
        eval_array_length(&parse_type("array<i32, N>").unwrap(), &env).unwrap(),
        8
    );
    assert_eq!(
        eval_array_length(&parse_type("array<u32, N / 2u>").unwrap(), &env).unwrap(),
        4
    );
}

#[test]
fn eval_array_length_errors() {
    let env = ConstEnv::new()
        .with("BIG", u64v(4294967296))
        .with("ZERO", u32v(0));

    for (source, kind, span_text) in [
        ("array<f32>", ConstEvalErrorKind::InvalidArrayLength, "array<f32>"),
        ("array<f32, 0>", ConstEvalErrorKind::InvalidArrayLength, "0"),
        ("array<f32, -1>", ConstEvalErrorKind::InvalidArrayLength, "-1"),
        ("array<f32, ZERO>", ConstEvalErrorKind::InvalidArrayLength, "ZERO"),
        ("array<f32, 1.5>", ConstEvalErrorKind::TypeMismatch, "1.5"),
        ("array<f32, true>", ConstEvalErrorKind::TypeMismatch, "true"),
        ("array<f32, 4294967296>", ConstEvalErrorKind::NotRepresentable, "4294967296"),
        ("array<f32, BIG>", ConstEvalErrorKind::NotRepresentable, "BIG"),
        ("f32", ConstEvalErrorKind::TypeMismatch, "f32"),
        ("vec3<f32>", ConstEvalErrorKind::TypeMismatch, "vec3<f32>"),
    ] {
        let ty = parse_type(source).unwrap();
        let error = match eval_array_length(&ty, &env) {
            Ok(value) => panic!("expected an error for {:?}, got {}", source, value),
            Err(error) => error,
        };
        assert_eq!(error.kind, kind, "source {:?}: {}", source, error.message);
        assert_eq!(error.span.text(source), span_text, "source {:?}", source);
        assert!(!error.message.is_empty());
    }

    let expr_error = eval_array_length_expr(&parse_expr("0u"), &ConstEnv::new())
        .expect_err("zero array length must be rejected");
    assert_eq!(expr_error.kind, ConstEvalErrorKind::InvalidArrayLength);
    assert_eq!(expr_error.span.text("0u"), "0u");
    let expr_error = eval_array_length_expr(&parse_expr("1.5"), &ConstEnv::new())
        .expect_err("float array length must be rejected");
    assert_eq!(expr_error.kind, ConstEvalErrorKind::TypeMismatch);
    let expr_error = eval_array_length_expr(&parse_expr("vec2(1, 2)"), &ConstEnv::new())
        .expect_err("vector array length must be rejected");
    assert_eq!(expr_error.kind, ConstEvalErrorKind::TypeMismatch);
}

// ---------------------------------------------------------------------------
// Workgroup sizes
// ---------------------------------------------------------------------------

fn module_function(source: &str, name: &str) -> Module {
    let module = module_ok(source);
    assert!(
        module.find_function(name).is_some(),
        "function {:?} not found in {:?}",
        name,
        source
    );
    module
}

fn eval_attr(source: &str, env: &ConstEnv) -> Result<WorkgroupSizeValue, ConstEvalError> {
    let module = module_ok(source);
    let function = module.find_function("main").unwrap();
    let attribute = function.attribute("workgroup_size").unwrap();
    eval_workgroup_size(attribute, env)
}

#[test]
fn eval_workgroup_size_defaults_and_totals() {
    let env = ConstEnv::new();
    let size = eval_attr("@compute @workgroup_size(8, 4, 2) fn main() {}", &env).unwrap();
    assert_eq!(size, WorkgroupSizeValue::new(8, 4, 2));
    assert_eq!(size.as_array(), [8, 4, 2]);
    assert_eq!(size.x, 8);
    assert_eq!(size.y, 4);
    assert_eq!(size.z, 2);
    assert_eq!(size.total(), 64);

    let size = eval_attr("@compute @workgroup_size(64) fn main() {}", &env).unwrap();
    assert_eq!(size, WorkgroupSizeValue::new(64, 1, 1));
    assert_eq!(size.total(), 64);

    let size = eval_attr("@compute @workgroup_size(8, 16) fn main() {}", &env).unwrap();
    assert_eq!(size, WorkgroupSizeValue::new(8, 16, 1));
    assert_eq!(size.total(), 128);

    let size = eval_attr("@compute @workgroup_size(0x10, 2 * 4) fn main() {}", &env).unwrap();
    assert_eq!(size, WorkgroupSizeValue::new(16, 8, 1));
}

#[test]
fn eval_workgroup_size_finds_attributes_on_functions() {
    let source = "@compute @workgroup_size(8, 4, 2) fn main() {}\n@vertex fn vs_main() {}";
    let module = module_function(source, "main");
    let main = module.find_function("main").unwrap();
    let vs = module.find_function("vs_main").unwrap();
    let env = ConstEnv::new();
    assert_eq!(
        eval_function_workgroup_size(main, &env).unwrap(),
        Some(WorkgroupSizeValue::new(8, 4, 2))
    );
    assert_eq!(eval_function_workgroup_size(vs, &env).unwrap(), None);

    // EntryPoint carries the parsed expressions; evaluate them directly.
    let entries = module.entry_points();
    let compute = entries[0].workgroup_size.as_ref().unwrap();
    let size = eval_workgroup_size_exprs(
        &compute.x,
        compute.y.as_ref(),
        compute.z.as_ref(),
        &env,
    )
    .unwrap();
    assert_eq!(size, WorkgroupSizeValue::new(8, 4, 2));

    let size = eval_workgroup_size_exprs(&parse_expr("4"), None, None, &env).unwrap();
    assert_eq!(size, WorkgroupSizeValue::new(4, 1, 1));
    let size = eval_workgroup_size_exprs(
        &parse_expr("4"),
        Some(&parse_expr("2u")),
        Some(&parse_expr("1 + 1")),
        &env,
    )
    .unwrap();
    assert_eq!(size, WorkgroupSizeValue::new(4, 2, 2));
}

#[test]
fn eval_workgroup_size_with_constants_and_overrides() {
    let source = r#"
const X = 8;
override Y: u32 = 4u;
const Z = X * 2;
@compute @workgroup_size(Z, Y) fn main() {}
"#;
    let constants = module_eval(source);
    let size = eval_attr(source, &constants.env).unwrap();
    assert_eq!(size, WorkgroupSizeValue::new(16, 4, 1));

    let supplied = ConstEnv::new().with("Y", u32v(16));
    let constants = module_eval_with(source, &supplied);
    let size = eval_attr(source, &constants.env).unwrap();
    assert_eq!(size, WorkgroupSizeValue::new(16, 16, 1));
    assert_eq!(size.total(), 256);

    let supplied = ConstEnv::new().with("Y", ai(8));
    let constants = module_eval_with(source, &supplied);
    let size = eval_attr(source, &constants.env).unwrap();
    assert_eq!(size, WorkgroupSizeValue::new(16, 8, 1));

    let supplied = ConstEnv::new().with("Y", i32v(8));
    let error = module_err_with(source, &supplied);
    assert_eq!(error.kind, ConstEvalErrorKind::TypeMismatch);

    // Literal arithmetic in the attribute arguments.
    let size = eval_attr(
        "@compute @workgroup_size(1 + 1, 2 * 4, 1u << 2u) fn main() {}",
        &ConstEnv::new(),
    )
    .unwrap();
    assert_eq!(size, WorkgroupSizeValue::new(2, 8, 4));
}

#[test]
fn eval_workgroup_size_value_total_saturates() {
    assert_eq!(WorkgroupSizeValue::default().total(), 0);
    assert_eq!(WorkgroupSizeValue::new(8, 8, 1).total(), 64);
    assert_eq!(WorkgroupSizeValue::new(256, 1, 1).total(), 256);
    assert_eq!(
        WorkgroupSizeValue::new(u32::MAX, u32::MAX, u32::MAX).total(),
        u64::MAX
    );
    assert_eq!(
        WorkgroupSizeValue::new(u32::MAX, u32::MAX, 1).total(),
        (u32::MAX as u64) * (u32::MAX as u64)
    );
    assert_eq!(WorkgroupSizeValue::new(1, 2, 3).as_array(), [1, 2, 3]);
}

#[test]
fn eval_workgroup_size_errors() {
    let cases: &[(&str, ConstEvalErrorKind, &str, &str)] = &[
        (
            "@compute @workgroup_size(0) fn main() {}",
            ConstEvalErrorKind::InvalidWorkgroupSize,
            "0",
            "@workgroup_size(0)",
        ),
        (
            "@compute @workgroup_size(-4) fn main() {}",
            ConstEvalErrorKind::InvalidWorkgroupSize,
            "-4",
            "@workgroup_size(-4)",
        ),
        (
            "@compute @workgroup_size(1.0) fn main() {}",
            ConstEvalErrorKind::TypeMismatch,
            "1.0",
            "@workgroup_size(1.0)",
        ),
        (
            "@compute @workgroup_size(true) fn main() {}",
            ConstEvalErrorKind::TypeMismatch,
            "true",
            "@workgroup_size(true)",
        ),
        (
            "@compute @workgroup_size(1, 2, 3, 4) fn main() {}",
            ConstEvalErrorKind::ArityMismatch,
            "@workgroup_size(1, 2, 3, 4)",
            "@workgroup_size(1, 2, 3, 4)",
        ),
        (
            "@compute @workgroup_size(4294967296) fn main() {}",
            ConstEvalErrorKind::NotRepresentable,
            "4294967296",
            "@workgroup_size(4294967296)",
        ),
        (
            "@compute @workgroup_size(1 / 0) fn main() {}",
            ConstEvalErrorKind::DivisionByZero,
            "1 / 0",
            "@workgroup_size(1 / 0)",
        ),
        (
            "@compute @workgroup_size(WG) fn main() {}",
            ConstEvalErrorKind::UnknownIdentifier,
            "WG",
            "@workgroup_size(WG)",
        ),
    ];
    for (source, kind, span_text, _attribute_text) in cases {
        let error = match eval_attr(source, &ConstEnv::new()) {
            Ok(value) => panic!("expected an error for {:?}, got {:?}", source, value),
            Err(error) => error,
        };
        assert_eq!(error.kind, *kind, "source {:?}: {}", source, error.message);
        assert_eq!(error.span.text(source), *span_text, "source {:?}", source);
    }

    // A too-large value coming from a const is not representable either.
    let source = "const BIG: u64 = 4294967296;\n@compute @workgroup_size(BIG) fn main() {}";
    let module = module_ok(source);
    let function = module.find_function("main").unwrap();
    let constants = evaluate_module_constants(&module).unwrap();
    let error = eval_function_workgroup_size(function, &constants.env).unwrap_err();
    assert_eq!(error.kind, ConstEvalErrorKind::NotRepresentable);
    assert_eq!(error.span.text(source), "BIG");

    // An unresolved override is absent from the environment.
    let source = "override WG: u32;\n@compute @workgroup_size(WG) fn main() {}";
    let module = module_ok(source);
    let constants = evaluate_module_constants(&module).unwrap();
    assert_eq!(constants.unresolved_overrides, vec!["WG"]);
    let function = module.find_function("main").unwrap();
    let error = eval_function_workgroup_size(function, &constants.env).unwrap_err();
    assert_eq!(error.kind, ConstEvalErrorKind::UnknownIdentifier);
    let supplied = ConstEnv::new().with("WG", u32v(8));
    let constants = evaluate_module_constants_with_overrides(&module, &supplied).unwrap();
    let size = eval_function_workgroup_size(function, &constants.env)
        .unwrap()
        .unwrap();
    assert_eq!(size, WorkgroupSizeValue::new(8, 1, 1));

    // Passing a non-workgroup attribute is rejected.
    let module = module_ok("@compute fn main() {}");
    let function = module.find_function("main").unwrap();
    let attribute = &function.attributes[0];
    let error = eval_workgroup_size(attribute, &ConstEnv::new()).unwrap_err();
    assert_eq!(error.kind, ConstEvalErrorKind::InvalidWorkgroupSize);
    assert_eq!(error.span.text("@compute fn main() {}"), "@compute");
}

// ---------------------------------------------------------------------------
// Real shader constants
// ---------------------------------------------------------------------------

const COMPUTE_SHADER: &str = r#"
struct Params {
    scale: f32,
    bias: f32,
}

alias Vec4f = vec4<f32>;

const WG_X: u32 = 8u;
const WG_Y: u32 = 4u;
const TILE: u32 = 16u;
const TILE_AREA: u32 = TILE * TILE;
override WG_Z: u32 = 1u;
override GAIN: f32 = 2.0;

const_assert TILE_AREA == 256u;

@group(0) @binding(0) var<storage, read_write> data: array<f32, TILE_AREA>;
@group(0) @binding(1) var<uniform> params: Params;

const CLEAR: Vec4f = vec4<f32>(0.0, 0.0, 0.0, 1.0);

@compute @workgroup_size(WG_X, WG_Y, WG_Z)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x + gid.y * WG_X + gid.z * WG_X * WG_Y;
    let scale = params.scale * GAIN;
    data[index] = data[index] * scale + params.bias;
}
"#;

#[test]
fn real_compute_shader_constants_array_size_and_workgroup_size() {
    let module = module_ok(COMPUTE_SHADER);
    let constants = evaluate_module_constants(&module).unwrap();

    assert_eq!(constants.asserts_checked, 1);
    assert_eq!(constants.get("WG_X"), Some(&u32v(8)));
    assert_eq!(constants.get("WG_Y"), Some(&u32v(4)));
    assert_eq!(constants.get("TILE"), Some(&u32v(16)));
    assert_eq!(constants.get("TILE_AREA"), Some(&u32v(256)));
    assert_eq!(constants.get("WG_Z"), Some(&u32v(1)));
    assert_eq!(constants.get("GAIN"), Some(&f32v(2.0)));
    assert_eq!(
        constants.get("CLEAR"),
        Some(&f32_vec(&[0.0, 0.0, 0.0, 1.0]))
    );
    assert_eq!(
        constants.env.get_alias("Vec4f"),
        Some(ConstType::vector(4, ConstScalar::F32))
    );
    assert_eq!(
        constants.binding("TILE_AREA").unwrap().ty,
        ConstType::scalar(ConstScalar::U32)
    );
    assert_eq!(
        constants.binding("CLEAR").unwrap().ty,
        ConstType::vector(4, ConstScalar::F32)
    );
    assert_eq!(constants.consts.len(), 5);
    assert_eq!(constants.overrides.len(), 2);
    assert_eq!(constants.unresolved_overrides.len(), 0);

    let main = module.find_function("main").unwrap();
    let size = eval_function_workgroup_size(main, &constants.env)
        .unwrap()
        .unwrap();
    assert_eq!(size, WorkgroupSizeValue::new(8, 4, 1));
    assert_eq!(size.total(), 32);

    let data = module.find_global_var("data").unwrap();
    let data_type = data.ty.as_ref().unwrap();
    assert_eq!(eval_array_length(data_type, &constants.env).unwrap(), 256);

    // The override defaults can be replaced per-pipeline.
    let supplied = ConstEnv::new()
        .with("WG_Z", u32v(2))
        .with("GAIN", f32v(4.0));
    let constants = evaluate_module_constants_with_overrides(&module, &supplied).unwrap();
    assert_eq!(constants.get("WG_Z"), Some(&u32v(2)));
    assert_eq!(constants.get("GAIN"), Some(&f32v(4.0)));
    let size = eval_function_workgroup_size(main, &constants.env)
        .unwrap()
        .unwrap();
    assert_eq!(size, WorkgroupSizeValue::new(8, 4, 2));
    assert_eq!(size.total(), 64);

    // An abstract override value is converted to the declared u32 type.
    let supplied = ConstEnv::new().with("WG_Z", ai(8));
    let constants = evaluate_module_constants_with_overrides(&module, &supplied).unwrap();
    assert_eq!(constants.get("WG_Z"), Some(&u32v(8)));
    let size = eval_function_workgroup_size(main, &constants.env)
        .unwrap()
        .unwrap();
    assert_eq!(size.z, 8);

    // A wrongly typed override is rejected.
    let supplied = ConstEnv::new().with("GAIN", i32v(2));
    let error = evaluate_module_constants_with_overrides(&module, &supplied).unwrap_err();
    assert_eq!(error.kind, ConstEvalErrorKind::TypeMismatch);
}

const VERTEX_FRAGMENT_SHADER: &str = r#"
alias Color = vec4<f32>;

const PI: f32 = 3.141592653589793;
const TAU: f32 = PI * 2.0;
const HALF: f32 = 0.5;
const EXPOSURE: f32 = 1.25;
const TINT: Color = Color(1.0, 0.8, 0.6, 1.0);

const_assert TAU > PI;

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    let angle = f32(vertex_index) * TAU / 3.0;
    let p = vec2<f32>(1.0, 0.0) * EXPOSURE;
    return vec4<f32>(p.x, p.y, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return TINT * HALF;
}
"#;

#[test]
fn real_vertex_fragment_shader_constants() {
    let module = module_ok(VERTEX_FRAGMENT_SHADER);
    let constants = evaluate_module_constants(&module).unwrap();
    assert_eq!(constants.asserts_checked, 1);
    assert_eq!(constants.consts.len(), 5);
    assert_eq!(constants.overrides.len(), 0);

    assert_eq!(
        constants.get("PI"),
        Some(&f32v(3.141592653589793f32))
    );
    assert_eq!(
        constants.get("TAU"),
        Some(&f32v(3.141592653589793f32 * 2.0))
    );
    assert_eq!(constants.get("HALF"), Some(&f32v(0.5)));
    assert_eq!(constants.get("EXPOSURE"), Some(&f32v(1.25)));
    assert_eq!(
        constants.get("TINT"),
        Some(&f32_vec(&[1.0, 0.8f32, 0.6f32, 1.0]))
    );
    assert_eq!(
        constants.binding("PI").unwrap().ty,
        ConstType::scalar(ConstScalar::F32)
    );
    assert_eq!(
        constants.env.get_alias("Color"),
        Some(ConstType::vector(4, ConstScalar::F32))
    );
    assert_eq!(
        constants.binding("TINT").unwrap().ty,
        ConstType::vector(4, ConstScalar::F32)
    );

    let ratio = eval_with("TAU / PI", &constants.env);
    let ratio = ratio.as_f32().unwrap();
    assert!((ratio - 2.0).abs() < 1e-6, "TAU / PI = {}", ratio);

    // Vertex/fragment functions have no workgroup size attribute.
    for name in ["vs_main", "fs_main"] {
        let function = module.find_function(name).unwrap();
        assert_eq!(
            eval_function_workgroup_size(function, &constants.env).unwrap(),
            None
        );
    }
}

const COPY_SHADER: &str = r#"
const TILE_SIZE: u32 = 16u;
const TILES_X: u32 = 4u;
const TILES_Y: u32 = 2u;
const GRID: u32 = TILES_X * TILES_Y;
const WORKGROUP: u32 = 8u;
const ITEMS_PER_WORKGROUP: u32 = WORKGROUP * 4u;
const ELEMENT_COUNT: u32 = GRID * TILE_SIZE * TILE_SIZE;

@group(0) @binding(0) var<storage, read> input: array<f32, ELEMENT_COUNT>;
@group(1) @binding(0) var<workgroup> tile: array<vec4<f32>, WORKGROUP>;

@compute @workgroup_size(WORKGROUP, 1, 1)
fn main() {
    _ = input[0] + f32(tile[0].x) + f32(ITEMS_PER_WORKGROUP);
}
"#;

#[test]
fn real_shader_array_annotations_resolve_from_constants() {
    let module = module_ok(COPY_SHADER);
    let constants = evaluate_module_constants(&module).unwrap();
    assert_eq!(constants.get("GRID"), Some(&u32v(8)));
    assert_eq!(constants.get("ITEMS_PER_WORKGROUP"), Some(&u32v(32)));
    assert_eq!(constants.get("ELEMENT_COUNT"), Some(&u32v(2048)));

    let input = module.find_global_var("input").unwrap();
    assert_eq!(
        eval_array_length(input.ty.as_ref().unwrap(), &constants.env).unwrap(),
        2048
    );
    let tile = module.find_global_var("tile").unwrap();
    assert_eq!(
        eval_array_length(tile.ty.as_ref().unwrap(), &constants.env).unwrap(),
        8
    );

    let main = module.find_function("main").unwrap();
    let size = eval_function_workgroup_size(main, &constants.env)
        .unwrap()
        .unwrap();
    assert_eq!(size, WorkgroupSizeValue::new(8, 1, 1));
    assert_eq!(size.total(), 8);
}

// ---------------------------------------------------------------------------
// Diagnostics, types and value helpers
// ---------------------------------------------------------------------------

#[test]
fn evaluate_expr_error_spans_cover_the_offending_expression() {
    let source = "1i + 2u";
    let error = eval_err(source);
    assert_eq!(error.kind, ConstEvalErrorKind::TypeMismatch);
    assert_eq!(error.span.text(source), source);
    assert_eq!(error.position(source).line, 1);
    assert_eq!(error.position(source).column, 1);

    let source = "1i / 0i";
    let error = eval_err(source);
    assert_eq!(error.kind, ConstEvalErrorKind::DivisionByZero);
    assert_eq!(error.span.text(source), source);

    let source = "1i + NOPE";
    let error = eval_err(source);
    assert_eq!(error.kind, ConstEvalErrorKind::UnknownIdentifier);
    assert_eq!(error.span.text(source), "NOPE");
    assert_eq!(error.span.start, 5);

    let source = "vec3(1, 2, 3)[5]";
    let error = eval_err(source);
    assert_eq!(error.kind, ConstEvalErrorKind::InvalidIndex);
    assert_eq!(error.span.text(source), source);

    let source = "sqrt(-1.0f)";
    let error = eval_err(source);
    assert_eq!(error.kind, ConstEvalErrorKind::NotRepresentable);
    assert_eq!(error.span.text(source), source);

    let source = "bitcast<f64>(1.0f)";
    let error = eval_err(source);
    assert_eq!(error.kind, ConstEvalErrorKind::TypeMismatch);
    assert_eq!(error.span.text(source), source);

    let source = "vec2(1, 2) + vec3(1, 2, 3)";
    let error = eval_err(source);
    assert_eq!(error.kind, ConstEvalErrorKind::TypeMismatch);
    assert_eq!(error.span.text(source), source);

    let source = "vec3<f32>";
    let error = eval_err(source);
    assert_eq!(error.kind, ConstEvalErrorKind::Unsupported);
    assert_eq!(error.span.text(source), source);

    let source = "\"hello\"";
    let error = eval_err(source);
    assert_eq!(error.kind, ConstEvalErrorKind::Unsupported);
    assert_eq!(error.span.text(source), source);
}

#[test]
fn multiline_expression_error_positions() {
    let source = "(\n    1 +\n    NOPE\n)";
    let expr = parse_expr(source);
    let error = evaluate_expr(&expr, &ConstEnv::new()).unwrap_err();
    assert_eq!(error.kind, ConstEvalErrorKind::UnknownIdentifier);
    assert_eq!(error.span.text(source), "NOPE");
    assert_eq!(error.position(source).line, 3);
    assert_eq!(error.position(source).column, 5);
    assert_eq!(error.position(source).offset, source.find("NOPE").unwrap());
    assert!(error.message.contains("NOPE"));
    assert_eq!(error.message(), error.message.as_str());
}

#[test]
fn error_kinds_expose_names_and_constructors() {
    let kinds = [
        ConstEvalErrorKind::UnknownIdentifier,
        ConstEvalErrorKind::UnknownType,
        ConstEvalErrorKind::UnknownMember,
        ConstEvalErrorKind::DuplicateDeclaration,
        ConstEvalErrorKind::DependencyCycle,
        ConstEvalErrorKind::MissingOverrideValue,
        ConstEvalErrorKind::TypeMismatch,
        ConstEvalErrorKind::ArityMismatch,
        ConstEvalErrorKind::DivisionByZero,
        ConstEvalErrorKind::Overflow,
        ConstEvalErrorKind::NotRepresentable,
        ConstEvalErrorKind::InvalidShift,
        ConstEvalErrorKind::InvalidIndex,
        ConstEvalErrorKind::NonConstExpression,
        ConstEvalErrorKind::Unsupported,
        ConstEvalErrorKind::ConstAssertFailed,
        ConstEvalErrorKind::InvalidArrayLength,
        ConstEvalErrorKind::InvalidWorkgroupSize,
    ];
    for kind in kinds {
        assert!(!kind.name().is_empty());
        let error = ConstEvalError::new(kind, "a message", Span::new(0, 1));
        assert_eq!(error.kind, kind);
        assert_eq!(error.message(), "a message");
        assert_eq!(error.span, Span::new(0, 1));
        assert_eq!(error.position("abc").line, 1);
        assert_eq!(error.position("abc").column, 1);
    }
}

#[test]
fn eval_const_type_resolves_scalars_vectors_and_aliases() {
    let env = ConstEnv::new()
        .with_alias("F", ConstType::scalar(ConstScalar::F32))
        .with_alias("V2", ConstType::vector(2, ConstScalar::I32));

    assert_eq!(
        eval_const_type(&parse_type("f32").unwrap(), &env).unwrap(),
        ConstType::scalar(ConstScalar::F32)
    );
    assert_eq!(
        eval_const_type(&parse_type("bool").unwrap(), &env).unwrap(),
        ConstType::scalar(ConstScalar::Bool)
    );
    assert_eq!(
        eval_const_type(&parse_type("vec3<u32>").unwrap(), &env).unwrap(),
        ConstType::vector(3, ConstScalar::U32)
    );
    assert_eq!(
        eval_const_type(&parse_type("F").unwrap(), &env).unwrap(),
        ConstType::scalar(ConstScalar::F32)
    );
    assert_eq!(
        eval_const_type(&parse_type("vec4<F>").unwrap(), &env).unwrap(),
        ConstType::vector(4, ConstScalar::F32)
    );
    assert_eq!(
        eval_const_type(&parse_type("V2").unwrap(), &env).unwrap(),
        ConstType::vector(2, ConstScalar::I32)
    );

    let error = eval_const_type(&parse_type("NoSuchType").unwrap(), &env).unwrap_err();
    assert_eq!(error.kind, ConstEvalErrorKind::UnknownType);
    assert_eq!(error.span.text("NoSuchType"), "NoSuchType");
    let error = eval_const_type(&parse_type("V2").unwrap(), &ConstEnv::new()).unwrap_err();
    assert_eq!(error.kind, ConstEvalErrorKind::UnknownType);
    let error = eval_const_type(&parse_type("array<f32, 4>").unwrap(), &env).unwrap_err();
    assert_eq!(error.kind, ConstEvalErrorKind::Unsupported);
    let error = eval_const_type(&parse_type("mat2x2<f32>").unwrap(), &env).unwrap_err();
    assert_eq!(error.kind, ConstEvalErrorKind::Unsupported);
    let error = eval_const_type(&parse_type("vec2<F>").unwrap(), &ConstEnv::new()).unwrap_err();
    assert_eq!(error.kind, ConstEvalErrorKind::UnknownType);
}
