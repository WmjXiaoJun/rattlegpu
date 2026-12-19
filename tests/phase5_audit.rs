//! Independent auditor probes for the phase-5 WGSL semantics batch:
//! `wgsl_const_eval.rs`, `wgsl_interface.rs`, `wgsl_semantics.rs`.
//!
//! Hand-written from the WGSL specification and the documented subsets in the
//! module headers. Independent of the owner suites: the inputs and
//! expectations are chosen here.

use wgpu_rattle::limits::Limits;
use wgpu_rattle::wgsl_const_eval::{
    eval_array_length, eval_function_workgroup_size, evaluate_expr,
    evaluate_module_constants, evaluate_module_constants_with_overrides, ConstEnv,
    ConstEvalError, ConstEvalErrorKind, ConstValue,
};
use wgpu_rattle::wgsl_interface::{
    validate_inter_stage, validate_shader_interface, Builtin, InterfaceErrorKind,
    InterfaceValidationContext,
};
use wgpu_rattle::wgsl_parser::{
    parse_expression, parse_module, parse_type, Module, ShaderStage,
};
use wgpu_rattle::wgsl_semantics::{
    check_module, AddressSpace, ArraySize, ScalarType, SemanticErrorKind, SemanticProgram, Type,
};

// ===========================================================================
// helpers
// ===========================================================================

fn ce(source: &str) -> Result<ConstValue, ConstEvalError> {
    let expr = match parse_expression(source) {
        Ok(expr) => expr,
        Err(error) => panic!("parse_expression({source:?}) failed: {error:?}"),
    };
    evaluate_expr(&expr, &ConstEnv::new())
}

fn ev(source: &str) -> ConstValue {
    match ce(source) {
        Ok(value) => value,
        Err(error) => panic!("evaluate_expr({source:?}) failed: {error:?}"),
    }
}

fn ev_err(source: &str) -> ConstEvalErrorKind {
    match ce(source) {
        Err(error) => error.kind,
        Ok(value) => panic!("evaluate_expr({source:?}) unexpectedly ok: {value:?}"),
    }
}

fn ev_env(source: &str, env: &ConstEnv) -> ConstValue {
    let expr = parse_expression(source).expect("parse expression");
    match evaluate_expr(&expr, env) {
        Ok(value) => value,
        Err(error) => panic!("evaluate_expr({source:?}) failed: {error:?}"),
    }
}

fn ai(v: i64) -> ConstValue {
    ConstValue::abstract_int(v)
}

fn af(v: f64) -> ConstValue {
    ConstValue::abstract_float(v)
}

fn i32v(v: i32) -> ConstValue {
    ConstValue::i32(v)
}

fn u32v(v: u32) -> ConstValue {
    ConstValue::u32(v)
}

fn f32v(v: f32) -> ConstValue {
    ConstValue::f32(v)
}

fn f64v(v: f64) -> ConstValue {
    ConstValue::f64(v)
}

fn boolv(v: bool) -> ConstValue {
    ConstValue::bool(v)
}

fn numeric_f64(value: &ConstValue) -> Option<f64> {
    match value {
        ConstValue::Scalar(scalar) => match scalar {
            wgpu_rattle::wgsl_const_eval::ScalarValue::AbstractInt(v) => Some(*v as f64),
            wgpu_rattle::wgsl_const_eval::ScalarValue::AbstractFloat(v) => Some(*v),
            wgpu_rattle::wgsl_const_eval::ScalarValue::I32(v) => Some(*v as f64),
            wgpu_rattle::wgsl_const_eval::ScalarValue::U32(v) => Some(*v as f64),
            wgpu_rattle::wgsl_const_eval::ScalarValue::F32(v) => Some(*v as f64),
            wgpu_rattle::wgsl_const_eval::ScalarValue::F64(v) => Some(*v),
            wgpu_rattle::wgsl_const_eval::ScalarValue::I64(v) => Some(*v as f64),
            wgpu_rattle::wgsl_const_eval::ScalarValue::U64(v) => Some(*v as f64),
            _ => None,
        },
        _ => None,
    }
}

fn approx(actual: &ConstValue, expected: f64) -> bool {
    match numeric_f64(actual) {
        Some(got) => (got - expected).abs() <= 1e-6 * expected.abs().max(1.0),
        None => false,
    }
}

fn vec_vals(value: &ConstValue) -> Vec<ConstValue> {
    match value.as_vector() {
        Some(parts) => parts.iter().map(|p| ConstValue::Scalar(*p)).collect(),
        None => panic!("not a vector: {value:?}"),
    }
}

fn module_of(source: &str) -> Module {
    match parse_module(source) {
        Ok(module) => module,
        Err(error) => panic!("parse_module failed: {error:?}\n{source}"),
    }
}

fn consts(source: &str) -> wgpu_rattle::wgsl_const_eval::ModuleConstants {
    match evaluate_module_constants(&module_of(source)) {
        Ok(constants) => constants,
        Err(error) => panic!("evaluate_module_constants failed: {error:?}\n{source}"),
    }
}

fn consts_err(source: &str) -> ConstEvalErrorKind {
    match evaluate_module_constants(&module_of(source)) {
        Err(error) => error.kind,
        Ok(_) => panic!("evaluate_module_constants unexpectedly ok for {source:?}"),
    }
}

// ===========================================================================
// 1. const_eval — operators, conversions, vectors
// ===========================================================================

#[test]
fn const_eval_operators_and_conversions_probe() {
    // Literal typing stays abstract.
    assert_eq!(ev("42"), ai(42));
    assert_eq!(ev("42u"), u32v(42));
    assert_eq!(ev("42i"), i32v(42));
    assert_eq!(ev("42.0"), af(42.0));
    assert_eq!(ev("42.0f"), f32v(42.0));
    assert_eq!(ev("1.5lf"), f64v(1.5));
    assert_eq!(ev("true"), boolv(true));

    // Integer arithmetic is checked; abstract arithmetic is i64.
    assert_eq!(ev("2 + 3 * 4"), ai(14));
    assert_eq!(ev("10 - 2 - 3"), ai(5));
    assert_eq!(ev("1 << 2 + 1"), ai(8), "additive binds tighter than shift");
    assert_eq!(ev("8 >> 1 + 1"), ai(2));
    assert_eq!(ev("1 | 2 & 3"), ai(3));
    assert_eq!(ev("1 ^ 3 & 1"), ai(0));
    assert_eq!(ev("-7 / 2"), ai(-3), "signed division truncates toward zero");
    assert_eq!(ev("-7 % 2"), ai(-1), "remainder takes the dividend sign");
    assert_eq!(ev("7 % -2"), ai(1));
    assert_eq!(ev("-7 % -2"), ai(-1));

    // Abstract operands adopt the concrete operand's type.
    assert_eq!(ev("1 + 2u"), u32v(3));
    assert_eq!(ev("1i + 2"), i32v(3));
    assert_eq!(ev("1 + 2.0"), af(3.0));
    assert_eq!(ev("1.0 + 2"), af(3.0));
    assert_eq!(ev("1u + 2u"), u32v(3));
    assert_eq!(ev("1.5f + 2.0"), f32v(3.5));

    // Concrete numeric types do not mix implicitly.
    assert_eq!(ev_err("1u + 2i"), ConstEvalErrorKind::TypeMismatch);
    assert_eq!(ev_err("1i + 2.0"), ConstEvalErrorKind::TypeMismatch);
    assert_eq!(ev_err("1.0f + 2.0lf"), ConstEvalErrorKind::TypeMismatch);
    assert_eq!(ev("1.0f + 2.0"), f32v(3.0));
    assert_eq!(ev_err("1i + 2u"), ConstEvalErrorKind::TypeMismatch);
    assert_eq!(ev_err("-1u"), ConstEvalErrorKind::TypeMismatch);
    assert_eq!(ev("1.0 % 1.0"), af(0.0)); // WGSL float remainder
    assert_eq!(ev_err("~true"), ConstEvalErrorKind::TypeMismatch);

    // Comparisons / logical / bitwise.
    assert_eq!(ev("1 == 1u"), boolv(true));
    assert_eq!(ev("1.0 == 1"), boolv(true));
    assert_eq!(ev_err("1i == 1u"), ConstEvalErrorKind::TypeMismatch);
    assert_eq!(ev("2u < 1u"), boolv(false));
    assert_eq!(ev("true & false"), boolv(false));
    assert_eq!(ev("true | false"), boolv(true));
    assert_eq!(ev("!false"), boolv(true));
    assert_eq!(ev("~0u"), u32v(0xFFFF_FFFF));
    assert_eq!(ev("0xF0F0u & 0xFF00u"), u32v(0xF000));
    assert_eq!(ev("0x0F0Fu | 0xF000u"), u32v(0xFF0F));
    assert_eq!(ev("0xFFFFu ^ 0x0F0Fu"), u32v(0xF0F0));
    assert_eq!(ev("false && (1 / 0 == 0)"), boolv(false), "&& short-circuits");
    assert_eq!(ev("true || (1 / 0 == 0)"), boolv(true), "|| short-circuits");
    assert_eq!(ev_err("1.0 / 0.0"), ConstEvalErrorKind::DivisionByZero);
    assert_eq!(ev_err("1 / 0"), ConstEvalErrorKind::DivisionByZero);
    assert_eq!(ev_err("1 % 0"), ConstEvalErrorKind::DivisionByZero);
    assert_eq!(ev_err("1 && true"), ConstEvalErrorKind::TypeMismatch);
    assert_eq!(ev_err("vec2(true, false) && true"), ConstEvalErrorKind::TypeMismatch);

    // Checked overflow at the concrete boundaries.
    assert_eq!(ev_err("2147483647i + 1i"), ConstEvalErrorKind::Overflow);
    assert_eq!(ev_err("-2147483647i - 2i"), ConstEvalErrorKind::Overflow);
    assert_eq!(ev_err("4294967295u + 1u"), ConstEvalErrorKind::Overflow);
    assert_eq!(ev_err("0u - 1u"), ConstEvalErrorKind::Overflow);
    assert_eq!(ev_err("-(-2147483647i - 1i)"), ConstEvalErrorKind::Overflow);
    assert_eq!(ev_err("(-2147483647i - 1i) / -1i"), ConstEvalErrorKind::Overflow);
    assert_eq!(ev("2147483647i + 0i"), i32v(2147483647));
    assert_eq!(ev("4294967295u"), u32v(4294967295));

    // Shift / bitwise.
    assert_eq!(ev("1u << 31"), u32v(0x8000_0000));
    assert_eq!(ev("1i << 3"), i32v(8));
    assert_eq!(ev("0x80000000u >> 31"), u32v(1));
    assert_eq!(ev("-8 >> 1"), ai(-4), "signed right shift is arithmetic");
    assert_eq!(ev("-8i >> 1u"), i32v(-4));

    // WGSL shifts require a u32 (or abstract-int) shift amount; i32 is not
    // allowed as the shift amount (and wgsl_semantics.enforces this).
    assert!(
        ce("1u << 1i").is_err(),
        "WGSL: shift amount must be u32 (or abstract-int), not i32; got {:?}",
        ce("1u << 1i")
    );

    // WGSL's `^` is an integer bitwise operator only; `&` and `|` also accept
    // bool (and vecN<bool>). `^` on bool must be rejected (wgsl_semantics
    // rejects it).
    assert!(
        ce("true ^ false").is_err(),
        "WGSL: `^` is not defined on bool; got {:?}",
        ce("true ^ false")
    );

    // Explicit conversions in constructors.
    assert_eq!(ev("u32(-1i)"), u32v(0xFFFF_FFFF));
    assert_eq!(ev("i32(0xffffffffu)"), i32v(-1));
    assert_eq!(ev("f32(1)"), f32v(1.0));
    assert_eq!(ev("i32(1.9f)"), i32v(1));
    assert_eq!(ev("i32(-1.9f)"), i32v(-1));
    assert_eq!(ev_err("u32(-1.0f)"), ConstEvalErrorKind::NotRepresentable);
    assert_eq!(
        ev_err("i32(2147483648.0f)"),
        ConstEvalErrorKind::NotRepresentable
    );
    assert_eq!(ev_err("bool(1)"), ConstEvalErrorKind::TypeMismatch);

    // Vectors: constructors, arithmetic, comparison, indexing, swizzles.
    let v = ev("vec2(1, 2) + vec2(3, 4)");
    assert_eq!(vec_vals(&v), vec![ai(4), ai(6)]);
    assert_eq!(
        vec_vals(&ev("vec2(1, 2) == vec2(1, 2)")),
        vec![boolv(true), boolv(true)]
    );
    assert_eq!(
        vec_vals(&ev("vec2(1, 2) < vec2(2, 1)")),
        vec![boolv(true), boolv(false)]
    );
    assert_eq!(vec_vals(&ev("vec3<f32>(1, 2, 3)")), vec![f32v(1.0), f32v(2.0), f32v(3.0)]);
    assert_eq!(vec_vals(&ev("vec2<f32>(1.0)")), vec![f32v(1.0), f32v(1.0)], "splat");
    assert_eq!(vec_vals(&ev("vec2<f32>()")), vec![f32v(0.0), f32v(0.0)], "zero vector");
    assert_eq!(
        vec_vals(&ev("vec3<f32>(vec2<f32>(1.0, 2.0), 3.0)")),
        vec![f32v(1.0), f32v(2.0), f32v(3.0)],
        "flattening"
    );
    assert_eq!(
        vec_vals(&ev("vec2(1.0, 2)")),
        vec![af(1.0), af(2.0)],
        "inferred element type unifies abstract-int into abstract-float"
    );
    assert!(ce("vec2(1i, 2.0)").is_err(), "concrete i32 + abstract-float cannot unify");
    assert!(ce("vec2(1u, 2i)").is_err());
    assert!(ce("vec2<f32>(1.0, 2.0, 3.0)").is_err(), "too many components");
    assert!(ce("vec2()").is_err(), "inferred arity zero cannot pick a type");
    assert_eq!(ev("vec4<f32>(1, 2, 3, 4).z"), f32v(3.0));
    assert_eq!(
        vec_vals(&ev("vec3<f32>(1, 2, 3).xyx")),
        vec![f32v(1.0), f32v(2.0), f32v(1.0)],
        "read swizzles may repeat components"
    );
    assert_eq!(ev("vec4<f32>(1, 2, 3, 4)[2]"), f32v(3.0));
    assert_eq!(ev_err("vec3<f32>(1, 2, 3)[3]"), ConstEvalErrorKind::InvalidIndex);
    assert_eq!(ev_err("vec2<f32>(1, 2).xyz"), ConstEvalErrorKind::UnknownMember);
    assert!(ce("vec2<f32>(1, 2).xr").is_err(), "mixed swizzle alphabets");

    // bitcast rules.
    assert_eq!(ev("bitcast<u32>(1.0f)"), u32v(0x3F80_0000));
    assert_eq!(ev("bitcast<f32>(0x3f800000u)"), f32v(1.0));
    assert_eq!(
        vec_vals(&ev("bitcast<vec2<u32>>(vec2<f32>(1.0, -1.0))")),
        vec![u32v(0x3F80_0000), u32v(0xBF80_0000)]
    );
    assert!(ce("bitcast<u32>(1)").is_err(), "abstract value cannot be bitcast");
    assert!(ce("bitcast<u32>(true)").is_err(), "bool cannot be bitcast");
    assert!(
        ce("bitcast<vec2<u32>>(vec4<f32>(1.0, 2.0, 3.0, 4.0))").is_err(),
        "bitcast shape must match"
    );
    assert!(ce("bitcast<u64>(1.0f)").is_err(), "bitcast widths must match");
}

#[test]
fn const_eval_builtins_probe() {
    // select(f, t, cond) returns t when cond is true.
    assert_eq!(ev("select(1, 2, true)"), ai(2));
    assert_eq!(ev("select(1, 2, false)"), ai(1));
    assert_eq!(
        vec_vals(&ev("select(vec2(1, 2), vec2(3, 4), vec2(true, false))")),
        vec![ai(3), ai(2)]
    );
    assert_eq!(
        vec_vals(&ev("select(vec2(1, 2), vec2(3, 4), true)")),
        vec![ai(3), ai(4)],
        "a scalar cond selects the whole vector"
    );
    assert_eq!(ev("min(1, 2)"), ai(1));
    assert_eq!(ev("max(1.0, 2.0)"), af(2.0));
    assert_eq!(ev("min(1u, 2)"), u32v(1));
    assert_eq!(ev("min(1, 2.0)"), af(1.0));
    assert_eq!(
        vec_vals(&ev("min(vec2(1, 5), vec2(3, 2))")),
        vec![ai(1), ai(2)]
    );
    assert!(ce("min(1i, 2u)").is_err());
    assert_eq!(ev("clamp(5, 0, 3)"), ai(3));
    assert_eq!(ev("clamp(-1, 0, 3)"), ai(0));
    assert_eq!(ev("clamp(2, 0, 3)"), ai(2));
    assert_eq!(
        vec_vals(&ev("clamp(vec2(5, -1), vec2(0, 0), vec2(3, 3))")),
        vec![ai(3), ai(0)]
    );

    // abs / sign.
    assert_eq!(ev("abs(-3)"), ai(3));
    assert_eq!(ev("abs(-3i)"), i32v(3));
    assert_eq!(ev("abs(-3.5)"), af(3.5));
    assert_eq!(ev("sign(-5)"), ai(-1));
    assert_eq!(ev("sign(0)"), ai(0));
    assert_eq!(ev("sign(5)"), ai(1));
    assert_eq!(ev("sign(-2.5)"), af(-1.0));
    assert_eq!(ev("sign(-0.0)"), af(0.0));
    assert_eq!(vec_vals(&ev("abs(vec2(-1, 2))")), vec![ai(1), ai(2)]);

    // Rounding / fractional part.
    assert_eq!(ev("round(0.5)"), af(0.0), "round ties to even");
    assert_eq!(ev("round(1.5)"), af(2.0));
    assert_eq!(ev("round(2.5)"), af(2.0));
    assert_eq!(ev("round(-1.5)"), af(-2.0));
    assert_eq!(ev("round(-2.5)"), af(-2.0));
    assert_eq!(ev("fract(-0.25)"), af(0.75));
    assert_eq!(ev("fract(1.25)"), af(0.25));
    assert_eq!(ev("saturate(1.5)"), af(1.0));
    assert_eq!(ev("saturate(-0.5)"), af(0.0));
    assert_eq!(ev("saturate(0.25)"), af(0.25));
    assert_eq!(ev("trunc(-1.9)"), af(-1.0));
    assert_eq!(ev("floor(-1.5)"), af(-2.0));
    assert_eq!(ev("ceil(-1.5)"), af(-1.0));
    assert_eq!(ev("ceil(1.5)"), af(2.0));
    assert!(approx(&ev("degrees(3.141592653589793)"), 180.0));
    assert!(approx(&ev("radians(180.0)"), 3.141592653589793));

    // sqrt / inverseSqrt.
    assert_eq!(ev("sqrt(9.0)"), af(3.0));
    assert_eq!(ev("inverseSqrt(4.0)"), af(0.5));
    assert_eq!(ev_err("sqrt(-1.0)"), ConstEvalErrorKind::NotRepresentable);
    assert_eq!(ev_err("inverseSqrt(0.0)"), ConstEvalErrorKind::DivisionByZero);

    // mix / step / smoothstep.
    assert_eq!(ev("mix(0.0, 10.0, 0.25)"), af(2.5));
    assert_eq!(vec_vals(&ev("mix(vec2(0, 0), vec2(10, 20), 0.5)")), vec![af(5.0), af(10.0)]);
    assert_eq!(ev("step(2.0, 1.0)"), af(0.0));
    assert_eq!(ev("step(2.0, 2.0)"), af(1.0), "x == edge gives 1");
    assert_eq!(ev("step(2.0, 3.0)"), af(1.0));
    assert_eq!(
        vec_vals(&ev("step(vec2(1, 2), vec2(0, 3))")),
        vec![af(0.0), af(1.0)]
    );
    assert_eq!(ev("smoothstep(0.0, 1.0, 0.5)"), af(0.5));
    assert_eq!(ev("smoothstep(0.0, 1.0, -1.0)"), af(0.0));
    assert_eq!(ev("smoothstep(0.0, 1.0, 2.0)"), af(1.0));
    assert!(approx(&ev("smoothstep(0.0, 1.0, 0.25)"), 0.15625));

    // Geometry.
    assert_eq!(ev("dot(vec2(1.0, 2.0), vec2(3.0, 4.0))"), af(11.0));
    assert_eq!(ev("dot(vec3(1.0, 2.0, 3.0), vec3(4.0, 5.0, 6.0))"), af(32.0));
    assert!(approx(&ev("length(vec2(3.0, 4.0))"), 5.0));
    assert!(approx(&ev("distance(vec2(0.0, 0.0), vec2(3.0, 4.0))"), 5.0));
    let n = vec_vals(&ev("normalize(vec2(3.0, 4.0))"));
    assert!(approx(&n[0], 0.6) && approx(&n[1], 0.8));
    assert_eq!(
        vec_vals(&ev("cross(vec3(1, 0, 0), vec3(0, 1, 0))")),
        vec![af(0.0), af(0.0), af(1.0)]
    );
    assert!(ce("cross(vec2(1, 2), vec2(3, 4))").is_err(), "cross requires vec3");
    assert_eq!(ev_err("normalize(vec2(0, 0))"), ConstEvalErrorKind::DivisionByZero);

    // all / any; integer bit counting.
    assert_eq!(ev("all(vec2(true, true))"), boolv(true));
    assert_eq!(ev("all(vec2(true, false))"), boolv(false));
    assert_eq!(ev("any(vec2(false, true))"), boolv(true));
    assert_eq!(ev("all(true)"), boolv(true));
    assert_eq!(ev("countOneBits(0xF0F0u)"), u32v(8));
    assert_eq!(ev("reverseBits(1u)"), u32v(0x8000_0000));
    assert_eq!(ev("reverseBits(1i)"), i32v(i32::MIN));
    assert_eq!(ev("countOneBits(vec2(1u, 3u))"), ev("vec2(1u, 2u)"));
}

// ===========================================================================
// 2. const_eval — module constants, overrides, array length, workgroup size
// ===========================================================================

#[test]
fn const_eval_module_constants_probe() {
    // Forward references and dependency chains.
    let c = consts("const A = B + 1; const B = 2 * 3;");
    assert_eq!(c.get("B"), Some(&ai(6)));
    assert_eq!(c.get("A"), Some(&ai(7)));

    // Untyped constants keep abstract types; typed constants coerce.
    let c = consts("const N = 4; const M: u32 = 4; const F: f32 = 2; const G = N * 2;");
    assert_eq!(c.get("N"), Some(&ai(4)));
    assert_eq!(c.get("M"), Some(&u32v(4)));
    assert_eq!(c.get("F"), Some(&f32v(2.0)));
    assert_eq!(c.get("G"), Some(&ai(8)));

    // Constant dependency cycles and duplicate declarations.
    assert_eq!(consts_err("const A = B; const B = A;"), ConstEvalErrorKind::DependencyCycle);
    assert_eq!(consts_err("const A = 1; const A = 2;"), ConstEvalErrorKind::DuplicateDeclaration);
    assert_eq!(
        consts_err("const A = 1; override A: i32 = 2;"),
        ConstEvalErrorKind::DuplicateDeclaration
    );

    // Unknown identifiers / non-const names.
    assert_eq!(consts_err("const A = NOPE;"), ConstEvalErrorKind::UnknownIdentifier);
    assert_eq!(
        consts_err("var<private> v: i32; const A = v;"),
        ConstEvalErrorKind::NonConstExpression
    );

    // Overrides default to their initializer; supplied values win; untyped
    // overrides materialise to a concrete type.
    let module = module_of(
        "override W: u32 = 8; override H: u32 = 4; override U: u32; const K: u32 = W + H;",
    );
    let c = match evaluate_module_constants(&module) {
        Ok(c) => c,
        Err(e) => panic!("evaluate_module_constants failed: {e:?}"),
    };
    assert_eq!(c.get("W"), Some(&u32v(8)));
    assert_eq!(c.get("H"), Some(&u32v(4)));
    let untyped = consts("override H = 4;");
    assert_eq!(untyped.get("H"), Some(&i32v(4)), "untyped override materialises abstract-int to i32");
    assert_eq!(c.get("K"), Some(&u32v(12)));
    assert_eq!(c.unresolved_overrides, vec!["U".to_string()]);

    let supplied = ConstEnv::new().with("W", u32v(2)).with("U", u32v(5));
    let c2 = match evaluate_module_constants_with_overrides(&module, &supplied) {
        Ok(c) => c,
        Err(e) => panic!("evaluate_module_constants_with_overrides failed: {e:?}"),
    };
    assert_eq!(c2.get("W"), Some(&u32v(2)));
    assert_eq!(c2.get("U"), Some(&u32v(5)));
    assert_eq!(c2.get("K"), Some(&u32v(6)));
    assert!(c2.unresolved_overrides.is_empty());

    // Referencing a missing override is an error; const_assert evaluation.
    assert_eq!(
        consts_err("override U: u32; const K = U + 1;"),
        ConstEvalErrorKind::MissingOverrideValue
    );
    let c = consts("const_assert 1 < 2; const X = 1;");
    assert_eq!(c.asserts_checked, 1);
    assert_eq!(consts_err("const_assert 1 == 2;"), ConstEvalErrorKind::ConstAssertFailed);
    assert_eq!(consts_err("const_assert 1;"), ConstEvalErrorKind::TypeMismatch);

    // Typed const initializers use implicit (not explicit) conversions.
    assert_eq!(consts_err("const X: u32 = 1i;"), ConstEvalErrorKind::TypeMismatch);
    assert_eq!(consts_err("const X: i32 = 2147483648;"), ConstEvalErrorKind::NotRepresentable);
    assert_eq!(consts("const X: u32 = 1;").get("X"), Some(&u32v(1)));

    // Environment-supplied identifiers are visible to expression evaluation.
    let env = ConstEnv::new().with("N", u32v(4));
    assert_eq!(ev_env("N * 2", &env), u32v(8));
    // Array lengths.
    let ty = parse_type("array<f32, N>").expect("array type");
    assert_eq!(eval_array_length(&ty, &env), Ok(4));
    assert!(eval_array_length(&parse_type("array<f32, 0>").unwrap(), &ConstEnv::new()).is_err());
    assert!(eval_array_length(&parse_type("array<f32, -1>").unwrap(), &ConstEnv::new()).is_err());
    assert!(eval_array_length(&parse_type("array<f32>").unwrap(), &ConstEnv::new()).is_err());
    assert!(eval_array_length(&parse_type("array<f32, 2 + 2>").unwrap(), &ConstEnv::new()) == Ok(4));

    // Workgroup sizes: defaults fill y/z with 1; zero/negative/too-large fail.
    let f = parse_module("@compute @workgroup_size(8, 4, 2) fn cs() {}").unwrap();
    let func = match &f.items[0] {
        wgpu_rattle::wgsl_parser::ModuleItem::Function(func) => func,
        _ => panic!("expected function"),
    };
    let wg = eval_function_workgroup_size(func, &ConstEnv::new()).unwrap().unwrap();
    assert_eq!(wg.as_array(), [8, 4, 2]);
    assert_eq!(wg.total(), 64);
    let f = parse_module("@compute @workgroup_size(8) fn cs() {}").unwrap();
    let func = match &f.items[0] {
        wgpu_rattle::wgsl_parser::ModuleItem::Function(func) => func,
        _ => panic!("expected function"),
    };
    assert_eq!(
        eval_function_workgroup_size(func, &ConstEnv::new()).unwrap().unwrap().as_array(),
        [8, 1, 1]
    );
    for bad in ["0", "-1"] {
        let src = format!("@compute @workgroup_size({bad}) fn cs() {{}}");
        let m = module_of(&src);
        let func = match &m.items[0] {
            wgpu_rattle::wgsl_parser::ModuleItem::Function(func) => func,
            _ => panic!("expected function"),
        };
        assert_eq!(
            eval_function_workgroup_size(func, &ConstEnv::new()).unwrap_err().kind,
            ConstEvalErrorKind::InvalidWorkgroupSize
        );
    }
}

// ===========================================================================
// 3. interface — builtins, locations, workgroup size, entry points
// ===========================================================================

fn iface_ok(source: &str) -> wgpu_rattle::wgsl_interface::ShaderInterface {
    match validate_shader_interface(&module_of(source), &InterfaceValidationContext::default()) {
        Ok(interface) => interface,
        Err(error) => panic!("validate_shader_interface failed: {error:?}\n{source}"),
    }
}

fn iface_err(source: &str) -> InterfaceErrorKind {
    match validate_shader_interface(&module_of(source), &InterfaceValidationContext::default()) {
        Err(error) => error.kind,
        Ok(_) => panic!("validate_shader_interface unexpectedly ok for {source:?}"),
    }
}

#[test]
fn interface_builtins_locations_workgroup_probe() {
    let src = r#"
struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
}
@vertex fn vs(@builtin(vertex_index) vi: u32) -> VOut {
    return VOut(vec4<f32>(0.0), vec4<f32>(1.0));
}
@fragment fn fs(@location(0) color: vec4<f32>) -> @location(0) vec4<f32> {
    return color;
}
"#;
    let iface = iface_ok(src);
    assert_eq!(iface.entry_points.len(), 2);
    let vs = iface.entry_point("vs", ShaderStage::Vertex).expect("vs");
    assert_eq!(vs.inputs.len(), 1);
    assert_eq!(vs.inputs[0].builtin, Some(Builtin::VertexIndex));
    assert_eq!(vs.outputs.len(), 2);
    assert_eq!(vs.outputs[0].builtin, Some(Builtin::Position));
    let fs = iface.entry_point("fs", ShaderStage::Fragment).expect("fs");
    assert_eq!(fs.inputs[0].location, Some(0));
    assert!(iface.validate_vertex_fragment("vs", "fs").is_ok());
    assert!(validate_inter_stage(vs, fs).is_ok());

    // Builtin availability by stage/direction.
    assert!(matches!(
        iface_err("@vertex fn vs(@builtin(position) p: vec4<f32>) -> @builtin(position) vec4<f32> { return p; }"),
        InterfaceErrorKind::BuiltinNotAvailable { .. }
    ));
    assert!(matches!(
        iface_err("@vertex fn vs(@builtin(vertex_index) i: i32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }"),
        InterfaceErrorKind::InvalidBuiltinType { .. }
    ));
    assert!(matches!(
        iface_err("@fragment fn fs(@builtin(front_facing) f: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }"),
        InterfaceErrorKind::InvalidBuiltinType { .. }
    ));
    // front_facing (bool) and frag_depth (f32) are accepted.
    iface_ok(
        "@fragment fn fs(@builtin(front_facing) f: bool) -> @builtin(frag_depth) f32 { return 0.0; }",
    );
    // sample_mask is both a fragment input and a fragment output.
    iface_ok(
        "@fragment fn fs(@builtin(sample_mask) m: u32) -> @builtin(sample_mask) u32 { return m; }",
    );

    // Entry point structural rules.
    assert!(matches!(
        iface_err("@vertex fn vs() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }"),
        InterfaceErrorKind::MissingVertexPosition
    ));
    assert!(matches!(
        iface_err("@vertex fn vs() {}"),
        InterfaceErrorKind::MissingVertexReturn
    ));
    assert!(matches!(
        iface_err("@compute fn cs() {}"),
        InterfaceErrorKind::MissingWorkgroupSize
    ));
    assert!(matches!(
        iface_err("@compute @workgroup_size(1) fn cs() -> i32 { return 0; }"),
        InterfaceErrorKind::ComputeMustNotReturn
    ));
    assert!(matches!(
        iface_err("@compute @workgroup_size(1) fn cs(@location(0) x: f32) {}"),
        InterfaceErrorKind::ComputeUserDefinedIo
    ));
    assert!(matches!(
        iface_err("@workgroup_size(1) fn helper() {}"),
        InterfaceErrorKind::WorkgroupSizeNotAllowed
    ));
    assert!(matches!(
        iface_err(
            "@vertex @workgroup_size(1) fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }"
        ),
        InterfaceErrorKind::WorkgroupSizeNotAllowed
    ));

    // Workgroup size evaluation and limits (defaults: 256 / 256 / 64 / 256).
    let compute = "@compute @workgroup_size(8, 4, 2) fn cs() {}";
    let iface = iface_ok(compute);
    assert_eq!(iface.entry_points[0].workgroup_size, Some([8, 4, 2]));
    let iface = iface_ok("@compute @workgroup_size(8) fn cs() {}");
    assert_eq!(iface.entry_points[0].workgroup_size, Some([8, 1, 1]));
    assert!(matches!(
        iface_err("@compute @workgroup_size(0) fn cs() {}"),
        InterfaceErrorKind::WorkgroupSizeNotPositive { .. }
    ));
    assert!(matches!(
        iface_err("@compute @workgroup_size(-1) fn cs() {}"),
        InterfaceErrorKind::WorkgroupSizeNotPositive { .. }
    ));
    assert!(matches!(
        iface_err("@compute @workgroup_size(257) fn cs() {}"),
        InterfaceErrorKind::WorkgroupSizeTooLarge { .. }
    ));
    assert!(matches!(
        iface_err("@compute @workgroup_size(8, 8, 5) fn cs() {}"),
        InterfaceErrorKind::WorkgroupInvocationsTooLarge { .. }
    ));
    // 16*16=256 is exactly the limit; 8*8*4 = 256 is exactly the limit; z=64.
    iface_ok("@compute @workgroup_size(16, 16, 1) fn cs() {}");
    iface_ok("@compute @workgroup_size(8, 8, 4) fn cs() {}");
    iface_ok("@compute @workgroup_size(1, 1, 64) fn cs() {}");
    assert!(matches!(
        iface_err("@compute @workgroup_size(1, 1, 65) fn cs() {}"),
        InterfaceErrorKind::WorkgroupSizeTooLarge { dimension: 2, .. }
    ));

    // Location limits: default max_vertex_attributes = max_inter_stage = 16,
    // max_color_attachments = 8.
    iface_ok(
        "@fragment fn fs(@location(15) x: f32) -> @location(7) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert!(matches!(
        iface_err("@fragment fn fs(@location(16) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }"),
        InterfaceErrorKind::LocationLimitExceeded { .. }
    ));
    assert!(matches!(
        iface_err("@fragment fn fs(@location(0) x: f32) -> @location(8) vec4<f32> { return vec4<f32>(0.0); }"),
        InterfaceErrorKind::LocationLimitExceeded { .. }
    ));
    // Duplicate locations on inputs; the same number is fine on input and
    // output.
    assert!(matches!(
        iface_err("@fragment fn fs(@location(0) a: f32, @location(0) b: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }"),
        InterfaceErrorKind::DuplicateLocation { .. }
    ));
    iface_ok(
        "@fragment fn fs(@location(0) a: f32, @location(1) b: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );

    // The inter-stage variable count limit is checked before location bounds.
    let mut src = String::from("@vertex fn vs() -> @builtin(position) vec4<f32> {\n");
    let mut i = 0;
    while i < 17 {
        src.push_str("    var v");
        src.push_str(&i.to_string());
        src.push_str(": f32 = 0.0;\n");
        i += 1;
    }
    src.push_str("    return vec4<f32>(0.0);\n}\n");
    // The above only makes locals; build an output struct with 17 locations.
    let mut out = String::from("struct O {\n    @builtin(position) pos: vec4<f32>,\n");
    i = 0;
    while i < 17 {
        out.push_str("    @location(");
        out.push_str(&i.to_string());
        out.push_str(") m");
        out.push_str(&i.to_string());
        out.push_str(": f32,\n");
        i += 1;
    }
    out.push_str("}\n@vertex fn vs() -> O { return O(vec4<f32>(0.0), ");
    i = 0;
    while i < 17 {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str("0.0");
        i += 1;
    }
    out.push_str("); }\n");
    assert!(matches!(
        iface_err(&out),
        InterfaceErrorKind::TooManyInterStageVariables { .. }
    ));

    // Custom limits + check_limits = false.
    let mut limits = Limits::defaults();
    limits.max_inter_stage_shader_variables = 2;
    let f = module_of("@fragment fn fs(@location(1) x: f32, @location(2) y: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }");
    let ctx = InterfaceValidationContext::new(limits.clone());
    assert!(validate_shader_interface(&f, &ctx).is_err());
    let ctx = InterfaceValidationContext::without_limit_checks(limits);
    assert!(validate_shader_interface(&f, &ctx).is_ok());
}

#[test]
fn interface_interpolation_bindings_interstage_probe() {
    // Floating-point varyings default to perspective+center; integer varyings
    // require @interpolate(flat).
    let src = r#"
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) f: f32, @location(1) i: i32 }
@vertex fn vs() -> VOut { return VOut(vec4<f32>(0.0), 0.0, 0); }
@fragment fn fs(@location(0) f: f32, @location(1) @interpolate(flat) i: i32) -> @location(0) vec4<f32> { return vec4<f32>(f); }
"#;
    assert!(matches!(
        iface_err(src),
        InterfaceErrorKind::InterpolationMissing { .. }
    ));
    let src2 = r#"
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) f: f32, @location(1) @interpolate(flat) i: i32 }
@vertex fn vs() -> VOut { return VOut(vec4<f32>(0.0), 0.0, 0); }
@fragment fn fs(@location(0) @interpolate(perspective, center) f: f32, @location(1) @interpolate(flat) i: i32) -> @location(0) vec4<f32> { return vec4<f32>(f); }
"#;
    let iface = iface_ok(src2);
    let vs = &iface.entry_points[0];
    let fs = &iface.entry_points[1];
    assert!(validate_inter_stage(vs, fs).is_ok());

    // Invalid interpolation combinations.
    assert!(matches!(
        iface_err("@vertex fn vs() -> @location(0) @interpolate(linear, first) f32 { return 0.0; }"),
        InterfaceErrorKind::InvalidAttribute { .. }
    ));
    assert!(matches!(
        iface_err("@vertex fn vs() -> @location(0) @interpolate(flat, center) f32 { return 0.0; }"),
        InterfaceErrorKind::InvalidAttribute { .. }
    ));
    // A builtin cannot carry @interpolate.
    assert!(matches!(
        iface_err("@fragment fn fs(@builtin(position) @interpolate(flat) p: vec4<f32>) -> @location(0) vec4<f32> { return p; }"),
        InterfaceErrorKind::InterpolateRequiresLocation
    ));

    // Inter-stage matching: missing output, type mismatch, interpolation
    // mismatch.
    let vs_src = "@vertex fn vs() -> @location(0) f32 { return 0.0; }";
    let _ = vs_src;
    let vs = iface_ok(
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    );
    let fs = iface_ok(
        "@fragment fn fs(@location(0) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert!(matches!(
        validate_inter_stage(&vs.entry_points[0], &fs.entry_points[0]),
        Err(e) if matches!(e.kind, InterfaceErrorKind::MissingVertexOutput { .. })
    ));

    let pair = |vs: &str, fs: &str| -> Result<(), InterfaceErrorKind> {
        let vi = iface_ok(vs);
        let fi = iface_ok(fs);
        match validate_inter_stage(&vi.entry_points[0], &fi.entry_points[0]) {
            Ok(()) => Ok(()),
            Err(e) => Err(e.kind),
        }
    };
    let vs_bad = r#"struct O { @builtin(position) pos: vec4<f32>, @location(0) v: vec2<f32> } @vertex fn vs() -> O { return O(vec4<f32>(0.0), vec2<f32>(0.0)); }"#;
    let fs_bad_type = "@fragment fn fs(@location(0) v: vec3<f32>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }";
    assert!(matches!(
        pair(vs_bad, fs_bad_type),
        Err(InterfaceErrorKind::InterStageTypeMismatch { .. })
    ));
    let vs_flat = r#"struct O { @builtin(position) pos: vec4<f32>, @location(0) @interpolate(flat) v: f32 } @vertex fn vs() -> O { return O(vec4<f32>(0.0), 0.0); }"#;
    let fs_linear = "@fragment fn fs(@location(0) v: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }";
    assert!(matches!(
        pair(vs_flat, fs_linear),
        Err(InterfaceErrorKind::InterStageInterpolationMismatch { .. })
    ));
    assert!(pair(vs_flat, "@fragment fn fs(@location(0) @interpolate(flat) v: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }").is_ok());

    // @invariant only on @builtin(position) (vertex output / fragment input).
    assert!(matches!(
        iface_err("@vertex fn vs() -> @location(0) @invariant f32 { return 0.0; }"),
        InterfaceErrorKind::InvariantNotAllowed { .. }
    ));
    iface_ok(
        "struct O { @builtin(position) @invariant pos: vec4<f32>, @location(0) v: f32 } @vertex fn vs() -> O { return O(vec4<f32>(0.0), 0.0); }",
    );

    // Resource bindings.
    let base = "@group(0) @binding(0) var<uniform> u: vec4<f32>; @vertex fn vs() -> @builtin(position) vec4<f32> { return u; }";
    let iface = iface_ok(base);
    assert_eq!(iface.bindings.len(), 1);
    assert_eq!(iface.bindings[0].group, 0);
    assert_eq!(iface.bindings[0].binding, 0);
    assert!(matches!(
        iface_err("@binding(0) var<uniform> u: vec4<f32>;"),
        InterfaceErrorKind::MissingResourceBinding { .. }
    ));
    assert!(matches!(
        iface_err("@group(0) var<uniform> u: vec4<f32>;"),
        InterfaceErrorKind::MissingResourceBinding { .. }
    ));
    assert!(matches!(
        iface_err("@group(0) @binding(0) var<uniform> u: vec4<f32>; @group(0) @binding(0) var<uniform> v: vec4<f32>;"),
        InterfaceErrorKind::DuplicateBinding { .. }
    ));
    assert!(matches!(
        iface_err("@group(4) @binding(0) var<uniform> u: vec4<f32>;"),
        InterfaceErrorKind::BindingGroupTooLarge { .. }
    ));
    assert!(matches!(
        iface_err("@group(0) @binding(1000) var<uniform> u: vec4<f32>;"),
        InterfaceErrorKind::BindingIndexTooLarge { .. }
    ));
    assert!(matches!(
        iface_err("@group(0) @binding(0) var<private> x: i32;"),
        InterfaceErrorKind::BindingOnNonResource { .. }
    ));
    // A handle variable (implicit handle address space) is a resource.
    let iface = iface_ok("@group(0) @binding(0) var t: texture_2d<f32>; @group(0) @binding(1) var s: sampler;");
    assert_eq!(iface.bindings.len(), 2);
    // mix of group/binding limits on custom limits.
    let mut limits = Limits::defaults();
    limits.max_bind_groups = 1;
    limits.max_bindings_per_bind_group = 2;
    let m = module_of("@group(1) @binding(0) var<uniform> u: vec4<f32>;");
    assert!(validate_shader_interface(&m, &InterfaceValidationContext::new(limits.clone())).is_err());
    let m = module_of("@group(0) @binding(2) var<uniform> u: vec4<f32>;");
    assert!(validate_shader_interface(&m, &InterfaceValidationContext::new(limits.clone())).is_err());
    assert!(validate_shader_interface(&m, &InterfaceValidationContext::without_limit_checks(limits)).is_ok());
}

// ===========================================================================
// 4. semantics — types, layout, scoping
// ===========================================================================

fn sem_ok(source: &str) -> SemanticProgram {
    match check_module(&module_of(source)) {
        Ok(program) => program,
        Err(errors) => panic!("check_module failed: {:?}\n{source}", errors),
    }
}

fn sem_err(source: &str) -> SemanticErrorKind {
    match check_module(&module_of(source)) {
        Err(errors) => errors[0].kind,
        Ok(_) => panic!("check_module unexpectedly ok for {source:?}"),
    }
}

#[test]
fn semantics_types_layout_and_scoping_probe() {
    // Type aliases and size/align queries.
    let p = sem_ok("alias F = f32; alias V3 = vec3<f32>; alias M32 = mat3x2<f32>; alias M23 = mat2x3<f32>; alias A = array<vec3<f32>, 2>;");
    let layout = |p: &SemanticProgram, name: &str| -> (u32, Option<u32>, Option<u32>) {
        let alias = p.alias_by_name(name).expect("alias");
        let l = p.layout_of(&alias.ty).expect("layout");
        (l.align, l.size, l.stride)
    };
    assert_eq!(layout(&p, "F"), (4, Some(4), None));
    assert_eq!(layout(&p, "V3"), (16, Some(12), None), "AlignOf(vec3<f32>)=16 SizeOf=12");
    assert_eq!(layout(&p, "M32"), (8, Some(24), None), "mat3x2: 3 columns of vec2");
    assert_eq!(layout(&p, "M23"), (16, Some(32), None), "mat2x3: 2 columns of vec3");
    assert_eq!(layout(&p, "A"), (16, Some(32), Some(16)), "array<vec3,2> stride 16");

    // Structural layout: members, @align, @size.
    let p = sem_ok(
        "struct S { a: f32, b: vec2<f32> }\nstruct T { a: f32, @align(16) b: f32 }\nstruct U { a: f32, @size(8) b: f32 }",
    );
    let s = p.struct_by_name("S").unwrap();
    let l = s.layout.as_ref().unwrap();
    assert_eq!((l.align, l.size), (8, Some(16)));
    assert_eq!(s.members[0].offset, Some(0));
    assert_eq!(s.members[1].offset, Some(8));
    let t = p.struct_by_name("T").unwrap();
    let l = t.layout.as_ref().unwrap();
    assert_eq!((l.align, l.size), (16, Some(32)));
    assert_eq!(t.members[1].offset, Some(16));
    let u = p.struct_by_name("U").unwrap();
    let l = u.layout.as_ref().unwrap();
    assert_eq!((l.align, l.size), (4, Some(12)));
    assert_eq!(u.members[1].offset, Some(4));
    assert_eq!(u.members[1].size, Some(8));

    // Layout attribute errors.
    assert_eq!(
        sem_err("struct S { a: f32, @align(3) b: f32 }"),
        SemanticErrorKind::InvalidAttribute
    );
    assert_eq!(
        sem_err("struct S { a: f32, @size(2) b: f32 }"),
        SemanticErrorKind::InvalidAttribute
    );

    // Runtime-sized arrays: only last member of a struct, only storage.
    sem_ok("struct S { a: f32, b: array<f32> }\n@group(0) @binding(0) var<storage> s: S;");
    assert_eq!(
        sem_err("struct S { a: array<f32>, b: f32 }"),
        SemanticErrorKind::InvalidStructMember
    );
    assert_eq!(
        sem_err("struct S { a: array<array<f32>, 4> }"),
        SemanticErrorKind::InvalidType
    );
    assert_eq!(
        sem_err("var<private> x: array<f32>;"),
        SemanticErrorKind::NotConstructible
    );
    let wg = sem_err("var<workgroup> w: array<f32>;");
    assert!(
        wg == SemanticErrorKind::NotConstructible || wg == SemanticErrorKind::InvalidAddressSpaceUse,
        "workgroup runtime-sized array error: {wg:?}"
    );

    // By-value struct cycles; zero-length arrays.
    assert_eq!(
        sem_err("struct A { b: B }\nstruct B { a: A }"),
        SemanticErrorKind::CyclicType
    );
    assert_eq!(
        sem_err("struct S { a: array<f32, 0> }"),
        SemanticErrorKind::InvalidArrayLength
    );

    // Address spaces / access modes.
    sem_ok("var<private> a: i32; var<private> b: i32 = 1; var<workgroup> w: array<f32, 4>; var<storage, read_write> s: array<u32>; var<storage> r: array<u32>; var<uniform> u: vec4<f32>;");
    sem_ok("var t: texture_2d<f32>; var sm: sampler; @group(0) @binding(0) var<uniform> u: vec4<f32>;");
    assert_eq!(
        sem_err("var<workgroup> w: array<f32, 4> = array<f32, 4>(0.0, 0.0, 0.0, 0.0);"),
        SemanticErrorKind::InvalidAddressSpaceUse
    );
    sem_ok("var<private> x: i32; fn f() { let p = &x; }");
}

#[test]
fn semantics_decl_rules_probe() {
    // Module-scope duplicate names across declaration kinds.
    assert_eq!(
        sem_err("const A = 1; const A = 2;"),
        SemanticErrorKind::DuplicateDeclaration
    );
    assert_eq!(
        sem_err("struct S { a: f32 } fn S() {}"),
        SemanticErrorKind::DuplicateDeclaration
    );
    assert_eq!(
        sem_err("struct S { a: f32, a: f32 }"),
        SemanticErrorKind::DuplicateDeclaration
    );
    // Local shadowing: nested blocks may shadow; same scope/params may not.
    sem_ok("fn f() { let x = 1; { let x = 2; } }");
    assert_eq!(
        sem_err("fn f() { let x = 1; let x = 2; }"),
        SemanticErrorKind::DuplicateDeclaration
    );
    assert_eq!(
        sem_err("fn f(x: i32) { let x = 1; }"),
        SemanticErrorKind::DuplicateDeclaration
    );
    // Use before declaration.
    assert_eq!(
        sem_err("fn f() { let a = b; let b = 1; }"),
        SemanticErrorKind::UnknownIdentifier
    );
    // Forward module references are allowed.
    sem_ok("fn f() -> i32 { return g(); } fn g() -> i32 { return 1; }");
    // `let` concretises abstract literals; `const` keeps them abstract.
    sem_ok("fn f() { const c = 1; let y: u32 = c; }");
    assert_eq!(
        sem_err("fn f() { let x = 1; let y: u32 = x; }"),
        SemanticErrorKind::TypeMismatch
    );
    // const_assert.
    sem_ok("const_assert 1 < 2;");
    assert_eq!(sem_err("const_assert 1;"), SemanticErrorKind::NonBoolCondition);
    assert_eq!(sem_err("const_assert 1 == 2;"), SemanticErrorKind::ConstAssertFailed);
    // Literal representability.
    assert_eq!(
        sem_err("fn f() { let x: u32 = -1; }"),
        SemanticErrorKind::LiteralOutOfRange
    );
    assert_eq!(
        sem_err("fn f() { let x: i32 = 2147483648; }"),
        SemanticErrorKind::LiteralOutOfRange
    );
    sem_ok("fn f() { let x: i32 = 2147483647; let y: u32 = 4294967295u; }");

    // Address-space rules.
    assert_eq!(
        sem_err("var x: i32;"),
        SemanticErrorKind::InvalidAddressSpace
    );
    assert_eq!(
        sem_err("var<private> t: texture_2d<f32>;"),
        SemanticErrorKind::InvalidAddressSpace
    );
    assert_eq!(
        sem_err("var<private> a: atomic<u32>;"),
        SemanticErrorKind::NotConstructible
    );
    assert_eq!(
        sem_err("var<storage, read> a: atomic<u32>;"),
        SemanticErrorKind::InvalidAddressSpaceUse
    );
    sem_ok("var<storage, read_write> a: atomic<u32>; var<workgroup> w: atomic<u32>;");
    assert_eq!(
        sem_err("var<uniform> a: atomic<u32>;"),
        SemanticErrorKind::NotConstructible
    );

    // Override-sized arrays: workgroup only.
    sem_ok("override N: u32; var<workgroup> w: array<f32, N>;");
    assert_eq!(
        sem_err("override N: u32; var<private> x: array<f32, N>;"),
        SemanticErrorKind::NotConstructible
    );
    assert_eq!(
        sem_err("override N: u32; var<uniform> x: array<f32, N>;"),
        SemanticErrorKind::NotHostShareable
    );
}

// ===========================================================================
// 5. semantics — expressions, statements, entry points
// ===========================================================================

#[test]
fn semantics_expression_and_pointer_probe() {
    // Arithmetic typing: vectors don't broadcast scalars; matrices do.
    // WGSL's mixed scalar/vector arithmetic table allows scalar operands on
    // either side for + - * / (checked below in the cross-module probe too).
    sem_ok("fn f() { let a = vec2<f32>(1.0) + vec2<f32>(2.0); let b = vec2<f32>(1.0) * 2.0; }");
    sem_ok("fn f() { let a = vec2<f32>(1.0) + 2.0; let b = 2.0 + vec2<f32>(1.0); let c = vec2<f32>(1.0) - 2.0; let d = 2.0 - vec2<f32>(1.0); let e = vec2<f32>(1.0) / 2.0; }");
    sem_ok("fn f() { let m = mat2x2<f32>(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0)); let v = vec2<f32>(1.0); let a = m * v; let b = v * m; let c = m * m; let d = m * 2.0; let e = 2.0 * m; let g = m + m; }");
    assert_eq!(
        sem_err("fn f() { let a = vec3<f32>(1.0) * mat2x2<f32>(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0)); }"),
        SemanticErrorKind::InvalidOperand
    );
    // Comparison yields bool vectors; && and || require scalar bool.
    sem_ok("fn f() { let b = vec2<f32>(1.0) < vec2<f32>(2.0); let c = vec2<bool>(true) & vec2<bool>(false); }");
    assert_eq!(
        sem_err("fn f() { let b = true && vec2<bool>(true); }"),
        SemanticErrorKind::InvalidOperand
    );
    assert_eq!(
        sem_err("fn f() { let b = 1 && true; }"),
        SemanticErrorKind::InvalidOperand
    );
    // `^` on bool is not a WGSL operator.
    assert_eq!(
        sem_err("fn f() { let b = true ^ false; }"),
        SemanticErrorKind::InvalidOperand
    );
    // WGSL `%` is defined for floating point too (e1 - e2 * trunc(e1/e2)).
    sem_ok("fn f() { let b = 1.0 % 1.0; let c = vec2<f32>(1.0) % 1.0; }");
    // WGSL shifts require a u32 (or abstract-int) shift amount.
    sem_ok("fn f() { let a = 1u << 2u; let b = 1u << 2; let c = vec2<u32>(1u, 2u) << vec2<u32>(1u, 1u); }");
    assert_eq!(
        sem_err("fn f() { let a = 1u << 2i; }"),
        SemanticErrorKind::InvalidOperand
    );

    // Vector swizzles and indexing.
    sem_ok("fn f() { var v = vec4<f32>(0.0); v.x = 1.0; let a = v.xy; let b = v.rgba; let c = v.x; }");
    assert_eq!(
        sem_err("fn f() { var v = vec3<f32>(0.0); let a = v.xyzw; }"),
        SemanticErrorKind::InvalidSwizzle
    );
    assert_eq!(
        sem_err("fn f() { let a = vec2<f32>(1.0)[2]; }"),
        SemanticErrorKind::IndexOutOfBounds
    );
    assert_eq!(
        sem_err("fn f() { let a = vec3<f32>(1.0)[3u]; }"),
        SemanticErrorKind::IndexOutOfBounds
    );
    sem_ok("fn f() { let v = vec3<f32>(1.0); var i = 0u; let a = v[i]; let m = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0)); let c = m[2][1]; }");
    assert_eq!(
        sem_err("fn f() { let a = vec2<f32>(1.0)[1.0]; }"),
        SemanticErrorKind::InvalidIndexType
    );

    // Pointers and references.
    sem_ok("fn f() { var x: i32 = 0; let p: ptr<function, i32> = &x; *p = 1; *p += 1; let q = &x; let r = q; }");
    sem_ok("fn f(px: ptr<function, i32>) { *px = 1; }");
    // WGSL: a let declaration is a value, not a reference; `&x` on a let is
    // not an addressable reference.
    assert_eq!(
        sem_err("fn f() { let x = 1; let p = &x; *p = 2; }"),
        SemanticErrorKind::AddressOfNonReference
    );
    assert_eq!(
        sem_err("fn f() { let x = 1; x = 2; }"),
        SemanticErrorKind::InvalidAssignmentTarget
    );
    sem_ok("fn f() { var x = 1; x = 2; x += 1; x++; x--; }");
    assert_eq!(
        sem_err("fn f() { let x = 1; *x; }"),
        SemanticErrorKind::NotDereferenceable
    );
    assert_eq!(
        sem_err("fn f() { &1; }"),
        SemanticErrorKind::AddressOfNonReference
    );
    assert_eq!(
        sem_err("var<uniform> u: i32; fn f() { let p = &u; *p = 1; }"),
        SemanticErrorKind::ImmutableAssignment
    );
    assert_eq!(
        sem_err("var<uniform> u: i32; fn f() { u = 1; }"),
        SemanticErrorKind::ImmutableAssignment
    );

    // Constructors.
    sem_ok("fn f() { let a = vec3<f32>(1.0, 2.0, 3.0); let b = vec3<f32>(vec2<f32>(1.0, 2.0), 3.0); let c = vec2<f32>(1.0); let d = vec2<f32>(); let e = array<f32, 2>(1.0, 2.0); let g = array<f32>(1.0, 2.0); }");
    assert_eq!(
        sem_err("fn f() { let a = vec2<f32>(1.0, 2.0, 3.0); }"),
        SemanticErrorKind::InvalidConversion
    );
    sem_ok("fn f() { let a = vec2(1.0, 2.0); let b = vec2(1, 2); let c = vec3(1.0, 2.0, 3.0); }");
    assert_eq!(
        sem_err("fn f() { let a = vec2(1i, 2.0); }"),
        SemanticErrorKind::TypeMismatch
    );
}

#[test]
fn semantics_statements_entrypoints_probe() {
    // Return-path analysis.
    sem_ok("fn f() -> i32 { if true { return 1; } else { return 2; } }");
    sem_ok("fn f() -> i32 { loop { return 1; } }");
    assert_eq!(
        sem_err("fn f() -> i32 { if true { return 1; } }"),
        SemanticErrorKind::MissingReturn
    );
    assert_eq!(
        sem_err("fn f() -> i32 { }"),
        SemanticErrorKind::MissingReturn
    );
    assert_eq!(
        sem_err("fn f() -> i32 { return; }"),
        SemanticErrorKind::MissingReturnValue
    );
    assert_eq!(
        sem_err("fn f() { return 1; }"),
        SemanticErrorKind::UnexpectedReturnValue
    );
    // Continue/break rules.
    assert_eq!(sem_err("fn f() { break; }"), SemanticErrorKind::BreakOutsideLoop);
    assert_eq!(sem_err("fn f() { continue; }"), SemanticErrorKind::ContinueOutsideLoop);
    sem_ok("fn f() { loop { break; } while true { continue; } for (;;) { break; } }");
    assert_eq!(
        sem_err("fn f() { loop { continuing { break; } } }"),
        SemanticErrorKind::InvalidBreak
    );
    assert_eq!(
        sem_err("fn f() { loop { continuing { continue; } } }"),
        SemanticErrorKind::InvalidContinue
    );
    assert_eq!(
        sem_err("fn f() { loop { continuing { return; } } }"),
        SemanticErrorKind::ReturnInContinuing
    );
    sem_ok("fn f() { loop { continuing { break if true; } } }");
    assert_eq!(
        sem_err("fn f() { loop { continuing { break if 1; } } }"),
        SemanticErrorKind::NonBoolCondition
    );
    assert_eq!(
        sem_err("fn f() { if 1 { } }"),
        SemanticErrorKind::NonBoolCondition
    );
    assert_eq!(
        sem_err("fn f() { while 1 { } }"),
        SemanticErrorKind::NonBoolCondition
    );

    // discard: only reachable from a fragment entry point.
    assert_eq!(
        sem_err("@vertex fn vs() -> @builtin(position) vec4<f32> { discard; return vec4<f32>(0.0); }"),
        SemanticErrorKind::DiscardOutsideFragment
    );
    sem_ok("@fragment fn fs() -> @location(0) vec4<f32> { discard; return vec4<f32>(0.0); }");
    sem_ok("fn helper() { discard; } @fragment fn fs() -> @location(0) vec4<f32> { helper(); return vec4<f32>(0.0); }");
    assert_eq!(
        sem_err("fn helper() { discard; } @vertex fn vs() -> @builtin(position) vec4<f32> { helper(); return vec4<f32>(0.0); }"),
        SemanticErrorKind::DiscardOutsideFragment
    );

    // Function calls: recursion, entry points, must_use.
    assert_eq!(sem_err("fn f() { f(); }"), SemanticErrorKind::RecursiveFunction);
    assert_eq!(
        sem_err("fn f() { g(); } fn g() { f(); }"),
        SemanticErrorKind::RecursiveFunction
    );
    assert_eq!(
        sem_err("@compute @workgroup_size(1) fn cs() {} fn f() { cs(); }"),
        SemanticErrorKind::CallEntryPoint
    );
    sem_ok("@must_use fn f() -> i32 { return 1; } fn g() { let x = f(); }");
    assert_eq!(
        sem_err("@must_use fn f() -> i32 { return 1; } fn g() { f(); }"),
        SemanticErrorKind::MustUseResult
    );
    // Wrong argument count / type.
    assert_eq!(
        sem_err("fn f(x: i32) {} fn g() { f(); }"),
        SemanticErrorKind::InvalidArgumentCount
    );
    assert_eq!(
        sem_err("fn f(x: i32) {} fn g() { f(1.0); }"),
        SemanticErrorKind::TypeMismatch
    );

    // Entry points.
    sem_ok("@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }");
    sem_ok("@fragment fn fs(@location(0) c: vec4<f32>) -> @location(0) vec4<f32> { return c; }");
    sem_ok("@compute @workgroup_size(8, 4, 2) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {}");
    assert_eq!(
        sem_err("@compute fn cs() {}"),
        SemanticErrorKind::MissingWorkgroupSize
    );
    assert_eq!(
        sem_err("@compute @workgroup_size(8) fn cs() -> i32 { return 1; }"),
        SemanticErrorKind::InvalidEntryPointResult
    );
    assert_eq!(
        sem_err("@compute @workgroup_size(8) fn cs(@location(0) x: f32) {}"),
        SemanticErrorKind::InvalidEntryPointParameter
    );
    assert_eq!(
        sem_err("@vertex fn vs() -> vec4<f32> { return vec4<f32>(0.0); }"),
        SemanticErrorKind::MissingVertexPosition
    );
    assert_eq!(
        sem_err("@vertex @fragment fn f() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }"),
        SemanticErrorKind::MultipleStageAttributes
    );
    assert_eq!(
        sem_err("@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); } @fragment fn fs(@location(0) c: vec4<f32>) -> f32 { return 1.0; }"),
        SemanticErrorKind::InvalidEntryPointResult
    );
    // @workgroup_size placement / values on compute entry points.
    assert_eq!(
        sem_err("@compute @workgroup_size() fn cs() {}"),
        SemanticErrorKind::InvalidWorkgroupSize
    );
    assert_eq!(
        sem_err("@compute @workgroup_size(0) fn cs() {}"),
        SemanticErrorKind::InvalidWorkgroupSize
    );
    let p = sem_ok("@compute @workgroup_size(8, 4, 2) fn cs() {}");
    assert_eq!(p.entry_points[0].workgroup_size, Some([8, 4, 2]));
    assert_eq!(p.functions[0].stage, Some(ShaderStage::Compute));
}

// ===========================================================================
// 6. cross-module consistency
// ===========================================================================

#[test]
fn cross_module_wgsl_rule_consistency_probe() {
    // A WGSL-valid module must pass both the evaluator and the semantic
    // checker where they overlap.
    let good = "const N = 4; const M: u32 = N; const_assert N == 4;";
    assert!(evaluate_module_constants(&module_of(good)).is_ok());
    assert!(check_module(&module_of(good)).is_ok());

    // A WGSL-invalid const expression must be rejected by both layers.
    let bad_bool_xor = "const B = true ^ false;";
    let ce_bad = evaluate_module_constants(&module_of(bad_bool_xor)).is_err();
    let sem_bad = check_module(&module_of(bad_bool_xor)).is_err();
    assert!(
        ce_bad && sem_bad,
        "const_eval rejected={ce_bad}, semantics rejected={sem_bad} for `{bad_bool_xor}`"
    );

    let bad_shift = "const S = 1u << 1i;";
    let ce_bad = evaluate_module_constants(&module_of(bad_shift)).is_err();
    let sem_bad = check_module(&module_of(bad_shift)).is_err();
    assert!(
        ce_bad && sem_bad,
        "const_eval rejected={ce_bad}, semantics rejected={sem_bad} for `{bad_shift}`"
    );

    // Shared evaluations agree: workgroup size and array length.
    let src = "const N: u32 = 4u; @compute @workgroup_size(N, 2) fn cs() {}";
    let p = sem_ok(src);
    assert_eq!(p.entry_points[0].workgroup_size, Some([4, 2, 1]));
    let iface = iface_ok(src);
    assert_eq!(iface.entry_points[0].workgroup_size, Some([4, 2, 1]));
    let module = module_of("const N: u32 = 4u; @compute @workgroup_size(N, 2) fn cs() {}");
    let c = evaluate_module_constants(&module).unwrap();
    let func = match &module.items[1] {
        wgpu_rattle::wgsl_parser::ModuleItem::Function(f) => f,
        _ => panic!("expected fn"),
    };
    assert_eq!(
        eval_function_workgroup_size(func, &c.env).unwrap().unwrap().as_array(),
        [4, 2, 1]
    );
    assert_eq!(eval_array_length(&parse_type("array<f32, N>").unwrap(), &c.env), Ok(4));
    let _ = (AddressSpace::Function, ArraySize::Fixed(4), ScalarType::F32, Type::Void, ConstantsUsed);
}

// Keep the imports used even if a probe above is edited later.
struct ConstantsUsed;

// ===========================================================================
// 7. WGSL mixed scalar/vector arithmetic (current WGSL spec, mixed table)
// ===========================================================================

#[test]
fn wgsl_mixed_scalar_vector_arithmetic_probe() {
    // WGSL "Binary arithmetic expressions with mixed scalar and vector
    // operands": ev op es, es op ev, ev op V(es) for + - * / (S numeric,
    // V = vecN<S>). The semantic checker accepts these; the const evaluator
    // must agree on constant expressions.
    let mixed = [
        "vec2<f32>(1.0, 2.0) * 2.0",
        "2.0 * vec2<f32>(1.0, 2.0)",
        "vec2<f32>(1.0, 2.0) + 1.0",
        "1.0 + vec2<f32>(1.0, 2.0)",
        "vec2<f32>(1.0, 2.0) - 1.0",
        "2.0 - vec2<f32>(1.0, 2.0)",
        "vec2<f32>(1.0, 2.0) / 2.0",
        "2.0 / vec2<f32>(1.0, 2.0)",
    ];
    let mut failures: Vec<String> = Vec::new();
    for src in mixed {
        if let Err(error) = ce(src) {
            failures.push(format!("{src} -> {error:?}"));
        }
    }
    assert!(failures.is_empty(), "const_eval rejects WGSL mixed scalar/vector arithmetic: {failures:?}");
    // And the values are component-wise.
    let v = ev("vec2<f32>(1.0, 2.0) * 2.0");
    let parts = vec_vals(&v);
    assert_eq!(parts, vec![f32v(2.0), f32v(4.0)]);
}

#[test]
fn semantics_integer_dot_and_float_remainder_probe() {
    // WGSL `dot` is defined for integer vectors too, returning the integer type.
    sem_ok("fn f() { let d: i32 = dot(vec2(1, 2), vec2(3, 4)); let e: u32 = dot(vec2(1u, 2u), vec2(3u, 4u)); }");
    // WGSL `%` is defined for floats (e1 - e2 * trunc(e1/e2)).
    sem_ok("fn f() { let r: f32 = 1.5 % 1.0; }");
    // const_eval's documented `dot` limitation returns an abstract float for
    // integer inputs, unlike WGSL and the semantic checker.
    let d = ev("dot(vec2(1, 2), vec2(3, 4))");
    assert_eq!(d, ai(11), "WGSL dot on integer vectors returns an integer; got {d:?}");
}

#[test]
fn semantics_scoping_shadowing_and_const_context_probe() {
    // Inner scopes (including function bodies) may shadow module-scope names.
    sem_ok("const X = 1; fn f() { let X = 2; }");
    assert_eq!(sem_err("fn f() { let x = 1; { let x = 2; } let x = 3; }"), SemanticErrorKind::DuplicateDeclaration);
    // A `for` header variable is scoped to the loop only.
    assert_eq!(
        sem_err("fn f() { for (var i = 0; i < 1; i++) {} let x = i; }"),
        SemanticErrorKind::UnknownIdentifier
    );
    sem_ok("fn f() { for (var i = 0; i < 1; i++) { let x = i; } }");
    // Unknown type name.
    assert_eq!(
        sem_err("fn f() { let x: Nope = 1; }"),
        SemanticErrorKind::UnknownType
    );
    // Const expressions cannot call functions or read runtime variables.
    assert_eq!(
        sem_err("fn g() -> i32 { return 1; } fn f() { const c = g(); }"),
        SemanticErrorKind::NonConstExpression
    );
    assert_eq!(
        sem_err("var<private> v: i32; const X = v;"),
        SemanticErrorKind::NonConstExpression
    );
    sem_ok("fn f() { const c = 1 + 2; let x: u32 = c; }");
    // Booleans are constructible (but not host-shareable): a private bool
    // array is fine, a uniform bool is not.
    sem_ok("var<private> flags: array<bool, 2> = array<bool, 2>(true, false);");
    assert!(
        sem_err("var<uniform> flags: array<bool, 2>;") == SemanticErrorKind::NotHostShareable
            || sem_err("var<uniform> flags: array<bool, 2>;") == SemanticErrorKind::NotConstructible,
        "uniform bool must be rejected"
    );
}

#[test]
fn semantics_must_use_phony_workaround_probe() {
    // WGSL: "To deliberately work around the @must_use rule, use a phony
    // assignment or declare a value using the function call as the initializer."
    sem_ok("@must_use fn f() -> i32 { return 1; } fn g() { _ = f(); }");
    sem_ok("@must_use fn f() -> i32 { return 1; } fn g() -> i32 { return f(); }");
    sem_ok("@must_use fn f() -> i32 { return 1; } fn g() { let x = f(); }");
    assert_eq!(
        sem_err("@must_use fn f() -> i32 { return 1; } fn g() { f(); }"),
        SemanticErrorKind::MustUseResult
    );
}

#[test]
fn semantics_builtin_must_use_probe() {
    // WGSL marks side-effect-free value-returning builtins @must_use; a call
    // statement discarding one (e.g. `sin(1.0);`) is a shader-creation error,
    // just like a user @must_use function called as a statement.
    let r = check_module(&module_of("fn f() { sin(1.0); }"));
    assert!(
        r.is_err(),
        "WGSL: unused result of @must_use builtin `sin` should be rejected; got {r:?}"
    );
    let r = check_module(&module_of("fn f() { abs(-1.0); }"));
    assert!(r.is_err(), "WGSL: unused result of @must_use builtin `abs` should be rejected");
    sem_ok("fn f() { let x = sin(1.0); }");
    sem_ok("fn f() { _ = sin(1.0); }");
}

#[test]
fn interface_const_override_expressions_probe() {
    // @workgroup_size accepts const/override integer expressions (override
    // uses its default) and all parameters must be the same type.
    let iface = iface_ok("const N: u32 = 4; @compute @workgroup_size(N, 2) fn cs() {}");
    assert_eq!(iface.entry_points[0].workgroup_size, Some([4, 2, 1]));
    let iface = iface_ok("override W: u32 = 8; @compute @workgroup_size(W) fn cs() {}");
    assert_eq!(iface.entry_points[0].workgroup_size, Some([8, 1, 1]));
    let iface = iface_ok("@compute @workgroup_size(8i, 4i, 2i) fn cs() {}");
    assert_eq!(iface.entry_points[0].workgroup_size, Some([8, 4, 2]));
    assert!(matches!(
        iface_err("@compute @workgroup_size(8i, 4u) fn cs() {}"),
        InterfaceErrorKind::WorkgroupSizeTypeMismatch
    ));
    // @location may be a const/override integer expression.
    iface_ok("const L = 2; @fragment fn fs(@location(L) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }");
    iface_ok("override L: u32 = 3; @fragment fn fs(@location(L) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }");
    // @invariant is accepted on a fragment-input position as well as a
    // vertex-output position.
    iface_ok("@fragment fn fs(@builtin(position) @invariant p: vec4<f32>) -> @location(0) vec4<f32> { return p; }");
    // Bindings may use const expressions too.
    let iface = iface_ok("const G = 0; const B = 1; @group(G) @binding(B) var<uniform> u: vec4<f32>;");
    assert_eq!(iface.bindings[0].group, 0);
    assert_eq!(iface.bindings[0].binding, 1);
}

// ===========================================================================
// 8. Re-audit of the F1 / builtin-must_use fixes (worktree after 03:36)
// ===========================================================================

#[test]
fn const_eval_fix_verification_probe() {
    // Mixed scalar/vector arithmetic: component-wise values for + - * / %,
    // scalar on either side.
    assert_eq!(vec_vals(&ev("vec2<f32>(1.0, 2.0) * 2.0")), vec![f32v(2.0), f32v(4.0)]);
    assert_eq!(vec_vals(&ev("2.0 * vec2<f32>(1.0, 2.0)")), vec![f32v(2.0), f32v(4.0)]);
    assert_eq!(vec_vals(&ev("vec2<f32>(1.0, 2.0) + 1.0")), vec![f32v(2.0), f32v(3.0)]);
    assert_eq!(vec_vals(&ev("1.0 + vec2<f32>(1.0, 2.0)")), vec![f32v(2.0), f32v(3.0)]);
    assert_eq!(vec_vals(&ev("vec2<f32>(1.0, 2.0) - 1.0")), vec![f32v(0.0), f32v(1.0)]);
    assert_eq!(vec_vals(&ev("2.0 - vec2<f32>(1.0, 2.0)")), vec![f32v(1.0), f32v(0.0)]);
    assert_eq!(vec_vals(&ev("vec2<f32>(1.0, 2.0) / 2.0")), vec![f32v(0.5), f32v(1.0)]);
    assert_eq!(vec_vals(&ev("2.0 / vec2<f32>(1.0, 2.0)")), vec![f32v(2.0), f32v(1.0)]);
    assert_eq!(
        vec_vals(&ev("vec2<f32>(5.0, -5.0) % 2.0")),
        vec![f32v(1.0), f32v(-1.0)],
        "float remainder truncates the quotient"
    );
    assert_eq!(
        vec_vals(&ev("5.0 % vec2<f32>(2.0, 3.0)")),
        vec![f32v(1.0), f32v(2.0)]
    );
    // Abstract / mixed-type mixed arithmetic.
    assert_eq!(vec_vals(&ev("vec2(1, 2) * 2")), vec![ai(2), ai(4)]);
    assert_eq!(vec_vals(&ev("vec2<i32>(5, 4) % 2")), vec![i32v(1), i32v(0)]);
    assert_eq!(vec_vals(&ev("2 * vec2<i32>(1, 2)")), vec![i32v(2), i32v(4)]);
    assert_eq!(vec_vals(&ev("vec2<f32>(1.0, 2.0) + 1")), vec![f32v(2.0), f32v(3.0)]);
    // No implicit conversion between concrete types; shapes must agree.
    assert!(ce("vec2<i32>(1, 2) * 2.0").is_err());
    assert!(ce("vec2<f32>(1.0, 2.0) * 2i").is_err());
    assert!(ce("vec2<f32>(1.0) * vec3<f32>(2.0)").is_err());
    assert!(ce("2.0 + vec2<i32>(1, 2)").is_err());

    // Float remainder values for abstract / f32 / f64.
    assert_eq!(ev("1.5 % 1.0"), af(0.5));
    assert_eq!(ev("-1.5 % 1.0"), af(-0.5));
    assert_eq!(ev("5.5 % 2.0"), af(1.5));
    assert_eq!(ev("1.5f % 1.0f"), f32v(0.5));
    assert_eq!(ev("1.5lf % 1.0lf"), f64v(0.5));
    assert_eq!(
        vec_vals(&ev("vec2<f32>(5.0, -5.0) % vec2<f32>(2.0, 2.0)")),
        vec![f32v(1.0), f32v(-1.0)]
    );
    assert_eq!(ev_err("1.0 % 0.0"), ConstEvalErrorKind::DivisionByZero);

    // Shift amount must be u32 / abstract-int.
    assert_eq!(ev("1u << 2u"), u32v(4));
    assert_eq!(ev("1u << 2"), u32v(4));
    assert_eq!(ev("1i << 2u"), i32v(4));
    for bad in ["1u << 1i", "1u << 2li", "1u << 2lu"] {
        assert_eq!(ev_err(bad), ConstEvalErrorKind::TypeMismatch, "{bad}");
    }
    assert_eq!(
        vec_vals(&ev("vec2<u32>(1u, 2u) << vec2<u32>(2u, 1u)")),
        vec![u32v(4), u32v(4)]
    );
    assert!(ce("vec2<u32>(1u, 2u) << 2u").is_err(), "shift RHS shape must match the LHS");
    assert!(ce("1u << vec2<u32>(2u, 1u)").is_err());
    assert!(ce("vec2<u32>(1u, 2u) << vec2<i32>(2, 1)").is_err());

    // `^` is integer-only; `&`/`|` still accept bool.
    assert_eq!(ev_err("true ^ false"), ConstEvalErrorKind::TypeMismatch);
    assert!(ce("vec2<bool>(true, false) ^ vec2<bool>(true, true)").is_err());
    assert_eq!(ev("true & false"), boolv(false));
    assert_eq!(ev("true | false"), boolv(true));
    assert_eq!(vec_vals(&ev("vec2<bool>(true, false) | vec2<bool>(false, false)")), vec![boolv(true), boolv(false)]);

    // Integer dot preserves the integer element type (and is checked).
    assert_eq!(ev("dot(vec2(1, 2), vec2(3, 4))"), ai(11));
    assert_eq!(ev("dot(vec2(1u, 2u), vec2(3u, 4u))"), u32v(11));
    assert_eq!(ev("dot(vec2(1i, 2i), vec2(3i, 4i))"), i32v(11));
    assert_eq!(ev("dot(vec2(1u, 2u), vec2(3, 4))"), u32v(11));
    assert_eq!(ev("dot(vec3(1i, 2i, 3i), vec3(4i, 5i, 6i))"), i32v(32));
    assert_eq!(ev("dot(vec2(1.0, 2.0), vec2(3.0, 4.0))"), af(11.0));
    assert!(ce("dot(vec2(1i, 2i), vec2(3.0, 4.0))").is_err());
    assert_eq!(
        ev_err("dot(vec2(2147483647i, 1i), vec2(1i, 1i))"),
        ConstEvalErrorKind::Overflow,
        "integer dot accumulation is checked"
    );
    assert!(ce("dot(1, 2)").is_err(), "dot requires vectors");
}

#[test]
fn semantics_builtin_must_use_extended_probe() {
    // Value constructors are @must_use builtins too.
    assert_eq!(
        sem_err("fn f() { vec2<f32>(0.0); }"),
        SemanticErrorKind::MustUseResult
    );
    assert_eq!(
        sem_err("fn f() { array<f32, 2>(0.0, 0.0); }"),
        SemanticErrorKind::MustUseResult
    );
    sem_ok("fn f() { let a = vec2<f32>(0.0); let b = array<f32, 2>(0.0, 0.0); }");
    sem_ok("fn f() { _ = vec2<f32>(0.0); }");
    sem_ok("fn f() { _ = sin(1.0); }");
    // Side-effecting / void builtins are not must-use call statements.
    sem_ok("fn f() { workgroupBarrier(); storageBarrier(); textureBarrier(); }");
    // A user function without @must_use may still be a call statement.
    sem_ok("fn g() -> i32 { return 1; } fn f() { g(); }");
}
