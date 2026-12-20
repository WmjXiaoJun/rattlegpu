//! Independent auditor probes for the phase-7 / v0.6.1 batch (version probe
//! re-pointed for v0.7.0 when the switch release landed):
//! `wgsl_emit.rs` (IR → WGSL), `wgsl_pipeline.rs` (parse → semantics → lower →
//! validate → emit), the Render Lab gallery (`docs/scenes.js` / `scene.js`) and
//! the version discipline (`VERSION`, Cargo, docs).
//!
//! Expectations are derived from the WGSL spec, the module-header contracts
//! and the repository's own versioning policy. Independent of the owner suites.

use wgpu_rattle::naga_ir::{
    AddressSpace, AtomicFunction, Barrier, Constant, EntryPoint, Expression, Function,
    FunctionHandle, GlobalVariable, LocalVariable, MemoryDecorations, Module, Scalar,
    ShaderStage, Statement, StructMember, TypeHandle, TypeInner,
};
use wgpu_rattle::naga_validate::{validate_module, ValidationOptions};
use wgpu_rattle::wgsl_emit::{emit_module, emit_module_with_options, EmitErrorKind, EmitOptions};
use wgpu_rattle::wgsl_pipeline::{
    compile_ir, compile_wgsl, compile_wgsl_with_options, parse_and_check, roundtrip_wgsl,
    Compilation, PipelineErrorDetail, PipelineStage, Roundtrip,
};
use wgpu_rattle::wgsl_semantics::ConstValue;

// ===========================================================================
// helpers
// ===========================================================================

fn compile_ok(source: &str) -> Compilation {
    match compile_wgsl(source) {
        Ok(value) => value,
        Err(error) => panic!(
            "compile_wgsl failed at stage {:?}: {} (span {:?})\n{source}",
            error.stage, error.message, error.span
        ),
    }
}

fn roundtrip_ok(source: &str) -> Roundtrip {
    match roundtrip_wgsl(source) {
        Ok(value) => value,
        Err(error) => panic!(
            "roundtrip_wgsl failed at stage {:?}: {} (span {:?})\n{source}",
            error.stage, error.message, error.span
        ),
    }
}

/// A declaration-only shader: the declaration plus a trivial compute entry.
fn with_entry(decl: &str) -> String {
    let mut source = String::new();
    source.push_str(decl);
    source.push_str("\n@compute @workgroup_size(1) fn cs() {}\n");
    source
}

/// Structural facts that re-emission promises to preserve: entry points,
/// signatures, bindings, helper count and named-struct layouts.
fn assert_same_structure(label: &str, first: &Compilation, second: &Compilation) {
    let a = &first.module;
    let b = &second.module;
    assert_eq!(a.entry_points.len(), b.entry_points.len(), "{label}: entry point count");
    assert_eq!(a.functions.len(), b.functions.len(), "{label}: helper function count");
    let mut i = 0;
    while i < a.entry_points.len() {
        let x = &a.entry_points[i];
        let y = &b.entry_points[i];
        assert_eq!(x.name, y.name, "{label}: entry name {i}");
        assert_eq!(x.stage, y.stage, "{label}: entry stage {i}");
        assert_eq!(x.workgroup_size, y.workgroup_size, "{label}: workgroup size {i}");
        assert_eq!(
            x.workgroup_size_overrides.is_some(),
            y.workgroup_size_overrides.is_some(),
            "{label}: workgroup overrides presence {i}"
        );
        assert_eq!(x.function.arguments.len(), y.function.arguments.len(), "{label}: argument count {i}");
        assert_eq!(
            x.function.result.is_some(),
            y.function.result.is_some(),
            "{label}: result presence {i}"
        );
        let mut k = 0;
        while k < x.function.arguments.len() {
            assert_eq!(
                x.function.arguments[k].binding, y.function.arguments[k].binding,
                "{label}: argument {k} binding of entry {i}"
            );
            k += 1;
        }
        if let (Some(rx), Some(ry)) = (&x.function.result, &y.function.result) {
            assert_eq!(rx.binding, ry.binding, "{label}: result binding of entry {i}");
        }
        i += 1;
    }
    // Named structs keep their member layout (offsets, align, size, names).
    let mut t = 0;
    while t < a.types.len() {
        if let Some(ty) = a.types.get(t) {
            if let (Some(name), TypeInner::Struct { members, size }) = (&ty.name, &ty.inner) {
                let handle = b.find_type(name.as_str()).unwrap_or_else(|| {
                    panic!("{label}: struct `{name}` disappeared after roundtrip")
                });
                match &b.get_type(handle).unwrap().inner {
                    TypeInner::Struct { members: members2, size: size2 } => {
                        assert_eq!(size, size2, "{label}: struct `{name}` size");
                        assert_eq!(members.len(), members2.len(), "{label}: struct `{name}` member count");
                        let mut m = 0;
                        while m < members.len() {
                            assert_eq!(members[m].name, members2[m].name, "{label}: `{name}` member {m} name");
                            assert_eq!(members[m].offset, members2[m].offset, "{label}: `{name}` member {m} offset");
                            assert_eq!(members[m].align, members2[m].align, "{label}: `{name}` member {m} align");
                            assert_eq!(members[m].size, members2[m].size, "{label}: `{name}` member {m} size");
                            assert_eq!(members[m].binding, members2[m].binding, "{label}: `{name}` member {m} binding");
                            m += 1;
                        }
                    }
                    other => panic!("{label}: struct `{name}` changed inner: {other:?}"),
                }
            }
        }
        t += 1;
    }
}

// ===========================================================================
// 1. Pipeline: happy path, artifacts, determinism, helpers
// ===========================================================================

#[test]
fn pipeline_happy_path_probe() {
    let minimal = "@compute @workgroup_size(1) fn main() {}";
    let c1 = compile_ok(minimal);
    let c2 = compile_ok(minimal);
    assert_eq!(c1.wgsl, c2.wgsl, "compilation must be deterministic");
    assert_eq!(c1.module, c2.module);
    assert_eq!(c1.module.entry_points.len(), 1);
    assert_eq!(c1.info.entry_points.len(), 1);
    assert_eq!(c1.entry_point_count(), 1);
    assert_eq!(c1.entry_point_names(), vec!["main".to_string()]);
    assert!(c1.wgsl.contains("@compute"), "emitted WGSL:\n{}", c1.wgsl);
    assert!(
        c1.wgsl.contains("@workgroup_size(1, 1, 1)"),
        "emitted WGSL:\n{}",
        c1.wgsl
    );

    // roundtrip_wgsl: both compilations, textually and structurally stable.
    let rt = roundtrip_ok(minimal);
    assert!(rt.wgsl_stable());
    assert!(rt.is_stable());
    assert_eq!(rt.first.wgsl, rt.second.wgsl);
    assert_eq!(rt.first.module, rt.second.module);
    assert_same_structure("minimal", &rt.first, &rt.second);

    // compile_ir on the same lowered module reproduces the emitted text/info.
    let ir = compile_ir(c1.module.clone(), &ValidationOptions::default()).expect("compile_ir");
    assert_eq!(ir.wgsl, c1.wgsl);
    assert_eq!(ir.module, c1.module);
    assert_eq!(ir.info, c1.info);

    // parse_and_check only runs the front end.
    let (ast, sem) = parse_and_check(minimal).expect("parse_and_check");
    assert_eq!(ast.items.len(), 1);
    assert_eq!(sem.functions.len(), 1);
    assert_eq!(sem.entry_points.len(), 1);

    // Stage names are public strings.
    assert_eq!(PipelineStage::Parse.as_str(), "parse");
    assert_eq!(PipelineStage::Semantics.as_str(), "semantics");
    assert_eq!(PipelineStage::Lower.as_str(), "lower");
    assert_eq!(PipelineStage::Validate.as_str(), "validate");
    assert_eq!(PipelineStage::Emit.as_str(), "emit");

    // A feature-requiring module validates under the default options.
    let f16 = compile_ok("@compute @workgroup_size(1) fn cs() { var x: f16 = 1.0h; }");
    assert!(f16.wgsl.contains("f16"));
}

// ===========================================================================
// 2. Pipeline: every stage's error payload
// ===========================================================================

#[test]
fn pipeline_error_stages_probe() {
    // Parse.
    let src = "@compute fn main( {";
    let e = compile_wgsl(src).expect_err("parse error");
    assert_eq!(e.stage, PipelineStage::Parse);
    assert_eq!(e.stage(), PipelineStage::Parse);
    assert!(matches!(e.error, PipelineErrorDetail::Parse(_)));
    assert!(e.semantic_errors().is_none());
    assert!(e.span.is_some());
    assert!(e.message().contains("expected"), "message: {}", e.message);
    let pos = e.position(src).expect("parse position");
    assert_eq!((pos.line, pos.column), (1, 19));
    assert_eq!(pos.offset, e.span.unwrap().start);

    // Semantics: all errors preserved, sorted by span.
    let src = "@compute fn main() {}";
    let e = compile_wgsl(src).expect_err("semantic error");
    assert_eq!(e.stage, PipelineStage::Semantics);
    assert!(matches!(e.error, PipelineErrorDetail::Semantics(_)));
    let errs = e.semantic_errors().expect("semantic errors");
    assert!(!errs.is_empty());
    let mut i = 1;
    while i < errs.len() {
        assert!(errs[i - 1].span.start <= errs[i].span.start, "errors sorted by span");
        i += 1;
    }
    assert_eq!(e.message, errs[0].message);
    assert_eq!(e.span, Some(errs[0].span));
    assert!(e.message.contains("workgroup_size"), "message: {}", e.message);
    let pos = e.position(src).expect("semantics position");
    assert_eq!(pos.line, 1);
    assert_eq!(pos.column, 13);

    // Lower: a semantically valid module the lowerer rejects.
    let src = "override N: u32; var<workgroup> w: array<f32, N * 2>;";
    let e = compile_wgsl(src).expect_err("lower error");
    assert_eq!(e.stage, PipelineStage::Lower);
    assert!(matches!(e.error, PipelineErrorDetail::Lower(_)));
    assert!(e.span.is_some());
    assert!(e.message.contains("override identifier"), "message: {}", e.message);

    // Validate: f16 needs the FLOAT16 capability; wgsl_core() has none.
    let src = "@compute @workgroup_size(1) fn cs() { var x: f16 = 1.0h; }";
    let e = compile_wgsl_with_options(src, &ValidationOptions::wgsl_core())
        .expect_err("validation error");
    assert_eq!(e.stage, PipelineStage::Validate);
    assert!(matches!(e.error, PipelineErrorDetail::Validate(_)));
    assert!(e.span.is_none(), "IR-level diagnostics have no source span");
    assert!(e.message.contains("FLOAT16"), "message: {}", e.message);
    assert!(!src.is_empty()); // keep rustc quiet about unused shadow warnings
    // The same module compiles with the default (all-capability) options.
    let _ = compile_ok(&format!("{src}")).wgsl;

    // Emit: a validated module the emitter rejects (storage @coherent cannot be
    // spelled in this parser subset) — reached through compile_ir.
    let c = compile_ok(
        "@group(0) @binding(0) var<storage, read_write> s: array<u32>;\n\
         @compute @workgroup_size(1) fn cs() { s[0] = 1u; }",
    );
    let mut m = c.module.clone();
    m.global_variables.get_mut(0).unwrap().memory_decorations = MemoryDecorations::COHERENT;
    let e = compile_ir(m, &ValidationOptions::default()).expect_err("emit error");
    assert_eq!(e.stage, PipelineStage::Emit);
    assert!(matches!(e.error, PipelineErrorDetail::Emit(_)));
    assert!(e.span.is_none());
    assert!(e.message.contains("memory decoration"), "message: {}", e.message);

    // A multi-line source maps the span to the right 1-based line/column.
    let multiline = "@compute\nfn main() {}\n";
    let e = compile_wgsl(multiline).expect_err("semantic error");
    let pos = e.position(multiline).expect("position");
    assert_eq!(pos.line, 2);
    assert_eq!(pos.column, 4);

    // parse_and_check fails in the same stages.
    let e = parse_and_check("@compute fn main( {").err().expect("parse error");
    assert_eq!(e.stage, PipelineStage::Parse);
    let e = parse_and_check("@compute fn main() {}").err().expect("semantics error");
    assert_eq!(e.stage, PipelineStage::Semantics);
    assert!(!e.semantic_errors().unwrap().is_empty());
}

// ===========================================================================
// 3. Emit round-trip corpus (stable shaders) + structural equality
// ===========================================================================

const CONTROL_FLOW: &str = r#"
@compute @workgroup_size(8, 4, 1)
fn cs(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(global_invocation_id) gid: vec3<u32>) {
    var sum: i32 = 0;
    for (var i: i32 = 0; i < 4; i++) {
        if i % 2 == 0 { sum = sum + i; } else { sum = sum - 1; }
    }
    var k: i32 = 0;
    while k < 2 { k++; }
    loop {
        k = k - 1;
        continuing {
            k = k + 0;
            break if k <= 0;
        }
    }
    let a: i32 = select(1, 2, true);
    let b = bitcast<u32>(1.0f);
    let c = vec2<f32>(1.0, 2.0);
    let d = c.x + c[1];
    let e = array<f32, 2>(1.0, 2.0);
    let f = e[0];
    let g: i32 = a + i32(b);
}
"#;

const VERTEX_FRAGMENT: &str = r#"
struct VOut {
    @builtin(position) @invariant pos: vec4<f32>,
    @location(0) @interpolate(flat) id: u32,
}
@vertex fn vs(@builtin(vertex_index) vi: u32) -> VOut {
    return VOut(vec4<f32>(f32(vi)), vi);
}
@fragment fn fs(@location(0) c: vec4<f32>) -> @location(0) vec4<f32> {
    return c * 2.0;
}
"#;

const TEXTURES: &str = r#"
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return textureSample(t, s, uv);
}
"#;

const STORAGE_TEXTURE: &str = r#"
@group(0) @binding(0) var t: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(1) fn cs() {
    textureStore(t, vec2<i32>(0, 0), vec4<f32>(1.0));
}
"#;

const LAYOUT: &str = r#"
struct S { a: f32, @align(16) b: vec2<f32>, c: f32 }
@group(0) @binding(0) var<uniform> u: S;
@compute @workgroup_size(1) fn cs() { var x = u.a; }
"#;

const OVERRIDES: &str = r#"
override N: u32;
override W: u32 = 8u;
var<workgroup> w: array<f32, N>;
@compute @workgroup_size(W + 1u, 2) fn cs() { w[0] = 1.0; }
"#;

const ATOMICS: &str = r#"
var<workgroup> w: array<atomic<u32>, 2>;
var<workgroup> wa: array<u32, 2>;
@compute @workgroup_size(1) fn cs() {
    atomicAdd(&w[0], 1u);
    workgroupBarrier();
    let v = workgroupUniformLoad(&wa[0]);
}
"#;

const LITERALS: &str = r#"
const A: i32 = -2147483648;
const B: u32 = 4294967295u;
const C: f32 = 0x1.8p+1f;
const D: f32 = -0.0;
@compute @workgroup_size(1) fn cs() { let x = A + i32(B) + i32(C); }
"#;

const GLOBALS: &str = r#"
@group(0) @binding(0) var<storage, read_write> s: array<u32>;
@group(1) @binding(0) var<uniform> u: vec4<f32>;
var<private> g: i32 = 5;
@compute @workgroup_size(1) fn cs() {
    let n = arrayLength(&s);
    g = g + 1;
    s[0] = u32(u.x);
}
"#;

const SWIZZLES: &str = r#"
@compute @workgroup_size(1) fn cs() {
    var v = vec2<f32>(1.0, 2.0);
    v.x = 3.0;
    v.x += 1.0;
    v[1] *= 2.0;
    let y = v.y;
}
"#;

const POINTERS: &str = r#"
fn put(p: ptr<function, i32>) { *p = 7; }
@compute @workgroup_size(1) fn cs() { var x: i32 = 0; put(&x); }
"#;

const MATRICES: &str = r#"
alias M = mat2x2<f32>;
var<private> mm: M;
@compute @workgroup_size(1) fn cs() {
    let a = mat2x2<f32>(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0));
    let b = a * vec2<f32>(1.0, 2.0);
}
"#;

const SHADOWING: &str = r#"
@compute @workgroup_size(1) fn cs() {
    let x = 1;
    { let x = 2; let y = x; }
    let z = x;
    let a = x;
    let b = a;
}
"#;

const DISCARD: &str = r#"
@fragment fn fs(@location(0) c: vec4<f32>) -> @location(0) vec4<f32> {
    if c.x < 0.0 { discard; }
    return c;
}
"#;

#[test]
fn emit_roundtrip_corpus_probe() {
    let cases: [(&str, &str); 15] = [
        ("minimal", "@compute @workgroup_size(1) fn main() {}"),
        ("control_flow", CONTROL_FLOW),
        ("vertex_fragment", VERTEX_FRAGMENT),
        ("textures", TEXTURES),
        ("storage_texture", STORAGE_TEXTURE),
        ("layout", LAYOUT),
        ("overrides", OVERRIDES),
        ("atomics", ATOMICS),
        ("literals", LITERALS),
        ("globals", GLOBALS),
        ("swizzles", SWIZZLES),
        ("pointers", POINTERS),
        ("matrices", MATRICES),
        ("shadowing", SHADOWING),
        ("discard", DISCARD),
    ];
    let mut i = 0;
    while i < cases.len() {
        let (label, source) = cases[i];
        let first = compile_ok(source);
        let rt = roundtrip_ok(source);
        assert_eq!(rt.first.wgsl, first.wgsl, "{label}: roundtrip first differs from compile_wgsl");
        assert!(
            rt.wgsl_stable(),
            "{label}: emission is not textually stable\nFIRST:\n{}\nSECOND:\n{}",
            rt.first.wgsl, rt.second.wgsl
        );
        assert_same_structure(label, &rt.first, &rt.second);

        // Emit → lower → emit is a fixed point after the first pass.
        let third = compile_ok(rt.second.wgsl.as_str());
        assert_eq!(rt.second.wgsl, third.wgsl, "{label}: second emission is not a fixed point");
        i += 1;
    }
}

// ===========================================================================
// 4. Regression: relational / shift chains in module-scope expressions (F1)
// ===========================================================================

#[test]
fn emit_chained_comparison_and_shift_roundtrip_probe() {
    // AUDIT F1 (fixed, re-audited): these valid module-scope initializers were
    // emitted without the parentheses the WGSL grammar / this parser require
    // for chained relational operators (and shifts), so re-parsing failed.
    let decls: [(&str, &str); 22] = [
        ("lt_eq", "const I: bool = (1 < 2) == true;"),
        ("eq_lt", "const I: bool = true == (1 < 2);"),
        ("lt_ne", "const I: bool = (1 < 2) != false;"),
        ("eq_eq", "const I: bool = (1 == 1) == true;"),
        ("eq_eq_eq", "const X: bool = (1 == 1) == (2 == 2);"),
        ("ne_ne", "const X: bool = (1 != 2) == (3 != 4);"),
        ("ge_eq", "const X: bool = (1 >= 2) == false;"),
        ("chain3", "const X: bool = ((1 < 2) == true) != false;"),
        ("shift_l", "const X: i32 = (1 << 2) << 3;"),
        ("shift_r", "const X: i32 = (1 << 4) >> 1;"),
        ("shift_nest", "const X: i32 = 1 << (2 << 3);"),
        ("and_eq", "const N: bool = true && (1 == 1);"),
        ("eq_and", "const N: bool = (1 == 1) && true;"),
        ("or_lt", "const N: bool = true || (1 < 2);"),
        ("lt_and_lt", "const N: bool = (1 < 2) && (2 < 3);"),
        ("plus_shift", "const X: i32 = (1 + 2) << 1;"),
        ("shift_plus", "const X: i32 = 1 << (2 + 1);"),
        ("shift_add", "const X: i32 = (1 << 2) + 3;"),
        ("mul_mod", "const X: i32 = (2 * 3) % 4;"),
        ("mod_mul", "const X: i32 = 2 * (3 % 4);"),
        ("or_and", "const X: u32 = (1u | 2u) & 3u;"),
        ("and_or", "const X: u32 = (1u & 2u) | 3u;"),
    ];
    let mut i = 0;
    while i < decls.len() {
        let (label, decl) = decls[i];
        let src = with_entry(decl);
        let rt = roundtrip_ok(src.as_str());
        assert!(rt.wgsl_stable(), "{label}: not stable; emitted: {:?}", rt.first.wgsl.lines().next());
        assert_same_structure(label, &rt.first, &rt.second);
        i += 1;
    }

    // The emitted form has the required parentheses.
    let c = compile_ok(&with_entry("const I: bool = (1 < 2) == true;"));
    assert!(
        c.wgsl.contains("(1i < 2i) == true"),
        "expected parenthesized relational operand:\n{}",
        c.wgsl
    );
    let c = compile_ok(&with_entry("const X: i32 = (1 << 2) << 3;"));
    assert!(
        c.wgsl.contains("(1i << 2u) << 3u"),
        "expected parenthesized shift operand:\n{}",
        c.wgsl
    );

    // Same class in the other module-scope inline contexts: override default
    // and global variable initializer.
    let cases: [(&str, &str); 3] = [
        ("global_init", "var<private> b: bool = (1 < 2) == true; @compute @workgroup_size(1) fn cs() { b = false; }"),
        ("override_default", "override O: bool = (1 < 2) == true; @compute @workgroup_size(1) fn cs() {}"),
        ("global_shift", "var<private> x: i32 = (1 << 2) << 3; @compute @workgroup_size(1) fn cs() { x = 0; }"),
    ];
    let mut j = 0;
    while j < cases.len() {
        let (label, src) = cases[j];
        let rt = roundtrip_ok(src);
        assert!(rt.wgsl_stable(), "{label}: not stable after fix");
        j += 1;
    }
}

// ===========================================================================
// 5. Regression: i32::MIN module-scope literal stability (F2)
// ===========================================================================

#[test]
fn emit_min_int_const_stability_probe() {
    // AUDIT F2 (fixed, re-audited): `const A: i32 = -2147483648;` used to emit
    // `-((-2147483647i - 1i))` and re-emit `-(-2147483647i - 1i)` (text drift).
    let src = with_entry("const A: i32 = -2147483648;");
    let rt = roundtrip_ok(src.as_str());
    assert!(rt.wgsl_stable(), "i32::MIN const is not textually stable:\n{}\n---\n{}", rt.first.wgsl, rt.second.wgsl);
    // Final F2 fix: the module-scope spelling is the unsuffixed abstract
    // literal `-2147483648` (lexer accepts 2147483648 as abstract int; unary
    // minus + i32 concretization = i32::MIN), which the semantic mini evaluator
    // still folds to the value.
    assert!(
        rt.first.wgsl.contains("const A: i32 = -2147483648;"),
        "expected `const A: i32 = -2147483648;`:\n{}",
        rt.first.wgsl
    );
    assert!(!rt.first.wgsl.contains("bitcast<i32>"), "module-scope i32::MIN should not need bitcast:\n{}", rt.first.wgsl);
    let a = rt.first.semantics.constants.as_slice()[0].value.clone();
    let b = rt.second.semantics.constants.as_slice()[0].value.clone();
    assert_eq!(a, Some(ConstValue::I32(i32::MIN)));
    assert_eq!(b, Some(ConstValue::I32(i32::MIN)), "roundtrip must preserve the evaluated i32::MIN value");

    // i64::MIN written the way WGSL can express it stays stable/value-exact.
    let src = with_entry("const A: i64 = -9223372036854775807li - 1li;");
    let rt = roundtrip_ok(src.as_str());
    assert!(rt.wgsl_stable());
    assert_eq!(rt.first.semantics.constants.as_slice()[0].value, Some(ConstValue::I64(i64::MIN)));

    // A function-local i32::MIN literal uses the temp/bitcast path
    // (`bitcast<i32>(2147483648u)`) and is stable too.
    let src = "@compute @workgroup_size(1) fn cs() { var x: i32 = 0; x = -2147483648; }";
    let rt = roundtrip_ok(src);
    assert!(rt.wgsl_stable(), "local i32::MIN lost stability:\n{}\n---\n{}", rt.first.wgsl, rt.second.wgsl);
    assert!(
        rt.first.wgsl.contains("bitcast<i32>(2147483648u)"),
        "function-local i32::MIN should use the bitcast temp path:\n{}",
        rt.first.wgsl
    );
}

// ===========================================================================
// 6. Constant-value fidelity across the round trip
// ===========================================================================

#[test]
fn emit_const_value_fidelity_probe() {
    let src = r#"
const B: i32 = (1 + 2) * 3 - 4;
const C: i32 = 1 << 2 + 1;
const D: i32 = 7 - (2 - 3);
const E: i32 = -7 / 2;
const F: i32 = 7 % 3;
const G: u32 = 1u << 31u;
const H: u32 = 0xffffffffu >> 3u;
const J: f32 = -1.5 + 2.0 * 3.0;
const K: vec2<f32> = vec2<f32>(1.0, 2.0);
const L: f32 = 1.0 / 3.0;
const M: i32 = i32(3.9);
const O: u32 = 7u | 8u & 3u;
const P: i32 = 1 - 2 - 3;
const Q: i32 = ~0;
const R: i32 = 1 << 3u;
const T: f32 = 1e-45f;
const U: f32 = 3.4028235e38f;
const V: bool = true && (1 == 1);
const W: bool = (1 < 2) == true;
@compute @workgroup_size(1) fn cs() { let y = B; }
"#;
    let first = compile_ok(src);
    let rt = roundtrip_ok(src);
    assert!(rt.wgsl_stable(), "const shader emission is not stable:\n{}", rt.first.wgsl);
    assert_eq!(first.semantics.constants.len(), rt.second.semantics.constants.len());
    let mut i = 0;
    while i < first.semantics.constants.len() {
        let a = &first.semantics.constants[i];
        let b = &rt.second.semantics.constants[i];
        assert_eq!(a.name, b.name, "const name {i}");
        assert!(a.value.is_some(), "const {} has no evaluated value", a.name);
        assert_eq!(a.value, b.value, "const {} value changed across roundtrip", a.name);
        i += 1;
    }
    // Spot-check a few expectations independently.
    let value_of = |name: &str| -> Option<ConstValue> {
        let mut k = 0;
        while k < first.semantics.constants.len() {
            if first.semantics.constants[k].name == name {
                return first.semantics.constants[k].value.clone();
            }
            k += 1;
        }
        None
    };
    assert_eq!(value_of("B"), Some(ConstValue::I32(5)));
    assert_eq!(value_of("C"), Some(ConstValue::I32(8))); // 1 << (2+1): shift binds looser than +
    assert_eq!(value_of("D"), Some(ConstValue::I32(8)));
    assert_eq!(value_of("E"), Some(ConstValue::I32(-3)));
    assert_eq!(value_of("F"), Some(ConstValue::I32(1)));
    assert_eq!(value_of("W"), Some(ConstValue::Bool(true)));
}

// ===========================================================================
// 7. Emit: error kinds from hand-built / mutated IR (stage Emit)
// ===========================================================================

fn emit_err_kind(module: &Module) -> EmitErrorKind {
    match emit_module(module) {
        Err(error) => error.kind,
        Ok(_) => panic!("emit_module unexpectedly succeeded"),
    }
}

#[test]
fn emit_error_paths_probe() {
    // InvalidIr: an empty struct fails validation before emission.
    let mut bad = Module::new();
    bad.add_unnamed_type(TypeInner::Struct { members: Vec::new(), size: 0 });
    assert_eq!(emit_err_kind(&bad), EmitErrorKind::InvalidIr);

    // UnsupportedMemoryDecoration: validated storage global with @coherent.
    let c = compile_ok(
        "@group(0) @binding(0) var<storage, read_write> s: array<u32>;\n\
         @compute @workgroup_size(1) fn cs() { s[0] = 1u; }",
    );
    let mut m = c.module.clone();
    m.global_variables.get_mut(0).unwrap().memory_decorations = MemoryDecorations::COHERENT;
    assert_eq!(emit_err_kind(&m), EmitErrorKind::UnsupportedMemoryDecoration);
    assert_eq!(
        compile_ir(m, &ValidationOptions::default()).err().map(|e| e.stage),
        Some(PipelineStage::Emit)
    );

    // UnsupportedBarrier: SUB_GROUP has no WGSL spelling in the subset.
    let c = compile_ok("@compute @workgroup_size(1) fn cs() {}");
    let mut m = c.module.clone();
    m.entry_points[0].function.push_statement(Statement::ControlBarrier(Barrier::SUB_GROUP));
    assert_eq!(emit_err_kind(&m), EmitErrorKind::UnsupportedBarrier);

    // UnsupportedLayout: a hand-picked gap the natural layout cannot express.
    let mut m = Module::new();
    let f32h = m.add_unnamed_type(TypeInner::Scalar(Scalar::F32));
    let mk = |name: &str, offset: u32| StructMember {
        name: Some(name.to_string()),
        ty: f32h,
        binding: None,
        offset,
        align: 4,
        size: 4,
    };
    m.add_unnamed_type(TypeInner::Struct { members: vec![mk("a", 0), mk("b", 8)], size: 12 });
    assert!(validate_module(&m, &ValidationOptions::default()).is_ok());
    assert_eq!(emit_err_kind(&m), EmitErrorKind::UnsupportedLayout);

    // DuplicateName and InvalidName (validation accepts both).
    let c = compile_ok("const A: i32 = 1; @compute @workgroup_size(1) fn cs() { _ = A; }");
    let mut m = c.module.clone();
    let init = m.constants.as_slice()[0].init;
    let ty = m.constants.as_slice()[0].ty;
    m.add_constant(Constant::new(Some("A"), ty, init));
    assert!(validate_module(&m, &ValidationOptions::default()).is_ok());
    assert_eq!(emit_err_kind(&m), EmitErrorKind::DuplicateName);

    let mut m = c.module.clone();
    m.constants.get_mut(0).unwrap().name = Some("1bad".to_string());
    assert!(validate_module(&m, &ValidationOptions::default()).is_ok());
    assert_eq!(emit_err_kind(&m), EmitErrorKind::InvalidName);

    // ResultUsedBeforeDefinition: the validator has no dominance/ordering
    // check for statement results, so the emitter catches a CallResult used by
    // a Store that precedes the Call.
    let mut m = Module::new();
    let i32h = m.add_unnamed_type(TypeInner::Scalar(Scalar::I32));
    let mut helper = Function::new(Some("helper"));
    helper.set_result(wgpu_rattle::naga_ir::FunctionResult::new(i32h));
    let one = helper.add_expression(Expression::i32(1));
    helper.push_statement(Statement::Return { value: Some(one) });
    m.add_function(helper);
    let mut cs = Function::new(Some("cs"));
    let lv = cs.add_local_variable(LocalVariable::new(Some("x"), i32h));
    let ptr = cs.add_expression(Expression::local_variable(lv));
    let cr = cs.add_expression(Expression::call_result(FunctionHandle(0)));
    cs.push_statement(Statement::Store { pointer: ptr, value: cr });
    cs.push_statement(Statement::Call {
        function: FunctionHandle(0),
        arguments: Vec::new(),
        result: Some(cr),
    });
    cs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [1, 1, 1], cs));
    assert!(validate_module(&m, &ValidationOptions::default()).is_ok());
    assert_eq!(emit_err_kind(&m), EmitErrorKind::ResultUsedBeforeDefinition);

    // UnsupportedAtomic: compare-exchange validates under the port's
    // AtomicResult convention (audit F3 of phase 6) but has no WGSL result
    // spelling in this subset.
    let mut m = Module::new();
    let u32h = m.add_unnamed_type(TypeInner::Scalar(Scalar::U32));
    let atomh = m.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    let mk = |name: &str, ty: TypeHandle, offset: u32| StructMember {
        name: Some(name.to_string()),
        ty,
        binding: None,
        offset,
        align: 4,
        size: 4,
    };
    let st = m.add_unnamed_type(TypeInner::Struct {
        members: vec![mk("old_value", u32h, 0), mk("exchanged", u32h, 4)],
        size: 8,
    });
    let wg = m.add_global_variable(GlobalVariable::new(Some("w"), AddressSpace::WorkGroup, atomh));
    let mut cs = Function::new(Some("cs"));
    let ptr = cs.add_expression(Expression::global_variable(wg));
    let val = cs.add_expression(Expression::u32(1));
    let res = cs.add_expression(Expression::atomic_result(st, true));
    cs.push_statement(Statement::Atomic {
        pointer: ptr,
        fun: AtomicFunction::Exchange { compare: Some(val) },
        value: val,
        result: Some(res),
    });
    cs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [1, 1, 1], cs));
    assert!(validate_module(&m, &ValidationOptions::default()).is_ok());
    assert_eq!(emit_err_kind(&m), EmitErrorKind::UnsupportedAtomic);
}

// ===========================================================================
// 8. Emit: options, determinism, emission points
// ===========================================================================

#[test]
fn emit_options_and_determinism_probe() {
    let src = "@compute @workgroup_size(1) fn cs() { var x: i32 = 0; if x < 1 { x = x + 1; } }";
    let c = compile_ok(src);
    let default_emit = emit_module(&c.module).expect("emit_module");
    assert_eq!(default_emit, c.wgsl, "emit_module == compile_wgsl output");

    let opt4 = emit_module_with_options(&c.module, &EmitOptions::default().with_indent_width(4))
        .expect("indent 4");
    let opt0 = emit_module_with_options(&c.module, &EmitOptions::default().with_indent_width(0))
        .expect("indent 0");
    assert_ne!(opt4, c.wgsl);
    assert_ne!(opt0, c.wgsl);
    assert!(opt4.lines().any(|l| l.starts_with("    var ")), "4-space indentation missing");
    // Both still re-parse and lower.
    let c4 = compile_wgsl(opt4.as_str()).expect("indent 4 recompiles");
    let c0 = compile_wgsl(opt0.as_str()).expect("indent 0 recompiles");
    assert_eq!(c4.module.entry_points.len(), 1);
    assert_eq!(c0.module.entry_points.len(), 1);

    // Compilation is deterministic across fresh calls.
    let d1 = compile_ok(CONTROL_FLOW);
    let d2 = compile_ok(CONTROL_FLOW);
    assert_eq!(d1.wgsl, d2.wgsl);
    assert_eq!(d1.module, d2.module);
    assert_eq!(d1.info, d2.info);
}

// ===========================================================================
// 9. Documented canonicalizing roundtrip case
// ===========================================================================

#[test]
fn emit_documented_canonicalization_probe() {
    // Documented case: `let t = x; while (t > 0) { x = x - 1; }` — the first
    // emission loads t before the loop; after re-lowering the captured binding
    // is no longer recorded and the load moves into the loop condition.
    let src = "@compute @workgroup_size(1) fn cs() { var x: i32 = 3; let t = x; while t > 0 { x = x - 1; } }";
    let rt = roundtrip_ok(src);
    assert!(!rt.wgsl_stable(), "documented canonicalizing case unexpectedly stable");
    // One canonicalization pass is enough: second -> third is a fixed point.
    let third = compile_ok(rt.second.wgsl.as_str());
    assert_eq!(rt.second.wgsl, third.wgsl, "canonicalized emission is not a fixed point");
    assert_same_structure("named_before_loop", &rt.first, &rt.second);

    // A `let` captured before an `if` is NOT affected (stable).
    let src = "@compute @workgroup_size(1) fn cs() { var x: i32 = 3; let t = x; if t > 0 { x = 1; } }";
    let rt = roundtrip_ok(src);
    assert!(rt.wgsl_stable());
}

// ===========================================================================
// 10. Render Lab gallery + version discipline (static repository checks)
// ===========================================================================

fn repo_file(path: &str) -> String {
    let root = env!("CARGO_MANIFEST_DIR");
    let mut full = String::new();
    full.push_str(root);
    full.push('/');
    full.push_str(path);
    match std::fs::read_to_string(full.as_str()) {
        Ok(value) => value,
        Err(error) => panic!("cannot read {path}: {error}"),
    }
}

fn contains_all(label: &str, text: &str, needles: &[&str]) {
    let mut i = 0;
    while i < needles.len() {
        assert!(text.contains(needles[i]), "{label}: missing `{}`", needles[i]);
        i += 1;
    }
}

#[test]
fn gallery_static_wiring_probe() {
    let scenes = repo_file("docs/scenes.js");
    contains_all("docs/scenes.js", &scenes, &[
        "RattleSceneDefs", "wave", "galaxy", "plasma",
        "createWebGPU", "createWebGL2", "createCanvas2D",
        "?scene=wave", "no external", "no network",
    ]);
    // Three gallery scene definitions, each with all three renderers.
    let mut i = 0;
    while i < ["createWebGPU", "createWebGL2", "createCanvas2D"].len() {
        let needle = ["createWebGPU", "createWebGL2", "createCanvas2D"][i];
        let count = scenes.matches(needle).count();
        assert!(count >= 3, "{needle} appears only {count} times in docs/scenes.js");
        i += 1;
    }
    // The JS never reaches the network: no fetch/XHR/import URLs.
    for banned in ["fetch(", "XMLHttpRequest", "https://", "http://"] {
        assert!(!scenes.contains(banned), "docs/scenes.js unexpectedly contains `{banned}`");
    }
    let scene = repo_file("docs/scene.js");
    contains_all("docs/scene.js", &scene, &[
        "RattleSceneDefs", "extraDefs", "?scene=crystal | wave | galaxy | plasma",
        "crystal", "wire", "prefers-reduced-motion",
    ]);

    let index = repo_file("docs/index.html");
    contains_all("docs/index.html", &index, &[
        "id=\"scene-tab-crystal\"", "id=\"scene-tab-wave\"", "id=\"scene-tab-galaxy\"",
        "id=\"scene-tab-plasma\"", "src=\"scenes.js\"", "src=\"scene.js\"",
        "Four real rasters",
    ]);
    assert_eq!(index.matches("class=\"scene-tab\"").count(), 4, "four scene tabs expected");
    assert!(index.contains("data-scene=\"crystal\""), "default scene is crystal");

    let demo = repo_file("docs/demo.md");
    contains_all("docs/demo.md", &demo, &[
        "four selectable scenes", "crystal", "wave", "galaxy", "plasma",
        "docs/scenes.js", "Canvas 2D",
    ]);
}

#[test]
fn version_discipline_probe() {
    // Version-agnostic since v0.7.1: the current release is whatever VERSION
    // says (single source of truth), and Cargo.toml, Cargo.lock and the docs
    // must agree with it. Batch-specific checks live in tests/phase8_audit.rs
    // and tests/phase9_audit.rs.
    let version = repo_file("VERSION");
    let current = version.trim().to_string();
    assert!(
        current.starts_with("0.") && current.split('.').count() == 3,
        "VERSION must hold a 0.x.y release: {current:?}"
    );
    assert_eq!(version.trim().lines().count(), 1);

    let cargo = repo_file("Cargo.toml");
    assert!(
        cargo.contains(&format!("version = \"{current}\"")),
        "Cargo.toml does not say {current}"
    );
    let lock = repo_file("Cargo.lock");
    let needle = format!("name = \"wgpu-rattle\"\nversion = \"{current}\"");
    assert!(lock.contains(&needle), "Cargo.lock root wgpu-rattle entry is not {current}");

    let versioning = repo_file("docs/versioning.md");
    contains_all("docs/versioning.md", &versioning, &[
        "VERSION", "single source of truth",
        "Never reuse or delete a published `0.x` tag", "MINOR", "PATCH",
    ]);
    // The policy keeps the historical release series (v0.6.0/v0.6.1).
    assert!(versioning.contains("v0.6.0") || versioning.contains("v0.6.1"));
}

#[test]
fn emit_min_int_const_uses_roundtrip_probe() {
    // A module-scope i32::MIN constant that feeds workgroup sizes, array
    // lengths and override defaults must still round-trip and stay stable
    // after the bitcast spelling change.
    let cases: [(&str, &str); 4] = [
        ("alias", "const A: i32 = -2147483648; const B: i32 = A; @compute @workgroup_size(1) fn cs() { let x = B; }"),
        ("wg_size", "const A: i32 = -2147483648; const K: u32 = u32(A - A) + 1u; @compute @workgroup_size(K) fn cs() {}"),
        ("arr_len", "const A: i32 = -2147483648; const K: u32 = u32(A - A) + 4u; var<workgroup> w: array<f32, K>; @compute @workgroup_size(1) fn cs() { w[0] = 1.0; }"),
        ("override_arr", "const A: i32 = -2147483648; override N: u32 = u32(A - A) + 4u; var<workgroup> w: array<f32, N>; @compute @workgroup_size(1) fn cs() { w[0] = 1.0; }"),
    ];
    let mut i = 0;
    while i < cases.len() {
        let (label, src) = cases[i];
        let first = compile_ok(src);
        let rt = roundtrip_ok(src);
        assert!(rt.wgsl_stable(), "{label}: unstable after i32::MIN const use");
        assert_same_structure(label, &first, &rt.second);
        // Value fidelity survives the round trip: every constant still folds,
        // and to the same value.
        assert_eq!(first.semantics.constants.len(), rt.second.semantics.constants.len());
        let mut c = 0;
        while c < first.semantics.constants.len() {
            assert!(first.semantics.constants[c].value.is_some(), "{label}: const {} not folded", first.semantics.constants[c].name);
            assert_eq!(first.semantics.constants[c].value, rt.second.semantics.constants[c].value, "{label}: const {} value changed", first.semantics.constants[c].name);
            c += 1;
        }
        i += 1;
    }
}

// ===========================================================================
// 11. Extra round-trip cases (atomic/texture/override/IO detail, nested types)
// ===========================================================================

#[test]
fn emit_extra_roundtrip_probe() {
    let cases: [(&str, &str); 24] = [
        ("phony_sin", "@compute @workgroup_size(1) fn cs() { _ = sin(1.0); }"),
        ("phony_atomic", "var<workgroup> w: atomic<u32>; @compute @workgroup_size(1) fn cs() { _ = atomicAdd(&w, 1u); }"),
        ("atomic_store", "var<workgroup> w: atomic<u32>; @compute @workgroup_size(1) fn cs() { atomicStore(&w, 5u); }"),
        ("atomic_exchange", "var<workgroup> w: atomic<u32>; @compute @workgroup_size(1) fn cs() { let v = atomicExchange(&w, 5u); }"),
        ("atomic_max", "var<workgroup> w: atomic<i32>; @compute @workgroup_size(1) fn cs() { let v = atomicMax(&w, 5i); }"),
        ("tex_load", "@group(0) @binding(0) var t: texture_2d<f32>; @compute @workgroup_size(1) fn cs() { let c = textureLoad(t, vec2<i32>(0, 0), 0); }"),
        ("tex_dim", "@group(0) @binding(0) var t: texture_2d<f32>; @compute @workgroup_size(1) fn cs() { let d = textureDimensions(t); }"),
        ("tex_levels", "@group(0) @binding(0) var t: texture_2d<f32>; @compute @workgroup_size(1) fn cs() { let d = textureNumLevels(t); }"),
        ("sample_level", "@group(0) @binding(0) var t: texture_2d<f32>; @group(0) @binding(1) var s: sampler; @fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { return textureSampleLevel(t, s, uv, 0.0); }"),
        ("override_id", "@id(7) override O: u32 = 1u; @compute @workgroup_size(1) fn cs() {}"),
        ("blend_src", "struct O { @location(0) @blend_src(0) a: vec4<f32>, @location(0) @blend_src(1) b: vec4<f32> } @fragment fn fs() -> O { return O(vec4<f32>(0.0), vec4<f32>(1.0)); }"),
        ("interp_centroid", "struct In { @location(0) @interpolate(perspective, centroid) x: f32 } @fragment fn fs(i: In) -> @location(0) vec4<f32> { return vec4<f32>(i.x); }"),
        ("frag_depth", "@fragment fn fs() -> @builtin(frag_depth) f32 { return 0.5; }"),
        ("sample_mask", "@fragment fn fs(@builtin(sample_mask) m: u32) -> @location(0) vec4<f32> { return vec4<f32>(f32(m)); }"),
        ("array_of_array", "const A: array<array<f32, 2>, 2> = array<array<f32, 2>, 2>(array<f32, 2>(1.0, 2.0), array<f32, 2>(3.0, 4.0)); @compute @workgroup_size(1) fn cs() { let x = A[0][1]; }"),
        ("nested_struct", "struct A { v: vec2<f32> } struct B { a: A, k: f32 } @compute @workgroup_size(1) fn cs() { var b: B; b.a.v = vec2<f32>(1.0); }"),
        ("runtime_struct", "struct S { n: u32, data: array<u32> } @group(0) @binding(0) var<storage> s: S; @compute @workgroup_size(1) fn cs() { let n = arrayLength(&s.data); }"),
        ("private_array", "var<private> arr: array<f32, 4> = array<f32, 4>(0.0, 0.0, 0.0, 0.0); @compute @workgroup_size(1) fn cs() { arr[1] = 2.0; let x = arr[0]; }"),
        ("bitcast_vec4", "@compute @workgroup_size(1) fn cs() { let u = bitcast<vec4<u32>>(vec4<f32>(1.0, 2.0, 3.0, 4.0)); }"),
        ("vec_select", "@compute @workgroup_size(1) fn cs() { let c = vec2<bool>(true, false); let v = select(vec2<f32>(1.0, 2.0), vec2<f32>(3.0, 4.0), c); }"),
        ("f16_ops", "@compute @workgroup_size(1) fn cs() { var x: f16 = 1.0h; x = x + 2.0h; }"),
        ("f64_ops", "@compute @workgroup_size(1) fn cs() { var x: f64 = 1.0lf; x = x + 2.0lf; }"),
        ("i64_ops", "@compute @workgroup_size(1) fn cs() { var x: i64 = 1li; x = x + 2li; }"),
        ("nested_loops_break", "@compute @workgroup_size(1) fn cs() { var s: i32 = 0; for (var i: i32 = 0; i < 3; i++) { for (var j: i32 = 0; j < 3; j++) { if j == 1 { continue; } s = s + i * j; } } var k: i32 = 0; loop { k = k + 1; if k >= 3 { break; } } }"),
    ];
    let mut i = 0;
    while i < cases.len() {
        let (label, src) = cases[i];
        let rt = roundtrip_ok(src);
        assert!(rt.wgsl_stable(), "{label}: first/second emission differ\n{}\n---\n{}", rt.first.wgsl, rt.second.wgsl);
        assert_same_structure(label, &rt.first, &rt.second);
        let third = compile_ok(rt.second.wgsl.as_str());
        assert_eq!(rt.second.wgsl, third.wgsl, "{label}: second emission is not a fixed point");
        i += 1;
    }
}
