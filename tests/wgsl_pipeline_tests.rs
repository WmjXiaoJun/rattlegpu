//! Tests for the WGSL round-trip pipeline orchestration
//! (`wgsl_pipeline::compile_wgsl`, `compile_ir`, `roundtrip_wgsl`).
//!
//! The pipeline runs parse → semantics → lower → validate → emit and reports a
//! stage-aware `PipelineError` on failure. These tests check the valid path,
//! each failing stage, source spans, validation options and the round-trip
//! helper.

use wgpu_rattle::naga_ir::{
    AddressSpace, ArraySize, EntryPoint, Function, GlobalVariable, MemoryDecorations, Module,
    Scalar, ShaderStage, StorageAccess, TypeInner,
};
use wgpu_rattle::naga_validate::{
    validate_module, ModuleInfo, ValidationOptions,
};
use wgpu_rattle::wgsl_emit::{emit_module, EmitErrorKind};
use wgpu_rattle::wgsl_lower::lower_module;
use wgpu_rattle::wgsl_parser::parse_module;
use wgpu_rattle::wgsl_pipeline::{
    compile_ir, compile_ir_with_options, compile_wgsl, compile_wgsl_with_options,
    parse_and_check, roundtrip_wgsl, PipelineErrorDetail, PipelineStage,
};
use wgpu_rattle::wgsl_semantics::{SemanticErrorKind, SemanticProgram};

const COMPUTE_SHADER: &str = r#"
struct Params { count: u32, scale: f32 };
@group(0) @binding(0) var<storage, read_write> values: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) { return; }
    var v: f32 = values[i] * params.scale;
    v = v + 1.0;
    values[i] = v;
}
"#;

const VERTEX_FRAGMENT_SHADER: &str = r#"
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;
@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var out: VertexOutput;
    let x = f32(vertex_index);
    out.clip_position = vec4<f32>(x, 0.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, 0.5);
    return out;
}
@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    return textureSample(tex, samp, input.uv);
}
"#;

const LOOP_SHADER: &str = r#"
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = arrayLength(&data);
    if (i >= n) { return; }
    var acc: u32 = 0u;
    for (var k: u32 = 0u; k < 4u; k++) {
        acc += data[(i + k) % n];
    }
    var j: u32 = 0u;
    loop {
        if (j >= acc) { break; }
        j++;
        continuing { break if j > 100u; }
    }
    data[i] = acc ^ j;
}
"#;

const SWITCH_SHADER: &str = r#"
const MODE: i32 = 2;

fn score(v: i32) -> i32 {
    switch v {
        case 0: { return 1; }
        case 1, MODE: { return 2; }
        default: { return 3; }
    }
}

@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var acc: i32 = 0;
    switch gid.x {
        case 0u: {
            acc = score(MODE);
            break;
        }
        case 1u, 2u: {
            acc = 7;
        }
        default: {
            acc = -1;
            break;
        }
    }
    _ = acc;
}
"#;

fn assert_span_within(error: &wgpu_rattle::wgsl_pipeline::PipelineError, source: &str) {
    let span = error.span.expect("stage should carry a source span");
    assert!(span.start <= span.end, "span start <= end");
    assert!(span.end <= source.len(), "span is inside the source");
}

#[test]
fn compile_valid_compute_shader_produces_all_stage_artifacts() {
    let compiled = compile_wgsl(COMPUTE_SHADER).expect("compile");
    // Parse stage.
    assert!(!compiled.ast.items.is_empty());
    // Semantics stage.
    assert_eq!(compiled.semantics.entry_points.len(), 1);
    assert_eq!(compiled.semantics.entry_points[0].name, "main");
    // Lower stage.
    assert_eq!(compiled.module.entry_points.len(), 1);
    assert_eq!(compiled.module.entry_points[0].name, "main");
    assert_eq!(compiled.module.entry_points[0].stage, ShaderStage::Compute);
    assert_eq!(compiled.module.entry_points[0].workgroup_size, [8, 8, 1]);
    // Validate stage.
    assert_eq!(compiled.info.entry_points.len(), 1);
    assert_eq!(compiled.info.entry_points[0].name, "main");
    // Emit stage.
    assert!(compiled.wgsl.contains("@compute @workgroup_size(8, 8, 1)"));
    assert!(compiled.wgsl.contains("struct Params {"));
    assert!(compiled.wgsl.contains("var<storage, read_write> values: array<f32>;"));
    // The stored artifacts are exactly the stage functions' outputs.
    let ast = parse_module(COMPUTE_SHADER).unwrap();
    let semantics = SemanticProgram::check(&ast).unwrap();
    let module = lower_module(&ast, &semantics).unwrap();
    let info = validate_module(&module, &ValidationOptions::default()).unwrap();
    assert_eq!(compiled.ast, ast);
    assert_eq!(compiled.semantics, semantics);
    assert_eq!(compiled.module, module);
    assert_eq!(compiled.info, info);
    assert_eq!(compiled.wgsl, emit_module(&module).unwrap());
}

#[test]
fn compile_vertex_and_fragment_entry_points() {
    let compiled = compile_wgsl(VERTEX_FRAGMENT_SHADER).expect("compile");
    assert_eq!(compiled.entry_point_count(), 2);
    assert_eq!(
        compiled.entry_point_names(),
        vec!["vs_main".to_string(), "fs_main".to_string()]
    );
    assert_eq!(compiled.module.entry_points[0].stage, ShaderStage::Vertex);
    assert_eq!(compiled.module.entry_points[1].stage, ShaderStage::Fragment);
    assert_eq!(compiled.module.entry_points[0].workgroup_size, [0, 0, 0]);
    assert_eq!(compiled.module.entry_points[1].workgroup_size, [0, 0, 0]);
    assert!(compiled.wgsl.contains("@vertex fn vs_main("));
    assert!(compiled.wgsl.contains("@fragment fn fs_main("));
    assert!(compiled.wgsl.contains("@builtin(position)"));
    assert!(compiled.wgsl.contains("textureSample("));
    assert!(compiled.info.entry_points[0].input_locations.is_empty());
    assert_eq!(compiled.info.entry_points[1].input_locations, vec![0u32]);
}

#[test]
fn compile_loop_and_control_flow_shader() {
    let compiled = compile_wgsl(LOOP_SHADER).expect("compile");
    assert_eq!(compiled.entry_point_names(), vec!["main".to_string()]);
    assert!(compiled.wgsl.contains("for (") || compiled.wgsl.contains("loop {"));
    assert!(compiled.wgsl.contains("continuing {"));
    assert!(compiled.wgsl.contains("break if "));
    assert!(compiled.wgsl.contains("arrayLength(&data)"));
    assert!(compiled.wgsl.contains("0x1p+2f") || compiled.wgsl.contains("4u"));
    // And the emitted source still compiles on its own.
    let again = compile_wgsl(compiled.wgsl.as_str()).expect("recompile");
    assert_eq!(again.entry_point_count(), 1);
    assert_eq!(again.wgsl, compiled.wgsl);
}

#[test]
fn compile_switch_shader_produces_switch_ir_and_wgsl() {
    let compiled = compile_wgsl(SWITCH_SHADER).expect("compile switch shader");
    assert_eq!(compiled.entry_point_count(), 1);
    assert_eq!(compiled.entry_point_names(), vec!["main".to_string()]);
    // The helper's i32 switch and the entry point's u32 switch both survive
    // lowering and emission (with multi-selector clauses expanded).
    for needle in [
        "fn score(",
        "switch (",
        "case 0i:",
        "case 1i:",
        "case 2i:",
        "case 0u:",
        "case 1u:",
        "case 2u:",
        "default:",
        "break;",
    ] {
        assert!(compiled.wgsl.contains(needle), "missing `{}` in:\n{}", needle, compiled.wgsl);
    }
    assert_eq!(compiled.wgsl.matches("switch (").count(), 2, "{}", compiled.wgsl);
    assert!(compiled.info.entry_points[0].input_builtins.len() >= 1);
    // The emitted source still compiles on its own and emits identical text.
    let again = compile_wgsl(compiled.wgsl.as_str()).expect("recompile switch shader");
    assert_eq!(again.entry_point_count(), 1);
    assert_eq!(again.wgsl, compiled.wgsl);
}

#[test]
fn roundtrip_switch_shader_is_textually_stable() {
    let roundtrip = roundtrip_wgsl(SWITCH_SHADER).expect("switch roundtrip");
    assert!(roundtrip.wgsl_stable());
    assert_eq!(roundtrip.first.wgsl, roundtrip.second.wgsl);
    assert!(roundtrip.first.wgsl.contains("switch ("));
    assert_eq!(roundtrip.first.entry_point_names(), roundtrip.second.entry_point_names());
}

#[test]
fn switch_semantic_errors_are_reported_at_the_semantics_stage() {
    // Duplicate case value (including through a multi-selector clause).
    let source = "@compute @workgroup_size(1) fn main() {\n\
                  var x: i32 = 0;\n\
                  switch x { case 0: {} case 0: {} default: {} }\n\
                  }";
    let error = compile_wgsl(source).unwrap_err();
    assert_eq!(error.stage, PipelineStage::Semantics);
    assert_span_within(&error, source);
    let errors = error.semantic_errors().expect("semantic errors");
    assert!(
        errors.iter().any(|e| e.kind == SemanticErrorKind::DuplicateSwitchCase),
        "{:?}",
        errors
    );

    // Missing default clause.
    let source = "@compute @workgroup_size(1) fn main() {\n\
                  var x: i32 = 0;\n\
                  switch x { case 0: {} }\n\
                  }";
    let error = compile_wgsl(source).unwrap_err();
    assert_eq!(error.stage, PipelineStage::Semantics);
    let errors = error.semantic_errors().expect("semantic errors");
    assert!(
        errors.iter().any(|e| e.kind == SemanticErrorKind::MissingSwitchDefault),
        "{:?}",
        errors
    );

    // Case selector type does not match the selector type.
    let source = "@compute @workgroup_size(1) fn main() {\n\
                  var x: i32 = 0;\n\
                  switch x { case 1u: {} default: {} }\n\
                  }";
    let error = compile_wgsl(source).unwrap_err();
    assert_eq!(error.stage, PipelineStage::Semantics);
    let errors = error.semantic_errors().expect("semantic errors");
    assert!(
        errors.iter().any(|e| e.kind == SemanticErrorKind::InvalidSwitchCase),
        "{:?}",
        errors
    );
}

#[test]
fn switch_syntax_errors_are_reported_at_the_parse_stage() {
    let source = "@compute @workgroup_size(1) fn main() {\n\
                  var x: i32 = 0;\n\
                  switch x { case : {} }\n\
                  }";
    let error = compile_wgsl(source).unwrap_err();
    assert_eq!(error.stage, PipelineStage::Parse);
    assert_span_within(&error, source);
    assert_eq!(&source[error.span.unwrap().start..error.span.unwrap().end], ":");
    match &error.error {
        PipelineErrorDetail::Parse(parse) => assert_eq!(parse.kind, wgpu_rattle::wgsl_parser::ParseErrorKind::ExpectedExpression),
        other => panic!("unexpected detail: {:?}", other),
    }
}

#[test]
fn compile_errors_carry_stage_message_span_and_detail() {
    // Parse failure.
    let source = "@compute fn main( {";
    let error = compile_wgsl(source).unwrap_err();
    assert_eq!(error.stage, PipelineStage::Parse);
    assert_eq!(error.stage(), PipelineStage::Parse);
    assert!(!error.message.is_empty());
    assert_span_within(&error, source);
    assert!(matches!(error.error, PipelineErrorDetail::Parse(_)));
    assert!(error.semantic_errors().is_none());

    // Semantics failure.
    let source = "@compute @workgroup_size(1) fn main() { let x: i32 = true; }";
    let error = compile_wgsl(source).unwrap_err();
    assert_eq!(error.stage, PipelineStage::Semantics);
    assert!(!error.message.is_empty());
    assert_span_within(&error, source);
    match &error.error {
        PipelineErrorDetail::Semantics(errors) => {
            assert!(!errors.is_empty());
            assert_eq!(errors[0].message, error.message);
            assert_eq!(error.semantic_errors().unwrap().len(), errors.len());
        }
        other => panic!("unexpected detail: {:?}", other),
    }

    // Lowering failure: the semantic checker accepts a complex override-sized
    // array length, the lowerer reports it as unsupported.
    let source = "override N: u32;\nvar<workgroup> a: array<f32, N * 2>;\n@compute @workgroup_size(1) fn main() {}";
    let error = compile_wgsl(source).unwrap_err();
    assert_eq!(error.stage, PipelineStage::Lower);
    assert!(!error.message.is_empty());
    assert_span_within(&error, source);
    match &error.error {
        PipelineErrorDetail::Lower(lower) => {
            assert_eq!(lower.message, error.message);
            assert_eq!(Some(lower.span), error.span);
        }
        other => panic!("unexpected detail: {:?}", other),
    }

    // Validation failure: a semantically valid shader whose depth sample
    // level is a float (the semantic checker is loose here; the IR validator
    // rejects the exact level for a depth image).
    let source = "@group(0) @binding(0) var td: texture_depth_2d;\n\
                  @group(0) @binding(1) var s: sampler;\n\
                  @fragment fn fs(@location(0) uv: vec2<f32>) -> @builtin(frag_depth) f32 {\n\
                      return textureSampleLevel(td, s, uv, 0.0);\n\
                  }\n";
    let error = compile_wgsl(source).unwrap_err();
    assert_eq!(error.stage, PipelineStage::Validate);
    assert!(!error.message.is_empty());
    assert!(error.span.is_none(), "IR validation has no source span");
    match &error.error {
        PipelineErrorDetail::Validate(validation) => {
            assert_eq!(validation.message, error.message);
            assert!(error.message.contains("sample level"), "{}", error.message);
        }
        other => panic!("unexpected detail: {:?}", other),
    }
}

#[test]
fn error_position_maps_span_to_line_and_column() {
    let source = "@compute @workgroup_size(1)\nfn main() {\n  let x: i32 = @;\n}\n";
    let error = compile_wgsl(source).unwrap_err();
    assert_eq!(error.stage, PipelineStage::Parse);
    let position = error.position(source).expect("position");
    assert_eq!(position.line, 3, "error should be on line 3");
    assert!(position.column >= 2);
    // position is only available for source spans.
    let validate_error = {
        let source = "@group(0) @binding(0) var td: texture_depth_2d;\n\
                      @group(0) @binding(1) var s: sampler;\n\
                      @fragment fn fs(@location(0) uv: vec2<f32>) -> @builtin(frag_depth) f32 {\n\
                          return textureSampleLevel(td, s, uv, 0.0);\n\
                      }\n";
        compile_wgsl(source).unwrap_err()
    };
    assert!(validate_error.position("@group(0)").is_none());
}

#[test]
fn all_semantic_errors_are_preserved() {
    let source = "@compute @workgroup_size(1) fn main() {\n\
                  let a: i32 = true;\n\
                  let b: f32 = false;\n\
                  let c: u32 = 1.0;\n\
                  }\n";
    let error = compile_wgsl(source).unwrap_err();
    assert_eq!(error.stage, PipelineStage::Semantics);
    let errors = error.semantic_errors().expect("semantic errors");
    assert!(errors.len() >= 3, "expected at least three errors, got {}", errors.len());
    assert_eq!(errors[0].message, error.message);
    assert_eq!(error.span, Some(errors[0].span));
    // Semantic errors are sorted by source position.
    let mut previous = 0usize;
    let mut i = 0;
    while i < errors.len() {
        assert!(errors[i].span.start >= previous);
        previous = errors[i].span.start;
        i += 1;
    }
}

#[test]
fn compile_ir_matches_compile_wgsl_and_reports_validation_errors() {
    let compiled = compile_wgsl(COMPUTE_SHADER).unwrap();
    let from_ir = compile_ir(compiled.module.clone(), &ValidationOptions::default()).unwrap();
    assert_eq!(from_ir.module, compiled.module);
    assert_eq!(from_ir.info, compiled.info);
    assert_eq!(from_ir.wgsl, compiled.wgsl);

    // An invalid module fails in the Validate stage with no source span.
    let mut bad = Module::new();
    let mut f = Function::new(Some("main"));
    f.set_result(wgpu_rattle::naga_ir::FunctionResult::new(
        wgpu_rattle::naga_ir::TypeHandle(77),
    ));
    bad.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    let error = compile_ir(bad, &ValidationOptions::default()).unwrap_err();
    assert_eq!(error.stage, PipelineStage::Validate);
    assert!(error.span.is_none());
    assert!(matches!(error.error, PipelineErrorDetail::Validate(_)));
}

#[test]
fn compile_ir_reports_emit_stage_errors() {
    // A valid module that the emitter cannot write: @coherent/@volatile have
    // no parseable WGSL spelling in this crate's parser subset.
    let mut module = Module::new();
    let f32_ty = module.add_unnamed_type(TypeInner::Scalar(Scalar::F32));
    let array_ty = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    module.add_global_variable(
        GlobalVariable::new(
            Some("buf"),
            AddressSpace::Storage {
                access: StorageAccess::LOAD,
            },
            array_ty,
        )
        .with_binding(0, 0)
        .with_memory_decorations(MemoryDecorations::VOLATILE),
    );
    module.add_entry_point(EntryPoint::new(
        "main",
        ShaderStage::Compute,
        [1, 1, 1],
        Function::new(Some("main")),
    ));
    let error = compile_ir(module, &ValidationOptions::default()).unwrap_err();
    assert_eq!(error.stage, PipelineStage::Emit);
    assert!(error.span.is_none());
    match &error.error {
        PipelineErrorDetail::Emit(emit) => {
            assert_eq!(emit.kind, EmitErrorKind::UnsupportedMemoryDecoration);
            assert_eq!(emit.message, error.message);
        }
        other => panic!("unexpected detail: {:?}", other),
    }

    // The same module with default emit options works through
    // `compile_ir_with_options` when the decoration is absent.
    let mut module = Module::new();
    let f32_ty = module.add_unnamed_type(TypeInner::Scalar(Scalar::F32));
    let array_ty = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    module.add_global_variable(
        GlobalVariable::new(
            Some("buf"),
            AddressSpace::Storage {
                access: StorageAccess::LOAD,
            },
            array_ty,
        )
        .with_binding(0, 0),
    );
    module.add_entry_point(EntryPoint::new(
        "main",
        ShaderStage::Compute,
        [1, 1, 1],
        Function::new(Some("main")),
    ));
    let ok = compile_ir_with_options(
        module,
        &ValidationOptions::default(),
        &wgpu_rattle::wgsl_emit::EmitOptions::default(),
    )
    .unwrap();
    assert!(ok.wgsl.contains("var<storage, read> buf: array<f32>;"));
}

#[test]
fn validation_options_can_reject_extension_features() {
    let source = "var<private> sink: f16 = 0.0h;\n@compute @workgroup_size(1) fn cs() { let a: f16 = 1.0h; sink = a + 1.0h; }";
    let core = ValidationOptions::wgsl_core();
    let error = compile_wgsl_with_options(source, &core).unwrap_err();
    assert_eq!(error.stage, PipelineStage::Validate);
    assert!(error.message.contains("FLOAT16") || error.message.contains("capability"), "{}", error.message);
    // With the default (all capabilities) options the shader compiles.
    let compiled = compile_wgsl_with_options(source, &ValidationOptions::default()).unwrap();
    assert!(compiled.wgsl.contains("f16"));
}

#[test]
fn parse_and_check_helper_runs_only_the_front_end() {
    let (ast, semantics) = parse_and_check(COMPUTE_SHADER).expect("parse and check");
    assert!(!ast.items.is_empty());
    assert_eq!(semantics.entry_points.len(), 1);
    let error = parse_and_check("@compute fn main( {").unwrap_err();
    assert_eq!(error.stage, PipelineStage::Parse);
    assert!(matches!(error.error, PipelineErrorDetail::Parse(_)));
    let error = parse_and_check("@compute @workgroup_size(1) fn main() { let x: i32 = true; }")
        .unwrap_err();
    assert_eq!(error.stage, PipelineStage::Semantics);
}

#[test]
fn roundtrip_wgsl_reports_textual_stability() {
    let roundtrip = roundtrip_wgsl(LOOP_SHADER).expect("roundtrip");
    assert!(roundtrip.wgsl_stable());
    assert!(roundtrip.is_stable());
    assert_eq!(roundtrip.first.wgsl, roundtrip.second.wgsl);
    assert_eq!(roundtrip.first.entry_point_names(), roundtrip.second.entry_point_names());
    assert_eq!(
        roundtrip.first.module.entry_points[0].workgroup_size,
        roundtrip.second.module.entry_points[0].workgroup_size
    );
    // The second module's info is a full validation result for the emitted
    // WGSL and its statement tree matches the first module's.
    assert_eq!(roundtrip.second.info.entry_points.len(), 1);
}

#[test]
fn roundtrip_wgsl_reports_a_canonicalizing_shader_as_not_text_stable() {
    // A `let` immediately before a `while` whose condition uses it: the flat
    // IR has no Emit/declaration marker, so re-lowering places the let inside
    // the loop. Both compilations are valid and the statement tree matches,
    // but the text is not identical (documented in wgsl_emit).
    let source = "var<private> x: i32 = 5i;\n\
                  @compute @workgroup_size(1) fn cs() {\n\
                      let t = x;\n\
                      while (t > 0i) { x = x - 1i; }\n\
                  }\n";
    let roundtrip = roundtrip_wgsl(source).expect("roundtrip");
    assert!(!roundtrip.wgsl_stable());
    assert_eq!(roundtrip.first.entry_point_count(), 1);
    assert_eq!(roundtrip.second.entry_point_count(), 1);
    assert!(roundtrip.first.wgsl.contains("loop {"));
    assert!(roundtrip.second.wgsl.contains("loop {"));
    // The first emission still computes the load before the loop.
    let loop_pos = roundtrip.first.wgsl.find("loop {").unwrap();
    let load_pos = roundtrip.first.wgsl.find("let _emit_t0 = x;").unwrap();
    assert!(load_pos < loop_pos, "load must precede the loop:\n{}", roundtrip.first.wgsl);
}

#[test]
fn pipeline_error_fields_are_public_and_machine_readable() {
    let error = compile_wgsl("@compute fn main( {").unwrap_err();
    // Structured stage + detail.
    assert_eq!(error.stage, PipelineStage::Parse);
    assert_eq!(error.stage.as_str(), "parse");
    match &error.error {
        PipelineErrorDetail::Parse(parse) => {
            assert_eq!(parse.span, error.span.unwrap());
            assert_eq!(parse.message, error.message);
        }
        _ => panic!("expected parse detail"),
    }
    let _message: &str = error.message();
    let _span = error.span();
    let _stage = error.stage();
    let _ = error.clone();
}

#[test]
fn module_info_type_is_the_validator_result() {
    let compiled = compile_wgsl(COMPUTE_SHADER).unwrap();
    let info: &ModuleInfo = &compiled.info;
    assert_eq!(info.entry_points.len(), 1);
    assert!(info.type_layouts.len() >= 2);
    let _ = validate_module(&compiled.module, &ValidationOptions::default()).unwrap();
}
