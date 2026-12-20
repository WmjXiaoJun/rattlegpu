//! Tests for the WGSL entry-point interface and resource-binding validator.
//!
//! The valid cases are real WGSL vertex/fragment and compute shaders; the
//! invalid cases pin the error category, payload, span and, where useful, the
//! validation order. Rule numbers refer to the WGSL specification sections
//! documented in `src/wgsl_interface.rs`.

use wgpu_rattle::limits::Limits;
use wgpu_rattle::wgsl_interface::{
    validate_inter_stage, validate_shader_interface, Builtin, Interpolation, InterpolationSampling,
    InterpolationType, InterfaceError, InterfaceErrorKind, InterfaceValidationContext,
    IoDirection, ResourceClass, ShaderInterface, StageIoType,
};
use wgpu_rattle::wgsl_parser::{parse_module, Module, Scalar, ShaderStage};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn parse_ok(source: &str) -> Module {
    match parse_module(source) {
        Ok(module) => module,
        Err(error) => panic!(
            "parse_module failed for:\n{source}\n=> {:?} at {}..{} ({}..{})",
            error.kind,
            error.span.start,
            error.span.end,
            error.position(source).line,
            error.position(source).column
        ),
    }
}

fn context() -> InterfaceValidationContext {
    InterfaceValidationContext::default()
}

fn validate_with(
    source: &str,
    ctx: &InterfaceValidationContext,
) -> Result<ShaderInterface, InterfaceError> {
    let module = parse_ok(source);
    validate_shader_interface(&module, ctx)
}

fn validate_ok(source: &str) -> ShaderInterface {
    match validate_with(source, &context()) {
        Ok(interface) => interface,
        Err(error) => panic!(
            "validate_shader_interface unexpectedly failed for:\n{source}\n=> {:?}: {} at {}..{}",
            error.kind, error.message, error.span.start, error.span.end
        ),
    }
}

fn validate_err_with(source: &str, ctx: &InterfaceValidationContext) -> InterfaceError {
    match validate_with(source, ctx) {
        Ok(interface) => {
            panic!("expected an interface error for:\n{source}\ngot: {interface:?}")
        }
        Err(error) => {
            assert!(!error.message.is_empty(), "empty error message");
            error
        }
    }
}

fn validate_err(source: &str) -> InterfaceError {
    validate_err_with(source, &context())
}

fn assert_kind(error: &InterfaceError, expected: InterfaceErrorKind) {
    assert_eq!(
        error.kind, expected,
        "unexpected error kind (message: {})",
        error.message
    );
}

fn assert_message_contains(error: &InterfaceError, needle: &str) {
    assert!(
        error.message.contains(needle),
        "message {:?} does not contain {:?}",
        error.message,
        needle
    );
}

// ===========================================================================
// 1. Real shaders and the extracted interface model
// ===========================================================================

#[test]
fn valid_vertex_fragment_shader_extracts_interface() {
    let source = r#"
struct VertexInput {
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
}
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) @interpolate(flat) material: u32,
}
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    @builtin(front_facing) front_facing: bool,
    @location(0) color: vec4<f32>,
    @location(1) @interpolate(flat) material: u32,
}
@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    return VertexOutput(vec4<f32>(0.0, 0.0, 0.0, 1.0), in.color, 0u);
}
@fragment
fn fs_main(in: FragmentInput) -> @location(0) vec4<f32> {
    return in.color;
}
"#;
    let module = parse_ok(source);
    let interface = match validate_shader_interface(&module, &context()) {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {:?} {}", error.kind, error.message),
    };
    assert_eq!(interface.span, module.span);
    assert_eq!(interface.entry_points.len(), 2);
    assert_eq!(interface.entry_points_for_stage(ShaderStage::Vertex).len(), 1);
    assert_eq!(interface.entry_points_for_stage(ShaderStage::Fragment).len(), 1);
    assert_eq!(interface.entry_points_for_stage(ShaderStage::Compute).len(), 0);
    assert!(interface.bindings.is_empty());

    let vs = &interface.entry_points[0];
    assert_eq!(vs.name, "vs_main");
    assert_eq!(vs.stage, ShaderStage::Vertex);
    assert_eq!(vs.workgroup_size, None);
    assert_eq!(vs.inputs.len(), 4);
    assert_eq!(vs.outputs.len(), 3);
    // `function_index` points at the declaration in Module::items.
    assert!(vs.function_index < module.items.len());
    match &module.items[vs.function_index] {
        wgpu_rattle::wgsl_parser::ModuleItem::Function(function) => {
            assert_eq!(function.name, "vs_main");
        }
        other => panic!("function_index did not point at a function: {other:?}"),
    }

    // Inputs, flattened from the struct.
    assert_eq!(vs.inputs[0].name, "in.vertex_index");
    assert_eq!(vs.inputs[0].builtin, Some(Builtin::VertexIndex));
    assert_eq!(vs.inputs[0].location, None);
    assert_eq!(vs.inputs[0].ty, StageIoType::Scalar(Scalar::U32));
    assert_eq!(vs.inputs[0].interpolation, None);
    assert_eq!(vs.inputs[1].builtin, Some(Builtin::InstanceIndex));
    assert_eq!(vs.inputs[2].name, "in.position");
    assert_eq!(vs.inputs[2].location, Some(0));
    assert_eq!(
        vs.inputs[2].ty,
        StageIoType::Vector {
            size: 3,
            scalar: Scalar::F32
        }
    );
    assert_eq!(vs.inputs[3].name, "in.color");
    assert_eq!(vs.inputs[3].location, Some(1));
    assert_eq!(
        vs.inputs[3].ty,
        StageIoType::Vector {
            size: 4,
            scalar: Scalar::F32
        }
    );
    assert!(vs.inputs[2].is_user_defined());
    assert!(!vs.inputs[2].is_builtin());
    assert!(vs.inputs[0].is_builtin());
    assert!(!vs.inputs[0].is_user_defined());

    // Outputs.
    assert_eq!(vs.outputs[0].name, "clip_position");
    assert_eq!(vs.outputs[0].builtin, Some(Builtin::Position));
    assert_eq!(
        vs.outputs[0].ty,
        StageIoType::Vector {
            size: 4,
            scalar: Scalar::F32
        }
    );
    assert_eq!(vs.outputs[0].interpolation, None);
    assert!(!vs.outputs[0].invariant);
    assert_eq!(vs.outputs[1].name, "color");
    assert_eq!(vs.outputs[1].location, Some(0));
    assert_eq!(
        vs.outputs[1].interpolation,
        Some(Interpolation {
            kind: InterpolationType::Perspective,
            sampling: InterpolationSampling::Center,
        })
    );
    assert_eq!(vs.outputs[2].location, Some(1));
    assert_eq!(
        vs.outputs[2].interpolation,
        Some(Interpolation {
            kind: InterpolationType::Flat,
            sampling: InterpolationSampling::First,
        })
    );
    assert_eq!(vs.outputs[2].ty, StageIoType::Scalar(Scalar::U32));

    // Lookup helpers.
    assert!(vs.input_at_location(0).is_some());
    assert_eq!(vs.input_at_location(0).unwrap().name, "in.position");
    assert!(vs.input_at_location(9).is_none());
    assert!(vs.output_at_location(1).is_some());
    assert_eq!(vs.output_at_location(1).unwrap().ty, StageIoType::Scalar(Scalar::U32));
    assert!(vs.input_builtin(Builtin::VertexIndex).is_some());
    assert!(vs.input_builtin(Builtin::Position).is_none());
    assert!(vs.output_builtin(Builtin::Position).is_some());

    let fs = &interface.entry_points[1];
    assert_eq!(fs.name, "fs_main");
    assert_eq!(fs.stage, ShaderStage::Fragment);
    assert_eq!(fs.workgroup_size, None);
    assert_eq!(fs.inputs.len(), 4);
    assert_eq!(fs.outputs.len(), 1);
    assert_eq!(fs.inputs[0].builtin, Some(Builtin::Position));
    assert_eq!(fs.inputs[1].builtin, Some(Builtin::FrontFacing));
    assert_eq!(fs.inputs[1].ty, StageIoType::Scalar(Scalar::Bool));
    assert_eq!(fs.inputs[2].location, Some(0));
    assert_eq!(
        fs.inputs[2].interpolation,
        Some(Interpolation {
            kind: InterpolationType::Perspective,
            sampling: InterpolationSampling::Center,
        })
    );
    assert_eq!(fs.inputs[3].location, Some(1));
    assert_eq!(
        fs.inputs[3].interpolation,
        Some(Interpolation {
            kind: InterpolationType::Flat,
            sampling: InterpolationSampling::First,
        })
    );
    assert_eq!(fs.outputs[0].location, Some(0));
    assert_eq!(
        fs.outputs[0].ty,
        StageIoType::Vector {
            size: 4,
            scalar: Scalar::F32
        }
    );
    // @interpolate is not significant on fragment outputs.
    assert_eq!(fs.outputs[0].interpolation, None);

    // The vertex output / fragment input pairs match.
    assert_eq!(
        validate_inter_stage(vs, fs),
        Ok(()),
        "vertex/fragment stage interface should match"
    );
    assert_eq!(interface.validate_vertex_fragment("vs_main", "fs_main"), Ok(()));
    assert!(interface.entry_point("vs_main", ShaderStage::Fragment).is_none());
    assert!(interface.entry_point("vs_main", ShaderStage::Vertex).is_some());
}

#[test]
fn valid_direct_io_with_builtins_and_invariant_position() {
    let source = r#"
enable primitive_index;
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) @invariant vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
@fragment
fn fs_main(
    @builtin(position) position: vec4<f32>,
    @builtin(front_facing) front_facing: bool,
    @builtin(sample_index) sample_index: u32,
    @builtin(sample_mask) sample_mask: u32,
    @builtin(primitive_index) primitive_index: u32,
) -> @location(0) vec4<f32> {
    return position;
}
"#;
    let interface = validate_ok(source);
    assert_eq!(interface.entry_points.len(), 2);

    let vs = interface
        .entry_point("vs_main", ShaderStage::Vertex)
        .expect("vertex entry point");
    assert_eq!(vs.outputs.len(), 1);
    assert_eq!(vs.outputs[0].name, "return");
    assert_eq!(vs.outputs[0].builtin, Some(Builtin::Position));
    assert!(vs.outputs[0].invariant, "@invariant(position) must be recorded");
    assert_eq!(vs.inputs.len(), 1);
    assert_eq!(vs.inputs[0].name, "index");
    assert_eq!(vs.inputs[0].builtin, Some(Builtin::VertexIndex));

    let fs = interface
        .entry_point("fs_main", ShaderStage::Fragment)
        .expect("fragment entry point");
    assert_eq!(fs.inputs.len(), 5);
    assert_eq!(fs.inputs[0].builtin, Some(Builtin::Position));
    assert_eq!(fs.inputs[1].builtin, Some(Builtin::FrontFacing));
    assert_eq!(fs.inputs[2].builtin, Some(Builtin::SampleIndex));
    assert_eq!(fs.inputs[3].builtin, Some(Builtin::SampleMask));
    assert_eq!(fs.inputs[4].builtin, Some(Builtin::PrimitiveIndex));
    assert_eq!(fs.inputs[4].ty, StageIoType::Scalar(Scalar::U32));
    // A direct result is named "return".
    assert_eq!(fs.outputs[0].name, "return");
    assert_eq!(fs.outputs[0].location, Some(0));
    assert_eq!(interface.validate_vertex_fragment("vs_main", "fs_main"), Ok(()));
}

#[test]
fn fragment_outputs_and_optional_return_type() {
    let source = r#"
struct MrtOut {
    @location(0) color: vec4<f32>,
    @location(1) id: vec4<u32>,
    @location(2) depth: f32,
}
@fragment fn fs_depth(@builtin(position) position: vec4<f32>) -> @builtin(frag_depth) f32 {
    return 0.5;
}
@fragment fn fs_mask() -> @builtin(sample_mask) u32 {
    return 1u;
}
@fragment fn fs_mrt() -> MrtOut {
    return MrtOut(vec4<f32>(1.0), vec4<u32>(0u), 0.5);
}
@fragment fn fs_empty() {
    discard;
}
"#;
    let interface = validate_ok(source);
    assert_eq!(interface.entry_points.len(), 4);

    let fs_depth = interface
        .entry_point("fs_depth", ShaderStage::Fragment)
        .expect("fs_depth");
    assert_eq!(fs_depth.outputs.len(), 1);
    assert_eq!(fs_depth.outputs[0].builtin, Some(Builtin::FragDepth));
    assert_eq!(fs_depth.outputs[0].ty, StageIoType::Scalar(Scalar::F32));

    let fs_mask = interface
        .entry_point("fs_mask", ShaderStage::Fragment)
        .expect("fs_mask");
    assert_eq!(fs_mask.outputs.len(), 1);
    assert_eq!(fs_mask.outputs[0].builtin, Some(Builtin::SampleMask));
    assert_eq!(fs_mask.outputs[0].ty, StageIoType::Scalar(Scalar::U32));

    let fs_mrt = interface
        .entry_point("fs_mrt", ShaderStage::Fragment)
        .expect("fs_mrt");
    assert_eq!(fs_mrt.outputs.len(), 3);
    assert_eq!(fs_mrt.outputs[0].name, "color");
    assert_eq!(fs_mrt.outputs[0].location, Some(0));
    assert_eq!(fs_mrt.outputs[0].interpolation, None);
    assert_eq!(fs_mrt.outputs[1].name, "id");
    assert_eq!(
        fs_mrt.outputs[1].ty,
        StageIoType::Vector {
            size: 4,
            scalar: Scalar::U32
        }
    );
    // Integer fragment outputs do not need @interpolate(flat).
    assert_eq!(fs_mrt.outputs[1].interpolation, None);
    assert_eq!(fs_mrt.outputs[2].name, "depth");
    assert_eq!(fs_mrt.outputs[2].ty, StageIoType::Scalar(Scalar::F32));

    let fs_empty = interface
        .entry_point("fs_empty", ShaderStage::Fragment)
        .expect("fs_empty");
    assert!(fs_empty.inputs.is_empty());
    assert!(fs_empty.outputs.is_empty());
}

#[test]
fn valid_compute_shader_and_compute_builtins() {
    let source = r#"
struct Particle {
    position: vec4<f32>,
    velocity: vec4<f32>,
}
struct Params {
    delta_time: f32,
    count: u32,
}
@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<uniform> params: Params;

struct ComputeInputs {
    @builtin(local_invocation_id) local_invocation_id: vec3<u32>,
    @builtin(local_invocation_index) local_invocation_index: u32,
    @builtin(global_invocation_id) global_invocation_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
}
@compute @workgroup_size(8, 4, 2)
fn cs_main(input: ComputeInputs) {
    let index = input.global_invocation_id.x;
    if (index < params.count) {
        particles[index].position = particles[index].position + vec4<f32>(0.0, 0.0, 0.0, params.delta_time);
    }
}
@compute @workgroup_size(64)
fn cs_direct(@builtin(global_invocation_id) id: vec3<u32>) {
    let flat = id.x;
}
"#;
    let interface = validate_ok(source);
    assert_eq!(interface.entry_points.len(), 2);
    assert_eq!(interface.entry_points_for_stage(ShaderStage::Compute).len(), 2);

    let cs = interface
        .entry_point("cs_main", ShaderStage::Compute)
        .expect("cs_main");
    assert_eq!(cs.workgroup_size, Some([8, 4, 2]));
    assert!(cs.outputs.is_empty(), "compute entry points have no outputs");
    assert_eq!(cs.inputs.len(), 5);
    assert_eq!(
        cs.inputs[0].builtin,
        Some(Builtin::LocalInvocationId)
    );
    assert_eq!(
        cs.inputs[0].ty,
        StageIoType::Vector {
            size: 3,
            scalar: Scalar::U32
        }
    );
    assert_eq!(
        cs.inputs[1].builtin,
        Some(Builtin::LocalInvocationIndex)
    );
    assert_eq!(cs.inputs[1].ty, StageIoType::Scalar(Scalar::U32));
    assert_eq!(
        cs.inputs[2].builtin,
        Some(Builtin::GlobalInvocationId)
    );
    assert_eq!(cs.inputs[3].builtin, Some(Builtin::WorkgroupId));
    assert_eq!(cs.inputs[4].builtin, Some(Builtin::NumWorkgroups));
    assert_eq!(cs.inputs[0].name, "input.local_invocation_id");
    assert!(cs.inputs[0].interpolation.is_none());

    assert_eq!(interface.bindings.len(), 2);
    assert_eq!(interface.bindings[0].name, "particles");
    assert_eq!(interface.bindings[0].group, 0);
    assert_eq!(interface.bindings[0].binding, 0);
    assert_eq!(interface.bindings[0].class, ResourceClass::StorageBuffer);
    assert_eq!(interface.bindings[0].address_space.as_deref(), Some("storage"));
    assert_eq!(interface.bindings[0].access_mode.as_deref(), Some("read_write"));
    assert_eq!(interface.bindings[1].name, "params");
    assert_eq!(interface.bindings[1].class, ResourceClass::UniformBuffer);

    let direct = interface
        .entry_point("cs_direct", ShaderStage::Compute)
        .expect("cs_direct");
    assert_eq!(direct.workgroup_size, Some([64, 1, 1]));
    assert_eq!(direct.inputs.len(), 1);
    assert_eq!(direct.inputs[0].name, "id");
    assert_eq!(direct.inputs[0].builtin, Some(Builtin::GlobalInvocationId));
}

#[test]
fn real_textured_render_shader_pipeline() {
    let source = r#"
struct Camera {
    view_proj: mat4x4<f32>,
    position: vec4<f32>,
}
struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) normal: vec3<f32>,
}
struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) world_position: vec3<f32>,
}
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var albedo: texture_2d<f32>;
@group(0) @binding(2) var albedo_sampler: sampler;

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    let world = vec4<f32>(in.position, 1.0);
    var out: VertexOut;
    out.clip_position = camera.view_proj * world;
    out.uv = in.uv;
    out.normal = in.normal;
    out.world_position = world.xyz;
    return out;
}
@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let sampled = textureSample(albedo, albedo_sampler, in.uv);
    let lighting = clamp(dot(in.normal, vec3<f32>(0.0, 1.0, 0.0)), 0.0, 1.0);
    return sampled * lighting;
}
"#;
    let interface = validate_ok(source);
    assert_eq!(interface.entry_points.len(), 2);
    assert_eq!(interface.bindings.len(), 3);

    let vs = interface
        .entry_point("vs_main", ShaderStage::Vertex)
        .expect("vs_main");
    assert_eq!(vs.inputs.len(), 3);
    assert_eq!(vs.outputs.len(), 4);
    assert_eq!(vs.outputs[0].builtin, Some(Builtin::Position));
    assert_eq!(vs.outputs[1].name, "uv");
    assert_eq!(vs.outputs[1].location, Some(0));
    assert_eq!(vs.outputs[2].location, Some(1));
    assert_eq!(vs.outputs[3].location, Some(2));
    assert_eq!(
        vs.outputs[1].ty,
        StageIoType::Vector {
            size: 2,
            scalar: Scalar::F32
        }
    );

    let fs = interface
        .entry_point("fs_main", ShaderStage::Fragment)
        .expect("fs_main");
    assert_eq!(fs.inputs.len(), 4);
    assert_eq!(fs.inputs[0].builtin, Some(Builtin::Position));
    assert_eq!(fs.inputs[1].location, Some(0));
    assert_eq!(fs.inputs[2].location, Some(1));
    assert_eq!(fs.inputs[3].location, Some(2));
    assert_eq!(validate_inter_stage(vs, fs), Ok(()));

    assert_eq!(interface.bindings[0].name, "camera");
    assert_eq!(interface.bindings[0].class, ResourceClass::UniformBuffer);
    assert_eq!(interface.bindings[1].name, "albedo");
    assert_eq!(interface.bindings[1].class, ResourceClass::Texture);
    assert_eq!(interface.bindings[2].name, "albedo_sampler");
    assert_eq!(interface.bindings[2].class, ResourceClass::Sampler);
    assert!(interface.binding(0, 2).is_some());
    assert_eq!(interface.binding(0, 2).unwrap().name, "albedo_sampler");
    assert!(interface.binding(1, 0).is_none());
}

// ===========================================================================
// 2. Entry points: stages, names, helper functions
// ===========================================================================

#[test]
fn empty_module_and_helper_only_module_are_valid() {
    let empty = validate_ok("");
    assert!(empty.entry_points.is_empty());
    assert!(empty.bindings.is_empty());
    assert_eq!(empty.span, parse_ok("").span);

    let source = r#"
const TWO: f32 = 2.0;
fn scale(value: f32) -> f32 {
    return value * TWO;
}
struct Pair {
    @location(0) a: f32,
    @location(1) b: vec2<f32>,
}
fn consume(pair: Pair) -> f32 {
    return pair.a + pair.b.x;
}
"#;
    let interface = validate_ok(source);
    assert!(interface.entry_points.is_empty());
    assert!(interface.bindings.is_empty());
}

#[test]
fn duplicate_entry_point_names_are_rejected() {
    let source = r#"
@vertex fn duplicate_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@fragment fn duplicate_main() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#;
    let error = validate_err(source);
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateEntryPointName {
            name: "duplicate_main".to_string(),
        },
    );
    assert_eq!(error.span.text(source), "duplicate_main");
    assert_message_contains(&error, "duplicate entry point name `duplicate_main`");
}

#[test]
fn multiple_stage_attributes_are_rejected() {
    let error = validate_err("@vertex @fragment fn f() {}");
    assert_kind(&error, InterfaceErrorKind::MultipleStageAttributes);
    assert_eq!(error.span.text("@vertex @fragment fn f() {}"), "@fragment");

    let error = validate_err("@compute @compute @workgroup_size(1) fn f() {}");
    assert_kind(&error, InterfaceErrorKind::MultipleStageAttributes);

    let error = validate_err("@vertex @compute @workgroup_size(1) fn f() {}");
    assert_kind(&error, InterfaceErrorKind::MultipleStageAttributes);
}

#[test]
fn stage_attributes_take_no_arguments() {
    let source = "@vertex(1) fn f() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }";
    let error = validate_err(source);
    assert_kind(
        &error,
        InterfaceErrorKind::InvalidAttribute { attribute: "vertex" },
    );
    assert_eq!(error.span.text(source), "@vertex(1)");
}

#[test]
fn io_attributes_on_non_entry_functions_are_rejected() {
    let source = "fn helper(@location(0) x: f32) -> f32 { return x; }";
    let error = validate_err(source);
    assert_kind(&error, InterfaceErrorKind::IoAttributeOnNonEntryPoint);
    assert_eq!(error.span.text(source), "@location(0)");

    let source = "fn helper() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }";
    let error = validate_err(source);
    assert_kind(&error, InterfaceErrorKind::IoAttributeOnNonEntryPoint);
    assert_eq!(error.span.text(source), "@builtin(position)");

    let error = validate_err("fn helper(@builtin(vertex_index) i: u32) {}");
    assert_kind(&error, InterfaceErrorKind::IoAttributeOnNonEntryPoint);

    let error = validate_err("fn helper(@interpolate(flat) x: f32) {}");
    assert_kind(&error, InterfaceErrorKind::IoAttributeOnNonEntryPoint);

    let error = validate_err("fn helper(@invariant x: f32) {}");
    assert_kind(&error, InterfaceErrorKind::IoAttributeOnNonEntryPoint);

    // A plain helper is fine, and calling it from an entry point is ignored
    // (bodies are not analysed by this layer).
    let interface = validate_ok(
        "fn helper(x: f32) -> f32 { return x; } @compute @workgroup_size(1) fn cs() { let y = helper(1.0); }",
    );
    assert_eq!(interface.entry_points.len(), 1);
}

#[test]
fn workgroup_size_on_non_compute_functions_is_rejected() {
    let source = "@vertex @workgroup_size(1) fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }";
    let error = validate_err(source);
    assert_kind(&error, InterfaceErrorKind::WorkgroupSizeNotAllowed);
    assert_eq!(error.span.text(source), "@workgroup_size(1)");

    let source = "@fragment @workgroup_size(8) fn fs() {}";
    let error = validate_err(source);
    assert_kind(&error, InterfaceErrorKind::WorkgroupSizeNotAllowed);

    let error = validate_err("@workgroup_size(8) fn helper() {}");
    assert_kind(&error, InterfaceErrorKind::WorkgroupSizeNotAllowed);
}

// ===========================================================================
// 3. Missing / multiple IO attributes, struct IO and aliases
// ===========================================================================

#[test]
fn missing_and_multiple_io_attributes() {
    let error = validate_err(
        "@fragment fn fs(x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(&error, InterfaceErrorKind::MissingIoAttribute);
    assert_message_contains(&error, "`x`");

    let error = validate_err(
        r#"
struct In { x: f32 }
@fragment fn fs(i: In) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::MissingIoAttribute);
    assert_message_contains(&error, "`i.x`");

    let error = validate_err(
        "@fragment fn fs(@location(0) @builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> { return p; }",
    );
    assert_kind(&error, InterfaceErrorKind::MultipleIoAttributes);

    let error = validate_err("struct In { @location(0) @builtin(position) p: vec4<f32> }");
    assert_kind(&error, InterfaceErrorKind::MultipleIoAttributes);

    let error = validate_err("@fragment fn fs() -> vec4<f32> { return vec4<f32>(0.0); }");
    assert_kind(&error, InterfaceErrorKind::MissingIoAttribute);
    assert_message_contains(&error, "`return`");

    let error = validate_err(
        r#"
struct Out { @location(0) color: vec4<f32>, other: f32 }
@fragment fn fs() -> Out { return Out(vec4<f32>(0.0), 0.0); }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::MissingIoAttribute);
    assert_message_contains(&error, "`other`");
}

#[test]
fn struct_io_containers_and_nested_structs() {
    // @location / @builtin cannot be applied to a struct type itself.
    let source = r#"
struct In { @location(0) x: f32 }
@fragment fn fs(@location(1) i: In) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#;
    let error = validate_err(source);
    assert_kind(&error, InterfaceErrorKind::InvalidIoType);
    assert_eq!(error.span.text(source), "@location(1)");
    assert_message_contains(&error, "structure type");

    let error = validate_err(
        r#"
struct In { @location(0) x: f32 }
@fragment fn fs(@builtin(position) i: In) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::InvalidIoType);

    // Nested structures with user-defined IO are invalid (§13.3.1.3 example).
    let error = validate_err(
        r#"
struct A { @location(0) x: f32 }
struct B { a: A }
@fragment fn fs(b: B) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::NestedIoStruct);
    assert_message_contains(&error, "`a`");

    let error = validate_err(
        r#"
struct A { @location(0) x: f32 }
struct B { @location(0) a: A }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::InvalidIoType);

    // A nested struct is fine in a structure that is not entry-point IO.
    let interface = validate_ok("struct A { x: f32 } struct B { a: A } fn helper(b: B) {}");
    assert!(interface.entry_points.is_empty());

    // @interpolate on the struct container is rejected as requiring @location.
    let error = validate_err(
        r#"
struct In { @location(0) x: f32 }
@fragment fn fs(@interpolate(flat, center) i: In) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::InterpolateRequiresLocation);

    let error = validate_err(
        r#"
struct In { @location(0) x: f32 }
@fragment fn fs(@invariant i: In) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::InvariantNotAllowed);

    let error = validate_err(
        r#"
struct Out { @builtin(position) p: vec4<f32> }
@vertex fn vs() -> @blend_src(0) Out { return Out(vec4<f32>(0.0)); }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::BlendSrcNotAllowed);
}

#[test]
fn type_aliases_are_resolved_for_io() {
    let source = r#"
alias Float = f32;
alias Vec4 = vec4<Float>;
alias Position = Vec4;
struct VertexIn {
    @location(0) position: Vec4,
    @location(1) weight: Float,
}
alias Input = VertexIn;
struct VertexOut {
    @builtin(position) clip_position: Position,
    @location(0) color: Vec4,
}
alias Output = VertexOut;
@vertex fn vs_main(in: Input) -> Output {
    return Output(vec4<f32>(0.0), in.position);
}
@fragment fn fs_main(@location(0) color: Vec4) -> @location(0) Vec4 {
    return color;
}
"#;
    let interface = validate_ok(source);
    let vs = interface
        .entry_point("vs_main", ShaderStage::Vertex)
        .expect("vs_main");
    assert_eq!(vs.inputs.len(), 2);
    assert_eq!(
        vs.inputs[0].ty,
        StageIoType::Vector {
            size: 4,
            scalar: Scalar::F32
        }
    );
    assert_eq!(vs.inputs[1].ty, StageIoType::Scalar(Scalar::F32));
    assert_eq!(
        vs.outputs[0].ty,
        StageIoType::Vector {
            size: 4,
            scalar: Scalar::F32
        }
    );
    assert_eq!(vs.outputs[1].location, Some(0));
    let fs = interface
        .entry_point("fs_main", ShaderStage::Fragment)
        .expect("fs_main");
    assert_eq!(validate_inter_stage(vs, fs), Ok(()));

    // Alias as a vector element type.
    let interface = validate_ok(
        r#"
alias Float = f32;
@fragment fn fs(@location(0) a: vec2<Float>, @location(1) b: vec3<Float>) -> @location(0) vec4<f32> {
    return vec4<f32>(a, b.x, 1.0);
}
"#,
    );
    let fs = interface.entry_points.first().expect("entry point");
    assert_eq!(
        fs.inputs[0].ty,
        StageIoType::Vector {
            size: 2,
            scalar: Scalar::F32
        }
    );

    // An aliased vec4 keeps the built-in type check happy.
    validate_ok(
        r#"
alias Position = vec4<f32>;
@vertex fn vs() -> @builtin(position) Position { return vec4<f32>(0.0); }
"#,
    );

    // Unresolved named types are not IO types.
    let error = validate_err(
        "@fragment fn fs(@location(0) x: MissingType) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(&error, InterfaceErrorKind::InvalidIoType);

    let error = validate_err(
        r#"
alias Vec3 = vec3<f32>;
@fragment fn fs(@builtin(position) p: Vec3) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
    assert_kind(
        &error,
        InterfaceErrorKind::InvalidBuiltinType {
            builtin: Builtin::Position,
            expected: StageIoType::Vector {
                size: 4,
                scalar: Scalar::F32,
            },
            found: StageIoType::Vector {
                size: 3,
                scalar: Scalar::F32,
            },
        },
    );
}

#[test]
fn alias_cycles_are_reported_when_used() {
    let source = "alias Loop = Loop;\n@fragment fn fs(@location(0) x: Loop) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }";
    let error = validate_err(source);
    assert!(matches!(error.kind, InterfaceErrorKind::AliasCycle { .. }));
    assert_message_contains(&error, "Loop");

    let error = validate_err(
        r#"
alias A = B;
alias B = C;
alias C = A;
@fragment fn fs(@location(0) x: A) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
    assert!(matches!(error.kind, InterfaceErrorKind::AliasCycle { .. }));

    // A cycle in an unused alias is not diagnosed (no name resolution).
    validate_ok("alias A = B; alias B = A;");

    // A long but finite alias chain works, up to MAX_ALIAS_DEPTH (32).
    let mut source = String::new();
    source.push_str("alias T0 = vec4<f32>;\n");
    for i in 1..=10 {
        source.push_str(&format!("alias T{i} = T{};\n", i - 1));
    }
    source.push_str(
        "@fragment fn fs(@location(0) x: T10) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }\n",
    );
    let interface = validate_ok(&source);
    assert_eq!(
        interface.entry_points[0].inputs[0].ty,
        StageIoType::Vector {
            size: 4,
            scalar: Scalar::F32
        }
    );

    let mut deep = String::new();
    deep.push_str("alias T0 = vec4<f32>;\n");
    for i in 1..=40 {
        deep.push_str(&format!("alias T{i} = T{};\n", i - 1));
    }
    deep.push_str(
        "@fragment fn fs(@location(0) x: T40) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }\n",
    );
    let error = validate_err(&deep);
    assert!(matches!(error.kind, InterfaceErrorKind::AliasCycle { .. }));
}

#[test]
fn location_types_must_be_numeric_scalar_or_vector() {
    let cases = [
        "@fragment fn fs(@location(0) x: bool) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(0) x: vec2<bool>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(0) x: mat4<f32>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(0) x: array<f32, 4>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(0) x: atomic<u32>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(0) x: texture_2d<f32>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs() -> @location(0) mat3x3<f32> { return mat3x3<f32>(0.0); }",
    ];
    for source in cases {
        let error = validate_err(source);
        assert_kind(&error, InterfaceErrorKind::InvalidIoType);
        assert_message_contains(&error, "numeric scalar or vector");
    }

    // Every numeric scalar/vector shape the parser knows is accepted at a
    // location (extension scalar types are treated as numeric; see module docs).
    validate_ok(
        r#"
@fragment fn fs(
    @location(0) a: f32,
    @location(1) @interpolate(flat) b: i32,
    @location(2) @interpolate(flat) c: u32,
    @location(3) d: vec2<f32>,
    @location(4) @interpolate(flat) e: vec3<u32>,
    @location(5) @interpolate(flat) f: vec4<i32>,
) -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}
"#,
    );
}

#[test]
fn location_arguments_are_validated_constant_expressions() {
    // Const identifiers and integer constant arithmetic are evaluated.
    let interface = validate_ok(
        r#"
const BASE: u32 = 2u;
const NEXT: i32 = 3;
@fragment fn fs(
    @location(BASE) a: f32,
    @location(NEXT) b: f32,
    @location((1 << 2)) c: f32,
    @location(10 / 2) d: f32,
) -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}
"#,
    );
    let fs = &interface.entry_points[0];
    assert_eq!(fs.inputs[0].location, Some(2));
    assert_eq!(fs.inputs[1].location, Some(3));
    assert_eq!(fs.inputs[2].location, Some(4));
    assert_eq!(fs.inputs[3].location, Some(5));
}

#[test]
fn invalid_location_arguments() {
    let cases = [
        "@fragment fn fs(@location(-1) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(1.5) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(true) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(UNKNOWN) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location() x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(0, 1) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(1 / 0) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(1 << 40) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    ];
    for source in cases {
        let error = validate_err(source);
        assert_kind(
            &error,
            InterfaceErrorKind::InvalidAttribute { attribute: "location" },
        );
        assert_message_contains(&error, "@location");
    }

    // A const that is not an integer cannot be a location.
    let error = validate_err(
        r#"
const BAD: f32 = 1.0;
@fragment fn fs(@location(BAD) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
    assert_kind(
        &error,
        InterfaceErrorKind::InvalidAttribute { attribute: "location" },
    );

    // An override without a default cannot be evaluated.
    let error = validate_err(
        r#"
override LOC: u32;
@fragment fn fs(@location(LOC) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
    assert_kind(
        &error,
        InterfaceErrorKind::InvalidAttribute { attribute: "location" },
    );
}

#[test]
fn duplicate_same_kind_attributes_are_rejected() {
    let error = validate_err(
        "@fragment fn fs(@location(0) @location(1) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateAttribute { attribute: "location" },
    );

    let error = validate_err(
        "@fragment fn fs(@builtin(position) @builtin(front_facing) p: vec4<f32>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateAttribute { attribute: "builtin" },
    );

    let error = validate_err(
        "@fragment fn fs(@location(0) @interpolate(flat) @interpolate(flat) x: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateAttribute {
            attribute: "interpolate",
        },
    );

    let error = validate_err(
        "@vertex fn vs() -> @builtin(position) @invariant @invariant vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateAttribute { attribute: "invariant" },
    );

    let error = validate_err("struct S { @location(0) @location(1) x: f32 }");
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateAttribute { attribute: "location" },
    );
}

// ===========================================================================
// 4. Built-ins: availability, types, uniqueness, extensions
// ===========================================================================

#[test]
fn builtin_availability_by_stage_and_direction() {
    let cases: [(&str, Builtin, ShaderStage, IoDirection); 11] = [
        (
            "@vertex fn vs(@builtin(front_facing) f: bool) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
            Builtin::FrontFacing,
            ShaderStage::Vertex,
            IoDirection::Input,
        ),
        (
            "@vertex fn vs(@builtin(position) p: vec4<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
            Builtin::Position,
            ShaderStage::Vertex,
            IoDirection::Input,
        ),
        (
            "@vertex fn vs() -> @builtin(frag_depth) f32 { return 0.5; }",
            Builtin::FragDepth,
            ShaderStage::Vertex,
            IoDirection::Output,
        ),
        (
            "@fragment fn fs(@builtin(vertex_index) i: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
            Builtin::VertexIndex,
            ShaderStage::Fragment,
            IoDirection::Input,
        ),
        (
            "@fragment fn fs(@builtin(instance_index) i: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
            Builtin::InstanceIndex,
            ShaderStage::Fragment,
            IoDirection::Input,
        ),
        (
            "@fragment fn fs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
            Builtin::Position,
            ShaderStage::Fragment,
            IoDirection::Output,
        ),
        (
            "@fragment fn fs() -> @builtin(front_facing) bool { return true; }",
            Builtin::FrontFacing,
            ShaderStage::Fragment,
            IoDirection::Output,
        ),
        (
            "@vertex fn vs() -> @builtin(sample_mask) u32 { return 1u; }",
            Builtin::SampleMask,
            ShaderStage::Vertex,
            IoDirection::Output,
        ),
        (
            "@compute @workgroup_size(1) fn cs(@builtin(position) p: vec4<f32>) {}",
            Builtin::Position,
            ShaderStage::Compute,
            IoDirection::Input,
        ),
        (
            "@compute @workgroup_size(1) fn cs(@builtin(front_facing) f: bool) {}",
            Builtin::FrontFacing,
            ShaderStage::Compute,
            IoDirection::Input,
        ),
        (
            "@fragment fn fs(@builtin(workgroup_id) w: vec3<u32>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
            Builtin::WorkgroupId,
            ShaderStage::Fragment,
            IoDirection::Input,
        ),
    ];
    for (source, builtin, stage, direction) in cases {
        let error = validate_err(source);
        assert_kind(
            &error,
            InterfaceErrorKind::BuiltinNotAvailable {
                builtin,
                stage,
                direction,
            },
        );
        assert_message_contains(&error, builtin.as_str());
    }

    // Compute built-ins are input-only: a compute entry point cannot return.
    let error = validate_err(
        "@compute @workgroup_size(1) fn cs() -> @builtin(local_invocation_index) u32 { return 0u; }",
    );
    assert_kind(&error, InterfaceErrorKind::ComputeMustNotReturn);

    // `sample_mask` is valid as both a fragment input and a fragment output,
    // and `position` is valid as a vertex output plus fragment input.
    validate_ok(
        r#"
@fragment fn fs(@builtin(position) p: vec4<f32>, @builtin(sample_mask) mask: u32) -> @builtin(sample_mask) u32 {
    return mask;
}
@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
}

#[test]
fn builtin_types_must_match_the_table() {
    let cases: [(&str, Builtin, StageIoType, StageIoType); 7] = [
        (
            "@fragment fn fs(@builtin(position) p: vec3<f32>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
            Builtin::Position,
            StageIoType::Vector {
                size: 4,
                scalar: Scalar::F32,
            },
            StageIoType::Vector {
                size: 3,
                scalar: Scalar::F32,
            },
        ),
        (
            "@fragment fn fs(@builtin(front_facing) f: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
            Builtin::FrontFacing,
            StageIoType::Scalar(Scalar::Bool),
            StageIoType::Scalar(Scalar::U32),
        ),
        (
            "@fragment fn fs() -> @builtin(frag_depth) f64 { return 0.5; }",
            Builtin::FragDepth,
            StageIoType::Scalar(Scalar::F32),
            StageIoType::Scalar(Scalar::F64),
        ),
        (
            "@fragment fn fs(@builtin(sample_index) i: i32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
            Builtin::SampleIndex,
            StageIoType::Scalar(Scalar::U32),
            StageIoType::Scalar(Scalar::I32),
        ),
        (
            "@vertex fn vs(@builtin(vertex_index) i: i32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
            Builtin::VertexIndex,
            StageIoType::Scalar(Scalar::U32),
            StageIoType::Scalar(Scalar::I32),
        ),
        (
            "@compute @workgroup_size(1) fn cs(@builtin(local_invocation_id) id: vec2<u32>) {}",
            Builtin::LocalInvocationId,
            StageIoType::Vector {
                size: 3,
                scalar: Scalar::U32,
            },
            StageIoType::Vector {
                size: 2,
                scalar: Scalar::U32,
            },
        ),
        (
            "@compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id: vec3<i32>) {}",
            Builtin::GlobalInvocationId,
            StageIoType::Vector {
                size: 3,
                scalar: Scalar::U32,
            },
            StageIoType::Vector {
                size: 3,
                scalar: Scalar::I32,
            },
        ),
    ];
    for (source, builtin, expected, found) in cases {
        let error = validate_err(source);
        assert_kind(
            &error,
            InterfaceErrorKind::InvalidBuiltinType {
                builtin,
                expected,
                found,
            },
        );
        assert_message_contains(&error, expected.describe().as_str());
        assert_message_contains(&error, found.describe().as_str());
    }

    // A non-scalar/vector type for a built-in is an invalid IO type.
    let error = validate_err(
        "@fragment fn fs(@builtin(position) p: mat4<f32>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(&error, InterfaceErrorKind::InvalidIoType);
    assert_message_contains(&error, "position");

    let error = validate_err(
        "@vertex fn vs() -> @builtin(position) array<f32, 4> { return array<f32, 4>(0.0); }",
    );
    assert_kind(&error, InterfaceErrorKind::InvalidIoType);
}

#[test]
fn duplicate_builtins_are_rejected_per_direction() {
    let error = validate_err(
        r#"
struct Out {
    @builtin(position) a: vec4<f32>,
    @builtin(position) b: vec4<f32>,
}
@vertex fn vs() -> Out { return Out(vec4<f32>(0.0), vec4<f32>(0.0)); }
"#,
    );
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateBuiltin {
            builtin: Builtin::Position,
            direction: IoDirection::Output,
        },
    );

    let error = validate_err(
        "@fragment fn fs(@builtin(position) a: vec4<f32>, @builtin(position) b: vec4<f32>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateBuiltin {
            builtin: Builtin::Position,
            direction: IoDirection::Input,
        },
    );

    let error = validate_err(
        r#"
struct In { @builtin(front_facing) flag: bool }
@fragment fn fs(i: In, @builtin(front_facing) flag: bool) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateBuiltin {
            builtin: Builtin::FrontFacing,
            direction: IoDirection::Input,
        },
    );

    // The same built-in as an input and as an output is fine.
    validate_ok(
        "@fragment fn fs(@builtin(sample_mask) input_mask: u32) -> @builtin(sample_mask) u32 { return input_mask; }",
    );

    // `sample_mask` as a fragment input does not conflict with position input.
    validate_ok(
        "@fragment fn fs(@builtin(position) p: vec4<f32>, @builtin(sample_mask) m: u32) -> @location(0) vec4<f32> { return p; }",
    );
}

#[test]
fn extension_and_unknown_builtin_names() {
    // `primitive_index` is gated by `enable primitive_index;` (phase-5 audit
    // F3): without the directive it is rejected like the other extension
    // built-ins.
    let error = validate_err(
        "@fragment fn fs(@builtin(primitive_index) p: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::BuiltinRequiresExtension {
            builtin: Builtin::PrimitiveIndex,
            extension: "primitive_index",
        },
    );
    assert_message_contains(&error, "primitive_index");
    assert_message_contains(&error, "enable primitive_index;");

    let error = validate_err(
        "@vertex fn vs(@builtin(clip_distances) c: array<f32, 8>) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::BuiltinRequiresExtension {
            builtin: Builtin::ClipDistances,
            extension: "clip_distances",
        },
    );
    assert_message_contains(&error, "clip_distances");

    let error = validate_err(
        "@compute @workgroup_size(1) fn cs(@builtin(global_invocation_index) i: u32) {}",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::BuiltinRequiresExtension {
            builtin: Builtin::GlobalInvocationIndex,
            extension: "linear_indexing",
        },
    );

    let error = validate_err(
        "@compute @workgroup_size(1) fn cs(@builtin(workgroup_index) i: u32) {}",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::BuiltinRequiresExtension {
            builtin: Builtin::WorkgroupIndex,
            extension: "linear_indexing",
        },
    );

    let error = validate_err(
        "@compute @workgroup_size(1) fn cs(@builtin(subgroup_invocation_id) i: u32) {}",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::BuiltinRequiresExtension {
            builtin: Builtin::SubgroupInvocationId,
            extension: "subgroups",
        },
    );

    let error = validate_err(
        "@fragment fn fs(@builtin(subgroup_size) s: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::BuiltinRequiresExtension {
            builtin: Builtin::SubgroupSize,
            extension: "subgroups",
        },
    );

    // Extension built-ins are rejected inside (even unused) struct declarations
    // during the module-wide structure pass.
    let error = validate_err("struct S { @builtin(clip_distances) d: array<f32, 8> }");
    assert_kind(
        &error,
        InterfaceErrorKind::BuiltinRequiresExtension {
            builtin: Builtin::ClipDistances,
            extension: "clip_distances",
        },
    );

    let source = "@fragment fn fs(@builtin(nope) x: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }";
    let error = validate_err(source);
    assert_kind(
        &error,
        InterfaceErrorKind::UnknownBuiltin {
            name: "nope".to_string(),
        },
    );
    assert_eq!(error.span.text(source), "@builtin(nope)");

    let error = validate_err(
        "@fragment fn fs(@builtin(position, extra) p: vec4<f32>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::InvalidAttribute { attribute: "builtin" },
    );

    let error = validate_err(
        "@fragment fn fs(@builtin(1) p: vec4<f32>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::InvalidAttribute { attribute: "builtin" },
    );

    let error = validate_err(
        "@fragment fn fs(@builtin() p: vec4<f32>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::InvalidAttribute { attribute: "builtin" },
    );
}

#[test]
fn enabled_extension_builtins_are_accepted() {
    // primitive_index.
    let source = r#"
enable primitive_index;
@fragment fn fs(@builtin(primitive_index) p: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#;
    let interface = validate_ok(source);
    let fs = interface
        .entry_point("fs", ShaderStage::Fragment)
        .expect("fragment entry point");
    assert_eq!(fs.inputs.len(), 1);
    assert_eq!(fs.inputs[0].builtin, Some(Builtin::PrimitiveIndex));
    assert_eq!(fs.inputs[0].ty, StageIoType::Scalar(Scalar::U32));

    // Hyphenated alias spelling of the extension name is accepted.
    let source = r#"
enable primitive-index;
@fragment fn fs(@builtin(primitive_index) p: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#;
    validate_ok(source);

    // clip_distances: vertex output of type array<f32, N>.
    let source = r#"
enable clip_distances;
struct VsOut {
    @builtin(position) position: vec4<f32>,
    @builtin(clip_distances) clip: array<f32, 8>,
}
@vertex fn vs() -> VsOut { var out: VsOut; return out; }
"#;
    let interface = validate_ok(source);
    let vs = interface
        .entry_point("vs", ShaderStage::Vertex)
        .expect("vertex entry point");
    let clip = vs
        .output_builtin(Builtin::ClipDistances)
        .expect("clip_distances output");
    assert_eq!(
        clip.ty,
        StageIoType::Array {
            element: Scalar::F32,
            count: 8
        }
    );
    assert_eq!(clip.ty.scalar(), Scalar::F32);
    assert_eq!(clip.ty.component_count(), 1);
    assert_eq!(clip.ty.describe(), "array<f32, 8>");
    assert!(clip.ty.is_float());
    assert!(clip.ty.is_numeric());
    assert!(!clip.ty.is_integer());

    // The clip length may be a const expression, through an alias.
    let source = r#"
enable clip_distances;
const N: u32 = 4u;
alias ClipArray = array<f32, N>;
struct VsOut {
    @builtin(position) position: vec4<f32>,
    @builtin(clip_distances) clip: ClipArray,
}
@vertex fn vs() -> VsOut { var out: VsOut; return out; }
"#;
    let interface = validate_ok(source);
    let vs = interface
        .entry_point("vs", ShaderStage::Vertex)
        .expect("vertex entry point");
    assert_eq!(
        vs.output_builtin(Builtin::ClipDistances).unwrap().ty,
        StageIoType::Array {
            element: Scalar::F32,
            count: 4
        }
    );

    // linear_indexing builtins.
    let source = r#"
enable linear_indexing;
@compute @workgroup_size(1) fn cs(
    @builtin(global_invocation_index) gi: u32,
    @builtin(workgroup_index) wi: u32,
) {}
"#;
    let interface = validate_ok(source);
    let cs = interface
        .entry_point("cs", ShaderStage::Compute)
        .expect("compute entry point");
    assert_eq!(cs.inputs.len(), 2);
    assert_eq!(cs.inputs[0].builtin, Some(Builtin::GlobalInvocationIndex));
    assert_eq!(cs.inputs[1].builtin, Some(Builtin::WorkgroupIndex));
    assert_eq!(cs.inputs[0].ty, StageIoType::Scalar(Scalar::U32));
    assert_eq!(cs.inputs[1].ty, StageIoType::Scalar(Scalar::U32));

    // subgroups builtins (compute inputs and the fragment subgroup_size input).
    let source = r#"
enable subgroups;
@compute @workgroup_size(1) fn cs(
    @builtin(subgroup_invocation_id) id: u32,
    @builtin(subgroup_size) size: u32,
    @builtin(subgroup_id) sid: u32,
    @builtin(num_subgroups) n: u32,
) {}
@fragment fn fs(@builtin(subgroup_size) s: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#;
    let interface = validate_ok(source);
    let cs = interface
        .entry_point("cs", ShaderStage::Compute)
        .expect("compute entry point");
    assert_eq!(cs.inputs.len(), 4);
    assert_eq!(cs.inputs[0].builtin, Some(Builtin::SubgroupInvocationId));
    assert_eq!(cs.inputs[1].builtin, Some(Builtin::SubgroupSize));
    assert_eq!(cs.inputs[2].builtin, Some(Builtin::SubgroupId));
    assert_eq!(cs.inputs[3].builtin, Some(Builtin::NumSubgroups));
    let fs = interface
        .entry_point("fs", ShaderStage::Fragment)
        .expect("fragment entry point");
    assert_eq!(fs.inputs[0].builtin, Some(Builtin::SubgroupSize));

    // `enable f16;` / `enable dual_source_blending;` are recognised extensions
    // but do not gate scalar types or @blend_src in this layer.
    validate_ok(
        "enable f16;\n@fragment fn fs(@location(0) x: f16) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
}

#[test]
fn enabled_clip_distances_requires_fixed_f32_array() {
    let wrong = [
        "array<f32>",
        "array<i32, 8>",
        "array<f32, 0>",
        "f32",
    ];
    for declared in wrong {
        let mut source = String::new();
        source.push_str("enable clip_distances;\n");
        source.push_str("struct VsOut { @builtin(position) p: vec4<f32>, @builtin(clip_distances) c: ");
        source.push_str(declared);
        source.push_str(" }\n@vertex fn vs() -> VsOut { var out: VsOut; return out; }");
        let error = validate_err(source.as_str());
        assert_kind(&error, InterfaceErrorKind::InvalidClipDistancesType);
        assert_message_contains(&error, "array<f32, N>");
    }

    // The stage/direction table is checked before the declared type: a
    // compute input is not a valid clip_distances use even when enabled.
    let error = validate_err(
        "enable clip_distances;\n@compute @workgroup_size(1) fn cs(@builtin(clip_distances) c: array<f32, 8>) {}",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::BuiltinNotAvailable {
            builtin: Builtin::ClipDistances,
            stage: ShaderStage::Compute,
            direction: IoDirection::Input,
        },
    );

    // `@invariant` is only valid on `@builtin(position)`.
    let error = validate_err(
        "enable clip_distances;\nstruct VsOut { @builtin(position) p: vec4<f32>, @builtin(clip_distances) @invariant c: array<f32, 8> }\n@vertex fn vs() -> VsOut { var out: VsOut; return out; }",
    );
    assert_kind(&error, InterfaceErrorKind::InvariantNotAllowed);
}

#[test]
fn builtin_table_helper_methods() {
    assert_eq!(Builtin::Position.as_str(), "position");
    assert_eq!(Builtin::SampleMask.as_str(), "sample_mask");
    assert_eq!(Builtin::from_name("vertex_index"), Some(Builtin::VertexIndex));
    assert_eq!(Builtin::from_name("sample_mask"), Some(Builtin::SampleMask));
    assert_eq!(Builtin::from_name("position"), Some(Builtin::Position));
    assert_eq!(Builtin::from_name("nope"), None);

    assert!(Builtin::Position.allowed_in(ShaderStage::Vertex, IoDirection::Output));
    assert!(Builtin::Position.allowed_in(ShaderStage::Fragment, IoDirection::Input));
    assert!(!Builtin::Position.allowed_in(ShaderStage::Vertex, IoDirection::Input));
    assert!(!Builtin::Position.allowed_in(ShaderStage::Fragment, IoDirection::Output));
    assert!(Builtin::SampleMask.allowed_in(ShaderStage::Fragment, IoDirection::Input));
    assert!(Builtin::SampleMask.allowed_in(ShaderStage::Fragment, IoDirection::Output));
    assert!(Builtin::GlobalInvocationId.allowed_in(ShaderStage::Compute, IoDirection::Input));
    assert!(!Builtin::GlobalInvocationId.allowed_in(ShaderStage::Vertex, IoDirection::Input));

    assert!(Builtin::VertexIndex.is_core());
    assert!(!Builtin::PrimitiveIndex.is_core());
    assert!(!Builtin::ClipDistances.is_core());
    assert!(!Builtin::SubgroupSize.is_core());
    assert_eq!(
        Builtin::PrimitiveIndex.required_extension(),
        Some("primitive_index")
    );
    assert_eq!(Builtin::ClipDistances.required_extension(), Some("clip_distances"));
    assert_eq!(
        Builtin::GlobalInvocationIndex.required_extension(),
        Some("linear_indexing")
    );
    assert_eq!(Builtin::SubgroupInvocationId.required_extension(), Some("subgroups"));
    assert_eq!(Builtin::Position.required_extension(), None);

    assert_eq!(Builtin::ClipDistances.ty(), None);
    assert_eq!(
        Builtin::Position.ty(),
        Some(StageIoType::Vector {
            size: 4,
            scalar: Scalar::F32
        })
    );
    assert_eq!(
        Builtin::FrontFacing.ty(),
        Some(StageIoType::Scalar(Scalar::Bool))
    );
    assert_eq!(
        Builtin::FragDepth.ty(),
        Some(StageIoType::Scalar(Scalar::F32))
    );
    assert_eq!(
        Builtin::LocalInvocationId.ty(),
        Some(StageIoType::Vector {
            size: 3,
            scalar: Scalar::U32
        })
    );
    assert_eq!(
        Builtin::NumWorkgroups.ty(),
        Some(StageIoType::Vector {
            size: 3,
            scalar: Scalar::U32
        })
    );

    assert_eq!(
        StageIoType::Vector {
            size: 3,
            scalar: Scalar::U32
        }
        .describe(),
        "vec3<u32>"
    );
    assert_eq!(StageIoType::Scalar(Scalar::F32).describe(), "f32");
    assert_eq!(StageIoType::Scalar(Scalar::F32).component_count(), 1);
    assert_eq!(
        StageIoType::Vector {
            size: 4,
            scalar: Scalar::I32
        }
        .component_count(),
        4
    );
    assert!(!StageIoType::Scalar(Scalar::Bool).is_numeric());
    assert!(StageIoType::Scalar(Scalar::F32).is_float());
    assert!(!StageIoType::Scalar(Scalar::F32).is_integer());
    assert!(
        StageIoType::Vector {
            size: 2,
            scalar: Scalar::U32
        }
        .is_integer()
    );

    assert_eq!(
        InterpolationType::from_name("flat"),
        Some(InterpolationType::Flat)
    );
    assert_eq!(
        InterpolationSampling::from_name("either"),
        Some(InterpolationSampling::Either)
    );
    assert_eq!(InterpolationType::Flat.as_str(), "flat");
    assert_eq!(InterpolationSampling::Centroid.as_str(), "centroid");
    let default_interp = Interpolation::perspective_center();
    assert_eq!(default_interp.kind, InterpolationType::Perspective);
    assert_eq!(default_interp.sampling, InterpolationSampling::Center);
    assert_eq!(IoDirection::Input.as_str(), "input");
    assert_eq!(IoDirection::Output.as_str(), "output");
    assert_eq!(ResourceClass::UniformBuffer.as_str(), "uniform buffer");
}

// ===========================================================================
// 5. Compute and workgroup size
// ===========================================================================

#[test]
fn compute_entry_point_rules() {
    let error = validate_err("@compute fn cs() {}");
    assert_kind(&error, InterfaceErrorKind::MissingWorkgroupSize);

    let source = "@compute @workgroup_size(1) fn cs() -> f32 { return 1.0; }";
    let error = validate_err(source);
    assert_kind(&error, InterfaceErrorKind::ComputeMustNotReturn);
    assert_eq!(error.span.text(source), "f32");

    let source = "@compute @workgroup_size(1) fn cs(@location(0) x: f32) {}";
    let error = validate_err(source);
    assert_kind(&error, InterfaceErrorKind::ComputeUserDefinedIo);
    assert_eq!(error.span.text(source), "@location(0)");

    let error = validate_err(
        r#"
struct In { @location(0) x: f32 }
@compute @workgroup_size(1) fn cs(i: In) {}
"#,
    );
    assert_kind(&error, InterfaceErrorKind::ComputeUserDefinedIo);

    let error = validate_err(
        "@compute @workgroup_size(1) fn cs(@builtin(vertex_index) i: u32) {}",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::BuiltinNotAvailable {
            builtin: Builtin::VertexIndex,
            stage: ShaderStage::Compute,
            direction: IoDirection::Input,
        },
    );

    // @workgroup_size is checked before the return type: a compute entry point
    // with a return type but no @workgroup_size reports the missing attribute.
    let error = validate_err("@compute fn cs() -> f32 { return 1.0; }");
    assert_kind(&error, InterfaceErrorKind::MissingWorkgroupSize);

    // A compute entry point with no inputs and no return type is minimal-valid.
    let interface = validate_ok("@compute @workgroup_size(1) fn cs() {}");
    assert_eq!(interface.entry_points[0].workgroup_size, Some([1, 1, 1]));
    assert!(interface.entry_points[0].inputs.is_empty());
    assert!(interface.entry_points[0].outputs.is_empty());
}

#[test]
fn workgroup_size_constant_expressions() {
    let source = r#"
const WIDTH: u32 = 8u;
override HEIGHT: u32 = 4u;
@compute @workgroup_size(WIDTH, HEIGHT, 1) fn cs_const() {}
@compute @workgroup_size(1 << 4) fn cs_shift() {}
@compute @workgroup_size((2 + 2) * 2, 8 / 2, 9 % 4) fn cs_arith() {}
@compute @workgroup_size(3u, 5u) fn cs_two() {}
@compute @workgroup_size(8i) fn cs_signed() {}
@compute @workgroup_size(8i, 8) fn cs_mixed_abstract() {}
"#;
    let interface = validate_ok(source);
    let size = |name: &str| interface.entry_point(name, ShaderStage::Compute).unwrap().workgroup_size;
    assert_eq!(size("cs_const"), Some([8, 4, 1]));
    assert_eq!(size("cs_shift"), Some([16, 1, 1]));
    assert_eq!(size("cs_arith"), Some([8, 4, 1]));
    assert_eq!(size("cs_two"), Some([3, 5, 1]));
    assert_eq!(size("cs_signed"), Some([8, 1, 1]));
    assert_eq!(size("cs_mixed_abstract"), Some([8, 8, 1]));

    // An override with a default initializer is evaluated using that default.
    let interface = validate_ok(
        r#"
override BLOCK: u32 = 12u;
@compute @workgroup_size(BLOCK) fn cs() {}
"#,
    );
    assert_eq!(interface.entry_points[0].workgroup_size, Some([12, 1, 1]));

    // @subgroup_size is outside this layer's scope and ignored.
    let error = validate_err("@compute @subgroup_size(32) fn cs() {}");
    assert_kind(&error, InterfaceErrorKind::MissingWorkgroupSize);
}

#[test]
fn workgroup_size_attribute_arity_and_duplicates() {
    let error = validate_err("@compute @workgroup_size() fn cs() {}");
    assert_kind(&error, InterfaceErrorKind::InvalidWorkgroupSize);
    assert_message_contains(&error, "one, two or three arguments");

    let source = "@compute @workgroup_size(1, 2, 3, 4) fn cs() {}";
    let error = validate_err(source);
    assert_kind(&error, InterfaceErrorKind::InvalidWorkgroupSize);

    let source = "@compute @workgroup_size(1) @workgroup_size(2) fn cs() {}";
    let error = validate_err(source);
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateAttribute {
            attribute: "workgroup_size",
        },
    );
    assert_eq!(error.span.text(source), "@workgroup_size(2)");
}

#[test]
fn workgroup_size_value_errors() {
    let cases = [
        "@compute @workgroup_size(0) fn cs() {}",
        "@compute @workgroup_size(8, -1) fn cs() {}",
        "@compute @workgroup_size(0u) fn cs() {}",
    ];
    for source in cases {
        let error = validate_err(source);
        assert_kind(&error, InterfaceErrorKind::WorkgroupSizeNotPositive);
    }

    let cases = [
        "@compute @workgroup_size(8.0) fn cs() {}",
        "@compute @workgroup_size(true) fn cs() {}",
        "@compute @workgroup_size(UNKNOWN) fn cs() {}",
        "@compute @workgroup_size(1 / 0) fn cs() {}",
        "@compute @workgroup_size(1u << 40u) fn cs() {}",
    ];
    for source in cases {
        let error = validate_err(source);
        assert_kind(&error, InterfaceErrorKind::InvalidWorkgroupSize);
    }

    let error = validate_err(
        "override WIDTH: u32;\n@compute @workgroup_size(WIDTH) fn cs() {}",
    );
    assert_kind(&error, InterfaceErrorKind::InvalidWorkgroupSize);
    assert_message_contains(&error, "override without a default initializer");

    let error = validate_err(
        "const BAD: i32 = 1 / 0;\n@compute @workgroup_size(BAD) fn cs() {}",
    );
    assert_kind(&error, InterfaceErrorKind::InvalidWorkgroupSize);

    let error = validate_err("@compute @workgroup_size(8i, 8u) fn cs() {}");
    assert_kind(&error, InterfaceErrorKind::WorkgroupSizeTypeMismatch);
    assert_message_contains(&error, "all must be i32 or all u32");

    let error = validate_err("@compute @workgroup_size(8u, 8i) fn cs() {}");
    assert_kind(&error, InterfaceErrorKind::WorkgroupSizeTypeMismatch);

    // Mixed concrete types through const declarations are also rejected.
    let error = validate_err(
        r#"
const A: i32 = 8;
const B: u32 = 8u;
@compute @workgroup_size(A, B) fn cs() {}
"#,
    );
    assert_kind(&error, InterfaceErrorKind::WorkgroupSizeTypeMismatch);

    // A huge abstract value is rejected rather than wrapping.
    let error = validate_err("@compute @workgroup_size(4294967296) fn cs() {}");
    assert!(matches!(
        error.kind,
        InterfaceErrorKind::WorkgroupSizeTooLarge { .. }
            | InterfaceErrorKind::InvalidWorkgroupSize
    ));
}

#[test]
fn workgroup_size_limits_default_and_custom() {
    // Default limits: 256 x 256 x 64 and 256 total invocations.
    validate_ok("@compute @workgroup_size(16, 16, 1) fn cs() {}");
    validate_ok("@compute @workgroup_size(256) fn cs() {}");
    validate_ok("@compute @workgroup_size(64, 4, 1) fn cs() {}");

    let error = validate_err("@compute @workgroup_size(257) fn cs() {}");
    assert_kind(
        &error,
        InterfaceErrorKind::WorkgroupSizeTooLarge {
            dimension: 0,
            given: 257,
            limit: 256,
        },
    );
    assert_message_contains(&error, "max_compute_workgroup_size_x");

    let error = validate_err("@compute @workgroup_size(8, 257, 1) fn cs() {}");
    assert_kind(
        &error,
        InterfaceErrorKind::WorkgroupSizeTooLarge {
            dimension: 1,
            given: 257,
            limit: 256,
        },
    );
    assert_message_contains(&error, "max_compute_workgroup_size_y");

    let error = validate_err("@compute @workgroup_size(8, 8, 65) fn cs() {}");
    assert_kind(
        &error,
        InterfaceErrorKind::WorkgroupSizeTooLarge {
            dimension: 2,
            given: 65,
            limit: 64,
        },
    );
    assert_message_contains(&error, "max_compute_workgroup_size_z");

    // Per-dimension checks pass; the total invocations limit is checked last.
    let error = validate_err("@compute @workgroup_size(17, 16, 1) fn cs() {}");
    assert_kind(
        &error,
        InterfaceErrorKind::WorkgroupInvocationsTooLarge {
            given: 272,
            limit: 256,
        },
    );
    assert_message_contains(&error, "max_compute_invocations_per_workgroup");

    // Per-dimension limits are checked before the total.
    let error = validate_err("@compute @workgroup_size(257, 16, 1) fn cs() {}");
    assert_kind(
        &error,
        InterfaceErrorKind::WorkgroupSizeTooLarge {
            dimension: 0,
            given: 257,
            limit: 256,
        },
    );

    // Equality at both limits is allowed.
    let mut limits = Limits::defaults();
    limits.max_compute_workgroup_size_x = 4;
    limits.max_compute_workgroup_size_y = 8;
    limits.max_compute_workgroup_size_z = 4;
    limits.max_compute_invocations_per_workgroup = 32;
    let ctx = InterfaceValidationContext::new(limits.clone());
    validate_with("@compute @workgroup_size(4, 8, 1) fn cs() {}", &ctx).expect("equality allowed");
    validate_with("@compute @workgroup_size(4, 4, 2) fn cs() {}", &ctx).expect("total equality allowed");

    let error = validate_with("@compute @workgroup_size(4, 4, 3) fn cs() {}", &ctx).unwrap_err();
    assert_kind(
        &error,
        InterfaceErrorKind::WorkgroupInvocationsTooLarge {
            given: 48,
            limit: 32,
        },
    );

    let error = validate_with("@compute @workgroup_size(5, 1, 1) fn cs() {}", &ctx).unwrap_err();
    assert_kind(
        &error,
        InterfaceErrorKind::WorkgroupSizeTooLarge {
            dimension: 0,
            given: 5,
            limit: 4,
        },
    );

    let error = validate_with("@compute @workgroup_size(1, 1, 5) fn cs() {}", &ctx).unwrap_err();
    assert_kind(
        &error,
        InterfaceErrorKind::WorkgroupSizeTooLarge {
            dimension: 2,
            given: 5,
            limit: 4,
        },
    );

    // Downlevel WebGL2 limits set every compute dimension limit to zero.
    let webgl2 = Limits::downlevel_webgl2_defaults();
    let error = validate_with(
        "@compute @workgroup_size(1) fn cs() {}",
        &InterfaceValidationContext::new(webgl2),
    )
    .unwrap_err();
    assert_kind(
        &error,
        InterfaceErrorKind::WorkgroupSizeTooLarge {
            dimension: 0,
            given: 1,
            limit: 0,
        },
    );

    // With limit checking disabled, large workgroup sizes are accepted as long
    // as they are positive and representable.
    let ctx = InterfaceValidationContext::without_limit_checks(Limits::defaults());
    validate_with("@compute @workgroup_size(1024, 1024, 64) fn cs() {}", &ctx)
        .expect("limits disabled");
    let error = validate_with("@compute @workgroup_size(0) fn cs() {}", &ctx).unwrap_err();
    assert_kind(&error, InterfaceErrorKind::WorkgroupSizeNotPositive);
}

#[test]
fn workgroup_size_total_saturates_without_overflow() {
    let mut limits = Limits::defaults();
    limits.max_compute_workgroup_size_x = u32::MAX;
    limits.max_compute_workgroup_size_y = u32::MAX;
    limits.max_compute_workgroup_size_z = u32::MAX;
    limits.max_compute_invocations_per_workgroup = u32::MAX;
    let ctx = InterfaceValidationContext::new(limits);

    // Every dimension is within its limit, but the product does not fit in
    // u64: it saturates to u64::MAX and is reported as too large instead of
    // wrapping around.
    let error = validate_with(
        "@compute @workgroup_size(4294967295, 4294967295, 4294967295) fn cs() {}",
        &ctx,
    )
    .unwrap_err();
    assert_kind(
        &error,
        InterfaceErrorKind::WorkgroupInvocationsTooLarge {
            given: u64::MAX,
            limit: u32::MAX,
        },
    );

    // A product that fits exactly in u32 is accepted; one above u32::MAX is
    // compared exactly (65536 * 65536 = 4294967296).
    validate_with(
        "@compute @workgroup_size(65535, 65535, 1) fn cs() {}",
        &ctx,
    )
    .expect("65535 * 65535 fits in u32");
    let error = validate_with(
        "@compute @workgroup_size(65536, 65536, 1) fn cs() {}",
        &ctx,
    )
    .unwrap_err();
    assert_kind(
        &error,
        InterfaceErrorKind::WorkgroupInvocationsTooLarge {
            given: 4294967296,
            limit: u32::MAX,
        },
    );
}

// ===========================================================================
// 6. Location uniqueness, limits and inter-stage counts
// ===========================================================================

#[test]
fn duplicate_locations_in_entry_point_inputs() {
    let source = r#"
@fragment fn fs(@location(0) a: f32, @location(0) b: f32) -> @location(0) vec4<f32> {
    return vec4<f32>(a, b, 0.0, 1.0);
}
"#;
    let error = validate_err(source);
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateLocation {
            direction: Some(IoDirection::Input),
            location: 0,
        },
    );
    assert_eq!(error.span.text(source), "@location(0) b: f32");
    assert_message_contains(&error, "duplicate @location(0)");
    assert_message_contains(&error, "fragment input");
    assert_message_contains(&error, "fs");

    // A struct input and a direct parameter cannot share a location.
    let error = validate_err(
        r#"
struct In { @location(0) a: f32 }
@fragment fn fs(i: In, @location(0) b: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateLocation {
            direction: Some(IoDirection::Input),
            location: 0,
        },
    );

    let error = validate_err(
        r#"
struct In { @location(0) a: f32 }
@vertex fn vs(i: In, @location(0) b: f32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateLocation {
            direction: Some(IoDirection::Input),
            location: 0,
        },
    );

    // Distinct locations are fine, and inputs vs outputs are separate
    // location namespaces.
    validate_ok(
        r#"
@fragment fn fs(@location(0) a: f32, @location(1) b: f32) -> @location(0) vec4<f32> {
    return vec4<f32>(a, b, 0.0, 1.0);
}
"#,
    );
    validate_ok(
        r#"
struct Out { @builtin(position) p: vec4<f32>, @location(0) color: vec4<f32> }
@vertex fn vs(@location(0) position: vec3<f32>) -> Out {
    return Out(vec4<f32>(0.0), vec4<f32>(0.0));
}
"#,
    );
}

#[test]
fn duplicate_locations_in_unused_structs_are_rejected() {
    let source = "struct A {\n    @location(0) x: f32,\n    @location(0) y: f32,\n}\n";
    let error = validate_err(source);
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateLocation {
            direction: None,
            location: 0,
        },
    );
    assert_eq!(error.span.text(source), "@location(0) y: f32");
    assert_message_contains(&error, "struct `A`");

    // A single location per struct is fine even if never used, as is a plain
    // (non-IO) struct.
    validate_ok("struct A { @location(0) x: f32, @location(1) y: vec4<f32> } struct B { x: f32 }");

    // Duplicate locations in an output struct are caught module-wide.
    let error = validate_err(
        r#"
struct Out {
    @builtin(position) p: vec4<f32>,
    @location(0) a: f32,
    @location(0) b: f32,
}
@vertex fn vs() -> Out { return Out(vec4<f32>(0.0), 0.0, 0.0); }
"#,
    );
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateLocation {
            direction: None,
            location: 0,
        },
    );
}

#[test]
fn location_limit_checks_with_default_limits() {
    // Default limits: max_vertex_attributes = 16,
    // max_inter_stage_shader_variables = 16, max_color_attachments = 8.

    // Vertex output location 16 exceeds max_inter_stage_shader_variables.
    let error = validate_err(
        r#"
struct Out {
    @builtin(position) p: vec4<f32>,
    @location(16) color: vec4<f32>,
}
@vertex fn vs() -> Out { return Out(vec4<f32>(0.0), vec4<f32>(0.0)); }
"#,
    );
    assert_kind(
        &error,
        InterfaceErrorKind::LocationLimitExceeded {
            stage: ShaderStage::Vertex,
            direction: IoDirection::Output,
            location: 16,
            limit: 16,
        },
    );
    assert_message_contains(&error, "max_inter_stage_shader_variables");

    // Location 15 is the last valid vertex output location (count 1 <= 16).
    validate_ok(
        r#"
struct Out {
    @builtin(position) p: vec4<f32>,
    @location(15) color: vec4<f32>,
}
@vertex fn vs() -> Out { return Out(vec4<f32>(0.0), vec4<f32>(0.0)); }
"#,
    );

    // Fragment input location 16 exceeds max_inter_stage_shader_variables.
    let error = validate_err(
        "@fragment fn fs(@location(16) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::LocationLimitExceeded {
            stage: ShaderStage::Fragment,
            direction: IoDirection::Input,
            location: 16,
            limit: 16,
        },
    );
    validate_ok(
        "@fragment fn fs(@location(15) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );

    // Fragment output location 8 exceeds max_color_attachments.
    let error = validate_err(
        "@fragment fn fs() -> @location(8) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::LocationLimitExceeded {
            stage: ShaderStage::Fragment,
            direction: IoDirection::Output,
            location: 8,
            limit: 8,
        },
    );
    assert_message_contains(&error, "max_color_attachments");
    validate_ok(
        "@fragment fn fs() -> @location(7) vec4<f32> { return vec4<f32>(0.0); }",
    );

    // Vertex input location 16 exceeds max_vertex_attributes.
    let error = validate_err(
        "@vertex fn vs(@location(16) x: f32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::LocationLimitExceeded {
            stage: ShaderStage::Vertex,
            direction: IoDirection::Input,
            location: 16,
            limit: 16,
        },
    );
    assert_message_contains(&error, "max_vertex_attributes");
    validate_ok(
        "@vertex fn vs(@location(15) x: f32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    );
}

#[test]
fn location_limit_checks_with_custom_limits_and_counts() {
    let mut limits = Limits::defaults();
    limits.max_inter_stage_shader_variables = 2;
    limits.max_color_attachments = 1;
    limits.max_vertex_attributes = 2;
    let ctx = InterfaceValidationContext::new(limits);

    // The user-defined variable count is checked first: three vertex outputs
    // exceed the limit of two even though location 2 is also out of range.
    let source = r#"
struct Out {
    @builtin(position) p: vec4<f32>,
    @location(0) a: f32,
    @location(1) b: f32,
    @location(2) c: f32,
}
@vertex fn vs() -> Out { return Out(vec4<f32>(0.0), 0.0, 0.0, 0.0); }
"#;
    let error = validate_err_with(source, &ctx);
    assert_kind(
        &error,
        InterfaceErrorKind::TooManyInterStageVariables {
            stage: ShaderStage::Vertex,
            direction: IoDirection::Output,
            given: 3,
            limit: 2,
        },
    );
    assert_message_contains(&error, "3 user-defined vertex outputs");
    assert_message_contains(&error, "limit 2");

    // With the right count, an out-of-range location is reported.
    let error = validate_err_with(
        r#"
struct Out {
    @builtin(position) p: vec4<f32>,
    @location(0) a: f32,
    @location(5) b: f32,
}
@vertex fn vs() -> Out { return Out(vec4<f32>(0.0), 0.0, 0.0); }
"#,
        &ctx,
    );
    assert_kind(
        &error,
        InterfaceErrorKind::LocationLimitExceeded {
            stage: ShaderStage::Vertex,
            direction: IoDirection::Output,
            location: 5,
            limit: 2,
        },
    );

    // Two vertex outputs fit exactly; builtins are not counted.
    validate_with(
        r#"
struct Out {
    @builtin(position) p: vec4<f32>,
    @location(0) a: f32,
    @location(1) b: f32,
}
@vertex fn vs() -> Out { return Out(vec4<f32>(0.0), 0.0, 0.0); }
"#,
        &ctx,
    )
    .expect("two user-defined outputs fit");

    // Fragment inputs: count first, then per-location bounds.
    let source = r#"
@fragment fn fs(
    @location(0) a: f32,
    @location(1) b: f32,
    @location(2) c: f32,
) -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}
"#;
    let error = validate_err_with(source, &ctx);
    assert_kind(
        &error,
        InterfaceErrorKind::TooManyInterStageVariables {
            stage: ShaderStage::Fragment,
            direction: IoDirection::Input,
            given: 3,
            limit: 2,
        },
    );

    let error = validate_err_with(
        "@fragment fn fs(@location(0) a: f32, @location(5) b: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        &ctx,
    );
    assert_kind(
        &error,
        InterfaceErrorKind::LocationLimitExceeded {
            stage: ShaderStage::Fragment,
            direction: IoDirection::Input,
            location: 5,
            limit: 2,
        },
    );

    validate_with(
        "@fragment fn fs(@location(0) a: f32, @location(1) b: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        &ctx,
    )
    .expect("two fragment inputs fit");

    // Fragment output and vertex input limits use their own device fields.
    let error = validate_err_with(
        "@fragment fn fs() -> @location(1) vec4<f32> { return vec4<f32>(0.0); }",
        &ctx,
    );
    assert_kind(
        &error,
        InterfaceErrorKind::LocationLimitExceeded {
            stage: ShaderStage::Fragment,
            direction: IoDirection::Output,
            location: 1,
            limit: 1,
        },
    );
    validate_with(
        "@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        &ctx,
    )
    .expect("fragment output location 0 fits");

    let error = validate_err_with(
        "@vertex fn vs(@location(2) x: f32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
        &ctx,
    );
    assert_kind(
        &error,
        InterfaceErrorKind::LocationLimitExceeded {
            stage: ShaderStage::Vertex,
            direction: IoDirection::Input,
            location: 2,
            limit: 2,
        },
    );
    validate_with(
        "@vertex fn vs(@location(1) x: f32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
        &ctx,
    )
    .expect("vertex input location 1 fits");

    // Vertex inputs do not count towards max_inter_stage_shader_variables, and
    // neither do fragment outputs.
    validate_with(
        r#"
struct In {
    @location(0) a: f32,
    @location(1) b: f32,
}
@vertex fn vs(i: In) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
"#,
        &ctx,
    )
    .expect("vertex inputs are bounded by max_vertex_attributes, not inter-stage count");
}

#[test]
fn limits_can_be_disabled() {
    let ctx = InterfaceValidationContext::without_limit_checks(Limits::defaults());
    validate_with(
        r#"
struct Out {
    @builtin(position) p: vec4<f32>,
    @location(100) color: vec4<f32>,
}
@vertex fn vs(@location(200) pos: vec3<f32>) -> Out { return Out(vec4<f32>(0.0), vec4<f32>(0.0)); }
@fragment fn fs(@location(300) color: vec4<f32>) -> @location(400) vec4<f32> { return color; }
@group(50) @binding(500) var<uniform> u: vec4<f32>;
@compute @workgroup_size(1024, 1024, 64) fn cs() {}
"#,
        &ctx,
    )
    .expect("limit checks disabled");

    // WGSL rules that are not device limits still apply.
    let error = validate_err_with(
        "@fragment fn fs(@location(0) a: f32, @location(0) b: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        &ctx,
    );
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateLocation {
            direction: Some(IoDirection::Input),
            location: 0,
        },
    );
}

// ===========================================================================
// 7. Interpolation, @invariant and @blend_src
// ===========================================================================

#[test]
fn floating_point_interpolation_defaults_and_explicit_forms() {
    let source = r#"
@vertex fn vs_default() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@fragment fn fs_default(@location(0) a: vec4<f32>) -> @location(0) vec4<f32> { return a; }
struct LinearOut {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(linear) color: vec4<f32>,
}
@vertex fn vs_linear() -> LinearOut { return LinearOut(vec4<f32>(0.0), vec4<f32>(0.0)); }
@fragment fn fs_linear(@location(0) @interpolate(linear, centroid) c: vec4<f32>) -> @location(0) vec4<f32> { return c; }
"#;
    let interface = validate_ok(source);
    let vs_linear = interface
        .entry_point("vs_linear", ShaderStage::Vertex)
        .expect("vs_linear");
    assert_eq!(
        vs_linear.outputs[1].interpolation,
        Some(Interpolation {
            kind: InterpolationType::Linear,
            sampling: InterpolationSampling::Center,
        })
    );
    let fs_linear = interface
        .entry_point("fs_linear", ShaderStage::Fragment)
        .expect("fs_linear");
    // The interpolation properties differ, which inter-stage matching reports.
    let error = validate_inter_stage(vs_linear, fs_linear)
        .expect_err("vs_linear linear/center vs fs_linear linear/centroid");
    assert_kind(
        &error,
        InterfaceErrorKind::InterStageInterpolationMismatch {
            location: 0,
            vertex: Some(Interpolation {
                kind: InterpolationType::Linear,
                sampling: InterpolationSampling::Center,
            }),
            fragment: Some(Interpolation {
                kind: InterpolationType::Linear,
                sampling: InterpolationSampling::Centroid,
            }),
        },
    );

    let interface = validate_ok(
        r#"
@fragment fn fs(
    @location(0) center: vec4<f32>,
    @location(1) @interpolate(linear, centroid) centroid: vec4<f32>,
    @location(2) @interpolate(perspective, sample) sampled: vec4<f32>,
    @location(3) @interpolate(flat) flat_default: f32,
    @location(4) @interpolate(flat, either) flat_either: f32,
    @location(5) @interpolate(flat, first) flat_first: f32,
) -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}
"#,
    );
    let fs = &interface.entry_points[0];
    assert_eq!(fs.inputs[0].interpolation, Some(Interpolation::perspective_center()));
    assert_eq!(
        fs.inputs[1].interpolation,
        Some(Interpolation {
            kind: InterpolationType::Linear,
            sampling: InterpolationSampling::Centroid,
        })
    );
    assert_eq!(
        fs.inputs[2].interpolation,
        Some(Interpolation {
            kind: InterpolationType::Perspective,
            sampling: InterpolationSampling::Sample,
        })
    );
    assert_eq!(
        fs.inputs[3].interpolation,
        Some(Interpolation {
            kind: InterpolationType::Flat,
            sampling: InterpolationSampling::First,
        })
    );
    assert_eq!(
        fs.inputs[4].interpolation,
        Some(Interpolation {
            kind: InterpolationType::Flat,
            sampling: InterpolationSampling::Either,
        })
    );
    assert_eq!(
        fs.inputs[5].interpolation,
        Some(Interpolation {
            kind: InterpolationType::Flat,
            sampling: InterpolationSampling::First,
        })
    );
}

#[test]
fn integer_varyings_require_flat_interpolation() {
    let source = r#"
struct Out {
    @builtin(position) p: vec4<f32>,
    @location(0) id: u32,
}
@vertex fn vs() -> Out { return Out(vec4<f32>(0.0), 0u); }
"#;
    let error = validate_err(source);
    assert_kind(&error, InterfaceErrorKind::InterpolationMissing);
    assert_eq!(error.span.text(source), "@location(0) id: u32");
    assert_message_contains(&error, "id");
    assert_message_contains(&error, "flat");

    let error = validate_err(
        "@fragment fn fs(@location(0) id: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(&error, InterfaceErrorKind::InterpolationMissing);

    let error = validate_err(
        r#"
struct Out {
    @builtin(position) p: vec4<f32>,
    @location(0) @interpolate(linear) id: u32,
}
@vertex fn vs() -> Out { return Out(vec4<f32>(0.0), 0u); }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::InvalidInterpolation);
    assert_message_contains(&error, "flat");

    // @interpolate(flat) makes integer varyings valid on both sides.
    let interface = validate_ok(
        r#"
struct Out {
    @builtin(position) p: vec4<f32>,
    @location(0) @interpolate(flat) id: u32,
    @location(1) @interpolate(flat, either) mask: i32,
}
@vertex fn vs() -> Out { return Out(vec4<f32>(0.0), 0u, 1); }
@fragment fn fs(@location(0) @interpolate(flat) id: u32, @location(1) @interpolate(flat, either) mask: i32) -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}
"#,
    );
    let vs = interface
        .entry_point("vs", ShaderStage::Vertex)
        .expect("vs");
    let fs = interface
        .entry_point("fs", ShaderStage::Fragment)
        .expect("fs");
    assert_eq!(validate_inter_stage(vs, fs), Ok(()));

    // Integer fragment outputs do not need interpolation.
    validate_ok("@fragment fn fs() -> @location(0) u32 { return 0u; }");

    // On vertex inputs and fragment outputs @interpolate is not significant;
    // it is parsed but does not impose the integer-flat rule.
    let interface = validate_ok(
        r#"
@vertex fn vs(@location(0) @interpolate(perspective) id: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(0.0);
}
"#,
    );
    assert_eq!(interface.entry_points[0].inputs[0].interpolation, None);

    let interface = validate_ok(
        "@fragment fn fs() -> @location(0) @interpolate(perspective) u32 { return 0u; }",
    );
    assert_eq!(interface.entry_points[0].outputs[0].interpolation, None);
}

#[test]
fn interpolate_attribute_syntax_errors() {
    let cases = [
        "@fragment fn fs(@location(0) @interpolate() x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(0) @interpolate(quadratic) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(0) @interpolate(flat, last) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(0) @interpolate(flat, center) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(0) @interpolate(perspective, either) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(0) @interpolate(linear, first) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(0) @interpolate(flat, first, extra) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        "@fragment fn fs(@location(0) @interpolate(1) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
    ];
    for source in cases {
        let error = validate_err(source);
        assert_kind(
            &error,
            InterfaceErrorKind::InvalidAttribute {
                attribute: "interpolate",
            },
        );
    }

    // On a struct member as well (module-wide structure pass).
    let error = validate_err("struct S { @location(0) @interpolate(flat, center) x: f32 }");
    assert_kind(
        &error,
        InterfaceErrorKind::InvalidAttribute {
            attribute: "interpolate",
        },
    );

    // @interpolate requires @location; it is invalid on builtins and plain
    // members.
    let error = validate_err(
        "@fragment fn fs(@builtin(position) @interpolate(flat) p: vec4<f32>) -> @location(0) vec4<f32> { return p; }",
    );
    assert_kind(&error, InterfaceErrorKind::InterpolateRequiresLocation);

    let error = validate_err("struct S { @interpolate(flat) x: f32 }");
    assert_kind(&error, InterfaceErrorKind::InterpolateRequiresLocation);
}

#[test]
fn invariant_attribute_rules() {
    // @invariant on the vertex position builtin is valid (direct and struct).
    let interface = validate_ok(
        "@vertex fn vs_direct() -> @builtin(position) @invariant vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert!(interface.entry_points[0].outputs[0].invariant);

    let interface = validate_ok(
        r#"
struct Out {
    @builtin(position) @invariant position: vec4<f32>,
    @location(0) color: vec4<f32>,
}
@vertex fn vs() -> Out { return Out(vec4<f32>(0.0), vec4<f32>(0.0)); }
"#,
    );
    assert!(interface.entry_points[0].outputs[0].invariant);
    assert!(!interface.entry_points[0].outputs[1].invariant);

    // The spec allows @invariant only on the position built-in value; it has
    // no effect on the fragment position input, but it is accepted and recorded.
    let interface = validate_ok(
        "@fragment fn fs(@builtin(position) @invariant p: vec4<f32>) -> @location(0) vec4<f32> { return p; }",
    );
    assert!(interface.entry_points[0].inputs[0].invariant);

    // Not allowed on @location or other builtins.
    let error = validate_err(
        "@vertex fn vs() -> @location(0) @invariant vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(&error, InterfaceErrorKind::InvariantNotAllowed);

    let error = validate_err(
        "@vertex fn vs(@builtin(vertex_index) @invariant i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(&error, InterfaceErrorKind::InvariantNotAllowed);

    let error = validate_err(
        "@fragment fn fs() -> @builtin(frag_depth) @invariant f32 { return 0.5; }",
    );
    assert_kind(&error, InterfaceErrorKind::InvariantNotAllowed);

    let error = validate_err(
        r#"
struct S { @invariant x: f32 }
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::InvariantNotAllowed);

    let error = validate_err("struct S { @location(0) @invariant x: f32 }");
    assert_kind(&error, InterfaceErrorKind::InvariantNotAllowed);

    // @invariant takes no arguments.
    let error = validate_err(
        "@vertex fn vs() -> @builtin(position) @invariant(1) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::InvalidAttribute { attribute: "invariant" },
    );
}

#[test]
fn blend_src_dual_source_fragment_outputs() {
    let source = r#"
struct DualOut {
    @location(0) @blend_src(0) source0: vec4<f32>,
    @location(0) @blend_src(1) source1: vec4<f32>,
}
@fragment fn fs_dual() -> DualOut {
    return DualOut(vec4<f32>(1.0), vec4<f32>(0.5));
}
"#;
    let interface = validate_ok(source);
    let fs = &interface.entry_points[0];
    assert_eq!(fs.outputs.len(), 2);
    assert_eq!(fs.outputs[0].location, Some(0));
    assert_eq!(fs.outputs[0].blend_src, Some(0));
    assert_eq!(fs.outputs[1].location, Some(0));
    assert_eq!(fs.outputs[1].blend_src, Some(1));
    assert_eq!(fs.outputs[0].interpolation, None);
    assert_eq!(fs.outputs[0].ty, fs.outputs[1].ty);

    // The dual-source pair can be mixed with builtin outputs; member order
    // does not have to be blend_src(0) then blend_src(1).
    validate_ok(
        r#"
struct DualOut {
    @builtin(frag_depth) depth: f32,
    @location(0) @blend_src(1) source1: vec4<f32>,
    @location(0) @blend_src(0) source0: vec4<f32>,
}
@fragment fn fs() -> DualOut { return DualOut(0.5, vec4<f32>(0.0), vec4<f32>(0.0)); }
"#,
    );

    // Any @blend_src member forces the exact dual-source shape.
    let error = validate_err(
        r#"
struct Out {
    @location(0) @blend_src(0) source0: vec4<f32>,
}
@fragment fn fs() -> Out { return Out(vec4<f32>(0.0)); }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::DualSourceBlendingMismatch);
    assert_message_contains(&error, "dual-source");

    let error = validate_err(
        r#"
struct Out {
    @location(0) @blend_src(0) source0: vec4<f32>,
    @location(1) @blend_src(1) source1: vec4<f32>,
}
@fragment fn fs() -> Out { return Out(vec4<f32>(0.0), vec4<f32>(0.0)); }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::DualSourceBlendingMismatch);

    let error = validate_err(
        r#"
struct Out {
    @location(0) @blend_src(0) source0: vec4<f32>,
    @location(0) @blend_src(1) source1: vec4<u32>,
}
@fragment fn fs() -> Out { return Out(vec4<f32>(0.0), vec4<u32>(0u)); }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::DualSourceBlendingMismatch);

    let error = validate_err(
        r#"
struct Out {
    @location(0) @blend_src(0) source0: vec4<f32>,
    @location(0) @blend_src(1) source1: vec4<f32>,
    @location(1) extra: vec4<f32>,
}
@fragment fn fs() -> Out { return Out(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)); }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::DualSourceBlendingMismatch);

    let error = validate_err(
        r#"
struct Out {
    @location(0) @blend_src(0) source0: vec4<f32>,
    @location(0) source1: vec4<f32>,
}
@fragment fn fs() -> Out { return Out(vec4<f32>(0.0), vec4<f32>(0.0)); }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::DualSourceBlendingMismatch);
}

#[test]
fn blend_src_attribute_placement_and_values() {
    // Values must be the constant 0 or 1.
    for bad in ["2", "-1", "true", "NOPE", "1.0"] {
        let source = format!(
            "struct Out {{ @location(0) @blend_src({bad}) source0: vec4<f32> }}"
        );
        let error = validate_err(&source);
        assert_kind(
            &error,
            InterfaceErrorKind::InvalidAttribute { attribute: "blend_src" },
        );
    }

    // @blend_src is only allowed on a fragment output struct member with
    // @location.
    let error = validate_err(
        "@fragment fn fs() -> @location(0) @blend_src(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(&error, InterfaceErrorKind::BlendSrcNotAllowed);

    let error = validate_err("struct S { @blend_src(0) x: f32 }");
    assert_kind(&error, InterfaceErrorKind::BlendSrcNotAllowed);

    let error = validate_err(
        r#"
struct Out {
    @location(0) @blend_src(0) source0: vec4<f32>,
    @location(0) @blend_src(1) source1: vec4<f32>,
}
@vertex fn vs() -> Out { return Out(vec4<f32>(0.0), vec4<f32>(0.0)); }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::BlendSrcNotAllowed);

    let error = validate_err(
        r#"
struct In {
    @location(0) @blend_src(0) source0: vec4<f32>,
    @location(0) @blend_src(1) source1: vec4<f32>,
}
@fragment fn fs(i: In) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
    assert_kind(&error, InterfaceErrorKind::BlendSrcNotAllowed);

    let error = validate_err(
        "@fragment fn fs() -> @location(0) @blend_src(0) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_kind(&error, InterfaceErrorKind::BlendSrcNotAllowed);
}

// ===========================================================================
// 8. Inter-stage matching
// ===========================================================================

#[test]
fn inter_stage_matching_success() {
    let source = r#"
struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) @interpolate(flat) id: u32,
    @location(2) @interpolate(linear, centroid) uv: vec2<f32>,
    @location(3) extra: vec4<f32>,
}
@vertex fn vs() -> VertexOut {
    return VertexOut(vec4<f32>(0.0), vec4<f32>(0.0), 0u, vec2<f32>(0.0), vec4<f32>(0.0));
}
@fragment fn fs(
    @location(0) color: vec4<f32>,
    @location(1) @interpolate(flat) id: u32,
    @location(2) @interpolate(linear, centroid) uv: vec2<f32>,
) -> @location(0) vec4<f32> {
    return color;
}
"#;
    let interface = validate_ok(source);
    let vs = interface
        .entry_point("vs", ShaderStage::Vertex)
        .expect("vs");
    let fs = interface
        .entry_point("fs", ShaderStage::Fragment)
        .expect("fs");
    assert_eq!(validate_inter_stage(vs, fs), Ok(()));
    assert_eq!(interface.validate_vertex_fragment("vs", "fs"), Ok(()));

    // Builtins need no location match: fragment inputs may use position and
    // front_facing while the vertex shader only returns position.
    let interface = validate_ok(
        r#"
@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@fragment fn fs(
    @builtin(position) p: vec4<f32>,
    @builtin(front_facing) front: bool,
    @builtin(sample_index) sample: u32,
) -> @location(0) vec4<f32> {
    return p;
}
"#,
    );
    assert_eq!(interface.validate_vertex_fragment("vs", "fs"), Ok(()));
}

#[test]
fn inter_stage_missing_vertex_output() {
    let source = r#"
struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
}
@vertex fn vs() -> VertexOut { return VertexOut(vec4<f32>(0.0), vec4<f32>(0.0)); }
@fragment fn fs(
    @location(0) color: vec4<f32>,
    @location(2) extra: f32,
) -> @location(0) vec4<f32> {
    return color;
}
"#;
    let interface = validate_ok(source);
    let vs = interface.entry_point("vs", ShaderStage::Vertex).unwrap();
    let fs = interface.entry_point("fs", ShaderStage::Fragment).unwrap();
    let error = validate_inter_stage(vs, fs).expect_err("location 2 is not provided");
    assert_kind(
        &error,
        InterfaceErrorKind::MissingVertexOutput {
            location: 2,
            name: "extra".to_string(),
        },
    );
    assert_eq!(error.span.text(source), "@location(2) extra: f32");
    assert_message_contains(&error, "@location(2)");
    assert_message_contains(&error, "not provided");

    // The convenience lookup reports an unknown entry point at the module span.
    let error = interface
        .validate_vertex_fragment("missing_vs", "fs")
        .expect_err("missing vertex");
    assert_kind(
        &error,
        InterfaceErrorKind::UnknownEntryPoint {
            name: "missing_vs".to_string(),
            stage: ShaderStage::Vertex,
        },
    );
    assert_eq!(error.span, interface.span);

    let error = interface
        .validate_vertex_fragment("vs", "missing_fs")
        .expect_err("missing fragment");
    assert_kind(
        &error,
        InterfaceErrorKind::UnknownEntryPoint {
            name: "missing_fs".to_string(),
            stage: ShaderStage::Fragment,
        },
    );
}

#[test]
fn inter_stage_type_mismatch() {
    // Same interpolation (perspective/center) but different vector size.
    let source = r#"
struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
}
@vertex fn vs() -> VertexOut { return VertexOut(vec4<f32>(0.0), vec4<f32>(0.0)); }
@fragment fn fs(@location(0) color: vec3<f32>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#;
    let interface = validate_ok(source);
    let error = interface
        .validate_vertex_fragment("vs", "fs")
        .expect_err("vec4 vs vec3 mismatch");
    assert_kind(
        &error,
        InterfaceErrorKind::InterStageTypeMismatch {
            location: 0,
            vertex: StageIoType::Vector {
                size: 4,
                scalar: Scalar::F32,
            },
            fragment: StageIoType::Vector {
                size: 3,
                scalar: Scalar::F32,
            },
        },
    );
    assert_message_contains(&error, "vec4<f32>");
    assert_message_contains(&error, "vec3<f32>");

    // Integer vs float scalar with matching flat interpolation: type mismatch,
    // not an interpolation mismatch.
    let source = r#"
struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) id: f32,
}
@vertex fn vs() -> VertexOut { return VertexOut(vec4<f32>(0.0), 0.0); }
@fragment fn fs(@location(0) @interpolate(flat) id: i32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#;
    let interface = validate_ok(source);
    let error = interface
        .validate_vertex_fragment("vs", "fs")
        .expect_err("f32 vs i32 mismatch");
    assert_kind(
        &error,
        InterfaceErrorKind::InterStageTypeMismatch {
            location: 0,
            vertex: StageIoType::Scalar(Scalar::F32),
            fragment: StageIoType::Scalar(Scalar::I32),
        },
    );
}

#[test]
fn inter_stage_interpolation_mismatch() {
    // Vertex output defaults to perspective/center; fragment input asks for
    // linear interpolation.
    let interface = validate_ok(
        r#"
struct Out {
    @builtin(position) p: vec4<f32>,
    @location(0) color: vec4<f32>,
}
@vertex fn vs() -> Out { return Out(vec4<f32>(0.0), vec4<f32>(0.0)); }
@fragment fn fs(@location(0) @interpolate(linear) color: vec4<f32>) -> @location(0) vec4<f32> { return color; }
"#,
    );
    let error = interface
        .validate_vertex_fragment("vs", "fs")
        .expect_err("interpolation mismatch");
    assert_kind(
        &error,
        InterfaceErrorKind::InterStageInterpolationMismatch {
            location: 0,
            vertex: Some(Interpolation::perspective_center()),
            fragment: Some(Interpolation {
                kind: InterpolationType::Linear,
                sampling: InterpolationSampling::Center,
            }),
        },
    );
    assert_message_contains(&error, "interpolation");

    // Sampling mismatch: centroid vs center.
    let interface = validate_ok(
        r#"
struct Out {
    @builtin(position) p: vec4<f32>,
    @location(0) @interpolate(perspective, centroid) color: vec4<f32>,
}
@vertex fn vs() -> Out { return Out(vec4<f32>(0.0), vec4<f32>(0.0)); }
@fragment fn fs(@location(0) color: vec4<f32>) -> @location(0) vec4<f32> { return color; }
"#,
    );
    let error = interface
        .validate_vertex_fragment("vs", "fs")
        .expect_err("sampling mismatch");
    assert_kind(
        &error,
        InterfaceErrorKind::InterStageInterpolationMismatch {
            location: 0,
            vertex: Some(Interpolation {
                kind: InterpolationType::Perspective,
                sampling: InterpolationSampling::Centroid,
            }),
            fragment: Some(Interpolation::perspective_center()),
        },
    );

    // Flat sampling mismatch: either vs first.
    let interface = validate_ok(
        r#"
struct Out {
    @builtin(position) p: vec4<f32>,
    @location(0) @interpolate(flat, either) id: u32,
}
@vertex fn vs() -> Out { return Out(vec4<f32>(0.0), 0u); }
@fragment fn fs(@location(0) @interpolate(flat) id: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
    let error = interface
        .validate_vertex_fragment("vs", "fs")
        .expect_err("flat sampling mismatch");
    assert_kind(
        &error,
        InterfaceErrorKind::InterStageInterpolationMismatch {
            location: 0,
            vertex: Some(Interpolation {
                kind: InterpolationType::Flat,
                sampling: InterpolationSampling::Either,
            }),
            fragment: Some(Interpolation {
                kind: InterpolationType::Flat,
                sampling: InterpolationSampling::First,
            }),
        },
    );
}

#[test]
fn inter_stage_wrong_stages_are_rejected() {
    let interface = validate_ok(
        r#"
@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
@compute @workgroup_size(1) fn cs() {}
"#,
    );
    let vs = interface.entry_point("vs", ShaderStage::Vertex).unwrap();
    let fs = interface.entry_point("fs", ShaderStage::Fragment).unwrap();
    let cs = interface.entry_point("cs", ShaderStage::Compute).unwrap();

    let error = validate_inter_stage(fs, fs).expect_err("fragment passed as vertex");
    assert_kind(
        &error,
        InterfaceErrorKind::WrongStage {
            expected: ShaderStage::Vertex,
            found: ShaderStage::Fragment,
        },
    );

    let error = validate_inter_stage(vs, vs).expect_err("vertex passed as fragment");
    assert_kind(
        &error,
        InterfaceErrorKind::WrongStage {
            expected: ShaderStage::Fragment,
            found: ShaderStage::Vertex,
        },
    );

    let error = validate_inter_stage(cs, fs).expect_err("compute passed as vertex");
    assert_kind(
        &error,
        InterfaceErrorKind::WrongStage {
            expected: ShaderStage::Vertex,
            found: ShaderStage::Compute,
        },
    );
}

// ===========================================================================
// 9. Resource bindings
// ===========================================================================

#[test]
fn resource_bindings_are_extracted_and_classified() {
    let source = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    position: vec4<f32>,
}
struct Particle {
    position: vec4<f32>,
    velocity: vec4<f32>,
}
@group(0) @binding(0) var<uniform> camera: Uniforms;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(1) @binding(0) var albedo: texture_2d<f32>;
@group(1) @binding(1) var albedo_sampler: sampler;
@group(2) @binding(3) var<storage, read_write> counter: atomic<u32>;
@group(2) @binding(4) var texels: binding_array<texture_2d<f32>, 4>;
@group(3) @binding(0) var shadow: texture_depth_2d;
@group(3) @binding(1) var shadow_sampler: sampler_comparison;
@group(3) @binding(2) var storage_image: texture_storage_2d<rgba8unorm, write>;
var<private> scratch: f32;
var<workgroup> shared_values: array<f32, 64>;
const SCALE: f32 = 2.0;
@compute @workgroup_size(1) fn cs() {
    scratch = SCALE;
}
"#;
    let interface = validate_ok(source);
    assert_eq!(interface.bindings.len(), 9);

    let names = [
        "camera",
        "particles",
        "albedo",
        "albedo_sampler",
        "counter",
        "texels",
        "shadow",
        "shadow_sampler",
        "storage_image",
    ];
    let groups = [0u32, 0, 1, 1, 2, 2, 3, 3, 3];
    let bindings = [0u32, 1, 0, 1, 3, 4, 0, 1, 2];
    let classes = [
        ResourceClass::UniformBuffer,
        ResourceClass::StorageBuffer,
        ResourceClass::Texture,
        ResourceClass::Sampler,
        ResourceClass::StorageBuffer,
        ResourceClass::BindingArray,
        ResourceClass::Texture,
        ResourceClass::Sampler,
        ResourceClass::Texture,
    ];
    for i in 0..names.len() {
        assert_eq!(interface.bindings[i].name, names[i], "binding {i} name");
        assert_eq!(interface.bindings[i].group, groups[i], "binding {i} group");
        assert_eq!(interface.bindings[i].binding, bindings[i], "binding {i} index");
        assert_eq!(interface.bindings[i].class, classes[i], "binding {i} class");
    }

    assert_eq!(interface.bindings[0].address_space.as_deref(), Some("uniform"));
    assert_eq!(interface.bindings[0].access_mode, None);
    assert_eq!(interface.bindings[0].ty.as_ref().map(|t| t.name()), Some(Some("Uniforms")));
    assert_eq!(interface.bindings[1].address_space.as_deref(), Some("storage"));
    assert_eq!(interface.bindings[1].access_mode.as_deref(), Some("read"));
    assert_eq!(interface.bindings[2].address_space, None);
    assert_eq!(interface.bindings[4].access_mode.as_deref(), Some("read_write"));
    assert!(interface.bindings[4].ty.is_some());

    assert!(interface.binding(1, 1).is_some());
    assert_eq!(interface.binding(1, 1).unwrap().name, "albedo_sampler");
    assert!(interface.binding(2, 2).is_none());
    assert!(interface.binding(3, 2).is_some());

    // private / workgroup / const declarations are not bindings.
    assert!(interface.binding(0, 0).is_some());
    assert_eq!(interface.bindings[0].name, "camera");
}

#[test]
fn binding_aliases_and_handle_space_are_classified() {
    let interface = validate_ok(
        r#"
alias Tex = texture_2d<f32>;
alias Smp = sampler;
@group(0) @binding(0) var t: Tex;
@group(0) @binding(1) var s: Smp;
@group(0) @binding(2) var<handle> h: texture_2d<f32>;
@group(0) @binding(3) var<handle> raw: f32;
"#,
    );
    assert_eq!(interface.bindings[0].class, ResourceClass::Texture);
    assert_eq!(interface.bindings[1].class, ResourceClass::Sampler);
    assert_eq!(interface.bindings[2].class, ResourceClass::Texture);
    assert_eq!(interface.bindings[3].class, ResourceClass::Other);
    assert_eq!(interface.bindings[2].address_space.as_deref(), Some("handle"));
}

#[test]
fn duplicate_resource_bindings_are_rejected() {
    let source = r#"
@group(0) @binding(0) var<uniform> a: vec4<f32>;
@group(0) @binding(0) var<uniform> b: vec4<f32>;
"#;
    let error = validate_err(source);
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateBinding {
            group: 0,
            binding: 0,
        },
    );
    assert_eq!(error.span.text(source), "@group(0) @binding(0) var<uniform> b: vec4<f32>");
    assert_message_contains(&error, "`a`");
    assert_message_contains(&error, "`b`");
    assert_message_contains(&error, "@group(0) @binding(0)");

    // Same group, different binding; same binding, different group; and
    // different resource classes at the same pair is still a duplicate.
    validate_ok(
        r#"
@group(0) @binding(0) var<uniform> a: vec4<f32>;
@group(0) @binding(1) var<uniform> b: vec4<f32>;
@group(1) @binding(0) var<uniform> c: vec4<f32>;
"#,
    );

    let error = validate_err(
        r#"
@group(0) @binding(0) var<uniform> a: vec4<f32>;
@group(0) @binding(0) var t: texture_2d<f32>;
"#,
    );
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateBinding {
            group: 0,
            binding: 0,
        },
    );
}

#[test]
fn resource_variables_require_both_group_and_binding() {
    let cases: [(&str, &str); 6] = [
        ("@binding(0) var<uniform> u: vec4<f32>;", "group"),
        ("@group(0) var<uniform> u: vec4<f32>;", "binding"),
        ("var<uniform> u: vec4<f32>;", "group"),
        ("var t: texture_2d<f32>;", "group"),
        ("@group(0) var t: texture_2d<f32>;", "binding"),
        ("@binding(0) var s: sampler;", "group"),
    ];
    for (source, missing) in cases {
        let error = validate_err(source);
        assert_kind(
            &error,
            InterfaceErrorKind::MissingResourceBinding {
                name: if source.contains("u:") {
                    "u".to_string()
                } else if source.contains("t:") {
                    "t".to_string()
                } else {
                    "s".to_string()
                },
                attribute: missing,
            },
        );
        assert_message_contains(&error, missing);
    }

    let error = validate_err("@group(0) var<storage> data: array<f32>;");
    assert_kind(
        &error,
        InterfaceErrorKind::MissingResourceBinding {
            name: "data".to_string(),
            attribute: "binding",
        },
    );

    let error = validate_err("@binding(0) var<storage, read_write> data: array<f32>;");
    assert_kind(
        &error,
        InterfaceErrorKind::MissingResourceBinding {
            name: "data".to_string(),
            attribute: "group",
        },
    );
}

#[test]
fn group_and_binding_on_non_resources_are_rejected() {
    let source = "@group(0) @binding(0) var<private> x: f32;";
    let error = validate_err(source);
    assert_kind(&error, InterfaceErrorKind::BindingOnNonResource);
    assert_eq!(error.span.text(source), "@group(0)");
    assert_message_contains(&error, "`x`");

    let error = validate_err("@group(0) var<workgroup> shared_values: array<f32, 4>;");
    assert_kind(&error, InterfaceErrorKind::BindingOnNonResource);

    let error = validate_err("@binding(0) var<private> x: f32;");
    assert_kind(&error, InterfaceErrorKind::BindingOnNonResource);

    // Non-resource module variables without @group / @binding are fine.
    let interface = validate_ok(
        r#"
var<private> x: f32;
var<workgroup> shared_values: array<f32, 4>;
const C: f32 = 1.0;
override O: f32 = 2.0;
fn helper() {}
"#,
    );
    assert!(interface.bindings.is_empty());
}

#[test]
fn group_and_binding_attribute_arguments() {
    // Const identifiers are resolved.
    let interface = validate_ok(
        r#"
const GROUP: u32 = 1u;
const INDEX: i32 = 2;
@group(GROUP) @binding(INDEX) var<uniform> u: vec4<f32>;
"#,
    );
    assert_eq!(interface.bindings[0].group, 1);
    assert_eq!(interface.bindings[0].binding, 2);

    let bad_vars = [
        "@group(-1) @binding(0) var<uniform> u: vec4<f32>;",
        "@group(1.0) @binding(0) var<uniform> u: vec4<f32>;",
        "@group(NOPE) @binding(0) var<uniform> u: vec4<f32>;",
        "@group() @binding(0) var<uniform> u: vec4<f32>;",
        "@group(0, 1) @binding(0) var<uniform> u: vec4<f32>;",
        "@group(0) @binding(-1) var<uniform> u: vec4<f32>;",
        "@group(0) @binding(true) var<uniform> u: vec4<f32>;",
        "@group(0) @binding() var<uniform> u: vec4<f32>;",
    ];
    for source in bad_vars {
        let error = validate_err(source);
        let expected = if source.contains("@group(-1)") {
            "group"
        } else if source.contains("@group(1.0)")
            || source.contains("@group(NOPE)")
            || source.contains("@group()")
            || source.contains("@group(0, 1)")
        {
            "group"
        } else {
            "binding"
        };
        assert_kind(
            &error,
            InterfaceErrorKind::InvalidAttribute {
                attribute: expected,
            },
        );
    }

    let error = validate_err(
        "@group(0) @group(1) @binding(0) var<uniform> u: vec4<f32>;",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateAttribute { attribute: "group" },
    );

    let error = validate_err(
        "@group(0) @binding(0) @binding(1) var<uniform> u: vec4<f32>;",
    );
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateAttribute {
            attribute: "binding",
        },
    );
}

#[test]
fn binding_device_limits() {
    // Default limits: max_bind_groups = 4, max_bindings_per_bind_group = 1000.
    validate_ok("@group(3) @binding(999) var<uniform> u: vec4<f32>;");

    let error = validate_err("@group(4) @binding(0) var<uniform> u: vec4<f32>;");
    assert_kind(
        &error,
        InterfaceErrorKind::BindingGroupTooLarge { group: 4, limit: 4 },
    );
    assert_message_contains(&error, "max_bind_groups");
    assert_eq!(error.span.text("@group(4) @binding(0) var<uniform> u: vec4<f32>;"), "@group(4)");

    let error = validate_err("@group(0) @binding(1000) var<uniform> u: vec4<f32>;");
    assert_kind(
        &error,
        InterfaceErrorKind::BindingIndexTooLarge {
            binding: 1000,
            limit: 1000,
        },
    );
    assert_message_contains(&error, "max_bindings_per_bind_group");

    let mut limits = Limits::defaults();
    limits.max_bind_groups = 1;
    limits.max_bindings_per_bind_group = 2;
    let ctx = InterfaceValidationContext::new(limits);

    validate_with(
        "@group(0) @binding(1) var<uniform> a: vec4<f32>;",
        &ctx,
    )
    .expect("within custom limits");

    let error = validate_with(
        "@group(1) @binding(0) var<uniform> a: vec4<f32>;",
        &ctx,
    )
    .unwrap_err();
    assert_kind(
        &error,
        InterfaceErrorKind::BindingGroupTooLarge { group: 1, limit: 1 },
    );

    let error = validate_with(
        "@group(0) @binding(2) var<uniform> a: vec4<f32>;",
        &ctx,
    )
    .unwrap_err();
    assert_kind(
        &error,
        InterfaceErrorKind::BindingIndexTooLarge {
            binding: 2,
            limit: 2,
        },
    );

    // For each variable in module order the duplicate check runs before the
    // limit check: the duplicate pair is in range, so it is reported as a
    // duplicate rather than as a limit violation.
    let error = validate_with(
        r#"
@group(0) @binding(0) var<uniform> a: vec4<f32>;
@group(0) @binding(0) var<uniform> b: vec4<f32>;
"#,
        &ctx,
    )
    .unwrap_err();
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateBinding {
            group: 0,
            binding: 0,
        },
    );

    // With limit checks disabled, out-of-range bindings are accepted.
    let no_limits = InterfaceValidationContext::without_limit_checks(Limits::defaults());
    validate_with(
        "@group(9) @binding(9) var<uniform> u: vec4<f32>;",
        &no_limits,
    )
    .expect("limits disabled");
}

// ===========================================================================
// 10. Errors, spans, context, ordering
// ===========================================================================

#[test]
fn error_spans_positions_and_messages() {
    let source = r#"@fragment
fn fs(
    @location(0) a: f32,
    @location(0) b: f32,
) -> @location(0) vec4<f32> {
    return vec4<f32>(a, b, 0.0, 1.0);
}
"#;
    let error = validate_err(source);
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateLocation {
            direction: Some(IoDirection::Input),
            location: 0,
        },
    );
    assert_eq!(error.span.text(source), "@location(0) b: f32");
    let position = error.position(source);
    assert_eq!(position.line, 4);
    assert_eq!(position.column, 5);
    assert!(error.message().contains("duplicate @location(0)"));
    assert_eq!(error.message(), error.message.as_str());

    // Builtin type mismatch span points at the declared type.
    let source = "@fragment fn fs(@builtin(position) p: vec2<f32>) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }";
    let error = validate_err(source);
    assert_eq!(error.span.text(source), "vec2<f32>");

    // Missing vertex position is reported at the whole function.
    let source = "@vertex fn vs() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }";
    let error = validate_err(source);
    assert_kind(&error, InterfaceErrorKind::MissingVertexPosition);
    assert_eq!(error.span.text(source), source);
    assert_message_contains(&error, "vs");

    // Missing vertex return is reported at the function name.
    let source = "@vertex fn vs() {}";
    let error = validate_err(source);
    assert_kind(&error, InterfaceErrorKind::MissingVertexReturn);
    assert_eq!(error.span.text(source), "vs");

    // Workgroup size limit spans the offending argument expression.
    let source = "@compute @workgroup_size(8, 300) fn cs() {}";
    let error = validate_err(source);
    assert_kind(
        &error,
        InterfaceErrorKind::WorkgroupSizeTooLarge {
            dimension: 1,
            given: 300,
            limit: 256,
        },
    );
    assert_eq!(error.span.text(source), "300");
}

#[test]
fn context_defaults_and_limit_toggle() {
    let default_ctx = InterfaceValidationContext::default();
    assert_eq!(default_ctx.limits, Limits::defaults());
    assert!(default_ctx.check_limits);

    let manual = InterfaceValidationContext::new(Limits::defaults());
    assert_eq!(manual, default_ctx);

    let no_limits = InterfaceValidationContext::without_limit_checks(Limits::defaults());
    assert!(!no_limits.check_limits);
    assert_eq!(no_limits.limits, Limits::defaults());

    // Limits presets are honoured.
    let downlevel = Limits::downlevel_defaults();
    assert_eq!(downlevel.max_inter_stage_shader_variables, 15);
    let ctx = InterfaceValidationContext::new(downlevel);
    let error = validate_with(
        "@fragment fn fs(@location(15) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        &ctx,
    )
    .unwrap_err();
    assert_kind(
        &error,
        InterfaceErrorKind::LocationLimitExceeded {
            stage: ShaderStage::Fragment,
            direction: IoDirection::Input,
            location: 15,
            limit: 15,
        },
    );
    validate_with(
        "@fragment fn fs(@location(14) x: f32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        &ctx,
    )
    .expect("location 14 is within the downlevel limit");
}

#[test]
fn validation_order_structs_before_entry_points_before_bindings() {
    // A broken structure declaration is reported before an entry-point error
    // and before a binding error.
    let source = r#"
struct Bad {
    @location(0) a: f32,
    @location(0) b: f32,
}
@vertex fn vs() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
@group(0) var<uniform> u: vec4<f32>;
"#;
    let error = validate_err(source);
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateLocation {
            direction: None,
            location: 0,
        },
    );

    // Entry-point errors are reported before binding errors.
    let source = r#"
@vertex fn vs() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
@group(0) var<uniform> u: vec4<f32>;
"#;
    let error = validate_err(source);
    assert_kind(&error, InterfaceErrorKind::MissingVertexPosition);

    // Within an entry point: workgroup size before inputs, inputs before
    // outputs, and outputs before the vertex position requirement.
    let error = validate_err(
        "@compute @workgroup_size(0) fn cs(@location(0) x: f32) {}",
    );
    assert_kind(&error, InterfaceErrorKind::WorkgroupSizeNotPositive);

    let error = validate_err(
        r#"
@vertex fn vs(@location(0) a: f32, @location(0) b: f32) -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}
"#,
    );
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateLocation {
            direction: Some(IoDirection::Input),
            location: 0,
        },
    );

    // Two binding errors: the first resource in module order wins.
    let source = r#"
@group(0) @binding(0) var<uniform> a: vec4<f32>;
@group(0) @binding(0) var<uniform> b: vec4<f32>;
@group(9) @binding(0) var<uniform> c: vec4<f32>;
"#;
    let error = validate_err(source);
    assert_kind(
        &error,
        InterfaceErrorKind::DuplicateBinding {
            group: 0,
            binding: 0,
        },
    );
}

#[test]
fn entry_point_lookup_and_stage_filtering() {
    let interface = validate_ok(
        r#"
@vertex fn vs_a() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@fragment fn fs_a() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
@vertex fn vs_b() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@compute @workgroup_size(2) fn cs_a() {}
@fragment fn fs_b() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#,
    );
    assert_eq!(interface.entry_points.len(), 5);
    assert_eq!(
        interface.entry_points_for_stage(ShaderStage::Vertex).len(),
        2
    );
    assert_eq!(
        interface.entry_points_for_stage(ShaderStage::Fragment).len(),
        2
    );
    assert_eq!(
        interface.entry_points_for_stage(ShaderStage::Compute).len(),
        1
    );
    assert!(interface.entry_point("vs_a", ShaderStage::Vertex).is_some());
    assert!(interface.entry_point("vs_b", ShaderStage::Vertex).is_some());
    assert!(interface.entry_point("fs_b", ShaderStage::Fragment).is_some());
    assert!(interface.entry_point("cs_a", ShaderStage::Compute).is_some());
    assert!(interface.entry_point("fs_a", ShaderStage::Vertex).is_none());
    assert!(interface.entry_point("nope", ShaderStage::Vertex).is_none());

    let names: Vec<&str> = interface
        .entry_points_for_stage(ShaderStage::Vertex)
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    assert_eq!(names, vec!["vs_a", "vs_b"]);

    assert!(interface.validate_vertex_fragment("vs_a", "fs_b").is_ok());
    let error = interface
        .validate_vertex_fragment("vs_a", "cs_a")
        .expect_err("compute entry point is not a fragment entry point");
    assert_kind(
        &error,
        InterfaceErrorKind::UnknownEntryPoint {
            name: "cs_a".to_string(),
            stage: ShaderStage::Fragment,
        },
    );
}
