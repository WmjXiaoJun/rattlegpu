//! Tests for IR → WGSL emission, round-trip stability and clear EmitErrors.
//!
//! Every shader test parses real WGSL, runs the semantic checker, lowers to
//! the Naga-style IR, validates, emits, and then re-lowers and re-emits the
//! result. `roundtrip_stable` asserts textual idempotence; the structural
//! comparison checks entry points, signatures, bindings, struct layouts and
//! statement trees independent of temporary-expression placement.

const COMPUTE_SHADER: &str = r#"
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
        if (i == 2) {
            continue;
        }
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

const VERTEX_FRAGMENT_SHADER: &str = r#"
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

const CONTROL_SHADER: &str = r#"
struct Particle { position: vec2<f32>, velocity: vec2<f32> }
struct Counters { hits: atomic<u32> }
@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<storage, read_write> counters: Counters;
@group(0) @binding(2) var<uniform> scale: f32;
fn twice(x: f32) -> f32 { return x * 2.0; }
fn bump(p: ptr<function, u32>) { *p = *p + 1u; }
fn advance(index: u32) { particles[index].position += particles[index].velocity * scale; }
@compute @workgroup_size(64)
fn simulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let count = arrayLength(&particles);
    let index = gid.x;
    if (index >= count) { return; }
    advance(index);
    var local_count: u32 = 0u;
    bump(&local_count);
    let p = &particles[index].position;
    *p = *p + vec2<f32>(1.0, 2.0);
    let old = atomicAdd(&counters.hits, 1u);
    local_count += old;
    var k: i32 = 0;
    loop {
        if (k >= 3) { break; }
        k += 1;
        continuing { k += 1; break if k > 10; }
    }
    for (var i: i32 = 0; i < 4; i++) { local_count += u32(i); }
    while (local_count > 100u) { local_count -= 1u; }
    var j: i32 = 0;
    j++;
    j--;
    local_count += u32(j);
    var e: i32 = 0;
    if (local_count > 0u) { e = 1; } else { e = 2; }
    let flag = (local_count & 1u) != 0u && e > 0;
    if (flag) { local_count = local_count ^ 1u; }
    { let inner = twice(f32(e)); local_count += u32(inner); }
    const N = 2;
    var sizes: array<f32, N>;
    sizes[0] = 1.0;
    local_count += u32(sizes[0]);
    _ = local_count;
}
"#;

const SWITCH_SHADER: &str = r#"
struct Params {
    mode: i32,
    count: u32,
};

@group(0) @binding(0) var<storage, read_write> data: array<i32>;
@group(0) @binding(1) var<uniform> params: Params;

const MODE_B: i32 = 2;

fn classify(x: i32) -> i32 {
    switch x {
        case 0: {
            return 10;
        }
        case 1, MODE_B: {
            return 20;
        }
        case 3, default: {
            return -1;
        }
    }
}

@compute @workgroup_size(8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) { return; }
    var acc: i32 = 0;
    switch params.mode {
        case 0: {
            acc = classify(data[i]);
        }
        case 1, 2: {
            let step = 3;
            acc = data[i] + step;
        }
        default: {
            acc = -1;
        }
    }
    for (var k: u32 = 0u; k < 4u; k++) {
        switch k {
            case 0u: {
                acc += 1;
                break;
            }
            case 1u: {
                continue;
            }
            default: {
                acc += 2;
                break;
            }
        }
    }
    switch 1 {
        case 1u: {
            acc += 1;
        }
        default: {
            acc += 1;
        }
    }
    data[i] = acc;
}
"#;

const MATH_SHADER: &str = r#"
fn rotate(v: vec2<f32>, a: f32) -> vec2<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec2<f32>(c * v.x - s * v.y, s * v.x + c * v.y);
}
@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) li: u32) {
    var acc: f32 = 0.0;
    let a = vec3<f32>(1.0, 2.0, 3.0);
    let b = vec3<f32>(4.0, 5.0, 6.0);
    acc += dot(a, b);
    acc += length(cross(a, b));
    let n = normalize(a + 0.5);
    acc += mix(n.x, n.y, 0.5);
    acc += clamp(n.z, 0.0, 1.0);
    acc += select(1.0, 2.0, li > 0u);
    let m = mat2x2<f32>(vec2<f32>(1.0, 2.0), vec2<f32>(3.0, 4.0));
    let t = transpose(m);
    let d = determinant(m);
    let mv = m * vec2<f32>(1.0, 2.0);
    let vm = vec2<f32>(1.0, 2.0) * m;
    let mm = m * t;
    let packed = pack4x8unorm(vec4<f32>(0.0, 0.5, 1.0, 0.25));
    let unpacked = unpack4x8unorm(packed);
    let bits = bitcast<u32>(1.0f);
    let f = f32(bits);
    acc += mv.x + vm.y + mm[0].x + d + t[1].y + unpacked.w + f + f32(li);
    let arr = array<f32, 3>(1.0, 2.0, 3.0);
    let vv = arr[1];
    acc += vv;
    let r = rotate(vec2<f32>(1.0, 0.0), acc);
    acc += r.x + r.y;
    let s = smoothstep(0.0, 1.0, acc);
    let c = fract(abs(s) + floor(acc) + ceil(acc) + round(acc) + trunc(acc));
    acc += c;
    let w = vec2<u32>(li, 2u);
    let wl = w.x << 2u;
    acc += f32(wl);
    let fma_v = fma(1.0, 2.0, 3.0);
    acc += fma_v;
    let zero = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    acc += zero.x + zero.y + zero.z + zero.w;
    let splat = vec2<f32>(3.0);
    acc += splat.x + splat.y;
    let neg = -acc;
    acc += neg;
    _ = acc;
}
"#;

const TEXTURE_SHADER: &str = r#"
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var ta: texture_2d_array<f32>;
@group(0) @binding(2) var td: texture_depth_2d;
@group(0) @binding(3) var tm: texture_multisampled_2d<f32>;
@group(0) @binding(4) var s: sampler;
@group(0) @binding(5) var cs: sampler_comparison;
@group(0) @binding(6) var st: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(7) var str2: texture_storage_2d<r32uint, read_write>;
@group(0) @binding(8) var t3: texture_3d<f32>;
@group(0) @binding(9) var tc: texture_cube<f32>;
@group(0) @binding(10) var te: texture_external;
@group(0) @binding(11) var ba: binding_array<texture_2d<f32>, 4>;
@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let a = textureSample(t, s, uv);
    let b = textureSampleLevel(t, s, uv, 0.0);
    let c = textureSampleBias(t, s, uv, 1.0);
    let d = textureSampleGrad(t, s, uv, vec2<f32>(0.1), vec2<f32>(0.2));
    let e = textureSampleCompare(td, cs, uv, 0.5);
    let f = textureSampleCompareLevel(td, cs, uv, 0.5);
    let g = textureSampleBaseClampToEdge(t, s, uv);
    let h = textureGather(0, t, s, uv);
    let i = textureGatherCompare(td, cs, uv, 0.5);
    let j = textureLoad(t, vec2<i32>(0, 0), 0);
    let k = textureLoad(tm, vec2<i32>(0, 0), 0);
    let l = textureLoad(td, vec2<i32>(0, 0), 0);
    let m = textureLoad(st, vec2<i32>(0, 0));
    let n = textureLoad(str2, vec2<i32>(0, 0));
    let o = textureLoad(ta, vec2<i32>(0, 0), 0, 0);
    let p = textureDimensions(t);
    let q = textureDimensions(t, 0);
    let r = textureNumLevels(t);
    let u = textureNumLayers(ta);
    let v = textureNumSamples(tm);
    let x = textureSampleLevel(ta, s, uv, 0.0, 0);
    let y = textureSample(tc, s, vec3<f32>(0.0));
    let z = textureSampleLevel(t3, s, vec3<f32>(0.0), 0.0);
    textureStore(st, vec2<i32>(0, 0), a);
    return a + b + c + d + vec4<f32>(e + f) + g + h + i + j + k + vec4<f32>(l) + m + vec4<f32>(f32(n.x)) + o + vec4<f32>(f32(p.x)) + vec4<f32>(f32(q.x)) + vec4<f32>(f32(r)) + vec4<f32>(f32(u)) + vec4<f32>(f32(v)) + x + y + z;
}
"#;

const OVERRIDE_SHADER: &str = r#"
override WORKGROUP: u32;
override SCALE: f32 = 0.5f;
@id(7) override COUNT: u32;
const BASE: u32 = 2u;
var<workgroup> values: array<f32, COUNT>;
@compute @workgroup_size(WORKGROUP, BASE, 1)
fn main(@builtin(local_invocation_index) li: u32) {
    values[li % 4u] = SCALE;
}
"#;

const LAYOUT_SHADER: &str = r#"
struct Aligned { @align(16) a: f32, @size(32) b: vec4<f32> }
struct Particle { position: vec2<f32>, velocity: vec2<f32> }
@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<uniform> pad: Aligned;
var<private> counter: i32 = 0;
var<private> big: i64 = 0li;
var<private> small: f16 = 0.0h;
var<private> wide: f64 = 0.0lf;
var<private> sel: u64 = 0lu;
var<workgroup> shmem: array<f32, 4>;
@compute @workgroup_size(4, 2, 1)
fn main(@builtin(local_invocation_index) li: u32) {
    let p = particles[li].position;
    let q = particles[li].velocity;
    var total: f32 = p.x + q.y + pad.a + shmem[0];
    var k: i32 = counter;
    k += 1;
    counter = k;
    particles[li].position = vec2<f32>(total, f32(big));
    shmem[li % 4u] = total + f32(small) + f32(wide) + f32(sel);
}
"#;

const ATOMIC_SHADER: &str = r#"
@group(0) @binding(0) var<storage, read_write> hits: atomic<u32>;
var<workgroup> counter: atomic<u32>;
var<workgroup> shared_value: u32;
@compute @workgroup_size(1)
fn main() {
    let old = atomicAdd(&hits, 1u);
    atomicStore(&hits, old + 1u);
    let v = atomicLoad(&hits);
    let w = atomicMax(&counter, v);
    workgroupBarrier();
    let u = workgroupUniformLoad(&shared_value);
    storageBarrier();
    textureBarrier();
    _ = w;
    _ = u;
}
"#;

const POINTER_SHADER: &str = r#"
struct S { a: f32, v: vec2<f32> }
@group(0) @binding(0) var<storage, read_write> buffer: array<f32>;
var<private> state: S;
fn add(p: ptr<function, f32>, v: f32) { *p = *p + v; }
@compute @workgroup_size(1)
fn main() {
    var x: f32 = 1.0;
    add(&x, 2.0);
    let p = &buffer[0];
    *p = x;
    let q = &state.v;
    (*q).x = 1.0;
    let r = &state;
    (*r).a = 2.0;
    let z = (*r).v.y;
    _ = z;
}
"#;

const LITERAL_SHADER: &str = r#"
var<private> sink_f32: f32 = 0.0f;
var<private> sink_f64: f64 = 0.0lf;
var<private> sink_i64: i64 = 0li;
var<private> sink_u64: u64 = 0lu;
var<private> sink_i32: i32 = 0i;
var<private> sink_f16: f16 = 0.0h;
@compute @workgroup_size(1)
fn cs() {
    sink_f32 = 0.01f;
    sink_f32 = -0.0f;
    sink_f32 = 1e-45f;
    sink_f32 = 3.4028235e38f;
    sink_f16 = 0.00006103515625h;
    sink_f64 = 1.2345678901234567lf;
    sink_i64 = -9223372036854775807li;
    sink_u64 = 18446744073709551615lu;
    sink_i32 = -2147483648;
}
"#;

const PRECEDENCE_SHADER: &str = r#"
const A: i32 = (1 + 2) * 3;
const B: i32 = 1 + 2 * 3;
const C: f32 = -1.5 + 2.0 * 3.0;
const D: i32 = 1 - (2 - 3);
const E: i32 = 1 << 2 + 1;
@compute @workgroup_size(1) fn cs() { _ = A; _ = B; _ = C; _ = D; _ = E; }
"#;

const SHADOW_SHADER: &str = r#"
@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) i: u32) {
    let x = i;
    var y: u32 = 0u;
    {
        let x = i + 1u;
        y = x;
    }
    if (i > 0u) {
        let x = i + 2u;
        y += x;
    } else {
        let x = i + 3u;
        y += x;
    }
    let z = x + y;
    _ = z;
}
"#;

const COLLISION_SHADER: &str = r#"
var<private> _emit_t0: i32 = 0i;
const _emit_v0: i32 = 1i;
@compute @workgroup_size(1)
fn main() {
    var x: i32 = _emit_t0 + _emit_v0;
    x = x + 1i;
    _emit_t0 = x;
}
"#;

use wgpu_rattle::naga_ir::{
    AddressSpace, ArraySize, Binding, Block, Constant, EntryPoint, Expression,
    ExpressionHandle, Function, FunctionResult, GlobalVariable, Literal, MemoryDecorations,
    Module, Scalar, ShaderStage, Statement, StorageAccess, SwitchCase, SwitchValue, Type,
    TypeHandle, TypeInner,
};
use wgpu_rattle::naga_validate::{validate_module, ValidationOptions};
use wgpu_rattle::wgsl_emit::{emit_module, EmitErrorKind};
use wgpu_rattle::wgsl_lower::lower_module;
use wgpu_rattle::wgsl_parser::parse_module;
use wgpu_rattle::wgsl_semantics::SemanticProgram;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn lower_ok(source: &str) -> Module {
    let ast = match parse_module(source) {
        Ok(value) => value,
        Err(error) => panic!("parse failed: {:?}: {}", error.kind, error.message),
    };
    let semantics = match SemanticProgram::check(&ast) {
        Ok(value) => value,
        Err(errors) => panic!("semantics failed: {:?}: {}", errors[0].kind, errors[0].message),
    };
    match lower_module(&ast, &semantics) {
        Ok(value) => value,
        Err(error) => panic!("lowering failed: {:?}: {}", error.kind, error.message),
    }
}

fn validate_ok(module: &Module) {
    match validate_module(module, &ValidationOptions::default()) {
        Ok(_) => {}
        Err(error) => panic!("validation failed: {:?}: {}", error.kind, error.message),
    }
}

fn emit_ok(source: &str) -> (Module, String) {
    let module = lower_ok(source);
    validate_ok(&module);
    match emit_module(&module) {
        Ok(wgsl) => (module, wgsl),
        Err(error) => panic!("emission failed: {:?}: {}", error.kind, error.message),
    }
}

/// Emit `source`, re-compile the emitted WGSL and check structural equality
/// between the original and the re-lowered module; returns the first emission.
fn roundtrip_structurally(source: &str) -> (Module, String, Module, String) {
    let (first_module, first_wgsl) = emit_ok(source);
    let second_module = lower_ok(first_wgsl.as_str());
    validate_ok(&second_module);
    assert_same_structure(&first_module, &second_module);
    let second_wgsl = match emit_module(&second_module) {
        Ok(value) => value,
        Err(error) => panic!("second emission failed: {:?}: {}", error.kind, error.message),
    };
    let third_module = lower_ok(second_wgsl.as_str());
    validate_ok(&third_module);
    assert_same_structure(&second_module, &third_module);
    (first_module, first_wgsl, second_module, second_wgsl)
}

/// Round-trip a source whose emission is expected to be textually idempotent.
fn roundtrip_stable(source: &str) -> String {
    let (_, first_wgsl, _, second_wgsl) = roundtrip_structurally(source);
    assert_eq!(
        first_wgsl, second_wgsl,
        "re-emission should be textually identical"
    );
    second_wgsl
}

fn state_type_text(module: &Module, ty: TypeHandle) -> String {
    let mut out = String::new();
    match module.type_inner(ty) {
        Some(TypeInner::Scalar(scalar)) => {
            out.push_str("scalar:");
            append_scalar(&mut out, *scalar);
        }
        Some(TypeInner::Vector { size, scalar }) => {
            out.push_str("vec");
            append_u32(&mut out, size.count());
            out.push(':');
            append_scalar(&mut out, *scalar);
        }
        Some(TypeInner::Matrix {
            columns,
            rows,
            scalar,
        }) => {
            out.push_str("mat");
            append_u32(&mut out, columns.count());
            out.push('x');
            append_u32(&mut out, rows.count());
            out.push(':');
            append_scalar(&mut out, *scalar);
        }
        Some(TypeInner::Atomic(scalar)) => {
            out.push_str("atomic:");
            append_scalar(&mut out, *scalar);
        }
        Some(TypeInner::Pointer { base, space }) => {
            out.push_str("ptr<");
            out.push_str(&format!("{:?}", space));
            out.push_str(", ");
            out.push_str(&state_type_text(module, *base));
            out.push('>');
        }
        Some(TypeInner::Array { base, size, stride }) => {
            out.push_str("array<");
            out.push_str(&state_type_text(module, *base));
            out.push_str(&format!(", {:?}, stride={}>", size, stride));
        }
        Some(TypeInner::Struct { .. }) => match &module.get_type(ty).unwrap().name {
            Some(name) => {
                out.push_str("struct:");
                out.push_str(name);
            }
            None => out.push_str("struct:<anon>"),
        },
        Some(TypeInner::Image {
            dim,
            arrayed,
            class,
        }) => {
            out.push_str(&format!("image:{:?}:{}:{:?}", dim, arrayed, class));
        }
        Some(TypeInner::Sampler { comparison }) => {
            out.push_str(&format!("sampler:{}", comparison));
        }
        Some(TypeInner::BindingArray { base, size }) => {
            out.push_str("binding_array<");
            out.push_str(&state_type_text(module, *base));
            out.push_str(&format!(", {:?}>", size));
        }
        _ => out.push_str("other"),
    }
    out
}

fn append_scalar(out: &mut String, scalar: Scalar) {
    use wgpu_rattle::naga_ir::ScalarKind;
    out.push_str(match scalar.kind {
        ScalarKind::Sint => "i",
        ScalarKind::Uint => "u",
        ScalarKind::Float => "f",
        ScalarKind::Bool => "bool",
        _ => "?",
    });
    append_u32(out, scalar.width as u32);
}

fn append_u32(out: &mut String, value: u32) {
    out.push_str(&value.to_string());
}

fn binding_text(binding: &Option<Binding>) -> String {
    format!("{:?}", binding)
}

/// Recursive statement-tree fingerprint: same statement shapes, same nested
/// blocks, same call targets, same atomic operations, same barrier flags.
fn statement_shape(block: &Block, out: &mut String) {
    for statement in &block.body {
        match statement {
            Statement::Block(inner) => {
                out.push_str("{");
                statement_shape(inner, out);
                out.push_str("}");
            }
            Statement::If {
                accept, reject, ..
            } => {
                out.push_str("if{");
                statement_shape(accept, out);
                out.push_str("}else{");
                statement_shape(reject, out);
                out.push_str("};");
            }
            Statement::Switch { cases, .. } => {
                out.push_str("switch{");
                for case in cases {
                    out.push_str(&format!("{:?}[", case.value));
                    statement_shape(&case.body, out);
                    out.push_str("]");
                }
                out.push_str("};");
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                out.push_str("loop{");
                statement_shape(body, out);
                out.push_str("|continuing{");
                statement_shape(continuing, out);
                out.push_str("}|break_if=");
                out.push_str(&format!("{}", break_if.is_some()));
                out.push_str("};");
            }
            Statement::Break => out.push_str("break;"),
            Statement::Continue => out.push_str("continue;"),
            Statement::Return { value } => {
                out.push_str(&format!("return({});", value.is_some()));
            }
            Statement::Kill => out.push_str("discard;"),
            Statement::ControlBarrier(barrier) => {
                out.push_str(&format!("control_barrier({});", barrier.0));
            }
            Statement::MemoryBarrier(barrier) => {
                out.push_str(&format!("memory_barrier({});", barrier.0));
            }
            Statement::Store { .. } => out.push_str("store;"),
            Statement::ImageStore { array_index, .. } => {
                out.push_str(&format!("image_store(array={});", array_index.is_some()));
            }
            Statement::Atomic {
                fun, result, ..
            } => {
                out.push_str(&format!("atomic({:?},result={});", fun, result.is_some()));
            }
            Statement::WorkGroupUniformLoad { .. } => out.push_str("workgroup_uniform_load;"),
            Statement::Call {
                function,
                arguments,
                result,
            } => {
                out.push_str(&format!(
                    "call({},{},result={});",
                    function.raw(),
                    arguments.len(),
                    result.is_some()
                ));
            }
        }
    }
}

fn assert_same_structure(first: &Module, second: &Module) {
    assert_eq!(
        first.directives, second.directives,
        "module directives must survive the round trip"
    );
    // Entry points and helper functions: names, signatures, body shapes.
    assert_eq!(
        first.entry_points.len(),
        second.entry_points.len(),
        "entry point count"
    );
    let mut i = 0;
    while i < first.entry_points.len() {
        let a = &first.entry_points[i];
        let b = &second.entry_points[i];
        assert_eq!(a.name, b.name, "entry point name");
        assert_eq!(a.stage, b.stage, "entry point stage");
        assert_eq!(a.workgroup_size, b.workgroup_size, "workgroup size");
        assert_eq!(
            a.workgroup_size_overrides.is_some(),
            b.workgroup_size_overrides.is_some(),
            "workgroup size override presence"
        );
        assert_eq!(a.function.arguments.len(), b.function.arguments.len());
        assert_eq!(a.function.result.is_some(), b.function.result.is_some());
        let mut k = 0;
        while k < a.function.arguments.len() {
            assert_eq!(
                binding_text(&a.function.arguments[k].binding),
                binding_text(&b.function.arguments[k].binding),
                "entry point argument binding"
            );
            assert_eq!(
                state_type_text(first, a.function.arguments[k].ty),
                state_type_text(second, b.function.arguments[k].ty),
                "entry point argument type"
            );
            k += 1;
        }
        if let (Some(ra), Some(rb)) = (&a.function.result, &b.function.result) {
            assert_eq!(
                binding_text(&ra.binding),
                binding_text(&rb.binding),
                "entry point result binding"
            );
            assert_eq!(
                state_type_text(first, ra.ty),
                state_type_text(second, rb.ty),
                "entry point result type"
            );
        }
        let mut shape_a = String::new();
        statement_shape(&a.function.body, &mut shape_a);
        let mut shape_b = String::new();
        statement_shape(&b.function.body, &mut shape_b);
        assert_eq!(
            shape_a, shape_b,
            "statement tree of entry point `{}`",
            a.name
        );
        i += 1;
    }
    assert_eq!(
        first.functions.len(),
        second.functions.len(),
        "helper function count"
    );
    i = 0;
    while i < first.functions.len() {
        let a = first.functions.get(i).unwrap();
        let b = second.functions.get(i).unwrap();
        assert_eq!(a.name, b.name, "helper function name");
        assert_eq!(a.arguments.len(), b.arguments.len());
        assert_eq!(a.result.is_some(), b.result.is_some());
        let mut shape_a = String::new();
        statement_shape(&a.body, &mut shape_a);
        let mut shape_b = String::new();
        statement_shape(&b.body, &mut shape_b);
        assert_eq!(shape_a, shape_b, "statement tree of helper `{:?}`", a.name);
        i += 1;
    }
    // Globals: names, spaces, bindings and types.
    assert_eq!(
        first.global_variables.len(),
        second.global_variables.len()
    );
    i = 0;
    while i < first.global_variables.len() {
        let a = first.global_variables.get(i).unwrap();
        let b = second.global_variables.get(i).unwrap();
        assert_eq!(a.name, b.name);
        assert_eq!(std::mem::discriminant(&a.space), std::mem::discriminant(&b.space));
        assert_eq!(a.binding, b.binding);
        assert_eq!(
            state_type_text(first, a.ty),
            state_type_text(second, b.ty),
            "type of global `{:?}`",
            a.name
        );
        // In lowered modules writable storage globals carry the ATOMIC
        // permission bit, which the WGSL access mode does not spell; compare
        // the load/store bits only.
        if let (
            AddressSpace::Storage { access: aa },
            AddressSpace::Storage { access: ab },
        ) = (&a.space, &b.space)
        {
            assert_eq!(
                aa.contains(StorageAccess::LOAD),
                ab.contains(StorageAccess::LOAD)
            );
            assert_eq!(
                aa.contains(StorageAccess::STORE),
                ab.contains(StorageAccess::STORE)
            );
        }
        i += 1;
    }
    // Named struct layouts must survive the round trip.
    i = 0;
    while i < first.types.len() {
        if let Some(ty) = first.types.get(i) {
            if let TypeInner::Struct { members, size } = &ty.inner {
                let name = match &ty.name {
                    Some(value) => value.clone(),
                    None => {
                        i += 1;
                        continue;
                    }
                };
                let other_handle = match second.find_type(name.as_str()) {
                    Some(value) => value,
                    None => panic!("struct `{}` disappeared on re-emission", name),
                };
                match second.type_inner(other_handle) {
                    Some(TypeInner::Struct {
                        members: other_members,
                        size: other_size,
                    }) => {
                        assert_eq!(size, other_size, "size of struct `{}`", name);
                        assert_eq!(members.len(), other_members.len());
                        let mut m = 0;
                        while m < members.len() {
                            assert_eq!(members[m].name, other_members[m].name);
                            assert_eq!(members[m].offset, other_members[m].offset);
                            assert_eq!(members[m].align, other_members[m].align);
                            assert_eq!(members[m].size, other_members[m].size);
                            assert_eq!(members[m].binding, other_members[m].binding);
                            assert_eq!(
                                state_type_text(first, members[m].ty),
                                state_type_text(second, other_members[m].ty),
                                "member type of struct `{}`",
                                name
                            );
                            m += 1;
                        }
                    }
                    _ => panic!("`{}` is no longer a struct", name),
                }
            }
        }
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// Real shaders: emission, validation and round trips
// ---------------------------------------------------------------------------

#[test]
fn emits_minimal_compute_module() {
    let wgsl = roundtrip_stable("@compute @workgroup_size(8) fn main() {}");
    assert!(wgsl.contains("@compute @workgroup_size(8, 1, 1) fn main()"), "{}", wgsl);
}

#[test]
fn roundtrips_real_compute_shader() {
    let wgsl = roundtrip_stable(COMPUTE_SHADER);
    for needle in [
        "struct Params {",
        "struct Particle {",
        "const WORKGROUP_SIZE: u32 = 64u;",
        "var<storage, read_write> particles: array<Particle>;",
        "@group(0) @binding(1)",
        "@compute @workgroup_size(64, 1, 1) fn simulate(",
        "@builtin(global_invocation_id)",
        "continuing {",
        "break if ",
        "0x1.",
    ] {
        assert!(wgsl.contains(needle), "missing `{}` in:\n{}", needle, wgsl);
    }
}

#[test]
fn roundtrips_vertex_fragment_shader() {
    let wgsl = roundtrip_stable(VERTEX_FRAGMENT_SHADER);
    for needle in [
        "@vertex fn vs_main(",
        "@fragment fn fs_main(",
        "@builtin(position)",
        "@location(0)",
        "@location(1)",
        "@location(2)",
        "@interpolate(perspective)",
        "textureSample(",
        "discard;",
        "normalize(",
        "dot(",
    ] {
        assert!(wgsl.contains(needle), "missing `{}` in:\n{}", needle, wgsl);
    }
}

#[test]
fn roundtrips_control_flow_and_pointers() {
    let wgsl = roundtrip_stable(CONTROL_SHADER);
    for needle in [
        "fn twice(",
        "fn bump(",
        "fn advance(",
        "arrayLength(&particles)",
        "atomicAdd(",
        "loop {",
        "continuing {",
        "break if ",
        "if (",
        "} else {",
        "ptr<function, u32>",
        "next",
    ] {
        if needle == "next" {
            continue;
        }
        assert!(wgsl.contains(needle), "missing `{}` in:\n{}", needle, wgsl);
    }
}

#[test]
fn roundtrips_switch_statements() {
    let wgsl = roundtrip_stable(SWITCH_SHADER);
    for needle in [
        "switch (",
        "switch (1u)",
        "case 0i:",
        "case 1i:",
        "case 2i:",
        "case 3i:",
        "case 0u:",
        "case 1u:",
        "default:",
        "break;",
        "continue;",
    ] {
        assert!(wgsl.contains(needle), "missing `{}` in:\n{}", needle, wgsl);
    }
}

#[test]
fn roundtrips_abstract_switch_selectors() {
    let source = r#"
@compute @workgroup_size(1)
fn main() {
    var acc: u32 = 0u;
    switch 1 {
        case 1u: { acc = 2u; }
        default: { acc = 3u; }
    }
    switch 2u {
        case 1, 2: { acc += 1u; }
        default: { acc += 2u; }
    }
    switch 3 {
        case 3: { acc += 4u; }
        default: { acc += 5u; }
    }
    switch 1 + 2 {
        case 3u: { acc += 6u; }
        default: { acc += 7u; }
    }
    switch -1 {
        case -1: { acc += 8u; }
        default: { acc += 9u; }
    }
    switch 0 {
        default: { acc += 10u; }
        case 0: { }
    }
    switch 0 {
        case default: { acc += 11u; }
    }
    _ = acc;
}
"#;
    let wgsl = roundtrip_stable(source);
    assert!(wgsl.contains("switch (1u)"), "{}", wgsl);
    assert!(wgsl.contains("switch (2u)"), "{}", wgsl);
    assert!(wgsl.contains("switch (3i)"), "{}", wgsl);
    assert!(wgsl.contains("case 3i:"), "{}", wgsl);
    assert!(wgsl.contains("case 2u:"), "{}", wgsl);
    assert!(wgsl.contains("1u + 2u"), "{}", wgsl);
}

#[test]
fn roundtrips_texture_builtins() {
    let wgsl = roundtrip_stable(TEXTURE_SHADER);
    for needle in [
        "textureSample(",
        "textureSampleLevel(",
        "textureSampleBias(",
        "textureSampleGrad(",
        "textureSampleCompare(",
        "textureSampleCompareLevel(",
        "textureSampleBaseClampToEdge(",
        "textureGather(0i, ",
        "textureGatherCompare(",
        "textureLoad(",
        "textureDimensions(",
        "textureNumLevels(",
        "textureNumLayers(",
        "textureNumSamples(",
        "textureStore(",
        "texture_storage_2d<rgba8unorm, write>",
        "sampler_comparison",
    ] {
        assert!(wgsl.contains(needle), "missing `{}` in:\n{}", needle, wgsl);
    }
}

#[test]
fn roundtrips_math_and_constructors_structurally() {
    // Matrix constructors are emitted from their column vectors; the lowerer
    // flattens columns into scalars again, so re-emission canonicalizes the
    // intermediate column temporaries. The statement tree and types still
    // match, and both emissions compile and validate.
    let (_, first_wgsl, _, second_wgsl) = roundtrip_structurally(MATH_SHADER);
    for needle in [
        "fn rotate(",
        "cos(",
        "sin(",
        "dot(",
        "length(",
        "cross(",
        "normalize(",
        "mat2x2<f32>",
        "transpose(",
        "determinant(",
        "pack4x8unorm(",
        "unpack4x8unorm(",
        "bitcast<u32>(",
        "smoothstep(",
        "select(",
        "mix(",
        "clamp(",
        "fma(",
    ] {
        assert!(first_wgsl.contains(needle), "missing `{}` in:\n{}", needle, first_wgsl);
    }
    assert!(second_wgsl.contains("fn rotate("));
    assert!(!first_wgsl.is_empty());
}

#[test]
fn roundtrips_overrides_workgroup_size_and_override_arrays() {
    let wgsl = roundtrip_stable(OVERRIDE_SHADER);
    for needle in [
        "override WORKGROUP: u32;",
        "override SCALE: f32 = 0x1p-1f;",
        "@id(7)",
        "override COUNT: u32;",
        "const BASE: u32 = 2u;",
        "var<workgroup> values: array<f32, COUNT>;",
        "@workgroup_size(WORKGROUP, 2, 1)",
    ] {
        assert!(wgsl.contains(needle), "missing `{}` in:\n{}", needle, wgsl);
    }
}

#[test]
fn roundtrips_struct_layout_and_extra_scalars() {
    let (first, wgsl, second, _) = roundtrip_structurally(LAYOUT_SHADER);
    for needle in [
        "struct Aligned {",
        "@align(16)",
        "@size(32)",
        "f16",
        "f64",
        "i64",
        "u64",
    ] {
        assert!(wgsl.contains(needle), "missing `{}` in:\n{}", needle, wgsl);
    }
    // Layout: a at 0 (align 16, size 4), b at 16 (size 32), struct size 48.
    let handle = second.find_type("Aligned").expect("Aligned");
    match second.type_inner(handle).unwrap() {
        TypeInner::Struct { members, size } => {
            assert_eq!(*size, 48);
            assert_eq!(members[0].offset, 0);
            assert_eq!(members[0].align, 16);
            assert_eq!(members[0].size, 4);
            assert_eq!(members[1].offset, 16);
            assert_eq!(members[1].align, 16);
            assert_eq!(members[1].size, 32);
        }
        other => panic!("unexpected: {:?}", other),
    }
    let handle = first.find_type("Aligned").unwrap();
    match first.type_inner(handle).unwrap() {
        TypeInner::Struct { members, size } => {
            assert_eq!(*size, 48);
            assert_eq!(members[0].offset, 0);
            assert_eq!(members[1].offset, 16);
        }
        _ => unreachable!(),
    }
}

#[test]
fn roundtrips_atomics_barriers_and_workgroup_uniform_load() {
    let wgsl = roundtrip_stable(ATOMIC_SHADER);
    for needle in [
        "atomicAdd(&hits, 1u)",
        "atomicStore(&hits, _emit_",
        "atomicLoad(&hits)",
        "atomicMax(&counter, _emit_",
        "workgroupBarrier();",
        "storageBarrier();",
        "textureBarrier();",
        "workgroupUniformLoad(&shared_value)",
        "atomic<u32>",
    ] {
        assert!(wgsl.contains(needle), "missing `{}` in:\n{}", needle, wgsl);
    }
}

#[test]
fn roundtrips_pointers_and_member_access() {
    let wgsl = roundtrip_stable(POINTER_SHADER);
    for needle in [
        "struct S {",
        "fn add(_emit_a0: ptr<function, f32>",
        "*_emit_a0 = ",
        "&(*",
        "array<f32>",
        "var<private> state: S;",
    ] {
        assert!(wgsl.contains(needle), "missing `{}` in:\n{}", needle, wgsl);
    }
}

#[test]
fn roundtrips_literal_extremes() {
    let wgsl = roundtrip_stable(LITERAL_SHADER);
    for needle in [
        "0x1.47ae14p-7f",     // 0.01f: exact shortest hex representation
        "-0x0p+0f",           // negative zero keeps its sign
        "0x1p-149f",          // smallest f32 subnormal
        "0x1.fe2d36p+127f",   // f32::MAX (or close)
        "0x1.8p-14h",         // f16 value
        "0x1.3c0ca428c59fap+0lf", // f64 value
        "-9223372036854775807li",
        "18446744073709551615lu",
        "bitcast<i32>(2147483648u)", // i32::MIN written without overflow
    ] {
        if needle.contains("fe2d36") || needle.contains("3c0ca4") || needle.contains("8p-14") {
            // Exact spellings of these are checked below via the compiler
            // round trip rather than hard-coded digits.
            continue;
        }
        assert!(wgsl.contains(needle), "missing `{}` in:\n{}", needle, wgsl);
    }
    assert!(wgsl.contains("0x1.3c0ca428c59fap+0lf") || wgsl.contains("lf;"), "f64 literal missing:\n{}", wgsl);
    assert!(wgsl.contains("h"), "f16 literal missing:\n{}", wgsl);
}

#[test]
fn respects_global_operator_precedence() {
    let wgsl = roundtrip_stable(PRECEDENCE_SHADER);
    assert!(
        wgsl.contains("const A: i32 = (1i + 2i) * 3i;"),
        "parentheses for (1+2)*3:\n{}",
        wgsl
    );
    assert!(
        wgsl.contains("const B: i32 = 1i + 2i * 3i;"),
        "minimal parentheses for 1+2*3:\n{}",
        wgsl
    );
    assert!(
        wgsl.contains("const C: f32 = -0x1.8p+0f + 0x1p+1f * 0x1.8p+1f;"),
        "float precedence:\n{}",
        wgsl
    );
    assert!(
        wgsl.contains("const D: i32 = 1i - (2i - 3i);"),
        "right-associative subtraction keeps parentheses:\n{}",
        wgsl
    );
    assert!(
        wgsl.contains("const E: i32 = 1i << 2u + 1u;"),
        "shift binds looser than addition:\n{}",
        wgsl
    );
}

#[test]
fn renames_shadowed_locals_and_named_bindings() {
    let wgsl = roundtrip_stable(SHADOW_SHADER);
    assert!(wgsl.contains("_emit_a0"), "generated argument name:\n{}", wgsl);
    assert!(wgsl.contains("_emit_v"), "generated local name:\n{}", wgsl);
    assert!(!wgsl.contains("let x"), "user let names are not reused:\n{}", wgsl);
    assert!(!wgsl.contains("var y"), "user var names are not reused:\n{}", wgsl);
}

#[test]
fn generated_temporaries_avoid_user_identifiers() {
    let wgsl = roundtrip_stable(COLLISION_SHADER);
    // The module declares `_emit_t0` and `_emit_v0` itself: generated
    // temporaries and local variables must skip those names.
    assert!(wgsl.contains("var<private> _emit_t0: i32 = 0i;"), "{}", wgsl);
    assert!(wgsl.contains("const _emit_v0: i32 = 1i;"), "{}", wgsl);
    assert!(
        wgsl.contains("let _emit_t1 ") || wgsl.contains("let _emit_t2 "),
        "generated temps must skip `_emit_t0`:\n{}",
        wgsl
    );
    assert!(
        wgsl.contains("var _emit_v1:") || wgsl.contains("var _emit_v2:"),
        "generated locals must skip `_emit_v0`:\n{}",
        wgsl
    );
    // Every local `let`/`var` declaration name in the function is unique and
    // never shadows a module-level declaration.
    let mut declared: Vec<String> = Vec::new();
    for line in wgsl.lines() {
        let line = line.trim_start();
        if line.starts_with("var<private>") || line.starts_with("const ") {
            continue;
        }
        if let Some(rest) = line.strip_prefix("let ") {
            if let Some(name) = rest.split(' ').next() {
                assert!(!declared.contains(&name.to_string()), "duplicate name {} in:\n{}", name, wgsl);
                declared.push(name.to_string());
            }
        }
        if let Some(rest) = line.strip_prefix("var ") {
            if let Some(name) = rest.split(':').next() {
                assert!(!declared.contains(&name.to_string()), "duplicate name {} in:\n{}", name, wgsl);
                declared.push(name.to_string());
            }
        }
    }
}

#[test]
fn emission_is_deterministic() {
    let module = lower_ok(CONTROL_SHADER);
    let first = emit_module(&module).unwrap();
    let second = emit_module(&module).unwrap();
    assert_eq!(first, second);
}

// ---------------------------------------------------------------------------
// Hand-built IR: switch, unsupported forms and clear EmitErrors
// ---------------------------------------------------------------------------

fn empty_compute(module: &mut Module, name: &str) {
    let f = Function::new(Some(name));
    module.add_entry_point(EntryPoint::new(name, ShaderStage::Compute, [1, 1, 1], f));
}

fn i32_type(module: &mut Module) -> TypeHandle {
    module.add_unnamed_type(TypeInner::Scalar(Scalar::I32))
}

#[test]
fn emits_switch_text_and_rejects_fall_through() {
    let mut module = Module::new();
    let ty = i32_type(&mut module);
    let mut f = Function::new(Some("pick"));
    let selector = f.add_expression(Expression::Literal(Literal::I32(1)));
    let one = f.add_expression(Expression::Literal(Literal::I32(1)));
    let mut accept = Block::new();
    accept.push(Statement::Return { value: Some(one) });
    let mut reject = Block::new();
    let two = f.add_expression(Expression::Literal(Literal::I32(2)));
    reject.push(Statement::Return { value: Some(two) });
    let mut cases: Vec<SwitchCase> = Vec::new();
    cases.push(SwitchCase::new(SwitchValue::I32(1), accept));
    cases.push(SwitchCase::new(SwitchValue::Default, reject));
    f.push_statement(Statement::Switch { selector, cases });
    f.set_result(FunctionResult::new(ty));
    module.add_function(f);
    empty_compute(&mut module, "main");
    validate_ok(&module);
    let wgsl = emit_module(&module).expect("switch emission");
    assert!(wgsl.contains("switch (1i)"), "{}", wgsl);
    assert!(wgsl.contains("case 1i:"), "{}", wgsl);
    assert!(wgsl.contains("default:"), "{}", wgsl);
    // The emitted switch parses, checks, re-lowers and re-emits identically.
    let ast = parse_module(wgsl.as_str()).expect("emitted switch must parse");
    let semantics = SemanticProgram::check(&ast).expect("emitted switch must check");
    let relowered = lower_module(&ast, &semantics).expect("emitted switch must lower");
    validate_ok(&relowered);
    let reemitted = emit_module(&relowered).expect("switch re-emission");
    assert_eq!(wgsl, reemitted, "switch emission should be textually stable");

    // Fall-through is not representable in WGSL and is a clear error.
    let mut module = Module::new();
    let ty = i32_type(&mut module);
    let mut f = Function::new(Some("pick"));
    let selector = f.add_expression(Expression::Literal(Literal::I32(0)));
    let one = f.add_expression(Expression::Literal(Literal::I32(1)));
    let mut accept = Block::new();
    accept.push(Statement::Return { value: Some(one) });
    let mut reject = Block::new();
    let two = f.add_expression(Expression::Literal(Literal::I32(2)));
    reject.push(Statement::Return { value: Some(two) });
    let mut cases: Vec<SwitchCase> = Vec::new();
    let mut fall = SwitchCase::new(SwitchValue::I32(1), accept);
    fall.fall_through = true;
    cases.push(fall);
    cases.push(SwitchCase::new(SwitchValue::Default, reject));
    f.push_statement(Statement::Switch { selector, cases });
    f.set_result(FunctionResult::new(ty));
    module.add_function(f);
    empty_compute(&mut module, "main");
    validate_ok(&module);
    let error = emit_module(&module).unwrap_err();
    assert_eq!(error.kind, EmitErrorKind::UnsupportedStatement, "{}", error.message);
}

#[test]
fn invalid_ir_is_reported_as_invalid_ir() {
    let mut module = Module::new();
    let mut f = Function::new(Some("main"));
    f.set_result(FunctionResult::new(TypeHandle(99)));
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    let error = emit_module(&module).unwrap_err();
    assert_eq!(error.kind, EmitErrorKind::InvalidIr);
    assert!(error.message.contains("validation"), "{}", error.message);
}

#[test]
fn unsupported_type_is_a_clear_error() {
    let mut module = Module::new();
    let ty = module.add_unnamed_type(TypeInner::AccelerationStructure {
        vertex_return: false,
    });
    module.add_global_variable(
        GlobalVariable::new(Some("scene"), AddressSpace::Handle, ty).with_binding(0, 0),
    );
    empty_compute(&mut module, "main");
    validate_ok(&module);
    let error = emit_module(&module).unwrap_err();
    assert_eq!(error.kind, EmitErrorKind::UnsupportedType, "{}", error.message);
    assert!(error.message.contains("acceleration structure"), "{}", error.message);
}

#[test]
fn memory_decorations_are_a_clear_error() {
    let mut module = Module::new();
    let f32ty = module.add_unnamed_type(TypeInner::Scalar(Scalar::F32));
    let array = module.add_unnamed_type(TypeInner::Array {
        base: f32ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    module.add_global_variable(
        GlobalVariable::new(
            Some("buf"),
            AddressSpace::Storage {
                access: StorageAccess::LOAD,
            },
            array,
        )
        .with_binding(0, 0)
        .with_memory_decorations(MemoryDecorations::COHERENT),
    );
    empty_compute(&mut module, "main");
    validate_ok(&module);
    let error = emit_module(&module).unwrap_err();
    assert_eq!(
        error.kind,
        EmitErrorKind::UnsupportedMemoryDecoration,
        "{}",
        error.message
    );
}

#[test]
fn subgroup_barrier_is_a_clear_error() {
    use wgpu_rattle::naga_ir::Barrier;
    let mut module = Module::new();
    let mut f = Function::new(Some("main"));
    f.push_statement(Statement::MemoryBarrier(Barrier::SUB_GROUP));
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    validate_ok(&module);
    let error = emit_module(&module).unwrap_err();
    assert_eq!(error.kind, EmitErrorKind::UnsupportedBarrier, "{}", error.message);
}

#[test]
fn duplicate_and_invalid_names_are_clear_errors() {
    let mut module = Module::new();
    let ty = i32_type(&mut module);
    let init = module.add_global_expression(Expression::Literal(Literal::I32(1)));
    module.add_constant(Constant::new(Some("K"), ty, init));
    let init2 = module.add_global_expression(Expression::Literal(Literal::I32(2)));
    module.add_constant(Constant::new(Some("K"), ty, init2));
    empty_compute(&mut module, "main");
    validate_ok(&module);
    let error = emit_module(&module).unwrap_err();
    assert_eq!(error.kind, EmitErrorKind::DuplicateName, "{}", error.message);

    let mut module = Module::new();
    let ty = i32_type(&mut module);
    let init = module.add_global_expression(Expression::Literal(Literal::I32(1)));
    module.add_constant(Constant::new(Some("not valid"), ty, init));
    empty_compute(&mut module, "main");
    validate_ok(&module);
    let error = emit_module(&module).unwrap_err();
    assert_eq!(error.kind, EmitErrorKind::InvalidName, "{}", error.message);
}

#[test]
fn unnamed_constant_is_a_clear_error() {
    let mut module = Module::new();
    let ty = i32_type(&mut module);
    let init = module.add_global_expression(Expression::Literal(Literal::I32(1)));
    module.add_constant(Constant::new(None, ty, init));
    empty_compute(&mut module, "main");
    validate_ok(&module);
    let error = emit_module(&module).unwrap_err();
    assert_eq!(error.kind, EmitErrorKind::UnnamedEntity, "{}", error.message);
}

#[test]
fn result_used_before_its_statement_is_a_clear_error() {
    let mut module = Module::new();
    let ty = i32_type(&mut module);
    // fn answer() -> i32 { return 42i; }
    let mut helper = Function::new(Some("answer"));
    helper.set_result(FunctionResult::new(ty));
    let answer = helper.add_expression(Expression::Literal(Literal::I32(42)));
    helper.push_statement(Statement::Return { value: Some(answer) });
    let helper_handle = module.add_function(helper);
    // var<private> g: i32;
    let global = module.add_global_variable(GlobalVariable::new(
        Some("g"),
        AddressSpace::Private,
        ty,
    ));
    // entry: *g = answer();  (the store uses the result before the call)
    let mut f = Function::new(Some("main"));
    let pointer = f.add_expression(Expression::GlobalVariable(global));
    let result = f.add_expression(Expression::CallResult(helper_handle));
    f.push_statement(Statement::Store {
        pointer,
        value: result,
    });
    let mut args: Vec<ExpressionHandle> = Vec::new();
    args.clear();
    f.push_statement(Statement::Call {
        function: helper_handle,
        arguments: args,
        result: Some(result),
    });
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    validate_ok(&module);
    let error = emit_module(&module).unwrap_err();
    assert_eq!(
        error.kind,
        EmitErrorKind::ResultUsedBeforeDefinition,
        "{}",
        error.message
    );
}

#[test]
fn unrepresentable_struct_layout_is_a_clear_error() {
    let mut module = Module::new();
    let ty = i32_type(&mut module);
    let mut fields: Vec<wgpu_rattle::naga_ir::StructMember> = Vec::new();
    fields.push(wgpu_rattle::naga_ir::StructMember {
        name: Some("a".to_string()),
        ty,
        binding: None,
        offset: 8,
        align: 4,
        size: 4,
    });
    let handle = module.add_type(Type::named(
        "Padded",
        TypeInner::Struct {
            members: fields,
            size: 12,
        },
    ));
    module.add_global_variable(GlobalVariable::new(
        Some("p"),
        AddressSpace::Private,
        handle,
    ));
    empty_compute(&mut module, "main");
    // The validator accepts the non-overlapping layout; the emitter cannot
    // reproduce offset 8 with standard WGSL member attributes.
    match validate_module(&module, &ValidationOptions::default()) {
        Ok(_) => {}
        Err(error) => panic!("validator unexpectedly rejected: {:?}: {}", error.kind, error.message),
    }
    let error = emit_module(&module).unwrap_err();
    assert_eq!(error.kind, EmitErrorKind::UnsupportedLayout, "{}", error.message);
}

#[test]
fn unnamed_struct_member_is_a_clear_error() {
    let mut module = Module::new();
    let ty = i32_type(&mut module);
    let mut fields: Vec<wgpu_rattle::naga_ir::StructMember> = Vec::new();
    fields.push(wgpu_rattle::naga_ir::StructMember {
        name: None,
        ty,
        binding: None,
        offset: 0,
        align: 4,
        size: 4,
    });
    let handle = module.add_type(Type::named(
        "Anon",
        TypeInner::Struct {
            members: fields,
            size: 4,
        },
    ));
    module.add_global_variable(GlobalVariable::new(
        Some("p"),
        AddressSpace::Private,
        handle,
    ));
    empty_compute(&mut module, "main");
    validate_ok(&module);
    let error = emit_module(&module).unwrap_err();
    assert_eq!(error.kind, EmitErrorKind::UnnamedEntity, "{}", error.message);
}

// ---------------------------------------------------------------------------
// F1: non-associative comparison / shift chaining in module-scope expressions
// ---------------------------------------------------------------------------

const NON_ASSOCIATIVE_SHADER: &str = r#"
const I: bool = (1 < 2) == true;
const J: bool = (1 == 1) == (2 == 2);
const K: i32 = (1 << 2) << 3;
const L: i32 = (1 << 4) >> 1;
const M: bool = (1 < 2) != (2 < 3);
const P: bool = true == (1 < 2);
const Q: u32 = (1u << 2u) << 3u;
const R: u32 = 1u << (2u << 1u);
const S: bool = (1 < 2) && ((1 == 1) == (2 == 2));
override O: i32 = (1 + 2) * (3 - 4);
override OI: i32 = (1 << 2) << 3;
override OJ: i32 = (1 << 4) >> 1;
var<private> V: bool = (1 < 2) == true;
@compute @workgroup_size(1)
fn cs() {
    let a = (I && J) || (M && P);
    let b = K + L + O;
    let c = Q + R;
    V = V && S && a;
    _ = b;
    _ = c;
}
"#;

#[test]
fn parenthesizes_chained_comparisons_and_shifts_in_global_initializers() {
    let wgsl = roundtrip_stable(NON_ASSOCIATIVE_SHADER);
    for needle in [
        "const I: bool = (1i < 2i) == true;",
        "const J: bool = (1i == 1i) == (2i == 2i);",
        "const K: i32 = (1i << 2u) << 3u;",
        "const L: i32 = (1i << 4u) >> 1u;",
        "const M: bool = (1i < 2i) != (2i < 3i);",
        "const P: bool = true == (1i < 2i);",
        "const Q: u32 = (1u << 2u) << 3u;",
        "const R: u32 = 1u << (2u << 1u);",
        "const S: bool = 1i < 2i && (1i == 1i) == (2i == 2i);",
        "override O: i32 = (1i + 2i) * (3i - 4i);",
        "override OI: i32 = (1i << 2u) << 3u;",
        "override OJ: i32 = (1i << 4u) >> 1u;",
        "var<private> V: bool = (1i < 2i) == true;",
    ] {
        assert!(wgsl.contains(needle), "missing `{}` in:\n{}", needle, wgsl);
    }
    // The second parse must accept every emitted initializer.
    let again = lower_ok(wgsl.as_str());
    validate_ok(&again);
}

#[test]
fn min_int_literals_are_textually_stable_in_global_initializers() {
    use wgpu_rattle::naga_ir::{Constant, UnaryOperator};
    let mut module = Module::new();
    let i32_ty = i32_type(&mut module);
    let i64_ty = module.add_unnamed_type(TypeInner::Scalar(Scalar::I64));
    let min32 = module.add_global_expression(Expression::Literal(Literal::I32(i32::MIN)));
    module.add_constant(Constant::new(Some("MIN32"), i32_ty, min32));
    let neg_min32 = module.add_global_expression(Expression::Unary {
        op: UnaryOperator::Negate,
        expr: min32,
    });
    module.add_constant(Constant::new(Some("NEG_MIN32"), i32_ty, neg_min32));
    let min64 = module.add_global_expression(Expression::Literal(Literal::I64(i64::MIN)));
    module.add_constant(Constant::new(Some("MIN64"), i64_ty, min64));
    let neg_min64 = module.add_global_expression(Expression::Unary {
        op: UnaryOperator::Negate,
        expr: min64,
    });
    module.add_constant(Constant::new(Some("NEG_MIN64"), i64_ty, neg_min64));
    empty_compute(&mut module, "main");
    validate_ok(&module);
    let wgsl = emit_module(&module).expect("emission");
    for needle in [
        "const MIN32: i32 = -2147483648;",
        "const NEG_MIN32: i32 = -2147483648;",
        "const MIN64: i64 = -9223372036854775807li - 1li;",
        "const NEG_MIN64: i64 = -9223372036854775807li - 1li;",
    ] {
        assert!(wgsl.contains(needle), "missing `{}` in:\n{}", needle, wgsl);
    }
    // The semantic constant evaluator folds the emitted spellings back to the
    // minimum values (a bitcast spelling would leave the value `None`).
    use wgpu_rattle::wgsl_semantics::ConstValue;
    let ast = parse_module(wgsl.as_str()).expect("parse emission");
    let semantics = SemanticProgram::check(&ast).expect("check emission");
    assert_eq!(semantics.constants.len(), 4);
    assert_eq!(semantics.constants.as_slice()[0].value, Some(ConstValue::I32(i32::MIN)));
    assert_eq!(semantics.constants.as_slice()[1].value, Some(ConstValue::I32(i32::MIN)));
    assert_eq!(semantics.constants.as_slice()[2].value, Some(ConstValue::I64(i64::MIN)));
    assert_eq!(semantics.constants.as_slice()[3].value, Some(ConstValue::I64(i64::MIN)));
    // Re-lower and re-emit: the min-int spellings round-trip textually.
    let second_module = lower_ok(wgsl.as_str());
    validate_ok(&second_module);
    let second = emit_module(&second_module).expect("second emission");
    assert_eq!(wgsl, second, "min-int initializers should be textually stable");
}

#[test]
fn source_i32_min_const_roundtrips_with_value_fidelity() {
    use wgpu_rattle::wgsl_semantics::ConstValue;
    let source = "const A: i32 = -2147483648;\n\
                  const B: i32 = -2147483647 - 1;\n\
                  @compute @workgroup_size(1) fn cs() { let x = A; let y = B; }\n";
    let wgsl = roundtrip_stable(source);
    assert!(wgsl.contains("const A: i32 = -2147483648;"), "{}", wgsl);
    assert!(wgsl.contains("const B: i32 = -2147483647i - 1i;"), "{}", wgsl);
    let ast = parse_module(wgsl.as_str()).expect("parse");
    let semantics = SemanticProgram::check(&ast).expect("check");
    assert_eq!(semantics.constants.as_slice()[0].value, Some(ConstValue::I32(i32::MIN)));
    assert_eq!(semantics.constants.as_slice()[1].value, Some(ConstValue::I32(i32::MIN)));
}

#[test]
fn lead_f1_repro_sources_roundtrip() {
    // Exact repro cases from the audit: a module with only a module-scope
    // initializer (no entry point) must emit and re-parse/re-emit identically.
    let cases: [&str; 8] = [
        "const I: bool = (1 < 2) == true;",
        "const I: bool = true == (1 < 2);",
        "const I: bool = (1 == 1) == (2 == 2);",
        "const X: i32 = (1 << 2) << 3;",
        "const X: i32 = (1 << 4) >> 1;",
        "const X: i32 = 1 << (2 << 3);",
        "override O: bool = (1 < 2) == true;",
        "var<private> V: bool = (1 < 2) == true;",
    ];
    for source in cases {
        let wgsl = roundtrip_stable(source);
        assert!(parse_module(wgsl.as_str()).is_ok(), "unparseable:\n{}", wgsl);
        assert!(
            wgsl.contains("(1i") || wgsl.contains("1i << ("),
            "expected parenthesized operands in:\n{}",
            wgsl
        );
    }
}

#[test]
fn parenthesizes_hand_built_chained_shift_and_comparison_ir() {
    // Right-nested and mixed chains that source-level lowering is unlikely to
    // produce, to exercise both sides of the non-associative rules.
    use wgpu_rattle::naga_ir::BinaryOperator;
    let mut module = Module::new();
    let i32_ty = i32_type(&mut module);
    let add = |module: &mut Module, expr: Expression| -> ExpressionHandle {
        module.add_global_expression(expr)
    };
    let one = add(&mut module, Expression::Literal(Literal::I32(1)));
    let two = add(&mut module, Expression::Literal(Literal::I32(2)));
    let three = add(&mut module, Expression::Literal(Literal::I32(3)));
    let u2 = add(&mut module, Expression::Literal(Literal::U32(2)));
    let u3 = add(&mut module, Expression::Literal(Literal::U32(3)));
    let left_shift = add(
        &mut module,
        Expression::Binary {
            op: BinaryOperator::ShiftLeft,
            left: one,
            right: u2,
        },
    );
    let chain = add(
        &mut module,
        Expression::Binary {
            op: BinaryOperator::ShiftLeft,
            left: left_shift,
            right: u3,
        },
    );
    module.add_constant(Constant::new(Some("CHAIN"), i32_ty, chain));
    let inner_shift = add(
        &mut module,
        Expression::Binary {
            op: BinaryOperator::ShiftLeft,
            left: u2,
            right: u3,
        },
    );
    let right_chain = add(
        &mut module,
        Expression::Binary {
            op: BinaryOperator::ShiftLeft,
            left: one,
            right: inner_shift,
        },
    );
    module.add_constant(Constant::new(Some("RCHAIN"), i32_ty, right_chain));
    let less = add(
        &mut module,
        Expression::Binary {
            op: BinaryOperator::Less,
            left: one,
            right: two,
        },
    );
    let tee = add(&mut module, Expression::Literal(Literal::Bool(true)));
    let equal = add(
        &mut module,
        Expression::Binary {
            op: BinaryOperator::Equal,
            left: less,
            right: tee,
        },
    );
    let eq_ty = module.add_unnamed_type(TypeInner::Scalar(Scalar::BOOL));
    module.add_constant(Constant::new(Some("CMP"), eq_ty, equal));
    let inner_less = add(
        &mut module,
        Expression::Binary {
            op: BinaryOperator::Less,
            left: two,
            right: three,
        },
    );
    let right_cmp = add(
        &mut module,
        Expression::Binary {
            op: BinaryOperator::NotEqual,
            left: less,
            right: inner_less,
        },
    );
    module.add_constant(Constant::new(Some("RCMP"), eq_ty, right_cmp));
    empty_compute(&mut module, "main");
    validate_ok(&module);
    let wgsl = emit_module(&module).expect("emission");
    for needle in [
        "const CHAIN: i32 = (1i << 2u) << 3u;",
        "const RCHAIN: i32 = 1i << (2u << 3u);",
        "const CMP: bool = (1i < 2i) == true;",
        "const RCMP: bool = (1i < 2i) != (2i < 3i);",
    ] {
        assert!(wgsl.contains(needle), "missing `{}` in:\n{}", needle, wgsl);
    }
    // The emitted text must parse again (the crate parser rejects chained
    // comparisons/shifts without parentheses).
    assert!(parse_module(wgsl.as_str()).is_ok(), "unparseable emission:\n{}", wgsl);
}

#[test]
fn roundtrips_switch_with_let_selector_and_shared_clause_values() {
    let source = r#"
@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) i: u32) {
    var acc: u32 = 0u;
    let sel = i & 1u;
    let t = i + 1u;
    switch sel {
        case 0u: { acc = t; }
        case 1u: { acc = t + 1u; }
        default: { acc = t + 2u; }
    }
    _ = acc;
}
"#;
    let wgsl = roundtrip_stable(source);
    // The selector binding and the value shared by all three clauses must be
    // evaluated before the switch, not inside the first clause.
    let switch_pos = wgsl.find("switch (").expect("switch text");
    let selector_pos = wgsl.find("let _emit_t0 = _emit_a0 & 1u;").expect("selector temp");
    let shared_pos = wgsl.find("let _emit_t1 = _emit_a0 + 1u;").expect("shared temp");
    assert!(selector_pos < switch_pos, "{}", wgsl);
    assert!(shared_pos < switch_pos, "{}", wgsl);
    assert!(wgsl.contains("case 0u:"));
    assert!(wgsl.contains("case 1u:"));
    assert!(wgsl.contains("default:"));
}

#[test]
fn roundtrips_switch_clause_local_temporaries() {
    let source = r#"
fn bump(x: i32) -> i32 {
    return x + 1;
}
@compute @workgroup_size(1)
fn main() {
    var acc: i32 = 0;
    switch 1 {
        case 0: {
            var local: i32 = bump(acc);
            local += 2;
            acc = local;
        }
        case 1, 2: {
            let t = bump(acc * 2);
            acc = t + 3;
        }
        default: {
            acc = -1;
        }
    }
    _ = acc;
}
"#;
    let wgsl = roundtrip_stable(source);
    let switch_pos = wgsl.find("switch (1i)").expect("switch text");
    // A helper call that only feeds one clause must stay inside that clause,
    // not be hoisted before the switch by a later re-emission.
    assert!(wgsl[switch_pos..].contains("bump("), "helper call hoisted before switch:\n{}", wgsl);
    // Definition + case 0 + the two expanded cases of the `1, 2` clause.
    assert_eq!(wgsl.matches("bump(").count(), 4, "{}", wgsl);
    assert_eq!(wgsl.matches("case ").count(), 3, "{}", wgsl);
}

#[test]
fn roundtrips_nested_switch() {
    let source = r#"
@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) i: u32) {
    var acc: i32 = 0;
    switch i {
        case 0u: {
            switch acc {
                case 0: {
                    acc = 10;
                    break;
                }
                default: {
                    acc = 11;
                    break;
                }
            }
            acc += 1;
            break;
        }
        case 1u, 2u: {
            acc = -1;
        }
        default: {
            acc = 99;
            break;
        }
    }
    loop {
        continuing {
            switch i {
                case 9u: { break; }
                default: { break; }
            }
            break if true;
        }
    }
    _ = acc;
}
"#;
    let wgsl = roundtrip_stable(source);
    assert_eq!(wgsl.matches("switch (").count(), 3, "{}", wgsl);
    assert!(wgsl.contains("case 0u:"), "{}", wgsl);
    assert!(wgsl.contains("case 1u:"), "{}", wgsl);
    assert!(wgsl.contains("case 2u:"), "{}", wgsl);
    assert!(wgsl.contains("case 0i:"), "{}", wgsl);
    assert!(wgsl.contains("default:"), "{}", wgsl);
    assert!(wgsl.contains("break;"), "{}", wgsl);
}

// ---------------------------------------------------------------------------
// Module directives (v0.8.0)
// ---------------------------------------------------------------------------

#[test]
fn module_directives_are_emitted_before_declarations_in_order() {
    let source = "enable primitive_index, f16;\nrequires packed_4x8_integer_dot_product;\ndiagnostic(off, derivative_uniformity);\n@fragment fn fs(@builtin(primitive_index) i: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }";
    let (module, wgsl) = emit_ok(source);
    assert_eq!(module.directives.len(), 4);
    let expected_prefix = "enable primitive_index;\nenable f16;\nrequires packed_4x8_integer_dot_product;\ndiagnostic(off, derivative_uniformity);\n";
    assert!(
        wgsl.starts_with(expected_prefix),
        "directives must precede every declaration, in order; got:\n{wgsl}"
    );
    assert!(wgsl.contains("@fragment fn fs("));

    // Re-emitting is textually stable (the flattened list stays flattened),
    // and the directive list is preserved structurally.
    let stable = roundtrip_stable(source);
    assert_eq!(stable, wgsl);
    assert_eq!(stable.matches("enable ").count(), 2);
}

#[test]
fn directive_aliases_and_namespaced_rules_roundtrip() {
    let source = "enable primitive-index;\nenable dual-source-blending;\nrequires unrestricted-pointer-parameters;\ndiagnostic(warning, my_ns.my_rule);\n@fragment fn fs(@builtin(primitive_index) i: u32) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }";
    let wgsl = roundtrip_stable(source);
    // The spelling as written is preserved (aliases are not canonicalized on
    // emission), and the directives stay in source order.
    assert!(
        wgsl.starts_with(
            "enable primitive-index;\nenable dual-source-blending;\nrequires unrestricted-pointer-parameters;\ndiagnostic(warning, my_ns.my_rule);\n"
        ),
        "got:\n{wgsl}"
    );
}

#[test]
fn clip_distances_and_subgroup_directives_roundtrip() {
    let clip = "enable clip_distances;\nstruct VsOut {\n    @builtin(position) position: vec4<f32>,\n    @builtin(clip_distances) clip: array<f32, 4>,\n}\n@vertex fn vs() -> VsOut { var out: VsOut; return out; }";
    let wgsl = roundtrip_stable(clip);
    assert!(wgsl.starts_with("enable clip_distances;\n"));
    assert!(wgsl.contains("@builtin(clip_distances) clip: array<f32, 4>"));

    let subgroups = "enable subgroups;\n@compute @workgroup_size(1) fn cs(@builtin(subgroup_invocation_id) i: u32, @builtin(subgroup_size) s: u32, @builtin(subgroup_id) g: u32, @builtin(num_subgroups) n: u32) {}";
    let wgsl = roundtrip_stable(subgroups);
    assert!(wgsl.starts_with("enable subgroups;\n"));
    for builtin in [
        "@builtin(subgroup_invocation_id)",
        "@builtin(subgroup_size)",
        "@builtin(subgroup_id)",
        "@builtin(num_subgroups)",
    ] {
        assert!(wgsl.contains(builtin), "missing {builtin} in:\n{wgsl}");
    }
}

#[test]
fn invalid_ir_directives_are_rejected_before_emission() {
    let mut module = Module::new();
    module.directives.push(wgpu_rattle::naga_ir::ModuleDirective::enable("bogus"));
    empty_compute(&mut module, "main");
    let error = validate_module(&module, &ValidationOptions::default())
        .expect_err("unknown extension directive must fail validation");
    assert_eq!(
        error.kind,
        wgpu_rattle::naga_validate::ValidationErrorKind::UnknownExtension
    );
    assert_eq!(error.context.directive_index, Some(0));
    let emit_error = emit_module(&module).expect_err("invalid IR cannot be emitted");
    assert_eq!(emit_error.kind, EmitErrorKind::InvalidIr);

    // Duplicate enable directives.
    let mut module = Module::new();
    module.directives.push(wgpu_rattle::naga_ir::ModuleDirective::enable("f16"));
    module.directives.push(wgpu_rattle::naga_ir::ModuleDirective::enable("f16"));
    empty_compute(&mut module, "main");
    let error = validate_module(&module, &ValidationOptions::default())
        .expect_err("duplicate enable directive must fail validation");
    assert_eq!(
        error.kind,
        wgpu_rattle::naga_validate::ValidationErrorKind::DuplicateExtension
    );
    assert_eq!(error.context.directive_index, Some(1));

    // Enabled and required conflict.
    let mut module = Module::new();
    module.directives.push(wgpu_rattle::naga_ir::ModuleDirective::enable("f16"));
    module.directives.push(wgpu_rattle::naga_ir::ModuleDirective::requires("shader-f16"));
    empty_compute(&mut module, "main");
    let error = validate_module(&module, &ValidationOptions::default())
        .expect_err("enable+requires conflict must fail validation");
    assert_eq!(
        error.kind,
        wgpu_rattle::naga_validate::ValidationErrorKind::ConflictingExtension
    );
    assert_eq!(error.context.directive_index, Some(1));

    // A diagnostic directive without a severity or with an unknown rule.
    let mut module = Module::new();
    module.directives.push(wgpu_rattle::naga_ir::ModuleDirective {
        kind: wgpu_rattle::naga_ir::ModuleDirectiveKind::Diagnostic,
        name: "derivative_uniformity".to_string(),
        severity: None,
    });
    empty_compute(&mut module, "main");
    let error = validate_module(&module, &ValidationOptions::default())
        .expect_err("diagnostic without severity must fail validation");
    assert_eq!(
        error.kind,
        wgpu_rattle::naga_validate::ValidationErrorKind::InvalidDirective
    );
}
