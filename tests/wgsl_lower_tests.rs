//! Tests for the WGSL AST/semantic -> Naga-style IR lowering.
//!
//! Every test parses real WGSL text, runs the semantic checker, lowers the
//! result with [`wgsl_lower::lower_module`], and asserts on the IR structure:
//! types and layout, bindings, entry points, statement shapes, expression
//! arena ordering and handle validity.

use wgpu_rattle::naga_ir::{
    Arena, ArraySize, BinaryOperator, Binding, BuiltIn, Block, EntryPoint, Expression,
    ExpressionHandle, Function, FunctionHandle, GlobalVariable, ImageClass, ImageDimension,
    ImageQuery, Interpolation, Literal, LocalVariable, MathFunction, Module, Scalar, ScalarKind,
    ShaderStage, Statement, StorageAccess, StorageFormat, SwizzleComponent, TypeHandle, TypeInner,
    SwitchValue, UnaryOperator, VectorSize,
};
use wgpu_rattle::naga_validate::{validate_module, ValidationOptions};
use wgpu_rattle::wgsl_lower::{lower_module, LowerError, LowerErrorKind};
use wgpu_rattle::wgsl_parser::parse_module;
use wgpu_rattle::wgsl_semantics::SemanticProgram;

fn lower_ok(source: &str) -> Module {
    let ast = parse_module(source).expect("parse");
    let sem = SemanticProgram::check(&ast).expect("semantics");
    match lower_module(&ast, &sem) {
        Ok(module) => module,
        Err(err) => panic!("lowering failed: {:?}: {} (span {:?})", err.kind, err.message, err.span),
    }
}

fn validate_ok(module: &Module) {
    let options = ValidationOptions::new();
    match validate_module(module, &options) {
        Ok(_) => {}
        Err(err) => panic!("validator rejected lowered module: {:?}: {}", err.kind, err.message),
    }
}

fn lower_err(source: &str) -> LowerError {
    let ast = parse_module(source).expect("parse");
    let sem = SemanticProgram::check(&ast).expect("semantics");
    match lower_module(&ast, &sem) {
        Ok(_) => panic!("expected lowering to fail, but it succeeded"),
        Err(err) => err,
    }
}

fn type_of_global<'a>(module: &'a Module, name: &str) -> &'a TypeInner {
    let handle = module
        .find_global_variable(name)
        .unwrap_or_else(|| panic!("global `{name}` not found"));
    module
        .type_inner(module.global_variables.get(handle.index()).unwrap().ty)
        .expect("global type handle")
}

fn global_of<'a>(module: &'a Module, name: &str) -> &'a GlobalVariable {
    let handle = module
        .find_global_variable(name)
        .unwrap_or_else(|| panic!("global `{name}` not found"));
    module.global_variables.get(handle.index()).unwrap()
}

fn ep<'a>(module: &'a Module, name: &str, stage: ShaderStage) -> &'a EntryPoint {
    module
        .find_entry_point(name, stage)
        .unwrap_or_else(|| panic!("entry point `{name}` ({stage:?}) not found"))
}

fn helper<'a>(module: &'a Module, name: &str) -> &'a Function {
    let handle = module
        .find_function(name)
        .unwrap_or_else(|| panic!("helper function `{name}` not found"));
    module.functions.get(handle.index()).unwrap()
}

fn walk_block(block: &Block, visit: &mut dyn FnMut(&Statement)) {
    for statement in &block.body {
        visit(statement);
        match statement {
            Statement::Block(inner) => walk_block(inner, visit),
            Statement::If { accept, reject, .. } => {
                walk_block(accept, visit);
                walk_block(reject, visit);
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    walk_block(&case.body, visit);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                walk_block(body, visit);
                walk_block(continuing, visit);
            }
            _ => {}
        }
    }
}

fn count_statements(function: &Function, predicate: &dyn Fn(&Statement) -> bool) -> usize {
    let mut count = 0usize;
    walk_block(&function.body, &mut |statement| {
        if predicate(statement) {
            count += 1;
        }
    });
    count
}

// ---------------------------------------------------------------------------
// Generic IR well-formedness checks (the invariants from naga_ir's docs)
// ---------------------------------------------------------------------------

fn expression_operands(expression: &Expression) -> Vec<ExpressionHandle> {
    let mut out: Vec<ExpressionHandle> = Vec::new();
    match expression {
        Expression::Literal(_)
        | Expression::Constant(_)
        | Expression::Override(_)
        | Expression::ZeroValue(_)
        | Expression::FunctionArgument(_)
        | Expression::GlobalVariable(_)
        | Expression::LocalVariable(_)
        | Expression::CallResult(_)
        | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. } => {}
        Expression::Compose { components, .. } => {
            out.extend(components.iter().copied());
        }
        Expression::Access { base, index } => {
            out.push(*base);
            out.push(*index);
        }
        Expression::AccessIndex { base, .. } => out.push(*base),
        Expression::Splat { value, .. } => out.push(*value),
        Expression::Swizzle { vector, .. } => out.push(*vector),
        Expression::Load { pointer } => out.push(*pointer),
        Expression::ImageSample {
            image,
            sampler,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            ..
        } => {
            out.push(*image);
            out.push(*sampler);
            out.push(*coordinate);
            if let Some(h) = array_index {
                out.push(*h);
            }
            if let Some(h) = offset {
                out.push(*h);
            }
            match level {
                wgpu_rattle::naga_ir::SampleLevel::Exact(h)
                | wgpu_rattle::naga_ir::SampleLevel::Bias(h) => out.push(*h),
                wgpu_rattle::naga_ir::SampleLevel::Gradient { x, y } => {
                    out.push(*x);
                    out.push(*y);
                }
                _ => {}
            }
            if let Some(h) = depth_ref {
                out.push(*h);
            }
        }
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            out.push(*image);
            out.push(*coordinate);
            if let Some(h) = array_index {
                out.push(*h);
            }
            if let Some(h) = sample {
                out.push(*h);
            }
            if let Some(h) = level {
                out.push(*h);
            }
        }
        Expression::ImageQuery { image, query } => {
            out.push(*image);
            if let ImageQuery::Size { level: Some(h) } = query {
                out.push(*h);
            }
        }
        Expression::Unary { expr, .. } => out.push(*expr),
        Expression::Binary { left, right, .. } => {
            out.push(*left);
            out.push(*right);
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            out.push(*condition);
            out.push(*accept);
            out.push(*reject);
        }
        Expression::Derivative { expr, .. } => out.push(*expr),
        Expression::Relational { argument, .. } => out.push(*argument),
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            out.push(*arg);
            if let Some(h) = arg1 {
                out.push(*h);
            }
            if let Some(h) = arg2 {
                out.push(*h);
            }
            if let Some(h) = arg3 {
                out.push(*h);
            }
        }
        Expression::As { expr, .. } => out.push(*expr),
        Expression::Bitcast { expr, .. } => out.push(*expr),
        Expression::ArrayLength(pointer) => out.push(*pointer),
    }
    out
}

fn check_type(module: &Module, ty: &wgpu_rattle::naga_ir::Type) {
    let count = module.types.len();
    match &ty.inner {
        TypeInner::Array { base, stride, .. } => {
            assert!(base.index() < count, "array base handle out of range");
            assert!(*stride > 0, "array stride must be positive");
        }
        TypeInner::Pointer { base, .. } => {
            assert!(base.index() < count, "pointer base handle out of range");
        }
        TypeInner::Struct { members, size } => {
            assert!(!members.is_empty(), "struct must have members");
            let mut previous = 0u32;
            for member in members {
                assert!(member.ty.index() < count);
                assert!(member.align.is_power_of_two());
                assert!(member.offset >= previous, "struct member offsets must be non-decreasing");
                assert!(member.offset + member.size <= *size);
                previous = member.offset + member.size;
            }
            assert!(previous <= *size);
        }
        TypeInner::BindingArray { base, .. } => {
            assert!(base.index() < count);
        }
        _ => {}
    }
}

fn check_stmt(module: &Module, stmt: &Statement, expression_count: usize, function_count: usize) {
    let check_expr = |handle: ExpressionHandle| {
        assert!(
            handle.index() < expression_count,
            "statement references expression handle {} outside the {expression_count}-entry arena",
            handle.index()
        );
    };
    match stmt {
        Statement::Block(block) => {
            for s in &block.body {
                check_stmt(module, s, expression_count, function_count);
            }
        }
        Statement::If {
            condition,
            accept,
            reject,
        } => {
            check_expr(*condition);
            for s in &accept.body {
                check_stmt(module, s, expression_count, function_count);
            }
            for s in &reject.body {
                check_stmt(module, s, expression_count, function_count);
            }
        }
        Statement::Switch { selector, cases } => {
            check_expr(*selector);
            for case in cases {
                for s in &case.body.body {
                    check_stmt(module, s, expression_count, function_count);
                }
            }
        }
        Statement::Loop {
            body,
            continuing,
            break_if,
        } => {
            for s in &body.body {
                check_stmt(module, s, expression_count, function_count);
            }
            for s in &continuing.body {
                check_stmt(module, s, expression_count, function_count);
            }
            if let Some(h) = break_if {
                check_expr(*h);
            }
        }
        Statement::Return { value } => {
            if let Some(h) = value {
                check_expr(*h);
            }
        }
        Statement::Store { pointer, value } => {
            check_expr(*pointer);
            check_expr(*value);
        }
        Statement::ImageStore {
            image,
            coordinate,
            array_index,
            value,
        } => {
            check_expr(*image);
            check_expr(*coordinate);
            if let Some(h) = array_index {
                check_expr(*h);
            }
            check_expr(*value);
        }
        Statement::Atomic {
            pointer,
            value,
            result,
            ..
        } => {
            check_expr(*pointer);
            check_expr(*value);
            if let Some(h) = result {
                check_expr(*h);
            }
        }
        Statement::WorkGroupUniformLoad { pointer, result } => {
            check_expr(*pointer);
            check_expr(*result);
        }
        Statement::Call {
            function,
            arguments,
            result,
        } => {
            assert!(
                function.index() < function_count,
                "call target handle out of range"
            );
            for arg in arguments {
                check_expr(*arg);
            }
            if let Some(h) = result {
                check_expr(*h);
            }
        }
        Statement::Break
        | Statement::Continue
        | Statement::Kill
        | Statement::ControlBarrier(_)
        | Statement::MemoryBarrier(_) => {}
    }
}

fn check_function(module: &Module, function: &Function) {
    let type_count = module.types.len();
    let expression_count = function.expressions.len();
    let function_count = module.functions.len();
    for argument in &function.arguments {
        assert!(argument.ty.index() < type_count);
    }
    if let Some(result) = &function.result {
        assert!(result.ty.index() < type_count);
    }
    for local in function.local_variables.as_slice() {
        assert!(local.ty.index() < type_count);
        if let Some(h) = local.init {
            assert!(h.index() < expression_count, "local init handle out of range");
        }
    }
    for (index, expression) in function.expressions.as_slice().iter().enumerate() {
        for operand in expression_operands(expression) {
            assert!(
                operand.index() < index,
                "function expression {index} ({expression:?}) uses operand {} out of order",
                operand.index()
            );
        }
        if let Expression::Literal(literal) = expression {
            assert!(
                !literal.is_abstract(),
                "function arena must not contain abstract literal {literal:?}"
            );
        }
        match expression {
            Expression::CallResult(handle) => assert!(handle.index() < function_count),
            Expression::FunctionArgument(index) => {
                assert!((*index as usize) < function.arguments.len())
            }
            Expression::Constant(_) => {}
            _ => {}
        }
    }
    for named in &function.named_expressions {
        assert!(named.handle.index() < expression_count);
        assert_eq!(
            function.expression_name(named.handle),
            Some(named.name.as_str())
        );
    }
    for statement in &function.body.body {
        check_stmt(module, statement, expression_count, function_count);
    }
}

fn check_module_invariants(module: &Module) {
    let type_count = module.types.len();
    for ty in module.types.as_slice() {
        check_type(module, ty);
    }
    let global_expr_count = module.global_expressions.len();
    for (index, expression) in module.global_expressions.as_slice().iter().enumerate() {
        for operand in expression_operands(expression) {
            assert!(
                operand.index() < index,
                "global expression {index} uses operand {} out of order",
                operand.index()
            );
        }
        if let Expression::Literal(literal) = expression {
            assert!(
                !literal.is_abstract(),
                "global arena must not contain abstract literal {literal:?}"
            );
        }
        match expression {
            Expression::Constant(handle) => {
                assert!(handle.index() < module.constants.len());
            }
            Expression::Override(handle) => {
                assert!(handle.index() < module.overrides.len());
            }
            Expression::GlobalVariable(handle) => {
                assert!(handle.index() < module.global_variables.len());
            }
            _ => {}
        }
    }
    for constant in module.constants.as_slice() {
        assert!(constant.ty.index() < type_count);
        assert!(constant.init.index() < global_expr_count);
    }
    for over in module.overrides.as_slice() {
        assert!(over.ty.index() < type_count);
        if let Some(h) = over.init {
            assert!(h.index() < global_expr_count);
        }
    }
    for variable in module.global_variables.as_slice() {
        assert!(variable.ty.index() < type_count);
        if let Some(h) = variable.init {
            assert!(h.index() < global_expr_count);
        }
    }
    for function in module.functions.as_slice() {
        check_function(module, function);
    }
    for entry in &module.entry_points {
        assert!(entry.name.len() > 0);
        check_function(module, &entry.function);
        if let Some(overrides) = &entry.workgroup_size_overrides {
            for slot in overrides {
                if let Some(h) = slot {
                    assert!(h.index() < global_expr_count);
                }
            }
        }
        match entry.stage {
            ShaderStage::Vertex | ShaderStage::Fragment => {
                assert_eq!(entry.workgroup_size, [0, 0, 0]);
                assert!(entry.workgroup_size_overrides.is_none());
            }
            ShaderStage::Compute => {
                assert!(!entry.workgroup_size_overrides.is_some() || entry.workgroup_size != [0, 0, 0]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Real shaders
// ---------------------------------------------------------------------------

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

#[test]
fn lowers_real_compute_shader() {
    let module = lower_ok(COMPUTE_SHADER);
    check_module_invariants(&module);

    assert_eq!(module.entry_points.len(), 1);
    assert!(module.functions.is_empty(), "compute shader has no helper functions");
    let entry = ep(&module, "simulate", ShaderStage::Compute);
    assert_eq!(entry.workgroup_size, [64, 1, 1]);
    assert!(entry.workgroup_size_overrides.is_none());

    let function = &entry.function;
    assert_eq!(function.name.as_deref(), Some("simulate"));
    assert_eq!(function.arguments.len(), 1);
    assert_eq!(function.arguments[0].name.as_deref(), Some("global_id"));
    assert_eq!(function.arguments[0].binding, Some(Binding::BuiltIn(BuiltIn::GlobalInvocationId)));
    assert!(function.result.is_none());

    let gid_ty = module.type_inner(function.arguments[0].ty).unwrap();
    assert_eq!(
        gid_ty,
        &TypeInner::Vector {
            size: VectorSize::Tri,
            scalar: Scalar::U32
        }
    );

    // Globals: storage runtime array and uniform struct with bindings.
    let particles = global_of(&module, "particles");
    assert_eq!(
        particles.space,
        wgpu_rattle::naga_ir::AddressSpace::Storage {
            access: StorageAccess::READ_WRITE_ATOMIC
        }
    );
    assert_eq!(particles.binding, Some(wgpu_rattle::naga_ir::ResourceBinding::new(0, 0)));
    match module.type_inner(particles.ty).unwrap() {
        TypeInner::Array {
            base,
            size: ArraySize::Dynamic,
            stride,
        } => {
            assert_eq!(*stride, 32);
            let base_ty = module.get_type(*base).unwrap();
            assert_eq!(base_ty.name.as_deref(), Some("Particle"));
            match &base_ty.inner {
                TypeInner::Struct { members, size } => {
                    assert_eq!(*size, 32);
                    assert_eq!(members[0].offset, 0);
                    assert_eq!(members[1].offset, 8);
                    assert_eq!(members[2].offset, 16);
                    assert_eq!(members[0].size, 8);
                    assert_eq!(members[2].size, 16);
                }
                other => panic!("expected Particle struct, got {other:?}"),
            }
        }
        other => panic!("expected runtime array for particles, got {other:?}"),
    }
    let params = global_of(&module, "params");
    assert_eq!(params.space, wgpu_rattle::naga_ir::AddressSpace::Uniform);
    assert_eq!(params.binding, Some(wgpu_rattle::naga_ir::ResourceBinding::new(0, 1)));
    match module.type_inner(params.ty).unwrap() {
        TypeInner::Struct { members, size } => {
            assert_eq!(*size, 8);
            assert_eq!(members[0].offset, 0);
            assert_eq!(members[1].offset, 4);
            assert_eq!(members[1].size, 4);
        }
        other => panic!("expected Params struct, got {other:?}"),
    }

    // Constants: `const` values are concrete and initialised in the global arena.
    let wg = module.find_type("Params");
    assert!(wg.is_some());
    let constants = module.constants.as_slice();
    assert_eq!(constants.len(), 2);
    assert_eq!(constants[0].name.as_deref(), Some("WORKGROUP_SIZE"));
    let ws_ty = module.type_inner(constants[0].ty).unwrap();
    assert_eq!(ws_ty, &TypeInner::Scalar(Scalar::U32));
    assert_eq!(
        module.get_global_expression(constants[0].init),
        Some(&Expression::Literal(Literal::U32(64)))
    );
    let pi_ty = module.type_inner(constants[1].ty).unwrap();
    assert_eq!(pi_ty, &TypeInner::Scalar(Scalar::F32));
    assert_eq!(
        module.get_global_expression(constants[1].init),
        Some(&Expression::Literal(Literal::F32(1.5707964)))
    );

    // Body structure: named expression, if/else, for/while/loop control flow.
    assert!(function.named_expressions.len() >= 5);
    assert!(function.lookup_named_expression("index").is_some());
    assert!(function.lookup_named_expression("flag").is_some());
    assert!(function.lookup_named_expression("bumped").is_some());
    assert!(count_statements(function, &|s| matches!(s, Statement::If { .. })) >= 3);
    assert!(count_statements(function, &|s| matches!(s, Statement::Loop { .. })) >= 3);
    assert!(count_statements(
        function,
        &|s| matches!(s, Statement::Loop { break_if: Some(_), .. })
    ) >= 1);
    assert!(count_statements(
        function,
        &|s| matches!(s, Statement::Loop { continuing, .. } if !continuing.body.is_empty())
    ) >= 2);
    assert!(count_statements(function, &|s| matches!(s, Statement::Break)) >= 1);
    assert!(count_statements(function, &|s| matches!(s, Statement::Continue)) >= 1);
    assert!(count_statements(function, &|s| matches!(s, Statement::Store { .. })) >= 4);
    assert!(count_statements(function, &|s| matches!(s, Statement::Return { value: None })) >= 1);

    // Local variables: initializers are explicit stores; LocalVariable::init is None.
    assert!(function.local_variables.len() >= 4);
    for local in function.local_variables.as_slice() {
        assert!(local.init.is_none());
    }
    let mut zero_stores = 0usize;
    let mut stores = 0usize;
    for statement in function.body.body.iter() {
        if let Statement::Store { value, .. } = statement {
            stores += 1;
            if let Some(Expression::ZeroValue(_)) = function.get_expression(*value) {
                zero_stores += 1;
            }
        }
    }
    assert!(stores >= 1);
    let _ = zero_stores;

    // Expression variety: swizzles, logical ops, constructors, shifts, index/member.
    let mut has_compose = false;
    let mut has_shift = false;
    let mut has_logical_or = false;
    let mut has_logical_and = false;
    let mut has_access = false;
    let mut has_access_index = false;
    let mut has_math_cast = false;
    for expression in function.expressions.as_slice() {
        match expression {
            Expression::Splat { .. } => {}
            Expression::Compose { .. } => has_compose = true,
            Expression::Binary {
                op: BinaryOperator::ShiftLeft,
                ..
            } => has_shift = true,
            Expression::Binary {
                op: BinaryOperator::LogicalOr,
                ..
            } => has_logical_or = true,
            Expression::Binary {
                op: BinaryOperator::LogicalAnd,
                ..
            } => has_logical_and = true,
            Expression::Access { .. } => has_access = true,
            Expression::AccessIndex { .. } => has_access_index = true,
            Expression::As { .. } => has_math_cast = true,
            _ => {}
        }
    }
    assert!(has_compose);
    assert!(has_shift);
    assert!(has_logical_or);
    assert!(has_logical_and);
    assert!(has_access);
    assert!(has_access_index);
    assert!(has_math_cast, "f32(i) conversion is an As expression");
}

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

#[test]
fn lowers_vertex_fragment_shader_with_struct_io() {
    let module = lower_ok(VERTEX_FRAGMENT_SHADER);
    check_module_invariants(&module);

    assert_eq!(module.entry_points.len(), 2);
    assert_eq!(module.entry_points[0].name, "vs_main");
    assert_eq!(module.entry_points[0].stage, ShaderStage::Vertex);
    assert_eq!(module.entry_points[1].name, "fs_main");
    assert_eq!(module.entry_points[1].stage, ShaderStage::Fragment);
    assert!(module.functions.is_empty());
    assert!(module.find_entry_point("vs_main", ShaderStage::Vertex).is_some());
    assert!(module.find_entry_point("vs_main", ShaderStage::Fragment).is_none());

    // Vertex stage: struct input/output, bindings on struct members.
    let vs = ep(&module, "vs_main", ShaderStage::Vertex);
    assert_eq!(vs.workgroup_size, [0, 0, 0]);
    assert!(vs.workgroup_size_overrides.is_none());
    assert_eq!(vs.function.arguments.len(), 1);
    assert_eq!(vs.function.arguments[0].name.as_deref(), Some("input"));
    assert_eq!(vs.function.arguments[0].binding, None);
    let input_ty = module.get_type(vs.function.arguments[0].ty).unwrap();
    assert_eq!(input_ty.name.as_deref(), Some("VertexInput"));
    match &input_ty.inner {
        TypeInner::Struct { members, size } => {
            assert_eq!(*size, 48);
            assert_eq!(
                members[0].binding,
                Some(Binding::Location {
                    location: 0,
                    interpolation: Some(Interpolation::Perspective),
                    sampling: None,
                    blend_src: None
                })
            );
            assert_eq!(members[0].offset, 0);
            assert_eq!(members[1].offset, 16);
            assert_eq!(members[2].offset, 32);
            match &members[2].binding {
                Some(Binding::Location { location: 2, .. }) => {}
                ref other => panic!("expected @location(2) on uv, got {other:?}"),
            }
        }
        other => panic!("expected VertexInput struct, got {other:?}"),
    }
    let vs_result = vs.function.result.as_ref().expect("vertex output");
    assert_eq!(vs_result.binding, None, "struct IO result carries no direct binding");
    let output_ty = module.get_type(vs_result.ty).unwrap();
    assert_eq!(output_ty.name.as_deref(), Some("VertexOutput"));
    match &output_ty.inner {
        TypeInner::Struct { members, size } => {
            assert_eq!(*size, 48);
            assert_eq!(
                members[0].binding,
                Some(Binding::BuiltIn(BuiltIn::Position { invariant: false }))
            );
            assert_eq!(members[0].offset, 0);
            assert_eq!(members[1].offset, 16);
            assert_eq!(members[2].offset, 32);
        }
        other => panic!("expected VertexOutput struct, got {other:?}"),
    }

    // Fragment stage: result binding and sampled texture expression.
    let fs = ep(&module, "fs_main", ShaderStage::Fragment);
    assert_eq!(fs.workgroup_size, [0, 0, 0]);
    assert_eq!(fs.function.arguments.len(), 1);
    assert_eq!(fs.function.arguments[0].binding, None);
    let fs_result = fs.function.result.as_ref().expect("fragment output");
    assert_eq!(
        fs_result.binding,
        Some(Binding::Location {
            location: 0,
            interpolation: Some(Interpolation::Perspective),
            sampling: None,
            blend_src: None
        })
    );
    let mut image_samples = 0usize;
    let mut swizzles = 0usize;
    let mut kills = 0usize;
    for expression in fs.function.expressions.as_slice() {
        if let Expression::ImageSample {
            gather, coordinate, ..
        } = expression
        {
            image_samples += 1;
            assert!(gather.is_none());
            // coordinate is `input.uv`, an AccessIndex of the input struct.
            match fs.function.get_expression(*coordinate) {
                Some(Expression::AccessIndex { index, .. }) => assert_eq!(*index, 1),
                other => panic!("expected input.uv access, got {other:?}"),
            }
        }
        if let Expression::Swizzle { size, .. } = expression {
            swizzles += 1;
            assert_eq!(*size, VectorSize::Tri);
        }
    }
    assert_eq!(image_samples, 1);
    assert_eq!(swizzles, 1);
    walk_block(&fs.function.body, &mut |statement| {
        if let Statement::Kill = statement {
            kills += 1;
        }
    });
    assert_eq!(kills, 1);
    assert!(fs.function.lookup_named_expression("base_color").is_some());
    assert!(fs.function.lookup_named_expression("lighting").is_some());

    // Globals: uniform struct, texture handle, sampler handle.
    let uniforms = global_of(&module, "uniforms");
    assert_eq!(uniforms.space, wgpu_rattle::naga_ir::AddressSpace::Uniform);
    assert_eq!(uniforms.binding, Some(wgpu_rattle::naga_ir::ResourceBinding::new(0, 0)));
    let tex = global_of(&module, "diffuse_texture");
    assert_eq!(tex.space, wgpu_rattle::naga_ir::AddressSpace::Handle);
    assert_eq!(tex.binding, Some(wgpu_rattle::naga_ir::ResourceBinding::new(1, 0)));
    match type_of_global(&module, "diffuse_texture") {
        TypeInner::Image {
            dim: ImageDimension::D2,
            arrayed: false,
            class: ImageClass::Sampled {
                kind: ScalarKind::Float,
                multi: false,
            },
        } => {}
        other => panic!("unexpected texture type {other:?}"),
    }
    let sampler = global_of(&module, "diffuse_sampler");
    assert_eq!(sampler.space, wgpu_rattle::naga_ir::AddressSpace::Handle);
    assert_eq!(
        module.type_inner(sampler.ty),
        Some(&TypeInner::Sampler { comparison: false })
    );

    // Matrix type present and used by matrix * vector multiplications.
    let mut matrix_types = 0usize;
    for ty in module.types.as_slice() {
        if let TypeInner::Matrix {
            columns: VectorSize::Quad,
            rows: VectorSize::Quad,
            scalar: Scalar::F32,
        } = ty.inner
        {
            matrix_types += 1;
        }
    }
    assert_eq!(matrix_types, 1, "mat4x4<f32> is lowered once and reused");
    let mut matrix_multiplies = 0usize;
    for function in [&vs.function, &fs.function] {
        for expression in function.expressions.as_slice() {
            if let Expression::Binary {
                op: BinaryOperator::Multiply,
                ..
            } = expression
            {
                matrix_multiplies += 1;
            }
        }
    }
    assert!(matrix_multiplies >= 3);
}

// ---------------------------------------------------------------------------
// Constants, overrides, arrays and global initializers
// ---------------------------------------------------------------------------

const OVERRIDE_SHADER: &str = r#"
const N = 4;
const M: u32 = N * 2u;
override K: u32;
override J: u32 = 8u;
const SCALE: f32 = 0.5;
const SUM = SCALE + 1.0;
const VEC = vec2<f32>(SCALE, SUM);
struct Params { scale: f32, bias: f32 }
var<private> params: Params = Params(SCALE, SUM);
var<private> p: array<u32, J>;
var<workgroup> tile: array<f32, K>;
var<private> gv = 1.0;
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
@compute @workgroup_size(K, 2)
fn main(@builtin(local_invocation_index) li: u32) {
    tile[li] = params.scale * VEC.x;
    data[li] = tile[li] + f32(M) + f32(J);
    _ = p[0];
    _ = gv;
}
"#;

#[test]
fn lowers_constants_overrides_and_global_initializers() {
    let module = lower_ok(OVERRIDE_SHADER);
    check_module_invariants(&module);

    assert_eq!(module.constants.len(), 5);
    assert_eq!(module.overrides.len(), 2);
    let over_k = module.overrides.get(0).unwrap();
    assert_eq!(over_k.name.as_deref(), Some("K"));
    assert!(over_k.init.is_none());
    assert_eq!(module.type_inner(over_k.ty), Some(&TypeInner::Scalar(Scalar::U32)));
    let over_j = module.overrides.get(1).unwrap();
    assert_eq!(over_j.name.as_deref(), Some("J"));
    let j_init = over_j.init.expect("J has a default");
    assert_eq!(
        module.get_global_expression(j_init),
        Some(&Expression::Literal(Literal::U32(8)))
    );

    // `K` gives a Pending array size referring to the unresolved override.
    let tile = global_of(&module, "tile");
    assert_eq!(tile.space, wgpu_rattle::naga_ir::AddressSpace::WorkGroup);
    assert_eq!(tile.binding, None);
    match module.type_inner(tile.ty).unwrap() {
        TypeInner::Array {
            base,
            size: ArraySize::Pending(handle),
            stride,
        } => {
            assert_eq!(handle.raw(), 0);
            assert_eq!(*stride, 4);
            assert_eq!(module.type_inner(*base), Some(&TypeInner::Scalar(Scalar::F32)));
        }
        other => panic!("expected override-sized array for tile, got {other:?}"),
    }

    // `J` has a default, so the semantic checker folded it to a constant size.
    let p = global_of(&module, "p");
    match module.type_inner(p.ty).unwrap() {
        TypeInner::Array {
            size: ArraySize::Constant(8),
            stride,
            ..
        } => assert_eq!(*stride, 4),
        other => panic!("expected fixed array<u32, 8> for p, got {other:?}"),
    }

    // Private initializers are global expressions, including a struct compose.
    let params = global_of(&module, "params");
    let init = params.init.expect("params initializer");
    match module.get_global_expression(init).unwrap() {
        Expression::Compose { ty, components } => {
            assert_eq!(*ty, params.ty);
            assert_eq!(components.len(), 2);
        }
        other => panic!("expected Compose for params, got {other:?}"),
    }
    let gv = global_of(&module, "gv");
    assert_eq!(
        module.get_global_expression(gv.init.expect("gv init")),
        Some(&Expression::Literal(Literal::F32(1.0)))
    );

    // Constants are initialized in dependency order: N before M before VEC.
    let constants = module.constants.as_slice();
    let n_init = constants[0].init;
    let m_init = constants[1].init;
    let vec_init = constants[4].init;
    assert!(n_init.index() < m_init.index());
    assert!(m_init.index() < vec_init.index());
    match module.get_global_expression(n_init) {
        Some(Expression::Literal(Literal::I32(4))) => {}
        other => panic!("N should be a concrete I32 literal, got {other:?}"),
    }
    let mut m_uses_n = false;
    match module.get_global_expression(m_init) {
        Some(Expression::Binary {
            op: BinaryOperator::Multiply,
            left,
            ..
        }) => {
            if let Some(Expression::As { expr, target }) =
                module.get_global_expression(*left)
            {
                assert_eq!(*target, Scalar::U32);
                if let Some(Expression::Constant(handle)) =
                    module.get_global_expression(*expr)
                {
                    assert_eq!(handle.raw(), 0);
                    m_uses_n = true;
                }
            }
        }
        other => panic!("M init should be a multiply, got {other:?}"),
    }
    assert!(m_uses_n, "M converts the abstract constant N to u32");
    match module.get_global_expression(vec_init) {
        Some(Expression::Compose { components, .. }) => {
            assert_eq!(components.len(), 2);
            // Components are references to SCALE and SUM constants.
            let mut saw_scale = false;
            let mut saw_sum = false;
            for component in components {
                if let Some(Expression::Constant(handle)) =
                    module.get_global_expression(*component)
                {
                    if handle.raw() == 2 {
                        saw_scale = true;
                    }
                    if handle.raw() == 3 {
                        saw_sum = true;
                    }
                }
            }
            assert!(saw_scale && saw_sum);
        }
        other => panic!("VEC init should be a Compose, got {other:?}"),
    }

    // Workgroup size: K is override-dependent; y = 2 is static.
    let entry = ep(&module, "main", ShaderStage::Compute);
    assert_eq!(entry.workgroup_size, [1, 2, 1]);
    let overrides = entry
        .workgroup_size_overrides
        .expect("workgroup size has an override dimension");
    let x_handle = overrides[0].expect("x dimension is override-dependent");
    assert!(overrides[1].is_none());
    assert!(overrides[2].is_none());
    match module.get_global_expression(x_handle) {
        Some(Expression::Override(handle)) => assert_eq!(handle.raw(), 0),
        other => panic!("x override expression should be Override(K), got {other:?}"),
    }

    // All entry point args are builtins; body has stores and const operands.
    assert_eq!(entry.function.arguments.len(), 1);
    assert_eq!(
        entry.function.arguments[0].binding,
        Some(Binding::BuiltIn(BuiltIn::LocalInvocationIndex))
    );
    assert!(module.find_function("main").is_none());
}

#[test]
fn lowers_workgroup_size_forms() {
    // Constant-folded expression: @workgroup_size(W * 2u, H) with defaults.
    let module = lower_ok(
        r#"
        const W: u32 = 16u;
        override H: u32 = 2u;
        @compute @workgroup_size(W * 2u, H) fn main() {}
        "#,
    );
    check_module_invariants(&module);
    let entry = ep(&module, "main", ShaderStage::Compute);
    assert_eq!(entry.workgroup_size, [32, 2, 1]);
    assert!(entry.workgroup_size_overrides.is_none());

    // Override-dependent expression: @workgroup_size(X * 2u, 4).
    let module = lower_ok(
        r#"
        override X: u32;
        @compute @workgroup_size(X * 2u, 4) fn main() {}
        "#,
    );
    check_module_invariants(&module);
    let entry = ep(&module, "main", ShaderStage::Compute);
    assert_eq!(entry.workgroup_size, [1, 4, 1]);
    let overrides = entry.workgroup_size_overrides.expect("override dims");
    assert!(overrides[0].is_some());
    assert!(overrides[1].is_none());
    assert!(overrides[2].is_none());
    let handle = overrides[0].unwrap();
    match module.get_global_expression(handle) {
        Some(Expression::Binary {
            op: BinaryOperator::Multiply,
            left,
            right,
        }) => {
            assert!(matches!(
                module.get_global_expression(*left),
                Some(Expression::Override(_))
            ));
            assert!(matches!(
                module.get_global_expression(*right),
                Some(Expression::Literal(Literal::U32(2)))
            ));
        }
        other => panic!("expected X * 2u override expression, got {other:?}"),
    }
    // The override expression is in the global arena, not the function arena.
    assert_eq!(entry.function.expressions.len(), 0);

    // Default y/z to 1 for a single-argument workgroup size.
    let module = lower_ok("@compute @workgroup_size(8) fn main() {}");
    assert_eq!(ep(&module, "main", ShaderStage::Compute).workgroup_size, [8, 1, 1]);
}

// ---------------------------------------------------------------------------
// Type lowering (scalars, containers, pointers, textures, binding arrays)
// ---------------------------------------------------------------------------

const TYPE_SHADER: &str = r#"
struct Inner { a: f32 }
struct S {
    @align(16) a: f32,
    @size(32) b: vec3<f32>,
    c: array<vec2<f32>, 2>,
    d: Inner,
    e: mat2x3<f32>,
}
struct Dyn { count: u32, data: array<f32> }
struct Atomics { counter: atomic<u32> }
@group(0) @binding(0) var<uniform> u: S;
@group(0) @binding(1) var<storage, read_write> d: Dyn;
@group(0) @binding(2) var<storage, read_write> at: Atomics;
@group(0) @binding(3) var<storage, read_write> sdata: f32;
@group(1) @binding(0) var t2: texture_2d<f32>;
@group(1) @binding(1) var t3: texture_3d<i32>;
@group(1) @binding(2) var tca: texture_cube_array<u32>;
@group(1) @binding(3) var td: texture_depth_2d;
@group(1) @binding(4) var tm: texture_multisampled_2d<f32>;
@group(1) @binding(5) var tst: texture_storage_2d<rgba8unorm, write>;
@group(1) @binding(6) var text: texture_external;
@group(1) @binding(7) var s: sampler;
@group(1) @binding(8) var cs: sampler_comparison;
@group(2) @binding(0) var ba: binding_array<texture_2d<f32>, 4>;
var<private> vf16: f16;
var<private> vf64: f64;
var<private> vi64: i64;
var<private> vu64: u64;
var<workgroup> wg_atomic: atomic<u32>;
var<private> pa: array<f32, 4>;
fn helper_function(p: ptr<function, f32>) -> f32 { return *p; }
fn helper_storage(p: ptr<storage, f32, read_write>) -> f32 { return *p; }
@compute @workgroup_size(1)
fn main() {
    var x: f32 = 1.0;
    let y = helper_function(&x);
    let z = helper_storage(&sdata);
    _ = y;
    _ = z;
}
"#;

#[test]
fn lowers_type_forms_and_layouts() {
    let ast = parse_module(TYPE_SHADER).expect("parse");
    let sem = SemanticProgram::check(&ast).expect("semantics");
    let module = lower_module(&ast, &sem).expect("lower");
    check_module_invariants(&module);

    // Struct layout agrees with the semantic layout, including @align/@size.
    let s_handle = module.find_type("S").expect("S type");
    let s_sem = sem.struct_by_name("S").expect("semantic S");
    let s_ty = module.get_type(s_handle).unwrap();
    match &s_ty.inner {
        TypeInner::Struct { members, size } => {
            assert_eq!(members.len(), s_sem.members.len());
            assert_eq!(*size, s_sem.layout.as_ref().unwrap().size.unwrap());
            for i in 0..members.len() {
                assert_eq!(members[i].name.as_deref(), Some(s_sem.members[i].name.as_str()));
                assert_eq!(members[i].offset, s_sem.members[i].offset.unwrap());
                assert_eq!(members[i].align, s_sem.members[i].align.unwrap());
                assert_eq!(members[i].size, s_sem.members[i].size.unwrap());
                assert_eq!(members[i].ty, module.find_type(&sem.type_name(&s_sem.members[i].ty)).unwrap_or(members[i].ty));
            }
            assert_eq!(members[0].offset, 0);
            assert_eq!(members[0].align, 16);
            assert_eq!(members[1].offset, 16);
            assert_eq!(members[1].size, 32);
            assert_eq!(members[2].offset, 48);
            assert_eq!(members[3].offset, 64);
            assert_eq!(members[4].offset, 80);
            assert_eq!(*size, 112);
        }
        other => panic!("S should be a struct, got {other:?}"),
    }

    // Runtime-sized trailing array: struct size is the offset of the last
    // member, the dynamic array keeps stride 4 and the member size is 0.
    let dyn_handle = module.find_type("Dyn").expect("Dyn type");
    match &module.get_type(dyn_handle).unwrap().inner {
        TypeInner::Struct { members, size } => {
            assert_eq!(*size, 4);
            assert_eq!(members[0].offset, 0);
            assert_eq!(members[1].offset, 4);
            assert_eq!(members[1].size, 0);
            match module.type_inner(members[1].ty) {
                Some(TypeInner::Array {
                    size: ArraySize::Dynamic,
                    stride: 4,
                    ..
                }) => {}
                other => panic!("Dyn.data should be a runtime-sized array, got {other:?}"),
            }
        }
        other => panic!("Dyn should be a struct, got {other:?}"),
    }
    match type_of_global(&module, "d") {
        TypeInner::Struct { .. } => {}
        other => panic!("d should be Dyn, got {other:?}"),
    }
    match type_of_global(&module, "at") {
        TypeInner::Struct { members, .. } => {
            assert_eq!(module.type_inner(members[0].ty), Some(&TypeInner::Atomic(Scalar::U32)));
        }
        other => panic!("at should be Atomics, got {other:?}"),
    }

    // Scalar extension types and atomics.
    assert_eq!(type_of_global(&module, "vf16"), &TypeInner::Scalar(Scalar::F16));
    assert_eq!(type_of_global(&module, "vf64"), &TypeInner::Scalar(Scalar::F64));
    assert_eq!(type_of_global(&module, "vi64"), &TypeInner::Scalar(Scalar::I64));
    assert_eq!(type_of_global(&module, "vu64"), &TypeInner::Scalar(Scalar::U64));
    assert_eq!(
        type_of_global(&module, "wg_atomic"),
        &TypeInner::Atomic(Scalar::U32)
    );
    match type_of_global(&module, "pa") {
        TypeInner::Array {
            size: ArraySize::Constant(4),
            stride: 4,
            ..
        } => {}
        other => panic!("pa should be array<f32,4>, got {other:?}"),
    }

    // Textures: dimension, arrayedness, class, storage format/access.
    let expect_image = |name: &str, expected: TypeInner| {
        assert_eq!(type_of_global(&module, name), &expected, "texture {name}");
    };
    expect_image(
        "t2",
        TypeInner::Image {
            dim: ImageDimension::D2,
            arrayed: false,
            class: ImageClass::Sampled {
                kind: ScalarKind::Float,
                multi: false,
            },
        },
    );
    expect_image(
        "t3",
        TypeInner::Image {
            dim: ImageDimension::D3,
            arrayed: false,
            class: ImageClass::Sampled {
                kind: ScalarKind::Sint,
                multi: false,
            },
        },
    );
    expect_image(
        "tca",
        TypeInner::Image {
            dim: ImageDimension::Cube,
            arrayed: true,
            class: ImageClass::Sampled {
                kind: ScalarKind::Uint,
                multi: false,
            },
        },
    );
    expect_image(
        "td",
        TypeInner::Image {
            dim: ImageDimension::D2,
            arrayed: false,
            class: ImageClass::Depth { multi: false },
        },
    );
    expect_image(
        "tm",
        TypeInner::Image {
            dim: ImageDimension::D2,
            arrayed: false,
            class: ImageClass::Sampled {
                kind: ScalarKind::Float,
                multi: true,
            },
        },
    );
    expect_image(
        "tst",
        TypeInner::Image {
            dim: ImageDimension::D2,
            arrayed: false,
            class: ImageClass::Storage {
                format: StorageFormat::Rgba8Unorm,
                access: StorageAccess::STORE,
            },
        },
    );
    expect_image(
        "text",
        TypeInner::Image {
            dim: ImageDimension::D2,
            arrayed: false,
            class: ImageClass::External,
        },
    );
    assert_eq!(
        type_of_global(&module, "s"),
        &TypeInner::Sampler { comparison: false }
    );
    assert_eq!(
        type_of_global(&module, "cs"),
        &TypeInner::Sampler { comparison: true }
    );

    // Binding arrays: array of separate resources.
    match type_of_global(&module, "ba") {
        TypeInner::BindingArray {
            base,
            size: ArraySize::Constant(4),
        } => {
            match module.type_inner(*base) {
                Some(TypeInner::Image {
                    dim: ImageDimension::D2,
                    arrayed: false,
                    class: ImageClass::Sampled {
                        kind: ScalarKind::Float,
                        multi: false,
                    },
                }) => {}
                other => panic!("binding array element should be texture_2d<f32>, got {other:?}"),
            }
        }
        other => panic!("ba should be a binding array, got {other:?}"),
    }

    // Pointer parameter types: function and storage address spaces/access bits.
    let helper_function = helper(&module, "helper_function");
    match module.type_inner(helper_function.arguments[0].ty).unwrap() {
        TypeInner::Pointer {
            space: wgpu_rattle::naga_ir::AddressSpace::Function,
            base,
        } => {
            assert_eq!(module.type_inner(*base), Some(&TypeInner::Scalar(Scalar::F32)));
        }
        other => panic!("helper_function parameter should be ptr<function, f32>, got {other:?}"),
    }
    let helper_storage = helper(&module, "helper_storage");
    match module.type_inner(helper_storage.arguments[0].ty).unwrap() {
        TypeInner::Pointer {
            space:
                wgpu_rattle::naga_ir::AddressSpace::Storage {
                    access: StorageAccess(access),
                },
            base,
        } => {
            assert_eq!(*access, StorageAccess::READ_WRITE_ATOMIC.0);
            assert_eq!(module.type_inner(*base), Some(&TypeInner::Scalar(Scalar::F32)));
        }
        other => panic!("helper_storage parameter should be ptr<storage, f32, read_write>, got {other:?}"),
    }
    // Entry point uses both helpers through call statements.
    let entry = ep(&module, "main", ShaderStage::Compute);
    assert_eq!(entry.workgroup_size, [1, 1, 1]);
    let calls = count_statements(&entry.function, &|s| matches!(s, Statement::Call { .. }));
    assert_eq!(calls, 2);
}

// ---------------------------------------------------------------------------
// Helpers, calls, control flow, pointers
// ---------------------------------------------------------------------------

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

#[test]
fn lowers_helpers_control_flow_and_pointers() {
    let module = lower_ok(CONTROL_SHADER);
    check_module_invariants(&module);

    // Helper functions are in Module::functions (signatures + bodies), not
    // entry points; entry point is not in functions.
    assert_eq!(module.functions.len(), 3);
    assert_eq!(module.functions.get(0).unwrap().name.as_deref(), Some("twice"));
    assert_eq!(module.functions.get(1).unwrap().name.as_deref(), Some("bump"));
    assert_eq!(module.functions.get(2).unwrap().name.as_deref(), Some("advance"));
    assert!(module.find_function("simulate").is_none());
    assert_eq!(module.entry_points.len(), 1);
    let entry = ep(&module, "simulate", ShaderStage::Compute);
    assert_eq!(entry.workgroup_size, [64, 1, 1]);

    // `twice` returns f32; the call result type matches and is used by Mul.
    let twice = helper(&module, "twice");
    assert_eq!(twice.arguments.len(), 1);
    assert_eq!(
        module.type_inner(twice.arguments[0].ty),
        Some(&TypeInner::Scalar(Scalar::F32))
    );
    let twice_result = twice.result.as_ref().expect("twice returns f32");
    assert_eq!(
        module.type_inner(twice_result.ty),
        Some(&TypeInner::Scalar(Scalar::F32))
    );
    let mut saw_call_result = false;
    for expression in twice.expressions.as_slice() {
        if let Expression::CallResult(_) = expression {
            saw_call_result = true;
        }
    }
    assert!(!saw_call_result, "twice does not call anything");

    // `bump` takes a pointer parameter; its body stores through it.
    let bump = helper(&module, "bump");
    assert_eq!(bump.result, None);
    match module.type_inner(bump.arguments[0].ty).unwrap() {
        TypeInner::Pointer {
            space: wgpu_rattle::naga_ir::AddressSpace::Function,
            base,
        } => assert_eq!(module.type_inner(*base), Some(&TypeInner::Scalar(Scalar::U32))),
        other => panic!("bump param should be ptr<function, u32>, got {other:?}"),
    }
    assert!(count_statements(bump, &|s| matches!(s, Statement::Store { .. })) >= 1);

    // Entry body: calls, loop forms, branches, assignments and increments.
    let function = &entry.function;
    let calls = count_statements(function, &|s| matches!(s, Statement::Call { .. }));
    assert_eq!(calls, 3, "expected advance, bump and twice calls");
    let mut call_results = 0usize;
    for expression in function.expressions.as_slice() {
        if let Expression::CallResult(handle) = expression {
            call_results += 1;
            assert!(handle.index() < module.functions.len());
        }
    }
    assert_eq!(call_results, 1, "only `twice` returns a value; advance/bump are void");
    assert!(count_statements(function, &|s| matches!(s, Statement::Loop { break_if: Some(_), .. })) >= 1);
    assert!(count_statements(
        function,
        &|s| matches!(s, Statement::Loop { continuing, .. } if !continuing.body.is_empty())
    ) >= 2, "loop continuing and for-loop update blocks are non-empty");
    assert!(count_statements(function, &|s| matches!(s, Statement::Break)) >= 1);
    assert!(count_statements(
        function,
        &|s| matches!(s, Statement::If { reject, .. } if !reject.body.is_empty())
    ) >= 1);
    assert!(count_statements(function, &|s| matches!(s, Statement::Return { value: None })) >= 1);
    // ++ / -- are lowered to load, add/sub 1 and store.
    assert!(count_statements(function, &|s| matches!(s, Statement::Store { .. })) >= 8);

    // let bindings are named expressions; local vars are explicit stores with init None.
    assert!(function.lookup_named_expression("count").is_some());
    assert!(function.lookup_named_expression("index").is_some());
    assert!(function.lookup_named_expression("p").is_some());
    assert!(function.lookup_named_expression("flag").is_some());
    assert!(function.local_variables.len() >= 6);
    for local in function.local_variables.as_slice() {
        assert!(local.init.is_none());
    }
    // `var sizes: array<f32, N>;` (no initializer) stores ZeroValue explicitly.
    let mut zero_stores = 0usize;
    walk_block(&function.body, &mut |statement| {
        if let Statement::Store { value, .. } = statement {
            if let Some(Expression::ZeroValue(_)) = function.get_expression(*value) {
                zero_stores += 1;
            }
        }
    });
    assert!(zero_stores >= 1, "var without initializer stores ZeroValue");

    // Pointer local: `let p = &particles[index].position` yields a pointer value;
    // `*p = ...` loads/stores through the pointer handle.
    let mut has_load = false;
    let mut has_store = false;
    for expression in function.expressions.as_slice() {
        if let Expression::Load { .. } = expression {
            has_load = true;
        }
    }
    for statement in function.body.body.iter() {
        if let Statement::Store { .. } = statement {
            has_store = true;
        }
    }
    assert!(has_load && has_store);

    // `arrayLength(&particles)` is an ArrayLength expression on a storage pointer.
    let mut array_lengths = 0usize;
    for expression in function.expressions.as_slice() {
        if let Expression::ArrayLength(pointer) = expression {
            array_lengths += 1;
            assert!(matches!(
                function.get_expression(*pointer),
                Some(Expression::GlobalVariable(_))
            ));
        }
    }
    assert_eq!(array_lengths, 1);

    // `atomicAdd(&counters.hits, 1u)` is an Atomic statement with an AtomicResult.
    let mut atomic_adds = 0usize;
    let mut atomic_results = 0usize;
    walk_block(&function.body, &mut |statement| {
        if let Statement::Atomic { fun, result, .. } = statement {
            assert_eq!(*fun, wgpu_rattle::naga_ir::AtomicFunction::Add);
            assert!(result.is_some());
            atomic_adds += 1;
        }
    });
    for expression in function.expressions.as_slice() {
        if let Expression::AtomicResult { comparison, .. } = expression {
            assert!(!comparison);
            atomic_results += 1;
        }
    }
    assert_eq!(atomic_adds, 1);
    assert_eq!(atomic_results, 1);

    // Storage globals used for atomics advertise ATOMIC; read-only access does not.
    let counters = global_of(&module, "counters");
    assert_eq!(
        counters.space,
        wgpu_rattle::naga_ir::AddressSpace::Storage {
            access: StorageAccess::READ_WRITE_ATOMIC
        }
    );
    let scale = global_of(&module, "scale");
    assert_eq!(scale.space, wgpu_rattle::naga_ir::AddressSpace::Uniform);
    assert!(scale.binding.is_some());
}

#[test]
fn lowers_forward_helper_calls() {
    let module = lower_ok(
        r#"
        fn first() -> i32 { return second(1) + 1; }
        fn second(x: i32) -> i32 { return twice(x); }
        fn twice(x: i32) -> i32 { return x * 2; }
        @compute @workgroup_size(1) fn main() {
            let v = first();
            _ = v;
        }
        "#,
    );
    check_module_invariants(&module);
    assert_eq!(module.functions.len(), 3);
    assert_eq!(module.functions.get(0).unwrap().name.as_deref(), Some("first"));
    assert_eq!(module.functions.get(1).unwrap().name.as_deref(), Some("second"));
    assert_eq!(module.functions.get(2).unwrap().name.as_deref(), Some("twice"));
    let first_handle = module.find_function("first").unwrap();
    let second_handle = module.find_function("second").unwrap();
    let twice_handle = module.find_function("twice").unwrap();
    let first = helper(&module, "first");
    // first calls second: CallResult(second) + 1
    let mut first_call_ok = false;
    walk_block(&first.body, &mut |statement| {
        if let Statement::Call {
            function, result, ..
        } = statement
        {
            assert_eq!(*function, second_handle);
            if let Some(result) = result {
                assert_eq!(
                    first.get_expression(*result),
                    Some(&Expression::CallResult(second_handle))
                );
                first_call_ok = true;
            }
        }
    });
    assert!(first_call_ok);
    let second = helper(&module, "second");
    let mut second_call_ok = false;
    walk_block(&second.body, &mut |statement| {
        if let Statement::Call {
            function, result, ..
        } = statement
        {
            assert_eq!(*function, twice_handle);
            if let Some(result) = result {
                assert_eq!(
                    second.get_expression(*result),
                    Some(&Expression::CallResult(twice_handle))
                );
                second_call_ok = true;
            }
        }
    });
    assert!(second_call_ok);
    // The entry point calls `first` and is not itself in the function arena.
    let entry = ep(&module, "main", ShaderStage::Compute);
    let mut entry_call_ok = false;
    walk_block(&entry.function.body, &mut |statement| {
        if let Statement::Call {
            function, result, ..
        } = statement
        {
            assert_eq!(*function, first_handle);
            assert!(result.is_some());
            entry_call_ok = true;
        }
    });
    assert!(entry_call_ok);
    assert!(module.find_function("main").is_none());
}

// ---------------------------------------------------------------------------
// Math, constructors, vectors and matrices
// ---------------------------------------------------------------------------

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

#[test]
fn lowers_math_builtins_and_constructors() {
    let module = lower_ok(MATH_SHADER);
    check_module_invariants(&module);

    let entry = ep(&module, "main", ShaderStage::Compute);
    let function = &entry.function;
    let rotate = helper(&module, "rotate");
    assert_eq!(rotate.arguments.len(), 2);
    assert!(rotate.result.is_some());

    let mut math_funs: Vec<MathFunction> = Vec::new();
    let mut math_count = 0usize;
    let mut has_select = false;
    let mut has_bitcast = false;
    let mut has_compose = false;
    let mut has_splat = false;
    let mut has_unary_negate = false;
    let mut has_shift = false;
    let mut has_as_bool = false;
    for function in [function, rotate] {
        for expression in function.expressions.as_slice() {
            match expression {
                Expression::Math { fun, .. } => {
                    math_count += 1;
                    math_funs.push(*fun);
                }
                Expression::Select {
                    condition,
                    accept,
                    reject,
                } => {
                    has_select = true;
                    // `select(1.0, 2.0, li > 0u)`: accept is 2.0, reject is 1.0.
                    assert_eq!(
                        function.get_expression(*accept),
                        Some(&Expression::Literal(Literal::F32(2.0)))
                    );
                    assert_eq!(
                        function.get_expression(*reject),
                        Some(&Expression::Literal(Literal::F32(1.0)))
                    );
                    assert!(matches!(
                        function.get_expression(*condition),
                        Some(Expression::Binary {
                            op: BinaryOperator::Greater,
                            ..
                        })
                    ));
                }
                Expression::Bitcast { ty, .. } => {
                    has_bitcast = true;
                    assert_eq!(
                        module.type_inner(*ty),
                        Some(&TypeInner::Scalar(Scalar::U32))
                    );
                }
                Expression::Compose { .. } => has_compose = true,
                Expression::Splat { .. } => has_splat = true,
                Expression::Unary {
                    op: UnaryOperator::Negate,
                    ..
                } => has_unary_negate = true,
                Expression::Binary {
                    op: BinaryOperator::ShiftLeft,
                    ..
                } => has_shift = true,
                Expression::As { target, .. } if target.kind == ScalarKind::Bool => {
                    has_as_bool = true
                }
                _ => {}
            }
        }
    }
    assert!(math_count >= 20, "expected many math builtins, got {math_count}");
    for expected in [
        MathFunction::Dot,
        MathFunction::Cross,
        MathFunction::Length,
        MathFunction::Normalize,
        MathFunction::Mix,
        MathFunction::Clamp,
        MathFunction::Cos,
        MathFunction::Sin,
        MathFunction::Transpose,
        MathFunction::Determinant,
        MathFunction::Abs,
        MathFunction::Floor,
        MathFunction::Ceil,
        MathFunction::Round,
        MathFunction::Trunc,
        MathFunction::Fract,
        MathFunction::SmoothStep,
        MathFunction::Fma,
        MathFunction::Pack4x8unorm,
        MathFunction::Unpack4x8unorm,
    ] {
        assert!(
            math_funs.contains(&expected),
            "missing math builtin {expected:?}"
        );
    }
    assert!(has_select);
    assert!(has_bitcast);
    assert!(has_compose);
    assert!(has_splat);
    assert!(has_unary_negate);
    assert!(has_shift);
    let _ = has_as_bool;

    // Vec3 literal: Compose of three f32 literals; vec2(3.0) is a Splat.
    let main_fn = &entry.function;
    let mut vec3_compose = false;
    let mut splat_bi = false;
    let mut splat_tri = false;
    let mut vec2_type_handle = None;
    let mut vec3_type_handle = None;
    for ty in module.types.as_slice() {
        if ty.inner
            == (TypeInner::Vector {
                size: VectorSize::Bi,
                scalar: Scalar::F32,
            })
        {
            assert!(vec2_type_handle.is_none());
            vec2_type_handle = Some(ty as *const _ as usize);
        }
        if ty.inner
            == (TypeInner::Vector {
                size: VectorSize::Tri,
                scalar: Scalar::F32,
            })
        {
            assert!(vec3_type_handle.is_none());
            vec3_type_handle = Some(ty as *const _ as usize);
        }
    }
    assert!(vec2_type_handle.is_some());
    assert!(vec3_type_handle.is_some());
    for expression in main_fn.expressions.as_slice() {
        if let Expression::Compose { ty, components } = expression {
            if let Some(TypeInner::Vector {
                size: VectorSize::Tri,
                scalar: Scalar::F32,
            }) = module.type_inner(*ty)
            {
                if components.len() == 3
                    && matches!(
                        main_fn.get_expression(components[0]),
                        Some(Expression::Literal(Literal::F32(1.0)))
                    )
                {
                    vec3_compose = true;
                }
            }
        }
        if let Expression::Splat { size, .. } = expression {
            if *size == VectorSize::Bi {
                splat_bi = true;
            }
            if *size == VectorSize::Tri {
                splat_tri = true;
            }
        }
    }
    assert!(vec3_compose, "vec3<f32>(1.0, 2.0, 3.0) should compose scalars");
    assert!(splat_bi, "vec2<f32>(3.0) should be a splat");
    assert!(splat_tri, "vec3<f32>(... ) from vec3 + scalar uses a splat");

    // Matrix construction is a Compose of column vectors.
    let mut matrix_compose = false;
    let mut column_compose = false;
    for expression in main_fn.expressions.as_slice() {
        if let Expression::Compose { ty, components } = expression {
            match module.type_inner(*ty) {
                Some(TypeInner::Matrix {
                    columns: VectorSize::Bi,
                    rows: VectorSize::Bi,
                    scalar: Scalar::F32,
                }) => {
                    assert_eq!(components.len(), 2);
                    matrix_compose = true;
                    for component in components {
                        assert!(matches!(
                            main_fn.get_expression(*component),
                            Some(Expression::Compose { .. })
                        ));
                    }
                }
                Some(TypeInner::Vector {
                    size: VectorSize::Bi,
                    scalar: Scalar::F32,
                }) if components.len() == 2 => {
                    column_compose = true;
                }
                _ => {}
            }
        }
    }
    assert!(matrix_compose && column_compose);

    // Array constructor is a Compose of its elements; indexing is an Access.
    let mut array_compose = false;
    let mut access = false;
    for expression in main_fn.expressions.as_slice() {
        if let Expression::Compose { ty, components } = expression {
            if let Some(TypeInner::Array {
                size: ArraySize::Constant(3),
                stride: 4,
                ..
            }) = module.type_inner(*ty)
            {
                assert_eq!(components.len(), 3);
                array_compose = true;
            }
        }
        if let Expression::Access { .. } = expression {
            access = true;
        }
    }
    assert!(array_compose && access);

    // The matrix multiply has the vector result type (mat2x2 * vec2 -> vec2).
    let mut matrix_vector_mul = false;
    for (index, expression) in main_fn.expressions.as_slice().iter().enumerate() {
        if let Expression::Binary {
            op: BinaryOperator::Multiply,
            left,
            right,
        } = expression
        {
            let left_ty = match main_fn.get_expression(*left) {
                Some(_) => {
                    // Infer from operand structure: matrix operands are Compose
                    // of columns with a matrix type.
                    if let Some(Expression::Compose { ty, .. }) = main_fn.get_expression(*left) {
                        module.type_inner(*ty)
                    } else {
                        None
                    }
                }
                None => None,
            };
            if matches!(
                left_ty,
                Some(TypeInner::Matrix {
                    columns: VectorSize::Bi,
                    rows: VectorSize::Bi,
                    ..
                })
            ) {
                // right is a vec2 literal composed from literals
                if let Some(Expression::Compose { components, .. }) =
                    main_fn.get_expression(*right)
                {
                    if components.len() == 2 {
                        matrix_vector_mul = true;
                    }
                }
            }
            let _ = index;
        }
    }
    assert!(matrix_vector_mul);
}

// ---------------------------------------------------------------------------
// Textures
// ---------------------------------------------------------------------------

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

#[test]
fn lowers_texture_builtins() {
    let module = lower_ok(TEXTURE_SHADER);
    check_module_invariants(&module);
    let entry = ep(&module, "fs", ShaderStage::Fragment);
    let function = &entry.function;

    let mut sample_count = 0usize;
    let mut auto = 0usize;
    let mut exact = 0usize;
    let mut bias = 0usize;
    let mut gradient = 0usize;
    let mut zero = 0usize;
    let mut gathered = 0usize;
    let mut compared = 0usize;
    let mut clamp = 0usize;
    let mut array_indices = 0usize;
    let mut loads = 0usize;
    let mut load_arrays = 0usize;
    let mut load_samples = 0usize;
    let mut load_levels = 0usize;
    let mut load_storage_without_level = 0usize;
    let mut queries = 0usize;
    let mut query_levels = 0usize;
    let mut query_num_levels = 0usize;
    let mut query_num_layers = 0usize;
    let mut query_num_samples = 0usize;
    for expression in function.expressions.as_slice() {
        match expression {
            Expression::ImageSample {
                gather,
                level,
                depth_ref,
                clamp_to_edge,
                array_index,
                ..
            } => {
                sample_count += 1;
                if gather.is_some() {
                    gathered += 1;
                    assert_eq!(*gather, Some(SwizzleComponent::X));
                }
                if depth_ref.is_some() {
                    compared += 1;
                }
                if *clamp_to_edge {
                    clamp += 1;
                }
                if array_index.is_some() {
                    array_indices += 1;
                }
                match level {
                    wgpu_rattle::naga_ir::SampleLevel::Auto => auto += 1,
                    wgpu_rattle::naga_ir::SampleLevel::Zero => zero += 1,
                    wgpu_rattle::naga_ir::SampleLevel::Exact(_) => exact += 1,
                    wgpu_rattle::naga_ir::SampleLevel::Bias(_) => bias += 1,
                    wgpu_rattle::naga_ir::SampleLevel::Gradient { .. } => gradient += 1,
                }
            }
            Expression::ImageLoad {
                array_index,
                sample,
                level,
                ..
            } => {
                loads += 1;
                if array_index.is_some() {
                    load_arrays += 1;
                }
                if sample.is_some() {
                    load_samples += 1;
                }
                if level.is_some() {
                    load_levels += 1;
                } else {
                    load_storage_without_level += 1;
                }
            }
            Expression::ImageQuery { query, .. } => {
                queries += 1;
                match query {
                    ImageQuery::Size { level: Some(_) } => query_levels += 1,
                    ImageQuery::Size { level: None } => {}
                    ImageQuery::NumLevels => query_num_levels += 1,
                    ImageQuery::NumLayers => query_num_layers += 1,
                    ImageQuery::NumSamples => query_num_samples += 1,
                }
            }
            _ => {}
        }
    }
    assert_eq!(sample_count, 12);
    assert_eq!(exact, 3);
    assert_eq!(bias, 1);
    assert_eq!(gradient, 1);
    assert_eq!(gathered, 2);
    assert_eq!(compared, 3);
    assert_eq!(clamp, 1);
    assert_eq!(array_indices, 1);
    assert!(auto >= 1 && zero >= 1);
    assert_eq!(loads, 6);
    assert_eq!(load_arrays, 1);
    assert_eq!(load_samples, 1);
    assert_eq!(load_levels, 3);
    assert_eq!(load_storage_without_level, 3);
    assert_eq!(queries, 5);
    assert_eq!(query_levels, 1);
    assert_eq!(query_num_levels, 1);
    assert_eq!(query_num_layers, 1);
    assert_eq!(query_num_samples, 1);

    // textureStore is an ImageStore statement.
    let mut image_stores = 0usize;
    walk_block(&function.body, &mut |statement| {
        if let Statement::ImageStore { array_index, .. } = statement {
            assert!(array_index.is_none());
            image_stores += 1;
        }
    });
    assert_eq!(image_stores, 1);

    // `textureDimensions(t)` result (vec2<u32>) is indexed by `.x`.
    let mut dimension_index_used = false;
    for expression in function.expressions.as_slice() {
        if let Expression::AccessIndex { base, index } = expression {
            if *index == 0 {
                if let Some(Expression::ImageQuery {
                    query: ImageQuery::Size { level: None },
                    ..
                }) = function.get_expression(*base)
                {
                    dimension_index_used = true;
                }
            }
        }
    }
    assert!(dimension_index_used, "textureDimensions(...).x should index the query result");

    // Binding array global is lowered as a handle resource.
    assert_eq!(
        global_of(&module, "ba").space,
        wgpu_rattle::naga_ir::AddressSpace::Handle
    );
}

// ---------------------------------------------------------------------------
// Atomics, barriers and workgroupUniformLoad
// ---------------------------------------------------------------------------

const ATOMIC_SHADER: &str = r#"
struct Counters {
    hits: atomic<u32>,
}
@group(0) @binding(0) var<storage, read_write> counters: Counters;
@group(0) @binding(1) var<storage, read_write> totals: atomic<u32>;
var<workgroup> shared_hits: atomic<u32>;
var<workgroup> shared_values: array<u32, 64>;
var<private> call_count: u32 = 0u;

fn record(value: u32) {
    call_count = call_count + 1u;
    atomicStore(&shared_hits, value);
    workgroupBarrier();
}

@compute @workgroup_size(8, 8, 2)
fn main(@builtin(local_invocation_index) local: u32, @builtin(workgroup_id) group: vec3<u32>) {
    let old = atomicAdd(&counters.hits, 1u);
    let old_total = atomicAdd(&totals, old);
    atomicMax(&counters.hits, 10u);
    record(local);
    let snapshot = workgroupUniformLoad(&shared_values);
    let v = snapshot[local];
    if (v == 0u) {
        storageBarrier();
        textureBarrier();
    }
    _ = old_total;
    _ = group;
}
"#;

#[test]
fn lowers_atomics_barriers_and_workgroup_uniform_load() {
    let module = lower_ok(ATOMIC_SHADER);
    check_module_invariants(&module);

    let entry = ep(&module, "main", ShaderStage::Compute);
    assert_eq!(entry.workgroup_size, [8, 8, 2]);
    assert_eq!(entry.function.arguments.len(), 2);
    assert_eq!(
        entry.function.arguments[0].binding,
        Some(Binding::BuiltIn(BuiltIn::LocalInvocationIndex))
    );
    assert_eq!(
        entry.function.arguments[1].binding,
        Some(Binding::BuiltIn(BuiltIn::WorkGroupId))
    );
    assert_eq!(entry.function.arguments.len(), 2);

    // Atomic globals: storage has ATOMIC, workgroup does not need access bits.
    assert_eq!(
        global_of(&module, "counters").space,
        wgpu_rattle::naga_ir::AddressSpace::Storage {
            access: StorageAccess::READ_WRITE_ATOMIC
        }
    );
    assert_eq!(
        global_of(&module, "totals").space,
        wgpu_rattle::naga_ir::AddressSpace::Storage {
            access: StorageAccess::READ_WRITE_ATOMIC
        }
    );
    assert_eq!(
        global_of(&module, "shared_hits").space,
        wgpu_rattle::naga_ir::AddressSpace::WorkGroup
    );
    assert_eq!(
        type_of_global(&module, "totals"),
        &TypeInner::Atomic(Scalar::U32)
    );
    assert_eq!(
        type_of_global(&module, "shared_hits"),
        &TypeInner::Atomic(Scalar::U32)
    );
    // Private initializer with a literal.
    let call_count = global_of(&module, "call_count");
    assert_eq!(
        call_count.space,
        wgpu_rattle::naga_ir::AddressSpace::Private
    );
    assert!(call_count.init.is_some());
    assert!(module.get_global_expression(call_count.init.unwrap()).is_some());

    let record = helper(&module, "record");
    assert_eq!(record.arguments.len(), 1);
    assert_eq!(record.result, None);
    let mut store_to_atomic = 0usize;
    let mut workgroup_barriers = 0usize;
    walk_block(&record.body, &mut |statement| {
        match statement {
            Statement::Store { pointer, .. } => {
                let shared = module.find_global_variable("shared_hits").unwrap();
                match record.get_expression(*pointer) {
                    Some(Expression::GlobalVariable(handle)) if *handle == shared => {
                        store_to_atomic += 1;
                    }
                    Some(Expression::AccessIndex { .. }) => {
                        store_to_atomic += 1;
                    }
                    _ => {}
                }
            }
            Statement::ControlBarrier(barrier) => {
                if *barrier == wgpu_rattle::naga_ir::Barrier::WORK_GROUP {
                    workgroup_barriers += 1;
                }
            }
            _ => {}
        }
    });
    assert_eq!(store_to_atomic, 1, "atomicStore lowers to a Store through the pointer");
    assert_eq!(workgroup_barriers, 1);

    let function = &entry.function;
    let mut atomics: Vec<wgpu_rattle::naga_ir::AtomicFunction> = Vec::new();
    let mut uniform_loads = 0usize;
    let mut storage_barriers = 0usize;
    let mut texture_barriers = 0usize;
    walk_block(&function.body, &mut |statement| match statement {
        Statement::Atomic { fun, .. } => atomics.push(*fun),
        Statement::WorkGroupUniformLoad { .. } => uniform_loads += 1,
        Statement::ControlBarrier(barrier) => {
            if *barrier == wgpu_rattle::naga_ir::Barrier::STORAGE {
                storage_barriers += 1;
            }
            if *barrier == wgpu_rattle::naga_ir::Barrier::TEXTURE {
                texture_barriers += 1;
            }
        }
        _ => {}
    });
    assert_eq!(atomics.len(), 3);
    assert!(atomics.contains(&wgpu_rattle::naga_ir::AtomicFunction::Add));
    assert!(atomics.contains(&wgpu_rattle::naga_ir::AtomicFunction::Max));
    assert_eq!(uniform_loads, 1);
    assert_eq!(storage_barriers, 1);
    assert_eq!(texture_barriers, 1);
    let mut atomic_results = 0usize;
    let mut uniform_results = 0usize;
    for expression in function.expressions.as_slice() {
        match expression {
            Expression::AtomicResult { comparison, .. } => {
                assert!(!comparison);
                atomic_results += 1;
            }
            Expression::WorkGroupUniformLoadResult { .. } => uniform_results += 1,
            _ => {}
        }
    }
    assert_eq!(atomic_results, 3);
    assert_eq!(uniform_results, 1);
    assert!(function.lookup_named_expression("snapshot").is_some());
    assert!(function.lookup_named_expression("v").is_some());
}

// ---------------------------------------------------------------------------
// Bindings: explicit interpolation, flat integer, blend_src, invariant, @id
// ---------------------------------------------------------------------------

const BINDING_ATTR_SHADER: &str = r#"
struct In {
    @location(0) @interpolate(flat) icolor: u32,
    @location(1) @interpolate(linear, centroid) fval: f32,
    @location(2) @interpolate(perspective, sample) pos: vec3<f32>,
}
struct Out {
    @location(0) @blend_src(1) color: vec4<f32>,
    @location(1) icoord: i32,
}
struct VOut {
    @builtin(position) @invariant clip: vec4<f32>,
}
@fragment fn fs(input: In, @builtin(front_facing) front: bool) -> Out {
    var out: Out;
    out.color = vec4<f32>(input.fval) + vec4<f32>(f32(input.icolor));
    out.icoord = i32(front) + 1;
    return out;
}
@vertex fn vs(@builtin(vertex_index) vi: u32) -> VOut {
    var out: VOut;
    out.clip = vec4<f32>(f32(vi));
    return out;
}
"#;

#[test]
fn lowers_binding_attributes_interpolation_and_invariant() {
    let module = lower_ok(BINDING_ATTR_SHADER);
    check_module_invariants(&module);
    let entry = ep(&module, "fs", ShaderStage::Fragment);
    assert_eq!(entry.function.arguments.len(), 2);
    assert_eq!(
        entry.function.arguments[1].binding,
        Some(Binding::BuiltIn(BuiltIn::FrontFacing))
    );
    let input_ty = module
        .get_type(entry.function.arguments[0].ty)
        .expect("In type");
    match &input_ty.inner {
        TypeInner::Struct { members, .. } => {
            match members[0].binding.clone() {
                Some(Binding::Location {
                    location,
                    interpolation,
                    sampling,
                    blend_src,
                }) => {
                    assert_eq!(location, 0);
                    assert_eq!(interpolation, Some(Interpolation::Flat));
                    assert_eq!(sampling, None);
                    assert_eq!(blend_src, None);
                }
                other => panic!("unexpected icolor binding {other:?}"),
            }
            assert_eq!(
                members[1].binding,
                Some(Binding::Location {
                    location: 1,
                    interpolation: Some(Interpolation::Linear),
                    sampling: Some(wgpu_rattle::naga_ir::Sampling::Centroid),
                    blend_src: None
                })
            );
            assert_eq!(
                members[2].binding,
                Some(Binding::Location {
                    location: 2,
                    interpolation: Some(Interpolation::Perspective),
                    sampling: Some(wgpu_rattle::naga_ir::Sampling::Sample),
                    blend_src: None
                })
            );
        }
        other => panic!("expected In struct, got {other:?}"),
    }
    let result = entry.function.result.as_ref().expect("Out result");
    assert_eq!(result.binding, None);
    match &module.get_type(result.ty).unwrap().inner {
        TypeInner::Struct { members, .. } => {
            assert_eq!(members.len(), 2);
            assert_eq!(
                members[0].binding,
                Some(Binding::Location {
                    location: 0,
                    interpolation: Some(Interpolation::Perspective),
                    sampling: None,
                    blend_src: Some(1)
                })
            );
            assert_eq!(
                members[1].binding,
                Some(Binding::Location {
                    location: 1,
                    interpolation: Some(Interpolation::Flat),
                    sampling: None,
                    blend_src: None
                })
            );
        }
        other => panic!("expected Out struct, got {other:?}"),
    }

    // Vertex side: @invariant is preserved on @builtin(position) (a valid
    // position output is on the vertex stage; fragment inputs may also carry
    // it, but fragment outputs may not).
    let vs = ep(&module, "vs", ShaderStage::Vertex);
    assert_eq!(vs.function.arguments.len(), 1);
    assert_eq!(
        vs.function.arguments[0].binding,
        Some(Binding::BuiltIn(BuiltIn::VertexIndex))
    );
    let vs_result = vs.function.result.as_ref().expect("VOut result");
    assert_eq!(vs_result.binding, None);
    match &module.get_type(vs_result.ty).unwrap().inner {
        TypeInner::Struct { members, .. } => {
            assert_eq!(members.len(), 1);
            assert_eq!(
                members[0].binding,
                Some(Binding::BuiltIn(BuiltIn::Position { invariant: true }))
            );
        }
        other => panic!("expected VOut struct, got {other:?}"),
    }
    // bool -> i32 conversion is an As expression.
    let mut as_bool_to_i32 = false;
    for expression in entry.function.expressions.as_slice() {
        if let Expression::As { target, .. } = expression {
            if target.kind == ScalarKind::Sint {
                as_bool_to_i32 = true;
            }
        }
    }
    assert!(as_bool_to_i32);
}

#[test]
fn lowers_override_id_and_direct_function_result_binding() {
    let source = r#"
    @id(7) override TILE: u32 = 4u;
    @fragment fn fs(@builtin(front_facing) front: bool) -> @builtin(frag_depth) f32 {
        if (front) { return 0.5; }
        discard;
        return 0.25;
    }
    @compute @workgroup_size(1) fn cs(@builtin(local_invocation_index) i: u32) {}
    "#;
    let module = lower_ok(source);
    check_module_invariants(&module);
    let over = module.overrides.get(0).unwrap();
    assert_eq!(over.name.as_deref(), Some("TILE"));
    assert_eq!(over.id, Some(7));
    assert!(over.init.is_some());
    let fs = ep(&module, "fs", ShaderStage::Fragment);
    let result = fs.function.result.as_ref().expect("frag depth result");
    assert_eq!(result.binding, Some(Binding::BuiltIn(BuiltIn::FragDepth)));
    assert_eq!(
        module.type_inner(result.ty),
        Some(&TypeInner::Scalar(Scalar::F32))
    );
    let cs = ep(&module, "cs", ShaderStage::Compute);
    assert_eq!(
        cs.function.arguments[0].binding,
        Some(Binding::BuiltIn(BuiltIn::LocalInvocationIndex))
    );
}

// ---------------------------------------------------------------------------
// Lowering errors
// ---------------------------------------------------------------------------

#[test]
fn rejects_complex_override_array_length() {
    let err = lower_err(
        r#"
        override N: u32;
        var<workgroup> a: array<f32, N * 2>;
        "#,
    );
    assert_eq!(err.kind, LowerErrorKind::UnsupportedExpression);
    assert!(
        err.message.contains("override identifier"),
        "message should explain the limitation: {}",
        err.message
    );
    assert!(err.span_end() > err.span_start());
    let _ = err.span();
}

#[test]
fn rejects_unknown_interpolation_name() {
    let err = lower_err(
        r#"
        struct In { @location(0) @interpolate(weird) x: f32 }
        @fragment fn fs(i: In) -> @location(0) vec4<f32> { return vec4<f32>(i.x); }
        "#,
    );
    assert_eq!(err.kind, LowerErrorKind::UnsupportedConstruct);
    assert!(
        err.message.contains("unsupported interpolation"),
        "unexpected message: {}",
        err.message
    );
    assert!(err.message() == err.message.as_str());
}

#[test]
fn rejects_override_id_out_of_range() {
    let err = lower_err("@id(70000) override X: u32 = 1u;");
    assert_eq!(err.kind, LowerErrorKind::InvalidModule);
    assert!(err.message.contains("@id"), "unexpected message: {}", err.message);
}

#[test]
fn lowering_is_deterministic_and_does_not_mutate_inputs() {
    let ast1 = parse_module(VERTEX_FRAGMENT_SHADER).expect("parse");
    let ast2 = ast1.clone();
    let sem = SemanticProgram::check(&ast1).expect("semantics");
    let first = lower_module(&ast1, &sem).expect("lower");
    let second = lower_module(&ast2, &sem).expect("lower again");
    assert_eq!(first, second);
    // The output module owns no references into the AST/semantics.
    let third = lower_module(&ast1, &sem).expect("lower same input again");
    assert_eq!(first, third);
}

// Helper used by the span error test above.
trait SpanAccess {
    fn span_start(&self) -> usize;
    fn span_end(&self) -> usize;
}

impl SpanAccess for LowerError {
    fn span_start(&self) -> usize {
        self.span.start
    }
    fn span_end(&self) -> usize {
        self.span.end
    }
}

// Keep unused helper imports meaningful for the test build.
#[allow(dead_code)]
fn _unused_arena_type(_arena: &Arena<LocalVariable>, _handle: FunctionHandle) {
    let _ = TypeHandle::new(0);
    let _ = Arena::<Expression>::new;
}


// ---------------------------------------------------------------------------
// Shadowed `let` bindings and unique named expressions (F1)
// ---------------------------------------------------------------------------

const SHADOW_SHADER: &str = r#"
@compute @workgroup_size(1)
fn cs() {
    let x = 1;
    {
        let x = 2;
        let y = x;
        _ = y;
    }
    let z = x;
    _ = z;
}
"#;

const SIBLING_SHADOW_SHADER: &str = r#"
@compute @workgroup_size(1)
fn cs() {
    {
        let x = 1;
        _ = x;
    }
    {
        let x = 2;
        _ = x;
    }
    {
        let x_2 = 3;
        _ = x_2;
    }
}
"#;

const IF_ELSE_SHADOW_SHADER: &str = r#"
@compute @workgroup_size(1)
fn cs(@builtin(local_invocation_index) index: u32) {
    if (index > 0u) {
        let x = 1;
        _ = x;
    } else {
        let x = 2;
        _ = x;
    }
    if (index == 0u) {
        let x = 3;
        _ = x;
    }
}
"#;

fn check_named_expressions_unique(function: &Function) {
    let mut names: Vec<String> = Vec::new();
    let mut handles: Vec<ExpressionHandle> = Vec::new();
    for named in &function.named_expressions {
        assert!(!named.name.is_empty(), "named expressions must be non-empty");
        assert!(
            !names.contains(&named.name),
            "duplicate named expression name `{}`",
            named.name
        );
        assert!(
            !handles.contains(&named.handle),
            "expression {:?} is named more than once",
            named.handle
        );
        names.push(named.name.clone());
        handles.push(named.handle);
    }
}

fn named_names(function: &Function) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for named in &function.named_expressions {
        names.push(named.name.clone());
    }
    names
}

#[test]
fn lowers_nested_shadowing_with_unique_named_expressions() {
    let module = lower_ok(SHADOW_SHADER);
    check_module_invariants(&module);
    check_named_expressions_unique(&module.entry_points[0].function);
    let function = &module.entry_points[0].function;
    assert_eq!(named_names(function), vec!["x", "x_2", "y", "z"]);

    let x_handle = function.lookup_named_expression("x").expect("x");
    let x2_handle = function.lookup_named_expression("x_2").expect("x_2");
    assert_eq!(
        function.get_expression(x_handle),
        Some(&Expression::Literal(Literal::I32(1)))
    );
    assert_eq!(
        function.get_expression(x2_handle),
        Some(&Expression::Literal(Literal::I32(2)))
    );

    // `let y = x` (inner x) and `let z = x` (outer x) are pure aliases of
    // already-named expressions, so each gets an identity conversion of its
    // own to keep both source names in the named-expression list.
    let y_handle = function.lookup_named_expression("y").expect("y");
    match function.get_expression(y_handle) {
        Some(Expression::As { expr, target }) => {
            assert_eq!(*expr, x2_handle);
            assert_eq!(target.kind, ScalarKind::Sint);
        }
        other => panic!("y should be an identity As of the inner x, got {other:?}"),
    }
    let z_handle = function.lookup_named_expression("z").expect("z");
    match function.get_expression(z_handle) {
        Some(Expression::As { expr, target }) => {
            assert_eq!(*expr, x_handle);
            assert_eq!(target.kind, ScalarKind::Sint);
        }
        other => panic!("z should be an identity As of the outer x, got {other:?}"),
    }
    validate_ok(&module);
}

#[test]
fn lowers_sibling_block_shadowing_with_unique_named_expressions() {
    let module = lower_ok(SIBLING_SHADOW_SHADER);
    check_module_invariants(&module);
    let function = &module.entry_points[0].function;
    check_named_expressions_unique(function);
    // The third block's source name `x_2` collides with the generated name of
    // the second block's `x`, so it is suffixed again.
    assert_eq!(named_names(function), vec!["x", "x_2", "x_2_2"]);
    let x_handle = function.lookup_named_expression("x").unwrap();
    let x2_handle = function.lookup_named_expression("x_2").unwrap();
    let x22_handle = function.lookup_named_expression("x_2_2").unwrap();
    assert_eq!(
        function.get_expression(x_handle),
        Some(&Expression::Literal(Literal::I32(1)))
    );
    assert_eq!(
        function.get_expression(x2_handle),
        Some(&Expression::Literal(Literal::I32(2)))
    );
    assert_eq!(
        function.get_expression(x22_handle),
        Some(&Expression::Literal(Literal::I32(3)))
    );
    validate_ok(&module);
}

#[test]
fn lowers_if_else_shadowing_with_unique_named_expressions() {
    let module = lower_ok(IF_ELSE_SHADOW_SHADER);
    check_module_invariants(&module);
    let function = &module.entry_points[0].function;
    check_named_expressions_unique(function);
    assert_eq!(named_names(function), vec!["x", "x_2", "x_3"]);
    let x_handle = function.lookup_named_expression("x").unwrap();
    let x2_handle = function.lookup_named_expression("x_2").unwrap();
    let x3_handle = function.lookup_named_expression("x_3").unwrap();
    assert_eq!(
        function.get_expression(x_handle),
        Some(&Expression::Literal(Literal::I32(1)))
    );
    assert_eq!(
        function.get_expression(x2_handle),
        Some(&Expression::Literal(Literal::I32(2)))
    );
    assert_eq!(
        function.get_expression(x3_handle),
        Some(&Expression::Literal(Literal::I32(3)))
    );
    validate_ok(&module);
}

#[test]
fn lowered_modules_pass_validator_roundtrip() {
    let sources: [&str; 11] = [
        COMPUTE_SHADER,
        VERTEX_FRAGMENT_SHADER,
        CONTROL_SHADER,
        MATH_SHADER,
        OVERRIDE_SHADER,
        TEXTURE_SHADER,
        ATOMIC_SHADER,
        BINDING_ATTR_SHADER,
        SHADOW_SHADER,
        SIBLING_SHADOW_SHADER,
        IF_ELSE_SHADOW_SHADER,
    ];
    let mut i: usize = 0;
    while i < sources.len() {
        let module = lower_ok(sources[i]);
        check_module_invariants(&module);
        validate_ok(&module);
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// switch / case / default lowering
// ---------------------------------------------------------------------------

#[test]
fn lowers_switch_to_naga_switch_cases() {
    let source = r#"
const MODE: i32 = 2;
fn pick(x: i32) -> i32 {
    switch x {
        case 0: { return 10; }
        case 1, MODE: { return 20; }
        default: { return 30; }
    }
}
@compute @workgroup_size(1)
fn main() {
    let acc = pick(0);
    _ = acc;
}
"#;
    let module = lower_ok(source);
    check_module_invariants(&module);
    validate_ok(&module);

    let function = helper(&module, "pick");
    assert_eq!(function.body.body.len(), 1);
    match &function.body.body[0] {
        Statement::Switch { selector, cases } => {
            assert_eq!(
                function.get_expression(*selector),
                Some(&Expression::FunctionArgument(0))
            );
            assert_eq!(cases.len(), 4);
            assert_eq!(cases[0].value, SwitchValue::I32(0));
            assert_eq!(cases[1].value, SwitchValue::I32(1));
            // `MODE` is a module const used as a case selector.
            assert_eq!(cases[2].value, SwitchValue::I32(2));
            assert_eq!(cases[3].value, SwitchValue::Default);
            let expected = [10, 20, 20, 30];
            let mut i: usize = 0;
            while i < cases.len() {
                assert!(!cases[i].fall_through, "case {} must not fall through", i);
                assert_eq!(cases[i].body.body.len(), 1);
                match &cases[i].body.body[0] {
                    Statement::Return {
                        value: Some(handle),
                    } => {
                        assert_eq!(
                            function.get_expression(*handle),
                            Some(&Expression::Literal(Literal::I32(expected[i]))),
                            "case {} return value",
                            i
                        );
                    }
                    other => panic!("expected return, got {:?}", other),
                }
                i += 1;
            }
        }
        other => panic!("expected switch, got {:?}", other),
    }
}

#[test]
fn lowers_u32_switch_and_concretizes_abstract_case_selectors() {
    let source = r#"
@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) li: u32) {
    var acc: u32 = 0u;
    switch 1 {
        case 1u: { acc = 1u; }
        default: { acc = 2u; }
    }
    switch li {
        case 1, 2: { acc += 3u; }
        default: { acc += 4u; }
    }
    _ = acc;
}
"#;
    let module = lower_ok(source);
    check_module_invariants(&module);
    validate_ok(&module);

    let entry = ep(&module, "main", ShaderStage::Compute);
    let function = &entry.function;
    let switches = lowered_switches(function);
    assert_eq!(switches.len(), 2);

    // `switch 1` with a `1u` case selector is concretized to u32, so the
    // selector literal itself is lowered as a u32 literal.
    assert_eq!(
        function.get_expression(switches[0].0),
        Some(&Expression::Literal(Literal::U32(1)))
    );
    assert_eq!(
        switches[0].1,
        vec![SwitchValue::U32(1), SwitchValue::Default]
    );
    // `switch li` (u32) with abstract case literals 1, 2.
    assert_eq!(
        function.get_expression(switches[1].0),
        Some(&Expression::FunctionArgument(0))
    );
    assert_eq!(
        switches[1].1,
        vec![
            SwitchValue::U32(1),
            SwitchValue::U32(2),
            SwitchValue::Default
        ]
    );
}

fn lowered_switches(function: &Function) -> Vec<(ExpressionHandle, Vec<SwitchValue>)> {
    let mut switches: Vec<(ExpressionHandle, Vec<SwitchValue>)> = Vec::new();
    walk_block(&function.body, &mut |statement| {
        if let Statement::Switch { selector, cases } = statement {
            let mut values: Vec<SwitchValue> = Vec::new();
            let mut i: usize = 0;
            while i < cases.len() {
                values.push(cases[i].value);
                i += 1;
            }
            switches.push((*selector, values));
        }
    });
    switches
}

#[test]
fn lowers_switch_break_continue_and_nested_switch() {
    let source = r#"
fn helper(v: u32) -> i32 {
    switch v {
        case 0u: { return 1; }
        default: { return 2; }
    }
}
@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) li: u32) {
    var acc: i32 = 0;
    for (var k: u32 = 0u; k < 4u; k++) {
        switch k {
            case 0u: { acc += 1; continue; }
            case 1u: { break; }
            default: { acc += 2; }
        }
    }
    loop {
        continuing {
            switch li {
                case 0u: { break; }
                default: { break; }
            }
            break if true;
        }
    }
    switch acc {
        case 0: {
            switch li {
                default: { acc = helper(li); break; }
            }
            break;
        }
        default: { acc = 2; }
    }
    _ = acc;
}
"#;
    let module = lower_ok(source);
    check_module_invariants(&module);
    validate_ok(&module);

    let entry = ep(&module, "main", ShaderStage::Compute);
    let function = &entry.function;
    assert_eq!(
        count_statements(function, &|s| matches!(s, Statement::Switch { .. })),
        4
    );
    assert_eq!(
        count_statements(function, &|s| matches!(s, Statement::Continue)),
        1
    );
    // Five source `break`s plus the for-loop lowering's own break.
    assert!(
        count_statements(function, &|s| matches!(s, Statement::Break)) >= 5,
        "expected lowered break statements"
    );
    let helper_fn = helper(&module, "helper");
    assert_eq!(
        count_statements(helper_fn, &|s| matches!(s, Statement::Switch { .. })),
        1
    );
}

#[test]
fn lowers_switch_case_values_from_consts_and_expressions() {
    let source = r#"
@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) li: u32) {
    const LOCAL: i32 = 2;
    var acc: i32 = 0;
    switch li {
        case 0u, 1u + 1u: { acc = 1; }
        default: { acc = 2; }
    }
    switch acc {
        case LOCAL: { acc = 3; }
        case -1: { acc = 4; }
        default: { acc = 5; }
    }
    switch 1 + 2 {
        case 3u: { acc = 6; }
        default: { acc = 7; }
    }
    _ = acc;
}
"#;
    let module = lower_ok(source);
    check_module_invariants(&module);
    validate_ok(&module);

    let entry = ep(&module, "main", ShaderStage::Compute);
    let function = &entry.function;
    let switches = lowered_switches(function);
    assert_eq!(switches.len(), 3);
    assert_eq!(
        switches[0].1,
        vec![
            SwitchValue::U32(0),
            // `1u + 1u` is folded by the constant evaluator.
            SwitchValue::U32(2),
            SwitchValue::Default
        ]
    );
    assert_eq!(
        switches[1].1,
        vec![
            SwitchValue::I32(2), // local const
            SwitchValue::I32(-1),
            SwitchValue::Default
        ]
    );
    // An abstract selector expression is concretized to the common u32 type
    // chosen by its concrete `3u` case selector.
    assert_eq!(
        switches[2].1,
        vec![SwitchValue::U32(3), SwitchValue::Default]
    );
}

// ---------------------------------------------------------------------------
// Module directives (v0.8.0)
// ---------------------------------------------------------------------------

#[test]
fn module_directives_are_copied_to_the_ir() {
    let source = r#"
enable primitive_index, f16;
requires packed_4x8_integer_dot_product;
diagnostic(off, derivative_uniformity);
@fragment fn fs(@builtin(primitive_index) p: u32) -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}
"#;
    let module = lower_ok(source);
    assert_eq!(module.directives.len(), 4);
    assert_eq!(
        module.directives[0],
        wgpu_rattle::naga_ir::ModuleDirective::enable("primitive_index")
    );
    assert_eq!(
        module.directives[1],
        wgpu_rattle::naga_ir::ModuleDirective::enable("f16")
    );
    assert_eq!(
        module.directives[2],
        wgpu_rattle::naga_ir::ModuleDirective::requires("packed_4x8_integer_dot_product")
    );
    assert_eq!(
        module.directives[3],
        wgpu_rattle::naga_ir::ModuleDirective::diagnostic(
            wgpu_rattle::naga_ir::DiagnosticSeverity::Off,
            "derivative_uniformity"
        )
    );
    assert_eq!(
        module.enabled_extensions(),
        vec!["primitive_index".to_string(), "f16".to_string()]
    );
    assert_eq!(
        module.required_extensions(),
        vec!["packed_4x8_integer_dot_product".to_string()]
    );
    assert!(module.is_extension_enabled("primitive_index"));
    assert!(module.is_extension_enabled("f16"));
    assert!(!module.is_extension_enabled("subgroups"));
    assert!(!module.is_extension_required("f16"));
    assert!(module.is_extension_required("packed_4x8_integer_dot_product"));
    validate_ok(&module);

    // The lowered primitive_index builtin uses the matching IR builtin.
    let fs = ep(&module, "fs", ShaderStage::Fragment);
    assert_eq!(
        fs.function.arguments[0].binding,
        Some(Binding::BuiltIn(BuiltIn::PrimitiveIndex))
    );
}

#[test]
fn module_directives_preserve_spelling_and_aliases() {
    let source = r#"
enable primitive-index, dual-source-blending;
requires unrestricted-pointer-parameters;
diagnostic(warning, my_ns.my_rule);
@fragment fn fs(@builtin(primitive_index) p: u32) -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}
"#;
    let module = lower_ok(source);
    // Spelling is preserved in the IR for round-trip emission.
    assert_eq!(module.directives[0].name, "primitive-index");
    assert_eq!(module.directives[1].name, "dual-source-blending");
    assert_eq!(module.directives[2].name, "unrestricted-pointer-parameters");
    assert_eq!(module.directives[3].name, "my_ns.my_rule");
    // Set queries are alias-normalized.
    assert_eq!(
        module.enabled_extensions(),
        vec![
            "primitive_index".to_string(),
            "dual_source_blending".to_string()
        ]
    );
    assert_eq!(
        module.required_extensions(),
        vec!["unrestricted_pointer_parameters".to_string()]
    );
    assert!(module.is_extension_enabled("primitive_index"));
    validate_ok(&module);
}

#[test]
fn linear_indexing_and_subgroup_builtins_lower_to_ir_builtins() {
    let linear = lower_ok(
        "enable linear_indexing;\n@compute @workgroup_size(1) fn cs(@builtin(global_invocation_index) gi: u32, @builtin(workgroup_index) wi: u32) {}",
    );
    validate_ok(&linear);
    let cs = ep(&linear, "cs", ShaderStage::Compute);
    assert_eq!(
        cs.function.arguments[0].binding,
        Some(Binding::BuiltIn(BuiltIn::GlobalInvocationIndex))
    );
    assert_eq!(
        cs.function.arguments[1].binding,
        Some(Binding::BuiltIn(BuiltIn::WorkgroupIndex))
    );

    let subgroups = lower_ok(
        "enable subgroups;\n@compute @workgroup_size(1) fn cs(@builtin(subgroup_invocation_id) i: u32, @builtin(subgroup_size) s: u32, @builtin(subgroup_id) g: u32, @builtin(num_subgroups) n: u32) {}",
    );
    validate_ok(&subgroups);
    let cs = ep(&subgroups, "cs", ShaderStage::Compute);
    assert_eq!(
        cs.function.arguments[0].binding,
        Some(Binding::BuiltIn(BuiltIn::SubgroupInvocationId))
    );
    assert_eq!(
        cs.function.arguments[1].binding,
        Some(Binding::BuiltIn(BuiltIn::SubgroupSize))
    );
    assert_eq!(
        cs.function.arguments[2].binding,
        Some(Binding::BuiltIn(BuiltIn::SubgroupId))
    );
    assert_eq!(
        cs.function.arguments[3].binding,
        Some(Binding::BuiltIn(BuiltIn::NumSubgroups))
    );
}
