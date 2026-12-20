//! Tests for the Naga-style IR validator (`wgpu_rattle::naga_validate`).
//!
//! Coverage:
//! * the public API (`ValidationOptions`, `ValidationFlags`, `Capabilities`,
//!   `ValidationError` / `ValidationErrorKind` / `ValidationContext`,
//!   `ModuleInfo`, `ResolvedType`, `TypeFlags`, `TypeLayout`, `StageMask`);
//! * valid hand-built modules: an empty module, the compute shader from the
//!   IR example (with a const/override expression, a uniform struct, a
//!   runtime-sized storage array, `arrayLength`, `if`/`return`, local
//!   initializer and workgroup-size override), a vertex/fragment pair with
//!   an IO struct and a matrix transform, helper functions/calls, loops,
//!   switches, atomics, images and a broad set of math/resource typing;
//! * targeted invalid IR for every implemented rule: type arena/type rules,
//!   expression operand ordering and typing, constants/overrides/global
//!   variables, function signatures/locals/named expressions, statements,
//!   result-expression pairing, call graph recursion, entry-point stages,
//!   workgroup sizes, IO bindings/built-ins/interpolation and resource
//!   binding collisions;
//! * `ValidationFlags` / `Capabilities` / limit gating;
//! * error precedence and error locations (`context`).

use wgpu_rattle::naga_ir::{
    AddressSpace, ArraySize, AtomicFunction, Barrier, BinaryOperator, Binding, Block, BuiltIn,
    Constant, ConstantHandle, DerivativeAxis, DerivativeControl, DiagnosticSeverity, EntryPoint,
    EntryPointHandle, Expression, ExpressionHandle, Function, FunctionArgument, FunctionHandle,
    FunctionResult, GlobalVariable, GlobalVariableHandle, ImageClass, ImageDimension, ImageQuery,
    Interpolation, Literal, LocalVariable, LocalVariableHandle, MathFunction, MemoryDecorations,
    Module, ModuleDirective, Override, OverrideHandle, RelationalFunction, SampleLevel, Sampling,
    Scalar,
    ScalarKind, ShaderStage, Statement, StorageAccess, StorageFormat, StructMember,
    SwizzleComponent, SwitchCase, SwitchValue, TypeHandle, TypeInner, UnaryOperator, VectorSize,
    F16,
};
use wgpu_rattle::naga_validate::{
    resolved_types_equal, validate_module, Capabilities, ExpressionKind, ModuleInfo, ResolvedBase,
    ResolvedType, StageMask, TypeFlags, ValidationError, ValidationErrorKind, ValidationFlags,
    ValidationOptions,
};

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------

fn options() -> ValidationOptions {
    ValidationOptions::default()
}

fn validate(module: &Module) -> ModuleInfo {
    match validate_module(module, &ValidationOptions::default()) {
        Ok(info) => info,
        Err(error) => panic!(
            "expected a valid module, got {:?}: {} (context: {:?})",
            error.kind, error.message, error.context
        ),
    }
}

fn validate_with(module: &Module, options: &ValidationOptions) -> Result<ModuleInfo, ValidationError> {
    validate_module(module, options)
}

fn expect_error(module: &Module, expected: ValidationErrorKind) -> ValidationError {
    expect_error_with(module, &options(), expected)
}

fn expect_error_with(
    module: &Module,
    options: &ValidationOptions,
    expected: ValidationErrorKind,
) -> ValidationError {
    match validate_module(module, options) {
        Ok(_) => panic!("expected {:?}, but validation succeeded", expected),
        Err(error) => {
            assert_eq!(
                error.kind, expected,
                "expected {:?} but got {:?} (message: {}, context: {:?})",
                expected, error.kind, error.message, error.context
            );
            assert!(!error.message.is_empty(), "validation errors need a message");
            assert_eq!(error.kind(), error.kind);
            assert_eq!(error.context(), &error.context);
            error
        }
    }
}

// ---------------------------------------------------------------------------
// Small IR construction helpers
// ---------------------------------------------------------------------------

fn scalar(module: &mut Module, scalar: Scalar) -> TypeHandle {
    module.add_unnamed_type(TypeInner::Scalar(scalar))
}

fn vector(module: &mut Module, size: VectorSize, scalar: Scalar) -> TypeHandle {
    module.add_unnamed_type(TypeInner::Vector { size, scalar })
}

fn matrix(
    module: &mut Module,
    columns: VectorSize,
    rows: VectorSize,
    scalar: Scalar,
) -> TypeHandle {
    module.add_unnamed_type(TypeInner::Matrix {
        columns,
        rows,
        scalar,
    })
}

fn member(
    name: &str,
    ty: TypeHandle,
    offset: u32,
    align: u32,
    size: u32,
) -> StructMember {
    StructMember {
        name: Some(name.to_string()),
        ty,
        binding: None,
        offset,
        align,
        size,
    }
}

/// Common scalar/vector types added in a fixed order.
struct StdTypes {
    f32: TypeHandle,
    u32: TypeHandle,
    bool_: TypeHandle,
    vec2f: TypeHandle,
    vec3f: TypeHandle,
    vec4f: TypeHandle,
    vec2i: TypeHandle,
    vec2u: TypeHandle,
}

fn std_types(module: &mut Module) -> StdTypes {
    // The arena order is part of the tests' index assumptions: f32, i32,
    // u32, bool, vec2f, vec3f, vec4f, vec2i, vec2u, vec3u, vec4u.
    let f32 = scalar(module, Scalar::F32);
    let _ = scalar(module, Scalar::I32);
    let u32 = scalar(module, Scalar::U32);
    let bool_ = scalar(module, Scalar::BOOL);
    let vec2f = vector(module, VectorSize::Bi, Scalar::F32);
    let vec3f = vector(module, VectorSize::Tri, Scalar::F32);
    let vec4f = vector(module, VectorSize::Quad, Scalar::F32);
    let vec2i = vector(module, VectorSize::Bi, Scalar::I32);
    let vec2u = vector(module, VectorSize::Bi, Scalar::U32);
    let _ = vector(module, VectorSize::Tri, Scalar::U32);
    let _ = vector(module, VectorSize::Quad, Scalar::U32);
    StdTypes {
        f32,
        u32,
        bool_,
        vec2f,
        vec3f,
        vec4f,
        vec2i,
        vec2u,
    }
}

/// A compute entry point with an empty body (`return;`), workgroup size
/// `[1, 1, 1]`, and no arguments or result.
fn add_noop_compute(module: &mut Module, name: &str) -> EntryPointHandle {
    let mut function = Function::new(Some(name));
    function.push_statement(Statement::return_void());
    module.add_entry_point(EntryPoint::new(name, ShaderStage::Compute, [1, 1, 1], function))
}

/// A fragment entry point with an empty body and no arguments or result.
fn add_noop_fragment(module: &mut Module, name: &str) -> EntryPointHandle {
    let function = Function::new(Some(name));
    module.add_entry_point(EntryPoint::new(name, ShaderStage::Fragment, [0, 0, 0], function))
}

/// Add an override whose default is `default`, returning (override, init expr).
fn add_override_u32(module: &mut Module, u32_ty: TypeHandle, name: &str, default: u32) -> (OverrideHandle, ExpressionHandle) {
    let init = module.add_global_expression(Expression::u32(default));
    let over = module.add_override(Override::new(Some(name), u32_ty, Some(init)));
    (over, init)
}

// ===========================================================================
// Options, flags and capabilities API
// ===========================================================================

#[test]
fn validation_options_defaults_and_builders() {
    let options = ValidationOptions::default();
    assert_eq!(options.flags, ValidationFlags::ALL);
    assert_eq!(options.capabilities, Capabilities::ALL);
    assert_eq!(options.max_type_size, i32::MAX as u32);
    assert_eq!(options.max_workgroup_size, 0x4000);
    assert_eq!(options.max_workgroup_invocations, u32::MAX);
    assert!(!options.require_override_initializers);

    assert!(ValidationFlags::ALL.contains(ValidationFlags::STRUCT_LAYOUTS));
    assert!(ValidationFlags::ALL.contains(ValidationFlags::CONSTANTS));
    assert!(ValidationFlags::ALL.contains(ValidationFlags::BINDINGS));
    assert!(ValidationFlags::ALL.contains(ValidationFlags::BLOCKS));
    assert!(ValidationFlags::ALL.contains(ValidationFlags::STAGE_RULES));
    assert!(!ValidationFlags::NONE.contains(ValidationFlags::BLOCKS));
    assert!(ValidationFlags::NONE.is_empty());
    assert_eq!(
        ValidationFlags::STRUCT_LAYOUTS.union(ValidationFlags::BLOCKS).0,
        (1 << 0) | (1 << 3)
    );

    assert!(Capabilities::ALL.contains(Capabilities::FLOAT16));
    assert!(Capabilities::ALL.contains(Capabilities::RAY_QUERY));
    assert!(!Capabilities::NONE.contains(Capabilities::FLOAT16));
    assert!(Capabilities::NONE.is_empty());
    assert!(Capabilities::NONE.missing(Capabilities::FLOAT16) == Capabilities::FLOAT16);
    assert!(Capabilities::FLOAT16.intersects(Capabilities::FLOAT16.union(Capabilities::INT64)));
    assert!(!Capabilities::FLOAT16.intersects(Capabilities::INT64));

    let core = ValidationOptions::wgsl_core();
    assert_eq!(core.capabilities, Capabilities::NONE);
    assert_eq!(core.flags, ValidationFlags::ALL);

    let limited = ValidationOptions::new()
        .with_flags(ValidationFlags::BLOCKS)
        .with_capabilities(Capabilities::FLOAT64)
        .with_max_type_size(64)
        .with_max_workgroup_size(8)
        .with_max_workgroup_invocations(64)
        .with_require_override_initializers(true);
    assert_eq!(limited.flags, ValidationFlags::BLOCKS);
    assert_eq!(limited.capabilities, Capabilities::FLOAT64);
    assert_eq!(limited.max_type_size, 64);
    assert_eq!(limited.max_workgroup_size, 8);
    assert_eq!(limited.max_workgroup_invocations, 64);
    assert!(limited.require_override_initializers);
}

#[test]
fn empty_module_validates_to_empty_info() {
    let module = Module::new();
    let info = validate(&module);
    assert!(info.type_flags.is_empty());
    assert!(info.type_layouts.is_empty());
    assert!(info.global_expression_types.is_empty());
    assert!(info.global_expression_kinds.is_empty());
    assert!(info.constant_types.is_empty());
    assert!(info.override_types.is_empty());
    assert!(info.global_variable_types.is_empty());
    assert!(info.functions.is_empty());
    assert!(info.entry_points.is_empty());
    assert!(info.global_expression_type(ExpressionHandle::new(0)).is_none());
    assert!(info.function(FunctionHandle::new(0)).is_none());
    assert!(info.entry_point(0).is_none());
    assert!(info.find_entry_point("anything", ShaderStage::Compute).is_none());
}

// ===========================================================================
// Valid modules
// ===========================================================================

#[test]
fn valid_compute_module() {
    // struct Params { scale: f32, offset: f32 }
    // @group(0) @binding(0) var<uniform> params: Params;
    // @group(0) @binding(1) var<storage, read_write> data: array<f32>;
    // const TWO: f32 = 2.0;
    // override WORKGROUP_SIZE: u32 = 64;
    // @compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
    // fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    //     let i = gid.x;
    //     if (i >= arrayLength(&data)) { return; }
    //     var v: f32 = TWO;
    //     v = data[i] * params.scale + params.offset;
    //     v = v * 2.0;
    //     data[i] = v;
    // }
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32); // 0
    let u32_ty = scalar(&mut module, Scalar::U32); // 1
    let vec3_u32 = vector(&mut module, VectorSize::Tri, Scalar::U32); // 2
    let params_ty = module.add_named_type(
        "Params",
        TypeInner::Struct {
            members: vec![
                member("scale", f32_ty, 0, 4, 4),
                member("offset", f32_ty, 4, 4, 4),
            ],
            size: 8,
        },
    ); // 3
    let runtime_array = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    }); // 4

    let params = module.add_global_variable(
        GlobalVariable::new(Some("params"), AddressSpace::Uniform, params_ty).with_binding(0, 0),
    ); // 0
    let data = module.add_global_variable(
        GlobalVariable::new(
            Some("data"),
            AddressSpace::Storage {
                access: StorageAccess::READ_WRITE,
            },
            runtime_array,
        )
        .with_binding(0, 1),
    ); // 1

    let two_literal = module.add_global_expression(Expression::literal(Literal::F32(2.0))); // 0
    let two_constant = module.add_constant(Constant::new(Some("TWO"), f32_ty, two_literal));
    let workgroup_default = module.add_global_expression(Expression::literal(Literal::U32(64))); // 1
    let workgroup_override = module.add_override(Override::new(
        Some("WORKGROUP_SIZE"),
        u32_ty,
        Some(workgroup_default),
    ));
    let workgroup_expr = module.add_global_expression(Expression::override_value(workgroup_override)); // 2

    let mut function = Function::new(Some("main"));
    function.add_argument(
        FunctionArgument::new(Some("gid"), vec3_u32)
            .with_binding(Binding::built_in(BuiltIn::GlobalInvocationId)),
    );

    let gid = function.add_expression(Expression::function_argument(0)); // 0
    let i = function.add_expression(Expression::access_index(gid, 0)); // 1
    let data_ptr = function.add_expression(Expression::global_variable(data)); // 2
    let array_len = function.add_expression(Expression::array_length(data_ptr)); // 3
    let out_of_bounds = function.add_expression(Expression::binary(
        BinaryOperator::GreaterEqual,
        i,
        array_len,
    )); // 4
    let params_ptr = function.add_expression(Expression::global_variable(params)); // 5
    let scale_ptr = function.add_expression(Expression::access_index(params_ptr, 0)); // 6
    let scale = function.add_expression(Expression::load(scale_ptr)); // 7
    let data_ptr_2 = function.add_expression(Expression::global_variable(data)); // 8
    let element_ptr = function.add_expression(Expression::access(data_ptr_2, i)); // 9
    let loaded = function.add_expression(Expression::load(element_ptr)); // 10
    let two = function.add_expression(Expression::constant(two_constant)); // 11
    let v_local = function.add_local_variable(
        LocalVariable::new(Some("v"), f32_ty).with_init(two),
    );
    let v_ptr = function.add_expression(Expression::local_variable(v_local)); // 12
    let scaled = function.add_expression(Expression::binary(
        BinaryOperator::Multiply,
        loaded,
        scale,
    )); // 13
    let offset_ptr = function.add_expression(Expression::access_index(params_ptr, 1)); // 14
    let offset = function.add_expression(Expression::load(offset_ptr)); // 15
    let biased = function.add_expression(Expression::binary(
        BinaryOperator::Add,
        scaled,
        offset,
    )); // 16
    let v_load_1 = function.add_expression(Expression::load(v_ptr)); // 17
    let doubled = function.add_expression(Expression::binary(
        BinaryOperator::Multiply,
        v_load_1,
        two,
    )); // 18
    let data_ptr_3 = function.add_expression(Expression::global_variable(data)); // 19
    let element_ptr_2 = function.add_expression(Expression::access(data_ptr_3, i)); // 20
    let final_v = function.add_expression(Expression::load(v_ptr)); // 21

    function.push_statement(Statement::if_else(
        out_of_bounds,
        Block::from_vec(vec![Statement::return_void()]),
        Block::new(),
    ));
    function.push_statement(Statement::store(v_ptr, biased));
    function.push_statement(Statement::store(v_ptr, doubled));
    function.push_statement(Statement::store(element_ptr_2, final_v));
    function.push_statement(Statement::return_void());

    let entry = EntryPoint::new("main", ShaderStage::Compute, [64, 1, 1], function)
        .with_workgroup_size_overrides([Some(workgroup_expr), None, None]);
    module.add_entry_point(entry);

    let info = validate(&module);

    // Global expression types and kinds.
    assert_eq!(info.global_expression_types.len(), 3);
    assert_eq!(
        info.global_expression_type(ExpressionHandle::new(0)),
        Some(&ResolvedType::value(ResolvedBase::Scalar(Scalar::F32)))
    );
    assert_eq!(
        info.global_expression_type(ExpressionHandle::new(1)),
        Some(&ResolvedType::value(ResolvedBase::Scalar(Scalar::U32)))
    );
    assert_eq!(
        info.global_expression_type(ExpressionHandle::new(2)),
        Some(&ResolvedType::value(ResolvedBase::Type(u32_ty)))
    );
    assert_eq!(info.global_expression_kind(ExpressionHandle::new(0)), Some(ExpressionKind::Const));
    assert_eq!(info.global_expression_kind(ExpressionHandle::new(1)), Some(ExpressionKind::Const));
    assert_eq!(info.global_expression_kind(ExpressionHandle::new(2)), Some(ExpressionKind::Override));

    // Module entity types.
    assert_eq!(info.constant_types, vec![f32_ty]);
    assert_eq!(info.constant_type(ConstantHandle::new(0)), Some(f32_ty));
    assert_eq!(info.override_types, vec![u32_ty]);
    assert_eq!(info.override_type(OverrideHandle::new(0)), Some(u32_ty));
    assert_eq!(info.global_variable_types, vec![params_ty, runtime_array]);
    assert_eq!(info.global_variable_type(GlobalVariableHandle::new(1)), Some(runtime_array));

    // Type layouts and flags.
    assert_eq!(info.type_layout(f32_ty).unwrap().align, 4);
    assert_eq!(info.type_layout(f32_ty).unwrap().size, Some(4));
    assert_eq!(info.type_layout(vec3_u32).unwrap().align, 16);
    assert_eq!(info.type_layout(vec3_u32).unwrap().size, Some(12));
    assert_eq!(info.type_layout(params_ty).unwrap().align, 4);
    assert_eq!(info.type_layout(params_ty).unwrap().size, Some(8));
    assert_eq!(info.type_layout(runtime_array).unwrap().align, 4);
    assert_eq!(info.type_layout(runtime_array).unwrap().size, None);
    let f32_flags = info.type_flags(f32_ty).unwrap();
    assert!(f32_flags.contains(TypeFlags::DATA));
    assert!(f32_flags.contains(TypeFlags::SIZED));
    assert!(f32_flags.contains(TypeFlags::CONSTRUCTIBLE));
    assert!(f32_flags.contains(TypeFlags::HOST_SHAREABLE));
    assert!(f32_flags.contains(TypeFlags::IO_SHAREABLE));
    assert!(f32_flags.contains(TypeFlags::ARGUMENT));
    let params_flags = info.type_flags(params_ty).unwrap();
    assert!(params_flags.contains(TypeFlags::CONSTRUCTIBLE));
    assert!(params_flags.contains(TypeFlags::HOST_SHAREABLE));
    assert!(!params_flags.contains(TypeFlags::IO_SHAREABLE));
    let array_flags = info.type_flags(runtime_array).unwrap();
    assert!(array_flags.contains(TypeFlags::DATA));
    assert!(array_flags.contains(TypeFlags::HOST_SHAREABLE));
    assert!(!array_flags.contains(TypeFlags::SIZED));
    assert!(!array_flags.contains(TypeFlags::CONSTRUCTIBLE));
    assert!(!array_flags.contains(TypeFlags::ARGUMENT));

    // No helper functions; one entry point.
    assert!(info.functions.is_empty());
    assert_eq!(info.entry_points.len(), 1);
    let ep = info.entry_point(0).unwrap();
    assert_eq!(ep.name, "main");
    assert_eq!(ep.stage, ShaderStage::Compute);
    assert_eq!(ep.workgroup_size, [64, 1, 1]);
    assert_eq!(ep.workgroup_size_overrides, Some([Some(workgroup_expr), None, None]));
    assert_eq!(ep.input_builtins, vec![BuiltIn::GlobalInvocationId]);
    assert!(ep.output_builtins.is_empty());
    assert!(ep.input_locations.is_empty());
    assert!(ep.output_locations.is_empty());
    assert!(ep.has_input_builtin(BuiltIn::GlobalInvocationId));
    assert!(!ep.has_input_builtin(BuiltIn::FrontFacing));
    assert_eq!(
        ep.argument_bindings,
        vec![Some(Binding::built_in(BuiltIn::GlobalInvocationId))]
    );
    assert_eq!(ep.result_binding, None);
    assert_eq!(ep.function.arguments, vec![vec3_u32]);
    assert_eq!(ep.function.result, None);
    assert_eq!(ep.function.local_variable_types, vec![f32_ty]);
    assert_eq!(ep.function.expression_types.len(), 22);
    assert_eq!(ep.function.stage_requirement, StageMask::ALL);
    assert_eq!(ep.function.used_globals, vec![data, params]);
    assert!(ep.function.called_functions.is_empty());

    let expr = |index: u32| ep.function.expression_type(ExpressionHandle::new(index)).copied().unwrap();
    assert_eq!(expr(0), ResolvedType::value(ResolvedBase::Type(vec3_u32)));
    assert_eq!(expr(1), ResolvedType::value(ResolvedBase::Scalar(Scalar::U32)));
    assert_eq!(
        expr(2),
        ResolvedType::pointer(
            ResolvedBase::Type(runtime_array),
            AddressSpace::Storage {
                access: StorageAccess::READ_WRITE
            }
        )
    );
    assert_eq!(expr(3), ResolvedType::value(ResolvedBase::Scalar(Scalar::U32)));
    assert_eq!(expr(4), ResolvedType::value(ResolvedBase::Scalar(Scalar::BOOL)));
    assert_eq!(expr(7), ResolvedType::value(ResolvedBase::Type(f32_ty)));
    assert_eq!(
        expr(9),
        ResolvedType::pointer(
            ResolvedBase::Type(f32_ty),
            AddressSpace::Storage {
                access: StorageAccess::READ_WRITE
            }
        )
    );
    assert_eq!(expr(10), ResolvedType::value(ResolvedBase::Type(f32_ty)));
    assert_eq!(expr(12), ResolvedType::pointer(ResolvedBase::Type(f32_ty), AddressSpace::Function));
    // Arithmetic keeps the left operand's base representation: here the
    // left operand was loaded from an arena-typed pointer, so the result is
    // `Type(f32_ty)`; structurally equal to `Scalar(F32)`.
    assert_eq!(expr(13), ResolvedType::value(ResolvedBase::Type(f32_ty)));
    assert!(resolved_types_equal(
        &module,
        expr(13),
        ResolvedType::value(ResolvedBase::Scalar(Scalar::F32))
    ));
    assert_eq!(expr(16), ResolvedType::value(ResolvedBase::Type(f32_ty)));
    assert_eq!(expr(20), ResolvedType::pointer(ResolvedBase::Type(f32_ty), AddressSpace::Storage { access: StorageAccess::READ_WRITE }));
    assert_eq!(
        ep.function.expression_kind(ExpressionHandle::new(11)),
        Some(ExpressionKind::Const)
    );
    assert_eq!(
        ep.function.expression_kind(ExpressionHandle::new(0)),
        Some(ExpressionKind::Runtime)
    );
}

#[test]
fn valid_vertex_fragment_module() {
    // struct Camera { view_proj: mat4x4<f32> }
    // struct VertexOutput {
    //     @builtin(position) position: vec4<f32>,
    //     @location(0) @interpolate(perspective, center) uv: vec2<f32>,
    // }
    // @group(0) @binding(0) var<uniform> camera: Camera;
    // @vertex fn vs_main(@location(0) position: vec3<f32>,
    //                    @location(1) uv: vec2<f32>) -> VertexOutput {
    //     var out: VertexOutput;
    //     out.position = camera.view_proj * vec4<f32>(position, 1.0);
    //     out.uv = uv;
    //     return out;
    // }
    // @fragment fn fs_main(@location(0) @interpolate(perspective, center) uv: vec2<f32>)
    //     -> @location(0) vec4<f32> {
    //     return vec4<f32>(uv.x, uv.y, 0.0, 1.0);
    // }
    let mut module = Module::new();
    let _f32_ty = scalar(&mut module, Scalar::F32);
    let vec2_f32 = vector(&mut module, VectorSize::Bi, Scalar::F32);
    let vec3_f32 = vector(&mut module, VectorSize::Tri, Scalar::F32);
    let vec4_f32 = vector(&mut module, VectorSize::Quad, Scalar::F32);
    let mat4_f32 = matrix(&mut module, VectorSize::Quad, VectorSize::Quad, Scalar::F32);
    let camera_ty = module.add_named_type(
        "Camera",
        TypeInner::Struct {
            members: vec![member("view_proj", mat4_f32, 0, 16, 64)],
            size: 64,
        },
    );
    let vertex_output = module.add_named_type(
        "VertexOutput",
        TypeInner::Struct {
            members: vec![
                StructMember {
                    name: Some("position".to_string()),
                    ty: vec4_f32,
                    binding: Some(Binding::built_in(BuiltIn::Position { invariant: false })),
                    offset: 0,
                    align: 16,
                    size: 16,
                },
                StructMember {
                    name: Some("uv".to_string()),
                    ty: vec2_f32,
                    binding: Some(Binding::Location {
                        location: 0,
                        interpolation: Some(Interpolation::Perspective),
                        sampling: Some(Sampling::Center),
                        blend_src: None,
                    }),
                    offset: 16,
                    align: 8,
                    size: 8,
                },
            ],
            size: 24,
        },
    );
    let camera = module.add_global_variable(
        GlobalVariable::new(Some("camera"), AddressSpace::Uniform, camera_ty).with_binding(0, 0),
    );

    // Vertex function.
    let mut vs = Function::new(Some("vs_main"));
    vs.add_argument(
        FunctionArgument::new(Some("position"), vec3_f32)
            .with_binding(Binding::location(0)),
    );
    vs.add_argument(FunctionArgument::new(Some("uv"), vec2_f32).with_binding(Binding::location(1)));
    vs.set_result(FunctionResult::new(vertex_output));
    let position = vs.add_expression(Expression::function_argument(0)); // 0
    let x = vs.add_expression(Expression::access_index(position, 0)); // 1
    let y = vs.add_expression(Expression::access_index(position, 1)); // 2
    let z = vs.add_expression(Expression::access_index(position, 2)); // 3
    let one = vs.add_expression(Expression::f32(1.0)); // 4
    let position_h = vs.add_expression(Expression::compose(vec4_f32, vec![x, y, z, one])); // 5
    let out_local = vs.add_local_variable(LocalVariable::new(Some("out"), vertex_output));
    let out_ptr = vs.add_expression(Expression::local_variable(out_local)); // 6
    let out_position_ptr = vs.add_expression(Expression::access_index(out_ptr, 0)); // 7
    let camera_ptr = vs.add_expression(Expression::global_variable(camera)); // 8
    let view_proj_ptr = vs.add_expression(Expression::access_index(camera_ptr, 0)); // 9
    let view_proj = vs.add_expression(Expression::load(view_proj_ptr)); // 10
    let transformed = vs.add_expression(Expression::binary(
        BinaryOperator::Multiply,
        view_proj,
        position_h,
    )); // 11
    let uv_arg = vs.add_expression(Expression::function_argument(1)); // 12
    let out_uv_ptr = vs.add_expression(Expression::access_index(out_ptr, 1)); // 13
    let out_value = vs.add_expression(Expression::load(out_ptr)); // 14
    vs.push_statement(Statement::store(out_position_ptr, transformed));
    vs.push_statement(Statement::store(out_uv_ptr, uv_arg));
    vs.push_statement(Statement::return_value(out_value));
    module.add_entry_point(EntryPoint::new("vs_main", ShaderStage::Vertex, [0, 0, 0], vs));

    // Fragment function.
    let mut fs = Function::new(Some("fs_main"));
    fs.add_argument(
        FunctionArgument::new(Some("uv"), vec2_f32).with_binding(Binding::Location {
            location: 0,
            interpolation: Some(Interpolation::Perspective),
            sampling: Some(Sampling::Sample),
            blend_src: None,
        }),
    );
    fs.set_result(FunctionResult::new(vec4_f32).with_binding(Binding::location(0)));
    let uv = fs.add_expression(Expression::function_argument(0)); // 0
    let uv_x = fs.add_expression(Expression::access_index(uv, 0)); // 1
    let uv_y = fs.add_expression(Expression::access_index(uv, 1)); // 2
    let zero = fs.add_expression(Expression::f32(0.0)); // 3
    let one = fs.add_expression(Expression::f32(1.0)); // 4
    let color = fs.add_expression(Expression::compose(vec4_f32, vec![uv_x, uv_y, zero, one])); // 5
    fs.push_statement(Statement::return_value(color));
    module.add_entry_point(EntryPoint::new("fs_main", ShaderStage::Fragment, [0, 0, 0], fs));

    let info = validate(&module);

    // Matrix layout: mat4x4<f32>.
    assert_eq!(info.type_layout(mat4_f32).unwrap().align, 16);
    assert_eq!(info.type_layout(mat4_f32).unwrap().size, Some(64));
    assert_eq!(info.type_layout(camera_ty).unwrap().align, 16);
    assert_eq!(info.type_layout(vertex_output).unwrap().align, 16);
    assert_eq!(info.type_layout(vertex_output).unwrap().size, Some(24));

    assert_eq!(info.entry_points.len(), 2);

    let vs_info = info.find_entry_point("vs_main", ShaderStage::Vertex).unwrap();
    assert_eq!(vs_info.input_locations, vec![0, 1]);
    assert_eq!(vs_info.output_locations, vec![0]);
    assert_eq!(vs_info.output_builtins, vec![BuiltIn::Position { invariant: false }]);
    assert!(vs_info.has_output_builtin(BuiltIn::Position { invariant: false }));
    assert!(!vs_info.has_output_builtin(BuiltIn::Position { invariant: true }));
    assert_eq!(vs_info.function.result, Some(vertex_output));
    assert_eq!(vs_info.function.used_globals, vec![camera]);
    assert_eq!(vs_info.function.stage_requirement, StageMask::ALL);
    let vs_expr = |index: u32| {
        vs_info
            .function
            .expression_type(ExpressionHandle::new(index))
            .copied()
            .unwrap()
    };
    assert_eq!(vs_expr(1), ResolvedType::value(ResolvedBase::Scalar(Scalar::F32)));
    assert_eq!(vs_expr(5), ResolvedType::value(ResolvedBase::Type(vec4_f32)));
    assert_eq!(
        vs_expr(7),
        ResolvedType::pointer(ResolvedBase::Type(vec4_f32), AddressSpace::Function)
    );
    assert_eq!(
        vs_expr(9),
        ResolvedType::pointer(ResolvedBase::Type(mat4_f32), AddressSpace::Uniform)
    );
    assert_eq!(
        vs_expr(10),
        ResolvedType::value(ResolvedBase::Type(mat4_f32))
    );
    // matrix * vec4 yields a computed vector shape (there may be no vec4
    // handle for it in general); it is structurally the vec4<f32> type.
    assert_eq!(
        vs_expr(11),
        ResolvedType::value(ResolvedBase::Vector {
            size: VectorSize::Quad,
            scalar: Scalar::F32,
        })
    );
    assert!(resolved_types_equal(
        &module,
        vs_expr(11),
        ResolvedType::value(ResolvedBase::Type(vec4_f32))
    ));
    assert_eq!(
        vs_expr(14),
        ResolvedType::value(ResolvedBase::Type(vertex_output))
    );

    let fs_info = info.find_entry_point("fs_main", ShaderStage::Fragment).unwrap();
    assert_eq!(fs_info.input_locations, vec![0]);
    assert_eq!(fs_info.output_locations, vec![0]);
    assert!(fs_info.input_builtins.is_empty());
    assert!(fs_info.output_builtins.is_empty());
    assert_eq!(fs_info.result_binding, Some(Binding::location(0)));
    assert_eq!(
        fs_info.argument_bindings,
        vec![Some(Binding::Location {
            location: 0,
            interpolation: Some(Interpolation::Perspective),
            sampling: Some(Sampling::Sample),
            blend_src: None,
        })]
    );
    // Sampling::Sample requires MULTISAMPLED_SHADING (enabled by default).
    assert_eq!(
        fs_info.function.stage_requirement,
        StageMask::ALL
    );

    // The same entry point name may be used for a different stage; the pair is
    // what must be unique.
    assert!(info.find_entry_point("main", ShaderStage::Compute).is_none());
}

#[test]
fn workgroup_size_overrides_accept_zero_dimension_with_override() {
    // A compute entry point may leave a dimension at 0 when a matching
    // workgroup_size_overrides expression supplies it.
    let mut module = Module::new();
    let u32_ty = scalar(&mut module, Scalar::U32);
    let (over, _) = add_override_u32(&mut module, u32_ty, "WG", 8);
    let expr = module.add_global_expression(Expression::override_value(over));
    let mut function = Function::new(Some("main"));
    function.push_statement(Statement::return_void());
    let entry = EntryPoint::new("main", ShaderStage::Compute, [0, 4, 1], function)
        .with_workgroup_size_overrides([Some(expr), None, None]);
    module.add_entry_point(entry);

    let info = validate(&module);
    let ep = info.entry_point(0).unwrap();
    assert_eq!(ep.workgroup_size, [0, 4, 1]);
    assert_eq!(ep.workgroup_size_overrides, Some([Some(expr), None, None]));
}

#[test]
fn valid_noop_entries_all_stages() {
    let mut module = Module::new();
    add_noop_compute(&mut module, "cs");
    add_noop_fragment(&mut module, "fs");
    // A vertex entry point must return @builtin(position).
    let vec4_f32 = vector(&mut module, VectorSize::Quad, Scalar::F32);
    let mut vs = Function::new(Some("vs"));
    vs.set_result(
        FunctionResult::new(vec4_f32)
            .with_binding(Binding::built_in(BuiltIn::Position { invariant: false })),
    );
    let zero = vs.add_expression(Expression::f32(0.0));
    let pos = vs.add_expression(Expression::splat(VectorSize::Quad, zero));
    vs.push_statement(Statement::return_value(pos));
    module.add_entry_point(EntryPoint::new("vs", ShaderStage::Vertex, [0, 0, 0], vs));
    let info = validate(&module);
    assert_eq!(info.entry_points.len(), 3);
    assert_eq!(info.entry_points[0].name, "cs");
    assert_eq!(info.entry_points[1].name, "fs");
    assert_eq!(info.entry_points[2].name, "vs");
}

fn struct_type(module: &mut Module, name: &str, members: Vec<StructMember>, size: u32) -> TypeHandle {
    module.add_named_type(name, TypeInner::Struct { members, size })
}

// ===========================================================================
// Type arena and type rules
// ===========================================================================

#[test]
fn scalar_width_and_kind_rules() {
    // bool is 1 byte.
    let mut module = Module::new();
    scalar(&mut module, Scalar::new(ScalarKind::Bool, 2));
    expect_error(&module, ValidationErrorKind::InvalidScalarWidth);

    let mut module = Module::new();
    scalar(&mut module, Scalar::new(ScalarKind::Sint, 3));
    expect_error(&module, ValidationErrorKind::InvalidScalarWidth);

    let mut module = Module::new();
    scalar(&mut module, Scalar::new(ScalarKind::Float, 1));
    expect_error(&module, ValidationErrorKind::InvalidScalarWidth);

    // Abstract numerics are front-end only.
    let mut module = Module::new();
    scalar(&mut module, Scalar::ABSTRACT_INT);
    let error = expect_error(&module, ValidationErrorKind::AbstractScalar);
    assert_eq!(error.context.type_handle, Some(0));

    let mut module = Module::new();
    scalar(&mut module, Scalar::ABSTRACT_FLOAT);
    expect_error(&module, ValidationErrorKind::AbstractScalar);

    // Extension widths validate with full capabilities and are gated.
    let mut module = Module::new();
    scalar(&mut module, Scalar::I16);
    scalar(&mut module, Scalar::U16);
    scalar(&mut module, Scalar::I64);
    scalar(&mut module, Scalar::U64);
    scalar(&mut module, Scalar::F16);
    scalar(&mut module, Scalar::F64);
    validate(&module);

    let mut module = Module::new();
    scalar(&mut module, Scalar::F16);
    let error = expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);
    assert_eq!(error.context.type_handle, Some(0));

    let mut module = Module::new();
    scalar(&mut module, Scalar::F64);
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);

    let mut module = Module::new();
    scalar(&mut module, Scalar::I64);
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);

    let mut module = Module::new();
    scalar(&mut module, Scalar::I16);
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);

    // Scalar flags: numeric scalars are host/IO shareable; bool is not.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let bool_ty = scalar(&mut module, Scalar::BOOL);
    let info = validate(&module);
    let f32_flags = info.type_flags(f32_ty).unwrap();
    assert!(f32_flags.contains(TypeFlags::HOST_SHAREABLE));
    assert!(f32_flags.contains(TypeFlags::IO_SHAREABLE));
    let bool_flags = info.type_flags(bool_ty).unwrap();
    assert!(bool_flags.contains(TypeFlags::DATA));
    assert!(bool_flags.contains(TypeFlags::CONSTRUCTIBLE));
    assert!(!bool_flags.contains(TypeFlags::HOST_SHAREABLE));
    assert!(!bool_flags.contains(TypeFlags::IO_SHAREABLE));
}

#[test]
fn vector_rules() {
    let mut module = Module::new();
    vector(&mut module, VectorSize::Bi, Scalar::BOOL);
    vector(&mut module, VectorSize::Tri, Scalar::U32);
    vector(&mut module, VectorSize::Quad, Scalar::F32);
    let info = validate(&module);
    assert_eq!(info.type_layout(TypeHandle::new(0)).unwrap().align, 2);
    assert_eq!(info.type_layout(TypeHandle::new(0)).unwrap().size, Some(2));
    assert_eq!(info.type_layout(TypeHandle::new(1)).unwrap().align, 16);
    assert_eq!(info.type_layout(TypeHandle::new(1)).unwrap().size, Some(12));
    // bool vectors are not host/IO shareable.
    assert!(!info.type_flags(TypeHandle::new(0)).unwrap().contains(TypeFlags::HOST_SHAREABLE));
    assert!(info.type_flags(TypeHandle::new(1)).unwrap().contains(TypeFlags::HOST_SHAREABLE));

    let mut module = Module::new();
    vector(&mut module, VectorSize::Bi, Scalar::ABSTRACT_FLOAT);
    expect_error(&module, ValidationErrorKind::AbstractScalar);

    let mut module = Module::new();
    vector(&mut module, VectorSize::Bi, Scalar::F16);
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);
}

#[test]
fn matrix_rules_and_layouts() {
    let mut module = Module::new();
    let mat2_f32 = matrix(&mut module, VectorSize::Bi, VectorSize::Bi, Scalar::F32);
    let mat3x4_f32 = matrix(&mut module, VectorSize::Tri, VectorSize::Quad, Scalar::F32);
    let mat4x2_f32 = matrix(&mut module, VectorSize::Quad, VectorSize::Bi, Scalar::F32);
    let mat3_f64 = matrix(&mut module, VectorSize::Tri, VectorSize::Tri, Scalar::F64);
    let info = validate(&module);
    assert_eq!(info.type_layout(mat2_f32).unwrap().align, 8);
    assert_eq!(info.type_layout(mat2_f32).unwrap().size, Some(16));
    assert_eq!(info.type_layout(mat3x4_f32).unwrap().align, 16);
    assert_eq!(info.type_layout(mat3x4_f32).unwrap().size, Some(48));
    assert_eq!(info.type_layout(mat4x2_f32).unwrap().align, 8);
    assert_eq!(info.type_layout(mat4x2_f32).unwrap().size, Some(32));
    assert_eq!(info.type_layout(mat3_f64).unwrap().align, 32);
    assert_eq!(info.type_layout(mat3_f64).unwrap().size, Some(96));
    assert!(info.type_flags(mat2_f32).unwrap().contains(TypeFlags::HOST_SHAREABLE));
    assert!(!info.type_flags(mat2_f32).unwrap().contains(TypeFlags::IO_SHAREABLE));

    let mut module = Module::new();
    matrix(&mut module, VectorSize::Bi, VectorSize::Bi, Scalar::I32);
    expect_error(&module, ValidationErrorKind::MatrixElementNotFloat);

    let mut module = Module::new();
    matrix(&mut module, VectorSize::Bi, VectorSize::Bi, Scalar::BOOL);
    expect_error(&module, ValidationErrorKind::MatrixElementNotFloat);

    let mut module = Module::new();
    matrix(&mut module, VectorSize::Bi, VectorSize::Bi, Scalar::F16);
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);
}

#[test]
fn atomic_type_rules() {
    let mut module = Module::new();
    let a_i32 = module.add_unnamed_type(TypeInner::Atomic(Scalar::I32));
    let a_u32 = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    let a_i64 = module.add_unnamed_type(TypeInner::Atomic(Scalar::I64));
    let info = validate(&module);
    let flags = info.type_flags(a_i32).unwrap();
    assert!(flags.contains(TypeFlags::DATA));
    assert!(flags.contains(TypeFlags::SIZED));
    assert!(flags.contains(TypeFlags::HOST_SHAREABLE));
    assert!(!flags.contains(TypeFlags::CONSTRUCTIBLE));
    assert!(!flags.contains(TypeFlags::ARGUMENT));
    assert_eq!(info.type_layout(a_u32).unwrap().align, 4);
    assert_eq!(info.type_layout(a_i64).unwrap().align, 8);
    assert_eq!(info.type_layout(a_i64).unwrap().size, Some(8));

    // 64-bit atomics need INT64.
    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Atomic(Scalar::I64));
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);

    // Floating-point, bool and 16-bit atomics are rejected.
    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Atomic(Scalar::F32));
    let error = expect_error(&module, ValidationErrorKind::InvalidAtomicScalar);
    assert_eq!(error.context.type_handle, Some(0));

    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Atomic(Scalar::BOOL));
    expect_error(&module, ValidationErrorKind::InvalidAtomicScalar);

    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Atomic(Scalar::I16));
    expect_error(&module, ValidationErrorKind::InvalidAtomicScalar);

    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Atomic(Scalar::ABSTRACT_INT));
    expect_error(&module, ValidationErrorKind::InvalidAtomicScalar);
}

#[test]
fn pointer_type_rules() {
    // Valid pointers in every address space.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_unnamed_type(TypeInner::Pointer { base: f32_ty, space: AddressSpace::Function });
    module.add_unnamed_type(TypeInner::Pointer { base: f32_ty, space: AddressSpace::Private });
    module.add_unnamed_type(TypeInner::Pointer { base: f32_ty, space: AddressSpace::WorkGroup });
    module.add_unnamed_type(TypeInner::Pointer { base: f32_ty, space: AddressSpace::Uniform });
    module.add_unnamed_type(TypeInner::Pointer {
        base: f32_ty,
        space: AddressSpace::Storage { access: StorageAccess::READ_WRITE },
    });
    let info = validate(&module);
    // Only function/private pointer types are ARGUMENT.
    assert!(info.type_flags(TypeHandle::new(1)).unwrap().contains(TypeFlags::ARGUMENT));
    assert!(info.type_flags(TypeHandle::new(2)).unwrap().contains(TypeFlags::ARGUMENT));
    assert!(!info.type_flags(TypeHandle::new(3)).unwrap().contains(TypeFlags::ARGUMENT));
    assert!(!info.type_flags(TypeHandle::new(4)).unwrap().contains(TypeFlags::ARGUMENT));
    assert!(!info.type_flags(TypeHandle::new(4)).unwrap().contains(TypeFlags::DATA));
    assert!(!info.type_flags(TypeHandle::new(4)).unwrap().contains(TypeFlags::CONSTRUCTIBLE));

    // Base must be a data type.
    let mut module = Module::new();
    let image = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    module.add_unnamed_type(TypeInner::Pointer { base: image, space: AddressSpace::Function });
    expect_error(&module, ValidationErrorKind::InvalidPointerBase);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let ptr_ty = module.add_unnamed_type(TypeInner::Pointer { base: f32_ty, space: AddressSpace::Function });
    module.add_unnamed_type(TypeInner::Pointer { base: ptr_ty, space: AddressSpace::Function });
    expect_error(&module, ValidationErrorKind::InvalidPointerBase);

    // Unsized pointees are storage-only.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let dyn_array = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    module.add_unnamed_type(TypeInner::Pointer { base: dyn_array, space: AddressSpace::WorkGroup });
    expect_error(&module, ValidationErrorKind::PointerToUnsized);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let dyn_array = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    module.add_unnamed_type(TypeInner::Pointer {
        base: dyn_array,
        space: AddressSpace::Storage { access: StorageAccess::LOAD },
    });
    validate(&module);

    // Handle-space pointers are invalid.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_unnamed_type(TypeInner::Pointer { base: f32_ty, space: AddressSpace::Handle });
    expect_error(&module, ValidationErrorKind::InvalidPointerSpace);

    // Storage access bits.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_unnamed_type(TypeInner::Pointer {
        base: f32_ty,
        space: AddressSpace::Storage { access: StorageAccess(0x8) },
    });
    expect_error(&module, ValidationErrorKind::InvalidStorageAccess);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_unnamed_type(TypeInner::Pointer {
        base: f32_ty,
        space: AddressSpace::Storage { access: StorageAccess::NONE },
    });
    expect_error(&module, ValidationErrorKind::InvalidStorageAccess);

    // Write-only storage buffers are rejected (naga parity); images allow it.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_unnamed_type(TypeInner::Pointer {
        base: f32_ty,
        space: AddressSpace::Storage { access: StorageAccess::STORE },
    });
    expect_error(&module, ValidationErrorKind::InvalidStorageAccess);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_unnamed_type(TypeInner::Pointer {
        base: f32_ty,
        space: AddressSpace::Storage { access: StorageAccess(0x4) },
    });
    expect_error(&module, ValidationErrorKind::InvalidStorageAccess);

    // Out-of-range base handle.
    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Pointer { base: TypeHandle::new(9), space: AddressSpace::Function });
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.type_handle, Some(9));
}

#[test]
fn array_type_rules() {
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let a = module.add_unnamed_type(TypeInner::Array { base: f32_ty, size: ArraySize::Constant(4), stride: 4 });
    let info = validate(&module);
    assert_eq!(info.type_layout(a).unwrap().align, 4);
    assert_eq!(info.type_layout(a).unwrap().size, Some(16));
    let flags = info.type_flags(a).unwrap();
    assert!(flags.contains(TypeFlags::DATA));
    assert!(flags.contains(TypeFlags::SIZED));
    assert!(flags.contains(TypeFlags::CONSTRUCTIBLE));
    assert!(flags.contains(TypeFlags::HOST_SHAREABLE));
    assert!(flags.contains(TypeFlags::ARGUMENT));
    assert!(!flags.contains(TypeFlags::IO_SHAREABLE));
    assert!(!flags.contains(TypeFlags::CONTAINS_OVERRIDE));

    // Zero length.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_unnamed_type(TypeInner::Array { base: f32_ty, size: ArraySize::Constant(0), stride: 4 });
    expect_error(&module, ValidationErrorKind::InvalidArraySize);

    // Stride zero / unaligned / smaller than element size.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_unnamed_type(TypeInner::Array { base: f32_ty, size: ArraySize::Constant(4), stride: 0 });
    expect_error(&module, ValidationErrorKind::InvalidArrayStride);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_unnamed_type(TypeInner::Array { base: f32_ty, size: ArraySize::Constant(4), stride: 6 });
    expect_error(&module, ValidationErrorKind::InvalidArrayStride);

    // mat4x4<f32> has alignment 16 and size 64; stride 16 is aligned but
    // smaller than the element size.
    let mut module = Module::new();
    let mat4 = matrix(&mut module, VectorSize::Quad, VectorSize::Quad, Scalar::F32);
    module.add_unnamed_type(TypeInner::Array { base: mat4, size: ArraySize::Constant(2), stride: 16 });
    expect_error(&module, ValidationErrorKind::InvalidArrayStride);

    // Element type must be sized data.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let ptr_ty = module.add_unnamed_type(TypeInner::Pointer { base: f32_ty, space: AddressSpace::Function });
    module.add_unnamed_type(TypeInner::Array { base: ptr_ty, size: ArraySize::Constant(2), stride: 8 });
    expect_error(&module, ValidationErrorKind::InvalidArrayBase);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let dyn_array = module.add_unnamed_type(TypeInner::Array { base: f32_ty, size: ArraySize::Dynamic, stride: 4 });
    module.add_unnamed_type(TypeInner::Array { base: dyn_array, size: ArraySize::Constant(2), stride: 4 });
    expect_error(&module, ValidationErrorKind::InvalidArrayBase);

    let mut module = Module::new();
    let image = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    module.add_unnamed_type(TypeInner::Array { base: image, size: ArraySize::Constant(2), stride: 4 });
    expect_error(&module, ValidationErrorKind::InvalidArrayBase);

    // Pending (override-sized) arrays.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let u32_ty = scalar(&mut module, Scalar::U32);
    let init = module.add_global_expression(Expression::u32(4));
    let over = module.add_override(Override::new(Some("N"), u32_ty, Some(init)));
    let a = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Pending(over),
        stride: 4,
    });
    let info = validate(&module);
    let flags = info.type_flags(a).unwrap();
    assert!(flags.contains(TypeFlags::SIZED));
    assert!(flags.contains(TypeFlags::DATA));
    assert!(flags.contains(TypeFlags::HOST_SHAREABLE));
    assert!(flags.contains(TypeFlags::ARGUMENT));
    assert!(!flags.contains(TypeFlags::CONSTRUCTIBLE));
    assert!(flags.contains(TypeFlags::CONTAINS_OVERRIDE));
    assert_eq!(info.type_layout(a).unwrap().size, None);

    // Pending size must reference an integer override.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let init = module.add_global_expression(Expression::f32(4.0));
    let over = module.add_override(Override::new(Some("N"), f32_ty, Some(init)));
    module.add_unnamed_type(TypeInner::Array { base: f32_ty, size: ArraySize::Pending(over), stride: 4 });
    expect_error(&module, ValidationErrorKind::InvalidArraySize);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Pending(OverrideHandle::new(3)),
        stride: 4,
    });
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.override_handle, Some(3));

    // Array of atomics is a data type (storage only), not constructible.
    let mut module = Module::new();
    let a_ty = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    let arr = module.add_unnamed_type(TypeInner::Array { base: a_ty, size: ArraySize::Constant(2), stride: 4 });
    let info = validate(&module);
    assert!(info.type_flags(arr).unwrap().contains(TypeFlags::DATA));
    assert!(info.type_flags(arr).unwrap().contains(TypeFlags::SIZED));
    assert!(!info.type_flags(arr).unwrap().contains(TypeFlags::CONSTRUCTIBLE));

    // Total size limit.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_unnamed_type(TypeInner::Array { base: f32_ty, size: ArraySize::Constant(4), stride: 4 });
    let tiny = options().with_max_type_size(8);
    let error = expect_error_with(&module, &tiny, ValidationErrorKind::TypeTooLarge);
    assert_eq!(error.context.type_handle, Some(1));
}

#[test]
fn struct_type_rules() {
    // Valid struct.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let vec3_f32 = vector(&mut module, VectorSize::Tri, Scalar::F32);
    let s = struct_type(
        &mut module,
        "S",
        vec![
            member("a", f32_ty, 0, 4, 4),
            member("b", vec3_f32, 16, 16, 12),
        ],
        32,
    );
    let info = validate(&module);
    assert_eq!(info.type_layout(s).unwrap().align, 16);
    assert_eq!(info.type_layout(s).unwrap().size, Some(32));
    assert!(info.type_flags(s).unwrap().contains(TypeFlags::CONSTRUCTIBLE));
    assert!(info.type_flags(s).unwrap().contains(TypeFlags::HOST_SHAREABLE));
    assert!(!info.type_flags(s).unwrap().contains(TypeFlags::IO_SHAREABLE));

    // Empty struct.
    let mut module = Module::new();
    module.add_named_type("Empty", TypeInner::Struct { members: Vec::new(), size: 0 });
    expect_error(&module, ValidationErrorKind::EmptyStruct);

    // Non-storable member types.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let ptr_ty = module.add_unnamed_type(TypeInner::Pointer { base: f32_ty, space: AddressSpace::Function });
    struct_type(&mut module, "S", vec![member("p", ptr_ty, 0, 8, 8)], 8);
    let error = expect_error(&module, ValidationErrorKind::InvalidStructMember);
    assert_eq!(error.context.member_index, Some(0));

    let mut module = Module::new();
    let image = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    struct_type(&mut module, "S", vec![member("img", image, 0, 1, 0)], 0);
    expect_error(&module, ValidationErrorKind::InvalidStructMember);

    // Alignment: zero, non-power-of-two, below natural, misaligned offset.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    struct_type(&mut module, "S", vec![member("a", f32_ty, 0, 0, 4)], 4);
    expect_error(&module, ValidationErrorKind::StructMemberAlignment);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    struct_type(&mut module, "S", vec![member("a", f32_ty, 0, 3, 4)], 4);
    expect_error(&module, ValidationErrorKind::StructMemberAlignment);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    struct_type(&mut module, "S", vec![member("a", f32_ty, 0, 2, 4)], 4);
    expect_error(&module, ValidationErrorKind::StructMemberAlignment);

    let mut module = Module::new();
    let vec3_f32 = vector(&mut module, VectorSize::Tri, Scalar::F32);
    struct_type(&mut module, "S", vec![member("a", vec3_f32, 0, 8, 12)], 16);
    expect_error(&module, ValidationErrorKind::StructMemberAlignment);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    struct_type(
        &mut module,
        "S",
        vec![member("a", f32_ty, 0, 4, 4), member("b", f32_ty, 6, 4, 4)],
        12,
    );
    expect_error(&module, ValidationErrorKind::StructMemberAlignment);

    // Member size smaller than the natural size.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    struct_type(&mut module, "S", vec![member("a", f32_ty, 0, 4, 2)], 4);
    let error = expect_error(&module, ValidationErrorKind::StructMemberSize);
    assert_eq!(error.context.member_index, Some(0));

    // Overlap and out-of-bounds.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    struct_type(
        &mut module,
        "S",
        vec![member("a", f32_ty, 0, 4, 4), member("b", f32_ty, 0, 4, 4)],
        8,
    );
    let error = expect_error(&module, ValidationErrorKind::StructMemberOverlap);
    assert_eq!(error.context.member_index, Some(1));

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    struct_type(&mut module, "S", vec![member("a", f32_ty, 4, 4, 4)], 6);
    expect_error(&module, ValidationErrorKind::StructMemberOutOfBounds);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    struct_type(
        &mut module,
        "S",
        vec![member("a", f32_ty, 0, 4, 4), member("b", f32_ty, 4, 4, 8)],
        8,
    );
    expect_error(&module, ValidationErrorKind::StructMemberOutOfBounds);

    // STRUCT_LAYOUTS can be disabled: the layout arithmetic is skipped but
    // the rest of the type rules still run.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    struct_type(&mut module, "S", vec![member("a", f32_ty, 2, 4, 4)], 8);
    let relaxed = ValidationOptions {
        flags: ValidationFlags(ValidationFlags::ALL.0 & !ValidationFlags::STRUCT_LAYOUTS.0),
        ..ValidationOptions::default()
    };
    validate_with(&module, &relaxed).unwrap();

    // Out-of-range member handle.
    let mut module = Module::new();
    struct_type(&mut module, "S", vec![member("a", TypeHandle::new(7), 0, 4, 4)], 4);
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.member_index, Some(0));
    assert_eq!(error.context.type_handle, Some(7));
}

#[test]
fn struct_dynamic_array_position_rules() {
    // Valid: runtime-sized array as the last member.
    let mut module = Module::new();
    let u32_ty = scalar(&mut module, Scalar::U32);
    let f32_ty = scalar(&mut module, Scalar::F32);
    let dyn_array = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    let s = struct_type(
        &mut module,
        "S",
        vec![
            member("tag", u32_ty, 0, 4, 4),
            member("data", dyn_array, 4, 4, 0),
        ],
        4,
    );
    let info = validate(&module);
    assert!(!info.type_flags(s).unwrap().contains(TypeFlags::SIZED));
    assert!(!info.type_flags(s).unwrap().contains(TypeFlags::CONSTRUCTIBLE));
    assert!(info.type_flags(s).unwrap().contains(TypeFlags::DATA));
    assert!(info.type_flags(s).unwrap().contains(TypeFlags::HOST_SHAREABLE));

    // Unsized member that is not last.
    let mut module = Module::new();
    let u32_ty = scalar(&mut module, Scalar::U32);
    let f32_ty = scalar(&mut module, Scalar::F32);
    let dyn_array = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    struct_type(
        &mut module,
        "S",
        vec![
            member("data", dyn_array, 0, 4, 0),
            member("tag", u32_ty, 4, 4, 4),
        ],
        8,
    );
    let error = expect_error(&module, ValidationErrorKind::InvalidDynamicArrayPosition);
    assert_eq!(error.context.member_index, Some(0));

    // A struct ending in a runtime-sized array is itself unsized and cannot
    // be a struct member.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let dyn_array = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    let inner = struct_type(&mut module, "Inner", vec![member("data", dyn_array, 0, 4, 0)], 0);
    struct_type(&mut module, "Outer", vec![member("inner", inner, 0, 4, 4)], 8);
    expect_error(&module, ValidationErrorKind::InvalidDynamicArrayPosition);

    // A runtime-sized array starts beyond the declared struct size.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let dyn_array = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    struct_type(&mut module, "S", vec![member("data", dyn_array, 8, 4, 0)], 4);
    expect_error(&module, ValidationErrorKind::StructMemberOutOfBounds);
}

#[test]
fn cyclic_types_are_rejected() {
    // struct A { next: A }
    let mut module = Module::new();
    struct_type(&mut module, "A", vec![member("next", TypeHandle::new(0), 0, 4, 4)], 4);
    let error = expect_error(&module, ValidationErrorKind::CyclicType);
    assert_eq!(error.context.type_handle, Some(0));

    // struct A { xs: array<A, 1> }
    let mut module = Module::new();
    struct_type(&mut module, "A", vec![member("xs", TypeHandle::new(1), 0, 4, 4)], 4);
    module.add_unnamed_type(TypeInner::Array {
        base: TypeHandle::new(0),
        size: ArraySize::Constant(1),
        stride: 4,
    });
    let error = expect_error(&module, ValidationErrorKind::CyclicType);
    assert!(error.context.type_handle.is_some());
}

#[test]
fn forward_type_references_are_allowed_and_dependencies_report_first() {
    // Type 0 is a struct that refers to the f32 type at index 1.
    let mut module = Module::new();
    struct_type(&mut module, "Point", vec![member("x", TypeHandle::new(1), 0, 4, 4)], 4);
    scalar(&mut module, Scalar::F32);
    let info = validate(&module);
    assert_eq!(info.type_layout(TypeHandle::new(0)).unwrap().size, Some(4));

    // Distinct scalar handles with the same shape compare structurally.
    let mut module = Module::new();
    let a = scalar(&mut module, Scalar::F32);
    let b = scalar(&mut module, Scalar::F32);
    assert!(resolved_types_equal(
        &module,
        ResolvedType::value(ResolvedBase::Type(a)),
        ResolvedType::value(ResolvedBase::Scalar(Scalar::F32))
    ));
    assert!(resolved_types_equal(
        &module,
        ResolvedType::value(ResolvedBase::Type(a)),
        ResolvedType::value(ResolvedBase::Type(b))
    ));

    // An invalid dependency referenced by an earlier type is reported first.
    let mut module = Module::new();
    struct_type(&mut module, "S", vec![member("x", TypeHandle::new(1), 0, 4, 4)], 4);
    scalar(&mut module, Scalar::new(ScalarKind::Bool, 2));
    let error = expect_error(&module, ValidationErrorKind::InvalidScalarWidth);
    assert_eq!(error.context.type_handle, Some(1));
}

#[test]
fn max_type_size_limits_structs_arrays_and_matrices() {
    let tiny = options().with_max_type_size(8);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    struct_type(&mut module, "S", vec![member("a", f32_ty, 0, 4, 4), member("b", f32_ty, 4, 4, 4)], 12);
    expect_error_with(&module, &tiny, ValidationErrorKind::TypeTooLarge);

    let mut module = Module::new();
    matrix(&mut module, VectorSize::Quad, VectorSize::Quad, Scalar::F64);
    expect_error_with(&module, &tiny, ValidationErrorKind::TypeTooLarge);
}

#[test]
fn image_type_rules() {
    // Valid images.
    let mut module = Module::new();
    let sampled = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: true,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    let storage = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Storage {
            format: StorageFormat::Rgba8Unorm,
            access: StorageAccess::LOAD.union(StorageAccess::STORE),
        },
    });
    let external = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::External,
    });
    let cube_array = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::Cube,
        arrayed: true,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    let depth = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Depth { multi: true },
    });
    let info = validate(&module);
    assert!(info.type_flags(sampled).unwrap().contains(TypeFlags::ARGUMENT));
    assert!(!info.type_flags(sampled).unwrap().contains(TypeFlags::DATA));
    assert!(!info.type_flags(sampled).unwrap().contains(TypeFlags::CONSTRUCTIBLE));
    assert_eq!(info.type_layout(sampled).unwrap().size, None);
    let _ = (storage, external, cube_array, depth);

    // Write-only storage image is valid (unlike storage buffers).
    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Storage {
            format: StorageFormat::Rgba8Unorm,
            access: StorageAccess::STORE,
        },
    });
    validate(&module);

    // 3D images cannot be arrayed.
    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D3,
        arrayed: true,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    expect_error(&module, ValidationErrorKind::UnsupportedImageType);

    // External textures must be non-arrayed 2D.
    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D1,
        arrayed: false,
        class: ImageClass::External,
    });
    expect_error(&module, ValidationErrorKind::UnsupportedImageType);

    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: true,
        class: ImageClass::External,
    });
    expect_error(&module, ValidationErrorKind::UnsupportedImageType);

    // Capabilities: external, cube arrays, 16-bit norm storage formats.
    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::External,
    });
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);

    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::Cube,
        arrayed: true,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);

    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Storage {
            format: StorageFormat::R16Unorm,
            access: StorageAccess::LOAD,
        },
    });
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);

    // Bad sampled texel kinds.
    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Bool, multi: false },
    });
    expect_error(&module, ValidationErrorKind::InvalidImageClass);

    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::AbstractInt, multi: false },
    });
    expect_error(&module, ValidationErrorKind::InvalidImageClass);

    // Storage image access bits.
    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Storage {
            format: StorageFormat::R32Float,
            access: StorageAccess::NONE,
        },
    });
    expect_error(&module, ValidationErrorKind::InvalidStorageAccess);

    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Storage {
            format: StorageFormat::R32Float,
            access: StorageAccess::STORE.union(StorageAccess::ATOMIC),
        },
    });
    expect_error(&module, ValidationErrorKind::InvalidStorageAccess);

    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Storage {
            format: StorageFormat::R32Float,
            access: StorageAccess(0x10),
        },
    });
    expect_error(&module, ValidationErrorKind::InvalidStorageAccess);
}

#[test]
fn sampler_acceleration_and_ray_query_types() {
    let mut module = Module::new();
    let sampler = module.add_unnamed_type(TypeInner::Sampler { comparison: false });
    let comparison = module.add_unnamed_type(TypeInner::Sampler { comparison: true });
    let accel = module.add_unnamed_type(TypeInner::AccelerationStructure { vertex_return: false });
    let accel_vertex = module.add_unnamed_type(TypeInner::AccelerationStructure { vertex_return: true });
    let query = module.add_unnamed_type(TypeInner::RayQuery { vertex_return: false });
    let query_vertex = module.add_unnamed_type(TypeInner::RayQuery { vertex_return: true });
    let info = validate(&module);
    assert!(info.type_flags(sampler).unwrap().contains(TypeFlags::ARGUMENT));
    assert!(info.type_flags(comparison).unwrap().contains(TypeFlags::ARGUMENT));
    assert!(info.type_flags(accel).unwrap().contains(TypeFlags::ARGUMENT));
    assert!(info.type_flags(query).unwrap().contains(TypeFlags::CONSTRUCTIBLE));
    assert!(info.type_flags(query).unwrap().contains(TypeFlags::DATA));
    assert!(!info.type_flags(query).unwrap().contains(TypeFlags::ARGUMENT));
    let _ = (accel_vertex, query_vertex);

    // Missing RAY_QUERY capability.
    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::RayQuery { vertex_return: false });
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);

    // vertex_return requires RAY_HIT_VERTEX_POSITION as well.
    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::AccelerationStructure { vertex_return: true });
    let ray_only = options().with_capabilities(Capabilities::RAY_QUERY);
    expect_error_with(&module, &ray_only, ValidationErrorKind::MissingCapability);

    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::RayQuery { vertex_return: true });
    let ray_only = options().with_capabilities(Capabilities::RAY_QUERY);
    expect_error_with(&module, &ray_only, ValidationErrorKind::MissingCapability);

    let mut module = Module::new();
    module.add_unnamed_type(TypeInner::RayQuery { vertex_return: true });
    let both = options().with_capabilities(Capabilities::RAY_QUERY.union(Capabilities::RAY_HIT_VERTEX_POSITION));
    validate_with(&module, &both).unwrap();
}

#[test]
fn binding_array_type_rules() {
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let image = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    let sampler = module.add_unnamed_type(TypeInner::Sampler { comparison: false });
    let s = struct_type(&mut module, "S", vec![member("x", f32_ty, 0, 4, 4)], 4);
    let ba_image = module.add_unnamed_type(TypeInner::BindingArray { base: image, size: ArraySize::Constant(4) });
    let ba_sampler = module.add_unnamed_type(TypeInner::BindingArray { base: sampler, size: ArraySize::Constant(2) });
    let ba_struct = module.add_unnamed_type(TypeInner::BindingArray { base: s, size: ArraySize::Constant(2) });
    let info = validate(&module);
    for handle in [ba_image, ba_sampler, ba_struct] {
        let flags = info.type_flags(handle).unwrap();
        assert!(flags.contains(TypeFlags::HOST_SHAREABLE));
        assert!(flags.contains(TypeFlags::SIZED));
        assert!(!flags.contains(TypeFlags::DATA));
        assert!(!flags.contains(TypeFlags::CONSTRUCTIBLE));
        assert!(!flags.contains(TypeFlags::ARGUMENT));
    }

    // Capability gate.
    let mut module = Module::new();
    let image = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    module.add_unnamed_type(TypeInner::BindingArray { base: image, size: ArraySize::Constant(4) });
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);

    // Zero size.
    let mut module = Module::new();
    let image = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    module.add_unnamed_type(TypeInner::BindingArray { base: image, size: ArraySize::Constant(0) });
    expect_error(&module, ValidationErrorKind::InvalidArraySize);

    // Invalid base types: external image, pointer, ray query, bool.
    let mut module = Module::new();
    let external = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::External,
    });
    module.add_unnamed_type(TypeInner::BindingArray { base: external, size: ArraySize::Constant(2) });
    expect_error(&module, ValidationErrorKind::InvalidBindingArrayBase);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let ptr_ty = module.add_unnamed_type(TypeInner::Pointer { base: f32_ty, space: AddressSpace::Function });
    module.add_unnamed_type(TypeInner::BindingArray { base: ptr_ty, size: ArraySize::Constant(2) });
    expect_error(&module, ValidationErrorKind::InvalidBindingArrayBase);

    let mut module = Module::new();
    let query = module.add_unnamed_type(TypeInner::RayQuery { vertex_return: false });
    module.add_unnamed_type(TypeInner::BindingArray { base: query, size: ArraySize::Constant(2) });
    expect_error(&module, ValidationErrorKind::InvalidBindingArrayBase);

    let mut module = Module::new();
    let bool_ty = scalar(&mut module, Scalar::BOOL);
    module.add_unnamed_type(TypeInner::BindingArray { base: bool_ty, size: ArraySize::Constant(2) });
    expect_error(&module, ValidationErrorKind::InvalidBindingArrayBase);

    // Runtime-sized binding array: unsized, still HOST_SHAREABLE.
    let mut module = Module::new();
    let image = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    let ba = module.add_unnamed_type(TypeInner::BindingArray { base: image, size: ArraySize::Dynamic });
    let info = validate(&module);
    assert!(!info.type_flags(ba).unwrap().contains(TypeFlags::SIZED));
    assert!(info.type_flags(ba).unwrap().contains(TypeFlags::HOST_SHAREABLE));
}

// ===========================================================================
// Global expression validation
// ===========================================================================

fn std_module() -> (Module, StdTypes) {
    let mut module = Module::new();
    let types = std_types(&mut module);
    (module, types)
}

fn append_global_expect(
    module: &mut Module,
    expression: Expression,
    expected: ValidationErrorKind,
) -> ValidationError {
    module.add_global_expression(expression);
    let index = (module.global_expressions.len() - 1) as u32;
    let error = expect_error(module, expected);
    assert_eq!(
        error.context.expression_handle,
        Some(index),
        "error should be located at the appended expression"
    );
    error
}

#[test]
fn global_expression_operand_order_and_handles() {
    // Operand index must be strictly smaller than the user.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    module.add_global_expression(Expression::f32(1.0)); // 0
    module.add_global_expression(Expression::binary(
        BinaryOperator::Add,
        ExpressionHandle::new(0),
        ExpressionHandle::new(1),
    )); // 1: self-reference
    let error = expect_error(&module, ValidationErrorKind::ExpressionOperandOutOfOrder);
    assert_eq!(error.context.expression_handle, Some(1));
    assert_eq!(error.context.operand_handle, Some(1));

    // Forward reference to a later expression.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    module.add_global_expression(Expression::unary(UnaryOperator::Negate, ExpressionHandle::new(1))); // 0
    module.add_global_expression(Expression::f32(1.0)); // 1
    let error = expect_error(&module, ValidationErrorKind::ExpressionOperandOutOfOrder);
    assert_eq!(error.context.expression_handle, Some(0));
    assert_eq!(error.context.operand_handle, Some(1));

    // Out-of-range operand handle is an InvalidHandle (checked before order).
    let mut module = Module::new();
    let _t = std_types(&mut module);
    module.add_global_expression(Expression::splat(VectorSize::Bi, ExpressionHandle::new(7)));
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.expression_handle, Some(0));
    assert_eq!(error.context.operand_handle, Some(7));

    // Constant/override handles are module-level, not expression operands.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    module.add_global_expression(Expression::constant(ConstantHandle::new(3)));
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.constant_handle, Some(3));
    assert_eq!(error.context.expression_handle, Some(0));

    let mut module = Module::new();
    let _t = std_types(&mut module);
    module.add_global_expression(Expression::override_value(OverrideHandle::new(2)));
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.override_handle, Some(2));
    assert_eq!(error.context.expression_handle, Some(0));

    // An out-of-range type handle in a global expression.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    module.add_global_expression(Expression::zero_value(TypeHandle::new(99)));
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.type_handle, Some(99));
    assert_eq!(error.context.expression_handle, Some(0));

    // A constant whose declared type is non-constructible is reported when it
    // is referenced from a global expression (the invalid constant is caught
    // before the constant pass because global expressions come first).
    let mut module = Module::new();
    let t = std_types(&mut module);
    let ptr_ty = module.add_unnamed_type(TypeInner::Pointer { base: t.f32, space: AddressSpace::Function });
    let init = module.add_global_expression(Expression::f32(1.0));
    module.add_constant(Constant::new(Some("BAD"), ptr_ty, init));
    module.add_global_expression(Expression::constant(ConstantHandle::new(0)));
    let error = expect_error(&module, ValidationErrorKind::InvalidConstantType);
    assert_eq!(error.context.constant_handle, Some(0));
    assert_eq!(error.context.expression_handle, Some(1));
}

#[test]
fn global_expressions_reject_function_only_variants() {
    fn check_not_allowed(expression: Expression) {
        let mut module = Module::new();
        let _t = std_types(&mut module);
        module.add_global_expression(Expression::f32(0.0)); // 0
        module.add_global_expression(expression);
        let error = expect_error(&module, ValidationErrorKind::ExpressionNotAllowedInGlobal);
        assert_eq!(error.context.expression_handle, Some(1), "{}", error.message);
    }
    check_not_allowed(Expression::load(ExpressionHandle::new(0)));
    check_not_allowed(Expression::local_variable(LocalVariableHandle::new(0)));
    check_not_allowed(Expression::global_variable(GlobalVariableHandle::new(0)));
    check_not_allowed(Expression::function_argument(0));
    check_not_allowed(Expression::call_result(FunctionHandle::new(0)));
    check_not_allowed(Expression::atomic_result(TypeHandle::new(0), false));
    check_not_allowed(Expression::workgroup_uniform_load_result(TypeHandle::new(0)));
    check_not_allowed(Expression::array_length(ExpressionHandle::new(0)));
    check_not_allowed(Expression::image_query(ExpressionHandle::new(0), ImageQuery::NumLevels));
    check_not_allowed(Expression::derivative(
        DerivativeAxis::X,
        DerivativeControl::None,
        ExpressionHandle::new(0),
    ));
    check_not_allowed(Expression::load(ExpressionHandle::new(9)));
}

#[test]
fn global_expression_literal_rules() {
    let mut module = Module::new();
    let _t = std_types(&mut module);
    module.add_global_expression(Expression::literal(Literal::F32(f32::NAN)));
    expect_error(&module, ValidationErrorKind::LiteralNotFinite);

    let mut module = Module::new();
    let _t = std_types(&mut module);
    module.add_global_expression(Expression::literal(Literal::F64(f64::INFINITY)));
    expect_error(&module, ValidationErrorKind::LiteralNotFinite);

    let mut module = Module::new();
    let _t = std_types(&mut module);
    module.add_global_expression(Expression::literal(Literal::F16(F16::from_bits(0x7c00))));
    expect_error(&module, ValidationErrorKind::LiteralNotFinite);

    let mut module = Module::new();
    let _t = std_types(&mut module);
    module.add_global_expression(Expression::literal(Literal::AbstractInt(1)));
    expect_error(&module, ValidationErrorKind::AbstractLiteral);

    let mut module = Module::new();
    let _t = std_types(&mut module);
    module.add_global_expression(Expression::literal(Literal::AbstractFloat(1.0)));
    expect_error(&module, ValidationErrorKind::AbstractLiteral);

    // f16/f64 literals need the capability.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    module.add_global_expression(Expression::literal(Literal::F16(F16::from_f32(1.0))));
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);

    let mut module = Module::new();
    let _t = std_types(&mut module);
    module.add_global_expression(Expression::f64(1.0));
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);

    // Valid literal types.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    module.add_global_expression(Expression::f32(1.5)); // 0
    module.add_global_expression(Expression::i32(-1)); // 1
    module.add_global_expression(Expression::u32(7)); // 2
    module.add_global_expression(Expression::boolean(true)); // 3
    module.add_global_expression(Expression::f64(2.5)); // 4
    module.add_global_expression(Expression::literal(Literal::F16(F16::from_f32(1.0)))); // 5
    module.add_global_expression(Expression::literal(Literal::I16(-2))); // 6
    let info = validate(&module);
    let ty = |index: usize| info.global_expression_types[index].base;
    assert_eq!(ty(0), ResolvedBase::Scalar(Scalar::F32));
    assert_eq!(ty(1), ResolvedBase::Scalar(Scalar::I32));
    assert_eq!(ty(2), ResolvedBase::Scalar(Scalar::U32));
    assert_eq!(ty(3), ResolvedBase::Scalar(Scalar::BOOL));
    assert_eq!(ty(4), ResolvedBase::Scalar(Scalar::F64));
    assert_eq!(ty(5), ResolvedBase::Scalar(Scalar::F16));
    assert_eq!(ty(6), ResolvedBase::Scalar(Scalar::I16));
}

#[test]
fn global_expression_unary_binary_select_errors() {
    // Unary.
    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::boolean(true));
    append_global_expect(
        &mut module,
        Expression::unary(UnaryOperator::Negate, ExpressionHandle::new(0)),
        ValidationErrorKind::InvalidUnaryOperand,
    );

    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::f32(1.0));
    append_global_expect(
        &mut module,
        Expression::unary(UnaryOperator::LogicalNot, ExpressionHandle::new(0)),
        ValidationErrorKind::InvalidUnaryOperand,
    );

    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::f32(1.0));
    append_global_expect(
        &mut module,
        Expression::unary(UnaryOperator::BitwiseNot, ExpressionHandle::new(0)),
        ValidationErrorKind::InvalidUnaryOperand,
    );

    // Binary.
    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::f32(1.0));
    module.add_global_expression(Expression::u32(2));
    append_global_expect(
        &mut module,
        Expression::binary(BinaryOperator::Add, ExpressionHandle::new(0), ExpressionHandle::new(1)),
        ValidationErrorKind::InvalidBinaryOperand,
    );

    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::boolean(true));
    module.add_global_expression(Expression::boolean(false));
    append_global_expect(
        &mut module,
        Expression::binary(BinaryOperator::Add, ExpressionHandle::new(0), ExpressionHandle::new(1)),
        ValidationErrorKind::InvalidBinaryOperand,
    );

    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::f32(1.0));
    module.add_global_expression(Expression::u32(2));
    append_global_expect(
        &mut module,
        Expression::binary(BinaryOperator::Less, ExpressionHandle::new(0), ExpressionHandle::new(1)),
        ValidationErrorKind::InvalidBinaryOperand,
    );

    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::f32(1.0));
    module.add_global_expression(Expression::u32(2));
    append_global_expect(
        &mut module,
        Expression::binary(BinaryOperator::Equal, ExpressionHandle::new(0), ExpressionHandle::new(1)),
        ValidationErrorKind::InvalidBinaryOperand,
    );

    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::f32(1.0));
    module.add_global_expression(Expression::f32(2.0));
    append_global_expect(
        &mut module,
        Expression::binary(BinaryOperator::LogicalAnd, ExpressionHandle::new(0), ExpressionHandle::new(1)),
        ValidationErrorKind::InvalidBinaryOperand,
    );

    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::f32(1.0));
    module.add_global_expression(Expression::f32(2.0));
    append_global_expect(
        &mut module,
        Expression::binary(BinaryOperator::And, ExpressionHandle::new(0), ExpressionHandle::new(1)),
        ValidationErrorKind::InvalidBinaryOperand,
    );

    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::boolean(true));
    module.add_global_expression(Expression::boolean(false));
    append_global_expect(
        &mut module,
        Expression::binary(BinaryOperator::ExclusiveOr, ExpressionHandle::new(0), ExpressionHandle::new(1)),
        ValidationErrorKind::InvalidBinaryOperand,
    );

    // Shifts: integer left operand, unsigned-integer right operand of the same
    // shape.
    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::f32(1.0));
    module.add_global_expression(Expression::u32(2));
    append_global_expect(
        &mut module,
        Expression::binary(BinaryOperator::ShiftLeft, ExpressionHandle::new(0), ExpressionHandle::new(1)),
        ValidationErrorKind::InvalidBinaryOperand,
    );

    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::i32(1));
    module.add_global_expression(Expression::i32(2));
    append_global_expect(
        &mut module,
        Expression::binary(BinaryOperator::ShiftRight, ExpressionHandle::new(0), ExpressionHandle::new(1)),
        ValidationErrorKind::InvalidBinaryOperand,
    );

    // Select.
    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::f32(1.0));
    module.add_global_expression(Expression::f32(2.0));
    module.add_global_expression(Expression::f32(3.0));
    append_global_expect(
        &mut module,
        Expression::select(ExpressionHandle::new(0), ExpressionHandle::new(1), ExpressionHandle::new(2)),
        ValidationErrorKind::InvalidSelectOperand,
    );

    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::boolean(true));
    module.add_global_expression(Expression::f32(1.0));
    module.add_global_expression(Expression::u32(2));
    append_global_expect(
        &mut module,
        Expression::select(ExpressionHandle::new(0), ExpressionHandle::new(1), ExpressionHandle::new(2)),
        ValidationErrorKind::InvalidSelectOperand,
    );

    // A bool vector condition requires a vector value (not a scalar).
    let (mut module, t) = std_module();
    let vec2_bool = module.add_unnamed_type(TypeInner::Vector {
        size: VectorSize::Bi,
        scalar: Scalar::BOOL,
    });
    module.add_global_expression(Expression::zero_value(vec2_bool)); // 0
    module.add_global_expression(Expression::f32(1.0)); // 1
    module.add_global_expression(Expression::f32(2.0)); // 2
    append_global_expect(
        &mut module,
        Expression::select(ExpressionHandle::new(0), ExpressionHandle::new(1), ExpressionHandle::new(2)),
        ValidationErrorKind::InvalidSelectOperand,
    );
    let _ = (vec2_bool, t.vec2f);
}

#[test]
fn global_expression_splat_swizzle_compose_zero_errors() {
    // splat of a vector.
    let (mut module, t) = std_module();
    module.add_global_expression(Expression::zero_value(t.vec2f));
    append_global_expect(
        &mut module,
        Expression::splat(VectorSize::Bi, ExpressionHandle::new(0)),
        ValidationErrorKind::InvalidSplatOperand,
    );

    // swizzle of a scalar.
    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::f32(1.0));
    append_global_expect(
        &mut module,
        Expression::swizzle(
            VectorSize::Bi,
            ExpressionHandle::new(0),
            [SwizzleComponent::X, SwizzleComponent::Y, SwizzleComponent::X, SwizzleComponent::X],
        ),
        ValidationErrorKind::InvalidSwizzleOperand,
    );

    // swizzle component outside the source vector size.
    let (mut module, t) = std_module();
    module.add_global_expression(Expression::zero_value(t.vec2f));
    append_global_expect(
        &mut module,
        Expression::swizzle(
            VectorSize::Tri,
            ExpressionHandle::new(0),
            [SwizzleComponent::X, SwizzleComponent::Z, SwizzleComponent::Y, SwizzleComponent::X],
        ),
        ValidationErrorKind::InvalidSwizzleComponent,
    );

    // compose target is a scalar.
    let (mut module, t) = std_module();
    module.add_global_expression(Expression::f32(1.0));
    append_global_expect(
        &mut module,
        Expression::compose(t.f32, vec![ExpressionHandle::new(0)]),
        ValidationErrorKind::InvalidComposeType,
    );

    // compose vector count.
    let (mut module, t) = std_module();
    module.add_global_expression(Expression::f32(1.0));
    append_global_expect(
        &mut module,
        Expression::compose(t.vec2f, vec![ExpressionHandle::new(0)]),
        ValidationErrorKind::ComposeComponentCount,
    );

    // compose vector component type.
    let (mut module, t) = std_module();
    module.add_global_expression(Expression::u32(1));
    module.add_global_expression(Expression::u32(2));
    append_global_expect(
        &mut module,
        Expression::compose(t.vec2f, vec![ExpressionHandle::new(0), ExpressionHandle::new(1)]),
        ValidationErrorKind::ComposeComponentType,
    );

    // A matrix is composed from column vectors, not flat scalars.
    let (mut module, _t) = std_module();
    let mat2 = matrix(&mut module, VectorSize::Bi, VectorSize::Bi, Scalar::F32);
    module.add_global_expression(Expression::f32(1.0));
    module.add_global_expression(Expression::f32(2.0));
    module.add_global_expression(Expression::f32(3.0));
    module.add_global_expression(Expression::f32(4.0));
    append_global_expect(
        &mut module,
        Expression::compose(
            mat2,
            vec![
                ExpressionHandle::new(0),
                ExpressionHandle::new(1),
                ExpressionHandle::new(2),
                ExpressionHandle::new(3),
            ],
        ),
        ValidationErrorKind::ComposeComponentCount,
    );

    // compose array count and element type.
    let (mut module, t) = std_module();
    let arr = module.add_unnamed_type(TypeInner::Array {
        base: t.f32,
        size: ArraySize::Constant(2),
        stride: 4,
    });
    module.add_global_expression(Expression::f32(1.0));
    append_global_expect(
        &mut module,
        Expression::compose(arr, vec![ExpressionHandle::new(0)]),
        ValidationErrorKind::ComposeComponentCount,
    );

    let (mut module, t) = std_module();
    let arr = module.add_unnamed_type(TypeInner::Array {
        base: t.f32,
        size: ArraySize::Constant(2),
        stride: 4,
    });
    module.add_global_expression(Expression::u32(1));
    module.add_global_expression(Expression::u32(2));
    append_global_expect(
        &mut module,
        Expression::compose(arr, vec![ExpressionHandle::new(0), ExpressionHandle::new(1)]),
        ValidationErrorKind::ComposeComponentType,
    );

    // Dynamic arrays cannot be constructed.
    let (mut module, t) = std_module();
    let dyn_arr = module.add_unnamed_type(TypeInner::Array {
        base: t.f32,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    module.add_global_expression(Expression::f32(1.0));
    append_global_expect(
        &mut module,
        Expression::compose(dyn_arr, vec![ExpressionHandle::new(0)]),
        ValidationErrorKind::InvalidComposeType,
    );

    // Struct compose: wrong count / wrong component type.
    let (mut module, t) = std_module();
    let s = struct_type(&mut module, "S", vec![member("a", t.f32, 0, 4, 4)], 4);
    module.add_global_expression(Expression::f32(1.0));
    append_global_expect(
        &mut module,
        Expression::compose(s, vec![ExpressionHandle::new(0), ExpressionHandle::new(0)]),
        ValidationErrorKind::ComposeComponentCount,
    );

    let (mut module, t) = std_module();
    let s = struct_type(&mut module, "S", vec![member("a", t.f32, 0, 4, 4)], 4);
    module.add_global_expression(Expression::u32(1));
    append_global_expect(
        &mut module,
        Expression::compose(s, vec![ExpressionHandle::new(0)]),
        ValidationErrorKind::ComposeComponentType,
    );

    // zero_value requires a constructible type.
    let (mut module, t) = std_module();
    let ptr_ty = module.add_unnamed_type(TypeInner::Pointer { base: t.f32, space: AddressSpace::Function });
    append_global_expect(
        &mut module,
        Expression::zero_value(ptr_ty),
        ValidationErrorKind::InvalidZeroValueType,
    );

    let (mut module, _t) = std_module();
    let atomic_ty = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    append_global_expect(
        &mut module,
        Expression::zero_value(atomic_ty),
        ValidationErrorKind::InvalidZeroValueType,
    );
}

#[test]
fn global_expression_access_errors_and_types() {
    let (mut module, t) = std_module();
    let s = struct_type(&mut module, "S", vec![member("a", t.f32, 0, 4, 4)], 4);
    let arr2 = module.add_unnamed_type(TypeInner::Array {
        base: t.f32,
        size: ArraySize::Constant(2),
        stride: 4,
    });
    let mat2 = matrix(&mut module, VectorSize::Bi, VectorSize::Bi, Scalar::F32);
    let _ = s;

    // Valid access types: vector element is a computed scalar, matrix column a
    // computed vector, struct member and array element use arena handles.
    module.add_global_expression(Expression::zero_value(t.vec4f)); // 0
    module.add_global_expression(Expression::access_index(ExpressionHandle::new(0), 2)); // 1 -> Scalar(F32)
    module.add_global_expression(Expression::zero_value(mat2)); // 2
    module.add_global_expression(Expression::access_index(ExpressionHandle::new(2), 1)); // 3 -> Vector(Bi,F32)
    module.add_global_expression(Expression::zero_value(s)); // 4
    module.add_global_expression(Expression::access_index(ExpressionHandle::new(4), 0)); // 5 -> Type(f32 handle)
    module.add_global_expression(Expression::zero_value(arr2)); // 6
    module.add_global_expression(Expression::access_index(ExpressionHandle::new(6), 1)); // 7 -> Type(f32)
    module.add_global_expression(Expression::u32(1)); // 8
    module.add_global_expression(Expression::access(ExpressionHandle::new(6), ExpressionHandle::new(8))); // 9 -> Type(f32)
    module.add_global_expression(Expression::access(ExpressionHandle::new(0), ExpressionHandle::new(8))); // 10 -> Scalar(F32)
    let info = validate(&module);
    let base = |index: usize| info.global_expression_types[index].base;
    assert_eq!(base(1), ResolvedBase::Scalar(Scalar::F32));
    assert_eq!(
        base(3),
        ResolvedBase::Vector {
            size: VectorSize::Bi,
            scalar: Scalar::F32
        }
    );
    assert_eq!(base(5), ResolvedBase::Type(t.f32));
    assert_eq!(base(7), ResolvedBase::Type(t.f32));
    assert_eq!(base(9), ResolvedBase::Type(t.f32));
    assert_eq!(base(10), ResolvedBase::Scalar(Scalar::F32));

    // AccessIndex on a scalar base.
    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::f32(1.0));
    append_global_expect(
        &mut module,
        Expression::access_index(ExpressionHandle::new(0), 0),
        ValidationErrorKind::InvalidAccessBase,
    );

    // AccessIndex out of bounds on a vector.
    let (mut module, t) = std_module();
    module.add_global_expression(Expression::zero_value(t.vec2f));
    append_global_expect(
        &mut module,
        Expression::access_index(ExpressionHandle::new(0), 2),
        ValidationErrorKind::AccessOutOfBounds,
    );

    // AccessIndex out of bounds on a struct.
    let (mut module, t) = std_module();
    let s = struct_type(&mut module, "S", vec![member("a", t.f32, 0, 4, 4)], 4);
    module.add_global_expression(Expression::zero_value(s));
    append_global_expect(
        &mut module,
        Expression::access_index(ExpressionHandle::new(0), 1),
        ValidationErrorKind::AccessOutOfBounds,
    );

    // Dynamic access of a struct is rejected.
    let (mut module, t) = std_module();
    let s = struct_type(&mut module, "S", vec![member("a", t.f32, 0, 4, 4)], 4);
    module.add_global_expression(Expression::zero_value(s)); // 0
    module.add_global_expression(Expression::u32(0)); // 1
    append_global_expect(
        &mut module,
        Expression::access(ExpressionHandle::new(0), ExpressionHandle::new(1)),
        ValidationErrorKind::InvalidAccessBase,
    );

    // Non-integer dynamic index.
    let (mut module, t) = std_module();
    let arr2 = module.add_unnamed_type(TypeInner::Array {
        base: t.f32,
        size: ArraySize::Constant(2),
        stride: 4,
    });
    module.add_global_expression(Expression::zero_value(arr2)); // 0
    module.add_global_expression(Expression::f32(0.0)); // 1
    append_global_expect(
        &mut module,
        Expression::access(ExpressionHandle::new(0), ExpressionHandle::new(1)),
        ValidationErrorKind::InvalidAccessIndexType,
    );

    // Literal out-of-bounds and negative dynamic indices.
    let (mut module, t) = std_module();
    let arr2 = module.add_unnamed_type(TypeInner::Array {
        base: t.f32,
        size: ArraySize::Constant(2),
        stride: 4,
    });
    module.add_global_expression(Expression::zero_value(arr2)); // 0
    module.add_global_expression(Expression::u32(2)); // 1
    append_global_expect(
        &mut module,
        Expression::access(ExpressionHandle::new(0), ExpressionHandle::new(1)),
        ValidationErrorKind::AccessOutOfBounds,
    );

    let (mut module, t) = std_module();
    let arr2 = module.add_unnamed_type(TypeInner::Array {
        base: t.f32,
        size: ArraySize::Constant(2),
        stride: 4,
    });
    module.add_global_expression(Expression::zero_value(arr2)); // 0
    module.add_global_expression(Expression::i32(-1)); // 1
    append_global_expect(
        &mut module,
        Expression::access(ExpressionHandle::new(0), ExpressionHandle::new(1)),
        ValidationErrorKind::NegativeAccessIndex,
    );
}

#[test]
fn global_expression_cast_and_bitcast_rules() {
    // Matrix -> non-float scalar kind is invalid.
    let (mut module, _t) = std_module();
    let mat2 = matrix(&mut module, VectorSize::Bi, VectorSize::Bi, Scalar::F32);
    module.add_global_expression(Expression::zero_value(mat2)); // 0
    append_global_expect(
        &mut module,
        Expression::cast(ExpressionHandle::new(0), Scalar::I32),
        ValidationErrorKind::InvalidCastOperand,
    );

    // Struct operands cannot be cast.
    let (mut module, t) = std_module();
    let s = struct_type(&mut module, "S", vec![member("a", t.f32, 0, 4, 4)], 4);
    module.add_global_expression(Expression::zero_value(s)); // 0
    append_global_expect(
        &mut module,
        Expression::cast(ExpressionHandle::new(0), Scalar::U32),
        ValidationErrorKind::InvalidCastOperand,
    );

    // Casting to f16 requires the capability.
    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::f32(1.0)); // 0
    module.add_global_expression(Expression::cast(ExpressionHandle::new(0), Scalar::F16));
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);

    // Valid casts preserve shape and produce computed types.
    let (mut module, t) = std_module();
    module.add_global_expression(Expression::f32(1.0)); // 0
    module.add_global_expression(Expression::cast(ExpressionHandle::new(0), Scalar::U32)); // 1
    module.add_global_expression(Expression::zero_value(t.vec2f)); // 2
    module.add_global_expression(Expression::cast(ExpressionHandle::new(2), Scalar::I32)); // 3
    let info = validate(&module);
    assert_eq!(info.global_expression_types[1].base, ResolvedBase::Scalar(Scalar::U32));
    assert_eq!(
        info.global_expression_types[3].base,
        ResolvedBase::Vector {
            size: VectorSize::Bi,
            scalar: Scalar::I32
        }
    );

    // Bitcast requires equal byte widths and numeric scalar/vector operands.
    let (mut module, t) = std_module();
    module.add_global_expression(Expression::f32(1.0)); // 0
    append_global_expect(
        &mut module,
        Expression::bitcast(ExpressionHandle::new(0), t.vec2f),
        ValidationErrorKind::InvalidBitcastType,
    );

    let (mut module, t) = std_module();
    module.add_global_expression(Expression::boolean(true)); // 0
    append_global_expect(
        &mut module,
        Expression::bitcast(ExpressionHandle::new(0), t.u32),
        ValidationErrorKind::InvalidBitcastType,
    );

    let (mut module, t) = std_module();
    let s = struct_type(&mut module, "S", vec![member("a", t.f32, 0, 4, 4)], 4);
    module.add_global_expression(Expression::f32(1.0)); // 0
    append_global_expect(
        &mut module,
        Expression::bitcast(ExpressionHandle::new(0), s),
        ValidationErrorKind::InvalidBitcastType,
    );

    // Valid bitcasts: f32 -> u32, vec2<f32> -> vec2<u32>.
    let (mut module, t) = std_module();
    module.add_global_expression(Expression::f32(1.0)); // 0
    module.add_global_expression(Expression::bitcast(ExpressionHandle::new(0), t.u32)); // 1
    module.add_global_expression(Expression::zero_value(t.vec2f)); // 2
    module.add_global_expression(Expression::bitcast(ExpressionHandle::new(2), t.vec2u)); // 3
    let info = validate(&module);
    assert_eq!(info.global_expression_types[1].base, ResolvedBase::Type(t.u32));
    assert_eq!(info.global_expression_types[3].base, ResolvedBase::Type(t.vec2u));
}

#[test]
fn global_expression_math_and_relational_rules() {
    // Wrong argument count.
    let (mut module, t) = std_module();
    module.add_global_expression(Expression::zero_value(t.vec2f));
    append_global_expect(
        &mut module,
        Expression::math(MathFunction::Dot, ExpressionHandle::new(0)),
        ValidationErrorKind::InvalidMathCall,
    );

    // Wrong operand type.
    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::i32(1));
    append_global_expect(
        &mut module,
        Expression::math(MathFunction::Sqrt, ExpressionHandle::new(0)),
        ValidationErrorKind::InvalidMathCall,
    );

    // modf/frexp are not representable in this IR.
    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::f32(1.0));
    append_global_expect(
        &mut module,
        Expression::math(MathFunction::Modf, ExpressionHandle::new(0)),
        ValidationErrorKind::InvalidMathCall,
    );
    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::f32(1.0));
    append_global_expect(
        &mut module,
        Expression::math(MathFunction::Frexp, ExpressionHandle::new(0)),
        ValidationErrorKind::InvalidMathCall,
    );

    // transpose/determinant require a matrix.
    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::f32(1.0));
    append_global_expect(
        &mut module,
        Expression::math(MathFunction::Transpose, ExpressionHandle::new(0)),
        ValidationErrorKind::InvalidMathCall,
    );

    // cross requires vec3.
    let (mut module, t) = std_module();
    module.add_global_expression(Expression::zero_value(t.vec2f)); // 0
    append_global_expect(
        &mut module,
        Expression::math2(MathFunction::Cross, ExpressionHandle::new(0), ExpressionHandle::new(0)),
        ValidationErrorKind::InvalidMathCall,
    );

    // mix requires matching float types (or a scalar interpolant).
    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::f32(1.0)); // 0
    module.add_global_expression(Expression::u32(2)); // 1
    module.add_global_expression(Expression::f32(3.0)); // 2
    append_global_expect(
        &mut module,
        Expression::math3(
            MathFunction::Mix,
            ExpressionHandle::new(0),
            ExpressionHandle::new(1),
            ExpressionHandle::new(2),
        ),
        ValidationErrorKind::InvalidMathCall,
    );

    // extractBits offset/count must be u32 scalars.
    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::u32(1)); // 0
    module.add_global_expression(Expression::f32(0.0)); // 1
    module.add_global_expression(Expression::u32(8)); // 2
    append_global_expect(
        &mut module,
        Expression::math3(
            MathFunction::ExtractBits,
            ExpressionHandle::new(0),
            ExpressionHandle::new(1),
            ExpressionHandle::new(2),
        ),
        ValidationErrorKind::InvalidMathCall,
    );

    // Relational operand rules.
    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::boolean(true));
    append_global_expect(
        &mut module,
        Expression::relational(RelationalFunction::All, ExpressionHandle::new(0)),
        ValidationErrorKind::InvalidRelationalOperand,
    );

    let (mut module, _t) = std_module();
    module.add_global_expression(Expression::i32(1));
    append_global_expect(
        &mut module,
        Expression::relational(RelationalFunction::IsNan, ExpressionHandle::new(0)),
        ValidationErrorKind::InvalidRelationalOperand,
    );

    // Valid relational result shapes.
    let (mut module, t) = std_module();
    let vec2_bool = module.add_unnamed_type(TypeInner::Vector {
        size: VectorSize::Bi,
        scalar: Scalar::BOOL,
    });
    module.add_global_expression(Expression::zero_value(vec2_bool)); // 0
    module.add_global_expression(Expression::relational(RelationalFunction::Any, ExpressionHandle::new(0))); // 1
    module.add_global_expression(Expression::f32(1.0)); // 2
    module.add_global_expression(Expression::relational(RelationalFunction::IsInf, ExpressionHandle::new(2))); // 3
    module.add_global_expression(Expression::zero_value(t.vec3f)); // 4
    module.add_global_expression(Expression::relational(RelationalFunction::IsNan, ExpressionHandle::new(4))); // 5
    let info = validate(&module);
    assert_eq!(info.global_expression_types[1].base, ResolvedBase::Scalar(Scalar::BOOL));
    assert_eq!(info.global_expression_types[3].base, ResolvedBase::Scalar(Scalar::BOOL));
    assert_eq!(
        info.global_expression_types[5].base,
        ResolvedBase::Vector {
            size: VectorSize::Tri,
            scalar: Scalar::BOOL
        }
    );
    // `any([vec2<bool>])` is a constant expression.
    assert_eq!(info.global_expression_kinds[1], ExpressionKind::Const);
}

#[test]
fn global_expression_matrix_typing() {
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let vec2f = vector(&mut module, VectorSize::Bi, Scalar::F32);
    let vec3f = vector(&mut module, VectorSize::Tri, Scalar::F32);
    let mat2x2 = matrix(&mut module, VectorSize::Bi, VectorSize::Bi, Scalar::F32);
    let mat2x3 = matrix(&mut module, VectorSize::Bi, VectorSize::Tri, Scalar::F32);
    let mat3x2 = matrix(&mut module, VectorSize::Tri, VectorSize::Bi, Scalar::F32);

    module.add_global_expression(Expression::zero_value(mat2x2)); // 0 A
    module.add_global_expression(Expression::zero_value(mat2x2)); // 1 B
    module.add_global_expression(Expression::zero_value(vec2f)); // 2 V2
    module.add_global_expression(Expression::zero_value(vec3f)); // 3 V3
    module.add_global_expression(Expression::zero_value(mat2x3)); // 4 M23
    module.add_global_expression(Expression::zero_value(mat3x2)); // 5 M32
    module.add_global_expression(Expression::f32(2.0)); // 6 S
    module.add_global_expression(Expression::binary(BinaryOperator::Multiply, ExpressionHandle::new(0), ExpressionHandle::new(1))); // 7 A*B
    module.add_global_expression(Expression::binary(BinaryOperator::Multiply, ExpressionHandle::new(0), ExpressionHandle::new(2))); // 8 A*V2
    module.add_global_expression(Expression::binary(BinaryOperator::Multiply, ExpressionHandle::new(6), ExpressionHandle::new(0))); // 9 S*A
    module.add_global_expression(Expression::binary(BinaryOperator::Multiply, ExpressionHandle::new(4), ExpressionHandle::new(2))); // 10 M23*V2 -> V3
    module.add_global_expression(Expression::binary(BinaryOperator::Multiply, ExpressionHandle::new(3), ExpressionHandle::new(4))); // 11 V3*M23 -> V2
    module.add_global_expression(Expression::binary(BinaryOperator::Multiply, ExpressionHandle::new(4), ExpressionHandle::new(5))); // 12 M23*M32 -> 2x2
    module.add_global_expression(Expression::binary(BinaryOperator::Add, ExpressionHandle::new(0), ExpressionHandle::new(1))); // 13 A+B
    module.add_global_expression(Expression::binary(BinaryOperator::Multiply, ExpressionHandle::new(2), ExpressionHandle::new(6))); // 14 V2*S
    module.add_global_expression(Expression::binary(BinaryOperator::Divide, ExpressionHandle::new(2), ExpressionHandle::new(2))); // 15 V2/V2
    let _ = f32_ty;
    let info = validate(&module);
    let base = |index: usize| info.global_expression_types[index].base;
    assert_eq!(
        base(7),
        ResolvedBase::Matrix {
            columns: VectorSize::Bi,
            rows: VectorSize::Bi,
            scalar: Scalar::F32
        }
    );
    assert_eq!(
        base(8),
        ResolvedBase::Vector {
            size: VectorSize::Bi,
            scalar: Scalar::F32
        }
    );
    assert_eq!(base(9), ResolvedBase::Type(mat2x2));
    assert_eq!(
        base(10),
        ResolvedBase::Vector {
            size: VectorSize::Tri,
            scalar: Scalar::F32
        }
    );
    assert_eq!(
        base(11),
        ResolvedBase::Vector {
            size: VectorSize::Bi,
            scalar: Scalar::F32
        }
    );
    assert_eq!(
        base(12),
        ResolvedBase::Matrix {
            columns: VectorSize::Bi,
            rows: VectorSize::Bi,
            scalar: Scalar::F32
        }
    );
    assert_eq!(base(13), ResolvedBase::Type(mat2x2));
    assert_eq!(
        base(14),
        ResolvedBase::Vector {
            size: VectorSize::Bi,
            scalar: Scalar::F32
        }
    );
    assert_eq!(base(15), ResolvedBase::Type(vec2f));
}

#[test]
fn valid_global_expression_constants_overrides_and_classification() {
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let u32_ty = scalar(&mut module, Scalar::U32);
    let vec2f = vector(&mut module, VectorSize::Bi, Scalar::F32);
    let mat2 = matrix(&mut module, VectorSize::Bi, VectorSize::Bi, Scalar::F32);
    let arr2 = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Constant(2),
        stride: 4,
    });
    let s = struct_type(
        &mut module,
        "S",
        vec![member("x", f32_ty, 0, 4, 4), member("y", vec2f, 8, 8, 8)],
        16,
    );

    // const A: f32 = 1.0; const V: vec2<f32> = vec2<f32>(A, 2.0);
    let one = module.add_global_expression(Expression::f32(1.0)); // 0
    let a = module.add_constant(Constant::new(Some("A"), f32_ty, one));
    let two = module.add_global_expression(Expression::f32(2.0)); // 1
    let a_ref = module.add_global_expression(Expression::constant(a)); // 2
    let v = module.add_global_expression(Expression::compose(vec2f, vec![a_ref, two])); // 3
    let v_const = module.add_constant(Constant::new(Some("V"), vec2f, v));

    // Composites: matrix from column vectors, array, struct; zero value and
    // access on them.
    let col = module.add_global_expression(Expression::zero_value(vec2f)); // 4
    let mat_expr = module.add_global_expression(Expression::compose(mat2, vec![col, col])); // 5
    let _arr_expr = module.add_global_expression(Expression::compose(arr2, vec![one, two])); // 6
    let _st_expr = module.add_global_expression(Expression::compose(s, vec![one, col])); // 7
    let st_zero = module.add_global_expression(Expression::zero_value(s)); // 8
    let member0 = module.add_global_expression(Expression::access_index(st_zero, 0)); // 9
    let zero_vec = module.add_global_expression(Expression::zero_value(vec2f)); // 10
    let _swizzled = module.add_global_expression(Expression::swizzle(
        VectorSize::Bi,
        zero_vec,
        [SwizzleComponent::Y, SwizzleComponent::X, SwizzleComponent::X, SwizzleComponent::X],
    )); // 11
    let _splatted = module.add_global_expression(Expression::splat(VectorSize::Bi, one)); // 12
    let _mat_transposed = module.add_global_expression(Expression::math(MathFunction::Transpose, mat_expr)); // 13
    let _dot = module.add_global_expression(Expression::math2(MathFunction::Dot, zero_vec, zero_vec)); // 14
    let true_lit = module.add_global_expression(Expression::boolean(true)); // 15
    let first = module.add_global_expression(Expression::select(true_lit, one, two)); // 16
    let _ = (v_const, member0, first);

    // override N: u32 = 4; override-expression N + 1
    let n_init = module.add_global_expression(Expression::u32(4)); // 17
    let n = module.add_override(Override::new(Some("N"), u32_ty, Some(n_init)));
    let n_ref = module.add_global_expression(Expression::override_value(n)); // 18
    let n_plus_one = module.add_global_expression(Expression::binary(
        BinaryOperator::Add,
        n_ref,
        n_init,
    )); // 19
    let _ = n_plus_one;

    let info = validate(&module);
    let kinds = &info.global_expression_kinds;
    assert_eq!(kinds[0], ExpressionKind::Const);
    assert_eq!(kinds[2], ExpressionKind::Const); // Constant ref
    assert_eq!(kinds[3], ExpressionKind::Const); // compose of constants
    assert_eq!(kinds[8], ExpressionKind::Const); // zero value
    assert_eq!(kinds[13], ExpressionKind::Const); // transpose of const matrix
    assert_eq!(kinds[16], ExpressionKind::Const); // select of constants
    assert_eq!(kinds[18], ExpressionKind::Override); // override ref
    assert_eq!(kinds[19], ExpressionKind::Override); // override arithmetic

    let base = |index: usize| info.global_expression_types[index].base;
    assert_eq!(base(3), ResolvedBase::Type(vec2f));
    assert_eq!(base(5), ResolvedBase::Type(mat2));
    assert_eq!(base(6), ResolvedBase::Type(arr2));
    assert_eq!(base(7), ResolvedBase::Type(s));
    assert_eq!(base(9), ResolvedBase::Type(f32_ty));
    assert_eq!(
        base(11),
        ResolvedBase::Vector {
            size: VectorSize::Bi,
            scalar: Scalar::F32
        }
    );
    assert_eq!(
        base(12),
        ResolvedBase::Vector {
            size: VectorSize::Bi,
            scalar: Scalar::F32
        }
    );
    assert_eq!(
        base(13),
        ResolvedBase::Matrix {
            columns: VectorSize::Bi,
            rows: VectorSize::Bi,
            scalar: Scalar::F32
        }
    );
    assert_eq!(base(14), ResolvedBase::Scalar(Scalar::F32));
    // `select` keeps the accept type's representation (a literal is a
    // computed scalar; structurally equal to the f32 arena type).
    assert_eq!(base(16), ResolvedBase::Scalar(Scalar::F32));
    assert!(resolved_types_equal(
        &module,
        info.global_expression_types[16],
        ResolvedType::value(ResolvedBase::Type(f32_ty))
    ));

    // `two` and `n_init` are distinct expressions; `one` feeds two constants.
    assert_eq!(info.constant_types, vec![f32_ty, vec2f]);
    assert_eq!(info.override_types, vec![u32_ty]);
    assert_eq!(info.global_expression_types.len(), 20);
}

// ===========================================================================
// Constants, overrides, initializer cycles and global variables
// ===========================================================================

#[test]
fn constant_rules_valid_and_invalid() {
    // Valid: constants referencing constants and composite constants.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let vec2f = vector(&mut module, VectorSize::Bi, Scalar::F32);
    let one = module.add_global_expression(Expression::f32(1.0)); // 0
    let a = module.add_constant(Constant::new(Some("A"), f32_ty, one));
    let two = module.add_global_expression(Expression::f32(2.0)); // 1
    let b_init = module.add_global_expression(Expression::constant(a)); // 2
    let b = module.add_constant(Constant::new(Some("B"), f32_ty, b_init));
    let v_init = module.add_global_expression(Expression::compose(vec2f, vec![one, two])); // 3
    let v = module.add_constant(Constant::new(Some("V"), vec2f, v_init));
    let info = validate(&module);
    assert_eq!(info.constant_types, vec![f32_ty, f32_ty, vec2f]);
    assert_eq!(info.constant_type(ConstantHandle::new(0)), Some(f32_ty));
    assert_eq!(info.constant_type(ConstantHandle::new(2)), Some(vec2f));
    assert_eq!(info.constant_type(ConstantHandle::new(3)), None);
    let _ = (b, v);

    // Non-constructible constant type (pointer).
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let ptr_ty = module.add_unnamed_type(TypeInner::Pointer { base: f32_ty, space: AddressSpace::Function });
    let init = module.add_global_expression(Expression::f32(1.0));
    module.add_constant(Constant::new(Some("BAD"), ptr_ty, init));
    let error = expect_error(&module, ValidationErrorKind::InvalidConstantType);
    assert_eq!(error.context.constant_handle, Some(0));
    assert_eq!(error.context.type_handle, Some(ptr_ty.raw()));

    // Out-of-range initializer handle.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_constant(Constant::new(Some("BAD"), f32_ty, ExpressionHandle::new(7)));
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.constant_handle, Some(0));
    assert_eq!(error.context.expression_handle, Some(7));

    // Override-dependent initializer: rejected for constants.
    let mut module = Module::new();
    let u32_ty = scalar(&mut module, Scalar::U32);
    let (over, _) = add_override_u32(&mut module, u32_ty, "N", 4);
    let over_ref = module.add_global_expression(Expression::override_value(over)); // 1
    module.add_constant(Constant::new(Some("BAD"), u32_ty, over_ref));
    let error = expect_error(&module, ValidationErrorKind::ConstantInitializerNotConst);
    assert_eq!(error.context.constant_handle, Some(0));
    assert_eq!(error.context.expression_handle, Some(1));

    // Initializer type mismatch.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let u32_ty = scalar(&mut module, Scalar::U32);
    let init = module.add_global_expression(Expression::u32(1));
    module.add_constant(Constant::new(Some("BAD"), f32_ty, init));
    let error = expect_error(&module, ValidationErrorKind::ConstantInitializerTypeMismatch);
    assert_eq!(error.context.constant_handle, Some(0));
    let _ = u32_ty;

    // Pending-sized arrays are not constructible, so they cannot be a
    // constant's type.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let u32_ty = scalar(&mut module, Scalar::U32);
    let (over, _) = add_override_u32(&mut module, u32_ty, "N", 2);
    let arr = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Pending(over),
        stride: 4,
    });
    let one = module.add_global_expression(Expression::f32(1.0));
    let init = module.add_global_expression(Expression::compose(arr, vec![one, one]));
    module.add_constant(Constant::new(Some("BAD"), arr, init));
    let error = expect_error(&module, ValidationErrorKind::InvalidConstantType);
    assert_eq!(error.context.constant_handle, Some(0));

    // CONSTANTS flag disabled: the const-ness rule is skipped.
    let mut module = Module::new();
    let u32_ty = scalar(&mut module, Scalar::U32);
    let (over, _) = add_override_u32(&mut module, u32_ty, "N", 4);
    let over_ref = module.add_global_expression(Expression::override_value(over));
    module.add_constant(Constant::new(Some("K"), u32_ty, over_ref));
    let relaxed = ValidationOptions {
        flags: ValidationFlags(ValidationFlags::ALL.0 & !ValidationFlags::CONSTANTS.0),
        ..ValidationOptions::default()
    };
    let info = validate_with(&module, &relaxed).unwrap();
    let _ = info;
}

#[test]
fn override_rules_valid_and_invalid() {
    // Valid: defaulted and uninitialized overrides, several scalar types,
    // unique ids, and an override initializer that depends on another override.
    let mut module = Module::new();
    let u32_ty = scalar(&mut module, Scalar::U32);
    let f32_ty = scalar(&mut module, Scalar::F32);
    let bool_ty = scalar(&mut module, Scalar::BOOL);
    let i32_ty = scalar(&mut module, Scalar::I32);
    let two = module.add_global_expression(Expression::u32(2)); // 0
    let a = module.add_override(Override::new(Some("A"), u32_ty, Some(two)).with_id(1));
    let a_ref = module.add_global_expression(Expression::override_value(a)); // 1
    let one = module.add_global_expression(Expression::u32(1)); // 2
    let b_init = module.add_global_expression(Expression::binary(BinaryOperator::Add, a_ref, one)); // 3
    let b = module.add_override(Override::new(Some("B"), u32_ty, Some(b_init)).with_id(2));
    let f = module.add_override(Override::new(Some("F"), f32_ty, None));
    let flag = module.add_override(Override::new(Some("FLAG"), bool_ty, None));
    let signed = module.add_override(Override::new(Some("I"), i32_ty, None));
    let info = validate(&module);
    assert_eq!(info.override_types, vec![u32_ty, u32_ty, f32_ty, bool_ty, i32_ty]);
    assert_eq!(info.global_expression_kinds[0], ExpressionKind::Const);
    assert_eq!(info.global_expression_kinds[1], ExpressionKind::Override);
    assert_eq!(info.global_expression_kinds[2], ExpressionKind::Const);
    assert_eq!(info.global_expression_kinds[3], ExpressionKind::Override);
    let _ = (b, f, flag, signed);

    // Override types must be concrete scalars.
    let mut module = Module::new();
    let vec2f = vector(&mut module, VectorSize::Bi, Scalar::F32);
    module.add_override(Override::new(Some("BAD"), vec2f, None));
    let error = expect_error(&module, ValidationErrorKind::InvalidOverrideType);
    assert_eq!(error.context.override_handle, Some(0));
    assert_eq!(error.context.type_handle, Some(vec2f.raw()));

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let s = struct_type(&mut module, "S", vec![member("x", f32_ty, 0, 4, 4)], 4);
    module.add_override(Override::new(Some("BAD"), s, None));
    expect_error(&module, ValidationErrorKind::InvalidOverrideType);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let ptr_ty = module.add_unnamed_type(TypeInner::Pointer { base: f32_ty, space: AddressSpace::Function });
    module.add_override(Override::new(Some("BAD"), ptr_ty, None));
    expect_error(&module, ValidationErrorKind::InvalidOverrideType);

    // Initializer type mismatch.
    let mut module = Module::new();
    let u32_ty = scalar(&mut module, Scalar::U32);
    let init = module.add_global_expression(Expression::f32(1.0));
    module.add_override(Override::new(Some("BAD"), u32_ty, Some(init)));
    let error = expect_error(&module, ValidationErrorKind::OverrideInitializerTypeMismatch);
    assert_eq!(error.context.override_handle, Some(0));

    // Out-of-range initializer handle.
    let mut module = Module::new();
    let u32_ty = scalar(&mut module, Scalar::U32);
    module.add_override(Override::new(Some("BAD"), u32_ty, Some(ExpressionHandle::new(4))));
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.override_handle, Some(0));
    assert_eq!(error.context.expression_handle, Some(4));

    // Duplicate @id.
    let mut module = Module::new();
    let u32_ty = scalar(&mut module, Scalar::U32);
    module.add_override(Override::new(Some("A"), u32_ty, None).with_id(7));
    module.add_override(Override::new(Some("B"), u32_ty, None).with_id(7));
    let error = expect_error(&module, ValidationErrorKind::DuplicateOverrideId);
    assert_eq!(error.context.override_handle, Some(1));

    // require_override_initializers.
    let mut module = Module::new();
    let u32_ty = scalar(&mut module, Scalar::U32);
    module.add_override(Override::new(Some("A"), u32_ty, None));
    let strict = options().with_require_override_initializers(true);
    let error = expect_error_with(&module, &strict, ValidationErrorKind::OverrideMissingInitializer);
    assert_eq!(error.context.override_handle, Some(0));

    let mut module = Module::new();
    let u32_ty = scalar(&mut module, Scalar::U32);
    let init = module.add_global_expression(Expression::u32(8));
    module.add_override(Override::new(Some("A"), u32_ty, Some(init)));
    validate_with(&module, &strict).unwrap();
}

#[test]
fn initializer_dependency_cycles_are_rejected() {
    // Constant self-cycle: const A = A.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_expression(Expression::constant(ConstantHandle::new(0)));
    module.add_constant(Constant::new(Some("A"), f32_ty, ExpressionHandle::new(0)));
    let error = expect_error(&module, ValidationErrorKind::CyclicInitializer);
    assert_eq!(error.context.constant_handle, Some(0));

    // Mutual constants: A = B, B = A.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_expression(Expression::constant(ConstantHandle::new(1))); // 0
    module.add_global_expression(Expression::constant(ConstantHandle::new(0))); // 1
    module.add_constant(Constant::new(Some("A"), f32_ty, ExpressionHandle::new(0)));
    module.add_constant(Constant::new(Some("B"), f32_ty, ExpressionHandle::new(1)));
    let error = expect_error(&module, ValidationErrorKind::CyclicInitializer);
    assert_eq!(error.context.constant_handle, Some(0));

    // Override self-cycle.
    let mut module = Module::new();
    let u32_ty = scalar(&mut module, Scalar::U32);
    module.add_global_expression(Expression::override_value(OverrideHandle::new(0)));
    module.add_override(Override::new(Some("N"), u32_ty, Some(ExpressionHandle::new(0))));
    let error = expect_error(&module, ValidationErrorKind::CyclicInitializer);
    assert_eq!(error.context.override_handle, Some(0));

    // Constant <-> override cycle; the cycle check runs before constants and
    // overrides are validated individually.
    let mut module = Module::new();
    let u32_ty = scalar(&mut module, Scalar::U32);
    module.add_global_expression(Expression::override_value(OverrideHandle::new(0))); // 0
    module.add_global_expression(Expression::constant(ConstantHandle::new(0))); // 1
    module.add_constant(Constant::new(Some("A"), u32_ty, ExpressionHandle::new(0)));
    module.add_override(Override::new(Some("N"), u32_ty, Some(ExpressionHandle::new(1))));
    let error = expect_error(&module, ValidationErrorKind::CyclicInitializer);
    assert!(error.context.constant_handle.is_some() || error.context.override_handle.is_some());

    // An acyclic chain is fine.
    let mut module = Module::new();
    let u32_ty = scalar(&mut module, Scalar::U32);
    let two = module.add_global_expression(Expression::u32(2)); // 0
    let a = module.add_override(Override::new(Some("A"), u32_ty, Some(two)));
    let a_ref = module.add_global_expression(Expression::override_value(a)); // 1
    let b_init = module.add_global_expression(Expression::binary(BinaryOperator::Add, a_ref, two)); // 2
    module.add_override(Override::new(Some("B"), u32_ty, Some(b_init)));
    validate(&module);
}

#[test]
fn valid_global_variables() {
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let u32_ty = scalar(&mut module, Scalar::U32);
    let s = struct_type(
        &mut module,
        "S",
        vec![member("x", f32_ty, 0, 4, 4)],
        4,
    );
    let dyn_array = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    let atomic_u32 = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    let atomic_array = module.add_unnamed_type(TypeInner::Array {
        base: atomic_u32,
        size: ArraySize::Constant(4),
        stride: 4,
    });
    let image = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    let one = module.add_global_expression(Expression::f32(1.0)); // 0
    let (over, _) = add_override_u32(&mut module, u32_ty, "N", 3); // 1 = literal 3
    let over_ref = module.add_global_expression(Expression::override_value(over)); // 2

    let uniform = module.add_global_variable(
        GlobalVariable::new(Some("u"), AddressSpace::Uniform, s).with_binding(0, 0),
    ); // 0
    let storage = module.add_global_variable(
        GlobalVariable::new(
            Some("data"),
            AddressSpace::Storage {
                access: StorageAccess::READ_WRITE,
            },
            dyn_array,
        )
        .with_binding(0, 1),
    ); // 1
    let workgroup = module.add_global_variable(GlobalVariable::new(
        Some("atomics"),
        AddressSpace::WorkGroup,
        atomic_array,
    )); // 2
    let private = module.add_global_variable(
        GlobalVariable::new(Some("p"), AddressSpace::Private, f32_ty).with_init(one),
    ); // 3
    let handle = module.add_global_variable(
        GlobalVariable::new(Some("tex"), AddressSpace::Handle, image).with_binding(0, 2),
    ); // 4
    let decorated = module.add_global_variable(
        GlobalVariable::new(
            Some("volatile_buf"),
            AddressSpace::Storage {
                access: StorageAccess::READ_WRITE,
            },
            s,
        )
        .with_binding(1, 0)
        .with_memory_decorations(MemoryDecorations::COHERENT.union(MemoryDecorations::VOLATILE)),
    ); // 5
    let read_only = module.add_global_variable(
        GlobalVariable::new(
            Some("ro"),
            AddressSpace::Storage {
                access: StorageAccess::LOAD,
            },
            s,
        )
        .with_binding(1, 1),
    ); // 6
    let private_override = module.add_global_variable(
        GlobalVariable::new(Some("p2"), AddressSpace::Private, u32_ty).with_init(over_ref),
    ); // 7

    let info = validate(&module);
    assert_eq!(
        info.global_variable_types,
        vec![s, dyn_array, atomic_array, f32_ty, image, s, s, u32_ty]
    );
    assert_eq!(info.global_variable_type(GlobalVariableHandle::new(2)), Some(atomic_array));
    assert_eq!(info.global_variable_type(GlobalVariableHandle::new(8)), None);
    assert_eq!(info.global_expression_kinds[2], ExpressionKind::Override);
    let _ = (uniform, storage, workgroup, private, handle, decorated, read_only, private_override);

    // A uniform binding array of host-shareable structs is accepted.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let s = struct_type(&mut module, "S", vec![member("x", f32_ty, 0, 4, 4)], 4);
    let ba = module.add_unnamed_type(TypeInner::BindingArray { base: s, size: ArraySize::Constant(2) });
    module.add_global_variable(
        GlobalVariable::new(Some("bufs"), AddressSpace::Uniform, ba).with_binding(0, 0),
    );
    validate(&module);

    // A handle-space binding array of images is accepted.
    let mut module = Module::new();
    let image = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    let ba = module.add_unnamed_type(TypeInner::BindingArray { base: image, size: ArraySize::Constant(4) });
    module.add_global_variable(
        GlobalVariable::new(Some("texels"), AddressSpace::Handle, ba).with_binding(0, 0),
    );
    validate(&module);

    // Duplicate resource bindings are allowed at module level (collisions are
    // only an entry-point usage error).
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_variable(GlobalVariable::new(Some("a"), AddressSpace::Uniform, f32_ty).with_binding(0, 0));
    module.add_global_variable(GlobalVariable::new(Some("b"), AddressSpace::Uniform, f32_ty).with_binding(0, 0));
    validate(&module);
}

#[test]
fn global_variable_rules_invalid() {
    // Invalid address spaces and bindings.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_variable(GlobalVariable::new(Some("f"), AddressSpace::Function, f32_ty));
    expect_error(&module, ValidationErrorKind::InvalidGlobalVariableSpace);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_variable(GlobalVariable::new(Some("u"), AddressSpace::Uniform, f32_ty));
    let error = expect_error(&module, ValidationErrorKind::GlobalVariableBindingMissing);
    assert_eq!(error.context.global_variable_handle, Some(0));

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_variable(GlobalVariable::new(
        Some("s"),
        AddressSpace::Storage { access: StorageAccess::READ_WRITE },
        f32_ty,
    ));
    expect_error(&module, ValidationErrorKind::GlobalVariableBindingMissing);

    let mut module = Module::new();
    let image = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    module.add_global_variable(GlobalVariable::new(Some("t"), AddressSpace::Handle, image));
    expect_error(&module, ValidationErrorKind::GlobalVariableBindingMissing);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_variable(
        GlobalVariable::new(Some("p"), AddressSpace::Private, f32_ty).with_binding(0, 0),
    );
    let error = expect_error(&module, ValidationErrorKind::GlobalVariableBindingUnexpected);
    assert_eq!(error.context.global_variable_handle, Some(0));

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_variable(
        GlobalVariable::new(Some("w"), AddressSpace::WorkGroup, f32_ty).with_binding(2, 3),
    );
    expect_error(&module, ValidationErrorKind::GlobalVariableBindingUnexpected);

    // Type/address-space compatibility.
    let mut module = Module::new();
    let bool_ty = scalar(&mut module, Scalar::BOOL);
    module.add_global_variable(GlobalVariable::new(Some("u"), AddressSpace::Uniform, bool_ty).with_binding(0, 0));
    let error = expect_error(&module, ValidationErrorKind::GlobalVariableInvalidType);
    assert_eq!(error.context.global_variable_handle, Some(0));

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let dyn_array = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    module.add_global_variable(GlobalVariable::new(Some("u"), AddressSpace::Uniform, dyn_array).with_binding(0, 0));
    expect_error(&module, ValidationErrorKind::GlobalVariableInvalidType);

    let mut module = Module::new();
    let bool_ty = scalar(&mut module, Scalar::BOOL);
    module.add_global_variable(
        GlobalVariable::new(Some("s"), AddressSpace::Storage { access: StorageAccess::LOAD }, bool_ty)
            .with_binding(0, 0),
    );
    expect_error(&module, ValidationErrorKind::GlobalVariableInvalidType);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_variable(GlobalVariable::new(Some("h"), AddressSpace::Handle, f32_ty).with_binding(0, 0));
    expect_error(&module, ValidationErrorKind::GlobalVariableInvalidType);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let s = struct_type(&mut module, "S", vec![member("x", f32_ty, 0, 4, 4)], 4);
    module.add_global_variable(GlobalVariable::new(Some("h"), AddressSpace::Handle, s).with_binding(0, 0));
    expect_error(&module, ValidationErrorKind::GlobalVariableInvalidType);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let s = struct_type(&mut module, "S", vec![member("x", f32_ty, 0, 4, 4)], 4);
    let ba = module.add_unnamed_type(TypeInner::BindingArray { base: s, size: ArraySize::Constant(2) });
    module.add_global_variable(GlobalVariable::new(Some("h"), AddressSpace::Handle, ba).with_binding(0, 0));
    expect_error(&module, ValidationErrorKind::GlobalVariableInvalidType);

    let mut module = Module::new();
    let image = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    let ba = module.add_unnamed_type(TypeInner::BindingArray { base: image, size: ArraySize::Constant(2) });
    module.add_global_variable(GlobalVariable::new(Some("u"), AddressSpace::Uniform, ba).with_binding(0, 0));
    expect_error(&module, ValidationErrorKind::GlobalVariableInvalidType);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let dyn_array = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    module.add_global_variable(GlobalVariable::new(Some("w"), AddressSpace::WorkGroup, dyn_array));
    expect_error(&module, ValidationErrorKind::GlobalVariableInvalidType);

    let mut module = Module::new();
    let atomic_ty = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    module.add_global_variable(GlobalVariable::new(Some("p"), AddressSpace::Private, atomic_ty));
    expect_error(&module, ValidationErrorKind::GlobalVariableInvalidType);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let ptr_ty = module.add_unnamed_type(TypeInner::Pointer { base: f32_ty, space: AddressSpace::Function });
    module.add_global_variable(GlobalVariable::new(Some("p"), AddressSpace::Private, ptr_ty));
    expect_error(&module, ValidationErrorKind::GlobalVariableInvalidType);

    let mut module = Module::new();
    let query = module.add_unnamed_type(TypeInner::RayQuery { vertex_return: false });
    module.add_global_variable(GlobalVariable::new(Some("p"), AddressSpace::Private, query));
    expect_error(&module, ValidationErrorKind::GlobalVariableInvalidType);

    let mut module = Module::new();
    let image = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    let ba = module.add_unnamed_type(TypeInner::BindingArray { base: image, size: ArraySize::Constant(2) });
    module.add_global_variable(GlobalVariable::new(Some("p"), AddressSpace::Private, ba));
    expect_error(&module, ValidationErrorKind::GlobalVariableInvalidType);

    // Initializers are only allowed on private variables.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let init = module.add_global_expression(Expression::f32(1.0));
    module.add_global_variable(
        GlobalVariable::new(Some("s"), AddressSpace::Storage { access: StorageAccess::READ_WRITE }, f32_ty)
            .with_binding(0, 0)
            .with_init(init),
    );
    let error = expect_error(&module, ValidationErrorKind::GlobalVariableInitNotAllowed);
    assert_eq!(error.context.global_variable_handle, Some(0));

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let init = module.add_global_expression(Expression::f32(1.0));
    module.add_global_variable(GlobalVariable::new(Some("w"), AddressSpace::WorkGroup, f32_ty).with_init(init));
    expect_error(&module, ValidationErrorKind::GlobalVariableInitNotAllowed);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_variable(
        GlobalVariable::new(Some("p"), AddressSpace::Private, f32_ty).with_init(ExpressionHandle::new(5)),
    );
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.global_variable_handle, Some(0));
    assert_eq!(error.context.expression_handle, Some(5));

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let init = module.add_global_expression(Expression::u32(1));
    module.add_global_variable(
        GlobalVariable::new(Some("p"), AddressSpace::Private, f32_ty).with_init(init),
    );
    let error = expect_error(&module, ValidationErrorKind::GlobalVariableInitTypeMismatch);
    assert_eq!(error.context.global_variable_handle, Some(0));

    // Storage access bits on the global's address space.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_variable(
        GlobalVariable::new(Some("s"), AddressSpace::Storage { access: StorageAccess::STORE }, f32_ty)
            .with_binding(0, 0),
    );
    let error = expect_error(&module, ValidationErrorKind::InvalidStorageAccess);
    assert_eq!(error.context.global_variable_handle, Some(0));

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_variable(
        GlobalVariable::new(Some("s"), AddressSpace::Storage { access: StorageAccess(0x40) }, f32_ty)
            .with_binding(0, 0),
    );
    expect_error(&module, ValidationErrorKind::InvalidStorageAccess);

    // Memory decorations.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_variable(
        GlobalVariable::new(Some("p"), AddressSpace::Private, f32_ty)
            .with_memory_decorations(MemoryDecorations::COHERENT),
    );
    expect_error(&module, ValidationErrorKind::InvalidMemoryDecorations);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_variable(
        GlobalVariable::new(Some("s"), AddressSpace::Storage { access: StorageAccess::READ_WRITE }, f32_ty)
            .with_binding(0, 0)
            .with_memory_decorations(MemoryDecorations(0x8)),
    );
    expect_error(&module, ValidationErrorKind::InvalidMemoryDecorations);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_variable(
        GlobalVariable::new(Some("s"), AddressSpace::Storage { access: StorageAccess::READ_WRITE }, f32_ty)
            .with_binding(0, 0)
            .with_memory_decorations(MemoryDecorations::COHERENT),
    );
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_variable(
        GlobalVariable::new(Some("s"), AddressSpace::Storage { access: StorageAccess::READ_WRITE }, f32_ty)
            .with_binding(0, 0)
            .with_memory_decorations(MemoryDecorations::VOLATILE),
    );
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);
}

// ===========================================================================
// Functions: signatures, locals, named expressions and expression typing
// ===========================================================================

#[test]
fn valid_helper_functions_and_calls() {
    // fn add_one(x: f32) -> f32 { return x + 1.0; }
    // fn main() -> f32 { return add_one(1.0); }   (f0 calls f1 declared later)
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);

    // f0 calls f1 (forward reference).
    let mut f0 = Function::new(Some("main"));
    f0.set_result(FunctionResult::new(f32_ty));
    let one = f0.add_expression(Expression::f32(1.0)); // 0
    let call_result = f0.add_expression(Expression::call_result(FunctionHandle::new(1))); // 1
    f0.push_statement(Statement::call(
        FunctionHandle::new(1),
        vec![one],
        Some(call_result),
    ));
    f0.push_statement(Statement::return_value(call_result));
    module.add_function(f0);

    // f1 returns its argument + 1.
    let mut f1 = Function::new(Some("add_one"));
    f1.add_argument(FunctionArgument::new(Some("x"), f32_ty));
    f1.set_result(FunctionResult::new(f32_ty));
    let x = f1.add_expression(Expression::function_argument(0)); // 0
    let one = f1.add_expression(Expression::f32(1.0)); // 1
    let sum = f1.add_expression(Expression::binary(BinaryOperator::Add, x, one)); // 2
    f1.push_statement(Statement::return_value(sum));
    module.add_function(f1);

    let info = validate(&module);
    assert_eq!(info.functions.len(), 2);
    let f0_info = info.function(FunctionHandle::new(0)).unwrap();
    assert_eq!(f0_info.arguments, Vec::<TypeHandle>::new());
    assert_eq!(f0_info.result, Some(f32_ty));
    assert_eq!(f0_info.called_functions, vec![FunctionHandle::new(1)]);
    assert_eq!(f0_info.stage_requirement, StageMask::ALL);
    assert!(f0_info.used_globals.is_empty());
    assert_eq!(
        f0_info.expression_type(ExpressionHandle::new(1)),
        Some(&ResolvedType::value(ResolvedBase::Type(f32_ty)))
    );
    assert_eq!(f0_info.expression_kind(ExpressionHandle::new(1)), Some(ExpressionKind::Runtime));

    let f1_info = info.function(FunctionHandle::new(1)).unwrap();
    assert_eq!(f1_info.arguments, vec![f32_ty]);
    assert_eq!(f1_info.result, Some(f32_ty));
    assert_eq!(f1_info.argument_type(0), Some(f32_ty));
    assert_eq!(
        f1_info.expression_type(ExpressionHandle::new(2)),
        Some(&ResolvedType::value(ResolvedBase::Type(f32_ty)))
    );
    assert!(f1_info.called_functions.is_empty());
    assert_eq!(info.expression_type(FunctionHandle::new(1), ExpressionHandle::new(2)), Some(&ResolvedType::value(ResolvedBase::Type(f32_ty))));
    assert_eq!(info.expression_type(FunctionHandle::new(9), ExpressionHandle::new(0)), None);
}

#[test]
fn pointer_argument_and_local_pointer_expressions() {
    // fn touch(p: ptr<function, f32>) { *p = 1.0; }
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let ptr_fn = module.add_unnamed_type(TypeInner::Pointer {
        base: f32_ty,
        space: AddressSpace::Function,
    });
    let mut function = Function::new(Some("touch"));
    function.add_argument(FunctionArgument::new(Some("p"), ptr_fn));
    let p = function.add_expression(Expression::function_argument(0)); // 0
    let one = function.add_expression(Expression::f32(1.0)); // 1
    function.push_statement(Statement::store(p, one));
    module.add_function(function);

    let info = validate(&module);
    let f = info.function(FunctionHandle::new(0)).unwrap();
    assert_eq!(f.arguments, vec![ptr_fn]);
    assert_eq!(
        f.expression_type(ExpressionHandle::new(0)),
        Some(&ResolvedType::pointer(ResolvedBase::Type(f32_ty), AddressSpace::Function))
    );
    assert_eq!(f.expression_type(ExpressionHandle::new(1)), Some(&ResolvedType::value(ResolvedBase::Scalar(Scalar::F32))));

    // A local vector can be indexed through a pointer; the element pointer is
    // a computed scalar base.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    let v = function.add_local_variable(LocalVariable::new(Some("v"), t.vec2f));
    let v_ptr = function.add_expression(Expression::local_variable(v)); // 0
    let x_ptr = function.add_expression(Expression::access_index(v_ptr, 0)); // 1
    let x = function.add_expression(Expression::load(x_ptr)); // 2
    let two = function.add_expression(Expression::f32(2.0)); // 3
    function.push_statement(Statement::store(x_ptr, two));
    function.push_statement(Statement::return_value(x));
    function.set_result(FunctionResult::new(t.f32));
    module.add_function(function);
    let info = validate(&module);
    let f = info.function(FunctionHandle::new(0)).unwrap();
    assert_eq!(
        f.expression_type(ExpressionHandle::new(1)),
        Some(&ResolvedType::pointer(ResolvedBase::Scalar(Scalar::F32), AddressSpace::Function))
    );
    assert_eq!(
        f.expression_type(ExpressionHandle::new(2)),
        Some(&ResolvedType::value(ResolvedBase::Scalar(Scalar::F32)))
    );
}

#[test]
fn function_argument_signature_rules() {
    // Pointer arguments are restricted to function/private address spaces.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let ptr_uniform = module.add_unnamed_type(TypeInner::Pointer { base: f32_ty, space: AddressSpace::Uniform });
    let mut function = Function::new(Some("f"));
    function.add_argument(FunctionArgument::new(Some("p"), ptr_uniform));
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::ArgumentPointerSpace);
    assert_eq!(error.context.function_handle, Some(0));
    assert_eq!(error.context.argument_index, Some(0));

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let ptr_uniform = module.add_unnamed_type(TypeInner::Pointer { base: f32_ty, space: AddressSpace::Uniform });
    let mut function = Function::new(Some("f"));
    function.add_argument(FunctionArgument::new(Some("p"), ptr_uniform));
    module.add_function(function);
    expect_error(&module, ValidationErrorKind::ArgumentPointerSpace);

    // Atomic arguments are not passable (not ARGUMENT).
    let mut module = Module::new();
    let atomic_ty = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    let mut function = Function::new(Some("f"));
    function.add_argument(FunctionArgument::new(Some("a"), atomic_ty));
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::InvalidArgumentType);
    assert_eq!(error.context.argument_index, Some(0));

    // Runtime-sized arrays and binding arrays cannot be arguments.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let dyn_array = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    let mut function = Function::new(Some("f"));
    function.add_argument(FunctionArgument::new(Some("a"), dyn_array));
    module.add_function(function);
    expect_error(&module, ValidationErrorKind::InvalidArgumentType);

    let mut module = Module::new();
    let image = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    let ba = module.add_unnamed_type(TypeInner::BindingArray { base: image, size: ArraySize::Constant(2) });
    let mut function = Function::new(Some("f"));
    function.add_argument(FunctionArgument::new(Some("a"), ba));
    module.add_function(function);
    expect_error(&module, ValidationErrorKind::InvalidArgumentType);

    // Image and sampler arguments are allowed (ARGUMENT flag).
    let mut module = Module::new();
    let image = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    let sampler = module.add_unnamed_type(TypeInner::Sampler { comparison: false });
    let mut function = Function::new(Some("f"));
    function.add_argument(FunctionArgument::new(Some("img"), image));
    function.add_argument(FunctionArgument::new(Some("smp"), sampler));
    module.add_function(function);
    let info = validate(&module);
    assert_eq!(info.functions[0].arguments, vec![image, sampler]);

    // Argument type handle out of range.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let _ = f32_ty;
    let mut function = Function::new(Some("f"));
    function.add_argument(FunctionArgument::new(Some("bad"), TypeHandle::new(77)));
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.argument_index, Some(0));
    assert_eq!(error.context.type_handle, Some(77));

    // Non-entry-point functions must not have argument or result bindings.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let mut function = Function::new(Some("f"));
    function.add_argument(FunctionArgument::new(Some("x"), f32_ty).with_binding(Binding::location(0)));
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::UnexpectedArgumentBinding);
    assert_eq!(error.context.argument_index, Some(0));

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let mut function = Function::new(Some("f"));
    function.set_result(FunctionResult::new(f32_ty).with_binding(Binding::location(0)));
    let one = function.add_expression(Expression::f32(1.0));
    function.push_statement(Statement::return_value(one));
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::UnexpectedResultBinding);
    assert_eq!(error.context.function_handle, Some(0));

    // Result types must be constructible.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let ptr_ty = module.add_unnamed_type(TypeInner::Pointer { base: f32_ty, space: AddressSpace::Function });
    let mut function = Function::new(Some("f"));
    function.set_result(FunctionResult::new(ptr_ty));
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::InvalidResultType);
    assert_eq!(error.context.function_handle, Some(0));

    let mut module = Module::new();
    let atomic_ty = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    let mut function = Function::new(Some("f"));
    function.set_result(FunctionResult::new(atomic_ty));
    module.add_function(function);
    expect_error(&module, ValidationErrorKind::InvalidResultType);

    // Local variable types must be constructible.
    let mut module = Module::new();
    let _f32_ty = scalar(&mut module, Scalar::F32);
    let atomic_ty = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    let mut function = Function::new(Some("f"));
    function.add_local_variable(LocalVariable::new(Some("a"), atomic_ty));
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::InvalidLocalVariableType);
    assert_eq!(error.context.local_variable_handle, Some(0));
    assert_eq!(error.context.type_handle, Some(atomic_ty.raw()));

    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let ptr_ty = module.add_unnamed_type(TypeInner::Pointer { base: f32_ty, space: AddressSpace::Function });
    let mut function = Function::new(Some("f"));
    function.add_local_variable(LocalVariable::new(Some("p"), ptr_ty));
    module.add_function(function);
    expect_error(&module, ValidationErrorKind::InvalidLocalVariableType);

    // A ray-query local variable is constructible (with RAY_QUERY enabled)
    // and validates without an initializer.
    let mut module = Module::new();
    let query = module.add_unnamed_type(TypeInner::RayQuery { vertex_return: false });
    let mut function = Function::new(Some("f"));
    function.add_local_variable(LocalVariable::new(Some("q"), query));
    module.add_function(function);
    let info = validate(&module);
    assert_eq!(info.functions[0].local_variable_types, vec![query]);
}

#[test]
fn local_initializer_rules() {
    // Runtime (Load) initializer is rejected: runtime initializers must be
    // emitted as Store statements.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    let x = function.add_local_variable(LocalVariable::new(Some("x"), t.f32));
    let y_ty = function.add_local_variable(LocalVariable::new(Some("y"), t.f32));
    let _ = y_ty;
    let x_ptr = function.add_expression(Expression::local_variable(x)); // 0
    let _loaded = function.add_expression(Expression::load(x_ptr)); // 1
    // Replace y's init by rebuilding the local list: the builder has no
    // setter, so build a fresh function with the initializer.
    let mut function = Function::new(Some("f"));
    let x = function.add_local_variable(LocalVariable::new(Some("x"), t.f32));
    let x_ptr = function.add_expression(Expression::local_variable(x)); // 0
    let loaded = function.add_expression(Expression::load(x_ptr)); // 1
    function.add_local_variable(LocalVariable::new(Some("y"), t.f32).with_init(loaded));
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::LocalInitializerNotConst);
    assert_eq!(error.context.function_handle, Some(0));
    assert_eq!(error.context.local_variable_handle, Some(1));
    assert_eq!(error.context.expression_handle, Some(1));

    // Type mismatch.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    let bad = function.add_expression(Expression::u32(1)); // 0
    function.add_local_variable(LocalVariable::new(Some("x"), t.f32).with_init(bad));
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::LocalInitializerTypeMismatch);
    assert_eq!(error.context.local_variable_handle, Some(0));

    // Out-of-range initializer handle.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    function.add_local_variable(LocalVariable::new(Some("x"), t.f32).with_init(ExpressionHandle::new(9)));
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.local_variable_handle, Some(0));
    assert_eq!(error.context.expression_handle, Some(9));

    // A ray-query local variable cannot be initialized.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let query = module.add_unnamed_type(TypeInner::RayQuery { vertex_return: false });
    let mut function = Function::new(Some("f"));
    let zero = function.add_expression(Expression::zero_value(query)); // 0
    function.add_local_variable(LocalVariable::new(Some("q"), query).with_init(zero));
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::RayQueryLocalInitializer);
    assert_eq!(error.context.local_variable_handle, Some(0));
    let _ = f32_ty;

    // Valid: literal / constant / override expression initializers.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let f32_lit = module.add_global_expression(Expression::f32(1.5));
    let f_const = module.add_constant(Constant::new(Some("C"), t.f32, f32_lit));
    let u32_lit = module.add_global_expression(Expression::u32(2));
    let n = module.add_override(Override::new(Some("N"), t.u32, Some(u32_lit)));
    let n_ref = module.add_global_expression(Expression::override_value(n));
    let mut function = Function::new(Some("f"));
    let c_expr = function.add_expression(Expression::constant(f_const)); // 0
    let lit = function.add_expression(Expression::f32(2.0)); // 1
    let ov = function.add_expression(Expression::override_value(n)); // 2
    function.add_local_variable(LocalVariable::new(Some("a"), t.f32).with_init(c_expr));
    function.add_local_variable(LocalVariable::new(Some("b"), t.f32).with_init(lit));
    function.add_local_variable(LocalVariable::new(Some("c"), t.u32).with_init(ov));
    module.add_function(function);
    let info = validate(&module);
    let f = info.function(FunctionHandle::new(0)).unwrap();
    assert_eq!(f.expression_kind(ExpressionHandle::new(0)), Some(ExpressionKind::Const));
    assert_eq!(f.expression_kind(ExpressionHandle::new(2)), Some(ExpressionKind::Override));
    let _ = n_ref;
}

#[test]
fn named_expression_rules() {
    // Valid names.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    let one = function.add_expression(Expression::f32(1.0)); // 0
    let two = function.add_expression(Expression::f32(2.0)); // 1
    let sum = function.add_expression(Expression::binary(BinaryOperator::Add, one, two)); // 2
    function.add_named_expression(one, "one");
    function.add_named_expression(sum, "sum");
    function.push_statement(Statement::return_value(sum));
    function.set_result(FunctionResult::new(t.f32));
    module.add_function(function);
    let info = validate(&module);
    let f = info.function(FunctionHandle::new(0)).unwrap();
    assert_eq!(f.named_expressions.len(), 2);
    assert_eq!(f.named_expressions[0].name, "one");
    assert_eq!(f.named_expressions[0].handle, one);
    assert_eq!(f.named_expressions[1].name, "sum");
    assert_eq!(f.named_expressions[1].handle, sum);

    // Out-of-range handle.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    let one = function.add_expression(Expression::f32(1.0));
    function.add_named_expression(one, "a");
    function.add_named_expression(ExpressionHandle::new(5), "bad");
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::InvalidNamedExpression);
    assert_eq!(error.context.function_handle, Some(0));
    assert_eq!(error.context.expression_handle, Some(5));

    // Empty name.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    let one = function.add_expression(Expression::f32(1.0));
    function.add_named_expression(one, "");
    module.add_function(function);
    expect_error(&module, ValidationErrorKind::InvalidNamedExpression);

    // Duplicate name.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    let one = function.add_expression(Expression::f32(1.0));
    let two = function.add_expression(Expression::f32(2.0));
    function.add_named_expression(one, "x");
    function.add_named_expression(two, "x");
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::DuplicateNamedExpression);
    assert_eq!(error.context.expression_handle, Some(1));

    // Same expression named twice.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    let one = function.add_expression(Expression::f32(1.0));
    function.add_named_expression(one, "x");
    function.add_named_expression(one, "y");
    module.add_function(function);
    expect_error(&module, ValidationErrorKind::DuplicateNamedExpression);
}

#[test]
fn function_expression_typing_errors_and_handles() {
    // Operand ordering inside a function arena.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    let _zero = function.add_expression(Expression::load(ExpressionHandle::new(2))); // 0
    let _one = function.add_expression(Expression::f32(1.0)); // 1
    let _two = function.add_expression(Expression::f32(2.0)); // 2
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::ExpressionOperandOutOfOrder);
    assert_eq!(error.context.function_handle, Some(0));
    assert_eq!(error.context.expression_handle, Some(0));
    assert_eq!(error.context.operand_handle, Some(2));

    // Out-of-range operand handle.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    function.add_expression(Expression::unary(UnaryOperator::Negate, ExpressionHandle::new(6)));
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.expression_handle, Some(0));
    assert_eq!(error.context.operand_handle, Some(6));

    // function_argument index out of range.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    function.add_expression(Expression::function_argument(0));
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::InvalidFunctionArgument);
    assert_eq!(error.context.argument_index, Some(0));
    assert_eq!(error.context.function_handle, Some(0));

    // local_variable / global_variable handles out of range.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    function.add_expression(Expression::local_variable(LocalVariableHandle::new(0)));
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.local_variable_handle, Some(0));

    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    function.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.global_variable_handle, Some(0));

    // load requires a pointer operand.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    let one = function.add_expression(Expression::f32(1.0));
    function.add_expression(Expression::load(one));
    module.add_function(function);
    expect_error(&module, ValidationErrorKind::InvalidLoadOperand);

    // load through an unsized pointer is invalid.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let dyn_array = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    module.add_global_variable(
        GlobalVariable::new(Some("data"), AddressSpace::Storage { access: StorageAccess::READ_WRITE }, dyn_array)
            .with_binding(0, 0),
    );
    let mut function = Function::new(Some("f"));
    let ptr = function.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    function.add_expression(Expression::load(ptr));
    module.add_function(function);
    expect_error(&module, ValidationErrorKind::InvalidLoadOperand);

    // arrayLength requires a pointer to a runtime-sized array.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    let fixed = module.add_unnamed_type(TypeInner::Array {
        base: t.f32,
        size: ArraySize::Constant(2),
        stride: 4,
    });
    let arr_local = function.add_local_variable(LocalVariable::new(Some("a"), fixed));
    let arr_ptr = function.add_expression(Expression::local_variable(arr_local)); // 0
    function.add_expression(Expression::array_length(arr_ptr));
    module.add_function(function);
    expect_error(&module, ValidationErrorKind::InvalidArrayLengthOperand);

    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    let one = function.add_expression(Expression::f32(1.0));
    function.add_expression(Expression::array_length(one));
    module.add_function(function);
    expect_error(&module, ValidationErrorKind::InvalidArrayLengthOperand);
}

#[test]
fn atomic_result_expression_typing() {
    // comparison: true requires a two-member old_value/exchanged struct with
    // equal scalar member types.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut function = Function::new(Some("f"));
    function.add_expression(Expression::atomic_result(t.u32, true));
    module.add_function(function);
    let error = expect_error(&module, ValidationErrorKind::InvalidAtomicResultType);
    assert_eq!(error.context.type_handle, Some(t.u32.raw()));

    let mut module = Module::new();
    let t = std_types(&mut module);
    let s = struct_type(
        &mut module,
        "Bad",
        vec![member("old_value", t.u32, 0, 4, 4), member("other", t.u32, 4, 4, 4)],
        8,
    );
    let mut function = Function::new(Some("f"));
    function.add_expression(Expression::atomic_result(s, true));
    module.add_function(function);
    expect_error(&module, ValidationErrorKind::InvalidAtomicResultType);

    // comparison: false requires a scalar type.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let s = struct_type(
        &mut module,
        "Pair",
        vec![member("old_value", t.u32, 0, 4, 4), member("exchanged", t.u32, 4, 4, 4)],
        8,
    );
    let mut function = Function::new(Some("f"));
    function.add_expression(Expression::atomic_result(s, false));
    module.add_function(function);
    expect_error(&module, ValidationErrorKind::InvalidAtomicResultType);

    // A valid comparison result struct is accepted when paired with its
    // compare-exchange statement.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let s = struct_type(
        &mut module,
        "Pair",
        vec![member("old_value", t.u32, 0, 4, 4), member("exchanged", t.u32, 4, 4, 4)],
        8,
    );
    let atomic_ty = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    module.add_global_variable(
        GlobalVariable::new(
            Some("a"),
            AddressSpace::Storage { access: StorageAccess::READ_WRITE_ATOMIC },
            atomic_ty,
        )
        .with_binding(0, 0),
    );
    let mut function = Function::new(Some("f"));
    let ptr = function.add_expression(Expression::global_variable(GlobalVariableHandle::new(0))); // 0
    let value = function.add_expression(Expression::u32(1)); // 1
    let compare = function.add_expression(Expression::u32(2)); // 2
    let result = function.add_expression(Expression::atomic_result(s, true)); // 3
    function.push_statement(Statement::Atomic {
        pointer: ptr,
        fun: AtomicFunction::Exchange { compare: Some(compare) },
        value,
        result: Some(result),
    });
    module.add_function(function);
    let info = validate(&module);
    assert_eq!(
        info.functions[0].expression_type(ExpressionHandle::new(3)),
        Some(&ResolvedType::value(ResolvedBase::Type(s)))
    );
}

// ===========================================================================
// Statements: control flow and stores
// ===========================================================================

#[test]
fn statement_control_flow_errors() {
    // if condition must be a bool scalar.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let cond = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::if_else(cond, Block::new(), Block::new()));
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidIfCondition);
    assert_eq!(error.context.function_handle, Some(0));
    assert_eq!(error.context.statement_path, vec![0]);
    assert_eq!(error.context.expression_handle, Some(0));

    // A pointer condition is not a bool either.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let local = f.add_local_variable(LocalVariable::new(Some("x"), t.f32));
    let ptr = f.add_expression(Expression::local_variable(local));
    f.push_statement(Statement::if_else(ptr, Block::new(), Block::new()));
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidIfCondition);
    assert_eq!(error.context.statement_path, vec![0]);

    // switch selector must be an integer scalar.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let selector = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::Switch {
        selector,
        cases: vec![SwitchCase::new(SwitchValue::Default, Block::new())],
    });
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidSwitchSelector);
    assert_eq!(error.context.statement_path, vec![0]);

    // switch case value signedness must match the selector.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let selector = f.add_expression(Expression::u32(1));
    f.push_statement(Statement::Switch {
        selector,
        cases: vec![
            SwitchCase::new(SwitchValue::I32(1), Block::new()),
            SwitchCase::new(SwitchValue::Default, Block::new()),
        ],
    });
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::SwitchCaseTypeMismatch);
    assert_eq!(error.context.statement_path, vec![0]);

    // Duplicate case value.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let selector = f.add_expression(Expression::u32(1));
    f.push_statement(Statement::Switch {
        selector,
        cases: vec![
            SwitchCase::new(SwitchValue::U32(1), Block::new()),
            SwitchCase::new(SwitchValue::U32(1), Block::new()),
            SwitchCase::new(SwitchValue::Default, Block::new()),
        ],
    });
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::DuplicateSwitchCase);
    assert_eq!(error.context.statement_path, vec![0]);

    // Missing and duplicate default.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let selector = f.add_expression(Expression::u32(1));
    f.push_statement(Statement::Switch {
        selector,
        cases: vec![SwitchCase::new(SwitchValue::U32(1), Block::new())],
    });
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::MissingSwitchDefault);
    assert_eq!(error.context.statement_path, vec![0]);

    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let selector = f.add_expression(Expression::u32(1));
    f.push_statement(Statement::Switch {
        selector,
        cases: vec![
            SwitchCase::new(SwitchValue::Default, Block::new()),
            SwitchCase::new(SwitchValue::Default, Block::new()),
        ],
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::MultipleSwitchDefault);

    // Last case may not fall through.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let selector = f.add_expression(Expression::u32(1));
    f.push_statement(Statement::Switch {
        selector,
        cases: vec![
            SwitchCase::new(SwitchValue::U32(1), Block::new()),
            SwitchCase {
                value: SwitchValue::Default,
                body: Block::new(),
                fall_through: true,
            },
        ],
    });
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::SwitchFallThroughOnLastCase);
    assert_eq!(error.context.statement_path, vec![0]);

    // break_if must be a bool scalar.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let cond = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::Loop {
        body: Block::new(),
        continuing: Block::new(),
        break_if: Some(cond),
    });
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidLoopBreakCondition);
    assert_eq!(error.context.statement_path, vec![0]);

    // break / continue outside a loop or switch.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    f.push_statement(Statement::Break);
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::BreakOutsideLoopOrSwitch);
    assert_eq!(error.context.statement_path, vec![0]);

    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    f.push_statement(Statement::Continue);
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::ContinueOutsideLoop);
    assert_eq!(error.context.statement_path, vec![0]);

    // break / continue / return directly inside a continuing block.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    f.push_statement(Statement::Loop {
        body: Block::new(),
        continuing: Block::from_vec(vec![Statement::Break]),
        break_if: None,
    });
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::BreakOutsideLoopOrSwitch);
    assert_eq!(error.context.statement_path, vec![0, u32::MAX, 0]);

    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    f.push_statement(Statement::Loop {
        body: Block::new(),
        continuing: Block::from_vec(vec![Statement::Continue]),
        break_if: None,
    });
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::ContinueOutsideLoop);
    assert_eq!(error.context.statement_path, vec![0, u32::MAX, 0]);

    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    f.set_result(FunctionResult::new(t.f32));
    f.push_statement(Statement::Loop {
        body: Block::new(),
        continuing: Block::from_vec(vec![Statement::return_void()]),
        break_if: None,
    });
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidReturnSpot);
    assert_eq!(error.context.statement_path, vec![0, u32::MAX, 0]);

    // Return type/value compatibility, including inside a branch.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let one = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::return_value(one));
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::ReturnTypeMismatch);
    assert_eq!(error.context.statement_path, vec![0]);
    assert_eq!(error.context.expression_handle, Some(0));

    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    f.set_result(FunctionResult::new(t.f32));
    f.push_statement(Statement::return_void());
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::ReturnTypeMismatch);

    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    f.set_result(FunctionResult::new(t.f32));
    let wrong = f.add_expression(Expression::u32(1)); // 0
    let cond = f.add_expression(Expression::boolean(true)); // 1
    f.push_statement(Statement::if_else(
        cond,
        Block::from_vec(vec![Statement::return_value(wrong)]),
        Block::new(),
    ));
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::ReturnTypeMismatch);
    assert_eq!(error.context.statement_path, vec![0, 0]);
    assert_eq!(error.context.expression_handle, Some(0));

    // A void function may fall off the end (no return required).
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    f.push_statement(Statement::Block(Block::new()));
    module.add_function(f);
    validate(&module);
}

#[test]
fn valid_switch_and_loop_control_flow() {
    // fn pick(sel: u32) -> u32 { var r: u32 = 0; switch sel { case 0: { r = 1; break; } case 1: { r = 2; fallthrough; } default: { r = 1; } } return r; }
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("pick"));
    f.add_argument(FunctionArgument::new(Some("sel"), t.u32));
    f.set_result(FunctionResult::new(t.u32));
    let sel = f.add_expression(Expression::function_argument(0)); // 0
    let zero = f.add_expression(Expression::u32(0)); // 1
    let one = f.add_expression(Expression::u32(1)); // 2
    let two = f.add_expression(Expression::u32(2)); // 3
    let r = f.add_local_variable(LocalVariable::new(Some("r"), t.u32).with_init(zero));
    let r_ptr = f.add_expression(Expression::local_variable(r)); // 4
    let r_value = f.add_expression(Expression::load(r_ptr)); // 5
    f.push_statement(Statement::Switch {
        selector: sel,
        cases: vec![
            SwitchCase {
                value: SwitchValue::U32(0),
                body: Block::from_vec(vec![
                    Statement::store(r_ptr, one),
                    Statement::Break,
                ]),
                fall_through: false,
            },
            SwitchCase {
                value: SwitchValue::U32(1),
                body: Block::from_vec(vec![Statement::store(r_ptr, two)]),
                fall_through: true,
            },
            SwitchCase::new(
                SwitchValue::Default,
                Block::from_vec(vec![Statement::store(r_ptr, one)]),
            ),
        ],
    });
    f.push_statement(Statement::return_value(r_value));
    module.add_function(f);

    // fn sum(n: u32) -> u32 { var i: u32 = 0; var acc: u32 = 0; loop { if i >= n { break; } acc = acc + i; i = i + 1; continuing { break if i >= n; } } return acc; }
    let mut loop_fn = Function::new(Some("sum"));
    loop_fn.add_argument(FunctionArgument::new(Some("n"), t.u32));
    loop_fn.set_result(FunctionResult::new(t.u32));
    let n = loop_fn.add_expression(Expression::function_argument(0)); // 0
    let zero = loop_fn.add_expression(Expression::u32(0)); // 1
    let one = loop_fn.add_expression(Expression::u32(1)); // 2
    let i_var = loop_fn.add_local_variable(LocalVariable::new(Some("i"), t.u32).with_init(zero));
    let acc_var = loop_fn.add_local_variable(LocalVariable::new(Some("acc"), t.u32).with_init(zero));
    let i_ptr = loop_fn.add_expression(Expression::local_variable(i_var)); // 3
    let i_val = loop_fn.add_expression(Expression::load(i_ptr)); // 4
    let acc_ptr = loop_fn.add_expression(Expression::local_variable(acc_var)); // 5
    let acc_val = loop_fn.add_expression(Expression::load(acc_ptr)); // 6
    let cond = loop_fn.add_expression(Expression::binary(BinaryOperator::GreaterEqual, i_val, n)); // 7
    let acc_plus_i = loop_fn.add_expression(Expression::binary(BinaryOperator::Add, acc_val, i_val)); // 8
    let i_plus_one = loop_fn.add_expression(Expression::binary(BinaryOperator::Add, i_val, one)); // 9
    let break_cond = loop_fn.add_expression(Expression::binary(BinaryOperator::GreaterEqual, i_val, n)); // 10
    let acc_final = loop_fn.add_expression(Expression::load(acc_ptr)); // 11
    loop_fn.push_statement(Statement::Loop {
        body: Block::from_vec(vec![
            Statement::if_else(cond, Block::from_vec(vec![Statement::Break]), Block::new()),
            Statement::store(acc_ptr, acc_plus_i),
            Statement::store(i_ptr, i_plus_one),
        ]),
        continuing: Block::new(),
        break_if: Some(break_cond),
    });
    loop_fn.push_statement(Statement::return_value(acc_final));
    module.add_function(loop_fn);

    let info = validate(&module);
    assert_eq!(info.functions.len(), 2);
    let pick = info.function(FunctionHandle::new(0)).unwrap();
    assert_eq!(pick.result, Some(t.u32));
    assert_eq!(pick.stage_requirement, StageMask::ALL);
    let sum = info.function(FunctionHandle::new(1)).unwrap();
    assert_eq!(sum.result, Some(t.u32));
    assert_eq!(
        sum.expression_type(ExpressionHandle::new(7)),
        Some(&ResolvedType::value(ResolvedBase::Scalar(Scalar::BOOL)))
    );
    assert_eq!(
        sum.expression_type(ExpressionHandle::new(8)),
        Some(&ResolvedType::value(ResolvedBase::Type(t.u32)))
    );
}

#[test]
fn statement_store_rules() {
    // store destination must be a pointer.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let lit = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::store(lit, lit));
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidStorePointer);
    assert_eq!(error.context.statement_path, vec![0]);
    assert_eq!(error.context.expression_handle, Some(0));

    // Writing through uniform / read-only storage pointers is invalid.
    let mut module = Module::new();
    let t = std_types(&mut module);
    module.add_global_variable(
        GlobalVariable::new(Some("u"), AddressSpace::Uniform, t.f32).with_binding(0, 0),
    );
    let mut f = Function::new(Some("f"));
    let ptr = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let lit = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::store(ptr, lit));
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::StoreToReadOnly);
    assert_eq!(error.context.expression_handle, Some(0));

    let mut module = Module::new();
    let t = std_types(&mut module);
    module.add_global_variable(
        GlobalVariable::new(Some("s"), AddressSpace::Storage { access: StorageAccess::LOAD }, t.f32)
            .with_binding(0, 0),
    );
    let mut f = Function::new(Some("f"));
    let ptr = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let lit = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::store(ptr, lit));
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::StoreToReadOnly);

    // Writing through a handle-space value is not a pointer store.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let image = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    module.add_global_variable(
        GlobalVariable::new(Some("tex"), AddressSpace::Handle, image).with_binding(0, 0),
    );
    let mut f = Function::new(Some("f"));
    let tex = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let lit = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::store(tex, lit));
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidStorePointer);

    // Stored value type must match the pointee.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let local = f.add_local_variable(LocalVariable::new(Some("x"), t.f32));
    let ptr = f.add_expression(Expression::local_variable(local));
    let wrong = f.add_expression(Expression::u32(1));
    f.push_statement(Statement::store(ptr, wrong));
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::StoreTypeMismatch);
    assert_eq!(error.context.statement_path, vec![0]);
    assert_eq!(error.context.expression_handle, Some(1));

    // Storing through a pointer to an unsized type is invalid.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let dyn_array = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    module.add_global_variable(
        GlobalVariable::new(Some("data"), AddressSpace::Storage { access: StorageAccess::READ_WRITE }, dyn_array)
            .with_binding(0, 0),
    );
    let mut f = Function::new(Some("f"));
    let ptr = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let lit = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::store(ptr, lit));
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidStorePointer);

    // A pointer to a ray query cannot be stored through.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let query = module.add_unnamed_type(TypeInner::RayQuery { vertex_return: false });
    let mut f = Function::new(Some("f"));
    let q = f.add_local_variable(LocalVariable::new(Some("q"), query));
    let ptr = f.add_expression(Expression::local_variable(q));
    let lit = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::store(ptr, lit));
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidStorePointer);
    let _ = f32_ty;

    // naga parity: storing a scalar to an atomic<T> pointer is allowed.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let atomic_ty = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    module.add_global_variable(
        GlobalVariable::new(
            Some("a"),
            AddressSpace::Storage { access: StorageAccess::READ_WRITE_ATOMIC },
            atomic_ty,
        )
        .with_binding(0, 0),
    );
    let mut f = Function::new(Some("f"));
    let ptr = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0))); // 0
    let value = f.add_expression(Expression::u32(7)); // 1
    f.push_statement(Statement::store(ptr, value));
    module.add_function(f);
    let info = validate(&module);
    let f_info = info.function(FunctionHandle::new(0)).unwrap();
    assert_eq!(
        f_info.expression_type(ExpressionHandle::new(0)),
        Some(&ResolvedType::pointer(
            ResolvedBase::Type(atomic_ty),
            AddressSpace::Storage { access: StorageAccess::READ_WRITE_ATOMIC }
        ))
    );

    // A wrong scalar type for an atomic store is a type mismatch.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let atomic_ty = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    module.add_global_variable(
        GlobalVariable::new(
            Some("a"),
            AddressSpace::Storage { access: StorageAccess::READ_WRITE_ATOMIC },
            atomic_ty,
        )
        .with_binding(0, 0),
    );
    let mut f = Function::new(Some("f"));
    let ptr = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let wrong = f.add_expression(Expression::f32(7.0));
    f.push_statement(Statement::store(ptr, wrong));
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::StoreTypeMismatch);
}

// ===========================================================================
// Atomics, workgroup-uniform loads, barriers, image operations
// ===========================================================================

fn storage_atomic_module(access: StorageAccess) -> (Module, StdTypes, TypeHandle) {
    let (mut module, t) = std_module();
    let atomic_ty = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    module.add_global_variable(
        GlobalVariable::new(
            Some("counter"),
            AddressSpace::Storage { access },
            atomic_ty,
        )
        .with_binding(0, 0),
    );
    (module, t, atomic_ty)
}

#[test]
fn atomic_statement_rules() {
    // The pointer operand must be a pointer.
    let (mut module, _t, _a) = storage_atomic_module(StorageAccess::READ_WRITE_ATOMIC);
    let mut f = Function::new(Some("f"));
    let not_a_pointer = f.add_expression(Expression::u32(1));
    let value = f.add_expression(Expression::u32(2));
    f.push_statement(Statement::Atomic {
        pointer: not_a_pointer,
        fun: AtomicFunction::Add,
        value,
        result: None,
    });
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidAtomicStatement);
    assert_eq!(error.context.statement_path, vec![0]);
    assert_eq!(error.context.expression_handle, Some(0));

    // The pointee must be atomic<T>.
    let (mut module, t) = std_module();
    let mut f = Function::new(Some("f"));
    let local = f.add_local_variable(LocalVariable::new(Some("x"), t.u32));
    let ptr = f.add_expression(Expression::local_variable(local));
    let value = f.add_expression(Expression::u32(2));
    f.push_statement(Statement::Atomic {
        pointer: ptr,
        fun: AtomicFunction::Add,
        value,
        result: None,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidAtomicStatement);

    // Storage atomics require the ATOMIC access bit.
    let (mut module, _t, _a) = storage_atomic_module(StorageAccess::READ_WRITE);
    let mut f = Function::new(Some("f"));
    let ptr = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let value = f.add_expression(Expression::u32(2));
    f.push_statement(Statement::Atomic {
        pointer: ptr,
        fun: AtomicFunction::Add,
        value,
        result: None,
    });
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidAtomicStatement);
    assert_eq!(error.context.expression_handle, Some(0));

    // The value must be a scalar of the atomic's scalar type.
    let (mut module, _t, _a) = storage_atomic_module(StorageAccess::READ_WRITE_ATOMIC);
    let mut f = Function::new(Some("f"));
    let ptr = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let wrong = f.add_expression(Expression::f32(2.0));
    f.push_statement(Statement::Atomic {
        pointer: ptr,
        fun: AtomicFunction::Add,
        value: wrong,
        result: None,
    });
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidAtomicStatement);
    assert_eq!(error.context.expression_handle, Some(1));

    // Compare-exchange comparison value type.
    let (mut module, _t, _a) = storage_atomic_module(StorageAccess::READ_WRITE_ATOMIC);
    let mut f = Function::new(Some("f"));
    let ptr = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let value = f.add_expression(Expression::u32(2));
    let compare = f.add_expression(Expression::f32(2.0));
    f.push_statement(Statement::Atomic {
        pointer: ptr,
        fun: AtomicFunction::Exchange { compare: Some(compare) },
        value,
        result: None,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidAtomicStatement);

    // A result handle must be an AtomicResult expression.
    let (mut module, _t, _a) = storage_atomic_module(StorageAccess::READ_WRITE_ATOMIC);
    let mut f = Function::new(Some("f"));
    let ptr = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let value = f.add_expression(Expression::u32(2));
    let fake_result = f.add_expression(Expression::u32(0));
    f.push_statement(Statement::Atomic {
        pointer: ptr,
        fun: AtomicFunction::Add,
        value,
        result: Some(fake_result),
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidAtomicStatement);

    // The AtomicResult comparison flag must match the operation.
    let (mut module, t, _a) = storage_atomic_module(StorageAccess::READ_WRITE_ATOMIC);
    let pair = struct_type(
        &mut module,
        "Pair",
        vec![member("old_value", t.u32, 0, 4, 4), member("exchanged", t.u32, 4, 4, 4)],
        8,
    );
    let mut f = Function::new(Some("f"));
    let ptr = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let value = f.add_expression(Expression::u32(2));
    let result = f.add_expression(Expression::atomic_result(pair, true));
    f.push_statement(Statement::Atomic {
        pointer: ptr,
        fun: AtomicFunction::Add,
        value,
        result: Some(result),
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidAtomicStatement);

    // The AtomicResult type must match the atomic's scalar type.
    let (mut module, t, _a) = storage_atomic_module(StorageAccess::READ_WRITE_ATOMIC);
    let mut f = Function::new(Some("f"));
    let ptr = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let value = f.add_expression(Expression::u32(2));
    let result = f.add_expression(Expression::atomic_result(t.f32, false));
    f.push_statement(Statement::Atomic {
        pointer: ptr,
        fun: AtomicFunction::Add,
        value,
        result: Some(result),
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidAtomicStatement);

    // atomicExchange (non-comparison) must produce a result.
    let (mut module, _t, _a) = storage_atomic_module(StorageAccess::READ_WRITE_ATOMIC);
    let mut f = Function::new(Some("f"));
    let ptr = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let value = f.add_expression(Expression::u32(2));
    f.push_statement(Statement::Atomic {
        pointer: ptr,
        fun: AtomicFunction::Exchange { compare: None },
        value,
        result: None,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidAtomicStatement);

    // Compare-exchange result struct members must match the atomic scalar.
    let mut module = Module::new();
    let i32_ty = scalar(&mut module, Scalar::I32);
    let u32_ty = scalar(&mut module, Scalar::U32);
    let atomic_ty = module.add_unnamed_type(TypeInner::Atomic(Scalar::I32));
    let pair = struct_type(
        &mut module,
        "Pair",
        vec![member("old_value", u32_ty, 0, 4, 4), member("exchanged", u32_ty, 4, 4, 4)],
        8,
    );
    module.add_global_variable(
        GlobalVariable::new(
            Some("counter"),
            AddressSpace::Storage { access: StorageAccess::READ_WRITE_ATOMIC },
            atomic_ty,
        )
        .with_binding(0, 0),
    );
    let mut f = Function::new(Some("f"));
    let ptr = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let value = f.add_expression(Expression::i32(1));
    let compare = f.add_expression(Expression::i32(2));
    let result = f.add_expression(Expression::atomic_result(pair, true));
    f.push_statement(Statement::Atomic {
        pointer: ptr,
        fun: AtomicFunction::Exchange { compare: Some(compare) },
        value,
        result: Some(result),
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidAtomicStatement);
    let _ = i32_ty;

    // Atomics are limited to storage and workgroup space.
    let mut module = Module::new();
    let u32_ty = scalar(&mut module, Scalar::U32);
    let atomic_ty = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    let ptr_private = module.add_unnamed_type(TypeInner::Pointer {
        base: atomic_ty,
        space: AddressSpace::Private,
    });
    let mut f = Function::new(Some("f"));
    f.add_argument(FunctionArgument::new(Some("p"), ptr_private));
    let ptr = f.add_expression(Expression::function_argument(0));
    let value = f.add_expression(Expression::u32(1));
    f.push_statement(Statement::Atomic {
        pointer: ptr,
        fun: AtomicFunction::Add,
        value,
        result: None,
    });
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidAtomicStatement);
    assert_eq!(error.context.expression_handle, Some(0));
    let _ = u32_ty;

    // Valid: workgroup atomic without a result.
    let (mut module, _t) = std_module();
    let atomic_ty = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    module.add_global_variable(GlobalVariable::new(Some("a"), AddressSpace::WorkGroup, atomic_ty));
    let mut f = Function::new(Some("f"));
    let ptr = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let value = f.add_expression(Expression::u32(1));
    f.push_statement(Statement::Atomic {
        pointer: ptr,
        fun: AtomicFunction::Add,
        value,
        result: None,
    });
    module.add_function(f);
    validate(&module);

    // Valid: storage atomic with a result; the result type is the atomic
    // scalar.
    let (mut module, t, _a) = storage_atomic_module(StorageAccess::READ_WRITE_ATOMIC);
    let mut f = Function::new(Some("f"));
    let ptr = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0))); // 0
    let value = f.add_expression(Expression::u32(1)); // 1
    let result = f.add_expression(Expression::atomic_result(t.u32, false)); // 2
    f.push_statement(Statement::Atomic {
        pointer: ptr,
        fun: AtomicFunction::Add,
        value,
        result: Some(result),
    });
    module.add_function(f);
    let info = validate(&module);
    assert_eq!(
        info.functions[0].expression_type(ExpressionHandle::new(2)),
        Some(&ResolvedType::value(ResolvedBase::Type(t.u32)))
    );
}

#[test]
fn workgroup_uniform_load_and_barrier_rules() {
    // WGU pointer must be a pointer in workgroup space; result must be a
    // WorkGroupUniformLoadResult of the pointee type.
    let (mut module, t) = std_module();
    module.add_global_variable(GlobalVariable::new(Some("w"), AddressSpace::WorkGroup, t.f32));
    let mut f = Function::new(Some("f"));
    let wg = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let result = f.add_expression(Expression::workgroup_uniform_load_result(t.f32));
    f.push_statement(Statement::WorkGroupUniformLoad {
        pointer: wg,
        result,
    });
    module.add_function(f);
    let info = validate(&module);
    let f_info = info.function(FunctionHandle::new(0)).unwrap();
    assert_eq!(f_info.stage_requirement, StageMask::COMPUTE);
    assert_eq!(
        f_info.expression_type(ExpressionHandle::new(1)),
        Some(&ResolvedType::value(ResolvedBase::Type(t.f32)))
    );

    // Non-pointer operand.
    let (mut module, t) = std_module();
    let mut f = Function::new(Some("f"));
    let lit = f.add_expression(Expression::f32(1.0));
    let result = f.add_expression(Expression::workgroup_uniform_load_result(t.f32));
    f.push_statement(Statement::WorkGroupUniformLoad {
        pointer: lit,
        result,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidWorkGroupUniformLoad);

    // Non-workgroup pointer.
    let (mut module, t) = std_module();
    let mut f = Function::new(Some("f"));
    let local = f.add_local_variable(LocalVariable::new(Some("x"), t.f32));
    let ptr = f.add_expression(Expression::local_variable(local));
    let result = f.add_expression(Expression::workgroup_uniform_load_result(t.f32));
    f.push_statement(Statement::WorkGroupUniformLoad {
        pointer: ptr,
        result,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidWorkGroupUniformLoad);

    // Result handle is not a WorkGroupUniformLoadResult expression.
    let (mut module, t) = std_module();
    module.add_global_variable(GlobalVariable::new(Some("w"), AddressSpace::WorkGroup, t.f32));
    let mut f = Function::new(Some("f"));
    let wg = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let fake = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::WorkGroupUniformLoad {
        pointer: wg,
        result: fake,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidWorkGroupUniformLoad);

    // Result type mismatch.
    let (mut module, t) = std_module();
    module.add_global_variable(GlobalVariable::new(Some("w"), AddressSpace::WorkGroup, t.f32));
    let mut f = Function::new(Some("f"));
    let wg = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let result = f.add_expression(Expression::workgroup_uniform_load_result(t.u32));
    f.push_statement(Statement::WorkGroupUniformLoad {
        pointer: wg,
        result,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidWorkGroupUniformLoad);

    // Unused WGU result expression.
    let (mut module, t) = std_module();
    module.add_global_variable(GlobalVariable::new(Some("w"), AddressSpace::WorkGroup, t.f32));
    let mut f = Function::new(Some("f"));
    let _wg = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let _result = f.add_expression(Expression::workgroup_uniform_load_result(t.f32));
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::ResultExpressionUnused);
    assert_eq!(error.context.expression_handle, Some(1));

    // Unused AtomicResult expression.
    let (mut module, t, _a) = storage_atomic_module(StorageAccess::READ_WRITE_ATOMIC);
    let mut f = Function::new(Some("f"));
    let _ptr = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let _result = f.add_expression(Expression::atomic_result(t.u32, false));
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::ResultExpressionUnused);
    assert_eq!(error.context.expression_handle, Some(1));

    // Valid barriers; stage requirement becomes COMPUTE.
    let (mut module, _t) = std_module();
    let mut f = Function::new(Some("f"));
    f.push_statement(Statement::ControlBarrier(
        Barrier::WORK_GROUP.union(Barrier::STORAGE),
    ));
    f.push_statement(Statement::MemoryBarrier(Barrier::TEXTURE));
    module.add_function(f);
    let info = validate(&module);
    assert_eq!(info.functions[0].stage_requirement, StageMask::COMPUTE);

    // Unknown barrier bits.
    let (mut module, _t) = std_module();
    let mut f = Function::new(Some("f"));
    f.push_statement(Statement::ControlBarrier(Barrier(0x100)));
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidBarrier);
    assert_eq!(error.context.statement_path, vec![0]);

    let (mut module, _t) = std_module();
    let mut f = Function::new(Some("f"));
    f.push_statement(Statement::MemoryBarrier(Barrier(0x200)));
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidBarrier);
}

struct ImageTestTypes {
    t: StdTypes,
    sampled: TypeHandle,
    sampled_array: TypeHandle,
    d1_sampled: TypeHandle,
    depth: TypeHandle,
    ms_depth: TypeHandle,
    storage: TypeHandle,
    storage_ro: TypeHandle,
    array_storage: TypeHandle,
    external: TypeHandle,
    sampler: TypeHandle,
    c_sampler: TypeHandle,
}

fn image_test_types(module: &mut Module) -> ImageTestTypes {
    let t = std_types(module);
    let sampled = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    let sampled_array = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: true,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    let d1_sampled = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D1,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    let depth = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Depth { multi: false },
    });
    let ms_depth = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Depth { multi: true },
    });
    let storage = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Storage {
            format: StorageFormat::Rgba8Unorm,
            access: StorageAccess::LOAD.union(StorageAccess::STORE),
        },
    });
    let storage_ro = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Storage {
            format: StorageFormat::Rgba8Unorm,
            access: StorageAccess::LOAD,
        },
    });
    let array_storage = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: true,
        class: ImageClass::Storage {
            format: StorageFormat::Rgba8Unorm,
            access: StorageAccess::LOAD.union(StorageAccess::STORE),
        },
    });
    let external = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::External,
    });
    ImageTestTypes {
        sampled,
        sampled_array,
        d1_sampled,
        depth,
        ms_depth,
        storage,
        storage_ro,
        array_storage,
        external,
        sampler: module.add_unnamed_type(TypeInner::Sampler { comparison: false }),
        c_sampler: module.add_unnamed_type(TypeInner::Sampler { comparison: true }),
        t,
    }
}

fn add_handle_global(module: &mut Module, ty: TypeHandle, binding: u32) -> GlobalVariableHandle {
    module.add_global_variable(
        GlobalVariable::new(None, AddressSpace::Handle, ty).with_binding(0, binding),
    )
}

#[test]
fn image_expression_rules() {
    // Sampling a storage image is invalid.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.storage, 0);
    let smp = add_handle_global(&mut module, it.sampler, 1);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let sampler = f.add_expression(Expression::global_variable(smp));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2f));
    let _sample = f.add_expression(Expression::ImageSample {
        image,
        sampler,
        gather: None,
        coordinate: coord,
        array_index: None,
        offset: None,
        level: SampleLevel::Auto,
        depth_ref: None,
        clamp_to_edge: false,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageClass);

    // Comparison sampling mismatch: comparison sampler on a non-depth image.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.sampled, 0);
    let smp = add_handle_global(&mut module, it.c_sampler, 1);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let sampler = f.add_expression(Expression::global_variable(smp));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2f));
    let depth_ref = f.add_expression(Expression::f32(0.5));
    let _sample = f.add_expression(Expression::ImageSample {
        image,
        sampler,
        gather: None,
        coordinate: coord,
        array_index: None,
        offset: None,
        level: SampleLevel::Auto,
        depth_ref: Some(depth_ref),
        clamp_to_edge: false,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageOperation);

    // Non-comparison sampler with a depth reference.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.depth, 0);
    let smp = add_handle_global(&mut module, it.sampler, 1);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let sampler = f.add_expression(Expression::global_variable(smp));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2f));
    let depth_ref = f.add_expression(Expression::f32(0.5));
    let _sample = f.add_expression(Expression::ImageSample {
        image,
        sampler,
        gather: None,
        coordinate: coord,
        array_index: None,
        offset: None,
        level: SampleLevel::Auto,
        depth_ref: Some(depth_ref),
        clamp_to_edge: false,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageOperation);

    // Missing array index for an arrayed image.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.sampled_array, 0);
    let smp = add_handle_global(&mut module, it.sampler, 1);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let sampler = f.add_expression(Expression::global_variable(smp));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2f));
    let _sample = f.add_expression(Expression::ImageSample {
        image,
        sampler,
        gather: None,
        coordinate: coord,
        array_index: None,
        offset: None,
        level: SampleLevel::Zero,
        depth_ref: None,
        clamp_to_edge: false,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageOperation);

    // Wrong coordinate shape for a 2D image.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.sampled, 0);
    let smp = add_handle_global(&mut module, it.sampler, 1);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let sampler = f.add_expression(Expression::global_variable(smp));
    let coord = f.add_expression(Expression::zero_value(it.t.f32));
    let _sample = f.add_expression(Expression::ImageSample {
        image,
        sampler,
        gather: None,
        coordinate: coord,
        array_index: None,
        offset: None,
        level: SampleLevel::Zero,
        depth_ref: None,
        clamp_to_edge: false,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageOperation);

    // Exact level has the wrong scalar kind for a non-depth image.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.sampled, 0);
    let smp = add_handle_global(&mut module, it.sampler, 1);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let sampler = f.add_expression(Expression::global_variable(smp));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2f));
    let level = f.add_expression(Expression::u32(0));
    let _sample = f.add_expression(Expression::ImageSample {
        image,
        sampler,
        gather: None,
        coordinate: coord,
        array_index: None,
        offset: None,
        level: SampleLevel::Exact(level),
        depth_ref: None,
        clamp_to_edge: false,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageOperation);

    // gather requires a 2D or cube image.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let d3 = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D3,
        arrayed: false,
        class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
    });
    let img = add_handle_global(&mut module, d3, 0);
    let smp = add_handle_global(&mut module, it.sampler, 1);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let sampler = f.add_expression(Expression::global_variable(smp));
    let coord = f.add_expression(Expression::zero_value(it.t.vec3f));
    let _sample = f.add_expression(Expression::ImageSample {
        image,
        sampler,
        gather: Some(SwizzleComponent::X),
        coordinate: coord,
        array_index: None,
        offset: None,
        level: SampleLevel::Zero,
        depth_ref: None,
        clamp_to_edge: false,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageOperation);

    // Sample offset must be a constant expression.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.sampled, 0);
    let smp = add_handle_global(&mut module, it.sampler, 1);
    let mut f = Function::new(Some("f"));
    f.add_argument(FunctionArgument::new(Some("off"), it.t.vec2i));
    let image = f.add_expression(Expression::global_variable(img));
    let sampler = f.add_expression(Expression::global_variable(smp));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2f));
    let offset = f.add_expression(Expression::function_argument(0));
    let _sample = f.add_expression(Expression::ImageSample {
        image,
        sampler,
        gather: None,
        coordinate: coord,
        array_index: None,
        offset: Some(offset),
        level: SampleLevel::Zero,
        depth_ref: None,
        clamp_to_edge: false,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageOperation);

    // clamp_to_edge requires level Zero (and no depth comparison).
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.sampled, 0);
    let smp = add_handle_global(&mut module, it.sampler, 1);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let sampler = f.add_expression(Expression::global_variable(smp));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2f));
    let _sample = f.add_expression(Expression::ImageSample {
        image,
        sampler,
        gather: None,
        coordinate: coord,
        array_index: None,
        offset: None,
        level: SampleLevel::Auto,
        depth_ref: None,
        clamp_to_edge: true,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageOperation);

    // ImageLoad: external textures cannot be loaded.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.external, 0);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2i));
    let _load = f.add_expression(Expression::ImageLoad {
        image,
        coordinate: coord,
        array_index: None,
        sample: None,
        level: None,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageClass);

    // ImageLoad coordinate must be an integer vector matching the dimension.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.sampled, 0);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2f));
    let level = f.add_expression(Expression::u32(0));
    let _load = f.add_expression(Expression::ImageLoad {
        image,
        coordinate: coord,
        array_index: None,
        sample: None,
        level: Some(level),
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageOperation);

    // Multisampled image needs a sample index.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.ms_depth, 0);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2i));
    let _load = f.add_expression(Expression::ImageLoad {
        image,
        coordinate: coord,
        array_index: None,
        sample: None,
        level: None,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageOperation);

    // Non-multisampled image rejects a sample index.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.sampled, 0);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2i));
    let sample = f.add_expression(Expression::u32(0));
    let level = f.add_expression(Expression::u32(0));
    let _load = f.add_expression(Expression::ImageLoad {
        image,
        coordinate: coord,
        array_index: None,
        sample: Some(sample),
        level: Some(level),
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageOperation);

    // Mipmapped image needs a level.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.sampled, 0);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2i));
    let _load = f.add_expression(Expression::ImageLoad {
        image,
        coordinate: coord,
        array_index: None,
        sample: None,
        level: None,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageOperation);

    // Array index presence must match `arrayed`.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.sampled_array, 0);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2i));
    let level = f.add_expression(Expression::u32(0));
    let _load = f.add_expression(Expression::ImageLoad {
        image,
        coordinate: coord,
        array_index: None,
        sample: None,
        level: Some(level),
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageOperation);

    // Image query class requirements.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.sampled, 0);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let _q = f.add_expression(Expression::image_query(image, ImageQuery::NumLayers));
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageClass);

    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.sampled, 0);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let _q = f.add_expression(Expression::image_query(image, ImageQuery::NumSamples));
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageClass);

    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.ms_depth, 0);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let level = f.add_expression(Expression::u32(0));
    let _q = f.add_expression(Expression::image_query(
        image,
        ImageQuery::Size { level: Some(level) },
    ));
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageClass);

    // Valid image query result shapes.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let g_sampled = add_handle_global(&mut module, it.sampled, 0);
    let g_array = add_handle_global(&mut module, it.sampled_array, 1);
    let g_ms = add_handle_global(&mut module, it.ms_depth, 2);
    let g_d1 = add_handle_global(&mut module, it.d1_sampled, 3);
    let mut f = Function::new(Some("f"));
    let s0 = f.add_expression(Expression::global_variable(g_sampled)); // 0
    let _size2 = f.add_expression(Expression::image_query(s0, ImageQuery::Size { level: None })); // 1
    let s1 = f.add_expression(Expression::global_variable(g_array)); // 2
    let _layers = f.add_expression(Expression::image_query(s1, ImageQuery::NumLayers)); // 3
    let s2 = f.add_expression(Expression::global_variable(g_ms)); // 4
    let _samples = f.add_expression(Expression::image_query(s2, ImageQuery::NumSamples)); // 5
    let s3 = f.add_expression(Expression::global_variable(g_sampled)); // 6
    let _levels = f.add_expression(Expression::image_query(s3, ImageQuery::NumLevels)); // 7
    let s4 = f.add_expression(Expression::global_variable(g_d1)); // 8
    let _size1 = f.add_expression(Expression::image_query(s4, ImageQuery::Size { level: None })); // 9
    module.add_function(f);
    let info = validate(&module);
    let f_info = info.function(FunctionHandle::new(0)).unwrap();
    let ty = |index: u32| f_info.expression_type(ExpressionHandle::new(index)).copied().unwrap().base;
    assert_eq!(
        ty(1),
        ResolvedBase::Vector { size: VectorSize::Bi, scalar: Scalar::U32 }
    );
    assert_eq!(ty(3), ResolvedBase::Scalar(Scalar::U32));
    assert_eq!(ty(5), ResolvedBase::Scalar(Scalar::U32));
    assert_eq!(ty(7), ResolvedBase::Scalar(Scalar::U32));
    assert_eq!(ty(9), ResolvedBase::Scalar(Scalar::U32));
}

#[test]
fn image_store_statement_rules() {
    // Valid store into a writable storage image.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.storage, 0);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2i));
    let value = f.add_expression(Expression::zero_value(it.t.vec4f));
    f.push_statement(Statement::ImageStore {
        image,
        coordinate: coord,
        array_index: None,
        value,
    });
    module.add_function(f);
    validate(&module);

    // Sampled image cannot be stored to.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.sampled, 0);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2i));
    let value = f.add_expression(Expression::zero_value(it.t.vec4f));
    f.push_statement(Statement::ImageStore {
        image,
        coordinate: coord,
        array_index: None,
        value,
    });
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidImageStore);
    assert_eq!(error.context.statement_path, vec![0]);
    assert_eq!(error.context.expression_handle, Some(0));

    // Read-only storage image cannot be stored to.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.storage_ro, 0);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2i));
    let value = f.add_expression(Expression::zero_value(it.t.vec4f));
    f.push_statement(Statement::ImageStore {
        image,
        coordinate: coord,
        array_index: None,
        value,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageStore);

    // Float coordinate for a D2 storage image.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.storage, 0);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2f));
    let value = f.add_expression(Expression::zero_value(it.t.vec4f));
    f.push_statement(Statement::ImageStore {
        image,
        coordinate: coord,
        array_index: None,
        value,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageStore);

    // Wrong value type (must be vec4 of the format's texel scalar).
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.storage, 0);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2i));
    let value = f.add_expression(Expression::zero_value(it.t.vec2f));
    f.push_statement(Statement::ImageStore {
        image,
        coordinate: coord,
        array_index: None,
        value,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageStore);

    // Arrayed storage image requires an array index.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.array_storage, 0);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2i));
    let value = f.add_expression(Expression::zero_value(it.t.vec4f));
    f.push_statement(Statement::ImageStore {
        image,
        coordinate: coord,
        array_index: None,
        value,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageStore);

    // Non-arrayed storage image rejects an array index.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let img = add_handle_global(&mut module, it.storage, 0);
    let mut f = Function::new(Some("f"));
    let image = f.add_expression(Expression::global_variable(img));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2i));
    let index = f.add_expression(Expression::u32(0));
    let value = f.add_expression(Expression::zero_value(it.t.vec4f));
    f.push_statement(Statement::ImageStore {
        image,
        coordinate: coord,
        array_index: Some(index),
        value,
    });
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidImageStore);
}

// ===========================================================================
// Valid advanced modules: atomics, storage images, sampled/depth images
// ===========================================================================

#[test]
fn valid_compute_atomics_storage_image_and_barriers_module() {
    // @group(0) @binding(0) var<storage, read_write> counter: atomic<u32>;
    // @group(0) @binding(1) var out_img: texture_storage_2d<rgba8unorm, read_write>;
    // var<workgroup> shared: array<atomic<u32>, 4>;
    // var<workgroup> wg_value: f32;
    // @compute @workgroup_size(8, 4, 1) fn main() { ... }
    let mut module = Module::new();
    let t = std_types(&mut module);
    let atomic_ty = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    let atomic_array = module.add_unnamed_type(TypeInner::Array {
        base: atomic_ty,
        size: ArraySize::Constant(4),
        stride: 4,
    });
    let pair = struct_type(
        &mut module,
        "CompareExchange",
        vec![
            member("old_value", t.u32, 0, 4, 4),
            member("exchanged", t.u32, 4, 4, 4),
        ],
        8,
    );
    let storage_image = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Storage {
            format: StorageFormat::Rgba8Unorm,
            access: StorageAccess::READ_WRITE,
        },
    });
    let counter = module.add_global_variable(
        GlobalVariable::new(
            Some("counter"),
            AddressSpace::Storage {
                access: StorageAccess::READ_WRITE_ATOMIC,
            },
            atomic_ty,
        )
        .with_binding(0, 0),
    );
    let out_img = module.add_global_variable(
        GlobalVariable::new(Some("out_img"), AddressSpace::Handle, storage_image).with_binding(0, 1),
    );
    let shared = module.add_global_variable(GlobalVariable::new(
        Some("shared"),
        AddressSpace::WorkGroup,
        atomic_array,
    ));
    let wg_value = module.add_global_variable(GlobalVariable::new(
        Some("wg_value"),
        AddressSpace::WorkGroup,
        t.f32,
    ));

    let mut f = Function::new(Some("main"));
    let counter_ptr = f.add_expression(Expression::global_variable(counter)); // 0
    let one = f.add_expression(Expression::u32(1)); // 1
    let add_result = f.add_expression(Expression::atomic_result(t.u32, false)); // 2
    let shared_ptr = f.add_expression(Expression::global_variable(shared)); // 3
    let shared_0 = f.add_expression(Expression::access_index(shared_ptr, 0)); // 4
    let one_again = f.add_expression(Expression::u32(1)); // 5
    let max_result = f.add_expression(Expression::atomic_result(t.u32, false)); // 6
    let image = f.add_expression(Expression::global_variable(out_img)); // 7
    let coord = f.add_expression(Expression::zero_value(t.vec2i)); // 8
    let color = f.add_expression(Expression::zero_value(t.vec4f)); // 9
    let shared_ptr_2 = f.add_expression(Expression::global_variable(shared)); // 10
    let shared_1 = f.add_expression(Expression::access_index(shared_ptr_2, 1)); // 11
    let seven = f.add_expression(Expression::u32(7)); // 12
    let exchange_result = f.add_expression(Expression::atomic_result(t.u32, false)); // 13
    let compare = f.add_expression(Expression::u32(2)); // 14
    let compare_result = f.add_expression(Expression::atomic_result(pair, true)); // 15
    let wg_ptr = f.add_expression(Expression::global_variable(wg_value)); // 16
    let wg_lit = f.add_expression(Expression::f32(1.5)); // 17
    let wg_result = f.add_expression(Expression::workgroup_uniform_load_result(t.f32)); // 18
    let loaded_atomic = f.add_expression(Expression::load(counter_ptr)); // 19

    f.push_statement(Statement::Atomic {
        pointer: counter_ptr,
        fun: AtomicFunction::Add,
        value: one,
        result: Some(add_result),
    });
    f.push_statement(Statement::Atomic {
        pointer: shared_0,
        fun: AtomicFunction::Max,
        value: one_again,
        result: Some(max_result),
    });
    f.push_statement(Statement::Atomic {
        pointer: counter_ptr,
        fun: AtomicFunction::Exchange {
            compare: Some(compare),
        },
        value: one,
        result: Some(compare_result),
    });
    f.push_statement(Statement::Atomic {
        pointer: shared_1,
        fun: AtomicFunction::Exchange { compare: None },
        value: seven,
        result: Some(exchange_result),
    });
    f.push_statement(Statement::ImageStore {
        image,
        coordinate: coord,
        array_index: None,
        value: color,
    });
    f.push_statement(Statement::store(wg_ptr, wg_lit));
    f.push_statement(Statement::WorkGroupUniformLoad {
        pointer: wg_ptr,
        result: wg_result,
    });
    f.push_statement(Statement::ControlBarrier(
        Barrier::WORK_GROUP.union(Barrier::STORAGE),
    ));
    f.push_statement(Statement::MemoryBarrier(Barrier::TEXTURE));
    module.add_entry_point(EntryPoint::new(
        "main",
        ShaderStage::Compute,
        [8, 4, 1],
        f,
    ));

    let info = validate(&module);
    let ep = info.entry_point(0).unwrap();
    assert_eq!(ep.function.stage_requirement, StageMask::COMPUTE);
    assert_eq!(
        ep.function.used_globals,
        vec![counter, shared, out_img, wg_value]
    );
    let expr = |index: u32| ep.function.expression_type(ExpressionHandle::new(index)).copied().unwrap();
    assert_eq!(
        expr(0),
        ResolvedType::pointer(
            ResolvedBase::Type(atomic_ty),
            AddressSpace::Storage {
                access: StorageAccess::READ_WRITE_ATOMIC
            }
        )
    );
    assert_eq!(expr(2), ResolvedType::value(ResolvedBase::Type(t.u32)));
    assert_eq!(
        expr(4),
        ResolvedType::pointer(ResolvedBase::Type(atomic_ty), AddressSpace::WorkGroup)
    );
    assert_eq!(expr(7), ResolvedType::value(ResolvedBase::Type(storage_image)));
    assert_eq!(expr(8), ResolvedType::value(ResolvedBase::Type(t.vec2i)));
    assert_eq!(expr(9), ResolvedType::value(ResolvedBase::Type(t.vec4f)));
    assert_eq!(expr(13), ResolvedType::value(ResolvedBase::Type(t.u32)));
    assert_eq!(expr(15), ResolvedType::value(ResolvedBase::Type(pair)));
    assert_eq!(expr(18), ResolvedType::value(ResolvedBase::Type(t.f32)));
    // Loading an atomic pointer yields the scalar value.
    assert_eq!(expr(19), ResolvedType::value(ResolvedBase::Scalar(Scalar::U32)));
    let _ = loaded_atomic;
}

#[test]
fn valid_sampled_and_depth_image_fragment_module() {
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let tex = add_handle_global(&mut module, it.sampled, 0);
    let smp = add_handle_global(&mut module, it.sampler, 1);
    let depth_tex = add_handle_global(&mut module, it.depth, 2);
    let cmp_smp = add_handle_global(&mut module, it.c_sampler, 3);

    let mut f = Function::new(Some("fs_main"));
    f.add_argument(
        FunctionArgument::new(Some("uv"), it.t.vec2f).with_binding(Binding::Location {
            location: 0,
            interpolation: Some(Interpolation::Perspective),
            sampling: Some(Sampling::Center),
            blend_src: None,
        }),
    );
    f.set_result(FunctionResult::new(it.t.vec4f).with_binding(Binding::location(0)));
    let uv = f.add_expression(Expression::function_argument(0)); // 0
    let image = f.add_expression(Expression::global_variable(tex)); // 1
    let sampler = f.add_expression(Expression::global_variable(smp)); // 2
    let sampled = f.add_expression(Expression::ImageSample {
        image,
        sampler,
        gather: None,
        coordinate: uv,
        array_index: None,
        offset: None,
        level: SampleLevel::Auto,
        depth_ref: None,
        clamp_to_edge: false,
    }); // 3 -> vec4<f32>
    let depth_image = f.add_expression(Expression::global_variable(depth_tex)); // 4
    let cmp_sampler = f.add_expression(Expression::global_variable(cmp_smp)); // 5
    let depth_ref = f.add_expression(Expression::f32(0.5)); // 6
    let compared = f.add_expression(Expression::ImageSample {
        image: depth_image,
        sampler: cmp_sampler,
        gather: None,
        coordinate: uv,
        array_index: None,
        offset: None,
        level: SampleLevel::Zero,
        depth_ref: Some(depth_ref),
        clamp_to_edge: false,
    }); // 7 -> f32
    let coord_i = f.add_expression(Expression::zero_value(it.t.vec2i)); // 8
    let level_zero = f.add_expression(Expression::u32(0)); // 9
    // Non-multisampled depth images are mipmapped, so textureLoad needs a
    // level.
    let depth_loaded = f.add_expression(Expression::ImageLoad {
        image: depth_image,
        coordinate: coord_i,
        array_index: None,
        sample: None,
        level: Some(level_zero),
    }); // 10 -> f32
    let _size = f.add_expression(Expression::image_query(image, ImageQuery::Size { level: None })); // 11 -> vec2<u32>
    let levels = f.add_expression(Expression::image_query(image, ImageQuery::NumLevels)); // 12 -> u32
    let gathered = f.add_expression(Expression::ImageSample {
        image,
        sampler,
        gather: Some(SwizzleComponent::X),
        coordinate: uv,
        array_index: None,
        offset: None,
        level: SampleLevel::Zero,
        depth_ref: None,
        clamp_to_edge: false,
    }); // 13 -> vec4<f32>
    let _depth_gathered = f.add_expression(Expression::ImageSample {
        image: depth_image,
        sampler: cmp_sampler,
        gather: Some(SwizzleComponent::X),
        coordinate: uv,
        array_index: None,
        offset: None,
        level: SampleLevel::Zero,
        depth_ref: Some(depth_ref),
        clamp_to_edge: false,
    }); // 14 -> vec4<f32>
    let sum = f.add_expression(Expression::binary(
        BinaryOperator::Add,
        sampled,
        gathered,
    )); // 15 -> vec4<f32>
    f.push_statement(Statement::return_value(sum));
    module.add_entry_point(EntryPoint::new(
        "fs_main",
        ShaderStage::Fragment,
        [0, 0, 0],
        f,
    ));

    let info = validate(&module);
    let ep = info.entry_point(0).unwrap();
    assert_eq!(ep.function.stage_requirement, StageMask::FRAGMENT);
    assert_eq!(
        ep.function.used_globals,
        vec![tex, smp, depth_tex, cmp_smp]
    );
    let expr = |index: u32| ep.function.expression_type(ExpressionHandle::new(index)).copied().unwrap();
    let vec4_f32 = ResolvedType::value(ResolvedBase::Vector {
        size: VectorSize::Quad,
        scalar: Scalar::F32,
    });
    assert_eq!(expr(3), vec4_f32);
    // Depth sampling and depth textureLoad return scalar f32.
    assert_eq!(expr(7), ResolvedType::value(ResolvedBase::Scalar(Scalar::F32)));
    assert_eq!(expr(10), ResolvedType::value(ResolvedBase::Scalar(Scalar::F32)));
    assert_eq!(
        expr(11),
        ResolvedType::value(ResolvedBase::Vector {
            size: VectorSize::Bi,
            scalar: Scalar::U32
        })
    );
    assert_eq!(expr(12), ResolvedType::value(ResolvedBase::Scalar(Scalar::U32)));
    assert_eq!(expr(13), vec4_f32);
    // Depth gather (textureGatherCompare) returns vec4<f32>.
    assert_eq!(expr(14), vec4_f32);
    assert_eq!(expr(15), vec4_f32);
    let _ = (levels, depth_loaded, compared);
}

// ===========================================================================
// Calls, result-expression pairing, recursion and stage rules
// ===========================================================================

fn add_value_callee(module: &mut Module, f32_ty: TypeHandle, name: &str) -> FunctionHandle {
    let mut f = Function::new(Some(name));
    f.add_argument(FunctionArgument::new(Some("x"), f32_ty));
    f.set_result(FunctionResult::new(f32_ty));
    let x = f.add_expression(Expression::function_argument(0));
    f.push_statement(Statement::return_value(x));
    module.add_function(f)
}

fn add_void_callee(module: &mut Module, name: &str) -> FunctionHandle {
    let mut f = Function::new(Some(name));
    f.push_statement(Statement::return_void());
    module.add_function(f)
}

#[test]
fn call_argument_and_result_rules() {
    // Argument count mismatch.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let callee = add_value_callee(&mut module, t.f32, "callee");
    let mut caller = Function::new(Some("caller"));
    let _one = caller.add_expression(Expression::f32(1.0));
    caller.push_statement(Statement::call(callee, Vec::new(), None));
    module.add_function(caller);
    let error = expect_error(&module, ValidationErrorKind::CallArgumentCount);
    assert_eq!(error.context.function_handle, Some(1));
    assert_eq!(error.context.statement_path, vec![0]);

    // Argument type mismatch.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let callee = add_value_callee(&mut module, t.f32, "callee");
    let mut caller = Function::new(Some("caller"));
    let wrong = caller.add_expression(Expression::u32(1));
    let result = caller.add_expression(Expression::call_result(callee));
    caller.push_statement(Statement::call(callee, vec![wrong], Some(result)));
    module.add_function(caller);
    let error = expect_error(&module, ValidationErrorKind::CallArgumentTypeMismatch);
    assert_eq!(error.context.expression_handle, Some(0));

    // Value-returning call without a result handle.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let callee = add_value_callee(&mut module, t.f32, "callee");
    let mut caller = Function::new(Some("caller"));
    let one = caller.add_expression(Expression::f32(1.0));
    caller.push_statement(Statement::call(callee, vec![one], None));
    module.add_function(caller);
    expect_error(&module, ValidationErrorKind::CallResultMismatch);

    // Void callee with a result handle.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let callee = add_void_callee(&mut module, "noop");
    let mut caller = Function::new(Some("caller"));
    let one = caller.add_expression(Expression::f32(1.0));
    caller.push_statement(Statement::call(callee, Vec::new(), Some(one)));
    module.add_function(caller);
    let error = expect_error(&module, ValidationErrorKind::CallResultMismatch);
    assert_eq!(error.context.expression_handle, Some(0));

    // The result expression must be a CallResult for the callee.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let callee = add_value_callee(&mut module, t.f32, "callee");
    let mut caller = Function::new(Some("caller"));
    let one = caller.add_expression(Expression::f32(1.0));
    let result = caller.add_expression(Expression::f32(0.0));
    caller.push_statement(Statement::call(callee, vec![one], Some(result)));
    module.add_function(caller);
    let error = expect_error(&module, ValidationErrorKind::CallResultMismatch);
    assert_eq!(error.context.expression_handle, Some(1));

    // CallResult for a different callee.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let callee = add_value_callee(&mut module, t.f32, "callee");
    let other = add_value_callee(&mut module, t.f32, "other");
    let mut caller = Function::new(Some("caller"));
    let one = caller.add_expression(Expression::f32(1.0));
    let result = caller.add_expression(Expression::call_result(other));
    caller.push_statement(Statement::call(callee, vec![one], Some(result)));
    module.add_function(caller);
    let error = expect_error(&module, ValidationErrorKind::CallResultMismatch);
    assert_eq!(error.context.expression_handle, Some(1));

    // Callee handle out of range.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut caller = Function::new(Some("caller"));
    caller.push_statement(Statement::call(FunctionHandle::new(9), Vec::new(), None));
    module.add_function(caller);
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.statement_path, vec![0]);

    // CallResult expression for a void function.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let callee = add_void_callee(&mut module, "noop");
    let mut caller = Function::new(Some("caller"));
    caller.add_expression(Expression::call_result(callee));
    module.add_function(caller);
    let error = expect_error(&module, ValidationErrorKind::InvalidCallResult);
    assert_eq!(error.context.function_handle, Some(1));
    assert_eq!(error.context.expression_handle, Some(0));

    // Unused CallResult expression.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let callee = add_value_callee(&mut module, t.f32, "callee");
    let mut caller = Function::new(Some("caller"));
    caller.add_expression(Expression::call_result(callee));
    module.add_function(caller);
    let error = expect_error(&module, ValidationErrorKind::ResultExpressionUnused);
    assert_eq!(error.context.function_handle, Some(1));
    assert_eq!(error.context.expression_handle, Some(0));

    // A result expression can only be used by one statement.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let callee = add_value_callee(&mut module, t.f32, "callee");
    let mut caller = Function::new(Some("caller"));
    let one = caller.add_expression(Expression::f32(1.0));
    let result = caller.add_expression(Expression::call_result(callee));
    caller.push_statement(Statement::call(callee, vec![one], Some(result)));
    caller.push_statement(Statement::call(callee, vec![one], Some(result)));
    module.add_function(caller);
    let error = expect_error(&module, ValidationErrorKind::ResultExpressionMultipleUses);
    assert_eq!(error.context.function_handle, Some(1));
    assert_eq!(error.context.expression_handle, Some(1));
    assert_eq!(error.context.statement_path, vec![1]);
}

#[test]
fn call_pointer_argument_rules() {
    // naga parity: pointer parameters are limited to function/private space.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let ptr_storage = module.add_unnamed_type(TypeInner::Pointer {
        base: f32_ty,
        space: AddressSpace::Storage { access: StorageAccess::READ_WRITE },
    });
    let mut callee = Function::new(Some("bump"));
    callee.add_argument(FunctionArgument::new(Some("p"), ptr_storage));
    module.add_function(callee);
    let error = expect_error(&module, ValidationErrorKind::ArgumentPointerSpace);
    assert_eq!(error.context.function_handle, Some(0));
    assert_eq!(error.context.argument_index, Some(0));

    // A private pointer argument matches a pointer to a private global.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let ptr_private = module.add_unnamed_type(TypeInner::Pointer {
        base: f32_ty,
        space: AddressSpace::Private,
    });
    module.add_global_variable(GlobalVariable::new(Some("p"), AddressSpace::Private, f32_ty));
    let mut callee = Function::new(Some("touch"));
    callee.add_argument(FunctionArgument::new(Some("p"), ptr_private));
    let p = callee.add_expression(Expression::function_argument(0));
    let one = callee.add_expression(Expression::f32(1.0));
    callee.push_statement(Statement::store(p, one));
    module.add_function(callee);
    let mut caller = Function::new(Some("caller"));
    let ptr = caller.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    caller.push_statement(Statement::call(FunctionHandle::new(0), vec![ptr], None));
    module.add_function(caller);
    let info = validate(&module);
    assert_eq!(
        info.functions[1].called_functions,
        vec![FunctionHandle::new(0)]
    );

    // A private pointer cannot be passed where a function pointer is expected.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    let ptr_function = module.add_unnamed_type(TypeInner::Pointer {
        base: f32_ty,
        space: AddressSpace::Function,
    });
    module.add_global_variable(GlobalVariable::new(Some("p"), AddressSpace::Private, f32_ty));
    let mut callee = Function::new(Some("touch"));
    callee.add_argument(FunctionArgument::new(Some("p"), ptr_function));
    module.add_function(callee);
    let mut caller = Function::new(Some("caller"));
    let ptr = caller.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    caller.push_statement(Statement::call(FunctionHandle::new(0), vec![ptr], None));
    module.add_function(caller);
    let error = expect_error(&module, ValidationErrorKind::CallArgumentTypeMismatch);
    assert_eq!(error.context.function_handle, Some(1));
    assert_eq!(error.context.expression_handle, Some(0));
}

#[test]
fn recursion_is_rejected_after_body_validation() {
    // Direct self-recursion.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("rec"));
    f.push_statement(Statement::call(FunctionHandle::new(0), Vec::new(), None));
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::RecursiveCall);
    assert_eq!(error.context.function_handle, Some(0));

    // Mutual recursion: f0 -> f1 -> f0.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f0 = Function::new(Some("a"));
    f0.push_statement(Statement::call(FunctionHandle::new(1), Vec::new(), None));
    module.add_function(f0);
    let mut f1 = Function::new(Some("b"));
    f1.push_statement(Statement::call(FunctionHandle::new(0), Vec::new(), None));
    module.add_function(f1);
    let error = expect_error(&module, ValidationErrorKind::RecursiveCall);
    assert_eq!(error.context.function_handle, Some(0));

    // Body errors are reported before the call-graph cycle check.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("rec"));
    let cond = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::if_else(cond, Block::new(), Block::new()));
    f.push_statement(Statement::call(FunctionHandle::new(0), Vec::new(), None));
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidIfCondition);
    assert_eq!(error.context.function_handle, Some(0));
    let _ = t;
}

#[test]
fn stage_restriction_rules() {
    // kill in a compute entry point.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    f.push_statement(Statement::Kill);
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    let error = expect_error(&module, ValidationErrorKind::ForbiddenStageOperation);
    assert_eq!(error.context.entry_point, Some(0));
    assert_eq!(error.context.entry_point_name.as_deref(), Some("main"));

    // kill in a fragment entry point is valid.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    f.push_statement(Statement::Kill);
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Fragment, [0, 0, 0], f));
    let info = validate(&module);
    assert_eq!(info.entry_point(0).unwrap().function.stage_requirement, StageMask::FRAGMENT);

    // kill in a helper called by a compute entry point is forbidden.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut helper = Function::new(Some("die"));
    helper.push_statement(Statement::Kill);
    module.add_function(helper);
    let mut main = Function::new(Some("main"));
    main.push_statement(Statement::call(FunctionHandle::new(0), Vec::new(), None));
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], main));
    let error = expect_error(&module, ValidationErrorKind::ForbiddenStageOperation);
    assert_eq!(error.context.entry_point, Some(0));

    // A kill-containing helper that no entry point uses is fine; its stage
    // requirement is FRAGMENT.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut helper = Function::new(Some("die"));
    helper.push_statement(Statement::Kill);
    module.add_function(helper);
    add_noop_compute(&mut module, "main");
    let info = validate(&module);
    assert_eq!(info.functions[0].stage_requirement, StageMask::FRAGMENT);
    assert_eq!(info.entry_point(0).unwrap().function.stage_requirement, StageMask::ALL);

    // Derivatives require the fragment stage.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    let x = f.add_expression(Expression::f32(1.0));
    let _d = f.add_expression(Expression::derivative(
        DerivativeAxis::X,
        DerivativeControl::None,
        x,
    ));
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    expect_error(&module, ValidationErrorKind::ForbiddenStageOperation);

    // A valid fragment derivative.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    let x = f.add_expression(Expression::f32(1.0));
    let _d = f.add_expression(Expression::derivative(
        DerivativeAxis::X,
        DerivativeControl::None,
        x,
    ));
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Fragment, [0, 0, 0], f));
    validate(&module);

    // A derivative of an integer is a typing error, independent of stage.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let x = f.add_expression(Expression::i32(1));
    f.add_expression(Expression::derivative(
        DerivativeAxis::X,
        DerivativeControl::None,
        x,
    ));
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidDerivativeOperand);
    assert_eq!(error.context.expression_handle, Some(1));
    let _ = t;

    // Implicit-LOD sampling (Auto) requires the fragment stage.
    let mut module = Module::new();
    let it = image_test_types(&mut module);
    let tex = add_handle_global(&mut module, it.sampled, 0);
    let smp = add_handle_global(&mut module, it.sampler, 1);
    let mut f = Function::new(Some("main"));
    let image = f.add_expression(Expression::global_variable(tex));
    let sampler = f.add_expression(Expression::global_variable(smp));
    let coord = f.add_expression(Expression::zero_value(it.t.vec2f));
    let _sample = f.add_expression(Expression::ImageSample {
        image,
        sampler,
        gather: None,
        coordinate: coord,
        array_index: None,
        offset: None,
        level: SampleLevel::Auto,
        depth_ref: None,
        clamp_to_edge: false,
    });
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    expect_error(&module, ValidationErrorKind::ForbiddenStageOperation);

    // Barriers and workgroupUniformLoad require the compute stage.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    f.push_statement(Statement::ControlBarrier(Barrier::WORK_GROUP));
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Fragment, [0, 0, 0], f));
    expect_error(&module, ValidationErrorKind::ForbiddenStageOperation);

    let mut module = Module::new();
    let t = std_types(&mut module);
    module.add_global_variable(GlobalVariable::new(Some("w"), AddressSpace::WorkGroup, t.f32));
    let mut f = Function::new(Some("main"));
    let wg = f.add_expression(Expression::global_variable(GlobalVariableHandle::new(0)));
    let result = f.add_expression(Expression::workgroup_uniform_load_result(t.f32));
    f.push_statement(Statement::WorkGroupUniformLoad {
        pointer: wg,
        result,
    });
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Fragment, [0, 0, 0], f));
    expect_error(&module, ValidationErrorKind::ForbiddenStageOperation);

    // STAGE_RULES disabled: a kill in a compute entry point is accepted.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    f.push_statement(Statement::Kill);
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    let relaxed = ValidationOptions {
        flags: ValidationFlags(ValidationFlags::ALL.0 & !ValidationFlags::STAGE_RULES.0),
        ..ValidationOptions::default()
    };
    validate_with(&module, &relaxed).unwrap();
}

// ===========================================================================
// Entry points: names, workgroup sizes, IO bindings and resources
// ===========================================================================

#[test]
fn entry_point_name_and_workgroup_rules() {
    // Empty name.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let f = Function::new(Some("main"));
    module.add_entry_point(EntryPoint::new("", ShaderStage::Compute, [1, 1, 1], f));
    let error = expect_error(&module, ValidationErrorKind::InvalidEntryPointName);
    assert_eq!(error.context.entry_point, Some(0));

    // Duplicate (name, stage).
    let mut module = Module::new();
    let _t = std_types(&mut module);
    add_noop_compute(&mut module, "main");
    add_noop_compute(&mut module, "main");
    let error = expect_error(&module, ValidationErrorKind::EntryPointConflict);
    assert_eq!(error.context.entry_point, Some(1));
    assert_eq!(error.context.entry_point_name.as_deref(), Some("main"));

    // Same name in different stages is allowed.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    add_noop_compute(&mut module, "main");
    add_noop_fragment(&mut module, "main");
    let info = validate(&module);
    assert_eq!(info.entry_points.len(), 2);
    assert_eq!(info.find_entry_point("main", ShaderStage::Compute).unwrap().stage, ShaderStage::Compute);
    assert_eq!(info.find_entry_point("main", ShaderStage::Fragment).unwrap().stage, ShaderStage::Fragment);

    // Entry point function name collision with a helper function.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    add_void_callee(&mut module, "main");
    let mut f = Function::new(Some("main"));
    f.push_statement(Statement::return_void());
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    let error = expect_error(&module, ValidationErrorKind::EntryPointFunctionInFunctions);
    assert_eq!(error.context.entry_point, Some(0));

    // An unnamed entry function is fine.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(None);
    f.push_statement(Statement::return_void());
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    validate(&module);

    // Non-compute entry points must use workgroup_size [0, 0, 0].
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("vs"));
    f.push_statement(Statement::return_void());
    module.add_entry_point(EntryPoint::new("vs", ShaderStage::Vertex, [1, 1, 1], f));
    let error = expect_error(&module, ValidationErrorKind::UnexpectedWorkgroupSize);
    assert_eq!(error.context.entry_point, Some(0));

    // Non-compute entry points must not have workgroup_size_overrides.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let f = Function::new(Some("fs"));
    module.add_entry_point(
        EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f)
            .with_workgroup_size_overrides([None, None, None]),
    );
    expect_error(&module, ValidationErrorKind::UnexpectedWorkgroupSize);

    // Compute: zero dimension without an override.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    f.push_statement(Statement::return_void());
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [0, 1, 1], f));
    expect_error(&module, ValidationErrorKind::WorkgroupSizeOutOfRange);

    // Per-dimension limit.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    f.push_statement(Statement::return_void());
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [16, 1, 1], f));
    let small_dims = options().with_max_workgroup_size(8);
    expect_error_with(&module, &small_dims, ValidationErrorKind::WorkgroupSizeOutOfRange);

    // Product limit.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    f.push_statement(Statement::return_void());
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [4, 4, 1], f));
    let small_product = options().with_max_workgroup_invocations(10);
    let error = expect_error_with(&module, &small_product, ValidationErrorKind::WorkgroupSizeOutOfRange);
    assert_eq!(error.context.entry_point, Some(0));

    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    f.push_statement(Statement::return_void());
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [2, 4, 1], f));
    validate_with(&module, &options().with_max_workgroup_invocations(10)).unwrap();

    // workgroup_size_overrides must be override expressions of i32/u32 type.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let literal = module.add_global_expression(Expression::u32(8)); // 0: const, not override
    let mut f = Function::new(Some("main"));
    f.push_statement(Statement::return_void());
    module.add_entry_point(
        EntryPoint::new("main", ShaderStage::Compute, [8, 1, 1], f)
            .with_workgroup_size_overrides([Some(literal), None, None]),
    );
    let error = expect_error(&module, ValidationErrorKind::InvalidWorkgroupSizeOverride);
    assert_eq!(error.context.expression_handle, Some(0));
    assert_eq!(error.context.entry_point, Some(0));

    let mut module = Module::new();
    let t = std_types(&mut module);
    let init = module.add_global_expression(Expression::f32(2.0));
    let over = module.add_override(Override::new(Some("W"), t.f32, Some(init)));
    let expr = module.add_global_expression(Expression::override_value(over));
    let mut f = Function::new(Some("main"));
    f.push_statement(Statement::return_void());
    module.add_entry_point(
        EntryPoint::new("main", ShaderStage::Compute, [8, 1, 1], f)
            .with_workgroup_size_overrides([Some(expr), None, None]),
    );
    expect_error(&module, ValidationErrorKind::InvalidWorkgroupSizeOverride);

    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    f.push_statement(Statement::return_void());
    module.add_entry_point(
        EntryPoint::new("main", ShaderStage::Compute, [8, 1, 1], f)
            .with_workgroup_size_overrides([Some(ExpressionHandle::new(9)), None, None]),
    );
    let error = expect_error(&module, ValidationErrorKind::InvalidHandle);
    assert_eq!(error.context.expression_handle, Some(9));

    // An arithmetic override expression is accepted.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let init = module.add_global_expression(Expression::u32(4)); // 0
    let over = module.add_override(Override::new(Some("N"), t.u32, Some(init)));
    let n_ref = module.add_global_expression(Expression::override_value(over)); // 1
    let sum = module.add_global_expression(Expression::binary(
        BinaryOperator::Add,
        n_ref,
        n_ref,
    )); // 2
    let mut f = Function::new(Some("main"));
    f.push_statement(Statement::return_void());
    module.add_entry_point(
        EntryPoint::new("main", ShaderStage::Compute, [4, 1, 1], f)
            .with_workgroup_size_overrides([Some(sum), None, None]),
    );
    let info = validate(&module);
    assert_eq!(
        info.entry_point(0).unwrap().workgroup_size_overrides,
        Some([Some(sum), None, None])
    );
    assert_eq!(info.global_expression_kinds[2], ExpressionKind::Override);
}

#[test]
fn entry_point_io_binding_rules() {
    // Argument without a binding (and not a struct).
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("fs"));
    f.add_argument(FunctionArgument::new(Some("x"), t.f32));
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    let error = expect_error(&module, ValidationErrorKind::MissingBinding);
    assert_eq!(error.context.entry_point, Some(0));
    assert_eq!(error.context.argument_index, Some(0));

    // Struct argument with a member missing its binding.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let s = struct_type(&mut module, "In", vec![member("uv", t.vec2f, 0, 8, 8)], 8);
    let mut f = Function::new(Some("fs"));
    f.add_argument(FunctionArgument::new(Some("input"), s));
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    let error = expect_error(&module, ValidationErrorKind::StructMemberMissingBinding);
    assert_eq!(error.context.argument_index, Some(0));
    assert_eq!(error.context.member_index, Some(0));

    // A struct cannot carry a direct @location binding.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let s = struct_type(&mut module, "In", vec![member("uv", t.vec2f, 0, 8, 8)], 8);
    let mut f = Function::new(Some("fs"));
    f.add_argument(FunctionArgument::new(Some("input"), s).with_binding(Binding::location(0)));
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    let error = expect_error(&module, ValidationErrorKind::NotIOShareableType);
    assert_eq!(error.context.argument_index, Some(0));
    assert_eq!(error.context.type_handle, Some(s.raw()));

    // A bound struct member must itself have an IO-shareable type.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let vec2_bool = module.add_unnamed_type(TypeInner::Vector {
        size: VectorSize::Bi,
        scalar: Scalar::BOOL,
    });
    let bad = struct_type(
        &mut module,
        "In",
        vec![StructMember {
            name: Some("flags".to_string()),
            ty: vec2_bool,
            binding: Some(Binding::location(0)),
            offset: 0,
            align: 8,
            size: 8,
        }],
        8,
    );
    let mut f = Function::new(Some("fs"));
    f.add_argument(FunctionArgument::new(Some("input"), bad));
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    let error = expect_error(&module, ValidationErrorKind::NotIOShareableType);
    assert_eq!(error.context.member_index, Some(0));

    // Built-ins: wrong stage, wrong type and duplicates.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    f.add_argument(
        FunctionArgument::new(Some("ff"), t.bool_)
            .with_binding(Binding::built_in(BuiltIn::FrontFacing)),
    );
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    let error = expect_error(&module, ValidationErrorKind::InvalidBuiltInStage);
    assert_eq!(error.context.entry_point, Some(0));

    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("fs"));
    f.add_argument(
        FunctionArgument::new(Some("ff"), t.u32)
            .with_binding(Binding::built_in(BuiltIn::FrontFacing)),
    );
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    expect_error(&module, ValidationErrorKind::InvalidBuiltInType);

    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("fs"));
    f.add_argument(
        FunctionArgument::new(Some("a"), t.bool_)
            .with_binding(Binding::built_in(BuiltIn::FrontFacing)),
    );
    f.add_argument(
        FunctionArgument::new(Some("b"), t.bool_)
            .with_binding(Binding::built_in(BuiltIn::FrontFacing)),
    );
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    let error = expect_error(&module, ValidationErrorKind::DuplicateBuiltIn);
    assert_eq!(error.context.argument_index, Some(1));

    // Duplicate locations in the same direction.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("fs"));
    let interp = Binding::Location {
        location: 0,
        interpolation: Some(Interpolation::Perspective),
        sampling: None,
        blend_src: None,
    };
    f.add_argument(FunctionArgument::new(Some("a"), t.vec2f).with_binding(interp.clone()));
    f.add_argument(FunctionArgument::new(Some("b"), t.vec2f).with_binding(interp));
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    let error = expect_error(&module, ValidationErrorKind::BindingCollision);
    assert_eq!(error.context.argument_index, Some(1));
    assert_eq!(error.context.entry_point, Some(0));

    // The same location may be used once as an input and once as an output.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("fs"));
    f.add_argument(
        FunctionArgument::new(Some("uv"), t.vec2f).with_binding(Binding::Location {
            location: 0,
            interpolation: Some(Interpolation::Perspective),
            sampling: None,
            blend_src: None,
        }),
    );
    f.set_result(FunctionResult::new(t.vec4f).with_binding(Binding::location(0)));
    let _uv = f.add_expression(Expression::function_argument(0));
    let color = f.add_expression(Expression::zero_value(t.vec4f));
    f.push_statement(Statement::return_value(color));
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    let info = validate(&module);
    let ep = info.entry_point(0).unwrap();
    assert_eq!(ep.input_locations, vec![0]);
    assert_eq!(ep.output_locations, vec![0]);

    // Integer locations on fragment inputs need explicit flat interpolation.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("fs"));
    f.add_argument(
        FunctionArgument::new(Some("id"), t.u32).with_binding(Binding::location(0)),
    );
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    let error = expect_error(&module, ValidationErrorKind::InvalidInterpolation);
    assert_eq!(error.context.argument_index, Some(0));

    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("fs"));
    f.add_argument(FunctionArgument::new(Some("id"), t.u32).with_binding(Binding::Location {
        location: 0,
        interpolation: Some(Interpolation::Flat),
        sampling: None,
        blend_src: None,
    }));
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    validate(&module);

    // Sampling requires an interpolation qualifier, and the combination must
    // be valid.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("fs"));
    f.add_argument(
        FunctionArgument::new(Some("uv"), t.vec2f).with_binding(Binding::Location {
            location: 0,
            interpolation: None,
            sampling: Some(Sampling::Center),
            blend_src: None,
        }),
    );
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    expect_error(&module, ValidationErrorKind::InvalidInterpolation);

    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("fs"));
    f.add_argument(
        FunctionArgument::new(Some("uv"), t.vec2f).with_binding(Binding::Location {
            location: 0,
            interpolation: Some(Interpolation::Flat),
            sampling: Some(Sampling::Center),
            blend_src: None,
        }),
    );
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    expect_error(&module, ValidationErrorKind::InvalidInterpolation);

    // Sampling::Sample requires MULTISAMPLED_SHADING.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("fs"));
    f.add_argument(
        FunctionArgument::new(Some("uv"), t.vec2f).with_binding(Binding::Location {
            location: 0,
            interpolation: Some(Interpolation::Perspective),
            sampling: Some(Sampling::Sample),
            blend_src: None,
        }),
    );
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);

    // Compute entry points cannot have location bindings.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    f.add_argument(FunctionArgument::new(Some("x"), t.vec2f).with_binding(Binding::location(0)));
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    let error = expect_error(&module, ValidationErrorKind::InvalidBindingForStage);
    assert_eq!(error.context.argument_index, Some(0));

    // Compute entry points cannot return a value.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    f.set_result(FunctionResult::new(t.f32));
    let one = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::return_value(one));
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    let error = expect_error(&module, ValidationErrorKind::UnexpectedComputeShaderResult);
    assert_eq!(error.context.entry_point, Some(0));

    // Vertex entry points must return @builtin(position).
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let f = Function::new(Some("vs"));
    module.add_entry_point(EntryPoint::new("vs", ShaderStage::Vertex, [0, 0, 0], f));
    let error = expect_error(&module, ValidationErrorKind::MissingVertexOutputPosition);
    assert_eq!(error.context.entry_point, Some(0));

    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("vs"));
    f.set_result(FunctionResult::new(t.vec4f).with_binding(Binding::location(0)));
    let color = f.add_expression(Expression::zero_value(t.vec4f));
    f.push_statement(Statement::return_value(color));
    module.add_entry_point(EntryPoint::new("vs", ShaderStage::Vertex, [0, 0, 0], f));
    expect_error(&module, ValidationErrorKind::MissingVertexOutputPosition);

    let mut module = Module::new();
    let t = std_types(&mut module);
    let out = struct_type(
        &mut module,
        "Out",
        vec![StructMember {
            name: Some("color".to_string()),
            ty: t.vec4f,
            binding: Some(Binding::location(0)),
            offset: 0,
            align: 16,
            size: 16,
        }],
        16,
    );
    let mut f = Function::new(Some("vs"));
    f.set_result(FunctionResult::new(out));
    let color = f.add_expression(Expression::zero_value(t.vec4f));
    let value = f.add_expression(Expression::compose(out, vec![color]));
    f.push_statement(Statement::return_value(value));
    module.add_entry_point(EntryPoint::new("vs", ShaderStage::Vertex, [0, 0, 0], f));
    expect_error(&module, ValidationErrorKind::MissingVertexOutputPosition);
}

#[test]
fn blend_src_rules() {
    let out_struct = |module: &mut Module, t: &StdTypes| -> TypeHandle {
        struct_type(
            module,
            "BlendOut",
            vec![
                StructMember {
                    name: Some("a".to_string()),
                    ty: t.vec4f,
                    binding: Some(Binding::Location {
                        location: 0,
                        interpolation: None,
                        sampling: None,
                        blend_src: Some(0),
                    }),
                    offset: 0,
                    align: 16,
                    size: 16,
                },
                StructMember {
                    name: Some("b".to_string()),
                    ty: t.vec4f,
                    binding: Some(Binding::Location {
                        location: 0,
                        interpolation: None,
                        sampling: None,
                        blend_src: Some(1),
                    }),
                    offset: 16,
                    align: 16,
                    size: 16,
                },
            ],
            32,
        )
    };

    // Valid dual-source blending output struct (two members share location 0
    // via @blend_src 0/1).
    let mut module = Module::new();
    let t = std_types(&mut module);
    let out = out_struct(&mut module, &t);
    let mut f = Function::new(Some("fs"));
    f.set_result(FunctionResult::new(out));
    let zero = f.add_expression(Expression::zero_value(t.vec4f));
    let value = f.add_expression(Expression::compose(out, vec![zero, zero]));
    f.push_statement(Statement::return_value(value));
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    let info = validate(&module);
    let ep = info.entry_point(0).unwrap();
    assert_eq!(ep.output_locations, vec![0]);
    assert!(ep.output_builtins.is_empty());

    // @blend_src requires DUAL_SOURCE_BLENDING.
    expect_error_with(&module, &ValidationOptions::wgsl_core(), ValidationErrorKind::MissingCapability);

    // @blend_src directly on a result is invalid (only struct members).
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("fs"));
    f.set_result(FunctionResult::new(t.vec4f).with_binding(Binding::Location {
        location: 0,
        interpolation: None,
        sampling: None,
        blend_src: Some(0),
    }));
    let zero = f.add_expression(Expression::zero_value(t.vec4f));
    f.push_statement(Statement::return_value(zero));
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    expect_error(&module, ValidationErrorKind::InvalidBlendSrc);

    // Wrong location or index.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let out = struct_type(
        &mut module,
        "Out",
        vec![StructMember {
            name: Some("a".to_string()),
            ty: t.vec4f,
            binding: Some(Binding::Location {
                location: 1,
                interpolation: None,
                sampling: None,
                blend_src: Some(0),
            }),
            offset: 0,
            align: 16,
            size: 16,
        }],
        16,
    );
    let mut f = Function::new(Some("fs"));
    f.set_result(FunctionResult::new(out));
    let zero = f.add_expression(Expression::zero_value(t.vec4f));
    let value = f.add_expression(Expression::compose(out, vec![zero]));
    f.push_statement(Statement::return_value(value));
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    expect_error(&module, ValidationErrorKind::InvalidBlendSrc);

    let mut module = Module::new();
    let t = std_types(&mut module);
    let out = struct_type(
        &mut module,
        "Out",
        vec![StructMember {
            name: Some("a".to_string()),
            ty: t.vec4f,
            binding: Some(Binding::Location {
                location: 0,
                interpolation: None,
                sampling: None,
                blend_src: Some(2),
            }),
            offset: 0,
            align: 16,
            size: 16,
        }],
        16,
    );
    let mut f = Function::new(Some("fs"));
    f.set_result(FunctionResult::new(out));
    let zero = f.add_expression(Expression::zero_value(t.vec4f));
    let value = f.add_expression(Expression::compose(out, vec![zero]));
    f.push_statement(Statement::return_value(value));
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    expect_error(&module, ValidationErrorKind::InvalidBlendSrc);
}

#[test]
fn entry_point_resource_binding_collisions() {
    // Two used globals sharing the same @group/@binding.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let u1 = module.add_global_variable(
        GlobalVariable::new(Some("u1"), AddressSpace::Uniform, t.f32).with_binding(0, 0),
    );
    let u2 = module.add_global_variable(
        GlobalVariable::new(Some("u2"), AddressSpace::Uniform, t.f32).with_binding(0, 0),
    );
    let mut f = Function::new(Some("main"));
    let _a = f.add_expression(Expression::global_variable(u1));
    let _b = f.add_expression(Expression::global_variable(u2));
    f.push_statement(Statement::return_void());
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    let error = expect_error(&module, ValidationErrorKind::EntryPointBindingCollision);
    assert_eq!(error.context.entry_point, Some(0));

    // The collision also applies to globals used transitively through a call.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let u1 = module.add_global_variable(
        GlobalVariable::new(Some("u1"), AddressSpace::Uniform, t.f32).with_binding(0, 0),
    );
    let u2 = module.add_global_variable(
        GlobalVariable::new(Some("u2"), AddressSpace::Uniform, t.f32).with_binding(0, 0),
    );
    let mut helper = Function::new(Some("helper"));
    let _g = helper.add_expression(Expression::global_variable(u2));
    helper.push_statement(Statement::return_void());
    module.add_function(helper);
    let mut f = Function::new(Some("main"));
    let _g = f.add_expression(Expression::global_variable(u1));
    f.push_statement(Statement::call(FunctionHandle::new(0), Vec::new(), None));
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    let error = expect_error(&module, ValidationErrorKind::EntryPointBindingCollision);
    assert_eq!(error.context.entry_point, Some(0));

    // Unused duplicate bindings do not collide, and distinct bindings are fine.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let u1 = module.add_global_variable(
        GlobalVariable::new(Some("u1"), AddressSpace::Uniform, t.f32).with_binding(0, 0),
    );
    let u2 = module.add_global_variable(
        GlobalVariable::new(Some("u2"), AddressSpace::Uniform, t.f32).with_binding(0, 0),
    );
    let _ = u2;
    let mut f = Function::new(Some("main"));
    let _g = f.add_expression(Expression::global_variable(u1));
    f.push_statement(Statement::return_void());
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    validate(&module);

    let mut module = Module::new();
    let t = std_types(&mut module);
    let u1 = module.add_global_variable(
        GlobalVariable::new(Some("u1"), AddressSpace::Uniform, t.f32).with_binding(0, 0),
    );
    let u2 = module.add_global_variable(
        GlobalVariable::new(Some("u2"), AddressSpace::Uniform, t.f32).with_binding(0, 1),
    );
    let mut f = Function::new(Some("main"));
    let _a = f.add_expression(Expression::global_variable(u1));
    let _b = f.add_expression(Expression::global_variable(u2));
    f.push_statement(Statement::return_void());
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    validate(&module);
}

// ===========================================================================
// ValidationFlags gating
// ===========================================================================

fn without(flag: ValidationFlags) -> ValidationOptions {
    ValidationOptions {
        flags: ValidationFlags(ValidationFlags::ALL.0 & !flag.0),
        ..ValidationOptions::default()
    }
}

#[test]
fn validation_flags_gate_optional_rule_groups() {
    // BINDINGS: global resource bindings and entry-point IO bindings are
    // skipped when the flag is off.
    let mut module = Module::new();
    let t = std_types(&mut module);
    module.add_global_variable(GlobalVariable::new(Some("u"), AddressSpace::Uniform, t.f32));
    let mut f = Function::new(Some("fs"));
    f.add_argument(FunctionArgument::new(Some("x"), t.f32));
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    let error = expect_error(&module, ValidationErrorKind::GlobalVariableBindingMissing);
    assert_eq!(error.context.global_variable_handle, Some(0));
    validate_with(&module, &without(ValidationFlags::BINDINGS)).unwrap();

    // BINDINGS off also skips the entry-point IO checks (missing binding,
    // location collisions, ...).
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("fs"));
    let interp = Binding::Location {
        location: 0,
        interpolation: Some(Interpolation::Perspective),
        sampling: None,
        blend_src: None,
    };
    f.add_argument(FunctionArgument::new(Some("a"), t.vec2f).with_binding(interp.clone()));
    f.add_argument(FunctionArgument::new(Some("b"), t.vec2f).with_binding(interp));
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    expect_error(&module, ValidationErrorKind::BindingCollision);
    validate_with(&module, &without(ValidationFlags::BINDINGS)).unwrap();

    // CONSTANTS: a runtime local-variable initializer is accepted when the
    // flag is off.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let x = f.add_local_variable(LocalVariable::new(Some("x"), t.f32));
    let x_ptr = f.add_expression(Expression::local_variable(x)); // 0
    let loaded = f.add_expression(Expression::load(x_ptr)); // 1
    f.add_local_variable(LocalVariable::new(Some("y"), t.f32).with_init(loaded));
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::LocalInitializerNotConst);
    validate_with(&module, &without(ValidationFlags::CONSTANTS)).unwrap();

    // CONSTANTS also gates initializer cycle detection.
    let mut module = Module::new();
    let f32_ty = scalar(&mut module, Scalar::F32);
    module.add_global_expression(Expression::constant(ConstantHandle::new(0)));
    module.add_constant(Constant::new(Some("A"), f32_ty, ExpressionHandle::new(0)));
    expect_error(&module, ValidationErrorKind::CyclicInitializer);
    validate_with(&module, &without(ValidationFlags::CONSTANTS)).unwrap();

    // BLOCKS: statement validation (and result-expression pairing) is skipped.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let cond = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::if_else(cond, Block::new(), Block::new()));
    module.add_function(f);
    expect_error(&module, ValidationErrorKind::InvalidIfCondition);
    validate_with(&module, &without(ValidationFlags::BLOCKS)).unwrap();

    let mut module = Module::new();
    let t = std_types(&mut module);
    let callee = add_value_callee(&mut module, t.f32, "callee");
    let mut caller = Function::new(Some("caller"));
    caller.add_expression(Expression::call_result(callee));
    module.add_function(caller);
    expect_error(&module, ValidationErrorKind::ResultExpressionUnused);
    validate_with(&module, &without(ValidationFlags::BLOCKS)).unwrap();
}

// ===========================================================================
// Validation order / precedence
// ===========================================================================

#[test]
fn validation_order_type_globals_constants_overrides_and_globals() {
    // Type errors come before global-expression errors.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let bad_bool = scalar(&mut module, Scalar::new(ScalarKind::Bool, 2));
    module.add_global_expression(Expression::unary(
        UnaryOperator::LogicalNot,
        ExpressionHandle::new(0),
    ));
    let error = expect_error(&module, ValidationErrorKind::InvalidScalarWidth);
    assert_eq!(error.context.type_handle, Some(bad_bool.raw()));

    // Global-expression errors come before constant errors.
    let mut module = Module::new();
    let t = std_types(&mut module);
    module.add_global_expression(Expression::f32(1.0)); // 0
    module.add_constant(Constant::new(Some("C"), t.u32, ExpressionHandle::new(0))); // type mismatch
    module.add_global_expression(Expression::unary(
        UnaryOperator::LogicalNot,
        ExpressionHandle::new(0),
    )); // 1 invalid
    let error = expect_error(&module, ValidationErrorKind::InvalidUnaryOperand);
    assert_eq!(error.context.expression_handle, Some(1));

    // Constant errors come before override errors.
    let mut module = Module::new();
    let t = std_types(&mut module);
    module.add_global_expression(Expression::f32(1.0));
    module.add_constant(Constant::new(Some("C"), t.u32, ExpressionHandle::new(0)));
    module.add_override(Override::new(Some("BAD"), t.vec2f, None));
    let error = expect_error(&module, ValidationErrorKind::ConstantInitializerTypeMismatch);
    assert_eq!(error.context.constant_handle, Some(0));

    // Override errors come before global-variable errors.
    let mut module = Module::new();
    let t = std_types(&mut module);
    module.add_override(Override::new(Some("BAD"), t.vec2f, None));
    module.add_global_variable(GlobalVariable::new(Some("u"), AddressSpace::Uniform, t.f32));
    let error = expect_error(&module, ValidationErrorKind::InvalidOverrideType);
    assert_eq!(error.context.override_handle, Some(0));

    // Global-variable errors come before function errors.
    let mut module = Module::new();
    let t = std_types(&mut module);
    module.add_global_variable(GlobalVariable::new(Some("u"), AddressSpace::Uniform, t.f32));
    let mut f = Function::new(Some("f"));
    let cond = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::if_else(cond, Block::new(), Block::new()));
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::GlobalVariableBindingMissing);
    assert_eq!(error.context.global_variable_handle, Some(0));

    // Function errors come before entry-point errors.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let cond = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::if_else(cond, Block::new(), Block::new()));
    module.add_function(f);
    let mut main = Function::new(Some("main"));
    main.push_statement(Statement::return_void());
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [0, 0, 0], main));
    let error = expect_error(&module, ValidationErrorKind::InvalidIfCondition);
    assert_eq!(error.context.function_handle, Some(0));
}

#[test]
fn validation_order_function_signatures_and_bodies() {
    // All function signatures are validated before any function body.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f0 = Function::new(Some("f0"));
    let cond = f0.add_expression(Expression::f32(1.0));
    f0.push_statement(Statement::if_else(cond, Block::new(), Block::new()));
    module.add_function(f0);
    let ptr_uniform = module.add_unnamed_type(TypeInner::Pointer {
        base: t.f32,
        space: AddressSpace::Uniform,
    });
    let mut f1 = Function::new(Some("f1"));
    f1.add_argument(FunctionArgument::new(Some("p"), ptr_uniform));
    module.add_function(f1);
    let error = expect_error(&module, ValidationErrorKind::ArgumentPointerSpace);
    assert_eq!(error.context.function_handle, Some(1));
    assert_eq!(error.context.argument_index, Some(0));

    // Signatures are validated in arena order.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let atomic_ty = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    let mut f0 = Function::new(Some("f0"));
    f0.add_argument(FunctionArgument::new(Some("a"), atomic_ty));
    module.add_function(f0);
    let mut f1 = Function::new(Some("f1"));
    f1.add_argument(FunctionArgument::new(Some("b"), atomic_ty));
    module.add_function(f1);
    let error = expect_error(&module, ValidationErrorKind::InvalidArgumentType);
    assert_eq!(error.context.function_handle, Some(0));

    // Bodies are validated in arena order.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f0 = Function::new(Some("f0"));
    let cond = f0.add_expression(Expression::f32(1.0));
    f0.push_statement(Statement::if_else(cond, Block::new(), Block::new()));
    module.add_function(f0);
    let mut f1 = Function::new(Some("f1"));
    let cond = f1.add_expression(Expression::f32(2.0));
    f1.push_statement(Statement::if_else(cond, Block::new(), Block::new()));
    module.add_function(f1);
    let error = expect_error(&module, ValidationErrorKind::InvalidIfCondition);
    assert_eq!(error.context.function_handle, Some(0));
}

#[test]
fn validation_order_within_a_function_and_entry_point() {
    // Expressions are validated before local initializers.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let u32_lit = f.add_expression(Expression::u32(1)); // 0
    let _bad = f.add_expression(Expression::unary(
        UnaryOperator::LogicalNot,
        u32_lit,
    )); // 1 invalid
    f.add_local_variable(LocalVariable::new(Some("x"), t.f32).with_init(u32_lit));
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidUnaryOperand);
    assert_eq!(error.context.expression_handle, Some(1));

    // Local initializers are validated before named expressions and
    // statements.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let u32_lit = f.add_expression(Expression::u32(1));
    let cond = f.add_expression(Expression::f32(1.0));
    let early_named = f.add_expression(Expression::f32(2.0));
    f.push_statement(Statement::if_else(cond, Block::new(), Block::new()));
    f.add_local_variable(LocalVariable::new(Some("x"), t.f32).with_init(u32_lit));
    f.add_named_expression(ExpressionHandle::new(9), "bad");
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::LocalInitializerTypeMismatch);
    assert_eq!(error.context.local_variable_handle, Some(0));
    let _ = early_named;

    // Named expressions are validated before statements.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let cond = f.add_expression(Expression::f32(1.0));
    let named_target = f.add_expression(Expression::f32(2.0));
    f.push_statement(Statement::if_else(cond, Block::new(), Block::new()));
    f.add_named_expression(named_target, "");
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidNamedExpression);
    assert_eq!(error.context.expression_handle, Some(1));

    // Statements are validated in order.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("f"));
    let cond = f.add_expression(Expression::f32(1.0)); // 0
    let local = f.add_local_variable(LocalVariable::new(Some("x"), t.f32));
    let ptr = f.add_expression(Expression::local_variable(local)); // 1
    let wrong = f.add_expression(Expression::u32(2)); // 2
    f.push_statement(Statement::if_else(cond, Block::new(), Block::new())); // statement 0
    f.push_statement(Statement::store(ptr, wrong)); // statement 1
    module.add_function(f);
    let error = expect_error(&module, ValidationErrorKind::InvalidIfCondition);
    assert_eq!(error.context.statement_path, vec![0]);

    // Expression operand ordering is checked before typing.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    module.add_global_expression(Expression::binary(
        BinaryOperator::Add,
        ExpressionHandle::new(1),
        ExpressionHandle::new(1),
    )); // 0
    module.add_global_expression(Expression::boolean(true)); // 1
    let error = expect_error(&module, ValidationErrorKind::ExpressionOperandOutOfOrder);
    assert_eq!(error.context.expression_handle, Some(0));
    assert_eq!(error.context.operand_handle, Some(1));

    // "Not allowed in global" is checked before operand handles.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    module.add_global_expression(Expression::load(ExpressionHandle::new(99)));
    let error = expect_error(&module, ValidationErrorKind::ExpressionNotAllowedInGlobal);
    assert_eq!(error.context.expression_handle, Some(0));

    // Entry-point metadata: duplicate names are checked before workgroup size.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    add_noop_compute(&mut module, "main");
    let f = Function::new(Some("main"));
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [0, 0, 0], f));
    let error = expect_error(&module, ValidationErrorKind::EntryPointConflict);
    assert_eq!(error.context.entry_point, Some(1));

    // Workgroup size and override checks come before signature/IO/body.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    f.add_argument(FunctionArgument::new(Some("x"), t.f32)); // would be MissingBinding
    let cond = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::if_else(cond, Block::new(), Block::new())); // would be InvalidIfCondition
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [0, 1, 1], f));
    let error = expect_error(&module, ValidationErrorKind::WorkgroupSizeOutOfRange);
    assert_eq!(error.context.entry_point, Some(0));

    // Entry-point IO bindings are validated before the body.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    f.add_argument(FunctionArgument::new(Some("x"), t.f32)); // MissingBinding
    let cond = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::if_else(cond, Block::new(), Block::new())); // InvalidIfCondition
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    let error = expect_error(&module, ValidationErrorKind::MissingBinding);
    assert_eq!(error.context.entry_point, Some(0));
    assert_eq!(error.context.argument_index, Some(0));

    // Entry-point body errors come before stage-availability errors.
    let mut module = Module::new();
    let _t = std_types(&mut module);
    let mut f = Function::new(Some("main"));
    let cond = f.add_expression(Expression::f32(1.0));
    f.push_statement(Statement::if_else(cond, Block::new(), Block::new()));
    f.push_statement(Statement::Kill); // would be ForbiddenStageOperation in compute
    module.add_entry_point(EntryPoint::new("main", ShaderStage::Compute, [1, 1, 1], f));
    let error = expect_error(&module, ValidationErrorKind::InvalidIfCondition);
    assert_eq!(error.context.statement_path, vec![0]);
}

// ===========================================================================
// Integration: real WGSL lowered by wgsl_lower then validated
// ===========================================================================

use wgpu_rattle::wgsl_lower::lower_module;
use wgpu_rattle::wgsl_parser::parse_module;
use wgpu_rattle::wgsl_semantics::SemanticProgram;

const LOWER_COMPUTE_SHADER: &str = r#"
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

const LOWER_VERTEX_FRAGMENT_SHADER: &str = r#"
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

const LOWER_TEXTURE_SHADER: &str = r#"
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

const LOWER_OVERRIDE_SHADER: &str = r#"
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

fn lower_wgsl_for_validation(source: &str) -> Module {
    let ast = parse_module(source).expect("parse lowered-validator shader");
    let sem = SemanticProgram::check(&ast).expect("semantics lowered-validator shader");
    match lower_module(&ast, &sem) {
        Ok(module) => module,
        Err(error) => panic!("lowering failed: {:?}: {}", error.kind, error.message),
    }
}

fn check_info_matches_module(module: &Module, info: &ModuleInfo) {
    assert_eq!(info.type_flags.len(), module.types.len());
    assert_eq!(info.type_layouts.len(), module.types.len());
    assert_eq!(info.global_expression_types.len(), module.global_expressions.len());
    assert_eq!(info.global_expression_kinds.len(), module.global_expressions.len());
    assert_eq!(info.constant_types.len(), module.constants.len());
    assert_eq!(info.override_types.len(), module.overrides.len());
    assert_eq!(info.global_variable_types.len(), module.global_variables.len());
    assert_eq!(info.functions.len(), module.functions.len());
    assert_eq!(info.entry_points.len(), module.entry_points.len());
    let mut i = 0;
    while i < module.functions.len() {
        let f = module.functions.get(i).unwrap();
        assert_eq!(info.functions[i].expression_types.len(), f.expressions.len());
        assert_eq!(info.functions[i].expression_kinds.len(), f.expressions.len());
        i += 1;
    }
    let mut i = 0;
    while i < module.entry_points.len() {
        let ep = &module.entry_points[i];
        assert_eq!(info.entry_points[i].function.expression_types.len(), ep.function.expressions.len());
        assert_eq!(info.entry_points[i].name, ep.name);
        i += 1;
    }
}

#[test]
fn lowered_compute_shader_validates() {
    let module = lower_wgsl_for_validation(LOWER_COMPUTE_SHADER);
    let info = match validate_module(&module, &options()) {
        Ok(info) => info,
        Err(error) => panic!("lowered compute shader rejected: {:?}: {} ({:?})", error.kind, error.message, error.context),
    };
    check_info_matches_module(&module, &info);
    let ep = info.find_entry_point("simulate", ShaderStage::Compute).expect("simulate entry point");
    assert_eq!(ep.function.stage_requirement, StageMask::ALL);
    assert_eq!(ep.input_builtins, vec![BuiltIn::GlobalInvocationId]);
    assert!(ep.function.used_globals.len() >= 2);
    assert_eq!(ep.workgroup_size, [64, 1, 1]);
    assert!(ep.workgroup_size_overrides.is_none());
}

#[test]
fn lowered_vertex_fragment_shader_validates() {
    let module = lower_wgsl_for_validation(LOWER_VERTEX_FRAGMENT_SHADER);
    let info = match validate_module(&module, &options()) {
        Ok(info) => info,
        Err(error) => panic!("lowered vertex/fragment shader rejected: {:?}: {} ({:?})", error.kind, error.message, error.context),
    };
    check_info_matches_module(&module, &info);
    let vs = info.find_entry_point("vs_main", ShaderStage::Vertex).expect("vs_main");
    assert!(vs.has_output_builtin(BuiltIn::Position { invariant: false }));
    assert_eq!(vs.function.arguments.len(), 1);
    assert_eq!(vs.output_locations, vec![0, 1]);
    assert_eq!(vs.input_locations, vec![0, 1, 2]);
    let fs = info.find_entry_point("fs_main", ShaderStage::Fragment).expect("fs_main");
    assert_eq!(fs.function.stage_requirement, StageMask::FRAGMENT);
    assert_eq!(fs.input_locations, vec![0, 1]);
    assert_eq!(fs.output_locations, vec![0]);
    assert_eq!(fs.function.used_globals.len(), 2);
}

#[test]
fn lowered_texture_builtins_shader_validates() {
    let module = lower_wgsl_for_validation(LOWER_TEXTURE_SHADER);
    let info = match validate_module(&module, &options()) {
        Ok(info) => info,
        Err(error) => panic!("lowered texture shader rejected: {:?}: {} ({:?})", error.kind, error.message, error.context),
    };
    check_info_matches_module(&module, &info);
    let fs = info.find_entry_point("fs", ShaderStage::Fragment).expect("fs");
    assert_eq!(fs.input_locations, vec![0]);
    assert_eq!(fs.output_locations, vec![0]);
    assert_eq!(fs.function.stage_requirement, StageMask::FRAGMENT);
    // ba and te are declared but never referenced by the body.
    assert_eq!(fs.function.used_globals.len(), 10);
}

#[test]
fn lowered_overrides_shader_validates() {
    let module = lower_wgsl_for_validation(LOWER_OVERRIDE_SHADER);
    let info = match validate_module(&module, &options()) {
        Ok(info) => info,
        Err(error) => panic!("lowered override shader rejected: {:?}: {} ({:?})", error.kind, error.message, error.context),
    };
    check_info_matches_module(&module, &info);
    let ep = info.find_entry_point("main", ShaderStage::Compute).expect("main");
    assert_eq!(ep.workgroup_size, [1, 2, 1]);
    assert!(ep.workgroup_size_overrides.is_some());
    let overrides = ep.workgroup_size_overrides.unwrap();
    assert!(overrides[0].is_some());
    assert!(overrides[1].is_none());
    assert!(overrides[2].is_none());
    assert_eq!(ep.function.stage_requirement, StageMask::ALL);
    assert!(!ep.function.used_globals.is_empty());
}

// ===========================================================================
// BuiltIn::Position invariant flag preservation (audit F2)
// ===========================================================================

#[test]
fn builtin_position_invariant_is_preserved_in_entry_info() {
    // Vertex output `@builtin(position) @invariant clip: vec4<f32>`.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("vs"));
    f.set_result(
        FunctionResult::new(t.vec4f)
            .with_binding(Binding::built_in(BuiltIn::Position { invariant: true })),
    );
    let zero = f.add_expression(Expression::f32(0.0));
    let position = f.add_expression(Expression::splat(VectorSize::Quad, zero));
    f.push_statement(Statement::return_value(position));
    module.add_entry_point(EntryPoint::new("vs", ShaderStage::Vertex, [0, 0, 0], f));
    let info = validate(&module);
    let vs = info.entry_point(0).unwrap();
    // The public list keeps the original binding, including the invariant flag.
    assert_eq!(vs.output_builtins, vec![BuiltIn::Position { invariant: true }]);
    assert!(vs.has_output_builtin(BuiltIn::Position { invariant: true }));
    assert!(!vs.has_output_builtin(BuiltIn::Position { invariant: false }));
    // The vertex position rule still recognizes the invariant form.
    assert!(vs.function.result.is_some());

    // Fragment input `@builtin(position) @invariant pos: vec4<f32>`.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("fs"));
    f.add_argument(
        FunctionArgument::new(Some("pos"), t.vec4f).with_binding(Binding::built_in(
            BuiltIn::Position { invariant: true },
        )),
    );
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    let info = validate(&module);
    let fs = info.entry_point(0).unwrap();
    assert_eq!(fs.input_builtins, vec![BuiltIn::Position { invariant: true }]);
    assert!(fs.has_input_builtin(BuiltIn::Position { invariant: true }));
    assert!(!fs.has_input_builtin(BuiltIn::Position { invariant: false }));

    // Duplicate detection canonicalizes the invariant flag: two position
    // outputs, one invariant and one not, still collide.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let out = struct_type(
        &mut module,
        "Out",
        vec![
            StructMember {
                name: Some("a".to_string()),
                ty: t.vec4f,
                binding: Some(Binding::built_in(BuiltIn::Position { invariant: false })),
                offset: 0,
                align: 16,
                size: 16,
            },
            StructMember {
                name: Some("b".to_string()),
                ty: t.vec4f,
                binding: Some(Binding::built_in(BuiltIn::Position { invariant: true })),
                offset: 16,
                align: 16,
                size: 16,
            },
        ],
        32,
    );
    let mut f = Function::new(Some("vs"));
    f.set_result(FunctionResult::new(out));
    let zero = f.add_expression(Expression::zero_value(t.vec4f));
    let value = f.add_expression(Expression::compose(out, vec![zero, zero]));
    f.push_statement(Statement::return_value(value));
    module.add_entry_point(EntryPoint::new("vs", ShaderStage::Vertex, [0, 0, 0], f));
    let error = expect_error(&module, ValidationErrorKind::DuplicateBuiltIn);
    assert_eq!(error.context.entry_point, Some(0));
    assert_eq!(error.context.member_index, Some(1));
}

const LOWER_INVARIANT_POSITION_SHADER: &str = r#"
struct Out {
    @builtin(position) @invariant clip: vec4<f32>,
}
@vertex fn vs(@location(0) pos: vec3<f32>) -> Out {
    var out: Out;
    out.clip = vec4<f32>(pos, 1.0);
    return out;
}
"#;

#[test]
fn lowered_invariant_position_preserves_flag() {
    let module = lower_wgsl_for_validation(LOWER_INVARIANT_POSITION_SHADER);
    let info = match validate_module(&module, &options()) {
        Ok(info) => info,
        Err(error) => panic!(
            "lowered @invariant shader rejected: {:?}: {} ({:?})",
            error.kind, error.message, error.context
        ),
    };
    check_info_matches_module(&module, &info);
    let vs = info.find_entry_point("vs", ShaderStage::Vertex).expect("vs");
    assert_eq!(vs.output_builtins, vec![BuiltIn::Position { invariant: true }]);
    assert!(vs.has_output_builtin(BuiltIn::Position { invariant: true }));
    assert!(!vs.has_output_builtin(BuiltIn::Position { invariant: false }));
    assert_eq!(vs.input_locations, vec![0]);
}

#[test]
fn lowered_shadowed_let_names_validate() {
    // Audit F1 regression: shadowed `let` bindings are legal WGSL, but the
    // IR's named-expression list is flat per function. Lowering must
    // disambiguate the names (or drop the shadowed one); the validator in
    // turn requires named-expression names to be unique.
    let cases: [&str; 4] = [
        "@compute @workgroup_size(1) fn cs() { let x = 1; { let x = 2; let y = x; } let z = x; }",
        "@compute @workgroup_size(1) fn cs() { var c = true; if c { let t = 1; } else { let t = 2; } }",
        "@compute @workgroup_size(1) fn cs() { { let t = 1; } { let t = 2; } }",
        "@compute @workgroup_size(1) fn cs() { let x = 1; { var x = 2; x = 3; } }",
    ];
    for source in cases {
        let module = lower_wgsl_for_validation(source);
        let info = match validate_module(&module, &options()) {
            Ok(info) => info,
            Err(error) => panic!(
                "lowered shadowing shader rejected: {:?}: {} ({:?})",
                error.kind, error.message, error.context
            ),
        };
        check_info_matches_module(&module, &info);
        let names = &info.entry_points[0].function.named_expressions;
        assert!(!names.is_empty(), "expected named expressions: {source}");
        let mut i = 0;
        while i < names.len() {
            let mut j = i + 1;
            while j < names.len() {
                assert_ne!(names[i].name, names[j].name);
                j += 1;
            }
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Module directives and linear_indexing capability (v0.8.0)
// ---------------------------------------------------------------------------

#[test]
fn module_directives_validate_and_are_reported_in_module_info() {
    let mut module = Module::new();
    module.directives.push(ModuleDirective::enable("primitive_index"));
    module.directives.push(ModuleDirective::enable("shader-f16"));
    module
        .directives
        .push(ModuleDirective::requires("unrestricted-pointer-parameters"));
    module.directives.push(ModuleDirective::diagnostic(
        DiagnosticSeverity::Warning,
        "my_ns.my_rule",
    ));
    let info = validate(&module);
    assert_eq!(
        info.enabled_extensions,
        vec!["primitive_index".to_string(), "f16".to_string()]
    );
    assert_eq!(
        info.required_extensions,
        vec!["unrestricted_pointer_parameters".to_string()]
    );

    // Unknown extension name.
    let mut module = Module::new();
    module.directives.push(ModuleDirective::enable("bogus_ext"));
    let error = expect_error(&module, ValidationErrorKind::UnknownExtension);
    assert_eq!(error.context.directive_index, Some(0));
    assert!(error.message.contains("bogus_ext"));
    assert_eq!(error.message, error.message());

    // Unknown `requires` name.
    let mut module = Module::new();
    module.directives.push(ModuleDirective::requires("bogus_ext"));
    let error = expect_error(&module, ValidationErrorKind::UnknownExtension);
    assert_eq!(error.context.directive_index, Some(0));

    // Duplicate enable (including via an alias) and duplicate requires.
    let mut module = Module::new();
    module.directives.push(ModuleDirective::enable("f16"));
    module.directives.push(ModuleDirective::enable("shader-f16"));
    let error = expect_error(&module, ValidationErrorKind::DuplicateExtension);
    assert_eq!(error.context.directive_index, Some(1));
    let mut module = Module::new();
    module
        .directives
        .push(ModuleDirective::requires("unrestricted_pointer_parameters"));
    module
        .directives
        .push(ModuleDirective::requires("unrestricted-pointer-parameters"));
    let error = expect_error(&module, ValidationErrorKind::DuplicateExtension);
    assert_eq!(error.context.directive_index, Some(1));

    // An extension cannot be both enabled and required.
    let mut module = Module::new();
    module.directives.push(ModuleDirective::enable("f16"));
    module.directives.push(ModuleDirective::requires("shader-f16"));
    let error = expect_error(&module, ValidationErrorKind::ConflictingExtension);
    assert_eq!(error.context.directive_index, Some(1));
    assert!(error.message.contains("both enabled and required"));

    // Diagnostic directives: missing severity / unknown rule.
    let mut module = Module::new();
    module.directives.push(ModuleDirective {
        kind: wgpu_rattle::naga_ir::ModuleDirectiveKind::Diagnostic,
        name: "derivative_uniformity".to_string(),
        severity: None,
    });
    expect_error(&module, ValidationErrorKind::InvalidDirective);
    let mut module = Module::new();
    module.directives.push(ModuleDirective::diagnostic(
        DiagnosticSeverity::Info,
        "not_a_rule",
    ));
    let error = expect_error(&module, ValidationErrorKind::InvalidDirective);
    assert!(error.message.contains("not_a_rule"));
    let mut module = Module::new();
    module.directives.push(ModuleDirective {
        kind: wgpu_rattle::naga_ir::ModuleDirectiveKind::Enable,
        name: "f16".to_string(),
        severity: Some(DiagnosticSeverity::Off),
    });
    expect_error(&module, ValidationErrorKind::InvalidDirective);

    // Directive validation runs before type validation.
    let mut module = Module::new();
    module.directives.push(ModuleDirective::enable("bogus_ext"));
    module.add_unnamed_type(TypeInner::Pointer {
        base: TypeHandle(99),
        space: AddressSpace::Function,
    });
    let error = expect_error(&module, ValidationErrorKind::UnknownExtension);
    assert_eq!(error.context.directive_index, Some(0));
}

#[test]
fn linear_indexing_capability_gates_linear_builtins() {
    let build = |builtin: BuiltIn, stage: ShaderStage, ty: u32| -> Module {
        let mut module = Module::new();
        let t = std_types(&mut module);
        let arg_ty = if ty == 0 { t.u32 } else { t.bool_ };
        let mut f = Function::new(Some("main"));
        f.add_argument(
            FunctionArgument::new(Some("arg"), arg_ty).with_binding(Binding::built_in(builtin)),
        );
        let size = if stage == ShaderStage::Compute {
            [1, 1, 1]
        } else {
            [0, 0, 0]
        };
        module.add_entry_point(EntryPoint::new("main", stage, size, f));
        module
    };

    assert!(Capabilities::ALL.contains(Capabilities::LINEAR_INDEXING));
    assert!(Capabilities::default().contains(Capabilities::LINEAR_INDEXING));

    let global = build(
        BuiltIn::GlobalInvocationIndex,
        ShaderStage::Compute,
        0,
    );
    let info = validate(&global);
    assert_eq!(
        info.entry_point(0).unwrap().input_builtins,
        vec![BuiltIn::GlobalInvocationIndex]
    );
    // Default capabilities allow it; a narrow mask rejects it with
    // MissingCapability, and adding LINEAR_INDEXING back allows it again.
    let core = ValidationOptions::default().with_capabilities(Capabilities::NONE);
    let error = expect_error_with(&global, &core, ValidationErrorKind::MissingCapability);
    assert!(error.message.contains("LINEAR_INDEXING"), "{}", error.message);
    let linear = ValidationOptions::default().with_capabilities(Capabilities::LINEAR_INDEXING);
    let info = validate_with(&global, &linear).expect("LINEAR_INDEXING is enough");
    assert_eq!(
        info.entry_point(0).unwrap().input_builtins,
        vec![BuiltIn::GlobalInvocationIndex]
    );

    let workgroup = build(BuiltIn::WorkgroupIndex, ShaderStage::Compute, 0);
    let info = validate(&workgroup);
    assert_eq!(
        info.entry_point(0).unwrap().input_builtins,
        vec![BuiltIn::WorkgroupIndex]
    );

    // Compute inputs only.
    let fragment = build(BuiltIn::GlobalInvocationIndex, ShaderStage::Fragment, 0);
    expect_error(&fragment, ValidationErrorKind::InvalidBuiltInStage);
    let fragment = build(BuiltIn::WorkgroupIndex, ShaderStage::Fragment, 0);
    expect_error(&fragment, ValidationErrorKind::InvalidBuiltInStage);

    // u32 expected; bool is rejected.
    let wrong = build(BuiltIn::GlobalInvocationIndex, ShaderStage::Compute, 1);
    expect_error(&wrong, ValidationErrorKind::InvalidBuiltInType);
    let wrong = build(BuiltIn::WorkgroupIndex, ShaderStage::Compute, 1);
    expect_error(&wrong, ValidationErrorKind::InvalidBuiltInType);
}

#[test]
fn subgroup_capability_gates_subgroup_builtins() {
    assert!(Capabilities::ALL.contains(Capabilities::SUBGROUP));
    assert!(Capabilities::default().contains(Capabilities::SUBGROUP));
    assert!(!Capabilities::NONE.contains(Capabilities::SUBGROUP));
    assert_eq!(Capabilities::ALL.0, 0xf_ffff);

    let builtins = [
        BuiltIn::SubgroupSize,
        BuiltIn::SubgroupInvocationId,
        BuiltIn::SubgroupId,
        BuiltIn::NumSubgroups,
    ];
    let mut b = 0;
    while b < builtins.len() {
        let builtin = builtins[b];
        let mut module = Module::new();
        let t = std_types(&mut module);
        let mut f = Function::new(Some("cs"));
        f.add_argument(
            FunctionArgument::new(Some("arg"), t.u32).with_binding(Binding::built_in(builtin)),
        );
        module.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [1, 1, 1], f));

        // Default options (all capabilities) accept the builtin.
        let info = validate(&module);
        assert_eq!(info.entry_point(0).unwrap().input_builtins, vec![builtin]);

        // Strict WGSL-core options (no capabilities) reject it with
        // MissingCapability naming SUBGROUP, and so does an explicit NONE mask.
        let error = expect_error_with(
            &module,
            &ValidationOptions::wgsl_core(),
            ValidationErrorKind::MissingCapability,
        );
        assert!(error.message.contains("SUBGROUP"), "{}", error.message);
        let error = expect_error_with(
            &module,
            &ValidationOptions::default().with_capabilities(Capabilities::NONE),
            ValidationErrorKind::MissingCapability,
        );
        assert!(error.message.contains("SUBGROUP"), "{}", error.message);

        // SUBGROUP alone is sufficient.
        let subgroup = ValidationOptions::default().with_capabilities(Capabilities::SUBGROUP);
        let info =
            validate_with(&module, &subgroup).expect("SUBGROUP allows the subgroup builtin");
        assert_eq!(info.entry_point(0).unwrap().input_builtins, vec![builtin]);
        b += 1;
    }

    // subgroup_size is also a fragment input; it is still gated on SUBGROUP
    // and accepted when SUBGROUP is enabled.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("fs"));
    f.add_argument(
        FunctionArgument::new(Some("s"), t.u32)
            .with_binding(Binding::built_in(BuiltIn::SubgroupSize)),
    );
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    let error = expect_error_with(
        &module,
        &ValidationOptions::wgsl_core(),
        ValidationErrorKind::MissingCapability,
    );
    assert!(error.message.contains("SUBGROUP"));
    validate_with(
        &module,
        &ValidationOptions::default().with_capabilities(Capabilities::SUBGROUP),
    )
    .expect("fragment subgroup_size allowed with SUBGROUP");

    // Stage rules are checked before capability gating: subgroup_id is a
    // compute-only input and is rejected as InvalidBuiltInStage even with
    // SUBGROUP enabled.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("fs"));
    f.add_argument(
        FunctionArgument::new(Some("g"), t.u32)
            .with_binding(Binding::built_in(BuiltIn::SubgroupId)),
    );
    module.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], f));
    expect_error_with(
        &module,
        &ValidationOptions::default().with_capabilities(Capabilities::SUBGROUP),
        ValidationErrorKind::InvalidBuiltInStage,
    );

    // SUBGROUP alone does not allow a different extension builtin.
    let mut module = Module::new();
    let t = std_types(&mut module);
    let mut f = Function::new(Some("cs"));
    f.add_argument(
        FunctionArgument::new(Some("g"), t.u32)
            .with_binding(Binding::built_in(BuiltIn::GlobalInvocationIndex)),
    );
    module.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [1, 1, 1], f));
    let error = expect_error_with(
        &module,
        &ValidationOptions::default().with_capabilities(Capabilities::SUBGROUP),
        ValidationErrorKind::MissingCapability,
    );
    assert!(error.message.contains("LINEAR_INDEXING"), "{}", error.message);
}

#[test]
fn subgroup_capability_applies_to_lowered_wgsl() {
    // Regression for audit F1: a WGSL module with `enable subgroups;` lowers
    // to the subgroup builtins and must be capability-gated by the validator.
    let lowered = lower_wgsl_for_validation(
        "enable subgroups; @compute @workgroup_size(1) fn cs(@builtin(subgroup_size) s: u32, @builtin(subgroup_invocation_id) i: u32) {}",
    );
    let info = validate(&lowered);
    assert_eq!(
        info.entry_point(0).unwrap().input_builtins,
        vec![BuiltIn::SubgroupSize, BuiltIn::SubgroupInvocationId]
    );
    let error = expect_error_with(
        &lowered,
        &ValidationOptions::wgsl_core(),
        ValidationErrorKind::MissingCapability,
    );
    assert!(error.message.contains("SUBGROUP"), "{}", error.message);
    validate_with(
        &lowered,
        &ValidationOptions::default().with_capabilities(Capabilities::SUBGROUP),
    )
    .expect("SUBGROUP alone allows the lowered subgroup module");
}
