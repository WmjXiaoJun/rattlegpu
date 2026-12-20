//! Tests for the Naga-style IR data model (`wgpu_rattle::naga_ir`).
//!
//! Coverage follows the construction surface of the model rather than naga
//! validation: handle newtypes and arenas, module-level add/get/find helpers,
//! scalar/vector/matrix/atomic/pointer/array/struct/image/sampler/binding-array
//! type shapes, literals and constants, override constants, global variables,
//! function arguments/results/locals/expressions/named expressions, the
//! expression and statement graphs of real-looking shader bodies, blocks,
//! entry points and IO bindings, and two end-to-end example modules (a compute
//! shader and a vertex/fragment pair).
//!
//! The model is compared against the pinned naga 31 IR definitions in
//! `/tmp/wgpu-src/naga-ir-mod.rs` and `/tmp/wgpu-src/naga-ir-block.rs`; the
//! intentional differences are documented in the `naga_ir` module docs and
//! exercised here (concrete handle newtypes instead of `Handle<T>`, no `Emit`
//! statement, explicit struct-member alignment/size, `Vec` for named
//! expressions, and so on).

use wgpu_rattle::naga_ir::{
    AddressSpace, Arena, ArraySize, AtomicFunction, Barrier, BinaryOperator, Binding, Block,
    BuiltIn, Constant, ConstantHandle, DerivativeAxis, DerivativeControl, EntryPoint,
    DiagnosticSeverity, EntryPointHandle, Expression, ExpressionHandle, Function,
    FunctionArgument, FunctionHandle, FunctionResult, GlobalVariable, GlobalVariableHandle,
    ImageClass, ImageDimension, ImageQuery, Interpolation, Literal, LocalVariable,
    LocalVariableHandle, MathFunction, MemoryDecorations, Module, ModuleDirective,
    ModuleDirectiveKind, NamedExpression, Override, OverrideHandle, RelationalFunction,
    ResourceBinding, SampleLevel, Sampling,
    Scalar, ScalarKind, ShaderStage, Statement, StorageAccess, StorageFormat, StructMember,
    SwizzleComponent, SwitchCase, SwitchValue, Type, TypeHandle, TypeInner, UnaryOperator,
    VectorSize, F16,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn make_scalar(module: &mut Module, scalar: Scalar) -> TypeHandle {
    module.add_unnamed_type(TypeInner::Scalar(scalar))
}

fn make_vector(module: &mut Module, size: VectorSize, scalar: Scalar) -> TypeHandle {
    module.add_unnamed_type(TypeInner::Vector { size, scalar })
}

fn make_matrix(
    module: &mut Module,
    columns: VectorSize,
    rows: VectorSize,
    scalar: Scalar,
) -> TypeHandle {
    module.add_unnamed_type(TypeInner::Matrix { columns, rows, scalar })
}

fn make_pointer(module: &mut Module, base: TypeHandle, space: AddressSpace) -> TypeHandle {
    module.add_unnamed_type(TypeInner::Pointer { base, space })
}

fn scalar_of(module: &Module, handle: TypeHandle) -> Scalar {
    match module.type_inner(handle) {
        Some(TypeInner::Scalar(scalar)) => *scalar,
        other => panic!("expected a scalar type, got {:?}", other),
    }
}

fn struct_member(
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

/// The expression handles directly referenced by an expression. Used to check
/// that expression arenas are topologically ordered (every operand has a
/// smaller index than its user), which is the model's replacement for naga's
/// `Statement::Emit` scheduling.
fn operand_handles(expression: &Expression) -> Vec<ExpressionHandle> {
    let mut handles: Vec<ExpressionHandle> = Vec::new();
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
            let mut i = 0;
            while i < components.len() {
                handles.push(components[i]);
                i += 1;
            }
        }
        Expression::Access { base, index } => {
            handles.push(*base);
            handles.push(*index);
        }
        Expression::AccessIndex { base, .. } => handles.push(*base),
        Expression::Splat { value, .. } => handles.push(*value),
        Expression::Swizzle { vector, .. } => handles.push(*vector),
        Expression::Load { pointer } => handles.push(*pointer),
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
            handles.push(*image);
            handles.push(*sampler);
            handles.push(*coordinate);
            match array_index {
                Some(handle) => handles.push(*handle),
                None => {}
            }
            match offset {
                Some(handle) => handles.push(*handle),
                None => {}
            }
            match depth_ref {
                Some(handle) => handles.push(*handle),
                None => {}
            }
            match level {
                SampleLevel::Auto | SampleLevel::Zero => {}
                SampleLevel::Exact(handle) | SampleLevel::Bias(handle) => handles.push(*handle),
                SampleLevel::Gradient { x, y } => {
                    handles.push(*x);
                    handles.push(*y);
                }
            }
        }
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            handles.push(*image);
            handles.push(*coordinate);
            match array_index {
                Some(handle) => handles.push(*handle),
                None => {}
            }
            match sample {
                Some(handle) => handles.push(*handle),
                None => {}
            }
            match level {
                Some(handle) => handles.push(*handle),
                None => {}
            }
        }
        Expression::ImageQuery { image, query } => {
            handles.push(*image);
            match query {
                ImageQuery::Size { level } => match level {
                    Some(handle) => handles.push(*handle),
                    None => {}
                },
                ImageQuery::NumLevels | ImageQuery::NumLayers | ImageQuery::NumSamples => {}
            }
        }
        Expression::Unary { expr, .. } => handles.push(*expr),
        Expression::Binary { left, right, .. } => {
            handles.push(*left);
            handles.push(*right);
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            handles.push(*condition);
            handles.push(*accept);
            handles.push(*reject);
        }
        Expression::Derivative { expr, .. } => handles.push(*expr),
        Expression::Relational { argument, .. } => handles.push(*argument),
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            handles.push(*arg);
            match arg1 {
                Some(handle) => handles.push(*handle),
                None => {}
            }
            match arg2 {
                Some(handle) => handles.push(*handle),
                None => {}
            }
            match arg3 {
                Some(handle) => handles.push(*handle),
                None => {}
            }
        }
        Expression::As { expr, .. } => handles.push(*expr),
        Expression::Bitcast { expr, .. } => handles.push(*expr),
        Expression::ArrayLength(pointer) => handles.push(*pointer),
    }
    handles
}

/// Assert that every expression in `arena` only refers to earlier expressions
/// of the same arena, and that every expression handle in the arena is in
/// range.
fn check_expression_arena(arena: &Arena<Expression>) {
    let mut i = 0;
    while i < arena.len() {
        let expression = match arena.get(i) {
            Some(expression) => expression,
            None => panic!("expression {} missing from its arena", i),
        };
        let operands = operand_handles(expression);
        let mut j = 0;
        while j < operands.len() {
            let operand = operands[j];
            assert!(
                operand.index() < arena.len(),
                "expression {} refers to expression {} outside its arena of length {}",
                i,
                operand.raw(),
                arena.len()
            );
            assert!(
                operand.index() < i,
                "expression {} refers to expression {} which is not earlier in the arena",
                i,
                operand.raw()
            );
            j += 1;
        }
        i += 1;
    }
}

// ===========================================================================
// Handles and arenas
// ===========================================================================

#[test]
fn arena_append_get_mut_set_and_handles() {
    let mut arena: Arena<u32> = Arena::new();
    assert!(arena.is_empty());
    assert_eq!(arena.len(), 0);
    assert_eq!(arena.get(0), None);

    assert_eq!(arena.append(10), 0);
    assert_eq!(arena.append(20), 1);
    assert_eq!(arena.len(), 2);
    assert!(!arena.is_empty());
    assert_eq!(arena.get(0), Some(&10));
    assert_eq!(arena.get(1), Some(&20));
    assert_eq!(arena.get(2), None);
    assert_eq!(arena.as_slice(), &[10, 20]);

    match arena.get_mut(1) {
        Some(slot) => {
            *slot = 21;
        }
        None => panic!("expected an item at index 1"),
    }
    assert_eq!(arena.get(1), Some(&21));
    assert!(arena.set(0, 11));
    assert_eq!(arena.get(0), Some(&11));
    assert!(!arena.set(9, 0));
    assert_eq!(arena.len(), 2);

    // The handle newtypes wrap raw arena indexes.
    assert_eq!(TypeHandle::new(7).raw(), 7);
    assert_eq!(TypeHandle::new(7).index(), 7usize);
    assert_eq!(TypeHandle(7), TypeHandle::new(7));
    assert_eq!(ConstantHandle::new(2).index(), 2usize);
    assert_eq!(OverrideHandle::new(3).raw(), 3);
    assert_eq!(GlobalVariableHandle::new(4).index(), 4usize);
    assert_eq!(ExpressionHandle::new(5).raw(), 5);
    assert_eq!(LocalVariableHandle::new(6).index(), 6usize);
    assert_eq!(FunctionHandle::new(8).raw(), 8);
    assert_eq!(EntryPointHandle::new(9).index(), 9usize);
    assert!(TypeHandle::new(0) < TypeHandle::new(1));
}

#[test]
fn arena_from_vec_default_and_equality() {
    let arena = Arena::from_vec(vec![1u32, 2, 3]);
    assert_eq!(arena.len(), 3);
    assert_eq!(arena.get(0), Some(&1));
    assert_eq!(arena.get(2), Some(&3));
    assert_eq!(arena.get(3), None);
    assert_eq!(arena.as_slice(), &[1, 2, 3]);

    let empty: Arena<u8> = Arena::default();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);

    assert_eq!(Arena::from_vec(vec![1u8, 2]), Arena::from_vec(vec![1u8, 2]));
    assert_ne!(Arena::from_vec(vec![1u8, 2]), Arena::from_vec(vec![2u8, 1]));
}

#[test]
fn module_arenas_add_and_get() {
    let mut module = Module::new();
    assert!(module.types.is_empty());
    assert!(module.constants.is_empty());
    assert!(module.overrides.is_empty());
    assert!(module.global_variables.is_empty());
    assert!(module.global_expressions.is_empty());
    assert!(module.functions.is_empty());
    assert!(module.entry_points.is_empty());

    let f32_ty = module.add_unnamed_type(TypeInner::Scalar(Scalar::F32));
    let u32_ty = module.add_unnamed_type(TypeInner::Scalar(Scalar::U32));
    assert_eq!(f32_ty, TypeHandle::new(0));
    assert_eq!(u32_ty, TypeHandle::new(1));
    assert_eq!(module.types.len(), 2);

    let init = module.add_global_expression(Expression::literal(Literal::F32(1.5)));
    let constant = module.add_constant(Constant::new(Some("SCALE"), f32_ty, init));
    assert_eq!(constant, ConstantHandle::new(0));
    assert_eq!(module.constants.len(), 1);

    let default_value = module.add_global_expression(Expression::literal(Literal::U32(8)));
    let over = module.add_override(Override::new(Some("N"), u32_ty, Some(default_value)));
    assert_eq!(over, OverrideHandle::new(0));

    let uniform = module.add_global_variable(
        GlobalVariable::new(Some("params"), AddressSpace::Uniform, f32_ty)
            .with_binding(0, 1),
    );
    assert_eq!(uniform, GlobalVariableHandle::new(0));

    let helper = module.add_function(Function::new(Some("helper")));
    assert_eq!(helper, FunctionHandle::new(0));

    let entry = module.add_entry_point(EntryPoint::new(
        "main",
        ShaderStage::Compute,
        [1, 1, 1],
        Function::new(Some("main")),
    ));
    assert_eq!(entry, EntryPointHandle::new(0));

    // Every handle resolves to the entity that was appended.
    assert_eq!(
        module.get_type(f32_ty).map(|ty| &ty.inner),
        Some(&TypeInner::Scalar(Scalar::F32))
    );
    assert_eq!(
        module.type_inner(u32_ty),
        Some(&TypeInner::Scalar(Scalar::U32))
    );
    assert_eq!(scalar_of(&module, f32_ty), Scalar::F32);
    assert_eq!(
        module.get_constant(constant).map(|c| c.name.as_deref()),
        Some(Some("SCALE"))
    );
    assert_eq!(
        module.get_override(over).map(|o| o.ty),
        Some(u32_ty)
    );
    assert_eq!(
        module.get_global_variable(uniform).map(|g| g.binding),
        Some(Some(ResourceBinding::new(0, 1)))
    );
    assert_eq!(
        module.get_global_expression(init),
        Some(&Expression::literal(Literal::F32(1.5)))
    );
    assert_eq!(module.get_function(helper).map(|f| f.name.as_deref()), Some(Some("helper")));
    assert_eq!(
        module.get_entry_point(entry).map(|ep| ep.stage),
        Some(ShaderStage::Compute)
    );
    assert!(module.functions.len() == 1);

    // Out-of-range handles return None instead of panicking.
    assert_eq!(module.get_type(TypeHandle::new(99)), None);
    assert_eq!(module.type_inner(TypeHandle::new(99)), None);
    assert_eq!(module.get_constant(ConstantHandle::new(99)), None);
    assert_eq!(module.get_override(OverrideHandle::new(99)), None);
    assert_eq!(module.get_global_variable(GlobalVariableHandle::new(99)), None);
    assert_eq!(module.get_global_expression(ExpressionHandle::new(99)), None);
    assert_eq!(module.get_function(FunctionHandle::new(99)), None);
    assert_eq!(module.get_entry_point(EntryPointHandle::new(99)), None);
}

#[test]
fn module_handle_indexes_are_arena_local() {
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let function = module.add_function(Function::new(Some("f")));

    // Index 0 in two different arenas names two unrelated entities.
    assert_eq!(f32_ty, TypeHandle::new(0));
    assert_eq!(function, FunctionHandle::new(0));
    assert_eq!(scalar_of(&module, f32_ty), Scalar::F32);
    assert_eq!(module.get_function(function).map(|f| f.name.as_deref()), Some(Some("f")));
    assert_eq!(module.get_type(TypeHandle::new(1)), None);
    assert_eq!(module.get_function(FunctionHandle::new(1)), None);
}

#[test]
fn module_named_lookups() {
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let vertex_input = module.add_named_type(
        "VertexInput",
        TypeInner::Struct {
            members: vec![struct_member("position", f32_ty, 0, 4, 4)],
            size: 4,
        },
    );
    let _unnamed = make_scalar(&mut module, Scalar::U32);

    assert_eq!(module.find_type("VertexInput"), Some(vertex_input));
    assert_eq!(module.find_type("NoSuchType"), None);
    assert_eq!(module.find_type("f32"), None);

    let globals = module.add_global_variable(GlobalVariable::new(
        Some("globals"),
        AddressSpace::Uniform,
        vertex_input,
    ));
    let _other = module.add_global_variable(GlobalVariable::new(
        Some("other"),
        AddressSpace::Private,
        f32_ty,
    ));
    assert_eq!(module.find_global_variable("globals"), Some(globals));
    assert_eq!(module.find_global_variable("missing"), None);

    let helper = module.add_function(Function::new(Some("helper")));
    let _unnamed_function = module.add_function(Function::new(None));
    assert_eq!(module.find_function("helper"), Some(helper));
    assert_eq!(module.find_function("missing"), None);

    // Same name, different stages: both entry points are findable by
    // (name, stage).
    let vertex = module.add_entry_point(EntryPoint::new(
        "main",
        ShaderStage::Vertex,
        [0, 0, 0],
        Function::new(Some("main")),
    ));
    let fragment = module.add_entry_point(EntryPoint::new(
        "main",
        ShaderStage::Fragment,
        [0, 0, 0],
        Function::new(Some("main")),
    ));
    assert_eq!(vertex.index(), 0);
    assert_eq!(fragment.index(), 1);
    assert_eq!(module.find_entry_point_handle("main", ShaderStage::Vertex), Some(vertex));
    assert_eq!(module.find_entry_point_handle("main", ShaderStage::Fragment), Some(fragment));
    assert_eq!(module.find_entry_point_handle("main", ShaderStage::Compute), None);
    assert_eq!(module.find_entry_point_handle("other", ShaderStage::Vertex), None);
    assert_eq!(
        module.find_entry_point("main", ShaderStage::Fragment).map(|ep| ep.stage),
        Some(ShaderStage::Fragment)
    );
    assert_eq!(module.find_entry_point("main", ShaderStage::Compute), None);
}

// ===========================================================================
// Scalars, literals and basic type shapes
// ===========================================================================

#[test]
fn scalar_constants_and_predicates() {
    assert_eq!(Scalar::BOOL.kind, ScalarKind::Bool);
    assert_eq!(Scalar::BOOL.width, 1);
    assert_eq!(Scalar::F16.width, 2);
    assert_eq!(Scalar::F32.width, 4);
    assert_eq!(Scalar::F64.width, 8);
    assert_eq!(Scalar::I16.byte_size(), 2);
    assert_eq!(Scalar::U16.byte_size(), 2);
    assert_eq!(Scalar::I32.byte_size(), 4);
    assert_eq!(Scalar::U32.byte_size(), 4);
    assert_eq!(Scalar::I64.byte_size(), 8);
    assert_eq!(Scalar::U64.byte_size(), 8);
    assert_eq!(Scalar::ABSTRACT_INT.width, 8);
    assert_eq!(Scalar::ABSTRACT_FLOAT.width, 8);

    assert!(Scalar::F16.is_float());
    assert!(Scalar::F16.is_numeric());
    assert!(!Scalar::F16.is_integer());
    assert!(Scalar::F64.is_float());
    assert!(Scalar::I32.is_integer());
    assert!(Scalar::I32.is_signed());
    assert!(!Scalar::I32.is_float());
    assert!(Scalar::U32.is_integer());
    assert!(!Scalar::U32.is_signed());
    assert!(Scalar::BOOL.is_bool());
    assert!(!Scalar::BOOL.is_numeric());
    assert!(!Scalar::BOOL.is_float());
    assert!(Scalar::ABSTRACT_INT.is_abstract());
    assert!(Scalar::ABSTRACT_INT.is_integer());
    assert!(Scalar::ABSTRACT_FLOAT.is_abstract());
    assert!(Scalar::ABSTRACT_FLOAT.is_float());
    assert!(!Scalar::F32.is_abstract());

    assert_eq!(Scalar::new(ScalarKind::Float, 8), Scalar::F64);
    assert_eq!(Scalar::new(ScalarKind::Sint, 4), Scalar::I32);
    assert_eq!(Scalar::new(ScalarKind::Uint, 2), Scalar::U16);
    assert_eq!(Scalar::new(ScalarKind::Bool, 1), Scalar::BOOL);
}

#[test]
fn vector_size_helpers() {
    assert_eq!(VectorSize::Bi.count(), 2);
    assert_eq!(VectorSize::Tri.count(), 3);
    assert_eq!(VectorSize::Quad.count(), 4);
    assert_eq!(VectorSize::Tri.index(), 3usize);
    assert_eq!(VectorSize::from_count(2), Some(VectorSize::Bi));
    assert_eq!(VectorSize::from_count(3), Some(VectorSize::Tri));
    assert_eq!(VectorSize::from_count(4), Some(VectorSize::Quad));
    assert_eq!(VectorSize::from_count(0), None);
    assert_eq!(VectorSize::from_count(1), None);
    assert_eq!(VectorSize::from_count(5), None);
    assert!(VectorSize::Bi < VectorSize::Tri);
    assert!(VectorSize::Tri < VectorSize::Quad);
}

#[test]
fn literal_scalar_mapping_and_abstractness() {
    assert_eq!(Literal::F64(2.5).scalar(), Scalar::F64);
    assert_eq!(Literal::F32(2.5).scalar(), Scalar::F32);
    assert_eq!(Literal::F16(F16::from_bits(0x3C00)).scalar(), Scalar::F16);
    assert_eq!(Literal::U16(7).scalar(), Scalar::U16);
    assert_eq!(Literal::I16(-7).scalar(), Scalar::I16);
    assert_eq!(Literal::U32(7).scalar(), Scalar::U32);
    assert_eq!(Literal::I32(-7).scalar(), Scalar::I32);
    assert_eq!(Literal::U64(7).scalar(), Scalar::U64);
    assert_eq!(Literal::I64(-7).scalar(), Scalar::I64);
    assert_eq!(Literal::Bool(true).scalar(), Scalar::BOOL);
    assert_eq!(Literal::AbstractInt(3).scalar(), Scalar::ABSTRACT_INT);
    assert_eq!(Literal::AbstractFloat(3.0).scalar(), Scalar::ABSTRACT_FLOAT);

    assert!(Literal::AbstractInt(3).is_abstract());
    assert!(Literal::AbstractFloat(3.0).is_abstract());
    assert!(!Literal::I32(3).is_abstract());
    assert!(!Literal::F32(3.0).is_abstract());

    assert_eq!(Literal::I32(3), Literal::I32(3));
    assert_ne!(Literal::I32(3), Literal::U32(3));
    let half = Literal::F16(F16::from_f32(1.0));
    match half {
        Literal::F16(value) => assert_eq!(value.to_bits(), 0x3C00),
        other => panic!("expected an F16 literal, got {:?}", other),
    }
}

#[test]
fn scalar_vector_matrix_type_shapes() {
    let mut module = Module::new();
    let f16_ty = make_scalar(&mut module, Scalar::F16);
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let f64_ty = make_scalar(&mut module, Scalar::F64);
    let i32_ty = make_scalar(&mut module, Scalar::I32);

    assert_eq!(f16_ty, TypeHandle::new(0));
    assert_eq!(scalar_of(&module, f16_ty), Scalar::F16);
    assert_eq!(scalar_of(&module, f32_ty), Scalar::F32);
    assert_eq!(scalar_of(&module, f64_ty), Scalar::F64);
    assert_eq!(scalar_of(&module, i32_ty), Scalar::I32);

    let vec3 = make_vector(&mut module, VectorSize::Tri, Scalar::F32);
    let vec4 = make_vector(&mut module, VectorSize::Quad, Scalar::F32);
    let mat4x4 = make_matrix(&mut module, VectorSize::Quad, VectorSize::Quad, Scalar::F32);
    let mat3x2 = make_matrix(&mut module, VectorSize::Tri, VectorSize::Bi, Scalar::F64);

    match module.type_inner(vec3) {
        Some(TypeInner::Vector { size, scalar }) => {
            assert_eq!(*size, VectorSize::Tri);
            assert_eq!(*scalar, Scalar::F32);
        }
        other => panic!("expected a vector type, got {:?}", other),
    }
    match module.type_inner(vec4) {
        Some(TypeInner::Vector { size, .. }) => assert_eq!(*size, VectorSize::Quad),
        other => panic!("expected a vector type, got {:?}", other),
    }
    match module.type_inner(mat4x4) {
        Some(TypeInner::Matrix { columns, rows, scalar }) => {
            assert_eq!(*columns, VectorSize::Quad);
            assert_eq!(*rows, VectorSize::Quad);
            assert_eq!(*scalar, Scalar::F32);
        }
        other => panic!("expected a matrix type, got {:?}", other),
    }
    match module.type_inner(mat3x2) {
        Some(TypeInner::Matrix { columns, rows, scalar }) => {
            assert_eq!(*columns, VectorSize::Tri);
            assert_eq!(*rows, VectorSize::Bi);
            assert_eq!(*scalar, Scalar::F64);
        }
        other => panic!("expected a matrix type, got {:?}", other),
    }

    // Named types keep their name and stay distinct from the unnamed type
    // with the same inner structure.
    let named = module.add_type(Type::named("MyFloat", TypeInner::Scalar(Scalar::F32)));
    assert_eq!(named.index(), 8);
    assert_eq!(named, TypeHandle::new(8));
    match module.get_type(named) {
        Some(ty) => {
            assert_eq!(ty.name.as_deref(), Some("MyFloat"));
            assert_eq!(ty.inner, TypeInner::Scalar(Scalar::F32));
        }
        None => panic!("named type missing"),
    }
    assert_ne!(module.get_type(named), module.get_type(f32_ty));
    assert_eq!(module.find_type("MyFloat"), Some(named));
    assert_eq!(module.find_type("f32"), None);
    assert!(!module.get_type(f32_ty).map(|ty| ty.is_handle()).unwrap_or(true));
}

#[test]
fn atomic_pointer_and_address_space_shapes() {
    let mut module = Module::new();
    let u32_ty = make_scalar(&mut module, Scalar::U32);
    let atomic_ty = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    let ptr_function = make_pointer(&mut module, atomic_ty, AddressSpace::Function);
    let storage_space = AddressSpace::Storage {
        access: StorageAccess::READ_WRITE,
    };
    let ptr_storage = make_pointer(&mut module, u32_ty, storage_space);
    let ptr_uniform = make_pointer(&mut module, u32_ty, AddressSpace::Uniform);
    let ptr_workgroup = make_pointer(&mut module, u32_ty, AddressSpace::WorkGroup);

    match module.type_inner(atomic_ty) {
        Some(TypeInner::Atomic(scalar)) => assert_eq!(*scalar, Scalar::U32),
        other => panic!("expected an atomic type, got {:?}", other),
    }
    match module.type_inner(ptr_function) {
        Some(TypeInner::Pointer { base, space }) => {
            assert_eq!(*base, atomic_ty);
            assert_eq!(*space, AddressSpace::Function);
        }
        other => panic!("expected a pointer type, got {:?}", other),
    }
    match module.type_inner(ptr_storage) {
        Some(TypeInner::Pointer { base, space }) => {
            assert_eq!(*base, u32_ty);
            assert_eq!(*space, storage_space);
            assert!(space.is_writable());
            assert!(space.is_host_shareable());
            assert_eq!(space.wgsl_name(), "storage");
        }
        other => panic!("expected a pointer type, got {:?}", other),
    }
    match module.type_inner(ptr_uniform) {
        Some(TypeInner::Pointer { space, .. }) => {
            assert_eq!(*space, AddressSpace::Uniform);
            assert!(!space.is_writable());
            assert!(space.is_host_shareable());
            assert_eq!(space.wgsl_name(), "uniform");
        }
        other => panic!("expected a pointer type, got {:?}", other),
    }
    match module.type_inner(ptr_workgroup) {
        Some(TypeInner::Pointer { space, .. }) => {
            assert_eq!(*space, AddressSpace::WorkGroup);
            assert!(space.is_writable());
            assert!(!space.is_host_shareable());
            assert_eq!(space.wgsl_name(), "workgroup");
        }
        other => panic!("expected a pointer type, got {:?}", other),
    }

    assert!(AddressSpace::Function.is_writable());
    assert!(AddressSpace::Private.is_writable());
    assert!(!AddressSpace::Handle.is_writable());
    assert!(!AddressSpace::Handle.is_host_shareable());
    assert_eq!(AddressSpace::Handle.wgsl_name(), "handle");
    assert_eq!(AddressSpace::Function.wgsl_name(), "function");
    assert_eq!(AddressSpace::Private.wgsl_name(), "private");

    // Storage access bits.
    assert_eq!(StorageAccess::READ, StorageAccess::LOAD);
    assert_eq!(StorageAccess::WRITE, StorageAccess::STORE);
    assert_eq!(
        StorageAccess::READ_WRITE,
        StorageAccess::LOAD.union(StorageAccess::STORE)
    );
    assert_eq!(StorageAccess::READ_WRITE_ATOMIC.0, 0x7);
    assert!(StorageAccess::READ_WRITE.contains(StorageAccess::LOAD));
    assert!(StorageAccess::READ_WRITE.contains(StorageAccess::STORE));
    assert!(!StorageAccess::READ_WRITE.contains(StorageAccess::ATOMIC));
    assert!(!StorageAccess::LOAD.contains(StorageAccess::STORE));
    assert!(StorageAccess::empty().is_empty());
    assert_eq!(StorageAccess::NONE, StorageAccess::empty());
    assert!(!AddressSpace::Storage { access: StorageAccess::LOAD }.is_writable());
    assert!(
        AddressSpace::Storage {
            access: StorageAccess::READ_WRITE_ATOMIC
        }
        .is_writable()
    );
}

#[test]
fn array_sizes_and_strides() {
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let u32_ty = make_scalar(&mut module, Scalar::U32);

    let fixed = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Constant(4),
        stride: 16,
    });
    let dynamic = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 16,
    });

    let init = module.add_global_expression(Expression::literal(Literal::U32(8)));
    let over = module.add_override(Override::new(Some("N"), u32_ty, Some(init)));
    let pending = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Pending(over),
        stride: 8,
    });

    match module.type_inner(fixed) {
        Some(TypeInner::Array { base, size, stride }) => {
            assert_eq!(*base, f32_ty);
            assert_eq!(*size, ArraySize::Constant(4));
            assert_eq!(*stride, 16);
            assert_eq!(size.constant_size(), Some(4));
            assert!(!size.is_dynamic());
        }
        other => panic!("expected an array type, got {:?}", other),
    }
    match module.type_inner(dynamic) {
        Some(TypeInner::Array { size, .. }) => {
            assert_eq!(*size, ArraySize::Dynamic);
            assert!(size.is_dynamic());
            assert_eq!(size.constant_size(), None);
        }
        other => panic!("expected an array type, got {:?}", other),
    }
    match module.type_inner(pending) {
        Some(TypeInner::Array { size, stride, .. }) => {
            assert_eq!(*size, ArraySize::Pending(over));
            assert_eq!(*stride, 8);
            assert!(!size.is_dynamic());
            assert_eq!(size.constant_size(), None);
        }
        other => panic!("expected an array type, got {:?}", other),
    }
    assert!(module.type_inner(dynamic).map(|inner| inner.is_dynamic_array()).unwrap_or(false));
    assert!(!module.type_inner(fixed).map(|inner| inner.is_dynamic_array()).unwrap_or(true));
    assert!(!module.type_inner(f32_ty).map(|inner| inner.is_dynamic_array()).unwrap_or(true));

    // Array size is a pure value: zero is representable and validation rejects
    // it later.
    assert_eq!(ArraySize::Constant(0).constant_size(), Some(0));
}

#[test]
fn struct_members_carry_layout_offsets_align_and_bindings() {
    let mut module = Module::new();
    let vec3_f32 = make_vector(&mut module, VectorSize::Tri, Scalar::F32);
    let vec2_f32 = make_vector(&mut module, VectorSize::Bi, Scalar::F32);
    let vec4_f32 = make_vector(&mut module, VectorSize::Quad, Scalar::F32);
    let f32_ty = make_scalar(&mut module, Scalar::F32);

    let position = StructMember {
        name: Some("position".to_string()),
        ty: vec3_f32,
        binding: Some(Binding::location(0)),
        offset: 0,
        align: 16,
        size: 12,
    };
    let uv = StructMember {
        name: Some("uv".to_string()),
        ty: vec2_f32,
        binding: Some(Binding::location(1)),
        offset: 16,
        align: 8,
        size: 8,
    };
    let vertex_input = module.add_named_type(
        "VertexInput",
        TypeInner::Struct {
            members: vec![position, uv],
            size: 24,
        },
    );

    match module.type_inner(vertex_input) {
        Some(TypeInner::Struct { members, size }) => {
            assert_eq!(*size, 24);
            assert_eq!(members.len(), 2);
            assert_eq!(members[0].name.as_deref(), Some("position"));
            assert_eq!(members[0].ty, vec3_f32);
            assert_eq!(members[0].offset, 0);
            assert_eq!(members[0].align, 16);
            assert_eq!(members[0].size, 12);
            assert_eq!(members[0].binding, Some(Binding::location(0)));
            assert_eq!(members[1].name.as_deref(), Some("uv"));
            assert_eq!(members[1].ty, vec2_f32);
            assert_eq!(members[1].offset, 16);
            assert_eq!(members[1].align, 8);
            assert_eq!(members[1].size, 8);
            assert_eq!(members[1].binding, Some(Binding::location(1)));
        }
        other => panic!("expected a struct type, got {:?}", other),
    }

    // A nested struct member without a binding, as used for storage blocks.
    let inner = module.add_named_type(
        "Inner",
        TypeInner::Struct {
            members: vec![struct_member("value", f32_ty, 0, 4, 4)],
            size: 4,
        },
    );
    let outer = module.add_named_type(
        "Outer",
        TypeInner::Struct {
            members: vec![
                struct_member("inner", inner, 0, 4, 4),
                struct_member("tag", vec4_f32, 16, 16, 16),
            ],
            size: 32,
        },
    );
    match module.type_inner(outer) {
        Some(TypeInner::Struct { members, size }) => {
            assert_eq!(*size, 32);
            assert_eq!(members.len(), 2);
            assert_eq!(members[0].ty, inner);
            assert_eq!(members[0].binding, None);
            assert_eq!(members[0].offset, 0);
            assert_eq!(members[1].offset, 16);
            assert_eq!(members[1].align, 16);
        }
        other => panic!("expected a struct type, got {:?}", other),
    }
    assert_eq!(module.find_type("VertexInput"), Some(vertex_input));
    assert_eq!(module.find_type("Inner"), Some(inner));
    assert_eq!(module.find_type("Outer"), Some(outer));
}

#[test]
fn image_sampler_binding_array_and_ray_types() {
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);

    let sampled_2d = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled {
            kind: ScalarKind::Float,
            multi: false,
        },
    });
    let depth_array = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: true,
        class: ImageClass::Depth { multi: false },
    });
    let depth_multi = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Depth { multi: true },
    });
    let storage = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Storage {
            format: StorageFormat::Rgba8Unorm,
            access: StorageAccess::READ_WRITE,
        },
    });
    let external = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::External,
    });
    let sampler = module.add_unnamed_type(TypeInner::Sampler { comparison: false });
    let comparison_sampler = module.add_unnamed_type(TypeInner::Sampler { comparison: true });
    let binding_array = module.add_unnamed_type(TypeInner::BindingArray {
        base: sampled_2d,
        size: ArraySize::Constant(4),
    });
    let accel = module.add_unnamed_type(TypeInner::AccelerationStructure {
        vertex_return: false,
    });
    let ray_query = module.add_unnamed_type(TypeInner::RayQuery { vertex_return: true });
    let pointer_to_image = make_pointer(&mut module, sampled_2d, AddressSpace::Handle);

    match module.type_inner(sampled_2d) {
        Some(TypeInner::Image { dim, arrayed, class }) => {
            assert_eq!(*dim, ImageDimension::D2);
            assert!(!*arrayed);
            assert_eq!(
                *class,
                ImageClass::Sampled {
                    kind: ScalarKind::Float,
                    multi: false
                }
            );
        }
        other => panic!("expected an image type, got {:?}", other),
    }
    match module.type_inner(depth_array) {
        Some(TypeInner::Image { dim, arrayed, class }) => {
            assert_eq!(*dim, ImageDimension::D2);
            assert!(*arrayed);
            assert_eq!(*class, ImageClass::Depth { multi: false });
        }
        other => panic!("expected an image type, got {:?}", other),
    }
    match module.type_inner(depth_multi) {
        Some(TypeInner::Image { class, .. }) => {
            assert_eq!(*class, ImageClass::Depth { multi: true });
        }
        other => panic!("expected an image type, got {:?}", other),
    }
    match module.type_inner(storage) {
        Some(TypeInner::Image { class, .. }) => {
            assert_eq!(
                *class,
                ImageClass::Storage {
                    format: StorageFormat::Rgba8Unorm,
                    access: StorageAccess::READ_WRITE
                }
            );
        }
        other => panic!("expected a storage image type, got {:?}", other),
    }
    match module.type_inner(external) {
        Some(TypeInner::Image { class, .. }) => assert_eq!(*class, ImageClass::External),
        other => panic!("expected an external image type, got {:?}", other),
    }
    assert_eq!(
        module.type_inner(sampler),
        Some(&TypeInner::Sampler { comparison: false })
    );
    assert_eq!(
        module.type_inner(comparison_sampler),
        Some(&TypeInner::Sampler { comparison: true })
    );
    match module.type_inner(binding_array) {
        Some(TypeInner::BindingArray { base, size }) => {
            assert_eq!(*base, sampled_2d);
            assert_eq!(*size, ArraySize::Constant(4));
        }
        other => panic!("expected a binding array type, got {:?}", other),
    }
    assert_eq!(
        module.type_inner(accel),
        Some(&TypeInner::AccelerationStructure {
            vertex_return: false
        })
    );
    assert_eq!(
        module.type_inner(ray_query),
        Some(&TypeInner::RayQuery {
            vertex_return: true
        })
    );
    match module.type_inner(pointer_to_image) {
        Some(TypeInner::Pointer { base, space }) => {
            assert_eq!(*base, sampled_2d);
            assert_eq!(*space, AddressSpace::Handle);
        }
        other => panic!("expected a pointer type, got {:?}", other),
    }

    // Handles: images, samplers, binding arrays and acceleration structures
    // are opaque handle types; ray queries and pointers are not.
    assert!(module.get_type(sampled_2d).map(|ty| ty.is_handle()).unwrap_or(false));
    assert!(module.get_type(sampler).map(|ty| ty.is_handle()).unwrap_or(false));
    assert!(module.get_type(binding_array).map(|ty| ty.is_handle()).unwrap_or(false));
    assert!(module.get_type(accel).map(|ty| ty.is_handle()).unwrap_or(false));
    assert!(!module.get_type(ray_query).map(|ty| ty.is_handle()).unwrap_or(true));
    assert!(!module.get_type(pointer_to_image).map(|ty| ty.is_handle()).unwrap_or(true));
    assert!(!module.get_type(f32_ty).map(|ty| ty.is_handle()).unwrap_or(true));
}

#[test]
fn storage_format_wgsl_names_roundtrip() {
    let formats = [
        StorageFormat::R8Unorm,
        StorageFormat::R8Snorm,
        StorageFormat::R8Uint,
        StorageFormat::R8Sint,
        StorageFormat::R16Uint,
        StorageFormat::R16Sint,
        StorageFormat::R16Float,
        StorageFormat::Rg8Unorm,
        StorageFormat::Rg8Snorm,
        StorageFormat::Rg8Uint,
        StorageFormat::Rg8Sint,
        StorageFormat::R32Uint,
        StorageFormat::R32Sint,
        StorageFormat::R32Float,
        StorageFormat::Rg16Uint,
        StorageFormat::Rg16Sint,
        StorageFormat::Rg16Float,
        StorageFormat::Rgba8Unorm,
        StorageFormat::Rgba8Snorm,
        StorageFormat::Rgba8Uint,
        StorageFormat::Rgba8Sint,
        StorageFormat::Bgra8Unorm,
        StorageFormat::Rgb10a2Uint,
        StorageFormat::Rgb10a2Unorm,
        StorageFormat::Rg11b10Ufloat,
        StorageFormat::R64Uint,
        StorageFormat::Rg32Uint,
        StorageFormat::Rg32Sint,
        StorageFormat::Rg32Float,
        StorageFormat::Rgba16Uint,
        StorageFormat::Rgba16Sint,
        StorageFormat::Rgba16Float,
        StorageFormat::Rgba32Uint,
        StorageFormat::Rgba32Sint,
        StorageFormat::Rgba32Float,
        StorageFormat::R16Unorm,
        StorageFormat::R16Snorm,
        StorageFormat::Rg16Unorm,
        StorageFormat::Rg16Snorm,
        StorageFormat::Rgba16Unorm,
        StorageFormat::Rgba16Snorm,
    ];
    assert_eq!(formats.len(), 41);
    let mut i = 0;
    while i < formats.len() {
        let format = formats[i];
        let name = format.wgsl_name();
        assert_eq!(
            StorageFormat::from_wgsl_name(name),
            Some(format),
            "roundtrip failed for {}",
            name
        );
        i += 1;
    }
    assert_eq!(StorageFormat::Rgba8Unorm.wgsl_name(), "rgba8unorm");
    assert_eq!(StorageFormat::Rg11b10Ufloat.wgsl_name(), "rg11b10ufloat");
    assert_eq!(StorageFormat::from_wgsl_name("rgba8unorm"), Some(StorageFormat::Rgba8Unorm));
    assert_eq!(StorageFormat::from_wgsl_name("nope"), None);
    assert_eq!(StorageFormat::from_wgsl_name("RGBA8UNORM"), None);
    assert_eq!(StorageFormat::from_wgsl_name("f32"), None);
}

// ===========================================================================
// Bindings, builtins, interpolation and flag-like helpers
// ===========================================================================

#[test]
fn binding_constructors_and_accessors() {
    let plain = Binding::location(3);
    match &plain {
        Binding::Location {
            location,
            interpolation,
            sampling,
            blend_src,
        } => {
            assert_eq!(*location, 3);
            assert_eq!(*interpolation, None);
            assert_eq!(*sampling, None);
            assert_eq!(*blend_src, None);
        }
        other => panic!("expected a location binding, got {:?}", other),
    }

    let builtin = Binding::built_in(BuiltIn::Position { invariant: true });
    assert_eq!(builtin, Binding::BuiltIn(BuiltIn::Position { invariant: true }));
    assert_ne!(builtin, Binding::built_in(BuiltIn::Position { invariant: false }));

    let interpolated = Binding::Location {
        location: 0,
        interpolation: Some(Interpolation::Perspective),
        sampling: Some(Sampling::Center),
        blend_src: Some(1),
    };
    match &interpolated {
        Binding::Location {
            location,
            interpolation,
            sampling,
            blend_src,
        } => {
            assert_eq!(*location, 0);
            assert_eq!(*interpolation, Some(Interpolation::Perspective));
            assert_eq!(*sampling, Some(Sampling::Center));
            assert_eq!(*blend_src, Some(1));
        }
        other => panic!("expected a location binding, got {:?}", other),
    }

    let arg = FunctionArgument::new(Some("position"), TypeHandle::new(2))
        .with_binding(Binding::location(0));
    assert_eq!(arg.name.as_deref(), Some("position"));
    assert_eq!(arg.ty, TypeHandle::new(2));
    assert_eq!(arg.binding, Some(Binding::location(0)));

    let result = FunctionResult::new(TypeHandle::new(3))
        .with_binding(Binding::built_in(BuiltIn::Position { invariant: false }));
    assert_eq!(result.ty, TypeHandle::new(3));
    assert_eq!(
        result.binding,
        Some(Binding::built_in(BuiltIn::Position { invariant: false }))
    );
}

#[test]
fn builtin_interpolation_sampling_and_stage_names() {
    let builtins = [
        BuiltIn::PrimitiveIndex,
        BuiltIn::Position { invariant: false },
        BuiltIn::Position { invariant: true },
        BuiltIn::VertexIndex,
        BuiltIn::InstanceIndex,
        BuiltIn::FrontFacing,
        BuiltIn::FragDepth,
        BuiltIn::PointCoord,
        BuiltIn::SampleIndex,
        BuiltIn::SampleMask,
        BuiltIn::ClipDistances,
        BuiltIn::CullDistance,
        BuiltIn::GlobalInvocationId,
        BuiltIn::LocalInvocationId,
        BuiltIn::LocalInvocationIndex,
        BuiltIn::WorkGroupId,
        BuiltIn::NumWorkGroups,
        BuiltIn::SubgroupSize,
        BuiltIn::SubgroupInvocationId,
        BuiltIn::SubgroupId,
        BuiltIn::NumSubgroups,
    ];
    assert_eq!(builtins.len(), 21);
    assert_eq!(BuiltIn::PrimitiveIndex.wgsl_name(), "primitive_index");
    assert_eq!(BuiltIn::Position { invariant: true }.wgsl_name(), "position");
    assert_eq!(BuiltIn::Position { invariant: false }.wgsl_name(), "position");
    assert_eq!(BuiltIn::VertexIndex.wgsl_name(), "vertex_index");
    assert_eq!(BuiltIn::InstanceIndex.wgsl_name(), "instance_index");
    assert_eq!(BuiltIn::FrontFacing.wgsl_name(), "front_facing");
    assert_eq!(BuiltIn::FragDepth.wgsl_name(), "frag_depth");
    assert_eq!(BuiltIn::PointCoord.wgsl_name(), "point_coord");
    assert_eq!(BuiltIn::SampleIndex.wgsl_name(), "sample_index");
    assert_eq!(BuiltIn::SampleMask.wgsl_name(), "sample_mask");
    assert_eq!(BuiltIn::ClipDistances.wgsl_name(), "clip_distances");
    assert_eq!(BuiltIn::CullDistance.wgsl_name(), "cull_distance");
    assert_eq!(BuiltIn::GlobalInvocationId.wgsl_name(), "global_invocation_id");
    assert_eq!(BuiltIn::LocalInvocationId.wgsl_name(), "local_invocation_id");
    assert_eq!(BuiltIn::LocalInvocationIndex.wgsl_name(), "local_invocation_index");
    assert_eq!(BuiltIn::WorkGroupId.wgsl_name(), "workgroup_id");
    assert_eq!(BuiltIn::NumWorkGroups.wgsl_name(), "num_workgroups");
    assert_eq!(BuiltIn::SubgroupSize.wgsl_name(), "subgroup_size");
    assert_eq!(BuiltIn::SubgroupInvocationId.wgsl_name(), "subgroup_invocation_id");
    assert_eq!(BuiltIn::SubgroupId.wgsl_name(), "subgroup_id");
    assert_eq!(BuiltIn::NumSubgroups.wgsl_name(), "num_subgroups");
    let mut i = 0;
    while i < builtins.len() {
        assert!(!builtins[i].wgsl_name().is_empty());
        i += 1;
    }

    assert_eq!(Interpolation::Perspective.wgsl_name(), "perspective");
    assert_eq!(Interpolation::Linear.wgsl_name(), "linear");
    assert_eq!(Interpolation::Flat.wgsl_name(), "flat");
    assert_eq!(Interpolation::PerVertex.wgsl_name(), "per_vertex");

    assert_eq!(Sampling::Center.wgsl_name(), "center");
    assert_eq!(Sampling::Centroid.wgsl_name(), "centroid");
    assert_eq!(Sampling::Sample.wgsl_name(), "sample");
    assert_eq!(Sampling::First.wgsl_name(), "first");
    assert_eq!(Sampling::Either.wgsl_name(), "either");

    assert_eq!(ShaderStage::Vertex.as_str(), "vertex");
    assert_eq!(ShaderStage::Fragment.as_str(), "fragment");
    assert_eq!(ShaderStage::Compute.as_str(), "compute");
}

#[test]
fn memory_decorations_and_barrier_helpers() {
    assert_eq!(MemoryDecorations::NONE.0, 0);
    let both = MemoryDecorations::COHERENT.union(MemoryDecorations::VOLATILE);
    assert!(both.contains(MemoryDecorations::COHERENT));
    assert!(both.contains(MemoryDecorations::VOLATILE));
    assert!(!MemoryDecorations::COHERENT.contains(MemoryDecorations::VOLATILE));
    assert_eq!(MemoryDecorations::default(), MemoryDecorations::NONE);

    assert_eq!(Barrier::empty(), Barrier::NONE);
    assert!(Barrier::NONE.is_empty());
    assert!(!Barrier::WORK_GROUP.is_empty());
    assert!(Barrier::WORK_GROUP.contains(Barrier::WORK_GROUP));
    assert!(!Barrier::WORK_GROUP.contains(Barrier::STORAGE));
    let workgroup_storage = Barrier::WORK_GROUP.union(Barrier::STORAGE);
    assert!(workgroup_storage.contains(Barrier::WORK_GROUP));
    assert!(workgroup_storage.contains(Barrier::STORAGE));
    assert!(Barrier::TEXTURE.union(Barrier::SUB_GROUP).contains(Barrier::TEXTURE));
    assert_eq!(Barrier::STORAGE.0, 1);
    assert_eq!(Barrier::WORK_GROUP.0, 2);
    assert_eq!(Barrier::SUB_GROUP.0, 4);
    assert_eq!(Barrier::TEXTURE.0, 8);
}

fn expr_at(function: &Function, index: u32) -> &Expression {
    match function.get_expression(ExpressionHandle::new(index)) {
        Some(expression) => expression,
        None => panic!("expression {} not found", index),
    }
}

// ===========================================================================
// Constants, overrides, global variables and locals
// ===========================================================================

#[test]
fn constant_initializer_uses_a_global_expression() {
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let two = module.add_global_expression(Expression::literal(Literal::F32(2.0)));
    let constant = module.add_constant(Constant::new(Some("TWO"), f32_ty, two));

    match module.get_constant(constant) {
        Some(value) => {
            assert_eq!(value.name.as_deref(), Some("TWO"));
            assert_eq!(value.ty, f32_ty);
            assert_eq!(value.init, two);
        }
        None => panic!("constant missing"),
    }
    assert_eq!(
        module.get_global_expression(two),
        Some(&Expression::literal(Literal::F32(2.0)))
    );
    assert_eq!(module.get_global_expression(ExpressionHandle::new(1)), None);
    assert_eq!(module.get_constant(ConstantHandle::new(1)), None);
    check_expression_arena(&module.global_expressions);
}

#[test]
fn composite_constants_are_global_expression_graphs() {
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let vec3_f32 = make_vector(&mut module, VectorSize::Tri, Scalar::F32);
    let array_f32_2 = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Constant(2),
        stride: 4,
    });

    // const COLOR: vec3<f32> = vec3<f32>(1.0, 0.0, 0.5);
    let one = module.add_global_expression(Expression::literal(Literal::F32(1.0)));
    let zero = module.add_global_expression(Expression::literal(Literal::F32(0.0)));
    let half = module.add_global_expression(Expression::literal(Literal::F32(0.5)));
    let color_init = module.add_global_expression(Expression::compose(
        vec3_f32,
        vec![one, zero, half],
    ));
    let color = module.add_constant(Constant::new(Some("COLOR"), vec3_f32, color_init));

    // const WEIGHTS: array<f32, 2> = array<f32, 2>(1.0, 0.5);
    let weights_init =
        module.add_global_expression(Expression::compose(array_f32_2, vec![one, half]));
    let weights = module.add_constant(Constant::new(Some("WEIGHTS"), array_f32_2, weights_init));

    match module.get_constant(color).map(|constant| &constant.init) {
        Some(handle) => assert_eq!(*handle, color_init),
        None => panic!("COLOR missing"),
    }
    match module.get_global_expression(color_init) {
        Some(Expression::Compose { ty, components }) => {
            assert_eq!(*ty, vec3_f32);
            assert_eq!(components.len(), 3);
            assert_eq!(components[0], one);
            assert_eq!(components[1], zero);
            assert_eq!(components[2], half);
        }
        other => panic!("expected a compose expression, got {:?}", other),
    }
    match module.get_global_expression(weights_init) {
        Some(Expression::Compose { ty, components }) => {
            assert_eq!(*ty, array_f32_2);
            assert_eq!(components.len(), 2);
            assert_eq!(components[0], one);
            assert_eq!(components[1], half);
        }
        other => panic!("expected a compose expression, got {:?}", other),
    }
    assert_eq!(module.get_constant(weights).map(|constant| constant.ty), Some(array_f32_2));
    assert_eq!(module.global_expressions.len(), 5);
    check_expression_arena(&module.global_expressions);
}

#[test]
fn override_defaults_ids_and_pending_array_sizes() {
    let mut module = Module::new();
    let u32_ty = make_scalar(&mut module, Scalar::U32);
    let f32_ty = make_scalar(&mut module, Scalar::F32);

    let default = module.add_global_expression(Expression::literal(Literal::U32(8)));
    let workgroup_size = module.add_override(
        Override::new(Some("WORKGROUP_SIZE"), u32_ty, Some(default)).with_id(7),
    );
    let unset = module.add_override(Override::new(Some("UNSET"), f32_ty, None));
    let scalar_default = module.add_global_expression(Expression::literal(Literal::F32(2.0)));

    match module.get_override(workgroup_size) {
        Some(over) => {
            assert_eq!(over.name.as_deref(), Some("WORKGROUP_SIZE"));
            assert_eq!(over.id, Some(7));
            assert_eq!(over.ty, u32_ty);
            assert_eq!(over.init, Some(default));
        }
        None => panic!("override missing"),
    }
    match module.get_override(unset) {
        Some(over) => {
            assert_eq!(over.name.as_deref(), Some("UNSET"));
            assert_eq!(over.id, None);
            assert_eq!(over.ty, f32_ty);
            assert_eq!(over.init, None);
        }
        None => panic!("override missing"),
    }
    assert_eq!(module.overrides.len(), 2);

    // A pending array size names the override handle; the override's default
    // is a global expression.
    let pending_array = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Pending(workgroup_size),
        stride: 4,
    });
    match module.type_inner(pending_array) {
        Some(TypeInner::Array { size, .. }) => {
            assert_eq!(*size, ArraySize::Pending(workgroup_size));
        }
        other => panic!("expected an array type, got {:?}", other),
    }

    // `Expression::Override` is the value reference used inside functions or
    // global expressions.
    let mut function = Function::new(Some("f"));
    let over_value = function.add_expression(Expression::override_value(workgroup_size));
    function.push_statement(Statement::Return { value: Some(over_value) });
    match expr_at(&function, 0) {
        Expression::Override(handle) => assert_eq!(*handle, workgroup_size),
        other => panic!("expected an override expression, got {:?}", other),
    }
    assert_eq!(scalar_default, ExpressionHandle::new(1));
    assert_eq!(
        module.get_global_expression(scalar_default),
        Some(&Expression::literal(Literal::F32(2.0)))
    );
    check_expression_arena(&module.global_expressions);
    check_expression_arena(&function.expressions);
}

#[test]
fn global_variable_builders_and_spaces() {
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let u32_ty = make_scalar(&mut module, Scalar::U32);
    let params_ty = module.add_named_type(
        "Params",
        TypeInner::Struct {
            members: vec![
                struct_member("scale", f32_ty, 0, 4, 4),
                struct_member("offset", f32_ty, 4, 4, 4),
            ],
            size: 8,
        },
    );
    let data_ty = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    let image_ty = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled {
            kind: ScalarKind::Float,
            multi: false,
        },
    });

    let params = module.add_global_variable(
        GlobalVariable::new(Some("params"), AddressSpace::Uniform, params_ty).with_binding(0, 0),
    );
    let data = module.add_global_variable(
        GlobalVariable::new(
            Some("data"),
            AddressSpace::Storage {
                access: StorageAccess::READ_WRITE,
            },
            data_ty,
        )
        .with_binding(0, 1),
    );
    let seed_init = module.add_global_expression(Expression::literal(Literal::U32(7)));
    let seed = module.add_global_variable(
        GlobalVariable::new(Some("seed"), AddressSpace::Private, u32_ty)
            .with_init(seed_init)
            .with_memory_decorations(MemoryDecorations::COHERENT),
    );
    let shared = module.add_global_variable(GlobalVariable::new(
        Some("shared"),
        AddressSpace::WorkGroup,
        f32_ty,
    ));
    let tex = module.add_global_variable(
        GlobalVariable::new(Some("tex"), AddressSpace::Handle, image_ty).with_binding(2, 3),
    );

    match module.get_global_variable(params) {
        Some(variable) => {
            assert_eq!(variable.name.as_deref(), Some("params"));
            assert_eq!(variable.space, AddressSpace::Uniform);
            assert_eq!(variable.binding, Some(ResourceBinding::new(0, 0)));
            assert_eq!(variable.ty, params_ty);
            assert_eq!(variable.init, None);
            assert_eq!(variable.memory_decorations, MemoryDecorations::NONE);
        }
        None => panic!("params missing"),
    }
    match module.get_global_variable(data) {
        Some(variable) => {
            assert_eq!(
                variable.space,
                AddressSpace::Storage {
                    access: StorageAccess::READ_WRITE
                }
            );
            assert_eq!(variable.binding, Some(ResourceBinding::new(0, 1)));
            assert_eq!(variable.ty, data_ty);
        }
        None => panic!("data missing"),
    }
    match module.get_global_variable(seed) {
        Some(variable) => {
            assert_eq!(variable.space, AddressSpace::Private);
            assert_eq!(variable.binding, None);
            assert_eq!(variable.init, Some(seed_init));
            assert!(variable.memory_decorations.contains(MemoryDecorations::COHERENT));
            assert!(!variable.memory_decorations.contains(MemoryDecorations::VOLATILE));
        }
        None => panic!("seed missing"),
    }
    match module.get_global_variable(shared) {
        Some(variable) => {
            assert_eq!(variable.space, AddressSpace::WorkGroup);
            assert_eq!(variable.binding, None);
            assert_eq!(variable.init, None);
        }
        None => panic!("shared missing"),
    }
    match module.get_global_variable(tex) {
        Some(variable) => {
            assert_eq!(variable.space, AddressSpace::Handle);
            assert_eq!(variable.binding, Some(ResourceBinding::new(2, 3)));
            assert_eq!(variable.ty, image_ty);
        }
        None => panic!("tex missing"),
    }
    assert_eq!(module.global_variables.len(), 5);
    assert_eq!(module.find_global_variable("params"), Some(params));
    assert_eq!(module.find_global_variable("tex"), Some(tex));
    assert_eq!(module.find_global_variable("missing"), None);
}

#[test]
fn local_variables_and_initializers() {
    let mut function = Function::new(Some("f"));
    let f32_ty = TypeHandle::new(0);
    let init = function.add_expression(Expression::f32(1.0));
    let acc = function.add_local_variable(LocalVariable::new(Some("acc"), f32_ty).with_init(init));
    let bare = function.add_local_variable(LocalVariable::new(None, f32_ty));

    assert_eq!(acc, LocalVariableHandle::new(0));
    assert_eq!(bare, LocalVariableHandle::new(1));
    assert_eq!(function.local_variables.len(), 2);
    match function.get_local_variable(acc) {
        Some(local) => {
            assert_eq!(local.name.as_deref(), Some("acc"));
            assert_eq!(local.ty, f32_ty);
            assert_eq!(local.init, Some(init));
        }
        None => panic!("local missing"),
    }
    match function.get_local_variable(bare) {
        Some(local) => {
            assert_eq!(local.name, None);
            assert_eq!(local.init, None);
        }
        None => panic!("local missing"),
    }
    assert_eq!(function.get_local_variable(LocalVariableHandle::new(9)), None);
    assert_eq!(function.local_variables.get(0).map(|local| local.name.as_deref()), Some(Some("acc")));
    assert_eq!(function.local_variables.get(2), None);
}

// ===========================================================================
// Functions and named expressions
// ===========================================================================

#[test]
fn function_helpers_and_named_expressions() {
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let u32_ty = make_scalar(&mut module, Scalar::U32);

    let mut function = Function::new(Some("shade"));
    assert!(function.arguments.is_empty());
    assert_eq!(function.result, None);
    assert_eq!(function.result_type(), None);

    let arg0 = function.add_argument(FunctionArgument::new(Some("color"), f32_ty));
    let arg1 = function.add_argument(FunctionArgument::new(Some("count"), u32_ty));
    assert_eq!(arg0, 0);
    assert_eq!(arg1, 1);
    assert_eq!(function.arguments.len(), 2);

    function.set_result(FunctionResult::new(f32_ty));
    assert_eq!(function.result_type(), Some(f32_ty));

    let color = function.add_expression(Expression::function_argument(0));
    let count = function.add_expression(Expression::function_argument(1));
    let lit = function.add_expression(Expression::f32(2.0));
    let sum = function.add_expression(Expression::binary(BinaryOperator::Add, color, lit));
    function.add_named_expression(sum, "sum");
    function.add_named_expression(color, "color");
    function.push_statement(Statement::return_value(sum));

    assert_eq!(function.get_argument(0).map(|arg| arg.name.as_deref()), Some(Some("color")));
    assert_eq!(function.get_argument(1).map(|arg| arg.ty), Some(u32_ty));
    assert_eq!(function.get_argument(2).map(|arg| arg.ty), None);
    assert_eq!(function.lookup_named_expression("sum"), Some(sum));
    assert_eq!(function.lookup_named_expression("color"), Some(color));
    assert_eq!(function.lookup_named_expression("missing"), None);
    assert_eq!(function.expression_name(sum), Some("sum"));
    assert_eq!(function.expression_name(color), Some("color"));
    assert_eq!(function.expression_name(count), None);
    assert_eq!(function.named_expressions.len(), 2);
    assert_eq!(
        function.named_expressions[0],
        NamedExpression {
            handle: sum,
            name: "sum".to_string()
        }
    );
    assert_eq!(function.get_expression(sum), Some(&Expression::binary(BinaryOperator::Add, color, lit)));
    assert_eq!(function.get_expression(ExpressionHandle::new(99)), None);
    assert_eq!(function.expressions.len(), 4);
    assert_eq!(
        function.body.get(0),
        Some(&Statement::Return { value: Some(sum) })
    );
    check_expression_arena(&function.expressions);
}

// ===========================================================================
// Expression graphs
// ===========================================================================

#[test]
fn expression_literal_arithmetic_math_and_cast_graph() {
    // fn compute(x: f32, n: i32) -> f32 {
    //     let y = x * 2.0 + 1.0;
    //     return sqrt(y + f32(n));
    // }
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let i32_ty = make_scalar(&mut module, Scalar::I32);

    let mut function = Function::new(Some("compute"));
    function.add_argument(FunctionArgument::new(Some("x"), f32_ty));
    function.add_argument(FunctionArgument::new(Some("n"), i32_ty));
    function.set_result(FunctionResult::new(f32_ty));

    let x = function.add_expression(Expression::function_argument(0));
    let two = function.add_expression(Expression::f32(2.0));
    let scaled = function.add_expression(Expression::binary(BinaryOperator::Multiply, x, two));
    let one = function.add_expression(Expression::f32(1.0));
    let biased = function.add_expression(Expression::binary(BinaryOperator::Add, scaled, one));
    let n = function.add_expression(Expression::function_argument(1));
    let n_float = function.add_expression(Expression::cast(n, Scalar::F32));
    let sum = function.add_expression(Expression::binary(BinaryOperator::Add, biased, n_float));
    let root = function.add_expression(Expression::math(MathFunction::Sqrt, sum));
    function.push_statement(Statement::return_value(root));

    assert_eq!(function.expressions.len(), 9);
    assert_eq!(expr_at(&function, 0), &Expression::FunctionArgument(0));
    assert_eq!(expr_at(&function, 1), &Expression::Literal(Literal::F32(2.0)));
    assert_eq!(
        expr_at(&function, 2),
        &Expression::Binary {
            op: BinaryOperator::Multiply,
            left: x,
            right: two
        }
    );
    assert_eq!(
        expr_at(&function, 4),
        &Expression::Binary {
            op: BinaryOperator::Add,
            left: scaled,
            right: one
        }
    );
    assert_eq!(expr_at(&function, 5), &Expression::FunctionArgument(1));
    assert_eq!(
        expr_at(&function, 6),
        &Expression::As {
            expr: n,
            target: Scalar::F32
        }
    );
    assert_eq!(
        expr_at(&function, 7),
        &Expression::Binary {
            op: BinaryOperator::Add,
            left: biased,
            right: n_float
        }
    );
    assert_eq!(
        expr_at(&function, 8),
        &Expression::Math {
            fun: MathFunction::Sqrt,
            arg: sum,
            arg1: None,
            arg2: None,
            arg3: None
        }
    );
    check_expression_arena(&function.expressions);
    assert_eq!(function.body.get(0), Some(&Statement::return_value(root)));
}

#[test]
fn expression_composites_access_swizzle_splat_zero_and_array_length() {
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let u32_ty = make_scalar(&mut module, Scalar::U32);
    let i32_ty = make_scalar(&mut module, Scalar::I32);
    let vec4_f32 = make_vector(&mut module, VectorSize::Quad, Scalar::F32);
    let array_f32_4 = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Constant(4),
        stride: 4,
    });
    let runtime_array_f32 = module.add_unnamed_type(TypeInner::Array {
        base: f32_ty,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    let data = module.add_global_variable(
        GlobalVariable::new(
            Some("data"),
            AddressSpace::Storage {
                access: StorageAccess::READ_WRITE,
            },
            runtime_array_f32,
        )
        .with_binding(0, 0),
    );

    let mut function = Function::new(Some("composites"));
    function.set_result(FunctionResult::new(f32_ty));

    let one = function.add_expression(Expression::f32(1.0));
    let two = function.add_expression(Expression::f32(2.0));
    let three = function.add_expression(Expression::f32(3.0));
    let four = function.add_expression(Expression::f32(4.0));
    let vector = function.add_expression(Expression::compose(
        vec4_f32,
        vec![one, two, three, four],
    ));
    let first = function.add_expression(Expression::access_index(vector, 0));
    let index = function.add_expression(Expression::i32(2));
    let dynamic_component = function.add_expression(Expression::access(vector, index));
    let xy = function.add_expression(Expression::swizzle(
        VectorSize::Bi,
        vector,
        [
            SwizzleComponent::X,
            SwizzleComponent::Y,
            SwizzleComponent::Z,
            SwizzleComponent::Y,
        ],
    ));
    let splat = function.add_expression(Expression::splat(VectorSize::Tri, one));
    let zero_vector = function.add_expression(Expression::zero_value(vec4_f32));
    let array_value = function.add_expression(Expression::compose(
        array_f32_4,
        vec![one, two, three, four],
    ));
    let known_element = function.add_expression(Expression::access_index(array_value, 2));
    let dynamic_element = function.add_expression(Expression::access(array_value, index));
    let data_pointer = function.add_expression(Expression::global_variable(data));
    let length = function.add_expression(Expression::array_length(data_pointer));
    let element_pointer = function.add_expression(Expression::access(data_pointer, index));
    let loaded = function.add_expression(Expression::load(element_pointer));
    let bits = function.add_expression(Expression::bitcast(one, u32_ty));
    function.push_statement(Statement::return_value(loaded));

    assert_eq!(vector, ExpressionHandle::new(4));
    assert_eq!(first, ExpressionHandle::new(5));
    assert_eq!(index, ExpressionHandle::new(6));
    assert_eq!(dynamic_component, ExpressionHandle::new(7));
    assert_eq!(xy, ExpressionHandle::new(8));
    assert_eq!(splat, ExpressionHandle::new(9));
    assert_eq!(zero_vector, ExpressionHandle::new(10));
    assert_eq!(array_value, ExpressionHandle::new(11));
    assert_eq!(known_element, ExpressionHandle::new(12));
    assert_eq!(dynamic_element, ExpressionHandle::new(13));
    assert_eq!(data_pointer, ExpressionHandle::new(14));
    assert_eq!(length, ExpressionHandle::new(15));
    assert_eq!(element_pointer, ExpressionHandle::new(16));
    assert_eq!(loaded, ExpressionHandle::new(17));
    assert_eq!(bits, ExpressionHandle::new(18));

    match expr_at(&function, 4) {
        Expression::Compose { ty, components } => {
            assert_eq!(*ty, vec4_f32);
            assert_eq!(components.len(), 4);
            assert_eq!(components[0], one);
            assert_eq!(components[3], four);
        }
        other => panic!("expected a compose expression, got {:?}", other),
    }
    assert_eq!(
        expr_at(&function, 5),
        &Expression::AccessIndex {
            base: vector,
            index: 0
        }
    );
    assert_eq!(
        expr_at(&function, 7),
        &Expression::Access {
            base: vector,
            index
        }
    );
    match expr_at(&function, 8) {
        Expression::Swizzle { size, vector: source, pattern } => {
            assert_eq!(*size, VectorSize::Bi);
            assert_eq!(*source, vector);
            assert_eq!(pattern[0], SwizzleComponent::X);
            assert_eq!(pattern[1], SwizzleComponent::Y);
            assert_eq!(pattern[2], SwizzleComponent::Z);
            assert_eq!(pattern[3], SwizzleComponent::Y);
        }
        other => panic!("expected a swizzle expression, got {:?}", other),
    }
    assert_eq!(
        expr_at(&function, 9),
        &Expression::Splat {
            size: VectorSize::Tri,
            value: one
        }
    );
    assert_eq!(expr_at(&function, 10), &Expression::ZeroValue(vec4_f32));
    assert_eq!(
        expr_at(&function, 12),
        &Expression::AccessIndex {
            base: array_value,
            index: 2
        }
    );
    assert_eq!(
        expr_at(&function, 13),
        &Expression::Access {
            base: array_value,
            index
        }
    );
    assert_eq!(expr_at(&function, 14), &Expression::GlobalVariable(data));
    assert_eq!(expr_at(&function, 15), &Expression::ArrayLength(data_pointer));
    assert_eq!(
        expr_at(&function, 16),
        &Expression::Access {
            base: data_pointer,
            index
        }
    );
    assert_eq!(expr_at(&function, 17), &Expression::Load { pointer: element_pointer });
    assert_eq!(
        expr_at(&function, 18),
        &Expression::Bitcast {
            expr: one,
            ty: u32_ty
        }
    );
    assert_eq!(expr_at(&function, 6), &Expression::Literal(Literal::I32(2)));
    // The bitcast is valid for f32 -> u32 (same width); the i32 type exists
    // for the dynamic index expression.
    assert_eq!(scalar_of(&module, i32_ty), Scalar::I32);
    check_expression_arena(&function.expressions);
}

#[test]
fn expression_derivative_relational_select_and_math_arities() {
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let u32_ty = make_scalar(&mut module, Scalar::U32);
    let _bool_ty = make_scalar(&mut module, Scalar::BOOL);

    let mut function = Function::new(Some("shade"));
    function.add_argument(FunctionArgument::new(Some("color"), f32_ty));
    function.add_argument(FunctionArgument::new(Some("flag"), TypeHandle(2)));
    function.add_argument(FunctionArgument::new(Some("bits"), u32_ty));
    function.set_result(FunctionResult::new(f32_ty));

    let color = function.add_expression(Expression::function_argument(0));
    let flag = function.add_expression(Expression::function_argument(1));
    let zero = function.add_expression(Expression::f32(0.0));
    let one = function.add_expression(Expression::f32(1.0));
    let positive = function.add_expression(Expression::binary(
        BinaryOperator::Greater,
        color,
        zero,
    ));
    let clamped = function.add_expression(Expression::select(positive, one, zero));
    let dx = function.add_expression(Expression::derivative(
        DerivativeAxis::X,
        DerivativeControl::Fine,
        color,
    ));
    let magnitudes = function.add_expression(Expression::math(MathFunction::Abs, dx));
    let minimum = function.add_expression(Expression::math2(MathFunction::Min, clamped, one));
    let clamped_range = function.add_expression(Expression::math3(
        MathFunction::Clamp,
        minimum,
        zero,
        one,
    ));
    let mixed = function.add_expression(Expression::math3(
        MathFunction::Mix,
        color,
        one,
        zero,
    ));
    let is_nan = function.add_expression(Expression::relational(
        RelationalFunction::IsNan,
        color,
    ));
    let any_flag = function.add_expression(Expression::relational(
        RelationalFunction::Any,
        flag,
    ));
    let bits = function.add_expression(Expression::function_argument(2));
    let offset = function.add_expression(Expression::u32(0));
    let count = function.add_expression(Expression::u32(1));
    let new_bits = function.add_expression(Expression::u32(1));
    let inserted = function.add_expression(Expression::math4(
        MathFunction::InsertBits,
        bits,
        new_bits,
        offset,
        count,
    ));
    function.push_statement(Statement::return_value(inserted));

    assert_eq!(magnitudes, ExpressionHandle::new(7));
    assert_eq!(clamped_range, ExpressionHandle::new(9));
    assert_eq!(mixed, ExpressionHandle::new(10));
    assert_eq!(is_nan, ExpressionHandle::new(11));
    assert_eq!(any_flag, ExpressionHandle::new(12));
    assert_eq!(inserted, ExpressionHandle::new(17));

    match expr_at(&function, 4) {
        Expression::Binary { op, left, right } => {
            assert_eq!(*op, BinaryOperator::Greater);
            assert_eq!(*left, color);
            assert_eq!(*right, zero);
        }
        other => panic!("expected a comparison, got {:?}", other),
    }
    assert_eq!(
        expr_at(&function, 5),
        &Expression::Select {
            condition: positive,
            accept: one,
            reject: zero
        }
    );
    assert_eq!(
        expr_at(&function, 6),
        &Expression::Derivative {
            axis: DerivativeAxis::X,
            ctrl: DerivativeControl::Fine,
            expr: color
        }
    );
    assert_eq!(
        expr_at(&function, 7),
        &Expression::Math {
            fun: MathFunction::Abs,
            arg: dx,
            arg1: None,
            arg2: None,
            arg3: None
        }
    );
    assert_eq!(
        expr_at(&function, 8),
        &Expression::Math {
            fun: MathFunction::Min,
            arg: clamped,
            arg1: Some(one),
            arg2: None,
            arg3: None
        }
    );
    assert_eq!(
        expr_at(&function, 9),
        &Expression::Math {
            fun: MathFunction::Clamp,
            arg: minimum,
            arg1: Some(zero),
            arg2: Some(one),
            arg3: None
        }
    );
    match expr_at(&function, 10) {
        Expression::Math { fun, arg, arg1, arg2, .. } => {
            assert_eq!(*fun, MathFunction::Mix);
            assert_eq!(*arg, color);
            assert_eq!(*arg1, Some(one));
            assert_eq!(*arg2, Some(zero));
        }
        other => panic!("expected a math expression, got {:?}", other),
    }
    assert_eq!(
        expr_at(&function, 11),
        &Expression::Relational {
            fun: RelationalFunction::IsNan,
            argument: color
        }
    );
    assert_eq!(
        expr_at(&function, 12),
        &Expression::Relational {
            fun: RelationalFunction::Any,
            argument: flag
        }
    );
    assert_eq!(
        expr_at(&function, 17),
        &Expression::Math {
            fun: MathFunction::InsertBits,
            arg: bits,
            arg1: Some(new_bits),
            arg2: Some(offset),
            arg3: Some(count)
        }
    );
    check_expression_arena(&function.expressions);
}

#[test]
fn swizzle_component_helpers() {
    assert_eq!(SwizzleComponent::X.index(), 0);
    assert_eq!(SwizzleComponent::Y.index(), 1);
    assert_eq!(SwizzleComponent::Z.index(), 2);
    assert_eq!(SwizzleComponent::W.index(), 3);
    assert_eq!(SwizzleComponent::X.as_char(), 'x');
    assert_eq!(SwizzleComponent::Y.as_char(), 'y');
    assert_eq!(SwizzleComponent::Z.as_char(), 'z');
    assert_eq!(SwizzleComponent::W.as_char(), 'w');
    assert_eq!(SwizzleComponent::from_char('x'), Some(SwizzleComponent::X));
    assert_eq!(SwizzleComponent::from_char('y'), Some(SwizzleComponent::Y));
    assert_eq!(SwizzleComponent::from_char('z'), Some(SwizzleComponent::Z));
    assert_eq!(SwizzleComponent::from_char('w'), Some(SwizzleComponent::W));
    assert_eq!(SwizzleComponent::from_char('q'), None);
    assert_eq!(SwizzleComponent::from_char('X'), None);
    assert_eq!(SwizzleComponent::from_index(0), Some(SwizzleComponent::X));
    assert_eq!(SwizzleComponent::from_index(3), Some(SwizzleComponent::W));
    assert_eq!(SwizzleComponent::from_index(4), None);
    assert!(SwizzleComponent::X < SwizzleComponent::W);
}

// ===========================================================================
// Statement graphs
// ===========================================================================

#[test]
fn function_with_if_else_store_load_and_return() {
    // fn bump(cond: bool, x: f32) -> f32 {
    //     var acc: f32 = 0.0;
    //     if (cond) { acc = x + 1.0; } else { acc = x - 1.0; }
    //     return acc;
    // }
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let bool_ty = make_scalar(&mut module, Scalar::BOOL);

    let mut function = Function::new(Some("bump"));
    function.add_argument(FunctionArgument::new(Some("cond"), bool_ty));
    function.add_argument(FunctionArgument::new(Some("x"), f32_ty));
    function.set_result(FunctionResult::new(f32_ty));

    let zero = function.add_expression(Expression::f32(0.0)); // 0
    let acc = function.add_local_variable(LocalVariable::new(Some("acc"), f32_ty).with_init(zero));
    let cond = function.add_expression(Expression::function_argument(0)); // 1
    let x = function.add_expression(Expression::function_argument(1)); // 2
    let one = function.add_expression(Expression::f32(1.0)); // 3
    let plus = function.add_expression(Expression::binary(BinaryOperator::Add, x, one)); // 4
    let minus = function.add_expression(Expression::binary(BinaryOperator::Subtract, x, one)); // 5
    let acc_ptr = function.add_expression(Expression::local_variable(acc)); // 6
    let load_acc = function.add_expression(Expression::load(acc_ptr)); // 7

    function.push_statement(Statement::if_else(
        cond,
        Block::from_vec(vec![Statement::store(acc_ptr, plus)]),
        Block::from_vec(vec![Statement::store(acc_ptr, minus)]),
    ));
    function.push_statement(Statement::return_value(load_acc));

    assert_eq!(acc, LocalVariableHandle::new(0));
    assert_eq!(
        function.get_local_variable(acc).map(|local| local.init),
        Some(Some(zero))
    );
    assert_eq!(expr_at(&function, 0), &Expression::Literal(Literal::F32(0.0)));
    assert_eq!(expr_at(&function, 1), &Expression::FunctionArgument(0));
    assert_eq!(expr_at(&function, 2), &Expression::FunctionArgument(1));
    assert_eq!(
        expr_at(&function, 4),
        &Expression::Binary {
            op: BinaryOperator::Add,
            left: x,
            right: one
        }
    );
    assert_eq!(
        expr_at(&function, 5),
        &Expression::Binary {
            op: BinaryOperator::Subtract,
            left: x,
            right: one
        }
    );
    assert_eq!(expr_at(&function, 6), &Expression::LocalVariable(acc));
    assert_eq!(expr_at(&function, 7), &Expression::Load { pointer: acc_ptr });

    assert_eq!(function.body.len(), 2);
    match function.body.get(0) {
        Some(Statement::If { condition, accept, reject }) => {
            assert_eq!(*condition, cond);
            assert_eq!(accept.len(), 1);
            assert_eq!(reject.len(), 1);
            assert_eq!(accept.get(0), Some(&Statement::store(acc_ptr, plus)));
            assert_eq!(reject.get(0), Some(&Statement::store(acc_ptr, minus)));
        }
        other => panic!("expected an if statement, got {:?}", other),
    }
    assert_eq!(
        function.body.get(1),
        Some(&Statement::Return { value: Some(load_acc) })
    );
    check_expression_arena(&function.expressions);
}

#[test]
fn function_with_loop_continuing_and_break_if() {
    // var i: i32 = 0;
    // loop {
    //     if (i >= 4) { break; }
    //     i = i + 1;
    //     continue;
    //     continuing { i = i + 1; break if i >= 10; }
    // }
    let mut module = Module::new();
    let i32_ty = make_scalar(&mut module, Scalar::I32);

    let mut function = Function::new(Some("count"));
    function.set_result(FunctionResult::new(i32_ty));

    let zero = function.add_expression(Expression::i32(0)); // 0
    let i_local =
        function.add_local_variable(LocalVariable::new(Some("i"), i32_ty).with_init(zero));
    let i_ptr = function.add_expression(Expression::local_variable(i_local)); // 1
    let i_load_guard = function.add_expression(Expression::load(i_ptr)); // 2
    let one = function.add_expression(Expression::i32(1)); // 3
    let incremented = function.add_expression(Expression::binary(BinaryOperator::Add, i_load_guard, one)); // 4
    let four = function.add_expression(Expression::i32(4)); // 5
    let leave_guard = function.add_expression(Expression::binary(
        BinaryOperator::GreaterEqual,
        i_load_guard,
        four,
    )); // 6
    let ten = function.add_expression(Expression::i32(10)); // 7
    let i_load_break = function.add_expression(Expression::load(i_ptr)); // 8
    let break_if = function.add_expression(Expression::binary(
        BinaryOperator::GreaterEqual,
        i_load_break,
        ten,
    )); // 9

    let mut body = Block::new();
    body.push(Statement::if_else(
        leave_guard,
        Block::from_vec(vec![Statement::Break]),
        Block::new(),
    ));
    body.push(Statement::store(i_ptr, incremented));
    body.push(Statement::Continue);
    let continuing = Block::from_vec(vec![Statement::store(i_ptr, incremented)]);
    let loop_statement = Statement::Loop {
        body,
        continuing,
        break_if: Some(break_if),
    };
    function.push_statement(loop_statement);
    function.push_statement(Statement::return_value(i_load_guard));

    match function.body.get(0) {
        Some(Statement::Loop { body, continuing, break_if: Some(condition) }) => {
            assert_eq!(*condition, break_if);
            assert_eq!(body.len(), 3);
            match body.get(0) {
                Some(Statement::If { condition, accept, reject }) => {
                    assert_eq!(*condition, leave_guard);
                    assert_eq!(accept.get(0), Some(&Statement::Break));
                    assert!(reject.is_empty());
                }
                other => panic!("expected a guard if, got {:?}", other),
            }
            assert_eq!(body.get(1), Some(&Statement::store(i_ptr, incremented)));
            assert_eq!(body.get(2), Some(&Statement::Continue));
            assert_eq!(continuing.len(), 1);
            assert_eq!(continuing.get(0), Some(&Statement::store(i_ptr, incremented)));
        }
        other => panic!("expected a loop statement, got {:?}", other),
    }
    assert_eq!(
        function.body.get(1),
        Some(&Statement::return_value(i_load_guard))
    );
    assert_eq!(expr_at(&function, 4), &Expression::Binary {
        op: BinaryOperator::Add,
        left: i_load_guard,
        right: one,
    });
    assert_eq!(expr_at(&function, 9), &Expression::Binary {
        op: BinaryOperator::GreaterEqual,
        left: i_load_break,
        right: ten,
    });
    assert_eq!(i_ptr, ExpressionHandle::new(1));
    check_expression_arena(&function.expressions);
}

#[test]
fn function_with_switch_cases_and_fallthrough() {
    // fn classify(x: i32) -> f32 {
    //     var result: f32 = 0.0;
    //     switch (x) {
    //         case 0: { result = 1.0; }
    //         case 1: { /* fall through */ }
    //         case 2: { result = 2.0; }
    //         default: { result = 3.0; }
    //     }
    //     return result;
    // }
    let mut module = Module::new();
    let i32_ty = make_scalar(&mut module, Scalar::I32);
    let f32_ty = make_scalar(&mut module, Scalar::F32);

    let mut function = Function::new(Some("classify"));
    function.add_argument(FunctionArgument::new(Some("x"), i32_ty));
    function.set_result(FunctionResult::new(f32_ty));

    let selector = function.add_expression(Expression::function_argument(0)); // 0
    let zero = function.add_expression(Expression::f32(0.0)); // 1
    let result_local =
        function.add_local_variable(LocalVariable::new(Some("result"), f32_ty).with_init(zero));
    let result_ptr = function.add_expression(Expression::local_variable(result_local)); // 2
    let one = function.add_expression(Expression::f32(1.0)); // 3
    let two = function.add_expression(Expression::f32(2.0)); // 4
    let three = function.add_expression(Expression::f32(3.0)); // 5
    let result_load = function.add_expression(Expression::load(result_ptr)); // 6

    let case0 = SwitchCase::new(
        SwitchValue::I32(0),
        Block::from_vec(vec![Statement::store(result_ptr, one)]),
    );
    let case1 = SwitchCase {
        value: SwitchValue::I32(1),
        body: Block::new(),
        fall_through: true,
    };
    let case2 = SwitchCase::new(
        SwitchValue::I32(2),
        Block::from_vec(vec![Statement::store(result_ptr, two)]),
    );
    let default_case = SwitchCase::new(
        SwitchValue::Default,
        Block::from_vec(vec![Statement::store(result_ptr, three)]),
    );

    assert!(!case0.fall_through);
    assert!(case1.fall_through);
    assert!(SwitchValue::Default.is_default());
    assert!(!SwitchValue::I32(0).is_default());
    assert!(!SwitchValue::U32(0).is_default());

    function.push_statement(Statement::Switch {
        selector,
        cases: vec![case0, case1, case2, default_case],
    });
    function.push_statement(Statement::return_value(result_load));

    match function.body.get(0) {
        Some(Statement::Switch { selector: sel, cases }) => {
            assert_eq!(*sel, selector);
            assert_eq!(cases.len(), 4);
            assert_eq!(cases[0].value, SwitchValue::I32(0));
            assert_eq!(cases[0].body.get(0), Some(&Statement::store(result_ptr, one)));
            assert!(!cases[0].fall_through);
            assert!(cases[1].body.is_empty());
            assert!(cases[1].fall_through);
            assert_eq!(cases[2].value, SwitchValue::I32(2));
            assert_eq!(cases[2].body.get(0), Some(&Statement::store(result_ptr, two)));
            assert_eq!(cases[3].value, SwitchValue::Default);
            assert_eq!(cases[3].body.get(0), Some(&Statement::store(result_ptr, three)));
        }
        other => panic!("expected a switch statement, got {:?}", other),
    }
    assert_eq!(function.body.get(1), Some(&Statement::return_value(result_load)));
    assert_eq!(expr_at(&function, 0), &Expression::FunctionArgument(0));
    assert_eq!(expr_at(&function, 6), &Expression::Load { pointer: result_ptr });
    check_expression_arena(&function.expressions);
}

#[test]
fn function_with_atomic_barrier_and_workgroup_uniform_load() {
    // @group(0) @binding(0) var<storage, read_write> counter: atomic<u32>;
    // var<workgroup> shared: f32;
    // fn touch() -> f32 {
    //     let old = atomicAdd(&counter, 1u);
    //     workgroupBarrier();
    //     storageBarrier();
    //     return workgroupUniformLoad(&shared);
    // }
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let u32_ty = make_scalar(&mut module, Scalar::U32);
    let bool_ty = make_scalar(&mut module, Scalar::BOOL);
    let atomic_u32 = module.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
    let pair_ty = module.add_named_type(
        "AtomicCompareExchangeResult",
        TypeInner::Struct {
            members: vec![
                struct_member("old_value", u32_ty, 0, 4, 4),
                struct_member("exchanged", bool_ty, 4, 4, 4),
            ],
            size: 8,
        },
    );

    let counter = module.add_global_variable(
        GlobalVariable::new(
            Some("counter"),
            AddressSpace::Storage {
                access: StorageAccess::READ_WRITE_ATOMIC,
            },
            atomic_u32,
        )
        .with_binding(0, 0),
    );
    let shared = module.add_global_variable(GlobalVariable::new(
        Some("shared"),
        AddressSpace::WorkGroup,
        f32_ty,
    ));

    let mut touch = Function::new(Some("touch"));
    touch.set_result(FunctionResult::new(f32_ty));
    let old_local = touch.add_local_variable(LocalVariable::new(Some("old"), u32_ty));

    let counter_ptr = touch.add_expression(Expression::global_variable(counter)); // 0
    let one = touch.add_expression(Expression::u32(1)); // 1
    let atomic_result = touch.add_expression(Expression::atomic_result(u32_ty, false)); // 2
    let old_ptr = touch.add_expression(Expression::local_variable(old_local)); // 3
    let shared_ptr = touch.add_expression(Expression::global_variable(shared)); // 4
    let uniform_result = touch.add_expression(Expression::workgroup_uniform_load_result(f32_ty)); // 5
    let load_old = touch.add_expression(Expression::load(old_ptr)); // 6

    touch.push_statement(Statement::Atomic {
        pointer: counter_ptr,
        fun: AtomicFunction::Add,
        value: one,
        result: Some(atomic_result),
    });
    touch.push_statement(Statement::store(old_ptr, atomic_result));
    touch.push_statement(Statement::ControlBarrier(Barrier::WORK_GROUP));
    touch.push_statement(Statement::MemoryBarrier(Barrier::STORAGE));
    touch.push_statement(Statement::ControlBarrier(
        Barrier::WORK_GROUP
            .union(Barrier::STORAGE)
            .union(Barrier::TEXTURE),
    ));
    touch.push_statement(Statement::WorkGroupUniformLoad {
        pointer: shared_ptr,
        result: uniform_result,
    });
    touch.push_statement(Statement::return_value(uniform_result));

    match touch.body.get(0) {
        Some(Statement::Atomic { pointer, fun, value, result }) => {
            assert_eq!(*pointer, counter_ptr);
            assert_eq!(*fun, AtomicFunction::Add);
            assert_eq!(*value, one);
            assert_eq!(*result, Some(atomic_result));
        }
        other => panic!("expected an atomic statement, got {:?}", other),
    }
    assert_eq!(
        touch.body.get(1),
        Some(&Statement::store(old_ptr, atomic_result))
    );
    assert_eq!(touch.body.get(2), Some(&Statement::ControlBarrier(Barrier::WORK_GROUP)));
    assert_eq!(touch.body.get(3), Some(&Statement::MemoryBarrier(Barrier::STORAGE)));
    match touch.body.get(4) {
        Some(Statement::ControlBarrier(flags)) => {
            assert!(flags.contains(Barrier::WORK_GROUP));
            assert!(flags.contains(Barrier::STORAGE));
            assert!(flags.contains(Barrier::TEXTURE));
            assert!(!flags.contains(Barrier::SUB_GROUP));
        }
        other => panic!("expected a control barrier, got {:?}", other),
    }
    match touch.body.get(5) {
        Some(Statement::WorkGroupUniformLoad { pointer, result }) => {
            assert_eq!(*pointer, shared_ptr);
            assert_eq!(*result, uniform_result);
        }
        other => panic!("expected a workgroup uniform load, got {:?}", other),
    }
    assert_eq!(
        touch.body.get(6),
        Some(&Statement::return_value(uniform_result))
    );
    assert_eq!(expr_at(&touch, 0), &Expression::GlobalVariable(counter));
    assert_eq!(expr_at(&touch, 2), &Expression::AtomicResult { ty: u32_ty, comparison: false });
    assert_eq!(expr_at(&touch, 4), &Expression::GlobalVariable(shared));
    assert_eq!(
        expr_at(&touch, 5),
        &Expression::WorkGroupUniformLoadResult { ty: f32_ty }
    );
    assert_eq!(load_old, ExpressionHandle::new(6));
    assert_eq!(expr_at(&touch, 6), &Expression::Load { pointer: old_ptr });
    check_expression_arena(&touch.expressions);

    // Compare-exchange uses the two-member result struct and carries the
    // compare operand in the AtomicFunction.
    let mut cas = Function::new(Some("cas"));
    let cas_counter_ptr = cas.add_expression(Expression::global_variable(counter)); // 0
    let value = cas.add_expression(Expression::u32(1)); // 1
    let compare = cas.add_expression(Expression::u32(0)); // 2
    let cas_result = cas.add_expression(Expression::atomic_result(pair_ty, true)); // 3
    cas.push_statement(Statement::Atomic {
        pointer: cas_counter_ptr,
        fun: AtomicFunction::Exchange {
            compare: Some(compare),
        },
        value,
        result: Some(cas_result),
    });
    match cas.body.get(0) {
        Some(Statement::Atomic { fun, .. }) => match fun {
            AtomicFunction::Exchange { compare: Some(handle) } => {
                assert_eq!(*handle, compare);
            }
            other => panic!("expected a compare-exchange, got {:?}", other),
        },
        other => panic!("expected an atomic statement, got {:?}", other),
    }
    assert_eq!(
        expr_at(&cas, 3),
        &Expression::AtomicResult {
            ty: pair_ty,
            comparison: true
        }
    );
    match module.type_inner(pair_ty) {
        Some(TypeInner::Struct { members, size }) => {
            assert_eq!(*size, 8);
            assert_eq!(members[0].name.as_deref(), Some("old_value"));
            assert_eq!(members[0].ty, u32_ty);
            assert_eq!(members[1].name.as_deref(), Some("exchanged"));
            assert_eq!(members[1].ty, bool_ty);
        }
        other => panic!("expected a struct type, got {:?}", other),
    }
    check_expression_arena(&cas.expressions);
}

#[test]
fn function_with_image_sample_load_query_and_store() {
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let u32_ty = make_scalar(&mut module, Scalar::U32);
    let i32_ty = make_scalar(&mut module, Scalar::I32);
    let vec2_f32 = make_vector(&mut module, VectorSize::Bi, Scalar::F32);
    let vec2_i32 = make_vector(&mut module, VectorSize::Bi, Scalar::I32);
    let vec4_f32 = make_vector(&mut module, VectorSize::Quad, Scalar::F32);
    let image_ty = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Sampled {
            kind: ScalarKind::Float,
            multi: false,
        },
    });
    let sampler_ty = module.add_unnamed_type(TypeInner::Sampler { comparison: false });
    let out_image_ty = module.add_unnamed_type(TypeInner::Image {
        dim: ImageDimension::D2,
        arrayed: false,
        class: ImageClass::Storage {
            format: StorageFormat::Rgba8Unorm,
            access: StorageAccess::WRITE,
        },
    });

    let tex = module.add_global_variable(
        GlobalVariable::new(Some("tex"), AddressSpace::Handle, image_ty).with_binding(0, 0),
    );
    let samp = module.add_global_variable(
        GlobalVariable::new(Some("samp"), AddressSpace::Handle, sampler_ty).with_binding(0, 1),
    );
    let out_image = module.add_global_variable(
        GlobalVariable::new(Some("out_image"), AddressSpace::Handle, out_image_ty)
            .with_binding(0, 2),
    );

    // @fragment fn sample_color(@location(0) coord: vec2<f32>,
    //                           @location(1) pixel: vec2<i32>) -> @location(0) vec4<f32>
    // { textureStore(&out_image, pixel, textureSampleLevel(tex, samp, coord, 0.0));
    //   return textureSampleLevel(tex, samp, coord, 0.0); }
    let mut function = Function::new(Some("sample_color"));
    function.add_argument(FunctionArgument::new(Some("coord"), vec2_f32));
    function.add_argument(FunctionArgument::new(Some("pixel"), vec2_i32));
    function.set_result(FunctionResult::new(vec4_f32));

    let coord = function.add_expression(Expression::function_argument(0)); // 0
    let tex_ref = function.add_expression(Expression::global_variable(tex)); // 1
    let samp_ref = function.add_expression(Expression::global_variable(samp)); // 2
    let level = function.add_expression(Expression::f32(0.0)); // 3
    let sampled = function.add_expression(Expression::ImageSample {
        image: tex_ref,
        sampler: samp_ref,
        gather: None,
        coordinate: coord,
        array_index: None,
        offset: None,
        level: SampleLevel::Exact(level),
        depth_ref: None,
        clamp_to_edge: false,
    }); // 4
    let out_ref = function.add_expression(Expression::global_variable(out_image)); // 5
    let pixel = function.add_expression(Expression::function_argument(1)); // 6
    let loaded = function.add_expression(Expression::ImageLoad {
        image: tex_ref,
        coordinate: pixel,
        array_index: None,
        sample: None,
        level: Some(level),
    }); // 7
    let size = function.add_expression(Expression::image_query(
        tex_ref,
        ImageQuery::Size { level: None },
    )); // 8
    let levels = function.add_expression(Expression::image_query(
        out_ref,
        ImageQuery::NumLevels,
    )); // 9

    function.push_statement(Statement::ImageStore {
        image: out_ref,
        coordinate: pixel,
        array_index: None,
        value: sampled,
    });
    function.push_statement(Statement::return_value(sampled));

    assert_eq!(function.expressions.len(), 10);
    match expr_at(&function, 4) {
        Expression::ImageSample {
            image,
            sampler,
            gather,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            clamp_to_edge,
        } => {
            assert_eq!(*image, tex_ref);
            assert_eq!(*sampler, samp_ref);
            assert_eq!(*gather, None);
            assert_eq!(*coordinate, coord);
            assert_eq!(*array_index, None);
            assert_eq!(*offset, None);
            assert_eq!(*level, SampleLevel::Exact(ExpressionHandle::new(3)));
            assert_eq!(*depth_ref, None);
            assert!(!*clamp_to_edge);
        }
        other => panic!("expected an image sample, got {:?}", other),
    }
    match expr_at(&function, 7) {
        Expression::ImageLoad { image, coordinate, array_index, sample, level } => {
            assert_eq!(*image, tex_ref);
            assert_eq!(*coordinate, pixel);
            assert_eq!(*array_index, None);
            assert_eq!(*sample, None);
            assert_eq!(*level, Some(ExpressionHandle::new(3)));
        }
        other => panic!("expected an image load, got {:?}", other),
    }
    assert_eq!(
        expr_at(&function, 8),
        &Expression::ImageQuery {
            image: tex_ref,
            query: ImageQuery::Size { level: None }
        }
    );
    assert_eq!(
        expr_at(&function, 9),
        &Expression::ImageQuery {
            image: out_ref,
            query: ImageQuery::NumLevels
        }
    );
    assert_eq!(
        expr_at(&function, 0),
        &Expression::FunctionArgument(0)
    );
    assert_eq!(
        function.body.get(0),
        Some(&Statement::ImageStore {
            image: out_ref,
            coordinate: pixel,
            array_index: None,
            value: sampled
        })
    );
    assert_eq!(function.body.get(1), Some(&Statement::return_value(sampled)));
    assert_eq!(loaded, ExpressionHandle::new(7));
    assert_eq!(size, ExpressionHandle::new(8));
    assert_eq!(levels, ExpressionHandle::new(9));
    assert_eq!(scalar_of(&module, u32_ty), Scalar::U32);
    check_expression_arena(&function.expressions);

    // A gather sample with gradient LOD, array index, depth reference, texel
    // offset and clamp-to-edge exercises the remaining optional fields.
    let mut gather = Function::new(Some("gather_sample"));
    gather.add_argument(FunctionArgument::new(Some("coord"), vec2_f32));
    gather.add_argument(FunctionArgument::new(Some("layer"), i32_ty));
    gather.add_argument(FunctionArgument::new(Some("ref_depth"), f32_ty));
    gather.add_argument(FunctionArgument::new(Some("dx"), vec2_f32));
    gather.add_argument(FunctionArgument::new(Some("dy"), vec2_f32));
    gather.set_result(FunctionResult::new(vec4_f32));

    let g_coord = gather.add_expression(Expression::function_argument(0)); // 0
    let g_tex = gather.add_expression(Expression::global_variable(tex)); // 1
    let g_samp = gather.add_expression(Expression::global_variable(samp)); // 2
    let g_layer = gather.add_expression(Expression::function_argument(1)); // 3
    let g_depth = gather.add_expression(Expression::function_argument(2)); // 4
    let g_dx = gather.add_expression(Expression::function_argument(3)); // 5
    let g_dy = gather.add_expression(Expression::function_argument(4)); // 6
    let g_gather = gather.add_expression(Expression::ImageSample {
        image: g_tex,
        sampler: g_samp,
        gather: Some(SwizzleComponent::X),
        coordinate: g_coord,
        array_index: Some(g_layer),
        offset: None,
        level: SampleLevel::Gradient { x: g_dx, y: g_dy },
        depth_ref: Some(g_depth),
        clamp_to_edge: true,
    }); // 7
    let zero_i32 = gather.add_expression(Expression::i32(0)); // 8
    let zero_vec = gather.add_expression(Expression::compose(
        vec2_i32,
        vec![zero_i32, zero_i32],
    )); // 9
    let g_offset = gather.add_expression(Expression::ImageSample {
        image: g_tex,
        sampler: g_samp,
        gather: None,
        coordinate: g_coord,
        array_index: None,
        offset: Some(zero_vec),
        level: SampleLevel::Auto,
        depth_ref: None,
        clamp_to_edge: false,
    }); // 10
    let g_level = gather.add_expression(Expression::u32(0)); // 11
    let g_dimensions = gather.add_expression(Expression::image_query(
        g_tex,
        ImageQuery::Size { level: Some(g_level) },
    )); // 12
    gather.push_statement(Statement::return_value(g_gather));

    match expr_at(&gather, 7) {
        Expression::ImageSample {
            image,
            sampler,
            gather: component,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            clamp_to_edge,
        } => {
            assert_eq!(*image, g_tex);
            assert_eq!(*sampler, g_samp);
            assert_eq!(*component, Some(SwizzleComponent::X));
            assert_eq!(*coordinate, g_coord);
            assert_eq!(*array_index, Some(g_layer));
            assert_eq!(*offset, None);
            assert_eq!(*level, SampleLevel::Gradient { x: g_dx, y: g_dy });
            assert_eq!(*depth_ref, Some(g_depth));
            assert!(*clamp_to_edge);
        }
        other => panic!("expected an image sample, got {:?}", other),
    }
    match expr_at(&gather, 10) {
        Expression::ImageSample { offset, level, gather: component, .. } => {
            assert_eq!(*offset, Some(zero_vec));
            assert_eq!(*level, SampleLevel::Auto);
            assert_eq!(*component, None);
        }
        other => panic!("expected an image sample, got {:?}", other),
    }
    assert_eq!(
        expr_at(&gather, 12),
        &Expression::ImageQuery {
            image: g_tex,
            query: ImageQuery::Size { level: Some(g_level) }
        }
    );
    assert_eq!(g_dimensions, ExpressionHandle::new(12));
    assert_eq!(g_offset, ExpressionHandle::new(10));
    check_expression_arena(&gather.expressions);
}

#[test]
fn call_result_and_call_statement_pair_a_helper_function() {
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);

    let mut double = Function::new(Some("double"));
    double.add_argument(FunctionArgument::new(Some("x"), f32_ty));
    double.set_result(FunctionResult::new(f32_ty));
    let x = double.add_expression(Expression::function_argument(0));
    let doubled = double.add_expression(Expression::binary(BinaryOperator::Add, x, x));
    double.push_statement(Statement::return_value(doubled));
    let double_handle = module.add_function(double);
    assert_eq!(double_handle, FunctionHandle::new(0));

    let mut caller = Function::new(Some("caller"));
    caller.add_argument(FunctionArgument::new(Some("value"), f32_ty));
    caller.set_result(FunctionResult::new(f32_ty));
    let value = caller.add_expression(Expression::function_argument(0)); // 0
    let result = caller.add_expression(Expression::call_result(double_handle)); // 1
    let two = caller.add_expression(Expression::f32(2.0)); // 2
    let scaled = caller.add_expression(Expression::binary(
        BinaryOperator::Multiply,
        result,
        two,
    )); // 3
    caller.push_statement(Statement::call(double_handle, vec![value], Some(result)));
    caller.push_statement(Statement::return_value(scaled));
    let caller_handle = module.add_function(caller);
    assert_eq!(caller_handle, FunctionHandle::new(1));

    assert_eq!(module.functions.len(), 2);
    assert_eq!(module.find_function("double"), Some(double_handle));
    assert_eq!(module.find_function("caller"), Some(caller_handle));
    assert_eq!(module.find_function("missing"), None);
    assert!(module.entry_points.is_empty());

    match module.get_function(double_handle) {
        Some(function) => {
            assert_eq!(function.name.as_deref(), Some("double"));
            assert_eq!(function.arguments.len(), 1);
            assert_eq!(function.result_type(), Some(f32_ty));
            assert_eq!(function.body.len(), 1);
            assert_eq!(function.body.get(0), Some(&Statement::return_value(doubled)));
        }
        None => panic!("double missing"),
    }
    match module.get_function(caller_handle) {
        Some(function) => {
            assert_eq!(
                expr_at(function, 1),
                &Expression::CallResult(double_handle)
            );
            assert_eq!(
                function.body.get(0),
                Some(&Statement::Call {
                    function: double_handle,
                    arguments: vec![value],
                    result: Some(result)
                })
            );
            assert_eq!(
                function.body.get(1),
                Some(&Statement::return_value(scaled))
            );
            assert_eq!(
                expr_at(function, 3),
                &Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: result,
                    right: two
                }
            );
            check_expression_arena(&function.expressions);
        }
        None => panic!("caller missing"),
    }
    match module.get_function(double_handle) {
        Some(function) => check_expression_arena(&function.expressions),
        None => panic!("double missing"),
    }
}

#[test]
fn statement_constructors_and_block_helpers() {
    let mut block = Block::new();
    assert!(block.is_empty());
    assert_eq!(block.len(), 0);
    assert_eq!(block.get(0), None);
    assert!(block.as_slice().is_empty());

    block.push(Statement::Break);
    block.push(Statement::Continue);
    assert_eq!(block.len(), 2);
    assert_eq!(block.get(0), Some(&Statement::Break));
    assert_eq!(block.get(1), Some(&Statement::Continue));
    assert_eq!(block.get(2), None);
    assert_eq!(block.as_slice().len(), 2);

    let mut other = Block::from_vec(vec![Statement::Kill, Statement::return_void()]);
    let other_snapshot = other.clone();
    block.append(&mut other);
    assert!(other.is_empty());
    assert_eq!(other, Block::new());
    assert_eq!(block.len(), 4);
    assert_eq!(block.body[2], Statement::Kill);
    assert_eq!(block.body[3], Statement::return_void());
    assert_eq!(other_snapshot.get(0), Some(&Statement::Kill));

    let more = Block::from_vec(vec![
        Statement::return_value(ExpressionHandle::new(0)),
    ]);
    block.extend_block(more);
    assert_eq!(block.len(), 5);
    assert_eq!(
        block.body[4],
        Statement::Return {
            value: Some(ExpressionHandle::new(0))
        }
    );

    let condition = ExpressionHandle::new(0);
    assert_eq!(
        Statement::if_else(condition, Block::new(), Block::new()),
        Statement::If {
            condition,
            accept: Block::new(),
            reject: Block::new()
        }
    );
    assert_eq!(Statement::block(Block::new()), Statement::Block(Block::new()));
    assert_eq!(
        Statement::store(ExpressionHandle::new(1), ExpressionHandle::new(2)),
        Statement::Store {
            pointer: ExpressionHandle::new(1),
            value: ExpressionHandle::new(2)
        }
    );
    assert_eq!(
        Statement::call(
            FunctionHandle::new(0),
            vec![ExpressionHandle::new(1)],
            None
        ),
        Statement::Call {
            function: FunctionHandle::new(0),
            arguments: vec![ExpressionHandle::new(1)],
            result: None
        }
    );
}

#[test]
fn unary_and_binary_operator_coverage() {
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let i32_ty = make_scalar(&mut module, Scalar::I32);
    let bool_ty = make_scalar(&mut module, Scalar::BOOL);

    let mut function = Function::new(Some("ops"));
    function.add_argument(FunctionArgument::new(Some("x"), f32_ty));
    function.add_argument(FunctionArgument::new(Some("i"), i32_ty));
    function.add_argument(FunctionArgument::new(Some("b"), bool_ty));
    let x = function.add_expression(Expression::function_argument(0)); // 0
    let bx = function.add_expression(Expression::function_argument(2)); // 1

    let unary_ops = [
        UnaryOperator::Negate,
        UnaryOperator::LogicalNot,
        UnaryOperator::BitwiseNot,
    ];
    let mut u = 0;
    while u < unary_ops.len() {
        let operand = match unary_ops[u] {
            UnaryOperator::LogicalNot => bx,
            _ => x,
        };
        let handle = function.add_expression(Expression::unary(unary_ops[u], operand));
        assert_eq!(handle, ExpressionHandle::new(2 + u as u32));
        assert_eq!(
            expr_at(&function, 2 + u as u32),
            &Expression::Unary {
                op: unary_ops[u],
                expr: operand
            }
        );
        u += 1;
    }

    let binary_ops = [
        BinaryOperator::Add,
        BinaryOperator::Subtract,
        BinaryOperator::Multiply,
        BinaryOperator::Divide,
        BinaryOperator::Modulo,
        BinaryOperator::Equal,
        BinaryOperator::NotEqual,
        BinaryOperator::Less,
        BinaryOperator::LessEqual,
        BinaryOperator::Greater,
        BinaryOperator::GreaterEqual,
        BinaryOperator::And,
        BinaryOperator::ExclusiveOr,
        BinaryOperator::InclusiveOr,
        BinaryOperator::LogicalAnd,
        BinaryOperator::LogicalOr,
        BinaryOperator::ShiftLeft,
        BinaryOperator::ShiftRight,
    ];
    assert_eq!(binary_ops.len(), 18);
    let mut k = 0;
    while k < binary_ops.len() {
        let handle = function.add_expression(Expression::binary(binary_ops[k], x, x));
        assert_eq!(handle, ExpressionHandle::new(5 + k as u32));
        assert_eq!(
            expr_at(&function, 5 + k as u32),
            &Expression::Binary {
                op: binary_ops[k],
                left: x,
                right: x
            }
        );
        k += 1;
    }
    assert_eq!(function.expressions.len(), 23);
    check_expression_arena(&function.expressions);
}

// ===========================================================================
// Entry points and IO bindings
// ===========================================================================

#[test]
fn vertex_entry_point_struct_io_and_bindings() {
    // struct VertexOutput {
    //     @builtin(position) position: vec4<f32>,
    //     @location(0) @interpolate(perspective, center) uv: vec2<f32>,
    // }
    // @vertex fn vs_main(@builtin(vertex_index) vid: u32,
    //                    @location(0) position: vec3<f32>,
    //                    @location(1) uv: vec2<f32>) -> VertexOutput
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let u32_ty = make_scalar(&mut module, Scalar::U32);
    let vec2_f32 = make_vector(&mut module, VectorSize::Bi, Scalar::F32);
    let vec3_f32 = make_vector(&mut module, VectorSize::Tri, Scalar::F32);
    let vec4_f32 = make_vector(&mut module, VectorSize::Quad, Scalar::F32);

    let vertex_output = module.add_named_type(
        "VertexOutput",
        TypeInner::Struct {
            members: vec![
                StructMember {
                    name: Some("position".to_string()),
                    ty: vec4_f32,
                    binding: Some(Binding::built_in(BuiltIn::Position { invariant: true })),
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
            size: 32,
        },
    );

    let mut function = Function::new(Some("vs_main"));
    let vid = function.add_argument(
        FunctionArgument::new(Some("vid"), u32_ty)
            .with_binding(Binding::built_in(BuiltIn::VertexIndex)),
    );
    let position = function.add_argument(
        FunctionArgument::new(Some("position"), vec3_f32).with_binding(Binding::location(0)),
    );
    let uv = function.add_argument(
        FunctionArgument::new(Some("uv"), vec2_f32).with_binding(Binding::location(1)),
    );
    function.set_result(FunctionResult::new(vertex_output));
    assert_eq!(vid, 0);
    assert_eq!(position, 1);
    assert_eq!(uv, 2);

    let position = function.add_expression(Expression::function_argument(1)); // 0
    let uv_expr = function.add_expression(Expression::function_argument(2)); // 1
    let one = function.add_expression(Expression::f32(1.0)); // 2
    let pos_x = function.add_expression(Expression::access_index(position, 0)); // 3
    let pos_y = function.add_expression(Expression::access_index(position, 1)); // 4
    let pos_z = function.add_expression(Expression::access_index(position, 2)); // 5
    let clip = function.add_expression(Expression::compose(
        vec4_f32,
        vec![pos_x, pos_y, pos_z, one],
    )); // 6
    let output = function.add_expression(Expression::compose(
        vertex_output,
        vec![clip, uv_expr],
    )); // 7
    function.push_statement(Statement::return_value(output));

    let handle = module.add_entry_point(EntryPoint::new(
        "vs_main",
        ShaderStage::Vertex,
        [0, 0, 0],
        function,
    ));
    assert_eq!(handle, EntryPointHandle::new(0));
    assert_eq!(module.entry_points.len(), 1);
    // Entry point functions are owned by the entry point, not the callable
    // function arena.
    assert!(module.functions.is_empty());
    assert_eq!(module.find_function("vs_main"), None);

    match module.get_entry_point(handle) {
        Some(entry) => {
            assert_eq!(entry.name, "vs_main");
            assert_eq!(entry.stage, ShaderStage::Vertex);
            assert_eq!(entry.workgroup_size, [0, 0, 0]);
            assert_eq!(entry.workgroup_size_overrides, None);
            assert_eq!(entry.function.name.as_deref(), Some("vs_main"));
            assert_eq!(entry.function.arguments.len(), 3);
            assert_eq!(
                entry.function.arguments[0].binding,
                Some(Binding::built_in(BuiltIn::VertexIndex))
            );
            assert_eq!(entry.function.arguments[0].ty, u32_ty);
            assert_eq!(
                entry.function.arguments[1].binding,
                Some(Binding::location(0))
            );
            assert_eq!(entry.function.arguments[1].ty, vec3_f32);
            assert_eq!(
                entry.function.arguments[2].binding,
                Some(Binding::location(1))
            );
            assert_eq!(entry.function.arguments[2].ty, vec2_f32);
            match &entry.function.result {
                Some(result) => {
                    assert_eq!(result.ty, vertex_output);
                    assert_eq!(result.binding, None);
                }
                None => panic!("vertex entry point must have a result"),
            }

            assert_eq!(
                expr_at(&entry.function, 0),
                &Expression::FunctionArgument(1)
            );
            assert_eq!(
                expr_at(&entry.function, 3),
                &Expression::AccessIndex {
                    base: position,
                    index: 0
                }
            );
            assert_eq!(
                expr_at(&entry.function, 6),
                &Expression::Compose {
                    ty: vec4_f32,
                    components: vec![pos_x, pos_y, pos_z, one]
                }
            );
            assert_eq!(
                expr_at(&entry.function, 7),
                &Expression::Compose {
                    ty: vertex_output,
                    components: vec![clip, uv_expr]
                }
            );
            assert_eq!(
                entry.function.body.get(0),
                Some(&Statement::return_value(output))
            );
            check_expression_arena(&entry.function.expressions);
        }
        None => panic!("vertex entry point missing"),
    }
    assert_eq!(module.find_entry_point_handle("vs_main", ShaderStage::Vertex), Some(handle));
    assert_eq!(module.find_entry_point_handle("vs_main", ShaderStage::Fragment), None);
    assert_eq!(module.find_entry_point("vs_main", ShaderStage::Vertex).map(|ep| ep.name.as_str()), Some("vs_main"));

    match module.get_type(vertex_output) {
        Some(ty) => {
            assert_eq!(ty.name.as_deref(), Some("VertexOutput"));
            match &ty.inner {
                TypeInner::Struct { members, size } => {
                    assert_eq!(*size, 32);
                    assert_eq!(members.len(), 2);
                    assert_eq!(members[0].binding, Some(Binding::built_in(BuiltIn::Position { invariant: true })));
                    assert_eq!(members[0].offset, 0);
                    assert_eq!(members[1].binding, Some(Binding::Location {
                        location: 0,
                        interpolation: Some(Interpolation::Perspective),
                        sampling: Some(Sampling::Center),
                        blend_src: None
                    }));
                    assert_eq!(members[1].offset, 16);
                }
                other => panic!("expected a struct, got {:?}", other),
            }
        }
        None => panic!("VertexOutput type missing"),
    }
    assert_eq!(module.find_type("VertexOutput"), Some(vertex_output));
    assert_eq!(scalar_of(&module, f32_ty), Scalar::F32);
}

#[test]
fn fragment_entry_point_bindings_interpolation_and_select() {
    // @fragment fn fs_main(
    //     @location(0) @interpolate(linear, centroid) color: vec4<f32>,
    //     @builtin(front_facing) front: bool,
    // ) -> @location(0) vec4<f32> {
    //     return select(vec4<f32>(1.0, 0.0, 0.0, 1.0), color, front);
    // }
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32);
    let bool_ty = make_scalar(&mut module, Scalar::BOOL);
    let vec4_f32 = make_vector(&mut module, VectorSize::Quad, Scalar::F32);

    let mut function = Function::new(Some("fs_main"));
    function.add_argument(
        FunctionArgument::new(Some("color"), vec4_f32).with_binding(Binding::Location {
            location: 0,
            interpolation: Some(Interpolation::Linear),
            sampling: Some(Sampling::Centroid),
            blend_src: None,
        }),
    );
    function.add_argument(
        FunctionArgument::new(Some("front"), bool_ty)
            .with_binding(Binding::built_in(BuiltIn::FrontFacing)),
    );
    function.set_result(FunctionResult::new(vec4_f32).with_binding(Binding::location(0)));

    let color = function.add_expression(Expression::function_argument(0)); // 0
    let front = function.add_expression(Expression::function_argument(1)); // 1
    let zero = function.add_expression(Expression::f32(0.0)); // 2
    let one = function.add_expression(Expression::f32(1.0)); // 3
    let red = function.add_expression(Expression::compose(
        vec4_f32,
        vec![one, zero, zero, one],
    )); // 4
    let selected = function.add_expression(Expression::select(front, color, red)); // 5
    function.push_statement(Statement::return_value(selected));

    let entry = EntryPoint::new("fs_main", ShaderStage::Fragment, [0, 0, 0], function);
    let handle = module.add_entry_point(entry);

    match module.get_entry_point(handle) {
        Some(entry) => {
            assert_eq!(entry.name, "fs_main");
            assert_eq!(entry.stage, ShaderStage::Fragment);
            assert_eq!(entry.workgroup_size, [0, 0, 0]);
            assert_eq!(entry.workgroup_size_overrides, None);
            assert_eq!(
                entry.function.arguments[0].binding,
                Some(Binding::Location {
                    location: 0,
                    interpolation: Some(Interpolation::Linear),
                    sampling: Some(Sampling::Centroid),
                    blend_src: None
                })
            );
            assert_eq!(
                entry.function.arguments[1].binding,
                Some(Binding::built_in(BuiltIn::FrontFacing))
            );
            match &entry.function.result {
                Some(result) => {
                    assert_eq!(result.ty, vec4_f32);
                    assert_eq!(result.binding, Some(Binding::location(0)));
                }
                None => panic!("fragment entry point result missing"),
            }
            assert_eq!(
                expr_at(&entry.function, 0),
                &Expression::FunctionArgument(0)
            );
            assert_eq!(
                expr_at(&entry.function, 4),
                &Expression::Compose {
                    ty: vec4_f32,
                    components: vec![one, zero, zero, one]
                }
            );
            assert_eq!(
                expr_at(&entry.function, 5),
                &Expression::Select {
                    condition: front,
                    accept: color,
                    reject: red
                }
            );
            assert_eq!(
                entry.function.body.get(0),
                Some(&Statement::return_value(selected))
            );
            check_expression_arena(&entry.function.expressions);
        }
        None => panic!("fragment entry point missing"),
    }
    assert_eq!(module.find_entry_point_handle("fs_main", ShaderStage::Fragment), Some(handle));
    assert_eq!(module.find_entry_point("fs_main", ShaderStage::Compute), None);
    assert!(module.functions.is_empty());
    assert_eq!(scalar_of(&module, f32_ty), Scalar::F32);
    assert_eq!(scalar_of(&module, bool_ty), Scalar::BOOL);
}

#[test]
fn compute_entry_point_with_override_workgroup_size() {
    // override WORKGROUP_SIZE: u32 = 64;
    // @compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
    // fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) { ... }
    let mut module = Module::new();
    let u32_ty = make_scalar(&mut module, Scalar::U32);
    let bool_ty = make_scalar(&mut module, Scalar::BOOL);
    let vec3_u32 = make_vector(&mut module, VectorSize::Tri, Scalar::U32);

    let default_value = module.add_global_expression(Expression::u32(64));
    let over = module.add_override(Override::new(Some("WORKGROUP_SIZE"), u32_ty, Some(default_value)));
    let over_expr = module.add_global_expression(Expression::override_value(over));

    let mut function = Function::new(Some("cs_main"));
    function.add_argument(
        FunctionArgument::new(Some("gid"), vec3_u32)
            .with_binding(Binding::built_in(BuiltIn::GlobalInvocationId)),
    );

    let gid = function.add_expression(Expression::function_argument(0)); // 0
    let gid_x = function.add_expression(Expression::access_index(gid, 0)); // 1
    let limit = function.add_expression(Expression::u32(64)); // 2
    let out_of_range = function.add_expression(Expression::binary(
        BinaryOperator::GreaterEqual,
        gid_x,
        limit,
    )); // 3
    function.push_statement(Statement::if_else(
        out_of_range,
        Block::from_vec(vec![Statement::return_void()]),
        Block::new(),
    ));
    function.push_statement(Statement::return_void());

    let entry = EntryPoint::new("cs_main", ShaderStage::Compute, [64, 1, 1], function)
        .with_workgroup_size_overrides([Some(over_expr), None, None]);
    let handle = module.add_entry_point(entry);

    match module.get_entry_point(handle) {
        Some(entry) => {
            assert_eq!(entry.name, "cs_main");
            assert_eq!(entry.stage, ShaderStage::Compute);
            assert_eq!(entry.workgroup_size, [64, 1, 1]);
            match entry.workgroup_size_overrides {
                Some(overrides) => {
                    assert_eq!(overrides[0], Some(over_expr));
                    assert_eq!(overrides[1], None);
                    assert_eq!(overrides[2], None);
                }
                None => panic!("workgroup size overrides missing"),
            }
            assert_eq!(entry.function.arguments.len(), 1);
            assert_eq!(
                entry.function.arguments[0].binding,
                Some(Binding::built_in(BuiltIn::GlobalInvocationId))
            );
            assert_eq!(entry.function.result, None);
            assert_eq!(entry.function.body.len(), 2);
            match entry.function.body.get(0) {
                Some(Statement::If { condition, accept, reject }) => {
                    assert_eq!(*condition, out_of_range);
                    assert_eq!(accept.get(0), Some(&Statement::return_void()));
                    assert!(reject.is_empty());
                }
                other => panic!("expected an if statement, got {:?}", other),
            }
            assert_eq!(entry.function.body.get(1), Some(&Statement::return_void()));
            assert_eq!(
                expr_at(&entry.function, 0),
                &Expression::FunctionArgument(0)
            );
            assert_eq!(
                expr_at(&entry.function, 1),
                &Expression::AccessIndex {
                    base: gid,
                    index: 0
                }
            );
            assert_eq!(
                expr_at(&entry.function, 3),
                &Expression::Binary {
                    op: BinaryOperator::GreaterEqual,
                    left: gid_x,
                    right: limit
                }
            );
            check_expression_arena(&entry.function.expressions);
        }
        None => panic!("compute entry point missing"),
    }

    match module.get_override(over) {
        Some(over) => {
            assert_eq!(over.name.as_deref(), Some("WORKGROUP_SIZE"));
            assert_eq!(over.id, None);
            assert_eq!(over.ty, u32_ty);
            assert_eq!(over.init, Some(default_value));
        }
        None => panic!("override missing"),
    }
    assert_eq!(default_value, ExpressionHandle::new(0));
    assert_eq!(over_expr, ExpressionHandle::new(1));
    assert_eq!(
        module.get_global_expression(default_value),
        Some(&Expression::Literal(Literal::U32(64)))
    );
    assert_eq!(
        module.get_global_expression(over_expr),
        Some(&Expression::Override(over))
    );
    assert_eq!(module.global_expressions.len(), 2);
    check_expression_arena(&module.global_expressions);
    assert_eq!(module.find_entry_point_handle("cs_main", ShaderStage::Compute), Some(handle));
    assert_eq!(module.find_entry_point_handle("cs_main", ShaderStage::Vertex), None);
    assert_eq!(scalar_of(&module, bool_ty), Scalar::BOOL);
    assert_eq!(vec3_u32, TypeHandle::new(2));
}

// ===========================================================================
// End-to-end example modules
// ===========================================================================

#[test]
fn example_compute_shader_module() {
    // struct Params { scale: f32, offset: f32 }
    // @group(0) @binding(0) var<uniform> params: Params;
    // @group(0) @binding(1) var<storage, read_write> data: array<f32>;
    // const TWO: f32 = 2.0;
    // override WORKGROUP_SIZE: u32 = 64;
    // @compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
    // fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    //     let i = gid.x;
    //     let n = arrayLength(&data);
    //     if (i >= n) { return; }
    //     var v: f32 = data[i];
    //     v = v * params.scale + params.offset;
    //     v = v * TWO;
    //     data[i] = v;
    // }
    let mut module = Module::new();
    let f32_ty = make_scalar(&mut module, Scalar::F32); // 0
    let u32_ty = make_scalar(&mut module, Scalar::U32); // 1
    let vec3_u32 = make_vector(&mut module, VectorSize::Tri, Scalar::U32); // 2
    let params_ty = module.add_named_type(
        "Params",
        TypeInner::Struct {
            members: vec![
                struct_member("scale", f32_ty, 0, 4, 4),
                struct_member("offset", f32_ty, 4, 4, 4),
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
    let v_local =
        function.add_local_variable(LocalVariable::new(Some("v"), f32_ty).with_init(loaded));
    let v_ptr = function.add_expression(Expression::local_variable(v_local)); // 12
    let v_load_1 = function.add_expression(Expression::load(v_ptr)); // 13
    let scaled = function.add_expression(Expression::binary(
        BinaryOperator::Multiply,
        v_load_1,
        scale,
    )); // 14
    let offset_ptr = function.add_expression(Expression::access_index(params_ptr, 1)); // 15
    let offset = function.add_expression(Expression::load(offset_ptr)); // 16
    let biased = function.add_expression(Expression::binary(
        BinaryOperator::Add,
        scaled,
        offset,
    )); // 17
    let v_load_2 = function.add_expression(Expression::load(v_ptr)); // 18
    let doubled = function.add_expression(Expression::binary(
        BinaryOperator::Multiply,
        v_load_2,
        two,
    )); // 19
    let data_ptr_3 = function.add_expression(Expression::global_variable(data)); // 20
    let element_ptr_2 = function.add_expression(Expression::access(data_ptr_3, i)); // 21
    let final_v = function.add_expression(Expression::load(v_ptr)); // 22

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
    let entry_handle = module.add_entry_point(entry);

    // Module-level structure.
    assert_eq!(module.types.len(), 5);
    assert_eq!(module.constants.len(), 1);
    assert_eq!(module.overrides.len(), 1);
    assert_eq!(module.global_variables.len(), 2);
    assert_eq!(module.global_expressions.len(), 3);
    assert!(module.functions.is_empty());
    assert_eq!(module.entry_points.len(), 1);
    assert_eq!(f32_ty, TypeHandle::new(0));
    assert_eq!(u32_ty, TypeHandle::new(1));
    assert_eq!(vec3_u32, TypeHandle::new(2));
    assert_eq!(params_ty, TypeHandle::new(3));
    assert_eq!(runtime_array, TypeHandle::new(4));
    assert_eq!(module.find_type("Params"), Some(params_ty));
    assert_eq!(module.find_global_variable("data"), Some(data));
    assert_eq!(module.find_global_variable("params"), Some(params));
    assert_eq!(module.find_function("main"), None);

    // Types.
    match module.type_inner(params_ty) {
        Some(TypeInner::Struct { members, size }) => {
            assert_eq!(*size, 8);
            assert_eq!(members.len(), 2);
            assert_eq!(members[0].name.as_deref(), Some("scale"));
            assert_eq!(members[0].offset, 0);
            assert_eq!(members[0].align, 4);
            assert_eq!(members[0].size, 4);
            assert_eq!(members[1].name.as_deref(), Some("offset"));
            assert_eq!(members[1].offset, 4);
        }
        other => panic!("expected the Params struct, got {:?}", other),
    }
    match module.type_inner(runtime_array) {
        Some(TypeInner::Array { base, size, stride }) => {
            assert_eq!(*base, f32_ty);
            assert_eq!(*size, ArraySize::Dynamic);
            assert_eq!(*stride, 4);
        }
        other => panic!("expected a runtime array, got {:?}", other),
    }

    // Globals and global expressions.
    match module.get_global_variable(params) {
        Some(variable) => {
            assert_eq!(variable.space, AddressSpace::Uniform);
            assert_eq!(variable.binding, Some(ResourceBinding::new(0, 0)));
            assert_eq!(variable.ty, params_ty);
        }
        None => panic!("params missing"),
    }
    match module.get_global_variable(data) {
        Some(variable) => {
            assert_eq!(
                variable.space,
                AddressSpace::Storage {
                    access: StorageAccess::READ_WRITE
                }
            );
            assert_eq!(variable.binding, Some(ResourceBinding::new(0, 1)));
            assert_eq!(variable.ty, runtime_array);
        }
        None => panic!("data missing"),
    }
    match module.get_constant(two_constant) {
        Some(constant) => {
            assert_eq!(constant.name.as_deref(), Some("TWO"));
            assert_eq!(constant.ty, f32_ty);
            assert_eq!(constant.init, two_literal);
        }
        None => panic!("TWO missing"),
    }
    assert_eq!(
        module.get_global_expression(two_literal),
        Some(&Expression::Literal(Literal::F32(2.0)))
    );
    assert_eq!(
        module.get_global_expression(workgroup_default),
        Some(&Expression::Literal(Literal::U32(64)))
    );
    assert_eq!(
        module.get_global_expression(workgroup_expr),
        Some(&Expression::Override(workgroup_override))
    );
    match module.get_override(workgroup_override) {
        Some(over) => {
            assert_eq!(over.name.as_deref(), Some("WORKGROUP_SIZE"));
            assert_eq!(over.id, None);
            assert_eq!(over.ty, u32_ty);
            assert_eq!(over.init, Some(workgroup_default));
        }
        None => panic!("WORKGROUP_SIZE missing"),
    }

    // Entry point and its owned function.
    match module.get_entry_point(entry_handle) {
        Some(entry) => {
            assert_eq!(entry.name, "main");
            assert_eq!(entry.stage, ShaderStage::Compute);
            assert_eq!(entry.workgroup_size, [64, 1, 1]);
            match entry.workgroup_size_overrides {
                Some(overrides) => {
                    assert_eq!(overrides[0], Some(workgroup_expr));
                    assert_eq!(overrides[1], None);
                    assert_eq!(overrides[2], None);
                }
                None => panic!("workgroup size overrides missing"),
            }
            assert_eq!(entry.function.name.as_deref(), Some("main"));
            assert_eq!(entry.function.arguments.len(), 1);
            assert_eq!(entry.function.arguments[0].name.as_deref(), Some("gid"));
            assert_eq!(entry.function.arguments[0].ty, vec3_u32);
            assert_eq!(
                entry.function.arguments[0].binding,
                Some(Binding::built_in(BuiltIn::GlobalInvocationId))
            );
            assert_eq!(entry.function.result, None);
            assert_eq!(entry.function.local_variables.len(), 1);
            match entry.function.get_local_variable(LocalVariableHandle::new(0)) {
                Some(local) => {
                    assert_eq!(local.name.as_deref(), Some("v"));
                    assert_eq!(local.ty, f32_ty);
                    assert_eq!(local.init, Some(loaded));
                }
                None => panic!("local v missing"),
            }

            // Expressions.
            assert_eq!(entry.function.expressions.len(), 23);
            assert_eq!(
                expr_at(&entry.function, 0),
                &Expression::FunctionArgument(0)
            );
            assert_eq!(
                expr_at(&entry.function, 1),
                &Expression::AccessIndex { base: gid, index: 0 }
            );
            assert_eq!(
                expr_at(&entry.function, 2),
                &Expression::GlobalVariable(data)
            );
            assert_eq!(
                expr_at(&entry.function, 3),
                &Expression::ArrayLength(data_ptr)
            );
            assert_eq!(
                expr_at(&entry.function, 4),
                &Expression::Binary {
                    op: BinaryOperator::GreaterEqual,
                    left: i,
                    right: array_len
                }
            );
            assert_eq!(
                expr_at(&entry.function, 9),
                &Expression::Access { base: data_ptr_2, index: i }
            );
            assert_eq!(
                expr_at(&entry.function, 11),
                &Expression::Constant(two_constant)
            );
            assert_eq!(
                expr_at(&entry.function, 12),
                &Expression::LocalVariable(v_local)
            );
            assert_eq!(
                expr_at(&entry.function, 14),
                &Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: v_load_1,
                    right: scale
                }
            );
            assert_eq!(
                expr_at(&entry.function, 17),
                &Expression::Binary {
                    op: BinaryOperator::Add,
                    left: scaled,
                    right: offset
                }
            );
            assert_eq!(
                expr_at(&entry.function, 19),
                &Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: v_load_2,
                    right: two
                }
            );
            assert_eq!(
                expr_at(&entry.function, 22),
                &Expression::Load { pointer: v_ptr }
            );
            check_expression_arena(&entry.function.expressions);

            // Statements: early return guard, two stores to `v`, the store to
            // `data[i]`, and the final return.
            assert_eq!(entry.function.body.len(), 5);
            match entry.function.body.get(0) {
                Some(Statement::If { condition, accept, reject }) => {
                    assert_eq!(*condition, out_of_bounds);
                    assert_eq!(accept.get(0), Some(&Statement::return_void()));
                    assert!(reject.is_empty());
                }
                other => panic!("expected the bounds-check if, got {:?}", other),
            }
            assert_eq!(
                entry.function.body.get(1),
                Some(&Statement::store(v_ptr, biased))
            );
            assert_eq!(
                entry.function.body.get(2),
                Some(&Statement::store(v_ptr, doubled))
            );
            assert_eq!(
                entry.function.body.get(3),
                Some(&Statement::store(element_ptr_2, final_v))
            );
            assert_eq!(entry.function.body.get(4), Some(&Statement::return_void()));
        }
        None => panic!("main entry point missing"),
    }
    check_expression_arena(&module.global_expressions);
    assert_eq!(module.find_entry_point_handle("main", ShaderStage::Compute), Some(entry_handle));
    assert_eq!(module.find_entry_point("main", ShaderStage::Fragment), None);
}

#[test]
fn example_vertex_fragment_shader_module() {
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
    let f32_ty = make_scalar(&mut module, Scalar::F32); // 0
    let vec2_f32 = make_vector(&mut module, VectorSize::Bi, Scalar::F32); // 1
    let vec3_f32 = make_vector(&mut module, VectorSize::Tri, Scalar::F32); // 2
    let vec4_f32 = make_vector(&mut module, VectorSize::Quad, Scalar::F32); // 3
    let mat4_f32 = make_matrix(&mut module, VectorSize::Quad, VectorSize::Quad, Scalar::F32); // 4
    let camera_ty = module.add_named_type(
        "Camera",
        TypeInner::Struct {
            members: vec![struct_member("view_proj", mat4_f32, 0, 16, 64)],
            size: 64,
        },
    ); // 5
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
            size: 32,
        },
    ); // 6
    let camera = module.add_global_variable(
        GlobalVariable::new(Some("camera"), AddressSpace::Uniform, camera_ty).with_binding(0, 0),
    );

    // Vertex entry point.
    let mut vs = Function::new(Some("vs_main"));
    vs.add_argument(
        FunctionArgument::new(Some("position"), vec3_f32).with_binding(Binding::location(0)),
    );
    vs.add_argument(FunctionArgument::new(Some("uv"), vec2_f32).with_binding(Binding::location(1)));
    vs.set_result(FunctionResult::new(vertex_output));
    let position = vs.add_expression(Expression::function_argument(0)); // 0
    let uv = vs.add_expression(Expression::function_argument(1)); // 1
    let one = vs.add_expression(Expression::f32(1.0)); // 2
    let pos_x = vs.add_expression(Expression::access_index(position, 0)); // 3
    let pos_y = vs.add_expression(Expression::access_index(position, 1)); // 4
    let pos_z = vs.add_expression(Expression::access_index(position, 2)); // 5
    let homogenous = vs.add_expression(Expression::compose(
        vec4_f32,
        vec![pos_x, pos_y, pos_z, one],
    )); // 6
    let camera_ptr = vs.add_expression(Expression::global_variable(camera)); // 7
    let view_proj_ptr = vs.add_expression(Expression::access_index(camera_ptr, 0)); // 8
    let view_proj = vs.add_expression(Expression::load(view_proj_ptr)); // 9
    let clip = vs.add_expression(Expression::binary(
        BinaryOperator::Multiply,
        view_proj,
        homogenous,
    )); // 10
    let output = vs.add_expression(Expression::compose(vertex_output, vec![clip, uv])); // 11
    vs.push_statement(Statement::return_value(output));
    let vs_handle = module.add_entry_point(EntryPoint::new(
        "vs_main",
        ShaderStage::Vertex,
        [0, 0, 0],
        vs,
    ));

    // Fragment entry point.
    let mut fs = Function::new(Some("fs_main"));
    fs.add_argument(
        FunctionArgument::new(Some("uv"), vec2_f32).with_binding(Binding::Location {
            location: 0,
            interpolation: Some(Interpolation::Perspective),
            sampling: Some(Sampling::Center),
            blend_src: None,
        }),
    );
    fs.set_result(FunctionResult::new(vec4_f32).with_binding(Binding::location(0)));
    let frag_uv = fs.add_expression(Expression::function_argument(0)); // 0
    let u = fs.add_expression(Expression::access_index(frag_uv, 0)); // 1
    let v = fs.add_expression(Expression::access_index(frag_uv, 1)); // 2
    let zero = fs.add_expression(Expression::f32(0.0)); // 3
    let one = fs.add_expression(Expression::f32(1.0)); // 4
    let color = fs.add_expression(Expression::compose(vec4_f32, vec![u, v, zero, one])); // 5
    fs.push_statement(Statement::return_value(color));
    let fs_handle = module.add_entry_point(EntryPoint::new(
        "fs_main",
        ShaderStage::Fragment,
        [0, 0, 0],
        fs,
    ));

    assert_eq!(vs_handle, EntryPointHandle::new(0));
    assert_eq!(fs_handle, EntryPointHandle::new(1));
    assert_eq!(module.entry_points.len(), 2);
    assert!(module.functions.is_empty());
    assert_eq!(module.global_variables.len(), 1);
    assert_eq!(module.global_expressions.len(), 0);
    assert_eq!(f32_ty, TypeHandle::new(0));
    assert_eq!(vec2_f32, TypeHandle::new(1));
    assert_eq!(vec3_f32, TypeHandle::new(2));
    assert_eq!(vec4_f32, TypeHandle::new(3));
    assert_eq!(mat4_f32, TypeHandle::new(4));
    assert_eq!(camera_ty, TypeHandle::new(5));
    assert_eq!(vertex_output, TypeHandle::new(6));
    assert_eq!(module.find_type("Camera"), Some(camera_ty));
    assert_eq!(module.find_type("VertexOutput"), Some(vertex_output));
    assert_eq!(module.find_entry_point_handle("vs_main", ShaderStage::Vertex), Some(vs_handle));
    assert_eq!(module.find_entry_point_handle("fs_main", ShaderStage::Fragment), Some(fs_handle));
    assert_eq!(module.find_entry_point_handle("fs_main", ShaderStage::Vertex), None);

    match module.get_global_variable(camera) {
        Some(variable) => {
            assert_eq!(variable.space, AddressSpace::Uniform);
            assert_eq!(variable.binding, Some(ResourceBinding::new(0, 0)));
            assert_eq!(variable.ty, camera_ty);
        }
        None => panic!("camera missing"),
    }
    match module.type_inner(camera_ty) {
        Some(TypeInner::Struct { members, size }) => {
            assert_eq!(*size, 64);
            assert_eq!(members.len(), 1);
            assert_eq!(members[0].name.as_deref(), Some("view_proj"));
            assert_eq!(members[0].ty, mat4_f32);
            assert_eq!(members[0].offset, 0);
            assert_eq!(members[0].align, 16);
            assert_eq!(members[0].size, 64);
            assert_eq!(members[0].binding, None);
        }
        other => panic!("expected the Camera struct, got {:?}", other),
    }
    match module.type_inner(vertex_output) {
        Some(TypeInner::Struct { members, size }) => {
            assert_eq!(*size, 32);
            assert_eq!(members.len(), 2);
            assert_eq!(
                members[0].binding,
                Some(Binding::built_in(BuiltIn::Position { invariant: false }))
            );
            assert_eq!(members[0].ty, vec4_f32);
            assert_eq!(
                members[1].binding,
                Some(Binding::Location {
                    location: 0,
                    interpolation: Some(Interpolation::Perspective),
                    sampling: Some(Sampling::Center),
                    blend_src: None
                })
            );
        }
        other => panic!("expected the VertexOutput struct, got {:?}", other),
    }

    match module.get_entry_point(vs_handle) {
        Some(entry) => {
            assert_eq!(entry.name, "vs_main");
            assert_eq!(entry.stage, ShaderStage::Vertex);
            assert_eq!(entry.workgroup_size, [0, 0, 0]);
            assert_eq!(entry.workgroup_size_overrides, None);
            assert_eq!(entry.function.arguments.len(), 2);
            assert_eq!(entry.function.arguments[0].binding, Some(Binding::location(0)));
            assert_eq!(entry.function.arguments[1].binding, Some(Binding::location(1)));
            match &entry.function.result {
                Some(result) => {
                    assert_eq!(result.ty, vertex_output);
                    assert_eq!(result.binding, None);
                }
                None => panic!("vs_main result missing"),
            }
            assert_eq!(entry.function.expressions.len(), 12);
            assert_eq!(
                expr_at(&entry.function, 8),
                &Expression::AccessIndex {
                    base: camera_ptr,
                    index: 0
                }
            );
            assert_eq!(
                expr_at(&entry.function, 9),
                &Expression::Load { pointer: view_proj_ptr }
            );
            assert_eq!(
                expr_at(&entry.function, 10),
                &Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: view_proj,
                    right: homogenous
                }
            );
            assert_eq!(
                expr_at(&entry.function, 11),
                &Expression::Compose {
                    ty: vertex_output,
                    components: vec![clip, uv]
                }
            );
            assert_eq!(
                entry.function.body.get(0),
                Some(&Statement::return_value(output))
            );
            check_expression_arena(&entry.function.expressions);
        }
        None => panic!("vs_main missing"),
    }
    match module.get_entry_point(fs_handle) {
        Some(entry) => {
            assert_eq!(entry.name, "fs_main");
            assert_eq!(entry.stage, ShaderStage::Fragment);
            assert_eq!(entry.workgroup_size, [0, 0, 0]);
            assert_eq!(
                entry.function.arguments[0].binding,
                Some(Binding::Location {
                    location: 0,
                    interpolation: Some(Interpolation::Perspective),
                    sampling: Some(Sampling::Center),
                    blend_src: None
                })
            );
            match &entry.function.result {
                Some(result) => {
                    assert_eq!(result.ty, vec4_f32);
                    assert_eq!(result.binding, Some(Binding::location(0)));
                }
                None => panic!("fs_main result missing"),
            }
            assert_eq!(entry.function.expressions.len(), 6);
            assert_eq!(
                expr_at(&entry.function, 5),
                &Expression::Compose {
                    ty: vec4_f32,
                    components: vec![u, v, zero, one]
                }
            );
            assert_eq!(
                entry.function.body.get(0),
                Some(&Statement::return_value(color))
            );
            check_expression_arena(&entry.function.expressions);
        }
        None => panic!("fs_main missing"),
    }
}

#[test]
fn source_stays_rattle_friendly() {
    let source = include_str!("../src/naga_ir.rs");
    // No closures, iterator adapters, unsafe blocks, panics or formatting
    // macros in the library source. (The module doc example is allowed to use
    // ordinary closure syntax because it is a Rust-doc test, not Rattle code.)
    assert!(!source.contains("unsafe {"));
    assert!(!source.contains(".iter()"));
    assert!(!source.contains(".collect()"));
    assert!(!source.contains("unwrap()"));
    assert!(!source.contains("expect("));
    assert!(!source.contains("panic!("));
    assert!(!source.contains("format!("));
    assert!(!source.contains("println!("));
    // Prove that the test is reading the actual IR source.
    assert!(source.contains("pub struct Module"));
    assert!(source.contains("pub enum Statement"));
    assert!(source.contains("pub enum Expression"));
    assert!(source.contains("pub struct EntryPoint"));
}

// ---------------------------------------------------------------------------
// Module directives and linear-indexing builtins (v0.8.0)
// ---------------------------------------------------------------------------

#[test]
fn module_directives_are_structured_and_alias_aware() {
    let mut module = Module::new();
    assert!(module.directives.is_empty());
    assert!(module.enabled_extensions().is_empty());
    assert!(module.required_extensions().is_empty());
    assert!(!module.is_extension_enabled("f16"));

    module
        .directives
        .push(ModuleDirective::enable("primitive-index"));
    module.directives.push(ModuleDirective::enable("f16"));
    module.directives.push(ModuleDirective::enable("f16"));
    module
        .directives
        .push(ModuleDirective::requires("unrestricted-pointer-parameters"));
    module.directives.push(ModuleDirective::diagnostic(
        DiagnosticSeverity::Off,
        "derivative_uniformity",
    ));

    assert_eq!(module.directives.len(), 5);
    assert_eq!(module.directives[0].kind, ModuleDirectiveKind::Enable);
    assert_eq!(module.directives[0].name, "primitive-index");
    assert_eq!(module.directives[0].severity, None);
    assert!(module.directives[0].is_enable());
    assert_eq!(module.directives[3].kind, ModuleDirectiveKind::Requires);
    assert!(module.directives[3].is_requires());
    assert_eq!(module.directives[4].kind, ModuleDirectiveKind::Diagnostic);
    assert!(module.directives[4].is_diagnostic());
    assert_eq!(module.directives[4].name, "derivative_uniformity");
    assert_eq!(module.directives[4].severity, Some(DiagnosticSeverity::Off));

    assert_eq!(
        module.enabled_extensions(),
        vec!["primitive_index".to_string(), "f16".to_string()]
    );
    assert_eq!(
        module.required_extensions(),
        vec!["unrestricted_pointer_parameters".to_string()]
    );
    assert!(module.is_extension_enabled("primitive_index"));
    assert!(module.is_extension_enabled("primitive-index"));
    assert!(module.is_extension_enabled("f16"));
    assert!(!module.is_extension_enabled("subgroups"));
    assert!(module.is_extension_required("unrestricted_pointer_parameters"));
    assert!(module.is_extension_required("unrestricted-pointer-parameters"));
    assert!(!module.is_extension_required("f16"));

    assert_eq!(DiagnosticSeverity::from_name("warning"), Some(DiagnosticSeverity::Warning));
    assert_eq!(DiagnosticSeverity::from_name("info"), Some(DiagnosticSeverity::Info));
    assert_eq!(DiagnosticSeverity::from_name("error"), Some(DiagnosticSeverity::Error));
    assert_eq!(DiagnosticSeverity::from_name("bogus"), None);
    assert_eq!(DiagnosticSeverity::Off.as_str(), "off");
    assert_eq!(ModuleDirectiveKind::Enable.as_str(), "enable");
    assert_eq!(ModuleDirectiveKind::Requires.as_str(), "requires");
    assert_eq!(ModuleDirectiveKind::Diagnostic.as_str(), "diagnostic");
}

#[test]
fn linear_indexing_builtins_have_wgsl_names() {
    assert_eq!(
        BuiltIn::GlobalInvocationIndex.wgsl_name(),
        "global_invocation_index"
    );
    assert_eq!(BuiltIn::WorkgroupIndex.wgsl_name(), "workgroup_index");
    assert_eq!(BuiltIn::PrimitiveIndex.wgsl_name(), "primitive_index");
    assert_eq!(BuiltIn::ClipDistances.wgsl_name(), "clip_distances");
}
