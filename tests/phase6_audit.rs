//! Independent auditor probes for the phase-6 Naga-style IR batch:
//! `naga_ir.rs` (data model), `wgsl_lower.rs` (WGSL AST -> IR) and
//! `naga_validate.rs` (IR validator).
//!
//! Expectations are derived from the WGSL spec, the pinned naga 31 sources in
//! `/tmp/wgpu-src/naga-*` and the documented IR contracts in the module
//! headers. Independent of the owner suites.

use wgpu_rattle::naga_ir::{
    AddressSpace, Arena, ArraySize, AtomicFunction, Barrier, BinaryOperator, Binding, BuiltIn, Constant,
    EntryPoint, Expression, ExpressionHandle, Function, FunctionArgument, FunctionHandle,
    FunctionResult, GlobalVariable, Interpolation, Literal, MathFunction, Module, Override,
    ResourceBinding, Scalar, ScalarKind, ShaderStage, Statement, StorageAccess, SwizzleComponent,
    TypeHandle, TypeInner, UnaryOperator, VectorSize,
};
use wgpu_rattle::naga_validate::{
    resolved_types_equal, validate_module, ModuleInfo, ResolvedBase, ResolvedType,
    ValidationErrorKind, ValidationFlags, ValidationOptions,
};
use wgpu_rattle::wgsl_lower::lower_module;
use wgpu_rattle::wgsl_parser::parse_module;
use wgpu_rattle::wgsl_semantics::SemanticProgram;

// ===========================================================================
// helpers
// ===========================================================================

fn lower_ok(source: &str) -> wgpu_rattle::naga_ir::Module {
    let ast = match parse_module(source) {
        Ok(ast) => ast,
        Err(error) => panic!("parse_module failed: {error:?}\n{source}"),
    };
    let semantics = match SemanticProgram::check(&ast) {
        Ok(program) => program,
        Err(errors) => panic!("semantic check failed: {errors:?}\n{source}"),
    };
    match lower_module(&ast, &semantics) {
        Ok(module) => module,
        Err(error) => panic!("lower_module failed: {error:?}\n{source}"),
    }
}

fn lower_err(source: &str) -> wgpu_rattle::wgsl_lower::LowerErrorKind {
    let ast = parse_module(source).expect("parse");
    let semantics = match SemanticProgram::check(&ast) {
        Ok(program) => program,
        Err(errors) => panic!("semantic check failed before lowering: {errors:?}\n{source}"),
    };
    match lower_module(&ast, &semantics) {
        Err(error) => error.kind,
        Ok(_) => panic!("lower_module unexpectedly ok for {source:?}"),
    }
}

fn validate_ok(module: &Module) -> ModuleInfo {
    match validate_module(module, &ValidationOptions::default()) {
        Ok(info) => info,
        Err(error) => panic!("validate_module failed: {error:?}"),
    }
}

fn validate_err(module: &Module) -> ValidationErrorKind {
    match validate_module(module, &ValidationOptions::default()) {
        Err(error) => error.kind,
        Ok(_) => panic!("validate_module unexpectedly ok for a malformed module"),
    }
}

fn validate_err_with(module: &Module, options: &ValidationOptions) -> ValidationErrorKind {
    match validate_module(module, options) {
        Err(error) => error.kind,
        Ok(_) => panic!("validate_module unexpectedly ok under custom options"),
    }
}

// ===========================================================================
// 1. naga_ir data model
// ===========================================================================

#[test]
fn naga_ir_data_model_probe() {
    // Scalar model: kinds, widths, classification helpers.
    assert_eq!(Scalar::F32.kind, ScalarKind::Float);
    assert_eq!(Scalar::F32.width, 4);
    assert_eq!(Scalar::F32.byte_size(), 4);
    assert_eq!(Scalar::F16.byte_size(), 2);
    assert_eq!(Scalar::I32.kind, ScalarKind::Sint);
    assert_eq!(Scalar::U32.kind, ScalarKind::Uint);
    assert!(Scalar::I32.is_integer() && Scalar::I32.is_signed());
    assert!(Scalar::U32.is_integer() && !Scalar::U32.is_signed());
    assert!(Scalar::F32.is_float() && Scalar::F32.is_numeric());
    assert!(Scalar::BOOL.is_bool() && !Scalar::BOOL.is_numeric());
    assert!(Scalar::ABSTRACT_INT.is_abstract() && Scalar::ABSTRACT_INT.is_integer());
    assert!(Scalar::ABSTRACT_FLOAT.is_abstract() && Scalar::ABSTRACT_FLOAT.is_float());
    assert!(!Scalar::I32.is_abstract());

    // Vector sizes.
    assert_eq!(VectorSize::Bi.count(), 2);
    assert_eq!(VectorSize::Tri.count(), 3);
    assert_eq!(VectorSize::Quad.count(), 4);
    assert_eq!(VectorSize::from_count(3), Some(VectorSize::Tri));
    assert_eq!(VectorSize::from_count(5), None);

    // Access / barrier / memory bitsets.
    assert_eq!(
        StorageAccess::READ_WRITE.0,
        StorageAccess::LOAD.0 | StorageAccess::STORE.0
    );
    assert!(StorageAccess::READ_WRITE_ATOMIC.contains(StorageAccess::ATOMIC));
    assert!(!StorageAccess::READ.contains(StorageAccess::STORE));
    assert!(Barrier::STORAGE.union(Barrier::WORK_GROUP).contains(Barrier::WORK_GROUP));
    assert!(Barrier::NONE.is_empty() && !Barrier::STORAGE.is_empty());
    assert_eq!(AddressSpace::Storage { access: StorageAccess::READ }.wgsl_name(), "storage");
    assert!(AddressSpace::Function.is_writable());
    assert!(AddressSpace::WorkGroup.is_writable());
    assert!(!AddressSpace::Uniform.is_writable());
    assert!(!AddressSpace::Storage { access: StorageAccess::READ }.is_writable());
    assert!(AddressSpace::Storage { access: StorageAccess::READ_WRITE }.is_writable());
    assert!(AddressSpace::Function.is_host_shareable() == false);
    assert!(AddressSpace::Uniform.is_host_shareable());

    // Arena basics and out-of-range lookups.
    let mut arena: Arena<u32> = Arena::new();
    assert!(arena.is_empty());
    assert_eq!(arena.append(10), 0);
    assert_eq!(arena.append(20), 1);
    assert_eq!(arena.get(0), Some(&10));
    assert_eq!(arena.get(2), None);
    assert!(arena.set(1, 21));
    assert!(!arena.set(5, 1));
    assert_eq!(arena.as_slice(), &[10, 21]);

    // Module add/get/find and out-of-range handle getters.
    let mut m = Module::new();
    let f32h = m.add_unnamed_type(TypeInner::Scalar(Scalar::F32));
    let named = m.add_named_type("Thing", TypeInner::Scalar(Scalar::U32));
    assert_eq!(m.get_type(f32h).map(|t| &t.inner), Some(&TypeInner::Scalar(Scalar::F32)));
    assert_eq!(m.find_type("Thing"), Some(named));
    assert_eq!(m.find_type("Nope"), None);
    assert_eq!(m.get_type(TypeHandle(u32::MAX)), None);
    assert_eq!(m.get_constant(wgpu_rattle::naga_ir::ConstantHandle(u32::MAX)), None);
    assert_eq!(m.get_function(FunctionHandle(u32::MAX)), None);
    assert_eq!(m.get_entry_point(wgpu_rattle::naga_ir::EntryPointHandle(u32::MAX)), None);

    // Type classification helpers.
    let v4 = m.add_unnamed_type(TypeInner::Vector { size: VectorSize::Quad, scalar: Scalar::F32 });
    let arr = m.add_unnamed_type(TypeInner::Array {
        base: f32h,
        size: ArraySize::Constant(4),
        stride: 4,
    });
    let dyn_arr = m.add_unnamed_type(TypeInner::Array {
        base: f32h,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    let img = m.add_unnamed_type(TypeInner::Image {
        dim: wgpu_rattle::naga_ir::ImageDimension::D2,
        arrayed: false,
        class: wgpu_rattle::naga_ir::ImageClass::Sampled {
            kind: wgpu_rattle::naga_ir::ScalarKind::Float,
            multi: false,
        },
    });
    assert!(!m.get_type(v4).unwrap().is_handle());
    assert!(m.get_type(img).unwrap().is_handle());
    assert!(m.get_type(arr).unwrap().inner.is_dynamic_array() == false);
    assert!(m.get_type(dyn_arr).unwrap().inner.is_dynamic_array());

    // Literals.
    assert_eq!(Literal::F32(1.0).scalar(), Scalar::F32);
    assert_eq!(Literal::I32(1).scalar(), Scalar::I32);
    assert_eq!(Literal::Bool(true).scalar(), Scalar::BOOL);
    assert!(Literal::AbstractInt(1).is_abstract());
    assert!(!Literal::U32(1).is_abstract());

    // Expression constructors.
    let lit = Expression::literal(Literal::I32(1));
    assert!(matches!(lit, Expression::Literal(Literal::I32(1))));
    assert!(matches!(Expression::u32(7), Expression::Literal(Literal::U32(7))));
    assert!(matches!(Expression::boolean(true), Expression::Literal(Literal::Bool(true))));
    assert!(matches!(Expression::zero_value(f32h), Expression::ZeroValue(h) if h == f32h));
    assert!(matches!(
        Expression::splat(VectorSize::Quad, ExpressionHandle(0)),
        Expression::Splat { size: VectorSize::Quad, value } if value == ExpressionHandle(0)
    ));
    assert!(matches!(
        Expression::binary(BinaryOperator::Add, ExpressionHandle(0), ExpressionHandle(1)),
        Expression::Binary { op: BinaryOperator::Add, .. }
    ));
    assert!(matches!(
        Expression::unary(UnaryOperator::Negate, ExpressionHandle(2)),
        Expression::Unary { op: UnaryOperator::Negate, .. }
    ));
    assert!(matches!(
        Expression::math(MathFunction::Sqrt, ExpressionHandle(3)),
        Expression::Math { fun: MathFunction::Sqrt, .. }
    ));
    assert!(matches!(
        Expression::swizzle(VectorSize::Bi, ExpressionHandle(4), [SwizzleComponent::X, SwizzleComponent::Y, SwizzleComponent::X, SwizzleComponent::X]),
        Expression::Swizzle { size: VectorSize::Bi, .. }
    ));
    assert!(matches!(
        Expression::access_index(ExpressionHandle(5), 2),
        Expression::AccessIndex { base, index: 2 } if base == ExpressionHandle(5)
    ));

    // Function helpers.
    let mut f = Function::new(Some("helper"));
    assert_eq!(f.add_argument(FunctionArgument::new(Some("x"), f32h)), 0);
    f.set_result(FunctionResult::new(f32h));
    let e0 = f.add_expression(Expression::f32(1.0));
    f.add_named_expression(e0, "one");
    assert_eq!(f.lookup_named_expression("one"), Some(e0));
    assert_eq!(f.expression_name(e0), Some("one"));
    assert_eq!(f.lookup_named_expression("missing"), None);
    assert_eq!(f.result_type(), Some(f32h));
    assert_eq!(f.get_argument(0).map(|a| a.name.as_deref()), Some(Some("x")));
    assert_eq!(f.get_argument(1).map(|a| a.name.as_deref()), None);
    let lv = f.add_local_variable(wgpu_rattle::naga_ir::LocalVariable::new(Some("v"), f32h));
    assert_eq!(f.get_local_variable(lv).map(|l| l.name.as_deref()), Some(Some("v")));
    assert!(matches!(
        f.add_expression(Expression::load(ExpressionHandle(0))),
        ExpressionHandle(1)
    ));
    assert_eq!(f.get_expression(ExpressionHandle(99)), None);

    // Binding / ResourceBinding constructors and override id.
    assert!(matches!(Binding::location(3), Binding::Location { location: 3, .. }));
    assert!(matches!(Binding::built_in(BuiltIn::VertexIndex), Binding::BuiltIn(BuiltIn::VertexIndex)));
    assert_eq!(ResourceBinding::new(2, 5).group, 2);
    assert_eq!(ResourceBinding::new(2, 5).binding, 5);
    let ov = Override::new(Some("O"), f32h, None).with_id(3);
    assert_eq!(ov.id, Some(3));

    // Block helpers.
    let mut block = wgpu_rattle::naga_ir::Block::new();
    assert!(block.is_empty());
    block.push(Statement::Return { value: None });
    assert_eq!(block.len(), 1);
    assert!(block.get(0).is_some() && block.get(1).is_none());

    // A minimal entry point can be built and validated.
    let mut m2 = Module::new();
    let mut cs = Function::new(Some("cs"));
    cs.push_statement(Statement::Return { value: None });
    m2.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [1, 1, 1], cs));
    let info = validate_ok(&m2);
    assert_eq!(info.entry_points.len(), 1);
    assert_eq!(info.entry_points[0].name, "cs");
}

// ===========================================================================
// 2. wgsl_lower — representative WGSL modules
// ===========================================================================

#[test]
fn lower_minimal_entries_probe() {
    let m = lower_ok("@compute @workgroup_size(8, 4, 2) fn cs() {}");
    assert_eq!(m.entry_points.len(), 1);
    let ep = &m.entry_points[0];
    assert_eq!(ep.name, "cs");
    assert_eq!(ep.stage, ShaderStage::Compute);
    assert_eq!(ep.workgroup_size, [8, 4, 2]);
    assert!(ep.workgroup_size_overrides.is_none());
    assert!(ep.function.body.is_empty());
    assert!(m.functions.is_empty());
    let info = validate_ok(&m);
    assert_eq!(info.entry_points[0].workgroup_size, [8, 4, 2]);
    assert_eq!(info.entry_points[0].stage, ShaderStage::Compute);

    let m = lower_ok(
        "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    );
    assert_eq!(m.entry_points.len(), 1);
    let ep = &m.entry_points[0];
    assert_eq!(ep.stage, ShaderStage::Vertex);
    assert_eq!(ep.workgroup_size, [0, 0, 0]);
    assert_eq!(ep.function.arguments.len(), 1);
    assert_eq!(
        ep.function.arguments[0].binding,
        Some(Binding::BuiltIn(BuiltIn::VertexIndex))
    );
    let result = ep.function.result.as_ref().expect("vertex result");
    assert_eq!(
        result.binding,
        Some(Binding::BuiltIn(BuiltIn::Position { invariant: false }))
    );
    assert_eq!(ep.function.body.len(), 1);
    assert!(matches!(ep.function.body.body[0], Statement::Return { value: Some(_) }));
    let info = validate_ok(&m);
    assert_eq!(info.entry_points[0].input_builtins, vec![BuiltIn::VertexIndex]);
    assert_eq!(info.entry_points[0].output_builtins.len(), 1);
    assert!(info.entry_points[0].output_builtins[0] == BuiltIn::Position { invariant: false });

    let m = lower_ok(
        "@fragment fn fs(@location(0) c: vec4<f32>) -> @location(0) vec4<f32> { return c; }",
    );
    let ep = &m.entry_points[0];
    assert_eq!(ep.stage, ShaderStage::Fragment);
    match ep.function.arguments[0].binding {
        Some(Binding::Location { location, interpolation, .. }) => {
            assert_eq!(location, 0);
            assert_eq!(interpolation, Some(Interpolation::Perspective));
        }
        ref other => panic!("fragment input binding: {other:?}"),
    }
    assert!(matches!(
        ep.function.result.as_ref().and_then(|r| r.binding.clone()),
        Some(Binding::Location { location: 0, interpolation: Some(Interpolation::Perspective), .. })
    ));
    validate_ok(&m);
}

#[test]
fn lower_types_layouts_and_bindings_probe() {
    let m = lower_ok(
        "struct S { a: f32, @align(16) b: vec2<f32>, c: f32 }\nvar<private> g: S;",
    );
    let sh = m.find_type("S").expect("S type");
    match &m.get_type(sh).unwrap().inner {
        TypeInner::Struct { members, size } => {
            assert_eq!(*size, 32, "struct size from semantics layout");
            assert_eq!(members.len(), 3);
            assert_eq!(members[0].name.as_deref(), Some("a"));
            assert_eq!((members[0].offset, members[0].align, members[0].size), (0, 4, 4));
            assert_eq!(members[1].name.as_deref(), Some("b"));
            assert_eq!((members[1].offset, members[1].align, members[1].size), (16, 16, 8));
            assert_eq!(members[2].name.as_deref(), Some("c"));
            assert_eq!((members[2].offset, members[2].align, members[2].size), (24, 4, 4));
        }
        other => panic!("S: {other:?}"),
    }
    assert_eq!(m.global_variables.len(), 1);
    let gh = m.find_global_variable("g").unwrap();
    let gv = m.get_global_variable(gh).unwrap();
    assert_eq!(gv.space, AddressSpace::Private);
    assert_eq!(gv.binding, None);
    assert!(gv.init.is_none());
    validate_ok(&m);

    // Array stride comes from the semantic layout (vec3<f32> stride 16).
    let m = lower_ok("alias A = array<vec3<f32>, 2>; var<private> a: A;");
    let ty = m.global_variables.as_slice()[0].ty;
    match &m.get_type(ty).unwrap().inner {
        TypeInner::Array { size, stride, .. } => {
            assert_eq!(*stride, 16);
            assert_eq!(*size, ArraySize::Constant(2));
        }
        other => panic!("array: {other:?}"),
    }
    validate_ok(&m);

    // Matrix type shape and layoutability.
    let m = lower_ok("alias M = mat2x3<f32>; var<private> mm: M;");
    let ty = m.global_variables.as_slice()[0].ty;
    match &m.get_type(ty).unwrap().inner {
        TypeInner::Matrix { columns, rows, scalar } => {
            assert_eq!((*columns, *rows, *scalar), (VectorSize::Bi, VectorSize::Tri, Scalar::F32));
        }
        other => panic!("matrix: {other:?}"),
    }
    validate_ok(&m);

    // Resource bindings, address spaces and storage access bits.
    let m = lower_ok(
        "@group(0) @binding(0) var<uniform> u: vec4<f32>;\n\
         @group(1) @binding(2) var<storage, read_write> s: array<u32>;\n\
         @group(1) @binding(3) var<storage, read> r: array<u32>;\n\
         @group(2) @binding(4) var t: texture_2d<f32>;\n\
         @group(2) @binding(5) var smp: sampler;\n\
         var<workgroup> w: array<f32, 4>;",
    );
    assert_eq!(m.global_variables.len(), 6);
    let get = |name: &str| -> &GlobalVariable {
        let h = m.find_global_variable(name).unwrap_or_else(|| panic!("{name}"));
        m.get_global_variable(h).unwrap()
    };
    let u = get("u");
    assert_eq!(u.space, AddressSpace::Uniform);
    assert_eq!(u.binding, Some(ResourceBinding::new(0, 0)));
    let s = get("s");
    assert_eq!(s.binding, Some(ResourceBinding::new(1, 2)));
    match s.space {
        AddressSpace::Storage { access } => {
            assert!(access.contains(StorageAccess::LOAD));
            assert!(access.contains(StorageAccess::STORE));
            // The lowerer advertises the ATOMIC permission on every writable
            // storage global (a superset; see `naga_storage_access` comment).
            assert_eq!(access, StorageAccess::READ_WRITE_ATOMIC);
        }
        other => panic!("s space: {other:?}"),
    }
    let r = get("r");
    match r.space {
        AddressSpace::Storage { access } => {
            assert!(access.contains(StorageAccess::LOAD));
            assert!(!access.contains(StorageAccess::STORE));
        }
        other => panic!("r space: {other:?}"),
    }
    let t = get("t");
    assert_eq!(t.space, AddressSpace::Handle);
    assert_eq!(t.binding, Some(ResourceBinding::new(2, 4)));
    assert!(m.get_type(t.ty).unwrap().is_handle());
    let smp = get("smp");
    assert_eq!(smp.space, AddressSpace::Handle);
    assert_eq!(smp.binding, Some(ResourceBinding::new(2, 5)));
    let w = get("w");
    assert_eq!(w.space, AddressSpace::WorkGroup);
    assert_eq!(w.binding, None);
    validate_ok(&m);
}

#[test]
fn lower_constants_overrides_and_workgroup_size_probe() {
    let m = lower_ok(
        "const N: u32 = 4u; const K = N * 2; override O: f32 = 1.5; override W: u32;\n\
         @compute @workgroup_size(W, 2) fn cs() {}",
    );
    assert_eq!(m.constants.len(), 2);
    let n = &m.constants.as_slice()[0];
    assert_eq!(n.name.as_deref(), Some("N"));
    assert_eq!(m.get_type(n.ty).unwrap().inner, TypeInner::Scalar(Scalar::U32));
    assert!(m.get_global_expression(n.init).is_some());
    // Both constants refer into the global expression arena, and operand
    // order holds (N's init before K's binary expression).
    assert_eq!(m.overrides.len(), 2);
    let o = &m.overrides.as_slice()[0];
    assert_eq!(o.name.as_deref(), Some("O"));
    assert_eq!(m.get_type(o.ty).unwrap().inner, TypeInner::Scalar(Scalar::F32));
    assert!(o.init.is_some());
    let w = &m.overrides.as_slice()[1];
    assert_eq!(w.name.as_deref(), Some("W"));
    assert!(w.init.is_none());

    let ep = &m.entry_points[0];
    assert_eq!(ep.workgroup_size[1], 2);
    let overrides = ep
        .workgroup_size_overrides
        .as_ref()
        .expect("override-dependent workgroup size");
    assert!(overrides[0].is_some(), "x dimension is the W override");
    assert!(overrides[1].is_none());
    assert!(overrides[2].is_none());
    let info = validate_ok(&m);
    assert_eq!(info.entry_points[0].workgroup_size[1], 2);
    assert!(info.entry_points[0].workgroup_size_overrides.is_some());
    drop(info);

    // A const workgroup size is fully static (no override array).
    let m = lower_ok("const X: u32 = 8u; @compute @workgroup_size(X, 4) fn cs() {}");
    assert_eq!(m.entry_points[0].workgroup_size, [8, 4, 1]);
    assert!(m.entry_points[0].workgroup_size_overrides.is_none());
    validate_ok(&m);
}

#[test]
fn lower_control_flow_and_calls_probe() {
    let src = r#"
fn helper(x: i32) -> i32 { return x + 1; }
@compute @workgroup_size(1)
fn cs() {
    var sum: i32 = 0;
    for (var i: i32 = 0; i < 4; i++) {
        if i % 2 == 0 {
            sum = sum + helper(i);
        } else {
            sum = sum - 1;
        }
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
    let m = lower_ok(src);
    assert_eq!(m.functions.len(), 1);
    assert_eq!(m.entry_points.len(), 1);
    assert_eq!(m.functions.as_slice()[0].name.as_deref(), Some("helper"));
    let ep = &m.entry_points[0];
    assert!(!ep.function.body.is_empty(), "lowered body must not be empty");
    let info = validate_ok(&m);
    let calls = &info.entry_points[0].function.called_functions;
    assert!(calls.contains(&FunctionHandle(0)), "entry point calls helper: {calls:?}");
    // Loop lowering: `loop` with a continuing block and break_if becomes a
    // Loop statement with a non-empty continuing block and Some(break_if).
    let mut found_loop = false;
    let mut found_break_if = false;
    let mut found_nonempty_continuing = false;
    let mut found_if = false;
    let mut found_call = false;
    let mut stack: Vec<&Statement> = Vec::new();
    let mut bi = 0;
    while bi < ep.function.body.body.len() {
        stack.push(&ep.function.body.body[bi]);
        bi += 1;
    }
    while let Some(st) = stack.pop() {
        match st {
            Statement::Loop { body, continuing, break_if } => {
                found_loop = true;
                if break_if.is_some() {
                    found_break_if = true;
                }
                if !continuing.is_empty() {
                    found_nonempty_continuing = true;
                }
                let mut li = 0;
                while li < body.body.len() {
                    stack.push(&body.body[li]);
                    li += 1;
                }
                let mut ci = 0;
                while ci < continuing.body.len() {
                    stack.push(&continuing.body[ci]);
                    ci += 1;
                }
            }
            Statement::If { accept, reject, .. } => {
                found_if = true;
                let mut ai = 0;
                while ai < accept.body.len() {
                    stack.push(&accept.body[ai]);
                    ai += 1;
                }
                let mut ri = 0;
                while ri < reject.body.len() {
                    stack.push(&reject.body[ri]);
                    ri += 1;
                }
            }
            Statement::Call { .. } => found_call = true,
            Statement::Block(b) => {
                let mut k = 0;
                while k < b.body.len() {
                    stack.push(&b.body[k]);
                    k += 1;
                }
            }
            _ => {}
        }
    }
    assert!(found_loop, "loop/while lowered to Loop");
    assert!(found_break_if, "the `break if` loop keeps its break_if condition");
    assert!(found_nonempty_continuing, "the continuing block's statement is kept");
    assert!(found_if, "if/else lowered");
    assert!(found_call, "helper call lowered to Statement::Call");
    // Named `let` expressions are recorded in insertion order.
    let names: Vec<&str> = ep
        .function
        .named_expressions
        .iter()
        .map(|n| n.name.as_str())
        .collect();
    for expected in ["a", "b", "c", "d", "e", "f", "g"] {
        assert!(names.contains(&expected), "named expression {expected} missing: {names:?}");
    }
}

#[test]
fn lower_pointers_atomics_barriers_and_textures_probe() {
    let m = lower_ok(
        "var<workgroup> w: array<atomic<u32>, 2>;\n\
         var<workgroup> wa: array<u32, 2>;\n\
         @compute @workgroup_size(1) fn cs() {\n\
             var x: i32 = 0;\n\
             let p = &x;\n\
             *p = 5;\n\
             let y = *p;\n\
             atomicAdd(&w[0], 1u);\n\
             workgroupBarrier();\n\
             let v = workgroupUniformLoad(&wa[0]);\n\
         }",
    );
    assert_eq!(m.entry_points.len(), 1);
    let f = &m.entry_points[0].function;
    let mut has_atomic = false;
    let mut has_barrier = false;
    let mut has_uniform_load = false;
    let mut has_store = false;
    let mut i = 0;
    while i < f.body.body.len() {
        match &f.body.body[i] {
            Statement::Atomic { .. } => has_atomic = true,
            Statement::ControlBarrier(_) | Statement::MemoryBarrier(_) => has_barrier = true,
            Statement::WorkGroupUniformLoad { .. } => has_uniform_load = true,
            Statement::Store { .. } => has_store = true,
            _ => {}
        }
        i += 1;
    }
    assert!(has_atomic, "atomicAdd -> Statement::Atomic");
    assert!(has_barrier, "workgroupBarrier -> a barrier statement");
    assert!(has_uniform_load, "workgroupUniformLoad -> Statement::WorkGroupUniformLoad");
    assert!(has_store, "*p = 5 -> Statement::Store");
    validate_ok(&m);

    let m = lower_ok(
        "@group(0) @binding(0) var t: texture_2d<f32>;\n\
         @group(0) @binding(1) var s: sampler;\n\
         @fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
             return textureSample(t, s, uv);\n\
         }",
    );
    let info = validate_ok(&m);
    let f = &m.entry_points[0].function;
    let mut has_sample = false;
    let mut ei = 0;
    while ei < f.expressions.as_slice().len() {
        if matches!(f.expressions.as_slice()[ei], Expression::ImageSample { .. }) {
            has_sample = true;
        }
        ei += 1;
    }
    assert!(has_sample, "textureSample -> Expression::ImageSample");
    assert_eq!(info.entry_points[0].function.expression_types.len(), f.expressions.len());
}

// ===========================================================================
// 3. naga_validate — type arena rules
// ===========================================================================

fn type_module(inner: TypeInner) -> Module {
    let mut m = Module::new();
    m.add_unnamed_type(inner);
    m
}

fn f32_type(m: &mut Module) -> TypeHandle {
    m.add_unnamed_type(TypeInner::Scalar(Scalar::F32))
}

fn i32_type(m: &mut Module) -> TypeHandle {
    m.add_unnamed_type(TypeInner::Scalar(Scalar::I32))
}

fn u32_type(m: &mut Module) -> TypeHandle {
    m.add_unnamed_type(TypeInner::Scalar(Scalar::U32))
}

fn bool_type(m: &mut Module) -> TypeHandle {
    m.add_unnamed_type(TypeInner::Scalar(Scalar::BOOL))
}

fn attach_compute(m: &mut Module, expressions: Vec<Expression>, body: Vec<Statement>) {
    let mut f = Function::new(Some("cs"));
    let mut i = 0;
    while i < expressions.len() {
        f.add_expression(expressions[i].clone());
        i += 1;
    }
    let mut b = 0;
    while b < body.len() {
        f.push_statement(body[b].clone());
        b += 1;
    }
    m.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [1, 1, 1], f));
}

#[test]
fn validate_type_arena_probe() {
    // Scalars.
    assert_eq!(
        validate_err(&type_module(TypeInner::Scalar(Scalar::new(ScalarKind::Float, 3)))),
        ValidationErrorKind::InvalidScalarWidth
    );
    assert_eq!(
        validate_err(&type_module(TypeInner::Scalar(Scalar::new(ScalarKind::Bool, 4)))),
        ValidationErrorKind::InvalidScalarWidth
    );
    assert_eq!(
        validate_err(&type_module(TypeInner::Scalar(Scalar::ABSTRACT_INT))),
        ValidationErrorKind::AbstractScalar
    );
    assert_eq!(
        validate_err_with(
            &type_module(TypeInner::Scalar(Scalar::F16)),
            &ValidationOptions::wgsl_core()
        ),
        ValidationErrorKind::MissingCapability
    );
    assert!(validate_module(&type_module(TypeInner::Scalar(Scalar::F16)), &ValidationOptions::default()).is_ok());
    assert_eq!(
        validate_err_with(
            &type_module(TypeInner::Scalar(Scalar::I64)),
            &ValidationOptions::wgsl_core()
        ),
        ValidationErrorKind::MissingCapability
    );
    // Matrix element must be float.
    assert_eq!(
        validate_err(&type_module(TypeInner::Matrix {
            columns: VectorSize::Bi,
            rows: VectorSize::Bi,
            scalar: Scalar::I32,
        })),
        ValidationErrorKind::MatrixElementNotFloat
    );
    // Atomics: only 32/64-bit integers.
    assert_eq!(
        validate_err(&type_module(TypeInner::Atomic(Scalar::F32))),
        ValidationErrorKind::InvalidAtomicScalar
    );
    assert_eq!(
        validate_err(&type_module(TypeInner::Atomic(Scalar::BOOL))),
        ValidationErrorKind::InvalidAtomicScalar
    );
    assert!(validate_module(&type_module(TypeInner::Atomic(Scalar::U32)), &ValidationOptions::default()).is_ok());

    // Pointer rules.
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    m.add_unnamed_type(TypeInner::Pointer { base: f32h, space: AddressSpace::Handle });
    assert_eq!(validate_err(&m), ValidationErrorKind::InvalidPointerSpace);

    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    let dynh = m.add_unnamed_type(TypeInner::Array {
        base: f32h,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    m.add_unnamed_type(TypeInner::Pointer { base: dynh, space: AddressSpace::Function });
    assert_eq!(validate_err(&m), ValidationErrorKind::PointerToUnsized);

    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    let dynh = m.add_unnamed_type(TypeInner::Array {
        base: f32h,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    m.add_unnamed_type(TypeInner::Pointer {
        base: dynh,
        space: AddressSpace::Storage { access: StorageAccess::READ },
    });
    assert!(validate_module(&m, &ValidationOptions::default()).is_ok());

    // Array stride rules.
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    m.add_unnamed_type(TypeInner::Array { base: f32h, size: ArraySize::Constant(4), stride: 6 });
    assert_eq!(validate_err(&m), ValidationErrorKind::InvalidArrayStride);

    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    m.add_unnamed_type(TypeInner::Array { base: f32h, size: ArraySize::Constant(4), stride: 2 });
    assert_eq!(validate_err(&m), ValidationErrorKind::InvalidArrayStride);

    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    m.add_unnamed_type(TypeInner::Array { base: f32h, size: ArraySize::Constant(0), stride: 4 });
    assert_eq!(validate_err(&m), ValidationErrorKind::InvalidArraySize);

    // Empty struct.
    assert_eq!(
        validate_err(&type_module(TypeInner::Struct { members: Vec::new(), size: 0 })),
        ValidationErrorKind::EmptyStruct
    );

    // Struct overlap: member 0 claims size 8 at offset 0, member 1 starts at 4.
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    m.add_unnamed_type(TypeInner::Struct {
        members: vec![
            wgpu_rattle::naga_ir::StructMember {
                name: Some("a".to_string()),
                ty: f32h,
                binding: None,
                offset: 0,
                align: 4,
                size: 8,
            },
            wgpu_rattle::naga_ir::StructMember {
                name: Some("b".to_string()),
                ty: f32h,
                binding: None,
                offset: 4,
                align: 4,
                size: 4,
            },
        ],
        size: 12,
    });
    assert_eq!(validate_err(&m), ValidationErrorKind::StructMemberOverlap);

    // Member alignment below natural alignment.
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    m.add_unnamed_type(TypeInner::Struct {
        members: vec![wgpu_rattle::naga_ir::StructMember {
            name: Some("a".to_string()),
            ty: f32h,
            binding: None,
            offset: 0,
            align: 2,
            size: 4,
        }],
        size: 4,
    });
    assert_eq!(validate_err(&m), ValidationErrorKind::StructMemberAlignment);

    // Runtime-sized array must be the last member and only arrays may be unsized.
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    let dynh = m.add_unnamed_type(TypeInner::Array {
        base: f32h,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    m.add_unnamed_type(TypeInner::Struct {
        members: vec![
            wgpu_rattle::naga_ir::StructMember {
                name: Some("a".to_string()),
                ty: dynh,
                binding: None,
                offset: 0,
                align: 4,
                size: 0,
            },
            wgpu_rattle::naga_ir::StructMember {
                name: Some("b".to_string()),
                ty: f32h,
                binding: None,
                offset: 0,
                align: 4,
                size: 4,
            },
        ],
        size: 4,
    });
    assert_eq!(validate_err(&m), ValidationErrorKind::InvalidDynamicArrayPosition);

    // Self-referential struct → CyclicType.
    let mut m = Module::new();
    m.add_unnamed_type(TypeInner::Struct {
        members: vec![wgpu_rattle::naga_ir::StructMember {
            name: Some("self".to_string()),
            ty: TypeHandle(0),
            binding: None,
            offset: 0,
            align: 4,
            size: 4,
        }],
        size: 4,
    });
    assert_eq!(validate_err(&m), ValidationErrorKind::CyclicType);

    // Type size limit (custom max_type_size).
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    m.add_unnamed_type(TypeInner::Array { base: f32h, size: ArraySize::Constant(8), stride: 4 });
    let mut options = ValidationOptions::default();
    options.max_type_size = 16;
    assert_eq!(validate_err_with(&m, &options), ValidationErrorKind::TypeTooLarge);
    assert!(validate_module(&m, &ValidationOptions::default()).is_ok());
}

// ===========================================================================
// 4. naga_validate — expression and statement typing
// ===========================================================================

#[test]
fn validate_expression_typing_probe() {
    // Valid binary expression: operand ordering holds and the result type is
    // the component type (i32) resolved structurally.
    let mut m = Module::new();
    let i32h = i32_type(&mut m);
    attach_compute(
        &mut m,
        vec![
            Expression::i32(1),
            Expression::i32(2),
            Expression::binary(BinaryOperator::Add, ExpressionHandle(0), ExpressionHandle(1)),
        ],
        vec![],
    );
    let info = validate_ok(&m);
    let f = &info.entry_points[0].function;
    let ty = *f.expression_type(ExpressionHandle(2)).expect("type of Add");
    assert!(
        resolved_types_equal(&m, ty, ResolvedType::value(ResolvedBase::Scalar(Scalar::I32)))
            || resolved_types_equal(&m, ty, ResolvedType::value(ResolvedBase::Type(i32h))),
        "Add result type: {ty:?}"
    );

    // Operand must have a smaller arena index than its user.
    let mut m = Module::new();
    let _ = i32_type(&mut m);
    attach_compute(
        &mut m,
        vec![
            Expression::i32(1),
            Expression::binary(BinaryOperator::Add, ExpressionHandle(1), ExpressionHandle(0)),
        ],
        vec![],
    );
    assert_eq!(validate_err(&m), ValidationErrorKind::ExpressionOperandOutOfOrder);

    // Operand handle out of range.
    let mut m = Module::new();
    let _ = i32_type(&mut m);
    attach_compute(
        &mut m,
        vec![
            Expression::i32(1),
            Expression::binary(BinaryOperator::Add, ExpressionHandle(0), ExpressionHandle(9)),
        ],
        vec![],
    );
    let k = validate_err(&m);
    assert!(
        k == ValidationErrorKind::InvalidExpressionOperand || k == ValidationErrorKind::InvalidHandle,
        "out-of-range operand error kind: {k:?}"
    );

    // Abstract and non-finite literals are invalid in a validated module.
    let mut m = Module::new();
    let _ = i32_type(&mut m);
    attach_compute(&mut m, vec![Expression::literal(Literal::AbstractInt(1))], vec![]);
    assert_eq!(validate_err(&m), ValidationErrorKind::AbstractLiteral);

    let mut m = Module::new();
    let _ = f32_type(&mut m);
    attach_compute(&mut m, vec![Expression::f32(f32::INFINITY)], vec![]);
    assert_eq!(validate_err(&m), ValidationErrorKind::LiteralNotFinite);

    let mut m = Module::new();
    let _ = f32_type(&mut m);
    attach_compute(&mut m, vec![Expression::f32(f32::NAN)], vec![]);
    assert_eq!(validate_err(&m), ValidationErrorKind::LiteralNotFinite);

    // Unary operator typing.
    let mut m = Module::new();
    let _ = i32_type(&mut m);
    attach_compute(
        &mut m,
        vec![Expression::i32(1), Expression::unary(UnaryOperator::LogicalNot, ExpressionHandle(0))],
        vec![],
    );
    assert_eq!(validate_err(&m), ValidationErrorKind::InvalidUnaryOperand);

    let mut m = Module::new();
    let _ = f32_type(&mut m);
    attach_compute(
        &mut m,
        vec![Expression::f32(1.0), Expression::unary(UnaryOperator::BitwiseNot, ExpressionHandle(0))],
        vec![],
    );
    assert_eq!(validate_err(&m), ValidationErrorKind::InvalidUnaryOperand);

    // Binary operand typing: i32 + bool is invalid.
    let mut m = Module::new();
    let _ = i32_type(&mut m);
    let _ = bool_type(&mut m);
    attach_compute(
        &mut m,
        vec![
            Expression::i32(1),
            Expression::boolean(true),
            Expression::binary(BinaryOperator::Add, ExpressionHandle(0), ExpressionHandle(1)),
        ],
        vec![],
    );
    assert_eq!(validate_err(&m), ValidationErrorKind::InvalidBinaryOperand);

    // Select requires a scalar bool condition and matching operands.
    let mut m = Module::new();
    let _ = i32_type(&mut m);
    attach_compute(
        &mut m,
        vec![
            Expression::i32(1),
            Expression::i32(2),
            Expression::i32(3),
            Expression::select(ExpressionHandle(0), ExpressionHandle(1), ExpressionHandle(2)),
        ],
        vec![],
    );
    assert_eq!(validate_err(&m), ValidationErrorKind::InvalidSelectOperand);

    // AccessIndex out of bounds on a vec2.
    let mut m = Module::new();
    let _f32h = f32_type(&mut m);
    let _vec2 = m.add_unnamed_type(TypeInner::Vector { size: VectorSize::Bi, scalar: Scalar::F32 });
    attach_compute(
        &mut m,
        vec![
            Expression::f32(1.0),
            Expression::splat(VectorSize::Bi, ExpressionHandle(0)),
            Expression::access_index(ExpressionHandle(1), 2),
        ],
        vec![],
    );
    assert_eq!(validate_err(&m), ValidationErrorKind::AccessOutOfBounds);

    // Negative literal index on a vector is Distinct from OOB.
    let mut m = Module::new();
    let _ = f32_type(&mut m);
    let _vec2 = m.add_unnamed_type(TypeInner::Vector { size: VectorSize::Bi, scalar: Scalar::F32 });
    attach_compute(
        &mut m,
        vec![
            Expression::f32(1.0),
            Expression::splat(VectorSize::Bi, ExpressionHandle(0)),
            Expression::i32(-1),
            Expression::access(ExpressionHandle(1), ExpressionHandle(2)),
        ],
        vec![],
    );
    assert_eq!(validate_err(&m), ValidationErrorKind::NegativeAccessIndex);

    // If condition must be a scalar bool.
    let mut m = Module::new();
    let _ = i32_type(&mut m);
    attach_compute(
        &mut m,
        vec![Expression::i32(1)],
        vec![Statement::If {
            condition: ExpressionHandle(0),
            accept: wgpu_rattle::naga_ir::Block::new(),
            reject: wgpu_rattle::naga_ir::Block::new(),
        }],
    );
    assert_eq!(validate_err(&m), ValidationErrorKind::InvalidIfCondition);
}

#[test]
fn validate_statement_rules_probe() {
    // Break / continue outside loops.
    let mut m = Module::new();
    let _ = i32_type(&mut m);
    attach_compute(&mut m, vec![], vec![Statement::Break]);
    assert_eq!(validate_err(&m), ValidationErrorKind::BreakOutsideLoopOrSwitch);

    let mut m = Module::new();
    let _ = i32_type(&mut m);
    attach_compute(&mut m, vec![], vec![Statement::Continue]);
    assert_eq!(validate_err(&m), ValidationErrorKind::ContinueOutsideLoop);

    // Returning a value from a void compute entry point.
    let mut m = Module::new();
    let _ = i32_type(&mut m);
    attach_compute(
        &mut m,
        vec![Expression::i32(1)],
        vec![Statement::Return { value: Some(ExpressionHandle(0)) }],
    );
    let k = validate_err(&m);
    assert!(
        k == ValidationErrorKind::ReturnTypeMismatch
            || k == ValidationErrorKind::InvalidReturnSpot
            || k == ValidationErrorKind::UnexpectedComputeShaderResult,
        "return value in void entry: {k:?}"
    );

    // Store pointer must be a pointer.
    let mut m = Module::new();
    let _ = i32_type(&mut m);
    attach_compute(
        &mut m,
        vec![Expression::i32(1), Expression::i32(2)],
        vec![Statement::Store { pointer: ExpressionHandle(0), value: ExpressionHandle(1) }],
    );
    assert_eq!(validate_err(&m), ValidationErrorKind::InvalidStorePointer);

    // Store type mismatch through a pointer to private i32.
    let mut m = Module::new();
    let i32h = i32_type(&mut m);
    let _f32h = f32_type(&mut m);
    let g = m.add_global_variable(GlobalVariable::new(Some("g"), AddressSpace::Private, i32h));
    attach_compute(
        &mut m,
        vec![Expression::global_variable(g), Expression::f32(1.0)],
        vec![Statement::Store { pointer: ExpressionHandle(0), value: ExpressionHandle(1) }],
    );
    let k = validate_err(&m);
    assert_eq!(k, ValidationErrorKind::StoreTypeMismatch);

    // Writing through a uniform pointer is rejected.
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    let g = m.add_global_variable(
        GlobalVariable::new(Some("u"), AddressSpace::Uniform, f32h)
            .with_binding(0, 0),
    );
    attach_compute(
        &mut m,
        vec![Expression::global_variable(g), Expression::f32(1.0)],
        vec![Statement::Store { pointer: ExpressionHandle(0), value: ExpressionHandle(1) }],
    );
    assert_eq!(validate_err(&m), ValidationErrorKind::StoreToReadOnly);

    // A global expression may not contain function-only variants.
    let mut m = Module::new();
    m.add_global_expression(Expression::load(ExpressionHandle(0)));
    assert_eq!(validate_err(&m), ValidationErrorKind::ExpressionNotAllowedInGlobal);

    // Constant initializers must be const expressions: an override is not.
    let mut m = Module::new();
    let i32h = i32_type(&mut m);
    let o = m.add_override(Override::new(Some("O"), i32h, None));
    let e = m.add_global_expression(Expression::override_value(o));
    m.add_constant(Constant::new(Some("C"), i32h, e));
    let k = validate_err(&m);
    assert_eq!(k, ValidationErrorKind::ConstantInitializerNotConst);

    // Override initializer must match the override type.
    let mut m = Module::new();
    let i32h = i32_type(&mut m);
    let _ = f32_type(&mut m);
    let e = m.add_global_expression(Expression::f32(1.0));
    m.add_override(Override::new(Some("O"), i32h, Some(e)));
    assert_eq!(validate_err(&m), ValidationErrorKind::OverrideInitializerTypeMismatch);

    // Overrides without default: accepted by default, rejected when required.
    let mut m = Module::new();
    let u32h = u32_type(&mut m);
    m.add_override(Override::new(Some("W"), u32h, None));
    assert!(validate_module(&m, &ValidationOptions::default()).is_ok());
    assert_eq!(
        validate_err_with(
            &m,
            &ValidationOptions::default().with_require_override_initializers(true)
        ),
        ValidationErrorKind::OverrideMissingInitializer
    );

    // Duplicate override ids.
    let mut m = Module::new();
    let u32h = u32_type(&mut m);
    let ev = m.add_global_expression(Expression::u32(1));
    m.add_override(Override::new(Some("A"), u32h, Some(ev)).with_id(1));
    m.add_override(Override::new(Some("B"), u32h, Some(ev)).with_id(1));
    assert_eq!(validate_err(&m), ValidationErrorKind::DuplicateOverrideId);

    // Global variable binding rules.
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    m.add_global_variable(GlobalVariable::new(Some("u"), AddressSpace::Uniform, f32h));
    assert_eq!(validate_err(&m), ValidationErrorKind::GlobalVariableBindingMissing);

    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    m.add_global_variable(
        GlobalVariable::new(Some("p"), AddressSpace::Private, f32h)
            .with_binding(0, 0),
    );
    assert_eq!(validate_err(&m), ValidationErrorKind::GlobalVariableBindingUnexpected);

    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    let e = m.add_global_expression(Expression::f32(1.0));
    m.add_global_variable(
        GlobalVariable::new(Some("u"), AddressSpace::Uniform, f32h)
            .with_binding(0, 0)
            .with_init(e),
    );
    assert_eq!(validate_err(&m), ValidationErrorKind::GlobalVariableInitNotAllowed);

    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    m.add_global_variable(GlobalVariable::new(Some("x"), AddressSpace::Function, f32h));
    assert_eq!(validate_err(&m), ValidationErrorKind::InvalidGlobalVariableSpace);
}

#[test]
fn validate_calls_entrypoints_and_flags_probe() {
    // Recursive call (self-call) is rejected.
    let mut m = Module::new();
    let i32h = i32_type(&mut m);
    let mut f = Function::new(Some("rec"));
    f.set_result(FunctionResult::new(i32h));
    let cr = f.add_expression(Expression::call_result(FunctionHandle(0)));
    f.push_statement(Statement::Call {
        function: FunctionHandle(0),
        arguments: Vec::new(),
        result: Some(cr),
    });
    f.push_statement(Statement::Return { value: Some(cr) });
    m.add_function(f);
    assert_eq!(validate_err(&m), ValidationErrorKind::RecursiveCall);

    // A valid helper call + entry point calling it.
    let mut m = Module::new();
    let i32h = i32_type(&mut m);
    let mut helper = Function::new(Some("helper"));
    helper.set_result(FunctionResult::new(i32h));
    let one = helper.add_expression(Expression::i32(1));
    helper.push_statement(Statement::Return { value: Some(one) });
    m.add_function(helper);
    let mut cs = Function::new(Some("cs"));
    let cr = cs.add_expression(Expression::call_result(FunctionHandle(0)));
    cs.push_statement(Statement::Call {
        function: FunctionHandle(0),
        arguments: Vec::new(),
        result: Some(cr),
    });
    cs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [1, 1, 1], cs));
    let info = validate_ok(&m);
    assert!(info.entry_points[0].function.called_functions.contains(&FunctionHandle(0)));

    // Duplicate entry-point (name, stage).
    let mut m = Module::new();
    let _ = i32_type(&mut m);
    m.add_entry_point(EntryPoint::new("e", ShaderStage::Compute, [1, 1, 1], Function::new(Some("e"))));
    m.add_entry_point(EntryPoint::new("e", ShaderStage::Compute, [1, 1, 1], Function::new(Some("e"))));
    assert_eq!(validate_err(&m), ValidationErrorKind::EntryPointConflict);

    // Compute entry point with a result is rejected.
    let mut m = Module::new();
    let i32h = i32_type(&mut m);
    let mut cs = Function::new(Some("cs"));
    cs.set_result(FunctionResult::new(i32h));
    cs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [1, 1, 1], cs));
    let k = validate_err(&m);
    assert_eq!(k, ValidationErrorKind::UnexpectedComputeShaderResult);

    // Vertex entry point without a position output.
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    let mut vs = Function::new(Some("vs"));
    vs.set_result(FunctionResult::new(f32h).with_binding(Binding::location(0)));
    vs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("vs", ShaderStage::Vertex, [0, 0, 0], vs));
    let k = validate_err(&m);
    assert_eq!(k, ValidationErrorKind::MissingVertexOutputPosition);

    // A vertex builtin on a fragment input is invalid for the stage.
    let mut m = Module::new();
    let u32h = u32_type(&mut m);
    let mut fs = Function::new(Some("fs"));
    fs.add_argument(FunctionArgument::new(Some("i"), u32h).with_binding(Binding::built_in(BuiltIn::VertexIndex)));
    fs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], fs));
    let k = validate_err(&m);
    assert!(
        k == ValidationErrorKind::InvalidBuiltInStage
            || k == ValidationErrorKind::InvalidBuiltInType
            || k == ValidationErrorKind::InvalidBindingForStage,
        "vertex_index on fragment input: {k:?}"
    );

    // Integer location without Flat interpolation is rejected.
    let mut m = Module::new();
    let i32h = i32_type(&mut m);
    let mut vs = Function::new(Some("vs"));
    vs.set_result(FunctionResult::new(i32h).with_binding(Binding::location(0)));
    vs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("vs", ShaderStage::Vertex, [0, 0, 0], vs));
    assert_eq!(validate_err(&m), ValidationErrorKind::InvalidInterpolation);

    // Workgroup size zero is out of range (product must be non-zero).
    let mut m = Module::new();
    let _ = i32_type(&mut m);
    m.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [0, 1, 1], Function::new(Some("cs"))));
    assert_eq!(validate_err(&m), ValidationErrorKind::WorkgroupSizeOutOfRange);

    // Caller-provided workgroup limit.
    let mut m = Module::new();
    let _ = i32_type(&mut m);
    m.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [8, 8, 1], Function::new(Some("cs"))));
    let options = ValidationOptions::default().with_max_workgroup_invocations(16);
    assert_eq!(validate_err_with(&m, &options), ValidationErrorKind::WorkgroupSizeOutOfRange);
    assert!(validate_module(&m, &ValidationOptions::default()).is_ok());

    // Flags: disabling STRUCT_LAYOUTS accepts a structurally overlapping struct.
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    m.add_unnamed_type(TypeInner::Struct {
        members: vec![
            wgpu_rattle::naga_ir::StructMember {
                name: Some("a".to_string()),
                ty: f32h,
                binding: None,
                offset: 0,
                align: 4,
                size: 8,
            },
            wgpu_rattle::naga_ir::StructMember {
                name: Some("b".to_string()),
                ty: f32h,
                binding: None,
                offset: 4,
                align: 4,
                size: 4,
            },
        ],
        size: 12,
    });
    assert_eq!(validate_err(&m), ValidationErrorKind::StructMemberOverlap);
    let relaxed = ValidationOptions::default().with_flags(ValidationFlags::NONE);
    assert!(validate_module(&m, &relaxed).is_ok());
}

// ===========================================================================
// 5. wgsl_lower — override arrays, IO bindings, swizzles, pointers, textures
// ===========================================================================

#[test]
fn lower_override_array_and_io_binding_probe() {
    // Override-sized array → ArraySize::Pending(override handle).
    let m = lower_ok("override N: u32; var<workgroup> w: array<f32, N>;");
    let w = m.get_global_variable(m.find_global_variable("w").unwrap()).unwrap();
    match &m.get_type(w.ty).unwrap().inner {
        TypeInner::Array { size, .. } => match size {
            ArraySize::Pending(h) => assert_eq!(h.index(), 0, "pending override handle"),
            other => panic!("expected Pending, got {other:?}"),
        },
        other => panic!("array: {other:?}"),
    }
    validate_ok(&m);

    // An override with a default is a known constant → Constant(4).
    let m = lower_ok("override N: u32 = 4u; var<workgroup> w: array<f32, N>;");
    let w = m.get_global_variable(m.find_global_variable("w").unwrap()).unwrap();
    match &m.get_type(w.ty).unwrap().inner {
        TypeInner::Array { size, stride, .. } => {
            assert_eq!(*size, ArraySize::Constant(4));
            assert_eq!(*stride, 4);
        }
        other => panic!("array: {other:?}"),
    }
    validate_ok(&m);

    // @id on override.
    let m = lower_ok("@id(7) override O: u32 = 1u;");
    assert_eq!(m.overrides.as_slice()[0].id, Some(7));
    validate_ok(&m);

    // Global initializer: a global expression with the global's type.
    let m = lower_ok("var<private> g: i32 = 5;");
    let g = m.get_global_variable(m.find_global_variable("g").unwrap()).unwrap();
    assert!(g.init.is_some());
    let info = validate_ok(&m);
    let init = g.init.unwrap();
    let ty = *info.global_expression_type(init).expect("initializer type");
    assert!(resolved_types_equal(&m, ty, ResolvedType::value(ResolvedBase::Scalar(Scalar::I32))));

    // Composite constant initializer lives in the global expression arena.
    let m = lower_ok("const A = array<f32, 2>(1.0, 2.0);");
    assert_eq!(m.constants.len(), 1);
    let init = m.constants.as_slice()[0].init;
    assert!(matches!(m.get_global_expression(init), Some(Expression::Compose { .. })));
    validate_ok(&m);

    // Struct IO: @invariant on position and @interpolate(flat) on a location.
    let m = lower_ok(
        "struct O { @builtin(position) @invariant pos: vec4<f32>, @location(0) @interpolate(flat) c: f32 }\n\
         @vertex fn vs() -> O { return O(vec4<f32>(0.0), 0.0); }",
    );
    let result = m.entry_points[0].function.result.as_ref().expect("result");
    match &m.get_type(result.ty).unwrap().inner {
        TypeInner::Struct { members, .. } => {
            assert_eq!(members.len(), 2);
            assert_eq!(
                members[0].binding,
                Some(Binding::BuiltIn(BuiltIn::Position { invariant: true }))
            );
            match &members[1].binding {
                Some(Binding::Location { location: 0, interpolation: Some(Interpolation::Flat), .. }) => {}
                other => panic!("member 1 binding: {other:?}"),
            }
        }
        other => panic!("IO struct: {other:?}"),
    }
    let info = validate_ok(&m);
    // F2 re-audit (fixed): the public builtin lists preserve the declared
    // `Position { invariant: true }`; canonicalisation is only used for the
    // duplicate check.
    assert_eq!(
        info.entry_points[0].output_builtins,
        vec![BuiltIn::Position { invariant: true }]
    );
    assert!(info.entry_points[0].has_output_builtin(BuiltIn::Position { invariant: true }));
    assert!(!info.entry_points[0].has_output_builtin(BuiltIn::Position { invariant: false }));
    // Duplicate detection is invariant-insensitive: two position members in
    // one IO struct (one invariant, one not) must still be DuplicateBuiltIn.
    let mut dup = Module::new();
    let _f32h = f32_type(&mut dup);
    let vec4 = dup.add_unnamed_type(TypeInner::Vector { size: VectorSize::Quad, scalar: Scalar::F32 });
    let member = |name: &str, invariant: bool, offset: u32| wgpu_rattle::naga_ir::StructMember {
        name: Some(name.to_string()),
        ty: vec4,
        binding: Some(Binding::built_in(BuiltIn::Position { invariant })),
        offset,
        align: 16,
        size: 16,
    };
    let st = dup.add_unnamed_type(TypeInner::Struct {
        members: vec![member("pos", true, 0), member("pos2", false, 16)],
        size: 32,
    });
    let mut vs = Function::new(Some("vs"));
    vs.set_result(FunctionResult::new(st));
    let z = vs.add_expression(Expression::zero_value(st));
    vs.push_statement(Statement::Return { value: Some(z) });
    dup.add_entry_point(EntryPoint::new("vs", ShaderStage::Vertex, [0, 0, 0], vs));
    assert_eq!(validate_err(&dup), ValidationErrorKind::DuplicateBuiltIn);
}

#[test]
fn lower_swizzle_pointers_and_storage_texture_probe() {
    // Swizzle / component assignment and compound assignment on an lvalue.
    let m = lower_ok(
        "fn f() { var v = vec2<f32>(1.0, 2.0); v.x = 3.0; v.x += 1.0; let y = v.y; }",
    );
    validate_ok(&m);

    // Pointer argument + address-of local: put(&x).
    let m = lower_ok(
        "fn put(p: ptr<function, i32>) { *p = 7; }\n\
         @compute @workgroup_size(1) fn cs() { var x: i32 = 0; put(&x); }",
    );
    let info = validate_ok(&m);
    assert!(info.entry_points[0].function.called_functions.contains(&FunctionHandle(0)));
    assert_eq!(m.functions.as_slice()[0].arguments.len(), 1);

    // Storage texture type: format + write access bits; textureStore.
    let m = lower_ok(
        "@group(0) @binding(0) var t: texture_storage_2d<rgba8unorm, write>;\n\
         @compute @workgroup_size(1) fn cs() { textureStore(t, vec2<i32>(0, 0), vec4<f32>(1.0)); }",
    );
    let t = m.get_global_variable(m.find_global_variable("t").unwrap()).unwrap();
    match &m.get_type(t.ty).unwrap().inner {
        TypeInner::Image { class: wgpu_rattle::naga_ir::ImageClass::Storage { format, access }, dim, arrayed } => {
            assert_eq!(*format, wgpu_rattle::naga_ir::StorageFormat::Rgba8Unorm);
            assert!(access.contains(StorageAccess::STORE));
            assert_eq!(*dim, wgpu_rattle::naga_ir::ImageDimension::D2);
            assert!(!*arrayed);
        }
        other => panic!("storage texture: {other:?}"),
    }
    validate_ok(&m);

    // Runtime-sized storage array → ArraySize::Dynamic; arrayLength works on it.
    let m = lower_ok(
        "@group(0) @binding(0) var<storage> s: array<u32>;\n\
         @compute @workgroup_size(1) fn cs() { let n = arrayLength(&s); }",
    );
    let s = m.get_global_variable(m.find_global_variable("s").unwrap()).unwrap();
    match &m.get_type(s.ty).unwrap().inner {
        TypeInner::Array { size, stride, .. } => {
            assert_eq!(*size, ArraySize::Dynamic);
            assert_eq!(*stride, 4);
        }
        other => panic!("storage array: {other:?}"),
    }
    let f = &m.entry_points[0].function;
    let mut has_len = false;
    let mut i = 0;
    while i < f.expressions.as_slice().len() {
        if matches!(f.expressions.as_slice()[i], Expression::ArrayLength(_)) {
            has_len = true;
        }
        i += 1;
    }
    assert!(has_len, "arrayLength lowered");
    validate_ok(&m);
}

// ===========================================================================
// 6. naga_validate — call results, loops, arrays, entry-point IO
// ===========================================================================

#[test]
fn validate_result_pairing_and_loop_probe() {
    // Loop::break_if must be a boolean expression.
    let mut m = Module::new();
    let _ = i32_type(&mut m);
    attach_compute(
        &mut m,
        vec![Expression::i32(1)],
        vec![Statement::Loop {
            body: wgpu_rattle::naga_ir::Block::new(),
            continuing: wgpu_rattle::naga_ir::Block::new(),
            break_if: Some(ExpressionHandle(0)),
        }],
    );
    assert_eq!(validate_err(&m), ValidationErrorKind::InvalidLoopBreakCondition);

    // A value-returning function called without a result expression.
    let mut m = Module::new();
    let i32h = i32_type(&mut m);
    let mut helper = Function::new(Some("helper"));
    helper.set_result(FunctionResult::new(i32h));
    let one = helper.add_expression(Expression::i32(1));
    helper.push_statement(Statement::Return { value: Some(one) });
    m.add_function(helper);
    let mut cs = Function::new(Some("cs"));
    let _cr = cs.add_expression(Expression::call_result(FunctionHandle(0)));
    cs.push_statement(Statement::Call {
        function: FunctionHandle(0),
        arguments: Vec::new(),
        result: None,
    });
    cs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [1, 1, 1], cs));
    assert_eq!(validate_err(&m), ValidationErrorKind::CallResultMismatch);

    // A CallResult expression that no Call statement pairs with → unused.
    let mut m = Module::new();
    let i32h = i32_type(&mut m);
    let mut helper = Function::new(Some("helper"));
    helper.set_result(FunctionResult::new(i32h));
    let one = helper.add_expression(Expression::i32(1));
    helper.push_statement(Statement::Return { value: Some(one) });
    m.add_function(helper);
    let mut cs = Function::new(Some("cs"));
    let _cr = cs.add_expression(Expression::call_result(FunctionHandle(0)));
    cs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [1, 1, 1], cs));
    assert_eq!(validate_err(&m), ValidationErrorKind::ResultExpressionUnused);

    // The same CallResult produced by two Call statements → multiple uses.
    let mut m = Module::new();
    let i32h = i32_type(&mut m);
    let mut helper = Function::new(Some("helper"));
    helper.set_result(FunctionResult::new(i32h));
    let one = helper.add_expression(Expression::i32(1));
    helper.push_statement(Statement::Return { value: Some(one) });
    m.add_function(helper);
    let mut cs = Function::new(Some("cs"));
    let cr = cs.add_expression(Expression::call_result(FunctionHandle(0)));
    cs.push_statement(Statement::Call {
        function: FunctionHandle(0),
        arguments: Vec::new(),
        result: Some(cr),
    });
    cs.push_statement(Statement::Call {
        function: FunctionHandle(0),
        arguments: Vec::new(),
        result: Some(cr),
    });
    cs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [1, 1, 1], cs));
    assert_eq!(validate_err(&m), ValidationErrorKind::ResultExpressionMultipleUses);

    // Call argument count mismatch.
    let mut m = Module::new();
    let i32h = i32_type(&mut m);
    let mut helper = Function::new(Some("helper"));
    helper.add_argument(FunctionArgument::new(Some("a"), i32h));
    helper.set_result(FunctionResult::new(i32h));
    let one = helper.add_expression(Expression::i32(1));
    helper.push_statement(Statement::Return { value: Some(one) });
    m.add_function(helper);
    let mut cs = Function::new(Some("cs"));
    let cr = cs.add_expression(Expression::call_result(FunctionHandle(0)));
    cs.push_statement(Statement::Call {
        function: FunctionHandle(0),
        arguments: Vec::new(),
        result: Some(cr),
    });
    cs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [1, 1, 1], cs));
    assert_eq!(validate_err(&m), ValidationErrorKind::CallArgumentCount);

    // ArrayLength on a storage runtime array resolves to u32.
    let mut m = Module::new();
    let u32h = u32_type(&mut m);
    let dynh = m.add_unnamed_type(TypeInner::Array {
        base: u32h,
        size: ArraySize::Dynamic,
        stride: 4,
    });
    let s = m.add_global_variable(
        GlobalVariable::new(Some("s"), AddressSpace::Storage { access: StorageAccess::READ }, dynh)
            .with_binding(0, 0),
    );
    attach_compute(
        &mut m,
        vec![Expression::global_variable(s), Expression::array_length(ExpressionHandle(0))],
        vec![],
    );
    let info = validate_ok(&m);
    let f = &info.entry_points[0].function;
    let ty = *f.expression_type(ExpressionHandle(1)).expect("arrayLength type");
    assert!(resolved_types_equal(&m, ty, ResolvedType::value(ResolvedBase::Scalar(Scalar::U32))));
}

#[test]
fn validate_entrypoint_io_and_misc_probe() {
    // Position output must be vec4<f32>.
    let mut m = Module::new();
    let _f32h = f32_type(&mut m);
    let vec3 = m.add_unnamed_type(TypeInner::Vector { size: VectorSize::Tri, scalar: Scalar::F32 });
    let _pos = m.add_unnamed_type(TypeInner::Vector { size: VectorSize::Quad, scalar: Scalar::F32 });
    let mut vs = Function::new(Some("vs"));
    vs.set_result(
        FunctionResult::new(vec3).with_binding(Binding::built_in(BuiltIn::Position { invariant: false })),
    );
    let zero = vs.add_expression(Expression::zero_value(vec3));
    vs.push_statement(Statement::Return { value: Some(zero) });
    m.add_entry_point(EntryPoint::new("vs", ShaderStage::Vertex, [0, 0, 0], vs));
    assert_eq!(validate_err(&m), ValidationErrorKind::InvalidBuiltInType);

    // Vertex builtin output with the right type validates.
    let mut m = Module::new();
    let _f32h = f32_type(&mut m);
    let vec4 = m.add_unnamed_type(TypeInner::Vector { size: VectorSize::Quad, scalar: Scalar::F32 });
    let mut vs = Function::new(Some("vs"));
    vs.set_result(
        FunctionResult::new(vec4).with_binding(Binding::built_in(BuiltIn::Position { invariant: false })),
    );
    let zero = vs.add_expression(Expression::zero_value(vec4));
    vs.push_statement(Statement::Return { value: Some(zero) });
    m.add_entry_point(EntryPoint::new("vs", ShaderStage::Vertex, [0, 0, 0], vs));
    assert!(validate_module(&m, &ValidationOptions::default()).is_ok());

    // Entry point argument without a binding → MissingBinding.
    let mut m = Module::new();
    let u32h = u32_type(&mut m);
    let mut cs = Function::new(Some("cs"));
    cs.add_argument(FunctionArgument::new(Some("x"), u32h));
    cs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [1, 1, 1], cs));
    assert_eq!(validate_err(&m), ValidationErrorKind::MissingBinding);

    // Duplicate input locations → BindingCollision.
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    let _vec4 = m.add_unnamed_type(TypeInner::Vector { size: VectorSize::Quad, scalar: Scalar::F32 });
    let mut fs = Function::new(Some("fs"));
    fs.add_argument(FunctionArgument::new(Some("a"), f32h).with_binding(Binding::location(0)));
    fs.add_argument(FunctionArgument::new(Some("b"), f32h).with_binding(Binding::location(0)));
    fs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], fs));
    assert_eq!(validate_err(&m), ValidationErrorKind::BindingCollision);

    // discard (Statement::Kill) in a vertex entry point is forbidden.
    let mut m = Module::new();
    let _f32h = f32_type(&mut m);
    let vec4 = m.add_unnamed_type(TypeInner::Vector { size: VectorSize::Quad, scalar: Scalar::F32 });
    let mut vs = Function::new(Some("vs"));
    vs.set_result(
        FunctionResult::new(vec4).with_binding(Binding::built_in(BuiltIn::Position { invariant: false })),
    );
    let zero = vs.add_expression(Expression::zero_value(vec4));
    vs.push_statement(Statement::Kill);
    vs.push_statement(Statement::Return { value: Some(zero) });
    m.add_entry_point(EntryPoint::new("vs", ShaderStage::Vertex, [0, 0, 0], vs));
    assert_eq!(validate_err(&m), ValidationErrorKind::ForbiddenStageOperation);

    // Pointer parameter in a non-function space → ArgumentPointerSpace.
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    let ptr = m.add_unnamed_type(TypeInner::Pointer {
        base: f32h,
        space: AddressSpace::Storage { access: StorageAccess::READ },
    });
    let mut h = Function::new(Some("h"));
    h.add_argument(FunctionArgument::new(Some("p"), ptr));
    h.push_statement(Statement::Return { value: None });
    m.add_function(h);
    assert_eq!(validate_err(&m), ValidationErrorKind::ArgumentPointerSpace);

    // Duplicate named expressions.
    let mut m = Module::new();
    let _i32h = i32_type(&mut m);
    let mut cs = Function::new(Some("cs"));
    let e = cs.add_expression(Expression::i32(1));
    cs.add_named_expression(e, "x");
    cs.add_named_expression(e, "x");
    cs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [1, 1, 1], cs));
    assert_eq!(validate_err(&m), ValidationErrorKind::DuplicateNamedExpression);

    // Local initializer must be a constant expression: a function argument is not.
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    let mut h = Function::new(Some("h"));
    h.add_argument(FunctionArgument::new(Some("p"), f32h));
    let arg = h.add_expression(Expression::function_argument(0));
    h.add_local_variable(wgpu_rattle::naga_ir::LocalVariable::new(Some("x"), f32h).with_init(arg));
    h.push_statement(Statement::Return { value: None });
    m.add_function(h);
    assert_eq!(validate_err(&m), ValidationErrorKind::LocalInitializerNotConst);
}

// ===========================================================================
// 7. naga_validate — precedence, flags, robustness; wgsl_lower — error paths
// ===========================================================================

#[test]
fn validate_order_precedence_and_flags_probe() {
    // A forward type reference is validated before its user: the invalid
    // dependency reports first (context points at the dependency).
    let mut m = Module::new();
    m.add_unnamed_type(TypeInner::Array {
        base: TypeHandle(1),
        size: ArraySize::Constant(2),
        stride: 16,
    });
    m.add_unnamed_type(TypeInner::Scalar(Scalar::new(ScalarKind::Float, 3)));
    match validate_module(&m, &ValidationOptions::default()) {
        Err(error) => {
            assert_eq!(error.kind, ValidationErrorKind::InvalidScalarWidth);
            assert_eq!(error.context.type_handle, Some(1), "context names the dependency type");
        }
        Ok(_) => panic!("expected the invalid dependency type to fail"),
    }

    // A global-variable error is reported before a function signature error.
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    let ptr = m.add_unnamed_type(TypeInner::Pointer {
        base: f32h,
        space: AddressSpace::Storage { access: StorageAccess::READ },
    });
    m.add_global_variable(GlobalVariable::new(Some("u"), AddressSpace::Uniform, f32h));
    let mut h = Function::new(Some("h"));
    h.add_argument(FunctionArgument::new(Some("p"), ptr));
    h.push_statement(Statement::Return { value: None });
    m.add_function(h);
    assert_eq!(validate_err(&m), ValidationErrorKind::GlobalVariableBindingMissing);

    // All function signatures are validated before any body (two-phase):
    // f0 has an invalid body, f1 has an invalid signature → f1's signature
    // error wins because signatures are validated first.
    let mut m = Module::new();
    let _i32h = i32_type(&mut m);
    let _ = bool_type(&mut m);
    let f32h = f32_type(&mut m);
    let ptr = m.add_unnamed_type(TypeInner::Pointer {
        base: f32h,
        space: AddressSpace::Storage { access: StorageAccess::READ },
    });
    let mut f0 = Function::new(Some("f0"));
    f0.add_expression(Expression::i32(1));
    f0.add_expression(Expression::boolean(true));
    f0.add_expression(Expression::binary(BinaryOperator::Add, ExpressionHandle(0), ExpressionHandle(1)));
    f0.push_statement(Statement::Return { value: None });
    m.add_function(f0);
    let mut f1 = Function::new(Some("f1"));
    f1.add_argument(FunctionArgument::new(Some("p"), ptr));
    f1.push_statement(Statement::Return { value: None });
    m.add_function(f1);
    match validate_module(&m, &ValidationOptions::default()) {
        Err(error) => {
            assert_eq!(error.kind, ValidationErrorKind::ArgumentPointerSpace);
        }
        Ok(_) => panic!("expected signature error first"),
    }

    // STAGE_RULES can be disabled: Kill in a vertex entry point then passes.
    let mut m = Module::new();
    let _ = f32_type(&mut m);
    let vec4 = m.add_unnamed_type(TypeInner::Vector { size: VectorSize::Quad, scalar: Scalar::F32 });
    let mut vs = Function::new(Some("vs"));
    vs.set_result(
        FunctionResult::new(vec4).with_binding(Binding::built_in(BuiltIn::Position { invariant: false })),
    );
    let zero = vs.add_expression(Expression::zero_value(vec4));
    vs.push_statement(Statement::Kill);
    vs.push_statement(Statement::Return { value: Some(zero) });
    m.add_entry_point(EntryPoint::new("vs", ShaderStage::Vertex, [0, 0, 0], vs));
    assert_eq!(validate_err(&m), ValidationErrorKind::ForbiddenStageOperation);
    let no_stage = ValidationFlags(ValidationFlags::ALL.0 & !ValidationFlags::STAGE_RULES.0);
    assert!(validate_module(&m, &ValidationOptions::default().with_flags(no_stage)).is_ok());
}

#[test]
fn validate_malformed_handles_are_errors_not_panics_probe() {
    // Out-of-range handles everywhere: the validator must return an error,
    // never panic (bounds checks first).
    let mut m = Module::new();
    let _ = i32_type(&mut m);
    attach_compute(
        &mut m,
        vec![Expression::literal(Literal::I32(1)), Expression::binary(BinaryOperator::Add, ExpressionHandle(0), ExpressionHandle(999))],
        vec![],
    );
    assert!(validate_module(&m, &ValidationOptions::default()).is_err());

    let mut m = Module::new();
    let _ = i32_type(&mut m);
    attach_compute(
        &mut m,
        vec![Expression::i32(1)],
        vec![Statement::If {
            condition: ExpressionHandle(77),
            accept: wgpu_rattle::naga_ir::Block::new(),
            reject: wgpu_rattle::naga_ir::Block::new(),
        }],
    );
    assert!(validate_module(&m, &ValidationOptions::default()).is_err());

    let mut m = Module::new();
    let _ = i32_type(&mut m);
    let mut cs = Function::new(Some("cs"));
    cs.push_statement(Statement::Call {
        function: FunctionHandle(5),
        arguments: Vec::new(),
        result: None,
    });
    cs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("cs", ShaderStage::Compute, [1, 1, 1], cs));
    assert!(validate_module(&m, &ValidationOptions::default()).is_err());

    // Out-of-range workgroup-size override expression handle.
    let mut m = Module::new();
    let _ = i32_type(&mut m);
    let mut cs = Function::new(Some("cs"));
    cs.push_statement(Statement::Return { value: None });
    let ep = EntryPoint::new("cs", ShaderStage::Compute, [0, 1, 1], cs)
        .with_workgroup_size_overrides([Some(ExpressionHandle(42)), None, None]);
    m.add_entry_point(ep);
    assert!(validate_module(&m, &ValidationOptions::default()).is_err());

    // Out-of-range pointer base handle.
    let mut m = Module::new();
    m.add_unnamed_type(TypeInner::Pointer { base: TypeHandle(31), space: AddressSpace::Function });
    assert!(validate_module(&m, &ValidationOptions::default()).is_err());
}

#[test]
fn lower_error_paths_probe() {
    // Override-dependent array length that is not a bare override identifier.
    let k = lower_err("override N: u32; var<workgroup> w: array<f32, N * 2>;");
    assert_eq!(k, wgpu_rattle::wgsl_lower::LowerErrorKind::UnsupportedExpression);

    // Unknown interpolation name in an IO struct is rejected by lowering.
    let k = lower_err(
        "struct In { @location(0) @interpolate(bogus) x: f32 }\n@fragment fn fs(i: In) -> @location(0) vec4<f32> { return vec4<f32>(i.x); }",
    );
    assert_eq!(k, wgpu_rattle::wgsl_lower::LowerErrorKind::UnsupportedConstruct);

    // Out-of-range @id is rejected by lowering.
    let k = lower_err("@id(70000) override X: u32 = 1u;");
    assert_eq!(k, wgpu_rattle::wgsl_lower::LowerErrorKind::InvalidModule);
}

// ===========================================================================
// 8. wgsl_lower — shadowing and short-circuit semantics
// ===========================================================================

#[test]
fn lower_shadowed_let_names_probe() {
    // Two `let x` in nested scopes are legal WGSL. The IR names `let`
    // expressions in one flat named-expression list; the validator rejects
    // duplicate names, so lowering must disambiguate.
    let m = lower_ok(
        "@compute @workgroup_size(1) fn cs() {\n\
             let x = 1;\n\
             { let x = 2; let y = x; }\n\
             let z = x;\n\
         }",
    );
    let names: Vec<(&str, u32)> = m.entry_points[0]
        .function
        .named_expressions
        .iter()
        .map(|n| (n.name.as_str(), n.handle.raw()))
        .collect();
    assert!(names.len() >= 4, "named expressions: {names:?}");
    let val = validate_module(&m, &ValidationOptions::default()).err().map(|e| e.kind);
    let mut i = 0;
    while i < names.len() {
        let mut j = i + 1;
        while j < names.len() {
            assert_ne!(
                names[i].0, names[j].0,
                "duplicate named expression name; validator says {val:?}; names: {names:?}"
            );
            j += 1;
        }
        i += 1;
    }
    let info = validate_ok(&m);
    assert_eq!(info.entry_points[0].function.named_expressions.len(), names.len());
}

#[test]
fn lower_short_circuit_caveat_probe() {
    // Documented deviation: `&&`/`||` lower to a plain Binary expression and
    // calls on the right operand are hoisted as statements before the branch,
    // so they are evaluated unconditionally (WGSL requires short-circuiting).
    let m = lower_ok(
        "fn side() -> bool { return true; }\n\
         @compute @workgroup_size(1) fn cs() {\n\
             var c = false;\n\
             if (c && side()) { c = true; }\n\
         }",
    );
    let f = &m.entry_points[0].function;
    let mut call_position: Option<usize> = None;
    let mut if_position: Option<usize> = None;
    let mut i = 0;
    while i < f.body.body.len() {
        match &f.body.body[i] {
            Statement::Call { function, .. } if function.index() == 0 => call_position = Some(i),
            Statement::If { .. } => if_position = Some(i),
            _ => {}
        }
        i += 1;
    }
    let mut found_and = false;
    let mut ei = 0;
    while ei < f.expressions.as_slice().len() {
        if let Expression::Binary { op: BinaryOperator::LogicalAnd, .. } = f.expressions.as_slice()[ei] {
            found_and = true;
        }
        ei += 1;
    }
    assert!(found_and, "&& is a Binary And expression");
    match (call_position, if_position) {
        (Some(c), Some(b)) => {
            assert!(c < b, "call is hoisted before the If: call {c}, if {b}");
        }
        other => panic!("expected a hoisted call before the If, got {other:?}"),
    }
    validate_ok(&m);
}

#[test]
fn lower_shadow_patterns_validate_probe() {
    // Every legal shadowing pattern must lower to IR the validator accepts
    // (regression for audit finding F1: duplicate named expressions).
    let cases: [(&str, &str); 8] = [
        ("nested-block let", "@compute @workgroup_size(1) fn cs() { let x = 1; { let x = 2; let y = x; } let z = x; }"),
        ("if/else lets", "@compute @workgroup_size(1) fn cs() { var c = true; if c { let t = 1; } else { let t = 2; } }"),
        ("sibling blocks", "@compute @workgroup_size(1) fn cs() { { let t = 1; } { let t = 2; } }"),
        ("let shadows param", "fn h(p: i32) -> i32 { { let p = 3; return p; } } @compute @workgroup_size(1) fn cs() { let q = h(1); }"),
        ("var shadows let", "@compute @workgroup_size(1) fn cs() { let x = 1; { var x = 2; x = 3; } }"),
        ("for-body let reuse", "@compute @workgroup_size(1) fn cs() { for (var i = 0; i < 2; i++) { let x = i; } }"),
        ("local const shadows let", "@compute @workgroup_size(1) fn cs() { let x = 1; { const x = 2u; } }"),
        ("shadow with a different type", "@compute @workgroup_size(1) fn cs() { let x = 1i; { let x = 2.0; let y = x; } }"),
    ];
    let mut out: Vec<String> = Vec::new();
    let mut failed: Vec<&str> = Vec::new();
    for (label, src) in cases {
        let m = lower_ok(src);
        match validate_module(&m, &ValidationOptions::default()) {
            Ok(_) => out.push(format!("{label}: ok")),
            Err(error) => {
                out.push(format!("{label}: {:?}", error.kind));
                failed.push(label);
            }
        }
    }
    assert!(failed.is_empty(), "shadowing patterns rejected by validator: {out:?}");
}

#[test]
fn lower_more_roundtrip_probe() {
    // Vector select, vector bitcast, fixed-size array by value, struct by value.
    let m = lower_ok(
        "fn pick(a: vec2<f32>, b: vec2<f32>, c: vec2<bool>) -> vec2<f32> { return select(a, b, c); }\n\
         fn bits(v: vec2<f32>) -> vec2<u32> { return bitcast<vec2<u32>>(v); }\n\
         fn sum(a: array<f32, 3>) -> f32 { return a[0] + a[1] + a[2]; }\n\
         struct P { x: f32, y: f32 }\n\
         fn flip(p: P) -> P { return P(p.y, p.x); }\n\
         @compute @workgroup_size(1) fn cs() {\n\
             let p = flip(P(1.0, 2.0));\n\
             let s = sum(array<f32, 3>(1.0, 2.0, 3.0));\n\
             let b = bits(vec2<f32>(1.0, 2.0));\n\
             let v = pick(vec2<f32>(1.0, 2.0), vec2<f32>(3.0, 4.0), vec2<bool>(true, false));\n\
         }",
    );
    let info = validate_ok(&m);
    assert_eq!(m.functions.as_slice().len(), 4);
    assert_eq!(info.entry_points[0].function.called_functions.len(), 4);

    // Override-dependent workgroup size via an override expression (X + 1).
    let m = lower_ok("override X: u32;\n@compute @workgroup_size(X + 1u, 2) fn cs() {}");
    let ep = &m.entry_points[0];
    assert_eq!(ep.workgroup_size[1], 2);
    let ov = ep.workgroup_size_overrides.as_ref().expect("override expression");
    assert!(ov[0].is_some());
    let info = validate_ok(&m);
    assert!(info.entry_points[0].workgroup_size_overrides.is_some());

    // Fragment output frag_depth builtin.
    let m = lower_ok("@fragment fn fs() -> @builtin(frag_depth) f32 { return 0.5; }");
    let result = m.entry_points[0].function.result.as_ref().unwrap();
    assert_eq!(result.binding, Some(Binding::BuiltIn(BuiltIn::FragDepth)));
    validate_ok(&m);

    // Fragment with discard and a return value.
    let m = lower_ok(
        "@fragment fn fs(@location(0) c: vec4<f32>) -> @location(0) vec4<f32> { if c.x < 0.0 { discard; } return c; }",
    );
    let info = validate_ok(&m);
    let mut has_kill = false;
    let f = &m.entry_points[0].function;
    let mut i = 0;
    while i < f.body.body.len() {
        if let Statement::If { accept, .. } = &f.body.body[i] {
            let mut j = 0;
            while j < accept.body.len() {
                if matches!(accept.body[j], Statement::Kill) {
                    has_kill = true;
                }
                j += 1;
            }
        }
        i += 1;
    }
    assert!(has_kill, "discard lowered to Statement::Kill inside If");
    assert_eq!(info.entry_points[0].stage, ShaderStage::Fragment);
}

#[test]
fn validate_entrypoint_binding_collision_probe() {
    // Two used uniform globals with the same @group/@binding in one entry
    // point → EntryPointBindingCollision.
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    let g1 = m.add_global_variable(
        GlobalVariable::new(Some("a"), AddressSpace::Uniform, f32h).with_binding(0, 0),
    );
    let g2 = m.add_global_variable(
        GlobalVariable::new(Some("b"), AddressSpace::Uniform, f32h).with_binding(0, 0),
    );
    attach_compute(
        &mut m,
        vec![
            Expression::global_variable(g1),
            Expression::load(ExpressionHandle(0)),
            Expression::global_variable(g2),
            Expression::load(ExpressionHandle(2)),
            Expression::binary(BinaryOperator::Add, ExpressionHandle(1), ExpressionHandle(3)),
        ],
        vec![],
    );
    assert_eq!(validate_err(&m), ValidationErrorKind::EntryPointBindingCollision);

    // Distinct bindings validate.
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    let g1 = m.add_global_variable(
        GlobalVariable::new(Some("a"), AddressSpace::Uniform, f32h).with_binding(0, 0),
    );
    let g2 = m.add_global_variable(
        GlobalVariable::new(Some("b"), AddressSpace::Uniform, f32h).with_binding(0, 1),
    );
    attach_compute(
        &mut m,
        vec![
            Expression::global_variable(g1),
            Expression::load(ExpressionHandle(0)),
            Expression::global_variable(g2),
            Expression::load(ExpressionHandle(2)),
            Expression::binary(BinaryOperator::Add, ExpressionHandle(1), ExpressionHandle(3)),
        ],
        vec![],
    );
    assert!(validate_module(&m, &ValidationOptions::default()).is_ok());
}

#[test]
fn validate_more_edge_probe() {
    // A struct entry-point argument whose member has no @location/@builtin.
    let mut m = Module::new();
    let f32h = f32_type(&mut m);
    let st = m.add_unnamed_type(TypeInner::Struct {
        members: vec![wgpu_rattle::naga_ir::StructMember {
            name: Some("x".to_string()),
            ty: f32h,
            binding: None,
            offset: 0,
            align: 4,
            size: 4,
        }],
        size: 4,
    });
    let mut fs = Function::new(Some("fs"));
    fs.add_argument(FunctionArgument::new(Some("s"), st));
    fs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], fs));
    assert_eq!(validate_err(&m), ValidationErrorKind::StructMemberMissingBinding);

    // A matrix inside an IO struct is not IO-shareable.
    let mut m = Module::new();
    let _f32h = f32_type(&mut m);
    let mat = m.add_unnamed_type(TypeInner::Matrix {
        columns: VectorSize::Bi,
        rows: VectorSize::Bi,
        scalar: Scalar::F32,
    });
    let st = m.add_unnamed_type(TypeInner::Struct {
        members: vec![wgpu_rattle::naga_ir::StructMember {
            name: Some("m".to_string()),
            ty: mat,
            binding: Some(Binding::location(0)),
            offset: 0,
            align: 16,
            size: 16,
        }],
        size: 16,
    });
    let mut fs = Function::new(Some("fs"));
    fs.add_argument(FunctionArgument::new(Some("s"), st));
    fs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("fs", ShaderStage::Fragment, [0, 0, 0], fs));
    assert_eq!(validate_err(&m), ValidationErrorKind::NotIOShareableType);

    // Same name in two different stages is allowed by the (name, stage) rule.
    let mut m = Module::new();
    let _f32h = f32_type(&mut m);
    let mut vs = Function::new(Some("main"));
    vs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("main", ShaderStage::Vertex, [0, 0, 0], vs));
    let mut fs = Function::new(Some("main"));
    fs.push_statement(Statement::Return { value: None });
    m.add_entry_point(EntryPoint::new("main", ShaderStage::Fragment, [0, 0, 0], fs));
    let k = validate_err(&m);
    assert!(
        k == ValidationErrorKind::MissingVertexOutputPosition
            || k == ValidationErrorKind::UnexpectedWorkgroupSize,
        "same name diff stage is considered before IO checks: {k:?}"
    );
}

#[test]
fn lower_phony_assignment_probe() {
    // `_ = expr` is a phony assignment, not a named expression.
    let m = lower_ok("@compute @workgroup_size(1) fn cs() { _ = sin(1.0); }");
    let names: Vec<&str> = m.entry_points[0]
        .function
        .named_expressions
        .iter()
        .map(|n| n.name.as_str())
        .collect();
    assert!(names.is_empty(), "phony assignment must not add a named expression: {names:?}");
    validate_ok(&m);

}

#[test]
fn atomic_compare_exchange_convention_probe() {
    // AUDIT F3 (minor, naga-fidelity): naga 31's `AtomicResult { comparison:
    // true }` convention is `{ old_value: T, exchanged: BOOL }`; this port
    // instead requires both members to be the atomic's scalar type
    // (`old_value: u32, exchanged: u32` is accepted; the naga shape is
    // rejected with InvalidAtomicResultType). `atomicCompareExchangeWeak` is
    // not lowered, so this is only reachable with hand-built IR.
    fn build(kind: u8) -> Module {
        let mut m = Module::new();
        let u32h = u32_type(&mut m);
        let boolh = bool_type(&mut m);
        let atomh = m.add_unnamed_type(TypeInner::Atomic(Scalar::U32));
        let member = |name: &str, ty: TypeHandle, offset: u32, align: u32, size: u32| {
            wgpu_rattle::naga_ir::StructMember {
                name: Some(name.to_string()),
                ty,
                binding: None,
                offset,
                align,
                size,
            }
        };
        let st = match kind {
            0 => m.add_unnamed_type(TypeInner::Struct {
                members: vec![
                    member("old_value", u32h, 0, 4, 4),
                    member("exchanged", boolh, 4, 1, 1),
                ],
                size: 8,
            }),
            1 => m.add_unnamed_type(TypeInner::Struct {
                members: vec![member("a", u32h, 0, 4, 4), member("b", u32h, 4, 4, 4)],
                size: 8,
            }),
            _ => m.add_unnamed_type(TypeInner::Struct {
                members: vec![
                    member("old_value", u32h, 0, 4, 4),
                    member("exchanged", u32h, 4, 4, 4),
                ],
                size: 8,
            }),
        };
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
        m
    }
    // Port convention: both members are the atomic scalar type → accepted.
    assert!(validate_module(&build(2), &ValidationOptions::default()).is_ok());
    // Names are enforced (old_value / exchanged).
    assert_eq!(
        validate_err(&build(1)),
        ValidationErrorKind::InvalidAtomicResultType
    );
    // The naga 31 shape (exchanged: bool) is rejected by this port.
    assert_eq!(
        validate_err(&build(0)),
        ValidationErrorKind::InvalidAtomicResultType
    );
}

#[test]
fn lower_named_expression_alias_probe() {
    // Regression (F1 second trigger): `let y = x` aliases an already-named
    // expression. The validator requires named handles to be unique, so the
    // lowerer must give an alias its own identity (or leave it unnamed).
    let m = lower_ok(
        "@compute @workgroup_size(1) fn cs() {\n\
             let x = 1;\n\
             let y = x;\n\
             let z = y;\n\
             let s = vec2<f32>(1.0, 2.0);\n\
             let t = s;\n\
             var v: i32 = 0;\n\
             let p = &v;\n\
             let q = p;\n\
             *q = 3;\n\
         }",
    );
    let names = &m.entry_points[0].function.named_expressions;
    let mut i = 0;
    while i < names.len() {
        let mut j = i + 1;
        while j < names.len() {
            assert_ne!(names[i].name, names[j].name, "names must be unique: {names:?}");
            assert_ne!(names[i].handle, names[j].handle, "handles must be unique: {names:?}");
            j += 1;
        }
        i += 1;
    }
    validate_ok(&m);
    // The both-named numeric alias must still be present under both names.
    assert!(names.iter().any(|n| n.name == "x"));
    assert!(names.iter().any(|n| n.name == "y"));
}
