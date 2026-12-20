//! Tests for the WGSL semantic checker: type model, type resolution, module
//! symbol table and scopes, expression/statement type checking, constant
//! evaluation for array lengths/workgroup sizes/const_assert, entry-point
//! function checks, real vertex/fragment/compute shaders, and diagnostics.
//!
//! The WGSL snippets are written in the parser's supported grammar (see
//! `src/wgsl_parser.rs` and `tests/wgsl_parser_tests.rs`).

use wgpu_rattle::wgsl_parser::{parse_module, ShaderStage};
use wgpu_rattle::wgsl_semantics::{
    check_module, AccessMode, AddressSpace, ArraySize, ConstValue, ScalarType, SemanticError,
    SemanticErrorKind, SemanticProgram, Type, TypeLayout, MAX_ERRORS,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn parse(source: &str) -> wgpu_rattle::wgsl_parser::Module {
    match parse_module(source) {
        Ok(module) => module,
        Err(error) => panic!(
            "parse_module failed for {:?}: {:?} at {}..{} ({:?})",
            source,
            error.message,
            error.span.start,
            error.span.end,
            error.span.text(source)
        ),
    }
}

fn render_errors(source: &str, errors: &[SemanticError]) -> String {
    let mut out = String::new();
    for error in errors {
        out.push_str(&format!(
            "  {:?} at {}..{} `{}`: {}\n",
            error.kind,
            error.span.start,
            error.span.end,
            error.span.text(source),
            error.message
        ));
    }
    out
}

fn check_ok(source: &str) -> SemanticProgram {
    let module = parse(source);
    match check_module(&module) {
        Ok(program) => program,
        Err(errors) => panic!(
            "semantic check failed for source:\n{}\nerrors:\n{}",
            source,
            render_errors(source, &errors)
        ),
    }
}

fn check_errors(source: &str) -> Vec<SemanticError> {
    let module = parse(source);
    match check_module(&module) {
        Ok(_) => panic!("expected semantic errors for source:\n{}", source),
        Err(errors) => errors,
    }
}

fn has_error(source: &str, kind: SemanticErrorKind) -> bool {
    let errors = check_errors(source);
    let mut i = 0;
    while i < errors.len() {
        if errors[i].kind == kind {
            return true;
        }
        i += 1;
    }
    false
}

fn expect_error(source: &str, kind: SemanticErrorKind) -> SemanticError {
    let errors = check_errors(source);
    let mut i = 0;
    while i < errors.len() {
        if errors[i].kind == kind {
            return errors[i].clone();
        }
        i += 1;
    }
    panic!(
        "expected error {:?}, got:\n{}",
        kind,
        render_errors(source, &errors)
    );
}

fn expect_only_error(source: &str, kind: SemanticErrorKind) -> SemanticError {
    let errors = check_errors(source);
    assert_eq!(
        errors.len(),
        1,
        "expected exactly one error {:?}, got:\n{}",
        kind,
        render_errors(source, &errors)
    );
    assert_eq!(
        errors[0].kind,
        kind,
        "expected {:?}, got:\n{}",
        kind,
        render_errors(source, &errors)
    );
    errors[0].clone()
}

fn vec_ty(size: u8, element: ScalarType) -> Type {
    Type::Vector { size, element }
}

// ---------------------------------------------------------------------------
// Type model and type resolution
// ---------------------------------------------------------------------------

#[test]
fn scalar_type_model_helpers() {
    assert_eq!(ScalarType::from_scalar(wgpu_rattle::wgsl_parser::Scalar::F32), ScalarType::F32);
    assert_eq!(ScalarType::AbstractInt.concretize(), ScalarType::I32);
    assert_eq!(ScalarType::AbstractFloat.concretize(), ScalarType::F32);
    assert_eq!(ScalarType::F16.concretize(), ScalarType::F16);
    assert!(ScalarType::AbstractInt.is_abstract());
    assert!(ScalarType::U32.is_integer());
    assert!(!ScalarType::U32.is_float());
    assert!(ScalarType::F64.is_float());
    assert!(!ScalarType::Bool.is_numeric());
    assert_eq!(ScalarType::F16.memory_size(), Some(2));
    assert_eq!(ScalarType::Bool.memory_size(), Some(4));
    assert_eq!(ScalarType::F64.bit_width(), Some(64));
    assert_eq!(ScalarType::Bool.bit_width(), None);
    assert!(Type::scalar(ScalarType::Bool).is_concrete());
    assert!(Type::Error.is_error());
    assert!(Type::Void.is_void());
    assert!(Type::Texture(wgpu_rattle::wgsl_semantics::TextureType {
        name: "texture_2d".to_string(),
        kind: wgpu_rattle::wgsl_semantics::TextureKind::Sampled,
        texel: Some(ScalarType::F32),
        format: None,
        access: None,
    })
    .is_handle());
}

#[test]
fn resolves_scalars_vectors_matrices_and_arrays() {
    let program = check_ok(
        r#"
        alias Float = f32;
        alias V3 = vec3<Float>;
        alias M = mat2x3<f32>;
        alias Fixed = array<Float, 4>;
        alias Runtime = array<vec4<f32>>;
        const N: u32 = 8u;
        alias FromConst = array<u32, N>;
        alias ExprLen = array<u32, 2u * 4u>;

        var<private> a: i32;
        var<private> b: V3;
        var<private> c: M;
        var<private> d: Fixed;
        var<private> e: FromConst;
        var<private> f: ExprLen;
        var<private> g: bool;
        var<private> h: f16;
        "#,
    );
    assert_eq!(
        program.type_name(&program.alias_by_name("V3").unwrap().ty),
        "vec3<f32>"
    );
    assert_eq!(
        program.alias_by_name("M").unwrap().ty,
        Type::Matrix {
            columns: 2,
            rows: 3,
            element: ScalarType::F32
        }
    );
    assert_eq!(
        program.alias_by_name("Fixed").unwrap().ty,
        Type::Array {
            element: Box::new(Type::Scalar(ScalarType::F32)),
            size: ArraySize::Fixed(4)
        }
    );
    assert_eq!(
        program.alias_by_name("Runtime").unwrap().ty,
        Type::Array {
            element: Box::new(vec_ty(4, ScalarType::F32)),
            size: ArraySize::Runtime
        }
    );
    assert_eq!(
        program.alias_by_name("FromConst").unwrap().ty,
        Type::Array {
            element: Box::new(Type::Scalar(ScalarType::U32)),
            size: ArraySize::Fixed(8)
        }
    );
    assert_eq!(
        program.alias_by_name("ExprLen").unwrap().ty,
        Type::Array {
            element: Box::new(Type::Scalar(ScalarType::U32)),
            size: ArraySize::Fixed(8)
        }
    );
    assert_eq!(program.global_by_name("a").unwrap().ty, Type::Scalar(ScalarType::I32));
    assert_eq!(
        program.global_by_name("g").unwrap().ty,
        Type::Scalar(ScalarType::Bool)
    );
    assert_eq!(
        program.global_by_name("h").unwrap().ty,
        Type::Scalar(ScalarType::F16)
    );
}

#[test]
fn resolves_atomic_pointer_texture_sampler_and_binding_array_types() {
    let program = check_ok(
        r#"
        struct Data { value: u32 }
        @group(0) @binding(0) var<storage, read_write> counter: atomic<u32>;
        @group(0) @binding(1) var<storage> items: array<Data>;
        @group(0) @binding(2) var tex: texture_2d<f32>;
        @group(0) @binding(3) var depth: texture_depth_2d;
        @group(0) @binding(4) var storage_tex: texture_storage_2d<rgba8unorm, write>;
        @group(0) @binding(5) var samp: sampler;
        @group(0) @binding(6) var compare_samp: sampler_comparison;
        @group(0) @binding(7) var tex_array: binding_array<texture_2d<f32>, 4>;

        fn helper(p: ptr<storage, atomic<u32>, read_write>) {}
        fn main() {
            helper(&counter);
        }
        "#,
    );
    assert_eq!(
        program.global_by_name("counter").unwrap().ty,
        Type::Atomic(ScalarType::U32)
    );
    assert_eq!(
        program.global_by_name("counter").unwrap().address_space,
        AddressSpace::Storage
    );
    assert_eq!(
        program.global_by_name("counter").unwrap().access_mode,
        AccessMode::ReadWrite
    );
    assert_eq!(
        program.global_by_name("items").unwrap().ty,
        Type::Array {
            element: Box::new(Type::Struct(0)),
            size: ArraySize::Runtime
        }
    );
    // Handle variables use the implicit handle address space.
    let tex = program.global_by_name("tex").unwrap();
    assert_eq!(tex.address_space, AddressSpace::Handle);
    assert_eq!(tex.access_mode, AccessMode::Read);
    assert_eq!(
        tex.ty,
        Type::Texture(wgpu_rattle::wgsl_semantics::TextureType {
            name: "texture_2d".to_string(),
            kind: wgpu_rattle::wgsl_semantics::TextureKind::Sampled,
            texel: Some(ScalarType::F32),
            format: None,
            access: None,
        })
    );
    let depth = program.global_by_name("depth").unwrap();
    assert_eq!(
        program.type_name(&depth.ty),
        "texture_depth_2d"
    );
    let storage_tex = program.global_by_name("storage_tex").unwrap();
    assert_eq!(
        program.type_name(&storage_tex.ty),
        "texture_storage_2d<rgba8unorm, write>"
    );
    assert_eq!(
        program.global_by_name("samp").unwrap().ty,
        Type::Sampler(wgpu_rattle::wgsl_semantics::SamplerType::Sampler)
    );
    assert_eq!(
        program.global_by_name("compare_samp").unwrap().ty,
        Type::Sampler(wgpu_rattle::wgsl_semantics::SamplerType::Comparison)
    );
    assert_eq!(
        program.global_by_name("tex_array").unwrap().ty,
        Type::BindingArray {
            element: Box::new(Type::Texture(
                wgpu_rattle::wgsl_semantics::TextureType {
                    name: "texture_2d".to_string(),
                    kind: wgpu_rattle::wgsl_semantics::TextureKind::Sampled,
                    texel: Some(ScalarType::F32),
                    format: None,
                    access: None,
                }
            )),
            size: ArraySize::Fixed(4),
        }
    );
    let counter_addr = program.global_by_name("counter").unwrap();
    assert_eq!(program.type_name(&counter_addr.ty), "atomic<u32>");
}

#[test]
fn alias_chain_and_cycle_detection() {
    let program = check_ok(
        r#"
        alias A = B;
        alias B = vec2<f32>;
        var<private> v: A;
        "#,
    );
    assert_eq!(
        program.alias_by_name("A").unwrap().ty,
        vec_ty(2, ScalarType::F32)
    );
    assert_eq!(program.alias_by_name("B").unwrap().ty, vec_ty(2, ScalarType::F32));

    let cyclic = "alias A = B; alias B = A;";
    let error = expect_only_error(cyclic, SemanticErrorKind::CyclicType);
    assert_eq!(error.span.text(cyclic), "A");
    assert!(error.message.contains("cyclic type alias"));
}

#[test]
fn unknown_and_mistyped_qualified_types_are_rejected() {
    let unknown = "var<private> x: NoSuchType;";
    let error = expect_error(unknown, SemanticErrorKind::UnknownType);
    assert_eq!(error.span.text(unknown), "NoSuchType");

    let vector_elem = "struct S { a: i32 } var<private> x: vec3<S>;";
    expect_error(vector_elem, SemanticErrorKind::InvalidType);

    let matrix_elem = "var<private> x: mat2x2<i32>;";
    expect_error(matrix_elem, SemanticErrorKind::InvalidType);

    let atomic_elem = "var<private> x: atomic<f32>;";
    expect_error(atomic_elem, SemanticErrorKind::InvalidType);

    let pointer_target = "var<private> x: ptr<function, ptr<function, i32>>;";
    assert!(has_error(pointer_target, SemanticErrorKind::InvalidType));

    let unknown_generic = "var<private> x: frobnicate<f32>;";
    expect_error(unknown_generic, SemanticErrorKind::UnknownType);
}

#[test]
fn array_lengths_must_be_positive_constant_integers() {
    let ok = r#"
        const FOUR: u32 = 4u;
        var<private> a: array<f32, FOUR>;
        var<private> b: array<f32, 1u + 3u>;
        var<private> c: array<f32, 2 * 2>;
        "#;
    check_ok(ok);

    for bad in [
        "var<private> a: array<f32, 0>;",
        "var<private> a: array<f32, 4u - 4u>;",
        "var<private> a: array<f32, -1>;",
        "var<private> a: array<f32, 2.5>;",
        "const F: f32 = 4.0; var<private> a: array<f32, F>;",
        "const X: i32 = 4; var<private> a: array<f32, NOPE>;",
    ] {
        assert!(
            has_error(bad, SemanticErrorKind::InvalidArrayLength),
            "expected InvalidArrayLength for {bad}"
        );
    }
}

#[test]
fn override_sized_arrays_and_missing_override_defaults() {
    let program = check_ok(
        r#"
        override N: u32;
        var<workgroup> wg: array<f32, N>;
        fn touch() -> f32 { return wg[0]; }
        "#,
    );
    let wg = program.global_by_name("wg").unwrap();
    assert_eq!(
        wg.ty,
        Type::Array {
            element: Box::new(Type::Scalar(ScalarType::F32)),
            size: ArraySize::Override
        }
    );
    assert!(program.is_fixed_footprint(&wg.ty));
    assert!(!program.is_creation_fixed(&wg.ty));
    assert!(!program.is_constructible(&wg.ty));

    // An override default is treated as its default value for const eval.
    let with_default = check_ok(
        r#"
        override N: u32 = 8u;
        var<workgroup> wg: array<f32, N>;
        "#,
    );
    assert_eq!(
        with_default.global_by_name("wg").unwrap().ty,
        Type::Array {
            element: Box::new(Type::Scalar(ScalarType::F32)),
            size: ArraySize::Fixed(8)
        }
    );
    assert_eq!(
        with_default.override_by_name("N").unwrap().default_value,
        Some(ConstValue::U32(8))
    );

    assert!(has_error(
        "override N: u32; var<private> a: array<f32, N>;",
        SemanticErrorKind::NotConstructible
    ));
    assert!(has_error(
        "override N: u32; var<uniform> a: array<f32, N>;",
        SemanticErrorKind::NotHostShareable
    ));
}

#[test]
fn texture_generic_arguments_are_validated() {
    assert!(has_error(
        "var<private> x: texture_2d<bool>;",
        SemanticErrorKind::InvalidType
    ));
    assert!(has_error(
        "var<private> x: texture_2d;",
        SemanticErrorKind::InvalidTemplateArguments
    ));
    assert!(has_error(
        "var<private> x: texture_depth_2d<f32>;",
        SemanticErrorKind::InvalidTemplateArguments
    ));
    assert!(has_error(
        "var<private> x: texture_storage_2d<not_a_format, write>;",
        SemanticErrorKind::InvalidType
    ));
    assert!(has_error(
        "var<private> x: texture_storage_2d<rgba8unorm, sideways>;",
        SemanticErrorKind::InvalidAccessMode
    ));
    assert!(has_error(
        "var<private> x: texture_storage_2d<rgba8unorm>;",
        SemanticErrorKind::InvalidTemplateArguments
    ));
    assert!(has_error(
        "var<private> x: binding_array<f32, 4>;",
        SemanticErrorKind::InvalidType
    ));
    // A valid texture family parses and resolves.
    check_ok("var a: texture_multisampled_2d<f32>; var b: texture_external;");
}

#[test]
fn invalid_pointer_address_space_and_access_modes() {
    assert!(has_error(
        "fn f(p: ptr<banana, i32>) {}",
        SemanticErrorKind::InvalidAddressSpace
    ));
    assert!(has_error(
        "fn f(p: ptr<handle, i32>) {}",
        SemanticErrorKind::InvalidAddressSpace
    ));
    assert!(has_error(
        "fn f(p: ptr<function, i32, read_write>) {}",
        SemanticErrorKind::InvalidAccessMode
    ));
    assert!(has_error(
        "fn f(p: ptr<storage, i32, write>) {}",
        SemanticErrorKind::InvalidAccessMode
    ));
    check_ok("fn f(p: ptr<storage, i32>) {}");
    check_ok("fn f(p: ptr<storage, i32, read_write>) {}");
    check_ok("fn f(p: ptr<function, i32>) {}");
}

// ---------------------------------------------------------------------------
// Layout and structural rules
// ---------------------------------------------------------------------------

#[test]
fn scalar_vector_matrix_layouts_match_wgsl() {
    let program = check_ok(
        r#"
        alias V2 = vec2<f32>;
        alias V3 = vec3<f32>;
        alias V4 = vec4<f32>;
        alias V3h = vec3<f16>;
        alias M23 = mat2x3<f32>;
        alias M44 = mat4x4<f32>;
        alias B = bool;
        alias I = i32;
        "#,
    );
    let layout = |name: &str| -> TypeLayout {
        let ty = program.alias_by_name(name).unwrap().ty.clone();
        program.layout_of(&ty).expect("layout")
    };
    assert_eq!(layout("I"), TypeLayout { size: Some(4), align: 4, stride: None });
    assert_eq!(layout("B"), TypeLayout { size: Some(4), align: 4, stride: None });
    assert_eq!(layout("V2"), TypeLayout { size: Some(8), align: 8, stride: None });
    assert_eq!(layout("V3"), TypeLayout { size: Some(12), align: 16, stride: None });
    assert_eq!(layout("V4"), TypeLayout { size: Some(16), align: 16, stride: None });
    assert_eq!(layout("V3h"), TypeLayout { size: Some(6), align: 8, stride: None });
    // mat2x3<f32>: two columns of vec3<f32> (size 12, align 16, stride 16).
    assert_eq!(layout("M23"), TypeLayout { size: Some(32), align: 16, stride: None });
    assert_eq!(layout("M44"), TypeLayout { size: Some(64), align: 16, stride: None });
}

#[test]
fn array_stride_and_rounded_size() {
    let program = check_ok(
        r#"
        alias A = array<f32, 8>;
        alias B = array<vec3<f32>, 8>;
        alias C = array<f32, 3>;
        "#,
    );
    let ty_a = program.alias_by_name("A").unwrap().ty.clone();
    let la = program.layout_of(&ty_a).unwrap();
    assert_eq!(la.size, Some(32));
    assert_eq!(la.align, 4);
    assert_eq!(la.stride, Some(4));

    let ty_b = program.alias_by_name("B").unwrap().ty.clone();
    let lb = program.layout_of(&ty_b).unwrap();
    assert_eq!(lb.size, Some(128));
    assert_eq!(lb.align, 16);
    assert_eq!(lb.stride, Some(16));

    let ty_c = program.alias_by_name("C").unwrap().ty.clone();
    let lc = program.layout_of(&ty_c).unwrap();
    assert_eq!(lc.size, Some(12));
    assert_eq!(lc.stride, Some(4));
}

#[test]
fn struct_layout_matches_the_wgsl_spec_example() {
    // The `A` and `B` example from the WGSL memory-layout section.
    let program = check_ok(
        r#"
        struct A {
            u: f32,
            v: f32,
            w: vec2<f32>,
            x: f32,
        }
        struct B {
            a: vec2<f32>,
            b: vec3<f32>,
            c: f32,
            d: f32,
            e: A,
            f: vec3<f32>,
            g: array<A, 3>,
            h: i32,
        }
        alias SA = A;
        alias SB = B;
        "#,
    );
    let sa = program.struct_by_name("A").unwrap();
    assert_eq!(sa.layout, Some(TypeLayout { size: Some(24), align: 8, stride: None }));
    let offsets_a: Vec<Option<u32>> = sa.members.iter().map(|m| m.offset).collect();
    assert_eq!(offsets_a, vec![Some(0), Some(4), Some(8), Some(16)]);
    assert_eq!(
        sa.members.iter().map(|m| m.size).collect::<Vec<_>>(),
        vec![Some(4), Some(4), Some(8), Some(4)]
    );

    let sb = program.struct_by_name("B").unwrap();
    assert_eq!(sb.layout, Some(TypeLayout { size: Some(160), align: 16, stride: None }));
    let offsets_b: Vec<Option<u32>> = sb.members.iter().map(|m| m.offset).collect();
    assert_eq!(
        offsets_b,
        vec![
            Some(0),
            Some(16),
            Some(28),
            Some(32),
            Some(40),
            Some(64),
            Some(80),
            Some(152)
        ]
    );
    assert_eq!(
        sb.members.iter().map(|m| m.size).collect::<Vec<_>>(),
        vec![
            Some(8),
            Some(12),
            Some(4),
            Some(4),
            Some(24),
            Some(12),
            Some(72),
            Some(4)
        ]
    );
    // The alias resolves to the same struct type and layout.
    let ty = program.alias_by_name("SB").unwrap().ty.clone();
    assert_eq!(program.layout_of(&ty), sb.layout);
    assert_eq!(program.type_name(&ty), "B");
}

#[test]
fn align_and_size_member_attributes_override_layout() {
    let program = check_ok(
        r#"
        struct A {
            u: f32,
            v: f32,
            w: vec2<f32>,
            @size(16) x: f32,
        }
        struct B {
            a: vec2<f32>,
            b: vec3<f32>,
            c: f32,
            d: f32,
            @align(16) e: A,
            f: vec3<f32>,
            g: array<A, 3>,
            h: i32,
        }
        "#,
    );
    let sa = program.struct_by_name("A").unwrap();
    assert_eq!(sa.layout, Some(TypeLayout { size: Some(32), align: 8, stride: None }));
    assert_eq!(sa.members[3].offset, Some(16));
    assert_eq!(sa.members[3].size, Some(16));
    let sb = program.struct_by_name("B").unwrap();
    assert_eq!(sb.layout, Some(TypeLayout { size: Some(208), align: 16, stride: None }));
    let offsets: Vec<Option<u32>> = sb.members.iter().map(|m| m.offset).collect();
    assert_eq!(
        offsets,
        vec![
            Some(0),
            Some(16),
            Some(28),
            Some(32),
            Some(48),
            Some(80),
            Some(96),
            Some(192)
        ]
    );
    assert_eq!(sb.members[6].size, Some(96));

    // Invalid layout attributes.
    assert!(has_error(
        "struct S { @align(3) a: f32 }",
        SemanticErrorKind::InvalidAttribute
    ));
    assert!(has_error(
        "struct S { @align(0) a: f32 }",
        SemanticErrorKind::InvalidAttribute
    ));
    assert!(has_error(
        "struct S { @size(2) a: f32 }",
        SemanticErrorKind::InvalidAttribute
    ));
    assert!(has_error(
        "struct S { @size(16) a: array<f32> }",
        SemanticErrorKind::InvalidAttribute
    ));
    assert!(has_error(
        "struct S { @align(1, 2) a: f32 }",
        SemanticErrorKind::InvalidAttribute
    ));
}

#[test]
fn runtime_sized_arrays_in_structs_must_be_last_and_nested_rules() {
    check_ok(
        r#"
        struct S { count: u32, data: array<f32> }
        @group(0) @binding(0) var<storage> buf: S;
        "#,
    );
    let program = check_ok(
        "struct S { count: u32, data: array<f32> } alias SS = S;",
    );
    let ty = program.alias_by_name("SS").unwrap().ty.clone();
    let layout = program.layout_of(&ty).unwrap();
    assert_eq!(layout.align, 4);
    assert_eq!(layout.size, None);
    assert!(program.is_host_shareable(&ty));
    assert!(!program.is_creation_fixed(&ty));
    assert!(!program.is_constructible(&ty));

    assert!(has_error(
        "struct Bad { data: array<f32>, count: u32 }",
        SemanticErrorKind::InvalidStructMember
    ));
    assert!(has_error(
        "struct E { a: f32 } struct Bad { data: array<E>, tail: f32 }",
        SemanticErrorKind::InvalidStructMember
    ));
    assert!(has_error(
        "struct Bad { data: array<array<f32>, 2> }",
        SemanticErrorKind::InvalidType
    ));
    assert!(has_error(
        "struct S { data: array<f32> } var<private> s: S;",
        SemanticErrorKind::NotConstructible
    ));
    assert!(has_error(
        "struct S { data: array<f32> } struct T { inner: S }",
        SemanticErrorKind::InvalidStructMember
    ));
    assert!(has_error(
        "struct S { data: array<f32> } struct T { items: array<S, 2> }",
        SemanticErrorKind::InvalidType
    ));
}

#[test]
fn struct_declaration_structural_errors() {
    assert!(has_error("struct Empty {}", SemanticErrorKind::InvalidType));
    assert!(has_error(
        "struct S { a: i32, a: f32 }",
        SemanticErrorKind::DuplicateDeclaration
    ));
    assert!(has_error(
        "struct S { p: ptr<function, i32> }",
        SemanticErrorKind::InvalidStructMember
    ));
    assert!(has_error(
        "struct S { t: texture_2d<f32> }",
        SemanticErrorKind::InvalidStructMember
    ));
    assert!(has_error(
        "struct S { a: S }",
        SemanticErrorKind::CyclicType
    ));
    assert!(has_error(
        "struct A { b: B } struct B { a: A }",
        SemanticErrorKind::CyclicType
    ));
}

#[test]
fn type_predicates_and_layout_queries() {
    let program = check_ok(
        r#"
        alias A = array<f32, 4>;
        alias B = array<f32>;
        alias V = vec2<i32>;
        alias P = ptr<function, i32>;
        struct S { x: i32, y: vec2<f32> }
        alias SS = S;
        "#,
    );
    let a = program.alias_by_name("A").unwrap().ty.clone();
    let b = program.alias_by_name("B").unwrap().ty.clone();
    let v = program.alias_by_name("V").unwrap().ty.clone();
    let p = program.alias_by_name("P").unwrap().ty.clone();
    let s = program.alias_by_name("SS").unwrap().ty.clone();

    assert!(program.is_constructible(&a));
    assert!(program.is_host_shareable(&a));
    assert!(program.is_creation_fixed(&a));
    assert!(program.is_fixed_footprint(&a));
    assert_eq!(program.layout_of(&a).unwrap().size, Some(16));

    assert!(!program.is_constructible(&b));
    assert!(program.is_host_shareable(&b));
    assert!(!program.is_creation_fixed(&b));
    assert!(!program.is_fixed_footprint(&b));
    assert_eq!(program.layout_of(&b).unwrap().stride, Some(4));

    assert!(program.is_constructible(&v));
    assert!(program.is_host_shareable(&v));
    assert!(!program.is_constructible(&p));
    assert!(!program.is_host_shareable(&p));
    assert_eq!(program.layout_of(&p), None);

    assert!(program.is_constructible(&s));
    assert!(program.is_host_shareable(&s));
    assert_eq!(program.layout_of(&s).unwrap().size, Some(16));

    assert!(!program.is_host_shareable(&Type::Scalar(ScalarType::Bool)));
    assert!(program.is_constructible(&Type::Scalar(ScalarType::Bool)));
    assert!(program.is_host_shareable(&Type::Atomic(ScalarType::U32)));
    assert!(!program.is_constructible(&Type::Atomic(ScalarType::U32)));
    assert!(program.is_fixed_footprint(&Type::Atomic(ScalarType::U32)));
    assert!(program.is_constructible(&Type::Error));
    assert!(!program.is_constructible(&Type::Void));
}

// ---------------------------------------------------------------------------
// Module symbol table and scopes
// ---------------------------------------------------------------------------

#[test]
fn duplicate_module_declarations_are_reported_across_kinds() {
    let cases = [
        "struct A { x: i32 } struct A { y: i32 }",
        "alias A = i32; alias A = u32;",
        "const A: i32 = 1; const A: i32 = 2;",
        "override A: i32 = 1; override A: i32 = 2;",
        "var<private> A: i32; var<private> A: i32;",
        "fn A() {} fn A() {}",
        "struct A { x: i32 } fn A() {}",
        "const A: i32 = 1; var<private> A: i32;",
        "alias A = i32; const A: i32 = 1;",
        "var<private> A: i32; override A: i32 = 1;",
    ];
    for source in cases {
        let errors = check_errors(source);
        assert!(
            errors
                .iter()
                .any(|e| e.kind == SemanticErrorKind::DuplicateDeclaration),
            "expected DuplicateDeclaration for {source:?}, got:\n{}",
            render_errors(source, &errors)
        );
    }
    let source = "struct A { x: i32 } fn A() {}";
    let error = expect_error(source, SemanticErrorKind::DuplicateDeclaration);
    assert_eq!(error.span.text(source), "A");
    assert!(error.message.contains("duplicate declaration"));
    assert!(error.message.contains("first declared at byte"));
}

#[test]
fn duplicate_members_parameters_and_same_scope_locals() {
    assert!(has_error(
        "struct S { x: i32, x: f32 }",
        SemanticErrorKind::DuplicateDeclaration
    ));
    assert!(has_error(
        "fn f(a: i32, a: f32) {}",
        SemanticErrorKind::DuplicateDeclaration
    ));
    assert!(has_error(
        "fn f() { let x = 1; let x = 2; }",
        SemanticErrorKind::DuplicateDeclaration
    ));
    // A parameter and a function-body top-level declaration share an
    // end-of-scope, so they conflict.
    assert!(has_error(
        "fn f(x: i32) { let x = 1; }",
        SemanticErrorKind::DuplicateDeclaration
    ));
    // A nested block can shadow a parameter.
    check_ok("fn f(x: i32) -> i32 { { let x: f32 = 1.0; } return x; }");
    check_ok("fn f() { let x = 1; { let x = 2.0; } }");
    check_ok("fn f() { { let x = 1; } { let x = 2.0; } }");
    // Nested blocks can shadow module-scope declarations.
    check_ok("const N: i32 = 1; fn f() -> i32 { let N: i32 = 2; return N; }");
    check_ok("fn f() -> i32 { return 1; } fn g() -> i32 { let f: i32 = 2; return f; }");
}

#[test]
fn local_declarations_are_not_visible_before_their_declaration() {
    let source = "fn f() -> i32 { let x = y; let y = 1; return x; }";
    let error = expect_error(source, SemanticErrorKind::UnknownIdentifier);
    assert_eq!(error.span.text(source), "y");

    let source2 = "fn f() -> i32 { { let a = 1; } return a; }";
    let error2 = expect_error(source2, SemanticErrorKind::UnknownIdentifier);
    assert_eq!(error2.span.text(source2), "a");

    // A for-initializer declaration is visible in the condition, update and
    // body but not after the loop.
    check_ok("fn f() { for (var i: i32 = 0; i < 4; i++) { let x = i; } }");
    assert!(has_error(
        "fn f() { for (var i: i32 = 0; i < 4; i++) { } let x = i; }",
        SemanticErrorKind::UnknownIdentifier
    ));
    // The for-initializer variable is visible in the update clause.
    assert!(has_error(
        "fn f() { for (var i: i32 = 0; i < 4; j++) { } }",
        SemanticErrorKind::UnknownIdentifier
    ));
}

#[test]
fn forward_module_references_are_allowed() {
    check_ok(
        r#"
        const N: u32 = WIDTH;
        const WIDTH: u32 = 4u;
        var<private> data: array<f32, N>;
        fn caller() -> i32 { return callee(); }
        fn callee() -> i32 { return helper(1); }
        fn helper(x: i32) -> i32 { return x; }
        struct Later { value: f32 }
        var<private> l: Later;
        "#,
    );
}

#[test]
fn user_declarations_can_shadow_predeclared_names() {
    // A module-scope function shadows the predeclared `min` builtin.
    let source = r#"
        fn min(a: i32, b: i32) -> i32 { return a; }
        fn f() -> i32 { return min(1, 2); }
        "#;
    let program = check_ok(source);
    assert!(program.function_by_name("min").is_some());

    // Calling the user `min` with the builtin's argument count but the
    // user's type rules uses the user-defined signature.
    assert!(has_error(
        "fn min(a: i32, b: i32) -> i32 { return a; } fn f() -> i32 { return min(1.0, 2.0); }",
        SemanticErrorKind::TypeMismatch
    ));
    // A local shadows a builtin as well and is not callable.
    assert!(has_error(
        "fn f() -> f32 { let length = 1.0; return length(vec2<f32>(1.0)); }",
        SemanticErrorKind::NotCallable
    ));
    // Without a local shadow, `length` is the builtin.
    check_ok("fn f(v: vec2<f32>) -> f32 { return length(v); }");
}

#[test]
fn use_of_non_value_names_is_a_helpful_error() {
    assert!(has_error(
        "struct S { x: i32 } fn f() { let a = S; }",
        SemanticErrorKind::InvalidExpression
    ));
    assert!(has_error(
        "fn g() {} fn f() { let a = g; }",
        SemanticErrorKind::InvalidExpression
    ));
    assert!(has_error(
        "fn f() { let a = texture_2d; }",
        SemanticErrorKind::InvalidExpression
    ));
    assert!(has_error(
        "fn f() { let a = read; }",
        SemanticErrorKind::InvalidExpression
    ));
    assert!(has_error(
        "fn f() { let a = min; }",
        SemanticErrorKind::InvalidExpression
    ));
    assert!(has_error("fn f() { let a = missing; }", SemanticErrorKind::UnknownIdentifier));
}

// ---------------------------------------------------------------------------
// Real shaders
// ---------------------------------------------------------------------------

const VERTEX_FRAGMENT_SHADER: &str = r#"// A small textured, lit vertex/fragment shader pair.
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
fn real_vertex_fragment_shader_type_checks() {
    let program = check_ok(VERTEX_FRAGMENT_SHADER);
    assert_eq!(program.entry_points.len(), 2);
    assert_eq!(program.entry_points[0].name, "vs_main");
    assert_eq!(program.entry_points[0].stage, ShaderStage::Vertex);
    assert_eq!(program.entry_points[1].stage, ShaderStage::Fragment);

    let vs = program.function_by_name("vs_main").unwrap();
    assert_eq!(vs.params.len(), 1);
    assert_eq!(vs.params[0].ty, Type::Struct(1));
    assert_eq!(vs.result, Some(Type::Struct(2)));
    assert_eq!(vs.workgroup_size, None);
    let fs = program.function_by_name("fs_main").unwrap();
    assert_eq!(fs.result, Some(vec_ty(4, ScalarType::F32)));
    assert_eq!(program.entry_point_by_name("fs_main").unwrap().function_index, 1);

    assert_eq!(program.globals.len(), 3);
    let uniforms = program.global_by_name("uniforms").unwrap();
    assert_eq!(uniforms.address_space, AddressSpace::Uniform);
    assert_eq!(uniforms.access_mode, AccessMode::Read);
    let tex = program.global_by_name("diffuse_texture").unwrap();
    assert_eq!(tex.address_space, AddressSpace::Handle);
    assert_eq!(tex.access_mode, AccessMode::Read);

    let vo = program.struct_by_name("VertexOutput").unwrap();
    assert_eq!(vo.members.len(), 3);
    assert_eq!(vo.members[0].offset, Some(0));
    assert_eq!(vo.members[1].offset, Some(16));
    assert_eq!(vo.members[2].offset, Some(32));
    assert_eq!(vo.layout, Some(TypeLayout { size: Some(48), align: 16, stride: None }));

    let uniforms_layout = program
        .layout_of(&program.global_by_name("uniforms").unwrap().ty)
        .unwrap();
    assert_eq!(uniforms_layout.size, Some(128));
    assert_eq!(uniforms_layout.align, 16);
}

const COMPUTE_SHADER: &str = r#"// A particle simulation compute shader.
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
fn real_compute_shader_type_checks() {
    let program = check_ok(COMPUTE_SHADER);
    assert_eq!(program.entry_points.len(), 1);
    let entry = &program.entry_points[0];
    assert_eq!(entry.name, "simulate");
    assert_eq!(entry.stage, ShaderStage::Compute);
    assert_eq!(entry.workgroup_size, Some([64, 1, 1]));
    assert_eq!(entry.function_index, 0);

    let simulate = program.function_by_name("simulate").unwrap();
    assert_eq!(simulate.params.len(), 1);
    assert_eq!(simulate.params[0].name, "global_id");
    assert_eq!(simulate.params[0].ty, vec_ty(3, ScalarType::U32));
    assert_eq!(simulate.result, None);
    assert_eq!(simulate.workgroup_size, Some([64, 1, 1]));
    assert!(simulate.has_workgroup_size_attr);

    assert_eq!(
        program.const_by_name("WORKGROUP_SIZE").unwrap().value,
        Some(ConstValue::U32(64))
    );
    assert_eq!(
        program.const_by_name("PI_OVER_2").unwrap().value,
        Some(ConstValue::F32(1.5707964))
    );
    assert_eq!(
        program.const_by_name("PI_OVER_2").unwrap().ty,
        Type::Scalar(ScalarType::F32)
    );
    let particles = program.global_by_name("particles").unwrap();
    assert_eq!(
        particles.ty,
        Type::Array {
            element: Box::new(Type::Struct(1)),
            size: ArraySize::Runtime
        }
    );
    let params = program.global_by_name("params").unwrap();
    assert_eq!(params.ty, Type::Struct(0));
    assert_eq!(params.address_space, AddressSpace::Uniform);
    assert_eq!(params.access_mode, AccessMode::Read);

    let particle = program.struct_by_name("Particle").unwrap();
    assert_eq!(particle.layout.unwrap().size, Some(32));
    assert_eq!(particle.layout.unwrap().align, 16);
}

#[test]
fn real_compute_shader_with_helpers_pointers_and_array_length() {
    let source = r#"
struct Particle {
    position: vec2<f32>,
    velocity: vec2<f32>,
}

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<storage, read_write> counts: array<u32>;
@group(0) @binding(2) var<uniform> scale: f32;

fn bump(p: ptr<function, u32>) {
    *p = *p + 1u;
}

fn advance(index: u32) {
    particles[index].position += particles[index].velocity * scale;
}

@compute @workgroup_size(64)
fn simulate(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let count = arrayLength(&particles);
    let index = global_id.x;
    if (index >= count) {
        return;
    }
    advance(index);
    var local_count: u32 = 0u;
    bump(&local_count);
    counts[index] = local_count;
    let p = &counts[index];
    *p = *p + 1u;
    let q = &*p;
    *q = 1u;
}
"#;
    let program = check_ok(source);
    let simulate = program.function_by_name("simulate").unwrap();
    assert_eq!(simulate.workgroup_size, Some([64, 1, 1]));
    let advance = program.function_by_name("advance").unwrap();
    assert_eq!(advance.params.len(), 1);
    assert_eq!(advance.result, None);
}

#[test]
fn atomic_workgroup_and_barrier_shader() {
    let source = r#"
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
    let program = check_ok(source);
    let entry = &program.entry_points[0];
    assert_eq!(entry.workgroup_size, Some([8, 8, 2]));
    assert_eq!(entry.stage, ShaderStage::Compute);

    let shared = program.global_by_name("shared_hits").unwrap();
    assert_eq!(shared.address_space, AddressSpace::Workgroup);
    assert_eq!(shared.access_mode, AccessMode::ReadWrite);
    assert_eq!(shared.ty, Type::Atomic(ScalarType::U32));
    let call_count = program.global_by_name("call_count").unwrap();
    assert_eq!(call_count.address_space, AddressSpace::Private);
    assert_eq!(call_count.access_mode, AccessMode::ReadWrite);
    assert_eq!(call_count.ty, Type::Scalar(ScalarType::U32));
}

// ---------------------------------------------------------------------------
// Literals, abstract numerics, unary/binary operators
// ---------------------------------------------------------------------------

#[test]
fn literal_inference_and_default_concretization() {
    // Each helper returns the inferred value type; a mismatch in the return
    // type would be reported.
    check_ok("fn f() -> i32 { let x = 1; return x; }");
    check_ok("fn f() -> u32 { let x = 1u; return x; }");
    check_ok("fn f() -> f32 { let x = 1.0; return x; }");
    check_ok("fn f() -> f32 { let x = 1f; return x; }");
    check_ok("fn f() -> i32 { let x = 1i; return x; }");
    check_ok("fn f() -> i32 { let x = 1 + 2; return x; }");
    check_ok("fn f() -> f32 { let x = 1 + 2.5; return x; }");
    check_ok("fn f() -> u32 { let x = 1 + 2u; return x; }");
    check_ok("fn f() -> i32 { let x = -1; return x; }");
    check_ok("fn f() -> f32 { let x: f32 = 1; return x; }");
    check_ok("fn f() -> u32 { let x: u32 = 1; return x; }");
    check_ok("fn f() -> i32 { let x: i32 = 1; return x; }");
    check_ok("fn f() -> f32 { let x: f32 = 1.5; return x; }");

    assert!(has_error("fn f() -> i32 { let x = 1u; return x; }", SemanticErrorKind::ReturnTypeMismatch));
    assert!(has_error("fn f() -> u32 { let x = 1.0; return x; }", SemanticErrorKind::ReturnTypeMismatch));
    assert!(has_error("fn f() { let x: i32 = 1.0; }", SemanticErrorKind::TypeMismatch));
    assert!(has_error("fn f() { let x = 1u + 2.5; }", SemanticErrorKind::InvalidOperand));
}

#[test]
fn abstract_value_representability_is_checked() {
    check_ok("fn f() { let a: u32 = 4294967295; }");
    check_ok("fn f() { let a: i32 = 2147483647; }");
    check_ok("fn f() { let a: i32 = -2147483648; }");
    check_ok("fn f() { let a: f32 = 1; }");
    check_ok("fn f() { let a = -2147483648; }");

    let cases = [
        "fn f() { let a: i32 = 2147483648; }",
        "fn f() { let a: u32 = -1; }",
        "fn f() { let a: u32 = 4294967296; }",
        "fn f() { let a = 2147483648; }",
        "fn f() { let a: f16 = 70000; }",
        "fn f() { let a: f32 = 1e40; }",
        "fn f() { let a: u32 = 1 - 2; }",
    ];
    for source in cases {
        assert!(
            has_error(source, SemanticErrorKind::LiteralOutOfRange),
            "expected LiteralOutOfRange for {source}"
        );
    }
    let error = expect_error(
        "fn f() { let a: u32 = -1; }",
        SemanticErrorKind::LiteralOutOfRange,
    );
    assert_eq!(error.span.text("fn f() { let a: u32 = -1; }"), "-1");
}

#[test]
fn unary_operator_typing() {
    check_ok("fn f() -> bool { return !true; }");
    check_ok("fn f() -> u32 { return ~1u; }");
    check_ok("fn f() -> i32 { return ~1; }");
    check_ok("fn f() -> f32 { return -1.5; }");
    check_ok("fn f() -> vec3<f32> { let v = vec3<f32>(1.0); return -v; }");
    check_ok("fn f() -> vec3<bool> { let v = vec3<bool>(true); return !v; }");
    check_ok("fn f() -> vec3<u32> { let v = vec3<u32>(1u); return ~v; }");

    assert!(has_error("fn f() { let x = -1u; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() { let x = !1; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() { let x = ~true; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error(
        "fn f() { let x = -mat2x2<f32>(); }",
        SemanticErrorKind::InvalidOperand
    ));
    assert!(has_error(
        "fn f() { let x = -true; }",
        SemanticErrorKind::InvalidOperand
    ));
}

#[test]
fn arithmetic_typing_scalars_vectors_and_matrices() {
    // vector-scalar and scalar-vector mixing is allowed for arithmetic.
    check_ok("fn f(v: vec3<f32>) -> vec3<f32> { return v + 1.0; }");
    check_ok("fn f(v: vec3<f32>) -> vec3<f32> { return 2.0 * v; }");
    check_ok("fn f(v: vec2<f32>) -> vec2<f32> { return v / 2.0; }");
    check_ok("fn f(v: vec3<u32>) -> vec3<u32> { return v % 3u; }");
    check_ok("fn f(v: vec3<f32>) -> vec3<f32> { return v * v; }");
    check_ok("fn f() -> vec2<f32> { return vec2<f32>(1.0, 2.0) / 2.0; }");
    check_ok("fn f() -> u32 { return 1u + 2; }");
    check_ok("fn f() -> f32 { return 1.0 + 2; }");

    // matrix arithmetic
    check_ok("fn f() -> mat2x2<f32> { return mat2x2<f32>() + mat2x2<f32>(); }");
    check_ok("fn f() -> mat2x2<f32> { return mat2x2<f32>() * 2.0; }");
    check_ok("fn f() -> mat2x2<f32> { return 2.0 * mat2x2<f32>(); }");
    check_ok("fn f() -> mat2x2<f32> { return mat2x2<f32>() * mat2x2<f32>(); }");
    check_ok("fn f(m: mat2x3<f32>, v: vec2<f32>) -> vec3<f32> { return m * v; }");
    check_ok("fn f(m: mat2x3<f32>, v: vec3<f32>) -> vec2<f32> { return v * m; }");
    check_ok("fn f(m: mat2x3<f32>, n: mat4x2<f32>) -> mat4x3<f32> { return m * n; }");

    assert!(has_error("fn f(m: mat2x2<f32>) -> mat2x2<f32> { return m + 2.0; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f(m: mat2x3<f32>, v: vec3<f32>) -> vec3<f32> { return m * v; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f(m: mat2x2<f32>, n: mat3x3<f32>) -> mat3x3<f32> { return m * n; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f(m: mat2x2<f32>) -> mat2x2<f32> { return m / 2.0; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f(v: vec3<f32>) -> vec3<f32> { return v + vec2<f32>(1.0); }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> i32 { return 1i + 1u; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> u32 { return 1u + 2.5; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> u32 { return true + false; }", SemanticErrorKind::InvalidOperand));
}

#[test]
fn comparison_and_logical_typing() {
    check_ok("fn f(a: i32, b: i32) -> bool { return a < b; }");
    check_ok("fn f(a: vec3<f32>, b: vec3<f32>) -> vec3<bool> { return a <= b; }");
    check_ok("fn f(a: vec2<u32>, b: vec2<u32>) -> vec2<bool> { return a == b; }");
    check_ok("fn f(a: bool, b: bool) -> bool { return a == b; }");
    check_ok("fn f(a: bool, b: bool) -> bool { return a != b; }");
    check_ok("fn f() -> bool { return 1 < 2.0; }");
    check_ok("fn f() -> bool { return 1u < 2; }");
    check_ok("fn f(a: bool, b: bool) -> bool { return a && b || !b; }");

    assert!(has_error("fn f(a: bool, b: bool) -> bool { return a < b; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f(a: mat2x2<f32>, b: mat2x2<f32>) -> bool { return a == b; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> bool { return 1u < 2i; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> bool { return 1 && true; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f(a: vec3<f32>, b: vec2<f32>) -> bool { return a == b; }", SemanticErrorKind::InvalidOperand));
}

#[test]
fn bitwise_and_shift_typing() {
    check_ok("fn f() -> u32 { return 1u & 2u; }");
    check_ok("fn f() -> u32 { return 1u | 2; }");
    check_ok("fn f() -> bool { return true & false; }");
    check_ok("fn f() -> bool { return true | false; }");
    check_ok("fn f() -> vec3<bool> { let a = vec3<bool>(true); return a & a; }");
    check_ok("fn f() -> u32 { return 1u << 3u; }");
    check_ok("fn f() -> u32 { return 1u << 3; }");
    check_ok("fn f() -> i32 { return 1 << 3u; }");
    check_ok("fn f(v: vec3<u32>) -> vec3<u32> { return v >> vec3<u32>(1u); }");
    check_ok("fn f() -> vec3<u32> { return vec3<u32>(1u) << vec3(1); }");
    check_ok("fn f() -> u32 { return ~0u; }");

    assert!(has_error("fn f() -> bool { return true ^ false; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> u32 { return 1u & 2i; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> u32 { return 1u << 3i; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> u32 { return 1.0 << 3; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f(v: vec3<u32>) -> vec3<u32> { return v << 1u; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> bool { return ~true; }", SemanticErrorKind::InvalidOperand));
}

// ---------------------------------------------------------------------------
// Constructors, swizzles, indexing, pointers
// ---------------------------------------------------------------------------

#[test]
fn scalar_and_vector_constructors() {
    check_ok("fn f() -> f32 { return f32(1); }");
    check_ok("fn f() -> i32 { return i32(1.9); }");
    check_ok("fn f() -> u32 { return u32(1u); }");
    check_ok("fn f() -> bool { return bool(1); }");
    check_ok("fn f() -> f32 { return f32(true); }");
    check_ok("fn f() -> bool { return bool(0.0); }");
    check_ok("fn f() -> vec3<f32> { return vec3<f32>(1.0); }");
    check_ok("fn f() -> vec3<f32> { return vec3<f32>(vec2<f32>(1.0, 2.0), 3.0); }");
    check_ok("fn f() -> vec4<f32> { return vec4<f32>(vec2<f32>(1.0), vec2<f32>(2.0)); }");
    check_ok("fn f() -> vec3<f32> { return vec3(1.0, 2.0, 3.0); }");
    check_ok("fn f() -> vec3<i32> { return vec3(1, 2, 3); }");
    check_ok("fn f() -> vec3<f32> { return vec3<f32>(vec3<i32>(1, 2, 3)) + vec3<f32>(1.0); }");
    check_ok("fn f() -> vec3<f32> { return vec3<f32>(vec3<u32>(1u, 2u, 3u)); }");
    check_ok("fn f() -> vec4<f32> { return vec4<f32>(); }");
    check_ok("fn f() -> vec3<i32> { return vec3(); }");

    assert!(has_error("fn f() { let v = vec3<f32>(1.0, 2.0); }", SemanticErrorKind::InvalidConversion));
    assert!(has_error("fn f() { let v = vec3<f32>(1.0, 2.0, 3.0, 4.0); }", SemanticErrorKind::InvalidConversion));
    assert!(has_error("fn f() { let v = vec3<f32>(vec2<f32>(1.0)); }", SemanticErrorKind::InvalidConversion));
    assert!(has_error("fn f() { let v = vec3<f32>(vec4<f32>(1.0)); }", SemanticErrorKind::InvalidConversion));
    assert!(has_error("fn f() { let v = vec3<f32>(1u, 2u, 3u); }", SemanticErrorKind::InvalidConversion));
    assert!(has_error("fn f() { let v = vec2<f32>(1.0, 2i); }", SemanticErrorKind::TypeMismatch));
    assert!(has_error("fn f() { let v = vec2<f32>(1.0, true); }", SemanticErrorKind::TypeMismatch));
    assert!(has_error("fn f() { let x = f32(vec2<f32>(1.0)); }", SemanticErrorKind::InvalidConversion));
    assert!(has_error("fn f() { let x = f32(); }", SemanticErrorKind::InvalidArgumentCount));
    assert!(has_error("fn f() { let x = f32<f32>(1.0); }", SemanticErrorKind::InvalidTemplateArguments));
}

#[test]
fn matrix_and_struct_and_array_constructors() {
    check_ok("fn f() -> mat2x2<f32> { return mat2x2<f32>(vec2<f32>(1.0, 2.0), vec2<f32>(3.0, 4.0)); }");
    check_ok("fn f() -> mat2x2<f32> { return mat2x2<f32>(1.0, 2.0, 3.0, 4.0); }");
    check_ok("fn f() -> mat2x2<f32> { return mat2x2(1.0, 2.0, 3.0, 4.0); }");
    check_ok("fn f(m: mat2x2<f32>) -> mat2x2<f32> { return mat2x2<f32>(m); }");
    check_ok("fn f() -> mat2x2<f32> { return mat2x2<f32>(); }");
    assert!(has_error("fn f() { let m = mat2x2<f32>(1.0); }", SemanticErrorKind::InvalidConversion));
    assert!(has_error("fn f() { let m = mat2x2<f32>(vec2<f32>(1.0)); }", SemanticErrorKind::InvalidConversion));
    assert!(has_error("fn f() { let m = mat2x2<f32>(vec3<f32>(1.0), vec2<f32>(2.0)); }", SemanticErrorKind::InvalidConversion));
    assert!(has_error("fn f() { let m = mat2x2<f32>(vec2<i32>(1, 2), vec2<i32>(3, 4)); }", SemanticErrorKind::InvalidConversion));

    check_ok("struct S { a: i32, b: f32 } fn make() -> S { return S(1, 2.0); } fn zero() -> S { return S(); }");
    assert!(has_error(
        "struct S { a: i32, b: f32 } fn bad() -> S { return S(1.0, 2); }",
        SemanticErrorKind::TypeMismatch
    ));
    assert!(has_error(
        "struct S { a: i32, b: f32 } fn argc() -> S { return S(1); }",
        SemanticErrorKind::InvalidArgumentCount
    ));
    assert!(has_error(
        "struct S { a: atomic<u32> } fn f() -> S { return S(); }",
        SemanticErrorKind::NotConstructible
    ));
    check_ok("fn f() -> array<f32, 2> { return array<f32, 2>(1.0, 2.0); }");
    check_ok("fn f() -> array<f32, 2> { return array<f32, 2>(); }");
    check_ok("fn f() -> array<f32, 2> { return array(1.0, 2.0); }");
    check_ok("fn f() -> array<i32, 3> { return array(1, 2, 3); }");
    check_ok("fn f() -> array<f32, 2> { return array<f32>(1, 2); }");
    check_ok("fn f() -> array<f32, 2> { return array<f32, 2>(1.0, 2.0); }");

    assert!(has_error("fn f() { let a = array<f32, 2>(1.0); }", SemanticErrorKind::InvalidArgumentCount));
    assert!(has_error("fn f() { let a = array(1u, 2i); }", SemanticErrorKind::TypeMismatch));
    check_ok("fn f() -> array<f32, 2> { return array(1, 2.0); }");
    assert!(has_error("fn f() { let a = array(); }", SemanticErrorKind::InvalidTemplateArguments));
    assert!(has_error("fn f() { let a = array<f32>(); }", SemanticErrorKind::InvalidArrayLength));
}

#[test]
fn alias_constructors_are_supported() {
    check_ok(
        r#"
        alias Vec = vec3<f32>;
        alias Int = i32;
        alias Arr = array<f32, 2>;
        struct S { x: f32 }
        alias SS = S;
        fn v() -> Vec { return Vec(1.0, 2, 3.0); }
        fn i() -> i32 { return Int(1.9); }
        fn a() -> Arr { return Arr(1.0, 2.0); }
        fn s() -> S { return SS(1.0); }
        "#,
    );
    assert!(has_error(
        "alias P = ptr<function, i32>; fn f() { let p = P(); }",
        SemanticErrorKind::NotConstructible
    ));
    assert!(has_error(
        "alias V = vec2<f32>; fn f() { let v = V<f32>(1.0); }",
        SemanticErrorKind::InvalidTemplateArguments
    ));
}

#[test]
fn vector_swizzles_and_member_access() {
    check_ok("fn f(v: vec4<f32>) -> vec3<f32> { return v.xyz; }");
    check_ok("fn f(v: vec4<f32>) -> vec2<f32> { return v.rg; }");
    check_ok("fn f(v: vec3<f32>) -> f32 { return v.z; }");
    check_ok("fn f(v: vec4<i32>) -> vec2<i32> { return v.wx; }");
    check_ok("struct S { a: i32 } fn f(s: S) -> i32 { return s.a; }");
    check_ok("struct S { a: vec2<f32> } fn f(s: S) -> f32 { return s.a.y; }");
    check_ok("fn f() { var v = vec3<f32>(0.0); v.x = 1.0; }");
    check_ok("fn f() { var v = vec3<f32>(0.0); let p = &v.y; *p = 1.0; }");
    check_ok("struct S { a: i32 } fn f() { var s = S(0); s.a = 1; }");

    assert!(has_error("fn f(v: vec3<f32>) -> vec4<f32> { return v.xyzw; }", SemanticErrorKind::InvalidSwizzle));
    assert!(has_error("fn f(v: vec3<f32>) -> f32 { return v.w; }", SemanticErrorKind::InvalidSwizzle));
    assert!(has_error("fn f(v: vec4<f32>) -> vec2<f32> { return v.xr; }", SemanticErrorKind::InvalidSwizzle));
    assert!(has_error("fn f(v: vec3<f32>) -> f32 { return v.xy; }", SemanticErrorKind::ReturnTypeMismatch));
    assert!(has_error("fn f(v: vec3<f32>) -> f32 { return v.qq; }", SemanticErrorKind::InvalidSwizzle));
    assert!(has_error("fn f(x: f32) -> f32 { return x.x; }", SemanticErrorKind::UnknownMember));
    assert!(has_error("struct S { a: i32 } fn f(s: S) -> i32 { return s.b; }", SemanticErrorKind::UnknownMember));
    assert!(has_error(
        "fn f() { var v = vec3<f32>(0.0); v.xy = vec2<f32>(1.0); }",
        SemanticErrorKind::InvalidAssignmentTarget
    ));
    assert!(has_error(
        "fn f() { let v = vec3<f32>(0.0); v.x = 1.0; }",
        SemanticErrorKind::InvalidAssignmentTarget
    ));
    assert!(has_error(
        "fn f() { var v = vec3<f32>(0.0); let p = &v.x; p = p; }",
        SemanticErrorKind::InvalidAssignmentTarget
    ));
}

#[test]
fn indexing_vectors_matrices_arrays_and_bounds() {
    check_ok("fn f(v: vec4<f32>) -> f32 { return v[1]; }");
    check_ok("fn f(v: vec4<f32>) -> f32 { return v[1u]; }");
    check_ok("fn f(m: mat4x4<f32>) -> vec4<f32> { return m[2]; }");
    check_ok("fn f(a: array<f32, 4>) -> f32 { return a[0]; }");
    check_ok("fn f(a: array<f32, 4>, i: u32) -> f32 { return a[i]; }");
    check_ok("fn f(a: array<f32, 4>) -> f32 { return a[3]; }");
    check_ok("fn f(a: array<f32, 4>) -> f32 { let x = 1; return a[x]; }");
    check_ok("struct S { a: array<i32, 2> } fn f(s: S) -> i32 { return s.a[1]; }");
    check_ok("fn f() { var v = vec4<f32>(0.0); v[1] = 1.0; }");
    check_ok("fn f() { var a = array<i32, 2>(0, 0); a[1] = 3; }");

    assert!(has_error("fn f(v: vec3<f32>) -> f32 { return v[3]; }", SemanticErrorKind::IndexOutOfBounds));
    assert!(has_error("fn f(v: vec3<f32>) -> f32 { return v[-1]; }", SemanticErrorKind::IndexOutOfBounds));
    assert!(has_error("fn f(m: mat2x2<f32>) -> vec2<f32> { return m[2]; }", SemanticErrorKind::IndexOutOfBounds));
    assert!(has_error("fn f(a: array<f32, 2>) -> f32 { return a[2]; }", SemanticErrorKind::IndexOutOfBounds));
    assert!(has_error("fn f(a: array<f32, 2>) -> f32 { return a[1.0]; }", SemanticErrorKind::InvalidIndexType));
    assert!(has_error("fn f(a: array<f32, 2>) -> f32 { return a[1u + 1u]; }", SemanticErrorKind::IndexOutOfBounds));
    assert!(has_error("struct S { a: i32 } fn f(s: S) -> i32 { return s[0]; }", SemanticErrorKind::NotIndexable));
    assert!(has_error("fn f(x: i32) -> i32 { return x[0]; }", SemanticErrorKind::NotIndexable));
    assert!(has_error("fn f() { var v = vec3<f32>(0.0); let p = &v[1]; p = p; }", SemanticErrorKind::InvalidAssignmentTarget));
}

#[test]
fn pointer_operations_and_address_of_rules() {
    check_ok(
        r#"
        fn bump(p: ptr<function, i32>) { *p = *p + 1; }
        fn run() {
            var x: i32 = 0;
            bump(&x);
            let p = &x;
            *p = 3;
            let q = &*p;
            *q = 4;
            var v = vec2<f32>(0.0);
            let c = &v.x;
            *c = 1.0;
        }
        "#,
    );
    assert!(has_error("fn f() { let x = 1; let p = &x; }", SemanticErrorKind::AddressOfNonReference));
    assert!(has_error("fn f() { let x = 1; let p = &(x + 1); }", SemanticErrorKind::AddressOfNonReference));
    assert!(has_error("fn f() { let x = 1; let p = *x; }", SemanticErrorKind::NotDereferenceable));
    assert!(has_error("fn f(p: ptr<private, i32>) {} fn g() { var x: i32 = 0; f(&x); }", SemanticErrorKind::TypeMismatch));
    assert!(has_error(
        "@group(0) @binding(0) var t: texture_2d<f32>; fn f() { let p = &t; }",
        SemanticErrorKind::InvalidOperand
    ));
    assert!(has_error(
        "@group(0) @binding(0) var<uniform> u: i32; fn f() { let p = &u; *p = 1; }",
        SemanticErrorKind::ImmutableAssignment
    ));
}

#[test]
fn bitcast_rules() {
    check_ok("fn f() -> u32 { return bitcast<u32>(1.0f); }");
    check_ok("fn f() -> i32 { return bitcast<i32>(1u); }");
    check_ok("fn f() -> f32 { return bitcast<f32>(1i); }");
    check_ok("fn f() -> u32 { return bitcast<u32>(1); }");
    check_ok("fn f() -> u32 { return bitcast<u32>(1u); }");
    check_ok("fn f() -> vec2<f32> { return bitcast<vec2<f32>>(vec2<u32>(1u, 2u)); }");
    check_ok("fn f() -> vec2<u32> { return bitcast<vec2<u32>>(vec2(1, 2)); }");

    assert!(has_error("fn f() -> u32 { return bitcast<u32>(1u, 2u); }", SemanticErrorKind::InvalidArgumentCount));
    assert!(has_error("fn f() -> u32 { return bitcast(1u); }", SemanticErrorKind::InvalidTemplateArguments));
    assert!(has_error("fn f() -> i32 { return bitcast<i32>(1.0); }", SemanticErrorKind::InvalidConversion));
    assert!(has_error("fn f() -> vec2<u32> { return bitcast<vec2<u32>>(1u); }", SemanticErrorKind::InvalidConversion));
    assert!(has_error("fn f() -> bool { return bitcast<bool>(true); }", SemanticErrorKind::InvalidType));
}

// ---------------------------------------------------------------------------
// User-defined function calls, recursion, must_use
// ---------------------------------------------------------------------------

#[test]
fn user_function_calls_check_arguments_and_return_types() {
    check_ok(
        r#"
        fn add(a: i32, b: i32) -> i32 { return a + b; }
        fn use_add() -> i32 { return add(1, 2); }
        fn noop() {}
        fn call_noop() { noop(); }
        "#,
    );
    assert!(has_error(
        "fn add(a: i32, b: i32) -> i32 { return a + b; } fn f() -> i32 { return add(1); }",
        SemanticErrorKind::InvalidArgumentCount
    ));
    assert!(has_error(
        "fn add(a: i32, b: i32) -> i32 { return a + b; } fn f() -> i32 { return add(1.0, 2); }",
        SemanticErrorKind::TypeMismatch
    ));
    assert!(has_error(
        "fn noop() {} fn f() -> i32 { return noop(); }",
        SemanticErrorKind::ReturnTypeMismatch
    ));
    assert!(has_error(
        "fn noop() {} fn f() { let x = noop(); }",
        SemanticErrorKind::NotConstructible
    ));
    assert!(has_error("fn f() { let x = 1; x(); }", SemanticErrorKind::NotCallable));
    assert!(has_error("fn f() { missing(); }", SemanticErrorKind::UnknownFunction));
    assert!(has_error(
        "fn f() { let x = 1; let y = (1 + 2)(); }",
        SemanticErrorKind::NotCallable
    ));
    assert!(has_error("fn f() { 1 + 2; }", SemanticErrorKind::InvalidExpressionStatement));
    assert!(has_error("fn f() { let x = 1; x = 2; }", SemanticErrorKind::InvalidAssignmentTarget));
}

#[test]
fn entry_points_cannot_be_called_and_recursion_is_rejected() {
    let call_entry = r#"
        @compute @workgroup_size(1) fn entry() {}
        fn helper() { entry(); }
        "#;
    expect_error(call_entry, SemanticErrorKind::CallEntryPoint);

    let direct = "fn f() -> i32 { return f(); }";
    let error = expect_error(direct, SemanticErrorKind::RecursiveFunction);
    assert!(error.message.contains("recursive function call cycle"));

    let mutual = "fn a() -> i32 { return b(); } fn b() -> i32 { return a(); }";
    expect_error(mutual, SemanticErrorKind::RecursiveFunction);

    let indirect = "fn a() -> i32 { return b(); } fn b() -> i32 { return c(); } fn c() -> i32 { return a(); }";
    expect_error(indirect, SemanticErrorKind::RecursiveFunction);

    // Non-recursive shared calls are fine.
    check_ok(
        r#"
        fn leaf(x: i32) -> i32 { return x + 1; }
        fn left(x: i32) -> i32 { return leaf(x); }
        fn right(x: i32) -> i32 { return leaf(x) + 1; }
        fn top(x: i32) -> i32 { return left(x) + right(x); }
        "#,
    );
}

#[test]
fn must_use_functions_must_have_their_result_used() {
    check_ok("fn value() -> i32 { return 1; } fn f() { let x = value(); _ = x; }");
    check_ok("fn value() -> i32 { return 1; } fn f() { _ = value(); }");
    check_ok("@must_use fn value() -> i32 { return 1; } fn f() -> i32 { return value() + 1; }");
    check_ok("@must_use fn value() -> i32 { return 1; } fn f() { let x = value(); _ = x; }");

    assert!(has_error(
        "@must_use fn value() -> i32 { return 1; } fn f() { value(); }",
        SemanticErrorKind::MustUseResult
    ));
    assert!(has_error(
        "@must_use fn value() -> i32 { return 1; } fn f() { for (; true; value()) { break; } }",
        SemanticErrorKind::MustUseResult
    ));
    assert!(has_error(
        "@must_use fn nothing() {}",
        SemanticErrorKind::InvalidAttribute
    ));
    // A non-must_use value-returning call used as a statement is accepted.
    check_ok("fn value() -> i32 { return 1; } fn f() { value(); }");
}

// ---------------------------------------------------------------------------
// Builtin functions
// ---------------------------------------------------------------------------

#[test]
fn numeric_and_logical_builtins_type_check() {
    check_ok("fn f(v: vec3<f32>) -> f32 { return length(v); }");
    check_ok("fn f(x: f32) -> f32 { return length(x); }");
    check_ok("fn f(v: vec3<f32>) -> vec3<f32> { return normalize(v); }");
    check_ok("fn f(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> { return cross(a, b); }");
    check_ok("fn f(a: f32, b: f32) -> f32 { return distance(a, b); }");
    check_ok("fn f(a: i32, b: i32) -> i32 { return min(a, b); }");
    check_ok("fn f(a: u32, b: u32) -> u32 { return max(a, b); }");
    check_ok("fn f(a: f32, b: f32, c: f32) -> f32 { return clamp(a, b, c); }");
    check_ok("fn f() -> f32 { return dot(vec2<f32>(1.0), vec2<f32>(2.0)); }");
    check_ok("fn f() -> i32 { return dot(vec3<i32>(1), vec3<i32>(2)); }");
    check_ok("fn f(m: mat3x3<f32>) -> f32 { return determinant(m); }");
    check_ok("fn f(m: mat2x3<f32>) -> mat3x2<f32> { return transpose(m); }");
    check_ok("fn f(a: f32, b: f32) -> f32 { return pow(a, b); }");
    check_ok("fn f() -> f32 { return atan2(1.0, 2.0); }");
    check_ok("fn f() -> f32 { return sqrt(2); }");
    check_ok("fn f() -> f32 { return abs(-1.0); }");
    check_ok("fn f() -> f32 { return fract(1.5); }");
    check_ok("fn f() -> i32 { return abs(-1); }");
    check_ok("fn f() -> u32 { return abs(1u); }");
    check_ok("fn f(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> { return mix(a, b, 0.5); }");
    check_ok("fn f() -> vec3<f32> { return mix(vec3<f32>(0.0), vec3<f32>(1.0), vec3<f32>(0.5)); }");
    check_ok("fn f() -> vec4<f32> { return select(vec4<f32>(0.0), vec4<f32>(1.0), vec4<bool>(true)); }");
    check_ok("fn f() -> f32 { return select(1.0, 2.0, true); }");
    check_ok("fn f(v: vec3<bool>) -> bool { return all(v); }");
    check_ok("fn f() -> bool { return any(vec2<bool>(false, true)); }");
    check_ok("fn f(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> { return reflect(a, b); }");
    check_ok("fn f(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> { return refract(a, b, 0.5); }");
    check_ok("fn f(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> { return fma(a, b, c); }");
    check_ok("fn f(a: f32, b: f32, c: f32) -> f32 { return smoothstep(a, b, c); }");
    check_ok("fn f(a: f32, b: f32) -> f32 { return step(a, b); }");
    check_ok("fn f(x: u32) -> u32 { return countOneBits(x); }");
    check_ok("fn f(x: u32) -> u32 { return reverseBits(x); }");
    check_ok("fn f(x: u32) -> u32 { return extractBits(x, 0u, 4u); }");
    check_ok("fn f(x: u32) -> u32 { return insertBits(x, 1u, 0u, 4u); }");
    check_ok("fn f(x: vec4<f32>) -> u32 { return pack4x8unorm(x); }");
    check_ok("fn f(x: u32) -> vec4<f32> { return unpack4x8unorm(x); }");
    check_ok("fn f(x: u32) -> u32 { return dot4U8Packed(x, x); }");
    check_ok("fn f(v: vec3<f32>) -> vec3<f32> { return dpdx(v); }");
    check_ok("fn f(x: f32) -> f32 { return quantizeToF16(x); }");

    assert!(has_error("fn f() -> u32 { return min(1u, 1i); }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> f32 { return length(vec3<i32>(1)); }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> f32 { return dot(1.0, 2.0); }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> f32 { return clamp(1.0, 2.0); }", SemanticErrorKind::InvalidArgumentCount));
    assert!(has_error("fn f() -> bool { return all(1); }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> f32 { return select(1.0, 2.0, 1); }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> f32 { return normalize(1.0); }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> f32 { return determinant(vec4<f32>(1.0)); }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> f32 { return transpose(1.0); }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> u32 { return countOneBits(1); }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> f32 { return quantizeToF16(1.0); }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() -> vec2<f32> { return normalize(vec3<f32>(1.0)); }", SemanticErrorKind::ReturnTypeMismatch));
    assert!(has_error("fn f() -> vec3<f32> { return cross(vec2<f32>(1.0), vec2<f32>(1.0)); }", SemanticErrorKind::InvalidOperand));
}

#[test]
fn array_length_and_unknown_builtins() {
    let ok = r#"
        @group(0) @binding(0) var<storage, read> data: array<f32>;
        fn count() -> u32 { return arrayLength(&data); }
        "#;
    check_ok(ok);

    assert!(has_error(
        "@group(0) @binding(0) var<storage, read> data: array<f32>; fn f() -> u32 { return arrayLength(data); }",
        SemanticErrorKind::InvalidOperand
    ));
    assert!(has_error(
        "var<private> x: i32; fn f() -> u32 { return arrayLength(&x); }",
        SemanticErrorKind::InvalidOperand
    ));
    assert!(has_error("fn f() { subgroupAdd(1u); }", SemanticErrorKind::UnknownBuiltin));
    assert!(has_error("fn f() { modf(1.0); }", SemanticErrorKind::UnknownBuiltin));
    assert!(has_error("fn f() { doesNotExist(1); }", SemanticErrorKind::UnknownFunction));
}

#[test]
fn texture_builtins_type_check() {
    let common = r#"
        var tex: texture_2d<f32>;
        var tex3d: texture_3d<f32>;
        var array_tex: texture_2d_array<f32>;
        var int_tex: texture_2d<i32>;
        var uint_tex: texture_2d<u32>;
        var depth_tex: texture_depth_2d;
        var samp: sampler;
        var csamp: sampler_comparison;
        var st_write: texture_storage_2d<rgba8unorm, write>;
        var st_read: texture_storage_2d<r32float, read>;
        "#;
    let mut source = String::new();
    source.push_str(common);
    source.push_str(
        r#"
        fn sample() -> vec4<f32> { return textureSample(tex, samp, vec2<f32>(0.0)); }
        fn sample_level() -> vec4<f32> { return textureSampleLevel(tex, samp, vec2<f32>(0.0), 0.0); }
        fn sample_grad() -> vec4<f32> { return textureSampleGrad(tex, samp, vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0)); }
        fn sample_bias() -> vec4<f32> { return textureSampleBias(tex, samp, vec2<f32>(0.0), 0.0); }
        fn sample_int() -> vec4<i32> { return textureSample(int_tex, samp, vec2<f32>(0.0)); }
        fn sample_uint() -> vec4<u32> { return textureSample(uint_tex, samp, vec2<f32>(0.0)); }
        fn sample_base() -> vec4<f32> { return textureSampleBaseClampToEdge(tex, samp, vec2<f32>(0.0)); }
        fn compare() -> f32 { return textureSampleCompare(depth_tex, csamp, vec2<f32>(0.0), 0.5); }
        fn compare_level() -> f32 { return textureSampleCompareLevel(depth_tex, csamp, vec2<f32>(0.0), 0.5); }
        fn dims() -> vec2<u32> { return textureDimensions(tex); }
        fn dims3() -> vec3<u32> { return textureDimensions(tex3d); }
        fn layers() -> u32 { return textureNumLayers(array_tex); }
        fn levels() -> u32 { return textureNumLevels(tex); }
        fn load() -> vec4<f32> { return textureLoad(tex, vec2<i32>(0, 0), 0); }
        fn load_storage() -> vec4<f32> { return textureLoad(st_write, vec2<i32>(0, 0)); }
        fn store() { textureStore(st_write, vec2<i32>(0, 0), vec4<f32>(1.0)); }
        "#,
    );
    check_ok(source.as_str());

    assert!(has_error(
        "var tex: texture_2d<f32>; var samp: sampler; fn f() { textureSample(tex, samp); }",
        SemanticErrorKind::InvalidArgumentCount
    ));
    assert!(has_error(
        "var tex: texture_2d<f32>; var samp: sampler; fn f() { textureSample(tex, samp, 1.0); }",
        SemanticErrorKind::InvalidOperand
    ));
    assert!(has_error(
        "var tex: texture_2d<f32>; var csamp: sampler_comparison; fn f() { textureSample(tex, csamp, vec2<f32>(0.0)); }",
        SemanticErrorKind::InvalidOperand
    ));
    assert!(has_error(
        "var depth_tex: texture_depth_2d; var samp: sampler; fn f() { textureSampleCompare(depth_tex, samp, vec2<f32>(0.0), 0.5); }",
        SemanticErrorKind::InvalidOperand
    ));
    assert!(has_error(
        "var tex: texture_2d<f32>; fn f() -> vec4<f32> { return textureSample(tex, tex, vec2<f32>(0.0)); }",
        SemanticErrorKind::InvalidOperand
    ));
    assert!(has_error(
        "var st_read: texture_storage_2d<r32float, read>; fn f() { textureStore(st_read, vec2<i32>(0), vec4<f32>(1.0)); }",
        SemanticErrorKind::InvalidOperand
    ));
    assert!(has_error(
        "var st_write: texture_storage_2d<rgba8unorm, write>; fn f() { textureStore(st_write, vec2<i32>(0), vec4<i32>(1)); }",
        SemanticErrorKind::TypeMismatch
    ));
    assert!(has_error(
        "var st_write: texture_storage_2d<rgba8unorm, write>; fn f() { textureStore(st_write, 0, vec4<f32>(1.0)); }",
        SemanticErrorKind::InvalidOperand
    ));
    assert!(has_error(
        "var tex: texture_2d<f32>; fn f() -> vec4<f32> { return textureLoad(tex, 0, 0); }",
        SemanticErrorKind::InvalidOperand
    ));
}

#[test]
fn atomic_builtins_require_atomic_pointers() {
    let ok = r#"
        @group(0) @binding(0) var<storage, read_write> counter: atomic<u32>;
        var<workgroup> flag: atomic<i32>;
        fn bump() {
            let old = atomicAdd(&counter, 1u);
            atomicStore(&flag, -1);
            let v = atomicLoad(&flag);
            atomicSub(&counter, 1u);
            atomicMax(&counter, 5u);
            atomicMin(&counter, 2u);
            atomicAnd(&counter, 3u);
            atomicOr(&counter, 4u);
            atomicXor(&counter, 1u);
            let exchanged = atomicExchange(&counter, 9u);
            _ = old;
            _ = exchanged;
            _ = v;
        }
        "#;
    check_ok(ok);

    assert!(has_error(
        "@group(0) @binding(0) var<storage, read_write> plain: u32; fn f() { atomicAdd(&plain, 1u); }",
        SemanticErrorKind::InvalidOperand
    ));
    assert!(has_error(
        "@group(0) @binding(0) var<storage, read_write> c: atomic<u32>; fn f() { atomicStore(&c, 1i); }",
        SemanticErrorKind::TypeMismatch
    ));
    assert!(has_error(
        "fn f(x: u32) -> u32 { return atomicLoad(x); }",
        SemanticErrorKind::InvalidOperand
    ));
    assert!(has_error(
        "@group(0) @binding(0) var<storage, read_write> c: atomic<u32>; fn f() { atomicAdd(&c); }",
        SemanticErrorKind::InvalidArgumentCount
    ));
}

// ---------------------------------------------------------------------------
// Statements: declarations, assignment, control flow, returns
// ---------------------------------------------------------------------------

#[test]
fn local_declaration_rules() {
    check_ok("fn f() { var x: i32; let y = 1; const C: i32 = 2; }");
    check_ok("fn f() { var x = 1; var y: f32 = 2.0; var z: u32; }");
    check_ok("fn f() { var x: vec3<f32>; }");
    check_ok("fn f() { const C = 1; const D = C + 1; let x: i32 = D; }");
    check_ok("fn f() { const N: u32 = 4u; var a: array<f32, N>; }");
    check_ok("fn f() { const V = vec3(1, 2, 3); let v: vec3<i32> = V; }");

    assert!(has_error("fn f() { var x; }", SemanticErrorKind::MissingInitializer));
    assert!(has_error("fn f() { var x: i32 = 1.0; }", SemanticErrorKind::TypeMismatch));
    assert!(has_error("fn f() { let x: i32 = true; }", SemanticErrorKind::TypeMismatch));
    assert!(has_error("fn f() { var x: ptr<function, i32>; }", SemanticErrorKind::NotConstructible));
    assert!(has_error("fn f() { let x: array<f32> = array(1.0, 2.0); }", SemanticErrorKind::NotConstructible));
    assert!(has_error("fn f() { let x: atomic<u32> = atomic<u32>(); }", SemanticErrorKind::NotCallable));
    assert!(has_error("fn f() { var<private> x: i32; }", SemanticErrorKind::InvalidAddressSpace));
    assert!(has_error("fn f() { var<storage> x: i32; }", SemanticErrorKind::InvalidAddressSpace));
    check_ok("fn f() { var<function> x: i32; }");
    assert!(has_error("fn f() { var<function, read_write> x: i32; }", SemanticErrorKind::InvalidAccessMode));
    assert!(has_error(
        "fn f() { let x = 1; let y = x; } fn g() { const C: i32 = unknown; }",
        SemanticErrorKind::UnknownIdentifier
    ));
}

#[test]
fn local_const_initializer_must_be_a_const_expression() {
    check_ok("fn f() { const C: i32 = 2 * 3; const D: i32 = C + 1; }");
    check_ok("fn f(a: i32) { const N: u32 = 4u; let x: u32 = N; }");
    let var_ref = "fn f() { var x = 1; const C: i32 = x; }";
    expect_error(var_ref, SemanticErrorKind::NonConstExpression);
    let let_ref = "fn f() { let x = 1; const C: i32 = x; }";
    expect_error(let_ref, SemanticErrorKind::NonConstExpression);
    let param_ref = "fn f(a: i32) { const C: i32 = a; }";
    expect_error(param_ref, SemanticErrorKind::NonConstExpression);
    let call_ref = "fn g() -> i32 { return 1; } fn f() { const C: i32 = g(); }";
    expect_error(call_ref, SemanticErrorKind::NonConstExpression);
    let cycle = "const A: i32 = B; const B: i32 = A;";
    expect_error(cycle, SemanticErrorKind::CyclicConstant);
    // A local declaration's scope starts at the declaration, so this local
    // `C` initializer refers to the module-scope `C` (valid shadowing).
    check_ok("const C: i32 = 1; fn f() { const C: i32 = C + 1; }");
}

#[test]
fn assignments_compound_assignments_and_immutability() {
    check_ok(
        r#"
        @group(0) @binding(0) var<storage, read_write> data: array<i32>;
        fn f() {
            var x: i32 = 0;
            x = 1;
            x += 1;
            x -= 1;
            x *= 2;
            x /= 2;
            x %= 2;
            x &= 3;
            x |= 4;
            x ^= 5;
            x <<= 1u;
            x >>= 1u;
            var u: u32 = 0u;
            u += 1;
            var fv: f32 = 0.0;
            fv += 1;
            var v: vec3<f32> = vec3<f32>(0.0);
            v *= 2.0;
            v += vec3<f32>(1.0);
            v.x = 1.0;
            data[0] = 1;
            data[0] += 1;
            data[0]++;
            data[0]--;
        }
        "#,
    );

    assert!(has_error("fn f() { let x = 1; x = 2; }", SemanticErrorKind::InvalidAssignmentTarget));
    assert!(has_error("fn f() { const C: i32 = 1; C = 2; }", SemanticErrorKind::InvalidAssignmentTarget));
    assert!(has_error("fn f() { var x: i32 = 0; x += 1.0; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() { var x: i32 = 0; x += 1u; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() { var x: u32 = 0u; x -= 1i; }", SemanticErrorKind::InvalidOperand));
    assert!(has_error("fn f() { var x: i32 = 0; x = 1u; }", SemanticErrorKind::TypeMismatch));
    assert!(has_error("fn f() { var x: i32 = 0; x = 1.0; }", SemanticErrorKind::TypeMismatch));
    assert!(has_error(
        "@group(0) @binding(0) var<storage, read> data: i32; fn f() { data = 1; }",
        SemanticErrorKind::ImmutableAssignment
    ));
    assert!(has_error(
        "@group(0) @binding(0) var<storage, read> data: i32; fn f() { data += 1; }",
        SemanticErrorKind::ImmutableAssignment
    ));
    assert!(has_error(
        "@group(0) @binding(0) var<uniform> data: i32; fn f() { data = 1; }",
        SemanticErrorKind::ImmutableAssignment
    ));
    assert!(has_error(
        "@group(0) @binding(0) var<storage, read> data: array<i32>; fn f() { data[0] = 1; }",
        SemanticErrorKind::ImmutableAssignment
    ));
    assert!(has_error(
        "@group(0) @binding(0) var<storage, read_write> data: array<i32>; fn f() { data = data; }",
        SemanticErrorKind::InvalidAssignmentTarget
    ));
    assert!(has_error(
        "@group(0) @binding(0) var<storage, read_write> a: atomic<u32>; fn f() { a = 1u; }",
        SemanticErrorKind::InvalidAssignmentTarget
    ));
}

#[test]
fn increment_decrement_targets() {
    check_ok("fn f() { var x: i32 = 0; x++; x--; var u: u32 = 0u; u++; }");
    check_ok("fn f() { var a: array<i32, 2>; a[1]++; }");
    check_ok("fn f() { var v = vec2<i32>(0, 0); v.x++; }");
    check_ok(
        "@group(0) @binding(0) var<storage, read_write> data: array<i32>; fn f() { data[0]++; }",
    );

    assert!(has_error("fn f() { let x = 0; x++; }", SemanticErrorKind::InvalidIncrementTarget));
    assert!(has_error("fn f() { var x: f32 = 0.0; x++; }", SemanticErrorKind::InvalidIncrementTarget));
    assert!(has_error("fn f() { var x: vec2<i32> = vec2<i32>(0, 0); x++; }", SemanticErrorKind::InvalidIncrementTarget));
    assert!(has_error("fn f() { var x: i32 = 0; (x + 1)++; }", SemanticErrorKind::InvalidIncrementTarget));
    assert!(has_error(
        "@group(0) @binding(0) var<storage, read> data: array<i32>; fn f() { data[0]++; }",
        SemanticErrorKind::ImmutableAssignment
    ));
}

#[test]
fn phony_assignment_and_expression_statements() {
    check_ok(
        r#"
        @group(0) @binding(0) var<storage> data: array<f32>;
        @group(0) @binding(1) var tex: texture_2d<f32>;
        @group(0) @binding(2) var samp: sampler;
        fn side_effect() {}
        fn f() {
            _ = 1;
            _ = 1.0;
            _ = &data;
            _ = tex;
            _ = samp;
            side_effect();
        }
        "#,
    );
    assert!(has_error(
        "struct S { data: array<f32> } @group(0) @binding(0) var<storage> s: S; fn f() { _ = s; }",
        SemanticErrorKind::InvalidPhonyAssignment
    ));
    assert!(has_error(
        "fn noop() {} fn f() { _ = noop(); }",
        SemanticErrorKind::InvalidPhonyAssignment
    ));
    assert!(has_error(
        "fn f() { 1 + 2; }",
        SemanticErrorKind::InvalidExpressionStatement
    ));
}

#[test]
fn control_flow_conditions_and_loop_keywords() {
    check_ok(
        r#"
        fn f(a: i32, b: bool) {
            if (b) { } else if (a > 0) { } else { }
            while (b) { break; }
            for (var i: i32 = 0; i < 4; i++) { continue; }
            loop {
                if (b) { break; }
                continue;
                continuing {
                    break if a > 3;
                }
            }
        }
        "#,
    );
    check_ok("fn f() { for (;;) { break; } }");
    check_ok("fn f() { loop { loop { break; } break; } }");

    assert!(has_error("fn f() { if (1) { } }", SemanticErrorKind::NonBoolCondition));
    assert!(has_error("fn f() { while (1u) { } }", SemanticErrorKind::NonBoolCondition));
    assert!(has_error("fn f() { for (; 1; ) { break; } }", SemanticErrorKind::NonBoolCondition));
    assert!(has_error("fn f() { break; }", SemanticErrorKind::BreakOutsideLoop));
    assert!(has_error("fn f() { continue; }", SemanticErrorKind::ContinueOutsideLoop));
    assert!(has_error(
        "fn f() { loop { continuing { break; } } }",
        SemanticErrorKind::InvalidBreak
    ));
    assert!(has_error(
        "fn f() { loop { continuing { continue; } } }",
        SemanticErrorKind::InvalidContinue
    ));
    assert!(has_error(
        "fn f() { loop { continuing { if (true) { break; } } } }",
        SemanticErrorKind::InvalidBreak
    ));
    assert!(has_error(
        "fn f() { loop { continuing { break if 1; } } }",
        SemanticErrorKind::NonBoolCondition
    ));
    // A break in a loop nested inside a continuing block is valid.
    check_ok("fn f() { loop { continuing { loop { break; } break if true; } } }");
}

#[test]
fn switch_valid_forms_and_nested_switch() {
    check_ok(
        r#"
        const K: i32 = 2;

        fn choose(x: i32) -> i32 {
            switch x {
                case 0: { return 10; }
                case 1, K: { return 20; }
                case 3, default: { return -1; }
            }
        }
        fn choose_u(x: u32) -> u32 {
            switch x {
                case 0u: { return 1u; }
                case 1u, 2u: { return 2u; }
                default: { return 3u; }
            }
        }
        fn nested(x: i32, y: u32) {
            var acc: i32 = 0;
            switch x {
                case 0: {
                    switch y {
                        case 0u: { acc = 1; break; }
                        default: { acc = 2; break; }
                    }
                    acc += 1;
                }
                case 1, 2: { acc = 3; }
                default: {
                    switch acc { default: { break; } }
                }
            }
        }
        "#,
    );

    // Optional colons, trailing commas and `default` among case selectors.
    check_ok("fn f(x: i32) { switch x { case 0 { } case 1, 2, { } default { } } }");
    check_ok("fn f(x: i32) { switch x { default: { } case 0: { } } }");
    check_ok("fn f(x: i32) { switch x { case 0, 1: { break; } default: { break; } } }");
    check_ok("fn f(x: i32) { switch x { case default: { } } }");
    check_ok("fn f(x: i32) { switch x { case 1, default: { } } }");

    // Abstract selectors concretize to the common concrete integer type, and
    // to i32 when every selector is abstract.
    check_ok("fn f() { switch 1 { case 1: { } default: { } } }");
    check_ok("fn f() { switch 1 { case 1i: { } default: { } } }");
    check_ok("fn f() { switch 1 { case 1u: { } default: { } } }");
    check_ok("fn f() { switch 1u { case 1: { } default: { } } }");
    check_ok("fn f() { switch 1u { case 1u: { } default: { } } }");

    // Const case selectors: module/local consts, arithmetic and negative
    // values.
    check_ok("const K: i32 = 2; fn f(x: i32) { switch x { case K: { } default: { } } }");
    check_ok("const K: u32 = 2u; fn f(x: u32) { switch x { case K: { } default: { } } }");
    check_ok("fn f(x: i32) { const K: i32 = 2; switch x { case K: { } default: { } } }");
    check_ok("fn f(x: i32) { switch x { case 1 + 2: { } case -1: { } default: { } } }");

    // Clause bodies are separate compound-statement scopes, so shadowing
    // across clauses is allowed.
    check_ok(
        "fn f(x: i32) { switch x { case 0: { let y = 1; } case 1: { let y = 2; } default: { let y = 3; } } }",
    );
    assert!(has_error(
        "fn f(x: i32) { switch x { case 0: { let y = 1; } default: { let z = y; } } }",
        SemanticErrorKind::UnknownIdentifier
    ));
    assert!(has_error(
        "fn f(x: i32) { switch x { case 0: { let y: i32 = true; } default: { } } }",
        SemanticErrorKind::TypeMismatch
    ));
}

#[test]
fn switch_errors_selector_case_and_default_rules() {
    // The selector must be an integer scalar.
    assert!(has_error(
        "fn f(x: f32) { switch x { default: { } } }",
        SemanticErrorKind::InvalidSwitchSelector
    ));
    assert!(has_error(
        "fn f(x: bool) { switch x { default: { } } }",
        SemanticErrorKind::InvalidSwitchSelector
    ));
    assert!(has_error(
        "fn f(x: vec2<i32>) { switch x { default: { } } }",
        SemanticErrorKind::InvalidSwitchSelector
    ));

    // Exactly one default clause is required.
    assert!(has_error(
        "fn f(x: i32) { switch x { case 0: { } } }",
        SemanticErrorKind::MissingSwitchDefault
    ));
    assert!(has_error(
        "fn f(x: i32) { switch x { case 0: { } default: { } default: { } } }",
        SemanticErrorKind::DuplicateSwitchDefault
    ));
    assert!(has_error(
        "fn f(x: i32) { switch x { case default, default: { } } }",
        SemanticErrorKind::DuplicateSwitchDefault
    ));
    assert!(has_error(
        "fn f(x: i32) { switch x { case 1, default: { } case 2, default: { } } }",
        SemanticErrorKind::DuplicateSwitchDefault
    ));

    // Case values must be unique across the whole switch.
    assert!(has_error(
        "fn f(x: i32) { switch x { case 0: { } case 0: { } default: { } } }",
        SemanticErrorKind::DuplicateSwitchCase
    ));
    assert!(has_error(
        "fn f(x: i32) { switch x { case 0, 1 + 1: { } case 2: { } default: { } } }",
        SemanticErrorKind::DuplicateSwitchCase
    ));
    assert!(has_error(
        "const A: i32 = 1; const B: i32 = 1; fn f(x: i32) { switch x { case A, B: { } default: { } } }",
        SemanticErrorKind::DuplicateSwitchCase
    ));
    assert!(has_error(
        "fn f() { switch 1 { case 1: { } case 1u: { } default: { } } }",
        SemanticErrorKind::DuplicateSwitchCase
    ));

    // Concrete selector/case types must match; abstract case selectors
    // convert to the selector's concrete type.
    assert!(has_error(
        "fn f(x: i32) { switch x { case 1u: { } default: { } } }",
        SemanticErrorKind::InvalidSwitchCase
    ));
    assert!(has_error(
        "fn f(x: u32) { switch x { case 1i: { } default: { } } }",
        SemanticErrorKind::InvalidSwitchCase
    ));
    assert!(has_error(
        "fn f(x: i32) { switch x { case 1.0: { } default: { } } }",
        SemanticErrorKind::InvalidSwitchCase
    ));
    assert!(has_error(
        "fn f(x: i32) { switch x { case true: { } default: { } } }",
        SemanticErrorKind::InvalidSwitchCase
    ));

    // Case selectors are const-expressions and must evaluate within range.
    assert!(has_error(
        "fn f(x: i32) { let y = 1; switch x { case y: { } default: { } } }",
        SemanticErrorKind::NonConstExpression
    ));
    assert!(has_error(
        "var<private> G: i32 = 1; fn f(x: i32) { switch x { case G: { } default: { } } }",
        SemanticErrorKind::NonConstExpression
    ));
    assert!(has_error(
        "fn g() -> i32 { return 1; } fn f(x: i32) { switch x { case g(): { } default: { } } }",
        SemanticErrorKind::NonConstExpression
    ));
    assert!(has_error(
        "fn f(x: i32) { switch x { case 1 / 0: { } default: { } } }",
        SemanticErrorKind::InvalidConstantExpression
    ));
    assert!(has_error(
        "fn f(x: u32) { switch x { case -1: { } default: { } } }",
        SemanticErrorKind::LiteralOutOfRange
    ));
    assert!(has_error(
        "fn f(x: i32) { switch x { case 2147483648: { } default: { } } }",
        SemanticErrorKind::LiteralOutOfRange
    ));
    // An abstract selector is concretized to the common type; that
    // conversion must also be representable.
    assert!(has_error(
        "fn f() { switch -1 { case 1u: { } default: { } } }",
        SemanticErrorKind::LiteralOutOfRange
    ));
    assert!(has_error(
        "fn f() { switch 2147483648 { case 1: { } default: { } } }",
        SemanticErrorKind::LiteralOutOfRange
    ));
    assert!(has_error(
        "override N: i32; fn f(x: i32) { switch x { case N: { } default: { } } }",
        SemanticErrorKind::InvalidSwitchCase
    ));
}

#[test]
fn switch_control_flow_break_continue_return_discard() {
    // `break` targets the switch itself.
    check_ok("fn f(x: i32) { switch x { case 0: { break; } default: { break; } } }");
    check_ok("fn f(x: i32) { loop { switch x { case 0: { break; } default: { break; } } break; } }");
    // A switch inside a loop body can `continue` the enclosing loop.
    check_ok("fn f(x: i32) { for (;;) { switch x { case 0: { continue; } default: { break; } } } }");
    // A switch inside a `continuing` block may `break` out of the switch
    // (that does not exit the loop's continuing construct), but not
    // `continue` the loop.
    check_ok(
        "fn f(x: i32) { loop { continuing { switch x { case 0: { break; } default: { break; } } break if true; } } }",
    );
    assert!(has_error(
        "fn f(x: i32) { switch x { case 0: { continue; } default: { } } }",
        SemanticErrorKind::ContinueOutsideLoop
    ));
    assert!(has_error(
        "fn f(x: i32) { loop { continuing { switch x { case 0: { continue; } default: { } } } } }",
        SemanticErrorKind::InvalidContinue
    ));
    // A direct `break` in a continuing block is still invalid.
    assert!(has_error(
        "fn f(x: i32) { loop { continuing { break; } } }",
        SemanticErrorKind::InvalidBreak
    ));
    // `return` is allowed in a switch clause (except in continuing).
    check_ok("fn f(x: i32) -> i32 { switch x { case 0: { return 1; } default: { return 2; } } }");
    check_ok(
        "fn f(x: i32) -> i32 { switch x { default: { switch 1 { default: { return 1; } } } } }",
    );
    assert!(has_error(
        "fn f(x: i32) -> i32 { switch x { case 0: { return 1; } default: { } } }",
        SemanticErrorKind::MissingReturn
    ));
    assert!(has_error(
        "fn f(x: i32) { loop { continuing { switch x { case 0: { return; } default: { } } } } }",
        SemanticErrorKind::ReturnInContinuing
    ));
    // `discard` in a switch is only allowed when fragment-reachable.
    check_ok(
        "@fragment fn fs() -> @location(0) vec4<f32> { switch 0 { default: { discard; } } return vec4<f32>(0.0); }",
    );
    assert!(has_error(
        "@compute @workgroup_size(1) fn cs() { switch 0 { default: { discard; } } }",
        SemanticErrorKind::DiscardOutsideFragment
    ));
}

#[test]
fn return_statement_and_missing_return_analysis() {
    check_ok("fn f() -> i32 { return 1; }");
    check_ok("fn f() -> f32 { return 1; }");
    check_ok("fn f() -> i32 { if (true) { return 1; } else { return 2; } }");
    check_ok("fn f() -> i32 { loop { return 1; } }");
    check_ok("fn f() -> i32 { { return 1; } }");
    check_ok("fn f() { return; }");
    check_ok("fn f() { if (true) { return; } }");
    check_ok("fn f() -> i32 { let x = 1; return x; }");

    assert!(has_error("fn f() -> i32 { }", SemanticErrorKind::MissingReturn));
    assert!(has_error("fn f() -> i32 { if (true) { return 1; } }", SemanticErrorKind::MissingReturn));
    assert!(has_error("fn f() -> i32 { while (true) { return 1; } }", SemanticErrorKind::MissingReturn));
    assert!(has_error("fn f() -> i32 { loop { break; } }", SemanticErrorKind::MissingReturn));
    assert!(has_error("fn f() -> i32 { loop { if (true) { break; } return 1; } }", SemanticErrorKind::MissingReturn));
    assert!(has_error("fn f() { return 1; }", SemanticErrorKind::UnexpectedReturnValue));
    assert!(has_error("fn f() -> i32 { return; }", SemanticErrorKind::MissingReturnValue));
    assert!(has_error("fn f() -> i32 { return 1.0; }", SemanticErrorKind::ReturnTypeMismatch));
    assert!(has_error("fn f() -> i32 { return true; }", SemanticErrorKind::ReturnTypeMismatch));
    assert!(has_error("fn f() -> i32 { return 1u; }", SemanticErrorKind::ReturnTypeMismatch));

    // Returning from inside a continuing block is invalid.
    assert!(has_error(
        "fn f() { loop { continuing { return; } } }",
        SemanticErrorKind::ReturnInContinuing
    ));
    assert!(has_error(
        "fn f() { loop { continuing { loop { return; } } } }",
        SemanticErrorKind::ReturnInContinuing
    ));
}

#[test]
fn const_assert_checks() {
    check_ok("const_assert 1 + 1 == 2;");
    check_ok("const_assert true;");
    check_ok("const N: u32 = 4u; const_assert N > 0u;");
    check_ok("fn f() { const_assert 2u * 2u == 4u; }");
    check_ok("fn f() { const_assert true; }");

    let failed = expect_only_error("const_assert 1 == 2;", SemanticErrorKind::ConstAssertFailed);
    assert!(failed.message.contains("false"));
    assert!(has_error("fn f() { const_assert 2u > 3u; }", SemanticErrorKind::ConstAssertFailed));
    assert!(has_error("const_assert 1;", SemanticErrorKind::NonBoolCondition));
    assert!(has_error("fn f() { const_assert 1u; }", SemanticErrorKind::NonBoolCondition));
    assert!(has_error(
        "fn f() { var x = 1; const_assert x == 1; }",
        SemanticErrorKind::NonConstExpression
    ));
    assert!(has_error(
        "fn f() { let x = 1; const_assert x == 1; }",
        SemanticErrorKind::NonConstExpression
    ));
    // A constant that divides by zero is rejected even inside const_assert.
    assert!(has_error(
        "const_assert 1 / 0 == 0;",
        SemanticErrorKind::InvalidConstantExpression
    ));
}

#[test]
fn discard_is_restricted_to_fragment_reachable_functions() {
    let fragment = r#"
        fn shade(alpha: f32) {
            if (alpha < 0.1) { discard; }
        }
        @fragment fn fs() -> @location(0) vec4<f32> {
            shade(1.0);
            return vec4<f32>(1.0);
        }
        "#;
    check_ok(fragment);

    // A helper reachable from a compute entry point cannot discard.
    let compute = r#"
        fn helper() { discard; }
        @compute @workgroup_size(1) fn cs() { helper(); }
        "#;
    assert!(has_error(compute, SemanticErrorKind::DiscardOutsideFragment));

    // Directly in a vertex entry point.
    let vertex = r#"
        @vertex fn vs() -> @builtin(position) vec4<f32> {
            discard;
            return vec4<f32>(0.0);
        }
        "#;
    assert!(has_error(vertex, SemanticErrorKind::DiscardOutsideFragment));

    // A shared helper reachable from both fragment and compute is invalid.
    let shared = r#"
        fn helper() { discard; }
        @fragment fn fs() -> @location(0) vec4<f32> { helper(); return vec4<f32>(1.0); }
        @compute @workgroup_size(1) fn cs() { helper(); }
        "#;
    assert!(has_error(shared, SemanticErrorKind::DiscardOutsideFragment));

    // Unreachable helpers with discard are not flagged.
    check_ok("fn unused() { discard; } @compute @workgroup_size(1) fn cs() { }");
}


// ---------------------------------------------------------------------------
// Module-scope variables and address spaces
// ---------------------------------------------------------------------------

#[test]
fn global_address_space_rules() {
    let valid = r#"
        struct U { a: f32, b: vec4<f32> }
        @group(0) @binding(0) var<uniform> u: U;
        @group(0) @binding(1) var<storage> ro: array<f32>;
        @group(0) @binding(2) var<storage, read_write> rw: array<f32>;
        var<private> p: i32;
        var<private> q: i32 = 3;
        var<workgroup> wg: array<vec4<f32>, 4>;
        "#;
    let program = check_ok(valid);
    let u = program.global_by_name("u").unwrap();
    assert_eq!(u.address_space, AddressSpace::Uniform);
    assert_eq!(u.access_mode, AccessMode::Read);
    assert_eq!(u.ty, Type::Struct(0));
    let ro = program.global_by_name("ro").unwrap();
    assert_eq!(ro.address_space, AddressSpace::Storage);
    assert_eq!(ro.access_mode, AccessMode::Read);
    let rw = program.global_by_name("rw").unwrap();
    assert_eq!(rw.access_mode, AccessMode::ReadWrite);
    let p = program.global_by_name("p").unwrap();
    assert_eq!(p.address_space, AddressSpace::Private);
    assert_eq!(p.access_mode, AccessMode::ReadWrite);
    let q = program.global_by_name("q").unwrap();
    assert_eq!(q.has_initializer, true);
    let wg = program.global_by_name("wg").unwrap();
    assert_eq!(wg.address_space, AddressSpace::Workgroup);

    // Module-scope var without an address space must be a handle variable.
    let error = expect_only_error("var x: i32;", SemanticErrorKind::InvalidAddressSpace);
    assert!(error.message.contains("address space"));
    assert!(has_error("var x: i32 = 1;", SemanticErrorKind::InvalidAddressSpace));

    assert!(has_error("var<function> x: i32;", SemanticErrorKind::InvalidAddressSpace));
    assert!(has_error("var<handle> x: i32;", SemanticErrorKind::InvalidAddressSpace));
    assert!(has_error("var<banana> x: i32;", SemanticErrorKind::InvalidAddressSpace));
    assert!(has_error(
        "var<private, read_write> x: i32;",
        SemanticErrorKind::InvalidAccessMode
    ));
    assert!(has_error(
        "var<workgroup, read_write> x: i32;",
        SemanticErrorKind::InvalidAccessMode
    ));
    assert!(has_error(
        "var<storage, write> x: i32;",
        SemanticErrorKind::InvalidAccessMode
    ));
}

#[test]
fn global_store_type_constraints_per_address_space() {
    // uniform: host-shareable, constructible, no atomics, no runtime arrays, no bool.
    assert!(has_error("var<uniform> u: bool;", SemanticErrorKind::NotHostShareable));
    assert!(has_error(
        "var<uniform> u: array<bool, 4>;",
        SemanticErrorKind::NotHostShareable
    ));
    assert!(has_error(
        "var<uniform> u: atomic<u32>;",
        SemanticErrorKind::NotConstructible
    ));
    assert!(has_error(
        "var<uniform> u: array<f32>;",
        SemanticErrorKind::NotConstructible
    ));
    assert!(has_error(
        "struct S { x: bool } var<uniform> u: S;",
        SemanticErrorKind::NotHostShareable
    ));

    // storage: host-shareable (no bool), atomics only in read_write, runtime arrays OK.
    assert!(has_error("var<storage> s: bool;", SemanticErrorKind::NotHostShareable));
    assert!(has_error(
        "var<storage> s: atomic<u32>;",
        SemanticErrorKind::InvalidAddressSpaceUse
    ));
    check_ok("var<storage, read_write> s: atomic<u32>;");
    check_ok("var<storage> s: array<f32>;");
    check_ok("struct S { data: array<f32> } var<storage> s: S;");

    // private: concrete constructible (no atomics/runtime arrays/pointers).
    check_ok("var<private> p: bool;");
    assert!(has_error("var<private> p: atomic<u32>;", SemanticErrorKind::NotConstructible));
    assert!(has_error("var<private> p: array<f32>;", SemanticErrorKind::NotConstructible));
    assert!(has_error(
        "var<private> p: ptr<function, i32>;",
        SemanticErrorKind::NotConstructible
    ));

    // workgroup: concrete plain fixed-footprint type; atomics and override arrays OK.
    check_ok("var<workgroup> w: atomic<u32>;");
    check_ok("override N: u32; var<workgroup> w: array<f32, N>;");
    assert!(has_error("var<workgroup> w: array<f32>;", SemanticErrorKind::InvalidAddressSpaceUse));
    assert!(has_error(
        "var<workgroup> w: ptr<function, i32>;",
        SemanticErrorKind::InvalidAddressSpaceUse
    ));
}

#[test]
fn global_initializers_and_handles() {
    check_ok("const C: i32 = 1; var<private> a: i32 = C; var<private> b: f32 = 2;");
    check_ok("var<private> a: i32 = 1; var<private> b: i32;");

    assert!(has_error(
        "var<private> a: i32 = 1; var<private> b: i32 = a;",
        SemanticErrorKind::NonConstExpression
    ));
    assert!(has_error(
        "fn g() -> i32 { return 1; } var<private> a: i32 = g();",
        SemanticErrorKind::NonConstExpression
    ));
    assert!(has_error(
        "@group(0) @binding(0) var<storage> data: i32 = 1;",
        SemanticErrorKind::InvalidAddressSpaceUse
    ));
    assert!(has_error(
        "@group(0) @binding(0) var<uniform> data: i32 = 1;",
        SemanticErrorKind::InvalidAddressSpaceUse
    ));
    assert!(has_error(
        "var<workgroup> w: i32 = 1;",
        SemanticErrorKind::InvalidAddressSpaceUse
    ));

    // Handle variables: implicit handle address space, no initializer, no access mode.
    assert!(has_error(
        "var<private> t: texture_2d<f32>;",
        SemanticErrorKind::InvalidAddressSpace
    ));
    assert!(has_error(
        "var<handle> t: texture_2d<f32>;",
        SemanticErrorKind::InvalidAddressSpace
    ));
    assert!(has_error(
        "var t: texture_2d<f32> = texture_2d<f32>();",
        SemanticErrorKind::InvalidAddressSpaceUse
    ));
    assert!(has_error(
        "var<storage> t: texture_2d<f32>;",
        SemanticErrorKind::InvalidAddressSpace
    ));
    assert!(has_error(
        "var<private> s: sampler;",
        SemanticErrorKind::InvalidAddressSpace
    ));
    check_ok("var t: texture_2d<f32>; var s: sampler; var c: sampler_comparison; var e: texture_external;");
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

#[test]
fn entry_point_workgroup_size_checks() {
    check_ok("@compute @workgroup_size(1) fn main() {}");
    check_ok("@compute @workgroup_size(8, 4, 2) fn main() {}");
    let program = check_ok("@compute @workgroup_size(8, 4) fn main() {}");
    assert_eq!(program.functions[0].workgroup_size, Some([8, 4, 1]));
    assert_eq!(program.entry_points[0].workgroup_size, Some([8, 4, 1]));

    let program = check_ok("const W: u32 = 16u; override H: u32 = 2u; @compute @workgroup_size(W * 2u, H) fn main() {}");
    assert_eq!(program.functions[0].workgroup_size, Some([32, 2, 1]));

    // An override without a default is a valid pipeline-overridable size.
    let program = check_ok("override X: u32; @compute @workgroup_size(X, 1, 1) fn main() {}");
    assert_eq!(program.functions[0].workgroup_size, None);
    assert!(program.functions[0].has_workgroup_size_attr);

    expect_only_error("@compute fn main() {}", SemanticErrorKind::MissingWorkgroupSize);
    assert!(has_error(
        "@compute @workgroup_size(0) fn main() {}",
        SemanticErrorKind::InvalidWorkgroupSize
    ));
    assert!(has_error(
        "@compute @workgroup_size(8, 0) fn main() {}",
        SemanticErrorKind::InvalidWorkgroupSize
    ));
    assert!(has_error(
        "@compute @workgroup_size(1.5) fn main() {}",
        SemanticErrorKind::InvalidWorkgroupSize
    ));
    assert!(has_error(
        "@compute @workgroup_size(true) fn main() {}",
        SemanticErrorKind::InvalidWorkgroupSize
    ));
    assert!(has_error(
        "@compute @workgroup_size(65536, 65536, 65536) fn main() {}",
        SemanticErrorKind::InvalidWorkgroupSize
    ));
    assert!(has_error(
        "@compute @workgroup_size(1, 2, 3, 4) fn main() {}",
        SemanticErrorKind::InvalidWorkgroupSize
    ));
    assert!(has_error(
        "@vertex @workgroup_size(1) fn main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
        SemanticErrorKind::InvalidAttribute
    ));
    assert!(has_error(
        "fn helper() {} @workgroup_size(1) fn main() {}",
        SemanticErrorKind::InvalidAttribute
    ));
}

#[test]
fn vertex_entry_point_position_output_checks() {
    check_ok(
        r#"
        struct Out {
            @builtin(position) clip: vec4<f32>,
            @location(0) uv: vec2<f32>,
        }
        @vertex fn vs(@location(0) pos: vec3<f32>) -> Out {
            var o: Out;
            o.clip = vec4<f32>(pos, 1.0);
            o.uv = vec2<f32>(0.0);
            return o;
        }
        "#,
    );
    check_ok(
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    );

    expect_only_error(
        "@vertex fn vs() -> vec4<f32> { return vec4<f32>(0.0); }",
        SemanticErrorKind::MissingVertexPosition,
    );
    assert!(has_error(
        "struct Out { @location(0) uv: vec2<f32> } @vertex fn vs() -> Out { return Out(); }",
        SemanticErrorKind::MissingVertexPosition
    ));
    assert!(has_error(
        "@vertex fn vs() { }",
        SemanticErrorKind::MissingVertexPosition
    ));
    assert!(has_error(
        "@vertex fn vs() -> @builtin(position) vec3<f32> { return vec3<f32>(0.0); }",
        SemanticErrorKind::InvalidEntryPointResult
    ));
    assert!(has_error(
        "struct Out { @builtin(position) clip: vec3<f32> } @vertex fn vs() -> Out { return Out(); }",
        SemanticErrorKind::InvalidEntryPointResult
    ));
}

#[test]
fn fragment_and_compute_entry_point_result_checks() {
    check_ok("@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }");
    check_ok("@fragment fn fs() -> vec4<f32> { return vec4<f32>(1.0); }");
    check_ok("struct Out { @location(0) color: vec4<f32>, @builtin(frag_depth) depth: f32 } @fragment fn fs() -> Out { return Out(); }");
    check_ok("@fragment fn fs() {}");
    check_ok("@fragment fn fs() -> @builtin(frag_depth) f32 { return 1.0; }");

    assert!(has_error(
        "@fragment fn fs() -> f32 { return 1.0; }",
        SemanticErrorKind::InvalidEntryPointResult
    ));
    assert!(has_error(
        "@fragment fn fs() -> @location(0) f32 { return 1.0; }",
        SemanticErrorKind::InvalidEntryPointResult
    ));
    assert!(has_error(
        "@compute @workgroup_size(1) fn cs() -> i32 { return 1; }",
        SemanticErrorKind::InvalidEntryPointResult
    ));
    check_ok("@compute @workgroup_size(1) fn cs() { return; }");

    // Compute entry point parameters must be builtin inputs.
    check_ok("@compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {}");
    assert!(has_error(
        "@compute @workgroup_size(1) fn cs(@location(0) x: u32) {}",
        SemanticErrorKind::InvalidEntryPointParameter
    ));
    assert!(has_error(
        "@compute @workgroup_size(1) fn cs(x: u32) {}",
        SemanticErrorKind::InvalidEntryPointParameter
    ));
    assert!(has_error(
        "struct In { x: u32 } @compute @workgroup_size(1) fn cs(i: In) {}",
        SemanticErrorKind::InvalidEntryPointParameter
    ));
    check_ok(
        "struct In { @builtin(local_invocation_index) i: u32 } @compute @workgroup_size(1) fn cs(i: In) {}",
    );

    // Vertex/fragment inputs need IO attributes (directly or on struct members).
    assert!(has_error(
        "@vertex fn vs(x: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
        SemanticErrorKind::InvalidEntryPointParameter
    ));
    assert!(has_error(
        "struct In { x: u32 } @fragment fn fs(i: In) -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
        SemanticErrorKind::InvalidEntryPointParameter
    ));
    check_ok(
        "struct In { @location(0) x: u32 } @fragment fn fs(i: In) -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
    );
}

#[test]
fn stage_attributes_and_entry_point_information() {
    // More than one stage attribute is invalid.
    let multi = "@vertex @fragment fn f() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }";
    assert!(has_error(multi, SemanticErrorKind::MultipleStageAttributes));

    let source = r#"
        @vertex fn vs(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
            return vec4<f32>(pos, 1.0);
        }
        @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
        @compute @workgroup_size(8, 4) fn cs() {}
        fn helper(x: i32) -> i32 { return x; }
        "#;
    let program = check_ok(source);
    assert_eq!(program.entry_points.len(), 3);
    assert_eq!(program.functions.len(), 4);
    let vs = program.entry_point_by_name("vs").unwrap();
    assert_eq!(vs.stage, ShaderStage::Vertex);
    assert_eq!(vs.function_index, 0);
    assert_eq!(program.functions[vs.function_index].name, "vs");
    let fs = program.entry_point_by_name("fs").unwrap();
    assert_eq!(fs.stage, ShaderStage::Fragment);
    assert_eq!(fs.workgroup_size, None);
    let cs = program.entry_point_by_name("cs").unwrap();
    assert_eq!(cs.stage, ShaderStage::Compute);
    assert_eq!(cs.workgroup_size, Some([8, 4, 1]));
    assert!(program.entry_point_by_name("helper").is_none());

    let helper = program.function_by_name("helper").unwrap();
    assert_eq!(helper.stage, None);
    assert_eq!(helper.params.len(), 1);
    assert_eq!(helper.result, Some(Type::Scalar(ScalarType::I32)));
    assert!(program.entry_point_by_name("missing").is_none());
    assert!(program.function_by_name("missing").is_none());
}

// ---------------------------------------------------------------------------
// Diagnostics, determinism and program info
// ---------------------------------------------------------------------------

#[test]
fn errors_have_spans_messages_and_are_sorted_by_span() {
    let source = r#"fn bad() {
    let a: i32 = 1.0;
    let b: u32 = 2u + 1i;
    let c = missing;
}"#;
    let errors = check_errors(source);
    assert_eq!(errors.len(), 3, "{}", render_errors(source, &errors));
    assert_eq!(errors[0].kind, SemanticErrorKind::TypeMismatch);
    assert_eq!(errors[0].span.text(source), "1.0");
    assert_eq!(errors[1].kind, SemanticErrorKind::InvalidOperand);
    assert_eq!(errors[1].span.text(source), "2u + 1i");
    assert_eq!(errors[2].kind, SemanticErrorKind::UnknownIdentifier);
    assert_eq!(errors[2].span.text(source), "missing");
    let mut i: usize = 1;
    while i < errors.len() {
        assert!(errors[i - 1].span.start <= errors[i].span.start);
        i += 1;
    }
    let mut j: usize = 0;
    while j < errors.len() {
        assert!(!errors[j].message.is_empty());
        assert_eq!(errors[j].message(), errors[j].message.as_str());
        assert_eq!(errors[j].text(source), errors[j].span.text(source));
        let position = errors[j].position(source);
        assert!(position.line >= 2 && position.line <= 4);
        assert!(position.column >= 1);
        j += 1;
    }
    let position = errors[0].position(source);
    assert_eq!(position.line, 2);
    assert_eq!(position.column, 18);
}

#[test]
fn error_construction_and_error_cap() {
    let span = wgpu_rattle::wgsl_lexer::Span::new(2, 5);
    let error = SemanticError::new(SemanticErrorKind::InvalidType, "bad type", span);
    assert_eq!(error.kind, SemanticErrorKind::InvalidType);
    assert_eq!(error.message(), "bad type");
    assert_eq!(error.span, span);

    // More than MAX_ERRORS errors are collected up to the cap.
    let mut source = String::from("fn many() {\n");
    let mut i: usize = 0;
    while i < MAX_ERRORS + 25 {
        source.push_str("    let x");
        source.push_str(&i.to_string());
        source.push_str(": i32 = 1.0;\n");
        i += 1;
    }
    source.push_str("}\n");
    let errors = check_errors(source.as_str());
    assert_eq!(errors.len(), MAX_ERRORS);
    assert!(errors[0].kind == SemanticErrorKind::TypeMismatch);
    let last = &errors[errors.len() - 1];
    assert!(last.span.start <= source.len());
}

#[test]
fn checking_is_deterministic_and_check_module_matches_method() {
    let module = parse(VERTEX_FRAGMENT_SHADER);
    let first = SemanticProgram::check(&module).expect("first check");
    let second = SemanticProgram::check(&module).expect("second check");
    assert_eq!(first, second);
    let free = check_module(&module).expect("free check");
    assert_eq!(first, free);

    let bad = "fn f() -> i32 { return 1.0; } fn g() { missing(); }";
    let module = parse(bad);
    let a = check_module(&module).expect_err("should fail");
    let b = SemanticProgram::check(&module).expect_err("should fail");
    assert_eq!(a, b);
}

#[test]
fn program_lookups_aliases_consts_overrides_and_type_names() {
    let program = check_ok(
        r#"
        alias F = f32;
        alias SA = S;
        struct S { x: i32, y: vec2<f32> }
        const A = 4;
        const B: i32 = 5;
        const BIG = 2147483648;
        override WIDTH: u32 = 16u;
        override HEIGHT: u32;
        var<private> s: S;
        "#,
    );
    assert_eq!(program.struct_by_name("S").unwrap().name, "S");
    assert_eq!(program.alias_by_name("F").unwrap().ty, Type::Scalar(ScalarType::F32));
    assert_eq!(program.alias_by_name("SA").unwrap().ty, Type::Struct(0));
    assert!(program.struct_by_name("missing").is_none());
    assert!(program.alias_by_name("missing").is_none());
    assert!(program.const_by_name("missing").is_none());
    assert!(program.override_by_name("missing").is_none());
    assert!(program.global_by_name("missing").is_none());

    let a = program.const_by_name("A").unwrap();
    assert_eq!(a.ty, Type::Scalar(ScalarType::AbstractInt));
    assert_eq!(a.value, Some(ConstValue::AbstractInt(4)));
    let b = program.const_by_name("B").unwrap();
    assert_eq!(b.ty, Type::Scalar(ScalarType::I32));
    assert_eq!(b.value, Some(ConstValue::I32(5)));
    let big = program.const_by_name("BIG").unwrap();
    assert_eq!(big.ty, Type::Scalar(ScalarType::AbstractInt));
    assert_eq!(big.value, Some(ConstValue::AbstractInt(2147483648)));

    let width = program.override_by_name("WIDTH").unwrap();
    assert_eq!(width.ty, Type::Scalar(ScalarType::U32));
    assert_eq!(width.default_value, Some(ConstValue::U32(16)));
    assert!(width.has_initializer);
    let height = program.override_by_name("HEIGHT").unwrap();
    assert_eq!(height.ty, Type::Scalar(ScalarType::U32));
    assert_eq!(height.default_value, None);
    assert!(!height.has_initializer);

    assert_eq!(program.type_name(&Type::Scalar(ScalarType::Bool)), "bool");
    assert_eq!(program.type_name(&vec_ty(3, ScalarType::U32)), "vec3<u32>");
    assert_eq!(
        program.type_name(&Type::Matrix { columns: 2, rows: 4, element: ScalarType::F16 }),
        "mat2x4<f16>"
    );
    assert_eq!(
        program.type_name(&Type::Array {
            element: Box::new(Type::Scalar(ScalarType::F32)),
            size: ArraySize::Fixed(4)
        }),
        "array<f32, 4>"
    );
    assert_eq!(
        program.type_name(&Type::Array {
            element: Box::new(Type::Scalar(ScalarType::F32)),
            size: ArraySize::Runtime
        }),
        "array<f32>"
    );
    assert_eq!(program.type_name(&Type::Struct(0)), "S");
    assert_eq!(
        program.type_name(&Type::Atomic(ScalarType::I32)),
        "atomic<i32>"
    );
    assert_eq!(
        program.type_name(&Type::Pointer {
            address_space: AddressSpace::Storage,
            target: Box::new(Type::Scalar(ScalarType::F32)),
            access: AccessMode::Read
        }),
        "ptr<storage, f32, read>"
    );
    assert_eq!(program.type_name(&Type::Void), "void");
    assert_eq!(program.type_name(&Type::Error), "<error>");
}

#[test]
fn const_value_helpers() {
    assert_eq!(ConstValue::AbstractInt(7).as_i64(), Some(7));
    assert_eq!(ConstValue::I32(-2).as_i64(), Some(-2));
    assert_eq!(ConstValue::U32(3).as_i64(), Some(3));
    assert_eq!(ConstValue::Bool(true).as_i64(), None);
    assert_eq!(ConstValue::AbstractFloat(1.5).as_i64(), None);
    assert_eq!(ConstValue::AbstractFloat(1.5).as_f64(), Some(1.5));
    assert_eq!(ConstValue::F32(2.0).as_f64(), Some(2.0));
    assert_eq!(ConstValue::Bool(true).as_bool(), Some(true));
    assert_eq!(ConstValue::U32(1).as_bool(), None);
    assert_eq!(ConstValue::Vector(vec![ConstValue::I32(1)]).as_i64(), None);
}

#[test]
fn const_and_override_initializer_value_evaluation() {
    let program = check_ok(
        r#"
        const A = 1 + 2 * 3;
        const B = 7 / 2;
        const C = -5;
        const D: f32 = 3;
        const E = 1.5 + 2;
        const F = true && false;
        const G = 1u << 3u;
        const H = vec3(1, 2, 3);
        const I = min(4u, 8u);
        const J = 1 == 1;
        const K = 1.0 / 2.0;
        "#,
    );
    assert_eq!(program.const_by_name("A").unwrap().value, Some(ConstValue::AbstractInt(7)));
    assert_eq!(program.const_by_name("B").unwrap().value, Some(ConstValue::AbstractInt(3)));
    assert_eq!(program.const_by_name("C").unwrap().value, Some(ConstValue::AbstractInt(-5)));
    assert_eq!(program.const_by_name("D").unwrap().value, Some(ConstValue::F32(3.0)));
    assert_eq!(program.const_by_name("E").unwrap().value, Some(ConstValue::AbstractFloat(3.5)));
    assert_eq!(program.const_by_name("F").unwrap().value, Some(ConstValue::Bool(false)));
    assert_eq!(program.const_by_name("G").unwrap().value, Some(ConstValue::U32(8)));
    assert_eq!(
        program.const_by_name("H").unwrap().value,
        Some(ConstValue::Vector(vec![
            ConstValue::AbstractInt(1),
            ConstValue::AbstractInt(2),
            ConstValue::AbstractInt(3)
        ]))
    );
    assert_eq!(program.const_by_name("I").unwrap().value, Some(ConstValue::U32(4)));
    assert_eq!(program.const_by_name("J").unwrap().value, Some(ConstValue::Bool(true)));
    assert_eq!(program.const_by_name("K").unwrap().value, Some(ConstValue::AbstractFloat(0.5)));

    assert!(has_error("const BAD = 1 / 0;", SemanticErrorKind::InvalidConstantExpression));
    assert!(has_error("const BAD = 1 % 0;", SemanticErrorKind::InvalidConstantExpression));
    assert!(has_error("const BAD = 1u << 32u;", SemanticErrorKind::InvalidConstantExpression));
    assert!(has_error("const BAD: u32 = 4294967296;", SemanticErrorKind::LiteralOutOfRange));
    assert!(has_error("const BAD: i32 = 1.0;", SemanticErrorKind::TypeMismatch));
}

#[test]
fn override_declaration_types_and_initializers() {
    check_ok("override A: f32 = 1.0; override B: u32; override C = 4u; override D = 1.5;");
    let program = check_ok(
        "override A: f32 = 1; override B = 4u; override C = 2 * 3; override D: u32;",
    );
    assert_eq!(program.override_by_name("A").unwrap().ty, Type::Scalar(ScalarType::F32));
    assert_eq!(program.override_by_name("A").unwrap().default_value, Some(ConstValue::F32(1.0)));
    assert_eq!(program.override_by_name("B").unwrap().ty, Type::Scalar(ScalarType::U32));
    assert_eq!(program.override_by_name("C").unwrap().ty, Type::Scalar(ScalarType::I32));
    assert_eq!(program.override_by_name("D").unwrap().default_value, None);

    assert!(has_error("override A: vec2<f32>;", SemanticErrorKind::InvalidType));
    assert!(has_error("override A = vec2(1.0, 2.0);", SemanticErrorKind::InvalidType));
    assert!(has_error("override A: f32 = true;", SemanticErrorKind::TypeMismatch));
    assert!(has_error("override A;", SemanticErrorKind::MissingInitializer));
    assert!(has_error("override A: u32 = 1.0;", SemanticErrorKind::TypeMismatch));
    check_ok("override A = 1; override B = A + 1; const_assert B == 2;");
}

// ---------------------------------------------------------------------------
// Built-in @must_use
// ---------------------------------------------------------------------------

#[test]
fn builtin_must_use_rejects_discarded_value_results() {
    // Side-effect-free value-returning math/logical/packing/derivative
    // builtins are declared @must_use by WGSL.
    let pure_cases = [
        "fn f() { sin(1.0); }",
        "fn f() { abs(-1.0); }",
        "fn f() { min(1.0, 2.0); }",
        "fn f() { length(vec2<f32>(1.0)); }",
        "fn f() { dot(vec2<f32>(1.0), vec2<f32>(2.0)); }",
        "fn f() { all(vec2<bool>(true)); }",
        "fn f() { select(1.0, 2.0, true); }",
        "fn f() { countOneBits(1u); }",
        "fn f() { reverseBits(1u); }",
        "fn f() { pack4x8unorm(vec4<f32>(0.0)); }",
        "fn f() { unpack4x8unorm(0u); }",
        "fn f() { dpdx(1.0); }",
        "fn f() { fwidth(vec2<f32>(1.0)); }",
        "fn f() { bitcast<u32>(1.0f); }",
    ];
    for source in pure_cases {
        let error = expect_only_error(source, SemanticErrorKind::MustUseResult);
        assert!(
            error.message.contains("@must_use") && error.message.contains("must be used"),
            "unexpected message for {source}: {}",
            error.message
        );
    }

    // Whole-vector results that are ignored: the sin(1.0) case from the audit.
    let error = expect_only_error("fn f() { sin(1.0); }", SemanticErrorKind::MustUseResult);
    assert_eq!(error.span.text("fn f() { sin(1.0); }"), "sin(1.0)");
    let error = expect_only_error("fn f() { abs(-1.0); }", SemanticErrorKind::MustUseResult);
    assert!(error.message.contains("builtin `abs`"));

    // Builtins returning a texture/dimension/array-length value are also
    // @must_use in the WGSL overload declarations.
    let array_len = "@group(0) @binding(0) var<storage, read> data: array<f32>; fn f() { arrayLength(&data); }";
    expect_only_error(array_len, SemanticErrorKind::MustUseResult);
    let workgroup_load = "var<workgroup> wg: array<u32, 2>; fn f() { workgroupUniformLoad(&wg); }";
    expect_only_error(workgroup_load, SemanticErrorKind::MustUseResult);
    let sample = "var tex: texture_2d<f32>; var samp: sampler; fn f() { textureSample(tex, samp, vec2<f32>(0.0)); }";
    expect_only_error(sample, SemanticErrorKind::MustUseResult);
    let dims = "var tex: texture_2d<f32>; fn f() { textureDimensions(tex); }";
    expect_only_error(dims, SemanticErrorKind::MustUseResult);
    let load = "var tex: texture_2d<u32>; fn f() { textureLoad(tex, vec2<i32>(0, 0), 0); }";
    expect_only_error(load, SemanticErrorKind::MustUseResult);

    // Value constructors (scalar, vector, matrix, array, structure and
    // type-alias constructors) are @must_use builtins as well.
    let constructor_cases = [
        "fn f() { f32(1.0); }",
        "fn f() { bool(1); }",
        "fn f() { vec3<f32>(1.0); }",
        "fn f() { vec2(1.0, 2.0); }",
        "fn f() { mat2x2<f32>(); }",
        "fn f() { array<i32, 2>(1, 2); }",
        "struct S { x: i32 } fn f() { S(1); }",
        "struct S { x: i32 } fn f() { S(); }",
        "struct S { x: i32 } alias T = S; fn f() { T(1); }",
        "alias V = vec2<f32>; fn f() { V(1.0); }",
    ];
    for source in constructor_cases {
        assert!(
            has_error(source, SemanticErrorKind::MustUseResult),
            "expected MustUseResult for {source}"
        );
    }
}

#[test]
fn builtin_must_use_allows_used_values_and_side_effecting_builtins() {
    // Phony assignment, let/var bindings, return values and arguments use
    // the result, so they are valid.
    check_ok("fn f() { _ = sin(1.0); }");
    check_ok("fn f() { let x = sin(1.0); }");
    check_ok("fn f() { var x: f32 = abs(-1.0); }");
    check_ok("fn f() -> f32 { return sin(1.0); }");
    check_ok("fn consume(x: f32) {} fn f() { consume(sin(1.0)); }");
    check_ok("fn f() { let x = abs(sin(1.0)); _ = x; }");
    check_ok("fn f() { _ = vec3<f32>(1.0); }");
    check_ok("fn f() { let v = vec3<f32>(1.0); _ = v; }");
    check_ok("fn f() -> vec3<f32> { return vec3<f32>(1.0); }");
    check_ok("struct S { x: i32 } fn f() { let s = S(1); _ = s; }");
    check_ok("alias V = vec2<f32>; fn f() { let v = V(1.0); _ = v; }");
    check_ok("fn f() { for (var i: i32 = 0; i < 2; i++) { let x = sin(0.0); _ = x; } }");

    // Atomic operations and void builtins are not @must_use.
    check_ok(
        r#"
        @group(0) @binding(0) var<storage, read_write> c: atomic<u32>;
        fn f() {
            atomicAdd(&c, 1u);
            atomicStore(&c, 2u);
            atomicLoad(&c);
            atomicExchange(&c, 3u);
            workgroupBarrier();
            storageBarrier();
            textureBarrier();
        }
        "#,
    );
    check_ok(
        r#"
        @group(0) @binding(0) var tex: texture_storage_2d<rgba8unorm, write>;
        fn f() { textureStore(tex, vec2<i32>(0), vec4<f32>(1.0)); }
        "#,
    );

    // A user-defined function without @must_use may still be called as a
    // statement, and shadowing a builtin name resolves to the user
    // function's own rule.
    check_ok("fn value() -> i32 { return 1; } fn f() { value(); }");
    check_ok("fn sin(x: f32) -> f32 { return x; } fn f() { sin(1.0); }");

    // A local shadowing a builtin is not callable (and is not reported as a
    // must-use builtin call).
    expect_only_error("fn f() { let sin = 1; sin(1.0); }", SemanticErrorKind::NotCallable);

    // `for` update clauses are call statements too.
    assert!(has_error(
        "fn f() { for (; true; sin(1.0)) { break; } }",
        SemanticErrorKind::MustUseResult
    ));
}

// ---------------------------------------------------------------------------
// Module directives and extension-gated builtins (v0.8.0)
// ---------------------------------------------------------------------------

#[test]
fn module_directives_expose_enabled_and_required_extensions() {
    let source = r#"
enable primitive_index, dual-source-blending;
requires packed_4x8_integer_dot_product, unrestricted-pointer-parameters;
diagnostic(off, derivative_uniformity);
@fragment fn fs(@builtin(primitive_index) p: u32) -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}
"#;
    let program = check_ok(source);
    assert_eq!(program.directives.len(), 5);
    assert_eq!(program.directives[0].name, "primitive_index");
    assert_eq!(program.directives[1].name, "dual-source-blending");
    assert_eq!(program.directives[2].name, "packed_4x8_integer_dot_product");
    assert_eq!(program.directives[3].name, "unrestricted-pointer-parameters");
    assert_eq!(program.directives[4].name, "derivative_uniformity");
    assert_eq!(
        program.enabled_extensions,
        vec![
            "primitive_index".to_string(),
            "dual_source_blending".to_string()
        ]
    );
    assert_eq!(
        program.required_extensions,
        vec![
            "packed_4x8_integer_dot_product".to_string(),
            "unrestricted_pointer_parameters".to_string()
        ]
    );
    assert!(program.is_extension_enabled("primitive_index"));
    assert!(program.is_extension_enabled("dual-source-blending"));
    assert!(program.is_extension_enabled("dual_source_blending"));
    assert!(!program.is_extension_enabled("subgroups"));
    assert!(program.is_extension_required("packed_4x8_integer_dot_product"));
    assert!(!program.is_extension_required("primitive_index"));
}

#[test]
fn directive_names_are_validated() {
    // Unknown extension names in either directive.
    let error = expect_only_error(
        "enable not_an_extension;\n@compute @workgroup_size(1) fn cs() {}",
        SemanticErrorKind::UnknownExtension,
    );
    assert_eq!(error.span.text("enable not_an_extension;\n@compute @workgroup_size(1) fn cs() {}"), "not_an_extension");
    let error = expect_only_error(
        "requires not_an_extension;\n@compute @workgroup_size(1) fn cs() {}",
        SemanticErrorKind::UnknownExtension,
    );
    assert!(error.message.contains("requires"));
    assert!(error.message.contains("not_an_extension"));

    // Duplicates, including through an alias spelling.
    let source = "enable f16;\nenable shader-f16;\n@compute @workgroup_size(1) fn cs() {}";
    let error = expect_only_error(source, SemanticErrorKind::DuplicateExtensionDirective);
    assert_eq!(error.span.text(source), "shader-f16");
    let source = "requires unrestricted_pointer_parameters;\nrequires unrestricted-pointer-parameters;\n@compute @workgroup_size(1) fn cs() {}";
    let error = expect_only_error(source, SemanticErrorKind::DuplicateExtensionDirective);
    assert!(error.message.contains("required"));
    let source = "enable f16, f16;\n@compute @workgroup_size(1) fn cs() {}";
    let error = expect_only_error(source, SemanticErrorKind::DuplicateExtensionDirective);
    assert_eq!(error.span.text(source), "f16");

    // Same extension enabled and required.
    let source = "enable f16;\nrequires shader-f16;\n@compute @workgroup_size(1) fn cs() {}";
    let error = expect_only_error(source, SemanticErrorKind::ConflictingExtensionDirectives);
    assert_eq!(error.span.text(source), "shader-f16");
    assert!(error.message.contains("both enabled and required"));
    let source = "requires f16;\nenable f16;\n@compute @workgroup_size(1) fn cs() {}";
    let error = expect_only_error(source, SemanticErrorKind::ConflictingExtensionDirectives);
    assert_eq!(error.span.text(source), "f16");

    // Diagnostic directives: unknown rule name and missing severity (the
    // latter can only be produced by a hand-built AST).
    let source = "diagnostic(off, bogus_rule);\n@compute @workgroup_size(1) fn cs() {}";
    let error = expect_only_error(source, SemanticErrorKind::InvalidDiagnosticDirective);
    assert_eq!(error.span.text(source), "bogus_rule");
    assert!(error.message.contains("derivative_uniformity"));
    check_ok("diagnostic(off, subgroup_uniformity);\n@compute @workgroup_size(1) fn cs() {}");
    check_ok("diagnostic(info, my_namespace.my_rule);\n@compute @workgroup_size(1) fn cs() {}");

    // Duplicate diagnostic directives are permitted and inert.
    let program = check_ok(
        "diagnostic(off, derivative_uniformity);\ndiagnostic(error, derivative_uniformity);\n@compute @workgroup_size(1) fn cs() {}",
    );
    assert_eq!(program.directives.len(), 2);
}

#[test]
fn extension_builtins_are_gated_in_semantics() {
    let cases: [(&str, &str); 8] = [
        ("primitive_index", "primitive_index"),
        ("clip_distances", "clip_distances"),
        ("global_invocation_index", "linear_indexing"),
        ("workgroup_index", "linear_indexing"),
        ("subgroup_invocation_id", "subgroups"),
        ("subgroup_size", "subgroups"),
        ("subgroup_id", "subgroups"),
        ("num_subgroups", "subgroups"),
    ];
    for (builtin, extension) in cases {
        let source = format!("@compute @workgroup_size(1) fn cs(@builtin({builtin}) x: u32) {{}}");
        let error = expect_only_error(source.as_str(), SemanticErrorKind::BuiltinRequiresExtension);
        assert_eq!(error.span.text(source.as_str()), format!("@builtin({builtin})"));
        assert!(error.message.contains(extension), "message: {}", error.message);

        let enabled = format!(
            "enable {extension};\n@compute @workgroup_size(1) fn cs(@builtin({builtin}) x: u32) {{}}"
        );
        let program = check_ok(enabled.as_str());
        assert!(program.is_extension_enabled(extension));
    }

    // Also gated inside structure declarations (even unused ones).
    let source = "struct S { @builtin(clip_distances) c: array<f32, 8> }";
    let error = expect_only_error(source, SemanticErrorKind::BuiltinRequiresExtension);
    assert_eq!(error.span.text(source), "@builtin(clip_distances)");
    check_ok("enable clip_distances;\nstruct S { @builtin(clip_distances) c: array<f32, 8> }");

    // Core builtins and other builtin function names are unaffected.
    check_ok(
        "@compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {}",
    );
}

#[test]
fn scalar_types_are_not_extension_gated() {
    // Deliberate omission: f16 / f64 / i64 / u64 are accepted without an
    // `enable` directive even though WGSL gates some scalar types on extensions.
    check_ok("fn f(x: f16, y: f64, a: i64, b: u64) {}");
    check_ok("var<private> x: f16; var<private> y: f64; var<private> a: i64; var<private> b: u64;");
}
