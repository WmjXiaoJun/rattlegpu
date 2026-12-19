//! Rule-by-rule, boundary and ordering tests for bind-group layout entry,
//! binding-count, binding-array and dynamic-offset validation.
//!
//! The expected behaviour mirrors the pinned upstream commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`:
//!
//! * `wgpu-core/src/device/resource.rs`:
//!   `create_bind_group_layout_impl` (the per-entry loop body) and
//!   `bgl::EntryMap::from_entries` (duplicate binding detection);
//! * `wgpu-core/src/binding_model.rs`: `BindGroup::validate_dynamic_bindings`
//!   and `buffer_binding_type_alignment`; `PerStageBindingTypeCounter`,
//!   `BindingTypeMaxCountValidator` (`add_binding`, `merge`, `validate`,
//!   `validate_binding_arrays`);
//! * `wgpu-types/src/binding.rs` and `wgpu-types/src/texture.rs` for the data
//!   model (including `AccelerationStructure { vertex_return }` and
//!   `ExternalTexture`).
//!
//! Only public crate APIs are used. The one oracle check at the end compares
//! the WebGPU `ShaderStages` word against the existing `wgpu-types` 31.0.1
//! dev-dependency; there is no `wgpu-core` dependency. Where an entry violates
//! several rules, each test asserts the error of the earliest check in upstream
//! order (documented in `src/bind_group.rs`).

use wgpu_rattle::bind_group::{
    validate_bind_group_layout, validate_bind_group_layout_entry,
    validate_bind_group_layout_with_options, validate_dynamic_bindings, BindError,
    BindGroupDynamicBindingData, BindGroupLayoutEntry, BindGroupLayoutEntryError,
    BindGroupLayoutValidationContext, BindGroupLayoutValidationOptions, BindingType,
    BindingTypeMaxCountError, BindingTypeMaxCountErrorKind, BindingTypeMaxCountValidator,
    BindingZone, CreateBindGroupLayoutError, DynamicOffset, PerStageBindingTypeCounter,
    SamplerBindingType, ShaderStages, StorageTextureAccess, TextureSampleType,
};
use wgpu_rattle::binding::BufferBindingType;
use wgpu_rattle::extent::TextureViewDimension;
use wgpu_rattle::flags::{
    DownlevelFlags, Features, TextureFormatFeatureFlags, TextureUsages,
};
use wgpu_rattle::format::{TextureFormat, TextureFormatFeatures};
use wgpu_rattle::limits::Limits;

// ---------------------------------------------------------------------------
// Context and entry helpers
// ---------------------------------------------------------------------------

fn full_format_features() -> TextureFormatFeatures {
    TextureFormatFeatures {
        allowed_usages: TextureUsages::all(),
        flags: TextureFormatFeatureFlags::KNOWN,
    }
}

/// Every feature layout validation can require. The non-layout-relevant bits
/// (`PARTIALLY_BOUND_BINDING_ARRAY`, the sampler features, ...) have no
/// effect here.
fn all_features() -> Features {
    Features::BUFFER_BINDING_ARRAY
        .union(Features::STORAGE_RESOURCE_BINDING_ARRAY)
        .union(Features::TEXTURE_BINDING_ARRAY)
        .union(Features::TEXTURE_ATOMIC)
        .union(Features::VERTEX_WRITABLE_STORAGE)
        .union(Features::EXPERIMENTAL_MESH_SHADER)
        .union(Features::EXTERNAL_TEXTURE)
        .union(Features::ACCELERATION_STRUCTURE_BINDING_ARRAY)
        .union(Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN)
        .union(Features::EXPERIMENTAL_RAY_TRACING_PIPELINES)
}

/// Both downlevel flags that layout entry validation can require.
fn all_downlevel() -> DownlevelFlags {
    DownlevelFlags::VERTEX_STORAGE.union(DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
}

/// Limits in which every binding count check succeeds.
///
/// Entry-level tests predate the whole-layout count pass. `make_ctx` raises
/// all count ceilings (but not `max_bindings_per_bind_group`) so an entry that
/// is valid per-entry is also valid as a one-entry layout and `check()` can
/// compare both entry points. Tests that exercise the count limits pass an
/// explicit `Limits` to `ctx_limits`/`ctx_with_limits` instead.
fn permissive_count_limits() -> Limits {
    let mut limits = Limits::defaults();
    limits.max_dynamic_uniform_buffers_per_pipeline_layout = u32::MAX;
    limits.max_dynamic_storage_buffers_per_pipeline_layout = u32::MAX;
    limits.max_sampled_textures_per_shader_stage = u32::MAX;
    limits.max_samplers_per_shader_stage = u32::MAX;
    limits.max_storage_buffers_per_shader_stage = u32::MAX;
    limits.max_storage_textures_per_shader_stage = u32::MAX;
    limits.max_uniform_buffers_per_shader_stage = u32::MAX;
    limits.max_binding_array_elements_per_shader_stage = u32::MAX;
    limits.max_binding_array_acceleration_structure_elements_per_shader_stage = u32::MAX;
    limits.max_binding_array_sampler_elements_per_shader_stage = u32::MAX;
    limits.max_acceleration_structures_per_shader_stage = u32::MAX;
    limits.max_buffers_and_acceleration_structures_per_shader_stage = u32::MAX;
    limits
}

fn make_ctx(
    features: Features,
    downlevel: DownlevelFlags,
    format_flags: TextureFormatFeatureFlags,
) -> BindGroupLayoutValidationContext {
    BindGroupLayoutValidationContext {
        limits: permissive_count_limits(),
        features,
        downlevel,
        format_features: TextureFormatFeatures {
            allowed_usages: TextureUsages::all(),
            flags: format_flags,
        },
    }
}

/// Context with the given features and downlevel flags and every storage
/// texture format flag.
fn ctx_with(features: Features, downlevel: DownlevelFlags) -> BindGroupLayoutValidationContext {
    make_ctx(features, downlevel, TextureFormatFeatureFlags::KNOWN)
}

/// Context with full downlevel flags and the given storage format flags.
fn ctx_with_format(
    features: Features,
    format_flags: TextureFormatFeatureFlags,
) -> BindGroupLayoutValidationContext {
    make_ctx(features, all_downlevel(), format_flags)
}

fn ctx_empty() -> BindGroupLayoutValidationContext {
    ctx_with(Features::empty(), DownlevelFlags::empty())
}

fn ctx_full() -> BindGroupLayoutValidationContext {
    ctx_with(all_features(), all_downlevel())
}

fn ctx_limits(limits: Limits) -> BindGroupLayoutValidationContext {
    BindGroupLayoutValidationContext {
        limits,
        features: all_features(),
        downlevel: all_downlevel(),
        format_features: full_format_features(),
    }
}

/// Context with explicit features, downlevel flags and limits.
fn ctx_with_limits(
    features: Features,
    downlevel: DownlevelFlags,
    limits: Limits,
) -> BindGroupLayoutValidationContext {
    BindGroupLayoutValidationContext {
        limits,
        features,
        downlevel,
        format_features: full_format_features(),
    }
}

fn entry(binding: u32, visibility: ShaderStages, ty: BindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    }
}

fn with_count(mut e: BindGroupLayoutEntry, count: u32) -> BindGroupLayoutEntry {
    e.count = Some(count);
    e
}

fn uniform_type() -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn dynamic_uniform_type() -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Uniform,
        has_dynamic_offset: true,
        min_binding_size: None,
    }
}

fn storage_type(read_only: bool) -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn dynamic_storage_type(read_only: bool) -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Storage { read_only },
        has_dynamic_offset: true,
        min_binding_size: None,
    }
}

fn sampler_type() -> BindingType {
    BindingType::Sampler(SamplerBindingType::Filtering)
}

fn texture_type(
    sample_type: TextureSampleType,
    view_dimension: TextureViewDimension,
    multisampled: bool,
) -> BindingType {
    BindingType::Texture {
        sample_type,
        view_dimension,
        multisampled,
    }
}

fn storage_texture_type(
    access: StorageTextureAccess,
    format: TextureFormat,
    view_dimension: TextureViewDimension,
) -> BindingType {
    BindingType::StorageTexture {
        access,
        format,
        view_dimension,
    }
}

fn float_filterable() -> TextureSampleType {
    TextureSampleType::Float { filterable: true }
}

fn float_non_filterable() -> TextureSampleType {
    TextureSampleType::Float { filterable: false }
}

fn accel_type(vertex_return: bool) -> BindingType {
    BindingType::AccelerationStructure { vertex_return }
}

fn external_texture_type() -> BindingType {
    BindingType::ExternalTexture
}

/// Every stage bucket upstream's `PerStageBindingTypeCounter` tracks.
fn all_tracked_stages() -> ShaderStages {
    ShaderStages::VERTEX
        .union(ShaderStages::FRAGMENT)
        .union(ShaderStages::COMPUTE)
        .union(ShaderStages::RAY_GENERATION)
        .union(ShaderStages::ANY_HIT)
        .union(ShaderStages::CLOSEST_HIT)
        .union(ShaderStages::MISS)
}

fn max_count_error(
    kind: BindingTypeMaxCountErrorKind,
    zone: BindingZone,
    limit: u32,
    count: u32,
) -> BindingTypeMaxCountError {
    BindingTypeMaxCountError {
        kind,
        zone,
        limit,
        count,
    }
}

fn expect_layout_too_many(
    result: Result<(), CreateBindGroupLayoutError>,
    kind: BindingTypeMaxCountErrorKind,
    zone: BindingZone,
    limit: u32,
    count: u32,
) {
    assert_eq!(
        result,
        Err(CreateBindGroupLayoutError::TooManyBindings(
            max_count_error(kind, zone, limit, count)
        ))
    );
}

fn strict_options() -> BindGroupLayoutValidationOptions {
    BindGroupLayoutValidationOptions {
        strict_webgpu_compliance: true,
    }
}

/// A validator holding `count` non-array bindings of the same visibility/type.
fn validator_with(
    count: u32,
    visibility: ShaderStages,
    ty: BindingType,
) -> BindingTypeMaxCountValidator {
    let mut validator = BindingTypeMaxCountValidator::default();
    let mut i = 0;
    while i < count {
        validator.add_binding(&entry(i, visibility, ty));
        i += 1;
    }
    validator
}

fn validator_with_entries(entries: &[BindGroupLayoutEntry]) -> BindingTypeMaxCountValidator {
    let mut validator = BindingTypeMaxCountValidator::default();
    let mut i = 0;
    while i < entries.len() {
        validator.add_binding(&entries[i]);
        i += 1;
    }
    validator
}

fn repeated_entries(
    count: u32,
    visibility: ShaderStages,
    ty: BindingType,
) -> Vec<BindGroupLayoutEntry> {
    let mut entries = Vec::new();
    let mut i = 0;
    while i < count {
        entries.push(entry(i, visibility, ty));
        i += 1;
    }
    entries
}

const ALL_DIMS: [TextureViewDimension; 6] = [
    TextureViewDimension::D1,
    TextureViewDimension::D2,
    TextureViewDimension::D2Array,
    TextureViewDimension::Cube,
    TextureViewDimension::CubeArray,
    TextureViewDimension::D3,
];

const NON_D2_DIMS: [TextureViewDimension; 5] = [
    TextureViewDimension::D1,
    TextureViewDimension::D2Array,
    TextureViewDimension::Cube,
    TextureViewDimension::CubeArray,
    TextureViewDimension::D3,
];

const RAY_STAGES: [ShaderStages; 4] = [
    ShaderStages::RAY_GENERATION,
    ShaderStages::ANY_HIT,
    ShaderStages::CLOSEST_HIT,
    ShaderStages::MISS,
];

/// Validate a single entry through both public entry points and require that
/// they agree (for one entry the layout wrapper only adds duplicate detection,
/// which cannot fire).
fn check(
    e: &BindGroupLayoutEntry,
    ctx: &BindGroupLayoutValidationContext,
) -> Result<(), CreateBindGroupLayoutError> {
    let single = validate_bind_group_layout_entry(e, ctx);
    let layout = validate_bind_group_layout(std::slice::from_ref(e), ctx);
    assert_eq!(single, layout);
    single
}

fn expect_ok(e: &BindGroupLayoutEntry, ctx: &BindGroupLayoutValidationContext) {
    assert_eq!(check(e, ctx), Ok(()));
}

fn expect_entry_err(
    e: &BindGroupLayoutEntry,
    ctx: &BindGroupLayoutValidationContext,
    error: BindGroupLayoutEntryError,
) {
    assert_eq!(
        check(e, ctx),
        Err(CreateBindGroupLayoutError::Entry {
            binding: e.binding,
            error,
        })
    );
}

// ---------------------------------------------------------------------------
// ShaderStages
// ---------------------------------------------------------------------------

#[test]
fn shader_stages_webgpu_bits_and_native_encoding() {
    // Upstream WebGPU word values.
    assert_eq!(ShaderStages::NONE.bits(), 0);
    assert_eq!(ShaderStages::VERTEX.bits(), 1 << 0);
    assert_eq!(ShaderStages::FRAGMENT.bits(), 1 << 1);
    assert_eq!(ShaderStages::COMPUTE.bits(), 1 << 2);
    assert_eq!(ShaderStages::VERTEX_FRAGMENT.bits(), 3);
    assert_eq!(
        ShaderStages::VERTEX_FRAGMENT,
        ShaderStages::VERTEX.union(ShaderStages::FRAGMENT)
    );

    // Port-local native stage bits: one distinct bit each, contiguous after
    // the WebGPU word (documented encoding in src/bind_group.rs).
    assert_eq!(ShaderStages::TASK.bits(), 1 << 3);
    assert_eq!(ShaderStages::MESH.bits(), 1 << 4);
    assert_eq!(ShaderStages::RAY_GENERATION.bits(), 1 << 5);
    assert_eq!(ShaderStages::ANY_HIT.bits(), 1 << 6);
    assert_eq!(ShaderStages::CLOSEST_HIT.bits(), 1 << 7);
    assert_eq!(ShaderStages::MISS.bits(), 1 << 8);

    let native = [
        ShaderStages::TASK,
        ShaderStages::MESH,
        ShaderStages::RAY_GENERATION,
        ShaderStages::ANY_HIT,
        ShaderStages::CLOSEST_HIT,
        ShaderStages::MISS,
    ];
    let mut i = 0;
    while i < native.len() {
        let mut j = i + 1;
        while j < native.len() {
            assert!(!native[i].intersects(native[j]));
            assert!(!native[i].contains(native[j]));
            assert_ne!(native[i].bits(), native[j].bits());
            j += 1;
        }
        assert!(!native[i].contains_unknown_bits());
        assert_eq!(ShaderStages::KNOWN.contains(native[i]), true);
        i += 1;
    }
    assert!(ShaderStages::KNOWN.contains(ShaderStages::VERTEX_FRAGMENT));
    assert!(ShaderStages::KNOWN.contains(ShaderStages::COMPUTE));
}

#[test]
fn shader_stages_set_operations() {
    let vf = ShaderStages::VERTEX.union(ShaderStages::FRAGMENT);
    assert_eq!(vf, ShaderStages::VERTEX_FRAGMENT);
    assert!(vf.contains(ShaderStages::VERTEX));
    assert!(vf.contains(ShaderStages::FRAGMENT));
    assert!(!vf.contains(ShaderStages::COMPUTE));
    assert!(!vf.contains(ShaderStages::COMPUTE.union(ShaderStages::VERTEX)));
    assert!(vf.intersects(ShaderStages::VERTEX));
    assert!(vf.intersects(ShaderStages::FRAGMENT.union(ShaderStages::COMPUTE)));
    assert!(!vf.intersects(ShaderStages::COMPUTE));

    assert!(ShaderStages::NONE.is_empty());
    assert!(ShaderStages::empty() == ShaderStages::NONE);
    assert!(ShaderStages::empty().is_empty());
    assert!(!ShaderStages::VERTEX.is_empty());
    assert!(ShaderStages::all() == ShaderStages::KNOWN);

    let vertex_and_mesh = ShaderStages::VERTEX.union(ShaderStages::MESH);
    assert_eq!(
        vertex_and_mesh.intersection(ShaderStages::VERTEX_FRAGMENT),
        ShaderStages::VERTEX
    );
    assert_eq!(
        vertex_and_mesh.difference(ShaderStages::VERTEX),
        ShaderStages::MESH
    );
    assert_eq!(
        ShaderStages::VERTEX.complement(),
        ShaderStages::KNOWN.difference(ShaderStages::VERTEX)
    );
    assert!(!ShaderStages::VERTEX.complement().contains(ShaderStages::VERTEX));

    // Every stage survives a round trip through raw bits.
    let stages = [
        ShaderStages::NONE,
        ShaderStages::VERTEX,
        ShaderStages::FRAGMENT,
        ShaderStages::COMPUTE,
        ShaderStages::VERTEX_FRAGMENT,
        ShaderStages::TASK,
        ShaderStages::MESH,
        ShaderStages::RAY_GENERATION,
        ShaderStages::ANY_HIT,
        ShaderStages::CLOSEST_HIT,
        ShaderStages::MISS,
        ShaderStages::KNOWN,
    ];
    let mut i = 0;
    while i < stages.len() {
        assert_eq!(ShaderStages::from_bits(stages[i].bits()), Some(stages[i]));
        assert_eq!(
            ShaderStages::from_bits_truncate(stages[i].bits()),
            stages[i]
        );
        i += 1;
    }
}

#[test]
fn shader_stages_unknown_bits() {
    let unknown_low = ShaderStages::VERTEX.union(ShaderStages(1 << 9));
    assert!(unknown_low.contains_unknown_bits());
    assert_eq!(unknown_low.unknown_bits(), ShaderStages(1 << 9));
    assert_eq!(ShaderStages::from_bits(unknown_low.bits()), None);
    assert_eq!(
        ShaderStages::from_bits_truncate(unknown_low.bits()),
        ShaderStages::VERTEX
    );
    assert!(ShaderStages(1 << 31).contains_unknown_bits());
    assert_eq!(ShaderStages(1 << 31).unknown_bits(), ShaderStages(1 << 31));
    assert!(ShaderStages::KNOWN.contains(ShaderStages(1 << 9)) == false);
    assert!(ShaderStages::KNOWN.contains_unknown_bits() == false);
    assert!(ShaderStages::VERTEX.union(ShaderStages::MISS).contains_unknown_bits() == false);
}

// ---------------------------------------------------------------------------
// Defaults and helpers
// ---------------------------------------------------------------------------

#[test]
fn texture_sample_type_default_is_filterable_float() {
    assert_eq!(TextureSampleType::default(), float_filterable());
    assert_eq!(
        wgpu_types::TextureSampleType::default(),
        wgpu_types::TextureSampleType::Float { filterable: true }
    );
}

#[test]
fn binding_type_has_dynamic_offset_helper() {
    assert!(dynamic_uniform_type().has_dynamic_offset());
    assert!(dynamic_storage_type(false).has_dynamic_offset());
    assert!(dynamic_storage_type(true).has_dynamic_offset());
    assert!(!uniform_type().has_dynamic_offset());
    assert!(!storage_type(false).has_dynamic_offset());
    assert!(!sampler_type().has_dynamic_offset());
    assert!(!texture_type(
        float_filterable(),
        TextureViewDimension::D2,
        false
    )
    .has_dynamic_offset());
    assert!(!storage_texture_type(
        StorageTextureAccess::WriteOnly,
        TextureFormat::Rgba8Unorm,
        TextureViewDimension::D2
    )
    .has_dynamic_offset());
}

// ---------------------------------------------------------------------------
// Valid entries
// ---------------------------------------------------------------------------

#[test]
fn plain_entries_are_valid_with_zero_features_and_downlevel() {
    let ctx = ctx_empty();

    // Uniform and storage buffers (compute or non-writable storage: no
    // downlevel flags; uniform buffer arrays are not involved).
    expect_ok(
        &entry(0, ShaderStages::VERTEX, uniform_type()),
        &ctx,
    );
    expect_ok(
        &entry(0, ShaderStages::FRAGMENT, uniform_type()),
        &ctx,
    );
    expect_ok(
        &entry(0, ShaderStages::COMPUTE, uniform_type()),
        &ctx,
    );
    expect_ok(
        &entry(0, ShaderStages::COMPUTE, dynamic_uniform_type()),
        &ctx,
    );
    expect_ok(
        &entry(0, ShaderStages::COMPUTE, storage_type(true)),
        &ctx,
    );
    expect_ok(
        &entry(0, ShaderStages::COMPUTE, storage_type(false)),
        &ctx,
    );
    expect_ok(
        &entry(0, ShaderStages::COMPUTE, dynamic_storage_type(true)),
        &ctx,
    );
    expect_ok(
        &entry(
            0,
            ShaderStages::COMPUTE,
            dynamic_storage_type(false),
        ),
        &ctx,
    );

    // Samplers and sampled textures need no optional features in layout
    // creation.
    expect_ok(&entry(0, ShaderStages::COMPUTE, sampler_type()), &ctx);
    expect_ok(
        &entry(
            0,
            ShaderStages::COMPUTE,
            texture_type(float_filterable(), TextureViewDimension::D2, false),
        ),
        &ctx,
    );
    expect_ok(
        &entry(
            0,
            ShaderStages::COMPUTE,
            texture_type(TextureSampleType::Depth, TextureViewDimension::D2, false),
        ),
        &ctx,
    );
    expect_ok(
        &entry(
            0,
            ShaderStages::COMPUTE,
            texture_type(TextureSampleType::Sint, TextureViewDimension::D2Array, false),
        ),
        &ctx,
    );
    expect_ok(
        &entry(
            0,
            ShaderStages::COMPUTE,
            texture_type(TextureSampleType::Uint, TextureViewDimension::D3, false),
        ),
        &ctx,
    );
    expect_ok(
        &entry(
            0,
            ShaderStages::COMPUTE,
            texture_type(float_filterable(), TextureViewDimension::Cube, false),
        ),
        &ctx,
    );
    expect_ok(
        &entry(
            0,
            ShaderStages::COMPUTE,
            texture_type(float_filterable(), TextureViewDimension::CubeArray, false),
        ),
        &ctx,
    );

    // Non-atomic storage textures need only the matching format flag, which
    // the helper context supplies.
    expect_ok(
        &entry(
            0,
            ShaderStages::COMPUTE,
            storage_texture_type(
                StorageTextureAccess::WriteOnly,
                TextureFormat::Rgba8Unorm,
                TextureViewDimension::D2,
            ),
        ),
        &ctx,
    );
    expect_ok(
        &entry(
            0,
            ShaderStages::COMPUTE,
            storage_texture_type(
                StorageTextureAccess::ReadOnly,
                TextureFormat::Rgba8Unorm,
                TextureViewDimension::D2,
            ),
        ),
        &ctx,
    );
    expect_ok(
        &entry(
            0,
            ShaderStages::COMPUTE,
            storage_texture_type(
                StorageTextureAccess::ReadWrite,
                TextureFormat::Rgba8Unorm,
                TextureViewDimension::D2,
            ),
        ),
        &ctx,
    );
}

#[test]
fn atomic_storage_texture_is_valid_when_feature_and_format_flag_exist() {
    let ctx = ctx_full();
    expect_ok(
        &entry(
            0,
            ShaderStages::COMPUTE,
            storage_texture_type(
                StorageTextureAccess::Atomic,
                TextureFormat::Rgba32Uint,
                TextureViewDimension::D2,
            ),
        ),
        &ctx,
    );
    // D1, D2Array and D3 storage views are also accepted for atomic access.
    let dims = [
        TextureViewDimension::D1,
        TextureViewDimension::D2Array,
        TextureViewDimension::D3,
    ];
    let mut i = 0;
    while i < dims.len() {
        let e = entry(
            0,
            ShaderStages::COMPUTE,
            storage_texture_type(StorageTextureAccess::Atomic, TextureFormat::Rgba32Uint, dims[i]),
        );
        expect_ok(&e, &ctx);
        i += 1;
    }
}

#[test]
fn visibility_none_is_accepted() {
    let ctx = ctx_empty();
    expect_ok(&entry(0, ShaderStages::NONE, uniform_type()), &ctx);
    expect_ok(&entry(0, ShaderStages::NONE, sampler_type()), &ctx);
    // No stage bit means no vertex/fragment writable-storage rules.
    expect_ok(&entry(0, ShaderStages::NONE, storage_type(false)), &ctx);
    expect_ok(
        &entry(
            0,
            ShaderStages::NONE,
            storage_texture_type(
                StorageTextureAccess::WriteOnly,
                TextureFormat::Rgba8Unorm,
                TextureViewDimension::D2,
            ),
        ),
        &ctx,
    );
}

#[test]
fn valid_full_context_entries_arrays_mesh_ray_and_writable_storage() {
    let ctx = ctx_full();
    // Binding indices in arbitrary order within one entry at a time.
    expect_ok(
        &with_count(
            entry(7, ShaderStages::COMPUTE, uniform_type()),
            4,
        ),
        &ctx,
    );
    expect_ok(
        &with_count(
            entry(7, ShaderStages::COMPUTE, storage_type(true)),
            4,
        ),
        &ctx,
    );
    expect_ok(
        &with_count(entry(7, ShaderStages::COMPUTE, sampler_type()), 4),
        &ctx,
    );
    expect_ok(
        &with_count(
            entry(
                7,
                ShaderStages::COMPUTE,
                texture_type(float_filterable(), TextureViewDimension::D2, false),
            ),
            4,
        ),
        &ctx,
    );
    expect_ok(
        &with_count(
            entry(
                7,
                ShaderStages::COMPUTE,
                storage_texture_type(
                    StorageTextureAccess::WriteOnly,
                    TextureFormat::Rgba8Unorm,
                    TextureViewDimension::D2,
                ),
            ),
            4,
        ),
        &ctx,
    );
    expect_ok(
        &with_count(
            entry(
                7,
                ShaderStages::COMPUTE,
                storage_texture_type(
                    StorageTextureAccess::Atomic,
                    TextureFormat::Rgba32Uint,
                    TextureViewDimension::D2,
                ),
            ),
            4,
        ),
        &ctx,
    );

    // Mesh, task and ray pipeline stages with their features enabled.
    expect_ok(&entry(0, ShaderStages::TASK, uniform_type()), &ctx);
    expect_ok(&entry(0, ShaderStages::MESH, uniform_type()), &ctx);
    expect_ok(
        &entry(0, ShaderStages::TASK.union(ShaderStages::MESH), uniform_type()),
        &ctx,
    );
    let mut i = 0;
    while i < RAY_STAGES.len() {
        expect_ok(&entry(0, RAY_STAGES[i], uniform_type()), &ctx);
        i += 1;
    }

    // Writable storage with vertex and fragment visibility.
    expect_ok(&entry(0, ShaderStages::VERTEX, storage_type(false)), &ctx);
    expect_ok(&entry(0, ShaderStages::FRAGMENT, storage_type(false)), &ctx);
    expect_ok(
        &entry(
            0,
            ShaderStages::VERTEX_FRAGMENT,
            storage_type(false),
        ),
        &ctx,
    );
    expect_ok(
        &entry(
            0,
            ShaderStages::VERTEX,
            storage_texture_type(
                StorageTextureAccess::WriteOnly,
                TextureFormat::Rgba8Unorm,
                TextureViewDimension::D2,
            ),
        ),
        &ctx,
    );
    expect_ok(
        &entry(
            0,
            ShaderStages::FRAGMENT,
            storage_texture_type(
                StorageTextureAccess::WriteOnly,
                TextureFormat::Rgba8Unorm,
                TextureViewDimension::D2,
            ),
        ),
        &ctx,
    );
}

// ---------------------------------------------------------------------------
// Binding index limit
// ---------------------------------------------------------------------------

#[test]
fn binding_index_limit_is_inclusive_of_maximum() {
    let mut limits = Limits::defaults();
    limits.max_bindings_per_bind_group = 4;

    let ok_entry = entry(3, ShaderStages::COMPUTE, uniform_type());
    let bad_entry = entry(4, ShaderStages::COMPUTE, uniform_type());
    assert_eq!(check(&ok_entry, &ctx_limits(limits.clone())), Ok(()));
    assert_eq!(
        check(&bad_entry, &ctx_limits(limits.clone())),
        Err(CreateBindGroupLayoutError::InvalidBindingIndex {
            binding: 4,
            maximum: 4,
        })
    );

    // Zero limit rejects binding 0.
    let mut zero_limits = Limits::defaults();
    zero_limits.max_bindings_per_bind_group = 0;
    assert_eq!(
        check(
            &entry(0, ShaderStages::COMPUTE, uniform_type()),
            &ctx_limits(zero_limits),
        ),
        Err(CreateBindGroupLayoutError::InvalidBindingIndex {
            binding: 0,
            maximum: 0,
        })
    );

    // The binding limit is checked before every type-specific error.
    let multisampled = entry(
        4,
        ShaderStages::COMPUTE,
        texture_type(float_filterable(), TextureViewDimension::D2, true),
    );
    let cube_storage = entry(
        4,
        ShaderStages::COMPUTE,
        storage_texture_type(
            StorageTextureAccess::Atomic,
            TextureFormat::Rgba32Uint,
            TextureViewDimension::Cube,
        ),
    );
    let unknown_visibility = entry(4, ShaderStages(1 << 31), uniform_type());
    let missing_ray = entry(4, ShaderStages::RAY_GENERATION, uniform_type());
    let bad_access_ctx = BindGroupLayoutValidationContext {
        limits: limits.clone(),
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
        format_features: TextureFormatFeatures {
            allowed_usages: TextureUsages::all(),
            flags: TextureFormatFeatureFlags::empty(),
        },
    };
    assert_eq!(
        check(&multisampled, &ctx_limits(limits.clone())),
        Err(CreateBindGroupLayoutError::InvalidBindingIndex {
            binding: 4,
            maximum: 4,
        })
    );
    assert_eq!(
        check(&cube_storage, &ctx_limits(limits.clone())),
        Err(CreateBindGroupLayoutError::InvalidBindingIndex {
            binding: 4,
            maximum: 4,
        })
    );
    assert_eq!(
        check(&unknown_visibility, &ctx_limits(limits.clone())),
        Err(CreateBindGroupLayoutError::InvalidBindingIndex {
            binding: 4,
            maximum: 4,
        })
    );
    assert_eq!(
        check(&missing_ray, &ctx_limits(limits.clone())),
        Err(CreateBindGroupLayoutError::InvalidBindingIndex {
            binding: 4,
            maximum: 4,
        })
    );
    let bad_access = entry(
        4,
        ShaderStages::COMPUTE,
        storage_texture_type(
            StorageTextureAccess::WriteOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
    );
    assert_eq!(
        check(&bad_access, &bad_access_ctx),
        Err(CreateBindGroupLayoutError::InvalidBindingIndex {
            binding: 4,
            maximum: 4,
        })
    );

    // The largest representable binding index is rejected when the maximum is
    // u32::MAX (the comparison is `>=`).
    let mut max_limits = Limits::defaults();
    max_limits.max_bindings_per_bind_group = u32::MAX;
    assert_eq!(
        check(
            &entry(u32::MAX, ShaderStages::COMPUTE, uniform_type()),
            &ctx_limits(max_limits.clone()),
        ),
        Err(CreateBindGroupLayoutError::InvalidBindingIndex {
            binding: u32::MAX,
            maximum: u32::MAX,
        })
    );
    assert_eq!(
        check(
            &entry(u32::MAX - 1, ShaderStages::COMPUTE, uniform_type()),
            &ctx_limits(max_limits),
        ),
        Ok(())
    );
}

// ---------------------------------------------------------------------------
// Sampled texture rules
// ---------------------------------------------------------------------------

#[test]
fn multisampled_filterable_float_texture_is_rejected() {
    let ctx = ctx_full();
    for dim in ALL_DIMS {
        let e = entry(
            9,
            ShaderStages::COMPUTE,
            texture_type(float_filterable(), dim, true),
        );
        expect_entry_err(
            &e,
            &ctx,
            BindGroupLayoutEntryError::SampleTypeFloatFilterableBindingMultisampled,
        );
    }
}

#[test]
fn multisampled_filterable_error_precedes_non_2d_error() {
    let ctx = ctx_full();
    for dim in NON_D2_DIMS {
        let e = entry(
            2,
            ShaderStages::FRAGMENT,
            texture_type(float_filterable(), dim, true),
        );
        expect_entry_err(
            &e,
            &ctx,
            BindGroupLayoutEntryError::SampleTypeFloatFilterableBindingMultisampled,
        );
    }
}

#[test]
fn multisampled_non_2d_texture_is_rejected() {
    let ctx = ctx_full();
    let non_filterable_samples = [
        float_non_filterable(),
        TextureSampleType::Depth,
        TextureSampleType::Sint,
        TextureSampleType::Uint,
    ];
    for dim in NON_D2_DIMS {
        let mut i = 0;
        while i < non_filterable_samples.len() {
            let e = entry(
                5,
                ShaderStages::COMPUTE,
                texture_type(non_filterable_samples[i], dim, true),
            );
            expect_entry_err(
                &e,
                &ctx,
                BindGroupLayoutEntryError::Non2DMultisampled(dim),
            );
            i += 1;
        }
    }
}

#[test]
fn multisampled_d2_non_filterable_textures_are_valid() {
    let ctx = ctx_full();
    let samples = [
        float_non_filterable(),
        TextureSampleType::Depth,
        TextureSampleType::Sint,
        TextureSampleType::Uint,
    ];
    let mut i = 0;
    while i < samples.len() {
        let e = entry(
            0,
            ShaderStages::COMPUTE,
            texture_type(samples[i], TextureViewDimension::D2, true),
        );
        expect_ok(&e, &ctx);
        i += 1;
    }
}

#[test]
fn non_multisampled_float_filterable_texture_accepts_every_view_dimension() {
    let ctx = ctx_full();
    let mut i = 0;
    while i < ALL_DIMS.len() {
        let e = entry(
            0,
            ShaderStages::COMPUTE,
            texture_type(float_filterable(), ALL_DIMS[i], false),
        );
        expect_ok(&e, &ctx);
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// Storage texture rules
// ---------------------------------------------------------------------------

#[test]
fn storage_texture_cube_view_dimensions_are_rejected() {
    let ctx = ctx_full();
    let accesses = [
        StorageTextureAccess::WriteOnly,
        StorageTextureAccess::ReadOnly,
        StorageTextureAccess::ReadWrite,
        StorageTextureAccess::Atomic,
    ];
    let cube_dims = [TextureViewDimension::Cube, TextureViewDimension::CubeArray];
    let mut i = 0;
    while i < cube_dims.len() {
        let mut j = 0;
        while j < accesses.len() {
            let e = entry(
                6,
                ShaderStages::COMPUTE,
                storage_texture_type(accesses[j], TextureFormat::Rgba32Uint, cube_dims[i]),
            );
            expect_entry_err(&e, &ctx, BindGroupLayoutEntryError::StorageTextureCube);
            j += 1;
        }
        i += 1;
    }

    // The other view dimensions are accepted for storage textures.
    let other_dims = [
        TextureViewDimension::D1,
        TextureViewDimension::D2,
        TextureViewDimension::D2Array,
        TextureViewDimension::D3,
    ];
    let mut i = 0;
    while i < other_dims.len() {
        let e = entry(
            0,
            ShaderStages::COMPUTE,
            storage_texture_type(
                StorageTextureAccess::WriteOnly,
                TextureFormat::Rgba8Unorm,
                other_dims[i],
            ),
        );
        expect_ok(&e, &ctx);
        i += 1;
    }
}

#[test]
fn storage_texture_cube_error_precedes_atomic_and_format_errors() {
    let no_features_no_flags = make_ctx(
        Features::empty(),
        DownlevelFlags::empty(),
        TextureFormatFeatureFlags::empty(),
    );
    let cube = entry(
        1,
        ShaderStages::COMPUTE,
        storage_texture_type(
            StorageTextureAccess::Atomic,
            TextureFormat::Rgba32Uint,
            TextureViewDimension::Cube,
        ),
    );
    expect_entry_err(
        &cube,
        &no_features_no_flags,
        BindGroupLayoutEntryError::StorageTextureCube,
    );
    let cube_array = entry(
        1,
        ShaderStages::COMPUTE,
        storage_texture_type(
            StorageTextureAccess::WriteOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::CubeArray,
        ),
    );
    expect_entry_err(
        &cube_array,
        &no_features_no_flags,
        BindGroupLayoutEntryError::StorageTextureCube,
    );
}

#[test]
fn atomic_storage_texture_requires_texture_atomic_feature() {
    let no_atomic = ctx_with(
        all_features().difference(Features::TEXTURE_ATOMIC),
        all_downlevel(),
    );
    let e = entry(
        3,
        ShaderStages::COMPUTE,
        storage_texture_type(
            StorageTextureAccess::Atomic,
            TextureFormat::Rgba32Uint,
            TextureViewDimension::D2,
        ),
    );
    expect_entry_err(
        &e,
        &no_atomic,
        BindGroupLayoutEntryError::StorageTextureAtomic,
    );

    let only_atomic = ctx_with(Features::TEXTURE_ATOMIC, DownlevelFlags::empty());
    expect_ok(&e, &only_atomic);
}

#[test]
fn atomic_storage_texture_error_precedes_format_flag_check() {
    let empty_ctx = make_ctx(
        Features::empty(),
        DownlevelFlags::empty(),
        TextureFormatFeatureFlags::empty(),
    );
    let e = entry(
        4,
        ShaderStages::COMPUTE,
        storage_texture_type(
            StorageTextureAccess::Atomic,
            TextureFormat::Rgba32Uint,
            TextureViewDimension::D2,
        ),
    );
    expect_entry_err(
        &e,
        &empty_ctx,
        BindGroupLayoutEntryError::StorageTextureAtomic,
    );

    // With TEXTURE_ATOMIC present but no STORAGE_ATOMIC format flag, the
    // access/format error is reached instead.
    let atomic_but_no_flag = make_ctx(
        Features::TEXTURE_ATOMIC,
        DownlevelFlags::empty(),
        TextureFormatFeatureFlags::empty(),
    );
    assert_eq!(
        check(&e, &atomic_but_no_flag),
        Err(CreateBindGroupLayoutError::UnsupportedStorageTextureAccess {
            binding: 4,
            access: StorageTextureAccess::Atomic,
            format: TextureFormat::Rgba32Uint,
        })
    );
}

#[test]
fn storage_texture_access_uses_matching_format_feature_flag() {
    let access_cases = [
        (
            StorageTextureAccess::WriteOnly,
            TextureFormatFeatureFlags::STORAGE_WRITE_ONLY,
        ),
        (
            StorageTextureAccess::ReadOnly,
            TextureFormatFeatureFlags::STORAGE_READ_ONLY,
        ),
        (
            StorageTextureAccess::ReadWrite,
            TextureFormatFeatureFlags::STORAGE_READ_WRITE,
        ),
        (
            StorageTextureAccess::Atomic,
            TextureFormatFeatureFlags::STORAGE_ATOMIC,
        ),
    ];
    let format = TextureFormat::Rgba32Uint;
    let known = TextureFormatFeatureFlags::KNOWN;

    let mut i = 0;
    while i < access_cases.len() {
        let access = access_cases[i].0;
        let required_flag = access_cases[i].1;
        let e = entry(
            8,
            ShaderStages::COMPUTE,
            storage_texture_type(access, format, TextureViewDimension::D2),
        );

        // The matching flag alone is enough (TEXTURE_ATOMIC is in
        // all_features()).
        expect_ok(&e, &ctx_with_format(all_features(), required_flag));

        // Removing just the matching flag from the full known set fails.
        let without_required = TextureFormatFeatureFlags(known.0 & !required_flag.0);
        assert_eq!(
            check(&e, &ctx_with_format(all_features(), without_required)),
            Err(CreateBindGroupLayoutError::UnsupportedStorageTextureAccess {
                binding: 8,
                access,
                format,
            })
        );

        // No storage flag at all also fails with the access/format error.
        assert_eq!(
            check(
                &e,
                &ctx_with_format(all_features(), TextureFormatFeatureFlags::empty())
            ),
            Err(CreateBindGroupLayoutError::UnsupportedStorageTextureAccess {
                binding: 8,
                access,
                format,
            })
        );
        let mut j = 0;
        while j < access_cases.len() {
            if j != i {
                assert_eq!(
                    check(
                        &e,
                        &ctx_with_format(all_features(), access_cases[j].1)
                    ),
                    Err(CreateBindGroupLayoutError::UnsupportedStorageTextureAccess {
                        binding: 8,
                        access,
                        format,
                    })
                );
            }
            j += 1;
        }
        i += 1;
    }
}

#[test]
fn unsupported_storage_texture_access_precedes_visibility_and_feature_checks() {
    let empty_flags_ctx = make_ctx(
        Features::empty(),
        DownlevelFlags::empty(),
        TextureFormatFeatureFlags::empty(),
    );
    // Unsupported access wins over invalid visibility, over the vertex
    // writable-storage feature, and over the fragment downlevel flag.
    let invalid_visibility = entry(
        2,
        ShaderStages(1 << 31),
        storage_texture_type(
            StorageTextureAccess::WriteOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
    );
    assert_eq!(
        check(&invalid_visibility, &empty_flags_ctx),
        Err(CreateBindGroupLayoutError::UnsupportedStorageTextureAccess {
            binding: 2,
            access: StorageTextureAccess::WriteOnly,
            format: TextureFormat::Rgba8Unorm,
        })
    );
    let vertex_writable = entry(
        2,
        ShaderStages::VERTEX,
        storage_texture_type(
            StorageTextureAccess::ReadWrite,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
    );
    assert_eq!(
        check(&vertex_writable, &empty_flags_ctx),
        Err(CreateBindGroupLayoutError::UnsupportedStorageTextureAccess {
            binding: 2,
            access: StorageTextureAccess::ReadWrite,
            format: TextureFormat::Rgba8Unorm,
        })
    );
    let fragment_writable = entry(
        2,
        ShaderStages::FRAGMENT,
        storage_texture_type(
            StorageTextureAccess::WriteOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
    );
    assert_eq!(
        check(&fragment_writable, &empty_flags_ctx),
        Err(CreateBindGroupLayoutError::UnsupportedStorageTextureAccess {
            binding: 2,
            access: StorageTextureAccess::WriteOnly,
            format: TextureFormat::Rgba8Unorm,
        })
    );
}

#[test]
fn type_level_errors_precede_unknown_visibility() {
    let invalid_visibility = ShaderStages::VERTEX.union(ShaderStages(1 << 31));
    let ctx = make_ctx(
        Features::empty(),
        DownlevelFlags::empty(),
        TextureFormatFeatureFlags::KNOWN,
    );

    let multisampled = entry(
        1,
        invalid_visibility,
        texture_type(float_filterable(), TextureViewDimension::D2, true),
    );
    expect_entry_err(
        &multisampled,
        &ctx,
        BindGroupLayoutEntryError::SampleTypeFloatFilterableBindingMultisampled,
    );

    let non_2d = entry(
        1,
        invalid_visibility,
        texture_type(TextureSampleType::Depth, TextureViewDimension::D3, true),
    );
    expect_entry_err(
        &non_2d,
        &ctx,
        BindGroupLayoutEntryError::Non2DMultisampled(TextureViewDimension::D3),
    );

    let cube = entry(
        1,
        invalid_visibility,
        storage_texture_type(
            StorageTextureAccess::WriteOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::Cube,
        ),
    );
    expect_entry_err(&cube, &ctx, BindGroupLayoutEntryError::StorageTextureCube);

    let atomic = entry(
        1,
        invalid_visibility,
        storage_texture_type(
            StorageTextureAccess::Atomic,
            TextureFormat::Rgba32Uint,
            TextureViewDimension::D2,
        ),
    );
    expect_entry_err(
        &atomic,
        &ctx,
        BindGroupLayoutEntryError::StorageTextureAtomic,
    );
}

// ---------------------------------------------------------------------------
// Arrays (`count`)
// ---------------------------------------------------------------------------

#[test]
fn count_none_does_not_require_array_features() {
    let ctx = ctx_empty();
    expect_ok(&entry(0, ShaderStages::COMPUTE, uniform_type()), &ctx);
    expect_ok(&entry(0, ShaderStages::COMPUTE, storage_type(true)), &ctx);
    expect_ok(&entry(0, ShaderStages::COMPUTE, storage_type(false)), &ctx);
    expect_ok(&entry(0, ShaderStages::COMPUTE, sampler_type()), &ctx);
    expect_ok(
        &entry(
            0,
            ShaderStages::COMPUTE,
            texture_type(float_filterable(), TextureViewDimension::D2, false),
        ),
        &ctx,
    );
    expect_ok(
        &entry(
            0,
            ShaderStages::COMPUTE,
            storage_texture_type(
                StorageTextureAccess::WriteOnly,
                TextureFormat::Rgba8Unorm,
                TextureViewDimension::D2,
            ),
        ),
        &ctx,
    );
    expect_ok(
        &entry(
            0,
            ShaderStages::COMPUTE,
            storage_texture_type(
                StorageTextureAccess::ReadWrite,
                TextureFormat::Rgba8Unorm,
                TextureViewDimension::D2,
            ),
        ),
        &ctx,
    );
}

#[test]
fn array_uniform_buffer_requires_buffer_binding_array() {
    let e = with_count(entry(0, ShaderStages::COMPUTE, uniform_type()), 4);
    let empty = ctx_empty();
    let buffer_array = ctx_with(Features::BUFFER_BINDING_ARRAY, DownlevelFlags::empty());
    let storage_only = ctx_with(
        Features::STORAGE_RESOURCE_BINDING_ARRAY,
        DownlevelFlags::empty(),
    );
    let unrelated = ctx_with(
        Features::TEXTURE_BINDING_ARRAY,
        DownlevelFlags::empty(),
    );
    expect_entry_err(
        &e,
        &empty,
        BindGroupLayoutEntryError::MissingFeatures(Features::BUFFER_BINDING_ARRAY),
    );
    expect_entry_err(
        &e,
        &storage_only,
        BindGroupLayoutEntryError::MissingFeatures(Features::BUFFER_BINDING_ARRAY),
    );
    expect_entry_err(
        &e,
        &unrelated,
        BindGroupLayoutEntryError::MissingFeatures(Features::BUFFER_BINDING_ARRAY),
    );
    expect_ok(&e, &buffer_array);

    // Dynamically offset uniform arrays require the same single feature.
    let dynamic = with_count(
        entry(0, ShaderStages::COMPUTE, dynamic_uniform_type()),
        4,
    );
    expect_entry_err(
        &dynamic,
        &empty,
        BindGroupLayoutEntryError::MissingFeatures(Features::BUFFER_BINDING_ARRAY),
    );
    expect_ok(&dynamic, &buffer_array);
}

#[test]
fn array_storage_buffer_requires_both_buffer_and_storage_resource_features() {
    let both = Features::BUFFER_BINDING_ARRAY.union(Features::STORAGE_RESOURCE_BINDING_ARRAY);
    let buffer_only = ctx_with(Features::BUFFER_BINDING_ARRAY, DownlevelFlags::empty());
    let storage_only = ctx_with(
        Features::STORAGE_RESOURCE_BINDING_ARRAY,
        DownlevelFlags::empty(),
    );
    let both_ctx = ctx_with(both, DownlevelFlags::empty());
    let empty = ctx_empty();

    let read_only_values = [true, false];
    let mut i = 0;
    while i < read_only_values.len() {
        let e = with_count(
            entry(0, ShaderStages::COMPUTE, storage_type(read_only_values[i])),
            3,
        );
        expect_entry_err(
            &e,
            &empty,
            BindGroupLayoutEntryError::MissingFeatures(both),
        );
        expect_entry_err(
            &e,
            &buffer_only,
            BindGroupLayoutEntryError::MissingFeatures(Features::STORAGE_RESOURCE_BINDING_ARRAY),
        );
        expect_entry_err(
            &e,
            &storage_only,
            BindGroupLayoutEntryError::MissingFeatures(Features::BUFFER_BINDING_ARRAY),
        );
        expect_ok(&e, &both_ctx);
        i += 1;
    }

    // Dynamic storage arrays behave the same way.
    let dynamic = with_count(
        entry(0, ShaderStages::COMPUTE, dynamic_storage_type(false)),
        2,
    );
    expect_entry_err(
        &dynamic,
        &empty,
        BindGroupLayoutEntryError::MissingFeatures(both),
    );
    expect_ok(&dynamic, &both_ctx);
}

#[test]
fn array_sampler_requires_texture_binding_array() {
    let e = with_count(entry(0, ShaderStages::COMPUTE, sampler_type()), 8);
    expect_entry_err(
        &e,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(Features::TEXTURE_BINDING_ARRAY),
    );
    expect_entry_err(
        &e,
        &ctx_with(Features::BUFFER_BINDING_ARRAY, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(Features::TEXTURE_BINDING_ARRAY),
    );
    expect_ok(
        &e,
        &ctx_with(Features::TEXTURE_BINDING_ARRAY, DownlevelFlags::empty()),
    );
}

#[test]
fn array_texture_requires_texture_binding_array() {
    let e = with_count(
        entry(
            0,
            ShaderStages::COMPUTE,
            texture_type(float_filterable(), TextureViewDimension::D2, false),
        ),
        8,
    );
    expect_entry_err(
        &e,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(Features::TEXTURE_BINDING_ARRAY),
    );
    expect_entry_err(
        &e,
        &ctx_with(
            Features::BUFFER_BINDING_ARRAY.union(Features::STORAGE_RESOURCE_BINDING_ARRAY),
            DownlevelFlags::empty(),
        ),
        BindGroupLayoutEntryError::MissingFeatures(Features::TEXTURE_BINDING_ARRAY),
    );
    expect_ok(
        &e,
        &ctx_with(Features::TEXTURE_BINDING_ARRAY, DownlevelFlags::empty()),
    );
}

#[test]
fn array_storage_texture_requires_texture_and_storage_resource_features() {
    let both =
        Features::TEXTURE_BINDING_ARRAY.union(Features::STORAGE_RESOURCE_BINDING_ARRAY);
    let texture_only = ctx_with(Features::TEXTURE_BINDING_ARRAY, all_downlevel());
    let storage_only = ctx_with(
        Features::STORAGE_RESOURCE_BINDING_ARRAY,
        all_downlevel(),
    );
    let empty = ctx_with(Features::empty(), all_downlevel());
    let both_ctx = ctx_with(both, all_downlevel());

    let write_only = with_count(
        entry(
            0,
            ShaderStages::COMPUTE,
            storage_texture_type(
                StorageTextureAccess::WriteOnly,
                TextureFormat::Rgba8Unorm,
                TextureViewDimension::D2,
            ),
        ),
        4,
    );
    expect_entry_err(
        &write_only,
        &empty,
        BindGroupLayoutEntryError::MissingFeatures(both),
    );
    expect_entry_err(
        &write_only,
        &texture_only,
        BindGroupLayoutEntryError::MissingFeatures(Features::STORAGE_RESOURCE_BINDING_ARRAY),
    );
    expect_entry_err(
        &write_only,
        &storage_only,
        BindGroupLayoutEntryError::MissingFeatures(Features::TEXTURE_BINDING_ARRAY),
    );
    expect_ok(&write_only, &both_ctx);

    // Atomic arrays must also already have TEXTURE_ATOMIC for the atomic
    // check; once it is present, only the array features can be missing.
    let atomic = with_count(
        entry(
            0,
            ShaderStages::COMPUTE,
            storage_texture_type(
                StorageTextureAccess::Atomic,
                TextureFormat::Rgba32Uint,
                TextureViewDimension::D2,
            ),
        ),
        4,
    );
    let atomic_only = ctx_with(Features::TEXTURE_ATOMIC, all_downlevel());
    expect_entry_err(
        &atomic,
        &atomic_only,
        BindGroupLayoutEntryError::MissingFeatures(both),
    );
    expect_entry_err(
        &atomic,
        &ctx_with(Features::TEXTURE_ATOMIC.union(Features::TEXTURE_BINDING_ARRAY), all_downlevel()),
        BindGroupLayoutEntryError::MissingFeatures(Features::STORAGE_RESOURCE_BINDING_ARRAY),
    );
    expect_ok(
        &atomic,
        &ctx_with(Features::TEXTURE_ATOMIC.union(both), all_downlevel()),
    );
}

#[test]
fn any_some_count_requires_the_array_feature() {
    let ctx = ctx_empty();
    let no_count = entry(0, ShaderStages::COMPUTE, uniform_type());
    expect_ok(&no_count, &ctx);

    // Some(1) is still an array.
    let count_one = with_count(entry(0, ShaderStages::COMPUTE, uniform_type()), 1);
    expect_entry_err(
        &count_one,
        &ctx,
        BindGroupLayoutEntryError::MissingFeatures(Features::BUFFER_BINDING_ARRAY),
    );

    // Port-only representation: Some(0) is "present", so it triggers the
    // array feature just like any other Some value.
    let count_zero = with_count(entry(0, ShaderStages::COMPUTE, uniform_type()), 0);
    expect_entry_err(
        &count_zero,
        &ctx,
        BindGroupLayoutEntryError::MissingFeatures(Features::BUFFER_BINDING_ARRAY),
    );

    // The count value does not otherwise affect layout validation (count
    // limits are the omitted BindingTypeMaxCountValidator's job).
    let count_large = with_count(
        entry(0, ShaderStages::COMPUTE, uniform_type()),
        u32::MAX,
    );
    expect_entry_err(
        &count_large,
        &ctx,
        BindGroupLayoutEntryError::MissingFeatures(Features::BUFFER_BINDING_ARRAY),
    );
    expect_ok(&count_large, &ctx_with(Features::BUFFER_BINDING_ARRAY, DownlevelFlags::empty()));
}

#[test]
fn array_feature_accumulates_with_stage_features_and_is_reported_together() {
    let ctx = ctx_empty();
    let mesh_sampler = with_count(entry(0, ShaderStages::TASK, sampler_type()), 2);
    let mesh_only = ctx_with(Features::EXPERIMENTAL_MESH_SHADER, DownlevelFlags::empty());
    let texture_only = ctx_with(Features::TEXTURE_BINDING_ARRAY, DownlevelFlags::empty());

    let both = Features::TEXTURE_BINDING_ARRAY.union(Features::EXPERIMENTAL_MESH_SHADER);
    expect_entry_err(
        &mesh_sampler,
        &ctx,
        BindGroupLayoutEntryError::MissingFeatures(both),
    );
    expect_entry_err(
        &mesh_sampler,
        &mesh_only,
        BindGroupLayoutEntryError::MissingFeatures(Features::TEXTURE_BINDING_ARRAY),
    );
    expect_entry_err(
        &mesh_sampler,
        &texture_only,
        BindGroupLayoutEntryError::MissingFeatures(Features::EXPERIMENTAL_MESH_SHADER),
    );
    expect_ok(&mesh_sampler, &ctx_with(both, DownlevelFlags::empty()));

    let ray_uniform = with_count(
        entry(0, ShaderStages::RAY_GENERATION, uniform_type()),
        2,
    );
    let ray_both = Features::BUFFER_BINDING_ARRAY
        .union(Features::EXPERIMENTAL_RAY_TRACING_PIPELINES);
    expect_entry_err(
        &ray_uniform,
        &ctx,
        BindGroupLayoutEntryError::MissingFeatures(ray_both),
    );
    expect_ok(&ray_uniform, &ctx_with(ray_both, DownlevelFlags::empty()));
}

#[test]
fn array_feature_missing_is_reported_before_downlevel_flags() {
    // Vertex read-write storage array with all features: only downlevel flags
    // can be missing.
    let full_features = ctx_with(all_features(), DownlevelFlags::empty());
    let e = with_count(entry(0, ShaderStages::VERTEX, storage_type(false)), 2);
    expect_entry_err(
        &e,
        &full_features,
        BindGroupLayoutEntryError::MissingDownlevelFlags(DownlevelFlags::VERTEX_STORAGE),
    );

    // With no features at all, the array features and the writable-storage
    // feature are all missing and reported in one error.
    let no_features = ctx_empty();
    let arrays = Features::BUFFER_BINDING_ARRAY
        .union(Features::STORAGE_RESOURCE_BINDING_ARRAY);
    let all_missing = arrays.union(Features::VERTEX_WRITABLE_STORAGE);
    expect_entry_err(
        &e,
        &no_features,
        BindGroupLayoutEntryError::MissingFeatures(all_missing),
    );

    // With the array features present but VERTEX_WRITABLE_STORAGE absent, only
    // the writable-storage feature is missing (feature error before the
    // VERTEX_STORAGE downlevel check).
    let arrays_only = ctx_with(arrays, DownlevelFlags::empty());
    expect_entry_err(
        &e,
        &arrays_only,
        BindGroupLayoutEntryError::MissingFeatures(Features::VERTEX_WRITABLE_STORAGE),
    );

    // With the features present, the remaining downlevel error is reported.
    expect_ok(
        &e,
        &ctx_with(all_features(), DownlevelFlags::VERTEX_STORAGE),
    );
}

// ---------------------------------------------------------------------------
// Unknown visibility
// ---------------------------------------------------------------------------

#[test]
fn unknown_visibility_bits_are_rejected() {
    let ctx = ctx_full();
    let cases = [
        ShaderStages::VERTEX.union(ShaderStages(1 << 9)),
        ShaderStages::COMPUTE.union(ShaderStages(1 << 31)),
        ShaderStages(1 << 31),
        ShaderStages(1 << 30),
    ];
    let mut i = 0;
    while i < cases.len() {
        let e = entry(0, cases[i], uniform_type());
        assert_eq!(
            check(&e, &ctx),
            Err(CreateBindGroupLayoutError::InvalidVisibility(cases[i]))
        );
        i += 1;
    }
}

#[test]
fn unknown_visibility_precedes_feature_and_downlevel_checks() {
    let invalid_visibility = ShaderStages::VERTEX.union(ShaderStages(1 << 31));

    // Unknown visibility wins over missing array feature.
    let sampler_array = with_count(entry(0, invalid_visibility, sampler_type()), 2);
    assert_eq!(
        check(&sampler_array, &ctx_empty()),
        Err(CreateBindGroupLayoutError::InvalidVisibility(invalid_visibility))
    );

    // Unknown visibility wins over missing vertex writable feature and
    // vertex-storage downlevel.
    let vertex_storage = entry(0, invalid_visibility, storage_type(false));
    assert_eq!(
        check(&vertex_storage, &ctx_empty()),
        Err(CreateBindGroupLayoutError::InvalidVisibility(invalid_visibility))
    );

    // Unknown visibility wins over missing mesh/ray features.
    let mesh_sampler = entry(0, invalid_visibility, sampler_type());
    assert_eq!(
        check(&mesh_sampler, &ctx_empty()),
        Err(CreateBindGroupLayoutError::InvalidVisibility(invalid_visibility))
    );

    // But the binding index limit and type-specific checks still precede it.
    let mut limits = Limits::defaults();
    limits.max_bindings_per_bind_group = 1;
    assert_eq!(
        check(
            &entry(1, invalid_visibility, uniform_type()),
            &ctx_limits(limits)
        ),
        Err(CreateBindGroupLayoutError::InvalidBindingIndex {
            binding: 1,
            maximum: 1,
        })
    );
}

// ---------------------------------------------------------------------------
// Mesh shader and ray tracing stage features
// ---------------------------------------------------------------------------

#[test]
fn task_and_mesh_visibility_require_mesh_shader_feature() {
    let empty = ctx_empty();
    let mesh_only = ctx_with(Features::EXPERIMENTAL_MESH_SHADER, DownlevelFlags::empty());
    let cases = [
        ShaderStages::TASK,
        ShaderStages::MESH,
        ShaderStages::TASK.union(ShaderStages::MESH),
        ShaderStages::TASK.union(ShaderStages::VERTEX),
        ShaderStages::MESH.union(ShaderStages::COMPUTE),
    ];
    let mut i = 0;
    while i < cases.len() {
        let e = entry(0, cases[i], uniform_type());
        expect_entry_err(
            &e,
            &empty,
            BindGroupLayoutEntryError::MissingFeatures(Features::EXPERIMENTAL_MESH_SHADER),
        );
        expect_ok(&e, &mesh_only);
        i += 1;
    }
}

#[test]
fn ray_stages_require_ray_tracing_pipelines_feature() {
    let empty = ctx_empty();
    let ray_only = ctx_with(
        Features::EXPERIMENTAL_RAY_TRACING_PIPELINES,
        DownlevelFlags::empty(),
    );
    let ray_query_only = ctx_with(Features::EXPERIMENTAL_RAY_QUERY, DownlevelFlags::empty());
    let mut i = 0;
    while i < RAY_STAGES.len() {
        let e = entry(0, RAY_STAGES[i], uniform_type());
        expect_entry_err(
            &e,
            &empty,
            BindGroupLayoutEntryError::MissingFeatures(
                Features::EXPERIMENTAL_RAY_TRACING_PIPELINES,
            ),
        );
        // RAY_QUERY by itself does not satisfy the pipeline stage requirement.
        expect_entry_err(
            &e,
            &ray_query_only,
            BindGroupLayoutEntryError::MissingFeatures(
                Features::EXPERIMENTAL_RAY_TRACING_PIPELINES,
            ),
        );
        expect_ok(&e, &ray_only);
        i += 1;
    }
}

#[test]
fn mesh_and_ray_feature_requirements_accumulate() {
    let visibility = ShaderStages::TASK.union(ShaderStages::RAY_GENERATION);
    let e = entry(0, visibility, uniform_type());
    let both = Features::EXPERIMENTAL_MESH_SHADER
        .union(Features::EXPERIMENTAL_RAY_TRACING_PIPELINES);
    expect_entry_err(
        &e,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(both),
    );
    expect_entry_err(
        &e,
        &ctx_with(Features::EXPERIMENTAL_MESH_SHADER, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(Features::EXPERIMENTAL_RAY_TRACING_PIPELINES),
    );
    expect_entry_err(
        &e,
        &ctx_with(
            Features::EXPERIMENTAL_RAY_TRACING_PIPELINES,
            DownlevelFlags::empty(),
        ),
        BindGroupLayoutEntryError::MissingFeatures(Features::EXPERIMENTAL_MESH_SHADER),
    );
    expect_ok(&e, &ctx_with(both, DownlevelFlags::empty()));

    // All four ray stages with TASK deduplicate the ray bit.
    let all_ray = ShaderStages::TASK.union(ShaderStages::RAY_GENERATION)
        .union(ShaderStages::ANY_HIT)
        .union(ShaderStages::CLOSEST_HIT)
        .union(ShaderStages::MISS);
    expect_entry_err(
        &entry(0, all_ray, sampler_type()),
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(both),
    );
}

// ---------------------------------------------------------------------------
// Vertex / fragment writable-storage rules
// ---------------------------------------------------------------------------

#[test]
fn vertex_read_only_storage_buffer_requires_vertex_storage_downlevel_only() {
    let e = entry(0, ShaderStages::VERTEX, storage_type(true));
    expect_entry_err(
        &e,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingDownlevelFlags(DownlevelFlags::VERTEX_STORAGE),
    );
    expect_ok(
        &e,
        &ctx_with(Features::empty(), DownlevelFlags::VERTEX_STORAGE),
    );
}

#[test]
fn vertex_read_write_storage_buffer_requires_feature_then_downlevel() {
    let e = entry(0, ShaderStages::VERTEX, storage_type(false));
    // Feature missing and downlevel missing: feature error wins.
    expect_entry_err(
        &e,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(Features::VERTEX_WRITABLE_STORAGE),
    );
    // Downlevel present but feature missing: still the feature error.
    expect_entry_err(
        &e,
        &ctx_with(Features::empty(), DownlevelFlags::VERTEX_STORAGE),
        BindGroupLayoutEntryError::MissingFeatures(Features::VERTEX_WRITABLE_STORAGE),
    );
    // Feature present but downlevel missing: downlevel error.
    expect_entry_err(
        &e,
        &ctx_with(
            Features::VERTEX_WRITABLE_STORAGE,
            DownlevelFlags::empty(),
        ),
        BindGroupLayoutEntryError::MissingDownlevelFlags(DownlevelFlags::VERTEX_STORAGE),
    );
    // Both present: valid.
    expect_ok(
        &e,
        &ctx_with(
            Features::VERTEX_WRITABLE_STORAGE,
            DownlevelFlags::VERTEX_STORAGE,
        ),
    );
}

#[test]
fn vertex_fragment_writable_storage_combines_features_and_downlevel() {
    let read_write = entry(
        0,
        ShaderStages::VERTEX_FRAGMENT,
        storage_type(false),
    );
    let features_only = ctx_with(all_features(), DownlevelFlags::empty());
    expect_entry_err(
        &read_write,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(Features::VERTEX_WRITABLE_STORAGE),
    );
    expect_entry_err(
        &read_write,
        &features_only,
        BindGroupLayoutEntryError::MissingDownlevelFlags(
            DownlevelFlags::VERTEX_STORAGE
                .union(DownlevelFlags::FRAGMENT_WRITABLE_STORAGE),
        ),
    );
    expect_entry_err(
        &read_write,
        &ctx_with(all_features(), DownlevelFlags::VERTEX_STORAGE),
        BindGroupLayoutEntryError::MissingDownlevelFlags(
            DownlevelFlags::FRAGMENT_WRITABLE_STORAGE,
        ),
    );
    expect_entry_err(
        &read_write,
        &ctx_with(all_features(), DownlevelFlags::FRAGMENT_WRITABLE_STORAGE),
        BindGroupLayoutEntryError::MissingDownlevelFlags(DownlevelFlags::VERTEX_STORAGE),
    );
    expect_ok(&read_write, &ctx_full());

    // Read-only storage in vertex+fragment is not writable: only the vertex
    // storage downlevel flag is needed; no feature is required.
    let read_only = entry(0, ShaderStages::VERTEX_FRAGMENT, storage_type(true));
    expect_entry_err(
        &read_only,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingDownlevelFlags(DownlevelFlags::VERTEX_STORAGE),
    );
    expect_ok(
        &read_only,
        &ctx_with(Features::empty(), DownlevelFlags::VERTEX_STORAGE),
    );
}

#[test]
fn fragment_only_writable_storage_buffer_requires_fragment_downlevel() {
    let read_write = entry(0, ShaderStages::FRAGMENT, storage_type(false));
    expect_entry_err(
        &read_write,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingDownlevelFlags(
            DownlevelFlags::FRAGMENT_WRITABLE_STORAGE,
        ),
    );
    // No VERTEX_WRITABLE_STORAGE feature is required for a fragment-only
    // binding.
    expect_ok(
        &read_write,
        &ctx_with(Features::empty(), DownlevelFlags::FRAGMENT_WRITABLE_STORAGE),
    );
    // VERTEX_STORAGE alone is not the fragment flag.
    expect_entry_err(
        &read_write,
        &ctx_with(Features::empty(), DownlevelFlags::VERTEX_STORAGE),
        BindGroupLayoutEntryError::MissingDownlevelFlags(
            DownlevelFlags::FRAGMENT_WRITABLE_STORAGE,
        ),
    );

    // Read-only storage in the fragment stage is not writable storage.
    let read_only = entry(0, ShaderStages::FRAGMENT, storage_type(true));
    expect_ok(&read_only, &ctx_empty());
}

#[test]
fn vertex_writable_storage_texture_requires_vertex_writable_storage_feature() {
    let write_only = entry(
        0,
        ShaderStages::VERTEX,
        storage_texture_type(
            StorageTextureAccess::WriteOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
    );
    expect_entry_err(
        &write_only,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(Features::VERTEX_WRITABLE_STORAGE),
    );
    // Storage textures never require the VERTEX_STORAGE buffer downlevel flag.
    expect_ok(
        &write_only,
        &ctx_with(Features::VERTEX_WRITABLE_STORAGE, DownlevelFlags::empty()),
    );

    let read_write = entry(
        0,
        ShaderStages::VERTEX,
        storage_texture_type(
            StorageTextureAccess::ReadWrite,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
    );
    expect_entry_err(
        &read_write,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(Features::VERTEX_WRITABLE_STORAGE),
    );

    // Atomic vertex storage texture: TEXTURE_ATOMIC present, writable feature
    // missing -> only VERTEX_WRITABLE_STORAGE is reported.
    let atomic = entry(
        0,
        ShaderStages::VERTEX,
        storage_texture_type(
            StorageTextureAccess::Atomic,
            TextureFormat::Rgba32Uint,
            TextureViewDimension::D2,
        ),
    );
    expect_entry_err(
        &atomic,
        &ctx_with(Features::TEXTURE_ATOMIC, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(Features::VERTEX_WRITABLE_STORAGE),
    );
    expect_ok(
        &atomic,
        &ctx_with(
            Features::TEXTURE_ATOMIC.union(Features::VERTEX_WRITABLE_STORAGE),
            DownlevelFlags::empty(),
        ),
    );

    // Read-only storage texture in the vertex stage is not writable storage.
    let read_only = entry(
        0,
        ShaderStages::VERTEX,
        storage_texture_type(
            StorageTextureAccess::ReadOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
    );
    expect_ok(&read_only, &ctx_empty());
}

#[test]
fn fragment_writable_storage_texture_requires_fragment_downlevel() {
    let write_only = entry(
        0,
        ShaderStages::FRAGMENT,
        storage_texture_type(
            StorageTextureAccess::WriteOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
    );
    expect_entry_err(
        &write_only,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingDownlevelFlags(
            DownlevelFlags::FRAGMENT_WRITABLE_STORAGE,
        ),
    );
    // No vertex feature is needed for a fragment-only binding.
    expect_ok(
        &write_only,
        &ctx_with(Features::empty(), DownlevelFlags::FRAGMENT_WRITABLE_STORAGE),
    );

    let read_write = entry(
        0,
        ShaderStages::FRAGMENT,
        storage_texture_type(
            StorageTextureAccess::ReadWrite,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
    );
    expect_entry_err(
        &read_write,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingDownlevelFlags(
            DownlevelFlags::FRAGMENT_WRITABLE_STORAGE,
        ),
    );

    let atomic = entry(
        0,
        ShaderStages::FRAGMENT,
        storage_texture_type(
            StorageTextureAccess::Atomic,
            TextureFormat::Rgba32Uint,
            TextureViewDimension::D2,
        ),
    );
    expect_entry_err(
        &atomic,
        &ctx_with(Features::TEXTURE_ATOMIC, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingDownlevelFlags(
            DownlevelFlags::FRAGMENT_WRITABLE_STORAGE,
        ),
    );
    expect_ok(
        &atomic,
        &ctx_with(
            Features::TEXTURE_ATOMIC,
            DownlevelFlags::FRAGMENT_WRITABLE_STORAGE,
        ),
    );

    // Read-only storage textures are not writable storage.
    let read_only = entry(
        0,
        ShaderStages::FRAGMENT,
        storage_texture_type(
            StorageTextureAccess::ReadOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
    );
    expect_ok(&read_only, &ctx_empty());
}

#[test]
fn writable_storage_stage_rules_apply_only_to_vertex_and_fragment() {
    // Mesh/task visibility does not trigger VERTEX_WRITABLE_STORAGE or
    // VERTEX_STORAGE, even for writable storage.
    let mesh_only = ctx_with(Features::EXPERIMENTAL_MESH_SHADER, DownlevelFlags::empty());
    let task_storage = entry(0, ShaderStages::TASK, storage_type(false));
    expect_entry_err(
        &task_storage,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(Features::EXPERIMENTAL_MESH_SHADER),
    );
    expect_ok(&task_storage, &mesh_only);

    let mesh_texture = entry(
        0,
        ShaderStages::MESH,
        storage_texture_type(
            StorageTextureAccess::WriteOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
    );
    expect_entry_err(
        &mesh_texture,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(Features::EXPERIMENTAL_MESH_SHADER),
    );
    expect_ok(&mesh_texture, &mesh_only);

    // Ray stages likewise do not trigger vertex/fragment writable storage
    // rules.
    let ray_only = ctx_with(
        Features::EXPERIMENTAL_RAY_TRACING_PIPELINES,
        DownlevelFlags::empty(),
    );
    let ray_texture = entry(
        0,
        ShaderStages::RAY_GENERATION,
        storage_texture_type(
            StorageTextureAccess::WriteOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
    );
    expect_entry_err(
        &ray_texture,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(Features::EXPERIMENTAL_RAY_TRACING_PIPELINES),
    );
    expect_ok(&ray_texture, &ray_only);
}

#[test]
fn vertex_and_mesh_visibility_accumulate_writable_and_mesh_requirements() {
    let e = entry(
        0,
        ShaderStages::VERTEX.union(ShaderStages::MESH),
        storage_texture_type(
            StorageTextureAccess::WriteOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
    );
    let both = Features::VERTEX_WRITABLE_STORAGE.union(Features::EXPERIMENTAL_MESH_SHADER);
    expect_entry_err(
        &e,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(both),
    );
    expect_entry_err(
        &e,
        &ctx_with(Features::VERTEX_WRITABLE_STORAGE, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(Features::EXPERIMENTAL_MESH_SHADER),
    );
    // No VERTEX_STORAGE downlevel flag: this is a storage texture, not a
    // storage buffer.
    expect_ok(&e, &ctx_with(both, DownlevelFlags::empty()));
}

#[test]
fn task_and_fragment_writable_texture_reports_feature_before_downlevel() {
    let e = entry(
        0,
        ShaderStages::TASK.union(ShaderStages::FRAGMENT),
        storage_texture_type(
            StorageTextureAccess::WriteOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
    );
    expect_entry_err(
        &e,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(Features::EXPERIMENTAL_MESH_SHADER),
    );
    expect_entry_err(
        &e,
        &ctx_with(Features::EXPERIMENTAL_MESH_SHADER, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingDownlevelFlags(
            DownlevelFlags::FRAGMENT_WRITABLE_STORAGE,
        ),
    );
    expect_ok(
        &e,
        &ctx_with(
            Features::EXPERIMENTAL_MESH_SHADER,
            DownlevelFlags::FRAGMENT_WRITABLE_STORAGE,
        ),
    );
}

// ---------------------------------------------------------------------------
// Whole-layout validation: duplicates and iteration order
// ---------------------------------------------------------------------------

#[test]
fn layout_with_no_entries_is_valid() {
    assert_eq!(validate_bind_group_layout(&[], &ctx_empty()), Ok(()));
    assert_eq!(validate_bind_group_layout(&[], &ctx_full()), Ok(()));
}

#[test]
fn layout_with_valid_entries_is_valid() {
    let ctx = ctx_full();
    // Note: a non-array uniform buffer cannot appear alongside the binding
    // array below; upstream's `validate_binding_arrays` rejects that mix
    // (`ContainsBothBindingArrayAndUniformBuffer`). The plain uniform buffer
    // that used to sit at binding 9 is therefore a sampled texture here; the
    // conflict tests live in the count-validator section at the bottom.
    let entries = [
        entry(5, ShaderStages::FRAGMENT, sampler_type()),
        with_count(entry(0, ShaderStages::COMPUTE, uniform_type()), 4),
        entry(3, ShaderStages::VERTEX, storage_type(false)),
        entry(
            9,
            ShaderStages::RAY_GENERATION,
            texture_type(float_filterable(), TextureViewDimension::D2, false),
        ),
        entry(
            2,
            ShaderStages::MESH,
            storage_texture_type(
                StorageTextureAccess::Atomic,
                TextureFormat::Rgba32Uint,
                TextureViewDimension::D2,
            ),
        ),
        entry(1, ShaderStages::NONE, sampler_type()),
    ];
    assert_eq!(validate_bind_group_layout(&entries, &ctx), Ok(()));
}

#[test]
fn duplicate_bindings_are_conflicts() {
    let ctx = ctx_full();
    // Same binding twice: the first repeat in slice order wins.
    let cases: [([u32; 3], u32); 4] = [
        ([0, 0, 1], 0),
        ([2, 1, 2], 2),
        ([1, 2, 1], 1),
        ([7, 7, 7], 7),
    ];
    let mut c = 0;
    while c < cases.len() {
        let bindings = cases[c].0;
        let expected = cases[c].1;
        let entries = [
            entry(bindings[0], ShaderStages::COMPUTE, uniform_type()),
            entry(bindings[1], ShaderStages::COMPUTE, sampler_type()),
            entry(bindings[2], ShaderStages::COMPUTE, sampler_type()),
        ];
        assert_eq!(
            validate_bind_group_layout(&entries, &ctx),
            Err(CreateBindGroupLayoutError::ConflictBinding(expected))
        );
        c += 1;
    }

    // The earliest duplicate in iteration order (not the smallest binding
    // index) is reported.
    let entries = [
        entry(1, ShaderStages::COMPUTE, uniform_type()),
        entry(2, ShaderStages::COMPUTE, uniform_type()),
        entry(1, ShaderStages::COMPUTE, uniform_type()),
        entry(2, ShaderStages::COMPUTE, uniform_type()),
    ];
    assert_eq!(
        validate_bind_group_layout(&entries, &ctx),
        Err(CreateBindGroupLayoutError::ConflictBinding(1))
    );
    let entries = [
        entry(2, ShaderStages::COMPUTE, uniform_type()),
        entry(1, ShaderStages::COMPUTE, uniform_type()),
        entry(2, ShaderStages::COMPUTE, uniform_type()),
        entry(1, ShaderStages::COMPUTE, uniform_type()),
    ];
    assert_eq!(
        validate_bind_group_layout(&entries, &ctx),
        Err(CreateBindGroupLayoutError::ConflictBinding(2))
    );
}

#[test]
fn duplicate_check_precedes_all_per_entry_validation() {
    // Second entry would be a multisampled filterable error, but the
    // duplicate binding conflicts first.
    let entries = [
        entry(1, ShaderStages::COMPUTE, uniform_type()),
        entry(
            1,
            ShaderStages::COMPUTE,
            texture_type(float_filterable(), TextureViewDimension::D2, true),
        ),
    ];
    assert_eq!(
        validate_bind_group_layout(&entries, &ctx_full()),
        Err(CreateBindGroupLayoutError::ConflictBinding(1))
    );

    // Even a binding index at/over the limit is reported as a conflict first,
    // because upstream builds the entry map before the per-entry loop.
    let mut limits = Limits::defaults();
    limits.max_bindings_per_bind_group = 1;
    let entries = [
        entry(1, ShaderStages::COMPUTE, uniform_type()),
        entry(1, ShaderStages::COMPUTE, sampler_type()),
    ];
    assert_eq!(
        validate_bind_group_layout(&entries, &ctx_limits(limits)),
        Err(CreateBindGroupLayoutError::ConflictBinding(1))
    );
}

#[test]
fn layout_entry_errors_are_returned_in_ascending_binding_order() {
    let ctx = ctx_full();
    // Binding 2 is checked before binding 5 regardless of slice order:
    // EntryMap sorts its keys (after dedup) and upstream iterates that map.
    let invalid_visibility = ShaderStages::VERTEX.union(ShaderStages(1 << 31));
    let entries = [
        entry(5, invalid_visibility, uniform_type()),
        entry(
            2,
            ShaderStages::COMPUTE,
            texture_type(float_filterable(), TextureViewDimension::D2, true),
        ),
    ];
    let expected_binding_2 = Err(CreateBindGroupLayoutError::Entry {
        binding: 2,
        error: BindGroupLayoutEntryError::SampleTypeFloatFilterableBindingMultisampled,
    });
    assert_eq!(
        validate_bind_group_layout(&entries, &ctx),
        expected_binding_2
    );
    let reversed = [entries[1], entries[0]];
    assert_eq!(
        validate_bind_group_layout(&reversed, &ctx),
        expected_binding_2
    );

    // The binding-index limit is likewise ordered by binding number: a
    // higher-index invalid visibility does not mask a lower-index binding
    // that exceeds `max_bindings_per_bind_group`.
    let mut limits = Limits::defaults();
    limits.max_bindings_per_bind_group = 4;
    let entries = [
        entry(5, invalid_visibility, uniform_type()),
        entry(4, ShaderStages::COMPUTE, uniform_type()),
    ];
    assert_eq!(
        validate_bind_group_layout(&entries, &ctx_limits(limits.clone())),
        Err(CreateBindGroupLayoutError::InvalidBindingIndex {
            binding: 4,
            maximum: 4,
        })
    );
    let reversed = [entries[1], entries[0]];
    assert_eq!(
        validate_bind_group_layout(&reversed, &ctx_limits(limits)),
        Err(CreateBindGroupLayoutError::InvalidBindingIndex {
            binding: 4,
            maximum: 4,
        })
    );
}

#[test]
fn layout_mixed_type_errors_follow_ascending_binding_order() {
    let ctx = ctx_empty();
    let bad_storage = entry(
        0,
        ShaderStages::COMPUTE,
        storage_texture_type(
            StorageTextureAccess::ReadWrite,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::Cube,
        ),
    );
    let bad_mesh = entry(1, ShaderStages::MESH, sampler_type());
    let entries = [bad_storage, bad_mesh];
    assert_eq!(
        validate_bind_group_layout(&entries, &ctx),
        Err(CreateBindGroupLayoutError::Entry {
            binding: 0,
            error: BindGroupLayoutEntryError::StorageTextureCube,
        })
    );
    // Reversing the input must not change which error wins: binding 0 is
    // still checked first because EntryMap iterates sorted keys.
    let reversed = [bad_mesh, bad_storage];
    assert_eq!(
        validate_bind_group_layout(&reversed, &ctx),
        Err(CreateBindGroupLayoutError::Entry {
            binding: 0,
            error: BindGroupLayoutEntryError::StorageTextureCube,
        })
    );

    // With only the mesh entry present, its own feature error is reported.
    assert_eq!(
        validate_bind_group_layout(&[bad_mesh], &ctx),
        Err(CreateBindGroupLayoutError::Entry {
            binding: 1,
            error: BindGroupLayoutEntryError::MissingFeatures(Features::EXPERIMENTAL_MESH_SHADER),
        })
    );
}

// ---------------------------------------------------------------------------
// Dynamic offsets
// ---------------------------------------------------------------------------

fn dynamic_data(
    binding_idx: u32,
    buffer_size: u64,
    range_start: u64,
    range_end: u64,
    maximum_dynamic_offset: u64,
    binding_type: BufferBindingType,
) -> BindGroupDynamicBindingData {
    BindGroupDynamicBindingData {
        binding_idx,
        buffer_size,
        binding_range_start: range_start,
        binding_range_end: range_end,
        maximum_dynamic_offset,
        binding_type,
    }
}

fn limits_with_alignments(uniform: u32, storage: u32) -> Limits {
    let mut limits = Limits::defaults();
    limits.min_uniform_buffer_offset_alignment = uniform;
    limits.min_storage_buffer_offset_alignment = storage;
    limits
}

#[test]
fn dynamic_empty_offsets_and_data_are_valid() {
    let limits = Limits::defaults();
    assert_eq!(validate_dynamic_bindings(0, &[], &[], &limits), Ok(()));
    assert_eq!(validate_dynamic_bindings(7, &[], &[], &limits), Ok(()));
    // Custom (even zero) alignments cannot matter when there is no binding.
    assert_eq!(
        validate_dynamic_bindings(0, &[], &[], &limits_with_alignments(0, 0)),
        Ok(())
    );
}

#[test]
fn dynamic_count_mismatch_reports_expected_and_actual() {
    let limits = Limits::defaults();
    let one = [dynamic_data(
        2,
        4096,
        256,
        512,
        3584,
        BufferBindingType::Uniform,
    )];
    let two = [
        dynamic_data(2, 4096, 256, 512, 3584, BufferBindingType::Uniform),
        dynamic_data(3, 4096, 256, 512, 3584, BufferBindingType::Uniform),
    ];

    assert_eq!(
        validate_dynamic_bindings(3, &[0], &[], &limits),
        Err(BindError::MismatchedDynamicOffsetCount {
            group: 3,
            expected: 0,
            actual: 1,
        })
    );
    assert_eq!(
        validate_dynamic_bindings(3, &[], &one, &limits),
        Err(BindError::MismatchedDynamicOffsetCount {
            group: 3,
            expected: 1,
            actual: 0,
        })
    );
    assert_eq!(
        validate_dynamic_bindings(3, &[0], &two, &limits),
        Err(BindError::MismatchedDynamicOffsetCount {
            group: 3,
            expected: 2,
            actual: 1,
        })
    );
    assert_eq!(
        validate_dynamic_bindings(3, &[0, 0, 0], &two, &limits),
        Err(BindError::MismatchedDynamicOffsetCount {
            group: 3,
            expected: 2,
            actual: 3,
        })
    );
    assert_eq!(
        validate_dynamic_bindings(0, &[0, 0], &[], &limits),
        Err(BindError::MismatchedDynamicOffsetCount {
            group: 0,
            expected: 0,
            actual: 2,
        })
    );
}

#[test]
fn dynamic_count_mismatch_precedes_alignment_and_bounds() {
    let limits = Limits::defaults();
    let data = [
        dynamic_data(
            0,
            1024,
            0,
            256,
            768,
            BufferBindingType::Uniform,
        ),
        dynamic_data(
            1,
            1024,
            0,
            256,
            768,
            BufferBindingType::Storage { read_only: false },
        ),
    ];
    // First supplied offset is unaligned and the second would be out of
    // bounds, but the count is wrong so that error wins.
    assert_eq!(
        validate_dynamic_bindings(1, &[1], &data, &limits),
        Err(BindError::MismatchedDynamicOffsetCount {
            group: 1,
            expected: 2,
            actual: 1,
        })
    );
    assert_eq!(
        validate_dynamic_bindings(1, &[1, 2048, 3], &data, &limits),
        Err(BindError::MismatchedDynamicOffsetCount {
            group: 1,
            expected: 2,
            actual: 3,
        })
    );
}

#[test]
fn dynamic_uniform_alignment_uses_uniform_limit_and_payload() {
    let limits = Limits::defaults(); // uniform alignment 256
    let data = [dynamic_data(
        7,
        4096,
        256,
        1024,
        3072,
        BufferBindingType::Uniform,
    )];
    assert_eq!(
        validate_dynamic_bindings(3, &[128], &data, &limits),
        Err(BindError::UnalignedDynamicBinding {
            group: 3,
            binding: 7,
            idx: 0,
            offset: 128,
            alignment: 256,
            limit_name: "min_uniform_buffer_offset_alignment",
        })
    );
    assert_eq!(
        validate_dynamic_bindings(3, &[255], &data, &limits),
        Err(BindError::UnalignedDynamicBinding {
            group: 3,
            binding: 7,
            idx: 0,
            offset: 255,
            alignment: 256,
            limit_name: "min_uniform_buffer_offset_alignment",
        })
    );
    assert_eq!(
        validate_dynamic_bindings(3, &[1], &data, &limits),
        Err(BindError::UnalignedDynamicBinding {
            group: 3,
            binding: 7,
            idx: 0,
            offset: 1,
            alignment: 256,
            limit_name: "min_uniform_buffer_offset_alignment",
        })
    );
    // Aligned offsets within the bound are accepted.
    assert_eq!(validate_dynamic_bindings(3, &[0], &data, &limits), Ok(()));
    assert_eq!(validate_dynamic_bindings(3, &[256], &data, &limits), Ok(()));
}

#[test]
fn dynamic_storage_alignment_uses_storage_limit_for_both_flavours() {
    let limits = Limits::defaults(); // storage alignment 256
    let read_only_values = [true, false];
    let mut i = 0;
    while i < read_only_values.len() {
        let data = [dynamic_data(
            4,
            8192,
            512,
            2048,
            6144,
            BufferBindingType::Storage {
                read_only: read_only_values[i],
            },
        )];
        assert_eq!(
            validate_dynamic_bindings(2, &[128], &data, &limits),
            Err(BindError::UnalignedDynamicBinding {
                group: 2,
                binding: 4,
                idx: 0,
                offset: 128,
                alignment: 256,
                limit_name: "min_storage_buffer_offset_alignment",
            })
        );
        assert_eq!(validate_dynamic_bindings(2, &[0], &data, &limits), Ok(()));
        assert_eq!(
            validate_dynamic_bindings(2, &[256], &data, &limits),
            Ok(())
        );
        i += 1;
    }
}

#[test]
fn dynamic_alignment_uses_configured_limits_per_binding_type() {
    // Uniform alignment 64, storage alignment 128.
    let limits = limits_with_alignments(64, 128);
    let uniform = [dynamic_data(
        1,
        4096,
        0,
        512,
        3584,
        BufferBindingType::Uniform,
    )];
    let storage = [dynamic_data(
        2,
        4096,
        0,
        512,
        3584,
        BufferBindingType::Storage { read_only: true },
    )];

    assert_eq!(
        validate_dynamic_bindings(0, &[64], &uniform, &limits),
        Ok(())
    );
    assert_eq!(
        validate_dynamic_bindings(0, &[32], &uniform, &limits),
        Err(BindError::UnalignedDynamicBinding {
            group: 0,
            binding: 1,
            idx: 0,
            offset: 32,
            alignment: 64,
            limit_name: "min_uniform_buffer_offset_alignment",
        })
    );
    assert_eq!(
        validate_dynamic_bindings(0, &[128], &storage, &limits),
        Ok(())
    );
    assert_eq!(
        validate_dynamic_bindings(0, &[64], &storage, &limits),
        Err(BindError::UnalignedDynamicBinding {
            group: 0,
            binding: 2,
            idx: 0,
            offset: 64,
            alignment: 128,
            limit_name: "min_storage_buffer_offset_alignment",
        })
    );

    // One binding type's alignment does not satisfy the other.
    assert_eq!(
        validate_dynamic_bindings(0, &[128], &uniform, &limits),
        Ok(())
    );
    let narrow = limits_with_alignments(256, 64);
    assert_eq!(
        validate_dynamic_bindings(0, &[64], &uniform, &narrow),
        Err(BindError::UnalignedDynamicBinding {
            group: 0,
            binding: 1,
            idx: 0,
            offset: 64,
            alignment: 256,
            limit_name: "min_uniform_buffer_offset_alignment",
        })
    );
    assert_eq!(
        validate_dynamic_bindings(0, &[64], &storage, &narrow),
        Ok(())
    );
}

#[test]
fn dynamic_offset_equal_to_maximum_is_allowed() {
    // Alignment 1 so every offset reaches the bounds check.
    let limits = limits_with_alignments(1, 1);
    let data = [dynamic_data(
        0,
        2048,
        512,
        1024,
        1024,
        BufferBindingType::Storage { read_only: false },
    )];
    assert_eq!(
        validate_dynamic_bindings(0, &[1024], &data, &limits),
        Ok(())
    );
    assert_eq!(
        validate_dynamic_bindings(0, &[1023], &data, &limits),
        Ok(())
    );
    assert_eq!(
        validate_dynamic_bindings(0, &[1025], &data, &limits),
        Err(BindError::DynamicBindingOutOfBounds {
            group: 0,
            binding: 0,
            idx: 0,
            offset: 1025,
            buffer_size: 2048,
            binding_range_start: 512,
            binding_range_end: 1024,
            maximum_dynamic_offset: 1024,
        })
    );
}

#[test]
fn dynamic_bounds_check_is_strictly_greater_than_maximum() {
    let limits = limits_with_alignments(1, 1);
    let data = [dynamic_data(
        5,
        1000,
        100,
        900,
        100,
        BufferBindingType::Uniform,
    )];
    assert_eq!(validate_dynamic_bindings(4, &[100], &data, &limits), Ok(()));
    assert_eq!(validate_dynamic_bindings(4, &[0], &data, &limits), Ok(()));
    assert_eq!(
        validate_dynamic_bindings(4, &[101], &data, &limits),
        Err(BindError::DynamicBindingOutOfBounds {
            group: 4,
            binding: 5,
            idx: 0,
            offset: 101,
            buffer_size: 1000,
            binding_range_start: 100,
            binding_range_end: 900,
            maximum_dynamic_offset: 100,
        })
    );
}

#[test]
fn dynamic_alignment_is_checked_before_bounds() {
    let limits = Limits::defaults(); // alignment 256
    let data = [dynamic_data(
        6,
        1024,
        256,
        512,
        512,
        BufferBindingType::Uniform,
    )];
    // Unaligned and out of bounds: alignment wins.
    assert_eq!(
        validate_dynamic_bindings(1, &[640], &data, &limits),
        Err(BindError::UnalignedDynamicBinding {
            group: 1,
            binding: 6,
            idx: 0,
            offset: 640,
            alignment: 256,
            limit_name: "min_uniform_buffer_offset_alignment",
        })
    );
    // Aligned and just over the maximum: bounds error.
    assert_eq!(
        validate_dynamic_bindings(1, &[1024], &data, &limits),
        Err(BindError::DynamicBindingOutOfBounds {
            group: 1,
            binding: 6,
            idx: 0,
            offset: 1024,
            buffer_size: 1024,
            binding_range_start: 256,
            binding_range_end: 512,
            maximum_dynamic_offset: 512,
        })
    );
}

#[test]
fn dynamic_out_of_bounds_payload_uses_full_offsets_and_range() {
    let limits = Limits::defaults(); // alignment 256
    let data = [dynamic_data(
        11,
        4096,
        256,
        1024,
        3072,
        BufferBindingType::Storage { read_only: true },
    )];
    // Exactly at the maximum: accepted.
    assert_eq!(
        validate_dynamic_bindings(9, &[3072], &data, &limits),
        Ok(())
    );
    // One alignment unit (256) past the maximum: out of bounds.
    assert_eq!(
        validate_dynamic_bindings(9, &[3328], &data, &limits),
        Err(BindError::DynamicBindingOutOfBounds {
            group: 9,
            binding: 11,
            idx: 0,
            offset: 3328,
            buffer_size: 4096,
            binding_range_start: 256,
            binding_range_end: 1024,
            maximum_dynamic_offset: 3072,
        })
    );
    // offset == buffer_size is still an out-of-bounds dynamic offset when
    // maximum_dynamic_offset is smaller.
    assert_eq!(
        validate_dynamic_bindings(9, &[4096], &data, &limits),
        Err(BindError::DynamicBindingOutOfBounds {
            group: 9,
            binding: 11,
            idx: 0,
            offset: 4096,
            buffer_size: 4096,
            binding_range_start: 256,
            binding_range_end: 1024,
            maximum_dynamic_offset: 3072,
        })
    );
}

#[test]
fn dynamic_second_entry_error_reports_its_index_and_binding() {
    let limits = Limits::defaults(); // alignment 256
    let data = [
        dynamic_data(
            3,
            4096,
            0,
            256,
            3840,
            BufferBindingType::Uniform,
        ),
        dynamic_data(
            9,
            8192,
            512,
            1024,
            7168,
            BufferBindingType::Storage { read_only: false },
        ),
    ];
    // First offset is fine, second is unaligned.
    assert_eq!(
        validate_dynamic_bindings(2, &[0, 128], &data, &limits),
        Err(BindError::UnalignedDynamicBinding {
            group: 2,
            binding: 9,
            idx: 1,
            offset: 128,
            alignment: 256,
            limit_name: "min_storage_buffer_offset_alignment",
        })
    );
    // First offset is out of bounds, second would be unaligned: the first
    // binding's error wins because entries are checked in order.
    assert_eq!(
        validate_dynamic_bindings(2, &[3840 + 256, 128], &data, &limits),
        Err(BindError::DynamicBindingOutOfBounds {
            group: 2,
            binding: 3,
            idx: 0,
            offset: 4096,
            buffer_size: 4096,
            binding_range_start: 0,
            binding_range_end: 256,
            maximum_dynamic_offset: 3840,
        })
    );
}

#[test]
fn dynamic_entries_are_processed_in_supplied_order_without_sorting() {
    // Upstream's data is sorted by binding index as an invariant; this
    // function zips in supplied order and reports the position as `idx`.
    let limits = Limits::defaults();
    let data = [
        dynamic_data(
            9,
            4096,
            0,
            256,
            3840,
            BufferBindingType::Uniform,
        ),
        dynamic_data(
            3,
            4096,
            0,
            256,
            3840,
            BufferBindingType::Storage { read_only: true },
        ),
    ];
    assert_eq!(
        validate_dynamic_bindings(0, &[0, 128], &data, &limits),
        Err(BindError::UnalignedDynamicBinding {
            group: 0,
            binding: 3,
            idx: 1,
            offset: 128,
            alignment: 256,
            limit_name: "min_storage_buffer_offset_alignment",
        })
    );
    // Both aligned: OK regardless of the binding indices' order.
    assert_eq!(
        validate_dynamic_bindings(0, &[256, 512], &data, &limits),
        Ok(())
    );
}

#[test]
fn dynamic_zero_alignment_limit_matches_is_multiple_of_semantics() {
    // A degenerate zero alignment limit behaves like u64::is_multiple_of:
    // only offset 0 counts as aligned.
    let limits = limits_with_alignments(0, 0);
    let data = [
        dynamic_data(
            0,
            4096,
            0,
            256,
            3840,
            BufferBindingType::Uniform,
        ),
        dynamic_data(
            1,
            4096,
            0,
            256,
            3840,
            BufferBindingType::Storage { read_only: true },
        ),
    ];
    assert_eq!(validate_dynamic_bindings(0, &[0, 0], &data, &limits), Ok(()));
    assert_eq!(
        validate_dynamic_bindings(0, &[1, 0], &data, &limits),
        Err(BindError::UnalignedDynamicBinding {
            group: 0,
            binding: 0,
            idx: 0,
            offset: 1,
            alignment: 0,
            limit_name: "min_uniform_buffer_offset_alignment",
        })
    );
    assert_eq!(
        validate_dynamic_bindings(0, &[0, 1], &data, &limits),
        Err(BindError::UnalignedDynamicBinding {
            group: 0,
            binding: 1,
            idx: 1,
            offset: 1,
            alignment: 0,
            limit_name: "min_storage_buffer_offset_alignment",
        })
    );
}

#[test]
fn dynamic_u32_offset_boundary_is_handled_as_u64() {
    let mut limits = Limits::defaults();
    limits.min_uniform_buffer_offset_alignment = 1;
    limits.min_storage_buffer_offset_alignment = 1;
    let max_u32 = u32::MAX as u64;

    // Offset == u32::MAX, maximum == u32::MAX: accepted.
    let data = [dynamic_data(
        0,
        1u64 << 33,
        0,
        1u64 << 32,
        max_u32,
        BufferBindingType::Uniform,
    )];
    let offsets: [DynamicOffset; 1] = [u32::MAX];
    assert_eq!(
        validate_dynamic_bindings(0, &offsets, &data, &limits),
        Ok(())
    );

    // Same offset with maximum one less: out of bounds, offset preserved as
    // u32::MAX in the error.
    let data = [dynamic_data(
        0,
        1u64 << 33,
        0,
        1u64 << 32,
        max_u32 - 1,
        BufferBindingType::Uniform,
    )];
    assert_eq!(
        validate_dynamic_bindings(0, &offsets, &data, &limits),
        Err(BindError::DynamicBindingOutOfBounds {
            group: 0,
            binding: 0,
            idx: 0,
            offset: u32::MAX,
            buffer_size: 1u64 << 33,
            binding_range_start: 0,
            binding_range_end: 1u64 << 32,
            maximum_dynamic_offset: max_u32 - 1,
        })
    );
}

// ---------------------------------------------------------------------------
// Oracle: WebGPU ShaderStages bits against wgpu-types 31.0.1
// ---------------------------------------------------------------------------

#[test]
fn webgpu_shader_stage_bits_match_wgpu_types_oracle() {
    let webgpu_pairs: [(ShaderStages, wgpu_types::ShaderStages); 5] = [
        (ShaderStages::NONE, wgpu_types::ShaderStages::NONE),
        (ShaderStages::VERTEX, wgpu_types::ShaderStages::VERTEX),
        (ShaderStages::FRAGMENT, wgpu_types::ShaderStages::FRAGMENT),
        (ShaderStages::COMPUTE, wgpu_types::ShaderStages::COMPUTE),
        (
            ShaderStages::VERTEX_FRAGMENT,
            wgpu_types::ShaderStages::VERTEX | wgpu_types::ShaderStages::FRAGMENT,
        ),
    ];
    let mut i = 0;
    while i < webgpu_pairs.len() {
        let (ours, theirs) = webgpu_pairs[i];
        // Upstream's ShaderStages is a two-word bitset: word 0 is the WebGPU
        // word whose encoding our single u32 keeps unchanged.
        assert_eq!(ours.bits(), theirs.bits().0[0]);
        i += 1;
    }

    // Upstream keeps the six native stages in word 1, one distinct bit each
    // (TASK=bit 0 ... MISS=bit 5). This port uses a documented port-local
    // single-word encoding; the two encodings are different by design.
    let native_upstream = [
        wgpu_types::ShaderStages::TASK,
        wgpu_types::ShaderStages::MESH,
        wgpu_types::ShaderStages::RAY_GENERATION,
        wgpu_types::ShaderStages::ANY_HIT,
        wgpu_types::ShaderStages::CLOSEST_HIT,
        wgpu_types::ShaderStages::MISS,
    ];
    let native_ours = [
        ShaderStages::TASK,
        ShaderStages::MESH,
        ShaderStages::RAY_GENERATION,
        ShaderStages::ANY_HIT,
        ShaderStages::CLOSEST_HIT,
        ShaderStages::MISS,
    ];
    let mut i = 0;
    while i < native_upstream.len() {
        assert_eq!(native_upstream[i].bits().0[0], 0);
        assert_eq!(native_upstream[i].bits().0[1], 1 << i);
        assert_eq!(native_ours[i].bits(), 1 << (i + 3));
        i += 1;
    }
}

// ===========================================================================
// Acceleration-structure bindings
// ===========================================================================

#[test]
fn acceleration_structure_requires_either_ray_feature() {
    let e = entry(0, ShaderStages::COMPUTE, accel_type(false));
    let both = Features::EXPERIMENTAL_RAY_QUERY
        .union(Features::EXPERIMENTAL_RAY_TRACING_PIPELINES);

    // Neither ray feature: the port reports both missing bits (documented
    // deviation from upstream's last-attempt payload; same as buffer.rs).
    expect_entry_err(
        &e,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(both),
    );
    // Unrelated features, including the vertex-return feature on its own, do
    // not satisfy the acceleration-structure gate.
    expect_entry_err(
        &e,
        &ctx_with(Features::TEXTURE_BINDING_ARRAY, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(both),
    );
    expect_entry_err(
        &e,
        &ctx_with(
            Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN,
            DownlevelFlags::empty(),
        ),
        BindGroupLayoutEntryError::MissingFeatures(both),
    );

    // Either ray feature alone is enough.
    expect_ok(
        &e,
        &ctx_with(Features::EXPERIMENTAL_RAY_QUERY, DownlevelFlags::empty()),
    );
    expect_ok(
        &e,
        &ctx_with(
            Features::EXPERIMENTAL_RAY_TRACING_PIPELINES,
            DownlevelFlags::empty(),
        ),
    );
    expect_ok(&e, &ctx_with(both, DownlevelFlags::empty()));
}

#[test]
fn acceleration_structure_vertex_return_requires_hit_vertex_return() {
    let plain = entry(0, ShaderStages::COMPUTE, accel_type(false));
    let vr = entry(0, ShaderStages::COMPUTE, accel_type(true));
    let rq = Features::EXPERIMENTAL_RAY_QUERY;
    let rt = Features::EXPERIMENTAL_RAY_TRACING_PIPELINES;
    let hit = Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN;

    expect_ok(&plain, &ctx_with(rq, DownlevelFlags::empty()));
    expect_ok(&plain, &ctx_with(rt, DownlevelFlags::empty()));
    expect_ok(&plain, &ctx_with(rq.union(hit), DownlevelFlags::empty()));
    expect_ok(&plain, &ctx_with(rt.union(hit), DownlevelFlags::empty()));

    // vertex_return requires the hit-vertex-return feature, whichever ray
    // gate feature satisfied the acceleration-structure requirement.
    expect_entry_err(
        &vr,
        &ctx_with(rq, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(hit),
    );
    expect_entry_err(
        &vr,
        &ctx_with(rt, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(hit),
    );
    expect_ok(&vr, &ctx_with(rq.union(hit), DownlevelFlags::empty()));
    expect_ok(&vr, &ctx_with(rt.union(hit), DownlevelFlags::empty()));
    expect_ok(
        &vr,
        &ctx_with(rq.union(rt).union(hit), DownlevelFlags::empty()),
    );
}

#[test]
fn acceleration_structure_gate_precedes_vertex_return_count_and_visibility() {
    let both = Features::EXPERIMENTAL_RAY_QUERY
        .union(Features::EXPERIMENTAL_RAY_TRACING_PIPELINES);
    let rq = Features::EXPERIMENTAL_RAY_QUERY;
    let hit = Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN;
    let as_array = Features::ACCELERATION_STRUCTURE_BINDING_ARRAY;

    // Everything else is wrong: neither ray feature, vertex_return missing
    // its feature, count set (missing array feature) and unknown visibility.
    let bad = with_count(
        entry(0, ShaderStages(1 << 31), accel_type(true)),
        2,
    );
    // 1. acceleration-structure gate wins over everything below.
    expect_entry_err(
        &bad,
        &ctx_with(hit, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(both),
    );
    // 2. with a ray gate feature present, vertex_return's feature check is
    //    still inside the `ty` match and precedes count/visibility.
    expect_entry_err(
        &bad,
        &ctx_with(rq, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(hit),
    );
    // 3. with both early gates satisfied, count adds the array feature and
    //    then unknown visibility is rejected before the final feature check.
    assert_eq!(
        check(&bad, &ctx_with(rq.union(hit), DownlevelFlags::empty())),
        Err(CreateBindGroupLayoutError::InvalidVisibility(ShaderStages(
            1 << 31
        )))
    );
    // 4. With valid visibility the missing array feature is the final error.
    let vr_count = with_count(entry(0, ShaderStages::COMPUTE, accel_type(true)), 2);
    expect_entry_err(
        &vr_count,
        &ctx_with(rq.union(hit), DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(as_array),
    );

    // The binding-index limit is the one check before the ty match.
    let mut limits = permissive_count_limits();
    limits.max_bindings_per_bind_group = 1;
    assert_eq!(
        check(
            &entry(1, ShaderStages::COMPUTE, accel_type(true)),
            &ctx_with_limits(Features::empty(), DownlevelFlags::empty(), limits),
        ),
        Err(CreateBindGroupLayoutError::InvalidBindingIndex {
            binding: 1,
            maximum: 1,
        })
    );
}

#[test]
fn acceleration_structure_array_feature_and_stage_accumulation() {
    let rq = Features::EXPERIMENTAL_RAY_QUERY;
    let hit = Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN;
    let mesh = Features::EXPERIMENTAL_MESH_SHADER;
    let ray_pipelines = Features::EXPERIMENTAL_RAY_TRACING_PIPELINES;
    let as_array = Features::ACCELERATION_STRUCTURE_BINDING_ARRAY;

    let array = with_count(entry(0, ShaderStages::COMPUTE, accel_type(false)), 2);
    expect_entry_err(
        &array,
        &ctx_with(rq, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(as_array),
    );
    expect_ok(
        &array,
        &ctx_with(rq.union(as_array), DownlevelFlags::empty()),
    );
    // Some(1) and Some(0) are both arrays.
    expect_entry_err(
        &with_count(entry(0, ShaderStages::COMPUTE, accel_type(false)), 1),
        &ctx_with(rq, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(as_array),
    );
    expect_entry_err(
        &with_count(entry(0, ShaderStages::COMPUTE, accel_type(false)), 0),
        &ctx_with(rq, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(as_array),
    );
    // No count: the array feature is not required.
    expect_ok(
        &entry(0, ShaderStages::COMPUTE, accel_type(false)),
        &ctx_with(rq, DownlevelFlags::empty()),
    );

    // The array feature accumulates with visibility-required features into one
    // MissingFeatures error.
    let ray_array = with_count(
        entry(0, ShaderStages::RAY_GENERATION, accel_type(false)),
        2,
    );
    expect_entry_err(
        &ray_array,
        &ctx_with(rq, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(as_array.union(ray_pipelines)),
    );
    expect_ok(
        &ray_array,
        &ctx_with(
            rq.union(as_array).union(ray_pipelines),
            DownlevelFlags::empty(),
        ),
    );
    let task_array = with_count(entry(0, ShaderStages::TASK, accel_type(false)), 2);
    expect_entry_err(
        &task_array,
        &ctx_with(rq, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(as_array.union(mesh)),
    );
    // TASK visibility adds EXPERIMENTAL_MESH_SHADER to the array feature.
    expect_ok(
        &task_array,
        &ctx_with(rq.union(as_array).union(mesh), DownlevelFlags::empty()),
    );

    // vertex_return's early feature check precedes the count's array feature.
    let vr_array = with_count(entry(0, ShaderStages::COMPUTE, accel_type(true)), 2);
    expect_entry_err(
        &vr_array,
        &ctx_with(rq, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(hit),
    );
    expect_ok(
        &vr_array,
        &ctx_with(rq.union(hit).union(as_array), DownlevelFlags::empty()),
    );
}

// ===========================================================================
// External-texture bindings
// ===========================================================================

#[test]
fn external_texture_requires_external_texture_feature() {
    let e = entry(0, ShaderStages::COMPUTE, external_texture_type());
    expect_entry_err(
        &e,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(Features::EXTERNAL_TEXTURE),
    );
    // Unrelated ray/array features do not satisfy the gate.
    expect_entry_err(
        &e,
        &ctx_with(
            Features::EXPERIMENTAL_RAY_QUERY
                .union(Features::EXPERIMENTAL_RAY_TRACING_PIPELINES)
                .union(Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN)
                .union(Features::TEXTURE_BINDING_ARRAY),
            DownlevelFlags::empty(),
        ),
        BindGroupLayoutEntryError::MissingFeatures(Features::EXTERNAL_TEXTURE),
    );
    expect_ok(
        &e,
        &ctx_with(Features::EXTERNAL_TEXTURE, DownlevelFlags::empty()),
    );

    let visibilities = [
        ShaderStages::NONE,
        ShaderStages::VERTEX,
        ShaderStages::FRAGMENT,
        ShaderStages::VERTEX_FRAGMENT,
        ShaderStages::COMPUTE,
    ];
    let mut i = 0;
    while i < visibilities.len() {
        expect_ok(
            &entry(0, visibilities[i], external_texture_type()),
            &ctx_with(Features::EXTERNAL_TEXTURE, DownlevelFlags::empty()),
        );
        i += 1;
    }
}

#[test]
fn external_texture_count_is_array_unsupported_after_the_feature_gate() {
    let ext = Features::EXTERNAL_TEXTURE;
    let arr1 = with_count(entry(0, ShaderStages::COMPUTE, external_texture_type()), 1);
    let arr0 = with_count(entry(0, ShaderStages::COMPUTE, external_texture_type()), 0);
    expect_entry_err(
        &arr1,
        &ctx_with(ext, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::ArrayUnsupported,
    );
    expect_entry_err(
        &arr0,
        &ctx_with(ext, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::ArrayUnsupported,
    );
    // The feature gate precedes the count check.
    expect_entry_err(
        &arr1,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(ext),
    );

    // The count check precedes unknown visibility and mesh/ray accumulation.
    let arr_bad_vis = with_count(
        entry(0, ShaderStages(1 << 31), external_texture_type()),
        2,
    );
    expect_entry_err(
        &arr_bad_vis,
        &ctx_with(ext, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::ArrayUnsupported,
    );
    expect_entry_err(
        &arr_bad_vis,
        &ctx_empty(),
        BindGroupLayoutEntryError::MissingFeatures(ext),
    );
    expect_entry_err(
        &with_count(entry(0, ShaderStages::TASK, external_texture_type()), 2),
        &ctx_with(ext, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::ArrayUnsupported,
    );
    expect_entry_err(
        &with_count(
            entry(0, ShaderStages::RAY_GENERATION, external_texture_type()),
            2,
        ),
        &ctx_with(ext, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::ArrayUnsupported,
    );

    // Without a count, the same entry reaches the visibility check.
    assert_eq!(
        check(
            &entry(0, ShaderStages(1 << 31), external_texture_type()),
            &ctx_with(ext, DownlevelFlags::empty()),
        ),
        Err(CreateBindGroupLayoutError::InvalidVisibility(ShaderStages(
            1 << 31
        )))
    );
}

#[test]
fn external_texture_visibility_uses_existing_stage_and_feature_rules() {
    let ext = Features::EXTERNAL_TEXTURE;
    expect_ok(
        &entry(0, ShaderStages::VERTEX_FRAGMENT, external_texture_type()),
        &ctx_with(ext, DownlevelFlags::empty()),
    );
    // External textures are not writable storage and not storage buffers, so
    // VERTEX requires neither VERTEX_WRITABLE_STORAGE nor VERTEX_STORAGE.
    expect_ok(
        &entry(0, ShaderStages::VERTEX, external_texture_type()),
        &ctx_with(ext, DownlevelFlags::empty()),
    );
    expect_entry_err(
        &entry(0, ShaderStages::TASK, external_texture_type()),
        &ctx_with(ext, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(Features::EXPERIMENTAL_MESH_SHADER),
    );
    expect_entry_err(
        &entry(0, ShaderStages::RAY_GENERATION, external_texture_type()),
        &ctx_with(ext, DownlevelFlags::empty()),
        BindGroupLayoutEntryError::MissingFeatures(Features::EXPERIMENTAL_RAY_TRACING_PIPELINES),
    );
    // RAY_QUERY does not satisfy the ray-stage visibility requirement.
    expect_entry_err(
        &entry(0, ShaderStages::RAY_GENERATION, external_texture_type()),
        &ctx_with(
            ext.union(Features::EXPERIMENTAL_RAY_QUERY),
            DownlevelFlags::empty(),
        ),
        BindGroupLayoutEntryError::MissingFeatures(Features::EXPERIMENTAL_RAY_TRACING_PIPELINES),
    );
    expect_ok(
        &entry(0, ShaderStages::MESH, external_texture_type()),
        &ctx_with(
            ext.union(Features::EXPERIMENTAL_MESH_SHADER),
            DownlevelFlags::empty(),
        ),
    );
    expect_ok(
        &entry(0, ShaderStages::RAY_GENERATION, external_texture_type()),
        &ctx_with(
            ext.union(Features::EXPERIMENTAL_RAY_TRACING_PIPELINES),
            DownlevelFlags::empty(),
        ),
    );
}

// ===========================================================================
// PerStageBindingTypeCounter
// ===========================================================================

#[test]
fn per_stage_counter_default_and_single_stage_max() {
    let mut c = PerStageBindingTypeCounter::default();
    // Upstream starts the stage set at NONE and ORs every field equal to the
    // maximum; with all-zero fields every tracked stage is "equal" to the
    // zero maximum, so the reported zone contains all seven tracked stages.
    assert_eq!(c.max(), (BindingZone::Stage(all_tracked_stages()), 0));

    c.add(ShaderStages::VERTEX, 3);
    assert_eq!(c.max(), (BindingZone::Stage(ShaderStages::VERTEX), 3));
    c.add(ShaderStages::FRAGMENT, 2);
    assert_eq!(c.max(), (BindingZone::Stage(ShaderStages::VERTEX), 3));
    c.add(ShaderStages::FRAGMENT, 1);
    assert_eq!(
        c.max(),
        (
            BindingZone::Stage(ShaderStages::VERTEX.union(ShaderStages::FRAGMENT)),
            3
        )
    );

    let ray_stages = [
        ShaderStages::RAY_GENERATION,
        ShaderStages::ANY_HIT,
        ShaderStages::CLOSEST_HIT,
        ShaderStages::MISS,
    ];
    let mut i = 0;
    while i < ray_stages.len() {
        let mut one = PerStageBindingTypeCounter::default();
        one.add(ray_stages[i], 7);
        assert_eq!(one.max(), (BindingZone::Stage(ray_stages[i]), 7));
        i += 1;
    }
}

#[test]
fn per_stage_counter_add_uses_visibility_membership() {
    let mut c = PerStageBindingTypeCounter::default();
    c.add(
        ShaderStages::VERTEX_FRAGMENT.union(ShaderStages::COMPUTE),
        2,
    );
    assert_eq!(
        c.max(),
        (
            BindingZone::Stage(
                ShaderStages::VERTEX
                    .union(ShaderStages::FRAGMENT)
                    .union(ShaderStages::COMPUTE)
            ),
            2
        )
    );
    c.add(ShaderStages::VERTEX, 1);
    assert_eq!(c.max(), (BindingZone::Stage(ShaderStages::VERTEX), 3));

    let mut all = PerStageBindingTypeCounter::default();
    all.add(all_tracked_stages(), 5);
    assert_eq!(
        all.max(),
        (BindingZone::Stage(all_tracked_stages()), 5)
    );

    let mut with_native = PerStageBindingTypeCounter::default();
    with_native.add(
        ShaderStages::VERTEX
            .union(ShaderStages::TASK)
            .union(ShaderStages::MESH),
        4,
    );
    assert_eq!(
        with_native.max(),
        (BindingZone::Stage(ShaderStages::VERTEX), 4)
    );
}

#[test]
fn per_stage_counter_ties_report_every_equal_stage() {
    let mut c = PerStageBindingTypeCounter::default();
    c.add(ShaderStages::RAY_GENERATION, 2);
    c.add(ShaderStages::ANY_HIT, 2);
    c.add(ShaderStages::CLOSEST_HIT, 2);
    c.add(ShaderStages::MISS, 2);
    assert_eq!(
        c.max(),
        (
            BindingZone::Stage(
                ShaderStages::RAY_GENERATION
                    .union(ShaderStages::ANY_HIT)
                    .union(ShaderStages::CLOSEST_HIT)
                    .union(ShaderStages::MISS)
            ),
            2
        )
    );

    // Non-maximal stages are not included even when they are nonzero.
    c.add(ShaderStages::VERTEX, 1);
    assert_eq!(
        c.max(),
        (
            BindingZone::Stage(
                ShaderStages::RAY_GENERATION
                    .union(ShaderStages::ANY_HIT)
                    .union(ShaderStages::CLOSEST_HIT)
                    .union(ShaderStages::MISS)
            ),
            2
        )
    );

    // A non-contiguous tie: vertex and miss only.
    let mut sparse = PerStageBindingTypeCounter::default();
    sparse.add(ShaderStages::VERTEX, 9);
    sparse.add(ShaderStages::MISS, 9);
    assert_eq!(
        sparse.max(),
        (
            BindingZone::Stage(ShaderStages::VERTEX.union(ShaderStages::MISS)),
            9
        )
    );
}

#[test]
fn per_stage_counter_has_no_task_or_mesh_bucket() {
    // Upstream's PerStageBindingTypeCounter has fields only for vertex,
    // fragment, compute and the four ray stages. TASK/MESH visibility
    // contributes to no per-stage bucket (the per-entry mesh feature check is
    // separate); the port follows upstream's field set exactly.
    let mut c = PerStageBindingTypeCounter::default();
    c.add(
        ShaderStages::TASK.union(ShaderStages::MESH),
        10,
    );
    assert_eq!(c.max(), (BindingZone::Stage(all_tracked_stages()), 0));
    assert_eq!(
        c.validate(0, BindingTypeMaxCountErrorKind::SampledTextures),
        Ok(())
    );

    c.add(
        ShaderStages::VERTEX.union(ShaderStages::TASK),
        3,
    );
    assert_eq!(c.max(), (BindingZone::Stage(ShaderStages::VERTEX), 3));
}

#[test]
fn per_stage_counter_validate_is_inclusive() {
    let mut c = PerStageBindingTypeCounter::default();
    c.add(ShaderStages::VERTEX, 5);
    c.add(ShaderStages::FRAGMENT, 3);

    assert_eq!(
        c.validate(5, BindingTypeMaxCountErrorKind::SampledTextures),
        Ok(())
    );
    assert_eq!(
        c.validate(6, BindingTypeMaxCountErrorKind::SampledTextures),
        Ok(())
    );
    assert_eq!(
        c.validate(4, BindingTypeMaxCountErrorKind::SampledTextures),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::SampledTextures,
            BindingZone::Stage(ShaderStages::VERTEX),
            4,
            5
        ))
    );
    assert_eq!(
        c.validate(0, BindingTypeMaxCountErrorKind::UniformBuffers),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::UniformBuffers,
            BindingZone::Stage(ShaderStages::VERTEX),
            0,
            5
        ))
    );

    let empty = PerStageBindingTypeCounter::default();
    // Zero count never fails, even against a zero limit.
    assert_eq!(
        empty.validate(0, BindingTypeMaxCountErrorKind::BindingArrayElements),
        Ok(())
    );
}

#[test]
fn per_stage_counter_add_and_merge_saturate() {
    let mut c = PerStageBindingTypeCounter::default();
    c.add(ShaderStages::VERTEX, u32::MAX);
    c.add(ShaderStages::VERTEX, 10);
    c.add(ShaderStages::FRAGMENT, u32::MAX);
    c.add(ShaderStages::FRAGMENT, 1);
    assert_eq!(
        c.max(),
        (
            BindingZone::Stage(ShaderStages::VERTEX.union(ShaderStages::FRAGMENT)),
            u32::MAX
        )
    );

    let mut other = PerStageBindingTypeCounter::default();
    other.add(ShaderStages::VERTEX, 5);
    other.add(ShaderStages::FRAGMENT, 5);
    other.add(ShaderStages::COMPUTE, u32::MAX);
    c.merge(&other);
    assert_eq!(
        c.max(),
        (
            BindingZone::Stage(
                ShaderStages::VERTEX
                    .union(ShaderStages::FRAGMENT)
                    .union(ShaderStages::COMPUTE)
            ),
            u32::MAX
        )
    );
}

#[test]
fn per_stage_counter_merge_sums_only_vertex_fragment_compute() {
    // Upstream's merge literally adds only the vertex, fragment and compute
    // fields; the ray-tracing fields are not merged.
    let mut a = PerStageBindingTypeCounter::default();
    a.add(ShaderStages::VERTEX, 1);
    a.add(ShaderStages::FRAGMENT, 2);
    a.add(ShaderStages::COMPUTE, 3);

    let mut b = PerStageBindingTypeCounter::default();
    b.add(ShaderStages::VERTEX, 2);
    b.add(ShaderStages::FRAGMENT, 1);
    b.add(ShaderStages::COMPUTE, 1);
    b.add(ShaderStages::RAY_GENERATION, 100);
    b.add(ShaderStages::ANY_HIT, 100);
    b.add(ShaderStages::CLOSEST_HIT, 100);
    b.add(ShaderStages::MISS, 100);

    a.merge(&b);
    // vertex = 3, fragment = 3, compute = 4; b's 100s are not merged, so the
    // maximum is compute=4 rather than a 100-count ray stage.
    assert_eq!(a.max(), (BindingZone::Stage(ShaderStages::COMPUTE), 4));

    // Merging a counter that holds only ray-stage counts into a fresh counter
    // leaves every field zero (and therefore reports all seven stages at 0).
    let mut only_ray = PerStageBindingTypeCounter::default();
    only_ray.add(ShaderStages::MISS, 9);
    let mut target = PerStageBindingTypeCounter::default();
    target.merge(&only_ray);
    assert_eq!(target.max(), (BindingZone::Stage(all_tracked_stages()), 0));
}

// ===========================================================================
// BindingTypeMaxCountValidator: add_binding accounting
// ===========================================================================

#[test]
fn validator_counts_uniform_buffers_and_dynamic_uniform_totals() {
    let limits = Limits::defaults();

    assert_eq!(
        validator_with(12, ShaderStages::VERTEX, uniform_type()).validate(&limits, false),
        Ok(())
    );
    assert_eq!(
        validator_with(13, ShaderStages::VERTEX, uniform_type()).validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::UniformBuffers,
            BindingZone::Stage(ShaderStages::VERTEX),
            12,
            13
        ))
    );

    // 9 dynamic uniforms: the per-stage uniform counter (9 <= 12) passes; the
    // whole-pipeline dynamic total (9 > 8) fails with BindingZone::Pipeline.
    let dynamic = validator_with(9, ShaderStages::VERTEX, dynamic_uniform_type());
    assert_eq!(
        dynamic.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::DynamicUniformBuffers,
            BindingZone::Pipeline,
            8,
            9
        ))
    );
    // The pipeline total ignores which stage the dynamic buffer is visible in.
    let dynamic_compute = validator_with(9, ShaderStages::COMPUTE, dynamic_uniform_type());
    assert_eq!(
        dynamic_compute.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::DynamicUniformBuffers,
            BindingZone::Pipeline,
            8,
            9
        ))
    );
    // Boundary: 8 dynamic uniforms fit both the per-stage and pipeline limits.
    assert_eq!(
        validator_with(8, ShaderStages::VERTEX, dynamic_uniform_type())
            .validate(&limits, false),
        Ok(())
    );
    let mut raised = Limits::defaults();
    raised.max_dynamic_uniform_buffers_per_pipeline_layout = 9;
    assert_eq!(
        validator_with(9, ShaderStages::VERTEX, dynamic_uniform_type())
            .validate(&raised, false),
        Ok(())
    );
}

#[test]
fn validator_counts_storage_buffers_and_dynamic_storage_totals() {
    let limits = Limits::defaults();

    assert_eq!(
        validator_with(8, ShaderStages::VERTEX, storage_type(false)).validate(&limits, false),
        Ok(())
    );
    assert_eq!(
        validator_with(9, ShaderStages::VERTEX, storage_type(false)).validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::StorageBuffers,
            BindingZone::Stage(ShaderStages::VERTEX),
            8,
            9
        ))
    );
    // Both read-only and read-write storage buffers share the counter.
    assert_eq!(
        validator_with(9, ShaderStages::VERTEX, storage_type(true)).validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::StorageBuffers,
            BindingZone::Stage(ShaderStages::VERTEX),
            8,
            9
        ))
    );

    // 5 dynamic storage buffers: the per-stage storage count (5 <= 8) passes;
    // the pipeline total (5 > 4) fails.
    let dynamic = validator_with(5, ShaderStages::VERTEX, dynamic_storage_type(false));
    assert_eq!(
        dynamic.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::DynamicStorageBuffers,
            BindingZone::Pipeline,
            4,
            5
        ))
    );
    let dynamic_read_only = validator_with(5, ShaderStages::COMPUTE, dynamic_storage_type(true));
    assert_eq!(
        dynamic_read_only.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::DynamicStorageBuffers,
            BindingZone::Pipeline,
            4,
            5
        ))
    );
    assert_eq!(
        validator_with(4, ShaderStages::VERTEX, dynamic_storage_type(false))
            .validate(&limits, false),
        Ok(())
    );
    let mut raised = Limits::defaults();
    raised.max_dynamic_storage_buffers_per_pipeline_layout = 5;
    assert_eq!(
        validator_with(5, ShaderStages::VERTEX, dynamic_storage_type(false))
            .validate(&raised, false),
        Ok(())
    );
}

#[test]
fn validator_counts_textures_samplers_and_storage_textures() {
    let limits = Limits::defaults();
    let texture = texture_type(
        float_filterable(),
        TextureViewDimension::D2,
        false,
    );
    let storage_texture = storage_texture_type(
        StorageTextureAccess::WriteOnly,
        TextureFormat::Rgba8Unorm,
        TextureViewDimension::D2,
    );

    assert_eq!(
        validator_with(16, ShaderStages::VERTEX, texture).validate(&limits, false),
        Ok(())
    );
    assert_eq!(
        validator_with(17, ShaderStages::VERTEX, texture).validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::SampledTextures,
            BindingZone::Stage(ShaderStages::VERTEX),
            16,
            17
        ))
    );
    assert_eq!(
        validator_with(16, ShaderStages::VERTEX, sampler_type()).validate(&limits, false),
        Ok(())
    );
    assert_eq!(
        validator_with(17, ShaderStages::VERTEX, sampler_type()).validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::Samplers,
            BindingZone::Stage(ShaderStages::VERTEX),
            16,
            17
        ))
    );
    assert_eq!(
        validator_with(4, ShaderStages::VERTEX, storage_texture).validate(&limits, false),
        Ok(())
    );
    assert_eq!(
        validator_with(5, ShaderStages::VERTEX, storage_texture).validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::StorageTextures,
            BindingZone::Stage(ShaderStages::VERTEX),
            4,
            5
        ))
    );
}

#[test]
fn validator_counts_acceleration_structures() {
    let limits = Limits::defaults();
    let accel = accel_type(false);

    // Default max_acceleration_structures_per_shader_stage is 0.
    assert_eq!(
        validator_with(1, ShaderStages::VERTEX, accel).validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::AccelerationStructures,
            BindingZone::Stage(ShaderStages::VERTEX),
            0,
            1
        ))
    );
    let mut one = Limits::defaults();
    one.max_acceleration_structures_per_shader_stage = 1;
    assert_eq!(
        validator_with(1, ShaderStages::VERTEX, accel).validate(&one, false),
        Ok(())
    );
    assert_eq!(
        validator_with(2, ShaderStages::VERTEX, accel).validate(&one, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::AccelerationStructures,
            BindingZone::Stage(ShaderStages::VERTEX),
            1,
            2
        ))
    );

    // Per-stage tie: one in vertex, fragment and compute all hit limit 1.
    let mut tied = BindingTypeMaxCountValidator::default();
    tied.add_binding(&entry(0, ShaderStages::VERTEX, accel));
    tied.add_binding(&entry(1, ShaderStages::FRAGMENT, accel));
    tied.add_binding(&entry(2, ShaderStages::COMPUTE, accel));
    assert_eq!(tied.validate(&one, false), Ok(()));
    tied.add_binding(&entry(3, ShaderStages::VERTEX, accel));
    assert_eq!(
        tied.validate(&one, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::AccelerationStructures,
            BindingZone::Stage(ShaderStages::VERTEX),
            1,
            2
        ))
    );

    // An acceleration-structure *array* does not feed this counter at all.
    let mut array = BindingTypeMaxCountValidator::default();
    array.add_binding(&with_count(
        entry(0, ShaderStages::VERTEX, accel),
        3,
    ));
    let mut array_limits = Limits::defaults();
    array_limits.max_binding_array_elements_per_shader_stage = 3;
    array_limits.max_binding_array_acceleration_structure_elements_per_shader_stage = 3;
    array_limits.max_acceleration_structures_per_shader_stage = 0;
    array_limits.max_buffers_and_acceleration_structures_per_shader_stage = 100;
    assert_eq!(array.validate(&array_limits, false), Ok(()));
    assert_eq!(array.validate_binding_arrays(), Ok(()));
}

#[test]
fn validator_counts_external_texture_conservatively() {
    let external = external_texture_type();

    // One external texture = 4 sampled textures + 1 sampler + 1 uniform.
    let mut sampled_limit_3 = Limits::defaults();
    sampled_limit_3.max_sampled_textures_per_shader_stage = 3;
    assert_eq!(
        validator_with(1, ShaderStages::VERTEX, external).validate(&sampled_limit_3, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::SampledTextures,
            BindingZone::Stage(ShaderStages::VERTEX),
            3,
            4
        ))
    );
    let mut sampled_limit_4 = Limits::defaults();
    sampled_limit_4.max_sampled_textures_per_shader_stage = 4;
    assert_eq!(
        validator_with(1, ShaderStages::VERTEX, external).validate(&sampled_limit_4, false),
        Ok(())
    );

    let mut sampler_limit_0 = sampled_limit_4.clone();
    sampler_limit_0.max_samplers_per_shader_stage = 0;
    assert_eq!(
        validator_with(1, ShaderStages::VERTEX, external).validate(&sampler_limit_0, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::Samplers,
            BindingZone::Stage(ShaderStages::VERTEX),
            0,
            1
        ))
    );
    let mut uniform_limit_0 = sampled_limit_4.clone();
    uniform_limit_0.max_uniform_buffers_per_shader_stage = 0;
    assert_eq!(
        validator_with(1, ShaderStages::VERTEX, external).validate(&uniform_limit_0, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::UniformBuffers,
            BindingZone::Stage(ShaderStages::VERTEX),
            0,
            1
        ))
    );

    // Three externals: 12 sampled, 3 samplers, 3 uniforms.
    let mut three_sampled = Limits::defaults();
    three_sampled.max_sampled_textures_per_shader_stage = 12;
    assert_eq!(
        validator_with(3, ShaderStages::VERTEX, external).validate(&three_sampled, false),
        Ok(())
    );
    let mut sampled_11 = three_sampled.clone();
    sampled_11.max_sampled_textures_per_shader_stage = 11;
    assert_eq!(
        validator_with(3, ShaderStages::VERTEX, external).validate(&sampled_11, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::SampledTextures,
            BindingZone::Stage(ShaderStages::VERTEX),
            11,
            12
        ))
    );
    let mut sampler_2 = three_sampled.clone();
    sampler_2.max_samplers_per_shader_stage = 2;
    assert_eq!(
        validator_with(3, ShaderStages::VERTEX, external).validate(&sampler_2, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::Samplers,
            BindingZone::Stage(ShaderStages::VERTEX),
            2,
            3
        ))
    );
    let mut uniform_2 = three_sampled.clone();
    uniform_2.max_uniform_buffers_per_shader_stage = 2;
    assert_eq!(
        validator_with(3, ShaderStages::VERTEX, external).validate(&uniform_2, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::UniformBuffers,
            BindingZone::Stage(ShaderStages::VERTEX),
            2,
            3
        ))
    );
    // External textures also feed the combined buffers+acceleration-structures
    // counter through their conservative uniform-buffer count.
    let mut combined_2 = three_sampled.clone();
    combined_2.max_buffers_and_acceleration_structures_per_shader_stage = 2;
    assert_eq!(
        validator_with(3, ShaderStages::VERTEX, external).validate(&combined_2, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BuffersAndAccelerationStructures,
            BindingZone::Stage(ShaderStages::VERTEX),
            2,
            3
        ))
    );
    assert_eq!(
        validator_with(3, ShaderStages::VERTEX, external).validate(&combined_2, true),
        Ok(())
    );

    // VERTEX_FRAGMENT externals count in both stages and tie for the maximum.
    assert_eq!(
        validator_with(5, ShaderStages::VERTEX_FRAGMENT, external)
            .validate(&Limits::defaults(), false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::SampledTextures,
            BindingZone::Stage(ShaderStages::VERTEX.union(ShaderStages::FRAGMENT)),
            16,
            20
        ))
    );
}

#[test]
fn validator_external_texture_with_count_takes_the_array_branch() {
    // Layout validation rejects an ExternalTexture with `count` (see
    // external_texture_count_is_array_unsupported_after_the_feature_gate),
    // but upstream's validator itself dispatches on `count.is_some()` first:
    // such an entry only feeds binding_array_elements, not the conservative
    // 4/1/1 accounting.
    let ext_array = with_count(
        entry(0, ShaderStages::VERTEX, external_texture_type()),
        3,
    );
    let v = validator_with_entries(&[ext_array]);

    let mut limits = Limits::defaults();
    limits.max_binding_array_elements_per_shader_stage = 2;
    // Zero limits prove the conservative sampled/sampler/uniform accounting
    // is bypassed on the array branch.
    limits.max_sampled_textures_per_shader_stage = 0;
    limits.max_samplers_per_shader_stage = 0;
    limits.max_uniform_buffers_per_shader_stage = 0;
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 0;
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BindingArrayElements,
            BindingZone::Stage(ShaderStages::VERTEX),
            2,
            3
        ))
    );

    limits.max_binding_array_elements_per_shader_stage = 3;
    assert_eq!(v.validate(&limits, false), Ok(()));
    // It still sets the bindless flag (no uniform buffer here, so no conflict
    // on its own; adding a plain uniform buffer triggers the conflict).
    assert_eq!(v.validate_binding_arrays(), Ok(()));
    let with_uniform =
        validator_with_entries(&[ext_array, entry(1, ShaderStages::VERTEX, uniform_type())]);
    assert_eq!(
        with_uniform.validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer)
    );
}

#[test]
fn validator_counts_arrays_only_as_array_elements() {
    let texture = texture_type(
        float_filterable(),
        TextureViewDimension::D2,
        false,
    );

    // Texture array count 4: only binding_array_elements sees it.
    let texture_array = with_count(entry(0, ShaderStages::VERTEX, texture), 4);
    let v = validator_with_entries(&[texture_array]);
    assert_eq!(
        v.validate(&Limits::defaults(), false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BindingArrayElements,
            BindingZone::Stage(ShaderStages::VERTEX),
            0,
            4
        ))
    );
    let mut texture_array_limits = Limits::defaults();
    texture_array_limits.max_binding_array_elements_per_shader_stage = 4;
    // A zero sampled-texture limit proves the array did not feed the
    // sampled-texture counter.
    texture_array_limits.max_sampled_textures_per_shader_stage = 0;
    assert_eq!(v.validate(&texture_array_limits, false), Ok(()));

    // Sampler array count 3: binding_array_elements + binding_array_sampler_elements.
    let sampler_array = with_count(entry(0, ShaderStages::VERTEX, sampler_type()), 3);
    let v = validator_with_entries(&[sampler_array]);
    assert_eq!(
        v.validate(&Limits::defaults(), false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BindingArrayElements,
            BindingZone::Stage(ShaderStages::VERTEX),
            0,
            3
        ))
    );
    let mut sampler_array_limits = Limits::defaults();
    sampler_array_limits.max_binding_array_elements_per_shader_stage = 3;
    sampler_array_limits.max_binding_array_sampler_elements_per_shader_stage = 2;
    assert_eq!(
        v.validate(&sampler_array_limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BindingArraySamplerElements,
            BindingZone::Stage(ShaderStages::VERTEX),
            2,
            3
        ))
    );
    sampler_array_limits.max_binding_array_sampler_elements_per_shader_stage = 3;
    // The ordinary sampler counter is untouched.
    sampler_array_limits.max_samplers_per_shader_stage = 0;
    assert_eq!(v.validate(&sampler_array_limits, false), Ok(()));

    // Acceleration-structure array count 3.
    let as_array = with_count(entry(0, ShaderStages::VERTEX, accel_type(false)), 3);
    let v = validator_with_entries(&[as_array]);
    assert_eq!(
        v.validate(&Limits::defaults(), false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BindingArrayElements,
            BindingZone::Stage(ShaderStages::VERTEX),
            0,
            3
        ))
    );
    let mut as_array_limits = Limits::defaults();
    as_array_limits.max_binding_array_elements_per_shader_stage = 3;
    as_array_limits.max_binding_array_acceleration_structure_elements_per_shader_stage = 2;
    assert_eq!(
        v.validate(&as_array_limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BindingArrayAccelerationStructureElements,
            BindingZone::Stage(ShaderStages::VERTEX),
            2,
            3
        ))
    );
    as_array_limits.max_binding_array_acceleration_structure_elements_per_shader_stage = 3;
    // The ordinary acceleration-structure counter stays zero (its default
    // limit is 0); only the array-specific counters see the entry.
    assert_eq!(v.validate(&as_array_limits, false), Ok(()));
    assert_eq!(v.validate_binding_arrays(), Ok(()));

    // A uniform array does not feed uniform_buffers (or dynamic totals).
    let uniform_array = with_count(entry(0, ShaderStages::VERTEX, uniform_type()), 4);
    let v = validator_with_entries(&[uniform_array]);
    let mut uniform_array_limits = Limits::defaults();
    uniform_array_limits.max_binding_array_elements_per_shader_stage = 4;
    uniform_array_limits.max_uniform_buffers_per_shader_stage = 0;
    uniform_array_limits.max_buffers_and_acceleration_structures_per_shader_stage = 0;
    assert_eq!(v.validate(&uniform_array_limits, false), Ok(()));
    assert_eq!(v.validate_binding_arrays(), Ok(()));

    // A dynamically offset uniform array feeds neither uniform_buffers nor
    // the pipeline dynamic total, so it is not a binding-array conflict.
    let dynamic_array = with_count(
        entry(0, ShaderStages::VERTEX, dynamic_uniform_type()),
        2,
    );
    let v = validator_with_entries(&[dynamic_array]);
    let mut dynamic_array_limits = Limits::defaults();
    dynamic_array_limits.max_binding_array_elements_per_shader_stage = 2;
    dynamic_array_limits.max_uniform_buffers_per_shader_stage = 0;
    dynamic_array_limits.max_dynamic_uniform_buffers_per_pipeline_layout = 0;
    dynamic_array_limits.max_buffers_and_acceleration_structures_per_shader_stage = 0;
    assert_eq!(v.validate(&dynamic_array_limits, false), Ok(()));
    assert_eq!(v.validate_binding_arrays(), Ok(()));

    // Some(0) is still an array: it adds zero elements and succeeds against
    // zero array limits (the bindless flag it sets is checked separately).
    let zero_array = with_count(entry(0, ShaderStages::VERTEX, texture), 0);
    let v = validator_with_entries(&[zero_array]);
    assert_eq!(v.validate(&Limits::defaults(), false), Ok(()));
    assert_eq!(v.validate_binding_arrays(), Ok(()));
}

#[test]
fn validator_array_element_totals_span_types_and_stages() {
    let texture = texture_type(
        float_filterable(),
        TextureViewDimension::D2,
        false,
    );
    let mut v = BindingTypeMaxCountValidator::default();
    v.add_binding(&with_count(
        entry(0, ShaderStages::VERTEX, texture),
        2,
    ));
    v.add_binding(&with_count(
        entry(1, ShaderStages::FRAGMENT, sampler_type()),
        3,
    ));
    v.add_binding(&with_count(
        entry(2, ShaderStages::COMPUTE, accel_type(false)),
        4,
    ));

    let mut limits = Limits::defaults();
    limits.max_binding_array_elements_per_shader_stage = 3;
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BindingArrayElements,
            BindingZone::Stage(ShaderStages::COMPUTE),
            3,
            4
        ))
    );
    limits.max_binding_array_elements_per_shader_stage = 4;
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BindingArraySamplerElements,
            BindingZone::Stage(ShaderStages::FRAGMENT),
            0,
            3
        ))
    );
    limits.max_binding_array_sampler_elements_per_shader_stage = 3;
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BindingArrayAccelerationStructureElements,
            BindingZone::Stage(ShaderStages::COMPUTE),
            0,
            4
        ))
    );
    limits.max_binding_array_acceleration_structure_elements_per_shader_stage = 4;
    assert_eq!(v.validate(&limits, false), Ok(()));
}

#[test]
fn validator_per_stage_max_ties_and_task_mesh_visibility() {
    let texture = texture_type(
        float_filterable(),
        TextureViewDimension::D2,
        false,
    );

    // 2 vertex, 3 fragment, 1 compute sampled textures: fragment is the max.
    let mut v = BindingTypeMaxCountValidator::default();
    let mut i = 0;
    while i < 2 {
        v.add_binding(&entry(i, ShaderStages::VERTEX, texture));
        i += 1;
    }
    i = 0;
    while i < 3 {
        v.add_binding(&entry(10 + i, ShaderStages::FRAGMENT, texture));
        i += 1;
    }
    v.add_binding(&entry(20, ShaderStages::COMPUTE, texture));
    let mut limit_2 = Limits::defaults();
    limit_2.max_sampled_textures_per_shader_stage = 2;
    assert_eq!(
        v.validate(&limit_2, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::SampledTextures,
            BindingZone::Stage(ShaderStages::FRAGMENT),
            2,
            3
        ))
    );

    // 3 vertex and 3 fragment tie; compute is 1.
    let mut tied = BindingTypeMaxCountValidator::default();
    i = 0;
    while i < 3 {
        tied.add_binding(&entry(i, ShaderStages::VERTEX, texture));
        tied.add_binding(&entry(10 + i, ShaderStages::FRAGMENT, texture));
        i += 1;
    }
    tied.add_binding(&entry(20, ShaderStages::COMPUTE, texture));
    assert_eq!(
        tied.validate(&limit_2, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::SampledTextures,
            BindingZone::Stage(ShaderStages::VERTEX.union(ShaderStages::FRAGMENT)),
            2,
            3
        ))
    );
    let mut limit_3 = Limits::defaults();
    limit_3.max_sampled_textures_per_shader_stage = 3;
    assert_eq!(tied.validate(&limit_3, false), Ok(()));

    // TASK/MESH-only visibility is not counted by upstream's counter bucket
    // set, so even 20 task-visible textures pass the default limit of 16.
    let task_only = validator_with(20, ShaderStages::TASK, texture);
    assert_eq!(task_only.validate(&Limits::defaults(), false), Ok(()));
    let mesh_only = validator_with(20, ShaderStages::MESH, sampler_type());
    assert_eq!(mesh_only.validate(&Limits::defaults(), false), Ok(()));
    // TASK|VERTEX only feeds the vertex bucket.
    let mut mixed = BindingTypeMaxCountValidator::default();
    mixed.add_binding(&entry(
        0,
        ShaderStages::VERTEX.union(ShaderStages::TASK),
        texture,
    ));
    let mut zero = Limits::defaults();
    zero.max_sampled_textures_per_shader_stage = 0;
    assert_eq!(
        mixed.validate(&zero, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::SampledTextures,
            BindingZone::Stage(ShaderStages::VERTEX),
            0,
            1
        ))
    );

    // Uniform tie: 12 vertex and 12 fragment uniform buffers; compute has 1.
    let mut uniforms = BindingTypeMaxCountValidator::default();
    i = 0;
    while i < 12 {
        uniforms.add_binding(&entry(i, ShaderStages::VERTEX, uniform_type()));
        uniforms.add_binding(&entry(100 + i, ShaderStages::FRAGMENT, uniform_type()));
        i += 1;
    }
    uniforms.add_binding(&entry(200, ShaderStages::COMPUTE, uniform_type()));
    assert_eq!(uniforms.validate(&Limits::defaults(), false), Ok(()));
    let mut uniform_limit_11 = Limits::defaults();
    uniform_limit_11.max_uniform_buffers_per_shader_stage = 11;
    assert_eq!(
        uniforms.validate(&uniform_limit_11, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::UniformBuffers,
            BindingZone::Stage(ShaderStages::VERTEX.union(ShaderStages::FRAGMENT)),
            11,
            12
        ))
    );
}

#[test]
fn validator_validate_reports_violations_in_upstream_order_then_combined_then_strict() {
    let texture = texture_type(
        float_filterable(),
        TextureViewDimension::D2,
        false,
    );
    let storage_texture = storage_texture_type(
        StorageTextureAccess::WriteOnly,
        TextureFormat::Rgba8Unorm,
        TextureViewDimension::D2,
    );

    // Accumulate a violation of every count kind, all in the vertex stage so
    // the expected zones/counts are simple.
    let mut v = BindingTypeMaxCountValidator::default();
    let mut i = 0;
    while i < 9 {
        v.add_binding(&entry(i, ShaderStages::VERTEX, dynamic_uniform_type()));
        i += 1;
    }
    i = 0;
    while i < 5 {
        v.add_binding(&entry(
            100 + i,
            ShaderStages::VERTEX,
            dynamic_storage_type(false),
        ));
        i += 1;
    }
    i = 0;
    while i < 17 {
        v.add_binding(&entry(200 + i, ShaderStages::VERTEX, texture));
        i += 1;
    }
    i = 0;
    while i < 17 {
        v.add_binding(&entry(300 + i, ShaderStages::VERTEX, sampler_type()));
        i += 1;
    }
    i = 0;
    while i < 4 {
        v.add_binding(&entry(
            400 + i,
            ShaderStages::VERTEX,
            storage_type(false),
        ));
        i += 1;
    }
    i = 0;
    while i < 5 {
        v.add_binding(&entry(500 + i, ShaderStages::VERTEX, storage_texture));
        i += 1;
    }
    i = 0;
    while i < 4 {
        v.add_binding(&entry(600 + i, ShaderStages::VERTEX, uniform_type()));
        i += 1;
    }
    // Arrays: 17 + 18 + 19 = 54 binding-array elements total.
    v.add_binding(&with_count(
        entry(700, ShaderStages::VERTEX, texture),
        17,
    ));
    v.add_binding(&with_count(
        entry(701, ShaderStages::VERTEX, sampler_type()),
        18,
    ));
    v.add_binding(&with_count(
        entry(702, ShaderStages::VERTEX, accel_type(false)),
        19,
    ));
    // One non-array acceleration structure.
    v.add_binding(&entry(800, ShaderStages::VERTEX, accel_type(false)));

    let mut limits = Limits::defaults();
    // uniform 4 + 9 dynamic = 13; storage 4 + 5 dynamic = 9; accel 1 => 23.
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 20;

    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::DynamicUniformBuffers,
            BindingZone::Pipeline,
            8,
            9
        ))
    );
    limits.max_dynamic_uniform_buffers_per_pipeline_layout = 9;
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::DynamicStorageBuffers,
            BindingZone::Pipeline,
            4,
            5
        ))
    );
    limits.max_dynamic_storage_buffers_per_pipeline_layout = 5;
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::SampledTextures,
            BindingZone::Stage(ShaderStages::VERTEX),
            16,
            17
        ))
    );
    limits.max_sampled_textures_per_shader_stage = 17;
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::Samplers,
            BindingZone::Stage(ShaderStages::VERTEX),
            16,
            17
        ))
    );
    limits.max_samplers_per_shader_stage = 17;
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::StorageBuffers,
            BindingZone::Stage(ShaderStages::VERTEX),
            8,
            9
        ))
    );
    limits.max_storage_buffers_per_shader_stage = 9;
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::StorageTextures,
            BindingZone::Stage(ShaderStages::VERTEX),
            4,
            5
        ))
    );
    limits.max_storage_textures_per_shader_stage = 5;
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::UniformBuffers,
            BindingZone::Stage(ShaderStages::VERTEX),
            12,
            13
        ))
    );
    limits.max_uniform_buffers_per_shader_stage = 13;
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BindingArrayElements,
            BindingZone::Stage(ShaderStages::VERTEX),
            0,
            54
        ))
    );
    limits.max_binding_array_elements_per_shader_stage = 54;
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BindingArraySamplerElements,
            BindingZone::Stage(ShaderStages::VERTEX),
            0,
            18
        ))
    );
    limits.max_binding_array_sampler_elements_per_shader_stage = 18;
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BindingArrayAccelerationStructureElements,
            BindingZone::Stage(ShaderStages::VERTEX),
            0,
            19
        ))
    );
    limits.max_binding_array_acceleration_structure_elements_per_shader_stage = 19;
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::AccelerationStructures,
            BindingZone::Stage(ShaderStages::VERTEX),
            0,
            1
        ))
    );
    limits.max_acceleration_structures_per_shader_stage = 1;
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BuffersAndAccelerationStructures,
            BindingZone::Stage(ShaderStages::VERTEX),
            20,
            23
        ))
    );
    // Inclusive boundary: raising the combined limit to the exact count
    // succeeds.
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 23;
    assert_eq!(v.validate(&limits, false), Ok(()));
    // strict_webgpu_compliance skips only the combined check, so the same
    // validator passes with the combined limit still at 20.
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 20;
    assert_eq!(v.validate(&limits, true), Ok(()));
    // ... but strict does not skip any per-type check.
    limits.max_samplers_per_shader_stage = 16;
    assert_eq!(
        v.validate(&limits, true),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::Samplers,
            BindingZone::Stage(ShaderStages::VERTEX),
            16,
            17
        ))
    );
}

#[test]
fn validator_combined_buffers_and_acceleration_structures_strict_flag() {
    let mut limits = Limits::defaults();
    limits.max_uniform_buffers_per_shader_stage = 100;
    limits.max_storage_buffers_per_shader_stage = 100;
    limits.max_acceleration_structures_per_shader_stage = 100;
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 3;

    let mut v = BindingTypeMaxCountValidator::default();
    let mut i = 0;
    while i < 2 {
        v.add_binding(&entry(i, ShaderStages::VERTEX, uniform_type()));
        i += 1;
    }
    v.add_binding(&entry(10, ShaderStages::VERTEX, storage_type(false)));
    v.add_binding(&entry(11, ShaderStages::VERTEX, accel_type(false)));

    // vertex: 2 uniform + 1 storage + 1 acceleration structure = 4.
    assert_eq!(
        v.buffers_and_acceleration_structures().max(),
        (BindingZone::Stage(ShaderStages::VERTEX), 4)
    );
    assert_eq!(v.buffers_and_acceleration_structures_in_vertex_stage(), 4);
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BuffersAndAccelerationStructures,
            BindingZone::Stage(ShaderStages::VERTEX),
            3,
            4
        ))
    );
    // strict_webgpu_compliance skips the combined check.
    assert_eq!(v.validate(&limits, true), Ok(()));
    // Inclusive boundary for the combined limit.
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 4;
    assert_eq!(v.validate(&limits, false), Ok(()));
    // Strict mode still enforces the individual type limits.
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 100;
    limits.max_uniform_buffers_per_shader_stage = 1;
    assert_eq!(
        v.validate(&limits, true),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::UniformBuffers,
            BindingZone::Stage(ShaderStages::VERTEX),
            1,
            2
        ))
    );
}

#[test]
fn validator_dynamic_totals_are_pipeline_scoped_and_ignore_visibility_buckets() {
    let limits = Limits::defaults();

    // TASK visibility is not a per-stage bucket, but the pipeline dynamic
    // totals are visibility-independent: 9 task-visible dynamic uniforms fail
    // the pipeline limit of 8 even though uniform_buffers.max() is 0.
    assert_eq!(
        validator_with(9, ShaderStages::TASK, dynamic_uniform_type())
            .validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::DynamicUniformBuffers,
            BindingZone::Pipeline,
            8,
            9
        ))
    );
    assert_eq!(
        validator_with(5, ShaderStages::TASK, dynamic_storage_type(false))
            .validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::DynamicStorageBuffers,
            BindingZone::Pipeline,
            4,
            5
        ))
    );

    // 4 vertex + 4 fragment dynamic uniforms pass; a 9th in compute turns the
    // pipeline total to 9 and fails.
    let mut v = BindingTypeMaxCountValidator::default();
    let mut i = 0;
    while i < 4 {
        v.add_binding(&entry(i, ShaderStages::VERTEX, dynamic_uniform_type()));
        v.add_binding(&entry(
            10 + i,
            ShaderStages::FRAGMENT,
            dynamic_uniform_type(),
        ));
        i += 1;
    }
    assert_eq!(v.validate(&limits, false), Ok(()));
    v.add_binding(&entry(30, ShaderStages::COMPUTE, dynamic_uniform_type()));
    assert_eq!(
        v.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::DynamicUniformBuffers,
            BindingZone::Pipeline,
            8,
            9
        ))
    );

    // Dynamic storage totals behave the same way and span stages.
    let mut s = BindingTypeMaxCountValidator::default();
    i = 0;
    while i < 2 {
        s.add_binding(&entry(
            i,
            ShaderStages::VERTEX,
            dynamic_storage_type(false),
        ));
        s.add_binding(&entry(
            10 + i,
            ShaderStages::FRAGMENT,
            dynamic_storage_type(true),
        ));
        i += 1;
    }
    assert_eq!(s.validate(&limits, false), Ok(()));
    s.add_binding(&entry(30, ShaderStages::COMPUTE, dynamic_storage_type(false)));
    assert_eq!(
        s.validate(&limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::DynamicStorageBuffers,
            BindingZone::Pipeline,
            4,
            5
        ))
    );
}

#[test]
fn validator_merge_sums_all_counters_with_upstream_quirks() {
    let texture = texture_type(
        float_filterable(),
        TextureViewDimension::D2,
        false,
    );

    let mut a = BindingTypeMaxCountValidator::default();
    a.add_binding(&entry(0, ShaderStages::VERTEX, uniform_type()));
    a.add_binding(&entry(1, ShaderStages::VERTEX, uniform_type()));
    a.add_binding(&entry(2, ShaderStages::COMPUTE, dynamic_uniform_type()));
    a.add_binding(&with_count(
        entry(3, ShaderStages::VERTEX, texture),
        5,
    ));
    a.add_binding(&with_count(
        entry(4, ShaderStages::FRAGMENT, sampler_type()),
        2,
    ));
    a.add_binding(&entry(5, ShaderStages::VERTEX, accel_type(false)));
    a.add_binding(&entry(6, ShaderStages::VERTEX, texture));

    let mut b = BindingTypeMaxCountValidator::default();
    b.add_binding(&entry(0, ShaderStages::VERTEX, uniform_type()));
    b.add_binding(&entry(1, ShaderStages::FRAGMENT, uniform_type()));
    b.add_binding(&entry(2, ShaderStages::VERTEX, dynamic_storage_type(false)));
    b.add_binding(&with_count(
        entry(3, ShaderStages::VERTEX, sampler_type()),
        4,
    ));
    b.add_binding(&with_count(
        entry(4, ShaderStages::VERTEX, accel_type(false)),
        3,
    ));
    b.add_binding(&entry(5, ShaderStages::VERTEX, texture));
    b.add_binding(&entry(6, ShaderStages::FRAGMENT, accel_type(false)));

    // Each input alone mixes arrays with dynamic offsets and uniform buffers.
    assert_eq!(
        a.validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndDynamicOffsetArray)
    );
    assert_eq!(
        b.validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndDynamicOffsetArray)
    );

    let mut merged = BindingTypeMaxCountValidator::default();
    merged.merge(&a);
    merged.merge(&b);

    // Merged totals:
    //   uniform: vertex 2+1=3, fragment 1, compute 1
    //   storage: vertex 1
    //   acceleration structures: vertex 1, fragment 1
    //   sampled textures: vertex 1+1=2
    //   binding_array_elements: vertex 5+4+3=12, fragment 2
    //   binding_array_sampler_elements: vertex 4, fragment 2
    //   binding_array_acceleration_structure_elements: vertex 3
    //   dynamic uniform 1, dynamic storage 1
    assert_eq!(merged.buffers_and_acceleration_structures_in_vertex_stage(), 5);
    assert_eq!(
        merged.buffers_and_acceleration_structures().max(),
        (BindingZone::Stage(ShaderStages::VERTEX), 5)
    );

    // Upstream's merge does not propagate `has_bindless_array`: both inputs
    // mix arrays with uniform/dynamic buffers, yet the merged validator
    // reports the binding-array conflict as absent.
    assert_eq!(merged.validate_binding_arrays(), Ok(()));

    // Sampled-texture merge: 1 (a) + 1 (b) = 2 in vertex.
    let mut sampled_limit = Limits::defaults();
    sampled_limit.max_sampled_textures_per_shader_stage = 1;
    assert_eq!(
        merged.validate(&sampled_limit, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::SampledTextures,
            BindingZone::Stage(ShaderStages::VERTEX),
            1,
            2
        ))
    );
    // Uniform merge: vertex 3 (a's 2 + b's 1), fragment 1, compute 1.
    let mut uniform_limit = Limits::defaults();
    uniform_limit.max_uniform_buffers_per_shader_stage = 2;
    assert_eq!(
        merged.validate(&uniform_limit, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::UniformBuffers,
            BindingZone::Stage(ShaderStages::VERTEX),
            2,
            3
        ))
    );

    let mut array_limits = Limits::defaults();
    array_limits.max_binding_array_elements_per_shader_stage = 12;
    array_limits.max_binding_array_sampler_elements_per_shader_stage = 4;
    array_limits.max_binding_array_acceleration_structure_elements_per_shader_stage = 3;
    // acceleration structures: a vertex 1 + b fragment 1, tie at 1.
    assert_eq!(
        merged.validate(&array_limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::AccelerationStructures,
            BindingZone::Stage(ShaderStages::VERTEX.union(ShaderStages::FRAGMENT)),
            0,
            1
        ))
    );
    array_limits.max_acceleration_structures_per_shader_stage = 1;
    assert_eq!(merged.validate(&array_limits, false), Ok(()));
    array_limits.max_buffers_and_acceleration_structures_per_shader_stage = 4;
    assert_eq!(
        merged.validate(&array_limits, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BuffersAndAccelerationStructures,
            BindingZone::Stage(ShaderStages::VERTEX),
            4,
            5
        ))
    );
    array_limits.max_buffers_and_acceleration_structures_per_shader_stage = 5;
    assert_eq!(merged.validate(&array_limits, false), Ok(()));
    // The merged binding-array sampler/AS counters are visible through the
    // earlier checks, too.
    let mut sampler_array_limit = array_limits.clone();
    sampler_array_limit.max_binding_array_sampler_elements_per_shader_stage = 3;
    assert_eq!(
        merged.validate(&sampler_array_limit, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BindingArraySamplerElements,
            BindingZone::Stage(ShaderStages::VERTEX),
            3,
            4
        ))
    );
    let mut as_array_limit = array_limits.clone();
    as_array_limit.max_binding_array_acceleration_structure_elements_per_shader_stage = 2;
    assert_eq!(
        merged.validate(&as_array_limit, false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::BindingArrayAccelerationStructureElements,
            BindingZone::Stage(ShaderStages::VERTEX),
            2,
            3
        ))
    );

    // Pipeline dynamic totals also add across a merge: 8 + 1 dynamic uniforms,
    // 4 + 1 dynamic storage buffers.
    let mut left = BindingTypeMaxCountValidator::default();
    let mut i = 0;
    while i < 8 {
        left.add_binding(&entry(i, ShaderStages::VERTEX, dynamic_uniform_type()));
        i += 1;
    }
    let mut right = BindingTypeMaxCountValidator::default();
    right.add_binding(&entry(0, ShaderStages::COMPUTE, dynamic_uniform_type()));
    left.merge(&right);
    assert_eq!(
        left.validate(&Limits::defaults(), false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::DynamicUniformBuffers,
            BindingZone::Pipeline,
            8,
            9
        ))
    );

    let mut storage_left = BindingTypeMaxCountValidator::default();
    i = 0;
    while i < 4 {
        storage_left.add_binding(&entry(
            i,
            ShaderStages::VERTEX,
            dynamic_storage_type(false),
        ));
        i += 1;
    }
    let mut storage_right = BindingTypeMaxCountValidator::default();
    storage_right.add_binding(&entry(
        0,
        ShaderStages::FRAGMENT,
        dynamic_storage_type(false),
    ));
    storage_left.merge(&storage_right);
    assert_eq!(
        storage_left.validate(&Limits::defaults(), false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::DynamicStorageBuffers,
            BindingZone::Pipeline,
            4,
            5
        ))
    );
}

#[test]
fn validator_validate_binding_arrays_matches_upstream_conflicts() {
    let texture = texture_type(
        float_filterable(),
        TextureViewDimension::D2,
        false,
    );
    let array = with_count(entry(0, ShaderStages::VERTEX, texture), 1);
    let uniform = entry(1, ShaderStages::VERTEX, uniform_type());
    let dynamic_uniform = entry(2, ShaderStages::VERTEX, dynamic_uniform_type());
    let dynamic_storage = entry(3, ShaderStages::VERTEX, dynamic_storage_type(false));
    let external = entry(4, ShaderStages::VERTEX, external_texture_type());
    let uniform_array = with_count(entry(5, ShaderStages::VERTEX, uniform_type()), 4);
    let dynamic_uniform_array = with_count(
        entry(6, ShaderStages::VERTEX, dynamic_uniform_type()),
        2,
    );
    let dynamic_storage_array = with_count(
        entry(7, ShaderStages::VERTEX, dynamic_storage_type(false)),
        2,
    );
    let sampler_array = with_count(entry(8, ShaderStages::VERTEX, sampler_type()), 1);
    let as_array = with_count(entry(9, ShaderStages::VERTEX, accel_type(false)), 1);
    let zero_array = with_count(entry(10, ShaderStages::VERTEX, texture), 0);

    // Without a binding array there is no conflict, even with dynamic buffers
    // and uniform buffers together.
    assert_eq!(
        validator_with_entries(&[uniform, dynamic_uniform, dynamic_storage])
            .validate_binding_arrays(),
        Ok(())
    );
    // Alone, each array or non-array entry is fine.
    let alone = [
        array,
        uniform,
        dynamic_uniform,
        dynamic_storage,
        external,
        uniform_array,
        dynamic_uniform_array,
        dynamic_storage_array,
        sampler_array,
        as_array,
        zero_array,
    ];
    let mut i = 0;
    while i < alone.len() {
        assert_eq!(
            validator_with_entries(&[alone[i]]).validate_binding_arrays(),
            Ok(()),
            "entry {:?} alone",
            alone[i]
        );
        i += 1;
    }

    // Binding array + non-array uniform buffer.
    assert_eq!(
        validator_with_entries(&[array, uniform]).validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer)
    );
    // Binding array + non-array dynamic uniform buffer.
    assert_eq!(
        validator_with_entries(&[array, dynamic_uniform]).validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndDynamicOffsetArray)
    );
    // Binding array + non-array dynamic storage buffer.
    assert_eq!(
        validator_with_entries(&[array, dynamic_storage]).validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndDynamicOffsetArray)
    );
    // The dynamic-offset conflict is checked before the uniform-buffer one.
    assert_eq!(
        validator_with_entries(&[array, uniform, dynamic_storage]).validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndDynamicOffsetArray)
    );

    // Uniform arrays and dynamically offset arrays do not increment the
    // ordinary uniform/dynamic counters, so on their own they do not conflict.
    assert_eq!(
        validator_with_entries(&[uniform_array]).validate_binding_arrays(),
        Ok(())
    );
    assert_eq!(
        validator_with_entries(&[dynamic_uniform_array]).validate_binding_arrays(),
        Ok(())
    );
    assert_eq!(
        validator_with_entries(&[dynamic_storage_array]).validate_binding_arrays(),
        Ok(())
    );
    // ... but an array plus a non-array uniform/dynamic buffer does.
    assert_eq!(
        validator_with_entries(&[uniform_array, uniform]).validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer)
    );
    assert_eq!(
        validator_with_entries(&[uniform_array, dynamic_uniform]).validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndDynamicOffsetArray)
    );
    assert_eq!(
        validator_with_entries(&[sampler_array, uniform]).validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer)
    );
    assert_eq!(
        validator_with_entries(&[as_array, uniform]).validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer)
    );
    assert_eq!(
        validator_with_entries(&[as_array, dynamic_storage]).validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndDynamicOffsetArray)
    );

    // Some(0) still sets the bindless flag, so it conflicts with a uniform
    // buffer even though it adds zero array elements.
    assert_eq!(
        validator_with_entries(&[zero_array, uniform]).validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer)
    );
    assert_eq!(
        validator_with_entries(&[zero_array, dynamic_storage]).validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndDynamicOffsetArray)
    );

    // External textures feed the uniform-buffer counter conservatively, so an
    // external texture plus any binding array is a uniform-buffer conflict.
    assert_eq!(
        validator_with_entries(&[external, array]).validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer)
    );
    assert_eq!(
        validator_with_entries(&[external, sampler_array]).validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer)
    );
    assert_eq!(
        validator_with_entries(&[external, as_array]).validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer)
    );
    // Without a binding array, no dynamic-offset conflict is raised, even
    // though the external texture feeds uniform_buffers.
    assert_eq!(
        validator_with_entries(&[external, dynamic_uniform]).validate_binding_arrays(),
        Ok(())
    );
}

#[test]
fn binding_type_max_count_error_kind_limit_names_match_upstream() {
    let cases = [
        (
            BindingTypeMaxCountErrorKind::DynamicUniformBuffers,
            "max_dynamic_uniform_buffers_per_pipeline_layout",
        ),
        (
            BindingTypeMaxCountErrorKind::DynamicStorageBuffers,
            "max_dynamic_storage_buffers_per_pipeline_layout",
        ),
        (
            BindingTypeMaxCountErrorKind::SampledTextures,
            "max_sampled_textures_per_shader_stage",
        ),
        (
            BindingTypeMaxCountErrorKind::Samplers,
            "max_samplers_per_shader_stage",
        ),
        (
            BindingTypeMaxCountErrorKind::StorageBuffers,
            "max_storage_buffers_per_shader_stage",
        ),
        (
            BindingTypeMaxCountErrorKind::StorageTextures,
            "max_storage_textures_per_shader_stage",
        ),
        (
            BindingTypeMaxCountErrorKind::UniformBuffers,
            "max_uniform_buffers_per_shader_stage",
        ),
        (
            BindingTypeMaxCountErrorKind::BindingArrayElements,
            "max_binding_array_elements_per_shader_stage",
        ),
        (
            BindingTypeMaxCountErrorKind::BindingArraySamplerElements,
            "max_binding_array_sampler_elements_per_shader_stage",
        ),
        (
            BindingTypeMaxCountErrorKind::BindingArrayAccelerationStructureElements,
            "max_binding_array_acceleration_structure_elements_per_shader_stage",
        ),
        (
            BindingTypeMaxCountErrorKind::AccelerationStructures,
            "max_acceleration_structures_per_shader_stage",
        ),
        (
            BindingTypeMaxCountErrorKind::BuffersAndAccelerationStructures,
            "max_buffers_and_acceleration_structures_per_shader_stage",
        ),
    ];
    let mut i = 0;
    while i < cases.len() {
        assert_eq!(cases[i].0.limit_name(), cases[i].1);
        i += 1;
    }
}

// ===========================================================================
// Whole-layout validation: count pass and binding-array conflicts
// ===========================================================================

#[test]
fn layout_count_validation_reports_upstream_payloads_and_boundaries() {
    let defaults = Limits::defaults();
    let ctx = ctx_limits(defaults.clone());
    let texture = texture_type(
        float_filterable(),
        TextureViewDimension::D2,
        false,
    );
    let storage_texture = storage_texture_type(
        StorageTextureAccess::WriteOnly,
        TextureFormat::Rgba8Unorm,
        TextureViewDimension::D2,
    );

    // 17 sampled textures visible from both stages: tie zone, per-stage max.
    expect_layout_too_many(
        validate_bind_group_layout(
            &repeated_entries(17, ShaderStages::VERTEX_FRAGMENT, texture),
            &ctx,
        ),
        BindingTypeMaxCountErrorKind::SampledTextures,
        BindingZone::Stage(ShaderStages::VERTEX.union(ShaderStages::FRAGMENT)),
        16,
        17,
    );
    // Inclusive boundary: exactly 16 passes.
    assert_eq!(
        validate_bind_group_layout(
            &repeated_entries(16, ShaderStages::VERTEX_FRAGMENT, texture),
            &ctx
        ),
        Ok(())
    );

    expect_layout_too_many(
        validate_bind_group_layout(
            &repeated_entries(17, ShaderStages::VERTEX, sampler_type()),
            &ctx,
        ),
        BindingTypeMaxCountErrorKind::Samplers,
        BindingZone::Stage(ShaderStages::VERTEX),
        16,
        17,
    );
    expect_layout_too_many(
        validate_bind_group_layout(
            &repeated_entries(13, ShaderStages::VERTEX, uniform_type()),
            &ctx,
        ),
        BindingTypeMaxCountErrorKind::UniformBuffers,
        BindingZone::Stage(ShaderStages::VERTEX),
        12,
        13,
    );
    expect_layout_too_many(
        validate_bind_group_layout(
            &repeated_entries(9, ShaderStages::VERTEX, storage_type(true)),
            &ctx,
        ),
        BindingTypeMaxCountErrorKind::StorageBuffers,
        BindingZone::Stage(ShaderStages::VERTEX),
        8,
        9,
    );
    expect_layout_too_many(
        validate_bind_group_layout(
            &repeated_entries(5, ShaderStages::VERTEX, storage_texture),
            &ctx,
        ),
        BindingTypeMaxCountErrorKind::StorageTextures,
        BindingZone::Stage(ShaderStages::VERTEX),
        4,
        5,
    );

    // Dynamic pipeline totals.
    expect_layout_too_many(
        validate_bind_group_layout(
            &repeated_entries(9, ShaderStages::VERTEX, dynamic_uniform_type()),
            &ctx,
        ),
        BindingTypeMaxCountErrorKind::DynamicUniformBuffers,
        BindingZone::Pipeline,
        8,
        9,
    );
    expect_layout_too_many(
        validate_bind_group_layout(
            &repeated_entries(
                5,
                ShaderStages::VERTEX,
                dynamic_storage_type(true),
            ),
            &ctx,
        ),
        BindingTypeMaxCountErrorKind::DynamicStorageBuffers,
        BindingZone::Pipeline,
        4,
        5,
    );
    // Dynamic totals count every visibility: TASK-only dynamic uniforms do
    // not feed the per-stage uniform bucket but still exceed the pipeline
    // total of 8.
    expect_layout_too_many(
        validate_bind_group_layout(
            &repeated_entries(9, ShaderStages::TASK, dynamic_uniform_type()),
            &ctx,
        ),
        BindingTypeMaxCountErrorKind::DynamicUniformBuffers,
        BindingZone::Pipeline,
        8,
        9,
    );

    // A non-array acceleration structure uses max_acceleration_structures.
    expect_layout_too_many(
        validate_bind_group_layout(
            &[entry(0, ShaderStages::VERTEX, accel_type(false))],
            &ctx,
        ),
        BindingTypeMaxCountErrorKind::AccelerationStructures,
        BindingZone::Stage(ShaderStages::VERTEX),
        0,
        1,
    );
}

#[test]
fn layout_acceleration_structure_arrays_use_array_counters() {
    let defaults = Limits::defaults();
    let ctx = ctx_limits(defaults.clone());
    let entries = [with_count(
        entry(0, ShaderStages::VERTEX, accel_type(false)),
        3,
    )];

    // First array counter checked: binding_array_elements.
    expect_layout_too_many(
        validate_bind_group_layout(&entries, &ctx),
        BindingTypeMaxCountErrorKind::BindingArrayElements,
        BindingZone::Stage(ShaderStages::VERTEX),
        0,
        3,
    );

    let mut array_ok = defaults.clone();
    array_ok.max_binding_array_elements_per_shader_stage = 3;
    expect_layout_too_many(
        validate_bind_group_layout(&entries, &ctx_limits(array_ok)),
        BindingTypeMaxCountErrorKind::BindingArrayAccelerationStructureElements,
        BindingZone::Stage(ShaderStages::VERTEX),
        0,
        3,
    );

    // With both array limits raised, the array no longer feeds the ordinary
    // acceleration-structure counter (still at its default max of 0) and the
    // layout is accepted.
    let mut arrays_ok = defaults.clone();
    arrays_ok.max_binding_array_elements_per_shader_stage = 3;
    arrays_ok.max_binding_array_acceleration_structure_elements_per_shader_stage = 3;
    assert_eq!(
        validate_bind_group_layout(&entries, &ctx_limits(arrays_ok)),
        Ok(())
    );
}

#[test]
fn layout_counts_external_textures_and_binding_array_totals() {
    let defaults = Limits::defaults();
    let ctx = ctx_limits(defaults.clone());
    let texture = texture_type(
        float_filterable(),
        TextureViewDimension::D2,
        false,
    );
    let external = external_texture_type();

    // Five external textures in vertex+fragment: each contributes 4 sampled
    // textures, so both stages reach 20 > 16 and tie for the maximum.
    expect_layout_too_many(
        validate_bind_group_layout(
            &repeated_entries(5, ShaderStages::VERTEX_FRAGMENT, external),
            &ctx,
        ),
        BindingTypeMaxCountErrorKind::SampledTextures,
        BindingZone::Stage(ShaderStages::VERTEX.union(ShaderStages::FRAGMENT)),
        16,
        20,
    );
    // Four external textures reach exactly 4*4 = 16 sampled textures, 4
    // samplers and 4 uniforms: all within the default limits.
    assert_eq!(
        validate_bind_group_layout(
            &repeated_entries(4, ShaderStages::VERTEX_FRAGMENT, external),
            &ctx
        ),
        Ok(())
    );

    // Three external textures with reduced limits exercise the sampler and
    // uniform parts of the conservative accounting.
    let externals = repeated_entries(3, ShaderStages::VERTEX, external);
    let mut sampled_11 = defaults.clone();
    sampled_11.max_sampled_textures_per_shader_stage = 11;
    expect_layout_too_many(
        validate_bind_group_layout(&externals, &ctx_limits(sampled_11)),
        BindingTypeMaxCountErrorKind::SampledTextures,
        BindingZone::Stage(ShaderStages::VERTEX),
        11,
        12,
    );
    let mut sampler_2 = defaults.clone();
    sampler_2.max_sampled_textures_per_shader_stage = 12;
    sampler_2.max_samplers_per_shader_stage = 2;
    expect_layout_too_many(
        validate_bind_group_layout(&externals, &ctx_limits(sampler_2)),
        BindingTypeMaxCountErrorKind::Samplers,
        BindingZone::Stage(ShaderStages::VERTEX),
        2,
        3,
    );
    let mut uniform_2 = defaults.clone();
    uniform_2.max_sampled_textures_per_shader_stage = 12;
    uniform_2.max_samplers_per_shader_stage = 3;
    uniform_2.max_uniform_buffers_per_shader_stage = 2;
    expect_layout_too_many(
        validate_bind_group_layout(&externals, &ctx_limits(uniform_2)),
        BindingTypeMaxCountErrorKind::UniformBuffers,
        BindingZone::Stage(ShaderStages::VERTEX),
        2,
        3,
    );
    let mut combined_2 = defaults.clone();
    combined_2.max_sampled_textures_per_shader_stage = 12;
    combined_2.max_samplers_per_shader_stage = 3;
    combined_2.max_uniform_buffers_per_shader_stage = 3;
    combined_2.max_buffers_and_acceleration_structures_per_shader_stage = 2;
    expect_layout_too_many(
        validate_bind_group_layout(&externals, &ctx_limits(combined_2)),
        BindingTypeMaxCountErrorKind::BuffersAndAccelerationStructures,
        BindingZone::Stage(ShaderStages::VERTEX),
        2,
        3,
    );

    // Array element totals across types: two texture arrays (3+3) and one
    // sampler array (2) => 8 binding-array elements, 2 sampler-array elements.
    let entries = [
        with_count(entry(0, ShaderStages::VERTEX, texture), 3),
        with_count(entry(1, ShaderStages::VERTEX, texture), 3),
        with_count(entry(2, ShaderStages::VERTEX, sampler_type()), 2),
    ];
    let mut array_7 = defaults.clone();
    array_7.max_binding_array_elements_per_shader_stage = 7;
    expect_layout_too_many(
        validate_bind_group_layout(&entries, &ctx_limits(array_7)),
        BindingTypeMaxCountErrorKind::BindingArrayElements,
        BindingZone::Stage(ShaderStages::VERTEX),
        7,
        8,
    );
    let mut sampler_array_1 = defaults.clone();
    sampler_array_1.max_binding_array_elements_per_shader_stage = 8;
    sampler_array_1.max_binding_array_sampler_elements_per_shader_stage = 1;
    expect_layout_too_many(
        validate_bind_group_layout(&entries, &ctx_limits(sampler_array_1)),
        BindingTypeMaxCountErrorKind::BindingArraySamplerElements,
        BindingZone::Stage(ShaderStages::VERTEX),
        1,
        2,
    );
    let mut arrays_ok = defaults.clone();
    arrays_ok.max_binding_array_elements_per_shader_stage = 8;
    arrays_ok.max_binding_array_sampler_elements_per_shader_stage = 2;
    assert_eq!(
        validate_bind_group_layout(&entries, &ctx_limits(arrays_ok)),
        Ok(())
    );

    // Only arrays: dynamic and uniform buffers with `count` feed neither the
    // ordinary counters nor the dynamic totals, so zero limits for all of
    // those still accept this layout.
    let array_only = [
        with_count(entry(0, ShaderStages::VERTEX, dynamic_uniform_type()), 2),
        with_count(
            entry(1, ShaderStages::VERTEX, dynamic_storage_type(true)),
            3,
        ),
        with_count(entry(2, ShaderStages::VERTEX, uniform_type()), 4),
    ];
    let mut only_array_limits = defaults.clone();
    only_array_limits.max_binding_array_elements_per_shader_stage = 9;
    only_array_limits.max_uniform_buffers_per_shader_stage = 0;
    only_array_limits.max_dynamic_uniform_buffers_per_pipeline_layout = 0;
    only_array_limits.max_dynamic_storage_buffers_per_pipeline_layout = 0;
    only_array_limits.max_storage_buffers_per_shader_stage = 0;
    only_array_limits.max_buffers_and_acceleration_structures_per_shader_stage = 0;
    assert_eq!(
        validate_bind_group_layout(&array_only, &ctx_limits(only_array_limits)),
        Ok(())
    );
}

#[test]
fn layout_count_validation_precedes_binding_array_conflicts() {
    let texture = texture_type(
        float_filterable(),
        TextureViewDimension::D2,
        false,
    );
    // Binding 0 is a texture array, bindings 1 and 2 are uniform buffers.
    // Both a uniform-count violation and a binding-array/uniform conflict are
    // present, as well as a binding-array-elements violation.
    let entries = [
        with_count(entry(0, ShaderStages::COMPUTE, texture), 2),
        entry(1, ShaderStages::COMPUTE, uniform_type()),
        entry(2, ShaderStages::COMPUTE, uniform_type()),
    ];

    // 1. Uniform buffers (12 default, here 1) are checked before arrays.
    let mut uniform_1 = Limits::defaults();
    uniform_1.max_uniform_buffers_per_shader_stage = 1;
    expect_layout_too_many(
        validate_bind_group_layout(&entries, &ctx_limits(uniform_1)),
        BindingTypeMaxCountErrorKind::UniformBuffers,
        BindingZone::Stage(ShaderStages::COMPUTE),
        1,
        2,
    );

    // 2. With the uniform limit raised, binding_array_elements is the next
    //    violation (default 0, count 2), still before the binding-array
    //    conflict check.
    let mut uniform_2 = Limits::defaults();
    uniform_2.max_uniform_buffers_per_shader_stage = 2;
    expect_layout_too_many(
        validate_bind_group_layout(&entries, &ctx_limits(uniform_2)),
        BindingTypeMaxCountErrorKind::BindingArrayElements,
        BindingZone::Stage(ShaderStages::COMPUTE),
        0,
        2,
    );

    // 3. With both count limits satisfied, validate_binding_arrays reports the
    //    conflict.
    let mut counts_ok = Limits::defaults();
    counts_ok.max_uniform_buffers_per_shader_stage = 2;
    counts_ok.max_binding_array_elements_per_shader_stage = 2;
    assert_eq!(
        validate_bind_group_layout(&entries, &ctx_limits(counts_ok)),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer)
    );
}

#[test]
fn layout_binding_array_conflicts_and_non_conflicts() {
    let ctx = ctx_limits(permissive_count_limits());
    let texture = texture_type(
        float_filterable(),
        TextureViewDimension::D2,
        false,
    );
    let external = external_texture_type();

    // Alone, each of these layouts is valid.
    assert_eq!(
        validate_bind_group_layout(
            &[with_count(entry(0, ShaderStages::COMPUTE, texture), 2)],
            &ctx
        ),
        Ok(())
    );
    assert_eq!(
        validate_bind_group_layout(&[entry(0, ShaderStages::COMPUTE, uniform_type())], &ctx),
        Ok(())
    );
    assert_eq!(
        validate_bind_group_layout(
            &[with_count(entry(0, ShaderStages::COMPUTE, uniform_type()), 4)],
            &ctx
        ),
        Ok(())
    );
    assert_eq!(
        validate_bind_group_layout(
            &[with_count(
                entry(0, ShaderStages::COMPUTE, dynamic_uniform_type()),
                2
            )],
            &ctx
        ),
        Ok(())
    );
    assert_eq!(
        validate_bind_group_layout(
            &[with_count(
                entry(0, ShaderStages::COMPUTE, dynamic_storage_type(true)),
                2
            )],
            &ctx
        ),
        Ok(())
    );
    assert_eq!(
        validate_bind_group_layout(&[entry(0, ShaderStages::COMPUTE, external)], &ctx),
        Ok(())
    );
    // Uniform + dynamic buffers without a binding array are not a conflict.
    assert_eq!(
        validate_bind_group_layout(
            &[
                entry(0, ShaderStages::COMPUTE, uniform_type()),
                entry(1, ShaderStages::COMPUTE, dynamic_uniform_type()),
                entry(2, ShaderStages::COMPUTE, dynamic_storage_type(true)),
            ],
            &ctx
        ),
        Ok(())
    );

    // Array + uniform buffer.
    let array_uniform = [
        with_count(entry(0, ShaderStages::COMPUTE, texture), 2),
        entry(1, ShaderStages::COMPUTE, uniform_type()),
    ];
    assert_eq!(
        validate_bind_group_layout(&array_uniform, &ctx),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer)
    );
    // The strict flag does not skip validate_binding_arrays.
    assert_eq!(
        validate_bind_group_layout_with_options(&array_uniform, &ctx, &strict_options()),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer)
    );

    // Array + dynamic uniform buffer.
    let array_dynamic_uniform = [
        with_count(entry(0, ShaderStages::COMPUTE, texture), 2),
        entry(1, ShaderStages::COMPUTE, dynamic_uniform_type()),
    ];
    assert_eq!(
        validate_bind_group_layout(&array_dynamic_uniform, &ctx),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndDynamicOffsetArray)
    );
    // Array + dynamic storage buffer.
    let array_dynamic_storage = [
        with_count(entry(0, ShaderStages::COMPUTE, sampler_type()), 2),
        entry(1, ShaderStages::COMPUTE, dynamic_storage_type(true)),
    ];
    assert_eq!(
        validate_bind_group_layout(&array_dynamic_storage, &ctx),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndDynamicOffsetArray)
    );
    // Dynamic-offset conflict is reported before the uniform conflict.
    assert_eq!(
        validate_bind_group_layout(
            &[
                with_count(entry(0, ShaderStages::COMPUTE, texture), 2),
                entry(1, ShaderStages::COMPUTE, uniform_type()),
                entry(2, ShaderStages::COMPUTE, dynamic_storage_type(true)),
            ],
            &ctx
        ),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndDynamicOffsetArray)
    );

    // Some(0) is still an array and conflicts with a uniform buffer.
    assert_eq!(
        validate_bind_group_layout(
            &[
                with_count(entry(0, ShaderStages::COMPUTE, texture), 0),
                entry(1, ShaderStages::COMPUTE, uniform_type()),
            ],
            &ctx
        ),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer)
    );

    // External textures feed uniform_buffers, so an external texture plus any
    // binding array is a uniform-buffer conflict.
    assert_eq!(
        validate_bind_group_layout(
            &[
                entry(0, ShaderStages::COMPUTE, external),
                with_count(entry(1, ShaderStages::COMPUTE, texture), 1),
            ],
            &ctx
        ),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer)
    );
    // External texture + dynamic storage (no array) has no conflict.
    assert_eq!(
        validate_bind_group_layout(
            &[
                entry(0, ShaderStages::COMPUTE, external),
                entry(1, ShaderStages::COMPUTE, dynamic_storage_type(true)),
            ],
            &ctx
        ),
        Ok(())
    );
}

#[test]
fn layout_per_entry_errors_precede_count_and_conflict_validation() {
    let ctx = ctx_limits(Limits::defaults());
    let texture = texture_type(
        float_filterable(),
        TextureViewDimension::D2,
        false,
    );

    // Binding 0 is a texture array that would violate the default array
    // element limit (0); binding 1 has a per-entry error. Entry validation
    // runs for all entries first, so binding 1's error wins.
    let array = with_count(entry(0, ShaderStages::COMPUTE, texture), 5);
    let bad_texture = entry(
        1,
        ShaderStages::COMPUTE,
        texture_type(float_filterable(), TextureViewDimension::D2, true),
    );
    let expected_entry_error = Err(CreateBindGroupLayoutError::Entry {
        binding: 1,
        error: BindGroupLayoutEntryError::SampleTypeFloatFilterableBindingMultisampled,
    });
    assert_eq!(
        validate_bind_group_layout(&[array, bad_texture], &ctx),
        expected_entry_error
    );
    assert_eq!(
        validate_bind_group_layout(&[bad_texture, array], &ctx),
        expected_entry_error
    );

    // Unknown visibility on binding 0 beats the count violation on binding 1.
    let bad_visibility = entry(
        0,
        ShaderStages(1 << 31),
        uniform_type(),
    );
    let array_one = with_count(entry(1, ShaderStages::COMPUTE, texture), 5);
    assert_eq!(
        validate_bind_group_layout(&[array_one, bad_visibility], &ctx),
        Err(CreateBindGroupLayoutError::InvalidVisibility(ShaderStages(
            1 << 31
        )))
    );

    // A duplicate binding beats both per-entry and count errors.
    let duplicate = [
        with_count(entry(0, ShaderStages::COMPUTE, texture), 5),
        entry(0, ShaderStages::COMPUTE, uniform_type()),
    ];
    assert_eq!(
        validate_bind_group_layout(&duplicate, &ctx),
        Err(CreateBindGroupLayoutError::ConflictBinding(0))
    );

    // An ExternalTexture with a count is an entry-level ArrayUnsupported
    // error (feature supplied by `ctx_limits`) and wins over the count
    // violation of the other array entry.
    let external_array = with_count(
        entry(0, ShaderStages::COMPUTE, external_texture_type()),
        2,
    );
    let other_array = with_count(entry(1, ShaderStages::COMPUTE, texture), 5);
    assert_eq!(
        validate_bind_group_layout(&[external_array, other_array], &ctx),
        Err(CreateBindGroupLayoutError::Entry {
            binding: 0,
            error: BindGroupLayoutEntryError::ArrayUnsupported,
        })
    );
}

#[test]
fn validate_bind_group_layout_with_options_handles_strict_flag() {
    let mut limits = Limits::defaults();
    limits.max_uniform_buffers_per_shader_stage = 100;
    limits.max_storage_buffers_per_shader_stage = 100;
    limits.max_acceleration_structures_per_shader_stage = 100;
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 3;

    let entries = [
        entry(0, ShaderStages::VERTEX, uniform_type()),
        entry(1, ShaderStages::VERTEX, uniform_type()),
        entry(2, ShaderStages::VERTEX, storage_type(true)),
        entry(3, ShaderStages::VERTEX, accel_type(false)),
    ];
    let ctx = ctx_limits(limits.clone());
    let combined_error = Err(CreateBindGroupLayoutError::TooManyBindings(
        max_count_error(
            BindingTypeMaxCountErrorKind::BuffersAndAccelerationStructures,
            BindingZone::Stage(ShaderStages::VERTEX),
            3,
            4,
        ),
    ));

    // Default `validate_bind_group_layout` is strict=false.
    assert_eq!(
        validate_bind_group_layout(&entries, &ctx),
        combined_error
    );
    assert_eq!(
        validate_bind_group_layout_with_options(
            &entries,
            &ctx,
            &BindGroupLayoutValidationOptions::default()
        ),
        combined_error
    );
    // strict_webgpu_compliance skips only the combined check.
    assert_eq!(
        validate_bind_group_layout_with_options(&entries, &ctx, &strict_options()),
        Ok(())
    );

    // strict mode still enforces each individual type limit.
    let mut uniform_1 = limits.clone();
    uniform_1.max_buffers_and_acceleration_structures_per_shader_stage = 100;
    uniform_1.max_uniform_buffers_per_shader_stage = 1;
    let two_uniforms = [
        entry(0, ShaderStages::VERTEX, uniform_type()),
        entry(1, ShaderStages::VERTEX, uniform_type()),
    ];
    expect_layout_too_many(
        validate_bind_group_layout_with_options(
            &two_uniforms,
            &ctx_limits(uniform_1),
            &strict_options(),
        ),
        BindingTypeMaxCountErrorKind::UniformBuffers,
        BindingZone::Stage(ShaderStages::VERTEX),
        1,
        2,
    );

    let mut accel_0 = limits.clone();
    accel_0.max_buffers_and_acceleration_structures_per_shader_stage = 100;
    accel_0.max_acceleration_structures_per_shader_stage = 0;
    expect_layout_too_many(
        validate_bind_group_layout_with_options(
            &[entry(0, ShaderStages::VERTEX, accel_type(false))],
            &ctx_limits(accel_0),
            &strict_options(),
        ),
        BindingTypeMaxCountErrorKind::AccelerationStructures,
        BindingZone::Stage(ShaderStages::VERTEX),
        0,
        1,
    );
}
