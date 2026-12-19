//! Upstream-derived rule, boundary and ordering tests for
//! `src/bind_group_resource.rs`.
//!
//! The expected behaviour mirrors the pinned upstream commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`:
//!
//! * `wgpu-core/src/device/resource.rs`: `create_bind_group_inner` (~3875-4136),
//!   `create_buffer_binding` (~3411-3563), `create_sampler_binding`
//!   (~3565-3612), `create_texture_binding` (~3614-3657),
//!   `texture_use_parameters` (~4171-4365), `create_tlas_binding`
//!   (~3659-3694), `create_external_texture_binding` (~3696-3775),
//!   `create_external_texture_binding_from_view` (~3777-3873) and
//!   `check_array_binding` (~4138-4169);
//! * `wgpu-core/src/binding_model.rs`: `CreateBindGroupError`, `BindingResource`,
//!   `BindGroupDynamicBindingData`, `BufferBinding` and
//!   `BindGroup::validate_dynamic_bindings`;
//! * `wgpu-types/src/texture/format.rs`: `TextureFormat::sample_type`
//!   (~1085-1200), used by `texture_use_parameters`.
//!
//! Only public crate APIs are used. Every test that expects a particular error
//! also pins the earliest check in upstream order where multiple rules are
//! violated (the order is documented in `src/bind_group_resource.rs`).

use wgpu_rattle::bind_group::{
    BindError, BindGroupDynamicBindingData, BindGroupLayoutEntry, BindingType, SamplerBindingType,
    ShaderStages, StorageTextureAccess, TextureSampleType,
};
use wgpu_rattle::bind_group_resource::{
    texture_sample_type, validate_bind_group, validate_bind_group_entry,
    AccelerationStructureResource, BindGroupEntry, BindGroupEntryInfo, BindGroupResourceValidation,
    BindGroupValidationContext, BindingResource, BufferBinding, BufferResource,
    CreateBindGroupError, ExternalTextureResource, LateSizedBufferBinding, SamplerResource,
    TextureBindingUse, TextureViewResource,
};
use wgpu_rattle::binding::BufferBindingType;
use wgpu_rattle::extent::{Extent3d, TextureViewDimension};
use wgpu_rattle::flags::{
    BufferUsages, DownlevelFlags, Features, TextureFormatFeatureFlags, TextureUsages,
};
use wgpu_rattle::format::{TextureFormat, TextureFormatFeatures};
use wgpu_rattle::limits::Limits;
use wgpu_rattle::view::{
    ComponentSwizzle, FormatAspects, ImageSubresourceRange, TextureComponentSwizzle,
    TextureViewInfo, TextureViewSelector,
};

// ---------------------------------------------------------------------------
// Context and metadata helpers
// ---------------------------------------------------------------------------

fn ctx() -> BindGroupValidationContext {
    BindGroupValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
        format_features: TextureFormatFeatures::default(),
        float32_filterable: false,
    }
}

fn ctx_with_features(features: Features) -> BindGroupValidationContext {
    let mut c = ctx();
    c.features = features;
    c
}

fn ctx_with_format_flags(flags: TextureFormatFeatureFlags) -> BindGroupValidationContext {
    let mut c = ctx();
    c.format_features = TextureFormatFeatures {
        allowed_usages: TextureUsages::all(),
        flags,
    };
    c
}

fn ctx_with_float32_filterable(enabled: bool) -> BindGroupValidationContext {
    let mut c = ctx();
    c.float32_filterable = enabled;
    c
}

fn ctx_with_limits(limits: Limits) -> BindGroupValidationContext {
    let mut c = ctx();
    c.limits = limits;
    c
}

fn ctx_with_downlevel(downlevel: DownlevelFlags) -> BindGroupValidationContext {
    let mut c = ctx();
    c.downlevel = downlevel;
    c
}

fn layout_entry(binding: u32, ty: BindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty,
        count: None,
    }
}

fn with_count(mut entry: BindGroupLayoutEntry, count: u32) -> BindGroupLayoutEntry {
    entry.count = Some(count);
    entry
}

fn uniform(min_binding_size: Option<u64>) -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size,
    }
}

fn dynamic_uniform(min_binding_size: Option<u64>) -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Uniform,
        has_dynamic_offset: true,
        min_binding_size,
    }
}

fn storage(read_only: bool, min_binding_size: Option<u64>) -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size,
    }
}

fn dynamic_storage(read_only: bool, min_binding_size: Option<u64>) -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Storage { read_only },
        has_dynamic_offset: true,
        min_binding_size,
    }
}

fn sampler_ty(kind: SamplerBindingType) -> BindingType {
    BindingType::Sampler(kind)
}

fn texture_ty(
    sample_type: TextureSampleType,
    dimension: TextureViewDimension,
    multisampled: bool,
) -> BindingType {
    BindingType::Texture {
        sample_type,
        view_dimension: dimension,
        multisampled,
    }
}

fn storage_texture_ty(
    access: StorageTextureAccess,
    format: TextureFormat,
    dimension: TextureViewDimension,
) -> BindingType {
    BindingType::StorageTexture {
        access,
        format,
        view_dimension: dimension,
    }
}

fn accel_ty(vertex_return: bool) -> BindingType {
    BindingType::AccelerationStructure { vertex_return }
}

fn external_ty() -> BindingType {
    BindingType::ExternalTexture
}

fn float_filterable() -> TextureSampleType {
    TextureSampleType::Float { filterable: true }
}

fn float_non_filterable() -> TextureSampleType {
    TextureSampleType::Float { filterable: false }
}

fn buffer_resource(size: u64, usage: BufferUsages) -> BufferResource {
    BufferResource::new(size, usage)
}

fn buf(size: u64, usage: BufferUsages, offset: u64, binding_size: Option<u64>) -> BindingResource {
    BindingResource::Buffer(BufferBinding::new(
        buffer_resource(size, usage),
        offset,
        binding_size,
    ))
}

fn uniform_buf(size: u64, offset: u64, binding_size: Option<u64>) -> BindingResource {
    buf(size, BufferUsages::UNIFORM, offset, binding_size)
}

fn storage_buf(size: u64, offset: u64, binding_size: Option<u64>) -> BindingResource {
    buf(size, BufferUsages::STORAGE, offset, binding_size)
}

fn sampler(filtering: bool, comparison: bool) -> BindingResource {
    BindingResource::Sampler(SamplerResource::new(filtering, comparison))
}

/// A valid sampled-view resource: sample count 1, aspect from the format,
/// `TEXTURE_BINDING` usage, one mip, identity swizzle.
fn tex_view(format: TextureFormat, dimension: TextureViewDimension) -> TextureViewResource {
    TextureViewResource::new(
        format,
        dimension,
        1,
        FormatAspects::from_format(format),
        TextureUsages::TEXTURE_BINDING,
    )
}

/// A valid storage-view resource: sample count 1, aspect from the format,
/// `STORAGE_BINDING` usage, one mip, identity swizzle.
fn storage_view(format: TextureFormat, dimension: TextureViewDimension) -> TextureViewResource {
    TextureViewResource::new(
        format,
        dimension,
        1,
        FormatAspects::from_format(format),
        TextureUsages::STORAGE_BINDING,
    )
}

fn view_resource(view: TextureViewResource) -> BindingResource {
    BindingResource::TextureView(view)
}

fn non_identity_swizzle() -> TextureComponentSwizzle {
    let mut swizzle = TextureComponentSwizzle::default();
    swizzle.r = ComponentSwizzle::Zero;
    swizzle
}

fn expect_err<T>(result: Result<T, CreateBindGroupError>) -> CreateBindGroupError {
    match result {
        Ok(_) => panic!("expected a CreateBindGroupError, got Ok"),
        Err(error) => error,
    }
}

fn check_one_ctx(
    decl: BindGroupLayoutEntry,
    resource: BindingResource,
    context: &BindGroupValidationContext,
) -> Result<BindGroupResourceValidation, CreateBindGroupError> {
    let binding = decl.binding;
    validate_bind_group(&[decl], &[BindGroupEntry::new(binding, resource)], context)
}

fn check_one(
    decl: BindGroupLayoutEntry,
    resource: BindingResource,
) -> Result<BindGroupResourceValidation, CreateBindGroupError> {
    check_one_ctx(decl, resource, &ctx())
}

fn check_one_err(decl: BindGroupLayoutEntry, resource: BindingResource) -> CreateBindGroupError {
    expect_err(check_one(decl, resource))
}

fn check_one_ctx_err(
    decl: BindGroupLayoutEntry,
    resource: BindingResource,
    context: &BindGroupValidationContext,
) -> CreateBindGroupError {
    expect_err(check_one_ctx(decl, resource, context))
}

// ---------------------------------------------------------------------------
// 1. Texture sample type helper (wgpu-types TextureFormat::sample_type)
// ---------------------------------------------------------------------------

#[test]
fn sample_type_float_formats_are_filterable_float() {
    let formats = [
        TextureFormat::R8Unorm,
        TextureFormat::R8Snorm,
        TextureFormat::Rg8Unorm,
        TextureFormat::Rg8Snorm,
        TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8UnormSrgb,
        TextureFormat::Rgba8Snorm,
        TextureFormat::Bgra8Unorm,
        TextureFormat::Bgra8UnormSrgb,
        TextureFormat::R16Float,
        TextureFormat::Rg16Float,
        TextureFormat::Rgba16Float,
        TextureFormat::Rgb10a2Unorm,
        TextureFormat::Rg11b10Ufloat,
        TextureFormat::R16Unorm,
        TextureFormat::R16Snorm,
        TextureFormat::Rg16Unorm,
        TextureFormat::Rg16Snorm,
        TextureFormat::Rgba16Unorm,
        TextureFormat::Rgba16Snorm,
        TextureFormat::Rgb9e5Ufloat,
    ];
    let mut i = 0;
    while i < formats.len() {
        let format = formats[i];
        assert_eq!(
            texture_sample_type(format, FormatAspects::COLOR, false),
            Some(float_filterable()),
            "format {:?}",
            format
        );
        i += 1;
    }
}

#[test]
fn sample_type_float32_formats_depend_on_float32_filterable() {
    let formats = [
        TextureFormat::R32Float,
        TextureFormat::Rg32Float,
        TextureFormat::Rgba32Float,
    ];
    let mut i = 0;
    while i < formats.len() {
        let format = formats[i];
        assert_eq!(
            texture_sample_type(format, FormatAspects::COLOR, false),
            Some(float_non_filterable()),
            "float32_filterable=false, format {:?}",
            format
        );
        assert_eq!(
            texture_sample_type(format, FormatAspects::COLOR, true),
            Some(float_filterable()),
            "float32_filterable=true, format {:?}",
            format
        );
        i += 1;
    }
}

#[test]
fn sample_type_uint_and_sint_formats() {
    let uint_formats = [
        TextureFormat::R8Uint,
        TextureFormat::Rg8Uint,
        TextureFormat::Rgba8Uint,
        TextureFormat::R16Uint,
        TextureFormat::Rg16Uint,
        TextureFormat::Rgba16Uint,
        TextureFormat::R32Uint,
        TextureFormat::R64Uint,
        TextureFormat::Rg32Uint,
        TextureFormat::Rgba32Uint,
        TextureFormat::Rgb10a2Uint,
    ];
    let mut i = 0;
    while i < uint_formats.len() {
        assert_eq!(
            texture_sample_type(uint_formats[i], FormatAspects::COLOR, false),
            Some(TextureSampleType::Uint),
            "format {:?}",
            uint_formats[i]
        );
        i += 1;
    }

    let sint_formats = [
        TextureFormat::R8Sint,
        TextureFormat::Rg8Sint,
        TextureFormat::Rgba8Sint,
        TextureFormat::R16Sint,
        TextureFormat::Rg16Sint,
        TextureFormat::Rgba16Sint,
        TextureFormat::R32Sint,
        TextureFormat::Rg32Sint,
        TextureFormat::Rgba32Sint,
    ];
    let mut i = 0;
    while i < sint_formats.len() {
        assert_eq!(
            texture_sample_type(sint_formats[i], FormatAspects::COLOR, false),
            Some(TextureSampleType::Sint),
            "format {:?}",
            sint_formats[i]
        );
        i += 1;
    }
}

#[test]
fn sample_type_stencil_depth_and_combined_depth_stencil_formats() {
    assert_eq!(
        texture_sample_type(TextureFormat::Stencil8, FormatAspects::STENCIL, false),
        Some(TextureSampleType::Uint)
    );
    assert_eq!(
        texture_sample_type(TextureFormat::Depth16Unorm, FormatAspects::DEPTH, false),
        Some(TextureSampleType::Depth)
    );
    assert_eq!(
        texture_sample_type(TextureFormat::Depth24Plus, FormatAspects::DEPTH, false),
        Some(TextureSampleType::Depth)
    );
    assert_eq!(
        texture_sample_type(TextureFormat::Depth32Float, FormatAspects::DEPTH, false),
        Some(TextureSampleType::Depth)
    );

    // Combined depth-stencil formats select the sample type from the view's
    // aspect. Both aspects (TextureAspect::All) have no single sample type and
    // yield None, as upstream documents.
    let combined = [
        TextureFormat::Depth24PlusStencil8,
        TextureFormat::Depth32FloatStencil8,
    ];
    let mut i = 0;
    while i < combined.len() {
        let format = combined[i];
        assert_eq!(
            texture_sample_type(format, FormatAspects::DEPTH, false),
            Some(TextureSampleType::Depth),
            "depth-only {:?}",
            format
        );
        assert_eq!(
            texture_sample_type(format, FormatAspects::STENCIL, false),
            Some(TextureSampleType::Uint),
            "stencil-only {:?}",
            format
        );
        assert_eq!(
            texture_sample_type(format, FormatAspects::DEPTH_STENCIL, false),
            None,
            "both aspects {:?}",
            format
        );
        assert_eq!(
            texture_sample_type(format, FormatAspects::COLOR, false),
            None,
            "no depth/stencil bit {:?}",
            format
        );
        i += 1;
    }
}

#[test]
fn sample_type_multiplanar_formats_use_plane_aspects() {
    let planar = [TextureFormat::NV12, TextureFormat::P010];
    let mut i = 0;
    while i < planar.len() {
        let format = planar[i];
        assert_eq!(
            texture_sample_type(format, FormatAspects::PLANE_0, false),
            Some(float_non_filterable()),
            "plane 0 {:?}",
            format
        );
        assert_eq!(
            texture_sample_type(format, FormatAspects::PLANE_1, false),
            Some(float_non_filterable()),
            "plane 1 {:?}",
            format
        );
        assert_eq!(
            texture_sample_type(
                format,
                FormatAspects::PLANE_0.union(FormatAspects::PLANE_1),
                false,
            ),
            None,
            "both planes {:?}",
            format
        );
        assert_eq!(
            texture_sample_type(format, FormatAspects::COLOR, false),
            None,
            "no plane aspect {:?}",
            format
        );
        // Even with FLOAT32_FILTERABLE, planar views are non-filterable.
        assert_eq!(
            texture_sample_type(format, FormatAspects::PLANE_0, true),
            Some(float_non_filterable())
        );
        i += 1;
    }
}

#[test]
fn sample_type_compressed_formats_are_filterable_float() {
    let formats = [
        TextureFormat::Bc1RgbaUnorm,
        TextureFormat::Bc1RgbaUnormSrgb,
        TextureFormat::Bc2RgbaUnorm,
        TextureFormat::Bc2RgbaUnormSrgb,
        TextureFormat::Bc3RgbaUnorm,
        TextureFormat::Bc3RgbaUnormSrgb,
        TextureFormat::Bc4RUnorm,
        TextureFormat::Bc4RSnorm,
        TextureFormat::Bc5RgUnorm,
        TextureFormat::Bc5RgSnorm,
        TextureFormat::Bc6hRgbUfloat,
        TextureFormat::Bc6hRgbFloat,
        TextureFormat::Bc7RgbaUnorm,
        TextureFormat::Bc7RgbaUnormSrgb,
        TextureFormat::Etc2Rgb8Unorm,
        TextureFormat::Etc2Rgb8UnormSrgb,
        TextureFormat::Etc2Rgb8A1Unorm,
        TextureFormat::Etc2Rgb8A1UnormSrgb,
        TextureFormat::Etc2Rgba8Unorm,
        TextureFormat::Etc2Rgba8UnormSrgb,
        TextureFormat::EacR11Unorm,
        TextureFormat::EacR11Snorm,
        TextureFormat::EacRg11Unorm,
        TextureFormat::EacRg11Snorm,
    ];
    let mut i = 0;
    while i < formats.len() {
        assert_eq!(
            texture_sample_type(formats[i], FormatAspects::COLOR, false),
            Some(float_filterable()),
            "format {:?}",
            formats[i]
        );
        i += 1;
    }
}

#[test]
fn sample_type_astc_formats_are_filterable_float() {
    let astc_formats = [
        TextureFormat::Astc {
            block: wgpu_rattle::format::AstcBlock::B4x4,
            channel: wgpu_rattle::format::AstcChannel::Unorm,
        },
        TextureFormat::Astc {
            block: wgpu_rattle::format::AstcBlock::B12x12,
            channel: wgpu_rattle::format::AstcChannel::Hdr,
        },
    ];
    let mut i = 0;
    while i < astc_formats.len() {
        assert_eq!(
            texture_sample_type(astc_formats[i], FormatAspects::COLOR, false),
            Some(float_filterable()),
            "format {:?}",
            astc_formats[i]
        );
        i += 1;
    }
}

#[test]
fn sample_type_covers_every_format_and_plain_formats_ignore_aspects() {
    let all = TextureFormat::all_formats();
    assert_eq!(all.len(), 118);
    let mut i = 0;
    while i < all.len() {
        let format = all[i];
        // Every format is a combined depth-stencil or multi-planar format, or
        // its sample type is independent of the aspect bits.
        let sample_type = texture_sample_type(format, FormatAspects::COLOR, false);
        match format {
            TextureFormat::Depth24PlusStencil8
            | TextureFormat::Depth32FloatStencil8
            | TextureFormat::NV12
            | TextureFormat::P010 => assert_eq!(sample_type, None, "format {:?}", format),
            _ => assert!(
                sample_type.is_some(),
                "plain format {:?} must have a sample type",
                format
            ),
        }
        i += 1;
    }

    // Plain formats ignore an arbitrary aspect bitset, matching upstream's
    // fixed-per-format sample type.
    assert_eq!(
        texture_sample_type(
            TextureFormat::Rgba8Unorm,
            FormatAspects::DEPTH_STENCIL,
            false,
        ),
        Some(float_filterable())
    );
    assert_eq!(
        texture_sample_type(TextureFormat::Depth32Float, FormatAspects::STENCIL, false),
        Some(TextureSampleType::Depth)
    );
}

// ---------------------------------------------------------------------------
// 2. Resource metadata / entry info basics
// ---------------------------------------------------------------------------

#[test]
fn empty_bind_group_is_valid_and_produces_empty_results() {
    let result = validate_bind_group(&[], &[], &ctx()).unwrap();
    assert!(result.entries.is_empty());
    assert!(result.dynamic_binding_info.is_empty());
    assert!(result.late_sized_bindings.is_empty());
}

#[test]
fn constructors_preserve_their_fields() {
    let buffer = BufferResource::new(128, BufferUsages::UNIFORM);
    assert_eq!(buffer.size, 128);
    assert_eq!(buffer.usage, BufferUsages::UNIFORM);

    let binding = BufferBinding::new(buffer, 16, Some(32));
    assert_eq!(binding.buffer, buffer);
    assert_eq!(binding.offset, 16);
    assert_eq!(binding.size, Some(32));

    let sampler = SamplerResource::new(true, false);
    assert_eq!(sampler.filtering, true);
    assert_eq!(sampler.comparison, false);

    let tlas = AccelerationStructureResource::new(true);
    assert_eq!(tlas.allow_ray_hit_vertex_return, true);

    let external = ExternalTextureResource::new();
    assert_eq!(external, ExternalTextureResource);

    let entry = BindGroupEntry::new(7, BindingResource::Sampler(sampler));
    assert_eq!(entry.binding, 7);
    assert_eq!(entry.resource, BindingResource::Sampler(sampler));
}

#[test]
fn texture_view_resource_new_defaults_optional_fields() {
    let view = TextureViewResource::new(
        TextureFormat::Rgba8Unorm,
        TextureViewDimension::D2,
        1,
        FormatAspects::COLOR,
        TextureUsages::TEXTURE_BINDING,
    );
    assert_eq!(view.format, TextureFormat::Rgba8Unorm);
    assert_eq!(view.dimension, TextureViewDimension::D2);
    assert_eq!(view.sample_count, 1);
    assert_eq!(view.aspects, FormatAspects::COLOR);
    assert_eq!(view.usage, TextureUsages::TEXTURE_BINDING);
    assert_eq!(view.mip_level_count, 1);
    assert_eq!(view.swizzle, TextureComponentSwizzle::default());
    assert_eq!(view.texture_binding_view_dimension, None);
}

#[test]
fn texture_view_resource_from_view_info_copies_validated_metadata() {
    let info = TextureViewInfo {
        texture_format: TextureFormat::Rgba8Unorm,
        format: TextureFormat::Rgba8Unorm,
        hal_format: TextureFormat::Rgba8Unorm,
        dimension: TextureViewDimension::D2Array,
        usage: TextureUsages::TEXTURE_BINDING.union(TextureUsages::COPY_SRC),
        range: ImageSubresourceRange::default(),
        aspects: FormatAspects::COLOR,
        sample_count: 1,
        mip_level_count: 3,
        array_layer_count: 2,
        mip_level_end: 3,
        array_layer_end: 2,
        selector: TextureViewSelector {
            base_mip_level: 0,
            mip_level_end: 3,
            base_array_layer: 0,
            array_layer_end: 2,
        },
        render_extent: Ok(Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 2,
        }),
    };
    let view = TextureViewResource::from_view_info(&info);
    assert_eq!(view.format, TextureFormat::Rgba8Unorm);
    assert_eq!(view.dimension, TextureViewDimension::D2Array);
    assert_eq!(view.sample_count, 1);
    assert_eq!(view.aspects, FormatAspects::COLOR);
    assert_eq!(
        view.usage,
        TextureUsages::TEXTURE_BINDING.union(TextureUsages::COPY_SRC)
    );
    assert_eq!(view.mip_level_count, 3);
    assert_eq!(view.swizzle, TextureComponentSwizzle::default());
    assert_eq!(view.texture_binding_view_dimension, None);
}

// ---------------------------------------------------------------------------
// 3. Valid bindings and resolved entry info
// ---------------------------------------------------------------------------

#[test]
fn valid_uniform_buffer_with_explicit_min_size() {
    let result = check_one(
        layout_entry(0, uniform(Some(16))),
        uniform_buf(256, 0, Some(64)),
    )
    .unwrap();
    assert_eq!(result.entries.len(), 1);
    assert_eq!(result.entries[0].binding, 0);
    assert_eq!(result.entries[0].count, 1);
    assert_eq!(result.entries[0].buffer_sizes, vec![64]);
    assert_eq!(result.entries[0].dynamic_binding_info, vec![]);
    assert_eq!(result.entries[0].texture_uses, vec![]);
    assert_eq!(result.entries[0].late_sized_buffer_size, None);
    assert!(result.late_sized_bindings.is_empty());
    assert!(result.dynamic_binding_info.is_empty());
}

#[test]
fn valid_uniform_buffer_without_min_size_is_late_sized() {
    let result = check_one(layout_entry(0, uniform(None)), uniform_buf(100, 0, None)).unwrap();
    assert_eq!(result.entries[0].buffer_sizes, vec![100]);
    assert_eq!(result.entries[0].late_sized_buffer_size, Some(100));
    assert_eq!(
        result.late_sized_bindings,
        vec![LateSizedBufferBinding {
            binding: 0,
            size: 100,
        }]
    );
}

#[test]
fn valid_uniform_buffer_explicit_size_equal_to_buffer_end() {
    let result = check_one(
        layout_entry(0, uniform(Some(256))),
        uniform_buf(256, 0, Some(256)),
    )
    .unwrap();
    assert_eq!(result.entries[0].buffer_sizes, vec![256]);
}

#[test]
fn valid_storage_buffer_read_only_and_read_write() {
    let result = check_one(
        layout_entry(0, storage(true, Some(16))),
        storage_buf(64, 0, Some(32)),
    )
    .unwrap();
    assert_eq!(result.entries[0].buffer_sizes, vec![32]);

    let result = check_one(
        layout_entry(0, storage(false, Some(4))),
        storage_buf(64, 0, Some(32)),
    )
    .unwrap();
    assert_eq!(result.entries[0].buffer_sizes, vec![32]);
}

#[test]
fn valid_storage_buffer_default_size_that_is_aligned() {
    let result = check_one(layout_entry(0, storage(true, None)), storage_buf(64, 0, None)).unwrap();
    assert_eq!(result.entries[0].buffer_sizes, vec![64]);
    assert_eq!(result.entries[0].late_sized_buffer_size, Some(64));
}

#[test]
fn valid_dynamic_uniform_buffer_produces_binding_data() {
    let result = check_one(
        layout_entry(0, dynamic_uniform(Some(128))),
        uniform_buf(1024, 256, Some(128)),
    )
    .unwrap();
    assert_eq!(result.entries[0].buffer_sizes, vec![128]);
    assert_eq!(result.entries[0].late_sized_buffer_size, None);
    assert_eq!(
        result.dynamic_binding_info,
        vec![BindGroupDynamicBindingData {
            binding_idx: 0,
            buffer_size: 1024,
            binding_range_start: 256,
            binding_range_end: 384,
            maximum_dynamic_offset: 640,
            binding_type: BufferBindingType::Uniform,
        }]
    );
    assert_eq!(result.dynamic_binding_info, result.entries[0].dynamic_binding_info);
}

#[test]
fn valid_dynamic_storage_buffer_produces_binding_data_and_late_size() {
    let result = check_one(
        layout_entry(0, dynamic_storage(true, None)),
        storage_buf(1024, 256, None),
    )
    .unwrap();
    assert_eq!(result.entries[0].buffer_sizes, vec![768]);
    assert_eq!(result.entries[0].late_sized_buffer_size, Some(768));
    assert_eq!(
        result.late_sized_bindings,
        vec![LateSizedBufferBinding {
            binding: 0,
            size: 768,
        }]
    );
    assert_eq!(
        result.dynamic_binding_info,
        vec![BindGroupDynamicBindingData {
            binding_idx: 0,
            buffer_size: 1024,
            binding_range_start: 256,
            binding_range_end: 1024,
            maximum_dynamic_offset: 0,
            binding_type: BufferBindingType::Storage { read_only: true },
        }]
    );
}

#[test]
fn valid_dynamic_read_write_storage_uses_storage_binding_type() {
    let result = check_one(
        layout_entry(0, dynamic_storage(false, Some(128))),
        storage_buf(1024, 256, Some(128)),
    )
    .unwrap();
    assert_eq!(
        result.dynamic_binding_info[0].binding_type,
        BufferBindingType::Storage { read_only: false }
    );
    assert_eq!(result.dynamic_binding_info[0].maximum_dynamic_offset, 640);
}

#[test]
fn valid_tlas_bindings() {
    let result = check_one(
        layout_entry(0, accel_ty(false)),
        BindingResource::AccelerationStructure(AccelerationStructureResource::new(false)),
    )
    .unwrap();
    assert_eq!(result.entries[0].count, 1);

    let result = check_one(
        layout_entry(0, accel_ty(true)),
        BindingResource::AccelerationStructure(AccelerationStructureResource::new(true)),
    )
    .unwrap();
    assert_eq!(result.entries[0].count, 1);
}

#[test]
fn valid_prebuilt_external_texture_only_checks_kind() {
    let result = check_one(
        layout_entry(0, external_ty()),
        BindingResource::ExternalTexture(ExternalTextureResource),
    )
    .unwrap();
    assert_eq!(result.entries[0].count, 1);
    assert!(result.entries[0].texture_uses.is_empty());
}

#[test]
fn valid_external_texture_from_view() {
    let result = check_one(
        layout_entry(0, external_ty()),
        view_resource(tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2)),
    )
    .unwrap();
    assert_eq!(result.entries[0].texture_uses, vec![TextureBindingUse::Sampled]);
    assert_eq!(result.entries[0].count, 1);
}

#[test]
fn entry_info_binding_is_sorted_but_decld_binding_is_not_checked_standalone() {
    let decl = layout_entry(99, uniform(None));
    let entry = BindGroupEntry::new(5, uniform_buf(64, 0, None));
    let info = validate_bind_group_entry(&decl, &entry, &ctx()).unwrap();
    assert_eq!(info.binding, 5);
    assert_eq!(info.buffer_sizes, vec![64]);

    // Whole-group validation looks declarations up by the entry's binding.
    let result = validate_bind_group(
        &[layout_entry(5, uniform(None))],
        &[BindGroupEntry::new(5, uniform_buf(64, 0, None))],
        &ctx(),
    )
    .unwrap();
    assert_eq!(result.entries[0].binding, 5);
}

// ---------------------------------------------------------------------------
// 4. Entry count, missing declarations, duplicates and ordering
// ---------------------------------------------------------------------------

#[test]
fn entry_count_mismatch_fewer_entries() {
    let layout = [
        layout_entry(0, uniform(None)),
        layout_entry(1, uniform(None)),
    ];
    let entries = [BindGroupEntry::new(0, uniform_buf(64, 0, None))];
    let error = expect_err(validate_bind_group(&layout, &entries, &ctx()));
    assert_eq!(
        error,
        CreateBindGroupError::BindingsNumMismatch {
            actual: 1,
            expected: 2,
        }
    );
}

#[test]
fn entry_count_mismatch_more_entries() {
    let layout = [layout_entry(0, uniform(None))];
    let entries = [
        BindGroupEntry::new(0, uniform_buf(64, 0, None)),
        BindGroupEntry::new(1, uniform_buf(64, 0, None)),
    ];
    let error = expect_err(validate_bind_group(&layout, &entries, &ctx()));
    assert_eq!(
        error,
        CreateBindGroupError::BindingsNumMismatch {
            actual: 2,
            expected: 1,
        }
    );
}

#[test]
fn entry_count_mismatch_precedes_unknown_binding_and_array_errors() {
    // More entries than layout: the extra binding 9 is unknown, but the count
    // check runs first.
    let layout = [layout_entry(0, uniform(None))];
    let entries = [
        BindGroupEntry::new(0, uniform_buf(64, 0, None)),
        BindGroupEntry::new(9, uniform_buf(64, 0, None)),
    ];
    assert_eq!(
        expect_err(validate_bind_group(&layout, &entries, &ctx())),
        CreateBindGroupError::BindingsNumMismatch {
            actual: 2,
            expected: 1,
        }
    );

    // Entry count is checked before array length checks.
    let layout = [
        with_count(layout_entry(0, uniform(None)), 2),
        layout_entry(1, uniform(None)),
    ];
    let entries = [BindGroupEntry::new(
        0,
        BindingResource::BufferArray(vec![BufferBinding::new(
            buffer_resource(64, BufferUsages::UNIFORM),
            0,
            None,
        )]),
    )];
    assert_eq!(
        expect_err(validate_bind_group(&layout, &entries, &ctx())),
        CreateBindGroupError::BindingsNumMismatch {
            actual: 1,
            expected: 2,
        }
    );
}

#[test]
fn missing_layout_entry_is_a_count_mismatch() {
    let layout = [
        layout_entry(0, uniform(None)),
        layout_entry(1, uniform(None)),
    ];
    let entries = [BindGroupEntry::new(0, uniform_buf(64, 0, None))];
    assert_eq!(
        expect_err(validate_bind_group(&layout, &entries, &ctx())),
        CreateBindGroupError::BindingsNumMismatch {
            actual: 1,
            expected: 2,
        }
    );
}

#[test]
fn unknown_binding_in_equal_length_descriptor_is_missing_declaration() {
    let layout = [
        layout_entry(0, uniform(None)),
        layout_entry(1, uniform(None)),
    ];
    let entries = [
        BindGroupEntry::new(0, uniform_buf(64, 0, None)),
        BindGroupEntry::new(2, uniform_buf(64, 0, None)),
    ];
    let error = expect_err(validate_bind_group(&layout, &entries, &ctx()));
    assert_eq!(error, CreateBindGroupError::MissingBindingDeclaration(2));
}

#[test]
fn missing_declaration_precedes_resource_validation() {
    let layout = [layout_entry(0, uniform(None))];
    let entries = [BindGroupEntry::new(
        5,
        BindingResource::Buffer(BufferBinding::new(
            buffer_resource(0, BufferUsages::empty()),
            3,
            Some(0),
        )),
    )];
    let error = expect_err(validate_bind_group(&layout, &entries, &ctx()));
    assert_eq!(error, CreateBindGroupError::MissingBindingDeclaration(5));
}

#[test]
fn duplicate_binding_is_detected_after_all_entries_validate() {
    // Layout declares bindings 0 and 1; the descriptor binds 0 twice. Both
    // entries look up declarations and validate first; only then does the
    // sorted duplicate scan report DuplicateBinding(0).
    let layout = [
        layout_entry(0, uniform(None)),
        layout_entry(1, uniform(None)),
    ];
    let entries = [
        BindGroupEntry::new(0, uniform_buf(64, 0, None)),
        BindGroupEntry::new(0, uniform_buf(64, 0, None)),
    ];
    let error = expect_err(validate_bind_group(&layout, &entries, &ctx()));
    assert_eq!(error, CreateBindGroupError::DuplicateBinding(0));
}

#[test]
fn duplicate_binding_is_preceded_by_per_entry_error() {
    let layout = [
        layout_entry(0, uniform(None)),
        layout_entry(1, uniform(None)),
    ];
    let entries = [
        BindGroupEntry::new(0, uniform_buf(64, 0, None)),
        BindGroupEntry::new(0, uniform_buf(64, 0, Some(0))),
    ];
    let error = expect_err(validate_bind_group(&layout, &entries, &ctx()));
    assert_eq!(error, CreateBindGroupError::BindingZeroSize);
}

#[test]
fn duplicate_binding_is_preceded_by_missing_declaration() {
    let layout = [
        layout_entry(0, uniform(None)),
        layout_entry(1, uniform(None)),
        layout_entry(2, uniform(None)),
    ];
    let entries = [
        BindGroupEntry::new(0, uniform_buf(64, 0, None)),
        BindGroupEntry::new(0, uniform_buf(64, 0, None)),
        BindGroupEntry::new(3, uniform_buf(64, 0, None)),
    ];
    let error = expect_err(validate_bind_group(&layout, &entries, &ctx()));
    assert_eq!(error, CreateBindGroupError::MissingBindingDeclaration(3));
}

#[test]
fn duplicate_binding_is_preceded_by_array_length_error() {
    let layout = [
        with_count(layout_entry(0, uniform(None)), 2),
        layout_entry(1, uniform(None)),
    ];
    let entries = [
        BindGroupEntry::new(
            0,
            BindingResource::BufferArray(vec![BufferBinding::new(
                buffer_resource(64, BufferUsages::UNIFORM),
                0,
                None,
            )]),
        ),
        BindGroupEntry::new(0, uniform_buf(64, 0, None)),
    ];
    let error = expect_err(validate_bind_group(&layout, &entries, &ctx()));
    // Entry 0 is declared count=2 but provides one element and the
    // PARTIALLY_BOUND_BINDING_ARRAY feature is disabled.
    assert_eq!(
        error,
        CreateBindGroupError::BindingArrayLengthMismatch {
            actual: 1,
            expected: 2,
        }
    );
}

#[test]
fn multiple_duplicates_report_the_smallest_binding() {
    // Sorted bindings: [1, 1, 2, 2]; the first adjacent duplicate is 1.
    let layout = [
        layout_entry(0, uniform(None)),
        layout_entry(1, uniform(None)),
        layout_entry(2, uniform(None)),
        layout_entry(3, uniform(None)),
    ];
    let entries = [
        BindGroupEntry::new(2, uniform_buf(64, 0, None)),
        BindGroupEntry::new(1, uniform_buf(64, 0, None)),
        BindGroupEntry::new(2, uniform_buf(64, 0, None)),
        BindGroupEntry::new(1, uniform_buf(64, 0, None)),
    ];
    let error = expect_err(validate_bind_group(&layout, &entries, &ctx()));
    assert_eq!(error, CreateBindGroupError::DuplicateBinding(1));
}

#[test]
fn descriptor_order_does_not_matter_and_entries_are_sorted_by_binding() {
    let layout = [
        layout_entry(7, uniform(None)),
        layout_entry(2, sampler_ty(SamplerBindingType::NonFiltering)),
        layout_entry(5, dynamic_storage(true, Some(128))),
    ];
    let entries = [
        BindGroupEntry::new(7, uniform_buf(64, 0, None)),
        BindGroupEntry::new(2, sampler(false, false)),
        BindGroupEntry::new(5, storage_buf(1024, 256, Some(128))),
    ];
    let result = validate_bind_group(&layout, &entries, &ctx()).unwrap();
    assert_eq!(result.entries.len(), 3);
    assert_eq!(result.entries[0].binding, 2);
    assert_eq!(result.entries[1].binding, 5);
    assert_eq!(result.entries[2].binding, 7);
    assert_eq!(
        result.late_sized_bindings,
        vec![LateSizedBufferBinding {
            binding: 7,
            size: 64,
        }]
    );
    assert_eq!(result.dynamic_binding_info.len(), 1);
    assert_eq!(result.dynamic_binding_info[0].binding_idx, 5);
}

#[test]
fn late_sized_bindings_follow_ascending_layout_binding_order() {
    let layout = [
        layout_entry(9, uniform(None)),
        layout_entry(3, storage(true, None)),
        layout_entry(5, uniform(None)),
    ];
    let entries = [
        BindGroupEntry::new(9, uniform_buf(32, 0, None)),
        BindGroupEntry::new(5, uniform_buf(96, 0, None)),
        BindGroupEntry::new(3, storage_buf(64, 0, None)),
    ];
    let result = validate_bind_group(&layout, &entries, &ctx()).unwrap();
    assert_eq!(
        result.late_sized_bindings,
        vec![
            LateSizedBufferBinding {
                binding: 3,
                size: 64,
            },
            LateSizedBufferBinding {
                binding: 5,
                size: 96,
            },
            LateSizedBufferBinding {
                binding: 9,
                size: 32,
            },
        ]
    );
    assert_eq!(result.entries[0].binding, 3);
    assert_eq!(result.entries[1].binding, 5);
    assert_eq!(result.entries[2].binding, 9);
}

#[test]
fn late_sized_bindings_include_only_buffer_entries_without_min_size() {
    let layout = [
        layout_entry(0, uniform(Some(8))),
        layout_entry(1, uniform(None)),
        layout_entry(2, sampler_ty(SamplerBindingType::Filtering)),
        layout_entry(3, texture_ty(float_filterable(), TextureViewDimension::D2, false)),
    ];
    let entries = [
        BindGroupEntry::new(0, uniform_buf(64, 0, Some(8))),
        BindGroupEntry::new(1, uniform_buf(64, 0, None)),
        BindGroupEntry::new(2, sampler(true, false)),
        BindGroupEntry::new(
            3,
            view_resource(tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2)),
        ),
    ];
    let result = validate_bind_group(&layout, &entries, &ctx()).unwrap();
    assert_eq!(
        result.late_sized_bindings,
        vec![LateSizedBufferBinding {
            binding: 1,
            size: 64,
        }]
    );
    assert_eq!(result.entries[0].late_sized_buffer_size, None);
    assert_eq!(result.entries[1].late_sized_buffer_size, Some(64));
    assert_eq!(result.entries[2].late_sized_buffer_size, None);
    assert_eq!(result.entries[3].late_sized_buffer_size, None);
}

#[test]
fn downlevel_flags_are_not_consulted() {
    // Upstream create_bind_group_inner reads no downlevel flags. A context
    // with every downlevel flag set and one with none behave identically.
    let layout = [
        layout_entry(0, uniform(None)),
        layout_entry(1, sampler_ty(SamplerBindingType::Filtering)),
        layout_entry(2, texture_ty(float_filterable(), TextureViewDimension::D2, false)),
    ];
    let entries = [
        BindGroupEntry::new(0, uniform_buf(64, 0, None)),
        BindGroupEntry::new(1, sampler(true, false)),
        BindGroupEntry::new(
            2,
            view_resource(tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2)),
        ),
    ];
    let empty = validate_bind_group(&layout, &entries, &ctx_with_downlevel(DownlevelFlags::empty()))
        .unwrap();
    let all_downlevel = DownlevelFlags::VIEW_FORMATS
        .union(DownlevelFlags::ARBITRARY_BINDING_VIEW_DIMENSIONS)
        .union(DownlevelFlags::CUBE_ARRAY_TEXTURES)
        .union(DownlevelFlags::UNRESTRICTED_INDEX_BUFFER)
        .union(DownlevelFlags::INDIRECT_EXECUTION)
        .union(DownlevelFlags::ANISOTROPIC_FILTERING)
        .union(DownlevelFlags::VERTEX_STORAGE)
        .union(DownlevelFlags::FRAGMENT_WRITABLE_STORAGE);
    let all = validate_bind_group(&layout, &entries, &ctx_with_downlevel(all_downlevel)).unwrap();
    assert_eq!(empty, all);
}

// ---------------------------------------------------------------------------
// 5. Buffer binding validation (delegated to src/binding.rs)
// ---------------------------------------------------------------------------

#[test]
fn uniform_buffer_unaligned_offset() {
    let error = check_one_err(
        layout_entry(0, uniform(None)),
        uniform_buf(256, 4, Some(4)),
    );
    assert_eq!(
        error,
        CreateBindGroupError::UnalignedBufferOffset {
            offset: 4,
            limit_name: "min_uniform_buffer_offset_alignment",
            alignment: 256,
        }
    );
}

#[test]
fn storage_buffer_unaligned_offset() {
    let error = check_one_err(
        layout_entry(0, storage(true, None)),
        storage_buf(1024, 32, Some(64)),
    );
    assert_eq!(
        error,
        CreateBindGroupError::UnalignedBufferOffset {
            offset: 32,
            limit_name: "min_storage_buffer_offset_alignment",
            alignment: 256,
        }
    );
}

#[test]
fn buffer_offset_alignment_is_checked_before_usage() {
    // Offset 4 is misaligned and the buffer also lacks UNIFORM usage; the
    // alignment error wins.
    let error = check_one_err(
        layout_entry(0, uniform(None)),
        buf(256, BufferUsages::COPY_DST, 4, Some(4)),
    );
    assert_eq!(
        error,
        CreateBindGroupError::UnalignedBufferOffset {
            offset: 4,
            limit_name: "min_uniform_buffer_offset_alignment",
            alignment: 256,
        }
    );
}

#[test]
fn buffer_offset_alignment_is_checked_before_range() {
    let error = check_one_err(
        layout_entry(0, uniform(None)),
        uniform_buf(64, 4, Some(128)),
    );
    assert_eq!(
        error,
        CreateBindGroupError::UnalignedBufferOffset {
            offset: 4,
            limit_name: "min_uniform_buffer_offset_alignment",
            alignment: 256,
        }
    );
}

#[test]
fn uniform_buffer_missing_usage() {
    let error = check_one_err(
        layout_entry(0, uniform(None)),
        buf(256, BufferUsages::COPY_DST, 0, Some(256)),
    );
    assert_eq!(
        error,
        CreateBindGroupError::MissingBufferUsage {
            required: BufferUsages::UNIFORM,
            provided: BufferUsages::COPY_DST,
        }
    );
}

#[test]
fn storage_buffer_missing_usage() {
    let error = check_one_err(
        layout_entry(0, storage(false, None)),
        buf(256, BufferUsages::UNIFORM, 0, Some(256)),
    );
    assert_eq!(
        error,
        CreateBindGroupError::MissingBufferUsage {
            required: BufferUsages::STORAGE,
            provided: BufferUsages::UNIFORM,
        }
    );
}

#[test]
fn buffer_missing_usage_is_checked_before_zero_size_and_range() {
    let error = check_one_err(
        layout_entry(0, uniform(None)),
        buf(64, BufferUsages::COPY_DST, 0, Some(0)),
    );
    assert_eq!(
        error,
        CreateBindGroupError::MissingBufferUsage {
            required: BufferUsages::UNIFORM,
            provided: BufferUsages::COPY_DST,
        }
    );

    let error = check_one_err(
        layout_entry(0, uniform(None)),
        buf(64, BufferUsages::COPY_DST, 0, Some(128)),
    );
    assert_eq!(
        error,
        CreateBindGroupError::MissingBufferUsage {
            required: BufferUsages::UNIFORM,
            provided: BufferUsages::COPY_DST,
        }
    );
}

#[test]
fn buffer_explicit_zero_size_is_rejected_before_range_resolution() {
    let error = check_one_err(
        layout_entry(0, uniform(None)),
        uniform_buf(256, 256, Some(0)),
    );
    assert_eq!(error, CreateBindGroupError::BindingZeroSize);
}

#[test]
fn buffer_default_size_offset_equals_buffer_size() {
    let error = check_one_err(
        layout_entry(0, uniform(None)),
        uniform_buf(256, 256, None),
    );
    assert_eq!(
        error,
        CreateBindGroupError::BindingOffsetEqualsSize {
            offset: 256,
            buffer_size: 256,
        }
    );
}

#[test]
fn buffer_default_size_offset_too_large() {
    let error = check_one_err(
        layout_entry(0, uniform(None)),
        uniform_buf(128, 256, None),
    );
    assert_eq!(
        error,
        CreateBindGroupError::BindingOffsetTooLarge {
            offset: 256,
            buffer_size: 128,
        }
    );
}

#[test]
fn buffer_explicit_size_past_buffer_end() {
    let error = check_one_err(
        layout_entry(0, uniform(None)),
        uniform_buf(128, 0, Some(256)),
    );
    assert_eq!(
        error,
        CreateBindGroupError::BindingRangeTooLarge {
            offset: 0,
            binding_size: 256,
            buffer_size: 128,
        }
    );
}

#[test]
fn buffer_explicit_size_offset_plus_size_overflow() {
    let offset = 0xffff_ffff_ffff_ff00u64;
    let error = check_one_err(
        layout_entry(0, uniform(None)),
        uniform_buf(1024, offset, Some(512)),
    );
    assert_eq!(
        error,
        CreateBindGroupError::BindingRangeTooLarge {
            offset,
            binding_size: 512,
            buffer_size: 1024,
        }
    );
}

#[test]
fn storage_default_size_must_be_a_multiple_of_four() {
    let error = check_one_err(layout_entry(0, storage(true, None)), storage_buf(10, 0, None));
    assert_eq!(
        error,
        CreateBindGroupError::UnalignedEffectiveBufferBindingSizeForStorage {
            size: 10,
            alignment: 4,
        }
    );
}

#[test]
fn storage_explicit_size_must_be_a_multiple_of_four() {
    let error = check_one_err(
        layout_entry(0, storage(false, None)),
        storage_buf(16, 0, Some(5)),
    );
    assert_eq!(
        error,
        CreateBindGroupError::UnalignedEffectiveBufferBindingSizeForStorage {
            size: 5,
            alignment: 4,
        }
    );
}

#[test]
fn storage_effective_size_alignment_is_checked_before_range_limit() {
    let mut limits = Limits::defaults();
    limits.max_storage_buffer_binding_size = 2;
    let error = check_one_ctx_err(
        layout_entry(0, storage(true, None)),
        storage_buf(8, 0, Some(6)),
        &ctx_with_limits(limits),
    );
    assert_eq!(
        error,
        CreateBindGroupError::UnalignedEffectiveBufferBindingSizeForStorage {
            size: 6,
            alignment: 4,
        }
    );
}

#[test]
fn buffer_range_error_precedes_storage_alignment() {
    // size 5 exceeds buffer size 4, so range resolution fails before the
    // storage effective-size alignment check.
    let error = check_one_err(
        layout_entry(0, storage(true, None)),
        storage_buf(4, 0, Some(5)),
    );
    assert_eq!(
        error,
        CreateBindGroupError::BindingRangeTooLarge {
            offset: 0,
            binding_size: 5,
            buffer_size: 4,
        }
    );
}

#[test]
fn uniform_buffer_range_limit_is_checked() {
    let mut limits = Limits::defaults();
    limits.max_uniform_buffer_binding_size = 16;
    let error = check_one_ctx_err(
        layout_entry(0, uniform(Some(1))),
        uniform_buf(64, 0, Some(17)),
        &ctx_with_limits(limits),
    );
    assert_eq!(
        error,
        CreateBindGroupError::BufferRangeTooLarge {
            binding: 0,
            given: 17,
            limit: 16,
        }
    );
}

#[test]
fn storage_buffer_range_limit_is_checked() {
    let mut limits = Limits::defaults();
    limits.max_storage_buffer_binding_size = 16;
    let error = check_one_ctx_err(
        layout_entry(0, storage(true, Some(1))),
        storage_buf(64, 0, Some(20)),
        &ctx_with_limits(limits),
    );
    assert_eq!(
        error,
        CreateBindGroupError::BufferRangeTooLarge {
            binding: 0,
            given: 20,
            limit: 16,
        }
    );
}

#[test]
fn buffer_range_limit_is_checked_before_min_binding_size() {
    let mut limits = Limits::defaults();
    limits.max_uniform_buffer_binding_size = 16;
    let error = check_one_ctx_err(
        layout_entry(0, uniform(Some(64))),
        uniform_buf(64, 0, Some(17)),
        &ctx_with_limits(limits),
    );
    assert_eq!(
        error,
        CreateBindGroupError::BufferRangeTooLarge {
            binding: 0,
            given: 17,
            limit: 16,
        }
    );
}

#[test]
fn buffer_range_limit_is_inclusive() {
    let mut limits = Limits::defaults();
    limits.max_uniform_buffer_binding_size = 64;
    let result = check_one_ctx(
        layout_entry(0, uniform(Some(64))),
        uniform_buf(64, 0, Some(64)),
        &ctx_with_limits(limits),
    )
    .unwrap();
    assert_eq!(result.entries[0].buffer_sizes, vec![64]);
}

#[test]
fn buffer_binding_size_too_small() {
    let error = check_one_err(
        layout_entry(0, uniform(Some(16))),
        uniform_buf(64, 0, Some(8)),
    );
    assert_eq!(
        error,
        CreateBindGroupError::BindingSizeTooSmall { actual: 8, min: 16 }
    );
}

#[test]
fn buffer_binding_size_equal_to_min_is_accepted() {
    let result = check_one(
        layout_entry(0, uniform(Some(16))),
        uniform_buf(64, 0, Some(16)),
    )
    .unwrap();
    assert_eq!(result.entries[0].buffer_sizes, vec![16]);
}

#[test]
fn buffer_min_binding_size_zero_is_trivially_satisfied_and_not_late_sized() {
    // Option<u64> can represent Some(0); upstream Option<NonZeroU64> cannot.
    // As in crate::binding, Some(0) is a present, trivially satisfied minimum
    // and does not produce a late-sized binding.
    let result = check_one(layout_entry(0, uniform(Some(0))), uniform_buf(8, 0, None)).unwrap();
    assert_eq!(result.entries[0].buffer_sizes, vec![8]);
    assert_eq!(result.entries[0].late_sized_buffer_size, None);
    assert!(result.late_sized_bindings.is_empty());
}

#[test]
fn uniform_buffer_effective_size_need_not_be_a_multiple_of_four() {
    // Only storage bindings have the 4-byte effective-size alignment rule.
    let result = check_one(layout_entry(0, uniform(None)), uniform_buf(5, 0, None)).unwrap();
    assert_eq!(result.entries[0].buffer_sizes, vec![5]);
    assert_eq!(result.entries[0].late_sized_buffer_size, Some(5));
}

#[test]
fn dynamic_binding_data_fields_for_explicit_size() {
    let result = check_one(
        layout_entry(0, dynamic_uniform(Some(64))),
        uniform_buf(1024, 256, Some(64)),
    )
    .unwrap();
    let info = result.dynamic_binding_info[0];
    assert_eq!(info.binding_idx, 0);
    assert_eq!(info.buffer_size, 1024);
    assert_eq!(info.binding_range_start, 256);
    assert_eq!(info.binding_range_end, 320);
    assert_eq!(info.maximum_dynamic_offset, 704);
    assert_eq!(info.binding_type, BufferBindingType::Uniform);
}

#[test]
fn static_bindings_do_not_produce_dynamic_binding_data() {
    let result = check_one(layout_entry(0, uniform(None)), uniform_buf(64, 0, None)).unwrap();
    assert!(result.dynamic_binding_info.is_empty());
    assert!(result.entries[0].dynamic_binding_info.is_empty());
}

// ---------------------------------------------------------------------------
// 6. Sampler binding validation
// ---------------------------------------------------------------------------

fn sampler_result(
    layout_kind: SamplerBindingType,
    filtering: bool,
    comparison: bool,
) -> Result<BindGroupResourceValidation, CreateBindGroupError> {
    check_one(
        layout_entry(0, sampler_ty(layout_kind)),
        sampler(filtering, comparison),
    )
}

#[test]
fn filtering_sampler_accepts_filtering_and_non_filtering_samplers() {
    assert!(sampler_result(SamplerBindingType::Filtering, true, false).is_ok());
    assert!(sampler_result(SamplerBindingType::Filtering, false, false).is_ok());
}

#[test]
fn filtering_sampler_rejects_comparison_samplers() {
    assert_eq!(
        expect_err(sampler_result(SamplerBindingType::Filtering, true, true)),
        CreateBindGroupError::WrongSamplerComparison {
            binding: 0,
            layout_cmp: false,
            sampler_cmp: true,
        }
    );
    assert_eq!(
        expect_err(sampler_result(SamplerBindingType::Filtering, false, true)),
        CreateBindGroupError::WrongSamplerComparison {
            binding: 0,
            layout_cmp: false,
            sampler_cmp: true,
        }
    );
}

#[test]
fn non_filtering_sampler_accepts_only_non_filtering_non_comparison_sampler() {
    assert!(sampler_result(SamplerBindingType::NonFiltering, false, false).is_ok());

    assert_eq!(
        expect_err(sampler_result(SamplerBindingType::NonFiltering, true, false)),
        CreateBindGroupError::WrongSamplerFiltering {
            binding: 0,
            layout_flt: false,
            sampler_flt: true,
        }
    );
    assert_eq!(
        expect_err(sampler_result(SamplerBindingType::NonFiltering, false, true)),
        CreateBindGroupError::WrongSamplerComparison {
            binding: 0,
            layout_cmp: false,
            sampler_cmp: true,
        }
    );
    // Filtering is checked before comparison, as upstream.
    assert_eq!(
        expect_err(sampler_result(SamplerBindingType::NonFiltering, true, true)),
        CreateBindGroupError::WrongSamplerFiltering {
            binding: 0,
            layout_flt: false,
            sampler_flt: true,
        }
    );
}

#[test]
fn comparison_sampler_requires_comparison_and_ignores_filtering() {
    assert!(sampler_result(SamplerBindingType::Comparison, false, true).is_ok());
    assert!(sampler_result(SamplerBindingType::Comparison, true, true).is_ok());

    assert_eq!(
        expect_err(sampler_result(SamplerBindingType::Comparison, false, false)),
        CreateBindGroupError::WrongSamplerComparison {
            binding: 0,
            layout_cmp: true,
            sampler_cmp: false,
        }
    );
    assert_eq!(
        expect_err(sampler_result(SamplerBindingType::Comparison, true, false)),
        CreateBindGroupError::WrongSamplerComparison {
            binding: 0,
            layout_cmp: true,
            sampler_cmp: false,
        }
    );
}

#[test]
fn sampler_checks_use_the_descriptor_binding_index() {
    let error = expect_err(check_one(
        layout_entry(7, sampler_ty(SamplerBindingType::NonFiltering)),
        sampler(true, false),
    ));
    assert_eq!(
        error,
        CreateBindGroupError::WrongSamplerFiltering {
            binding: 7,
            layout_flt: false,
            sampler_flt: true,
        }
    );
}

// ---------------------------------------------------------------------------
// 7. Sampled texture view validation
// ---------------------------------------------------------------------------

fn sampled_result(
    sample_type: TextureSampleType,
    multisampled: bool,
    view: TextureViewResource,
) -> Result<BindGroupResourceValidation, CreateBindGroupError> {
    check_one(
        layout_entry(
            0,
            texture_ty(sample_type, TextureViewDimension::D2, multisampled),
        ),
        view_resource(view),
    )
}

#[test]
fn sampled_texture_uint_and_sint_sample_types() {
    let result = sampled_result(
        TextureSampleType::Uint,
        false,
        tex_view(TextureFormat::Rgba8Uint, TextureViewDimension::D2),
    )
    .unwrap();
    assert_eq!(result.entries[0].texture_uses, vec![TextureBindingUse::Sampled]);

    let result = sampled_result(
        TextureSampleType::Sint,
        false,
        tex_view(TextureFormat::Rgba8Sint, TextureViewDimension::D2),
    )
    .unwrap();
    assert_eq!(result.entries[0].texture_uses, vec![TextureBindingUse::Sampled]);
}

#[test]
fn sampled_texture_uint_rejects_other_sample_types() {
    let error = expect_err(sampled_result(
        TextureSampleType::Uint,
        false,
        tex_view(TextureFormat::Rgba8Sint, TextureViewDimension::D2),
    ));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureSampleType {
            binding: 0,
            layout_sample_type: TextureSampleType::Uint,
            view_format: TextureFormat::Rgba8Sint,
            view_sample_type: TextureSampleType::Sint,
        }
    );

    let error = expect_err(sampled_result(
        TextureSampleType::Uint,
        false,
        tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2),
    ));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureSampleType {
            binding: 0,
            layout_sample_type: TextureSampleType::Uint,
            view_format: TextureFormat::Rgba8Unorm,
            view_sample_type: float_filterable(),
        }
    );
}

#[test]
fn sampled_texture_sint_rejects_uint_view() {
    let error = expect_err(sampled_result(
        TextureSampleType::Sint,
        false,
        tex_view(TextureFormat::Rgba8Uint, TextureViewDimension::D2),
    ));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureSampleType {
            binding: 0,
            layout_sample_type: TextureSampleType::Sint,
            view_format: TextureFormat::Rgba8Uint,
            view_sample_type: TextureSampleType::Uint,
        }
    );
}

#[test]
fn sampled_depth_texture_accepts_depth_views() {
    let result = sampled_result(
        TextureSampleType::Depth,
        false,
        tex_view(TextureFormat::Depth32Float, TextureViewDimension::D2),
    )
    .unwrap();
    assert_eq!(
        result.entries[0].texture_uses,
        vec![TextureBindingUse::SampledDepth]
    );

    // Combined depth-stencil view restricted to the depth aspect.
    let mut view = TextureViewResource::new(
        TextureFormat::Depth24PlusStencil8,
        TextureViewDimension::D2,
        1,
        FormatAspects::DEPTH,
        TextureUsages::TEXTURE_BINDING,
    );
    view.mip_level_count = 1;
    let result = sampled_result(TextureSampleType::Depth, false, view).unwrap();
    assert_eq!(
        result.entries[0].texture_uses,
        vec![TextureBindingUse::SampledDepth]
    );
}

#[test]
fn sampled_depth_texture_rejects_stencil_and_color_views() {
    let mut view = TextureViewResource::new(
        TextureFormat::Depth24PlusStencil8,
        TextureViewDimension::D2,
        1,
        FormatAspects::STENCIL,
        TextureUsages::TEXTURE_BINDING,
    );
    view.mip_level_count = 1;
    let error = expect_err(sampled_result(TextureSampleType::Depth, false, view));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureSampleType {
            binding: 0,
            layout_sample_type: TextureSampleType::Depth,
            view_format: TextureFormat::Depth24PlusStencil8,
            view_sample_type: TextureSampleType::Uint,
        }
    );

    let error = expect_err(sampled_result(
        TextureSampleType::Depth,
        false,
        tex_view(TextureFormat::Stencil8, TextureViewDimension::D2),
    ));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureSampleType {
            binding: 0,
            layout_sample_type: TextureSampleType::Depth,
            view_format: TextureFormat::Stencil8,
            view_sample_type: TextureSampleType::Uint,
        }
    );
}

#[test]
fn sampled_texture_float_compatibility_rules() {
    // Filterable layout accepts a filterable float view.
    assert!(sampled_result(
        float_filterable(),
        false,
        tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2),
    )
    .is_ok());

    // Non-filterable layout accepts any float view.
    assert!(sampled_result(
        float_non_filterable(),
        false,
        tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2),
    )
    .is_ok());

    // Non-filterable layout also accepts depth views.
    assert!(sampled_result(
        float_non_filterable(),
        false,
        tex_view(TextureFormat::Depth32Float, TextureViewDimension::D2),
    )
    .is_ok());

    // Filterable layout rejects depth views.
    let error = expect_err(sampled_result(
        float_filterable(),
        false,
        tex_view(TextureFormat::Depth32Float, TextureViewDimension::D2),
    ));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureSampleType {
            binding: 0,
            layout_sample_type: float_filterable(),
            view_format: TextureFormat::Depth32Float,
            view_sample_type: TextureSampleType::Depth,
        }
    );

    // ... and uint views.
    let error = expect_err(sampled_result(
        float_filterable(),
        false,
        tex_view(TextureFormat::Rgba8Uint, TextureViewDimension::D2),
    ));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureSampleType {
            binding: 0,
            layout_sample_type: float_filterable(),
            view_format: TextureFormat::Rgba8Uint,
            view_sample_type: TextureSampleType::Uint,
        }
    );

    // Non-filterable layout rejects uint views too.
    let error = expect_err(sampled_result(
        float_non_filterable(),
        false,
        tex_view(TextureFormat::Rgba8Uint, TextureViewDimension::D2),
    ));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureSampleType {
            binding: 0,
            layout_sample_type: float_non_filterable(),
            view_format: TextureFormat::Rgba8Uint,
            view_sample_type: TextureSampleType::Uint,
        }
    );
}

#[test]
fn sampled_texture_filterable_layout_and_unfilterable_float_format() {
    // R32Float is inherently unfilterable unless FLOAT32_FILTERABLE is enabled.
    let error = expect_err(sampled_result(
        float_filterable(),
        false,
        tex_view(TextureFormat::R32Float, TextureViewDimension::D2),
    ));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureSampleType {
            binding: 0,
            layout_sample_type: float_filterable(),
            view_format: TextureFormat::R32Float,
            view_sample_type: float_non_filterable(),
        }
    );

    // Feature enabled: R32Float's sample type becomes filterable.
    let result = check_one_ctx(
        layout_entry(0, texture_ty(float_filterable(), TextureViewDimension::D2, false)),
        view_resource(tex_view(TextureFormat::R32Float, TextureViewDimension::D2)),
        &ctx_with_float32_filterable(true),
    )
    .unwrap();
    assert_eq!(result.entries[0].texture_uses, vec![TextureBindingUse::Sampled]);

    // Non-filterable layout accepts R32Float regardless of the feature.
    assert!(sampled_result(
        float_non_filterable(),
        false,
        tex_view(TextureFormat::R32Float, TextureViewDimension::D2),
    )
    .is_ok());
}

#[test]
fn sampled_texture_filterable_layout_uses_format_features_filterable_flag() {
    // Adapter-specific filterable format: layout filterable Float + view R32Float
    // (compat Float{filterable:false}) is accepted when the view format
    // features contain FILTERABLE.
    let result = check_one_ctx(
        layout_entry(0, texture_ty(float_filterable(), TextureViewDimension::D2, false)),
        view_resource(tex_view(TextureFormat::R32Float, TextureViewDimension::D2)),
        &ctx_with_format_flags(TextureFormatFeatureFlags::FILTERABLE),
    )
    .unwrap();
    assert_eq!(result.entries[0].texture_uses, vec![TextureBindingUse::Sampled]);

    // Without FILTERABLE (and without float32_filterable) it is rejected.
    let error = check_one_ctx_err(
        layout_entry(0, texture_ty(float_filterable(), TextureViewDimension::D2, false)),
        view_resource(tex_view(TextureFormat::R32Float, TextureViewDimension::D2)),
        &ctx_with_format_flags(TextureFormatFeatureFlags::empty()),
    );
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureSampleType {
            binding: 0,
            layout_sample_type: float_filterable(),
            view_format: TextureFormat::R32Float,
            view_sample_type: float_non_filterable(),
        }
    );
}

#[test]
fn sampled_texture_float32_filterable_applies_to_all_32bit_float_formats() {
    let formats = [
        TextureFormat::R32Float,
        TextureFormat::Rg32Float,
        TextureFormat::Rgba32Float,
    ];
    let mut i = 0;
    while i < formats.len() {
        let result = check_one_ctx(
            layout_entry(0, texture_ty(float_filterable(), TextureViewDimension::D2, false)),
            view_resource(tex_view(formats[i], TextureViewDimension::D2)),
            &ctx_with_float32_filterable(true),
        )
        .unwrap();
        assert_eq!(
            result.entries[0].texture_uses,
            vec![TextureBindingUse::Sampled],
            "format {:?}",
            formats[i]
        );
        i += 1;
    }
}

#[test]
fn sampled_texture_multisample_must_match() {
    // Layout multisampled, view not.
    let error = expect_err(sampled_result(
        TextureSampleType::Uint,
        true,
        tex_view(TextureFormat::Rgba8Uint, TextureViewDimension::D2),
    ));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureMultisample {
            binding: 0,
            layout_multisampled: true,
            view_samples: 1,
        }
    );

    // Layout not multisampled, view is.
    let mut view = tex_view(TextureFormat::Rgba8Uint, TextureViewDimension::D2);
    view.sample_count = 4;
    let error = expect_err(sampled_result(TextureSampleType::Uint, false, view));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureMultisample {
            binding: 0,
            layout_multisampled: false,
            view_samples: 4,
        }
    );

    // Both multisampled.
    let mut view = tex_view(TextureFormat::Rgba8Uint, TextureViewDimension::D2);
    view.sample_count = 4;
    let result = sampled_result(TextureSampleType::Uint, true, view).unwrap();
    assert_eq!(result.entries[0].texture_uses, vec![TextureBindingUse::Sampled]);
}

#[test]
fn sampled_texture_multisample_is_checked_before_sample_type_and_dimension() {
    // Wrong sample type (Uint layout, float view) and wrong sample count.
    let mut view = tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D3);
    view.sample_count = 1;
    let error = expect_err(sampled_result(TextureSampleType::Uint, true, view));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureMultisample {
            binding: 0,
            layout_multisampled: true,
            view_samples: 1,
        }
    );
}

#[test]
fn sampled_texture_sample_type_is_checked_before_dimension() {
    let error = expect_err(sampled_result(
        TextureSampleType::Uint,
        false,
        tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D3),
    ));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureSampleType {
            binding: 0,
            layout_sample_type: TextureSampleType::Uint,
            view_format: TextureFormat::Rgba8Unorm,
            view_sample_type: float_filterable(),
        }
    );
}

#[test]
fn sampled_texture_dimension_must_match() {
    let error = expect_err(sampled_result(
        TextureSampleType::Uint,
        false,
        tex_view(TextureFormat::Rgba8Uint, TextureViewDimension::D2Array),
    ));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureDimension {
            binding: 0,
            layout_dimension: TextureViewDimension::D2,
            view_dimension: TextureViewDimension::D2Array,
        }
    );
}

#[test]
fn sampled_texture_dimension_is_checked_before_texture_binding_view_dimension() {
    let mut view = tex_view(TextureFormat::Rgba8Uint, TextureViewDimension::D3);
    view.texture_binding_view_dimension = Some(TextureViewDimension::D2Array);
    let error = expect_err(sampled_result(TextureSampleType::Uint, false, view));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureDimension {
            binding: 0,
            layout_dimension: TextureViewDimension::D2,
            view_dimension: TextureViewDimension::D3,
        }
    );
}

#[test]
fn sampled_texture_texture_binding_view_dimension_must_match() {
    let mut view = tex_view(TextureFormat::Rgba8Uint, TextureViewDimension::D2);
    view.texture_binding_view_dimension = Some(TextureViewDimension::D2Array);
    let error = expect_err(sampled_result(TextureSampleType::Uint, false, view));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureBindingViewDimension {
            binding: 0,
            view_dimension: TextureViewDimension::D2,
            texture_binding_view_dimension: TextureViewDimension::D2Array,
        }
    );

    // Matching constraint is accepted.
    let mut view = tex_view(TextureFormat::Rgba8Uint, TextureViewDimension::D2);
    view.texture_binding_view_dimension = Some(TextureViewDimension::D2);
    assert!(sampled_result(TextureSampleType::Uint, false, view).is_ok());
}

#[test]
fn sampled_texture_usage_must_include_texture_binding() {
    let mut view = tex_view(TextureFormat::Rgba8Uint, TextureViewDimension::D2);
    view.usage = TextureUsages::COPY_SRC;
    let error = expect_err(sampled_result(TextureSampleType::Uint, false, view));
    assert_eq!(
        error,
        CreateBindGroupError::MissingTextureUsage {
            required: TextureUsages::TEXTURE_BINDING,
            provided: TextureUsages::COPY_SRC,
        }
    );
}

#[test]
fn sampled_texture_usage_is_checked_after_dimension_rules() {
    let mut view = tex_view(TextureFormat::Rgba8Uint, TextureViewDimension::D2Array);
    view.usage = TextureUsages::COPY_SRC;
    let error = expect_err(sampled_result(TextureSampleType::Uint, false, view));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureDimension {
            binding: 0,
            layout_dimension: TextureViewDimension::D2,
            view_dimension: TextureViewDimension::D2Array,
        }
    );

    let mut view = tex_view(TextureFormat::Rgba8Uint, TextureViewDimension::D2);
    view.texture_binding_view_dimension = Some(TextureViewDimension::D2Array);
    view.usage = TextureUsages::COPY_SRC;
    let error = expect_err(sampled_result(TextureSampleType::Uint, false, view));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureBindingViewDimension {
            binding: 0,
            view_dimension: TextureViewDimension::D2,
            texture_binding_view_dimension: TextureViewDimension::D2Array,
        }
    );
}

#[test]
fn sampled_texture_depth_stencil_aspect_is_checked_first() {
    // Both depth and stencil aspects: depth-stencil error wins over sample
    // type, multisample and dimension errors.
    let mut view = TextureViewResource::new(
        TextureFormat::Depth24PlusStencil8,
        TextureViewDimension::D3,
        1,
        FormatAspects::DEPTH_STENCIL,
        TextureUsages::empty(),
    );
    view.sample_count = 4;
    let error = expect_err(sampled_result(TextureSampleType::Uint, true, view));
    assert_eq!(error, CreateBindGroupError::DepthStencilAspect);

    // It also wins over WrongBindingType, because upstream performs the aspect
    // check before matching the declaration type.
    let error = check_one_err(
        layout_entry(0, sampler_ty(SamplerBindingType::Filtering)),
        view_resource(view),
    );
    assert_eq!(error, CreateBindGroupError::DepthStencilAspect);
}

#[test]
fn sampled_texture_accepts_multiple_mips_and_non_identity_swizzle() {
    // Mip count and swizzle are storage-texture / view-creation rules; the
    // sampled texture branch does not consult them.
    let mut view = tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2);
    view.mip_level_count = 4;
    view.swizzle = non_identity_swizzle();
    let result = sampled_result(float_filterable(), false, view).unwrap();
    assert_eq!(result.entries[0].texture_uses, vec![TextureBindingUse::Sampled]);
}

#[test]
fn sampled_stencil_view_uses_stencil_sampled_use() {
    let result = sampled_result(
        TextureSampleType::Uint,
        false,
        tex_view(TextureFormat::Stencil8, TextureViewDimension::D2),
    )
    .unwrap();
    assert_eq!(
        result.entries[0].texture_uses,
        vec![TextureBindingUse::SampledStencil]
    );
}

#[test]
fn sampled_texture_accepts_non_filterable_planar_views() {
    // NV12 plane 0 yields Float { filterable: false }, accepted by a
    // non-filterable Float declaration.
    let view = TextureViewResource::new(
        TextureFormat::NV12,
        TextureViewDimension::D2,
        1,
        FormatAspects::PLANE_0,
        TextureUsages::TEXTURE_BINDING,
    );
    let result = sampled_result(float_non_filterable(), false, view).unwrap();
    assert_eq!(result.entries[0].texture_uses, vec![TextureBindingUse::Sampled]);
}

#[test]
fn sampled_texture_defensive_invalid_view_aspect_error() {
    // Upstream would panic in sample_type(...).unwrap(); such metadata can
    // only come from a view that skipped view validation. The port returns a
    // documented defensive error instead of aborting.
    let view = TextureViewResource::new(
        TextureFormat::Depth24PlusStencil8,
        TextureViewDimension::D2,
        1,
        FormatAspects::COLOR,
        TextureUsages::TEXTURE_BINDING,
    );
    let error = expect_err(sampled_result(TextureSampleType::Uint, false, view));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureViewAspect {
            binding: 0,
            format: TextureFormat::Depth24PlusStencil8,
            aspects: FormatAspects::COLOR,
        }
    );

    // Multi-planar views selecting both planes have no single sample type.
    let view = TextureViewResource::new(
        TextureFormat::NV12,
        TextureViewDimension::D2,
        1,
        FormatAspects::PLANE_0.union(FormatAspects::PLANE_1),
        TextureUsages::TEXTURE_BINDING,
    );
    let error = expect_err(sampled_result(float_non_filterable(), false, view));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureViewAspect {
            binding: 0,
            format: TextureFormat::NV12,
            aspects: FormatAspects::PLANE_0.union(FormatAspects::PLANE_1),
        }
    );
}

// ---------------------------------------------------------------------------
// 8. Storage texture view validation
// ---------------------------------------------------------------------------

#[test]
fn storage_texture_each_access_maps_to_its_internal_use() {
    let cases = [
        (StorageTextureAccess::ReadOnly, TextureBindingUse::StorageReadOnly),
        (StorageTextureAccess::WriteOnly, TextureBindingUse::StorageWriteOnly),
        (
            StorageTextureAccess::ReadWrite,
            TextureBindingUse::StorageReadWrite,
        ),
        (StorageTextureAccess::Atomic, TextureBindingUse::StorageAtomic),
    ];
    let mut i = 0;
    while i < cases.len() {
        let access = cases[i].0;
        let expected_use = cases[i].1;
        let result = check_one(
            layout_entry(
                0,
                storage_texture_ty(access, TextureFormat::Rgba8Unorm, TextureViewDimension::D2),
            ),
            view_resource(storage_view(
                TextureFormat::Rgba8Unorm,
                TextureViewDimension::D2,
            )),
        )
        .unwrap();
        assert_eq!(
            result.entries[0].texture_uses,
            vec![expected_use],
            "access {:?}",
            access
        );
        assert_eq!(result.entries[0].count, 1);
        i += 1;
    }
}

#[test]
fn storage_texture_access_vs_format_features_is_a_layout_time_check() {
    // create_bind_group_inner does not re-check that the format supports the
    // requested access; validate_bind_group_layout_entry does that when the
    // layout is created. With empty format features and no features, an
    // otherwise valid storage binding still passes and records its access use.
    let result = check_one(
        layout_entry(
            0,
            storage_texture_ty(
                StorageTextureAccess::Atomic,
                TextureFormat::Rgba8Unorm,
                TextureViewDimension::D2,
            ),
        ),
        view_resource(storage_view(
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        )),
    )
    .unwrap();
    assert_eq!(
        result.entries[0].texture_uses,
        vec![TextureBindingUse::StorageAtomic]
    );
}

#[test]
fn storage_texture_format_must_match() {
    let error = check_one_err(
        layout_entry(
            0,
            storage_texture_ty(
                StorageTextureAccess::WriteOnly,
                TextureFormat::Rgba8Uint,
                TextureViewDimension::D2,
            ),
        ),
        view_resource(storage_view(
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        )),
    );
    assert_eq!(
        error,
        CreateBindGroupError::InvalidStorageTextureFormat {
            binding: 0,
            layout_format: TextureFormat::Rgba8Uint,
            view_format: TextureFormat::Rgba8Unorm,
        }
    );
}

#[test]
fn storage_texture_dimension_must_match() {
    let error = check_one_err(
        layout_entry(
            0,
            storage_texture_ty(
                StorageTextureAccess::WriteOnly,
                TextureFormat::Rgba8Unorm,
                TextureViewDimension::D2,
            ),
        ),
        view_resource(storage_view(
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2Array,
        )),
    );
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureDimension {
            binding: 0,
            layout_dimension: TextureViewDimension::D2,
            view_dimension: TextureViewDimension::D2Array,
        }
    );
}

#[test]
fn storage_texture_must_have_a_single_mip_level() {
    let mut view = storage_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2);
    view.mip_level_count = 2;
    let error = check_one_err(
        layout_entry(
            0,
            storage_texture_ty(
                StorageTextureAccess::WriteOnly,
                TextureFormat::Rgba8Unorm,
                TextureViewDimension::D2,
            ),
        ),
        view_resource(view),
    );
    assert_eq!(
        error,
        CreateBindGroupError::InvalidStorageTextureMipLevelCount {
            binding: 0,
            mip_level_count: 2,
        }
    );
}

#[test]
fn storage_texture_must_have_identity_swizzle() {
    let mut view = storage_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2);
    view.swizzle = non_identity_swizzle();
    let error = check_one_err(
        layout_entry(
            0,
            storage_texture_ty(
                StorageTextureAccess::WriteOnly,
                TextureFormat::Rgba8Unorm,
                TextureViewDimension::D2,
            ),
        ),
        view_resource(view),
    );
    assert_eq!(
        error,
        CreateBindGroupError::InvalidStorageTextureSwizzle {
            swizzle: non_identity_swizzle(),
        }
    );
}

#[test]
fn storage_texture_usage_must_include_storage_binding() {
    let mut view = storage_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2);
    view.usage = TextureUsages::TEXTURE_BINDING;
    let error = check_one_err(
        layout_entry(
            0,
            storage_texture_ty(
                StorageTextureAccess::WriteOnly,
                TextureFormat::Rgba8Unorm,
                TextureViewDimension::D2,
            ),
        ),
        view_resource(view),
    );
    assert_eq!(
        error,
        CreateBindGroupError::MissingTextureUsage {
            required: TextureUsages::STORAGE_BINDING,
            provided: TextureUsages::TEXTURE_BINDING,
        }
    );
}

#[test]
fn storage_texture_checks_follow_upstream_order() {
    let access_decl = |format: TextureFormat, dimension: TextureViewDimension| {
        layout_entry(
            0,
            storage_texture_ty(StorageTextureAccess::WriteOnly, format, dimension),
        )
    };

    // Format first: everything else is also wrong.
    let mut view = TextureViewResource::new(
        TextureFormat::Rgba8Unorm,
        TextureViewDimension::D2Array,
        1,
        FormatAspects::COLOR,
        TextureUsages::empty(),
    );
    view.mip_level_count = 2;
    view.swizzle = non_identity_swizzle();
    assert_eq!(
        check_one_err(
            access_decl(TextureFormat::Rgba8Uint, TextureViewDimension::D2),
            view_resource(view)
        ),
        CreateBindGroupError::InvalidStorageTextureFormat {
            binding: 0,
            layout_format: TextureFormat::Rgba8Uint,
            view_format: TextureFormat::Rgba8Unorm,
        }
    );

    // Dimension next.
    assert_eq!(
        check_one_err(
            access_decl(TextureFormat::Rgba8Unorm, TextureViewDimension::D2),
            view_resource(view)
        ),
        CreateBindGroupError::InvalidTextureDimension {
            binding: 0,
            layout_dimension: TextureViewDimension::D2,
            view_dimension: TextureViewDimension::D2Array,
        }
    );

    // Then texture_binding_view_dimension.
    view.dimension = TextureViewDimension::D2;
    view.texture_binding_view_dimension = Some(TextureViewDimension::D2Array);
    assert_eq!(
        check_one_err(
            access_decl(TextureFormat::Rgba8Unorm, TextureViewDimension::D2),
            view_resource(view)
        ),
        CreateBindGroupError::InvalidTextureBindingViewDimension {
            binding: 0,
            view_dimension: TextureViewDimension::D2,
            texture_binding_view_dimension: TextureViewDimension::D2Array,
        }
    );

    // Then mip count (before swizzle and usage).
    view.texture_binding_view_dimension = None;
    assert_eq!(
        check_one_err(
            access_decl(TextureFormat::Rgba8Unorm, TextureViewDimension::D2),
            view_resource(view)
        ),
        CreateBindGroupError::InvalidStorageTextureMipLevelCount {
            binding: 0,
            mip_level_count: 2,
        }
    );

    // Then swizzle (before usage).
    view.mip_level_count = 1;
    assert_eq!(
        check_one_err(
            access_decl(TextureFormat::Rgba8Unorm, TextureViewDimension::D2),
            view_resource(view)
        ),
        CreateBindGroupError::InvalidStorageTextureSwizzle {
            swizzle: non_identity_swizzle(),
        }
    );

    // Usage last.
    view.swizzle = TextureComponentSwizzle::default();
    assert_eq!(
        check_one_err(
            access_decl(TextureFormat::Rgba8Unorm, TextureViewDimension::D2),
            view_resource(view)
        ),
        CreateBindGroupError::MissingTextureUsage {
            required: TextureUsages::STORAGE_BINDING,
            provided: TextureUsages::empty(),
        }
    );
}

#[test]
fn storage_texture_depth_stencil_aspect_is_checked_first() {
    let view = TextureViewResource::new(
        TextureFormat::Depth24PlusStencil8,
        TextureViewDimension::D3,
        1,
        FormatAspects::DEPTH_STENCIL,
        TextureUsages::empty(),
    );
    let error = check_one_err(
        layout_entry(
            0,
            storage_texture_ty(
                StorageTextureAccess::WriteOnly,
                TextureFormat::Depth24PlusStencil8,
                TextureViewDimension::D2,
            ),
        ),
        view_resource(view),
    );
    assert_eq!(error, CreateBindGroupError::DepthStencilAspect);
}

// ---------------------------------------------------------------------------
// 9. External texture bindings
// ---------------------------------------------------------------------------

#[test]
fn external_texture_from_view_accepts_allowed_formats() {
    let formats = [
        TextureFormat::Rgba8Unorm,
        TextureFormat::Bgra8Unorm,
        TextureFormat::Rgba16Float,
    ];
    let mut i = 0;
    while i < formats.len() {
        let result = check_one(
            layout_entry(0, external_ty()),
            view_resource(tex_view(formats[i], TextureViewDimension::D2)),
        )
        .unwrap();
        assert_eq!(
            result.entries[0].texture_uses,
            vec![TextureBindingUse::Sampled],
            "format {:?}",
            formats[i]
        );
        i += 1;
    }
}

#[test]
fn external_texture_from_view_rejects_other_formats() {
    let formats = [
        TextureFormat::Rgba8Uint,
        TextureFormat::Rgba8UnormSrgb,
        TextureFormat::Rgba8Snorm,
        TextureFormat::Depth32Float,
    ];
    let mut i = 0;
    while i < formats.len() {
        let format = formats[i];
        let error = check_one_err(
            layout_entry(0, external_ty()),
            view_resource(tex_view(format, TextureViewDimension::D2)),
        );
        assert_eq!(
            error,
            CreateBindGroupError::InvalidExternalTextureFormat {
                binding: 0,
                format,
            },
            "format {:?}",
            format
        );
        i += 1;
    }
}

#[test]
fn external_texture_from_view_dimension_must_be_d2() {
    let mut view = tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D3);
    // texture_binding_view_dimension is not consulted on this branch.
    view.texture_binding_view_dimension = Some(TextureViewDimension::D2Array);
    let error = check_one_err(layout_entry(0, external_ty()), view_resource(view));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureDimension {
            binding: 0,
            layout_dimension: TextureViewDimension::D2,
            view_dimension: TextureViewDimension::D3,
        }
    );
}

#[test]
fn external_texture_from_view_must_have_a_single_mip_level() {
    let mut view = tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2);
    view.mip_level_count = 2;
    let error = check_one_err(layout_entry(0, external_ty()), view_resource(view));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidExternalTextureMipLevelCount {
            binding: 0,
            mip_level_count: 2,
        }
    );
}

#[test]
fn external_texture_from_view_must_be_single_sampled() {
    let mut view = tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2);
    view.sample_count = 4;
    let error = check_one_err(layout_entry(0, external_ty()), view_resource(view));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureMultisample {
            binding: 0,
            layout_multisampled: false,
            view_samples: 4,
        }
    );
}

#[test]
fn external_texture_from_view_usage_must_include_texture_binding() {
    let mut view = tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2);
    view.usage = TextureUsages::COPY_SRC;
    let error = check_one_err(layout_entry(0, external_ty()), view_resource(view));
    assert_eq!(
        error,
        CreateBindGroupError::MissingTextureUsage {
            required: TextureUsages::TEXTURE_BINDING,
            provided: TextureUsages::COPY_SRC,
        }
    );
}

#[test]
fn external_texture_from_view_checks_follow_upstream_order() {
    let mut view = TextureViewResource::new(
        TextureFormat::Rgba8Uint,
        TextureViewDimension::D3,
        4,
        FormatAspects::COLOR,
        TextureUsages::empty(),
    );
    view.mip_level_count = 2;
    view.texture_binding_view_dimension = Some(TextureViewDimension::D2Array);

    // Dimension first.
    assert_eq!(
        check_one_err(layout_entry(0, external_ty()), view_resource(view)),
        CreateBindGroupError::InvalidTextureDimension {
            binding: 0,
            layout_dimension: TextureViewDimension::D2,
            view_dimension: TextureViewDimension::D3,
        }
    );

    // Then mip count.
    view.dimension = TextureViewDimension::D2;
    assert_eq!(
        check_one_err(layout_entry(0, external_ty()), view_resource(view)),
        CreateBindGroupError::InvalidExternalTextureMipLevelCount {
            binding: 0,
            mip_level_count: 2,
        }
    );

    // Then format.
    view.mip_level_count = 1;
    assert_eq!(
        check_one_err(layout_entry(0, external_ty()), view_resource(view)),
        CreateBindGroupError::InvalidExternalTextureFormat {
            binding: 0,
            format: TextureFormat::Rgba8Uint,
        }
    );

    // Then sample count.
    view.format = TextureFormat::Rgba8Unorm;
    assert_eq!(
        check_one_err(layout_entry(0, external_ty()), view_resource(view)),
        CreateBindGroupError::InvalidTextureMultisample {
            binding: 0,
            layout_multisampled: false,
            view_samples: 4,
        }
    );

    // Then usage. The stale `texture_binding_view_dimension` is never checked
    // on the external-texture branch, and the final Ok proves it.
    view.sample_count = 1;
    assert_eq!(
        check_one_err(layout_entry(0, external_ty()), view_resource(view)),
        CreateBindGroupError::MissingTextureUsage {
            required: TextureUsages::TEXTURE_BINDING,
            provided: TextureUsages::empty(),
        }
    );

    view.usage = TextureUsages::TEXTURE_BINDING;
    let result = check_one(layout_entry(0, external_ty()), view_resource(view)).unwrap();
    assert_eq!(result.entries[0].texture_uses, vec![TextureBindingUse::Sampled]);
}

#[test]
fn external_texture_from_view_ignores_texture_binding_view_dimension() {
    let mut view = tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2);
    view.texture_binding_view_dimension = Some(TextureViewDimension::D2Array);
    let result = check_one(layout_entry(0, external_ty()), view_resource(view)).unwrap();
    assert_eq!(result.entries[0].texture_uses, vec![TextureBindingUse::Sampled]);
}

#[test]
fn external_texture_from_view_depth_stencil_aspect_is_checked_first() {
    let view = TextureViewResource::new(
        TextureFormat::Depth24PlusStencil8,
        TextureViewDimension::D3,
        4,
        FormatAspects::DEPTH_STENCIL,
        TextureUsages::empty(),
    );
    let error = check_one_err(layout_entry(0, external_ty()), view_resource(view));
    assert_eq!(error, CreateBindGroupError::DepthStencilAspect);
}

#[test]
fn external_texture_declaration_with_texture_view_array_runs_array_checks_first() {
    // Layout validation would reject `count` on ExternalTexture; if such a
    // declaration is supplied directly, create_bind_group_inner's array path
    // still runs check_array_binding and then the per-view external checks.
    let views = vec![tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2)];

    let error = check_one_err(
        layout_entry(0, external_ty()),
        BindingResource::TextureViewArray(views.clone()),
    );
    assert_eq!(error, CreateBindGroupError::SingleBindingExpected);

    let result = check_one(
        with_count(layout_entry(0, external_ty()), 1),
        BindingResource::TextureViewArray(views),
    )
    .unwrap();
    assert_eq!(result.entries[0].count, 1);
    assert_eq!(result.entries[0].texture_uses, vec![TextureBindingUse::Sampled]);
}

#[test]
fn prebuilt_external_texture_requires_external_texture_declaration() {
    let error = check_one_err(
        layout_entry(0, uniform(None)),
        BindingResource::ExternalTexture(ExternalTextureResource),
    );
    assert_eq!(
        error,
        CreateBindGroupError::WrongBindingType {
            binding: 0,
            actual: uniform(None),
            expected: "ExternalTexture",
        }
    );
}

#[test]
fn prebuilt_external_texture_does_not_recheck_external_texture_feature() {
    // EXTERNAL_TEXTURE is a layout-creation feature check; the bind-group
    // creation path only matches the declaration kind.
    assert_eq!(ctx().features, Features::empty());
    let result = check_one(
        layout_entry(0, external_ty()),
        BindingResource::ExternalTexture(ExternalTextureResource),
    )
    .unwrap();
    assert_eq!(result.entries[0].count, 1);
}

// ---------------------------------------------------------------------------
// 10. Acceleration structure (TLAS) bindings
// ---------------------------------------------------------------------------

#[test]
fn tlas_vertex_return_flag_rules() {
    // vertex_return false accepts any TLAS.
    assert!(check_one(
        layout_entry(0, accel_ty(false)),
        BindingResource::AccelerationStructure(AccelerationStructureResource::new(false)),
    )
    .is_ok());
    assert!(check_one(
        layout_entry(0, accel_ty(false)),
        BindingResource::AccelerationStructure(AccelerationStructureResource::new(true)),
    )
    .is_ok());

    // vertex_return true requires ALLOW_RAY_HIT_VERTEX_RETURN.
    let error = check_one_err(
        layout_entry(0, accel_ty(true)),
        BindingResource::AccelerationStructure(AccelerationStructureResource::new(false)),
    );
    assert_eq!(error, CreateBindGroupError::MissingTLASVertexReturn { binding: 0 });

    assert!(check_one(
        layout_entry(0, accel_ty(true)),
        BindingResource::AccelerationStructure(AccelerationStructureResource::new(true)),
    )
    .is_ok());
}

#[test]
fn tlas_resource_requires_acceleration_structure_declaration() {
    let error = check_one_err(
        layout_entry(0, uniform(None)),
        BindingResource::AccelerationStructure(AccelerationStructureResource::new(true)),
    );
    assert_eq!(
        error,
        CreateBindGroupError::WrongBindingType {
            binding: 0,
            actual: uniform(None),
            expected: "Tlas",
        }
    );

    let error = check_one_err(
        layout_entry(0, texture_ty(float_filterable(), TextureViewDimension::D2, false)),
        BindingResource::AccelerationStructure(AccelerationStructureResource::new(false)),
    );
    assert_eq!(
        error,
        CreateBindGroupError::WrongBindingType {
            binding: 0,
            actual: texture_ty(float_filterable(), TextureViewDimension::D2, false),
            expected: "Tlas",
        }
    );
}

#[test]
fn acceleration_structure_array_exact_length() {
    let result = check_one(
        with_count(layout_entry(0, accel_ty(true)), 2),
        BindingResource::AccelerationStructureArray(vec![
            AccelerationStructureResource::new(true),
            AccelerationStructureResource::new(true),
        ]),
    )
    .unwrap();
    assert_eq!(result.entries[0].count, 2);
    assert!(result.entries[0].texture_uses.is_empty());
    assert!(result.late_sized_bindings.is_empty());
}

#[test]
fn acceleration_structure_array_checks_every_element() {
    let error = check_one_err(
        with_count(layout_entry(0, accel_ty(true)), 2),
        BindingResource::AccelerationStructureArray(vec![
            AccelerationStructureResource::new(true),
            AccelerationStructureResource::new(false),
        ]),
    );
    assert_eq!(error, CreateBindGroupError::MissingTLASVertexReturn { binding: 0 });
}

#[test]
fn acceleration_structure_array_length_rules() {
    let array = BindingResource::AccelerationStructureArray(vec![
        AccelerationStructureResource::new(false),
    ]);
    let feature = Features::PARTIALLY_BOUND_BINDING_ARRAY;

    // count None.
    assert_eq!(
        check_one_err(layout_entry(0, accel_ty(false)), array.clone()),
        CreateBindGroupError::SingleBindingExpected
    );

    // count 2, one element: length mismatch without the partial feature.
    assert_eq!(
        check_one_err(with_count(layout_entry(0, accel_ty(false)), 2), array.clone()),
        CreateBindGroupError::BindingArrayLengthMismatch {
            actual: 1,
            expected: 2,
        }
    );

    // With the feature, fewer elements than declared is allowed.
    let result = check_one_ctx(
        with_count(layout_entry(0, accel_ty(false)), 2),
        array.clone(),
        &ctx_with_features(feature),
    )
    .unwrap();
    assert_eq!(result.entries[0].count, 1);

    // More elements than declared is always a partial-length mismatch.
    assert_eq!(
        check_one_ctx_err(
            with_count(layout_entry(0, accel_ty(false)), 1),
            BindingResource::AccelerationStructureArray(vec![
                AccelerationStructureResource::new(false),
                AccelerationStructureResource::new(false),
            ]),
            &ctx_with_features(feature),
        ),
        CreateBindGroupError::BindingArrayPartialLengthMismatch {
            actual: 2,
            expected: 1,
        }
    );

    // Array length is checked before per-element vertex-return flags.
    assert_eq!(
        check_one_err(
            with_count(layout_entry(0, accel_ty(true)), 2),
            array,
        ),
        CreateBindGroupError::BindingArrayLengthMismatch {
            actual: 1,
            expected: 2,
        }
    );
}

#[test]
fn acceleration_structure_array_wrong_declaration_kind() {
    let array = BindingResource::AccelerationStructureArray(vec![
        AccelerationStructureResource::new(false),
    ]);
    assert_eq!(
        check_one_err(layout_entry(0, uniform(None)), array.clone()),
        CreateBindGroupError::SingleBindingExpected
    );
    let error = check_one_err(with_count(layout_entry(0, uniform(None)), 1), array);
    assert_eq!(
        error,
        CreateBindGroupError::WrongBindingType {
            binding: 0,
            actual: uniform(None),
            expected: "Tlas",
        }
    );
}

// ---------------------------------------------------------------------------
// 11. Buffer / sampler / texture arrays
// ---------------------------------------------------------------------------

#[test]
fn buffer_array_exact_length_and_late_size_last_element_wins() {
    // Upstream's `late_sizes_by_binding` is keyed by binding index, so for a
    // buffer array (min_binding_size: None) the last element's resolved size
    // is the one stored in late_buffer_binding_sizes.
    let result = check_one(
        with_count(layout_entry(0, uniform(None)), 2),
        BindingResource::BufferArray(vec![
            BufferBinding::new(buffer_resource(8, BufferUsages::UNIFORM), 0, None),
            BufferBinding::new(buffer_resource(16, BufferUsages::UNIFORM), 0, None),
        ]),
    )
    .unwrap();
    assert_eq!(result.entries[0].count, 2);
    assert_eq!(result.entries[0].buffer_sizes, vec![8, 16]);
    assert_eq!(result.entries[0].late_sized_buffer_size, Some(16));
    assert_eq!(
        result.late_sized_bindings,
        vec![LateSizedBufferBinding {
            binding: 0,
            size: 16,
        }]
    );
}

#[test]
fn buffer_array_exact_length_with_explicit_min_size_is_not_late_sized() {
    let result = check_one(
        with_count(layout_entry(0, uniform(Some(16))), 2),
        BindingResource::BufferArray(vec![
            BufferBinding::new(buffer_resource(16, BufferUsages::UNIFORM), 0, None),
            BufferBinding::new(buffer_resource(32, BufferUsages::UNIFORM), 0, None),
        ]),
    )
    .unwrap();
    assert_eq!(result.entries[0].buffer_sizes, vec![16, 32]);
    assert_eq!(result.entries[0].late_sized_buffer_size, None);
    assert!(result.late_sized_bindings.is_empty());
}

#[test]
fn buffer_array_partial_feature_allows_fewer_elements() {
    let layout = with_count(layout_entry(0, uniform(None)), 3);
    let array = BindingResource::BufferArray(vec![
        BufferBinding::new(buffer_resource(8, BufferUsages::UNIFORM), 0, None),
        BufferBinding::new(buffer_resource(12, BufferUsages::UNIFORM), 0, None),
    ]);
    let feature = Features::PARTIALLY_BOUND_BINDING_ARRAY;

    assert_eq!(
        check_one_err(layout.clone(), array.clone()),
        CreateBindGroupError::BindingArrayLengthMismatch {
            actual: 2,
            expected: 3,
        }
    );

    let result = check_one_ctx(layout, array, &ctx_with_features(feature)).unwrap();
    assert_eq!(result.entries[0].count, 2);
    assert_eq!(result.entries[0].buffer_sizes, vec![8, 12]);
    assert_eq!(result.entries[0].late_sized_buffer_size, Some(12));
}

#[test]
fn buffer_array_more_elements_than_declared_is_always_partial_mismatch() {
    let layout = with_count(layout_entry(0, uniform(None)), 2);
    let array = BindingResource::BufferArray(vec![
        BufferBinding::new(buffer_resource(8, BufferUsages::UNIFORM), 0, None),
        BufferBinding::new(buffer_resource(8, BufferUsages::UNIFORM), 0, None),
        BufferBinding::new(buffer_resource(8, BufferUsages::UNIFORM), 0, None),
    ]);
    // Even with the partial-binding feature enabled, count < num is the
    // "declared at most N items" error.
    let error = check_one_ctx_err(
        layout,
        array,
        &ctx_with_features(Features::PARTIALLY_BOUND_BINDING_ARRAY),
    );
    assert_eq!(
        error,
        CreateBindGroupError::BindingArrayPartialLengthMismatch {
            actual: 3,
            expected: 2,
        }
    );
}

#[test]
fn buffer_array_zero_length_ordering_and_port_zero_count() {
    let feature = Features::PARTIALLY_BOUND_BINDING_ARRAY;
    let empty: Vec<BufferBinding> = Vec::new();

    // Declared count 2, zero provided: without the feature the length mismatch
    // wins; with the feature, the zero-length check reports.
    assert_eq!(
        check_one_err(
            with_count(layout_entry(0, uniform(None)), 2),
            BindingResource::BufferArray(empty.clone()),
        ),
        CreateBindGroupError::BindingArrayLengthMismatch {
            actual: 0,
            expected: 2,
        }
    );
    assert_eq!(
        check_one_ctx_err(
            with_count(layout_entry(0, uniform(None)), 2),
            BindingResource::BufferArray(empty.clone()),
            &ctx_with_features(feature),
        ),
        CreateBindGroupError::BindingArrayZeroLength
    );

    // Some(0) is representable in this port. count == 0 with zero elements is
    // always a zero-length array; with one element it is a partial mismatch.
    assert_eq!(
        check_one_err(
            with_count(layout_entry(0, uniform(None)), 0),
            BindingResource::BufferArray(empty.clone()),
        ),
        CreateBindGroupError::BindingArrayZeroLength
    );
    assert_eq!(
        check_one_err(
            with_count(layout_entry(0, uniform(None)), 0),
            BindingResource::BufferArray(vec![BufferBinding::new(
                buffer_resource(8, BufferUsages::UNIFORM),
                0,
                None,
            )]),
        ),
        CreateBindGroupError::BindingArrayPartialLengthMismatch {
            actual: 1,
            expected: 0,
        }
    );
}

#[test]
fn buffer_array_count_none_is_single_binding_expected() {
    let array = BindingResource::BufferArray(vec![BufferBinding::new(
        buffer_resource(8, BufferUsages::UNIFORM),
        0,
        None,
    )]);
    assert_eq!(
        check_one_err(layout_entry(0, uniform(None)), array.clone()),
        CreateBindGroupError::SingleBindingExpected
    );
    // Even with the partial-binding feature, `count: None` is not an array.
    assert_eq!(
        check_one_ctx_err(
            layout_entry(0, uniform(None)),
            array,
            &ctx_with_features(Features::PARTIALLY_BOUND_BINDING_ARRAY),
        ),
        CreateBindGroupError::SingleBindingExpected
    );
}

#[test]
fn buffer_array_checks_count_before_declaration_kind_and_elements() {
    let array = |buffers: Vec<BufferBinding>| BindingResource::BufferArray(buffers);

    // Wrong declaration kind (sampler) with count None: the array check wins.
    assert_eq!(
        check_one_err(
            layout_entry(0, sampler_ty(SamplerBindingType::Filtering)),
            array(vec![BufferBinding::new(
                buffer_resource(0, BufferUsages::empty()),
                3,
                Some(0),
            )]),
        ),
        CreateBindGroupError::SingleBindingExpected
    );

    // count 1 matches, so the first element's declaration-kind check fires.
    let error = check_one_err(
        with_count(
            layout_entry(0, sampler_ty(SamplerBindingType::Filtering)),
            1,
        ),
        array(vec![BufferBinding::new(
            buffer_resource(64, BufferUsages::UNIFORM),
            0,
            Some(16),
        )]),
    );
    assert_eq!(
        error,
        CreateBindGroupError::WrongBindingType {
            binding: 0,
            actual: sampler_ty(SamplerBindingType::Filtering),
            expected: "UniformBuffer, StorageBuffer or ReadonlyStorageBuffer",
        }
    );

    // Count mismatch wins over an invalid element.
    let error = check_one_err(
        with_count(layout_entry(0, uniform(None)), 2),
        array(vec![BufferBinding::new(
            buffer_resource(0, BufferUsages::empty()),
            3,
            Some(0),
        )]),
    );
    assert_eq!(
        error,
        CreateBindGroupError::BindingArrayLengthMismatch {
            actual: 1,
            expected: 2,
        }
    );
}

#[test]
fn buffer_array_validates_every_element_and_reports_its_binding() {
    let layout = with_count(layout_entry(6, uniform(None)), 2);
    let error = expect_err(check_one(
        layout,
        BindingResource::BufferArray(vec![
            BufferBinding::new(buffer_resource(16, BufferUsages::UNIFORM), 0, Some(8)),
            BufferBinding::new(buffer_resource(16, BufferUsages::COPY_DST), 0, Some(8)),
        ]),
    ));
    assert_eq!(
        error,
        CreateBindGroupError::MissingBufferUsage {
            required: BufferUsages::UNIFORM,
            provided: BufferUsages::COPY_DST,
        }
    );

    let error = expect_err(check_one(
        with_count(layout_entry(0, uniform(Some(16))), 2),
        BindingResource::BufferArray(vec![
            BufferBinding::new(buffer_resource(32, BufferUsages::UNIFORM), 0, Some(16)),
            BufferBinding::new(buffer_resource(32, BufferUsages::UNIFORM), 0, Some(8)),
        ]),
    ));
    assert_eq!(
        error,
        CreateBindGroupError::BindingSizeTooSmall {
            actual: 8,
            min: 16,
        }
    );
}

#[test]
fn buffer_array_dynamic_elements_record_binding_data_in_element_order() {
    let layout = with_count(layout_entry(0, dynamic_uniform(None)), 2);
    let entries = [BindGroupEntry::new(
        0,
        BindingResource::BufferArray(vec![
            BufferBinding::new(buffer_resource(2048, BufferUsages::UNIFORM), 0, Some(256)),
            BufferBinding::new(buffer_resource(2048, BufferUsages::UNIFORM), 256, Some(256)),
        ]),
    )];
    let result = validate_bind_group(&[layout], &entries, &ctx()).unwrap();
    assert_eq!(result.entries[0].count, 2);
    assert_eq!(result.entries[0].buffer_sizes, vec![256, 256]);
    assert_eq!(result.entries[0].late_sized_buffer_size, Some(256));
    assert_eq!(result.late_sized_bindings.len(), 1);
    assert_eq!(
        result.late_sized_bindings[0],
        LateSizedBufferBinding {
            binding: 0,
            size: 256,
        }
    );
    assert_eq!(result.dynamic_binding_info.len(), 2);
    assert_eq!(
        result.dynamic_binding_info[0],
        BindGroupDynamicBindingData {
            binding_idx: 0,
            buffer_size: 2048,
            binding_range_start: 0,
            binding_range_end: 256,
            maximum_dynamic_offset: 1792,
            binding_type: BufferBindingType::Uniform,
        }
    );
    assert_eq!(
        result.dynamic_binding_info[1],
        BindGroupDynamicBindingData {
            binding_idx: 0,
            buffer_size: 2048,
            binding_range_start: 256,
            binding_range_end: 512,
            maximum_dynamic_offset: 1536,
            binding_type: BufferBindingType::Uniform,
        }
    );

    // Offsets are positional in element order within the sorted binding.
    assert!(result
        .validate_dynamic_offsets(0, &[256, 256], &Limits::defaults())
        .is_ok());
    assert_eq!(
        result
            .validate_dynamic_offsets(0, &[0, 2048], &Limits::defaults())
            .unwrap_err(),
        BindError::DynamicBindingOutOfBounds {
            group: 0,
            binding: 0,
            idx: 1,
            offset: 2048,
            buffer_size: 2048,
            binding_range_start: 256,
            binding_range_end: 512,
            maximum_dynamic_offset: 1536,
        }
    );
    assert_eq!(
        result
            .validate_dynamic_offsets(0, &[0], &Limits::defaults())
            .unwrap_err(),
        BindError::MismatchedDynamicOffsetCount {
            group: 0,
            expected: 2,
            actual: 1,
        }
    );
}

#[test]
fn sampler_array_exact_length_and_elements() {
    let result = check_one(
        with_count(layout_entry(0, sampler_ty(SamplerBindingType::NonFiltering)), 2),
        BindingResource::SamplerArray(vec![
            SamplerResource::new(false, false),
            SamplerResource::new(false, false),
        ]),
    )
    .unwrap();
    assert_eq!(result.entries[0].count, 2);
    assert!(result.entries[0].texture_uses.is_empty());

    let error = check_one_err(
        with_count(layout_entry(0, sampler_ty(SamplerBindingType::NonFiltering)), 2),
        BindingResource::SamplerArray(vec![
            SamplerResource::new(false, false),
            SamplerResource::new(true, false),
        ]),
    );
    assert_eq!(
        error,
        CreateBindGroupError::WrongSamplerFiltering {
            binding: 0,
            layout_flt: false,
            sampler_flt: true,
        }
    );
}

#[test]
fn sampler_array_length_and_kind_rules() {
    let one = BindingResource::SamplerArray(vec![SamplerResource::new(false, false)]);
    let feature = Features::PARTIALLY_BOUND_BINDING_ARRAY;

    assert_eq!(
        check_one_err(
            layout_entry(0, sampler_ty(SamplerBindingType::NonFiltering)),
            one.clone(),
        ),
        CreateBindGroupError::SingleBindingExpected
    );

    assert_eq!(
        check_one_err(
            with_count(layout_entry(0, sampler_ty(SamplerBindingType::NonFiltering)), 2),
            one.clone(),
        ),
        CreateBindGroupError::BindingArrayLengthMismatch {
            actual: 1,
            expected: 2,
        }
    );

    let result = check_one_ctx(
        with_count(layout_entry(0, sampler_ty(SamplerBindingType::NonFiltering)), 2),
        one,
        &ctx_with_features(feature),
    )
    .unwrap();
    assert_eq!(result.entries[0].count, 1);

    assert_eq!(
        check_one_ctx_err(
            with_count(layout_entry(0, sampler_ty(SamplerBindingType::NonFiltering)), 1),
            BindingResource::SamplerArray(vec![
                SamplerResource::new(false, false),
                SamplerResource::new(false, false),
            ]),
            &ctx_with_features(feature),
        ),
        CreateBindGroupError::BindingArrayPartialLengthMismatch {
            actual: 2,
            expected: 1,
        }
    );

    // Wrong declaration kind with matching count: element validation reports.
    let error = check_one_err(
        with_count(layout_entry(0, uniform(None)), 1),
        BindingResource::SamplerArray(vec![SamplerResource::new(false, false)]),
    );
    assert_eq!(
        error,
        CreateBindGroupError::WrongBindingType {
            binding: 0,
            actual: uniform(None),
            expected: "Sampler",
        }
    );
}

#[test]
fn sampler_array_zero_length_ordering() {
    let empty: Vec<SamplerResource> = Vec::new();
    let feature = Features::PARTIALLY_BOUND_BINDING_ARRAY;

    assert_eq!(
        check_one_err(
            with_count(layout_entry(0, sampler_ty(SamplerBindingType::NonFiltering)), 2),
            BindingResource::SamplerArray(empty.clone()),
        ),
        CreateBindGroupError::BindingArrayLengthMismatch {
            actual: 0,
            expected: 2,
        }
    );
    assert_eq!(
        check_one_ctx_err(
            with_count(layout_entry(0, sampler_ty(SamplerBindingType::NonFiltering)), 2),
            BindingResource::SamplerArray(empty),
            &ctx_with_features(feature),
        ),
        CreateBindGroupError::BindingArrayZeroLength
    );
}

#[test]
fn texture_view_array_exact_length_and_per_element_uses() {
    let layout = with_count(
        layout_entry(0, texture_ty(float_non_filterable(), TextureViewDimension::D2, false)),
        2,
    );
    let result = check_one(
        layout.clone(),
        BindingResource::TextureViewArray(vec![
            tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2),
            tex_view(TextureFormat::Depth32Float, TextureViewDimension::D2),
        ]),
    )
    .unwrap();
    assert_eq!(result.entries[0].count, 2);
    assert_eq!(
        result.entries[0].texture_uses,
        vec![
            TextureBindingUse::Sampled,
            TextureBindingUse::SampledDepth,
        ]
    );
}

#[test]
fn texture_view_array_validates_every_element() {
    let error = check_one_err(
        with_count(
            layout_entry(0, texture_ty(float_filterable(), TextureViewDimension::D2, false)),
            2,
        ),
        BindingResource::TextureViewArray(vec![
            tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2),
            tex_view(TextureFormat::Rgba8Uint, TextureViewDimension::D2),
        ]),
    );
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureSampleType {
            binding: 0,
            layout_sample_type: float_filterable(),
            view_format: TextureFormat::Rgba8Uint,
            view_sample_type: TextureSampleType::Uint,
        }
    );

    let error = check_one_err(
        with_count(
            layout_entry(0, texture_ty(float_filterable(), TextureViewDimension::D2, false)),
            2,
        ),
        BindingResource::TextureViewArray(vec![
            tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2),
            tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D3),
        ]),
    );
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureDimension {
            binding: 0,
            layout_dimension: TextureViewDimension::D2,
            view_dimension: TextureViewDimension::D3,
        }
    );
}

#[test]
fn texture_view_array_length_and_kind_rules() {
    let one = BindingResource::TextureViewArray(vec![tex_view(
        TextureFormat::Rgba8Unorm,
        TextureViewDimension::D2,
    )]);
    let feature = Features::PARTIALLY_BOUND_BINDING_ARRAY;
    let decl = || {
        with_count(
            layout_entry(0, texture_ty(float_filterable(), TextureViewDimension::D2, false)),
            2,
        )
    };
    let no_count = || {
        layout_entry(0, texture_ty(float_filterable(), TextureViewDimension::D2, false))
    };

    assert_eq!(
        check_one_err(no_count(), one.clone()),
        CreateBindGroupError::SingleBindingExpected
    );

    assert_eq!(
        check_one_err(decl(), one.clone()),
        CreateBindGroupError::BindingArrayLengthMismatch {
            actual: 1,
            expected: 2,
        }
    );

    let result = check_one_ctx(decl(), one, &ctx_with_features(feature)).unwrap();
    assert_eq!(result.entries[0].count, 1);
    assert_eq!(result.entries[0].texture_uses, vec![TextureBindingUse::Sampled]);

    assert_eq!(
        check_one_ctx_err(
            with_count(no_count(), 1),
            BindingResource::TextureViewArray(vec![
                tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2),
                tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2),
            ]),
            &ctx_with_features(feature),
        ),
        CreateBindGroupError::BindingArrayPartialLengthMismatch {
            actual: 2,
            expected: 1,
        }
    );

    // Wrong declaration kind with a matching count reaches element validation.
    let error = check_one_err(
        with_count(layout_entry(0, uniform(None)), 1),
        BindingResource::TextureViewArray(vec![tex_view(
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        )]),
    );
    assert_eq!(
        error,
        CreateBindGroupError::WrongBindingType {
            binding: 0,
            actual: uniform(None),
            expected: "SampledTexture, ReadonlyStorageTexture or WriteonlyStorageTexture",
        }
    );
}

#[test]
fn texture_view_array_zero_length_ordering() {
    let empty: Vec<TextureViewResource> = Vec::new();
    let feature = Features::PARTIALLY_BOUND_BINDING_ARRAY;
    let layout = with_count(
        layout_entry(0, texture_ty(float_filterable(), TextureViewDimension::D2, false)),
        2,
    );

    assert_eq!(
        check_one_err(layout.clone(), BindingResource::TextureViewArray(empty.clone())),
        CreateBindGroupError::BindingArrayLengthMismatch {
            actual: 0,
            expected: 2,
        }
    );
    assert_eq!(
        check_one_ctx_err(
            layout,
            BindingResource::TextureViewArray(empty),
            &ctx_with_features(feature),
        ),
        CreateBindGroupError::BindingArrayZeroLength
    );
}

#[test]
fn array_feature_gates_are_layout_time_checks() {
    // Exact-length arrays do not consult BUFFER_BINDING_ARRAY /
    // TEXTURE_BINDING_ARRAY / STORAGE_RESOURCE_BINDING_ARRAY in
    // create_bind_group_inner; only PARTIALLY_BOUND_BINDING_ARRAY is read.
    let layout = with_count(layout_entry(0, uniform(None)), 2);
    let entries = [BindGroupEntry::new(
        0,
        BindingResource::BufferArray(vec![
            BufferBinding::new(buffer_resource(8, BufferUsages::UNIFORM), 0, None),
            BufferBinding::new(buffer_resource(8, BufferUsages::UNIFORM), 0, None),
        ]),
    )];
    let result = validate_bind_group(&[layout], &entries, &ctx_with_features(Features::empty()))
        .unwrap();
    assert_eq!(result.entries[0].count, 2);
}

// ---------------------------------------------------------------------------
// 12. Resource-kind mismatches
// ---------------------------------------------------------------------------

#[test]
fn buffer_resource_requires_a_buffer_declaration() {
    let decl_types = [
        sampler_ty(SamplerBindingType::Filtering),
        texture_ty(float_filterable(), TextureViewDimension::D2, false),
        storage_texture_ty(
            StorageTextureAccess::WriteOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
        accel_ty(false),
        external_ty(),
    ];
    let mut i = 0;
    while i < decl_types.len() {
        let decl_ty = decl_types[i];
        let error = check_one_err(
            layout_entry(0, decl_ty),
            uniform_buf(64, 0, Some(16)),
        );
        assert_eq!(
            error,
            CreateBindGroupError::WrongBindingType {
                binding: 0,
                actual: decl_ty,
                expected: "UniformBuffer, StorageBuffer or ReadonlyStorageBuffer",
            },
            "declaration {:?}",
            decl_ty
        );
        i += 1;
    }
}

#[test]
fn buffer_kind_is_checked_before_buffer_field_rules() {
    let error = check_one_err(
        layout_entry(0, sampler_ty(SamplerBindingType::Filtering)),
        BindingResource::Buffer(BufferBinding::new(
            buffer_resource(0, BufferUsages::empty()),
            3,
            Some(0),
        )),
    );
    assert_eq!(
        error,
        CreateBindGroupError::WrongBindingType {
            binding: 0,
            actual: sampler_ty(SamplerBindingType::Filtering),
            expected: "UniformBuffer, StorageBuffer or ReadonlyStorageBuffer",
        }
    );
}

#[test]
fn sampler_resource_requires_a_sampler_declaration() {
    let decl_types = [
        uniform(None),
        texture_ty(float_filterable(), TextureViewDimension::D2, false),
        storage_texture_ty(
            StorageTextureAccess::WriteOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
        accel_ty(false),
        external_ty(),
    ];
    let mut i = 0;
    while i < decl_types.len() {
        let decl_ty = decl_types[i];
        let error = check_one_err(layout_entry(0, decl_ty), sampler(true, false));
        assert_eq!(
            error,
            CreateBindGroupError::WrongBindingType {
                binding: 0,
                actual: decl_ty,
                expected: "Sampler",
            },
            "declaration {:?}",
            decl_ty
        );
        i += 1;
    }
}

#[test]
fn texture_view_resource_requires_a_texture_or_external_declaration() {
    // A texture view can satisfy Texture, StorageTexture and ExternalTexture
    // declarations; other declaration kinds are a type mismatch.
    let decl_types = [
        uniform(None),
        sampler_ty(SamplerBindingType::Filtering),
        accel_ty(false),
    ];
    let mut i = 0;
    while i < decl_types.len() {
        let decl_ty = decl_types[i];
        let error = check_one_err(
            layout_entry(0, decl_ty),
            view_resource(tex_view(TextureFormat::Rgba8Unorm, TextureViewDimension::D2)),
        );
        assert_eq!(
            error,
            CreateBindGroupError::WrongBindingType {
                binding: 0,
                actual: decl_ty,
                expected: "SampledTexture, ReadonlyStorageTexture or WriteonlyStorageTexture",
            },
            "declaration {:?}",
            decl_ty
        );
        i += 1;
    }
}

#[test]
fn acceleration_structure_resource_requires_acceleration_structure_declaration() {
    let decl_types = [
        uniform(None),
        sampler_ty(SamplerBindingType::Filtering),
        texture_ty(float_filterable(), TextureViewDimension::D2, false),
        storage_texture_ty(
            StorageTextureAccess::WriteOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
        external_ty(),
    ];
    let mut i = 0;
    while i < decl_types.len() {
        let decl_ty = decl_types[i];
        let error = check_one_err(
            layout_entry(0, decl_ty),
            BindingResource::AccelerationStructure(AccelerationStructureResource::new(false)),
        );
        assert_eq!(
            error,
            CreateBindGroupError::WrongBindingType {
                binding: 0,
                actual: decl_ty,
                expected: "Tlas",
            },
            "declaration {:?}",
            decl_ty
        );
        i += 1;
    }
}

#[test]
fn external_texture_resource_requires_external_texture_declaration() {
    let decl_types = [
        uniform(None),
        sampler_ty(SamplerBindingType::Filtering),
        texture_ty(float_filterable(), TextureViewDimension::D2, false),
        storage_texture_ty(
            StorageTextureAccess::WriteOnly,
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
        ),
        accel_ty(false),
    ];
    let mut i = 0;
    while i < decl_types.len() {
        let decl_ty = decl_types[i];
        let error = check_one_err(
            layout_entry(0, decl_ty),
            BindingResource::ExternalTexture(ExternalTextureResource),
        );
        assert_eq!(
            error,
            CreateBindGroupError::WrongBindingType {
                binding: 0,
                actual: decl_ty,
                expected: "ExternalTexture",
            },
            "declaration {:?}",
            decl_ty
        );
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// 13. Dynamic offsets from the validation result
// ---------------------------------------------------------------------------

fn dynamic_group() -> (
    Vec<BindGroupLayoutEntry>,
    Vec<BindGroupEntry>,
    BindGroupResourceValidation,
) {
    // Bindings are deliberately out of descriptor order: 5 then 2. Dynamic
    // binding info must be sorted to [2, 5], and offsets follow that order.
    let layout = vec![
        layout_entry(5, dynamic_uniform(Some(256))),
        layout_entry(2, dynamic_storage(true, Some(256))),
    ];
    let entries = vec![
        BindGroupEntry::new(5, uniform_buf(2048, 256, Some(256))),
        BindGroupEntry::new(2, storage_buf(2048, 512, Some(256))),
    ];
    let result = validate_bind_group(&layout, &entries, &ctx()).unwrap();
    (layout, entries, result)
}

#[test]
fn dynamic_binding_info_is_sorted_by_binding_index() {
    let (_layout, _entries, result) = dynamic_group();
    assert_eq!(result.dynamic_binding_info.len(), 2);
    assert_eq!(result.dynamic_binding_info[0].binding_idx, 2);
    assert_eq!(result.dynamic_binding_info[1].binding_idx, 5);
    assert_eq!(
        result.dynamic_binding_info[0],
        BindGroupDynamicBindingData {
            binding_idx: 2,
            buffer_size: 2048,
            binding_range_start: 512,
            binding_range_end: 768,
            maximum_dynamic_offset: 1280,
            binding_type: BufferBindingType::Storage { read_only: true },
        }
    );
    assert_eq!(
        result.dynamic_binding_info[1],
        BindGroupDynamicBindingData {
            binding_idx: 5,
            buffer_size: 2048,
            binding_range_start: 256,
            binding_range_end: 512,
            maximum_dynamic_offset: 1536,
            binding_type: BufferBindingType::Uniform,
        }
    );
}

#[test]
fn dynamic_offsets_accept_boundary_and_zero_offsets() {
    let (_layout, _entries, result) = dynamic_group();
    let limits = Limits::defaults();

    // Offsets correspond to sorted bindings [2 (storage), 5 (uniform)].
    assert!(result.validate_dynamic_offsets(3, &[0, 0], &limits).is_ok());
    assert!(result
        .validate_dynamic_offsets(3, &[1280, 1536], &limits)
        .is_ok());
    // Offset exactly at the maximum is allowed for both.
    assert!(result
        .validate_dynamic_offsets(3, &[0, 1536], &limits)
        .is_ok());
}

#[test]
fn dynamic_offset_count_mismatch() {
    let (_layout, _entries, result) = dynamic_group();
    let limits = Limits::defaults();

    assert_eq!(
        result.validate_dynamic_offsets(3, &[0], &limits).unwrap_err(),
        BindError::MismatchedDynamicOffsetCount {
            group: 3,
            expected: 2,
            actual: 1,
        }
    );
    assert_eq!(
        result
            .validate_dynamic_offsets(3, &[0, 0, 0], &limits)
            .unwrap_err(),
        BindError::MismatchedDynamicOffsetCount {
            group: 3,
            expected: 2,
            actual: 3,
        }
    );

    // Alignment and bounds are not inspected when the count is wrong.
    assert_eq!(
        result
            .validate_dynamic_offsets(3, &[1, 999999, 1], &limits)
            .unwrap_err(),
        BindError::MismatchedDynamicOffsetCount {
            group: 3,
            expected: 2,
            actual: 3,
        }
    );
}

#[test]
fn dynamic_offset_alignment_uses_the_sorted_binding_order() {
    let (_layout, _entries, result) = dynamic_group();
    let limits = Limits::defaults();

    // First sorted binding is storage binding 2.
    assert_eq!(
        result
            .validate_dynamic_offsets(7, &[32, 0], &limits)
            .unwrap_err(),
        BindError::UnalignedDynamicBinding {
            group: 7,
            binding: 2,
            idx: 0,
            offset: 32,
            alignment: 256,
            limit_name: "min_storage_buffer_offset_alignment",
        }
    );

    // Second sorted binding is uniform binding 5.
    assert_eq!(
        result
            .validate_dynamic_offsets(7, &[0, 64], &limits)
            .unwrap_err(),
        BindError::UnalignedDynamicBinding {
            group: 7,
            binding: 5,
            idx: 1,
            offset: 64,
            alignment: 256,
            limit_name: "min_uniform_buffer_offset_alignment",
        }
    );
}

#[test]
fn dynamic_offset_alignment_is_checked_before_bounds() {
    let (_layout, _entries, result) = dynamic_group();
    let limits = Limits::defaults();

    // 1537 is both misaligned and past the storage binding's maximum (1280).
    assert_eq!(
        result
            .validate_dynamic_offsets(0, &[1537, 0], &limits)
            .unwrap_err(),
        BindError::UnalignedDynamicBinding {
            group: 0,
            binding: 2,
            idx: 0,
            offset: 1537,
            alignment: 256,
            limit_name: "min_storage_buffer_offset_alignment",
        }
    );
}

#[test]
fn dynamic_offset_out_of_bounds_reports_binding_range_and_maximum() {
    let (_layout, _entries, result) = dynamic_group();
    let limits = Limits::defaults();

    // First sorted binding (storage 2), aligned offset 1536 > max 1280.
    assert_eq!(
        result
            .validate_dynamic_offsets(9, &[1536, 0], &limits)
            .unwrap_err(),
        BindError::DynamicBindingOutOfBounds {
            group: 9,
            binding: 2,
            idx: 0,
            offset: 1536,
            buffer_size: 2048,
            binding_range_start: 512,
            binding_range_end: 768,
            maximum_dynamic_offset: 1280,
        }
    );

    // Second sorted binding (uniform 5), aligned offset 1792 > max 1536.
    assert_eq!(
        result
            .validate_dynamic_offsets(9, &[0, 1792], &limits)
            .unwrap_err(),
        BindError::DynamicBindingOutOfBounds {
            group: 9,
            binding: 5,
            idx: 1,
            offset: 1792,
            buffer_size: 2048,
            binding_range_start: 256,
            binding_range_end: 512,
            maximum_dynamic_offset: 1536,
        }
    );
}

#[test]
fn dynamic_offsets_for_static_bind_group() {
    let layout = [layout_entry(0, uniform(None))];
    let entries = [BindGroupEntry::new(0, uniform_buf(64, 0, None))];
    let result = validate_bind_group(&layout, &entries, &ctx()).unwrap();
    assert!(result.dynamic_binding_info.is_empty());

    let limits = Limits::defaults();
    assert!(result.validate_dynamic_offsets(0, &[], &limits).is_ok());
    assert_eq!(
        result.validate_dynamic_offsets(4, &[0], &limits).unwrap_err(),
        BindError::MismatchedDynamicOffsetCount {
            group: 4,
            expected: 0,
            actual: 1,
        }
    );
}

#[test]
fn dynamic_offsets_use_the_limits_passed_to_the_call() {
    let (_layout, _entries, result) = dynamic_group();

    // Raise the alignment to 512: offset 256 becomes misaligned for binding 5.
    let mut limits = Limits::defaults();
    limits.min_uniform_buffer_offset_alignment = 512;
    assert_eq!(
        result
            .validate_dynamic_offsets(0, &[0, 256], &limits)
            .unwrap_err(),
        BindError::UnalignedDynamicBinding {
            group: 0,
            binding: 5,
            idx: 1,
            offset: 256,
            alignment: 512,
            limit_name: "min_uniform_buffer_offset_alignment",
        }
    );
}

// ---------------------------------------------------------------------------
// 14. Remaining ordering and error-payload checks
// ---------------------------------------------------------------------------

#[test]
fn error_payloads_use_the_descriptor_binding_index() {
    let error = expect_err(check_one(
        layout_entry(4, sampler_ty(SamplerBindingType::Comparison)),
        sampler(false, false),
    ));
    assert_eq!(
        error,
        CreateBindGroupError::WrongSamplerComparison {
            binding: 4,
            layout_cmp: true,
            sampler_cmp: false,
        }
    );

    let error = expect_err(check_one(
        layout_entry(3, texture_ty(TextureSampleType::Uint, TextureViewDimension::D2, false)),
        view_resource(tex_view(TextureFormat::Rgba8Sint, TextureViewDimension::D2)),
    ));
    assert_eq!(
        error,
        CreateBindGroupError::InvalidTextureSampleType {
            binding: 3,
            layout_sample_type: TextureSampleType::Uint,
            view_format: TextureFormat::Rgba8Sint,
            view_sample_type: TextureSampleType::Sint,
        }
    );

    let mut limits = Limits::defaults();
    limits.max_uniform_buffer_binding_size = 16;
    let error = check_one_ctx_err(
        layout_entry(4, uniform(Some(1))),
        uniform_buf(64, 0, Some(17)),
        &ctx_with_limits(limits),
    );
    assert_eq!(
        error,
        CreateBindGroupError::BufferRangeTooLarge {
            binding: 4,
            given: 17,
            limit: 16,
        }
    );
}

#[test]
fn errors_from_later_entries_are_reported_after_earlier_ones_pass() {
    let layout = [
        layout_entry(0, uniform(None)),
        layout_entry(1, sampler_ty(SamplerBindingType::Filtering)),
    ];
    let entries = [
        BindGroupEntry::new(0, uniform_buf(64, 0, None)),
        BindGroupEntry::new(1, sampler(false, true)),
    ];
    assert_eq!(
        expect_err(validate_bind_group(&layout, &entries, &ctx())),
        CreateBindGroupError::WrongSamplerComparison {
            binding: 1,
            layout_cmp: false,
            sampler_cmp: true,
        }
    );
}

#[test]
fn standalone_entry_validation_matches_the_whole_group_result() {
    let decl = with_count(layout_entry(3, dynamic_uniform(None)), 2);
    let entry = BindGroupEntry::new(
        3,
        BindingResource::BufferArray(vec![
            BufferBinding::new(buffer_resource(1024, BufferUsages::UNIFORM), 0, None),
            BufferBinding::new(buffer_resource(1024, BufferUsages::UNIFORM), 256, Some(128)),
        ]),
    );
    let direct: BindGroupEntryInfo = validate_bind_group_entry(&decl, &entry, &ctx()).unwrap();
    let whole = validate_bind_group(&[decl], &[entry], &ctx()).unwrap();
    assert_eq!(whole.entries.len(), 1);
    assert_eq!(direct, whole.entries[0]);
    assert_eq!(direct.count, 2);
    assert_eq!(direct.buffer_sizes, vec![1024, 128]);
    assert_eq!(direct.late_sized_buffer_size, Some(128));
    assert_eq!(direct.dynamic_binding_info.len(), 2);
}

#[test]
fn standalone_entry_validation_still_enforces_array_rules() {
    let decl = with_count(layout_entry(0, uniform(None)), 3);
    let entry = BindGroupEntry::new(
        0,
        BindingResource::BufferArray(vec![BufferBinding::new(
            buffer_resource(8, BufferUsages::UNIFORM),
            0,
            None,
        )]),
    );
    assert_eq!(
        expect_err(validate_bind_group_entry(&decl, &entry, &ctx())),
        CreateBindGroupError::BindingArrayLengthMismatch {
            actual: 1,
            expected: 3,
        }
    );
}

#[test]
fn duplicate_binding_with_dynamic_entries_is_still_reported_last() {
    // Both earlier entries produce valid dynamic binding data; the duplicate
    // is reported only after all entries validate.
    let layout = [
        layout_entry(0, dynamic_uniform(Some(64))),
        layout_entry(1, dynamic_uniform(Some(64))),
    ];
    let entries = [
        BindGroupEntry::new(0, uniform_buf(1024, 0, Some(64))),
        BindGroupEntry::new(0, uniform_buf(1024, 256, Some(64))),
    ];
    assert_eq!(
        expect_err(validate_bind_group(&layout, &entries, &ctx())),
        CreateBindGroupError::DuplicateBinding(0)
    );
}
