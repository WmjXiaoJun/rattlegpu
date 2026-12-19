//! RattleGPU validation showcase: 16 scenarios over the real `wgpu_rattle`
//! validators.
//!
//! Run it:
//!
//! ```text
//! cargo run --example demo
//! cargo run --example demo -- --json
//! cargo run --example demo -- --quiet
//! ```
//!
//! Every verdict in this file comes from calling the ported validators in
//! `src/` (the Rust/Rattle implementation is authoritative). Nothing is
//! reimplemented here except the presentation. The browser Validation Lab in
//! `docs/` is a deliberately smaller JavaScript mirror.
//!
//! The capability context used below models the WebGPU-guaranteed feature
//! table for the formats involved: default limits, every downlevel flag, the
//! BC and NV12 device features, and a per-format usage/MSAA table. The
//! format-feature table is an adapter responsibility; the port only consumes
//! the context passed in (see `TextureValidationContext` in `src/texture.rs`).
//!
//! No external dependencies; the JSON writer below is handwritten and does
//! not use serde.

#![forbid(unsafe_code)]

use std::io::IsTerminal;
use std::process::ExitCode;

use wgpu_rattle::bind_group::{
    validate_bind_group_layout, validate_dynamic_bindings, BindGroupDynamicBindingData,
    BindGroupLayoutEntry, BindGroupLayoutValidationContext, BindingType, SamplerBindingType,
    ShaderStages, TextureSampleType,
};
use wgpu_rattle::binding::BufferBindingType;
use wgpu_rattle::copy::{validate_texture_copy_range, CopySide, TexelCopyTextureInfo};
use wgpu_rattle::extent::{Extent3d, TextureDimension, TextureViewDimension};
use wgpu_rattle::flags::{DownlevelFlags, Features, TextureFormatFeatureFlags, TextureUsages};
use wgpu_rattle::format::{TextureAspect, TextureFormat, TextureFormatFeatures};
use wgpu_rattle::limits::Limits;
use wgpu_rattle::origin::Origin3d;
use wgpu_rattle::sampler::{
    validate_sampler_descriptor, AddressMode, FilterMode, MipmapFilterMode, SamplerDescriptor,
    SamplerValidationContext,
};
use wgpu_rattle::texture::{
    validate_texture_descriptor, TextureDescriptor, TextureValidationContext,
};
use wgpu_rattle::vertex::{
    validate_vertex_steps, VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode,
    VertexValidationContext,
};
use wgpu_rattle::view::{
    validate_texture_view, ImageSubresourceRange, TextureViewDescriptor,
    TextureViewValidationContext,
};

// ===========================================================================
// Shared context helpers
// ===========================================================================

fn ext(width: u32, height: u32, depth_or_array_layers: u32) -> Extent3d {
    Extent3d {
        width,
        height,
        depth_or_array_layers,
    }
}

/// Every downlevel flag this port defines. The demo is deliberately
/// permissive here; the point is the rule under test, not a minimal adapter.
fn all_downlevel() -> DownlevelFlags {
    DownlevelFlags::VIEW_FORMATS
        .union(DownlevelFlags::ARBITRARY_BINDING_VIEW_DIMENSIONS)
        .union(DownlevelFlags::CUBE_ARRAY_TEXTURES)
        .union(DownlevelFlags::UNRESTRICTED_INDEX_BUFFER)
        .union(DownlevelFlags::INDIRECT_EXECUTION)
        .union(DownlevelFlags::ANISOTROPIC_FILTERING)
        .union(DownlevelFlags::VERTEX_STORAGE)
        .union(DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
}

/// Device features enabled for the texture scenarios: enough for the BC and
/// NV12 formats the lab exposes. No optional 3D-compression or MSAA-array
/// features are enabled.
fn lab_features() -> Features {
    Features::TEXTURE_COMPRESSION_BC.union(Features::TEXTURE_FORMAT_NV12)
}

fn basic_usages() -> TextureUsages {
    TextureUsages::COPY_SRC
        .union(TextureUsages::COPY_DST)
        .union(TextureUsages::TEXTURE_BINDING)
}

fn attachment_usages() -> TextureUsages {
    basic_usages()
        .union(TextureUsages::RENDER_ATTACHMENT)
        .union(TextureUsages::TRANSIENT_ATTACHMENT)
}

fn all_content_usages() -> TextureUsages {
    attachment_usages().union(TextureUsages::STORAGE_BINDING)
}

/// WebGPU-guaranteed format features for the formats this demo uses.
///
/// This is the caller-supplied adapter table; it mirrors the table in
/// `docs/upstream-semantics.md` (all BC formats are `basic`, NV12 is
/// `attachment`, depth formats are `attachment` with x4 MSAA, etc.). The
/// JavaScript lab uses the same table, so both front ends validate against
/// the same assumptions.
fn format_features_for(format: TextureFormat) -> TextureFormatFeatures {
    let (allowed_usages, flags) = match format {
        // `all_flags` in the upstream table (attachment + storage + binding).
        TextureFormat::Rgba8Unorm | TextureFormat::Rgba16Float => {
            (all_content_usages(), TextureFormatFeatureFlags::KNOWN)
        }
        // Depth/stencil and sRGB/attachment-only formats.
        TextureFormat::Rgba8UnormSrgb
        | TextureFormat::Bgra8Unorm
        | TextureFormat::Rg8Unorm
        | TextureFormat::Depth24Plus
        | TextureFormat::Depth32Float
        | TextureFormat::Depth24PlusStencil8 => {
            (attachment_usages(), TextureFormatFeatureFlags::KNOWN)
        }
        // Compressed BC1 is copyable / sampleable only, and never MSAA.
        TextureFormat::Bc1RgbaUnorm => (basic_usages(), TextureFormatFeatureFlags::empty()),
        // NV12 is copyable and renderable but has no MSAA property flags.
        TextureFormat::NV12 => (attachment_usages(), TextureFormatFeatureFlags::empty()),
        // Not exercised by the demo; fall back to a permissive table.
        _ => (TextureUsages::all(), TextureFormatFeatureFlags::KNOWN),
    };
    TextureFormatFeatures {
        allowed_usages,
        flags,
    }
}

fn texture_ctx(format: TextureFormat) -> TextureValidationContext {
    TextureValidationContext {
        limits: Limits::defaults(),
        features: lab_features(),
        downlevel: all_downlevel(),
        format_features: format_features_for(format),
    }
}

fn base_texture() -> TextureDescriptor {
    TextureDescriptor {
        size: ext(64, 64, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT
            .union(TextureUsages::TEXTURE_BINDING)
            .union(TextureUsages::COPY_DST),
        texture_binding_view_dimension: None,
    }
}

// ===========================================================================
// Scenarios
//
// Each `run` returns `Ok(note)` when the validator accepts, and `Err(debug)`
// when it rejects. `Err` carries the exact `Debug` rendering of the error
// returned by the port; `error_name` below derives the outer variant name.
// ===========================================================================

fn texture_valid_rgba8() -> Result<String, String> {
    let mut desc = base_texture();
    desc.size = ext(64, 64, 1);
    desc.mip_level_count = 7;
    validate_texture_descriptor(&desc, &[], &texture_ctx(desc.format))
        .map_err(|error| format!("{error:?}"))?;
    Ok(
        "accepted: Rgba8Unorm 64x64x1, 7 mip levels, usage RENDER_ATTACHMENT|TEXTURE_BINDING|COPY_DST"
            .to_string(),
    )
}

fn texture_reject_bc1_width() -> Result<String, String> {
    let mut desc = base_texture();
    desc.format = TextureFormat::Bc1RgbaUnorm;
    desc.size = ext(63, 64, 1);
    desc.mip_level_count = 1;
    desc.usage = TextureUsages::TEXTURE_BINDING.union(TextureUsages::COPY_DST);
    validate_texture_descriptor(&desc, &[], &texture_ctx(desc.format))
        .map_err(|error| format!("{error:?}"))?;
    Ok("unexpectedly accepted Bc1RgbaUnorm with width 63".to_string())
}

fn view_valid_srgb() -> Result<String, String> {
    let texture = TextureDescriptor {
        size: ext(64, 64, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT
            .union(TextureUsages::TEXTURE_BINDING)
            .union(TextureUsages::COPY_DST),
        texture_binding_view_dimension: None,
    };
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Rgba8UnormSrgb),
        ..TextureViewDescriptor::default()
    };
    let ctx = TextureViewValidationContext {
        features: Features::empty(),
        format_features: format_features_for(TextureFormat::Rgba8UnormSrgb),
    };
    let info = validate_texture_view(
        &texture,
        &view,
        &[TextureFormat::Rgba8UnormSrgb],
        &ctx,
    )
    .map_err(|error| format!("{error:?}"))?;
    let render_extent = match info.render_extent {
        Ok(extent) => format!(
            "{}x{}x{}",
            extent.width, extent.height, extent.depth_or_array_layers
        ),
        Err(reason) => format!("not renderable ({reason:?})"),
    };
    Ok(format!(
        "accepted: resolved {:?} as {:?}; hal_format {:?}; render extent {}; mip range {}..{}",
        info.format,
        info.dimension,
        info.hal_format,
        render_extent,
        info.selector.base_mip_level,
        info.selector.mip_level_end
    ))
}

fn view_reject_mip_range() -> Result<String, String> {
    let texture = TextureDescriptor {
        size: ext(32, 32, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING),
        texture_binding_view_dimension: None,
    };
    let view = TextureViewDescriptor {
        range: ImageSubresourceRange {
            mip_level_count: Some(3),
            ..ImageSubresourceRange::default()
        },
        ..TextureViewDescriptor::default()
    };
    let ctx = TextureViewValidationContext {
        features: Features::empty(),
        format_features: format_features_for(TextureFormat::Rgba8Unorm),
    };
    validate_texture_view(&texture, &view, &[], &ctx).map_err(|error| format!("{error:?}"))?;
    Ok("unexpectedly accepted a 3-mip view over a 1-mip texture".to_string())
}

fn vertex_valid_interleaved() -> Result<String, String> {
    let layout = VertexBufferLayout {
        array_stride: 20,
        step_mode: VertexStepMode::Vertex,
        attributes: vec![
            VertexAttribute {
                format: VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            VertexAttribute {
                format: VertexFormat::Float32x2,
                offset: 12,
                shader_location: 1,
            },
        ],
    };
    let ctx = VertexValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
    };
    let steps = validate_vertex_steps(&[Some(layout)], &ctx)
        .map_err(|error| format!("{error:?}"))?;
    let step = match steps.first() {
        Some(Some(step)) => step,
        _ => return Err("validator returned no vertex step".to_string()),
    };
    Ok(format!(
        "accepted: stride {}, last_stride {}, 2 interleaved attributes, step {:?}",
        step.stride, step.last_stride, step.mode
    ))
}

fn vertex_reject_unaligned_stride() -> Result<String, String> {
    let layout = VertexBufferLayout {
        array_stride: 18,
        step_mode: VertexStepMode::Vertex,
        attributes: vec![VertexAttribute {
            format: VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        }],
    };
    let ctx = VertexValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
    };
    validate_vertex_steps(&[Some(layout)], &ctx).map_err(|error| format!("{error:?}"))?;
    Ok("unexpectedly accepted a stride that is not a multiple of 4".to_string())
}

fn bind_group_valid_basic() -> Result<String, String> {
    let entries = vec![
        BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::VERTEX_FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: Some(64),
            },
            count: None,
        },
        BindGroupLayoutEntry {
            binding: 1,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Sampler(SamplerBindingType::Filtering),
            count: None,
        },
        BindGroupLayoutEntry {
            binding: 2,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: true },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
    ];
    let ctx = BindGroupLayoutValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
        downlevel: all_downlevel(),
        format_features: TextureFormatFeatures {
            allowed_usages: TextureUsages::all(),
            flags: TextureFormatFeatureFlags::KNOWN,
        },
    };
    validate_bind_group_layout(&entries, &ctx).map_err(|error| format!("{error:?}"))?;
    Ok("accepted: uniform buffer @0, filtering sampler @1, sampled texture @2".to_string())
}

fn bind_group_reject_duplicate() -> Result<String, String> {
    let uniform = BindGroupLayoutEntry {
        binding: 0,
        visibility: ShaderStages::VERTEX,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let sampler = BindGroupLayoutEntry {
        binding: 0,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::Sampler(SamplerBindingType::NonFiltering),
        count: None,
    };
    let ctx = BindGroupLayoutValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
        downlevel: all_downlevel(),
        format_features: TextureFormatFeatures {
            allowed_usages: TextureUsages::all(),
            flags: TextureFormatFeatureFlags::KNOWN,
        },
    };
    validate_bind_group_layout(&[uniform, sampler], &ctx)
        .map_err(|error| format!("{error:?}"))?;
    Ok("unexpectedly accepted two entries with binding index 0".to_string())
}

fn dynamic_binding_data() -> Vec<BindGroupDynamicBindingData> {
    vec![
        BindGroupDynamicBindingData {
            binding_idx: 0,
            buffer_size: 1024,
            binding_range_start: 0,
            binding_range_end: 256,
            maximum_dynamic_offset: 768,
            binding_type: BufferBindingType::Uniform,
        },
        BindGroupDynamicBindingData {
            binding_idx: 1,
            buffer_size: 1024,
            binding_range_start: 0,
            binding_range_end: 256,
            maximum_dynamic_offset: 768,
            binding_type: BufferBindingType::Storage { read_only: true },
        },
    ]
}

fn dynamic_offsets_valid() -> Result<String, String> {
    let data = dynamic_binding_data();
    let offsets = [256u32, 512u32];
    validate_dynamic_bindings(0, &offsets, &data, &Limits::defaults())
        .map_err(|error| format!("{error:?}"))?;
    Ok("accepted: uniform offset 256, storage offset 512; both aligned to 256 and <= max 768"
        .to_string())
}

fn dynamic_offsets_reject_unaligned() -> Result<String, String> {
    let data = dynamic_binding_data();
    let offsets = [128u32, 512u32];
    validate_dynamic_bindings(0, &offsets, &data, &Limits::defaults())
        .map_err(|error| format!("{error:?}"))?;
    Ok("unexpectedly accepted a dynamic offset that is not a multiple of 256".to_string())
}

fn copy_range_texture() -> TextureDescriptor {
    TextureDescriptor {
        size: ext(64, 64, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::COPY_SRC.union(TextureUsages::COPY_DST),
        texture_binding_view_dimension: None,
    }
}

fn copy_range_view(origin_x: u32) -> TexelCopyTextureInfo {
    TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d {
            x: origin_x,
            y: 0,
            z: 0,
        },
        aspect: TextureAspect::All,
    }
}

fn copy_range_valid() -> Result<String, String> {
    let desc = copy_range_texture();
    let view = copy_range_view(0);
    let copy_size = ext(32, 32, 1);
    let range = validate_texture_copy_range(&view, &desc, CopySide::Src, &copy_size)
        .map_err(|error| format!("{error:?}"))?;
    Ok(format!(
        "accepted: copy_extent {}x{}x{}; array_layer_count {}; mip {}..{}; layer {}..{}",
        range.copy_extent.width,
        range.copy_extent.height,
        range.copy_extent.depth,
        range.array_layer_count,
        range.selector.mip_level,
        range.selector.mip_level,
        range.selector.layer_start,
        range.selector.layer_end
    ))
}

fn copy_range_reject_overrun() -> Result<String, String> {
    let desc = copy_range_texture();
    let view = copy_range_view(48);
    let copy_size = ext(32, 32, 1);
    validate_texture_copy_range(&view, &desc, CopySide::Src, &copy_size)
        .map_err(|error| format!("{error:?}"))?;
    Ok("unexpectedly accepted a 32-pixel-wide copy starting at x=48 in a 64-wide texture"
        .to_string())
}

fn sampler_anisotropic() -> SamplerDescriptor {
    SamplerDescriptor {
        address_modes: [AddressMode::ClampToEdge; 3],
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: MipmapFilterMode::Linear,
        lod_min_clamp: 0.0,
        lod_max_clamp: 12.0,
        compare: None,
        anisotropy_clamp: 4,
        border_color: None,
    }
}

fn sampler_ctx() -> SamplerValidationContext {
    SamplerValidationContext {
        features: Features::empty(),
        downlevel: all_downlevel(),
    }
}

fn sampler_valid() -> Result<String, String> {
    let desc = sampler_anisotropic();
    validate_sampler_descriptor(&desc, &sampler_ctx()).map_err(|error| format!("{error:?}"))?;
    let effective = wgpu_rattle::sampler::effective_anisotropy_clamp(&desc, &sampler_ctx());
    Ok(format!(
        "accepted: linear min/mag/mip, anisotropy_clamp 4 -> effective {effective}, LOD 0..=12"
    ))
}

fn sampler_reject_anisotropy_filter() -> Result<String, String> {
    let mut desc = sampler_anisotropic();
    desc.mag_filter = FilterMode::Nearest;
    validate_sampler_descriptor(&desc, &sampler_ctx()).map_err(|error| format!("{error:?}"))?;
    Ok("unexpectedly accepted anisotropy with a nearest mag filter".to_string())
}

fn limits_valid_downlevel() -> Result<String, String> {
    let required = Limits::downlevel_webgl2_defaults();
    let allowed = Limits::defaults();
    if required.check_limits(&allowed) {
        Ok("accepted: Limits::downlevel_webgl2_defaults() fits inside Limits::defaults()".to_string())
    } else {
        Err("LimitExceeded: WebGL2 downlevel defaults are not within WebGPU defaults".to_string())
    }
}

fn limits_reject_texture_2d() -> Result<String, String> {
    let allowed = Limits::defaults();
    let mut required = Limits::defaults();
    required.max_texture_dimension_2d = 16384;
    if required.check_limits(&allowed) {
        return Ok("unexpectedly accepted max_texture_dimension_2d 16384 against 8192".to_string());
    }
    let mut first = String::new();
    let mut count: u32 = 0;
    required.check_limits_with_fail_fn(&allowed, false, |name, need, have| {
        if count == 0 {
            first = format!("{name} = {need} > allowed {have}");
        }
        count += 1;
    });
    Err(format!("LimitExceeded: {first} ({count} violating field(s))"))
}

// ===========================================================================
// Case table
// ===========================================================================

#[derive(Clone, Copy)]
enum Expect {
    Accept,
    Reject(&'static str),
}

struct Case {
    id: &'static str,
    area: &'static str,
    title: &'static str,
    expected: Expect,
    run: fn() -> Result<String, String>,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            id: "texture.valid_rgba8",
            area: "texture descriptor",
            title: "valid RGBA8 64x64, 7 mips",
            expected: Expect::Accept,
            run: texture_valid_rgba8,
        },
        Case {
            id: "texture.reject_bc1_width",
            area: "texture descriptor",
            title: "compressed BC1 width 63 (not block-aligned)",
            expected: Expect::Reject("InvalidDimension"),
            run: texture_reject_bc1_width,
        },
        Case {
            id: "view.valid_srgb",
            area: "texture view",
            title: "sRGB view format via view_formats",
            expected: Expect::Accept,
            run: view_valid_srgb,
        },
        Case {
            id: "view.reject_mip_range",
            area: "texture view",
            title: "view mip range past texture mip count",
            expected: Expect::Reject("TooManyMipLevels"),
            run: view_reject_mip_range,
        },
        Case {
            id: "vertex.valid_interleaved",
            area: "vertex buffer layout",
            title: "interleaved Float32x3 + Float32x2, stride 20",
            expected: Expect::Accept,
            run: vertex_valid_interleaved,
        },
        Case {
            id: "vertex.reject_unaligned_stride",
            area: "vertex buffer layout",
            title: "unaligned vertex stride 18",
            expected: Expect::Reject("UnalignedVertexStride"),
            run: vertex_reject_unaligned_stride,
        },
        Case {
            id: "bind_group.valid_basic",
            area: "bind-group layout",
            title: "uniform + sampler + sampled texture",
            expected: Expect::Accept,
            run: bind_group_valid_basic,
        },
        Case {
            id: "bind_group.reject_duplicate",
            area: "bind-group layout",
            title: "duplicate binding index 0",
            expected: Expect::Reject("ConflictBinding"),
            run: bind_group_reject_duplicate,
        },
        Case {
            id: "dynamic_offsets.valid",
            area: "dynamic offsets",
            title: "two dynamic buffers, aligned offsets",
            expected: Expect::Accept,
            run: dynamic_offsets_valid,
        },
        Case {
            id: "dynamic_offsets.reject_unaligned",
            area: "dynamic offsets",
            title: "dynamic offset 128 not aligned to 256",
            expected: Expect::Reject("UnalignedDynamicBinding"),
            run: dynamic_offsets_reject_unaligned,
        },
        Case {
            id: "copy_range.valid",
            area: "copy range",
            title: "D2 copy 32x32 at origin (0,0)",
            expected: Expect::Accept,
            run: copy_range_valid,
        },
        Case {
            id: "copy_range.reject_overrun",
            area: "copy range",
            title: "copy 32x32 at x=48 overruns 64",
            expected: Expect::Reject("TextureOverrun"),
            run: copy_range_reject_overrun,
        },
        Case {
            id: "sampler.valid_anisotropic",
            area: "sampler",
            title: "linear filters + anisotropy 4",
            expected: Expect::Accept,
            run: sampler_valid,
        },
        Case {
            id: "sampler.reject_anisotropy_filter",
            area: "sampler",
            title: "anisotropy 4 with nearest mag filter",
            expected: Expect::Reject("InvalidFilterModeWithAnisotropy"),
            run: sampler_reject_anisotropy_filter,
        },
        Case {
            id: "limits.valid_downlevel",
            area: "limits",
            title: "WebGL2 downlevel limits fit defaults",
            expected: Expect::Accept,
            run: limits_valid_downlevel,
        },
        Case {
            id: "limits.reject_texture_2d",
            area: "limits",
            title: "required 2D extent 16384 > 8192",
            expected: Expect::Reject("LimitExceeded"),
            run: limits_reject_texture_2d,
        },
    ]
}

// ===========================================================================
// Running and reporting
// ===========================================================================

struct Outcome {
    id: &'static str,
    area: &'static str,
    title: &'static str,
    expected_verdict: &'static str,
    expected_error: Option<&'static str>,
    actual_verdict: &'static str,
    actual_error: Option<String>,
    error_detail: Option<String>,
    detail: Option<String>,
    pass: bool,
}

fn error_name(error: &str) -> String {
    error
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect()
}

fn cell(verdict: &str, error: Option<&str>) -> String {
    match error {
        Some(name) => format!("{verdict}:{name}"),
        None => verdict.to_string(),
    }
}

fn run(case: &Case) -> Outcome {
    let (actual_verdict, actual_error, error_detail, detail) = match (case.run)() {
        Ok(note) => ("accept", None, None, Some(note)),
        Err(error) => {
            let name = error_name(&error);
            ("reject", Some(name), Some(error), None)
        }
    };
    let (expected_verdict, expected_error) = match case.expected {
        Expect::Accept => ("accept", None),
        Expect::Reject(name) => ("reject", Some(name)),
    };
    let pass = expected_verdict == actual_verdict
        && expected_error.as_deref() == actual_error.as_deref();
    Outcome {
        id: case.id,
        area: case.area,
        title: case.title,
        expected_verdict,
        expected_error,
        actual_verdict,
        actual_error,
        error_detail,
        detail,
        pass,
    }
}

fn run_all() -> Vec<Outcome> {
    cases().iter().map(run).collect()
}

struct Summary {
    total: usize,
    passed: usize,
    failed: usize,
    accept_expected: usize,
    reject_expected: usize,
}

fn summarize(outcomes: &[Outcome]) -> Summary {
    Summary {
        total: outcomes.len(),
        passed: outcomes.iter().filter(|outcome| outcome.pass).count(),
        failed: outcomes.iter().filter(|outcome| !outcome.pass).count(),
        accept_expected: outcomes
            .iter()
            .filter(|outcome| outcome.expected_verdict == "accept")
            .count(),
        reject_expected: outcomes
            .iter()
            .filter(|outcome| outcome.expected_verdict == "reject")
            .count(),
    }
}

// ----- ANSI palette -------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum ColorChoice {
    Auto,
    Always,
    Never,
}

struct Palette {
    enabled: bool,
}

impl Palette {
    fn new(choice: ColorChoice) -> Self {
        let enabled = match choice {
            ColorChoice::Always => true,
            ColorChoice::Never => false,
            ColorChoice::Auto => {
                let no_color = std::env::var_os("NO_COLOR")
                    .map(|value| !value.is_empty())
                    .unwrap_or(false);
                !no_color && std::io::stdout().is_terminal()
            }
        };
        Palette { enabled }
    }

    fn paint(&self, code: &str, text: &str) -> String {
        if self.enabled {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    fn bold(&self, text: &str) -> String {
        self.paint("1", text)
    }

    fn dim(&self, text: &str) -> String {
        self.paint("2", text)
    }

    fn heading(&self, text: &str) -> String {
        self.paint("1;36", text)
    }

    fn green(&self, text: &str) -> String {
        self.paint("1;32", text)
    }

    fn red(&self, text: &str) -> String {
        self.paint("1;31", text)
    }

    fn yellow(&self, text: &str) -> String {
        self.paint("33", text)
    }
}

fn pad(text: &str, width: usize) -> String {
    let len = text.chars().count();
    if len >= width {
        text.to_string()
    } else {
        format!("{text}{}", " ".repeat(width - len))
    }
}

// ----- Human-readable report ---------------------------------------------

fn report_context() -> &'static str {
    "Limits::defaults() · all downlevel flags · BC + NV12 features · per-format WebGPU usage/MSAA table"
}

fn render_human(outcomes: &[Outcome], summary: &Summary, palette: &Palette) -> String {
    // Widths are computed from the data so the table never drifts.
    let title_w = outcomes
        .iter()
        .map(|outcome| outcome.title.chars().count())
        .max()
        .unwrap_or(20)
        .max("SCENARIO".len());
    // The table stays narrow by showing only the verdict; the exact error
    // variant for rejected rows is spelled out in the detail line below.
    let expected_cells: Vec<String> = outcomes
        .iter()
        .map(|outcome| outcome.expected_verdict.to_string())
        .collect();
    let actual_cells: Vec<String> = outcomes
        .iter()
        .map(|outcome| outcome.actual_verdict.to_string())
        .collect();
    let expected_w = expected_cells
        .iter()
        .map(|value| value.chars().count())
        .max()
        .unwrap_or(8)
        .max("EXPECTED".len());
    let actual_w = actual_cells
        .iter()
        .map(|value| value.chars().count())
        .max()
        .unwrap_or(8)
        .max("ACTUAL".len());
    // "  " + 2 + 2 + title + 2 + expected + 2 + actual + 2 + "PASS"
    let table_w = 2 + 2 + 2 + title_w + 2 + expected_w + 2 + actual_w + 2 + 4;
    let rule_w = table_w.max(78);
    let rule = "─".repeat(rule_w);

    let mut out = String::new();

    // Header.
    out.push_str(&format!(
        "  {}  {}\n",
        palette.heading("RattleGPU"),
        palette.dim("· validation showcase")
    ));
    out.push_str(&format!(
        "  {}\n\n",
        palette.bold("wgpu, rewritten in Rattle")
    ));
    out.push_str(&format!(
        "  {}  {}\n",
        palette.dim("context  "),
        report_context()
    ));
    out.push_str(&format!(
        "  {}  {} scenarios · {} passed · {} failed · {} accept / {} reject expected\n\n",
        palette.dim("suite   "),
        palette.bold(&summary.total.to_string()),
        palette.green(&summary.passed.to_string()),
        if summary.failed == 0 {
            palette.green("0")
        } else {
            palette.red(&summary.failed.to_string())
        },
        summary.accept_expected,
        summary.reject_expected
    ));

    let mut current_area = "";
    let mut columns_printed = false;
    let mut number = 0usize;
    for (index, outcome) in outcomes.iter().enumerate() {
        if outcome.area != current_area {
            if columns_printed {
                out.push('\n');
            }
            current_area = outcome.area;
            out.push_str(&format!(
                "  {}\n  {}\n",
                palette.heading(&current_area.to_uppercase()),
                palette.dim(&rule)
            ));
            out.push_str(&format!(
                "  {}  {}  {}  {}  {}\n",
                palette.dim(" #"),
                palette.dim(&pad("SCENARIO", title_w)),
                palette.dim(&pad("EXPECTED", expected_w)),
                palette.dim(&pad("ACTUAL", actual_w)),
                palette.dim("RESULT")
            ));
            columns_printed = true;
        }
        number += 1;
        let expected_text = &expected_cells[index];
        let actual_text = &actual_cells[index];
        // Pad the *plain* cell to the column width first, then colourise it:
        // ANSI escape codes have zero terminal width and would otherwise be
        // counted by `pad`.
        let expected_col = if outcome.expected_verdict == "accept" {
            pad(expected_text, expected_w)
        } else {
            palette.yellow(&pad(expected_text, expected_w))
        };
        let actual_col = if outcome.actual_verdict == "accept" {
            pad(actual_text, actual_w)
        } else {
            palette.yellow(&pad(actual_text, actual_w))
        };
        let result_col = if outcome.pass {
            palette.green(&pad("PASS", 4))
        } else {
            palette.red(&pad("FAIL", 4))
        };
        out.push_str(&format!(
            "  {}  {}  {}  {}  {}\n",
            palette.dim(&format!("{number:02}")),
            pad(outcome.title, title_w),
            expected_col,
            actual_col,
            result_col
        ));
        let detail = match (&outcome.detail, &outcome.error_detail) {
            (Some(note), _) => format!("{} · {}", outcome.id, note),
            (_, Some(error)) => {
                if outcome.pass {
                    format!(
                        "{} · expected {} · {}",
                        outcome.id,
                        cell(outcome.expected_verdict, outcome.expected_error),
                        error
                    )
                } else {
                    format!(
                        "{} · expected {} but got {} ({})",
                        outcome.id,
                        cell(outcome.expected_verdict, outcome.expected_error),
                        cell(outcome.actual_verdict, outcome.actual_error.as_deref()),
                        error
                    )
                }
            }
            _ => outcome.id.to_string(),
        };
        out.push_str(&format!("      {}\n", palette.dim(&detail)));
    }

    out.push_str(&format!("\n  {}\n", palette.dim(&rule)));
    let verdict_line = if summary.failed == 0 {
        format!(
            "  {}  {}/{} scenarios matched their expected verdict.\n",
            palette.green("PASS"),
            summary.passed,
            summary.total
        )
    } else {
        format!(
            "  {}  {} of {} scenarios did not match their expected verdict.\n",
            palette.red("FAIL"),
            summary.failed,
            summary.total
        )
    };
    out.push_str(&verdict_line);
    out.push_str(&format!(
        "  {}\n",
        palette.dim(
            "Rust/Rattle is authoritative; docs/demo.js is a limited browser mirror of these rules."
        )
    ));
    out.push_str(&format!(
        "  {}\n",
        palette.dim(
            "Try --json for machine-readable output, --quiet for a summary, --color=always to force ANSI."
        )
    ));
    out
}

// ----- JSON report --------------------------------------------------------

fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_opt(value: Option<&str>) -> String {
    match value {
        Some(text) => json_escape(text),
        None => "null".to_string(),
    }
}

fn render_json(outcomes: &[Outcome], summary: &Summary) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"schema\": \"rattlegpu.demo.report.v1\",\n");
    out.push_str("  \"tool\": \"rattlegpu-demo\",\n");
    out.push_str(&format!(
        "  \"version\": {},\n",
        json_escape(env!("CARGO_PKG_VERSION"))
    ));
    out.push_str("  \"generated_from\": \"examples/demo.rs\",\n");
    out.push_str("  \"authority\": \"Rust validators in src/ are authoritative; docs/demo.js is an independent browser mirror.\",\n");
    out.push_str("  \"context\": {\n");
    out.push_str("    \"limits\": \"Limits::defaults()\",\n");
    out.push_str("    \"features\": \"TEXTURE_COMPRESSION_BC | TEXTURE_FORMAT_NV12\",\n");
    out.push_str("    \"downlevel\": \"all DownlevelFlags\",\n");
    out.push_str("    \"format_features\": \"per-format WebGPU usage/MSAA table (see format_features_for)\"\n");
    out.push_str("  },\n");
    out.push_str("  \"summary\": {\n");
    out.push_str(&format!("    \"total\": {},\n", summary.total));
    out.push_str(&format!("    \"passed\": {},\n", summary.passed));
    out.push_str(&format!("    \"failed\": {},\n", summary.failed));
    out.push_str(&format!(
        "    \"expected_accept\": {},\n",
        summary.accept_expected
    ));
    out.push_str(&format!(
        "    \"expected_reject\": {},\n",
        summary.reject_expected
    ));
    out.push_str(&format!(
        "    \"all_passed\": {}\n",
        if summary.failed == 0 { "true" } else { "false" }
    ));
    out.push_str("  },\n");
    out.push_str("  \"scenarios\": [\n");
    for (index, outcome) in outcomes.iter().enumerate() {
        out.push_str("    {\n");
        out.push_str(&format!("      \"id\": {},\n", json_escape(outcome.id)));
        out.push_str(&format!("      \"area\": {},\n", json_escape(outcome.area)));
        out.push_str(&format!(
            "      \"title\": {},\n",
            json_escape(outcome.title)
        ));
        out.push_str(&format!(
            "      \"expected\": {},\n",
            json_escape(outcome.expected_verdict)
        ));
        out.push_str(&format!(
            "      \"expected_error\": {},\n",
            json_opt(outcome.expected_error)
        ));
        out.push_str(&format!(
            "      \"actual\": {},\n",
            json_escape(outcome.actual_verdict)
        ));
        out.push_str(&format!(
            "      \"actual_error\": {},\n",
            json_opt(outcome.actual_error.as_deref())
        ));
        out.push_str(&format!(
            "      \"error\": {},\n",
            json_opt(outcome.error_detail.as_deref())
        ));
        out.push_str(&format!(
            "      \"detail\": {},\n",
            json_opt(outcome.detail.as_deref())
        ));
        out.push_str(&format!(
            "      \"pass\": {}\n",
            if outcome.pass { "true" } else { "false" }
        ));
        out.push_str("    }");
        if index + 1 < outcomes.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ]\n");
    out.push_str("}\n");
    out
}

fn render_quiet(outcomes: &[Outcome], summary: &Summary, palette: &Palette) -> String {
    let mut out = String::new();
    for outcome in outcomes.iter().filter(|outcome| !outcome.pass) {
        out.push_str(&format!(
            "  {} {}\n    expected {}; got {} ({})\n",
            palette.red("FAIL"),
            outcome.id,
            cell(outcome.expected_verdict, outcome.expected_error),
            cell(outcome.actual_verdict, outcome.actual_error.as_deref()),
            outcome
                .error_detail
                .as_deref()
                .or(outcome.detail.as_deref())
                .unwrap_or("")
        ));
    }
    if summary.failed == 0 {
        out.push_str(&format!(
            "  {}  {}/{} scenarios passed.\n",
            palette.green("PASS"),
            summary.passed,
            summary.total
        ));
    } else {
        out.push_str(&format!(
            "  {}  {} of {} scenarios failed.\n",
            palette.red("FAIL"),
            summary.failed,
            summary.total
        ));
    }
    out
}

fn help_text() -> String {
    let mut out = String::new();
    out.push_str("RattleGPU validation showcase (wgpu-rattle)\n\n");
    out.push_str("USAGE:\n");
    out.push_str("    cargo run --example demo -- [OPTIONS]\n\n");
    out.push_str("OPTIONS:\n");
    out.push_str("    --json                 Print the machine-readable scenario report\n");
    out.push_str("    --quiet, -q            Print only failures and the summary\n");
    out.push_str("    --color=WHEN           auto (default), always, or never\n");
    out.push_str("    --no-color             Alias for --color=never\n");
    out.push_str("    --help, -h             Show this help\n");
    out.push_str("    --version, -V          Print the demo version\n\n");
    out.push_str("EXIT CODES:\n");
    out.push_str("    0  every scenario matched its expected verdict\n");
    out.push_str("    1  at least one scenario did not match\n");
    out.push_str("    2  invalid command-line argument\n\n");
    out.push_str("The 16 scenarios call the real wgpu_rattle validators; the browser\n");
    out.push_str("Validation Lab at docs/index.html mirrors a subset of them in JavaScript.\n");
    out
}

fn main() -> ExitCode {
    let mut json = false;
    let mut quiet = false;
    let mut color = ColorChoice::Auto;
    let mut args = std::env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => json = true,
            "--quiet" | "-q" => quiet = true,
            "--no-color" => color = ColorChoice::Never,
            "--help" | "-h" => {
                print!("{}", help_text());
                return ExitCode::SUCCESS;
            }
            "--version" | "-V" => {
                println!("rattlegpu-demo {}", env!("CARGO_PKG_VERSION"));
                return ExitCode::SUCCESS;
            }
            "--color" => match args.next().as_deref() {
                Some("auto") => color = ColorChoice::Auto,
                Some("always") => color = ColorChoice::Always,
                Some("never") => color = ColorChoice::Never,
                other => {
                    eprintln!(
                        "demo: --color expects auto, always, or never (got {:?})\n",
                        other.unwrap_or("nothing")
                    );
                    return ExitCode::from(2);
                }
            },
            value if value.starts_with("--color=") => match &value["--color=".len()..] {
                "auto" => color = ColorChoice::Auto,
                "always" => color = ColorChoice::Always,
                "never" => color = ColorChoice::Never,
                other => {
                    eprintln!(
                        "demo: --color expects auto, always, or never (got {other:?})\n"
                    );
                    return ExitCode::from(2);
                }
            },
            other => {
                eprintln!("demo: unknown argument `{other}`\n\n{}", help_text());
                return ExitCode::from(2);
            }
        }
    }

    let outcomes = run_all();
    let summary = summarize(&outcomes);
    let exit = if summary.failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    };

    if json {
        // JSON is always plain text: no ANSI, no table, no summary chatter.
        print!("{}", render_json(&outcomes, &summary));
        return exit;
    }

    let palette = Palette::new(color);
    if quiet {
        print!("{}", render_quiet(&outcomes, &summary, &palette));
    } else {
        print!("{}", render_human(&outcomes, &summary, &palette));
    }
    exit
}
