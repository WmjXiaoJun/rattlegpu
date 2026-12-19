//! Rule-by-rule, boundary and ordering tests for render-pipeline state
//! validation.
//!
//! Expected values are hand-written from the pinned upstream sources (commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`):
//!
//! * `wgpu-core/src/device/resource.rs` lines 4758-5172: the state-validation
//!   part of `Device::create_render_pipeline_or_error_inner` (color target
//!   count, independent blending, primitive state, color targets, dual-source
//!   blending, bytes per sample, depth/stencil state, `NoTargetSpecified`,
//!   pipeline sample count);
//! * `wgpu-core/src/validation.rs` lines 90-123, 1068-1252 and 2267-2308:
//!   `NumericType`, `check_color_attachment_compatibility`,
//!   `check_color_attachment_count`,
//!   `validate_color_attachment_bytes_per_sample`;
//! * `wgpu-types/src/render.rs`: the render-state data model and its helper
//!   predicates;
//! * `wgpu-types/src/texture/format.rs` lines 1323-1485 and 1993-2014:
//!   `target_pixel_byte_cost`, `target_component_alignment` and
//!   `sample_count_supported`.
//!
//! The format-feature table used by the tests is built from the
//! `wgpu-types` 31.0.1 dev-dependency's
//! `TextureFormat::guaranteed_format_features(Features::empty())`, i.e. the
//! WebGPU-guaranteed baseline. The port's own tables (`target_pixel_byte_cost`,
//! `target_component_alignment`, `NumericType::from_texture_format`) are also
//! compared against the dev-dependency where it exposes the same predicate.
//!
//! The context enables every [`PipelineCapabilities`] gate by default; tests
//! for gate failures clear or adjust the relevant boolean. The default
//! `Limits::defaults()` are used (`max_color_attachments = 8`,
//! `max_color_attachment_bytes_per_sample = 32`).

mod common;

use wgpu_rattle::flags::{
    DownlevelFlags, Features, TextureFormatFeatureFlags, TextureUsages,
};
use wgpu_rattle::format::{AstcBlock, AstcChannel, TextureFormat, TextureFormatFeatures};
use wgpu_rattle::limits::Limits;
use wgpu_rattle::pipeline::*;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The resolved format features of `format` in the WebGPU-guaranteed baseline
/// (`TextureFormat::guaranteed_format_features(Features::empty())`).
fn baseline_entry(format: TextureFormat) -> FormatFeaturesEntry {
    let upstream = common::upstream_format(format);
    let features = upstream.guaranteed_format_features(wgpu_types::Features::empty());
    FormatFeaturesEntry {
        format,
        features: TextureFormatFeatures {
            allowed_usages: TextureUsages(features.allowed_usages.bits()),
            flags: TextureFormatFeatureFlags(features.flags.bits()),
        },
    }
}

/// One entry per port `TextureFormat`, taken from the `wgpu-types` oracle.
fn baseline_format_features() -> Vec<FormatFeaturesEntry> {
    let formats = TextureFormat::all_formats();
    let mut entries = Vec::new();
    let mut index = 0;
    while index < formats.len() {
        entries.push(baseline_entry(formats[index]));
        index += 1;
    }
    entries
}

/// Default test context: default limits, no optional features, every
/// capability enabled, WebGPU-guaranteed format table.
fn ctx() -> PipelineValidationContext {
    PipelineValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
        capabilities: PipelineCapabilities::all(),
        format_features: baseline_format_features(),
    }
}

/// Context with every capability disabled.
fn ctx_no_capabilities() -> PipelineValidationContext {
    let mut context = ctx();
    context.capabilities = PipelineCapabilities::empty();
    context
}

/// Replace (or add) the table entry for `format`.
fn set_format_features(
    context: &mut PipelineValidationContext,
    format: TextureFormat,
    allowed_usages: TextureUsages,
    flags: TextureFormatFeatureFlags,
) {
    let entry = FormatFeaturesEntry {
        format,
        features: TextureFormatFeatures {
            allowed_usages,
            flags,
        },
    };
    let mut index = 0;
    while index < context.format_features.len() {
        if context.format_features[index].format == format {
            context.format_features[index] = entry;
            return;
        }
        index += 1;
    }
    context.format_features.push(entry);
}

/// Default context with one format's supplied features replaced.
fn ctx_with_format_features(
    format: TextureFormat,
    allowed_usages: TextureUsages,
    flags: TextureFormatFeatureFlags,
) -> PipelineValidationContext {
    let mut context = ctx();
    set_format_features(&mut context, format, allowed_usages, flags);
    context
}

/// Remove a format from the supplied table altogether.
fn ctx_without_format(format: TextureFormat) -> PipelineValidationContext {
    let mut context = ctx();
    let mut index = 0;
    while index < context.format_features.len() {
        if context.format_features[index].format == format {
            context.format_features.remove(index);
            break;
        }
        index += 1;
    }
    context
}

/// All sample counts plus blending, for tests that need a permissive format.
fn permissive_flags() -> TextureFormatFeatureFlags {
    TextureFormatFeatureFlags::MULTISAMPLE_X2
        .union(TextureFormatFeatureFlags::MULTISAMPLE_X4)
        .union(TextureFormatFeatureFlags::MULTISAMPLE_X8)
        .union(TextureFormatFeatureFlags::MULTISAMPLE_X16)
        .union(TextureFormatFeatureFlags::BLENDABLE)
}

fn render_attachment() -> TextureUsages {
    TextureUsages::RENDER_ATTACHMENT
}

fn target(format: TextureFormat) -> Option<ColorTargetState> {
    Some(ColorTargetState::from(format))
}

fn blend_target(format: TextureFormat, blend: BlendState) -> Option<ColorTargetState> {
    Some(ColorTargetState {
        format,
        blend: Some(blend),
        write_mask: ColorWrites::ALL,
    })
}

fn mask_target(format: TextureFormat, write_mask: ColorWrites) -> Option<ColorTargetState> {
    Some(ColorTargetState {
        format,
        blend: None,
        write_mask,
    })
}

fn pipeline_desc() -> RenderPipelineStateDescriptor {
    RenderPipelineStateDescriptor {
        primitive: PrimitiveState::default(),
        multisample: MultisampleState::default(),
        color_targets: vec![target(TextureFormat::Rgba8Unorm)],
        depth_stencil: None,
    }
}

fn desc_with_targets(color_targets: Vec<Option<ColorTargetState>>) -> RenderPipelineStateDescriptor {
    RenderPipelineStateDescriptor {
        primitive: PrimitiveState::default(),
        multisample: MultisampleState::default(),
        color_targets,
        depth_stencil: None,
    }
}

fn valid_depth(format: TextureFormat) -> DepthStencilState {
    DepthStencilState {
        format,
        depth_write_enabled: Some(true),
        depth_compare: Some(CompareFunction::Less),
        stencil: StencilState::default(),
        bias: DepthBiasState::default(),
    }
}

fn depth_state(
    format: TextureFormat,
    write: Option<bool>,
    compare: Option<CompareFunction>,
) -> DepthStencilState {
    DepthStencilState {
        format,
        depth_write_enabled: write,
        depth_compare: compare,
        stencil: StencilState::default(),
        bias: DepthBiasState::default(),
    }
}

fn check_depth(
    state: &DepthStencilState,
    sample_count: u32,
    topology: PrimitiveTopology,
    context: &PipelineValidationContext,
) -> Result<(), PipelineValidationError> {
    validate_depth_stencil_state(state, sample_count, topology, context)
}

fn color_error(target: u32, error: ColorStateError) -> PipelineValidationError {
    PipelineValidationError::ColorState { target, error }
}

fn depth_error(error: DepthStencilStateError) -> PipelineValidationError {
    PipelineValidationError::DepthStencilState(error)
}

fn attachment_error(error: ColorAttachmentError) -> PipelineValidationError {
    PipelineValidationError::ColorAttachment(error)
}

fn sample_count_error(
    count: u32,
    format: TextureFormat,
    supported: &[u32],
) -> ColorStateError {
    ColorStateError::InvalidSampleCount {
        count,
        format,
        supported: supported.to_vec(),
    }
}

fn depth_sample_count_error(
    count: u32,
    format: TextureFormat,
    supported: &[u32],
) -> DepthStencilStateError {
    DepthStencilStateError::InvalidSampleCount {
        count,
        format,
        supported: supported.to_vec(),
    }
}

// ===========================================================================
// Type model and helper predicates
// ===========================================================================

#[test]
fn primitive_topology_predicates_cover_every_variant() {
    let cases = [
        (PrimitiveTopology::PointList, false, false),
        (PrimitiveTopology::LineList, false, false),
        (PrimitiveTopology::LineStrip, true, false),
        (PrimitiveTopology::TriangleList, false, true),
        (PrimitiveTopology::TriangleStrip, true, true),
    ];
    for (topology, is_strip, is_triangles) in cases {
        assert_eq!(topology.is_strip(), is_strip, "{topology:?}.is_strip()");
        assert_eq!(
            topology.is_triangles(),
            is_triangles,
            "{topology:?}.is_triangles()"
        );
    }
    assert_eq!(PrimitiveTopology::default(), PrimitiveTopology::TriangleList);
}

#[test]
fn render_state_defaults_match_upstream() {
    let primitive = PrimitiveState::default();
    assert_eq!(primitive.topology, PrimitiveTopology::TriangleList);
    assert_eq!(primitive.strip_index_format, None);
    assert_eq!(primitive.front_face, FrontFace::Ccw);
    assert_eq!(primitive.cull_mode, CullMode::None);
    assert!(!primitive.unclipped_depth);
    assert_eq!(primitive.polygon_mode, PolygonMode::Fill);
    assert!(!primitive.conservative);

    let multisample = MultisampleState::default();
    assert_eq!(multisample.count, 1);
    assert_eq!(multisample.mask, u64::MAX);
    assert!(!multisample.alpha_to_coverage_enabled);

    assert_eq!(FrontFace::default(), FrontFace::Ccw);
    assert_eq!(PolygonMode::default(), PolygonMode::Fill);
    assert_eq!(CullMode::default(), CullMode::None);
    assert_eq!(IndexFormat::default(), IndexFormat::Uint32);
    assert_eq!(BlendOperation::default(), BlendOperation::Add);
    assert_eq!(StencilOperation::default(), StencilOperation::Keep);
    assert_eq!(StencilFaceState::default(), StencilFaceState::IGNORE);
    assert_eq!(BlendComponent::default(), BlendComponent::REPLACE);
    let stencil = StencilState::default();
    assert_eq!(stencil.front, StencilFaceState::IGNORE);
    assert_eq!(stencil.back, StencilFaceState::IGNORE);
    assert_eq!(stencil.read_mask, 0);
    assert_eq!(stencil.write_mask, 0);
    let bias = DepthBiasState::default();
    assert_eq!(bias.constant, 0);
    assert_eq!(bias.slope_scale, 0.0);
    assert_eq!(bias.clamp, 0.0);
}

#[test]
fn index_format_byte_sizes() {
    assert_eq!(IndexFormat::Uint16.byte_size(), 2);
    assert_eq!(IndexFormat::Uint32.byte_size(), 4);
}

#[test]
fn pipeline_capabilities_map_each_boolean_to_its_capability() {
    let all = PipelineCapabilities::all();
    assert!(all.depth_clip_control);
    assert!(all.polygon_mode_line);
    assert!(all.polygon_mode_point);
    assert!(all.conservative_rasterization);
    assert!(all.independent_blend);
    assert!(all.dual_source_blending);
    assert!(all.depth_bias_clamp);
    for capability in [
        PipelineCapability::DepthClipControl,
        PipelineCapability::PolygonModeLine,
        PipelineCapability::PolygonModePoint,
        PipelineCapability::ConservativeRasterization,
        PipelineCapability::IndependentBlend,
        PipelineCapability::DualSourceBlending,
        PipelineCapability::DepthBiasClamp,
    ] {
        assert!(all.allows(capability), "{capability:?}");
        assert!(
            !PipelineCapabilities::default().allows(capability),
            "{capability:?}"
        );
        assert!(
            !PipelineCapabilities::empty().allows(capability),
            "{capability:?}"
        );
    }

    let cases = [
        (
            PipelineCapabilities {
                depth_clip_control: true,
                ..PipelineCapabilities::default()
            },
            PipelineCapability::DepthClipControl,
        ),
        (
            PipelineCapabilities {
                polygon_mode_line: true,
                ..PipelineCapabilities::default()
            },
            PipelineCapability::PolygonModeLine,
        ),
        (
            PipelineCapabilities {
                polygon_mode_point: true,
                ..PipelineCapabilities::default()
            },
            PipelineCapability::PolygonModePoint,
        ),
        (
            PipelineCapabilities {
                conservative_rasterization: true,
                ..PipelineCapabilities::default()
            },
            PipelineCapability::ConservativeRasterization,
        ),
        (
            PipelineCapabilities {
                independent_blend: true,
                ..PipelineCapabilities::default()
            },
            PipelineCapability::IndependentBlend,
        ),
        (
            PipelineCapabilities {
                dual_source_blending: true,
                ..PipelineCapabilities::default()
            },
            PipelineCapability::DualSourceBlending,
        ),
        (
            PipelineCapabilities {
                depth_bias_clamp: true,
                ..PipelineCapabilities::default()
            },
            PipelineCapability::DepthBiasClamp,
        ),
    ];
    for (capabilities, expected) in cases {
        for capability in [
            PipelineCapability::DepthClipControl,
            PipelineCapability::PolygonModeLine,
            PipelineCapability::PolygonModePoint,
            PipelineCapability::ConservativeRasterization,
            PipelineCapability::IndependentBlend,
            PipelineCapability::DualSourceBlending,
            PipelineCapability::DepthBiasClamp,
        ] {
            assert_eq!(
                capabilities.allows(capability),
                capability == expected,
                "expected only {expected:?} to be enabled, got {capability:?}"
            );
        }
    }
}

#[test]
fn cull_mode_round_trips_upstream_face_option() {
    assert_eq!(CullMode::None.face(), None);
    assert_eq!(CullMode::Front.face(), Some(Face::Front));
    assert_eq!(CullMode::Back.face(), Some(Face::Back));
    assert_eq!(CullMode::from_face(None), CullMode::None);
    assert_eq!(CullMode::from_face(Some(Face::Front)), CullMode::Front);
    assert_eq!(CullMode::from_face(Some(Face::Back)), CullMode::Back);
    assert_eq!(CullMode::from_face(CullMode::Back.face()), CullMode::Back);
}

#[test]
fn color_writes_bit_operations() {
    assert_eq!(ColorWrites::NONE.bits(), 0);
    assert_eq!(ColorWrites::RED.bits(), 1);
    assert_eq!(ColorWrites::GREEN.bits(), 2);
    assert_eq!(ColorWrites::BLUE.bits(), 4);
    assert_eq!(ColorWrites::ALPHA.bits(), 8);
    assert_eq!(ColorWrites::COLOR.bits(), 0b0111);
    assert_eq!(ColorWrites::ALL.bits(), 0b1111);
    assert_eq!(ColorWrites::KNOWN, ColorWrites::ALL);
    assert_eq!(ColorWrites::default(), ColorWrites::ALL);
    assert_eq!(ColorWrites::empty(), ColorWrites::NONE);
    assert_eq!(ColorWrites::all(), ColorWrites::ALL);

    let red = ColorWrites::RED;
    let green = ColorWrites::GREEN;
    let both = red.union(green);
    assert_eq!(both, ColorWrites::RED.union(ColorWrites::GREEN));
    assert!(both.contains(red));
    assert!(both.contains(green));
    assert!(!both.contains(ColorWrites::BLUE));
    assert!(both.intersects(green));
    assert!(!both.intersects(ColorWrites::ALPHA));
    assert_eq!(both.intersection(red), red);
    assert_eq!(ColorWrites::ALL.difference(ColorWrites::ALPHA), ColorWrites::COLOR);
    assert_eq!(ColorWrites::ALL.complement(), ColorWrites::NONE);
    assert!(ColorWrites::NONE.is_empty());
    assert!(!ColorWrites::ALL.is_empty());

    assert_eq!(ColorWrites::from_bits(0xF), Some(ColorWrites::ALL));
    assert_eq!(ColorWrites::from_bits(0b0101), Some(ColorWrites::RED.union(ColorWrites::BLUE)));
    assert_eq!(ColorWrites::from_bits(0x10), None);
    assert_eq!(ColorWrites::from_bits(0xFFFF_FFFF), None);
    assert_eq!(ColorWrites::from_bits_truncate(0x1F), ColorWrites::ALL);

    assert!(!ColorWrites::ALL.contains_unknown_bits());
    assert!(!ColorWrites::NONE.contains_unknown_bits());
    let unknown = ColorWrites(0x1F);
    assert!(unknown.contains_unknown_bits());
    assert_eq!(unknown.unknown_bits(), ColorWrites(0x10));
    assert!(ColorWrites(1 << 31).contains_unknown_bits());
}

const ALL_BLEND_FACTORS: [BlendFactor; 17] = [
    BlendFactor::Zero,
    BlendFactor::One,
    BlendFactor::Src,
    BlendFactor::OneMinusSrc,
    BlendFactor::SrcAlpha,
    BlendFactor::OneMinusSrcAlpha,
    BlendFactor::Dst,
    BlendFactor::OneMinusDst,
    BlendFactor::DstAlpha,
    BlendFactor::OneMinusDstAlpha,
    BlendFactor::SrcAlphaSaturated,
    BlendFactor::Constant,
    BlendFactor::OneMinusConstant,
    BlendFactor::Src1,
    BlendFactor::OneMinusSrc1,
    BlendFactor::Src1Alpha,
    BlendFactor::OneMinusSrc1Alpha,
];

#[test]
fn blend_factor_predicates_cover_every_variant() {
    for factor in ALL_BLEND_FACTORS {
        let expected_alpha = matches!(
            factor,
            BlendFactor::SrcAlpha
                | BlendFactor::OneMinusSrcAlpha
                | BlendFactor::SrcAlphaSaturated
                | BlendFactor::Src1Alpha
                | BlendFactor::OneMinusSrc1Alpha
        );
        assert_eq!(factor.uses_source_alpha(), expected_alpha, "{factor:?}");
        let expected_second = matches!(
            factor,
            BlendFactor::Src1
                | BlendFactor::OneMinusSrc1
                | BlendFactor::Src1Alpha
                | BlendFactor::OneMinusSrc1Alpha
        );
        assert_eq!(
            factor.uses_second_blend_source(),
            expected_second,
            "{factor:?}"
        );
    }
    // The two predicates overlap on the Src1 alpha factors only.
    assert!(BlendFactor::Src1Alpha.uses_source_alpha());
    assert!(BlendFactor::Src1Alpha.uses_second_blend_source());
    assert!(!BlendFactor::Src1.uses_source_alpha());
    assert!(BlendFactor::Src1.uses_second_blend_source());
}

#[test]
fn blend_component_and_state_constants() {
    assert_eq!(
        BlendComponent::REPLACE,
        BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::Zero,
            operation: BlendOperation::Add,
        }
    );
    assert_eq!(
        BlendComponent::OVER,
        BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::OneMinusSrcAlpha,
            operation: BlendOperation::Add,
        }
    );
    assert_eq!(BlendState::REPLACE.color, BlendComponent::REPLACE);
    assert_eq!(BlendState::REPLACE.alpha, BlendComponent::REPLACE);
    assert_eq!(
        BlendState::ALPHA_BLENDING.color,
        BlendComponent {
            src_factor: BlendFactor::SrcAlpha,
            dst_factor: BlendFactor::OneMinusSrcAlpha,
            operation: BlendOperation::Add,
        }
    );
    assert_eq!(BlendState::ALPHA_BLENDING.alpha, BlendComponent::OVER);
    assert_eq!(
        BlendState::PREMULTIPLIED_ALPHA_BLENDING.color,
        BlendComponent::OVER
    );
    assert_eq!(
        BlendState::PREMULTIPLIED_ALPHA_BLENDING.alpha,
        BlendComponent::OVER
    );
    assert_eq!(BlendState::ADDITIVE.color.src_factor, BlendFactor::One);
    assert_eq!(BlendState::ADDITIVE.color.dst_factor, BlendFactor::One);
    assert_eq!(BlendState::ADDITIVE.alpha.src_factor, BlendFactor::One);
    assert_eq!(BlendState::ADDITIVE.alpha.dst_factor, BlendFactor::One);

    for factor in ALL_BLEND_FACTORS {
        let constant = matches!(
            factor,
            BlendFactor::Constant | BlendFactor::OneMinusConstant
        );
        let src_only = BlendComponent {
            src_factor: factor,
            dst_factor: BlendFactor::One,
            operation: BlendOperation::Add,
        };
        assert_eq!(src_only.uses_constant(), constant, "src {factor:?}");
        let dst_only = BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: factor,
            operation: BlendOperation::Add,
        };
        assert_eq!(dst_only.uses_constant(), constant, "dst {factor:?}");
    }
}

#[test]
fn compare_function_needs_ref_value() {
    assert!(!CompareFunction::Never.needs_ref_value());
    assert!(!CompareFunction::Always.needs_ref_value());
    for compare in [
        CompareFunction::Less,
        CompareFunction::Equal,
        CompareFunction::LessEqual,
        CompareFunction::Greater,
        CompareFunction::NotEqual,
        CompareFunction::GreaterEqual,
    ] {
        assert!(compare.needs_ref_value(), "{compare:?}");
    }
}

fn writes_face() -> StencilFaceState {
    StencilFaceState {
        compare: CompareFunction::Always,
        fail_op: StencilOperation::Keep,
        depth_fail_op: StencilOperation::Keep,
        pass_op: StencilOperation::Replace,
    }
}

#[test]
fn stencil_face_helpers() {
    let ignore = StencilFaceState::IGNORE;
    assert_eq!(ignore.compare, CompareFunction::Always);
    assert_eq!(ignore.fail_op, StencilOperation::Keep);
    assert_eq!(ignore.depth_fail_op, StencilOperation::Keep);
    assert_eq!(ignore.pass_op, StencilOperation::Keep);
    assert!(!ignore.needs_ref_value());
    assert!(ignore.is_read_only());

    // The reference value is needed by comparisons and by Replace operations.
    for compare in [
        CompareFunction::Less,
        CompareFunction::Equal,
        CompareFunction::LessEqual,
        CompareFunction::Greater,
        CompareFunction::NotEqual,
        CompareFunction::GreaterEqual,
    ] {
        let state = StencilFaceState {
            compare,
            ..StencilFaceState::IGNORE
        };
        assert!(state.needs_ref_value(), "{compare:?}");
    }
    for operation in [
        StencilOperation::Keep,
        StencilOperation::Zero,
        StencilOperation::Invert,
        StencilOperation::IncrementClamp,
        StencilOperation::DecrementClamp,
        StencilOperation::IncrementWrap,
        StencilOperation::DecrementWrap,
    ] {
        let fail = StencilFaceState {
            fail_op: operation,
            ..StencilFaceState::IGNORE
        };
        let depth_fail = StencilFaceState {
            depth_fail_op: operation,
            ..StencilFaceState::IGNORE
        };
        let pass = StencilFaceState {
            pass_op: operation,
            ..StencilFaceState::IGNORE
        };
        assert_eq!(fail.needs_ref_value(), false, "{operation:?} fail");
        assert_eq!(depth_fail.needs_ref_value(), false, "{operation:?} depth_fail");
        assert_eq!(pass.needs_ref_value(), false, "{operation:?} pass");
    }
    for state in [
        StencilFaceState {
            fail_op: StencilOperation::Replace,
            ..StencilFaceState::IGNORE
        },
        StencilFaceState {
            depth_fail_op: StencilOperation::Replace,
            ..StencilFaceState::IGNORE
        },
        StencilFaceState {
            pass_op: StencilOperation::Replace,
            ..StencilFaceState::IGNORE
        },
    ] {
        assert!(state.needs_ref_value());
    }

    // Read-only iff all three operations are Keep.
    for operation in [
        StencilOperation::Zero,
        StencilOperation::Replace,
        StencilOperation::Invert,
        StencilOperation::IncrementClamp,
        StencilOperation::DecrementClamp,
        StencilOperation::IncrementWrap,
        StencilOperation::DecrementWrap,
    ] {
        assert!(
            !StencilFaceState {
                fail_op: operation,
                ..StencilFaceState::IGNORE
            }
            .is_read_only()
        );
        assert!(
            !StencilFaceState {
                depth_fail_op: operation,
                ..StencilFaceState::IGNORE
            }
            .is_read_only()
        );
        assert!(
            !StencilFaceState {
                pass_op: operation,
                ..StencilFaceState::IGNORE
            }
            .is_read_only()
        );
    }
}

#[test]
fn stencil_state_enabled_and_read_only() {
    let non_ignore = StencilFaceState {
        compare: CompareFunction::Less,
        ..StencilFaceState::IGNORE
    };
    let default = StencilState::default();
    assert!(!default.is_enabled());
    assert!(!default.needs_ref_value());
    assert!(default.is_read_only(CullMode::None));

    // Non-IGNORE face with both masks zero: disabled.
    let mut state = StencilState {
        front: non_ignore,
        ..StencilState::default()
    };
    assert!(!state.is_enabled());
    state.read_mask = 1;
    assert!(state.is_enabled());
    state.read_mask = 0;
    state.write_mask = 1;
    assert!(state.is_enabled());

    // Masks non-zero but both faces IGNORE: disabled.
    let masks_only = StencilState {
        front: StencilFaceState::IGNORE,
        back: StencilFaceState::IGNORE,
        read_mask: 1,
        write_mask: 1,
    };
    assert!(!masks_only.is_enabled());

    // Only the back face may be non-IGNORE.
    let back_only = StencilState {
        front: StencilFaceState::IGNORE,
        back: non_ignore,
        read_mask: 0,
        write_mask: 1,
    };
    assert!(back_only.is_enabled());

    // needs_ref_value checks both faces and CompareFunction::needs_ref_value.
    assert!(StencilState {
        front: non_ignore,
        ..StencilState::default()
    }
    .needs_ref_value());
    assert!(StencilState {
        back: StencilFaceState {
            pass_op: StencilOperation::Replace,
            ..StencilFaceState::IGNORE
        },
        ..StencilState::default()
    }
    .needs_ref_value());

    // Read-only: zero write mask wins even with writing faces.
    let writes = StencilState {
        front: writes_face(),
        back: writes_face(),
        read_mask: 1,
        write_mask: 0,
    };
    assert!(writes.is_read_only(CullMode::None));

    // Both faces write: culling one face makes it read-only.
    let writes_both = StencilState {
        front: writes_face(),
        back: writes_face(),
        read_mask: 1,
        write_mask: 1,
    };
    assert!(!writes_both.is_read_only(CullMode::None));
    assert!(!writes_both.is_read_only(CullMode::Front));
    assert!(!writes_both.is_read_only(CullMode::Back));

    // Front writes, back read-only: only culling the front makes it read-only.
    let front_writes = StencilState {
        front: writes_face(),
        back: StencilFaceState::IGNORE,
        read_mask: 1,
        write_mask: 1,
    };
    assert!(!front_writes.is_read_only(CullMode::None));
    assert!(front_writes.is_read_only(CullMode::Front));
    assert!(!front_writes.is_read_only(CullMode::Back));

    // Back writes, front read-only: only culling the back makes it read-only.
    let back_writes = StencilState {
        front: StencilFaceState::IGNORE,
        back: writes_face(),
        read_mask: 1,
        write_mask: 1,
    };
    assert!(!back_writes.is_read_only(CullMode::None));
    assert!(!back_writes.is_read_only(CullMode::Front));
    assert!(back_writes.is_read_only(CullMode::Back));
}

#[test]
fn depth_stencil_helpers() {
    let base = depth_state(TextureFormat::Depth32Float, None, None);
    assert!(!base.is_depth_enabled());
    assert!(base.is_depth_read_only());

    // depth_write_enabled = Some(false), compare None/Always: disabled.
    let read_only = depth_state(
        TextureFormat::Depth32Float,
        Some(false),
        Some(CompareFunction::Always),
    );
    assert!(!read_only.is_depth_enabled());
    assert!(read_only.is_depth_read_only());

    // Any write enable: enabled.
    let write_only = depth_state(TextureFormat::Depth32Float, Some(true), None);
    assert!(write_only.is_depth_enabled());
    assert!(!write_only.is_depth_read_only());

    // A comparison other than the default Always enables depth testing.
    let compare_less = depth_state(
        TextureFormat::Depth32Float,
        Some(false),
        Some(CompareFunction::Less),
    );
    assert!(compare_less.is_depth_enabled());
    assert!(compare_less.is_depth_read_only());

    let compare_never = depth_state(
        TextureFormat::Depth32Float,
        Some(false),
        Some(CompareFunction::Never),
    );
    assert!(compare_never.is_depth_enabled());

    // is_stencil_read_only delegates to StencilState::is_read_only.
    let stencil_writes = DepthStencilState {
        format: TextureFormat::Depth24PlusStencil8,
        depth_write_enabled: Some(false),
        depth_compare: None,
        stencil: StencilState {
            front: writes_face(),
            back: writes_face(),
            read_mask: 1,
            write_mask: 1,
        },
        bias: DepthBiasState::default(),
    };
    assert!(!stencil_writes.is_stencil_read_only(CullMode::None));
    assert!(!stencil_writes.is_stencil_read_only(CullMode::Front));

    // DepthBiasState::is_enabled ignores clamp.
    let bias = DepthBiasState::default();
    assert!(!bias.is_enabled());
    assert!(DepthBiasState {
        constant: 1,
        ..DepthBiasState::default()
    }
    .is_enabled());
    assert!(DepthBiasState {
        constant: -1,
        ..DepthBiasState::default()
    }
    .is_enabled());
    assert!(DepthBiasState {
        slope_scale: 0.5,
        ..DepthBiasState::default()
    }
    .is_enabled());
    assert!(DepthBiasState {
        slope_scale: -0.5,
        ..DepthBiasState::default()
    }
    .is_enabled());
    assert!(!DepthBiasState {
        clamp: 1.0,
        ..DepthBiasState::default()
    }
    .is_enabled());
}

// ===========================================================================
// Format metadata tables
// ===========================================================================

#[test]
fn target_pixel_byte_cost_and_alignment_match_upstream_for_every_format() {
    let formats = TextureFormat::all_formats();
    let mut count = 0;
    for format in formats {
        let upstream = common::upstream_format(format);
        assert_eq!(
            target_pixel_byte_cost(format),
            upstream.target_pixel_byte_cost(),
            "target_pixel_byte_cost({format:?})"
        );
        assert_eq!(
            target_component_alignment(format),
            upstream.target_component_alignment(),
            "target_component_alignment({format:?})"
        );
        assert_eq!(
            target_pixel_byte_cost(format).is_some(),
            target_component_alignment(format).is_some(),
            "cost/alignment availability for {format:?}"
        );
        if let Some(cost) = target_pixel_byte_cost(format) {
            assert!(cost <= MAX_TARGET_PIXEL_BYTE_COST);
            count += 1;
        }
    }
    assert!(count > 0);
    assert_eq!(MAX_TARGET_PIXEL_BYTE_COST, 16);
}

#[test]
fn target_byte_cost_table_spot_checks() {
    assert_eq!(target_pixel_byte_cost(TextureFormat::R8Unorm), Some(1));
    assert_eq!(target_component_alignment(TextureFormat::R8Unorm), Some(1));
    assert_eq!(target_pixel_byte_cost(TextureFormat::R16Float), Some(2));
    assert_eq!(target_component_alignment(TextureFormat::R16Float), Some(2));
    assert_eq!(target_pixel_byte_cost(TextureFormat::Rgba8Unorm), Some(8));
    assert_eq!(target_component_alignment(TextureFormat::Rgba8Unorm), Some(1));
    assert_eq!(target_pixel_byte_cost(TextureFormat::Rg16Float), Some(4));
    assert_eq!(target_component_alignment(TextureFormat::Rg16Float), Some(2));
    assert_eq!(target_pixel_byte_cost(TextureFormat::Rgb10a2Unorm), Some(8));
    assert_eq!(target_component_alignment(TextureFormat::Rgb10a2Unorm), Some(4));
    assert_eq!(target_pixel_byte_cost(TextureFormat::Rgba16Float), Some(8));
    assert_eq!(target_component_alignment(TextureFormat::Rgba16Float), Some(2));
    assert_eq!(target_pixel_byte_cost(TextureFormat::Rgba32Float), Some(16));
    assert_eq!(target_component_alignment(TextureFormat::Rgba32Float), Some(4));
    assert_eq!(target_pixel_byte_cost(TextureFormat::R64Uint), Some(8));
    assert_eq!(target_component_alignment(TextureFormat::R64Uint), Some(4));
    assert_eq!(target_pixel_byte_cost(TextureFormat::Rgb9e5Ufloat), None);
    assert_eq!(target_component_alignment(TextureFormat::Rgb9e5Ufloat), None);
    assert_eq!(target_pixel_byte_cost(TextureFormat::Bc1RgbaUnorm), None);
    assert_eq!(target_pixel_byte_cost(TextureFormat::Depth32Float), None);
    assert_eq!(target_pixel_byte_cost(TextureFormat::NV12), None);
    assert_eq!(target_component_alignment(TextureFormat::NV12), None);
}

/// Hard-coded transcription of the `NumericType::from_texture_format` table
/// (`wgpu-core/src/validation.rs` lines 1123-1205).
fn expected_numeric_type(
    format: TextureFormat,
) -> Option<(NumericDimension, ScalarKind)> {
    use NumericDimension::{Scalar, Vector};
    use ScalarKind::{Float, Sint, Uint};
    use VectorSize::{Bi, Quad, Tri};
    let value = match format {
        TextureFormat::R8Unorm
        | TextureFormat::R8Snorm
        | TextureFormat::R16Float
        | TextureFormat::R32Float => (Scalar, Float),
        TextureFormat::R8Uint
        | TextureFormat::R16Uint
        | TextureFormat::R32Uint
        | TextureFormat::R64Uint => (Scalar, Uint),
        TextureFormat::R8Sint | TextureFormat::R16Sint | TextureFormat::R32Sint => (Scalar, Sint),
        TextureFormat::Rg8Unorm
        | TextureFormat::Rg8Snorm
        | TextureFormat::Rg16Float
        | TextureFormat::Rg32Float
        | TextureFormat::Rg16Snorm
        | TextureFormat::Rg16Unorm => (Vector(Bi), Float),
        TextureFormat::Rg8Uint | TextureFormat::Rg16Uint | TextureFormat::Rg32Uint => {
            (Vector(Bi), Uint)
        }
        TextureFormat::Rg8Sint | TextureFormat::Rg16Sint | TextureFormat::Rg32Sint => {
            (Vector(Bi), Sint)
        }
        TextureFormat::R16Snorm | TextureFormat::R16Unorm => (Scalar, Float),
        TextureFormat::Rgba16Snorm | TextureFormat::Rgba16Unorm => (Vector(Quad), Float),
        TextureFormat::Rgba8Unorm
        | TextureFormat::Rgba8UnormSrgb
        | TextureFormat::Rgba8Snorm
        | TextureFormat::Bgra8Unorm
        | TextureFormat::Bgra8UnormSrgb
        | TextureFormat::Rgb10a2Unorm
        | TextureFormat::Rgba16Float
        | TextureFormat::Rgba32Float => (Vector(Quad), Float),
        TextureFormat::Rgba8Uint
        | TextureFormat::Rgba16Uint
        | TextureFormat::Rgba32Uint
        | TextureFormat::Rgb10a2Uint => (Vector(Quad), Uint),
        TextureFormat::Rgba8Sint | TextureFormat::Rgba16Sint | TextureFormat::Rgba32Sint => {
            (Vector(Quad), Sint)
        }
        TextureFormat::Rg11b10Ufloat | TextureFormat::Rgb9e5Ufloat => (Vector(Tri), Float),
        TextureFormat::Bc1RgbaUnorm
        | TextureFormat::Bc1RgbaUnormSrgb
        | TextureFormat::Bc2RgbaUnorm
        | TextureFormat::Bc2RgbaUnormSrgb
        | TextureFormat::Bc3RgbaUnorm
        | TextureFormat::Bc3RgbaUnormSrgb
        | TextureFormat::Bc7RgbaUnorm
        | TextureFormat::Bc7RgbaUnormSrgb
        | TextureFormat::Etc2Rgb8A1Unorm
        | TextureFormat::Etc2Rgb8A1UnormSrgb
        | TextureFormat::Etc2Rgba8Unorm
        | TextureFormat::Etc2Rgba8UnormSrgb
        | TextureFormat::Astc { .. } => (Vector(Quad), Float),
        TextureFormat::Bc4RUnorm
        | TextureFormat::Bc4RSnorm
        | TextureFormat::EacR11Unorm
        | TextureFormat::EacR11Snorm => (Scalar, Float),
        TextureFormat::Bc5RgUnorm
        | TextureFormat::Bc5RgSnorm
        | TextureFormat::EacRg11Unorm
        | TextureFormat::EacRg11Snorm => (Vector(Bi), Float),
        TextureFormat::Bc6hRgbUfloat
        | TextureFormat::Bc6hRgbFloat
        | TextureFormat::Etc2Rgb8Unorm
        | TextureFormat::Etc2Rgb8UnormSrgb => (Vector(Tri), Float),
        TextureFormat::Stencil8
        | TextureFormat::Depth16Unorm
        | TextureFormat::Depth24Plus
        | TextureFormat::Depth24PlusStencil8
        | TextureFormat::Depth32Float
        | TextureFormat::Depth32FloatStencil8
        | TextureFormat::NV12
        | TextureFormat::P010 => return None,
    };
    Some(value)
}

#[test]
fn numeric_type_from_texture_format_matches_upstream_table_for_every_format() {
    let formats = TextureFormat::all_formats();
    let mut some_count = 0;
    let mut none_count = 0;
    for format in formats {
        let expected = expected_numeric_type(format);
        let actual = NumericType::from_texture_format(format);
        match expected {
            Some((dim, scalar)) => {
                some_count += 1;
                assert_eq!(
                    actual,
                    Some(NumericType::new(dim, scalar)),
                    "NumericType for {format:?}"
                );
            }
            None => {
                none_count += 1;
                assert_eq!(actual, None, "NumericType for {format:?}");
            }
        }
    }
    assert_eq!(none_count, 8, "depth/stencil, NV12 and P010 map to None");
    assert!(some_count > 0);

    // Spot checks of each dimension/kind combination and helper constructors.
    assert_eq!(
        NumericType::from_texture_format(TextureFormat::R8Unorm),
        Some(NumericType::scalar(ScalarKind::Float))
    );
    assert_eq!(
        NumericType::from_texture_format(TextureFormat::Rg8Sint),
        Some(NumericType::vector(VectorSize::Bi, ScalarKind::Sint))
    );
    assert_eq!(
        NumericType::from_texture_format(TextureFormat::Rgb9e5Ufloat),
        Some(NumericType::vector(VectorSize::Tri, ScalarKind::Float))
    );
    assert_eq!(
        NumericType::from_texture_format(TextureFormat::Rgba8Uint),
        Some(NumericType::vector(VectorSize::Quad, ScalarKind::Uint))
    );
    assert_eq!(
        NumericType::from_texture_format(TextureFormat::R64Uint),
        Some(NumericType::scalar(ScalarKind::Uint))
    );
    assert_eq!(
        NumericType::from_texture_format(TextureFormat::Bc4RUnorm),
        Some(NumericType::scalar(ScalarKind::Float))
    );
    assert_eq!(
        NumericType::from_texture_format(TextureFormat::Astc {
            block: AstcBlock::B4x4,
            channel: AstcChannel::Unorm,
        }),
        Some(NumericType::vector(VectorSize::Quad, ScalarKind::Float))
    );
    assert_eq!(
        NumericType::from_texture_format(TextureFormat::Depth32FloatStencil8),
        None
    );
}

#[test]
fn compatible_with_shader_output_matrix() {
    use NumericDimension::{Matrix, Scalar, Vector};
    use ScalarKind::{Float, Sint, Uint};
    use VectorSize::{Bi, Quad, Tri};

    let dims = [
        Scalar,
        Vector(Bi),
        Vector(Tri),
        Vector(Quad),
        Matrix(Bi, Tri),
        Matrix(Tri, Bi),
        Matrix(Bi, Bi),
    ];
    let kinds = [Float, Sint, Uint];

    for pipeline_dim in dims {
        for shader_dim in dims {
            let expected_dim = match (pipeline_dim, shader_dim) {
                (Scalar, Scalar) => true,
                (Scalar, Vector(_)) => true,
                (Vector(pipeline), Vector(shader)) => pipeline.lanes() <= shader.lanes(),
                (
                    Matrix(pipeline_columns, pipeline_rows),
                    Matrix(shader_columns, shader_rows),
                ) => pipeline_columns == shader_columns && pipeline_rows == shader_rows,
                _ => false,
            };
            for pipeline_kind in kinds {
                for shader_kind in kinds {
                    let pipeline_type = NumericType::new(pipeline_dim, pipeline_kind);
                    let shader_type = NumericType::new(shader_dim, shader_kind);
                    let expected = pipeline_kind == shader_kind && expected_dim;
                    assert_eq!(
                        pipeline_type.compatible_with_shader_output(shader_type),
                        expected,
                        "{pipeline_type:?} covered by {shader_type:?}"
                    );
                }
            }
        }
    }

    // Explicit examples: scalar pipeline formats cover any vector width.
    let r8 = NumericType::from_texture_format(TextureFormat::R8Unorm).unwrap();
    for shader_dim in [Scalar, Vector(Bi), Vector(Tri), Vector(Quad)] {
        assert!(r8.compatible_with_shader_output(NumericType::new(shader_dim, Float)));
    }
    assert!(!r8.compatible_with_shader_output(NumericType::new(Scalar, Uint)));
    assert!(!r8.compatible_with_shader_output(NumericType::new(Scalar, Sint)));
    assert!(!r8.compatible_with_shader_output(NumericType::new(Matrix(Bi, Bi), Float)));

    // Vectors are covariant only in the pipeline <= shader direction.
    let rg = NumericType::from_texture_format(TextureFormat::Rg8Unorm).unwrap();
    assert!(rg.compatible_with_shader_output(NumericType::vector(VectorSize::Bi, Float)));
    assert!(rg.compatible_with_shader_output(NumericType::vector(VectorSize::Tri, Float)));
    assert!(rg.compatible_with_shader_output(NumericType::vector(VectorSize::Quad, Float)));
    assert!(!rg.compatible_with_shader_output(NumericType::scalar(Float)));

    let rgba = NumericType::from_texture_format(TextureFormat::Rgba8Unorm).unwrap();
    assert!(rgba.compatible_with_shader_output(NumericType::vector(VectorSize::Quad, Float)));
    assert!(!rgba.compatible_with_shader_output(NumericType::vector(VectorSize::Tri, Float)));
    assert!(!rgba.compatible_with_shader_output(NumericType::vector(VectorSize::Bi, Float)));
    assert!(!rgba.compatible_with_shader_output(NumericType::scalar(Float)));

    let rg11 = NumericType::from_texture_format(TextureFormat::Rg11b10Ufloat).unwrap();
    assert!(rg11.compatible_with_shader_output(NumericType::vector(VectorSize::Tri, Float)));
    assert!(rg11.compatible_with_shader_output(NumericType::vector(VectorSize::Quad, Float)));
    assert!(!rg11.compatible_with_shader_output(NumericType::vector(VectorSize::Bi, Float)));

    // Integer kinds do not mix even when dimensions agree.
    assert!(!NumericType::vector(VectorSize::Quad, Uint)
        .compatible_with_shader_output(NumericType::vector(VectorSize::Quad, Float)));
    assert!(!NumericType::vector(VectorSize::Quad, Sint)
        .compatible_with_shader_output(NumericType::vector(VectorSize::Quad, Uint)));
}

#[test]
fn color_attachment_compatibility_accepts_covered_outputs() {
    let cases = [
        (TextureFormat::Rgba8Unorm, VectorSize::Quad, ScalarKind::Float),
        (TextureFormat::Rgba8Unorm, VectorSize::Quad, ScalarKind::Float),
        (TextureFormat::R8Unorm, VectorSize::Quad, ScalarKind::Float),
        (TextureFormat::R8Unorm, VectorSize::Bi, ScalarKind::Float),
        (TextureFormat::Rg8Unorm, VectorSize::Tri, ScalarKind::Float),
        (TextureFormat::Rg8Unorm, VectorSize::Bi, ScalarKind::Float),
        (TextureFormat::Rgba16Float, VectorSize::Quad, ScalarKind::Float),
        (TextureFormat::Rgba8Uint, VectorSize::Quad, ScalarKind::Uint),
        (TextureFormat::Rgba8Sint, VectorSize::Quad, ScalarKind::Sint),
        (TextureFormat::Rgb9e5Ufloat, VectorSize::Tri, ScalarKind::Float),
        (TextureFormat::Rgb9e5Ufloat, VectorSize::Quad, ScalarKind::Float),
        (TextureFormat::Bc1RgbaUnorm, VectorSize::Quad, ScalarKind::Float),
        (TextureFormat::R64Uint, VectorSize::Bi, ScalarKind::Uint),
    ];
    for (format, shader_size, shader_kind) in cases {
        let state = ColorTargetState::from(format);
        let output = NumericType::vector(shader_size, shader_kind);
        assert_eq!(
            check_color_attachment_compatibility(&state, output),
            Ok(()),
            "{format:?} covered by {output:?}"
        );
    }
    // Scalar shader output for a scalar target format.
    assert_eq!(
        check_color_attachment_compatibility(
            &ColorTargetState::from(TextureFormat::R8Unorm),
            NumericType::scalar(ScalarKind::Float)
        ),
        Ok(())
    );
}

#[test]
fn color_attachment_compatibility_rejects_incompatible_types() {
    // Dimension mismatch.
    let rgba = ColorTargetState::from(TextureFormat::Rgba8Unorm);
    let rgba_float = NumericType::vector(VectorSize::Quad, ScalarKind::Float);
    assert_eq!(
        check_color_attachment_compatibility(
            &rgba,
            NumericType::vector(VectorSize::Tri, ScalarKind::Float)
        ),
        Err(ColorStateError::IncompatibleFormat {
            pipeline: rgba_float,
            shader: NumericType::vector(VectorSize::Tri, ScalarKind::Float),
        })
    );
    assert_eq!(
        check_color_attachment_compatibility(&rgba, NumericType::scalar(ScalarKind::Float)),
        Err(ColorStateError::IncompatibleFormat {
            pipeline: rgba_float,
            shader: NumericType::scalar(ScalarKind::Float),
        })
    );

    // Scalar kind mismatch (same dimension).
    assert_eq!(
        check_color_attachment_compatibility(
            &rgba,
            NumericType::vector(VectorSize::Quad, ScalarKind::Sint)
        ),
        Err(ColorStateError::IncompatibleFormat {
            pipeline: rgba_float,
            shader: NumericType::vector(VectorSize::Quad, ScalarKind::Sint),
        })
    );
    assert_eq!(
        check_color_attachment_compatibility(
            &ColorTargetState::from(TextureFormat::Rgba8Uint),
            rgba_float
        ),
        Err(ColorStateError::IncompatibleFormat {
            pipeline: NumericType::vector(VectorSize::Quad, ScalarKind::Uint),
            shader: rgba_float,
        })
    );

    // Narrower pipeline vector cannot cover a wider shader output.
    let rg8 = ColorTargetState::from(TextureFormat::Rg8Unorm);
    let rg8_float = NumericType::vector(VectorSize::Bi, ScalarKind::Float);
    assert_eq!(
        check_color_attachment_compatibility(&rg8, NumericType::scalar(ScalarKind::Float)),
        Err(ColorStateError::IncompatibleFormat {
            pipeline: rg8_float,
            shader: NumericType::scalar(ScalarKind::Float),
        })
    );
    let rg11 = ColorTargetState::from(TextureFormat::Rg11b10Ufloat);
    let rg11_float = NumericType::vector(VectorSize::Tri, ScalarKind::Float);
    assert_eq!(
        check_color_attachment_compatibility(
            &rg11,
            NumericType::vector(VectorSize::Bi, ScalarKind::Float)
        ),
        Err(ColorStateError::IncompatibleFormat {
            pipeline: rg11_float,
            shader: NumericType::vector(VectorSize::Bi, ScalarKind::Float),
        })
    );

    // A matrix shader output is never covered by a color format.
    let matrix = NumericType::new(NumericDimension::Matrix(VectorSize::Bi, VectorSize::Bi), ScalarKind::Float);
    assert_eq!(
        check_color_attachment_compatibility(&rgba, matrix),
        Err(ColorStateError::IncompatibleFormat {
            pipeline: rgba_float,
            shader: matrix,
        })
    );
}

#[test]
fn color_attachment_compatibility_checks_color_alpha_blend_factors() {
    let rgba = ColorTargetState {
        format: TextureFormat::Rgba8Unorm,
        blend: Some(BlendState::ALPHA_BLENDING),
        write_mask: ColorWrites::ALL,
    };
    // Alpha blending with a quad output is accepted.
    assert_eq!(
        check_color_attachment_compatibility(
            &rgba,
            NumericType::vector(VectorSize::Quad, ScalarKind::Float)
        ),
        Ok(())
    );
    // With a scalar target format and a scalar output, the color source
    // factor SrcAlpha is rejected (the pipeline type is compatible, so the
    // alpha blend rule is reached).
    assert_eq!(
        check_color_attachment_compatibility(
            &ColorTargetState {
                format: TextureFormat::R8Unorm,
                blend: Some(BlendState::ALPHA_BLENDING),
                write_mask: ColorWrites::ALL,
            },
            NumericType::scalar(ScalarKind::Float)
        ),
        Err(ColorStateError::InvalidAlphaBlend {
            which: "source",
            factor: BlendFactor::SrcAlpha,
        })
    );

    // Destination alpha factor is reported as "destination" on a scalar format.
    let dest_state = ColorTargetState {
        format: TextureFormat::R8Unorm,
        blend: Some(BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
            alpha: BlendComponent::REPLACE,
        }),
        write_mask: ColorWrites::ALL,
    };
    assert_eq!(
        check_color_attachment_compatibility(&dest_state, NumericType::scalar(ScalarKind::Float)),
        Err(ColorStateError::InvalidAlphaBlend {
            which: "destination",
            factor: BlendFactor::OneMinusSrcAlpha,
        })
    );

    // Source and destination alpha factors are checked src-first.
    let both_state = ColorTargetState {
        format: TextureFormat::R8Unorm,
        blend: Some(BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::SrcAlphaSaturated,
                dst_factor: BlendFactor::OneMinusSrc1Alpha,
                operation: BlendOperation::Add,
            },
            alpha: BlendComponent::REPLACE,
        }),
        write_mask: ColorWrites::ALL,
    };
    assert_eq!(
        check_color_attachment_compatibility(&both_state, NumericType::scalar(ScalarKind::Float)),
        Err(ColorStateError::InvalidAlphaBlend {
            which: "source",
            factor: BlendFactor::SrcAlphaSaturated,
        })
    );

    // Only the *color* blend component is inspected by upstream.
    let alpha_component_state = ColorTargetState {
        format: TextureFormat::R8Unorm,
        blend: Some(BlendState {
            color: BlendComponent::REPLACE,
            alpha: BlendComponent {
                src_factor: BlendFactor::SrcAlpha,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
        }),
        write_mask: ColorWrites::ALL,
    };
    assert_eq!(
        check_color_attachment_compatibility(
            &alpha_component_state,
            NumericType::scalar(ScalarKind::Float)
        ),
        Ok(())
    );

    // Source-alpha-free factors (including Src1, checked by the blend-factor
    // validation rather than here) do not trigger InvalidAlphaBlend.
    let second_source_state = ColorTargetState {
        format: TextureFormat::R8Unorm,
        blend: Some(BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::Src1,
                dst_factor: BlendFactor::Src1Alpha,
                operation: BlendOperation::Add,
            },
            alpha: BlendComponent::REPLACE,
        }),
        write_mask: ColorWrites::ALL,
    };
    // dst is Src1Alpha -> alpha factor error on "destination".
    assert_eq!(
        check_color_attachment_compatibility(
            &second_source_state,
            NumericType::scalar(ScalarKind::Float)
        ),
        Err(ColorStateError::InvalidAlphaBlend {
            which: "destination",
            factor: BlendFactor::Src1Alpha,
        })
    );
    let second_source_only = ColorTargetState {
        format: TextureFormat::R8Unorm,
        blend: Some(BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::Src1,
                dst_factor: BlendFactor::One,
                operation: BlendOperation::Add,
            },
            alpha: BlendComponent::REPLACE,
        }),
        write_mask: ColorWrites::ALL,
    };
    assert_eq!(
        check_color_attachment_compatibility(
            &second_source_only,
            NumericType::scalar(ScalarKind::Float)
        ),
        Ok(())
    );

    // The numeric-type check runs before the alpha blend check.
    let incompatible_with_alpha = ColorTargetState {
        format: TextureFormat::Rgba8Unorm,
        blend: Some(BlendState::ALPHA_BLENDING),
        write_mask: ColorWrites::ALL,
    };
    assert_eq!(
        check_color_attachment_compatibility(
            &incompatible_with_alpha,
            NumericType::vector(VectorSize::Tri, ScalarKind::Float)
        ),
        Err(ColorStateError::IncompatibleFormat {
            pipeline: NumericType::vector(VectorSize::Quad, ScalarKind::Float),
            shader: NumericType::vector(VectorSize::Tri, ScalarKind::Float),
        })
    );
}

#[test]
fn color_attachment_compatibility_totalizes_non_color_formats() {
    for format in [
        TextureFormat::Depth32Float,
        TextureFormat::Stencil8,
        TextureFormat::Depth24PlusStencil8,
        TextureFormat::NV12,
        TextureFormat::P010,
    ] {
        let state = ColorTargetState {
            format,
            blend: Some(BlendState::ALPHA_BLENDING),
            write_mask: ColorWrites::ALL,
        };
        assert_eq!(
            check_color_attachment_compatibility(
                &state,
                NumericType::vector(VectorSize::Quad, ScalarKind::Float)
            ),
            Err(ColorStateError::FormatNotColor(format)),
            "{format:?}"
        );
    }
}

// ===========================================================================
// Primitive state validation
// ===========================================================================

#[test]
fn every_topology_passes_default_primitive_state() {
    for topology in [
        PrimitiveTopology::PointList,
        PrimitiveTopology::LineList,
        PrimitiveTopology::LineStrip,
        PrimitiveTopology::TriangleList,
        PrimitiveTopology::TriangleStrip,
    ] {
        let primitive = PrimitiveState {
            topology,
            ..PrimitiveState::default()
        };
        assert_eq!(
            validate_primitive_state(&primitive, &ctx()),
            Ok(()),
            "{topology:?}"
        );
        assert_eq!(
            validate_primitive_state(&primitive, &ctx_no_capabilities()),
            Ok(()),
            "{topology:?} needs no capability"
        );
    }
}

#[test]
fn strip_index_format_is_allowed_only_for_strip_topologies() {
    for topology in [PrimitiveTopology::LineStrip, PrimitiveTopology::TriangleStrip] {
        for index_format in [IndexFormat::Uint16, IndexFormat::Uint32] {
            let primitive = PrimitiveState {
                topology,
                strip_index_format: Some(index_format),
                ..PrimitiveState::default()
            };
            assert_eq!(
                validate_primitive_state(&primitive, &ctx()),
                Ok(()),
                "{topology:?} + {index_format:?}"
            );
            assert_eq!(
                validate_primitive_state(&primitive, &ctx_no_capabilities()),
                Ok(()),
                "{topology:?} + {index_format:?} needs no capability"
            );
        }
    }

    for topology in [
        PrimitiveTopology::PointList,
        PrimitiveTopology::LineList,
        PrimitiveTopology::TriangleList,
    ] {
        for index_format in [IndexFormat::Uint16, IndexFormat::Uint32] {
            let primitive = PrimitiveState {
                topology,
                strip_index_format: Some(index_format),
                ..PrimitiveState::default()
            };
            assert_eq!(
                validate_primitive_state(&primitive, &ctx()),
                Err(PipelineValidationError::StripIndexFormatForNonStripTopology {
                    strip_index_format: Some(index_format),
                    topology,
                }),
                "{topology:?} + {index_format:?}"
            );
        }
    }
}

#[test]
fn unclipped_depth_requires_depth_clip_control() {
    let primitive = PrimitiveState {
        unclipped_depth: true,
        ..PrimitiveState::default()
    };
    assert_eq!(validate_primitive_state(&primitive, &ctx()), Ok(()));

    let mut context = ctx();
    context.capabilities.depth_clip_control = false;
    assert_eq!(
        validate_primitive_state(&primitive, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::DepthClipControl
        ))
    );

    // The boolean is the only gate: other capabilities enabled does not help.
    let mut context = ctx();
    context.capabilities.depth_clip_control = false;
    assert_eq!(
        validate_primitive_state(&primitive, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::DepthClipControl
        ))
    );

    let clipped = PrimitiveState::default();
    let mut context = ctx();
    context.capabilities.depth_clip_control = false;
    assert_eq!(validate_primitive_state(&clipped, &context), Ok(()));

    assert!(ctx_no_capabilities().capabilities.depth_clip_control == false);
}

#[test]
fn polygon_mode_line_requires_its_feature() {
    let primitive = PrimitiveState {
        polygon_mode: PolygonMode::Line,
        ..PrimitiveState::default()
    };
    assert_eq!(validate_primitive_state(&primitive, &ctx()), Ok(()));

    let mut context = ctx();
    context.capabilities.polygon_mode_line = false;
    assert_eq!(
        validate_primitive_state(&primitive, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::PolygonModeLine
        ))
    );

    // Disabling the *point* gate must not reject line mode.
    let mut context = ctx();
    context.capabilities.polygon_mode_point = false;
    assert_eq!(validate_primitive_state(&primitive, &context), Ok(()));

    // Fill mode passes with all capabilities disabled.
    assert_eq!(
        validate_primitive_state(&PrimitiveState::default(), &ctx_no_capabilities()),
        Ok(())
    );
}

#[test]
fn polygon_mode_point_requires_its_feature() {
    let primitive = PrimitiveState {
        polygon_mode: PolygonMode::Point,
        ..PrimitiveState::default()
    };
    assert_eq!(validate_primitive_state(&primitive, &ctx()), Ok(()));

    let mut context = ctx();
    context.capabilities.polygon_mode_point = false;
    assert_eq!(
        validate_primitive_state(&primitive, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::PolygonModePoint
        ))
    );

    // Disabling the *line* gate must not reject point mode.
    let mut context = ctx();
    context.capabilities.polygon_mode_line = false;
    assert_eq!(validate_primitive_state(&primitive, &context), Ok(()));
}

#[test]
fn conservative_rasterization_requires_its_feature_and_fill_mode() {
    let fill = PrimitiveState {
        conservative: true,
        ..PrimitiveState::default()
    };
    assert_eq!(validate_primitive_state(&fill, &ctx()), Ok(()));

    let mut context = ctx();
    context.capabilities.conservative_rasterization = false;
    assert_eq!(
        validate_primitive_state(&fill, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::ConservativeRasterization
        ))
    );

    // With the feature enabled, conservative is fine only with Fill.
    for polygon_mode in [PolygonMode::Line, PolygonMode::Point] {
        let primitive = PrimitiveState {
            conservative: true,
            polygon_mode,
            ..PrimitiveState::default()
        };
        assert_eq!(
            validate_primitive_state(&primitive, &ctx()),
            Err(PipelineValidationError::ConservativeRasterizationNonFillPolygonMode),
            "{polygon_mode:?}"
        );
    }

    // Non-conservative line/point polygons pass with the matching feature.
    for polygon_mode in [PolygonMode::Line, PolygonMode::Point] {
        let primitive = PrimitiveState {
            conservative: false,
            polygon_mode,
            ..PrimitiveState::default()
        };
        assert_eq!(validate_primitive_state(&primitive, &ctx()), Ok(()));
    }
}

#[test]
fn primitive_check_order_and_precedence() {
    // 1. strip_index_format is checked before every feature gate.
    let mut context = ctx_no_capabilities();
    context.capabilities.polygon_mode_line = false;
    let primitive = PrimitiveState {
        topology: PrimitiveTopology::PointList,
        strip_index_format: Some(IndexFormat::Uint16),
        unclipped_depth: true,
        polygon_mode: PolygonMode::Point,
        conservative: true,
        ..PrimitiveState::default()
    };
    assert_eq!(
        validate_primitive_state(&primitive, &context),
        Err(PipelineValidationError::StripIndexFormatForNonStripTopology {
            strip_index_format: Some(IndexFormat::Uint16),
            topology: PrimitiveTopology::PointList,
        })
    );

    // 2. unclipped_depth is checked before the polygon-mode gates.
    let primitive = PrimitiveState {
        unclipped_depth: true,
        polygon_mode: PolygonMode::Point,
        conservative: true,
        ..PrimitiveState::default()
    };
    assert_eq!(
        validate_primitive_state(&primitive, &ctx_no_capabilities()),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::DepthClipControl
        ))
    );

    // 3. line gate before the conservative non-fill rule.
    let primitive = PrimitiveState {
        polygon_mode: PolygonMode::Line,
        conservative: true,
        ..PrimitiveState::default()
    };
    let mut context = ctx();
    context.capabilities.polygon_mode_line = false;
    context.capabilities.conservative_rasterization = false;
    assert_eq!(
        validate_primitive_state(&primitive, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::PolygonModeLine
        ))
    );

    // 4. point gate before the conservative non-fill rule.
    let primitive = PrimitiveState {
        polygon_mode: PolygonMode::Point,
        conservative: true,
        ..PrimitiveState::default()
    };
    let mut context = ctx();
    context.capabilities.polygon_mode_point = false;
    context.capabilities.conservative_rasterization = false;
    assert_eq!(
        validate_primitive_state(&primitive, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::PolygonModePoint
        ))
    );

    // 5. conservative feature gate before the non-fill rule.
    let mut context = ctx();
    context.capabilities.conservative_rasterization = false;
    assert_eq!(
        validate_primitive_state(&primitive, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::ConservativeRasterization
        ))
    );
}

// ===========================================================================
// Multisample state
// ===========================================================================

#[test]
fn valid_pipeline_sample_counts() {
    for count in [1u32, 2, 4, 8, 16, 32] {
        let multisample = MultisampleState {
            count,
            ..MultisampleState::default()
        };
        assert_eq!(
            validate_multisample_state(&multisample),
            Ok(()),
            "count {count}"
        );
    }
}

#[test]
fn invalid_pipeline_sample_counts() {
    for count in [
        0u32,
        3,
        5,
        6,
        7,
        12,
        24,
        30,
        31,
        33,
        48,
        64,
        128,
        1024,
        1 << 31,
        u32::MAX,
    ] {
        let multisample = MultisampleState {
            count,
            ..MultisampleState::default()
        };
        assert_eq!(
            validate_multisample_state(&multisample),
            Err(PipelineValidationError::InvalidSampleCount(count)),
            "count {count}"
        );
    }
}

#[test]
fn multisample_mask_and_alpha_to_coverage_are_not_validated() {
    // The pinned upstream pipeline validation reads only `count`; the mask
    // and alpha-to-coverage flag are accepted unmodified.
    for mask in [0u64, 1, 0xAAAA_AAAA_AAAA_AAAA, u64::MAX] {
        for alpha_to_coverage_enabled in [false, true] {
            for count in [1u32, 4] {
                let multisample = MultisampleState {
                    count,
                    mask,
                    alpha_to_coverage_enabled,
                };
                assert_eq!(
                    validate_multisample_state(&multisample),
                    Ok(()),
                    "count {count}, mask {mask:#x}, alpha_to_coverage {alpha_to_coverage_enabled}"
                );
            }
        }
    }
    // An invalid count is still rejected regardless of mask/alpha state.
    assert_eq!(
        validate_multisample_state(&MultisampleState {
            count: 0,
            mask: u64::MAX,
            alpha_to_coverage_enabled: true,
        }),
        Err(PipelineValidationError::InvalidSampleCount(0))
    );
}

// ===========================================================================
// Color attachment count
// ===========================================================================

#[test]
fn color_attachment_count_boundaries() {
    assert_eq!(check_color_attachment_count(0, 8), Ok(()));
    assert_eq!(check_color_attachment_count(8, 8), Ok(()));
    assert_eq!(
        check_color_attachment_count(9, 8),
        Err(ColorAttachmentError::TooMany {
            given: 9,
            limit: 8,
        })
    );
    assert_eq!(check_color_attachment_count(0, 0), Ok(()));
    assert_eq!(
        check_color_attachment_count(1, 0),
        Err(ColorAttachmentError::TooMany {
            given: 1,
            limit: 0,
        })
    );
    assert_eq!(
        check_color_attachment_count(3, 2),
        Err(ColorAttachmentError::TooMany {
            given: 3,
            limit: 2,
        })
    );
}

#[test]
fn color_attachment_count_includes_none_slots_and_runs_first() {
    // `None` entries count toward `color_targets.len()`.
    let targets = vec![None, None, None];
    let mut context = ctx();
    context.limits.max_color_attachments = 2;
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(attachment_error(ColorAttachmentError::TooMany {
            given: 3,
            limit: 2,
        }))
    );

    // Default limit 8 with 9 slots, even if every slot is `None`.
    let targets: Vec<Option<ColorTargetState>> = vec![None; 9];
    assert_eq!(
        validate_color_targets(&targets, 1, &ctx()),
        Err(attachment_error(ColorAttachmentError::TooMany {
            given: 9,
            limit: 8,
        }))
    );

    // Count wins over an invalid write mask and over independent blending.
    let mut targets: Vec<Option<ColorTargetState>> = Vec::new();
    let mut index = 0;
    while index < 9 {
        targets.push(mask_target(TextureFormat::Rgba8Unorm, ColorWrites(0x10)));
        index += 1;
    }
    let mut context = ctx();
    context.capabilities.independent_blend = false;
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(attachment_error(ColorAttachmentError::TooMany {
            given: 9,
            limit: 8,
        }))
    );

    let mut desc = desc_with_targets(targets);
    desc.primitive.strip_index_format = Some(IndexFormat::Uint16);
    desc.primitive.topology = PrimitiveTopology::PointList;
    assert_eq!(
        validate_render_pipeline_state(&desc, &context),
        Err(attachment_error(ColorAttachmentError::TooMany {
            given: 9,
            limit: 8,
        }))
    );
}

#[test]
fn eight_color_attachment_slots_pass_the_default_limit() {
    // R8Unorm costs 1 byte per pixel, so eight targets total 8 bytes, well
    // under the 32-byte default. All target states are identical, so
    // independent blending is not required.
    let mut targets: Vec<Option<ColorTargetState>> = Vec::new();
    let mut index = 0;
    while index < 8 {
        targets.push(target(TextureFormat::R8Unorm));
        index += 1;
    }
    let mut context = ctx();
    context.capabilities.independent_blend = false;
    assert_eq!(
        validate_render_pipeline_state(&desc_with_targets(targets), &context),
        Ok(())
    );
}

// ===========================================================================
// Independent blend
// ===========================================================================

#[test]
fn independent_blend_is_not_required_for_identical_or_single_targets() {
    let mut context = ctx();
    context.capabilities.independent_blend = false;

    assert_eq!(validate_independent_blend(&[], &context), Ok(()));
    assert_eq!(
        validate_independent_blend(&[None, None], &context),
        Ok(())
    );
    assert_eq!(
        validate_independent_blend(&[target(TextureFormat::Rgba8Unorm)], &context),
        Ok(())
    );
    assert_eq!(
        validate_independent_blend(
            &[
                target(TextureFormat::Rgba8Unorm),
                target(TextureFormat::Rgba8Unorm),
            ],
            &context
        ),
        Ok(())
    );
    // `None` slots are ignored; the same state on non-adjacent slots passes.
    assert_eq!(
        validate_independent_blend(
            &[
                target(TextureFormat::Rgba8Unorm),
                None,
                target(TextureFormat::Rgba8Unorm),
            ],
            &context
        ),
        Ok(())
    );
    // Same write mask and blend; only the format differs.
    assert_eq!(
        validate_independent_blend(
            &[
                target(TextureFormat::Rgba8Unorm),
                target(TextureFormat::Bgra8Unorm),
            ],
            &context
        ),
        Ok(())
    );
    // Same non-default write mask and same blend state.
    let same = [
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites::RED),
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites::RED),
    ];
    assert_eq!(validate_independent_blend(&same, &context), Ok(()));
    let same_blend = [
        blend_target(TextureFormat::Rgba8Unorm, BlendState::ALPHA_BLENDING),
        blend_target(TextureFormat::Rgba8Unorm, BlendState::ALPHA_BLENDING),
    ];
    assert_eq!(validate_independent_blend(&same_blend, &context), Ok(()));
}

#[test]
fn independent_blend_is_required_when_write_masks_differ() {
    let targets = [
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites::ALL),
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites::RED),
    ];
    let mut context = ctx();
    context.capabilities.independent_blend = false;
    assert_eq!(
        validate_independent_blend(&targets, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::IndependentBlend
        ))
    );

    let mut context = ctx();
    context.capabilities.independent_blend = true;
    assert_eq!(validate_independent_blend(&targets, &context), Ok(()));

    // None slots do not hide a difference and do not become the reference.
    let with_none = [
        None,
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites::ALL),
        None,
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites::GREEN),
    ];
    let mut context = ctx();
    context.capabilities.independent_blend = false;
    assert_eq!(
        validate_independent_blend(&with_none, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::IndependentBlend
        ))
    );
}

#[test]
fn independent_blend_is_required_when_blend_states_differ() {
    let mut context = ctx();
    context.capabilities.independent_blend = false;

    // None vs Some(REPLACE) always differs, even though REPLACE is the
    // no-blending state.
    let none_vs_replace = [
        target(TextureFormat::Rgba8Unorm),
        blend_target(TextureFormat::Rgba8Unorm, BlendState::REPLACE),
    ];
    assert_eq!(
        validate_independent_blend(&none_vs_replace, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::IndependentBlend
        ))
    );

    // Two different Some blends.
    let alpha_vs_premultiplied = [
        blend_target(TextureFormat::Rgba8Unorm, BlendState::ALPHA_BLENDING),
        blend_target(
            TextureFormat::Rgba8Unorm,
            BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        ),
    ];
    assert_eq!(
        validate_independent_blend(&alpha_vs_premultiplied, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::IndependentBlend
        ))
    );

    // A difference only in the alpha blend component still counts.
    let only_alpha_differs = [
        blend_target(TextureFormat::Rgba8Unorm, BlendState::REPLACE),
        blend_target(
            TextureFormat::Rgba8Unorm,
            BlendState {
                color: BlendComponent::REPLACE,
                alpha: BlendComponent::OVER,
            },
        ),
    ];
    assert_eq!(
        validate_independent_blend(&only_alpha_differs, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::IndependentBlend
        ))
    );

    let mut context = ctx();
    context.capabilities.independent_blend = true;
    assert_eq!(
        validate_independent_blend(&only_alpha_differs, &context),
        Ok(())
    );
}

#[test]
fn independent_blend_precedes_primitive_and_color_state_checks() {
    // Differing targets + invalid strip index format: independent blend is
    // checked first (upstream order).
    let mut desc = desc_with_targets(vec![
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites::ALL),
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites::RED),
    ]);
    desc.primitive.strip_index_format = Some(IndexFormat::Uint16);
    desc.primitive.topology = PrimitiveTopology::PointList;
    let mut context = ctx();
    context.capabilities.independent_blend = false;
    assert_eq!(
        validate_render_pipeline_state(&desc, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::IndependentBlend
        ))
    );

    // Differing targets + an invalid write mask: independent blend wins.
    let desc = desc_with_targets(vec![
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites(0x10)),
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites(0x20)),
    ]);
    let mut context = ctx();
    context.capabilities.independent_blend = false;
    assert_eq!(
        validate_render_pipeline_state(&desc, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::IndependentBlend
        ))
    );

    // Equal unknown write masks do not trigger independent blending; the
    // write-mask error itself is then reported.
    let desc = desc_with_targets(vec![
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites(0x10)),
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites(0x10)),
    ]);
    let mut context = ctx();
    context.capabilities.independent_blend = false;
    assert_eq!(
        validate_render_pipeline_state(&desc, &context),
        Err(color_error(
            0,
            ColorStateError::InvalidWriteMask(ColorWrites(0x10))
        ))
    );
}

// ===========================================================================
// Color target state checks
// ===========================================================================

fn color_blend(
    src_factor: BlendFactor,
    dst_factor: BlendFactor,
    operation: BlendOperation,
) -> BlendState {
    BlendState {
        color: BlendComponent {
            src_factor,
            dst_factor,
            operation,
        },
        alpha: BlendComponent::REPLACE,
    }
}

fn alpha_blend(
    src_factor: BlendFactor,
    dst_factor: BlendFactor,
    operation: BlendOperation,
) -> BlendState {
    BlendState {
        color: BlendComponent::REPLACE,
        alpha: BlendComponent {
            src_factor,
            dst_factor,
            operation,
        },
    }
}

#[test]
fn valid_color_target_states() {
    let context = ctx();
    assert_eq!(validate_color_targets(&[], 1, &context), Ok(()));
    assert_eq!(validate_color_targets(&[None], 1, &context), Ok(()));
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::Rgba8Unorm)], 1, &context),
        Ok(())
    );
    // No blending is required for a renderable format, even if it is not
    // blendable (R32Float is renderable but not blendable in the baseline).
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::R32Float)], 1, &context),
        Ok(())
    );
    // Blending on a blendable format passes; write-mask validity is checked.
    let blended = Some(ColorTargetState {
        format: TextureFormat::Rgba8Unorm,
        blend: Some(BlendState::ALPHA_BLENDING),
        write_mask: ColorWrites::ALL,
    });
    assert_eq!(
        validate_color_targets(&[blended], 1, &context),
        Ok(())
    );
    let partial = Some(ColorTargetState {
        format: TextureFormat::Rgba8Unorm,
        blend: Some(BlendState::ADDITIVE),
        write_mask: ColorWrites::RED.union(ColorWrites::ALPHA),
    });
    assert_eq!(validate_color_targets(&[partial], 1, &context), Ok(()));
    // A target with NONE write mask is still valid; the shader-output stage
    // (which would ignore it) is outside this slice.
    assert_eq!(
        validate_color_targets(
            &[mask_target(TextureFormat::Rgba8Unorm, ColorWrites::NONE)],
            1,
            &context
        ),
        Ok(())
    );
    // The default write mask is ALL.
    let default_target = ColorTargetState::from(TextureFormat::Rgba8Unorm);
    assert_eq!(default_target.blend, None);
    assert_eq!(default_target.write_mask, ColorWrites::ALL);
    // None slots between valid targets are skipped.
    assert_eq!(
        validate_color_targets(
            &[
                target(TextureFormat::Rgba8Unorm),
                None,
                target(TextureFormat::Bgra8Unorm),
            ],
            1,
            &context
        ),
        Ok(())
    );
}

#[test]
fn invalid_write_masks_are_reported_with_the_target_index() {
    let context = ctx();
    for mask in [
        ColorWrites(1 << 4),
        ColorWrites(1 << 31),
        ColorWrites(0xFFFF_FFFF),
        ColorWrites::ALL.union(ColorWrites(1 << 8)),
    ] {
        let targets = [mask_target(TextureFormat::Rgba8Unorm, mask)];
        assert_eq!(
            validate_color_targets(&targets, 1, &context),
            Err(color_error(0, ColorStateError::InvalidWriteMask(mask))),
            "mask {:#x}",
            mask.bits()
        );
    }
    // Target indices count None slots.
    let targets = [
        None,
        target(TextureFormat::Rgba8Unorm),
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites(0x10)),
    ];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(color_error(
            2,
            ColorStateError::InvalidWriteMask(ColorWrites(0x10))
        ))
    );
    // A mask with only known bits is not rejected.
    for mask in [
        ColorWrites::NONE,
        ColorWrites::RED,
        ColorWrites::GREEN,
        ColorWrites::BLUE,
        ColorWrites::ALPHA,
        ColorWrites::COLOR,
        ColorWrites::ALL,
    ] {
        let targets = [mask_target(TextureFormat::Rgba8Unorm, mask)];
        assert_eq!(
            validate_color_targets(&targets, 1, &context),
            Ok(()),
            "mask {:#x}",
            mask.bits()
        );
    }
}

#[test]
fn invalid_write_mask_precedes_format_and_sample_count_checks() {
    let context = ctx();
    // Missing required feature (R64Uint) would fire next, but write mask is
    // checked before describe_format_features.
    let targets = [mask_target(TextureFormat::R64Uint, ColorWrites(0x10))];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(color_error(
            0,
            ColorStateError::InvalidWriteMask(ColorWrites(0x10))
        ))
    );
    // Non-renderable format would fire next.
    let targets = [mask_target(TextureFormat::Rgba8Snorm, ColorWrites(0x10))];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(color_error(
            0,
            ColorStateError::InvalidWriteMask(ColorWrites(0x10))
        ))
    );
    // Sample count (2 is unsupported by Rgba8Unorm in the baseline) would
    // fire next.
    let targets = [mask_target(TextureFormat::Rgba8Unorm, ColorWrites(0x10))];
    assert_eq!(
        validate_color_targets(&targets, 2, &context),
        Err(color_error(
            0,
            ColorStateError::InvalidWriteMask(ColorWrites(0x10))
        ))
    );
}

#[test]
fn color_targets_check_required_format_features_before_renderability() {
    let context = ctx();
    let cases = [
        (
            TextureFormat::R64Uint,
            Features::TEXTURE_INT64_ATOMIC,
        ),
        (
            TextureFormat::Bc1RgbaUnorm,
            Features::TEXTURE_COMPRESSION_BC,
        ),
        (
            TextureFormat::Etc2Rgb8Unorm,
            Features::TEXTURE_COMPRESSION_ETC2,
        ),
        (
            TextureFormat::R16Unorm,
            Features::TEXTURE_FORMAT_16BIT_NORM,
        ),
        (
            TextureFormat::Rgba16Unorm,
            Features::TEXTURE_FORMAT_16BIT_NORM,
        ),
        (
            TextureFormat::Astc {
                block: AstcBlock::B4x4,
                channel: AstcChannel::Hdr,
            },
            Features::TEXTURE_COMPRESSION_ASTC_HDR,
        ),
    ];
    for (format, required) in cases {
        assert_eq!(
            validate_color_targets(&[target(format)], 1, &context),
            Err(PipelineValidationError::MissingFeatures(required)),
            "{format:?}"
        );
    }

    // Required features are checked before the format table is consulted.
    let mut context = ctx();
    context.format_features.clear();
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::R64Uint)], 1, &context),
        Err(PipelineValidationError::MissingFeatures(
            Features::TEXTURE_INT64_ATOMIC
        ))
    );

    // Enabling the feature reveals the next check (baseline stats).
    let mut context = ctx();
    context.features = Features::TEXTURE_INT64_ATOMIC;
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::R64Uint)], 1, &context),
        Err(color_error(
            0,
            ColorStateError::FormatNotRenderable(TextureFormat::R64Uint)
        ))
    );
    let mut context = ctx();
    context.features = Features::TEXTURE_COMPRESSION_BC;
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::Bc1RgbaUnorm)], 1, &context),
        Err(color_error(
            0,
            ColorStateError::FormatNotRenderable(TextureFormat::Bc1RgbaUnorm)
        ))
    );
}

#[test]
fn missing_required_features_win_over_later_color_errors() {
    // Missing features are checked before renderability, blendability, color
    // aspect, sample count and blend factors (they come from
    // describe_format_features, before the per-target `'error` block).
    let context = ctx();
    let targets = [mask_target(
        TextureFormat::R64Uint,
        ColorWrites(0x10),
    )];
    // ... but the write mask is checked before describe_format_features.
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(color_error(
            0,
            ColorStateError::InvalidWriteMask(ColorWrites(0x10))
        ))
    );

    let targets = [blend_target(
        TextureFormat::Bc1RgbaUnorm,
        BlendState::ALPHA_BLENDING,
    )];
    assert_eq!(
        validate_color_targets(&targets, 2, &context),
        Err(PipelineValidationError::MissingFeatures(
            Features::TEXTURE_COMPRESSION_BC
        ))
    );
}

#[test]
fn format_not_renderable_is_reported_before_other_format_checks() {
    // Rgba8Snorm: storage usage only, no RENDER_ATTACHMENT.
    for format in [
        TextureFormat::Rgba8Snorm,
        TextureFormat::R8Snorm,
        TextureFormat::R16Unorm,
        TextureFormat::Rgb9e5Ufloat,
        TextureFormat::P010,
        TextureFormat::Rg11b10Ufloat,
    ] {
        let mut context = ctx();
        // R16Unorm requires a feature; enable it so renderability is reached.
        if format == TextureFormat::R16Unorm {
            context.features = Features::TEXTURE_FORMAT_16BIT_NORM;
        }
        // P010 requires a feature; enable it so renderability is reached.
        if format == TextureFormat::P010 {
            context.features = Features::TEXTURE_FORMAT_P010;
        }
        assert_eq!(
            validate_color_targets(&[target(format)], 1, &context),
            Err(color_error(
                0,
                ColorStateError::FormatNotRenderable(format)
            )),
            "{format:?}"
        );
    }
    // A format absent from the supplied table behaves as having no usages.
    assert_eq!(
        validate_color_targets(
            &[target(TextureFormat::Rgba8Unorm)],
            1,
            &ctx_without_format(TextureFormat::Rgba8Unorm)
        ),
        Err(color_error(
            0,
            ColorStateError::FormatNotRenderable(TextureFormat::Rgba8Unorm)
        ))
    );
    let mut context = ctx();
    context.format_features.clear();
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::Rgba8Unorm)], 1, &context),
        Err(color_error(
            0,
            ColorStateError::FormatNotRenderable(TextureFormat::Rgba8Unorm)
        ))
    );
    // Renderability is checked before blendability: adding a blend state to
    // a non-renderable, non-blendable format still reports renderability.
    assert_eq!(
        validate_color_targets(
            &[blend_target(
                TextureFormat::Rgba8Snorm,
                BlendState::ALPHA_BLENDING
            )],
            1,
            &context
        ),
        Err(color_error(
            0,
            ColorStateError::FormatNotRenderable(TextureFormat::Rgba8Snorm)
        ))
    );
    // Renderability is checked before sample count.
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::Rgba8Snorm)], 2, &ctx()),
        Err(color_error(
            0,
            ColorStateError::FormatNotRenderable(TextureFormat::Rgba8Snorm)
        ))
    );
}

#[test]
fn format_not_blendable_when_blending_lacks_the_flag() {
    assert_eq!(
        validate_color_targets(
            &[blend_target(TextureFormat::R32Float, BlendState::REPLACE)],
            1,
            &ctx()
        ),
        Err(color_error(
            0,
            ColorStateError::FormatNotBlendable(TextureFormat::R32Float)
        ))
    );
    assert_eq!(
        validate_color_targets(
            &[blend_target(TextureFormat::Rgba8Uint, BlendState::REPLACE)],
            1,
            &ctx()
        ),
        Err(color_error(
            0,
            ColorStateError::FormatNotBlendable(TextureFormat::Rgba8Uint)
        ))
    );
    assert_eq!(
        validate_color_targets(
            &[blend_target(TextureFormat::Rgba32Float, BlendState::REPLACE)],
            1,
            &ctx()
        ),
        Err(color_error(
            0,
            ColorStateError::FormatNotBlendable(TextureFormat::Rgba32Float)
        ))
    );
    // No blend: the same non-blendable formats are fine.
    for format in [
        TextureFormat::R32Float,
        TextureFormat::Rgba8Uint,
        TextureFormat::Rgba32Float,
    ] {
        assert_eq!(
            validate_color_targets(&[target(format)], 1, &ctx()),
            Ok(()),
            "{format:?}"
        );
    }
    // Clearing BLENDABLE from a normally blendable format rejects blending.
    let flags = TextureFormatFeatureFlags(
        permissive_flags().bits() & !TextureFormatFeatureFlags::BLENDABLE.bits(),
    );
    let context = ctx_with_format_features(
        TextureFormat::Rgba8Unorm,
        render_attachment(),
        flags,
    );
    assert_eq!(
        validate_color_targets(
            &[blend_target(TextureFormat::Rgba8Unorm, BlendState::REPLACE)],
            1,
            &context
        ),
        Err(color_error(
            0,
            ColorStateError::FormatNotBlendable(TextureFormat::Rgba8Unorm)
        ))
    );
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::Rgba8Unorm)], 1, &context),
        Ok(())
    );
    // Adding BLENDABLE to R32Float permits blending.
    let context = ctx_with_format_features(
        TextureFormat::R32Float,
        render_attachment(),
        permissive_flags(),
    );
    assert_eq!(
        validate_color_targets(
            &[blend_target(
                TextureFormat::R32Float,
                BlendState::ALPHA_BLENDING
            )],
            1,
            &context
        ),
        Ok(())
    );
    // Blendability is checked before sample count.
    assert_eq!(
        validate_color_targets(
            &[blend_target(TextureFormat::R32Float, BlendState::REPLACE)],
            2,
            &ctx()
        ),
        Err(color_error(
            0,
            ColorStateError::FormatNotBlendable(TextureFormat::R32Float)
        ))
    );
}

#[test]
fn formats_without_a_color_aspect_are_rejected_after_renderability() {
    // All of these are RENDER_ATTACHMENT-capable in the baseline.
    for format in [
        TextureFormat::Depth32Float,
        TextureFormat::Depth24Plus,
        TextureFormat::Depth24PlusStencil8,
        TextureFormat::Stencil8,
    ] {
        assert_eq!(
            validate_color_targets(&[target(format)], 1, &ctx()),
            Err(color_error(0, ColorStateError::FormatNotColor(format))),
            "{format:?}"
        );
    }
    // NV12 is renderable but requires TEXTURE_FORMAT_NV12.
    let mut context = ctx();
    context.features = Features::TEXTURE_FORMAT_NV12;
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::NV12)], 1, &context),
        Err(color_error(
            0,
            ColorStateError::FormatNotColor(TextureFormat::NV12)
        ))
    );
    // P010 has no render attachment usage, so renderability fires first
    // (after its required feature is enabled).
    let mut context = ctx();
    context.features = Features::TEXTURE_FORMAT_P010;
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::P010)], 1, &context),
        Err(color_error(
            0,
            ColorStateError::FormatNotRenderable(TextureFormat::P010)
        ))
    );
    // Depth formats lack BLENDABLE in the baseline, so a blend state is
    // reported as not blendable before the color-aspect check.
    assert_eq!(
        validate_color_targets(
            &[blend_target(
                TextureFormat::Depth32Float,
                BlendState::REPLACE
            )],
            1,
            &ctx()
        ),
        Err(color_error(
            0,
            ColorStateError::FormatNotBlendable(TextureFormat::Depth32Float)
        ))
    );
    // With BLENDABLE supplied, the color-aspect check is reached.
    let context = ctx_with_format_features(
        TextureFormat::Depth32Float,
        render_attachment(),
        permissive_flags(),
    );
    assert_eq!(
        validate_color_targets(
            &[blend_target(
                TextureFormat::Depth32Float,
                BlendState::REPLACE
            )],
            1,
            &context
        ),
        Err(color_error(
            0,
            ColorStateError::FormatNotColor(TextureFormat::Depth32Float)
        ))
    );
    // Aspect check precedes the sample-count check.
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::Stencil8)], 2, &ctx()),
        Err(color_error(
            0,
            ColorStateError::FormatNotColor(TextureFormat::Stencil8)
        ))
    );
}

#[test]
fn color_target_sample_count_uses_supplied_format_flags() {
    let context = ctx();
    // Rgba8Unorm baseline supports 1 and 4 samples only.
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::Rgba8Unorm)], 1, &context),
        Ok(())
    );
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::Rgba8Unorm)], 4, &context),
        Ok(())
    );
    for count in [2u32, 3, 8, 16, 32, 33] {
        assert_eq!(
            validate_color_targets(&[target(TextureFormat::Rgba8Unorm)], count, &context),
            Err(color_error(
                0,
                sample_count_error(count, TextureFormat::Rgba8Unorm, &[1, 4])
            )),
            "count {count}"
        );
    }
    // count == 0 skips the per-target check (count > 1 is false); the
    // pipeline-wide invalid-count check is a separate, later stage.
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::Rgba8Unorm)], 0, &context),
        Ok(())
    );

    // Rgba32Float has no multisample flags in the baseline at all.
    for count in [2u32, 4, 8] {
        assert_eq!(
            validate_color_targets(&[target(TextureFormat::Rgba32Float)], count, &context),
            Err(color_error(
                0,
                sample_count_error(count, TextureFormat::Rgba32Float, &[1])
            )),
            "count {count}"
        );
    }
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::Rgba32Float)], 1, &context),
        Ok(())
    );

    // Supplying all sample-count flags makes 2/4/8/16 pass; 32 is never
    // supported by format flags (only 1/2/4/8/16 can be represented).
    let context = ctx_with_format_features(
        TextureFormat::Rgba8Unorm,
        render_attachment(),
        permissive_flags(),
    );
    for count in [1u32, 2, 4, 8, 16] {
        assert_eq!(
            validate_color_targets(&[target(TextureFormat::Rgba8Unorm)], count, &context),
            Ok(()),
            "count {count}"
        );
    }
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::Rgba8Unorm)], 32, &context),
        Err(color_error(
            0,
            sample_count_error(32, TextureFormat::Rgba8Unorm, &[1, 2, 4, 8, 16])
        ))
    );
}

#[test]
fn color_target_sample_count_reports_the_offending_target_index() {
    let mut context = ctx();
    set_format_features(
        &mut context,
        TextureFormat::Rgba8Unorm,
        render_attachment(),
        permissive_flags(),
    );
    // Target 0 supports count 2 via the permissive flags; R32Float in the
    // baseline supports only 1 and 4.
    let targets = [
        target(TextureFormat::Rgba8Unorm),
        target(TextureFormat::R32Float),
    ];
    assert_eq!(
        validate_color_targets(&targets, 2, &context),
        Err(color_error(
            1,
            sample_count_error(2, TextureFormat::R32Float, &[1, 4])
        ))
    );
    // None slots still count toward the target index.
    let targets = [
        None,
        target(TextureFormat::R32Float),
    ];
    assert_eq!(
        validate_color_targets(&targets, 2, &context),
        Err(color_error(
            1,
            sample_count_error(2, TextureFormat::R32Float, &[1, 4])
        ))
    );
}

#[test]
fn color_target_sample_count_precedes_blend_factor_validation() {
    // count 2 is unsupported by baseline Rgba8Unorm. A second-blend-source
    // factor without the dual-source capability would error in the blend
    // block, but sample count is checked earlier.
    let mut context = ctx();
    context.capabilities.dual_source_blending = false;
    let targets = [blend_target(
        TextureFormat::Rgba8Unorm,
        color_blend(BlendFactor::Src1, BlendFactor::One, BlendOperation::Add),
    )];
    assert_eq!(
        validate_color_targets(&targets, 2, &context),
        Err(color_error(
            0,
            sample_count_error(2, TextureFormat::Rgba8Unorm, &[1, 4])
        ))
    );
}

#[test]
fn earlier_color_target_index_wins_over_later_targets() {
    let context = ctx();
    // Target 0: non-renderable; target 1: invalid write mask.
    let targets = [
        target(TextureFormat::Rgba8Snorm),
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites(0x10)),
    ];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(color_error(
            0,
            ColorStateError::FormatNotRenderable(TextureFormat::Rgba8Snorm)
        ))
    );
    // Target 0: invalid write mask; target 1: missing features.
    let targets = [
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites(0x10)),
        target(TextureFormat::Bc1RgbaUnorm),
    ];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(color_error(
            0,
            ColorStateError::InvalidWriteMask(ColorWrites(0x10))
        ))
    );
    // Target 0: missing features; target 1: invalid write mask. Missing
    // features is a top-level error at the first target, so it wins.
    let targets = [
        target(TextureFormat::Bc1RgbaUnorm),
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites(0x10)),
    ];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(PipelineValidationError::MissingFeatures(
            Features::TEXTURE_COMPRESSION_BC
        ))
    );
}

// ===========================================================================
// Blend factor validation
// ===========================================================================

#[test]
fn dual_source_blend_factors_are_accepted_on_target_zero() {
    let context = ctx();
    for factor in [
        BlendFactor::Src1,
        BlendFactor::OneMinusSrc1,
        BlendFactor::Src1Alpha,
        BlendFactor::OneMinusSrc1Alpha,
    ] {
        // As color source factor.
        assert_eq!(
            validate_color_targets(
                &[blend_target(
                    TextureFormat::Rgba8Unorm,
                    color_blend(factor, BlendFactor::One, BlendOperation::Add)
                )],
                1,
                &context
            ),
            Ok(()),
            "color src {factor:?}"
        );
        // As color destination factor.
        assert_eq!(
            validate_color_targets(
                &[blend_target(
                    TextureFormat::Rgba8Unorm,
                    color_blend(BlendFactor::One, factor, BlendOperation::Add)
                )],
                1,
                &context
            ),
            Ok(()),
            "color dst {factor:?}"
        );
        // As alpha source factor.
        assert_eq!(
            validate_color_targets(
                &[blend_target(
                    TextureFormat::Rgba8Unorm,
                    alpha_blend(factor, BlendFactor::One, BlendOperation::Add)
                )],
                1,
                &context
            ),
            Ok(()),
            "alpha src {factor:?}"
        );
        // As alpha destination factor.
        assert_eq!(
            validate_color_targets(
                &[blend_target(
                    TextureFormat::Rgba8Unorm,
                    alpha_blend(BlendFactor::One, factor, BlendOperation::Add)
                )],
                1,
                &context
            ),
            Ok(()),
            "alpha dst {factor:?}"
        );
    }
}

#[test]
fn dual_source_blend_factors_require_the_dual_source_capability() {
    let mut context = ctx();
    context.capabilities.dual_source_blending = false;
    for factor in [
        BlendFactor::Src1,
        BlendFactor::OneMinusSrc1,
        BlendFactor::Src1Alpha,
        BlendFactor::OneMinusSrc1Alpha,
    ] {
        assert_eq!(
            validate_color_targets(
                &[blend_target(
                    TextureFormat::Rgba8Unorm,
                    color_blend(factor, BlendFactor::One, BlendOperation::Add)
                )],
                1,
                &context
            ),
            Err(PipelineValidationError::MissingCapability(
                PipelineCapability::DualSourceBlending
            )),
            "color src {factor:?}"
        );
        assert_eq!(
            validate_color_targets(
                &[blend_target(
                    TextureFormat::Rgba8Unorm,
                    alpha_blend(BlendFactor::One, factor, BlendOperation::Add)
                )],
                1,
                &context
            ),
            Err(PipelineValidationError::MissingCapability(
                PipelineCapability::DualSourceBlending
            )),
            "alpha dst {factor:?}"
        );
    }
}

#[test]
fn dual_source_blending_is_rejected_on_later_targets() {
    let context = ctx();
    // Target 1 uses Src1 while target 0 does not.
    let targets = [
        target(TextureFormat::Rgba8Unorm),
        blend_target(
            TextureFormat::Rgba8Unorm,
            color_blend(BlendFactor::Src1, BlendFactor::One, BlendOperation::Add),
        ),
    ];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(color_error(
            1,
            ColorStateError::BlendFactorOnUnsupportedTarget {
                factor: BlendFactor::Src1,
                target: 1,
            }
        ))
    );
    // The target index includes None slots, so index 1 is not index 0.
    let targets = [
        None,
        blend_target(
            TextureFormat::Rgba8Unorm,
            color_blend(
                BlendFactor::OneMinusSrc1Alpha,
                BlendFactor::One,
                BlendOperation::Add,
            ),
        ),
    ];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(color_error(
            1,
            ColorStateError::BlendFactorOnUnsupportedTarget {
                factor: BlendFactor::OneMinusSrc1Alpha,
                target: 1,
            }
        ))
    );
    // None target 0 does not make the first actual target "target 0".
    let targets = [
        None,
        target(TextureFormat::Rgba8Unorm),
        blend_target(
            TextureFormat::Rgba8Unorm,
            alpha_blend(BlendFactor::Src1, BlendFactor::One, BlendOperation::Add),
        ),
    ];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(color_error(
            2,
            ColorStateError::BlendFactorOnUnsupportedTarget {
                factor: BlendFactor::Src1,
                target: 2,
            }
        ))
    );
    // The capability check precedes the target-index check.
    let mut context = ctx();
    context.capabilities.dual_source_blending = false;
    assert_eq!(
        validate_color_targets(
            &[
                target(TextureFormat::Rgba8Unorm),
                blend_target(
                    TextureFormat::Rgba8Unorm,
                    color_blend(BlendFactor::Src1, BlendFactor::One, BlendOperation::Add)
                ),
            ],
            1,
            &context
        ),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::DualSourceBlending
        ))
    );
}

#[test]
fn dual_source_blending_allows_only_one_color_target_slot() {
    let context = ctx();
    let dual = color_blend(BlendFactor::Src1, BlendFactor::One, BlendOperation::Add);
    // Single target slot: okay.
    assert_eq!(
        validate_color_targets(
            &[blend_target(TextureFormat::Rgba8Unorm, dual)],
            1,
            &context
        ),
        Ok(())
    );
    // Any second slot (even None) triggers the count check after the loop.
    let targets = [blend_target(TextureFormat::Rgba8Unorm, dual), None];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(
            PipelineValidationError::DualSourceBlendingWithMultipleColorTargets {
                count: 2,
            }
        )
    );
    let targets = [
        blend_target(TextureFormat::Rgba8Unorm, dual),
        None,
        None,
    ];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(
            PipelineValidationError::DualSourceBlendingWithMultipleColorTargets {
                count: 3,
            }
        )
    );
    // A second real target triggers the same error (it does not itself use
    // a second-source factor).
    let targets = [
        blend_target(TextureFormat::Rgba8Unorm, dual),
        target(TextureFormat::Rgba8Unorm),
    ];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(
            PipelineValidationError::DualSourceBlendingWithMultipleColorTargets {
                count: 2,
            }
        )
    );
    // When both targets use Src1, the per-target "unsupported target" error
    // on target 1 fires during the loop, before the multi-target check.
    let targets = [
        blend_target(TextureFormat::Rgba8Unorm, dual),
        blend_target(TextureFormat::Rgba8Unorm, dual),
    ];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(color_error(
            1,
            ColorStateError::BlendFactorOnUnsupportedTarget {
                factor: BlendFactor::Src1,
                target: 1,
            }
        ))
    );
    // Dual source in the alpha component counts as dual source too.
    let alpha_dual = alpha_blend(BlendFactor::Src1, BlendFactor::One, BlendOperation::Add);
    let targets = [blend_target(TextureFormat::Rgba8Unorm, alpha_dual), None];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(
            PipelineValidationError::DualSourceBlendingWithMultipleColorTargets {
                count: 2,
            }
        )
    );
}

#[test]
fn min_max_blend_operations_require_factor_one() {
    let context = ctx();
    for operation in [BlendOperation::Min, BlendOperation::Max] {
        // Non-One source factor.
        assert_eq!(
            validate_color_targets(
                &[blend_target(
                    TextureFormat::Rgba8Unorm,
                    color_blend(BlendFactor::Src, BlendFactor::One, operation)
                )],
                1,
                &context
            ),
            Err(color_error(
                0,
                ColorStateError::InvalidMinMaxBlendFactor {
                    factor: BlendFactor::Src,
                    target: 0,
                }
            )),
            "color src {operation:?}"
        );
        // Non-One destination factor.
        assert_eq!(
            validate_color_targets(
                &[blend_target(
                    TextureFormat::Rgba8Unorm,
                    color_blend(BlendFactor::One, BlendFactor::Zero, operation)
                )],
                1,
                &context
            ),
            Err(color_error(
                0,
                ColorStateError::InvalidMinMaxBlendFactor {
                    factor: BlendFactor::Zero,
                    target: 0,
                }
            )),
            "color dst {operation:?}"
        );
        // Both One: valid.
        assert_eq!(
            validate_color_targets(
                &[blend_target(
                    TextureFormat::Rgba8Unorm,
                    color_blend(BlendFactor::One, BlendFactor::One, operation)
                )],
                1,
                &context
            ),
            Ok(()),
            "color both One {operation:?}"
        );
        // The alpha component is checked the same way.
        assert_eq!(
            validate_color_targets(
                &[blend_target(
                    TextureFormat::Rgba8Unorm,
                    alpha_blend(BlendFactor::One, BlendFactor::Zero, operation)
                )],
                1,
                &context
            ),
            Err(color_error(
                0,
                ColorStateError::InvalidMinMaxBlendFactor {
                    factor: BlendFactor::Zero,
                    target: 0,
                }
            )),
            "alpha dst {operation:?}"
        );
        assert_eq!(
            validate_color_targets(
                &[blend_target(
                    TextureFormat::Rgba8Unorm,
                    alpha_blend(BlendFactor::One, BlendFactor::One, operation)
                )],
                1,
                &context
            ),
            Ok(()),
            "alpha both One {operation:?}"
        );
    }
    // Other blend operations accept arbitrary factors.
    for operation in [
        BlendOperation::Add,
        BlendOperation::Subtract,
        BlendOperation::ReverseSubtract,
    ] {
        for factor in ALL_BLEND_FACTORS {
            if factor.uses_second_blend_source() {
                // Dual-source factors have their own gate; keep this test
                // about Min/Max by skipping them.
                continue;
            }
            assert_eq!(
                validate_color_targets(
                    &[blend_target(
                        TextureFormat::Rgba8Unorm,
                        color_blend(factor, BlendFactor::One, operation)
                    )],
                    1,
                    &context
                ),
                Ok(()),
                "color src {factor:?} {operation:?}"
            );
        }
    }
}

#[test]
fn min_max_blend_factor_check_order_and_target_index() {
    let context = ctx();
    // Source factor is checked before destination factor.
    assert_eq!(
        validate_color_targets(
            &[blend_target(
                TextureFormat::Rgba8Unorm,
                color_blend(BlendFactor::Src, BlendFactor::Dst, BlendOperation::Min)
            )],
            1,
            &context
        ),
        Err(color_error(
            0,
            ColorStateError::InvalidMinMaxBlendFactor {
                factor: BlendFactor::Src,
                target: 0,
            }
        ))
    );
    // Color component is checked before alpha component.
    assert_eq!(
        validate_color_targets(
            &[blend_target(
                TextureFormat::Rgba8Unorm,
                BlendState {
                    color: BlendComponent {
                        src_factor: BlendFactor::One,
                        dst_factor: BlendFactor::One,
                        operation: BlendOperation::Min,
                    },
                    alpha: BlendComponent {
                        src_factor: BlendFactor::One,
                        dst_factor: BlendFactor::Zero,
                        operation: BlendOperation::Max,
                    },
                }
            )],
            1,
            &context
        ),
        Err(color_error(
            0,
            ColorStateError::InvalidMinMaxBlendFactor {
                factor: BlendFactor::Zero,
                target: 0,
            }
        ))
    );
    // Target 1 reports target index 1.
    let targets = [
        target(TextureFormat::Rgba8Unorm),
        blend_target(
            TextureFormat::Rgba8Unorm,
            color_blend(BlendFactor::Src, BlendFactor::One, BlendOperation::Max),
        ),
    ];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(color_error(
            1,
            ColorStateError::InvalidMinMaxBlendFactor {
                factor: BlendFactor::Src,
                target: 1,
            }
        ))
    );
    // Earlier target wins over a later target's Min/Max error.
    let targets = [
        blend_target(
            TextureFormat::Rgba8Unorm,
            color_blend(BlendFactor::Src, BlendFactor::One, BlendOperation::Min),
        ),
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites(0x10)),
    ];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(color_error(
            0,
            ColorStateError::InvalidMinMaxBlendFactor {
                factor: BlendFactor::Src,
                target: 0,
            }
        ))
    );
}

#[test]
fn blend_factor_checks_run_after_format_and_sample_count_checks() {
    // Non-renderable format: renderability wins over the blend factor gate.
    let mut context = ctx();
    context.capabilities.dual_source_blending = false;
    assert_eq!(
        validate_color_targets(
            &[blend_target(
                TextureFormat::Rgba8Snorm,
                color_blend(BlendFactor::Src1, BlendFactor::One, BlendOperation::Add)
            )],
            1,
            &context
        ),
        Err(color_error(
            0,
            ColorStateError::FormatNotRenderable(TextureFormat::Rgba8Snorm)
        ))
    );
    // Non-blendable format: blendability wins over the blend factor gate.
    assert_eq!(
        validate_color_targets(
            &[blend_target(
                TextureFormat::R32Float,
                color_blend(BlendFactor::Src1, BlendFactor::One, BlendOperation::Add)
            )],
            1,
            &context
        ),
        Err(color_error(
            0,
            ColorStateError::FormatNotBlendable(TextureFormat::R32Float)
        ))
    );
    // Non-color format: color aspect wins over the blend factor gate.
    assert_eq!(
        validate_color_targets(
            &[blend_target(
                TextureFormat::Depth32Float,
                color_blend(BlendFactor::Src1, BlendFactor::One, BlendOperation::Add)
            )],
            1,
            &context
        ),
        Err(color_error(
            0,
            ColorStateError::FormatNotBlendable(TextureFormat::Depth32Float)
        ))
    );
    // Missing feature wins over the blend factor gate.
    assert_eq!(
        validate_color_targets(
            &[blend_target(
                TextureFormat::R64Uint,
                color_blend(BlendFactor::Src1, BlendFactor::One, BlendOperation::Add)
            )],
            1,
            &context
        ),
        Err(PipelineValidationError::MissingFeatures(
            Features::TEXTURE_INT64_ATOMIC
        ))
    );
    // Dual-source capability is checked before the Min/Max factor rule.
    let targets = [blend_target(
        TextureFormat::Rgba8Unorm,
        color_blend(BlendFactor::Src1, BlendFactor::One, BlendOperation::Min),
    )];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::DualSourceBlending
        ))
    );
    // With the capability enabled, the Min/Max rule fires for target 0.
    let context = ctx();
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(color_error(
            0,
            ColorStateError::InvalidMinMaxBlendFactor {
                factor: BlendFactor::Src1,
                target: 0,
            }
        ))
    );
    // On a later target, the unsupported-target check comes before Min/Max.
    let targets = [
        target(TextureFormat::Rgba8Unorm),
        blend_target(
            TextureFormat::Rgba8Unorm,
            color_blend(BlendFactor::Src1, BlendFactor::One, BlendOperation::Min),
        ),
    ];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(color_error(
            1,
            ColorStateError::BlendFactorOnUnsupportedTarget {
                factor: BlendFactor::Src1,
                target: 1,
            }
        ))
    );
}

// ===========================================================================
// Color attachment bytes per sample
// ===========================================================================

#[test]
fn color_attachment_bytes_per_sample_basics() {
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&[], 32),
        Ok(())
    );
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&[TextureFormat::Rgba8Unorm], 32),
        Ok(())
    );
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&[TextureFormat::Rgba8Unorm], 8),
        Ok(())
    );
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&[TextureFormat::Rgba8Unorm], 7),
        Err(ColorAttachmentError::TooManyBytesPerSample { total: 8, limit: 7 })
    );
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&[TextureFormat::Rgba8Unorm], 0),
        Err(ColorAttachmentError::TooManyBytesPerSample { total: 8, limit: 0 })
    );
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&[TextureFormat::Rgba8Unorm], u32::MAX),
        Ok(())
    );
    // Rgba32Float costs 16 bytes.
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&[TextureFormat::Rgba32Float], 15),
        Err(ColorAttachmentError::TooManyBytesPerSample { total: 16, limit: 15 })
    );
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&[TextureFormat::Rgba32Float], 16),
        Ok(())
    );
    // Rgb10a2Unorm costs 8 bytes with 4-byte alignment.
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&[TextureFormat::Rgb10a2Unorm], 8),
        Ok(())
    );
    // R64Uint costs 8 bytes with 4-byte alignment.
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&[TextureFormat::R64Uint], 8),
        Ok(())
    );
}

#[test]
fn color_attachment_bytes_per_sample_sums_with_alignment_rounding() {
    // 8, 16, 24, 32.
    let four_rgba16f = [
        TextureFormat::Rgba16Float,
        TextureFormat::Rgba16Float,
        TextureFormat::Rgba16Float,
        TextureFormat::Rgba16Float,
    ];
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&four_rgba16f, 32),
        Ok(())
    );
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&four_rgba16f, 31),
        Err(ColorAttachmentError::TooManyBytesPerSample { total: 32, limit: 31 })
    );

    // R8Unorm (1, align 1) + Rgba16Float (8, align 2): 1 rounds up to 2 -> 10.
    let rounded = [TextureFormat::R8Unorm, TextureFormat::Rgba16Float];
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&rounded, 10),
        Ok(())
    );
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&rounded, 9),
        Err(ColorAttachmentError::TooManyBytesPerSample { total: 10, limit: 9 })
    );
    // Append another R8Unorm: 10 + 1 = 11.
    let rounded_more = [
        TextureFormat::R8Unorm,
        TextureFormat::Rgba16Float,
        TextureFormat::R8Unorm,
    ];
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&rounded_more, 10),
        Err(ColorAttachmentError::TooManyBytesPerSample { total: 11, limit: 10 })
    );
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&rounded_more, 11),
        Ok(())
    );

    // R8Unorm (1) + Rgb10a2Unorm (8, align 4): 1 rounds up to 4 -> 12.
    let aligned = [TextureFormat::R8Unorm, TextureFormat::Rgb10a2Unorm];
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&aligned, 11),
        Err(ColorAttachmentError::TooManyBytesPerSample { total: 12, limit: 11 })
    );
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&aligned, 12),
        Ok(())
    );

    // R8Unorm (1) + Rgba32Float (16, align 4): 1 rounds up to 4 -> 20.
    let wide = [TextureFormat::R8Unorm, TextureFormat::Rgba32Float];
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&wide, 19),
        Err(ColorAttachmentError::TooManyBytesPerSample { total: 20, limit: 19 })
    );
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&wide, 20),
        Ok(())
    );

    // Two Rgba32Float targets total exactly the 32-byte default.
    let two_wide = [TextureFormat::Rgba32Float, TextureFormat::Rgba32Float];
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&two_wide, 32),
        Ok(())
    );
    let two_wide_plus = [
        TextureFormat::Rgba32Float,
        TextureFormat::Rgba32Float,
        TextureFormat::R8Unorm,
    ];
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&two_wide_plus, 32),
        Err(ColorAttachmentError::TooManyBytesPerSample { total: 33, limit: 32 })
    );
}

#[test]
fn color_attachment_bytes_per_sample_order_and_none_slots() {
    // Order matters because each format's cost is rounded to its own
    // alignment before it is added. Compare:
    //   R8Unorm (1) then Rgb10a2Unorm (8, align 4): 1 -> 4 + 8 = 12.
    //   Rgb10a2Unorm (8) then R8Unorm (1): 8 + 1 = 9.
    let small_first = [TextureFormat::R8Unorm, TextureFormat::Rgb10a2Unorm];
    let large_first = [TextureFormat::Rgb10a2Unorm, TextureFormat::R8Unorm];
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&small_first, 11),
        Err(ColorAttachmentError::TooManyBytesPerSample { total: 12, limit: 11 })
    );
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&large_first, 9),
        Ok(())
    );
    assert_eq!(
        validate_color_attachment_bytes_per_sample(&large_first, 8),
        Err(ColorAttachmentError::TooManyBytesPerSample { total: 9, limit: 8 })
    );

    // `None` slots are filtered out before the byte-cost calculation.
    let targets = [
        None,
        target(TextureFormat::Rgba8Unorm),
        None,
    ];
    let mut context = ctx();
    context.limits.max_color_attachment_bytes_per_sample = 8;
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Ok(())
    );
    let mut context = ctx();
    context.limits.max_color_attachment_bytes_per_sample = 7;
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(attachment_error(ColorAttachmentError::TooManyBytesPerSample {
            total: 8,
            limit: 7,
        }))
    );
}

#[test]
fn color_attachment_bytes_per_sample_totalizes_formats_without_a_byte_cost() {
    // Upstream `unwrap()`s these helpers; a consistent feature table makes
    // this unreachable. The port reports a dedicated error instead of
    // panicking when the context marks such a format renderable.
    for format in [
        TextureFormat::Bc1RgbaUnorm,
        TextureFormat::Bc4RUnorm,
        TextureFormat::Etc2Rgb8Unorm,
        TextureFormat::Astc {
            block: AstcBlock::B4x4,
            channel: AstcChannel::Unorm,
        },
        TextureFormat::Rgb9e5Ufloat,
        TextureFormat::Depth32Float,
        TextureFormat::Stencil8,
        TextureFormat::NV12,
        TextureFormat::P010,
    ] {
        assert_eq!(
            validate_color_attachment_bytes_per_sample(&[format], 32),
            Err(ColorAttachmentError::UnsupportedTargetFormat(format)),
            "{format:?}"
        );
    }
    // A bad format later in the list wins over the (not yet performed) limit
    // comparison, even if the earlier formats already exceeded the limit.
    assert_eq!(
        validate_color_attachment_bytes_per_sample(
            &[TextureFormat::Rgba8Unorm, TextureFormat::Rgb9e5Ufloat],
            0
        ),
        Err(ColorAttachmentError::UnsupportedTargetFormat(
            TextureFormat::Rgb9e5Ufloat
        ))
    );

    // End-to-end: a caller table that incorrectly marks a compressed format
    // renderable reaches the byte-cost helper and gets the totalized error.
    let mut context = ctx();
    context.features = Features::TEXTURE_COMPRESSION_BC;
    set_format_features(
        &mut context,
        TextureFormat::Bc1RgbaUnorm,
        render_attachment(),
        permissive_flags(),
    );
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::Bc1RgbaUnorm)], 1, &context),
        Err(attachment_error(
            ColorAttachmentError::UnsupportedTargetFormat(TextureFormat::Bc1RgbaUnorm)
        ))
    );

    // Rgb9e5Ufloat has no required feature, so only the table needs adjusting.
    let context = ctx_with_format_features(
        TextureFormat::Rgb9e5Ufloat,
        render_attachment(),
        permissive_flags(),
    );
    assert_eq!(
        validate_color_targets(&[target(TextureFormat::Rgb9e5Ufloat)], 1, &context),
        Err(attachment_error(
            ColorAttachmentError::UnsupportedTargetFormat(TextureFormat::Rgb9e5Ufloat)
        ))
    );
}

#[test]
fn orchestrator_color_attachment_bytes_per_sample_checks() {
    // Two Rgba32Float targets: 16 + 16 = 32, exactly at the default limit.
    let targets = vec![
        target(TextureFormat::Rgba32Float),
        target(TextureFormat::Rgba32Float),
    ];
    assert_eq!(
        validate_render_pipeline_state(&desc_with_targets(targets), &ctx()),
        Ok(())
    );

    // Add an R8Unorm target: 33 > 32.
    let targets = vec![
        target(TextureFormat::Rgba32Float),
        target(TextureFormat::Rgba32Float),
        target(TextureFormat::R8Unorm),
    ];
    assert_eq!(
        validate_render_pipeline_state(&desc_with_targets(targets), &ctx()),
        Err(attachment_error(ColorAttachmentError::TooManyBytesPerSample {
            total: 33,
            limit: 32,
        }))
    );

    // The limit comes from the context, and alignment rounding is applied.
    let targets = vec![
        target(TextureFormat::R8Unorm),
        target(TextureFormat::Rgb10a2Unorm),
    ];
    let mut context = ctx();
    context.limits.max_color_attachment_bytes_per_sample = 11;
    assert_eq!(
        validate_render_pipeline_state(&desc_with_targets(targets.clone()), &context),
        Err(attachment_error(ColorAttachmentError::TooManyBytesPerSample {
            total: 12,
            limit: 11,
        }))
    );
    context.limits.max_color_attachment_bytes_per_sample = 12;
    assert_eq!(
        validate_render_pipeline_state(&desc_with_targets(targets), &context),
        Ok(())
    );

    // None slots do not contribute bytes.
    let targets = vec![None, target(TextureFormat::Rgba8Unorm), None];
    let mut context = ctx();
    context.limits.max_color_attachment_bytes_per_sample = 8;
    assert_eq!(
        validate_render_pipeline_state(&desc_with_targets(targets.clone()), &context),
        Ok(())
    );
    context.limits.max_color_attachment_bytes_per_sample = 7;
    assert_eq!(
        validate_render_pipeline_state(&desc_with_targets(targets), &context),
        Err(attachment_error(ColorAttachmentError::TooManyBytesPerSample {
            total: 8,
            limit: 7,
        }))
    );
}

#[test]
fn color_attachment_bytes_check_runs_before_depth_state() {
    // Three wide targets exceed 32 bytes; the depth format is invalid. The
    // bytes-per-sample check runs before depth/stencil validation.
    let mut desc = desc_with_targets(vec![
        target(TextureFormat::Rgba32Float),
        target(TextureFormat::Rgba32Float),
        target(TextureFormat::R8Unorm),
    ]);
    desc.depth_stencil = Some(valid_depth(TextureFormat::Rgba8Unorm));
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(attachment_error(ColorAttachmentError::TooManyBytesPerSample {
            total: 33,
            limit: 32,
        }))
    );
}

#[test]
fn dual_source_multiple_targets_runs_before_bytes_per_sample() {
    // Five targets: four Rgba16Float (8 bytes each) + R8Unorm (1) would total
    // 33 bytes, but target 0 uses Src1 and there are multiple target slots,
    // so the dual-source multi-target error fires after the loop and before
    // the byte-cost check.
    let dual = color_blend(BlendFactor::Src1, BlendFactor::One, BlendOperation::Add);
    let targets = vec![
        blend_target(TextureFormat::Rgba16Float, dual),
        target(TextureFormat::Rgba16Float),
        target(TextureFormat::Rgba16Float),
        target(TextureFormat::Rgba16Float),
        target(TextureFormat::R8Unorm),
    ];
    assert_eq!(
        validate_render_pipeline_state(&desc_with_targets(targets), &ctx()),
        Err(
            PipelineValidationError::DualSourceBlendingWithMultipleColorTargets {
                count: 5,
            }
        )
    );
}

// ===========================================================================
// Depth/stencil state
// ===========================================================================

fn stencil_enabled(read_mask: u32, write_mask: u32) -> StencilState {
    StencilState {
        front: StencilFaceState {
            compare: CompareFunction::Less,
            ..StencilFaceState::IGNORE
        },
        back: StencilFaceState::IGNORE,
        read_mask,
        write_mask,
    }
}

#[test]
fn valid_depth_stencil_states() {
    let context = ctx();
    for format in [
        TextureFormat::Depth16Unorm,
        TextureFormat::Depth24Plus,
        TextureFormat::Depth32Float,
        TextureFormat::Depth24PlusStencil8,
    ] {
        assert_eq!(
            check_depth(&valid_depth(format), 1, PrimitiveTopology::TriangleList, &context),
            Ok(()),
            "{format:?}"
        );
    }

    // Depth32FloatStencil8 requires DEPTH32FLOAT_STENCIL8.
    assert_eq!(
        check_depth(
            &valid_depth(TextureFormat::Depth32FloatStencil8),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(PipelineValidationError::MissingFeatures(
            Features::DEPTH32FLOAT_STENCIL8
        ))
    );
    let mut with_feature = ctx();
    with_feature.features = Features::DEPTH32FLOAT_STENCIL8;
    assert_eq!(
        check_depth(
            &valid_depth(TextureFormat::Depth32FloatStencil8),
            1,
            PrimitiveTopology::TriangleList,
            &with_feature
        ),
        Ok(())
    );

    // Stencil-only format with depth disabled.
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Stencil8, None, None),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Ok(())
    );
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Stencil8, Some(false), Some(CompareFunction::Always)),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Ok(())
    );
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Stencil8, None, Some(CompareFunction::Always)),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Ok(())
    );

    // Depth-stencil format used only for stencil: depth_write_enabled must
    // still be Some (any depth-aspect format requires it), but depth_compare
    // is not required when depth_fail_ops are Keep.
    let stencil_only_depth_stencil = DepthStencilState {
        format: TextureFormat::Depth24PlusStencil8,
        depth_write_enabled: Some(false),
        depth_compare: None,
        stencil: stencil_enabled(0xFF, 0xFF),
        bias: DepthBiasState::default(),
    };
    assert_eq!(
        check_depth(
            &stencil_only_depth_stencil,
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Ok(())
    );

    // Stencil-only format with the stencil test enabled (no depth state).
    let stencil_only = DepthStencilState {
        format: TextureFormat::Stencil8,
        depth_write_enabled: None,
        depth_compare: None,
        stencil: stencil_enabled(0xFF, 0xFF),
        bias: DepthBiasState::default(),
    };
    assert_eq!(
        check_depth(
            &stencil_only,
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Ok(())
    );
}

#[test]
fn depth_stencil_format_must_be_depth_or_stencil() {
    let context = ctx();
    for format in [
        TextureFormat::Rgba8Unorm,
        TextureFormat::R32Float,
        TextureFormat::Bgra8Unorm,
        TextureFormat::NV12,
        TextureFormat::P010,
        TextureFormat::Rgb9e5Ufloat,
    ] {
        assert_eq!(
            check_depth(
                &valid_depth(format),
                1,
                PrimitiveTopology::TriangleList,
                &context
            ),
            Err(depth_error(
                DepthStencilStateError::FormatNotDepthOrStencil(format)
            )),
            "{format:?}"
        );
    }
    // The format check comes before describe_format_features, so a format
    // with a missing required feature still reports FormatNotDepthOrStencil.
    assert_eq!(
        check_depth(
            &valid_depth(TextureFormat::Bc1RgbaUnorm),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(depth_error(
            DepthStencilStateError::FormatNotDepthOrStencil(TextureFormat::Bc1RgbaUnorm)
        ))
    );
    // ... and before the format-feature table is consulted.
    let mut empty = ctx();
    empty.format_features.clear();
    assert_eq!(
        check_depth(
            &valid_depth(TextureFormat::Rgba8Unorm),
            1,
            PrimitiveTopology::TriangleList,
            &empty
        ),
        Err(depth_error(
            DepthStencilStateError::FormatNotDepthOrStencil(TextureFormat::Rgba8Unorm)
        ))
    );
}

#[test]
fn depth_stencil_format_features_and_renderability() {
    let state = valid_depth(TextureFormat::Depth32Float);
    // No table entry for the format: treated as no allowed usages.
    assert_eq!(
        check_depth(
            &state,
            1,
            PrimitiveTopology::TriangleList,
            &ctx_without_format(TextureFormat::Depth32Float)
        ),
        Err(depth_error(DepthStencilStateError::FormatNotRenderable(
            TextureFormat::Depth32Float
        )))
    );
    let mut context = ctx();
    context.format_features.clear();
    assert_eq!(
        check_depth(&state, 1, PrimitiveTopology::TriangleList, &context),
        Err(depth_error(DepthStencilStateError::FormatNotRenderable(
            TextureFormat::Depth32Float
        )))
    );
    // Missing required feature is reported before renderability.
    let mut context = ctx();
    context.format_features.clear();
    assert_eq!(
        check_depth(
            &valid_depth(TextureFormat::Depth32FloatStencil8),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(PipelineValidationError::MissingFeatures(
            Features::DEPTH32FLOAT_STENCIL8
        ))
    );
    // Feature present, table empty: renderability is reached.
    let mut context = ctx();
    context.features = Features::DEPTH32FLOAT_STENCIL8;
    context.format_features.clear();
    assert_eq!(
        check_depth(
            &valid_depth(TextureFormat::Depth32FloatStencil8),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(depth_error(DepthStencilStateError::FormatNotRenderable(
            TextureFormat::Depth32FloatStencil8
        )))
    );
    // Renderability precedes MissingDepthWriteEnabled / FormatNotDepth.
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Depth32Float, None, None),
            1,
            PrimitiveTopology::TriangleList,
            &ctx_without_format(TextureFormat::Depth32Float)
        ),
        Err(depth_error(DepthStencilStateError::FormatNotRenderable(
            TextureFormat::Depth32Float
        )))
    );
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Stencil8, Some(true), None),
            1,
            PrimitiveTopology::TriangleList,
            &ctx_without_format(TextureFormat::Stencil8)
        ),
        Err(depth_error(DepthStencilStateError::FormatNotRenderable(
            TextureFormat::Stencil8
        )))
    );
}

#[test]
fn depth_not_enabled_on_stencil_only_formats() {
    let context = ctx();
    // depth_write_enabled = Some(true) enables depth.
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Stencil8, Some(true), None),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(depth_error(DepthStencilStateError::FormatNotDepth(
            TextureFormat::Stencil8
        )))
    );
    // depth_compare != Always enables depth.
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Stencil8, None, Some(CompareFunction::Less)),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(depth_error(DepthStencilStateError::FormatNotDepth(
            TextureFormat::Stencil8
        )))
    );
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Stencil8, Some(false), Some(CompareFunction::Never)),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(depth_error(DepthStencilStateError::FormatNotDepth(
            TextureFormat::Stencil8
        )))
    );
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Stencil8, Some(true), Some(CompareFunction::Always)),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(depth_error(DepthStencilStateError::FormatNotDepth(
            TextureFormat::Stencil8
        )))
    );
    // depth_compare = Always with write disabled is not depth-enabled.
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Stencil8, Some(false), Some(CompareFunction::Always)),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Ok(())
    );
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Stencil8, None, Some(CompareFunction::Always)),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Ok(())
    );
}

#[test]
fn depth_formats_require_depth_write_enabled_some() {
    let context = ctx();
    for format in [
        TextureFormat::Depth16Unorm,
        TextureFormat::Depth24Plus,
        TextureFormat::Depth32Float,
        TextureFormat::Depth24PlusStencil8,
    ] {
        for compare in [None, Some(CompareFunction::Less)] {
            assert_eq!(
                check_depth(
                    &depth_state(format, None, compare),
                    1,
                    PrimitiveTopology::TriangleList,
                    &context
                ),
                Err(depth_error(
                    DepthStencilStateError::MissingDepthWriteEnabled(format)
                )),
                "{format:?} compare {compare:?}"
            );
        }
    }
    let mut with_feature = ctx();
    with_feature.features = Features::DEPTH32FLOAT_STENCIL8;
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Depth32FloatStencil8, None, None),
            1,
            PrimitiveTopology::TriangleList,
            &with_feature
        ),
        Err(depth_error(
            DepthStencilStateError::MissingDepthWriteEnabled(
                TextureFormat::Depth32FloatStencil8
            )
        ))
    );
    // MissingDepthWriteEnabled precedes the stencil-aspect check.
    let mut state = depth_state(TextureFormat::Depth32Float, None, None);
    state.stencil = stencil_enabled(0xFF, 0xFF);
    assert_eq!(
        check_depth(
            &state,
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(depth_error(
            DepthStencilStateError::MissingDepthWriteEnabled(TextureFormat::Depth32Float)
        ))
    );
    // MissingDepthWriteEnabled precedes the sample-count check.
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Depth32Float, None, None),
            2,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(depth_error(
            DepthStencilStateError::MissingDepthWriteEnabled(TextureFormat::Depth32Float)
        ))
    );
    // With Some(false) and no compare requirement, validation passes.
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Depth32Float, Some(false), None),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Ok(())
    );
}

#[test]
fn depth_compare_required_for_writes_or_stencil_depth_fail_ops() {
    let context = ctx();
    // Depth write enabled, compare missing.
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Depth32Float, Some(true), None),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(depth_error(DepthStencilStateError::MissingDepthCompare(
            TextureFormat::Depth32Float
        )))
    );
    // Depth write disabled, no stencil depth-fail op: compare not needed.
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Depth32Float, Some(false), None),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Ok(())
    );
    // Front depth_fail_op != Keep requires compare, even with zero masks
    // (stencil test disabled).
    let mut front_depth_fail = depth_state(TextureFormat::Depth32Float, Some(false), None);
    front_depth_fail.stencil.front.depth_fail_op = StencilOperation::Zero;
    assert_eq!(
        check_depth(
            &front_depth_fail,
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(depth_error(DepthStencilStateError::MissingDepthCompare(
            TextureFormat::Depth32Float
        )))
    );
    // Back depth_fail_op != Keep requires compare.
    let mut back_depth_fail = depth_state(TextureFormat::Depth32Float, Some(false), None);
    back_depth_fail.stencil.back.depth_fail_op = StencilOperation::Replace;
    assert_eq!(
        check_depth(
            &back_depth_fail,
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(depth_error(DepthStencilStateError::MissingDepthCompare(
            TextureFormat::Depth32Float
        )))
    );
    // fail_op and pass_op are not consulted for depth_compare_required.
    let mut other_ops = depth_state(TextureFormat::Depth32Float, Some(false), None);
    other_ops.stencil.front.fail_op = StencilOperation::Replace;
    other_ops.stencil.front.pass_op = StencilOperation::IncrementWrap;
    other_ops.stencil.back.fail_op = StencilOperation::Zero;
    other_ops.stencil.back.pass_op = StencilOperation::Invert;
    assert_eq!(
        check_depth(&other_ops, 1, PrimitiveTopology::TriangleList, &context),
        Ok(())
    );
    // With compare supplied, a non-Keep depth_fail_op is accepted.
    let mut with_compare = depth_state(
        TextureFormat::Depth32Float,
        Some(false),
        Some(CompareFunction::Less),
    );
    with_compare.stencil.front.depth_fail_op = StencilOperation::Zero;
    assert_eq!(
        check_depth(&with_compare, 1, PrimitiveTopology::TriangleList, &context),
        Ok(())
    );
    // MissingDepthCompare precedes FormatNotStencil.
    let mut both = depth_state(TextureFormat::Depth32Float, Some(true), None);
    both.stencil = stencil_enabled(0xFF, 0xFF);
    assert_eq!(
        check_depth(&both, 1, PrimitiveTopology::TriangleList, &context),
        Err(depth_error(DepthStencilStateError::MissingDepthCompare(
            TextureFormat::Depth32Float
        )))
    );
    // MissingDepthCompare precedes the sample-count check.
    assert_eq!(
        check_depth(
            &depth_state(TextureFormat::Depth32Float, Some(true), None),
            2,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(depth_error(DepthStencilStateError::MissingDepthCompare(
            TextureFormat::Depth32Float
        )))
    );
    // On a combined format used for stencil only, compare can stay None when
    // all depth_fail_ops are Keep.
    let stencil_only = DepthStencilState {
        format: TextureFormat::Depth24PlusStencil8,
        depth_write_enabled: Some(false),
        depth_compare: None,
        stencil: stencil_enabled(0xFF, 0xFF),
        bias: DepthBiasState::default(),
    };
    assert_eq!(
        check_depth(
            &stencil_only,
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Ok(())
    );
    // The same state on a depth-only format fails the stencil-aspect check.
    let mut depth_only = stencil_only;
    depth_only.format = TextureFormat::Depth32Float;
    assert_eq!(
        check_depth(
            &depth_only,
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(depth_error(DepthStencilStateError::FormatNotStencil(
            TextureFormat::Depth32Float
        )))
    );
}

#[test]
fn format_not_stencil_for_enabled_stencil_on_depth_only_formats() {
    let context = ctx();
    // Enabled: non-IGNORE face and a non-zero mask.
    let mut enabled = valid_depth(TextureFormat::Depth32Float);
    enabled.stencil = stencil_enabled(0xFF, 0x00);
    assert_eq!(
        check_depth(&enabled, 1, PrimitiveTopology::TriangleList, &context),
        Err(depth_error(DepthStencilStateError::FormatNotStencil(
            TextureFormat::Depth32Float
        )))
    );
    let mut write_only = valid_depth(TextureFormat::Depth32Float);
    write_only.stencil = StencilState {
        front: StencilFaceState::IGNORE,
        back: StencilFaceState {
            compare: CompareFunction::Greater,
            ..StencilFaceState::IGNORE
        },
        read_mask: 0,
        write_mask: 1,
    };
    assert_eq!(
        check_depth(&write_only, 1, PrimitiveTopology::TriangleList, &context),
        Err(depth_error(DepthStencilStateError::FormatNotStencil(
            TextureFormat::Depth32Float
        )))
    );
    // Disabled variants: zero masks with a non-IGNORE face...
    let mut face_but_no_masks = valid_depth(TextureFormat::Depth32Float);
    face_but_no_masks.stencil = StencilState {
        front: StencilFaceState {
            compare: CompareFunction::Less,
            ..StencilFaceState::IGNORE
        },
        back: StencilFaceState::IGNORE,
        read_mask: 0,
        write_mask: 0,
    };
    assert_eq!(
        check_depth(
            &face_but_no_masks,
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Ok(())
    );
    // ... and non-zero masks with both faces IGNORE.
    let mut masks_but_ignore = valid_depth(TextureFormat::Depth32Float);
    masks_but_ignore.stencil = StencilState {
        front: StencilFaceState::IGNORE,
        back: StencilFaceState::IGNORE,
        read_mask: 0xFF,
        write_mask: 0xFF,
    };
    assert_eq!(
        check_depth(
            &masks_but_ignore,
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Ok(())
    );
    // Stencil-aspect formats accept the enabled stencil state.
    for format in [
        TextureFormat::Stencil8,
        TextureFormat::Depth24PlusStencil8,
    ] {
        let mut state = valid_depth(format);
        if format == TextureFormat::Stencil8 {
            state.depth_write_enabled = None;
            state.depth_compare = None;
        }
        state.stencil = stencil_enabled(0xFF, 0xFF);
        assert_eq!(
            check_depth(&state, 1, PrimitiveTopology::TriangleList, &context),
            Ok(()),
            "{format:?}"
        );
    }
    let mut with_feature = ctx();
    with_feature.features = Features::DEPTH32FLOAT_STENCIL8;
    let mut combined = valid_depth(TextureFormat::Depth32FloatStencil8);
    combined.stencil = stencil_enabled(0xFF, 0xFF);
    assert_eq!(
        check_depth(
            &combined,
            1,
            PrimitiveTopology::TriangleList,
            &with_feature
        ),
        Ok(())
    );
    // FormatNotStencil precedes the sample-count check.
    let mut enabled_count_2 = valid_depth(TextureFormat::Depth32Float);
    enabled_count_2.stencil = stencil_enabled(0xFF, 0xFF);
    assert_eq!(
        check_depth(
            &enabled_count_2,
            2,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(depth_error(DepthStencilStateError::FormatNotStencil(
            TextureFormat::Depth32Float
        )))
    );
}

#[test]
fn depth_stencil_sample_count_uses_supplied_format_flags() {
    let context = ctx();
    // Depth32Float baseline supports 1 and 4 samples.
    assert_eq!(
        check_depth(
            &valid_depth(TextureFormat::Depth32Float),
            1,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Ok(())
    );
    assert_eq!(
        check_depth(
            &valid_depth(TextureFormat::Depth32Float),
            4,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Ok(())
    );
    for count in [2u32, 3, 8, 16, 32, 33] {
        assert_eq!(
            check_depth(
                &valid_depth(TextureFormat::Depth32Float),
                count,
                PrimitiveTopology::TriangleList,
                &context
            ),
            Err(depth_error(depth_sample_count_error(
                count,
                TextureFormat::Depth32Float,
                &[1, 4]
            ))),
            "count {count}"
        );
    }
    // count == 0 skips the per-format check (count > 1 is false).
    assert_eq!(
        check_depth(
            &valid_depth(TextureFormat::Depth32Float),
            0,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Ok(())
    );
    // Depth24PlusStencil8 and Depth32FloatStencil8 use the same rule.
    assert_eq!(
        check_depth(
            &valid_depth(TextureFormat::Depth24PlusStencil8),
            2,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(depth_error(depth_sample_count_error(
            2,
            TextureFormat::Depth24PlusStencil8,
            &[1, 4]
        )))
    );
    let mut with_feature = ctx();
    with_feature.features = Features::DEPTH32FLOAT_STENCIL8;
    assert_eq!(
        check_depth(
            &valid_depth(TextureFormat::Depth32FloatStencil8),
            2,
            PrimitiveTopology::TriangleList,
            &with_feature
        ),
        Err(depth_error(depth_sample_count_error(
            2,
            TextureFormat::Depth32FloatStencil8,
            &[1, 4]
        )))
    );
    // Supplying all sample-count flags permits 2/4/8/16; 32 still fails.
    let context = ctx_with_format_features(
        TextureFormat::Depth32Float,
        render_attachment(),
        permissive_flags(),
    );
    for count in [1u32, 2, 4, 8, 16] {
        assert_eq!(
            check_depth(
                &valid_depth(TextureFormat::Depth32Float),
                count,
                PrimitiveTopology::TriangleList,
                &context
            ),
            Ok(()),
            "count {count}"
        );
    }
    assert_eq!(
        check_depth(
            &valid_depth(TextureFormat::Depth32Float),
            32,
            PrimitiveTopology::TriangleList,
            &context
        ),
        Err(depth_error(depth_sample_count_error(
            32,
            TextureFormat::Depth32Float,
            &[1, 2, 4, 8, 16]
        )))
    );
}

#[test]
fn depth_stencil_sample_count_precedes_bias_checks() {
    let context = ctx();
    // count 2 is unsupported, and the bias clamp capability is missing.
    let mut state = valid_depth(TextureFormat::Depth32Float);
    state.bias = DepthBiasState {
        clamp: 0.5,
        ..DepthBiasState::default()
    };
    let mut no_clamp_capability = ctx();
    no_clamp_capability.capabilities.depth_bias_clamp = false;
    assert_eq!(
        check_depth(
            &state,
            2,
            PrimitiveTopology::TriangleList,
            &no_clamp_capability
        ),
        Err(depth_error(depth_sample_count_error(
            2,
            TextureFormat::Depth32Float,
            &[1, 4]
        )))
    );
    // count 2 is unsupported, and bias is enabled on a non-triangle topology.
    let mut state = valid_depth(TextureFormat::Depth32Float);
    state.bias = DepthBiasState {
        constant: 1,
        ..DepthBiasState::default()
    };
    assert_eq!(
        check_depth(&state, 2, PrimitiveTopology::PointList, &context),
        Err(depth_error(depth_sample_count_error(
            2,
            TextureFormat::Depth32Float,
            &[1, 4]
        )))
    );
}

#[test]
fn depth_bias_requires_triangle_topology() {
    let context = ctx();
    for topology in [
        PrimitiveTopology::PointList,
        PrimitiveTopology::LineList,
        PrimitiveTopology::LineStrip,
    ] {
        // Non-zero constant bias.
        let mut state = valid_depth(TextureFormat::Depth32Float);
        state.bias = DepthBiasState {
            constant: 1,
            ..DepthBiasState::default()
        };
        assert_eq!(
            check_depth(&state, 1, topology, &context),
            Err(depth_error(
                DepthStencilStateError::DepthBiasWithIncompatibleTopology(topology)
            )),
            "constant, {topology:?}"
        );
        // Non-zero slope bias.
        let mut state = valid_depth(TextureFormat::Depth32Float);
        state.bias = DepthBiasState {
            slope_scale: 0.5,
            ..DepthBiasState::default()
        };
        assert_eq!(
            check_depth(&state, 1, topology, &context),
            Err(depth_error(
                DepthStencilStateError::DepthBiasWithIncompatibleTopology(topology)
            )),
            "slope, {topology:?}"
        );
        // Non-zero clamp.
        let mut state = valid_depth(TextureFormat::Depth32Float);
        state.bias = DepthBiasState {
            clamp: 0.5,
            ..DepthBiasState::default()
        };
        assert_eq!(
            check_depth(&state, 1, topology, &context),
            Err(depth_error(
                DepthStencilStateError::DepthBiasWithIncompatibleTopology(topology)
            )),
            "clamp, {topology:?}"
        );
    }
    // Triangle topologies accept all bias fields.
    for topology in [
        PrimitiveTopology::TriangleList,
        PrimitiveTopology::TriangleStrip,
    ] {
        let mut state = valid_depth(TextureFormat::Depth32Float);
        state.bias = DepthBiasState {
            constant: -5,
            slope_scale: 1.5,
            clamp: 0.25,
        };
        assert_eq!(
            check_depth(&state, 1, topology, &context),
            Ok(()),
            "{topology:?}"
        );
    }
    // Disabled bias (including negative zero slope) is fine on any topology.
    for bias in [
        DepthBiasState::default(),
        DepthBiasState {
            slope_scale: -0.0,
            ..DepthBiasState::default()
        },
    ] {
        let mut state = valid_depth(TextureFormat::Depth32Float);
        state.bias = bias;
        assert_eq!(
            check_depth(&state, 1, PrimitiveTopology::PointList, &ctx_no_capabilities()),
            Ok(())
        );
    }
}

#[test]
fn depth_bias_clamp_requires_its_downlevel_gate_and_precedes_topology() {
    let mut state = valid_depth(TextureFormat::Depth32Float);
    state.bias = DepthBiasState {
        clamp: 0.5,
        ..DepthBiasState::default()
    };
    // Non-zero clamp without the capability: missing capability, even on a
    // triangle topology.
    let mut no_clamp = ctx();
    no_clamp.capabilities.depth_bias_clamp = false;
    assert_eq!(
        check_depth(
            &state,
            1,
            PrimitiveTopology::TriangleList,
            &no_clamp
        ),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::DepthBiasClamp
        ))
    );
    // On a non-triangle topology the capability error still wins.
    assert_eq!(
        check_depth(&state, 1, PrimitiveTopology::PointList, &no_clamp),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::DepthBiasClamp
        ))
    );
    // With the capability, the topology error is reported.
    assert_eq!(
        check_depth(&state, 1, PrimitiveTopology::PointList, &ctx()),
        Err(depth_error(
            DepthStencilStateError::DepthBiasWithIncompatibleTopology(
                PrimitiveTopology::PointList
            )
        ))
    );
    // A clamp capability error also precedes a topology error when the bias
    // is otherwise enabled.
    let mut state = valid_depth(TextureFormat::Depth32Float);
    state.bias = DepthBiasState {
        constant: 1,
        slope_scale: 0.0,
        clamp: 0.5,
    };
    assert_eq!(
        check_depth(&state, 1, PrimitiveTopology::LineList, &no_clamp),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::DepthBiasClamp
        ))
    );
    // clamp == 0.0 does not consult the clamp capability.
    let mut state = valid_depth(TextureFormat::Depth32Float);
    state.bias = DepthBiasState {
        constant: 1,
        slope_scale: 0.0,
        clamp: 0.0,
    };
    assert_eq!(
        check_depth(&state, 1, PrimitiveTopology::PointList, &no_clamp),
        Err(depth_error(
            DepthStencilStateError::DepthBiasWithIncompatibleTopology(
                PrimitiveTopology::PointList
            )
        ))
    );
}

#[test]
fn depth_bias_checks_run_after_the_depth_state_block() {
    let context = ctx();
    let mut state = depth_state(TextureFormat::Depth32Float, None, None);
    state.bias = DepthBiasState {
        constant: 1,
        ..DepthBiasState::default()
    };
    // MissingDepthWriteEnabled precedes the bias topology error.
    assert_eq!(
        check_depth(&state, 1, PrimitiveTopology::PointList, &context),
        Err(depth_error(
            DepthStencilStateError::MissingDepthWriteEnabled(TextureFormat::Depth32Float)
        ))
    );
    // MissingDepthCompare precedes the bias topology error.
    let mut state = depth_state(TextureFormat::Depth32Float, Some(true), None);
    state.bias = DepthBiasState {
        constant: 1,
        ..DepthBiasState::default()
    };
    assert_eq!(
        check_depth(&state, 1, PrimitiveTopology::PointList, &context),
        Err(depth_error(DepthStencilStateError::MissingDepthCompare(
            TextureFormat::Depth32Float
        )))
    );
    // FormatNotStencil precedes the clamp capability error.
    let mut state = valid_depth(TextureFormat::Depth32Float);
    state.stencil = stencil_enabled(0xFF, 0xFF);
    state.bias = DepthBiasState {
        clamp: 0.5,
        ..DepthBiasState::default()
    };
    let mut no_clamp = ctx();
    no_clamp.capabilities.depth_bias_clamp = false;
    assert_eq!(
        check_depth(
            &state,
            1,
            PrimitiveTopology::TriangleList,
            &no_clamp
        ),
        Err(depth_error(DepthStencilStateError::FormatNotStencil(
            TextureFormat::Depth32Float
        )))
    );
    // InvalidSampleCount precedes the bias checks (already covered in
    // depth_stencil_sample_count_precedes_bias_checks).
}

// ===========================================================================
// Orchestrator: valid pipelines and no-target handling
// ===========================================================================

fn desc_with_depth(depth_stencil: DepthStencilState) -> RenderPipelineStateDescriptor {
    RenderPipelineStateDescriptor {
        primitive: PrimitiveState::default(),
        multisample: MultisampleState::default(),
        color_targets: Vec::new(),
        depth_stencil: Some(depth_stencil),
    }
}

#[test]
fn valid_render_pipeline_states() {
    let context = ctx();
    // Minimal color-only pipeline.
    assert_eq!(validate_render_pipeline_state(&pipeline_desc(), &context), Ok(()));
    // It needs no capability gates at all.
    assert_eq!(
        validate_render_pipeline_state(&pipeline_desc(), &ctx_no_capabilities()),
        Ok(())
    );

    // Color + depth/stencil.
    let mut desc = pipeline_desc();
    desc.depth_stencil = Some(valid_depth(TextureFormat::Depth24PlusStencil8));
    assert_eq!(validate_render_pipeline_state(&desc, &context), Ok(()));

    // Depth only.
    assert_eq!(
        validate_render_pipeline_state(
            &desc_with_depth(valid_depth(TextureFormat::Depth32Float)),
            &context
        ),
        Ok(())
    );
    // A None color slot plus a depth target is still a specified target.
    let mut desc = desc_with_targets(vec![None]);
    desc.depth_stencil = Some(valid_depth(TextureFormat::Depth32Float));
    assert_eq!(validate_render_pipeline_state(&desc, &context), Ok(()));

    // Stencil-only pipeline on Stencil8.
    let stencil_only = DepthStencilState {
        format: TextureFormat::Stencil8,
        depth_write_enabled: None,
        depth_compare: None,
        stencil: stencil_enabled(0xFF, 0xFF),
        bias: DepthBiasState::default(),
    };
    assert_eq!(
        validate_render_pipeline_state(&desc_with_depth(stencil_only), &context),
        Ok(())
    );

    // 4x MSAA is the WebGPU-guaranteed baseline sample count.
    let mut desc = pipeline_desc();
    desc.multisample.count = 4;
    desc.depth_stencil = Some(valid_depth(TextureFormat::Depth24PlusStencil8));
    assert_eq!(validate_render_pipeline_state(&desc, &context), Ok(()));

    // 2x MSAA works when both the color and depth formats advertise it.
    let mut context_2x = ctx();
    set_format_features(
        &mut context_2x,
        TextureFormat::Rgba8Unorm,
        render_attachment(),
        permissive_flags(),
    );
    set_format_features(
        &mut context_2x,
        TextureFormat::Depth32Float,
        render_attachment(),
        permissive_flags(),
    );
    let mut desc = pipeline_desc();
    desc.multisample.count = 2;
    desc.depth_stencil = Some(valid_depth(TextureFormat::Depth32Float));
    assert_eq!(validate_render_pipeline_state(&desc, &context_2x), Ok(()));

    // Multiple identical color targets do not require independent blending.
    let mut context_no_independent = ctx();
    context_no_independent.capabilities.independent_blend = false;
    let desc = desc_with_targets(vec![
        target(TextureFormat::Rgba8Unorm),
        target(TextureFormat::Rgba8Unorm),
    ]);
    assert_eq!(
        validate_render_pipeline_state(&desc, &context_no_independent),
        Ok(())
    );

    // Strip topology with a strip index format; line polygon mode; unclipped
    // depth; conservative fill; all with the capabilities enabled.
    let mut desc = pipeline_desc();
    desc.primitive = PrimitiveState {
        topology: PrimitiveTopology::LineStrip,
        strip_index_format: Some(IndexFormat::Uint16),
        front_face: FrontFace::Cw,
        cull_mode: CullMode::Back,
        unclipped_depth: true,
        polygon_mode: PolygonMode::Line,
        conservative: false,
    };
    assert_eq!(validate_render_pipeline_state(&desc, &context), Ok(()));
    let mut desc = pipeline_desc();
    desc.primitive = PrimitiveState {
        topology: PrimitiveTopology::TriangleStrip,
        strip_index_format: Some(IndexFormat::Uint32),
        unclipped_depth: true,
        polygon_mode: PolygonMode::Fill,
        conservative: true,
        ..PrimitiveState::default()
    };
    assert_eq!(validate_render_pipeline_state(&desc, &context), Ok(()));

    // Blending and partial write masks on a blendable target.
    let mut desc = pipeline_desc();
    desc.color_targets = vec![Some(ColorTargetState {
        format: TextureFormat::Rgba8Unorm,
        blend: Some(BlendState::ALPHA_BLENDING),
        write_mask: ColorWrites::RED.union(ColorWrites::ALPHA),
    })];
    desc.depth_stencil = Some(valid_depth(TextureFormat::Depth24PlusStencil8));
    assert_eq!(validate_render_pipeline_state(&desc, &context), Ok(()));

    // Depth bias on a triangle topology.
    let mut depth = valid_depth(TextureFormat::Depth32Float);
    depth.bias = DepthBiasState {
        constant: 2,
        slope_scale: 0.5,
        clamp: 0.25,
    };
    let mut desc = pipeline_desc();
    desc.depth_stencil = Some(depth);
    desc.primitive.topology = PrimitiveTopology::TriangleStrip;
    assert_eq!(validate_render_pipeline_state(&desc, &context), Ok(()));
}

#[test]
fn no_target_specified_when_neither_color_nor_depth_is_present() {
    let context = ctx();
    assert_eq!(
        validate_render_pipeline_state(&desc_with_targets(vec![]), &context),
        Err(PipelineValidationError::NoTargetSpecified)
    );
    assert_eq!(
        validate_render_pipeline_state(&desc_with_targets(vec![None]), &context),
        Err(PipelineValidationError::NoTargetSpecified)
    );
    assert_eq!(
        validate_render_pipeline_state(&desc_with_targets(vec![None, None, None]), &context),
        Err(PipelineValidationError::NoTargetSpecified)
    );
    // A depth state alone counts as a specified target.
    assert_eq!(
        validate_render_pipeline_state(
            &desc_with_depth(valid_depth(TextureFormat::Depth32Float)),
            &context
        ),
        Ok(())
    );
}

#[test]
fn no_target_specified_runs_after_depth_and_before_sample_count() {
    // No target and count == 0: NoTargetSpecified wins over the final
    // InvalidSampleCount(0).
    let mut desc = desc_with_targets(vec![]);
    desc.multisample.count = 0;
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(PipelineValidationError::NoTargetSpecified)
    );
    // No target and count == 3: NoTargetSpecified still wins.
    let mut desc = desc_with_targets(vec![None, None]);
    desc.multisample.count = 3;
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(PipelineValidationError::NoTargetSpecified)
    );
    // With only a None slot and a bad depth state, the depth error is
    // reported before NoTargetSpecified would be considered.
    let mut desc = desc_with_targets(vec![None]);
    desc.depth_stencil = Some(valid_depth(TextureFormat::Rgba8Unorm));
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(depth_error(
            DepthStencilStateError::FormatNotDepthOrStencil(TextureFormat::Rgba8Unorm)
        ))
    );
    // ... including before the final sample-count check.
    let mut desc = desc_with_targets(vec![None]);
    desc.multisample.count = 0;
    desc.depth_stencil = Some(valid_depth(TextureFormat::Rgba8Unorm));
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(depth_error(
            DepthStencilStateError::FormatNotDepthOrStencil(TextureFormat::Rgba8Unorm)
        ))
    );
    // Primitive state precedes NoTargetSpecified.
    let mut desc = desc_with_targets(vec![]);
    desc.primitive.topology = PrimitiveTopology::PointList;
    desc.primitive.strip_index_format = Some(IndexFormat::Uint16);
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(PipelineValidationError::StripIndexFormatForNonStripTopology {
            strip_index_format: Some(IndexFormat::Uint16),
            topology: PrimitiveTopology::PointList,
        })
    );
    let mut desc = desc_with_targets(vec![]);
    desc.primitive.polygon_mode = PolygonMode::Point;
    let mut context = ctx();
    context.capabilities.polygon_mode_point = false;
    assert_eq!(
        validate_render_pipeline_state(&desc, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::PolygonModePoint
        ))
    );
}

#[test]
fn orchestrator_sample_count_runs_last_and_per_format_checks_run_first() {
    // count == 0 is never rejected by the per-format checks (count > 1 is
    // false), so with a specified target the final InvalidSampleCount(0) is
    // what surfaces.
    let mut desc = pipeline_desc();
    desc.multisample.count = 0;
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(PipelineValidationError::InvalidSampleCount(0))
    );
    let mut desc = desc_with_depth(valid_depth(TextureFormat::Depth32Float));
    desc.multisample.count = 0;
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(PipelineValidationError::InvalidSampleCount(0))
    );

    // count == 3 (> 1, non-power-of-two) is rejected first by the color
    // format's sample-count check, wrapped in ColorState.
    let mut desc = pipeline_desc();
    desc.multisample.count = 3;
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(color_error(
            0,
            sample_count_error(3, TextureFormat::Rgba8Unorm, &[1, 4])
        ))
    );
    // count == 33 likewise surfaces from the color format first.
    desc.multisample.count = 33;
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(color_error(
            0,
            sample_count_error(33, TextureFormat::Rgba8Unorm, &[1, 4])
        ))
    );
    // count == 32 is a valid pipeline count (power of two <= 32), but no
    // format flag can advertise it, so the color format rejects it.
    desc.multisample.count = 32;
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(color_error(
            0,
            sample_count_error(32, TextureFormat::Rgba8Unorm, &[1, 4])
        ))
    );

    // Depth-only target: the depth sample-count check wraps the error in
    // DepthStencilState.
    let mut desc = desc_with_depth(valid_depth(TextureFormat::Depth32Float));
    desc.multisample.count = 3;
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(depth_error(depth_sample_count_error(
            3,
            TextureFormat::Depth32Float,
            &[1, 4]
        )))
    );

    // With both, the color target error is reported before the depth error.
    let mut desc = pipeline_desc();
    desc.multisample.count = 3;
    desc.depth_stencil = Some(valid_depth(TextureFormat::Depth32Float));
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(color_error(
            0,
            sample_count_error(3, TextureFormat::Rgba8Unorm, &[1, 4])
        ))
    );

    // Color target supports 2 via permissive flags, depth baseline does not.
    let mut context = ctx();
    set_format_features(
        &mut context,
        TextureFormat::Rgba8Unorm,
        render_attachment(),
        permissive_flags(),
    );
    let mut desc = pipeline_desc();
    desc.multisample.count = 2;
    desc.depth_stencil = Some(valid_depth(TextureFormat::Depth32Float));
    assert_eq!(
        validate_render_pipeline_state(&desc, &context),
        Err(depth_error(depth_sample_count_error(
            2,
            TextureFormat::Depth32Float,
            &[1, 4]
        )))
    );
    // Once the depth format also advertises 2, the pipeline is valid.
    set_format_features(
        &mut context,
        TextureFormat::Depth32Float,
        render_attachment(),
        permissive_flags(),
    );
    assert_eq!(validate_render_pipeline_state(&desc, &context), Ok(()));

    // A per-format check earlier than the sample count wins: non-renderable
    // color format, invalid write mask, missing feature.
    let mut desc = desc_with_targets(vec![target(TextureFormat::Rgba8Snorm)]);
    desc.multisample.count = 3;
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(color_error(
            0,
            ColorStateError::FormatNotRenderable(TextureFormat::Rgba8Snorm)
        ))
    );
    let mut desc =
        desc_with_targets(vec![mask_target(TextureFormat::Rgba8Unorm, ColorWrites(0x10))]);
    desc.multisample.count = 3;
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(color_error(
            0,
            ColorStateError::InvalidWriteMask(ColorWrites(0x10))
        ))
    );
    let mut desc = desc_with_targets(vec![target(TextureFormat::R64Uint)]);
    desc.multisample.count = 3;
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(PipelineValidationError::MissingFeatures(
            Features::TEXTURE_INT64_ATOMIC
        ))
    );
}

#[test]
fn orchestrator_full_check_order() {
    let context = ctx();

    // 1. Color attachment count wins over independent blending, primitive
    // state and every per-target check.
    let mut targets: Vec<Option<ColorTargetState>> = Vec::new();
    let mut index = 0;
    while index < 9 {
        targets.push(mask_target(TextureFormat::Rgba8Unorm, ColorWrites::ALL));
        index += 1;
    }
    let mut desc = desc_with_targets(targets);
    desc.multisample.count = 3;
    desc.primitive.topology = PrimitiveTopology::PointList;
    desc.primitive.strip_index_format = Some(IndexFormat::Uint16);
    let mut context_count = ctx();
    context_count.capabilities.independent_blend = false;
    assert_eq!(
        validate_render_pipeline_state(&desc, &context_count),
        Err(attachment_error(ColorAttachmentError::TooMany {
            given: 9,
            limit: 8,
        }))
    );

    // 2. Independent blending wins over primitive state.
    let mut desc = desc_with_targets(vec![
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites::ALL),
        mask_target(TextureFormat::Rgba8Unorm, ColorWrites::RED),
    ]);
    desc.primitive.topology = PrimitiveTopology::PointList;
    desc.primitive.strip_index_format = Some(IndexFormat::Uint16);
    let mut context_independent = ctx();
    context_independent.capabilities.independent_blend = false;
    assert_eq!(
        validate_render_pipeline_state(&desc, &context_independent),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::IndependentBlend
        ))
    );

    // 3. Primitive state wins over color target state and depth state.
    let mut desc = desc_with_targets(vec![
        mask_target(TextureFormat::Rgba8Snorm, ColorWrites(0x10)),
    ]);
    desc.primitive.topology = PrimitiveTopology::PointList;
    desc.primitive.strip_index_format = Some(IndexFormat::Uint16);
    desc.depth_stencil = Some(valid_depth(TextureFormat::Rgba8Unorm));
    assert_eq!(
        validate_render_pipeline_state(&desc, &context),
        Err(PipelineValidationError::StripIndexFormatForNonStripTopology {
            strip_index_format: Some(IndexFormat::Uint16),
            topology: PrimitiveTopology::PointList,
        })
    );
    let mut desc = desc_with_targets(vec![mask_target(
        TextureFormat::Rgba8Unorm,
        ColorWrites(0x10),
    )]);
    desc.primitive.polygon_mode = PolygonMode::Line;
    let mut context_no_line = ctx();
    context_no_line.capabilities.polygon_mode_line = false;
    assert_eq!(
        validate_render_pipeline_state(&desc, &context_no_line),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::PolygonModeLine
        ))
    );

    // 4. Individual color target state wins over depth state.
    let mut desc = desc_with_targets(vec![
        mask_target(TextureFormat::Rgba8Snorm, ColorWrites(0x10)),
    ]);
    desc.depth_stencil = Some(valid_depth(TextureFormat::Rgba8Unorm));
    assert_eq!(
        validate_render_pipeline_state(&desc, &context),
        Err(color_error(
            0,
            ColorStateError::InvalidWriteMask(ColorWrites(0x10))
        ))
    );
    let mut desc = desc_with_targets(vec![target(TextureFormat::Rgba8Snorm)]);
    desc.depth_stencil = Some(valid_depth(TextureFormat::Rgba8Unorm));
    assert_eq!(
        validate_render_pipeline_state(&desc, &context),
        Err(color_error(
            0,
            ColorStateError::FormatNotRenderable(TextureFormat::Rgba8Snorm)
        ))
    );

    // 5. Bytes per sample wins over depth state.
    let mut desc = desc_with_targets(vec![
        target(TextureFormat::Rgba32Float),
        target(TextureFormat::Rgba32Float),
        target(TextureFormat::R8Unorm),
    ]);
    desc.depth_stencil = Some(valid_depth(TextureFormat::Rgba8Unorm));
    assert_eq!(
        validate_render_pipeline_state(&desc, &context),
        Err(attachment_error(ColorAttachmentError::TooManyBytesPerSample {
            total: 33,
            limit: 32,
        }))
    );

    // 6. Depth state wins over the final sample-count check.
    let mut desc = desc_with_targets(vec![None]);
    desc.depth_stencil = Some(valid_depth(TextureFormat::Rgba8Unorm));
    desc.multisample.count = 0;
    assert_eq!(
        validate_render_pipeline_state(&desc, &context),
        Err(depth_error(
            DepthStencilStateError::FormatNotDepthOrStencil(TextureFormat::Rgba8Unorm)
        ))
    );

    // 7. NoTargetSpecified wins over the final sample-count check.
    let mut desc = desc_with_targets(vec![None]);
    desc.multisample.count = 0;
    assert_eq!(
        validate_render_pipeline_state(&desc, &context),
        Err(PipelineValidationError::NoTargetSpecified)
    );
}

#[test]
fn validate_color_targets_composite_order() {
    // Count before independent blend.
    let mut targets: Vec<Option<ColorTargetState>> = Vec::new();
    let mut index = 0;
    while index < 9 {
        targets.push(mask_target(TextureFormat::Rgba8Unorm, ColorWrites::ALL));
        index += 1;
    }
    let mut context = ctx();
    context.capabilities.independent_blend = false;
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(attachment_error(ColorAttachmentError::TooMany {
            given: 9,
            limit: 8,
        }))
    );
    // Independent blend before per-target state.
    let targets = [
        mask_target(TextureFormat::Rgba8Snorm, ColorWrites(0x10)),
        mask_target(TextureFormat::Rgba8Snorm, ColorWrites(0x20)),
    ];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(PipelineValidationError::MissingCapability(
            PipelineCapability::IndependentBlend
        ))
    );
    // Without the independent-blend problem, the per-target error is next.
    let targets = [
        mask_target(TextureFormat::Rgba8Snorm, ColorWrites(0x10)),
        mask_target(TextureFormat::Rgba8Snorm, ColorWrites(0x10)),
    ];
    assert_eq!(
        validate_color_targets(&targets, 1, &context),
        Err(color_error(
            0,
            ColorStateError::InvalidWriteMask(ColorWrites(0x10))
        ))
    );
}

#[test]
fn orchestrator_uses_primitive_topology_for_depth_bias() {
    let mut depth = valid_depth(TextureFormat::Depth32Float);
    depth.bias = DepthBiasState {
        constant: 1,
        ..DepthBiasState::default()
    };
    let mut desc = pipeline_desc();
    desc.depth_stencil = Some(depth.clone());
    desc.primitive.topology = PrimitiveTopology::PointList;
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(depth_error(
            DepthStencilStateError::DepthBiasWithIncompatibleTopology(
                PrimitiveTopology::PointList
            )
        ))
    );
    desc.primitive.topology = PrimitiveTopology::LineList;
    assert_eq!(
        validate_render_pipeline_state(&desc, &ctx()),
        Err(depth_error(
            DepthStencilStateError::DepthBiasWithIncompatibleTopology(
                PrimitiveTopology::LineList
            )
        ))
    );
    desc.primitive.topology = PrimitiveTopology::TriangleList;
    assert_eq!(validate_render_pipeline_state(&desc, &ctx()), Ok(()));
    desc.primitive.topology = PrimitiveTopology::TriangleStrip;
    assert_eq!(validate_render_pipeline_state(&desc, &ctx()), Ok(()));
}
