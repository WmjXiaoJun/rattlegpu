//! Rule-by-rule, boundary and ordering tests for render pass descriptor
//! validation.
//!
//! Expected values mirror pinned wgpu commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`:
//!
//! * `CommandEncoder::begin_render_pass_inner` / `fill_arc_desc`
//!   (`wgpu-core/src/command/render.rs` ~1882-2200), `PassChannel::resolve`
//!   (~105-180) and `check_transient_attachment_ops` (~1877);
//! * `RenderPassInfo::start` (~1226-1788);
//! * `AttachmentErrorLocation`, `ColorAttachmentError`, `AttachmentError`
//!   and `RenderPassErrorInner` (~779-1050).
//!
//! Checked order (first failing check wins):
//!
//! Phase 1 (`begin_render_pass_inner` / `fill_arc_desc`):
//!
//! 1. `color_attachments.len() > limits.max_color_attachments` (all slots,
//!    including `None`);
//! 2. per `Some` color attachment in index order: `DontCare` strict
//!    compliance, then transient ops;
//! 3. depth-stencil attachment: format is depth-or-stencil, transient
//!    depth/stencil ops and read-only checks, depth resolve, stencil resolve
//!    (including ops-without-aspect).
//!
//! Phase 2 (`RenderPassInfo::start`):
//!
//! 4. depth-stencil attachment: multiview, format preconditions (port
//!    addition), renderability, extent, sample count;
//! 5. per `Some` color attachment in index order: multiview, format
//!    preconditions, renderability, extent, sample count, color aspect,
//!    3D depth slice, bytes per sample, then resolve target (multiview,
//!    format preconditions, renderability, extent, sample counts, format
//!    equality, `MULTISAMPLE_RESOLVE` flag, transient usage);
//! 6. at least one attachment;
//! 7. `multiview_mask`.
//!
//! Format preconditions (required features for `texture_format` and
//! `format`, then `RENDER_ATTACHMENT` in `format_features_for(format)`)
//! stand in for upstream's texture/view creation checks and are a documented
//! port addition; see `src/pass.rs`.
//!
//! The test context enables all 32 `Features` bits (`Features(u32::MAX)`;
//! every bit is a named constant in `src/flags.rs`) and supplies an
//! all-allowed / all-flags format table unless a test overrides an entry.
//! `texture_format` and `format` defaults are the same format, so a test
//! that overrides `texture_format` must also adjust the format table if the
//! resolved view format differs.

use wgpu_rattle::extent::{Extent3d, TextureDimension, TextureViewDimension};
use wgpu_rattle::flags::{DownlevelFlags, Features, TextureFormatFeatureFlags, TextureUsages};
use wgpu_rattle::format::{
    AstcBlock, AstcChannel, TextureAspect, TextureFormat, TextureFormatFeatures,
};
use wgpu_rattle::limits::Limits;
use wgpu_rattle::pass::{
    validate_render_pass, AttachmentError, AttachmentErrorLocation, AttachmentView, Color,
    ColorAttachmentError, LoadOp, PassChannel, PassValidationContext, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, RenderPassDescriptor, RenderPassError, RenderPassInfo,
    ResolvedPassChannel, StoreOp,
};
use wgpu_rattle::pipeline::{target_pixel_byte_cost, FormatFeaturesEntry};
use wgpu_rattle::texture::TextureDescriptor;
use wgpu_rattle::view::{
    validate_texture_view, ComponentSwizzle, FormatAspects, ImageSubresourceRange,
    TextureComponentSwizzle, TextureViewDescriptor, TextureViewNotRenderableReason,
    TextureViewValidationContext,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn ext(width: u32, height: u32, depth_or_array_layers: u32) -> Extent3d {
    Extent3d {
        width,
        height,
        depth_or_array_layers,
    }
}

/// All 32 bits of `Features` correspond to named constants in `flags.rs`.
fn all_features() -> Features {
    Features(u32::MAX)
}

fn all_flags() -> TextureFormatFeatureFlags {
    TextureFormatFeatureFlags::KNOWN
}

fn all_usages() -> TextureUsages {
    TextureUsages::all()
}

fn format_table() -> Vec<FormatFeaturesEntry> {
    let formats = TextureFormat::all_formats();
    let mut table: Vec<FormatFeaturesEntry> = Vec::new();
    let mut index = 0;
    while index < formats.len() {
        table.push(FormatFeaturesEntry {
            format: formats[index],
            features: TextureFormatFeatures {
                allowed_usages: all_usages(),
                flags: all_flags(),
            },
        });
        index += 1;
    }
    table
}

fn ctx() -> PassValidationContext {
    PassValidationContext {
        limits: Limits::defaults(),
        features: all_features(),
        downlevel: DownlevelFlags::empty(),
        selective_multiview: false,
        strict_webgpu_compliance: false,
        format_features: format_table(),
    }
}

fn ctx_with_features(features: Features) -> PassValidationContext {
    let mut context = ctx();
    context.features = features;
    context
}

fn set_format_features(
    context: &mut PassValidationContext,
    format: TextureFormat,
    features: TextureFormatFeatures,
) {
    let mut index = 0;
    while index < context.format_features.len() {
        if context.format_features[index].format == format {
            context.format_features[index].features = features;
            return;
        }
        index += 1;
    }
    context.format_features.push(FormatFeaturesEntry { format, features });
}

fn ctx_with_format_features(
    format: TextureFormat,
    features: TextureFormatFeatures,
) -> PassValidationContext {
    let mut context = ctx();
    set_format_features(&mut context, format, features);
    context
}

/// Table entry for `format` with every allowed usage and all flags except
/// `removed`.
fn ctx_without_flag(format: TextureFormat, removed: TextureFormatFeatureFlags) -> PassValidationContext {
    let flags = TextureFormatFeatureFlags(all_flags().bits() & !removed.bits());
    ctx_with_format_features(
        format,
        TextureFormatFeatures {
            allowed_usages: all_usages(),
            flags,
        },
    )
}

fn ctx_with_allowed_usages(
    format: TextureFormat,
    allowed_usages: TextureUsages,
) -> PassValidationContext {
    ctx_with_format_features(
        format,
        TextureFormatFeatures {
            allowed_usages,
            flags: all_flags(),
        },
    )
}

/// A default renderable 2D view of `format`: sample count 1, one layer,
/// 64x64x1 render extent, usage `RENDER_ATTACHMENT`.
fn view(format: TextureFormat) -> AttachmentView {
    AttachmentView {
        texture_format: format,
        format,
        sample_count: 1,
        dimension: TextureViewDimension::D2,
        usage: TextureUsages::RENDER_ATTACHMENT,
        aspects: FormatAspects::from_format(format),
        render_extent: Ok(ext(64, 64, 1)),
        array_layer_count: 1,
        mip_depth_or_array_layers: 1,
    }
}

fn view_ext(format: TextureFormat, render_extent: Extent3d) -> AttachmentView {
    let mut v = view(format);
    v.render_extent = Ok(render_extent);
    v
}

fn view_samples(format: TextureFormat, sample_count: u32) -> AttachmentView {
    let mut v = view(format);
    v.sample_count = sample_count;
    v
}

fn transient(mut v: AttachmentView) -> AttachmentView {
    v.usage = v.usage.union(TextureUsages::TRANSIENT_ATTACHMENT);
    v
}

fn d3_view(format: TextureFormat, mip_depth: u32) -> AttachmentView {
    let mut v = view(format);
    v.dimension = TextureViewDimension::D3;
    v.mip_depth_or_array_layers = mip_depth;
    v
}

fn d2_array_view(format: TextureFormat, layers: u32) -> AttachmentView {
    let mut v = view(format);
    v.dimension = TextureViewDimension::D2Array;
    v.array_layer_count = layers;
    v
}

fn color(v: AttachmentView) -> RenderPassColorAttachment {
    RenderPassColorAttachment {
        view: v,
        depth_slice: None,
        resolve_target: None,
        load_op: LoadOp::Clear(Color::BLACK),
        store_op: StoreOp::Store,
    }
}

fn color_ops(
    v: AttachmentView,
    load_op: LoadOp<Color>,
    store_op: StoreOp,
) -> RenderPassColorAttachment {
    RenderPassColorAttachment {
        view: v,
        depth_slice: None,
        resolve_target: None,
        load_op,
        store_op,
    }
}

fn color_with_resolve(v: AttachmentView, resolve: AttachmentView) -> RenderPassColorAttachment {
    let mut attachment = color(v);
    attachment.resolve_target = Some(resolve);
    attachment
}

/// A depth-stencil attachment of a combined format: operational depth and
/// stencil channels.
fn ds_both(v: AttachmentView) -> RenderPassDepthStencilAttachment {
    RenderPassDepthStencilAttachment {
        view: v,
        depth: PassChannel::operational(LoadOp::Clear(Some(0.0)), StoreOp::Store),
        stencil: PassChannel::operational(LoadOp::Clear(Some(0)), StoreOp::Store),
    }
}

/// A depth-stencil attachment of a depth-only format.
fn ds_depth(v: AttachmentView) -> RenderPassDepthStencilAttachment {
    RenderPassDepthStencilAttachment {
        view: v,
        depth: PassChannel::operational(LoadOp::Clear(Some(0.0)), StoreOp::Store),
        stencil: PassChannel::read_only(),
    }
}

/// A depth-stencil attachment of a stencil-only format.
fn ds_stencil(v: AttachmentView) -> RenderPassDepthStencilAttachment {
    RenderPassDepthStencilAttachment {
        view: v,
        depth: PassChannel::read_only(),
        stencil: PassChannel::operational(LoadOp::Clear(Some(0)), StoreOp::Store),
    }
}

fn desc(
    colors: Vec<Option<RenderPassColorAttachment>>,
    depth_stencil: Option<RenderPassDepthStencilAttachment>,
) -> RenderPassDescriptor {
    RenderPassDescriptor {
        color_attachments: colors,
        depth_stencil_attachment: depth_stencil,
        multiview_mask: None,
    }
}

fn one_color(view: AttachmentView) -> RenderPassDescriptor {
    desc(vec![Some(color(view))], None)
}

fn ok(described: &RenderPassDescriptor, context: &PassValidationContext) -> RenderPassInfo {
    match validate_render_pass(described, context) {
        Ok(info) => info,
        Err(error) => panic!("expected Ok, got {error:?}"),
    }
}

fn err(described: &RenderPassDescriptor, context: &PassValidationContext) -> RenderPassError {
    match validate_render_pass(described, context) {
        Ok(info) => panic!("expected Err, got {info:?}"),
        Err(error) => error,
    }
}

fn color_err(error: ColorAttachmentError) -> RenderPassError {
    RenderPassError::ColorAttachment(error)
}

fn attachment_err(error: AttachmentError) -> RenderPassError {
    RenderPassError::InvalidAttachment(error)
}

fn color_location(index: usize) -> AttachmentErrorLocation {
    AttachmentErrorLocation::Color {
        index,
        resolve: false,
    }
}

fn resolve_location(index: usize) -> AttachmentErrorLocation {
    AttachmentErrorLocation::Color {
        index,
        resolve: true,
    }
}

/// Build a render-pass view validation context (for `validate_texture_view`).
fn view_ctx(features: Features) -> TextureViewValidationContext {
    TextureViewValidationContext {
        features,
        format_features: TextureFormatFeatures {
            allowed_usages: all_usages(),
            flags: all_flags(),
        },
    }
}

fn texture_2d(format: TextureFormat, usage: TextureUsages) -> TextureDescriptor {
    TextureDescriptor {
        size: ext(16, 16, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage,
        texture_binding_view_dimension: None,
    }
}

// ---------------------------------------------------------------------------
// Basic successful passes and resolved results
// ---------------------------------------------------------------------------

#[test]
fn single_color_attachment_is_valid() {
    let info = ok(&one_color(view(TextureFormat::Rgba8Unorm)), &ctx());
    assert_eq!(info.extent, ext(64, 64, 1));
    assert_eq!(info.sample_count, 1);
    assert_eq!(info.depth_stencil, None);
    assert!(!info.is_depth_read_only);
    assert!(!info.is_stencil_read_only);
    assert_eq!(info.detected_multiview_layer_count, None);
    assert_eq!(info.multiview_mask, None);
}

#[test]
fn single_color_attachment_accepts_all_load_and_store_ops() {
    let loads: [LoadOp<Color>; 3] = [
        LoadOp::Clear(Color::RED),
        LoadOp::Load,
        LoadOp::DontCare,
    ];
    let stores: [StoreOp; 2] = [StoreOp::Store, StoreOp::Discard];
    let mut i = 0;
    while i < loads.len() {
        let mut j = 0;
        while j < stores.len() {
            let described = desc(
                vec![Some(color_ops(
                    view(TextureFormat::Rgba8Unorm),
                    loads[i],
                    stores[j],
                ))],
                None,
            );
            let info = ok(&described, &ctx());
            assert_eq!(info.extent, ext(64, 64, 1));
            j += 1;
        }
        i += 1;
    }
}

#[test]
fn multiple_color_attachments_with_matching_extent_and_samples() {
    let described = desc(
        vec![
            Some(color(view(TextureFormat::Rgba8Unorm))),
            Some(color(view(TextureFormat::Rgba16Float))),
            Some(color(view(TextureFormat::R8Unorm))),
        ],
        None,
    );
    let info = ok(&described, &ctx());
    assert_eq!(info.extent, ext(64, 64, 1));
    assert_eq!(info.sample_count, 1);
}

#[test]
fn none_slots_are_skipped() {
    let described = desc(
        vec![
            None,
            Some(color(view(TextureFormat::Rgba8Unorm))),
            None,
            Some(color(view(TextureFormat::Rgba16Float))),
        ],
        None,
    );
    let info = ok(&described, &ctx());
    assert_eq!(info.extent, ext(64, 64, 1));
    assert_eq!(info.sample_count, 1);
}

#[test]
fn all_none_color_attachments_is_missing_attachments() {
    let described = desc(vec![None, None, None], None);
    assert_eq!(err(&described, &ctx()), RenderPassError::MissingAttachments);
}

#[test]
fn empty_descriptor_is_missing_attachments() {
    let described = RenderPassDescriptor::default();
    assert_eq!(err(&described, &ctx()), RenderPassError::MissingAttachments);
}

#[test]
fn depth_only_attachment_is_valid() {
    let described = desc(
        vec![],
        Some(ds_depth(view_ext(
            TextureFormat::Depth24Plus,
            ext(32, 32, 1),
        ))),
    );
    let info = ok(&described, &ctx());
    assert_eq!(info.extent, ext(32, 32, 1));
    assert_eq!(info.sample_count, 1);
    assert!(!info.is_depth_read_only);
    // A depth-only format has a read-only stencil channel upstream.
    assert!(info.is_stencil_read_only);
    let ds = info.depth_stencil.unwrap();
    assert_eq!(ds.format, TextureFormat::Depth24Plus);
    assert_eq!(
        ds.depth,
        ResolvedPassChannel::Operational(wgpu_rattle::pass::Operations {
            load: LoadOp::Clear(0.0),
            store: StoreOp::Store,
        })
    );
    assert_eq!(ds.stencil, ResolvedPassChannel::ReadOnly);
}

#[test]
fn stencil_only_attachment_is_valid() {
    let described = desc(
        vec![],
        Some(ds_stencil(view_ext(
            TextureFormat::Stencil8,
            ext(16, 16, 1),
        ))),
    );
    let info = ok(&described, &ctx());
    assert_eq!(info.extent, ext(16, 16, 1));
    // A stencil-only format has a read-only depth channel upstream.
    assert!(info.is_depth_read_only);
    assert!(!info.is_stencil_read_only);
    let ds = info.depth_stencil.unwrap();
    assert_eq!(ds.format, TextureFormat::Stencil8);
    assert_eq!(ds.depth, ResolvedPassChannel::ReadOnly);
    assert_eq!(
        ds.stencil.load_op(),
        LoadOp::Clear(0),
        "stencil Clear(Some(0)) is operational"
    );
}

#[test]
fn combined_depth_stencil_attachment_is_valid() {
    let mut attachment = ds_both(view_ext(
        TextureFormat::Depth24PlusStencil8,
        ext(32, 32, 1),
    ));
    attachment.depth = PassChannel::operational(LoadOp::Clear(Some(0.25)), StoreOp::Store);
    attachment.stencil = PassChannel::operational(LoadOp::Clear(Some(9)), StoreOp::Store);
    let described = desc(vec![], Some(attachment));
    let info = ok(&described, &ctx());
    assert_eq!(info.extent, ext(32, 32, 1));
    assert!(!info.is_depth_read_only);
    assert!(!info.is_stencil_read_only);
    let ds = info.depth_stencil.unwrap();
    assert_eq!(ds.format, TextureFormat::Depth24PlusStencil8);
    assert_eq!(ds.depth.clear_value(), 0.25);
    assert_eq!(ds.stencil.clear_value(), 9);
}

#[test]
fn depth_stencil_attachment_fixes_pass_extent_before_colors() {
    let ds = ds_both(view_ext(
        TextureFormat::Depth24PlusStencil8,
        ext(32, 32, 1),
    ));
    let described = desc(
        vec![
            Some(color(view_ext(TextureFormat::Rgba8Unorm, ext(32, 32, 1)))),
            Some(color(view_ext(TextureFormat::Rgba8Unorm, ext(16, 16, 1)))),
        ],
        Some(ds),
    );
    let info = ok(
        &desc(
            vec![Some(color(view_ext(
                TextureFormat::Rgba8Unorm,
                ext(32, 32, 1),
            )))],
            Some(ds_both(view_ext(
                TextureFormat::Depth24PlusStencil8,
                ext(32, 32, 1),
            ))),
        ),
        &ctx(),
    );
    assert_eq!(info.extent, ext(32, 32, 1));
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::AttachmentsDimensionMismatch {
            expected_location: color_location(0),
            expected_extent: ext(32, 32, 1),
            actual_location: color_location(1),
            actual_extent: ext(16, 16, 1),
        }
    );
}

#[test]
fn depth_stencil_only_pass_is_valid() {
    let described = desc(
        vec![],
        Some(ds_both(view_ext(
            TextureFormat::Depth24PlusStencil8,
            ext(8, 8, 1),
        ))),
    );
    let info = ok(&described, &ctx());
    assert_eq!(info.extent, ext(8, 8, 1));
    assert_eq!(info.sample_count, 1);
}

#[test]
fn read_only_depth_and_operational_stencil_is_valid() {
    let mut attachment = ds_both(view_ext(
        TextureFormat::Depth24PlusStencil8,
        ext(16, 16, 1),
    ));
    attachment.depth = PassChannel::read_only();
    let info = ok(&desc(vec![], Some(attachment)), &ctx());
    assert!(info.is_depth_read_only);
    assert!(!info.is_stencil_read_only);
    let ds = info.depth_stencil.unwrap();
    assert_eq!(ds.depth, ResolvedPassChannel::ReadOnly);
    assert!(!ds.stencil.is_read_only());
}

#[test]
fn operational_depth_and_read_only_stencil_is_valid() {
    let mut attachment = ds_both(view_ext(
        TextureFormat::Depth24PlusStencil8,
        ext(16, 16, 1),
    ));
    attachment.stencil = PassChannel::read_only();
    let info = ok(&desc(vec![], Some(attachment)), &ctx());
    assert!(!info.is_depth_read_only);
    assert!(info.is_stencil_read_only);
    let ds = info.depth_stencil.unwrap();
    assert!(!ds.depth.is_read_only());
    assert_eq!(ds.stencil, ResolvedPassChannel::ReadOnly);
}

#[test]
fn read_only_depth_and_read_only_stencil_is_valid() {
    let mut attachment = ds_both(view_ext(
        TextureFormat::Depth24PlusStencil8,
        ext(16, 16, 1),
    ));
    attachment.depth = PassChannel::read_only();
    attachment.stencil = PassChannel::read_only();
    let info = ok(&desc(vec![], Some(attachment)), &ctx());
    assert!(info.is_depth_read_only);
    assert!(info.is_stencil_read_only);
}

#[test]
fn resolve_target_is_valid() {
    let color_view = view_samples(TextureFormat::Rgba8Unorm, 4);
    let resolve_view = view_samples(TextureFormat::Rgba8Unorm, 1);
    let described = desc(
        vec![Some(color_with_resolve(color_view, resolve_view))],
        None,
    );
    let info = ok(&described, &ctx());
    assert_eq!(info.sample_count, 4);
    assert_eq!(info.extent, ext(64, 64, 1));
}

#[test]
fn multicolor_with_identical_formats_and_resolve_is_valid() {
    let described = desc(
        vec![
            Some(color_with_resolve(
                view_samples(TextureFormat::Rgba8Unorm, 4),
                view_samples(TextureFormat::Rgba8Unorm, 1),
            )),
            Some(color(view_samples(TextureFormat::Rgba8Unorm, 4))),
        ],
        None,
    );
    let info = ok(&described, &ctx());
    assert_eq!(info.sample_count, 4);
}

// ---------------------------------------------------------------------------
// Phase 1.1: maximum color attachment count
// ---------------------------------------------------------------------------

#[test]
fn max_color_attachments_boundary() {
    let mut context = ctx();
    context.limits.max_color_attachments = 2;

    // Two attachments with the same extent/sample count and cheap formats
    // (R8Unorm: 1 byte per sample each).
    let at_limit = desc(
        vec![
            Some(color(view(TextureFormat::R8Unorm))),
            Some(color(view(TextureFormat::R8Unorm))),
        ],
        None,
    );
    assert_eq!(ok(&at_limit, &context).sample_count, 1);

    let over_limit = desc(
        vec![
            Some(color(view(TextureFormat::R8Unorm))),
            Some(color(view(TextureFormat::R8Unorm))),
            Some(color(view(TextureFormat::R8Unorm))),
        ],
        None,
    );
    assert_eq!(
        err(&over_limit, &context),
        color_err(ColorAttachmentError::TooMany {
            given: 3,
            limit: 2,
        })
    );
}

#[test]
fn default_max_color_attachments_is_inclusive() {
    // Default `max_color_attachments` is 8. Eight R8Unorm attachments cost
    // 8 bytes per sample, under the default 32-byte limit.
    let mut colors: Vec<Option<RenderPassColorAttachment>> = Vec::new();
    let mut i = 0;
    while i < 8 {
        colors.push(Some(color(view(TextureFormat::R8Unorm))));
        i += 1;
    }
    let at_limit = desc(colors.clone(), None);
    assert_eq!(ok(&at_limit, &ctx()).sample_count, 1);

    colors.push(Some(color(view(TextureFormat::R8Unorm))));
    let over_limit = desc(colors, None);
    assert_eq!(
        err(&over_limit, &ctx()),
        color_err(ColorAttachmentError::TooMany {
            given: 9,
            limit: 8,
        })
    );
}

#[test]
fn none_slots_count_toward_max_color_attachments() {
    let mut context = ctx();
    context.limits.max_color_attachments = 2;
    let described = desc(
        vec![
            Some(color(view(TextureFormat::R8Unorm))),
            None,
            None,
        ],
        None,
    );
    assert_eq!(
        err(&described, &context),
        color_err(ColorAttachmentError::TooMany {
            given: 3,
            limit: 2,
        })
    );
}

#[test]
fn zero_color_attachment_limit_still_allows_no_colors() {
    let mut context = ctx();
    context.limits.max_color_attachments = 0;

    let empty = desc(vec![], None);
    assert_eq!(err(&empty, &context), RenderPassError::MissingAttachments);

    let ds_only = desc(
        vec![],
        Some(ds_both(view_ext(
            TextureFormat::Depth24PlusStencil8,
            ext(8, 8, 1),
        ))),
    );
    assert_eq!(ok(&ds_only, &context).extent, ext(8, 8, 1));

    let one_color = desc(vec![Some(color(view(TextureFormat::R8Unorm)))], None);
    assert_eq!(
        err(&one_color, &context),
        color_err(ColorAttachmentError::TooMany {
            given: 1,
            limit: 0,
        })
    );
}

#[test]
fn too_many_color_attachments_precedes_all_other_checks() {
    let mut context = ctx();
    context.limits.max_color_attachments = 1;
    context.strict_webgpu_compliance = true;

    // Two slots: an invalid transient op at index 0, a depth format used as
    // color at index 1, and an invalid depth-stencil format.
    let described = desc(
        vec![
            Some(color_ops(
                transient(view(TextureFormat::Rgba8Unorm)),
                LoadOp::Load,
                StoreOp::Store,
            )),
            Some(color(view(TextureFormat::Depth24Plus))),
        ],
        Some(ds_both(view(TextureFormat::Rgba8Unorm))),
    );
    assert_eq!(
        err(&described, &context),
        color_err(ColorAttachmentError::TooMany {
            given: 2,
            limit: 1,
        })
    );
}

// ---------------------------------------------------------------------------
// Phase 1.2: color attachment load/store ops
// ---------------------------------------------------------------------------

#[test]
fn color_dontcare_requires_non_strict_compliance() {
    let described = desc(
        vec![Some(color_ops(
            view(TextureFormat::Rgba8Unorm),
            LoadOp::DontCare,
            StoreOp::Store,
        ))],
        None,
    );
    assert_eq!(ok(&described, &ctx()).sample_count, 1);

    let mut strict = ctx();
    strict.strict_webgpu_compliance = true;
    assert_eq!(
        err(&described, &strict),
        color_err(ColorAttachmentError::LoadOpDontCareUnderStrictWebgpuCompliance)
    );
}

#[test]
fn color_load_and_clear_are_valid_under_strict_compliance() {
    let mut strict = ctx();
    strict.strict_webgpu_compliance = true;
    let loads: [LoadOp<Color>; 2] = [LoadOp::Load, LoadOp::Clear(Color::WHITE)];
    let mut i = 0;
    while i < loads.len() {
        let described = desc(
            vec![Some(color_ops(
                view(TextureFormat::Rgba8Unorm),
                loads[i],
                StoreOp::Store,
            ))],
            None,
        );
        assert_eq!(ok(&described, &strict).sample_count, 1);
        i += 1;
    }
}

#[test]
fn transient_color_attachment_accepts_clear_or_dontcare_with_discard() {
    let pairs: [(LoadOp<Color>, StoreOp); 2] = [
        (LoadOp::Clear(Color::BLACK), StoreOp::Discard),
        (LoadOp::DontCare, StoreOp::Discard),
    ];
    let mut i = 0;
    while i < pairs.len() {
        let described = desc(
            vec![Some(color_ops(
                transient(view(TextureFormat::Rgba8Unorm)),
                pairs[i].0,
                pairs[i].1,
            ))],
            None,
        );
        assert_eq!(ok(&described, &ctx()).sample_count, 1);
        i += 1;
    }
}

#[test]
fn transient_color_attachment_rejects_every_other_op_pair() {
    let pairs: [(LoadOp<Color>, StoreOp); 4] = [
        (LoadOp::Load, StoreOp::Store),
        (LoadOp::Load, StoreOp::Discard),
        (LoadOp::Clear(Color::BLACK), StoreOp::Store),
        (LoadOp::DontCare, StoreOp::Store),
    ];
    let mut i = 0;
    while i < pairs.len() {
        let described = desc(
            vec![Some(color_ops(
                transient(view(TextureFormat::Rgba8Unorm)),
                pairs[i].0,
                pairs[i].1,
            ))],
            None,
        );
        assert_eq!(
            err(&described, &ctx()),
            color_err(ColorAttachmentError::InvalidTransientAttachmentOp(pairs[i])),
            "pair {i}"
        );
        i += 1;
    }
}

#[test]
fn nontransient_color_attachment_allows_load_store_pairs() {
    let pairs: [(LoadOp<Color>, StoreOp); 3] = [
        (LoadOp::Load, StoreOp::Discard),
        (LoadOp::Load, StoreOp::Store),
        (LoadOp::DontCare, StoreOp::Discard),
    ];
    let mut i = 0;
    while i < pairs.len() {
        let described = desc(
            vec![Some(color_ops(
                view(TextureFormat::Rgba8Unorm),
                pairs[i].0,
                pairs[i].1,
            ))],
            None,
        );
        assert_eq!(ok(&described, &ctx()).sample_count, 1);
        i += 1;
    }
}

#[test]
fn strict_dontcare_precedes_transient_op_check() {
    let mut strict = ctx();
    strict.strict_webgpu_compliance = true;
    // DontCare + Store on a transient view is both a strict-compliance error
    // and an invalid transient pair; upstream checks strict compliance first.
    let described = desc(
        vec![Some(color_ops(
            transient(view(TextureFormat::Rgba8Unorm)),
            LoadOp::DontCare,
            StoreOp::Store,
        ))],
        None,
    );
    assert_eq!(
        err(&described, &strict),
        color_err(ColorAttachmentError::LoadOpDontCareUnderStrictWebgpuCompliance)
    );
}

#[test]
fn color_ops_checked_in_index_order() {
    let mut strict = ctx();
    strict.strict_webgpu_compliance = true;

    // Index 0 is a transient op error; index 1 is a strict DontCare error.
    let index_zero_invalid = desc(
        vec![
            Some(color_ops(
                transient(view(TextureFormat::Rgba8Unorm)),
                LoadOp::Load,
                StoreOp::Store,
            )),
            Some(color_ops(
                view(TextureFormat::Rgba8Unorm),
                LoadOp::DontCare,
                StoreOp::Store,
            )),
        ],
        None,
    );
    assert_eq!(
        err(&index_zero_invalid, &strict),
        color_err(ColorAttachmentError::InvalidTransientAttachmentOp((
            LoadOp::Load,
            StoreOp::Store,
        )))
    );

    // Index 0 is valid; index 1 is the transient op error.
    let index_one_invalid = desc(
        vec![
            Some(color(view(TextureFormat::Rgba8Unorm))),
            Some(color_ops(
                transient(view(TextureFormat::Rgba8Unorm)),
                LoadOp::Load,
                StoreOp::Store,
            )),
        ],
        None,
    );
    assert_eq!(
        err(&index_one_invalid, &ctx()),
        color_err(ColorAttachmentError::InvalidTransientAttachmentOp((
            LoadOp::Load,
            StoreOp::Store,
        )))
    );
}

#[test]
fn none_slots_are_skipped_by_color_op_checks() {
    let described = desc(
        vec![
            None,
            Some(color_ops(
                transient(view(TextureFormat::Rgba8Unorm)),
                LoadOp::Load,
                StoreOp::Store,
            )),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        color_err(ColorAttachmentError::InvalidTransientAttachmentOp((
            LoadOp::Load,
            StoreOp::Store,
        )))
    );
}

#[test]
fn color_ops_are_phase_one_and_precede_phase_two_errors() {
    // The color view is a depth format, not renderable, and has a wrong
    // sample count: all phase-2 errors, which must lose to the phase-1
    // transient op error.
    let mut bad_view = transient(view(TextureFormat::Depth24Plus));
    bad_view.sample_count = 4;
    bad_view.render_extent = Err(TextureViewNotRenderableReason::Usage(
        TextureUsages::COPY_SRC,
    ));
    let described = desc(
        vec![Some(color_ops(bad_view, LoadOp::Load, StoreOp::Store))],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        color_err(ColorAttachmentError::InvalidTransientAttachmentOp((
            LoadOp::Load,
            StoreOp::Store,
        )))
    );
}

// ---------------------------------------------------------------------------
// Phase 1.3a: depth-stencil attachment format
// ---------------------------------------------------------------------------

#[test]
fn depth_stencil_attachment_format_must_be_depth_or_stencil() {
    let formats = [
        TextureFormat::Rgba8Unorm,
        TextureFormat::Bgra8UnormSrgb,
        TextureFormat::R8Unorm,
        TextureFormat::NV12,
        TextureFormat::Bc1RgbaUnorm,
    ];
    let mut i = 0;
    while i < formats.len() {
        let described = desc(
            vec![],
            Some(ds_both(view_ext(formats[i], ext(8, 8, 1)))),
        );
        assert_eq!(
            err(&described, &ctx()),
            attachment_err(AttachmentError::InvalidDepthStencilAttachmentFormat(
                formats[i]
            )),
            "{:?}",
            formats[i]
        );
        i += 1;
    }
}

#[test]
fn depth_stencil_format_error_precedes_ops_and_renderability() {
    let mut bad = view_ext(TextureFormat::Rgba8Unorm, ext(8, 8, 1));
    bad.render_extent = Err(TextureViewNotRenderableReason::Dimension(
        TextureViewDimension::D1,
    ));
    let attachment = RenderPassDepthStencilAttachment {
        view: bad,
        // Also a read-only-with-load error and missing store.
        depth: PassChannel {
            load_op: Some(LoadOp::Load),
            store_op: None,
            read_only: true,
        },
        stencil: PassChannel::read_only(),
    };
    let described = desc(vec![], Some(attachment));
    assert_eq!(
        err(&described, &ctx()),
        attachment_err(AttachmentError::InvalidDepthStencilAttachmentFormat(
            TextureFormat::Rgba8Unorm
        ))
    );
}

#[test]
fn color_ops_precede_depth_stencil_format_error() {
    let described = desc(
        vec![Some(color_ops(
            transient(view(TextureFormat::Rgba8Unorm)),
            LoadOp::Load,
            StoreOp::Store,
        ))],
        Some(ds_both(view(TextureFormat::Rgba8Unorm))),
    );
    assert_eq!(
        err(&described, &ctx()),
        color_err(ColorAttachmentError::InvalidTransientAttachmentOp((
            LoadOp::Load,
            StoreOp::Store,
        )))
    );
}

// ---------------------------------------------------------------------------
// Phase 1.3b: depth channel resolution
// ---------------------------------------------------------------------------

#[test]
fn depth_clear_value_range_boundaries() {
    let accepted = [0.0f32, 1.0, 0.5, -0.0];
    let mut i = 0;
    while i < accepted.len() {
        let mut attachment = ds_depth(view_ext(
            TextureFormat::Depth24Plus,
            ext(8, 8, 1),
        ));
        attachment.depth =
            PassChannel::operational(LoadOp::Clear(Some(accepted[i])), StoreOp::Store);
        let info = ok(&desc(vec![], Some(attachment)), &ctx());
        assert_eq!(
            info.depth_stencil.unwrap().depth.clear_value(),
            accepted[i]
        );
        i += 1;
    }

    let rejected = [-0.0001f32, 1.0001, 2.0, 100.0, f32::INFINITY, f32::NEG_INFINITY];
    let mut i = 0;
    while i < rejected.len() {
        let mut attachment = ds_depth(view_ext(
            TextureFormat::Depth24Plus,
            ext(8, 8, 1),
        ));
        attachment.depth =
            PassChannel::operational(LoadOp::Clear(Some(rejected[i])), StoreOp::Store);
        assert_eq!(
            err(&desc(vec![], Some(attachment)), &ctx()),
            attachment_err(AttachmentError::ClearValueOutOfRange(rejected[i])),
            "value {}",
            rejected[i]
        );
        i += 1;
    }

    // NaN fails `(0.0..=1.0).contains` and cannot be compared with `==`.
    let mut attachment = ds_depth(view_ext(
        TextureFormat::Depth24Plus,
        ext(8, 8, 1),
    ));
    attachment.depth = PassChannel::operational(LoadOp::Clear(Some(f32::NAN)), StoreOp::Store);
    match err(&desc(vec![], Some(attachment)), &ctx()) {
        RenderPassError::InvalidAttachment(AttachmentError::ClearValueOutOfRange(value)) => {
            // NaN is the only value not equal to itself.
            assert!(value != value);
        }
        other => panic!("expected ClearValueOutOfRange(NaN), got {other:?}"),
    }
}

#[test]
fn depth_clear_none_is_no_clear_value_before_no_store() {
    // `LoadOp::Clear(Some(_))` with no store is NoStore...
    let mut missing_store = ds_depth(view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1)));
    missing_store.depth =
        PassChannel::operational(LoadOp::Clear(Some(0.5)), StoreOp::Store);
    missing_store.depth.store_op = None;
    assert_eq!(
        err(&desc(vec![], Some(missing_store)), &ctx()),
        attachment_err(AttachmentError::NoStore)
    );

    // ...but Clear(None) is rejected before checking the store op.
    let mut no_clear = ds_depth(view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1)));
    no_clear.depth = PassChannel::operational(LoadOp::Clear(None), StoreOp::Store);
    no_clear.depth.store_op = None;
    assert_eq!(
        err(&desc(vec![], Some(no_clear)), &ctx()),
        attachment_err(AttachmentError::NoClearValue)
    );
}

#[test]
fn operational_depth_channel_requires_load_then_store() {
    // Missing load (store supplied): NoLoad.
    let mut missing_load = ds_depth(view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1)));
    missing_load.depth = PassChannel {
        load_op: None,
        store_op: Some(StoreOp::Store),
        read_only: false,
    };
    assert_eq!(
        err(&desc(vec![], Some(missing_load)), &ctx()),
        attachment_err(AttachmentError::NoLoad)
    );

    // Both missing: still NoLoad.
    let mut neither = ds_depth(view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1)));
    neither.depth = PassChannel {
        load_op: None,
        store_op: None,
        read_only: false,
    };
    assert_eq!(
        err(&desc(vec![], Some(neither)), &ctx()),
        attachment_err(AttachmentError::NoLoad)
    );

    // Load supplied, store missing: NoStore.
    let mut missing_store = ds_depth(view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1)));
    missing_store.depth = PassChannel {
        load_op: Some(LoadOp::Load),
        store_op: None,
        read_only: false,
    };
    assert_eq!(
        err(&desc(vec![], Some(missing_store)), &ctx()),
        attachment_err(AttachmentError::NoStore)
    );
}

#[test]
fn depth_dontcare_requires_non_strict_compliance() {
    let mut attachment = ds_depth(view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1)));
    attachment.depth = PassChannel::operational(LoadOp::DontCare, StoreOp::Store);
    assert_eq!(ok(&desc(vec![], Some(attachment)), &ctx()).sample_count, 1);

    let mut strict = ctx();
    strict.strict_webgpu_compliance = true;
    assert_eq!(
        err(&desc(vec![], Some(attachment)), &strict),
        attachment_err(AttachmentError::LoadOpDontCareUnderStrictWebgpuCompliance)
    );
}

#[test]
fn read_only_depth_channel_rejects_ops() {
    let mut with_load = ds_depth(view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1)));
    with_load.depth = PassChannel {
        load_op: Some(LoadOp::Load),
        store_op: None,
        read_only: true,
    };
    assert_eq!(
        err(&desc(vec![], Some(with_load)), &ctx()),
        attachment_err(AttachmentError::ReadOnlyWithLoad)
    );

    let mut with_store = ds_depth(view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1)));
    with_store.depth = PassChannel {
        load_op: None,
        store_op: Some(StoreOp::Store),
        read_only: true,
    };
    assert_eq!(
        err(&desc(vec![], Some(with_store)), &ctx()),
        attachment_err(AttachmentError::ReadOnlyWithStore)
    );

    // Load is checked before store.
    let mut with_both = ds_depth(view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1)));
    with_both.depth = PassChannel {
        load_op: Some(LoadOp::Load),
        store_op: Some(StoreOp::Store),
        read_only: true,
    };
    assert_eq!(
        err(&desc(vec![], Some(with_both)), &ctx()),
        attachment_err(AttachmentError::ReadOnlyWithLoad)
    );
}

#[test]
fn depth_ops_without_depth_aspect_are_rejected() {
    let mut with_load = ds_stencil(view_ext(TextureFormat::Stencil8, ext(8, 8, 1)));
    with_load.depth = PassChannel {
        load_op: Some(LoadOp::Load),
        store_op: None,
        read_only: false,
    };
    assert_eq!(
        err(&desc(vec![], Some(with_load)), &ctx()),
        attachment_err(AttachmentError::DepthOpsWithoutAspect {
            format: TextureFormat::Stencil8,
            ops: (Some(LoadOp::Load), None),
        })
    );

    let mut with_store = ds_stencil(view_ext(TextureFormat::Stencil8, ext(8, 8, 1)));
    with_store.depth = PassChannel {
        load_op: None,
        store_op: Some(StoreOp::Discard),
        read_only: false,
    };
    assert_eq!(
        err(&desc(vec![], Some(with_store)), &ctx()),
        attachment_err(AttachmentError::DepthOpsWithoutAspect {
            format: TextureFormat::Stencil8,
            ops: (None, Some(StoreOp::Discard)),
        })
    );

    // No depth ops at all: a stencil-only attachment is fine with a
    // read-only depth channel (and also with an operational flags-free
    // channel, which is `read_only: false` but both ops absent -> read-only
    // in the aspect-presence branch).
    let mut neither = ds_stencil(view_ext(TextureFormat::Stencil8, ext(8, 8, 1)));
    neither.depth = PassChannel {
        load_op: None,
        store_op: None,
        read_only: true,
    };
    assert!(ok(&desc(vec![], Some(neither)), &ctx()).is_depth_read_only);
}

#[test]
fn stencil_ops_without_stencil_aspect_are_rejected() {
    let mut with_load = ds_depth(view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1)));
    with_load.stencil = PassChannel {
        load_op: Some(LoadOp::Load),
        store_op: None,
        read_only: false,
    };
    assert_eq!(
        err(&desc(vec![], Some(with_load)), &ctx()),
        attachment_err(AttachmentError::StencilOpsWithoutAspect {
            format: TextureFormat::Depth24Plus,
            ops: (Some(LoadOp::Load), None),
        })
    );

    let mut with_store = ds_depth(view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1)));
    with_store.stencil = PassChannel {
        load_op: None,
        store_op: Some(StoreOp::Store),
        read_only: false,
    };
    assert_eq!(
        err(&desc(vec![], Some(with_store)), &ctx()),
        attachment_err(AttachmentError::StencilOpsWithoutAspect {
            format: TextureFormat::Depth24Plus,
            ops: (None, Some(StoreOp::Store)),
        })
    );
}

#[test]
fn depth_resolve_precedes_stencil_resolve() {
    // Depth Clear(None) is NoClearValue; stencil is also invalid (NoLoad).
    // The depth error must win.
    let mut attachment = ds_both(view_ext(
        TextureFormat::Depth24PlusStencil8,
        ext(8, 8, 1),
    ));
    attachment.depth = PassChannel::operational(LoadOp::Clear(None), StoreOp::Store);
    attachment.stencil = PassChannel {
        load_op: None,
        store_op: None,
        read_only: false,
    };
    assert_eq!(
        err(&desc(vec![], Some(attachment)), &ctx()),
        attachment_err(AttachmentError::NoClearValue)
    );

    // Depth resolves, then stencil Clear(None) is valid (clears to 0).
    let mut attachment = ds_both(view_ext(
        TextureFormat::Depth24PlusStencil8,
        ext(8, 8, 1),
    ));
    attachment.stencil = PassChannel::operational(LoadOp::Clear(None), StoreOp::Store);
    let info = ok(&desc(vec![], Some(attachment)), &ctx());
    assert_eq!(info.depth_stencil.unwrap().stencil.clear_value(), 0);
}

#[test]
fn depth_without_aspect_error_precedes_stencil_resolve() {
    let mut attachment = ds_stencil(view_ext(TextureFormat::Stencil8, ext(8, 8, 1)));
    attachment.depth = PassChannel {
        load_op: Some(LoadOp::Load),
        store_op: None,
        read_only: false,
    };
    attachment.stencil = PassChannel {
        load_op: None,
        store_op: None,
        read_only: false,
    };
    assert_eq!(
        err(&desc(vec![], Some(attachment)), &ctx()),
        attachment_err(AttachmentError::DepthOpsWithoutAspect {
            format: TextureFormat::Stencil8,
            ops: (Some(LoadOp::Load), None),
        })
    );
}

#[test]
fn stencil_without_aspect_error_precedes_stencil_resolve_but_follows_depth() {
    // Depth is invalid (NoLoad) and stencil has ops on a depth-only format:
    // the depth resolve error comes first.
    let mut attachment = ds_depth(view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1)));
    attachment.depth = PassChannel {
        load_op: None,
        store_op: Some(StoreOp::Store),
        read_only: false,
    };
    attachment.stencil = PassChannel {
        load_op: Some(LoadOp::Load),
        store_op: None,
        read_only: false,
    };
    assert_eq!(
        err(&desc(vec![], Some(attachment)), &ctx()),
        attachment_err(AttachmentError::NoLoad)
    );

    // With a valid depth channel, the stencil ops-without-aspect error fires.
    let mut attachment = ds_depth(view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1)));
    attachment.stencil = PassChannel {
        load_op: Some(LoadOp::Load),
        store_op: None,
        read_only: false,
    };
    assert_eq!(
        err(&desc(vec![], Some(attachment)), &ctx()),
        attachment_err(AttachmentError::StencilOpsWithoutAspect {
            format: TextureFormat::Depth24Plus,
            ops: (Some(LoadOp::Load), None),
        })
    );
}

// ---------------------------------------------------------------------------
// Phase 1.3c: stencil channel resolution
// ---------------------------------------------------------------------------

#[test]
fn stencil_clear_values_are_masked_to_eight_bits() {
    // Stencil8 and the stencil aspect of Depth24PlusStencil8 both resolve to
    // an 8-bit stencil format. `convert_stencil_value` masks with & 255.
    let cases: [(u32, u32); 5] = [
        (0, 0),
        (7, 7),
        (255, 255),
        (256, 0),
        (300, 44),
    ];
    let mut i = 0;
    while i < cases.len() {
        let mut attachment = ds_stencil(view_ext(TextureFormat::Stencil8, ext(8, 8, 1)));
        attachment.stencil =
            PassChannel::operational(LoadOp::Clear(Some(cases[i].0)), StoreOp::Store);
        let info = ok(&desc(vec![], Some(attachment)), &ctx());
        assert_eq!(
            info.depth_stencil.unwrap().stencil.clear_value(),
            cases[i].1,
            "stencil8 clear {}",
            cases[i].0
        );
        i += 1;
    }

    let mut attachment = ds_both(view_ext(
        TextureFormat::Depth24PlusStencil8,
        ext(8, 8, 1),
    ));
    attachment.stencil = PassChannel::operational(LoadOp::Clear(Some(u32::MAX)), StoreOp::Store);
    assert_eq!(
        ok(&desc(vec![], Some(attachment)), &ctx())
            .depth_stencil
            .unwrap()
            .stencil
            .clear_value(),
        255
    );

    let mut attachment = ds_both(view_ext(
        TextureFormat::Depth24PlusStencil8,
        ext(8, 8, 1),
    ));
    attachment.stencil = PassChannel::operational(LoadOp::Clear(None), StoreOp::Store);
    assert_eq!(
        ok(&desc(vec![], Some(attachment)), &ctx())
            .depth_stencil
            .unwrap()
            .stencil
            .clear_value(),
        0
    );
}

#[test]
fn stencil_clear_value_is_not_range_checked() {
    // Upstream's stencil clear handler never errors; it masks instead.
    let mut attachment = ds_stencil(view_ext(TextureFormat::Stencil8, ext(8, 8, 1)));
    attachment.stencil = PassChannel::operational(LoadOp::Clear(Some(1000)), StoreOp::Store);
    let info = ok(&desc(vec![], Some(attachment)), &ctx());
    assert_eq!(info.depth_stencil.unwrap().stencil.clear_value(), 1000 & 255);
}

#[test]
fn operational_stencil_channel_requires_load_then_store() {
    let mut missing_load = ds_stencil(view_ext(TextureFormat::Stencil8, ext(8, 8, 1)));
    missing_load.stencil = PassChannel {
        load_op: None,
        store_op: Some(StoreOp::Store),
        read_only: false,
    };
    assert_eq!(
        err(&desc(vec![], Some(missing_load)), &ctx()),
        attachment_err(AttachmentError::NoLoad)
    );

    let mut missing_store = ds_stencil(view_ext(TextureFormat::Stencil8, ext(8, 8, 1)));
    missing_store.stencil = PassChannel {
        load_op: Some(LoadOp::Clear(Some(0))),
        store_op: None,
        read_only: false,
    };
    assert_eq!(
        err(&desc(vec![], Some(missing_store)), &ctx()),
        attachment_err(AttachmentError::NoStore)
    );
}

#[test]
fn stencil_dontcare_requires_non_strict_compliance() {
    let mut attachment = ds_stencil(view_ext(TextureFormat::Stencil8, ext(8, 8, 1)));
    attachment.stencil = PassChannel::operational(LoadOp::DontCare, StoreOp::Store);
    assert_eq!(ok(&desc(vec![], Some(attachment)), &ctx()).sample_count, 1);

    let mut strict = ctx();
    strict.strict_webgpu_compliance = true;
    assert_eq!(
        err(&desc(vec![], Some(attachment)), &strict),
        attachment_err(AttachmentError::LoadOpDontCareUnderStrictWebgpuCompliance)
    );
}

#[test]
fn read_only_stencil_channel_rejects_ops() {
    let mut with_load = ds_stencil(view_ext(TextureFormat::Stencil8, ext(8, 8, 1)));
    with_load.stencil = PassChannel {
        load_op: Some(LoadOp::Load),
        store_op: None,
        read_only: true,
    };
    assert_eq!(
        err(&desc(vec![], Some(with_load)), &ctx()),
        attachment_err(AttachmentError::ReadOnlyWithLoad)
    );

    let mut with_store = ds_stencil(view_ext(TextureFormat::Stencil8, ext(8, 8, 1)));
    with_store.stencil = PassChannel {
        load_op: None,
        store_op: Some(StoreOp::Discard),
        read_only: true,
    };
    assert_eq!(
        err(&desc(vec![], Some(with_store)), &ctx()),
        attachment_err(AttachmentError::ReadOnlyWithStore)
    );
}

#[test]
fn stencil_without_aspect_ignores_a_read_only_channel() {
    // Depth-only format with `read_only: true`, no ops: valid, stencil
    // channel resolves to ReadOnly.
    let described = desc(
        vec![],
        Some(RenderPassDepthStencilAttachment {
            view: view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1)),
            depth: PassChannel::operational(LoadOp::Load, StoreOp::Store),
            stencil: PassChannel::read_only(),
        }),
    );
    let info = ok(&described, &ctx());
    assert!(info.is_stencil_read_only);
    assert_eq!(
        info.depth_stencil.unwrap().stencil,
        ResolvedPassChannel::ReadOnly
    );
}

// ---------------------------------------------------------------------------
// Phase 1.3d: transient depth-stencil attachments
// ---------------------------------------------------------------------------

#[test]
fn transient_depth_attachment_accepts_clear_or_dontcare_with_discard() {
    let pairs: [(LoadOp<Option<f32>>, StoreOp); 2] = [
        (LoadOp::Clear(Some(0.5)), StoreOp::Discard),
        (LoadOp::DontCare, StoreOp::Discard),
    ];
    let mut i = 0;
    while i < pairs.len() {
        let mut attachment = ds_depth(transient(view_ext(
            TextureFormat::Depth24Plus,
            ext(8, 8, 1),
        )));
        attachment.depth = PassChannel::operational(pairs[i].0, pairs[i].1);
        assert_eq!(ok(&desc(vec![], Some(attachment)), &ctx()).sample_count, 1);
        i += 1;
    }
}

#[test]
fn transient_depth_attachment_rejects_every_other_op_pair() {
    let pairs: [(LoadOp<Option<f32>>, StoreOp); 4] = [
        (LoadOp::Load, StoreOp::Discard),
        (LoadOp::Load, StoreOp::Store),
        (LoadOp::Clear(Some(0.5)), StoreOp::Store),
        (LoadOp::DontCare, StoreOp::Store),
    ];
    let mut i = 0;
    while i < pairs.len() {
        let mut attachment = ds_depth(transient(view_ext(
            TextureFormat::Depth24Plus,
            ext(8, 8, 1),
        )));
        attachment.depth = PassChannel::operational(pairs[i].0, pairs[i].1);
        assert_eq!(
            err(&desc(vec![], Some(attachment)), &ctx()),
            attachment_err(AttachmentError::InvalidTransientDepthAttachmentOps(
                pairs[i]
            )),
            "pair {i}"
        );
        i += 1;
    }

    // `LoadOp::Clear(_)` matches regardless of the inner option: Clear(None)
    // passes the transient pair check and fails later at resolve.
    let mut attachment = ds_depth(transient(view_ext(
        TextureFormat::Depth24Plus,
        ext(8, 8, 1),
    )));
    attachment.depth = PassChannel::operational(LoadOp::Clear(None), StoreOp::Discard);
    assert_eq!(
        err(&desc(vec![], Some(attachment)), &ctx()),
        attachment_err(AttachmentError::NoClearValue)
    );
}

#[test]
fn transient_read_only_depth_channel_is_rejected() {
    let mut attachment = ds_depth(transient(view_ext(
        TextureFormat::Depth24Plus,
        ext(8, 8, 1),
    )));
    attachment.depth = PassChannel::read_only();
    assert_eq!(
        err(&desc(vec![], Some(attachment)), &ctx()),
        attachment_err(AttachmentError::ReadOnlyTransientDepthAttachment)
    );

    // Only one op supplied, read_only true -> still the transient read-only
    // error (upstream's `PassChannel { read_only: true, .. }` arm).
    let mut only_load = ds_depth(transient(view_ext(
        TextureFormat::Depth24Plus,
        ext(8, 8, 1),
    )));
    only_load.depth = PassChannel {
        load_op: Some(LoadOp::Load),
        store_op: None,
        read_only: true,
    };
    assert_eq!(
        err(&desc(vec![], Some(only_load)), &ctx()),
        attachment_err(AttachmentError::ReadOnlyTransientDepthAttachment)
    );
}

#[test]
fn transient_read_only_depth_with_both_ops_falls_through_to_resolve() {
    // Upstream's first match arm (`load_op: Some, store_op: Some`) runs even
    // for read_only channels. With a valid transient pair it falls through
    // to `resolve`, which reports ReadOnlyWithLoad.
    let mut attachment = ds_depth(transient(view_ext(
        TextureFormat::Depth24Plus,
        ext(8, 8, 1),
    )));
    attachment.depth = PassChannel {
        load_op: Some(LoadOp::Clear(Some(0.5))),
        store_op: Some(StoreOp::Discard),
        read_only: true,
    };
    assert_eq!(
        err(&desc(vec![], Some(attachment)), &ctx()),
        attachment_err(AttachmentError::ReadOnlyWithLoad)
    );

    // With an invalid transient pair, the transient error wins.
    let mut invalid_pair = ds_depth(transient(view_ext(
        TextureFormat::Depth24Plus,
        ext(8, 8, 1),
    )));
    invalid_pair.depth = PassChannel {
        load_op: Some(LoadOp::Load),
        store_op: Some(StoreOp::Discard),
        read_only: true,
    };
    assert_eq!(
        err(&desc(vec![], Some(invalid_pair)), &ctx()),
        attachment_err(AttachmentError::InvalidTransientDepthAttachmentOps((
            LoadOp::Load,
            StoreOp::Discard,
        )))
    );
}

#[test]
fn transient_stencil_attachment_checks() {
    let mut valid = ds_stencil(transient(view_ext(
        TextureFormat::Stencil8,
        ext(8, 8, 1),
    )));
    valid.stencil = PassChannel::operational(LoadOp::Clear(Some(3)), StoreOp::Discard);
    assert_eq!(ok(&desc(vec![], Some(valid)), &ctx()).sample_count, 1);

    let mut invalid = ds_stencil(transient(view_ext(
        TextureFormat::Stencil8,
        ext(8, 8, 1),
    )));
    invalid.stencil = PassChannel::operational(LoadOp::Load, StoreOp::Discard);
    assert_eq!(
        err(&desc(vec![], Some(invalid)), &ctx()),
        attachment_err(AttachmentError::InvalidTransientStencilAttachmentOps((
            LoadOp::Load,
            StoreOp::Discard,
        )))
    );

    let mut read_only = ds_stencil(transient(view_ext(
        TextureFormat::Stencil8,
        ext(8, 8, 1),
    )));
    read_only.stencil = PassChannel::read_only();
    assert_eq!(
        err(&desc(vec![], Some(read_only)), &ctx()),
        attachment_err(AttachmentError::ReadOnlyTransientStencilAttachment)
    );

    // Both ops with a valid pair on a read_only stencil channel fall through
    // to resolve: ReadOnlyWithLoad.
    let mut read_only_both = ds_stencil(transient(view_ext(
        TextureFormat::Stencil8,
        ext(8, 8, 1),
    )));
    read_only_both.stencil = PassChannel {
        load_op: Some(LoadOp::Clear(Some(1))),
        store_op: Some(StoreOp::Discard),
        read_only: true,
    };
    assert_eq!(
        err(&desc(vec![], Some(read_only_both)), &ctx()),
        attachment_err(AttachmentError::ReadOnlyWithLoad)
    );
}

#[test]
fn transient_depth_checks_precede_stencil_checks_and_resolve() {
    let mut attachment = ds_both(transient(view_ext(
        TextureFormat::Depth24PlusStencil8,
        ext(8, 8, 1),
    )));
    attachment.depth = PassChannel::operational(LoadOp::Load, StoreOp::Discard);
    attachment.stencil = PassChannel::read_only();
    assert_eq!(
        err(&desc(vec![], Some(attachment)), &ctx()),
        attachment_err(AttachmentError::InvalidTransientDepthAttachmentOps((
            LoadOp::Load,
            StoreOp::Discard,
        )))
    );

    let mut attachment = ds_both(transient(view_ext(
        TextureFormat::Depth24PlusStencil8,
        ext(8, 8, 1),
    )));
    attachment.depth = PassChannel::read_only();
    attachment.stencil = PassChannel::operational(LoadOp::Load, StoreOp::Discard);
    assert_eq!(
        err(&desc(vec![], Some(attachment)), &ctx()),
        attachment_err(AttachmentError::ReadOnlyTransientDepthAttachment)
    );
}

#[test]
fn transient_stencil_checks_precede_ds_resolve() {
    let mut attachment = ds_both(transient(view_ext(
        TextureFormat::Depth24PlusStencil8,
        ext(8, 8, 1),
    )));
    // A valid transient depth pair, so only the stencil op pair is bad.
    attachment.depth = PassChannel::operational(LoadOp::Clear(Some(0.0)), StoreOp::Discard);
    attachment.stencil = PassChannel::operational(LoadOp::Load, StoreOp::Discard);
    assert_eq!(
        err(&desc(vec![], Some(attachment)), &ctx()),
        attachment_err(AttachmentError::InvalidTransientStencilAttachmentOps((
            LoadOp::Load,
            StoreOp::Discard,
        )))
    );
}

#[test]
fn transient_depth_stencil_valid_ops_resolve_and_store_masked_clear() {
    let mut attachment = ds_both(transient(view_ext(
        TextureFormat::Depth24PlusStencil8,
        ext(8, 8, 1),
    )));
    attachment.depth = PassChannel::operational(LoadOp::Clear(Some(0.5)), StoreOp::Discard);
    attachment.stencil = PassChannel::operational(LoadOp::Clear(Some(300)), StoreOp::Discard);
    let info = ok(&desc(vec![], Some(attachment)), &ctx());
    let ds = info.depth_stencil.unwrap();
    assert_eq!(ds.depth.clear_value(), 0.5);
    assert_eq!(ds.stencil.clear_value(), 44);
    assert_eq!(ds.depth.store_op(), StoreOp::Discard);
}

#[test]
fn transient_dontcare_still_hits_strict_compliance_at_resolve() {
    // The transient check accepts (DontCare, Discard); the resolve step then
    // rejects DontCare under strict compliance.
    let mut strict = ctx();
    strict.strict_webgpu_compliance = true;
    let mut attachment = ds_depth(transient(view_ext(
        TextureFormat::Depth24Plus,
        ext(8, 8, 1),
    )));
    attachment.depth = PassChannel::operational(LoadOp::DontCare, StoreOp::Discard);
    assert_eq!(
        err(&desc(vec![], Some(attachment)), &strict),
        attachment_err(AttachmentError::LoadOpDontCareUnderStrictWebgpuCompliance)
    );
}

#[test]
fn phase_one_ds_ops_precede_phase_two_ds_renderability() {
    let mut bad_view = view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1));
    bad_view.render_extent = Err(TextureViewNotRenderableReason::Usage(
        TextureUsages::COPY_SRC,
    ));
    let mut attachment = ds_depth(bad_view);
    attachment.depth = PassChannel {
        load_op: None,
        store_op: Some(StoreOp::Store),
        read_only: false,
    };
    assert_eq!(
        err(&desc(vec![], Some(attachment)), &ctx()),
        attachment_err(AttachmentError::NoLoad)
    );
}

#[test]
fn phase_one_ds_ops_precede_phase_two_color_errors() {
    // A depth-stencil NoLoad error (phase 1) beats an invalid depth format
    // used as a color attachment (phase 2).
    let mut attachment = ds_depth(view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1)));
    attachment.depth = PassChannel {
        load_op: None,
        store_op: Some(StoreOp::Store),
        read_only: false,
    };
    let described = desc(
        vec![Some(color(view(TextureFormat::Depth24Plus)))],
        Some(attachment),
    );
    assert_eq!(
        err(&described, &ctx()),
        attachment_err(AttachmentError::NoLoad)
    );
}

// ---------------------------------------------------------------------------
// Phase 2: view renderability
// ---------------------------------------------------------------------------

fn non_identity_swizzle() -> TextureComponentSwizzle {
    TextureComponentSwizzle {
        r: ComponentSwizzle::Zero,
        ..TextureComponentSwizzle::default()
    }
}

#[test]
fn color_view_not_renderable_reasons_are_forwarded() {
    let swizzle = non_identity_swizzle();

    // (reason, view) pairs, one per `TextureViewNotRenderableReason` variant.
    let mut cases: Vec<(
        TextureViewNotRenderableReason,
        AttachmentView,
    )> = Vec::new();

    let mut v = view(TextureFormat::Rgba8Unorm);
    v.render_extent = Err(TextureViewNotRenderableReason::Usage(
        TextureUsages::COPY_SRC,
    ));
    cases.push((TextureViewNotRenderableReason::Usage(TextureUsages::COPY_SRC), v));

    let mut v = view(TextureFormat::Rgba8Unorm);
    v.render_extent = Err(TextureViewNotRenderableReason::Dimension(
        TextureViewDimension::D1,
    ));
    cases.push((
        TextureViewNotRenderableReason::Dimension(TextureViewDimension::D1),
        v,
    ));

    let mut v = view(TextureFormat::Rgba8Unorm);
    v.render_extent = Err(TextureViewNotRenderableReason::MipLevelCount(2));
    cases.push((TextureViewNotRenderableReason::MipLevelCount(2), v));

    let mut v = view(TextureFormat::Rgba8Unorm);
    v.render_extent = Err(TextureViewNotRenderableReason::ArrayLayerCount(2));
    cases.push((TextureViewNotRenderableReason::ArrayLayerCount(2), v));

    let mut v = view(TextureFormat::Rgba8Unorm);
    v.aspects = FormatAspects::empty();
    v.render_extent = Err(TextureViewNotRenderableReason::Aspects(
        FormatAspects::empty(),
    ));
    cases.push((
        TextureViewNotRenderableReason::Aspects(FormatAspects::empty()),
        v,
    ));

    let mut v = view(TextureFormat::Rgba8Unorm);
    v.render_extent = Err(TextureViewNotRenderableReason::Swizzle(swizzle));
    cases.push((TextureViewNotRenderableReason::Swizzle(swizzle), v));

    let mut i = 0;
    while i < cases.len() {
        let described = one_color(cases[i].1);
        assert_eq!(
            err(&described, &ctx()),
            RenderPassError::TextureViewIsNotRenderable {
                location: color_location(0),
                reason: cases[i].0,
            },
            "case {i}"
        );
        i += 1;
    }
}

#[test]
fn depth_stencil_view_not_renderable_uses_depth_location() {
    let mut v = view(TextureFormat::Depth24Plus);
    v.render_extent = Err(TextureViewNotRenderableReason::MipLevelCount(2));
    let described = desc(vec![], Some(ds_depth(v)));
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: AttachmentErrorLocation::Depth,
            reason: TextureViewNotRenderableReason::MipLevelCount(2),
        }
    );
}

#[test]
fn resolve_view_not_renderable_uses_resolve_location() {
    let color_view = view_samples(TextureFormat::Rgba8Unorm, 4);
    let mut resolve_view = view_samples(TextureFormat::Rgba8Unorm, 1);
    resolve_view.render_extent = Err(TextureViewNotRenderableReason::MipLevelCount(2));
    let described = desc(
        vec![Some(color_with_resolve(color_view, resolve_view))],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: resolve_location(0),
            reason: TextureViewNotRenderableReason::MipLevelCount(2),
        }
    );
}

#[test]
fn resolve_view_not_renderable_aspects_and_swizzle_reasons() {
    let swizzle = non_identity_swizzle();

    let color_view = view_samples(TextureFormat::Rgba8Unorm, 4);
    let mut resolve_view = view_samples(TextureFormat::Rgba8Unorm, 1);
    resolve_view.aspects = FormatAspects::empty();
    resolve_view.render_extent = Err(TextureViewNotRenderableReason::Aspects(
        FormatAspects::empty(),
    ));
    let described = desc(
        vec![Some(color_with_resolve(color_view, resolve_view))],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: resolve_location(0),
            reason: TextureViewNotRenderableReason::Aspects(FormatAspects::empty()),
        }
    );

    let mut resolve_view = view_samples(TextureFormat::Rgba8Unorm, 1);
    resolve_view.render_extent = Err(TextureViewNotRenderableReason::Swizzle(swizzle));
    let described = desc(
        vec![Some(color_with_resolve(color_view, resolve_view))],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: resolve_location(0),
            reason: TextureViewNotRenderableReason::Swizzle(swizzle),
        }
    );

    let mut resolve_view = view_samples(TextureFormat::Rgba8Unorm, 1);
    resolve_view.render_extent = Err(TextureViewNotRenderableReason::ArrayLayerCount(2));
    let described = desc(
        vec![Some(color_with_resolve(color_view, resolve_view))],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: resolve_location(0),
            reason: TextureViewNotRenderableReason::ArrayLayerCount(2),
        }
    );
}

#[test]
fn renderability_precedes_extent_and_sample_count_checks() {
    let color0 = view_samples(TextureFormat::Rgba8Unorm, 1);
    let mut color1 = view_ext(TextureFormat::Rgba8Unorm, ext(32, 32, 1));
    color1.sample_count = 4;
    color1.render_extent = Err(TextureViewNotRenderableReason::Dimension(
        TextureViewDimension::D1,
    ));
    let described = desc(
        vec![Some(color(color0)), Some(color(color1))],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: color_location(1),
            reason: TextureViewNotRenderableReason::Dimension(TextureViewDimension::D1),
        }
    );
}

#[test]
fn renderability_precedes_color_format_check() {
    // A D3 depth-format view with a bad render extent: upstream `add_view`
    // checks renderability before the color-aspect check.
    let mut v = d3_view(TextureFormat::Depth24Plus, 2);
    v.render_extent = Err(TextureViewNotRenderableReason::MipLevelCount(2));
    let described = one_color(v);
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: color_location(0),
            reason: TextureViewNotRenderableReason::MipLevelCount(2),
        }
    );
}

#[test]
fn resolve_renderability_precedes_sample_count_and_format() {
    let color_view = view_samples(TextureFormat::Rgba8Unorm, 4);
    let mut resolve_view = view_samples(TextureFormat::Bgra8Unorm, 4);
    resolve_view.render_extent = Err(TextureViewNotRenderableReason::MipLevelCount(2));
    let described = desc(
        vec![Some(color_with_resolve(color_view, resolve_view))],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: resolve_location(0),
            reason: TextureViewNotRenderableReason::MipLevelCount(2),
        }
    );
}

#[test]
fn depth_stencil_renderability_precedes_color_checks() {
    let mut ds_view = view_ext(TextureFormat::Depth24Plus, ext(8, 8, 1));
    ds_view.render_extent = Err(TextureViewNotRenderableReason::Dimension(
        TextureViewDimension::D1,
    ));
    let described = desc(
        vec![Some(color(view(TextureFormat::Depth24Plus)))],
        Some(ds_depth(ds_view)),
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: AttachmentErrorLocation::Depth,
            reason: TextureViewNotRenderableReason::Dimension(TextureViewDimension::D1),
        }
    );
}

// ---------------------------------------------------------------------------
// Phase 2: extent and sample-count consistency
// ---------------------------------------------------------------------------

#[test]
fn color_extent_mismatch_payload() {
    let described = desc(
        vec![
            Some(color(view_ext(TextureFormat::Rgba8Unorm, ext(64, 64, 1)))),
            Some(color(view_ext(TextureFormat::Rgba8Unorm, ext(32, 32, 1)))),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::AttachmentsDimensionMismatch {
            expected_location: color_location(0),
            expected_extent: ext(64, 64, 1),
            actual_location: color_location(1),
            actual_extent: ext(32, 32, 1),
        }
    );
}

#[test]
fn extent_mismatch_expected_location_is_the_most_recent_attachment() {
    let described = desc(
        vec![
            Some(color(view_ext(TextureFormat::R8Unorm, ext(8, 8, 1)))),
            Some(color(view_ext(TextureFormat::R8Unorm, ext(8, 8, 1)))),
            Some(color(view_ext(TextureFormat::R8Unorm, ext(4, 4, 1)))),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::AttachmentsDimensionMismatch {
            expected_location: color_location(1),
            expected_extent: ext(8, 8, 1),
            actual_location: color_location(2),
            actual_extent: ext(4, 4, 1),
        }
    );
}

#[test]
fn extent_mismatch_after_none_slots_reports_slot_indices() {
    let described = desc(
        vec![
            Some(color(view_ext(TextureFormat::R8Unorm, ext(8, 8, 1)))),
            None,
            Some(color(view_ext(TextureFormat::R8Unorm, ext(4, 4, 1)))),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::AttachmentsDimensionMismatch {
            expected_location: color_location(0),
            expected_extent: ext(8, 8, 1),
            actual_location: color_location(2),
            actual_extent: ext(4, 4, 1),
        }
    );
}

#[test]
fn depth_stencil_extent_mismatch_payload() {
    let described = desc(
        vec![Some(color(view_ext(
            TextureFormat::Rgba8Unorm,
            ext(4, 4, 1),
        )))],
        Some(ds_both(view_ext(
            TextureFormat::Depth24PlusStencil8,
            ext(8, 8, 1),
        ))),
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::AttachmentsDimensionMismatch {
            expected_location: AttachmentErrorLocation::Depth,
            expected_extent: ext(8, 8, 1),
            actual_location: color_location(0),
            actual_extent: ext(4, 4, 1),
        }
    );
}

#[test]
fn sample_count_mismatch_payload() {
    let described = desc(
        vec![
            Some(color(view_samples(TextureFormat::Rgba8Unorm, 4))),
            Some(color(view_samples(TextureFormat::Rgba8Unorm, 1))),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::AttachmentSampleCountMismatch {
            expected_location: color_location(0),
            expected_samples: 4,
            actual_location: color_location(1),
            actual_samples: 1,
        }
    );

    let reversed = desc(
        vec![
            Some(color(view_samples(TextureFormat::Rgba8Unorm, 1))),
            Some(color(view_samples(TextureFormat::Rgba8Unorm, 4))),
        ],
        None,
    );
    assert_eq!(
        err(&reversed, &ctx()),
        RenderPassError::AttachmentSampleCountMismatch {
            expected_location: color_location(0),
            expected_samples: 1,
            actual_location: color_location(1),
            actual_samples: 4,
        }
    );
}

#[test]
fn depth_stencil_sample_count_mismatch_payload() {
    let described = desc(
        vec![Some(color(view_samples(TextureFormat::Rgba8Unorm, 1)))],
        Some(ds_both(view_samples(
            TextureFormat::Depth24PlusStencil8,
            4,
        ))),
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::AttachmentSampleCountMismatch {
            expected_location: AttachmentErrorLocation::Depth,
            expected_samples: 4,
            actual_location: color_location(0),
            actual_samples: 1,
        }
    );
}

#[test]
fn sample_count_mismatch_precedes_color_aspect_check() {
    // A depth-format view used as color whose sample count disagrees with the
    // depth-stencil attachment: `add_view`'s sample check runs before the
    // color-aspect check.
    let described = desc(
        vec![Some(color(view(TextureFormat::Depth24Plus)))],
        Some(ds_both(view_samples(
            TextureFormat::Depth24PlusStencil8,
            4,
        ))),
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::AttachmentSampleCountMismatch {
            expected_location: AttachmentErrorLocation::Depth,
            expected_samples: 4,
            actual_location: color_location(0),
            actual_samples: 1,
        }
    );
}

#[test]
fn extent_mismatch_precedes_sample_count_mismatch() {
    let mut second = view_ext(TextureFormat::Rgba8Unorm, ext(4, 4, 1));
    second.sample_count = 4;
    let described = desc(
        vec![
            Some(color(view_ext(TextureFormat::Rgba8Unorm, ext(8, 8, 1)))),
            Some(color(second)),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::AttachmentsDimensionMismatch {
            expected_location: color_location(0),
            expected_extent: ext(8, 8, 1),
            actual_location: color_location(1),
            actual_extent: ext(4, 4, 1),
        }
    );
}

#[test]
fn sample_count_mismatch_with_none_slots_reports_slot_indices() {
    let described = desc(
        vec![
            None,
            Some(color(view_samples(TextureFormat::Rgba8Unorm, 4))),
            None,
            Some(color(view_samples(TextureFormat::Rgba8Unorm, 1))),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::AttachmentSampleCountMismatch {
            expected_location: color_location(1),
            expected_samples: 4,
            actual_location: color_location(3),
            actual_samples: 1,
        }
    );
}

#[test]
fn matching_multisampled_depth_stencil_and_colors_is_valid() {
    let described = desc(
        vec![
            Some(color(view_samples(TextureFormat::Rgba8Unorm, 4))),
            Some(color(view_samples(TextureFormat::Rgba16Float, 4))),
        ],
        Some(ds_both(view_samples(
            TextureFormat::Depth24PlusStencil8,
            4,
        ))),
    );
    let info = ok(&described, &ctx());
    assert_eq!(info.sample_count, 4);
}

#[test]
fn multisampled_color_without_depth_stencil_is_valid() {
    let described = desc(
        vec![Some(color(view_samples(TextureFormat::Rgba8Unorm, 4)))],
        None,
    );
    assert_eq!(ok(&described, &ctx()).sample_count, 4);
}

// ---------------------------------------------------------------------------
// Phase 2: color format aspects
// ---------------------------------------------------------------------------

#[test]
fn color_attachment_accepts_color_and_plane_aspects() {
    let accepted: [FormatAspects; 5] = [
        FormatAspects::COLOR,
        FormatAspects::PLANE_0,
        FormatAspects::PLANE_1,
        FormatAspects::PLANE_2,
        FormatAspects::COLOR
            .union(FormatAspects::PLANE_0)
            .union(FormatAspects::PLANE_1)
            .union(FormatAspects::PLANE_2),
    ];
    let mut i = 0;
    while i < accepted.len() {
        let mut v = view(TextureFormat::Rgba8Unorm);
        v.aspects = accepted[i];
        assert_eq!(ok(&one_color(v), &ctx()).sample_count, 1, "case {i}");
        i += 1;
    }
}

#[test]
fn color_attachment_rejects_depth_stencil_or_empty_aspects() {
    let rejected: [FormatAspects; 4] = [
        FormatAspects::empty(),
        FormatAspects::DEPTH,
        FormatAspects::STENCIL,
        FormatAspects::DEPTH_STENCIL,
    ];
    let mut i = 0;
    while i < rejected.len() {
        let mut v = view(TextureFormat::Rgba8Unorm);
        v.aspects = rejected[i];
        assert_eq!(
            err(&one_color(v), &ctx()),
            color_err(ColorAttachmentError::InvalidFormat(
                TextureFormat::Rgba8Unorm
            )),
            "case {i}"
        );
        i += 1;
    }
}

#[test]
fn depth_stencil_formats_are_invalid_color_attachments() {
    let formats = [
        TextureFormat::Depth24Plus,
        TextureFormat::Depth32Float,
        TextureFormat::Depth16Unorm,
        TextureFormat::Stencil8,
        TextureFormat::Depth24PlusStencil8,
        TextureFormat::Depth32FloatStencil8,
    ];
    let mut i = 0;
    while i < formats.len() {
        assert_eq!(
            err(&one_color(view(formats[i])), &ctx()),
            color_err(ColorAttachmentError::InvalidFormat(formats[i])),
            "{:?}",
            formats[i]
        );
        i += 1;
    }
}

#[test]
fn color_format_check_precedes_depth_slice_check() {
    // D3 depth-format view: InvalidFormat before MissingDepthSlice.
    assert_eq!(
        err(&one_color(d3_view(TextureFormat::Depth24Plus, 8)), &ctx()),
        color_err(ColorAttachmentError::InvalidFormat(
            TextureFormat::Depth24Plus
        ))
    );
}

#[test]
fn color_format_check_precedes_resolve_checks() {
    let color_view = view(TextureFormat::Depth24Plus);
    let mut resolve_view = view_samples(TextureFormat::Rgba8Unorm, 1);
    resolve_view.render_extent = Err(TextureViewNotRenderableReason::MipLevelCount(2));
    let described = desc(
        vec![Some(color_with_resolve(color_view, resolve_view))],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        color_err(ColorAttachmentError::InvalidFormat(
            TextureFormat::Depth24Plus
        ))
    );
}

// ---------------------------------------------------------------------------
// Phase 2: 3D depth slices
// ---------------------------------------------------------------------------

#[test]
fn d3_color_attachment_requires_depth_slice() {
    let described = one_color(d3_view(TextureFormat::Rgba8Unorm, 8));
    assert_eq!(
        err(&described, &ctx()),
        color_err(ColorAttachmentError::MissingDepthSlice)
    );
}

#[test]
fn d3_color_attachment_accepts_slices_below_mip_depth() {
    let mut i = 0;
    let slices = [0u32, 1, 7];
    while i < slices.len() {
        let mut attachment = color(d3_view(TextureFormat::Rgba8Unorm, 8));
        attachment.depth_slice = Some(slices[i]);
        assert_eq!(ok(&desc(vec![Some(attachment)], None), &ctx()).sample_count, 1);
        i += 1;
    }
}

#[test]
fn depth_slice_limit_boundaries() {
    let cases: [(u32, u32, bool); 7] = [
        (8, 0, true),
        (8, 7, true),
        (8, 8, false),
        (2, 1, true),
        (2, 2, false),
        (1, 0, true),
        (1, 1, false),
    ];
    let mut i = 0;
    while i < cases.len() {
        let (mip_depth, slice, accepted) = cases[i];
        let mut attachment = color(d3_view(TextureFormat::Rgba8Unorm, mip_depth));
        attachment.depth_slice = Some(slice);
        let described = desc(vec![Some(attachment)], None);
        if accepted {
            assert_eq!(ok(&described, &ctx()).sample_count, 1, "case {i}");
        } else {
            assert_eq!(
                err(&described, &ctx()),
                color_err(ColorAttachmentError::DepthSliceLimit {
                    given: slice,
                    limit: mip_depth,
                }),
                "case {i}"
            );
        }
        i += 1;
    }
}

#[test]
fn d3_depth_slice_limit_uses_mip_depth_not_array_layers() {
    // A D3 view with 2 layers in its range would be invalid upstream; the
    // depth slice limit comes from the mip's depth only.
    let mut v = d3_view(TextureFormat::Rgba8Unorm, 3);
    v.array_layer_count = 1;
    let mut attachment = color(v);
    attachment.depth_slice = Some(2);
    assert_eq!(ok(&desc(vec![Some(attachment)], None), &ctx()).sample_count, 1);

    let mut attachment = color(v);
    attachment.depth_slice = Some(3);
    assert_eq!(
        err(&desc(vec![Some(attachment)], None), &ctx()),
        color_err(ColorAttachmentError::DepthSliceLimit {
            given: 3,
            limit: 3,
        })
    );
}

#[test]
fn non_d3_attachments_reject_depth_slice() {
    // D2, D2Array and D1 views all reject a supplied depth slice.
    let mut d1 = view(TextureFormat::Rgba8Unorm);
    d1.dimension = TextureViewDimension::D1;

    let views = [
        view(TextureFormat::Rgba8Unorm),
        d2_array_view(TextureFormat::Rgba8Unorm, 1),
        d1,
    ];
    let mut i = 0;
    while i < views.len() {
        let mut attachment = color(views[i]);
        attachment.depth_slice = Some(0);
        assert_eq!(
            err(&desc(vec![Some(attachment)], None), &ctx()),
            color_err(ColorAttachmentError::UnneededDepthSlice),
            "view {i}"
        );
        i += 1;
    }
}

#[test]
fn depth_slice_check_precedes_bytes_per_sample() {
    // An invalid D3 depth slice is reported before the (over-limit) byte
    // cost at the same attachment.
    let mut context = ctx();
    context.limits.max_color_attachment_bytes_per_sample = 0;

    let missing = desc(
        vec![
            Some(color(d3_view(TextureFormat::Rgba8Unorm, 8))),
            Some(color(view(TextureFormat::Rgba8Unorm))),
        ],
        None,
    );
    assert_eq!(
        err(&missing, &context),
        color_err(ColorAttachmentError::MissingDepthSlice)
    );

    let mut unneeded = color(view(TextureFormat::Rgba8Unorm));
    unneeded.depth_slice = Some(0);
    let unneeded = desc(vec![Some(unneeded)], None);
    assert_eq!(
        err(&unneeded, &context),
        color_err(ColorAttachmentError::UnneededDepthSlice)
    );

    let mut at_limit = color(d3_view(TextureFormat::Rgba8Unorm, 8));
    at_limit.depth_slice = Some(7);
    let at_limit = desc(
        vec![
            Some(at_limit),
            Some(color(view(TextureFormat::Rgba8Unorm))),
        ],
        None,
    );
    assert_eq!(
        err(&at_limit, &context),
        color_err(ColorAttachmentError::TooManyBytesPerSample {
            total: 16,
            limit: 0,
        })
    );
}

#[test]
fn depth_slice_is_checked_after_renderability() {
    let mut v = d3_view(TextureFormat::Rgba8Unorm, 8);
    v.render_extent = Err(TextureViewNotRenderableReason::MipLevelCount(2));
    // No depth slice supplied, but renderability wins.
    assert_eq!(
        err(&one_color(v), &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: color_location(0),
            reason: TextureViewNotRenderableReason::MipLevelCount(2),
        }
    );
}

#[test]
fn two_d3_attachments_have_independent_depth_slices() {
    let mut first = color(d3_view(TextureFormat::Rgba8Unorm, 4));
    first.depth_slice = Some(0);
    let mut second = color(d3_view(TextureFormat::Rgba8Unorm, 4));
    second.depth_slice = Some(3);
    assert_eq!(
        ok(&desc(vec![Some(first), Some(second)], None), &ctx()).sample_count,
        1
    );
}

// ---------------------------------------------------------------------------
// Phase 2: color attachment bytes per sample
// ---------------------------------------------------------------------------

fn color_list(formats: &[TextureFormat]) -> Vec<Option<RenderPassColorAttachment>> {
    let mut list: Vec<Option<RenderPassColorAttachment>> = Vec::new();
    let mut i = 0;
    while i < formats.len() {
        list.push(Some(color(view(formats[i]))));
        i += 1;
    }
    list
}

#[test]
fn bytes_per_sample_default_limit_boundary() {
    // Default limit is 32; four Rgba8Unorm attachments cost 4 * 8 = 32.
    let four = [
        TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8Unorm,
    ];
    assert_eq!(ok(&desc(color_list(&four), None), &ctx()).sample_count, 1);

    let five = [
        TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8Unorm,
    ];
    assert_eq!(
        err(&desc(color_list(&five), None), &ctx()),
        color_err(ColorAttachmentError::TooManyBytesPerSample {
            total: 40,
            limit: 32,
        })
    );
}

#[test]
fn bytes_per_sample_custom_limit_boundary() {
    let mut context = ctx();
    context.limits.max_color_attachment_bytes_per_sample = 7;
    let described = desc(color_list(&[TextureFormat::Rgba8Unorm]), None);
    assert_eq!(
        err(&described, &context),
        color_err(ColorAttachmentError::TooManyBytesPerSample {
            total: 8,
            limit: 7,
        })
    );

    context.limits.max_color_attachment_bytes_per_sample = 8;
    assert_eq!(ok(&described, &context).sample_count, 1);

    context.limits.max_color_attachment_bytes_per_sample = 0;
    assert_eq!(
        err(&described, &context),
        color_err(ColorAttachmentError::TooManyBytesPerSample {
            total: 8,
            limit: 0,
        })
    );
}

#[test]
fn bytes_per_sample_alignment_rounding() {
    // R8Unorm (1, align 1) + Rgba16Float (8, align 2): 1 rounds up to 2 -> 10.
    let rounded = [TextureFormat::R8Unorm, TextureFormat::Rgba16Float];
    let mut context = ctx();
    context.limits.max_color_attachment_bytes_per_sample = 10;
    assert_eq!(ok(&desc(color_list(&rounded), None), &context).sample_count, 1);
    context.limits.max_color_attachment_bytes_per_sample = 9;
    assert_eq!(
        err(&desc(color_list(&rounded), None), &context),
        color_err(ColorAttachmentError::TooManyBytesPerSample {
            total: 10,
            limit: 9,
        })
    );

    // Order matters: Rgba16Float (8) then R8Unorm (1) = 9.
    let reversed = [TextureFormat::Rgba16Float, TextureFormat::R8Unorm];
    context.limits.max_color_attachment_bytes_per_sample = 9;
    assert_eq!(ok(&desc(color_list(&reversed), None), &context).sample_count, 1);
    context.limits.max_color_attachment_bytes_per_sample = 8;
    assert_eq!(
        err(&desc(color_list(&reversed), None), &context),
        color_err(ColorAttachmentError::TooManyBytesPerSample {
            total: 9,
            limit: 8,
        })
    );

    // R8Unorm (1) + Rgb10a2Unorm (8, align 4): 1 rounds up to 4 -> 12.
    let aligned = [TextureFormat::R8Unorm, TextureFormat::Rgb10a2Unorm];
    context.limits.max_color_attachment_bytes_per_sample = 11;
    assert_eq!(
        err(&desc(color_list(&aligned), None), &context),
        color_err(ColorAttachmentError::TooManyBytesPerSample {
            total: 12,
            limit: 11,
        })
    );
    context.limits.max_color_attachment_bytes_per_sample = 12;
    assert_eq!(ok(&desc(color_list(&aligned), None), &context).sample_count, 1);
}

#[test]
fn bytes_per_sample_totalizes_all_color_attachments() {
    // Rgba8Unorm (8, align 1) + Rgba16Float (8, align 2) = 16.
    let formats = [TextureFormat::Rgba8Unorm, TextureFormat::Rgba16Float];
    let mut context = ctx();
    context.limits.max_color_attachment_bytes_per_sample = 15;
    assert_eq!(
        err(&desc(color_list(&formats), None), &context),
        color_err(ColorAttachmentError::TooManyBytesPerSample {
            total: 16,
            limit: 15,
        })
    );
    context.limits.max_color_attachment_bytes_per_sample = 16;
    assert_eq!(ok(&desc(color_list(&formats), None), &context).sample_count, 1);

    // The full list is used even when the first attachment alone fits.
    context.limits.max_color_attachment_bytes_per_sample = 9;
    assert_eq!(
        err(&desc(color_list(&formats), None), &context),
        color_err(ColorAttachmentError::TooManyBytesPerSample {
            total: 16,
            limit: 9,
        })
    );
}

#[test]
fn bytes_per_sample_ignores_none_slots() {
    let described = desc(
        vec![
            None,
            Some(color(view(TextureFormat::Rgba8Unorm))),
            None,
        ],
        None,
    );
    let mut context = ctx();
    context.limits.max_color_attachment_bytes_per_sample = 8;
    assert_eq!(ok(&described, &context).sample_count, 1);
    context.limits.max_color_attachment_bytes_per_sample = 7;
    assert_eq!(
        err(&described, &context),
        color_err(ColorAttachmentError::TooManyBytesPerSample {
            total: 8,
            limit: 7,
        })
    );
}

#[test]
fn bytes_per_sample_runs_before_resolve_checks() {
    let mut context = ctx();
    context.limits.max_color_attachment_bytes_per_sample = 7;
    // The resolve target is invalid in several ways (color is single-sampled
    // and the resolve view is also single-sampled); the byte cost at the
    // color attachment is checked first.
    let described = desc(
        vec![Some(color_with_resolve(
            view_samples(TextureFormat::Rgba8Unorm, 4),
            view_samples(TextureFormat::Rgba8Unorm, 4),
        ))],
        None,
    );
    assert_eq!(
        err(&described, &context),
        color_err(ColorAttachmentError::TooManyBytesPerSample {
            total: 8,
            limit: 7,
        })
    );
}

#[test]
fn color_aspect_check_precedes_bytes_per_sample() {
    let mut context = ctx();
    context.limits.max_color_attachment_bytes_per_sample = 0;
    // Depth24Plus has no target byte cost, but the color-aspect check fires
    // before bytes per sample for the attachment at index 0.
    assert_eq!(
        err(&desc(color_list(&[TextureFormat::Depth24Plus]), None), &context),
        color_err(ColorAttachmentError::InvalidFormat(
            TextureFormat::Depth24Plus
        ))
    );
}

#[test]
fn bytes_per_sample_totalizes_formats_without_a_byte_cost() {
    // Upstream `.unwrap()`s `target_pixel_byte_cost` and
    // `target_component_alignment`; a consistent feature table makes these
    // unreachable there. The port reports `UnsupportedTargetFormat`.
    let formats = [
        TextureFormat::Bc1RgbaUnorm,
        TextureFormat::Bc4RUnorm,
        TextureFormat::Etc2Rgb8Unorm,
        TextureFormat::Rgb9e5Ufloat,
        TextureFormat::NV12,
        TextureFormat::P010,
    ];
    let mut i = 0;
    while i < formats.len() {
        assert_eq!(
            err(&desc(color_list(&[formats[i]]), None), &ctx()),
            color_err(ColorAttachmentError::UnsupportedTargetFormat(formats[i])),
            "{:?}",
            formats[i]
        );
        i += 1;
    }
}

#[test]
fn later_invalid_color_format_is_totalized_by_the_all_formats_byte_check() {
    // Upstream computes bytes per sample over all `Some` color formats when
    // it processes the first one, and `.unwrap()`s the byte cost of every
    // format. With a valid first attachment and a depth format at a later
    // index upstream panics; the port returns `UnsupportedTargetFormat`.
    let described = desc(
        vec![
            Some(color(view(TextureFormat::Rgba8Unorm))),
            Some(color(view(TextureFormat::Depth24Plus))),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        color_err(ColorAttachmentError::UnsupportedTargetFormat(
            TextureFormat::Depth24Plus
        ))
    );

    // The unsupported format is found while iterating before the limit
    // comparison, even with a zero limit.
    let mut context = ctx();
    context.limits.max_color_attachment_bytes_per_sample = 0;
    assert_eq!(
        err(&described, &context),
        color_err(ColorAttachmentError::UnsupportedTargetFormat(
            TextureFormat::Depth24Plus
        ))
    );

    // With the invalid format first, its own InvalidFormat fires before the
    // byte-cost check.
    let invalid_first = desc(
        vec![
            Some(color(view(TextureFormat::Depth24Plus))),
            Some(color(view(TextureFormat::Rgba8Unorm))),
        ],
        None,
    );
    assert_eq!(
        err(&invalid_first, &ctx()),
        color_err(ColorAttachmentError::InvalidFormat(
            TextureFormat::Depth24Plus
        ))
    );
}

#[test]
fn later_compressed_color_format_is_totalized_by_the_byte_check() {
    // Bc1 is a color-aspect format, so it passes the aspect check; its byte
    // cost is `None` and the all-formats check at index 0 catches it.
    let described = desc(
        vec![
            Some(color(view(TextureFormat::Rgba8Unorm))),
            Some(color(view(TextureFormat::Bc1RgbaUnorm))),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        color_err(ColorAttachmentError::UnsupportedTargetFormat(
            TextureFormat::Bc1RgbaUnorm
        ))
    );
}

#[test]
fn bytes_per_sample_limit_is_checked_after_second_attachment_renderability_only_if_reached() {
    // Second attachment is not renderable; bytes per sample at index 0 runs
    // before index 1's `add_view`. Both Rgba8 formats cost 8 each (16 <= 32),
    // so index 1's renderability error is reached.
    let mut second = view(TextureFormat::Rgba8Unorm);
    second.render_extent = Err(TextureViewNotRenderableReason::MipLevelCount(2));
    let described = desc(
        vec![
            Some(color(view(TextureFormat::Rgba8Unorm))),
            Some(color(second)),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: color_location(1),
            reason: TextureViewNotRenderableReason::MipLevelCount(2),
        }
    );
}

// ---------------------------------------------------------------------------
// Phase 2: resolve target rules
// ---------------------------------------------------------------------------

#[test]
fn resolve_sample_count_rules() {
    // Valid: any multisampled color with a single-sampled resolve target.
    // Invalid: color.samples == 1, or resolve.samples != 1.
    let cases: [(u32, u32, bool); 8] = [
        (2, 1, true),
        (4, 1, true),
        (8, 1, true),
        (16, 1, true),
        (1, 1, false),
        (1, 4, false),
        (4, 4, false),
        (4, 2, false),
    ];
    let mut i = 0;
    while i < cases.len() {
        let (src, dst, accepted) = cases[i];
        let described = desc(
            vec![Some(color_with_resolve(
                view_samples(TextureFormat::Rgba8Unorm, src),
                view_samples(TextureFormat::Rgba8Unorm, dst),
            ))],
            None,
        );
        if accepted {
            assert_eq!(ok(&described, &ctx()).sample_count, src, "case {i}");
        } else {
            assert_eq!(
                err(&described, &ctx()),
                RenderPassError::InvalidResolveSampleCounts {
                    location: resolve_location(0),
                    src,
                    dst,
                },
                "case {i}"
            );
        }
        i += 1;
    }
}

#[test]
fn resolve_format_must_match() {
    let cases: [(TextureFormat, TextureFormat); 3] = [
        (TextureFormat::Rgba8Unorm, TextureFormat::Bgra8Unorm),
        (TextureFormat::Rgba8Unorm, TextureFormat::Rgba8UnormSrgb),
        // Upstream never checks a resolve target's aspect: a depth format
        // reaches the format-equality check (after the color view's checks).
        (TextureFormat::Rgba8Unorm, TextureFormat::Depth24Plus),
    ];
    let mut i = 0;
    while i < cases.len() {
        let (src, dst) = cases[i];
        let described = desc(
            vec![Some(color_with_resolve(
                view_samples(src, 4),
                view_samples(dst, 1),
            ))],
            None,
        );
        assert_eq!(
            err(&described, &ctx()),
            RenderPassError::MismatchedResolveTextureFormat {
                location: resolve_location(0),
                src,
                dst,
            },
            "case {i}"
        );
        i += 1;
    }
}

#[test]
fn resolve_format_mismatch_precedes_msaa_flag_check() {
    let context = ctx_without_flag(
        TextureFormat::Bgra8Unorm,
        TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE,
    );
    let described = desc(
        vec![Some(color_with_resolve(
            view_samples(TextureFormat::Rgba8Unorm, 4),
            view_samples(TextureFormat::Bgra8Unorm, 1),
        ))],
        None,
    );
    assert_eq!(
        err(&described, &context),
        RenderPassError::MismatchedResolveTextureFormat {
            location: resolve_location(0),
            src: TextureFormat::Rgba8Unorm,
            dst: TextureFormat::Bgra8Unorm,
        }
    );
}

#[test]
fn resolve_sample_count_precedes_format_mismatch() {
    let described = desc(
        vec![Some(color_with_resolve(
            view_samples(TextureFormat::Rgba8Unorm, 4),
            view_samples(TextureFormat::Bgra8Unorm, 4),
        ))],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::InvalidResolveSampleCounts {
            location: resolve_location(0),
            src: 4,
            dst: 4,
        }
    );
}

#[test]
fn resolve_requires_msaa_resolve_format_flag() {
    let context = ctx_without_flag(
        TextureFormat::Rgba8Unorm,
        TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE,
    );
    let described = desc(
        vec![Some(color_with_resolve(
            view_samples(TextureFormat::Rgba8Unorm, 4),
            view_samples(TextureFormat::Rgba8Unorm, 1),
        ))],
        None,
    );
    assert_eq!(
        err(&described, &context),
        RenderPassError::UnsupportedResolveTargetFormat {
            location: resolve_location(0),
            format: TextureFormat::Rgba8Unorm,
        }
    );

    // With only the `MULTISAMPLE_RESOLVE` bit set the same pass is accepted.
    let context = ctx_with_format_features(
        TextureFormat::Rgba8Unorm,
        TextureFormatFeatures {
            allowed_usages: all_usages(),
            flags: TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE,
        },
    );
    assert_eq!(ok(&described, &context).sample_count, 4);
}

#[test]
fn resolve_transient_target_is_rejected() {
    let mut resolve_view = view_samples(TextureFormat::Rgba8Unorm, 1);
    resolve_view.usage = resolve_view
        .usage
        .union(TextureUsages::TRANSIENT_ATTACHMENT);
    let described = desc(
        vec![Some(color_with_resolve(
            view_samples(TextureFormat::Rgba8Unorm, 4),
            resolve_view,
        ))],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::InvalidTransientResolveTarget {
            location: resolve_location(0),
        }
    );
}

#[test]
fn resolve_flag_check_precedes_transient_target_check() {
    let mut resolve_view = view_samples(TextureFormat::Rgba8Unorm, 1);
    resolve_view.usage = resolve_view
        .usage
        .union(TextureUsages::TRANSIENT_ATTACHMENT);
    let described = desc(
        vec![Some(color_with_resolve(
            view_samples(TextureFormat::Rgba8Unorm, 4),
            resolve_view,
        ))],
        None,
    );
    let context = ctx_without_flag(
        TextureFormat::Rgba8Unorm,
        TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE,
    );
    assert_eq!(
        err(&described, &context),
        RenderPassError::UnsupportedResolveTargetFormat {
            location: resolve_location(0),
            format: TextureFormat::Rgba8Unorm,
        }
    );
}

#[test]
fn resolve_sample_check_precedes_flag_and_transient_checks() {
    let mut resolve_view = view_samples(TextureFormat::Rgba8Unorm, 4);
    resolve_view.usage = resolve_view
        .usage
        .union(TextureUsages::TRANSIENT_ATTACHMENT);
    let described = desc(
        vec![Some(color_with_resolve(
            view_samples(TextureFormat::Rgba8Unorm, 4),
            resolve_view,
        ))],
        None,
    );
    let context = ctx_without_flag(
        TextureFormat::Rgba8Unorm,
        TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE,
    );
    assert_eq!(
        err(&described, &context),
        RenderPassError::InvalidResolveSampleCounts {
            location: resolve_location(0),
            src: 4,
            dst: 4,
        }
    );
}

#[test]
fn resolve_extent_mismatch_payload() {
    let described = desc(
        vec![Some(color_with_resolve(
            view_samples(TextureFormat::Rgba8Unorm, 4),
            view_ext(TextureFormat::Rgba8Unorm, ext(32, 32, 1)),
        ))],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::AttachmentsDimensionMismatch {
            expected_location: color_location(0),
            expected_extent: ext(64, 64, 1),
            actual_location: resolve_location(0),
            actual_extent: ext(32, 32, 1),
        }
    );
}

#[test]
fn resolve_extent_mismatch_uses_most_recent_color_location() {
    // Color 0 is 64x64 sample 4; color 1 is also 64x64 sample 4 and carries a
    // 32x32 resolve target. `expected_location` is color 1's location (the
    // most recently added attachment).
    let mut second = view_ext(TextureFormat::Rgba8Unorm, ext(64, 64, 1));
    second.sample_count = 4;
    let described = desc(
        vec![
            Some(color(view_samples(TextureFormat::Rgba8Unorm, 4))),
            Some(color_with_resolve(
                second,
                view_ext(TextureFormat::Rgba8Unorm, ext(32, 32, 1)),
            )),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::AttachmentsDimensionMismatch {
            expected_location: color_location(1),
            expected_extent: ext(64, 64, 1),
            actual_location: resolve_location(1),
            actual_extent: ext(32, 32, 1),
        }
    );
}

#[test]
fn resolve_multiview_check_precedes_renderability() {
    let mut context = ctx();
    context.limits.max_multiview_view_count = 4;
    let mut color_view = d2_array_view(TextureFormat::Rgba8Unorm, 2);
    color_view.sample_count = 4;
    let mut resolve_view = view_samples(TextureFormat::Rgba8Unorm, 1);
    resolve_view.render_extent = Err(TextureViewNotRenderableReason::MipLevelCount(2));
    let described = desc(
        vec![Some(color_with_resolve(color_view, resolve_view))],
        None,
    );
    assert_eq!(
        err(&described, &context),
        RenderPassError::MultiViewMismatch
    );
}

#[test]
fn resolve_checks_run_before_next_color_attachment() {
    // Color 0 has a resolve sample-count error; color 1 has a mismatching
    // extent. The resolve error of index 0 is reported first.
    let described = desc(
        vec![
            Some(color_with_resolve(
                view_samples(TextureFormat::Rgba8Unorm, 1),
                view_samples(TextureFormat::Rgba8Unorm, 1),
            )),
            Some(color(view_ext(
                TextureFormat::Rgba8Unorm,
                ext(32, 32, 1),
            ))),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::InvalidResolveSampleCounts {
            location: resolve_location(0),
            src: 1,
            dst: 1,
        }
    );
}

#[test]
fn resolve_error_at_index_one_uses_index_one_location() {
    let described = desc(
        vec![
            Some(color(view_samples(TextureFormat::Rgba8Unorm, 4))),
            Some(color_with_resolve(
                view_samples(TextureFormat::Rgba8Unorm, 4),
                view_samples(TextureFormat::Bgra8Unorm, 1),
            )),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::MismatchedResolveTextureFormat {
            location: resolve_location(1),
            src: TextureFormat::Rgba8Unorm,
            dst: TextureFormat::Bgra8Unorm,
        }
    );
}

#[test]
fn resolve_required_feature_precondition_precedes_format_mismatch() {
    let context = ctx_with_features(
        all_features().difference(Features::TEXTURE_FORMAT_16BIT_NORM),
    );
    let described = desc(
        vec![Some(color_with_resolve(
            view_samples(TextureFormat::Rgba8Unorm, 4),
            view_samples(TextureFormat::R16Unorm, 1),
        ))],
        None,
    );
    assert_eq!(
        err(&described, &context),
        RenderPassError::MissingFeatures(Features::TEXTURE_FORMAT_16BIT_NORM)
    );
}

#[test]
fn resolve_renderable_usage_precondition_uses_resolve_location() {
    let context = ctx_with_allowed_usages(TextureFormat::Bgra8Unorm, TextureUsages::COPY_SRC);
    let described = desc(
        vec![Some(color_with_resolve(
            view_samples(TextureFormat::Rgba8Unorm, 4),
            view_samples(TextureFormat::Bgra8Unorm, 1),
        ))],
        None,
    );
    assert_eq!(
        err(&described, &context),
        RenderPassError::TextureViewFormatNotRenderable {
            location: resolve_location(0),
            format: TextureFormat::Bgra8Unorm,
        }
    );
}

// ---------------------------------------------------------------------------
// Format preconditions (port addition for unvalidated views)
// ---------------------------------------------------------------------------

#[test]
fn view_format_required_features_are_checked() {
    let cases: [(TextureFormat, Features); 9] = [
        (TextureFormat::R16Unorm, Features::TEXTURE_FORMAT_16BIT_NORM),
        (TextureFormat::Rgba16Snorm, Features::TEXTURE_FORMAT_16BIT_NORM),
        (TextureFormat::R64Uint, Features::TEXTURE_INT64_ATOMIC),
        (
            TextureFormat::Bc1RgbaUnorm,
            Features::TEXTURE_COMPRESSION_BC,
        ),
        (
            TextureFormat::Etc2Rgb8Unorm,
            Features::TEXTURE_COMPRESSION_ETC2,
        ),
        (
            TextureFormat::Astc {
                block: AstcBlock::B4x4,
                channel: AstcChannel::Unorm,
            },
            Features::TEXTURE_COMPRESSION_ASTC,
        ),
        (
            TextureFormat::Astc {
                block: AstcBlock::B4x4,
                channel: AstcChannel::Hdr,
            },
            Features::TEXTURE_COMPRESSION_ASTC_HDR,
        ),
        (TextureFormat::NV12, Features::TEXTURE_FORMAT_NV12),
        (TextureFormat::P010, Features::TEXTURE_FORMAT_P010),
    ];
    let mut i = 0;
    while i < cases.len() {
        let (format, feature) = cases[i];
        let described = one_color(view(format));
        assert_eq!(
            err(&described, &ctx_with_features(Features::empty())),
            RenderPassError::MissingFeatures(feature),
            "{:?}",
            format
        );
        i += 1;
    }
}

#[test]
fn enabling_a_view_formats_required_feature_gets_past_the_precondition() {
    // 16-bit norm and 64-bit integer formats are valid color formats once
    // enabled and have a WebGPU target byte cost.
    let valid: [(TextureFormat, Features, u32); 3] = [
        (TextureFormat::R16Unorm, Features::TEXTURE_FORMAT_16BIT_NORM, 2),
        (
            TextureFormat::Rgba16Snorm,
            Features::TEXTURE_FORMAT_16BIT_NORM,
            8,
        ),
        (TextureFormat::R64Uint, Features::TEXTURE_INT64_ATOMIC, 8),
    ];
    let mut i = 0;
    while i < valid.len() {
        let (format, feature, bytes) = valid[i];
        let mut context = ctx_with_features(feature);
        context.limits.max_color_attachment_bytes_per_sample = bytes;
        assert_eq!(ok(&one_color(view(format)), &context).sample_count, 1);
        context.limits.max_color_attachment_bytes_per_sample = bytes - 1;
        assert_eq!(
            err(&one_color(view(format)), &context),
            color_err(ColorAttachmentError::TooManyBytesPerSample {
                total: bytes,
                limit: bytes - 1,
            })
        );
        i += 1;
    }

    // Compressed and planar formats pass the feature precondition but have
    // no target byte cost.
    let unsupported: [(TextureFormat, Features); 5] = [
        (
            TextureFormat::Bc1RgbaUnorm,
            Features::TEXTURE_COMPRESSION_BC,
        ),
        (
            TextureFormat::Etc2Rgb8Unorm,
            Features::TEXTURE_COMPRESSION_ETC2,
        ),
        (
            TextureFormat::Astc {
                block: AstcBlock::B4x4,
                channel: AstcChannel::Unorm,
            },
            Features::TEXTURE_COMPRESSION_ASTC,
        ),
        (TextureFormat::NV12, Features::TEXTURE_FORMAT_NV12),
        (TextureFormat::P010, Features::TEXTURE_FORMAT_P010),
    ];
    let mut i = 0;
    while i < unsupported.len() {
        let (format, feature) = unsupported[i];
        assert_eq!(
            err(&one_color(view(format)), &ctx_with_features(feature)),
            color_err(ColorAttachmentError::UnsupportedTargetFormat(format)),
            "{:?}",
            format
        );
        i += 1;
    }
}

#[test]
fn texture_format_required_features_are_checked_before_view_format() {
    // Texture format requires 16-bit norm; view format is plain Rgba8Unorm.
    let mut v = view(TextureFormat::Rgba8Unorm);
    v.texture_format = TextureFormat::R16Unorm;
    assert_eq!(
        err(&one_color(v), &ctx_with_features(Features::empty())),
        RenderPassError::MissingFeatures(Features::TEXTURE_FORMAT_16BIT_NORM)
    );
    assert_eq!(
        ok(
            &one_color(v),
            &ctx_with_features(Features::TEXTURE_FORMAT_16BIT_NORM)
        )
        .sample_count,
        1
    );

    // Texture format needs nothing; view format requires 16-bit norm.
    let mut v = view(TextureFormat::Rgba8Unorm);
    v.format = TextureFormat::R16Unorm;
    assert_eq!(
        err(&one_color(v), &ctx_with_features(Features::empty())),
        RenderPassError::MissingFeatures(Features::TEXTURE_FORMAT_16BIT_NORM)
    );
    assert_eq!(
        ok(
            &one_color(v),
            &ctx_with_features(Features::TEXTURE_FORMAT_16BIT_NORM)
        )
        .sample_count,
        1
    );
}

#[test]
fn ds_aspect_view_checks_texture_format_required_features() {
    // A depth-aspect view (`format = Depth32Float`) of a
    // `Depth32FloatStencil8` texture: the view format requires nothing, but
    // the source texture format requires DEPTH32FLOAT_STENCIL8.
    let mut v = view(TextureFormat::Depth32Float);
    v.texture_format = TextureFormat::Depth32FloatStencil8;
    let described = desc(vec![], Some(ds_depth(v)));
    assert_eq!(
        err(&described, &ctx_with_features(Features::empty())),
        RenderPassError::MissingFeatures(Features::DEPTH32FLOAT_STENCIL8)
    );

    let info = ok(
        &described,
        &ctx_with_features(Features::DEPTH32FLOAT_STENCIL8),
    );
    assert!(info.is_stencil_read_only);
    assert_eq!(
        info.depth_stencil.unwrap().format,
        TextureFormat::Depth32Float
    );
}

#[test]
fn required_features_precede_allowed_usage_precondition() {
    let mut context = ctx_with_features(Features::empty());
    set_format_features(
        &mut context,
        TextureFormat::R16Unorm,
        TextureFormatFeatures {
            allowed_usages: TextureUsages::COPY_SRC,
            flags: all_flags(),
        },
    );
    assert_eq!(
        err(&one_color(view(TextureFormat::R16Unorm)), &context),
        RenderPassError::MissingFeatures(Features::TEXTURE_FORMAT_16BIT_NORM)
    );

    context.features = Features::TEXTURE_FORMAT_16BIT_NORM;
    assert_eq!(
        err(&one_color(view(TextureFormat::R16Unorm)), &context),
        RenderPassError::TextureViewFormatNotRenderable {
            location: color_location(0),
            format: TextureFormat::R16Unorm,
        }
    );
}

#[test]
fn renderable_usage_is_required_for_color_view_formats() {
    let described = one_color(view(TextureFormat::Rgba8Unorm));
    assert_eq!(
        err(
            &described,
            &ctx_with_allowed_usages(TextureFormat::Rgba8Unorm, TextureUsages::COPY_SRC)
        ),
        RenderPassError::TextureViewFormatNotRenderable {
            location: color_location(0),
            format: TextureFormat::Rgba8Unorm,
        }
    );
    assert_eq!(
        err(
            &described,
            &ctx_with_allowed_usages(TextureFormat::Rgba8Unorm, TextureUsages::empty())
        ),
        RenderPassError::TextureViewFormatNotRenderable {
            location: color_location(0),
            format: TextureFormat::Rgba8Unorm,
        }
    );
    // Other usages do not matter as long as RENDER_ATTACHMENT is allowed.
    let allowed = TextureUsages::RENDER_ATTACHMENT
        .union(TextureUsages::TEXTURE_BINDING)
        .union(TextureUsages::COPY_SRC);
    assert_eq!(
        ok(
            &described,
            &ctx_with_allowed_usages(TextureFormat::Rgba8Unorm, allowed)
        )
        .sample_count,
        1
    );
}

#[test]
fn renderable_usage_is_required_for_depth_stencil_view_formats() {
    let described = desc(
        vec![],
        Some(ds_depth(view_ext(
            TextureFormat::Depth24Plus,
            ext(8, 8, 1),
        ))),
    );
    assert_eq!(
        err(
            &described,
            &ctx_with_allowed_usages(TextureFormat::Depth24Plus, TextureUsages::COPY_SRC)
        ),
        RenderPassError::TextureViewFormatNotRenderable {
            location: AttachmentErrorLocation::Depth,
            format: TextureFormat::Depth24Plus,
        }
    );
}

#[test]
fn missing_format_table_entry_is_not_renderable() {
    let mut context = ctx();
    context.format_features = Vec::new();
    assert_eq!(
        err(&one_color(view(TextureFormat::Rgba8Unorm)), &context),
        RenderPassError::TextureViewFormatNotRenderable {
            location: color_location(0),
            format: TextureFormat::Rgba8Unorm,
        }
    );
}

#[test]
fn format_table_is_keyed_by_resolved_view_format_not_texture_format() {
    // The R16Unorm texture format has no table entry (empty allowed usages),
    // but the resolved view format is Rgba8Unorm, whose entry allows
    // rendering. `format_features` describes the view format.
    let mut context = ctx();
    set_format_features(
        &mut context,
        TextureFormat::R16Unorm,
        TextureFormatFeatures::default(),
    );
    let mut v = view(TextureFormat::Rgba8Unorm);
    v.texture_format = TextureFormat::R16Unorm;
    assert_eq!(ok(&one_color(v), &context).sample_count, 1);
}

#[test]
fn format_preconditions_are_phase_two_checks() {
    // Phase-1 transient op error wins over a missing required feature.
    let described = desc(
        vec![Some(color_ops(
            transient(view(TextureFormat::R16Unorm)),
            LoadOp::Load,
            StoreOp::Store,
        ))],
        None,
    );
    assert_eq!(
        err(&described, &ctx_with_features(Features::empty())),
        color_err(ColorAttachmentError::InvalidTransientAttachmentOp((
            LoadOp::Load,
            StoreOp::Store,
        )))
    );

    // Phase-1 depth NoLoad wins over a missing texture-format feature.
    let mut v = view(TextureFormat::Depth32Float);
    v.texture_format = TextureFormat::Depth32FloatStencil8;
    let mut attachment = ds_depth(v);
    attachment.depth = PassChannel {
        load_op: None,
        store_op: Some(StoreOp::Store),
        read_only: false,
    };
    let described = desc(vec![], Some(attachment));
    assert_eq!(
        err(&described, &ctx_with_features(Features::empty())),
        attachment_err(AttachmentError::NoLoad)
    );
}

#[test]
fn format_preconditions_precede_renderability_and_consistency() {
    // Missing required feature beats renderability, extent mismatch and
    // sample-count mismatch for the same view.
    let mut v = view(TextureFormat::R16Unorm);
    v.render_extent = Err(TextureViewNotRenderableReason::MipLevelCount(2));
    v.sample_count = 4;
    let described = desc(
        vec![
            Some(color(view(TextureFormat::Rgba8Unorm))),
            Some(color(v)),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx_with_features(Features::empty())),
        RenderPassError::MissingFeatures(Features::TEXTURE_FORMAT_16BIT_NORM)
    );

    // With the feature enabled, the frame-extent mismatch is next. Use a
    // fresh view at 32x32 so the extent (not renderability) is the first
    // mismatch.
    let mut v = view_ext(TextureFormat::R16Unorm, ext(32, 32, 1));
    v.sample_count = 4;
    let described = desc(
        vec![
            Some(color(view_ext(TextureFormat::Rgba8Unorm, ext(64, 64, 1)))),
            Some(color(v)),
        ],
        None,
    );
    assert_eq!(
        err(
            &described,
            &ctx_with_features(Features::TEXTURE_FORMAT_16BIT_NORM)
        ),
        RenderPassError::AttachmentsDimensionMismatch {
            expected_location: color_location(0),
            expected_extent: ext(64, 64, 1),
            actual_location: color_location(1),
            actual_extent: ext(32, 32, 1),
        }
    );

    // Allowed-usage precondition also precedes renderability.
    let mut v = view(TextureFormat::Rgba8Unorm);
    v.render_extent = Err(TextureViewNotRenderableReason::MipLevelCount(2));
    assert_eq!(
        err(
            &one_color(v),
            &ctx_with_allowed_usages(TextureFormat::Rgba8Unorm, TextureUsages::COPY_SRC)
        ),
        RenderPassError::TextureViewFormatNotRenderable {
            location: color_location(0),
            format: TextureFormat::Rgba8Unorm,
        }
    );
}

#[test]
fn format_precondition_precedes_color_aspect_check() {
    // Depth32FloatStencil8 requires a feature AND is not a color format. The
    // format precondition (upstream texture/view creation) comes first.
    let described = one_color(view(TextureFormat::Depth32FloatStencil8));
    assert_eq!(
        err(&described, &ctx_with_features(Features::empty())),
        RenderPassError::MissingFeatures(Features::DEPTH32FLOAT_STENCIL8)
    );
    assert_eq!(
        err(&described, &ctx()),
        color_err(ColorAttachmentError::InvalidFormat(
            TextureFormat::Depth32FloatStencil8
        ))
    );
}

#[test]
fn check_multiview_precedes_format_precondition() {
    let features = all_features()
        .difference(Features::MULTIVIEW)
        .difference(Features::TEXTURE_FORMAT_16BIT_NORM);
    let mut context = ctx_with_features(features);
    context.limits.max_multiview_view_count = 4;
    let described = one_color(d2_array_view(TextureFormat::R16Unorm, 2));
    assert_eq!(
        err(&described, &context),
        RenderPassError::MissingFeatures(Features::MULTIVIEW)
    );
}

#[test]
fn format_preconditions_follow_attachment_order() {
    // All features missing: color 0's missing feature wins.
    let described = desc(
        vec![
            Some(color(view(TextureFormat::R16Unorm))),
            Some(color(view(TextureFormat::R64Uint))),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx_with_features(Features::empty())),
        RenderPassError::MissingFeatures(Features::TEXTURE_FORMAT_16BIT_NORM)
    );

    let reversed = desc(
        vec![
            Some(color(view(TextureFormat::R64Uint))),
            Some(color(view(TextureFormat::R16Unorm))),
        ],
        None,
    );
    assert_eq!(
        err(&reversed, &ctx_with_features(Features::empty())),
        RenderPassError::MissingFeatures(Features::TEXTURE_INT64_ATOMIC)
    );

    // The depth-stencil view is touched before color views in phase 2.
    let mut ds_view = view(TextureFormat::Depth32Float);
    ds_view.texture_format = TextureFormat::Depth32FloatStencil8;
    let described = desc(
        vec![Some(color(view(TextureFormat::R16Unorm)))],
        Some(ds_depth(ds_view)),
    );
    assert_eq!(
        err(&described, &ctx_with_features(Features::empty())),
        RenderPassError::MissingFeatures(Features::DEPTH32FLOAT_STENCIL8)
    );
}

// ---------------------------------------------------------------------------
// Multiview
// ---------------------------------------------------------------------------

fn mv_ctx() -> PassValidationContext {
    let mut context = ctx();
    context.limits.max_multiview_view_count = 4;
    context
}

#[test]
fn single_layer_views_have_no_detected_multiview() {
    let d2 = one_color(view(TextureFormat::Rgba8Unorm));
    assert_eq!(ok(&d2, &mv_ctx()).detected_multiview_layer_count, None);

    let d2_array_one = one_color(d2_array_view(TextureFormat::Rgba8Unorm, 1));
    assert_eq!(
        ok(&d2_array_one, &mv_ctx()).detected_multiview_layer_count,
        None
    );

    let d2_array_two = one_color(d2_array_view(TextureFormat::Rgba8Unorm, 2));
    assert_eq!(
        ok(&d2_array_two, &mv_ctx()).detected_multiview_layer_count,
        Some(2)
    );
}

#[test]
fn multiview_requires_the_multiview_feature() {
    let described = one_color(d2_array_view(TextureFormat::Rgba8Unorm, 2));

    let mut no_feature = mv_ctx();
    no_feature.features = all_features().difference(Features::MULTIVIEW);
    assert_eq!(
        err(&described, &no_feature),
        RenderPassError::MissingFeatures(Features::MULTIVIEW)
    );

    // With the feature, the layer count limit (default 0) is checked next.
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::TooManyMultiviewViews
    );
}

#[test]
fn multiview_layer_count_limit_is_inclusive() {
    let mut context = mv_ctx();
    context.limits.max_multiview_view_count = 2;
    assert_eq!(
        ok(
            &one_color(d2_array_view(TextureFormat::Rgba8Unorm, 2)),
            &context
        )
        .detected_multiview_layer_count,
        Some(2)
    );
    assert_eq!(
        err(
            &one_color(d2_array_view(TextureFormat::Rgba8Unorm, 3)),
            &context
        ),
        RenderPassError::TooManyMultiviewViews
    );

    context.limits.max_multiview_view_count = 4;
    assert_eq!(
        ok(
            &one_color(d2_array_view(TextureFormat::Rgba8Unorm, 4)),
            &context
        )
        .detected_multiview_layer_count,
        Some(4)
    );
    assert_eq!(
        err(
            &one_color(d2_array_view(TextureFormat::Rgba8Unorm, 5)),
            &context
        ),
        RenderPassError::TooManyMultiviewViews
    );
}

#[test]
fn multiview_dimension_must_be_d2_array() {
    let mut d2 = view(TextureFormat::Rgba8Unorm);
    d2.array_layer_count = 2;

    let mut d3 = d3_view(TextureFormat::Rgba8Unorm, 4);
    d3.array_layer_count = 2;

    let mut d1 = view(TextureFormat::Rgba8Unorm);
    d1.dimension = TextureViewDimension::D1;
    d1.array_layer_count = 2;

    let views = [d2, d3, d1];
    let mut i = 0;
    while i < views.len() {
        assert_eq!(
            err(&one_color(views[i]), &mv_ctx()),
            RenderPassError::MultiViewDimensionMismatch,
            "view {i}"
        );
        i += 1;
    }
}

#[test]
fn multiview_dimension_check_precedes_feature_and_limit() {
    let mut d2 = view(TextureFormat::Rgba8Unorm);
    d2.array_layer_count = 2;
    let mut context = ctx();
    context.features = all_features().difference(Features::MULTIVIEW);
    context.limits.max_multiview_view_count = 0;
    assert_eq!(
        err(&one_color(d2), &context),
        RenderPassError::MultiViewDimensionMismatch
    );

    // A correctly dimensioned multiview view reaches the feature check.
    let described = one_color(d2_array_view(TextureFormat::Rgba8Unorm, 2));
    assert_eq!(
        err(&described, &context),
        RenderPassError::MissingFeatures(Features::MULTIVIEW)
    );
}

#[test]
fn multiview_layer_counts_must_match() {
    let mismatch_cases: [(AttachmentView, AttachmentView); 3] = [
        (
            d2_array_view(TextureFormat::Rgba8Unorm, 2),
            d2_array_view(TextureFormat::Rgba8Unorm, 4),
        ),
        (
            d2_array_view(TextureFormat::Rgba8Unorm, 2),
            view(TextureFormat::Rgba8Unorm),
        ),
        (
            view(TextureFormat::Rgba8Unorm),
            d2_array_view(TextureFormat::Rgba8Unorm, 2),
        ),
    ];
    let mut i = 0;
    while i < mismatch_cases.len() {
        let described = desc(
            vec![
                Some(color(mismatch_cases[i].0)),
                Some(color(mismatch_cases[i].1)),
            ],
            None,
        );
        assert_eq!(
            err(&described, &mv_ctx()),
            RenderPassError::MultiViewMismatch,
            "case {i}"
        );
        i += 1;
    }

    let matching = desc(
        vec![
            Some(color(d2_array_view(TextureFormat::Rgba8Unorm, 2))),
            Some(color(d2_array_view(TextureFormat::Rgba8Unorm, 2))),
        ],
        None,
    );
    assert_eq!(
        ok(&matching, &mv_ctx()).detected_multiview_layer_count,
        Some(2)
    );

    let matching_with_none = desc(
        vec![
            None,
            Some(color(d2_array_view(TextureFormat::Rgba8Unorm, 2))),
            None,
            Some(color(d2_array_view(TextureFormat::Rgba8Unorm, 2))),
        ],
        None,
    );
    assert_eq!(
        ok(&matching_with_none, &mv_ctx()).detected_multiview_layer_count,
        Some(2)
    );
}

#[test]
fn multiview_check_precedes_renderability() {
    let mut v = d2_array_view(TextureFormat::Rgba8Unorm, 2);
    v.render_extent = Err(TextureViewNotRenderableReason::MipLevelCount(2));

    let mut no_feature = mv_ctx();
    no_feature.features = all_features().difference(Features::MULTIVIEW);
    assert_eq!(
        err(&one_color(v), &no_feature),
        RenderPassError::MissingFeatures(Features::MULTIVIEW)
    );

    // Feature present, limit 0 -> TooManyMultiviewViews before renderability.
    assert_eq!(
        err(&one_color(v), &ctx()),
        RenderPassError::TooManyMultiviewViews
    );

    // Feature and limit present -> renderability is reported.
    assert_eq!(
        err(&one_color(v), &mv_ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: color_location(0),
            reason: TextureViewNotRenderableReason::MipLevelCount(2),
        }
    );
}

#[test]
fn depth_stencil_multiview_is_configured_before_colors() {
    let ds_mv = ds_depth(d2_array_view(TextureFormat::Depth24Plus, 2));

    let mismatch = desc(
        vec![Some(color(view(TextureFormat::Rgba8Unorm)))],
        Some(ds_mv),
    );
    assert_eq!(err(&mismatch, &mv_ctx()), RenderPassError::MultiViewMismatch);

    let matching = desc(
        vec![Some(color(d2_array_view(TextureFormat::Rgba8Unorm, 2)))],
        Some(ds_mv),
    );
    assert_eq!(
        ok(&matching, &mv_ctx()).detected_multiview_layer_count,
        Some(2)
    );

    let mut no_feature = mv_ctx();
    no_feature.features = all_features().difference(Features::MULTIVIEW);
    let described = desc(
        vec![Some(color(d2_array_view(TextureFormat::Rgba8Unorm, 2)))],
        Some(ds_mv),
    );
    assert_eq!(
        err(&described, &no_feature),
        RenderPassError::MissingFeatures(Features::MULTIVIEW)
    );
}

#[test]
fn resolve_view_multiview_is_checked_after_color_view() {
    let mut color_view = d2_array_view(TextureFormat::Rgba8Unorm, 2);
    color_view.sample_count = 4;

    // Resolve view is single-layer while the color view is multi-layer.
    let mismatch = desc(
        vec![Some(color_with_resolve(
            color_view,
            view_samples(TextureFormat::Rgba8Unorm, 1),
        ))],
        None,
    );
    assert_eq!(
        err(&mismatch, &mv_ctx()),
        RenderPassError::MultiViewMismatch
    );

    // Color view is single-layer while the resolve view is multi-layer.
    let mismatch = desc(
        vec![Some(color_with_resolve(
            view_samples(TextureFormat::Rgba8Unorm, 4),
            d2_array_view(TextureFormat::Rgba8Unorm, 2),
        ))],
        None,
    );
    assert_eq!(
        err(&mismatch, &mv_ctx()),
        RenderPassError::MultiViewMismatch
    );

    // Both views are D2Array with 2 layers: multiview configuration matches
    // and the resolve rules accept sample count 4 -> 1.
    let matching = desc(
        vec![Some(color_with_resolve(
            color_view,
            d2_array_view(TextureFormat::Rgba8Unorm, 2),
        ))],
        None,
    );
    let info = ok(&matching, &mv_ctx());
    assert_eq!(info.detected_multiview_layer_count, Some(2));
    assert_eq!(info.sample_count, 4);
}

#[test]
fn full_multiview_mask_is_valid_without_selective_multiview() {
    // Two layers: full mask 0b11.
    let mut described = one_color(d2_array_view(TextureFormat::Rgba8Unorm, 2));
    described.multiview_mask = Some(0b11);
    let info = ok(&described, &mv_ctx());
    assert_eq!(info.detected_multiview_layer_count, Some(2));
    assert_eq!(info.multiview_mask, Some(0b11));

    // Four layers: full mask 0b1111.
    let mut described = one_color(d2_array_view(TextureFormat::Rgba8Unorm, 4));
    described.multiview_mask = Some(0b1111);
    let info = ok(&described, &mv_ctx());
    assert_eq!(info.detected_multiview_layer_count, Some(4));
    assert_eq!(info.multiview_mask, Some(0b1111));

    // Single-layer views: mask bit 0 only is the full mask.
    let mut described = one_color(view(TextureFormat::Rgba8Unorm));
    described.multiview_mask = Some(0b1);
    let info = ok(&described, &mv_ctx());
    assert_eq!(info.detected_multiview_layer_count, None);
    assert_eq!(info.multiview_mask, Some(1));
}

#[test]
fn partial_multiview_mask_requires_selective_multiview() {
    // Two layers, mask 0b01 is partial.
    let mut described = one_color(d2_array_view(TextureFormat::Rgba8Unorm, 2));
    described.multiview_mask = Some(0b01);
    assert_eq!(
        err(&described, &mv_ctx()),
        RenderPassError::MissingSelectiveMultiview
    );
    let mut selective = mv_ctx();
    selective.selective_multiview = true;
    assert_eq!(ok(&described, &selective).multiview_mask, Some(0b01));

    // Four layers, masks 0b0111, 0b1010 and 0b0001 are all partial.
    let masks = [0b0111u32, 0b1010, 0b0001];
    let mut i = 0;
    while i < masks.len() {
        let mut described = one_color(d2_array_view(TextureFormat::Rgba8Unorm, 4));
        described.multiview_mask = Some(masks[i]);
        assert_eq!(
            err(&described, &mv_ctx()),
            RenderPassError::MissingSelectiveMultiview,
            "mask {}",
            masks[i]
        );
        assert_eq!(
            ok(&described, &selective).multiview_mask,
            Some(masks[i]),
            "mask {}",
            masks[i]
        );
        i += 1;
    }
}

#[test]
fn multiview_mask_bits_beyond_detected_layers_are_a_mismatch() {
    // Two layers: any set bit at index >= 2 is out of range.
    let masks = [
        0b100u32,
        0b101,
        0b111,
        0b1000,
        1u32 << 31,
        u32::MAX,
    ];
    let mut i = 0;
    while i < masks.len() {
        let mut described = one_color(d2_array_view(TextureFormat::Rgba8Unorm, 2));
        described.multiview_mask = Some(masks[i]);
        assert_eq!(
            err(&described, &mv_ctx()),
            RenderPassError::MultiViewMismatch,
            "mask {}",
            masks[i]
        );
        i += 1;
    }

    // Single-layer views: any bit other than bit 0 is out of range.
    let single_masks = [0b10u32, 0b11, 0b100];
    let mut i = 0;
    while i < single_masks.len() {
        let mut described = one_color(view(TextureFormat::Rgba8Unorm));
        described.multiview_mask = Some(single_masks[i]);
        assert_eq!(
            err(&described, &mv_ctx()),
            RenderPassError::MultiViewMismatch,
            "mask {}",
            single_masks[i]
        );
        i += 1;
    }

    // Selective multiview does not relax the range check.
    let mut selective = mv_ctx();
    selective.selective_multiview = true;
    let mut described = one_color(d2_array_view(TextureFormat::Rgba8Unorm, 2));
    described.multiview_mask = Some(0b100);
    assert_eq!(
        err(&described, &selective),
        RenderPassError::MultiViewMismatch
    );
}

#[test]
fn multiview_mask_zero_is_a_mismatch() {
    // Upstream's mask is NonZeroU32; the port totalizes Some(0).
    let mut described = one_color(view(TextureFormat::Rgba8Unorm));
    described.multiview_mask = Some(0);
    assert_eq!(
        err(&described, &mv_ctx()),
        RenderPassError::MultiViewMismatch
    );

    let mut described = one_color(d2_array_view(TextureFormat::Rgba8Unorm, 2));
    described.multiview_mask = Some(0);
    assert_eq!(
        err(&described, &mv_ctx()),
        RenderPassError::MultiViewMismatch
    );
}

#[test]
fn multiview_mask_is_checked_after_missing_attachments() {
    let mut described = RenderPassDescriptor::default();
    described.multiview_mask = Some(0b1);
    assert_eq!(err(&described, &mv_ctx()), RenderPassError::MissingAttachments);
}

#[test]
fn large_multiview_layer_count_totalizes_the_full_mask() {
    // 32 layers: upstream's `(1 << detected_mv) - 1` would overflow. The port
    // uses u32::MAX as the full mask.
    let mut context = mv_ctx();
    context.limits.max_multiview_view_count = 32;

    let mut described = one_color(d2_array_view(TextureFormat::Rgba8Unorm, 32));
    described.multiview_mask = Some(u32::MAX);
    let info = ok(&described, &context);
    assert_eq!(info.detected_multiview_layer_count, Some(32));
    assert_eq!(info.multiview_mask, Some(u32::MAX));

    // 0x7fff_ffff has its highest bit below 32 (range ok) but is not full.
    described.multiview_mask = Some(0x7fff_ffff);
    assert_eq!(
        err(&described, &context),
        RenderPassError::MissingSelectiveMultiview
    );

    // 0x8000_0000 is also in range (msb 31 < 32) and partial.
    described.multiview_mask = Some(0x8000_0000);
    assert_eq!(
        err(&described, &context),
        RenderPassError::MissingSelectiveMultiview
    );

    context.selective_multiview = true;
    assert_eq!(ok(&described, &context).multiview_mask, Some(0x8000_0000));
    described.multiview_mask = Some(0x7fff_ffff);
    assert_eq!(ok(&described, &context).multiview_mask, Some(0x7fff_ffff));
}

// ---------------------------------------------------------------------------
// Integration with `validate_texture_view` / `AttachmentView::from_view_info`
// ---------------------------------------------------------------------------

fn view_info(
    texture: &TextureDescriptor,
    view: &TextureViewDescriptor,
    context: &TextureViewValidationContext,
) -> wgpu_rattle::view::TextureViewInfo {
    match validate_texture_view(texture, view, &[], context) {
        Ok(info) => info,
        Err(error) => panic!("expected a valid view, got {error:?}"),
    }
}

fn attachment_from_view(texture: &TextureDescriptor, view: &TextureViewDescriptor) -> AttachmentView {
    let info = view_info(texture, view, &view_ctx(all_features()));
    AttachmentView::from_view_info(&info, texture)
}

fn mip_view(base_mip_level: u32) -> TextureViewDescriptor {
    TextureViewDescriptor {
        range: ImageSubresourceRange {
            base_mip_level,
            mip_level_count: Some(1),
            ..Default::default()
        },
        ..Default::default()
    }
}

#[test]
fn attachment_view_from_view_info_color_pass() {
    let mut texture = texture_2d(TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT);
    texture.mip_level_count = 4;
    // The default view covers all 4 mips and is therefore not renderable;
    // use a single-mip view for the render attachment.
    let view = mip_view(0);
    let info = view_info(&texture, &view, &view_ctx(all_features()));
    let attachment = AttachmentView::from_view_info(&info, &texture);

    assert_eq!(attachment.texture_format, TextureFormat::Rgba8Unorm);
    assert_eq!(attachment.format, TextureFormat::Rgba8Unorm);
    assert_eq!(attachment.sample_count, 1);
    assert_eq!(attachment.dimension, TextureViewDimension::D2);
    assert_eq!(attachment.usage, TextureUsages::RENDER_ATTACHMENT);
    assert_eq!(attachment.aspects, FormatAspects::COLOR);
    assert_eq!(attachment.render_extent, Ok(ext(16, 16, 1)));
    assert_eq!(attachment.array_layer_count, 1);
    assert_eq!(attachment.mip_depth_or_array_layers, 1);

    let pass = ok(&one_color(attachment), &ctx());
    assert_eq!(pass.extent, ext(16, 16, 1));
    assert_eq!(pass.sample_count, 1);

    // A view of mip 2 renders a 4x4 extent.
    let attachment = attachment_from_view(&texture, &mip_view(2));
    assert_eq!(attachment.render_extent, Ok(ext(4, 4, 1)));
    assert_eq!(ok(&one_color(attachment), &ctx()).extent, ext(4, 4, 1));
}

#[test]
fn attachment_view_from_view_info_3d_depth_slice_limit() {
    let mut texture = texture_2d(TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT);
    texture.size = ext(8, 8, 8);
    texture.dimension = TextureDimension::D3;
    texture.mip_level_count = 4;

    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D3),
        range: ImageSubresourceRange {
            base_mip_level: 2,
            mip_level_count: Some(1),
            ..Default::default()
        },
        ..Default::default()
    };
    let info = view_info(&texture, &view, &view_ctx(all_features()));
    assert_eq!(info.render_extent, Ok(ext(2, 2, 1)));
    let attachment = AttachmentView::from_view_info(&info, &texture);
    assert_eq!(attachment.dimension, TextureViewDimension::D3);
    // The selected mip is 2x2x2.
    assert_eq!(attachment.mip_depth_or_array_layers, 2);
    assert_eq!(attachment.render_extent, Ok(ext(2, 2, 1)));

    let mut at_last_slice = color(attachment);
    at_last_slice.depth_slice = Some(1);
    let pass = ok(&desc(vec![Some(at_last_slice)], None), &ctx());
    assert_eq!(pass.extent, ext(2, 2, 1));

    let mut past_last_slice = color(attachment);
    past_last_slice.depth_slice = Some(2);
    assert_eq!(
        err(&desc(vec![Some(past_last_slice)], None), &ctx()),
        color_err(ColorAttachmentError::DepthSliceLimit {
            given: 2,
            limit: 2,
        })
    );

    let missing_slice = color(attachment);
    assert_eq!(
        err(&desc(vec![Some(missing_slice)], None), &ctx()),
        color_err(ColorAttachmentError::MissingDepthSlice)
    );

    // The base mip has all 8 depth slices; slice 7 is the last valid one.
    let base_view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D3),
        range: ImageSubresourceRange {
            base_mip_level: 0,
            mip_level_count: Some(1),
            ..Default::default()
        },
        ..Default::default()
    };
    let base = attachment_from_view(&texture, &base_view);
    assert_eq!(base.mip_depth_or_array_layers, 8);
    let mut slice_seven = color(base);
    slice_seven.depth_slice = Some(7);
    assert_eq!(
        ok(&desc(vec![Some(slice_seven)], None), &ctx()).extent,
        ext(8, 8, 1)
    );
}

#[test]
fn attachment_view_from_view_info_depth_stencil_pass() {
    let texture = texture_2d(
        TextureFormat::Depth24Plus,
        TextureUsages::RENDER_ATTACHMENT,
    );
    let info = view_info(&texture, &TextureViewDescriptor::default(), &view_ctx(all_features()));
    let attachment = AttachmentView::from_view_info(&info, &texture);
    assert_eq!(attachment.format, TextureFormat::Depth24Plus);
    assert_eq!(attachment.aspects, FormatAspects::DEPTH);

    let pass = ok(&desc(vec![], Some(ds_depth(attachment))), &ctx());
    assert_eq!(pass.extent, ext(16, 16, 1));
    assert!(!pass.is_depth_read_only);
    assert!(pass.is_stencil_read_only);
}

#[test]
fn attachment_view_from_view_info_aspect_specific_ds_view_is_not_renderable() {
    // A DepthOnly view of a Depth24PlusStencil8 texture is a valid view, but
    // its aspects are a proper subset of the texture's, so upstream
    // `render_extent` is `Err(Aspects(DEPTH))` and the pass rejects it.
    let texture = texture_2d(
        TextureFormat::Depth24PlusStencil8,
        TextureUsages::RENDER_ATTACHMENT,
    );
    let view = TextureViewDescriptor {
        range: ImageSubresourceRange {
            aspect: TextureAspect::DepthOnly,
            ..Default::default()
        },
        ..Default::default()
    };
    let info = view_info(&texture, &view, &view_ctx(all_features()));
    assert_eq!(info.format, TextureFormat::Depth24Plus);
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Aspects(FormatAspects::DEPTH))
    );
    let attachment = AttachmentView::from_view_info(&info, &texture);

    assert_eq!(
        err(&desc(vec![], Some(ds_depth(attachment))), &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: AttachmentErrorLocation::Depth,
            reason: TextureViewNotRenderableReason::Aspects(FormatAspects::DEPTH),
        }
    );

    // As a color attachment the same view is not renderable before its
    // invalid color aspect is considered.
    assert_eq!(
        err(&one_color(attachment), &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: color_location(0),
            reason: TextureViewNotRenderableReason::Aspects(FormatAspects::DEPTH),
        }
    );
}

#[test]
fn attachment_view_from_view_info_msaa_resolve_pass() {
    let mut msaa_texture = texture_2d(TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT);
    msaa_texture.sample_count = 4;
    let resolve_texture = texture_2d(TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT);

    let msaa_info = view_info(
        &msaa_texture,
        &TextureViewDescriptor::default(),
        &view_ctx(all_features()),
    );
    let resolve_info = view_info(
        &resolve_texture,
        &TextureViewDescriptor::default(),
        &view_ctx(all_features()),
    );
    let color_view = AttachmentView::from_view_info(&msaa_info, &msaa_texture);
    let resolve_view = AttachmentView::from_view_info(&resolve_info, &resolve_texture);
    assert_eq!(color_view.sample_count, 4);
    assert_eq!(resolve_view.sample_count, 1);

    let described = desc(
        vec![Some(color_with_resolve(color_view, resolve_view))],
        None,
    );
    let pass = ok(&described, &ctx());
    assert_eq!(pass.sample_count, 4);
    assert_eq!(pass.extent, ext(16, 16, 1));

    // The same pass fails if the resolve format lacks MULTISAMPLE_RESOLVE.
    let context = ctx_without_flag(
        TextureFormat::Rgba8Unorm,
        TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE,
    );
    assert_eq!(
        err(&described, &context),
        RenderPassError::UnsupportedResolveTargetFormat {
            location: resolve_location(0),
            format: TextureFormat::Rgba8Unorm,
        }
    );
}

#[test]
fn attachment_view_from_view_info_usage_not_renderable() {
    let usage = TextureUsages::COPY_SRC.union(TextureUsages::COPY_DST);
    let texture = texture_2d(TextureFormat::Rgba8Unorm, usage);
    let info = view_info(&texture, &TextureViewDescriptor::default(), &view_ctx(all_features()));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Usage(usage))
    );
    let attachment = AttachmentView::from_view_info(&info, &texture);
    assert_eq!(
        err(&one_color(attachment), &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: color_location(0),
            reason: TextureViewNotRenderableReason::Usage(usage),
        }
    );
}

#[test]
fn attachment_view_from_view_info_multiview_pass() {
    let mut texture = texture_2d(TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT);
    texture.size = ext(16, 16, 4);
    let info = view_info(&texture, &TextureViewDescriptor::default(), &view_ctx(all_features()));
    assert_eq!(info.dimension, TextureViewDimension::D2Array);
    assert_eq!(info.array_layer_count, 4);
    let attachment = AttachmentView::from_view_info(&info, &texture);
    assert_eq!(attachment.dimension, TextureViewDimension::D2Array);
    assert_eq!(attachment.array_layer_count, 4);
    assert_eq!(attachment.render_extent, Ok(ext(16, 16, 1)));

    let mut described = one_color(attachment);
    let pass = ok(&described, &mv_ctx());
    assert_eq!(pass.detected_multiview_layer_count, Some(4));

    // Default `max_multiview_view_count` is 0.
    assert_eq!(err(&described, &ctx()), RenderPassError::TooManyMultiviewViews);

    // Full mask 0b1111 works; partial mask needs selective multiview.
    described.multiview_mask = Some(0b1111);
    assert_eq!(ok(&described, &mv_ctx()).multiview_mask, Some(0b1111));
    described.multiview_mask = Some(0b0011);
    assert_eq!(
        err(&described, &mv_ctx()),
        RenderPassError::MissingSelectiveMultiview
    );
}

#[test]
fn attachment_view_from_view_info_mip_level_count_reason() {
    let mut texture = texture_2d(TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT);
    texture.mip_level_count = 4;
    let view = TextureViewDescriptor {
        range: ImageSubresourceRange {
            mip_level_count: Some(2),
            ..Default::default()
        },
        ..Default::default()
    };
    let info = view_info(&texture, &view, &view_ctx(all_features()));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::MipLevelCount(2))
    );
    let attachment = AttachmentView::from_view_info(&info, &texture);
    assert_eq!(
        err(&one_color(attachment), &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: color_location(0),
            reason: TextureViewNotRenderableReason::MipLevelCount(2),
        }
    );
}

#[test]
fn attachment_view_from_view_info_d1_dimension_reason() {
    let mut texture = texture_2d(TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT);
    texture.dimension = TextureDimension::D1;
    texture.size = ext(16, 1, 1);
    let info = view_info(&texture, &TextureViewDescriptor::default(), &view_ctx(all_features()));
    assert_eq!(info.dimension, TextureViewDimension::D1);
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Dimension(
            TextureViewDimension::D1
        ))
    );
    let attachment = AttachmentView::from_view_info(&info, &texture);
    assert_eq!(
        err(&one_color(attachment), &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: color_location(0),
            reason: TextureViewNotRenderableReason::Dimension(TextureViewDimension::D1),
        }
    );
}

#[test]
fn attachment_view_from_view_info_swizzle_reason() {
    let texture = texture_2d(TextureFormat::Rgba8Unorm, TextureUsages::RENDER_ATTACHMENT);
    let swizzle = non_identity_swizzle();
    let view = TextureViewDescriptor {
        swizzle,
        ..Default::default()
    };
    let info = view_info(&texture, &view, &view_ctx(all_features()));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Swizzle(swizzle))
    );
    let attachment = AttachmentView::from_view_info(&info, &texture);
    assert_eq!(
        err(&one_color(attachment), &ctx()),
        RenderPassError::TextureViewIsNotRenderable {
            location: color_location(0),
            reason: TextureViewNotRenderableReason::Swizzle(swizzle),
        }
    );
}

// ---------------------------------------------------------------------------
// Additional phase-2 ordering coverage
// ---------------------------------------------------------------------------

#[test]
fn extent_mismatch_precedes_color_aspect_check() {
    // Second attachment has a non-color aspect (Depth) but a byte-costable
    // view format; it is also 32x32. `add_view`'s extent check runs first.
    let mut bad_aspect = view_ext(TextureFormat::Rgba8Unorm, ext(32, 32, 1));
    bad_aspect.aspects = FormatAspects::DEPTH;
    let described = desc(
        vec![
            Some(color(view_ext(TextureFormat::Rgba8Unorm, ext(64, 64, 1)))),
            Some(color(bad_aspect)),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::AttachmentsDimensionMismatch {
            expected_location: color_location(0),
            expected_extent: ext(64, 64, 1),
            actual_location: color_location(1),
            actual_extent: ext(32, 32, 1),
        }
    );

    // With matching extents the view reaches the color aspect check.
    let mut bad_aspect = view(TextureFormat::Rgba8Unorm);
    bad_aspect.aspects = FormatAspects::DEPTH;
    let matching_extent = desc(
        vec![
            Some(color(view(TextureFormat::Rgba8Unorm))),
            Some(color(bad_aspect)),
        ],
        None,
    );
    assert_eq!(
        err(&matching_extent, &ctx()),
        color_err(ColorAttachmentError::InvalidFormat(
            TextureFormat::Rgba8Unorm
        ))
    );
}

#[test]
fn earlier_attachment_errors_precede_later_ones() {
    // Color 1 has a non-color aspect; color 2 mismatches the extent. Color
    // 1's InvalidFormat is reported before color 2 is reached (its 8-byte
    // cost keeps the all-formats byte check harmless at index 0).
    let mut bad_aspect = view(TextureFormat::Rgba8Unorm);
    bad_aspect.aspects = FormatAspects::DEPTH;
    let described = desc(
        vec![
            Some(color(view(TextureFormat::Rgba8Unorm))),
            Some(color(bad_aspect)),
            Some(color(view_ext(TextureFormat::Rgba8Unorm, ext(32, 32, 1)))),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        color_err(ColorAttachmentError::InvalidFormat(
            TextureFormat::Rgba8Unorm
        ))
    );

    // Color 1 is 32x32 and color 2 has a non-color aspect: color 1's extent
    // mismatch is reported before color 2 is reached.
    let mut bad_aspect = view(TextureFormat::Rgba8Unorm);
    bad_aspect.aspects = FormatAspects::DEPTH;
    let described = desc(
        vec![
            Some(color(view(TextureFormat::Rgba8Unorm))),
            Some(color(view_ext(TextureFormat::Rgba8Unorm, ext(32, 32, 1)))),
            Some(color(bad_aspect)),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        RenderPassError::AttachmentsDimensionMismatch {
            expected_location: color_location(0),
            expected_extent: ext(64, 64, 1),
            actual_location: color_location(1),
            actual_extent: ext(32, 32, 1),
        }
    );
}

#[test]
fn bytes_per_sample_precedes_later_attachment_renderability() {
    // Limit 7: two Rgba8 color attachments cost 16, so the byte-cost error
    // at index 0 is reported before index 1's renderability error.
    let mut second = view(TextureFormat::Rgba8Unorm);
    second.render_extent = Err(TextureViewNotRenderableReason::MipLevelCount(2));
    let described = desc(
        vec![
            Some(color(view(TextureFormat::Rgba8Unorm))),
            Some(color(second)),
        ],
        None,
    );
    let mut context = ctx();
    context.limits.max_color_attachment_bytes_per_sample = 7;
    assert_eq!(
        err(&described, &context),
        color_err(ColorAttachmentError::TooManyBytesPerSample {
            total: 16,
            limit: 7,
        })
    );
}

#[test]
fn first_color_attachment_error_precedes_later_sample_count_mismatch() {
    // Color 0 is a depth format; color 1 has a different sample count.
    // Color 0's format check fires before color 1's `add_view`.
    let described = desc(
        vec![
            Some(color(view(TextureFormat::Depth24Plus))),
            Some(color(view_samples(TextureFormat::Rgba8Unorm, 4))),
        ],
        None,
    );
    assert_eq!(
        err(&described, &ctx()),
        color_err(ColorAttachmentError::InvalidFormat(
            TextureFormat::Depth24Plus
        ))
    );
}

#[test]
fn depth32float_stencil8_combined_attachment_is_valid_with_feature() {
    let mut attachment = ds_both(view(TextureFormat::Depth32FloatStencil8));
    attachment.depth = PassChannel::operational(LoadOp::Clear(Some(0.5)), StoreOp::Store);
    attachment.stencil = PassChannel::operational(LoadOp::Clear(Some(7)), StoreOp::Discard);
    let info = ok(&desc(vec![], Some(attachment)), &ctx());
    assert!(!info.is_depth_read_only);
    assert!(!info.is_stencil_read_only);
    let ds = info.depth_stencil.unwrap();
    assert_eq!(ds.format, TextureFormat::Depth32FloatStencil8);
    assert_eq!(ds.depth.clear_value(), 0.5);
    assert_eq!(ds.stencil.clear_value(), 7);

    assert_eq!(
        err(&desc(vec![], Some(attachment)), &ctx_with_features(Features::empty())),
        RenderPassError::MissingFeatures(Features::DEPTH32FLOAT_STENCIL8)
    );
}

#[test]
fn resolve_view_check_multiview_precedes_format_precondition() {
    // Color is single-layer; resolve has 2 layers and a missing feature.
    // `check_multiview` on the resolve view runs before its format
    // precondition, reporting MultiViewMismatch.
    let mut context = mv_ctx();
    context.features = all_features().difference(Features::TEXTURE_FORMAT_16BIT_NORM);
    let described = desc(
        vec![Some(color_with_resolve(
            view_samples(TextureFormat::Rgba8Unorm, 4),
            d2_array_view(TextureFormat::R16Unorm, 2),
        ))],
        None,
    );
    assert_eq!(
        err(&described, &context),
        RenderPassError::MultiViewMismatch
    );
}

#[test]
fn resolve_precondition_precedes_resolve_sample_count() {
    // The resolve view is not renderable (allowed usages) and also has the
    // wrong sample count: the format precondition fires first.
    let context = ctx_with_allowed_usages(TextureFormat::Bgra8Unorm, TextureUsages::COPY_SRC);
    let described = desc(
        vec![Some(color_with_resolve(
            view_samples(TextureFormat::Rgba8Unorm, 4),
            view_samples(TextureFormat::Bgra8Unorm, 4),
        ))],
        None,
    );
    assert_eq!(
        err(&described, &context),
        RenderPassError::TextureViewFormatNotRenderable {
            location: resolve_location(0),
            format: TextureFormat::Bgra8Unorm,
        }
    );
}

// ---------------------------------------------------------------------------
// Exhaustive per-format classification
// ---------------------------------------------------------------------------

#[test]
fn every_format_as_color_attachment_matches_its_aspects_and_byte_cost() {
    let formats = TextureFormat::all_formats();
    let color_aspects = FormatAspects::COLOR
        .union(FormatAspects::PLANE_0)
        .union(FormatAspects::PLANE_1)
        .union(FormatAspects::PLANE_2);
    let mut i = 0;
    while i < formats.len() {
        let format = formats[i];
        let aspect_ok = FormatAspects::from_format(format).intersects(color_aspects);
        let byte_cost_ok = target_pixel_byte_cost(format).is_some();
        let result = validate_render_pass(&one_color(view(format)), &ctx());
        if aspect_ok && byte_cost_ok {
            // All features are enabled, the format table allows rendering and
            // one 64x64 attachment fits the default 32-byte limit.
            match result {
                Ok(info) => assert_eq!(info.sample_count, 1, "{format:?}"),
                Err(error) => panic!("expected Ok for {format:?}, got {error:?}"),
            }
        } else if !aspect_ok {
            // Depth / stencil aspects are not color aspects.
            assert_eq!(
                result,
                Err(color_err(ColorAttachmentError::InvalidFormat(format))),
                "{format:?}"
            );
        } else {
            // Compressed, planar and Rgb9e5Ufloat formats have no WebGPU
            // color-attachment byte cost: upstream panics in
            // `validate_color_attachment_bytes_per_sample`; the port returns
            // UnsupportedTargetFormat.
            assert_eq!(
                result,
                Err(color_err(ColorAttachmentError::UnsupportedTargetFormat(
                    format
                ))),
                "{format:?}"
            );
        }
        i += 1;
    }
}

#[test]
fn every_format_as_depth_stencil_attachment_matches_is_depth_stencil_format() {
    let formats = TextureFormat::all_formats();
    let mut i = 0;
    while i < formats.len() {
        let format = formats[i];
        let depth: PassChannel<Option<f32>> = if format.has_depth_aspect() {
            PassChannel::operational(LoadOp::Clear(Some(0.5)), StoreOp::Store)
        } else {
            PassChannel::read_only()
        };
        let stencil: PassChannel<Option<u32>> = if format.has_stencil_aspect() {
            PassChannel::operational(LoadOp::Clear(Some(1)), StoreOp::Store)
        } else {
            PassChannel::read_only()
        };
        let attachment = RenderPassDepthStencilAttachment {
            view: view(format),
            depth,
            stencil,
        };
        let described = desc(vec![], Some(attachment));
        let result = validate_render_pass(&described, &ctx());
        if format.is_depth_stencil_format() {
            let info = match result {
                Ok(info) => info,
                Err(error) => panic!("expected Ok for {format:?}, got {error:?}"),
            };
            assert_eq!(
                info.is_depth_read_only,
                !format.has_depth_aspect(),
                "{format:?}"
            );
            assert_eq!(
                info.is_stencil_read_only,
                !format.has_stencil_aspect(),
                "{format:?}"
            );
            assert_eq!(info.sample_count, 1, "{format:?}");
            assert_eq!(
                info.depth_stencil.unwrap().format,
                format,
                "{format:?}"
            );
        } else {
            assert_eq!(
                result,
                Err(attachment_err(
                    AttachmentError::InvalidDepthStencilAttachmentFormat(format)
                )),
                "{format:?}"
            );
        }
        i += 1;
    }
}
