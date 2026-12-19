//! Independent auditor probes for the phase-2 batch:
//! `pass.rs` (render-pass validation), `bind_group_resource.rs`
//! (bind-group resource entries) and `format_features.rs`.
//!
//! These are *not* a second full implementation. Each probe picks a point in
//! the upstream check order where two rules conflict and asserts which error
//! wins, or checks a success-path arrangement (sorted entries, dynamic records,
//! late-sized bindings). The expected winner was read from the pinned upstream
//! source (`wgpu-core/src/command/render.rs`,
//! `wgpu-core/src/device/resource.rs`, `wgpu-core/src/binding_model.rs`), not
//! from `src/pass.rs` / `src/bind_group_resource.rs`.
//!
//! `format_features.rs` is not re-probed here: the owner suite already runs an
//! exhaustive differential against `wgpu-types` 31.0.1 (118 formats x 16
//! toggle masks x TEXTURE_ATOMIC, every aspect), and the pinned snapshot's
//! `guaranteed_format_features` / `sample_type` were diffed byte-identical to
//! 31.0.1 by the auditor.

use wgpu_rattle::bind_group::{
    BindGroupLayoutEntry, BindingType, SamplerBindingType, ShaderStages, StorageTextureAccess,
    TextureSampleType,
};
use wgpu_rattle::bind_group_resource::{
    validate_bind_group, validate_bind_group_entry, AccelerationStructureResource,
    BindGroupEntry, BindGroupValidationContext, BindingResource, BufferBinding, BufferResource,
    CreateBindGroupError, ExternalTextureResource, SamplerResource, TextureBindingUse,
    TextureViewResource,
};
use wgpu_rattle::binding::BufferBindingType;
use wgpu_rattle::extent::{Extent3d, TextureViewDimension};
use wgpu_rattle::flags::{
    BufferUsages, DownlevelFlags, Features, TextureFormatFeatureFlags, TextureUsages,
};
use wgpu_rattle::format::{TextureFormat, TextureFormatFeatures};
use wgpu_rattle::limits::Limits;
use wgpu_rattle::pass::{
    AttachmentError, AttachmentErrorLocation, AttachmentView, Color, ColorAttachmentError,
    LoadOp, PassChannel, PassValidationContext, RenderPassColorAttachment, RenderPassDescriptor,
    RenderPassDepthStencilAttachment, RenderPassError, RenderPassInfo, ResolvedPassChannel,
    StoreOp, validate_render_pass,
};
use wgpu_rattle::pipeline::FormatFeaturesEntry;
use wgpu_rattle::view::{FormatAspects, TextureViewNotRenderableReason};

// ---------------------------------------------------------------------------
// pass.rs helpers
// ---------------------------------------------------------------------------

fn fmt(format: TextureFormat, flags: TextureFormatFeatureFlags) -> FormatFeaturesEntry {
    FormatFeaturesEntry {
        format,
        features: TextureFormatFeatures {
            allowed_usages: TextureUsages::all(),
            flags,
        },
    }
}

/// Context with every format renderable and all format flags set (including
/// MULTISAMPLE_RESOLVE).
fn pctx() -> PassValidationContext {
    let mut c = PassValidationContext::new(
        Limits::defaults(),
        Features::empty(),
        DownlevelFlags::empty(),
    );
    let mut table: Vec<FormatFeaturesEntry> = Vec::new();
    for f in TextureFormat::all_formats() {
        table.push(fmt(f, TextureFormatFeatureFlags::KNOWN));
    }
    c.format_features = table;
    c
}

fn pctx_without_resolve(format: TextureFormat) -> PassValidationContext {
    let mut c = pctx();
    let mut i = 0;
    while i < c.format_features.len() {
        if c.format_features[i].format == format {
            c.format_features[i].features.flags = TextureFormatFeatureFlags(
                TextureFormatFeatureFlags::KNOWN.0
                    & !TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE.0,
            );
        }
        i += 1;
    }
    c
}

fn view(format: TextureFormat) -> AttachmentView {
    AttachmentView {
        texture_format: format,
        format,
        sample_count: 1,
        dimension: TextureViewDimension::D2,
        usage: TextureUsages::RENDER_ATTACHMENT,
        aspects: FormatAspects::from_format(format),
        render_extent: Ok(Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        }),
        array_layer_count: 1,
        mip_depth_or_array_layers: 1,
    }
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

fn color_with_resolve(v: AttachmentView, resolve: AttachmentView) -> RenderPassColorAttachment {
    let mut c = color(v);
    c.resolve_target = Some(resolve);
    c
}

fn ds_both(v: AttachmentView) -> RenderPassDepthStencilAttachment {
    RenderPassDepthStencilAttachment {
        view: v,
        depth: PassChannel::operational(LoadOp::Clear(Some(1.0)), StoreOp::Store),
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

fn one(c: RenderPassColorAttachment) -> RenderPassDescriptor {
    desc(vec![Some(c)], None)
}

fn color_err(e: ColorAttachmentError) -> RenderPassError {
    RenderPassError::ColorAttachment(e)
}

fn attach_err(e: AttachmentError) -> RenderPassError {
    RenderPassError::InvalidAttachment(e)
}

fn loc_color(index: usize) -> AttachmentErrorLocation {
    AttachmentErrorLocation::Color {
        index,
        resolve: false,
    }
}

fn loc_resolve(index: usize) -> AttachmentErrorLocation {
    AttachmentErrorLocation::Color {
        index,
        resolve: true,
    }
}

// ---------------------------------------------------------------------------
// probe group 1: phase-1 (begin_render_pass_inner / fill_arc_desc) precedence
// ---------------------------------------------------------------------------

#[test]
fn pass_phase_one_precedence_probes() {
    // Upstream fill_arc_desc checks the color-attachment count first, before
    // any per-attachment op. Even with strict compliance and DontCare, the
    // count error wins.
    let mut c = pctx();
    c.limits.max_color_attachments = 1;
    c.strict_webgpu_compliance = true;
    let mut dc = color(view(TextureFormat::Rgba8Unorm));
    dc.load_op = LoadOp::DontCare;
    let d = desc(vec![Some(dc.clone()), Some(dc)], None);
    assert_eq!(
        validate_render_pass(&d, &c),
        Err(color_err(ColorAttachmentError::TooMany {
            given: 2,
            limit: 1
        }))
    );

    // Strict DontCare is checked before the transient op-pair rule.
    let mut tv = view(TextureFormat::Rgba8Unorm);
    tv.usage = TextureUsages::TRANSIENT_ATTACHMENT;
    let mut ta = color(tv);
    ta.load_op = LoadOp::DontCare;
    ta.store_op = StoreOp::Store;
    let d = one(ta.clone());
    let mut strict = pctx();
    strict.strict_webgpu_compliance = true;
    assert_eq!(
        validate_render_pass(&d, &strict),
        Err(color_err(
            ColorAttachmentError::LoadOpDontCareUnderStrictWebgpuCompliance
        ))
    );
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(color_err(
            ColorAttachmentError::InvalidTransientAttachmentOp((
                LoadOp::DontCare,
                StoreOp::Store
            ))
        ))
    );

    // Color slots are scanned in index order: slot 0's transient op error wins
    // over slot 1's strict DontCare error.
    let mut bad0 = color(tv);
    bad0.load_op = LoadOp::Clear(Color::BLACK);
    bad0.store_op = StoreOp::Store;
    let mut dc1 = color(view(TextureFormat::Rgba8Unorm));
    dc1.load_op = LoadOp::DontCare;
    let d = desc(vec![Some(bad0), Some(dc1)], None);
    assert_eq!(
        validate_render_pass(&d, &strict),
        Err(color_err(
            ColorAttachmentError::InvalidTransientAttachmentOp((
                LoadOp::Clear(Color::BLACK),
                StoreOp::Store
            ))
        ))
    );

    // Phase-1 color ops precede the depth-stencil format check.
    let mut bad = color(tv);
    bad.load_op = LoadOp::Clear(Color::BLACK);
    bad.store_op = StoreOp::Store;
    let mut bad_ds = ds_both(view(TextureFormat::Rgba8Unorm));
    bad_ds.depth = PassChannel::operational(LoadOp::Load, StoreOp::Store);
    let d = desc(vec![Some(bad)], Some(bad_ds));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(color_err(
            ColorAttachmentError::InvalidTransientAttachmentOp((
                LoadOp::Clear(Color::BLACK),
                StoreOp::Store
            ))
        ))
    );

    // Depth-stencil format precedes every depth/stencil channel rule.
    let mut bad_ds = ds_both(view(TextureFormat::Rgba8Unorm));
    bad_ds.depth = PassChannel {
        load_op: None,
        store_op: None,
        read_only: false,
    };
    let d = desc(vec![], Some(bad_ds));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(attach_err(
            AttachmentError::InvalidDepthStencilAttachmentFormat(TextureFormat::Rgba8Unorm)
        ))
    );

    // Phase-1 depth channel resolution precedes phase-2 renderability: the
    // color view is not renderable (usage), but the depth NoLoad error wins.
    let mut nonrender = view(TextureFormat::Rgba8Unorm);
    nonrender.usage = TextureUsages::TEXTURE_BINDING;
    nonrender.render_extent = Err(TextureViewNotRenderableReason::Usage(
        TextureUsages::TEXTURE_BINDING,
    ));
    let mut depth = ds_both(view(TextureFormat::Depth24Plus));
    depth.stencil = PassChannel::read_only();
    depth.depth = PassChannel {
        load_op: None,
        store_op: Some(StoreOp::Store),
        read_only: false,
    };
    let d = desc(vec![Some(color(nonrender))], Some(depth));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(attach_err(AttachmentError::NoLoad))
    );

    // Read-only depth beats an operational stencil problem (depth first).
    let mut depth = ds_both(view(TextureFormat::Depth24PlusStencil8));
    depth.depth = PassChannel {
        load_op: Some(LoadOp::Load),
        store_op: None,
        read_only: true,
    };
    depth.stencil = PassChannel {
        load_op: None,
        store_op: None,
        read_only: false,
    };
    let d = desc(vec![], Some(depth));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(attach_err(AttachmentError::ReadOnlyWithLoad))
    );
}

// ---------------------------------------------------------------------------
// probe group 2: depth/stencil channel resolution and no-aspect rules
// ---------------------------------------------------------------------------

#[test]
fn pass_depth_stencil_channel_probes() {
    // No-aspect rules: Depth24Plus has no stencil aspect.
    let mut depth = ds_both(view(TextureFormat::Depth24Plus));
    depth.stencil = PassChannel {
        load_op: Some(LoadOp::Clear(Some(7))),
        store_op: Some(StoreOp::Store),
        read_only: false,
    };
    depth.depth = PassChannel::operational(LoadOp::Load, StoreOp::Store);
    let d = desc(vec![], Some(depth));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(attach_err(AttachmentError::StencilOpsWithoutAspect {
            format: TextureFormat::Depth24Plus,
            ops: (Some(LoadOp::Clear(Some(7))), Some(StoreOp::Store)),
        }))
    );

    // Stencil8 has no depth aspect.
    let mut depth = ds_both(view(TextureFormat::Stencil8));
    depth.depth = PassChannel {
        load_op: Some(LoadOp::Clear(Some(1.0))),
        store_op: None,
        read_only: false,
    };
    depth.stencil = PassChannel::operational(LoadOp::Load, StoreOp::Store);
    let d = desc(vec![], Some(depth));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(attach_err(AttachmentError::DepthOpsWithoutAspect {
            format: TextureFormat::Stencil8,
            ops: (Some(LoadOp::Clear(Some(1.0))), None),
        }))
    );

    // Stencil clear: None clears to 0, supplied values are masked to 8 bits.
    let mut depth = ds_both(view(TextureFormat::Stencil8));
    depth.depth = PassChannel::read_only();
    depth.stencil = PassChannel::operational(LoadOp::Clear(Some(0x1FF)), StoreOp::Store);
    let d = desc(vec![], Some(depth));
    let info = validate_render_pass(&d, &pctx()).expect("stencil-only pass");
    assert_eq!(info.depth_stencil.expect("ds").stencil, ResolvedPassChannel::Operational(
        wgpu_rattle::pass::Operations {
            load: LoadOp::Clear(0xFF),
            store: StoreOp::Store,
        }
    ));

    let mut depth = ds_both(view(TextureFormat::Stencil8));
    depth.depth = PassChannel::read_only();
    depth.stencil = PassChannel::operational(LoadOp::Clear(None), StoreOp::Discard);
    let d = desc(vec![], Some(depth));
    let info = validate_render_pass(&d, &pctx()).expect("stencil clear None");
    assert_eq!(info.depth_stencil.expect("ds").stencil, ResolvedPassChannel::Operational(
        wgpu_rattle::pass::Operations {
            load: LoadOp::Clear(0),
            store: StoreOp::Discard,
        }
    ));

    // Clear(None) is NoClearValue and wins over the missing store.
    let mut depth = ds_both(view(TextureFormat::Depth24Plus));
    depth.stencil = PassChannel::read_only();
    depth.depth = PassChannel {
        load_op: Some(LoadOp::Clear(None)),
        store_op: None,
        read_only: false,
    };
    let d = desc(vec![], Some(depth));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(attach_err(AttachmentError::NoClearValue))
    );

    // Out-of-range depth clear (and NaN) is ClearValueOutOfRange before NoStore.
    let mut depth = ds_both(view(TextureFormat::Depth24Plus));
    depth.stencil = PassChannel::read_only();
    depth.depth = PassChannel {
        load_op: Some(LoadOp::Clear(Some(1.5))),
        store_op: None,
        read_only: false,
    };
    let d = desc(vec![], Some(depth));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(attach_err(AttachmentError::ClearValueOutOfRange(1.5)))
    );
    let mut depth = ds_both(view(TextureFormat::Depth24Plus));
    depth.stencil = PassChannel::read_only();
    depth.depth = PassChannel {
        load_op: Some(LoadOp::Clear(Some(f32::NAN))),
        store_op: None,
        read_only: false,
    };
    let d = desc(vec![], Some(depth));
    match validate_render_pass(&d, &pctx()) {
        Err(RenderPassError::InvalidAttachment(AttachmentError::ClearValueOutOfRange(v))) => {
            assert!(v.is_nan());
        }
        other => panic!("expected ClearValueOutOfRange(NaN), got {other:?}"),
    }

    // Strict DontCare on a depth channel is reported during resolution.
    let mut depth = ds_both(view(TextureFormat::Depth24Plus));
    depth.stencil = PassChannel::read_only();
    depth.depth = PassChannel::operational(LoadOp::DontCare, StoreOp::Store);
    let d = desc(vec![], Some(depth));
    let mut strict = pctx();
    strict.strict_webgpu_compliance = true;
    assert_eq!(
        validate_render_pass(&d, &strict),
        Err(attach_err(
            AttachmentError::LoadOpDontCareUnderStrictWebgpuCompliance
        ))
    );

    // Read-only ordering: load first, then store.
    let mut depth = ds_both(view(TextureFormat::Depth24Plus));
    depth.stencil = PassChannel::read_only();
    depth.depth = PassChannel {
        load_op: Some(LoadOp::Load),
        store_op: Some(StoreOp::Store),
        read_only: true,
    };
    let d = desc(vec![], Some(depth));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(attach_err(AttachmentError::ReadOnlyWithLoad))
    );
    let mut depth = ds_both(view(TextureFormat::Depth24Plus));
    depth.stencil = PassChannel::read_only();
    depth.depth = PassChannel {
        load_op: None,
        store_op: Some(StoreOp::Store),
        read_only: true,
    };
    let d = desc(vec![], Some(depth));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(attach_err(AttachmentError::ReadOnlyWithStore))
    );

    // Transient depth: a read-only channel with no ops is the transient error;
    // a both-ops channel is checked for the (Clear|DontCare)+Discard pair even
    // if read_only is set.
    let mut tv = view(TextureFormat::Depth24Plus);
    tv.usage = TextureUsages::TRANSIENT_ATTACHMENT;
    let mut depth = ds_both(tv);
    depth.stencil = PassChannel::read_only();
    depth.depth = PassChannel::read_only();
    let d = desc(vec![], Some(depth));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(attach_err(AttachmentError::ReadOnlyTransientDepthAttachment))
    );
    let mut tv = view(TextureFormat::Depth24Plus);
    tv.usage = TextureUsages::TRANSIENT_ATTACHMENT;
    let mut depth = ds_both(tv);
    depth.stencil = PassChannel::read_only();
    depth.depth = PassChannel {
        load_op: Some(LoadOp::Clear(Some(0.5))),
        store_op: Some(StoreOp::Store),
        read_only: true,
    };
    let d = desc(vec![], Some(depth));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(attach_err(AttachmentError::InvalidTransientDepthAttachmentOps((
            LoadOp::Clear(Some(0.5)),
            StoreOp::Store
        ))))
    );
    let mut tv = view(TextureFormat::Depth24Plus);
    tv.usage = TextureUsages::TRANSIENT_ATTACHMENT;
    let mut depth = ds_both(tv);
    depth.stencil = PassChannel::read_only();
    depth.depth = PassChannel::operational(LoadOp::Clear(Some(0.5)), StoreOp::Discard);
    let d = desc(vec![], Some(depth));
    let info = validate_render_pass(&d, &pctx()).expect("transient clear+discard");
    assert!(info.is_depth_read_only == false);
    assert!(info.is_stencil_read_only == true);
}

// ---------------------------------------------------------------------------
// probe group 3: attachment geometry, D3 depth slices, multiview
// ---------------------------------------------------------------------------

#[test]
fn pass_attachment_geometry_and_multiview_probes() {
    // Depth-stencil attachment fixes the extent before colors are seen.
    let mut depth = ds_both(view(TextureFormat::Depth24Plus));
    depth.stencil = PassChannel::read_only();
    let mut small = view(TextureFormat::Rgba8Unorm);
    small.render_extent = Ok(Extent3d {
        width: 32,
        height: 32,
        depth_or_array_layers: 1,
    });
    let d = desc(vec![Some(color(small))], Some(depth));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(RenderPassError::AttachmentsDimensionMismatch {
            expected_location: AttachmentErrorLocation::Depth,
            expected_extent: Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1
            },
            actual_location: loc_color(0),
            actual_extent: Extent3d {
                width: 32,
                height: 32,
                depth_or_array_layers: 1
            },
        })
    );

    // add_view checks extent before sample count.
    let mut c1 = view(TextureFormat::Rgba8Unorm);
    c1.sample_count = 4;
    c1.render_extent = Ok(Extent3d {
        width: 32,
        height: 32,
        depth_or_array_layers: 1,
    });
    c1.array_layer_count = 1;
    let d = desc(
        vec![Some(color(view(TextureFormat::Rgba8Unorm))), Some(color(c1))],
        None,
    );
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(RenderPassError::AttachmentsDimensionMismatch {
            expected_location: loc_color(0),
            expected_extent: Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1
            },
            actual_location: loc_color(1),
            actual_extent: Extent3d {
                width: 32,
                height: 32,
                depth_or_array_layers: 1
            },
        })
    );

    // Same extent, different sample count.
    let mut four = view(TextureFormat::Rgba8Unorm);
    four.sample_count = 4;
    let d = desc(vec![Some(color(four)), Some(color(view(TextureFormat::Rgba8Unorm)))], None);
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(RenderPassError::AttachmentSampleCountMismatch {
            expected_location: loc_color(0),
            expected_samples: 4,
            actual_location: loc_color(1),
            actual_samples: 1,
        })
    );

    // D3 depth-slice rules.
    let mut d3 = view(TextureFormat::Rgba8Unorm);
    d3.dimension = TextureViewDimension::D3;
    d3.mip_depth_or_array_layers = 4;
    let mut a = color(d3);
    a.depth_slice = Some(4);
    assert_eq!(
        validate_render_pass(&one(a.clone()), &pctx()),
        Err(color_err(ColorAttachmentError::DepthSliceLimit {
            given: 4,
            limit: 4
        }))
    );
    a.depth_slice = None;
    assert_eq!(
        validate_render_pass(&one(a.clone()), &pctx()),
        Err(color_err(ColorAttachmentError::MissingDepthSlice))
    );
    a.depth_slice = Some(3);
    assert!(validate_render_pass(&one(a), &pctx()).is_ok());
    let mut a = color(view(TextureFormat::Rgba8Unorm));
    a.depth_slice = Some(0);
    assert_eq!(
        validate_render_pass(&one(a), &pctx()),
        Err(color_err(ColorAttachmentError::UnneededDepthSlice))
    );

    // A >1-layer view must be D2Array, before feature/limit checks.
    let mut mv = view(TextureFormat::Rgba8Unorm);
    mv.dimension = TextureViewDimension::D2Array;
    mv.array_layer_count = 2;
    let mut c = pctx();
    c.features = Features::MULTIVIEW;
    c.limits.max_multiview_view_count = 4;
    let info: RenderPassInfo =
        validate_render_pass(&one(color(mv)), &c).expect("2-layer D2Array with MULTIVIEW");
    assert_eq!(info.detected_multiview_layer_count, Some(2));
    assert_eq!(info.sample_count, 1);

    // Without the feature: MissingFeatures(MULTIVIEW).
    let mut c_no = pctx();
    c_no.features = Features::empty();
    assert_eq!(
        validate_render_pass(&one(color(mv)), &c_no),
        Err(RenderPassError::MissingFeatures(Features::MULTIVIEW))
    );

    // With the feature but a smaller limit: TooManyMultiviewViews.
    let mut c_small = pctx();
    c_small.features = Features::MULTIVIEW;
    c_small.limits.max_multiview_view_count = 1;
    assert_eq!(
        validate_render_pass(&one(color(mv)), &c_small),
        Err(RenderPassError::TooManyMultiviewViews)
    );

    // A multi-layer view that is not D2Array is a dimension mismatch.
    let mut bad = view(TextureFormat::Rgba8Unorm);
    bad.array_layer_count = 2;
    assert_eq!(
        validate_render_pass(&one(color(bad)), &c),
        Err(RenderPassError::MultiViewDimensionMismatch)
    );

    // First view sets the multiview configuration; a later different count
    // (including single-layer after multi-layer) is a mismatch, checked before
    // the feature requirement.
    let mut mv3 = view(TextureFormat::Rgba8Unorm);
    mv3.dimension = TextureViewDimension::D2Array;
    mv3.array_layer_count = 3;
    let d = desc(vec![Some(color(mv)), Some(color(mv3))], None);
    assert_eq!(validate_render_pass(&d, &c), Err(RenderPassError::MultiViewMismatch));
    let mut single = view(TextureFormat::Rgba8Unorm);
    single.array_layer_count = 1;
    let d = desc(vec![Some(color(single)), Some(color(mv))], None);
    assert_eq!(
        validate_render_pass(&d, &c_no),
        Err(RenderPassError::MultiViewMismatch)
    );

    // Multiview mask (detected 2 layers).
    let mut d = one(color(mv));
    d.multiview_mask = Some(1);
    assert_eq!(
        validate_render_pass(&d, &c),
        Err(RenderPassError::MissingSelectiveMultiview)
    );
    let mut sel = c.clone();
    sel.selective_multiview = true;
    assert!(validate_render_pass(&d, &sel).is_ok());
    d.multiview_mask = Some(3);
    assert!(validate_render_pass(&d, &c).is_ok());
    d.multiview_mask = Some(4);
    assert_eq!(validate_render_pass(&d, &c), Err(RenderPassError::MultiViewMismatch));
    d.multiview_mask = Some(0);
    assert_eq!(validate_render_pass(&d, &c), Err(RenderPassError::MultiViewMismatch));

    // MissingAttachments precedes mask validation.
    let mut empty = desc(vec![], None);
    empty.multiview_mask = Some(2);
    assert_eq!(
        validate_render_pass(&empty, &c),
        Err(RenderPassError::MissingAttachments)
    );
}

// ---------------------------------------------------------------------------
// probe group 4: resolve-target order and bytes-per-sample
// ---------------------------------------------------------------------------

#[test]
fn pass_resolve_and_bytes_probes() {
    // Valid: 4x source, 1x resolve, same format, MULTISAMPLE_RESOLVE set.
    let mut four = view(TextureFormat::Rgba8Unorm);
    four.sample_count = 4;
    let one_sample = view(TextureFormat::Rgba8Unorm);
    let d = one(color_with_resolve(four, one_sample));
    let info = validate_render_pass(&d, &pctx()).expect("resolve");
    assert_eq!(info.sample_count, 4);
    assert_eq!(info.extent.width, 64);

    let mut four = view(TextureFormat::Rgba8Unorm);
    four.sample_count = 4;

    // Sample-count rule: src must be multisampled and dst single-sampled.
    let d = one(color_with_resolve(view(TextureFormat::Rgba8Unorm), one_sample));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(RenderPassError::InvalidResolveSampleCounts {
            location: loc_resolve(0),
            src: 1,
            dst: 1,
        })
    );
    let mut four_dst = view(TextureFormat::Rgba8Unorm);
    four_dst.sample_count = 4;
    let d = one(color_with_resolve(four, four_dst));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(RenderPassError::InvalidResolveSampleCounts {
            location: loc_resolve(0),
            src: 4,
            dst: 4,
        })
    );

    // Format mismatch wins over the MULTISAMPLE_RESOLVE feature check.
    let d = one(color_with_resolve(four, view(TextureFormat::Bgra8Unorm)));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(RenderPassError::MismatchedResolveTextureFormat {
            location: loc_resolve(0),
            src: TextureFormat::Rgba8Unorm,
            dst: TextureFormat::Bgra8Unorm,
        })
    );

    // Unsupported resolve format: no MULTISAMPLE_RESOLVE flag on the resolve
    // view's resolved format (checked after sample counts and format equality).
    let d = one(color_with_resolve(four, view(TextureFormat::Rgba8Unorm)));
    assert_eq!(
        validate_render_pass(&d, &pctx_without_resolve(TextureFormat::Rgba8Unorm)),
        Err(RenderPassError::UnsupportedResolveTargetFormat {
            location: loc_resolve(0),
            format: TextureFormat::Rgba8Unorm,
        })
    );

    // Transient resolve target is checked after the format flags.
    let mut tv = view(TextureFormat::Rgba8Unorm);
    tv.usage = TextureUsages::TRANSIENT_ATTACHMENT;
    let d = one(color_with_resolve(four, tv));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(RenderPassError::InvalidTransientResolveTarget {
            location: loc_resolve(0),
        })
    );

    // Resolve extent mismatch: expected location is the color attachment,
    // actual is the resolve target.
    let mut small = view(TextureFormat::Rgba8Unorm);
    small.render_extent = Ok(Extent3d {
        width: 32,
        height: 32,
        depth_or_array_layers: 1,
    });
    let d = one(color_with_resolve(four, small));
    assert_eq!(
        validate_render_pass(&d, &pctx()),
        Err(RenderPassError::AttachmentsDimensionMismatch {
            expected_location: loc_color(0),
            expected_extent: Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1
            },
            actual_location: loc_resolve(0),
            actual_extent: Extent3d {
                width: 32,
                height: 32,
                depth_or_array_layers: 1
            },
        })
    );

    // check_multiview(resolve_view) runs before the other resolve checks:
    // the color is single-layer, the resolve view is a 2-layer D2Array, so the
    // result is MultiViewMismatch even though its format differs.
    let mut rm = view(TextureFormat::Bgra8Unorm);
    rm.dimension = TextureViewDimension::D2Array;
    rm.array_layer_count = 2;
    let d = one(color_with_resolve(view(TextureFormat::Rgba8Unorm), rm));
    assert_eq!(validate_render_pass(&d, &pctx()), Err(RenderPassError::MultiViewMismatch));

    // Color-attachment bytes-per-sample is checked before the resolve target
    // rules for the same attachment.
    let mut bytes_ctx = pctx();
    bytes_ctx.limits.max_color_attachment_bytes_per_sample = 8;
    let d = one(color_with_resolve(
        view(TextureFormat::Rgba32Float),
        view(TextureFormat::Rgba8Unorm),
    ));
    assert_eq!(
        validate_render_pass(&d, &bytes_ctx),
        Err(color_err(ColorAttachmentError::TooManyBytesPerSample {
            total: 16,
            limit: 8,
        }))
    );
}

// ---------------------------------------------------------------------------
// bind_group_resource.rs helpers
// ---------------------------------------------------------------------------

fn bctx() -> BindGroupValidationContext {
    BindGroupValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
        format_features: TextureFormatFeatures {
            allowed_usages: TextureUsages::all(),
            flags: TextureFormatFeatureFlags::KNOWN,
        },
        float32_filterable: false,
    }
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

fn uniform_type(min_binding_size: Option<u64>, dynamic: bool) -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Uniform,
        has_dynamic_offset: dynamic,
        min_binding_size,
    }
}

fn storage_ro_type(min_binding_size: Option<u64>) -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size,
    }
}

fn buffer(size: u64, usage: BufferUsages, offset: u64, binding_size: Option<u64>) -> BindingResource {
    BindingResource::Buffer(BufferBinding::new(
        BufferResource::new(size, usage),
        offset,
        binding_size,
    ))
}

fn uniform_buffer(size: u64, offset: u64, binding_size: Option<u64>) -> BindingResource {
    buffer(size, BufferUsages::UNIFORM, offset, binding_size)
}

fn tview(
    format: TextureFormat,
    dimension: TextureViewDimension,
    sample_count: u32,
    aspects: FormatAspects,
    usage: TextureUsages,
) -> TextureViewResource {
    TextureViewResource::new(format, dimension, sample_count, aspects, usage)
}

fn sampled_view(format: TextureFormat) -> TextureViewResource {
    tview(
        format,
        TextureViewDimension::D2,
        1,
        FormatAspects::from_format(format),
        TextureUsages::TEXTURE_BINDING,
    )
}

// ---------------------------------------------------------------------------
// probe group 5: bind_group_resource precedence
// ---------------------------------------------------------------------------

#[test]
fn bind_group_resource_precedence_probes() {
    // Entry count is checked before a missing declaration.
    let layout = vec![layout_entry(5, uniform_type(None, false))];
    let entries = vec![
        BindGroupEntry::new(0, uniform_buffer(1024, 0, None)),
        BindGroupEntry::new(0, uniform_buffer(1024, 0, None)),
    ];
    assert_eq!(
        validate_bind_group(&layout, &entries, &bctx()),
        Err(CreateBindGroupError::BindingsNumMismatch {
            actual: 2,
            expected: 1
        })
    );

    // Declaration lookup happens before any resource inspection: the entry
    // carries a buffer with the wrong usage/type, but binding 9 is absent.
    let entries = vec![BindGroupEntry::new(9, uniform_buffer(1024, 0, None))];
    assert_eq!(
        validate_bind_group(&layout, &entries, &bctx()),
        Err(CreateBindGroupError::MissingBindingDeclaration(9))
    );

    // Array checks precede element validation: a too-short sampler array is a
    // length mismatch even though its only element is also wrong.
    let layout = vec![with_count(layout_entry(0, BindingType::Sampler(SamplerBindingType::Filtering)), 2)];
    let entries = vec![BindGroupEntry::new(
        0,
        BindingResource::SamplerArray(vec![SamplerResource::new(false, true)]),
    )];
    assert_eq!(
        validate_bind_group(&layout, &entries, &bctx()),
        Err(CreateBindGroupError::BindingArrayLengthMismatch {
            actual: 1,
            expected: 2
        })
    );
    let mut partial = bctx();
    partial.features = Features::PARTIALLY_BOUND_BINDING_ARRAY;
    // With partial binding allowed, the array length passes and the element's
    // sampling-type error is reported.
    assert_eq!(
        validate_bind_group(&layout, &entries, &partial),
        Err(CreateBindGroupError::WrongSamplerComparison {
            binding: 0,
            layout_cmp: false,
            sampler_cmp: true,
        })
    );

    // Buffer offset alignment precedes usage and range checks.
    let layout = vec![layout_entry(0, uniform_type(None, false))];
    let entries = vec![BindGroupEntry::new(
        0,
        uniform_buffer(1024, 1, None),
    )];
    match validate_bind_group(&layout, &entries, &bctx()) {
        Err(CreateBindGroupError::UnalignedBufferOffset {
            offset,
            alignment,
            limit_name,
        }) => {
            assert_eq!(offset, 1);
            assert_eq!(alignment, 256);
            assert_eq!(limit_name, "min_uniform_buffer_offset_alignment");
        }
        other => panic!("expected UnalignedBufferOffset, got {other:?}"),
    }

    // Duplicate bindings are reported only after every entry validates: a
    // duplicate pair whose second entry is a valid binding is DuplicateBinding,
    // and the smallest duplicate binding is reported.
    let layout = vec![
        layout_entry(4, uniform_type(None, false)),
        layout_entry(7, uniform_type(None, false)),
    ];
    let entries = vec![
        BindGroupEntry::new(7, uniform_buffer(1024, 0, None)),
        BindGroupEntry::new(7, uniform_buffer(1024, 0, None)),
    ];
    assert_eq!(
        validate_bind_group(&layout, &entries, &bctx()),
        Err(CreateBindGroupError::DuplicateBinding(7))
    );

    // Per-entry error on the would-be duplicate wins over DuplicateBinding.
    let entries = vec![
        BindGroupEntry::new(7, uniform_buffer(1024, 0, None)),
        BindGroupEntry::new(7, buffer(1024, BufferUsages::empty(), 0, None)),
    ];
    assert_eq!(
        validate_bind_group(&layout, &entries, &bctx()),
        Err(CreateBindGroupError::MissingBufferUsage {
            required: BufferUsages::UNIFORM,
            provided: BufferUsages::empty(),
        })
    );

    // DepthStencilAspect is checked before the declaration type match: a
    // depth+stencil view bound to a Sampler declaration reports the aspect
    // error, not WrongBindingType.
    let layout = vec![layout_entry(0, BindingType::Sampler(SamplerBindingType::Filtering))];
    let ds_view = tview(
        TextureFormat::Depth24PlusStencil8,
        TextureViewDimension::D2,
        1,
        FormatAspects::DEPTH.union(FormatAspects::STENCIL),
        TextureUsages::TEXTURE_BINDING,
    );
    let entries = vec![BindGroupEntry::new(0, BindingResource::TextureView(ds_view))];
    assert_eq!(
        validate_bind_group(&layout, &entries, &bctx()),
        Err(CreateBindGroupError::DepthStencilAspect)
    );

    // Texture binding order: multisample flag, then sample type, then
    // dimension, then texture_binding_view_dimension, then usage.
    let layout = vec![layout_entry(
        0,
        BindingType::Texture {
            sample_type: TextureSampleType::Uint,
            view_dimension: TextureViewDimension::D2,
            multisampled: true,
        },
    )];
    let entries = vec![BindGroupEntry::new(
        0,
        BindingResource::TextureView(sampled_view(TextureFormat::Rgba8Unorm)),
    )];
    assert_eq!(
        validate_bind_group(&layout, &entries, &bctx()),
        Err(CreateBindGroupError::InvalidTextureMultisample {
            binding: 0,
            layout_multisampled: true,
            view_samples: 1,
        })
    );

    let layout = vec![layout_entry(
        0,
        BindingType::Texture {
            sample_type: TextureSampleType::Uint,
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        },
    )];
    let entries = vec![BindGroupEntry::new(
        0,
        BindingResource::TextureView(sampled_view(TextureFormat::Rgba8Unorm)),
    )];
    assert_eq!(
        validate_bind_group(&layout, &entries, &bctx()),
        Err(CreateBindGroupError::InvalidTextureSampleType {
            binding: 0,
            layout_sample_type: TextureSampleType::Uint,
            view_format: TextureFormat::Rgba8Unorm,
            view_sample_type: TextureSampleType::Float { filterable: true },
        })
    );

    // Dimension check follows the sample-type compatibility check.
    let mut wrong_dim = sampled_view(TextureFormat::Rgba8Unorm);
    wrong_dim.dimension = TextureViewDimension::D2Array;
    let layout = vec![layout_entry(
        0,
        BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: true },
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        },
    )];
    let entries = vec![BindGroupEntry::new(0, BindingResource::TextureView(wrong_dim))];
    assert_eq!(
        validate_bind_group(&layout, &entries, &bctx()),
        Err(CreateBindGroupError::InvalidTextureDimension {
            binding: 0,
            layout_dimension: TextureViewDimension::D2,
            view_dimension: TextureViewDimension::D2Array,
        })
    );

    // texture_binding_view_dimension is checked after view dimension.
    let mut wrong_tbvd = sampled_view(TextureFormat::Rgba8Unorm);
    wrong_tbvd.dimension = TextureViewDimension::D2Array;
    wrong_tbvd.texture_binding_view_dimension = Some(TextureViewDimension::D2);
    let layout = vec![layout_entry(
        0,
        BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: true },
            view_dimension: TextureViewDimension::D2Array,
            multisampled: false,
        },
    )];
    let entries = vec![BindGroupEntry::new(0, BindingResource::TextureView(wrong_tbvd))];
    assert_eq!(
        validate_bind_group(&layout, &entries, &bctx()),
        Err(CreateBindGroupError::InvalidTextureBindingViewDimension {
            binding: 0,
            view_dimension: TextureViewDimension::D2Array,
            texture_binding_view_dimension: TextureViewDimension::D2,
        })
    );

    // Usage check comes last in the Texture arm.
    let mut no_usage = sampled_view(TextureFormat::Rgba8Unorm);
    no_usage.usage = TextureUsages::empty();
    let layout = vec![layout_entry(
        0,
        BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: true },
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        },
    )];
    let entries = vec![BindGroupEntry::new(0, BindingResource::TextureView(no_usage))];
    assert_eq!(
        validate_bind_group(&layout, &entries, &bctx()),
        Err(CreateBindGroupError::MissingTextureUsage {
            required: TextureUsages::TEXTURE_BINDING,
            provided: TextureUsages::empty(),
        })
    );
}

// ---------------------------------------------------------------------------
// probe group 6: storage/external/TLAS and success-path arrangement
// ---------------------------------------------------------------------------

#[test]
fn bind_group_resource_uses_and_arrangement_probes() {
    // Storage access -> TextureBindingUse mapping.
    for (access, expected) in [
        (StorageTextureAccess::ReadOnly, TextureBindingUse::StorageReadOnly),
        (StorageTextureAccess::WriteOnly, TextureBindingUse::StorageWriteOnly),
        (StorageTextureAccess::ReadWrite, TextureBindingUse::StorageReadWrite),
        (StorageTextureAccess::Atomic, TextureBindingUse::StorageAtomic),
    ] {
        let layout = vec![layout_entry(
            0,
            BindingType::StorageTexture {
                access,
                format: TextureFormat::Rgba8Unorm,
                view_dimension: TextureViewDimension::D2,
            },
        )];
        let mut v = sampled_view(TextureFormat::Rgba8Unorm);
        v.usage = TextureUsages::STORAGE_BINDING;
        let info = validate_bind_group_entry(
            &layout[0],
            &BindGroupEntry::new(0, BindingResource::TextureView(v)),
            &bctx(),
        )
        .expect("storage view");
        assert_eq!(info.texture_uses, vec![expected]);
    }

    // Storage mip-count and swizzle checks.
    let layout = vec![layout_entry(
        0,
        BindingType::StorageTexture {
            access: StorageTextureAccess::ReadOnly,
            format: TextureFormat::Rgba8Unorm,
            view_dimension: TextureViewDimension::D2,
        },
    )];
    let mut two_mips = sampled_view(TextureFormat::Rgba8Unorm);
    two_mips.usage = TextureUsages::STORAGE_BINDING;
    two_mips.mip_level_count = 2;
    assert_eq!(
        validate_bind_group_entry(
            &layout[0],
            &BindGroupEntry::new(0, BindingResource::TextureView(two_mips)),
            &bctx()
        ),
        Err(CreateBindGroupError::InvalidStorageTextureMipLevelCount {
            binding: 0,
            mip_level_count: 2,
        })
    );

    // ExternalTexture declaration via a texture view: format/sample/usage
    // checks, and success reports Sampled.
    let layout = vec![layout_entry(0, BindingType::ExternalTexture)];
    let info = validate_bind_group_entry(
        &layout[0],
        &BindGroupEntry::new(
            0,
            BindingResource::TextureView(sampled_view(TextureFormat::Rgba8Unorm)),
        ),
        &bctx(),
    )
    .expect("external view");
    assert_eq!(info.texture_uses, vec![TextureBindingUse::Sampled]);
    let mut wrong_format = sampled_view(TextureFormat::R16Float);
    wrong_format.usage = TextureUsages::TEXTURE_BINDING;
    assert_eq!(
        validate_bind_group_entry(
            &layout[0],
            &BindGroupEntry::new(0, BindingResource::TextureView(wrong_format)),
            &bctx()
        ),
        Err(CreateBindGroupError::InvalidExternalTextureFormat {
            binding: 0,
            format: TextureFormat::R16Float,
        })
    );
    // Pre-built external texture only checks the declaration kind.
    assert!(validate_bind_group_entry(
        &layout[0],
        &BindGroupEntry::new(0, BindingResource::ExternalTexture(ExternalTextureResource::new())),
        &bctx()
    )
    .is_ok());
    let wrong_decl = vec![layout_entry(0, uniform_type(None, false))];
    assert_eq!(
        validate_bind_group_entry(
            &wrong_decl[0],
            &BindGroupEntry::new(0, BindingResource::ExternalTexture(ExternalTextureResource::new())),
            &bctx()
        ),
        Err(CreateBindGroupError::WrongBindingType {
            binding: 0,
            actual: uniform_type(None, false),
            expected: "ExternalTexture",
        })
    );

    // TLAS vertex-return flag gate.
    let layout = vec![layout_entry(
        0,
        BindingType::AccelerationStructure { vertex_return: true },
    )];
    assert_eq!(
        validate_bind_group_entry(
            &layout[0],
            &BindGroupEntry::new(
                0,
                BindingResource::AccelerationStructure(AccelerationStructureResource::new(false))
            ),
            &bctx()
        ),
        Err(CreateBindGroupError::MissingTLASVertexReturn { binding: 0 })
    );
    assert!(validate_bind_group_entry(
        &layout[0],
        &BindGroupEntry::new(
            0,
            BindingResource::AccelerationStructure(AccelerationStructureResource::new(true))
        ),
        &bctx()
    )
    .is_ok());

    // Arrangement: sorted entries, dynamic info sorted by binding, late-sized
    // bindings in ascending layout binding order regardless of layout slice or
    // descriptor order.
    let layout = vec![
        layout_entry(5, uniform_type(None, false)),
        layout_entry(9, BindingType::Sampler(SamplerBindingType::Filtering)),
        layout_entry(2, uniform_type(Some(16), true)),
        layout_entry(0, storage_ro_type(None)),
    ];
    let entries = vec![
        BindGroupEntry::new(
            9,
            BindingResource::Sampler(SamplerResource::new(true, false)),
        ),
        BindGroupEntry::new(
            0,
            buffer(1024, BufferUsages::STORAGE, 256, None),
        ),
        BindGroupEntry::new(2, uniform_buffer(1024, 256, Some(64))),
        BindGroupEntry::new(5, uniform_buffer(1024, 256, None)),
    ];
    let out = validate_bind_group(&layout, &entries, &bctx()).expect("valid group");
    let bindings: Vec<u32> = out.entries.iter().map(|e| e.binding).collect();
    assert_eq!(bindings, vec![0, 2, 5, 9]);
    assert_eq!(out.late_sized_bindings.len(), 2);
    assert_eq!(out.late_sized_bindings[0].binding, 0);
    assert_eq!(out.late_sized_bindings[0].size, 768);
    assert_eq!(out.late_sized_bindings[1].binding, 5);
    assert_eq!(out.late_sized_bindings[1].size, 768);
    assert_eq!(out.dynamic_binding_info.len(), 1);
    assert_eq!(out.dynamic_binding_info[0].binding_idx, 2);
    assert_eq!(out.dynamic_binding_info[0].buffer_size, 1024);
    assert_eq!(out.dynamic_binding_info[0].binding_range_start, 256);
    assert_eq!(out.dynamic_binding_info[0].binding_range_end, 320);
    assert_eq!(out.dynamic_binding_info[0].maximum_dynamic_offset, 704);

    // Descriptor order does not change the success arrangement.
    let mut reversed = entries.clone();
    reversed.reverse();
    let out_r = validate_bind_group(&layout, &reversed, &bctx()).expect("reversed valid group");
    assert_eq!(out_r, out);

    // Buffer array: per-element dynamic records keep element order, and the
    // last element's effective size becomes the late-sized binding size.
    let layout = vec![with_count(
        layout_entry(0, uniform_type(None, true)),
        2,
    )];
    let entries = vec![BindGroupEntry::new(
        0,
        BindingResource::BufferArray(vec![
            BufferBinding::new(BufferResource::new(1024, BufferUsages::UNIFORM), 0, Some(64)),
            BufferBinding::new(BufferResource::new(1024, BufferUsages::UNIFORM), 0, Some(128)),
        ]),
    )];
    let out = validate_bind_group(&layout, &entries, &bctx()).expect("dynamic array");
    assert_eq!(out.late_sized_bindings, vec![wgpu_rattle::bind_group_resource::LateSizedBufferBinding { binding: 0, size: 128 }]);
    assert_eq!(out.dynamic_binding_info.len(), 2);
    assert_eq!(out.dynamic_binding_info[0].maximum_dynamic_offset, 960);
    assert_eq!(out.dynamic_binding_info[1].maximum_dynamic_offset, 896);

    // Two dynamic bindings sorted by binding index.
    let layout = vec![
        layout_entry(5, uniform_type(None, true)),
        layout_entry(2, uniform_type(None, true)),
    ];
    let entries = vec![
        BindGroupEntry::new(5, uniform_buffer(1024, 0, None)),
        BindGroupEntry::new(2, uniform_buffer(1024, 0, None)),
    ];
    let out = validate_bind_group(&layout, &entries, &bctx()).expect("two dynamic");
    let idx: Vec<u32> = out.dynamic_binding_info.iter().map(|d| d.binding_idx).collect();
    assert_eq!(idx, vec![2, 5]);
    // And the two dynamic-offset checks run in that same sorted order.
    let limits = Limits::defaults();
    let err = out.validate_dynamic_offsets(0, &[1, 0], &limits);
    assert!(err.is_err());
}
