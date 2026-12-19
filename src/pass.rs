//! Render pass descriptor validation (next batch).
//!
//! This module ports the host-independent descriptor checks of
//! `wgpu-core/src/command/render.rs` at pinned wgpu commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`:
//!
//! * `CommandEncoder::begin_render_pass_inner` and its `fill_arc_desc` helper
//!   (`render.rs` ~1882-2200): color attachment count, color transient and
//!   `DontCare` ops, depth-stencil attachment format and ops, and
//!   [`PassChannel`] resolution (`render.rs` ~105-180);
//! * `RenderPassInfo::start` (`render.rs` ~1226-1788): multiview checks, view
//!   renderability, pass extent and sample-count consistency, color aspect
//!   validity, 3D depth-slice rules, color-attachment bytes per sample, and
//!   resolve-target rules;
//! * the validation-relevant variants of [`AttachmentErrorLocation`],
//!   [`ColorAttachmentError`], [`AttachmentError`] and
//!   `RenderPassErrorInner` (`render.rs` ~779-1050), flattened into
//!   [`RenderPassError`] (the port has no error scopes).
//!
//! Nothing here touches a device, resource tracker, command encoder or HAL.
//! The caller supplies pure views ([`AttachmentView`]) and a
//! [`PassValidationContext`].
//!
//! # Inputs
//!
//! [`AttachmentView`] is the subset of upstream `TextureView` that a render
//! pass reads: its source texture format, resolved view format, sample
//! count, view dimension, resolved usage, aspects, render-extent result,
//! array-layer count and the selected mip's `depth_or_array_layers`. Build it
//! from a validated [`TextureViewInfo`] with [`AttachmentView::from_view_info`].
//!
//! [`LoadOp`] mirrors `wgpu_types::LoadOp` minus the opaque
//! `LoadOpDontCare` safety token: the port represents `DontCare` as a unit
//! variant. [`Color`] is the RGBA clear-value carrier for color attachments;
//! like upstream, this module never range-checks color clear values.
//! [`PassChannel`] mirrors upstream's unvalidated channel type, and
//! [`Operations`] / [`ResolvedPassChannel`] mirror upstream's resolved forms.
//!
//! # Checked order
//!
//! Upstream validates a render pass in two phases, and the port preserves
//! that split so the first failing check determines the error.
//!
//! ## Phase 1 — `begin_render_pass_inner` / `fill_arc_desc`
//!
//! (Upstream reports these errors when `begin_render_pass` is called.)
//!
//! 1. `color_attachments.len() > limits.max_color_attachments` — all slots,
//!    including `None`, count — -> [`ColorAttachmentError::TooMany`].
//! 2. Each `Some` color attachment in index order:
//!    1. `LoadOp::DontCare` with strict WebGPU compliance ->
//!       [`ColorAttachmentError::LoadOpDontCareUnderStrictWebgpuCompliance`];
//!    2. `TRANSIENT_ATTACHMENT` in the view usage and `(load_op, store_op)`
//!       not `(Clear(_) | DontCare)` + `Discard` ->
//!       [`ColorAttachmentError::InvalidTransientAttachmentOp`].
//! 3. The depth-stencil attachment, if present:
//!    1. `!format.is_depth_stencil_format()` ->
//!       [`AttachmentError::InvalidDepthStencilAttachmentFormat`];
//!    2. if the view usage contains `TRANSIENT_ATTACHMENT`, depth then
//!       stencil: `(load_op, store_op)` both supplied and not
//!       `(Clear(_) | DontCare)` + `Discard` ->
//!       [`AttachmentError::InvalidTransientDepthAttachmentOps`] /
//!       [`AttachmentError::InvalidTransientStencilAttachmentOps`]; a
//!       read-only channel without both ops present ->
//!       [`AttachmentError::ReadOnlyTransientDepthAttachment`] /
//!       [`AttachmentError::ReadOnlyTransientStencilAttachment`] (a read-only
//!       channel *with* both ops present falls through to the resolve step,
//!       exactly as upstream's match arms do);
//!    3. the depth channel: read-only checks first
//!       ([`AttachmentError::ReadOnlyWithLoad`], then
//!       [`AttachmentError::ReadOnlyWithStore`]), otherwise
//!       [`AttachmentError::NoLoad`], clear-value handling
//!       ([`AttachmentError::NoClearValue`],
//!       [`AttachmentError::ClearValueOutOfRange`]), `DontCare` strictness
//!       ([`AttachmentError::LoadOpDontCareUnderStrictWebgpuCompliance`]),
//!       then [`AttachmentError::NoStore`]; a format without a depth aspect
//!       rejects any depth load/store op with
//!       [`AttachmentError::DepthOpsWithoutAspect`] (otherwise read-only);
//!    4. the stencil channel, with the same checks, then
//!       [`AttachmentError::StencilOpsWithoutAspect`] for a format without a
//!       stencil aspect. Stencil clear values are masked exactly like
//!       upstream's `convert_stencil_value`: `LoadOp::Clear(None)` becomes
//!       `Clear(0)` and `Some(value)` is masked with `& 255` for an 8-bit
//!       stencil format.
//!
//! ## Phase 2 — `RenderPassInfo::start`
//!
//! (Upstream reports these errors when the pass is ended / encoded.)
//!
//! 4. The depth-stencil attachment, if present, before any color attachment:
//!    1. `check_multiview` (see below);
//!    2. format preconditions (see below);
//!    3. view renderability: `render_extent` is `Err(reason)` ->
//!       [`RenderPassError::TextureViewIsNotRenderable`] with location
//!       [`AttachmentErrorLocation::Depth`];
//!    4. extent consistency: the first valid view fixes the pass extent; a
//!       different extent -> [`RenderPassError::AttachmentsDimensionMismatch`];
//!    5. sample-count consistency: the first valid view fixes the pass sample
//!       count; a different count ->
//!       [`RenderPassError::AttachmentSampleCountMismatch`].
//! 5. Each `Some` color attachment in index order, interleaving each
//!    attachment's resolve checks before moving to the next index:
//!    1. `check_multiview` on the (unresolved) view;
//!    2. format preconditions;
//!    3. view renderability (location `Color { index, resolve: false }`);
//!    4. extent consistency;
//!    5. sample-count consistency;
//!    6. color aspect validity: the view aspects must intersect
//!       `COLOR | PLANE_0 | PLANE_1 | PLANE_2` ->
//!       [`ColorAttachmentError::InvalidFormat`];
//!    7. 3D depth slice: for a `D3` view, `depth_slice` is required
//!       ([`ColorAttachmentError::MissingDepthSlice`]) and must be less than
//!       `mip_depth_or_array_layers` ([`ColorAttachmentError::DepthSliceLimit`]);
//!       for any other view dimension `depth_slice` must be absent
//!       ([`ColorAttachmentError::UnneededDepthSlice`]);
//!    8. bytes per sample over **all** `Some` color formats in the pass (not
//!       just the ones seen so far), in slot order ->
//!       [`ColorAttachmentError::TooManyBytesPerSample`];
//!    9. resolve target, if present:
//!        1. `check_multiview` on the resolve view;
//!        2. format preconditions (location `Color { index, resolve: true }`);
//!        3. view renderability (resolve location);
//!        4. extent consistency: the resolve extent must equal the color
//!           view's extent; `expected_location` is the color attachment's
//!           location and `expected_extent` is the pass extent;
//!        5. sample counts: `color.samples != 1 || resolve.samples != 1` ->
//!           [`RenderPassError::InvalidResolveSampleCounts`] (`src` is the
//!           color view's count, `dst` the resolve view's);
//!        6. format equality: the resolved view formats must match ->
//!           [`RenderPassError::MismatchedResolveTextureFormat`];
//!        7. the resolve format's `MULTISAMPLE_RESOLVE` flag must be set ->
//!           [`RenderPassError::UnsupportedResolveTargetFormat`];
//!        8. a resolve target with `TRANSIENT_ATTACHMENT` usage ->
//!           [`RenderPassError::InvalidTransientResolveTarget`].
//! 6. At least one attachment (color or depth-stencil) must have been added;
//!    otherwise [`RenderPassError::MissingAttachments`].
//! 7. `multiview_mask` (see below).
//!
//! # Format preconditions (port addition)
//!
//! Upstream validates attachment formats when the texture and view are
//! created, before a render pass can reference them:
//! `TextureFormat::required_features()` for the texture format (texture
//! creation), the resolved view format's required features, and
//! `allowed_usages.contains(RENDER_ATTACHMENT)` for the resolved view format
//! (`Device::describe_format_features` in `create_view_inner`). Because this
//! module accepts pure [`AttachmentView`] values that were not necessarily
//! produced by [`crate::view::validate_texture_view`], it re-checks those
//! conditions at the first phase-2 touch of every view, after
//! `check_multiview` and before `render_extent`:
//!
//! 1. missing bits of `view.texture_format.required_features()` ->
//!    [`RenderPassError::MissingFeatures`];
//! 2. missing bits of `view.format.required_features()` ->
//!    [`RenderPassError::MissingFeatures`];
//! 3. `format_features_for(view.format).allowed_usages` lacks
//!    `RENDER_ATTACHMENT` ->
//!    [`RenderPassError::TextureViewFormatNotRenderable`].
//!
//! [`RenderPassError::TextureViewFormatNotRenderable`] is a port-local
//! variant: upstream reports
//! `CreateTextureViewError::TextureViewFormatNotRenderable` at view
//! creation, so `RenderPassErrorInner` has no equivalent. These preconditions
//! are unreachable for views produced by a device that successfully created
//! the texture and view, so they do not change upstream error ordering.
//!
//! Per-format sample-count support (`TextureFormatFeatureFlags::
//! sample_count_supported`) and texture-format `allowed_usages` are likewise
//! validated at texture creation, where the texture descriptor still has its
//! usage; this module only checks cross-attachment sample-count equality and
//! the resolve 1-vs-N rule, like `RenderPassInfo::start`.
//!
//! # Context and format features
//!
//! [`PassValidationContext`] carries `limits`, `features` and `downlevel`
//! (the task's context shape), plus:
//!
//! * `selective_multiview` — upstream `Features::SELECTIVE_MULTIVIEW`, which
//!   is absent from [`crate::flags::Features`];
//! * `strict_webgpu_compliance` — upstream
//!   `InstanceFlags::STRICT_WEBGPU_COMPLIANCE` (off by default);
//! * `format_features` — caller-resolved [`TextureFormatFeatures`] keyed by
//!   the resolved **view** format. A missing entry is treated as
//!   [`TextureFormatFeatures::default`] (no allowed usages, no flags), so a
//!   format the caller did not resolve fails the renderable precondition.
//!   The flags are read for `MULTISAMPLE_RESOLVE`; `allowed_usages` is read
//!   for `RENDER_ATTACHMENT`. The table is not consulted for
//!   `texture_format` (see above).
//!
//! `downlevel` is carried for context-shape parity but no check in this slice
//! reads it. The only downlevel flag upstream's pass code reads is
//! `DownlevelFlags::READ_ONLY_DEPTH_STENCIL`, which selects tracker/usage
//! states in `RenderPassInfo::start` without producing a validation error; no
//! such flag exists in [`crate::flags::DownlevelFlags`].
//!
//! # Multiview
//!
//! `check_multiview` runs for the depth-stencil view, each color view and
//! each resolve view, in that order. `layers` is the view's
//! `array_layer_count` (upstream's `selector.layers.end - start`); a view
//! with `layers >= 2` is a multiview:
//!
//! * a multiview view that is not `D2Array` ->
//!   [`RenderPassError::MultiViewDimensionMismatch`];
//! * after the first view is seen, a different multiview layer count (or a
//!   mix of single-layer and multi-layer views) ->
//!   [`RenderPassError::MultiViewMismatch`];
//! * for the first multi-layer view: missing `Features::MULTIVIEW` ->
//!   [`RenderPassError::MissingFeatures`], then
//!   `layers > limits.max_multiview_view_count` ->
//!   [`RenderPassError::TooManyMultiviewViews`].
//!
//! After the attachment loop, an explicit `multiview_mask` must address only
//! layers that exist: the highest set bit must be below the detected layer
//! count (or below 1 when every view is single-layer) ->
//! [`RenderPassError::MultiViewMismatch`]; and a mask other than the full
//! `(1 << detected) - 1` requires `selective_multiview`, otherwise
//! [`RenderPassError::MissingSelectiveMultiview`] (the port-local counterpart
//! of upstream `MissingFeatures(SELECTIVE_MULTIVIEW)`).
//!
//! Two totalizations: upstream's `multiview_mask` is `NonZeroU32`, so the
//! port's `Option<u32>` treats `Some(0)` as
//! [`RenderPassError::MultiViewMismatch`]; and for a detected layer count of
//! 32 or more (where upstream's `1 << detected_mv` would overflow) the port
//! uses `u32::MAX` as the full mask.
//!
//! # Omitted upstream checks
//!
//! Everything that needs device/resource state, the command encoder or the
//! HAL is out of scope for this descriptor validator:
//!
//! * device validity, resource validity/destruction and `same_device` checks,
//!   encoder state (`EncoderStateError`), debug groups, error scopes;
//! * resource state, usage tracking, memory-init tracking, texture discard
//!   bookkeeping, query-reset bookkeeping and command-buffer insertion;
//! * `same_texture`/tracker overlap detection
//!   ([`ColorAttachmentError::SubresourceOverlap`]): upstream keys aliasing
//!   on the texture's tracker index, which is resource state. The port keeps
//!   no texture identity, so two attachments of the same subresource are not
//!   rejected here. (Upstream's overlap check also covers color/resolve
//!   aliasing and is the only place where a 3D resolve target would hit an
//!   `unwrap()` on a missing depth slice; the port follows the resolve rules
//!   listed above and does not panic.)
//! * `timestamp_writes`, `occlusion_query_set` and `label` are omitted from
//!   [`RenderPassDescriptor`]. Validating timestamp writes is
//!   `CommandEncoder::validate_pass_timestamp_writes` in upstream
//!   `command/mod.rs`, which is not part of the pinned source snapshot, and
//!   query-set descriptors/types and `Features::TIMESTAMP_QUERY` are not
//!   ported by this crate. `begin_compute_pass_inner` (compute.rs ~475-580)
//!   has no other descriptor validation: encoder state aside, it only calls
//!   that same timestamp-writes validator. Compute pass and timestamp/query
//!   validation are therefore omitted together.
//! * HAL descriptor construction, format feature lookups for the HAL and the
//!   usage-flag mapping driven by `READ_ONLY_DEPTH_STENCIL`.
//!
//! # Deviations from upstream
//!
//! * Error scope wrappers (`PassErrorScope`) are flattened: [`RenderPassError`]
//!   carries the `RenderPassErrorInner` variants directly. Variants for
//!   device, encoder, debug-group, query, bundle, draw, bind, indirect-count,
//!   resource-usage and destroyed-resource errors are omitted.
//! * `LoadOp::DontCare` is a unit variant rather than carrying upstream's
//!   opaque `LoadOpDontCare` token.
//! * [`ColorAttachmentError::UnsupportedTargetFormat`] is a port addition:
//!   upstream's `validate_color_attachment_bytes_per_sample` calls
//!   `target_pixel_byte_cost().unwrap()` and `target_component_alignment()
//!   .unwrap()`, so a non-color / compressed / tricky format in the color
//!   list panics. The port returns this error instead. As upstream computes
//!   bytes per sample over *all* `Some` color formats at the first `Some`
//!   attachment, an invalid format at a later index can surface as
//!   `UnsupportedTargetFormat` there instead of `InvalidFormat` at that
//!   index; an invalid format at index 0 still reports `InvalidFormat`
//!   first, and the byte-cost check still runs after the first attachment's
//!   depth-slice check.
//! * `MissingFeatures` carries [`Features`] bits (the missing bits) as in the
//!   other port modules rather than upstream's single-feature newtype.
//! * `RenderPassColorAttachment` and `RenderPassDepthStencilAttachment` hold
//!   [`AttachmentView`] by value, not `Arc<TextureView>`; color attachments
//!   are a `Vec<Option<...>>`.
//! * The `multiview_mask` totalizations and the port-local
//!   [`RenderPassError::TextureViewFormatNotRenderable`] and
//!   [`RenderPassError::MissingSelectiveMultiview`] variants are described
//!   above.
//! * Source uses no closures, iterator chains or `unsafe`.

use crate::extent::{Extent3d, TextureViewDimension};
use crate::flags::{DownlevelFlags, Features, TextureFormatFeatureFlags, TextureUsages};
use crate::format::{TextureAspect, TextureFormat, TextureFormatFeatures};
use crate::limits::Limits;
use crate::pipeline::{
    validate_color_attachment_bytes_per_sample, ColorAttachmentError as PipelineColorAttachmentError,
    FormatFeaturesEntry,
};
use crate::texture::TextureDescriptor;
use crate::view::{FormatAspects, TextureViewInfo, TextureViewNotRenderableReason};

// ---------------------------------------------------------------------------
// Operation and clear-value types
// ---------------------------------------------------------------------------

/// Operation to perform to an attachment at the start of a render pass.
///
/// Mirrors `wgpu_types::LoadOp<V>`. Upstream's `DontCare` variant carries an
/// opaque `LoadOpDontCare` safety token; the port uses a unit variant because
/// it models descriptors, not the unsafe API token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoadOp<V> {
    /// Clear the attachment to the supplied value before the pass.
    Clear(V),
    /// Load the attachment's existing contents.
    Load,
    /// Leave the attachment's initial contents undefined.
    DontCare,
}

impl<V: Default> Default for LoadOp<V> {
    fn default() -> Self {
        LoadOp::Clear(V::default())
    }
}

/// Operation to perform to an attachment at the end of a render pass.
///
/// Mirrors `wgpu_types::StoreOp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StoreOp {
    /// Store the resulting value for later use.
    Store,
    /// Discard the resulting value.
    Discard,
}

impl Default for StoreOp {
    fn default() -> Self {
        StoreOp::Store
    }
}

/// RGBA double-precision clear color.
///
/// Mirrors the shape of `wgpu_types::Color`. As in upstream's render-pass
/// validation, color clear values are not range-checked.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Color {
    /// Red component.
    pub r: f64,
    /// Green component.
    pub g: f64,
    /// Blue component.
    pub b: f64,
    /// Alpha component.
    pub a: f64,
}

impl Color {
    /// All components zero.
    pub const TRANSPARENT: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    };
    /// Opaque black.
    pub const BLACK: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    };
    /// Opaque white.
    pub const WHITE: Self = Self {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    };
    /// Opaque red.
    pub const RED: Self = Self {
        r: 1.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    };
    /// Opaque green.
    pub const GREEN: Self = Self {
        r: 0.0,
        g: 1.0,
        b: 0.0,
        a: 1.0,
    };
    /// Opaque blue.
    pub const BLUE: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 1.0,
        a: 1.0,
    };
}

/// A validated load/store pair for one attachment channel.
///
/// Mirrors `wgpu_types::Operations<V>`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Operations<V> {
    /// Load operation (with the resolved clear value, if any).
    pub load: LoadOp<V>,
    /// Store operation.
    pub store: StoreOp,
}

/// Describes one channel of a depth-stencil attachment before validation.
///
/// Mirrors `wgpu_core::command::render::PassChannel<V>`: a channel is either
/// read-only (neither `load_op` nor `store_op` may be supplied) or
/// operational (both are required). `read_only` false with both operations
/// missing is rejected as `NoLoad`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassChannel<V> {
    /// Load operation, with its optional clear value.
    pub load_op: Option<LoadOp<V>>,
    /// Store operation.
    pub store_op: Option<StoreOp>,
    /// When `true`, the channel is not written by the pass.
    pub read_only: bool,
}

impl<V> PassChannel<V> {
    /// A read-only channel (no load op, no store op).
    pub fn read_only() -> Self {
        Self {
            load_op: None,
            store_op: None,
            read_only: true,
        }
    }

    /// An operational channel with the supplied load and store ops.
    pub fn operational(load_op: LoadOp<V>, store_op: StoreOp) -> Self {
        Self {
            load_op: Some(load_op),
            store_op: Some(store_op),
            read_only: false,
        }
    }
}

/// A validated depth or stencil channel.
///
/// Mirrors `wgpu_core::command::render::ResolvedPassChannel<V>`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ResolvedPassChannel<V> {
    /// The channel is not written by the pass.
    ReadOnly,
    /// The channel is loaded and stored with the given operations.
    Operational(Operations<V>),
}

impl<V: Copy> ResolvedPassChannel<V> {
    /// Returns `true` for [`ResolvedPassChannel::ReadOnly`].
    pub fn is_read_only(&self) -> bool {
        match self {
            ResolvedPassChannel::ReadOnly => true,
            ResolvedPassChannel::Operational(_) => false,
        }
    }

    /// The load operation; upstream reports `Load` for a read-only channel.
    pub fn load_op(&self) -> LoadOp<V> {
        match self {
            ResolvedPassChannel::ReadOnly => LoadOp::Load,
            ResolvedPassChannel::Operational(operations) => operations.load,
        }
    }

    /// The store operation; upstream reports `Store` for a read-only channel.
    pub fn store_op(&self) -> StoreOp {
        match self {
            ResolvedPassChannel::ReadOnly => StoreOp::Store,
            ResolvedPassChannel::Operational(operations) => operations.store,
        }
    }
}

impl<V: Copy + Default> ResolvedPassChannel<V> {
    /// The clear value, or the value's default when the channel does not
    /// clear.
    pub fn clear_value(&self) -> V {
        match self {
            ResolvedPassChannel::ReadOnly => V::default(),
            ResolvedPassChannel::Operational(operations) => match operations.load {
                LoadOp::Clear(value) => value,
                LoadOp::Load | LoadOp::DontCare => V::default(),
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Attachment views and descriptors
// ---------------------------------------------------------------------------

/// The pure view state a render pass reads.
///
/// This is the port's counterpart of the `TextureView` fields that
/// `RenderPassInfo::start` inspects. It mirrors [`TextureViewInfo`] plus the
/// selected mip's `depth_or_array_layers`, which upstream reaches through
/// the parent texture descriptor for the 3D depth-slice limit. Build one from
/// a validated view with [`AttachmentView::from_view_info`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttachmentView {
    /// Format of the source texture (upstream `view.parent.desc.format`).
    ///
    /// Read only by the required-features format precondition.
    pub texture_format: TextureFormat,
    /// Resolved view format (upstream `view.desc.format`).
    pub format: TextureFormat,
    /// Texture sample count (upstream `view.samples`).
    pub sample_count: u32,
    /// Resolved view dimension.
    pub dimension: TextureViewDimension,
    /// Resolved view usage.
    pub usage: TextureUsages,
    /// View aspects (upstream `view.desc.aspects()`).
    pub aspects: FormatAspects,
    /// Render extent result (upstream `view.state()?.render_extent`).
    pub render_extent: Result<Extent3d, TextureViewNotRenderableReason>,
    /// Selected array-layer count (upstream `selector.layers.end - start`).
    ///
    /// Counts at least 2 make the view a multiview view.
    pub array_layer_count: u32,
    /// `depth_or_array_layers` of the view's base mip level.
    ///
    /// Upstream computes this as
    /// `parent.desc.size.mip_level_size(base_mip_level, parent.desc.dimension)
    /// .depth_or_array_layers`; it is read only for `D3` views (the
    /// depth-slice limit).
    pub mip_depth_or_array_layers: u32,
}

impl AttachmentView {
    /// Derive the pure attachment view for a validated [`TextureViewInfo`].
    ///
    /// `texture` is the source texture descriptor: its base-mip extent gives
    /// `mip_depth_or_array_layers` for the 3D depth-slice limit. Every other
    /// field is copied from `view`.
    pub fn from_view_info(view: &TextureViewInfo, texture: &TextureDescriptor) -> Self {
        let mip = texture
            .size
            .mip_level_size(view.selector.base_mip_level, texture.dimension);
        Self {
            texture_format: view.texture_format,
            format: view.format,
            sample_count: view.sample_count,
            dimension: view.dimension,
            usage: view.usage,
            aspects: view.aspects,
            render_extent: view.render_extent,
            array_layer_count: view.array_layer_count,
            mip_depth_or_array_layers: mip.depth_or_array_layers,
        }
    }
}

/// One color attachment of a render pass.
///
/// Mirrors `wgpu_core::command::render::RenderPassColorAttachment` with an
/// [`AttachmentView`] in place of `Arc<TextureView>`; the label is omitted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderPassColorAttachment {
    /// The view to use as a color attachment.
    pub view: AttachmentView,
    /// Depth slice of a `D3` view; must be `Some` exactly for `D3` views.
    pub depth_slice: Option<u32>,
    /// Single-sampled view receiving the resolved output, if any.
    pub resolve_target: Option<AttachmentView>,
    /// Load operation and color clear value.
    pub load_op: LoadOp<Color>,
    /// Store operation.
    pub store_op: StoreOp,
}

/// One depth-stencil attachment of a render pass.
///
/// Mirrors `wgpu_core::command::render::RenderPassDepthStencilAttachment`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderPassDepthStencilAttachment {
    /// The view to use as a depth-stencil attachment.
    pub view: AttachmentView,
    /// Depth channel operations (`load_op` carries `Option<f32>` clear
    /// values; `LoadOp::Clear(None)` is `NoClearValue`).
    pub depth: PassChannel<Option<f32>>,
    /// Stencil channel operations (`load_op` carries `Option<u32>` clear
    /// values; `LoadOp::Clear(None)` clears to 0 and values are masked to
    /// 8 bits).
    pub stencil: PassChannel<Option<u32>>,
}

/// The subset of a render pass descriptor validated by this module.
///
/// Mirrors `wgpu_core::command::render::ResolvedRenderPassDescriptor` without
/// the label, `timestamp_writes` and `occlusion_query_set` fields (see the
/// module documentation).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RenderPassDescriptor {
    /// Color attachments in slot order. `None` slots are unused attachment
    /// locations; they still count toward `limits.max_color_attachments`, and
    /// errors report the slot index.
    pub color_attachments: Vec<Option<RenderPassColorAttachment>>,
    /// Optional depth-stencil attachment.
    pub depth_stencil_attachment: Option<RenderPassDepthStencilAttachment>,
    /// Optional explicit multiview layer mask (upstream `NonZeroU32`; `0` is
    /// rejected as [`RenderPassError::MultiViewMismatch`]).
    pub multiview_mask: Option<u32>,
}

/// A validated depth-stencil attachment.
///
/// Mirrors the resolved channels of upstream's
/// `ResolvedRenderPassDepthStencilAttachment`, plus the resolved view format.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedDepthStencilAttachment {
    /// Resolved view format (depth, stencil or combined depth-stencil).
    pub format: TextureFormat,
    /// The resolved depth channel.
    pub depth: ResolvedPassChannel<f32>,
    /// The resolved stencil channel.
    pub stencil: ResolvedPassChannel<u32>,
}

/// The pure result of a successful [`validate_render_pass`].
///
/// Mirrors the validated state upstream's `RenderPassInfo::start` computes
/// and exposes: the pass extent and sample count, the resolved depth/stencil
/// channels (and read-only flags), the detected multiview layer count and
/// the explicit multiview mask.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderPassInfo {
    /// Pass extent, taken from the first attached view's render extent.
    pub extent: Extent3d,
    /// Pass sample count, taken from the first attached view.
    pub sample_count: u32,
    /// Resolved depth-stencil attachment, if one was supplied.
    pub depth_stencil: Option<ResolvedDepthStencilAttachment>,
    /// `true` when the depth channel is read-only. `false` when there is no
    /// depth-stencil attachment.
    pub is_depth_read_only: bool,
    /// `true` when the stencil channel is read-only. A depth-only attachment
    /// has a read-only stencil channel, and a stencil-only attachment has a
    /// read-only depth channel, exactly as upstream's resolved channels do.
    /// `false` when there is no depth-stencil attachment.
    pub is_stencil_read_only: bool,
    /// Number of layers of the first multiview view, or `None` when every
    /// attachment is single-layer.
    pub detected_multiview_layer_count: Option<u32>,
    /// The explicit `multiview_mask` passed in the descriptor.
    pub multiview_mask: Option<u32>,
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Describes which attachment an error refers to.
///
/// Mirrors `wgpu_core::command::render::AttachmentErrorLocation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttachmentErrorLocation {
    /// A color attachment: `resolve` selects the resolve target view.
    Color {
        /// Slot index in `color_attachments` (including `None` slots).
        index: usize,
        /// `true` for the resolve target, `false` for the color view.
        resolve: bool,
    },
    /// The depth-stencil attachment.
    Depth,
}

/// Errors from color attachment operations and byte-cost checks.
///
/// Mirrors the validation-relevant `wgpu_core::command::render::
/// ColorAttachmentError` variants. [`Self::UnsupportedTargetFormat`] is a
/// port addition replacing upstream's `.unwrap()` panic in
/// `validate_color_attachment_bytes_per_sample`; the
/// `SubresourceOverlap` variant is omitted with the tracker-based overlap
/// check (see the module docs).
#[derive(Clone, Debug, PartialEq)]
pub enum ColorAttachmentError {
    /// The view's aspects are not a color or plane aspect.
    InvalidFormat(TextureFormat),
    /// More color attachment slots (including `None`) than
    /// `limits.max_color_attachments`.
    TooMany {
        /// `color_attachments.len()`.
        given: usize,
        /// `limits.max_color_attachments` as `usize`.
        limit: usize,
    },
    /// Sum of the color attachments' WebGPU byte costs exceeds
    /// `limits.max_color_attachment_bytes_per_sample`.
    TooManyBytesPerSample {
        /// Total from the WebGPU color-attachment byte-cost algorithm.
        total: u32,
        /// `limits.max_color_attachment_bytes_per_sample`.
        limit: u32,
    },
    /// A 3D color attachment's `depth_slice` is not below the selected
    /// mip's depth.
    DepthSliceLimit {
        /// Supplied `depth_slice`.
        given: u32,
        /// `depth_or_array_layers` of the selected mip.
        limit: u32,
    },
    /// A 3D color attachment did not supply `depth_slice`.
    MissingDepthSlice,
    /// A non-3D color attachment supplied `depth_slice`.
    UnneededDepthSlice,
    /// A transient color attachment used something other than
    /// `(Clear(_) | DontCare)` + `Discard`.
    InvalidTransientAttachmentOp((LoadOp<Color>, StoreOp)),
    /// `LoadOp::DontCare` was used with strict WebGPU compliance enabled.
    LoadOpDontCareUnderStrictWebgpuCompliance,
    /// Port addition: a color attachment format has no WebGPU
    /// render-target byte cost or component alignment. Upstream panics via
    /// `.unwrap()` in this state.
    UnsupportedTargetFormat(TextureFormat),
}

/// Errors from depth-stencil attachment operations.
///
/// Mirrors the validation-relevant `wgpu_core::command::render::
/// AttachmentError` variants.
#[derive(Clone, Debug, PartialEq)]
pub enum AttachmentError {
    /// The attachment's format is not a depth-or-stencil format.
    InvalidDepthStencilAttachmentFormat(TextureFormat),
    /// A transient depth channel used something other than
    /// `(Clear(_) | DontCare)` + `Discard`.
    InvalidTransientDepthAttachmentOps((LoadOp<Option<f32>>, StoreOp)),
    /// A transient depth channel is read-only (without both ops present).
    ReadOnlyTransientDepthAttachment,
    /// A transient stencil channel used something other than
    /// `(Clear(_) | DontCare)` + `Discard`.
    InvalidTransientStencilAttachmentOps((LoadOp<Option<u32>>, StoreOp)),
    /// A transient stencil channel is read-only (without both ops present).
    ReadOnlyTransientStencilAttachment,
    /// A read-only channel supplied a load operation.
    ReadOnlyWithLoad,
    /// A read-only channel supplied a store operation.
    ReadOnlyWithStore,
    /// A format without a depth aspect supplied depth ops.
    DepthOpsWithoutAspect {
        /// The resolved view format.
        format: TextureFormat,
        /// The supplied `(load_op, store_op)`.
        ops: (Option<LoadOp<Option<f32>>>, Option<StoreOp>),
    },
    /// A format without a stencil aspect supplied stencil ops.
    StencilOpsWithoutAspect {
        /// The resolved view format.
        format: TextureFormat,
        /// The supplied `(load_op, store_op)`.
        ops: (Option<LoadOp<Option<u32>>>, Option<StoreOp>),
    },
    /// An operational channel is missing its load operation.
    NoLoad,
    /// An operational channel is missing its store operation.
    NoStore,
    /// `LoadOp::Clear(None)` was supplied for depth.
    NoClearValue,
    /// The depth clear value is outside `[0.0, 1.0]` (including NaN).
    ClearValueOutOfRange(f32),
    /// `LoadOp::DontCare` was used with strict WebGPU compliance enabled.
    LoadOpDontCareUnderStrictWebgpuCompliance,
}

/// An error from [`validate_render_pass`].
///
/// Mirrors the validation-relevant variants of upstream
/// `wgpu_core::command::render::RenderPassErrorInner` (flattened; the port has
/// no `PassErrorScope`). Device, encoder-state, debug-group, query, bundle,
/// draw, bind, indirect-count, resource-usage and destroyed-resource variants
/// are omitted. `MissingFeatures` carries missing [`Features`] bits.
/// `TextureViewFormatNotRenderable` and `MissingSelectiveMultiview` are
/// port-local additions documented in the module documentation.
#[derive(Clone, Debug, PartialEq)]
pub enum RenderPassError {
    /// A color attachment op, byte-cost or format error.
    ColorAttachment(ColorAttachmentError),
    /// A depth-stencil attachment op error.
    InvalidAttachment(AttachmentError),
    /// The resolve target's format lacks `MULTISAMPLE_RESOLVE`.
    UnsupportedResolveTargetFormat {
        /// The resolve target's location.
        location: AttachmentErrorLocation,
        /// The resolve target's resolved view format.
        format: TextureFormat,
    },
    /// The resolve target's view has `TRANSIENT_ATTACHMENT` usage.
    InvalidTransientResolveTarget {
        /// The resolve target's location.
        location: AttachmentErrorLocation,
    },
    /// Neither a color nor a depth-stencil attachment was provided.
    MissingAttachments,
    /// An attachment view is not renderable, with the upstream reason.
    TextureViewIsNotRenderable {
        /// The attachment that is not renderable.
        location: AttachmentErrorLocation,
        /// Why the view is not renderable.
        reason: TextureViewNotRenderableReason,
    },
    /// Two attachments have different render extents.
    AttachmentsDimensionMismatch {
        /// The earlier attachment that fixed the expected extent.
        expected_location: AttachmentErrorLocation,
        /// The extent fixed by the earlier attachment.
        expected_extent: Extent3d,
        /// The attachment with a different extent.
        actual_location: AttachmentErrorLocation,
        /// Its render extent.
        actual_extent: Extent3d,
    },
    /// Two attachments have different sample counts.
    AttachmentSampleCountMismatch {
        /// The earlier attachment that fixed the expected sample count.
        expected_location: AttachmentErrorLocation,
        /// Its sample count.
        expected_samples: u32,
        /// The attachment with a different sample count.
        actual_location: AttachmentErrorLocation,
        /// Its sample count.
        actual_samples: u32,
    },
    /// A resolve target's sample counts are not "multisampled source,
    /// single-sampled destination".
    InvalidResolveSampleCounts {
        /// The resolve target's location.
        location: AttachmentErrorLocation,
        /// The color view's sample count.
        src: u32,
        /// The resolve view's sample count.
        dst: u32,
    },
    /// The resolve target's format differs from the color view's format.
    MismatchedResolveTextureFormat {
        /// The resolve target's location.
        location: AttachmentErrorLocation,
        /// The color view's resolved format.
        src: TextureFormat,
        /// The resolve view's resolved format.
        dst: TextureFormat,
    },
    /// Required device features are missing.
    MissingFeatures(Features),
    /// A multiview layer count or mask disagrees with the detected
    /// multiview configuration.
    MultiViewMismatch,
    /// A multiview view (more than one layer) is not `D2Array`.
    MultiViewDimensionMismatch,
    /// A multiview view has more layers than `limits.max_multiview_view_count`.
    TooManyMultiviewViews,
    /// Port addition: the attachment view's resolved format does not allow
    /// `RENDER_ATTACHMENT`. Upstream rejects this when creating the view
    /// (`CreateTextureViewError::TextureViewFormatNotRenderable`).
    TextureViewFormatNotRenderable {
        /// The attachment whose format is not renderable.
        location: AttachmentErrorLocation,
        /// The resolved view format.
        format: TextureFormat,
    },
    /// Port addition: a `multiview_mask` other than the full mask needs
    /// upstream `Features::SELECTIVE_MULTIVIEW`, which has no bit in
    /// [`crate::flags::Features`]; enabled through
    /// [`PassValidationContext::selective_multiview`].
    MissingSelectiveMultiview,
}

// ---------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------

/// Device and format-feature inputs for [`validate_render_pass`].
///
/// `limits`, `features` and `downlevel` mirror the other context types in
/// this crate. `selective_multiview` and `strict_webgpu_compliance` stand in
/// for upstream flags absent from [`crate::flags`]; `format_features` is the
/// caller-resolved per-format feature table. See the module documentation for
/// what each field is read for (and why `downlevel` is unused).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassValidationContext {
    /// Device limits. Read: `max_color_attachments`,
    /// `max_color_attachment_bytes_per_sample`,
    /// `max_multiview_view_count`.
    pub limits: Limits,
    /// Enabled device features. Read for `TextureFormat::required_features()`
    /// and `Features::MULTIVIEW`.
    pub features: Features,
    /// Downlevel flags, carried for context-shape parity. No flag currently
    /// declared in [`crate::flags::DownlevelFlags`] is read by this slice.
    pub downlevel: DownlevelFlags,
    /// Upstream `Features::SELECTIVE_MULTIVIEW`; required for a
    /// `multiview_mask` other than the full mask.
    pub selective_multiview: bool,
    /// Upstream `InstanceFlags::STRICT_WEBGPU_COMPLIANCE`; when `true`,
    /// `LoadOp::DontCare` is rejected for color, depth and stencil channels.
    pub strict_webgpu_compliance: bool,
    /// Resolved features for every possible resolved view format. Absent
    /// entries are treated as [`TextureFormatFeatures::default`].
    pub format_features: Vec<FormatFeaturesEntry>,
}

impl PassValidationContext {
    /// Build a context with the given device values and an empty format table
    /// and all port-local gates off. Populate `format_features` before
    /// validating attachments.
    pub fn new(limits: Limits, features: Features, downlevel: DownlevelFlags) -> Self {
        Self {
            limits,
            features,
            downlevel,
            selective_multiview: false,
            strict_webgpu_compliance: false,
            format_features: Vec::new(),
        }
    }

    /// Resolved features for `format`, or [`TextureFormatFeatures::default`]
    /// when no entry exists.
    pub fn format_features_for(&self, format: TextureFormat) -> TextureFormatFeatures {
        let mut index = 0;
        while index < self.format_features.len() {
            if self.format_features[index].format == format {
                return self.format_features[index].features;
            }
            index += 1;
        }
        TextureFormatFeatures::default()
    }

    /// Port analogue of upstream `Device::describe_format_features`: check
    /// `format.required_features()` against `self.features`, then return the
    /// caller-supplied feature table entry.
    pub fn describe_format_features(
        &self,
        format: TextureFormat,
    ) -> Result<TextureFormatFeatures, Features> {
        let missing = self.features.missing(format.required_features());
        if !missing.is_empty() {
            return Err(missing);
        }
        Ok(self.format_features_for(format))
    }
}

// ---------------------------------------------------------------------------
// Channel and transient-op helpers
// ---------------------------------------------------------------------------

/// `true` when `(load_op, store_op)` is allowed on a transient attachment.
///
/// Mirrors `check_transient_attachment_ops` in `render.rs`:
/// `(Clear(_) | DontCare)` + `Discard`.
fn check_transient_attachment_ops<V>(load_op: &LoadOp<V>, store_op: StoreOp) -> bool {
    match (load_op, store_op) {
        (LoadOp::Clear(_), StoreOp::Discard) => true,
        (LoadOp::DontCare, StoreOp::Discard) => true,
        _ => false,
    }
}

/// Mask a stencil clear value to the format's stencil bits.
///
/// Mirrors upstream `convert_stencil_value` with `format = Some(format)`:
/// for the only supported 8-bit stencil format (`Stencil8`), `value & 255`;
/// otherwise the value unchanged.
fn convert_stencil_value(value: u32, format: TextureFormat) -> u32 {
    match format.aspect_specific_format(TextureAspect::StencilOnly) {
        Some(stencil_format) => {
            if stencil_format == TextureFormat::Stencil8 {
                value & 255
            } else {
                value
            }
        }
        None => value,
    }
}

/// Resolve a depth channel, mirroring `PassChannel::resolve` for depth.
///
/// Order: read-only load, read-only store; otherwise missing load, clear-value
/// validation, `DontCare` strictness, missing store.
fn resolve_depth_channel(
    channel: &PassChannel<Option<f32>>,
    strict_webgpu_compliance: bool,
) -> Result<ResolvedPassChannel<f32>, AttachmentError> {
    if channel.read_only {
        if channel.load_op.is_some() {
            return Err(AttachmentError::ReadOnlyWithLoad);
        }
        if channel.store_op.is_some() {
            return Err(AttachmentError::ReadOnlyWithStore);
        }
        return Ok(ResolvedPassChannel::ReadOnly);
    }

    let load = match channel.load_op {
        Some(LoadOp::Clear(clear_value)) => match clear_value {
            Some(value) => {
                // Equivalent to `(0.0..=1.0).contains(&value)`: NaN is
                // rejected because both comparisons are false.
                if !(value >= 0.0 && value <= 1.0) {
                    return Err(AttachmentError::ClearValueOutOfRange(value));
                }
                LoadOp::Clear(value)
            }
            None => return Err(AttachmentError::NoClearValue),
        },
        Some(LoadOp::DontCare) => {
            if strict_webgpu_compliance {
                return Err(AttachmentError::LoadOpDontCareUnderStrictWebgpuCompliance);
            }
            LoadOp::DontCare
        }
        Some(LoadOp::Load) => LoadOp::Load,
        None => return Err(AttachmentError::NoLoad),
    };

    match channel.store_op {
        Some(store) => Ok(ResolvedPassChannel::Operational(Operations { load, store })),
        None => Err(AttachmentError::NoStore),
    }
}

/// Resolve a stencil channel, mirroring `PassChannel::resolve` for stencil.
///
/// Same order as depth; the clear handler never fails, `Clear(None)` clears
/// to 0 and supplied values are masked through [`convert_stencil_value`].
fn resolve_stencil_channel(
    channel: &PassChannel<Option<u32>>,
    strict_webgpu_compliance: bool,
    format: TextureFormat,
) -> Result<ResolvedPassChannel<u32>, AttachmentError> {
    if channel.read_only {
        if channel.load_op.is_some() {
            return Err(AttachmentError::ReadOnlyWithLoad);
        }
        if channel.store_op.is_some() {
            return Err(AttachmentError::ReadOnlyWithStore);
        }
        return Ok(ResolvedPassChannel::ReadOnly);
    }

    let load = match channel.load_op {
        Some(LoadOp::Clear(clear_value)) => {
            let value = match clear_value {
                Some(value) => value,
                None => 0,
            };
            LoadOp::Clear(convert_stencil_value(value, format))
        }
        Some(LoadOp::DontCare) => {
            if strict_webgpu_compliance {
                return Err(AttachmentError::LoadOpDontCareUnderStrictWebgpuCompliance);
            }
            LoadOp::DontCare
        }
        Some(LoadOp::Load) => LoadOp::Load,
        None => return Err(AttachmentError::NoLoad),
    };

    match channel.store_op {
        Some(store) => Ok(ResolvedPassChannel::Operational(Operations { load, store })),
        None => Err(AttachmentError::NoStore),
    }
}

/// Transient depth-stencil attachment checks from `fill_arc_desc`.
///
/// Depth aspect first, then stencil. Within an aspect, the first arm matches
/// a channel with both ops supplied (even when `read_only` is set) and checks
/// the transient op pair; otherwise a read-only channel is rejected. A
/// non-read-only channel with only one op falls through to the resolve step,
/// which reports `NoLoad` / `NoStore`.
fn check_transient_depth_stencil_ops(
    format: TextureFormat,
    attachment: &RenderPassDepthStencilAttachment,
) -> Result<(), AttachmentError> {
    if format.has_depth_aspect() {
        match (attachment.depth.load_op, attachment.depth.store_op) {
            (Some(load_op), Some(store_op)) => {
                if !check_transient_attachment_ops(&load_op, store_op) {
                    return Err(AttachmentError::InvalidTransientDepthAttachmentOps((
                        load_op, store_op,
                    )));
                }
            }
            _ => {
                if attachment.depth.read_only {
                    return Err(AttachmentError::ReadOnlyTransientDepthAttachment);
                }
            }
        }
    }

    if format.has_stencil_aspect() {
        match (attachment.stencil.load_op, attachment.stencil.store_op) {
            (Some(load_op), Some(store_op)) => {
                if !check_transient_attachment_ops(&load_op, store_op) {
                    return Err(AttachmentError::InvalidTransientStencilAttachmentOps((
                        load_op, store_op,
                    )));
                }
            }
            _ => {
                if attachment.stencil.read_only {
                    return Err(AttachmentError::ReadOnlyTransientStencilAttachment);
                }
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Phase-2 helpers
// ---------------------------------------------------------------------------

/// Mutable state carried through `RenderPassInfo::start`'s attachments.
struct PassAttachmentState {
    /// Location of the most recently accepted attachment.
    attachment_location: AttachmentErrorLocation,
    /// Extent fixed by the first accepted attachment.
    extent: Option<Extent3d>,
    /// Sample count fixed by the first accepted attachment; 0 until then.
    sample_count: u32,
    /// Outer `None`: no view checked yet. `Some(None)`: the first view has
    /// fewer than two layers. `Some(Some(layers))`: the first view is a
    /// multiview view with `layers` layers.
    detected_multiview: Option<Option<u32>>,
}

/// Port precondition added at the first phase-2 touch of a view.
///
/// Mirrors the format checks upstream performs when creating the texture and
/// view: the texture format's and resolved view format's required features,
/// then `RENDER_ATTACHMENT` in the resolved view format's allowed usages.
fn check_attachment_format(
    view: &AttachmentView,
    location: AttachmentErrorLocation,
    ctx: &PassValidationContext,
) -> Result<(), RenderPassError> {
    let missing_texture = ctx.features.missing(view.texture_format.required_features());
    if !missing_texture.is_empty() {
        return Err(RenderPassError::MissingFeatures(missing_texture));
    }

    let features = match ctx.describe_format_features(view.format) {
        Ok(features) => features,
        Err(missing) => return Err(RenderPassError::MissingFeatures(missing)),
    };

    if !features.allowed_usages.contains(TextureUsages::RENDER_ATTACHMENT) {
        return Err(RenderPassError::TextureViewFormatNotRenderable {
            location,
            format: view.format,
        });
    }

    Ok(())
}

/// `check_multiview` from `RenderPassInfo::start`.
///
/// Returns [`RenderPassError::MultiViewDimensionMismatch`],
/// [`RenderPassError::MultiViewMismatch`],
/// [`RenderPassError::MissingFeatures`] (`MULTIVIEW`) or
/// [`RenderPassError::TooManyMultiviewViews`] in upstream order.
fn check_multiview(
    view: &AttachmentView,
    state: &mut PassAttachmentState,
    ctx: &PassValidationContext,
) -> Result<(), RenderPassError> {
    let layers = view.array_layer_count;
    let this_multiview = if layers >= 2 { Some(layers) } else { None };

    if this_multiview.is_some() && view.dimension != TextureViewDimension::D2Array {
        return Err(RenderPassError::MultiViewDimensionMismatch);
    }

    match state.detected_multiview {
        Some(multiview) => {
            if multiview != this_multiview {
                return Err(RenderPassError::MultiViewMismatch);
            }
        }
        None => {
            match this_multiview {
                Some(layer_count) => {
                    if !ctx.features.contains(Features::MULTIVIEW) {
                        return Err(RenderPassError::MissingFeatures(Features::MULTIVIEW));
                    }
                    if layer_count > ctx.limits.max_multiview_view_count {
                        return Err(RenderPassError::TooManyMultiviewViews);
                    }
                }
                None => {}
            }
            state.detected_multiview = Some(this_multiview);
        }
    }

    Ok(())
}

/// `add_view` from `RenderPassInfo::start`.
///
/// In upstream order: view renderability, extent consistency, sample-count
/// consistency. The port's format precondition runs first (see the module
/// documentation).
fn add_view(
    view: &AttachmentView,
    location: AttachmentErrorLocation,
    state: &mut PassAttachmentState,
    ctx: &PassValidationContext,
) -> Result<(), RenderPassError> {
    check_attachment_format(view, location, ctx)?;

    let render_extent = match view.render_extent {
        Ok(extent) => extent,
        Err(reason) => {
            return Err(RenderPassError::TextureViewIsNotRenderable { location, reason });
        }
    };

    match state.extent {
        Some(expected_extent) => {
            if expected_extent != render_extent {
                return Err(RenderPassError::AttachmentsDimensionMismatch {
                    expected_location: state.attachment_location,
                    expected_extent,
                    actual_location: location,
                    actual_extent: render_extent,
                });
            }
        }
        None => {
            state.extent = Some(render_extent);
        }
    }

    if state.sample_count == 0 {
        state.sample_count = view.sample_count;
    } else if state.sample_count != view.sample_count {
        return Err(RenderPassError::AttachmentSampleCountMismatch {
            expected_location: state.attachment_location,
            expected_samples: state.sample_count,
            actual_location: location,
            actual_samples: view.sample_count,
        });
    }

    state.attachment_location = location;
    Ok(())
}

/// Map the pipeline module's bytes-per-sample error onto the pass error.
///
/// `TooManyBytesPerSample` and the port-local `UnsupportedTargetFormat` are
/// the only variants upstream's helper can produce; `TooMany` is mapped for
/// totality and is unreachable from this helper.
fn map_bytes_per_sample_error(error: PipelineColorAttachmentError) -> ColorAttachmentError {
    match error {
        PipelineColorAttachmentError::TooManyBytesPerSample { total, limit } => {
            ColorAttachmentError::TooManyBytesPerSample { total, limit }
        }
        PipelineColorAttachmentError::UnsupportedTargetFormat(format) => {
            ColorAttachmentError::UnsupportedTargetFormat(format)
        }
        PipelineColorAttachmentError::TooMany { given, limit } => {
            ColorAttachmentError::TooMany { given, limit }
        }
    }
}

// ---------------------------------------------------------------------------
// Orchestrator
// ---------------------------------------------------------------------------

/// Validate a render pass descriptor.
///
/// Runs every check ported by this module in upstream order: phase 1
/// (`begin_render_pass_inner` / `fill_arc_desc`) then phase 2
/// (`RenderPassInfo::start`); see the module documentation for the numbered
/// list and for the format preconditions this port adds. On success returns
/// the resolved pass state ([`RenderPassInfo`]).
///
/// ```ignore
/// let mut ctx = PassValidationContext::new(limits, features, downlevel);
/// ctx.format_features = resolved_format_table;
/// let info = validate_render_pass(&descriptor, &ctx)?;
/// ```
pub fn validate_render_pass(
    desc: &RenderPassDescriptor,
    ctx: &PassValidationContext,
) -> Result<RenderPassInfo, RenderPassError> {
    // -- Phase 1: begin_render_pass_inner / fill_arc_desc --------------------

    // 1. Color attachment count, including `None` slots. This is the first
    //    check upstream performs.
    let max_color_attachments = ctx.limits.max_color_attachments as usize;
    if desc.color_attachments.len() > max_color_attachments {
        return Err(RenderPassError::ColorAttachment(ColorAttachmentError::TooMany {
            given: desc.color_attachments.len(),
            limit: max_color_attachments,
        }));
    }

    // 2. Color attachment ops, in index order (`None` slots skipped).
    let mut index: usize = 0;
    while index < desc.color_attachments.len() {
        match &desc.color_attachments[index] {
            Some(attachment) => {
                let is_dont_care = match attachment.load_op {
                    LoadOp::DontCare => true,
                    LoadOp::Clear(_) | LoadOp::Load => false,
                };
                if is_dont_care && ctx.strict_webgpu_compliance {
                    return Err(RenderPassError::ColorAttachment(
                        ColorAttachmentError::LoadOpDontCareUnderStrictWebgpuCompliance,
                    ));
                }

                if attachment
                    .view
                    .usage
                    .contains(TextureUsages::TRANSIENT_ATTACHMENT)
                    && !check_transient_attachment_ops(&attachment.load_op, attachment.store_op)
                {
                    return Err(RenderPassError::ColorAttachment(
                        ColorAttachmentError::InvalidTransientAttachmentOp((
                            attachment.load_op,
                            attachment.store_op,
                        )),
                    ));
                }
            }
            None => {}
        }
        index += 1;
    }

    // 3. Depth-stencil attachment: format, transient ops, channel resolution.
    let mut resolved_depth_stencil: Option<ResolvedDepthStencilAttachment> = None;
    match &desc.depth_stencil_attachment {
        Some(attachment) => {
            let format = attachment.view.format;

            if !format.is_depth_stencil_format() {
                return Err(RenderPassError::InvalidAttachment(
                    AttachmentError::InvalidDepthStencilAttachmentFormat(format),
                ));
            }

            if attachment
                .view
                .usage
                .contains(TextureUsages::TRANSIENT_ATTACHMENT)
            {
                match check_transient_depth_stencil_ops(format, attachment) {
                    Ok(()) => {}
                    Err(error) => return Err(RenderPassError::InvalidAttachment(error)),
                }
            }

            let depth: ResolvedPassChannel<f32> = if format.has_depth_aspect() {
                match resolve_depth_channel(&attachment.depth, ctx.strict_webgpu_compliance) {
                    Ok(channel) => channel,
                    Err(error) => return Err(RenderPassError::InvalidAttachment(error)),
                }
            } else if attachment.depth.load_op.is_some() || attachment.depth.store_op.is_some() {
                return Err(RenderPassError::InvalidAttachment(
                    AttachmentError::DepthOpsWithoutAspect {
                        format,
                        ops: (attachment.depth.load_op, attachment.depth.store_op),
                    },
                ));
            } else {
                ResolvedPassChannel::ReadOnly
            };

            let stencil: ResolvedPassChannel<u32> = if format.has_stencil_aspect() {
                match resolve_stencil_channel(
                    &attachment.stencil,
                    ctx.strict_webgpu_compliance,
                    format,
                ) {
                    Ok(channel) => channel,
                    Err(error) => return Err(RenderPassError::InvalidAttachment(error)),
                }
            } else if attachment.stencil.load_op.is_some()
                || attachment.stencil.store_op.is_some()
            {
                return Err(RenderPassError::InvalidAttachment(
                    AttachmentError::StencilOpsWithoutAspect {
                        format,
                        ops: (attachment.stencil.load_op, attachment.stencil.store_op),
                    },
                ));
            } else {
                ResolvedPassChannel::ReadOnly
            };

            resolved_depth_stencil = Some(ResolvedDepthStencilAttachment {
                format,
                depth,
                stencil,
            });
        }
        None => {}
    }

    // -- Phase 2: RenderPassInfo::start --------------------------------------

    let mut state = PassAttachmentState {
        attachment_location: AttachmentErrorLocation::Color {
            index: usize::MAX,
            resolve: false,
        },
        extent: None,
        sample_count: 0,
        detected_multiview: None,
    };

    // 4. Depth-stencil attachment: multiview, renderability, extent, samples.
    match &desc.depth_stencil_attachment {
        Some(attachment) => {
            check_multiview(&attachment.view, &mut state, ctx)?;
            add_view(
                &attachment.view,
                AttachmentErrorLocation::Depth,
                &mut state,
                ctx,
            )?;
        }
        None => {}
    }

    // Collect every `Some` color format once for the per-attachment
    // bytes-per-sample call (upstream recomputes this from the full slice at
    // every `Some` attachment).
    let mut color_formats: Vec<TextureFormat> = Vec::new();
    index = 0;
    while index < desc.color_attachments.len() {
        match &desc.color_attachments[index] {
            Some(attachment) => color_formats.push(attachment.view.format),
            None => {}
        }
        index += 1;
    }

    // 5. Color attachments, in index order.
    index = 0;
    while index < desc.color_attachments.len() {
        let attachment = match &desc.color_attachments[index] {
            Some(attachment) => attachment,
            None => {
                index += 1;
                continue;
            }
        };
        let view = &attachment.view;
        let color_location = AttachmentErrorLocation::Color {
            index,
            resolve: false,
        };

        // 5.1 / 5.2 / 5.3 / 5.4 / 5.5: multiview, renderability, extent, samples.
        check_multiview(view, &mut state, ctx)?;
        add_view(view, color_location, &mut state, ctx)?;

        // 5.6: the view must have a color or plane aspect.
        let color_aspects = FormatAspects::COLOR
            .union(FormatAspects::PLANE_0)
            .union(FormatAspects::PLANE_1)
            .union(FormatAspects::PLANE_2);
        if !view.aspects.intersects(color_aspects) {
            return Err(RenderPassError::ColorAttachment(
                ColorAttachmentError::InvalidFormat(view.format),
            ));
        }

        // 5.7: 3D depth slice rules.
        if view.dimension == TextureViewDimension::D3 {
            match attachment.depth_slice {
                Some(depth_slice) => {
                    let limit = view.mip_depth_or_array_layers;
                    if depth_slice >= limit {
                        return Err(RenderPassError::ColorAttachment(
                            ColorAttachmentError::DepthSliceLimit {
                                given: depth_slice,
                                limit,
                            },
                        ));
                    }
                }
                None => {
                    return Err(RenderPassError::ColorAttachment(
                        ColorAttachmentError::MissingDepthSlice,
                    ));
                }
            }
        } else if attachment.depth_slice.is_some() {
            return Err(RenderPassError::ColorAttachment(
                ColorAttachmentError::UnneededDepthSlice,
            ));
        }

        // 5.8: bytes per sample over all `Some` color formats.
        match validate_color_attachment_bytes_per_sample(
            &color_formats,
            ctx.limits.max_color_attachment_bytes_per_sample,
        ) {
            Ok(()) => {}
            Err(error) => {
                return Err(RenderPassError::ColorAttachment(
                    map_bytes_per_sample_error(error),
                ));
            }
        }

        // (Upstream's `check_attachment_overlap` uses texture tracker state
        // and is omitted; see the module documentation.)

        // 5.9: resolve target, if any.
        match &attachment.resolve_target {
            Some(resolve_view) => {
                check_multiview(resolve_view, &mut state, ctx)?;

                let resolve_location = AttachmentErrorLocation::Color {
                    index,
                    resolve: true,
                };
                check_attachment_format(resolve_view, resolve_location, ctx)?;

                let resolve_render_extent = match resolve_view.render_extent {
                    Ok(extent) => extent,
                    Err(reason) => {
                        return Err(RenderPassError::TextureViewIsNotRenderable {
                            location: resolve_location,
                            reason,
                        });
                    }
                };

                let color_render_extent = match view.render_extent {
                    Ok(extent) => extent,
                    Err(reason) => {
                        // Unreachable: `add_view` already returned this error.
                        return Err(RenderPassError::TextureViewIsNotRenderable {
                            location: color_location,
                            reason,
                        });
                    }
                };

                if color_render_extent != resolve_render_extent {
                    let expected_extent = match state.extent {
                        Some(extent) => extent,
                        None => Extent3d::default(),
                    };
                    return Err(RenderPassError::AttachmentsDimensionMismatch {
                        expected_location: state.attachment_location,
                        expected_extent,
                        actual_location: resolve_location,
                        actual_extent: resolve_render_extent,
                    });
                }

                if view.sample_count == 1 || resolve_view.sample_count != 1 {
                    return Err(RenderPassError::InvalidResolveSampleCounts {
                        location: resolve_location,
                        src: view.sample_count,
                        dst: resolve_view.sample_count,
                    });
                }

                if view.format != resolve_view.format {
                    return Err(RenderPassError::MismatchedResolveTextureFormat {
                        location: resolve_location,
                        src: view.format,
                        dst: resolve_view.format,
                    });
                }

                let resolve_features = ctx.format_features_for(resolve_view.format);
                if !resolve_features
                    .flags
                    .contains(TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)
                {
                    return Err(RenderPassError::UnsupportedResolveTargetFormat {
                        location: resolve_location,
                        format: resolve_view.format,
                    });
                }

                if resolve_view.usage.contains(TextureUsages::TRANSIENT_ATTACHMENT) {
                    return Err(RenderPassError::InvalidTransientResolveTarget {
                        location: resolve_location,
                    });
                }
            }
            None => {}
        }

        index += 1;
    }

    // 6. At least one attachment must have fixed the pass extent.
    let extent = match state.extent {
        Some(extent) => extent,
        None => return Err(RenderPassError::MissingAttachments),
    };

    // 7. Explicit multiview mask.
    match desc.multiview_mask {
        Some(mask) => {
            // Upstream's mask is NonZeroU32. Totalize `Some(0)` as a
            // mismatch rather than underflowing `31 - leading_zeros`.
            if mask == 0 {
                return Err(RenderPassError::MultiViewMismatch);
            }
            let mask_msb = 31 - mask.leading_zeros();
            let detected_mv = match state.detected_multiview {
                Some(Some(layers)) => layers,
                _ => 1,
            };
            if mask_msb >= detected_mv {
                return Err(RenderPassError::MultiViewMismatch);
            }
            // Upstream writes `(1 << detected_mv) - 1`, which overflows for
            // 32 or more layers; the port totalizes to u32::MAX.
            let full_mask: u32 = if detected_mv >= 32 {
                u32::MAX
            } else {
                (1u32 << detected_mv) - 1
            };
            if mask != full_mask && !ctx.selective_multiview {
                return Err(RenderPassError::MissingSelectiveMultiview);
            }
        }
        None => {}
    }

    // Resolve the read-only flags exactly like `RenderPassInfo::start`:
    // initialized to false without a depth-stencil attachment, otherwise
    // taken from the resolved channels (so a depth-only format has a
    // read-only stencil channel and vice versa).
    let mut is_depth_read_only = false;
    let mut is_stencil_read_only = false;
    match &resolved_depth_stencil {
        Some(ds) => {
            is_depth_read_only = ds.depth.is_read_only();
            is_stencil_read_only = ds.stencil.is_read_only();
        }
        None => {}
    }

    let detected_multiview_layer_count = match state.detected_multiview {
        Some(Some(layers)) => Some(layers),
        _ => None,
    };

    Ok(RenderPassInfo {
        extent,
        sample_count: state.sample_count,
        depth_stencil: resolved_depth_stencil,
        is_depth_read_only,
        is_stencil_read_only,
        detected_multiview_layer_count,
        multiview_mask: desc.multiview_mask,
    })
}
