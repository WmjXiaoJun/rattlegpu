//! Render-pipeline fixed-function state validation (phase 1, final batch).
//!
//! This module ports the host-independent render-pipeline state validation of
//! `Device::create_render_pipeline_or_error_inner` in pinned
//! `wgpu-core/src/device/resource.rs` lines 4758-5172, together with the
//! render-state data model from `wgpu-types/src/render.rs` and the color
//! attachment helpers from `wgpu-core/src/validation.rs`
//! (`check_color_attachment_compatibility`, `check_color_attachment_count`,
//! `validate_color_attachment_bytes_per_sample`).
//!
//! Pinned upstream revision: `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`.
//!
//! # What is validated, in upstream order
//!
//! The checks below are exactly the state checks that upstream runs after
//! `check_is_valid` and **before** shader module / interface validation.
//! [`validate_render_pipeline_state`] interleaves them in this order; the
//! smaller entry points validate one stage each.
//!
//! 1. `color_targets.len() > limits.max_color_attachments` ->
//!    [`PipelineValidationError::ColorAttachment`] wrapping
//!    [`ColorAttachmentError::TooMany`]. `None` slots count.
//! 2. Independent blending: collect the `Some` color targets; if there is
//!    more than one and any of them differs from the first in `write_mask`
//!    or `blend`, require [`PipelineCapability::IndependentBlend`] (upstream
//!    `DownlevelFlags::INDEPENDENT_BLEND`) ->
//!    [`PipelineValidationError::MissingCapability`].
//! 3. Primitive state ([`validate_primitive_state`]): strip index format only
//!    on strip topologies, then the `DEPTH_CLIP_CONTROL`, `POLYGON_MODE_LINE`,
//!    `POLYGON_MODE_POINT` and `CONSERVATIVE_RASTERIZATION` feature gates,
//!    then conservative rasterization requires `PolygonMode::Fill`.
//! 4. Color targets, per `Some` target in input order (index includes `None`
//!    slots), first failing check wins ([`validate_color_target_states`]):
//!    a. unknown `write_mask` bits -> [`ColorStateError::InvalidWriteMask`];
//!    b. `format.required_features()` missing ->
//!       [`PipelineValidationError::MissingFeatures`] (upstream
//!       `describe_format_features` propagates this outside `ColorState`);
//!    c. `allowed_usages` lacks `RENDER_ATTACHMENT` ->
//!       [`ColorStateError::FormatNotRenderable`];
//!    d. `blend.is_some()` without `BLENDABLE` ->
//!       [`ColorStateError::FormatNotBlendable`];
//!    e. format has no color aspect -> [`ColorStateError::FormatNotColor`];
//!    f. `sample_count > 1` and the format flags do not support that count ->
//!       [`ColorStateError::InvalidSampleCount`];
//!    g. for each blend component in `[color, alpha]` and each factor in
//!       `[src_factor, dst_factor]`: second-blend-source factors require
//!       [`PipelineCapability::DualSourceBlending`], are only allowed on
//!       target 0, and `Min`/`Max` blend operations require factor `One`.
//! 5. If target 0 used a second blend source and `color_targets.len() > 1` ->
//!    [`PipelineValidationError::DualSourceBlendingWithMultipleColorTargets`].
//! 6. `max_color_attachment_bytes_per_sample` over the `Some` target formats
//!    -> [`ColorAttachmentError::TooManyBytesPerSample`] wrapped in
//!    [`PipelineValidationError::ColorAttachment`].
//! 7. Depth/stencil state ([`validate_depth_stencil_state`]): format must be
//!    depth/stencil; its required features and `RENDER_ATTACHMENT` usage are
//!    checked; a depth aspect requires `depth_write_enabled: Some(_)` and,
//!    when depth writes or either stencil face's `depth_fail_op` need it,
//!    `depth_compare: Some(_)`; enabled stencil requires a stencil aspect;
//!    sample count is checked against the format flags. After that block,
//!    `bias.clamp != 0.0` requires [`PipelineCapability::DepthBiasClamp`] and
//!    an enabled bias (or non-zero clamp) requires a triangle topology.
//! 8. No color target and no depth/stencil state ->
//!    [`PipelineValidationError::NoTargetSpecified`].
//! 9. `multisample.count` validity ([`validate_multisample_state`]):
//!    `count == 0 || count > 32 || !count.is_power_of_two()` ->
//!    [`PipelineValidationError::InvalidSampleCount`].
//!
//! Note an upstream ordering consequence that the tests pin: step 9 runs
//! *after* the per-format sample-count checks in steps 4f and 7, and after
//! step 8. When any target is present, an invalid `count > 1` (for example
//! `3` or `33`) is therefore reported as a color/depth
//! `InvalidSampleCount` first; the top-level `InvalidSampleCount` is only
//! reachable for `count == 0` with a target specified (or by calling
//! [`validate_multisample_state`] directly).
//!
//! # Context, capabilities and format features
//!
//! [`PipelineValidationContext`] carries the device [`Limits`], enabled
//! [`Features`], [`DownlevelFlags`] and two port-local inputs:
//!
//! * [`PipelineCapabilities`] is a group of booleans for the feature and
//!   downlevel gates whose upstream constants are **not** declared in
//!   [`crate::flags`] (which this batch does not edit). Each field maps 1:1
//!   to one upstream gate:
//!
//!   | field / [`PipelineCapability`] | upstream flag |
//!   |---|---|
//!   | `depth_clip_control` / `DepthClipControl` | `Features::DEPTH_CLIP_CONTROL` |
//!   | `polygon_mode_line` / `PolygonModeLine` | `Features::POLYGON_MODE_LINE` |
//!   | `polygon_mode_point` / `PolygonModePoint` | `Features::POLYGON_MODE_POINT` |
//!   | `conservative_rasterization` / `ConservativeRasterization` | `Features::CONSERVATIVE_RASTERIZATION` |
//!   | `independent_blend` / `IndependentBlend` | `DownlevelFlags::INDEPENDENT_BLEND` |
//!   | `dual_source_blending` / `DualSourceBlending` | `Features::DUAL_SOURCE_BLENDING` |
//!   | `depth_bias_clamp` / `DepthBiasClamp` | `DownlevelFlags::DEPTH_BIAS_CLAMP` |
//!
//!   `PipelineCapabilities::default()` enables nothing; `all()` enables
//!   everything. A missing boolean is reported as
//!   [`PipelineValidationError::MissingCapability`], the port counterpart of
//!   upstream's `require_features` / `require_downlevel_flags` failure.
//!   `features` is still read for `TextureFormat::required_features()`, and
//!   `downlevel` is carried for context-shape parity but no flag currently
//!   declared in [`crate::flags::DownlevelFlags`] is read by this slice
//!   (the two upstream downlevel gates it needs are the booleans above).
//! * `format_features` is a table of caller-supplied
//!   [`TextureFormatFeatures`], one [`FormatFeaturesEntry`] per format. It is
//!   the analogue of upstream `Device::describe_format_features`: this port
//!   has no adapter, so the caller resolves the table (adapter query or the
//!   WebGPU-guaranteed baseline). [`PipelineValidationContext::
//!   describe_format_features`] first checks the format's required features
//!   against `features`, then looks the format up; a format with no entry
//!   behaves as [`TextureFormatFeatures::default`] (no allowed usages and no
//!   property flags), so it fails the render-attachment check.
//!
//! # Shader-output compatibility
//!
//! Upstream runs [`check_color_attachment_compatibility`] later, while
//! compiling the fragment shader, comparing each color target against the
//! numeric type of the fragment output at the same location. Shader modules
//! and interface validation are outside this slice, so shader outputs are not
//! represented in [`RenderPipelineStateDescriptor`]. The pure helper and its
//! [`NumericType`] model are still ported here and can be called directly
//! with a shader output type. `required_color_outputs` / `active_color_outputs`
//! / `OutputNotPresent` also belong to that later stage and are omitted.
//!
//! # Deviations from upstream
//!
//! * **Cull mode.** Upstream `PrimitiveState::cull_mode` is
//!   `Option<Face>`. This port uses the WebGPU-shaped [`CullMode`]
//!   (`None`, `Front`, `Back`) and keeps [`Face`] for the `CullMode`
//!   conversions and stencil helpers; [`CullMode::face`] and
//!   [`CullMode::from_face`] map between them.
//! * **`CompareFunction`** is the existing [`crate::sampler::CompareFunction`]
//!   reused (upstream `wgpu_types::CompareFunction` is shared between sampler
//!   and depth/stencil state); it is re-exported here.
//! * **Capability gates and errors.** Missing `Features` bits from
//!   `format.required_features()` are reported as
//!   [`PipelineValidationError::MissingFeatures`] carrying the full missing
//!   bitset (following [`crate::vertex`]). The seven gates in the table
//!   above are reported as [`PipelineValidationError::MissingCapability`]
//!   with a [`PipelineCapability`] name because `flags.rs` has no matching
//!   constants.
//! * **Error payloads.** `ColorState` carries a `target: u32` index (upstream
//!   truncates to `u8`); `DualSourceBlendingWithMultipleColorTargets` carries
//!   `count: usize`; `InvalidSampleCount` carries `{ count, format,
//!   supported }` where `supported` is the supported-sample-count list of
//!   the supplied format flags (upstream carries two separate lists, one
//!   guaranteed and one adapter-specific).
//! * **Totalization.**
//!   * [`validate_color_attachment_bytes_per_sample`] returns
//!     [`ColorAttachmentError::UnsupportedTargetFormat`] instead of
//!     `unwrap()`-panicking on a format that has no target pixel byte cost or
//!     component alignment (`Rgb9e5Ufloat`, compressed, depth/stencil,
//!     multi-planar). Upstream's `unwrap()` is only unreachable if the
//!     format-feature table is consistent with renderability; this port does
//!     not panic if a caller supplies an inconsistent table.
//!   * The total is accumulated with saturating `u32` arithmetic. Valid
//!     target lists never approach `u32::MAX` (each format costs at most 16
//!     bytes), so this is only a guard against overflow.
//!   * [`validate_color_attachment_bytes_per_sample`] takes a
//!     `&[TextureFormat]` slice rather than upstream's
//!     `impl IntoIterator<Item = TextureFormat>`; callers pass the `Some`
//!     target formats in target order (`None` slots excluded).
//!   * [`NumericType::from_texture_format`] returns `Option` (upstream
//!     `NumericType::from_texture_format` panics for depth/stencil,
//!     `NV12` and `P010`). [`check_color_attachment_compatibility`] maps
//!     `None` to [`ColorStateError::FormatNotColor`]; upstream never reaches
//!     that call for a non-color format because the color-target checks ran
//!     earlier. `NumericType` carries only the scalar kind, not its width:
//!     upstream's `compatible_with_shader_output` compares only scalar kind
//!     and dimension (see the `NumericType` docs).
//!   * `DepthBiasState` does not implement `PartialEq`/`Hash`: upstream
//!     writes manual bitwise comparison for its `f32` fields, and this port
//!     avoids manual comparison impls (so `DepthStencilState` is not
//!     `PartialEq` either). Compare fields directly.
//!   * `StencilState::is_read_only` takes [`CullMode`] instead of
//!     `Option<Face>`.
//!   * The port has no fixed `hal::MAX_COLOR_ATTACHMENTS` array; only
//!     `limits.max_color_attachments` bounds the target count.
//! * **Not validated (upstream does not either in this excerpt).**
//!   `MultisampleState::mask` and `alpha_to_coverage_enabled` are carried as
//!   data and never read: the pinned `create_render_pipeline_or_error_inner`
//!   only validates `multisample.count`. (The WebGPU spec's
//!   alpha-to-coverage / sample-count rule is not enforced by the pinned
//!   upstream code and is therefore not enforced here.)
//!
//! # Explicitly omitted stages
//!
//! * vertex layout validation (ported in [`crate::vertex`]); the orchestrator
//!   here starts at the color-target count;
//! * shader module compilation, stage interfaces, inter-stage matching,
//!   color output presence/compatibility and dual-source stage flags;
//! * bind group layout compatibility, pipeline layout derivation, immediate
//!   data and minimum binding sizes;
//! * multiview mask validation (`MULTIVIEW` / `SELECTIVE_MULTIVIEW`) and the
//!   render-pass/pipeline-flags post-processing (`BLEND_CONSTANT`,
//!   `STENCIL_REFERENCE`, `WRITES_DEPTH`, `WRITES_STENCIL`);
//! * resource validity, labels, error logging, tracing, HAL calls and all
//!   driver/backend capability queries.
//!
//! # Rattle
//!
//! The source avoids `unsafe`, closures, iterator adapters, `unwrap`,
//! `panic!`, macros and manual comparison traits. The format-feature table is
//! scanned linearly in a `Vec` rather than through a `HashMap`; the module
//! stays inside the automatically checked Rust dialect fragment.

use crate::flags::{DownlevelFlags, Features, TextureFormatFeatureFlags, TextureUsages};
use crate::format::{TextureFormat, TextureFormatFeatures};
use crate::limits::Limits;
pub use crate::sampler::CompareFunction;

// ---------------------------------------------------------------------------
// Upstream wgpu-types/src/render.rs data model
// ---------------------------------------------------------------------------

/// Alpha blend factor.
///
/// Mirrors `wgpu_types::BlendFactor` / WebGPU `GPUBlendFactor`
/// (`wgpu-types/src/render.rs` lines 27-62). Variants using `Src1` require
/// [`PipelineCapability::DualSourceBlending`] (upstream
/// `Features::DUAL_SOURCE_BLENDING`) and are only accepted on the first color
/// target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendFactor {
    /// 0.0.
    Zero,
    /// 1.0.
    One,
    /// Source component.
    Src,
    /// 1.0 - source component.
    OneMinusSrc,
    /// Source alpha.
    SrcAlpha,
    /// 1.0 - source alpha.
    OneMinusSrcAlpha,
    /// Destination component.
    Dst,
    /// 1.0 - destination component.
    OneMinusDst,
    /// Destination alpha.
    DstAlpha,
    /// 1.0 - destination alpha.
    OneMinusDstAlpha,
    /// min(source alpha, 1.0 - destination alpha).
    SrcAlphaSaturated,
    /// Blend constant.
    Constant,
    /// 1.0 - blend constant.
    OneMinusConstant,
    /// Second source component (requires dual-source blending).
    Src1,
    /// 1.0 - second source component (requires dual-source blending).
    OneMinusSrc1,
    /// Second source alpha (requires dual-source blending).
    Src1Alpha,
    /// 1.0 - second source alpha (requires dual-source blending).
    OneMinusSrc1Alpha,
}

impl BlendFactor {
    /// Returns `true` if this factor references the second blend source.
    ///
    /// Mirrors upstream `BlendFactor::uses_second_blend_source`: `Src1`,
    /// `OneMinusSrc1`, `Src1Alpha`, `OneMinusSrc1Alpha`.
    pub fn uses_second_blend_source(self) -> bool {
        match self {
            Self::Src1 | Self::OneMinusSrc1 | Self::Src1Alpha | Self::OneMinusSrc1Alpha => true,
            _ => false,
        }
    }

    /// Returns `true` if this factor references the source alpha.
    ///
    /// Mirrors upstream `BlendFactor::uses_source_alpha`: `SrcAlpha`,
    /// `OneMinusSrcAlpha`, `SrcAlphaSaturated`, `Src1Alpha`,
    /// `OneMinusSrc1Alpha`. (Used by
    /// [`check_color_attachment_compatibility`].)
    pub fn uses_source_alpha(self) -> bool {
        match self {
            Self::SrcAlpha
            | Self::OneMinusSrcAlpha
            | Self::SrcAlphaSaturated
            | Self::Src1Alpha
            | Self::OneMinusSrc1Alpha => true,
            _ => false,
        }
    }
}

/// Alpha blend operation.
///
/// Mirrors `wgpu_types::BlendOperation` / WebGPU `GPUBlendOperation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendOperation {
    /// Source + destination.
    Add,
    /// Source - destination.
    Subtract,
    /// Destination - source.
    ReverseSubtract,
    /// min(source, destination).
    Min,
    /// max(source, destination).
    Max,
}

impl Default for BlendOperation {
    fn default() -> Self {
        Self::Add
    }
}

/// One blend component: `operation(src_factor * src, dst_factor * dst)`.
///
/// Mirrors `wgpu_types::BlendComponent`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlendComponent {
    /// Multiplier for the source value produced by the fragment shader.
    pub src_factor: BlendFactor,
    /// Multiplier for the value currently in the render target.
    pub dst_factor: BlendFactor,
    /// Binary operation applied to the two scaled values.
    pub operation: BlendOperation,
}

impl BlendComponent {
    /// Replace the destination with the source: `One * src + Zero * dst`.
    pub const REPLACE: Self = Self {
        src_factor: BlendFactor::One,
        dst_factor: BlendFactor::Zero,
        operation: BlendOperation::Add,
    };

    /// Standard `One * src + (1 - src_alpha) * dst`.
    pub const OVER: Self = Self {
        src_factor: BlendFactor::One,
        dst_factor: BlendFactor::OneMinusSrcAlpha,
        operation: BlendOperation::Add,
    };

    /// Returns `true` if either factor uses the blend constant.
    ///
    /// Mirrors upstream `BlendComponent::uses_constant`; used by upstream
    /// only for the post-validation `BLEND_CONSTANT` pipeline flag, which is
    /// not part of this slice.
    pub fn uses_constant(self) -> bool {
        match (self.src_factor, self.dst_factor) {
            (BlendFactor::Constant, _)
            | (BlendFactor::OneMinusConstant, _)
            | (_, BlendFactor::Constant)
            | (_, BlendFactor::OneMinusConstant) => true,
            _ => false,
        }
    }
}

impl Default for BlendComponent {
    fn default() -> Self {
        Self::REPLACE
    }
}

/// Color and alpha blend equations.
///
/// Mirrors `wgpu_types::BlendState` / WebGPU `GPUBlendState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlendState {
    /// Equation for the color channels.
    pub color: BlendComponent,
    /// Equation for the alpha channel.
    pub alpha: BlendComponent,
}

impl BlendState {
    /// No blending: overwrite the destination.
    pub const REPLACE: Self = Self {
        color: BlendComponent::REPLACE,
        alpha: BlendComponent::REPLACE,
    };

    /// Standard non-premultiplied alpha blending.
    pub const ALPHA_BLENDING: Self = Self {
        color: BlendComponent {
            src_factor: BlendFactor::SrcAlpha,
            dst_factor: BlendFactor::OneMinusSrcAlpha,
            operation: BlendOperation::Add,
        },
        alpha: BlendComponent::OVER,
    };

    /// Standard premultiplied alpha blending.
    pub const PREMULTIPLIED_ALPHA_BLENDING: Self = Self {
        color: BlendComponent::OVER,
        alpha: BlendComponent::OVER,
    };

    /// Standard additive blending.
    pub const ADDITIVE: Self = Self {
        color: BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::One,
            operation: BlendOperation::Add,
        },
        alpha: BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::One,
            operation: BlendOperation::Add,
        },
    };
}

/// Color write mask.
///
/// Mirrors `wgpu_types::ColorWrites` / WebGPU `GPUColorWriteFlags`. Unknown
/// bits (anything outside [`ColorWrites::ALL`]) are rejected by the
/// color-target validation with [`ColorStateError::InvalidWriteMask`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColorWrites(pub u32);

impl ColorWrites {
    /// Write no channels.
    pub const NONE: Self = Self(0);
    /// Write the red channel.
    pub const RED: Self = Self(1 << 0);
    /// Write the green channel.
    pub const GREEN: Self = Self(1 << 1);
    /// Write the blue channel.
    pub const BLUE: Self = Self(1 << 2);
    /// Write the alpha channel.
    pub const ALPHA: Self = Self(1 << 3);
    /// Write red, green and blue.
    pub const COLOR: Self = Self(Self::RED.0 | Self::GREEN.0 | Self::BLUE.0);
    /// Write every channel.
    pub const ALL: Self = Self(Self::COLOR.0 | Self::ALPHA.0);
    /// Every bit understood by upstream `ColorWrites`.
    pub const KNOWN: Self = Self::ALL;

    /// The empty mask.
    pub fn empty() -> Self {
        Self::NONE
    }

    /// The all-channels mask.
    pub fn all() -> Self {
        Self::ALL
    }

    /// Raw bits.
    pub fn bits(self) -> u32 {
        self.0
    }

    /// Construct from bits, rejecting unknown bits.
    pub fn from_bits(bits: u32) -> Option<Self> {
        if (bits & !Self::KNOWN.0) == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    /// Construct from bits, discarding unknown bits.
    pub fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & Self::KNOWN.0)
    }

    /// `true` when no bit is set.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// `true` when every bit of `other` is set.
    pub fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// `true` when any bit of `other` is set.
    pub fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Bitwise union.
    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Bitwise intersection.
    pub fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Bits in `self` that are not in `other`.
    pub fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Complement within [`ColorWrites::KNOWN`].
    pub fn complement(self) -> Self {
        Self(!self.0 & Self::KNOWN.0)
    }

    /// `true` when bits outside [`ColorWrites::KNOWN`] are set.
    pub fn contains_unknown_bits(self) -> bool {
        (self.0 & !Self::KNOWN.0) != 0
    }

    /// The bits outside [`ColorWrites::KNOWN`].
    pub fn unknown_bits(self) -> Self {
        Self(self.0 & !Self::KNOWN.0)
    }
}

impl Default for ColorWrites {
    fn default() -> Self {
        Self::ALL
    }
}

/// Color target state of a render pipeline.
///
/// Mirrors `wgpu_types::ColorTargetState` / WebGPU `GPUColorTargetState`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ColorTargetState {
    /// Format of the corresponding color attachment.
    pub format: TextureFormat,
    /// Optional blending state.
    pub blend: Option<BlendState>,
    /// Channels written by this target.
    pub write_mask: ColorWrites,
}

impl From<TextureFormat> for ColorTargetState {
    /// Default color target for `format`: no blending, write all channels.
    fn from(format: TextureFormat) -> Self {
        Self {
            format,
            blend: None,
            write_mask: ColorWrites::ALL,
        }
    }
}

/// Primitive topology.
///
/// Mirrors `wgpu_types::PrimitiveTopology` / WebGPU `GPUPrimitiveTopology`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrimitiveTopology {
    /// Each vertex is an independent point.
    PointList,
    /// Each pair of vertices is an independent line.
    LineList,
    /// Adjacent vertices form a line strip.
    LineStrip,
    /// Each triple of vertices is an independent triangle.
    TriangleList,
    /// Adjacent vertices form a triangle strip.
    TriangleStrip,
}

impl PrimitiveTopology {
    /// Returns `true` for the strip topologies (`LineStrip`, `TriangleStrip`).
    ///
    /// Mirrors upstream `PrimitiveTopology::is_strip`.
    pub fn is_strip(self) -> bool {
        match self {
            Self::PointList | Self::LineList | Self::TriangleList => false,
            Self::LineStrip | Self::TriangleStrip => true,
        }
    }

    /// Returns `true` for the triangle topologies (`TriangleList`,
    /// `TriangleStrip`).
    ///
    /// Mirrors upstream `PrimitiveTopology::is_triangles`; used for the
    /// depth-bias topology check.
    pub fn is_triangles(self) -> bool {
        match self {
            Self::TriangleList | Self::TriangleStrip => true,
            Self::PointList | Self::LineList | Self::LineStrip => false,
        }
    }
}

impl Default for PrimitiveTopology {
    fn default() -> Self {
        Self::TriangleList
    }
}

/// Vertex winding order that classifies a triangle's front face.
///
/// Mirrors `wgpu_types::FrontFace` / WebGPU `GPUFrontFace`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FrontFace {
    /// Counter-clockwise winding is the front face.
    Ccw,
    /// Clockwise winding is the front face.
    Cw,
}

impl Default for FrontFace {
    fn default() -> Self {
        Self::Ccw
    }
}

/// A face of a polygon.
///
/// Mirrors `wgpu_types::Face`. Upstream uses `Option<Face>` for culling; this
/// port uses [`CullMode`] there and keeps `Face` for conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Face {
    /// Front face.
    Front,
    /// Back face.
    Back,
}

/// Face culling mode.
///
/// WebGPU `GPUCullMode` shape (`none`, `front`, `back`), a port convenience
/// replacing upstream's `Option<Face>` for
/// [`PrimitiveState::cull_mode`]. See [`CullMode::face`] and
/// [`CullMode::from_face`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CullMode {
    /// Cull nothing.
    None,
    /// Cull front-facing polygons.
    Front,
    /// Cull back-facing polygons.
    Back,
}

impl CullMode {
    /// The upstream `Option<Face>` representation.
    pub fn face(self) -> Option<Face> {
        match self {
            Self::None => None,
            Self::Front => Some(Face::Front),
            Self::Back => Some(Face::Back),
        }
    }

    /// Convert from the upstream `Option<Face>` representation.
    pub fn from_face(face: Option<Face>) -> Self {
        match face {
            None => Self::None,
            Some(Face::Front) => Self::Front,
            Some(Face::Back) => Self::Back,
        }
    }
}

impl Default for CullMode {
    fn default() -> Self {
        Self::None
    }
}

/// Polygon rasterization mode.
///
/// Mirrors `wgpu_types::PolygonMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PolygonMode {
    /// Fill polygons.
    Fill,
    /// Draw polygon edges as lines.
    Line,
    /// Draw polygon vertices as points.
    Point,
}

impl Default for PolygonMode {
    fn default() -> Self {
        Self::Fill
    }
}

/// State of primitive assembly and rasterization.
///
/// Mirrors `wgpu_types::PrimitiveState` / WebGPU `GPUPrimitiveState`, except
/// that `cull_mode` is [`CullMode`] rather than `Option<Face>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrimitiveState {
    /// Primitive topology.
    pub topology: PrimitiveTopology,
    /// Index format required for indexed strip draws. Must be `None` for
    /// non-strip topologies.
    pub strip_index_format: Option<IndexFormat>,
    /// Winding order considered front-facing.
    pub front_face: FrontFace,
    /// Face culling mode.
    pub cull_mode: CullMode,
    /// Skip depth clipping to 0..1. Requires
    /// [`PipelineCapability::DepthClipControl`].
    pub unclipped_depth: bool,
    /// Polygon rasterization mode. `Line` / `Point` require their
    /// [`PipelineCapabilities`] gates.
    pub polygon_mode: PolygonMode,
    /// Conservative rasterization. Requires
    /// [`PipelineCapability::ConservativeRasterization`] and
    /// [`PolygonMode::Fill`].
    pub conservative: bool,
}

impl Default for PrimitiveState {
    fn default() -> Self {
        Self {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull_mode: CullMode::None,
            unclipped_depth: false,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        }
    }
}

/// Index buffer format.
///
/// Mirrors `wgpu_types::IndexFormat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexFormat {
    /// 16-bit unsigned indices.
    Uint16,
    /// 32-bit unsigned indices.
    Uint32,
}

impl IndexFormat {
    /// Size of one index in bytes.
    ///
    /// Mirrors upstream `IndexFormat::byte_size`: 2 for `Uint16`, 4 for
    /// `Uint32`.
    pub fn byte_size(self) -> u32 {
        match self {
            Self::Uint16 => 2,
            Self::Uint32 => 4,
        }
    }
}

impl Default for IndexFormat {
    fn default() -> Self {
        Self::Uint32
    }
}

/// Multisampling state.
///
/// Mirrors `wgpu_types::MultisampleState` / WebGPU `GPUMultisampleState`.
///
/// Validation note: the pinned upstream pipeline creation only reads
/// `count` (validity and per-format support). `mask` and
/// `alpha_to_coverage_enabled` are not validated there and are not validated
/// by this port either.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MultisampleState {
    /// Samples per pixel. `1` means no multisampling.
    pub count: u32,
    /// Sample mask; all samples enabled is `u64::MAX` (`!0`).
    pub mask: u64,
    /// Enable alpha-to-coverage.
    pub alpha_to_coverage_enabled: bool,
}

impl Default for MultisampleState {
    fn default() -> Self {
        Self {
            count: 1,
            mask: u64::MAX,
            alpha_to_coverage_enabled: false,
        }
    }
}

/// Operation performed on a stencil value.
///
/// Mirrors `wgpu_types::StencilOperation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StencilOperation {
    /// Leave the value unchanged.
    Keep,
    /// Set to zero.
    Zero,
    /// Replace with the stencil reference value.
    Replace,
    /// Bitwise invert.
    Invert,
    /// Increment, clamping on overflow.
    IncrementClamp,
    /// Decrement, clamping on underflow.
    DecrementClamp,
    /// Increment, wrapping on overflow.
    IncrementWrap,
    /// Decrement, wrapping on underflow.
    DecrementWrap,
}

impl Default for StencilOperation {
    fn default() -> Self {
        Self::Keep
    }
}

/// Stencil state for one face.
///
/// Mirrors `wgpu_types::StencilFaceState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StencilFaceState {
    /// Comparison function deciding the stencil test outcome.
    pub compare: CompareFunction,
    /// Operation when the stencil test fails.
    pub fail_op: StencilOperation,
    /// Operation when the stencil test passes but the depth test fails.
    pub depth_fail_op: StencilOperation,
    /// Operation when both tests pass.
    pub pass_op: StencilOperation,
}

impl StencilFaceState {
    /// The default, disabled state: compare `Always`, every operation `Keep`.
    pub const IGNORE: Self = Self {
        compare: CompareFunction::Always,
        fail_op: StencilOperation::Keep,
        depth_fail_op: StencilOperation::Keep,
        pass_op: StencilOperation::Keep,
    };

    /// Returns `true` if this face state reads the stencil reference value.
    ///
    /// Mirrors upstream `StencilFaceState::needs_ref_value`.
    pub fn needs_ref_value(self) -> bool {
        self.compare.needs_ref_value()
            || self.fail_op == StencilOperation::Replace
            || self.depth_fail_op == StencilOperation::Replace
            || self.pass_op == StencilOperation::Replace
    }

    /// Returns `true` if this face state never writes the stencil buffer.
    ///
    /// Mirrors upstream `StencilFaceState::is_read_only`.
    pub fn is_read_only(self) -> bool {
        self.pass_op == StencilOperation::Keep
            && self.depth_fail_op == StencilOperation::Keep
            && self.fail_op == StencilOperation::Keep
    }
}

impl Default for StencilFaceState {
    fn default() -> Self {
        Self::IGNORE
    }
}

/// Complete stencil state (both faces and the read/write masks).
///
/// Mirrors `wgpu_types::StencilState`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StencilState {
    /// State for front-facing primitives.
    pub front: StencilFaceState,
    /// State for back-facing primitives.
    pub back: StencilFaceState,
    /// Mask applied to the stencil value when reading.
    pub read_mask: u32,
    /// Mask applied to the stencil value when writing.
    pub write_mask: u32,
}

impl StencilState {
    /// Returns `true` if the stencil test is enabled.
    ///
    /// Mirrors upstream: at least one face must differ from
    /// [`StencilFaceState::IGNORE`] **and** at least one mask must be
    /// non-zero.
    pub fn is_enabled(&self) -> bool {
        (self.front != StencilFaceState::IGNORE || self.back != StencilFaceState::IGNORE)
            && (self.read_mask != 0 || self.write_mask != 0)
    }

    /// Returns `true` if the stencil state does not mutate the target.
    ///
    /// Mirrors upstream `StencilState::is_read_only` (WebGPU render pipeline
    /// creation step 7): a zero write mask is read-only; otherwise a culled
    /// face counts as read-only.
    pub fn is_read_only(&self, cull_mode: CullMode) -> bool {
        if self.write_mask == 0 {
            return true;
        }
        let front_ro = cull_mode == CullMode::Front || self.front.is_read_only();
        let back_ro = cull_mode == CullMode::Back || self.back.is_read_only();
        front_ro && back_ro
    }

    /// Returns `true` if either face reads the stencil reference value.
    ///
    /// Mirrors upstream `StencilState::needs_ref_value`.
    pub fn needs_ref_value(&self) -> bool {
        self.front.needs_ref_value() || self.back.needs_ref_value()
    }
}

impl Default for StencilState {
    fn default() -> Self {
        Self {
            front: StencilFaceState::IGNORE,
            back: StencilFaceState::IGNORE,
            read_mask: 0,
            write_mask: 0,
        }
    }
}

/// Depth bias configuration.
///
/// Mirrors `wgpu_types::DepthBiasState`. Upstream implements `PartialEq` and
/// `Hash` manually over the `f32` bit patterns; this port omits comparison
/// traits for the float-bearing type (see the module docs).
#[derive(Clone, Copy, Debug)]
pub struct DepthBiasState {
    /// Constant depth bias, in units of the depth format.
    pub constant: i32,
    /// Slope depth bias.
    pub slope_scale: f32,
    /// Absolute clamp value for the depth bias.
    pub clamp: f32,
}

impl DepthBiasState {
    /// Returns `true` if bias is enabled (`constant != 0` or `slope_scale != 0`).
    ///
    /// Mirrors upstream `DepthBiasState::is_enabled`.
    pub fn is_enabled(self) -> bool {
        self.constant != 0 || self.slope_scale != 0.0
    }
}

impl Default for DepthBiasState {
    fn default() -> Self {
        Self {
            constant: 0,
            slope_scale: 0.0,
            clamp: 0.0,
        }
    }
}

/// Depth/stencil state of a render pipeline.
///
/// Mirrors `wgpu_types::DepthStencilState` / WebGPU `GPUDepthStencilState`.
/// `format` is mandatory; whether a pipeline has a depth/stencil attachment
/// at all is expressed by `Option<&DepthStencilState>` at the validator.
#[derive(Clone, Debug)]
pub struct DepthStencilState {
    /// Depth/stencil attachment format.
    pub format: TextureFormat,
    /// Whether to write depth. Must be `Some` for any format with a depth
    /// aspect.
    pub depth_write_enabled: Option<bool>,
    /// Depth comparison function. Required when depth writes are enabled or
    /// either stencil face's `depth_fail_op` is not `Keep`.
    pub depth_compare: Option<CompareFunction>,
    /// Stencil state.
    pub stencil: StencilState,
    /// Depth bias state.
    pub bias: DepthBiasState,
}

impl DepthStencilState {
    /// Returns `true` if depth testing or depth writing is enabled.
    ///
    /// Mirrors upstream `DepthStencilState::is_depth_enabled`:
    /// `depth_compare.unwrap_or_default() != CompareFunction::Always ||
    /// depth_write_enabled.unwrap_or_default()`.
    pub fn is_depth_enabled(&self) -> bool {
        let compare = match self.depth_compare {
            Some(compare) => compare,
            None => CompareFunction::Always,
        };
        let write_enabled = match self.depth_write_enabled {
            Some(enabled) => enabled,
            None => false,
        };
        compare != CompareFunction::Always || write_enabled
    }

    /// Returns `true` if depth is never written.
    ///
    /// Mirrors upstream `DepthStencilState::is_depth_read_only`.
    pub fn is_depth_read_only(&self) -> bool {
        match self.depth_write_enabled {
            Some(enabled) => !enabled,
            None => true,
        }
    }

    /// Returns `true` if the stencil state does not mutate the target.
    ///
    /// Mirrors upstream `DepthStencilState::is_stencil_read_only`, with
    /// [`CullMode`] in place of `Option<Face>`.
    pub fn is_stencil_read_only(&self, cull_mode: CullMode) -> bool {
        self.stencil.is_read_only(cull_mode)
    }
}

// ---------------------------------------------------------------------------
// Shader-output numeric types and color attachment compatibility
// ---------------------------------------------------------------------------

/// Number of lanes in a vector, in upstream `naga::VectorSize` order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorSize {
    /// 2-component vector.
    Bi,
    /// 3-component vector.
    Tri,
    /// 4-component vector.
    Quad,
}

impl VectorSize {
    /// Numeric lane count, matching upstream's ordering `Bi < Tri < Quad`.
    pub fn lanes(self) -> u8 {
        match self {
            Self::Bi => 2,
            Self::Tri => 3,
            Self::Quad => 4,
        }
    }
}

/// Dimension of a numeric shader type.
///
/// Mirrors the private `NumericDimension` of upstream
/// `wgpu-core/src/validation.rs` lines 90-105. `Matrix` never arises from
/// [`NumericType::from_texture_format`], but is retained so
/// [`NumericType::compatible_with_shader_output`] is the upstream predicate
/// verbatim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumericDimension {
    /// Scalar.
    Scalar,
    /// Vector of the given size.
    Vector(VectorSize),
    /// Matrix with `(columns, rows)` vector sizes.
    Matrix(VectorSize, VectorSize),
}

/// Scalar kind of a shader numeric type.
///
/// Mirrors the `kind` field of `naga::Scalar`. Scalar *width* is not
/// represented because upstream's `compatible_with_shader_output` compares
/// only scalar kind and dimension (the width is irrelevant to color-target
/// compatibility). `R64Uint` therefore maps to `Uint` like the 8/16/32-bit
/// unsigned formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarKind {
    /// Floating-point scalar.
    Float,
    /// Signed integer scalar.
    Sint,
    /// Unsigned integer scalar.
    Uint,
}

/// Numeric type of a shader interface value.
///
/// Mirrors the fields of upstream `NumericType` in
/// `wgpu-core/src/validation.rs` lines 107-123, with the field set exposed
/// for direct construction of shader output types in tests and future
/// interface validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NumericType {
    /// Scalar/vector/matrix dimension.
    pub dim: NumericDimension,
    /// Scalar kind.
    pub scalar: ScalarKind,
}

impl NumericType {
    /// Build a numeric type from explicit parts.
    pub fn new(dim: NumericDimension, scalar: ScalarKind) -> Self {
        Self { dim, scalar }
    }

    /// Build a scalar numeric type.
    pub fn scalar(scalar: ScalarKind) -> Self {
        Self {
            dim: NumericDimension::Scalar,
            scalar,
        }
    }

    /// Build a vector numeric type.
    pub fn vector(size: VectorSize, scalar: ScalarKind) -> Self {
        Self {
            dim: NumericDimension::Vector(size),
            scalar,
        }
    }

    /// The numeric type a fragment shader sees for a color target format.
    ///
    /// Mirrors upstream `NumericType::from_texture_format`
    /// (`wgpu-core/src/validation.rs` lines 1123-1205), including compressed
    /// formats. Upstream panics for depth/stencil formats, `NV12` and
    /// `P010`; this port returns `None` for those.
    pub fn from_texture_format(format: TextureFormat) -> Option<Self> {
        let (dim, scalar) = match format {
            TextureFormat::R8Unorm | TextureFormat::R8Snorm => {
                (NumericDimension::Scalar, ScalarKind::Float)
            }
            TextureFormat::R16Float | TextureFormat::R32Float => {
                (NumericDimension::Scalar, ScalarKind::Float)
            }
            TextureFormat::R8Uint | TextureFormat::R16Uint | TextureFormat::R32Uint => {
                (NumericDimension::Scalar, ScalarKind::Uint)
            }
            TextureFormat::R64Uint => (NumericDimension::Scalar, ScalarKind::Uint),
            TextureFormat::R8Sint | TextureFormat::R16Sint | TextureFormat::R32Sint => {
                (NumericDimension::Scalar, ScalarKind::Sint)
            }
            TextureFormat::Rg8Unorm | TextureFormat::Rg8Snorm => {
                (NumericDimension::Vector(VectorSize::Bi), ScalarKind::Float)
            }
            TextureFormat::Rg16Float | TextureFormat::Rg32Float => {
                (NumericDimension::Vector(VectorSize::Bi), ScalarKind::Float)
            }
            TextureFormat::Rg8Uint | TextureFormat::Rg16Uint | TextureFormat::Rg32Uint => {
                (NumericDimension::Vector(VectorSize::Bi), ScalarKind::Uint)
            }
            TextureFormat::Rg8Sint | TextureFormat::Rg16Sint | TextureFormat::Rg32Sint => {
                (NumericDimension::Vector(VectorSize::Bi), ScalarKind::Sint)
            }
            TextureFormat::R16Snorm | TextureFormat::R16Unorm => {
                (NumericDimension::Scalar, ScalarKind::Float)
            }
            TextureFormat::Rg16Snorm | TextureFormat::Rg16Unorm => {
                (NumericDimension::Vector(VectorSize::Bi), ScalarKind::Float)
            }
            TextureFormat::Rgba8Unorm
            | TextureFormat::Rgba8UnormSrgb
            | TextureFormat::Rgba8Snorm
            | TextureFormat::Bgra8Unorm
            | TextureFormat::Bgra8UnormSrgb
            | TextureFormat::Rgb10a2Unorm
            | TextureFormat::Rgba16Float
            | TextureFormat::Rgba32Float
            | TextureFormat::Rgba16Snorm
            | TextureFormat::Rgba16Unorm => {
                (NumericDimension::Vector(VectorSize::Quad), ScalarKind::Float)
            }
            TextureFormat::Rgba8Uint
            | TextureFormat::Rgba16Uint
            | TextureFormat::Rgba32Uint
            | TextureFormat::Rgb10a2Uint => {
                (NumericDimension::Vector(VectorSize::Quad), ScalarKind::Uint)
            }
            TextureFormat::Rgba8Sint | TextureFormat::Rgba16Sint | TextureFormat::Rgba32Sint => {
                (NumericDimension::Vector(VectorSize::Quad), ScalarKind::Sint)
            }
            TextureFormat::Rg11b10Ufloat | TextureFormat::Rgb9e5Ufloat => {
                (NumericDimension::Vector(VectorSize::Tri), ScalarKind::Float)
            }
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
            | TextureFormat::Astc { .. } => {
                (NumericDimension::Vector(VectorSize::Quad), ScalarKind::Float)
            }
            TextureFormat::Bc4RUnorm
            | TextureFormat::Bc4RSnorm
            | TextureFormat::EacR11Unorm
            | TextureFormat::EacR11Snorm => (NumericDimension::Scalar, ScalarKind::Float),
            TextureFormat::Bc5RgUnorm
            | TextureFormat::Bc5RgSnorm
            | TextureFormat::EacRg11Unorm
            | TextureFormat::EacRg11Snorm => {
                (NumericDimension::Vector(VectorSize::Bi), ScalarKind::Float)
            }
            TextureFormat::Bc6hRgbUfloat
            | TextureFormat::Bc6hRgbFloat
            | TextureFormat::Etc2Rgb8Unorm
            | TextureFormat::Etc2Rgb8UnormSrgb => {
                (NumericDimension::Vector(VectorSize::Tri), ScalarKind::Float)
            }
            TextureFormat::Stencil8
            | TextureFormat::Depth16Unorm
            | TextureFormat::Depth24Plus
            | TextureFormat::Depth24PlusStencil8
            | TextureFormat::Depth32Float
            | TextureFormat::Depth32FloatStencil8
            | TextureFormat::NV12
            | TextureFormat::P010 => return None,
        };
        Some(Self { dim, scalar })
    }

    /// Returns `true` if a fragment shader output of type `shader` can be
    /// written to a color target of type `self`.
    ///
    /// Mirrors upstream `NumericType::compatible_with_shader_output`:
    /// scalar kinds must match; a scalar pipeline target is covered by scalar
    /// or vector outputs; vectors are covariant in lane count (`pipeline <=
    /// shader`); matrices require identical dimensions. The scalar width is
    /// not compared, exactly as upstream.
    pub fn compatible_with_shader_output(self, shader: NumericType) -> bool {
        if self.scalar != shader.scalar {
            return false;
        }
        match (self.dim, shader.dim) {
            (NumericDimension::Scalar, NumericDimension::Scalar) => true,
            (NumericDimension::Scalar, NumericDimension::Vector(_)) => true,
            (NumericDimension::Vector(pipeline), NumericDimension::Vector(shader)) => {
                pipeline.lanes() <= shader.lanes()
            }
            (
                NumericDimension::Matrix(pipeline_columns, pipeline_rows),
                NumericDimension::Matrix(shader_columns, shader_rows),
            ) => pipeline_columns == shader_columns && pipeline_rows == shader_rows,
            _ => false,
        }
    }
}

/// Check a color target's format and blend state against a fragment shader
/// output type.
///
/// Mirrors upstream `validation::check_color_attachment_compatibility`
/// (`wgpu-core/src/validation.rs` lines 1223-1252):
///
/// 1. the target format's [`NumericType`] must be
///    [`NumericType::compatible_with_shader_output`] with `output_ty`;
/// 2. when blending is enabled, the **color** component's `src_factor` then
///    `dst_factor` may only use source-alpha factors if the shader output is
///    a 4-component vector (`InvalidAlphaBlend` names the factor
///    `"source"` / `"destination"`). The alpha blend component is not
///    inspected, matching upstream.
///
/// Port totalization: a format for which
/// [`NumericType::from_texture_format`] is `None` yields
/// [`ColorStateError::FormatNotColor`] instead of upstream's panic (upstream
/// never calls this helper for a non-color format).
pub fn check_color_attachment_compatibility(
    state: &ColorTargetState,
    output_ty: NumericType,
) -> Result<(), ColorStateError> {
    let pipeline_ty = match NumericType::from_texture_format(state.format) {
        Some(ty) => ty,
        None => return Err(ColorStateError::FormatNotColor(state.format)),
    };
    if !pipeline_ty.compatible_with_shader_output(output_ty) {
        return Err(ColorStateError::IncompatibleFormat {
            pipeline: pipeline_ty,
            shader: output_ty,
        });
    }
    if let Some(blend) = state.blend {
        let src_factor = blend.color.src_factor;
        if src_factor.uses_source_alpha()
            && output_ty.dim != NumericDimension::Vector(VectorSize::Quad)
        {
            return Err(ColorStateError::InvalidAlphaBlend {
                which: "source",
                factor: src_factor,
            });
        }
        let dst_factor = blend.color.dst_factor;
        if dst_factor.uses_source_alpha()
            && output_ty.dim != NumericDimension::Vector(VectorSize::Quad)
        {
            return Err(ColorStateError::InvalidAlphaBlend {
                which: "destination",
                factor: dst_factor,
            });
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Target byte cost and component alignment helpers
// ---------------------------------------------------------------------------

/// Largest value [`target_pixel_byte_cost`] can return.
///
/// Mirrors upstream `TextureFormat::MAX_TARGET_PIXEL_BYTE_COST`.
pub const MAX_TARGET_PIXEL_BYTE_COST: u32 = 16;

/// Number of bytes a color attachment of `format` occupies per pixel.
///
/// Mirrors upstream `wgpu_types::TextureFormat::target_pixel_byte_cost`
/// (`wgpu-types/src/texture/format.rs` lines 1323-1401), which is not exposed
/// by [`crate::format`] (that module is outside this batch's write scope).
/// Returns `None` for depth/stencil, multi-planar, `Rgb9e5Ufloat` and all
/// compressed formats.
pub fn target_pixel_byte_cost(format: TextureFormat) -> Option<u32> {
    match format {
        TextureFormat::R8Unorm
        | TextureFormat::R8Snorm
        | TextureFormat::R8Uint
        | TextureFormat::R8Sint => Some(1),
        TextureFormat::Rg8Unorm
        | TextureFormat::Rg8Snorm
        | TextureFormat::Rg8Uint
        | TextureFormat::Rg8Sint
        | TextureFormat::R16Uint
        | TextureFormat::R16Sint
        | TextureFormat::R16Unorm
        | TextureFormat::R16Snorm
        | TextureFormat::R16Float => Some(2),
        TextureFormat::Rgba8Uint
        | TextureFormat::Rgba8Sint
        | TextureFormat::Rg16Uint
        | TextureFormat::Rg16Sint
        | TextureFormat::Rg16Unorm
        | TextureFormat::Rg16Snorm
        | TextureFormat::Rg16Float
        | TextureFormat::R32Uint
        | TextureFormat::R32Sint
        | TextureFormat::R32Float => Some(4),
        TextureFormat::Rgba8Unorm
        | TextureFormat::Rgba8UnormSrgb
        | TextureFormat::Rgba8Snorm
        | TextureFormat::Bgra8Unorm
        | TextureFormat::Bgra8UnormSrgb
        | TextureFormat::Rgba16Uint
        | TextureFormat::Rgba16Sint
        | TextureFormat::Rgba16Unorm
        | TextureFormat::Rgba16Snorm
        | TextureFormat::Rgba16Float
        | TextureFormat::R64Uint
        | TextureFormat::Rg32Uint
        | TextureFormat::Rg32Sint
        | TextureFormat::Rg32Float
        | TextureFormat::Rgb10a2Uint
        | TextureFormat::Rgb10a2Unorm
        | TextureFormat::Rg11b10Ufloat => Some(8),
        TextureFormat::Rgba32Uint
        | TextureFormat::Rgba32Sint
        | TextureFormat::Rgba32Float => Some(16),
        TextureFormat::Stencil8
        | TextureFormat::Depth16Unorm
        | TextureFormat::Depth24Plus
        | TextureFormat::Depth24PlusStencil8
        | TextureFormat::Depth32Float
        | TextureFormat::Depth32FloatStencil8
        | TextureFormat::NV12
        | TextureFormat::P010
        | TextureFormat::Rgb9e5Ufloat
        | TextureFormat::Bc1RgbaUnorm
        | TextureFormat::Bc1RgbaUnormSrgb
        | TextureFormat::Bc2RgbaUnorm
        | TextureFormat::Bc2RgbaUnormSrgb
        | TextureFormat::Bc3RgbaUnorm
        | TextureFormat::Bc3RgbaUnormSrgb
        | TextureFormat::Bc4RUnorm
        | TextureFormat::Bc4RSnorm
        | TextureFormat::Bc5RgUnorm
        | TextureFormat::Bc5RgSnorm
        | TextureFormat::Bc6hRgbUfloat
        | TextureFormat::Bc6hRgbFloat
        | TextureFormat::Bc7RgbaUnorm
        | TextureFormat::Bc7RgbaUnormSrgb
        | TextureFormat::Etc2Rgb8Unorm
        | TextureFormat::Etc2Rgb8UnormSrgb
        | TextureFormat::Etc2Rgb8A1Unorm
        | TextureFormat::Etc2Rgb8A1UnormSrgb
        | TextureFormat::Etc2Rgba8Unorm
        | TextureFormat::Etc2Rgba8UnormSrgb
        | TextureFormat::EacR11Unorm
        | TextureFormat::EacR11Snorm
        | TextureFormat::EacRg11Unorm
        | TextureFormat::EacRg11Snorm
        | TextureFormat::Astc { .. } => None,
    }
}

/// Required component alignment of a color attachment of `format`.
///
/// Mirrors upstream `wgpu_types::TextureFormat::target_component_alignment`
/// (`wgpu-types/src/texture/format.rs` lines 1403-1485). `None` for the same
/// formats as [`target_pixel_byte_cost`].
pub fn target_component_alignment(format: TextureFormat) -> Option<u32> {
    match format {
        TextureFormat::R8Unorm
        | TextureFormat::R8Snorm
        | TextureFormat::R8Uint
        | TextureFormat::R8Sint
        | TextureFormat::Rg8Unorm
        | TextureFormat::Rg8Snorm
        | TextureFormat::Rg8Uint
        | TextureFormat::Rg8Sint
        | TextureFormat::Rgba8Unorm
        | TextureFormat::Rgba8UnormSrgb
        | TextureFormat::Rgba8Snorm
        | TextureFormat::Rgba8Uint
        | TextureFormat::Rgba8Sint
        | TextureFormat::Bgra8Unorm
        | TextureFormat::Bgra8UnormSrgb => Some(1),
        TextureFormat::R16Uint
        | TextureFormat::R16Sint
        | TextureFormat::R16Unorm
        | TextureFormat::R16Snorm
        | TextureFormat::R16Float
        | TextureFormat::Rg16Uint
        | TextureFormat::Rg16Sint
        | TextureFormat::Rg16Unorm
        | TextureFormat::Rg16Snorm
        | TextureFormat::Rg16Float
        | TextureFormat::Rgba16Uint
        | TextureFormat::Rgba16Sint
        | TextureFormat::Rgba16Unorm
        | TextureFormat::Rgba16Snorm
        | TextureFormat::Rgba16Float => Some(2),
        TextureFormat::R32Uint
        | TextureFormat::R32Sint
        | TextureFormat::R32Float
        | TextureFormat::R64Uint
        | TextureFormat::Rg32Uint
        | TextureFormat::Rg32Sint
        | TextureFormat::Rg32Float
        | TextureFormat::Rgba32Uint
        | TextureFormat::Rgba32Sint
        | TextureFormat::Rgba32Float
        | TextureFormat::Rgb10a2Uint
        | TextureFormat::Rgb10a2Unorm
        | TextureFormat::Rg11b10Ufloat => Some(4),
        TextureFormat::Stencil8
        | TextureFormat::Depth16Unorm
        | TextureFormat::Depth24Plus
        | TextureFormat::Depth24PlusStencil8
        | TextureFormat::Depth32Float
        | TextureFormat::Depth32FloatStencil8
        | TextureFormat::NV12
        | TextureFormat::P010
        | TextureFormat::Rgb9e5Ufloat
        | TextureFormat::Bc1RgbaUnorm
        | TextureFormat::Bc1RgbaUnormSrgb
        | TextureFormat::Bc2RgbaUnorm
        | TextureFormat::Bc2RgbaUnormSrgb
        | TextureFormat::Bc3RgbaUnorm
        | TextureFormat::Bc3RgbaUnormSrgb
        | TextureFormat::Bc4RUnorm
        | TextureFormat::Bc4RSnorm
        | TextureFormat::Bc5RgUnorm
        | TextureFormat::Bc5RgSnorm
        | TextureFormat::Bc6hRgbUfloat
        | TextureFormat::Bc6hRgbFloat
        | TextureFormat::Bc7RgbaUnorm
        | TextureFormat::Bc7RgbaUnormSrgb
        | TextureFormat::Etc2Rgb8Unorm
        | TextureFormat::Etc2Rgb8UnormSrgb
        | TextureFormat::Etc2Rgb8A1Unorm
        | TextureFormat::Etc2Rgb8A1UnormSrgb
        | TextureFormat::Etc2Rgba8Unorm
        | TextureFormat::Etc2Rgba8UnormSrgb
        | TextureFormat::EacR11Unorm
        | TextureFormat::EacR11Snorm
        | TextureFormat::EacRg11Unorm
        | TextureFormat::EacRg11Snorm
        | TextureFormat::Astc { .. } => None,
    }
}

// ---------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------

/// One entry of the caller-supplied format-feature table.
///
/// [`PipelineValidationContext::format_features`] is a list of these, one per
/// format the pipeline may use. A format with no entry is treated as having
/// [`TextureFormatFeatures::default`] (no allowed usages, no property flags).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatFeaturesEntry {
    /// The format described by this entry.
    pub format: TextureFormat,
    /// Resolved `allowed_usages` and property flags for `format`.
    pub features: TextureFormatFeatures,
}

/// Feature and downlevel gates that [`crate::flags`] does not declare.
///
/// Each boolean mirrors one upstream feature/downlevel flag (see the module
/// documentation table). `Default` leaves every gate disabled; [`all`]
/// enables every gate.
///
/// [`all`]: PipelineCapabilities::all
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineCapabilities {
    /// Upstream `Features::DEPTH_CLIP_CONTROL`; required by
    /// `PrimitiveState::unclipped_depth`.
    pub depth_clip_control: bool,
    /// Upstream `Features::POLYGON_MODE_LINE`; required by
    /// `PolygonMode::Line`.
    pub polygon_mode_line: bool,
    /// Upstream `Features::POLYGON_MODE_POINT`; required by
    /// `PolygonMode::Point`.
    pub polygon_mode_point: bool,
    /// Upstream `Features::CONSERVATIVE_RASTERIZATION`; required by
    /// `PrimitiveState::conservative`.
    pub conservative_rasterization: bool,
    /// Upstream `DownlevelFlags::INDEPENDENT_BLEND`; required when color
    /// targets differ in `write_mask` or `blend`.
    pub independent_blend: bool,
    /// Upstream `Features::DUAL_SOURCE_BLENDING`; required by `Src1*` blend
    /// factors.
    pub dual_source_blending: bool,
    /// Upstream `DownlevelFlags::DEPTH_BIAS_CLAMP`; required when
    /// `DepthBiasState::clamp != 0.0`.
    pub depth_bias_clamp: bool,
}

impl PipelineCapabilities {
    /// Enable every capability.
    pub fn all() -> Self {
        Self {
            depth_clip_control: true,
            polygon_mode_line: true,
            polygon_mode_point: true,
            conservative_rasterization: true,
            independent_blend: true,
            dual_source_blending: true,
            depth_bias_clamp: true,
        }
    }

    /// Disable every capability (same as `Default::default()`).
    pub fn empty() -> Self {
        Self::default()
    }

    /// `true` when the named capability is enabled.
    pub fn allows(self, capability: PipelineCapability) -> bool {
        match capability {
            PipelineCapability::DepthClipControl => self.depth_clip_control,
            PipelineCapability::PolygonModeLine => self.polygon_mode_line,
            PipelineCapability::PolygonModePoint => self.polygon_mode_point,
            PipelineCapability::ConservativeRasterization => self.conservative_rasterization,
            PipelineCapability::IndependentBlend => self.independent_blend,
            PipelineCapability::DualSourceBlending => self.dual_source_blending,
            PipelineCapability::DepthBiasClamp => self.depth_bias_clamp,
        }
    }
}

/// A named upstream feature/downlevel gate from [`PipelineCapabilities`].
///
/// Used as the payload of [`PipelineValidationError::MissingCapability`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PipelineCapability {
    /// Upstream `Features::DEPTH_CLIP_CONTROL`.
    DepthClipControl,
    /// Upstream `Features::POLYGON_MODE_LINE`.
    PolygonModeLine,
    /// Upstream `Features::POLYGON_MODE_POINT`.
    PolygonModePoint,
    /// Upstream `Features::CONSERVATIVE_RASTERIZATION`.
    ConservativeRasterization,
    /// Upstream `DownlevelFlags::INDEPENDENT_BLEND`.
    IndependentBlend,
    /// Upstream `Features::DUAL_SOURCE_BLENDING`.
    DualSourceBlending,
    /// Upstream `DownlevelFlags::DEPTH_BIAS_CLAMP`.
    DepthBiasClamp,
}

/// Everything [`validate_render_pipeline_state`] and its sub-validators need.
///
/// `limits`, `features` and `downlevel` mirror the other context types in
/// this crate. `capabilities` supplies the seven upstream gates missing from
/// [`crate::flags::DownlevelFlags`] (`features` is only used for
/// `TextureFormat::required_features()`). `format_features` is the
/// caller-resolved per-format feature table; see the module documentation.
/// A format absent from `format_features` is treated as having no allowed
/// usages and no flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineValidationContext {
    /// Device limits. Read: `max_color_attachments`,
    /// `max_color_attachment_bytes_per_sample`.
    pub limits: Limits,
    /// Enabled device features. Read for `TextureFormat::required_features()`.
    pub features: Features,
    /// Downlevel flags, carried for context-shape parity. No flag currently
    /// declared in [`crate::flags::DownlevelFlags`] is read by this slice; the
    /// needed downlevel gates are in `capabilities`.
    pub downlevel: DownlevelFlags,
    /// Port-local feature/downlevel gates missing from `crate::flags`.
    pub capabilities: PipelineCapabilities,
    /// Resolved features for every format the pipeline may use.
    pub format_features: Vec<FormatFeaturesEntry>,
}

impl PipelineValidationContext {
    /// Resolved features for `format`, or [`TextureFormatFeatures::default`]
    /// when no entry exists.
    ///
    /// No entry means no allowed usages and no property flags, so a format
    /// the caller did not resolve fails the render-attachment check.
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

    /// Port analogue of upstream `Device::describe_format_features`.
    ///
    /// First checks `format.required_features()` against `self.features`
    /// (returning the missing bits), then returns the caller-supplied
    /// [`TextureFormatFeatures`] for `format` (default if absent). Upstream
    /// chooses between the adapter table and the guaranteed table based on
    /// `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` / downlevel state; that
    /// choice is the caller's when it builds `format_features`.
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
// Error types
// ---------------------------------------------------------------------------

/// An error from one color target's state checks or from
/// [`check_color_attachment_compatibility`].
///
/// Mirrors the validation-relevant `wgpu_core::pipeline::ColorStateError`
/// variants used by `create_render_pipeline_or_error_inner` and
/// `validation::check_color_attachment_compatibility`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColorStateError {
    /// `write_mask` contains bits outside [`ColorWrites::ALL`].
    InvalidWriteMask(ColorWrites),
    /// The format's `allowed_usages` lack `RENDER_ATTACHMENT`.
    FormatNotRenderable(TextureFormat),
    /// Blending was requested but the format's flags lack `BLENDABLE`.
    FormatNotBlendable(TextureFormat),
    /// The format has no color aspect.
    FormatNotColor(TextureFormat),
    /// `sample_count > 1` is not supported by the format's flags.
    ///
    /// `supported` is the supported-sample-count list of the supplied
    /// `format_features` flags. Upstream carries the guaranteed and
    /// adapter-specific lists separately; this port has one supplied table.
    InvalidSampleCount {
        /// Requested pipeline sample count.
        count: u32,
        /// Target format that does not support `count`.
        format: TextureFormat,
        /// Sample counts supported by the supplied format flags.
        supported: Vec<u32>,
    },
    /// A second-blend-source factor was used on a target other than index 0.
    BlendFactorOnUnsupportedTarget {
        /// The offending factor.
        factor: BlendFactor,
        /// Index of the offending target in the full `color_targets` slice.
        target: u32,
    },
    /// A `Min`/`Max` blend operation used a factor other than `One`.
    InvalidMinMaxBlendFactor {
        /// The offending factor.
        factor: BlendFactor,
        /// Index of the offending target.
        target: u32,
    },
    /// The shader output type is not covered by the target format's numeric
    /// type (`check_color_attachment_compatibility`).
    IncompatibleFormat {
        /// Numeric type of the pipeline's target format.
        pipeline: NumericType,
        /// Numeric type of the shader output.
        shader: NumericType,
    },
    /// A source-alpha factor was used in the color blend component with a
    /// shader output that is not a 4-component vector.
    InvalidAlphaBlend {
        /// `"source"` or `"destination"`.
        which: &'static str,
        /// The offending factor.
        factor: BlendFactor,
    },
}

/// An error from the color attachment count or bytes-per-sample helpers.
///
/// Mirrors `wgpu_core::validation::ColorAttachmentError`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColorAttachmentError {
    /// More color target entries (including `None` slots) than
    /// `limits.max_color_attachments`.
    TooMany {
        /// `color_targets.len()`.
        given: usize,
        /// `limits.max_color_attachments` as `usize`.
        limit: usize,
    },
    /// The color attachments require more than
    /// `limits.max_color_attachment_bytes_per_sample` bytes per sample.
    TooManyBytesPerSample {
        /// Total from the WebGPU color-attachment byte-cost algorithm.
        total: u32,
        /// `limits.max_color_attachment_bytes_per_sample`.
        limit: u32,
    },
    /// Port-local totalization of upstream's `unwrap()` in
    /// `validate_color_attachment_bytes_per_sample`: the format has no target
    /// pixel byte cost or component alignment (compressed, `Rgb9e5Ufloat`,
    /// depth/stencil or multi-planar), so it cannot be a real color target.
    /// Only reachable if a caller's format-feature table incorrectly marks
    /// such a format renderable.
    UnsupportedTargetFormat(TextureFormat),
}

/// An error from [`validate_depth_stencil_state`].
///
/// Mirrors the validation-relevant `wgpu_core::pipeline::
/// DepthStencilStateError` variants used by
/// `create_render_pipeline_or_error_inner`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DepthStencilStateError {
    /// The format is neither a depth nor a stencil format.
    FormatNotDepthOrStencil(TextureFormat),
    /// The format's `allowed_usages` lack `RENDER_ATTACHMENT`.
    FormatNotRenderable(TextureFormat),
    /// Depth testing/writing was enabled on a stencil-only format.
    FormatNotDepth(TextureFormat),
    /// A format with a depth aspect must specify `depth_write_enabled`.
    MissingDepthWriteEnabled(TextureFormat),
    /// `depth_write_enabled == Some(true)` or a stencil face's
    /// `depth_fail_op != Keep` requires `depth_compare: Some(_)`.
    MissingDepthCompare(TextureFormat),
    /// The stencil test is enabled on a format without a stencil aspect.
    FormatNotStencil(TextureFormat),
    /// `sample_count > 1` is not supported by the format's flags.
    InvalidSampleCount {
        /// Requested pipeline sample count.
        count: u32,
        /// Depth/stencil format that does not support `count`.
        format: TextureFormat,
        /// Sample counts supported by the supplied format flags.
        supported: Vec<u32>,
    },
    /// Depth bias is enabled (or `clamp != 0.0`) on a non-triangle topology.
    DepthBiasWithIncompatibleTopology(PrimitiveTopology),
}

/// An error from [`validate_render_pipeline_state`] and the sub-validators.
///
/// Mirrors the validation-relevant `wgpu_core::pipeline::CreateRenderPipelineError`
/// (formerly `RenderError`) variants produced before shader validation. See
/// the module documentation for payload adaptations.
///
/// Also exported under the alias [`CreateRenderPipelineStateError`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineValidationError {
    /// A format's required device features are not enabled
    /// (`describe_format_features` -> `require_features`).
    MissingFeatures(Features),
    /// One of the port-local capability gates is not enabled.
    MissingCapability(PipelineCapability),
    /// `strip_index_format` was set for a non-strip topology.
    StripIndexFormatForNonStripTopology {
        /// The offending `strip_index_format`.
        strip_index_format: Option<IndexFormat>,
        /// The non-strip topology.
        topology: PrimitiveTopology,
    },
    /// `conservative == true` with a polygon mode other than `Fill`.
    ConservativeRasterizationNonFillPolygonMode,
    /// A per-target color state failure at `target` (index into the full
    /// `color_targets` slice, including `None` slots).
    ColorState {
        /// Target index.
        target: u32,
        /// The first failing color state check.
        error: ColorStateError,
    },
    /// Target 0 uses dual-source blending but more than one color target slot
    /// is present.
    DualSourceBlendingWithMultipleColorTargets {
        /// `color_targets.len()`, including `None` slots.
        count: usize,
    },
    /// A color attachment count / bytes-per-sample failure.
    ColorAttachment(ColorAttachmentError),
    /// A depth/stencil state failure.
    DepthStencilState(DepthStencilStateError),
    /// Neither a color target nor a depth/stencil state was specified.
    NoTargetSpecified,
    /// `multisample.count` is zero, greater than 32, or not a power of two.
    InvalidSampleCount(u32),
}

/// Alias for [`PipelineValidationError`] under the "create pipeline" name.
pub type CreateRenderPipelineStateError = PipelineValidationError;

/// Alias for [`PipelineValidationError`]'s `.0` in upstream's `RenderError`.
pub type RenderPipelineStateError = PipelineValidationError;

// ---------------------------------------------------------------------------
// Primitive state
// ---------------------------------------------------------------------------

/// Validate [`PrimitiveState`] against the capability gates.
///
/// Exact port of `create_render_pipeline_or_error_inner` lines 4927-4952, in
/// upstream order:
///
/// 1. `strip_index_format.is_some()` on a non-strip topology ->
///    [`PipelineValidationError::StripIndexFormatForNonStripTopology`];
/// 2. `unclipped_depth` without [`PipelineCapability::DepthClipControl`] ->
///    `MissingCapability(DepthClipControl)`;
/// 3. `polygon_mode == PolygonMode::Line` without
///    [`PipelineCapability::PolygonModeLine`] -> `MissingCapability(PolygonModeLine)`;
/// 4. `polygon_mode == PolygonMode::Point` without
///    [`PipelineCapability::PolygonModePoint`] -> `MissingCapability(PolygonModePoint)`;
/// 5. `conservative` without
///    [`PipelineCapability::ConservativeRasterization`] ->
///    `MissingCapability(ConservativeRasterization)`;
/// 6. `conservative` with a non-`Fill` polygon mode ->
///    [`PipelineValidationError::ConservativeRasterizationNonFillPolygonMode`].
///
/// Note that step 6 runs after the polygon-mode feature gates, so a
/// conservative `Line` polygon without the line feature reports the missing
/// capability first.
pub fn validate_primitive_state(
    primitive: &PrimitiveState,
    ctx: &PipelineValidationContext,
) -> Result<(), PipelineValidationError> {
    if primitive.strip_index_format.is_some() && !primitive.topology.is_strip() {
        return Err(PipelineValidationError::StripIndexFormatForNonStripTopology {
            strip_index_format: primitive.strip_index_format,
            topology: primitive.topology,
        });
    }
    if primitive.unclipped_depth
        && !ctx
            .capabilities
            .allows(PipelineCapability::DepthClipControl)
    {
        return Err(PipelineValidationError::MissingCapability(
            PipelineCapability::DepthClipControl,
        ));
    }
    if primitive.polygon_mode == PolygonMode::Line
        && !ctx
            .capabilities
            .allows(PipelineCapability::PolygonModeLine)
    {
        return Err(PipelineValidationError::MissingCapability(
            PipelineCapability::PolygonModeLine,
        ));
    }
    if primitive.polygon_mode == PolygonMode::Point
        && !ctx
            .capabilities
            .allows(PipelineCapability::PolygonModePoint)
    {
        return Err(PipelineValidationError::MissingCapability(
            PipelineCapability::PolygonModePoint,
        ));
    }
    if primitive.conservative
        && !ctx
            .capabilities
            .allows(PipelineCapability::ConservativeRasterization)
    {
        return Err(PipelineValidationError::MissingCapability(
            PipelineCapability::ConservativeRasterization,
        ));
    }
    if primitive.conservative && primitive.polygon_mode != PolygonMode::Fill {
        return Err(PipelineValidationError::ConservativeRasterizationNonFillPolygonMode);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Multisample state
// ---------------------------------------------------------------------------

fn is_power_of_two(value: u32) -> bool {
    value != 0 && (value & (value - 1)) == 0
}

/// Validate the pipeline-wide sample count.
///
/// Exact port of the `samples` block at
/// `create_render_pipeline_or_error_inner` lines 5166-5172:
///
/// ```text
/// count == 0 || count > 32 || !count.is_power_of_two()
///     -> InvalidSampleCount(count)
/// ```
///
/// This check runs late in upstream (after the color and depth target checks
/// and after `NoTargetSpecified`); [`validate_render_pipeline_state`] calls it
/// in that position. In particular, per-format sample count checks can fail
/// first for `count > 1`; see the module documentation.
///
/// The pinned upstream code does **not** inspect `mask` or
/// `alpha_to_coverage_enabled` during pipeline creation, so neither is
/// validated here.
pub fn validate_multisample_state(
    multisample: &MultisampleState,
) -> Result<(), PipelineValidationError> {
    let count = multisample.count;
    if count == 0 || count > 32 || !is_power_of_two(count) {
        return Err(PipelineValidationError::InvalidSampleCount(count));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Color attachments
// ---------------------------------------------------------------------------

/// Check the number of color target slots against a limit.
///
/// Exact port of `validation::check_color_attachment_count`
/// (`wgpu-core/src/validation.rs` lines 2267-2280): every slot counts,
/// including `None` entries.
pub fn check_color_attachment_count(
    num_attachments: usize,
    limit: u32,
) -> Result<(), ColorAttachmentError> {
    let limit = limit as usize;
    if num_attachments > limit {
        return Err(ColorAttachmentError::TooMany {
            given: num_attachments,
            limit,
        });
    }
    Ok(())
}

/// Require independent blending when `Some` color targets differ.
///
/// Exact port of the block at `create_render_pipeline_or_error_inner` lines
/// 4774-4785: collect the `Some` targets in order; if there is more than one
/// and any target after the first differs from the first in `write_mask` or
/// `blend`, require [`PipelineCapability::IndependentBlend`] (upstream
/// `DownlevelFlags::INDEPENDENT_BLEND`). `None` slots are ignored and do not
/// become the reference target.
pub fn validate_independent_blend(
    color_targets: &[Option<ColorTargetState>],
    ctx: &PipelineValidationContext,
) -> Result<(), PipelineValidationError> {
    let mut first: Option<ColorTargetState> = None;
    let mut differs = false;
    let mut index = 0;
    while index < color_targets.len() {
        match &color_targets[index] {
            Some(target) => match &first {
                None => {
                    first = Some(target.clone());
                }
                Some(first_target) => {
                    if target.write_mask != first_target.write_mask
                        || target.blend != first_target.blend
                    {
                        differs = true;
                    }
                }
            },
            None => {}
        }
        index += 1;
    }
    if differs && !ctx.capabilities.allows(PipelineCapability::IndependentBlend) {
        return Err(PipelineValidationError::MissingCapability(
            PipelineCapability::IndependentBlend,
        ));
    }
    Ok(())
}

/// Validate one target's blend factors and report whether it used dual-source
/// blending on target 0.
///
/// Mirrors the blend-factor block at lines 5006-5034: for the color then
/// alpha component and the `src_factor` then `dst_factor` of each:
///
/// * a second-blend-source factor requires
///   [`PipelineCapability::DualSourceBlending`] (feature error first), then
///   is only allowed at target index 0;
/// * a `Min`/`Max` operation requires the factor to be
///   [`BlendFactor::One`].
fn validate_blend_factors(
    blend: BlendState,
    target_index: u32,
    ctx: &PipelineValidationContext,
) -> Result<bool, PipelineValidationError> {
    let mut used_dual_source_on_target_zero = false;
    let components: [BlendComponent; 2] = [blend.color, blend.alpha];
    let mut component_index = 0;
    while component_index < components.len() {
        let component = components[component_index];
        let factors: [BlendFactor; 2] = [component.src_factor, component.dst_factor];
        let mut factor_index = 0;
        while factor_index < factors.len() {
            let factor = factors[factor_index];
            if factor.uses_second_blend_source() {
                if !ctx
                    .capabilities
                    .allows(PipelineCapability::DualSourceBlending)
                {
                    return Err(PipelineValidationError::MissingCapability(
                        PipelineCapability::DualSourceBlending,
                    ));
                }
                if target_index == 0 {
                    used_dual_source_on_target_zero = true;
                } else {
                    return Err(PipelineValidationError::ColorState {
                        target: target_index,
                        error: ColorStateError::BlendFactorOnUnsupportedTarget {
                            factor,
                            target: target_index,
                        },
                    });
                }
            }
            if (component.operation == BlendOperation::Min
                || component.operation == BlendOperation::Max)
                && factor != BlendFactor::One
            {
                return Err(PipelineValidationError::ColorState {
                    target: target_index,
                    error: ColorStateError::InvalidMinMaxBlendFactor {
                        factor,
                        target: target_index,
                    },
                });
            }
            factor_index += 1;
        }
        component_index += 1;
    }
    Ok(used_dual_source_on_target_zero)
}

/// Validate each `Some` color target, the dual-source target count, and the
/// per-sample attachment byte cost.
///
/// This is the part of color-target validation that upstream runs **after**
/// the attachment count and independent-blend checks (and, in the full
/// pipeline function, after primitive state). It is exposed separately so
/// [`validate_render_pipeline_state`] can keep that upstream order;
/// [`validate_color_targets`] runs count + independent blend + this function
/// for standalone use.
///
/// See the module documentation for the exact per-target order. In summary:
/// write mask; format required features (top-level `MissingFeatures`);
/// renderable; blendable; color aspect; sample count; blend factors; then the
/// dual-source multi-target check; then the bytes-per-sample limit.
pub fn validate_color_target_states(
    color_targets: &[Option<ColorTargetState>],
    sample_count: u32,
    ctx: &PipelineValidationContext,
) -> Result<(), PipelineValidationError> {
    let mut dual_source_blending = false;
    let mut index: usize = 0;
    while index < color_targets.len() {
        let target = match &color_targets[index] {
            Some(target) => target,
            None => {
                index += 1;
                continue;
            }
        };
        let target_index = index as u32;

        // 1. Unknown write-mask bits (checked before describe_format_features).
        if target.write_mask.contains_unknown_bits() {
            return Err(PipelineValidationError::ColorState {
                target: target_index,
                error: ColorStateError::InvalidWriteMask(target.write_mask),
            });
        }

        // 2. describe_format_features: required features first, then table.
        let format_features = match ctx.describe_format_features(target.format) {
            Ok(features) => features,
            Err(missing) => return Err(PipelineValidationError::MissingFeatures(missing)),
        };

        // 3. RENDER_ATTACHMENT allowed usage.
        if !format_features
            .allowed_usages
            .contains(TextureUsages::RENDER_ATTACHMENT)
        {
            return Err(PipelineValidationError::ColorState {
                target: target_index,
                error: ColorStateError::FormatNotRenderable(target.format),
            });
        }

        // 4. Blending requires BLENDABLE.
        if target.blend.is_some()
            && !format_features
                .flags
                .contains(TextureFormatFeatureFlags::BLENDABLE)
        {
            return Err(PipelineValidationError::ColorState {
                target: target_index,
                error: ColorStateError::FormatNotBlendable(target.format),
            });
        }

        // 5. The format must have a color aspect.
        if !target.format.has_color_aspect() {
            return Err(PipelineValidationError::ColorState {
                target: target_index,
                error: ColorStateError::FormatNotColor(target.format),
            });
        }

        // 6. Sample count support (only checked when count > 1, like upstream).
        if sample_count > 1 && !format_features.flags.sample_count_supported(sample_count) {
            return Err(PipelineValidationError::ColorState {
                target: target_index,
                error: ColorStateError::InvalidSampleCount {
                    count: sample_count,
                    format: target.format,
                    supported: format_features.flags.supported_sample_counts(),
                },
            });
        }

        // 7. Blend factors and operations.
        if let Some(blend) = target.blend {
            match validate_blend_factors(blend, target_index, ctx) {
                Ok(used_dual) => {
                    if used_dual {
                        dual_source_blending = true;
                    }
                }
                Err(error) => return Err(error),
            }
        }

        index += 1;
    }

    if dual_source_blending && color_targets.len() > 1 {
        return Err(
            PipelineValidationError::DualSourceBlendingWithMultipleColorTargets {
                count: color_targets.len(),
            },
        );
    }

    let mut formats: Vec<TextureFormat> = Vec::new();
    let mut index = 0;
    while index < color_targets.len() {
        match &color_targets[index] {
            Some(target) => formats.push(target.format),
            None => {}
        }
        index += 1;
    }
    match validate_color_attachment_bytes_per_sample(
        &formats,
        ctx.limits.max_color_attachment_bytes_per_sample,
    ) {
        Ok(()) => Ok(()),
        Err(error) => Err(PipelineValidationError::ColorAttachment(error)),
    }
}

/// Validate the complete color-target slice.
///
/// Runs, in upstream relative order:
///
/// 1. [`check_color_attachment_count`] against
///    `limits.max_color_attachments` (all slots, including `None`);
/// 2. [`validate_independent_blend`];
/// 3. [`validate_color_target_states`] (per-target state, dual-source target
///    count, bytes per sample).
///
/// [`validate_render_pipeline_state`] performs the same checks but inserts
/// primitive validation between steps 2 and 3, exactly as upstream does; use
/// it when validating a full pipeline state. This wrapper is the standalone
/// color-target entry point.
///
/// Shader-output compatibility ([`check_color_attachment_compatibility`]) is
/// a later upfront stage and is not run here; call it per target when a
/// fragment output type is available.
pub fn validate_color_targets(
    color_targets: &[Option<ColorTargetState>],
    sample_count: u32,
    ctx: &PipelineValidationContext,
) -> Result<(), PipelineValidationError> {
    match check_color_attachment_count(
        color_targets.len(),
        ctx.limits.max_color_attachments,
    ) {
        Ok(()) => {}
        Err(error) => return Err(PipelineValidationError::ColorAttachment(error)),
    }
    validate_independent_blend(color_targets, ctx)?;
    validate_color_target_states(color_targets, sample_count, ctx)
}

/// Validate color target formats against `max_color_attachment_bytes_per_sample`.
///
/// Exact port of `validation::validate_color_attachment_bytes_per_sample`
/// (`wgpu-core/src/validation.rs` lines 2282-2308), implementing the WebGPU
/// "calculating color attachment bytes per sample" algorithm:
///
/// ```text
/// total = 0
/// for format in formats:
///     byte_cost = target_pixel_byte_cost(format)
///     alignment = target_component_alignment(format)
///     total = total.next_multiple_of(alignment)
///     total += byte_cost
/// if total > limit: TooManyBytesPerSample { total, limit }
/// ```
///
/// `formats` must be the `Some` color target formats in target order (`None`
/// slots are skipped by the caller). Upstream calls `.unwrap()` on both
/// helpers; this port returns
/// [`ColorAttachmentError::UnsupportedTargetFormat`] instead of panicking
/// when a format has no value (see the module docs). The total uses
/// saturating arithmetic as an overflow guard.
pub fn validate_color_attachment_bytes_per_sample(
    formats: &[TextureFormat],
    limit: u32,
) -> Result<(), ColorAttachmentError> {
    let mut total: u32 = 0;
    let mut index = 0;
    while index < formats.len() {
        let format = formats[index];
        let byte_cost = match target_pixel_byte_cost(format) {
            Some(cost) => cost,
            None => return Err(ColorAttachmentError::UnsupportedTargetFormat(format)),
        };
        let alignment = match target_component_alignment(format) {
            Some(alignment) => alignment,
            None => return Err(ColorAttachmentError::UnsupportedTargetFormat(format)),
        };
        let remainder = total % alignment;
        if remainder != 0 {
            total = total.saturating_add(alignment - remainder);
        }
        total = total.saturating_add(byte_cost);
        index += 1;
    }
    if total > limit {
        return Err(ColorAttachmentError::TooManyBytesPerSample { total, limit });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Depth/stencil state
// ---------------------------------------------------------------------------

/// Validate [`DepthStencilState`] after the color targets.
///
/// Exact port of the `if let Some(ds) = depth_stencil_state` block at
/// `create_render_pipeline_or_error_inner` lines 5059-5148, in upstream
/// order:
///
/// 1. `!format.is_depth_stencil_format()` ->
///    [`DepthStencilStateError::FormatNotDepthOrStencil`];
/// 2. `describe_format_features(format)` (required features ->
///    top-level `MissingFeatures`, then the supplied table);
/// 3. missing `RENDER_ATTACHMENT` ->
///    [`DepthStencilStateError::FormatNotRenderable`];
/// 4. a format with a depth aspect requires `depth_write_enabled: Some(_)` ->
///    [`DepthStencilStateError::MissingDepthWriteEnabled`], then requires
///    `depth_compare: Some(_)` when `depth_write_enabled == true` or either
///    stencil face's `depth_fail_op != Keep` ->
///    [`DepthStencilStateError::MissingDepthCompare`]; a format without a
///    depth aspect but with depth enabled (`is_depth_enabled`) ->
///    [`DepthStencilStateError::FormatNotDepth`];
/// 5. enabled stencil on a format without a stencil aspect ->
///    [`DepthStencilStateError::FormatNotStencil`];
/// 6. `sample_count > 1` without format-flag support ->
///    [`DepthStencilStateError::InvalidSampleCount`];
/// 7. after that block (not wrapped in `DepthStencilState`):
///    `bias.clamp != 0.0` requires [`PipelineCapability::DepthBiasClamp`] ->
///    `MissingCapability(DepthBiasClamp)`;
/// 8. enabled bias (`constant != 0 || slope_scale != 0`) or
///    `bias.clamp != 0.0` with a non-triangle `topology` ->
///    [`DepthStencilStateError::DepthBiasWithIncompatibleTopology`].
///
/// `topology` is `primitive.topology`; `sample_count` is
/// `multisample.count`.
pub fn validate_depth_stencil_state(
    state: &DepthStencilState,
    sample_count: u32,
    topology: PrimitiveTopology,
    ctx: &PipelineValidationContext,
) -> Result<(), PipelineValidationError> {
    if !state.format.is_depth_stencil_format() {
        return Err(PipelineValidationError::DepthStencilState(
            DepthStencilStateError::FormatNotDepthOrStencil(state.format),
        ));
    }

    let format_features = match ctx.describe_format_features(state.format) {
        Ok(features) => features,
        Err(missing) => return Err(PipelineValidationError::MissingFeatures(missing)),
    };

    if !format_features
        .allowed_usages
        .contains(TextureUsages::RENDER_ATTACHMENT)
    {
        return Err(PipelineValidationError::DepthStencilState(
            DepthStencilStateError::FormatNotRenderable(state.format),
        ));
    }

    let has_depth_aspect = state.format.has_depth_aspect();
    let has_stencil_aspect = state.format.has_stencil_aspect();

    if has_depth_aspect {
        let depth_write_enabled = match state.depth_write_enabled {
            Some(value) => value,
            None => {
                return Err(PipelineValidationError::DepthStencilState(
                    DepthStencilStateError::MissingDepthWriteEnabled(state.format),
                ));
            }
        };
        let depth_compare_required = depth_write_enabled
            || state.stencil.front.depth_fail_op != StencilOperation::Keep
            || state.stencil.back.depth_fail_op != StencilOperation::Keep;
        if depth_compare_required && state.depth_compare.is_none() {
            return Err(PipelineValidationError::DepthStencilState(
                DepthStencilStateError::MissingDepthCompare(state.format),
            ));
        }
    } else if state.is_depth_enabled() {
        return Err(PipelineValidationError::DepthStencilState(
            DepthStencilStateError::FormatNotDepth(state.format),
        ));
    }

    if state.stencil.is_enabled() && !has_stencil_aspect {
        return Err(PipelineValidationError::DepthStencilState(
            DepthStencilStateError::FormatNotStencil(state.format),
        ));
    }

    if sample_count > 1 && !format_features.flags.sample_count_supported(sample_count) {
        return Err(PipelineValidationError::DepthStencilState(
            DepthStencilStateError::InvalidSampleCount {
                count: sample_count,
                format: state.format,
                supported: format_features.flags.supported_sample_counts(),
            },
        ));
    }

    if state.bias.clamp != 0.0 && !ctx.capabilities.allows(PipelineCapability::DepthBiasClamp) {
        return Err(PipelineValidationError::MissingCapability(
            PipelineCapability::DepthBiasClamp,
        ));
    }

    if (state.bias.is_enabled() || state.bias.clamp != 0.0) && !topology.is_triangles() {
        return Err(PipelineValidationError::DepthStencilState(
            DepthStencilStateError::DepthBiasWithIncompatibleTopology(topology),
        ));
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Orchestrator
// ---------------------------------------------------------------------------

/// The subset of a render-pipeline descriptor validated by this module.
///
/// Mirrors the `primitive`, `multisample`, `fragment.targets` and
/// `depth_stencil` fields of upstream `RenderPipelineDescriptor`:
/// `color_targets` is the `fragment.targets` slice (pass an empty vector when
/// there is no fragment stage). Vertex state is validated by
/// [`crate::vertex`]; shader modules, pipeline layout, multiview and cache are
/// outside this slice.
#[derive(Clone, Debug)]
pub struct RenderPipelineStateDescriptor {
    /// Primitive assembly/rasterization state.
    pub primitive: PrimitiveState,
    /// Multisampling state.
    pub multisample: MultisampleState,
    /// Fragment color targets; `None` slots are unused target locations.
    pub color_targets: Vec<Option<ColorTargetState>>,
    /// Optional depth/stencil state.
    pub depth_stencil: Option<DepthStencilState>,
}

/// Validate the fixed-function state of a render pipeline.
///
/// Runs every check ported by this module in the exact order of
/// `create_render_pipeline_or_error_inner` (see the module documentation and
/// the numbered list there). In particular:
///
/// * the color attachment count (including `None` slots) is checked first;
/// * independent blending is checked before primitive state;
/// * primitive state is checked before individual color target state;
/// * per-target color checks, the dual-source target count and the
///   bytes-per-sample limit precede depth/stencil state;
/// * `NoTargetSpecified` precedes the pipeline-wide sample count check.
///
/// Omitted upstream stages (vertex buffers, shader compilation/interface,
/// pipeline layout, multiview, HAL) are not validated; see the module docs.
pub fn validate_render_pipeline_state(
    desc: &RenderPipelineStateDescriptor,
    ctx: &PipelineValidationContext,
) -> Result<(), PipelineValidationError> {
    // 1. Color target count, before every other state check.
    match check_color_attachment_count(
        desc.color_targets.len(),
        ctx.limits.max_color_attachments,
    ) {
        Ok(()) => {}
        Err(error) => return Err(PipelineValidationError::ColorAttachment(error)),
    }

    // 2. Independent blend, before primitive state.
    validate_independent_blend(&desc.color_targets, ctx)?;

    // 3. Primitive state.
    validate_primitive_state(&desc.primitive, ctx)?;

    // 4-7. Color target state, dual-source target count, bytes per sample.
    validate_color_target_states(
        &desc.color_targets,
        desc.multisample.count,
        ctx,
    )?;

    // 8. Depth/stencil state.
    if let Some(depth_stencil) = &desc.depth_stencil {
        validate_depth_stencil_state(
            depth_stencil,
            desc.multisample.count,
            desc.primitive.topology,
            ctx,
        )?;
    }

    // 9. At least one target must be specified.
    let mut target_specified = desc.depth_stencil.is_some();
    let mut index = 0;
    while index < desc.color_targets.len() {
        if desc.color_targets[index].is_some() {
            target_specified = true;
        }
        index += 1;
    }
    if !target_specified {
        return Err(PipelineValidationError::NoTargetSpecified);
    }

    // 10. Pipeline-wide sample count validity, last.
    validate_multisample_state(&desc.multisample)
}
