//! Texture view creation validation (phase 1, batch 2).
//!
//! This module ports the host-independent validation part of
//! `wgpu_core::resource::Texture::create_view_inner` (pinned wgpu commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`) together with the view-side
//! value types from `wgpu-types`:
//!
//! * [`ComponentSwizzle`], [`TextureComponentSwizzle`]
//!   (`wgpu-types/src/texture.rs` ~464-530);
//! * [`ImageSubresourceRange`] (~1109-1220), including `is_full_resource`;
//! * [`TextureViewDescriptor`] (label and `view_formats` omitted, like
//!   [`crate::texture::TextureDescriptor`]);
//! * [`FormatAspects`], the port's counterpart of `wgpu_hal::FormatAspects`,
//!   which upstream view validation uses for aspect validity and for the
//!   renderability aspect check;
//! * [`CreateTextureViewError`], [`TextureViewNotRenderableReason`] and the
//!   resolved [`TextureViewInfo`].
//!
//! # Ordered checks
//!
//! [`validate_texture_view`] runs the same checks in the same order as
//! upstream, so the first failing check determines the error:
//!
//! 1. non-identity `swizzle` requires `Features::TEXTURE_COMPONENT_SWIZZLE`;
//! 2. resolve descriptor defaults: format (via `aspect_specific_format`),
//!    dimension (`default_view_dimension`), mip level count and array layer
//!    count (see [`resolve_texture_view_defaults`]);
//! 3. resolve usage: empty/absent defaults to the texture's full usage; an
//!    explicit non-empty usage must be a subset of it; a transient texture's
//!    view usage must equal the texture usage exactly;
//! 4. the resolved format's required features, then the format's allowed
//!    usages: `RENDER_ATTACHMENT` -> `TextureViewFormatNotRenderable`,
//!    `STORAGE_BINDING` -> `TextureViewFormatNotStorage`;
//! 5. aspect validity (`FormatAspects::new(texture.format, aspect)` empty);
//! 6. `TextureAspect::All` on a multi-planar **resolved** format;
//! 7. view format membership: for `All`, a changed format must be listed in
//!    `texture_view_formats`; for a sub-aspect, the format must equal the
//!    aspect-specific format;
//! 8. a multisampled texture may only be viewed as `D2`, or as `D2Array` when
//!    `Features::MULTISAMPLE_ARRAY` is enabled;
//! 9. view dimension compatibility with the texture dimension;
//! 10. layer counts: `D1`/`D2`/`D3` require 1, `Cube` requires 6,
//!     `CubeArray` requires a multiple of 6;
//! 11. `Cube`/`CubeArray` require `width == height` (of the base texture, not
//!     of the selected mip);
//! 12. mip level count: zero, then range end beyond the texture's mip count;
//! 13. array layer count: zero, then range end beyond the texture's layer
//!     count;
//! 14. the render extent result, with [`TextureViewNotRenderableReason`] in
//!     upstream order: usage, dimension, mip level count, array layer count,
//!     aspects, swizzle.
//!
//! # Context and format-feature assumptions
//!
//! Like [`crate::texture`], this module performs no adapter query. The
//! caller supplies a [`TextureViewValidationContext`] whose `format_features`
//! must be the resolved features of the **resolved view format** (use
//! [`resolve_texture_view_defaults`] first to compute it), not necessarily of
//! `texture.format`. `allowed_usages` is read for the renderable/storage
//! checks; `flags` is not consulted because upstream `create_view_inner` only
//! reads `format_features.allowed_usages`. Format-feature *resolution*
//! (adapter table plus `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` / downlevel
//! WebGPU baseline logic in upstream `Device::describe_format_features`) is
//! the caller's responsibility.
//!
//! Two steps that upstream gets from `describe_format_features` are still
//! checked here from the supplied `features`: the resolved format's
//! `required_features()` (upstream's `require_features` inside
//! `describe_format_features`) and its `allowed_usages`. A caller that has
//! already validated the texture descriptor can assume the texture format,
//! the aspect-specific formats and every entry of `view_formats` satisfy
//! their required features; formats such as `NV12`, `P010`,
//! `Depth32FloatStencil8`, the 16-bit normalized formats and compressed
//! formats still need their feature bits in the context for the
//! resolved-format check to pass, exactly as the upstream device would.
//!
//! Downlevel flags are not consulted: `create_view_inner` has no downlevel
//! checks. (`VIEW_FORMATS` and `CUBE_ARRAY_TEXTURES` are enforced when the
//! texture descriptor is validated, not when the view is created.)
//!
//! # Deviations from upstream
//!
//! * `Device`, `DestroyedResource` and `InvalidResource` error variants are
//!   omitted: this port validates descriptors, not resource lifetimes.
//!   `MissingFeatures` carries the [`Features`] bits missing (as in
//!   [`crate::buffer`]) rather than upstream's single-feature newtype.
//! * The label is omitted and `view_formats` is a separate argument because
//!   [`crate::texture::TextureDescriptor`] has no `view_formats` field.
//! * The HAL usage-mask filtering at the end of `create_view_inner`
//!   (`map_texture_usage` plus copy/dimension/mip masks) is a HAL-desc detail
//!   with no validation error attached; it is omitted. [`TextureViewInfo`]
//!   returns the resolved logical usages.
//! * The view selector uses plain scalar fields
//!   ([`TextureViewSelector`]) instead of upstream's `Range<u32>` pair.
//! * `TextureComponentSwizzle::is_identity` is a port helper for upstream's
//!   `swizzle != TextureComponentSwizzle::default()`.
//! * `compute_render_extent` is total. Upstream panics only for states that
//!   cannot arise from a valid view of a valid texture; one source-faithful
//!   oddity is documented at the private `compute_render_extent` helper.
//! * `#![forbid(unsafe_code)]` is crate-wide; the source uses no closures.

use crate::extent::{Extent3d, TextureDimension, TextureViewDimension};
use crate::flags::{Features, TextureUsages};
use crate::format::{TextureAspect, TextureFormat, TextureFormatFeatures};
use crate::origin::plane_size;
use crate::texture::TextureDescriptor;
use crate::units::is_multiple_of;

// ---------------------------------------------------------------------------
// Swizzle
// ---------------------------------------------------------------------------

/// Specifies the component swizzle for one channel.
///
/// Mirrors `wgpu_types::ComponentSwizzle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComponentSwizzle {
    /// Force the value to 0.
    Zero,
    /// Force the value to 1.
    One,
    /// Take the value from the red channel of the texture.
    R,
    /// Take the value from the green channel of the texture.
    G,
    /// Take the value from the blue channel of the texture.
    B,
    /// Take the value from the alpha channel of the texture.
    A,
}

/// Specifies the texture component swizzle for each channel.
///
/// Mirrors `wgpu_types::TextureComponentSwizzle`. [`Default`] is the identity
/// swizzle (`R`, `G`, `B`, `A`), matching upstream's hand-written `Default`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureComponentSwizzle {
    /// Replacement for the red channel.
    pub r: ComponentSwizzle,
    /// Replacement for the green channel.
    pub g: ComponentSwizzle,
    /// Replacement for the blue channel.
    pub b: ComponentSwizzle,
    /// Replacement for the alpha channel.
    pub a: ComponentSwizzle,
}

impl Default for TextureComponentSwizzle {
    fn default() -> Self {
        Self {
            r: ComponentSwizzle::R,
            g: ComponentSwizzle::G,
            b: ComponentSwizzle::B,
            a: ComponentSwizzle::A,
        }
    }
}

impl TextureComponentSwizzle {
    /// The identity swizzle (`R`, `G`, `B`, `A`).
    pub fn identity() -> Self {
        Self::default()
    }

    /// Returns `true` when this is the identity swizzle.
    ///
    /// This is the port's counterpart of upstream's
    /// `swizzle != TextureComponentSwizzle::default()`.
    pub fn is_identity(self) -> bool {
        self.r == ComponentSwizzle::R
            && self.g == ComponentSwizzle::G
            && self.b == ComponentSwizzle::B
            && self.a == ComponentSwizzle::A
    }

    fn select(self, component: ComponentSwizzle) -> ComponentSwizzle {
        match component {
            ComponentSwizzle::Zero => ComponentSwizzle::Zero,
            ComponentSwizzle::One => ComponentSwizzle::One,
            ComponentSwizzle::R => self.r,
            ComponentSwizzle::G => self.g,
            ComponentSwizzle::B => self.b,
            ComponentSwizzle::A => self.a,
        }
    }

    /// Returns a swizzle equivalent to applying `self` first and then `other`.
    ///
    /// Mirrors upstream's `TextureComponentSwizzle::compose` (the order of
    /// WGSL swizzles such as `value.rgba.rgba`).
    pub fn compose(self, other: Self) -> Self {
        Self {
            r: self.select(other.r),
            g: self.select(other.g),
            b: self.select(other.b),
            a: self.select(other.a),
        }
    }
}

// ---------------------------------------------------------------------------
// Image subresource range
// ---------------------------------------------------------------------------

/// Subresource range within an image, used by [`TextureViewDescriptor`].
///
/// Mirrors `wgpu_types::ImageSubresourceRange`. `#[derive(Default)]` produces
/// the upstream default: `aspect: TextureAspect::All`, all base offsets zero
/// and both counts `None` (meaning "the rest of the resource").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ImageSubresourceRange {
    /// Aspect of the texture. Color textures must use [`TextureAspect::All`].
    pub aspect: TextureAspect,
    /// Base mip level.
    pub base_mip_level: u32,
    /// Mip level count. `None` means all remaining levels from
    /// `base_mip_level`; `Some(0)` is invalid.
    pub mip_level_count: Option<u32>,
    /// Base array layer.
    pub base_array_layer: u32,
    /// Array layer count. `None` means all remaining layers from
    /// `base_array_layer`; `Some(0)` is invalid.
    pub array_layer_count: Option<u32>,
}

impl ImageSubresourceRange {
    /// Returns `true` when this range covers the full resource.
    ///
    /// Mirrors `wgpu_types::ImageSubresourceRange::is_full_resource`.
    /// Note that a `None` count means the full resource count here (upstream's
    /// helper treats `None` as `mip_levels`/`array_layers`), which is not the
    /// same as `mip_levels - base_mip_level` when the base is non-zero.
    pub fn is_full_resource(
        &self,
        format: TextureFormat,
        mip_levels: u32,
        array_layers: u32,
    ) -> bool {
        let mip_level_count = match self.mip_level_count {
            Some(count) => count,
            None => mip_levels,
        };
        let array_layer_count = match self.array_layer_count {
            Some(count) => count,
            None => array_layers,
        };
        let aspect_eq = match format.aspect_specific_format(self.aspect) {
            Some(aspect_format) => aspect_format == format,
            None => false,
        };
        aspect_eq
            && self.base_mip_level == 0
            && mip_level_count == mip_levels
            && self.base_array_layer == 0
            && array_layer_count == array_layers
    }
}

// ---------------------------------------------------------------------------
// Texture view descriptor
// ---------------------------------------------------------------------------

/// A texture view descriptor without a label.
///
/// Field-for-field the same as upstream's
/// `wgpu_types::TextureViewDescriptor` minus `label`: `view_formats` is not
/// part of a view descriptor upstream either, it lives on the texture and is
/// passed separately to [`validate_texture_view`].
///
/// [`Default`] is the upstream default: every option `None`, the default
/// [`ImageSubresourceRange`] and the identity swizzle.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TextureViewDescriptor {
    /// Format of the view, or `None` for the aspect-specific format of the
    /// texture (falling back to the texture's own format).
    pub format: Option<TextureFormat>,
    /// Dimension of the view, or `None` for the texture's default view
    /// dimension.
    pub dimension: Option<TextureViewDimension>,
    /// Allowed usages for the view. `None` (or an empty set) means the
    /// texture's full usage; otherwise it must be a subset of it.
    pub usage: Option<TextureUsages>,
    /// Range of the texture that is accessible through this view.
    pub range: ImageSubresourceRange,
    /// Component swizzle of the view.
    pub swizzle: TextureComponentSwizzle,
}

// ---------------------------------------------------------------------------
// Format aspects
// ---------------------------------------------------------------------------

/// The set of aspects selected by a texture format and aspect.
///
/// Mirrors `wgpu_hal::FormatAspects` (its `u8` layout and `COLOR`/`DEPTH`/
/// `STENCIL`/`PLANE_0`/`PLANE_1`/`PLANE_2` bits), which upstream
/// `create_view_inner` uses for the `InvalidAspect` check and for the
/// renderability aspect check. It is defined here rather than imported because
/// this port does not depend on `wgpu-hal`. Bit positions are local to the
/// port; use the named constants.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FormatAspects(pub u8);

impl FormatAspects {
    /// Color aspect.
    pub const COLOR: Self = Self(1 << 0);
    /// Depth aspect.
    pub const DEPTH: Self = Self(1 << 1);
    /// Stencil aspect.
    pub const STENCIL: Self = Self(1 << 2);
    /// Plane 0 of a multi-planar format.
    pub const PLANE_0: Self = Self(1 << 3);
    /// Plane 1 of a multi-planar format.
    pub const PLANE_1: Self = Self(1 << 4);
    /// Plane 2 of a multi-planar format.
    pub const PLANE_2: Self = Self(1 << 5);
    /// Depth and stencil aspects.
    pub const DEPTH_STENCIL: Self = Self(Self::DEPTH.0 | Self::STENCIL.0);
    /// All known aspect bits.
    pub const ALL: Self = Self(
        Self::COLOR.0
            | Self::DEPTH.0
            | Self::STENCIL.0
            | Self::PLANE_0.0
            | Self::PLANE_1.0
            | Self::PLANE_2.0,
    );

    /// The empty aspect set.
    pub fn empty() -> Self {
        Self(0)
    }

    /// All known aspect bits.
    pub fn all() -> Self {
        Self::ALL
    }

    /// The raw bit representation.
    pub fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` when no aspect is set.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` when every bit of `other` is set in `self`.
    pub fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` when at least one bit of `other` is set in `self`.
    pub fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Set union.
    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` when exactly one bit is set.
    pub fn is_one(self) -> bool {
        self.0 != 0 && (self.0 & (self.0 - 1)) == 0
    }

    /// All aspects contained in `format`.
    ///
    /// Mirrors `impl From<TextureFormat> for FormatAspects` in
    /// `wgpu-hal/src/lib.rs`.
    pub fn from_format(format: TextureFormat) -> Self {
        match format {
            TextureFormat::Stencil8 => Self::STENCIL,
            TextureFormat::Depth16Unorm
            | TextureFormat::Depth32Float
            | TextureFormat::Depth24Plus => Self::DEPTH,
            TextureFormat::Depth32FloatStencil8 | TextureFormat::Depth24PlusStencil8 => {
                Self::DEPTH_STENCIL
            }
            TextureFormat::NV12 | TextureFormat::P010 => Self::PLANE_0.union(Self::PLANE_1),
            _ => Self::COLOR,
        }
    }

    /// Computes the aspect mask of `format` selected by `aspect`.
    ///
    /// Mirrors `FormatAspects::new`: an empty result means `aspect` is not a
    /// valid aspect of `format`; [`TextureAspect::All`] yields every aspect
    /// of `format`.
    pub fn new(format: TextureFormat, aspect: TextureAspect) -> Self {
        let aspect_mask = match aspect {
            TextureAspect::All => Self::ALL,
            TextureAspect::DepthOnly => Self::DEPTH,
            TextureAspect::StencilOnly => Self::STENCIL,
            TextureAspect::Plane0 => Self::PLANE_0,
            TextureAspect::Plane1 => Self::PLANE_1,
            TextureAspect::Plane2 => Self::PLANE_2,
        };
        Self::from_format(format).intersection(aspect_mask)
    }

    /// Set intersection.
    pub fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

// ---------------------------------------------------------------------------
// Context and resolved defaults
// ---------------------------------------------------------------------------

/// Device capabilities consulted by [`validate_texture_view`].
///
/// `format_features` must describe the **resolved view format**, i.e. the
/// `format` field returned by [`resolve_texture_view_defaults`], which is not
/// necessarily `texture.format`. Resolve the defaults first, look up the
/// format features for that format, then validate:
///
/// ```ignore
/// let defaults = resolve_texture_view_defaults(&texture, &view);
/// let ctx = TextureViewValidationContext {
///     features: device_features,
///     format_features: adapter_format_features(defaults.format),
/// };
/// let info = validate_texture_view(&texture, &view, &view_formats, &ctx)?;
/// ```
///
/// `features` is the device's enabled feature set. It is consulted for
/// `TEXTURE_COMPONENT_SWIZZLE`, the resolved format's required features,
/// `MULTISAMPLE_ARRAY` and `MULTIVIEW`. Downlevel flags are not part of this
/// context: upstream `create_view_inner` does not consult any.
///
/// `format_features.allowed_usages` drives the renderable/storage checks;
/// `format_features.flags` is not read by view validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureViewValidationContext {
    /// Enabled device features.
    pub features: Features,
    /// Resolved adapter features for the resolved view format.
    pub format_features: TextureFormatFeatures,
}

/// Descriptor defaults resolved before any validation error is reported.
///
/// Mirrors the "resolve TextureViewDescriptor defaults" block of
/// `create_view_inner`. These are the values that do not depend on the
/// device, so a caller can compute them before building a
/// [`TextureViewValidationContext`] (whose `format_features` must match
/// [`Self::format`]).
///
/// Usage defaults are resolved inside [`validate_texture_view`] because
/// resolving them can fail (`InvalidTextureViewUsage`,
/// `InvalidTransientTextureViewUsage`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedTextureViewDefaults {
    /// Resolved view format.
    pub format: TextureFormat,
    /// Resolved view dimension.
    pub dimension: TextureViewDimension,
    /// Resolved mip level count (before the zero/range checks).
    pub mip_level_count: u32,
    /// Resolved array layer count (before the zero/range checks).
    pub array_layer_count: u32,
}

/// Resolve the non-failing descriptor defaults of a texture view.
///
/// This is the port of the defaults block at the start of upstream
/// `create_view_inner`:
///
/// * format: `view.format`, else `texture.format.aspect_specific_format(aspect)`,
///   else `texture.format`;
/// * dimension: `view.dimension`, else `texture.default_view_dimension()`;
/// * mip count: `range.mip_level_count`, else `texture.mip_level_count -
///   base_mip_level` (saturating);
/// * array layer count: `range.array_layer_count`, else `1` for
///   `D1`/`D2`/`D3`, `6` for `Cube`, and `texture layer count -
///   base_array_layer` (saturating) for `D2Array`/`CubeArray`.
///
/// The values are *not* validated here: zero counts, out-of-range ends and
/// incompatible dimensions are reported by [`validate_texture_view`].
pub fn resolve_texture_view_defaults(
    texture: &TextureDescriptor,
    view: &TextureViewDescriptor,
) -> ResolvedTextureViewDefaults {
    let format = match view.format {
        Some(format) => format,
        None => match texture.format.aspect_specific_format(view.range.aspect) {
            Some(aspect_format) => aspect_format,
            None => texture.format,
        },
    };

    let dimension = match view.dimension {
        Some(dimension) => dimension,
        None => texture.default_view_dimension(),
    };

    let mip_level_count = match view.range.mip_level_count {
        Some(count) => count,
        None => texture
            .mip_level_count
            .saturating_sub(view.range.base_mip_level),
    };

    let array_layer_count = match view.range.array_layer_count {
        Some(count) => count,
        None => match dimension {
            TextureViewDimension::D1
            | TextureViewDimension::D2
            | TextureViewDimension::D3 => 1,
            TextureViewDimension::Cube => 6,
            TextureViewDimension::D2Array | TextureViewDimension::CubeArray => texture
                .size
                .array_layer_count(texture.dimension)
                .saturating_sub(view.range.base_array_layer),
        },
    };

    ResolvedTextureViewDefaults {
        format,
        dimension,
        mip_level_count,
        array_layer_count,
    }
}

// ---------------------------------------------------------------------------
// Result types and errors
// ---------------------------------------------------------------------------

/// Why a successfully created texture view is not renderable.
///
/// Mirrors `wgpu_core::resource::TextureViewNotRenderableReason`. The payload
/// of `Aspects` is this port's [`FormatAspects`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureViewNotRenderableReason {
    /// The resolved view usage lacks `RENDER_ATTACHMENT`.
    Usage(TextureUsages),
    /// The view dimension is not `D2`, `D2Array` or `D3`.
    Dimension(TextureViewDimension),
    /// The view spans more than one mip level.
    MipLevelCount(u32),
    /// The view spans more than one array layer and `MULTIVIEW` is disabled.
    ArrayLayerCount(u32),
    /// The view's aspects are a proper subset of the texture's aspects (or
    /// are empty) on a non-multi-planar format.
    Aspects(FormatAspects),
    /// The view's swizzle is not the identity swizzle.
    Swizzle(TextureComponentSwizzle),
}

/// An error from [`validate_texture_view`].
///
/// Mirrors the validation-relevant subset of
/// `wgpu_core::resource::CreateTextureViewError`. Upstream's `Device`,
/// `DestroyedResource` and `InvalidResource` variants are omitted (this port
/// has no resource lifetimes); `MissingFeatures` carries the missing
/// [`Features`] bits rather than a single-feature newtype, as in
/// [`crate::buffer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CreateTextureViewError {
    /// The view dimension is incompatible with the texture dimension.
    InvalidTextureViewDimension {
        view: TextureViewDimension,
        texture: TextureDimension,
    },
    /// The resolved format cannot be used as a render attachment.
    TextureViewFormatNotRenderable(TextureFormat),
    /// The resolved format cannot be used as a storage binding.
    TextureViewFormatNotStorage(TextureFormat),
    /// An explicit view usage is not a subset of the texture usage.
    InvalidTextureViewUsage {
        view: TextureUsages,
        texture: TextureUsages,
    },
    /// A multisampled texture is viewed as a dimension other than `D2`
    /// (or `D2Array` with `MULTISAMPLE_ARRAY`).
    InvalidMultisampledTextureViewDimension(TextureViewDimension),
    /// A `Cube` view has an array layer count other than 6.
    InvalidCubemapTextureDepth { depth: u32 },
    /// A `CubeArray` view has an array layer count that is not a multiple
    /// of 6.
    InvalidCubemapArrayTextureDepth { depth: u32 },
    /// A `Cube`/`CubeArray` view has non-square texture width and height.
    InvalidCubeTextureViewSize,
    /// The resolved mip level count is zero.
    ZeroMipLevelCount,
    /// The resolved array layer count is zero.
    ZeroArrayLayerCount,
    /// The mip range extends past the texture's mip count.
    TooManyMipLevels {
        base_mip_level: u32,
        mip_level_count: u32,
        total: u32,
    },
    /// The array layer range extends past the texture's layer count.
    TooManyArrayLayers {
        base_array_layer: u32,
        array_layer_count: u32,
        total: u32,
    },
    /// A `D1`/`D2`/`D3` view has an array layer count other than 1.
    InvalidArrayLayerCount {
        requested: u32,
        dim: TextureViewDimension,
    },
    /// The requested aspect is not a valid aspect of the texture format.
    InvalidAspect {
        texture_format: TextureFormat,
        requested_aspect: TextureAspect,
    },
    /// A changed view format for `TextureAspect::All` is not listed in the
    /// texture's view formats.
    FormatReinterpretation {
        texture: TextureFormat,
        view: TextureFormat,
    },
    /// A transient texture's view must have exactly the texture's usage.
    InvalidTransientTextureViewUsage {
        texture: TextureUsages,
        view: TextureUsages,
    },
    /// Required device features are missing.
    ///
    /// This is `TEXTURE_COMPONENT_SWIZZLE` for a non-identity swizzle, or
    /// the missing bits of the resolved view format's `required_features()`
    /// (the `require_features` step inside upstream's
    /// `describe_format_features`).
    MissingFeatures(Features),
    /// A sub-aspect view requests a format other than the aspect's format.
    WrongAspectReinterpretation {
        texture: TextureFormat,
        aspect: TextureAspect,
        aspect_format: TextureFormat,
        requested_format: TextureFormat,
    },
    /// `TextureAspect::All` was requested for a multi-planar resolved format.
    MultiplanarFullTexture(TextureFormat),
}

/// The mip and array layer ranges selected by a validated view.
///
/// Mirrors `wgpu_hal::TextureSelector { mips: Range<u32>, layers: Range<u32> }`
/// as scalar start/end fields, since this port does not use `Range` in its
/// public data types. The ends are exclusive, as in upstream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureViewSelector {
    /// First selected mip level (`range.base_mip_level`).
    pub base_mip_level: u32,
    /// One past the last selected mip level.
    pub mip_level_end: u32,
    /// First selected array layer (`range.base_array_layer`).
    pub base_array_layer: u32,
    /// One past the last selected array layer.
    pub array_layer_end: u32,
}

/// The resolved result of a successful [`validate_texture_view`] call.
///
/// The fields mirror what upstream's `TextureView` stores for its HAL
/// descriptor, selector and render extent:
///
/// * `format` is the resolved view format (upstream
///   `HalTextureViewDescriptor::format`);
/// * `hal_format` is the format upstream passes to the HAL: the texture's
///   whole format when the resolved format is one component of a combined
///   depth-stencil texture, otherwise `format`;
/// * `range` is the resolved range with `Some(count)` for both counts;
/// * `render_extent` is `Err(reason)` when the view is not renderable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureViewInfo {
    /// The source texture's format.
    pub texture_format: TextureFormat,
    /// The resolved view format.
    pub format: TextureFormat,
    /// The format to hand to a HAL: the combined depth-stencil texture
    /// format when `format` is one of its components, else `format`.
    pub hal_format: TextureFormat,
    /// The resolved view dimension.
    pub dimension: TextureViewDimension,
    /// The resolved logical usages (before the HAL usage-mask filtering that
    /// this port omits).
    pub usage: TextureUsages,
    /// The resolved subresource range; both counts are `Some`.
    pub range: ImageSubresourceRange,
    /// The resolved aspects of the view.
    pub aspects: FormatAspects,
    /// The texture's sample count (upstream `TextureView::samples`).
    pub sample_count: u32,
    /// The resolved mip level count.
    pub mip_level_count: u32,
    /// The resolved array layer count.
    pub array_layer_count: u32,
    /// One past the last selected mip level.
    pub mip_level_end: u32,
    /// One past the last selected array layer.
    pub array_layer_end: u32,
    /// The selected mip and array layer ranges.
    pub selector: TextureViewSelector,
    /// The render extent, or why the view is not renderable.
    pub render_extent: Result<Extent3d, TextureViewNotRenderableReason>,
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

/// The texture dimension required by a view dimension.
///
/// Mirrors `TextureViewDimension::compatible_texture_dimension` upstream. It
/// is a free function here to keep all view-only code in this module; the
/// mapping is `D1 -> D1`; `D2`, `D2Array`, `Cube`, `CubeArray -> D2`;
/// `D3 -> D3`.
pub fn compatible_texture_dimension(view: TextureViewDimension) -> TextureDimension {
    match view {
        TextureViewDimension::D1 => TextureDimension::D1,
        TextureViewDimension::D2
        | TextureViewDimension::D2Array
        | TextureViewDimension::Cube
        | TextureViewDimension::CubeArray => TextureDimension::D2,
        TextureViewDimension::D3 => TextureDimension::D3,
    }
}

fn is_format_in(formats: &[TextureFormat], format: TextureFormat) -> bool {
    let mut i: usize = 0;
    while i < formats.len() {
        if formats[i] == format {
            return true;
        }
        i += 1;
    }
    false
}

/// Resolve view usage: default, subset and transient rules.
///
/// Mirrors the usage block of upstream `create_view_inner`. An absent or
/// empty usage means the texture's full usage. A non-empty explicit usage
/// must be a subset of the texture usage, and on a transient texture it must
/// equal the texture usage exactly.
pub fn resolve_texture_view_usage(
    texture_usage: TextureUsages,
    requested_usage: Option<TextureUsages>,
) -> Result<TextureUsages, CreateTextureViewError> {
    let usage = match requested_usage {
        Some(usage) => usage,
        None => TextureUsages::empty(),
    };
    if usage.is_empty() {
        return Ok(texture_usage);
    }
    if texture_usage.contains(usage) {
        if texture_usage.contains(TextureUsages::TRANSIENT_ATTACHMENT) && texture_usage != usage {
            return Err(CreateTextureViewError::InvalidTransientTextureViewUsage {
                texture: texture_usage,
                view: usage,
            });
        }
        Ok(usage)
    } else {
        Err(CreateTextureViewError::InvalidTextureViewUsage {
            view: usage,
            texture: texture_usage,
        })
    }
}

/// Compute the render extent of a valid view.
///
/// Mirrors upstream `TextureDescriptor::compute_render_extent`: the full
/// (subsampled, for multi-planar planes) logical extent of
/// `base_mip_level`, with `depth_or_array_layers` forced to 1 because a
/// render pass targets one slice/layer/plane.
///
/// Upstream panics if `plane_size` would panic. That can only happen for an
/// `All` aspect on a multi-planar texture, which upstream permits only when
/// the resolved view format is *not* multi-planar (and then only if that
/// format is listed in the texture's view formats). That state is
/// unreachable for a texture that passed `validate_texture_descriptor`,
/// because a non-sRGB-sibling view format is rejected there. For totality,
/// this port returns the un-subsampled mip extent for that case instead of
/// panicking.
fn compute_render_extent(
    texture: &TextureDescriptor,
    base_mip_level: u32,
    aspect: TextureAspect,
) -> Extent3d {
    let plane = aspect.to_plane();
    match plane_size(texture, base_mip_level, plane) {
        Some(size) => Extent3d {
            width: size.width,
            height: size.height,
            depth_or_array_layers: 1,
        },
        None => {
            // Total fallback for the unreachable aspect-All multi-planar
            // state described above. No division is performed, so this is
            // always defined.
            let size = texture
                .size
                .mip_level_size(base_mip_level, texture.dimension);
            Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            }
        }
    }
}

/// Compute the render-extent result in upstream reason order.
///
/// The reasons are checked in `create_view_inner` order: usage, dimension,
/// mip level count, array layer count, aspects, swizzle. Only when all pass
/// is the extent computed and returned in `Ok`.
fn compute_render_extent_result(
    texture: &TextureDescriptor,
    view: &TextureViewDescriptor,
    usage: TextureUsages,
    dimension: TextureViewDimension,
    mip_level_count: u32,
    array_layer_count: u32,
    aspects: FormatAspects,
    features: Features,
) -> Result<Extent3d, TextureViewNotRenderableReason> {
    if !usage.contains(TextureUsages::RENDER_ATTACHMENT) {
        return Err(TextureViewNotRenderableReason::Usage(usage));
    }

    let dimension_allowed = dimension == TextureViewDimension::D2
        || dimension == TextureViewDimension::D2Array
        || dimension == TextureViewDimension::D3;
    if !dimension_allowed {
        return Err(TextureViewNotRenderableReason::Dimension(dimension));
    }

    if mip_level_count != 1 {
        return Err(TextureViewNotRenderableReason::MipLevelCount(mip_level_count));
    }

    if array_layer_count != 1 && !features.contains(Features::MULTIVIEW) {
        return Err(TextureViewNotRenderableReason::ArrayLayerCount(
            array_layer_count,
        ));
    }

    if !texture.format.is_multi_planar_format()
        && aspects != FormatAspects::from_format(texture.format)
    {
        return Err(TextureViewNotRenderableReason::Aspects(aspects));
    }

    if !view.swizzle.is_identity() {
        return Err(TextureViewNotRenderableReason::Swizzle(view.swizzle));
    }

    Ok(compute_render_extent(
        texture,
        view.range.base_mip_level,
        view.range.aspect,
    ))
}

/// Validate a texture view and resolve its descriptor.
///
/// `texture` is the descriptor of the source texture; `view` is the view
/// descriptor; `texture_view_formats` is the list that would have been stored
/// in upstream `TextureDescriptor::view_formats` (the crate's
/// [`TextureDescriptor`] has no such field). `ctx` supplies device features
/// and the resolved format features **of the resolved view format**; see
/// [`TextureViewValidationContext`] and [`resolve_texture_view_defaults`].
///
/// The checks and their order are documented at the module level. On success
/// the returned [`TextureViewInfo`] carries every resolved value a consumer
/// needs, including the HAL format, resolved range, selector and render
/// extent result.
pub fn validate_texture_view(
    texture: &TextureDescriptor,
    view: &TextureViewDescriptor,
    texture_view_formats: &[TextureFormat],
    ctx: &TextureViewValidationContext,
) -> Result<TextureViewInfo, CreateTextureViewError> {
    // 1. Non-identity swizzle requires TEXTURE_COMPONENT_SWIZZLE. Upstream
    //    checks this before anything else, including defaults and usage.
    if !view.swizzle.is_identity() && !ctx.features.contains(Features::TEXTURE_COMPONENT_SWIZZLE)
    {
        return Err(CreateTextureViewError::MissingFeatures(
            Features::TEXTURE_COMPONENT_SWIZZLE,
        ));
    }

    // 2. Resolve descriptor defaults.
    let defaults = resolve_texture_view_defaults(texture, view);
    let resolved_format = defaults.format;
    let resolved_dimension = defaults.dimension;
    let resolved_mip_level_count = defaults.mip_level_count;
    let resolved_array_layer_count = defaults.array_layer_count;

    // 3. Resolve usage (default, subset, transient equality).
    let resolved_usage = resolve_texture_view_usage(texture.usage, view.usage)?;

    // 4. describe_format_features(resolved_format): required features first,
    //    then the renderable/storage checks on allowed usages.
    let missing_format_features = ctx.features.missing(resolved_format.required_features());
    if !missing_format_features.is_empty() {
        return Err(CreateTextureViewError::MissingFeatures(missing_format_features));
    }

    if resolved_usage.contains(TextureUsages::RENDER_ATTACHMENT)
        && !ctx
            .format_features
            .allowed_usages
            .contains(TextureUsages::RENDER_ATTACHMENT)
    {
        return Err(CreateTextureViewError::TextureViewFormatNotRenderable(
            resolved_format,
        ));
    }

    if resolved_usage.contains(TextureUsages::STORAGE_BINDING)
        && !ctx
            .format_features
            .allowed_usages
            .contains(TextureUsages::STORAGE_BINDING)
    {
        return Err(CreateTextureViewError::TextureViewFormatNotStorage(
            resolved_format,
        ));
    }

    // 5. Aspect validity against the source texture format.
    let aspects = FormatAspects::new(texture.format, view.range.aspect);
    if aspects.is_empty() {
        return Err(CreateTextureViewError::InvalidAspect {
            texture_format: texture.format,
            requested_aspect: view.range.aspect,
        });
    }

    // 6. TextureAspect::All is invalid on a multi-planar *resolved* format.
    if view.range.aspect == TextureAspect::All && resolved_format.is_multi_planar_format() {
        return Err(CreateTextureViewError::MultiplanarFullTexture(
            resolved_format,
        ));
    }

    // 7. View format membership / aspect-specific format equality.
    if view.range.aspect == TextureAspect::All {
        if resolved_format != texture.format && !is_format_in(texture_view_formats, resolved_format)
        {
            return Err(CreateTextureViewError::FormatReinterpretation {
                texture: texture.format,
                view: resolved_format,
            });
        }
    } else {
        match texture.format.aspect_specific_format(view.range.aspect) {
            Some(aspect_format) => {
                if aspect_format != resolved_format {
                    return Err(CreateTextureViewError::WrongAspectReinterpretation {
                        texture: texture.format,
                        aspect: view.range.aspect,
                        aspect_format,
                        requested_format: resolved_format,
                    });
                }
            }
            None => {
                // Unreachable: the aspect validity check above already
                // rejected every aspect this format does not support. Keep
                // the branch total rather than panicking.
            }
        }
    }

    // 8. Multisampled textures: only D2, or D2Array with MULTISAMPLE_ARRAY.
    if texture.sample_count > 1 && resolved_dimension != TextureViewDimension::D2 {
        let multisample_array_exception = resolved_dimension == TextureViewDimension::D2Array
            && ctx.features.contains(Features::MULTISAMPLE_ARRAY);
        if !multisample_array_exception {
            return Err(
                CreateTextureViewError::InvalidMultisampledTextureViewDimension(resolved_dimension),
            );
        }
    }

    // 9. View dimension must be compatible with the texture dimension.
    if texture.dimension != compatible_texture_dimension(resolved_dimension) {
        return Err(CreateTextureViewError::InvalidTextureViewDimension {
            view: resolved_dimension,
            texture: texture.dimension,
        });
    }

    // 10. Layer counts per view dimension.
    match resolved_dimension {
        TextureViewDimension::D1
        | TextureViewDimension::D2
        | TextureViewDimension::D3 => {
            if resolved_array_layer_count != 1 {
                return Err(CreateTextureViewError::InvalidArrayLayerCount {
                    requested: resolved_array_layer_count,
                    dim: resolved_dimension,
                });
            }
        }
        TextureViewDimension::Cube => {
            if resolved_array_layer_count != 6 {
                return Err(CreateTextureViewError::InvalidCubemapTextureDepth {
                    depth: resolved_array_layer_count,
                });
            }
        }
        TextureViewDimension::CubeArray => {
            if !is_multiple_of(resolved_array_layer_count as u64, 6) {
                return Err(CreateTextureViewError::InvalidCubemapArrayTextureDepth {
                    depth: resolved_array_layer_count,
                });
            }
        }
        TextureViewDimension::D2Array => {}
    }

    // 11. Cube / CubeArray views require square base-texture width and height.
    if resolved_dimension == TextureViewDimension::Cube
        || resolved_dimension == TextureViewDimension::CubeArray
    {
        if texture.size.width != texture.size.height {
            return Err(CreateTextureViewError::InvalidCubeTextureViewSize);
        }
    }

    // 12. Mip level count: zero, then range end.
    if resolved_mip_level_count == 0 {
        return Err(CreateTextureViewError::ZeroMipLevelCount);
    }
    let mip_level_end = view
        .range
        .base_mip_level
        .saturating_add(resolved_mip_level_count);
    let mip_total = texture.mip_level_count;
    if mip_level_end > mip_total {
        return Err(CreateTextureViewError::TooManyMipLevels {
            base_mip_level: view.range.base_mip_level,
            mip_level_count: resolved_mip_level_count,
            total: mip_total,
        });
    }

    // 13. Array layer count: zero, then range end.
    if resolved_array_layer_count == 0 {
        return Err(CreateTextureViewError::ZeroArrayLayerCount);
    }
    let array_layer_end = view
        .range
        .base_array_layer
        .saturating_add(resolved_array_layer_count);
    let array_total = texture.size.array_layer_count(texture.dimension);
    if array_layer_end > array_total {
        return Err(CreateTextureViewError::TooManyArrayLayers {
            base_array_layer: view.range.base_array_layer,
            array_layer_count: resolved_array_layer_count,
            total: array_total,
        });
    }

    // 14. Render extent / not-renderable reason.
    let render_extent = compute_render_extent_result(
        texture,
        view,
        resolved_usage,
        resolved_dimension,
        resolved_mip_level_count,
        resolved_array_layer_count,
        aspects,
        ctx.features,
    );

    // 15. Assemble the resolved description. Upstream uses the combined
    //     depth-stencil texture format for the HAL view.
    let hal_format = if resolved_format.is_depth_stencil_component(texture.format) {
        texture.format
    } else {
        resolved_format
    };

    let resolved_range = ImageSubresourceRange {
        aspect: view.range.aspect,
        base_mip_level: view.range.base_mip_level,
        mip_level_count: Some(resolved_mip_level_count),
        base_array_layer: view.range.base_array_layer,
        array_layer_count: Some(resolved_array_layer_count),
    };

    let selector = TextureViewSelector {
        base_mip_level: view.range.base_mip_level,
        mip_level_end,
        base_array_layer: view.range.base_array_layer,
        array_layer_end,
    };

    Ok(TextureViewInfo {
        texture_format: texture.format,
        format: resolved_format,
        hal_format,
        dimension: resolved_dimension,
        usage: resolved_usage,
        range: resolved_range,
        aspects,
        sample_count: texture.sample_count,
        mip_level_count: resolved_mip_level_count,
        array_layer_count: resolved_array_layer_count,
        mip_level_end,
        array_layer_end,
        selector,
        render_extent,
    })
}
