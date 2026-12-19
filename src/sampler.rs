//! Sampler descriptor validation.
//!
//! This module ports the host-independent part of wgpu-core's sampler creation
//! validation: `Device::create_sampler_inner` in
//! `wgpu-core/src/device/resource.rs`. The sampler enums and the descriptor
//! data model come from `wgpu-types/src/texture.rs`; [`CompareFunction`] comes
//! from `wgpu-types/src/render.rs`.
//!
//! [`validate_sampler_descriptor`] performs the checks in upstream order:
//!
//! 1. if any of the three address modes is [`AddressMode::ClampToBorder`],
//!    [`Features::ADDRESS_MODE_CLAMP_TO_BORDER`] is required;
//! 2. `border_color == Some(SamplerBorderColor::Zero)` requires
//!    [`Features::ADDRESS_MODE_CLAMP_TO_ZERO`];
//! 3. `lod_min_clamp` must not be less than `0.0`;
//! 4. `lod_max_clamp` must not be less than `lod_min_clamp`;
//! 5. `anisotropy_clamp` must be at least `1`;
//! 6. when `anisotropy_clamp != 1`, `min_filter`, then `mag_filter`, then
//!    `mipmap_filter` must all be linear.
//!
//! The first failing check determines the returned [`CreateSamplerError`],
//! matching wgpu. The comparisons are the ordinary IEEE-754 `f32` comparisons
//! used upstream: a `NaN` clamp value makes both `lod_min_clamp < 0.0` and
//! `lod_max_clamp < lod_min_clamp` false, so it passes these checks. Upstream
//! has no explicit `is_nan` test and neither does this port.
//!
//! `validate_sampler_descriptor` returns only `()`. The anisotropy value that
//! upstream passes to the HAL is computed by the separate
//! [`effective_anisotropy_clamp`] helper: with
//! [`DownlevelFlags::ANISOTROPIC_FILTERING`] it is
//! `anisotropy_clamp.min(16)`, and without that downlevel flag it is
//! unconditionally `1`. Callers normally validate first and then call the
//! helper; the helper mirrors the upstream expression and does not itself
//! reject out-of-range values.
//!
//! # Differences from upstream
//!
//! * The descriptor has no `label` (labels never affect validation) and its
//!   three `address_mode_u`/`address_mode_v`/`address_mode_w` fields are folded
//!   into `address_modes: [AddressMode; 3]`, ordered u, v, w. The upstream
//!   `.iter().any(...)` check becomes a check for `ClampToBorder` in any
//!   element.
//! * `SamplerFilterErrorType` derives `Debug` rather than using a hand-written
//!   `Debug` impl, so its debug output uses variant names (`MinFilter`) where
//!   upstream prints `minFilter`. As with the crate's other error types there
//!   is no `Display`/`Error` impl.
//! * Like the rest of this port, the enums omit upstream's explicit
//!   discriminants and `repr(C)`. [`CompareFunction`] keeps the variant names,
//!   the `Default` (`Always`) and the `needs_ref_value` helper; the
//!   comparison-sampler downlevel check is a TODO upstream too
//!   (`COMPARISON_SAMPLERS`) and is not part of this slice.
//! * `CreateSamplerError` omits upstream's `Device` variant, which is not part
//!   of descriptor validation.

use crate::flags::{DownlevelFlags, Features};

/// How edges should be handled in texture addressing.
///
/// Corresponds to `wgpu_types::AddressMode` / WebGPU `GPUAddressMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AddressMode {
    /// Clamp the value to the edge of the texture.
    ClampToEdge,
    /// Repeat the texture in a tiling fashion.
    Repeat,
    /// Repeat the texture, mirroring it every repeat.
    MirrorRepeat,
    /// Clamp the value to the border of the texture.
    ///
    /// Requires feature [`Features::ADDRESS_MODE_CLAMP_TO_BORDER`].
    ClampToBorder,
}

impl Default for AddressMode {
    fn default() -> Self {
        Self::ClampToEdge
    }
}

/// Texel mixing mode when sampling between texels.
///
/// Corresponds to `wgpu_types::FilterMode` / WebGPU `GPUFilterMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FilterMode {
    /// Nearest neighbor sampling.
    Nearest,
    /// Linear interpolation.
    Linear,
}

impl Default for FilterMode {
    fn default() -> Self {
        Self::Nearest
    }
}

/// Texel mixing mode when sampling between mipmap levels.
///
/// Corresponds to `wgpu_types::MipmapFilterMode` / WebGPU
/// `GPUMipmapFilterMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MipmapFilterMode {
    /// Nearest neighbor sampling.
    Nearest,
    /// Linear interpolation between the two nearest mip levels.
    Linear,
}

impl Default for MipmapFilterMode {
    fn default() -> Self {
        Self::Nearest
    }
}

/// Color variation to use when the sampler addressing mode is
/// [`AddressMode::ClampToBorder`].
///
/// Corresponds to `wgpu_types::SamplerBorderColor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplerBorderColor {
    /// `[0, 0, 0, 0]`.
    TransparentBlack,
    /// `[0, 0, 0, 1]`.
    OpaqueBlack,
    /// `[1, 1, 1, 1]`.
    OpaqueWhite,
    /// The zero border color. Requires
    /// [`Features::ADDRESS_MODE_CLAMP_TO_ZERO`].
    Zero,
}

/// Comparison function used for depth and stencil operations.
///
/// Corresponds to `wgpu_types::CompareFunction` / WebGPU
/// `GPUCompareFunction`.
///
/// Upstream's numeric discriminants (1 through 8) are omitted, following the
/// rest of this port; only the variant names and ordering are carried over.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompareFunction {
    /// Function never passes.
    Never,
    /// Function passes if new value is less than existing value.
    Less,
    /// Function passes if new value is equal to existing value.
    Equal,
    /// Function passes if new value is less than or equal to existing value.
    LessEqual,
    /// Function passes if new value is greater than existing value.
    Greater,
    /// Function passes if new value is not equal to existing value.
    NotEqual,
    /// Function passes if new value is greater than or equal to existing
    /// value.
    GreaterEqual,
    /// Function always passes.
    Always,
}

impl Default for CompareFunction {
    fn default() -> Self {
        Self::Always
    }
}

impl CompareFunction {
    /// Returns true if the comparison depends on the reference value.
    ///
    /// Mirrors upstream's `CompareFunction::needs_ref_value`.
    pub fn needs_ref_value(self) -> bool {
        match self {
            Self::Never | Self::Always => false,
            _ => true,
        }
    }
}

/// Describes a sampler for validation purposes.
///
/// Mirrors `wgpu_types::SamplerDescriptor`, with two adaptations: the `label`
/// is omitted because it never participates in validation, and the three
/// upstream address-mode fields are collected into
/// [`address_modes`](Self::address_modes) (u, v, w).
///
/// `Default` matches upstream's defaults: clamp-to-edge addressing, nearest
/// filtering, a `0.0..=32.0` LOD range, no comparison, no anisotropy and no
/// border color.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplerDescriptor {
    /// Address modes for the u, v and w directions, in that order.
    pub address_modes: [AddressMode; 3],
    /// Filter mode when the texture is magnified.
    pub mag_filter: FilterMode,
    /// Filter mode when the texture is minified.
    pub min_filter: FilterMode,
    /// Filter mode between mipmap levels.
    pub mipmap_filter: MipmapFilterMode,
    /// Minimum level of detail to use.
    pub lod_min_clamp: f32,
    /// Maximum level of detail to use.
    pub lod_max_clamp: f32,
    /// If set, this is a comparison sampler using the given function.
    pub compare: Option<CompareFunction>,
    /// Must be at least 1. If not 1, all filter modes must be linear.
    pub anisotropy_clamp: u16,
    /// Border color used when an address mode is
    /// [`AddressMode::ClampToBorder`].
    pub border_color: Option<SamplerBorderColor>,
}

impl Default for SamplerDescriptor {
    fn default() -> Self {
        Self {
            address_modes: [
                AddressMode::ClampToEdge,
                AddressMode::ClampToEdge,
                AddressMode::ClampToEdge,
            ],
            mag_filter: FilterMode::Nearest,
            min_filter: FilterMode::Nearest,
            mipmap_filter: MipmapFilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        }
    }
}

/// Everything [`validate_sampler_descriptor`] needs beyond the descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SamplerValidationContext {
    /// Device features; feature-gated address modes and border colors are
    /// checked against this set.
    pub features: Features,
    /// Downlevel flags; consulted by [`effective_anisotropy_clamp`].
    pub downlevel: DownlevelFlags,
}

/// Which filter mode failed the anisotropy check.
///
/// Matches `wgpu_core::resource::SamplerFilterErrorType` (apart from the
/// derived `Debug`, see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplerFilterErrorType {
    /// The `min_filter` was not linear.
    MinFilter,
    /// The `mag_filter` was not linear.
    MagFilter,
    /// The `mipmap_filter` was not linear.
    MipmapFilter,
}

/// An error from [`validate_sampler_descriptor`].
///
/// The variants mirror the validation-relevant subset of
/// `wgpu_core::resource::CreateSamplerError`; upstream's `Device` variant is
/// omitted because device state is outside this module. `MissingFeatures`
/// carries the missing [`Features`] bits (a single feature in every case this
/// validator produces), following the convention of the other validation
/// modules in this crate.
#[derive(Clone, Debug, PartialEq)]
pub enum CreateSamplerError {
    /// `lod_min_clamp` is less than `0.0`.
    InvalidLodMinClamp(f32),
    /// `lod_max_clamp` is less than `lod_min_clamp`.
    InvalidLodMaxClamp {
        /// The descriptor's `lod_min_clamp`.
        lod_min_clamp: f32,
        /// The descriptor's `lod_max_clamp`.
        lod_max_clamp: f32,
    },
    /// `anisotropy_clamp` is less than `1`.
    InvalidAnisotropy(u16),
    /// With non-unit anisotropy, `min_filter` or `mag_filter` is not linear.
    InvalidFilterModeWithAnisotropy {
        /// Which of `min_filter` / `mag_filter` failed.
        filter_type: SamplerFilterErrorType,
        /// The offending filter mode.
        filter_mode: FilterMode,
        /// The descriptor's `anisotropy_clamp`.
        anisotropic_clamp: u16,
    },
    /// With non-unit anisotropy, `mipmap_filter` is not linear.
    InvalidMipmapFilterModeWithAnisotropy {
        /// Always `SamplerFilterErrorType::MipmapFilter`.
        filter_type: SamplerFilterErrorType,
        /// The offending mipmap filter mode.
        filter_mode: MipmapFilterMode,
        /// The descriptor's `anisotropy_clamp`.
        anisotropic_clamp: u16,
    },
    /// A required device feature is absent.
    MissingFeatures(Features),
}

/// Validate a sampler descriptor against device features and downlevel flags.
///
/// This is a port of the validation steps in
/// `Device::create_sampler_inner`, in the same order:
///
/// 1. `AddressMode::ClampToBorder` in any address mode requires
///    [`Features::ADDRESS_MODE_CLAMP_TO_BORDER`];
/// 2. `border_color == Some(SamplerBorderColor::Zero)` requires
///    [`Features::ADDRESS_MODE_CLAMP_TO_ZERO`];
/// 3. `lod_min_clamp < 0.0`;
/// 4. `lod_max_clamp < lod_min_clamp`;
/// 5. `anisotropy_clamp < 1`;
/// 6. with `anisotropy_clamp != 1`: `min_filter != Linear`, then
///    `mag_filter != Linear`, then `mipmap_filter != Linear`.
///
/// No allocation, device or HAL state is involved. The effective anisotropy
/// clamp passed to the HAL is not returned; use
/// [`effective_anisotropy_clamp`] after validation.
pub fn validate_sampler_descriptor(
    desc: &SamplerDescriptor,
    ctx: &SamplerValidationContext,
) -> Result<(), CreateSamplerError> {
    // Upstream: desc.address_modes.iter().any(|am| am == &AddressMode::ClampToBorder)
    if desc.address_modes[0] == AddressMode::ClampToBorder
        || desc.address_modes[1] == AddressMode::ClampToBorder
        || desc.address_modes[2] == AddressMode::ClampToBorder
    {
        let required = Features::ADDRESS_MODE_CLAMP_TO_BORDER;
        let missing = ctx.features.missing(required);
        if !missing.is_empty() {
            return Err(CreateSamplerError::MissingFeatures(missing));
        }
    }

    if matches!(desc.border_color, Some(SamplerBorderColor::Zero)) {
        let required = Features::ADDRESS_MODE_CLAMP_TO_ZERO;
        let missing = ctx.features.missing(required);
        if !missing.is_empty() {
            return Err(CreateSamplerError::MissingFeatures(missing));
        }
    }

    if desc.lod_min_clamp < 0.0 {
        return Err(CreateSamplerError::InvalidLodMinClamp(
            desc.lod_min_clamp,
        ));
    }
    if desc.lod_max_clamp < desc.lod_min_clamp {
        return Err(CreateSamplerError::InvalidLodMaxClamp {
            lod_min_clamp: desc.lod_min_clamp,
            lod_max_clamp: desc.lod_max_clamp,
        });
    }

    if desc.anisotropy_clamp < 1 {
        return Err(CreateSamplerError::InvalidAnisotropy(
            desc.anisotropy_clamp,
        ));
    }

    if desc.anisotropy_clamp != 1 {
        if !matches!(desc.min_filter, FilterMode::Linear) {
            return Err(CreateSamplerError::InvalidFilterModeWithAnisotropy {
                filter_type: SamplerFilterErrorType::MinFilter,
                filter_mode: desc.min_filter,
                anisotropic_clamp: desc.anisotropy_clamp,
            });
        }
        if !matches!(desc.mag_filter, FilterMode::Linear) {
            return Err(CreateSamplerError::InvalidFilterModeWithAnisotropy {
                filter_type: SamplerFilterErrorType::MagFilter,
                filter_mode: desc.mag_filter,
                anisotropic_clamp: desc.anisotropy_clamp,
            });
        }
        if !matches!(desc.mipmap_filter, MipmapFilterMode::Linear) {
            return Err(CreateSamplerError::InvalidMipmapFilterModeWithAnisotropy {
                filter_type: SamplerFilterErrorType::MipmapFilter,
                filter_mode: desc.mipmap_filter,
                anisotropic_clamp: desc.anisotropy_clamp,
            });
        }
    }

    Ok(())
}

/// The anisotropy clamp wgpu passes to the HAL after validation.
///
/// Mirrors `Device::create_sampler_inner`:
///
/// * with [`DownlevelFlags::ANISOTROPIC_FILTERING`], the descriptor's
///   `anisotropy_clamp` is clamped to `[1, 16]` via `.min(16)` (the lower
///   bound is enforced by [`validate_sampler_descriptor`]);
/// * without that downlevel flag, the value is unconditionally `1`.
///
/// This function performs no validation itself; it is the same expression
/// upstream evaluates on an already validated descriptor.
pub fn effective_anisotropy_clamp(
    desc: &SamplerDescriptor,
    ctx: &SamplerValidationContext,
) -> u16 {
    if ctx
        .downlevel
        .contains(DownlevelFlags::ANISOTROPIC_FILTERING)
    {
        // Clamp anisotropy clamp to [1, 16] per the wgpu-hal interface.
        if desc.anisotropy_clamp < 16 {
            desc.anisotropy_clamp
        } else {
            16
        }
    } else {
        // If it isn't supported, set this unconditionally to 1.
        1
    }
}
