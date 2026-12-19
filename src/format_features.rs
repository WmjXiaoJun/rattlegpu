//! Guaranteed texture-format features and sample-type resolution.
//!
//! This module ports the two format-feature tables from `wgpu-types` 31.0.1
//! (`wgpu-types/src/texture/format.rs`):
//!
//! * [`TextureFormat::guaranteed_format_features`] (upstream lines 923-1078),
//!   the WebGPU-guaranteed `allowed_usages` / `flags` table;
//! * [`TextureFormat::sample_type`] (upstream lines 1080-1193), the
//!   per-format/aspect [`TextureSampleType`].
//!
//! Both matches are exhaustive over all 118 [`TextureFormat`] values (76
//! non-ASTC variants plus 14 ASTC block sizes times 3 channels); adding a
//! variant is a compile error until both tables are updated.
//!
//! # Feature gates and [`FormatFeatureToggles`]
//!
//! The port's [`Features`] is only a 32-bit semantic subset of upstream's
//! two-lane `Features`. It already contains [`Features::TEXTURE_ATOMIC`]
//! (local bit 25), so that gate is read from `device_features` exactly as
//! upstream reads `Features::TEXTURE_ATOMIC`. It has no bits for the other
//! four feature gates consulted by the guaranteed table; those are supplied
//! through [`FormatFeatureToggles`]:
//!
//! | `FormatFeatureToggles` field | upstream `Features` constant |
//! |---|---|
//! | `rg11b10ufloat_renderable` | `Features::RG11B10UFLOAT_RENDERABLE` (`WEBGPU_FEATURE_RG11B10UFLOAT_RENDERABLE = 1 << 11`) |
//! | `bgra8unorm_storage` | `Features::BGRA8UNORM_STORAGE` (`WEBGPU_FEATURE_BGRA8UNORM_STORAGE = 1 << 12`) |
//! | `float32_filterable` | `Features::FLOAT32_FILTERABLE` (`WEBGPU_FEATURE_FLOAT32_FILTERABLE = 1 << 13`) |
//! | `float32_blendable` | `Features::FLOAT32_BLENDABLE` (`WEBGPU_FEATURE_FLOAT32_BLENDABLE = 1 << 14`) |
//!
//! The numeric values above are upstream's WebGPU-lane constants. The port's
//! [`Features`] deliberately uses unrelated local bit positions, so the
//! mapping is by named field, never by bit value. `FormatFeatureToggles`
//! does not repeat `TEXTURE_ATOMIC`: that bit is already representable in
//! [`Features`] and is passed alongside the toggles.
//!
//! Two further upstream feature groups do **not** change these functions:
//!
//! * `Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` is present in the
//!   port's [`Features`], but the guaranteed table never branches on it (as
//!   upstream). Upstream's adapter/downlevel path
//!   (`Device::describe_format_features`) chooses between this guaranteed
//!   table and the adapter-reported features *before* calling the table;
//!   adapter feature resolution stays outside this module.
//! * Format-specific required features (`TEXTURE_FORMAT_16BIT_NORM`,
//!   `TEXTURE_INT64_ATOMIC`, `DEPTH32FLOAT_STENCIL8`, `TEXTURE_FORMAT_NV12`,
//!   `TEXTURE_FORMAT_P010`, `TEXTURE_COMPRESSION_*`, ...) are reported by
//!   [`TextureFormat::required_features`] and are not consulted by the
//!   guaranteed table either. Upstream first calls
//!   `require_features(format.required_features())` and then returns the
//!   guaranteed table; [`TextureFormat::guaranteed_format_features_checked`]
//!   packages that baseline branch (without upstream's adapter-specific /
//!   downlevel alternative) for callers that want the combined check.
//!
//! # Post-processing
//!
//! After the table, exactly as upstream:
//!
//! * `FILTERABLE` is set iff `sample_type(None, toggles)` is
//!   `Some(TextureSampleType::Float { filterable: true })`;
//! * `BLENDABLE` is set iff the feature-free sample type is a filterable
//!   float, or `toggles.float32_blendable` is set and the format is
//!   `R32Float`, `Rg32Float` or `Rgba32Float`;
//! * `STORAGE_ATOMIC` is set iff `allowed_usages` contains
//!   `TextureUsages::STORAGE_ATOMIC`.
//!
//! See `tests/format_features_tests.rs` for the exhaustive differential
//! tests against `wgpu-types` 31.0.1.

use crate::flags::{Features, TextureFormatFeatureFlags, TextureUsages};
use crate::format::{TextureAspect, TextureFormat, TextureFormatFeatures};

pub use crate::bind_group::TextureSampleType;

/// Port-local switches for upstream [`Features`] gates that the port's 32-bit
/// [`Features`] cannot represent.
///
/// Every field is a named mapping to one upstream `wgpu_types::Features`
/// constant (see the module documentation for the table); the bits
/// upstream uses are unrelated to this struct's layout. All fields default to
/// `false`, which is the equivalent of those four bits being absent from
/// upstream `Features::empty()`. Use [`FormatFeatureToggles::all`] for the
/// equivalent of all four upstream bits being enabled.
///
/// [`Features::TEXTURE_ATOMIC`] is intentionally not a field: it is already
/// representable in the port's [`Features`] and is passed to
/// [`TextureFormat::guaranteed_format_features`] alongside this struct.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FormatFeatureToggles {
    /// Upstream `Features::RG11B10UFLOAT_RENDERABLE`.
    ///
    /// When set, the `Rg11b10Ufloat` table entry changes from
    /// `(MULTISAMPLE_X4, COPY_SRC | COPY_DST | TEXTURE_BINDING)` to
    /// `(MULTISAMPLE_X4 | MULTISAMPLE_RESOLVE, attachment)`, where
    /// `attachment` = `basic | RENDER_ATTACHMENT | TRANSIENT_ATTACHMENT`.
    pub rg11b10ufloat_renderable: bool,
    /// Upstream `Features::BGRA8UNORM_STORAGE`.
    ///
    /// When set, the `Bgra8Unorm` table entry gains `STORAGE_WRITE_ONLY` and
    /// `TextureUsages::STORAGE_BINDING` (its flags/usages otherwise equal the
    /// `Bgra8UnormSrgb` entry's `msaa_resolve`/`attachment` pair).
    pub bgra8unorm_storage: bool,
    /// Upstream `Features::FLOAT32_FILTERABLE`.
    ///
    /// When set, `sample_type` reports `Float { filterable: true }` for
    /// `R32Float`, `Rg32Float` and `Rgba32Float`, and the guaranteed table
    /// sets `FILTERABLE` for those three formats.
    pub float32_filterable: bool,
    /// Upstream `Features::FLOAT32_BLENDABLE`.
    ///
    /// When set, the guaranteed table sets `BLENDABLE` for `R32Float`,
    /// `Rg32Float` and `Rgba32Float` (it does not affect `FILTERABLE` or
    /// `sample_type`).
    pub float32_blendable: bool,
}

impl FormatFeatureToggles {
    /// No missing feature gates enabled (upstream `Features::empty()` for
    /// these four bits).
    pub const NONE: Self = Self {
        rg11b10ufloat_renderable: false,
        bgra8unorm_storage: false,
        float32_filterable: false,
        float32_blendable: false,
    };

    /// All four missing feature gates enabled.
    pub const ALL: Self = Self {
        rg11b10ufloat_renderable: true,
        bgra8unorm_storage: true,
        float32_filterable: true,
        float32_blendable: true,
    };

    /// No missing feature gates enabled.
    pub fn none() -> Self {
        Self::NONE
    }

    /// All four missing feature gates enabled.
    pub fn all() -> Self {
        Self::ALL
    }

    /// Sets `rg11b10ufloat_renderable` to `enabled`, returning the result.
    pub fn with_rg11b10ufloat_renderable(mut self, enabled: bool) -> Self {
        self.rg11b10ufloat_renderable = enabled;
        self
    }

    /// Sets `bgra8unorm_storage` to `enabled`, returning the result.
    pub fn with_bgra8unorm_storage(mut self, enabled: bool) -> Self {
        self.bgra8unorm_storage = enabled;
        self
    }

    /// Sets `float32_filterable` to `enabled`, returning the result.
    pub fn with_float32_filterable(mut self, enabled: bool) -> Self {
        self.float32_filterable = enabled;
        self
    }

    /// Sets `float32_blendable` to `enabled`, returning the result.
    pub fn with_float32_blendable(mut self, enabled: bool) -> Self {
        self.float32_blendable = enabled;
        self
    }
}

impl TextureFormat {
    /// Returns the sample type compatible with this format and aspect.
    ///
    /// This is a port of `TextureFormat::sample_type` from `wgpu-types`
    /// 31.0.1 (`wgpu-types/src/texture/format.rs:1080-1193`).
    ///
    /// Returns `None` only when the format is a combined depth-stencil or
    /// multi-planar format and `aspect` does not name a concrete component:
    ///
    /// * `Depth24PlusStencil8` / `Depth32FloatStencil8`: `DepthOnly` yields
    ///   [`TextureSampleType::Depth`], `StencilOnly` yields
    ///   [`TextureSampleType::Uint`], everything else (including `None` and
    ///   `TextureAspect::All`) yields `None`;
    /// * `NV12` / `P010`: `Plane0` and `Plane1` yield
    ///   `Float { filterable: false }`, everything else yields `None`.
    ///
    /// Every other format ignores `aspect` and returns the same sample type
    /// for every aspect, exactly as upstream does (for example `R8Unorm`
    /// returns `Float { filterable: true }` even for `DepthOnly`).
    ///
    /// `toggles.float32_filterable` replaces upstream's
    /// `device_features: Option<Features>` argument for the only feature
    /// `sample_type` consults: upstream returns `Float { filterable: ... }`
    /// for `R32Float`, `Rg32Float` and `Rgba32Float` based on
    /// `Features::FLOAT32_FILTERABLE`, and treats `None` features like
    /// `Features::empty()`. Passing [`FormatFeatureToggles::none`] is
    /// therefore equivalent to both upstream
    /// `sample_type(aspect, None)` and
    /// `sample_type(aspect, Some(Features::empty()))`; the other three
    /// toggle fields have no effect on this function.
    #[must_use]
    pub fn sample_type(
        &self,
        aspect: Option<TextureAspect>,
        toggles: FormatFeatureToggles,
    ) -> Option<TextureSampleType> {
        let float = TextureSampleType::Float { filterable: true };
        let unfilterable_float = TextureSampleType::Float { filterable: false };
        let float32_sample_type = TextureSampleType::Float {
            filterable: toggles.float32_filterable,
        };
        let depth = TextureSampleType::Depth;
        let uint = TextureSampleType::Uint;
        let sint = TextureSampleType::Sint;

        match *self {
            Self::R8Unorm
            | Self::R8Snorm
            | Self::Rg8Unorm
            | Self::Rg8Snorm
            | Self::Rgba8Unorm
            | Self::Rgba8UnormSrgb
            | Self::Rgba8Snorm
            | Self::Bgra8Unorm
            | Self::Bgra8UnormSrgb
            | Self::R16Float
            | Self::Rg16Float
            | Self::Rgba16Float
            | Self::Rgb10a2Unorm
            | Self::Rg11b10Ufloat => Some(float),

            Self::R32Float | Self::Rg32Float | Self::Rgba32Float => Some(float32_sample_type),

            Self::R8Uint
            | Self::Rg8Uint
            | Self::Rgba8Uint
            | Self::R16Uint
            | Self::Rg16Uint
            | Self::Rgba16Uint
            | Self::R32Uint
            | Self::R64Uint
            | Self::Rg32Uint
            | Self::Rgba32Uint
            | Self::Rgb10a2Uint => Some(uint),

            Self::R8Sint
            | Self::Rg8Sint
            | Self::Rgba8Sint
            | Self::R16Sint
            | Self::Rg16Sint
            | Self::Rgba16Sint
            | Self::R32Sint
            | Self::Rg32Sint
            | Self::Rgba32Sint => Some(sint),

            Self::Stencil8 => Some(uint),
            Self::Depth16Unorm | Self::Depth24Plus | Self::Depth32Float => Some(depth),
            Self::Depth24PlusStencil8 | Self::Depth32FloatStencil8 => match aspect {
                Some(TextureAspect::DepthOnly) => Some(depth),
                Some(TextureAspect::StencilOnly) => Some(uint),
                _ => None,
            },

            Self::NV12 | Self::P010 => match aspect {
                Some(TextureAspect::Plane0) | Some(TextureAspect::Plane1) => {
                    Some(unfilterable_float)
                }
                _ => None,
            },

            Self::R16Unorm
            | Self::R16Snorm
            | Self::Rg16Unorm
            | Self::Rg16Snorm
            | Self::Rgba16Unorm
            | Self::Rgba16Snorm => Some(float),

            Self::Rgb9e5Ufloat => Some(float),

            Self::Bc1RgbaUnorm
            | Self::Bc1RgbaUnormSrgb
            | Self::Bc2RgbaUnorm
            | Self::Bc2RgbaUnormSrgb
            | Self::Bc3RgbaUnorm
            | Self::Bc3RgbaUnormSrgb
            | Self::Bc4RUnorm
            | Self::Bc4RSnorm
            | Self::Bc5RgUnorm
            | Self::Bc5RgSnorm
            | Self::Bc6hRgbUfloat
            | Self::Bc6hRgbFloat
            | Self::Bc7RgbaUnorm
            | Self::Bc7RgbaUnormSrgb => Some(float),

            Self::Etc2Rgb8Unorm
            | Self::Etc2Rgb8UnormSrgb
            | Self::Etc2Rgb8A1Unorm
            | Self::Etc2Rgb8A1UnormSrgb
            | Self::Etc2Rgba8Unorm
            | Self::Etc2Rgba8UnormSrgb
            | Self::EacR11Unorm
            | Self::EacR11Snorm
            | Self::EacRg11Unorm
            | Self::EacRg11Snorm => Some(float),

            Self::Astc { .. } => Some(float),
        }
    }

    /// Returns the format features guaranteed by the WebGPU spec.
    ///
    /// This is a port of `TextureFormat::guaranteed_format_features` from
    /// `wgpu-types` 31.0.1 (`wgpu-types/src/texture/format.rs:923-1078`).
    /// The table is the exact WebGPU-guaranteed baseline; adapter-specific
    /// extras (including anything gated by
    /// `Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`) are resolved
    /// elsewhere and are not part of this result.
    ///
    /// `device_features` is consulted only for
    /// [`Features::TEXTURE_ATOMIC`] (the sole guaranteed-table gate that the
    /// port's [`Features`] represents). The four gates the port's `Features`
    /// cannot hold come from `toggles`; see [`FormatFeatureToggles`] and the
    /// module documentation for the exact mapping:
    ///
    /// * `toggles.rg11b10ufloat_renderable`: `Rg11b10Ufloat` gets
    ///   `MULTISAMPLE_RESOLVE` and attachment usages instead of `MULTISAMPLE_X4`
    ///   and basic usages;
    /// * `toggles.bgra8unorm_storage`: `Bgra8Unorm` gets `STORAGE_WRITE_ONLY`
    ///   and `TextureUsages::STORAGE_BINDING`;
    /// * `toggles.float32_filterable`: `FILTERABLE` for `R32Float`,
    ///   `Rg32Float`, `Rgba32Float`;
    /// * `toggles.float32_blendable`: `BLENDABLE` for `R32Float`,
    ///   `Rg32Float`, `Rgba32Float`.
    ///
    /// Required format features (`TextureFormat::required_features`) are not
    /// checked here, matching upstream; call
    /// [`TextureFormat::guaranteed_format_features_checked`] to run that
    /// check first.
    ///
    /// The returned flags never include `MULTISAMPLE_X2`, `MULTISAMPLE_X8` or
    /// `MULTISAMPLE_X16` (the guaranteed baseline only ever provides
    /// `MULTISAMPLE_X4`, plus `MULTISAMPLE_RESOLVE` for the formats whose
    /// table entry uses `msaa_resolve`).
    #[must_use]
    pub fn guaranteed_format_features(
        &self,
        device_features: Features,
        toggles: FormatFeatureToggles,
    ) -> TextureFormatFeatures {
        // Multisampling
        let none = TextureFormatFeatureFlags::empty();
        let msaa = TextureFormatFeatureFlags::MULTISAMPLE_X4;
        let msaa_resolve = msaa.union(TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE);

        let s_ro_wo = TextureFormatFeatureFlags::STORAGE_READ_ONLY
            .union(TextureFormatFeatureFlags::STORAGE_WRITE_ONLY);
        let s_all = s_ro_wo.union(TextureFormatFeatureFlags::STORAGE_READ_WRITE);

        // Flags
        let basic = TextureUsages::COPY_SRC
            .union(TextureUsages::COPY_DST)
            .union(TextureUsages::TEXTURE_BINDING);
        let attachment = basic
            .union(TextureUsages::RENDER_ATTACHMENT)
            .union(TextureUsages::TRANSIENT_ATTACHMENT);
        let storage = basic.union(TextureUsages::STORAGE_BINDING);
        let binding = TextureUsages::TEXTURE_BINDING;
        let all_flags = attachment.union(storage).union(binding);
        let atomic_64 = if device_features.contains(Features::TEXTURE_ATOMIC) {
            storage.union(binding).union(TextureUsages::STORAGE_ATOMIC)
        } else {
            storage.union(binding)
        };
        let atomic = attachment.union(atomic_64);
        let (rg11b10f_f, rg11b10f_u) = if toggles.rg11b10ufloat_renderable {
            (msaa_resolve, attachment)
        } else {
            (msaa, basic)
        };
        let (bgra8unorm_f, bgra8unorm) = if toggles.bgra8unorm_storage {
            (
                msaa_resolve.union(TextureFormatFeatureFlags::STORAGE_WRITE_ONLY),
                attachment.union(TextureUsages::STORAGE_BINDING),
            )
        } else {
            (msaa_resolve, attachment)
        };

        let (mut flags, allowed_usages) = match *self {
            Self::R8Unorm => (msaa_resolve, attachment),
            Self::R8Snorm => (none, basic),
            Self::R8Uint => (msaa, attachment),
            Self::R8Sint => (msaa, attachment),
            Self::R16Uint => (msaa, attachment),
            Self::R16Sint => (msaa, attachment),
            Self::R16Float => (msaa_resolve, attachment),
            Self::Rg8Unorm => (msaa_resolve, attachment),
            Self::Rg8Snorm => (none, basic),
            Self::Rg8Uint => (msaa, attachment),
            Self::Rg8Sint => (msaa, attachment),
            Self::R32Uint => (s_all, atomic),
            Self::R32Sint => (s_all, atomic),
            Self::R32Float => (msaa.union(s_all), all_flags),
            Self::Rg16Uint => (msaa, attachment),
            Self::Rg16Sint => (msaa, attachment),
            Self::Rg16Float => (msaa_resolve, attachment),
            Self::Rgba8Unorm => (msaa_resolve.union(s_ro_wo), all_flags),
            Self::Rgba8UnormSrgb => (msaa_resolve, attachment),
            Self::Rgba8Snorm => (s_ro_wo, storage),
            Self::Rgba8Uint => (msaa.union(s_ro_wo), all_flags),
            Self::Rgba8Sint => (msaa.union(s_ro_wo), all_flags),
            Self::Bgra8Unorm => (bgra8unorm_f, bgra8unorm),
            Self::Bgra8UnormSrgb => (msaa_resolve, attachment),
            Self::Rgb10a2Uint => (msaa, attachment),
            Self::Rgb10a2Unorm => (msaa_resolve, attachment),
            Self::Rg11b10Ufloat => (rg11b10f_f, rg11b10f_u),
            Self::R64Uint => (s_ro_wo, atomic_64),
            Self::Rg32Uint => (s_ro_wo, all_flags),
            Self::Rg32Sint => (s_ro_wo, all_flags),
            Self::Rg32Float => (s_ro_wo, all_flags),
            Self::Rgba16Uint => (msaa.union(s_ro_wo), all_flags),
            Self::Rgba16Sint => (msaa.union(s_ro_wo), all_flags),
            Self::Rgba16Float => (msaa_resolve.union(s_ro_wo), all_flags),
            Self::Rgba32Uint => (s_ro_wo, all_flags),
            Self::Rgba32Sint => (s_ro_wo, all_flags),
            Self::Rgba32Float => (s_ro_wo, all_flags),

            Self::Stencil8 => (msaa, attachment),
            Self::Depth16Unorm => (msaa, attachment),
            Self::Depth24Plus => (msaa, attachment),
            Self::Depth24PlusStencil8 => (msaa, attachment),
            Self::Depth32Float => (msaa, attachment),
            Self::Depth32FloatStencil8 => (msaa, attachment),

            Self::NV12 => (none, attachment),
            Self::P010 => (none, basic),

            Self::R16Unorm => (msaa.union(s_ro_wo), storage),
            Self::R16Snorm => (msaa.union(s_ro_wo), storage),
            Self::Rg16Unorm => (msaa.union(s_ro_wo), storage),
            Self::Rg16Snorm => (msaa.union(s_ro_wo), storage),
            Self::Rgba16Unorm => (msaa.union(s_ro_wo), storage),
            Self::Rgba16Snorm => (msaa.union(s_ro_wo), storage),

            Self::Rgb9e5Ufloat => (none, basic),

            Self::Bc1RgbaUnorm => (none, basic),
            Self::Bc1RgbaUnormSrgb => (none, basic),
            Self::Bc2RgbaUnorm => (none, basic),
            Self::Bc2RgbaUnormSrgb => (none, basic),
            Self::Bc3RgbaUnorm => (none, basic),
            Self::Bc3RgbaUnormSrgb => (none, basic),
            Self::Bc4RUnorm => (none, basic),
            Self::Bc4RSnorm => (none, basic),
            Self::Bc5RgUnorm => (none, basic),
            Self::Bc5RgSnorm => (none, basic),
            Self::Bc6hRgbUfloat => (none, basic),
            Self::Bc6hRgbFloat => (none, basic),
            Self::Bc7RgbaUnorm => (none, basic),
            Self::Bc7RgbaUnormSrgb => (none, basic),

            Self::Etc2Rgb8Unorm => (none, basic),
            Self::Etc2Rgb8UnormSrgb => (none, basic),
            Self::Etc2Rgb8A1Unorm => (none, basic),
            Self::Etc2Rgb8A1UnormSrgb => (none, basic),
            Self::Etc2Rgba8Unorm => (none, basic),
            Self::Etc2Rgba8UnormSrgb => (none, basic),
            Self::EacR11Unorm => (none, basic),
            Self::EacR11Snorm => (none, basic),
            Self::EacRg11Unorm => (none, basic),
            Self::EacRg11Snorm => (none, basic),

            Self::Astc { .. } => (none, basic),
        };

        // Get whether the format is filterable, taking features into account
        let sample_type1 = self.sample_type(None, toggles);
        let is_filterable = sample_type1 == Some(TextureSampleType::Float { filterable: true });

        // Features that enable filtering don't affect blendability
        let sample_type2 = self.sample_type(None, FormatFeatureToggles::none());
        let is_blendable = sample_type2 == Some(TextureSampleType::Float { filterable: true })
            || (toggles.float32_blendable
                && matches!(
                    self,
                    Self::R32Float | Self::Rg32Float | Self::Rgba32Float
                ));

        // Upstream's `flags.set(flag, value)` is implemented here without
        // touching `flags.rs` (the table's shorthands never contain these
        // three bits, but `set_flag` keeps the exact set-or-clear semantics).
        flags = set_flag(flags, TextureFormatFeatureFlags::FILTERABLE, is_filterable);
        flags = set_flag(flags, TextureFormatFeatureFlags::BLENDABLE, is_blendable);
        flags = set_flag(
            flags,
            TextureFormatFeatureFlags::STORAGE_ATOMIC,
            allowed_usages.contains(TextureUsages::STORAGE_ATOMIC),
        );

        TextureFormatFeatures {
            allowed_usages,
            flags,
        }
    }

    /// Checks [`TextureFormat::required_features`] and then returns
    /// [`TextureFormat::guaranteed_format_features`].
    ///
    /// This packages the WebGPU-guaranteed branch of upstream
    /// `Device::describe_format_features` (`wgpu-core/src/device/resource.rs`
    /// 5580-5601): first
    /// `require_features(format.required_features())?`, then
    /// `format.guaranteed_format_features(device_features)`. The error is the
    /// set of missing required feature bits (upstream's
    /// `MissingFeatures`), computed with [`Features::missing`].
    ///
    /// Upstream's other branch — adapter-reported features when
    /// `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` is enabled or the device is
    /// downlevel — is not modelled here: a caller that has adapter-reported
    /// [`TextureFormatFeatures`] should use those directly instead of calling
    /// this helper. Format-specific required features are the only
    /// format-dependent feature gates in this module; callers that already
    /// checked them can call [`TextureFormat::guaranteed_format_features`]
    /// directly.
    pub fn guaranteed_format_features_checked(
        &self,
        device_features: Features,
        toggles: FormatFeatureToggles,
    ) -> Result<TextureFormatFeatures, Features> {
        let missing = device_features.missing(self.required_features());
        if missing.is_empty() {
            Ok(self.guaranteed_format_features(device_features, toggles))
        } else {
            Err(missing)
        }
    }
}

/// Returns `flags` with `flag` set when `enabled`, cleared otherwise.
///
/// Equivalent to upstream `bitflags::Flags::set`; the port's
/// [`TextureFormatFeatureFlags`] has no `set` method and this module does not
/// own `flags.rs`.
fn set_flag(
    flags: TextureFormatFeatureFlags,
    flag: TextureFormatFeatureFlags,
    enabled: bool,
) -> TextureFormatFeatureFlags {
    if enabled {
        flags.union(flag)
    } else {
        TextureFormatFeatureFlags(flags.bits() & !flag.bits())
    }
}
