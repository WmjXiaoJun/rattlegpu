//! Differential, golden-table and boundary tests for the texture-format
//! feature tables in `src/format_features.rs`.
//!
//! The oracle is the crates.io `wgpu-types` 31.0.1 dev-dependency (the port is
//! pinned to that release). `FormatFeatureToggles` maps its four fields by
//! name to the four upstream `Features` gates the port's 32-bit `Features`
//! cannot represent; `TEXTURE_ATOMIC` is passed through the port's `Features`,
//! as upstream. Coverage:
//!
//! * `guaranteed_format_features`: all 118 formats x 16 toggle combinations x
//!   both `TEXTURE_ATOMIC` settings against `wgpu-types` and against a
//!   test-local golden transcription of the upstream table;
//! * `sample_type`: all 118 formats x 7 aspect values x 16 toggle combinations
//!   against `wgpu-types` and the golden transcription;
//! * boundary tests: combined depth-stencil aspects, multi-planar planes,
//!   single-aspect formats ignoring irrelevant aspects, guaranteed MSAA being
//!   only X4 (+ RESOLVE), flag post-processing, each toggle's exact scope,
//!   `Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` and format
//!   `required_features` not altering the table, and the
//!   `guaranteed_format_features_checked` required-feature gate.
//!
//! The upstream `TextureFormatFeatureFlags` and `TextureUsages` bit positions
//! match `src/flags.rs`, so differential tests compare raw `.bits()`;
//! `TextureSampleType` is converted with an exhaustive match.

mod common;

use wgpu_rattle::bind_group::TextureSampleType;
use wgpu_rattle::flags::{Features, TextureFormatFeatureFlags, TextureUsages};
use wgpu_rattle::format::{
    AstcBlock, AstcChannel, TextureAspect, TextureFormat, TextureFormatFeatures,
};
use wgpu_rattle::format_features::FormatFeatureToggles;

use wgpu_types as up;

// ---------------------------------------------------------------------------
// Constants and translation helpers
// ---------------------------------------------------------------------------

/// 76 plain formats + 14 ASTC block sizes x 3 channels.
const FORMAT_COUNT: usize = 118;
/// The four missing feature gates, all combinations.
const TOGGLE_COMBINATIONS: u8 = 16;

const RG11B10_BIT: u8 = 1 << 0;
const BGRA8_BIT: u8 = 1 << 1;
const FLOAT32_FILTERABLE_BIT: u8 = 1 << 2;
const FLOAT32_BLENDABLE_BIT: u8 = 1 << 3;

/// `None` plus every `TextureAspect` value.
const ALL_ASPECTS: [Option<TextureAspect>; 7] = [
    None,
    Some(TextureAspect::All),
    Some(TextureAspect::StencilOnly),
    Some(TextureAspect::DepthOnly),
    Some(TextureAspect::Plane0),
    Some(TextureAspect::Plane1),
    Some(TextureAspect::Plane2),
];

fn toggles_from_mask(mask: u8) -> FormatFeatureToggles {
    assert!(mask < TOGGLE_COMBINATIONS);
    FormatFeatureToggles {
        rg11b10ufloat_renderable: mask & RG11B10_BIT != 0,
        bgra8unorm_storage: mask & BGRA8_BIT != 0,
        float32_filterable: mask & FLOAT32_FILTERABLE_BIT != 0,
        float32_blendable: mask & FLOAT32_BLENDABLE_BIT != 0,
    }
}

fn our_features(texture_atomic: bool) -> Features {
    if texture_atomic {
        Features::TEXTURE_ATOMIC
    } else {
        Features::empty()
    }
}

/// Upstream feature set for a toggle mask plus the `TEXTURE_ATOMIC` gate.
fn upstream_features(mask: u8, texture_atomic: bool) -> up::Features {
    let mut features = up::Features::empty();
    if texture_atomic {
        features = features.union(up::Features::TEXTURE_ATOMIC);
    }
    if mask & RG11B10_BIT != 0 {
        features = features.union(up::Features::RG11B10UFLOAT_RENDERABLE);
    }
    if mask & BGRA8_BIT != 0 {
        features = features.union(up::Features::BGRA8UNORM_STORAGE);
    }
    if mask & FLOAT32_FILTERABLE_BIT != 0 {
        features = features.union(up::Features::FLOAT32_FILTERABLE);
    }
    if mask & FLOAT32_BLENDABLE_BIT != 0 {
        features = features.union(up::Features::FLOAT32_BLENDABLE);
    }
    features
}

fn to_upstream_sample_type(sample_type: TextureSampleType) -> up::TextureSampleType {
    match sample_type {
        TextureSampleType::Float { filterable } => {
            up::TextureSampleType::Float { filterable }
        }
        TextureSampleType::Depth => up::TextureSampleType::Depth,
        TextureSampleType::Sint => up::TextureSampleType::Sint,
        TextureSampleType::Uint => up::TextureSampleType::Uint,
    }
}

fn case(format: TextureFormat, mask: u8, texture_atomic: bool) -> String {
    format!("format={format:?} toggles={mask:04b} texture_atomic={texture_atomic}")
}

/// Every named feature constant in the port's 32-bit `Features`.
fn all_representable_features() -> Features {
    let mut features = Features::empty();
    for feature in [
        Features::TEXTURE_FORMAT_16BIT_NORM,
        Features::TEXTURE_COMPRESSION_ASTC_HDR,
        Features::TEXTURE_COMPRESSION_ASTC,
        Features::TEXTURE_COMPRESSION_BC,
        Features::TEXTURE_COMPRESSION_ETC2,
        Features::TEXTURE_COMPRESSION_BC_SLICED_3D,
        Features::TEXTURE_COMPRESSION_ASTC_SLICED_3D,
        Features::TEXTURE_FORMAT_NV12,
        Features::TEXTURE_FORMAT_P010,
        Features::TEXTURE_INT64_ATOMIC,
        Features::DEPTH32FLOAT_STENCIL8,
        Features::MULTISAMPLE_ARRAY,
        Features::MAPPABLE_PRIMARY_BUFFERS,
        Features::UNRESTRICTED_BYTES_PER_ROW,
        Features::EXPERIMENTAL_RAY_TRACING_PIPELINES,
        Features::EXPERIMENTAL_RAY_QUERY,
        Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
        Features::ADDRESS_MODE_CLAMP_TO_BORDER,
        Features::ADDRESS_MODE_CLAMP_TO_ZERO,
        Features::TEXTURE_COMPONENT_SWIZZLE,
        Features::MULTIVIEW,
        Features::VERTEX_ATTRIBUTE_64BIT,
        Features::BUFFER_BINDING_ARRAY,
        Features::STORAGE_RESOURCE_BINDING_ARRAY,
        Features::TEXTURE_BINDING_ARRAY,
        Features::TEXTURE_ATOMIC,
        Features::VERTEX_WRITABLE_STORAGE,
        Features::PARTIALLY_BOUND_BINDING_ARRAY,
        Features::EXPERIMENTAL_MESH_SHADER,
        Features::EXTERNAL_TEXTURE,
        Features::ACCELERATION_STRUCTURE_BINDING_ARRAY,
        Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN,
    ] {
        features = features.union(feature);
    }
    features
}

// ---------------------------------------------------------------------------
// Test-local golden transcriptions of the pinned upstream tables
// ---------------------------------------------------------------------------

/// Golden `sample_type` table: an independent transcription of
/// `wgpu-types/src/texture/format.rs:1101-1192` on the port's enums.
fn expected_sample_type(
    format: TextureFormat,
    aspect: Option<TextureAspect>,
    toggles: FormatFeatureToggles,
) -> Option<TextureSampleType> {
    use TextureSampleType::{Depth, Float, Sint, Uint};

    let float = Float { filterable: true };
    let unfilterable_float = Float { filterable: false };
    let float32_sample_type = Float {
        filterable: toggles.float32_filterable,
    };

    match format {
        TextureFormat::R8Unorm
        | TextureFormat::R8Snorm
        | TextureFormat::Rg8Unorm
        | TextureFormat::Rg8Snorm
        | TextureFormat::Rgba8Unorm
        | TextureFormat::Rgba8UnormSrgb
        | TextureFormat::Rgba8Snorm
        | TextureFormat::Bgra8Unorm
        | TextureFormat::Bgra8UnormSrgb
        | TextureFormat::R16Float
        | TextureFormat::Rg16Float
        | TextureFormat::Rgba16Float
        | TextureFormat::Rgb10a2Unorm
        | TextureFormat::Rg11b10Ufloat => Some(float),

        TextureFormat::R32Float | TextureFormat::Rg32Float | TextureFormat::Rgba32Float => {
            Some(float32_sample_type)
        }

        TextureFormat::R8Uint
        | TextureFormat::Rg8Uint
        | TextureFormat::Rgba8Uint
        | TextureFormat::R16Uint
        | TextureFormat::Rg16Uint
        | TextureFormat::Rgba16Uint
        | TextureFormat::R32Uint
        | TextureFormat::R64Uint
        | TextureFormat::Rg32Uint
        | TextureFormat::Rgba32Uint
        | TextureFormat::Rgb10a2Uint => Some(Uint),

        TextureFormat::R8Sint
        | TextureFormat::Rg8Sint
        | TextureFormat::Rgba8Sint
        | TextureFormat::R16Sint
        | TextureFormat::Rg16Sint
        | TextureFormat::Rgba16Sint
        | TextureFormat::R32Sint
        | TextureFormat::Rg32Sint
        | TextureFormat::Rgba32Sint => Some(Sint),

        TextureFormat::Stencil8 => Some(Uint),
        TextureFormat::Depth16Unorm
        | TextureFormat::Depth24Plus
        | TextureFormat::Depth32Float => Some(Depth),
        TextureFormat::Depth24PlusStencil8 | TextureFormat::Depth32FloatStencil8 => match aspect {
            Some(TextureAspect::DepthOnly) => Some(Depth),
            Some(TextureAspect::StencilOnly) => Some(Uint),
            _ => None,
        },

        TextureFormat::NV12 | TextureFormat::P010 => match aspect {
            Some(TextureAspect::Plane0) | Some(TextureAspect::Plane1) => {
                Some(unfilterable_float)
            }
            _ => None,
        },

        TextureFormat::R16Unorm
        | TextureFormat::R16Snorm
        | TextureFormat::Rg16Unorm
        | TextureFormat::Rg16Snorm
        | TextureFormat::Rgba16Unorm
        | TextureFormat::Rgba16Snorm => Some(float),

        TextureFormat::Rgb9e5Ufloat => Some(float),

        TextureFormat::Bc1RgbaUnorm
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
        | TextureFormat::Bc7RgbaUnormSrgb => Some(float),

        TextureFormat::Etc2Rgb8Unorm
        | TextureFormat::Etc2Rgb8UnormSrgb
        | TextureFormat::Etc2Rgb8A1Unorm
        | TextureFormat::Etc2Rgb8A1UnormSrgb
        | TextureFormat::Etc2Rgba8Unorm
        | TextureFormat::Etc2Rgba8UnormSrgb
        | TextureFormat::EacR11Unorm
        | TextureFormat::EacR11Snorm
        | TextureFormat::EacRg11Unorm
        | TextureFormat::EacRg11Snorm => Some(float),

        TextureFormat::Astc { .. } => Some(float),
    }
}

/// Golden `guaranteed_format_features` table: an independent transcription of
/// `wgpu-types/src/texture/format.rs:928-1077` on the port's enums and flag
/// types.
fn expected_guaranteed(
    format: TextureFormat,
    texture_atomic: bool,
    toggles: FormatFeatureToggles,
) -> (TextureFormatFeatureFlags, TextureUsages) {
    use TextureFormatFeatureFlags as F;
    use TextureUsages as U;

    // Multisampling
    let none = F::empty();
    let msaa = F::MULTISAMPLE_X4;
    let msaa_resolve = F::MULTISAMPLE_X4.union(F::MULTISAMPLE_RESOLVE);

    let s_ro_wo = F::STORAGE_READ_ONLY.union(F::STORAGE_WRITE_ONLY);
    let s_all = s_ro_wo.union(F::STORAGE_READ_WRITE);

    // Usages
    let basic = U::COPY_SRC.union(U::COPY_DST).union(U::TEXTURE_BINDING);
    let attachment = basic
        .union(U::RENDER_ATTACHMENT)
        .union(U::TRANSIENT_ATTACHMENT);
    let storage = basic.union(U::STORAGE_BINDING);
    let binding = U::TEXTURE_BINDING;
    let all_flags = attachment.union(storage).union(binding);
    let atomic_64 = if texture_atomic {
        storage.union(binding).union(U::STORAGE_ATOMIC)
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
            msaa_resolve.union(F::STORAGE_WRITE_ONLY),
            attachment.union(U::STORAGE_BINDING),
        )
    } else {
        (msaa_resolve, attachment)
    };

    let (mut flags, allowed_usages) = match format {
        TextureFormat::R8Unorm => (msaa_resolve, attachment),
        TextureFormat::R8Snorm => (none, basic),
        TextureFormat::R8Uint => (msaa, attachment),
        TextureFormat::R8Sint => (msaa, attachment),
        TextureFormat::R16Uint => (msaa, attachment),
        TextureFormat::R16Sint => (msaa, attachment),
        TextureFormat::R16Float => (msaa_resolve, attachment),
        TextureFormat::Rg8Unorm => (msaa_resolve, attachment),
        TextureFormat::Rg8Snorm => (none, basic),
        TextureFormat::Rg8Uint => (msaa, attachment),
        TextureFormat::Rg8Sint => (msaa, attachment),
        TextureFormat::R32Uint => (s_all, atomic),
        TextureFormat::R32Sint => (s_all, atomic),
        TextureFormat::R32Float => (msaa.union(s_all), all_flags),
        TextureFormat::Rg16Uint => (msaa, attachment),
        TextureFormat::Rg16Sint => (msaa, attachment),
        TextureFormat::Rg16Float => (msaa_resolve, attachment),
        TextureFormat::Rgba8Unorm => (msaa_resolve.union(s_ro_wo), all_flags),
        TextureFormat::Rgba8UnormSrgb => (msaa_resolve, attachment),
        TextureFormat::Rgba8Snorm => (s_ro_wo, storage),
        TextureFormat::Rgba8Uint => (msaa.union(s_ro_wo), all_flags),
        TextureFormat::Rgba8Sint => (msaa.union(s_ro_wo), all_flags),
        TextureFormat::Bgra8Unorm => (bgra8unorm_f, bgra8unorm),
        TextureFormat::Bgra8UnormSrgb => (msaa_resolve, attachment),
        TextureFormat::Rgb10a2Uint => (msaa, attachment),
        TextureFormat::Rgb10a2Unorm => (msaa_resolve, attachment),
        TextureFormat::Rg11b10Ufloat => (rg11b10f_f, rg11b10f_u),
        TextureFormat::R64Uint => (s_ro_wo, atomic_64),
        TextureFormat::Rg32Uint => (s_ro_wo, all_flags),
        TextureFormat::Rg32Sint => (s_ro_wo, all_flags),
        TextureFormat::Rg32Float => (s_ro_wo, all_flags),
        TextureFormat::Rgba16Uint => (msaa.union(s_ro_wo), all_flags),
        TextureFormat::Rgba16Sint => (msaa.union(s_ro_wo), all_flags),
        TextureFormat::Rgba16Float => (msaa_resolve.union(s_ro_wo), all_flags),
        TextureFormat::Rgba32Uint => (s_ro_wo, all_flags),
        TextureFormat::Rgba32Sint => (s_ro_wo, all_flags),
        TextureFormat::Rgba32Float => (s_ro_wo, all_flags),

        TextureFormat::Stencil8 => (msaa, attachment),
        TextureFormat::Depth16Unorm => (msaa, attachment),
        TextureFormat::Depth24Plus => (msaa, attachment),
        TextureFormat::Depth24PlusStencil8 => (msaa, attachment),
        TextureFormat::Depth32Float => (msaa, attachment),
        TextureFormat::Depth32FloatStencil8 => (msaa, attachment),

        TextureFormat::NV12 => (none, attachment),
        TextureFormat::P010 => (none, basic),

        TextureFormat::R16Unorm => (msaa.union(s_ro_wo), storage),
        TextureFormat::R16Snorm => (msaa.union(s_ro_wo), storage),
        TextureFormat::Rg16Unorm => (msaa.union(s_ro_wo), storage),
        TextureFormat::Rg16Snorm => (msaa.union(s_ro_wo), storage),
        TextureFormat::Rgba16Unorm => (msaa.union(s_ro_wo), storage),
        TextureFormat::Rgba16Snorm => (msaa.union(s_ro_wo), storage),

        TextureFormat::Rgb9e5Ufloat => (none, basic),

        TextureFormat::Bc1RgbaUnorm => (none, basic),
        TextureFormat::Bc1RgbaUnormSrgb => (none, basic),
        TextureFormat::Bc2RgbaUnorm => (none, basic),
        TextureFormat::Bc2RgbaUnormSrgb => (none, basic),
        TextureFormat::Bc3RgbaUnorm => (none, basic),
        TextureFormat::Bc3RgbaUnormSrgb => (none, basic),
        TextureFormat::Bc4RUnorm => (none, basic),
        TextureFormat::Bc4RSnorm => (none, basic),
        TextureFormat::Bc5RgUnorm => (none, basic),
        TextureFormat::Bc5RgSnorm => (none, basic),
        TextureFormat::Bc6hRgbUfloat => (none, basic),
        TextureFormat::Bc6hRgbFloat => (none, basic),
        TextureFormat::Bc7RgbaUnorm => (none, basic),
        TextureFormat::Bc7RgbaUnormSrgb => (none, basic),

        TextureFormat::Etc2Rgb8Unorm => (none, basic),
        TextureFormat::Etc2Rgb8UnormSrgb => (none, basic),
        TextureFormat::Etc2Rgb8A1Unorm => (none, basic),
        TextureFormat::Etc2Rgb8A1UnormSrgb => (none, basic),
        TextureFormat::Etc2Rgba8Unorm => (none, basic),
        TextureFormat::Etc2Rgba8UnormSrgb => (none, basic),
        TextureFormat::EacR11Unorm => (none, basic),
        TextureFormat::EacR11Snorm => (none, basic),
        TextureFormat::EacRg11Unorm => (none, basic),
        TextureFormat::EacRg11Snorm => (none, basic),

        TextureFormat::Astc { .. } => (none, basic),
    };

    // Post-processing: FILTERABLE, BLENDABLE, STORAGE_ATOMIC.
    let sample_type = expected_sample_type(format, None, toggles);
    let baseline_sample_type = expected_sample_type(format, None, FormatFeatureToggles::none());
    let is_filterable = sample_type == Some(TextureSampleType::Float { filterable: true });
    let is_blendable = baseline_sample_type == Some(TextureSampleType::Float { filterable: true })
        || (toggles.float32_blendable
            && matches!(
                format,
                TextureFormat::R32Float | TextureFormat::Rg32Float | TextureFormat::Rgba32Float
            ));
    if is_filterable {
        flags = flags.union(F::FILTERABLE);
    }
    if is_blendable {
        flags = flags.union(F::BLENDABLE);
    }
    if allowed_usages.contains(U::STORAGE_ATOMIC) {
        flags = flags.union(F::STORAGE_ATOMIC);
    }

    (flags, allowed_usages)
}

// Usage shorthands for explicit boundary assertions.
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

fn storage_usages() -> TextureUsages {
    basic_usages().union(TextureUsages::STORAGE_BINDING)
}

// ---------------------------------------------------------------------------
// FormatFeatureToggles construction and mapping
// ---------------------------------------------------------------------------

#[test]
fn format_feature_toggles_constructors_and_builders() {
    let none = FormatFeatureToggles::default();
    assert_eq!(none, FormatFeatureToggles::none());
    assert_eq!(none, FormatFeatureToggles::NONE);
    assert!(!none.rg11b10ufloat_renderable);
    assert!(!none.bgra8unorm_storage);
    assert!(!none.float32_filterable);
    assert!(!none.float32_blendable);

    let all = FormatFeatureToggles::all();
    assert_eq!(all, FormatFeatureToggles::ALL);
    assert!(all.rg11b10ufloat_renderable);
    assert!(all.bgra8unorm_storage);
    assert!(all.float32_filterable);
    assert!(all.float32_blendable);

    // Every field can be set and cleared independently through the builders.
    assert_eq!(
        FormatFeatureToggles::none().with_rg11b10ufloat_renderable(true),
        FormatFeatureToggles {
            rg11b10ufloat_renderable: true,
            bgra8unorm_storage: false,
            float32_filterable: false,
            float32_blendable: false,
        }
    );
    assert_eq!(
        FormatFeatureToggles::none().with_bgra8unorm_storage(true),
        FormatFeatureToggles {
            rg11b10ufloat_renderable: false,
            bgra8unorm_storage: true,
            float32_filterable: false,
            float32_blendable: false,
        }
    );
    assert_eq!(
        FormatFeatureToggles::none().with_float32_filterable(true),
        FormatFeatureToggles {
            rg11b10ufloat_renderable: false,
            bgra8unorm_storage: false,
            float32_filterable: true,
            float32_blendable: false,
        }
    );
    assert_eq!(
        FormatFeatureToggles::none().with_float32_blendable(true),
        FormatFeatureToggles {
            rg11b10ufloat_renderable: false,
            bgra8unorm_storage: false,
            float32_filterable: false,
            float32_blendable: true,
        }
    );
    assert_eq!(
        all.with_float32_filterable(false).with_bgra8unorm_storage(false),
        FormatFeatureToggles {
            rg11b10ufloat_renderable: true,
            bgra8unorm_storage: false,
            float32_filterable: false,
            float32_blendable: true,
        }
    );

    // The 4-bit mask helper spans exactly the 16 distinct toggle values.
    let mut seen: Vec<FormatFeatureToggles> = Vec::new();
    for mask in 0..TOGGLE_COMBINATIONS {
        let toggles = toggles_from_mask(mask);
        assert!(!seen.contains(&toggles), "duplicate toggle mask {mask:04b}");
        seen.push(toggles);
    }
    assert_eq!(seen.len(), 16);

    // The four upstream feature names the fields map to all exist and are
    // distinct in the oracle's `Features`.
    let mapped = up::Features::RG11B10UFLOAT_RENDERABLE
        .union(up::Features::BGRA8UNORM_STORAGE)
        .union(up::Features::FLOAT32_FILTERABLE)
        .union(up::Features::FLOAT32_BLENDABLE);
    assert!(mapped.contains(up::Features::RG11B10UFLOAT_RENDERABLE));
    assert!(mapped.contains(up::Features::BGRA8UNORM_STORAGE));
    assert!(mapped.contains(up::Features::FLOAT32_FILTERABLE));
    assert!(mapped.contains(up::Features::FLOAT32_BLENDABLE));
    assert!(!mapped.contains(up::Features::TEXTURE_ATOMIC));
}

// ---------------------------------------------------------------------------
// guaranteed_format_features: golden and differential tables
// ---------------------------------------------------------------------------

#[test]
fn guaranteed_format_features_golden_table_matches_all_formats_and_toggles() {
    let formats = TextureFormat::all_formats();
    assert_eq!(formats.len(), FORMAT_COUNT);
    let mut checked = 0usize;

    for format in formats {
        for mask in 0..TOGGLE_COMBINATIONS {
            let toggles = toggles_from_mask(mask);
            for texture_atomic in [false, true] {
                let actual =
                    format.guaranteed_format_features(our_features(texture_atomic), toggles);
                let (expected_flags, expected_usages) =
                    expected_guaranteed(format, texture_atomic, toggles);
                assert_eq!(
                    actual.flags,
                    expected_flags,
                    "flags {}",
                    case(format, mask, texture_atomic)
                );
                assert_eq!(
                    actual.allowed_usages,
                    expected_usages,
                    "allowed_usages {}",
                    case(format, mask, texture_atomic)
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, FORMAT_COUNT * 16 * 2);
}

#[test]
fn guaranteed_format_features_matches_wgpu_types_exhaustively() {
    let formats = TextureFormat::all_formats();
    assert_eq!(formats.len(), FORMAT_COUNT);
    let mut comparisons = 0usize;

    for format in formats {
        let oracle = common::upstream_format(format);
        for mask in 0..TOGGLE_COMBINATIONS {
            let toggles = toggles_from_mask(mask);
            for texture_atomic in [false, true] {
                let ours =
                    format.guaranteed_format_features(our_features(texture_atomic), toggles);
                let theirs =
                    oracle.guaranteed_format_features(upstream_features(mask, texture_atomic));
                // Both crates use the same bit values for these two flag types.
                assert_eq!(
                    ours.flags.bits(),
                    theirs.flags.bits(),
                    "flags {}",
                    case(format, mask, texture_atomic)
                );
                assert_eq!(
                    ours.allowed_usages.bits(),
                    theirs.allowed_usages.bits(),
                    "allowed_usages {}",
                    case(format, mask, texture_atomic)
                );
                comparisons += 1;
            }
        }
    }
    assert_eq!(comparisons, FORMAT_COUNT * 16 * 2);
}

#[test]
fn guaranteed_format_features_matches_wgpu_types_with_empty_and_all_features() {
    let upstream_all = up::Features::all();
    // Sanity: the oracle's `all()` really contains every gate this module maps.
    for gate in [
        up::Features::TEXTURE_ATOMIC,
        up::Features::RG11B10UFLOAT_RENDERABLE,
        up::Features::BGRA8UNORM_STORAGE,
        up::Features::FLOAT32_FILTERABLE,
        up::Features::FLOAT32_BLENDABLE,
        up::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
    ] {
        assert!(upstream_all.contains(gate), "Features::all() lacks {gate:?}");
    }

    let our_all = all_representable_features();
    for gate in [
        Features::TEXTURE_ATOMIC,
        Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
        Features::TEXTURE_COMPRESSION_BC,
        Features::TEXTURE_FORMAT_16BIT_NORM,
        Features::TEXTURE_INT64_ATOMIC,
    ] {
        assert!(our_all.contains(gate), "port all-features helper lacks {gate:?}");
    }
    // Every bit of the port's 32-bit Features is exercised by the helper.
    assert_eq!(our_all.bits().count_ones(), 32);

    for format in TextureFormat::all_formats() {
        let oracle = common::upstream_format(format);

        // features empty + toggles none
        let ours_empty =
            format.guaranteed_format_features(Features::empty(), FormatFeatureToggles::none());
        let theirs_empty = oracle.guaranteed_format_features(up::Features::empty());
        assert_eq!(
            ours_empty.flags.bits(),
            theirs_empty.flags.bits(),
            "empty-features flags for {format:?}"
        );
        assert_eq!(
            ours_empty.allowed_usages.bits(),
            theirs_empty.allowed_usages.bits(),
            "empty-features usages for {format:?}"
        );

        // all representable features + all toggles == upstream Features::all()
        let ours_all =
            format.guaranteed_format_features(our_all, FormatFeatureToggles::all());
        let theirs_all = oracle.guaranteed_format_features(upstream_all);
        assert_eq!(
            ours_all.flags.bits(),
            theirs_all.flags.bits(),
            "all-features flags for {format:?}"
        );
        assert_eq!(
            ours_all.allowed_usages.bits(),
            theirs_all.allowed_usages.bits(),
            "all-features usages for {format:?}"
        );

        // Only TEXTURE_ATOMIC and the four toggles affect the table; the other
        // representable features (including adapter-specific and the format's
        // own required features) must not change the result.
        let canonical =
            format.guaranteed_format_features(Features::TEXTURE_ATOMIC, FormatFeatureToggles::all());
        assert_eq!(ours_all, canonical, "irrelevant features changed {format:?}");
        for extra in [
            Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
            format.required_features(),
            Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES.union(format.required_features()),
        ] {
            let with_extra = format.guaranteed_format_features(
                Features::TEXTURE_ATOMIC.union(extra),
                FormatFeatureToggles::all(),
            );
            assert_eq!(
                with_extra, canonical,
                "extra features {extra:?} changed table for {format:?}"
            );
        }

        // Same irrelevance on the upstream side (includes its own
        // `Features::all()` already carrying adapter-specific + required bits).
        let up_extra = up::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
            .union(oracle.required_features());
        let theirs_with_extra =
            oracle.guaranteed_format_features(upstream_all.union(up_extra));
        assert_eq!(theirs_with_extra.flags.bits(), theirs_all.flags.bits());
        assert_eq!(
            theirs_with_extra.allowed_usages.bits(),
            theirs_all.allowed_usages.bits()
        );
    }
}

#[test]
fn guaranteed_table_does_not_check_required_features() {
    let toggles = FormatFeatureToggles::none();

    // BCn: table is `(none, basic)` before post-processing, so with
    // TEXTURE_COMPRESSION_BC off the guaranteed flags are just FILTERABLE +
    // BLENDABLE (the sample type is `Float { filterable: true }`).
    let bc = TextureFormat::Bc1RgbaUnorm.guaranteed_format_features(Features::empty(), toggles);
    assert_eq!(
        bc.flags,
        TextureFormatFeatureFlags::FILTERABLE.union(TextureFormatFeatureFlags::BLENDABLE)
    );
    assert_eq!(bc.allowed_usages, basic_usages());

    // NV12: allowed usages include attachment even without TEXTURE_FORMAT_NV12.
    let nv12 = TextureFormat::NV12.guaranteed_format_features(Features::empty(), toggles);
    assert_eq!(nv12.flags, TextureFormatFeatureFlags::empty());
    assert_eq!(nv12.allowed_usages, attachment_usages());

    // P010: basic usages only.
    let p010 = TextureFormat::P010.guaranteed_format_features(Features::empty(), toggles);
    assert_eq!(p010.flags, TextureFormatFeatureFlags::empty());
    assert_eq!(p010.allowed_usages, basic_usages());

    // 16-bit normalized formats: table is `(msaa | s_ro_wo, storage)` without
    // TEXTURE_FORMAT_16BIT_NORM.
    let r16_unorm =
        TextureFormat::R16Unorm.guaranteed_format_features(Features::empty(), toggles);
    assert_eq!(
        r16_unorm.flags,
        TextureFormatFeatureFlags::MULTISAMPLE_X4
            .union(TextureFormatFeatureFlags::STORAGE_READ_ONLY)
            .union(TextureFormatFeatureFlags::STORAGE_WRITE_ONLY)
            .union(TextureFormatFeatureFlags::FILTERABLE)
            .union(TextureFormatFeatureFlags::BLENDABLE)
    );
    assert_eq!(r16_unorm.allowed_usages, storage_usages());

    // R64Uint: requires TEXTURE_INT64_ATOMIC, but the atomic 64-bit usage gate
    // in the table is TEXTURE_ATOMIC (upstream behavior). So the table with
    // only required features enabled still has no STORAGE_ATOMIC bit.
    let r64_with_required = TextureFormat::R64Uint
        .guaranteed_format_features(Features::TEXTURE_INT64_ATOMIC, toggles);
    let r64_with_atomic = TextureFormat::R64Uint
        .guaranteed_format_features(Features::TEXTURE_ATOMIC, toggles);
    assert!(!r64_with_required.allowed_usages.contains(TextureUsages::STORAGE_ATOMIC));
    assert!(!r64_with_required.flags.contains(TextureFormatFeatureFlags::STORAGE_ATOMIC));
    assert!(r64_with_atomic.allowed_usages.contains(TextureUsages::STORAGE_ATOMIC));
    assert!(r64_with_atomic.flags.contains(TextureFormatFeatureFlags::STORAGE_ATOMIC));
}

// ---------------------------------------------------------------------------
// guaranteed_format_features_checked: required-feature gate
// ---------------------------------------------------------------------------

#[test]
fn guaranteed_format_features_checked_enforces_required_features_for_all_formats() {
    for format in TextureFormat::all_formats() {
        let required = format.required_features();
        for toggles in [FormatFeatureToggles::none(), FormatFeatureToggles::all()] {
            let checked_empty = format.guaranteed_format_features_checked(Features::empty(), toggles);
            if required.is_empty() {
                assert_eq!(
                    checked_empty,
                    Ok(format.guaranteed_format_features(Features::empty(), toggles)),
                    "unexpected required-feature error for {format:?}"
                );
            } else {
                assert_eq!(
                    checked_empty,
                    Err(required),
                    "wrong missing-feature payload for {format:?}"
                );
            }

            // Enabling exactly the format's required features always passes and
            // returns the guaranteed table for those same device features.
            assert_eq!(
                format.guaranteed_format_features_checked(required, toggles),
                Ok(format.guaranteed_format_features(required, toggles)),
                "required features should satisfy {format:?}"
            );

            // Extra irrelevant features do not change success or the payload.
            let with_extra = required.union(Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);
            assert_eq!(
                format.guaranteed_format_features_checked(with_extra, toggles),
                Ok(format.guaranteed_format_features(with_extra, toggles)),
                "extra features should not change {format:?}"
            );
        }
    }
}

#[test]
fn guaranteed_format_features_checked_required_feature_vectors() {
    let toggles = FormatFeatureToggles::none();
    let cases: [(TextureFormat, Features); 9] = [
        (TextureFormat::Bc1RgbaUnorm, Features::TEXTURE_COMPRESSION_BC),
        (TextureFormat::Etc2Rgb8Unorm, Features::TEXTURE_COMPRESSION_ETC2),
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
        (TextureFormat::R16Unorm, Features::TEXTURE_FORMAT_16BIT_NORM),
        (TextureFormat::R64Uint, Features::TEXTURE_INT64_ATOMIC),
        (
            TextureFormat::Depth32FloatStencil8,
            Features::DEPTH32FLOAT_STENCIL8,
        ),
        (TextureFormat::NV12, Features::TEXTURE_FORMAT_NV12),
        (TextureFormat::P010, Features::TEXTURE_FORMAT_P010),
    ];

    // R8Unorm has no required features and is always accepted.
    assert_eq!(
        TextureFormat::R8Unorm.guaranteed_format_features_checked(Features::empty(), toggles),
        Ok(TextureFormat::R8Unorm.guaranteed_format_features(Features::empty(), toggles))
    );
    assert!(TextureFormat::R8Unorm.required_features().is_empty());

    for (format, required) in cases {
        assert_eq!(format.required_features(), required);
        assert_eq!(
            format.guaranteed_format_features_checked(Features::empty(), toggles),
            Err(required),
            "missing requirement for {format:?}"
        );
        assert_eq!(
            format.guaranteed_format_features_checked(required, toggles),
            Ok(format.guaranteed_format_features(required, toggles)),
            "enabled requirement for {format:?}"
        );
        assert_eq!(
            format.guaranteed_format_features_checked(
                Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
                toggles
            ),
            Err(required),
            "adapter-specific feature must not satisfy {format:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// guaranteed_format_features: flag post-processing and MSAA boundaries
// ---------------------------------------------------------------------------

#[test]
fn filterable_blendable_and_atomic_flags_follow_upstream_postprocessing() {
    for format in TextureFormat::all_formats() {
        for mask in 0..TOGGLE_COMBINATIONS {
            let toggles = toggles_from_mask(mask);
            for texture_atomic in [false, true] {
                let features =
                    format.guaranteed_format_features(our_features(texture_atomic), toggles);

                let sample = format.sample_type(None, toggles);
                let filterable =
                    sample == Some(TextureSampleType::Float { filterable: true });
                assert_eq!(
                    features.flags.contains(TextureFormatFeatureFlags::FILTERABLE),
                    filterable,
                    "FILTERABLE {}",
                    case(format, mask, texture_atomic)
                );

                let baseline = format.sample_type(None, FormatFeatureToggles::none());
                let float32_format = matches!(
                    format,
                    TextureFormat::R32Float
                        | TextureFormat::Rg32Float
                        | TextureFormat::Rgba32Float
                );
                let blendable = baseline
                    == Some(TextureSampleType::Float { filterable: true })
                    || (toggles.float32_blendable && float32_format);
                assert_eq!(
                    features.flags.contains(TextureFormatFeatureFlags::BLENDABLE),
                    blendable,
                    "BLENDABLE {}",
                    case(format, mask, texture_atomic)
                );

                assert_eq!(
                    features
                        .flags
                        .contains(TextureFormatFeatureFlags::STORAGE_ATOMIC),
                    features
                        .allowed_usages
                        .contains(TextureUsages::STORAGE_ATOMIC),
                    "STORAGE_ATOMIC {}",
                    case(format, mask, texture_atomic)
                );
            }
        }
    }
}

#[test]
fn guaranteed_msaa_baseline_is_only_x4_plus_resolve() {
    for format in TextureFormat::all_formats() {
        for mask in 0..TOGGLE_COMBINATIONS {
            let toggles = toggles_from_mask(mask);
            for texture_atomic in [false, true] {
                let features =
                    format.guaranteed_format_features(our_features(texture_atomic), toggles);
                let flags = features.flags;

                // X2/X8/X16 are never WebGPU-guaranteed.
                assert!(!flags.contains(TextureFormatFeatureFlags::MULTISAMPLE_X2));
                assert!(!flags.contains(TextureFormatFeatureFlags::MULTISAMPLE_X8));
                assert!(!flags.contains(TextureFormatFeatureFlags::MULTISAMPLE_X16));

                // sample_count_supported boundaries: 1 always; 2/8/16/32 never
                // guaranteed; 4 iff MULTISAMPLE_X4.
                assert!(flags.sample_count_supported(1));
                assert!(!flags.sample_count_supported(2));
                assert_eq!(
                    flags.sample_count_supported(4),
                    flags.contains(TextureFormatFeatureFlags::MULTISAMPLE_X4)
                );
                assert!(!flags.sample_count_supported(8));
                assert!(!flags.sample_count_supported(16));
                assert!(!flags.sample_count_supported(32));

                // Resolve is only guaranteed alongside X4.
                if flags.contains(TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE) {
                    assert!(
                        flags.contains(TextureFormatFeatureFlags::MULTISAMPLE_X4),
                        "resolve without X4 {}",
                        case(format, mask, texture_atomic)
                    );
                }
            }
        }
    }

    // Formats whose baseline table guarantees MULTISAMPLE_RESOLVE, in
    // `all_formats()` order. Rg11b10Ufloat only joins them when
    // RG11B10UFLOAT_RENDERABLE is enabled.
    let baseline_resolve = [
        TextureFormat::R8Unorm,
        TextureFormat::R16Float,
        TextureFormat::Rg8Unorm,
        TextureFormat::Rg16Float,
        TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8UnormSrgb,
        TextureFormat::Bgra8Unorm,
        TextureFormat::Bgra8UnormSrgb,
        TextureFormat::Rgb10a2Unorm,
        TextureFormat::Rgba16Float,
    ];
    let mut actual_baseline_resolve: Vec<TextureFormat> = Vec::new();
    for format in TextureFormat::all_formats() {
        let flags = format
            .guaranteed_format_features(Features::empty(), FormatFeatureToggles::none())
            .flags;
        if flags.contains(TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE) {
            actual_baseline_resolve.push(format);
        }
    }
    assert_eq!(actual_baseline_resolve, baseline_resolve);

    let with_rg11b10 = vec![
        TextureFormat::R8Unorm,
        TextureFormat::R16Float,
        TextureFormat::Rg8Unorm,
        TextureFormat::Rg16Float,
        TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8UnormSrgb,
        TextureFormat::Bgra8Unorm,
        TextureFormat::Bgra8UnormSrgb,
        TextureFormat::Rgb10a2Unorm,
        TextureFormat::Rg11b10Ufloat,
        TextureFormat::Rgba16Float,
    ];
    let mut actual_with_rg11b10: Vec<TextureFormat> = Vec::new();
    for format in TextureFormat::all_formats() {
        let flags = format
            .guaranteed_format_features(
                Features::empty(),
                FormatFeatureToggles::none().with_rg11b10ufloat_renderable(true),
            )
            .flags;
        if flags.contains(TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE) {
            actual_with_rg11b10.push(format);
        }
    }
    assert_eq!(actual_with_rg11b10, with_rg11b10);
}

// ---------------------------------------------------------------------------
// Guarded feature gates: exact scope of every toggle
// ---------------------------------------------------------------------------

#[test]
fn each_toggle_changes_only_its_documented_formats() {
    let formats = TextureFormat::all_formats();
    let none = FormatFeatureToggles::none();

    let toggle_cases: [(FormatFeatureToggles, Vec<TextureFormat>); 4] = [
        (
            none.with_rg11b10ufloat_renderable(true),
            vec![TextureFormat::Rg11b10Ufloat],
        ),
        (
            none.with_bgra8unorm_storage(true),
            vec![TextureFormat::Bgra8Unorm],
        ),
        (
            none.with_float32_filterable(true),
            vec![
                TextureFormat::R32Float,
                TextureFormat::Rg32Float,
                TextureFormat::Rgba32Float,
            ],
        ),
        (
            none.with_float32_blendable(true),
            vec![
                TextureFormat::R32Float,
                TextureFormat::Rg32Float,
                TextureFormat::Rgba32Float,
            ],
        ),
    ];

    for (toggles, expected_changed) in toggle_cases {
        let mut actual_changed: Vec<TextureFormat> = Vec::new();
        for &format in &formats {
            let baseline = format.guaranteed_format_features(Features::empty(), none);
            let changed = format.guaranteed_format_features(Features::empty(), toggles);
            if baseline != changed {
                actual_changed.push(format);
            }
        }
        assert_eq!(actual_changed, expected_changed, "scope of {toggles:?}");
    }

    // TEXTURE_ATOMIC lives in `Features`, not in the toggles.
    let mut atomic_changed: Vec<TextureFormat> = Vec::new();
    for &format in &formats {
        let without = format.guaranteed_format_features(Features::empty(), none);
        let with = format.guaranteed_format_features(Features::TEXTURE_ATOMIC, none);
        if without != with {
            atomic_changed.push(format);
        }
    }
    assert_eq!(
        atomic_changed,
        vec![
            TextureFormat::R32Uint,
            TextureFormat::R32Sint,
            TextureFormat::R64Uint
        ]
    );

    // TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES never changes the guaranteed
    // table, and neither do format required features.
    for &format in &formats {
        let baseline = format.guaranteed_format_features(Features::empty(), none);
        let adapter_specific = format.guaranteed_format_features(
            Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
            none,
        );
        assert_eq!(adapter_specific, baseline, "adapter-specific {format:?}");

        let required = format.guaranteed_format_features(format.required_features(), none);
        assert_eq!(required, baseline, "required-features {format:?}");
    }
}

#[test]
fn rg11b10ufloat_renderable_gate_values() {
    let none = FormatFeatureToggles::none();
    let base = TextureFormat::Rg11b10Ufloat.guaranteed_format_features(Features::empty(), none);
    assert_eq!(
        base.flags,
        TextureFormatFeatureFlags::MULTISAMPLE_X4
            .union(TextureFormatFeatureFlags::FILTERABLE)
            .union(TextureFormatFeatureFlags::BLENDABLE)
    );
    assert_eq!(base.allowed_usages, basic_usages());

    let enabled = TextureFormat::Rg11b10Ufloat.guaranteed_format_features(
        Features::empty(),
        none.with_rg11b10ufloat_renderable(true),
    );
    assert_eq!(
        enabled.flags,
        TextureFormatFeatureFlags::MULTISAMPLE_X4
            .union(TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)
            .union(TextureFormatFeatureFlags::FILTERABLE)
            .union(TextureFormatFeatureFlags::BLENDABLE)
    );
    assert_eq!(enabled.allowed_usages, attachment_usages());

    // The toggle never affects any other format's values (checked above), and
    // the format's sample type is float/filterable in both configurations.
    for toggles in [none, none.with_rg11b10ufloat_renderable(true)] {
        assert_eq!(
            TextureFormat::Rg11b10Ufloat.sample_type(None, toggles),
            Some(TextureSampleType::Float { filterable: true })
        );
    }
}

#[test]
fn bgra8unorm_storage_gate_values() {
    let none = FormatFeatureToggles::none();
    let base = TextureFormat::Bgra8Unorm.guaranteed_format_features(Features::empty(), none);
    assert_eq!(
        base.flags,
        TextureFormatFeatureFlags::MULTISAMPLE_X4
            .union(TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)
            .union(TextureFormatFeatureFlags::FILTERABLE)
            .union(TextureFormatFeatureFlags::BLENDABLE)
    );
    assert_eq!(base.allowed_usages, attachment_usages());

    let enabled = TextureFormat::Bgra8Unorm.guaranteed_format_features(
        Features::empty(),
        none.with_bgra8unorm_storage(true),
    );
    assert_eq!(
        enabled.flags,
        TextureFormatFeatureFlags::MULTISAMPLE_X4
            .union(TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)
            .union(TextureFormatFeatureFlags::STORAGE_WRITE_ONLY)
            .union(TextureFormatFeatureFlags::FILTERABLE)
            .union(TextureFormatFeatureFlags::BLENDABLE)
    );
    assert_eq!(
        enabled.allowed_usages,
        attachment_usages().union(TextureUsages::STORAGE_BINDING)
    );

    // Bgra8UnormSrgb is a separate table row and is not affected.
    let srgb_base = TextureFormat::Bgra8UnormSrgb
        .guaranteed_format_features(Features::empty(), none);
    let srgb_enabled = TextureFormat::Bgra8UnormSrgb.guaranteed_format_features(
        Features::empty(),
        none.with_bgra8unorm_storage(true),
    );
    assert_eq!(srgb_base, srgb_enabled);
    assert!(!srgb_enabled
        .allowed_usages
        .contains(TextureUsages::STORAGE_BINDING));
}

#[test]
fn float32_filterable_and_blendable_gates_are_independent() {
    let none = FormatFeatureToggles::none();
    let filterable = none.with_float32_filterable(true);
    let blendable = none.with_float32_blendable(true);
    let both = none.with_float32_filterable(true).with_float32_blendable(true);

    for format in [
        TextureFormat::R32Float,
        TextureFormat::Rg32Float,
        TextureFormat::Rgba32Float,
    ] {
        let base = format.guaranteed_format_features(Features::empty(), none);
        assert!(!base.flags.contains(TextureFormatFeatureFlags::FILTERABLE));
        assert!(!base.flags.contains(TextureFormatFeatureFlags::BLENDABLE));

        let with_filterable = format.guaranteed_format_features(Features::empty(), filterable);
        assert!(with_filterable.flags.contains(TextureFormatFeatureFlags::FILTERABLE));
        assert!(!with_filterable.flags.contains(TextureFormatFeatureFlags::BLENDABLE));
        assert_eq!(with_filterable.allowed_usages, base.allowed_usages);

        let with_blendable = format.guaranteed_format_features(Features::empty(), blendable);
        assert!(!with_blendable.flags.contains(TextureFormatFeatureFlags::FILTERABLE));
        assert!(with_blendable.flags.contains(TextureFormatFeatureFlags::BLENDABLE));
        assert_eq!(with_blendable.allowed_usages, base.allowed_usages);

        let with_both = format.guaranteed_format_features(Features::empty(), both);
        assert!(with_both.flags.contains(TextureFormatFeatureFlags::FILTERABLE));
        assert!(with_both.flags.contains(TextureFormatFeatureFlags::BLENDABLE));
        assert_eq!(with_both.allowed_usages, base.allowed_usages);

        // `sample_type` only follows FLOAT32_FILTERABLE.
        assert_eq!(
            format.sample_type(None, none),
            Some(TextureSampleType::Float { filterable: false })
        );
        assert_eq!(
            format.sample_type(None, filterable),
            Some(TextureSampleType::Float { filterable: true })
        );
        assert_eq!(
            format.sample_type(None, blendable),
            Some(TextureSampleType::Float { filterable: false })
        );
        assert_eq!(
            format.sample_type(None, both),
            Some(TextureSampleType::Float { filterable: true })
        );

        // `toggles` other than float32_filterable do not change sample_type.
        for toggles in [none, blendable] {
            assert_eq!(
                format.sample_type(None, toggles),
                Some(TextureSampleType::Float { filterable: false })
            );
        }
        // Nor do they change FILTERABLE / BLENDABLE of the other flag.
        let only_filter = format.guaranteed_format_features(
            Features::empty(),
            none.with_rg11b10ufloat_renderable(true)
                .with_bgra8unorm_storage(true)
                .with_float32_filterable(true),
        );
        assert_eq!(only_filter.flags, with_filterable.flags);
        let only_blend = format.guaranteed_format_features(
            Features::empty(),
            none.with_rg11b10ufloat_renderable(true)
                .with_bgra8unorm_storage(true)
                .with_float32_blendable(true),
        );
        assert_eq!(only_blend.flags, with_blendable.flags);
    }
}

#[test]
fn texture_atomic_gate_values() {
    let none = FormatFeatureToggles::none();
    for format in [TextureFormat::R32Uint, TextureFormat::R32Sint] {
        let base = format.guaranteed_format_features(Features::empty(), none);
        assert!(!base.flags.contains(TextureFormatFeatureFlags::STORAGE_ATOMIC));
        assert!(!base.allowed_usages.contains(TextureUsages::STORAGE_ATOMIC));
        let atomic = format.guaranteed_format_features(Features::TEXTURE_ATOMIC, none);
        assert_eq!(
            atomic.flags,
            base.flags.union(TextureFormatFeatureFlags::STORAGE_ATOMIC)
        );
        assert_eq!(
            atomic.allowed_usages,
            base.allowed_usages.union(TextureUsages::STORAGE_ATOMIC)
        );
    }

    // R64Uint: flags are s_ro_wo either way; atomic_64 adds
    // STORAGE_ATOMIC to both flags and usages.
    let base = TextureFormat::R64Uint.guaranteed_format_features(Features::empty(), none);
    assert_eq!(
        base.flags,
        TextureFormatFeatureFlags::STORAGE_READ_ONLY
            .union(TextureFormatFeatureFlags::STORAGE_WRITE_ONLY)
    );
    assert_eq!(
        base.allowed_usages,
        storage_usages().union(TextureUsages::TEXTURE_BINDING)
    );
    assert!(!base.allowed_usages.contains(TextureUsages::RENDER_ATTACHMENT));
    let atomic = TextureFormat::R64Uint.guaranteed_format_features(Features::TEXTURE_ATOMIC, none);
    assert_eq!(
        atomic.flags,
        base.flags.union(TextureFormatFeatureFlags::STORAGE_ATOMIC)
    );
    assert_eq!(
        atomic.allowed_usages,
        base.allowed_usages.union(TextureUsages::STORAGE_ATOMIC)
    );
}

// ---------------------------------------------------------------------------
// sample_type: golden and differential tables
// ---------------------------------------------------------------------------

#[test]
fn sample_type_golden_table_matches_all_formats_aspects_and_toggles() {
    let formats = TextureFormat::all_formats();
    assert_eq!(formats.len(), FORMAT_COUNT);
    let mut checked = 0usize;

    for format in formats {
        for aspect in ALL_ASPECTS {
            for mask in 0..TOGGLE_COMBINATIONS {
                let toggles = toggles_from_mask(mask);
                let actual = format.sample_type(aspect, toggles);
                let expected = expected_sample_type(format, aspect, toggles);
                assert_eq!(
                    actual, expected,
                    "sample_type {format:?} aspect={aspect:?} toggles={mask:04b}"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, FORMAT_COUNT * 7 * 16);
}

#[test]
fn sample_type_matches_wgpu_types_exhaustively() {
    let formats = TextureFormat::all_formats();
    assert_eq!(formats.len(), FORMAT_COUNT);
    let mut comparisons = 0usize;

    for format in formats {
        let oracle = common::upstream_format(format);
        for aspect in ALL_ASPECTS {
            let upstream_aspect = aspect.map(common::upstream_aspect);

            for mask in 0..TOGGLE_COMBINATIONS {
                let toggles = toggles_from_mask(mask);
                let ours = format.sample_type(aspect, toggles);
                let theirs = oracle.sample_type(
                    upstream_aspect,
                    Some(upstream_features(mask, false)),
                );
                assert_eq!(
                    ours.map(to_upstream_sample_type),
                    theirs,
                    "sample_type {format:?} aspect={aspect:?} toggles={mask:04b}"
                );
                comparisons += 1;
            }

            // Upstream `None` device features behaves like empty features:
            // FLOAT32_FILTERABLE off, everything else unaffected.
            let ours_none = format.sample_type(aspect, FormatFeatureToggles::none());
            let theirs_none = oracle.sample_type(upstream_aspect, None);
            let theirs_empty =
                oracle.sample_type(upstream_aspect, Some(up::Features::empty()));
            assert_eq!(theirs_none, theirs_empty);
            assert_eq!(
                ours_none.map(to_upstream_sample_type),
                theirs_none,
                "sample_type(None features) {format:?} aspect={aspect:?}"
            );

            // Non-FLOAT32_FILTERABLE features do not affect sample_type.
            for gate in [
                up::Features::TEXTURE_ATOMIC,
                up::Features::RG11B10UFLOAT_RENDERABLE,
                up::Features::BGRA8UNORM_STORAGE,
                up::Features::FLOAT32_BLENDABLE,
                up::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
            ] {
                let theirs_gated = oracle.sample_type(upstream_aspect, Some(gate));
                assert_eq!(
                    theirs_gated, theirs_none,
                    "upstream gate {gate:?} unexpectedly changed sample_type for {format:?}"
                );
            }
        }
    }
    assert_eq!(comparisons, FORMAT_COUNT * 7 * 16);
}

#[test]
fn sample_type_with_all_upstream_features_matches_toggle_mask() {
    // `Features::all()` carries FLOAT32_FILTERABLE and all other gates. The
    // port equivalent is FLOAT32_FILTERABLE plus any other toggle state (the
    // other toggles are irrelevant to sample_type).
    let upstream_all = up::Features::all();
    assert!(upstream_all.contains(up::Features::FLOAT32_FILTERABLE));

    for format in TextureFormat::all_formats() {
        let oracle = common::upstream_format(format);
        for aspect in ALL_ASPECTS {
            let upstream_aspect = aspect.map(common::upstream_aspect);
            let theirs = oracle.sample_type(upstream_aspect, Some(upstream_all));
            let ours = format.sample_type(
                aspect,
                FormatFeatureToggles::all(),
            );
            assert_eq!(
                ours.map(to_upstream_sample_type),
                theirs,
                "all-features sample_type {format:?} aspect={aspect:?}"
            );
            // Other toggles irrelevant: none + float32_filterable matches too.
            let ours_filter_only = format.sample_type(
                aspect,
                FormatFeatureToggles::none().with_float32_filterable(true),
            );
            assert_eq!(ours, ours_filter_only);
        }
    }
}

#[test]
fn sample_type_is_none_only_for_ambiguous_combined_or_multiplanar_aspects() {
    for format in TextureFormat::all_formats() {
        for aspect in ALL_ASPECTS {
            let actual = format.sample_type(aspect, FormatFeatureToggles::none());
            let expected_some = match format {
                TextureFormat::Depth24PlusStencil8 | TextureFormat::Depth32FloatStencil8 => {
                    matches!(
                        aspect,
                        Some(TextureAspect::DepthOnly) | Some(TextureAspect::StencilOnly)
                    )
                }
                TextureFormat::NV12 | TextureFormat::P010 => matches!(
                    aspect,
                    Some(TextureAspect::Plane0) | Some(TextureAspect::Plane1)
                ),
                _ => true,
            };
            assert_eq!(
                actual.is_some(),
                expected_some,
                "sample_type presence for {format:?} aspect={aspect:?}"
            );
        }
    }
}

#[test]
fn sample_type_combined_depth_stencil_and_plane_aspect_boundaries() {
    let toggles = FormatFeatureToggles::all();

    for format in [
        TextureFormat::Depth24PlusStencil8,
        TextureFormat::Depth32FloatStencil8,
    ] {
        // Ambiguous / unrelated aspects are unsupported.
        for aspect in [
            None,
            Some(TextureAspect::All),
            Some(TextureAspect::Plane0),
            Some(TextureAspect::Plane1),
            Some(TextureAspect::Plane2),
        ] {
            assert_eq!(format.sample_type(aspect, toggles), None);
        }
        assert_eq!(
            format.sample_type(Some(TextureAspect::DepthOnly), toggles),
            Some(TextureSampleType::Depth)
        );
        assert_eq!(
            format.sample_type(Some(TextureAspect::StencilOnly), toggles),
            Some(TextureSampleType::Uint)
        );
    }

    for format in [TextureFormat::NV12, TextureFormat::P010] {
        for aspect in [
            None,
            Some(TextureAspect::All),
            Some(TextureAspect::StencilOnly),
            Some(TextureAspect::DepthOnly),
            Some(TextureAspect::Plane2),
        ] {
            assert_eq!(format.sample_type(aspect, toggles), None);
        }
        for aspect in [Some(TextureAspect::Plane0), Some(TextureAspect::Plane1)] {
            assert_eq!(
                format.sample_type(aspect, toggles),
                Some(TextureSampleType::Float { filterable: false }),
                "multi-planar {format:?} aspect={aspect:?}"
            );
        }
    }

    // Depth-only and stencil-only formats have a sample type regardless of
    // the aspect argument (upstream ignores `aspect` for these).
    for format in [
        TextureFormat::Depth16Unorm,
        TextureFormat::Depth24Plus,
        TextureFormat::Depth32Float,
    ] {
        for aspect in ALL_ASPECTS {
            assert_eq!(
                format.sample_type(aspect, toggles),
                Some(TextureSampleType::Depth)
            );
        }
    }
    for aspect in ALL_ASPECTS {
        assert_eq!(
            TextureFormat::Stencil8.sample_type(aspect, toggles),
            Some(TextureSampleType::Uint)
        );
    }
}

#[test]
fn sample_type_ignores_aspect_for_single_aspect_formats() {
    for format in TextureFormat::all_formats() {
        if matches!(
            format,
            TextureFormat::Depth24PlusStencil8
                | TextureFormat::Depth32FloatStencil8
                | TextureFormat::NV12
                | TextureFormat::P010
        ) {
            continue;
        }
        for aspect in ALL_ASPECTS {
            for mask in 0..TOGGLE_COMBINATIONS {
                let toggles = toggles_from_mask(mask);
                assert_eq!(
                    format.sample_type(aspect, toggles),
                    format.sample_type(None, toggles),
                    "aspect should be ignored for {format:?} aspect={aspect:?} toggles={mask:04b}"
                );
            }
        }
    }
}

#[test]
fn sample_type_float32_filterable_toggle_only_affects_three_formats() {
    let none = FormatFeatureToggles::none();
    let filterable = none.with_float32_filterable(true);

    for format in TextureFormat::all_formats() {
        for aspect in ALL_ASPECTS {
            let base = format.sample_type(aspect, none);
            let with_filter = format.sample_type(aspect, filterable);
            if matches!(
                format,
                TextureFormat::R32Float | TextureFormat::Rg32Float | TextureFormat::Rgba32Float
            ) {
                assert_eq!(
                    base,
                    Some(TextureSampleType::Float { filterable: false })
                );
                assert_eq!(
                    with_filter,
                    Some(TextureSampleType::Float { filterable: true })
                );
            } else {
                assert_eq!(base, with_filter, "unexpected filterable change {format:?}");
            }

            // The other three toggles never change sample_type.
            for toggle_set in [
                none.with_rg11b10ufloat_renderable(true),
                none.with_bgra8unorm_storage(true),
                none.with_float32_blendable(true),
                none.with_rg11b10ufloat_renderable(true)
                    .with_bgra8unorm_storage(true)
                    .with_float32_blendable(true),
            ] {
                assert_eq!(base, format.sample_type(aspect, toggle_set));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public type shape / re-export sanity
// ---------------------------------------------------------------------------

#[test]
fn public_type_shapes_match_the_port_conventions() {
    // `sample_type` returns the shared bind-group sample type, also re-exported
    // by `format_features`; constructing `TextureFormatFeatures` still works
    // with just the existing flag types.
    let from_format_features: Option<wgpu_rattle::format_features::TextureSampleType> =
        TextureFormat::R8Unorm.sample_type(None, FormatFeatureToggles::none());
    assert_eq!(
        from_format_features,
        Some(TextureSampleType::Float { filterable: true })
    );
    let features = TextureFormat::R8Unorm
        .guaranteed_format_features(Features::empty(), FormatFeatureToggles::none());
    let rebuilt = TextureFormatFeatures {
        allowed_usages: features.allowed_usages,
        flags: features.flags,
    };
    assert_eq!(features, rebuilt);

    // Defaults: toggles none is the feature-empty baseline and all is the
    // full-gates configuration.
    assert_eq!(
        TextureFormat::Rg11b10Ufloat
            .guaranteed_format_features(Features::empty(), FormatFeatureToggles::default())
            .allowed_usages,
        basic_usages()
    );
    assert_eq!(
        TextureFormat::Rg11b10Ufloat
            .guaranteed_format_features(Features::empty(), FormatFeatureToggles::all())
            .allowed_usages,
        attachment_usages()
    );
}
