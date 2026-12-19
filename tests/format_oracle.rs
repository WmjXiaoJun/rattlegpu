//! Differential tests for the Rattle `TextureFormat` metadata port.
//!
//! `wgpu-types` 31.0.1 (the pinned upstream commit) is the oracle. Every
//! format returned by `TextureFormat::all_formats()` is converted to the
//! upstream enum through an exhaustive match helper, and each metadata helper
//! in `src/format.rs` is compared against its upstream counterpart.

use wgpu_rattle::extent::Extent3d;
use wgpu_rattle::flags::{Features, TextureFormatFeatureFlags, TextureUsages};
use wgpu_rattle::format::{
    AstcBlock, AstcChannel, TextureAspect, TextureChannel, TextureFormat, TextureFormatFeatures,
};

use wgpu_types as up;

/// Pinned upstream shape: 76 non-ASTC variants plus 14 ASTC block sizes times
/// 3 ASTC channels = 118 values. This is a compile-time property of the
/// oracle version, not something read from a `Default` value.
const EXPECTED_FORMAT_COUNT: usize = 118;
const EXPECTED_NON_ASTC_COUNT: usize = 76;
const EXPECTED_ASTC_COUNT: usize = 14 * 3;

const ALL_ASPECTS: [TextureAspect; 6] = [
    TextureAspect::All,
    TextureAspect::StencilOnly,
    TextureAspect::DepthOnly,
    TextureAspect::Plane0,
    TextureAspect::Plane1,
    TextureAspect::Plane2,
];

const ALL_ASTC_BLOCKS: [AstcBlock; 14] = [
    AstcBlock::B4x4,
    AstcBlock::B5x4,
    AstcBlock::B5x5,
    AstcBlock::B6x5,
    AstcBlock::B6x6,
    AstcBlock::B8x5,
    AstcBlock::B8x6,
    AstcBlock::B8x8,
    AstcBlock::B10x5,
    AstcBlock::B10x6,
    AstcBlock::B10x8,
    AstcBlock::B10x10,
    AstcBlock::B12x10,
    AstcBlock::B12x12,
];

const ALL_ASTC_CHANNELS: [AstcChannel; 3] =
    [AstcChannel::Unorm, AstcChannel::UnormSrgb, AstcChannel::Hdr];

fn aspect_to_upstream(aspect: TextureAspect) -> up::TextureAspect {
    match aspect {
        TextureAspect::All => up::TextureAspect::All,
        TextureAspect::StencilOnly => up::TextureAspect::StencilOnly,
        TextureAspect::DepthOnly => up::TextureAspect::DepthOnly,
        TextureAspect::Plane0 => up::TextureAspect::Plane0,
        TextureAspect::Plane1 => up::TextureAspect::Plane1,
        TextureAspect::Plane2 => up::TextureAspect::Plane2,
    }
}

fn astc_block_to_upstream(block: AstcBlock) -> up::AstcBlock {
    match block {
        AstcBlock::B4x4 => up::AstcBlock::B4x4,
        AstcBlock::B5x4 => up::AstcBlock::B5x4,
        AstcBlock::B5x5 => up::AstcBlock::B5x5,
        AstcBlock::B6x5 => up::AstcBlock::B6x5,
        AstcBlock::B6x6 => up::AstcBlock::B6x6,
        AstcBlock::B8x5 => up::AstcBlock::B8x5,
        AstcBlock::B8x6 => up::AstcBlock::B8x6,
        AstcBlock::B8x8 => up::AstcBlock::B8x8,
        AstcBlock::B10x5 => up::AstcBlock::B10x5,
        AstcBlock::B10x6 => up::AstcBlock::B10x6,
        AstcBlock::B10x8 => up::AstcBlock::B10x8,
        AstcBlock::B10x10 => up::AstcBlock::B10x10,
        AstcBlock::B12x10 => up::AstcBlock::B12x10,
        AstcBlock::B12x12 => up::AstcBlock::B12x12,
    }
}

fn astc_channel_to_upstream(channel: AstcChannel) -> up::AstcChannel {
    match channel {
        AstcChannel::Unorm => up::AstcChannel::Unorm,
        AstcChannel::UnormSrgb => up::AstcChannel::UnormSrgb,
        AstcChannel::Hdr => up::AstcChannel::Hdr,
    }
}

/// Exhaustive conversion from the port's enum to the oracle's.
///
/// The match is deliberately wildcard-free: adding a variant to
/// `TextureFormat` without teaching the oracle about it fails to compile.
fn to_upstream(format: TextureFormat) -> up::TextureFormat {
    match format {
        TextureFormat::R8Unorm => up::TextureFormat::R8Unorm,
        TextureFormat::R8Snorm => up::TextureFormat::R8Snorm,
        TextureFormat::R8Uint => up::TextureFormat::R8Uint,
        TextureFormat::R8Sint => up::TextureFormat::R8Sint,
        TextureFormat::R16Uint => up::TextureFormat::R16Uint,
        TextureFormat::R16Sint => up::TextureFormat::R16Sint,
        TextureFormat::R16Unorm => up::TextureFormat::R16Unorm,
        TextureFormat::R16Snorm => up::TextureFormat::R16Snorm,
        TextureFormat::R16Float => up::TextureFormat::R16Float,
        TextureFormat::Rg8Unorm => up::TextureFormat::Rg8Unorm,
        TextureFormat::Rg8Snorm => up::TextureFormat::Rg8Snorm,
        TextureFormat::Rg8Uint => up::TextureFormat::Rg8Uint,
        TextureFormat::Rg8Sint => up::TextureFormat::Rg8Sint,
        TextureFormat::R32Uint => up::TextureFormat::R32Uint,
        TextureFormat::R32Sint => up::TextureFormat::R32Sint,
        TextureFormat::R32Float => up::TextureFormat::R32Float,
        TextureFormat::Rg16Uint => up::TextureFormat::Rg16Uint,
        TextureFormat::Rg16Sint => up::TextureFormat::Rg16Sint,
        TextureFormat::Rg16Unorm => up::TextureFormat::Rg16Unorm,
        TextureFormat::Rg16Snorm => up::TextureFormat::Rg16Snorm,
        TextureFormat::Rg16Float => up::TextureFormat::Rg16Float,
        TextureFormat::Rgba8Unorm => up::TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8UnormSrgb => up::TextureFormat::Rgba8UnormSrgb,
        TextureFormat::Rgba8Snorm => up::TextureFormat::Rgba8Snorm,
        TextureFormat::Rgba8Uint => up::TextureFormat::Rgba8Uint,
        TextureFormat::Rgba8Sint => up::TextureFormat::Rgba8Sint,
        TextureFormat::Bgra8Unorm => up::TextureFormat::Bgra8Unorm,
        TextureFormat::Bgra8UnormSrgb => up::TextureFormat::Bgra8UnormSrgb,
        TextureFormat::Rgb9e5Ufloat => up::TextureFormat::Rgb9e5Ufloat,
        TextureFormat::Rgb10a2Uint => up::TextureFormat::Rgb10a2Uint,
        TextureFormat::Rgb10a2Unorm => up::TextureFormat::Rgb10a2Unorm,
        TextureFormat::Rg11b10Ufloat => up::TextureFormat::Rg11b10Ufloat,
        TextureFormat::R64Uint => up::TextureFormat::R64Uint,
        TextureFormat::Rg32Uint => up::TextureFormat::Rg32Uint,
        TextureFormat::Rg32Sint => up::TextureFormat::Rg32Sint,
        TextureFormat::Rg32Float => up::TextureFormat::Rg32Float,
        TextureFormat::Rgba16Uint => up::TextureFormat::Rgba16Uint,
        TextureFormat::Rgba16Sint => up::TextureFormat::Rgba16Sint,
        TextureFormat::Rgba16Unorm => up::TextureFormat::Rgba16Unorm,
        TextureFormat::Rgba16Snorm => up::TextureFormat::Rgba16Snorm,
        TextureFormat::Rgba16Float => up::TextureFormat::Rgba16Float,
        TextureFormat::Rgba32Uint => up::TextureFormat::Rgba32Uint,
        TextureFormat::Rgba32Sint => up::TextureFormat::Rgba32Sint,
        TextureFormat::Rgba32Float => up::TextureFormat::Rgba32Float,
        TextureFormat::Stencil8 => up::TextureFormat::Stencil8,
        TextureFormat::Depth16Unorm => up::TextureFormat::Depth16Unorm,
        TextureFormat::Depth24Plus => up::TextureFormat::Depth24Plus,
        TextureFormat::Depth24PlusStencil8 => up::TextureFormat::Depth24PlusStencil8,
        TextureFormat::Depth32Float => up::TextureFormat::Depth32Float,
        TextureFormat::Depth32FloatStencil8 => up::TextureFormat::Depth32FloatStencil8,
        TextureFormat::NV12 => up::TextureFormat::NV12,
        TextureFormat::P010 => up::TextureFormat::P010,
        TextureFormat::Bc1RgbaUnorm => up::TextureFormat::Bc1RgbaUnorm,
        TextureFormat::Bc1RgbaUnormSrgb => up::TextureFormat::Bc1RgbaUnormSrgb,
        TextureFormat::Bc2RgbaUnorm => up::TextureFormat::Bc2RgbaUnorm,
        TextureFormat::Bc2RgbaUnormSrgb => up::TextureFormat::Bc2RgbaUnormSrgb,
        TextureFormat::Bc3RgbaUnorm => up::TextureFormat::Bc3RgbaUnorm,
        TextureFormat::Bc3RgbaUnormSrgb => up::TextureFormat::Bc3RgbaUnormSrgb,
        TextureFormat::Bc4RUnorm => up::TextureFormat::Bc4RUnorm,
        TextureFormat::Bc4RSnorm => up::TextureFormat::Bc4RSnorm,
        TextureFormat::Bc5RgUnorm => up::TextureFormat::Bc5RgUnorm,
        TextureFormat::Bc5RgSnorm => up::TextureFormat::Bc5RgSnorm,
        TextureFormat::Bc6hRgbUfloat => up::TextureFormat::Bc6hRgbUfloat,
        TextureFormat::Bc6hRgbFloat => up::TextureFormat::Bc6hRgbFloat,
        TextureFormat::Bc7RgbaUnorm => up::TextureFormat::Bc7RgbaUnorm,
        TextureFormat::Bc7RgbaUnormSrgb => up::TextureFormat::Bc7RgbaUnormSrgb,
        TextureFormat::Etc2Rgb8Unorm => up::TextureFormat::Etc2Rgb8Unorm,
        TextureFormat::Etc2Rgb8UnormSrgb => up::TextureFormat::Etc2Rgb8UnormSrgb,
        TextureFormat::Etc2Rgb8A1Unorm => up::TextureFormat::Etc2Rgb8A1Unorm,
        TextureFormat::Etc2Rgb8A1UnormSrgb => up::TextureFormat::Etc2Rgb8A1UnormSrgb,
        TextureFormat::Etc2Rgba8Unorm => up::TextureFormat::Etc2Rgba8Unorm,
        TextureFormat::Etc2Rgba8UnormSrgb => up::TextureFormat::Etc2Rgba8UnormSrgb,
        TextureFormat::EacR11Unorm => up::TextureFormat::EacR11Unorm,
        TextureFormat::EacR11Snorm => up::TextureFormat::EacR11Snorm,
        TextureFormat::EacRg11Unorm => up::TextureFormat::EacRg11Unorm,
        TextureFormat::EacRg11Snorm => up::TextureFormat::EacRg11Snorm,
        TextureFormat::Astc { block, channel } => up::TextureFormat::Astc {
            block: astc_block_to_upstream(block),
            channel: astc_channel_to_upstream(channel),
        },
    }
}

/// Maps an upstream `required_features()` result into the port's `Features`.
///
/// Also asserts that every upstream feature bit returned is one the mapping
/// knows about, so a newly added upstream feature cannot slip through as
/// "expected empty".
fn expected_required_features(upstream: up::Features) -> Features {
    let pairs: [(up::Features, Features); 9] = [
        (
            up::Features::TEXTURE_FORMAT_16BIT_NORM,
            Features::TEXTURE_FORMAT_16BIT_NORM,
        ),
        (
            up::Features::TEXTURE_COMPRESSION_ASTC_HDR,
            Features::TEXTURE_COMPRESSION_ASTC_HDR,
        ),
        (
            up::Features::TEXTURE_COMPRESSION_ASTC,
            Features::TEXTURE_COMPRESSION_ASTC,
        ),
        (
            up::Features::TEXTURE_COMPRESSION_BC,
            Features::TEXTURE_COMPRESSION_BC,
        ),
        (
            up::Features::TEXTURE_COMPRESSION_ETC2,
            Features::TEXTURE_COMPRESSION_ETC2,
        ),
        (
            up::Features::TEXTURE_FORMAT_NV12,
            Features::TEXTURE_FORMAT_NV12,
        ),
        (
            up::Features::TEXTURE_FORMAT_P010,
            Features::TEXTURE_FORMAT_P010,
        ),
        (
            up::Features::TEXTURE_INT64_ATOMIC,
            Features::TEXTURE_INT64_ATOMIC,
        ),
        (
            up::Features::DEPTH32FLOAT_STENCIL8,
            Features::DEPTH32FLOAT_STENCIL8,
        ),
    ];

    let mut expected = Features::empty();
    let mut covered = up::Features::empty();
    for (upstream_flag, local_flag) in pairs {
        if upstream.contains(upstream_flag) {
            expected = expected.union(local_flag);
            covered = covered | upstream_flag;
        }
    }
    assert_eq!(
        covered, upstream,
        "upstream required a feature outside the local mapping"
    );
    expected
}

fn sample_extents() -> Vec<Extent3d> {
    vec![
        Extent3d {
            width: 0,
            height: 0,
            depth_or_array_layers: 0,
        },
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        Extent3d {
            width: 2,
            height: 3,
            depth_or_array_layers: 1,
        },
        Extent3d {
            width: 5,
            height: 7,
            depth_or_array_layers: 3,
        },
        Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 2,
        },
        Extent3d {
            width: 13,
            height: 9,
            depth_or_array_layers: 4,
        },
        Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 2,
        },
        Extent3d {
            width: 17,
            height: 31,
            depth_or_array_layers: 5,
        },
        Extent3d {
            width: 32,
            height: 1,
            depth_or_array_layers: 6,
        },
        Extent3d {
            width: 1,
            height: 32,
            depth_or_array_layers: 1,
        },
        Extent3d {
            width: 64,
            height: 65,
            depth_or_array_layers: 3,
        },
        Extent3d {
            width: 1024,
            height: 512,
            depth_or_array_layers: 1,
        },
    ]
}

#[test]
fn all_formats_is_complete_unique_and_round_trips_distinctly() {
    let formats = TextureFormat::all_formats();
    assert_eq!(
        formats.len(),
        EXPECTED_FORMAT_COUNT,
        "all_formats must contain 76 non-ASTC variants + 14*3 ASTC combinations"
    );

    // No duplicate local values, checked without relying on any Default impl.
    for i in 0..formats.len() {
        for j in (i + 1)..formats.len() {
            assert_ne!(
                formats[i], formats[j],
                "all_formats has a duplicate at indices {} and {}: {:?}",
                i, j, formats[i]
            );
        }
    }

    let mut non_astc = 0usize;
    let mut astc = 0usize;
    for format in &formats {
        match format {
            TextureFormat::Astc { .. } => astc += 1,
            _ => non_astc += 1,
        }
    }
    assert_eq!(non_astc, EXPECTED_NON_ASTC_COUNT);
    assert_eq!(astc, EXPECTED_ASTC_COUNT);

    // Every ASTC block/channel combination is present.
    for block in ALL_ASTC_BLOCKS {
        for channel in ALL_ASTC_CHANNELS {
            let wanted = TextureFormat::Astc { block, channel };
            assert!(
                formats.contains(&wanted),
                "all_formats is missing {:?}",
                wanted
            );
        }
    }

    // The exhaustive conversion is injective onto 118 distinct upstream
    // values, so no upstream variant can be missing or aliased.
    let mut upstream_seen: Vec<up::TextureFormat> = Vec::new();
    for format in &formats {
        let converted = to_upstream(*format);
        assert!(
            !upstream_seen.contains(&converted),
            "two port formats map to the same upstream format: {:?}",
            converted
        );
        upstream_seen.push(converted);
    }
    assert_eq!(upstream_seen.len(), EXPECTED_FORMAT_COUNT);
}

#[test]
fn metadata_matches_upstream_for_every_format() {
    let extents = sample_extents();
    let combined_formats = [
        TextureFormat::Depth24PlusStencil8,
        TextureFormat::Depth32FloatStencil8,
    ];

    for format in TextureFormat::all_formats() {
        let up_format = to_upstream(format);
        let label = format!("{:?}", format);

        assert_eq!(
            format.block_dimensions(),
            up_format.block_dimensions(),
            "block_dimensions for {label}"
        );
        assert_eq!(
            format.size_multiple_requirement(),
            up_format.size_multiple_requirement(),
            "size_multiple_requirement for {label}"
        );
        assert_eq!(
            format.is_compressed(),
            up_format.is_compressed(),
            "is_compressed for {label}"
        );
        assert_eq!(
            format.is_depth_stencil_format(),
            up_format.is_depth_stencil_format(),
            "is_depth_stencil_format for {label}"
        );
        assert_eq!(
            format.is_combined_depth_stencil_format(),
            up_format.is_combined_depth_stencil_format(),
            "is_combined_depth_stencil_format for {label}"
        );
        assert_eq!(
            format.has_color_aspect(),
            up_format.has_color_aspect(),
            "has_color_aspect for {label}"
        );
        assert_eq!(
            format.has_depth_aspect(),
            up_format.has_depth_aspect(),
            "has_depth_aspect for {label}"
        );
        assert_eq!(
            format.has_stencil_aspect(),
            up_format.has_stencil_aspect(),
            "has_stencil_aspect for {label}"
        );
        assert_eq!(
            format.is_multi_planar_format(),
            up_format.is_multi_planar_format(),
            "is_multi_planar_format for {label}"
        );
        assert_eq!(
            format.planes(),
            up_format.planes(),
            "planes for {label}"
        );
        assert_eq!(
            format.channels().bits(),
            up_format.channels().bits(),
            "channels for {label}"
        );

        // block_copy_size for the absent aspect and every explicit aspect.
        let aspect_options = [
            None,
            Some(TextureAspect::All),
            Some(TextureAspect::StencilOnly),
            Some(TextureAspect::DepthOnly),
            Some(TextureAspect::Plane0),
            Some(TextureAspect::Plane1),
            Some(TextureAspect::Plane2),
        ];
        for aspect in aspect_options {
            let up_aspect = aspect.map(aspect_to_upstream);
            assert_eq!(
                format.block_copy_size(aspect),
                up_format.block_copy_size(up_aspect),
                "block_copy_size({aspect:?}) for {label}"
            );
        }

        // subsampling_factors: compare upstream-defined cases only (upstream
        // panics for a missing plane on a multi-planar format).
        if up_format.is_multi_planar_format() {
            for plane in [Some(0u32), Some(1u32)] {
                assert_eq!(
                    format.subsampling_factors(plane),
                    up_format.subsampling_factors(plane),
                    "subsampling_factors({plane:?}) for {label}"
                );
            }
        } else {
            for plane in [None, Some(0u32), Some(1u32), Some(2u32), Some(3u32)] {
                assert_eq!(
                    format.subsampling_factors(plane),
                    up_format.subsampling_factors(plane),
                    "subsampling_factors({plane:?}) for {label}"
                );
            }
        }

        // View-format resolution for every aspect.
        for aspect in ALL_ASPECTS {
            let up_aspect = aspect_to_upstream(aspect);
            assert_eq!(
                format.aspect_specific_format(aspect).map(to_upstream),
                up_format.aspect_specific_format(up_aspect),
                "aspect_specific_format({aspect:?}) for {label}"
            );
        }

        // Depth/stencil component classification against combined formats.
        for combined in combined_formats {
            assert_eq!(
                format.is_depth_stencil_component(combined),
                up_format.is_depth_stencil_component(to_upstream(combined)),
                "is_depth_stencil_component({combined:?}) for {label}"
            );
        }

        // sRGB suffix pairs.
        assert_eq!(
            to_upstream(format.remove_srgb_suffix()),
            up_format.remove_srgb_suffix(),
            "remove_srgb_suffix for {label}"
        );
        assert_eq!(
            to_upstream(format.add_srgb_suffix()),
            up_format.add_srgb_suffix(),
            "add_srgb_suffix for {label}"
        );
        assert_eq!(
            format.has_srgb_suffix(),
            up_format.has_srgb_suffix(),
            "has_srgb_suffix for {label}"
        );

        // Feature requirements, including upstream's equality-based is_bcn /
        // is_astc predicates.
        let upstream_required = up_format.required_features();
        let expected = expected_required_features(upstream_required);
        assert_eq!(
            format.required_features().bits(),
            expected.bits(),
            "required_features for {label}"
        );
        assert_eq!(
            format.is_bcn(),
            upstream_required == up::Features::TEXTURE_COMPRESSION_BC,
            "is_bcn for {label}"
        );
        assert_eq!(
            format.is_astc(),
            upstream_required == up::Features::TEXTURE_COMPRESSION_ASTC
                || upstream_required == up::Features::TEXTURE_COMPRESSION_ASTC_HDR,
            "is_astc for {label}"
        );

        // Footprint across extents that exercise block rounding, non-square
        // blocks, depth layers and zero extents.
        for extent in &extents {
            let up_extent = up::Extent3d {
                width: extent.width,
                height: extent.height,
                depth_or_array_layers: extent.depth_or_array_layers,
            };
            assert_eq!(
                format.theoretical_memory_footprint(*extent),
                up_format.theoretical_memory_footprint(up_extent),
                "theoretical_memory_footprint({extent:?}) for {label}"
            );
        }
    }
}

#[test]
fn texture_aspect_plane_conversion_matches_upstream() {
    for aspect in ALL_ASPECTS {
        assert_eq!(
            aspect.to_plane(),
            aspect_to_upstream(aspect).to_plane(),
            "to_plane for {aspect:?}"
        );
    }
    for plane in 0u32..8 {
        assert_eq!(
            TextureAspect::from_plane(plane).map(aspect_to_upstream),
            up::TextureAspect::from_plane(plane),
            "from_plane({plane})"
        );
    }
    assert_eq!(TextureAspect::default(), TextureAspect::All);
}

#[test]
fn texture_channel_bits_and_constants_match_upstream() {
    let pairs: [(TextureChannel, up::TextureChannel); 16] = [
        (TextureChannel::RED, up::TextureChannel::RED),
        (TextureChannel::GREEN, up::TextureChannel::GREEN),
        (TextureChannel::BLUE, up::TextureChannel::BLUE),
        (TextureChannel::ALPHA, up::TextureChannel::ALPHA),
        (TextureChannel::STENCIL, up::TextureChannel::STENCIL),
        (TextureChannel::DEPTH, up::TextureChannel::DEPTH),
        (TextureChannel::LUMINANCE, up::TextureChannel::LUMINANCE),
        (
            TextureChannel::CHROMINANCE_BLUE,
            up::TextureChannel::CHROMINANCE_BLUE,
        ),
        (
            TextureChannel::CHROMINANCE_RED,
            up::TextureChannel::CHROMINANCE_RED,
        ),
        (TextureChannel::RG, up::TextureChannel::RG),
        (TextureChannel::RGB, up::TextureChannel::RGB),
        (TextureChannel::RGBA, up::TextureChannel::RGBA),
        (
            TextureChannel::DEPTH_STENCIL,
            up::TextureChannel::DEPTH_STENCIL,
        ),
        (
            TextureChannel::LUMINANCE_CHROMINANCE,
            up::TextureChannel::LUMINANCE_CHROMINANCE,
        ),
        (TextureChannel::empty(), up::TextureChannel::empty()),
        (TextureChannel::all(), up::TextureChannel::all()),
    ];
    for (ours, theirs) in pairs {
        assert_eq!(ours.bits(), theirs.bits());
    }

    assert_eq!(TextureChannel::from_bits(TextureChannel::KNOWN.bits()), Some(TextureChannel::KNOWN));
    assert_eq!(TextureChannel::from_bits(0xffff), None);
    assert_eq!(
        TextureChannel::from_bits_truncate(0xffff),
        TextureChannel::KNOWN
    );
    assert!(TextureChannel::empty().is_empty());
    assert!(!TextureChannel::RGBA.is_empty());

    let rg = TextureChannel::RED.union(TextureChannel::GREEN);
    assert_eq!(rg, TextureChannel::RG);
    assert!(rg.contains(TextureChannel::RED));
    assert!(!rg.contains(TextureChannel::BLUE));
    assert!(rg.intersects(TextureChannel::GREEN));
    assert!(!rg.intersects(TextureChannel::BLUE));
    assert_eq!(
        TextureChannel::RGBA.intersection(TextureChannel::RG),
        TextureChannel::RG
    );
    assert_eq!(
        TextureChannel::RGBA.difference(TextureChannel::RED),
        TextureChannel::GREEN.union(TextureChannel::BLUE).union(TextureChannel::ALPHA)
    );
}

#[test]
fn subsampling_factors_is_total_for_invalid_planes() {
    // Upstream panics for these inputs; the port documents (1, 1) instead.
    for format in [TextureFormat::NV12, TextureFormat::P010] {
        assert_eq!(format.subsampling_factors(None), (1, 1));
        assert_eq!(format.subsampling_factors(Some(2)), (1, 1));
        assert_eq!(format.subsampling_factors(Some(u32::MAX)), (1, 1));
    }
}

#[test]
fn format_features_struct_is_constructible_from_port_flags() {
    let features = TextureFormatFeatures {
        allowed_usages: TextureUsages::COPY_SRC.union(TextureUsages::TEXTURE_BINDING),
        flags: TextureFormatFeatureFlags::FILTERABLE
            .union(TextureFormatFeatureFlags::MULTISAMPLE_X4),
    };
    let copied = features;
    assert_eq!(copied, features);
    assert!(features.allowed_usages.contains(TextureUsages::COPY_SRC));
    assert!(
        features
            .allowed_usages
            .contains(TextureUsages::TEXTURE_BINDING)
    );
    assert!(!features.allowed_usages.contains(TextureUsages::COPY_DST));
    assert!(features.flags.contains(TextureFormatFeatureFlags::FILTERABLE));
    assert!(
        features
            .flags
            .contains(TextureFormatFeatureFlags::MULTISAMPLE_X4)
    );
    let empty = TextureFormatFeatures::default();
    assert!(empty.allowed_usages.is_empty());
    assert!(empty.flags.is_empty());
}
