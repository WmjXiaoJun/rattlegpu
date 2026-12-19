//! Differential and vector tests for the buffer<->texture copy port.
//!
//! The oracle is the crates.io `wgpu-types` 31.0.1 crate, which is only a
//! dev-dependency: the Rattle port itself does not depend on it. Every helper
//! in `wgpu_rattle::copy` is checked against the upstream implementation or
//! against literal vectors ported from upstream's `transfers.rs` tests.
//!
//! The one deliberate behavioral difference is that upstream
//! `get_buffer_texture_copy_info` panics (`block_copy_size(...).unwrap()`) for
//! formats/aspects that have no texel block copy size. The port returns
//! `BufferTextureCopyInfoError::UnsupportedFormatAspect` instead; those cases
//! are tested separately and are never fed to the upstream oracle (which would
//! panic).

use wgpu_rattle::copy::{
    validate_linear_texture_data, validate_texture_copy_dst_format,
    validate_texture_copy_src_format, validate_texture_buffer_copy, BufferTextureCopyInfo,
    BufferTextureCopyInfoError, CopySide, TexelCopyBufferLayout, TransferError,
};
use wgpu_rattle::extent::Extent3d;
use wgpu_rattle::flags::Features;
use wgpu_rattle::format::{AstcBlock, AstcChannel, TextureAspect, TextureFormat};

use wgpu_types::{
    BufferTextureCopyInfo as UpInfo, BufferTextureCopyInfoError as UpInfoError,
    Extent3d as UpExtent3d, TexelCopyBufferLayout as UpLayout, TextureAspect as UpAspect,
    TextureFormat as UpFormat,
};

// ---------------------------------------------------------------------------
// Translation helpers between the port and the upstream oracle
// ---------------------------------------------------------------------------

fn upstream_astc_block(block: AstcBlock) -> wgpu_types::AstcBlock {
    match block {
        AstcBlock::B4x4 => wgpu_types::AstcBlock::B4x4,
        AstcBlock::B5x4 => wgpu_types::AstcBlock::B5x4,
        AstcBlock::B5x5 => wgpu_types::AstcBlock::B5x5,
        AstcBlock::B6x5 => wgpu_types::AstcBlock::B6x5,
        AstcBlock::B6x6 => wgpu_types::AstcBlock::B6x6,
        AstcBlock::B8x5 => wgpu_types::AstcBlock::B8x5,
        AstcBlock::B8x6 => wgpu_types::AstcBlock::B8x6,
        AstcBlock::B8x8 => wgpu_types::AstcBlock::B8x8,
        AstcBlock::B10x5 => wgpu_types::AstcBlock::B10x5,
        AstcBlock::B10x6 => wgpu_types::AstcBlock::B10x6,
        AstcBlock::B10x8 => wgpu_types::AstcBlock::B10x8,
        AstcBlock::B10x10 => wgpu_types::AstcBlock::B10x10,
        AstcBlock::B12x10 => wgpu_types::AstcBlock::B12x10,
        AstcBlock::B12x12 => wgpu_types::AstcBlock::B12x12,
    }
}

fn upstream_astc_channel(channel: AstcChannel) -> wgpu_types::AstcChannel {
    match channel {
        AstcChannel::Unorm => wgpu_types::AstcChannel::Unorm,
        AstcChannel::UnormSrgb => wgpu_types::AstcChannel::UnormSrgb,
        AstcChannel::Hdr => wgpu_types::AstcChannel::Hdr,
    }
}

/// Translate one of the port's `TextureFormat`s into the upstream enum.
///
/// The macro lists every non-ASTC variant so the compiler forces us to update
/// this mapping if the format port ever grows a new variant.
fn upstream_format(format: TextureFormat) -> UpFormat {
    macro_rules! map_plain_formats {
        ($($variant:ident),* $(,)?) => {
            match format {
                $(TextureFormat::$variant => UpFormat::$variant,)*
                TextureFormat::Astc { block, channel } => UpFormat::Astc {
                    block: upstream_astc_block(block),
                    channel: upstream_astc_channel(channel),
                },
            }
        };
    }
    map_plain_formats![
        R8Unorm,
        R8Snorm,
        R8Uint,
        R8Sint,
        R16Uint,
        R16Sint,
        R16Unorm,
        R16Snorm,
        R16Float,
        Rg8Unorm,
        Rg8Snorm,
        Rg8Uint,
        Rg8Sint,
        R32Uint,
        R32Sint,
        R32Float,
        Rg16Uint,
        Rg16Sint,
        Rg16Unorm,
        Rg16Snorm,
        Rg16Float,
        Rgba8Unorm,
        Rgba8UnormSrgb,
        Rgba8Snorm,
        Rgba8Uint,
        Rgba8Sint,
        Bgra8Unorm,
        Bgra8UnormSrgb,
        Rgb9e5Ufloat,
        Rgb10a2Uint,
        Rgb10a2Unorm,
        Rg11b10Ufloat,
        R64Uint,
        Rg32Uint,
        Rg32Sint,
        Rg32Float,
        Rgba16Uint,
        Rgba16Sint,
        Rgba16Unorm,
        Rgba16Snorm,
        Rgba16Float,
        Rgba32Uint,
        Rgba32Sint,
        Rgba32Float,
        Stencil8,
        Depth16Unorm,
        Depth24Plus,
        Depth24PlusStencil8,
        Depth32Float,
        Depth32FloatStencil8,
        NV12,
        P010,
        Bc1RgbaUnorm,
        Bc1RgbaUnormSrgb,
        Bc2RgbaUnorm,
        Bc2RgbaUnormSrgb,
        Bc3RgbaUnorm,
        Bc3RgbaUnormSrgb,
        Bc4RUnorm,
        Bc4RSnorm,
        Bc5RgUnorm,
        Bc5RgSnorm,
        Bc6hRgbUfloat,
        Bc6hRgbFloat,
        Bc7RgbaUnorm,
        Bc7RgbaUnormSrgb,
        Etc2Rgb8Unorm,
        Etc2Rgb8UnormSrgb,
        Etc2Rgb8A1Unorm,
        Etc2Rgb8A1UnormSrgb,
        Etc2Rgba8Unorm,
        Etc2Rgba8UnormSrgb,
        EacR11Unorm,
        EacR11Snorm,
        EacRg11Unorm,
        EacRg11Snorm,
    ]
}

fn all_format_pairs() -> Vec<(TextureFormat, UpFormat)> {
    let ours = TextureFormat::all_formats();
    // 76 non-ASTC variants plus 14 blocks * 3 channels = 118 formats.
    assert_eq!(
        ours.len(),
        118,
        "format port should expose every upstream format exactly once"
    );
    let mut pairs = Vec::with_capacity(ours.len());
    for format in ours {
        pairs.push((format, upstream_format(format)));
    }
    pairs
}

fn aspect_pairs() -> [(TextureAspect, UpAspect); 6] {
    [
        (TextureAspect::All, UpAspect::All),
        (TextureAspect::StencilOnly, UpAspect::StencilOnly),
        (TextureAspect::DepthOnly, UpAspect::DepthOnly),
        (TextureAspect::Plane0, UpAspect::Plane0),
        (TextureAspect::Plane1, UpAspect::Plane1),
        (TextureAspect::Plane2, UpAspect::Plane2),
    ]
}

fn upstream_aspect(aspect: TextureAspect) -> UpAspect {
    match aspect {
        TextureAspect::All => UpAspect::All,
        TextureAspect::StencilOnly => UpAspect::StencilOnly,
        TextureAspect::DepthOnly => UpAspect::DepthOnly,
        TextureAspect::Plane0 => UpAspect::Plane0,
        TextureAspect::Plane1 => UpAspect::Plane1,
        TextureAspect::Plane2 => UpAspect::Plane2,
    }
}

fn to_up_layout(layout: &TexelCopyBufferLayout) -> UpLayout {
    UpLayout {
        offset: layout.offset,
        bytes_per_row: layout.bytes_per_row,
        rows_per_image: layout.rows_per_image,
    }
}

fn to_up_extent(extent: &Extent3d) -> UpExtent3d {
    UpExtent3d {
        width: extent.width,
        height: extent.height,
        depth_or_array_layers: extent.depth_or_array_layers,
    }
}

fn to_up_info(info: &BufferTextureCopyInfo) -> UpInfo {
    UpInfo {
        copy_width: info.copy_width,
        copy_height: info.copy_height,
        depth_or_array_layers: info.depth_or_array_layers,
        offset: info.offset,
        block_size_bytes: info.block_size_bytes,
        block_width_texels: info.block_width_texels,
        block_height_texels: info.block_height_texels,
        width_blocks: info.width_blocks,
        height_blocks: info.height_blocks,
        row_bytes_dense: info.row_bytes_dense,
        row_stride_bytes: info.row_stride_bytes,
        image_stride_rows: info.image_stride_rows,
        image_stride_bytes: info.image_stride_bytes,
        image_rows_dense: info.image_rows_dense,
        image_bytes_dense: info.image_bytes_dense,
        bytes_in_copy: info.bytes_in_copy,
    }
}

fn map_info_error(err: UpInfoError) -> BufferTextureCopyInfoError {
    match err {
        UpInfoError::InvalidBytesPerRow => BufferTextureCopyInfoError::InvalidBytesPerRow,
        UpInfoError::InvalidRowsPerImage => BufferTextureCopyInfoError::InvalidRowsPerImage,
        UpInfoError::ImageStrideOverflow => BufferTextureCopyInfoError::ImageStrideOverflow,
        UpInfoError::ImageBytesOverflow(addition) => {
            BufferTextureCopyInfoError::ImageBytesOverflow(addition)
        }
        UpInfoError::ArraySizeOverflow(addition) => {
            BufferTextureCopyInfoError::ArraySizeOverflow(addition)
        }
    }
}

fn ceil_div(value: u64, divisor: u64) -> u64 {
    value / divisor + if value % divisor == 0 { 0 } else { 1 }
}

/// Deterministic `bytes_per_row` / `rows_per_image` candidates for a densely
/// packed dimension: unspecified, exact, too small (when possible), padded by
/// one, and padded to the 256-byte copy alignment.
fn dimension_options(dense: u64) -> Vec<Option<u32>> {
    let max = u64::from(u32::MAX);
    let mut options = vec![None];
    if dense <= max {
        options.push(Some(dense as u32));
    }
    if dense >= 1 && dense - 1 <= max {
        options.push(Some((dense - 1) as u32));
    }
    if dense + 1 <= max {
        options.push(Some((dense + 1) as u32));
    }
    let aligned = ceil_div(dense, 256) * 256;
    if aligned <= max && aligned != dense {
        options.push(Some(aligned as u32));
    }
    options
}

// ---------------------------------------------------------------------------
// Differential matrix for get_buffer_texture_copy_info
// ---------------------------------------------------------------------------

#[test]
fn differential_get_buffer_texture_copy_info_matrix() {
    // Sizes hit 0, 1, 2, 3, 7, 8, 12, 256, 8192 and multi-row/3D copies.
    let sizes: [(u32, u32, u32); 19] = [
        (0, 0, 0),
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 0),
        (1, 1, 1),
        (2, 2, 1),
        (3, 3, 1),
        (4, 4, 1),
        (5, 5, 2),
        (7, 7, 1),
        (8, 8, 4),
        (12, 12, 3),
        (7, 13, 4),
        (120, 120, 1),
        (256, 256, 1),
        (256, 3, 2),
        (8192, 8192, 1),
        (8192, 1, 1),
        (1, 8192, 1),
    ];
    let offsets: [u64; 5] = [0, 1, 4, 256, 1 << 40];

    let formats = all_format_pairs();
    let aspects = aspect_pairs();
    let mut compared: u64 = 0;
    let mut unsupported_checks: u64 = 0;

    for (our_format, up_format) in &formats {
        let upstream_formats = *up_format;
        let our_format = *our_format;
        for (our_aspect, up_aspect) in &aspects {
            let our_aspect = *our_aspect;
            let up_aspect = *up_aspect;
            for &(width, height, depth) in &sizes {
                let our_size = Extent3d {
                    width,
                    height,
                    depth_or_array_layers: depth,
                };
                let up_size = UpExtent3d {
                    width,
                    height,
                    depth_or_array_layers: depth,
                };

                // Upstream's helper unwraps `block_copy_size(Some(aspect))`.
                // For unsupported format/aspect pairs it panics, so we only
                // check the port's explicit error there.
                if upstream_formats.block_copy_size(Some(up_aspect)).is_none() {
                    let layout = TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: None,
                        rows_per_image: None,
                    };
                    let got = layout.get_buffer_texture_copy_info(
                        our_format,
                        our_aspect,
                        &our_size,
                    );
                    assert_eq!(
                        got,
                        Err(BufferTextureCopyInfoError::UnsupportedFormatAspect),
                        "non-copyable format/aspect must be an explicit error: \
                         format={:?} aspect={:?} size={:?}",
                        our_format,
                        our_aspect,
                        our_size
                    );
                    unsupported_checks += 1;
                    continue;
                }

                let block_size = u64::from(
                    upstream_formats
                        .block_copy_size(Some(up_aspect))
                        .expect("checked above"),
                );
                let (block_width, block_height) = upstream_formats.block_dimensions();
                let row_bytes_dense = ceil_div(u64::from(width), u64::from(block_width))
                    * block_size;
                let image_rows_dense = ceil_div(u64::from(height), u64::from(block_height));
                let row_options = dimension_options(row_bytes_dense);
                let rows_options = dimension_options(image_rows_dense);

                for bytes_per_row in &row_options {
                    for rows_per_image in &rows_options {
                        for &offset in &offsets {
                            let our_layout = TexelCopyBufferLayout {
                                offset,
                                bytes_per_row: *bytes_per_row,
                                rows_per_image: *rows_per_image,
                            };
                            let up_layout = UpLayout {
                                offset,
                                bytes_per_row: *bytes_per_row,
                                rows_per_image: *rows_per_image,
                            };
                            let got = our_layout.get_buffer_texture_copy_info(
                                our_format,
                                our_aspect,
                                &our_size,
                            );
                            let expected = up_layout.get_buffer_texture_copy_info(
                                upstream_formats,
                                up_aspect,
                                &up_size,
                            );
                            match (got, expected) {
                                (Ok(our_info), Ok(up_info)) => {
                                    assert_eq!(
                                        to_up_info(&our_info),
                                        up_info,
                                        "info mismatch: format={:?} aspect={:?} size=({},{},{}) layout={:?}",
                                        our_format,
                                        our_aspect,
                                        width,
                                        height,
                                        depth,
                                        our_layout
                                    );
                                }
                                (Err(our_err), Err(up_err)) => {
                                    assert_eq!(
                                        our_err,
                                        map_info_error(up_err),
                                        "error mismatch: format={:?} aspect={:?} size=({},{},{}) layout={:?}",
                                        our_format,
                                        our_aspect,
                                        width,
                                        height,
                                        depth,
                                        our_layout
                                    );
                                }
                                (got, expected) => panic!(
                                    "result kind mismatch: format={:?} aspect={:?} size=({},{},{}) layout={:?}\n  port: {:?}\n  upstream: {:?}",
                                    our_format,
                                    our_aspect,
                                    width,
                                    height,
                                    depth,
                                    our_layout,
                                    got,
                                    expected
                                ),
                            }
                            compared += 1;
                        }
                    }
                }
            }
        }
    }

    eprintln!(
        "get_buffer_texture_copy_info matrix: {compared} supported comparisons + {unsupported_checks} explicit unsupported-aspect checks"
    );
    assert!(
        compared > 500_000,
        "differential matrix unexpectedly small: {compared}"
    );
    assert!(
        unsupported_checks > 100,
        "expected many non-copyable format/aspect checks, got {unsupported_checks}"
    );
}

// ---------------------------------------------------------------------------
// Overflow / error-category differential cases
// ---------------------------------------------------------------------------

fn diff_info_case(
    label: &str,
    our_format: TextureFormat,
    aspect: TextureAspect,
    size: (u32, u32, u32),
    layout: TexelCopyBufferLayout,
    expected_error: Option<BufferTextureCopyInfoError>,
) {
    let up_format = upstream_format(our_format);
    let up_aspect = upstream_aspect(aspect);
    let our_size = Extent3d {
        width: size.0,
        height: size.1,
        depth_or_array_layers: size.2,
    };
    let up_size = UpExtent3d {
        width: size.0,
        height: size.1,
        depth_or_array_layers: size.2,
    };
    let up_layout = to_up_layout(&layout);

    let got = layout.get_buffer_texture_copy_info(our_format, aspect, &our_size);
    let expected_up = up_layout.get_buffer_texture_copy_info(up_format, up_aspect, &up_size);

    match expected_error {
        Some(expected_err) => {
            assert_eq!(
                got,
                Err(expected_err),
                "{label}: expected explicit error {:?}",
                expected_err
            );
            let up_err = expected_up.expect_err(&format!(
                "{label}: upstream should also have errored"
            ));
            assert_eq!(
                map_info_error(up_err),
                expected_err,
                "{label}: upstream error category disagrees"
            );
        }
        None => {
            let our_info =
                got.unwrap_or_else(|err| panic!("{label}: expected Ok, got {:?}", err));
            let up_info = expected_up
                .unwrap_or_else(|err| panic!("{label}: upstream expected Ok, got {:?}", err));
            assert_eq!(to_up_info(&our_info), up_info, "{label}: info mismatch");
        }
    }
}

#[test]
fn differential_overflow_and_precedence_cases() {
    let dense = TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: None,
        rows_per_image: None,
    };
    let all = TextureAspect::All;

    // Multiplication overflow in image bytes (rows_minus_one * row_stride).
    diff_info_case(
        "rgba8 image bytes multiply overflow",
        TextureFormat::Rgba8Unorm,
        all,
        (u32::MAX, u32::MAX, 1),
        dense,
        Some(BufferTextureCopyInfoError::ImageBytesOverflow(false)),
    );
    // Addition overflow in image bytes (product fits, + row_bytes_dense does not).
    diff_info_case(
        "rgba8 image bytes add overflow",
        TextureFormat::Rgba8Unorm,
        all,
        (0x8000_0000, 0x8000_0000, 1),
        dense,
        Some(BufferTextureCopyInfoError::ImageBytesOverflow(true)),
    );
    // Rgba32Float has a 16-byte texel, so even its product overflows.
    diff_info_case(
        "rgba32float image bytes multiply overflow",
        TextureFormat::Rgba32Float,
        all,
        (u32::MAX, u32::MAX, 1),
        dense,
        Some(BufferTextureCopyInfoError::ImageBytesOverflow(false)),
    );
    // Image stride overflow: the row stride times rows_per_image overflows,
    // even though the single-image copy itself would fit.
    diff_info_case(
        "rgba8 image stride overflow",
        TextureFormat::Rgba8Unorm,
        all,
        (0x8000_0000, 12, 1),
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: None,
            rows_per_image: Some(0x8000_0000),
        },
        Some(BufferTextureCopyInfoError::ImageStrideOverflow),
    );
    // (depth - 1) * image_stride_bytes overflow.
    diff_info_case(
        "rgba8 array size multiply overflow",
        TextureFormat::Rgba8Unorm,
        all,
        (0x1_0000, 0x1_0000, 0x8000_0000),
        dense,
        Some(BufferTextureCopyInfoError::ArraySizeOverflow(false)),
    );
    // (depth - 1) * image_stride_bytes fits, + image_bytes_dense overflows.
    diff_info_case(
        "rgba8 array size add overflow",
        TextureFormat::Rgba8Unorm,
        all,
        (0x1_0001, 0x1_0001, 0x3fff_8001),
        dense,
        Some(BufferTextureCopyInfoError::ArraySizeOverflow(true)),
    );
    // A zero depth still computes image_bytes_dense and can overflow there.
    diff_info_case(
        "rgba8 zero depth still overflows image bytes",
        TextureFormat::Rgba8Unorm,
        all,
        (u32::MAX, u32::MAX, 0),
        dense,
        Some(BufferTextureCopyInfoError::ImageBytesOverflow(false)),
    );
    // bytes_per_row validation precedes every derived overflow.
    diff_info_case(
        "invalid bytes per row precedes image overflow",
        TextureFormat::Rgba8Unorm,
        all,
        (u32::MAX, u32::MAX, 1),
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(1),
            rows_per_image: None,
        },
        Some(BufferTextureCopyInfoError::InvalidBytesPerRow),
    );
    // Invalid bytes_per_row precedes invalid rows_per_image.
    diff_info_case(
        "invalid bytes per row precedes invalid rows per image",
        TextureFormat::Bc1RgbaUnorm,
        all,
        (8, 8, 1),
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(1),
            rows_per_image: Some(1),
        },
        Some(BufferTextureCopyInfoError::InvalidBytesPerRow),
    );
    // Invalid rows_per_image precedes the overflow checks.
    diff_info_case(
        "invalid rows per image precedes overflow",
        TextureFormat::Rgba8Unorm,
        all,
        (1, u32::MAX, 1),
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        Some(BufferTextureCopyInfoError::InvalidRowsPerImage),
    );
    // A large but representable copy is still Ok and preserves the offset.
    diff_info_case(
        "large valid rgba8 8192 image",
        TextureFormat::Rgba8Unorm,
        all,
        (8192, 8192, 1),
        TexelCopyBufferLayout {
            offset: 1 << 40,
            bytes_per_row: Some(8192 * 4),
            rows_per_image: Some(8192),
        },
        None,
    );
    // Offsets are carried through verbatim and do not affect the arithmetic.
    diff_info_case(
        "offset near u64 max is carried through",
        TextureFormat::Rgba8Unorm,
        all,
        (4, 1, 1),
        TexelCopyBufferLayout {
            offset: u64::MAX,
            bytes_per_row: None,
            rows_per_image: None,
        },
        None,
    );
    // Depth 0 and depth 1 differ: depth 0 has zero bytes in copy.
    diff_info_case(
        "zero depth has zero bytes in copy",
        TextureFormat::Rgba8Unorm,
        all,
        (4, 1, 0),
        dense,
        None,
    );
    // NV12 plane 1 has a 2-byte block, P010 plane 1 a 4-byte block.
    diff_info_case(
        "nv12 plane1 bytes per row exact",
        TextureFormat::NV12,
        TextureAspect::Plane1,
        (7, 3, 1),
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(14),
            rows_per_image: Some(3),
        },
        None,
    );
    diff_info_case(
        "p010 plane1 too-small bytes per row",
        TextureFormat::P010,
        TextureAspect::Plane1,
        (7, 3, 1),
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(27),
            rows_per_image: Some(3),
        },
        Some(BufferTextureCopyInfoError::InvalidBytesPerRow),
    );
    // Depth24PlusStencil8 supports only the stencil aspect for copying.
    diff_info_case(
        "depth24plusstencil8 stencil aspect",
        TextureFormat::Depth24PlusStencil8,
        TextureAspect::StencilOnly,
        (7, 3, 2),
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(256),
            rows_per_image: Some(3),
        },
        None,
    );
    diff_info_case(
        "depth32floatstencil8 depth aspect",
        TextureFormat::Depth32FloatStencil8,
        TextureAspect::DepthOnly,
        (7, 3, 2),
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(256),
            rows_per_image: Some(3),
        },
        None,
    );
}

// ---------------------------------------------------------------------------
// Literal vectors ported from upstream wgpu-types transfers.rs tests
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct LtdTest {
    layout: TexelCopyBufferLayout,
    format: TextureFormat,
    up_format: UpFormat,
    aspect: TextureAspect,
    copy_size: Extent3d,
    expected_result: BufferTextureCopyInfo,
    expected_error: Option<BufferTextureCopyInfoError>,
}

impl LtdTest {
    fn run(&self) {
        let got = self.layout.get_buffer_texture_copy_info(
            self.format,
            self.aspect,
            &self.copy_size,
        );
        let expected = match self.expected_error {
            Some(err) => Err(err),
            None => Ok(self.expected_result),
        };
        assert_eq!(
            got, expected,
            "ported vector mismatch: layout={:?} format={:?} aspect={:?} size={:?}",
            self.layout, self.format, self.aspect, self.copy_size
        );

        // Also cross-check the ported literal vector against the upstream
        // oracle itself, so a bad transcription cannot silently pass.
        let up_layout = to_up_layout(&self.layout);
        let up_size = to_up_extent(&self.copy_size);
        let up_aspect = upstream_aspect(self.aspect);
        let up_got = up_layout.get_buffer_texture_copy_info(self.up_format, up_aspect, &up_size);
        match up_got {
            Ok(up_info) => {
                assert_eq!(
                    self.expected_error, None,
                    "upstream oracle succeeded where the ported vector expected an error"
                );
                assert_eq!(
                    up_info,
                    to_up_info(&self.expected_result),
                    "ported expected_result disagrees with the upstream oracle"
                );
            }
            Err(up_err) => {
                assert_eq!(
                    Some(map_info_error(up_err)),
                    self.expected_error,
                    "ported expected_error disagrees with the upstream oracle"
                );
            }
        }
    }
}

#[test]
fn upstream_vector_linear_texture_data_1d_copy() {
    let mut test = LtdTest {
        layout: TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: None,
            rows_per_image: None,
        },
        format: TextureFormat::Rgba8Unorm,
        up_format: UpFormat::Rgba8Unorm,
        aspect: TextureAspect::All,
        copy_size: Extent3d {
            width: 4,
            height: 1,
            depth_or_array_layers: 1,
        },
        expected_result: BufferTextureCopyInfo {
            copy_width: 4,
            copy_height: 1,
            depth_or_array_layers: 1,
            offset: 0,
            block_size_bytes: 4,
            block_width_texels: 1,
            block_height_texels: 1,
            width_blocks: 4,
            height_blocks: 1,
            row_bytes_dense: 16,
            row_stride_bytes: 16,
            image_stride_rows: 1,
            image_stride_bytes: 16,
            image_rows_dense: 1,
            image_bytes_dense: 16,
            bytes_in_copy: 16,
        },
        expected_error: None,
    };

    test.run();

    // Changing bytes_per_row should only change the bytes_per_row, not the bytes_in_copy
    // as that is only affected by the last row size.
    test.layout.bytes_per_row = Some(32);
    test.expected_result.row_stride_bytes = 32;
    test.expected_result.image_stride_bytes = 32;

    test.run();

    // Changing rows_per_image should only change the rows_per_image and bytes_per_image, nothing else
    test.layout.rows_per_image = Some(4);
    test.expected_result.image_stride_bytes = 128; // 32 * 4
    test.expected_result.image_stride_rows = 4;

    test.run();

    // Changing the offset should change nothing.

    test.layout.offset = 4;
    test.expected_result.offset = 4;

    test.run();
}

#[test]
fn upstream_vector_linear_texture_data_2d_3d_copy() {
    let template = LtdTest {
        layout: TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: None,
            rows_per_image: None,
        },
        format: TextureFormat::Rgba8Unorm,
        up_format: UpFormat::Rgba8Unorm,
        aspect: TextureAspect::All,
        copy_size: Extent3d {
            width: 7,
            height: 12,
            depth_or_array_layers: 1,
        },
        expected_result: BufferTextureCopyInfo {
            copy_width: 7,
            copy_height: 12,
            depth_or_array_layers: 1,
            offset: 0,
            block_size_bytes: 4,
            block_width_texels: 1,
            block_height_texels: 1,
            width_blocks: 7,
            height_blocks: 12,
            row_bytes_dense: 4 * 7,
            row_stride_bytes: 4 * 7,
            image_stride_rows: 12,
            image_stride_bytes: 4 * 7 * 12,
            image_rows_dense: 12,
            image_bytes_dense: 4 * 7 * 12,
            bytes_in_copy: 4 * 7 * 12,
        },
        expected_error: None,
    };

    let mut test = template.clone();
    test.run();

    // Changing bytes_per_row changes a number of other properties.
    test.layout.bytes_per_row = Some(48);
    test.expected_result.row_stride_bytes = 48;
    test.expected_result.image_stride_bytes = 48 * 12;
    test.expected_result.image_bytes_dense = 48 * 11 + (4 * 7);
    test.expected_result.bytes_in_copy = 48 * 11 + (4 * 7);
    test.run();

    // Making this a 3D copy only changes the depth_or_array_layers and the bytes_in_copy.
    test.copy_size.depth_or_array_layers = 4;
    test.expected_result.depth_or_array_layers = 4;
    test.expected_result.bytes_in_copy = 48 * 12 * 3 + 48 * 11 + (4 * 7); // 4 layers
    test.run();

    // Changing rows_per_image
    test.layout.rows_per_image = Some(20);
    test.expected_result.image_stride_rows = 20;
    test.expected_result.image_stride_bytes = 20 * test.expected_result.row_stride_bytes;
    test.expected_result.bytes_in_copy = 48 * 20 * 3 + 48 * 11 + (4 * 7); // 4 layers
    test.run();

    // Invalid because the row stride is too small.
    let mut test = template.clone();
    test.layout.bytes_per_row = Some(20);
    test.expected_error = Some(BufferTextureCopyInfoError::InvalidBytesPerRow);
    test.run();

    // Invalid because the image stride is too small.
    let mut test = template.clone();
    test.layout.rows_per_image = Some(8);
    test.expected_error = Some(BufferTextureCopyInfoError::InvalidRowsPerImage);
    test.run();

    // Invalid because width * height * texel_size_bytes overflows.
    let mut test = template.clone();
    test.copy_size.width = u32::MAX;
    test.copy_size.height = u32::MAX;
    test.expected_error = Some(BufferTextureCopyInfoError::ImageBytesOverflow(false));
    test.run();

    // Invalid because the addition of row_bytes_dense overflows.
    // (But the product rows_minus_one * row_stride_bytes does not overflow.)
    let mut test = template.clone();
    test.copy_size.width = 0x8000_0000;
    test.copy_size.height = 0x8000_0000;
    test.expected_error = Some(BufferTextureCopyInfoError::ImageBytesOverflow(true));
    test.run();

    // Invalid because image_stride_bytes overflows.
    let mut test = template.clone();
    test.copy_size.width = 0x8000_0000;
    test.layout.rows_per_image = Some(0x8000_0000);
    test.expected_result.image_stride_rows = 0x8000_0000;
    test.expected_error = Some(BufferTextureCopyInfoError::ImageStrideOverflow);
    test.run();

    // Invalid because (layers - 1) * image_stride_bytes overflows.
    let mut test = template.clone();
    test.copy_size.depth_or_array_layers = 0x8000_0000;
    test.copy_size.width = 0x1_0000;
    test.copy_size.height = 0x1_0000;
    test.expected_error = Some(BufferTextureCopyInfoError::ArraySizeOverflow(false));
    test.run();

    // Invalid because the total size of the copy overflows (but the product
    // (layers - 1) * image_stride_bytes does not overflow).
    let mut test = template.clone();
    test.copy_size.depth_or_array_layers = 0x3fff_8001;
    test.copy_size.width = 0x1_0001;
    test.copy_size.height = 0x1_0001;
    test.expected_error = Some(BufferTextureCopyInfoError::ArraySizeOverflow(true));
    test.run();
}

#[test]
fn upstream_vector_linear_texture_data_2d_3d_compressed_copy() {
    let mut test = LtdTest {
        layout: TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: None,
            rows_per_image: None,
        },
        format: TextureFormat::Bc1RgbaUnorm,
        up_format: UpFormat::Bc1RgbaUnorm,
        aspect: TextureAspect::All,
        copy_size: Extent3d {
            width: 7,
            height: 13,
            depth_or_array_layers: 1,
        },
        expected_result: BufferTextureCopyInfo {
            copy_width: 7,
            copy_height: 13,
            depth_or_array_layers: 1,
            offset: 0,
            block_size_bytes: 8,
            block_width_texels: 4,
            block_height_texels: 4,
            width_blocks: 2,
            height_blocks: 4,
            row_bytes_dense: 8 * 2, // block size * width_blocks
            row_stride_bytes: 8 * 2,
            image_stride_rows: 4,
            image_stride_bytes: 8 * 2 * 4, // block size * width_blocks * height_blocks
            image_rows_dense: 4,
            image_bytes_dense: 8 * 2 * 4,
            bytes_in_copy: 8 * 2 * 4,
        },
        expected_error: None,
    };

    test.run();

    // Changing bytes_per_row.
    test.layout.bytes_per_row = Some(48);
    test.expected_result.row_stride_bytes = 48;
    test.expected_result.image_stride_bytes = 48 * 4;
    test.expected_result.image_bytes_dense = 48 * 3 + (8 * 2);
    test.expected_result.bytes_in_copy = 48 * 3 + (8 * 2);

    test.run();

    // Changing rows_per_image.
    test.layout.rows_per_image = Some(8);
    test.expected_result.image_stride_bytes = 48 * 8;
    test.expected_result.image_stride_rows = 8;

    test.run();

    // Making this a 3D copy only changes the depth_or_array_layers and the bytes_in_copy.
    test.copy_size.depth_or_array_layers = 4;
    test.expected_result.depth_or_array_layers = 4;
    test.expected_result.bytes_in_copy = 48 * 8 * 3 + 48 * 3 + (8 * 2); // 4 layers

    test.run();
}

// ---------------------------------------------------------------------------
// Explicit UnsupportedFormatAspect (panic-avoidance deviation)
// ---------------------------------------------------------------------------

#[test]
fn non_copyable_format_aspect_is_explicit_error_not_panic() {
    let mut checked: u64 = 0;
    let sizes = [
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        Extent3d {
            width: 7,
            height: 13,
            depth_or_array_layers: 2,
        },
    ];
    for format in TextureFormat::all_formats() {
        let up_format = upstream_format(format);
        for (aspect, up_aspect) in aspect_pairs() {
            // These are precisely the pairs where upstream would panic in
            // `block_copy_size(Some(aspect)).unwrap()`.
            if up_format.block_copy_size(Some(up_aspect)).is_some() {
                continue;
            }
            for size in &sizes {
                let layout = TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: None,
                    rows_per_image: None,
                };
                assert_eq!(
                    layout.get_buffer_texture_copy_info(format, aspect, size),
                    Err(BufferTextureCopyInfoError::UnsupportedFormatAspect),
                    "format={:?} aspect={:?} size={:?}",
                    format,
                    aspect,
                    size
                );

                // validate_linear_texture_data reports the richer error that
                // names the offending format and aspect, and never panics.
                match validate_linear_texture_data(
                    &layout,
                    format,
                    aspect,
                    u64::MAX,
                    CopySide::Src,
                    size,
                ) {
                    Err(TransferError::InvalidFormatAspect {
                        format: got_format,
                        aspect: got_aspect,
                    }) => {
                        assert_eq!(got_format, format);
                        assert_eq!(got_aspect, aspect);
                    }
                    other => panic!(
                        "expected InvalidFormatAspect for format={:?} aspect={:?}, got {:?}",
                        format, aspect, other
                    ),
                }
            }
            checked += 1;
        }
    }
    eprintln!("non-copyable format/aspect pairs checked: {checked}");
    assert!(
        checked >= 20,
        "expected at least 20 non-copyable format/aspect pairs, got {checked}"
    );
}

#[test]
fn transfer_error_from_info_errors() {
    assert_eq!(
        TransferError::from(BufferTextureCopyInfoError::InvalidBytesPerRow),
        TransferError::InvalidBytesPerRow
    );
    assert_eq!(
        TransferError::from(BufferTextureCopyInfoError::InvalidRowsPerImage),
        TransferError::InvalidRowsPerImage
    );
    assert_eq!(
        TransferError::from(BufferTextureCopyInfoError::ImageStrideOverflow),
        TransferError::SizeOverflow
    );
    assert_eq!(
        TransferError::from(BufferTextureCopyInfoError::ImageBytesOverflow(false)),
        TransferError::SizeOverflow
    );
    assert_eq!(
        TransferError::from(BufferTextureCopyInfoError::ImageBytesOverflow(true)),
        TransferError::SizeOverflow
    );
    assert_eq!(
        TransferError::from(BufferTextureCopyInfoError::ArraySizeOverflow(false)),
        TransferError::SizeOverflow
    );
    assert_eq!(
        TransferError::from(BufferTextureCopyInfoError::ArraySizeOverflow(true)),
        TransferError::SizeOverflow
    );
    assert_eq!(
        TransferError::from(BufferTextureCopyInfoError::UnsupportedFormatAspect),
        TransferError::UnsupportedFormatAspect
    );
    assert_eq!(
        TransferError::from(BufferTextureCopyInfoError::InvalidBlockDimensions),
        TransferError::InvalidBlockDimensions
    );
}

// ---------------------------------------------------------------------------
// validate_linear_texture_data oracle and matrix
// ---------------------------------------------------------------------------

/// Test-side transcription of upstream wgpu-core's
/// `validate_linear_texture_data`, computed from the upstream
/// `get_buffer_texture_copy_info` result. This is the differential oracle for
/// the port's validation function; it deliberately lives only in the test.
fn oracle_validate_linear(
    layout: &UpLayout,
    format: UpFormat,
    aspect: UpAspect,
    buffer_size: u64,
    buffer_side: CopySide,
    copy_size: &UpExtent3d,
) -> Result<(u64, u64, bool), TransferError> {
    let info = match layout.get_buffer_texture_copy_info(format, aspect, copy_size) {
        Ok(info) => info,
        Err(UpInfoError::InvalidBytesPerRow) => return Err(TransferError::InvalidBytesPerRow),
        Err(UpInfoError::InvalidRowsPerImage) => return Err(TransferError::InvalidRowsPerImage),
        Err(UpInfoError::ImageStrideOverflow)
        | Err(UpInfoError::ImageBytesOverflow(_))
        | Err(UpInfoError::ArraySizeOverflow(_)) => return Err(TransferError::SizeOverflow),
    };

    if info.copy_width % info.block_width_texels != 0 {
        return Err(TransferError::UnalignedCopyWidth);
    }
    if info.copy_height % info.block_height_texels != 0 {
        return Err(TransferError::UnalignedCopyHeight);
    }

    let requires_multiple_rows = info.depth_or_array_layers > 1 || info.height_blocks > 1;
    let requires_multiple_images = info.depth_or_array_layers > 1;

    if layout.bytes_per_row.is_none() && requires_multiple_rows {
        return Err(TransferError::UnspecifiedBytesPerRow);
    }
    if layout.rows_per_image.is_none() && requires_multiple_images {
        return Err(TransferError::UnspecifiedRowsPerImage);
    }

    if info.offset > buffer_size {
        return Err(TransferError::BufferStartOffsetOverrun {
            start_offset: info.offset,
            buffer_size,
            side: buffer_side,
        });
    }
    if info.bytes_in_copy > buffer_size - info.offset {
        return Err(TransferError::BufferEndOffsetOverrun {
            start_offset: info.offset,
            size: info.bytes_in_copy,
            buffer_size,
            side: buffer_side,
        });
    }

    let is_contiguous = (info.row_stride_bytes == info.row_bytes_dense || !requires_multiple_rows)
        && (info.image_stride_bytes == info.image_bytes_dense || !requires_multiple_images);

    Ok((info.bytes_in_copy, info.image_stride_bytes, is_contiguous))
}

#[test]
fn differential_validate_linear_texture_data_matrix() {
    let offsets: [u64; 2] = [0, 4];
    let aspects = aspect_pairs();
    let mut compared: u64 = 0;

    for (our_format, up_format) in all_format_pairs() {
        for (our_aspect, up_aspect) in &aspects {
            let our_aspect = *our_aspect;
            let up_aspect = *up_aspect;
            let block_size = match up_format.block_copy_size(Some(up_aspect)) {
                Some(size) => u64::from(size),
                // Non-copyable pairs are covered by the explicit error test.
                None => continue,
            };
            let (bw, bh) = up_format.block_dimensions();
            let bw = u64::from(bw);
            let bh = u64::from(bh);

            // Dimensions are relative to each format's block size, so the
            // first two sizes are always block-aligned while the next ones
            // exercise unaligned widths/heights where the block is > 1x1.
            let size_candidates: [(u64, u64, u32); 8] = [
                (bw, bh, 1),
                (bw * 2, bh * 2, 1),
                (bw, bh, 2),
                (bw * 3, bh * 2, 3),
                (bw + 1, bh, 1),
                (bw, bh + 1, 1),
                (0, 0, 1),
                (bw, bh, 0),
            ];

            for &(width, height, depth) in &size_candidates {
                let width = width as u32;
                let height = height as u32;
                let our_size = Extent3d {
                    width,
                    height,
                    depth_or_array_layers: depth,
                };
                let up_size = UpExtent3d {
                    width,
                    height,
                    depth_or_array_layers: depth,
                };
                let row_bytes_dense = ceil_div(u64::from(width), bw) * block_size;
                let image_rows_dense = ceil_div(u64::from(height), bh);
                let row_options = dimension_options(row_bytes_dense);
                let rows_options = dimension_options(image_rows_dense);

                for bytes_per_row in &row_options {
                    for rows_per_image in &rows_options {
                        for &offset in &offsets {
                            let our_layout = TexelCopyBufferLayout {
                                offset,
                                bytes_per_row: *bytes_per_row,
                                rows_per_image: *rows_per_image,
                            };
                            let up_layout = UpLayout {
                                offset,
                                bytes_per_row: *bytes_per_row,
                                rows_per_image: *rows_per_image,
                            };
                            let needed = match up_layout.get_buffer_texture_copy_info(
                                up_format,
                                up_aspect,
                                &up_size,
                            ) {
                                Ok(info) => info.bytes_in_copy,
                                Err(_) => 0,
                            };
                            let exact = offset.saturating_add(needed);
                            let buffer_sizes: [u64; 6] = [
                                0,
                                1,
                                exact,
                                exact.saturating_sub(1),
                                exact.saturating_add(1),
                                u64::MAX,
                            ];

                            for (buffer_index, &buffer_size) in
                                buffer_sizes.iter().enumerate()
                            {
                                let side = if (buffer_index + offset as usize) % 2 == 0 {
                                    CopySide::Src
                                } else {
                                    CopySide::Dst
                                };
                                let got = validate_linear_texture_data(
                                    &our_layout,
                                    our_format,
                                    our_aspect,
                                    buffer_size,
                                    side,
                                    &our_size,
                                );
                                let expected = oracle_validate_linear(
                                    &up_layout,
                                    up_format,
                                    up_aspect,
                                    buffer_size,
                                    side,
                                    &up_size,
                                );
                                assert_eq!(
                                    got, expected,
                                    "validate mismatch: format={:?} aspect={:?} size=({},{},{}) layout={:?} buffer_size={} side={:?}",
                                    our_format,
                                    our_aspect,
                                    width,
                                    height,
                                    depth,
                                    our_layout,
                                    buffer_size,
                                    side
                                );
                                compared += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    eprintln!("validate_linear_texture_data matrix: {compared} comparisons");
    assert!(
        compared > 500_000,
        "validate matrix unexpectedly small: {compared}"
    );
}

// ---------------------------------------------------------------------------
// Focused validate_linear_texture_data behavior tests
// ---------------------------------------------------------------------------

fn rgba8_size(width: u32, height: u32, depth_or_array_layers: u32) -> Extent3d {
    Extent3d {
        width,
        height,
        depth_or_array_layers,
    }
}

fn layout(offset: u64, bytes_per_row: Option<u32>, rows_per_image: Option<u32>) -> TexelCopyBufferLayout {
    TexelCopyBufferLayout {
        offset,
        bytes_per_row,
        rows_per_image,
    }
}

#[test]
fn validate_linear_unaligned_copy_width_and_height() {
    let dense = layout(0, None, None);

    // Bc1 blocks are 4x4. Width is checked before height.
    assert_eq!(
        validate_linear_texture_data(
            &dense,
            TextureFormat::Bc1RgbaUnorm,
            TextureAspect::All,
            u64::MAX,
            CopySide::Src,
            &rgba8_size(7, 5, 1),
        ),
        Err(TransferError::UnalignedCopyWidth)
    );
    // Width aligned, height is not.
    assert_eq!(
        validate_linear_texture_data(
            &dense,
            TextureFormat::Bc1RgbaUnorm,
            TextureAspect::All,
            u64::MAX,
            CopySide::Src,
            &rgba8_size(8, 5, 1),
        ),
        Err(TransferError::UnalignedCopyHeight)
    );
    // Width is aligned, height is aligned: a single 4x4 block copies 8 bytes.
    assert_eq!(
        validate_linear_texture_data(
            &dense,
            TextureFormat::Bc1RgbaUnorm,
            TextureAspect::All,
            8,
            CopySide::Src,
            &rgba8_size(4, 4, 1),
        ),
        Ok((8, 8, true))
    );

    // ASTC 5x4 blocks: width must be a multiple of 5, height of 4.
    assert_eq!(
        validate_linear_texture_data(
            &dense,
            TextureFormat::Astc {
                block: AstcBlock::B5x4,
                channel: AstcChannel::Unorm,
            },
            TextureAspect::All,
            u64::MAX,
            CopySide::Src,
            &rgba8_size(4, 4, 1),
        ),
        Err(TransferError::UnalignedCopyWidth)
    );
    assert_eq!(
        validate_linear_texture_data(
            &dense,
            TextureFormat::Astc {
                block: AstcBlock::B5x4,
                channel: AstcChannel::Unorm,
            },
            TextureAspect::All,
            u64::MAX,
            CopySide::Src,
            &rgba8_size(5, 5, 1),
        ),
        Err(TransferError::UnalignedCopyHeight)
    );

    // Uncompressed formats have 1x1 blocks and are always aligned.
    assert_eq!(
        validate_linear_texture_data(
            &dense,
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            16,
            CopySide::Src,
            &rgba8_size(4, 1, 1),
        ),
        Ok((16, 16, true))
    );

    // get_buffer_texture_copy_info errors come before alignment checks:
    // Bc1 with width 7 needs 16 dense row bytes, so bytes_per_row=1 is
    // InvalidBytesPerRow even though the width is also unaligned.
    let bad_bpr = layout(0, Some(1), None);
    assert_eq!(
        validate_linear_texture_data(
            &bad_bpr,
            TextureFormat::Bc1RgbaUnorm,
            TextureAspect::All,
            u64::MAX,
            CopySide::Src,
            &rgba8_size(7, 5, 1),
        ),
        Err(TransferError::InvalidBytesPerRow)
    );
}

#[test]
fn validate_linear_requires_specification() {
    // A single row/image may omit both strides.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, None),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            16,
            CopySide::Src,
            &rgba8_size(4, 1, 1),
        ),
        Ok((16, 16, true))
    );

    // Multiple rows require bytes_per_row; both missing -> row error first.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, None),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            u64::MAX,
            CopySide::Src,
            &rgba8_size(4, 2, 1),
        ),
        Err(TransferError::UnspecifiedBytesPerRow)
    );

    // Multiple layers require bytes_per_row too (depth > 1), checked first.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, None),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            u64::MAX,
            CopySide::Src,
            &rgba8_size(4, 1, 2),
        ),
        Err(TransferError::UnspecifiedBytesPerRow)
    );

    // rows_per_image is required when depth > 1, even if height is one row.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(16), None),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            u64::MAX,
            CopySide::Src,
            &rgba8_size(4, 1, 2),
        ),
        Err(TransferError::UnspecifiedRowsPerImage)
    );
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(16), None),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            u64::MAX,
            CopySide::Src,
            &rgba8_size(4, 2, 2),
        ),
        Err(TransferError::UnspecifiedRowsPerImage)
    );

    // Supplying rows_per_image for the same multi-layer copy succeeds:
    // two layers of 16 bytes, layer stride 16 -> 32 bytes total.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(16), Some(1)),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            32,
            CopySide::Src,
            &rgba8_size(4, 1, 2),
        ),
        Ok((32, 16, true))
    );

    // 3D copy with padded 256-byte rows and 2 rows per image.
    // The image has one dense row: image_bytes_dense = 16;
    // image_stride_bytes = 256 * 2 = 512;
    // bytes_in_copy = (3-1)*512 + 16 = 1040; row padding -> false.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(256), Some(2)),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            1040,
            CopySide::Src,
            &rgba8_size(4, 1, 3),
        ),
        Ok((1040, 512, false))
    );

    // The "must be specified" checks precede the buffer bounds checks.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, None),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            0,
            CopySide::Src,
            &rgba8_size(4, 2, 1),
        ),
        Err(TransferError::UnspecifiedBytesPerRow)
    );
}

#[test]
fn validate_linear_offset_and_end_boundaries() {
    let dense = layout(0, None, None);
    let src = CopySide::Src;
    let dst = CopySide::Dst;

    // 4x1x1 Rgba8 -> 16 bytes, stride 16. Exact fit is accepted.
    assert_eq!(
        validate_linear_texture_data(
            &dense,
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            16,
            src,
            &rgba8_size(4, 1, 1),
        ),
        Ok((16, 16, true))
    );
    assert_eq!(
        validate_linear_texture_data(
            &dense,
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            17,
            src,
            &rgba8_size(4, 1, 1),
        ),
        Ok((16, 16, true))
    );

    // One byte short -> end overrun with the requested copy size.
    assert_eq!(
        validate_linear_texture_data(
            &dense,
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            15,
            src,
            &rgba8_size(4, 1, 1),
        ),
        Err(TransferError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 16,
            buffer_size: 15,
            side: src,
        })
    );
    assert_eq!(
        validate_linear_texture_data(
            &dense,
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            0,
            dst,
            &rgba8_size(4, 1, 1),
        ),
        Err(TransferError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 16,
            buffer_size: 0,
            side: dst,
        })
    );

    // Non-zero offset: start is in bounds, end is not.
    let offset_one = layout(1, None, None);
    assert_eq!(
        validate_linear_texture_data(
            &offset_one,
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            16,
            dst,
            &rgba8_size(4, 1, 1),
        ),
        Err(TransferError::BufferEndOffsetOverrun {
            start_offset: 1,
            size: 16,
            buffer_size: 16,
            side: dst,
        })
    );
    assert_eq!(
        validate_linear_texture_data(
            &offset_one,
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            17,
            dst,
            &rgba8_size(4, 1, 1),
        ),
        Ok((16, 16, true))
    );

    // Start offset past the end of the buffer.
    let offset_17 = layout(17, None, None);
    assert_eq!(
        validate_linear_texture_data(
            &offset_17,
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            16,
            src,
            &rgba8_size(4, 1, 1),
        ),
        Err(TransferError::BufferStartOffsetOverrun {
            start_offset: 17,
            buffer_size: 16,
            side: src,
        })
    );
    assert_eq!(
        validate_linear_texture_data(
            &layout(100, None, None),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            10,
            src,
            &rgba8_size(4, 1, 1),
        ),
        Err(TransferError::BufferStartOffsetOverrun {
            start_offset: 100,
            buffer_size: 10,
            side: src,
        })
    );

    // offset == buffer_size passes the start check and fails the end check
    // (no subtraction underflow), for both sides of the copy.
    assert_eq!(
        validate_linear_texture_data(
            &layout(16, None, None),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            16,
            src,
            &rgba8_size(4, 1, 1),
        ),
        Err(TransferError::BufferEndOffsetOverrun {
            start_offset: 16,
            size: 16,
            buffer_size: 16,
            side: src,
        })
    );
    assert_eq!(
        validate_linear_texture_data(
            &layout(16, None, None),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            16,
            dst,
            &rgba8_size(4, 1, 1),
        ),
        Err(TransferError::BufferEndOffsetOverrun {
            start_offset: 16,
            size: 16,
            buffer_size: 16,
            side: dst,
        })
    );

    // Near u64::MAX: start check succeeds (offset == buffer_size), end check
    // must not underflow.
    assert_eq!(
        validate_linear_texture_data(
            &layout(u64::MAX, None, None),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            u64::MAX,
            src,
            &rgba8_size(4, 1, 1),
        ),
        Err(TransferError::BufferEndOffsetOverrun {
            start_offset: u64::MAX,
            size: 16,
            buffer_size: u64::MAX,
            side: src,
        })
    );
    assert_eq!(
        validate_linear_texture_data(
            &layout(u64::MAX, None, None),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            u64::MAX - 1,
            dst,
            &rgba8_size(4, 1, 1),
        ),
        Err(TransferError::BufferStartOffsetOverrun {
            start_offset: u64::MAX,
            buffer_size: u64::MAX - 1,
            side: dst,
        })
    );

    // A padded multi-row copy reports its true bytes_in_copy in the overrun.
    // 4x2x1 Rgba8, bytes_per_row=32: image_bytes_dense = 32 + 16 = 48.
    let padded = layout(8, Some(32), None);
    assert_eq!(
        validate_linear_texture_data(
            &padded,
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            55,
            src,
            &rgba8_size(4, 2, 1),
        ),
        Err(TransferError::BufferEndOffsetOverrun {
            start_offset: 8,
            size: 48,
            buffer_size: 55,
            side: src,
        })
    );
    assert_eq!(
        validate_linear_texture_data(
            &padded,
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            56,
            src,
            &rgba8_size(4, 2, 1),
        ),
        Ok((48, 64, false))
    );
}

#[test]
fn validate_linear_is_contiguous_formula() {
    // Rgba8Unorm rows: 4 texels -> 16 bytes dense.

    // Single row, dense: contiguous.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, None),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            32,
            CopySide::Src,
            &rgba8_size(4, 1, 1),
        ),
        Ok((16, 16, true))
    );

    // Two dense rows: contiguous. bytes = 2 rows * 16 = 32; stride = 2*16 = 32.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(16), None),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            32,
            CopySide::Src,
            &rgba8_size(4, 2, 1),
        ),
        Ok((32, 32, true))
    );

    // Padded rows over two rows: not contiguous.
    // image_bytes_dense = 32 + 16 = 48; image_stride_bytes = 32*2 = 64.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(32), None),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            48,
            CopySide::Src,
            &rgba8_size(4, 2, 1),
        ),
        Ok((48, 64, false))
    );

    // Padded rows with only one row: padding is irrelevant -> contiguous.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(32), None),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            16,
            CopySide::Src,
            &rgba8_size(4, 1, 1),
        ),
        Ok((16, 32, true))
    );

    // Padded rows_per_image with only one image (depth 1): contiguous.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, Some(4)),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            16,
            CopySide::Src,
            &rgba8_size(4, 1, 1),
        ),
        Ok((16, 64, true))
    );

    // Negative image stride bytes, padded rows, two layers: not contiguous.
    // row_dense = 16, row_stride = 256; image_bytes_dense = 256 + 16 = 272;
    // image_stride_bytes = 256 * 2 = 512; bytes = 512 + 272 = 784.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(256), Some(2)),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            784,
            CopySide::Src,
            &rgba8_size(4, 2, 2),
        ),
        Ok((784, 512, false))
    );

    // Padded rows with two layers: rows padded -> not contiguous.
    // image_bytes_dense = 16; image_stride_bytes = 256 * 1 = 256;
    // bytes = 256 + 16 = 272.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(256), Some(1)),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            272,
            CopySide::Src,
            &rgba8_size(4, 1, 2),
        ),
        Ok((272, 256, false))
    );

    // Dense rows and rows_per_image == height but depth 1: contiguous.
    // image_stride_bytes = 16 * 1 = 16; image_bytes_dense = 16.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, Some(1)),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            16,
            CopySide::Src,
            &rgba8_size(4, 1, 1),
        ),
        Ok((16, 16, true))
    );

    // Padded rows_per_image with a multi-row single image is still contiguous:
    // Bc1 8x12 => 2x3 blocks, row_dense = 16, image_bytes_dense = 48,
    // image_stride_bytes = 16 * 4 = 64, requires_multiple_images = false.
    // (Multi-row copies must spell out bytes_per_row even when dense.)
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(16), Some(4)),
            TextureFormat::Bc1RgbaUnorm,
            TextureAspect::All,
            48,
            CopySide::Src,
            &rgba8_size(8, 12, 1),
        ),
        Ok((48, 64, true))
    );

    // Compressed multi-row dense copy: Bc1 8x8 => 2x2 blocks.
    // row_dense = 2*8 = 16; image_stride = 16*2 = 32; bytes = 32.
    // Multi-row copies must spell out bytes_per_row even when dense.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(16), None),
            TextureFormat::Bc1RgbaUnorm,
            TextureAspect::All,
            32,
            CopySide::Src,
            &rgba8_size(8, 8, 1),
        ),
        Ok((32, 32, true))
    );

    // Compressed multi-row padded copy: Bc1 8x8, bytes_per_row=48,
    // rows_per_image=2 => image_bytes_dense = 48 + 16 = 64;
    // image_stride_bytes = 48 * 2 = 96; bytes = 64; not contiguous.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(48), Some(2)),
            TextureFormat::Bc1RgbaUnorm,
            TextureAspect::All,
            64,
            CopySide::Src,
            &rgba8_size(8, 8, 1),
        ),
        Ok((64, 96, false))
    );

    // Zero-height copy: zero dense image bytes and zero bytes in copy.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, None),
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            0,
            CopySide::Src,
            &rgba8_size(4, 0, 1),
        ),
        Ok((0, 0, true))
    );
}

// ---------------------------------------------------------------------------
// Direction-specific format/aspect checks
// ---------------------------------------------------------------------------

#[test]
fn format_copy_restrictions_match_upstream_rules() {
    let mut checked = 0u64;
    for format in TextureFormat::all_formats() {
        for (aspect, _) in aspect_pairs() {
            let expected_src = if format == TextureFormat::Depth24Plus {
                Some(TransferError::CopyFromForbiddenTextureFormat(format))
            } else if format == TextureFormat::Depth24PlusStencil8
                && aspect == TextureAspect::DepthOnly
            {
                Some(TransferError::CopyFromForbiddenTextureFormatAspect { format, aspect })
            } else {
                None
            };
            assert_eq!(
                validate_texture_copy_src_format(format, aspect),
                match expected_src {
                    Some(err) => Err(err),
                    None => Ok(()),
                },
                "src format rule mismatch: format={:?} aspect={:?}",
                format,
                aspect
            );

            let expected_dst = if format == TextureFormat::Depth24Plus
                || format == TextureFormat::Depth32Float
            {
                Some(TransferError::CopyToForbiddenTextureFormat(format))
            } else if (format == TextureFormat::Depth24PlusStencil8
                || format == TextureFormat::Depth32FloatStencil8)
                && aspect == TextureAspect::DepthOnly
            {
                Some(TransferError::CopyToForbiddenTextureFormatAspect { format, aspect })
            } else {
                None
            };
            assert_eq!(
                validate_texture_copy_dst_format(format, aspect),
                match expected_dst {
                    Some(err) => Err(err),
                    None => Ok(()),
                },
                "dst format rule mismatch: format={:?} aspect={:?}",
                format,
                aspect
            );
            checked += 2;
        }
    }
    eprintln!("format/aspect copy-direction checks: {checked}");
    assert_eq!(checked, 118 * 6 * 2);
}

#[test]
fn format_copy_restrictions_explicit_cases() {
    let all = TextureAspect::All;
    let depth_only = TextureAspect::DepthOnly;
    let stencil_only = TextureAspect::StencilOnly;

    // Depth24Plus is never copyable in either direction.
    for aspect in [all, depth_only, stencil_only] {
        assert_eq!(
            validate_texture_copy_src_format(TextureFormat::Depth24Plus, aspect),
            Err(TransferError::CopyFromForbiddenTextureFormat(
                TextureFormat::Depth24Plus
            ))
        );
        assert_eq!(
            validate_texture_copy_dst_format(TextureFormat::Depth24Plus, aspect),
            Err(TransferError::CopyToForbiddenTextureFormat(
                TextureFormat::Depth24Plus
            ))
        );
    }

    // Depth24PlusStencil8 may be read as stencil or all, but not depth-only.
    assert_eq!(
        validate_texture_copy_src_format(TextureFormat::Depth24PlusStencil8, depth_only),
        Err(TransferError::CopyFromForbiddenTextureFormatAspect {
            format: TextureFormat::Depth24PlusStencil8,
            aspect: depth_only,
        })
    );
    assert_eq!(
        validate_texture_copy_src_format(TextureFormat::Depth24PlusStencil8, stencil_only),
        Ok(())
    );
    assert_eq!(
        validate_texture_copy_src_format(TextureFormat::Depth24PlusStencil8, all),
        Ok(())
    );
    assert_eq!(
        validate_texture_copy_dst_format(TextureFormat::Depth24PlusStencil8, depth_only),
        Err(TransferError::CopyToForbiddenTextureFormatAspect {
            format: TextureFormat::Depth24PlusStencil8,
            aspect: depth_only,
        })
    );
    assert_eq!(
        validate_texture_copy_dst_format(TextureFormat::Depth24PlusStencil8, stencil_only),
        Ok(())
    );
    assert_eq!(
        validate_texture_copy_dst_format(TextureFormat::Depth24PlusStencil8, all),
        Ok(())
    );

    // Depth32Float may be read but not written.
    for aspect in [all, depth_only, stencil_only] {
        assert_eq!(
            validate_texture_copy_src_format(TextureFormat::Depth32Float, aspect),
            Ok(())
        );
        assert_eq!(
            validate_texture_copy_dst_format(TextureFormat::Depth32Float, aspect),
            Err(TransferError::CopyToForbiddenTextureFormat(
                TextureFormat::Depth32Float
            ))
        );
    }

    // Depth32FloatStencil8 may be read as any aspect, and written only as
    // stencil (or all).
    assert_eq!(
        validate_texture_copy_src_format(TextureFormat::Depth32FloatStencil8, depth_only),
        Ok(())
    );
    assert_eq!(
        validate_texture_copy_src_format(TextureFormat::Depth32FloatStencil8, all),
        Ok(())
    );
    assert_eq!(
        validate_texture_copy_dst_format(TextureFormat::Depth32FloatStencil8, depth_only),
        Err(TransferError::CopyToForbiddenTextureFormatAspect {
            format: TextureFormat::Depth32FloatStencil8,
            aspect: depth_only,
        })
    );
    assert_eq!(
        validate_texture_copy_dst_format(TextureFormat::Depth32FloatStencil8, stencil_only),
        Ok(())
    );
    assert_eq!(
        validate_texture_copy_dst_format(TextureFormat::Depth32FloatStencil8, all),
        Ok(())
    );

    // Ordinary color and compressed formats are allowed in both directions for
    // every aspect.
    for format in [
        TextureFormat::Rgba8Unorm,
        TextureFormat::Bc1RgbaUnorm,
        TextureFormat::Etc2Rgba8Unorm,
        TextureFormat::Astc {
            block: AstcBlock::B4x4,
            channel: AstcChannel::Unorm,
        },
        TextureFormat::NV12,
        TextureFormat::Stencil8,
        TextureFormat::Depth16Unorm,
        TextureFormat::Depth24Plus,
    ] {
        for aspect in [all, depth_only, stencil_only] {
            let expected_src_ok = format != TextureFormat::Depth24Plus;
            assert_eq!(
                validate_texture_copy_src_format(format, aspect).is_ok(),
                expected_src_ok,
                "src format={:?} aspect={:?}",
                format,
                aspect
            );
            let expected_dst_ok =
                format != TextureFormat::Depth24Plus && format != TextureFormat::Depth32Float;
            assert_eq!(
                validate_texture_copy_dst_format(format, aspect).is_ok(),
                expected_dst_ok,
                "dst format={:?} aspect={:?}",
                format,
                aspect
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Focused literal tests for the remaining validation cases
// ---------------------------------------------------------------------------

#[test]
fn validate_linear_compressed_dense_and_padded_literals() {
    // Bc1 8x8, dense: 2x2 blocks * 8 bytes = 32 bytes; row stride 16.
    // A two-row copy must explicitly specify bytes_per_row.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(16), None),
            TextureFormat::Bc1RgbaUnorm,
            TextureAspect::All,
            32,
            CopySide::Src,
            &rgba8_size(8, 8, 1),
        ),
        Ok((32, 32, true))
    );

    // Bc1 8x8, bytes_per_row=32 (padded): row stride 32,
    // image_bytes_dense = 32 + 16 = 48, image_stride_bytes = 32 * 2 = 64.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(32), None),
            TextureFormat::Bc1RgbaUnorm,
            TextureAspect::All,
            48,
            CopySide::Src,
            &rgba8_size(8, 8, 1),
        ),
        Ok((48, 64, false))
    );

    // Bc1 8x8 with rows_per_image=2 and bytes_per_row=32.
    // image_bytes_dense = 32 + 16 = 48; image_stride_bytes = 32*2 = 64.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(32), Some(2)),
            TextureFormat::Bc1RgbaUnorm,
            TextureAspect::All,
            48,
            CopySide::Src,
            &rgba8_size(8, 8, 1),
        ),
        Ok((48, 64, false))
    );

    // Bc1 8x12 dense: 2x3 blocks * 8 bytes = 48 bytes; stride 48.
    // The three-row copy must explicitly specify bytes_per_row.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(16), None),
            TextureFormat::Bc1RgbaUnorm,
            TextureAspect::All,
            48,
            CopySide::Src,
            &rgba8_size(8, 12, 1),
        ),
        Ok((48, 48, true))
    );

    // Initial bytes_per_row too small is rejected by get_info before
    // validate_linear_texture_data alignment/bounds checks.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(15), None),
            TextureFormat::Bc1RgbaUnorm,
            TextureAspect::All,
            u64::MAX,
            CopySide::Src,
            &rgba8_size(8, 8, 1),
        ),
        Err(TransferError::InvalidBytesPerRow)
    );

    // rows_per_image too small is likewise InvalidRowsPerImage.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(32), Some(1)),
            TextureFormat::Bc1RgbaUnorm,
            TextureAspect::All,
            u64::MAX,
            CopySide::Src,
            &rgba8_size(8, 8, 1),
        ),
        Err(TransferError::InvalidRowsPerImage)
    );
}

#[test]
fn validate_linear_depth_stencil_and_planar_aspects() {
    // Depth16Unorm is copyable in both directions (2-byte texels).
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, None),
            TextureFormat::Depth16Unorm,
            TextureAspect::All,
            16,
            CopySide::Src,
            &rgba8_size(8, 1, 1),
        ),
        Ok((16, 16, true))
    );

    // Depth32Float can be a copy source (not a destination; see format
    // restriction tests): 4-byte texels, 8 texels -> 32 bytes.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, None),
            TextureFormat::Depth32Float,
            TextureAspect::All,
            32,
            CopySide::Src,
            &rgba8_size(8, 1, 1),
        ),
        Ok((32, 32, true))
    );

    // Depth24Plus has no block copy size: explicit InvalidFormatAspect.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, None),
            TextureFormat::Depth24Plus,
            TextureAspect::All,
            u64::MAX,
            CopySide::Src,
            &rgba8_size(4, 4, 1),
        ),
        Err(TransferError::InvalidFormatAspect {
            format: TextureFormat::Depth24Plus,
            aspect: TextureAspect::All,
        })
    );

    // Depth24PlusStencil8: stencil-only is copyable (1 byte per texel).
    // The three-row copy must specify bytes_per_row.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, Some(4), None),
            TextureFormat::Depth24PlusStencil8,
            TextureAspect::StencilOnly,
            12,
            CopySide::Src,
            &rgba8_size(4, 3, 1),
        ),
        Ok((12, 12, true))
    );
    // ... but depth-only has no block copy size and is rejected explicitly.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, None),
            TextureFormat::Depth24PlusStencil8,
            TextureAspect::DepthOnly,
            u64::MAX,
            CopySide::Src,
            &rgba8_size(4, 3, 1),
        ),
        Err(TransferError::InvalidFormatAspect {
            format: TextureFormat::Depth24PlusStencil8,
            aspect: TextureAspect::DepthOnly,
        })
    );
    // ... and the format-level source check reports the same direction rule.
    assert_eq!(
        validate_texture_copy_src_format(
            TextureFormat::Depth24PlusStencil8,
            TextureAspect::DepthOnly
        ),
        Err(TransferError::CopyFromForbiddenTextureFormatAspect {
            format: TextureFormat::Depth24PlusStencil8,
            aspect: TextureAspect::DepthOnly,
        })
    );

    // NV12 plane 0 (1-byte block) and plane 1 (2-byte block).
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, None),
            TextureFormat::NV12,
            TextureAspect::Plane0,
            8,
            CopySide::Src,
            &rgba8_size(8, 1, 1),
        ),
        Ok((8, 8, true))
    );
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, None),
            TextureFormat::NV12,
            TextureAspect::Plane1,
            16,
            CopySide::Src,
            &rgba8_size(8, 1, 1),
        ),
        Ok((16, 16, true))
    );
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, None),
            TextureFormat::NV12,
            TextureAspect::Plane0,
            u64::MAX,
            CopySide::Src,
            &rgba8_size(8, 2, 1),
        ),
        Err(TransferError::UnspecifiedBytesPerRow)
    );
    // NV12 with aspect All has no block copy size.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, None),
            TextureFormat::NV12,
            TextureAspect::All,
            u64::MAX,
            CopySide::Src,
            &rgba8_size(8, 1, 1),
        ),
        Err(TransferError::InvalidFormatAspect {
            format: TextureFormat::NV12,
            aspect: TextureAspect::All,
        })
    );

    // P010 plane 0 uses 2-byte blocks and plane 1 uses 4-byte blocks.
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, None),
            TextureFormat::P010,
            TextureAspect::Plane0,
            16,
            CopySide::Src,
            &rgba8_size(8, 1, 1),
        ),
        Ok((16, 16, true))
    );
    assert_eq!(
        validate_linear_texture_data(
            &layout(0, None, None),
            TextureFormat::P010,
            TextureAspect::Plane1,
            32,
            CopySide::Src,
            &rgba8_size(8, 1, 1),
        ),
        Ok((32, 32, true))
    );
}

#[test]
fn copy_side_spelling_and_aliases() {
    assert_eq!(CopySide::Src, CopySide::Source);
    assert_eq!(CopySide::Dst, CopySide::Destination);
    assert_ne!(CopySide::Src, CopySide::Dst);
}

// ---------------------------------------------------------------------------
// validate_texture_buffer_copy: sample count, aspect, and alignment checks
// ---------------------------------------------------------------------------

fn dense_layout() -> TexelCopyBufferLayout {
    layout(0, None, None)
}

#[test]
fn validate_texture_buffer_copy_sample_count_and_aspect() {
    let all = TextureAspect::All;
    let dense = dense_layout();
    let no_features = Features::empty();

    // Multisampled textures are rejected first.
    for sample_count in [0u32, 2, 4, 8, 16] {
        assert_eq!(
            validate_texture_buffer_copy(
                TextureFormat::Rgba8Unorm,
                all,
                sample_count,
                &dense,
                true,
                no_features,
            ),
            Err(TransferError::InvalidSampleCount { sample_count })
        );
    }
    // Sample count is checked before the aspect.
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Depth24PlusStencil8,
            all,
            4,
            &dense,
            true,
            no_features,
        ),
        Err(TransferError::InvalidSampleCount { sample_count: 4 })
    );

    // Single-aspect color copy with a valid layout is accepted.
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Rgba8Unorm,
            all,
            1,
            &dense,
            true,
            no_features,
        ),
        Ok(())
    );

    // `All` covers more than one aspect for combined depth/stencil and
    // multi-planar formats.
    for format in [
        TextureFormat::Depth24PlusStencil8,
        TextureFormat::Depth32FloatStencil8,
        TextureFormat::NV12,
        TextureFormat::P010,
    ] {
        assert_eq!(
            validate_texture_buffer_copy(format, all, 1, &dense, true, no_features),
            Err(TransferError::CopyAspectNotOne),
            "format={:?}",
            format
        );
    }

    // An aspect that does not exist on the format is not a single aspect.
    for (format, aspect) in [
        (TextureFormat::Rgba8Unorm, TextureAspect::DepthOnly),
        (TextureFormat::Rgba8Unorm, TextureAspect::StencilOnly),
        (TextureFormat::Rgba8Unorm, TextureAspect::Plane0),
        (TextureFormat::NV12, TextureAspect::Plane2),
        (TextureFormat::NV12, TextureAspect::DepthOnly),
        (TextureFormat::Depth24Plus, TextureAspect::StencilOnly),
        (TextureFormat::Stencil8, TextureAspect::DepthOnly),
        (TextureFormat::Depth16Unorm, TextureAspect::StencilOnly),
    ] {
        assert_eq!(
            validate_texture_buffer_copy(format, aspect, 1, &dense, true, no_features),
            Err(TransferError::CopyAspectNotOne),
            "format={:?} aspect={:?}",
            format,
            aspect
        );
    }

    // Aspects that do exist and select one are accepted when they have a
    // block copy size.
    for (format, aspect) in [
        (TextureFormat::Depth24PlusStencil8, TextureAspect::StencilOnly),
        (TextureFormat::Depth32FloatStencil8, TextureAspect::DepthOnly),
        (TextureFormat::Depth32FloatStencil8, TextureAspect::StencilOnly),
        (TextureFormat::NV12, TextureAspect::Plane0),
        (TextureFormat::NV12, TextureAspect::Plane1),
        (TextureFormat::P010, TextureAspect::Plane0),
        (TextureFormat::P010, TextureAspect::Plane1),
        (TextureFormat::Stencil8, TextureAspect::StencilOnly),
        (TextureFormat::Depth16Unorm, TextureAspect::DepthOnly),
        (TextureFormat::Bc1RgbaUnorm, TextureAspect::All),
    ] {
        assert_eq!(
            validate_texture_buffer_copy(format, aspect, 1, &dense, true, no_features),
            Ok(()),
            "format={:?} aspect={:?}",
            format,
            aspect
        );
    }

    // A single aspect with no texel block copy size is an explicit error,
    // never a panic.
    for (format, aspect) in [
        (TextureFormat::Depth24Plus, all),
        (TextureFormat::Depth24PlusStencil8, TextureAspect::DepthOnly),
    ] {
        assert_eq!(
            validate_texture_buffer_copy(format, aspect, 1, &dense, true, no_features),
            Err(TransferError::InvalidFormatAspect { format, aspect }),
            "format={:?} aspect={:?}",
            format,
            aspect
        );
    }

    // Aspect validation precedes offset alignment.
    let unaligned = layout(1, None, None);
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::NV12,
            all,
            1,
            &unaligned,
            true,
            no_features,
        ),
        Err(TransferError::CopyAspectNotOne)
    );
}

#[test]
fn validate_texture_buffer_copy_offset_and_row_alignment() {
    let all = TextureAspect::All;
    let no_features = Features::empty();
    let unrestricted = Features::UNRESTRICTED_BYTES_PER_ROW;

    // Rgba8Unorm: block copy size 4, offset alignment 4.
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Rgba8Unorm,
            all,
            1,
            &layout(0, None, None),
            true,
            no_features,
        ),
        Ok(())
    );
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Rgba8Unorm,
            all,
            1,
            &layout(2, None, None),
            true,
            no_features,
        ),
        Err(TransferError::UnalignedBufferOffset(2))
    );
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Rgba8Unorm,
            all,
            1,
            &layout(4, None, None),
            true,
            no_features,
        ),
        Ok(())
    );

    // aligned = false skips both alignment checks.
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Rgba8Unorm,
            all,
            1,
            &layout(1, Some(3), None),
            false,
            no_features,
        ),
        Ok(())
    );

    // Default row alignment is 256 bytes, regardless of block size.
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Rgba8Unorm,
            all,
            1,
            &layout(0, Some(6), None),
            true,
            no_features,
        ),
        Err(TransferError::UnalignedBytesPerRow {
            bytes_per_row: 6,
            alignment: 256,
        })
    );
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Rgba8Unorm,
            all,
            1,
            &layout(0, Some(256), None),
            true,
            no_features,
        ),
        Ok(())
    );
    // Zero is a multiple of every alignment.
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Rgba8Unorm,
            all,
            1,
            &layout(0, Some(0), None),
            true,
            no_features,
        ),
        Ok(())
    );

    // With UNRESTRICTED_BYTES_PER_ROW, the row alignment is the block copy
    // size (4 for Rgba8Unorm).
    for bytes_per_row in [4u32, 8, 12, 256] {
        assert_eq!(
            validate_texture_buffer_copy(
                TextureFormat::Rgba8Unorm,
                all,
                1,
                &layout(0, Some(bytes_per_row), None),
                true,
                unrestricted,
            ),
            Ok(()),
            "bytes_per_row={bytes_per_row}"
        );
    }
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Rgba8Unorm,
            all,
            1,
            &layout(0, Some(6), None),
            true,
            unrestricted,
        ),
        Err(TransferError::UnalignedBytesPerRow {
            bytes_per_row: 6,
            alignment: 4,
        })
    );

    // Offset alignment is checked before row alignment.
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Rgba8Unorm,
            all,
            1,
            &layout(2, Some(6), None),
            true,
            no_features,
        ),
        Err(TransferError::UnalignedBufferOffset(2))
    );

    // Depth/stencil formats always use the fixed 4-byte offset alignment,
    // even when the block copy size is 1 or 2.
    // Depth16Unorm: block size 2, depth/stencil -> offset alignment 4.
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Depth16Unorm,
            all,
            1,
            &layout(2, None, None),
            true,
            no_features,
        ),
        Err(TransferError::UnalignedBufferOffset(2))
    );
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Depth16Unorm,
            all,
            1,
            &layout(4, None, None),
            true,
            no_features,
        ),
        Ok(())
    );
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Depth16Unorm,
            all,
            1,
            &layout(4, Some(2), None),
            true,
            no_features,
        ),
        Err(TransferError::UnalignedBytesPerRow {
            bytes_per_row: 2,
            alignment: 256,
        })
    );
    // Unrestricted rows use the block copy size (2) for depth/stencil too.
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Depth16Unorm,
            all,
            1,
            &layout(4, Some(2), None),
            true,
            unrestricted,
        ),
        Ok(())
    );

    // Depth24PlusStencil8 stencil aspect: block size 1 but offset alignment 4.
    let stencil = TextureAspect::StencilOnly;
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Depth24PlusStencil8,
            stencil,
            1,
            &layout(1, None, None),
            true,
            no_features,
        ),
        Err(TransferError::UnalignedBufferOffset(1))
    );
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Depth24PlusStencil8,
            stencil,
            1,
            &layout(4, Some(1), None),
            true,
            unrestricted,
        ),
        Ok(())
    );

    // Bc1RgbaUnorm: block copy size 8, offset alignment 8.
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Bc1RgbaUnorm,
            all,
            1,
            &layout(4, None, None),
            true,
            no_features,
        ),
        Err(TransferError::UnalignedBufferOffset(4))
    );
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Bc1RgbaUnorm,
            all,
            1,
            &layout(8, Some(16), None),
            true,
            unrestricted,
        ),
        Ok(())
    );
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Bc1RgbaUnorm,
            all,
            1,
            &layout(8, Some(4), None),
            true,
            unrestricted,
        ),
        Err(TransferError::UnalignedBytesPerRow {
            bytes_per_row: 4,
            alignment: 8,
        })
    );
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Bc1RgbaUnorm,
            all,
            1,
            &layout(8, Some(16), None),
            true,
            no_features,
        ),
        Err(TransferError::UnalignedBytesPerRow {
            bytes_per_row: 16,
            alignment: 256,
        })
    );

    // NV12 planes: plane 0 has 1-byte blocks, plane 1 has 2-byte blocks.
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::NV12,
            TextureAspect::Plane0,
            1,
            &layout(3, None, None),
            true,
            no_features,
        ),
        Ok(())
    );
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::NV12,
            TextureAspect::Plane1,
            1,
            &layout(1, None, None),
            true,
            no_features,
        ),
        Err(TransferError::UnalignedBufferOffset(1))
    );
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::NV12,
            TextureAspect::Plane1,
            1,
            &layout(2, None, None),
            true,
            no_features,
        ),
        Ok(())
    );

    // Depth32Float is a depth/stencil format with a 4-byte block size.
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Depth32Float,
            all,
            1,
            &layout(2, None, None),
            true,
            no_features,
        ),
        Err(TransferError::UnalignedBufferOffset(2))
    );

    // Sample count still wins over alignment errors.
    assert_eq!(
        validate_texture_buffer_copy(
            TextureFormat::Rgba8Unorm,
            all,
            4,
            &layout(2, Some(6), None),
            true,
            no_features,
        ),
        Err(TransferError::InvalidSampleCount { sample_count: 4 })
    );
}
