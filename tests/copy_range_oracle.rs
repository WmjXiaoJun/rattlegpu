//! Golden vectors and boundary tests for `validate_texture_copy_range`.
//!
//! There is no `wgpu-core` dev-dependency (the upstream function lives in
//! `wgpu-core`, not `wgpu-types`). Every expected value below is instead a
//! literal `CopyRange` / `TransferError` built from this crate's own types,
//! derived from the pinned upstream implementation in
//! `/tmp/wgpu-src/wgpu-core__src__command__transfer.rs`
//! (`validate_texture_copy_range`, its `check_dimension` closure, and the
//! `CopyRange` / `TextureCopyBase` / `TextureSelector` / `CopyExtent` types)
//! plus the WebGPU "validating GPUTexelCopyTextureInfo" / "validating texture
//! copy range" algorithms.
//!
//! Check order under test (upstream `C-transfer:491-651`):
//!
//! 1. aspect validity (`InvalidTextureAspect`);
//! 2. block dimensions for alignment: `size_multiple_requirement()` for an
//!    all-plane multi-planar copy, `block_dimensions()` otherwise;
//! 3. mip level range (`InvalidTextureMipLevel`);
//! 4. logical plane extent (`plane_size`) then physical rounding;
//! 5. bounds X, Y, Z: exact-size rule first (`UnsupportedPartialTransfer`),
//!    then overrun (`TextureOverrun`);
//! 6. origin/size alignment X, Y, width, height;
//! 7. D1/D2/D3 layer mapping.

use wgpu_rattle::copy::{
    plane_size, validate_texture_copy_range, CopyRange, CopySide, TexelCopyTextureInfo,
    TransferError,
};
use wgpu_rattle::extent::{Extent3d, TextureDimension};
use wgpu_rattle::flags::TextureUsages;
use wgpu_rattle::format::{TextureAspect as A, TextureFormat as F};
use wgpu_rattle::origin::{
    CopyExtent, Origin2d, Origin3d, TextureCopyBase, TextureErrorDimension as Axis,
    TextureSelector,
};
use wgpu_rattle::texture::TextureDescriptor;

const SRC: CopySide = CopySide::Src;
const DST: CopySide = CopySide::Dst;

// ---------------------------------------------------------------------------
// Builders
// ---------------------------------------------------------------------------

fn e(width: u32, height: u32, depth_or_array_layers: u32) -> Extent3d {
    Extent3d {
        width,
        height,
        depth_or_array_layers,
    }
}

fn o(x: u32, y: u32, z: u32) -> Origin3d {
    Origin3d { x, y, z }
}

fn view(mip_level: u32, origin: Origin3d, aspect: A) -> TexelCopyTextureInfo {
    TexelCopyTextureInfo {
        mip_level,
        origin,
        aspect,
    }
}

fn desc(
    format: F,
    dimension: TextureDimension,
    size: Extent3d,
    mip_level_count: u32,
    sample_count: u32,
) -> TextureDescriptor {
    TextureDescriptor {
        size,
        mip_level_count,
        sample_count,
        dimension,
        format,
        usage: TextureUsages::COPY_SRC.union(TextureUsages::COPY_DST),
        texture_binding_view_dimension: None,
    }
}

fn d1(format: F, width: u32) -> TextureDescriptor {
    desc(format, TextureDimension::D1, e(width, 1, 1), 1, 1)
}

fn d2(format: F, width: u32, height: u32, layers: u32, mips: u32) -> TextureDescriptor {
    desc(
        format,
        TextureDimension::D2,
        e(width, height, layers),
        mips,
        1,
    )
}

fn d2_ms(
    format: F,
    width: u32,
    height: u32,
    layers: u32,
    mips: u32,
    samples: u32,
) -> TextureDescriptor {
    desc(
        format,
        TextureDimension::D2,
        e(width, height, layers),
        mips,
        samples,
    )
}

fn d3(format: F, width: u32, height: u32, depth: u32, mips: u32) -> TextureDescriptor {
    desc(
        format,
        TextureDimension::D3,
        e(width, height, depth),
        mips,
        1,
    )
}

fn run(
    desc: &TextureDescriptor,
    texture_copy_view: TexelCopyTextureInfo,
    copy_size: Extent3d,
    side: CopySide,
) -> Result<CopyRange, TransferError> {
    validate_texture_copy_range(&texture_copy_view, desc, side, &copy_size)
}

/// Build the expected `CopyRange` field by field.
///
/// `copy_extent` is `(width, height, depth)`; `base_origin` is the origin in
/// upstream's `hal::TextureCopyBase` (for D2 its z is 0; for D3 its z is the
/// depth-slice origin); `layers` is `(layer_start, layer_end)` as stored in
/// `TextureSelector`.
#[allow(clippy::too_many_arguments)]
fn range(
    copy_extent: (u32, u32, u32),
    base_origin: Origin3d,
    array_layer: u32,
    mip_level: u32,
    aspect: A,
    array_layer_count: u32,
    layers: (u32, u32),
) -> CopyRange {
    CopyRange {
        copy_extent: CopyExtent {
            width: copy_extent.0,
            height: copy_extent.1,
            depth: copy_extent.2,
        },
        base: TextureCopyBase {
            origin: base_origin,
            array_layer,
            mip_level,
            aspect,
        },
        array_layer_count,
        selector: TextureSelector {
            mip_level,
            layer_start: layers.0,
            layer_end: layers.1,
        },
    }
}

fn overrun(
    start: u32,
    end: u32,
    texture_size: u32,
    dimension: Axis,
    plane: Option<u32>,
    side: CopySide,
) -> TransferError {
    TransferError::TextureOverrun {
        start_offset: start,
        end_offset: end,
        texture_size,
        dimension,
        side,
        plane,
    }
}

fn partial(
    format: F,
    sample_count: u32,
    start: u32,
    end: u32,
    texture_size: u32,
    dimension: Axis,
    side: CopySide,
) -> TransferError {
    TransferError::UnsupportedPartialTransfer {
        format,
        sample_count,
        start_offset: start,
        end_offset: end,
        texture_size,
        dimension,
        side,
    }
}

fn aspect_error(format: F, aspect: A) -> TransferError {
    TransferError::InvalidTextureAspect { format, aspect }
}

// ---------------------------------------------------------------------------
// Upstream literal vectors: D1 / D2 / D3 mapping
// ---------------------------------------------------------------------------

#[test]
fn d1_copy_range_maps_to_single_layer() {
    let d = d1(F::Rgba8Unorm, 8);

    // D1 8x1x1, copy (8,1,1): depth 1, array layers 1, selector layers 0..1,
    // origin.z 0.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(8, 1, 1), SRC),
        Ok(range(
            (8, 1, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );

    // A sub-range in X keeps the D1 one-layer mapping.
    assert_eq!(
        run(&d, view(0, o(3, 0, 0), A::All), e(5, 1, 1), SRC),
        Ok(range(
            (5, 1, 1),
            o(3, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );

    // D1 always maps to one layer, even when the copy Z extent is zero.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(8, 1, 0), SRC),
        Ok(range(
            (8, 1, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );

    // Z is still checked against the D1 extent depth of 1.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(8, 1, 2), SRC),
        Err(overrun(0, 2, 1, Axis::Z, None, SRC))
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 1), A::All), e(8, 1, 1), SRC),
        Err(overrun(1, 2, 1, Axis::Z, None, SRC))
    );

    // The unused Y dimension must be 0 (unless its copy height is 0).
    assert_eq!(
        run(&d, view(0, o(0, 1, 0), A::All), e(8, 1, 1), SRC),
        Err(overrun(1, 2, 1, Axis::Y, None, SRC))
    );

    // D1 textures have no mip levels beyond 0.
    assert_eq!(
        run(&d, view(1, o(0, 0, 0), A::All), e(8, 1, 0), SRC),
        Err(TransferError::InvalidTextureMipLevel {
            level: 1,
            total: 1
        })
    );
}

#[test]
fn d2_copy_range_uses_mip_extent_and_layer_range() {
    let d = d2(F::Rgba8Unorm, 8, 8, 4, 3);

    // D2 8x8x4 mips3, mip2, origin z=1, copy z=2: mip2 extent is 2x2x4,
    // layers 1..3, hal copy depth 1.
    assert_eq!(
        run(&d, view(2, o(0, 0, 1), A::All), e(2, 2, 2), SRC),
        Ok(range(
            (2, 2, 1),
            o(0, 0, 0),
            1,
            2,
            A::All,
            2,
            (1, 3)
        ))
    );

    // A later layer subset at the same mip: layers 2..4.
    assert_eq!(
        run(&d, view(2, o(0, 0, 2), A::All), e(2, 2, 2), SRC),
        Ok(range(
            (2, 2, 1),
            o(0, 0, 0),
            2,
            2,
            A::All,
            2,
            (2, 4)
        ))
    );

    // Z overrun at mip2: 4 layers, origin z=2, depth 3 -> 2..5 > 4.
    assert_eq!(
        run(&d, view(2, o(0, 0, 2), A::All), e(2, 2, 3), SRC),
        Err(overrun(2, 5, 4, Axis::Z, None, SRC))
    );

    // mip1 extent is 4x4.
    assert_eq!(
        run(&d, view(1, o(0, 0, 0), A::All), e(4, 4, 1), SRC),
        Ok(range(
            (4, 4, 1),
            o(0, 0, 0),
            0,
            1,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(1, o(0, 0, 0), A::All), e(5, 4, 1), SRC),
        Err(overrun(0, 5, 4, Axis::X, None, SRC))
    );

    // Origin z is an array-layer index for D2, not depth: the base origin.z is
    // always 0 and array_layer is origin.z.
    assert_eq!(
        run(&d, view(0, o(0, 0, 3), A::All), e(8, 8, 1), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            3,
            0,
            A::All,
            1,
            (3, 4)
        ))
    );

    // origin z == layer count with depth 1 overruns.
    assert_eq!(
        run(&d, view(0, o(0, 0, 4), A::All), e(8, 8, 1), SRC),
        Err(overrun(4, 5, 4, Axis::Z, None, SRC))
    );
}

#[test]
fn d3_copy_range_uses_depth_slices() {
    let d = d3(F::Rgba8Unorm, 8, 8, 4, 2);

    // D3 8x8x4 mips2, mip1, origin z=1, copy z=1: mip1 extent is 4x4x2,
    // origin.z 1, hal copy depth 1, one array layer.
    assert_eq!(
        run(&d, view(1, o(0, 0, 1), A::All), e(4, 4, 1), SRC),
        Ok(range(
            (4, 4, 1),
            o(0, 0, 1),
            0,
            1,
            A::All,
            1,
            (0, 1)
        ))
    );

    // Copy both depth slices at mip1: depth 2, one array layer.
    assert_eq!(
        run(&d, view(1, o(0, 0, 0), A::All), e(4, 4, 2), SRC),
        Ok(range(
            (4, 4, 2),
            o(0, 0, 0),
            0,
            1,
            A::All,
            1,
            (0, 1)
        ))
    );

    // Z overrun at mip1 (extent depth 2).
    assert_eq!(
        run(&d, view(1, o(0, 0, 2), A::All), e(4, 4, 1), SRC),
        Err(overrun(2, 3, 2, Axis::Z, None, SRC))
    );

    // X/Y subsetting is allowed for a color D3 texture; origin.z and copy
    // depth are preserved.
    assert_eq!(
        run(&d, view(0, o(4, 0, 2), A::All), e(4, 8, 2), SRC),
        Ok(range(
            (4, 8, 2),
            o(4, 0, 2),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );

    // X then Y then Z overruns on a D3 texture.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(9, 8, 1), SRC),
        Err(overrun(0, 9, 8, Axis::X, None, SRC))
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(8, 9, 1), SRC),
        Err(overrun(0, 9, 8, Axis::Y, None, SRC))
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 3), A::All), e(8, 8, 2), SRC),
        Err(overrun(3, 5, 4, Axis::Z, None, SRC))
    );

    // Zero depth at the end of the slice range is in bounds; the selector is
    // still the single layer 0..1.
    assert_eq!(
        run(&d, view(1, o(0, 0, 2), A::All), e(4, 4, 0), SRC),
        Ok(range(
            (4, 4, 0),
            o(0, 0, 2),
            0,
            1,
            A::All,
            1,
            (0, 1)
        ))
    );

    // Mip levels are checked for D3 as for every other dimension.
    assert_eq!(
        run(&d, view(2, o(0, 0, 0), A::All), e(1, 1, 1), SRC),
        Err(TransferError::InvalidTextureMipLevel {
            level: 2,
            total: 2
        })
    );
}

// ---------------------------------------------------------------------------
// Compressed formats: block alignment and physical rounding
// ---------------------------------------------------------------------------

#[test]
fn bc1_alignment_and_compressed_physical_rounding() {
    let d = d2(F::Bc1RgbaUnorm, 8, 8, 1, 1);

    // Full 8x8 BC1 copy: 4x4 blocks, two blocks per dimension.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(8, 8, 1), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );

    // A block-aligned 4x4 sub-range at (4,4).
    assert_eq!(
        run(&d, view(0, o(4, 4, 0), A::All), e(4, 4, 1), SRC),
        Ok(range(
            (4, 4, 1),
            o(4, 4, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );

    // Upstream vector: BC1 8x8, origin (1,0,0), copy (8,8,1). The overrun is
    // reported before the misaligned origin (C-transfer:571-604).
    assert_eq!(
        run(&d, view(0, o(1, 0, 0), A::All), e(8, 8, 1), SRC),
        Err(overrun(1, 9, 8, Axis::X, None, SRC))
    );

    // In-bounds unaligned origin x.
    assert_eq!(
        run(&d, view(0, o(1, 0, 0), A::All), e(4, 4, 1), SRC),
        Err(TransferError::UnalignedCopyOriginX)
    );
    // Unaligned origin y.
    assert_eq!(
        run(&d, view(0, o(0, 1, 0), A::All), e(4, 4, 1), SRC),
        Err(TransferError::UnalignedCopyOriginY)
    );
    // Unaligned width and height.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(6, 4, 1), SRC),
        Err(TransferError::UnalignedCopyWidth)
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(4, 6, 1), SRC),
        Err(TransferError::UnalignedCopyHeight)
    );

    // Alignment check order: origin.x, then origin.y, then width, then height.
    assert_eq!(
        run(&d, view(0, o(1, 1, 0), A::All), e(6, 6, 1), SRC),
        Err(TransferError::UnalignedCopyOriginX)
    );
    assert_eq!(
        run(&d, view(0, o(0, 1, 0), A::All), e(6, 6, 1), SRC),
        Err(TransferError::UnalignedCopyOriginY)
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(6, 6, 1), SRC),
        Err(TransferError::UnalignedCopyWidth)
    );

    // A 5x5 logical extent rounds up to 8x8 physically (two 4x4 blocks per
    // dimension), so a 4x4 copy at (4,4) is in bounds.
    let d5 = d2(F::Bc1RgbaUnorm, 5, 5, 1, 1);
    assert_eq!(
        run(&d5, view(0, o(4, 4, 0), A::All), e(4, 4, 1), SRC),
        Ok(range(
            (4, 4, 1),
            o(4, 4, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
    // Upstream `physical_size` gives 8x8, so the physically-full 8x8 copy is
    // accepted on a 5x5 descriptor.
    assert_eq!(
        run(&d5, view(0, o(0, 0, 0), A::All), e(8, 8, 1), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );

    // 12x12 mip1 is 6x6 logically; physical rounding makes it 8x8.
    let d12 = d2(F::Bc1RgbaUnorm, 12, 12, 1, 2);
    assert_eq!(
        run(&d12, view(1, o(0, 0, 0), A::All), e(8, 8, 1), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            0,
            1,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d12, view(1, o(4, 0, 0), A::All), e(8, 8, 1), SRC),
        Err(overrun(4, 12, 8, Axis::X, None, SRC))
    );

    // 9x9 mip2 is 2x2 logically; physical rounding makes it one 4x4 block.
    let d9 = d2(F::Bc1RgbaUnorm, 9, 9, 1, 3);
    assert_eq!(
        run(&d9, view(2, o(0, 0, 0), A::All), e(4, 4, 1), SRC),
        Ok(range(
            (4, 4, 1),
            o(0, 0, 0),
            0,
            2,
            A::All,
            1,
            (0, 1)
        ))
    );

    // The exact-size rule for a multisampled compressed texture compares
    // against the physical extent: a 5x5 BC1 texture is 8x8 physically, so an
    // 8x8 copy is the full-extent copy and a 4x4 copy is partial.
    let dms = d2_ms(F::Bc1RgbaUnorm, 5, 5, 1, 1, 4);
    assert_eq!(
        run(&dms, view(0, o(0, 0, 0), A::All), e(8, 8, 1), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&dms, view(0, o(0, 0, 0), A::All), e(4, 4, 1), SRC),
        Err(partial(F::Bc1RgbaUnorm, 4, 0, 4, 8, Axis::X, SRC))
    );
}

// ---------------------------------------------------------------------------
// NV12 / P010 multi-planar extents, subsampling and alignment
// ---------------------------------------------------------------------------

#[test]
fn nv12_all_planes_uses_luma_coordinates_and_size_multiple_alignment() {
    let d = d2(F::NV12, 4, 4, 1, 1);

    // All-plane copies are interpreted in plane 0 (luma) coordinates 4x4 and
    // must be aligned to the 2x2 size multiple requirement.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(4, 4, 1), SRC),
        Ok(range(
            (4, 4, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(2, 2, 1), SRC),
        Ok(range(
            (2, 2, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(0, o(2, 2, 0), A::All), e(2, 2, 1), SRC),
        Ok(range(
            (2, 2, 1),
            o(2, 2, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );

    // Misaligned origin / size for an all-plane copy.
    assert_eq!(
        run(&d, view(0, o(1, 0, 0), A::All), e(2, 2, 1), SRC),
        Err(TransferError::UnalignedCopyOriginX)
    );
    assert_eq!(
        run(&d, view(0, o(0, 1, 0), A::All), e(2, 2, 1), SRC),
        Err(TransferError::UnalignedCopyOriginY)
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(3, 4, 1), SRC),
        Err(TransferError::UnalignedCopyWidth)
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(4, 3, 1), SRC),
        Err(TransferError::UnalignedCopyHeight)
    );

    // Overrun diagnostics use `aspect.to_plane()`, which is None for All.
    assert_eq!(
        run(&d, view(0, o(3, 0, 0), A::All), e(2, 2, 1), SRC),
        Err(overrun(3, 5, 4, Axis::X, None, SRC))
    );
    assert_eq!(
        run(&d, view(0, o(0, 3, 0), A::All), e(2, 2, 1), SRC),
        Err(overrun(3, 5, 4, Axis::Y, None, SRC))
    );

    // An all-plane copy may still select a subset of layers (D2 mapping).
    let dl = d2(F::NV12, 4, 4, 4, 1);
    assert_eq!(
        run(&dl, view(0, o(0, 0, 1), A::All), e(4, 4, 2), SRC),
        Ok(range(
            (4, 4, 1),
            o(0, 0, 0),
            1,
            0,
            A::All,
            2,
            (1, 3)
        ))
    );
}

#[test]
fn nv12_plane0_and_plane1_use_plane_texels() {
    let d = d2(F::NV12, 4, 4, 1, 1);

    // Plane0 uses luma dimensions (4x4) and 1x1 block dimensions.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::Plane0), e(3, 3, 1), SRC),
        Ok(range(
            (3, 3, 1),
            o(0, 0, 0),
            0,
            0,
            A::Plane0,
            1,
            (0, 1)
        ))
    );
    // Single-plane copies do not require chroma alignment, even at odd
    // origins / odd sizes.
    assert_eq!(
        run(&d, view(0, o(1, 1, 0), A::Plane0), e(3, 3, 1), SRC),
        Ok(range(
            (3, 3, 1),
            o(1, 1, 0),
            0,
            0,
            A::Plane0,
            1,
            (0, 1)
        ))
    );

    // Plane1 is 2x2 (4/2 x 4/2) and also uses 1x1 block dimensions.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::Plane1), e(2, 2, 1), SRC),
        Ok(range(
            (2, 2, 1),
            o(0, 0, 0),
            0,
            0,
            A::Plane1,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(0, o(1, 1, 0), A::Plane1), e(1, 1, 1), SRC),
        Ok(range(
            (1, 1, 1),
            o(1, 1, 0),
            0,
            0,
            A::Plane1,
            1,
            (0, 1)
        ))
    );

    // Plane0 overruns carry plane Some(0).
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::Plane0), e(5, 4, 1), SRC),
        Err(overrun(0, 5, 4, Axis::X, Some(0), SRC))
    );
    assert_eq!(
        run(&d, view(0, o(1, 0, 0), A::Plane0), e(4, 4, 1), SRC),
        Err(overrun(1, 5, 4, Axis::X, Some(0), SRC))
    );
    assert_eq!(
        run(&d, view(0, o(0, 2, 0), A::Plane0), e(4, 3, 1), SRC),
        Err(overrun(2, 5, 4, Axis::Y, Some(0), SRC))
    );

    // Plane1 overruns carry plane Some(1) and the chroma extent (2x2).
    // Upstream literal vector: NV12 Plane1 copy (3,2,1) -> overrun X 0..3 of 2.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::Plane1), e(3, 2, 1), SRC),
        Err(overrun(0, 3, 2, Axis::X, Some(1), SRC))
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::Plane1), e(2, 3, 1), SRC),
        Err(overrun(0, 3, 2, Axis::Y, Some(1), SRC))
    );
    assert_eq!(
        run(&d, view(0, o(2, 1, 0), A::Plane1), e(1, 1, 1), SRC),
        Err(overrun(2, 3, 2, Axis::X, Some(1), SRC))
    );

    // Plane2 does not exist on a two-plane format.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::Plane2), e(1, 1, 1), SRC),
        Err(aspect_error(F::NV12, A::Plane2))
    );
}

#[test]
fn nv12_mips_shrink_plane_extents() {
    let d = d2(F::NV12, 8, 8, 1, 3);

    // mip2 logical luma extent is 2x2; plane1 is 1x1.
    assert_eq!(
        run(&d, view(2, o(0, 0, 0), A::All), e(2, 2, 1), SRC),
        Ok(range(
            (2, 2, 1),
            o(0, 0, 0),
            0,
            2,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(2, o(0, 0, 0), A::All), e(1, 1, 1), SRC),
        Err(TransferError::UnalignedCopyWidth)
    );
    assert_eq!(
        run(&d, view(2, o(0, 0, 0), A::Plane0), e(2, 2, 1), SRC),
        Ok(range(
            (2, 2, 1),
            o(0, 0, 0),
            0,
            2,
            A::Plane0,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(2, o(0, 0, 0), A::Plane1), e(1, 1, 1), SRC),
        Ok(range(
            (1, 1, 1),
            o(0, 0, 0),
            0,
            2,
            A::Plane1,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(2, o(0, 0, 0), A::Plane1), e(2, 2, 1), SRC),
        Err(overrun(0, 2, 1, Axis::X, Some(1), SRC))
    );

    // mip1: luma extent 4x4, plane1 extent 2x2.
    assert_eq!(
        run(&d, view(1, o(0, 0, 0), A::All), e(4, 4, 1), SRC),
        Ok(range(
            (4, 4, 1),
            o(0, 0, 0),
            0,
            1,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(1, o(0, 0, 0), A::Plane1), e(2, 2, 1), SRC),
        Ok(range(
            (2, 2, 1),
            o(0, 0, 0),
            0,
            1,
            A::Plane1,
            1,
            (0, 1)
        ))
    );
}

#[test]
fn p010_all_planes_and_individual_planes() {
    let d = d2(F::P010, 4, 4, 1, 1);

    // P010 all-planes: luma coordinates, 2x2 alignment.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(4, 4, 1), SRC),
        Ok(range(
            (4, 4, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(1, 1, 1), SRC),
        Err(TransferError::UnalignedCopyWidth)
    );
    assert_eq!(
        run(&d, view(0, o(1, 0, 0), A::All), e(2, 2, 1), SRC),
        Err(TransferError::UnalignedCopyOriginX)
    );

    // Plane0 is luma (4x4) with 1x1 block dimensions.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::Plane0), e(1, 1, 1), SRC),
        Ok(range(
            (1, 1, 1),
            o(0, 0, 0),
            0,
            0,
            A::Plane0,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(0, o(3, 3, 0), A::Plane0), e(1, 1, 1), SRC),
        Ok(range(
            (1, 1, 1),
            o(3, 3, 0),
            0,
            0,
            A::Plane0,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::Plane0), e(5, 4, 1), SRC),
        Err(overrun(0, 5, 4, Axis::X, Some(0), SRC))
    );

    // Plane1 is 2x2 at mip0 and uses 1x1 alignment.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::Plane1), e(2, 2, 1), SRC),
        Ok(range(
            (2, 2, 1),
            o(0, 0, 0),
            0,
            0,
            A::Plane1,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(0, o(1, 1, 0), A::Plane1), e(1, 1, 1), SRC),
        Ok(range(
            (1, 1, 1),
            o(1, 1, 0),
            0,
            0,
            A::Plane1,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::Plane1), e(3, 2, 1), SRC),
        Err(overrun(0, 3, 2, Axis::X, Some(1), SRC))
    );

    // P010 mips shrink exactly like NV12 (the chroma plane is 2x2 subsampled).
    let dm = d2(F::P010, 8, 8, 1, 3);
    assert_eq!(
        run(&dm, view(2, o(0, 0, 0), A::Plane1), e(1, 1, 1), SRC),
        Ok(range(
            (1, 1, 1),
            o(0, 0, 0),
            0,
            2,
            A::Plane1,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&dm, view(2, o(0, 0, 0), A::All), e(2, 2, 1), SRC),
        Ok(range(
            (2, 2, 1),
            o(0, 0, 0),
            0,
            2,
            A::All,
            1,
            (0, 1)
        ))
    );
}

// ---------------------------------------------------------------------------
// Aspect validity matrix
// ---------------------------------------------------------------------------

/// Run a full-mip0, full-format-extent copy for the given aspect.
///
/// NV12/P010 plane 1 is 4x4 for an 8x8 texture; every other valid aspect is
/// 8x8. Invalid aspects are still run with an in-bounds copy so the only
/// possible error is `InvalidTextureAspect`.
fn full_copy_with_aspect(format: F, aspect: A) -> Result<CopyRange, TransferError> {
    let d = d2(format, 8, 8, 1, 1);
    let copy_size = if format.is_multi_planar_format() && aspect == A::Plane1 {
        e(4, 4, 1)
    } else {
        e(8, 8, 1)
    };
    run(&d, view(0, o(0, 0, 0), aspect), copy_size, SRC)
}

#[test]
fn aspect_validity_matrix() {
    let valid: &[(F, A)] = &[
        (F::Rgba8Unorm, A::All),
        (F::R8Unorm, A::All),
        (F::Bc1RgbaUnorm, A::All),
        (F::Depth16Unorm, A::All),
        (F::Depth16Unorm, A::DepthOnly),
        (F::Depth32Float, A::All),
        (F::Depth32Float, A::DepthOnly),
        (F::Depth24Plus, A::All),
        (F::Depth24Plus, A::DepthOnly),
        (F::Stencil8, A::All),
        (F::Stencil8, A::StencilOnly),
        (F::Depth24PlusStencil8, A::All),
        (F::Depth24PlusStencil8, A::DepthOnly),
        (F::Depth24PlusStencil8, A::StencilOnly),
        (F::Depth32FloatStencil8, A::All),
        (F::Depth32FloatStencil8, A::DepthOnly),
        (F::Depth32FloatStencil8, A::StencilOnly),
        (F::NV12, A::All),
        (F::NV12, A::Plane0),
        (F::NV12, A::Plane1),
        (F::P010, A::All),
        (F::P010, A::Plane0),
        (F::P010, A::Plane1),
    ];
    for &(format, aspect) in valid {
        assert!(
            full_copy_with_aspect(format, aspect).is_ok(),
            "{format:?}/{aspect:?} should be a valid copy aspect"
        );
    }

    let invalid: &[(F, A)] = &[
        (F::Rgba8Unorm, A::DepthOnly),
        (F::Rgba8Unorm, A::StencilOnly),
        (F::Rgba8Unorm, A::Plane0),
        (F::Rgba8Unorm, A::Plane1),
        (F::Rgba8Unorm, A::Plane2),
        (F::R8Unorm, A::StencilOnly),
        (F::R8Unorm, A::Plane1),
        (F::Bc1RgbaUnorm, A::DepthOnly),
        (F::Bc1RgbaUnorm, A::Plane0),
        (F::Depth16Unorm, A::StencilOnly),
        (F::Depth16Unorm, A::Plane0),
        (F::Depth32Float, A::StencilOnly),
        (F::Depth32Float, A::Plane1),
        (F::Depth24Plus, A::StencilOnly),
        (F::Depth24Plus, A::Plane0),
        (F::Stencil8, A::DepthOnly),
        (F::Stencil8, A::Plane0),
        (F::Depth24PlusStencil8, A::Plane0),
        (F::Depth24PlusStencil8, A::Plane1),
        (F::Depth32FloatStencil8, A::Plane0),
        (F::NV12, A::DepthOnly),
        (F::NV12, A::StencilOnly),
        (F::NV12, A::Plane2),
        (F::P010, A::DepthOnly),
        (F::P010, A::StencilOnly),
        (F::P010, A::Plane2),
    ];
    for &(format, aspect) in invalid {
        assert_eq!(
            full_copy_with_aspect(format, aspect),
            Err(aspect_error(format, aspect)),
            "{format:?}/{aspect:?} should be an invalid copy aspect"
        );
    }
}

#[test]
fn invalid_aspect_precedes_mip_and_range_checks() {
    // Aspect validity is step 1, before the mip check, bounds or alignment.
    let d = d2(F::Rgba8Unorm, 8, 8, 1, 1);
    assert_eq!(
        run(
            &d,
            view(7, o(100, 100, 100), A::DepthOnly),
            e(99, 99, 99),
            SRC
        ),
        Err(aspect_error(F::Rgba8Unorm, A::DepthOnly))
    );
    assert_eq!(
        run(
            &d,
            view(0, o(100, 100, 100), A::Plane0),
            e(99, 99, 99),
            SRC
        ),
        Err(aspect_error(F::Rgba8Unorm, A::Plane0))
    );
    let n = d2(F::NV12, 4, 4, 1, 1);
    assert_eq!(
        run(
            &n,
            view(5, o(99, 99, 99), A::Plane2),
            e(99, 99, 99),
            SRC
        ),
        Err(aspect_error(F::NV12, A::Plane2))
    );
}

// ---------------------------------------------------------------------------
// Depth/stencil and multisampled exact-size rules
// ---------------------------------------------------------------------------

#[test]
fn depth_stencil_requires_exact_xy_but_allows_layer_subsets() {
    let d = d2(F::Depth32Float, 8, 8, 1, 1);

    // Full-extent copy is accepted.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(8, 8, 1), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );

    // Too small in X: UnsupportedPartialTransfer, not TextureOverrun.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(4, 8, 1), SRC),
        Err(partial(F::Depth32Float, 1, 0, 4, 8, Axis::X, SRC))
    );
    // Nonzero origin in X is also a partial transfer.
    assert_eq!(
        run(&d, view(0, o(4, 0, 0), A::All), e(4, 8, 1), SRC),
        Err(partial(F::Depth32Float, 1, 4, 8, 8, Axis::X, SRC))
    );
    // Too small in Y.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(8, 4, 1), SRC),
        Err(partial(F::Depth32Float, 1, 0, 4, 8, Axis::Y, SRC))
    );
    assert_eq!(
        run(&d, view(0, o(0, 1, 0), A::All), e(8, 7, 1), SRC),
        Err(partial(F::Depth32Float, 1, 1, 8, 8, Axis::Y, SRC))
    );
    // Zero-width copy is still a partial transfer on X.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(0, 8, 1), SRC),
        Err(partial(F::Depth32Float, 1, 0, 0, 8, Axis::X, SRC))
    );
    // The exact-size check runs before the overrun check.
    assert_eq!(
        run(&d, view(0, o(9, 0, 0), A::All), e(8, 8, 1), SRC),
        Err(partial(F::Depth32Float, 1, 9, 17, 8, Axis::X, SRC))
    );

    // A subset of array layers is allowed on a D2 depth texture.
    let dl = d2(F::Depth32Float, 8, 8, 4, 1);
    assert_eq!(
        run(&dl, view(0, o(0, 0, 1), A::All), e(8, 8, 2), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            1,
            0,
            A::All,
            2,
            (1, 3)
        ))
    );
    // Z never uses the exact-size rule: a zero-depth copy at the end of the
    // layer range is accepted.
    assert_eq!(
        run(&dl, view(0, o(0, 0, 4), A::All), e(8, 8, 0), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            4,
            0,
            A::All,
            0,
            (4, 4)
        ))
    );
    // Z overrun still applies.
    assert_eq!(
        run(&dl, view(0, o(0, 0, 3), A::All), e(8, 8, 2), SRC),
        Err(overrun(3, 5, 4, Axis::Z, None, SRC))
    );
    // The error echoes the destination side.
    assert_eq!(
        run(&dl, view(0, o(0, 0, 1), A::All), e(8, 4, 1), DST),
        Err(partial(F::Depth32Float, 1, 0, 4, 8, Axis::Y, DST))
    );

    // The exact-size rule uses the mip-level physical extent: mip2 of an 8x8
    // depth texture is 2x2.
    let dm = d2(F::Depth32Float, 8, 8, 1, 3);
    assert_eq!(
        run(&dm, view(2, o(0, 0, 0), A::All), e(2, 2, 1), SRC),
        Ok(range(
            (2, 2, 1),
            o(0, 0, 0),
            0,
            2,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&dm, view(2, o(0, 0, 0), A::All), e(1, 1, 1), SRC),
        Err(partial(F::Depth32Float, 1, 0, 1, 2, Axis::X, SRC))
    );
}

#[test]
fn depth24plusstencil8_aspects_are_range_valid() {
    let d = d2(F::Depth24PlusStencil8, 8, 8, 1, 1);

    // All, DepthOnly and StencilOnly are all valid aspects for copy range
    // validation. (DepthOnly has no texel block copy size, so the
    // direction-specific format check rejects it later; range validation does
    // not.)
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(8, 8, 1), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::DepthOnly), e(8, 8, 1), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            0,
            0,
            A::DepthOnly,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::StencilOnly), e(8, 8, 1), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            0,
            0,
            A::StencilOnly,
            1,
            (0, 1)
        ))
    );

    // Every aspect is subject to the depth-stencil exact-size rule.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(4, 8, 1), SRC),
        Err(partial(
            F::Depth24PlusStencil8,
            1,
            0,
            4,
            8,
            Axis::X,
            SRC
        ))
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::DepthOnly), e(8, 4, 1), SRC),
        Err(partial(
            F::Depth24PlusStencil8,
            1,
            0,
            4,
            8,
            Axis::Y,
            SRC
        ))
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::StencilOnly), e(8, 4, 1), SRC),
        Err(partial(
            F::Depth24PlusStencil8,
            1,
            0,
            4,
            8,
            Axis::Y,
            SRC
        ))
    );
}

#[test]
fn other_depth_stencil_formats_and_exact_size() {
    // Stencil8: All and StencilOnly are valid; exact-size applies.
    let s = d2(F::Stencil8, 8, 8, 1, 1);
    assert_eq!(
        run(&s, view(0, o(0, 0, 0), A::All), e(8, 8, 1), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&s, view(0, o(0, 0, 0), A::StencilOnly), e(8, 8, 1), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            0,
            0,
            A::StencilOnly,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&s, view(0, o(0, 0, 0), A::All), e(8, 4, 1), SRC),
        Err(partial(F::Stencil8, 1, 0, 4, 8, Axis::Y, SRC))
    );

    // Depth16Unorm.
    let d16 = d2(F::Depth16Unorm, 8, 8, 1, 1);
    assert_eq!(
        run(&d16, view(0, o(0, 0, 0), A::All), e(8, 8, 1), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d16, view(0, o(0, 0, 0), A::All), e(4, 8, 1), SRC),
        Err(partial(F::Depth16Unorm, 1, 0, 4, 8, Axis::X, SRC))
    );

    // Depth24Plus also passes range validation for a full copy; the
    // direction-specific format check is what rejects it later.
    let d24 = d2(F::Depth24Plus, 8, 8, 1, 1);
    assert_eq!(
        run(&d24, view(0, o(0, 0, 0), A::All), e(8, 8, 1), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d24, view(0, o(0, 0, 0), A::All), e(8, 4, 1), SRC),
        Err(partial(F::Depth24Plus, 1, 0, 4, 8, Axis::Y, SRC))
    );

    // Depth32FloatStencil8 DepthOnly.
    let d32s = d2(F::Depth32FloatStencil8, 8, 8, 1, 1);
    assert_eq!(
        run(&d32s, view(0, o(0, 0, 0), A::DepthOnly), e(8, 8, 1), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            0,
            0,
            A::DepthOnly,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d32s, view(0, o(0, 0, 0), A::DepthOnly), e(4, 8, 1), SRC),
        Err(partial(
            F::Depth32FloatStencil8,
            1,
            0,
            4,
            8,
            Axis::X,
            SRC
        ))
    );
}

#[test]
fn zero_size_copies_still_apply_exact_size_rules() {
    // Depth-stencil: a zero-size copy is a partial transfer on X.
    let depth = d2(F::Depth32Float, 8, 8, 1, 1);
    assert_eq!(
        run(&depth, view(0, o(0, 0, 0), A::All), e(0, 0, 0), SRC),
        Err(partial(F::Depth32Float, 1, 0, 0, 8, Axis::X, SRC))
    );

    // Multisampled: same.
    let ms = d2_ms(F::Rgba8Unorm, 8, 8, 1, 1, 4);
    assert_eq!(
        run(&ms, view(0, o(0, 0, 0), A::All), e(0, 0, 0), SRC),
        Err(partial(F::Rgba8Unorm, 4, 0, 0, 8, Axis::X, SRC))
    );
}

#[test]
fn multisampled_textures_require_exact_xy_and_allow_layer_subsets() {
    let d = d2_ms(F::Rgba8Unorm, 8, 8, 1, 1, 4);

    // Full-extent copy is accepted; sample_count > 1 only adds the exact-size
    // rule.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(8, 8, 1), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );

    // Partial in X.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(4, 8, 1), SRC),
        Err(partial(F::Rgba8Unorm, 4, 0, 4, 8, Axis::X, SRC))
    );
    // Nonzero origin in X.
    assert_eq!(
        run(&d, view(0, o(1, 0, 0), A::All), e(7, 8, 1), SRC),
        Err(partial(F::Rgba8Unorm, 4, 1, 8, 8, Axis::X, SRC))
    );
    // Partial in Y.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(8, 4, 1), SRC),
        Err(partial(F::Rgba8Unorm, 4, 0, 4, 8, Axis::Y, SRC))
    );

    // Layer subsets are allowed (Z never uses the exact-size rule).
    let dl = d2_ms(F::Rgba8Unorm, 8, 8, 4, 1, 4);
    assert_eq!(
        run(&dl, view(0, o(0, 0, 2), A::All), e(8, 8, 2), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            2,
            0,
            A::All,
            2,
            (2, 4)
        ))
    );
    assert_eq!(
        run(&dl, view(0, o(0, 0, 2), A::All), e(8, 8, 3), SRC),
        Err(overrun(2, 5, 4, Axis::Z, None, SRC))
    );

    // A sample count of 2 also triggers the exact-size rule; the error echoes
    // the actual sample count.
    let d2s = d2_ms(F::Rgba8Unorm, 8, 8, 1, 1, 2);
    assert_eq!(
        run(&d2s, view(0, o(0, 0, 0), A::All), e(4, 8, 1), SRC),
        Err(partial(F::Rgba8Unorm, 2, 0, 4, 8, Axis::X, SRC))
    );
}

// ---------------------------------------------------------------------------
// Mip levels
// ---------------------------------------------------------------------------

#[test]
fn mip_level_must_be_below_mip_level_count() {
    let d = d2(F::Rgba8Unorm, 8, 8, 1, 2);

    // Upstream literal vector: Rgba8 D2 8x8 mips2, mip 2.
    assert_eq!(
        run(&d, view(2, o(0, 0, 0), A::All), e(1, 1, 1), SRC),
        Err(TransferError::InvalidTextureMipLevel {
            level: 2,
            total: 2
        })
    );
    assert_eq!(
        run(&d, view(9, o(0, 0, 0), A::All), e(1, 1, 1), SRC),
        Err(TransferError::InvalidTextureMipLevel {
            level: 9,
            total: 2
        })
    );

    // Mip validation precedes extent checks.
    assert_eq!(
        run(&d, view(2, o(99, 99, 99), A::All), e(99, 99, 99), SRC),
        Err(TransferError::InvalidTextureMipLevel {
            level: 2,
            total: 2
        })
    );

    // A zero mip count rejects mip 0.
    let zero = desc(F::Rgba8Unorm, TextureDimension::D2, e(8, 8, 1), 0, 1);
    assert_eq!(
        run(&zero, view(0, o(0, 0, 0), A::All), e(8, 8, 0), SRC),
        Err(TransferError::InvalidTextureMipLevel {
            level: 0,
            total: 0
        })
    );

    // D1 and D3 also check mip levels.
    let d1d = d1(F::Rgba8Unorm, 8);
    assert_eq!(
        run(&d1d, view(1, o(0, 0, 0), A::All), e(8, 1, 0), SRC),
        Err(TransferError::InvalidTextureMipLevel {
            level: 1,
            total: 1
        })
    );
    let d3d = d3(F::Rgba8Unorm, 8, 8, 4, 2);
    assert_eq!(
        run(&d3d, view(2, o(0, 0, 0), A::All), e(1, 1, 1), SRC),
        Err(TransferError::InvalidTextureMipLevel {
            level: 2,
            total: 2
        })
    );
}

#[test]
fn mip_level_shrinks_the_extent() {
    let d = d2(F::Rgba8Unorm, 8, 8, 2, 3);

    // mip1 is 4x4.
    assert_eq!(
        run(&d, view(1, o(0, 0, 0), A::All), e(4, 4, 1), SRC),
        Ok(range(
            (4, 4, 1),
            o(0, 0, 0),
            0,
            1,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(1, o(0, 0, 0), A::All), e(8, 8, 1), SRC),
        Err(overrun(0, 8, 4, Axis::X, None, SRC))
    );
    assert_eq!(
        run(&d, view(1, o(4, 0, 0), A::All), e(4, 4, 1), SRC),
        Err(overrun(4, 8, 4, Axis::X, None, SRC))
    );

    // mip2 is 2x2; a zero-size copy at (2,2) is exactly at the end.
    assert_eq!(
        run(&d, view(2, o(2, 2, 0), A::All), e(0, 0, 0), SRC),
        Ok(range(
            (0, 0, 1),
            o(2, 2, 0),
            0,
            2,
            A::All,
            0,
            (0, 0)
        ))
    );
    assert_eq!(
        run(&d, view(2, o(2, 2, 0), A::All), e(1, 1, 1), SRC),
        Err(overrun(2, 3, 2, Axis::X, None, SRC))
    );
}

// ---------------------------------------------------------------------------
// Bounds, ordering and overflow
// ---------------------------------------------------------------------------

#[test]
fn overrun_checks_x_then_y_then_z() {
    let d = d2(F::Rgba8Unorm, 8, 8, 4, 1);

    // All three overrun: X wins.
    assert_eq!(
        run(&d, view(0, o(9, 9, 4), A::All), e(8, 8, 1), SRC),
        Err(overrun(9, 17, 8, Axis::X, None, SRC))
    );
    // Y wins over Z.
    assert_eq!(
        run(&d, view(0, o(0, 9, 4), A::All), e(8, 8, 1), SRC),
        Err(overrun(9, 17, 8, Axis::Y, None, SRC))
    );
    // Z alone.
    assert_eq!(
        run(&d, view(0, o(0, 0, 4), A::All), e(8, 8, 1), SRC),
        Err(overrun(4, 5, 4, Axis::Z, None, SRC))
    );
    // Y overrun wins over Z when X passes.
    assert_eq!(
        run(&d, view(0, o(0, 8, 4), A::All), e(8, 1, 1), SRC),
        Err(overrun(8, 9, 8, Axis::Y, None, SRC))
    );

    // Z overrun is reported before misaligned origins (alignment is step 6).
    let c = d2(F::Bc1RgbaUnorm, 8, 8, 1, 1);
    assert_eq!(
        run(&c, view(0, o(1, 1, 1), A::All), e(4, 4, 1), SRC),
        Err(overrun(1, 2, 1, Axis::Z, None, SRC))
    );
}

#[test]
fn overrun_plane_payload_comes_from_requested_aspect() {
    let d = d2(F::NV12, 4, 4, 1, 1);

    // All-plane copy: plane None even though the extent is plane 0.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(8, 4, 1), SRC),
        Err(overrun(0, 8, 4, Axis::X, None, SRC))
    );
    // Explicit plane 0 -> Some(0).
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::Plane0), e(5, 4, 1), SRC),
        Err(overrun(0, 5, 4, Axis::X, Some(0), SRC))
    );
    // Explicit plane 1 -> Some(1), chroma extent 2x2.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::Plane1), e(3, 2, 1), SRC),
        Err(overrun(0, 3, 2, Axis::X, Some(1), SRC))
    );
    // Non-planar formats -> None.
    let r = d2(F::Rgba8Unorm, 8, 8, 1, 1);
    assert_eq!(
        run(&r, view(0, o(0, 0, 0), A::All), e(9, 8, 1), SRC),
        Err(overrun(0, 9, 8, Axis::X, None, SRC))
    );
}

#[test]
fn end_offset_wraps_at_u32_max_without_panicking() {
    // X: a one-texel copy at u32::MAX overruns; end_offset wraps to 0.
    let d = d2(F::Rgba8Unorm, u32::MAX, 1, 1, 1);
    assert_eq!(
        run(&d, view(0, o(u32::MAX, 0, 0), A::All), e(1, 1, 1), SRC),
        Err(overrun(u32::MAX, 0, u32::MAX, Axis::X, None, SRC))
    );
    // A zero-width copy at the last texel is in bounds.
    assert_eq!(
        run(&d, view(0, o(u32::MAX, 0, 0), A::All), e(0, 1, 1), SRC),
        Ok(range(
            (0, 1, 1),
            o(u32::MAX, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
    // Larger wrapping addition: start u32::MAX-1, width u32::MAX.
    assert_eq!(
        run(
            &d,
            view(0, o(u32::MAX - 1, 0, 0), A::All),
            e(u32::MAX, 1, 1),
            SRC
        ),
        Err(overrun(
            u32::MAX - 1,
            u32::MAX - 2,
            u32::MAX,
            Axis::X,
            None,
            SRC
        ))
    );

    // Z: u32::MAX array layers, origin z = u32::MAX, depth 1 overruns; end
    // wraps to 0.
    let layers = d2(F::Rgba8Unorm, 8, 8, u32::MAX, 1);
    assert_eq!(
        run(&layers, view(0, o(0, 0, u32::MAX), A::All), e(8, 8, 1), SRC),
        Err(overrun(u32::MAX, 0, u32::MAX, Axis::Z, None, SRC))
    );
    // One layer before the end is a valid last layer:
    // selector layers u32::MAX-1..u32::MAX.
    assert_eq!(
        run(
            &layers,
            view(0, o(0, 0, u32::MAX - 1), A::All),
            e(8, 8, 1),
            SRC
        ),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            u32::MAX - 1,
            0,
            A::All,
            1,
            (u32::MAX - 1, u32::MAX)
        ))
    );

    // A partial-transfer error also wraps its diagnostic end_offset.
    let depth = d2(F::Depth32Float, 8, 8, 1, 1);
    assert_eq!(
        run(
            &depth,
            view(0, o(u32::MAX, 0, 0), A::All),
            e(1, 8, 1),
            SRC
        ),
        Err(partial(F::Depth32Float, 1, u32::MAX, 0, 8, Axis::X, SRC))
    );
}

// ---------------------------------------------------------------------------
// Zero-size copies
// ---------------------------------------------------------------------------

#[test]
fn zero_size_copies_at_boundaries() {
    let d = d2(F::Rgba8Unorm, 8, 8, 4, 1);

    // Complete zero copy: D2 still reports a hal extent depth of 1 and selects
    // zero layers.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(0, 0, 0), SRC),
        Ok(range(
            (0, 0, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            0,
            (0, 0)
        ))
    );
    // Zero width or zero height alone is also a valid copy.
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(0, 8, 1), SRC),
        Ok(range(
            (0, 8, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d, view(0, o(0, 0, 0), A::All), e(8, 0, 1), SRC),
        Ok(range(
            (8, 0, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
    // Zero depth on D2: the copy extent depth stays 1 and no layers are
    // selected. origin.z is still used as the (empty) layer range start.
    assert_eq!(
        run(&d, view(0, o(0, 0, 1), A::All), e(8, 8, 0), SRC),
        Ok(range(
            (8, 8, 1),
            o(0, 0, 0),
            1,
            0,
            A::All,
            0,
            (1, 1)
        ))
    );
    // origin.x/y may equal the extent when the copy width/height is zero.
    assert_eq!(
        run(&d, view(0, o(8, 8, 0), A::All), e(0, 0, 0), SRC),
        Ok(range(
            (0, 0, 1),
            o(8, 8, 0),
            0,
            0,
            A::All,
            0,
            (0, 0)
        ))
    );
    // ... but may not exceed it.
    assert_eq!(
        run(&d, view(0, o(9, 0, 0), A::All), e(0, 0, 0), SRC),
        Err(overrun(9, 9, 8, Axis::X, None, SRC))
    );
}

#[test]
fn zero_size_copies_still_apply_alignment_rules() {
    // BC1: zero-size copies are allowed when aligned...
    let bc = d2(F::Bc1RgbaUnorm, 8, 8, 1, 1);
    assert_eq!(
        run(&bc, view(0, o(0, 0, 0), A::All), e(0, 0, 1), SRC),
        Ok(range(
            (0, 0, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&bc, view(0, o(0, 0, 0), A::All), e(4, 0, 1), SRC),
        Ok(range(
            (4, 0, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
    // ... but still check the origin alignment.
    assert_eq!(
        run(&bc, view(0, o(1, 2, 0), A::All), e(0, 0, 0), SRC),
        Err(TransferError::UnalignedCopyOriginX)
    );

    // NV12 all-plane copies likewise still require 2x2 aligned origins.
    let n = d2(F::NV12, 4, 4, 1, 1);
    assert_eq!(
        run(&n, view(0, o(0, 0, 0), A::All), e(0, 0, 0), SRC),
        Ok(range(
            (0, 0, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            0,
            (0, 0)
        ))
    );
    assert_eq!(
        run(&n, view(0, o(1, 0, 0), A::All), e(0, 0, 0), SRC),
        Err(TransferError::UnalignedCopyOriginX)
    );
    // Plane1 uses 1x1 block dims, so its zero copy at origin 1 is aligned.
    assert_eq!(
        run(&n, view(0, o(1, 0, 0), A::Plane1), e(0, 0, 0), SRC),
        Ok(range(
            (0, 0, 1),
            o(1, 0, 0),
            0,
            0,
            A::Plane1,
            0,
            (0, 0)
        ))
    );
}

#[test]
fn zero_size_copy_d1_d2_d3_mapping() {
    // D3 zero-depth copy: copy extent depth 0, but still one array layer and
    // selector 0..1; origin.z is preserved.
    let d3d = d3(F::Rgba8Unorm, 8, 8, 4, 1);
    assert_eq!(
        run(&d3d, view(0, o(0, 0, 0), A::All), e(8, 8, 0), SRC),
        Ok(range(
            (8, 8, 0),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
    assert_eq!(
        run(&d3d, view(0, o(0, 0, 4), A::All), e(8, 8, 0), SRC),
        Ok(range(
            (8, 8, 0),
            o(0, 0, 4),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
    // D1 zero-depth copy: depth stays 1 and one layer is selected.
    let d1d = d1(F::Rgba8Unorm, 8);
    assert_eq!(
        run(&d1d, view(0, o(0, 0, 0), A::All), e(8, 1, 0), SRC),
        Ok(range(
            (8, 1, 1),
            o(0, 0, 0),
            0,
            0,
            A::All,
            1,
            (0, 1)
        ))
    );
}

// ---------------------------------------------------------------------------
// CopySide propagation
// ---------------------------------------------------------------------------

#[test]
fn copy_side_is_echoed_in_errors() {
    let d = d2(F::Rgba8Unorm, 8, 8, 1, 1);

    // TextureOverrun on the source and destination sides.
    assert_eq!(
        run(&d, view(0, o(4, 0, 0), A::All), e(8, 8, 1), SRC),
        Err(overrun(4, 12, 8, Axis::X, None, SRC))
    );
    assert_eq!(
        run(&d, view(0, o(4, 0, 0), A::All), e(8, 8, 1), DST),
        Err(overrun(4, 12, 8, Axis::X, None, DST))
    );

    // UnsupportedPartialTransfer on the destination side.
    let ms = d2_ms(F::Rgba8Unorm, 8, 8, 1, 1, 4);
    assert_eq!(
        run(&ms, view(0, o(0, 0, 0), A::All), e(4, 8, 1), DST),
        Err(partial(F::Rgba8Unorm, 4, 0, 4, 8, Axis::X, DST))
    );

    // Plane payload and side together.
    let n = d2(F::NV12, 4, 4, 1, 1);
    assert_eq!(
        run(&n, view(0, o(0, 0, 0), A::Plane1), e(3, 2, 1), DST),
        Err(overrun(0, 3, 2, Axis::X, Some(1), DST))
    );
    // All-plane Z overrun on the destination side, plane None.
    assert_eq!(
        run(&n, view(0, o(0, 0, 0), A::All), e(4, 4, 3), DST),
        Err(overrun(0, 3, 1, Axis::Z, None, DST))
    );
}

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

#[test]
fn plane_size_helper_matches_upstream_geometry() {
    // NV12 8x8x2 mips3: luma and chroma plane extents at each mip.
    let n = d2(F::NV12, 8, 8, 2, 3);
    assert_eq!(plane_size(&n, 0, Some(0)), Some(e(8, 8, 2)));
    assert_eq!(plane_size(&n, 0, Some(1)), Some(e(4, 4, 2)));
    assert_eq!(plane_size(&n, 1, Some(0)), Some(e(4, 4, 2)));
    assert_eq!(plane_size(&n, 1, Some(1)), Some(e(2, 2, 2)));
    assert_eq!(plane_size(&n, 2, Some(0)), Some(e(2, 2, 2)));
    assert_eq!(plane_size(&n, 2, Some(1)), Some(e(1, 1, 2)));

    // Invalid plane / mip inputs are totalized to None (upstream panics).
    assert_eq!(plane_size(&n, 0, None), None);
    assert_eq!(plane_size(&n, 0, Some(2)), None);
    assert_eq!(plane_size(&n, 3, Some(0)), None);

    // P010 has the same subsampling geometry as NV12.
    let p = d2(F::P010, 8, 8, 1, 3);
    assert_eq!(plane_size(&p, 0, Some(0)), Some(e(8, 8, 1)));
    assert_eq!(plane_size(&p, 0, Some(1)), Some(e(4, 4, 1)));
    assert_eq!(plane_size(&p, 1, Some(0)), Some(e(4, 4, 1)));
    assert_eq!(plane_size(&p, 1, Some(1)), Some(e(2, 2, 1)));
    assert_eq!(plane_size(&p, 2, Some(1)), Some(e(1, 1, 1)));

    // Non-planar formats take plane None only and ignore subsampling.
    let r = d2(F::Rgba8Unorm, 8, 8, 2, 3);
    assert_eq!(plane_size(&r, 0, None), Some(e(8, 8, 2)));
    assert_eq!(plane_size(&r, 1, None), Some(e(4, 4, 2)));
    assert_eq!(plane_size(&r, 2, None), Some(e(2, 2, 2)));
    assert_eq!(plane_size(&r, 0, Some(0)), None);
    assert_eq!(plane_size(&r, 3, None), None);

    // D1 and D3 use the same mip-level rules.
    let d1d = d1(F::Rgba8Unorm, 8);
    assert_eq!(plane_size(&d1d, 0, None), Some(e(8, 1, 1)));
    let d3d = d3(F::Rgba8Unorm, 8, 8, 4, 2);
    assert_eq!(plane_size(&d3d, 0, None), Some(e(8, 8, 4)));
    assert_eq!(plane_size(&d3d, 1, None), Some(e(4, 4, 2)));
}

#[test]
fn origin_helpers_match_upstream() {
    assert_eq!(Origin3d::ZERO, o(0, 0, 0));
    assert_eq!(Origin3d::default(), Origin3d::ZERO);
    assert_eq!(Origin2d::ZERO, Origin2d { x: 0, y: 0 });
    assert_eq!(o(1, 2, 3).to_2d(), Origin2d { x: 1, y: 2 });
    assert_eq!(Origin2d { x: 4, y: 5 }.to_3d(6), o(4, 5, 6));
}
