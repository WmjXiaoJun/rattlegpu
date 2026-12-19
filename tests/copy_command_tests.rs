//! Rule-by-rule, boundary and ordering tests for copy-command validation.
//!
//! These tests use only the crate's own API (`wgpu_rattle::copy_command` plus
//! the existing `copy`, `extent`, `flags`, `format`, `origin` and `texture`
//! modules). Every expected error mirrors a specific upstream check from pinned
//! wgpu commit `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`:
//!
//! * `copy_buffer_to_buffer` (`wgpu-core/src/command/transfer.rs` ~1102-1258)
//! * `copy_buffer_to_texture` (~1260-1380)
//! * `copy_texture_to_buffer` (~1382-1508)
//! * `copy_texture_to_texture` (~1510-1734)
//! * `validate_copy_within_same_texture` (~663-695)
//!
//! Where an input violates several rules, the test asserts the error of the
//! earliest check in upstream order. Resource identity (`same_buffer` /
//! `same_texture`), device capabilities (`CopyCommandContext`) and the depth
//! copy downlevel capability are explicit parameters because the port
//! validates descriptors, not handles or devices.
//!
//! A few upstream quirks are asserted deliberately rather than "fixed":
//!
//! * `validate_copy_within_same_texture` is passed the source range's
//!   `array_layer_count`, which is 1 for a D3 texture, so D3 copies whose depth
//!   ranges overlap but whose `origin.z` values differ are accepted;
//! * a zero-sized copy still runs every validation check before returning
//!   `Ok(())` (upstream's early return is after parameter validation);
//! * `bytes_per_row` alignment is checked before `validate_linear_texture_data`
//!   in buffer/texture copies.

use wgpu_rattle::copy_command::{
    validate_buffer_to_buffer, validate_buffer_to_texture, validate_copy_within_same_texture,
    validate_texture_to_buffer, validate_texture_to_texture, BufferInfo, CopyCommandContext,
    CopyCommandError, CopySide, TexelCopyBufferLayout, TexelCopyTextureInfo, TransferError,
};
use wgpu_rattle::extent::{Extent3d, TextureDimension};
use wgpu_rattle::flags::{BufferUsages, DownlevelFlags, Features, TextureUsages};
use wgpu_rattle::format::{TextureAspect, TextureFormat};
use wgpu_rattle::format::TextureAspect::{
    All, DepthOnly, Plane0, Plane1, Plane2, StencilOnly,
};
use wgpu_rattle::origin::{Origin3d, TextureErrorDimension};
use wgpu_rattle::texture::TextureDescriptor;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn ext(width: u32, height: u32, depth_or_array_layers: u32) -> Extent3d {
    Extent3d {
        width,
        height,
        depth_or_array_layers,
    }
}

fn origin(x: u32, y: u32, z: u32) -> Origin3d {
    Origin3d { x, y, z }
}

fn view_in(
    mip_level: u32,
    x: u32,
    y: u32,
    z: u32,
    aspect: TextureAspect,
) -> TexelCopyTextureInfo {
    TexelCopyTextureInfo {
        mip_level,
        origin: origin(x, y, z),
        aspect,
    }
}

fn all_view() -> TexelCopyTextureInfo {
    view_in(0, 0, 0, 0, TextureAspect::All)
}

fn at(x: u32, y: u32) -> TexelCopyTextureInfo {
    view_in(0, x, y, 0, TextureAspect::All)
}

fn buffer(size: u64, usage: BufferUsages) -> BufferInfo {
    BufferInfo::new(size, usage)
}

fn src_buffer(size: u64) -> BufferInfo {
    buffer(size, BufferUsages::COPY_SRC)
}

fn dst_buffer(size: u64) -> BufferInfo {
    buffer(size, BufferUsages::COPY_DST)
}

fn copy_usage() -> TextureUsages {
    TextureUsages::COPY_SRC.union(TextureUsages::COPY_DST)
}

fn tex(
    format: TextureFormat,
    dimension: TextureDimension,
    width: u32,
    height: u32,
    depth_or_array_layers: u32,
) -> TextureDescriptor {
    TextureDescriptor {
        size: ext(width, height, depth_or_array_layers),
        mip_level_count: 1,
        sample_count: 1,
        dimension,
        format,
        usage: copy_usage(),
        texture_binding_view_dimension: None,
    }
}

/// A 16x16, one-mip, one-sample D2 texture with COPY_SRC | COPY_DST.
fn d2(format: TextureFormat) -> TextureDescriptor {
    tex(format, TextureDimension::D2, 16, 16, 1)
}

fn d2_sized(format: TextureFormat, width: u32, height: u32) -> TextureDescriptor {
    tex(format, TextureDimension::D2, width, height, 1)
}

fn d2_layers(
    format: TextureFormat,
    width: u32,
    height: u32,
    depth_or_array_layers: u32,
) -> TextureDescriptor {
    tex(format, TextureDimension::D2, width, height, depth_or_array_layers)
}

fn d3(format: TextureFormat, width: u32, height: u32, depth: u32) -> TextureDescriptor {
    tex(format, TextureDimension::D3, width, height, depth)
}

fn d1(format: TextureFormat, width: u32) -> TextureDescriptor {
    tex(format, TextureDimension::D1, width, 1, 1)
}

fn with_samples(mut texture: TextureDescriptor, sample_count: u32) -> TextureDescriptor {
    texture.sample_count = sample_count;
    texture
}

fn with_mips(mut texture: TextureDescriptor, mip_level_count: u32) -> TextureDescriptor {
    texture.mip_level_count = mip_level_count;
    texture
}

fn with_texture_usage(mut texture: TextureDescriptor, usage: TextureUsages) -> TextureDescriptor {
    texture.usage = usage;
    texture
}

fn layout(
    offset: u64,
    bytes_per_row: Option<u32>,
    rows_per_image: Option<u32>,
) -> TexelCopyBufferLayout {
    TexelCopyBufferLayout {
        offset,
        bytes_per_row,
        rows_per_image,
    }
}

fn dense_layout() -> TexelCopyBufferLayout {
    layout(0, None, None)
}

fn ctx() -> CopyCommandContext {
    CopyCommandContext::default()
}

fn ctx_with(features: Features) -> CopyCommandContext {
    CopyCommandContext::new(features, DownlevelFlags::empty())
}

fn ctx_downlevel(downlevel: DownlevelFlags) -> CopyCommandContext {
    CopyCommandContext::new(Features::empty(), downlevel)
}

fn ctx_without_depth() -> CopyCommandContext {
    CopyCommandContext::without_depth_texture_and_buffer_copies(
        Features::empty(),
        DownlevelFlags::empty(),
    )
}

fn union_buffer_usages(flags: &[BufferUsages]) -> BufferUsages {
    let mut result = BufferUsages::empty();
    let mut i = 0;
    while i < flags.len() {
        result = result.union(flags[i]);
        i += 1;
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn b2b(
    src: &BufferInfo,
    src_offset: u64,
    dst: &BufferInfo,
    dst_offset: u64,
    size: Option<u64>,
    same_buffer: bool,
    context: &CopyCommandContext,
) -> Result<(), CopyCommandError> {
    validate_buffer_to_buffer(
        src,
        src_offset,
        dst,
        dst_offset,
        size,
        same_buffer,
        context,
    )
}

#[allow(clippy::too_many_arguments)]
fn b2t(
    buffer: &BufferInfo,
    layout: &TexelCopyBufferLayout,
    texture: &TextureDescriptor,
    destination: &TexelCopyTextureInfo,
    copy_size: &Extent3d,
    context: &CopyCommandContext,
) -> Result<(), CopyCommandError> {
    validate_buffer_to_texture(buffer, layout, texture, destination, copy_size, context)
}

#[allow(clippy::too_many_arguments)]
fn t2b(
    texture: &TextureDescriptor,
    source: &TexelCopyTextureInfo,
    layout: &TexelCopyBufferLayout,
    buffer: &BufferInfo,
    copy_size: &Extent3d,
    context: &CopyCommandContext,
) -> Result<(), CopyCommandError> {
    validate_texture_to_buffer(texture, source, layout, buffer, copy_size, context)
}

fn t2t(
    src_texture: &TextureDescriptor,
    src_view: &TexelCopyTextureInfo,
    dst_texture: &TextureDescriptor,
    dst_view: &TexelCopyTextureInfo,
    copy_size: &Extent3d,
    same_texture: bool,
) -> Result<(), CopyCommandError> {
    validate_texture_to_texture(
        src_texture,
        src_view,
        dst_texture,
        dst_view,
        copy_size,
        same_texture,
    )
}

// ---------------------------------------------------------------------------
// CopyCommandContext / BufferInfo basics
// ---------------------------------------------------------------------------

#[test]
fn context_constructors_and_defaults() {
    let default = CopyCommandContext::default();
    assert_eq!(default.features, Features::empty());
    assert_eq!(default.downlevel, DownlevelFlags::empty());
    assert!(default.depth_texture_and_buffer_copies);

    let new = CopyCommandContext::new(
        Features::UNRESTRICTED_BYTES_PER_ROW,
        DownlevelFlags::UNRESTRICTED_INDEX_BUFFER,
    );
    assert_eq!(new.features, Features::UNRESTRICTED_BYTES_PER_ROW);
    assert_eq!(new.downlevel, DownlevelFlags::UNRESTRICTED_INDEX_BUFFER);
    assert!(new.depth_texture_and_buffer_copies);

    let without = CopyCommandContext::without_depth_texture_and_buffer_copies(
        Features::UNRESTRICTED_BYTES_PER_ROW,
        DownlevelFlags::empty(),
    );
    assert!(!without.depth_texture_and_buffer_copies);
    assert_eq!(without.features, Features::UNRESTRICTED_BYTES_PER_ROW);
}

#[test]
fn buffer_info_stores_size_and_usage() {
    let info = BufferInfo::new(64, BufferUsages::COPY_SRC.union(BufferUsages::COPY_DST));
    assert_eq!(info.size, 64);
    assert!(info.usage.contains(BufferUsages::COPY_SRC));
    assert!(info.usage.contains(BufferUsages::COPY_DST));
}

// ---------------------------------------------------------------------------
// copy_buffer_to_buffer
// ---------------------------------------------------------------------------

#[test]
fn buffer_to_buffer_accepts_valid_sized_copies() {
    let src = src_buffer(256);
    let dst = dst_buffer(256);

    assert_eq!(b2b(&src, 0, &dst, 0, Some(64), false, &ctx()), Ok(()));
    assert_eq!(b2b(&src, 4, &dst, 8, Some(4), false, &ctx()), Ok(()));
    // Exactly reaching both ends is allowed.
    assert_eq!(b2b(&src, 192, &dst, 192, Some(64), false, &ctx()), Ok(()));
    assert_eq!(b2b(&src, 0, &dst, 0, Some(256), false, &ctx()), Ok(()));
}

#[test]
fn buffer_to_buffer_default_size_covers_the_rest_of_the_source() {
    let src = src_buffer(256);
    let dst = dst_buffer(320);

    // src_offset 64 => implicit size 192; dst offset 128 + 192 == 320.
    assert_eq!(b2b(&src, 64, &dst, 128, None, false, &ctx()), Ok(()));
    // The same implicit size overruns a 319-byte destination by one byte.
    let dst_short = dst_buffer(319);
    assert_eq!(
        b2b(&src, 64, &dst_short, 128, None, false, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 128,
            size: 192,
            buffer_size: 319,
            side: CopySide::Dst,
        })
    );
}

#[test]
fn buffer_to_buffer_same_buffer_is_checked_first() {
    let src = buffer(0, BufferUsages::empty());
    let dst = buffer(0, BufferUsages::empty());

    // Same buffer wins over missing usages, bad offsets and bad size.
    assert_eq!(
        b2b(&src, 100, &dst, 100, Some(3), true, &ctx()),
        Err(CopyCommandError::SameSourceDestinationBuffer)
    );

    // With distinct buffers the first real check is the source usage.
    assert_eq!(
        b2b(&src, 100, &dst, 100, Some(3), false, &ctx()),
        Err(CopyCommandError::MissingBufferUsage {
            side: CopySide::Src,
            actual: BufferUsages::empty(),
            expected: BufferUsages::COPY_SRC,
        })
    );

    // Two distinct buffers with the right usages are not rejected.
    let src_ok = src_buffer(16);
    let dst_ok = dst_buffer(16);
    assert_eq!(b2b(&src_ok, 0, &dst_ok, 0, Some(16), false, &ctx()), Ok(()));
}

#[test]
fn buffer_to_buffer_usage_errors_and_usage_order() {
    let src_missing = buffer(16, BufferUsages::COPY_DST);
    let dst_missing = buffer(16, BufferUsages::COPY_SRC);
    let src_ok = src_buffer(16);
    let dst_ok = dst_buffer(16);

    // Both missing: the source usage is reported first.
    assert_eq!(
        b2b(&src_missing, 0, &dst_missing, 0, Some(4), false, &ctx()),
        Err(CopyCommandError::MissingBufferUsage {
            side: CopySide::Src,
            actual: BufferUsages::COPY_DST,
            expected: BufferUsages::COPY_SRC,
        })
    );

    // Only the destination is missing COPY_DST.
    assert_eq!(
        b2b(&src_ok, 0, &dst_missing, 0, Some(4), false, &ctx()),
        Err(CopyCommandError::MissingBufferUsage {
            side: CopySide::Dst,
            actual: BufferUsages::COPY_SRC,
            expected: BufferUsages::COPY_DST,
        })
    );

    // Both valid: no usage error.
    assert_eq!(b2b(&src_ok, 0, &dst_ok, 0, Some(4), false, &ctx()), Ok(()));

    // Usage checks run before the source start overrun and before alignment.
    assert_eq!(
        b2b(&src_missing, 999, &dst_missing, 999, Some(3), false, &ctx()),
        Err(CopyCommandError::MissingBufferUsage {
            side: CopySide::Src,
            actual: BufferUsages::COPY_DST,
            expected: BufferUsages::COPY_SRC,
        })
    );
    // The usage checks pass first, then the misaligned destination offset is
    // reported.
    assert_eq!(
        b2b(&src_ok, 0, &buffer(16, BufferUsages::COPY_DST), 2, Some(4), false, &ctx()),
        Err(CopyCommandError::UnalignedBufferOffset(2))
    );
}

#[test]
fn buffer_to_buffer_start_offset_strictness_and_default_size_order() {
    let src = src_buffer(12);
    let dst = dst_buffer(12);

    // Strict `>`: an offset of 16 is past the 12-byte buffer. The start check
    // runs before size alignment and offset alignment.
    assert_eq!(
        b2b(&src, 16, &dst, 0, Some(0), false, &ctx()),
        Err(CopyCommandError::BufferStartOffsetOverrun {
            start_offset: 16,
            buffer_size: 12,
            side: CopySide::Src,
        })
    );

    // offset == size is not a start overrun. A zero size is accepted...
    assert_eq!(b2b(&src, 12, &dst, 0, Some(0), false, &ctx()), Ok(()));
    // ... while a non-zero size becomes an end overrun.
    assert_eq!(
        b2b(&src, 12, &dst, 0, Some(4), false, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 12,
            size: 4,
            buffer_size: 12,
            side: CopySide::Src,
        })
    );

    // Default size = 12 - 0 = 12 fits a 12-byte source and destination.
    assert_eq!(b2b(&src, 0, &dst, 0, None, false, &ctx()), Ok(()));

    // Default size 12 overruns an 8-byte destination.
    let dst8 = dst_buffer(8);
    assert_eq!(
        b2b(&src, 0, &dst8, 0, None, false, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 12,
            buffer_size: 8,
            side: CopySide::Dst,
        })
    );

    // A 10-byte source with `None` gives implicit size 10, which is not a
    // multiple of 4.
    let src10 = src_buffer(10);
    let dst10 = dst_buffer(10);
    assert_eq!(
        b2b(&src10, 0, &dst10, 0, None, false, &ctx()),
        Err(CopyCommandError::UnalignedCopySize(10))
    );
    // With a 10-byte source, offset 12 is still a start overrun before the
    // default size is computed.
    assert_eq!(
        b2b(&src10, 12, &dst10, 0, None, false, &ctx()),
        Err(CopyCommandError::BufferStartOffsetOverrun {
            start_offset: 12,
            buffer_size: 10,
            side: CopySide::Src,
        })
    );
}

#[test]
fn buffer_to_buffer_alignment_errors_and_order() {
    let src = src_buffer(64);
    let dst = dst_buffer(64);

    // 1. Copy size alignment is checked before either offset.
    assert_eq!(
        b2b(&src, 2, &dst, 2, Some(2), false, &ctx()),
        Err(CopyCommandError::UnalignedCopySize(2))
    );
    assert_eq!(
        b2b(&src, 0, &dst, 0, Some(6), false, &ctx()),
        Err(CopyCommandError::UnalignedCopySize(6))
    );

    // 2. Source offset before destination offset.
    assert_eq!(
        b2b(&src, 1, &dst, 2, Some(4), false, &ctx()),
        Err(CopyCommandError::UnalignedBufferOffset(1))
    );
    assert_eq!(
        b2b(&src, 4, &dst, 2, Some(4), false, &ctx()),
        Err(CopyCommandError::UnalignedBufferOffset(2))
    );

    // 3. Multiples of 4 are accepted.
    assert_eq!(b2b(&src, 4, &dst, 8, Some(4), false, &ctx()), Ok(()));
    assert_eq!(b2b(&src, 0, &dst, 0, Some(60), false, &ctx()), Ok(()));
    // A 68-byte copy is aligned; it fails on bounds, not alignment.
    assert_eq!(
        b2b(&src, 0, &dst, 0, Some(68), false, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 68,
            buffer_size: 64,
            side: CopySide::Src,
        })
    );
}

#[test]
fn buffer_to_buffer_overrun_order_and_payloads() {
    let src = src_buffer(16);
    let dst = dst_buffer(8);

    // The source end overrun is reported before any destination overrun.
    assert_eq!(
        b2b(&src, 0, &dst, 100, Some(20), false, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 20,
            buffer_size: 16,
            side: CopySide::Src,
        })
    );
    // ... and before a destination start overrun.
    let dst_big = dst_buffer(128);
    assert_eq!(
        b2b(&src, 0, &dst_big, 132, Some(20), false, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 20,
            buffer_size: 16,
            side: CopySide::Src,
        })
    );

    // Valid source; destination start overrun (strict `>`).
    assert_eq!(
        b2b(&src, 0, &dst, 12, Some(4), false, &ctx()),
        Err(CopyCommandError::BufferStartOffsetOverrun {
            start_offset: 12,
            buffer_size: 8,
            side: CopySide::Dst,
        })
    );

    // dst_offset == dst.size is not a start overrun; a non-zero size is an end
    // overrun with the requested size in the payload.
    assert_eq!(
        b2b(&src, 0, &dst, 8, Some(4), false, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 8,
            size: 4,
            buffer_size: 8,
            side: CopySide::Dst,
        })
    );

    // src_offset 8 + size 8 == 16 and dst_offset 0 + size 8 == 8: exact fit.
    assert_eq!(b2b(&src, 8, &dst, 0, Some(8), false, &ctx()), Ok(()));
}

#[test]
fn buffer_to_buffer_index_usage_restriction_without_downlevel_flag() {
    let forbidden = [
        BufferUsages::VERTEX,
        BufferUsages::UNIFORM,
        BufferUsages::INDIRECT,
        BufferUsages::STORAGE,
    ];

    // INDEX together with a copy usage alone is allowed without the flag.
    assert_eq!(
        b2b(
            &buffer(64, union_buffer_usages(&[BufferUsages::COPY_SRC, BufferUsages::INDEX])),
            0,
            &dst_buffer(64),
            0,
            Some(16),
            false,
            &ctx()
        ),
        Ok(())
    );

    // Each forbidden usage combined with INDEX on the source is rejected.
    let mut i = 0;
    while i < forbidden.len() {
        let src_usage = union_buffer_usages(&[
            BufferUsages::COPY_SRC,
            BufferUsages::INDEX,
            forbidden[i],
        ]);
        assert_eq!(
            b2b(&buffer(64, src_usage), 0, &dst_buffer(64), 0, Some(16), false, &ctx()),
            Err(CopyCommandError::MissingDownlevelFlags(
                DownlevelFlags::UNRESTRICTED_INDEX_BUFFER
            ))
        );

        // ... and on the destination.
        let dst_usage = union_buffer_usages(&[
            BufferUsages::COPY_DST,
            BufferUsages::INDEX,
            forbidden[i],
        ]);
        assert_eq!(
            b2b(&src_buffer(64), 0, &buffer(64, dst_usage), 0, Some(16), false, &ctx()),
            Err(CopyCommandError::MissingDownlevelFlags(
                DownlevelFlags::UNRESTRICTED_INDEX_BUFFER
            ))
        );
        i += 1;
    }

    // The INDEX flag on one side and the forbidden usage on the other also
    // triggers the restriction (the condition is "either buffer has INDEX",
    // then "either buffer intersects the forbidden set").
    let src_index = buffer(
        64,
        union_buffer_usages(&[BufferUsages::COPY_SRC, BufferUsages::INDEX]),
    );
    let dst_vertex = buffer(
        64,
        union_buffer_usages(&[BufferUsages::COPY_DST, BufferUsages::VERTEX]),
    );
    assert_eq!(
        b2b(&src_index, 0, &dst_vertex, 0, Some(16), false, &ctx()),
        Err(CopyCommandError::MissingDownlevelFlags(
            DownlevelFlags::UNRESTRICTED_INDEX_BUFFER
        ))
    );

    // Forbidden usages without INDEX are fine.
    let src_no_index = buffer(
        64,
        union_buffer_usages(&[
            BufferUsages::COPY_SRC,
            BufferUsages::VERTEX,
            BufferUsages::UNIFORM,
            BufferUsages::INDIRECT,
            BufferUsages::STORAGE,
        ]),
    );
    assert_eq!(
        b2b(&src_no_index, 0, &dst_buffer(64), 0, Some(16), false, &ctx()),
        Ok(())
    );

    // A missing COPY_SRC still wins over the index rule.
    let src_bad_usage = buffer(
        64,
        union_buffer_usages(&[BufferUsages::INDEX, BufferUsages::VERTEX]),
    );
    assert_eq!(
        b2b(&src_bad_usage, 0, &dst_buffer(64), 0, Some(16), false, &ctx()),
        Err(CopyCommandError::MissingBufferUsage {
            side: CopySide::Src,
            actual: union_buffer_usages(&[BufferUsages::INDEX, BufferUsages::VERTEX]),
            expected: BufferUsages::COPY_SRC,
        })
    );
}

#[test]
fn buffer_to_buffer_index_usage_restriction_with_downlevel_flag() {
    let src_bad = buffer(
        64,
        union_buffer_usages(&[
            BufferUsages::COPY_SRC,
            BufferUsages::INDEX,
            BufferUsages::VERTEX,
            BufferUsages::UNIFORM,
            BufferUsages::INDIRECT,
            BufferUsages::STORAGE,
        ]),
    );
    let dst_bad = buffer(
        64,
        union_buffer_usages(&[
            BufferUsages::COPY_DST,
            BufferUsages::INDEX,
            BufferUsages::STORAGE,
        ]),
    );

    // With UNRESTRICTED_INDEX_BUFFER the mix is allowed.
    assert_eq!(
        b2b(
            &src_bad,
            0,
            &dst_bad,
            0,
            Some(16),
            false,
            &ctx_downlevel(DownlevelFlags::UNRESTRICTED_INDEX_BUFFER)
        ),
        Ok(())
    );

    // Without it, the mix is rejected.
    assert_eq!(
        b2b(&src_bad, 0, &dst_bad, 0, Some(16), false, &ctx()),
        Err(CopyCommandError::MissingDownlevelFlags(
            DownlevelFlags::UNRESTRICTED_INDEX_BUFFER
        ))
    );
}

#[test]
fn buffer_to_buffer_index_check_runs_after_alignment_and_before_bounds() {
    let src = buffer(
        16,
        union_buffer_usages(&[
            BufferUsages::COPY_SRC,
            BufferUsages::INDEX,
            BufferUsages::VERTEX,
        ]),
    );
    let dst = dst_buffer(16);

    // Size alignment runs before the index rule.
    assert_eq!(
        b2b(&src, 0, &dst, 2, Some(2), false, &ctx()),
        Err(CopyCommandError::UnalignedCopySize(2))
    );
    // Offset alignment runs before the index rule.
    assert_eq!(
        b2b(&src, 0, &dst, 2, Some(20), false, &ctx()),
        Err(CopyCommandError::UnalignedBufferOffset(2))
    );
    // The index rule runs before the end overrun.
    assert_eq!(
        b2b(&src, 0, &dst, 0, Some(20), false, &ctx()),
        Err(CopyCommandError::MissingDownlevelFlags(
            DownlevelFlags::UNRESTRICTED_INDEX_BUFFER
        ))
    );
    // With the flag, the overrun is reported.
    assert_eq!(
        b2b(
            &src,
            0,
            &dst,
            0,
            Some(20),
            false,
            &ctx_downlevel(DownlevelFlags::UNRESTRICTED_INDEX_BUFFER)
        ),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 20,
            buffer_size: 16,
            side: CopySide::Src,
        })
    );
}

#[test]
fn buffer_to_buffer_zero_size_still_validates_everything() {
    let src = src_buffer(8);
    let dst = dst_buffer(8);

    // Missing usage is still an error for a zero-sized copy.
    let src_wrong = buffer(8, BufferUsages::COPY_DST);
    assert_eq!(
        b2b(&src_wrong, 0, &dst, 0, Some(0), false, &ctx()),
        Err(CopyCommandError::MissingBufferUsage {
            side: CopySide::Src,
            actual: BufferUsages::COPY_DST,
            expected: BufferUsages::COPY_SRC,
        })
    );

    // Misaligned offsets are still errors.
    assert_eq!(
        b2b(&src, 0, &dst, 2, Some(0), false, &ctx()),
        Err(CopyCommandError::UnalignedBufferOffset(2))
    );

    // Start overruns are still errors.
    assert_eq!(
        b2b(&src, 12, &dst, 0, Some(0), false, &ctx()),
        Err(CopyCommandError::BufferStartOffsetOverrun {
            start_offset: 12,
            buffer_size: 8,
            side: CopySide::Src,
        })
    );
    assert_eq!(
        b2b(&src, 0, &dst, 12, Some(0), false, &ctx()),
        Err(CopyCommandError::BufferStartOffsetOverrun {
            start_offset: 12,
            buffer_size: 8,
            side: CopySide::Dst,
        })
    );

    // A zero-sized copy at the end of both buffers is valid.
    assert_eq!(b2b(&src, 8, &dst, 8, Some(0), false, &ctx()), Ok(()));
}

#[test]
fn buffer_to_buffer_u64_max_does_not_overflow() {
    let src = src_buffer(u64::MAX);
    let dst = dst_buffer(u64::MAX);

    // Largest multiple of 4 in u64.
    let max_aligned = u64::MAX - 3;

    assert_eq!(
        b2b(&src, 0, &dst, 0, Some(max_aligned), false, &ctx()),
        Ok(())
    );
    // u64::MAX itself is not a multiple of 4.
    assert_eq!(
        b2b(&src, 0, &dst, 0, Some(u64::MAX), false, &ctx()),
        Err(CopyCommandError::UnalignedCopySize(u64::MAX))
    );

    // u64::MAX - 7 is aligned; 7 bytes remain, so a 4-byte copy fits.
    let offset = u64::MAX - 7;
    assert_eq!(b2b(&src, offset, &dst, offset, Some(4), false, &ctx()), Ok(()));

    // The last aligned address has only 3 bytes left; a 4-byte copy is an end
    // overrun, reported without computing a wrapping end offset.
    assert_eq!(
        b2b(&src, max_aligned, &dst, 0, Some(4), false, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: max_aligned,
            size: 4,
            buffer_size: u64::MAX,
            side: CopySide::Src,
        })
    );
    assert_eq!(
        b2b(&src, 0, &dst, max_aligned, Some(4), false, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: max_aligned,
            size: 4,
            buffer_size: u64::MAX,
            side: CopySide::Dst,
        })
    );

    // Zero bytes at the last aligned address are fine.
    assert_eq!(
        b2b(&src, max_aligned, &dst, max_aligned, Some(0), false, &ctx()),
        Ok(())
    );
}

// ---------------------------------------------------------------------------
// copy_buffer_to_texture
// ---------------------------------------------------------------------------

/// The canonical valid 16x16 RGBA8 buffer-to-texture copy: 3904 bytes.
fn b2t_texture() -> TextureDescriptor {
    d2(TextureFormat::Rgba8Unorm)
}

fn b2t_layout() -> TexelCopyBufferLayout {
    layout(0, Some(256), None)
}

fn b2t_buffer() -> BufferInfo {
    src_buffer(3904)
}

fn b2t_size() -> Extent3d {
    ext(16, 16, 1)
}

#[test]
fn buffer_to_texture_accepts_valid_copy_and_exact_buffer_fit() {
    let t = b2t_texture();
    let l = b2t_layout();
    let v = all_view();
    let s = b2t_size();

    assert_eq!(b2t(&b2t_buffer(), &l, &t, &v, &s, &ctx()), Ok(()));

    // 16 rows, stride 256, last row 64 bytes: 15 * 256 + 64 == 3904.
    assert_eq!(
        b2t(&src_buffer(3903), &l, &t, &v, &s, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 3904,
            buffer_size: 3903,
            side: CopySide::Src,
        })
    );
    assert_eq!(b2t(&src_buffer(3904), &l, &t, &v, &s, &ctx()), Ok(()));
}

#[test]
fn buffer_to_texture_single_row_needs_no_bytes_per_row_or_rows_per_image() {
    let t = b2t_texture();
    let v = all_view();
    let s = ext(16, 1, 1);

    // Dense 16-pixel row of RGBA8 is 64 bytes.
    assert_eq!(
        b2t(&src_buffer(64), &dense_layout(), &t, &v, &s, &ctx()),
        Ok(())
    );
    assert_eq!(
        b2t(&src_buffer(63), &dense_layout(), &t, &v, &s, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 64,
            buffer_size: 63,
            side: CopySide::Src,
        })
    );

    // A padded bytes_per_row is validated for alignment but bytes_in_copy for a
    // single row is still the dense 64 bytes (no trailing padding counted).
    let padded = layout(0, Some(256), None);
    assert_eq!(b2t(&src_buffer(64), &padded, &t, &v, &s, &ctx()), Ok(()));
}

#[test]
fn buffer_to_texture_bytes_per_row_alignment_without_feature() {
    let t = b2t_texture();
    let v = all_view();
    let s = b2t_size();

    // 16 RGBA8 pixels need 64 bytes per row; alignment requires a multiple of
    // 256 unless UNRESTRICTED_BYTES_PER_ROW is enabled.
    assert_eq!(
        b2t(&src_buffer(4096), &layout(0, Some(64), None), &t, &v, &s, &ctx()),
        Err(CopyCommandError::UnalignedBytesPerRow {
            bytes_per_row: 64,
            alignment: 256,
        })
    );
    assert_eq!(
        b2t(&src_buffer(4096), &layout(0, Some(128), None), &t, &v, &s, &ctx()),
        Err(CopyCommandError::UnalignedBytesPerRow {
            bytes_per_row: 128,
            alignment: 256,
        })
    );
    assert_eq!(
        b2t(&src_buffer(4096), &layout(0, Some(4), None), &t, &v, &s, &ctx()),
        Err(CopyCommandError::UnalignedBytesPerRow {
            bytes_per_row: 4,
            alignment: 256,
        })
    );
    assert_eq!(
        b2t(&src_buffer(4096), &layout(0, Some(255), None), &t, &v, &s, &ctx()),
        Err(CopyCommandError::UnalignedBytesPerRow {
            bytes_per_row: 255,
            alignment: 256,
        })
    );

    // 0 is a multiple of 256, so the alignment check passes and the linear-data
    // algorithm reports the row as too small.
    assert_eq!(
        b2t(&src_buffer(4096), &layout(0, Some(0), None), &t, &v, &s, &ctx()),
        Err(CopyCommandError::InvalidBytesPerRow)
    );

    // A 512-byte stride is aligned and valid: 15 * 512 + 64 == 7744 bytes.
    assert_eq!(
        b2t(&src_buffer(7744), &layout(0, Some(512), None), &t, &v, &s, &ctx()),
        Ok(())
    );
    assert_eq!(
        b2t(&src_buffer(7743), &layout(0, Some(512), None), &t, &v, &s, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 7744,
            buffer_size: 7743,
            side: CopySide::Src,
        })
    );
}

#[test]
fn buffer_to_texture_bytes_per_row_with_unrestricted_feature() {
    let t = b2t_texture();
    let v = all_view();
    let s = b2t_size();
    let unrestricted = ctx_with(Features::UNRESTRICTED_BYTES_PER_ROW);

    // With the feature the alignment only has to be a multiple of the texel
    // block copy size (4 for RGBA8).
    assert_eq!(
        b2t(
            &src_buffer(1024),
            &layout(0, Some(64), None),
            &t,
            &v,
            &s,
            &unrestricted
        ),
        Ok(())
    );
    // 15 * 64 + 64 == 1024; one byte short overruns.
    assert_eq!(
        b2t(
            &src_buffer(1023),
            &layout(0, Some(64), None),
            &t,
            &v,
            &s,
            &unrestricted
        ),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 1024,
            buffer_size: 1023,
            side: CopySide::Src,
        })
    );

    // 68 is a multiple of 4: 15 * 68 + 64 == 1084.
    assert_eq!(
        b2t(
            &src_buffer(1084),
            &layout(0, Some(68), None),
            &t,
            &v,
            &s,
            &unrestricted
        ),
        Ok(())
    );
    // 66 is not a multiple of 4.
    assert_eq!(
        b2t(
            &src_buffer(4096),
            &layout(0, Some(66), None),
            &t,
            &v,
            &s,
            &unrestricted
        ),
        Err(CopyCommandError::UnalignedBytesPerRow {
            bytes_per_row: 66,
            alignment: 4,
        })
    );
    // Alignment passes for 4, but 4 < 64 bytes in a dense row.
    assert_eq!(
        b2t(
            &src_buffer(4096),
            &layout(0, Some(4), None),
            &t,
            &v,
            &s,
            &unrestricted
        ),
        Err(CopyCommandError::InvalidBytesPerRow)
    );
    assert_eq!(
        b2t(
            &src_buffer(4096),
            &layout(0, Some(0), None),
            &t,
            &v,
            &s,
            &unrestricted
        ),
        Err(CopyCommandError::InvalidBytesPerRow)
    );
}

#[test]
fn buffer_to_texture_bytes_per_row_and_rows_per_image_specified_rules() {
    let t = b2t_texture();
    let v = all_view();

    // Two rows with no bytes_per_row: the "must be specified" error wins over
    // the tiny buffer's overrun.
    let s2 = ext(16, 2, 1);
    assert_eq!(
        b2t(&src_buffer(1), &dense_layout(), &t, &v, &s2, &ctx()),
        Err(CopyCommandError::UnspecifiedBytesPerRow)
    );
    // With bytes_per_row 256, two rows use 256 + 64 == 320 bytes.
    assert_eq!(
        b2t(&src_buffer(320), &layout(0, Some(256), None), &t, &v, &s2, &ctx()),
        Ok(())
    );
    assert_eq!(
        b2t(&src_buffer(319), &layout(0, Some(256), None), &t, &v, &s2, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 320,
            buffer_size: 319,
            side: CopySide::Src,
        })
    );

    // Two array layers: both bytes_per_row and rows_per_image are required.
    let t_layers = d2_layers(TextureFormat::Rgba8Unorm, 16, 16, 2);
    let s_layers = ext(16, 16, 2);
    assert_eq!(
        b2t(&src_buffer(8000), &dense_layout(), &t_layers, &v, &s_layers, &ctx()),
        Err(CopyCommandError::UnspecifiedBytesPerRow)
    );
    assert_eq!(
        b2t(
            &src_buffer(8000),
            &layout(0, Some(256), None),
            &t_layers,
            &v,
            &s_layers,
            &ctx()
        ),
        Err(CopyCommandError::UnspecifiedRowsPerImage)
    );
    // rows_per_image 8 is smaller than the 16 block rows of one image.
    assert_eq!(
        b2t(
            &src_buffer(8000),
            &layout(0, Some(256), Some(8)),
            &t_layers,
            &v,
            &s_layers,
            &ctx()
        ),
        Err(CopyCommandError::InvalidRowsPerImage)
    );
    // rows_per_image 0 is also invalid.
    assert_eq!(
        b2t(
            &src_buffer(8000),
            &layout(0, Some(256), Some(0)),
            &t_layers,
            &v,
            &s_layers,
            &ctx()
        ),
        Err(CopyCommandError::InvalidRowsPerImage)
    );

    // rows_per_image 16: image stride = 16 * 256 = 4096; two images use
    // 4096 + 3904 == 8000 bytes.
    assert_eq!(
        b2t(
            &src_buffer(8000),
            &layout(0, Some(256), Some(16)),
            &t_layers,
            &v,
            &s_layers,
            &ctx()
        ),
        Ok(())
    );
    assert_eq!(
        b2t(
            &src_buffer(7999),
            &layout(0, Some(256), Some(16)),
            &t_layers,
            &v,
            &s_layers,
            &ctx()
        ),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 8000,
            buffer_size: 7999,
            side: CopySide::Src,
        })
    );

    // A single-row copy never requires rows_per_image, even with an explicit
    // and larger-than-needed rows_per_image: bytes_in_copy ignores it for one
    // image.
    let t_one = d2_sized(TextureFormat::Rgba8Unorm, 16, 1);
    assert_eq!(
        b2t(
            &src_buffer(64),
            &layout(0, None, Some(4)),
            &t_one,
            &v,
            &ext(16, 1, 1),
            &ctx()
        ),
        Ok(())
    );
}

#[test]
fn buffer_to_texture_range_and_usage_order() {
    let l = b2t_layout();
    let s = b2t_size();
    let src_wrong = buffer(4096, BufferUsages::COPY_DST);
    let dst_wrong = with_texture_usage(d2(TextureFormat::Rgba8Unorm), TextureUsages::COPY_SRC);

    // 1. A bad range beats missing usages on both sides.
    let bad_mip = view_in(1, 0, 0, 0, TextureAspect::All);
    assert_eq!(
        b2t(&src_wrong, &l, &dst_wrong, &bad_mip, &s, &ctx()),
        Err(CopyCommandError::InvalidTextureMipLevel {
            level: 1,
            total: 1,
        })
    );

    // 2. A texture range overrun also beats missing usages.
    let over = at(8, 0);
    let wide = ext(32, 16, 1);
    assert_eq!(
        b2t(&src_wrong, &l, &dst_wrong, &over, &wide, &ctx()),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 8,
            end_offset: 40,
            texture_size: 16,
            dimension: TextureErrorDimension::X,
            side: CopySide::Dst,
            plane: None,
        })
    );

    // 3. Source buffer usage is checked before destination texture usage.
    assert_eq!(
        b2t(&src_wrong, &l, &dst_wrong, &all_view(), &s, &ctx()),
        Err(CopyCommandError::MissingBufferUsage {
            side: CopySide::Src,
            actual: BufferUsages::COPY_DST,
            expected: BufferUsages::COPY_SRC,
        })
    );
    assert_eq!(
        b2t(&src_buffer(4096), &l, &dst_wrong, &all_view(), &s, &ctx()),
        Err(CopyCommandError::MissingTextureUsage {
            side: CopySide::Dst,
            actual: TextureUsages::COPY_SRC,
            expected: TextureUsages::COPY_DST,
        })
    );

    // 4. Destination usage is checked before the destination format rule:
    //    a Depth24Plus texture that lacks COPY_DST reports the usage first.
    let depth_no_dst =
        with_texture_usage(d2_sized(TextureFormat::Depth24Plus, 8, 8), TextureUsages::COPY_SRC);
    assert_eq!(
        b2t(
            &src_buffer(4096),
            &layout(0, Some(256), None),
            &depth_no_dst,
            &all_view(),
            &ext(8, 8, 1),
            &ctx()
        ),
        Err(CopyCommandError::MissingTextureUsage {
            side: CopySide::Dst,
            actual: TextureUsages::COPY_SRC,
            expected: TextureUsages::COPY_DST,
        })
    );

    // 5. The destination format rule is checked before sample count and
    //    layout: a 4x-multisampled Depth24Plus copy over a 1-byte stride still
    //    reports the forbidden format.
    let depth_ms = with_samples(d2_sized(TextureFormat::Depth24Plus, 8, 8), 4);
    assert_eq!(
        b2t(
            &src_buffer(4096),
            &layout(0, Some(1), None),
            &depth_ms,
            &all_view(),
            &ext(8, 8, 1),
            &ctx()
        ),
        Err(CopyCommandError::CopyToForbiddenTextureFormat(
            TextureFormat::Depth24Plus
        ))
    );

    // 6. `validate_texture_buffer_copy` runs before `validate_linear_texture_data`:
    //    an 8x8 RGBA8 copy with bytes_per_row 16 reports the row-alignment
    //    error (not InvalidBytesPerRow), because 16 is not a multiple of 256.
    let t8 = d2_sized(TextureFormat::Rgba8Unorm, 8, 8);
    let l8 = layout(0, Some(16), None);
    let s8 = ext(8, 8, 1);
    assert_eq!(
        b2t(&src_buffer(4096), &l8, &t8, &all_view(), &s8, &ctx()),
        Err(CopyCommandError::UnalignedBytesPerRow {
            bytes_per_row: 16,
            alignment: 256,
        })
    );
    // With UNRESTRICTED_BYTES_PER_ROW the alignment passes (16 % 4 == 0) and
    // the linear-data algorithm reports the row as too small for 8 RGBA8
    // pixels (dense row is 32 bytes).
    assert_eq!(
        b2t(
            &src_buffer(4096),
            &l8,
            &t8,
            &all_view(),
            &s8,
            &ctx_with(Features::UNRESTRICTED_BYTES_PER_ROW)
        ),
        Err(CopyCommandError::InvalidBytesPerRow)
    );

    // 7. The "bytes_per_row must be specified" rule runs before buffer bounds.
    let t8x2 = d2_sized(TextureFormat::Rgba8Unorm, 8, 2);
    assert_eq!(
        b2t(
            &src_buffer(1),
            &dense_layout(),
            &t8x2,
            &all_view(),
            &ext(8, 2, 1),
            &ctx()
        ),
        Err(CopyCommandError::UnspecifiedBytesPerRow)
    );
}

#[test]
fn buffer_to_texture_buffer_offset_alignment_and_bounds() {
    let t = b2t_texture();
    let v = all_view();
    let s = b2t_size();

    // Buffer offset must be aligned to the texel block size (4 for RGBA8).
    assert_eq!(
        b2t(&src_buffer(4096), &layout(2, Some(256), None), &t, &v, &s, &ctx()),
        Err(CopyCommandError::UnalignedBufferOffset(2))
    );
    // offset 4 + 3904 bytes fits an 3908-byte buffer.
    assert_eq!(
        b2t(&src_buffer(3908), &layout(4, Some(256), None), &t, &v, &s, &ctx()),
        Ok(())
    );
    assert_eq!(
        b2t(&src_buffer(3907), &layout(4, Some(256), None), &t, &v, &s, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 4,
            size: 3904,
            buffer_size: 3907,
            side: CopySide::Src,
        })
    );

    // Start overrun: the offset is aligned but past the buffer end.
    assert_eq!(
        b2t(&src_buffer(4096), &layout(4100, Some(256), None), &t, &v, &s, &ctx()),
        Err(CopyCommandError::BufferStartOffsetOverrun {
            start_offset: 4100,
            buffer_size: 4096,
            side: CopySide::Src,
        })
    );
    // offset == buffer size is not a start overrun; a non-zero copy is an end
    // overrun.
    assert_eq!(
        b2t(&src_buffer(4096), &layout(4096, Some(256), None), &t, &v, &s, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 4096,
            size: 3904,
            buffer_size: 4096,
            side: CopySide::Src,
        })
    );

    // A non-depth format with a block size larger than 4: Rgba16Unorm has
    // block_copy_size 8, so offset 4 is misaligned and offset 8 is aligned.
    let t16 = d2_sized(TextureFormat::Rgba16Unorm, 8, 8);
    let s16 = ext(8, 8, 1);
    let l16 = layout(4, Some(256), None);
    assert_eq!(
        b2t(&src_buffer(4096), &l16, &t16, &all_view(), &s16, &ctx()),
        Err(CopyCommandError::UnalignedBufferOffset(4))
    );
    // 8 pixels * 8 bytes == 64; 7 * 256 + 64 == 1856.
    assert_eq!(
        b2t(&src_buffer(1864), &layout(8, Some(256), None), &t16, &all_view(), &s16, &ctx()),
        Ok(())
    );

    // Near u64::MAX the bounds comparison is overflow-safe: offset + bytes is
    // never computed, so the overrun is reported with the original payload.
    let huge_offset = u64::MAX - 3; // divisible by 4
    assert_eq!(
        b2t(
            &src_buffer(u64::MAX),
            &layout(huge_offset, Some(256), None),
            &t,
            &v,
            &s,
            &ctx()
        ),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: huge_offset,
            size: 3904,
            buffer_size: u64::MAX,
            side: CopySide::Src,
        })
    );

    // Alignment is checked before the bounds (even with a zero-byte buffer).
    assert_eq!(
        b2t(&src_buffer(0), &layout(2, Some(256), None), &t, &v, &s, &ctx()),
        Err(CopyCommandError::UnalignedBufferOffset(2))
    );

}

#[test]
fn buffer_to_texture_texture_bounds_and_block_alignment() {
    let t = b2t_texture();
    let l = b2t_layout();

    // X overrun: 12..20 on a 16-wide texture.
    assert_eq!(
        b2t(&src_buffer(4096), &l, &t, &at(12, 0), &ext(8, 8, 1), &ctx()),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 12,
            end_offset: 20,
            texture_size: 16,
            dimension: TextureErrorDimension::X,
            side: CopySide::Dst,
            plane: None,
        })
    );

    // Y overrun.
    assert_eq!(
        b2t(&src_buffer(4096), &l, &t, &at(0, 12), &ext(8, 8, 1), &ctx()),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 12,
            end_offset: 20,
            texture_size: 16,
            dimension: TextureErrorDimension::Y,
            side: CopySide::Dst,
            plane: None,
        })
    );

    // Z (array layer) overrun on a 4-layer D2 texture.
    let t_layers = d2_layers(TextureFormat::Rgba8Unorm, 16, 16, 4);
    let layer_view = view_in(0, 0, 0, 3, TextureAspect::All);
    assert_eq!(
        b2t(
            &src_buffer(4096),
            &l,
            &t_layers,
            &layer_view,
            &ext(16, 16, 2),
            &ctx()
        ),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 3,
            end_offset: 5,
            texture_size: 4,
            dimension: TextureErrorDimension::Z,
            side: CopySide::Dst,
            plane: None,
        })
    );

    // Compressed format: BC1 has 4x4 blocks and 8-byte blocks.
    let bc = d2(TextureFormat::Bc1RgbaUnorm);
    let s8 = ext(8, 8, 1);
    // A block-aligned 8x8 copy of a 16x16 BC1 texture: 2 block rows * 256 + 16
    // bytes in the last row == 272.
    assert_eq!(
        b2t(&src_buffer(272), &layout(0, Some(256), None), &bc, &all_view(), &s8, &ctx()),
        Ok(())
    );
    // Origin x/y and copy width/height must be multiples of 4.
    assert_eq!(
        b2t(&src_buffer(272), &layout(0, Some(256), None), &bc, &at(2, 0), &s8, &ctx()),
        Err(CopyCommandError::UnalignedCopyOriginX)
    );
    assert_eq!(
        b2t(&src_buffer(272), &layout(0, Some(256), None), &bc, &at(0, 2), &s8, &ctx()),
        Err(CopyCommandError::UnalignedCopyOriginY)
    );
    assert_eq!(
        b2t(&src_buffer(272), &layout(0, Some(256), None), &bc, &all_view(), &ext(6, 8, 1), &ctx()),
        Err(CopyCommandError::UnalignedCopyWidth)
    );
    assert_eq!(
        b2t(&src_buffer(272), &layout(0, Some(256), None), &bc, &all_view(), &ext(8, 6, 1), &ctx()),
        Err(CopyCommandError::UnalignedCopyHeight)
    );
    // With UNRESTRICTED_BYTES_PER_ROW a 16-byte row stride is allowed:
    // 1 * 16 + 16 == 32 bytes.
    assert_eq!(
        b2t(
            &src_buffer(32),
            &layout(0, Some(16), None),
            &bc,
            &all_view(),
            &s8,
            &ctx_with(Features::UNRESTRICTED_BYTES_PER_ROW)
        ),
        Ok(())
    );
}

#[test]
fn buffer_to_texture_d1_d2_layers_and_d3_semantics() {
    let l = layout(0, Some(256), None);

    // D1: one row, one layer; height and depth extent are both 1.
    let t1 = d1(TextureFormat::Rgba8Unorm, 8);
    let s1 = ext(8, 1, 1);
    assert_eq!(b2t(&src_buffer(32), &dense_layout(), &t1, &all_view(), &s1, &ctx()), Ok(()));
    assert_eq!(
        b2t(&src_buffer(32), &dense_layout(), &t1, &all_view(), &ext(8, 2, 1), &ctx()),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 0,
            end_offset: 2,
            texture_size: 1,
            dimension: TextureErrorDimension::Y,
            side: CopySide::Dst,
            plane: None,
        })
    );
    assert_eq!(
        b2t(&src_buffer(32), &dense_layout(), &t1, &all_view(), &ext(8, 1, 2), &ctx()),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 0,
            end_offset: 2,
            texture_size: 1,
            dimension: TextureErrorDimension::Z,
            side: CopySide::Dst,
            plane: None,
        })
    );

    // D2 array: origin.z is the first array layer, copy depth is the layer
    // count. Layers 1..3 of a 4-layer texture are valid with rows_per_image.
    let t_layers = d2_layers(TextureFormat::Rgba8Unorm, 16, 16, 4);
    let s_layers = ext(16, 16, 2);
    let l_layers = layout(0, Some(256), Some(16));
    let layer1 = view_in(0, 0, 0, 1, TextureAspect::All);
    assert_eq!(
        b2t(&src_buffer(8000), &l_layers, &t_layers, &layer1, &s_layers, &ctx()),
        Ok(())
    );
    let layer3 = view_in(0, 0, 0, 3, TextureAspect::All);
    assert_eq!(
        b2t(&src_buffer(8000), &l_layers, &t_layers, &layer3, &s_layers, &ctx()),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 3,
            end_offset: 5,
            texture_size: 4,
            dimension: TextureErrorDimension::Z,
            side: CopySide::Dst,
            plane: None,
        })
    );
    // Without rows_per_image, a multi-layer copy is rejected.
    assert_eq!(
        b2t(&src_buffer(8000), &l, &t_layers, &layer1, &s_layers, &ctx()),
        Err(CopyCommandError::UnspecifiedRowsPerImage)
    );

    // D3: origin.z is the first depth slice, copy depth is the slice count.
    let t3 = d3(TextureFormat::Rgba8Unorm, 16, 16, 4);
    let depth1 = view_in(0, 0, 0, 1, TextureAspect::All);
    assert_eq!(
        b2t(&src_buffer(8000), &l_layers, &t3, &depth1, &s_layers, &ctx()),
        Ok(())
    );
    let depth3 = view_in(0, 0, 0, 3, TextureAspect::All);
    assert_eq!(
        b2t(&src_buffer(8000), &l_layers, &t3, &depth3, &s_layers, &ctx()),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 3,
            end_offset: 5,
            texture_size: 4,
            dimension: TextureErrorDimension::Z,
            side: CopySide::Dst,
            plane: None,
        })
    );
}

#[test]
fn buffer_to_texture_depth_stencil_format_restrictions() {
    // All depth/stencil copies must cover the full X/Y extent.
    let s = ext(8, 8, 1);
    let v = all_view();
    let l = layout(0, Some(256), None);

    // Depth24Plus and Depth32Float cannot be buffer-to-texture destinations.
    for format in [TextureFormat::Depth24Plus, TextureFormat::Depth32Float] {
        let t = d2_sized(format, 8, 8);
        assert_eq!(
            b2t(&src_buffer(4096), &l, &t, &v, &s, &ctx()),
            Err(CopyCommandError::CopyToForbiddenTextureFormat(format))
        );
        // Even with a misaligned row stride, the format check runs first.
        assert_eq!(
            b2t(&src_buffer(4096), &layout(0, Some(1), None), &t, &v, &s, &ctx()),
            Err(CopyCommandError::CopyToForbiddenTextureFormat(format))
        );
        // Aspect DepthOnly is forbidden for the same formats too.
        assert_eq!(
            b2t(
                &src_buffer(4096),
                &l,
                &t,
                &view_in(0, 0, 0, 0, TextureAspect::DepthOnly),
                &s,
                &ctx()
            ),
            Err(CopyCommandError::CopyToForbiddenTextureFormat(format))
        );
    }

    // Combined depth/stencil: DepthOnly is forbidden as a destination aspect.
    for format in [
        TextureFormat::Depth24PlusStencil8,
        TextureFormat::Depth32FloatStencil8,
    ] {
        let t = d2_sized(format, 8, 8);
        assert_eq!(
            b2t(
                &src_buffer(4096),
                &l,
                &t,
                &view_in(0, 0, 0, 0, TextureAspect::DepthOnly),
                &s,
                &ctx()
            ),
            Err(CopyCommandError::CopyToForbiddenTextureFormatAspect {
                format,
                aspect: TextureAspect::DepthOnly,
            })
        );
        // All selects two aspects, so `validate_texture_buffer_copy` rejects
        // it with CopyAspectNotOne after the destination-format check passes.
        assert_eq!(
            b2t(&src_buffer(4096), &l, &t, &v, &s, &ctx()),
            Err(CopyCommandError::CopyAspectNotOne)
        );
        // StencilOnly is a single, permitted aspect: 8 bytes per row; 7 * 256
        // + 8 == 1800 bytes.
        assert_eq!(
            b2t(
                &src_buffer(1800),
                &l,
                &t,
                &view_in(0, 0, 0, 0, TextureAspect::StencilOnly),
                &s,
                &ctx()
            ),
            Ok(())
        );
    }

    // Depth16Unorm accepts All and DepthOnly: 16 bytes per row; 7 * 256 + 16
    // == 1808 bytes.
    let t16 = d2_sized(TextureFormat::Depth16Unorm, 8, 8);
    assert_eq!(b2t(&src_buffer(1808), &l, &t16, &v, &s, &ctx()), Ok(()));
    assert_eq!(
        b2t(
            &src_buffer(1808),
            &l,
            &t16,
            &view_in(0, 0, 0, 0, TextureAspect::DepthOnly),
            &s,
            &ctx()
        ),
        Ok(())
    );
    // Without UNRESTRICTED_BYTES_PER_ROW a 16-byte row stride is rejected;
    // with it the stride is block-aligned (2) and 7 * 16 + 16 == 128 bytes.
    assert_eq!(
        b2t(&src_buffer(128), &layout(0, Some(16), None), &t16, &v, &s, &ctx()),
        Err(CopyCommandError::UnalignedBytesPerRow {
            bytes_per_row: 16,
            alignment: 256,
        })
    );
    assert_eq!(
        b2t(
            &src_buffer(128),
            &layout(0, Some(16), None),
            &t16,
            &v,
            &s,
            &ctx_with(Features::UNRESTRICTED_BYTES_PER_ROW)
        ),
        Ok(())
    );

    // Stencil8 accepts All and StencilOnly: 8 bytes per row, 1800 bytes.
    let t_stencil = d2_sized(TextureFormat::Stencil8, 8, 8);
    assert_eq!(
        b2t(&src_buffer(1800), &l, &t_stencil, &v, &s, &ctx()),
        Ok(())
    );
    assert_eq!(
        b2t(
            &src_buffer(1800),
            &l,
            &t_stencil,
            &view_in(0, 0, 0, 0, TextureAspect::StencilOnly),
            &s,
            &ctx()
        ),
        Ok(())
    );

    // Depth/stencil formats require a full-extent X/Y copy.
    let t16_big = d2_sized(TextureFormat::Depth16Unorm, 16, 16);
    assert_eq!(
        b2t(&src_buffer(4096), &l, &t16_big, &v, &ext(8, 8, 1), &ctx()),
        Err(CopyCommandError::UnsupportedPartialTransfer {
            format: TextureFormat::Depth16Unorm,
            sample_count: 1,
            start_offset: 0,
            end_offset: 8,
            texture_size: 16,
            dimension: TextureErrorDimension::X,
            side: CopySide::Dst,
        })
    );
    // A non-zero origin is also a partial copy.
    let shifted = at(8, 0);
    let l16_big = layout(0, Some(256), None);
    assert_eq!(
        b2t(&src_buffer(4096), &l16_big, &t16_big, &shifted, &ext(8, 16, 1), &ctx()),
        Err(CopyCommandError::UnsupportedPartialTransfer {
            format: TextureFormat::Depth16Unorm,
            sample_count: 1,
            start_offset: 8,
            end_offset: 16,
            texture_size: 16,
            dimension: TextureErrorDimension::X,
            side: CopySide::Dst,
        })
    );
}

#[test]
fn buffer_to_texture_depth_downlevel_check_and_order() {
    let t = d2_sized(TextureFormat::Depth16Unorm, 8, 8);
    let l = layout(0, Some(256), None);
    let s = ext(8, 8, 1);

    // Valid depth copy: the capability check is the only remaining gate.
    assert_eq!(b2t(&src_buffer(1808), &l, &t, &all_view(), &s, &ctx()), Ok(()));
    assert_eq!(
        b2t(&src_buffer(1808), &l, &t, &all_view(), &s, &ctx_without_depth()),
        Err(CopyCommandError::MissingDepthTextureAndBufferCopies)
    );

    // `validate_linear_texture_data` runs first: a 1807-byte buffer reports the
    // end overrun, not the missing downlevel flag.
    assert_eq!(
        b2t(&src_buffer(1807), &l, &t, &all_view(), &s, &ctx_without_depth()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 1808,
            buffer_size: 1807,
            side: CopySide::Src,
        })
    );

    // Usage checks run even earlier: missing COPY_DST wins over the flag.
    let no_dst = with_texture_usage(d2_sized(TextureFormat::Depth16Unorm, 8, 8), TextureUsages::COPY_SRC);
    assert_eq!(
        b2t(&src_buffer(1808), &l, &no_dst, &all_view(), &s, &ctx_without_depth()),
        Err(CopyCommandError::MissingTextureUsage {
            side: CopySide::Dst,
            actual: TextureUsages::COPY_SRC,
            expected: TextureUsages::COPY_DST,
        })
    );

    // Color textures never consult the flag.
    let color = d2_sized(TextureFormat::Rgba8Unorm, 8, 8);
    let color_layout = layout(0, Some(256), None);
    assert_eq!(
        b2t(&src_buffer(1824), &color_layout, &color, &all_view(), &s, &ctx_without_depth()),
        Ok(())
    );
}

#[test]
fn buffer_to_texture_zero_copy_still_validates() {
    let t = b2t_texture();
    let v = all_view();
    let zero = ext(0, 0, 1);

    // A zero-sized copy with a 0-byte buffer and dense layout is valid.
    assert_eq!(
        b2t(&src_buffer(0), &dense_layout(), &t, &v, &zero, &ctx()),
        Ok(())
    );

    // Missing source usage is still an error.
    let src_wrong = buffer(0, BufferUsages::COPY_DST);
    assert_eq!(
        b2t(&src_wrong, &dense_layout(), &t, &v, &zero, &ctx()),
        Err(CopyCommandError::MissingBufferUsage {
            side: CopySide::Src,
            actual: BufferUsages::COPY_DST,
            expected: BufferUsages::COPY_SRC,
        })
    );

    // A forced bytes_per_row is still alignment-checked.
    assert_eq!(
        b2t(&src_buffer(0), &layout(0, Some(1), None), &t, &v, &zero, &ctx()),
        Err(CopyCommandError::UnalignedBytesPerRow {
            bytes_per_row: 1,
            alignment: 256,
        })
    );

    // A zero height with a non-zero width still needs bytes_per_row (height
    // blocks > 1 would require multiple rows in the linear-data algorithm).
    let t_wide = d2_sized(TextureFormat::Rgba8Unorm, 16, 16);
    assert_eq!(
        b2t(&src_buffer(0), &dense_layout(), &t_wide, &v, &ext(16, 16, 0), &ctx()),
        Err(CopyCommandError::UnspecifiedBytesPerRow)
    );
    // With an explicit bytes_per_row the zero-depth copy is valid with a
    // zero-byte buffer.
    assert_eq!(
        b2t(
            &src_buffer(0),
            &layout(0, Some(256), None),
            &t_wide,
            &v,
            &ext(16, 16, 0),
            &ctx()
        ),
        Ok(())
    );

    // An out-of-range origin is still a range error for a zero-sized copy.
    assert_eq!(
        b2t(&src_buffer(0), &dense_layout(), &t, &at(20, 0), &zero, &ctx()),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 20,
            end_offset: 20,
            texture_size: 16,
            dimension: TextureErrorDimension::X,
            side: CopySide::Dst,
            plane: None,
        })
    );
}

#[test]
fn buffer_to_texture_size_overflow_is_reported() {
    // 64x1 RGBA8 with 200 million array layers, stride 256 and rows_per_image
    // u32::MAX: the per-layer stride fits u64, but (layers - 1) * stride and
    // the final addition overflow. The copy-info error becomes SizeOverflow.
    let t = d2_layers(TextureFormat::Rgba8Unorm, 64, 1, 200_000_000);
    let s = ext(64, 1, 200_000_000);
    let l = layout(0, Some(256), Some(u32::MAX));

    assert_eq!(
        b2t(&src_buffer(0), &l, &t, &all_view(), &s, &ctx()),
        Err(CopyCommandError::SizeOverflow)
    );
    // The overflow wins over buffer bounds too: even a u64::MAX buffer would
    // not change the get_buffer_texture_copy_info error.
    assert_eq!(
        b2t(&src_buffer(u64::MAX), &l, &t, &all_view(), &s, &ctx()),
        Err(CopyCommandError::SizeOverflow)
    );
}

// ---------------------------------------------------------------------------
// copy_texture_to_buffer
// ---------------------------------------------------------------------------

#[test]
fn texture_to_buffer_accepts_valid_copy_and_exact_buffer_fit() {
    let t = d2(TextureFormat::Rgba8Unorm);
    let l = layout(0, Some(256), None);
    let v = all_view();
    let s = ext(16, 16, 1);

    assert_eq!(t2b(&t, &v, &l, &dst_buffer(3904), &s, &ctx()), Ok(()));
    // 16 rows, stride 256, last row 64 bytes: 15 * 256 + 64 == 3904.
    assert_eq!(
        t2b(&t, &v, &l, &dst_buffer(3903), &s, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 3904,
            buffer_size: 3903,
            side: CopySide::Dst,
        })
    );
    assert_eq!(t2b(&t, &v, &l, &dst_buffer(3904), &s, &ctx()), Ok(()));
}

#[test]
fn texture_to_buffer_single_row_needs_no_bytes_per_row_or_rows_per_image() {
    let t = d2(TextureFormat::Rgba8Unorm);
    let v = all_view();
    let s = ext(16, 1, 1);

    assert_eq!(
        t2b(&t, &v, &dense_layout(), &dst_buffer(64), &s, &ctx()),
        Ok(())
    );
    assert_eq!(
        t2b(&t, &v, &dense_layout(), &dst_buffer(63), &s, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 64,
            buffer_size: 63,
            side: CopySide::Dst,
        })
    );

    // A padded bytes_per_row is alignment-checked, but a single row only
    // requires the dense 64 bytes.
    let padded = layout(0, Some(256), None);
    assert_eq!(t2b(&t, &v, &padded, &dst_buffer(64), &s, &ctx()), Ok(()));

    // An explicit rows_per_image larger than the copy height is allowed for a
    // single image.
    assert_eq!(
        t2b(&t, &v, &layout(0, None, Some(4)), &dst_buffer(64), &s, &ctx()),
        Ok(())
    );
}

#[test]
fn texture_to_buffer_bytes_per_row_alignment_without_feature() {
    let t = d2(TextureFormat::Rgba8Unorm);
    let v = all_view();
    let s = ext(16, 16, 1);

    assert_eq!(
        t2b(&t, &v, &layout(0, Some(64), None), &dst_buffer(4096), &s, &ctx()),
        Err(CopyCommandError::UnalignedBytesPerRow {
            bytes_per_row: 64,
            alignment: 256,
        })
    );
    assert_eq!(
        t2b(&t, &v, &layout(0, Some(128), None), &dst_buffer(4096), &s, &ctx()),
        Err(CopyCommandError::UnalignedBytesPerRow {
            bytes_per_row: 128,
            alignment: 256,
        })
    );
    assert_eq!(
        t2b(&t, &v, &layout(0, Some(4), None), &dst_buffer(4096), &s, &ctx()),
        Err(CopyCommandError::UnalignedBytesPerRow {
            bytes_per_row: 4,
            alignment: 256,
        })
    );
    assert_eq!(
        t2b(&t, &v, &layout(0, Some(255), None), &dst_buffer(4096), &s, &ctx()),
        Err(CopyCommandError::UnalignedBytesPerRow {
            bytes_per_row: 255,
            alignment: 256,
        })
    );

    // 0 is a multiple of 256, so the alignment check passes and the
    // linear-data algorithm rejects the too-small row.
    assert_eq!(
        t2b(&t, &v, &layout(0, Some(0), None), &dst_buffer(4096), &s, &ctx()),
        Err(CopyCommandError::InvalidBytesPerRow)
    );

    // 15 * 512 + 64 == 7744.
    assert_eq!(
        t2b(&t, &v, &layout(0, Some(512), None), &dst_buffer(7744), &s, &ctx()),
        Ok(())
    );
    assert_eq!(
        t2b(&t, &v, &layout(0, Some(512), None), &dst_buffer(7743), &s, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 7744,
            buffer_size: 7743,
            side: CopySide::Dst,
        })
    );
}

#[test]
fn texture_to_buffer_bytes_per_row_with_unrestricted_feature() {
    let t = d2(TextureFormat::Rgba8Unorm);
    let v = all_view();
    let s = ext(16, 16, 1);
    let unrestricted = ctx_with(Features::UNRESTRICTED_BYTES_PER_ROW);

    assert_eq!(
        t2b(
            &t,
            &v,
            &layout(0, Some(64), None),
            &dst_buffer(1024),
            &s,
            &unrestricted
        ),
        Ok(())
    );
    assert_eq!(
        t2b(
            &t,
            &v,
            &layout(0, Some(64), None),
            &dst_buffer(1023),
            &s,
            &unrestricted
        ),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 1024,
            buffer_size: 1023,
            side: CopySide::Dst,
        })
    );
    // 15 * 68 + 64 == 1084.
    assert_eq!(
        t2b(
            &t,
            &v,
            &layout(0, Some(68), None),
            &dst_buffer(1084),
            &s,
            &unrestricted
        ),
        Ok(())
    );
    assert_eq!(
        t2b(
            &t,
            &v,
            &layout(0, Some(66), None),
            &dst_buffer(4096),
            &s,
            &unrestricted
        ),
        Err(CopyCommandError::UnalignedBytesPerRow {
            bytes_per_row: 66,
            alignment: 4,
        })
    );
    assert_eq!(
        t2b(
            &t,
            &v,
            &layout(0, Some(4), None),
            &dst_buffer(4096),
            &s,
            &unrestricted
        ),
        Err(CopyCommandError::InvalidBytesPerRow)
    );
    assert_eq!(
        t2b(
            &t,
            &v,
            &layout(0, Some(0), None),
            &dst_buffer(4096),
            &s,
            &unrestricted
        ),
        Err(CopyCommandError::InvalidBytesPerRow)
    );
}

#[test]
fn texture_to_buffer_bytes_per_row_and_rows_per_image_specified_rules() {
    let t = d2(TextureFormat::Rgba8Unorm);
    let v = all_view();

    // Two rows with no bytes_per_row: the "must be specified" error wins over
    // the tiny buffer's overrun.
    let s2 = ext(16, 2, 1);
    assert_eq!(
        t2b(&t, &v, &dense_layout(), &dst_buffer(1), &s2, &ctx()),
        Err(CopyCommandError::UnspecifiedBytesPerRow)
    );
    // 256 + 64 == 320 bytes.
    assert_eq!(
        t2b(&t, &v, &layout(0, Some(256), None), &dst_buffer(320), &s2, &ctx()),
        Ok(())
    );
    assert_eq!(
        t2b(&t, &v, &layout(0, Some(256), None), &dst_buffer(319), &s2, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 320,
            buffer_size: 319,
            side: CopySide::Dst,
        })
    );

    // Two array layers: both bytes_per_row and rows_per_image are required.
    let t_layers = d2_layers(TextureFormat::Rgba8Unorm, 16, 16, 2);
    let s_layers = ext(16, 16, 2);
    assert_eq!(
        t2b(&t_layers, &v, &dense_layout(), &dst_buffer(8000), &s_layers, &ctx()),
        Err(CopyCommandError::UnspecifiedBytesPerRow)
    );
    assert_eq!(
        t2b(
            &t_layers,
            &v,
            &layout(0, Some(256), None),
            &dst_buffer(8000),
            &s_layers,
            &ctx()
        ),
        Err(CopyCommandError::UnspecifiedRowsPerImage)
    );
    assert_eq!(
        t2b(
            &t_layers,
            &v,
            &layout(0, Some(256), Some(8)),
            &dst_buffer(8000),
            &s_layers,
            &ctx()
        ),
        Err(CopyCommandError::InvalidRowsPerImage)
    );
    assert_eq!(
        t2b(
            &t_layers,
            &v,
            &layout(0, Some(256), Some(0)),
            &dst_buffer(8000),
            &s_layers,
            &ctx()
        ),
        Err(CopyCommandError::InvalidRowsPerImage)
    );
    // image stride 16 * 256 == 4096; two images use 4096 + 3904 == 8000.
    assert_eq!(
        t2b(
            &t_layers,
            &v,
            &layout(0, Some(256), Some(16)),
            &dst_buffer(8000),
            &s_layers,
            &ctx()
        ),
        Ok(())
    );
    assert_eq!(
        t2b(
            &t_layers,
            &v,
            &layout(0, Some(256), Some(16)),
            &dst_buffer(7999),
            &s_layers,
            &ctx()
        ),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 8000,
            buffer_size: 7999,
            side: CopySide::Dst,
        })
    );
}

#[test]
fn texture_to_buffer_usage_and_range_order() {
    let s = ext(16, 16, 1);
    let l = layout(0, Some(256), None);
    // Source texture missing COPY_SRC; destination buffer missing COPY_DST.
    // The buffer is large enough for the canonical copy so that the
    // destination usage check (which runs after the linear-data bounds check)
    // is reachable.
    let tex_wrong = with_texture_usage(d2(TextureFormat::Rgba8Unorm), TextureUsages::COPY_DST);
    let buf_wrong = buffer(3904, BufferUsages::COPY_SRC);

    // 1. A bad range beats missing usages on both sides.
    let bad_mip = view_in(1, 0, 0, 0, All);
    assert_eq!(
        t2b(&tex_wrong, &bad_mip, &l, &buf_wrong, &s, &ctx()),
        Err(CopyCommandError::InvalidTextureMipLevel {
            level: 1,
            total: 1,
        })
    );

    // 2. A texture range overrun also beats missing usages.
    let over = at(8, 0);
    let wide = ext(32, 16, 1);
    assert_eq!(
        t2b(&tex_wrong, &over, &l, &buf_wrong, &wide, &ctx()),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 8,
            end_offset: 40,
            texture_size: 16,
            dimension: TextureErrorDimension::X,
            side: CopySide::Src,
            plane: None,
        })
    );

    // 3. Source texture usage before destination buffer usage.
    assert_eq!(
        t2b(&tex_wrong, &all_view(), &l, &buf_wrong, &s, &ctx()),
        Err(CopyCommandError::MissingTextureUsage {
            side: CopySide::Src,
            actual: TextureUsages::COPY_DST,
            expected: TextureUsages::COPY_SRC,
        })
    );
    assert_eq!(
        t2b(&d2(TextureFormat::Rgba8Unorm), &all_view(), &l, &buf_wrong, &s, &ctx()),
        Err(CopyCommandError::MissingBufferUsage {
            side: CopySide::Dst,
            actual: BufferUsages::COPY_SRC,
            expected: BufferUsages::COPY_DST,
        })
    );

    // 4. Source usage is checked before the source format rule.
    let s8 = ext(8, 8, 1);
    let l8 = layout(0, Some(256), None);
    let depth_no_src =
        with_texture_usage(d2_sized(TextureFormat::Depth24Plus, 8, 8), TextureUsages::COPY_DST);
    assert_eq!(
        t2b(&depth_no_src, &all_view(), &l8, &dst_buffer(4096), &s8, &ctx()),
        Err(CopyCommandError::MissingTextureUsage {
            side: CopySide::Src,
            actual: TextureUsages::COPY_DST,
            expected: TextureUsages::COPY_SRC,
        })
    );

    // 5. The source format rule is checked before sample count and layout.
    let depth_ms = with_samples(d2_sized(TextureFormat::Depth24Plus, 8, 8), 4);
    assert_eq!(
        t2b(
            &depth_ms,
            &all_view(),
            &layout(0, Some(1), None),
            &dst_buffer(4096),
            &s8,
            &ctx()
        ),
        Err(CopyCommandError::CopyFromForbiddenTextureFormat(
            TextureFormat::Depth24Plus
        ))
    );

    // 6. `validate_texture_buffer_copy` before `validate_linear_texture_data`.
    let t8 = d2_sized(TextureFormat::Rgba8Unorm, 8, 8);
    let l_bad_row = layout(0, Some(16), None);
    assert_eq!(
        t2b(&t8, &all_view(), &l_bad_row, &dst_buffer(4096), &s8, &ctx()),
        Err(CopyCommandError::UnalignedBytesPerRow {
            bytes_per_row: 16,
            alignment: 256,
        })
    );
    assert_eq!(
        t2b(
            &t8,
            &all_view(),
            &l_bad_row,
            &dst_buffer(4096),
            &s8,
            &ctx_with(Features::UNRESTRICTED_BYTES_PER_ROW)
        ),
        Err(CopyCommandError::InvalidBytesPerRow)
    );

    // 7. "bytes_per_row must be specified" runs before buffer bounds.
    let t8x2 = d2_sized(TextureFormat::Rgba8Unorm, 8, 2);
    assert_eq!(
        t2b(
            &t8x2,
            &all_view(),
            &dense_layout(),
            &dst_buffer(1),
            &ext(8, 2, 1),
            &ctx()
        ),
        Err(CopyCommandError::UnspecifiedBytesPerRow)
    );
}

#[test]
fn texture_to_buffer_depth_downlevel_check_and_order() {
    let t = d2_sized(TextureFormat::Depth16Unorm, 8, 8);
    let l = layout(0, Some(256), None);
    let s = ext(8, 8, 1);

    // Valid depth copy: only the capability check gates it.
    assert_eq!(t2b(&t, &all_view(), &l, &dst_buffer(1808), &s, &ctx()), Ok(()));
    assert_eq!(
        t2b(&t, &all_view(), &l, &dst_buffer(1808), &s, &ctx_without_depth()),
        Err(CopyCommandError::MissingDepthTextureAndBufferCopies)
    );

    // Linear bounds run before the downlevel check.
    assert_eq!(
        t2b(&t, &all_view(), &l, &dst_buffer(1807), &s, &ctx_without_depth()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 1808,
            buffer_size: 1807,
            side: CopySide::Dst,
        })
    );

    // Upstream checks the depth-copy downlevel flag BEFORE the destination
    // buffer usage.
    let no_dst_usage = buffer(1808, BufferUsages::COPY_SRC);
    assert_eq!(
        t2b(&t, &all_view(), &l, &no_dst_usage, &s, &ctx_without_depth()),
        Err(CopyCommandError::MissingDepthTextureAndBufferCopies)
    );
    assert_eq!(
        t2b(&t, &all_view(), &l, &no_dst_usage, &s, &ctx()),
        Err(CopyCommandError::MissingBufferUsage {
            side: CopySide::Dst,
            actual: BufferUsages::COPY_SRC,
            expected: BufferUsages::COPY_DST,
        })
    );

    // Missing source texture usage is reported even earlier.
    let no_src = with_texture_usage(
        d2_sized(TextureFormat::Depth16Unorm, 8, 8),
        TextureUsages::COPY_DST,
    );
    assert_eq!(
        t2b(&no_src, &all_view(), &l, &no_dst_usage, &s, &ctx_without_depth()),
        Err(CopyCommandError::MissingTextureUsage {
            side: CopySide::Src,
            actual: TextureUsages::COPY_DST,
            expected: TextureUsages::COPY_SRC,
        })
    );

    // Color textures never consult the depth-copy flag. 8x8 RGBA8: 7 * 256 + 32
    // == 1824 bytes.
    let color = d2_sized(TextureFormat::Rgba8Unorm, 8, 8);
    assert_eq!(
        t2b(&color, &all_view(), &l, &dst_buffer(1824), &s, &ctx_without_depth()),
        Ok(())
    );
}

#[test]
fn texture_to_buffer_buffer_offset_alignment_and_bounds() {
    let t = d2(TextureFormat::Rgba8Unorm);
    let v = all_view();
    let s = ext(16, 16, 1);

    // Buffer offset aligned to the texel block size (4 for RGBA8).
    assert_eq!(
        t2b(&t, &v, &layout(2, Some(256), None), &dst_buffer(4096), &s, &ctx()),
        Err(CopyCommandError::UnalignedBufferOffset(2))
    );
    // offset 4 + 3904 bytes fits a 3908-byte buffer.
    assert_eq!(
        t2b(&t, &v, &layout(4, Some(256), None), &dst_buffer(3908), &s, &ctx()),
        Ok(())
    );
    assert_eq!(
        t2b(&t, &v, &layout(4, Some(256), None), &dst_buffer(3907), &s, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 4,
            size: 3904,
            buffer_size: 3907,
            side: CopySide::Dst,
        })
    );
    // Start overrun, strict `>`.
    assert_eq!(
        t2b(&t, &v, &layout(4100, Some(256), None), &dst_buffer(4096), &s, &ctx()),
        Err(CopyCommandError::BufferStartOffsetOverrun {
            start_offset: 4100,
            buffer_size: 4096,
            side: CopySide::Dst,
        })
    );
    // offset == size is not a start overrun; a non-zero copy ends past it.
    assert_eq!(
        t2b(&t, &v, &layout(4096, Some(256), None), &dst_buffer(4096), &s, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 4096,
            size: 3904,
            buffer_size: 4096,
            side: CopySide::Dst,
        })
    );
    // Alignment is checked before bounds, even with a zero-byte buffer.
    assert_eq!(
        t2b(&t, &v, &layout(2, Some(256), None), &dst_buffer(0), &s, &ctx()),
        Err(CopyCommandError::UnalignedBufferOffset(2))
    );

    // Rgba16Unorm has block size 8: offset 4 is misaligned, offset 8 works.
    // 8 pixels * 8 bytes == 64; 7 * 256 + 64 == 1856.
    let t16 = d2_sized(TextureFormat::Rgba16Unorm, 8, 8);
    let s8 = ext(8, 8, 1);
    assert_eq!(
        t2b(&t16, &all_view(), &layout(4, Some(256), None), &dst_buffer(4096), &s8, &ctx()),
        Err(CopyCommandError::UnalignedBufferOffset(4))
    );
    assert_eq!(
        t2b(&t16, &all_view(), &layout(8, Some(256), None), &dst_buffer(1864), &s8, &ctx()),
        Ok(())
    );

    // Depth/stencil formats always use the 4-byte offset alignment, even when
    // their block copy size is 2 (Depth16Unorm).
    let td = d2_sized(TextureFormat::Depth16Unorm, 8, 8);
    assert_eq!(
        t2b(&td, &all_view(), &layout(2, Some(256), None), &dst_buffer(4096), &s8, &ctx()),
        Err(CopyCommandError::UnalignedBufferOffset(2))
    );
    assert_eq!(
        t2b(&td, &all_view(), &layout(4, Some(256), None), &dst_buffer(1812), &s8, &ctx()),
        Ok(())
    );
    assert_eq!(
        t2b(&td, &all_view(), &layout(4, Some(256), None), &dst_buffer(1811), &s8, &ctx()),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 4,
            size: 1808,
            buffer_size: 1811,
            side: CopySide::Dst,
        })
    );

    // Near u64::MAX the bounds comparison is overflow-safe.
    let huge_offset = u64::MAX - 3; // divisible by 4
    assert_eq!(
        t2b(
            &t,
            &v,
            &layout(huge_offset, Some(256), None),
            &dst_buffer(u64::MAX),
            &s,
            &ctx()
        ),
        Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: huge_offset,
            size: 3904,
            buffer_size: u64::MAX,
            side: CopySide::Dst,
        })
    );
}

#[test]
fn texture_to_buffer_texture_bounds_and_block_alignment() {
    let t = d2(TextureFormat::Rgba8Unorm);
    let l = layout(0, Some(256), None);
    let s8 = ext(8, 8, 1);

    // X overrun is reported on side Src.
    assert_eq!(
        t2b(&t, &at(12, 0), &l, &dst_buffer(4096), &s8, &ctx()),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 12,
            end_offset: 20,
            texture_size: 16,
            dimension: TextureErrorDimension::X,
            side: CopySide::Src,
            plane: None,
        })
    );
    assert_eq!(
        t2b(&t, &at(0, 12), &l, &dst_buffer(4096), &s8, &ctx()),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 12,
            end_offset: 20,
            texture_size: 16,
            dimension: TextureErrorDimension::Y,
            side: CopySide::Src,
            plane: None,
        })
    );

    // Z (array layer) overrun on a 4-layer D2 texture.
    let t_layers = d2_layers(TextureFormat::Rgba8Unorm, 16, 16, 4);
    let l_layers = layout(0, Some(256), Some(16));
    assert_eq!(
        t2b(
            &t_layers,
            &view_in(0, 0, 0, 3, All),
            &l_layers,
            &dst_buffer(8000),
            &ext(16, 16, 2),
            &ctx()
        ),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 3,
            end_offset: 5,
            texture_size: 4,
            dimension: TextureErrorDimension::Z,
            side: CopySide::Src,
            plane: None,
        })
    );

    // Compressed BC1: 4x4 blocks, 8-byte block copy size; 8x8 copy needs
    // 1 * 256 + 16 == 272 bytes.
    let bc = d2(TextureFormat::Bc1RgbaUnorm);
    assert_eq!(
        t2b(&bc, &all_view(), &l, &dst_buffer(272), &s8, &ctx()),
        Ok(())
    );
    assert_eq!(
        t2b(&bc, &at(2, 0), &l, &dst_buffer(272), &s8, &ctx()),
        Err(CopyCommandError::UnalignedCopyOriginX)
    );
    assert_eq!(
        t2b(&bc, &at(0, 2), &l, &dst_buffer(272), &s8, &ctx()),
        Err(CopyCommandError::UnalignedCopyOriginY)
    );
    assert_eq!(
        t2b(&bc, &all_view(), &l, &dst_buffer(272), &ext(6, 8, 1), &ctx()),
        Err(CopyCommandError::UnalignedCopyWidth)
    );
    assert_eq!(
        t2b(&bc, &all_view(), &l, &dst_buffer(272), &ext(8, 6, 1), &ctx()),
        Err(CopyCommandError::UnalignedCopyHeight)
    );
    assert_eq!(
        t2b(
            &bc,
            &all_view(),
            &layout(0, Some(16), None),
            &dst_buffer(32),
            &s8,
            &ctx_with(Features::UNRESTRICTED_BYTES_PER_ROW)
        ),
        Ok(())
    );

    // D1: one row, height and depth extents are both 1.
    let t1 = d1(TextureFormat::Rgba8Unorm, 8);
    assert_eq!(
        t2b(&t1, &all_view(), &dense_layout(), &dst_buffer(32), &ext(8, 1, 1), &ctx()),
        Ok(())
    );
    assert_eq!(
        t2b(&t1, &all_view(), &dense_layout(), &dst_buffer(32), &ext(8, 2, 1), &ctx()),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 0,
            end_offset: 2,
            texture_size: 1,
            dimension: TextureErrorDimension::Y,
            side: CopySide::Src,
            plane: None,
        })
    );
    assert_eq!(
        t2b(&t1, &all_view(), &dense_layout(), &dst_buffer(32), &ext(8, 1, 2), &ctx()),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 0,
            end_offset: 2,
            texture_size: 1,
            dimension: TextureErrorDimension::Z,
            side: CopySide::Src,
            plane: None,
        })
    );

    // D2 array layers 1..3 of 4.
    assert_eq!(
        t2b(
            &t_layers,
            &view_in(0, 0, 0, 1, All),
            &l_layers,
            &dst_buffer(8000),
            &ext(16, 16, 2),
            &ctx()
        ),
        Ok(())
    );

    // D3: origin.z is a depth slice.
    let t3 = d3(TextureFormat::Rgba8Unorm, 16, 16, 4);
    assert_eq!(
        t2b(
            &t3,
            &view_in(0, 0, 0, 1, All),
            &l_layers,
            &dst_buffer(8000),
            &ext(16, 16, 2),
            &ctx()
        ),
        Ok(())
    );
    assert_eq!(
        t2b(
            &t3,
            &view_in(0, 0, 0, 3, All),
            &l_layers,
            &dst_buffer(8000),
            &ext(16, 16, 2),
            &ctx()
        ),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 3,
            end_offset: 5,
            texture_size: 4,
            dimension: TextureErrorDimension::Z,
            side: CopySide::Src,
            plane: None,
        })
    );

    // A depth/stencil copy must cover the full X/Y extent.
    let td = d2_sized(TextureFormat::Depth16Unorm, 16, 16);
    assert_eq!(
        t2b(&td, &all_view(), &l, &dst_buffer(4096), &s8, &ctx()),
        Err(CopyCommandError::UnsupportedPartialTransfer {
            format: TextureFormat::Depth16Unorm,
            sample_count: 1,
            start_offset: 0,
            end_offset: 8,
            texture_size: 16,
            dimension: TextureErrorDimension::X,
            side: CopySide::Src,
        })
    );
}

#[test]
fn texture_to_buffer_depth_stencil_format_restrictions() {
    let s = ext(8, 8, 1);
    let v = all_view();
    let l = layout(0, Some(256), None);

    // Depth24Plus cannot be a texture-to-buffer source.
    let t = d2_sized(TextureFormat::Depth24Plus, 8, 8);
    assert_eq!(
        t2b(&t, &v, &l, &dst_buffer(4096), &s, &ctx()),
        Err(CopyCommandError::CopyFromForbiddenTextureFormat(
            TextureFormat::Depth24Plus
        ))
    );
    // Even with a misaligned row stride, the source format check runs first.
    assert_eq!(
        t2b(&t, &v, &layout(0, Some(1), None), &dst_buffer(4096), &s, &ctx()),
        Err(CopyCommandError::CopyFromForbiddenTextureFormat(
            TextureFormat::Depth24Plus
        ))
    );

    // Depth24PlusStencil8: DepthOnly is forbidden as a source aspect
    // (upstream's `validate_texture_copy_src_format` only lists the
    // Depth24PlusStencil8 DepthOnly pair).
    let ds24 = d2_sized(TextureFormat::Depth24PlusStencil8, 8, 8);
    assert_eq!(
        t2b(&ds24, &view_in(0, 0, 0, 0, DepthOnly), &l, &dst_buffer(4096), &s, &ctx()),
        Err(CopyCommandError::CopyFromForbiddenTextureFormatAspect {
            format: TextureFormat::Depth24PlusStencil8,
            aspect: DepthOnly,
        })
    );

    // For both combined formats, `All` selects two aspects -> CopyAspectNotOne,
    // while StencilOnly is permitted: 8 bytes per row, 7 * 256 + 8 == 1800.
    for format in [
        TextureFormat::Depth24PlusStencil8,
        TextureFormat::Depth32FloatStencil8,
    ] {
        let t = d2_sized(format, 8, 8);
        assert_eq!(
            t2b(&t, &v, &l, &dst_buffer(4096), &s, &ctx()),
            Err(CopyCommandError::CopyAspectNotOne)
        );
        assert_eq!(
            t2b(
                &t,
                &view_in(0, 0, 0, 0, StencilOnly),
                &l,
                &dst_buffer(1800),
                &s,
                &ctx()
            ),
            Ok(())
        );
    }

    // Depth32FloatStencil8 DepthOnly is allowed as a *source* (unlike in the
    // buffer-to-texture destination direction): block copy size 4 -> 32 bytes
    // per row, 7 * 256 + 32 == 1824.
    assert_eq!(
        t2b(
            &d2_sized(TextureFormat::Depth32FloatStencil8, 8, 8),
            &view_in(0, 0, 0, 0, DepthOnly),
            &l,
            &dst_buffer(1824),
            &s,
            &ctx()
        ),
        Ok(())
    );

    // Depth32Float is allowed as a source (only Depth24Plus is forbidden):
    // 1824 bytes.
    assert_eq!(
        t2b(
            &d2_sized(TextureFormat::Depth32Float, 8, 8),
            &v,
            &l,
            &dst_buffer(1824),
            &s,
            &ctx()
        ),
        Ok(())
    );

    // Depth16Unorm accepts All and DepthOnly: 7 * 256 + 16 == 1808 bytes.
    let t16 = d2_sized(TextureFormat::Depth16Unorm, 8, 8);
    assert_eq!(t2b(&t16, &v, &l, &dst_buffer(1808), &s, &ctx()), Ok(()));
    assert_eq!(
        t2b(&t16, &view_in(0, 0, 0, 0, DepthOnly), &l, &dst_buffer(1808), &s, &ctx()),
        Ok(())
    );

    // Stencil8 accepts All and StencilOnly: 1800 bytes.
    let ts = d2_sized(TextureFormat::Stencil8, 8, 8);
    assert_eq!(t2b(&ts, &v, &l, &dst_buffer(1800), &s, &ctx()), Ok(()));
    assert_eq!(
        t2b(&ts, &view_in(0, 0, 0, 0, StencilOnly), &l, &dst_buffer(1800), &s, &ctx()),
        Ok(())
    );
}

#[test]
fn texture_to_buffer_sample_count_rules_and_order() {
    let s = ext(16, 16, 1);
    let v = all_view();

    let mut i = 0;
    let counts = [2u32, 4];
    while i < counts.len() {
        let t = with_samples(d2(TextureFormat::Rgba8Unorm), counts[i]);
        assert_eq!(
            t2b(&t, &v, &layout(0, Some(256), None), &dst_buffer(4096), &s, &ctx()),
            Err(CopyCommandError::InvalidSampleCount {
                sample_count: counts[i],
            })
        );
        i += 1;
    }

    // The sample-count check runs before bytes_per_row alignment.
    let ms = with_samples(d2(TextureFormat::Rgba8Unorm), 4);
    assert_eq!(
        t2b(&ms, &v, &layout(0, Some(1), None), &dst_buffer(4096), &s, &ctx()),
        Err(CopyCommandError::InvalidSampleCount { sample_count: 4 })
    );

    // A partial multisampled copy is rejected by copy-range validation first.
    assert_eq!(
        t2b(
            &ms,
            &v,
            &layout(0, Some(256), None),
            &dst_buffer(4096),
            &ext(8, 8, 1),
            &ctx()
        ),
        Err(CopyCommandError::UnsupportedPartialTransfer {
            format: TextureFormat::Rgba8Unorm,
            sample_count: 4,
            start_offset: 0,
            end_offset: 8,
            texture_size: 16,
            dimension: TextureErrorDimension::X,
            side: CopySide::Src,
        })
    );
}

#[test]
fn texture_to_buffer_zero_copy_still_validates() {
    let t = d2(TextureFormat::Rgba8Unorm);
    let v = all_view();
    let zero = ext(0, 0, 1);

    // Valid zero-sized copy with a zero-byte destination buffer.
    assert_eq!(
        t2b(&t, &v, &dense_layout(), &dst_buffer(0), &zero, &ctx()),
        Ok(())
    );

    // Missing destination usage is still an error.
    let buf_wrong = buffer(0, BufferUsages::COPY_SRC);
    assert_eq!(
        t2b(&t, &v, &dense_layout(), &buf_wrong, &zero, &ctx()),
        Err(CopyCommandError::MissingBufferUsage {
            side: CopySide::Dst,
            actual: BufferUsages::COPY_SRC,
            expected: BufferUsages::COPY_DST,
        })
    );

    // Missing source texture usage is reported first.
    let tex_wrong = with_texture_usage(d2(TextureFormat::Rgba8Unorm), TextureUsages::COPY_DST);
    assert_eq!(
        t2b(&tex_wrong, &v, &dense_layout(), &dst_buffer(0), &zero, &ctx()),
        Err(CopyCommandError::MissingTextureUsage {
            side: CopySide::Src,
            actual: TextureUsages::COPY_DST,
            expected: TextureUsages::COPY_SRC,
        })
    );

    // A forced bytes_per_row is still alignment-checked.
    assert_eq!(
        t2b(&t, &v, &layout(0, Some(1), None), &dst_buffer(0), &zero, &ctx()),
        Err(CopyCommandError::UnalignedBytesPerRow {
            bytes_per_row: 1,
            alignment: 256,
        })
    );

    // Zero depth with a non-zero width/height still needs bytes_per_row.
    assert_eq!(
        t2b(&t, &v, &dense_layout(), &dst_buffer(0), &ext(16, 16, 0), &ctx()),
        Err(CopyCommandError::UnspecifiedBytesPerRow)
    );
    assert_eq!(
        t2b(
            &t,
            &v,
            &layout(0, Some(256), None),
            &dst_buffer(0),
            &ext(16, 16, 0),
            &ctx()
        ),
        Ok(())
    );

    // An out-of-range origin is still a range error.
    assert_eq!(
        t2b(&t, &at(20, 0), &dense_layout(), &dst_buffer(0), &zero, &ctx()),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 20,
            end_offset: 20,
            texture_size: 16,
            dimension: TextureErrorDimension::X,
            side: CopySide::Src,
            plane: None,
        })
    );
}

#[test]
fn texture_to_buffer_size_overflow_is_reported() {
    // Same overflow geometry as the buffer-to-texture test: the image stride
    // fits a u64 but `(layers - 1) * stride + image_bytes` does not.
    let t = d2_layers(TextureFormat::Rgba8Unorm, 64, 1, 200_000_000);
    let s = ext(64, 1, 200_000_000);
    let l = layout(0, Some(256), Some(u32::MAX));

    assert_eq!(
        t2b(&t, &all_view(), &l, &dst_buffer(0), &s, &ctx()),
        Err(CopyCommandError::SizeOverflow)
    );
    assert_eq!(
        t2b(&t, &all_view(), &l, &dst_buffer(u64::MAX), &s, &ctx()),
        Err(CopyCommandError::SizeOverflow)
    );
}

// ---------------------------------------------------------------------------
// copy_texture_to_texture
// ---------------------------------------------------------------------------

fn t2t_size() -> Extent3d {
    ext(16, 16, 1)
}

#[test]
fn texture_to_texture_accepts_valid_copy_and_srgb_siblings() {
    let s = t2t_size();
    let v = all_view();

    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &v, &d2(TextureFormat::Rgba8Unorm), &v, &s, false),
        Ok(())
    );
    // Formats may differ only in their sRGB suffix.
    assert_eq!(
        t2t(
            &d2(TextureFormat::Rgba8Unorm),
            &v,
            &d2(TextureFormat::Rgba8UnormSrgb),
            &v,
            &s,
            false
        ),
        Ok(())
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::Rgba8UnormSrgb),
            &v,
            &d2(TextureFormat::Rgba8Unorm),
            &v,
            &s,
            false
        ),
        Ok(())
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::Bgra8Unorm),
            &v,
            &d2(TextureFormat::Bgra8UnormSrgb),
            &v,
            &s,
            false
        ),
        Ok(())
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::Bgra8UnormSrgb),
            &v,
            &d2(TextureFormat::Bgra8Unorm),
            &v,
            &s,
            false
        ),
        Ok(())
    );
    // A subset copy is fine while it fits both textures.
    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &v, &d2(TextureFormat::Rgba8Unorm), &v, &ext(8, 8, 1), false),
        Ok(())
    );
    // sRGB siblings are also copy-compatible for compressed formats.
    assert_eq!(
        t2t(
            &d2(TextureFormat::Bc1RgbaUnorm),
            &v,
            &d2(TextureFormat::Bc1RgbaUnormSrgb),
            &v,
            &ext(8, 8, 1),
            false
        ),
        Ok(())
    );
}

#[test]
fn texture_to_texture_format_mismatch_payloads() {
    let s = t2t_size();
    let v = all_view();

    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &v, &d2(TextureFormat::Bgra8Unorm), &v, &s, false),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::Rgba8Unorm,
            src_multi_planar: None,
            dst_format: TextureFormat::Bgra8Unorm,
            dst_multi_planar: None,
        })
    );
    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &v, &d2(TextureFormat::Rgba16Unorm), &v, &s, false),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::Rgba8Unorm,
            src_multi_planar: None,
            dst_format: TextureFormat::Rgba16Unorm,
            dst_multi_planar: None,
        })
    );
    assert_eq!(
        t2t(&d2(TextureFormat::R8Unorm), &v, &d2(TextureFormat::R8Snorm), &v, &s, false),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::R8Unorm,
            src_multi_planar: None,
            dst_format: TextureFormat::R8Snorm,
            dst_multi_planar: None,
        })
    );
    // Depth formats are copy-compatible only with the same format; sRGB
    // removal never applies to them.
    assert_eq!(
        t2t(&d2(TextureFormat::Depth24Plus), &v, &d2(TextureFormat::Depth32Float), &v, &s, false),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::Depth24Plus,
            src_multi_planar: None,
            dst_format: TextureFormat::Depth32Float,
            dst_multi_planar: None,
        })
    );
}

#[test]
fn texture_to_texture_format_check_precedes_overlap_and_aspect_checks() {
    let s = t2t_size();
    let v = all_view();

    // Overlapping same-texture copy, but incompatible formats: the format
    // error is reported first.
    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &v, &d2(TextureFormat::Rgba8Snorm), &v, &s, true),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::Rgba8Unorm,
            src_multi_planar: None,
            dst_format: TextureFormat::Rgba8Snorm,
            dst_multi_planar: None,
        })
    );

    // A different combined depth/stencil format is a format mismatch, reported
    // before the same-texture overlap check.
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth24PlusStencil8),
            &v,
            &d2(TextureFormat::Depth32FloatStencil8),
            &v,
            &s,
            true
        ),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::Depth24PlusStencil8,
            src_multi_planar: None,
            dst_format: TextureFormat::Depth32FloatStencil8,
            dst_multi_planar: None,
        })
    );

    // Non-plane aspects (including All, DepthOnly and StencilOnly) compare the
    // full format modulo sRGB, so All vs DepthOnly on the same combined format
    // is copy-compatible. The same-texture overlap check then runs before
    // aspect completeness and reports the overlapping subresources.
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth24PlusStencil8),
            &v,
            &d2(TextureFormat::Depth24PlusStencil8),
            &view_in(0, 0, 0, 0, DepthOnly),
            &s,
            true
        ),
        Err(CopyCommandError::InvalidCopyWithinSameTexture {
            src_aspects: All,
            dst_aspects: DepthOnly,
            src_origin_z: 0,
            dst_origin_z: 0,
            array_layer_count: 1,
        })
    );

    // DepthOnly vs StencilOnly on a combined format are copy-compatible and
    // select disjoint aspects, so the overlap check passes; the source then
    // fails aspect completeness (before the destination is checked).
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth24PlusStencil8),
            &view_in(0, 0, 0, 0, DepthOnly),
            &d2(TextureFormat::Depth24PlusStencil8),
            &view_in(0, 0, 0, 0, StencilOnly),
            &s,
            true
        ),
        Err(CopyCommandError::CopySrcMissingAspects)
    );
}

#[test]
fn texture_to_texture_multi_planar_plane_formats() {
    let v = all_view();
    let p0 = view_in(0, 0, 0, 0, Plane0);
    let p1 = view_in(0, 0, 0, 0, Plane1);
    let s16 = ext(16, 16, 1);
    let s8 = ext(8, 8, 1);

    // Whole-format copies.
    assert_eq!(
        t2t(&d2(TextureFormat::NV12), &v, &d2(TextureFormat::NV12), &v, &s16, false),
        Ok(())
    );
    assert_eq!(
        t2t(&d2(TextureFormat::P010), &v, &d2(TextureFormat::P010), &v, &s16, false),
        Ok(())
    );

    // A plane copies to/from the matching single-plane format.
    assert_eq!(
        t2t(
            &d2(TextureFormat::NV12),
            &p0,
            &d2_sized(TextureFormat::R8Unorm, 16, 16),
            &v,
            &s16,
            false
        ),
        Ok(())
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::NV12),
            &p1,
            &d2_sized(TextureFormat::Rg8Unorm, 8, 8),
            &v,
            &s8,
            false
        ),
        Ok(())
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::P010),
            &p0,
            &d2_sized(TextureFormat::R16Unorm, 16, 16),
            &v,
            &s16,
            false
        ),
        Ok(())
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::P010),
            &p1,
            &d2_sized(TextureFormat::Rg16Unorm, 8, 8),
            &v,
            &s8,
            false
        ),
        Ok(())
    );
    // Same-plane copies within a multi-planar format.
    assert_eq!(
        t2t(&d2(TextureFormat::NV12), &p0, &d2(TextureFormat::NV12), &p0, &s16, false),
        Ok(())
    );
    assert_eq!(
        t2t(&d2(TextureFormat::NV12), &p1, &d2(TextureFormat::NV12), &p1, &s8, false),
        Ok(())
    );

    // Mismatches report the plane format and annotate the multi-planar format.
    assert_eq!(
        t2t(
            &d2(TextureFormat::NV12),
            &p0,
            &d2_sized(TextureFormat::R8Snorm, 16, 16),
            &v,
            &s16,
            false
        ),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::R8Unorm,
            src_multi_planar: Some((TextureFormat::NV12, 0)),
            dst_format: TextureFormat::R8Snorm,
            dst_multi_planar: None,
        })
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::NV12),
            &p1,
            &d2_sized(TextureFormat::R8Unorm, 8, 8),
            &v,
            &s8,
            false
        ),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::Rg8Unorm,
            src_multi_planar: Some((TextureFormat::NV12, 1)),
            dst_format: TextureFormat::R8Unorm,
            dst_multi_planar: None,
        })
    );
    // An all-plane copy does not have a plane format: it compares as NV12.
    assert_eq!(
        t2t(
            &d2(TextureFormat::NV12),
            &v,
            &d2_sized(TextureFormat::R8Unorm, 16, 16),
            &v,
            &s16,
            false
        ),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::NV12,
            src_multi_planar: None,
            dst_format: TextureFormat::R8Unorm,
            dst_multi_planar: None,
        })
    );
    // Plane 0 vs plane 1: R8Unorm vs Rg8Unorm.
    assert_eq!(
        t2t(&d2(TextureFormat::NV12), &p0, &d2(TextureFormat::NV12), &p1, &s8, false),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::R8Unorm,
            src_multi_planar: Some((TextureFormat::NV12, 0)),
            dst_format: TextureFormat::Rg8Unorm,
            dst_multi_planar: Some((TextureFormat::NV12, 1)),
        })
    );
    // NV12 vs P010.
    assert_eq!(
        t2t(&d2(TextureFormat::NV12), &v, &d2(TextureFormat::P010), &v, &s16, false),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::NV12,
            src_multi_planar: None,
            dst_format: TextureFormat::P010,
            dst_multi_planar: None,
        })
    );
    // All planes vs a single plane: NV12 vs R8Unorm.
    assert_eq!(
        t2t(&d2(TextureFormat::NV12), &v, &d2(TextureFormat::NV12), &p0, &s16, false),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::NV12,
            src_multi_planar: None,
            dst_format: TextureFormat::R8Unorm,
            dst_multi_planar: Some((TextureFormat::NV12, 0)),
        })
    );

    // An invalid plane aspect is rejected by copy-range validation first.
    assert_eq!(
        t2t(
            &d2(TextureFormat::NV12),
            &view_in(0, 0, 0, 0, Plane2),
            &d2(TextureFormat::Rgba8Unorm),
            &v,
            &s16,
            false
        ),
        Err(CopyCommandError::InvalidTextureAspect {
            format: TextureFormat::NV12,
            aspect: Plane2,
        })
    );

    // All-plane copies are aligned to the 2x2 subsampling requirement.
    assert_eq!(
        t2t(&d2(TextureFormat::NV12), &at(1, 0), &d2(TextureFormat::NV12), &v, &s8, false),
        Err(CopyCommandError::UnalignedCopyOriginX)
    );
    assert_eq!(
        t2t(&d2(TextureFormat::NV12), &v, &d2(TextureFormat::NV12), &v, &ext(15, 16, 1), false),
        Err(CopyCommandError::UnalignedCopyWidth)
    );
    // Explicit plane copies use the ordinary block dimensions (1x1 for
    // NV12), so an odd-sized luma/chroma plane copy is allowed.
    let s_odd = ext(7, 8, 1);
    assert_eq!(
        t2t(
            &d2(TextureFormat::NV12),
            &p1,
            &d2_sized(TextureFormat::Rg8Unorm, 8, 8),
            &v,
            &s_odd,
            false
        ),
        Ok(())
    );
}

#[test]
fn texture_to_texture_depth_stencil_aspects() {
    let s = t2t_size();
    let v = all_view();
    let depth_only = view_in(0, 0, 0, 0, DepthOnly);
    let stencil_only = view_in(0, 0, 0, 0, StencilOnly);

    // Complete aspect selections pass.
    assert_eq!(
        t2t(&d2(TextureFormat::Depth24Plus), &v, &d2(TextureFormat::Depth24Plus), &v, &s, false),
        Ok(())
    );
    assert_eq!(
        t2t(&d2(TextureFormat::Depth32Float), &v, &d2(TextureFormat::Depth32Float), &v, &s, false),
        Ok(())
    );
    assert_eq!(
        t2t(&d2(TextureFormat::Depth16Unorm), &v, &d2(TextureFormat::Depth16Unorm), &v, &s, false),
        Ok(())
    );
    assert_eq!(
        t2t(&d2(TextureFormat::Depth16Unorm), &v, &d2(TextureFormat::Depth16Unorm), &depth_only, &s, false),
        Ok(())
    );
    assert_eq!(
        t2t(&d2(TextureFormat::Depth16Unorm), &depth_only, &d2(TextureFormat::Depth16Unorm), &v, &s, false),
        Ok(())
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth16Unorm),
            &depth_only,
            &d2(TextureFormat::Depth16Unorm),
            &depth_only,
            &s,
            false
        ),
        Ok(())
    );
    assert_eq!(
        t2t(&d2(TextureFormat::Stencil8), &v, &d2(TextureFormat::Stencil8), &v, &s, false),
        Ok(())
    );
    assert_eq!(
        t2t(&d2(TextureFormat::Stencil8), &v, &d2(TextureFormat::Stencil8), &stencil_only, &s, false),
        Ok(())
    );
    assert_eq!(
        t2t(&d2(TextureFormat::Stencil8), &stencil_only, &d2(TextureFormat::Stencil8), &v, &s, false),
        Ok(())
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth24PlusStencil8),
            &v,
            &d2(TextureFormat::Depth24PlusStencil8),
            &v,
            &s,
            false
        ),
        Ok(())
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth32FloatStencil8),
            &v,
            &d2(TextureFormat::Depth32FloatStencil8),
            &v,
            &s,
            false
        ),
        Ok(())
    );

    // A combined depth/stencil format selects two aspects, so `All` is the
    // only complete selection. Any single-component aspect fails aspect
    // completeness: the source is checked first, then the destination.
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth24PlusStencil8),
            &depth_only,
            &d2(TextureFormat::Depth24PlusStencil8),
            &depth_only,
            &s,
            false
        ),
        Err(CopyCommandError::CopySrcMissingAspects)
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth24PlusStencil8),
            &depth_only,
            &d2(TextureFormat::Depth24PlusStencil8),
            &v,
            &s,
            false
        ),
        Err(CopyCommandError::CopySrcMissingAspects)
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth24PlusStencil8),
            &stencil_only,
            &d2(TextureFormat::Depth24PlusStencil8),
            &v,
            &s,
            false
        ),
        Err(CopyCommandError::CopySrcMissingAspects)
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth24PlusStencil8),
            &v,
            &d2(TextureFormat::Depth24PlusStencil8),
            &depth_only,
            &s,
            false
        ),
        Err(CopyCommandError::CopyDstMissingAspects)
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth24PlusStencil8),
            &v,
            &d2(TextureFormat::Depth24PlusStencil8),
            &stencil_only,
            &s,
            false
        ),
        Err(CopyCommandError::CopyDstMissingAspects)
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth32FloatStencil8),
            &v,
            &d2(TextureFormat::Depth32FloatStencil8),
            &depth_only,
            &s,
            false
        ),
        Err(CopyCommandError::CopyDstMissingAspects)
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth32FloatStencil8),
            &v,
            &d2(TextureFormat::Depth32FloatStencil8),
            &stencil_only,
            &s,
            false
        ),
        Err(CopyCommandError::CopyDstMissingAspects)
    );

    // Non-plane aspects compare the full format modulo sRGB, so a single-aspect
    // depth format and its combined depth/stencil format are NOT
    // copy-compatible: that is a format error, not an aspect-completeness
    // error. (The CopyDstMissingAspects case above needs the same combined
    // format on both sides with a complete source selection.)
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth24Plus),
            &v,
            &d2(TextureFormat::Depth24PlusStencil8),
            &depth_only,
            &s,
            false
        ),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::Depth24Plus,
            src_multi_planar: None,
            dst_format: TextureFormat::Depth24PlusStencil8,
            dst_multi_planar: None,
        })
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth32Float),
            &v,
            &d2(TextureFormat::Depth32FloatStencil8),
            &depth_only,
            &s,
            false
        ),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::Depth32Float,
            src_multi_planar: None,
            dst_format: TextureFormat::Depth32FloatStencil8,
            dst_multi_planar: None,
        })
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth32FloatStencil8),
            &depth_only,
            &d2(TextureFormat::Depth32Float),
            &v,
            &s,
            false
        ),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::Depth32FloatStencil8,
            src_multi_planar: None,
            dst_format: TextureFormat::Depth32Float,
            dst_multi_planar: None,
        })
    );
    assert_eq!(
        t2t(
            &d2(TextureFormat::Depth24PlusStencil8),
            &stencil_only,
            &d2(TextureFormat::Depth32FloatStencil8),
            &stencil_only,
            &s,
            false
        ),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::Depth24PlusStencil8,
            src_multi_planar: None,
            dst_format: TextureFormat::Depth32FloatStencil8,
            dst_multi_planar: None,
        })
    );

    // Invalid aspects are rejected by copy-range validation.
    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &stencil_only, &d2(TextureFormat::Rgba8Unorm), &v, &s, false),
        Err(CopyCommandError::InvalidTextureAspect {
            format: TextureFormat::Rgba8Unorm,
            aspect: StencilOnly,
        })
    );
    assert_eq!(
        t2t(&d2(TextureFormat::Depth24Plus), &stencil_only, &d2(TextureFormat::Depth24Plus), &v, &s, false),
        Err(CopyCommandError::InvalidTextureAspect {
            format: TextureFormat::Depth24Plus,
            aspect: StencilOnly,
        })
    );
    assert_eq!(
        t2t(&d2(TextureFormat::Stencil8), &depth_only, &d2(TextureFormat::Stencil8), &v, &s, false),
        Err(CopyCommandError::InvalidTextureAspect {
            format: TextureFormat::Stencil8,
            aspect: DepthOnly,
        })
    );

    // Depth/stencil copies require a full-extent X/Y copy. The source range is
    // validated first.
    assert_eq!(
        t2t(&d2(TextureFormat::Depth16Unorm), &v, &d2(TextureFormat::Depth16Unorm), &v, &ext(8, 8, 1), false),
        Err(CopyCommandError::UnsupportedPartialTransfer {
            format: TextureFormat::Depth16Unorm,
            sample_count: 1,
            start_offset: 0,
            end_offset: 8,
            texture_size: 16,
            dimension: TextureErrorDimension::X,
            side: CopySide::Src,
        })
    );
    // A valid color source still fails on the partial depth destination range
    // before format compatibility is considered.
    assert_eq!(
        t2t(
            &d2(TextureFormat::Rgba8Unorm),
            &v,
            &d2(TextureFormat::Depth16Unorm),
            &v,
            &ext(8, 8, 1),
            false
        ),
        Err(CopyCommandError::UnsupportedPartialTransfer {
            format: TextureFormat::Depth16Unorm,
            sample_count: 1,
            start_offset: 0,
            end_offset: 8,
            texture_size: 16,
            dimension: TextureErrorDimension::X,
            side: CopySide::Dst,
        })
    );
}

#[test]
fn texture_to_texture_sample_counts() {
    let s = t2t_size();
    let v = all_view();
    let ms4 = with_samples(d2(TextureFormat::Rgba8Unorm), 4);
    let ms2 = with_samples(d2(TextureFormat::Rgba8Unorm), 2);

    // Multisampled-to-multisampled is allowed when the sample counts match and
    // the copy covers the full extent.
    assert_eq!(t2t(&ms4, &v, &ms4, &v, &s, false), Ok(()));
    assert_eq!(t2t(&ms2, &v, &ms2, &v, &s, false), Ok(()));
    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &v, &ms2, &v, &s, false),
        Err(CopyCommandError::SampleCountNotEqual {
            src_sample_count: 1,
            dst_sample_count: 2,
        })
    );
    assert_eq!(
        t2t(&ms2, &v, &d2(TextureFormat::Rgba8Unorm), &v, &s, false),
        Err(CopyCommandError::SampleCountNotEqual {
            src_sample_count: 2,
            dst_sample_count: 1,
        })
    );

    // The destination range is validated before the sample-count comparison:
    // a partial multisampled destination is a range error.
    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &v, &ms4, &v, &ext(8, 8, 1), false),
        Err(CopyCommandError::UnsupportedPartialTransfer {
            format: TextureFormat::Rgba8Unorm,
            sample_count: 4,
            start_offset: 0,
            end_offset: 8,
            texture_size: 16,
            dimension: TextureErrorDimension::X,
            side: CopySide::Dst,
        })
    );

    // Sample counts are compared before the texture usage checks.
    let src_wrong = with_texture_usage(d2(TextureFormat::Rgba8Unorm), TextureUsages::COPY_DST);
    assert_eq!(
        t2t(&src_wrong, &v, &ms2, &v, &s, false),
        Err(CopyCommandError::SampleCountNotEqual {
            src_sample_count: 1,
            dst_sample_count: 2,
        })
    );

    // Aspect completeness is checked before sample counts.
    let ds_src = with_samples(d2(TextureFormat::Depth24PlusStencil8), 1);
    let ds_dst = with_samples(d2(TextureFormat::Depth24PlusStencil8), 2);
    assert_eq!(
        t2t(&ds_src, &view_in(0, 0, 0, 0, DepthOnly), &ds_dst, &view_in(0, 0, 0, 0, DepthOnly), &s, false),
        Err(CopyCommandError::CopySrcMissingAspects)
    );
    // CopyDstMissingAspects also precedes SampleCountNotEqual: the source
    // selects all aspects, the combined-format destination only DepthOnly.
    let ds_src_all = with_samples(d2(TextureFormat::Depth24PlusStencil8), 1);
    assert_eq!(
        t2t(
            &ds_src_all,
            &v,
            &ds_dst,
            &view_in(0, 0, 0, 0, DepthOnly),
            &s,
            false
        ),
        Err(CopyCommandError::CopyDstMissingAspects)
    );
}

#[test]
fn texture_to_texture_same_texture_layer_overlap() {
    let t = d2_layers(TextureFormat::Rgba8Unorm, 16, 16, 6);
    let s = ext(16, 16, 2);
    let z0 = view_in(0, 0, 0, 0, All);
    let z1 = view_in(0, 0, 0, 1, All);
    let z2 = view_in(0, 0, 0, 2, All);
    let z3 = view_in(0, 0, 0, 3, All);
    let z5 = view_in(0, 0, 0, 5, All);

    // Overlapping layer ranges with the same mip and aspect are rejected.
    assert_eq!(
        t2t(&t, &z0, &t, &z0, &s, true),
        Err(CopyCommandError::InvalidCopyWithinSameTexture {
            src_aspects: All,
            dst_aspects: All,
            src_origin_z: 0,
            dst_origin_z: 0,
            array_layer_count: 2,
        })
    );
    assert_eq!(
        t2t(&t, &z1, &t, &z2, &s, true),
        Err(CopyCommandError::InvalidCopyWithinSameTexture {
            src_aspects: All,
            dst_aspects: All,
            src_origin_z: 1,
            dst_origin_z: 2,
            array_layer_count: 2,
        })
    );
    assert_eq!(
        t2t(&t, &z2, &t, &z1, &s, true),
        Err(CopyCommandError::InvalidCopyWithinSameTexture {
            src_aspects: All,
            dst_aspects: All,
            src_origin_z: 2,
            dst_origin_z: 1,
            array_layer_count: 2,
        })
    );

    // Disjoint layer ranges are accepted.
    assert_eq!(t2t(&t, &z0, &t, &z2, &s, true), Ok(()));
    assert_eq!(t2t(&t, &z1, &t, &z3, &s, true), Ok(()));

    // Adjacent single-layer copies are accepted; the same layer is not.
    let s1 = ext(16, 16, 1);
    assert_eq!(t2t(&t, &z0, &t, &z1, &s1, true), Ok(()));
    assert_eq!(
        t2t(&t, &z1, &t, &z1, &s1, true),
        Err(CopyCommandError::InvalidCopyWithinSameTexture {
            src_aspects: All,
            dst_aspects: All,
            src_origin_z: 1,
            dst_origin_z: 1,
            array_layer_count: 1,
        })
    );

    // Overlap is per subresource, not per texel: disjoint x/y regions on the
    // same layer still overlap.
    let t_plain = d2(TextureFormat::Rgba8Unorm);
    let left = view_in(0, 0, 0, 0, All);
    let right = view_in(0, 8, 8, 0, All);
    assert_eq!(
        t2t(&t_plain, &left, &t_plain, &right, &ext(8, 8, 1), true),
        Err(CopyCommandError::InvalidCopyWithinSameTexture {
            src_aspects: All,
            dst_aspects: All,
            src_origin_z: 0,
            dst_origin_z: 0,
            array_layer_count: 1,
        })
    );

    // Two distinct textures with the same descriptors do not overlap.
    assert_eq!(t2t(&t, &z0, &t, &z0, &s, false), Ok(()));

    // The destination range is validated before the overlap check: layer 5
    // plus two layers overruns a six-layer texture.
    assert_eq!(
        t2t(&t, &z0, &t, &z5, &s, true),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 5,
            end_offset: 7,
            texture_size: 6,
            dimension: TextureErrorDimension::Z,
            side: CopySide::Dst,
            plane: None,
        })
    );
}

#[test]
fn texture_to_texture_same_texture_mips_d1_d3() {
    let v = all_view();

    // Different mip levels within one texture do not overlap.
    let t_mips = with_mips(d2(TextureFormat::Rgba8Unorm), 2);
    let mip0 = view_in(0, 0, 0, 0, All);
    let mip1 = view_in(1, 0, 0, 0, All);
    let s8 = ext(8, 8, 1);
    assert_eq!(t2t(&t_mips, &mip0, &t_mips, &mip1, &s8, true), Ok(()));
    assert_eq!(
        t2t(&t_mips, &mip1, &t_mips, &mip1, &s8, true),
        Err(CopyCommandError::InvalidCopyWithinSameTexture {
            src_aspects: All,
            dst_aspects: All,
            src_origin_z: 0,
            dst_origin_z: 0,
            array_layer_count: 1,
        })
    );
    // D1: origin.z is always 0, so the same texture overlaps.
    let t1 = d1(TextureFormat::Rgba8Unorm, 8);
    let s_d1 = ext(8, 1, 1);
    assert_eq!(
        t2t(&t1, &v, &t1, &v, &s_d1, true),
        Err(CopyCommandError::InvalidCopyWithinSameTexture {
            src_aspects: All,
            dst_aspects: All,
            src_origin_z: 0,
            dst_origin_z: 0,
            array_layer_count: 1,
        })
    );
    assert_eq!(
        t2t(&t1, &v, &d1(TextureFormat::Rgba8Unorm, 8), &v, &s_d1, false),
        Ok(())
    );

    // D3: origin.z selects a depth slice, but upstream passes the source
    // range's array_layer_count, which is 1 for D3. Copies that only differ in
    // origin.z are therefore accepted even when their depth ranges overlap.
    let t3 = d3(TextureFormat::Rgba8Unorm, 16, 16, 4);
    let s_d3 = ext(16, 16, 2);
    let dz0 = view_in(0, 0, 0, 0, All);
    let dz1 = view_in(0, 0, 0, 1, All);
    let dz2 = view_in(0, 0, 0, 2, All);
    assert_eq!(
        t2t(&t3, &dz0, &t3, &dz0, &s_d3, true),
        Err(CopyCommandError::InvalidCopyWithinSameTexture {
            src_aspects: All,
            dst_aspects: All,
            src_origin_z: 0,
            dst_origin_z: 0,
            array_layer_count: 1,
        })
    );
    // Upstream quirk: z 0..2 and z 1..3 overlap as depth slices, but the
    // array_layer_count == 1 comparison only looks at the z origins.
    assert_eq!(t2t(&t3, &dz0, &t3, &dz1, &s_d3, true), Ok(()));
    // Non-overlapping depth slices are accepted.
    assert_eq!(t2t(&t3, &dz0, &t3, &dz2, &s_d3, true), Ok(()));
}

#[test]
fn texture_to_texture_usage_order_and_zero_size() {
    let s = t2t_size();
    let v = all_view();
    let src_wrong = with_texture_usage(d2(TextureFormat::Rgba8Unorm), TextureUsages::COPY_DST);
    let dst_wrong = with_texture_usage(d2(TextureFormat::Rgba8Unorm), TextureUsages::COPY_SRC);

    // Source texture usage before destination texture usage.
    assert_eq!(
        t2t(&src_wrong, &v, &dst_wrong, &v, &s, false),
        Err(CopyCommandError::MissingTextureUsage {
            side: CopySide::Src,
            actual: TextureUsages::COPY_DST,
            expected: TextureUsages::COPY_SRC,
        })
    );
    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &v, &dst_wrong, &v, &s, false),
        Err(CopyCommandError::MissingTextureUsage {
            side: CopySide::Dst,
            actual: TextureUsages::COPY_SRC,
            expected: TextureUsages::COPY_DST,
        })
    );

    // A zero-sized copy is valid when every check passes.
    let zero = ext(0, 0, 1);
    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &v, &d2(TextureFormat::Rgba8Unorm), &v, &zero, false),
        Ok(())
    );
    // ... but usages are still checked.
    assert_eq!(
        t2t(&src_wrong, &v, &d2(TextureFormat::Rgba8Unorm), &v, &zero, false),
        Err(CopyCommandError::MissingTextureUsage {
            side: CopySide::Src,
            actual: TextureUsages::COPY_DST,
            expected: TextureUsages::COPY_SRC,
        })
    );
    // ... and so are copy-compatible formats.
    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &v, &d2(TextureFormat::Bgra8Unorm), &v, &zero, false),
        Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format: TextureFormat::Rgba8Unorm,
            src_multi_planar: None,
            dst_format: TextureFormat::Bgra8Unorm,
            dst_multi_planar: None,
        })
    );
    // ... and same-texture overlap on the same mip/layer.
    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &v, &d2(TextureFormat::Rgba8Unorm), &v, &zero, true),
        Err(CopyCommandError::InvalidCopyWithinSameTexture {
            src_aspects: All,
            dst_aspects: All,
            src_origin_z: 0,
            dst_origin_z: 0,
            array_layer_count: 1,
        })
    );
    // A zero-sized copy between different mips of one texture is accepted.
    let tm = with_mips(d2(TextureFormat::Rgba8Unorm), 2);
    assert_eq!(
        t2t(
            &tm,
            &view_in(0, 0, 0, 0, All),
            &tm,
            &view_in(1, 0, 0, 0, All),
            &zero,
            true
        ),
        Ok(())
    );
}

#[test]
fn texture_to_texture_texture_bounds_before_format_and_alignment() {
    let v = all_view();
    let s = t2t_size();

    // Destination too small: side Dst.
    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &v, &d2_sized(TextureFormat::Rgba8Unorm, 8, 8), &v, &s, false),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 0,
            end_offset: 16,
            texture_size: 8,
            dimension: TextureErrorDimension::X,
            side: CopySide::Dst,
            plane: None,
        })
    );
    // Source too small: side Src.
    assert_eq!(
        t2t(&d2_sized(TextureFormat::Rgba8Unorm, 8, 8), &v, &d2(TextureFormat::Rgba8Unorm), &v, &s, false),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 0,
            end_offset: 16,
            texture_size: 8,
            dimension: TextureErrorDimension::X,
            side: CopySide::Src,
            plane: None,
        })
    );
    // A bad destination origin is reported before format compatibility.
    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &v, &d2(TextureFormat::Bgra8Unorm), &at(12, 0), &ext(8, 8, 1), false),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 12,
            end_offset: 20,
            texture_size: 16,
            dimension: TextureErrorDimension::X,
            side: CopySide::Dst,
            plane: None,
        })
    );
    // A bad source origin is reported before format compatibility too.
    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &at(12, 0), &d2(TextureFormat::Bgra8Unorm), &v, &ext(8, 8, 1), false),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 12,
            end_offset: 20,
            texture_size: 16,
            dimension: TextureErrorDimension::X,
            side: CopySide::Src,
            plane: None,
        })
    );
    // Mip-level errors beat format compatibility on either side.
    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &view_in(1, 0, 0, 0, All), &d2(TextureFormat::Bgra8Unorm), &v, &s, false),
        Err(CopyCommandError::InvalidTextureMipLevel {
            level: 1,
            total: 1,
        })
    );
    assert_eq!(
        t2t(&d2(TextureFormat::Rgba8Unorm), &v, &d2(TextureFormat::Bgra8Unorm), &view_in(1, 0, 0, 0, All), &s, false),
        Err(CopyCommandError::InvalidTextureMipLevel {
            level: 1,
            total: 1,
        })
    );

    // Compressed block alignment on both sides.
    let bc = d2(TextureFormat::Bc1RgbaUnorm);
    let bc_other = d2(TextureFormat::Bc1RgbaUnorm);
    let s8 = ext(8, 8, 1);
    assert_eq!(t2t(&bc, &v, &bc_other, &v, &s8, false), Ok(()));
    assert_eq!(
        t2t(&bc, &at(2, 0), &bc_other, &v, &s8, false),
        Err(CopyCommandError::UnalignedCopyOriginX)
    );
    assert_eq!(
        t2t(&bc, &v, &bc_other, &at(0, 2), &s8, false),
        Err(CopyCommandError::UnalignedCopyOriginY)
    );
    assert_eq!(
        t2t(&bc, &v, &bc_other, &v, &ext(6, 8, 1), false),
        Err(CopyCommandError::UnalignedCopyWidth)
    );
    assert_eq!(
        t2t(&bc, &v, &bc_other, &v, &ext(8, 6, 1), false),
        Err(CopyCommandError::UnalignedCopyHeight)
    );
}

#[test]
fn texture_to_texture_d1_d2_layers_and_d3() {
    let v = all_view();

    // D1: height and depth extents are 1.
    let s_d1 = ext(8, 1, 1);
    assert_eq!(
        t2t(
            &d1(TextureFormat::Rgba8Unorm, 8),
            &v,
            &d1(TextureFormat::Rgba8Unorm, 8),
            &v,
            &s_d1,
            false
        ),
        Ok(())
    );
    assert_eq!(
        t2t(
            &d1(TextureFormat::Rgba8Unorm, 8),
            &v,
            &d1(TextureFormat::Rgba8Unorm, 8),
            &v,
            &ext(8, 2, 1),
            false
        ),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 0,
            end_offset: 2,
            texture_size: 1,
            dimension: TextureErrorDimension::Y,
            side: CopySide::Src,
            plane: None,
        })
    );

    // D2 array: 2 layers at origin.z 1 of a 4-layer texture.
    let t_layers = d2_layers(TextureFormat::Rgba8Unorm, 16, 16, 4);
    let s_layers = ext(16, 16, 2);
    assert_eq!(
        t2t(
            &t_layers,
            &view_in(0, 0, 0, 1, All),
            &t_layers,
            &view_in(0, 0, 0, 1, All),
            &s_layers,
            false
        ),
        Ok(())
    );
    // Different layer offsets across distinct textures are valid.
    assert_eq!(
        t2t(
            &t_layers,
            &view_in(0, 0, 0, 0, All),
            &t_layers,
            &view_in(0, 0, 0, 2, All),
            &s_layers,
            false
        ),
        Ok(())
    );
    // Copy depth 2 at layer 3 of 4 overruns the Z extent.
    assert_eq!(
        t2t(
            &t_layers,
            &view_in(0, 0, 0, 0, All),
            &t_layers,
            &view_in(0, 0, 0, 3, All),
            &s_layers,
            false
        ),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 3,
            end_offset: 5,
            texture_size: 4,
            dimension: TextureErrorDimension::Z,
            side: CopySide::Dst,
            plane: None,
        })
    );

    // D3: 2 depth slices at origin.z 1 of a 4-slice texture.
    let t3 = d3(TextureFormat::Rgba8Unorm, 16, 16, 4);
    let t3_other = d3(TextureFormat::Rgba8Unorm, 16, 16, 4);
    assert_eq!(
        t2t(
            &t3,
            &view_in(0, 0, 0, 1, All),
            &t3_other,
            &view_in(0, 0, 0, 1, All),
            &s_layers,
            false
        ),
        Ok(())
    );
    assert_eq!(
        t2t(
            &t3,
            &view_in(0, 0, 0, 0, All),
            &t3,
            &view_in(0, 0, 0, 3, All),
            &s_layers,
            false
        ),
        Err(CopyCommandError::TextureOverrun {
            start_offset: 3,
            end_offset: 5,
            texture_size: 4,
            dimension: TextureErrorDimension::Z,
            side: CopySide::Dst,
            plane: None,
        })
    );
}

#[test]
fn copy_within_same_texture_helper_rules() {
    let all = all_view();
    let depth = view_in(0, 0, 0, 0, DepthOnly);
    let stencil = view_in(0, 0, 0, 0, StencilOnly);
    let plane0 = view_in(0, 0, 0, 0, Plane0);
    let plane1 = view_in(0, 0, 0, 0, Plane1);

    // Disjoint aspect selections are allowed.
    assert_eq!(
        validate_copy_within_same_texture(&depth, &stencil, TextureFormat::Depth24PlusStencil8, 1),
        Ok(())
    );
    assert_eq!(
        validate_copy_within_same_texture(&plane0, &plane1, TextureFormat::NV12, 1),
        Ok(())
    );
    // The same aspect overlaps.
    assert_eq!(
        validate_copy_within_same_texture(&depth, &depth, TextureFormat::Depth24PlusStencil8, 1),
        Err(CopyCommandError::InvalidCopyWithinSameTexture {
            src_aspects: DepthOnly,
            dst_aspects: DepthOnly,
            src_origin_z: 0,
            dst_origin_z: 0,
            array_layer_count: 1,
        })
    );
    // An All aspect intersects any specific aspect.
    assert_eq!(
        validate_copy_within_same_texture(&all, &plane0, TextureFormat::NV12, 1),
        Err(CopyCommandError::InvalidCopyWithinSameTexture {
            src_aspects: All,
            dst_aspects: Plane0,
            src_origin_z: 0,
            dst_origin_z: 0,
            array_layer_count: 1,
        })
    );

    // Non-overlapping layer ranges are allowed; overlapping ranges are not.
    let a = view_in(0, 0, 0, 1, All);
    let b = view_in(0, 0, 0, 3, All);
    assert_eq!(
        validate_copy_within_same_texture(&a, &b, TextureFormat::Rgba8Unorm, 2),
        Ok(())
    );
    let c = view_in(0, 0, 0, 2, All);
    assert_eq!(
        validate_copy_within_same_texture(&a, &c, TextureFormat::Rgba8Unorm, 2),
        Err(CopyCommandError::InvalidCopyWithinSameTexture {
            src_aspects: All,
            dst_aspects: All,
            src_origin_z: 1,
            dst_origin_z: 2,
            array_layer_count: 2,
        })
    );

    // Different mip levels are allowed even with identical layers.
    let m0 = view_in(0, 0, 0, 0, All);
    let m1 = view_in(1, 0, 0, 0, All);
    assert_eq!(
        validate_copy_within_same_texture(&m0, &m1, TextureFormat::Rgba8Unorm, 1),
        Ok(())
    );
    // Identical subresources are rejected.
    assert_eq!(
        validate_copy_within_same_texture(&m0, &m0, TextureFormat::Rgba8Unorm, 1),
        Err(CopyCommandError::InvalidCopyWithinSameTexture {
            src_aspects: All,
            dst_aspects: All,
            src_origin_z: 0,
            dst_origin_z: 0,
            array_layer_count: 1,
        })
    );

    // The helper assumes validated ranges: an aspect that selects nothing of
    // the format yields an empty mask, which is disjoint from everything.
    // Upstream behaves the same way.
    assert_eq!(
        validate_copy_within_same_texture(&depth, &stencil, TextureFormat::Rgba8Unorm, 1),
        Ok(())
    );
}

#[test]
fn transfer_error_conversion_preserves_variants_and_payloads() {
    fn lift(error: TransferError) -> CopyCommandError {
        CopyCommandError::from(error)
    }

    assert_eq!(
        lift(TransferError::InvalidBytesPerRow),
        CopyCommandError::InvalidBytesPerRow
    );
    assert_eq!(
        lift(TransferError::InvalidRowsPerImage),
        CopyCommandError::InvalidRowsPerImage
    );
    assert_eq!(lift(TransferError::SizeOverflow), CopyCommandError::SizeOverflow);
    assert_eq!(
        lift(TransferError::UnsupportedFormatAspect),
        CopyCommandError::UnsupportedFormatAspect
    );
    assert_eq!(
        lift(TransferError::InvalidBlockDimensions),
        CopyCommandError::InvalidBlockDimensions
    );
    assert_eq!(
        lift(TransferError::InvalidFormatAspect {
            format: TextureFormat::Rgba8Unorm,
            aspect: All,
        }),
        CopyCommandError::InvalidFormatAspect {
            format: TextureFormat::Rgba8Unorm,
            aspect: All,
        }
    );
    assert_eq!(
        lift(TransferError::InvalidTextureAspect {
            format: TextureFormat::Rgba8Unorm,
            aspect: DepthOnly,
        }),
        CopyCommandError::InvalidTextureAspect {
            format: TextureFormat::Rgba8Unorm,
            aspect: DepthOnly,
        }
    );
    assert_eq!(
        lift(TransferError::InvalidTextureMipLevel { level: 2, total: 1 }),
        CopyCommandError::InvalidTextureMipLevel { level: 2, total: 1 }
    );
    assert_eq!(
        lift(TransferError::TextureOverrun {
            start_offset: 1,
            end_offset: 3,
            texture_size: 2,
            dimension: TextureErrorDimension::X,
            side: CopySide::Dst,
            plane: None,
        }),
        CopyCommandError::TextureOverrun {
            start_offset: 1,
            end_offset: 3,
            texture_size: 2,
            dimension: TextureErrorDimension::X,
            side: CopySide::Dst,
            plane: None,
        }
    );
    assert_eq!(
        lift(TransferError::UnsupportedPartialTransfer {
            format: TextureFormat::Depth16Unorm,
            sample_count: 1,
            start_offset: 0,
            end_offset: 4,
            texture_size: 8,
            dimension: TextureErrorDimension::Y,
            side: CopySide::Src,
        }),
        CopyCommandError::UnsupportedPartialTransfer {
            format: TextureFormat::Depth16Unorm,
            sample_count: 1,
            start_offset: 0,
            end_offset: 4,
            texture_size: 8,
            dimension: TextureErrorDimension::Y,
            side: CopySide::Src,
        }
    );
    assert_eq!(
        lift(TransferError::UnalignedCopyOriginX),
        CopyCommandError::UnalignedCopyOriginX
    );
    assert_eq!(
        lift(TransferError::UnalignedCopyOriginY),
        CopyCommandError::UnalignedCopyOriginY
    );
    assert_eq!(
        lift(TransferError::UnalignedCopyWidth),
        CopyCommandError::UnalignedCopyWidth
    );
    assert_eq!(
        lift(TransferError::UnalignedCopyHeight),
        CopyCommandError::UnalignedCopyHeight
    );
    assert_eq!(
        lift(TransferError::UnspecifiedBytesPerRow),
        CopyCommandError::UnspecifiedBytesPerRow
    );
    assert_eq!(
        lift(TransferError::UnspecifiedRowsPerImage),
        CopyCommandError::UnspecifiedRowsPerImage
    );
    assert_eq!(
        lift(TransferError::InvalidSampleCount { sample_count: 4 }),
        CopyCommandError::InvalidSampleCount { sample_count: 4 }
    );
    assert_eq!(
        lift(TransferError::CopyAspectNotOne),
        CopyCommandError::CopyAspectNotOne
    );
    assert_eq!(
        lift(TransferError::UnalignedBufferOffset(8)),
        CopyCommandError::UnalignedBufferOffset(8)
    );
    assert_eq!(
        lift(TransferError::UnalignedBytesPerRow {
            bytes_per_row: 4,
            alignment: 256,
        }),
        CopyCommandError::UnalignedBytesPerRow {
            bytes_per_row: 4,
            alignment: 256,
        }
    );
    assert_eq!(
        lift(TransferError::BufferStartOffsetOverrun {
            start_offset: 8,
            buffer_size: 4,
            side: CopySide::Src,
        }),
        CopyCommandError::BufferStartOffsetOverrun {
            start_offset: 8,
            buffer_size: 4,
            side: CopySide::Src,
        }
    );
    assert_eq!(
        lift(TransferError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 8,
            buffer_size: 4,
            side: CopySide::Dst,
        }),
        CopyCommandError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 8,
            buffer_size: 4,
            side: CopySide::Dst,
        }
    );
    assert_eq!(
        lift(TransferError::CopyFromForbiddenTextureFormat(TextureFormat::Depth24Plus)),
        CopyCommandError::CopyFromForbiddenTextureFormat(TextureFormat::Depth24Plus)
    );
    assert_eq!(
        lift(TransferError::CopyFromForbiddenTextureFormatAspect {
            format: TextureFormat::Depth24PlusStencil8,
            aspect: DepthOnly,
        }),
        CopyCommandError::CopyFromForbiddenTextureFormatAspect {
            format: TextureFormat::Depth24PlusStencil8,
            aspect: DepthOnly,
        }
    );
    assert_eq!(
        lift(TransferError::CopyToForbiddenTextureFormat(TextureFormat::Depth32Float)),
        CopyCommandError::CopyToForbiddenTextureFormat(TextureFormat::Depth32Float)
    );
    assert_eq!(
        lift(TransferError::CopyToForbiddenTextureFormatAspect {
            format: TextureFormat::Depth32FloatStencil8,
            aspect: DepthOnly,
        }),
        CopyCommandError::CopyToForbiddenTextureFormatAspect {
            format: TextureFormat::Depth32FloatStencil8,
            aspect: DepthOnly,
        }
    );
}
