//! Orchestration-level validation for the four WebGPU copy commands.
//!
//! This module ports the host-independent validation sequence of upstream
//! `wgpu-core`'s `command/transfer.rs` at pinned commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`:
//!
//! * [`validate_buffer_to_buffer`] — `copy_buffer_to_buffer` (~1102-1258);
//! * [`validate_buffer_to_texture`] — `copy_buffer_to_texture` (~1260-1380);
//! * [`validate_texture_to_buffer`] — `copy_texture_to_buffer` (~1382-1508);
//! * [`validate_texture_to_texture`] — `copy_texture_to_texture` (~1510-1734);
//! * [`validate_copy_within_same_texture`] — the same-texture overlap helper
//!   (~663-695).
//!
//! The lower-level algorithms live in [`crate::copy`] and are reused
//! unchanged: `validate_texture_copy_range`, `validate_linear_texture_data`,
//! `validate_texture_buffer_copy` and the direction-specific
//! `validate_texture_copy_src_format` / `validate_texture_copy_dst_format`
//! checks. This module supplies the orchestration around them: buffer and
//! texture usage checks, buffer/buffer alignment and bounds, the same-buffer
//! check, texture-to-texture format/sample-count/aspect compatibility, the
//! same-texture overlap check and the depth-copy downlevel check.
//!
//! # Inputs, identity and device capabilities
//!
//! The port validates descriptors, not resource handles:
//!
//! * [`BufferInfo`] carries the two fields of a `Buffer` that copy validation
//!   reads: its size and creation usage flags. A `TexelCopyBufferInfo` from
//!   upstream is therefore split into a `&BufferInfo` plus a
//!   [`TexelCopyBufferLayout`] argument.
//! * [`TexelCopyTextureInfo`] (re-exported from [`crate::copy`]) is upstream's
//!   `TexelCopyTextureInfo<T>` without the `texture` handle; the
//!   [`TextureDescriptor`] is passed separately.
//! * Resource identity is not represented. Upstream compares buffer/texture
//!   handles with `is_equal`/`Arc::as_ptr`; the port takes an explicit
//!   `same_buffer` / `same_texture` boolean. Callers must pass `true` exactly
//!   when both sides are the same resource (and the descriptors are then
//!   expected to be the same descriptor).
//! * [`CopyCommandContext`] carries the device state the checks consult:
//!   `features` (only [`Features::UNRESTRICTED_BYTES_PER_ROW`] is read),
//!   `downlevel` (only [`DownlevelFlags::UNRESTRICTED_INDEX_BUFFER`] is read)
//!   and `depth_texture_and_buffer_copies`, which stands in for upstream's
//!   `DownlevelFlags::DEPTH_TEXTURE_AND_BUFFER_COPIES`. That flag is not part
//!   of this crate's semantic `DownlevelFlags` subset (whose bit positions are
//!   port-local), so the capability is a plain boolean.
//!
//! The upstream `same_device` checks are not host-independent and are not
//! modelled; every caller is assumed to have passed buffers/textures belonging
//! to one device.
//!
//! # Check order
//!
//! Every validator applies the checks in the same order as upstream, so when
//! an input violates several rules the first reported error is the upstream
//! one. Upstream's resource-state lookups (`try_raw` / `try_inner`), its
//! redundant mip-level check, memory-init tracking, barrier transitions and
//! HAL calls have no host-independent counterpart and are omitted; they are
//! noted below at the point where they occur upstream.
//!
//! ## [`validate_buffer_to_buffer`]
//!
//! 1. `same_buffer` (upstream `src_buffer.is_equal(dst_buffer)`) →
//!    [`CopyCommandError::SameSourceDestinationBuffer`].
//! 2. source buffer has [`BufferUsages::COPY_SRC`] →
//!    [`CopyCommandError::MissingBufferUsage`] with `side: Src`.
//! 3. destination buffer has [`BufferUsages::COPY_DST`] → `MissingBufferUsage`
//!    with `side: Dst`.
//! 4. `src_offset > src.size` →
//!    [`CopyCommandError::BufferStartOffsetOverrun`] (`side: Src`).
//! 5. `size` defaults to `src.size - src_offset` when `None`.
//! 6. `size` is a multiple of `COPY_BUFFER_ALIGNMENT` (4) →
//!    [`CopyCommandError::UnalignedCopySize`].
//! 7. `src_offset` is a multiple of 4 →
//!    [`CopyCommandError::UnalignedBufferOffset`].
//! 8. `dst_offset` is a multiple of 4 → `UnalignedBufferOffset`.
//! 9. Without [`DownlevelFlags::UNRESTRICTED_INDEX_BUFFER`]: if either buffer's
//!    usage contains `INDEX` and either buffer's usage intersects
//!    `VERTEX | UNIFORM | INDIRECT | STORAGE`, →
//!    [`CopyCommandError::MissingDownlevelFlags`].
//! 10. `size > src.size - src_offset` →
//!     [`CopyCommandError::BufferEndOffsetOverrun`] (`side: Src`).
//! 11. `dst_offset > dst.size` → `BufferStartOffsetOverrun` (`side: Dst`).
//! 12. `size > dst.size - dst_offset` → `BufferEndOffsetOverrun` (`side: Dst`).
//! 13. A zero `size` is a valid no-op. Upstream returns before its side effects
//!     here; every check above still ran, so the port simply returns `Ok(())`.
//!
//! ## [`validate_buffer_to_texture`]
//!
//! 1. [`validate_texture_copy_range`] on the destination view → texture
//!    aspect/mip/extent/alignment/layer errors.
//! 2. source buffer has [`BufferUsages::COPY_SRC`] → `MissingBufferUsage`
//!    (`side: Src`).
//! 3. destination texture has [`TextureUsages::COPY_DST`] →
//!    [`CopyCommandError::MissingTextureUsage`] (`side: Dst`).
//! 4. [`validate_texture_copy_dst_format`] → source/destination
//!    depth-stencil format restrictions.
//! 5. [`validate_texture_buffer_copy`] with `aligned = true` → sample count,
//!    single aspect, buffer-offset alignment and `bytes_per_row` alignment.
//! 6. [`validate_linear_texture_data`] on the source buffer →
//!    `bytes_per_row`/`rows_per_image` minima and "must be specified" rules,
//!    copy-width/height block alignment and buffer bounds (`side: Src`).
//! 7. A depth/stencil destination requires
//!    `depth_texture_and_buffer_copies` →
//!    [`CopyCommandError::MissingDepthTextureAndBufferCopies`].
//! 8. A zero-sized copy is a valid no-op (again, all checks above ran).
//!
//! ## [`validate_texture_to_buffer`]
//!
//! 1. [`validate_texture_copy_range`] on the source view.
//! 2. source texture has [`TextureUsages::COPY_SRC`] → `MissingTextureUsage`
//!    (`side: Src`).
//! 3. Upstream re-checks `source.mip_level >= mip_level_count` here and reports
//!    its separate `InvalidMipLevel` error; step 1 already rejected that case
//!    with [`CopyCommandError::InvalidTextureMipLevel`], so the check is
//!    unreachable and omitted.
//! 4. [`validate_texture_copy_src_format`].
//! 5. [`validate_texture_buffer_copy`] with `aligned = true`.
//! 6. [`validate_linear_texture_data`] on the destination buffer (`side: Dst`).
//! 7. A depth/stencil source requires `depth_texture_and_buffer_copies`.
//! 8. destination buffer has [`BufferUsages::COPY_DST`] → `MissingBufferUsage`
//!    (`side: Dst`). Note that upstream checks the destination usage *after*
//!    the depth-copy downlevel check, and this port preserves that order.
//! 9. A zero-sized copy is a valid no-op.
//!
//! ## [`validate_texture_to_texture`]
//!
//! 1. [`validate_texture_copy_range`] on the source view.
//! 2. [`validate_texture_copy_range`] on the destination view.
//! 3. Copy-compatible formats. An explicit plane aspect compares the plane's
//!    aspect-specific format; any other copy compares the formats with sRGB
//!    suffixes removed. A mismatch is
//!    [`CopyCommandError::TextureFormatsNotCopyCompatible`], carrying the
//!    original formats and, for explicit plane aspects, the `(format, plane)`
//!    annotations.
//! 4. If `same_texture`, [`validate_copy_within_same_texture`] with the
//!    source range's `array_layer_count`.
//! 5. If the source format is depth/stencil and the source view does not select
//!    *all* aspects of that format → [`CopyCommandError::CopySrcMissingAspects`].
//! 6. The same check for the destination → `CopyDstMissingAspects`.
//! 7. `src_texture.sample_count != dst_texture.sample_count` →
//!    [`CopyCommandError::SampleCountNotEqual`].
//! 8. source texture has [`TextureUsages::COPY_SRC`] → `MissingTextureUsage`
//!    (`side: Src`).
//! 9. destination texture has [`TextureUsages::COPY_DST`] → `MissingTextureUsage`
//!    (`side: Dst`).
//! 10. A zero-sized copy is a valid no-op.
//!
//! No device feature or downlevel flag is consulted by upstream's
//! texture-to-texture validation, so this validator takes no context argument.
//! Upstream performs no source/destination dimension equality check either;
//! the copy size is only required to fit both ranges.
//!
//! ## [`validate_copy_within_same_texture`]
//!
//! This helper assumes both ranges were already validated (as upstream
//! documents) and returns `Ok(())` when:
//!
//! 1. the selected aspect sets are disjoint (`(src & dst).is_empty()`);
//! 2. the source layer range `[src.origin.z, src.origin.z + array_layer_count)`
//!    does not overlap the destination layer range (either start is at or past
//!    the other's end);
//! 3. the mip levels differ.
//!
//! Otherwise it returns
//! [`CopyCommandError::InvalidCopyWithinSameTexture`] with the original
//! `TextureAspect`s and z origins and the supplied `array_layer_count`.
//!
//! # D3 / array-layer semantics
//!
//! The layer mapping itself is produced by
//! [`validate_texture_copy_range`] and preserved here:
//!
//! * D1 ranges always select one layer and origin z 0;
//! * D2 `origin.z` is the first array layer and
//!   `copy_size.depth_or_array_layers` is the layer count;
//! * D3 `origin.z` is the first depth slice and the copy depth is
//!   `copy_size.depth_or_array_layers`, while `array_layer_count` is **1**.
//!
//! Upstream's `copy_texture_to_texture` passes the source range's
//! `array_layer_count` to `validate_copy_within_same_texture`. For a D3
//! source that value is 1 (not the copy depth), so two overlapping depth-slice
//! ranges that merely start at different z values are accepted. The port
//! reproduces this upstream behaviour exactly rather than silently changing
//! it; see the D3 tests in `tests/copy_command_tests.rs`.
//!
//! # Error model
//!
//! [`CopyCommandError`] mirrors the validation-relevant variants of upstream
//! `TransferError` (names and payloads), converted from this crate's
//! [`TransferError`] by [`From<TransferError>`]. Port additions, each
//! documented on the variant:
//!
//! * [`CopyCommandError::MissingBufferUsage`] /
//!   [`CopyCommandError::MissingTextureUsage`] mirror upstream's
//!   `MissingBufferUsageError` / `MissingTextureUsageError` (`actual` and
//!   `expected`) and add the offending `side`;
//! * [`CopyCommandError::MissingDepthTextureAndBufferCopies`] stands in for
//!   the missing `DEPTH_TEXTURE_AND_BUFFER_COPIES` downlevel flag;
//! * [`CopyCommandError::UnsupportedFormatAspect`],
//!   [`CopyCommandError::InvalidBlockDimensions`] and
//!   [`CopyCommandError::InvalidFormatAspect`] are the explicit,
//!   non-panicking adaptations of `crate::copy` (upstream would panic or
//!   divide by zero on these inputs).
//!
//! # Deliberate deviations and omitted checks
//!
//! * **No panics for invalid input.** Upstream `expect`/`unwrap` calls in
//!   `copy_format` and `validate_texture_buffer_copy` are replaced by
//!   validation errors (`InvalidTextureAspect`, `InvalidFormatAspect`). For
//!   any input that reaches them through the public command validators the
//!   behaviour is identical, because the preceding range and direction-format
//!   checks have already rejected those cases; the difference is only
//!   observable when calling the lower-level helpers directly.
//! * **Overlap arithmetic is total.** The layer-range comparison uses
//!   `saturating_add` instead of upstream's `+`. For ranges that passed
//!   `validate_texture_copy_range`, `origin.z + copy depth` fits the texture
//!   extent (hence `u32`) and the result is identical; for arbitrary direct
//!   calls it never panics or wraps.
//! * **`bytes_per_row`/`rows_per_image` overflow paths.** `validate_linear_texture_data`
//!   maps `ImageStrideOverflow`, `ImageBytesOverflow(_)` and
//!   `ArraySizeOverflow(_)` to the same `SizeOverflow`. Given `u32`
//!   `bytes_per_row`/`rows_per_image` bounds, only `ArraySizeOverflow` is
//!   reachable for a multi-layer copy; the first two are defensive upstream
//!   checks that cannot fire (their products fit a `u64`).
//! * **Omitted host/driver work.** `same_device`, resource-state checks
//!   (`try_raw` / `try_inner`, `BufferNotAvailable`), map-state
//!   (`BufferNotAvailable`), memory-init tracking, tracker/barrier transitions,
//!   buffer/texture init handling, HAL copy calls, and the external-texture
//!   paths (`InvalidDimensionExternal`,
//!   `ExternalCopyToForbiddenTextureFormat`) are out of scope for this
//!   host-independent slice.
//! * **Omitted copy-region construction.** After validation, upstream builds
//!   per-layer HAL regions: the copy extent for a texture-to-texture region is
//!   the component-wise minimum of the two validated extents, depth/stencil
//!   aspects are split into depth and stencil regions, and all-plane
//!   multi-planar copies are split per plane with subsampled origins and
//!   sizes. Those are encoding steps with no validation effect; this port
//!   returns only the validation verdict and does not construct regions.
//! * **Zero-sized copies.** Upstream returns early after all parameter
//!   validation and before any side effects; the port validates everything
//!   and then returns `Ok(())`. `bytes_per_row` alignment, `rows_per_image`
//!   requirements and usage checks therefore still apply to zero-sized copies,
//!   exactly as upstream.
//! * **Format required features** are a texture-creation concern and are not
//!   re-checked by upstream copy validation; they are not checked here either.
//!
//! No `unsafe` is used and no arithmetic in this module can overflow.

use crate::copy::{
    validate_linear_texture_data, validate_texture_buffer_copy, validate_texture_copy_dst_format,
    validate_texture_copy_range, validate_texture_copy_src_format,
};
pub use crate::copy::{CopySide, TexelCopyBufferLayout, TexelCopyTextureInfo, TransferError};
use crate::extent::Extent3d;
use crate::flags::{BufferUsages, DownlevelFlags, Features, TextureUsages};
use crate::format::{TextureAspect, TextureFormat};
use crate::origin::TextureErrorDimension;
use crate::texture::TextureDescriptor;
use crate::units::{is_multiple_of, BufferAddress, COPY_BUFFER_ALIGNMENT};
use crate::view::FormatAspects;

/// Description of a buffer resource used by a copy command.
///
/// Mirrors the two fields of a `wgpu_core::resource::Buffer` that copy
/// validation reads: the buffer's size (`Buffer::size`) and creation usage
/// flags (`Buffer::usage`). Resource identity, device ownership, map state
/// and initialization status are not represented; see the module
/// documentation for how identity is passed explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferInfo {
    /// Total size of the buffer in bytes.
    pub size: BufferAddress,
    /// Usage flags the buffer was created with.
    pub usage: BufferUsages,
}

impl BufferInfo {
    /// Build a buffer description from its size and usage flags.
    pub fn new(size: BufferAddress, usage: BufferUsages) -> Self {
        Self { size, usage }
    }
}

/// Device capabilities consulted by copy-command validation.
///
/// Upstream reads these from `state.device`:
///
/// * `features` — only [`Features::UNRESTRICTED_BYTES_PER_ROW`] is consulted,
///   by `validate_texture_buffer_copy`, to choose the `bytes_per_row`
///   alignment (256 vs. the texel block copy size);
/// * `downlevel` — only [`DownlevelFlags::UNRESTRICTED_INDEX_BUFFER`] is
///   consulted, by [`validate_buffer_to_buffer`]'s index-buffer usage check;
/// * `depth_texture_and_buffer_copies` — stands in for upstream's
///   `DownlevelFlags::DEPTH_TEXTURE_AND_BUFFER_COPIES`, which this crate's
///   semantic `DownlevelFlags` subset does not define. Set it to `true` when
///   the adapter supports copies between depth/stencil textures and buffers;
///   when `false`, those copies fail with
///   [`CopyCommandError::MissingDepthTextureAndBufferCopies`].
///
/// The texture-to-texture validator takes no context because upstream's
/// texture-to-texture validation reads none of these values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopyCommandContext {
    /// Enabled device features.
    pub features: Features,
    /// Supported downlevel flags.
    pub downlevel: DownlevelFlags,
    /// Whether `DEPTH_TEXTURE_AND_BUFFER_COPIES` is available.
    pub depth_texture_and_buffer_copies: bool,
}

impl CopyCommandContext {
    /// Context for a device that supports depth/texture-buffer copies.
    ///
    /// `depth_texture_and_buffer_copies` is `true`; use
    /// [`Self::without_depth_texture_and_buffer_copies`] to model a device
    /// (for example GLES/WebGL) that lacks the flag.
    pub fn new(features: Features, downlevel: DownlevelFlags) -> Self {
        Self {
            features,
            downlevel,
            depth_texture_and_buffer_copies: true,
        }
    }

    /// Context for a device without `DEPTH_TEXTURE_AND_BUFFER_COPIES`.
    pub fn without_depth_texture_and_buffer_copies(
        features: Features,
        downlevel: DownlevelFlags,
    ) -> Self {
        Self {
            features,
            downlevel,
            depth_texture_and_buffer_copies: false,
        }
    }
}

impl Default for CopyCommandContext {
    /// Context with no features and no downlevel flags, but with
    /// `DEPTH_TEXTURE_AND_BUFFER_COPIES` available.
    fn default() -> Self {
        Self::new(Features::empty(), DownlevelFlags::empty())
    }
}

/// A validation error from one of the copy-command validators.
///
/// Mirrors the validation-relevant variants of upstream
/// `wgpu_core::command::transfer::TransferError` (minus the host/driver and
/// external-texture variants listed in the module documentation), converted
/// from this crate's [`TransferError`] by [`From<TransferError>`].
///
/// Port additions and payload adaptations are documented on the individual
/// variants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CopyCommandError {
    /// Source and destination are the same buffer (`src_buffer.is_equal`).
    SameSourceDestinationBuffer,
    /// A buffer lacks the usage flag required by its side of the copy.
    ///
    /// Upstream wraps `MissingBufferUsageError { actual, expected, res }`; the
    /// port keeps `actual`/`expected` and adds the offending `side` (upstream
    /// only identifies the resource in the error message).
    MissingBufferUsage {
        /// The side of the copy whose buffer lacks the usage.
        side: CopySide,
        /// The usage flags the buffer actually has.
        actual: BufferUsages,
        /// The usage flag this copy requires (`COPY_SRC` or `COPY_DST`).
        expected: BufferUsages,
    },
    /// A texture lacks the usage flag required by its side of the copy.
    ///
    /// Upstream wraps `MissingTextureUsageError { actual, expected, res }`; the
    /// port keeps `actual`/`expected` and adds the offending `side`.
    MissingTextureUsage {
        /// The side of the copy whose texture lacks the usage.
        side: CopySide,
        /// The usage flags the texture actually has.
        actual: TextureUsages,
        /// The usage flag this copy requires (`COPY_SRC` or `COPY_DST`).
        expected: TextureUsages,
    },
    /// The copy starts past the end of the buffer.
    BufferStartOffsetOverrun {
        /// The requested buffer offset.
        start_offset: BufferAddress,
        /// The size of the buffer.
        buffer_size: BufferAddress,
        /// The side of the copy whose buffer is too small.
        side: CopySide,
    },
    /// The copy ends past the end of the buffer.
    BufferEndOffsetOverrun {
        /// The requested buffer offset.
        start_offset: BufferAddress,
        /// The number of bytes in the copy.
        size: BufferAddress,
        /// The size of the buffer.
        buffer_size: BufferAddress,
        /// The side of the copy whose buffer is too small.
        side: CopySide,
    },
    /// The copy range on one texture dimension exceeds the texture extent.
    TextureOverrun {
        /// The requested start offset on the dimension.
        start_offset: u32,
        /// `start_offset + size`, wrapping at `u32::MAX` like upstream's
        /// `wrapping_add` (diagnostic only; the comparison is overflow-safe).
        end_offset: u32,
        /// The texture extent on the dimension.
        texture_size: u32,
        /// The offending dimension.
        dimension: TextureErrorDimension,
        /// The side of the copy whose texture is too small.
        side: CopySide,
        /// The plane of a multi-planar copy, or `None`.
        plane: Option<u32>,
    },
    /// A depth/stencil or multisampled texture only allows full-extent copies
    /// on the X and Y dimensions.
    UnsupportedPartialTransfer {
        /// The texture format of the copy.
        format: TextureFormat,
        /// The sample count of the texture.
        sample_count: u32,
        /// The requested start offset on the dimension.
        start_offset: u32,
        /// `start_offset + size`, wrapping at `u32::MAX` like upstream.
        end_offset: u32,
        /// The texture extent on the dimension.
        texture_size: u32,
        /// The offending dimension.
        dimension: TextureErrorDimension,
        /// The side of the copy whose texture is restricted.
        side: CopySide,
    },
    /// Two copies within one texture select overlapping subresources.
    InvalidCopyWithinSameTexture {
        /// The source view's aspect.
        src_aspects: TextureAspect,
        /// The destination view's aspect.
        dst_aspects: TextureAspect,
        /// The source range's first z (array layer or depth slice).
        src_origin_z: u32,
        /// The destination range's first z.
        dst_origin_z: u32,
        /// The source range's `array_layer_count`.
        array_layer_count: u32,
    },
    /// The requested texture aspect is not a valid aspect of the format.
    InvalidTextureAspect {
        /// The texture format of the copy.
        format: TextureFormat,
        /// The requested texture aspect.
        aspect: TextureAspect,
    },
    /// The requested mip level is outside `0..mip_level_count`.
    InvalidTextureMipLevel {
        /// The requested mip level.
        level: u32,
        /// The descriptor's total mip level count.
        total: u32,
    },
    /// Buffer offset is not aligned to the block size or `COPY_BUFFER_ALIGNMENT`.
    UnalignedBufferOffset(BufferAddress),
    /// A buffer-to-buffer copy size is not a multiple of
    /// `COPY_BUFFER_ALIGNMENT` (4).
    UnalignedCopySize(BufferAddress),
    /// Copy width is not a multiple of the required block-width alignment.
    UnalignedCopyWidth,
    /// Copy height is not a multiple of the required block-height alignment.
    UnalignedCopyHeight,
    /// Copy origin's x component is not a multiple of the required block width.
    UnalignedCopyOriginX,
    /// Copy origin's y component is not a multiple of the required block height.
    UnalignedCopyOriginY,
    /// `bytes_per_row` is not a multiple of the required row alignment.
    UnalignedBytesPerRow {
        /// The requested bytes per row.
        bytes_per_row: u32,
        /// The alignment required by the feature set and texel block size.
        alignment: u32,
    },
    /// `bytes_per_row` must be specified when copying multiple rows.
    UnspecifiedBytesPerRow,
    /// `rows_per_image` must be specified when copying multiple images.
    UnspecifiedRowsPerImage,
    /// `bytes_per_row` is too small for the texture width.
    InvalidBytesPerRow,
    /// `rows_per_image` is too small for the texture height.
    InvalidRowsPerImage,
    /// The image stride or total copy size overflows a `u64`.
    SizeOverflow,
    /// Copy source aspects must refer to all aspects of the source format.
    CopySrcMissingAspects,
    /// Copy destination aspects must refer to all aspects of the destination
    /// format.
    CopyDstMissingAspects,
    /// A buffer/texture copy must select exactly one texture aspect.
    CopyAspectNotOne,
    /// The texture format cannot be used as a copy source.
    CopyFromForbiddenTextureFormat(TextureFormat),
    /// The texture format/aspect pair cannot be used as a copy source.
    CopyFromForbiddenTextureFormatAspect {
        /// The texture format of the copy.
        format: TextureFormat,
        /// The texture aspect of the copy.
        aspect: TextureAspect,
    },
    /// The texture format cannot be used as a copy destination.
    CopyToForbiddenTextureFormat(TextureFormat),
    /// The texture format/aspect pair cannot be used as a copy destination.
    CopyToForbiddenTextureFormatAspect {
        /// The texture format of the copy.
        format: TextureFormat,
        /// The texture aspect of the copy.
        aspect: TextureAspect,
    },
    /// The source and destination formats are not copy-compatible.
    ///
    /// Formats may only differ in their sRGB suffix, or one side may be a
    /// single plane of a multi-planar texture whose plane format matches the
    /// other side. `src_multi_planar` / `dst_multi_planar` are
    /// `Some((original_format, plane))` for explicit plane aspects.
    TextureFormatsNotCopyCompatible {
        /// The source format: the plane format for an explicit plane aspect,
        /// otherwise the source texture format (with any sRGB suffix).
        src_format: TextureFormat,
        /// `Some((format, plane))` when the source aspect names a plane.
        src_multi_planar: Option<(TextureFormat, u32)>,
        /// The destination format, analogous to `src_format`.
        dst_format: TextureFormat,
        /// `Some((format, plane))` when the destination aspect names a plane.
        dst_multi_planar: Option<(TextureFormat, u32)>,
    },
    /// A required downlevel flag is not available.
    ///
    /// The only flag this module checks is
    /// [`DownlevelFlags::UNRESTRICTED_INDEX_BUFFER`], from
    /// [`validate_buffer_to_buffer`].
    MissingDownlevelFlags(DownlevelFlags),
    /// A depth/stencil texture/buffer copy requires
    /// `DownlevelFlags::DEPTH_TEXTURE_AND_BUFFER_COPIES`.
    ///
    /// Port-specific: this crate's `DownlevelFlags` subset does not define that
    /// flag, so the capability is carried by
    /// [`CopyCommandContext::depth_texture_and_buffer_copies`]. Upstream
    /// returns `MissingDownlevelFlags(DEPTH_TEXTURE_AND_BUFFER_COPIES)`.
    MissingDepthTextureAndBufferCopies,
    /// A buffer/texture copy does not support multisampled textures.
    InvalidSampleCount {
        /// The sample count of the texture.
        sample_count: u32,
    },
    /// Source and destination sample counts differ in a texture-to-texture copy.
    SampleCountNotEqual {
        /// The source texture's sample count.
        src_sample_count: u32,
        /// The destination texture's sample count.
        dst_sample_count: u32,
    },
    /// The format/aspect pair has no texel block copy size.
    ///
    /// Port-specific explicit form of `BufferTextureCopyInfoError::UnsupportedFormatAspect`
    /// (upstream's copy-info helper panics here).
    UnsupportedFormatAspect,
    /// The format reported a zero block width or height.
    ///
    /// Port-specific: upstream would divide by zero; no upstream
    /// `TextureFormat` has a zero block dimension.
    InvalidBlockDimensions,
    /// The format/aspect pair cannot be copied in this direction or has no
    /// texel block copy size.
    ///
    /// Port-specific explicit error replacing upstream's `expect`/panic when
    /// `block_copy_size` is `None`. Unreachable through the public command
    /// validators because the earlier range and direction-format checks reject
    /// those format/aspect pairs.
    InvalidFormatAspect {
        /// The texture format of the copy.
        format: TextureFormat,
        /// The texture aspect of the copy.
        aspect: TextureAspect,
    },
}

impl From<TransferError> for CopyCommandError {
    /// Lift a [`crate::copy`] transfer error into the command-level error,
    /// preserving every variant and payload one-to-one.
    fn from(value: TransferError) -> Self {
        match value {
            TransferError::InvalidBytesPerRow => CopyCommandError::InvalidBytesPerRow,
            TransferError::InvalidRowsPerImage => CopyCommandError::InvalidRowsPerImage,
            TransferError::SizeOverflow => CopyCommandError::SizeOverflow,
            TransferError::UnsupportedFormatAspect => CopyCommandError::UnsupportedFormatAspect,
            TransferError::InvalidBlockDimensions => CopyCommandError::InvalidBlockDimensions,
            TransferError::InvalidFormatAspect { format, aspect } => {
                CopyCommandError::InvalidFormatAspect { format, aspect }
            }
            TransferError::InvalidTextureAspect { format, aspect } => {
                CopyCommandError::InvalidTextureAspect { format, aspect }
            }
            TransferError::InvalidTextureMipLevel { level, total } => {
                CopyCommandError::InvalidTextureMipLevel { level, total }
            }
            TransferError::TextureOverrun {
                start_offset,
                end_offset,
                texture_size,
                dimension,
                side,
                plane,
            } => CopyCommandError::TextureOverrun {
                start_offset,
                end_offset,
                texture_size,
                dimension,
                side,
                plane,
            },
            TransferError::UnsupportedPartialTransfer {
                format,
                sample_count,
                start_offset,
                end_offset,
                texture_size,
                dimension,
                side,
            } => CopyCommandError::UnsupportedPartialTransfer {
                format,
                sample_count,
                start_offset,
                end_offset,
                texture_size,
                dimension,
                side,
            },
            TransferError::UnalignedCopyOriginX => CopyCommandError::UnalignedCopyOriginX,
            TransferError::UnalignedCopyOriginY => CopyCommandError::UnalignedCopyOriginY,
            TransferError::UnalignedCopyWidth => CopyCommandError::UnalignedCopyWidth,
            TransferError::UnalignedCopyHeight => CopyCommandError::UnalignedCopyHeight,
            TransferError::UnspecifiedBytesPerRow => CopyCommandError::UnspecifiedBytesPerRow,
            TransferError::UnspecifiedRowsPerImage => {
                CopyCommandError::UnspecifiedRowsPerImage
            }
            TransferError::InvalidSampleCount { sample_count } => {
                CopyCommandError::InvalidSampleCount { sample_count }
            }
            TransferError::CopyAspectNotOne => CopyCommandError::CopyAspectNotOne,
            TransferError::UnalignedBufferOffset(offset) => {
                CopyCommandError::UnalignedBufferOffset(offset)
            }
            TransferError::UnalignedBytesPerRow {
                bytes_per_row,
                alignment,
            } => CopyCommandError::UnalignedBytesPerRow {
                bytes_per_row,
                alignment,
            },
            TransferError::BufferStartOffsetOverrun {
                start_offset,
                buffer_size,
                side,
            } => CopyCommandError::BufferStartOffsetOverrun {
                start_offset,
                buffer_size,
                side,
            },
            TransferError::BufferEndOffsetOverrun {
                start_offset,
                size,
                buffer_size,
                side,
            } => CopyCommandError::BufferEndOffsetOverrun {
                start_offset,
                size,
                buffer_size,
                side,
            },
            TransferError::CopyFromForbiddenTextureFormat(format) => {
                CopyCommandError::CopyFromForbiddenTextureFormat(format)
            }
            TransferError::CopyFromForbiddenTextureFormatAspect { format, aspect } => {
                CopyCommandError::CopyFromForbiddenTextureFormatAspect { format, aspect }
            }
            TransferError::CopyToForbiddenTextureFormat(format) => {
                CopyCommandError::CopyToForbiddenTextureFormat(format)
            }
            TransferError::CopyToForbiddenTextureFormatAspect { format, aspect } => {
                CopyCommandError::CopyToForbiddenTextureFormatAspect { format, aspect }
            }
        }
    }
}

/// Returns `Ok(())` when `usage` contains `required`, else a
/// [`CopyCommandError::MissingBufferUsage`] for `side`.
fn check_buffer_usage(
    usage: BufferUsages,
    side: CopySide,
    required: BufferUsages,
) -> Result<(), CopyCommandError> {
    if usage.contains(required) {
        Ok(())
    } else {
        Err(CopyCommandError::MissingBufferUsage {
            side,
            actual: usage,
            expected: required,
        })
    }
}

/// Returns `Ok(())` when `texture.usage` contains `required`, else a
/// [`CopyCommandError::MissingTextureUsage`] for `side`.
fn check_texture_usage(
    texture: &TextureDescriptor,
    side: CopySide,
    required: TextureUsages,
) -> Result<(), CopyCommandError> {
    if texture.usage.contains(required) {
        Ok(())
    } else {
        Err(CopyCommandError::MissingTextureUsage {
            side,
            actual: texture.usage,
            expected: required,
        })
    }
}

/// The `copy_format` closure from upstream `copy_texture_to_texture`.
///
/// Returns `(format, format_with_srgb_removed)`:
///
/// * for an explicit plane aspect, the plane's aspect-specific format is used
///   as both values (multi-planar formats have no sRGB variants);
/// * otherwise the first value is the original format and the second has any
///   sRGB suffix removed.
///
/// Upstream `expect`s that `aspect_specific_format` succeeds for a plane
/// aspect because `validate_texture_copy_range` already rejected invalid
/// aspects. This port returns [`CopyCommandError::InvalidTextureAspect`]
/// instead of panicking; the command validator never reaches that branch.
fn copy_format(
    format: TextureFormat,
    aspect: TextureAspect,
) -> Result<(TextureFormat, TextureFormat), CopyCommandError> {
    match aspect.to_plane() {
        Some(_) => match format.aspect_specific_format(aspect) {
            Some(plane_format) => Ok((plane_format, plane_format)),
            None => Err(CopyCommandError::InvalidTextureAspect { format, aspect }),
        },
        None => Ok((format, format.remove_srgb_suffix())),
    }
}

/// Validate a WebGPU `copyBufferToBuffer` command's host-independent checks.
///
/// This is the body of upstream `copy_buffer_to_buffer` (~1102-1258) without
/// the same-device, resource-state, memory-init and HAL work. See the module
/// documentation for the exact check order and error payloads.
///
/// * `same_buffer` models `src_buffer.is_equal(dst_buffer)` and is checked
///   first;
/// * `size: None` means "from `src_offset` to the end of the source buffer",
///   exactly like upstream's `size: Option<BufferAddress>` (WebGPU's
///   `copyBufferToBuffer` default); `Some(size)` is an explicit copy size;
/// * `ctx` supplies the downlevel flags used by the index-buffer usage check.
///
/// A zero-size copy still runs every check and returns `Ok(())` only if they
/// all pass.
pub fn validate_buffer_to_buffer(
    src: &BufferInfo,
    src_offset: BufferAddress,
    dst: &BufferInfo,
    dst_offset: BufferAddress,
    size: Option<BufferAddress>,
    same_buffer: bool,
    ctx: &CopyCommandContext,
) -> Result<(), CopyCommandError> {
    // 1. Upstream `src_buffer.is_equal(dst_buffer)`.
    if same_buffer {
        return Err(CopyCommandError::SameSourceDestinationBuffer);
    }

    // Upstream `same_device` checks, then `try_raw` lookups and the source
    // `check_usage(COPY_SRC)`; no host-independent counterpart for the former.

    // 2. Source buffer usage.
    check_buffer_usage(src.usage, CopySide::Src, BufferUsages::COPY_SRC)?;

    // 3. Destination buffer usage (upstream checks it after the source usage).
    check_buffer_usage(dst.usage, CopySide::Dst, BufferUsages::COPY_DST)?;

    // 4. Source start offset overrun. Upstream writes this before the `size`
    //    default is chosen, and compares strictly greater.
    if src_offset > src.size {
        return Err(CopyCommandError::BufferStartOffsetOverrun {
            start_offset: src_offset,
            buffer_size: src.size,
            side: CopySide::Src,
        });
    }

    // 5. `size` defaults to the rest of the source buffer.
    let size = match size {
        Some(size) => size,
        None => src.size - src_offset,
    };

    // 6. Copy size alignment.
    if !is_multiple_of(size, COPY_BUFFER_ALIGNMENT) {
        return Err(CopyCommandError::UnalignedCopySize(size));
    }

    // 7. Source offset alignment.
    if !is_multiple_of(src_offset, COPY_BUFFER_ALIGNMENT) {
        return Err(CopyCommandError::UnalignedBufferOffset(src_offset));
    }

    // 8. Destination offset alignment.
    if !is_multiple_of(dst_offset, COPY_BUFFER_ALIGNMENT) {
        return Err(CopyCommandError::UnalignedBufferOffset(dst_offset));
    }

    // 9. Index-buffer usage restriction. Without UNRESTRICTED_INDEX_BUFFER an
    //    INDEX buffer may not be copied to or from a buffer that also carries
    //    VERTEX, UNIFORM, INDIRECT or STORAGE usage.
    if !ctx
        .downlevel
        .contains(DownlevelFlags::UNRESTRICTED_INDEX_BUFFER)
        && (src.usage.contains(BufferUsages::INDEX)
            || dst.usage.contains(BufferUsages::INDEX))
    {
        let forbidden_usages = BufferUsages::VERTEX
            .union(BufferUsages::UNIFORM)
            .union(BufferUsages::INDIRECT)
            .union(BufferUsages::STORAGE);
        if src.usage.intersects(forbidden_usages) || dst.usage.intersects(forbidden_usages) {
            return Err(CopyCommandError::MissingDownlevelFlags(
                DownlevelFlags::UNRESTRICTED_INDEX_BUFFER,
            ));
        }
    }

    // 10. Source end overrun. The earlier start check makes the subtraction
    //     safe (and the comparison itself is overflow-safe).
    if size > src.size - src_offset {
        return Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: src_offset,
            size,
            buffer_size: src.size,
            side: CopySide::Src,
        });
    }

    // 11. Destination start overrun.
    if dst_offset > dst.size {
        return Err(CopyCommandError::BufferStartOffsetOverrun {
            start_offset: dst_offset,
            buffer_size: dst.size,
            side: CopySide::Dst,
        });
    }

    // 12. Destination end overrun.
    if size > dst.size - dst_offset {
        return Err(CopyCommandError::BufferEndOffsetOverrun {
            start_offset: dst_offset,
            size,
            buffer_size: dst.size,
            side: CopySide::Dst,
        });
    }

    // 13. Upstream returns early for a zero-sized copy after all parameter
    //     validation (and before memory-init/barrier/HAL work). There are no
    //     side effects here, so `Ok(())` expresses the same accepted no-op.
    Ok(())
}

/// Validate a WebGPU `copyBufferToTexture` command's host-independent checks.
///
/// This is the body of upstream `copy_buffer_to_texture` (~1260-1380):
/// texture copy range, buffer/texture usages, destination depth/stencil format
/// restriction, texture-buffer-copy rules (`validate_texture_buffer_copy`),
/// linear texture data and the depth-copy downlevel flag. See the module
/// documentation for the exact order.
///
/// A zero-sized copy still runs every check and returns `Ok(())` only if they
/// all pass.
pub fn validate_buffer_to_texture(
    buffer: &BufferInfo,
    layout: &TexelCopyBufferLayout,
    texture: &TextureDescriptor,
    destination: &TexelCopyTextureInfo,
    copy_size: &Extent3d,
    ctx: &CopyCommandContext,
) -> Result<(), CopyCommandError> {
    // 1. Destination texture copy range: aspect, mip level, bounds and
    //    block alignment. Upstream runs this before any usage check.
    validate_texture_copy_range(destination, texture, CopySide::Dst, copy_size)?;

    // 2. Source buffer usage.
    check_buffer_usage(buffer.usage, CopySide::Src, BufferUsages::COPY_SRC)?;

    // 3. Destination texture usage (after the source buffer usage, as
    //    upstream: `try_raw` for the buffer and `check_usage` for the texture
    //    interleave here, but no other validation does).
    check_texture_usage(texture, CopySide::Dst, TextureUsages::COPY_DST)?;

    // 4. Destination depth/stencil format restriction.
    validate_texture_copy_dst_format(texture.format, destination.aspect)?;

    // 5. Texture-buffer-copy rules: no multisampling, exactly one aspect,
    //    buffer-offset alignment and `bytes_per_row` alignment. Upstream
    //    passes the destination range's aspect mask; this port's helper
    //    recomputes it from the format and the requested aspect, which is
    //    equivalent for every format.
    validate_texture_buffer_copy(
        texture.format,
        destination.aspect,
        texture.sample_count,
        layout,
        true, // alignment required for the buffer offset
        ctx.features,
    )?;

    // 6. Validating linear texture data: `bytes_per_row`/`rows_per_image`
    //    minima and "must be specified" rules, block-aligned copy size and
    //    source buffer bounds.
    validate_linear_texture_data(
        layout,
        texture.format,
        destination.aspect,
        buffer.size,
        CopySide::Src,
        copy_size,
    )?;

    // 7. Depth/stencil buffer-to-texture copies require
    //    DEPTH_TEXTURE_AND_BUFFER_COPIES. This runs after the layout/bounds
    //    checks and before the zero-size early return.
    if texture.format.is_depth_stencil_format() && !ctx.depth_texture_and_buffer_copies {
        return Err(CopyCommandError::MissingDepthTextureAndBufferCopies);
    }

    // 8. Upstream returns early for a zero-sized copy after all parameter
    //    validation. Every check above already ran; there are no side effects
    //    to skip in this port.
    Ok(())
}

/// Validate a WebGPU `copyTextureToBuffer` command's host-independent checks.
///
/// This is the body of upstream `copy_texture_to_buffer` (~1382-1508):
/// texture copy range, source texture usage, source depth/stencil format
/// restriction, texture-buffer-copy rules, linear texture data, the depth-copy
/// downlevel flag and (last) the destination buffer usage. See the module
/// documentation for the exact order.
///
/// A zero-sized copy still runs every check and returns `Ok(())` only if they
/// all pass.
pub fn validate_texture_to_buffer(
    texture: &TextureDescriptor,
    source: &TexelCopyTextureInfo,
    layout: &TexelCopyBufferLayout,
    buffer: &BufferInfo,
    copy_size: &Extent3d,
    ctx: &CopyCommandContext,
) -> Result<(), CopyCommandError> {
    // 1. Source texture copy range: aspect, mip level, bounds and block
    //    alignment. Upstream runs this before any usage check.
    validate_texture_copy_range(source, texture, CopySide::Src, copy_size)?;

    // 2. Source texture usage.
    check_texture_usage(texture, CopySide::Src, TextureUsages::COPY_SRC)?;

    // 3. Upstream repeats `source.mip_level >= mip_level_count` here and
    //    reports `InvalidMipLevel { requested, count }`. Step 1's
    //    `validate_texture_copy_range` already rejects that input with
    //    `InvalidTextureMipLevel`, so the check is unreachable and omitted.

    // 4. Source depth/stencil format restriction.
    validate_texture_copy_src_format(texture.format, source.aspect)?;

    // 5. Texture-buffer-copy rules.
    validate_texture_buffer_copy(
        texture.format,
        source.aspect,
        texture.sample_count,
        layout,
        true, // alignment required for the buffer offset
        ctx.features,
    )?;

    // 6. Validating linear texture data against the destination buffer.
    validate_linear_texture_data(
        layout,
        texture.format,
        source.aspect,
        buffer.size,
        CopySide::Dst,
        copy_size,
    )?;

    // 7. Depth/stencil texture-to-buffer copies require
    //    DEPTH_TEXTURE_AND_BUFFER_COPIES. Upstream checks this *before* the
    //    destination buffer usage; the order is preserved here.
    if texture.format.is_depth_stencil_format() && !ctx.depth_texture_and_buffer_copies {
        return Err(CopyCommandError::MissingDepthTextureAndBufferCopies);
    }

    // 8. Destination buffer usage. Upstream performs `try_raw` on the buffer
    //    before this check; no host-independent counterpart.
    check_buffer_usage(buffer.usage, CopySide::Dst, BufferUsages::COPY_DST)?;

    // 9. Upstream returns early for a zero-sized copy after all parameter
    //    validation; there are no side effects to skip in this port.
    Ok(())
}

/// Validate a WebGPU `copyTextureToTexture` command's host-independent checks.
///
/// This is the body of upstream `copy_texture_to_texture` (~1510-1734):
/// source and destination texture copy ranges, format copy-compatibility,
/// same-texture overlap, depth/stencil aspect completeness, sample-count
/// equality, source and destination texture usages. See the module
/// documentation for the exact order.
///
/// * `same_texture` models `Arc::as_ptr(src_texture) == Arc::as_ptr(dst_texture)`
///   and enables [`validate_copy_within_same_texture`]; callers must pass the
///   same descriptor for both textures when it is `true`.
/// * No context is taken because upstream reads no feature or downlevel flag
///   in this validation (its only device use is `same_device`).
///
/// A zero-sized copy still runs every check and returns `Ok(())` only if they
/// all pass.
pub fn validate_texture_to_texture(
    src_texture: &TextureDescriptor,
    src_view: &TexelCopyTextureInfo,
    dst_texture: &TextureDescriptor,
    dst_view: &TexelCopyTextureInfo,
    copy_size: &Extent3d,
    same_texture: bool,
) -> Result<(), CopyCommandError> {
    // 1. Source texture copy range.
    let src_range = validate_texture_copy_range(src_view, src_texture, CopySide::Src, copy_size)?;

    // 2. Destination texture copy range.
    let _dst_range =
        validate_texture_copy_range(dst_view, dst_texture, CopySide::Dst, copy_size)?;

    // 3. Copy-compatible formats. Explicit plane aspects compare the plane's
    //    format; other copies compare formats modulo the sRGB suffix.
    let (src_format, src_format_no_srgb) = copy_format(src_texture.format, src_view.aspect)?;
    let (dst_format, dst_format_no_srgb) = copy_format(dst_texture.format, dst_view.aspect)?;
    if src_format_no_srgb != dst_format_no_srgb {
        let src_multi_planar = match src_view.aspect.to_plane() {
            Some(plane) => Some((src_texture.format, plane)),
            None => None,
        };
        let dst_multi_planar = match dst_view.aspect.to_plane() {
            Some(plane) => Some((dst_texture.format, plane)),
            None => None,
        };
        return Err(CopyCommandError::TextureFormatsNotCopyCompatible {
            src_format,
            dst_format,
            src_multi_planar,
            dst_multi_planar,
        });
    }

    // 4. Same-texture overlap. Upstream runs this after the format check and
    //    before the depth/stencil aspect and sample-count checks.
    if same_texture {
        validate_copy_within_same_texture(
            src_view,
            dst_view,
            src_texture.format,
            src_range.array_layer_count,
        )?;
    }

    // 5. Copy source aspects must refer to all aspects of a depth/stencil
    //    source format. For a combined depth/stencil format this means the
    //    `All` aspect; for a single-aspect format both `All` and the matching
    //    specific aspect select every aspect.
    let src_texture_aspects = FormatAspects::from_format(src_texture.format);
    let src_view_aspects = FormatAspects::new(src_texture.format, src_view.aspect);
    if src_texture.format.is_depth_stencil_format() && src_view_aspects != src_texture_aspects {
        return Err(CopyCommandError::CopySrcMissingAspects);
    }

    // 6. The same check for a depth/stencil destination format.
    let dst_texture_aspects = FormatAspects::from_format(dst_texture.format);
    let dst_view_aspects = FormatAspects::new(dst_texture.format, dst_view.aspect);
    if dst_texture.format.is_depth_stencil_format() && dst_view_aspects != dst_texture_aspects {
        return Err(CopyCommandError::CopyDstMissingAspects);
    }

    // 7. Sample counts must be equal. Multisampled texture-to-texture copies
    //    are allowed when both sides have the same count (the copy-range
    //    validation has already required a full-extent X/Y copy for them).
    if src_texture.sample_count != dst_texture.sample_count {
        return Err(CopyCommandError::SampleCountNotEqual {
            src_sample_count: src_texture.sample_count,
            dst_sample_count: dst_texture.sample_count,
        });
    }

    // 8. Source texture usage.
    check_texture_usage(src_texture, CopySide::Src, TextureUsages::COPY_SRC)?;

    // 9. Destination texture usage.
    check_texture_usage(dst_texture, CopySide::Dst, TextureUsages::COPY_DST)?;

    // 10. Upstream returns early for a zero-sized copy after all parameter
    //     validation; there are no side effects to skip in this port.
    Ok(())
}

/// Validate whether two copy ranges within the same texture overlap.
///
/// Port of upstream `validate_copy_within_same_texture` (~663-695). It
/// implements the WebGPU requirement that the sets of subresources selected by
/// the source and destination copies be disjoint. Both ranges are assumed to
/// have already passed [`validate_texture_copy_range`]; this helper does not
/// revalidate aspects or mip levels.
///
/// Returns `Ok(())` when:
///
/// 1. the aspect masks (`FormatAspects::new(format, aspect)`) are disjoint;
/// 2. the layer ranges do not overlap:
///    `src.origin.z >= dst.origin.z + array_layer_count` or
///    `dst.origin.z >= src.origin.z + array_layer_count`;
/// 3. the mip levels differ.
///
/// Otherwise returns [`CopyCommandError::InvalidCopyWithinSameTexture`] with
/// the raw `TextureAspect`s (not masks), both z origins and
/// `array_layer_count`.
///
/// `array_layer_count` is the source range's `array_layer_count` from
/// [`validate_texture_copy_range`]: the copy depth for D2, and 1 for D1/D3.
/// The z-range sums use `saturating_add`; for validated ranges the sum fits in
/// `u32` and the result is identical to upstream's `+`.
pub fn validate_copy_within_same_texture(
    src: &TexelCopyTextureInfo,
    dst: &TexelCopyTextureInfo,
    format: TextureFormat,
    array_layer_count: u32,
) -> Result<(), CopyCommandError> {
    // 1. Copying between disjoint aspects is allowed.
    let src_aspects = FormatAspects::new(format, src.aspect);
    let dst_aspects = FormatAspects::new(format, dst.aspect);
    if !src_aspects.intersects(dst_aspects) {
        return Ok(());
    }

    // 2. Copying between non-overlapping layer ranges is allowed.
    //    `saturating_add` is equal to upstream's `+` for ranges already
    //    validated by `validate_texture_copy_range`, and total otherwise.
    let src_layer_end = src.origin.z.saturating_add(array_layer_count);
    let dst_layer_end = dst.origin.z.saturating_add(array_layer_count);
    if src.origin.z >= dst_layer_end || dst.origin.z >= src_layer_end {
        return Ok(());
    }

    // 3. Copying between different mip levels is allowed.
    if src.mip_level != dst.mip_level {
        return Ok(());
    }

    // 4. Same aspects, overlapping layer ranges and the same mip level.
    Err(CopyCommandError::InvalidCopyWithinSameTexture {
        src_aspects: src.aspect,
        dst_aspects: dst.aspect,
        src_origin_z: src.origin.z,
        dst_origin_z: dst.origin.z,
        array_layer_count,
    })
}
