//! Buffer descriptor validation.
//!
//! This module ports the descriptor checks from wgpu-core's
//! `Device::create_buffer_inner` (up to the point where the HAL buffer is
//! created). The checks run in the same order as upstream:
//!
//! 1. `size` must not exceed `max_buffer_size`;
//! 2. `BLAS_INPUT`/`TLAS_INPUT` require at least one of the two features in
//!    `Features::ACCELERATION_STRUCTURES_ANY` (upstream `require_acceleration_structures`);
//! 3. `INDEX` mixed with `VERTEX`, `UNIFORM`, `INDIRECT` or `STORAGE` requires
//!    `DownlevelFlags::UNRESTRICTED_INDEX_BUFFER`;
//! 4. `usage` must be non-empty and contain only known bits;
//! 5. without `Features::MAPPABLE_PRIMARY_BUFFERS`, `MAP_WRITE` may only be
//!    combined with `COPY_SRC` and `MAP_READ` only with `COPY_DST`;
//! 6. `INDIRECT` requires `DownlevelFlags::INDIRECT_EXECUTION`;
//! 7. `mapped_at_creation` buffers need a size aligned to
//!    `COPY_BUFFER_ALIGNMENT` (4 bytes).
//!
//! The remaining `create_buffer_inner` work (mapping internal usages, zeroing
//! and the HAL allocation) is not part of this host-independent slice.

use crate::flags::{BufferUsages, DownlevelFlags, Features};
use crate::limits::Limits;
use crate::units::{align_to, is_multiple_of, COPY_BUFFER_ALIGNMENT};

/// A buffer descriptor without a label.
///
/// The fields match `wgpu_types::BufferDescriptor` apart from `label`, which
/// is irrelevant to validation and omitted so the descriptor is
/// lifetime-free.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferDescriptor {
    pub size: u64,
    pub usage: BufferUsages,
    pub mapped_at_creation: bool,
}

/// Everything [`validate_buffer_descriptor`] needs beyond the descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferValidationContext {
    pub limits: Limits,
    pub features: Features,
    pub downlevel: DownlevelFlags,
}

/// An error from [`validate_buffer_descriptor`].
///
/// Mirrors the validation-relevant subset of
/// `wgpu_core::resource::CreateBufferError`. `MissingFeatures` and
/// `MissingDownlevelFlags` carry the missing flag bits (upstream wraps a
/// single required flag in its own error type).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CreateBufferError {
    /// `size` exceeds `limits.max_buffer_size`.
    MaxBufferSize { requested: u64, maximum: u64 },
    /// A required device feature is not enabled.
    MissingFeatures(Features),
    /// A required downlevel flag is not available.
    MissingDownlevelFlags(DownlevelFlags),
    /// `usage` was empty or contained unknown bits.
    InvalidUsage(BufferUsages),
    /// `MAP_READ`/`MAP_WRITE` was combined with a usage that is not the
    /// matching copy usage, without `MAPPABLE_PRIMARY_BUFFERS`.
    UsageMismatch(BufferUsages),
    /// A buffer mapped at creation has a size not aligned to
    /// `COPY_BUFFER_ALIGNMENT`.
    UnalignedSize,
}

/// Validate a buffer descriptor.
///
/// Implements the upstream `create_buffer_inner` descriptor checks in order;
/// the first failing check determines the returned error. See the module
/// documentation for the ordering. Note that in particular the
/// `BLAS`/`TLAS` feature and `INDEX` downlevel checks precede the invalid-usage
/// check, and the `INDIRECT` downlevel check precedes the
/// `mapped_at_creation` alignment check, exactly as upstream.
pub fn validate_buffer_descriptor(
    desc: &BufferDescriptor,
    ctx: &BufferValidationContext,
) -> Result<(), CreateBufferError> {
    // 1. Size limit.
    if desc.size > ctx.limits.max_buffer_size {
        return Err(CreateBufferError::MaxBufferSize {
            requested: desc.size,
            maximum: ctx.limits.max_buffer_size,
        });
    }

    // 2. Acceleration-structure input buffers need the feature.
    if desc
        .usage
        .intersects(BufferUsages::BLAS_INPUT.union(BufferUsages::TLAS_INPUT))
    {
        // Upstream's `require_acceleration_structures` accepts either
        // EXPERIMENTAL_RAY_QUERY or EXPERIMENTAL_RAY_TRACING_PIPELINES. When
        // neither is enabled, we report both missing bits as a helpful payload.
        let accepted = Features::ACCELERATION_STRUCTURES_ANY;
        if !ctx.features.intersects(accepted) {
            return Err(CreateBufferError::MissingFeatures(
                ctx.features.missing(accepted),
            ));
        }
    }

    // 3. Mixing INDEX with other vertex/descriptor usages needs the
    //    unrestricted index buffer downlevel flag.
    if desc.usage.contains(BufferUsages::INDEX)
        && desc.usage.intersects(
            BufferUsages::VERTEX
                .union(BufferUsages::UNIFORM)
                .union(BufferUsages::INDIRECT)
                .union(BufferUsages::STORAGE),
        )
    {
        let required = DownlevelFlags::UNRESTRICTED_INDEX_BUFFER;
        if !ctx.downlevel.contains(required) {
            return Err(CreateBufferError::MissingDownlevelFlags(required));
        }
    }

    // 4. Usage must be non-empty and contain only known bits.
    if desc.usage.is_empty() || desc.usage.contains_unknown_bits() {
        return Err(CreateBufferError::InvalidUsage(desc.usage));
    }

    // 5. Without MAPPABLE_PRIMARY_BUFFERS, mapping usages may only be
    //    combined with the opposite copy usage.
    if !ctx.features.contains(Features::MAPPABLE_PRIMARY_BUFFERS) {
        let write_allowed = BufferUsages::MAP_WRITE.union(BufferUsages::COPY_SRC);
        let read_allowed = BufferUsages::MAP_READ.union(BufferUsages::COPY_DST);
        let write_mismatch =
            desc.usage.contains(BufferUsages::MAP_WRITE) && !write_allowed.contains(desc.usage);
        let read_mismatch =
            desc.usage.contains(BufferUsages::MAP_READ) && !read_allowed.contains(desc.usage);
        if write_mismatch || read_mismatch {
            return Err(CreateBufferError::UsageMismatch(desc.usage));
        }
    }

    // 6. Indirect buffers need INDIRECT_EXECUTION.
    if desc.usage.contains(BufferUsages::INDIRECT) {
        let required = DownlevelFlags::INDIRECT_EXECUTION;
        if !ctx.downlevel.contains(required) {
            return Err(CreateBufferError::MissingDownlevelFlags(required));
        }
    }

    // 7. Buffers mapped at creation must be aligned to COPY_BUFFER_ALIGNMENT.
    if desc.mapped_at_creation && !is_multiple_of(desc.size, COPY_BUFFER_ALIGNMENT) {
        return Err(CreateBufferError::UnalignedSize);
    }

    Ok(())
}

/// The allocation size wgpu requests for a validated buffer descriptor.
///
/// Mirrors the `padded_size` computation in upstream `create_buffer_inner`:
///
/// * a zero-sized buffer is padded to `COPY_BUFFER_ALIGNMENT` (4 bytes);
/// * `VERTEX`/`INDEX` buffers get a 4-byte-aligned size plus one extra 4-byte
///   block of padding (so zero-sized vertex/index bindings have a naturally
///   aligned block at the end of the buffer);
/// * every other buffer is rounded up to `COPY_BUFFER_ALIGNMENT`.
///
/// `usage` is expected to have passed [`validate_buffer_descriptor`]. The
/// additions saturate at `u64::MAX` for out-of-domain sizes, so this helper
/// never panics for any `u64`/usage pair; sizes within the limits produce the
/// same result as upstream.
pub fn padded_buffer_size(size: u64, usage: BufferUsages) -> u64 {
    if size == 0 {
        COPY_BUFFER_ALIGNMENT
    } else if usage.intersects(BufferUsages::VERTEX.union(BufferUsages::INDEX)) {
        align_to(size, COPY_BUFFER_ALIGNMENT).saturating_add(COPY_BUFFER_ALIGNMENT)
    } else {
        align_to(size, COPY_BUFFER_ALIGNMENT)
    }
}
