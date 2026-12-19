//! Uniform and storage buffer binding validation.
//!
//! This module ports the descriptor-independent part of wgpu-core's
//! `create_buffer_binding` (`wgpu-core/src/device/resource.rs`), together with
//! `buffer_binding_type_alignment` from `binding_model.rs`.
//!
//! # Check ordering
//!
//! Upstream performs the checks in a specific order, and callers depend on the
//! first error for a given invalid bind group. [`validate_buffer_binding`]
//! follows it exactly:
//!
//! 1. **Offset alignment** against `min_uniform_buffer_offset_alignment` or
//!    `min_storage_buffer_offset_alignment`. This happens before the buffer
//!    usage check.
//! 2. **Required buffer usage**: `UNIFORM` for a uniform binding, `STORAGE`
//!    for a storage binding (either read-only or read-write).
//! 3. **Explicit zero size**: `size == Some(0)` is
//!    [`CreateBindGroupError::BindingZeroSize`], reported before any range
//!    resolution.
//! 4. **Range resolution**, mirroring `Buffer::resolve_binding_size`:
//!    * `Some(size)` uses checked addition; an overflow or an end past
//!      `buffer_size` is [`CreateBindGroupError::BindingRangeTooLarge`];
//!    * `None` means "the rest of the buffer": an offset greater than
//!      `buffer_size` is
//!      [`CreateBindGroupError::BindingOffsetTooLarge`], and an offset equal
//!      to `buffer_size` is
//!      [`CreateBindGroupError::BindingOffsetEqualsSize`]. (Upstream obtains
//!      the latter because its resolved size type is `NonZeroU64`; here it is
//!      an explicit check.)
//! 5. **Storage size alignment**: a storage binding's effective size must be a
//!    multiple of `STORAGE_BINDING_SIZE_ALIGNMENT` (4).
//! 6. **Binding size limit**: the effective size must not exceed
//!    `max_uniform_buffer_binding_size` or `max_storage_buffer_binding_size`.
//! 7. **Minimum binding size**: when `min_binding_size` is `Some(min)` and
//!    `min > effective`, [`CreateBindGroupError::BindingSizeTooSmall`]; when
//!    it is `None` and the effective size is zero
//!    (`BindingZeroSize`). In the latter case the zero size is defensive:
//!    step 3 and step 4 already reject every way a zero effective size could
//!    arise.
//!
//! The returned `Ok` value is the resolved effective binding size in bytes.
//!
//! Note on `min_binding_size`: upstream uses `Option<NonZeroU64>`, so `Some(0)`
//! cannot be represented there. This port accepts `Option<u64>`; `Some(0)` is
//! treated as a present (trivially satisfied) minimum of zero, not as `None`.

use crate::flags::BufferUsages;
use crate::limits::Limits;
use crate::units::{is_multiple_of, STORAGE_BINDING_SIZE_ALIGNMENT};

/// The type of a buffer binding's layout entry.
///
/// Mirrors `wgpu_types::BufferBindingType`. `Storage` records whether the
/// binding is read-only, though both storage flavours have the same usage,
/// alignment and size rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferBindingType {
    Uniform,
    Storage { read_only: bool },
}

/// An error from [`validate_buffer_binding`].
///
/// The variants mirror the buffer-binding subset of
/// `wgpu_core::binding_model::CreateBindGroupError`, with `BindingError`'s
/// range errors folded in and upstream's resource identifiers replaced by the
/// plain sizes/offsets that caused them. `MissingBufferUsage` names the
/// required and provided usage sets rather than an error-ident string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CreateBindGroupError {
    /// The buffer lacks the usage required by the binding type. `required` is
    /// `UNIFORM` or `STORAGE`; `provided` is the buffer's full usage set.
    MissingBufferUsage {
        required: BufferUsages,
        provided: BufferUsages,
    },
    /// The binding offset is not aligned to the applicable
    /// `min_*_buffer_offset_alignment`.
    UnalignedBufferOffset {
        offset: u64,
        limit_name: &'static str,
        alignment: u32,
    },
    /// An explicit binding size of zero was requested.
    BindingZeroSize,
    /// The requested range overflows or extends past the end of the buffer.
    BindingRangeTooLarge {
        offset: u64,
        binding_size: u64,
        buffer_size: u64,
    },
    /// The binding offset equals the buffer size, which is not allowed for
    /// uniform/storage bindings.
    BindingOffsetEqualsSize { offset: u64, buffer_size: u64 },
    /// The binding offset is greater than the buffer size.
    BindingOffsetTooLarge { offset: u64, buffer_size: u64 },
    /// A storage binding's effective size is not a multiple of
    /// `STORAGE_BINDING_SIZE_ALIGNMENT` (4).
    UnalignedEffectiveBufferBindingSizeForStorage { size: u64, alignment: u32 },
    /// The effective binding size exceeds the `max_*_buffer_binding_size`
    /// limit. `binding` is the caller-supplied binding index.
    BufferRangeTooLarge { binding: u32, given: u64, limit: u64 },
    /// The effective binding size is smaller than the declared
    /// `min_binding_size`.
    BindingSizeTooSmall { actual: u64, min: u64 },
}

/// The required offset alignment and its limit name for a buffer binding type.
///
/// Mirrors upstream's `binding_model::buffer_binding_type_alignment`: uniform
/// bindings use `min_uniform_buffer_offset_alignment`, storage bindings use
/// `min_storage_buffer_offset_alignment`.
pub fn buffer_binding_type_alignment(
    limits: &Limits,
    binding_type: BufferBindingType,
) -> (u32, &'static str) {
    match binding_type {
        BufferBindingType::Uniform => (
            limits.min_uniform_buffer_offset_alignment,
            "min_uniform_buffer_offset_alignment",
        ),
        BufferBindingType::Storage { .. } => (
            limits.min_storage_buffer_offset_alignment,
            "min_storage_buffer_offset_alignment",
        ),
    }
}

/// Validate a uniform or storage buffer binding and return its effective size.
///
/// Parameters are the plain data that upstream reads from the buffer, the
/// bind-group entry and the device limits:
///
/// * `buffer_size` and `buffer_usage` describe the buffer being bound;
/// * `offset` and `size` are the binding's requested offset and optional size
///   (`None` means the remainder of the buffer);
/// * `binding_type` selects uniform or storage rules;
/// * `min_binding_size` is the layout's declared minimum, if any;
/// * `limits` supplies alignments and the maximum binding size;
/// * `binding_index` is echoed in [`CreateBindGroupError::BufferRangeTooLarge`].
///
/// The checks and their order are documented at the module level and follow
/// upstream `create_buffer_binding`. On success the resolved effective binding
/// size is returned.
pub fn validate_buffer_binding(
    buffer_size: u64,
    buffer_usage: BufferUsages,
    offset: u64,
    size: Option<u64>,
    binding_type: BufferBindingType,
    min_binding_size: Option<u64>,
    limits: &Limits,
    binding_index: u32,
) -> Result<u64, CreateBindGroupError> {
    let (required_usage, range_limit) = match binding_type {
        BufferBindingType::Uniform => (
            BufferUsages::UNIFORM,
            limits.max_uniform_buffer_binding_size,
        ),
        BufferBindingType::Storage { .. } => (
            BufferUsages::STORAGE,
            limits.max_storage_buffer_binding_size,
        ),
    };

    // 1. Offset alignment is checked before usage, as upstream does.
    let (alignment, limit_name) = buffer_binding_type_alignment(limits, binding_type);
    if !is_multiple_of(offset, alignment as u64) {
        return Err(CreateBindGroupError::UnalignedBufferOffset {
            offset,
            limit_name,
            alignment,
        });
    }

    // 2. The buffer must carry the usage required by the binding type.
    if !buffer_usage.contains(required_usage) {
        return Err(CreateBindGroupError::MissingBufferUsage {
            required: required_usage,
            provided: buffer_usage,
        });
    }

    // 3. An explicit zero-size request is reported before range resolution.
    if size == Some(0) {
        return Err(CreateBindGroupError::BindingZeroSize);
    }

    // 4. Resolve the range, mirroring Buffer::resolve_binding_size.
    let bind_size: u64 = match size {
        Some(requested) => match offset.checked_add(requested) {
            Some(end) => {
                if end <= buffer_size {
                    requested
                } else {
                    return Err(CreateBindGroupError::BindingRangeTooLarge {
                        offset,
                        binding_size: requested,
                        buffer_size,
                    });
                }
            }
            None => {
                return Err(CreateBindGroupError::BindingRangeTooLarge {
                    offset,
                    binding_size: requested,
                    buffer_size,
                });
            }
        },
        None => {
            if offset > buffer_size {
                return Err(CreateBindGroupError::BindingOffsetTooLarge {
                    offset,
                    buffer_size,
                });
            }
            if offset == buffer_size {
                return Err(CreateBindGroupError::BindingOffsetEqualsSize {
                    offset,
                    buffer_size,
                });
            }
            buffer_size - offset
        }
    };

    // 5. Storage bindings require an effective size aligned to 4 bytes.
    if matches!(binding_type, BufferBindingType::Storage { .. })
        && !is_multiple_of(bind_size, STORAGE_BINDING_SIZE_ALIGNMENT as u64)
    {
        return Err(
            CreateBindGroupError::UnalignedEffectiveBufferBindingSizeForStorage {
                size: bind_size,
                alignment: STORAGE_BINDING_SIZE_ALIGNMENT,
            },
        );
    }

    // 6. The effective size must fit the binding size limit.
    if bind_size > range_limit {
        return Err(CreateBindGroupError::BufferRangeTooLarge {
            binding: binding_index,
            given: bind_size,
            limit: range_limit,
        });
    }

    // 7. Minimum binding size, then the defensive late-size zero check.
    match min_binding_size {
        Some(min) => {
            if min > bind_size {
                return Err(CreateBindGroupError::BindingSizeTooSmall {
                    actual: bind_size,
                    min,
                });
            }
        }
        None => {
            if bind_size == 0 {
                return Err(CreateBindGroupError::BindingZeroSize);
            }
        }
    }

    Ok(bind_size)
}
