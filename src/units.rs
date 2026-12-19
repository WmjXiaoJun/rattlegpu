//! Shared scalar aliases and checked arithmetic helpers.
//!
//! These mirror the constants and small helpers that wgpu uses in its
//! host-independent validation code. They are deliberately written as ordinary
//! Rust so that the same source is accepted by Rattle's Rust dialect.

/// Integral type used for buffer offsets and sizes.
pub type BufferAddress = u64;

/// Buffer-texture copies must have `bytes_per_row` aligned to this number,
/// unless the unrestricted-bytes-per-row feature is enabled.
pub const COPY_BYTES_PER_ROW_ALIGNMENT: u32 = 256;

/// Buffer-to-buffer copies, clears and buffer mappings use this alignment.
pub const COPY_BUFFER_ALIGNMENT: u64 = 4;

/// Storage buffer binding sizes must be multiples of this value.
pub const STORAGE_BINDING_SIZE_ALIGNMENT: u32 = 4;

/// GPU backends support at most this many mip levels.
pub const MAX_MIP_LEVELS: u32 = 16;

/// Returns `true` when `value` is an exact multiple of `multiple`.
///
/// This mirrors `u64::is_multiple_of`, including the zero-divisor case:
/// `is_multiple_of(0, 0)` is `true` and no other value is a multiple of zero.
/// (A zero alignment limit is degenerate, but matching upstream keeps the
/// offset-alignment predicate exact.)
pub fn is_multiple_of(value: u64, multiple: u64) -> bool {
    if multiple == 0 {
        value == 0
    } else {
        value % multiple == 0
    }
}

/// Rounds `value` up to the next multiple of `alignment`.
///
/// Callers pass power-of-two alignments already validated as non-zero. The
/// addition saturates instead of panicking at the very top of the `u64`
/// range; for every value that fits a buffer address in this port's
/// validation domain, the result is the ordinary rounded-up value.
pub fn align_to(value: u64, alignment: u64) -> u64 {
    value.saturating_add(alignment - 1) & !(alignment - 1)
}

/// Ceiling division for non-negative values. `divisor` must be non-zero.
pub fn div_ceil_u64(value: u64, divisor: u64) -> u64 {
    value / divisor + if value % divisor == 0 { 0 } else { 1 }
}

/// `value >> amount`, but yielding zero for shifts of 32 or more.
///
/// Rust's `>>` is not defined for out-of-range shifts, and the upstream
/// `unbounded_shr` is not available in every Rust dialect target. We use this
/// explicit helper so the result is total for every `u32` `amount`.
pub fn shr_u32(value: u32, amount: u32) -> u32 {
    if amount >= 32 { 0 } else { value >> amount }
}
