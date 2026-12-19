//! Rule-by-rule, boundary and ordering tests for vertex formats and
//! vertex-buffer layout validation.
//!
//! Expected values are hand-written from the pinned upstream sources (commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`):
//!
//! * `naga-types/src/lib.rs` (lines 129-299): the 46 `VertexFormat` variants,
//!   their declaration order (discriminants `0..=45`) and their `size()` table;
//! * `wgpu-types/src/vertex.rs`: `VertexStepMode`, `VertexAttribute`,
//!   `VertexBufferLayout` and `VERTEX_ALIGNMENT = 4`;
//! * `wgpu-core/src/device/resource.rs` (around lines 4790-4920): the
//!   vertex-buffer block of `create_render_pipeline_or_error_inner`.
//!
//! The format table is hard-coded rather than derived from the port, and a
//! second test checks it against the `wgpu-types` 31.0.1 dev-dependency
//! (`VertexFormat` is re-exported there from `naga-types`). The validation
//! tests use only this crate's types.
//!
//! # Upstream check order (what the ordering tests pin)
//!
//! 1. `buffers.len() > limits.max_vertex_buffers` (`None` slots count).
//! 2. For each buffer in input order (`None` skipped):
//!    a. `array_stride > limits.max_vertex_buffer_array_stride`;
//!    b. `array_stride % 4 != 0`;
//!    c. `max_stride = array_stride`, or the stride limit when the stride is 0;
//!    d. first pass over attributes: end offset `offset + size` <=
//!       `max_stride`, offset alignment `size.min(4)`, `shader_location <
//!       limits.max_vertex_attributes`, track `last_stride`;
//!    e. second pass over attributes: `offset < 0x10000000`, 64-bit feature
//!       for `Float64*`, shader-location uniqueness across **all** buffers;
//!    f. add the attribute count to the total.
//! 3. `total_attributes > limits.max_vertex_attributes`.
//!
//! Two upstream checks are only reachable under special limits:
//!
//! * `offset >= 0x10000000` is checked in the second pass, after
//!   `offset + size <= max_stride`; with the default stride limit (2048) the
//!   end check always fires first. It is reachable with a stride limit large
//!   enough for the offset to fit (e.g. `Limits::unlimited()`), and the tests
//!   below use such a context.
//! * `TooManyVertexAttributes` is retained for fidelity but is unreachable
//!   for any consistent `Limits`: all attributes need a unique
//!   `shader_location` below `max_vertex_attributes`, so there cannot be more
//!   than `max_vertex_attributes` of them. The tests below pin that
//!   precedence instead of pretending the error is reachable.

use wgpu_rattle::flags::Features;
use wgpu_rattle::limits::Limits;
use wgpu_rattle::vertex::{
    validate_vertex_buffers, validate_vertex_steps, CreateVertexStateError, VertexAttribute,
    VertexBufferLayout, VertexFormat, VertexStep, VertexStepMode, VertexValidationContext,
    VertexValidationError, VERTEX_ALIGNMENT,
};

// ===========================================================================
// Hard-coded upstream VertexFormat table
// ===========================================================================

/// `(variant, size)` in upstream `VertexFormat` declaration order. This table
/// is transcribed from `naga-types/src/lib.rs` and is intentionally not
/// derived from the port's `size()` implementation.
const UPSTREAM_FORMATS: [(VertexFormat, u64); 46] = [
    (VertexFormat::Uint8, 1),
    (VertexFormat::Uint8x2, 2),
    (VertexFormat::Uint8x4, 4),
    (VertexFormat::Sint8, 1),
    (VertexFormat::Sint8x2, 2),
    (VertexFormat::Sint8x4, 4),
    (VertexFormat::Unorm8, 1),
    (VertexFormat::Unorm8x2, 2),
    (VertexFormat::Unorm8x4, 4),
    (VertexFormat::Snorm8, 1),
    (VertexFormat::Snorm8x2, 2),
    (VertexFormat::Snorm8x4, 4),
    (VertexFormat::Uint16, 2),
    (VertexFormat::Uint16x2, 4),
    (VertexFormat::Uint16x4, 8),
    (VertexFormat::Sint16, 2),
    (VertexFormat::Sint16x2, 4),
    (VertexFormat::Sint16x4, 8),
    (VertexFormat::Unorm16, 2),
    (VertexFormat::Unorm16x2, 4),
    (VertexFormat::Unorm16x4, 8),
    (VertexFormat::Snorm16, 2),
    (VertexFormat::Snorm16x2, 4),
    (VertexFormat::Snorm16x4, 8),
    (VertexFormat::Float16, 2),
    (VertexFormat::Float16x2, 4),
    (VertexFormat::Float16x4, 8),
    (VertexFormat::Float32, 4),
    (VertexFormat::Float32x2, 8),
    (VertexFormat::Float32x3, 12),
    (VertexFormat::Float32x4, 16),
    (VertexFormat::Uint32, 4),
    (VertexFormat::Uint32x2, 8),
    (VertexFormat::Uint32x3, 12),
    (VertexFormat::Uint32x4, 16),
    (VertexFormat::Sint32, 4),
    (VertexFormat::Sint32x2, 8),
    (VertexFormat::Sint32x3, 12),
    (VertexFormat::Sint32x4, 16),
    (VertexFormat::Float64, 8),
    (VertexFormat::Float64x2, 16),
    (VertexFormat::Float64x3, 24),
    (VertexFormat::Float64x4, 32),
    (VertexFormat::Unorm10_10_10_2, 4),
    (VertexFormat::Unorm8x4Bgra, 4),
    (VertexFormat::Snorm10_10_10_2, 4),
];

/// The four `Float64*` formats and a stride that fits exactly one of them.
const FLOAT64_FORMATS: [(VertexFormat, u64); 4] = [
    (VertexFormat::Float64, 8),
    (VertexFormat::Float64x2, 16),
    (VertexFormat::Float64x3, 24),
    (VertexFormat::Float64x4, 32),
];

// ===========================================================================
// Format tests
// ===========================================================================

#[test]
fn format_table_has_46_entries_and_default_limits_are_the_expected_webgpu_defaults() {
    // Upstream `VertexFormat` has exactly 46 variants (`0..=45`).
    assert_eq!(UPSTREAM_FORMATS.len(), 46);
    let limits = Limits::defaults();
    assert_eq!(limits.max_vertex_buffers, 8);
    assert_eq!(limits.max_vertex_attributes, 16);
    assert_eq!(limits.max_vertex_buffer_array_stride, 2048);
    assert_eq!(VERTEX_ALIGNMENT, 4);
}

#[test]
fn format_sizes_and_discriminants_match_the_hard_coded_upstream_table() {
    for (index, entry) in UPSTREAM_FORMATS.iter().enumerate() {
        let format = entry.0;
        let expected_size = entry.1;
        // Declaration order == upstream `#[repr(u32)]` discriminant.
        assert_eq!(
            format as u32, index as u32,
            "discriminant/order mismatch for {:?}",
            format
        );
        assert_eq!(format.size(), expected_size, "size mismatch for {:?}", format);
        // Every upstream vertex format size is one of these eight values.
        assert!(
            [1u64, 2, 4, 8, 12, 16, 24, 32].contains(&expected_size),
            "unexpected hard-coded size {} for {:?}",
            expected_size,
            format
        );
    }
}

#[test]
fn all_formats_lists_every_variant_in_upstream_order_without_duplicates() {
    let all = VertexFormat::all_formats();
    assert_eq!(all.len(), UPSTREAM_FORMATS.len());
    for (index, format) in all.iter().enumerate() {
        assert_eq!(*format, UPSTREAM_FORMATS[index].0);
        assert_eq!(format.size(), UPSTREAM_FORMATS[index].1);
    }
    for i in 0..all.len() {
        for j in (i + 1)..all.len() {
            assert_ne!(all[i], all[j], "duplicate format at {} and {}", i, j);
        }
    }
}

#[test]
fn format_sizes_and_order_match_the_wgpu_types_oracle() {
    // `wgpu-types` 31.0.1 re-exports `naga-types::VertexFormat`; both come
    // from the same pinned upstream source as our hard-coded table.
    for (index, entry) in UPSTREAM_FORMATS.iter().enumerate() {
        let ours = entry.0;
        let upstream = upstream_format(ours);
        assert_eq!(
            upstream as u32, index as u32,
            "oracle discriminant mismatch for {:?}",
            ours
        );
        assert_eq!(
            upstream.size(),
            entry.1,
            "oracle size disagrees with hard-coded table for {:?}",
            ours
        );
        assert_eq!(
            ours.size(),
            upstream.size(),
            "port size disagrees with oracle for {:?}",
            ours
        );
    }
}

/// Exhaustive mapping to the upstream dev-dependency (no wildcard arm, so a
/// missing or renamed port variant fails to compile).
fn upstream_format(format: VertexFormat) -> wgpu_types::VertexFormat {
    match format {
        VertexFormat::Uint8 => wgpu_types::VertexFormat::Uint8,
        VertexFormat::Uint8x2 => wgpu_types::VertexFormat::Uint8x2,
        VertexFormat::Uint8x4 => wgpu_types::VertexFormat::Uint8x4,
        VertexFormat::Sint8 => wgpu_types::VertexFormat::Sint8,
        VertexFormat::Sint8x2 => wgpu_types::VertexFormat::Sint8x2,
        VertexFormat::Sint8x4 => wgpu_types::VertexFormat::Sint8x4,
        VertexFormat::Unorm8 => wgpu_types::VertexFormat::Unorm8,
        VertexFormat::Unorm8x2 => wgpu_types::VertexFormat::Unorm8x2,
        VertexFormat::Unorm8x4 => wgpu_types::VertexFormat::Unorm8x4,
        VertexFormat::Snorm8 => wgpu_types::VertexFormat::Snorm8,
        VertexFormat::Snorm8x2 => wgpu_types::VertexFormat::Snorm8x2,
        VertexFormat::Snorm8x4 => wgpu_types::VertexFormat::Snorm8x4,
        VertexFormat::Uint16 => wgpu_types::VertexFormat::Uint16,
        VertexFormat::Uint16x2 => wgpu_types::VertexFormat::Uint16x2,
        VertexFormat::Uint16x4 => wgpu_types::VertexFormat::Uint16x4,
        VertexFormat::Sint16 => wgpu_types::VertexFormat::Sint16,
        VertexFormat::Sint16x2 => wgpu_types::VertexFormat::Sint16x2,
        VertexFormat::Sint16x4 => wgpu_types::VertexFormat::Sint16x4,
        VertexFormat::Unorm16 => wgpu_types::VertexFormat::Unorm16,
        VertexFormat::Unorm16x2 => wgpu_types::VertexFormat::Unorm16x2,
        VertexFormat::Unorm16x4 => wgpu_types::VertexFormat::Unorm16x4,
        VertexFormat::Snorm16 => wgpu_types::VertexFormat::Snorm16,
        VertexFormat::Snorm16x2 => wgpu_types::VertexFormat::Snorm16x2,
        VertexFormat::Snorm16x4 => wgpu_types::VertexFormat::Snorm16x4,
        VertexFormat::Float16 => wgpu_types::VertexFormat::Float16,
        VertexFormat::Float16x2 => wgpu_types::VertexFormat::Float16x2,
        VertexFormat::Float16x4 => wgpu_types::VertexFormat::Float16x4,
        VertexFormat::Float32 => wgpu_types::VertexFormat::Float32,
        VertexFormat::Float32x2 => wgpu_types::VertexFormat::Float32x2,
        VertexFormat::Float32x3 => wgpu_types::VertexFormat::Float32x3,
        VertexFormat::Float32x4 => wgpu_types::VertexFormat::Float32x4,
        VertexFormat::Uint32 => wgpu_types::VertexFormat::Uint32,
        VertexFormat::Uint32x2 => wgpu_types::VertexFormat::Uint32x2,
        VertexFormat::Uint32x3 => wgpu_types::VertexFormat::Uint32x3,
        VertexFormat::Uint32x4 => wgpu_types::VertexFormat::Uint32x4,
        VertexFormat::Sint32 => wgpu_types::VertexFormat::Sint32,
        VertexFormat::Sint32x2 => wgpu_types::VertexFormat::Sint32x2,
        VertexFormat::Sint32x3 => wgpu_types::VertexFormat::Sint32x3,
        VertexFormat::Sint32x4 => wgpu_types::VertexFormat::Sint32x4,
        VertexFormat::Float64 => wgpu_types::VertexFormat::Float64,
        VertexFormat::Float64x2 => wgpu_types::VertexFormat::Float64x2,
        VertexFormat::Float64x3 => wgpu_types::VertexFormat::Float64x3,
        VertexFormat::Float64x4 => wgpu_types::VertexFormat::Float64x4,
        VertexFormat::Unorm10_10_10_2 => wgpu_types::VertexFormat::Unorm10_10_10_2,
        VertexFormat::Unorm8x4Bgra => wgpu_types::VertexFormat::Unorm8x4Bgra,
        VertexFormat::Snorm10_10_10_2 => wgpu_types::VertexFormat::Snorm10_10_10_2,
    }
}

#[test]
fn requires_vertex_attribute_64bit_helper_matches_the_four_float64_formats() {
    for entry in UPSTREAM_FORMATS.iter() {
        let format = entry.0;
        let expected = match format {
            VertexFormat::Float64
            | VertexFormat::Float64x2
            | VertexFormat::Float64x3
            | VertexFormat::Float64x4 => true,
            _ => false,
        };
        assert_eq!(
            format.requires_vertex_attribute_64bit(),
            expected,
            "64-bit helper mismatch for {:?}",
            format
        );
    }
}

// ===========================================================================
// Helpers
// ===========================================================================

fn default_context() -> VertexValidationContext {
    VertexValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
    }
}

fn context_with_features(features: Features) -> VertexValidationContext {
    VertexValidationContext {
        limits: Limits::defaults(),
        features,
    }
}

fn context_with_limits(limits: Limits) -> VertexValidationContext {
    VertexValidationContext {
        limits,
        features: Features::empty(),
    }
}

/// Limits that let an offset of `0x10000000` fit in a stride. All other
/// limits stay at their defaults.
fn large_stride_limits() -> Limits {
    let mut limits = Limits::defaults();
    limits.max_vertex_buffer_array_stride = 0x2000_0000;
    limits
}

fn attr(format: VertexFormat, offset: u64, shader_location: u32) -> VertexAttribute {
    VertexAttribute {
        format,
        offset,
        shader_location,
    }
}

fn layout(stride: u64, attributes: Vec<VertexAttribute>) -> VertexBufferLayout {
    layout_with_mode(stride, VertexStepMode::Vertex, attributes)
}

fn layout_with_mode(
    stride: u64,
    step_mode: VertexStepMode,
    attributes: Vec<VertexAttribute>,
) -> VertexBufferLayout {
    VertexBufferLayout {
        array_stride: stride,
        step_mode,
        attributes,
    }
}

/// A `Some(buffer)` entry, for the common `Vertex` step mode.
fn buffer(stride: u64, attributes: Vec<VertexAttribute>) -> Option<VertexBufferLayout> {
    Some(layout(stride, attributes))
}

/// Validate against the default WebGPU limits and no enabled features.
fn validate(buffers: &[Option<VertexBufferLayout>]) -> Result<(), VertexValidationError> {
    validate_vertex_buffers(buffers, &default_context())
}

// ===========================================================================
// Data model basics
// ===========================================================================

#[test]
fn default_step_mode_is_vertex_and_default_layout_is_zero_stride_empty() {
    assert_eq!(VertexStepMode::default(), VertexStepMode::Vertex);
    let default_layout = VertexBufferLayout::default();
    assert_eq!(default_layout.array_stride, 0);
    assert_eq!(default_layout.step_mode, VertexStepMode::Vertex);
    assert!(default_layout.attributes.is_empty());
    assert_eq!(validate(&[Some(default_layout)]), Ok(()));
}

#[test]
fn empty_buffer_slice_is_valid() {
    assert_eq!(validate(&[]), Ok(()));
    let steps = validate_vertex_steps(&[], &default_context()).unwrap();
    assert!(steps.is_empty());
}

#[test]
fn none_slots_are_valid_and_ignored() {
    assert_eq!(validate(&[None, None]), Ok(()));
    let buffers = [
        None,
        Some(layout(16, vec![attr(VertexFormat::Float32, 0, 0)])),
        None,
    ];
    assert_eq!(validate(&buffers), Ok(()));
    let steps = validate_vertex_steps(&buffers, &default_context()).unwrap();
    assert_eq!(steps.len(), 3);
    assert_eq!(steps[0], None);
    assert_eq!(
        steps[1],
        Some(VertexStep {
            stride: 16,
            last_stride: 4,
            mode: VertexStepMode::Vertex,
        })
    );
    assert_eq!(steps[2], None);
}

#[test]
fn empty_attributes_are_valid_for_any_aligned_stride_and_keep_the_step_mode() {
    let strides = [0u64, 4, 8, 16, 2048];
    for stride in strides {
        for mode in [VertexStepMode::Vertex, VertexStepMode::Instance] {
            let buffers = [Some(layout_with_mode(stride, mode, vec![]))];
            assert_eq!(validate(&buffers), Ok(()));
            let steps = validate_vertex_steps(&buffers, &default_context()).unwrap();
            assert_eq!(
                steps[0],
                Some(VertexStep {
                    stride,
                    last_stride: 0,
                    mode,
                })
            );
        }
    }
}

#[test]
fn valid_layouts_with_none_slots_and_exact_boundaries() {
    let buffers = [
        Some(layout_with_mode(
            16,
            VertexStepMode::Vertex,
            vec![
                attr(VertexFormat::Float32x3, 0, 0), // end 12
                attr(VertexFormat::Float32, 12, 1),  // end 16
            ],
        )),
        None,
        Some(layout_with_mode(0, VertexStepMode::Instance, vec![])),
        Some(layout_with_mode(
            32,
            VertexStepMode::Instance,
            vec![
                attr(VertexFormat::Float32x4, 0, 2),  // end 16
                attr(VertexFormat::Float32x4, 16, 3), // end 32
            ],
        )),
        None,
    ];
    assert_eq!(validate(&buffers), Ok(()));
    let steps = validate_vertex_steps(&buffers, &default_context()).unwrap();
    assert_eq!(
        steps,
        vec![
            Some(VertexStep {
                stride: 16,
                last_stride: 16,
                mode: VertexStepMode::Vertex,
            }),
            None,
            Some(VertexStep {
                stride: 0,
                last_stride: 0,
                mode: VertexStepMode::Instance,
            }),
            Some(VertexStep {
                stride: 32,
                last_stride: 32,
                mode: VertexStepMode::Instance,
            }),
            None,
        ]
    );
}

// ===========================================================================
// 1. Buffer count
// ===========================================================================

#[test]
fn max_vertex_buffers_boundary_is_eight_and_nine_is_rejected() {
    let mut eight: Vec<Option<VertexBufferLayout>> = Vec::new();
    for _ in 0..8 {
        eight.push(Some(layout(0, vec![])));
    }
    assert_eq!(validate(&eight), Ok(()));

    eight.push(Some(layout(0, vec![])));
    assert_eq!(
        validate(&eight),
        Err(VertexValidationError::TooManyVertexBuffers {
            given: 9,
            limit: 8,
        })
    );
}

#[test]
fn too_many_buffers_counts_none_slots() {
    let mut eight_none: Vec<Option<VertexBufferLayout>> = Vec::new();
    for _ in 0..8 {
        eight_none.push(None);
    }
    assert_eq!(validate(&eight_none), Ok(()));

    eight_none.push(None);
    assert_eq!(
        validate(&eight_none),
        Err(VertexValidationError::TooManyVertexBuffers {
            given: 9,
            limit: 8,
        })
    );
}

#[test]
fn too_many_buffers_is_checked_before_any_per_buffer_check() {
    // First buffer has an unaligned stride, and the count is also too large.
    let mut buffers = vec![Some(layout(3, vec![]))];
    for _ in 0..8 {
        buffers.push(None);
    }
    assert_eq!(buffers.len(), 9);
    assert_eq!(
        validate(&buffers),
        Err(VertexValidationError::TooManyVertexBuffers {
            given: 9,
            limit: 8,
        })
    );
}

#[test]
fn empty_buffer_slice_is_valid_even_with_a_zero_buffer_limit() {
    let mut limits = Limits::defaults();
    limits.max_vertex_buffers = 0;
    let ctx = context_with_limits(limits);
    assert_eq!(validate_vertex_buffers(&[], &ctx), Ok(()));
    // Even a `None` slot counts toward the limit.
    assert_eq!(
        validate_vertex_buffers(&[None], &ctx),
        Err(VertexValidationError::TooManyVertexBuffers {
            given: 1,
            limit: 0,
        })
    );
}

#[test]
fn custom_max_vertex_buffers_limit_applies() {
    let mut limits = Limits::defaults();
    limits.max_vertex_buffers = 2;
    let ctx = context_with_limits(limits);
    let two = [Some(layout(0, vec![])), Some(layout(0, vec![]))];
    assert_eq!(validate_vertex_buffers(&two, &ctx), Ok(()));
    let three = [
        Some(layout(0, vec![])),
        Some(layout(0, vec![])),
        Some(layout(0, vec![])),
    ];
    assert_eq!(
        validate_vertex_buffers(&three, &ctx),
        Err(VertexValidationError::TooManyVertexBuffers {
            given: 3,
            limit: 2,
        })
    );
}

// ===========================================================================
// 2a-2c. Stride limit, alignment and the zero-stride rule
// ===========================================================================

#[test]
fn stride_at_the_limit_is_valid_and_stride_over_the_limit_is_rejected() {
    // 2048 is exactly the default `max_vertex_buffer_array_stride`.
    let at_limit = [buffer(2048, vec![])];
    assert_eq!(validate(&at_limit), Ok(()));

    let over_limit = [buffer(2052, vec![])];
    assert_eq!(
        validate(&over_limit),
        Err(VertexValidationError::VertexStrideTooLarge {
            index: 0,
            given: 2052,
            limit: 2048,
        })
    );
}

#[test]
fn stride_error_keeps_the_full_u64_value_in_given() {
    let huge_stride: u64 = 1 << 40;
    let buffers = [buffer(huge_stride, vec![])];
    assert_eq!(
        validate(&buffers),
        Err(VertexValidationError::VertexStrideTooLarge {
            index: 0,
            given: huge_stride,
            limit: 2048,
        })
    );
}

#[test]
fn unaligned_stride_is_rejected_for_each_nonzero_remainder_mod_four() {
    for remainder in 1u64..=3 {
        let stride = 16 + remainder;
        let buffers = [buffer(stride, vec![])];
        assert_eq!(
            validate(&buffers),
            Err(VertexValidationError::UnalignedVertexStride {
                index: 0,
                stride,
            }),
            "stride {} (remainder {}) should be unaligned",
            stride,
            remainder
        );
    }
    // A zero stride is aligned (0 % 4 == 0) and is handled by the zero-stride
    // rule instead of being rejected here.
    let zero = [buffer(0, vec![])];
    assert_eq!(validate(&zero), Ok(()));
}

#[test]
fn stride_too_large_takes_precedence_over_unaligned_stride() {
    // 2049 is both over the limit and not a multiple of 4.
    let buffers = [buffer(2049, vec![])];
    assert_eq!(
        validate(&buffers),
        Err(VertexValidationError::VertexStrideTooLarge {
            index: 0,
            given: 2049,
            limit: 2048,
        })
    );
}

#[test]
fn stride_errors_report_the_buffer_index_including_none_slots() {
    let unaligned = [
        None,
        buffer(16, vec![attr(VertexFormat::Float32, 0, 0)]),
        buffer(17, vec![]),
    ];
    assert_eq!(
        validate(&unaligned),
        Err(VertexValidationError::UnalignedVertexStride {
            index: 2,
            stride: 17,
        })
    );

    let too_large = [None, buffer(4096, vec![])];
    assert_eq!(
        validate(&too_large),
        Err(VertexValidationError::VertexStrideTooLarge {
            index: 1,
            given: 4096,
            limit: 2048,
        })
    );
}

#[test]
fn zero_stride_uses_the_stride_limit_as_max_stride() {
    // End offset exactly at the 2048-byte limit is accepted for a zero stride.
    let at_limit = [buffer(0, vec![attr(VertexFormat::Float32x4, 2032, 0)])];
    assert_eq!(validate(&at_limit), Ok(()));
    let steps = validate_vertex_steps(&at_limit, &default_context()).unwrap();
    assert_eq!(
        steps[0],
        Some(VertexStep {
            stride: 0,
            last_stride: 2048,
            mode: VertexStepMode::Vertex,
        })
    );

    // 2036 + 16 = 2052 > 2048, so the error's limit is the stride limit, not
    // the (zero) array_stride.
    let over_limit = [buffer(0, vec![attr(VertexFormat::Float32x4, 2036, 0)])];
    assert_eq!(
        validate(&over_limit),
        Err(VertexValidationError::VertexAttributeStrideTooLarge {
            location: 0,
            given: 2052,
            limit: 2048,
        })
    );
}

#[test]
fn zero_stride_is_bounded_by_a_custom_stride_limit() {
    let mut limits = Limits::defaults();
    limits.max_vertex_buffer_array_stride = 256;
    let ctx = context_with_limits(limits);

    let at_limit = [buffer(0, vec![attr(VertexFormat::Float32x4, 240, 0)])]; // 240 + 16 = 256
    assert_eq!(validate_vertex_buffers(&at_limit, &ctx), Ok(()));

    let over_limit = [buffer(0, vec![attr(VertexFormat::Float32x4, 244, 0)])]; // 244 + 16 = 260
    assert_eq!(
        validate_vertex_buffers(&over_limit, &ctx),
        Err(VertexValidationError::VertexAttributeStrideTooLarge {
            location: 0,
            given: 260,
            limit: 256,
        })
    );
}

#[test]
fn custom_max_vertex_buffer_array_stride_applies_to_nonzero_strides() {
    let mut limits = Limits::defaults();
    limits.max_vertex_buffer_array_stride = 256;
    let ctx = context_with_limits(limits);

    let at_limit = [buffer(256, vec![attr(VertexFormat::Float32x3, 244, 0)])]; // 244 + 12 = 256
    assert_eq!(validate_vertex_buffers(&at_limit, &ctx), Ok(()));

    let over_limit = [buffer(260, vec![])];
    assert_eq!(
        validate_vertex_buffers(&over_limit, &ctx),
        Err(VertexValidationError::VertexStrideTooLarge {
            index: 0,
            given: 260,
            limit: 256,
        })
    );
}

// ===========================================================================
// 2d. Attribute end offset against max_stride
// ===========================================================================

#[test]
fn attribute_end_exactly_at_stride_is_valid() {
    let buffers = [buffer(
        20,
        vec![
            attr(VertexFormat::Float32, 0, 0),   // end 4
            attr(VertexFormat::Float32x3, 8, 1), // end 20
        ],
    )];
    assert_eq!(validate(&buffers), Ok(()));
    let steps = validate_vertex_steps(&buffers, &default_context()).unwrap();
    assert_eq!(steps[0].unwrap().last_stride, 20);
}

#[test]
fn attribute_end_one_byte_over_stride_is_rejected_with_the_attribute_location() {
    // Float32x3 (12 bytes) at offset 8 ends at 20 > stride 16.
    let buffers = [buffer(16, vec![attr(VertexFormat::Float32x3, 8, 5)])];
    assert_eq!(
        validate(&buffers),
        Err(VertexValidationError::VertexAttributeStrideTooLarge {
            location: 5,
            given: 20,
            limit: 16,
        })
    );
}

#[test]
fn second_attribute_over_stride_is_reported_in_attribute_order() {
    let buffers = [buffer(
        16,
        vec![
            attr(VertexFormat::Float32, 0, 0),   // end 4, fine
            attr(VertexFormat::Float32x2, 12, 1), // end 20 > 16
        ],
    )];
    assert_eq!(
        validate(&buffers),
        Err(VertexValidationError::VertexAttributeStrideTooLarge {
            location: 1,
            given: 20,
            limit: 16,
        })
    );
}

#[test]
fn attribute_end_check_precedes_offset_alignment_and_location_limit() {
    // Offset 6 is unaligned for Float32 (needs 4), and location 99 is too
    // large, but the end check (6 + 4 = 10 > 8) fires first.
    let buffers = [buffer(8, vec![attr(VertexFormat::Float32, 6, 99)])];
    assert_eq!(
        validate(&buffers),
        Err(VertexValidationError::VertexAttributeStrideTooLarge {
            location: 99,
            given: 10,
            limit: 8,
        })
    );
}

#[test]
fn attribute_end_check_precedes_64bit_feature_check() {
    // Both Float64 attributes would hit the missing-feature check in the
    // second pass, but attribute 1 ends at 24 > stride 16 in the first pass.
    let buffers = [buffer(
        16,
        vec![
            attr(VertexFormat::Float64, 0, 0),  // end 8
            attr(VertexFormat::Float64, 16, 1), // end 24 > 16
        ],
    )];
    assert_eq!(
        validate(&buffers),
        Err(VertexValidationError::VertexAttributeStrideTooLarge {
            location: 1,
            given: 24,
            limit: 16,
        })
    );
}

#[test]
fn overflowing_attribute_end_is_reported_as_stride_error_instead_of_panicking() {
    // Upstream evaluates `offset + size` with plain u64 arithmetic, which
    // panics in debug builds and wraps in release builds. The port uses
    // checked arithmetic and reports VertexAttributeStrideTooLarge with
    // given = u64::MAX.
    let overflowing_offsets = [u64::MAX - 3, u64::MAX - 2, u64::MAX];
    for offset in overflowing_offsets {
        let buffers = [buffer(16, vec![attr(VertexFormat::Float32, offset, 0)])];
        assert_eq!(
            validate(&buffers),
            Err(VertexValidationError::VertexAttributeStrideTooLarge {
                location: 0,
                given: u64::MAX,
                limit: 16,
            }),
            "overflowing offset {} should saturate given to u64::MAX",
            offset
        );
    }

    // A non-overflowing end can also equal u64::MAX exactly; the same error
    // shape results.
    let buffers = [buffer(16, vec![attr(VertexFormat::Float32, u64::MAX - 4, 0)])];
    assert_eq!(
        validate(&buffers),
        Err(VertexValidationError::VertexAttributeStrideTooLarge {
            location: 0,
            given: u64::MAX,
            limit: 16,
        })
    );
}

// ===========================================================================
// 2d. Offset alignment (format.size().min(4))
// ===========================================================================

#[test]
fn offset_alignment_is_format_size_min_four_for_every_format() {
    // The 64-bit feature is enabled so Float64* formats reach the alignment
    // check rather than failing on the feature gate in the second pass.
    let ctx = context_with_features(Features::VERTEX_ATTRIBUTE_64BIT);
    for entry in UPSTREAM_FORMATS.iter() {
        let format = entry.0;
        let size = entry.1;
        // Independent re-statement of upstream's `size.min(4)`:
        // 1-byte formats need no alignment, 2-byte formats need 2, and every
        // 4-byte-or-larger format needs only 4 (even 8/12/16/24/32-byte ones).
        let alignment: u64 = if size == 1 {
            1
        } else if size == 2 {
            2
        } else {
            4
        };
        assert!(alignment == 1 || alignment == 2 || alignment == 4);

        // Offsets 0..=8 all fit in stride 64 (max format size 32), so the only
        // possible failure for these single-attribute layouts is the offset
        // alignment itself.
        for offset in 0u64..=8 {
            let buffers = [buffer(64, vec![attr(format, offset, 0)])];
            let result = validate_vertex_buffers(&buffers, &ctx);
            if offset % alignment == 0 {
                assert_eq!(
                    result,
                    Ok(()),
                    "{:?} size {} offset {} should be aligned to {}",
                    format,
                    size,
                    offset,
                    alignment
                );
            } else {
                assert_eq!(
                    result,
                    Err(VertexValidationError::InvalidVertexAttributeOffset {
                        location: 0,
                        offset,
                    }),
                    "{:?} size {} offset {} should be misaligned for alignment {}",
                    format,
                    size,
                    offset,
                    alignment
                );
            }
        }
    }
}

#[test]
fn size_one_formats_accept_any_offset() {
    // Alignment is size.min(4) == 1, so every offset is aligned.
    let buffers = [buffer(
        8,
        vec![
            attr(VertexFormat::Uint8, 1, 0), // end 2
            attr(VertexFormat::Sint8, 3, 1), // end 4
            attr(VertexFormat::Uint8, 7, 2), // end 8 == stride
        ],
    )];
    assert_eq!(validate(&buffers), Ok(()));
}

#[test]
fn size_two_formats_require_an_even_offset() {
    let even = [buffer(8, vec![attr(VertexFormat::Uint16, 2, 0)])]; // end 4
    assert_eq!(validate(&even), Ok(()));

    let odd = [buffer(8, vec![attr(VertexFormat::Uint16, 1, 7)])]; // end 3
    assert_eq!(
        validate(&odd),
        Err(VertexValidationError::InvalidVertexAttributeOffset {
            location: 7,
            offset: 1,
        })
    );

    let odd3 = [buffer(8, vec![attr(VertexFormat::Uint16, 3, 0)])]; // end 5
    assert_eq!(
        validate(&odd3),
        Err(VertexValidationError::InvalidVertexAttributeOffset {
            location: 0,
            offset: 3,
        })
    );
}

#[test]
fn size_four_or_larger_formats_require_a_multiple_of_four_offset() {
    // Float32 (4-byte): offset 2 is misaligned.
    let float32 = [buffer(16, vec![attr(VertexFormat::Float32, 2, 0)])];
    assert_eq!(
        validate(&float32),
        Err(VertexValidationError::InvalidVertexAttributeOffset {
            location: 0,
            offset: 2,
        })
    );

    // Uint32x2 (8-byte): alignment is 4, so offset 4 is valid and offset 6 is
    // not. End at 4 + 8 = 12 fits in stride 16.
    let size8_aligned = [buffer(16, vec![attr(VertexFormat::Uint32x2, 4, 0)])];
    assert_eq!(validate(&size8_aligned), Ok(()));
    let size8_misaligned = [buffer(16, vec![attr(VertexFormat::Uint32x2, 6, 0)])];
    assert_eq!(
        validate(&size8_misaligned),
        Err(VertexValidationError::InvalidVertexAttributeOffset {
            location: 0,
            offset: 6,
        })
    );

    // Float32x3 (12-byte) at offset 2: misaligned, and 2 + 12 = 14 <= 16, so
    // the alignment check is the one that fires.
    let float32x3 = [buffer(16, vec![attr(VertexFormat::Float32x3, 2, 0)])];
    assert_eq!(
        validate(&float32x3),
        Err(VertexValidationError::InvalidVertexAttributeOffset {
            location: 0,
            offset: 2,
        })
    );

    // Float32x4 (16-byte) at offset 4: aligned to 4, end 20 <= stride 20.
    let float32x4 = [buffer(20, vec![attr(VertexFormat::Float32x4, 4, 0)])];
    assert_eq!(validate(&float32x4), Ok(()));

    // Float64 (8-byte) also needs only 4-byte alignment: with the feature
    // enabled, offset 4 is valid (end 12 <= stride 12).
    let ctx = context_with_features(Features::VERTEX_ATTRIBUTE_64BIT);
    let float64_aligned = [buffer(12, vec![attr(VertexFormat::Float64, 4, 0)])];
    assert_eq!(validate_vertex_buffers(&float64_aligned, &ctx), Ok(()));
    let float64_misaligned = [buffer(12, vec![attr(VertexFormat::Float64, 2, 0)])];
    assert_eq!(
        validate_vertex_buffers(&float64_misaligned, &ctx),
        Err(VertexValidationError::InvalidVertexAttributeOffset {
            location: 0,
            offset: 2,
        })
    );
}

#[test]
fn offset_alignment_check_precedes_shader_location_limit() {
    // Float32 at offset 2 (misaligned), ending at 6 <= stride 8, with an
    // out-of-range location 99: the alignment check fires first.
    let buffers = [buffer(8, vec![attr(VertexFormat::Float32, 2, 99)])];
    assert_eq!(
        validate(&buffers),
        Err(VertexValidationError::InvalidVertexAttributeOffset {
            location: 99,
            offset: 2,
        })
    );
}

// ===========================================================================
// 2d. Shader-location limit
// ===========================================================================

#[test]
fn shader_location_limit_boundary_at_default_sixteen() {
    // Location 15 is the largest allowed with max_vertex_attributes = 16.
    let ok = [buffer(4, vec![attr(VertexFormat::Uint32, 0, 15)])];
    assert_eq!(validate(&ok), Ok(()));

    let too_large = [buffer(4, vec![attr(VertexFormat::Uint32, 0, 16)])];
    assert_eq!(
        validate(&too_large),
        Err(VertexValidationError::VertexAttributeLocationTooLarge {
            given: 16,
            limit: 16,
        })
    );
}

#[test]
fn shader_location_limit_uses_the_custom_limit_and_greater_or_equal() {
    let mut limits = Limits::defaults();
    limits.max_vertex_attributes = 2;
    let ctx = context_with_limits(limits);

    let loc1 = [buffer(4, vec![attr(VertexFormat::Uint32, 0, 1)])];
    assert_eq!(validate_vertex_buffers(&loc1, &ctx), Ok(()));

    // `>=` is used, so location == limit is rejected.
    let loc2 = [buffer(4, vec![attr(VertexFormat::Uint32, 0, 2)])];
    assert_eq!(
        validate_vertex_buffers(&loc2, &ctx),
        Err(VertexValidationError::VertexAttributeLocationTooLarge {
            given: 2,
            limit: 2,
        })
    );
}

#[test]
fn shader_location_limit_is_checked_at_u32_max() {
    let mut limits = Limits::defaults();
    limits.max_vertex_attributes = u32::MAX;
    let ctx = context_with_limits(limits);

    let max_minus_one = [buffer(4, vec![attr(VertexFormat::Uint32, 0, u32::MAX - 1)])];
    assert_eq!(validate_vertex_buffers(&max_minus_one, &ctx), Ok(()));

    let max = [buffer(4, vec![attr(VertexFormat::Uint32, 0, u32::MAX)])];
    assert_eq!(
        validate_vertex_buffers(&max, &ctx),
        Err(VertexValidationError::VertexAttributeLocationTooLarge {
            given: u32::MAX,
            limit: u32::MAX,
        })
    );
}

#[test]
fn shader_location_limit_is_checked_before_the_64bit_feature_gate() {
    // Float64 at location 99 with the feature disabled: the first-pass
    // location check fires before the second-pass feature check.
    let buffers = [buffer(8, vec![attr(VertexFormat::Float64, 0, 99)])];
    assert_eq!(
        validate(&buffers),
        Err(VertexValidationError::VertexAttributeLocationTooLarge {
            given: 99,
            limit: 16,
        })
    );
}

#[test]
fn shader_location_limit_is_checked_before_offset_range_and_64bit_gates() {
    let mut limits = large_stride_limits();
    limits.max_vertex_attributes = 8;
    let ctx = context_with_limits(limits);
    // With a large stride limit the offset and end checks pass; location 99
    // fails in the first pass before the 0x10000000 and feature checks.
    let buffers = [buffer(
        0x1000_0010,
        vec![attr(VertexFormat::Float64, 0x1000_0000, 99)],
    )];
    assert_eq!(
        validate_vertex_buffers(&buffers, &ctx),
        Err(VertexValidationError::VertexAttributeLocationTooLarge {
            given: 99,
            limit: 8,
        })
    );
}

// ===========================================================================
// 2e. 64-bit vertex attribute feature
// ===========================================================================

#[test]
fn float64_formats_require_the_vertex_attribute_64bit_feature() {
    let ctx = context_with_features(Features::empty());
    for entry in FLOAT64_FORMATS.iter() {
        let format = entry.0;
        let stride = entry.1;
        let buffers = [buffer(stride, vec![attr(format, 0, 0)])];
        assert_eq!(
            validate_vertex_buffers(&buffers, &ctx),
            Err(VertexValidationError::MissingFeatures(
                Features::VERTEX_ATTRIBUTE_64BIT
            )),
            "{:?} should require VERTEX_ATTRIBUTE_64BIT",
            format
        );
    }
}

#[test]
fn float64_formats_are_accepted_when_the_vertex_attribute_64bit_feature_is_enabled() {
    let ctx = context_with_features(Features::VERTEX_ATTRIBUTE_64BIT);
    for entry in FLOAT64_FORMATS.iter() {
        let format = entry.0;
        let stride = entry.1;
        let buffers = [buffer(stride, vec![attr(format, 0, 0)])];
        assert_eq!(
            validate_vertex_buffers(&buffers, &ctx),
            Ok(()),
            "{:?} should be accepted with VERTEX_ATTRIBUTE_64BIT",
            format
        );
    }
    // Also accepted at a non-zero aligned offset (4-byte alignment is enough).
    let at_offset = [buffer(
        64,
        vec![
            attr(VertexFormat::Float64, 4, 0),  // end 12
            attr(VertexFormat::Float64x2, 16, 1), // end 32
            attr(VertexFormat::Float64x3, 32, 2), // end 56
            attr(VertexFormat::Float64x4, 32, 3), // end 64 (overlap allowed)
        ],
    )];
    assert_eq!(validate_vertex_buffers(&at_offset, &ctx), Ok(()));
}

#[test]
fn unrelated_features_do_not_enable_64bit_vertex_attributes() {
    let ctx = context_with_features(
        Features::TEXTURE_COMPONENT_SWIZZLE.union(Features::MULTIVIEW),
    );
    let buffers = [buffer(8, vec![attr(VertexFormat::Float64, 0, 0)])];
    assert_eq!(
        validate_vertex_buffers(&buffers, &ctx),
        Err(VertexValidationError::MissingFeatures(
            Features::VERTEX_ATTRIBUTE_64BIT
        ))
    );
}

#[test]
fn non_float64_formats_never_require_the_64bit_feature() {
    let ctx = context_with_features(Features::empty());
    for entry in UPSTREAM_FORMATS.iter() {
        let format = entry.0;
        let is_float64 = match format {
            VertexFormat::Float64
            | VertexFormat::Float64x2
            | VertexFormat::Float64x3
            | VertexFormat::Float64x4 => true,
            _ => false,
        };
        if is_float64 {
            continue;
        }
        let buffers = [buffer(64, vec![attr(format, 0, 0)])];
        assert_eq!(
            validate_vertex_buffers(&buffers, &ctx),
            Ok(()),
            "{:?} should not require VERTEX_ATTRIBUTE_64BIT",
            format
        );
    }
}

#[test]
fn feature_64bit_check_precedes_duplicate_location_check() {
    // Binary64 at location 0 duplicates the earlier Uint32 location 0, but
    // the missing-feature check on the Float64 attribute comes first.
    let buffers = [buffer(
        16,
        vec![
            attr(VertexFormat::Uint32, 0, 0),  // end 4
            attr(VertexFormat::Float64, 8, 0), // end 16
        ],
    )];
    assert_eq!(
        validate(&buffers),
        Err(VertexValidationError::MissingFeatures(
            Features::VERTEX_ATTRIBUTE_64BIT
        ))
    );
}

#[test]
fn offset_range_check_precedes_64bit_feature_check() {
    // With a large stride limit, the Float64 attribute at 0x10000000 passes
    // the first pass; in the second pass the offset check runs before the
    // missing 64-bit feature check.
    let ctx = context_with_limits(large_stride_limits());
    let buffers = [buffer(
        0x1000_0010,
        vec![attr(VertexFormat::Float64, 0x1000_0000, 0)],
    )];
    assert_eq!(
        validate_vertex_buffers(&buffers, &ctx),
        Err(VertexValidationError::InvalidVertexAttributeOffset {
            location: 0,
            offset: 0x1000_0000,
        })
    );
}

// ===========================================================================
// 2e. Shader location uniqueness
// ===========================================================================

#[test]
fn duplicate_shader_location_within_one_buffer_is_rejected() {
    let buffers = [buffer(
        8,
        vec![
            attr(VertexFormat::Uint32, 0, 3), // end 4
            attr(VertexFormat::Uint32, 4, 3), // end 8
        ],
    )];
    assert_eq!(validate(&buffers), Err(VertexValidationError::ShaderLocationClash(3)));
}

#[test]
fn duplicate_shader_location_across_buffers_is_rejected() {
    let buffers = [
        buffer(4, vec![attr(VertexFormat::Uint32, 0, 5)]),
        buffer(4, vec![attr(VertexFormat::Float32, 0, 5)]),
    ];
    assert_eq!(validate(&buffers), Err(VertexValidationError::ShaderLocationClash(5)));
}

#[test]
fn duplicate_shader_location_across_none_slots_is_rejected() {
    let buffers = [
        buffer(4, vec![attr(VertexFormat::Uint32, 0, 2)]),
        None,
        buffer(8, vec![attr(VertexFormat::Float32, 4, 2)]),
    ];
    assert_eq!(validate(&buffers), Err(VertexValidationError::ShaderLocationClash(2)));
}

#[test]
fn distinct_shader_locations_across_buffers_are_valid() {
    let buffers = [
        buffer(4, vec![attr(VertexFormat::Uint32, 0, 0)]),
        buffer(4, vec![attr(VertexFormat::Float32, 0, 1)]),
        buffer(8, vec![attr(VertexFormat::Float32, 4, 2)]),
    ];
    assert_eq!(validate(&buffers), Ok(()));
}

#[test]
fn duplicate_location_within_earlier_buffer_precedes_later_buffer_stride_check() {
    // Buffer 0's second pass finds the duplicate location before buffer 1's
    // first-pass stride check can run.
    let buffers = [
        buffer(
            8,
            vec![
                attr(VertexFormat::Uint32, 0, 0),
                attr(VertexFormat::Uint32, 4, 0),
            ],
        ),
        buffer(3, vec![]), // unaligned, never reached
    ];
    assert_eq!(validate(&buffers), Err(VertexValidationError::ShaderLocationClash(0)));
}

#[test]
fn later_buffer_stride_error_precedes_cross_buffer_duplicate_location() {
    // Buffer 1 has an unaligned stride, so its first pass fails before its
    // second pass would notice that location 5 was already used in buffer 0.
    let buffers = [
        buffer(4, vec![attr(VertexFormat::Uint32, 0, 5)]),
        buffer(3, vec![attr(VertexFormat::Uint32, 0, 5)]),
    ];
    assert_eq!(
        validate(&buffers),
        Err(VertexValidationError::UnalignedVertexStride {
            index: 1,
            stride: 3,
        })
    );
}

// ===========================================================================
// 2e. Offset at or above 0x10000000 (second pass; needs a large stride limit)
// ===========================================================================

#[test]
fn offset_just_below_0x10000000_is_valid_with_a_large_enough_stride() {
    let ctx = context_with_limits(large_stride_limits());
    // 0x0FFFFFFC + 4 == 0x10000000 == stride.
    let buffers = [buffer(
        0x1000_0000,
        vec![attr(VertexFormat::Uint32, 0x0FFF_FFFC, 0)],
    )];
    assert_eq!(validate_vertex_buffers(&buffers, &ctx), Ok(()));
    let steps = validate_vertex_steps(&buffers, &ctx).unwrap();
    assert_eq!(
        steps[0],
        Some(VertexStep {
            stride: 0x1000_0000,
            last_stride: 0x1000_0000,
            mode: VertexStepMode::Vertex,
        })
    );
}

#[test]
fn offset_at_0x10000000_is_rejected() {
    let ctx = context_with_limits(large_stride_limits());
    let buffers = [buffer(
        0x1000_0010,
        vec![attr(VertexFormat::Uint32, 0x1000_0000, 0)],
    )];
    assert_eq!(
        validate_vertex_buffers(&buffers, &ctx),
        Err(VertexValidationError::InvalidVertexAttributeOffset {
            location: 0,
            offset: 0x1000_0000,
        })
    );
}

#[test]
fn offset_threshold_check_is_reachable_under_limits_unlimited() {
    // This is the context named in the module docs: default limits have a
    // 2048-byte stride limit, so the end check shadows the offset threshold;
    // under `Limits::unlimited` the threshold check is what fails.
    let ctx = context_with_limits(Limits::unlimited());
    let buffers = [buffer(
        0x1000_0010,
        vec![attr(VertexFormat::Uint32, 0x1000_0000, 0)],
    )];
    assert_eq!(
        validate_vertex_buffers(&buffers, &ctx),
        Err(VertexValidationError::InvalidVertexAttributeOffset {
            location: 0,
            offset: 0x1000_0000,
        })
    );
}

#[test]
fn offset_above_the_threshold_with_a_size_one_format_is_rejected() {
    let ctx = context_with_limits(large_stride_limits());
    // Uint8 needs only 1-byte alignment, so offset 0x10000001 passes the
    // alignment check and the end check (end 0x10000002 <= stride).
    let buffers = [buffer(
        0x1000_0010,
        vec![attr(VertexFormat::Uint8, 0x1000_0001, 1)],
    )];
    assert_eq!(
        validate_vertex_buffers(&buffers, &ctx),
        Err(VertexValidationError::InvalidVertexAttributeOffset {
            location: 1,
            offset: 0x1000_0001,
        })
    );
}

#[test]
fn offset_threshold_check_is_in_the_second_pass_after_all_first_pass_checks() {
    let ctx = context_with_limits(large_stride_limits());
    // Attribute 0 is at the threshold, but attribute 1 ends past the stride,
    // which is a first-pass check and therefore wins.
    let buffers = [buffer(
        0x1000_0010,
        vec![
            attr(VertexFormat::Uint32, 0x1000_0000, 0), // end 0x10000004
            attr(VertexFormat::Uint32, 0x1000_0010, 1), // end 0x10000014 > stride
        ],
    )];
    assert_eq!(
        validate_vertex_buffers(&buffers, &ctx),
        Err(VertexValidationError::VertexAttributeStrideTooLarge {
            location: 1,
            given: 0x1000_0014,
            limit: 0x1000_0010,
        })
    );
}

#[test]
fn offset_threshold_check_in_buffer_zero_precedes_buffer_one_stride_error() {
    let ctx = context_with_limits(large_stride_limits());
    let buffers = [
        buffer(
            0x1000_0010,
            vec![attr(VertexFormat::Uint32, 0x1000_0000, 0)],
        ),
        buffer(3, vec![]), // unaligned, never reached
    ];
    assert_eq!(
        validate_vertex_buffers(&buffers, &ctx),
        Err(VertexValidationError::InvalidVertexAttributeOffset {
            location: 0,
            offset: 0x1000_0000,
        })
    );
}

#[test]
fn offset_threshold_check_precedes_64bit_feature_and_duplicate_location_checks() {
    let ctx = context_with_limits(large_stride_limits());
    // Attribute 1 is both a Float64 (feature disabled) and a duplicate of
    // location 0, but its offset is at the threshold, so the offset check
    // (first in the second pass) wins.
    let buffers = [buffer(
        0x1000_0010,
        vec![
            attr(VertexFormat::Uint32, 0, 0),
            attr(VertexFormat::Float64, 0x1000_0000, 0),
        ],
    )];
    assert_eq!(
        validate_vertex_buffers(&buffers, &ctx),
        Err(VertexValidationError::InvalidVertexAttributeOffset {
            location: 0,
            offset: 0x1000_0000,
        })
    );
}

#[test]
fn default_stride_limit_shadows_the_offset_threshold_check() {
    // With the default 2048-byte stride limit, offset 0x10000000 always fails
    // the end-offset check in the first pass and never reaches the
    // second-pass offset range check.
    let buffers = [buffer(
        2048,
        vec![attr(VertexFormat::Uint32, 0x1000_0000, 0)],
    )];
    assert_eq!(
        validate(&buffers),
        Err(VertexValidationError::VertexAttributeStrideTooLarge {
            location: 0,
            given: 0x1000_0004,
            limit: 2048,
        })
    );
}

// ===========================================================================
// 3. Total attribute count (shadowed by the location limit and uniqueness)
// ===========================================================================

#[test]
fn more_than_max_attributes_with_all_unique_locations_fails_on_the_location_limit() {
    // 17 attributes at locations 0..=16, stride 68, offsets 0,4,...,64.
    // Total 17 > 16, but location 16 is rejected in the first pass first.
    let mut attributes: Vec<VertexAttribute> = Vec::new();
    for location in 0u32..17 {
        attributes.push(attr(VertexFormat::Uint32, location as u64 * 4, location));
    }
    let buffers = [buffer(68, attributes)];
    assert_eq!(
        validate(&buffers),
        Err(VertexValidationError::VertexAttributeLocationTooLarge {
            given: 16,
            limit: 16,
        })
    );
}

#[test]
fn more_than_max_attributes_with_reused_locations_fails_on_the_location_clash() {
    // 17 attributes: locations 0..=15 then 0 again. Every location is below
    // 16 and every end fits in stride 68, so the first pass succeeds; the
    // second pass finds the duplicate location 0 before the final total count.
    let mut attributes: Vec<VertexAttribute> = Vec::new();
    for i in 0u32..17 {
        attributes.push(attr(
            VertexFormat::Uint32,
            i as u64 * 4,
            i % 16,
        ));
    }
    let buffers = [buffer(68, attributes)];
    assert_eq!(
        validate(&buffers),
        Err(VertexValidationError::ShaderLocationClash(0))
    );
}

#[test]
fn total_attribute_count_is_shadowed_across_buffers_too() {
    // 16 attributes in buffer 0 (locations 0..=15) plus one in buffer 1:
    // total 17 > 16.
    let mut sixteen: Vec<VertexAttribute> = Vec::new();
    for location in 0u32..16 {
        sixteen.push(attr(
            VertexFormat::Uint32,
            location as u64 * 4,
            location,
        ));
    }

    // With a duplicate location in buffer 1, the clash wins.
    let duplicate = [
        buffer(64, sixteen.clone()),
        buffer(4, vec![attr(VertexFormat::Uint32, 0, 0)]),
    ];
    assert_eq!(
        validate(&duplicate),
        Err(VertexValidationError::ShaderLocationClash(0))
    );

    // With a fresh location 16 in buffer 1, the location limit wins.
    let fresh_location = [
        buffer(64, sixteen),
        buffer(4, vec![attr(VertexFormat::Uint32, 0, 16)]),
    ];
    assert_eq!(
        validate(&fresh_location),
        Err(VertexValidationError::VertexAttributeLocationTooLarge {
            given: 16,
            limit: 16,
        })
    );
}

// ===========================================================================
// Valid maxima
// ===========================================================================

#[test]
fn maximum_buffers_and_maximum_attributes_together_are_valid() {
    // 8 buffers x 2 attributes = 16 attributes = max_vertex_attributes, with
    // unique locations 0..=15. Exercises both limit boundaries at equality.
    let mut buffers: Vec<Option<VertexBufferLayout>> = Vec::new();
    for buffer_index in 0u32..8 {
        let mode = if buffer_index % 2 == 0 {
            VertexStepMode::Vertex
        } else {
            VertexStepMode::Instance
        };
        let attributes = vec![
            attr(VertexFormat::Float32, 0, buffer_index * 2),
            attr(VertexFormat::Float32, 4, buffer_index * 2 + 1),
        ];
        buffers.push(Some(layout_with_mode(8, mode, attributes)));
    }
    assert_eq!(buffers.len(), 8);
    assert_eq!(validate(&buffers), Ok(()));

    let steps = validate_vertex_steps(&buffers, &default_context()).unwrap();
    assert_eq!(steps.len(), 8);
    for (index, step) in steps.iter().enumerate() {
        let expected_mode = if index % 2 == 0 {
            VertexStepMode::Vertex
        } else {
            VertexStepMode::Instance
        };
        assert_eq!(
            *step,
            Some(VertexStep {
                stride: 8,
                last_stride: 8,
                mode: expected_mode,
            })
        );
    }
}

#[test]
fn attributes_ending_exactly_at_the_max_stride_are_valid() {
    // 2048 is both the stride limit and the chosen stride.
    let buffers = [buffer(
        2048,
        vec![
            attr(VertexFormat::Float32x4, 2032, 0), // end 2048
            attr(VertexFormat::Float32x3, 2036, 1), // end 2048 (overlap allowed)
        ],
    )];
    assert_eq!(validate(&buffers), Ok(()));
    let steps = validate_vertex_steps(&buffers, &default_context()).unwrap();
    assert_eq!(
        steps[0],
        Some(VertexStep {
            stride: 2048,
            last_stride: 2048,
            mode: VertexStepMode::Vertex,
        })
    );
}

// ===========================================================================
// VertexStep results
// ===========================================================================

#[test]
fn vertex_steps_report_stride_max_attribute_end_and_step_mode() {
    let buffers = [
        Some(layout_with_mode(
            24,
            VertexStepMode::Vertex,
            vec![
                attr(VertexFormat::Float32x4, 0, 0), // end 16
                attr(VertexFormat::Uint8, 12, 1),    // end 13
            ],
        )),
        None,
        Some(layout_with_mode(
            8,
            VertexStepMode::Instance,
            vec![attr(VertexFormat::Float32, 4, 2)], // end 8
        )),
        Some(layout_with_mode(
            0,
            VertexStepMode::Instance,
            vec![attr(VertexFormat::Float32x4, 2032, 3)], // end 2048 == zero-stride limit
        )),
    ];
    let steps = validate_vertex_steps(&buffers, &default_context()).unwrap();
    assert_eq!(
        steps,
        vec![
            Some(VertexStep {
                stride: 24,
                last_stride: 16, // max(16, 13), not stride 24 and not the last end 13
                mode: VertexStepMode::Vertex,
            }),
            None,
            Some(VertexStep {
                stride: 8,
                last_stride: 8,
                mode: VertexStepMode::Instance,
            }),
            Some(VertexStep {
                stride: 0,
                last_stride: 2048,
                mode: VertexStepMode::Instance,
            }),
        ]
    );
}

#[test]
fn validate_vertex_steps_reports_the_same_errors_as_validate_vertex_buffers() {
    let buffers = [buffer(18, vec![])];
    assert_eq!(
        validate_vertex_buffers(&buffers, &default_context()),
        Err(VertexValidationError::UnalignedVertexStride {
            index: 0,
            stride: 18,
        })
    );
    assert_eq!(
        validate_vertex_steps(&buffers, &default_context()),
        Err(VertexValidationError::UnalignedVertexStride {
            index: 0,
            stride: 18,
        })
    );
}

// ===========================================================================
// Error alias and shape
// ===========================================================================

#[test]
fn create_vertex_state_error_is_an_alias_for_vertex_validation_error() {
    let buffers = [buffer(3, vec![])];
    let result: Result<(), CreateVertexStateError> = validate(&buffers);
    assert_eq!(
        result,
        Err(VertexValidationError::UnalignedVertexStride {
            index: 0,
            stride: 3,
        })
    );

    // Every mirrored variant is constructible with the documented payloads.
    let variants = [
        VertexValidationError::TooManyVertexBuffers {
            given: 9,
            limit: 8,
        },
        VertexValidationError::VertexStrideTooLarge {
            index: 0,
            given: 4096,
            limit: 2048,
        },
        VertexValidationError::UnalignedVertexStride {
            index: 0,
            stride: 3,
        },
        VertexValidationError::VertexAttributeStrideTooLarge {
            location: 0,
            given: 20,
            limit: 16,
        },
        VertexValidationError::InvalidVertexAttributeOffset {
            location: 0,
            offset: 2,
        },
        VertexValidationError::VertexAttributeLocationTooLarge {
            given: 16,
            limit: 16,
        },
        VertexValidationError::MissingFeatures(Features::VERTEX_ATTRIBUTE_64BIT),
        VertexValidationError::ShaderLocationClash(0),
        VertexValidationError::TooManyVertexAttributes {
            given: 17,
            limit: 16,
        },
    ];
    assert_eq!(variants.len(), 9);
    // The defensive `TooManyVertexAttributes` variant is retained even though
    // no validator input can produce it (see the module docs); this keeps the
    // error surface aligned with upstream's `RenderError`.
    assert_eq!(
        variants[8],
        VertexValidationError::TooManyVertexAttributes {
            given: 17,
            limit: 16,
        }
    );
}
