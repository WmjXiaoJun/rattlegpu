//! Owner tests for `src/usage_scope.rs`.
//!
//! Expected results come from the pinned upstream sources:
//!
//! * `wgpu-types/src/buffer.rs` `BufferUses` (~124-166) and
//!   `wgpu-types/src/texture.rs` `TextureUses` (~223-277): flag names, bit
//!   positions, `INCLUSIVE` / `EXCLUSIVE` and `KNOWN` sets;
//! * `wgpu-core/src/track/mod.rs` `ResourceUses::is_invalid` (~319-340) and
//!   `InvalidUse` (~408-433);
//! * `wgpu-core/src/track/texture.rs` `impl ResourceUses for TextureUses`
//!   (~58-82), including the depth/stencil `valid_ds` override;
//! * `wgpu-core/src/track/buffer.rs` `BufferUsageScope` (~73-285) and
//!   `wgpu-core/src/track/texture.rs` `TextureUsageScope` (~296-455):
//!   accumulate by union, report `current_state` / `new_state` on conflict,
//!   merge buffers before textures in ascending owned-index order.
//!
//! `wgpu-types` 31.0.1 (the Cargo dev-dependency, same flag definitions as the
//! pinned sources) is imported as a differential oracle for the flag bits,
//! masks and the `is_invalid` formulas. The scope tests pin the documented
//! whole-resource port API and its deviations: totalized initial invalid
//! state, unsupported texture flag rejection, deterministic `BTreeMap` order,
//! and incremental (non-transactional) merge.

use wgpu_rattle::usage_scope::{
    BufferUses, InvalidUse, ResourceKind, ResourceUsageCompatibilityError, TextureUses, UsageScope,
};
use wgpu_types as up;

// ---------------------------------------------------------------------------
// Upstream tables and helpers
// ---------------------------------------------------------------------------

const BUFFER_FLAGS: [(BufferUses, up::BufferUses); 16] = [
    (BufferUses::MAP_READ, up::BufferUses::MAP_READ),
    (BufferUses::MAP_WRITE, up::BufferUses::MAP_WRITE),
    (BufferUses::COPY_SRC, up::BufferUses::COPY_SRC),
    (BufferUses::COPY_DST, up::BufferUses::COPY_DST),
    (BufferUses::INDEX, up::BufferUses::INDEX),
    (BufferUses::VERTEX, up::BufferUses::VERTEX),
    (BufferUses::UNIFORM, up::BufferUses::UNIFORM),
    (
        BufferUses::STORAGE_READ_ONLY,
        up::BufferUses::STORAGE_READ_ONLY,
    ),
    (
        BufferUses::STORAGE_READ_WRITE,
        up::BufferUses::STORAGE_READ_WRITE,
    ),
    (BufferUses::INDIRECT, up::BufferUses::INDIRECT),
    (BufferUses::QUERY_RESOLVE, up::BufferUses::QUERY_RESOLVE),
    (
        BufferUses::ACCELERATION_STRUCTURE_SCRATCH,
        up::BufferUses::ACCELERATION_STRUCTURE_SCRATCH,
    ),
    (
        BufferUses::BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT,
        up::BufferUses::BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT,
    ),
    (
        BufferUses::TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT,
        up::BufferUses::TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT,
    ),
    (
        BufferUses::ACCELERATION_STRUCTURE_QUERY,
        up::BufferUses::ACCELERATION_STRUCTURE_QUERY,
    ),
    (
        BufferUses::RAY_TRACING_PIPELINE_SHADER_DATA,
        up::BufferUses::RAY_TRACING_PIPELINE_SHADER_DATA,
    ),
];

const TEXTURE_FLAGS: [(TextureUses, up::TextureUses); 19] = [
    (TextureUses::UNINITIALIZED, up::TextureUses::UNINITIALIZED),
    (TextureUses::PRESENT, up::TextureUses::PRESENT),
    (TextureUses::COPY_SRC, up::TextureUses::COPY_SRC),
    (TextureUses::COPY_DST, up::TextureUses::COPY_DST),
    (TextureUses::RESOURCE, up::TextureUses::RESOURCE),
    (TextureUses::COLOR_TARGET, up::TextureUses::COLOR_TARGET),
    (TextureUses::DEPTH_READ, up::TextureUses::DEPTH_READ),
    (TextureUses::DEPTH_WRITE, up::TextureUses::DEPTH_WRITE),
    (TextureUses::STENCIL_READ, up::TextureUses::STENCIL_READ),
    (TextureUses::STENCIL_WRITE, up::TextureUses::STENCIL_WRITE),
    (
        TextureUses::STORAGE_READ_ONLY,
        up::TextureUses::STORAGE_READ_ONLY,
    ),
    (
        TextureUses::STORAGE_WRITE_ONLY,
        up::TextureUses::STORAGE_WRITE_ONLY,
    ),
    (
        TextureUses::STORAGE_READ_WRITE,
        up::TextureUses::STORAGE_READ_WRITE,
    ),
    (TextureUses::STORAGE_ATOMIC, up::TextureUses::STORAGE_ATOMIC),
    (TextureUses::TRANSIENT, up::TextureUses::TRANSIENT),
    (TextureUses::COMPLEX, up::TextureUses::COMPLEX),
    (TextureUses::UNKNOWN, up::TextureUses::UNKNOWN),
    (TextureUses::DEPTH_SAMPLED, up::TextureUses::DEPTH_SAMPLED),
    (
        TextureUses::STENCIL_SAMPLED,
        up::TextureUses::STENCIL_SAMPLED,
    ),
];

fn buffer_conflict(
    buffer_id: u64,
    current_state: BufferUses,
    new_state: BufferUses,
) -> ResourceUsageCompatibilityError {
    ResourceUsageCompatibilityError::Buffer {
        buffer_id,
        invalid_use: InvalidUse {
            current_state,
            new_state,
        },
    }
}

fn texture_conflict(
    texture_id: u64,
    current_state: TextureUses,
    new_state: TextureUses,
) -> ResourceUsageCompatibilityError {
    ResourceUsageCompatibilityError::Texture {
        texture_id,
        invalid_use: InvalidUse {
            current_state,
            new_state,
        },
    }
}

fn unsupported_texture(
    texture_id: u64,
    uses: TextureUses,
) -> ResourceUsageCompatibilityError {
    ResourceUsageCompatibilityError::UnsupportedTextureUses { texture_id, uses }
}

/// Upstream `ResourceUses::is_invalid` default (`track/mod.rs` ~335-338),
/// evaluated on the oracle's `BufferUses` bits.
fn upstream_buffer_invalid(bits: u16) -> bool {
    let uses = up::BufferUses::from_bits(bits).unwrap();
    (uses & up::BufferUses::EXCLUSIVE).bits() != 0 && uses.bits().count_ones() != 1
}

/// Upstream `impl ResourceUses for TextureUses::is_invalid` (`track/texture.rs`
/// ~71-82), evaluated on the oracle's `TextureUses` bits.
fn upstream_texture_invalid(bits: u32) -> bool {
    let uses = up::TextureUses::from_bits(bits).unwrap();
    let count = uses.bits().count_ones();
    let any_exclusive = (uses & up::TextureUses::EXCLUSIVE).bits() != 0;
    let valid_ds = [
        up::TextureUses::DEPTH_WRITE | up::TextureUses::STENCIL_WRITE,
        up::TextureUses::DEPTH_WRITE | up::TextureUses::STENCIL_READ,
        up::TextureUses::STENCIL_WRITE | up::TextureUses::DEPTH_READ,
        up::TextureUses::DEPTH_WRITE | up::TextureUses::RESOURCE | up::TextureUses::STENCIL_READ,
        up::TextureUses::STENCIL_WRITE | up::TextureUses::RESOURCE | up::TextureUses::DEPTH_READ,
        up::TextureUses::DEPTH_WRITE
            | up::TextureUses::RESOURCE
            | up::TextureUses::STENCIL_READ
            | up::TextureUses::STENCIL_SAMPLED,
        up::TextureUses::STENCIL_WRITE
            | up::TextureUses::RESOURCE
            | up::TextureUses::DEPTH_READ
            | up::TextureUses::DEPTH_SAMPLED,
    ];
    let depth_or_stencil_write =
        up::TextureUses::DEPTH_WRITE | up::TextureUses::STENCIL_WRITE;

    (any_exclusive && count != 1)
        || ((uses & depth_or_stencil_write).bits() != 0
            && count != 1
            && !valid_ds.contains(&uses))
}

// ---------------------------------------------------------------------------
// Flag bits, masks and bitflags-style API
// ---------------------------------------------------------------------------

#[test]
fn buffer_flag_bits_and_masks_match_wgpu_types() {
    assert_eq!(BUFFER_FLAGS.len(), 16);
    let mut index: usize = 0;
    while index < BUFFER_FLAGS.len() {
        let (ours, upstream) = BUFFER_FLAGS[index];
        assert_eq!(ours.bits(), 1u16 << index, "buffer flag {index} bit position");
        assert_eq!(
            upstream.bits(),
            1u16 << index,
            "upstream buffer flag {index} bit position"
        );
        assert_eq!(ours.bits(), upstream.bits(), "buffer flag {index} bits");
        assert_eq!(BufferUses::from_bits(ours.bits()), Some(ours));
        index += 1;
    }

    assert_eq!(BufferUses::KNOWN.bits(), 0xFFFF);
    assert_eq!(BufferUses::all(), BufferUses::KNOWN);
    assert_eq!(BufferUses::all().bits(), up::BufferUses::all().bits());

    assert_eq!(BufferUses::INCLUSIVE.bits(), up::BufferUses::INCLUSIVE.bits());
    assert_eq!(BufferUses::EXCLUSIVE.bits(), up::BufferUses::EXCLUSIVE.bits());
    assert_eq!(BufferUses::INCLUSIVE.bits(), 45_813);
    assert_eq!(BufferUses::EXCLUSIVE.bits(), 2_314);
    assert_eq!(
        BufferUses::INCLUSIVE.intersection(BufferUses::EXCLUSIVE),
        BufferUses::empty()
    );

    let mut union = BufferUses::empty();
    for (flag, _) in BUFFER_FLAGS {
        union = union.union(flag);
    }
    assert_eq!(union, BufferUses::KNOWN);
    assert_eq!(
        BufferUses::INCLUSIVE
            .union(BufferUses::EXCLUSIVE)
            .union(BufferUses::QUERY_RESOLVE)
            .union(BufferUses::ACCELERATION_STRUCTURE_QUERY),
        BufferUses::KNOWN
    );
}

#[test]
fn texture_flag_bits_and_masks_match_wgpu_types() {
    assert_eq!(TEXTURE_FLAGS.len(), 19);
    let mut index: usize = 0;
    while index < TEXTURE_FLAGS.len() {
        let (ours, upstream) = TEXTURE_FLAGS[index];
        assert_eq!(ours.bits(), 1u32 << index, "texture flag {index} bit position");
        assert_eq!(
            upstream.bits(),
            1u32 << index,
            "upstream texture flag {index} bit position"
        );
        assert_eq!(ours.bits(), upstream.bits(), "texture flag {index} bits");
        assert_eq!(TextureUses::from_bits(ours.bits()), Some(ours));
        index += 1;
    }

    assert_eq!(TextureUses::KNOWN.bits(), 0x7FFFF);
    assert_eq!(TextureUses::all(), TextureUses::KNOWN);
    assert_eq!(TextureUses::all().bits(), up::TextureUses::all().bits());

    assert_eq!(TextureUses::INCLUSIVE.bits(), up::TextureUses::INCLUSIVE.bits());
    assert_eq!(TextureUses::EXCLUSIVE.bits(), up::TextureUses::EXCLUSIVE.bits());
    assert_eq!(TextureUses::INCLUSIVE.bits(), 1_364);
    assert_eq!(TextureUses::EXCLUSIVE.bits(), 14_378);
    assert_eq!(
        TextureUses::INCLUSIVE.intersection(TextureUses::EXCLUSIVE),
        TextureUses::empty()
    );

    assert_eq!(TextureUses::SCOPE_UNSUPPORTED.bits(), 114_688);
    assert_eq!(
        TextureUses::SCOPE_UNSUPPORTED,
        TextureUses::TRANSIENT
            .union(TextureUses::COMPLEX)
            .union(TextureUses::UNKNOWN)
    );
    assert_eq!(
        TextureUses::KNOWN.intersection(TextureUses::SCOPE_UNSUPPORTED),
        TextureUses::SCOPE_UNSUPPORTED
    );

    let mut union = TextureUses::empty();
    for (flag, _) in TEXTURE_FLAGS {
        union = union.union(flag);
    }
    assert_eq!(union, TextureUses::KNOWN);

    let neither = TextureUses::KNOWN
        .difference(TextureUses::INCLUSIVE.union(TextureUses::EXCLUSIVE));
    assert_eq!(
        neither,
        TextureUses::UNINITIALIZED
            .union(TextureUses::DEPTH_WRITE)
            .union(TextureUses::STENCIL_WRITE)
            .union(TextureUses::TRANSIENT)
            .union(TextureUses::COMPLEX)
            .union(TextureUses::UNKNOWN)
            .union(TextureUses::DEPTH_SAMPLED)
            .union(TextureUses::STENCIL_SAMPLED)
    );
    assert_eq!(neither.count(), 8);
}

#[test]
fn buffer_flag_set_operations_and_bitflags_api() {
    let empty = BufferUses::empty();
    assert!(empty.is_empty());
    assert_eq!(empty, BufferUses::default());
    assert_eq!(empty.bits(), 0);
    assert!(BufferUses::all().is_all());
    assert!(!empty.is_all());
    assert!(!BufferUses::UNIFORM.is_all());
    assert_eq!(BufferUses::all().count(), 16);

    let uv = BufferUses::UNIFORM.union(BufferUses::VERTEX);
    assert_eq!(uv, BufferUses::UNIFORM | BufferUses::VERTEX);
    assert_eq!(
        uv.bits(),
        BufferUses::UNIFORM.bits() | BufferUses::VERTEX.bits()
    );
    assert_eq!(BufferUses::from_bits(uv.bits()), Some(uv));
    assert!(uv.contains(BufferUses::UNIFORM));
    assert!(uv.contains(uv));
    assert!(!uv.contains(BufferUses::INDEX));
    assert!(uv.intersects(BufferUses::VERTEX));
    assert!(uv.intersects(BufferUses::INCLUSIVE));
    assert!(!uv.intersects(BufferUses::INDEX));
    assert_eq!(uv.intersection(BufferUses::VERTEX), BufferUses::VERTEX);
    assert_eq!(uv & BufferUses::UNIFORM, BufferUses::UNIFORM);
    assert_eq!(uv.difference(BufferUses::VERTEX), BufferUses::UNIFORM);
    assert_eq!(uv.count(), 2);
    assert_eq!(BufferUses::empty().complement(), BufferUses::all());
    assert_eq!(BufferUses::all().complement(), BufferUses::empty());
    assert_eq!(uv.complement(), BufferUses::all().difference(uv));
    assert_eq!(uv.complement().complement(), uv);

    // A BufferUses is a u16 with all 16 bits defined, so from_bits always
    // succeeds and there are no unknown bits to retain or truncate.
    assert_eq!(BufferUses::from_bits(0xFFFF), Some(BufferUses::all()));
    assert_eq!(BufferUses::from_bits_truncate(0xFFFF), BufferUses::all());
    assert_eq!(BufferUses::from_bits_retain(0xFFFF), BufferUses::all());
    assert!(!BufferUses::all().contains_unknown_bits());
    assert_eq!(BufferUses::all().unknown_bits(), BufferUses::empty());
}

#[test]
fn texture_flag_set_operations_and_bitflags_api() {
    let empty = TextureUses::empty();
    assert!(empty.is_empty());
    assert_eq!(empty, TextureUses::default());
    assert_eq!(empty.bits(), 0);
    assert!(TextureUses::all().is_all());
    assert!(!empty.is_all());
    assert_eq!(TextureUses::all().count(), 19);

    let rd = TextureUses::RESOURCE.union(TextureUses::DEPTH_READ);
    assert_eq!(rd, TextureUses::RESOURCE | TextureUses::DEPTH_READ);
    assert_eq!(
        rd.bits(),
        TextureUses::RESOURCE.bits() | TextureUses::DEPTH_READ.bits()
    );
    assert_eq!(TextureUses::from_bits(rd.bits()), Some(rd));
    assert!(rd.contains(TextureUses::RESOURCE));
    assert!(rd.contains(rd));
    assert!(!rd.contains(TextureUses::COPY_SRC));
    assert!(rd.intersects(TextureUses::DEPTH_READ));
    assert!(rd.intersects(TextureUses::INCLUSIVE));
    assert!(!rd.intersects(TextureUses::COLOR_TARGET));
    assert_eq!(rd.intersection(TextureUses::DEPTH_READ), TextureUses::DEPTH_READ);
    assert_eq!(rd & TextureUses::RESOURCE, TextureUses::RESOURCE);
    assert_eq!(rd.difference(TextureUses::DEPTH_READ), TextureUses::RESOURCE);
    assert_eq!(rd.count(), 2);
    assert_eq!(TextureUses::empty().complement(), TextureUses::all());
    assert_eq!(TextureUses::all().complement(), TextureUses::empty());
    assert_eq!(rd.complement(), TextureUses::all().difference(rd));
    assert_eq!(rd.complement().complement(), rd);

    // Unknown bits (above the 19 known bits): from_bits rejects, truncate
    // masks, retain keeps.
    assert_eq!(TextureUses::from_bits(0x80000), None);
    assert_eq!(TextureUses::from_bits(0xFFFF_FFFF), None);
    assert_eq!(TextureUses::from_bits(0x7FFFF), Some(TextureUses::all()));
    assert_eq!(TextureUses::from_bits_truncate(0xFFFF_FFFF), TextureUses::all());
    let unknown = TextureUses::from_bits_retain(1u32 << 19);
    assert!(unknown.contains_unknown_bits());
    assert_eq!(unknown.unknown_bits(), TextureUses::from_bits_retain(1u32 << 19));
    assert_eq!(unknown.bits(), 1u32 << 19);
    assert_eq!(unknown.complement(), TextureUses::all());
    assert_eq!(
        TextureUses::from_bits_retain((1u32 << 19) | TextureUses::RESOURCE.bits())
            .unknown_bits()
            .bits(),
        1u32 << 19
    );
}

#[test]
fn is_all_ignores_retained_unknown_bits_like_bitflags_2() {
    // bitflags 2.x defines `is_all()` as `contains(all())`; bits retained
    // outside the known flag set do not affect it.
    let all_texture_bits = TextureUses::all().bits();
    let retained = TextureUses::from_bits_retain(all_texture_bits | (1u32 << 19));
    assert!(retained.contains_unknown_bits());
    assert_eq!(retained.unknown_bits().bits(), 1u32 << 19);
    assert!(retained.contains(TextureUses::all()));
    assert!(retained.is_all());

    // Unknown bits do not make a partial or empty state "all".
    let partial = TextureUses::from_bits_retain(TextureUses::RESOURCE.bits() | (1u32 << 19));
    assert!(!partial.is_all());
    let unknown_only = TextureUses::from_bits_retain(1u32 << 19);
    assert!(!unknown_only.is_all());
    // Every known bit except one is not all, even with an unknown bit set.
    let missing_one = TextureUses::from_bits_retain(
        (all_texture_bits & !TextureUses::RESOURCE.bits()) | (1u32 << 19),
    );
    assert!(!missing_one.is_all());

    // BufferUses is a complete u16 (all 16 bits are known flags), so a
    // retained value is either all 16 known bits or not; the predicate still
    // uses contains(KNOWN).
    assert!(BufferUses::from_bits_retain(0xFFFF).is_all());
    assert!(!BufferUses::from_bits_retain(0xFFFE).is_all());
    assert!(!BufferUses::from_bits_retain(0).is_all());
}

#[test]
fn buffer_inclusive_and_exclusive_membership_matches_upstream_masks() {
    let inclusive_expected = [
        BufferUses::MAP_READ,
        BufferUses::COPY_SRC,
        BufferUses::INDEX,
        BufferUses::VERTEX,
        BufferUses::UNIFORM,
        BufferUses::STORAGE_READ_ONLY,
        BufferUses::INDIRECT,
        BufferUses::BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT,
        BufferUses::TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT,
        BufferUses::RAY_TRACING_PIPELINE_SHADER_DATA,
    ];
    let exclusive_expected = [
        BufferUses::MAP_WRITE,
        BufferUses::COPY_DST,
        BufferUses::STORAGE_READ_WRITE,
        BufferUses::ACCELERATION_STRUCTURE_SCRATCH,
    ];

    for (flag, _) in BUFFER_FLAGS {
        let in_inclusive = inclusive_expected.contains(&flag);
        let in_exclusive = exclusive_expected.contains(&flag);
        assert_eq!(
            BufferUses::INCLUSIVE.contains(flag),
            in_inclusive,
            "INCLUSIVE membership of {flag:?}"
        );
        assert_eq!(
            BufferUses::EXCLUSIVE.contains(flag),
            in_exclusive,
            "EXCLUSIVE membership of {flag:?}"
        );
        assert!(!(in_inclusive && in_exclusive));
    }
    assert_eq!(inclusive_expected.len(), 10);
    assert_eq!(exclusive_expected.len(), 4);
    assert_eq!(BufferUses::INCLUSIVE.count(), 10);
    assert_eq!(BufferUses::EXCLUSIVE.count(), 4);
    // The two flags in neither mask are neutral for the compatibility rule.
    assert!(!BufferUses::INCLUSIVE.contains(BufferUses::QUERY_RESOLVE));
    assert!(!BufferUses::EXCLUSIVE.contains(BufferUses::QUERY_RESOLVE));
    assert!(!BufferUses::INCLUSIVE.contains(BufferUses::ACCELERATION_STRUCTURE_QUERY));
    assert!(!BufferUses::EXCLUSIVE.contains(BufferUses::ACCELERATION_STRUCTURE_QUERY));
}

#[test]
fn texture_inclusive_and_exclusive_membership_matches_upstream_masks() {
    let inclusive_expected = [
        TextureUses::COPY_SRC,
        TextureUses::RESOURCE,
        TextureUses::DEPTH_READ,
        TextureUses::STENCIL_READ,
        TextureUses::STORAGE_READ_ONLY,
    ];
    let exclusive_expected = [
        TextureUses::PRESENT,
        TextureUses::COPY_DST,
        TextureUses::COLOR_TARGET,
        TextureUses::STORAGE_WRITE_ONLY,
        TextureUses::STORAGE_READ_WRITE,
        TextureUses::STORAGE_ATOMIC,
    ];
    let neither_expected = [
        TextureUses::UNINITIALIZED,
        TextureUses::DEPTH_WRITE,
        TextureUses::STENCIL_WRITE,
        TextureUses::TRANSIENT,
        TextureUses::COMPLEX,
        TextureUses::UNKNOWN,
        TextureUses::DEPTH_SAMPLED,
        TextureUses::STENCIL_SAMPLED,
    ];

    for (flag, _) in TEXTURE_FLAGS {
        let in_inclusive = inclusive_expected.contains(&flag);
        let in_exclusive = exclusive_expected.contains(&flag);
        let in_neither = neither_expected.contains(&flag);
        assert_eq!(
            TextureUses::INCLUSIVE.contains(flag),
            in_inclusive,
            "INCLUSIVE membership of {flag:?}"
        );
        assert_eq!(
            TextureUses::EXCLUSIVE.contains(flag),
            in_exclusive,
            "EXCLUSIVE membership of {flag:?}"
        );
        assert_eq!(in_inclusive, !in_exclusive && !in_neither);
        assert_eq!(in_exclusive, !in_inclusive && !in_neither);
        assert_eq!(in_neither, !in_inclusive && !in_exclusive);
    }
    assert_eq!(inclusive_expected.len(), 5);
    assert_eq!(exclusive_expected.len(), 6);
    assert_eq!(neither_expected.len(), 8);
    assert_eq!(TextureUses::INCLUSIVE.count(), 5);
    assert_eq!(TextureUses::EXCLUSIVE.count(), 6);

    // Upstream quirk kept exactly: STORAGE_READ_ONLY is documented as
    // exclusive but is a member of INCLUSIVE, not EXCLUSIVE.
    assert!(TextureUses::INCLUSIVE.contains(TextureUses::STORAGE_READ_ONLY));
    assert!(!TextureUses::EXCLUSIVE.contains(TextureUses::STORAGE_READ_ONLY));
}

// ---------------------------------------------------------------------------
// is_invalid: differential and explicit cases
// ---------------------------------------------------------------------------

#[test]
fn buffer_is_invalid_matches_upstream_base_rule_exhaustively() {
    let mut bits: u32 = 0;
    while bits <= 0xFFFF {
        let b = bits as u16;
        let ours = BufferUses::from_bits(b).unwrap();
        let upstream = up::BufferUses::from_bits(b).unwrap();
        assert_eq!(ours.bits(), upstream.bits());
        assert_eq!(
            ours.any_exclusive(),
            (upstream & up::BufferUses::EXCLUSIVE).bits() != 0
        );
        assert_eq!(ours.count(), upstream.bits().count_ones());
        assert_eq!(
            ours.is_invalid(),
            upstream_buffer_invalid(b),
            "BufferUses({b:#06x})"
        );
        bits += 1;
    }
    // The oracle has both outcomes.
    assert!(!upstream_buffer_invalid(0));
    assert!(upstream_buffer_invalid(BufferUses::EXCLUSIVE.bits()));
    assert!(!upstream_buffer_invalid(BufferUses::COPY_DST.bits()));
    assert!(upstream_buffer_invalid(
        BufferUses::COPY_DST.union(BufferUses::VERTEX).bits()
    ));
}

#[test]
fn texture_is_invalid_matches_upstream_rule_exhaustively() {
    let unsupported = (up::TextureUses::TRANSIENT
        | up::TextureUses::COMPLEX
        | up::TextureUses::UNKNOWN)
        .bits();
    let mut bits: u32 = 0;
    while bits <= 0x7FFFF {
        let ours = TextureUses::from_bits(bits).unwrap();
        let upstream = up::TextureUses::from_bits(bits).unwrap();
        assert_eq!(ours.bits(), upstream.bits());
        assert_eq!(
            ours.any_exclusive(),
            (upstream & up::TextureUses::EXCLUSIVE).bits() != 0
        );
        assert_eq!(
            ours.is_invalid(),
            upstream_texture_invalid(bits),
            "TextureUses({bits:#08x})"
        );
        assert_eq!(
            ours.is_supported_scope_input(),
            (bits & unsupported) == 0,
            "support of TextureUses({bits:#08x})"
        );
        bits += 1;
    }
    // The oracle has both outcomes.
    assert!(!upstream_texture_invalid(0));
    assert!(upstream_texture_invalid(TextureUses::EXCLUSIVE.bits()));
    assert!(!upstream_texture_invalid(TextureUses::COLOR_TARGET.bits()));
    assert!(upstream_texture_invalid(
        TextureUses::COLOR_TARGET.union(TextureUses::RESOURCE).bits()
    ));
}

#[test]
fn buffer_explicit_compatibility_cases() {
    // Task-pinned exclusive conflicts.
    assert!(BufferUses::COPY_DST.union(BufferUses::VERTEX).is_invalid());
    assert!(BufferUses::STORAGE_READ_WRITE
        .union(BufferUses::UNIFORM)
        .is_invalid());
    assert!(BufferUses::MAP_WRITE.union(BufferUses::UNIFORM).is_invalid());
    assert!(BufferUses::ACCELERATION_STRUCTURE_SCRATCH
        .union(BufferUses::COPY_SRC)
        .is_invalid());
    assert!(BufferUses::COPY_DST
        .union(BufferUses::STORAGE_READ_WRITE)
        .is_invalid());
    assert!(BufferUses::EXCLUSIVE.is_invalid());
    assert!(BufferUses::EXCLUSIVE.union(BufferUses::COPY_DST).is_invalid());

    // Valid inclusive combinations.
    assert!(!BufferUses::UNIFORM
        .union(BufferUses::VERTEX)
        .union(BufferUses::INDEX)
        .is_invalid());
    assert!(!BufferUses::STORAGE_READ_ONLY
        .union(BufferUses::UNIFORM)
        .is_invalid());
    assert!(!BufferUses::COPY_SRC
        .union(BufferUses::UNIFORM)
        .union(BufferUses::INDIRECT)
        .is_invalid());
    assert!(!BufferUses::QUERY_RESOLVE
        .union(BufferUses::UNIFORM)
        .is_invalid());
    assert!(!BufferUses::QUERY_RESOLVE
        .union(BufferUses::ACCELERATION_STRUCTURE_QUERY)
        .is_invalid());
    assert!(!BufferUses::INCLUSIVE.is_invalid());
    assert!(!BufferUses::INCLUSIVE
        .union(BufferUses::QUERY_RESOLVE)
        .union(BufferUses::ACCELERATION_STRUCTURE_QUERY)
        .is_invalid());
    let all_inclusive = BufferUses::MAP_READ
        .union(BufferUses::COPY_SRC)
        .union(BufferUses::INDEX)
        .union(BufferUses::VERTEX)
        .union(BufferUses::UNIFORM)
        .union(BufferUses::STORAGE_READ_ONLY)
        .union(BufferUses::INDIRECT)
        .union(BufferUses::BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT)
        .union(BufferUses::TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT)
        .union(BufferUses::RAY_TRACING_PIPELINE_SHADER_DATA);
    assert_eq!(all_inclusive, BufferUses::INCLUSIVE);
    assert!(!all_inclusive.is_invalid());

    // Every single flag is valid on its own, including exclusive flags.
    for (flag, _) in BUFFER_FLAGS {
        assert!(!flag.is_invalid(), "single flag {flag:?}");
    }

    // Repeating the same exclusive use is still a single bit.
    assert!(!BufferUses::COPY_DST
        .union(BufferUses::COPY_DST)
        .is_invalid());
    assert!(!BufferUses::MAP_WRITE
        .union(BufferUses::MAP_WRITE)
        .is_invalid());

    // Neutral flags do not make an exclusive flag compatible.
    assert!(BufferUses::QUERY_RESOLVE
        .union(BufferUses::COPY_DST)
        .is_invalid());
    assert!(BufferUses::ACCELERATION_STRUCTURE_QUERY
        .union(BufferUses::STORAGE_READ_WRITE)
        .is_invalid());
}

#[test]
fn texture_explicit_compatibility_cases() {
    // Exclusive conflicts.
    assert!(TextureUses::COLOR_TARGET
        .union(TextureUses::RESOURCE)
        .is_invalid());
    assert!(TextureUses::COPY_DST
        .union(TextureUses::RESOURCE)
        .is_invalid());
    assert!(TextureUses::PRESENT
        .union(TextureUses::COPY_SRC)
        .is_invalid());
    assert!(TextureUses::STORAGE_WRITE_ONLY
        .union(TextureUses::RESOURCE)
        .is_invalid());
    assert!(TextureUses::STORAGE_READ_WRITE
        .union(TextureUses::RESOURCE)
        .is_invalid());
    assert!(TextureUses::STORAGE_ATOMIC
        .union(TextureUses::STORAGE_READ_ONLY)
        .is_invalid());
    assert!(TextureUses::COLOR_TARGET
        .union(TextureUses::COPY_DST)
        .is_invalid());
    assert!(TextureUses::EXCLUSIVE.is_invalid());

    // Valid inclusive combinations.
    assert!(!TextureUses::DEPTH_READ
        .union(TextureUses::RESOURCE)
        .is_invalid());
    assert!(!TextureUses::COPY_SRC
        .union(TextureUses::RESOURCE)
        .is_invalid());
    assert!(!TextureUses::STORAGE_READ_ONLY
        .union(TextureUses::RESOURCE)
        .is_invalid());
    assert!(!TextureUses::RESOURCE
        .union(TextureUses::DEPTH_READ)
        .union(TextureUses::STENCIL_READ)
        .union(TextureUses::COPY_SRC)
        .union(TextureUses::STORAGE_READ_ONLY)
        .is_invalid());
    assert!(!TextureUses::INCLUSIVE.is_invalid());

    // UNINITIALIZED behaves as an ordinary non-exclusive state.
    assert!(!TextureUses::UNINITIALIZED
        .union(TextureUses::RESOURCE)
        .is_invalid());
    assert!(!TextureUses::UNINITIALIZED
        .union(TextureUses::DEPTH_READ)
        .is_invalid());
    assert!(TextureUses::UNINITIALIZED
        .union(TextureUses::COPY_DST)
        .is_invalid());

    // *_SAMPLED flags are non-exclusive and do not by themselves invalidate.
    assert!(!TextureUses::DEPTH_READ
        .union(TextureUses::DEPTH_SAMPLED)
        .is_invalid());
    assert!(!TextureUses::STENCIL_READ
        .union(TextureUses::STENCIL_SAMPLED)
        .is_invalid());
    assert!(!TextureUses::RESOURCE
        .union(TextureUses::DEPTH_SAMPLED)
        .union(TextureUses::STENCIL_SAMPLED)
        .is_invalid());

    // Every single defined flag is valid on its own, including exclusive and
    // tracker-only flags (is_invalid is not an input-validation predicate).
    for (flag, _) in TEXTURE_FLAGS {
        assert!(!flag.is_invalid(), "single flag {flag:?}");
    }

    // Repeating the same exclusive use is still a single bit.
    assert!(!TextureUses::COLOR_TARGET
        .union(TextureUses::COLOR_TARGET)
        .is_invalid());
    assert!(!TextureUses::PRESENT
        .union(TextureUses::PRESENT)
        .is_invalid());
    assert!(!TextureUses::STORAGE_ATOMIC
        .union(TextureUses::STORAGE_ATOMIC)
        .is_invalid());
}

#[test]
fn texture_depth_stencil_valid_ds_combinations() {
    let valid_ds = [
        TextureUses::DEPTH_WRITE.union(TextureUses::STENCIL_WRITE),
        TextureUses::DEPTH_WRITE.union(TextureUses::STENCIL_READ),
        TextureUses::STENCIL_WRITE.union(TextureUses::DEPTH_READ),
        TextureUses::DEPTH_WRITE
            .union(TextureUses::RESOURCE)
            .union(TextureUses::STENCIL_READ),
        TextureUses::STENCIL_WRITE
            .union(TextureUses::RESOURCE)
            .union(TextureUses::DEPTH_READ),
        TextureUses::DEPTH_WRITE
            .union(TextureUses::RESOURCE)
            .union(TextureUses::STENCIL_READ)
            .union(TextureUses::STENCIL_SAMPLED),
        TextureUses::STENCIL_WRITE
            .union(TextureUses::RESOURCE)
            .union(TextureUses::DEPTH_READ)
            .union(TextureUses::DEPTH_SAMPLED),
    ];
    for combo in valid_ds {
        assert!(!combo.is_invalid(), "valid_ds combo {combo:?}");
    }

    // Single write states (one bit) are valid.
    assert!(!TextureUses::DEPTH_WRITE.is_invalid());
    assert!(!TextureUses::STENCIL_WRITE.is_invalid());

    // Near misses and extra bits are invalid.
    assert!(TextureUses::DEPTH_WRITE
        .union(TextureUses::RESOURCE)
        .is_invalid());
    assert!(TextureUses::STENCIL_WRITE
        .union(TextureUses::RESOURCE)
        .is_invalid());
    assert!(TextureUses::DEPTH_WRITE
        .union(TextureUses::DEPTH_READ)
        .is_invalid());
    assert!(TextureUses::STENCIL_WRITE
        .union(TextureUses::STENCIL_READ)
        .is_invalid());
    assert!(TextureUses::DEPTH_WRITE
        .union(TextureUses::STENCIL_WRITE)
        .union(TextureUses::RESOURCE)
        .is_invalid());
    assert!(TextureUses::DEPTH_WRITE
        .union(TextureUses::RESOURCE)
        .union(TextureUses::STENCIL_SAMPLED)
        .is_invalid());
    assert!(TextureUses::STENCIL_WRITE
        .union(TextureUses::RESOURCE)
        .union(TextureUses::DEPTH_SAMPLED)
        .is_invalid());
    // Wrong sampled aspect and extra sampled flag break valid_ds membership.
    assert!(TextureUses::STENCIL_WRITE
        .union(TextureUses::RESOURCE)
        .union(TextureUses::DEPTH_READ)
        .union(TextureUses::STENCIL_SAMPLED)
        .is_invalid());
    assert!(TextureUses::DEPTH_WRITE
        .union(TextureUses::RESOURCE)
        .union(TextureUses::STENCIL_READ)
        .union(TextureUses::STENCIL_SAMPLED)
        .union(TextureUses::DEPTH_SAMPLED)
        .is_invalid());
    // Any EXCLUSIVE flag with a depth/stencil write is still invalid.
    assert!(TextureUses::COLOR_TARGET
        .union(TextureUses::DEPTH_WRITE)
        .is_invalid());
}

// ---------------------------------------------------------------------------
// UsageScope: add / query / clear
// ---------------------------------------------------------------------------

#[test]
fn new_scope_is_empty_and_queries_return_none() {
    let scope = UsageScope::new();
    assert_eq!(scope, UsageScope::default());
    assert!(scope.is_empty());
    assert_eq!(scope.len(), 0);
    assert_eq!(scope.buffer_len(), 0);
    assert_eq!(scope.texture_len(), 0);
    assert_eq!(scope.query_buffer(0), None);
    assert_eq!(scope.query_texture(0), None);
    assert!(scope.buffer_entries().is_empty());
    assert!(scope.texture_entries().is_empty());
}

#[test]
fn add_buffer_accumulates_inclusive_uses_and_queries() {
    let mut scope = UsageScope::new();
    assert_eq!(scope.add_buffer(7, BufferUses::UNIFORM), Ok(()));
    assert_eq!(scope.query_buffer(7), Some(BufferUses::UNIFORM));
    assert_eq!(scope.query_buffer(8), None);

    assert_eq!(scope.add_buffer(7, BufferUses::VERTEX), Ok(()));
    let uv = BufferUses::UNIFORM.union(BufferUses::VERTEX);
    assert_eq!(scope.query_buffer(7), Some(uv));
    assert_eq!(scope.add_buffer(7, BufferUses::INDEX), Ok(()));
    let uvi = uv.union(BufferUses::INDEX);
    assert_eq!(scope.query_buffer(7), Some(uvi));
    // Re-adding an already-present inclusive use changes nothing.
    assert_eq!(scope.add_buffer(7, BufferUses::UNIFORM), Ok(()));
    assert_eq!(scope.query_buffer(7), Some(uvi));

    assert!(!scope.is_empty());
    assert_eq!(scope.buffer_len(), 1);
    assert_eq!(scope.texture_len(), 0);
    assert_eq!(scope.len(), 1);
}

#[test]
fn add_buffer_exclusive_conflict_payload_and_state_unchanged() {
    let mut scope = UsageScope::new();
    assert_eq!(
        scope.add_buffer(3, BufferUses::UNIFORM.union(BufferUses::VERTEX)),
        Ok(())
    );
    let before = scope.clone();
    let current = BufferUses::UNIFORM.union(BufferUses::VERTEX);
    assert_eq!(
        scope.add_buffer(3, BufferUses::COPY_DST),
        Err(buffer_conflict(3, current, BufferUses::COPY_DST))
    );
    assert_eq!(scope, before);
    assert_eq!(scope.query_buffer(3), Some(current));

    // Storing an exclusive then adding an inclusive use is also a conflict.
    let mut exclusive_first = UsageScope::new();
    assert_eq!(
        exclusive_first.add_buffer(1, BufferUses::STORAGE_READ_WRITE),
        Ok(())
    );
    assert_eq!(
        exclusive_first.add_buffer(1, BufferUses::UNIFORM),
        Err(buffer_conflict(
            1,
            BufferUses::STORAGE_READ_WRITE,
            BufferUses::UNIFORM
        ))
    );

    // Two different exclusive flags conflict.
    let mut two_exclusive = UsageScope::new();
    assert_eq!(two_exclusive.add_buffer(2, BufferUses::MAP_WRITE), Ok(()));
    assert_eq!(
        two_exclusive.add_buffer(2, BufferUses::COPY_DST),
        Err(buffer_conflict(
            2,
            BufferUses::MAP_WRITE,
            BufferUses::COPY_DST
        ))
    );
    assert_eq!(
        two_exclusive.query_buffer(2),
        Some(BufferUses::MAP_WRITE)
    );

    // The payload reports the pre-add current state, not the invalid union.
    let mut accumulated = UsageScope::new();
    accumulated.add_buffer(4, BufferUses::INDEX).unwrap();
    accumulated.add_buffer(4, BufferUses::VERTEX).unwrap();
    let current = BufferUses::INDEX.union(BufferUses::VERTEX);
    assert_eq!(
        accumulated.add_buffer(4, BufferUses::COPY_DST),
        Err(buffer_conflict(4, current, BufferUses::COPY_DST))
    );
    assert_eq!(accumulated.query_buffer(4), Some(current));
}

#[test]
fn add_buffer_repeated_same_exclusive_is_valid() {
    let exclusive_flags = [
        BufferUses::MAP_WRITE,
        BufferUses::COPY_DST,
        BufferUses::STORAGE_READ_WRITE,
        BufferUses::ACCELERATION_STRUCTURE_SCRATCH,
    ];
    for flag in exclusive_flags {
        let mut scope = UsageScope::new();
        assert_eq!(scope.add_buffer(1, flag), Ok(()));
        assert_eq!(scope.add_buffer(1, flag), Ok(()));
        assert_eq!(scope.add_buffer(1, flag), Ok(()));
        assert_eq!(scope.query_buffer(1), Some(flag));
    }
}

#[test]
fn add_buffer_invalid_first_use_is_totalized_conflict() {
    let mut scope = UsageScope::new();
    let combined = BufferUses::COPY_DST.union(BufferUses::VERTEX);
    assert_eq!(
        scope.add_buffer(5, combined),
        Err(buffer_conflict(5, BufferUses::empty(), combined))
    );
    assert_eq!(scope.query_buffer(5), None);
    assert!(scope.is_empty());

    // The EXCLUSIVE composite has four exclusive bits: invalid on first use.
    assert_eq!(
        scope.add_buffer(6, BufferUses::EXCLUSIVE),
        Err(buffer_conflict(
            6,
            BufferUses::empty(),
            BufferUses::EXCLUSIVE
        ))
    );
    assert!(scope.is_empty());

    // An invalid new state against an existing valid state reports the
    // existing state as current.
    let mut existing = UsageScope::new();
    existing.add_buffer(7, BufferUses::UNIFORM).unwrap();
    assert_eq!(
        existing.add_buffer(7, combined),
        Err(buffer_conflict(7, BufferUses::UNIFORM, combined))
    );
    assert_eq!(existing.query_buffer(7), Some(BufferUses::UNIFORM));
}

#[test]
fn all_buffer_flags_are_supported_scope_inputs() {
    for (flag, _) in BUFFER_FLAGS {
        assert!(flag.is_supported_scope_input());
        let mut scope = UsageScope::new();
        assert_eq!(scope.add_buffer(1, flag), Ok(()));
        assert_eq!(scope.query_buffer(1), Some(flag));
    }
    assert!(BufferUses::all().is_supported_scope_input());
    assert!(BufferUses::INCLUSIVE.is_supported_scope_input());
    assert!(BufferUses::EXCLUSIVE.is_supported_scope_input());
    assert!(BufferUses::from_bits(0xFFFF).is_some());
}

#[test]
fn add_texture_accumulates_valid_inclusive_uses() {
    let mut scope = UsageScope::new();
    assert_eq!(scope.add_texture(11, TextureUses::RESOURCE), Ok(()));
    assert_eq!(scope.add_texture(11, TextureUses::DEPTH_READ), Ok(()));
    assert_eq!(scope.add_texture(11, TextureUses::COPY_SRC), Ok(()));
    assert_eq!(
        scope.add_texture(11, TextureUses::STORAGE_READ_ONLY),
        Ok(())
    );
    let expected = TextureUses::RESOURCE
        .union(TextureUses::DEPTH_READ)
        .union(TextureUses::COPY_SRC)
        .union(TextureUses::STORAGE_READ_ONLY);
    assert_eq!(scope.query_texture(11), Some(expected));

    assert_eq!(scope.add_texture(12, TextureUses::STENCIL_READ), Ok(()));
    assert_eq!(
        scope.query_texture(12),
        Some(TextureUses::STENCIL_READ)
    );
    assert_eq!(scope.query_texture(99), None);
    assert_eq!(scope.texture_len(), 2);
    assert_eq!(scope.buffer_len(), 0);
    assert_eq!(scope.len(), 2);
    assert!(!scope.is_empty());
}

#[test]
fn add_texture_exclusive_conflicts_and_payload() {
    let mut scope = UsageScope::new();
    let current = TextureUses::RESOURCE.union(TextureUses::DEPTH_READ);
    scope.add_texture(2, current).unwrap();
    let before = scope.clone();
    assert_eq!(
        scope.add_texture(2, TextureUses::COLOR_TARGET),
        Err(texture_conflict(2, current, TextureUses::COLOR_TARGET))
    );
    assert_eq!(scope, before);
    assert_eq!(scope.query_texture(2), Some(current));

    // COPY_DST first, then RESOURCE.
    let mut dst_first = UsageScope::new();
    assert_eq!(dst_first.add_texture(1, TextureUses::COPY_DST), Ok(()));
    assert_eq!(
        dst_first.add_texture(1, TextureUses::RESOURCE),
        Err(texture_conflict(
            1,
            TextureUses::COPY_DST,
            TextureUses::RESOURCE
        ))
    );
    assert_eq!(dst_first.query_texture(1), Some(TextureUses::COPY_DST));

    // Two exclusive flags conflict.
    let mut two_exclusive = UsageScope::new();
    assert_eq!(
        two_exclusive.add_texture(1, TextureUses::STORAGE_ATOMIC),
        Ok(())
    );
    assert_eq!(
        two_exclusive.add_texture(1, TextureUses::STORAGE_READ_WRITE),
        Err(texture_conflict(
            1,
            TextureUses::STORAGE_ATOMIC,
            TextureUses::STORAGE_READ_WRITE
        ))
    );
    assert_eq!(
        two_exclusive.query_texture(1),
        Some(TextureUses::STORAGE_ATOMIC)
    );
}

#[test]
fn add_texture_repeated_same_exclusive_is_valid() {
    let exclusive_flags = [
        TextureUses::PRESENT,
        TextureUses::COPY_DST,
        TextureUses::COLOR_TARGET,
        TextureUses::STORAGE_WRITE_ONLY,
        TextureUses::STORAGE_READ_WRITE,
        TextureUses::STORAGE_ATOMIC,
    ];
    for flag in exclusive_flags {
        let mut scope = UsageScope::new();
        assert_eq!(scope.add_texture(4, flag), Ok(()));
        assert_eq!(scope.add_texture(4, flag), Ok(()));
        assert_eq!(scope.add_texture(4, flag), Ok(()));
        assert_eq!(scope.query_texture(4), Some(flag));
    }
}

#[test]
fn add_texture_depth_stencil_scope_uses() {
    // DEPTH_WRITE + STENCIL_READ + RESOURCE is one of upstream's valid_ds
    // combinations; adding the pieces in order reaches it.
    let mut scope = UsageScope::new();
    assert_eq!(scope.add_texture(1, TextureUses::DEPTH_WRITE), Ok(()));
    assert_eq!(scope.add_texture(1, TextureUses::STENCIL_READ), Ok(()));
    let dw_sr = TextureUses::DEPTH_WRITE.union(TextureUses::STENCIL_READ);
    assert_eq!(scope.query_texture(1), Some(dw_sr));
    assert_eq!(scope.add_texture(1, TextureUses::RESOURCE), Ok(()));
    let dw_sr_r = dw_sr.union(TextureUses::RESOURCE);
    assert_eq!(scope.query_texture(1), Some(dw_sr_r));
    assert_eq!(
        scope.add_texture(1, TextureUses::COLOR_TARGET),
        Err(texture_conflict(
            1,
            dw_sr_r,
            TextureUses::COLOR_TARGET
        ))
    );
    assert_eq!(scope.query_texture(1), Some(dw_sr_r));

    // DEPTH_WRITE | RESOURCE alone is invalid: current DEPTH_WRITE, new
    // RESOURCE.
    let mut dw = UsageScope::new();
    assert_eq!(dw.add_texture(2, TextureUses::DEPTH_WRITE), Ok(()));
    assert_eq!(
        dw.add_texture(2, TextureUses::RESOURCE),
        Err(texture_conflict(
            2,
            TextureUses::DEPTH_WRITE,
            TextureUses::RESOURCE
        ))
    );
    assert_eq!(dw.query_texture(2), Some(TextureUses::DEPTH_WRITE));

    // DEPTH_WRITE | STENCIL_WRITE is valid as one add, but adding RESOURCE to
    // it conflicts.
    let mut dsw = UsageScope::new();
    let both_writes = TextureUses::DEPTH_WRITE.union(TextureUses::STENCIL_WRITE);
    assert_eq!(dsw.add_texture(3, both_writes), Ok(()));
    assert_eq!(
        dsw.add_texture(3, TextureUses::RESOURCE),
        Err(texture_conflict(
            3,
            both_writes,
            TextureUses::RESOURCE
        ))
    );

    // DEPTH_READ | RESOURCE stays valid in the scope.
    let mut depth_read = UsageScope::new();
    assert_eq!(
        depth_read.add_texture(4, TextureUses::DEPTH_READ),
        Ok(())
    );
    assert_eq!(
        depth_read.add_texture(4, TextureUses::RESOURCE),
        Ok(())
    );
    assert_eq!(
        depth_read.query_texture(4),
        Some(TextureUses::DEPTH_READ.union(TextureUses::RESOURCE))
    );

    // The *_SAMPLED flags participate in valid_ds.
    let mut sampled = UsageScope::new();
    let sampled_dw = TextureUses::DEPTH_WRITE
        .union(TextureUses::RESOURCE)
        .union(TextureUses::STENCIL_READ)
        .union(TextureUses::STENCIL_SAMPLED);
    assert_eq!(sampled.add_texture(5, sampled_dw), Ok(()));
    assert_eq!(sampled.query_texture(5), Some(sampled_dw));
    assert_eq!(
        sampled.add_texture(5, TextureUses::DEPTH_SAMPLED),
        Err(texture_conflict(
            5,
            sampled_dw,
            TextureUses::DEPTH_SAMPLED
        ))
    );
}

#[test]
fn add_texture_invalid_first_use_is_totalized_conflict() {
    let mut scope = UsageScope::new();
    let combined = TextureUses::COLOR_TARGET.union(TextureUses::RESOURCE);
    assert_eq!(
        scope.add_texture(9, combined),
        Err(texture_conflict(9, TextureUses::empty(), combined))
    );
    assert_eq!(scope.query_texture(9), None);
    assert!(scope.is_empty());

    let bad_ds = TextureUses::DEPTH_WRITE.union(TextureUses::RESOURCE);
    assert_eq!(
        scope.add_texture(9, bad_ds),
        Err(texture_conflict(9, TextureUses::empty(), bad_ds))
    );
    assert_eq!(
        scope.add_texture(9, TextureUses::EXCLUSIVE),
        Err(texture_conflict(
            9,
            TextureUses::empty(),
            TextureUses::EXCLUSIVE
        ))
    );
    assert!(scope.is_empty());

    // Invalid new state against an existing valid state.
    let mut existing = UsageScope::new();
    existing.add_texture(10, TextureUses::RESOURCE).unwrap();
    assert_eq!(
        existing.add_texture(10, combined),
        Err(texture_conflict(10, TextureUses::RESOURCE, combined))
    );
    assert_eq!(existing.query_texture(10), Some(TextureUses::RESOURCE));
}

#[test]
fn add_texture_unsupported_flags_rejected() {
    let candidates = [
        TextureUses::TRANSIENT,
        TextureUses::COMPLEX,
        TextureUses::UNKNOWN,
        TextureUses::TRANSIENT.union(TextureUses::COPY_SRC),
        TextureUses::COMPLEX.union(TextureUses::RESOURCE),
        TextureUses::UNKNOWN.union(TextureUses::COLOR_TARGET),
        TextureUses::TRANSIENT
            .union(TextureUses::COMPLEX)
            .union(TextureUses::UNKNOWN),
        TextureUses(1u32 << 19),
        TextureUses(1u32 << 31),
        TextureUses(0xFFFF_FFFF),
        TextureUses(1u32 << 19).union(TextureUses::RESOURCE),
    ];
    for (index, uses) in candidates.iter().enumerate() {
        let id = 100 + index as u64;
        let mut scope = UsageScope::new();
        assert_eq!(
            scope.add_texture(id, *uses),
            Err(unsupported_texture(id, *uses)),
            "unsupported candidate {index}"
        );
        assert!(scope.is_empty());
        assert_eq!(scope.query_texture(id), None);
    }

    assert!(!TextureUses::TRANSIENT.is_supported_scope_input());
    assert!(!TextureUses::COMPLEX.is_supported_scope_input());
    assert!(!TextureUses::UNKNOWN.is_supported_scope_input());
    assert!(!TextureUses::TRANSIENT
        .union(TextureUses::RESOURCE)
        .is_supported_scope_input());
    assert!(!TextureUses::from_bits_retain(1u32 << 19).is_supported_scope_input());
    assert!(TextureUses::all().contains(TextureUses::SCOPE_UNSUPPORTED));
    assert!(!TextureUses::all().is_supported_scope_input());

    // Unsupported input is rejected before compatibility is considered and
    // leaves an existing tracked state untouched.
    let mut tracked = UsageScope::new();
    assert_eq!(tracked.add_texture(7, TextureUses::COPY_DST), Ok(()));
    let before = tracked.clone();
    let mixed = TextureUses::TRANSIENT.union(TextureUses::RESOURCE);
    assert_eq!(
        tracked.add_texture(7, mixed),
        Err(unsupported_texture(7, mixed))
    );
    assert_eq!(tracked, before);
    assert_eq!(tracked.query_texture(7), Some(TextureUses::COPY_DST));
}

#[test]
fn add_texture_tracker_sampled_and_uninitialized_flags_accepted() {
    // UNINITIALIZED is not in SCOPE_UNSUPPORTED and is handled as an ordinary
    // non-exclusive state, matching upstream's is_invalid rule.
    let mut scope = UsageScope::new();
    assert_eq!(scope.add_texture(1, TextureUses::UNINITIALIZED), Ok(()));
    assert_eq!(
        scope.query_texture(1),
        Some(TextureUses::UNINITIALIZED)
    );
    assert_eq!(scope.add_texture(1, TextureUses::RESOURCE), Ok(()));
    assert_eq!(
        scope.query_texture(1),
        Some(TextureUses::UNINITIALIZED.union(TextureUses::RESOURCE))
    );

    // DEPTH_SAMPLED / STENCIL_SAMPLED are accepted scope inputs.
    let mut depth_sampled = UsageScope::new();
    let dr_ds = TextureUses::DEPTH_READ.union(TextureUses::DEPTH_SAMPLED);
    assert_eq!(depth_sampled.add_texture(2, dr_ds), Ok(()));
    assert_eq!(depth_sampled.add_texture(2, TextureUses::RESOURCE), Ok(()));
    assert!(depth_sampled.query_texture(2).is_some());

    let mut stencil_sampled = UsageScope::new();
    let sr_ss = TextureUses::STENCIL_READ.union(TextureUses::STENCIL_SAMPLED);
    assert_eq!(stencil_sampled.add_texture(3, sr_ss), Ok(()));
    assert_eq!(stencil_sampled.query_texture(3), Some(sr_ss));

    // UNINITIALIZED does not rescue an exclusive conflict.
    let mut conflict = UsageScope::new();
    assert_eq!(conflict.add_texture(4, TextureUses::COPY_DST), Ok(()));
    assert_eq!(
        conflict.add_texture(4, TextureUses::UNINITIALIZED),
        Err(texture_conflict(
            4,
            TextureUses::COPY_DST,
            TextureUses::UNINITIALIZED
        ))
    );
    assert_eq!(conflict.query_texture(4), Some(TextureUses::COPY_DST));
}

#[test]
fn empty_usage_is_accepted_and_tracked() {
    let mut scope = UsageScope::new();
    assert_eq!(scope.add_buffer(1, BufferUses::empty()), Ok(()));
    assert_eq!(scope.query_buffer(1), Some(BufferUses::empty()));
    assert!(!scope.is_empty());
    assert_eq!(scope.buffer_len(), 1);
    assert_eq!(scope.buffer_entries(), vec![(1, BufferUses::empty())]);

    assert_eq!(scope.add_texture(1, TextureUses::empty()), Ok(()));
    assert_eq!(scope.query_texture(1), Some(TextureUses::empty()));
    assert_eq!(scope.texture_len(), 1);
    assert_eq!(scope.len(), 2);

    // A tracked empty state behaves like empty for later unions.
    assert_eq!(scope.add_buffer(1, BufferUses::UNIFORM), Ok(()));
    assert_eq!(scope.query_buffer(1), Some(BufferUses::UNIFORM));
    assert_eq!(scope.add_texture(1, TextureUses::RESOURCE), Ok(()));
    assert_eq!(scope.query_texture(1), Some(TextureUses::RESOURCE));
}

#[test]
fn query_clear_and_reuse() {
    let mut scope = UsageScope::new();
    scope.add_buffer(1, BufferUses::UNIFORM).unwrap();
    scope.add_buffer(2, BufferUses::COPY_DST).unwrap();
    scope.add_texture(1, TextureUses::COLOR_TARGET).unwrap();
    assert_eq!(scope.len(), 3);

    scope.clear();
    assert!(scope.is_empty());
    assert_eq!(scope.len(), 0);
    assert_eq!(scope.buffer_len(), 0);
    assert_eq!(scope.texture_len(), 0);
    assert_eq!(scope.query_buffer(1), None);
    assert_eq!(scope.query_buffer(2), None);
    assert_eq!(scope.query_texture(1), None);
    assert!(scope.buffer_entries().is_empty());
    assert!(scope.texture_entries().is_empty());
    assert_eq!(scope, UsageScope::new());

    // Reusable after clear.
    assert_eq!(scope.add_buffer(1, BufferUses::VERTEX), Ok(()));
    assert_eq!(scope.query_buffer(1), Some(BufferUses::VERTEX));
    assert_eq!(scope.add_texture(1, TextureUses::RESOURCE), Ok(()));
    assert_eq!(scope.query_texture(1), Some(TextureUses::RESOURCE));
}

#[test]
fn buffer_and_texture_ids_are_independent_namespaces() {
    let mut scope = UsageScope::new();
    assert_eq!(scope.add_buffer(1, BufferUses::UNIFORM), Ok(()));
    assert_eq!(scope.add_texture(1, TextureUses::RESOURCE), Ok(()));
    assert_eq!(scope.query_buffer(1), Some(BufferUses::UNIFORM));
    assert_eq!(scope.query_texture(1), Some(TextureUses::RESOURCE));
    assert_eq!(scope.buffer_len(), 1);
    assert_eq!(scope.texture_len(), 1);
    assert_eq!(scope.len(), 2);

    // A buffer conflict does not touch the texture with the same id.
    assert!(scope.add_buffer(1, BufferUses::COPY_DST).is_err());
    assert_eq!(scope.query_texture(1), Some(TextureUses::RESOURCE));
    // And a texture conflict does not touch the buffer with the same id.
    assert!(scope.add_texture(1, TextureUses::COLOR_TARGET).is_err());
    assert_eq!(scope.query_buffer(1), Some(BufferUses::UNIFORM));
}

#[test]
fn entries_are_sorted_by_ascending_id() {
    let mut scope = UsageScope::new();
    scope.add_buffer(9, BufferUses::UNIFORM).unwrap();
    scope.add_buffer(2, BufferUses::VERTEX).unwrap();
    scope.add_buffer(7, BufferUses::COPY_SRC).unwrap();
    scope.add_buffer(5, BufferUses::INDEX).unwrap();
    scope.add_texture(5, TextureUses::RESOURCE).unwrap();
    scope.add_texture(1, TextureUses::COPY_SRC).unwrap();
    scope.add_texture(9, TextureUses::DEPTH_READ).unwrap();
    scope.add_texture(3, TextureUses::STENCIL_READ).unwrap();

    assert_eq!(
        scope.buffer_entries(),
        vec![
            (2, BufferUses::VERTEX),
            (5, BufferUses::INDEX),
            (7, BufferUses::COPY_SRC),
            (9, BufferUses::UNIFORM),
        ]
    );
    assert_eq!(
        scope.texture_entries(),
        vec![
            (1, TextureUses::COPY_SRC),
            (3, TextureUses::STENCIL_READ),
            (5, TextureUses::RESOURCE),
            (9, TextureUses::DEPTH_READ),
        ]
    );
    assert_eq!(scope.buffer_len(), 4);
    assert_eq!(scope.texture_len(), 4);
    assert_eq!(scope.len(), 8);
}

// ---------------------------------------------------------------------------
// UsageScope: merge
// ---------------------------------------------------------------------------

#[test]
fn merge_combines_buffers_and_textures() {
    let mut a = UsageScope::new();
    a.add_buffer(1, BufferUses::UNIFORM).unwrap();
    a.add_buffer(4, BufferUses::COPY_SRC).unwrap();
    a.add_texture(1, TextureUses::RESOURCE).unwrap();

    let mut b = UsageScope::new();
    b.add_buffer(1, BufferUses::VERTEX).unwrap();
    b.add_buffer(2, BufferUses::INDEX).unwrap();
    b.add_texture(1, TextureUses::DEPTH_READ).unwrap();
    b.add_texture(3, TextureUses::COPY_SRC).unwrap();

    assert_eq!(a.merge(&b), Ok(()));
    assert_eq!(
        a.query_buffer(1),
        Some(BufferUses::UNIFORM.union(BufferUses::VERTEX))
    );
    assert_eq!(a.query_buffer(2), Some(BufferUses::INDEX));
    assert_eq!(a.query_buffer(4), Some(BufferUses::COPY_SRC));
    assert_eq!(
        a.query_texture(1),
        Some(TextureUses::RESOURCE.union(TextureUses::DEPTH_READ))
    );
    assert_eq!(a.query_texture(3), Some(TextureUses::COPY_SRC));
    assert_eq!(a.len(), 5);

    // The incoming scope is unchanged.
    assert_eq!(b.query_buffer(1), Some(BufferUses::VERTEX));
    assert_eq!(b.query_buffer(2), Some(BufferUses::INDEX));
    assert_eq!(b.query_texture(1), Some(TextureUses::DEPTH_READ));
    assert_eq!(b.len(), 4);
}

#[test]
fn merge_reports_lowest_conflicting_buffer_id() {
    let mut a = UsageScope::new();
    a.add_buffer(7, BufferUses::COPY_DST).unwrap();
    a.add_buffer(3, BufferUses::MAP_WRITE).unwrap();

    let mut b = UsageScope::new();
    b.add_buffer(7, BufferUses::VERTEX).unwrap();
    b.add_buffer(3, BufferUses::UNIFORM).unwrap();

    // Both entries would conflict; ascending id order reports id 3 first and
    // id 7 is never visited.
    assert_eq!(
        a.merge(&b),
        Err(buffer_conflict(
            3,
            BufferUses::MAP_WRITE,
            BufferUses::UNIFORM
        ))
    );
    assert_eq!(a.query_buffer(3), Some(BufferUses::MAP_WRITE));
    assert_eq!(a.query_buffer(7), Some(BufferUses::COPY_DST));
}

#[test]
fn merge_reports_lowest_conflicting_texture_id() {
    let mut a = UsageScope::new();
    a.add_texture(8, TextureUses::COLOR_TARGET).unwrap();
    a.add_texture(2, TextureUses::COPY_DST).unwrap();

    let mut b = UsageScope::new();
    b.add_texture(8, TextureUses::RESOURCE).unwrap();
    b.add_texture(2, TextureUses::RESOURCE).unwrap();

    assert_eq!(
        a.merge(&b),
        Err(texture_conflict(
            2,
            TextureUses::COPY_DST,
            TextureUses::RESOURCE
        ))
    );
    assert_eq!(a.query_texture(2), Some(TextureUses::COPY_DST));
    assert_eq!(a.query_texture(8), Some(TextureUses::COLOR_TARGET));
}

#[test]
fn merge_visits_buffers_before_textures() {
    let mut a = UsageScope::new();
    a.add_buffer(9, BufferUses::COPY_DST).unwrap();
    a.add_texture(1, TextureUses::COLOR_TARGET).unwrap();

    let mut b = UsageScope::new();
    b.add_buffer(9, BufferUses::VERTEX).unwrap();
    b.add_texture(1, TextureUses::RESOURCE).unwrap();

    // Both kinds conflict; buffers are merged first even though the buffer id
    // (9) is larger than the texture id (1).
    assert_eq!(
        a.merge(&b),
        Err(buffer_conflict(
            9,
            BufferUses::COPY_DST,
            BufferUses::VERTEX
        ))
    );
    // Texture 1 was never visited.
    assert_eq!(a.query_texture(1), Some(TextureUses::COLOR_TARGET));
}

#[test]
fn merge_buffer_success_then_texture_conflict_keeps_buffer_merge() {
    let mut a = UsageScope::new();
    a.add_buffer(1, BufferUses::UNIFORM).unwrap();
    a.add_texture(1, TextureUses::COLOR_TARGET).unwrap();

    let mut b = UsageScope::new();
    b.add_buffer(1, BufferUses::VERTEX).unwrap();
    b.add_texture(1, TextureUses::RESOURCE).unwrap();

    assert_eq!(
        a.merge(&b),
        Err(texture_conflict(
            1,
            TextureUses::COLOR_TARGET,
            TextureUses::RESOURCE
        ))
    );
    // The buffer merge that happened before the texture conflict remains.
    assert_eq!(
        a.query_buffer(1),
        Some(BufferUses::UNIFORM.union(BufferUses::VERTEX))
    );
    assert_eq!(a.query_texture(1), Some(TextureUses::COLOR_TARGET));
}

#[test]
fn merge_conflict_is_incremental_not_transactional() {
    let mut a = UsageScope::new();
    a.add_buffer(1, BufferUses::UNIFORM).unwrap();
    a.add_buffer(2, BufferUses::COPY_DST).unwrap();
    a.add_texture(1, TextureUses::RESOURCE).unwrap();

    let mut b = UsageScope::new();
    b.add_buffer(1, BufferUses::VERTEX).unwrap();
    b.add_buffer(2, BufferUses::VERTEX).unwrap();
    b.add_texture(1, TextureUses::COPY_DST).unwrap();

    assert_eq!(
        a.merge(&b),
        Err(buffer_conflict(
            2,
            BufferUses::COPY_DST,
            BufferUses::VERTEX
        ))
    );
    // Buffer 1 merged before the conflict; buffer 2 is unchanged; the
    // conflicting texture was never visited.
    assert_eq!(
        a.query_buffer(1),
        Some(BufferUses::UNIFORM.union(BufferUses::VERTEX))
    );
    assert_eq!(a.query_buffer(2), Some(BufferUses::COPY_DST));
    assert_eq!(a.query_texture(1), Some(TextureUses::RESOURCE));
    // The source scope is untouched.
    assert_eq!(b.query_buffer(1), Some(BufferUses::VERTEX));
    assert_eq!(b.query_buffer(2), Some(BufferUses::VERTEX));
    assert_eq!(b.query_texture(1), Some(TextureUses::COPY_DST));
}

#[test]
fn merge_empty_scope_and_self_merge() {
    let mut empty = UsageScope::new();
    let mut a = UsageScope::new();
    a.add_buffer(1, BufferUses::COPY_DST).unwrap();
    a.add_texture(1, TextureUses::COLOR_TARGET).unwrap();
    let before = a.clone();

    assert_eq!(a.merge(&empty), Ok(()));
    assert_eq!(a, before);
    assert_eq!(empty.merge(&UsageScope::new()), Ok(()));
    assert!(empty.is_empty());

    // Merging a clone of the scope into itself is valid: an exclusive state
    // unioned with itself is still a single bit.
    let copy = a.clone();
    assert_eq!(a.merge(&copy), Ok(()));
    assert_eq!(a, before);

    // An empty destination receives all entries.
    assert_eq!(empty.merge(&a), Ok(()));
    assert_eq!(empty, before);
}

#[test]
fn merge_self_with_valid_ds_state_is_valid() {
    let mut scope = UsageScope::new();
    let combo = TextureUses::DEPTH_WRITE
        .union(TextureUses::RESOURCE)
        .union(TextureUses::STENCIL_READ)
        .union(TextureUses::STENCIL_SAMPLED);
    scope.add_texture(1, combo).unwrap();
    let copy = scope.clone();
    assert_eq!(scope.merge(&copy), Ok(()));
    assert_eq!(scope.query_texture(1), Some(combo));
}

#[test]
fn merge_fresh_entries_are_inserted() {
    let mut a = UsageScope::new();
    a.add_buffer(1, BufferUses::UNIFORM).unwrap();

    let mut b = UsageScope::new();
    b.add_buffer(2, BufferUses::COPY_DST).unwrap();
    b.add_buffer(3, BufferUses::STORAGE_READ_WRITE).unwrap();
    b.add_texture(2, TextureUses::COLOR_TARGET).unwrap();

    assert_eq!(a.merge(&b), Ok(()));
    assert_eq!(a.query_buffer(1), Some(BufferUses::UNIFORM));
    assert_eq!(a.query_buffer(2), Some(BufferUses::COPY_DST));
    assert_eq!(a.query_buffer(3), Some(BufferUses::STORAGE_READ_WRITE));
    assert_eq!(a.query_texture(1), None);
    assert_eq!(a.query_texture(2), Some(TextureUses::COLOR_TARGET));
    assert_eq!(a.len(), 4);
}

#[test]
fn merge_same_exclusive_use_is_valid() {
    let mut a = UsageScope::new();
    a.add_buffer(1, BufferUses::COPY_DST).unwrap();
    a.add_texture(1, TextureUses::COLOR_TARGET).unwrap();

    let mut b = UsageScope::new();
    b.add_buffer(1, BufferUses::COPY_DST).unwrap();
    b.add_texture(1, TextureUses::COLOR_TARGET).unwrap();

    assert_eq!(a.merge(&b), Ok(()));
    assert_eq!(a.query_buffer(1), Some(BufferUses::COPY_DST));
    assert_eq!(a.query_texture(1), Some(TextureUses::COLOR_TARGET));
}

// ---------------------------------------------------------------------------
// Error payload and accessors
// ---------------------------------------------------------------------------

#[test]
fn error_accessors_and_exclusive_uses() {
    let buffer_error = buffer_conflict(
        42,
        BufferUses::UNIFORM.union(BufferUses::VERTEX),
        BufferUses::COPY_DST,
    );
    assert_eq!(buffer_error.resource_kind(), ResourceKind::Buffer);
    assert_eq!(buffer_error.resource_id(), 42);
    assert!(buffer_error.is_conflict());
    assert!(!buffer_error.is_unsupported());
    match buffer_error {
        ResourceUsageCompatibilityError::Buffer {
            buffer_id,
            invalid_use,
        } => {
            assert_eq!(buffer_id, 42);
            assert_eq!(
                invalid_use,
                InvalidUse {
                    current_state: BufferUses::UNIFORM.union(BufferUses::VERTEX),
                    new_state: BufferUses::COPY_DST,
                }
            );
            assert_eq!(invalid_use.current_state, BufferUses::UNIFORM.union(BufferUses::VERTEX));
            assert_eq!(invalid_use.new_state, BufferUses::COPY_DST);
            assert_eq!(invalid_use.exclusive_uses(), BufferUses::COPY_DST);
        }
        _ => panic!("expected Buffer conflict"),
    }

    // Two exclusive flags: both appear in exclusive_uses, matching upstream's
    // `(current & EXCLUSIVE) | (new & EXCLUSIVE)`.
    let two_exclusive = InvalidUse {
        current_state: BufferUses::COPY_DST,
        new_state: BufferUses::MAP_WRITE,
    };
    assert_eq!(
        two_exclusive.exclusive_uses(),
        BufferUses::COPY_DST.union(BufferUses::MAP_WRITE)
    );

    let texture_error =
        texture_conflict(7, TextureUses::RESOURCE, TextureUses::COLOR_TARGET);
    assert_eq!(texture_error.resource_kind(), ResourceKind::Texture);
    assert_eq!(texture_error.resource_id(), 7);
    assert!(texture_error.is_conflict());
    assert!(!texture_error.is_unsupported());
    match texture_error {
        ResourceUsageCompatibilityError::Texture {
            texture_id,
            invalid_use,
        } => {
            assert_eq!(texture_id, 7);
            assert_eq!(
                invalid_use,
                InvalidUse {
                    current_state: TextureUses::RESOURCE,
                    new_state: TextureUses::COLOR_TARGET,
                }
            );
            assert_eq!(invalid_use.exclusive_uses(), TextureUses::COLOR_TARGET);
        }
        _ => panic!("expected Texture conflict"),
    }

    // A depth/stencil valid_ds conflict has no EXCLUSIVE flag involved.
    let ds_error = texture_conflict(8, TextureUses::DEPTH_WRITE, TextureUses::RESOURCE);
    match ds_error {
        ResourceUsageCompatibilityError::Texture { invalid_use, .. } => {
            assert_eq!(invalid_use.exclusive_uses(), TextureUses::empty());
        }
        _ => panic!("expected Texture conflict"),
    }

    assert_ne!(ResourceKind::Buffer, ResourceKind::Texture);
}

#[test]
fn unsupported_error_accessors() {
    let error = unsupported_texture(9, TextureUses::TRANSIENT);
    assert_eq!(error.resource_kind(), ResourceKind::Texture);
    assert_eq!(error.resource_id(), 9);
    assert!(!error.is_conflict());
    assert!(error.is_unsupported());
    assert_eq!(
        error,
        ResourceUsageCompatibilityError::UnsupportedTextureUses {
            texture_id: 9,
            uses: TextureUses::TRANSIENT,
        }
    );
    match error {
        ResourceUsageCompatibilityError::UnsupportedTextureUses { texture_id, uses } => {
            assert_eq!(texture_id, 9);
            assert_eq!(uses, TextureUses::TRANSIENT);
        }
        _ => panic!("expected UnsupportedTextureUses"),
    }
}

// ---------------------------------------------------------------------------
// Deterministic differential sequence
// ---------------------------------------------------------------------------

#[test]
fn deterministic_add_sequence_matches_upstream_rule_reference() {
    let texture_supported_mask =
        TextureUses::KNOWN.bits() & !TextureUses::SCOPE_UNSUPPORTED.bits();

    let mut scope = UsageScope::new();
    let mut buffer_state: [Option<u16>; 8] = [None; 8];
    let mut texture_state: [Option<u32>; 8] = [None; 8];
    let mut seed: u32 = 0x9E37_79B9;
    let mut step: usize = 0;
    while step < 500 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let id = ((seed >> 8) % 8) as u64;
        if (seed & 1) == 0 {
            // Buffer add: a deterministic pseudo-random 16-bit use pattern.
            let bits = ((seed >> 16) & 0xFFFF) as u16;
            let candidate = BufferUses::from_bits(bits).unwrap();
            let current = buffer_state[id as usize].unwrap_or(0);
            let merged = current | bits;
            let result = scope.add_buffer(id, candidate);
            if upstream_buffer_invalid(merged) {
                let expected_current = BufferUses::from_bits(current).unwrap();
                assert_eq!(
                    result,
                    Err(buffer_conflict(id, expected_current, candidate)),
                    "buffer step {step}"
                );
                assert_eq!(
                    scope.query_buffer(id),
                    buffer_state[id as usize].map(|state| BufferUses::from_bits(state).unwrap()),
                    "buffer step {step} after conflict"
                );
            } else {
                assert_eq!(result, Ok(()), "buffer step {step}");
                buffer_state[id as usize] = Some(merged);
                assert_eq!(
                    scope.query_buffer(id),
                    Some(BufferUses::from_bits(merged).unwrap()),
                    "buffer step {step} after merge"
                );
            }
        } else {
            // Texture add: a deterministic pseudo-random supported 19-bit use
            // pattern. Unsupported inputs are covered by their own test.
            let bits = ((seed >> 4) & 0x7FFFF) & texture_supported_mask;
            let candidate = TextureUses::from_bits(bits).unwrap();
            assert!(candidate.is_supported_scope_input());
            let current = texture_state[id as usize].unwrap_or(0);
            let merged = current | bits;
            let result = scope.add_texture(id, candidate);
            if upstream_texture_invalid(merged) {
                let expected_current = TextureUses::from_bits(current).unwrap();
                assert_eq!(
                    result,
                    Err(texture_conflict(id, expected_current, candidate)),
                    "texture step {step}"
                );
                assert_eq!(
                    scope.query_texture(id),
                    texture_state[id as usize].map(|state| TextureUses::from_bits(state).unwrap()),
                    "texture step {step} after conflict"
                );
            } else {
                assert_eq!(result, Ok(()), "texture step {step}");
                texture_state[id as usize] = Some(merged);
                assert_eq!(
                    scope.query_texture(id),
                    Some(TextureUses::from_bits(merged).unwrap()),
                    "texture step {step} after merge"
                );
            }
        }
        step += 1;
    }

    let tracked_buffers = buffer_state.iter().filter(|state| state.is_some()).count();
    let tracked_textures = texture_state.iter().filter(|state| state.is_some()).count();
    assert_eq!(scope.buffer_len(), tracked_buffers);
    assert_eq!(scope.texture_len(), tracked_textures);
    assert_eq!(scope.len(), tracked_buffers + tracked_textures);
}
