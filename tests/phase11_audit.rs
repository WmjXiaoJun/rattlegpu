//! Independent auditor probes for phase-11 / v0.9.0: the usage-scope
//! compatibility layer (`src/usage_scope.rs`).
//!
//! Expectations are transcribed from the pinned upstream sources, not from the
//! port:
//!
//! * `wgpu-types/src/buffer.rs` `BufferUses` (16 flags, bits 0..15, `INCLUSIVE`,
//!   `EXCLUSIVE`);
//! * `wgpu-types/src/texture.rs` `TextureUses` (19 flags, bits 0..18, the
//!   tracker sentinels `COMPLEX`/`UNKNOWN`/`DEPTH_SAMPLED`/`STENCIL_SAMPLED`);
//! * `wgpu-core/src/track/mod.rs` `ResourceUses::is_invalid`
//!   (`any(exclusive) && count_ones() != 1`);
//! * `wgpu-core/src/track/texture.rs` `impl ResourceUses for TextureUses`
//!   (`valid_ds` override);
//! * `wgpu-core/src/track/buffer.rs` / `texture.rs` scope merge behaviour
//!   (union, `current_state`/`new_state` payload, ascending owned indices,
//!   buffers before textures, incremental non-transactional merge).
//!
//! The flag bits/masks below are literal copies of the upstream `1 << n`
//! tables; the compatibility predicates and the scope model are independent
//! re-implementations of the upstream formulas. The whole-resource limits and
//! the port additions (unsupported texture inputs, totalized untracked invalid
//! state, deterministic `BTreeMap` order) are exercised as documented in the
//! `usage_scope` module header.

use std::collections::BTreeMap;

use wgpu_rattle::usage_scope::{
    BufferUses, InvalidUse, ResourceKind, ResourceUsageCompatibilityError, TextureUses, UsageScope,
};

// ---------------------------------------------------------------------------
// Literal upstream tables (independent of src/usage_scope.rs)
// ---------------------------------------------------------------------------

const BUF_KNOWN: u16 = 0xFFFF;
const BUF_INCLUSIVE: u16 = 0xB2F5;
const BUF_EXCLUSIVE: u16 = 0x090A;
const TEX_KNOWN: u32 = 0x7FFFF;
const TEX_INCLUSIVE: u32 = 0x0554;
const TEX_EXCLUSIVE: u32 = 0x382A;
const TEX_SCOPE_UNSUPPORTED: u32 = 0x1C000; // TRANSIENT | COMPLEX | UNKNOWN

/// Upstream texture `valid_ds` list (track/texture.rs ~71-82), literal masks:
///   DEPTH_WRITE|STENCIL_WRITE, DEPTH_WRITE|STENCIL_READ,
///   STENCIL_WRITE|DEPTH_READ, DEPTH_WRITE|RESOURCE|STENCIL_READ,
///   STENCIL_WRITE|RESOURCE|DEPTH_READ,
///   DEPTH_WRITE|RESOURCE|STENCIL_READ|STENCIL_SAMPLED,
///   STENCIL_WRITE|RESOURCE|DEPTH_READ|DEPTH_SAMPLED.
const TEX_VALID_DS: [u32; 7] = [0x280, 0x180, 0x240, 0x190, 0x250, 0x40190, 0x20250];

// Upstream flag tables: (name, bit).
const BUF_FLAGS: [(&str, u16); 16] = [
    ("MAP_READ", 0),
    ("MAP_WRITE", 1),
    ("COPY_SRC", 2),
    ("COPY_DST", 3),
    ("INDEX", 4),
    ("VERTEX", 5),
    ("UNIFORM", 6),
    ("STORAGE_READ_ONLY", 7),
    ("STORAGE_READ_WRITE", 8),
    ("INDIRECT", 9),
    ("QUERY_RESOLVE", 10),
    ("ACCELERATION_STRUCTURE_SCRATCH", 11),
    ("BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT", 12),
    ("TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT", 13),
    ("ACCELERATION_STRUCTURE_QUERY", 14),
    ("RAY_TRACING_PIPELINE_SHADER_DATA", 15),
];

const TEX_FLAGS: [(&str, u32); 19] = [
    ("UNINITIALIZED", 0),
    ("PRESENT", 1),
    ("COPY_SRC", 2),
    ("COPY_DST", 3),
    ("RESOURCE", 4),
    ("COLOR_TARGET", 5),
    ("DEPTH_READ", 6),
    ("DEPTH_WRITE", 7),
    ("STENCIL_READ", 8),
    ("STENCIL_WRITE", 9),
    ("STORAGE_READ_ONLY", 10),
    ("STORAGE_WRITE_ONLY", 11),
    ("STORAGE_READ_WRITE", 12),
    ("STORAGE_ATOMIC", 13),
    ("TRANSIENT", 14),
    ("COMPLEX", 15),
    ("UNKNOWN", 16),
    ("DEPTH_SAMPLED", 17),
    ("STENCIL_SAMPLED", 18),
];

// ---------------------------------------------------------------------------
// Independent upstream predicates (literal masks, no port constants)
// ---------------------------------------------------------------------------

fn upstream_buffer_invalid(bits: u16) -> bool {
    (bits & BUF_EXCLUSIVE) != 0 && bits.count_ones() != 1
}

fn upstream_texture_invalid(bits: u32) -> bool {
    let count = bits.count_ones();
    let any_exclusive = (bits & TEX_EXCLUSIVE) != 0;
    let depth_or_stencil_write = (1u32 << 7) | (1u32 << 9);
    (any_exclusive && count != 1)
        || ((bits & depth_or_stencil_write) != 0
            && count != 1
            && !TEX_VALID_DS.contains(&bits))
}

fn upstream_texture_scope_input_ok(bits: u32) -> bool {
    (bits & !TEX_KNOWN) == 0 && (bits & TEX_SCOPE_UNSUPPORTED) == 0
}

// ---------------------------------------------------------------------------
// Independent whole-resource scope model (upstream merge/insert semantics
// totalized exactly as the port header documents)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
enum ModelError {
    Buffer { id: u64, current: u16, new: u16 },
    Texture { id: u64, current: u32, new: u32 },
    Unsupported { id: u64, uses: u32 },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Model {
    buffers: BTreeMap<u64, u16>,
    textures: BTreeMap<u64, u32>,
}

impl Model {
    fn add_buffer(&mut self, id: u64, bits: u16) -> Result<(), ModelError> {
        let current = self.buffers.get(&id).copied().unwrap_or(0);
        let merged = current | bits;
        if upstream_buffer_invalid(merged) {
            return Err(ModelError::Buffer { id, current, new: bits });
        }
        self.buffers.insert(id, merged);
        Ok(())
    }

    fn add_texture(&mut self, id: u64, bits: u32) -> Result<(), ModelError> {
        // Port addition: unsupported texture inputs are rejected before the
        // compatibility check and before any state change.
        if !upstream_texture_scope_input_ok(bits) {
            return Err(ModelError::Unsupported { id, uses: bits });
        }
        let current = self.textures.get(&id).copied().unwrap_or(0);
        let merged = current | bits;
        if upstream_texture_invalid(merged) {
            return Err(ModelError::Texture { id, current, new: bits });
        }
        self.textures.insert(id, merged);
        Ok(())
    }

    /// Upstream `merge_usage_scope` loop: buffers in ascending id order, then
    /// textures in ascending id order; `?` returns on the first conflict, so
    /// earlier entries stay merged and later entries are not visited.
    fn merge(&mut self, other: &Model) -> Result<(), ModelError> {
        let mut buffers: Vec<(u64, u16)> =
            other.buffers.iter().map(|(&id, &bits)| (id, bits)).collect();
        buffers.sort();
        let mut i = 0;
        while i < buffers.len() {
            self.add_buffer(buffers[i].0, buffers[i].1)?;
            i += 1;
        }
        let mut textures: Vec<(u64, u32)> =
            other.textures.iter().map(|(&id, &bits)| (id, bits)).collect();
        textures.sort();
        let mut j = 0;
        while j < textures.len() {
            self.add_texture(textures[j].0, textures[j].1)?;
            j += 1;
        }
        Ok(())
    }
}

fn check_error(got: &ResourceUsageCompatibilityError, want: &ModelError, ctx: &str) {
    match want {
        ModelError::Buffer { id, current, new } => {
            match got {
                ResourceUsageCompatibilityError::Buffer { buffer_id, invalid_use } => {
                    assert_eq!(buffer_id, id, "{ctx}: buffer id");
                    assert_eq!(invalid_use.current_state.bits(), *current, "{ctx}: current_state");
                    assert_eq!(invalid_use.new_state.bits(), *new, "{ctx}: new_state");
                    let expected_exclusive = (*current | *new) & BUF_EXCLUSIVE;
                    assert_eq!(
                        invalid_use.exclusive_uses().bits(),
                        expected_exclusive,
                        "{ctx}: exclusive_uses"
                    );
                }
                other => panic!("{ctx}: expected Buffer error, got {other:?}"),
            }
            assert_eq!(got.resource_kind(), ResourceKind::Buffer, "{ctx}");
            assert_eq!(got.resource_id(), *id, "{ctx}");
            assert!(got.is_conflict(), "{ctx}");
            assert!(!got.is_unsupported(), "{ctx}");
        }
        ModelError::Texture { id, current, new } => {
            match got {
                ResourceUsageCompatibilityError::Texture { texture_id, invalid_use } => {
                    assert_eq!(texture_id, id, "{ctx}: texture id");
                    assert_eq!(invalid_use.current_state.bits(), *current, "{ctx}: current_state");
                    assert_eq!(invalid_use.new_state.bits(), *new, "{ctx}: new_state");
                    let expected_exclusive = (*current | *new) & TEX_EXCLUSIVE;
                    assert_eq!(
                        invalid_use.exclusive_uses().bits(),
                        expected_exclusive,
                        "{ctx}: exclusive_uses"
                    );
                }
                other => panic!("{ctx}: expected Texture error, got {other:?}"),
            }
            assert_eq!(got.resource_kind(), ResourceKind::Texture, "{ctx}");
            assert_eq!(got.resource_id(), *id, "{ctx}");
            assert!(got.is_conflict(), "{ctx}");
            assert!(!got.is_unsupported(), "{ctx}");
        }
        ModelError::Unsupported { id, uses } => {
            match got {
                ResourceUsageCompatibilityError::UnsupportedTextureUses { texture_id, uses: got_uses } => {
                    assert_eq!(texture_id, id, "{ctx}: texture id");
                    assert_eq!(got_uses.bits(), *uses, "{ctx}: rejected uses");
                }
                other => panic!("{ctx}: expected UnsupportedTextureUses, got {other:?}"),
            }
            assert_eq!(got.resource_kind(), ResourceKind::Texture, "{ctx}");
            assert_eq!(got.resource_id(), *id, "{ctx}");
            assert!(got.is_unsupported(), "{ctx}");
            assert!(!got.is_conflict(), "{ctx}");
        }
    }
}

fn assert_model_result(
    got: Result<(), ResourceUsageCompatibilityError>,
    want: Result<(), ModelError>,
    ctx: &str,
) {
    match (&got, &want) {
        (Ok(()), Ok(())) => {}
        (Err(g), Err(w)) => check_error(g, w, ctx),
        _ => panic!("{ctx}: result mismatch: got {got:?}, want {want:?}"),
    }
}

const MAX_ID: u64 = 5;

fn assert_scope_matches(scope: &UsageScope, model: &Model, ctx: &str) {
    let want_buffers: Vec<(u64, u16)> = model
        .buffers
        .iter()
        .map(|(&id, &bits)| (id, bits))
        .collect();
    let got_buffers: Vec<(u64, u16)> = scope
        .buffer_entries()
        .into_iter()
        .map(|(id, uses)| (id, uses.bits()))
        .collect();
    assert_eq!(got_buffers, want_buffers, "{ctx}: buffer entries");
    let want_textures: Vec<(u64, u32)> = model
        .textures
        .iter()
        .map(|(&id, &bits)| (id, bits))
        .collect();
    let got_textures: Vec<(u64, u32)> = scope
        .texture_entries()
        .into_iter()
        .map(|(id, uses)| (id, uses.bits()))
        .collect();
    assert_eq!(got_textures, want_textures, "{ctx}: texture entries");
    assert_eq!(scope.buffer_len(), model.buffers.len(), "{ctx}: buffer_len");
    assert_eq!(scope.texture_len(), model.textures.len(), "{ctx}: texture_len");
    assert_eq!(scope.len(), model.buffers.len() + model.textures.len(), "{ctx}: len");
    assert_eq!(
        scope.is_empty(),
        model.buffers.is_empty() && model.textures.is_empty(),
        "{ctx}: is_empty"
    );
    let mut id = 0;
    while id <= MAX_ID + 1 {
        assert_eq!(
            scope.query_buffer(id).map(|u| u.bits()),
            model.buffers.get(&id).copied(),
            "{ctx}: query_buffer({id})"
        );
        assert_eq!(
            scope.query_texture(id).map(|u| u.bits()),
            model.textures.get(&id).copied(),
            "{ctx}: query_texture({id})"
        );
        id += 1;
    }
}

// ---------------------------------------------------------------------------
// Deterministic PRNG (xorshift64)
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

// ===========================================================================
// 1. Flag tables and masks match the upstream literal source
// ===========================================================================

#[test]
fn buffer_flag_table_and_masks_probe() {
    let actual: [(&str, u16); 16] = [
        ("MAP_READ", BufferUses::MAP_READ.bits()),
        ("MAP_WRITE", BufferUses::MAP_WRITE.bits()),
        ("COPY_SRC", BufferUses::COPY_SRC.bits()),
        ("COPY_DST", BufferUses::COPY_DST.bits()),
        ("INDEX", BufferUses::INDEX.bits()),
        ("VERTEX", BufferUses::VERTEX.bits()),
        ("UNIFORM", BufferUses::UNIFORM.bits()),
        ("STORAGE_READ_ONLY", BufferUses::STORAGE_READ_ONLY.bits()),
        ("STORAGE_READ_WRITE", BufferUses::STORAGE_READ_WRITE.bits()),
        ("INDIRECT", BufferUses::INDIRECT.bits()),
        ("QUERY_RESOLVE", BufferUses::QUERY_RESOLVE.bits()),
        ("ACCELERATION_STRUCTURE_SCRATCH", BufferUses::ACCELERATION_STRUCTURE_SCRATCH.bits()),
        (
            "BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT",
            BufferUses::BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT.bits(),
        ),
        (
            "TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT",
            BufferUses::TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT.bits(),
        ),
        (
            "ACCELERATION_STRUCTURE_QUERY",
            BufferUses::ACCELERATION_STRUCTURE_QUERY.bits(),
        ),
        (
            "RAY_TRACING_PIPELINE_SHADER_DATA",
            BufferUses::RAY_TRACING_PIPELINE_SHADER_DATA.bits(),
        ),
    ];
    let mut union = 0u16;
    for (i, (name, bit)) in BUF_FLAGS.iter().enumerate() {
        assert_eq!(actual[i].0, *name);
        assert_eq!(actual[i].1, 1u16 << bit, "flag {name} bit position");
        assert_eq!(union & actual[i].1, 0, "duplicate bit for {name}");
        union |= actual[i].1;
    }
    assert_eq!(union, BUF_KNOWN, "16 primitive flags cover all u16 bits");
    assert_eq!(BufferUses::KNOWN.bits(), BUF_KNOWN);
    assert_eq!(BufferUses::all(), BufferUses::KNOWN);
    assert_eq!(BufferUses::KNOWN, BufferUses::all());
    assert!(BufferUses::all().is_all());
    assert_eq!(BufferUses::default(), BufferUses::empty());
    assert!(BufferUses::empty().is_empty());

    // INCLUSIVE / EXCLUSIVE are literal subsets of the upstream masks.
    assert_eq!(BufferUses::INCLUSIVE.bits(), BUF_INCLUSIVE);
    assert_eq!(BufferUses::EXCLUSIVE.bits(), BUF_EXCLUSIVE);
    assert_eq!(BUF_INCLUSIVE & BUF_EXCLUSIVE, 0, "masks are disjoint upstream");
    assert_eq!(
        BUF_INCLUSIVE | BUF_EXCLUSIVE,
        0xBBFF,
        "upstream mask union"
    );
    // QUERY_RESOLVE (1<<10) and ACCELERATION_STRUCTURE_QUERY (1<<14) are in
    // neither mask, exactly as upstream.
    let neither = BUF_KNOWN & !(BUF_INCLUSIVE | BUF_EXCLUSIVE);
    assert_eq!(neither, (1 << 10) | (1 << 14));
    assert!(BufferUses::QUERY_RESOLVE.bits() & (BufferUses::INCLUSIVE.bits() | BufferUses::EXCLUSIVE.bits()) == 0);
    assert!(BufferUses::ACCELERATION_STRUCTURE_QUERY.bits() & (BufferUses::INCLUSIVE.bits() | BufferUses::EXCLUSIVE.bits()) == 0);
}

#[test]
fn texture_flag_table_and_masks_probe() {
    let actual: [(&str, u32); 19] = [
        ("UNINITIALIZED", TextureUses::UNINITIALIZED.bits()),
        ("PRESENT", TextureUses::PRESENT.bits()),
        ("COPY_SRC", TextureUses::COPY_SRC.bits()),
        ("COPY_DST", TextureUses::COPY_DST.bits()),
        ("RESOURCE", TextureUses::RESOURCE.bits()),
        ("COLOR_TARGET", TextureUses::COLOR_TARGET.bits()),
        ("DEPTH_READ", TextureUses::DEPTH_READ.bits()),
        ("DEPTH_WRITE", TextureUses::DEPTH_WRITE.bits()),
        ("STENCIL_READ", TextureUses::STENCIL_READ.bits()),
        ("STENCIL_WRITE", TextureUses::STENCIL_WRITE.bits()),
        ("STORAGE_READ_ONLY", TextureUses::STORAGE_READ_ONLY.bits()),
        ("STORAGE_WRITE_ONLY", TextureUses::STORAGE_WRITE_ONLY.bits()),
        ("STORAGE_READ_WRITE", TextureUses::STORAGE_READ_WRITE.bits()),
        ("STORAGE_ATOMIC", TextureUses::STORAGE_ATOMIC.bits()),
        ("TRANSIENT", TextureUses::TRANSIENT.bits()),
        ("COMPLEX", TextureUses::COMPLEX.bits()),
        ("UNKNOWN", TextureUses::UNKNOWN.bits()),
        ("DEPTH_SAMPLED", TextureUses::DEPTH_SAMPLED.bits()),
        ("STENCIL_SAMPLED", TextureUses::STENCIL_SAMPLED.bits()),
    ];
    let mut union = 0u32;
    for (i, (name, bit)) in TEX_FLAGS.iter().enumerate() {
        assert_eq!(actual[i].0, *name);
        assert_eq!(actual[i].1, 1u32 << bit, "flag {name} bit position");
        assert_eq!(union & actual[i].1, 0, "duplicate bit for {name}");
        union |= actual[i].1;
    }
    assert_eq!(union, TEX_KNOWN, "19 primitive flags cover bits 0..18");
    assert_eq!(union, 0x7FFFF);
    assert_eq!(TextureUses::KNOWN.bits(), TEX_KNOWN);
    assert_eq!(TextureUses::all(), TextureUses::KNOWN);
    assert!(TextureUses::all().is_all());
    assert_eq!(TextureUses::default(), TextureUses::empty());

    assert_eq!(TextureUses::INCLUSIVE.bits(), TEX_INCLUSIVE);
    assert_eq!(TextureUses::EXCLUSIVE.bits(), TEX_EXCLUSIVE);
    assert_eq!(TEX_INCLUSIVE & TEX_EXCLUSIVE, 0, "masks are disjoint upstream");
    assert_eq!(TEX_INCLUSIVE | TEX_EXCLUSIVE, 0x3D7E);
    // The eight flags in neither mask (upstream): UNINITIALIZED, DEPTH_WRITE,
    // STENCIL_WRITE, TRANSIENT, COMPLEX, UNKNOWN, DEPTH_SAMPLED, STENCIL_SAMPLED.
    let neither = TEX_KNOWN & !(TEX_INCLUSIVE | TEX_EXCLUSIVE);
    assert_eq!(neither, 0x7C281);
    let neither_bits: [u32; 8] = [
        1 << 0,
        1 << 7,
        1 << 9,
        1 << 14,
        1 << 15,
        1 << 16,
        1 << 17,
        1 << 18,
    ];
    for bit in neither_bits {
        assert!(TextureUses::from_bits(bit).unwrap().bits() & (TEX_INCLUSIVE | TEX_EXCLUSIVE) == 0);
    }
    // SCOPE_UNSUPPORTED is TRANSIENT | COMPLEX | UNKNOWN.
    assert_eq!(TextureUses::SCOPE_UNSUPPORTED.bits(), TEX_SCOPE_UNSUPPORTED);
    assert_eq!(
        TextureUses::SCOPE_UNSUPPORTED,
        TextureUses::TRANSIENT
            .union(TextureUses::COMPLEX)
            .union(TextureUses::UNKNOWN)
    );
}

// ===========================================================================
// 2. is_invalid vs the upstream formulas (exhaustive)
// ===========================================================================

#[test]
fn buffer_is_invalid_exhaustive_probe() {
    let mut invalid = 0u32;
    let mut bits = 0u32;
    while bits <= u16::MAX as u32 {
        let b = bits as u16;
        let uses = BufferUses::from_bits_retain(b);
        let got = uses.is_invalid();
        let want = upstream_buffer_invalid(b);
        assert_eq!(got, want, "BufferUses({b:#06x}).is_invalid()");
        assert_eq!(
            uses.any_exclusive(),
            (b & BUF_EXCLUSIVE) != 0,
            "BufferUses({b:#06x}).any_exclusive()"
        );
        if got {
            invalid += 1;
        }
        bits += 1;
    }
    assert!(invalid > 0, "sanity: some buffer states are invalid");
    // `invalid` is exactly: any exclusive bit and popcount != 1. (Sanity
    // count: 4 exclusive bits; invalid = exclusive-non-singleton states.)
    // Directed upstream cases:
    assert!(!BufferUses::INCLUSIVE.is_invalid(), "inclusive mask is valid");
    assert!(BufferUses::EXCLUSIVE.is_invalid(), "exclusive mask alone is invalid");
    assert!(BufferUses::empty().is_invalid() == false);
    assert!(!BufferUses::MAP_WRITE.is_invalid(), "single exclusive is valid");
    assert!(!BufferUses::MAP_READ.is_invalid());
    assert!(BufferUses::MAP_READ.union(BufferUses::MAP_WRITE).is_invalid());
    assert!(BufferUses::MAP_WRITE.union(BufferUses::COPY_DST).is_invalid());
    assert!(BufferUses::COPY_DST.union(BufferUses::VERTEX).is_invalid());
    assert!(!BufferUses::UNIFORM.union(BufferUses::VERTEX).is_invalid());
    // Neither-mask flags behave like ordinary non-exclusive bits.
    assert!(!BufferUses::QUERY_RESOLVE.is_invalid());
    assert!(!BufferUses::QUERY_RESOLVE.union(BufferUses::ACCELERATION_STRUCTURE_QUERY).is_invalid());
    assert!(!BufferUses::QUERY_RESOLVE.union(BufferUses::UNIFORM).is_invalid());
    assert!(BufferUses::QUERY_RESOLVE.union(BufferUses::COPY_DST).is_invalid());
    assert!(BufferUses::ACCELERATION_STRUCTURE_QUERY.union(BufferUses::MAP_WRITE).is_invalid());
    assert!(!BufferUses::STORAGE_READ_ONLY.union(BufferUses::INDEX).is_invalid());
    assert!(BufferUses::STORAGE_READ_ONLY.union(BufferUses::STORAGE_READ_WRITE).is_invalid());
}

#[test]
fn texture_is_invalid_exhaustive_probe() {
    let mut invalid = 0u32;
    let mut bits = 0u32;
    let limit = 1u32 << 19;
    while bits < limit {
        let uses = TextureUses::from_bits_retain(bits);
        let got = uses.is_invalid();
        let want = upstream_texture_invalid(bits);
        assert_eq!(got, want, "TextureUses({bits:#08x}).is_invalid()");
        assert_eq!(
            uses.any_exclusive(),
            (bits & TEX_EXCLUSIVE) != 0,
            "TextureUses({bits:#08x}).any_exclusive()"
        );
        if got {
            invalid += 1;
        }
        bits += 1;
    }
    assert!(invalid > 0, "sanity: some texture states are invalid");

    // The seven valid_ds combinations are valid exactly as upstream.
    assert_eq!(TEX_VALID_DS.len(), 7);
    for &mask in &TEX_VALID_DS {
        let uses = TextureUses::from_bits_retain(mask);
        assert!(!uses.is_invalid(), "valid_ds {mask:#x} must be valid");
    }
    assert!(!TextureUses::DEPTH_WRITE.union(TextureUses::STENCIL_WRITE).is_invalid());
    assert!(!TextureUses::DEPTH_WRITE.union(TextureUses::STENCIL_READ).is_invalid());
    assert!(!TextureUses::STENCIL_WRITE.union(TextureUses::DEPTH_READ).is_invalid());
    assert!(!TextureUses::DEPTH_WRITE.union(TextureUses::RESOURCE).union(TextureUses::STENCIL_READ).is_invalid());
    assert!(!TextureUses::STENCIL_WRITE.union(TextureUses::RESOURCE).union(TextureUses::DEPTH_READ).is_invalid());
    assert!(!TextureUses::DEPTH_WRITE.union(TextureUses::RESOURCE).union(TextureUses::STENCIL_READ).union(TextureUses::STENCIL_SAMPLED).is_invalid());
    assert!(!TextureUses::STENCIL_WRITE.union(TextureUses::RESOURCE).union(TextureUses::DEPTH_READ).union(TextureUses::DEPTH_SAMPLED).is_invalid());

    // Near-misses are invalid.
    assert!(TextureUses::DEPTH_WRITE.union(TextureUses::RESOURCE).is_invalid(), "DEPTH_WRITE|RESOURCE invalid");
    assert!(TextureUses::STENCIL_WRITE.union(TextureUses::RESOURCE).is_invalid());
    assert!(TextureUses::DEPTH_WRITE.union(TextureUses::DEPTH_READ).is_invalid());
    assert!(TextureUses::STENCIL_WRITE.union(TextureUses::STENCIL_READ).is_invalid());
    assert!(TextureUses::DEPTH_WRITE.union(TextureUses::STENCIL_WRITE).union(TextureUses::RESOURCE).is_invalid());
    assert!(TextureUses::DEPTH_WRITE.union(TextureUses::STENCIL_SAMPLED).is_invalid());
    assert!(TextureUses::STENCIL_WRITE.union(TextureUses::DEPTH_SAMPLED).is_invalid());
    assert!(TextureUses::DEPTH_WRITE.union(TextureUses::DEPTH_SAMPLED).is_invalid());
    assert!(TextureUses::STENCIL_WRITE.union(TextureUses::STENCIL_SAMPLED).is_invalid());
    assert!(TextureUses::DEPTH_READ.union(TextureUses::RESOURCE).is_valid_for_probe());

    // Base any-exclusive rule (independent of the depth/stencil override).
    assert!(!TextureUses::INCLUSIVE.is_invalid(), "inclusive mask is valid");
    assert!(TextureUses::EXCLUSIVE.is_invalid(), "exclusive mask alone is invalid");
    assert!(!TextureUses::empty().is_invalid());
    assert!(!TextureUses::COLOR_TARGET.is_invalid(), "single exclusive is valid");
    assert!(!TextureUses::PRESENT.is_invalid());
    assert!(TextureUses::COLOR_TARGET.union(TextureUses::RESOURCE).is_invalid());
    assert!(TextureUses::COPY_DST.union(TextureUses::RESOURCE).is_invalid());
    assert!(TextureUses::STORAGE_READ_ONLY.union(TextureUses::STORAGE_WRITE_ONLY).is_invalid());
    assert!(!TextureUses::STORAGE_READ_ONLY.union(TextureUses::RESOURCE).is_invalid());
    assert!(!TextureUses::DEPTH_READ.union(TextureUses::RESOURCE).is_invalid());
    assert!(!TextureUses::DEPTH_SAMPLED.union(TextureUses::RESOURCE).is_invalid());
    assert!(!TextureUses::STENCIL_SAMPLED.union(TextureUses::RESOURCE).is_invalid());
    assert!(!TextureUses::DEPTH_SAMPLED.union(TextureUses::STENCIL_SAMPLED).is_invalid());
    assert!(!TextureUses::UNINITIALIZED.is_invalid());
    assert!(!TextureUses::UNINITIALIZED.union(TextureUses::RESOURCE).is_invalid());
    assert!(TextureUses::UNINITIALIZED.union(TextureUses::COLOR_TARGET).is_invalid());
    assert!(!TextureUses::TRANSIENT.is_invalid(), "TRANSIENT is a scope-input rejection, not a compatibility conflict");
    assert!(!TextureUses::COMPLEX.is_invalid());
    assert!(!TextureUses::UNKNOWN.is_invalid());

    // Unknown bits are not rejected by the predicate (documented); the
    // popcount counts them, so unknown + exclusive is invalid.
    assert!(!TextureUses::from_bits_retain(1 << 19).is_invalid());
    assert!(TextureUses::from_bits_retain((1 << 19) | (1 << 3)).is_invalid());
    assert!(TextureUses::from_bits_retain((1 << 19) | (1 << 7)).is_invalid());
}

// helper so the assertion above reads as "valid" without a method on the port
trait ValidForProbe {
    fn is_valid_for_probe(self) -> bool;
}
impl ValidForProbe for TextureUses {
    fn is_valid_for_probe(self) -> bool {
        !self.is_invalid()
    }
}

#[test]
fn bitflags_is_all_unknown_bits_probe() {
    // bitflags 2.x `is_all()` is `contains(all())`: retained unknown bits do
    // not make it false (bitflags src/tests/is_all.rs: ABC | from_bits_retain(1<<3)
    // -> true). The port's doc says "True when every known flag is set".
    let all_plus_unknown = TextureUses::from_bits_retain(0x80000 | TextureUses::all().bits());
    assert!(all_plus_unknown.contains(TextureUses::all()));
    assert_eq!(all_plus_unknown.unknown_bits().bits(), 0x80000);
    assert!(
        all_plus_unknown.is_all(),
        "is_all must be true when every known flag is set, even with retained unknown bits"
    );
    let unknown_only = TextureUses::from_bits_retain(0x80000);
    assert!(!unknown_only.is_all());
    assert!(!unknown_only.is_empty());
}

// ===========================================================================
// 3. Scope-input gate (port addition) and precedence over compatibility
// ===========================================================================

#[test]
fn scope_input_gate_probe() {
    // BufferUses is a u16 whose 16 bits are all known flags: every value is a
    // supported scope input (and from_bits always succeeds).
    let mut bits = 0u32;
    while bits <= u16::MAX as u32 {
        let uses = BufferUses::from_bits_retain(bits as u16);
        assert!(uses.is_supported_scope_input(), "buffer {bits:#06x}");
        assert_eq!(BufferUses::from_bits(bits as u16), Some(uses));
        bits += 1;
    }

    let mut bits = 0u32;
    let limit = 1u32 << 19;
    while bits < limit {
        let uses = TextureUses::from_bits_retain(bits);
        assert_eq!(
            uses.is_supported_scope_input(),
            upstream_texture_scope_input_ok(bits),
            "TextureUses({bits:#08x}).is_supported_scope_input()"
        );
        assert_eq!(TextureUses::from_bits(bits), Some(uses));
        bits += 1;
    }

    // Unknown bits (19..31) are rejected; from_bits is None.
    for unknown in [1u32 << 19, 1 << 20, 1 << 31, 0x80000, 0xFFFF_FFFF] {
        let uses = TextureUses::from_bits_retain(unknown);
        assert!(uses.contains_unknown_bits(), "{unknown:#x}");
        assert_eq!(uses.unknown_bits().bits(), unknown & !TEX_KNOWN, "{unknown:#x}");
        assert!(!uses.is_supported_scope_input(), "{unknown:#x}");
        assert_eq!(TextureUses::from_bits(unknown), None, "{unknown:#x}");
    }
    assert_eq!(TextureUses::from_bits(0x80000), None);
    assert_eq!(TextureUses::from_bits(0xFFFF_FFFF), None);
    assert_eq!(TextureUses::from_bits(TEX_KNOWN), TextureUses::from_bits(0x7FFFF));

    // TRANSIENT, COMPLEX and UNKNOWN are rejected as inputs even though the
    // compatibility predicate does not call them invalid.
    for flag in [
        TextureUses::TRANSIENT,
        TextureUses::COMPLEX,
        TextureUses::UNKNOWN,
    ] {
        assert!(!flag.is_supported_scope_input(), "{flag:?} must be rejected as a scope input");
        assert!(!flag.is_invalid(), "{flag:?} alone is not a compatibility conflict");
    }
    assert!(!TextureUses::TRANSIENT.union(TextureUses::RESOURCE).is_supported_scope_input());
    assert!(!TextureUses::COMPLEX.union(TextureUses::DEPTH_WRITE).is_supported_scope_input());
    assert!(!TextureUses::UNKNOWN.union(TextureUses::RESOURCE).is_supported_scope_input());

    // Supported flags include the tracker-only sampled flags, UNINITIALIZED,
    // the valid_ds writes and the masks.
    for flag in [
        TextureUses::UNINITIALIZED,
        TextureUses::DEPTH_SAMPLED,
        TextureUses::STENCIL_SAMPLED,
        TextureUses::DEPTH_WRITE,
        TextureUses::STENCIL_WRITE,
        TextureUses::INCLUSIVE,
        TextureUses::EXCLUSIVE,
        TextureUses::PRESENT,
        TextureUses::COLOR_TARGET,
        TextureUses::STORAGE_ATOMIC,
    ] {
        assert!(flag.is_supported_scope_input(), "{flag:?} must be a supported scope input");
    }
    assert!(TextureUses::UNINITIALIZED.union(TextureUses::RESOURCE).is_supported_scope_input());
    assert!(TextureUses::DEPTH_WRITE.union(TextureUses::RESOURCE).is_supported_scope_input());
    assert!(TextureUses::DEPTH_WRITE.union(TextureUses::STENCIL_WRITE).is_supported_scope_input());
}

// ===========================================================================
// 4. bitflags-style API (from_bits family, set algebra, operators)
// ===========================================================================

#[test]
fn bitflags_api_probe() {
    // BufferUses (all 16 bits known).
    assert_eq!(BufferUses::from_bits(0xFFFF), Some(BufferUses::all()));
    assert_eq!(BufferUses::from_bits(0), Some(BufferUses::empty()));
    assert_eq!(BufferUses::from_bits_truncate(0xFFFF), BufferUses::all());
    assert_eq!(BufferUses::from_bits_retain(0xFFFF), BufferUses::all());
    assert!(BufferUses::from_bits_retain(0xFFFF).unknown_bits().is_empty());
    assert!(!BufferUses::from_bits_retain(0xFFFF).contains_unknown_bits());
    assert_eq!(BufferUses::from_bits_retain(0xFFFF).count(), 16);
    assert_eq!(BufferUses::empty().count(), 0);

    let a = BufferUses::UNIFORM;
    let b = BufferUses::VERTEX;
    assert_eq!(a.union(b), a | b);
    assert_eq!(a.intersection(b), a & b);
    assert_eq!(a.union(b).bits(), a.bits() | b.bits());
    assert_eq!(a.intersection(b), BufferUses::empty());
    assert_eq!(a.difference(b), a);
    assert_eq!(a.union(b).difference(b), a);
    assert_eq!(a.complement().bits(), BUF_KNOWN & !a.bits());
    assert_eq!(a.complement().union(a), BufferUses::all());
    assert_eq!(BufferUses::all().complement(), BufferUses::empty());
    assert_eq!(BufferUses::empty().complement(), BufferUses::all());
    assert!(a.union(b).contains(a));
    assert!(a.union(b).contains(b));
    assert!(!a.contains(b));
    assert!(a.intersects(a));
    assert!(!a.intersects(b));
    assert!(!a.is_all());
    assert!(BufferUses::all().is_all());
    assert!(BufferUses::empty().is_empty());
    assert!(!a.is_empty());

    // TextureUses: 19 known bits + unknown-bit retention.
    assert_eq!(TextureUses::from_bits(TEX_KNOWN), Some(TextureUses::all()));
    assert_eq!(TextureUses::from_bits(0), Some(TextureUses::empty()));
    assert_eq!(TextureUses::from_bits(0x80000), None);
    assert_eq!(TextureUses::from_bits(0xFFFF_FFFF), None);
    let retained = TextureUses::from_bits_retain(0x80000 | 1);
    assert_eq!(retained.bits(), 0x80001);
    assert!(retained.contains_unknown_bits());
    assert_eq!(retained.unknown_bits().bits(), 0x80000);
    assert_eq!(TextureUses::from_bits_truncate(0x80000 | 1).bits(), 1);
    assert_eq!(TextureUses::from_bits_truncate(0xFFFF_FFFF).bits(), TEX_KNOWN);
    assert_eq!(retained.count(), 2);
    assert_eq!(TextureUses::all().count(), 19);
    assert_eq!(TextureUses::all().complement(), TextureUses::empty());
    assert_eq!(TextureUses::empty().complement(), TextureUses::all());
    let r = TextureUses::RESOURCE;
    let c = TextureUses::COLOR_TARGET;
    assert_eq!(r.union(c), r | c);
    assert_eq!(r.intersection(c), r & c);
    assert_eq!(r.union(c).difference(c), r);
    assert_eq!(r.complement().bits(), TEX_KNOWN & !r.bits());
    assert_eq!(r.complement().union(r), TextureUses::all());
    assert!(r.union(c).contains(r));
    assert!(r.union(c).contains(c));
    assert!(!r.contains(c));
    assert!(r.intersects(r));
    assert!(!r.intersects(c));
    assert!(!r.is_all());
    assert!(TextureUses::all().is_all());
    assert!(TextureUses::empty().is_empty());
    // complement of an unknown-bit value is over KNOWN only.
    assert_eq!(retained.complement().bits(), TEX_KNOWN & !1);
    // Hash/Eq usable as keys.
    let mut set = std::collections::HashSet::new();
    set.insert(BufferUses::UNIFORM);
    set.insert(BufferUses::UNIFORM);
    set.insert(BufferUses::VERTEX);
    assert_eq!(set.len(), 2);
}

// ===========================================================================
// 5. UsageScope directed behaviour
// ===========================================================================

fn buf_err(id: u64, cur: BufferUses, new: BufferUses) -> ResourceUsageCompatibilityError {
    ResourceUsageCompatibilityError::Buffer {
        buffer_id: id,
        invalid_use: InvalidUse { current_state: cur, new_state: new },
    }
}

fn tex_err(id: u64, cur: TextureUses, new: TextureUses) -> ResourceUsageCompatibilityError {
    ResourceUsageCompatibilityError::Texture {
        texture_id: id,
        invalid_use: InvalidUse { current_state: cur, new_state: new },
    }
}

#[test]
fn buffer_scope_add_rules_probe() {
    let mut s = UsageScope::new();
    assert_eq!(s, UsageScope::default());
    assert!(s.is_empty());
    assert_eq!(s.len(), 0);

    // Inclusive accumulation keeps every bit, in any order.
    s.add_buffer(7, BufferUses::UNIFORM).unwrap();
    assert_eq!(s.query_buffer(7), Some(BufferUses::UNIFORM));
    s.add_buffer(7, BufferUses::VERTEX).unwrap();
    assert_eq!(s.query_buffer(7), Some(BufferUses::UNIFORM | BufferUses::VERTEX));
    assert_eq!(s.buffer_len(), 1);

    // An exclusive conflicting with the accumulated inclusive state is rejected
    // with current/new; the stored state is unchanged.
    let err = s.add_buffer(7, BufferUses::COPY_DST).unwrap_err();
    assert_eq!(err, buf_err(7, BufferUses::UNIFORM | BufferUses::VERTEX, BufferUses::COPY_DST));
    assert_eq!(s.query_buffer(7), Some(BufferUses::UNIFORM | BufferUses::VERTEX));
    assert_eq!(err.resource_kind(), ResourceKind::Buffer);
    assert_eq!(err.resource_id(), 7);
    assert!(err.is_conflict());
    assert!(!err.is_unsupported());
    match err {
        ResourceUsageCompatibilityError::Buffer { invalid_use, .. } => {
            assert_eq!(invalid_use.current_state, BufferUses::UNIFORM | BufferUses::VERTEX);
            assert_eq!(invalid_use.new_state, BufferUses::COPY_DST);
            assert_eq!(invalid_use.exclusive_uses(), BufferUses::COPY_DST);
        }
        _ => unreachable!(),
    }

    // Adding an inclusive bit to an exclusive state conflicts; the exclusive
    // stays the current state and is what exclusive_uses reports.
    let mut s2 = UsageScope::new();
    s2.add_buffer(1, BufferUses::MAP_WRITE).unwrap();
    let err = s2.add_buffer(1, BufferUses::UNIFORM).unwrap_err();
    assert_eq!(err, buf_err(1, BufferUses::MAP_WRITE, BufferUses::UNIFORM));
    match err {
        ResourceUsageCompatibilityError::Buffer { invalid_use, .. } => {
            assert_eq!(invalid_use.exclusive_uses(), BufferUses::MAP_WRITE);
        }
        _ => unreachable!(),
    }
    assert_eq!(s2.query_buffer(1), Some(BufferUses::MAP_WRITE));

    // Repeating the same exclusive flag is valid (union stays a single bit).
    s2.add_buffer(1, BufferUses::MAP_WRITE).unwrap();
    assert_eq!(s2.query_buffer(1), Some(BufferUses::MAP_WRITE));
    // A different exclusive conflicts too.
    let err = s2.add_buffer(1, BufferUses::COPY_DST).unwrap_err();
    assert_eq!(err, buf_err(1, BufferUses::MAP_WRITE, BufferUses::COPY_DST));

    // Untracked + already-invalid first use is totalized as a conflict whose
    // current_state is empty; the scope stays unchanged (port addition).
    let mut s3 = UsageScope::new();
    let bad = BufferUses::COPY_DST | BufferUses::VERTEX;
    assert!(bad.is_invalid());
    let err = s3.add_buffer(9, bad).unwrap_err();
    assert_eq!(err, buf_err(9, BufferUses::empty(), bad));
    assert_eq!(s3.query_buffer(9), None);
    assert_eq!(s3.len(), 0);
    assert!(s3.is_empty());

    // A single exclusive flag is a valid first use, as is any all-inclusive
    // combination; a combination of two exclusive flags is not.
    let mut s4 = UsageScope::new();
    s4.add_buffer(1, BufferUses::MAP_WRITE).unwrap();
    s4.add_buffer(2, BufferUses::INCLUSIVE).unwrap();
    assert_eq!(s4.query_buffer(2), Some(BufferUses::INCLUSIVE));
    let err = s4.add_buffer(3, BufferUses::MAP_WRITE | BufferUses::MAP_READ).unwrap_err();
    assert_eq!(err, buf_err(3, BufferUses::empty(), BufferUses::MAP_WRITE | BufferUses::MAP_READ));

    // Neither-mask flags (QUERY_RESOLVE, ACCELERATION_STRUCTURE_QUERY) are
    // ordinary non-exclusive bits: they combine with inclusive bits, and
    // conflict with exclusive ones.
    let mut s5 = UsageScope::new();
    s5.add_buffer(4, BufferUses::QUERY_RESOLVE).unwrap();
    s5.add_buffer(4, BufferUses::ACCELERATION_STRUCTURE_QUERY).unwrap();
    s5.add_buffer(4, BufferUses::UNIFORM).unwrap();
    assert_eq!(
        s5.query_buffer(4),
        Some(BufferUses::QUERY_RESOLVE | BufferUses::ACCELERATION_STRUCTURE_QUERY | BufferUses::UNIFORM)
    );
    let err = s5.add_buffer(4, BufferUses::COPY_DST).unwrap_err();
    assert_eq!(
        err,
        buf_err(
            4,
            BufferUses::QUERY_RESOLVE | BufferUses::ACCELERATION_STRUCTURE_QUERY | BufferUses::UNIFORM,
            BufferUses::COPY_DST
        )
    );

    // Empty use is accepted and tracks the buffer with an empty state.
    let mut s6 = UsageScope::new();
    s6.add_buffer(5, BufferUses::empty()).unwrap();
    assert_eq!(s6.query_buffer(5), Some(BufferUses::empty()));
    assert_eq!(s6.buffer_len(), 1);
    assert!(!s6.is_empty());
    s6.add_buffer(5, BufferUses::UNIFORM).unwrap();
    assert_eq!(s6.query_buffer(5), Some(BufferUses::UNIFORM));

    // Buffer ids are independent of texture ids.
    let mut s7 = UsageScope::new();
    s7.add_buffer(3, BufferUses::UNIFORM).unwrap();
    s7.add_texture(3, TextureUses::RESOURCE).unwrap();
    assert_eq!(s7.lookup_buffer_probe(3), Some(BufferUses::UNIFORM));
    assert_eq!(s7.query_texture(3), Some(TextureUses::RESOURCE));
}

trait LookupBufferProbe {
    fn lookup_buffer_probe(&self, id: u64) -> Option<BufferUses>;
}
impl LookupBufferProbe for UsageScope {
    fn lookup_buffer_probe(&self, id: u64) -> Option<BufferUses> {
        self.query_buffer(id)
    }
}

#[test]
fn texture_scope_add_rules_probe() {
    // Inclusive accumulation and an exclusive conflict (current/new payload).
    let mut s = UsageScope::new();
    s.add_texture(7, TextureUses::RESOURCE).unwrap();
    s.add_texture(7, TextureUses::DEPTH_READ).unwrap();
    let cur = TextureUses::RESOURCE | TextureUses::DEPTH_READ;
    assert_eq!(s.query_texture(7), Some(cur));
    let err = s.add_texture(7, TextureUses::COLOR_TARGET).unwrap_err();
    assert_eq!(err, tex_err(7, cur, TextureUses::COLOR_TARGET));
    assert_eq!(s.query_texture(7), Some(cur));
    assert_eq!(err.resource_kind(), ResourceKind::Texture);
    assert_eq!(err.resource_id(), 7);
    assert!(err.is_conflict());
    assert!(!err.is_unsupported());
    match err {
        ResourceUsageCompatibilityError::Texture { invalid_use, .. } => {
            assert_eq!(invalid_use.current_state, cur);
            assert_eq!(invalid_use.new_state, TextureUses::COLOR_TARGET);
            assert_eq!(invalid_use.exclusive_uses(), TextureUses::COLOR_TARGET);
        }
        _ => unreachable!(),
    }

    // Same exclusive twice is valid; adding a second exclusive conflicts.
    let mut s2 = UsageScope::new();
    s2.add_texture(1, TextureUses::COLOR_TARGET).unwrap();
    s2.add_texture(1, TextureUses::COLOR_TARGET).unwrap();
    assert_eq!(s2.query_texture(1), Some(TextureUses::COLOR_TARGET));
    let err = s2.add_texture(1, TextureUses::STORAGE_ATOMIC).unwrap_err();
    assert_eq!(err, tex_err(1, TextureUses::COLOR_TARGET, TextureUses::STORAGE_ATOMIC));

    // Untracked + invalid first use: totalized conflict, current empty, state
    // unchanged (port addition).
    let mut s3 = UsageScope::new();
    let bad = TextureUses::DEPTH_WRITE | TextureUses::RESOURCE;
    assert!(bad.is_invalid());
    let err = s3.add_texture(9, bad).unwrap_err();
    assert_eq!(err, tex_err(9, TextureUses::empty(), bad));
    assert_eq!(s3.query_texture(9), None);
    assert!(s3.is_empty());
    // EXCLUSIVE (the mask) is a supported input but invalid on its own: the
    // error is a compatibility conflict, not an unsupported-input rejection.
    let err = s3.add_texture(9, TextureUses::EXCLUSIVE).unwrap_err();
    assert_eq!(err, tex_err(9, TextureUses::empty(), TextureUses::EXCLUSIVE));
    match err {
        ResourceUsageCompatibilityError::Texture { invalid_use, .. } => {
            assert_eq!(invalid_use.exclusive_uses(), TextureUses::EXCLUSIVE);
        }
        _ => unreachable!(),
    }
    // INCLUSIVE alone is valid.
    s3.add_texture(9, TextureUses::INCLUSIVE).unwrap();
    assert_eq!(s3.query_texture(9), Some(TextureUses::INCLUSIVE));

    // Empty use is accepted and tracked; UNINITIALIZED / tracker sampled flags
    // are ordinary supported states.
    let mut s4 = UsageScope::new();
    s4.add_texture(2, TextureUses::empty()).unwrap();
    assert_eq!(s4.query_texture(2), Some(TextureUses::empty()));
    s4.add_texture(2, TextureUses::UNINITIALIZED).unwrap();
    assert_eq!(s4.query_texture(2), Some(TextureUses::UNINITIALIZED));
    s4.add_texture(2, TextureUses::RESOURCE).unwrap();
    assert_eq!(s4.query_texture(2), Some(TextureUses::UNINITIALIZED | TextureUses::RESOURCE));
    s4.add_texture(2, TextureUses::DEPTH_SAMPLED).unwrap();
    s4.add_texture(2, TextureUses::STENCIL_SAMPLED).unwrap();
    assert_eq!(
        s4.query_texture(2),
        Some(
            TextureUses::UNINITIALIZED
                | TextureUses::RESOURCE
                | TextureUses::DEPTH_SAMPLED
                | TextureUses::STENCIL_SAMPLED
        )
    );

    // Unsupported texture inputs are rejected before compatibility, leave the
    // scope unchanged, and carry the exact supplied value (port addition).
    let mut s5 = UsageScope::new();
    s5.add_texture(1, TextureUses::RESOURCE).unwrap();
    for bad in [
        TextureUses::TRANSIENT,
        TextureUses::COMPLEX,
        TextureUses::UNKNOWN,
        TextureUses::TRANSIENT | TextureUses::RESOURCE,
        TextureUses::COMPLEX | TextureUses::DEPTH_WRITE,
        TextureUses::UNKNOWN | TextureUses::DEPTH_READ,
        TextureUses::from_bits_retain(1 << 19),
        TextureUses::from_bits_retain(1 << 31),
        TextureUses::from_bits_retain(0x80000 | TextureUses::RESOURCE.bits()),
    ] {
        assert!(!bad.is_supported_scope_input(), "{bad:?}");
        let err = s5.add_texture(1, bad).unwrap_err();
        assert_eq!(
            err,
            ResourceUsageCompatibilityError::UnsupportedTextureUses {
                texture_id: 1,
                uses: bad
            }
        );
        assert!(err.is_unsupported());
        assert!(!err.is_conflict());
        assert_eq!(err.resource_kind(), ResourceKind::Texture);
        assert_eq!(err.resource_id(), 1);
        assert_eq!(s5.query_texture(1), Some(TextureUses::RESOURCE));
    }
    // Unsupported on an untracked texture: no entry is created.
    let mut s6 = UsageScope::new();
    assert!(s6.add_texture(4, TextureUses::TRANSIENT).is_err());
    assert_eq!(s6.query_texture(4), None);
    assert!(s6.is_empty());
    // A value that would be invalid AND unsupported reports Unsupported first.
    let both = TextureUses::TRANSIENT | TextureUses::COLOR_TARGET;
    assert!(both.is_invalid());
    assert!(!both.is_supported_scope_input());
    assert_eq!(
        s6.add_texture(4, both).unwrap_err(),
        ResourceUsageCompatibilityError::UnsupportedTextureUses { texture_id: 4, uses: both }
    );
}

#[test]
fn texture_depth_stencil_valid_ds_probe() {
    // Every upstream valid_ds state is accepted directly, and each can be
    // accumulated from its parts (no intermediate union is invalid).
    let chains: [&[TextureUses]; 7] = [
        &[TextureUses::DEPTH_WRITE, TextureUses::STENCIL_WRITE],
        &[TextureUses::DEPTH_WRITE, TextureUses::STENCIL_READ],
        &[TextureUses::STENCIL_WRITE, TextureUses::DEPTH_READ],
        &[TextureUses::DEPTH_WRITE, TextureUses::STENCIL_READ, TextureUses::RESOURCE],
        &[TextureUses::STENCIL_WRITE, TextureUses::DEPTH_READ, TextureUses::RESOURCE],
        &[
            TextureUses::DEPTH_WRITE,
            TextureUses::STENCIL_READ,
            TextureUses::RESOURCE,
            TextureUses::STENCIL_SAMPLED,
        ],
        &[
            TextureUses::STENCIL_WRITE,
            TextureUses::DEPTH_READ,
            TextureUses::RESOURCE,
            TextureUses::DEPTH_SAMPLED,
        ],
    ];
    let mut i = 0;
    while i < chains.len() {
        let mut s = UsageScope::new();
        let mut acc = TextureUses::empty();
        let mut j = 0;
        while j < chains[i].len() {
            let use_ = chains[i][j];
            assert!(s.add_texture(1, use_).is_ok(), "chain {i} step {j}: adding {use_:?}");
            acc = acc | use_;
            assert_eq!(s.query_texture(1), Some(acc), "chain {i} step {j}");
            assert!(!acc.is_invalid(), "chain {i}: accumulated {acc:?} invalid");
            j += 1;
        }
        assert!(TEX_VALID_DS.contains(&acc.bits()), "chain {i} must end in valid_ds");
        // The whole valid combination is also accepted as one input.
        let mut direct = UsageScope::new();
        direct.add_texture(1, acc).unwrap();
        assert_eq!(direct.query_texture(1), Some(acc));
        i += 1;
    }

    // Adding a further bit to a valid_ds state is a conflict (no exclusive
    // bit, so exclusive_uses is empty).
    let mut s = UsageScope::new();
    let dw_sw = TextureUses::DEPTH_WRITE | TextureUses::STENCIL_WRITE;
    s.add_texture(2, dw_sw).unwrap();
    let err = s.add_texture(2, TextureUses::RESOURCE).unwrap_err();
    assert_eq!(err, tex_err(2, dw_sw, TextureUses::RESOURCE));
    match err {
        ResourceUsageCompatibilityError::Texture { invalid_use, .. } => {
            assert_eq!(invalid_use.exclusive_uses(), TextureUses::empty());
        }
        _ => unreachable!(),
    }
    assert_eq!(s.query_texture(2), Some(dw_sw));

    // A valid_ds chain that then receives the wrong sampled flag conflicts.
    let mut s2 = UsageScope::new();
    s2.add_texture(3, TextureUses::DEPTH_WRITE).unwrap();
    s2.add_texture(3, TextureUses::STENCIL_READ).unwrap();
    s2.add_texture(3, TextureUses::RESOURCE).unwrap();
    let before = TextureUses::DEPTH_WRITE | TextureUses::RESOURCE | TextureUses::STENCIL_READ;
    s2.add_texture(3, TextureUses::STENCIL_SAMPLED).unwrap();
    let valid = before | TextureUses::STENCIL_SAMPLED;
    assert_eq!(s2.query_texture(3), Some(valid));
    // Adding DEPTH_SAMPLED to the depth-write state is invalid.
    let err = s2.add_texture(3, TextureUses::DEPTH_SAMPLED).unwrap_err();
    assert_eq!(err, tex_err(3, valid, TextureUses::DEPTH_SAMPLED));

    // Direct near-miss combinations are rejected with the empty current state
    // when the texture is untracked.
    let near_miss = [
        TextureUses::DEPTH_WRITE | TextureUses::RESOURCE,
        TextureUses::STENCIL_WRITE | TextureUses::RESOURCE,
        TextureUses::DEPTH_WRITE | TextureUses::DEPTH_READ,
        TextureUses::STENCIL_WRITE | TextureUses::STENCIL_READ,
        TextureUses::DEPTH_WRITE | TextureUses::DEPTH_SAMPLED,
        TextureUses::STENCIL_WRITE | TextureUses::STENCIL_SAMPLED,
        TextureUses::DEPTH_WRITE | TextureUses::STENCIL_WRITE | TextureUses::RESOURCE,
        TextureUses::DEPTH_WRITE | TextureUses::STENCIL_READ | TextureUses::STENCIL_SAMPLED,
    ];
    let mut k = 0;
    while k < near_miss.len() {
        let bad = near_miss[k];
        assert!(bad.is_invalid(), "near-miss {k}: {bad:?} should be invalid");
        assert!(bad.is_supported_scope_input(), "near-miss {k}: still a supported input");
        let mut s3 = UsageScope::new();
        let err = s3.add_texture(4, bad).unwrap_err();
        assert_eq!(err, tex_err(4, TextureUses::empty(), bad), "near-miss {k}");
        assert_eq!(s3.query_texture(4), None);
        assert!(s3.is_empty());
        k += 1;
    }

    // `DEPTH_READ | RESOURCE` is valid (no write bit), `DEPTH_WRITE | RESOURCE`
    // is not (already checked); tracker-sampled read bits combine freely.
    let mut s4 = UsageScope::new();
    s4.add_texture(5, TextureUses::DEPTH_READ | TextureUses::RESOURCE).unwrap();
    s4.add_texture(5, TextureUses::STENCIL_READ).unwrap();
    s4.add_texture(5, TextureUses::DEPTH_SAMPLED).unwrap();
    s4.add_texture(5, TextureUses::STENCIL_SAMPLED).unwrap();
    assert_eq!(
        s4.query_texture(5),
        Some(
            TextureUses::DEPTH_READ
                | TextureUses::RESOURCE
                | TextureUses::STENCIL_READ
                | TextureUses::DEPTH_SAMPLED
                | TextureUses::STENCIL_SAMPLED
        )
    );
}

#[test]
fn scope_merge_order_and_partial_probe() {
    // Buffers are visited in ascending id order, then textures in ascending id
    // order; the first conflict stops the merge; earlier entries stay merged,
    // the conflicting entry is unchanged, later ones are not visited.
    let mut dest = UsageScope::new();
    dest.add_buffer(10, BufferUses::UNIFORM).unwrap();
    dest.add_buffer(20, BufferUses::VERTEX).unwrap();
    dest.add_texture(10, TextureUses::RESOURCE).unwrap();
    dest.add_texture(20, TextureUses::DEPTH_READ).unwrap();

    let mut other = UsageScope::new();
    other.add_buffer(20, BufferUses::COPY_DST).unwrap(); // conflict at 20
    other.add_buffer(30, BufferUses::UNIFORM).unwrap(); // not reached
    other.add_texture(10, TextureUses::COLOR_TARGET).unwrap(); // would conflict
    other.add_texture(30, TextureUses::RESOURCE).unwrap(); // not reached

    let err = dest.merge(&other).unwrap_err();
    assert_eq!(err, buf_err(20, BufferUses::VERTEX, BufferUses::COPY_DST));
    // 10 (before 20) merged with itself; 30 absent; textures untouched.
    assert_eq!(dest.query_buffer(10), Some(BufferUses::UNIFORM));
    assert_eq!(dest.query_buffer(20), Some(BufferUses::VERTEX));
    assert_eq!(dest.query_buffer(30), None);
    assert_eq!(dest.query_texture(10), Some(TextureUses::RESOURCE));
    assert_eq!(dest.query_texture(20), Some(TextureUses::DEPTH_READ));
    assert_eq!(dest.query_texture(30), None);
    assert_eq!(dest.buffer_len(), 2);
    assert_eq!(dest.texture_len(), 2);

    // A buffer conflict wins over a texture conflict even when the texture id
    // is lower: buffers are merged before textures.
    let mut a = UsageScope::new();
    a.add_buffer(5, BufferUses::UNIFORM).unwrap();
    a.add_texture(1, TextureUses::RESOURCE).unwrap();
    let mut b = UsageScope::new();
    b.add_buffer(5, BufferUses::COPY_DST).unwrap();
    b.add_texture(1, TextureUses::COLOR_TARGET).unwrap();
    let err = a.merge(&b).unwrap_err();
    assert_eq!(err, buf_err(5, BufferUses::UNIFORM, BufferUses::COPY_DST));
    assert_eq!(a.query_texture(1), Some(TextureUses::RESOURCE));

    // Buffer merge succeeds (new + unioned entries), then a texture conflict
    // leaves the buffer merge in place; earlier textures stay merged.
    let mut a = UsageScope::new();
    a.add_buffer(1, BufferUses::UNIFORM).unwrap();
    a.add_texture(1, TextureUses::RESOURCE).unwrap();
    let mut b = UsageScope::new();
    b.add_buffer(1, BufferUses::VERTEX).unwrap(); // union ok
    b.add_buffer(2, BufferUses::INDEX).unwrap(); // fresh insert ok
    b.add_texture(1, TextureUses::COLOR_TARGET).unwrap(); // conflict
    let err = a.merge(&b).unwrap_err();
    assert_eq!(err, tex_err(1, TextureUses::RESOURCE, TextureUses::COLOR_TARGET));
    assert_eq!(a.query_buffer(1), Some(BufferUses::UNIFORM | BufferUses::VERTEX));
    assert_eq!(a.query_buffer(2), Some(BufferUses::INDEX));
    assert_eq!(a.query_texture(1), Some(TextureUses::RESOURCE));

    // Texture merge order: lowest conflicting texture id; earlier textures
    // merged; later not visited.
    let mut a = UsageScope::new();
    a.add_texture(1, TextureUses::RESOURCE).unwrap();
    a.add_texture(9, TextureUses::RESOURCE).unwrap();
    let mut b = UsageScope::new();
    b.add_texture(1, TextureUses::DEPTH_READ).unwrap(); // union ok
    b.add_texture(9, TextureUses::COLOR_TARGET).unwrap(); // conflict
    b.add_texture(20, TextureUses::RESOURCE).unwrap(); // not reached
    let err = a.merge(&b).unwrap_err();
    assert_eq!(err, tex_err(9, TextureUses::RESOURCE, TextureUses::COLOR_TARGET));
    assert_eq!(a.query_texture(1), Some(TextureUses::RESOURCE | TextureUses::DEPTH_READ));
    assert_eq!(a.query_texture(9), Some(TextureUses::RESOURCE));
    assert_eq!(a.query_texture(20), None);

    // Lowest conflicting buffer id wins among several.
    let mut a = UsageScope::new();
    a.add_buffer(7, BufferUses::UNIFORM).unwrap();
    a.add_buffer(9, BufferUses::UNIFORM).unwrap();
    let mut b = UsageScope::new();
    b.add_buffer(7, BufferUses::MAP_WRITE).unwrap();
    b.add_buffer(9, BufferUses::COPY_DST).unwrap();
    let err = a.merge(&b).unwrap_err();
    assert_eq!(err, buf_err(7, BufferUses::UNIFORM, BufferUses::MAP_WRITE));
    assert_eq!(a.query_buffer(9), Some(BufferUses::UNIFORM));

    // Merging fresh entries and merging unions.
    let mut a = UsageScope::new();
    a.add_buffer(1, BufferUses::UNIFORM).unwrap();
    let mut b = UsageScope::new();
    b.add_buffer(1, BufferUses::VERTEX).unwrap();
    b.add_buffer(2, BufferUses::INDEX).unwrap();
    b.add_texture(3, TextureUses::RESOURCE).unwrap();
    a.merge(&b).unwrap();
    assert_eq!(a.query_buffer(1), Some(BufferUses::UNIFORM | BufferUses::VERTEX));
    assert_eq!(a.query_buffer(2), Some(BufferUses::INDEX));
    assert_eq!(a.query_texture(3), Some(TextureUses::RESOURCE));
    // Merging b again is idempotent (union with self).
    a.merge(&b).unwrap();
    assert_eq!(a.query_buffer(1), Some(BufferUses::UNIFORM | BufferUses::VERTEX));
    assert_eq!(a.query_buffer(2), Some(BufferUses::INDEX));

    // Self-merge via clone is valid, including a single exclusive state.
    let mut s = UsageScope::new();
    s.add_buffer(1, BufferUses::COPY_DST).unwrap();
    s.add_texture(1, TextureUses::COLOR_TARGET).unwrap();
    let c = s.clone();
    s.merge(&c).unwrap();
    assert_eq!(s.query_buffer(1), Some(BufferUses::COPY_DST));
    assert_eq!(s.query_texture(1), Some(TextureUses::COLOR_TARGET));

    // Merging an empty scope is a no-op; merging into an empty scope copies.
    let mut e = UsageScope::new();
    let mut s = UsageScope::new();
    s.add_buffer(4, BufferUses::VERTEX).unwrap();
    s.add_texture(4, TextureUses::RESOURCE).unwrap();
    s.merge(&e).unwrap();
    assert_eq!(s.query_buffer(4), Some(BufferUses::VERTEX));
    e.merge(&s).unwrap();
    assert_eq!(e.query_buffer(4), Some(BufferUses::VERTEX));
    assert_eq!(e.query_texture(4), Some(TextureUses::RESOURCE));

    // A merge that forms a valid_ds union is accepted (DEPTH_WRITE + STENCIL_WRITE).
    let mut a = UsageScope::new();
    a.add_texture(1, TextureUses::DEPTH_WRITE).unwrap();
    let mut b = UsageScope::new();
    b.add_texture(1, TextureUses::STENCIL_WRITE).unwrap();
    a.merge(&b).unwrap();
    assert_eq!(a.query_texture(1), Some(TextureUses::DEPTH_WRITE | TextureUses::STENCIL_WRITE));

    // Merging a texture state that conflicts without an exclusive bit reports
    // an empty exclusive_uses and the current/new pair.
    let mut a = UsageScope::new();
    a.add_texture(3, TextureUses::DEPTH_WRITE).unwrap();
    let mut b = UsageScope::new();
    b.add_texture(3, TextureUses::RESOURCE).unwrap();
    let err = a.merge(&b).unwrap_err();
    assert_eq!(err, tex_err(3, TextureUses::DEPTH_WRITE, TextureUses::RESOURCE));
    match err {
        ResourceUsageCompatibilityError::Texture { invalid_use, .. } => {
            assert_eq!(invalid_use.exclusive_uses(), TextureUses::empty());
        }
        _ => unreachable!(),
    }
    assert_eq!(a.query_texture(3), Some(TextureUses::DEPTH_WRITE));
}

#[test]
fn scope_clear_queries_accessors_probe() {
    let mut s = UsageScope::new();
    // ids independent namespaces, sorted entries, len/counts.
    s.add_buffer(9, BufferUses::UNIFORM).unwrap();
    s.add_buffer(2, BufferUses::VERTEX).unwrap();
    s.add_buffer(5, BufferUses::INDEX).unwrap();
    s.add_texture(7, TextureUses::RESOURCE).unwrap();
    s.add_texture(1, TextureUses::DEPTH_READ).unwrap();
    s.add_texture(4, TextureUses::STENCIL_READ).unwrap();
    let be: Vec<(u64, BufferUses)> = s.buffer_entries();
    assert_eq!(
        be,
        vec![
            (2, BufferUses::VERTEX),
            (5, BufferUses::INDEX),
            (9, BufferUses::UNIFORM),
        ]
    );
    let te: Vec<(u64, TextureUses)> = s.texture_entries();
    assert_eq!(
        te,
        vec![
            (1, TextureUses::DEPTH_READ),
            (4, TextureUses::STENCIL_READ),
            (7, TextureUses::RESOURCE),
        ]
    );
    assert_eq!(s.buffer_len(), 3);
    assert_eq!(s.texture_len(), 3);
    assert_eq!(s.len(), 6);
    assert!(!s.is_empty());
    assert_eq!(s.query_buffer(7), None);
    assert_eq!(s.query_texture(9), None);

    // clear() drops both maps and the scope is reusable.
    s.clear();
    assert!(s.is_empty());
    assert_eq!(s.len(), 0);
    assert_eq!(s.buffer_len(), 0);
    assert_eq!(s.texture_len(), 0);
    assert_eq!(s.buffer_entries(), Vec::<(u64, BufferUses)>::new());
    assert_eq!(s.texture_entries(), Vec::<(u64, TextureUses)>::new());
    assert_eq!(s.query_buffer(2), None);
    assert_eq!(s.query_texture(1), None);
    assert_eq!(s, UsageScope::new());
    s.add_buffer(2, BufferUses::COPY_DST).unwrap();
    assert_eq!(s.query_buffer(2), Some(BufferUses::COPY_DST));
    assert_eq!(s.len(), 1);

    // Clone is an independent deep copy; equality and Debug behave.
    let c = s.clone();
    assert_eq!(c, s);
    s.add_buffer(3, BufferUses::UNIFORM).unwrap();
    assert_eq!(c.query_buffer(3), None);
    assert_ne!(c, s);
    assert!(!format!("{:?}", s).is_empty());

    // Error accessors for all three variants; errors are Clone/Copy/Eq/Debug.
    let errs: [ResourceUsageCompatibilityError; 3] = [
        buf_err(11, BufferUses::UNIFORM, BufferUses::COPY_DST),
        tex_err(12, TextureUses::RESOURCE, TextureUses::COLOR_TARGET),
        ResourceUsageCompatibilityError::UnsupportedTextureUses {
            texture_id: 13,
            uses: TextureUses::TRANSIENT,
        },
    ];
    let kinds: [ResourceKind; 3] = [ResourceKind::Buffer, ResourceKind::Texture, ResourceKind::Texture];
    let ids: [u64; 3] = [11, 12, 13];
    let conflicts: [bool; 3] = [true, true, false];
    let mut i = 0;
    while i < 3 {
        let e = errs[i];
        assert_eq!(e, errs[i].clone());
        assert_eq!(e.resource_kind(), kinds[i]);
        assert_eq!(e.resource_id(), ids[i]);
        assert_eq!(e.is_conflict(), conflicts[i]);
        assert_eq!(e.is_unsupported(), !conflicts[i]);
        assert!(!format!("{:?}", e).is_empty());
        i += 1;
    }
    // InvalidUse fields are public and Eq; exclusive_uses for both kinds.
    let bu = InvalidUse {
        current_state: BufferUses::MAP_WRITE,
        new_state: BufferUses::UNIFORM,
    };
    assert_eq!(bu.current_state, BufferUses::MAP_WRITE);
    assert_eq!(bu.new_state, BufferUses::UNIFORM);
    assert_eq!(bu.exclusive_uses(), BufferUses::MAP_WRITE);
    let tu = InvalidUse {
        current_state: TextureUses::DEPTH_WRITE,
        new_state: TextureUses::RESOURCE,
    };
    assert_eq!(tu.exclusive_uses(), TextureUses::empty());
    let tu2 = InvalidUse {
        current_state: TextureUses::RESOURCE,
        new_state: TextureUses::COLOR_TARGET,
    };
    assert_eq!(tu2.exclusive_uses(), TextureUses::COLOR_TARGET);
}

// ===========================================================================
// 6. Randomised differential against the independent upstream model
// ===========================================================================

fn random_buffer_bits(rng: &mut Rng) -> u16 {
    match rng.below(10) {
        0 => 0,
        1 => BUF_INCLUSIVE,
        2 => BUF_EXCLUSIVE,
        3 => 1u16 << rng.below(16),
        4 => BUF_INCLUSIVE | (1u16 << rng.below(16)),
        5 => BUF_EXCLUSIVE | (1u16 << rng.below(16)),
        _ => (rng.next() & 0xFFFF) as u16,
    }
}

fn random_texture_bits(rng: &mut Rng) -> u32 {
    match rng.below(14) {
        0 => 0,
        1 => TEX_INCLUSIVE,
        2 => TEX_EXCLUSIVE,
        3 => 1u32 << rng.below(19),
        4 => TEX_VALID_DS[rng.below(7) as usize],
        5 => TEX_VALID_DS[rng.below(7) as usize] | (1u32 << rng.below(19)),
        6 => TEX_SCOPE_UNSUPPORTED & (1u32 << (14 + rng.below(3))),
        7 => (1u32 << (14 + rng.below(3))) | (rng.next() & 0x3FFF) as u32,
        8 => (rng.next() & 0x7FFFF) as u32 | (1u32 << (19 + rng.below(13))),
        9 => TEX_INCLUSIVE | TEX_EXCLUSIVE,
        _ => (rng.next() & 0x7FFFF) as u32,
    }
}

#[test]
fn scope_randomised_model_differential_probe() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut scope = UsageScope::new();
    let mut model = Model::default();
    let mut steps: u32 = 0;
    let mut ok_ops: u32 = 0;
    let mut err_ops: u32 = 0;
    let mut merges: u32 = 0;

    while steps < 20_000 {
        let op = rng.below(100);
        let ctx = format!("step {steps}");
        if op < 40 {
            // add_buffer
            let id = rng.below(MAX_ID + 1);
            let bits = random_buffer_bits(&mut rng);
            let got = scope.add_buffer(id, BufferUses::from_bits_retain(bits));
            let want = model.add_buffer(id, bits);
            if got.is_ok() {
                ok_ops += 1;
            } else {
                err_ops += 1;
            }
            assert_model_result(got, want, &ctx);
        } else if op < 80 {
            // add_texture
            let id = rng.below(MAX_ID + 1);
            let bits = random_texture_bits(&mut rng);
            let got = scope.add_texture(id, TextureUses::from_bits_retain(bits));
            let want = model.add_texture(id, bits);
            if got.is_ok() {
                ok_ops += 1;
            } else {
                err_ops += 1;
            }
            assert_model_result(got, want, &ctx);
        } else if op < 95 {
            // merge a freshly-built random scope
            let mut other = UsageScope::new();
            let mut other_model = Model::default();
            let count = 1 + rng.below(4);
            let mut k = 0;
            while k < count {
                if rng.below(2) == 0 {
                    let id = rng.below(MAX_ID + 1);
                    let bits = random_buffer_bits(&mut rng);
                    let _ = other.add_buffer(id, BufferUses::from_bits_retain(bits));
                    let _ = other_model.add_buffer(id, bits);
                } else {
                    let id = rng.below(MAX_ID + 1);
                    let bits = random_texture_bits(&mut rng);
                    let _ = other.add_texture(id, TextureUses::from_bits_retain(bits));
                    let _ = other_model.add_texture(id, bits);
                }
                k += 1;
            }
            let got = scope.merge(&other);
            let want = model.merge(&other_model);
            merges += 1;
            if got.is_ok() {
                ok_ops += 1;
            } else {
                err_ops += 1;
            }
            assert_model_result(got, want, &ctx);
        } else if op < 98 {
            // self-merge via clone: always valid for a scope that respects the
            // invariant; exercises union-with-self on exclusive and valid_ds.
            let clone = scope.clone();
            let model_clone = model.clone();
            let got = scope.merge(&clone);
            let want = model.merge(&model_clone);
            assert_model_result(got, want, &ctx);
            assert!(got.is_ok(), "self-merge must succeed");
            merges += 1;
        } else {
            // clone / equality checks and clear.
            assert_eq!(scope.clone(), scope);
            assert_eq!(scope.clone(), scope);
            if rng.below(2) == 0 {
                assert_eq!(scope.buffer_entries(), scope.buffer_entries());
                assert_eq!(scope.texture_entries(), scope.texture_entries());
            } else {
                scope.clear();
                model = Model::default();
            }
        }
        assert_scope_matches(&scope, &model, &ctx);

        // Periodically verify the public `Debug`/`Default` and that a clone is
        // independent of the original.
        if steps % 997 == 0 {
            assert_eq!(UsageScope::default(), UsageScope::new());
            let before = scope.clone();
            let saved = model.clone();
            let mut scratch = before.clone();
            let _ = scratch.add_buffer(MAX_ID, BufferUses::MAP_WRITE);
            let _ = scratch.add_texture(MAX_ID, TextureUses::COLOR_TARGET);
            assert_eq!(before, scope, "clone must be independent at step {steps}");
            assert_eq!(before.buffer_entries(), {
                let mut v = Vec::new();
                for (&id, &bits) in &saved.buffers {
                    v.push((id, BufferUses::from_bits_retain(bits)));
                }
                v
            });
        }
        steps += 1;
    }
    assert!(ok_ops > 0 && err_ops > 0, "sanity: random ops hit both outcomes");
    assert!(merges > 0, "sanity: merges exercised");
}

// ===========================================================================
// 7. Version discipline, module wiring and smoke integration (v0.9.0)
// ===========================================================================

fn repo_file(path: &str) -> String {
    let full = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path);
    match std::fs::read_to_string(&full) {
        Ok(text) => text,
        Err(error) => panic!("cannot read {path}: {error}"),
    }
}

#[test]
fn usage_scope_version_and_wiring_probe() {
    // Version is 0.9.0 everywhere a release must agree.
    let version = repo_file("VERSION");
    assert_eq!(version.trim(), "0.9.0", "VERSION must be 0.9.0");
    assert_eq!(version.trim().lines().count(), 1);
    assert!(repo_file("Cargo.toml").contains("version = \"0.9.0\""));
    assert!(repo_file("Cargo.lock").contains("name = \"wgpu-rattle\"\nversion = \"0.9.0\""));
    assert!(
        repo_file("tools/rattle-wasm/Cargo.lock")
            .contains("name = \"wgpu-rattle\"\nversion = \"0.9.0\"")
    );
    for file in ["README.md", "README.zh-CN.md", "docs/index.html", "docs/demo.md"] {
        assert!(
            repo_file(file).contains("0.9.0"),
            "{file} has not been refreshed to 0.9.0"
        );
    }
    let versioning = repo_file("docs/versioning.md");
    for needle in [
        "v0.9.0",
        "v0.8.0",
        "v0.7.1",
        "usage-scope",
        "BufferUses",
        "TextureUses",
        "whole-resource",
    ] {
        assert!(versioning.contains(needle), "docs/versioning.md lacks `{needle}`");
    }

    // The new module is wired: 36 public modules / 38 .rs files; lib.rs exports
    // usage_scope; the module file is the documented whole-resource slice.
    let lib = repo_file("src/lib.rs");
    assert!(lib.contains("\npub mod usage_scope;"), "lib.rs does not export usage_scope");
    assert_eq!(lib.matches("\npub mod ").count(), 36, "36 public modules");
    let src = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut rs = 0;
    for entry in std::fs::read_dir(&src).expect("read src") {
        let entry = entry.expect("dir entry");
        if entry.path().extension().map(|e| e == "rs").unwrap_or(false) {
            rs += 1;
        }
    }
    assert_eq!(rs, 38, "src/*.rs = 36 modules + lib.rs + tests.rs");
    let readme = repo_file("README.md");
    assert!(readme.contains("36 modules"), "README.md must report 36 modules");
    assert!(readme.contains("usage_scope"), "README.md must mention usage_scope");
    // Owner suite is checked in with 42 tests (41 + the F1 is_all regression);
    // the audit suite has 14.
    let owner = repo_file("tests/usage_scope_tests.rs");
    assert_eq!(owner.matches("#[test]").count(), 42, "tests/usage_scope_tests.rs must hold 42 tests");
    assert!(owner.contains("wgpu_types as up"), "owner suite keeps the wgpu-types differential oracle");

    // Smoke integration: the v0.9.0 block exercises positive accumulation,
    // queries, two conflict negatives (state retained), and clear; 127/128 are
    // its failure sentinels.
    let smoke = repo_file("tools/rattle-smoke/src/main.rs");
    for needle in [
        "use wgpu_rattle::usage_scope::{BufferUses, TextureUses, UsageScope};",
        "UsageScope::new()",
        "BufferUses::UNIFORM.union(BufferUses::VERTEX)",
        "TextureUses::RESOURCE.union(TextureUses::DEPTH_READ)",
        "usage_scope.add_buffer(1, BufferUses::COPY_DST).is_ok()",
        "usage_scope.add_texture(1, TextureUses::COLOR_TARGET).is_ok()",
        "usage_scope.clear();",
        "return 127;",
        "return 128;",
    ] {
        assert!(smoke.contains(needle), "smoke main lacks `{needle}`");
    }
    // Smoke source tree hash and stage-1 evidence are recorded by docs; the
    // binary-level verification is in docs/phase11-review.md (stage-1 sums,
    // ELF hash/BuildID, qemu run, proof).
    let local = repo_file("docs/local-rattle-arm64.md");
    // Accepted post-F1 evidence (the pre-F1 e3567ce8 build is marked NOT
    // accepted in local-rattle, without its hashes being required).
    for needle in ["v0.9.0", "53b190ba", "d2feec7b", "438500924fc59662", "4 799 616"] {
        assert!(local.contains(needle), "local-rattle lacks `{needle}`");
    }
}

// ===========================================================================
// 8. Differential: the bitflags-style API against wgpu_types 31.0.1 (bitflags 2.x)
// ===========================================================================

#[test]
fn bitflags_differential_vs_wgpu_types_probe() {
    use wgpu_types as up;

    // Buffers: exhaustive over all 65536 u16 values.
    let mut bits = 0u32;
    while bits <= 0xFFFF {
        let b = bits as u16;
        let p = BufferUses::from_bits_retain(b);
        let u = up::BufferUses::from_bits_retain(b);
        assert_eq!(p.bits(), u.bits(), "buffer bits");
        assert_eq!(p.is_empty(), u.is_empty(), "buffer is_empty {b:#06x}");
        assert_eq!(p.is_all(), u.is_all(), "buffer is_all {b:#06x}");
        assert_eq!(p.contains(BufferUses::UNIFORM), u.contains(up::BufferUses::UNIFORM));
        assert_eq!(p.contains(BufferUses::MAP_WRITE), u.contains(up::BufferUses::MAP_WRITE));
        assert_eq!(p.intersects(BufferUses::INCLUSIVE), u.intersects(up::BufferUses::INCLUSIVE));
        assert_eq!(p.intersects(BufferUses::EXCLUSIVE), u.intersects(up::BufferUses::EXCLUSIVE));
        assert_eq!(p.complement().bits(), u.complement().bits(), "buffer complement {b:#06x}");
        assert_eq!(p.union(BufferUses::UNIFORM).bits(), u.union(up::BufferUses::UNIFORM).bits());
        assert_eq!(p.intersection(BufferUses::INCLUSIVE).bits(), u.intersection(up::BufferUses::INCLUSIVE).bits());
        assert_eq!(p.difference(BufferUses::INCLUSIVE).bits(), u.difference(up::BufferUses::INCLUSIVE).bits(), "buffer difference {b:#06x}");
        assert_eq!(p.difference(BufferUses::MAP_WRITE).bits(), u.difference(up::BufferUses::MAP_WRITE).bits());
        assert_eq!(BufferUses::from_bits(b).map(|x| x.bits()), up::BufferUses::from_bits(b).map(|x| x.bits()));
        assert_eq!(BufferUses::from_bits_truncate(b).bits(), up::BufferUses::from_bits_truncate(b).bits());
        bits += 1;
    }

    // Textures: exhaustive over the 19 known bits, then samples with retained
    // unknown bits (19..31) and mixtures.
    let mut samples: Vec<u32> = (0..(1u32 << 19)).collect();
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let mut i = 0;
    while i < 3000 {
        samples.push(rng.next() as u32);
        i += 1;
    }
    for extra in [0u32, 1 << 19, 1 << 20, 1 << 31, 0x80000, 0xFFF8_0000, 0xFFFF_FFFF] {
        samples.push(extra);
        samples.push(extra | 0x7FFFF);
        samples.push(extra | 0x0554);
        samples.push(extra | 0x280);
    }
    for bits in samples {
        let p = TextureUses::from_bits_retain(bits);
        let u = up::TextureUses::from_bits_retain(bits);
        assert_eq!(p.bits(), u.bits(), "texture bits {bits:#010x}");
        assert_eq!(p.is_empty(), u.is_empty(), "texture is_empty {bits:#010x}");
        assert_eq!(p.is_all(), u.is_all(), "texture is_all {bits:#010x}");
        assert_eq!(p.contains(TextureUses::RESOURCE), u.contains(up::TextureUses::RESOURCE), "contains {bits:#010x}");
        assert_eq!(p.contains(TextureUses::all()), u.contains(up::TextureUses::all()), "contains all {bits:#010x}");
        assert_eq!(p.intersects(TextureUses::EXCLUSIVE), u.intersects(up::TextureUses::EXCLUSIVE), "intersects {bits:#010x}");
        assert_eq!(p.complement().bits(), u.complement().bits(), "texture complement {bits:#010x}");
        assert_eq!(p.union(TextureUses::RESOURCE).bits(), u.union(up::TextureUses::RESOURCE).bits(), "union {bits:#010x}");
        assert_eq!(p.intersection(TextureUses::INCLUSIVE).bits(), u.intersection(up::TextureUses::INCLUSIVE).bits(), "intersection {bits:#010x}");
        assert_eq!(p.difference(TextureUses::RESOURCE).bits(), u.difference(up::TextureUses::RESOURCE).bits(), "difference {bits:#010x}");
        assert_eq!(p.difference(TextureUses::from_bits_retain(0x80000)).bits(), u.difference(up::TextureUses::from_bits_retain(0x80000)).bits(), "difference unknown {bits:#010x}");
        assert_eq!(TextureUses::from_bits(bits).map(|x| x.bits()), up::TextureUses::from_bits(bits).map(|x| x.bits()), "from_bits {bits:#010x}");
        assert_eq!(TextureUses::from_bits_truncate(bits).bits(), up::TextureUses::from_bits_truncate(bits).bits(), "truncate {bits:#010x}");
        assert_eq!(TextureUses::all().bits(), up::TextureUses::all().bits());
        assert_eq!(TextureUses::empty().bits(), up::TextureUses::empty().bits());
        assert_eq!(TextureUses::KNOWN.bits(), up::TextureUses::all().bits());
    }
}
