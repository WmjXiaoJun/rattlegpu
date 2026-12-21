//! Whole-resource usage-scope compatibility validation.
//!
//! This is the first slice of the phase-3 resource-tracker port: the pure
//! compatibility rule that `wgpu-core` applies while collecting the uses of a
//! render pass, compute pass or render bundle into a `UsageScope`.
//!
//! Pinned upstream revision: `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`:
//!
//! * `wgpu-core/src/track/mod.rs`: the `ResourceUses` trait and its default
//!   `ResourceUses::is_invalid` rule
//!   `any(exclusive) && bits.count_ones() != 1` (~319-340),
//!   `ResourceUsageCompatibilityError` (~350-383) and `InvalidUse<T>`
//!   (~408-433);
//! * `wgpu-core/src/track/buffer.rs`: `impl ResourceUses for BufferUses`
//!   (~25-38), `BufferUsageScope` (~73-285), in particular
//!   `merge_usage_scope` (~158-190), `merge_single` (~195-227) and the
//!   conflict-producing `merge` (~751-775);
//! * `wgpu-core/src/track/texture.rs`: `impl ResourceUses for TextureUses`
//!   (~58-82, including the depth/stencil `valid_ds` override),
//!   `TextureUsageScope` (~296-455), in particular `merge_usage_scope`
//!   (~350-384), `merge_single` (~420-444) and `merge` (~1298-1420);
//! * `wgpu-types/src/buffer.rs`: the 16 `BufferUses` flags, `INCLUSIVE` and
//!   `EXCLUSIVE` (~124-166); `wgpu-types/src/texture.rs`: the 19
//!   `TextureUses` flags, `INCLUSIVE` and `EXCLUSIVE` (~223-277).
//!
//! # The rule
//!
//! A usage scope accumulates the uses of each resource as a bitwise union.
//! After adding a use (or merging another scope) the resulting state must be
//! compatible:
//!
//! ```text
//! is_invalid(state) = any(state & EXCLUSIVE) && state.bits().count_ones() != 1
//! ```
//!
//! In other words, any number of the flags in `INCLUSIVE` may be combined, but
//! whenever an `EXCLUSIVE` flag is present it must be the only set bit. Adding
//! the same exclusive flag twice is valid because the union still has exactly
//! one bit; adding two different exclusive flags (or an exclusive flag plus
//! any other flag) is a conflict.
//!
//! `INCLUSIVE` and `EXCLUSIVE` do not partition the flag space, exactly as
//! upstream: for buffers `QUERY_RESOLVE` and `ACCELERATION_STRUCTURE_QUERY`
//! are in neither mask, and for textures `UNINITIALIZED`, `TRANSIENT`,
//! `COMPLEX`, `UNKNOWN`, `DEPTH_WRITE`, `STENCIL_WRITE`, `DEPTH_SAMPLED` and
//! `STENCIL_SAMPLED` are in neither mask. The rule above is the complete
//! compatibility predicate for buffers.
//!
//! For textures the upstream `ResourceUses` impl adds a second clause for the
//! depth/stencil write states (~71-82): when a state contains `DEPTH_WRITE`
//! or `STENCIL_WRITE` together with any other bit it is invalid unless it is
//! one of the seven explicit `valid_ds` combinations (depth+stencil writes,
//! depth/stencil write with the other aspect read, or those plus `RESOURCE`
//! and the matching `*_SAMPLED` flag). [`TextureUses::is_invalid`] ports that
//! override exactly. In particular `DEPTH_WRITE | RESOURCE` alone is invalid
//! while `DEPTH_READ | RESOURCE` is valid, and `DEPTH_WRITE | STENCIL_WRITE`
//! is valid.
//!
//! # API
//!
//! * [`BufferUses`] and [`TextureUses`] are hand-written bitflags (no
//!   dependency on `bitflags` or any other crate), with the same flag names,
//!   bit positions, `INCLUSIVE`/`EXCLUSIVE` masks and `KNOWN`/`all()` set as
//!   `wgpu-types`. They provide the `bitflags`-style methods used in
//!   [`crate::flags`] (`empty`, `all`, `bits`, `from_bits`, `from_bits_truncate`,
//!   `from_bits_retain`, `is_empty`, `contains`, `intersects`, `union`,
//!   `intersection`, `difference`, `complement`, `contains_unknown_bits`,
//!   `unknown_bits`) plus `count`, `any_exclusive`, `is_invalid` and
//!   `is_supported_scope_input`. `|` and `&` are implemented as `BitOr`/`BitAnd`
//!   for readability; there are no other operator overloads.
//! * [`UsageScope`] owns two deterministic maps, `BTreeMap<u64, BufferUses>`
//!   and `BTreeMap<u64, TextureUses>`: one accumulated state per whole
//!   resource. Resource identity is a caller-supplied `u64` (the analogue of
//!   an upstream `TrackerIndex`; equality only).
//!   * [`UsageScope::add_buffer`] / [`UsageScope::add_texture`] add one use.
//!     The first use inserts the resource with that state; later uses union
//!     with the current state and check the compatibility rule. On error the
//!     scope is unchanged for that resource.
//!   * [`UsageScope::merge`] merges another scope: buffers in ascending id
//!     order, then textures in ascending id order. The first conflicting
//!     entry returns the error; entries already merged before it stay merged,
//!     the conflicting entry is unchanged, and later entries are not visited
//!     (this is the order and partial-merge behaviour of upstream's
//!     `merge_usage_scope` loop, which returns with `?`).
//!   * [`UsageScope::query_buffer`] / [`UsageScope::query_texture`] return the
//!     accumulated state for an id (`None` when untracked);
//!     [`UsageScope::buffer_entries`] / [`UsageScope::texture_entries`] return
//!     all entries in ascending id order.
//!   * [`UsageScope::clear`], [`UsageScope::is_empty`], `len`,
//!     [`UsageScope::buffer_len`] and [`UsageScope::texture_len`].
//! * [`ResourceUsageCompatibilityError`] is the port's
//!   `ResourceUsageCompatibilityError` analog. Its `Buffer` and `Texture`
//!   variants carry the resource id and an [`InvalidUse`] payload with the
//!   `current_state` already in the scope and the `new_state` that was being
//!   added or merged. The same `InvalidUse` shape is used for both kinds.
//!   `buffer_id` / `texture_id` replace upstream's `ResourceErrorIdent`;
//!   because scopes are whole-resource there are no `mip_levels` /
//!   `array_layers` fields. `resource_kind()`, `resource_id()`,
//!   `is_conflict()` and `is_unsupported()` inspect an error without matching
//!   every variant. `InvalidUse::exclusive_uses()` returns
//!   `(current | new) & EXCLUSIVE`, the value upstream's `Display` prints.
//!
//! # Inputs rejected by this slice (port additions)
//!
//! Upstream usage scopes are fed only by bind-group/view/command code, and
//! `insert` merely `strict_assert!`s that an input state is not already
//! invalid. This port cannot rely on that caller invariant, so it validates
//! its inputs:
//!
//! * texture bits outside `TextureUses::KNOWN`, and the
//!   [`TextureUses::TRANSIENT`], [`TextureUses::COMPLEX`] and
//!   [`TextureUses::UNKNOWN`] flags, are rejected as
//!   [`ResourceUsageCompatibilityError::UnsupportedTextureUses`]. `TRANSIENT`
//!   is a texture-creation-only flag ("not a resource state stored in the
//!   trackers") and `COMPLEX`/`UNKNOWN` are texture-tracker sentinels, not
//!   usage-scope inputs. [`TextureUses::SCOPE_UNSUPPORTED`] is those three
//!   bits; [`TextureUses::is_supported_scope_input`] is false when any of
//!   them or an unknown bit is set;
//! * `BufferUses` is a `u16` whose 16 bits are all defined primitive flags, so
//!   there are no unknown or unsupported buffer flags: every `BufferUses`
//!   value is a supported scope input (`BufferUses::is_supported_scope_input`
//!   is always true, and `from_bits` always succeeds). A buffer conflict is
//!   always reported as the `Buffer` conflict variant;
//! * an invalid single input state that upstream would `strict_assert!` on is
//!   totalized as a conflict error with `current_state == empty()`. This is
//!   what [`UsageScope::add_buffer`] and [`UsageScope::add_texture`] return
//!   when the resource is not yet tracked and the supplied use is already
//!   invalid (for example `COPY_DST | VERTEX`), and what a merge would report
//!   if an invalid state could be present in the incoming scope.
//!
//! All other known flags are accepted. In particular [`TextureUses::UNINITIALIZED`]
//! is treated as an ordinary non-exclusive state (as upstream's rule does),
//! and [`TextureUses::DEPTH_SAMPLED`] / [`TextureUses::STENCIL_SAMPLED`] are
//! accepted because they participate in upstream's `valid_ds` combinations.
//! `INCLUSIVE` / `EXCLUSIVE` are unions of real flags and are handled like any
//! other bit set: `INCLUSIVE` alone is valid for both kinds, `EXCLUSIVE` alone
//! is invalid for both. An empty use is accepted and tracks the resource with
//! an empty state, matching upstream `insert` (empty is not invalid).
//!
//! # Deviations from upstream
//!
//! * **Whole-resource only.** A texture has one `TextureUses` state for the
//!   whole resource. Upstream's per-mip/per-array-layer `ComplexTextureState`,
//!   `TextureSelector`, `mip_levels`/`array_layers` ranges, and the
//!   `SingleOrManyStates` merge branches are not modelled; there is no
//!   subresource selector in `add_texture` or `merge`. The texture
//!   `is_invalid` override is nevertheless ported because it constrains the
//!   one whole-resource state too.
//! * **No trackers or HAL.** No `TrackerIndex` allocation, `Arc` resources,
//!   `ResourceMetadata`, `set_size`/`allow_index`, `remove_usage`, ordered-use
//!   masks, pending transitions/barriers, start/end tracker states, command
//!   buffers, bind-group states, render-bundle scopes or usage-scope pool are
//!   ported. The scope grows with its `BTreeMap` entries.
//! * **Resource identity and errors.** Caller-supplied `u64` ids replace
//!   upstream tracker indices and `ResourceErrorIdent`; texture selector
//!   ranges are omitted from errors; there is no `Error`/`Display`/
//!   `WebGpuError` implementation and no formatted message (Rattle has no
//!   `format!`/`Display` plumbing here). Use the enum payload, `Debug`, and
//!   `InvalidUse::exclusive_uses()` / `InvalidUse::current_state` /
//!   `new_state` instead.
//! * **No `ResourceUses` trait.** The shared compatibility rule is written
//!   as an inherent [`BufferUses::is_invalid`] / [`TextureUses::is_invalid`]
//!   method on each flag type (no user-defined trait impls, following the
//!   rest of this crate). `any_exclusive()` and `bits()` are inherent too.
//! * **Deterministic order.** Both maps are `BTreeMap`s, so iteration and
//!   snapshots are in ascending resource-id order. This is the port's
//!   deterministic analogue of `ResourceMetadata::owned_indices`, which
//!   yields tracker indices in ascending order. Merging visits buffers before
//!   textures, as upstream `UsageScope::merge_bind_group` /
//!   `merge_render_bundle` do.
//! * **Unsupported-input variant.** `UnsupportedTextureUses` and
//!   `is_supported_scope_input` are port additions; upstream has no such
//!   error variant because such states never reach `merge_single`.
//! * **Totalized initial invalid state.** Upstream `insert` asserts
//!   `new_state.is_invalid() == false`; this port reports a conflict error
//!   instead (see above).
//! * **Bitflag implementation.** Manual `u16`/`u32` newtypes, no `bitflags`
//!   proc macro; `from_bits` returns `Option`, `from_bits_retain` keeps
//!   unknown bits, `from_bits_truncate` masks to `KNOWN`; `complement` is over
//!   `KNOWN` (`!bits & KNOWN`), and `is_all` is `contains(KNOWN)`, matching
//!   `bitflags` 2.x `!` and `is_all() == contains(all())` semantics (retained
//!   unknown bits do not affect `is_all`).
//!
//! No closures, iterator adapters, sorting, `unwrap`, `expect` or `panic!`
//! are used in the validation paths.

use core::ops::{BitAnd, BitOr};
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// BufferUses
// ---------------------------------------------------------------------------

/// Buffer usage flags, mirroring `wgpu_types::BufferUses` (a 16-bit bitflag
/// type). Used by the usage-scope compatibility rule; not the same type as
/// [`crate::flags::BufferUsages`] (the descriptor-creation usage mask).
///
/// Every constant has the same name and bit position as upstream
/// `wgpu-types/src/buffer.rs` ~124-166. `INCLUSIVE` and `EXCLUSIVE` are
/// composites, not primitive flags: `KNOWN` is the union of the 16 primitive
/// flags (all bits below bit 16).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BufferUses(pub u16);

impl BufferUses {
    /// The argument to a read-only mapping.
    pub const MAP_READ: Self = Self(1 << 0);
    /// The argument to a write-only mapping.
    pub const MAP_WRITE: Self = Self(1 << 1);
    /// The source of a hardware copy.
    pub const COPY_SRC: Self = Self(1 << 2);
    /// The destination of a hardware copy.
    pub const COPY_DST: Self = Self(1 << 3);
    /// The index buffer used for drawing.
    pub const INDEX: Self = Self(1 << 4);
    /// A vertex buffer used for drawing.
    pub const VERTEX: Self = Self(1 << 5);
    /// A uniform buffer bound in a bind group.
    pub const UNIFORM: Self = Self(1 << 6);
    /// A read-only storage buffer used in a bind group.
    pub const STORAGE_READ_ONLY: Self = Self(1 << 7);
    /// A read-write buffer used in a bind group.
    pub const STORAGE_READ_WRITE: Self = Self(1 << 8);
    /// The indirect or count buffer in an indirect draw or dispatch.
    pub const INDIRECT: Self = Self(1 << 9);
    /// A buffer used to store query results.
    pub const QUERY_RESOLVE: Self = Self(1 << 10);
    /// Buffer used for acceleration structure building.
    pub const ACCELERATION_STRUCTURE_SCRATCH: Self = Self(1 << 11);
    /// Buffer used for bottom level acceleration structure building.
    pub const BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT: Self = Self(1 << 12);
    /// Buffer used for top level acceleration structure building.
    pub const TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT: Self = Self(1 << 13);
    /// A buffer used to store the compacted size of an acceleration structure.
    pub const ACCELERATION_STRUCTURE_QUERY: Self = Self(1 << 14);
    /// Buffer used for storing opaque shader data.
    pub const RAY_TRACING_PIPELINE_SHADER_DATA: Self = Self(1 << 15);

    /// The combination of states that a buffer may be in _at the same time_.
    ///
    /// Upstream `BufferUses::INCLUSIVE`: `MAP_READ | COPY_SRC | INDEX | VERTEX
    /// | UNIFORM | STORAGE_READ_ONLY | INDIRECT |
    /// BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT |
    /// TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT |
    /// RAY_TRACING_PIPELINE_SHADER_DATA`.
    pub const INCLUSIVE: Self = Self(
        Self::MAP_READ.0
            | Self::COPY_SRC.0
            | Self::INDEX.0
            | Self::VERTEX.0
            | Self::UNIFORM.0
            | Self::STORAGE_READ_ONLY.0
            | Self::INDIRECT.0
            | Self::BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT.0
            | Self::TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT.0
            | Self::RAY_TRACING_PIPELINE_SHADER_DATA.0,
    );

    /// The combination of states that a buffer must exclusively be in.
    ///
    /// Upstream `BufferUses::EXCLUSIVE`: `MAP_WRITE | COPY_DST |
    /// STORAGE_READ_WRITE | ACCELERATION_STRUCTURE_SCRATCH`.
    pub const EXCLUSIVE: Self = Self(
        Self::MAP_WRITE.0
            | Self::COPY_DST.0
            | Self::STORAGE_READ_WRITE.0
            | Self::ACCELERATION_STRUCTURE_SCRATCH.0,
    );

    /// All 16 primitive flags; the set of bits accepted by
    /// [`Self::from_bits`] and returned by [`Self::all`].
    pub const KNOWN: Self = Self(0xFFFF);

    /// The empty state (no bits set).
    pub fn empty() -> Self {
        Self(0)
    }

    /// All defined flags (same as [`Self::KNOWN`]).
    pub fn all() -> Self {
        Self::KNOWN
    }

    /// The raw bit pattern.
    pub fn bits(self) -> u16 {
        self.0
    }

    /// Parse a bit pattern, returning `None` if any unknown bit is set.
    pub fn from_bits(bits: u16) -> Option<Self> {
        if (bits & !Self::KNOWN.0) == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    /// Parse a bit pattern, discarding unknown bits.
    pub fn from_bits_truncate(bits: u16) -> Self {
        Self(bits & Self::KNOWN.0)
    }

    /// Keep the raw bit pattern, including unknown bits (`bitflags` 2.x
    /// `from_bits_retain`).
    pub fn from_bits_retain(bits: u16) -> Self {
        Self(bits)
    }

    /// True when no bit (known or unknown) is set.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// True when every known flag is set (`bitflags` 2.x `is_all() ==
    /// contains(all())`). Retained unknown bits are ignored, so a value with
    /// all known flags plus an unknown bit is still "all".
    pub fn is_all(self) -> bool {
        self.contains(Self::KNOWN)
    }

    /// True when every bit of `other` is also set in `self`.
    pub fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// True when `self` and `other` share at least one bit.
    pub fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Bitwise union.
    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Bitwise intersection.
    pub fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Set difference: bits in `self` that are not in `other`.
    pub fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Complement over the known flags: `!self & KNOWN`.
    pub fn complement(self) -> Self {
        Self(!self.0 & Self::KNOWN.0)
    }

    /// True when any bit outside [`Self::KNOWN`] is set.
    pub fn contains_unknown_bits(self) -> bool {
        (self.0 & !Self::KNOWN.0) != 0
    }

    /// The bits outside [`Self::KNOWN`].
    pub fn unknown_bits(self) -> Self {
        Self(self.0 & !Self::KNOWN.0)
    }

    /// Number of set bits (known and unknown).
    pub fn count(self) -> u32 {
        self.0.count_ones()
    }

    /// True if any bit in [`Self::EXCLUSIVE`] is set.
    pub fn any_exclusive(self) -> bool {
        self.intersects(Self::EXCLUSIVE)
    }

    /// The upstream usage-scope compatibility rule
    /// (`wgpu-core/src/track/mod.rs` `ResourceUses::is_invalid`):
    ///
    /// ```text
    /// self.any_exclusive() && self.bits().count_ones() != 1
    /// ```
    ///
    /// Note that this predicate only decides usage compatibility; it is not an
    /// input-validation predicate. Every `BufferUses` value is a supported
    /// scope input because the 16-bit type defines all 16 flags.
    pub fn is_invalid(self) -> bool {
        self.any_exclusive() && self.bits().count_ones() != 1
    }

    /// True when the value is a valid input for [`UsageScope::add_buffer`].
    ///
    /// Upstream `BufferUses` is a `u16` with all 16 bits defined as primitive
    /// flags, so there are no unknown or unsupported buffer bits: this is
    /// always true. Compatibility is decided by [`Self::is_invalid`]. The
    /// method exists for symmetry with
    /// [`TextureUses::is_supported_scope_input`].
    pub fn is_supported_scope_input(self) -> bool {
        !self.contains_unknown_bits()
    }
}

impl BitOr for BufferUses {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl BitAnd for BufferUses {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self {
        self.intersection(rhs)
    }
}

// ---------------------------------------------------------------------------
// TextureUses
// ---------------------------------------------------------------------------

/// Texture usage flags, mirroring `wgpu_types::TextureUses` (a 32-bit
/// bitflag type). Used by the usage-scope compatibility rule; not the same
/// type as [`crate::flags::TextureUsages`] (the descriptor-creation usage
/// mask).
///
/// Every constant has the same name and bit position as upstream
/// `wgpu-types/src/texture.rs` ~223-277. `INCLUSIVE` and `EXCLUSIVE` are
/// composites, not primitive flags. `COMPLEX`, `UNKNOWN` and `TRANSIENT` are
/// defined so the bits and masks match upstream, but they are rejected as
/// scope inputs (see [`Self::SCOPE_UNSUPPORTED`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureUses(pub u32);

impl TextureUses {
    /// The texture is in unknown state (not initialized).
    pub const UNINITIALIZED: Self = Self(1 << 0);
    /// Ready to present image to the surface.
    pub const PRESENT: Self = Self(1 << 1);
    /// The source of a hardware copy.
    pub const COPY_SRC: Self = Self(1 << 2);
    /// The destination of a hardware copy.
    pub const COPY_DST: Self = Self(1 << 3);
    /// Read-only sampled or fetched resource.
    pub const RESOURCE: Self = Self(1 << 4);
    /// The color target of a renderpass.
    pub const COLOR_TARGET: Self = Self(1 << 5);
    /// Read-only depth usage.
    pub const DEPTH_READ: Self = Self(1 << 6);
    /// Read-write depth usage.
    pub const DEPTH_WRITE: Self = Self(1 << 7);
    /// Read-only stencil usage.
    pub const STENCIL_READ: Self = Self(1 << 8);
    /// Read-write stencil usage.
    pub const STENCIL_WRITE: Self = Self(1 << 9);
    /// Read-only storage texture usage.
    pub const STORAGE_READ_ONLY: Self = Self(1 << 10);
    /// Write-only storage texture usage.
    pub const STORAGE_WRITE_ONLY: Self = Self(1 << 11);
    /// Read-write storage texture usage.
    pub const STORAGE_READ_WRITE: Self = Self(1 << 12);
    /// Image atomic enabled storage.
    pub const STORAGE_ATOMIC: Self = Self(1 << 13);
    /// Transient texture that may not have any backing memory. Upstream: "not
    /// a resource state stored in the trackers, only used for passing down
    /// usages to create_texture"; rejected as a scope input here.
    pub const TRANSIENT: Self = Self(1 << 14);

    /// The combination of states that a texture may be in _at the same time_.
    ///
    /// Upstream `TextureUses::INCLUSIVE`: `COPY_SRC | RESOURCE | DEPTH_READ |
    /// STENCIL_READ | STORAGE_READ_ONLY`.
    pub const INCLUSIVE: Self = Self(
        Self::COPY_SRC.0
            | Self::RESOURCE.0
            | Self::DEPTH_READ.0
            | Self::STENCIL_READ.0
            | Self::STORAGE_READ_ONLY.0,
    );

    /// The combination of states that a texture must exclusively be in.
    ///
    /// Upstream `TextureUses::EXCLUSIVE`: `PRESENT | COPY_DST | COLOR_TARGET |
    /// STORAGE_WRITE_ONLY | STORAGE_READ_WRITE | STORAGE_ATOMIC`.
    ///
    /// As upstream, `STORAGE_READ_ONLY` is _not_ in this mask even though its
    /// doc comment calls it exclusive; it is an `INCLUSIVE` bit and may be
    /// combined with the other inclusive bits.
    pub const EXCLUSIVE: Self = Self(
        Self::PRESENT.0
            | Self::COPY_DST.0
            | Self::COLOR_TARGET.0
            | Self::STORAGE_WRITE_ONLY.0
            | Self::STORAGE_READ_WRITE.0
            | Self::STORAGE_ATOMIC.0,
    );

    /// Flag used by the upstream texture tracker to say a texture is in
    /// different states for every sub-resource. Tracker sentinel; rejected as
    /// a scope input here.
    pub const COMPLEX: Self = Self(1 << 15);
    /// Flag used by the upstream texture tracker to say the tracker does not
    /// know the state of the sub-resource. Tracker sentinel; rejected as a
    /// scope input here.
    pub const UNKNOWN: Self = Self(1 << 16);
    /// Flag used by the texture tracker to say the read-only depth aspect of
    /// the texture is sampled.
    pub const DEPTH_SAMPLED: Self = Self(1 << 17);
    /// Flag used by the texture tracker to say the read-only stencil aspect of
    /// the texture is sampled.
    pub const STENCIL_SAMPLED: Self = Self(1 << 18);

    /// All 19 primitive flags; the set of bits accepted by
    /// [`Self::from_bits`] and returned by [`Self::all`].
    pub const KNOWN: Self = Self(0x7FFFF);

    /// The three flags this port rejects as usage-scope inputs (port
    /// addition): [`Self::TRANSIENT`], [`Self::COMPLEX`] and [`Self::UNKNOWN`].
    pub const SCOPE_UNSUPPORTED: Self = Self(
        Self::TRANSIENT.0 | Self::COMPLEX.0 | Self::UNKNOWN.0,
    );

    /// The empty state (no bits set).
    pub fn empty() -> Self {
        Self(0)
    }

    /// All defined flags (same as [`Self::KNOWN`]).
    pub fn all() -> Self {
        Self::KNOWN
    }

    /// The raw bit pattern.
    pub fn bits(self) -> u32 {
        self.0
    }

    /// Parse a bit pattern, returning `None` if any unknown bit is set.
    pub fn from_bits(bits: u32) -> Option<Self> {
        if (bits & !Self::KNOWN.0) == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    /// Parse a bit pattern, discarding unknown bits.
    pub fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & Self::KNOWN.0)
    }

    /// Keep the raw bit pattern, including unknown bits (`bitflags` 2.x
    /// `from_bits_retain`).
    pub fn from_bits_retain(bits: u32) -> Self {
        Self(bits)
    }

    /// True when no bit (known or unknown) is set.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// True when every known flag is set (`bitflags` 2.x `is_all() ==
    /// contains(all())`). Retained unknown bits are ignored, so a value with
    /// all known flags plus an unknown bit is still "all".
    pub fn is_all(self) -> bool {
        self.contains(Self::KNOWN)
    }

    /// True when every bit of `other` is also set in `self`.
    pub fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// True when `self` and `other` share at least one bit.
    pub fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Bitwise union.
    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Bitwise intersection.
    pub fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Set difference: bits in `self` that are not in `other`.
    pub fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Complement over the known flags: `!self & KNOWN`.
    pub fn complement(self) -> Self {
        Self(!self.0 & Self::KNOWN.0)
    }

    /// True when any bit outside [`Self::KNOWN`] is set.
    pub fn contains_unknown_bits(self) -> bool {
        (self.0 & !Self::KNOWN.0) != 0
    }

    /// The bits outside [`Self::KNOWN`].
    pub fn unknown_bits(self) -> Self {
        Self(self.0 & !Self::KNOWN.0)
    }

    /// Number of set bits (known and unknown).
    pub fn count(self) -> u32 {
        self.0.count_ones()
    }

    /// True if any bit in [`Self::EXCLUSIVE`] is set.
    pub fn any_exclusive(self) -> bool {
        self.intersects(Self::EXCLUSIVE)
    }

    /// The upstream texture usage-scope compatibility rule
    /// (`wgpu-core/src/track/texture.rs` `ResourceUses::is_invalid`, ~71-82):
    ///
    /// ```text
    /// (any_exclusive() && bits.count_ones() != 1)
    ///     || (intersects(DEPTH_WRITE | STENCIL_WRITE)
    ///         && bits.count_ones() != 1
    ///         && !valid_ds.contains(self))
    /// ```
    ///
    /// where `valid_ds` is the seven-element list of allowed depth/stencil
    /// write combinations. The base clause is the `ResourceUses` default from
    /// `track/mod.rs`; the second clause is upstream's texture override. Bits
    /// outside `KNOWN` are not rejected by this predicate (see
    /// [`Self::is_supported_scope_input`]).
    pub fn is_invalid(self) -> bool {
        let valid_ds: [Self; 7] = [
            Self::DEPTH_WRITE.union(Self::STENCIL_WRITE),
            Self::DEPTH_WRITE.union(Self::STENCIL_READ),
            Self::STENCIL_WRITE.union(Self::DEPTH_READ),
            Self::DEPTH_WRITE
                .union(Self::RESOURCE)
                .union(Self::STENCIL_READ),
            Self::STENCIL_WRITE
                .union(Self::RESOURCE)
                .union(Self::DEPTH_READ),
            Self::DEPTH_WRITE
                .union(Self::RESOURCE)
                .union(Self::STENCIL_READ)
                .union(Self::STENCIL_SAMPLED),
            Self::STENCIL_WRITE
                .union(Self::RESOURCE)
                .union(Self::DEPTH_READ)
                .union(Self::DEPTH_SAMPLED),
        ];

        let mut is_valid_ds = false;
        let mut index: usize = 0;
        while index < valid_ds.len() {
            if valid_ds[index] == self {
                is_valid_ds = true;
                break;
            }
            index += 1;
        }

        (self.any_exclusive() && self.bits().count_ones() != 1)
            || (self.intersects(Self::DEPTH_WRITE.union(Self::STENCIL_WRITE))
                && self.bits().count_ones() != 1
                && !is_valid_ds)
    }

    /// True when the value is a valid input for [`UsageScope::add_texture`]:
    /// no unknown bits and no [`Self::SCOPE_UNSUPPORTED`] flag
    /// (`TRANSIENT | COMPLEX | UNKNOWN`). Compatibility of the supported
    /// flags is decided by [`Self::is_invalid`].
    pub fn is_supported_scope_input(self) -> bool {
        !self.contains_unknown_bits() && !self.intersects(Self::SCOPE_UNSUPPORTED)
    }
}

impl BitOr for TextureUses {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl BitAnd for TextureUses {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self {
        self.intersection(rhs)
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Which kind of resource a [`ResourceUsageCompatibilityError`] refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    /// A buffer resource.
    Buffer,
    /// A texture resource.
    Texture,
}

/// The conflicting states, mirroring upstream `track/mod.rs::InvalidUse<T>`
/// (~408-433): the state already recorded for the resource and the state that
/// was being added or merged.
///
/// Upstream keeps these fields private and renders them through `Display`;
/// this port makes them public and uses `Debug`/field access instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidUse<T> {
    /// State currently accumulated in the usage scope.
    pub current_state: T,
    /// State supplied by the add/merge that conflicted.
    pub new_state: T,
}

impl InvalidUse<BufferUses> {
    /// `(current_state | new_state) & BufferUses::EXCLUSIVE`, the value
    /// upstream's `InvalidUse::fmt` prints as the exclusive usage involved.
    /// Empty when the conflict is not caused by an `EXCLUSIVE` flag.
    pub fn exclusive_uses(&self) -> BufferUses {
        self.current_state
            .intersection(BufferUses::EXCLUSIVE)
            .union(self.new_state.intersection(BufferUses::EXCLUSIVE))
    }
}

impl InvalidUse<TextureUses> {
    /// `(current_state | new_state) & TextureUses::EXCLUSIVE`, the value
    /// upstream's `InvalidUse::fmt` prints as the exclusive usage involved.
    /// Empty for the depth/stencil `valid_ds` conflicts that are invalid
    /// without an `EXCLUSIVE` bit.
    pub fn exclusive_uses(&self) -> TextureUses {
        self.current_state
            .intersection(TextureUses::EXCLUSIVE)
            .union(self.new_state.intersection(TextureUses::EXCLUSIVE))
    }
}

/// Usage-scope compatibility error, the port's analog of upstream
/// `wgpu-core/src/track/mod.rs::ResourceUsageCompatibilityError` (~350-383).
///
/// The `Buffer` and `Texture` variants are conflicts: the union of
/// `invalid_use.current_state` and `invalid_use.new_state` is
/// `is_invalid()`. Like upstream, the error reports the state *before* the
/// conflicting add (`current_state`) and the newly supplied state
/// (`new_state`), not the invalid union.
///
/// `UnsupportedTextureUses` is a port addition: it reports a texture scope
/// input that cannot be represented in an upstream usage scope (unknown bits,
/// or `TextureUses::{TRANSIENT, COMPLEX, UNKNOWN}`). Upstream has no such
/// variant because these states never reach `merge_single`; in this port they
/// are rejected before any state changes. There is no buffer equivalent:
/// every `u16` bit pattern is a known `BufferUses` flag.
///
/// Upstream additionally carries a `ResourceErrorIdent` (`res`) and selector
/// ranges for textures; here the resource is identified by the caller-supplied
/// `buffer_id` / `texture_id` and textures are whole-resource, so no range
/// fields exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceUsageCompatibilityError {
    /// Adding/merging this buffer use would make the accumulated buffer state
    /// invalid.
    Buffer {
        /// Caller-supplied buffer identity.
        buffer_id: u64,
        /// Current state and conflicting new state.
        invalid_use: InvalidUse<BufferUses>,
    },
    /// Adding/merging this texture use would make the accumulated texture
    /// state invalid.
    Texture {
        /// Caller-supplied texture identity.
        texture_id: u64,
        /// Current state and conflicting new state.
        invalid_use: InvalidUse<TextureUses>,
    },
    /// The supplied texture use has bits outside [`TextureUses::KNOWN`] or
    /// contains one of [`TextureUses::SCOPE_UNSUPPORTED`] (`TRANSIENT`,
    /// `COMPLEX`, `UNKNOWN`). Port addition; the scope was not modified.
    UnsupportedTextureUses {
        /// Caller-supplied texture identity from the failed call.
        texture_id: u64,
        /// The rejected value, exactly as supplied.
        uses: TextureUses,
    },
}

impl ResourceUsageCompatibilityError {
    /// Whether the error refers to a buffer or a texture.
    pub fn resource_kind(&self) -> ResourceKind {
        match self {
            Self::Buffer { .. } => ResourceKind::Buffer,
            Self::Texture { .. } | Self::UnsupportedTextureUses { .. } => ResourceKind::Texture,
        }
    }

    /// The caller-supplied resource id carried by the error.
    pub fn resource_id(&self) -> u64 {
        match self {
            Self::Buffer { buffer_id, .. } => *buffer_id,
            Self::Texture { texture_id, .. }
            | Self::UnsupportedTextureUses { texture_id, .. } => *texture_id,
        }
    }

    /// True for the `Buffer` and `Texture` conflict variants.
    pub fn is_conflict(&self) -> bool {
        match self {
            Self::Buffer { .. } | Self::Texture { .. } => true,
            Self::UnsupportedTextureUses { .. } => false,
        }
    }

    /// True for the `UnsupportedTextureUses` input-rejection variant (port
    /// addition).
    pub fn is_unsupported(&self) -> bool {
        !self.is_conflict()
    }
}

// ---------------------------------------------------------------------------
// UsageScope
// ---------------------------------------------------------------------------

/// Whole-resource usage scope: the accumulated `BufferUses` / `TextureUses`
/// per caller-supplied resource id.
///
/// This ports the compatibility-checking core of upstream
/// `wgpu-core/src/track/mod.rs::UsageScope` and its
/// `BufferUsageScope`/`TextureUsageScope`: adding a use unions it with the
/// resource's current state and rejects the union when
/// [`BufferUses::is_invalid`] / [`TextureUses::is_invalid`] says so.
///
/// Resources are stored in `BTreeMap`s keyed by `u64`, so all iteration and
/// snapshots are in ascending id order (deterministic; the `u64` is the
/// analogue of an upstream tracker index). A texture has one state for the
/// whole resource; there are no selectors, subresource ranges, HAL
/// transitions, tracker indices or bind-group states in this slice.
///
/// The scope is `Clone`/`Debug`/`Default`/`PartialEq`/`Eq`; `new()` is the
/// same as `Default`. Adding an invalid or unsupported use returns an error and
/// leaves the scope unchanged. Merging is incremental in deterministic order
/// and is not rolled back on error (see [`UsageScope::merge`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UsageScope {
    buffers: BTreeMap<u64, BufferUses>,
    textures: BTreeMap<u64, TextureUses>,
}

impl UsageScope {
    /// Create an empty scope.
    pub fn new() -> Self {
        UsageScope {
            buffers: BTreeMap::new(),
            textures: BTreeMap::new(),
        }
    }

    /// Add one buffer use to the scope.
    ///
    /// The first use of a buffer inserts it; later uses union with the current
    /// state. The union is accepted only when `merged.is_invalid()` is false,
    /// following upstream `UsageScope <- Resource = insert(scope, usage) OR
    /// merge(scope, usage)`. On a conflict the stored state is unchanged and
    /// the error carries the state before this call as `current_state` and
    /// `uses` as `new_state`; for an untracked buffer `current_state` is
    /// [`BufferUses::empty`] (so an already-invalid single input is reported
    /// as a conflict instead of upstream's `strict_assert!`).
    ///
    /// All 16 `BufferUses` bits are known flags, so no buffer input is
    /// rejected as unsupported; a buffer error is always the `Buffer` conflict
    /// variant. An empty use is accepted and tracks the buffer with an empty
    /// state (upstream `insert` does not reject empty states).
    pub fn add_buffer(
        &mut self,
        buffer_id: u64,
        uses: BufferUses,
    ) -> Result<(), ResourceUsageCompatibilityError> {
        let current = match self.buffers.get(&buffer_id) {
            Some(current) => *current,
            None => BufferUses::empty(),
        };
        let merged = current.union(uses);
        if merged.is_invalid() {
            return Err(ResourceUsageCompatibilityError::Buffer {
                buffer_id,
                invalid_use: InvalidUse {
                    current_state: current,
                    new_state: uses,
                },
            });
        }
        self.buffers.insert(buffer_id, merged);
        Ok(())
    }

    /// Add one texture use to the scope.
    ///
    /// Same rules as [`Self::add_buffer`] with [`TextureUses`] and
    /// [`TextureUses::is_invalid`] (the base any-exclusive rule plus
    /// upstream's depth/stencil `valid_ds` override). On a conflict the stored
    /// state is unchanged and the error carries `current_state` and
    /// `new_state`; an untracked texture uses
    /// [`TextureUses::empty`] as `current_state`.
    ///
    /// Unknown bits and [`TextureUses::SCOPE_UNSUPPORTED`] (`TRANSIENT`,
    /// `COMPLEX`, `UNKNOWN`) are rejected before the compatibility check with
    /// [`ResourceUsageCompatibilityError::UnsupportedTextureUses`], leaving
    /// the scope unchanged. An empty use is accepted and tracks the texture
    /// with an empty state.
    pub fn add_texture(
        &mut self,
        texture_id: u64,
        uses: TextureUses,
    ) -> Result<(), ResourceUsageCompatibilityError> {
        if !uses.is_supported_scope_input() {
            return Err(ResourceUsageCompatibilityError::UnsupportedTextureUses {
                texture_id,
                uses,
            });
        }

        let current = match self.textures.get(&texture_id) {
            Some(current) => *current,
            None => TextureUses::empty(),
        };
        let merged = current.union(uses);
        if merged.is_invalid() {
            return Err(ResourceUsageCompatibilityError::Texture {
                texture_id,
                invalid_use: InvalidUse {
                    current_state: current,
                    new_state: uses,
                },
            });
        }
        self.textures.insert(texture_id, merged);
        Ok(())
    }

    /// Merge `other` into this scope (upstream `merge_usage_scope`).
    ///
    /// Upstream `UsageScope` merges are ordered: all buffers of the incoming
    /// scope are merged first, then all textures; within each kind the
    /// incoming tracker's owned indices are visited in ascending order.
    /// `BTreeMap` iteration gives the same deterministic order here: buffers
    /// in ascending `buffer_id` order, then textures in ascending `texture_id`
    /// order.
    ///
    /// Each entry is merged exactly as if it had been passed to
    /// [`Self::add_buffer`] / [`Self::add_texture`]. The first invalid union
    /// stops the merge and returns the conflict error (payload `current_state`
    /// = the destination's state before that entry, `new_state` = the incoming
    /// state). Mirroring upstream's `?` loop, the merge is **not**
    /// transactional: entries visited before the conflicting one remain
    /// merged, the conflicting entry is unchanged, and entries after it
    /// (including all textures after a buffer conflict) are not visited.
    ///
    /// Merging an empty scope is a no-op. Merging a clone of this scope into
    /// itself is valid: unioning a valid state with itself changes no bits (a
    /// single exclusive flag stays a single exclusive flag). Entries present
    /// only in `other` are inserted with their full incoming state, exactly
    /// like upstream's `insert` fast path.
    pub fn merge(&mut self, other: &UsageScope) -> Result<(), ResourceUsageCompatibilityError> {
        for (buffer_id, incoming) in other.buffers.iter() {
            self.add_buffer(*buffer_id, *incoming)?;
        }
        for (texture_id, incoming) in other.textures.iter() {
            self.add_texture(*texture_id, *incoming)?;
        }
        Ok(())
    }

    /// The accumulated uses of `buffer_id`, or `None` when the buffer is not
    /// tracked by this scope.
    pub fn query_buffer(&self, buffer_id: u64) -> Option<BufferUses> {
        match self.buffers.get(&buffer_id) {
            Some(uses) => Some(*uses),
            None => None,
        }
    }

    /// The accumulated uses of `texture_id`, or `None` when the texture is
    /// not tracked by this scope.
    pub fn query_texture(&self, texture_id: u64) -> Option<TextureUses> {
        match self.textures.get(&texture_id) {
            Some(uses) => Some(*uses),
            None => None,
        }
    }

    /// All buffer entries in ascending id order (a deterministic snapshot).
    pub fn buffer_entries(&self) -> Vec<(u64, BufferUses)> {
        let mut entries: Vec<(u64, BufferUses)> = Vec::new();
        for (buffer_id, uses) in self.buffers.iter() {
            entries.push((*buffer_id, *uses));
        }
        entries
    }

    /// All texture entries in ascending id order (a deterministic snapshot).
    pub fn texture_entries(&self) -> Vec<(u64, TextureUses)> {
        let mut entries: Vec<(u64, TextureUses)> = Vec::new();
        for (texture_id, uses) in self.textures.iter() {
            entries.push((*texture_id, *uses));
        }
        entries
    }

    /// Remove every tracked resource (both buffers and textures); the scope
    /// becomes empty and reusable.
    pub fn clear(&mut self) {
        self.buffers.clear();
        self.textures.clear();
    }

    /// True when no buffers and no textures are tracked.
    pub fn is_empty(&self) -> bool {
        self.buffers.is_empty() && self.textures.is_empty()
    }

    /// Number of tracked buffers.
    pub fn buffer_len(&self) -> usize {
        self.buffers.len()
    }

    /// Number of tracked textures.
    pub fn texture_len(&self) -> usize {
        self.textures.len()
    }

    /// Total number of tracked resources (`buffer_len() + texture_len()`).
    pub fn len(&self) -> usize {
        self.buffers.len() + self.textures.len()
    }
}
