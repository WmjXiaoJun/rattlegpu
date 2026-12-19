//! Query-set, timestamp-write and query-resolve validation.
//!
//! This module ports the host-independent validation for query sets and query
//! commands from the pinned wgpu revision
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`:
//!
//! * `wgpu-core/src/device/resource.rs`: `Device::create_query_set_inner`
//!   (~5645-5690) and `resource::CreateQuerySetError` (~3389-3409);
//! * `wgpu-core/src/command/query.rs`: `SimplifiedQueryType` (~127-141),
//!   `QueryResetMap` (~65-125, the usage-tracking half only),
//!   `QueryUseError` (~177-221), `ResolveError` (~223-257),
//!   `QuerySet::validate_query` (~259-292), the encoder `write_timestamp`
//!   gate (~496-518), and the pure checks of `resolve_query_set`
//!   (~520-582);
//! * `wgpu-core/src/command/mod.rs`: `validate_pass_timestamp_writes`
//!   (~971-1025) and `TimestampWritesError` (~1771-1789);
//! * `wgpu-types/src/lib.rs`: `QUERY_RESOLVE_BUFFER_ALIGNMENT` (line 230),
//!   `QUERY_SET_MAX_QUERIES` (line 265), `QUERY_SIZE` (line 270),
//!   `QuerySetDescriptor` (lines 524-552), `QueryType` (lines 554-631) and
//!   `PipelineStatisticsTypes` (lines 635-675);
//! * `wgpu-types/src/features.rs`: `TIMESTAMP_QUERY`,
//!   `PIPELINE_STATISTICS_QUERY`, `TIMESTAMP_QUERY_INSIDE_ENCODERS` and
//!   `TIMESTAMP_QUERY_INSIDE_PASSES`.
//!
//! Everything in this module is pure: it reads descriptors and plain value
//! views and returns either resolved information or the first upstream error.
//! Nothing here calls a GPU, device, command encoder, resource tracker or
//! HAL.
//!
//! # Inputs: descriptors, not resources
//!
//! * [`QuerySetDescriptor`] mirrors `wgpu_types::QuerySetDescriptor` without
//!   its label. [`validate_query_set_descriptor`] returns a [`QuerySetInfo`]:
//!   the validated query type and count plus the derived element count,
//!   [`QUERY_SIZE`] and per-query buffer `stride` that upstream computes in
//!   `resolve_query_set`.
//! * [`validate_query_use`] validates one query index against a
//!   [`QuerySetInfo`]. Upstream's `QuerySet::validate_query` also takes a
//!   `QueryResetMap`, which tracks which slots have already been used in the
//!   current render pass. The port models just that state per query set as a
//!   [`QueryUseTracker`], passed optionally (`None` is upstream's
//!   `reset_state: None`). It does not model the map's query-set identity,
//!   hardware resets or reset runs.
//! * [`validate_pass_timestamp_writes`] takes a [`PassTimestampWrites`]
//!   carrying a [`QuerySetInfo`] instead of an `Arc<QuerySet>`.
//! * [`validate_query_resolve`] takes a [`BufferInfo`] (the buffer size and
//!   usage view shared with [`crate::copy_command`]) in place of an
//!   `Arc<Buffer>`.
//!
//! Upstream's `check_is_valid`, `same_device`, `check_destroyed` and
//! `try_raw` resource-state checks have no host-independent counterpart and
//! are omitted: callers are assumed to pass a live query set and buffer on
//! one device. Device errors, destroyed-resource errors, tracker updates,
//! barriers, memory initialization, query writes bookkeeping, deferred
//! resolve recording, timestamp normalization and HAL calls are likewise
//! outside this slice.
//!
//! # Feature gates and [`QueryFeatureToggles`]
//!
//! This crate's [`crate::flags::Features`] is a full 32-bit semantic subset of
//! upstream's two-lane feature set. None of the query features below has a
//! bit in it, so they are supplied through the port-local
//! [`QueryFeatureToggles`] struct. Each field is mapped by name to one
//! upstream `wgpu_types::Features` constant (its upstream bit position is
//! unrelated to this struct's layout):
//!
//! | `QueryFeatureToggles` field | upstream `Features` constant |
//! |---|---|
//! | `timestamp_query` | `Features::TIMESTAMP_QUERY` |
//! | `pipeline_statistics_query` | `Features::PIPELINE_STATISTICS_QUERY` |
//! | `timestamp_query_inside_encoders` | `Features::TIMESTAMP_QUERY_INSIDE_ENCODERS` |
//! | `timestamp_query_inside_passes` | `Features::TIMESTAMP_QUERY_INSIDE_PASSES` |
//!
//! [`QueryFeature`] is the corresponding enum used as the payload of
//! `MissingFeatures` errors (upstream wraps the missing `Features` bitmask).
//! Which validator reads which gate:
//!
//! * [`validate_query_set_descriptor`] requires `timestamp_query` for
//!   [`QueryType::Timestamp`] and `pipeline_statistics_query` for
//!   [`QueryType::PipelineStatistics`], in upstream's `match desc.ty` order
//!   and before the count checks;
//! * [`validate_pass_timestamp_writes`] requires `timestamp_query` exactly
//!   as upstream's `validate_pass_timestamp_writes` does;
//! * [`validate_encoder_timestamp_write`] requires
//!   `timestamp_query_inside_encoders`, matching the encoder
//!   `write_timestamp` gate in `command/query.rs`;
//! * `timestamp_query_inside_passes` is carried for mapping completeness only.
//!   No validator in the pinned excerpt reads it: pass timestamp writes only
//!   require `TIMESTAMP_QUERY`, while `RenderPass::write_timestamp` and
//!   `ComputePass::write_timestamp` live in upstream `command/pass.rs`, which
//!   is outside this batch. In particular, [`validate_pass_timestamp_writes`]
//!   must *not* require this toggle.
//!
//! # Check order
//!
//! Each validator preserves the upstream order, so the first failing check
//! determines the returned error.
//!
//! ## [`validate_query_set_descriptor`] — `create_query_set_inner`
//!
//! 0. `device.check_is_valid()` is omitted.
//! 1. `match desc.ty`: [`QueryType::Timestamp`] requires
//!    `timestamp_query`; [`QueryType::PipelineStatistics`] requires
//!    `pipeline_statistics_query`; [`QueryType::Occlusion`] requires no
//!    feature. A missing feature is
//!    [`CreateQuerySetError::MissingFeatures`].
//! 2. `count == 0` -> [`CreateQuerySetError::ZeroCount`].
//! 3. `count > QUERY_SET_MAX_QUERIES` ->
//!    [`CreateQuerySetError::TooManyQueries`] with `count` and `maximum`.
//! 4. HAL query-set creation is omitted; on success the returned
//!    [`QuerySetInfo`] carries the derived element count, query size and
//!    stride.
//!
//! The feature check precedes the count checks: a disabled timestamp feature
//! wins over a zero or excessive count.
//!
//! ## [`validate_query_use`] — `QuerySet::validate_query`
//!
//! 1. `query_index >= query_set.count` ->
//!    [`QueryUseError::OutOfBounds`] (`query_index`, `query_set_size`); the
//!    tracker is not touched. Upstream notes that subsequent code assumes the
//!    index is good, so this check runs first.
//! 2. If a tracker is supplied, mark the index used. If it was already used ->
//!    [`QueryUseError::UsedTwiceInsideRenderpass`]. This runs *before* the
//!    type check and the mark is kept even when the type check then fails,
//!    exactly like upstream's `QueryResetMap::use_query_set`.
//! 3. The set's [`SimplifiedQueryType`] differs from the requested
//!    `query_type` -> [`QueryUseError::IncompatibleType`] with both
//!    `set_type` and `query_type`.
//!
//! With `used_queries: None` the same index may be used repeatedly (upstream
//! passes `None` outside the render-pass reset map). [`QuerySetInfo::validate_query`]
//! is an inherent forwarding entry point with upstream's method shape.
//!
//! ## [`validate_pass_timestamp_writes`] — `validate_pass_timestamp_writes`
//!
//! 1. `timestamp_query` missing -> [`PassTimestampWritesError::MissingFeatures`]
//!    with [`QueryFeature::TimestampQuery`].
//! 2. `query_set.check_is_valid()` and `query_set.same_device()` are omitted.
//! 3. For each supplied index, beginning first and end second:
//!    [`validate_query_use`] with [`SimplifiedQueryType::Timestamp`] and
//!    `used_queries: None` -> bounds ([`QueryUseError::OutOfBounds`]) then
//!    type ([`QueryUseError::IncompatibleType`]); wrapped as
//!    [`PassTimestampWritesError::QueryUse`].
//! 4. If both indices are `Some` and equal ->
//!    [`TimestampWritesError::IndicesEqual`] with `idx`, wrapped as
//!    [`PassTimestampWritesError::TimestampWrites`].
//! 5. If both indices are `None` -> [`TimestampWritesError::IndicesMissing`].
//!
//! One index may be `Some` and the other `None`; both may be distinct valid
//! slots. Because no tracker is passed, only the equal-index rule limits
//! reusing the same slot. Note that when both indices are `None` no index is
//! ever type-checked, so a non-timestamp query set still produces
//! `IndicesMissing` (upstream order).
//!
//! ## [`validate_encoder_timestamp_write`] — encoder `write_timestamp` gate
//!
//! 1. `timestamp_query_inside_encoders` missing ->
//!    [`TimestampWriteError::MissingFeatures`] with
//!    [`QueryFeature::TimestampQueryInsideEncoders`].
//! 2. `same_device` is omitted; then [`validate_query_use`] with
//!    [`SimplifiedQueryType::Timestamp`] and no tracker -> bounds then type,
//!    wrapped as [`TimestampWriteError::QueryUse`].
//!
//! Upstream requires `TIMESTAMP_QUERY_INSIDE_ENCODERS` (not
//! `TIMESTAMP_QUERY`) at this call site; query-set creation already required
//! `TIMESTAMP_QUERY`. The write itself, the tracker insert and the
//! `record_query_write` bookkeeping are omitted.
//!
//! ## [`validate_query_resolve`] — `resolve_query_set` pure checks
//!
//! 1. `destination_offset` is not a multiple of
//!    [`QUERY_RESOLVE_BUFFER_ALIGNMENT`] (256) ->
//!    [`ResolveError::BufferOffsetAlignment`]. This is upstream's first
//!    check, before even the buffer usage check.
//! 2. `same_device`, `check_destroyed` and the tracker's `COPY_DST`
//!    transition are omitted.
//! 3. The destination buffer's usage lacks `QUERY_RESOLVE` ->
//!    [`ResolveError::MissingBufferUsage`] carrying `actual` and `expected`
//!    (`expected` is always [`BufferUsages::QUERY_RESOLVE`]).
//! 4. `end_query = start_query + query_count` in `u64`;
//!    `end_query > query_set.count` -> [`ResolveError::QueryOverrun`]
//!    (`start_query`, `end_query: u64`, `query_set_size`).
//! 5. `elements_per_query` from the query type: 1 for occlusion, 1 for
//!    timestamps, and the number of set bits of the
//!    [`PipelineStatisticsTypes`] for pipeline statistics. `stride` is
//!    `elements_per_query * QUERY_SIZE`; `bytes_used` is
//!    `stride * query_count` widened to `u64`.
//! 6. `buffer_end_offset = destination_offset + bytes_used` (checked), which
//!    must be `<= destination.size`; otherwise
//!    [`ResolveError::BufferOverrun`] with `start_query`, `end_query: u32`,
//!    `stride`, `buffer_size`, `buffer_start_offset` and `bytes_used`.
//!    On success the returned [`QueryResolveInfo`] carries all derived values
//!    for the caller's copy/initialization steps.
//!
//! A zero `query_count` still runs every check: the offset must be aligned,
//! the buffer must have `QUERY_RESOLVE` usage, `start_query` must not exceed
//! the set size (so `start_query == count` is accepted), and
//! `destination_offset` may equal `buffer_size` but not exceed it. With a
//! pipeline-statistics set whose bits are empty the stride is 0 and an
//! in-range resolve occupies no destination bytes (upstream computes
//! `ps.bits().count_ones() == 0`); the offset still has to be aligned and
//! within `0..=buffer_size`.
//!
//! # Overflow safety and deviations from upstream
//!
//! * **No panics on any input.** Upstream's
//!   `expect("stride * query_count overflowed u32, should be unreachable")`
//!   and `expect("u32 overflow for end_query ...")` are totalized:
//!   `end_query` is compared in `u64` and cast to `u32` only after the
//!   `<= query_set.count` check (so the cast is exact); `stride` and
//!   `bytes_used` use saturating arithmetic, which is exact for every
//!   [`QueryType`] because the maximum stride is 8 set bits * 8 = 64 bytes.
//!   `destination_offset + bytes_used` uses `checked_add`; an addition
//!   overflow yields [`ResolveError::BufferOverrun`] with the full payload
//!   (even when `buffer_size == u64::MAX`). Upstream's
//!   `destination_offset.is_multiple_of(256)` is re-expressed with
//!   [`crate::units::is_multiple_of`], which agrees on every `u64` (including
//!   zero).
//! * **`QuerySetInfo` is informational.** The stride fields returned by
//!   [`validate_query_set_descriptor`] mirror upstream's computation at
//!   resolve time. [`validate_query_resolve`] recomputes the stride from
//!   `query_set.ty` (as upstream reads `query_set.desc.ty`), so a
//!   hand-constructed [`QuerySetInfo`] cannot forge a smaller stride.
//! * **Feature payloads.** [`CreateQuerySetError::MissingFeatures`],
//!   [`PassTimestampWritesError::MissingFeatures`] and
//!   [`TimestampWriteError::MissingFeatures`] carry a [`QueryFeature`] rather
//!   than the missing `Features` bitmask, because the port's [`Features`]
//!   has no query bits. See the mapping above.
//! * **`MissingBufferUsage` payload.** Upstream wraps
//!   `MissingBufferUsageError { actual, expected, res }`. The port keeps
//!   `actual`/`expected` and omits the resource identity `res` (there are no
//!   host resource handles).
//! * **`QueryUseError`.** All validation-relevant upstream variants and
//!   payloads are present. Only `OutOfBounds`, `UsedTwiceInsideRenderpass`
//!   and `IncompatibleType` can be produced by this module's validators;
//!   `AlreadyStarted`, `AlreadyStopped` and `MissingEnd` belong to upstream's
//!   occlusion/pipeline-statistics begin/end state machine (and encoder
//!   finish), which is outside this host-independent slice. Upstream's
//!   `Device` and `DestroyedResource` variants are omitted.
//! * **`PassTimestampWritesError`.** Upstream's validator is generic over a
//!   pass error `E` with `From<TimestampWritesError>`, `From<QueryUseError>`
//!   and `From<MissingFeatures>`. The port flattens those conversions into
//!   one enum that nests [`TimestampWritesError`] under `TimestampWrites`
//!   and [`QueryUseError`] under `QueryUse`.
//! * **No unknown-bits check for pipeline statistics.** Upstream's
//!   `create_query_set_inner` accepts any `PipelineStatisticsTypes` value and
//!   only counts its bits; the port preserves that. `PipelineStatisticsTypes`
//!   exposes upstream's five constants, `from_bits` rejects bits outside them
//!   and `from_bits_truncate` masks them, but the descriptor validator itself
//!   does not reject unknown bits.
//! * **`QueryResetMap` usage tracking.** [`QueryUseTracker`] models only the
//!   per-slot `Vec<bool>` ("used") state of upstream's per-render-pass map;
//!   one tracker corresponds to one query set in one pass. `reset` clears the
//!   flags; the actual `reset_queries` HAL runs and the map of query sets are
//!   omitted.
//! * **`QuerySetInfo::new`** is a port convenience for building an info value
//!   without validation (used by callers that already own a validated
//!   descriptor and by tests). Prefer [`validate_query_set_descriptor`] for
//!   user-provided descriptors.
//! * **`validate_query_resolve` returns [`QueryResolveInfo`].** Upstream's
//!   command encoder consumes the same values and returns `()`; the pure port
//!   returns the computed `end_query`, `stride`, `bytes_used` and buffer
//!   offsets so they can be tested and reused by the caller's copy step.

use crate::copy_command::BufferInfo;
use crate::flags::BufferUsages;
use crate::units::{is_multiple_of, BufferAddress};

/// An offset into the query resolve destination buffer has to be aligned to
/// this number of bytes (upstream `wgpu_types::QUERY_RESOLVE_BUFFER_ALIGNMENT`).
pub const QUERY_RESOLVE_BUFFER_ALIGNMENT: BufferAddress = 256;

/// Maximum number of query result slots that can be requested in a
/// [`QuerySetDescriptor`] (upstream `wgpu_types::QUERY_SET_MAX_QUERIES`).
pub const QUERY_SET_MAX_QUERIES: u32 = 4096;

/// Size in bytes of a single piece of query data (upstream
/// `wgpu_types::QUERY_SIZE`).
pub const QUERY_SIZE: u32 = 8;

/// Flags for which pipeline data should be recorded in a query.
///
/// Mirrors `wgpu_types::PipelineStatisticsTypes` (a `u8` bitflags type). The
/// number of bits set is the number of 64-bit values a single pipeline
/// statistics query occupies when resolved, and the order upstream writes them
/// in is the declaration order below.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PipelineStatisticsTypes(pub u8);

impl PipelineStatisticsTypes {
    /// Amount of times the vertex shader is run (accounts for the vertex
    /// cache when doing indexed rendering).
    pub const VERTEX_SHADER_INVOCATIONS: Self = Self(1 << 0);
    /// Amount of times the clipper is invoked (also the amount of triangles
    /// output by the vertex shader).
    pub const CLIPPER_INVOCATIONS: Self = Self(1 << 1);
    /// Amount of primitives not culled by the clipper.
    pub const CLIPPER_PRIMITIVES_OUT: Self = Self(1 << 2);
    /// Amount of times the fragment shader is run (accounts for 2x2 blocks).
    pub const FRAGMENT_SHADER_INVOCATIONS: Self = Self(1 << 3);
    /// Amount of times a compute shader is invoked.
    pub const COMPUTE_SHADER_INVOCATIONS: Self = Self(1 << 4);

    /// All bits defined by upstream's `PipelineStatisticsTypes`.
    pub const KNOWN: Self = Self(
        Self::VERTEX_SHADER_INVOCATIONS.0
            | Self::CLIPPER_INVOCATIONS.0
            | Self::CLIPPER_PRIMITIVES_OUT.0
            | Self::FRAGMENT_SHADER_INVOCATIONS.0
            | Self::COMPUTE_SHADER_INVOCATIONS.0,
    );

    /// No statistics selected.
    pub fn empty() -> Self {
        Self(0)
    }

    /// All five statistics selected.
    pub fn all() -> Self {
        Self::KNOWN
    }

    /// The raw bits (upstream `bitflags::bits`).
    pub fn bits(self) -> u8 {
        self.0
    }

    /// Returns `Some` when `bits` contains only known bits.
    pub fn from_bits(bits: u8) -> Option<Self> {
        if (bits & !Self::KNOWN.0) == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    /// Drops unknown bits and keeps the known ones.
    pub fn from_bits_truncate(bits: u8) -> Self {
        Self(bits & Self::KNOWN.0)
    }

    /// `true` when no bit is set.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// `true` when every bit of `other` is set in `self`.
    pub fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// `true` when `self` and `other` share at least one bit.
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

    /// Number of set bits, as a `u32`.
    ///
    /// This is the port's replacement for upstream's
    /// `ps.bits().count_ones()` and counts every bit in the raw `u8`, exactly
    /// like that expression. For the five defined flags the result is in
    /// `0..=5`.
    pub fn count_ones(self) -> u32 {
        let mut bits = self.0;
        let mut count = 0u32;
        while bits != 0 {
            count += (bits & 1) as u32;
            bits = bits >> 1;
        }
        count
    }
}

/// Type of queries contained in a query set.
///
/// Mirrors `wgpu_types::QueryType`. Upstream derives only `Copy`, `Clone` and
/// `Debug`; the port also derives equality and hashing so the type can be
/// compared in validation results and tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueryType {
    /// An occlusion query reports whether any fragment passed all tests.
    Occlusion,
    /// A timestamp query records a GPU timestamp (requires
    /// `Features::TIMESTAMP_QUERY`).
    Timestamp,
    /// A pipeline statistics query records the counters selected by its
    /// [`PipelineStatisticsTypes`] (requires
    /// `Features::PIPELINE_STATISTICS_QUERY`).
    PipelineStatistics(PipelineStatisticsTypes),
}

impl QueryType {
    /// The type-erased classification upstream uses for query-use checks.
    pub fn simplified(self) -> SimplifiedQueryType {
        SimplifiedQueryType::from(self)
    }

    /// Number of 64-bit result values one query of this type occupies.
    ///
    /// Upstream computes this in `resolve_query_set`:
    /// `Occlusion => 1`, `Timestamp => 1`,
    /// `PipelineStatistics(ps) => ps.bits().count_ones()`.
    pub fn elements_per_query(self) -> u32 {
        match self {
            QueryType::Occlusion => 1,
            QueryType::Timestamp => 1,
            QueryType::PipelineStatistics(statistics) => statistics.count_ones(),
        }
    }
}

/// Type-erased query type used by `validate_query`.
///
/// Mirrors `wgpu_core::command::query::SimplifiedQueryType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SimplifiedQueryType {
    /// Occlusion query.
    Occlusion,
    /// Timestamp query.
    Timestamp,
    /// Any pipeline statistics query, regardless of its selected bits.
    PipelineStatistics,
}

impl From<QueryType> for SimplifiedQueryType {
    fn from(query_type: QueryType) -> Self {
        match query_type {
            QueryType::Occlusion => SimplifiedQueryType::Occlusion,
            QueryType::Timestamp => SimplifiedQueryType::Timestamp,
            QueryType::PipelineStatistics(_) => SimplifiedQueryType::PipelineStatistics,
        }
    }
}

/// A query-set descriptor without a label.
///
/// The fields match `wgpu_types::QuerySetDescriptor` apart from `label`, which
/// is irrelevant to validation and omitted so the descriptor is lifetime-free.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuerySetDescriptor {
    /// Kind of query that this query set contains.
    pub ty: QueryType,
    /// Total number of query result slots; must be non-zero and at most
    /// [`QUERY_SET_MAX_QUERIES`].
    pub count: u32,
}

/// The validated, derived facts about a query set.
///
/// Upstream keeps the user descriptor on `QuerySet` and computes the stride
/// lazily in `resolve_query_set`; the port returns those derived values from
/// [`validate_query_set_descriptor`] so callers do not have to repeat the
/// query-type match. `elements_per_query`, `query_size` and `stride` are
/// informational: [`validate_query_resolve`] recomputes the stride from `ty`
/// exactly as upstream does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QuerySetInfo {
    /// The query type from the descriptor.
    pub ty: QueryType,
    /// Number of query result slots (already validated non-zero and at most
    /// [`QUERY_SET_MAX_QUERIES`] when produced by
    /// [`validate_query_set_descriptor`]).
    pub count: u32,
    /// Number of 64-bit result values per query
    /// (`QueryType::elements_per_query`).
    pub elements_per_query: u32,
    /// Size in bytes of one result value: always [`QUERY_SIZE`] (8).
    pub query_size: u32,
    /// Bytes per query slot in a resolve destination buffer:
    /// `elements_per_query * QUERY_SIZE`.
    pub stride: u32,
}

impl QuerySetInfo {
    /// Build an info value from a query type and count without validating it.
    ///
    /// This computes `elements_per_query`, `query_size` and `stride` just like
    /// upstream's resolve step. It performs none of
    /// [`validate_query_set_descriptor`]'s feature/count checks; use that
    /// function for descriptors from users. This constructor is useful for
    /// tests (for example, counts beyond [`QUERY_SET_MAX_QUERIES`] for
    /// overflow checks) and for callers that already validated the descriptor.
    pub fn new(ty: QueryType, count: u32) -> Self {
        let elements_per_query = ty.elements_per_query();
        let stride = elements_per_query.saturating_mul(QUERY_SIZE);
        Self {
            ty,
            count,
            elements_per_query,
            query_size: QUERY_SIZE,
            stride,
        }
    }

    /// Validate one query use against this query set.
    ///
    /// Mirrors upstream's `QuerySet::validate_query(query_type, query_index,
    /// reset_state)` method; it forwards to [`validate_query_use`] with the
    /// same check order and error payloads.
    pub fn validate_query(
        &self,
        query_type: SimplifiedQueryType,
        query_index: u32,
        used_queries: Option<&mut QueryUseTracker>,
    ) -> Result<(), QueryUseError> {
        validate_query_use(self, query_type, query_index, used_queries)
    }
}

/// The query features that the port's 32-bit [`Features`] cannot represent.
///
/// Each variant maps by name to one upstream `wgpu_types::Features` constant
/// (see the module documentation for the table). Variants are used as the
/// payload of `MissingFeatures` errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueryFeature {
    /// Upstream `Features::TIMESTAMP_QUERY`.
    TimestampQuery,
    /// Upstream `Features::PIPELINE_STATISTICS_QUERY`.
    PipelineStatisticsQuery,
    /// Upstream `Features::TIMESTAMP_QUERY_INSIDE_ENCODERS`.
    TimestampQueryInsideEncoders,
    /// Upstream `Features::TIMESTAMP_QUERY_INSIDE_PASSES` (carried for mapping
    /// completeness; no validator in this batch reads it).
    TimestampQueryInsidePasses,
}

/// Port-local toggles for the query-related upstream [`Features`] gates.
///
/// Every field maps by name to one upstream `wgpu_types::Features` constant
/// (see the module documentation for the table); this struct's layout is
/// unrelated to upstream's bit positions. All fields default to `false`, the
/// equivalent of the four bits being absent from upstream `Features::empty()`.
/// Use [`QueryFeatureToggles::all`] to enable every query feature.
///
/// [`Features`]: crate::flags::Features
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct QueryFeatureToggles {
    /// Upstream `Features::TIMESTAMP_QUERY`.
    pub timestamp_query: bool,
    /// Upstream `Features::PIPELINE_STATISTICS_QUERY`.
    pub pipeline_statistics_query: bool,
    /// Upstream `Features::TIMESTAMP_QUERY_INSIDE_ENCODERS`.
    pub timestamp_query_inside_encoders: bool,
    /// Upstream `Features::TIMESTAMP_QUERY_INSIDE_PASSES`. Not consulted by
    /// any validator in this batch; see the module documentation.
    pub timestamp_query_inside_passes: bool,
}

impl QueryFeatureToggles {
    /// No query feature enabled (upstream `Features::empty()` for these bits).
    pub const NONE: Self = Self {
        timestamp_query: false,
        pipeline_statistics_query: false,
        timestamp_query_inside_encoders: false,
        timestamp_query_inside_passes: false,
    };

    /// All four query features enabled.
    pub const ALL: Self = Self {
        timestamp_query: true,
        pipeline_statistics_query: true,
        timestamp_query_inside_encoders: true,
        timestamp_query_inside_passes: true,
    };

    /// No query feature enabled.
    pub fn none() -> Self {
        Self::NONE
    }

    /// All four query features enabled.
    pub fn all() -> Self {
        Self::ALL
    }

    /// Sets `timestamp_query` to `enabled`, returning the result.
    pub fn with_timestamp_query(mut self, enabled: bool) -> Self {
        self.timestamp_query = enabled;
        self
    }

    /// Sets `pipeline_statistics_query` to `enabled`, returning the result.
    pub fn with_pipeline_statistics_query(mut self, enabled: bool) -> Self {
        self.pipeline_statistics_query = enabled;
        self
    }

    /// Sets `timestamp_query_inside_encoders` to `enabled`, returning the
    /// result.
    pub fn with_timestamp_query_inside_encoders(mut self, enabled: bool) -> Self {
        self.timestamp_query_inside_encoders = enabled;
        self
    }

    /// Sets `timestamp_query_inside_passes` to `enabled`, returning the
    /// result.
    pub fn with_timestamp_query_inside_passes(mut self, enabled: bool) -> Self {
        self.timestamp_query_inside_passes = enabled;
        self
    }

    /// `true` when the upstream feature behind `feature` is enabled.
    pub fn contains(self, feature: QueryFeature) -> bool {
        match feature {
            QueryFeature::TimestampQuery => self.timestamp_query,
            QueryFeature::PipelineStatisticsQuery => self.pipeline_statistics_query,
            QueryFeature::TimestampQueryInsideEncoders => {
                self.timestamp_query_inside_encoders
            }
            QueryFeature::TimestampQueryInsidePasses => self.timestamp_query_inside_passes,
        }
    }
}

/// An error from [`validate_query_set_descriptor`].
///
/// Mirrors the validation-relevant subset of upstream
/// `wgpu_core::resource::CreateQuerySetError`. Upstream's `Device(DeviceError)`
/// variant (a `check_is_valid` failure) is omitted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CreateQuerySetError {
    /// A required device feature is not enabled.
    ///
    /// Upstream carries `MissingFeatures(wgt::Features)` with one query
    /// feature bit; the port carries the corresponding [`QueryFeature`]
    /// because its [`Features`] cannot represent those bits.
    MissingFeatures(QueryFeature),
    /// `count == 0`.
    ZeroCount,
    /// `count > QUERY_SET_MAX_QUERIES`.
    TooManyQueries {
        /// The requested query count.
        count: u32,
        /// [`QUERY_SET_MAX_QUERIES`] (4096).
        maximum: u32,
    },
}

/// Validate a query-set descriptor.
///
/// Ports the validation part of `Device::create_query_set_inner` in upstream
/// `wgpu-core/src/device/resource.rs` (~5645-5690), in the same order:
/// feature gate by query type, then zero count, then the maximum count. On
/// success returns the derived [`QuerySetInfo`]. See the module documentation
/// for the numbered order and for the omitted device/HAL work.
pub fn validate_query_set_descriptor(
    desc: &QuerySetDescriptor,
    toggles: QueryFeatureToggles,
) -> Result<QuerySetInfo, CreateQuerySetError> {
    // 1. `device.check_is_valid()` is omitted.

    // 2. Feature gates, before the count checks.
    let required_feature = match desc.ty {
        QueryType::Occlusion => None,
        QueryType::Timestamp => Some(QueryFeature::TimestampQuery),
        QueryType::PipelineStatistics(_) => Some(QueryFeature::PipelineStatisticsQuery),
    };
    match required_feature {
        Some(feature) => {
            if !toggles.contains(feature) {
                return Err(CreateQuerySetError::MissingFeatures(feature));
            }
        }
        None => {}
    }

    // 3. Query sets cannot be empty.
    if desc.count == 0 {
        return Err(CreateQuerySetError::ZeroCount);
    }

    // 4. Query sets cannot exceed the slot limit.
    if desc.count > QUERY_SET_MAX_QUERIES {
        return Err(CreateQuerySetError::TooManyQueries {
            count: desc.count,
            maximum: QUERY_SET_MAX_QUERIES,
        });
    }

    // 5. HAL query-set creation is omitted.
    Ok(QuerySetInfo::new(desc.ty, desc.count))
}

/// An error from [`validate_query_use`].
///
/// Mirrors the validation-relevant variants and payloads of upstream
/// `wgpu_core::command::query::QueryUseError`. Upstream's `Device` and
/// `DestroyedResource` variants are omitted. `AlreadyStarted`,
/// `AlreadyStopped` and `MissingEnd` are part of upstream's error type but are
/// not produced by the pure validators in this module (see the module
/// documentation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueryUseError {
    /// The query index is not a slot of the query set.
    OutOfBounds {
        /// The requested query index.
        query_index: u32,
        /// The query set's `count`.
        query_set_size: u32,
    },
    /// The index was already marked used in the current pass's tracker.
    UsedTwiceInsideRenderpass {
        /// The repeated query index.
        query_index: u32,
    },
    /// Another occlusion or pipeline-statistics query is already active.
    ///
    /// Payload matches upstream; not produced by this module's validators
    /// (begin-query state machine is outside this slice).
    AlreadyStarted {
        /// The currently active query's index.
        active_query_index: u32,
        /// The index that tried to start.
        new_query_index: u32,
    },
    /// A query was ended while none was active.
    ///
    /// Matches upstream; not produced by this module's validators.
    AlreadyStopped,
    /// The query type requested does not match the set's simplified type.
    IncompatibleType {
        /// The query set's simplified type.
        set_type: SimplifiedQueryType,
        /// The query type the command tried to use.
        query_type: SimplifiedQueryType,
    },
    /// An active query was not ended before the encoder finished.
    ///
    /// Matches upstream; not produced by this module's validators.
    MissingEnd {
        /// The active query's simplified type.
        query_type: SimplifiedQueryType,
    },
}

/// Per-query-set usage tracking for one pass, replacing the state half of
/// upstream `QueryResetMap`.
///
/// Upstream's `QueryResetMap` maps a query-set tracker index to a `Vec<bool>`
/// of used slots plus the query set handle, and later turns the flags into
/// `reset_queries` HAL runs. The pure port keeps only the `Vec<bool>` for one
/// set: construct one tracker per query set per pass with
/// [`QueryUseTracker::new`] using the set's `count`, pass it to
/// [`validate_query_use`], and drop or [`QueryUseTracker::reset`] it when the
/// pass ends. No GPU reset is performed here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryUseTracker {
    used: Vec<bool>,
}

impl QueryUseTracker {
    /// Create a tracker with one slot for each query in a set of
    /// `query_set_size` queries, all unused.
    pub fn new(query_set_size: u32) -> Self {
        let mut used = Vec::new();
        let mut index = 0u32;
        while index < query_set_size {
            used.push(false);
            index += 1;
        }
        Self { used }
    }

    /// Number of tracked slots (the query set's `count`).
    pub fn len(&self) -> u32 {
        self.used.len() as u32
    }

    /// `true` when the tracker has no slots.
    pub fn is_empty(&self) -> bool {
        self.used.is_empty()
    }

    /// `true` when `query_index` has been marked used.
    ///
    /// Out-of-range indices are reported as unused; they are never marked.
    pub fn is_used(&self, query_index: u32) -> bool {
        let index = query_index as usize;
        index < self.used.len() && self.used[index]
    }

    /// Mark `query_index` used and return whether it was already used.
    ///
    /// This mirrors upstream `QueryResetMap::use_query_set`, which returns
    /// `mem::replace(&mut used[query], true)`: `false` means the slot was
    /// fresh (and is now marked), `true` means it had already been used.
    /// Out-of-range indices are ignored and return `false`; callers should let
    /// [`validate_query_use`] perform its bounds check first (upstream would
    /// index out of bounds there, but its bounds check always precedes the
    /// call). The port never panics on a tracker sized shorter than the set.
    pub fn mark_used(&mut self, query_index: u32) -> bool {
        let index = query_index as usize;
        if index < self.used.len() {
            let was_used = self.used[index];
            self.used[index] = true;
            was_used
        } else {
            false
        }
    }

    /// Clear every used flag (the state operation at the end of a pass).
    pub fn reset(&mut self) {
        let mut index = 0usize;
        while index < self.used.len() {
            self.used[index] = false;
            index += 1;
        }
    }
}

/// Validate that a query set may be used as `query_type` at `query_index`.
///
/// Ports `QuerySet::validate_query` from upstream
/// `wgpu-core/src/command/query.rs` (~259-292) in the same order:
///
/// 1. out-of-bounds index -> [`QueryUseError::OutOfBounds`];
/// 2. if `used_queries` is `Some`, mark the slot and reject an already-used
///    index with [`QueryUseError::UsedTwiceInsideRenderpass`] (the mark stays
///    set even if the following type check fails);
/// 3. mismatched set/query type -> [`QueryUseError::IncompatibleType`].
///
/// Passing `used_queries: None` corresponds to upstream's
/// `reset_state: None`, where repeated use is not tracked.
pub fn validate_query_use(
    query_set: &QuerySetInfo,
    query_type: SimplifiedQueryType,
    query_index: u32,
    used_queries: Option<&mut QueryUseTracker>,
) -> Result<(), QueryUseError> {
    // 1. Bounds first: upstream's later code assumes the index is good.
    if query_index >= query_set.count {
        return Err(QueryUseError::OutOfBounds {
            query_index,
            query_set_size: query_set.count,
        });
    }

    // 2. Deferred reset/usage tracking, before the type check (as upstream).
    if let Some(tracker) = used_queries {
        if tracker.mark_used(query_index) {
            return Err(QueryUseError::UsedTwiceInsideRenderpass { query_index });
        }
    }

    // 3. Compare the set's type-erased kind with the command's query type.
    let set_type = SimplifiedQueryType::from(query_set.ty);
    if set_type != query_type {
        return Err(QueryUseError::IncompatibleType {
            set_type,
            query_type,
        });
    }

    Ok(())
}

/// Error from upstream `TimestampWritesError` (`command/mod.rs` ~1771-1789):
/// the two index-relationship errors of pass timestamp writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TimestampWritesError {
    /// Beginning and end indices are both set to the same slot.
    IndicesEqual {
        /// The shared index.
        idx: u32,
    },
    /// Neither beginning nor end index was specified.
    IndicesMissing,
}

/// Timestamp writes for a render or compute pass.
///
/// Mirrors `wgpu_core::command::PassTimestampWrites<Q>` with the query-set
/// handle replaced by the validated [`QuerySetInfo`]. Both indices are
/// optional; upstream accepts either or both, but not the same non-`None`
/// index twice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PassTimestampWrites {
    /// The query set that receives the timestamps.
    pub query_set: QuerySetInfo,
    /// Index written before the pass begins, if any.
    pub beginning_of_pass_write_index: Option<u32>,
    /// Index written after the pass ends, if any.
    pub end_of_pass_write_index: Option<u32>,
}

/// An error from [`validate_pass_timestamp_writes`].
///
/// Upstream's `validate_pass_timestamp_writes` is generic over a pass error
/// `E` into which `TimestampWritesError`, `QueryUseError` and `MissingFeatures`
/// convert. This port flattens those conversions into one enum, nesting
/// [`TimestampWritesError`] and [`QueryUseError`] where upstream converts
/// those whole error types.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PassTimestampWritesError {
    /// `Features::TIMESTAMP_QUERY` is not enabled.
    MissingFeatures(QueryFeature),
    /// A write index failed `QuerySet::validate_query`.
    QueryUse(QueryUseError),
    /// Beginning/end index relationship error.
    TimestampWrites(TimestampWritesError),
}

/// Validate a pass's timestamp writes.
///
/// Ports `CommandEncoder::validate_pass_timestamp_writes` from upstream
/// `wgpu-core/src/command/mod.rs` (~971-1025) in exact upstream order:
///
/// 1. require `Features::TIMESTAMP_QUERY` ->
///    [`PassTimestampWritesError::MissingFeatures`];
/// 2. `query_set.check_is_valid()` and `same_device` are omitted;
/// 3. for the beginning index, then the end index, when present:
///    [`validate_query_use`] against [`SimplifiedQueryType::Timestamp`] with
///    no tracker -> bounds, then type mismatch;
/// 4. if both indices are present and equal ->
///    [`TimestampWritesError::IndicesEqual`];
/// 5. if neither index is present -> [`TimestampWritesError::IndicesMissing`].
///
/// Upstream requires only `TIMESTAMP_QUERY` here; it does not consult
/// `TIMESTAMP_QUERY_INSIDE_PASSES` or `TIMESTAMP_QUERY_INSIDE_ENCODERS`.
pub fn validate_pass_timestamp_writes(
    timestamp_writes: &PassTimestampWrites,
    toggles: QueryFeatureToggles,
) -> Result<(), PassTimestampWritesError> {
    // 1. Feature gate, before any query-set or index inspection.
    if !toggles.contains(QueryFeature::TimestampQuery) {
        return Err(PassTimestampWritesError::MissingFeatures(
            QueryFeature::TimestampQuery,
        ));
    }

    // 2. `query_set.check_is_valid()` and `query_set.same_device()` omitted.

    // 3. Check the supplied indices in upstream's `[beginning, end]` order.
    //    Upstream iterates `[beginning_of_pass_write_index,
    //    end_of_pass_write_index].into_iter().flatten()`, so the beginning
    //    index is always checked first.
    let beginning = timestamp_writes.beginning_of_pass_write_index;
    let end = timestamp_writes.end_of_pass_write_index;
    match beginning {
        Some(idx) => {
            match validate_query_use(
                &timestamp_writes.query_set,
                SimplifiedQueryType::Timestamp,
                idx,
                None,
            ) {
                Ok(()) => {}
                Err(error) => return Err(PassTimestampWritesError::QueryUse(error)),
            }
        }
        None => {}
    }
    match end {
        Some(idx) => {
            match validate_query_use(
                &timestamp_writes.query_set,
                SimplifiedQueryType::Timestamp,
                idx,
                None,
            ) {
                Ok(()) => {}
                Err(error) => return Err(PassTimestampWritesError::QueryUse(error)),
            }
        }
        None => {}
    }

    // 4. Both indices present and equal.
    match (beginning, end) {
        (Some(begin), Some(end_index)) => {
            if begin == end_index {
                return Err(PassTimestampWritesError::TimestampWrites(
                    TimestampWritesError::IndicesEqual { idx: begin },
                ));
            }
        }
        _ => {}
    }

    // 5. Neither index present.
    if beginning.is_none() && end.is_none() {
        return Err(PassTimestampWritesError::TimestampWrites(
            TimestampWritesError::IndicesMissing,
        ));
    }

    Ok(())
}

/// An error from [`validate_encoder_timestamp_write`].
///
/// Upstream's `write_timestamp` returns `QueryError`, whose
/// `MissingFeature(QueryFeature)` and `Use(QueryUseError)` conversions are
/// flattened here; device/encoder-state/resource errors are omitted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TimestampWriteError {
    /// `Features::TIMESTAMP_QUERY_INSIDE_ENCODERS` is not enabled.
    MissingFeatures(QueryFeature),
    /// The query index failed `QuerySet::validate_query`.
    QueryUse(QueryUseError),
}

/// Validate the pure checks of `CommandEncoder::write_timestamp`.
///
/// Ports the gate in upstream `wgpu-core/src/command/query.rs` (~496-518):
///
/// 1. require `Features::TIMESTAMP_QUERY_INSIDE_ENCODERS` (not
///    `TIMESTAMP_QUERY`) -> [`TimestampWriteError::MissingFeatures`];
/// 2. ignore `same_device` (host-dependent);
/// 3. [`validate_query_use`] with [`SimplifiedQueryType::Timestamp`] and
///    `used_queries: None`: bounds first, then type.
///
/// This helper is the only reader of
/// [`QueryFeatureToggles::timestamp_query_inside_encoders`]. The actual
/// timestamp write, query-set tracker insertion and `record_query_write`
/// bookkeeping are omitted.
pub fn validate_encoder_timestamp_write(
    query_set: &QuerySetInfo,
    query_index: u32,
    toggles: QueryFeatureToggles,
) -> Result<(), TimestampWriteError> {
    if !toggles.contains(QueryFeature::TimestampQueryInsideEncoders) {
        return Err(TimestampWriteError::MissingFeatures(
            QueryFeature::TimestampQueryInsideEncoders,
        ));
    }

    match validate_query_use(
        query_set,
        SimplifiedQueryType::Timestamp,
        query_index,
        None,
    ) {
        Ok(()) => Ok(()),
        Err(error) => Err(TimestampWriteError::QueryUse(error)),
    }
}

/// An error from [`validate_query_resolve`].
///
/// Mirrors the validation-relevant variants and payloads of upstream
/// `wgpu_core::command::query::ResolveError`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolveError {
    /// The destination buffer lacks `QUERY_RESOLVE` usage.
    ///
    /// Upstream wraps `MissingBufferUsageError { actual, expected, res }`; the
    /// port keeps `actual` and `expected` (`expected` is always
    /// [`BufferUsages::QUERY_RESOLVE`]) and omits the resource identity.
    MissingBufferUsage {
        /// The destination buffer's actual usage flags.
        actual: BufferUsages,
        /// The required usage flag, [`BufferUsages::QUERY_RESOLVE`].
        expected: BufferUsages,
    },
    /// `destination_offset` is not a multiple of
    /// [`QUERY_RESOLVE_BUFFER_ALIGNMENT`] (256).
    BufferOffsetAlignment,
    /// Resolving `start_query..start_query + query_count` would exceed the
    /// query set's `count`.
    QueryOverrun {
        /// The first query index to resolve.
        start_query: u32,
        /// `start_query + query_count`, computed in `u64` so even
        /// `u32::MAX + u32::MAX` is reported exactly.
        end_query: u64,
        /// The query set's `count`.
        query_set_size: u32,
    },
    /// The resolved range would write past the destination buffer's end.
    BufferOverrun {
        /// The first query index to resolve.
        start_query: u32,
        /// `start_query + query_count`; guaranteed to fit `u32` because
        /// [`ResolveError::QueryOverrun`] is checked first.
        end_query: u32,
        /// Bytes per query slot in the destination buffer
        /// (`elements_per_query * QUERY_SIZE`).
        stride: u32,
        /// The destination buffer's total size.
        buffer_size: BufferAddress,
        /// The requested destination offset.
        buffer_start_offset: BufferAddress,
        /// `stride * query_count` bytes the resolve would occupy.
        bytes_used: BufferAddress,
    },
}

/// The derived values of a validated query resolve.
///
/// Upstream computes these locals inside `resolve_query_set` and passes them
/// to the copy, memory-initialization and timestamp-normalization code; the
/// pure port returns them on success. `buffer_end_offset` is
/// `buffer_start_offset + bytes_used` and is guaranteed `<= buffer_size` when
/// the result is `Ok`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QueryResolveInfo {
    /// The first resolved query index (input).
    pub start_query: u32,
    /// `start_query + query_count` (fits `u32`).
    pub end_query: u32,
    /// Bytes per query slot in the destination buffer.
    pub stride: u32,
    /// Total bytes occupied by the resolved queries.
    pub bytes_used: BufferAddress,
    /// The requested destination offset (byte offset into the buffer).
    pub buffer_start_offset: BufferAddress,
    /// One past the last destination byte touched:
    /// `buffer_start_offset + bytes_used`, `<= buffer_size`.
    pub buffer_end_offset: BufferAddress,
}

/// Validate a `resolve_query_set` command's host-independent checks.
///
/// Ports the pure checks of `CommandEncoder::resolve_query_set`'s execution
/// path in upstream `wgpu-core/src/command/query.rs` (~520-582), in upstream
/// order:
///
/// 1. `destination_offset` must be a multiple of
///    [`QUERY_RESOLVE_BUFFER_ALIGNMENT`] ->
///    [`ResolveError::BufferOffsetAlignment`];
/// 2. `same_device`, `check_destroyed` and tracker transitions are omitted;
/// 3. the destination buffer needs [`BufferUsages::QUERY_RESOLVE`] ->
///    [`ResolveError::MissingBufferUsage`];
/// 4. `start_query + query_count` (in `u64`) must not exceed
///    `query_set.count` -> [`ResolveError::QueryOverrun`];
/// 5. `stride = elements_per_query * QUERY_SIZE`;
///    `bytes_used = stride * query_count`;
/// 6. `destination_offset + bytes_used` must be `<= destination.size` ->
///    [`ResolveError::BufferOverrun`].
///
/// See the module documentation for zero-count, pipeline-statistics stride and
/// overflow details. On success returns [`QueryResolveInfo`].
pub fn validate_query_resolve(
    query_set: &QuerySetInfo,
    start_query: u32,
    query_count: u32,
    destination_offset: BufferAddress,
    destination: &BufferInfo,
) -> Result<QueryResolveInfo, ResolveError> {
    // 1. Offset alignment is upstream's very first check, before even usage.
    if !is_multiple_of(destination_offset, QUERY_RESOLVE_BUFFER_ALIGNMENT) {
        return Err(ResolveError::BufferOffsetAlignment);
    }

    // 2. `query_set.same_device`, `dst_buffer.same_device`,
    //    `dst_buffer.check_destroyed` and the tracker's COPY_DST transition
    //    are omitted.

    // 3. Destination buffer usage.
    if !destination.usage.contains(BufferUsages::QUERY_RESOLVE) {
        return Err(ResolveError::MissingBufferUsage {
            actual: destination.usage,
            expected: BufferUsages::QUERY_RESOLVE,
        });
    }

    // 4. Query range overrun. Upstream widens both operands to u64:
    //    `end_query = u64::from(start_query).checked_add(u64::from(query_count))`.
    //    Using saturating_add is exact for every pair of u32 inputs (their sum
    //    is at most 2^33 - 2) and never panics.
    let end_query_u64 = u64::from(start_query).saturating_add(u64::from(query_count));
    if end_query_u64 > u64::from(query_set.count) {
        return Err(ResolveError::QueryOverrun {
            start_query,
            end_query: end_query_u64,
            query_set_size: query_set.count,
        });
    }

    // `end_query_u64 <= query_set.count <= u32::MAX`, so this cast is exact.
    // (Upstream uses `u32::try_from(...).expect(...)`; the preceding check
    // makes the failure branch unreachable.)
    let end_query = end_query_u64 as u32;

    // 5. Stride from the query type, exactly as upstream:
    //    occlusion/timestamp -> 1 element; pipeline statistics -> set bits.
    //    At most 8 bits * 8 bytes = 64, so saturating_mul is exact.
    let elements_per_query = query_set.ty.elements_per_query();
    let stride = elements_per_query.saturating_mul(QUERY_SIZE);
    // Upstream: `let bytes_used = u64::from(stride)
    //     .checked_mul(u64::from(query_count))
    //     .expect("`stride` * `query_count` overflowed `u32`, should be
    //              unreachable");`
    // The product is at most 64 * (2^32 - 1) < 2^38, so saturating_mul is
    // exact for every reachable stride and query_count.
    let bytes_used = u64::from(stride).saturating_mul(u64::from(query_count));

    // 6. Destination buffer range. `checked_add` replaces upstream's
    //    `checked_add(...).filter(|end| *end <= buffer.size).ok_or(...)`:
    //    an addition overflow is a buffer overrun even if `buffer_size` is
    //    `u64::MAX`.
    let buffer_start_offset = destination_offset;
    let buffer_end_offset = match buffer_start_offset.checked_add(bytes_used) {
        Some(end) => end,
        None => {
            return Err(ResolveError::BufferOverrun {
                start_query,
                end_query,
                stride,
                buffer_size: destination.size,
                buffer_start_offset,
                bytes_used,
            });
        }
    };
    if buffer_end_offset > destination.size {
        return Err(ResolveError::BufferOverrun {
            start_query,
            end_query,
            stride,
            buffer_size: destination.size,
            buffer_start_offset,
            bytes_used,
        });
    }

    Ok(QueryResolveInfo {
        start_query,
        end_query,
        stride,
        bytes_used,
        buffer_start_offset,
        buffer_end_offset,
    })
}
