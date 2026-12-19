//! Upstream-derived tests for the pass-level query/timestamp state machine in
//! `src/pass_query.rs`.
//!
//! Expected values are hand-written from the pinned upstream snapshot at
//! commit `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`:
//!
//! * `wgpu-core/src/command/render.rs`:
//!   * `encode_render_pass` query command loop (~2555-2648): `WriteTimestamp`,
//!     `BeginOcclusionQuery`, `EndOcclusionQuery`,
//!     `BeginPipelineStatisticsQuery`, `EndPipelineStatisticsQuery`;
//!   * end-of-pass `MissingEnd` checks (~2656-2672): occlusion first, then
//!     pipeline statistics;
//!   * `CommandEncoder::begin_render_pass_inner` / `fill_arc_desc`
//!     (~2109-2133): pass timestamp writes are validated first, then a
//!     supplied occlusion query set must have query type `Occlusion`
//!     (`QueryUseError::IncompatibleType`);
//!   * `RenderPassInfo::start` (~1723-1742): pass timestamp writes mark their
//!     beginning/end slots in `pending_query_resets`;
//!   * `RenderPass::{write_timestamp, begin_occlusion_query,
//!     end_occlusion_query, begin_pipeline_statistics_query,
//!     end_pipeline_statistics_query}` (~4428-4530) and
//!     `RenderPassErrorInner::MissingOcclusionQuerySet` (~995, ~2577-2582);
//! * `wgpu-core/src/command/compute.rs`:
//!   * `encode_compute_pass` (~622-870), including pass timestamp writes
//!     (~693-745), query execution (~803-845), and the end of the pass
//!     (~854-866, which has no `MissingEnd` check);
//!   * `ComputePass::{write_timestamp, begin_pipeline_statistics_query,
//!     end_pipeline_statistics_query}` (~1391-1460);
//! * `wgpu-core/src/command/pass.rs`: `write_timestamp` (~295-330);
//! * `wgpu-core/src/command/query.rs`: `QueryResetMap` (~65-125),
//!   `QueryUseError` (~180-221), `validate_and_write_timestamp` (~294-317),
//!   `validate_and_begin_occlusion_query` (~319-353), `end_occlusion_query`
//!   (~355-368), `validate_and_begin_pipeline_statistics_query` (~370-411)
//!   and `end_pipeline_statistics_query` (~413-426);
//! * `wgpu-core/src/command/mod.rs`: `validate_pass_timestamp_writes`
//!   (~971-1025) and `TimestampWritesError` (~1771-1789);
//! * `wgpu-types/src/features.rs` (~388-430): the documented
//!   `TIMESTAMP_QUERY_INSIDE_PASSES` -> `TIMESTAMP_QUERY` dependency.
//!
//! The tests assert error payloads directly (all `QueryUseError` fields), the
//! mutation side effects upstream performs before returning an error, the
//! precedence between competing checks, and parity with the existing
//! `query.rs` validators (`validate_query_use`,
//! `validate_pass_timestamp_writes`).
//!
//! Port-local choices pinned here are documented in `src/pass_query.rs`:
//! `QuerySetRef { id, info }` for query-set identity; `PassQueryError` as the
//! flattened error; `new_render`/`new_render_with_timestamp_writes` returning
//! `Result` because they model `begin_render_pass`'s occlusion-set type check
//! (timestamp writes first); both `timestamp_query` and
//! `timestamp_query_inside_passes` required for in-pass timestamp writes
//! (inside-passes checked first); the pinned upstream compute-pass
//! `finish()` quirk (no `MissingEnd`); and the port-local
//! `OcclusionQueryNotSupportedInComputePass` error.

use wgpu_rattle::pass_query::{
    ActiveQuery, PassKind, PassQueryError, PassQueryState, PassQueryTimestampWrites, QuerySetRef,
};
use wgpu_rattle::query::{
    validate_pass_timestamp_writes, validate_query_use, PassTimestampWrites,
    PassTimestampWritesError, PipelineStatisticsTypes, QueryFeature, QueryFeatureToggles,
    QuerySetInfo, QueryType, QueryUseError, QueryUseTracker, SimplifiedQueryType,
    TimestampWritesError,
};

// ===========================================================================
// Helpers
// ===========================================================================

const TS_QUERY: u8 = 1 << 0;
const PS_QUERY: u8 = 1 << 1;
const TS_ENCODERS: u8 = 1 << 2;
const TS_PASSES: u8 = 1 << 3;

fn toggles(mask: u8) -> QueryFeatureToggles {
    QueryFeatureToggles {
        timestamp_query: mask & TS_QUERY != 0,
        pipeline_statistics_query: mask & PS_QUERY != 0,
        timestamp_query_inside_encoders: mask & TS_ENCODERS != 0,
        timestamp_query_inside_passes: mask & TS_PASSES != 0,
    }
}

fn ts_toggles() -> QueryFeatureToggles {
    // The toggles a valid upstream device would need for in-pass timestamp
    // writes: TIMESTAMP_QUERY plus TIMESTAMP_QUERY_INSIDE_PASSES.
    toggles(TS_QUERY | TS_PASSES)
}

fn timestamp_query_only() -> QueryFeatureToggles {
    // Enough for pass timestamp writes (only TIMESTAMP_QUERY is checked).
    toggles(TS_QUERY)
}

fn qset(id: u64, ty: QueryType, count: u32) -> QuerySetRef {
    QuerySetRef::new(id, QuerySetInfo::new(ty, count))
}

fn occlusion_set(id: u64, count: u32) -> QuerySetRef {
    qset(id, QueryType::Occlusion, count)
}

fn ps_set(id: u64, count: u32) -> QuerySetRef {
    qset(
        id,
        QueryType::PipelineStatistics(PipelineStatisticsTypes::all()),
        count,
    )
}

fn ps_set_empty(id: u64, count: u32) -> QuerySetRef {
    qset(
        id,
        QueryType::PipelineStatistics(PipelineStatisticsTypes::empty()),
        count,
    )
}

fn timestamp_set(id: u64, count: u32) -> QuerySetRef {
    qset(id, QueryType::Timestamp, count)
}

fn tw(
    query_set: QuerySetRef,
    beginning_of_pass_write_index: Option<u32>,
    end_of_pass_write_index: Option<u32>,
) -> PassQueryTimestampWrites {
    PassQueryTimestampWrites::new(
        query_set,
        beginning_of_pass_write_index,
        end_of_pass_write_index,
    )
}

fn active(query_set: QuerySetRef, query_index: u32) -> ActiveQuery {
    ActiveQuery {
        query_set,
        query_index,
    }
}

// Expected `PassQueryError` values, written from upstream's error payloads.

fn query_use(error: QueryUseError) -> PassQueryError {
    PassQueryError::QueryUse(error)
}

fn oob(query_index: u32, query_set_size: u32) -> PassQueryError {
    query_use(QueryUseError::OutOfBounds {
        query_index,
        query_set_size,
    })
}

fn used_twice(query_index: u32) -> PassQueryError {
    query_use(QueryUseError::UsedTwiceInsideRenderpass { query_index })
}

fn already_started(active_query_index: u32, new_query_index: u32) -> PassQueryError {
    query_use(QueryUseError::AlreadyStarted {
        active_query_index,
        new_query_index,
    })
}

fn already_stopped() -> PassQueryError {
    query_use(QueryUseError::AlreadyStopped)
}

fn incompatible(set_type: SimplifiedQueryType, query_type: SimplifiedQueryType) -> PassQueryError {
    query_use(QueryUseError::IncompatibleType {
        set_type,
        query_type,
    })
}

fn missing_end(query_type: SimplifiedQueryType) -> PassQueryError {
    query_use(QueryUseError::MissingEnd { query_type })
}

fn missing_feature(feature: QueryFeature) -> PassQueryError {
    PassQueryError::MissingFeatures(feature)
}

/// Build a render-pass query state from a known-valid occlusion query set.
///
/// The constructor performs `begin_render_pass`'s occlusion-set type check;
/// tests that exercise a rejected set call `PassQueryState::new_render`
/// directly.
fn render_state(
    toggles: QueryFeatureToggles,
    occlusion_query_set: Option<QuerySetRef>,
) -> PassQueryState {
    PassQueryState::new_render(toggles, occlusion_query_set)
        .expect("valid render pass query state")
}

/// Map a `query::validate_query_use` result onto the pass state's error shape.
fn expected_query_use(result: &Result<(), QueryUseError>) -> Result<(), PassQueryError> {
    match result {
        Ok(()) => Ok(()),
        Err(error) => Err(PassQueryError::QueryUse(error.clone())),
    }
}

// ===========================================================================
// 1. Valid sequences
// ===========================================================================

#[test]
fn render_occlusion_query_full_lifecycle() {
    let set = occlusion_set(10, 3);
    let mut pass = render_state(QueryFeatureToggles::none(), Some(set));

    assert_eq!(pass.kind(), PassKind::Render);
    assert_eq!(pass.occlusion_query_set(), Some(set));
    assert!(!pass.has_active_query());
    assert!(!pass.is_query_used(&set, 0));
    assert_eq!(pass.used_query_set_count(), 0);

    // begin -> active; end -> inactive; finish -> ok.
    assert_eq!(pass.begin_occlusion_query(0), Ok(()));
    assert_eq!(pass.active_occlusion_query(), Some(active(set, 0)));
    assert_eq!(pass.active_pipeline_statistics_query(), None);
    assert!(pass.has_active_query());
    assert!(pass.is_query_used(&set, 0));
    assert_eq!(pass.used_query_count(&set), 1);
    assert_eq!(pass.used_query_set_count(), 1);

    assert_eq!(pass.end_occlusion_query(), Ok(()));
    assert_eq!(pass.active_occlusion_query(), None);
    assert!(!pass.has_active_query());
    assert_eq!(pass.finish(), Ok(()));

    // The used mark persists after end: the same slot cannot start again in
    // this render pass (QueryResetMap::use_query_set keeps its flags).
    assert_eq!(pass.begin_occlusion_query(0), Err(used_twice(0)));
    assert_eq!(pass.active_occlusion_query(), None);

    // A fresh slot works, and the pass can finish cleanly.
    assert_eq!(pass.begin_occlusion_query(1), Ok(()));
    assert_eq!(pass.active_occlusion_query(), Some(active(set, 1)));
    assert_eq!(pass.end_occlusion_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
    assert_eq!(pass.used_query_count(&set), 2);
    assert!(!pass.is_query_used(&set, 2));
}

#[test]
fn render_pipeline_statistics_full_lifecycle() {
    let set = ps_set(20, 2);
    let mut pass = render_state(QueryFeatureToggles::none(), None);

    assert_eq!(pass.begin_pipeline_statistics_query(&set, 0), Ok(()));
    assert_eq!(pass.active_pipeline_statistics_query(), Some(active(set, 0)));
    assert_eq!(pass.active_occlusion_query(), None);
    assert!(pass.is_query_used(&set, 0));
    assert_eq!(pass.used_query_count(&set), 1);

    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.active_pipeline_statistics_query(), None);
    assert_eq!(pass.finish(), Ok(()));

    // Same slot again in this render pass -> UsedTwiceInsideRenderpass.
    assert_eq!(
        pass.begin_pipeline_statistics_query(&set, 0),
        Err(used_twice(0))
    );
    // A fresh slot is still fine.
    assert_eq!(pass.begin_pipeline_statistics_query(&set, 1), Ok(()));
    assert_eq!(pass.active_pipeline_statistics_query(), Some(active(set, 1)));
    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn render_empty_and_all_pipeline_statistics_bits_are_valid() {
    // `PipelineStatisticsTypes::empty()` is a valid pipeline-statistics set
    // type; only the simplified type (PipelineStatistics) is compared.
    let all_bits = ps_set(1, 3);
    let empty_bits = ps_set_empty(2, 3);
    // A single-bit set as well.
    let one_bit = qset(
        3,
        QueryType::PipelineStatistics(PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS),
        3,
    );

    assert_eq!(all_bits.info.ty.elements_per_query(), 5);
    assert_eq!(empty_bits.info.ty.elements_per_query(), 0);
    assert_eq!(one_bit.info.ty.elements_per_query(), 1);
    assert_eq!(empty_bits.info.stride, 0);

    let sets = [all_bits, empty_bits, one_bit];
    let mut i = 0;
    while i < sets.len() {
        let set = sets[i];
        let mut pass = render_state(QueryFeatureToggles::none(), None);
        assert_eq!(pass.begin_pipeline_statistics_query(&set, 0), Ok(()));
        assert_eq!(pass.active_pipeline_statistics_query(), Some(active(set, 0)));
        assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
        assert_eq!(pass.finish(), Ok(()));
        // The set is still a PipelineStatistics set for type checks.
        assert_eq!(pass.begin_pipeline_statistics_query(&set, 1), Ok(()));
        assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
        i += 1;
    }

    // An empty-bits set is still a PipelineStatistics set: begin_render_pass's
    // occlusion-query-set type check (render.rs ~2116-2130, ported by
    // PassQueryState::new_render) rejects it for an occlusion query set.
    let err = PassQueryState::new_render(QueryFeatureToggles::none(), Some(empty_bits))
        .err()
        .expect("empty-bits pipeline set is not an occlusion set");
    assert_eq!(
        err,
        incompatible(
            SimplifiedQueryType::PipelineStatistics,
            SimplifiedQueryType::Occlusion
        )
    );
}

#[test]
fn render_occlusion_and_pipeline_statistics_active_together() {
    let occ = occlusion_set(1, 2);
    let ps = ps_set(2, 2);
    let mut pass = render_state(QueryFeatureToggles::none(), Some(occ));

    // Upstream render passes have two independent active slots: one occlusion
    // and one pipeline-statistics query may be active at the same time.
    assert_eq!(pass.begin_occlusion_query(0), Ok(()));
    assert_eq!(pass.begin_pipeline_statistics_query(&ps, 0), Ok(()));
    assert_eq!(pass.active_occlusion_query(), Some(active(occ, 0)));
    assert_eq!(pass.active_pipeline_statistics_query(), Some(active(ps, 0)));

    // Ending occlusion leaves pipeline statistics active.
    assert_eq!(pass.end_occlusion_query(), Ok(()));
    assert_eq!(pass.active_occlusion_query(), None);
    assert_eq!(pass.active_pipeline_statistics_query(), Some(active(ps, 0)));
    assert_eq!(pass.finish(), Err(missing_end(SimplifiedQueryType::PipelineStatistics)));

    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));

    // The other end order is independent too.
    let mut pass = render_state(QueryFeatureToggles::none(), Some(occ));
    assert_eq!(pass.begin_occlusion_query(1), Ok(()));
    assert_eq!(pass.begin_pipeline_statistics_query(&ps, 1), Ok(()));
    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.active_occlusion_query(), Some(active(occ, 1)));
    assert_eq!(pass.active_pipeline_statistics_query(), None);
    assert_eq!(pass.end_occlusion_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn compute_pipeline_statistics_full_lifecycle() {
    let set = ps_set(30, 2);
    let mut pass = PassQueryState::new_compute(QueryFeatureToggles::none());

    assert_eq!(pass.kind(), PassKind::Compute);
    assert_eq!(pass.occlusion_query_set(), None);
    assert_eq!(pass.begin_pipeline_statistics_query(&set, 0), Ok(()));
    assert_eq!(pass.active_pipeline_statistics_query(), Some(active(set, 0)));
    assert_eq!(pass.active_occlusion_query(), None);
    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.active_pipeline_statistics_query(), None);
    assert_eq!(pass.finish(), Ok(()));

    // Compute passes pass reset_state: None, so slots are reusable.
    assert_eq!(pass.begin_pipeline_statistics_query(&set, 0), Ok(()));
    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn query_sets_with_equal_info_do_not_share_used_slots() {
    // Two distinct query sets can have the same type and count; identity is
    // carried by the caller-supplied id, like upstream's tracker index.
    let first = ps_set(1, 2);
    let second = ps_set(2, 2);
    let mut pass = render_state(QueryFeatureToggles::none(), None);

    assert_eq!(pass.begin_pipeline_statistics_query(&first, 0), Ok(()));
    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.begin_pipeline_statistics_query(&second, 0), Ok(()));
    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
    assert_eq!(pass.used_query_set_count(), 2);
    assert!(pass.is_query_used(&first, 0));
    assert!(pass.is_query_used(&second, 0));
    assert!(!pass.is_query_used(&first, 1));

    // The same is true for timestamp sets.
    let ts_a = timestamp_set(3, 2);
    let ts_b = timestamp_set(4, 2);
    let mut pass = render_state(ts_toggles(), None);
    assert_eq!(pass.write_timestamp(&ts_a, 0), Ok(()));
    assert_eq!(pass.write_timestamp(&ts_b, 0), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
    assert_eq!(pass.used_query_set_count(), 2);
}

#[test]
fn inconsistent_query_set_ref_tracks_separate_slots() {
    // Documented totalization: the used map is keyed by the full QuerySetRef.
    // Reusing an id with a different QuerySetInfo is a caller contract
    // violation upstream would make impossible; the port tracks the two refs
    // as separate used slots rather than panicking.
    let short = timestamp_set(1, 2);
    let long = timestamp_set(1, 3);
    let mut pass = render_state(ts_toggles(), None);
    assert_eq!(pass.write_timestamp(&short, 0), Ok(()));
    assert_eq!(pass.write_timestamp(&long, 0), Ok(()));
    assert_eq!(pass.used_query_set_count(), 2);
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn render_used_mark_happens_on_begin_not_on_end() {
    let set = occlusion_set(5, 3);
    let mut pass = render_state(QueryFeatureToggles::none(), Some(set));

    assert_eq!(pass.begin_occlusion_query(2), Ok(()));
    assert!(pass.is_query_used(&set, 2));
    assert_eq!(pass.used_query_count(&set), 1);
    assert_eq!(pass.end_occlusion_query(), Ok(()));
    // Ending does not clear the mark.
    assert!(pass.is_query_used(&set, 2));
    assert_eq!(pass.begin_occlusion_query(2), Err(used_twice(2)));
    assert_eq!(pass.finish(), Ok(()));
}

// ===========================================================================
// 2. Occlusion query errors and precedence
// ===========================================================================

#[test]
fn begin_occlusion_requires_occlusion_query_set() {
    let mut pass = render_state(QueryFeatureToggles::none(), None);
    // Upstream render.rs: occlusion_query_set.clone().ok_or(MissingOcclusionQuerySet).
    assert_eq!(
        pass.begin_occlusion_query(0),
        Err(PassQueryError::MissingOcclusionQuerySet)
    );
    // Even an out-of-bounds index never reaches query validation.
    assert_eq!(
        pass.begin_occlusion_query(99),
        Err(PassQueryError::MissingOcclusionQuerySet)
    );
    assert_eq!(pass.active_occlusion_query(), None);
    assert_eq!(pass.used_query_set_count(), 0);
    // Ending with no active query is still AlreadyStopped.
    assert_eq!(pass.end_occlusion_query(), Err(already_stopped()));
}

#[test]
fn begin_occlusion_out_of_bounds_precedes_type_and_active() {
    let set = occlusion_set(1, 3);
    let mut pass = render_state(QueryFeatureToggles::none(), Some(set));
    assert_eq!(pass.begin_occlusion_query(0), Ok(()));

    // Out of bounds wins over AlreadyStarted and leaves the active query alone.
    assert_eq!(pass.begin_occlusion_query(3), Err(oob(3, 3)));
    assert_eq!(pass.begin_occlusion_query(u32::MAX), Err(oob(u32::MAX, 3)));
    assert_eq!(pass.active_occlusion_query(), Some(active(set, 0)));
    assert_eq!(pass.used_query_count(&set), 1);
    assert!(!pass.is_query_used(&set, 3));

    // begin_render_pass rejects a non-occlusion occlusion query set at pass
    // creation (render.rs ~2116-2130), before any begin_occlusion_query can
    // run. begin_occlusion_query itself still calls validate_query(Occlusion,
    // ...), but for a valid state that type branch is unreachable.
    let wrong = timestamp_set(2, 2);
    assert_eq!(
        PassQueryState::new_render(QueryFeatureToggles::none(), Some(wrong)).err(),
        Some(incompatible(
            SimplifiedQueryType::Timestamp,
            SimplifiedQueryType::Occlusion
        ))
    );

    // A zero-count query set rejects every index (upstream forbids creating
    // one, but QuerySetInfo::new is unvalidated).
    let empty = occlusion_set(3, 0);
    let mut pass = render_state(QueryFeatureToggles::none(), Some(empty));
    assert_eq!(pass.begin_occlusion_query(0), Err(oob(0, 0)));
    assert_eq!(pass.begin_occlusion_query(u32::MAX), Err(oob(u32::MAX, 0)));
    assert_eq!(pass.used_query_set_count(), 0);
}

#[test]
fn occlusion_query_set_type_is_validated_at_pass_creation() {
    // render.rs ~2116-2130: begin_render_pass requires an occlusion query
    // set's query type to be Occlusion, otherwise QueryUseError::IncompatibleType
    // with query_type Occlusion is returned before the pass exists.
    let ts = timestamp_set(9, 2);
    assert_eq!(
        PassQueryState::new_render(QueryFeatureToggles::none(), Some(ts)).err(),
        Some(incompatible(
            SimplifiedQueryType::Timestamp,
            SimplifiedQueryType::Occlusion
        ))
    );
    let ps_all = ps_set(10, 2);
    assert_eq!(
        PassQueryState::new_render(QueryFeatureToggles::none(), Some(ps_all)).err(),
        Some(incompatible(
            SimplifiedQueryType::PipelineStatistics,
            SimplifiedQueryType::Occlusion
        ))
    );
    let ps_empty = ps_set_empty(11, 2);
    assert_eq!(
        PassQueryState::new_render(QueryFeatureToggles::none(), Some(ps_empty)).err(),
        Some(incompatible(
            SimplifiedQueryType::PipelineStatistics,
            SimplifiedQueryType::Occlusion
        ))
    );

    // No occlusion set, a normal occlusion set, and a zero-count occlusion
    // set (QuerySetInfo::new is unvalidated) are all accepted by the type
    // check; count 0 is then rejected per-index as OutOfBounds.
    assert!(PassQueryState::new_render(QueryFeatureToggles::none(), None).is_ok());
    assert!(PassQueryState::new_render(
        QueryFeatureToggles::none(),
        Some(occlusion_set(12, 3))
    )
    .is_ok());
    assert!(PassQueryState::new_render(
        QueryFeatureToggles::none(),
        Some(occlusion_set(13, 0))
    )
    .is_ok());

    // fill_arc_desc validates pass timestamp writes before the occlusion
    // query-set type (render.rs ~2109-2133). With both invalid, the
    // timestamp-write error wins.
    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        Some(ts), // wrong type for an occlusion query set
        Some(tw(ts, Some(0), Some(0))), // equal indices -> TimestampWrites error
    )
    .err()
    .expect("both invalid");
    assert_eq!(
        err,
        PassQueryError::TimestampWrites(TimestampWritesError::IndicesEqual { idx: 0 })
    );
    // With valid timestamp writes (or none), the occlusion-set error is
    // reported.
    let ts_writes = timestamp_set(20, 3);
    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        Some(ts_writes),
        Some(tw(ts_writes, Some(0), Some(1))),
    )
    .err()
    .expect("wrong occlusion set");
    assert_eq!(
        err,
        incompatible(SimplifiedQueryType::Timestamp, SimplifiedQueryType::Occlusion)
    );
    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        Some(ts_writes),
        None,
    )
    .err()
    .expect("wrong occlusion set");
    assert_eq!(
        err,
        incompatible(SimplifiedQueryType::Timestamp, SimplifiedQueryType::Occlusion)
    );

    // A non-timestamp set is also rejected when it would carry timestamp
    // writes (timestamp-write type error wins over the occlusion type error).
    let occ = occlusion_set(21, 3);
    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        Some(occ),
        Some(tw(occ, Some(0), Some(1))),
    )
    .err()
    .expect("timestamp writes require a timestamp set");
    assert_eq!(
        err,
        incompatible(SimplifiedQueryType::Occlusion, SimplifiedQueryType::Timestamp)
    );
}

#[test]
fn begin_occlusion_already_started_takes_previous_active_query() {
    let set = occlusion_set(1, 3);
    let mut pass = render_state(QueryFeatureToggles::none(), Some(set));

    assert_eq!(pass.begin_occlusion_query(0), Ok(()));
    assert_eq!(pass.begin_occlusion_query(1), Err(already_started(0, 1)));

    // Upstream: `if let Some((_old, old_idx)) = active_query.take() { return
    // Err(AlreadyStarted { ... }) }` -- the old active query has been taken.
    assert_eq!(pass.active_occlusion_query(), None);
    // Both slots were marked: 0 by the first begin, 1 by the failed second
    // begin's validate_query before the AlreadyStarted check.
    assert!(pass.is_query_used(&set, 0));
    assert!(pass.is_query_used(&set, 1));
    assert_eq!(pass.used_query_count(&set), 2);
    assert_eq!(pass.end_occlusion_query(), Err(already_stopped()));

    // The failed begin's slot stays used as well.
    assert_eq!(pass.begin_occlusion_query(0), Err(used_twice(0)));
    assert_eq!(pass.begin_occlusion_query(1), Err(used_twice(1)));

    // A fresh slot works and can be ended.
    assert_eq!(pass.begin_occlusion_query(2), Ok(()));
    assert_eq!(pass.active_occlusion_query(), Some(active(set, 2)));
    assert_eq!(pass.end_occlusion_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn begin_occlusion_same_index_while_active_is_used_twice() {
    let set = occlusion_set(1, 2);
    let mut pass = render_state(QueryFeatureToggles::none(), Some(set));

    assert_eq!(pass.begin_occlusion_query(0), Ok(()));
    // validate_query runs before the active-query check, so re-beginning the
    // same (already marked) index is UsedTwice, not AlreadyStarted.
    assert_eq!(pass.begin_occlusion_query(0), Err(used_twice(0)));
    // The active query is not taken by that error.
    assert_eq!(pass.active_occlusion_query(), Some(active(set, 0)));
    assert_eq!(pass.end_occlusion_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn begin_occlusion_other_errors_leave_active_query_untouched() {
    let set = occlusion_set(1, 2);
    let mut pass = render_state(QueryFeatureToggles::none(), Some(set));
    assert_eq!(pass.begin_occlusion_query(0), Ok(()));

    // OutOfBounds leaves the active query alone.
    assert_eq!(pass.begin_occlusion_query(5), Err(oob(5, 2)));
    assert_eq!(pass.active_occlusion_query(), Some(active(set, 0)));

    // UsedTwice leaves it alone too (same slot, different active query).
    assert_eq!(pass.begin_occlusion_query(0), Err(used_twice(0)));
    assert_eq!(pass.active_occlusion_query(), Some(active(set, 0)));

    assert_eq!(pass.end_occlusion_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn render_uses_one_used_map_across_occlusion_and_pipeline_statistics() {
    // Upstream stores the used flags in one QueryResetMap per render pass,
    // keyed by query set; a set configured as the occlusion set is still the
    // same set when passed to begin_pipeline_statistics_query.
    let set = occlusion_set(7, 3);
    let mut pass = render_state(QueryFeatureToggles::none(), Some(set));

    assert_eq!(pass.begin_occlusion_query(0), Ok(()));
    assert_eq!(
        pass.begin_pipeline_statistics_query(&set, 0),
        Err(used_twice(0))
    );
    assert_eq!(
        pass.begin_pipeline_statistics_query(&set, 1),
        Err(incompatible(
            SimplifiedQueryType::Occlusion,
            SimplifiedQueryType::PipelineStatistics
        ))
    );
    // The failed type check marked slot 1, and the active occlusion query is
    // untouched.
    assert!(pass.is_query_used(&set, 1));
    assert_eq!(pass.active_occlusion_query(), Some(active(set, 0)));
    assert_eq!(pass.active_pipeline_statistics_query(), None);

    assert_eq!(pass.end_occlusion_query(), Ok(()));
    assert_eq!(
        pass.begin_pipeline_statistics_query(&set, 1),
        Err(used_twice(1))
    );
    assert_eq!(pass.finish(), Ok(()));
}

// ===========================================================================
// 3. Pipeline-statistics query errors and precedence
// ===========================================================================

#[test]
fn begin_pipeline_statistics_out_of_bounds_precedes_type_and_active() {
    let set = ps_set(1, 2);
    let mut pass = render_state(QueryFeatureToggles::none(), None);
    assert_eq!(pass.begin_pipeline_statistics_query(&set, 0), Ok(()));

    // OutOfBounds wins over AlreadyStarted; active query stays.
    assert_eq!(
        pass.begin_pipeline_statistics_query(&set, 2),
        Err(oob(2, 2))
    );
    assert_eq!(pass.begin_pipeline_statistics_query(&set, u32::MAX), Err(oob(u32::MAX, 2)));
    assert_eq!(pass.active_pipeline_statistics_query(), Some(active(set, 0)));
    assert!(!pass.is_query_used(&set, 2));

    // OutOfBounds wins over IncompatibleType.
    let ts = timestamp_set(2, 2);
    let mut pass = render_state(QueryFeatureToggles::none(), None);
    assert_eq!(
        pass.begin_pipeline_statistics_query(&ts, 2),
        Err(oob(2, 2))
    );
    assert_eq!(pass.used_query_set_count(), 0);
    assert_eq!(
        pass.begin_pipeline_statistics_query(&ts, 0),
        Err(incompatible(
            SimplifiedQueryType::Timestamp,
            SimplifiedQueryType::PipelineStatistics
        ))
    );
    // Compute passes perform the same bounds-first check without a tracker.
    let mut pass = PassQueryState::new_compute(QueryFeatureToggles::none());
    assert_eq!(
        pass.begin_pipeline_statistics_query(&ts, 2),
        Err(oob(2, 2))
    );
    assert_eq!(
        pass.begin_pipeline_statistics_query(&ts, 0),
        Err(incompatible(
            SimplifiedQueryType::Timestamp,
            SimplifiedQueryType::PipelineStatistics
        ))
    );
    assert_eq!(pass.used_query_set_count(), 0);
}

#[test]
fn begin_pipeline_statistics_type_mismatch_marks_slot_in_render_only() {
    for wrong in [timestamp_set(3, 2), occlusion_set(4, 2)] {
        let expected_set_type = wrong.info.ty.simplified();
        let mut pass = render_state(QueryFeatureToggles::none(), None);
        assert_eq!(
            pass.begin_pipeline_statistics_query(&wrong, 0),
            Err(incompatible(
                expected_set_type,
                SimplifiedQueryType::PipelineStatistics
            ))
        );
        // Render: the mark is kept even though the type check failed.
        assert!(pass.is_query_used(&wrong, 0));
        assert_eq!(pass.used_query_set_count(), 1);
        assert_eq!(
            pass.begin_pipeline_statistics_query(&wrong, 0),
            Err(used_twice(0))
        );
        assert_eq!(pass.active_pipeline_statistics_query(), None);

        // Compute: no tracker, so the type error repeats forever.
        let mut pass = PassQueryState::new_compute(QueryFeatureToggles::none());
        assert_eq!(
            pass.begin_pipeline_statistics_query(&wrong, 0),
            Err(incompatible(
                expected_set_type,
                SimplifiedQueryType::PipelineStatistics
            ))
        );
        assert_eq!(
            pass.begin_pipeline_statistics_query(&wrong, 0),
            Err(incompatible(
                expected_set_type,
                SimplifiedQueryType::PipelineStatistics
            ))
        );
        assert!(!pass.is_query_used(&wrong, 0));
        assert_eq!(pass.used_query_set_count(), 0);
    }
}

#[test]
fn begin_pipeline_statistics_already_started_in_render() {
    let set = ps_set(1, 3);
    let mut pass = render_state(QueryFeatureToggles::none(), None);

    assert_eq!(pass.begin_pipeline_statistics_query(&set, 0), Ok(()));
    assert_eq!(
        pass.begin_pipeline_statistics_query(&set, 1),
        Err(already_started(0, 1))
    );
    // Upstream takes the old active query before returning AlreadyStarted.
    assert_eq!(pass.active_pipeline_statistics_query(), None);
    assert!(pass.is_query_used(&set, 0));
    assert!(pass.is_query_used(&set, 1));
    assert_eq!(pass.end_pipeline_statistics_query(), Err(already_stopped()));

    assert_eq!(
        pass.begin_pipeline_statistics_query(&set, 1),
        Err(used_twice(1))
    );
    assert_eq!(
        pass.begin_pipeline_statistics_query(&set, 0),
        Err(used_twice(0))
    );
    assert_eq!(pass.begin_pipeline_statistics_query(&set, 2), Ok(()));
    assert_eq!(pass.active_pipeline_statistics_query(), Some(active(set, 2)));
    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn begin_pipeline_statistics_same_index_while_active_is_used_twice() {
    let set = ps_set(1, 2);
    let mut pass = render_state(QueryFeatureToggles::none(), None);

    assert_eq!(pass.begin_pipeline_statistics_query(&set, 0), Ok(()));
    assert_eq!(
        pass.begin_pipeline_statistics_query(&set, 0),
        Err(used_twice(0))
    );
    // The active query is untouched by UsedTwice.
    assert_eq!(pass.active_pipeline_statistics_query(), Some(active(set, 0)));
    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn begin_pipeline_statistics_already_started_in_compute_does_not_track_used() {
    let set = ps_set(1, 3);
    let mut pass = PassQueryState::new_compute(QueryFeatureToggles::none());

    assert_eq!(pass.begin_pipeline_statistics_query(&set, 0), Ok(()));
    assert_eq!(
        pass.begin_pipeline_statistics_query(&set, 1),
        Err(already_started(0, 1))
    );
    // Same active-slot take as render, but no used marks were made.
    assert_eq!(pass.active_pipeline_statistics_query(), None);
    assert!(!pass.is_query_used(&set, 0));
    assert!(!pass.is_query_used(&set, 1));
    assert_eq!(pass.used_query_set_count(), 0);
    assert_eq!(pass.end_pipeline_statistics_query(), Err(already_stopped()));

    // No tracker on compute passes: the same index is reusable immediately.
    assert_eq!(pass.begin_pipeline_statistics_query(&set, 0), Ok(()));
    assert_eq!(pass.begin_pipeline_statistics_query(&set, 1), Err(already_started(0, 1)));
    assert_eq!(pass.end_pipeline_statistics_query(), Err(already_stopped()));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn end_occlusion_query_reports_already_stopped() {
    let set = occlusion_set(1, 1);
    let mut pass = render_state(QueryFeatureToggles::none(), Some(set));

    assert_eq!(pass.end_occlusion_query(), Err(already_stopped()));
    assert_eq!(pass.end_occlusion_query(), Err(already_stopped()));
    assert_eq!(pass.finish(), Ok(()));

    // Ending occlusion while a pipeline-statistics query is active reports
    // AlreadyStopped and leaves the pipeline-statistics query active.
    let ps = ps_set(2, 1);
    assert_eq!(pass.begin_pipeline_statistics_query(&ps, 0), Ok(()));
    assert_eq!(pass.end_occlusion_query(), Err(already_stopped()));
    assert_eq!(pass.active_occlusion_query(), None);
    assert_eq!(pass.active_pipeline_statistics_query(), Some(active(ps, 0)));
    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn end_pipeline_statistics_query_reports_already_stopped() {
    let mut pass = render_state(QueryFeatureToggles::none(), None);
    assert_eq!(pass.end_pipeline_statistics_query(), Err(already_stopped()));

    // Ending pipeline statistics while an occlusion query is active reports
    // AlreadyStopped and leaves the occlusion query active.
    let occ = occlusion_set(1, 1);
    let mut pass = render_state(QueryFeatureToggles::none(), Some(occ));
    assert_eq!(pass.begin_occlusion_query(0), Ok(()));
    assert_eq!(pass.end_pipeline_statistics_query(), Err(already_stopped()));
    assert_eq!(pass.active_occlusion_query(), Some(active(occ, 0)));
    assert_eq!(pass.active_pipeline_statistics_query(), None);
    assert_eq!(pass.end_occlusion_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));

    // Compute passes use the same end helper on their single active slot.
    let mut pass = PassQueryState::new_compute(QueryFeatureToggles::none());
    assert_eq!(pass.end_pipeline_statistics_query(), Err(already_stopped()));
    assert_eq!(pass.finish(), Ok(()));
}

// ===========================================================================
// 4. Finishing a pass / MissingEnd
// ===========================================================================

#[test]
fn finish_reports_missing_end_occlusion_before_pipeline_statistics() {
    let occ = occlusion_set(1, 1);
    let ps = ps_set(2, 1);
    let mut pass = render_state(QueryFeatureToggles::none(), Some(occ));

    assert_eq!(pass.finish(), Ok(()));

    assert_eq!(pass.begin_occlusion_query(0), Ok(()));
    assert_eq!(
        pass.finish(),
        Err(missing_end(SimplifiedQueryType::Occlusion))
    );
    // finish does not clear the active query: it is still reported.
    assert_eq!(pass.active_occlusion_query(), Some(active(occ, 0)));
    assert_eq!(
        pass.finish(),
        Err(missing_end(SimplifiedQueryType::Occlusion))
    );

    // With both active, occlusion wins (render.rs checks it first).
    assert_eq!(pass.begin_pipeline_statistics_query(&ps, 0), Ok(()));
    assert_eq!(
        pass.finish(),
        Err(missing_end(SimplifiedQueryType::Occlusion))
    );
    assert_eq!(pass.active_pipeline_statistics_query(), Some(active(ps, 0)));

    // Ending occlusion exposes the pipeline-statistics MissingEnd.
    assert_eq!(pass.end_occlusion_query(), Ok(()));
    assert_eq!(
        pass.finish(),
        Err(missing_end(SimplifiedQueryType::PipelineStatistics))
    );
    assert_eq!(pass.active_pipeline_statistics_query(), Some(active(ps, 0)));

    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn finish_reports_missing_end_for_pipeline_statistics_alone() {
    let ps = ps_set(1, 1);
    let mut pass = render_state(QueryFeatureToggles::none(), None);
    assert_eq!(pass.begin_pipeline_statistics_query(&ps, 0), Ok(()));
    assert_eq!(
        pass.finish(),
        Err(missing_end(SimplifiedQueryType::PipelineStatistics))
    );
    assert_eq!(pass.active_pipeline_statistics_query(), Some(active(ps, 0)));
    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn finish_compute_pass_has_no_missing_end_check_upstream_quirk() {
    // Pinned upstream compute.rs (~854-866) has no active_query/MissingEnd
    // check after the command loop: only DebugGroupError::MissingPop is
    // checked before end_compute_pass(). The port preserves that behaviour.
    let set = ps_set(1, 1);
    let mut pass = PassQueryState::new_compute(QueryFeatureToggles::none());
    assert_eq!(pass.begin_pipeline_statistics_query(&set, 0), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
    // The dangling query is still visible through the state accessor.
    assert_eq!(pass.active_pipeline_statistics_query(), Some(active(set, 0)));
    assert!(pass.has_active_query());
    // Ending it afterwards succeeds and the pass then finishes cleanly.
    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn finish_does_not_touch_non_query_state_or_end_queries() {
    let occ = occlusion_set(1, 1);
    let mut pass = render_state(QueryFeatureToggles::none(), Some(occ));
    assert_eq!(pass.begin_occlusion_query(0), Ok(()));
    assert_eq!(
        pass.finish(),
        Err(missing_end(SimplifiedQueryType::Occlusion))
    );
    // The query is still active and can be ended normally after finish failed.
    assert_eq!(pass.end_occlusion_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
    assert!(pass.is_query_used(&occ, 0));
}

// ===========================================================================
// 5. Occlusion commands on compute passes (port-local error)
// ===========================================================================

#[test]
fn occlusion_query_methods_are_rejected_on_compute_pass() {
    let mut pass = PassQueryState::new_compute(QueryFeatureToggles::all());
    assert_eq!(
        pass.begin_occlusion_query(0),
        Err(PassQueryError::OcclusionQueryNotSupportedInComputePass)
    );
    assert_eq!(
        pass.end_occlusion_query(),
        Err(PassQueryError::OcclusionQueryNotSupportedInComputePass)
    );
    // No state was touched.
    assert_eq!(pass.active_occlusion_query(), None);
    assert_eq!(pass.active_pipeline_statistics_query(), None);
    assert_eq!(pass.used_query_set_count(), 0);
    assert_eq!(pass.finish(), Ok(()));

    // The unsupported error precedes any index consideration.
    assert_eq!(
        pass.begin_occlusion_query(u32::MAX),
        Err(PassQueryError::OcclusionQueryNotSupportedInComputePass)
    );

    // A compute pass can still run pipeline statistics queries normally.
    let set = ps_set(1, 1);
    assert_eq!(pass.begin_pipeline_statistics_query(&set, 0), Ok(()));
    assert_eq!(
        pass.begin_occlusion_query(0),
        Err(PassQueryError::OcclusionQueryNotSupportedInComputePass)
    );
    assert_eq!(pass.active_pipeline_statistics_query(), Some(active(set, 0)));
    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
}

// ===========================================================================
// 6. In-pass timestamp writes
// ===========================================================================

#[test]
fn in_pass_timestamp_write_valid_in_render() {
    let set = timestamp_set(1, 2);
    // INSIDE_ENCODERS is irrelevant for in-pass writes; only
    // TIMESTAMP_QUERY + TIMESTAMP_QUERY_INSIDE_PASSES matter.
    let mut pass = render_state(ts_toggles(), None);

    assert_eq!(pass.write_timestamp(&set, 0), Ok(()));
    assert_eq!(pass.write_timestamp(&set, 1), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
    assert_eq!(pass.used_query_set_count(), 1);
    assert_eq!(pass.used_query_count(&set), 2);
    assert!(pass.is_query_used(&set, 0));
    assert!(pass.is_query_used(&set, 1));
    assert_eq!(pass.active_occlusion_query(), None);
    assert_eq!(pass.active_pipeline_statistics_query(), None);

    // Render passes track used timestamp slots like any other query use.
    assert_eq!(pass.write_timestamp(&set, 0), Err(used_twice(0)));
    assert_eq!(pass.write_timestamp(&set, 2), Err(oob(2, 2)));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn in_pass_timestamp_write_valid_in_compute_and_reusable() {
    let set = timestamp_set(8, 2);
    let mut pass = PassQueryState::new_compute(ts_toggles());

    // Compute passes pass reset_state: None -- no used tracking, so repeats
    // are allowed and nothing is marked.
    assert_eq!(pass.write_timestamp(&set, 0), Ok(()));
    assert_eq!(pass.write_timestamp(&set, 0), Ok(()));
    assert_eq!(pass.write_timestamp(&set, 1), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
    assert_eq!(pass.used_query_set_count(), 0);
    assert!(!pass.is_query_used(&set, 0));
    assert_eq!(pass.active_occlusion_query(), None);
    assert_eq!(pass.active_pipeline_statistics_query(), None);

    // Out-of-bounds is still checked.
    assert_eq!(pass.write_timestamp(&set, 2), Err(oob(2, 2)));
    assert_eq!(pass.write_timestamp(&set, u32::MAX), Err(oob(u32::MAX, 2)));
}

#[test]
fn in_pass_timestamp_feature_gates_and_order() {
    let set = timestamp_set(1, 1);

    // Upstream's in-pass call site checks TIMESTAMP_QUERY_INSIDE_PASSES. The
    // port additionally requires TIMESTAMP_QUERY (documented dependency),
    // checking inside-passes first.
    let cases: [(u8, PassQueryError); 4] = [
        (
            0,
            missing_feature(QueryFeature::TimestampQueryInsidePasses),
        ),
        (
            TS_QUERY,
            missing_feature(QueryFeature::TimestampQueryInsidePasses),
        ),
        (
            TS_PASSES,
            missing_feature(QueryFeature::TimestampQuery),
        ),
        (TS_QUERY | TS_PASSES, PassQueryError::MissingOcclusionQuerySet), // sentinel: success case handled below
    ];
    let mut i = 0;
    while i < 3 {
        let (mask, expected) = &cases[i];
        let mut pass = render_state(toggles(*mask), None);
        assert_eq!(pass.write_timestamp(&set, 0), Err(expected.clone()));
        assert_eq!(pass.used_query_set_count(), 0);
        // Gate runs before the index/type checks.
        assert_eq!(pass.write_timestamp(&set, 99), Err(expected.clone()));
        let wrong = occlusion_set(2, 1);
        assert_eq!(pass.write_timestamp(&wrong, 0), Err(expected.clone()));
        let mut pass = PassQueryState::new_compute(toggles(*mask));
        assert_eq!(pass.write_timestamp(&set, 0), Err(expected.clone()));
        i += 1;
    }

    // Both toggles -> the write proceeds.
    let mut pass = render_state(toggles(TS_QUERY | TS_PASSES), None);
    assert_eq!(pass.write_timestamp(&set, 0), Ok(()));

    // TIMESTAMP_QUERY_INSIDE_ENCODERS neither substitutes for nor blocks the
    // in-pass gate.
    let mut pass = render_state(toggles(TS_PASSES | TS_ENCODERS), None);
    assert_eq!(
        pass.write_timestamp(&set, 0),
        Err(missing_feature(QueryFeature::TimestampQuery))
    );
    let mut pass = render_state(toggles(TS_QUERY | TS_ENCODERS), None);
    assert_eq!(
        pass.write_timestamp(&set, 0),
        Err(missing_feature(QueryFeature::TimestampQueryInsidePasses))
    );
    let mut pass = render_state(ts_toggles(), None);
    assert_eq!(pass.write_timestamp(&set, 0), Ok(()));
}

#[test]
fn in_pass_timestamp_type_mismatch_marks_render_slot() {
    // Timestamp write against an occlusion set.
    let occ = occlusion_set(5, 2);
    let mut pass = render_state(ts_toggles(), None);
    assert_eq!(
        pass.write_timestamp(&occ, 0),
        Err(incompatible(
            SimplifiedQueryType::Occlusion,
            SimplifiedQueryType::Timestamp
        ))
    );
    // The mark is kept despite the type error, and UsedTwice now wins.
    assert!(pass.is_query_used(&occ, 0));
    assert_eq!(pass.write_timestamp(&occ, 0), Err(used_twice(0)));
    assert_eq!(
        pass.write_timestamp(&occ, 1),
        Err(incompatible(
            SimplifiedQueryType::Occlusion,
            SimplifiedQueryType::Timestamp
        ))
    );
    assert_eq!(pass.used_query_count(&occ), 2);
    assert_eq!(pass.finish(), Ok(()));

    // Pipeline-statistics sets, including empty bits, are wrong too.
    for wrong in [ps_set(6, 2), ps_set_empty(7, 2)] {
        let mut pass = render_state(ts_toggles(), None);
        assert_eq!(
            pass.write_timestamp(&wrong, 0),
            Err(incompatible(
                SimplifiedQueryType::PipelineStatistics,
                SimplifiedQueryType::Timestamp
            ))
        );
        assert!(pass.is_query_used(&wrong, 0));
    }

    // Compute: no tracker, so the same type error repeats and marks nothing.
    let mut pass = PassQueryState::new_compute(ts_toggles());
    assert_eq!(
        pass.write_timestamp(&occ, 0),
        Err(incompatible(
            SimplifiedQueryType::Occlusion,
            SimplifiedQueryType::Timestamp
        ))
    );
    assert_eq!(
        pass.write_timestamp(&occ, 0),
        Err(incompatible(
            SimplifiedQueryType::Occlusion,
            SimplifiedQueryType::Timestamp
        ))
    );
    assert_eq!(pass.used_query_set_count(), 0);
}

#[test]
fn in_pass_timestamp_out_of_bounds_precedes_type_and_never_marks() {
    let occ = occlusion_set(9, 2);
    let mut pass = render_state(ts_toggles(), None);
    // Out of bounds beats IncompatibleType and creates no used-map entry.
    assert_eq!(pass.write_timestamp(&occ, 2), Err(oob(2, 2)));
    assert_eq!(pass.write_timestamp(&occ, u32::MAX), Err(oob(u32::MAX, 2)));
    assert_eq!(pass.used_query_set_count(), 0);
    assert!(!pass.is_query_used(&occ, 2));

    // In-bounds now reports the type mismatch.
    assert_eq!(
        pass.write_timestamp(&occ, 0),
        Err(incompatible(
            SimplifiedQueryType::Occlusion,
            SimplifiedQueryType::Timestamp
        ))
    );

    // Same on compute.
    let mut pass = PassQueryState::new_compute(ts_toggles());
    assert_eq!(pass.write_timestamp(&occ, 2), Err(oob(2, 2)));
    assert_eq!(pass.used_query_set_count(), 0);

    // Zero-count query sets reject every index.
    let empty = timestamp_set(10, 0);
    let mut pass = render_state(ts_toggles(), None);
    assert_eq!(pass.write_timestamp(&empty, 0), Err(oob(0, 0)));
    assert_eq!(pass.write_timestamp(&empty, u32::MAX), Err(oob(u32::MAX, 0)));
    assert_eq!(pass.used_query_set_count(), 0);
}

#[test]
fn in_pass_timestamp_used_twice_precedes_type_check() {
    // Use slot 0 of a pipeline-statistics set, end it, then try to write a
    // timestamp to that same slot: the used check runs before the type check.
    let ps = ps_set(3, 2);
    let mut pass = render_state(ts_toggles(), None);
    assert_eq!(pass.begin_pipeline_statistics_query(&ps, 0), Ok(()));
    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.write_timestamp(&ps, 0), Err(used_twice(0)));
    // A fresh slot still fails the type check (and gets marked).
    assert_eq!(
        pass.write_timestamp(&ps, 1),
        Err(incompatible(
            SimplifiedQueryType::PipelineStatistics,
            SimplifiedQueryType::Timestamp
        ))
    );
    assert!(pass.is_query_used(&ps, 1));
    assert_eq!(pass.write_timestamp(&ps, 1), Err(used_twice(1)));
    assert_eq!(pass.finish(), Ok(()));

    // Timestamp sets are independent by identity: writing the same index on
    // another set is fine.
    let ts_a = timestamp_set(10, 2);
    let ts_b = timestamp_set(11, 2);
    let mut pass = render_state(ts_toggles(), None);
    assert_eq!(pass.write_timestamp(&ts_a, 0), Ok(()));
    assert_eq!(pass.write_timestamp(&ts_b, 0), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn in_pass_timestamp_allowed_while_occlusion_or_pipeline_query_is_active() {
    let occ = occlusion_set(1, 1);
    let ps = ps_set(2, 1);
    let ts = timestamp_set(3, 2);
    let mut pass = render_state(ts_toggles(), Some(occ));

    assert_eq!(pass.begin_occlusion_query(0), Ok(()));
    assert_eq!(pass.begin_pipeline_statistics_query(&ps, 0), Ok(()));
    assert_eq!(pass.write_timestamp(&ts, 0), Ok(()));
    assert_eq!(pass.write_timestamp(&ts, 1), Ok(()));
    // Neither active query is disturbed by timestamp writes.
    assert_eq!(pass.active_occlusion_query(), Some(active(occ, 0)));
    assert_eq!(pass.active_pipeline_statistics_query(), Some(active(ps, 0)));
    assert_eq!(pass.finish(), Err(missing_end(SimplifiedQueryType::Occlusion)));

    assert_eq!(pass.end_occlusion_query(), Ok(()));
    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
    assert_eq!(pass.used_query_set_count(), 3);

    // Compute: a timestamp write while a pipeline-statistics query is active
    // is allowed and leaves the active query alone too.
    let mut pass = PassQueryState::new_compute(ts_toggles());
    assert_eq!(pass.begin_pipeline_statistics_query(&ps, 0), Ok(()));
    assert_eq!(pass.write_timestamp(&ts, 0), Ok(()));
    assert_eq!(pass.write_timestamp(&ts, 0), Ok(()));
    assert_eq!(pass.active_pipeline_statistics_query(), Some(active(ps, 0)));
    assert_eq!(pass.end_pipeline_statistics_query(), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn in_pass_timestamp_feature_gate_precedes_out_of_bounds_and_type() {
    // No toggles, both out-of-bounds and wrong type: inside-passes wins.
    let occ = occlusion_set(4, 1);
    let mut pass = render_state(QueryFeatureToggles::none(), None);
    assert_eq!(
        pass.write_timestamp(&occ, 99),
        Err(missing_feature(QueryFeature::TimestampQueryInsidePasses))
    );
    // inside-passes on but TIMESTAMP_QUERY off: TimestampQuery wins.
    let mut pass = render_state(toggles(TS_PASSES), None);
    assert_eq!(
        pass.write_timestamp(&occ, 99),
        Err(missing_feature(QueryFeature::TimestampQuery))
    );
    // Features present: OutOfBounds wins over the type mismatch.
    let mut pass = render_state(ts_toggles(), None);
    assert_eq!(pass.write_timestamp(&occ, 99), Err(oob(99, 1)));
}

// ===========================================================================
// 7. Pass timestamp writes
// ===========================================================================

#[test]
fn render_pass_timestamp_writes_mark_both_slots_used() {
    let ts = timestamp_set(1, 4);
    let writes = tw(ts, Some(0), Some(1));
    let mut pass = PassQueryState::new_render_with_timestamp_writes(
        ts_toggles(),
        None,
        Some(writes),
    )
    .expect("valid pass timestamp writes");

    assert_eq!(pass.kind(), PassKind::Render);
    assert_eq!(pass.used_query_set_count(), 1);
    assert_eq!(pass.used_query_count(&ts), 2);
    assert!(pass.is_query_used(&ts, 0));
    assert!(pass.is_query_used(&ts, 1));
    assert!(!pass.is_query_used(&ts, 2));
    assert!(!pass.is_query_used(&ts, 3));
    assert_eq!(pass.active_occlusion_query(), None);
    assert_eq!(pass.active_pipeline_statistics_query(), None);

    // `RenderPassInfo::start` uses the same reset map as in-pass commands, so
    // the pass timestamp write slots are now used for the whole render pass.
    assert_eq!(pass.write_timestamp(&ts, 0), Err(used_twice(0)));
    assert_eq!(pass.write_timestamp(&ts, 1), Err(used_twice(1)));
    assert_eq!(pass.write_timestamp(&ts, 2), Ok(()));
    assert_eq!(pass.write_timestamp(&ts, 3), Ok(()));
    assert_eq!(pass.used_query_count(&ts), 4);
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn compute_pass_timestamp_writes_do_not_mark_used() {
    let ts = timestamp_set(1, 4);
    let writes = tw(ts, Some(0), Some(1));
    let mut pass = PassQueryState::new_compute_with_timestamp_writes(
        ts_toggles(),
        Some(writes),
    )
    .expect("valid pass timestamp writes");

    assert_eq!(pass.kind(), PassKind::Compute);
    assert_eq!(pass.used_query_set_count(), 0);
    assert!(!pass.is_query_used(&ts, 0));
    assert!(!pass.is_query_used(&ts, 1));

    // Compute passes have no reset map, so writing the pass timestamp slots
    // again in-pass is allowed (and repeated writes are allowed too).
    assert_eq!(pass.write_timestamp(&ts, 0), Ok(()));
    assert_eq!(pass.write_timestamp(&ts, 0), Ok(()));
    assert_eq!(pass.write_timestamp(&ts, 1), Ok(()));
    assert_eq!(pass.finish(), Ok(()));
    assert_eq!(pass.used_query_set_count(), 0);
}

#[test]
fn pass_timestamp_writes_need_only_timestamp_query_not_inside_passes() {
    let ts = timestamp_set(1, 2);
    // Only TIMESTAMP_QUERY: valid, matching validate_pass_timestamp_writes.
    let mut pass = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        None,
        Some(tw(ts, Some(0), Some(1))),
    )
    .expect("pass timestamp writes only require TIMESTAMP_QUERY");
    assert!(pass.is_query_used(&ts, 0));
    assert!(pass.is_query_used(&ts, 1));
    // In-pass write still needs TIMESTAMP_QUERY_INSIDE_PASSES.
    assert_eq!(
        pass.write_timestamp(&ts, 2),
        Err(missing_feature(QueryFeature::TimestampQueryInsidePasses))
    );

    // Inside-passes without TIMESTAMP_QUERY is not enough for pass writes.
    let err = PassQueryState::new_render_with_timestamp_writes(
        toggles(TS_PASSES),
        None,
        Some(tw(ts, Some(0), Some(1))),
    )
    .err()
    .expect("missing TIMESTAMP_QUERY");
    assert_eq!(err, missing_feature(QueryFeature::TimestampQuery));
    let err = PassQueryState::new_compute_with_timestamp_writes(
        toggles(TS_PASSES),
        Some(tw(ts, Some(0), Some(1))),
    )
    .err()
    .expect("missing TIMESTAMP_QUERY");
    assert_eq!(err, missing_feature(QueryFeature::TimestampQuery));
}

#[test]
fn pass_timestamp_writes_validate_upstream_order_and_payloads() {
    let ts = timestamp_set(1, 2);

    // 1. TIMESTAMP_QUERY precedes every index check.
    let err = PassQueryState::new_render_with_timestamp_writes(
        toggles(TS_PASSES),
        None,
        Some(tw(ts, Some(99), Some(98))),
    )
    .err()
    .expect("missing feature");
    assert_eq!(err, missing_feature(QueryFeature::TimestampQuery));

    // 2. Beginning index is checked before the end index; bounds before type.
    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        None,
        Some(tw(ts, Some(99), Some(2))),
    )
    .err()
    .expect("begin out of bounds");
    assert_eq!(err, oob(99, 2));

    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        None,
        Some(tw(ts, Some(0), Some(2))),
    )
    .err()
    .expect("end out of bounds");
    assert_eq!(err, oob(2, 2));

    let err = PassQueryState::new_compute_with_timestamp_writes(
        timestamp_query_only(),
        Some(tw(ts, Some(1), Some(9))),
    )
    .err()
    .expect("end out of bounds");
    assert_eq!(err, oob(9, 2));

    // Type check on a supplied index (non-timestamp set), after bounds.
    let occ = occlusion_set(2, 2);
    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        None,
        Some(tw(occ, Some(0), None)),
    )
    .err()
    .expect("incompatible set");
    assert_eq!(
        err,
        incompatible(SimplifiedQueryType::Occlusion, SimplifiedQueryType::Timestamp)
    );
    // Out of bounds wins over that type mismatch.
    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        None,
        Some(tw(occ, Some(2), None)),
    )
    .err()
    .expect("out of bounds");
    assert_eq!(err, oob(2, 2));

    // 3. Both Some and equal -> IndicesEqual, after index validation.
    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        None,
        Some(tw(ts, Some(1), Some(1))),
    )
    .err()
    .expect("equal indices");
    assert_eq!(
        err,
        PassQueryError::TimestampWrites(TimestampWritesError::IndicesEqual { idx: 1 })
    );
    // ... but an out-of-bounds equal pair reports OutOfBounds first.
    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        None,
        Some(tw(ts, Some(2), Some(2))),
    )
    .err()
    .expect("out of bounds before equal");
    assert_eq!(err, oob(2, 2));
    // ... and a wrong-type equal pair reports IncompatibleType first.
    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        None,
        Some(tw(occ, Some(0), Some(0))),
    )
    .err()
    .expect("incompatible before equal");
    assert_eq!(
        err,
        incompatible(SimplifiedQueryType::Occlusion, SimplifiedQueryType::Timestamp)
    );

    // 4. Both None -> IndicesMissing; no index is type-checked, so even a
    //    non-timestamp set reports IndicesMissing (upstream order).
    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        None,
        Some(tw(ts, None, None)),
    )
    .err()
    .expect("missing indices");
    assert_eq!(
        err,
        PassQueryError::TimestampWrites(TimestampWritesError::IndicesMissing)
    );
    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        None,
        Some(tw(occ, None, None)),
    )
    .err()
    .expect("missing indices");
    assert_eq!(
        err,
        PassQueryError::TimestampWrites(TimestampWritesError::IndicesMissing)
    );
    let err = PassQueryState::new_compute_with_timestamp_writes(
        timestamp_query_only(),
        Some(tw(occ, None, None)),
    )
    .err()
    .expect("missing indices");
    assert_eq!(
        err,
        PassQueryError::TimestampWrites(TimestampWritesError::IndicesMissing)
    );

    // 5. Extreme index boundaries keep the exact u32 payloads; a zero-count
    //    query set rejects every supplied index (QuerySetInfo::new is
    //    unvalidated; upstream forbids creating such a set).
    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        None,
        Some(tw(ts, Some(u32::MAX), None)),
    )
    .err()
    .expect("u32::MAX out of bounds");
    assert_eq!(err, oob(u32::MAX, 2));
    let zero = timestamp_set(30, 0);
    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        None,
        Some(tw(zero, Some(0), None)),
    )
    .err()
    .expect("zero-count set rejects index 0");
    assert_eq!(err, oob(0, 0));
    // Both indices absent still reports IndicesMissing when the set has
    // count 0: no index is inspected before the missing-indices check.
    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        None,
        Some(tw(zero, None, None)),
    )
    .err()
    .expect("missing indices");
    assert_eq!(
        err,
        PassQueryError::TimestampWrites(TimestampWritesError::IndicesMissing)
    );
}

#[test]
fn pass_timestamp_writes_accept_one_sided_valid_slots() {
    let ts = timestamp_set(1, 3);

    // Beginning only: only that slot is marked.
    let pass = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        None,
        Some(tw(ts, Some(0), None)),
    )
    .expect("valid beginning-only writes");
    assert!(pass.is_query_used(&ts, 0));
    assert!(!pass.is_query_used(&ts, 1));
    assert_eq!(pass.used_query_count(&ts), 1);

    // End only: only that slot is marked.
    let pass = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        None,
        Some(tw(ts, None, Some(2))),
    )
    .expect("valid end-only writes");
    assert!(!pass.is_query_used(&ts, 0));
    assert!(pass.is_query_used(&ts, 2));
    assert_eq!(pass.used_query_count(&ts), 1);

    // A single end index on a non-timestamp set is still type-checked.
    let occ = occlusion_set(2, 2);
    let err = PassQueryState::new_render_with_timestamp_writes(
        timestamp_query_only(),
        None,
        Some(tw(occ, None, Some(1))),
    )
    .err()
    .expect("incompatible");
    assert_eq!(
        err,
        incompatible(SimplifiedQueryType::Occlusion, SimplifiedQueryType::Timestamp)
    );
}

#[test]
fn pass_timestamp_writes_failure_marks_nothing() {
    // Apply an invalid write to an existing render state: nothing is marked
    // and no active query changes.
    let ts = timestamp_set(1, 2);
    let occ = occlusion_set(2, 2);
    let mut pass = render_state(timestamp_query_only(), None);

    let bad_equal = tw(ts, Some(0), Some(0));
    assert_eq!(
        pass.apply_pass_timestamp_writes(&bad_equal),
        Err(PassQueryError::TimestampWrites(
            TimestampWritesError::IndicesEqual { idx: 0 }
        ))
    );
    assert_eq!(pass.used_query_set_count(), 0);

    let bad_index = tw(ts, Some(5), None);
    assert_eq!(
        pass.apply_pass_timestamp_writes(&bad_index),
        Err(oob(5, 2))
    );
    assert_eq!(pass.used_query_set_count(), 0);

    let bad_type = tw(occ, Some(0), Some(1));
    assert_eq!(
        pass.apply_pass_timestamp_writes(&bad_type),
        Err(incompatible(
            SimplifiedQueryType::Occlusion,
            SimplifiedQueryType::Timestamp
        ))
    );
    assert_eq!(pass.used_query_set_count(), 0);

    let mut pass = render_state(QueryFeatureToggles::none(), None);
    let bad_feature = tw(ts, Some(0), Some(1));
    assert_eq!(
        pass.apply_pass_timestamp_writes(&bad_feature),
        Err(missing_feature(QueryFeature::TimestampQuery))
    );
    assert_eq!(pass.used_query_set_count(), 0);
    assert_eq!(pass.active_occlusion_query(), None);
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn apply_pass_timestamp_writes_is_idempotent_and_render_only_marks() {
    let ts = timestamp_set(1, 3);
    let writes = tw(ts, Some(0), Some(2));

    // Render: applying twice keeps the two marks, no error (the used-flag
    // return value is ignored by RenderPassInfo::start).
    let mut pass = render_state(timestamp_query_only(), None);
    assert_eq!(pass.apply_pass_timestamp_writes(&writes), Ok(()));
    assert_eq!(pass.used_query_count(&ts), 2);
    assert_eq!(pass.apply_pass_timestamp_writes(&writes), Ok(()));
    assert_eq!(pass.used_query_count(&ts), 2);
    assert_eq!(pass.used_query_set_count(), 1);
    assert_eq!(pass.finish(), Ok(()));

    // Compute: applying never marks.
    let mut pass = PassQueryState::new_compute(timestamp_query_only());
    assert_eq!(pass.apply_pass_timestamp_writes(&writes), Ok(()));
    assert_eq!(pass.used_query_set_count(), 0);
    assert!(!pass.is_query_used(&ts, 0));
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn render_pass_timestamp_writes_interact_with_in_pass_queries() {
    // Pass timestamp writes mark their timestamp-set slots used in the render
    // pass map. A later in-pass command on those slots reports UsedTwice
    // before its type check would report IncompatibleType.
    let ts = timestamp_set(7, 3);
    let mut pass = PassQueryState::new_render_with_timestamp_writes(
        ts_toggles(),
        None,
        Some(tw(ts, Some(0), Some(1))),
    )
    .expect("valid timestamp writes");

    // begin_pipeline_statistics_query on the timestamp set: the marked slots
    // 0 and 1 are UsedTwice (the used check precedes the type comparison)...
    assert_eq!(
        pass.begin_pipeline_statistics_query(&ts, 0),
        Err(used_twice(0))
    );
    assert_eq!(
        pass.begin_pipeline_statistics_query(&ts, 1),
        Err(used_twice(1))
    );
    // ... while the fresh slot 2 reports IncompatibleType and gets marked.
    assert_eq!(
        pass.begin_pipeline_statistics_query(&ts, 2),
        Err(incompatible(
            SimplifiedQueryType::Timestamp,
            SimplifiedQueryType::PipelineStatistics
        ))
    );
    assert!(pass.is_query_used(&ts, 2));
    assert_eq!(
        pass.begin_pipeline_statistics_query(&ts, 2),
        Err(used_twice(2))
    );
    assert_eq!(pass.used_query_count(&ts), 3);
    assert_eq!(pass.finish(), Ok(()));

    // The same pass-timestamp slots also block in-pass timestamp writes.
    let mut pass = PassQueryState::new_render_with_timestamp_writes(
        ts_toggles(),
        None,
        Some(tw(ts, Some(0), Some(1))),
    )
    .expect("valid timestamp writes");
    assert_eq!(pass.write_timestamp(&ts, 0), Err(used_twice(0)));
    assert_eq!(pass.write_timestamp(&ts, 1), Err(used_twice(1)));
    assert_eq!(pass.write_timestamp(&ts, 2), Ok(()));
    assert_eq!(pass.used_query_count(&ts), 3);
    assert_eq!(pass.finish(), Ok(()));
}

#[test]
fn pass_timestamp_writes_with_no_writes_is_a_plain_pass() {
    let ts = timestamp_set(1, 2);
    let mut pass =
        PassQueryState::new_render_with_timestamp_writes(QueryFeatureToggles::none(), None, None)
            .expect("no writes means no validation");
    assert_eq!(pass.used_query_set_count(), 0);
    assert_eq!(pass.write_timestamp(&ts, 0), Err(missing_feature(QueryFeature::TimestampQueryInsidePasses)));
    assert_eq!(pass.finish(), Ok(()));

    let mut pass =
        PassQueryState::new_compute_with_timestamp_writes(QueryFeatureToggles::none(), None)
            .expect("no writes means no validation");
    assert_eq!(pass.kind(), PassKind::Compute);
    assert_eq!(pass.used_query_set_count(), 0);
    assert_eq!(pass.finish(), Ok(()));
}

// ===========================================================================
// 8. Parity with `query.rs` validators and error payloads
// ===========================================================================

fn representative_types() -> Vec<QueryType> {
    vec![
        QueryType::Occlusion,
        QueryType::Timestamp,
        QueryType::PipelineStatistics(PipelineStatisticsTypes::empty()),
        QueryType::PipelineStatistics(PipelineStatisticsTypes::all()),
        QueryType::PipelineStatistics(
            PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS
                .union(PipelineStatisticsTypes::FRAGMENT_SHADER_INVOCATIONS),
        ),
    ]
}

#[test]
fn query_use_error_parity_with_query_module_for_begin_occlusion() {
    // For occlusion query sets, every fresh-state begin_occlusion_query result
    // must match query::validate_query_use(info, Occlusion, index, None)
    // exactly, both in Ok/Err and in the QueryUseError payload.
    let counts = [0u32, 1, 2, 3];
    let mut ci = 0;
    while ci < counts.len() {
        let count = counts[ci];
        let info = QuerySetInfo::new(QueryType::Occlusion, count);
        let set = QuerySetRef::new(77, info);
        let mut index = 0u32;
        while index <= count + 1 {
            let expected = validate_query_use(
                &info,
                SimplifiedQueryType::Occlusion,
                index,
                None,
            );
            let mut pass = render_state(QueryFeatureToggles::none(), Some(set));
            assert_eq!(
                pass.begin_occlusion_query(index),
                expected_query_use(&expected),
                "count={count} index={index}"
            );
            index += 1;
        }
        ci += 1;
    }

    // Non-occlusion sets never reach begin_occlusion_query: begin_render_pass
    // rejects them at creation with the same IncompatibleType payload
    // (render.rs ~2116-2130).
    let types = representative_types();
    let mut ti = 0;
    while ti < types.len() {
        let ty = types[ti];
        if ty != QueryType::Occlusion {
            let info = QuerySetInfo::new(ty, 2);
            let set = QuerySetRef::new(78, info);
            assert_eq!(
                PassQueryState::new_render(QueryFeatureToggles::none(), Some(set)).err(),
                Some(incompatible(
                    SimplifiedQueryType::from(ty),
                    SimplifiedQueryType::Occlusion
                )),
                "ty={ty:?}"
            );
        }
        ti += 1;
    }
}

#[test]
fn query_use_error_parity_with_query_module_for_pipeline_statistics() {
    // Compare fresh-state begin_pipeline_statistics_query against
    // validate_query_use(..., PipelineStatistics, index, None) for both pass
    // kinds. (A fresh render state has an empty used map, so the first use
    // matches the tracker-less validator.)
    let types = representative_types();
    let counts = [0u32, 1, 2];
    let mut ti = 0;
    while ti < types.len() {
        let ty = types[ti];
        let mut ci = 0;
        while ci < counts.len() {
            let count = counts[ci];
            let info = QuerySetInfo::new(ty, count);
            let set = QuerySetRef::new(78, info);
            let mut index = 0u32;
            while index <= count + 1 {
                let expected = validate_query_use(
                    &info,
                    SimplifiedQueryType::PipelineStatistics,
                    index,
                    None,
                );
                let mut render =
                    render_state(QueryFeatureToggles::none(), None);
                assert_eq!(
                    render.begin_pipeline_statistics_query(&set, index),
                    expected_query_use(&expected),
                    "render ty={ty:?} count={count} index={index}"
                );
                let mut compute =
                    PassQueryState::new_compute(QueryFeatureToggles::none());
                assert_eq!(
                    compute.begin_pipeline_statistics_query(&set, index),
                    expected_query_use(&expected),
                    "compute ty={ty:?} count={count} index={index}"
                );
                index += 1;
            }
            ci += 1;
        }
        ti += 1;
    }
}

#[test]
fn query_use_error_parity_with_query_module_for_timestamp_writes() {
    // Compare fresh-state write_timestamp against validate_query_use(...,
    // Timestamp, index, None) once the feature gates pass. Also checks that
    // occlusion/pipeline-statistics sets report IncompatibleType with the
    // same set_type/query_type payload as query.rs.
    let types = representative_types();
    let counts = [0u32, 1, 2];
    let mut ti = 0;
    while ti < types.len() {
        let ty = types[ti];
        let mut ci = 0;
        while ci < counts.len() {
            let count = counts[ci];
            let info = QuerySetInfo::new(ty, count);
            let set = QuerySetRef::new(79, info);
            let mut index = 0u32;
            while index <= count + 1 {
                let expected = validate_query_use(
                    &info,
                    SimplifiedQueryType::Timestamp,
                    index,
                    None,
                );
                let mut render = render_state(ts_toggles(), None);
                assert_eq!(
                    render.write_timestamp(&set, index),
                    expected_query_use(&expected),
                    "render ty={ty:?} count={count} index={index}"
                );
                let mut compute = PassQueryState::new_compute(ts_toggles());
                assert_eq!(
                    compute.write_timestamp(&set, index),
                    expected_query_use(&expected),
                    "compute ty={ty:?} count={count} index={index}"
                );
                index += 1;
            }
            ci += 1;
        }
        ti += 1;
    }
}

#[test]
fn used_twice_payload_parity_with_query_module_tracker() {
    // For every query kind that can be used in a render pass, a repeated
    // in-bounds slot reports exactly what QueryUseTracker via
    // validate_query_use reports (UsedTwiceInsideRenderpass { query_index }).
    let types = [QueryType::Occlusion, QueryType::Timestamp];
    let mut ti = 0;
    while ti < types.len() {
        let ty = types[ti];
        let info = QuerySetInfo::new(ty, 2);
        let set = QuerySetRef::new(5, info);
        // Oracle: tracker-level validate_query_use.
        let mut tracker = QueryUseTracker::new(2);
        let first = validate_query_use(
            &info,
            SimplifiedQueryType::from(ty),
            1,
            Some(&mut tracker),
        );
        let second = validate_query_use(
            &info,
            SimplifiedQueryType::from(ty),
            1,
            Some(&mut tracker),
        );
        assert_eq!(first, Ok(()));
        assert_eq!(
            second,
            Err(QueryUseError::UsedTwiceInsideRenderpass { query_index: 1 })
        );

        // Port: begin/end or write, then repeat. `End` is only relevant to
        // occlusion; timestamp slots are single-use writes either way. A
        // timestamp set is not a valid occlusion query set (constructor
        // check), so only the occlusion state attaches it.
        let occlusion = ty == QueryType::Occlusion;
        let mut pass = render_state(
            if occlusion {
                QueryFeatureToggles::none()
            } else {
                ts_toggles()
            },
            if occlusion { Some(set) } else { None },
        );
        let first = if occlusion {
            pass.begin_occlusion_query(1)
        } else {
            pass.write_timestamp(&set, 1)
        };
        assert_eq!(first, Ok(()));
        if occlusion {
            assert_eq!(pass.end_occlusion_query(), Ok(()));
        }
        let actual = if occlusion {
            pass.begin_occlusion_query(1)
        } else {
            pass.write_timestamp(&set, 1)
        };
        assert_eq!(actual, Err(PassQueryError::QueryUse(second.unwrap_err())));
        ti += 1;
    }

    // Pipeline statistics: same payload through begin_pipeline_statistics_query.
    let info = QuerySetInfo::new(
        QueryType::PipelineStatistics(PipelineStatisticsTypes::empty()),
        2,
    );
    let set = QuerySetRef::new(6, info);
    let mut tracker = QueryUseTracker::new(2);
    assert_eq!(
        validate_query_use(
            &info,
            SimplifiedQueryType::PipelineStatistics,
            0,
            Some(&mut tracker)
        ),
        Ok(())
    );
    let expected = validate_query_use(
        &info,
        SimplifiedQueryType::PipelineStatistics,
        0,
        Some(&mut tracker),
    );
    let mut pass = render_state(QueryFeatureToggles::none(), None);
    assert_eq!(pass.begin_pipeline_statistics_query(&set, 0), Ok(()));
    assert_eq!(
        pass.begin_pipeline_statistics_query(&set, 0),
        Err(PassQueryError::QueryUse(expected.unwrap_err()))
    );
}

#[test]
fn all_query_use_error_variants_carry_upstream_payloads() {
    // One state-machine path per QueryUseError variant, asserting the exact
    // fields upstream constructs in query.rs ~180-203.
    let occ = occlusion_set(1, 2);
    let ps = ps_set(2, 2);
    let ts = timestamp_set(3, 2);

    // OutOfBounds { query_index, query_set_size }.
    let mut pass = render_state(QueryFeatureToggles::none(), Some(occ));
    assert_eq!(
        pass.begin_occlusion_query(2),
        Err(query_use(QueryUseError::OutOfBounds {
            query_index: 2,
            query_set_size: 2
        }))
    );

    // UsedTwiceInsideRenderpass { query_index }.
    assert_eq!(pass.begin_occlusion_query(1), Ok(()));
    assert_eq!(pass.end_occlusion_query(), Ok(()));
    assert_eq!(
        pass.begin_occlusion_query(1),
        Err(query_use(QueryUseError::UsedTwiceInsideRenderpass {
            query_index: 1
        }))
    );

    // AlreadyStarted { active_query_index, new_query_index }.
    assert_eq!(
        pass.begin_pipeline_statistics_query(&ps, 0),
        Ok(())
    );
    assert_eq!(
        pass.begin_pipeline_statistics_query(&ps, 1),
        Err(query_use(QueryUseError::AlreadyStarted {
            active_query_index: 0,
            new_query_index: 1
        }))
    );
    assert_eq!(pass.end_pipeline_statistics_query(), Err(already_stopped()));

    // AlreadyStopped.
    assert_eq!(pass.end_occlusion_query(), Err(already_stopped()));

    // IncompatibleType { set_type, query_type }.
    assert_eq!(
        pass.begin_pipeline_statistics_query(&ts, 0),
        Err(query_use(QueryUseError::IncompatibleType {
            set_type: SimplifiedQueryType::Timestamp,
            query_type: SimplifiedQueryType::PipelineStatistics
        }))
    );

    // MissingEnd { query_type }, occlusion and pipeline statistics.
    let mut pass = render_state(QueryFeatureToggles::none(), Some(occ));
    assert_eq!(pass.begin_occlusion_query(0), Ok(()));
    assert_eq!(
        pass.finish(),
        Err(query_use(QueryUseError::MissingEnd {
            query_type: SimplifiedQueryType::Occlusion
        }))
    );
    assert_eq!(pass.end_occlusion_query(), Ok(()));
    assert_eq!(pass.begin_pipeline_statistics_query(&ps, 0), Ok(()));
    assert_eq!(
        pass.finish(),
        Err(query_use(QueryUseError::MissingEnd {
            query_type: SimplifiedQueryType::PipelineStatistics
        }))
    );
}

#[test]
fn pass_timestamp_write_errors_match_query_module_validator() {
    // For a spread of writes, the state constructor's error must equal the
    // query.rs validate_pass_timestamp_writes error mapped onto
    // PassQueryError's flattened shape.
    fn expected_from_query_error(error: PassTimestampWritesError) -> PassQueryError {
        match error {
            PassTimestampWritesError::MissingFeatures(feature) => {
                PassQueryError::MissingFeatures(feature)
            }
            PassTimestampWritesError::QueryUse(use_error) => {
                PassQueryError::QueryUse(use_error)
            }
            PassTimestampWritesError::TimestampWrites(writes_error) => {
                PassQueryError::TimestampWrites(writes_error)
            }
        }
    }

    let ts = timestamp_set(1, 3);
    let occ = occlusion_set(2, 3);
    let writes_cases = [
        tw(ts, Some(0), Some(2)),
        tw(ts, Some(0), None),
        tw(ts, None, Some(2)),
        tw(ts, None, None),
        tw(ts, Some(1), Some(1)),
        tw(ts, Some(3), Some(0)),
        tw(ts, Some(0), Some(3)),
        tw(ts, Some(3), Some(3)),
        tw(occ, Some(0), Some(1)),
        tw(occ, Some(0), None),
        tw(occ, None, None),
        tw(occ, Some(3), Some(0)),
    ];
    let toggle_cases = [
        QueryFeatureToggles::none(),
        toggles(TS_PASSES),
        toggles(PS_QUERY),
        timestamp_query_only(),
        ts_toggles(),
    ];
    let mut wi = 0;
    while wi < writes_cases.len() {
        let writes = writes_cases[wi];
        let plain: PassTimestampWrites = writes.as_pass_timestamp_writes();
        assert_eq!(plain.query_set, writes.query_set.info);
        assert_eq!(
            plain.beginning_of_pass_write_index,
            writes.beginning_of_pass_write_index
        );
        assert_eq!(
            plain.end_of_pass_write_index,
            writes.end_of_pass_write_index
        );
        let mut ti = 0;
        while ti < toggle_cases.len() {
            let toggles = toggle_cases[ti];
            let expected = validate_pass_timestamp_writes(&plain, toggles);
            let mut render = render_state(toggles, None);
            let actual_render = render.apply_pass_timestamp_writes(&writes);
            let actual_ctor = PassQueryState::new_render_with_timestamp_writes(
                toggles,
                None,
                Some(writes),
            )
            .map(|_| ());
            let mut compute = PassQueryState::new_compute(toggles);
            let actual_compute = compute.apply_pass_timestamp_writes(&writes);
            let expected_mapped = match expected {
                Ok(()) => Ok(()),
                Err(error) => Err(expected_from_query_error(error)),
            };
            assert_eq!(actual_render, expected_mapped, "render writes idx {wi} toggles idx {ti}");
            assert_eq!(actual_ctor, expected_mapped, "render ctor writes idx {wi} toggles idx {ti}");
            assert_eq!(actual_compute, expected_mapped, "compute writes idx {wi} toggles idx {ti}");
            ti += 1;
        }
        wi += 1;
    }
}
