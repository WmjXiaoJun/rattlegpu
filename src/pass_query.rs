//! Pass-level query and timestamp state machine.
//!
//! This module closes the gap documented as F3 in `docs/phase3-review.md`:
//! [`crate::query`] validates one query use, but the *stateful* rules of query
//! commands inside a render or compute pass were not modelled there. Everything
//! here is pure: a [`PassQueryState`] is driven by plain query-set descriptors
//! ([`QuerySetRef`]) and feature toggles ([`QueryFeatureToggles`]); it reads no
//! device, resource tracker, command encoder or HAL, and returns either the
//! updated state or the first upstream error.
//!
//! The pinned upstream revision is `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`:
//!
//! * `wgpu-core/src/command/render.rs`:
//!   * the `encode_render_pass` command loop (~2555-2648), which executes
//!     `WriteTimestamp`, `BeginOcclusionQuery`, `EndOcclusionQuery`,
//!     `BeginPipelineStatisticsQuery` and `EndPipelineStatisticsQuery`;
//!   * the end-of-pass `MissingEnd` checks (~2656-2672), occlusion first and
//!     pipeline statistics second;
//!   * `CommandEncoder::begin_render_pass_inner` / `fill_arc_desc`
//!     (~2109-2133): pass timestamp writes are validated, then a supplied
//!     occlusion query set must have query type `Occlusion`;
//!   * `RenderPassInfo::start` (~1723-1742): pass timestamp writes mark their
//!     beginning/end slots in the pass's `QueryResetMap`;
//!   * `RenderPass::{write_timestamp, begin_occlusion_query,
//!     end_occlusion_query, begin_pipeline_statistics_query,
//!     end_pipeline_statistics_query}` (~4428-4530), and
//!     `RenderPassErrorInner::MissingOcclusionQuerySet` (~995, ~2577-2582);
//! * `wgpu-core/src/command/compute.rs`:
//!   * `encode_compute_pass` (~622-870): pass timestamp writes (~693-745),
//!     query command execution (~803-845) and the end of the pass (~854-866);
//!   * `ComputePass::{write_timestamp, begin_pipeline_statistics_query,
//!     end_pipeline_statistics_query}` (~1391-1460);
//! * `wgpu-core/src/command/pass.rs`: `write_timestamp` (~295-330);
//! * `wgpu-core/src/command/query.rs`: `QueryResetMap` (~65-125),
//!   `QueryUseError` (~180-221), `validate_and_write_timestamp` (~294-317),
//!   `validate_and_begin_occlusion_query` (~319-353), `end_occlusion_query`
//!   (~355-368), `validate_and_begin_pipeline_statistics_query` (~370-411)
//!   and `end_pipeline_statistics_query` (~413-426);
//! * `wgpu-core/src/command/mod.rs`: `validate_pass_timestamp_writes`
//!   (~971-1025) and `TimestampWritesError` (~1771-1789).
//!
//! # State model
//!
//! Upstream keeps three pieces of pass-local query state:
//!
//! 1. **The per-render-pass `QueryResetMap`** (~65-125): a map from query set
//!    to a `Vec<bool>` of slots already used in this render pass. A second use
//!    of the same slot in the same render pass is
//!    [`QueryUseError::UsedTwiceInsideRenderpass`]. The map is only populated
//!    for *render* passes (`Some(&mut pending_query_resets)` in render.rs);
//!    every compute-pass call site passes `None` (`needs_reset = true` and the
//!    query is reset immediately). The port keeps one
//!    [`QueryUseTracker`] per query set that was actually touched in a render
//!    pass. Compute passes never mark anything.
//! 2. **The active occlusion query** (`active_occlusion_query:
//!    Option<(Arc<QuerySet>, u32)>`, render.rs ~666): at most one at a time.
//!    A render pass has a *separate* slot for pipeline statistics queries, so
//!    one occlusion query and one pipeline-statistics query can be active
//!    simultaneously (upstream's "no more than one statistic or occlusion
//!    query may be active at once" message is enforced per slot).
//! 3. **The active pipeline-statistics query**
//!    (`active_pipeline_statistics_query` in render.rs ~667; the single
//!    `active_query` in compute.rs ~279, which only ever holds pipeline
//!    statistics queries).
//!
//! Upstream identifies a query set by its `Arc<QuerySet>` / `TrackerIndex`.
//! This port has no resource tracker, so the caller passes a [`QuerySetRef`]:
//! a [`QuerySetInfo`] plus a stable caller-chosen `id` (for example the
//! tracker index or a counter). Two refs with the same `id` and `info` are
//! the same query set; distinct query sets must use distinct ids even when
//! their type and count match. Used slots are stored per full `QuerySetRef`,
//! so breaking the contract (same id, different info) tracks separate slots
//! rather than panicking.
//!
//! # Entry points
//!
//! Construct a pass state with one of the four constructors:
//!
//! * [`PassQueryState::new_render`] / [`PassQueryState::new_compute`] for a
//!   pass without pass timestamp writes;
//! * [`PassQueryState::new_render_with_timestamp_writes`] /
//!   [`PassQueryState::new_compute_with_timestamp_writes`] when the pass was
//!   created with `timestamp_writes`; they validate the writes with
//!   [`crate::query::validate_pass_timestamp_writes`] and (render only) mark
//!   the beginning/end slots used, matching `RenderPassInfo::start`.
//!
//! A render pass also takes the pass's optional occlusion query set, because
//! upstream `RenderPass::begin_occlusion_query` takes only an index and uses
//! the set supplied to `begin_render_pass`. `begin_render_pass` itself
//! (`fill_arc_desc`, render.rs ~2116-2130) rejects a supplied set whose query
//! type is not `Occlusion` with `QueryUse(IncompatibleType { set_type,
//! query_type: Occlusion })`; [`PassQueryState::new_render`] performs that
//! check too and therefore returns `Result`. `begin_occlusion_query` still
//! runs upstream's `validate_query(Occlusion, ...)`, whose type comparison is
//! redundant once a valid pass exists; for a validly constructed state it can
//! only fail with `OutOfBounds` or `UsedTwiceInsideRenderpass` (plus the
//! `AlreadyStarted` check that follows validation).
//!
//! The query-related checks of `begin_render_pass` (`fill_arc_desc`,
//! render.rs ~2109-2133) run in this order, which the render constructors
//! preserve: (1) validate pass timestamp writes, if present; (2) if an
//! occlusion query set is supplied, require its query type to be `Occlusion`.
//! So when both a bad timestamp write and a non-occlusion occlusion set are
//! given, the timestamp-write error wins. Query-set `check_is_valid` and
//! `same_device` calls are omitted.
//!
//! Then feed commands in recording order:
//!
//! | Pass method | Upstream command | Render | Compute |
//! |---|---|---|---|
//! | [`PassQueryState::write_timestamp`] | `RenderPass/ComputePass::write_timestamp` | yes | yes |
//! | [`PassQueryState::begin_occlusion_query`] | `RenderPass::begin_occlusion_query` | yes | port-local error |
//! | [`PassQueryState::end_occlusion_query`] | `RenderPass::end_occlusion_query` | yes | port-local error |
//! | [`PassQueryState::begin_pipeline_statistics_query`] | `begin_pipeline_statistics_query` | yes | yes |
//! | [`PassQueryState::end_pipeline_statistics_query`] | `end_pipeline_statistics_query` | yes | yes |
//! | [`PassQueryState::finish`] | end-of-pass `MissingEnd` checks | yes | see below |
//!
//! `end_occlusion_query` / `end_pipeline_statistics_query` take no query set
//! or index, like upstream: they close the currently active query in their
//! slot and report [`QueryUseError::AlreadyStopped`] when that slot is empty.
//! Ending one kind while the other kind is active reports `AlreadyStopped` and
//! leaves the other query active.
//!
//! # Check order per command
//!
//! Every list below is upstream order; the first failing check determines the
//! returned [`PassQueryError`]. All query-use failures are wrapped in
//! [`PassQueryError::QueryUse`] with the unchanged [`QueryUseError`] payload.
//!
//! ## `write_timestamp(query_set, index)`
//!
//! Upstream `pass::write_timestamp` (~295-330) runs for both pass kinds:
//!
//! 1. `query_set.same_device(device)` — omitted (no host handles);
//! 2. `device.require_features(Features::TIMESTAMP_QUERY_INSIDE_PASSES)` ->
//!    [`PassQueryError::MissingFeatures`] with
//!    [`QueryFeature::TimestampQueryInsidePasses`];
//! 3. `validate_and_write_timestamp` -> `QuerySet::validate_query(Timestamp,
//!    index, reset_state)`:
//!    1. `query_index >= query_set.count` -> `QueryUse(OutOfBounds)`;
//!    2. **render pass only:** mark the index used in this pass's map; if it
//!       was already marked -> `QueryUse(UsedTwiceInsideRenderpass)` (the
//!       mark survives a later type failure, exactly like upstream's
//!       `QueryResetMap::use_query_set`);
//!    3. simplified set type != `Timestamp` -> `QueryUse(IncompatibleType)`.
//!
//! A timestamp write is allowed while an occlusion or pipeline-statistics
//! query is active, and it does not disturb either active slot.
//!
//! **Port addition — `TIMESTAMP_QUERY` toggle:** upstream's pass call site
//! only calls `require_features(TIMESTAMP_QUERY_INSIDE_PASSES)`. The feature
//! documentation (`wgpu-types/src/features.rs` ~408-430) states that
//! `TIMESTAMP_QUERY_INSIDE_PASSES` "must be requested with
//! `Features::TIMESTAMP_QUERY` to use timestamp queries inside passes", and
//! upstream enforces `TIMESTAMP_QUERY` when the query set is created
//! (`validate_query_set_descriptor`). Because a [`QuerySetInfo`] can be built
//! unvalidated with [`QuerySetInfo::new`], this state machine re-checks both
//! toggles at the in-pass write: `timestamp_query_inside_passes` first (the
//! exact upstream call-site payload when both are off), then
//! `timestamp_query` -> `MissingFeatures(QueryFeature::TimestampQuery)`.
//! For any toggle combination a real upstream device can have
//! (`inside_passes` implies `timestamp_query`), the result is identical to
//! upstream; the extra rejection only fires for the inconsistent pair
//! `inside_passes = true, timestamp_query = false`.
//!
//! `TIMESTAMP_QUERY_INSIDE_ENCODERS` is not consulted by in-pass writes (it
//! gates encoder `write_timestamp` only; see
//! [`crate::query::validate_encoder_timestamp_write`]).
//!
//! ## `begin_occlusion_query(index)` (render pass)
//!
//! Upstream render.rs ~2575-2593 and query.rs ~319-353:
//!
//! 1. no occlusion query set was attached to the render pass ->
//!    [`PassQueryError::MissingOcclusionQuerySet`] (render.rs ~2577-2582);
//! 2. `validate_query(Occlusion, index, Some(&mut pending_query_resets))`:
//!    1. `query_index >= count` -> `QueryUse(OutOfBounds)`;
//!    2. mark the index used; already used -> `QueryUse(UsedTwiceInsideRenderpass)`;
//!    3. set type != `Occlusion` -> `QueryUse(IncompatibleType)`;
//!       `begin_render_pass` already rejected a non-occlusion set, so for a
//!       state built by [`PassQueryState::new_render`] this branch is
//!       unreachable and the `IncompatibleType` payload (`set_type` of the
//!       attached set, `query_type: Occlusion`) is produced by the
//!       constructor instead (render.rs ~2116-2130);
//! 3. if the occlusion slot is already active: take (clear) it and return
//!    `QueryUse(AlreadyStarted { active_query_index: old_index,
//!    new_query_index: query_index })`;
//! 4. otherwise store `(query_set, query_index)` as the active occlusion
//!    query.
//!
//! On compute passes this method returns the port-local
//! [`PassQueryError::OcclusionQueryNotSupportedInComputePass`]: upstream's
//! compute pass has no occlusion query API at all.
//!
//! ## `end_occlusion_query()` (render pass)
//!
//! Upstream query.rs ~355-368: if the occlusion slot is active, take it and
//! succeed; otherwise `QueryUse(AlreadyStopped)`. The pipeline-statistics slot
//! is not consulted. On compute passes: the same port-local unsupported error
//! as `begin_occlusion_query`.
//!
//! ## `begin_pipeline_statistics_query(query_set, index)`
//!
//! Upstream query.rs ~370-411, called with `reset_state: Some(...)` from
//! render.rs and `None` from compute.rs:
//!
//! 1. `query_set.same_device(device)` — omitted;
//! 2. `validate_query(PipelineStatistics, index, reset_state)`:
//!    1. `query_index >= count` -> `QueryUse(OutOfBounds)`;
//!    2. **render pass only:** mark used; already used ->
//!       `QueryUse(UsedTwiceInsideRenderpass)`;
//!    3. set type != `PipelineStatistics` -> `QueryUse(IncompatibleType)`;
//! 3. if the pipeline-statistics slot is already active: take (clear) it and
//!    return `QueryUse(AlreadyStarted { active_query_index: old_index,
//!    new_query_index: query_index })`;
//! 4. otherwise store `(query_set, query_index)` as active.
//!
//! **Compute passes do not track used queries.** Upstream passes
//! `reset_state: None`, so the same slot may be reused any number of times and
//! `UsedTwiceInsideRenderpass` cannot occur in a compute pass. Steps 1 and 3
//! still apply.
//!
//! An empty [`PipelineStatisticsTypes`] bit set is a valid pipeline-statistics
//! query type (only the simplified type is compared here), exactly as
//! upstream's `SimplifiedQueryType::from` ignores the bits.
//!
//! ## `end_pipeline_statistics_query()`
//!
//! Upstream query.rs ~413-426 (render: `active_pipeline_statistics_query`;
//! compute: its single `active_query`): active -> take and succeed; otherwise
//! `QueryUse(AlreadyStopped)`. The occlusion slot is not consulted.
//!
//! # Finishing a pass
//!
//! [`PassQueryState::finish`] models the query checks at the end of
//! `encode_render_pass` (render.rs ~2656-2672). Upstream order:
//!
//! 1. an active occlusion query -> `QueryUse(MissingEnd { query_type:
//!    Occlusion })`;
//! 2. an active pipeline-statistics query -> `QueryUse(MissingEnd {
//!    query_type: PipelineStatistics })`;
//! 3. otherwise `Ok(())`.
//!
//! So when both are still active the occlusion error wins. `finish` does not
//! clear or consume state; callers discard the state when the pass ends.
//!
//! **Pinned-upstream quirk — compute pass `MissingEnd`:** in this revision
//! `encode_compute_pass` has no `active_query`/`MissingEnd` check at all. After
//! its command loop it checks only `DebugGroupError::MissingPop`, then calls
//! `raw_encoder.end_compute_pass()` (compute.rs ~854-866). There is no
//! `MissingEnd` occurrence anywhere in compute.rs. The port preserves that
//! behaviour: `finish()` on a compute pass returns `Ok(())` even while a
//! pipeline-statistics query is active (the active getter still reports it).
//! Missing end is only reported by a render pass. This is an upstream
//! behaviour, not an omission: the port follows the pinned snapshot rather
//! than tightening it. Callers that want to enforce a closed query on compute
//! can inspect [`PassQueryState::active_pipeline_statistics_query`] after
//! `finish`.
//!
//! # Pass timestamp writes
//!
//! Upstream validates pass timestamp writes in
//! `CommandEncoder::validate_pass_timestamp_writes` (command/mod.rs
//! ~971-1025) when the pass is begun, then at pass start:
//!
//! * a **render** pass marks the beginning and end indices in
//!   `pending_query_resets` (render.rs ~1723-1735, ignoring the
//!   already-used result) and records the written slots;
//! * a **compute** pass records the written slots and immediately resets the
//!   covered index range, but has no `QueryResetMap` and marks nothing used
//!   (compute.rs ~693-745).
//!
//! [`PassQueryTimestampWrites`] is [`crate::query::PassTimestampWrites`] plus
//! the query-set identity the used map needs. Use
//! [`PassQueryState::apply_pass_timestamp_writes`] (or the
//! `new_*_with_timestamp_writes` constructors) to run the upstream checks:
//!
//! 1. `TIMESTAMP_QUERY` missing -> `MissingFeatures(TimestampQuery)`;
//! 2. beginning index, then end index, when present:
//!    `QueryUse(OutOfBounds)` / `QueryUse(IncompatibleType { set_type,
//!    query_type: Timestamp })`;
//! 3. both indices `Some` and equal -> `TimestampWrites(IndicesEqual { idx })`;
//! 4. both indices `None` -> `TimestampWrites(IndicesMissing)`.
//!
//! This is exactly [`crate::query::validate_pass_timestamp_writes`]; its
//! errors are mapped into [`PassQueryError`] as
//! `PassTimestampWritesError::MissingFeatures -> MissingFeatures`,
//! `QueryUse -> QueryUse`, `TimestampWrites -> TimestampWrites`. Pass timestamp
//! writes do **not** require `TIMESTAMP_QUERY_INSIDE_PASSES` (only in-pass
//! `write_timestamp` does), and neither index is type-checked when both are
//! `None` (so a non-timestamp set with no indices reports `IndicesMissing`).
//!
//! Only after validation succeeds are the indices marked used, and only for a
//! render pass; a validation failure marks nothing. In a render pass the
//! marked slots are ordinary used slots: an in-pass `write_timestamp` or
//! `begin_*` on the same set and index later reports
//! `UsedTwiceInsideRenderpass`. In a compute pass the same sequence is allowed
//! (no tracker). Applying writes twice is not an upstream scenario; the mark
//! step ignores already-set flags, so it adds no error.
//!
//! Pass timestamp writes are validated at `begin_render_pass` /
//! `begin_compute_pass` time upstream, i.e. *before* the pass's command loop.
//! Folding that validation into the state constructors keeps the same
//! precedence: a bad pass timestamp write prevents the pass from existing, so
//! no later query command can run. Constructing with
//! `timestamp_writes: None` leaves the state untouched.
//!
//! # Side effects of failing commands (upstream order, preserved)
//!
//! Upstream records commands lazily and aborts the pass encoding on the first
//! error, so the state it leaves behind after an error is never actually
//! observed by a GPU. Because this port is a reusable state machine, the
//! mutations upstream performs before returning an error are modelled
//! exactly:
//!
//! * `OutOfBounds` is checked first and touches neither the used map nor the
//!   active slots.
//! * In a render pass, `validate_query` marks the index used *before* the
//!   type comparison. An `IncompatibleType` failure (from `begin_*` or
//!   `write_timestamp`) therefore leaves that slot marked used; a later
//!   attempt on the same set and index reports `UsedTwiceInsideRenderpass`
//!   (unless it is out of bounds, which is still checked first).
//! * A begin that passes validation against a fresh slot while the matching
//!   active slot is occupied marks the new slot used (render) and then takes
//!   the old active query before returning `AlreadyStarted`. The active slot
//!   is left empty: a following `end_*` reports `AlreadyStopped`, and the old
//!   active query is not restored. (Upstream's `active_query.take()`.)
//! * `UsedTwiceInsideRenderpass`, `IncompatibleType` and `OutOfBounds` leave
//!   an already active query untouched; `end_*` on the wrong kind or with an
//!   empty slot does not touch the other kind's active slot.
//! * `MissingEnd` from `finish` leaves the active slots intact.
//!
//! # Omitted upstream work
//!
//! The following host-dependent parts of upstream are intentionally outside
//! this module; none of them changes the validation order above:
//!
//! * `Device`/`same_device` checks (query set, pass, encoder), `check_is_valid`
//!   at command recording time, destroyed-resource and invalid-resource
//!   errors, `try_raw`/`SnatchGuard`, and the query-set tracker insertions;
//! * `QueryResetMap::reset_queries` (hardware `reset_queries` runs, run
//!   coalescing and the actual resets), `record_query_write` /
//!   `query_set_writes` bitsets (used later for resolve/timestamp
//!   normalization), and the `deferred_query_set_resolves` machinery;
//! * HAL `begin_query`, `end_query`, `write_timestamp` calls; timestamp
//!   normalization; memory initialization; command-buffer splitting; pass
//!   error scopes and labels; encoder open/closed/pass-ended state;
//! * query-set creation feature gates (`TIMESTAMP_QUERY` for timestamp sets,
//!   `PIPELINE_STATISTICS_QUERY` for pipeline-statistics sets, `ZeroCount`,
//!   `TooManyQueries`) — the caller is expected to build its [`QuerySetInfo`]
//!   through [`crate::query::validate_query_set_descriptor`]. The state's
//!   `toggles` are read only by in-pass timestamp writes and pass timestamp
//!   writes;
//! * everything else in a render pass (attachments, pipelines, bind groups,
//!   debug groups, render bundles, `PassEnded`, ...) and in a compute pass
//!   (pipelines, bind groups, dispatches, debug groups, ...);
//! * query resolve (`crate::query::validate_query_resolve`), encoder-level
//!   timestamp writes (`crate::query::validate_encoder_timestamp_write`) and
//!   `QueryUseError::{Device, DestroyedResource}` (not modelled; the port's
//!   [`QueryUseError`] has only the seven validation variants).
//!
//! # Deviations and totalizations
//!
//! * **Identity.** Upstream `Arc<QuerySet>` / `TrackerIndex` identity becomes
//!   the caller-supplied `id` of [`QuerySetRef`]; see above. The used map is
//!   keyed by the full ref.
//! * **Flattened errors.** Upstream reports these through pass-specific error
//!   enums (`RenderPassErrorInner`, `ComputePassErrorInner`, `PassStateError`,
//!   `QueryError`, `PassTimestampWritesError`). The port has one
//!   [`PassQueryError`]: query-use errors stay whole under `QueryUse`,
//!   missing features are `MissingFeatures(QueryFeature)`, the two
//!   index-relationship errors are `TimestampWrites(TimestampWritesError)`,
//!   `MissingOcclusionQuerySet` is kept by its upstream name, and
//!   `OcclusionQueryNotSupportedInComputePass` is port-local.
//! * **In-pass timestamp feature gate.** As described above, the port adds a
//!   `TIMESTAMP_QUERY` check after upstream's `TIMESTAMP_QUERY_INSIDE_PASSES`
//!   check; upstream's in-pass call site reads only the latter and relies on
//!   query-set creation for the former.
//! * **Compute `MissingEnd`.** Preserved upstream quirk: no `MissingEnd` from
//!   compute pass `finish()`.
//! * **Missing occlusion query set.** Upstream reports
//!   `RenderPassErrorInner::MissingOcclusionQuerySet` while executing
//!   `BeginOcclusionQuery`. The port keeps that variant and check. Compute
//!   passes have no occlusion API upstream; calling the render-only methods on
//!   a compute state returns the port-local unsupported error before any
//!   other check.
//! * **Occlusion query-set type at pass creation.** Upstream
//!   `begin_render_pass` (`fill_arc_desc`, render.rs ~2116-2130) rejects a
//!   non-occlusion `occlusion_query_set` before the pass exists;
//!   [`PassQueryState::new_render`] / `new_render_with_timestamp_writes` do
//!   the same and return `QueryUse(IncompatibleType { set_type, query_type:
//!   Occlusion })`. This is why those constructors return `Result` while
//!   [`PassQueryState::new_compute`] is infallible. `begin_occlusion_query`
//!   still performs `validate_query`'s type comparison, matching upstream's
//!   redundant in-pass check.
//! * **Finish timing.** Pass timestamp writes are validated in the
//!   `new_*_with_timestamp_writes` constructors instead of at
//!   `begin_render_pass`/`begin_compute_pass`; this module has no separate
//!   encoder prefix. `finish` is non-consuming and can be called repeatedly.
//! * **No panics on any input.** Every index is bounds-checked before any
//!   tracker access (`QueryUseTracker::mark_used` itself also ignores
//!   out-of-range indices). There is no arithmetic beyond `len`-bounded
//!   counters.
//! * **Unvalidated query sets.** A hand-built [`QuerySetInfo`] (for example
//!   `count: 0`, or a timestamp set while `timestamp_query` is off) is
//!   accepted by the constructors (apart from the occlusion query-set type
//!   check) exactly as upstream would accept the corresponding (impossible)
//!   live object; the command checks then apply their own rules. Use
//!   [`crate::query::validate_query_set_descriptor`] for user descriptors.

use crate::query::{
    validate_pass_timestamp_writes, validate_query_use, PassTimestampWrites,
    PassTimestampWritesError, QueryFeature, QueryFeatureToggles, QuerySetInfo, QueryType,
    QueryUseError, QueryUseTracker, SimplifiedQueryType, TimestampWritesError,
};

/// Which kind of pass a [`PassQueryState`] models.
///
/// Upstream's render and compute passes have different query state: render
/// passes track used query slots in a `QueryResetMap` and have separate active
/// occlusion / pipeline-statistics slots, while compute passes pass
/// `reset_state: None`, track no used slots, and only know pipeline-statistics
/// queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PassKind {
    /// A render pass (`encode_render_pass`).
    Render,
    /// A compute pass (`encode_compute_pass`).
    Compute,
}

/// A query set as seen by a pass: its derived [`QuerySetInfo`] plus a
/// caller-chosen identity.
///
/// Upstream pass state holds `Arc<QuerySet>` handles and keys
/// `QueryResetMap` by the query set's `TrackerIndex`. This crate has no
/// resource tracker, so the caller supplies a stable `id` (for example the
/// tracker index or a counter).
///
/// Two `QuerySetRef` values denote the same query set when both their `id` and
/// `info` compare equal. Distinct query sets must use distinct ids, even when
/// their query type and count match. A given id must always be paired with the
/// same `QuerySetInfo`; if that contract is broken the two refs are tracked as
/// separate used slots instead of panicking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QuerySetRef {
    /// Caller-supplied query-set identity (upstream: the query set's tracker
    /// index).
    pub id: u64,
    /// The validated host-independent facts of the query set (upstream:
    /// `query_set.desc.ty` and `query_set.desc.count`).
    pub info: QuerySetInfo,
}

impl QuerySetRef {
    /// Pair a caller-supplied `id` with a query set's [`QuerySetInfo`].
    pub fn new(id: u64, info: QuerySetInfo) -> Self {
        Self { id, info }
    }

    /// Build a query-set reference from a raw query type and `count`.
    ///
    /// This calls [`QuerySetInfo::new`] and performs no descriptor validation
    /// (no feature or count checks); prefer
    /// [`crate::query::validate_query_set_descriptor`] for user descriptors.
    pub fn from_type_count(id: u64, ty: QueryType, count: u32) -> Self {
        Self {
            id,
            info: QuerySetInfo::new(ty, count),
        }
    }
}

/// The query that is currently active in one of a pass's active slots.
///
/// Upstream stores `(Arc<QuerySet>, u32)` in `active_occlusion_query` /
/// `active_pipeline_statistics_query`. The port keeps the [`QuerySetRef`] and
/// index. Returned by [`PassQueryState::active_occlusion_query`] and
/// [`PassQueryState::active_pipeline_statistics_query`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ActiveQuery {
    /// The query set the active query belongs to.
    pub query_set: QuerySetRef,
    /// The active query's slot index.
    pub query_index: u32,
}

/// Pass timestamp writes plus the query-set identity needed by the
/// render-pass used-query map.
///
/// Mirrors [`crate::query::PassTimestampWrites`] (upstream
/// `PassTimestampWrites<Arc<QuerySet>>`) with the query set represented by a
/// [`QuerySetRef`] instead of a bare [`QuerySetInfo`]. Use
/// [`PassQueryTimestampWrites::as_pass_timestamp_writes`] to obtain the plain
/// value for [`crate::query::validate_pass_timestamp_writes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PassQueryTimestampWrites {
    /// The query set that receives the timestamps.
    pub query_set: QuerySetRef,
    /// Index written before the pass begins, if any.
    pub beginning_of_pass_write_index: Option<u32>,
    /// Index written after the pass ends, if any.
    pub end_of_pass_write_index: Option<u32>,
}

impl PassQueryTimestampWrites {
    /// Build pass timestamp writes for a query-set reference.
    pub fn new(
        query_set: QuerySetRef,
        beginning_of_pass_write_index: Option<u32>,
        end_of_pass_write_index: Option<u32>,
    ) -> Self {
        Self {
            query_set,
            beginning_of_pass_write_index,
            end_of_pass_write_index,
        }
    }

    /// The plain [`crate::query::PassTimestampWrites`] value (identity
    /// dropped) accepted by [`crate::query::validate_pass_timestamp_writes`].
    pub fn as_pass_timestamp_writes(&self) -> PassTimestampWrites {
        PassTimestampWrites {
            query_set: self.query_set.info,
            beginning_of_pass_write_index: self.beginning_of_pass_write_index,
            end_of_pass_write_index: self.end_of_pass_write_index,
        }
    }
}

/// An error from a [`PassQueryState`] command or pass finish.
///
/// Upstream spreads these failures over `RenderPassErrorInner`,
/// `ComputePassErrorInner`, `PassStateError`, `QueryError` and
/// `PassTimestampWritesError`. The port flattens the validation-relevant
/// cases into one enum:
///
/// | `PassQueryError` | upstream source |
/// |---|---|
/// | `QueryUse(QueryUseError)` | `RenderPassErrorInner::QueryUse`, `ComputePassErrorInner::QueryUse`, `QueryError::Use`, `PassTimestampWritesError::QueryUse`, `TimestampWriteError::QueryUse` |
/// | `MissingFeatures(QueryFeature)` | `MissingFeatures` from `pass::write_timestamp` and from `validate_pass_timestamp_writes` |
/// | `TimestampWrites(TimestampWritesError)` | `RenderPassErrorInner::TimestampWrites` / `PassTimestampWritesError::TimestampWrites` |
/// | `MissingOcclusionQuerySet` | `RenderPassErrorInner::MissingOcclusionQuerySet` |
/// | `OcclusionQueryNotSupportedInComputePass` | port-local (upstream computes have no occlusion query API) |
///
/// Device, destroyed-resource and invalid-resource variants are omitted (no
/// host resources). `QueryUseError::{AlreadyStarted, AlreadyStopped,
/// MissingEnd}` — unused by `crate::query` — are produced by this module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PassQueryError {
    /// A query command or a pass-timestamp-write index failed
    /// `QuerySet::validate_query` or the active-query state machine.
    ///
    /// The payload is the unchanged [`QueryUseError`], so it has the same
    /// shape and values as [`crate::query::validate_query_use`] and upstream
    /// `QueryUseError`.
    QueryUse(QueryUseError),
    /// A required query feature is not enabled.
    ///
    /// Produced by in-pass [`PassQueryState::write_timestamp`] (either the
    /// inside-passes gate or the port's `timestamp_query` dependency re-check)
    /// and by pass timestamp writes (`timestamp_query`).
    MissingFeatures(QueryFeature),
    /// Beginning/end index relationship error from pass timestamp writes.
    TimestampWrites(TimestampWritesError),
    /// `begin_occlusion_query` was recorded on a render pass that was not
    /// given an occlusion query set (`RenderPassErrorInner::MissingOcclusionQuerySet`).
    MissingOcclusionQuerySet,
    /// Port-local: `begin_occlusion_query` / `end_occlusion_query` called on
    /// a compute pass. Upstream compute passes have no such methods (it is a
    /// type-level absence there).
    OcclusionQueryNotSupportedInComputePass,
}

/// Per-query-set usage flags for one render pass.
///
/// Upstream `QueryResetMap` maps a query set's tracker index to
/// `(Vec<bool>, Arc<QuerySet>)`. The port keeps the [`QuerySetRef`] (the map
/// key) and a [`QueryUseTracker`] (the flags). Entries are created lazily on
/// the first in-bounds use, before the type comparison, exactly like
/// `QueryResetMap::use_query_set`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct UsedQuerySet {
    query_set: QuerySetRef,
    tracker: QueryUseTracker,
}

/// The host-independent query state of one render or compute pass.
///
/// Create it with [`PassQueryState::new_render`] /
/// [`PassQueryState::new_compute`] (or the `*_with_timestamp_writes`
/// constructors), feed commands in recording order, then call
/// [`PassQueryState::finish`]. See the module documentation for the full
/// upstream check orders and the exact state left behind after errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassQueryState {
    kind: PassKind,
    toggles: QueryFeatureToggles,
    /// The render pass's optional occlusion query set (upstream
    /// `occlusion_query_set` passed to `begin_render_pass`).
    occlusion_query_set: Option<QuerySetRef>,
    /// Per-render-pass used-query map (upstream `pending_query_resets`).
    /// Always empty for compute passes.
    used: Vec<UsedQuerySet>,
    /// Upstream `active_occlusion_query` (render passes only).
    active_occlusion_query: Option<ActiveQuery>,
    /// Upstream `active_pipeline_statistics_query` (render) / `active_query`
    /// (compute).
    active_pipeline_statistics_query: Option<ActiveQuery>,
}

impl PassQueryState {
    /// Start a render-pass query state.
    ///
    /// `occlusion_query_set` is the pass's optional occlusion query set
    /// (upstream `RenderPassDescriptor::occlusion_query_set`). It is used by
    /// [`PassQueryState::begin_occlusion_query`]; `None` there yields
    /// [`PassQueryError::MissingOcclusionQuerySet`].
    ///
    /// Upstream `begin_render_pass` (`fill_arc_desc`, render.rs ~2116-2130)
    /// requires a supplied occlusion query set to have query type `Occlusion`
    /// and returns `QueryUse(IncompatibleType { set_type, query_type:
    /// Occlusion })` otherwise. This constructor performs the same check and
    /// therefore returns `Result`; `None` is always accepted. `check_is_valid`
    /// and `same_device` are omitted.
    ///
    /// No pass timestamp writes are applied; use
    /// [`PassQueryState::new_render_with_timestamp_writes`] or
    /// [`PassQueryState::apply_pass_timestamp_writes`] for those.
    pub fn new_render(
        toggles: QueryFeatureToggles,
        occlusion_query_set: Option<QuerySetRef>,
    ) -> Result<Self, PassQueryError> {
        let state = Self::new_render_unchecked(toggles, occlusion_query_set);
        match state.validate_occlusion_query_set() {
            Ok(()) => Ok(state),
            Err(error) => Err(error),
        }
    }

    /// Start a compute-pass query state.
    ///
    /// Compute passes have no occlusion query set and no used-query map: every
    /// upstream compute query call passes `reset_state: None`. No pass
    /// timestamp writes are applied; use
    /// [`PassQueryState::new_compute_with_timestamp_writes`] or
    /// [`PassQueryState::apply_pass_timestamp_writes`] for those.
    pub fn new_compute(toggles: QueryFeatureToggles) -> Self {
        Self {
            kind: PassKind::Compute,
            toggles,
            occlusion_query_set: None,
            used: Vec::new(),
            active_occlusion_query: None,
            active_pipeline_statistics_query: None,
        }
    }

    /// Start a render-pass query state and apply optional pass timestamp
    /// writes.
    ///
    /// Upstream `fill_arc_desc` (render.rs ~2109-2133) validates pass timestamp
    /// writes and then the occlusion query set's type, in that order. This
    /// constructor does the same:
    ///
    /// 1. if `timestamp_writes` is `Some`, validate it and (render only) mark
    ///    its beginning/end slots used, matching `RenderPassInfo::start`;
    /// 2. if `occlusion_query_set` is `Some`, require query type `Occlusion`.
    ///
    /// A validation error means the pass cannot be created (the returned
    /// `Err` carries the first error; no state escapes). If the timestamp
    /// writes are invalid *and* the occlusion query set has the wrong type,
    /// the timestamp-write error wins, matching upstream's check order.
    pub fn new_render_with_timestamp_writes(
        toggles: QueryFeatureToggles,
        occlusion_query_set: Option<QuerySetRef>,
        timestamp_writes: Option<PassQueryTimestampWrites>,
    ) -> Result<Self, PassQueryError> {
        // `new_render_unchecked` skips occlusion-set validation for now so the
        // timestamp-write check can run first, like fill_arc_desc.
        let mut state = Self::new_render_unchecked(toggles, occlusion_query_set);
        match timestamp_writes {
            Some(writes) => {
                match state.apply_pass_timestamp_writes(&writes) {
                    Ok(()) => {}
                    Err(error) => return Err(error),
                }
            }
            None => {}
        }
        match state.validate_occlusion_query_set() {
            Ok(()) => Ok(state),
            Err(error) => Err(error),
        }
    }

    /// Start a compute-pass query state and apply optional pass timestamp
    /// writes.
    ///
    /// Equivalent to [`PassQueryState::new_compute`] followed by
    /// [`PassQueryState::apply_pass_timestamp_writes`] when `timestamp_writes`
    /// is `Some`. Compute pass timestamp writes are validated but mark no
    /// used slots (upstream passes `None` as the reset state there).
    pub fn new_compute_with_timestamp_writes(
        toggles: QueryFeatureToggles,
        timestamp_writes: Option<PassQueryTimestampWrites>,
    ) -> Result<Self, PassQueryError> {
        let mut state = Self::new_compute(toggles);
        match timestamp_writes {
            Some(writes) => match state.apply_pass_timestamp_writes(&writes) {
                Ok(()) => Ok(state),
                Err(error) => Err(error),
            },
            None => Ok(state),
        }
    }

    /// Build a render state without validating the occlusion query set's
    /// type.
    ///
    /// Used internally so [`PassQueryState::new_render_with_timestamp_writes`]
    /// can run the timestamp-write validation before the occlusion-set type
    /// check, matching `fill_arc_desc`. Every public constructor validates
    /// before returning.
    fn new_render_unchecked(
        toggles: QueryFeatureToggles,
        occlusion_query_set: Option<QuerySetRef>,
    ) -> Self {
        Self {
            kind: PassKind::Render,
            toggles,
            occlusion_query_set,
            used: Vec::new(),
            active_occlusion_query: None,
            active_pipeline_statistics_query: None,
        }
    }

    /// The kind of pass this state models.
    pub fn kind(&self) -> PassKind {
        self.kind
    }

    /// The feature toggles supplied at construction.
    pub fn toggles(&self) -> QueryFeatureToggles {
        self.toggles
    }

    /// The render pass's occlusion query set, if one was attached.
    pub fn occlusion_query_set(&self) -> Option<QuerySetRef> {
        self.occlusion_query_set
    }

    /// The currently active occlusion query, if any.
    ///
    /// Always `None` for compute passes.
    pub fn active_occlusion_query(&self) -> Option<ActiveQuery> {
        self.active_occlusion_query
    }

    /// The currently active pipeline-statistics query, if any.
    ///
    /// For a compute pass this is upstream's single `active_query` slot.
    pub fn active_pipeline_statistics_query(&self) -> Option<ActiveQuery> {
        self.active_pipeline_statistics_query
    }

    /// `true` when either active-query slot is occupied.
    pub fn has_active_query(&self) -> bool {
        self.active_occlusion_query.is_some()
            || self.active_pipeline_statistics_query.is_some()
    }

    /// `true` when `query_index` is marked used for `query_set` in this render
    /// pass's reset map. Always `false` for compute passes and for sets that
    /// have never been touched.
    pub fn is_query_used(&self, query_set: &QuerySetRef, query_index: u32) -> bool {
        match self.used_entry_index(query_set) {
            Some(position) => self.used[position].tracker.is_used(query_index),
            None => false,
        }
    }

    /// Number of distinct query sets with a reset-map entry in this pass.
    ///
    /// An entry is created on the first in-bounds query use, even when the
    /// following type check fails (upstream `QueryResetMap::use_query_set` runs
    /// before the type comparison). Always `0` for compute passes and for a
    /// pass on which no query command was attempted.
    pub fn used_query_set_count(&self) -> u32 {
        self.used.len() as u32
    }

    /// Number of slots marked used for `query_set` in this pass.
    pub fn used_query_count(&self, query_set: &QuerySetRef) -> u32 {
        match self.used_entry_index(query_set) {
            Some(position) => {
                let tracker = &self.used[position].tracker;
                let mut count = 0u32;
                let mut index = 0u32;
                while index < tracker.len() {
                    if tracker.is_used(index) {
                        count += 1;
                    }
                    index += 1;
                }
                count
            }
            None => 0,
        }
    }

    /// Record an in-pass timestamp write (`RenderPass::write_timestamp` /
    /// `ComputePass::write_timestamp`).
    ///
    /// Upstream `pass::write_timestamp` runs for both pass kinds:
    ///
    /// 1. `TIMESTAMP_QUERY_INSIDE_PASSES` missing ->
    ///    `MissingFeatures(TimestampQueryInsidePasses)`;
    /// 2. (port addition, see module docs) `TIMESTAMP_QUERY` missing ->
    ///    `MissingFeatures(TimestampQuery)`;
    /// 3. `validate_query(Timestamp, query_index, reset_state)`:
    ///    `OutOfBounds` first, then — in a render pass only — a used-slot check
    ///    (`UsedTwiceInsideRenderpass`), then `IncompatibleType`.
    ///
    /// On success the slot is marked used in a render pass (the mark happens
    /// before the type comparison, so an `IncompatibleType` failure also leaves
    /// it marked). Compute passes mark nothing.
    pub fn write_timestamp(
        &mut self,
        query_set: &QuerySetRef,
        query_index: u32,
    ) -> Result<(), PassQueryError> {
        // pass::write_timestamp -> device.require_features(TIMESTAMP_QUERY_INSIDE_PASSES)
        if !self
            .toggles
            .contains(QueryFeature::TimestampQueryInsidePasses)
        {
            return Err(PassQueryError::MissingFeatures(
                QueryFeature::TimestampQueryInsidePasses,
            ));
        }
        // Port addition: TIMESTAMP_QUERY_INSIDE_PASSES is documented to
        // require TIMESTAMP_QUERY; QuerySetInfo may be unvalidated here.
        if !self.toggles.contains(QueryFeature::TimestampQuery) {
            return Err(PassQueryError::MissingFeatures(
                QueryFeature::TimestampQuery,
            ));
        }

        let track_used = self.kind == PassKind::Render;
        match self.validate_query_in_pass(
            query_set,
            SimplifiedQueryType::Timestamp,
            query_index,
            track_used,
        ) {
            Ok(()) => Ok(()),
            Err(error) => Err(PassQueryError::QueryUse(error)),
        }
    }

    /// Record `RenderPass::begin_occlusion_query(query_index)`.
    ///
    /// Render passes only. Upstream render.rs ~2575-2593 and query.rs
    /// ~319-353, in order:
    ///
    /// 1. no occlusion query set attached to the pass ->
    ///    `MissingOcclusionQuerySet`;
    /// 2. `validate_query(Occlusion, index, used map)`: `OutOfBounds`, then
    ///    `UsedTwiceInsideRenderpass`, then `IncompatibleType` (upstream's
    ///    defensive type comparison; a state built by
    ///    [`PassQueryState::new_render`] cannot reach it because the
    ///    constructor already rejected a non-occlusion set, just like
    ///    `begin_render_pass` does);
    /// 3. an already active occlusion query is taken (cleared) and
    ///    `AlreadyStarted { active_query_index, new_query_index }` is returned;
    /// 4. otherwise the occlusion slot becomes active.
    ///
    /// Compute passes return
    /// [`PassQueryError::OcclusionQueryNotSupportedInComputePass`].
    pub fn begin_occlusion_query(&mut self, query_index: u32) -> Result<(), PassQueryError> {
        if self.kind != PassKind::Render {
            return Err(PassQueryError::OcclusionQueryNotSupportedInComputePass);
        }
        let query_set = match self.occlusion_query_set {
            Some(query_set) => query_set,
            None => return Err(PassQueryError::MissingOcclusionQuerySet),
        };
        match self.validate_query_in_pass(
            &query_set,
            SimplifiedQueryType::Occlusion,
            query_index,
            true,
        ) {
            Ok(()) => {}
            Err(error) => return Err(PassQueryError::QueryUse(error)),
        }
        // Upstream: `if let Some((_old, old_idx)) = active_query.take() { ... }`.
        // The old active query is cleared before AlreadyStarted is returned.
        match self.active_occlusion_query {
            Some(active) => {
                self.active_occlusion_query = None;
                Err(PassQueryError::QueryUse(QueryUseError::AlreadyStarted {
                    active_query_index: active.query_index,
                    new_query_index: query_index,
                }))
            }
            None => {
                self.active_occlusion_query = Some(ActiveQuery {
                    query_set,
                    query_index,
                });
                Ok(())
            }
        }
    }

    /// Record `RenderPass::end_occlusion_query()`.
    ///
    /// Takes the active occlusion query and succeeds, or returns
    /// `QueryUse(AlreadyStopped)` when the occlusion slot is empty. The
    /// pipeline-statistics slot is untouched. Compute passes return
    /// [`PassQueryError::OcclusionQueryNotSupportedInComputePass`].
    pub fn end_occlusion_query(&mut self) -> Result<(), PassQueryError> {
        if self.kind != PassKind::Render {
            return Err(PassQueryError::OcclusionQueryNotSupportedInComputePass);
        }
        match self.active_occlusion_query {
            Some(_) => {
                self.active_occlusion_query = None;
                Ok(())
            }
            None => Err(PassQueryError::QueryUse(QueryUseError::AlreadyStopped)),
        }
    }

    /// Record `begin_pipeline_statistics_query(query_set, query_index)`.
    ///
    /// Upstream query.rs ~370-411:
    ///
    /// 1. `validate_query(PipelineStatistics, index, reset_state)`:
    ///    `OutOfBounds` first; in a render pass `UsedTwiceInsideRenderpass`
    ///    second; then `IncompatibleType`;
    /// 2. an already active pipeline-statistics query is taken (cleared) and
    ///    `AlreadyStarted { active_query_index, new_query_index }` is returned;
    /// 3. otherwise the pipeline-statistics slot becomes active.
    ///
    /// Compute passes use `reset_state: None`: no used flags are read or
    /// written, so the same slot can be reused. A pipeline-statistics query set
    /// whose [`crate::query::PipelineStatisticsTypes`] bits are empty is valid.
    pub fn begin_pipeline_statistics_query(
        &mut self,
        query_set: &QuerySetRef,
        query_index: u32,
    ) -> Result<(), PassQueryError> {
        let track_used = self.kind == PassKind::Render;
        match self.validate_query_in_pass(
            query_set,
            SimplifiedQueryType::PipelineStatistics,
            query_index,
            track_used,
        ) {
            Ok(()) => {}
            Err(error) => return Err(PassQueryError::QueryUse(error)),
        }
        match self.active_pipeline_statistics_query {
            Some(active) => {
                self.active_pipeline_statistics_query = None;
                Err(PassQueryError::QueryUse(QueryUseError::AlreadyStarted {
                    active_query_index: active.query_index,
                    new_query_index: query_index,
                }))
            }
            None => {
                self.active_pipeline_statistics_query = Some(ActiveQuery {
                    query_set: *query_set,
                    query_index,
                });
                Ok(())
            }
        }
    }

    /// Record `end_pipeline_statistics_query()`.
    ///
    /// Render: takes `active_pipeline_statistics_query`; compute: takes its
    /// single `active_query`. Succeeds when a query was active, otherwise
    /// returns `QueryUse(AlreadyStopped)`. The occlusion slot is untouched.
    pub fn end_pipeline_statistics_query(&mut self) -> Result<(), PassQueryError> {
        match self.active_pipeline_statistics_query {
            Some(_) => {
                self.active_pipeline_statistics_query = None;
                Ok(())
            }
            None => Err(PassQueryError::QueryUse(QueryUseError::AlreadyStopped)),
        }
    }

    /// Run the end-of-pass query checks (`encode_render_pass` /
    /// `encode_compute_pass` finish).
    ///
    /// Render pass, upstream order (render.rs ~2656-2672):
    ///
    /// 1. active occlusion query -> `QueryUse(MissingEnd { query_type:
    ///    Occlusion })`;
    /// 2. active pipeline-statistics query -> `QueryUse(MissingEnd {
    ///    query_type: PipelineStatistics })`;
    /// 3. otherwise `Ok(())`.
    ///
    /// Compute pass: pinned upstream has no `MissingEnd` check, so this
    /// returns `Ok(())` even with an active pipeline-statistics query (the
    /// active query remains visible through
    /// [`PassQueryState::active_pipeline_statistics_query`]). See the module
    /// documentation.
    ///
    /// `finish` does not clear or consume the state.
    pub fn finish(&mut self) -> Result<(), PassQueryError> {
        if self.kind == PassKind::Render {
            if self.active_occlusion_query.is_some() {
                return Err(PassQueryError::QueryUse(QueryUseError::MissingEnd {
                    query_type: SimplifiedQueryType::Occlusion,
                }));
            }
            if self.active_pipeline_statistics_query.is_some() {
                return Err(PassQueryError::QueryUse(QueryUseError::MissingEnd {
                    query_type: SimplifiedQueryType::PipelineStatistics,
                }));
            }
        }
        Ok(())
    }

    /// Validate pass timestamp writes and, for a render pass, mark their
    /// beginning/end slots used.
    ///
    /// Runs [`crate::query::validate_pass_timestamp_writes`] with the state's
    /// toggles and maps its error into [`PassQueryError`] (see module docs for
    /// the mapping). On success, a render pass marks both present indices used
    /// (beginning then end), mirroring `RenderPassInfo::start`; a compute pass
    /// marks nothing. A validation failure leaves the state unchanged.
    ///
    /// Upstream runs this once at pass start; calling it again only re-runs
    /// the validation and ignores already-set used flags.
    pub fn apply_pass_timestamp_writes(
        &mut self,
        timestamp_writes: &PassQueryTimestampWrites,
    ) -> Result<(), PassQueryError> {
        let plain = timestamp_writes.as_pass_timestamp_writes();
        match validate_pass_timestamp_writes(&plain, self.toggles) {
            Ok(()) => {}
            Err(error) => return Err(map_pass_timestamp_writes_error(error)),
        }
        if self.kind == PassKind::Render {
            match timestamp_writes.beginning_of_pass_write_index {
                Some(index) => {
                    self.mark_used(&timestamp_writes.query_set, index);
                }
                None => {}
            }
            match timestamp_writes.end_of_pass_write_index {
                Some(index) => {
                    self.mark_used(&timestamp_writes.query_set, index);
                }
                None => {}
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------

    /// Port of `fill_arc_desc`'s occlusion-query-set type check (render.rs
    /// ~2116-2130): a supplied set must have query type `Occlusion`.
    ///
    /// Upstream constructs `QueryUseError::IncompatibleType` with
    /// `set_type: occlusion_query_set.desc.ty.into()` and `query_type:
    /// SimplifiedQueryType::Occlusion`.
    fn validate_occlusion_query_set(&self) -> Result<(), PassQueryError> {
        match self.occlusion_query_set {
            Some(query_set) => {
                let set_type = SimplifiedQueryType::from(query_set.info.ty);
                if set_type != SimplifiedQueryType::Occlusion {
                    return Err(PassQueryError::QueryUse(
                        QueryUseError::IncompatibleType {
                            set_type,
                            query_type: SimplifiedQueryType::Occlusion,
                        },
                    ));
                }
                Ok(())
            }
            None => Ok(()),
        }
    }

    /// Position of `query_set`'s entry in the used-query map, if present.
    fn used_entry_index(&self, query_set: &QuerySetRef) -> Option<usize> {
        let mut index = 0usize;
        while index < self.used.len() {
            if self.used[index].query_set == *query_set {
                return Some(index);
            }
            index += 1;
        }
        None
    }

    /// Mark `query_index` used for `query_set` without reporting whether it
    /// was already used (upstream `QueryResetMap::use_query_set`'s boolean is
    /// ignored by `RenderPassInfo::start`).
    fn mark_used(&mut self, query_set: &QuerySetRef, query_index: u32) {
        match self.used_entry_index(query_set) {
            Some(position) => {
                self.used[position].tracker.mark_used(query_index);
            }
            None => {
                let mut tracker = QueryUseTracker::new(query_set.info.count);
                tracker.mark_used(query_index);
                self.used.push(UsedQuerySet {
                    query_set: *query_set,
                    tracker,
                });
            }
        }
    }

    /// Port of `QuerySet::validate_query` for this pass.
    ///
    /// With `track_used = true` (render pass) this mirrors
    /// `validate_query(type, index, Some(&mut map))`:
    ///
    /// 1. bounds check first, *without* creating a map entry (upstream returns
    ///    before `use_query_set`);
    /// 2. create/lookup the per-set tracker, then call
    ///    [`validate_query_use`] with it — marking the slot and returning
    ///    `UsedTwiceInsideRenderpass` before the type comparison, and keeping
    ///    the mark if the type comparison fails.
    ///
    /// With `track_used = false` (compute pass) this is
    /// `validate_query(type, index, None)`: bounds, then type.
    fn validate_query_in_pass(
        &mut self,
        query_set: &QuerySetRef,
        query_type: SimplifiedQueryType,
        query_index: u32,
        track_used: bool,
    ) -> Result<(), QueryUseError> {
        if !track_used {
            return validate_query_use(&query_set.info, query_type, query_index, None);
        }

        // Upstream `QuerySet::validate_query`: "NOTE: Further code assumes the
        // index is good, so do this first." An out-of-bounds use never touches
        // the reset map, so do not create an entry for it here either.
        if query_index >= query_set.info.count {
            return Err(QueryUseError::OutOfBounds {
                query_index,
                query_set_size: query_set.info.count,
            });
        }

        // `QueryResetMap::use_query_set` creates the entry (sized to the
        // query set's count) on first use, before the type check.
        let position = match self.used_entry_index(query_set) {
            Some(position) => position,
            None => {
                let position = self.used.len();
                self.used.push(UsedQuerySet {
                    query_set: *query_set,
                    tracker: QueryUseTracker::new(query_set.info.count),
                });
                position
            }
        };
        validate_query_use(
            &query_set.info,
            query_type,
            query_index,
            Some(&mut self.used[position].tracker),
        )
    }
}

/// Map a [`PassTimestampWritesError`] (from `crate::query`) into the flattened
/// [`PassQueryError`].
fn map_pass_timestamp_writes_error(error: PassTimestampWritesError) -> PassQueryError {
    match error {
        PassTimestampWritesError::MissingFeatures(feature) => {
            PassQueryError::MissingFeatures(feature)
        }
        PassTimestampWritesError::QueryUse(use_error) => PassQueryError::QueryUse(use_error),
        PassTimestampWritesError::TimestampWrites(writes_error) => {
            PassQueryError::TimestampWrites(writes_error)
        }
    }
}
