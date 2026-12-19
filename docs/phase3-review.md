# Phase-3 batch independent review — pipeline layout, queries, command state, attachment overlap, Render Lab/Chinese README state

Auditor: independent reviewer (`auditor`), 2026-12-20 01:57–02:16 CST.
Task: shared `task-39`. Write scope: this file and `tests/phase3_audit.rs` only (no `src/`
edits; no owner tests/docs modified by the auditor).

Upstream is pinned at wgpu commit `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`.
New / relevant `/tmp/wgpu-src/` excerpts: `wgpu-core/src/device/resource.rs`
(`create_pipeline_layout_impl` 4382–4493; `create_query_set_inner` 5645–5690;
`Buffer::resolve_binding_size` 714–750 and
`resolve_vertex_or_index_binding_range` 760–778),
`wgpu-core/src/binding_model.rs` (`CreatePipelineLayoutError` 1389–1435,
`PipelineLayoutDescriptor` 1476–1512, `BindingTypeMaxCountValidator` etc.),
`wgpu-core/src/command/query.rs` (newly fetched: `SimplifiedQueryType`, `QueryResetMap`,
`QueryUseError`, `ResolveError`, `QuerySet::validate_query`, `write_timestamp`,
`resolve_query_set`), `wgpu-core/src/command/mod.rs` (newly fetched:
`validate_pass_timestamp_writes` 971–1025, `TimestampWritesError` 1771–1789),
`wgpu-core/src/command/render.rs` (`IndexState` 409–429, `VertexLimits` 431–545,
`set_index_buffer` 2814–2868, `set_vertex_buffer` 2870–2907, `draw` 3065–3099,
`draw_indexed` 3101–3149, `multi_draw_indirect` 3201–3395,
`multi_draw_indirect_count` 3397–3537, `check_attachment_overlap` 1545–1585),
`wgpu-core/src/command/compute.rs` (`dispatch_workgroups` 944–972,
`dispatch_workgroups_indirect` 974–1060), `wgpu-core/src/resource.rs`
(`CreateQuerySetError` 3389–3409), and `wgpu-types/src/lib.rs` (query constants,
`QueryType`, `PipelineStatisticsTypes`).

Reviewed snapshot (phase-3 batch; `src/` unchanged through the audit):

| file | bytes | lines | SHA-256 (first 16) |
|---|---|---|---|
| `src/pipeline_layout.rs` (new) | 28387 | 618 | `933e9d79e0cbfaf0` |
| `src/query.rs` (new) | 51916 | 1244 | `11fd671523aac0e9` |
| `src/command.rs` (new) | 63601 | 1567 | `dbb6961ae1ecea04` |
| `src/attachment_overlap.rs` (new) | 32152 | 732 | `3c4ff161b0b2af87` |
| `tests/pipeline_layout_tests.rs` (new) | 70015 | 1944 | `6db2f034d956cb3c` |
| `tests/query_tests.rs` (new) | 97489 | 2925 | `4596127967ee9ab7` |
| `tests/command_tests.rs` (new) | 104031 | 3149 | `249abff554d7bec0` |
| `tests/attachment_overlap_tests.rs` (new) | 49026 | 1504 | `897439b8872a88ea` |
| `tests/phase3_audit.rs` (new, auditor) | 69170 | 1928 | `262e220643184253` |
| `tools/rattle-smoke/src/main.rs` (extended) | 18890 | 598 | `7aa424b97f60462b` |
| `src/` tree hash | — | 25 `.rs` = 23 modules + lib + tests | `a77dc59b…` |
| smoke tree (`tools/rattle-smoke/src`) | — | 1 file, 598 lines | `fc070fd5…` |

`src/` tree hash: `a77dc59b07ab942595a9cb486ca6f02bf09cce74b5d110c07440549c06753a7c`
(unchanged before/after the audit). 23 modules exported from `src/lib.rs`; 25 `.rs`
files incl. `lib.rs` and `tests.rs`.

---

## 1. Executive summary

* **No functional accept/reject, ordering or payload defect was found in the four new
  modules.** `attachment_overlap.rs` (render-pass subresource overlap; closes phase-2
  F2), `pipeline_layout.rs` (pipeline-layout descriptor validation), `query.rs`
  (query-set, query-use, pass/encoder timestamps, query resolve) and `command.rs`
  (index/vertex buffer binding, draw/draw_indexed, indirect draws, dispatch) were
  compared against the pinned upstream sources in order and exercised with independent
  probes.
* **Phase-2 F2 is closed — via caller-supplied identities, with `pass.rs` untouched.**
  `validate_color_attachment_overlaps` reproduces upstream's exact coverage (color
  views + resolve targets; depth-stencil excluded; slot order, color before resolve;
  D2 base layer, D2Array ascending layers, D3 depth slice in one shared
  `(texture_id, mip, layer)` key space) and adds `first_location`. The convenience
  `validate_render_pass_attachment_overlaps` also inserts the depth-stencil identity
  (visited first) — a documented **port addition** (upstream never adds depth to
  `attachment_set`; this helper is stricter than upstream). `validate_render_pass`
  itself still does not check overlap; callers must invoke the helper at the right
  point in the pass error order (documented).
* **Ordering verified with independent probes** (7 tests, 6 fixed groups + 1 random
  naive-set model over 1500 identity lists):
  * pipeline layout: TooManyGroups → MissingFeatures(IMMEDIATES) → ImmediateRangeTooLarge
    → MisalignedImmediateSize → merge all `Some` layouts → count validate;
    merge-before-validate; ray-tracing buckets dropped by `merge` (upstream quirk);
    binding arrays feed only array counters; filtered layouts/vertex-stage count.
  * query: feature → zero count → too-many; use bounds → tracker mark (kept on type
    error) → type; pass timestamp writes feature → beginning index → end index →
    equal → missing; encoder timestamp requires `TIMESTAMP_QUERY_INSIDE_ENCODERS`
    (not `TIMESTAMP_QUERY`); resolve offset alignment → usage → query overrun → stride
    → u64 buffer range (overflow → BufferOverrun); stride recomputed from `ty`.
  * command: set_index usage → alignment → range → limit; set_vertex slot → usage →
    alignment → range, unbind offset → size; draw vertex → instance; draw_indexed
    index → instance → base_vertex capability (and **no** vertex-limit check, as
    upstream); indirect downlevel → usage → alignment → bounds (count `0` still
    checks); multi-draw count capability → downlevel → indirect usage → count usage →
    alignment → indirect bounds (`count: 1` payload) → count-buffer bounds; dispatch
    per-dimension limit; indirect dispatch 12-byte bound.
  * overlap: D2/D2Array/D3 key enumeration, ascending layer order, shared D3/D2 key
    space, color→resolve in slot order, `first_location`, invalid identities
    (`MissingDepthSlice`, `DepthSliceLimit`, `UnsupportedDimension`, empty/overflowing
    array range), depth-inclusive helper vs exact-upstream color helper.
* **Tests:** `cargo test --locked` → **1181 passed, 0 failed, 3 ignored doc-tests, 0
  warnings** before the auditor file; **1188 passed** with the 7 audit tests (same 3
  ignored, 0 warnings). New owner suites: `pipeline_layout_tests` 49, `query_tests` 35,
  `command_tests` 59, `attachment_overlap_tests` 70 (= 213). Existing 968 unchanged.
* **Rattle evidence (phase 3) is fresh and verified** (§9): stage-1 full rebuild
  **52 s** (wgpu_rattle 46 s + smoke 3 s; 31 artifacts, `SHA256SUMS` 31/31 OK), smoke
  ELF **717 096 B SHA `287ebce4…`** BuildID `a55f8f8f1ab99bff` (auditor qemu exit 0);
  `--proved` **exit 0 in 400 s** (host `real 6m40.023s`), proved ELF **383 480 B SHA
  `e916271e…`** BuildID `b300c01dfa6824f6` (auditor qemu exit 0); proof crate 24 files
  `3bb27cb8…`, `main.rs` **20 725 B** (the smoke main is 18 890 B; the proof main is
  20 725 B) regenerated exactly, 23 modules byte-identical to `src/`; theorem
  111 437 360 B (`6c00a31c…`) names every new validator; proof ELF has **117
  `proof_wgpu::` symbols** (+17) — **partial reachability**: smoke executes the
  pipeline-layout, query-set/resolve, dispatch, set-vertex and color-overlap roots;
  query-use/timestamp, draw/draw_indexed, indirect draws, set_index_buffer,
  dispatch-indirect and the depth-inclusive render-pass overlap wrapper are
  theorem-only, not executed by qemu (§9.3, F9).
* **Docs state (F1):** refreshed by the lead 02:05–02:07 to the phase-3 snapshot — README.md, README.zh-CN.md, index, demo, verification-plan, roadmap, local-rattle and proof README all verified (1 188 tests, 23 modules, 383 480 B / `e916271e…`, 400 s / 6m40.023s, 24-file crate, main 20 725 B; links and index static checks pass). All refreshed pages verified, including `docs/screenshot.png` (02:07:16; inspected: 1188 / 400 s / 383,480 B / `e916271e…` + Render Lab). Still stale (doc only): `src/lib.rs`'s crate-doc bullet list (8 of 23 modules).

---

## 2. Scope and method

* Read the four new modules in full (headers, types, error enums, validators) and the
  owner tests (names + key assertions), then compared rules in order with the pinned
  upstream functions named above: first failing check wins; payload fields and
  variants compared.
* `attachment_overlap.rs`: verified the key tuple, enumeration per dimension,
  traversal/insertion order, shared key space and error payload against upstream
  `check_attachment_overlap`; checked the two deviations (depth-stencil inclusion in
  the render-pass helper; totalizations/payload). Ran a naive-set reference model over
  1500 pseudo-random identity lists (D2/D2Array/D3/D1/Cube; duplicates forced in every
  third trial) and compared result-for-result with `validate_attachment_overlaps`.
* `pipeline_layout.rs`: compared with `create_pipeline_layout_impl` and
  `CreatePipelineLayoutError`; verified immediate-order, merge semantics (reusing the
  audited `BindingTypeMaxCountValidator`), the filtered layout list and the
  vertex-stage count. Owner tests already exercise a broad limit matrix; the auditor
  added ordering/quirk probes.
* `query.rs`: compared every validator with `create_query_set_inner`,
  `QuerySet::validate_query`, `validate_pass_timestamp_writes`, encoder
  `write_timestamp`, and `resolve_query_set`; checked constants/bits against
  `wgpu-types`; independent boundary/overflow probes.
* `command.rs`: compared `set_index_buffer`, `set_vertex_buffer`, `draw`,
  `draw_indexed`, `multi_draw_indirect`, `multi_draw_indirect_count`,
  `dispatch_workgroups`, `dispatch_workgroups_indirect`, `VertexLimits`, `IndexState`
  and `resolve_vertex_or_index_binding_range`; independent ordering/boundary probes.
* Auditor tests live only in `tests/phase3_audit.rs`; `src/` was not edited. The
  Render Lab and `format_features.rs` were not re-audited (unchanged from phase 2, see
  `docs/phase2-review.md`).

---

## 3. `src/attachment_overlap.rs` — closes phase-2 F2

Upstream `RenderPassInfo::start` keeps `attachment_set: FastHashSet<(TrackerIndex, u32,
u32)>` and calls `check_attachment_overlap` for each `Some` color view (with its
`depth_slice`) and each `Some` resolve target (with `None`). The port replaces
`TrackerIndex` with a caller-supplied `texture_id: u64` (`AttachmentIdentity`) and the
set with a linear `Vec` scan.

| rule | upstream | port |
|---|---|---|
| key | `(tracker index, base_mip_level, slice)` | `(texture_id, base_mip_level, depth_or_array_layer)`; only `texture_id` equality matters |
| D2 | `insert(base_array_layer)` | same; ignores `array_layer_count`, `depth_slice` |
| D2Array | iterate `selector.layers` (ascending) | `base_array_layer .. base+count`, ascending; layer 0 count errors totalized |
| D3 | `insert(depth_slice.unwrap())` | `depth_slice` required & `< mip_depth_or_array_layers`; else `MissingDepthSlice` / `DepthSliceLimit` (upstream panics on `None` for D3 resolve targets) |
| other dims | `unreachable!()` | `UnsupportedDimension` (D1/Cube/CubeArray) |
| duplicate | `SubresourceOverlap { view: ident, mip_level, depth_or_array_layer }` (current view) | `SubresourceOverlap { texture_id, mip_level, depth_or_array_layer, location, first_location }` |
| coverage | color views + resolve targets; **depth-stencil never inserted** | `validate_color_attachment_overlaps` = exact upstream set/order; `validate_render_pass_attachment_overlaps` additionally inserts depth (port addition, stricter) |
| traversal | per slot ascending: color, then resolve | `append_color_entries`; `Some` resolve visited even when the color slot is `None`/shorter (port totalization) |
| error order | per-dimension insert order | full identity enumerated first (`InvalidIdentity` before any keys inserted); then per-key insertion in ascending layer order; first collision returned |

Auditor probes (all pass): same key / different texture / different mip / different
layer; D2Array partial overlap (earlier `base 2 count 3` vs current `base 4 count 2` →
layer 4); reverse D2→D2Array collision at first colliding layer; D3 slice colliding
with D2 layer in the shared key space; D2 ignoring a stray `depth_slice`; all five
invalid-identity variants and payloads; resolve(slot 0) before color(slot 1); same-slot
color before resolve; resolve slice longer than color slice; color helper excluding
depth (upstream) vs render-pass helper rejecting depth/color aliasing with
`first_location: Depth`; and the 1500-trial random model (all three outcome kinds hit).

**F2 closure caveat:** `validate_render_pass` is untouched and still has no identity
input. F2 is closed only when the caller invokes one of these helpers (with the same
identities the pass uses) in the correct place in the error order; the module header
states this explicitly. The render-pass helper is *stricter* than upstream's overlap
set because it includes depth-stencil — use `validate_color_attachment_overlaps` for
the exact upstream set.

---

## 4. `src/pipeline_layout.rs`

Ports `Device::create_pipeline_layout_impl` (4382–4493) plus the validation-relevant
parts of `PipelineLayoutDescriptor`, `CreatePipelineLayoutError` and the `PipelineLayout`
result fields. Inputs are `BindGroupLayoutSummary { entries, binding_count_validator }`
values; entries are not revalidated (assumed to have passed
`validate_bind_group_layout`).

| # | check | upstream | port / notes |
|---|---|---|---|
| 1 | `bind_group_layouts.len() > limits.max_bind_groups` (all slots incl. `None`) | `TooManyGroups { actual, max }` | same; first check |
| 2 | `immediate_size != 0` requires `Features::IMMEDIATES` | `MissingFeatures` | `ctx.immediates` boolean; payload `PipelineLayoutFeature::Immediates` |
| 3 | `limits.max_immediate_size < immediate_size` | `ImmediateRangeTooLarge { size, max }` | same; before alignment |
| 4 | `immediate_size % IMMEDIATE_DATA_ALIGNMENT (4) != 0` | `MisalignedImmediateSize { size }` | same; 0 always accepted |
| 5 | for every `Some(layout)` in descriptor order: merge `binding_count_validator` | `count_validator.merge(...)` | same; `None` skipped; `same_device`, exclusive-pipeline check omitted (documented) |
| 6 | `count_validator.validate(limits, strict)` | `TooManyBindings(BindingTypeMaxCountError)` | `ctx.strict_webgpu_compliance` stands in for `InstanceFlags`; check priority comes from the audited validator |
| 7 | result | filtered layouts (`Some` with non-empty `entries`), immediate size, vertex-stage count | `PipelineLayoutInfo` adds `non_empty_layout_indices` and the merged validator; `label: None` → `""` |

Preserved upstream quirks (documented, partly verified with new probes):
`merge` sums only vertex/fragment/compute buckets (ray-tracing buckets are dropped —
a closest-hit-only layout with `max_sampled_textures_per_shader_stage = 0` passes the
pipeline validator); binding-array entries feed only the binding-array counters;
non-array ExternalTexture adds conservative 4 sampled / 1 sampler / 1 uniform counts.
`validate_binding_arrays` is not called here (it belongs to layout creation).

Omissions: device/resource state (`Device`, `InvalidResource`), the exclusive-pipeline
marker check (`BglHasExclusivePipeline`), HAL layout creation and the HAL
`MAX_BIND_GROUPS = 8` cap (only `limits.max_bind_groups`), derived pipeline layouts,
late-sized buffer groups / `make_late_sized_buffer_groups`, labels/error formatting.
Port-only: `immediates`/`strict_webgpu_compliance` booleans, `PipelineLayoutFeature`,
`label: Option<String>`, summary-based inputs.

---

## 5. `src/query.rs`

Ports `create_query_set_inner`, `QuerySet::validate_query`, the pure parts of
`write_timestamp` / `resolve_query_set`, and `validate_pass_timestamp_writes`, with all
query feature gates supplied by `QueryFeatureToggles` (4 named booleans; upstream bits
have no room in the port's 32-bit `Features`).

| validator | order (upstream-verified) | notes / payload |
|---|---|---|
| `validate_query_set_descriptor` | feature by type (Timestamp→`TIMESTAMP_QUERY`, PipelineStatistics→`PIPELINE_STATISTICS_QUERY`, Occlusion→none) → `count == 0` (`ZeroCount`) → `count > 4096` (`TooManyQueries{count,maximum}`) | returns `QuerySetInfo { ty, count, elements_per_query, query_size, stride }`; features precede counts |
| `validate_query_use` | `query_index >= count` → `OutOfBounds{query_index,query_set_size}` → tracker `mark_used` → `UsedTwiceInsideRenderpass{query_index}` → type mismatch → `IncompatibleType{set_type,query_type}` | mark is kept when the type check then fails; `used_queries: None` allows repeats; `OutOfBounds` never marks |
| `validate_pass_timestamp_writes` | `TIMESTAMP_QUERY` missing → `MissingFeatures` → beginning index → end index (bounds then type; wrappers nest `QueryUseError`) → both Some and equal → `TimestampWrites(IndicesEqual{idx})` → both None → `IndicesMissing` | does not consult `TIMESTAMP_QUERY_INSIDE_PASSES`; None indices skip type checks |
| `validate_encoder_timestamp_write` | `TIMESTAMP_QUERY_INSIDE_ENCODERS` missing → `MissingFeatures` → `validate_query(Timestamp, idx, None)` | does not require `TIMESTAMP_QUERY`; `same_device`/write/bookkeeping omitted |
| `validate_query_resolve` | offset % 256 (`BufferOffsetAlignment`) → usage `QUERY_RESOLVE` (`MissingBufferUsage{actual,expected}`) → `start+count > count` (`QueryOverrun{start_query,end_query:u64,query_set_size}`) → stride (occlusion/timestamp 1, pipeline stats = set bits) × 8 → `bytes_used = stride*count` → `offset+bytes <= size` (`BufferOverrun{start_query,end_query:u32,stride,buffer_size,buffer_start_offset,bytes_used}`) | recomputes stride from `ty` (forged `QuerySetInfo.stride` ignored); zero count still checks alignment/usage/start; u64 `end_query`; `checked_add` overflow is a BufferOverrun even at `buffer_size = u64::MAX` |

Totalizations: `end_query` computed in u64 and reported untruncated; `bytes_used`
saturating (exact for all reachable strides ≤ 64); `destination_offset + bytes_used`
checked; `QueryUseTracker::mark_used` ignores out-of-range indices (validator bounds
check always precedes).
Omissions (documented): occlusion / pipeline-statistics begin/end state machine
(`AlreadyStarted`, `AlreadyStopped`, `MissingEnd` exist in `QueryUseError` but are not
produced); `ResetMap` query-set identity and actual `reset_queries`; `QuerySet::check_is_valid`,
`same_device`, destroyed-resource and tracker bookkeeping; HAL query set/write/resolve;
`QuerySetInfo::new` is an unvalidated convenience.

Auditor probes (all pass): feature-before-count; count boundaries (4096/4097/0);
unknown pipeline-statistics bits accepted and counted (8 elements, stride 64);
bounds-first/tracker-mark semantics; tracker reset; pass timestamp order and payloads
(including non-timestamp set with both indices None → `IndicesMissing`, with one index →
`IncompatibleType`); encoder gate only `_INSIDE_ENCODERS`; resolve order/boundaries
(alignment before usage; overrun before buffer; equality allowed); pipeline-statistics
stride 24/bytes 48; empty-bits stride 0; u64 `end_query` = 8589934590; u64 overflow at
`buffer_size = u64::MAX`; forged stride ignored.

---

## 6. `src/command.rs`

Ports the pure checks of the draw/dispatch commands: `set_index_buffer`,
`set_vertex_buffer`, `draw`, `draw_indexed`, `multi_draw_indirect` /
`multi_draw_indirect_count` family, `dispatch_workgroups`,
`dispatch_workgroups_indirect`, plus `IndexState`, `VertexLimits`,
`resolve_vertex_or_index_binding_range` and `get_src_stride_of_indirect_args`.
`CommandStateContext` carries `limits`, `features` (unused in this slice), `downlevel`
(`INDIRECT_EXECUTION`) and `CommandStateCapabilities` (booleans for
`MULTI_DRAW_INDIRECT_COUNT` and `BASE_VERTEX`).

| entry point | upstream order (verified) |
|---|---|
| `validate_set_index_buffer` | `INDEX` usage → `offset % format.byte_size()` (`UnalignedIndexBuffer{offset,alignment}`) → range resolution (`BindingRangeTooLarge` / `BindingOffsetTooLarge`) → `limit = range.size() >> (1 or 2)`; zero-size (explicit 0 or implicit at `offset==size`) relocates to `align_to(size,4)..align_to(size,4)` → limit 0 |
| `validate_set_vertex_buffer` | `slot >= max_vertex_buffers` (`VertexBufferIndexOutOfRange`, also for unbind) → Some: `VERTEX` usage → `offset % 4` (`UnalignedVertexBuffer`) → range; None: `offset != 0` → `UnbindingVertexBufferOffsetNotZero`, then `size != 0` → `UnbindingVertexBufferSizeNotZero`; success `None` for unbind |
| `VertexLimits::new` | zip(buffer_sizes, steps); missing required buffer → `Default` (all 0); `buffer_size < last_stride` → limit 0; `stride == 0` after fit → unlimited/skip; else `(size-last_stride)/stride + 1`; strict `<` keeps lower slot; no steps → `u64::MAX` limits |
| `validate_draw` | vertex limit → instance limit (`VertexBeyondLimit` / `InstanceBeyondLimit`); zero counts still checked |
| `validate_draw_indexed` | `first_index+index_count > index.limit` (`IndexBeyondLimit`) → instance limit → `base_vertex != 0` needs capability (`MissingCapability(BaseVertex)`); **no** vertex-rate limit check |
| `validate_indirect_draw` / wrappers | `INDIRECT_EXECUTION` → `INDIRECT` usage → `offset % 4` → `stride*count` fit (`count` 1 for draw_indirect wrappers; 16/20-byte stride) → `IndirectBufferOverrun{count,offset,args_size,buffer_size}`; count 0 still checks; 20-byte indexed structs |
| `validate_indirect_draw_count` | capability → downlevel → indirect usage → count usage → `offset % 4` → indirect bounds (`count: 1` hard-coded in payload; `max_count` used for `args_size`) → 4-byte count-buffer bounds (`IndirectCountBufferOverrun`; `count_buffer_offset` not alignment-checked); `max_count == 0` still checks count bounds |
| `validate_dispatch_workgroups` | each of the 3 dims `<= max_compute_workgroups_per_dimension` (`InvalidGroupSize{current,limit}`) |
| `validate_dispatch_workgroups_indirect` | downlevel → usage → alignment → 12-byte bound (`DispatchIndirectBufferOverrun{args_size:12,offset,buffer_size}`) |

Omitted (documented): all resource/tracker/pass state (`is_ready`, missing pipeline /
index buffer / vertex buffer, strip index format, bind groups/immediates/blend
constants, `TooManyBindGroupsPlusVertexBuffers`, error scopes, encoder state),
`same_device`/`check_destroyed`/`try_raw`/memory init, HAL calls; the indirect
validation readback pass (so indirect argument contents, `first_instance` feature and
per-draw limits are not validated); mesh/task draws and their 12-byte stride / mesh
limits; `draw`/`draw_indexed` return `Ok(())` without reporting whether a raw draw
would be issued.
Port adaptations: flat `CommandStateError` (upstream render/compute/binding/draw error
wrappers flattened; `res`/`buffer` idents dropped); `MissingCapability` for
MULTI_DRAW_INDIRECT_COUNT / BASE_VERTEX; saturating `align_to` and `+1` (identical for
in-domain buffers, differs only near `u64::MAX`); `BindingOffsetEqualsSize` omitted
(unreachable for `S = u64`); `VertexLimits::default()` is the zero sentinel, not
"unlimited".

Auditor probes (all pass): usage→alignment→range→limit; index limits (7→3 for Uint16,
7→1 for Uint32; zero-size relocation); unbind offset-before-size; vertex slot
boundaries; `VertexLimits` arithmetic/missing buffer/zero stride/ties/zip/no-steps;
draw vertex→instance; draw_indexed index→instance→base-vertex and ignoring vertex
limit; base-vertex capability; range-resolution boundaries; indirect draw
downlevel→usage→alignment→bounds at exact fit, indexed stride 20, count 0; count
family order incl. capability first, unaligned count offset allowed, indirect overrun
before count-buffer overrun, payload `count: 1`, count bounds, max_count 0; dispatch
dimensions and indirect bounds.

---

## 7. Tests, coverage, gaps

| target | before batch | now (owner) | + auditor |
|---|---|---|---|
| `attachment_overlap_tests` | — | 70 | — |
| `pipeline_layout_tests` | — | 49 | — |
| `query_tests` | — | 35 | — |
| `command_tests` | — | 59 | — |
| `phase3_audit` | — | — | 7 |
| all earlier targets (unit 14, bind_group_resource 155, bind_group 102, copy_command 53, copy_oracle 19, copy_range_oracle 26, extent_oracle 7, format_features 22, format_oracle 6, limits_oracle 15, pass 166, phase1_audit 10, phase1_batch2_audit 9, phase1_final_audit 5, phase2_audit 6, pipeline 82, sampler 21, validation_oracle 21, validation_tests 80, vertex 67, view 82) | 968 | 968 | — |
| **total** | **968** | **1181** | **1188** |

* `cargo test --locked` → 1181 passed / 0 failed / 3 ignored doc-tests / 0 warnings
  before the audit file; 1188 passed with it (0 warnings, same 3 ignored).
* `tests/phase3_audit.rs`: 7 tests — six fixed probe groups (§3–§6) and one 1500-trial
  independent naive-set model for overlap; all pass. Not a second full model for the
  other three modules.

---

## 8. Findings

No functional code defect (accept/reject, ordering or payload) was found in the four
new modules. The items below are gaps, documented port-only choices or doc-state.

### F1 — DOC STATE — RESOLVED (all pages refreshed by the lead 02:05–02:07, screenshot included; only `src/lib.rs`'s crate-doc bullet list is stale)

* Refreshed to the phase-3 snapshot and verified: `README.md` (02:05:19), `docs/verification-plan.md` (02:05:02), `docs/porting-roadmap.md` (02:05:19), `README.zh-CN.md` (02:06:55), `docs/index.html` (02:06:48), `docs/local-rattle-arm64.md` (02:06:52), `docs/demo.md` (02:06:56) and `build/rattle-arm64/proof/README.txt` (02:05:52): **1 188 tests** (1 181 owner + 7 audit; 3 ignored), **23 modules**, proved ELF **383 480 B / `e916271e…`**, **400 s** guest / `6m40.023s` host, smoke **717 096 B / `287ebce4…`**, proof crate **24 files** (`3bb27cb8…`, `main.rs` 20 725 B). README/zh link `docs/phase3-review.md` (this file).
* Links: README.md 75, README.zh-CN.md 129, docs/local-rattle-arm64.md 35, docs/demo.md 17 — **0 broken relative links** in each. `docs/index.html` (73 385 chars) static checks pass on the refreshed page: 75 unique ids, 37/37 `demo.js` and 13/13 `scene.js` `byId` targets, 9/9 anchors, local `demo.css`/`demo.js`/`scene.js` only, zero `http(s)` URLs in either script.
* `docs/local-rattle-arm64.md` is internally consistent: header "Snapshot: phase-3 batch (current, 2026-12-20 ~01:48–02:04)", `src/` `a77dc59b…` 11×, 23 modules 7×, proof crate 24 `.rs` 5×, `main.rs` 20 725 B 6×, 400 s 6× / `6m40.023s`, 383 480 B 10×; old values (`1fdd16bd…` 3×, 19 modules 3×, 18 825 B 3×, 292 s 6×, 360 896 B 6×) appear only in historical rows. It records the phase-3 full build (52 s), the new `--preflight` memory guard pass in the proof summary and the proof numbers.
* `docs/screenshot.png` was refreshed at 02:07:16 (960 637 B, sha256 `507e1516…`) and inspected: 1188 tests / 3 ignored / 400 s / 383,480 B / `e916271e…` / qemu exit 0 and the Render Lab (WebGPU 60 fps, 1158×622, 24-facet crystal) with the phase-3 narrative — consistent with the page.
* Still stale (doc only): `src/lib.rs` (01:48) declares all 23 `pub mod`s but its crate-doc bullet list still names only the first 8 modules.
* `docs/phase2-review.md` and earlier reviews remain historical for their snapshots.

Fix: optionally extend the lib.rs doc list. Not a code defect.

### F2 — CLOSED (phase-2 F2): render-pass overlap is now validated via caller-supplied identities

See §3. `validate_color_attachment_overlaps` matches upstream's exact overlap set and
order; `first_location` is added; the render-pass wrapper also includes depth-stencil
(documented, stricter than upstream — use the color helper for exact upstream
behaviour). `validate_render_pass` remains unchanged, so the caller must call the
helper with the same identities and at the matching point in the pass error order.
Invalid-identity totalizations (`MissingDepthSlice` for a D3 resolve target where
upstream panics, `DepthSliceLimit`, `UnsupportedDimension`, empty/overflowing array
range) preserve "no panics on any input".

### F3 — GAP (documented): query module has no occlusion/pipeline-statistics begin/end state machine and no in-pass timestamp write

`QueryUseError::{AlreadyStarted, AlreadyStopped, MissingEnd}` exist but are never
produced. `QueryUseTracker` models only the per-query-set `Vec<bool>` for one pass;
`QueryResetMap`'s set identity, resets and hardware reset runs are omitted.
`QueryFeatureToggles::timestamp_query_inside_passes` is carried but read by nothing
(`RenderPass::write_timestamp` / `ComputePass::write_timestamp` are in upstream
`command/pass.rs`, outside this batch); pass timestamp writes only require
`TIMESTAMP_QUERY` and encoder writes require `TIMESTAMP_QUERY_INSIDE_ENCODERS`
(verified). Query-set/query-use/resolve checks are pure; HAL, trackers and
timestamp-normalization are omitted.

### F4 — GAP (documented): command.rs is the pure draw/dispatch slice only

`is_ready` and all resource/pass state are omitted (missing pipeline, missing index
buffer, strip-index-format mismatch, missing vertex buffer, bind groups/immediates,
blend constant, `TooManyBindGroupsPlusVertexBuffers`, encoder/pass state, error
scopes). The indirect-validation readback pass is omitted, so indirect argument
contents, `first_instance` feature validation and per-draw limits are not checked.
Mesh/task draws (`draw_mesh_tasks`, `multi_draw_mesh_tasks*`, 12-byte stride, mesh
workgroup limits) are omitted. `draw_indexed` intentionally does not check the
vertex-rate limit (upstream doesn't). Callers must have done `is_ready`-equivalent
checks first.

### F5 — GAP (documented): pipeline layout validation is summary-based

`BindGroupLayoutSummary` carries an already-validated layout's entries (only for
`is_empty`) and stored `binding_count_validator`; entries are not revalidated.
Device/invalid-resource errors and the `BglHasExclusivePipeline` check are omitted
(no exclusive-pipeline concept), as are derived pipeline layouts, late-sized buffer
groups (`make_late_sized_buffer_groups`), HAL creation and the HAL 8-layout cap (only
`limits.max_bind_groups`).

### F6 — INFO: port-only stand-ins and totalizations

* `pipeline_layout`: `PipelineLayoutValidationContext::{immediates,
  strict_webgpu_compliance}`; `PipelineLayoutFeature::Immediates`;
  `label: Option<String>` → `String`.
* `query`: `QueryFeatureToggles` / `QueryFeature` (four flags without bits in
  `Features`); `QuerySetInfo::new` unvalidated convenience; `end_query` u64,
  saturating `bytes_used`, `checked_add` overflow → `BufferOverrun`; `QueryUseTracker`
  out-of-range `mark_used` returns false instead of panicking.
* `command`: `CommandStateCapabilities` (`MULTI_DRAW_INDIRECT_COUNT`, `BASE_VERTEX`),
  `MissingCapability`; flat error enum; dropped `res`/`buffer` idents; `align_to` and
  `+1` saturating near `u64::MAX`; `VertexLimits::default()` is the zero sentinel.
* `attachment_overlap`: `texture_id` replaces the tracker index; `first_location`
  added; linear Vec instead of HashSet; totalizations listed in §3; depth-stencil
  inclusion in the render-pass helper.
* `MAX_BIND_GROUPS = 8` HAL cap not enforced (only `limits.max_bind_groups`).

### F7 — INFO: upstream quirks preserved (verified where probed)

* pipeline layout `merge` drops ray-tracing buckets → a closest-hit-only layout passes
  the pipeline validator even with a zero per-stage limit (auditor probe; per-layout
  validation is where those counts are enforced).
* binding arrays feed only binding-array counters; non-array ExternalTexture adds
  conservative 4/1/1 counts.
* `count_validator.validate` priority and stage-tie payloads come from the phase-1
  audited validator (unchanged).
* `draw_indexed` does not consult `vertex_limit`; zero counts still check limits;
  indirect count-family `IndirectBufferOverrun.count` is hard-coded to 1; count-buffer
  offset is not alignment-checked.
* unknown pipeline-statistics bits are accepted and counted (8 elements, stride 64).
* `draw`/`draw_indexed` zero counts still pass through both limit checks.

### F8 — INFO: audit scope / unverified items

`tests/phase3_audit.rs` is probe-based for pipeline_layout/query/command (6 fixed
groups + 1 random model for overlap); broad coverage is the owner suites (49/35/59/70).
`format_features.rs` and the Render Lab were not re-audited here (unchanged since
`docs/phase2-review.md`). No browser/GPU on this host; Render Lab runtime not re-run.
Rattle evidence is checked in §9; the slice cannot prove AnTT contracts or functional
correctness (no `specs/`/`proofs/`), and tests are outside the proof crate.

### F9 — EVIDENCE CAVEAT: phase-3 proved-ELF reachability is partial (smoke calls a subset of the new validators)

The phase-3 smoke calls `validate_pipeline_layout`, `validate_query_set_descriptor` +
`validate_query_resolve`, `validate_dispatch_workgroups` + `validate_set_vertex_buffer`
and `validate_color_attachment_overlaps`. The proved ELF has 117 `proof_wgpu::`
symbols (+17), but `validate_query_use`, `validate_pass_timestamp_writes`,
`validate_encoder_timestamp_write`, `validate_draw`, `validate_draw_indexed`, all
indirect draw/count validators, `validate_set_index_buffer`,
`validate_dispatch_workgroups_indirect`, `VertexLimits`/`IndexState` logic and
`validate_render_pass_attachment_overlaps` are **not** in the ELF and have no call path
from the smoke roots: they are theorem-only and not executed by qemu (§9.3). Not a
code defect (the theorem covers them; the function names are all in the theorem); this is the same shape as the phase-2 F2 caveat that was later
resolved by extending the smoke. Suggest extending the smoke for these entry points
and re-proving, or recording the caveat in the current evidence.

---

## 9. Rattle evidence — phase 3

### 9.1 Native arm64 stage-1 build

* `build.sh` **full rebuild 52 s total** (`build/rattle-arm64/summary.txt`, date
  `2026-12-19T17:57:16Z`): library interfaces/objects 7+7 cached (0 s); `wgpu_rattle`
  4 steps built (**46 s**); smoke 3 steps built (**3 s**); 31 artifacts;
  `build/rattle-arm64/SHA256SUMS` verifies (31/31 OK); **`RATTLE BUILD OK`**.
* Fingerprints: `src/` **`a77dc59b07ab942595a9cb486ca6f02bf09cce74b5d110c07440549c06753a7c`**
  (unchanged through the audit), smoke tree
  **`fc070fd5e54fe4e0dfb97604f3433694c115df6bcc2d7d7ddb2fe1738b9cbb8e`** (598 lines,
  18 890 B), `rattle/library/third_party` `d3b8b36a…`, stage-1 compiler `6678f0ef…`
  (verified).
* Smoke ELF: **717 096 B, SHA-256
  `287ebce42e8bc448681212321b9667f3da95a00163cf5b3ddf1eba28ffe0149d`**, BuildID
  **`a55f8f8f1ab99bff`**. The auditor ran `qemu-x86_64 …/wgpu_rattle_smoke.elf` in the
  VM → **exit 0**. The extended smoke now also calls the phase-3 entry points with
  valid inputs: `validate_pipeline_layout`, `validate_query_set_descriptor` +
  `validate_query_resolve` (query), `validate_dispatch_workgroups` +
  `validate_set_vertex_buffer` (command), and `validate_color_attachment_overlaps`
  (attachment overlap), on top of the earlier bind-group/copy/pipeline/pass checks.

### 9.2 Fresh full `--proved` run

* `scripts/rattle-arm64/prove.sh --threads 2` (after the phase-2 memory guard: the
  proof summary's first line is `VM memory preflight: guest MemTotal 6063432 kB
  (~5.78 GiB) >= 5500000 kB; OK`), run date `2026-12-19T17:58:14Z`, finished
  02:05; guest `rattle-run --proved --build-only --threads 2` **exit 0 in 400 s**;
  host `real 6m40.023s`, `user 12m52.254s`, `sys 0m8.556s`; stderr only the timing
  block (no `antt: memory is short` notices at 6 GiB); `rattle-proof-run.*` empty;
  `rattle-proof-wgpu.out` = guest path; `RATTLE PROOF OK`, `EXIT=0`
  (`/tmp/rattle-prove-phase3.out`).
* Proof crate: **24 `.rs` files** (23 modules + `main.rs`), tree hash
  **`3bb27cb8ffe2108f5f3c9f50952edb786c777f7e6e58bd6609e0cf47ef290464`**, generated
  from `src/` `a77dc59b…` + smoke `fc070fd5…`; `main.rs` **20 725 B** (the lead's
  message quoted 18 890 B — that is the *smoke* main size; the proof main is 20 725 B
  and the tree hash confirms it). All 23 module files are **byte-identical to current
  `src/*.rs`** (`cmp` clean); `main.rs` regenerates exactly from `lib.rs` minus the
  `#[cfg(test)] mod tests;` pair plus the smoke main with `use wgpu_rattle::` →
  `use crate::` (20 725 B, re-derived and compared); `lib.rs`, `tests.rs` excluded.
  Build copy == working copy (`/Users/xiaojun/rattle/local/proof-wgpu/src`).
* Proved ELF: **383 480 bytes**, SHA-256
  **`e916271e61e2e6f21502caa2b69de0443fc735de77273554d57d81472c2e37b9`**, `ELF 64-bit
  LSB pie executable, x86-64, static-pie linked`, BuildID **`b300c01dfa6824f6`**, not
  stripped. `build/rattle-arm64/proof/proof_wgpu.bin` and
  `/Users/xiaojun/rattle/local/proof-wgpu/proof_wgpu.bin` identical. `prove.sh` ran it
  under qemu exit 0; the auditor independently ran
  `qemu-x86_64 proof_wgpu.bin` in the VM → **PROOF_QEMU_EXIT=0**. Differs from the
  phase-2 ELF (`360 896 B / 6cdac30d…`) and all earlier proofs.
* `build/rattle-arm64/proof/SHA256SUMS`: **94 entries**, **94/94 OK**; 98 files under
  `proof/` = 94 covered + 4 manifest files (top-level and `final-batch`,
  `final-batch-first`, `batch-2-first` own `SHA256SUMS`). Breakdown: top 7; `src/` 24;
  `final-batch-first/` 25; `batch-2-first/` 22; `final-batch/` 5; `batch-2/` 4;
  `lead-manual/` 4; `phase-1/` 3. Archives are as at phase-2 close: the `final-batch/`
  archive of the phase-1 fully-extended run is still partial (no ELF/src; F12 of
  `docs/phase2-review.md`), others intact.
* Guest cache (`~/.cache/rattleup/proof_wgpu-aaa8a771a68147d1/`):
  `proof_wgpu.rtb` **1 589 860 B** sha
  `5664d6628358f5776577f6fd71cafb1b5b56e6b76b0eeb5cfeffb23e40b5eed2` (01:58),
  `proof_wgpu.rtg` **843 412 B** sha
  `a983edd4249642bb304fec66e7a04fe2ab92e91ba515d8d6c41e06c1ebec8095` (01:58),
  `proof_wgpu.theorem` **111 437 360 B** sha
  `6c00a31cb821d21885dd35b427be78b2df2f7ae19ab3ab1a508de7f0e0d8c15f` (02:03;
  phase-2 theorem 91 142 902 B), verdict ELF 383 480 B (02:04).
* Theorem names (grep counts) include every new validator: `validate_indirect_draw`
  203×, `validate_pipeline_layout` 111×, `validate_pass_timestamp_writes` 110×,
  `validate_query_use` 106×, `validate_attachment_overlaps` 106×,
  `resolve_vertex_or_index_binding_range` 104×, `validate_query_set_descriptor` 103×,
  `validate_encoder_timestamp_write` 103×, `validate_color_attachment_overlaps` 103×,
  `validate_set_vertex_buffer` 102×, `validate_render_pass_attachment_overlaps` 102×,
  `validate_query_resolve` 102×, `validate_multi_draw_indirect` /
  `_indexed_indirect` / `_count` / `_indexed_indirect_count` 102/101×,
  `validate_draw_indexed_indirect` 102×, `validate_set_index_buffer` 101×,
  `validate_draw_indirect` 101×, `validate_draw_indexed` 101×,
  `validate_dispatch_workgroups(_indirect)` 101×, `validate_draw` 100×;
  `IndexState` 1443×, `VertexLimits` 1327×.

### 9.3 Proved-ELF symbols and reachability — partial for phase-3

`strings -n 8 proof_wgpu.bin | grep '^proof_wgpu::' | sort -u` → **117 symbols**
(100 in the phase-2 proof; +17). New-module symbols present:

* `attachment_overlap` (4): `validate_attachment_overlaps`,
  `validate_color_attachment_overlaps`, `append_color_entries`,
  `impl-AttachmentIdentity::subresources`.
* `pipeline_layout` (4): `validate_pipeline_layout`,
  `impl-Default-for-PipelineLayoutValidationContext::default`, Drop glue for
  `PipelineLayoutDescriptor` / `PipelineLayoutInfo`.
* `query` (3): `validate_query_set_descriptor`, `validate_query_resolve`,
  `impl-PipelineStatisticsTypes::count_ones`.
* `command` (3): `validate_dispatch_workgroups`, `validate_set_vertex_buffer`,
  `impl-Default-for-CommandStateContext::default`.
* plus `bind_group` additions: `BindGroupLayoutEntry::impl-Clone::{clone,
  clone_in_bulk}`, `impl-BindingTypeMaxCountValidator::
  buffers_and_acceleration_structures_in_vertex_stage`.

**Reachability caveat (evidence, not a code defect):** the smoke roots exercise
`validate_pipeline_layout`; `validate_query_set_descriptor` + `validate_query_resolve`;
`validate_dispatch_workgroups` + `validate_set_vertex_buffer`;
`validate_color_attachment_overlaps` (→ `append_color_entries` →
`validate_attachment_overlaps` → `subresources`). **Not present in the ELF / no call
path from the smoke roots** (compiled and in the theorem, but not executed by qemu):
`validate_query_use`, `validate_pass_timestamp_writes`,
`validate_encoder_timestamp_write`, `validate_draw`, `validate_draw_indexed`, all
indirect draw/count validators (`validate_indirect_draw`,
`validate_draw_indirect`, `validate_draw_indexed_indirect`,
`validate_multi_draw_*`, `validate_indirect_draw_count`),
`validate_set_index_buffer`, `validate_dispatch_workgroups_indirect`, `VertexLimits` /
`IndexState` logic, and `validate_render_pass_attachment_overlaps` (its depth-inclusion
path; the core color/resolve overlap code is reached through the color helper).
Some small helpers may simply be inlined into called roots (e.g. range resolution
inside `validate_set_vertex_buffer`), but the validators listed have no reaching call
path. This is the same shape as the phase-2 F2 caveat: the verdict covers everything,
the qemu execution witnesses only the called roots. Suggested follow-up: extend the
smoke to call `validate_set_index_buffer`, `validate_draw`, `validate_draw_indexed`,
one indirect draw, `validate_indirect_draw_count`, `validate_query_use`,
`validate_pass_timestamp_writes`, `validate_encoder_timestamp_write`,
`validate_dispatch_workgroups_indirect` and
`validate_render_pass_attachment_overlaps`, then re-prove.

### 9.4 Meaning and provenance

* **Does:** Rattle `--proved` (bodies + theorem + verdict) exited 0 on a single-crate
  snapshot whose 23 module files are byte-identical to the reviewed phase-3 `src/`
  plus the extended smoke main; the regenerated theorem names every new validator; the
  proved ELF contains the new module entries (117 symbols) and differs from earlier
  proofs; qemu exit 0 executes the called roots' valid paths. This is Rattle's
  **Rust-dialect memory-safety verdict** for that crate.
* **Does not:** AnTT functional contracts (`specs/`/`proofs/` empty), functional
  correctness, termination or panic-freedom; `src/tests.rs` and the 1 188 Cargo tests
  are outside the proof crate; stage 1 remains unproved (compile only); full Rattle
  ran as x86-64 under qemu, not native arm64; and phase-3 reachability is partial
  (§9.3).
* Provenance re-checked by `prove.sh` each run: full-rattle release `rattle-3237c1496`
  / upstream `3237c1496bb7566637d2bacf51c67d8c984d4e56`, compiler sha256
  `f33002fbf311d44a…`, rattleup commit `9e70ea86…`. Checksum-only provenance, no
  signature; download/extract not re-run.


---

## 10. Reproduce

```sh
cd /Users/xiaojun/wgpu
export PATH="$HOME/.cargo/bin:$PATH"

# full suite: 1181 owner tests (+ 7 audit = 1188), 0 failed, 3 ignored doc-tests, 0 warnings
cargo test --locked
cargo test --locked --test phase3_audit              # 7 auditor probes
cargo test --locked --test attachment_overlap_tests  # 70
cargo test --locked --test pipeline_layout_tests     # 49
cargo test --locked --test query_tests               # 35
cargo test --locked --test command_tests             # 59

# source/smoke fingerprints
source scripts/rattle-arm64/lib.sh
rattle_tree_hash src                               # a77dc59b...
rattle_tree_hash tools/rattle-smoke/src            # fc070fd5...
shasum -a 256 src/pipeline_layout.rs src/query.rs src/command.rs src/attachment_overlap.rs

# stage-1 artifacts / sums
cat build/rattle-arm64/summary.txt
(cd build/rattle-arm64 && shasum -a 256 -c SHA256SUMS)

# proof artifacts (after the run completes)
cat build/rattle-arm64/proof/proof-summary.txt
shasum -a 256 build/rattle-arm64/proof/proof_wgpu.bin
(cd build/rattle-arm64/proof && shasum -a 256 -c SHA256SUMS)

# independent qemu smoke (VM)
ssh -F /Users/xiaojun/.lima/rattle-alpine/ssh.config lima-rattle-alpine \
  'qemu-x86_64 /Users/xiaojun/wgpu/build/rattle-arm64/wgpu_rattle_smoke.elf; echo SMOKE_QEMU_EXIT=$?'
```

---

## 11. Unverified / residual risk

* `validate_render_pass` still cannot itself check overlap: F2 is closed only when the
  caller invokes `validate_color_attachment_overlaps` /
  `validate_render_pass_attachment_overlaps` at the right point with matching
  identities (F2).
* Query begin/end state machine and in-pass timestamps are unported (F3); command.rs
  is the pure draw/dispatch slice, without `is_ready`, indirect readback validation or
  mesh/task draws (F4); pipeline-layout validation is summary-based and omits
  exclusive pipelines / derived layouts / HAL (F5).
* Port stand-ins/totalizations in F6; preserved upstream quirks in F7.
* No browser/GPU runtime check here; no AnTT contracts; tests outside the proof bundle;
  stage 1 unproved; full Rattle runs under qemu x86-64.
* Docs state at review close: all phase-3 pages refreshed and verified (README, zh-CN,
  index, demo, screenshot, verification-plan, roadmap, local-rattle, proof README);
  only `src/lib.rs`'s crate-doc bullet list is stale (F1).
