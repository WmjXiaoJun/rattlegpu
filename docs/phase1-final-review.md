# Phase-1 final-batch independent review — bind-group counts/arrays, copy commands, render-pipeline state, demo

Auditor: independent reviewer (`auditor`), 2026-12-20 00:30–00:54 CST.
Tasks: shared `task-22` (final-batch audit) and `task-24` (fully-extended-smoke proof
follow-up, F2). Write scope: this file and `tests/phase1_final_audit.rs` only (no `src/`
edits; no other owner's tests/docs modified by the auditor).

Upstream is pinned at wgpu commit `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`
(`/tmp/wgpu-src/` excerpts: `wgpu-core/src/device/resource.rs`,
`wgpu-core/src/binding_model.rs`, `wgpu-core/src/device/ray_tracing.rs`,
`wgpu-core/src/command/transfer.rs`, `wgpu-core/src/validation.rs`,
`wgpu-types/src/{render,texture,features,lib}.rs`,
`wgpu-types/src/texture/format.rs`, `wgpu-hal/src/lib.rs`, `naga-types/src/lib.rs`).

Reviewed revision (final batch, current):

| file | bytes | lines | SHA-256 (first 16) |
|---|---|---|---|
| `src/copy_command.rs` (new) | 52524 | 1186 | `1c5365b63a34d7bc` |
| `src/pipeline.rs` (new) | 95449 | 2492 | `9eb06cd7d23ae143` |
| `src/bind_group.rs` (extended) | 74717 | 1731 | `b916506f57f044fe` |
| `src/flags.rs` (bits 29–31 added) | 13261 | 395 | `b381c78d9eeade7a` |
| `tools/rattle-smoke/src/main.rs` (fully extended, task-24) | 13653 | 458 | `84772de4faa8d286` |
| `tests/copy_command_tests.rs` (new) | — | 4353 | `4eedb1c9c4d0b199` |
| `tests/pipeline_tests.rs` (new) | — | 5354 | `cd07d7a0b8dbf207` |
| `tests/bind_group_tests.rs` (extended) | — | 6006 | `ad728d6d747a4e1d` |
| `examples/demo.rs` | — | 1257 | `1c3770f55fe6585b` |
| `docs/index.html` (refreshed 00:47) / `demo.js` / `demo.css` / `demo.md` | 61075/87424/60422/32600 | 811/2446/3247/612 | `112256d41ca8ee85` / see §6 |
| `tests/phase1_final_audit.rs` (new, auditor) | — | 1115 | `dae7f310fe6567c1` |
| `src/` tree hash | — | 18 files (16 modules + lib + tests) | `8084e13a…` |
| smoke tree hash (`tools/rattle-smoke/src`) | — | 1 file, 458 lines | `b5c473c1e77d1673…` |

`src/` tree hash: `8084e13a32a07901904351f5a1cb6f84b47b7d1c417eb0ad3998e016f8446e56`
(`scripts/rattle-arm64/lib.sh::rattle_tree_hash`); matches the final stage-1 summary and
the proof crate (`from src/ 8084e13a…`). The source snapshot did not change during the
audit.

---

## 1. Executive summary

* **No functional / accept-reject or error-payload defect was found in the new final-batch
  code.** `bind_group.rs` (count validator, binding arrays, acceleration structures,
  external textures), `copy_command.rs` (all four copy commands + same-texture overlap),
  `pipeline.rs` (primitive / multisample / color / depth-stencil) and the three new
  feature bits were compared against the pinned upstream rules in order and cross-checked
  with independent models/tests.
* **The fully-extended final Rattle proof is fresh and verified** (§7): stage-1 smoke ELF
  **523 744 B SHA `6a8beb4d…`** (BuildID `94073e45cceafad1`, qemu exit 0), `--proved`
  exit 0 in **336 s**, proved ELF **295 592 B SHA
  `d6ce51c727e926707f87317f727827d2286d935570ad982f775eebf659808b8d`**, BuildID
  `a129ffa1d200f3ea`, independent qemu exit 0; proof crate 17 files (`e9a15f6a…`, 16
  modules byte-identical to `src/` + regenerated `main.rs` 15 377 B); theorem 74 360 270 B
  (sha `33b8b12f…`) contains every final-batch function; proof `SHA256SUMS` 82/82 OK.
* **F2 resolved (task-24):** the smoke was extended at 00:39 to call all four copy
  commands, the overlap helper and the full `validate_render_pipeline_state`; the proved
  ELF now has **73 `proof_wgpu::` symbols** (was 51) and includes every final-batch
  validator — `validate_texture_to_texture`, `validate_texture_to_buffer`,
  `validate_buffer_to_texture`, `validate_copy_within_same_texture`,
  `validate_render_pipeline_state`, `validate_primitive_state`,
  `validate_color_target_states`, `validate_depth_stencil_state`, the
  bytes-per-sample/multisample helpers and the bind-group count path. The qemu exit-0
  run executes those valid paths. Residual: only valid inputs are executed by the
  witness; invalid paths are covered by the theorem. The earlier 51-symbol proof (386 s,
  264 976 B `1187e90b…`) is archived as `proof/final-batch-first/`.
* **Demo deliverables:** `examples/demo.rs` builds and runs (`--quiet`: `PASS 16/16`,
  8 accept / 8 reject; `--json` valid, schema `rattlegpu.demo.report.v1`; `--help` rc 0;
  `--bogus` rc 2; human run rc 0). `docs/demo.js` parses under JavaScriptCore
  (`SYNTAX_OK`), its presets execute, and static HTML checks pass (60 unique ids, all 37
  `byId` targets exist, 8 anchors exist, only local `demo.css`/`demo.js`, no external JS
  URLs). **F1 resolved (demo agent, 00:47):** the page had shown pre-final-batch
  statistics (443 tests, old proof 259 s / 247 768 B / `0b230298…`, 15 files / 14
  modules) at 00:26; it was refreshed at 00:47 to **619 tests, 336 s, 295 592 B,
  `d6ce51c7…`, 17-file proof crate / 16 modules, smoke 523 744 B `6a8beb4d…` /
  BuildID `94073e45…`, smoke tree `b5c473c1…`, 15 377 B main, src `8084e13a…`**, and
  the old values are gone. Static checks were re-run after the refresh and pass; the
  updated narrative correctly describes the fully-extended smoke (all five copy-command
  entry points + the pipeline orchestrator). The page's JS model remains a limited
  mirror (texture / copy-layout / limits only); no behavioural defect was found. Audit
  could not re-run the demo author's Node 24.22.3 / headless-Chrome / 1,417-case
  JS-vs-Rust harness on this host (no Node or Chrome installed); see §6.
* **Tests:** `cargo test --locked` → **619 passed, 0 failed, 1 ignored doc test, 0
  warnings** with the auditor file; **614** before it. New auditor file
  `tests/phase1_final_audit.rs` has **5 tests**, all passing: independent bind-count
  model (20 000 entries + 5 000 merges), independent `copy_buffer_to_buffer` model
  (20 000), independent same-texture overlap model with a hand aspect table (20 000),
  pipeline-order probes, and feature bits 29–31. Target breakdown after audit: unit 14,
  `bind_group_tests` 102, `copy_command_tests` 53, `copy_oracle` 19,
  `copy_range_oracle` 26, `extent_oracle` 7, `format_oracle` 6, `limits_oracle` 15,
  `phase1_audit` 10, `phase1_batch2_audit` 9, `phase1_final_audit` 5,
  `pipeline_tests` 82, `sampler_tests` 21, `validation_oracle` 21,
  `validation_tests` 80, `vertex_tests` 67, `view_tests` 82.
* **Doc state (F3):** README, `docs/local-rattle-arm64.md`, `docs/verification-plan.md`
  and `build/rattle-arm64/proof/README.txt` were updated at 00:46 to the fully-extended
  run (619 tests, 336 s, 295 592 B, `d6ce51c7…`, 16 modules/17 files); roadmap 00:40
  (619, points at local-rattle); rattle-port-guide 00:36; `docs/index.html` refreshed
  00:47 (F1 resolved). The only remaining stale doc at 00:54 is `src/lib.rs`'s crate-doc
  module list (doc only).

---

## 2. Scope and method

Read in full or in the relevant sections:

* `src/bind_group.rs` new parts: `BindingType::{AccelerationStructure, ExternalTexture}`,
  entry feature gates, `BindingZone`, `BindingTypeMaxCountErrorKind`,
  `BindingTypeMaxCountError`, `CreateBindGroupLayoutError` additions,
  `BindGroupLayoutValidationOptions`, `validate_bind_group_layout_with_options`,
  `PerStageBindingTypeCounter`, `BindingTypeMaxCountValidator::{add_binding, merge,
  validate, buffers_and_acceleration_structures, validate_binding_arrays}`.
* `src/copy_command.rs` (whole file, incl. error enum + `From<TransferError>`),
  `src/pipeline.rs` (whole file: data model, helpers, validators, orchestrator, context,
  error enums), `src/flags.rs` bits 29–31.
* `tests/bind_group_tests.rs` (new test names), `tests/copy_command_tests.rs`,
  `tests/pipeline_tests.rs` (test names + ordering/expected-value blocks),
  `tests/phase1_batch2_audit.rs` (owner-extended for new `BindingType` variants; see
  §5), `examples/demo.rs` (run + output), `docs/index.html`, `docs/demo.js`,
  `docs/demo.css`, `docs/demo.md`.
* Upstream: `device/resource.rs` (pipeline block 4758–5172; bind-group layout impl
  3085–3375), `binding_model.rs` (counter 361–730; `BindGroup` validation 1858–1910),
  `device/ray_tracing.rs::require_acceleration_structures` (28–31),
  `command/transfer.rs` (copy-range 491–660, overlap 663–695,
  `copy_buffer_to_buffer` 1102–1258, `copy_buffer_to_texture` 1260–1380,
  `copy_texture_to_buffer` 1382–1508, `copy_texture_to_texture` 1510–1734),
  `validation.rs` (`NumericType` 86–180 / 1123–1225,
  `check_color_attachment_compatibility` 1224–1252,
  `check_color_attachment_count` 2267–2280,
  `validate_color_attachment_bytes_per_sample` 2287–2308),
  `wgpu-types/src/render.rs` (blend/stencil/depth helpers),
  `wgpu-types/src/texture/format.rs` (`target_pixel_byte_cost` 1323–1401,
  `target_component_alignment` 1403–1485,
  `sample_count_supported`/`supported_sample_counts` 1993–2014),
  `wgpu-types/src/features.rs` (names for bits 29–31).

Method: line-by-line rule comparison, then an independent second model for the rules
that are easy to get subtly wrong (binding counters, buffer→buffer, overlap) and
order-probe vectors for the pipeline orchestrator.

---

## 3. Rule matrix — bind-group completion (`src/bind_group.rs`)

### 3.1 Per-entry additions in `validate_bind_group_layout_entry`

Upstream `create_bind_group_layout_impl` entry loop (`C-device:3127–3353`), same
position in the match as the previous batch; only the two new arms and the
`ArrayUnsupported` path changed:

| rule | upstream | port |
|---|---|---|
| `AccelerationStructure { vertex_return }`: `require_acceleration_structures()` first, then `vertex_return` → `EXPERIMENTAL_RAY_HIT_VERTEX_RETURN`; array feature `ACCELERATION_STRUCTURE_BINDING_ARRAY`; not writable | 3247–3265 | 929–959: `features.intersects(RAY_TRACING_PIPELINES \| RAY_QUERY)` passes; `vertex_return` requires `EXPERIMENTAL_RAY_HIT_VERTEX_RETURN`; `(Some(ACCELERATION_STRUCTURE_BINDING_ARRAY), false)` |
| `ExternalTexture`: requires `EXTERNAL_TEXTURE`; array feature **None** → `count.is_some()` gives `ArrayUnsupported` | 3266–3276, 3291–3293 | 960–975: `features.missing(EXTERNAL_TEXTURE)` error; `(None, false)`; the count block returns `Entry{ArrayUnsupported}` |
| everything else (Buffer/Sampler/Texture/StorageTexture, count, visibility, mesh/ray/writable storage, accumulated features then downlevel) | unchanged from batch 2 | unchanged lines 790–1060 |

* **Order:** the two new feature gates are inside the `ty` match, so they precede
  `count`, unknown visibility, stage features and the accumulated `require_features` —
  matching upstream. `ArrayUnsupported` is now reachable (ExternalTexture + count) and
  is emitted after the `EXTERNAL_TEXTURE` feature gate (upstream order).
* **Payload adaptation (documented):** when neither ray feature is enabled, upstream's
  `require_acceleration_structures` tries RAY_QUERY then RAY_TRACING_PIPELINES, so its
  `MissingFeatures` carries only the last attempted feature; the port reports the whole
  missing disjunction (`EXPERIMENTAL_RAY_QUERY | EXPERIMENTAL_RAY_TRACING_PIPELINES`),
  following the crate's existing convention. `vertex_return` carries its single bit.
  Tests pin the port convention (`acceleration_structure_requires_either_ray_feature`,
  `…gate_precedes_vertex_return_count_and_visibility`).
* `BindingType::has_dynamic_offset` returns `false` for the new variants; `BindingType`
  is still `Copy`/`PartialEq`.

### 3.2 `PerStageBindingTypeCounter` (mirror of upstream 414–505)

* Seven fields: vertex, fragment, compute, ray_generation, miss, any_hit, closest_hit.
  **Task/mesh visibility contributes to no bucket** (upstream has no such fields);
  dynamic-buffer totals are visibility-independent.
* `add` adds `count` (saturating) to each contained tracked stage. `max` returns
  `(BindingZone::Stage(stage-set), max)` where **every** stage equal to the maximum is
  OR'd in (so an all-zero counter reports all seven stages) — literal upstream `max`.
  `validate(limit, kind)` uses `limit < count` (inclusive limit).
* `merge` adds **only** vertex/fragment/compute (upstream's literal `merge`; ray fields
  untouched).
* Verified by the audit's independent counter/model and by bind-group tests
  (`per_stage_counter_*`).

### 3.3 `BindingTypeMaxCountValidator` (mirror of upstream 509–730)

`add_binding` allocation verified arm-by-arm against upstream:

* `count = binding.count.unwrap_or(1)`; `Some(0)` gives 0.
* If `count.is_some()` (array): only `binding_array_elements += count` (+ `has_bindless_array
  = true`); additionally `binding_array_sampler_elements` for `Sampler` and
  `binding_array_acceleration_structure_elements` for `AccelerationStructure`; **nothing
  else** (element-type counters, dynamic totals and uniform counter are untouched).
* Non-array: Buffer Uniform → `uniform_buffers`; Storage → `storage_buffers`; dynamic
  uniform/storage also add to the pipeline totals regardless of visibility; Sampler,
  Texture, StorageTexture, AccelerationStructure to their counters; ExternalTexture
  conservatively adds `count*4` sampled textures, `count` samplers, `count` uniform
  buffers (it therefore triggers the uniform-buffer binding-array conflict).
* `validate` order exactly upstream's 12 checks: dynamic uniform → dynamic storage →
  sampled textures → samplers → storage buffers → storage textures → uniform buffers →
  binding-array elements → binding-array sampler elements → binding-array acceleration
  elements → acceleration structures → combined buffers+acceleration (skipped when
  `strict_webgpu_compliance`). Each per-stage check reports the max stage set; failures
  carry `{kind, zone, limit, count}`. Limits are inclusive.
* `buffers_and_acceleration_structures` = `uniform + storage + accel` using the literal
  merge (v/f/c only); `buffers_and_acceleration_structures_in_vertex_stage` exposes the
  vertex value.
* `merge`: sums dynamic totals and all counters, but per upstream does **not** propagate
  `has_bindless_array`; per-counter merge is v/f/c only.
* `validate_binding_arrays`: if `has_bindless_array` and any non-array dynamic buffer
  total > 0 → `ContainsBothBindingArrayAndDynamicOffsetArray`; else if
  `has_bindless_array` and `uniform_buffers.max().1 > 0` →
  `ContainsBothBindingArrayAndUniformBuffer`.
* `validate_bind_group_layout_with_options` order: slice-order duplicate pre-pass →
  per-entry validation in **ascending binding order** → `add_binding` for same sorted
  entries → `validate(&limits, options.strict_webgpu_compliance)` (error wrapped in
  `TooManyBindings`) → `validate_binding_arrays`. Upstream `create_bind_group_layout_impl`
  (after `EntryMap::from_entries`) runs the entry loop, then builds the count validator
  in `entry_map.values()` order, calls `validate(&limits, instance_flags)` and
  `validate_binding_arrays()`. Duplicate > per-entry > count > binding-array conflict.
* `BindGroupLayoutValidationOptions { strict_webgpu_compliance }` defaults to `false`
  (upstream's `InstanceFlags::STRICT_WEBGPU_COMPLIANCE` is opt-in; `InstanceFlags` itself
  is not in the pinned excerpt — see F5). `true` skips only check 12.
* Verified: 20 000 random entries × random count limits (model and port agree on every
  error/Ok and on binding-array conflicts), 5 000 random merges, plus 36 new
  bind-group tests.

### 3.4 Query-buffer / other holes

`add_binding` takes `BindGroupLayoutEntry` (the port's count is `Option<u32>`, not
`NonZeroU32`); `Some(0)` is representable and follows upstream's array branch with
count 0. No hidden validation was added around it. The final batch did not change the
dynamic-offset validator.

---

## 4. Rule matrix — `src/copy_command.rs` (four copy commands + overlap)

Upstream `wgpu-core/src/command/transfer.rs`; validator order was compared line by line.

### 4.1 `validate_buffer_to_buffer` (port 775–893; upstream 1102–1258)

1. `same_buffer` → `SameSourceDestinationBuffer`.
2. Source usage `COPY_SRC` → `MissingBufferUsage{side: Src, actual, expected}`.
3. Destination usage `COPY_DST` → `MissingBufferUsage{side: Dst, …}`.
4. `src_offset > src.size` → `BufferStartOffsetOverrun{start_offset, buffer_size, side: Src}`.
5. `size = size.unwrap_or(src.size - src_offset)`.
6. `size % 4 != 0` → `UnalignedCopySize(size)`.
7. `src_offset % 4 != 0` → `UnalignedBufferOffset(src_offset)`.
8. `dst_offset % 4 != 0` → `UnalignedBufferOffset(dst_offset)`.
9. Without `DownlevelFlags::UNRESTRICTED_INDEX_BUFFER`: if either usage has `INDEX` and
   either has `VERTEX|UNIFORM|INDIRECT|STORAGE` → `MissingDownlevelFlags(UNRESTRICTED_INDEX_BUFFER)`.
10. `size > src.size - src_offset` → `BufferEndOffsetOverrun{side: Src}`.
11. `dst_offset > dst.size` → `BufferStartOffsetOverrun{side: Dst}`.
12. `size > dst.size - dst_offset` → `BufferEndOffsetOverrun{side: Dst}`.
13. zero-size copy is a valid no-op after all checks.

Verified by an independent 20 000-sample model (`buffer_to_buffer_matrix_matches…`) with
literal usage/downlevel bits; the payload `side` names (`CopySide::Src` / `Dst`) are the
port's existing spelling. Test gaps: none found; `copy_command_tests` covers same-buffer
first, usage order, start/default-size order, alignment order, index restriction,
overruns, zero size, u64::MAX.

### 4.2 `validate_buffer_to_texture` (port 895–965; upstream 1260–1380)

1. `validate_texture_copy_range(destination, texture, Dst, copy_size)` (before usage).
2. source buffer usage `COPY_SRC`; 3. destination texture usage `COPY_DST`.
4. `validate_texture_copy_dst_format(texture.format, destination.aspect)`.
5. `validate_texture_buffer_copy(format, aspect, sample_count, layout, aligned=true,
   features)` — port recomputes the aspect mask from the requested aspect instead of
   taking `dst_base.aspect`; equivalent for every valid aspect (single-aspect `All` on
   non-combined/non-planar, `DepthOnly`/`StencilOnly` on the matching format, one plane
   for NV12/P010; `All` on combined/multi-planar → `CopyAspectNotOne` in both).
6. `validate_linear_texture_data(layout, format, destination.aspect, src_buffer.size,
   Src, copy_size)`.
7. depth/stencil destination + `!ctx.depth_texture_and_buffer_copies` →
   `MissingDepthTextureAndBufferCopies` (port-specific payload for upstream
   `MissingDownlevelFlags(DEPTH_TEXTURE_AND_BUFFER_COPIES)`), after layout/bounds and
   before zero-size return.
8. zero-size → `Ok(())`.

### 4.3 `validate_texture_to_buffer` (port 967–1040; upstream 1382–1508)

1. `validate_texture_copy_range(source, texture, Src, copy_size)`.
2. source texture usage `COPY_SRC`.
3. Upstream's redundant `source.mip_level >= mip_level_count` → `InvalidMipLevel` is
   **omitted**: step 1 already returns `InvalidTextureMipLevel` for that input
   (unreachable; documented).
4. `validate_texture_copy_src_format`.
5. `validate_texture_buffer_copy(..., aligned=true, features)`.
6. `validate_linear_texture_data(..., dst_buffer.size, Dst, copy_size)`.
7. depth/stencil source + `!depth_texture_and_buffer_copies` →
   `MissingDepthTextureAndBufferCopies` (upstream requires the downlevel flag **before**
   the destination buffer usage; port preserves that order).
8. destination buffer usage `COPY_DST` → `MissingBufferUsage{side: Dst}`.
9. zero-size → `Ok(())`.

### 4.4 `validate_texture_to_texture` (port 1042–1149; upstream 1510–1734)

1. source range; 2. destination range (`validate_texture_copy_range`; result dropped).
3. copy-compatible formats via a port of upstream's `copy_format` closure:
   explicit plane aspect → `(aspect_specific_format, aspect_specific_format)`, otherwise
   `(format, remove_srgb_suffix(format))`; mismatch → `TextureFormatsNotCopyCompatible
   { src_format, src_multi_planar, dst_format, dst_multi_planar }` with
   `src_format`/`dst_format` the plane formats when planes are selected.
   `copy_format` returns `InvalidTextureAspect` instead of upstream's `expect` for an
   unreachable invalid plane aspect (documented non-panicking adaptation).
4. `same_texture` → `validate_copy_within_same_texture(src, dst, src.format,
   src_range.array_layer_count)`.
5. depth/stencil source and `FormatAspects::new(src.format, src.aspect) !=
   FormatAspects::from_format(src.format)` → `CopySrcMissingAspects`.
6. the same for the destination → `CopyDstMissingAspects`.
7. sample counts differ → `SampleCountNotEqual{src_sample_count, dst_sample_count}`.
8. source usage `COPY_SRC`; 9. destination usage `COPY_DST`; 10. zero-size → `Ok(())`.

The port uses `FormatAspects::new(format, aspect)` where upstream uses
`CopyRange::hal_base.aspect`; the latter is exactly `hal::FormatAspects::new(format,
aspect)` (upstream `validate_texture_copy_range` line 498), so the comparisons are
equivalent. No dimension-equality check is added (upstream has none).

### 4.5 `validate_copy_within_same_texture` (port 1151–1186; upstream 663–695)

1. aspect masks disjoint → `Ok(())`;
2. layer ranges disjoint: `src.z >= dst.z + array_layer_count || dst.z >= src.z +
   array_layer_count` → `Ok(())` (port uses `saturating_add`; equal for validated
   ranges, total for direct calls);
3. mip levels differ → `Ok(())`;
4. else `InvalidCopyWithinSameTexture{src_aspects, dst_aspects, src_origin_z,
   dst_origin_z, array_layer_count}` with raw `TextureAspect`s and the supplied
   `array_layer_count` (the source range's; D1/D3 → 1, D2 → copy depth → **D3 z-overlap
   quirk reproduced**: distinct z starts do not overlap for the helper because the
   count is 1).
Verified by an independent 20 000-sample model over 8 formats × 6 aspects × z/count/mip
ranges, including `u32::MAX` saturation, plus the explicit D3 quirk probe.

### 4.6 Error model / deviations

`CopyCommandError` contains all 26 `TransferError` variants plus the command-level ones
(`SameSourceDestinationBuffer`, `MissingBufferUsage`, `MissingTextureUsage`,
`InvalidCopyWithinSameTexture`, `UnalignedCopySize`, `CopySrcMissingAspects`,
`CopyDstMissingAspects`, `TextureFormatsNotCopyCompatible`, `MissingDownlevelFlags`,
`MissingDepthTextureAndBufferCopies`, `SampleCountNotEqual`); `From<TransferError>` maps
every variant. Port additions/adaptations (all documented at the enum/module):
`side` on missing-usage errors; `MissingDepthTextureAndBufferCopies` boolean;
explicit `UnsupportedFormatAspect`/`InvalidBlockDimensions`/`InvalidFormatAspect` in
place of upstream `expect`/division-by-zero for lower-level misuse; omitted host/driver
work (`same_device`, lifetime/map state, initialization, barriers, HAL calls,
external-texture paths, `InvalidMipLevel` duplicate, `MemoryInitFailure`,
`BufferNotAvailable`).

---

## 5. Rule matrix — `src/pipeline.rs` (render-pipeline fixed-function state)

Upstream `Device::create_render_pipeline_or_error_inner` 4758–5172.
Port entry points: `validate_render_pipeline_state` (orchestrator), plus per-stage
helpers. Order is the defining property; the orchestrator runs:

| # | rule (upstream order) | upstream | port |
|---|---|---|---|
| 1 | `color_targets.len() > limits.max_color_attachments` → `ColorAttachment(TooMany{given, limit})`; `None` slots count | 4771–4772, 2267–2280 | 2467–2476; `check_color_attachment_count` 1949–1962 |
| 2 | independent blend: collect `Some` targets; if ≥2 and any later differs from first in `write_mask` or `blend` → require `INDEPENDENT_BLEND` | 4774–4785 | `validate_independent_blend` 1971–2012 → `MissingCapability(IndependentBlend)` |
| — | *(vertex buffers — validated by `crate::vertex`, omitted here by design)* | 4787–4920 | — |
| 3 | primitive: strip index only on strip topologies → `StripIndexFormatForNonStripTopology`; `unclipped_depth` → DEPTH_CLIP_CONTROL; `PolygonMode::Line` → POLYGON_MODE_LINE; `Point` → POLYGON_MODE_POINT; `conservative` → CONSERVATIVE_RASTERIZATION; `conservative && polygon_mode != Fill` → `ConservativeRasterizationNonFillPolygonMode` | 4922–4951 | `validate_primitive_state` 1852–1904 |
| 4 | per `Some` color target (full-slice index incl. `None`), first failing: (a) unknown write-mask bits → `ColorState{InvalidWriteMask}`; (b) `describe_format_features`: required features missing → top-level `MissingFeatures`; (c) not RENDER_ATTACHMENT → `FormatNotRenderable`; (d) blend && !BLENDABLE → `FormatNotBlendable`; (e) no COLOR aspect → `FormatNotColor`; (f) `sample_count > 1` && !`sample_count_supported` → `InvalidSampleCount{count, format, supported}`; (g) blend factor/op checks: `Src1*` requires DUAL_SOURCE_BLENDING and is only allowed on target 0 (`BlendFactorOnUnsupportedTarget` otherwise); `Min`/`Max` requires factor `One` (`InvalidMinMaxBlendFactor`) | 4953–5037 | `validate_color_target_states` 2083–2213, `validate_blend_factors` 2015–2078 |
| 5 | after targets: dual-source on target 0 && `color_targets.len() > 1` (incl. `None` slots) → `DualSourceBlendingWithMultipleColorTargets{count}` | 5039–5046 | 2152–2157 |
| 6 | `validate_color_attachment_bytes_per_sample(Some formats, limit)`: per format byte-cost then alignment rounding (`total = total.next_multiple_of(alignment) + byte_cost`); > limit → `ColorAttachment(TooManyBytesPerSample{total, limit})` | 5048–5056, 2287–2308 | 2254–2309; tables 1310–1487 match pinned `wgpu-types` `target_pixel_byte_cost` / `target_component_alignment` arm-for-arm |
| 7 | depth/stencil (if `Some`): not depth/stencil → `FormatNotDepthOrStencil`; required features → top-level `MissingFeatures`; not RENDER_ATTACHMENT → `FormatNotRenderable`; depth aspect → `depth_write_enabled` must be `Some` (`MissingDepthWriteEnabled`), and `depth_write_enabled \|\| front.depth_fail_op != Keep \|\| back.depth_fail_op != Keep` requires `depth_compare: Some` (`MissingDepthCompare`); no depth aspect but `is_depth_enabled()` → `FormatNotDepth`; `stencil.is_enabled()` without stencil aspect → `FormatNotStencil`; `sample_count > 1` unsupported → `InvalidSampleCount{count, format, supported}`. Then outside the wrapper: `bias.clamp != 0.0` requires `DEPTH_BIAS_CLAMP`; `(bias.is_enabled() \|\| clamp != 0.0) && !topology.is_triangles()` → `DepthBiasWithIncompatibleTopology` | 5059–5148 | `validate_depth_stencil_state` 2319–2394 |
| 8 | no color targets and no depth/stencil → `NoTargetSpecified` | 5150–5152 | 2506–2518 |
| 9 | `multisample.count == 0 \|\| > 32 \|\| !is_power_of_two` → `InvalidSampleCount(count)` — **last**, after per-format sample checks and `NoTargetSpecified` | 5166–5172 | `validate_multisample_state` 1930–1939, called last |

Upstream stages deliberately **not** ported (documented in the module header): shader
modules / stage interfaces / inter-stage matching, color-output existence and
`check_color_attachment_compatibility` in the pipeline path (the helper itself is
ported and testable directly), pipeline layout, bind-group compatibility, vertex state
(see `crate::vertex`), multiview mask, post-validation HAL flags (`BLEND_CONSTANT`,
`STENCIL_REFERENCE`, `WRITES_DEPTH`, `WRITES_STENCIL`), device/resource state and HAL
calls. Upstream does **not** validate `MultisampleState::mask` or
`alpha_to_coverage_enabled` in this excerpt and the port does not either.

Data-model checks: `BlendFactor::uses_{second_blend_source,source_alpha}`,
`BlendComponent`/`BlendState` constants/defaults, `ColorWrites` bits/unknown-bits
(`ALL = 0xF`), `ColorTargetState::from(format)`, primitive topology predicates
(`is_strip`, `is_triangles`), defaults (TriangleList, Ccw, Fill, count 1, mask
`u64::MAX`, `StencilFaceState::IGNORE` = Always/Keep, `StencilOperation::Keep`,
`CompareFunction::Always`), `StencilState::is_enabled`/`is_read_only`/`needs_ref_value`,
`DepthStencilState::is_depth_enabled`/`is_depth_read_only`, `DepthBiasState::is_enabled`
and `IndexFormat::byte_size` all match the pinned sources (checked against
`wgpu-types/src/render.rs`).

`NumericType::from_texture_format` matches upstream `validation.rs:1123–1205` arm for
arm on all 118 formats (including compressed formats, `Rgb9e5Ufloat` → Tri Float,
`R64Uint` → Scalar Uint kind), and `compatible_with_shader_output` matches
`validation.rs:1207–1221` (kind equality, scalar covered by scalar/vector, vector
covariance, matrix equality); `check_color_attachment_compatibility` checks the format
type and then the **color** component's `src_factor`/`dst_factor` for source-alpha use
with a non-Quad output (`"source"` / `"destination"`), matching
`validation.rs:1224–1252`. Deviations (`NumericType` carries kind not width; `None` for
depth/stencil/NV12/P010 → `FormatNotColor` instead of panic; `ColorStateError` target
`u32`; single `supported` sample list instead of upstream's two) are documented and
do not change in-domain results.

Pipeline order probes in the auditor file confirm 11 vectors independently (count
before independent blend; independent blend before primitive; primitive before color;
color before bytes/depth; bytes before depth; `NoTargetSpecified` before sample count;
top-level sample count last; dual-source index incl. `None` slots; dual-source
multi-target incl. trailing `None`; `Min`/`Max` factor order; bias clamp gate then
topology; `check_color_attachment_count` boundary).

---

## 6. Demo deliverables audit

### 6.1 `examples/demo.rs`

* `cargo run --locked --example demo -- --quiet` → `PASS 16/16 scenarios passed.`,
  exit 0 (compiled clean). `--json` exit 0, valid JSON:
  `schema: rattlegpu.demo.report.v1`, `summary {total:16, passed:16, failed:0,
  expected_accept:8, expected_reject:8, all_passed:true}`; 16 scenarios (texture ×2,
  view ×2, vertex ×2, bind group ×2, dynamic offsets ×2, copy range ×2, sampler ×2,
  limits ×2). `--help` rc 0; `--bogus` rc 2; default human report rc 0 and prints the
  expected/reported verdicts; `--color=always` path exists; `--version`/`--no-color`
  handled by the parser (not all re-run; help text matches).
* The scenarios call the real `wgpu_rattle` validators (imports and checks read);
  the capability/format-feature context is documented in the header and in
  `docs/demo.md`. No defect found in the CLI demo.

### 6.2 `docs/index.html` / `demo.js` / `demo.css` / `demo.md`

* Static checks (auditor, Python + JavaScriptCore): 60 ids all unique; all 37
  `byId`/`getElementById` targets used by `demo.js` exist in the HTML; 8 `href="#…"`
  anchors resolve; local refs are only `demo.css` and `demo.js` (both exist); one
  `<script src="demo.js">`; zero `http(s)://` URLs in `demo.js` (no network code).
  `SYNTAX_OK` from `jsc` (JavaScriptCore) on `docs/demo.js`.
* JS model (`jsc` with a shim `module`): exports `validateTexture`, `calcCopyLayout`,
  `checkLimits`, presets, tables. `USAGE` bits match `src/flags.rs` (1/2/4/8/16/32);
  `LIMIT_KEYS` has 61 entries and the 12 count limits are present; FORMAT_META for
  Rgba8Unorm/Bc1RgbaUnorm/NV12/Depth24PlusStencil8 has plausible block/plane/MSAA/
  feature fields. Running the 6 texture presets, 7 copy presets and 5 limits presets
  produced accept/reject verdicts consistent with their preset names (e.g.
  `valid-rgba8` accept, `bc1-bad-width` reject `NotMultipleOfBlockWidth`,
  `depth-d1` reject `InvalidDepthDimension`, `nv12-valid` accept). This is a
  **limited mirror** (texture/copy-layout/limits only; 10 formats) and is not the
  authoritative implementation — the page and `docs/demo.md` say so.
* **F1 (stale static statistics) — RESOLVED (demo agent, 00:47).** At 00:26 the page
  still showed **443** Cargo tests, the old proof (`259 s`, `247,768 B`, `0b230298…`,
  15-file proof crate / 14 modules, 42 `proof_wgpu::` symbols, src `ee8a7aee…`), and the
  old test mix. The refreshed `docs/index.html` (61 075 B, 00:47) now carries **619**
  tests (614 + the audit file), **336 s / 295 592 B / `d6ce51c7…`**, **17-file proof
  crate / 16 modules**, smoke **523 744 B / `6a8beb4d…` / BuildID `94073e45…`**, smoke
  tree `b5c473c1…`, 15 377 B main, src `8084e13a…`, the new 73-symbol/full-coverage
  narrative and the new test mix (unit 14, bind group 102, copy commands 53, pipeline
  82, final-batch audit 5, ...). The auditor re-ran the static checks after the refresh
  (60 unique ids, 37/37 `byId` targets, 8/8 anchors, local assets only, no external JS
  URLs): all pass; old values are absent. The page's JS model is unchanged (limited
  mirror; no test-count constants). No code defect; the stale-data finding is closed.
* **F2 evidence caveat — RESOLVED (task-24, see §7.3/§8 F2):** the earlier (51-symbol)
  smoke covered `bind_group` broadly but only `copy_command::validate_buffer_to_buffer`
  and `pipeline::{validate_multisample_state, check_color_attachment_count}`. The smoke
  now calls all four copy commands, the overlap helper and the full
  `validate_render_pipeline_state`; the proved ELF has **73** symbols including every
  final-batch validator. The earlier proof is archived as `proof/final-batch-first/`.
* **F4 (demo.md claim re audit method):** `docs/demo.md` §6 records the demo author's
  verification (Node 24.22.3, `node --check`, 1,417-case JS-vs-Rust harness, headless
  Chrome screenshots, interactive checks). This host has **no Node/Chrome**; the auditor
  could not re-run those; syntax, static DOM/JS checks, presets and the Rust CLI were
  verified with JavaScriptCore + Python instead. The claim is therefore taken as
  recorded, not independently reproduced. The page itself has no build step; opening it
  offline is enough.

---

## 7. Rattle evidence — final batch, fully-extended smoke (current)

The current accepted evidence is the **fully-extended smoke** run: `src/` is unchanged
(`8084e13a…`), the smoke main was extended at 00:39 and the proof re-ran at 00:40:08.
It supersedes `proof/final-batch-first/` (the 386 s `1187e90b…` proof whose smoke did
not reach the texture copy commands or the pipeline state validators — the original F2
caveat), which in turn superseded `proof/batch-2/` (`0b230298…`) and
`proof/batch-2-first/` (`77043f08…`). `proof/README.txt` and `proof/SHA256SUMS` were
regenerated at 00:46 for this snapshot.

### 7.1 Native arm64 stage-1 build

* For the unchanged final `src/` the full stage-1 build took **35 s** (lead-reported;
  `wgpu_rattle` / `--tests` objects carry mtime 00:22). After the 00:39 smoke extension
  (only `tools/rattle-smoke/src/main.rs` changed) the persisted
  `build/rattle-arm64/summary.txt` is the **smoke-only rebuild**: date
  `2026-12-19T16:39:59Z`, **5 s** total; `wgpu_rattle` 4 steps cached (0 s); smoke
  interface 0 s / object 1 s / link 1 s (2 s); **`RATTLE BUILD OK`**; 31 artifacts;
  `build/rattle-arm64/SHA256SUMS` verifies (RC 0).
* Fingerprints: `src/` **`8084e13a32a07901904351f5a1cb6f84b47b7d1c417eb0ad3998e016f8446e56`**
  (= current `rattle_tree_hash src`; unchanged), `tools/rattle-smoke/src`
  **`b5c473c1e77d16731fc6920ef41e43bd72178cf2dbb5369d9ac4cd9ce9050196`** (was
  `97752894…` before the extension), `rattle/library/third_party` `d3b8b36a…`;
  stage-1 compiler `6678f0ef…` (verified).
* Smoke ELF: **523 744 B (511.5 KiB), SHA-256
  `6a8beb4ddb445eb9695daeda97a1832226468ff6d2aa46c51b737d3683c96d61`**, BuildID
  `94073e45cceafad1`. The auditor ran `qemu-x86_64` in the VM → **exit 0**.
* Establishes parse/type-check/lower + link only (no verdict). `--tests` bodies were
  compiled at the full build (stage 1 only; not executed, not proved).

### 7.2 Fresh full `--proved` run (fully-extended smoke)

* `./scripts/rattle-arm64/prove.sh`; run date `2026-12-19T16:40:08Z`, finished 00:45;
  **`RATTLE PROOF OK`**; `rattle-run --proved --build-only --threads 2` **exit 0 in
  336 s**; host `real 5m36.272s`, `user 6m27.342s`, `sys 0m3.484s`; stderr only the two
  `antt: memory is short` notices; `rattle-proof-run.*` empty; `rattle-proof-wgpu.out`
  = guest path; `.err` = notices + timing; matches
  `build/rattle-arm64/proof/proof-summary.txt`.
* Proof crate: **17 `.rs` files** (16 modules + `main.rs`), tree hash
  **`e9a15f6a5195beade1f04dbf131cd8f1636719c8800c934ef9846eca6ed2dcf4`**, generated from
  `src/` `8084e13a…` + smoke `b5c473c1…`; `main.rs` **15 377 B**. All 16 module files
  are **byte-identical to current `src/*.rs`** (`cmp` clean; `bind_group.rs` 74717 B,
  `copy_command.rs` 52524 B, `pipeline.rs` 95449 B, `flags.rs` 13261 B); `main.rs`
  regenerates exactly from `lib.rs` minus the `#[cfg(test)] mod tests;` pair plus the
  extended smoke main (15377 B, re-derived and compared); `lib.rs`, `tests.rs` excluded.
* Proved ELF: **295 592 bytes**, SHA-256
  **`d6ce51c727e926707f87317f727827d2286d935570ad982f775eebf659808b8d`**, `ELF 64-bit LSB
  pie executable, x86-64, static-pie linked`, BuildID **`a129ffa1d200f3ea`**, not
  stripped. `build/rattle-arm64/proof/proof_wgpu.bin` and
  `/Users/xiaojun/rattle/local/proof-wgpu/proof_wgpu.bin` identical. The lead's script
  ran it under qemu exit 0; the auditor independently ran
  `qemu-x86_64 /Users/xiaojun/rattle/local/proof-wgpu/proof_wgpu.bin` in the VM
  (`sha256sum` `d6ce51c7…`, **PROOF_QEMU_EXIT=0**). Differs from `1187e90b…` (previous
  final-batch-first), `0b230298…` (batch 2) and `77043f08…` (pre-fix).
* `build/rattle-arm64/proof/SHA256SUMS`: **82 entries**, covering all 82 files under
  `proof/` except itself (17 src, ELF, 4 logs, summary, README, `final-batch-first/`
  25, `batch-2/` 4, `batch-2-first/` 22, `lead-manual/` 4, `phase-1/` 3);
  `shasum -a 256 -c` → 82/82 OK, RC 0.
* Guest cache (`~/.cache/rattleup/proof_wgpu-aaa8a771a68147d1/`): `proof_wgpu.rtb`
  1 024 521 B sha `8218ffe8…` (00:40), `proof_wgpu.rtg` 545 081 B sha `3b2ff186…`
  (00:40), `proof_wgpu.theorem` **74 360 270 B** sha `33b8b12f…` (00:44; previous
  final-batch-first theorem 74 349 853 B; batch-2 51 121 124 B; phase 1 34 366 838 B),
  verdict ELF 295 592 B (00:45). The theorem names every final-batch function:
  `validate_buffer_to_buffer` 48×, `validate_buffer_to_texture` 43×,
  `validate_texture_to_buffer` 43×, `validate_texture_to_texture` 44×,
  `validate_copy_within_same_texture` 45×, `validate_render_pipeline_state` 45×,
  `validate_primitive_state` 55×, `validate_color_target_states` 44×,
  `validate_depth_stencil_state` 52×, `validate_multisample_state` 46×,
  `validate_bind_group_layout_with_options` 45×, `BindingTypeMaxCountValidator` 736×;
  `rtb` has `proof_wgpu::copy_command::…` (120), `::pipeline::…` (637) and
  `::bind_group::…` (358) bodies.

### 7.3 Proved-ELF reachability — F2 resolved: all final-batch validators are now in the ELF

The smoke main (00:39, 458 lines) now calls **all four copy commands, the overlap
helper and the full `validate_render_pipeline_state`** (in addition to the earlier
`validate_buffer_to_buffer`, `validate_multisample_state` and
`check_color_attachment_count` checks), with valid inputs whose `Err` arms return
exit codes 95–102.

`strings` on the proved ELF: **73 `proof_wgpu::` symbols** (51 in the previous
final-batch-first proof; 42 in batch 2). The new reachable final-batch code:

* `copy_command`: `copy_format`, `impl-From-TransferError-for-CopyCommandError::from`,
  `validate_buffer_to_buffer`, `validate_buffer_to_texture`,
  `validate_texture_to_buffer`, `validate_texture_to_texture`,
  `validate_copy_within_same_texture` — **all five validators**;
* `pipeline`: `validate_blend_factors`, `validate_color_attachment_bytes_per_sample`,
  `validate_color_target_states`, `validate_depth_stencil_state`,
  `validate_independent_blend`, `validate_multisample_state`,
  `validate_primitive_state`, `validate_render_pipeline_state`, plus
  `impl-DepthStencilState::is_depth_enabled`, `impl-StencilState::is_enabled`,
  `impl-PipelineValidationContext::describe_format_features`,
  `impl-PipelineValidationContext::format_features_for` and the two `Drop` glue
  symbols;
* `copy`: `aspect_is_single` and `validate_texture_buffer_copy` became reachable;
  `flags::impl-TextureFormatFeatureFlags::supported_sample_counts`,
  `format::impl-TextureFormat::{has_depth_aspect, has_stencil_aspect}` appear too;
* `bind_group`: the same 8 count/array/layout/dynamic symbols as before.

`check_color_attachment_count`, `target_pixel_byte_cost` and
`target_component_alignment` do **not** have their own symbols (inlined into
`validate_render_pipeline_state` / `validate_color_attachment_bytes_per_sample`,
which are present); their code paths are covered by the reachable callers.
`validate_bind_group_layout` (non-options wrapper) remains inlined; the `_with_options`
form is the symbol.

So the qemu exit-0 run now executes the valid paths of the texture copy commands, the
overlap helper and the pipeline state orchestrator (primitive/independent-blend/color/
bytes/depth/multisample), not just bind-group and phase-0/1 code. The ELF hash responds
to final-batch code changes (`295 592 B / d6ce51c7…` vs `264 976 B / 1187e90b…`).

Residual (informational): the smoke calls only **valid** inputs, so invalid final-batch
paths are not executed by the witness (memory safety of all paths is the theorem's
claim); the smoke is still a sanity executable, not a test harness.

### 7.4 Meaning

* **Does:** Rattle `--proved` (bodies + theorem + verdict) exited 0 on a single-crate
  snapshot whose 16 module files are byte-identical to the reviewed final `src/` plus
  the fully-extended smoke main; the regenerated theorem names the final-batch
  functions; the proved ELF contains **all** final-batch validators (73 symbols) and
  differs from earlier proofs; qemu exit 0 executes their valid paths. This is Rattle's
  **Rust-dialect memory-safety verdict** for that crate.
* **Does not:** AnTT functional contracts (no `specs/`/`proofs/`), functional
  correctness, termination or panic-freedom; `src/tests.rs` (14 in-crate unit tests) and
  the 619 Cargo tests are outside the proof crate; stage 1 remains unproved (compile
  only); the proof ran the **full x86-64 Rattle under qemu**, not the native arm64
  stage-1 compiler.
* Provenance unchanged and re-checked: full-rattle release `rattle-3237c1496` /
  upstream `3237c1496bb7566637d2bacf51c67d8c984d4e56`, archive `71fce15c…`,
  `rattle.real` `f33002fb…` = `BUILD-INFO.compiler_sha256`, `checked.tar.gz`
  `5e7eba55…`; rattleup commit `9e70ea86…`. `prove.sh` re-verifies them each run;
  checksum-only provenance, no signature; download/extract not re-run.

---

## 8. Findings

Severity: **F1 and F2 are both resolved** (demo page refreshed at 00:47; smoke/proof
extended at 00:39–00:45 and re-verified). The remaining F3–F10 are Low/Info doc/gap/
evidence observations. **No functional code defect was found in the final batch.**

### F1 — LOW/MEDIUM (demo deliverable) — RESOLVED (demo agent, 00:47): `docs/index.html` refreshed to final statistics

* At 00:26 the page showed **443** Cargo tests (meta, hero stat, proof metric, test mix
  and `aria-label`), the old proof (`259 s`, `247,768 B`, `0b230298…`, 15-file proof
  crate / 14 modules, 42 `proof_wgpu::` symbols, src `ee8a7aee…`, "batch-2 validators")
  and the old test mix (bind group 66 etc.). The demo agent refreshed it at 00:47
  (61 075 B, SHA `112256d4…`): now **619** tests (614 + the audit file), **336 s /
  295 592 B / `d6ce51c7…`**, **17-file proof crate / 16 modules**, smoke **523 744 B /
  `6a8beb4d…` / BuildID `94073e45…`**, smoke tree `b5c473c1…`, 15 377 B smoke main,
  src `8084e13a…`, test mix unit 14 / bind-group 102 / copy-command 53 / pipeline 82 /
  final-batch audit 5 / ...; the narrative points at the final proof and the
  fully-extended smoke (all copy commands + pipeline orchestrator). Old values are gone
  (`grep` finds none of 443/0b230298/1187e90b/247,768/259 s/264,976).
* Auditor re-check after the refresh: 60 ids still unique, 37/37 `byId` targets exist,
  8/8 anchors resolve, only local `demo.css`/`demo.js`, one local `<script>`, no external
  URLs in `demo.js` — all pass. `docs/demo.md` remains accurate ("16 scenarios"; no
  test-count/proof-hash claims).
* No code defect; cosmetic/deliverable-data issue closed. Recommendation for the future:
  generate the stats blocks from a single data source (or add a simple substitution
  check) so the page cannot drift again.

### F2 — INFO / EVIDENCE — RESOLVED (task-24): fully-extended smoke now puts every final-batch validator in the proved ELF

* **Original caveat (final-batch-first run, 386 s, `1187e90b…`, archived at
  `proof/final-batch-first/`):** the smoke reached only `copy_command::
  validate_buffer_to_buffer` and `pipeline::{validate_multisample_state,
  check_color_attachment_count}`, so the ELF had 51 `proof_wgpu::` symbols and lacked
  the texture copy commands, the overlap helper and the pipeline state validators (they
  were theorem-only and not executed by qemu).
* **Resolution (lead, 00:39–00:45; verified by the auditor under task-24):**
  `tools/rattle-smoke/src/main.rs` is now 458 lines / 13 653 B (tree hash
  `b5c473c1…`); it calls `validate_buffer_to_buffer`, `validate_buffer_to_texture`,
  `validate_texture_to_buffer`, `validate_texture_to_texture`,
  `validate_copy_within_same_texture` and `validate_render_pipeline_state` (the
  previously called `validate_multisample_state` / `check_color_attachment_count` stay)
  with valid inputs (Err → exit codes 95–102). The proved ELF has **73 `proof_wgpu::`
  symbols** (was 51); see §7.3 for the full new set. The qemu exit-0 run now executes
  those valid paths, and the ELF hash changed (`295 592 B / d6ce51c7…` vs `264 976 B /
  1187e90b…`).
* **Residual:** the smoke calls only valid inputs; invalid final-batch paths are not
  executed by the witness (memory safety of all paths is the theorem's claim). No code
  defect. README's "smoke 已覆盖最新 bind-group/copy-command/pipeline 验证入口" is now
  accurate for the entry points (all four copy commands + the pipeline orchestrator +
  the bind-group count/array path).

### F3 — INFO / DOC — documentation state at review time (00:54)

* Updated and consistent with the fully-extended snapshot: `README.md` (00:46: 619
  tests, 336 s, 295 592 B, `d6ce51c7…`), `docs/local-rattle-arm64.md` (00:46:
  fully-extended current; `e9a15f6a…`, main 15 377 B, smoke `b5c473c1…`; archives
  `final-batch-first`, `batch-2`, `batch-2-first`, `phase-1`, `lead-manual`),
  `docs/verification-plan.md` (00:46: 336 s, 295,592 B, `d6ce51c7…`),
  `build/rattle-arm64/proof/README.txt` (00:46: CURRENT = fully-extended; archives
  labelled historical), regenerated `proof/SHA256SUMS` (00:46), `docs/index.html`
  (00:47, F1). `docs/porting-roadmap.md` (00:40) has 619 tests and points at
  local-rattle; `docs/rattle-port-guide.md` (00:36) has no stale numeric claims.
* Still stale at 00:54: `src/lib.rs`'s crate-doc module list (still only the phase-0
  modules; `sampler`, `origin`, `view`, `vertex`, `bind_group`, `copy_command`,
  `pipeline` are exported but unlisted; doc only).
* `docs/phase1-batch2-review.md` remains the historical batch-2 report (its 443 count
  and 247 768 B proof are explicitly that snapshot). Earlier proofs are preserved in the
  archives and labelled historical in `proof/README.txt`.

### F4 — INFO — carried-over gap: bind-group storage-texture format `required_features` gate and single `format_features`

Unchanged from the batch-2 review (B2-2): `validate_bind_group_layout_entry` does not
call `describe_format_features(format).required_features` for a storage texture; it
only checks the caller-supplied `format_features.flags`. A layout with `R64Uint`
storage texture + `TEXTURE_ATOMIC`/write access and `STORAGE_WRITE_ONLY` flags returns
`Ok` even if `TEXTURE_INT64_ATOMIC` is absent (upstream returns `Entry{MissingFeatures}`).
The context still holds one `format_features` for a whole layout, so multi-format
storage layouts must be validated entry-by-entry. Documented as caller responsibility;
no helper/test. Not a new regression; still the main known gap of the layout validator.

### F5 — INFO — `InstanceFlags::STRICT_WEBGPU_COMPLIANCE` default is assumed

`BindGroupLayoutValidationOptions::default()` sets `strict_webgpu_compliance = false`,
documented as matching `InstanceFlags::default()` (flag opt-in). `InstanceFlags` is not
in the pinned excerpt, so the default could not be verified from `/tmp/wgpu-src`;
the upstream `validate` code itself is explicit (`if !flags.contains(STRICT) { combined
check }`), and the port models that condition exactly. Low risk.

### F6 — INFO — pipeline capability gates are port-local booleans; `downlevel` field unused

`PipelineCapabilities` carries 7 booleans for gates whose upstream constants are not in
`crate::flags` (`DEPTH_CLIP_CONTROL`, `POLYGON_MODE_LINE`, `POLYGON_MODE_POINT`,
`CONSERVATIVE_RASTERIZATION`, `INDEPENDENT_BLEND`, `DUAL_SOURCE_BLENDING`,
`DEPTH_BIAS_CLAMP`). Mapping table is in the module header; missing gates report
`PipelineValidationError::MissingCapability(name)` (payload adaptation). `features` is
read only through `format.required_features()`; `downlevel` is carried but no declared
flag is read. Documented; behavior matches upstream for the same boolean values. Note
this is a new surface: callers must set the booleans themselves.

### F7 — INFO — error payload adaptations (documented, no accept/reject change)

`ColorState` `target: u32` (upstream `u8`); `InvalidSampleCount` carries a single
`supported: Vec<u32>` from the supplied flags (upstream carries guaranteed +
adapter-specific lists); `DualSourceBlendingWithMultipleColorTargets` carries
`count: usize`; `MissingCapability` replaces upstream `MissingFeatures` /
`MissingDownlevelFlags` for the 7 gates; `MissingFeatures` carries missing bits rather
than the whole requested set; `validate_color_attachment_bytes_per_sample` returns
`UnsupportedTargetFormat` instead of `unwrap()` panic and saturates its total;
`NumericType::from_texture_format` returns `Option`; `check_color_attachment_compatibility`
maps non-color formats to `FormatNotColor`; `validate_color_targets` is a standalone
wrapper (no primitive step); `strip_index_format` check lives in
`validate_primitive_state`; `pipeline::VertexStepMode`, `CullMode` vs `Option<Face>`,
`ColorWrites` unknown bits etc. are port shapes. All documented in `src/pipeline.rs`.

### F8 — INFO — acceleration-structure missing-feature payload

Upstream `require_acceleration_structures()` (ray_tracing.rs:28–31) tries
`EXPERIMENTAL_RAY_QUERY` then `EXPERIMENTAL_RAY_TRACING_PIPELINES`; if both are absent
the error carries only the last attempted bit. Port reports the missing disjunction
(both bits). Equivalent pass condition; documented in the entry validation. Tests pin
the port payload.

### F9 — INFO — audit-file ownership note

`tests/phase1_batch2_audit.rs` was extended by the owner for the new `BindingType`
variants (acceleration/external branches, raised count limits, binding-array conflict
modelling) and still has 9 tests, all passing. The auditor did not author those edits;
they were read and spot-checked (the added `oracle_bgl_layout` conflict model matches
`validate_binding_arrays`'s two conditions, and the old per-entry oracle still guards
the batch-2 rules). The new `tests/phase1_final_audit.rs` is entirely auditor-written.

### F10 — INFO — audit oracle scope / unverified demo harness

* Independent models cover bind counts, buffer→buffer, overlap and pipeline order
  probes; they are **sampled/selected**, not exhaustive. The full copy-command path
  (texture copies) and full pipeline color/depth models were verified by line-by-line
  comparison + the owner's golden tests, not by a second complete implementation.
* The demo author's Node/Chrome/1,417-case harness could not be re-run here (no Node or
  Chrome installed); see §6.2/F4.
* Upstream `pipeline::ColorStateError`, `DepthStencilStateError`, `pipeline::VertexStep`
  declarations live in `wgpu-core/src/pipeline.rs` which is not in the pinned excerpt;
  names/payloads were checked from their use sites in `device/resource.rs` and
  `validation.rs`. Same for `InstanceFlags` (F5).
* No `rustc` release-mode / `--all-targets` run beyond `cargo test --locked`; the demo
  example was run via `cargo run --example demo`.

---

## 9. Tests, coverage and gaps

* Owner suites: `tests/bind_group_tests.rs` 102 (+36 final-batch tests: accel/external
  entry gates, all count validator behaviors, per-stage ties/saturation/merge quirks,
  array conflicts, layout payloads/boundaries), `tests/copy_command_tests.rs` 53 (all
  four commands, order/usage/alignment/overlap/D3/multi-planar/depth/downlevel/zero/
  overflow), `tests/pipeline_tests.rs` 82 (data model, predicates, all state rules,
  every ordering pair, bytes-per-sample, orchestrator precedence), plus the earlier 443.
* Auditor: `tests/phase1_final_audit.rs` — 5 tests / 20 000 + 5 000 + 20 000 + 20 000
  random samples + pipeline probes; all pass; 0 warnings.
  * bind-count model: 12 limit fields randomized from `{0,1,2,3,4,8,16,64,u32::MAX}`;
    validates errors in upstream order including zone sets, external ×4, arrays not
    counted as elements, dynamic totals only for non-arrays, strict flag, merge
    quirks, `validate_binding_arrays`; standalone per-stage counter ties/default.
  * b2b model: literal usage bits / downlevel bit; boundary offsets/sizes incl.
    `u64::MAX` and zero; 20 000 samples.
  * overlap model: hand aspect table for 8 formats; aspects included
    (color/depth/stencil/plane0/1/2), z/count at `u32::MAX`; 20 000 samples + D3 quirk.
  * pipeline order probes: 11 vectors (see §5) with a local format-feature context.
  * feature bits 29–31 distinct/positions.
* Remaining gaps (not defects): F4 format required-features gate; F5 strict default;
  unported shader/interface/pipeline-layout/multiview/post-validation HAL flags; no
  AnTT contracts; proof excludes `src/tests.rs` (14 unit tests) and the 619 Cargo
  tests; smoke executes valid paths only (F2 residual); JS mirror limited; audit models
  sampled.

---

## 10. Reproduce

```sh
cd /Users/xiaojun/wgpu
export PATH="$HOME/.cargo/bin:$PATH"

# full suite: 619 passed (614 + 5 audit), 0 failed, 1 ignored doc test, 0 warnings
cargo test --locked
cargo test --locked --test phase1_final_audit      # 5 audit tests
cargo test --locked --test bind_group_tests        # 102
cargo test --locked --test copy_command_tests      # 53
cargo test --locked --test pipeline_tests          # 82

# demo CLI
cargo run --locked --example demo -- --quiet       # PASS 16/16 scenarios passed.
cargo run --locked --example demo -- --json        # schema rattlegpu.demo.report.v1, 16/16
cargo run --locked --example demo -- --help        # rc 0
cargo run --locked --example demo -- --bogus       # rc 2

# source/smoke fingerprints
source scripts/rattle-arm64/lib.sh
rattle_tree_hash src                               # 8084e13a...
rattle_tree_hash tools/rattle-smoke/src            # b5c473c1...
rattle_tree_hash build/rattle-arm64/proof/src      # e9a15f6a...
shasum -a 256 src/copy_command.rs src/pipeline.rs src/bind_group.rs src/flags.rs

# stage-1 artifacts / sums
(cd build/rattle-arm64 && shasum -a 256 -c SHA256SUMS)

# proof artifacts
cat build/rattle-arm64/proof/proof-summary.txt
shasum -a 256 build/rattle-arm64/proof/proof_wgpu.bin   # d6ce51c7...
(cd build/rattle-arm64/proof && shasum -a 256 -c SHA256SUMS)

# independent qemu run (VM)
ssh -F /Users/xiaojun/.lima/rattle-alpine/ssh.config lima-rattle-alpine \
  'sha256sum /Users/xiaojun/rattle/local/proof-wgpu/proof_wgpu.bin; \
   qemu-x86_64 /Users/xiaojun/rattle/local/proof-wgpu/proof_wgpu.bin; echo PROOF_QEMU_EXIT=$?; \
   qemu-x86_64 /Users/xiaojun/wgpu/build/rattle-arm64/wgpu_rattle_smoke.elf; echo SMOKE_QEMU_EXIT=$?'

# proved-ELF symbols (73; all final-batch validators reachable — F2 resolved)
strings -n 8 build/rattle-arm64/proof/proof_wgpu.bin | grep "^proof_wgpu::" | sort -u

# theorem coverage (guest cache; 74 MB; grep -a)
ssh -F /Users/xiaojun/.lima/rattle-alpine/ssh.config lima-rattle-alpine \
  'cd ~/.cache/rattleup/proof_wgpu-aaa8a771a68147d1 && ls -la proof_wgpu.{rtb,rtg,theorem,bin} && \
   for n in validate_texture_to_texture validate_render_pipeline_state validate_bind_group_layout_with_options; do \
     printf "%s=%s " "$n" "$(grep -a -c "$n" proof_wgpu.theorem)"; done; echo'

# proof main.rs regeneration check (15377 B)
python3 - <<'PY'
import re
from pathlib import Path
lib=Path('src/lib.rs').read_text(); lib2,n=re.subn(r"#\[cfg\(test\)\]\s*\n\s*mod tests;\s*\n", "", lib, count=1)
lines=Path('tools/rattle-smoke/src/main.rs').read_text().splitlines()
while lines and (lines[0].startswith("//!") or lines[0].strip()==""): lines.pop(0)
gen=lib2.rstrip()+"\n\n"+"\n".join(lines).replace("use wgpu_rattle::","use crate::")+"\n"
print(gen==Path('build/rattle-arm64/proof/src/main.rs').read_text(), len(gen))
PY

# demo static checks (JavaScriptCore available at the path below on macOS)
JSC=/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc
$JSC -e 'try { new Function(readFile("docs/demo.js")); print("SYNTAX_OK"); } catch (e) { print("ERR " + e); }'
```

---

## 11. Unverified / residual risk

* Rattle verdict = memory-safety of the Rust-dialect proof bundle only (16 modules +
  smoke main); **not** AnTT functional contracts, functional correctness, termination or
  panic-freedom; tests excluded; stage 1 unproved; x86-64 full Rattle under qemu.
* Proved-ELF reachability (F2) is resolved: all four copy commands, the overlap helper
  and `validate_render_pipeline_state` are in the ELF/qemu run (73 symbols). Residual:
  the smoke executes only **valid** inputs; invalid final-batch paths are theorem-only.
* B2-2/F4 format-required-features gate; F5 strict-default assumption; capability gates
  are caller-supplied booleans; payload adaptations F7/F8.
* The owner's Node/Chrome demo verification was not re-run; `docs/index.html` was
  refreshed at 00:47 and static checks pass (F1 resolved). The only stale doc at 00:54
  is `src/lib.rs`'s module list (F3). `docs/local-rattle-arm64.md` and
  `proof/README.txt` were updated at 00:46 and are current.
* `pipeline.rs` references upstream types defined in `wgpu-core/src/pipeline.rs` and
  `InstanceFlags`, neither in the pinned excerpt; verified from use sites (`device/
  resource.rs`, `validation.rs`, `binding_model.rs`).
* Independent audit models are sampled; `copy_command` texture-copy paths and full
  pipeline color/depth state were compared line-by-line and against the owner's golden
  tests rather than a second complete implementation.
* The pinned excerpts are assumed to match commit `cf742e1d…`; `naga-types`/`wgpu-hal`
  tables were used directly.
* `src/` hash `8084e13a…` and `tests/phase1_final_audit.rs` hash `dae7f310…` cover the
  reviewed snapshot; any later edit invalidates them.
