# Phase-1 batch-2 independent review — texture view, vertex state, bind-group layout & dynamic offsets

Auditor: independent reviewer (`auditor`), 2026-12-19 23:33–23:54 CST.
Tasks: shared `task-15` (initial batch-2 audit) and `task-17` (extended-smoke Rattle
proof follow-up, B2-11). Write scope: this file and `tests/phase1_batch2_audit.rs` only
(no `src/`, no `src/tests.rs`, no other owner's tests/docs were modified by the auditor).

Upstream is pinned at wgpu commit `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`. The pinned
excerpts used for comparison live in `/tmp/wgpu-src/` (the excerpt does not contain
`wgpu-core/src/device/bgl.rs` or `wgpu-core/src/pipeline.rs`; see §7 for how those two
were handled). Line ranges below are from that excerpt.

Reviewed revision (post-fix; this is the state the report describes):

| file | bytes | SHA-256 (first 16) |
|---|---|---|
| `src/view.rs` | 44428 | `b62f5a98229ce58a` |
| `src/vertex.rs` | 30264 | `61dee1b2ce864ba0` |
| `src/bind_group.rs` (after B2-1 fix) | 39372 | `13904fb95a83b130` |
| `src/flags.rs` (additions) | 12631 | `beb20785626549cf` |
| `tests/view_tests.rs` | 156760 | `4fbfbcf6178d29e4` |
| `tests/vertex_tests.rs` | 58654 | `139c0a3a90d3b713` |
| `tests/bind_group_tests.rs` (after fix) | 95921 | `f18fa97ecb2cd26f` |
| `tests/phase1_batch2_audit.rs` (new, auditor) | 2343 lines | `aa6f5786a91ebf20` |
| `tools/rattle-smoke/src/main.rs` (extended for batch 2, task-17) | 8833 | `ecc0bb9dc2c0ebbc` |
| `src/` tree hash (`rattle_tree_hash`) | — | `ee8a7aee9a176a7f…` |

`src/` tree hash is the `scripts/rattle-arm64/lib.sh::rattle_tree_hash` digest; it is the
value recorded by the post-fix stage-1 build (`build/rattle-arm64/summary.txt`). The
`tools/rattle-smoke/src` tree hash after the task-17 extension is
`3b7460ef19d51be168e4b9637ab22339d1086f3450b227f9906a5658ab9e1524`; `src/` itself did
not change (`ee8a7aee…`). No `src/` edits were made during task-17.

---

## 1. Executive summary

* **One real conformance defect was found and fixed during the audit: B2-1**, the order in
  which whole-layout bind-group errors are reported. `validate_bind_group_layout` used to
  validate entries in **slice order**; upstream validates them in **ascending binding
  index order** (after the slice-order duplicate pre-pass). Accept/reject is unchanged;
  when two entries are invalid the wrong error was returned. The lead fixed
  `src/bind_group.rs` (mtime 23:38, hash above) and the two bind-group order tests; the
  auditor re-read the fix, reran the suite and the independent oracle, and confirms the
  fix. No functional defect (wrong accept/reject) was found.
* **No other accept/reject or payload defect in `view.rs`, `vertex.rs`, `bind_group.rs`
  or the new flags.** Remaining findings B2-2 … B2-11 are documented gaps, layout/ABI
  observations and doc bookkeeping (Low/Info).
* **Independent oracle: 0 mismatches.** `tests/phase1_batch2_audit.rs` (9 tests) adds a
  second implementation, not calling the port's validation predicates:
  * texture view: 25 000 seeded random descriptors over a hand-written 19-format
    metadata table (aspects, aspect-specific formats, required features, planar /
    combined-DS classification), full `TextureViewInfo` and error comparison;
  * vertex: 25 000 seeded random buffer layouts over an independent 46-format size
    table (transcribed from pinned `naga-types`), full `VertexStep` / error comparison;
  * bind-group entry: 30 000 random entries; whole layout: 20 000 random layouts
    (oracle sorts binding indices after a slice-order duplicate pre-pass);
  * dynamic offsets: 20 000 random `(group, offsets, data, limits)` samples;
  * plus flag constants, swizzle/compose/`is_full_resource`/attributes helpers and
    explicit edge vectors.
* **Tests:** `cargo test --locked` → **443 passed, 0 failed, 1 ignored doc test**, no
  warnings. 434 before the auditor file; the auditor adds 9. Breakdown: unit 14,
  `bind_group_tests` 66, `copy_oracle` 19, `copy_range_oracle` 26, `extent_oracle` 7,
  `format_oracle` 6, `limits_oracle` 15, `phase1_audit` 10, `phase1_batch2_audit` 9,
  `sampler_tests` 21, `validation_oracle` 21, `validation_tests` 80, `vertex_tests` 67,
  `view_tests` 82. The 1 ignored test is the ```` ```ignore ```` example in
  `view.rs::resolve_texture_view_defaults`'s context documentation, not a failing test.
* **Rattle (extended smoke, task-17 — current, verified in §6):** native arm64 stage-1
  rebuild at `2026-12-19T15:47:40Z`, **6 s** (only smoke steps rebuilt: 2 s; the four
  `wgpu_rattle` steps cached), `RATTLE BUILD OK`; smoke ELF 432 856 B SHA-256
  `3a1e2291…`, BuildID `41ecbe75696647b9`, qemu exit 0. Fresh full `--proved` run
  `15:47:52Z`: **exit 0 in 259 s**, `RATTLE PROOF OK`; proof crate tree hash
  `112400f2…` (15 files = 14 modules byte-identical to `src/` + regenerated `main.rs`
  10 529 B; from `src/` `ee8a7aee…` + smoke `3b7460ef…`); proved ELF **247 768 B,
  SHA-256 `0b230298…`**, BuildID `a115a8d0d1dfd74b`, qemu exit 0 (independently
  re-run). The ELF now differs from the pre-fix ELF and its symbol table includes the
  batch-2 validators (42 `proof_wgpu::` symbols, was 30), so **B2-11 is resolved**.
* **Doc state at review time (B2-9, task-17):** as of 23:54 the lead updated
  `README.md`, `docs/porting-roadmap.md`, `docs/local-rattle-arm64.md` (23:54),
  `build/rattle-arm64/proof/README.txt` and `proof/phase-1/README.txt` (23:53) to the
  extended-smoke run (259 s, 247 768 B, `0b230298…`, 15 files `112400f2…`). Still stale
  at 23:54: `docs/verification-plan.md` line 8 (260 s / 234 248 B) and `src/lib.rs`'s
  module list. Not edited by the auditor (out of write scope).

---

## 2. What was read

* `src/view.rs` (1122 lines), `src/vertex.rs` (729), `src/bind_group.rs` (959),
  `src/flags.rs` (additions, lines 250–385), `src/limits.rs` presets used by the tests,
  `src/origin.rs::plane_size`, `src/extent.rs`, `src/format.rs` (aspect-specific format,
  `required_features`, `is_depth_stencil_component`), `src/texture.rs` descriptors.
* `tests/view_tests.rs`, `tests/vertex_tests.rs`, `tests/bind_group_tests.rs` (test lists
  and the ordering/payload tests), `tests/common/mod.rs` oracle helpers.
* Pinned upstream: `wgpu-core/src/resource.rs` (`create_view_inner` 2108–2470,
  `TextureViewNotRenderableReason` 2811–2828, `CreateTextureViewError` 2957–3018),
  `wgpu-core/src/device/resource.rs` (`create_bind_group_layout_inner/impl` 3085–3375,
  `describe_format_features` 5580–5601, vertex block 4790–4920),
  `wgpu-core/src/binding_model.rs` (`BindGroupLayoutEntryError` 42–70,
  `CreateBindGroupLayoutError` 74–100, `BindError` 1665–1715,
  `validate_dynamic_bindings` 1858–1910, `BindGroupDynamicBindingData`),
  `wgpu-types/src/texture.rs` (`TextureViewDescriptor` 553–585, fields 566–584,
  `ImageSubresourceRange::is_full_resource` 1164–1187, `compose` 532–540,
  `TextureSampleType` default 379–383, `aspect_specific_format`,
  `TextureDescriptor::compute_render_extent` 736–743 and `plane_size` 757–781),
  `wgpu-types/src/binding.rs` (ShaderStages), `wgpu-types/src/features.rs` (names),
  `wgpu-hal/src/lib.rs` (`FormatAspects` 2168–2240: bit layout, `new`, `is_one`, `From`),
  `naga-types/src/lib.rs` (`VertexFormat` 129–299: 46 variants, discriminants, `size()`).
* Upstream `bgl::EntryMap` and `pipeline::VertexStep` are not in the pinned excerpt;
  evidence handling is recorded in §4 B2-1 and §7.

---

## 3. Rule matrix

Legend: "port" = the checked implementation; "oracle" = independent audit model
(`tests/phase1_batch2_audit.rs`); all port-vs-upstream comparisons below were also
cross-checked by the randomized oracle unless stated.

### 3.1 Texture view — `src/view.rs::validate_texture_view` (line 881)

`create_view_inner` upstream: `C-resource:2108–2470`; render-extent block 2345–2384;
`compute_render_extent` `T-texture:736–743`; render reason enum 2811–2828.

| # | check (in upstream order) | upstream evidence | port | oracle/notes |
|---|---|---|---|---|
| 1 | non-identity swizzle requires `TEXTURE_COMPONENT_SWIZZLE` → `MissingFeatures`; happens before defaults/usage | 2114–2118 | 887–895 | ✓; `MissingFeatures` carries the bit (crate convention) |
| 2 | resolve defaults: format = `format.unwrap_or(aspect_specific_format(aspect) → texture.format)`, dimension = `unwrap_or(default_view_dimension)`, mip count = `mip_level_count.unwrap_or(total.saturating_sub(base))`, layer count = `unwrap_or(1 / 6 / layer_total.saturating_sub(base))` for D1-D3 / Cube / D2Array-CubeArray | 2122–2160 | `resolve_texture_view_defaults` 484–529 | ✓ 25k oracle; helpers test; `Extent3d::array_layer_count` = D1/D3→1, D2→layers (matches `TextureDescriptor::array_layer_count`) |
| 3 | usage: absent/empty → texture usage; explicit subset OK; transient texture requires view usage == texture usage exactly; else `InvalidTextureViewUsage{view,texture}` / `InvalidTransientTextureViewUsage{texture,view}` | 2162–2185 | `resolve_texture_view_usage` 745–779 | ✓; `Some(empty)` behaves like `None`; unknown usage bits can only fall into the not-a-subset branch, same as upstream |
| 4 | `describe_format_features(resolved_format)`: `require_features(format.required_features())` **then** RENDER_ATTACHMENT/STORAGE_BINDING allowed-usage checks → `TextureViewFormatNotRenderable` / `…NotStorage` (payload resolved format) | 2187–2204 + 5580–5601 | 904–933; context supplies `format_features` for the **resolved** format | ✓; format required-feature set is checked by the port from `ctx.features` (the only error path of `describe_format_features`); adapter/downlevel feature resolution is caller's job (documented) |
| 5 | aspect validity: `FormatAspects::new(texture.format, range.aspect)` empty → `InvalidAspect{texture_format, requested_aspect}` | 2208–2214 | 935–943 | ✓ `FormatAspects` matches `wgpu-hal` exactly (bits, `ALL`, `new`, `From<TextureFormat>`, `is_one`) |
| 6 | `aspect == All && resolved_format.is_multi_planar()` → `MultiplanarFullTexture(resolved_format)` | 2216–2220 | 945–950 | ✓ uses **resolved** format, as upstream |
| 7 | `All`: changed format must be in `texture_view_formats` → `FormatReinterpretation{texture,view}`; sub-aspect: `texture.format.aspect_specific_format(aspect)` must equal resolved → `WrongAspectReinterpretation{texture,aspect,aspect_format,requested_format}` | 2222–2248 | 952–978 | ✓; unreachable None branch kept total |
| 8 | multisampled (`sample_count > 1`): only D2, or D2Array with `Features::MULTISAMPLE_ARRAY` → `InvalidMultisampledTextureViewDimension(dim)` | 2250–2265 | 980–992 | ✓ feature checked from `ctx.features` |
| 9 | `texture.dimension == resolved_dimension.compatible_texture_dimension()` else `InvalidTextureViewDimension{view,texture}` | 2267–2273 | 994–1002; helper 717–725 | ✓ mapping D1→D1; D2/D2Array/Cube/CubeArray→D2; D3→D3 |
| 10 | layer counts: D1/D2/D3 must be 1 → `InvalidArrayLayerCount{requested,dim}`; Cube 6 → `InvalidCubemapTextureDepth{depth}`; CubeArray multiple of 6 → `InvalidCubemapArrayTextureDepth{depth}` | 2275–2297 | 1004–1029 | ✓ checked before cube-square and mip/array range checks |
| 11 | Cube/CubeArray require `texture.size.width == texture.size.height` (base texture) → `InvalidCubeTextureViewSize` | 2299–2306 | 1031–1036 | ✓ uses base size, not mip extent |
| 12 | `resolved_mip_level_count == 0` → `ZeroMipLevelCount`; `mip_end = base.saturating_add(count) > total` → `TooManyMipLevels{base_mip_level,mip_level_count,total}` | 2308–2324 | 1038–1052 | ✓ saturating add, same payload names |
| 13 | `resolved_array_layer_count == 0` → `ZeroArrayLayerCount`; `layer_end = base.saturating_add(count) > texture.array_layer_count()` → `TooManyArrayLayers{base_array_layer,array_layer_count,total}` | 2326–2343 | 1054–1068 | ✓ |
| 14 | render-extent result; reasons in order **Usage → Dimension(D2/D2Array/D3 only) → MipLevelCount(!=1) → ArrayLayerCount(!=1 && !MULTIVIEW) → Aspects(!multi-planar && aspects != aspects(texture.format)) → Swizzle(non-identity)**, then `compute_render_extent(base_mip_level, aspect.to_plane())` with depth forced to 1 and plane-1 subsampling /2 | 2345–2384 | `compute_render_extent_result` 820–870 | ✓ 25k oracle compares `Ok(Extent3d)` / `Err(reason)`; planed NV12/P010 (plane 0 full, plane 1 half), D3 depth=1, non-square mip extents |
| 15 | result fields: resolved range (`Some(counts)`), selector ends, `texture_format`, `format`, `dimension`, `usage`, `sample_count`, `render_extent`; HAL format = **combined texture format** when `resolved_format.is_depth_stencil_component(texture.format)`, else resolved format | 2415–2452 | `TextureViewInfo` 674–705; hal_format 1070–1076 | ✓; extra port fields `aspects`, `mip_level_count`, `array_layer_count`, `mip_level_end`, `array_layer_end`; see B2-6 for omitted upstream fields |

Deliberate, documented deviations verified as benign: omitted `Device`/`DestroyedResource`/
`InvalidResource` variants, no label/view_formats on the view descriptor (separate arg),
no HAL usage-mask filtering, selector scalars instead of `Range`, total
`compute_render_extent` fallback for the **unreachable** `All`-aspect-on-multi-planar
texture with a non-planar reinterpreted format (upstream would panic; a valid texture
descriptor cannot list such a view format), and `MissingFeatures` payload convention.
Aspects/`hal_format`/range/selector field values all matched the oracle on every accepted
sample.

### 3.2 Vertex formats and vertex-buffer layouts — `src/vertex.rs`

Upstream: `naga-types/src/lib.rs:129–299`, `wgpu-types/src/vertex.rs`,
`wgpu-core/src/device/resource.rs:4790–4920`.

* `VertexFormat`: all **46** variants in declaration order, implicit discriminants 0..45
  (same as pinned `#[repr(u32)]` explicit values), `size()` byte table identical to
  pinned `naga-types` lines 257–298 (verified directly against the pinned excerpt and by
  the oracle's independent table). `all_formats()` = 46, no duplicates.
  The four `Float64*` formats are exactly those gated by `VERTEX_ATTRIBUTE_64BIT`.
  **B2-3:** the port enum has no `#[repr(u32)]` (crate-wide convention), so its layout is
  1 byte, not upstream's 4; values/`as u32` discriminants match. No validation effect.
* Validation order (`validate_vertex_steps`, line 578; `validate_vertex_buffers` delegates):

| # | check | upstream | port |
|---|---|---|---|
| 1 | `buffers.len() > limits.max_vertex_buffers` (None slots count) → `TooManyVertexBuffers{given,len as u32; limit}` | 4794–4800 | 588–595 |
| 2a | per buffer in input order (None slots skipped but keep their index): `array_stride > limit` → `VertexStrideTooLarge{index,given,limit}` (port keeps full `u64` given; upstream casts to u32) | 4814–4822 | 621–628 |
| 2b | `array_stride % 4 != 0` → `UnalignedVertexStride{index,stride}` | 4823–4829 | 630–635 |
| 2c | `max_stride = array_stride` or the stride limit when stride == 0 | 4831–4835 | 638–642 |
| 2d | first attribute pass in order: `end = offset + size`; `end > max_stride` → `VertexAttributeStrideTooLarge{location,given,limit}`; `offset % min(size,4) != 0` → `InvalidVertexAttributeOffset{location,offset}`; `location >= max_vertex_attributes` → `VertexAttributeLocationTooLarge{given,limit}`; track `last_stride = max(end)` | 4836–4875 | 646–694 |
| 2e | **after** pushing the step (`stride,last_stride,mode`): second attribute pass in order: `offset >= 0x10000000` → `InvalidVertexAttributeOffset`; `Float64*` without `VERTEX_ATTRIBUTE_64BIT` → `MissingFeatures`; duplicate location across **all** buffers (earlier attribute in same buffer included) → `ShaderLocationClash(location)`; record location | 4876–4910 | 696–742 |
| 2f | `total_attributes += attributes.len()` | 4909 | 744–746 |
| 3 | `total_attributes > max_vertex_attributes` → `TooManyVertexAttributes{given,limit}` (defensive; shadowed for consistent limits) | 4912–4920 | 750–756 |

* First/second pass ordering (e.g. a new buffer's first-pass errors precede the previous
  buffer's? no — second pass of buffer *i* runs before buffer *i+1*'s first pass; port
  does exactly that), the 0x10000000 threshold being reachable only with a large stride
  limit, the `None` slot counting/index, and `last_stride` all matched the oracle over
  25 000 samples.
* **Documented adaptations** (all verified, none changes in-domain results): checked
  `offset + size` overflow → `VertexAttributeStrideTooLarge{given: u64::MAX}` instead of
  upstream panic/wrap; full `u64` given/limit in stride errors instead of `as u32`;
  `MissingFeatures` carries the feature bits; `validate_vertex_steps` is an extra entry
  point returning upstream `pipeline::VertexStep` values. `pipeline::VertexStep`'s exact
  definition is not in the pinned excerpt (B2-8); the three field roles are those used at
  the upstream construction site.
* Out of scope (documented): the rest of render-pipeline validation, HAL vertex layout,
  ray-tracing vertex-stride helpers.

### 3.3 Bind-group layout entries — `src/bind_group.rs`

Upstream: `create_bind_group_layout_inner/impl` `C-device:3085–3375`; entry errors
`C-binding:42–100`; `bgl::EntryMap::from_entries`.

Whole-layout order: (a) `EntryMap::from_entries` iterates the input slice and rejects the
first duplicate (`ConflictBinding(binding)`); (b) it sorts keys ascending
(`sort_unstable_keys`); (c) the per-entry loop iterates `entry_map.values()` in that
**ascending binding** order.

| # | per-entry check (upstream order) | upstream | port (entry fn line 553) |
|---|---|---|---|
| 1 | `binding >= limits.max_bindings_per_bind_group` → `InvalidBindingIndex{binding,maximum}` | 3119–3125 | 560–565 |
| 2 | `ty` match: buffer/sampler/texture select array feature and writable flag; multisampled filterable-Float texture → `Entry{SampleTypeFloatFilterableBindingMultisampled}`; multisampled non-D2 → `Entry{Non2DMultisampled(dim)}`; Cube/CubeArray storage texture → `Entry{StorageTextureCube}` (before atomic/format); `Atomic` access without `TEXTURE_ATOMIC` → `Entry{StorageTextureAtomic}` (before format flags); storage format flag missing for access → `UnsupportedStorageTextureAccess{binding,access,format}`; atomic adds `TEXTURE_ATOMIC` to required features | 3127–3276 | 567–668 |
| 3 | `count.is_some()` adds the type's array feature (`BUFFER_BINDING_ARRAY`; storage buffers also `STORAGE_RESOURCE_BINDING_ARRAY`; samplers/textures `TEXTURE_BINDING_ARRAY`; storage textures `TEXTURE_BINDING_ARRAY|STORAGE_RESOURCE_BINDING_ARRAY`). `ArrayUnsupported` is unreachable here (only ExternalTexture upstream) | 3278–3295 | 670–690 |
| 4 | unknown visibility bits → `InvalidVisibility(visibility)` | 3298–3302 | 692–696 |
| 5 | TASK/MESH visibility → `EXPERIMENTAL_MESH_SHADER`; any of the four ray stages → `EXPERIMENTAL_RAY_TRACING_PIPELINES` | 3304–3318 | 698–713 |
| 6 | VERTEX visibility + writable storage → `VERTEX_WRITABLE_STORAGE`; VERTEX visibility + storage buffer (any read-only) → downlevel `VERTEX_STORAGE` | 3320–3332 | 715–737 |
| 7 | writable storage + FRAGMENT visibility → downlevel `FRAGMENT_WRITABLE_STORAGE` | 3333–3337 | 739–742 |
| 8 | `require_features(accumulated)` first, then `require_downlevel_flags(accumulated)`; errors wrapped in `Entry{binding,error}` | 3339–3353 | 744–763 |

* Upstream evidence around `from_entries` sorting: **B2-1**. The old port validated in
  slice order; the fixed port (line 769) does the duplicate pre-pass in slice order
  (first repeat wins, slice order), then insertion-sorts an index list by `binding` and
  validates in that order. `validate_bind_group_layout_entry` (single entry) is
  unaffected. 66 tests + 20 000-sample oracle pass after the fix.
* `MissingFeatures`/`MissingDownlevelFlags` payload convention (B2-5): port carries only
  missing bits; upstream `require_*` carries the whole requested set. Single requirement
  identical; multiple requirements differ only when some are already present (tests
  encode the port convention).
* **Scoped-out / documented gaps:** `describe_format_features(format).required_features`
  gate for storage texture formats (B2-2); single `format_features` for a whole layout
  (B2-2); `BindingTypeMaxCountValidator` and `validate_binding_arrays` (binding counts and
  array/dynamic-offset/uniform conflicts); `AccelerationStructure` and `ExternalTexture`
  binding types; `count=Some(0)` accepted as "present" because upstream's type is
  `NonZeroU32`; device/resource/HAL/late-sized-bind-group/bind-group-entry validation.
  `Ok(())` here is therefore **not** a complete upstream layout-creation verdict.

### 3.4 Dynamic bind-group offsets — `src/bind_group.rs::validate_dynamic_bindings` (line 911)

Upstream `binding_model.rs:1858–1910`.

| # | rule | upstream | port |
|---|---|---|---|
| 1 | `data.len() != offsets.len()` → `MismatchedDynamicOffsetCount{group, expected: data.len(), actual: offsets.len()}` **before any offset is read** | 1864–1871 | 919–925 |
| 2 | per `(data[i], offsets[i])` in supplied order: alignment from `buffer_binding_type_alignment(&limits, binding_type)`; `offset % alignment != 0` → `UnalignedDynamicBinding{group,binding,idx,offset,alignment,limit_name}` | 1873–1887 | 931–946 |
| 3 | `offset as u64 > maximum_dynamic_offset` → `DynamicBindingOutOfBounds{group,binding,idx,offset,buffer_size,binding_range_start,binding_range_end,maximum_dynamic_offset}` | 1889–1901 | 948–961 |
| — | `offset == maximum_dynamic_offset` allowed; `alignment == 0` means only offset 0 is aligned (u64 `is_multiple_of` semantics); offset is u32, max & buffer sizes u64 | — | `is_multiple_of`; 20k oracle |

Out of scope/documented: `DynamicOffsetCountNotZero` (null bind group), `ResourceErrorIdent`
replaced by `group`, range flattened to start/end, data is assumed in increasing binding
order (as upstream's `dynamic_binding_info` is). Payload field values matched the oracle
on all 20 000 random samples.

### 3.5 Additive flags — `src/flags.rs`

All names exist in pinned `wgpu-types` (`features.rs`, `limits.rs`): `TEXTURE_COMPONENT_SWIZZLE`,
`MULTIVIEW`, `VERTEX_ATTRIBUTE_64BIT`, `BUFFER_BINDING_ARRAY`,
`STORAGE_RESOURCE_BINDING_ARRAY`, `TEXTURE_BINDING_ARRAY`, `TEXTURE_ATOMIC`,
`VERTEX_WRITABLE_STORAGE`, `PARTIALLY_BOUND_BINDING_ARRAY`, `EXPERIMENTAL_MESH_SHADER`
(features) and `VERTEX_STORAGE`, `FRAGMENT_WRITABLE_STORAGE` (downlevel). New feature bits
are 19..28, distinct and disjoint from the earlier 0..18 slice; downlevel 6, 7.
Port feature bit positions remain port-local (as documented since phase 1). Verified by
`batch2_flag_constants_match_the_audit_model` and the literal masks used by the oracle.
`PARTIALLY_BOUND_BINDING_ARRAY` is added but not consumed by batch-2 code (it belongs to
the unported bind-group entry validation — B2-7). `ShaderStages`: WebGPU bits match
upstream (VERTEX 0, FRAGMENT 1, COMPUTE 2); native bits are the documented contiguous
port encoding 3..8 (TASK, MESH, RAY_GENERATION, ANY_HIT, CLOSEST_HIT, MISS), `KNOWN=0x1FF`.
See B2-4 for the raw-bit caveat.

---

## 4. Findings

Severity: **Medium** = conformance defect in validation outcome/error selection, no
accept/reject change; **Low** = documented gap with a possible behavioural consequence;
**Info** = observation/doc/ABI.

### B2-1 — MEDIUM — FIXED & RE-VERIFIED — whole-layout error order was slice order, upstream is ascending binding order

* **Status:** reported to lead at ~23:36; fixed in `src/bind_group.rs` mtime 23:38; two
  order tests renamed/updated; re-read and re-verified by the auditor.
* **Upstream:** `create_bind_group_layout_impl` loops `for entry in entry_map.values()`
  (`wgpu-core/src/device/resource.rs:3117`). `bgl::EntryMap::from_entries` inserts in
  slice order (duplicate check, `ConflictBinding(entry.binding)`), then calls
  `inner.sort_unstable_keys()` and `values()` yields ascending keys. The pinned excerpt
  does not include `device/bgl.rs`; both the wgpu-core 29.0.1 published source
  (`https://docs.rs/wgpu-core/29.0.1/src/wgpu_core/device/bgl.rs.html`, `from_entries`
  lines 65–82, `sort_unstable_keys` at line 76) and the current `wgpu.rs` docs source of
  the same file (lines 65–88, sort at 82) confirm the sorting. The pinned call
  `bgl::EntryMap::from_entries(&desc.entries)?` (one argument, i.e. before the later
  "limits inside from_entries" variant) and the pinned `values()` iteration are
  consistent with that implementation. Duplicate errors precede sorting.
* **Old port behaviour:** duplicate pre-pass (slice order) then per-entry validation in
  **slice order**.
* **Counterexample (old code, valid context, `Limits::defaults`):**
  `[ {binding:5, visibility: VERTEX|1<<31, Buffer Uniform}, {binding:2, visibility: COMPUTE,
  Texture{multisampled:true, Float{filterable:true}, D2}} ]`.
  Upstream sorted: binding 2 validated first →
  `Entry{binding:2, error:SampleTypeFloatFilterableBindingMultisampled}`.
  Old port reported `InvalidVisibility(VERTEX|1<<31)`.
  Likewise reversed `[binding 1 MESH sampler, binding 0 storage Cube]`: upstream reports
  binding 0's `StorageTextureCube`; old port reported binding 1's
  `MissingFeatures(EXPERIMENTAL_MESH_SHADER)`.
* **Impact:** error variant/payload only; both accept and both reject every input (the
  set of valid layouts is unchanged). No check was missing; only precedence among
  simultaneous per-entry errors was wrong. The two old tests
  (`layout_entry_errors_are_returned_in_slice_order`, `layout_mixed_type_errors_follow_slice_order`)
  encoded the wrong order.
* **Fix (as landed):** keep the slice-order duplicate pre-pass; build an index list and
  insertion-sort it by `binding` (no closure, Rattle-friendly); call
  `validate_bind_group_layout_entry` in that order. Tests renamed to
  `…_ascending_binding_order` / `…_follow_ascending_binding_order`, both slice orders
  expected to give the same (lowest-binding) error, `InvalidBindingIndex` precedence
  updated accordingly. Source docs updated.
* **Verification after fix:** read `src/bind_group.rs:769–824`; `bind_group_tests` 66/66;
  `tests/phase1_batch2_audit.rs::bind_group_layout_validates_in_ascending_binding_order`
  and `bind_group_layout_matrix_matches_independent_oracle` (20 000 random layouts, oracle
  sorts) pass; the explicit test would fail on the pre-fix code. No residual issue for the
  ported per-entry rules. (The unported `BindingTypeMaxCountValidator` also iterates the
  sorted map; a future port must do the same.)

### B2-2 — LOW — documented gap: bind-group storage-texture format required-features gate is not modelled

* Upstream `StorageTexture` arm calls `describe_format_features(format)` at
  `C-device:3225–3233` **before** the storage-flag check and wraps its error as
  `Entry{binding, error: BindGroupLayoutEntryError::MissingFeatures(error)}`.
  `describe_format_features` first does `require_features(format.required_features())`
  (`C-device:5584`). Port instead only checks the caller-supplied
  `format_features.flags` and never sees the format's required feature bits.
* **Consequence:** with `format_features.flags = STORAGE_WRITE_ONLY` and arrays/visibility
  satisfied, an `R64Uint` storage texture entry returns `Ok(())` even when
  `Features::TEXTURE_INT64_ATOMIC` is absent; upstream returns `Entry{…MissingFeatures}`.
  Error precedence (format-feature error vs `UnsupportedStorageTextureAccess`) is also not
  modelled. A layout with storage textures of two different formats cannot be described
  by the single `format_features` in the context (docs tell the caller to validate entry
  by entry).
* Documented in `src/bind_group.rs:106–118` as caller responsibility. No helper in the
  module checks `format.required_features()`, and no test covers the gate. Suggested
  follow-up: add `format_required_features` (or per-entry format features) to the
  context, or a small helper + a negative test; at minimum keep the caller contract in
  the public docs. Not an accept/reject bug for callers that separately gate storage
  formats, but `validate_bind_group_layout` alone is not a complete upstream verdict.

### B2-3 — INFO — `VertexFormat` has no `#[repr(u32)]`: 1-byte layout vs upstream 4-byte; values/order match

* Pinned `naga-types` declares `#[repr(u32)] pub enum VertexFormat { Uint8 = 0, … }`
  (`naga-types/src/lib.rs:133–251`); the port declares a plain fieldless enum. All 46
  variants, their order and `as u32` discriminants 0..45 and `size()` match exactly
  (verified against the pinned excerpt), but `size_of::<VertexFormat>()` is **1**
  (align 1) in the port vs **4** upstream. No enum in the port has a `repr` (crate-wide
  convention), so this is consistent with the rest of the crate; validation is
  unaffected. The module docs mention "implicit discriminants … just like upstream's
  `#[repr(u32)]` values", which is true for values but not ABI/layout — add a deviation
  note if raw-byte/serde parity ever matters.

### B2-4 — INFO — `ShaderStages` native bits are port-local; WebGPU bits match

* WebGPU word matches upstream exactly (VERTEX 0, FRAGMENT 1, COMPUTE 2,
  VERTEX_FRAGMENT). Upstream keeps TASK..MISS in a second word (WGPU bits 0..5); the port
  packs them contiguously at 3..8. So numeric bit 3 is port-TASK but upstream-WGPU-word
  ANY_HIT. Any adapter that converts upstream `ShaderStages` by raw bits instead of by
  name will mis-map native stages (and `from_bits`/unknown-bit checks would treat
  upstream native bits as unknown). Documented in the module header; recommend a
  sentence in the public flag docs to map by name (same class of caveat as the phase-1
  P1-1 feature-bit ordering note). `KNOWN=0x1FF`; `from_bits`/`contains_unknown_bits`
  behave consistently with the port encoding (oracle + tests).

### B2-5 — INFO — `MissingFeatures` / `MissingDownlevelFlags` carry missing bits, not the whole requested set

* Upstream `require_features(required)` returns `MissingFeatures(required)` (the whole
  requested set); the port returns `ctx.features.missing(required)` =
  `required & !have`. Documented crate convention. Identical when one requirement is
  missing; when several features are required and only some are absent (e.g. `count` +
  MESH visibility with `TEXTURE_BINDING_ARRAY` present), the port payload is only the
  absent bit(s), upstream's is the full requested set. The bind-group tests explicitly
  encode missing-only (`array_feature_accumulates_with_stage_features_and_is_reported_together`,
  lines 1596–1632); no accept/reject effect.

### B2-6 — INFO — `TextureViewInfo` omits upstream's stored `swizzle` and `format_features`

* Upstream's `HalTextureViewDescriptor` (stored in `TextureView::desc`) contains
  `swizzle`; `TextureView` also stores `format_features`. The port's `TextureViewInfo`
  keeps range/selector/extent/etc. and `aspects`, but not `swizzle` or `format_features`
  (the caller still has `view.swizzle` and the context's format features). No validation
  consequence; a caller reading `info` alone cannot see the swizzle. Minor API gap only.

### B2-7 — INFO — `Features::PARTIALLY_BOUND_BINDING_ARRAY` added but unused in batch 2

* The bit is present (bit 27) and matches an upstream feature name; upstream consumes it
  in the unported bind-group entry validation (`create_bind_group` path), not in the
  layout/dynamic-offset slice. Harmless; no test asserts behaviour for it (nor should
  this batch).

### B2-8 — INFO — `pipeline::VertexStep` is not in the pinned excerpt

* `wgpu-core/src/pipeline.rs` is absent from `/tmp/wgpu-src`, so the exact
  `VertexStep { stride, last_stride, mode }` declaration and field types could only be
  inferred from the construction at `C-device:4877–4881` and later uses (stride/last_stride
  are `BufferAddress`/u64 in the surrounding arithmetic on `array_stride`/`attribute_stride`).
  The port's three fields and their values match those construction-site expressions and
  the oracle; risk is confined to the helper's struct definition. Low.

### B2-9 — INFO/DOC — doc bookkeeping at review time (task-17)

* Updated by the lead to the extended-smoke figures before 23:54 and matching §6:
  `README.md` and `docs/porting-roadmap.md` (23:52; 443 tests; 259 s; 247 768 B proved
  ELF `0b230298…`; "extended smoke"); `docs/local-rattle-arm64.md` (23:54: current
  snapshot extended smoke, `112400f2…`, `main.rs` 10 529 B, smoke `3b7460ef…`,
  `0b230298…`; batch-2-first `61c5dd46…`/`77043f08…` and phase 1 marked historical);
  `build/rattle-arm64/proof/README.txt` (23:53: CURRENT = extended smoke);
  `build/rattle-arm64/proof/phase-1/README.txt` (23:53, points at the new current);
  `build/rattle-arm64/proof/batch-2-first/README.txt` (accurate archive note pointing
  at `../`).
* Still stale at 23:54:
  * `docs/verification-plan.md` line 8: "succeeded after the B2-1 fix in 260s and
    produced a 234,248-byte proved ELF" — should be the extended-smoke 259 s /
    247 768 B.
  * `src/lib.rs`'s crate-doc module list: still lists only the phase-0 modules;
    `sampler`, `origin`, `view`, `vertex` and `bind_group` are exported but not
    mentioned. Doc only.
* `src/lib.rs`'s crate-doc module list still lists only the phase-0 modules; `sampler`,
  `origin`, `view`, `vertex` and `bind_group` are exported but not mentioned. Doc only.
* The ignored doc test is the ```` ```ignore ```` example in `view.rs` docs; expected.

### B2-10 — INFO — audit-process note: 23:38 proof raced the B2-1 fix

* `build/rattle-arm64/summary.txt` (23:33:06, src hash `945444d3…`) and the 23:38 proof
  artifacts (`proof_wgpu.bin` 234 248 B, SHA-256 `77043f08…`, 279 s) were built from the
  **pre-fix** `src/bind_group.rs` (38 189 B) — the proof crate snapshot at
  `build/rattle-arm64/proof/src/bind_group.rs` and `/Users/xiaojun/rattle/local/proof-wgpu/src/bind_group.rs`
  has no ascending-order loop. The auditor flagged this; the post-fix stage-1 build and
  fresh `--proved` run are recorded in §6 and are the only evidence accepted for the
  reviewed revision. (`rattle_tree_hash` of the pre-fix proof crate src:
  `030fbe77…`; post-fix current `src/`: `ee8a7aee…`.) The 23:40 post-fix run's ELF was
  still byte-identical to the pre-fix ELF (B2-11); both are superseded by the
  extended-smoke run. The 23:40 run is preserved at
  `build/rattle-arm64/proof/batch-2-first/` (historical, not current evidence).

### B2-11 — INFO / EVIDENCE — RESOLVED (task-17): proved ELF now differs from pre-fix and contains batch-2 code

**Original finding (23:40–23:44 run, now archived at `build/rattle-arm64/proof/batch-2-first/`):**

* Both proof runs — pre-fix (started 23:33:40, 279 s, proof-crate hash `030fbe77…`,
  src `945444d3…`) and post-fix (started 23:40:17, 260 s, proof-crate hash `61c5dd46…`,
  src `ee8a7aee…`) — produced the **same** ELF: 234 248 B, SHA-256 `77043f08…`,
  BuildID `3c5b21372ae887ea`, same size.
* Cause, confirmed by inspection: the regenerated `main.rs` (7983 B = current `lib.rs`
  minus the `#[cfg(test)] mod tests;` pair + the smoke main) does **not call any
  batch-2 function** (`tools/rattle-smoke/src/main.rs` was extended for phase 1 only).
  `strings` of the proved ELF shows 30 `proof_wgpu::` symbols (`main`, extent/format,
  texture, buffer, binding, copy, limits, sampler, origin helpers);
  `validate_texture_view`, `validate_vertex_buffers`/`steps`,
  `validate_bind_group_layout*` and `validate_dynamic_bindings` do not occur. The
  verdict ELF embeds only functions reachable from `main`, so changing unreachable
  batch-2 bodies cannot change its hash.
* What does cover batch 2 in the fresh run: proof-crate `src/` is byte-identical to the
  fixed current `src/` (all 14 modules; `bind_group.rs` 39 372 B with the ascending sort;
  `cmp` and tree hash `61c5dd46…`), `main.rs` regenerates exactly; the run exited 0 in
  260 s; the guest `proof_wgpu.rtb` (699 770 B, mtime 23:40) contains
  `proof_wgpu::bind_group::…` bodies; the guest `proof_wgpu.theorem`
  (51 096 676 B, mtime 23:43, vs phase-1 34 366 838 B) contains the batch-2 functions
  (`validate_texture_view` 62×, `validate_vertex_buffers`/`steps` 44×,
  `validate_bind_group_layout` 93×, `validate_bind_group_layout_entry` 51×,
  `validate_dynamic_bindings` 43×, `resolve_texture_view_defaults` 48×,
  `bind_group` 5292×). So `--proved`'s bodies + theorem include batch 2; the theorem is
  the memory-safety artifact.
* **Caveat for evidence use (at the time):** the proved-ELF SHA was *not*
  source-identity evidence for batch 2 (it did not change across the B2-1 fix), and the
  qemu exit-0 run exercised only phase-0/1 code. The auditor recommended adding one
  valid call per batch-2 module to `tools/rattle-smoke/src/main.rs`.

**Resolution (lead, 23:47–23:52; independently verified by the auditor under task-17):**

* `tools/rattle-smoke/src/main.rs` 6269 → **8833 B** (23:47; file SHA-256
  `ecc0bb9dc2c0ebbc…`, `tools/rattle-smoke/src` tree hash **`3b7460ef…`**) adds one
  valid call per batch-2 module, each checked with `.is_err()` → return 91/92/93/94:
  `validate_texture_view(&desc, &TextureViewDescriptor::default(), &[], &view_ctx)`
  (4×4 Rgba8Unorm D2, mips 1, default view, RENDER_ATTACHMENT usage allowed);
  `validate_vertex_buffers(&[Some(vertex_layout)], &vertex_ctx)` (Float32x3, offset 0,
  stride 12, location 0); `validate_bind_group_layout(&[entry], &bg_ctx)` (binding 0,
  COMPUTE, Uniform buffer, no count); `validate_dynamic_bindings(0, &[0u32],
  &dynamic_data, &Limits::defaults())` (offset 0 ≤ 768, alignment 256). The auditor read
  the calls; all are valid paths (they must return `Ok` for `main` to return 0), and the
  smoke ELF ran exit 0.
* Stage-1 native arm64 rebuild: `2026-12-19T15:47:40Z`, **6 s** total, **only smoke steps
  rebuilt** (interface 1 s, object 0 s, link 1 s = 2 s; `wgpu_rattle` 4 steps cached);
  `src/` still `ee8a7aee…`, smoke `3b7460ef…`, 31 artifacts, `build/rattle-arm64/SHA256SUMS`
  passes. New smoke ELF: **432 856 B, SHA-256 `3a1e2291…`**, BuildID
  `41ecbe75696647b9` (was 357 KiB / BuildID `b2af2885…`); the auditor ran it with
  `qemu-x86_64` in the VM → **exit 0**.
* Fresh `--proved` run `2026-12-19T15:47:52Z`: **exit 0 in 259 s** (`real 4m19.338s,
  user 5m10.192s, sys 0m3.281s`), `RATTLE PROOF OK`; proof crate 15 files, tree hash
  **`112400f2e10091fed47f827434b4b31ac8dad94d4c586524b9b13a9dc1496385`**, `main.rs`
  **10 529 B**, from `src/` `ee8a7aee…` + smoke `3b7460ef…`. The 14 module files are
  byte-identical to `src/` (cmp clean) and `main.rs` regenerates exactly from
  `lib.rs` + smoke main (re-derived and compared).
* New proved ELF: **247 768 B, SHA-256
  `0b230298472fe3907817e85a70f284c5354ae04a66ce93a2b0f0ea083f6a170f`**, BuildID
  `a115a8d0d1dfd74b` (was 234 248 B / `77043f08…` / `3c5b2137…`). The ELF now
  **differs** from the pre-fix ELF. The auditor independently ran it under
  `qemu-x86_64` → **exit 0**. `build/rattle-arm64/proof/SHA256SUMS` (51 entries, all 51
  files under `proof/` except itself, including the `batch-2-first/`, `phase-1/`,
  `lead-manual/` archives) verifies RC 0.
* Symbols: `strings` on the new ELF shows **42** `proof_wgpu::` symbols (was 30),
  including the batch-2 validators: `bind_group::{validate_bind_group_layout,
  validate_bind_group_layout_entry, validate_dynamic_bindings}`,
  `vertex::validate_vertex_steps`, and `view::{validate_texture_view,
  resolve_texture_view_defaults, resolve_texture_view_usage, compute_render_extent,
  compute_render_extent_result, is_format_in,
  impl-TextureComponentSwizzle::is_identity}` plus
  `format::impl-TextureFormat::is_depth_stencil_component`. (`validate_vertex_buffers`
  is a thin wrapper inlined into `main`; its core `validate_vertex_steps` is present.)
  So changes to batch-2 code now change the verdict ELF, and the qemu run executes a
  batch-2 path.
* Guest theorem/bodies regenerated for the extended smoke: `proof_wgpu.rtb` 702 958 B
  sha `df3cb2b6…` (23:47), `proof_wgpu.theorem` **51 121 124 B** sha `d4229ab2…`
  (23:51), `proof_wgpu.rtg` 378 590 B sha `4988f3a3…`; batch-2 name counts in the
  theorem unchanged (`validate_texture_view` 62×, `validate_vertex_buffers`/`steps`
  44×, `validate_bind_group_layout` 93×, `validate_bind_group_layout_entry` 51×,
  `validate_dynamic_bindings` 43×, `resolve_texture_view_defaults` 48×), and the
  bodies contain `proof_wgpu::bind_group::…` / `::view::…` / `::vertex::…`.
* Residual: the smoke main exercises only one **valid** call per batch-2 module (the
  phase-1 smoke's invalid sampler path and valid/invalid buffer/binding/texture paths
  remain); no invalid batch-2 path is executed by the witness. Memory safety of all
  paths is the theorem's claim, not something the qemu exit-0 run tests. **B2-11
  closed.** The old 23:40 proof is archived as `build/rattle-arm64/proof/batch-2-first/`
  (15 files, `61c5dd46…`, 260 s, ELF 234 248 B / `77043f08…`); the pre-fix 23:38 run is
  not preserved as an artifact set (see B2-10) and is not evidence.

---

## 5. Test coverage and gaps

Existing golden suites (written with the modules, read and spot-checked by the auditor):

* `tests/view_tests.rs` — 82 tests: every rule, payload, and ordering pair listed in §3.1
  (`hal_format` 17 assertions, `render_extent` 103 mentions, 42
  `TextureViewNotRenderableReason` mentions, swizzle compose/is_full_resource/defaults,
  valid NV12/P010/combined-DS/sRGB reinterpretation/multisampled/transient cases).
* `tests/vertex_tests.rs` — 67 tests: hard-coded 46-entry upstream table + wgpu-types
  31.0.1 oracle, discriminants, sizes, `all_formats`, helpers, every check, precedence
  pairs, overflow adaptation, `VertexStep` values, `validate_vertex_steps` ≡
  `validate_vertex_buffers`, alias.
* `tests/bind_group_tests.rs` — 66 tests: ShaderStages bits/set ops, type-level error
  precedence, array features, visibility/feature/downlevel accumulation and precedence,
  duplicate conflicts, ascending-order layout tests (after fix), dynamic offset
  alignment/bounds/count/payload/order cases.
* `tests/phase1_audit.rs` (phase-1) and the pre-existing suites remain green; no
  regression from batch 2 to phase-1 behaviour (443 total).

What the auditor added (`tests/phase1_batch2_audit.rs`, 9 tests, 2343 lines, Cargo-only,
no `wgpu-types`/`wgpu-core` dependency):

1. `batch2_flag_constants_match_the_audit_model` — literal bits for all ten new features
   + two downlevel flags, distinctness, ShaderStages WebGPU/native bits, `KNOWN`, unknown
   bits, set ops.
2. `vertex_matrix_matches_independent_oracle` — 25 000 random layouts/limits/features.
3. `vertex_oracle_edges_are_pinned` — zero stride, unlimited-ish offset threshold,
   u64 overflow saturation, step values, cross-buffer duplicate.
4. `bind_group_entry_matrix_matches_independent_oracle` — 30 000 entries.
5. `bind_group_layout_matrix_matches_independent_oracle` — 20 000 layouts (duplicates +
   sorted per-entry order).
6. `bind_group_layout_validates_in_ascending_binding_order` — explicit B2-1
   counterexample/regression (both slice orders; InvalidBindingIndex precedence; duplicate
   still first).
7. `dynamic_bindings_matrix_matches_independent_oracle` — 20 000 samples.
8. `view_matrix_matches_independent_oracle` — 25 000 texture/view/view_formats/features/
   allowed-usage samples over the 19-format hand table; full `TextureViewInfo` equality.
9. `view_helpers_match_independent_oracle` — FormatAspects (19 formats × 6 aspects) vs
   hal semantics, aspect_specific_format, compatible dimensions, defaults resolution,
   `is_full_resource` (2000 random), swizzle default/identity/compose order.

Remaining gaps (not covered by either suite):

* **B2-2** storage-texture format required-feature gate and multi-format layouts
  (documented gap; no negative test).
* **B2-5** whole-set vs missing-bit payload difference (tests pin the port convention).
* Unported by design: `BindingTypeMaxCountValidator`, binding-array conflict checks,
  acceleration-structure/external-texture binding types, bind-group entry validation
  (min_binding_size, etc.), dynamic offset count for null bind groups, HAL layout/usage
  masking; Rattle proof excludes tests (see §6).
* Independent oracle is sampled, not exhaustive over all 118 formats (19 formats chosen to
  cover every aspect/feature class; phase-1 `format_oracle` covers the full format table).
* `pipeline::VertexStep`/`device/bgl.rs` not in the pinned excerpt (B2-1/B2-8).
* No AnTT functional contracts/proofs (none exist in the repo for this port).
* `tests.rs` has no batch-2 smoke tests (the phase-1 ones remain); batch-2 is covered by
  the integration suites only.

---

## 6. Rattle evidence for batch 2 (extended smoke, current)

The current accepted evidence for the reviewed revision is the **extended-smoke** pair:
stage-1 rebuild `2026-12-19T15:47:40Z` (6 s) and full `--proved` run
`2026-12-19T15:47:52Z` (259 s), both from the same `src/` (`ee8a7aee…`) and the extended
`tools/rattle-smoke/src/main.rs` (8833 B, tree hash `3b7460ef…`). This supersedes the
23:40 run (archived at `build/rattle-arm64/proof/batch-2-first/`) and the pre-fix 23:38
run (B2-10). See B2-11 for the history.

### 6.1 Native arm64 stage-1 build (unproved compile)

* `./scripts/rattle-arm64/build.sh`; `build/rattle-arm64/summary.txt` date
  `2026-12-19T15:47:40Z`; result **`RATTLE BUILD OK`**, total wall **6 s**; the four
  `wgpu_rattle` steps were cached (0 s), only smoke steps rebuilt: interface 1 s,
  object 0 s, link 1 s (2 s); 31 artifacts; `shasum -a 256 -c build/rattle-arm64/SHA256SUMS`
  → all OK (RC 0).
* Fingerprints: `src/` **`ee8a7aee9a176a7feb8ea1f08ca935ba08eed1c6bbb48fe0af2ac50ca439770c`**
  (unchanged; also current `rattle_tree_hash src`), `tools/rattle-smoke/src`
  **`3b7460ef19d51be168e4b9637ab22339d1086f3450b227f9906a5658ab9e1524`** (was
  `2352e4c9…` before the task-17 extension), `rattle/library/third_party`
  `d3b8b36a…`, stage-1 compiler SHA-256 `6678f0ef…` (verified by the script).
* New smoke ELF: **432 856 B, SHA-256
  `3a1e229193b5a7823cd79929572d4fafc7c62399a672d3d841712f3ec0ab87b2`**, BuildID
  `41ecbe75696647b9` (was 357 KiB / `b2af2885…`). The auditor ran
  `qemu-x86_64 build/rattle-arm64/wgpu_rattle_smoke.elf` in the VM → **exit 0**.
  `wgpu_rattle.object` 1 463 438 B and `wgpu_rattle_tests.object` 1 604 246 B are
  unchanged (cached).
* Establishes only parse/type-check/lower to x86-64 Rattle objects + link; **no verdict**.
  `--tests` bodies of the 443 Cargo tests were compiled here (stage 1 only, not executed
  and not proved).
* Superseded: the earlier post-fix stage-1 build at `15:39:46Z` (26 s, `src/`
  `ee8a7aee…`, pre-extension smoke `2352e4c9…`, smoke ELF BuildID `b2af2885…`).

### 6.2 Fresh full `--proved` verdict (extended smoke)

* `./scripts/rattle-arm64/prove.sh` (full x86-64 Rattle in the arm64 Alpine Lima VM under
  `qemu-x86_64`), run date `2026-12-19T15:47:52Z`, finished 23:52; **`RATTLE PROOF OK`**;
  `rattle-run --proved --build-only --threads 2` **exit 0 in 259 s**; host `real
  4m19.338s, user 5m10.192s, sys 0m3.281s`; stderr has only the two `antt: memory is
  short` notices; `rattle-proof-run.*` empty; `rattle-proof-wgpu.out` = the guest path;
  `rattle-proof-wgpu.err` = notices + timing; log matches
  `build/rattle-arm64/proof/proof-summary.txt` (2182 B).
* Proof crate: **15 `.rs` files**; tree hash
  **`112400f2e10091fed47f827434b4b31ac8dad94d4c586524b9b13a9dc1496385`**, generated from
  `src/` `ee8a7aee…` + smoke `3b7460ef…`; `main.rs` **10 529 B**. The 14 module files
  (`bind_group, binding, buffer, copy, extent, flags, format, limits, origin, sampler,
  texture, units, vertex, view`) are **byte-identical to current `src/*.rs`** (`cmp`
  clean; `bind_group.rs` 39 372 B contains the ascending-binding sort); `main.rs` is
  exactly the current `lib.rs` with the `#[cfg(test)] mod tests;` pair removed followed
  by the extended smoke main (re-derived and compared: byte-identical, 10 529 B);
  `src/lib.rs` and `src/tests.rs` are excluded.
* Proved ELF (`proof_wgpu.bin`): **247 768 bytes**, SHA-256
  **`0b230298472fe3907817e85a70f284c5354ae04a66ce93a2b0f0ea083f6a170f`**, `ELF 64-bit LSB
  pie executable, x86-64, static-pie linked`, BuildID `a115a8d0d1dfd74b`, not stripped;
  `build/rattle-arm64/proof/proof_wgpu.bin` and
  `/Users/xiaojun/rattle/local/proof-wgpu/proof_wgpu.bin` identical. The lead's script
  ran it under qemu exit 0; the auditor independently ran
  `qemu-x86_64 /Users/xiaojun/rattle/local/proof-wgpu/proof_wgpu.bin` in the VM
  (`sha256sum` `0b230298…`, **PROOF_QEMU_EXIT=0**).
* Symbols: `strings` on the new ELF shows **42** `proof_wgpu::` symbols (was 30),
  including the batch-2 validators: `bind_group::{validate_bind_group_layout,
  validate_bind_group_layout_entry, validate_dynamic_bindings}`,
  `vertex::validate_vertex_steps`, and `view::{validate_texture_view,
  resolve_texture_view_defaults, resolve_texture_view_usage, compute_render_extent,
  compute_render_extent_result, is_format_in,
  impl-TextureComponentSwizzle::is_identity}`, plus
  `format::impl-TextureFormat::is_depth_stencil_component`. (`validate_vertex_buffers`
  is a thin wrapper inlined into `main`; its core `validate_vertex_steps` is present.)
  The ELF differs from the pre-fix ELF (234 248 B / `77043f08…` / BuildID `3c5b2137…`)
  and from the 23:40 intermediate ELF (same as pre-fix; archived, see below). **B2-11
  resolved.**
* `build/rattle-arm64/proof/SHA256SUMS` has **51 entries** covering all 51 files under
  `proof/` except itself — 15 current `src/` files, ELF, logs, summary, README, the
  `batch-2-first/` archive (22 entries; its own `SHA256SUMS` not counted), `phase-1/`
  (3), `lead-manual/` (4) — and
  `shasum -a 256 -c SHA256SUMS` passes (51/51 OK, RC 0).
* Guest cache (`~/.cache/rattleup/proof_wgpu-aaa8a771a68147d1/`): `proof_wgpu.rtb`
  702 958 B sha `df3cb2b6…` (23:47), `proof_wgpu.rtg` 378 590 B sha `4988f3a3…` (23:47),
  `proof_wgpu.theorem` **51 121 124 B** sha `d4229ab2…` (23:51; first batch-2 theorem
  51 096 676 B, phase-1 34 366 838 B), verdict ELF 247 768 B (23:52). The regenerated
  theorem contains the batch-2 functions (`validate_texture_view` 62×,
  `validate_vertex_buffers`/`steps` 44×, `validate_bind_group_layout` 93×,
  `validate_bind_group_layout_entry` 51×, `validate_dynamic_bindings` 43×,
  `resolve_texture_view_defaults` 48×), and `rtb` contains `proof_wgpu::bind_group::…`,
  `::view::…`, `::vertex::…` bodies.
* Archives under `build/rattle-arm64/proof/`: `batch-2-first/` is the 23:40:17 run
  (260 s; 15 files; tree hash `61c5dd46…`; `main.rs` 7983 B; ELF 234 248 B /
  `77043f08…` / BuildID `3c5b2137…`; qemu 0) — post-B2-1 fix but **before** the smoke
  extension; historical, not current evidence. `lead-manual/` holds the lead's original
  phase-1 proof run; `phase-1/` holds phase-1 records. The pre-fix 23:38 run is not
  preserved as an artifact set (recorded in B2-10).

### 6.3 What this does and does not establish (batch 2)

* **Does:** `rattle-run --proved` (bodies + theorem + verdict) exited 0 on a single-crate
  snapshot whose 14 module files are byte-identical to the reviewed post-fix `src/`
  (plus the extended smoke main); the theorem/bodies were regenerated and name the
  batch-2 functions; the proved ELF now embeds the batch-2 validators (42 `proof_wgpu::`
  symbols vs 30) and differs from the pre-fix ELF; the qemu exit-0 run executes a
  batch-2 path (`validate_texture_view`, `validate_vertex_buffers` →
  `validate_vertex_steps`, `validate_bind_group_layout`, `validate_dynamic_bindings`).
  This is Rattle's **Rust-dialect memory-safety verdict** for that crate.
* **Does not:** AnTT functional contracts (no `specs/`/`proofs/`), functional
  correctness, termination or panic-freedom; `src/tests.rs` (14 in-crate unit tests) and
  the 443 Cargo tests are outside the proof crate. Stage 1 remains unproved (only
  compile). The proof ran the **full x86-64 Rattle under qemu**, not the native arm64
  stage-1 compiler. The smoke exercises only one **valid** call per batch-2 module; no
  invalid batch-2 path is executed by the witness (memory safety of all paths is the
  theorem's claim).
* Provenance (re-checked this batch; unchanged from phase 1): full-rattle release
  `rattle-3237c1496` / upstream commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`
  (`anthropics/rattle`), archive `71fce15c…`, `rattle.real` `f33002fb…` =
  `BUILD-INFO.compiler_sha256`, `checked.tar.gz` `5e7eba55…` = `checked_sha256`;
  rattleup commit `9e70ea86…`. `prove.sh` re-verifies these on each run. Checksum-only
  provenance, no signature; download/extract was not re-run.

---

## 7. Unverified / residual risk

* **Rattle verdict scope:** Rust-dialect memory safety of the single-crate proof body
  (14 module files + extended smoke `main.rs`, `src/lib.rs` and `src/tests.rs`
  excluded). It is not AnTT functional correctness; no specs/proofs exist. Cargo
  integration tests (443) and `src/tests.rs` are outside the proof crate; stage-1
  `--tests` only proves parse/type-check/lower of the tests body, not execution or
  memory safety.
* **Smoke coverage / proved-ELF reachability (B2-11, resolved by task-17):** the
  extended smoke `main.rs` calls one valid path per batch-2 module; the proved ELF
  (247 768 B, `0b230298…`, 42 `proof_wgpu::` symbols) embeds the batch-2 validators and
  differs from the pre-fix ELF, and the qemu run executes a batch-2 path. Residual:
  only **valid** batch-2 calls are exercised (no invalid batch-2 path in the witness);
  memory safety of all paths is the theorem's claim. The earlier 23:40 ELF was
  byte-identical to the pre-fix ELF and is preserved as
  `build/rattle-arm64/proof/batch-2-first/` (historical); do not cite `77043f08…` as
  current.
* **x86-64 full Rattle under qemu** (not the native arm64 stage-1 compiler, which remains
  unproved). Third-party `rattleup` release provenance is checksum-verified (archive,
  `BUILD-INFO`, `rattle.real`, `checked.tar.gz`), not signature-verified; the download /
  extract was not re-run in this batch.
* `device/bgl.rs` ordering evidence is external (wgpu-core 29.0.1 + current wgpu.rs
  docs source); `/tmp/wgpu-src` omits the file. If the pinned commit's `EntryMap` were
  not sorted, B2-1 would be void — but both available upstream revisions sort, and the
  sorted-key comment has been stable in wgpu-core.
* `pipeline::VertexStep` field declaration not in the pinned excerpt (B2-8).
* The pin's `naga-types`/`wgpu-hal`/`wgpu-types` excerpts were used directly for the
  format/aspect tables; the snapshot is assumed to correspond to the pinned commit.
* The independent oracle is a second reading of upstream, not an execution of upstream;
  a shared misreading would not be caught. For B2-1 the upstream `EntryMap` source was
  checked separately.
* `src/` hash `ee8a7aee…` covers `src/*.rs` at review time; any later edit invalidates
  the reviewed hashes and the §6 proof-crate byte-identity result.
* Battery of tests run only in debug `cargo test --locked` (no release-mode run); oracle
  edge vectors include overflow/saturation paths.
* Extended-smoke doc updates pending at 23:54: `docs/verification-plan.md` line 8
  (260 s / 234 248 B) and `src/lib.rs`'s module list (B2-9).

---

## 8. Reproduce

```sh
cd /Users/xiaojun/wgpu
export PATH="$HOME/.cargo/bin:$PATH"

# full suite: 443 passed, 0 failed, 1 ignored doc test
cargo test --locked
cargo test --locked --test phase1_batch2_audit        # 9 audit tests
cargo test --locked --test view_tests                  # 82
cargo test --locked --test vertex_tests                # 67
cargo test --locked --test bind_group_tests            # 66

# source fingerprints (helpers from scripts/rattle-arm64/lib.sh)
source scripts/rattle-arm64/lib.sh
rattle_tree_hash src                                   # ee8a7aee...
rattle_tree_hash tools/rattle-smoke/src                # 3b7460ef...
shasum -a 256 src/view.rs src/vertex.rs src/bind_group.rs tests/phase1_batch2_audit.rs \
  tools/rattle-smoke/src/main.rs

# stage-1 native arm64 build (extended smoke; 6 s, only smoke steps rebuilt)
./scripts/rattle-arm64/build.sh
# full --proved rerun (extended smoke; x86-64 Rattle in the Lima VM, qemu; ~4-5 min)
./scripts/rattle-arm64/prove.sh

# stage-1 artifact checksums
(cd build/rattle-arm64 && shasum -a 256 -c SHA256SUMS)
# proof artifacts/checksums
(cd build/rattle-arm64/proof && shasum -a 256 -c SHA256SUMS)
```

```sh
# proof evidence checks used by the auditor (task-17, extended smoke)
for f in src/*.rs; do b=$(basename "$f"); case "$b" in lib.rs|tests.rs) continue;; esac
  cmp -s "$f" "build/rattle-arm64/proof/src/$b" || echo "DIFF $b"; done   # no output = all 14 identical
shasum -a 256 build/rattle-arm64/proof/proof_wgpu.bin                   # 0b230298...
source scripts/rattle-arm64/lib.sh
rattle_tree_hash build/rattle-arm64/proof/src                          # 112400f2...
python3 - <<'PY'   # main.rs == lib.rs minus cfg(test) tests + smoke main (10529 B)
import re
from pathlib import Path
lib=Path('src/lib.rs').read_text()
lib2,n=re.subn(r"#\[cfg\(test\)\]\s*\n\s*mod tests;\s*\n", "", lib, count=1)
lines=Path('tools/rattle-smoke/src/main.rs').read_text().splitlines()
while lines and (lines[0].startswith("//!") or lines[0].strip()==""): lines.pop(0)
gen=lib2.rstrip()+"\n\n"+"\n".join(lines).replace("use wgpu_rattle::","use crate::")+"\n"
print(gen==Path('build/rattle-arm64/proof/src/main.rs').read_text(), len(gen))
PY

# qemu runs of the fresh proved ELF and the stage-1 smoke ELF, independently (VM)
ssh -F /Users/xiaojun/.lima/rattle-alpine/ssh.config lima-rattle-alpine \
  'sha256sum /Users/xiaojun/rattle/local/proof-wgpu/proof_wgpu.bin; \
   qemu-x86_64 /Users/xiaojun/rattle/local/proof-wgpu/proof_wgpu.bin; echo PROOF_QEMU_EXIT=$?; \
   sha256sum /Users/xiaojun/wgpu/build/rattle-arm64/wgpu_rattle_smoke.elf; \
   qemu-x86_64 /Users/xiaojun/wgpu/build/rattle-arm64/wgpu_rattle_smoke.elf; echo SMOKE_QEMU_EXIT=$?'

# batch-2 coverage in the guest theorem/bodies (51 MB theorem; grep -a)
ssh -F /Users/xiaojun/.lima/rattle-alpine/ssh.config lima-rattle-alpine \
  'cd ~/.cache/rattleup/proof_wgpu-aaa8a771a68147d1 && \
   for n in validate_texture_view validate_vertex_buffers validate_bind_group_layout \
            validate_bind_group_layout_entry validate_dynamic_bindings; do \
     printf "%s=%s " "$n" "$(grep -a -c "$n" proof_wgpu.theorem)"; done; echo; \
   ls -la proof_wgpu.rtb proof_wgpu.rtg proof_wgpu.theorem proof_wgpu.bin'

# B2-11 resolved: the proved ELF now contains the batch-2 validators (42 symbols)
strings -n 8 build/rattle-arm64/proof/proof_wgpu.bin | grep "^proof_wgpu::" | sort -u
```
