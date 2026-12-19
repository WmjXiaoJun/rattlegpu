# Phase-2 next-batch independent review — render pass, bind-group resources, format features, Render Lab, Chinese README

Auditor: independent reviewer (`auditor`), 2026-12-20 01:16–01:40 CST.
Task: shared `task-31`. Write scope: this file and `tests/phase2_audit.rs` only (no `src/`
edits; no owner tests/docs modified by the auditor).

Upstream is pinned at wgpu commit `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`.
The three new modules were compared against `/tmp/wgpu-src/` excerpts:
`wgpu-core/src/command/render.rs` (`PassChannel::resolve` 105–180, errors 779–1050,
`RenderPassInfo::start` 1220–1788, `check_transient_attachment_ops` 1874–1880,
`begin_render_pass_inner` / `fill_arc_desc` 1882–2200),
`wgpu-core/src/device/resource.rs` (`create_buffer_binding` 3411–3563,
`create_sampler_binding` 3565–3612, `create_texture_binding` 3614–3657,
`create_tlas_binding` 3659–3694, `create_external_texture_binding*` 3696–3873,
`create_bind_group_inner` 3875–4136, `check_array_binding` 4138–4169,
`texture_use_parameters` 4171–4365), `wgpu-core/src/binding_model.rs`
(`BindGroup::validate_dynamic_bindings` 1858–1907, errors 117–...),
and `wgpu-types/src/texture/format.rs` (`guaranteed_format_features` 927–1078,
`sample_type` 1085–1193; both were diffed **byte-identical** to the
`wgpu-types` 31.0.1 crate in `~/.cargo/registry`, the oracle the owner tests use).

Reviewed code snapshot (next batch; unchanged through the audit). Doc rows are the versions read during the review / refreshed by the lead at 01:24–01:32; `docs/demo.css` 72798 B `88c67a60…`, `docs/screenshot.png` 957267 B `4216d88d…` (01:32):

| file | bytes | lines | SHA-256 (first 16) |
|---|---|---|---|
| `src/pass.rs` (new) | 69489 | 1686 | `aa698aa26e8a074e` |
| `src/bind_group_resource.rs` (new) | 71618 | 1803 | `7049a63e7e578143` |
| `src/format_features.rs` (new) | 24180 | 553 | `7fdd563ce5890e42` |
| `tests/pass_tests.rs` (new) | 157146 | 4837 | `91a6d0aa09a15172` |
| `tests/bind_group_resource_tests.rs` (new) | 134954 | 4246 | `1a678506ee2ce4f5` |
| `tests/format_features_tests.rs` (new) | 63563 | 1599 | `5c69f5058c4ea21b` |
| `tests/phase2_audit.rs` (new, auditor) | — | 1319 | `0bf440d89952f0b1` |
| `tools/rattle-smoke/src/main.rs` (extended, 552 lines) | 17051 | 552 | `8666192b44220db2` |
| `docs/scene.js` (new Render Lab) | 75182 | 2115 | `b584ca8caa24dd36` |
| `README.zh-CN.md` (new; refreshed 01:32) | 49741 | 415 | `c9da1af8be59db4d` |
| `README.md` (refreshed 01:29) | 16960 | — | `064b2ca92d4d1fdb` |
| `docs/index.html` (Render Lab; refreshed 01:31) | 70158 | — | `bf825eb0c8e0dc57` |
| `src/` tree hash | — | 21 `.rs` = 19 modules + lib + tests | `1fdd16bd…` |
| smoke tree (`tools/rattle-smoke/src`) | — | 1 file, 552 lines | `b4667d04…` |

`src/` tree hash: `1fdd16bd4d5e82ca256af30292b4fcdda996fc6365794f8fc906395f075d2379`
(unchanged before/after audit). 19 modules exported from `src/lib.rs` (the three new
modules are `pub mod`); 21 `.rs` files incl. `lib.rs` and `tests.rs`.

---

## 1. Executive summary

* **No functional accept/reject or error-payload defect was found in the new batch.**
  `pass.rs` (render-pass descriptor validation: phase 1 `fill_arc_desc` + phase 2
  `RenderPassInfo::start`), `bind_group_resource.rs` (bind-group resource entries) and
  `format_features.rs` (`sample_type`, `guaranteed_format_features`) were compared
  against the pinned upstream rules in order and exercised with independent probes.
* **The only accept/reject differences from upstream are the documented omissions and
  totalizations** (see §8): (a) same-texture / subresource overlap detection
  (`ColorAttachmentError::SubresourceOverlap`) is **not ported** — the pass module has
  no texture identity, so two attachments of the same texture/mip/layer are accepted;
  (b) compute pass and timestamp/occlusion-query validation are omitted (nothing else
  exists in upstream's `begin_compute_pass_inner`); (c) a non-color/compressed format in
  the bytes-per-sample list is a port `UnsupportedTargetFormat` error instead of
  upstream's `unwrap()` panic; (d) `multiview_mask` `Some(0)` and ≥32-layer totalizations;
  (e) defensive `InvalidTextureViewAspect` instead of upstream's `sample_type(...).unwrap()`
  panic. All are documented in module headers and pinned by owner tests.
* **`format_features.rs` is exhaustively differential-tested, not sampled:** 118 formats
  × 16 toggle masks × `TEXTURE_ATOMIC` on/off = 3776 `guaranteed_format_features`
  comparisons and 118 × 7 aspects × 16 masks = 13216 `sample_type` comparisons against
  `wgpu-types` 31.0.1; pinned snapshot and 31.0.1 are identical for both functions
  (auditor diffed 927–1195: no diff). A separate golden table also pins all values.
* **`pass.rs` and `bind_group_resource.rs` order/payload checks:** owner suites are
  166 and 155 tests. The auditor added **6 independent probe tests**
  (`tests/phase2_audit.rs`, 1319 lines): phase-1/phase-2 precedence, depth/stencil
  channel resolution, geometry/D3/multiview, resolve-target order + bytes-per-sample,
  bind-group precedence, and success-path arrangement (sorted entries, dynamic records,
  late-sized bindings, buffer arrays, storage/external/TLAS mapping). **6/6 pass.**
  No mismatch with the pinned order was found.
* **Tests:** `cargo test --locked` → **962 passed, 0 failed, 2 ignored doc-tests, 0
  warnings** before the auditor file; **968 passed** with the 6 audit tests (same 2
  ignored, 0 warnings). New: `pass_tests` 166, `bind_group_resource_tests` 155,
  `format_features_tests` 22; `phase2_audit` 6. Existing 619 unchanged.
* **Demo / Render Lab:** `docs/scene.js` (2115 lines) is a real, self-contained
  three-backend renderer (WebGPU/WGSL → WebGL2/GLSL ES 3.00 → Canvas 2D painter) with a
  24-facet crystal, three ring orbits, a 520-quad starfield and a fading ground grid;
  `?renderer=webgpu|webgl2|2d`, `window.RattleRenderLab.state()/.probe()/backends`
  are exposed. Static checks pass after the update: JSC parse OK, **75 unique ids**,
  local `demo.css`/`demo.js`/`scene.js` only, 9/9 anchors, 37/37 `demo.js` and
  **13/13 `scene.js`** `byId` targets exist, zero `http(s)` URLs in either script;
  `#render-lab` section and both script tags present. `README.zh-CN.md` (415 lines, 49 741 B,
  107 links) has no broken relative link. `docs/index.html`/`screenshot.png` were
  refreshed with the Render Lab and then re-refreshed for the next-batch proof (01:31/01:32). **Not runtime-tested**: no Chrome /
  WebGPU / WebGL on this host; the `?renderer=` hooks and `state()/probe()` were not
  executed. The owner's screenshot (1440×2600) was inspected: it shows the Render Lab
  live at 60 fps / WebGPU 1158×622, 24-facet crystal + rings + starfield + grid and the
  controls and the refreshed **968 / 292 s / 360,896 B / `6cdac30d…`** stats.
* **Rattle evidence (next batch) is fresh and verified** (§9): stage-1 smoke ELF
  **668 352 B, SHA `f986f3b2…`, BuildID `0cdee80923bee73f`**, qemu exit 0 (auditor
  re-ran); `--proved` **exit 0 in 292 s** (host `real 4m52.338s`), proved ELF
  **360 896 B SHA `6cdac30d…`**, BuildID `55ce830f0a9c4fa6`, qemu exit 0 (auditor
  re-ran); proof crate 20 files `3bc43ad2…`, `main.rs` 18 825 B regenerated exactly,
  19 modules byte-identical to `src/`; theorem 91 142 902 B (`ed80abea…`) names all
  new functions; proof ELF has **100 `proof_wgpu::` symbols** incl. `pass`,
  `bind_group_resource`, `format_features`. The first attempt failed in 1 s on an
  inline `wgpu_rattle::` path (fixed); the second was OOM-killed at 2 GiB (VM
  resized to 6 GiB; F11); the third is the evidence.
* **Docs at review close (F1, RESOLVED):** all pages were refreshed by the lead
  01:24–01:35 and verified: README.md + verification-plan (01:29), porting-roadmap
  (01:24), README.zh-CN.md (01:32; 968 tests, 19 modules, 360 896 B, `6cdac30d…`,
  292 s, 100 symbols; 125/125 links resolve), docs/index.html (01:31), docs/demo.md
  (01:31), docs/demo.css (01:31), docs/screenshot.png (01:32; inspected: 968 / 292 s /
  360,896 B / `6cdac30d…` + Render Lab), proof/README.txt (01:31; next-batch CURRENT,
  `final-batch/` labelled historical/partial), proof/SHA256SUMS (90/90 OK), and
  `docs/local-rattle-arm64.md` re-refreshed at 01:33:29 and 01:35:19 (fully consistent: `1fdd16bd…`,
  19 modules, 20-file proof crate, main 18 825 B, 360 896 B/`6cdac30d…`, 292 s /
  `4m52.338s`; old figures only in historical rows; records attempts 1/2/3, the OOM at
  397 s, the 6 GiB VM and the `--preflight` memory guard; 34/34 links resolve). Only
  `src/lib.rs`'s crate-doc bullet
  list is stale (8 of 19 modules; doc only). No doc remains on phase-1 figures as current.
* **Rattle evidence (next batch) is fresh and verified** (§9): stage-1 smoke ELF
  **668 352 B, SHA `f986f3b2…`, BuildID `0cdee80923bee73f`**, qemu exit 0 (auditor
  re-ran); `--proved` **exit 0 in 292 s** (host `real 4m52.338s`), proved ELF
  **360 896 B SHA `6cdac30d…`**, BuildID `55ce830f0a9c4fa6`, qemu exit 0 (auditor
  re-ran); proof crate 20 files `3bc43ad2…`, `main.rs` 18 825 B regenerated exactly,
  19 modules byte-identical to `src/`; theorem 91 142 902 B (`ed80abea…`) names all
  new functions; proof ELF has **100 `proof_wgpu::` symbols** incl. `pass`,
  `bind_group_resource`, `format_features`. The first attempt failed in 1 s on an
  inline `wgpu_rattle::` path (fixed); the second was OOM-killed at 2 GiB (VM
  resized to 6 GiB; F11); the third is the evidence.

---

## 2. Scope and method

* Read the three new modules in full, their module docs, error enums and the owner
  tests (names + key assertions), and the upstream excerpts named above. Rules were
  checked in order: first failing check wins; payload fields and variants compared.
* `format_features.rs`: verified the oracle relationship first (pinned snapshot vs
  31.0.1 diff = 0 over lines 927–1195), then the owner's exhaustive differential tests
  (not a copy of the port: they rebuild `expected_*` and call `wgpu_types` directly),
  the golden table, and the toggle-gate boundary tests. Checked the port's
  `guaranteed_format_features_checked` against upstream's
  `require_features(format.required_features())?` + guaranteed-table branch.
* `bind_group_resource.rs`: line-by-line comparison with `create_bind_group_inner`
  and its helpers; independent probes for precedence and for success-path arrangement.
* `pass.rs`: line-by-line comparison with `fill_arc_desc` and
  `RenderPassInfo::start`; independent probes for precedence, channel resolution,
  multiview, resolve ordering and bytes-per-sample.
* Demo: static HTML/JS/link analysis (Python) + JavaScriptCore syntax check; inspected
  `docs/screenshot.png` before and after the lead refresh; read `docs/demo.md` Render
  Lab section and `README.zh-CN.md`; re-ran static/link checks on the final refreshed
  pages; could not run a browser.
* Auditor tests live only in `tests/phase2_audit.rs`; `src/` was not edited.

---

## 3. Rule matrix — `src/format_features.rs`

Ports two `wgpu-types` 31.0.1 tables, exhaustive over all 118 formats:

| item | upstream | port | notes |
|---|---|---|---|
| `sample_type(aspect, toggles)` | `TextureFormat::sample_type` 1085–1193 | `TextureFormat::sample_type(&self, Option<TextureAspect>, FormatFeatureToggles)` | `toggles.float32_filterable` replaces `Option<Features>`; all other toggles ignored; `None` features ≡ empty |
| `guaranteed_format_features(features, toggles)` | 927–1078 | `TextureFormat::guaranteed_format_features(Features, FormatFeatureToggles)` | `device_features` read only for `TEXTURE_ATOMIC`; 4 missing gates (RG11B10UFLOAT_RENDERABLE, BGRA8UNORM_STORAGE, FLOAT32_FILTERABLE, FLOAT32_BLENDABLE) via named toggles |
| post-processing | FILTERABLE iff sample_type is filterable float; BLENDABLE iff filterable float **or** float32_blendable for R32/Rg32/Rgba32Float; STORAGE_ATOMIC iff STORAGE_ATOMIC usage | same (`set_flag` helper) | pinned by differential + golden tests |
| required-feature check | `require_features(format.required_features())` before guaranteed table | `guaranteed_format_features_checked` → `Err(missing)` / `Ok(table)` | adapter-specific branch deliberately not ported |

* Upstream line refs: `wgpu-types/src/texture/format.rs:927-1078` and `1085-1193`;
  pinned copy and `wgpu-types-31.0.1` are byte-identical there (auditor `diff` of
  927–1195 → identical).
* Owner tests: 22, incl. exhaustive differentials
  (`guaranteed_format_features_matches_wgpu_types_exhaustively`,
  `sample_type_matches_wgpu_types_exhaustively`), golden tables, toggle boundaries,
  `guaranteed_format_features_checked` for all formats, MSAA baseline (X4 + resolve
  only), `sample_type` aspect rules.
* No defect and no new port-only gap in this module. The two toggles not in the port's
  32-bit `Features` are named booleans — same pattern as earlier modules; the module
  documents the mapping. `FormatFeatureToggles` is `Copy`/`Default` with `NONE`/`ALL`
  and `with_*` builders; `.none()`/`.all()` equivalents.

---

## 4. Rule matrix — `src/bind_group_resource.rs`

Ports `Device::create_bind_group_inner` and its pure-callable helpers. Inputs are plain
metadata (`BufferResource`, `SamplerResource`, `TextureViewResource`,
`AccelerationStructureResource`, `ExternalTextureResource`).

| # | rule | upstream | port / notes |
|---|---|---|---|
| 1 | entry count | 3875+: `actual != expected` → `BindingsNumMismatch{actual,expected}` before anything | same; first check |
| 2 | per-entry lookup | `.get(binding)` else `MissingBindingDeclaration(binding)` | `find_layout_entry`; payload uses descriptor `entry.binding` |
| 3 | dispatch on resource kind | Buffer, BufferArray, Sampler, SamplerArray, TextureView (ExternalTexture decl → `create_external_texture_binding_from_view`), TextureViewArray, AccelerationStructure(Array), ExternalTexture | same order; arrays run `check_array_binding` before elements |
| 4 | buffer element | `create_buffer_binding`: ty match (WrongBindingType "UniformBuffer, StorageBuffer or ReadonlyStorageBuffer"), offset alignment, usage, zero size, range, storage size alignment, range limit, dynamic record, min-size / late size | delegated to audited `binding::validate_buffer_binding`; mapped to flat `CreateBindGroupError`; dynamic record and late size added here |
| 5 | sampler | `create_sampler_binding`: Filtering → any filtering, comparison false; NonFiltering → filtering false, comparison false; Comparison → comparison true; else WrongBindingType "Sampler" | same order (`WrongSamplerFiltering` before `WrongSamplerComparison`) |
| 6 | texture use | `texture_use_parameters`: DepthStencilAspect (both bits) → Texture: multisample, sample-type compat, dimension, texture_binding_view_dimension, TEXTURE_BINDING usage, use = RESOURCE|DEPTH/STENCIL_SAMPLED → StorageTexture: format, dimension, tbvd, mip==1, swizzle identity, STORAGE_BINDING usage, access → ExternalTexture: D2, mip==1, format ∈ {Rgba8Unorm, Bgra8Unorm, Rgba16Float}, samples==1, TEXTURE_BINDING → `_` WrongBindingType "SampledTexture, ReadonlyStorageTexture or WriteonlyStorageTexture" | same order; `texture_sample_type(format, aspects, float32_filterable)` maps resolved aspect bits to the sample type; FILTERABLE override reads `ctx.format_features.flags`; `InvalidTextureViewAspect` is a defensive port variant |
| 7 | TLAS | `AccelerationStructure{vertex_return}` + `ALLOW_RAY_HIT_VERTEX_RETURN` → `MissingTLASVertexReturn`; else WrongBindingType "Tlas" | same |
| 8 | ExternalTexture resource | kind check `ExternalTexture` else WrongBindingType "ExternalTexture" (planes/params are creation-time invariants) | same; unit metadata |
| 9 | duplicate bindings | only after all entries validated: sort by binding, adjacent scan → `DuplicateBinding(first)` | stable insertion sort; first duplicate in ascending binding order; per-entry errors win |
| 10 | dynamic info | stable sort by `binding_idx`; array elements keep element order | stable insertion sort; `validate_dynamic_offsets` forwards to `bind_group::validate_dynamic_bindings` |
| 11 | late-sized bindings | one per layout `Buffer{min_binding_size: None}` in ascending layout binding order; array values last-element-wins | sorted layout indices; last-write-wins map; buffer arrays pinned |

Port-only/documentation notes (all in the header): `Some(0)` array count semantics;
`float32_filterable` boolean; context `format_features` is single-format for the
`FILTERABLE` override (mixing formats needs per-entry validation); `TextureViewResource`
extra fields (`mip_level_count`, `swizzle`, `texture_binding_view_dimension`) default to
1 / identity / None; resource identifiers in payloads replaced by plain values;
upstream's `Device`, `DestroyedResource`, `BindingError` and
`ResourceUsageCompatibility` wrappers omitted (their binding-level variants folded in).

**Auditor probes (all pass):** count before lookup; lookup before wrong-usage buffer;
array length before element errors; `PARTIALLY_BOUND_BINDING_ARRAY` acceptance; offset
alignment before usage (`min_uniform_buffer_offset_alignment`, 256); duplicate after
per-entry (per-entry error wins; smallest duplicate reported); DepthStencilAspect before
WrongBindingType; texture order (multisample → sample type → dimension → tbvd → usage);
storage access → `TextureBindingUse` mapping, mip count, external format, TLAS flag;
success arrangement with unsorted layout + reversed descriptor order (entries sorted
`[0,2,5,9]`, late-sized `[(0,768),(5,768)]`, dynamic `{binding 2, range 256..320,
max 704}`); dynamic buffer array (two records in element order, late size = last
element 128); two dynamic bindings sorted by binding index.

---

## 5. Rule matrix — `src/pass.rs`

Ports the pure descriptor checks of `begin_render_pass_inner` / `fill_arc_desc`
(phase 1) and `RenderPassInfo::start` (phase 2). Inputs: `AttachmentView` (pure view
state), `RenderPassDescriptor`, `PassValidationContext` (limits, features, downlevel,
selective_multiview, strict_webgpu_compliance, format_features table).

### Phase 1 (`fill_arc_desc`)

| # | rule | notes |
|---|---|---|
| 1 | `color_attachments.len() > limits.max_color_attachments` → `TooMany{given,limit}` (None slots count) | first check; auditor probe: wins over strict DontCare |
| 2 | each Some color in index order: strict `LoadOp::DontCare` → `LoadOpDontCareUnderStrictWebgpuCompliance`; `TRANSIENT_ATTACHMENT` usage and `(load, store)` not `(Clear|DontCare, Discard)` → `InvalidTransientAttachmentOp` | strict check first (auditor probe); index order; None skipped |
| 3 | depth-stencil: `!format.is_depth_stencil_format()` → `InvalidDepthStencilAttachmentFormat`; transient depth/stencil op rules (depth then stencil): both ops present → pair check (even if read_only), else read_only → `ReadOnlyTransient*Attachment`; then depth channel resolve (read-only load/store; else NoLoad, clear value/range/NoClearValue, DontCare strictness, NoStore); stencil similarly (Clear(None)→0, & 0xFF); no-aspect channels with ops → `*OpsWithoutAspect` | depth resolved before stencil; `DepthOpsWithoutAspect` before stencil resolve; auditor probes |

### Phase 2 (`RenderPassInfo::start`)

| # | rule | notes |
|---|---|---|
| 4 | depth-stencil first: `check_multiview`, `add_view` (format preconditions, render_extent, extent, sample count) | depth fixes extent before colors (probe) |
| 5 | each Some color in index order: `check_multiview`; `add_view`; aspects must intersect COLOR|PLANE_0..2 → `InvalidFormat`; D3 depth-slice (`MissingDepthSlice`, `DepthSliceLimit`), non-D3 + slice → `UnneededDepthSlice`; bytes-per-sample over **all** Some color formats; (omitted: overlap); init; resolve target | extent-before-samples (probe); D3 limit from `view.mip_depth_or_array_layers` |
| 6 | resolve target: `check_multiview(resolve)` first; (port: format precondition); `TextureViewIsNotRenderable`; extent vs color's render extent → `AttachmentsDimensionMismatch{expected_location: color location, actual_location: resolve location}`; `InvalidResolveSampleCounts{src,dst}`; `MismatchedResolveTextureFormat`; `MULTISAMPLE_RESOLVE` flag → `UnsupportedResolveTargetFormat`; transient usage → `InvalidTransientResolveTarget` | order verified with probes (multiview → extent → samples → format → flag → transient); bytes-per-sample before resolve |
| 7 | no attachment → `MissingAttachments`; then explicit `multiview_mask`: msb ≥ detected layers → `MultiViewMismatch`; mask != full → `MissingSelectiveMultiview` unless `selective_multiview` | probe: MissingAttachments before mask; mask `Some(1)` on 2 layers → MissingSelectiveMultiview unless selective; `Some(3)` OK; `Some(4)`/`Some(0)` → mismatch |
| 8 | multiview detection: layers = `array_layer_count`; ≥2 must be D2Array else `MultiViewDimensionMismatch`; first layer count sets config; later different → `MultiViewMismatch`; first multi-layer requires `Features::MULTIVIEW` then `layer_count <= max_multiview_view_count` else `TooManyMultiviewViews` | probes: feature missing, limit, single-after-multi mismatch (before feature), dimension |

Omitted (documented in header): device/resource validity & same-device, encoder state,
debug groups, error scopes, resource state/usage/memory-init tracking, **same-texture
overlap** (`SubresourceOverlap`; needs tracker identity), `timestamp_writes`,
`occlusion_query_set`, `label`, HAL construction, `READ_ONLY_DEPTH_STENCIL` usage
mapping. `begin_compute_pass_inner` has no descriptor validation other than timestamp
writes, so compute pass validation is omitted together with timestamp/query.

Port additions/adaptations: `TextureViewFormatNotRenderable` and
`MissingSelectiveMultiview` variants; format preconditions (`MissingFeatures` from
`texture_format.required_features()` / `format.required_features()`;
`allowed_usages` must contain RENDER_ATTACHMENT) at first phase-2 touch, before
`render_extent` (upstream at view creation; unreachable for valid views);
`ColorAttachmentError::UnsupportedTargetFormat` instead of panic; `Some(0)` mask and
≥32-layer totalizations; `MissingFeatures` carries bits; `LoadOp::DontCare` unit
variant; value-typed views.

**Auditor probes (all pass):** phase-1 precedence (count → strict DontCare → transient
pair → index order → color errors before depth format → phase-1 NoLoad before phase-2
renderability → read-only depth before stencil); depth/stencil channels (NoClearValue
before NoStore, out-of-range, NaN, strict DontCare, read-only load/store order,
no-aspect errors, stencil mask, transient read-only/ops pair); geometry/D3/multiview;
resolve/bytes ordering.

---

## 6. Demo deliverables — Render Lab and Chinese README

**`docs/scene.js`** (2115 lines, 75 182 B, added 01:15): real three-backend renderer,
no libraries/network: WebGPU (WGSL, 4× MSAA, depth) → WebGL2 (GLSL ES 3.00, MSAA,
depth) → Canvas 2D painter's algorithm; scene constants `STAR_COUNT = 520`,
`RING_MAJOR_SEGMENTS = 72`, `RING_MINOR_SEGMENTS = 6`, 24-facet crystal geometry
(`buildCrystalTriangles`), rings, stars, grid; quality presets; orbit controls, pause,
wireframe, reset; resize/DPR; visibility pause; device-lost/fallback retry chain
(`onRuntimeFatal` → next backend on a fresh canvas); URL `?renderer=webgpu|webgl2|2d`;
`window.RattleRenderLab.{state,probe,backends}`; `probe()` samples canvas luminance.

**Static audit after the final refresh (all pass; re-run on the 01:31 index):**
* JSC `new Function(readFile(...))` → `SCENE_SYNTAX_OK`, `DEMO_SYNTAX_OK` (scene.js
  75 182 B / 01:15:32 unchanged; demo.js 00:28 unchanged; demo.css refreshed
  01:31:33, 72 798 B).
* `docs/index.html` (70 158 B, mtime 01:31:31; 10× 968, `6cdac30d…`): 75 ids all
  unique; local refs `demo.css`, `demo.js`, `scene.js` all exist; 9/9 anchors resolve;
  `<script>` tags are the two local files; no external JS; `id="render-lab"` section
  present; `scene.js` referenced; 13/13 `scene.js` `byId` targets and 37/37 `demo.js`
  targets exist in the DOM; 0 `http(s)` URLs in either script.
* `docs/demo.md` (44 838 B, 01:31:50; 16 relative links, all resolve from `docs/`)
  documents the Render Lab; `README.zh-CN.md` (49 741 B, 415 lines) has 125 links,
  **0 broken local links**; README.md (16 960 B) has 69 links, 0 missing
  (`docs/phase2-review.md` now exists); `docs/local-rattle-arm64.md` 34/34 links
  resolve. README.md/zh-CN both link `docs/scene.js` and the Render Lab; zh-CN is the
  full v1.1 translation (968 tests, 19 modules, 360 896 B / `6cdac30d…`, 292 s, 100
  symbols).
* Screenshot `docs/screenshot.png` (957 267 B, 1440×2600, sha `4216d88d…`, 01:32:12)
  inspected **after refresh**: Render Lab shows `WebGPU · 60 fps · 1158 × 622`, the
  24-facet crystal, three rings, starfield and ground grid plus controls; the stats
  block now shows **968 / 292 s / 360,896 B / `6cdac30d…`**.
* **Not run:** no Chrome/WebGPU/WebGL in this host, so actual pixel output, fallback
  transitions, `?renderer=` overrides and `state()/probe()` were not executed; the
  renderer's correctness is taken from code reading + owner screenshot. Scope is
  clearly stated on the page and in docs: Render Lab is a browser rasteriser demo,
  not part of the Rattle proof.

`README.zh-CN.md` (refreshed 01:32) is the full v1.1 Chinese translation aligned with
the English README: 19-module table (adds `pass`, `bind_group_resource`,
`format_features`), 968-test table, proof section (100 symbols, 292 s / 360 896 B /
`6cdac30d…`, 20-file proof crate), Render Lab section, quick start, boundaries, docs
index, and the v1.1 vs v1.0.0 history. (The 01:16 version read during the audit was
still the 619-test / 16-module text with a "下一批（在研）" section; it was refreshed
after the proof, F1.)

---

## 7. Tests, coverage, gaps

| target | before batch | now (owner) | + auditor | notes |
|---|---|---|---|---|
| unit (`src/tests.rs`) | 14 | 14 | — | |
| `bind_group_resource_tests` | — | 155 | — | new module |
| `bind_group_tests` | 102 | 102 | — | |
| `copy_command_tests` | 53 | 53 | — | |
| `copy_oracle` | 19 | 19 | — | |
| `copy_range_oracle` | 26 | 26 | — | |
| `extent_oracle` | 7 | 7 | — | |
| `format_features_tests` | — | 22 | — | exhaustive 31.0.1 differential |
| `format_oracle` | 6 | 6 | — | |
| `limits_oracle` | 15 | 15 | — | |
| `pass_tests` | — | 166 | — | new module |
| `phase1_audit` | 10 | 10 | — | |
| `phase1_batch2_audit` | 9 | 9 | — | |
| `phase1_final_audit` | 5 | 5 | — | |
| `phase2_audit` | — | — | 6 | auditor probes (this review) |
| `pipeline_tests` | 82 | 82 | — | |
| `sampler_tests` | 21 | 21 | — | |
| `validation_oracle` | 21 | 21 | — | |
| `validation_tests` | 80 | 80 | — | |
| `vertex_tests` | 67 | 67 | — | |
| `view_tests` | 82 | 82 | — | |
| **total** | **619** | **962** | **6** | **968** with audit; 2 ignored doc-tests |

* `cargo test --locked` → 962 passed / 0 failed / 2 ignored doc-tests / 0 warnings
  before the audit file; 968 passed with it (0 warnings, same 2 ignored).
* `tests/phase2_audit.rs`: 6 tests (see §4/§5 probe lists). All pass. It is an
  independent probe suite, not a second full model.
* Most valuable uncovered-by-owner gaps (see §8): pass same-texture overlap; not
  tested because impossible without texture identity.

---

## 8. Findings

No functional code defect (accept/reject, ordering or payload) was found in the new
batch. The items below are gaps, documented port-only choices or doc-state.

### F1 — DOC STATE — RESOLVED (all pages refreshed and consistent; only `src/lib.rs`'s crate-doc bullet list is stale)

* Refreshed and verified against the next-batch proof: `README.md` and
  `docs/verification-plan.md` (01:29), `docs/porting-roadmap.md` (01:24),
  `README.zh-CN.md` (01:32: 968 tests, 19 modules, 360 896 B, `6cdac30d…`, 292 s,
  100 symbols, v1.1 vs v1.0.0 history; 125/125 links resolve), `docs/index.html`
  (01:31; 75 unique ids, 37/37 demo + 13/13 scene targets, 9/9 anchors, local assets
  only), `docs/demo.md` (01:31; 16 links OK), `docs/demo.css` (01:31),
  `docs/screenshot.png` (01:32; inspected: 968 / 292 s / 360,896 B / `6cdac30d…` +
  Render Lab live WebGPU 60 fps), `build/rattle-arm64/proof/README.txt` (01:31:
  next-batch CURRENT, archives historical including the partial `final-batch/`),
  `build/rattle-arm64/proof/SHA256SUMS` (01:31; 90 entries, 90/90 OK over 90 of 94
  files, 4 manifest files excluded).
* `docs/local-rattle-arm64.md` was re-refreshed at 01:33:29 and again at 01:35:19
  (guard docs) and is now internally consistent: header "Snapshot: next batch (current, 2026-12-20 ~01:00–01:29)", `src/`
  `1fdd16bd…` (11×), 19 modules (10×), proof crate 20 `.rs` = 19 modules + `main.rs`
  18 825 B, `3bc43ad2…`, 360 896 B / `6cdac30d…`, 292 s / `real 4m52.338s`, 100
  symbols; old `8084e13a…` / `264 976` / `5m36.272s` appear only in historical rows
  (`8084e13a` 6×, all historical). It records all three proof attempts — 1 s inline
  `wgpu_rattle::` failure, **OOM exit 137 at 397 s on the 2 GiB VM**, success after
  resize to **4 CPUs / 6 GiB** — with run-log names, and states the 6 GiB requirement;
  it also documents the new `--preflight` memory guard (13× `preflight`, 15× `6 GiB`).
  34/34 relative links resolve.
* Still stale (doc only): `src/lib.rs` (01:00) declares all 19 `pub mod`s but its
  crate-doc bullet list names only the first 8 modules.
* No docs remain on phase-1 figures as "current".

### F2 — GAP (documented): render-pass same-texture / subresource overlap is not ported

`pass.rs` omits upstream `check_attachment_overlap` → `ColorAttachmentError::SubresourceOverlap`
because the port has no texture identity/tracker index (`AttachmentView` is pure view
state). Consequence: two color attachments (or a color + resolve target) that alias
the same texture mip/layer are **accepted** by the port where upstream rejects them.
The omission is documented in the module header, and it is the only accept/reject
difference in the pass slice beyond totals/panics. Fix would need a caller-supplied
texture/tracker identity (or a separate overlap helper over `(texture_id, mip, layer)`).

### F3 — GAP (documented): compute pass and timestamp/occlusion query validation omitted

`begin_compute_pass_inner` has no descriptor validation other than
`validate_pass_timestamp_writes` (not in the pinned snapshot; query types and
`Features::TIMESTAMP_QUERY` not ported). `timestamp_writes`, `occlusion_query_set`,
`label` are omitted from `RenderPassDescriptor`. Render-pass descriptor checks only.

### F4 — INFO: bytes-per-sample port addition replaces upstream panic and can reorder an invalid later format

`validate_color_attachment_bytes_per_sample` upstream `unwrap()`s byte cost and
alignment; the port returns `ColorAttachmentError::UnsupportedTargetFormat` instead.
Because upstream computes bytes per sample over **all** `Some` color formats at the
first `Some` attachment, an invalid/compressed format at a later index surfaces as
`UnsupportedTargetFormat` there instead of `InvalidFormat` at that index; index 0 still
reports `InvalidFormat` first. Documented and pinned by owner tests
(`later_invalid_color_format_is_totalized_by_the_all_formats_byte_check`, etc.).

### F5 — INFO: multiview-mask totalizations are port-only

Upstream `multiview_mask: Option<NonZeroU32>`; the port uses `Option<u32>`:
`Some(0)` → `MultiViewMismatch`; a detected layer count ≥32 (upstream `1 << detected`
would overflow) uses `u32::MAX` as the full mask. Documented and pinned by owner tests
(`large_multiview_layer_count_totalizes_the_full_mask`, mask `Some(0)`).

### F6 — INFO: context stand-ins and single-format `format_features`

* `PassValidationContext::{strict_webgpu_compliance, selective_multiview}` are booleans
  standing in for `InstanceFlags::STRICT_WEBGPU_COMPLIANCE` / `Features::SELECTIVE_MULTIVIEW`
  (not in this crate's flags; `InstanceFlags` not in the pinned excerpt; default false
  assumed as before). `BindGroupValidationContext::float32_filterable` stands in for
  `Features::FLOAT32_FILTERABLE`.
* `BindGroupValidationContext::format_features` is a single format's features; it is
  read only for the FILTERABLE override in the filterable-float case. A bind group
  mixing formats with different FILTERABLE flags must be validated entry-by-entry with
  a matching context (documented, same shape as the earlier B2-2 gap).
* `PassValidationContext::format_features` is keyed by resolved format; absent entry
  = `TextureFormatFeatures::default()` (no usages/flags) → `TextureViewFormatNotRenderable`
  / missing MULTISAMPLE_RESOLVE; caller must resolve the formats it uses. Documented.

### F7 — INFO: `TextureViewResource` metadata defaults can hide real view properties

`TextureViewResource::new` defaults `mip_level_count = 1`, identity swizzle,
`texture_binding_view_dimension = None`; `from_view_info` copies `mip_level_count` but
`TextureViewInfo` has no swizzle / texture-level binding-view-dimension, so those stay
default. A caller binding a multi-mip/swizzled view without setting them could pass the
storage mip-1/swizzle checks. Documented in the module/constructor docs and pinned by
owner tests; callers should use the full metadata.

### F8 — INFO: pass format preconditions and payload adaptations

`TextureViewFormatNotRenderable` and `MissingSelectiveMultiview` are port-local
variants; missing format features (`required_features` of `texture_format` and resolved
`format`, `allowed_usages` RENDER_ATTACHMENT) are checked at the first phase-2 touch,
before `render_extent` (upstream validates at view creation; unreachable for views
created by a valid device). `RenderPassError::MissingFeatures` carries missing bit
sets; `LoadOp::DontCare` is a unit variant. Documented; tests pin.

### F9 — INFO: audit scope / no browser run

`pass.rs`/`bind_group_resource.rs` were verified by line-by-line upstream comparison +
targeted independent probes (6 tests), not a full second implementation; owner suites
(166/155) remain the broad coverage. `format_features.rs` is exhaustively differentially
tested by the owner (`wgpu-types` 31.0.1; auditor confirmed pinned snapshot == 31.0.1
for both functions). No Chrome/WebGPU/WebGL on this host: Render Lab runtime output,
fallback transitions, `?renderer=` overrides, `state()`/`probe()` and the owner's
Node/Chrome harness were not re-run; static checks + screenshot only.

### F10 — INFO (tooling): the first next-batch proof attempt failed in 1 s on an inline `wgpu_rattle::` path; fixed

The first `prove.sh` attempt (01:16:32) failed: `error: nothing named wgpu_rattle is in
scope` at proof `main.rs:555` — the smoke used the inline
`wgpu_rattle::pipeline::FormatFeaturesEntry` path, while the proof generator only
rewrites `use wgpu_rattle::` imports. Fix: import `FormatFeaturesEntry` (smoke tree
`b4667d04…`, 552 lines, same ELF `f986f3b2…`). Not evidence; the fresh proof rerun is
the evidence. Suggestion: have the generator rewrite standalone `wgpu_rattle::` paths
too (or keep a smoke lint for inline crate paths).

### F11 — TOOLING/RESOURCE — RESOLVED: `prove.sh` now has a memory preflight guard and creates a 4 CPU / 6 GiB VM; the OOM is documented

The first next-batch `--proved` run was killed with **exit 137 after 397 s** in the
theorem phase on the 2 GiB VM (`antt: memory is short, so some of the 2 jobs wait at
times: 369 MiB are left to take`; VM had 1969 MB RAM, no swap). After the lead resized
the VM to 4 CPUs / 6 GiB, the same run succeeded (292 s).

**Resolved (prove.sh updated 01:34:48, tweaked 01:35:19):**
* a fresh VM is created with `limactl create … --cpus=4 --memory=6 --disk=8` (line 137);
* a **memory preflight** runs before the proof: it reads guest `MemTotal`, compares it
  with `RATTLE_PROOF_MIN_MEM_KB` (default **5,500,000 kB** ≈ 5.25 GiB; the 6 GiB VM
  reports 6,063,432 kB), and on shortage **exits 2** with the OOM history and exact
  resize commands (`limactl stop; limactl edit $VM --memory 6 --cpus 4; limactl
  start`); it never resizes the VM itself and never appends FAILED to the recorded
  proof summary under `--preflight`;
* **`--preflight`** runs only the VM / guest-tool / memory checks and exits without
  generating the proof crate or starting a proof run (help + usage documented).
* Auditor verified on the 6 GiB VM: `prove.sh --preflight` → **exit 0**, "VM memory
  preflight: guest MemTotal 6063432 kB (~5.78 GiB) >= 5500000 kB; OK" … "preflight
  OK … (no proof run)"; with `RATTLE_PROOF_MIN_MEM_KB=999999999` → **exit 2** and the
  clear "too little memory … OOM-killed … exit 137 after 397 s … Resize the VM to
  4 CPUs / 6 GiB" message; `build/rattle-arm64/proof/proof-summary.txt` unchanged
  (sha `0b22c96f…`, mtime 01:28:53).
* **Documented:** `docs/local-rattle-arm64.md` (re-refreshed 01:35:19) records
  attempts 1/2/3 with run-log names, the OOM / exit 137 / 397 s, the resize to 4 CPUs /
  6 GiB, the guard, `--preflight`, the 5,500,000 kB threshold and the
  `RATTLE_PROOF_MIN_MEM_KB` test hook (34/34 links resolve); `proof/README.txt` says
  "after VM resize".

No action remains from this finding (optionally mention `--preflight` in the README
quick start; not required). Not a `src/` defect.

### F12 — ARCHIVAL: the previous fully-extended final-batch ELF and proof crate were not preserved when the top-level proof was overwritten

The next-batch `prove.sh` overwrote the top-level `proof/` ELF and generated `src/`
at 01:28. The lead then moved what remained of the phase-1 fully-extended run into
`proof/final-batch/`, but that archive contains only `README.txt`, its `SHA256SUMS`,
`proof-summary.txt`, `prove-console.out`, `build-smoke-extend-summary.txt` and
`rattle-proof-wgpu.err`. The **295 592 B ELF (`d6ce51c7…`), its 17-file `src/`
(`e9a15f6a…`) and run logs were overwritten and no copy survives** (final-batch/README.txt
states "NOT preserved"; only hashes/timing/log lines remain; the previous hashes remain
in `docs/phase1-final-review.md` and the archive summaries). The other archives
(`final-batch-first/`, `batch-2/`, `batch-2-first/`, `phase-1/`, `lead-manual/`) are
intact. Suggest archiving the previous top-level artifacts before each rerun (or have
`prove.sh` rotate them), as was already required for the earlier archives. Not a code
defect; the current proof is fresh and verified.

---

## 9. Rattle evidence — next batch

### 9.1 Native arm64 stage-1 build

* **Full build 46 s** (lead-reported; not re-measured by the auditor): `wgpu_rattle.rti`
  01:13:13, `.object` 01:13:26, `--tests` objects 01:13; it compiled the 19 modules,
  the `--tests` bodies and the smoke. After the 01:16:39 smoke fix (importing
  `FormatFeaturesEntry`) the persisted `build/rattle-arm64/summary.txt` is the
  **smoke-only rebuild**: date `2026-12-19T17:16:39Z`, **6 s** total;
  `wgpu_rattle` 4 steps cached (0 s), smoke 3 steps built (2 s), **`RATTLE BUILD OK`**;
  31 artifacts; `build/rattle-arm64/SHA256SUMS` verifies (RC 0).
* Fingerprints: `src/` **`1fdd16bd4d5e82ca256af30292b4fcdda996fc6365794f8fc906395f075d2379`**
  (unchanged through the audit), smoke tree
  **`b4667d04e5f058313552f6e46a7c7bcd2906cfcaa921780d3bc56ebc078534b9`** (552 lines,
  17 051 B; was `db8c0eef…` before the import fix), `rattle/library/third_party`
  `d3b8b36a…`, stage-1 compiler `6678f0ef…` (verified).
* Smoke ELF: **668 352 B, SHA-256
  `f986f3b2d15498e8e750cb79e07120a386b31dca8c937a31616465913bb7b591`**, BuildID
  **`0cdee80923bee73f`**. The auditor ran `qemu-x86_64 …/wgpu_rattle_smoke.elf` in the
  VM → **exit 0**. (The ELF is unchanged by the `FormatFeaturesEntry` import fix.)
* The extended smoke now also calls the next-batch entry points with valid inputs:
  `guaranteed_format_features` + `sample_type` (error exit 103),
  `validate_bind_group` (104), `validate_render_pass` (105), plus the earlier
  bind-group/copy-command/pipeline checks. Stage 1 establishes parse/type-check/lower
  + link only (no verdict).

### 9.2 Fresh full `--proved` run (third attempt — the evidence)

* `scripts/rattle-arm64/prove.sh --threads 2`, run date `2026-12-19T17:24:01Z`,
  finished 01:28:54 CST; guest `rattle-run --proved --build-only --threads 2` **exit 0
  in 292 s**; host `real 4m52.338s`, `user 9m20.937s`, `sys 0m4.922s`; stderr only
  the timing block; `rattle-proof-run.*` empty; `rattle-proof-wgpu.out` = guest path,
  `.err` = timing; **`RATTLE PROOF OK`**, `EXIT=0` (`/tmp/rattle-prove-nextbatch3.out`).
* Attempts before it (not evidence): (1) 17:16:32Z failed in 1 s with `error: nothing
  named wgpu_rattle is in scope` at proof `main.rs:555` — the smoke used an inline
  `wgpu_rattle::pipeline::FormatFeaturesEntry` path; fixed by importing the type
  (smoke `b4667d04…`; F10). (2) 17:16:49Z was **OOM-killed** (exit 137 after 397 s)
  on the 2 GiB VM during the theorem phase; VM resized to 4 CPUs / 6 GiB; F11. Both
  attempts are recorded in `docs/local-rattle-arm64.md` (attempts 1/2/3 and run-log
  names) and `proof/README.txt` says "after VM resize".
* Proof crate: **20 `.rs` files** (19 modules + `main.rs`), tree hash
  **`3bc43ad27fe3e31173a541b5356eff63273a75e63561a28005913910dd4ff140`**, generated from
  `src/` `1fdd16bd…` + smoke `b4667d04…`; `main.rs` **18 825 B**. All 19 module files
  are **byte-identical to current `src/*.rs`** (`cmp` clean); `main.rs` regenerates
  exactly from `lib.rs` minus the `#[cfg(test)] mod tests;` pair plus the smoke main
  with `use wgpu_rattle::` → `use crate::` (18825 B, re-derived and compared);
  `lib.rs`, `tests.rs` excluded. Build copy == working copy
  (`/Users/xiaojun/rattle/local/proof-wgpu/src`).
* Proved ELF: **360 896 bytes**, SHA-256
  **`6cdac30d61c751dd32e131f0742af5976f37565dd022b11af08d8614ef009123`**, `ELF 64-bit
  LSB pie executable, x86-64, static-pie linked`, BuildID **`55ce830f0a9c4fa6`**, not
  stripped. `build/rattle-arm64/proof/proof_wgpu.bin` and
  `/Users/xiaojun/rattle/local/proof-wgpu/proof_wgpu.bin` identical. `prove.sh` ran it
  under qemu exit 0; the auditor independently ran `qemu-x86_64 proof_wgpu.bin` in the
  VM → **PROOF_QEMU_EXIT=0** (`sha256` `6cdac30d…`). Differs from the phase-1 ELF
  (`295 592 B / d6ce51c7…`) and all earlier proofs.
* `build/rattle-arm64/proof/SHA256SUMS` (regenerated 01:31 after the archive move):
  **90 entries** covering all **90** non-manifest files among the 94 files under
  `proof/` (top 7 = README, proof-summary, ELF, 4 logs; `src/` 20;
  `final-batch-first/` 25; `batch-2-first/` 22; `final-batch/` 5; `batch-2/` 4;
  `lead-manual/` 4; `phase-1/` 3). 94 = 90 + four `SHA256SUMS` files (top-level and
  three archives' own; they exclude themselves). `shasum -a 256 -c` → **90/90 OK**,
  RC 0. (Before the 01:31 archive move the same files gave a verified 85-entry
  manifest.) `proof/README.txt` was refreshed at 01:31 and calls the next-batch run
  CURRENT; the archives are labelled historical (F1 resolved).
* Guest cache (`~/.cache/rattleup/proof_wgpu-aaa8a771a68147d1/`):
  `proof_wgpu.rtb` **1 327 825 B** sha `c4e41d3037b63b7ff1309f2fcb6cae397c58a60e825ca62fab491c09344e02a0`
  (01:24), `proof_wgpu.rtg` **690 194 B** sha
  `b2be1569bd605ece830ef9c11340e994186112242cc4107376ef87665254c091` (01:24),
  `proof_wgpu.theorem` **91 142 902 B** sha
  `ed80abea7a486110475459933da87ac31d0b3c8c0d5efa1efc3df36abaa3d3c9` (01:27; phase-1
  theorem 74 360 270 B; batch-2 51 121 124 B), verdict ELF 360 896 B (01:28).
* Theorem names (grep count): `validate_bind_group` 435×,
  `format_features_for` 223×, `describe_format_features` 214×,
  `guaranteed_format_features` 208×, `validate_render_pass` 114×,
  `validate_bind_group_entry` 108×, `sample_type` 108×, `texture_sample_type` 102×,
  `texture_use_parameters` 17×; `validate_{buffer,sampler,acceleration_structure,external_texture}_element`
  4× each; `convert_stencil_value` 4×; `check_multiview` 4×; `check_texture_usage` 2×;
  `add_view`, `check_attachment_format`, `check_transient_depth_stencil_ops`,
  `check_transient_attachment_ops`, `resolve_depth_channel`, `resolve_stencil_channel`,
  `find_layout_entry`, `sorted_entry_infos_by_binding`, `sorted_layout_indices`,
  `sort_dynamic_binding_info`, `check_array_binding`, `validate_texture_element`,
  `check_texture_binding_view_dimension`, `map_buffer_binding_error` 1× each.

### 9.3 Proved-ELF reachability — new modules now in the ELF

`strings -n 8 proof_wgpu.bin | grep '^proof_wgpu::' | sort -u` → **100 symbols** (73
in the phase-1 fully-extended proof). New-module symbols (13 + 2 + 10):

* `bind_group_resource`: `validate_bind_group`, `validate_bind_group_entry`,
  `texture_use_parameters`, `texture_sample_type`, `validate_buffer_element`,
  `validate_sampler_element`, `find_layout_entry`,
  `sorted_entry_infos_by_binding`, `sorted_layout_indices`,
  `sort_dynamic_binding_info`, `TextureBindingUse::impl-Clone::{clone, clone_in_bulk}`,
  `BindGroupResourceValidation::impl-Drop::drop`.
* `pass`: `validate_render_pass`, `add_view`, `check_attachment_format`,
  `check_multiview`, `check_transient_depth_stencil_ops`, `convert_stencil_value`,
  `resolve_depth_channel`, `resolve_stencil_channel`,
  `PassValidationContext::{describe_format_features, format_features_for}`.
* `format_features`: `TextureFormat::guaranteed_format_features`, `sample_type`.

Helpers **inlined** into those callers (no separate symbol): `check_array_binding`,
`validate_texture_element`, `validate_acceleration_structure_element`,
`validate_external_texture_element`, `map_buffer_binding_error`,
`check_texture_usage`, `check_texture_binding_view_dimension`.
The smoke's valid calls (`guaranteed_format_features`, `sample_type`,
`validate_bind_group`, `validate_render_pass`) are the reachable roots; the qemu
exit-0 run therefore executes those valid paths. As before, only **valid** inputs are
executed by the witness; invalid paths are covered by the theorem.

### 9.4 Meaning, provenance, archives

* **Does:** Rattle `--proved` (bodies + theorem + verdict) exited 0 on a single-crate
  snapshot whose 19 module files are byte-identical to the reviewed next-batch `src/`
  plus the extended smoke main; the regenerated theorem names the new functions; the
  proved ELF contains the new module entries (100 symbols) and differs from earlier
  proofs; qemu exit 0 executes the valid paths. This is Rattle's **Rust-dialect
  memory-safety verdict** for that crate.
* **Does not:** AnTT functional contracts (`specs/`/`proofs/` empty), functional
  correctness, termination or panic-freedom; `src/tests.rs` and the 968 Cargo tests are
  outside the proof crate; stage 1 remains unproved (compile only); full Rattle ran as
  x86-64 under qemu, not native arm64.
* Provenance re-checked by `prove.sh` each run: full-rattle release `rattle-3237c1496`
  / upstream `3237c1496bb7566637d2bacf51c67d8c984d4e56`, `rattle.real` sha256
  `f33002fbf311d44a…` = `BUILD-INFO.compiler_sha256`; rattleup commit `9e70ea86…`.
  Checksum-only provenance, no signature; download/extract not re-run.
* Archives after the 01:31 move: `final-batch-first/` (1187e90b…), `batch-2/`
  (0b230298…), `batch-2-first/` (77043f08…), `phase-1/`, `lead-manual/` intact.
  The previous top-level phase-1 fully-extended run is now `final-batch/`, but it is
  **partial**: only README/SHA256SUMS/summary/console/err; the 295 592 B ELF, 17-file
  src and run logs were overwritten at 01:28 and are not preserved (F12).
  `proof/README.txt` (01:31) labels the archives historical and the next-batch run
  CURRENT. Previous proofs' binary values are in `docs/phase1-final-review.md`.


---

## 10. Reproduce

```sh
cd /Users/xiaojun/wgpu
export PATH="$HOME/.cargo/bin:$PATH"

# full suite: 962 owner tests (+ 6 audit = 968), 0 failed, 2 ignored doc-tests, 0 warnings
cargo test --locked
cargo test --locked --test phase2_audit    # 6 auditor probes
cargo test --locked --test pass_tests      # 166
cargo test --locked --test bind_group_resource_tests   # 155
cargo test --locked --test format_features_tests       # 22

# source/smoke fingerprints
source scripts/rattle-arm64/lib.sh
rattle_tree_hash src                               # 1fdd16bd...
rattle_tree_hash tools/rattle-smoke/src            # b4667d04...
shasum -a 256 src/pass.rs src/bind_group_resource.rs src/format_features.rs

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

# demo static checks (JavaScriptCore)
JSC=/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc
$JSC -e 'try { new Function(readFile("docs/scene.js")); print("SCENE_SYNTAX_OK"); } catch (e) { print("ERR " + e); }'
```

---

## 11. Unverified / residual risk

* Pass same-texture overlap omitted (F2): aliasing attachments accepted (documented).
* Compute pass and timestamp/occlusion-query validation omitted (F3).
* Documented totalizations/port additions: bytes-per-sample `UnsupportedTargetFormat`
  (F4), multiview mask `Some(0)` / ≥32 layers (F5), defensive `InvalidTextureViewAspect`,
  `Some(0)` array counts, format preconditions (F6/F8).
* Context booleans for missing feature/instance flags (`strict_webgpu_compliance`
  default false, `selective_multiview`, `float32_filterable`) and single-format
  `format_features` for the bind-group FILTERABLE override (F6/F7).
* Render Lab not executed here (no browser); static checks + screenshot only (F9).
* Docs refreshed 01:24–01:35 and verified (README, zh-CN, index, demo, screenshot,
  verification-plan, roadmap, proof README, local-rattle); only `src/lib.rs`'s
  crate-doc module list remains stale (F1). `prove.sh`'s 2 GiB hazard is resolved: it
  now creates a 4 CPU / 6 GiB VM and has a `--preflight` memory guard (exit 2 with
  resize instructions), verified by the auditor (F11). The previous phase-1
  fully-extended ELF/src were overwritten by the new run and not preserved (F12).
* Rattle verdict remains memory safety of the Rust-dialect proof bundle only (19
  modules + smoke main), not functional contracts, termination or panic-freedom; tests
  excluded; stage 1 unproved; full Rattle runs under qemu x86-64.
