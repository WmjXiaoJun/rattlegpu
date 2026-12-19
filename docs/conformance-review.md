# Independent conformance and Rattle-compatibility review

> **Later addendum (2026-12-19, after this phase-0 audit):** the statements
> below that “no Rattle run/verdict was obtained” describe the phase-0 review
> snapshot only. A native arm64 workflow has since compiled the crate and a
> full Rattle `--proved` run produced a verdict for the Rust-dialect proof
> bundle; see [`local-rattle-arm64.md`](local-rattle-arm64.md). Phase-1 modules
> (limits operations, `validate_texture_copy_range`, sampler validation) were
> added later and independently audited in
> [`phase1-review.md`](phase1-review.md). This report remains the phase-0
> conformance record.

Reviewer: `auditor` (independent of the port authors).
Repository: `/Users/xiaojun/wgpu`.
Upstream pin: wgpu commit `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`, excerpts in
`/tmp/wgpu-src`; Rattle documentation in `/tmp/rattle-src` and the port's
`docs/rattle-port-guide.md`; role task `task-6`.

**Snapshot reviewed.** The source was audited twice: first at the 21:57–22:00
state, then re-read after the lead's fixes and the 22:04–22:07 updates
(`ACCELERATION_STRUCTURES_ANY`, `is_multiple_of(0)`, `InvalidBlockDimensions`,
saturating helpers). Line citations are to that frozen state. The new oracle
and `tests/validation_oracle.rs` were run against it at the end of this review.
No `src/` file was edited by this auditor; the only files written are
`tests/validation_oracle.rs` and this report.

## 1. Executive summary

* **No open critical or high-severity conformance defect was found** in the
  audited slice. Every reachable check in `validate_texture_descriptor`,
  `validate_texture_dimension_size`, `validate_buffer_descriptor`,
  `validate_buffer_binding`, the copy-layout helpers and
  `validate_texture_buffer_copy` executes in the same order as the pinned
  upstream code and returns the corresponding error category.
* **Four findings were reported during the audit; all four were fixed before
  this report was finalised**: an invented `ACCELERATION_STRUCTURES` feature
  (replaced by the upstream-named `EXPERIMENTAL_RAY_QUERY` /
  `EXPERIMENTAL_RAY_TRACING_PIPELINES` plus the `ACCELERATION_STRUCTURES_ANY`
  helper), `is_multiple_of(offset, 0)` disagreeing with
  `u64::is_multiple_of(0)`, `InvalidBlockDimensions` being mapped to the wrong
  transfer error, and a stale `upstream-semantics.md` claim that
  `validate_texture_buffer_copy` was not ported. Each fix is re-checked in
  §4 and pinned by tests in `tests/validation_oracle.rs`.
* **Remaining differences are documented adaptations, not wrong decisions**:
  the buffer acceleration-feature error carries the union of both missing bits
  where upstream would report the single last-tried feature; the
  multi-planar/saturation/totalisation choices and error-payload simplifications
  are documented in the source and the port guide; the
  `format_features`/`Limits`/`Features` context remains an explicit assumption.
* **Executable evidence**: `cargo test --test validation_oracle` runs **21 new
  tests** (independent oracle, golden vectors, deterministic sampled matrices
  and gap vectors) and passes; the full `cargo test` suite is **147 passed, 0
  failed, 0 ignored** (11 unit + 19 copy + 7 extent + 6 format + 3 limits + 21
  validation_oracle + 80 validation_tests).
* **Rattle**: no Rattle/AnTT build was or could be run here (the toolchain
  targets x86-64 Linux; this host is arm64 macOS). Static review finds no
  construct that the Rust-dialect documentation forbids and lists the standard
  library/attribute items whose acceptance is inferred rather than executed.
  This port must not be described as Rattle-verified until that build runs.

## 2. Method

* Read all of `src/*.rs` and `src/tests.rs`, all `tests/*.rs`, `tests/common/mod.rs`,
  `docs/porting-roadmap.md`, `docs/verification-plan.md`,
  `docs/upstream-semantics.md`, `docs/upstream-test-vectors.md`,
  `docs/rattle-port-guide.md`, `README.md`, `ARCHITECTURE.md`, `BUILD.bazel`.
* Compared each port check against the pinned upstream function operation by
  operation (order, strictness, payload, default/constant). Upstream line
  abbreviations used below:

| Abbrev | File in `/tmp/wgpu-src` |
|---|---|
| T-origin | `wgpu-types__src__origin_extent.rs` |
| T-texture | `wgpu-types__src__texture.rs` |
| T-format | `wgpu-types__src__texture__format.rs` |
| T-buffer | `wgpu-types__src__buffer.rs` |
| T-transfers | `wgpu-types__src__transfers.rs` |
| C-conv | `wgpu-core__src__conv.rs` |
| C-device | `wgpu-core__src__device__resource.rs` |
| C-resource | `wgpu-core__src__resource.rs` |
| C-binding | `wgpu-core__src__binding_model.rs` |
| C-transfer | `wgpu-core__src__command__transfer.rs` |
| H | `wgpu-hal__src__lib.rs` |

* Wrote `tests/validation_oracle.rs`: a self-contained oracle whose format
  metadata (20 representative formats), bit masks (literal values copied from
  the upstream bitflag definitions), max-mip arithmetic (`bit_width`, not
  `leading_zeros`) and rule predicates do not call the port's metadata or any
  upstream crate. Each golden case asserts that the **oracle** equals the
  hand-written expectation and then that the **port** equals it; matrices
  compare port and oracle over deterministic sampled descriptors.
* Cross-checked every gap vector in `docs/upstream-test-vectors.md` against the
  suites, added the ones relevant to the ported API to
  `tests/validation_oracle.rs`, and recorded the remainder in §5.
* Executed `cargo test` (Cargo is the only executable check on this host).

### What the independent oracle does and does not add

It adds a second implementation that shares no code with `src/` and no
`wgpu-types`/`wgpu-core` dependency, so a transcription error shared by the
port and a differential test cannot hide (the differential `format_oracle` /
`copy_oracle` compare against crates.io `wgpu-types` 31.0.1, not the pinned
trunk). Its limits are stated in §7: the hand metadata table is representative,
the matrices are sampled, and it does not replace Rattle/AnTT proofs.

## 3. Rule-by-rule matrix

Status legend: **PASS** = port matches the pinned rule and the behaviour is
covered by the new oracle and/or an existing test; **PASS\*** = matches with a
documented, deliberate adaptation or out-of-domain deviation; **RISK** = relies
on an assumption not executable here; **GAP** = not ported (documented scope).

### 3.1 Texture descriptor validation (`validate_texture_descriptor`)

Upstream: `C-device:1854-2173`. Port: `src/texture.rs:324-650`; stage comments
at `src/texture.rs:329, 334, 338, 354, 370, 417, 427, 461, 487, 515, 562, 573,
597`. Oracle tests: `texture_golden_*` (6 test functions, 131 golden cases),
`texture_matrix_matches_independent_oracle` (20,000 sampled descriptors, random
feature/downlevel/allowed-usage/flag/limits contexts), plus
`tests/validation_tests.rs` ordering tests.

| # | Upstream rule (line) | Port (line) | Evidence | Status |
|---|---|---|---|---|
| 1 | `usage` non-empty and no unknown bits (1863-1867) | `texture.rs:329-332` | golden "empty usage beats a zero extent", "unknown usage bit beats a zero extent"; matrix | PASS |
| 2 | `check_texture_dimension_size` (1869-1874) | `texture.rs:334-336`; `253-307` | `dimension_golden_vectors_match_upstream_order`, `dimension_matrix_matches_oracle` (1,386 cases), all texture goldens | PASS |
| 3 | depth/stencil only D2 (1876-1884) | `texture.rs:338-345` | goldens Depth24Plus/Depth24PlusStencil8 D1, D3, Stencil8 D3; ordering vs dimension limit | PASS |
| 3b | `TRANSIENT_ATTACHMENT` only D2 (1885-1895) | `texture.rs:346-351` | goldens transient D1/D3; depth error before transient error | PASS |
| 4 | compressed only D2/D3 (1897-1907) | `texture.rs:354-361` | goldens Bc1/Etc2/Astc D1; compressed error before 1D render-usage error | PASS |
| 4b | `RENDER_ATTACHMENT` only D2/D3 (1909-1914) | `texture.rs:362-367` | golden RENDER_ATTACHMENT D1, D3 accepted | PASS |
| 5 | compressed width then height block multiple (1916-1935) | `texture.rs:370-393` | goldens Bc1 6x4, 4x6, 6x6, ASTC 4x4 with 5x4 block; matrix | PASS |
| 5b | 3D BC requires `TEXTURE_COMPRESSION_BC_SLICED_3D`; ASTC requires `..._ASTC_SLICED_3D`; other compressed 3D invalid (1937-1953) | `texture.rs:395-414` | goldens D3 BC without/with base BC, with only sliced feature; D3 ETC2; D3 ASTC/ASTC HDR; block-multiple before feature | PASS |
| 6 | mips `0` or `> min(max_mips(dim), MAX_MIP_LEVELS=16)` (1956-1963) | `texture.rs:417-425`; H:322 | goldens 0, 4 on 4x4, 1x1, D3 4x4x4, 1D, 8192², 65536 with custom limit (16 vs 17) | PASS |
| 7 | `size_multiple_requirement`; multi-planar shift by `mips-1` (1965-1996) | `texture.rs:427-459` | goldens NV12/P010 mips=2 width/height multiples; matrix | PASS |
| 8a | transient usage exactly `TRANSIENT_ATTACHMENT \| RENDER_ATTACHMENT` (1997-2006) | `texture.rs:461-468` | goldens extra COPY_DST; transient vs allowed-usage order | PASS |
| 8b | transient mips=1, layers=1 (2008-2018) | `texture.rs:470-480` | goldens order mip → layer → view formats | PASS |
| 8c | transient view formats empty (2020-2023) | `texture.rs:482-484` | goldens self/bad view format; precedes sRGB compatibility | PASS |
| 9a | format required features, via `describe_format_features` (2025-2027) | `texture.rs:487-495` | goldens BC, BC7, ETC2, ASTC/Unorm/HDR, NV12, P010, R16Unorm, R64Uint, Depth32FloatStencil8 | PASS\* — port checks the `required_features` half; the format-feature table comes from `ctx.format_features` (see §6, F-5) |
| 9b | per-plane aspect format required features (2029-2036) | `texture.rs:497-513` | P010 plane-0/plane-1 16-bit-norm goldens; base P010 before plane; NV12 planes require nothing | PASS |
| 10a | `sample_count>1` ⇒ mips=1 (2044-2049) | `texture.rs:516-522` | golden sample 4 + mips 2 → `InvalidMipLevelCount{2,1}` | PASS |
| 10b | `sample_count>1` + layers>1 needs `MULTISAMPLE_ARRAY` (2051-2058) | `texture.rs:524-532` | goldens layers 2 without/with feature | PASS |
| 10c | multisampled storage binding forbidden (2060-2063) | `texture.rs:534-536` | golden RENDER_ATTACHMENT\|STORAGE_BINDING | PASS |
| 10d | multisampled needs `RENDER_ATTACHMENT` (2065-2068) | `texture.rs:538-540` | golden sample 4 + COPY_DST | PASS |
| 10e | no MSAA flag at all ⇒ `InvalidMultisampledFormat` (2070-2076) | `texture.rs:542-548` | golden flags=0 | PASS |
| 10f | `sample_count_supported` ⇒ `InvalidSampleCount` (2078-2091) | `texture.rs:550-559`; `flags.rs:156-165` | goldens 4/X2, 32/X4; 2/X2, 8/X8, 16/X16 accepted; matrix | PASS |
| 11 | `usage - format_features.allowed_usages` non-empty (2097-2110) | `texture.rs:562-571` | goldens bit difference, after MSAA and required features | PASS |
| 12a | each view format's required features first (2113-2116) | `texture.rs:573-582` | goldens R16Unorm, R64Uint; duplicate BC views | PASS |
| 12b | self format skipped; else same sRGB class or `InvalidViewFormat(format, texture_format)` (2117-2122) | `texture.rs:583-588` | goldens self, sibling, unrelated, sRGB base, non-square classes, duplicates | PASS |
| 12c | any non-self view format ⇒ `VIEW_FORMATS` downlevel (2124-2126) | `texture.rs:591-595` | goldens sibling with/without flag; check after whole loop | PASS |
| 13 | when `ARBITRARY_BINDING_VIEW_DIMENSIONS` absent: D2 needs 1 layer, Cube 6, CubeArray needs `CUBE_ARRAY_TEXTURES` then multiple of 6 (2129-2172) | `texture.rs:597-647` | goldens D2 2-layer, Cube 5/6/7/non-square, CubeArray 7/12, flag first, arbitrary-skip (3/6/12 layers), D3 raw-depth quirk, allowed-usage before it | PASS |
| — | `default_view_dimension`, `mip_level_size`, `theoretical_memory_footprint` (T-texture:715-826) | `texture.rs:83-121` | existing `tests/validation_tests.rs` descriptor helper tests; `src/tests.rs:315-324` | PASS |

### 3.2 Dimension/sample sub-check (`check_texture_dimension_size`)

Upstream `C-conv:216-266`; port `src/texture.rs:253-311`. Oracle:
`dimension_golden_vectors_match_upstream_order` and
`dimension_matrix_matches_oracle` (3 dims × 21 extents × 22 sample counts).

| Rule | Upstream | Port | Status |
|---|---|---|---|
| limit tuple per dimension: D1 `(max_1d,1,1)`, D2 `(max_2d,max_2d,max_array_layers)`, D3 `(max_3d,max_3d,max_3d)`; sample limits 1/32/1 | 224-237 | `259-276` | PASS |
| iterate X, Y, Z in order; zero before limit; first failure wins | 239-250 | `278-300` | PASS (goldens for zero X/Y/Z, zero-before-other-limit, all three limit axes) |
| sample count checked last: `0`, `> limit`, not power of two | 251-253 | `302-304` | PASS (goldens 0, 3, 5, 33, 1D/3D 2; 32 accepted at this stage) |
| `is_power_of_two` for `u32` | 253 | `309-311` | PASS |

### 3.3 Buffer descriptor (`validate_buffer_descriptor`)

Upstream `C-device:1262-1330` (plus `padded_size` 1355-1368). Port
`src/buffer.rs:77-155, 163-177`. Oracle: `buffer_golden_*` (2 functions, 67
cases), `buffer_matrix_matches_independent_oracle` (12,000 sampled),
`padded_buffer_size_matches_upstream_formula`, `zero_alignment_limit_...`.

| # | Upstream rule (line) | Port (line) | Evidence | Status |
|---|---|---|---|---|
| 1 | `size > limits.max_buffer_size` (1268-1273) | `buffer.rs:82-88` | goldens `max` accepted, `max+1`, `u64::MAX`, before invalid usage/mapped alignment | PASS |
| 2 | `BLAS_INPUT`/`TLAS_INPUT` ⇒ `require_acceleration_structures()` (1275-1281) | `buffer.rs:90-106`; `flags.rs:274-284` | goldens neither / RAY_QUERY only / RAY_TRACING only / both / unrelated feature; ordering before INDEX, mapping mismatch, unknown bits, mapped alignment | PASS\* — upstream helper not in the pinned excerpt; implemented as `EXPERIMENTAL_RAY_QUERY \|\| EXPERIMENTAL_RAY_TRACING_PIPELINES` (see §4 F-1); error payload is the union of both missing bits (F-6) |
| 3 | INDEX **and** any of VERTEX/UNIFORM/INDIRECT/STORAGE ⇒ `UNRESTRICTED_INDEX_BUFFER` (1282-1291) | `buffer.rs:106-120` | goldens each combination, `INDEX\|COPY_DST` accepted, flag present accepted, precedes unknown usage and mapping mismatch | PASS |
| 4 | usage empty or unknown bits (1293-1295) | `buffer.rs:122-125` | goldens empty, unknown-only, known+unknown | PASS |
| 5 | without `MAPPABLE_PRIMARY_BUFFERS`: MAP_WRITE only with COPY_SRC, MAP_READ only with COPY_DST (1297-1311) | `buffer.rs:127-139` | goldens every valid/invalid combination; feature-enabled cases; oracle matrix | PASS |
| 6 | `INDIRECT` ⇒ `INDIRECT_EXECUTION` (1313-1318) | `buffer.rs:141-147` | goldens absent/present; after mapping mismatch, before mapped alignment | PASS |
| 7 | `mapped_at_creation` ⇒ size multiple of 4 (1324-1327) | `buffer.rs:149-152` | goldens sizes 0-8, MAP_READ / MAP_WRITE variants, mapped=false unaligned accepted | PASS |
| — | `padded_size`: 0→4; VERTEX/INDEX aligned+4; else align 4 (1355-1368) | `buffer.rs:163-177` | `padded_buffer_size_matches_upstream_formula` (119 cases + literals) | PASS\* — `saturating_add` at the top of `u64` (out of domain; F-7) |
| — | internal usage mapping, zero-initialisation, indirect-validation bind groups, HAL allocation (1310-1526) | omitted | documented in `buffer.rs` module docs | GAP (documented out of scope) |

### 3.4 Buffer binding (`validate_buffer_binding`)

Upstream `C-device:3411-3530` (offset 3456-3464, usage 3473, zero size 3475-3482,
`Buffer::binding` 3483-3485, storage alignment 3487-3492, range 3494-3503,
min size 3516-3530), `C-resource:714-755` (`resolve_binding_size`),
`C-binding:1739-1754` (`buffer_binding_type_alignment`). Port
`src/binding.rs:114-268`. Oracle: 3 golden functions (60 cases inclusive),
`binding_matrix_matches_independent_oracle` (25,000 sampled, 3 binding types,
default and custom limits), `zero_alignment_limit_matches_upstream_is_multiple_of`.

| # | Upstream rule (line) | Port (line) | Evidence | Status |
|---|---|---|---|---|
| 1 | offset alignment (`min_{uniform,storage}_buffer_offset_alignment`) **before** usage, with limit-name string (3456-3464) | `binding.rs:114-128, 167-175` | goldens default/custom alignments, precedence over usage and zero-size, custom limit names | PASS |
| 2 | required usage UNIFORM/STORAGE (3473) | `binding.rs:177-183` | goldens both kinds and missing usage; read-only/read-write same | PASS |
| 3 | explicit `Some(0)` ⇒ `BindingZeroSize` before range (3475-3482) | `binding.rs:185-188` | goldens zero-size vs range/offset, precedence with alignment and usage | PASS |
| 4a | `Some(size)`: `offset.checked_add(size)` and `end <= buffer_size`, else `BindingRangeTooLarge` (C-resource:722-729) | `binding.rs:191-211` | goldens end==size, end==size+1, add overflow, `u64::MAX`, huge aligned offsets | PASS |
| 4b | `None`: `offset > buffer_size` → `BindingOffsetTooLarge`; `offset == buffer_size` → `BindingOffsetEqualsSize`; else remainder (C-resource:730-750) | `binding.rs:212-227` | goldens 512/768/1024/1280 on 1024, zero-size buffer, `u64::MAX-255` cases | PASS |
| 5 | storage effective size multiple of `STORAGE_BINDING_SIZE_ALIGNMENT` (4) (3487-3492) | `binding.rs:229-239` | goldens 4/8 accepted, 6 rejected, None remainder 258, precedence vs min-size and vs range resolution, storage 66 vs 68 | PASS |
| 6 | effective size ≤ `max_{uniform,storage}_buffer_binding_size`; `binding` index echoed (3494-3503) | `binding.rs:241-248` | goldens at/over limits both kinds, index 7, None-size subject to limit | PASS |
| 7 | `min_binding_size`: `Some(min) > bind` → `BindingSizeTooSmall`; else `None` + late `bind==0` → `BindingZeroSize` (3516-3530) | `binding.rs:250-265` | goldens greater/equal/lower, `Some(0)` adaptation, after range limit; matrix | PASS\* — upstream `BufferSize = NonZeroU64`, so `min_binding_size: Some(0)` is a port extension treated as a present, satisfied minimum |
| — | dynamic-offset info, inverse-binding arrays, layout entry type dispatch, destroyed/device checks (3411-3435, 3532-3563, bind-group entry loop) | omitted | documented in `binding.rs` module header | GAP (documented out of scope) |

### 3.5 Copy layout and linear validation

Upstream: T-transfers:18-104, C-transfer:265-342, 354-373, 379-404, 424-472;
port `src/copy.rs:171-299, 465-534, 545-583, 628-696`. Existing differential
suite `tests/copy_oracle.rs` (19 tests); new oracle
`copy_texture_buffer_alignment_golden_vectors` and
`extent_max_mips_matches_oracle_at_u32_max`.

| Area | Upstream rule | Port (line) | Evidence | Status |
|---|---|---|---|---|
| `get_buffer_texture_copy_info` | block size → block dims → ceil block counts → dense row → `bytes_per_row` minimum → `rows_per_image` minimum → image bytes checked (mul/add) → image stride checked → total copy checked (mul/add), in that order; 16 output fields | `copy.rs:171-299` | `tests/copy_oracle.rs`: differential matrix vs `wgpu-types`, overflow/precedence cases, upstream 1D/2D/3D/compressed vectors | PASS\* — upstream `block_copy_size(..).unwrap()` and zero-block-dimension division are totalised into `UnsupportedFormatAspect` / `InvalidBlockDimensions`; fields and error categories otherwise identical |
| `validate_linear_texture_data` | copy info errors first; then copy width multiple, height multiple, `bytes_per_row` required if multi-row, `rows_per_image` required if multi-image, start overrun (`offset > buffer_size`), end overrun (`bytes > buffer_size - offset`); returns `(bytes, image_stride, is_contiguous)` with the pinned formula | `copy.rs:465-534` | `copy_oracle`: matrix, unaligned dimensions, "must be specified", bounds, contiguity, compressed/depth-stencil/planar literals; `src/tests.rs:158-313` | PASS |
| direction guards | src forbids `Depth24Plus` (any aspect) and `Depth24PlusStencil8/DepthOnly`; dst forbids `Depth24Plus`, `Depth32Float` and depth aspects of both `*Stencil8` formats | `copy.rs:545-583` | `copy_oracle::format_copy_restrictions_*`, compile-time match arms read against C-transfer:354-404 | PASS |
| `validate_texture_buffer_copy` | sample count ≠ 1; exactly one aspect; block copy size; depth-stencil offset alignment 4 vs block copy size; `bytes_per_row` alignment 256 or block copy size with `UNRESTRICTED_BYTES_PER_ROW`; both only when `aligned` | `copy.rs:628-677` | new oracle `copy_texture_buffer_alignment_golden_vectors` (28 assertions incl. Stencil8 All, Plane2, rows_per_image ignored, aligned=false sample check, depth/stencil offset alignment, feature relaxation); `copy_oracle::validate_texture_buffer_copy_*` | PASS\* — see F-8: port evaluates `block_copy_size` eagerly for non-copyable depth-stencil aspects where upstream would return `Ok` or panic; direction guards make that state unreachable in the full pipeline; documented in `copy.rs` module docs |
| "exactly one aspect" | `hal::FormatAspects::new(format, aspect).is_one()` (H:2191-2206) | `copy.rs:683-696` | reasoned equivalent for all format classes × 6 aspects (color, stencil-only, depth-only, combined, 2-plane, plane 2, invalid aspects); oracle cases Stencil8/All, Depth16/All, combined All/DepthOnly, NV12/Plane2 | PASS |
| copy range / texture-to-texture / same-texture overlap / `Queue::write_texture` | `validate_texture_copy_range` C-transfer:491-651, `validate_copy_within_same_texture` 663-695, command ordering 1260-1734 | not ported | documented `upstream-semantics.md` §11.2, `upstream-test-vectors.md` §8 | GAP (documented, phase 1) |

### 3.6 Format metadata, extent helpers, constants and defaults

| Area | Upstream | Port | Evidence | Status |
|---|---|---|---|---|
| all 118 `TextureFormat` values (76 + 14×3 ASTC) | T-format: variant list | `format.rs:224-321, 934-1046` | `format_oracle::all_formats_*` differential vs `wgpu-types`; `src/tests.rs` count/duplicates | PASS |
| block dimensions, `size_multiple_requirement`, `is_compressed`, `is_bcn`, `is_astc`, required features, channels/aspects/planes, sRGB maps, `block_copy_size`, footprint | T-format:479-1654 | `format.rs:328-927` | `format_oracle::metadata_matches_upstream_for_every_format` (all formats, all aspects, extents); independent hand table in `validation_oracle.rs` covers the 20 formats the validation oracle uses | PASS\* — full table was verified differentially, not re-derived by hand here; footprint uses saturating multiplies out of domain (F-7) |
| `physical_size`, `max_mips`, `mip_level_size`, `array_layer_count` | T-origin:173-233; T-texture:787-792 | `extent.rs:52-108` | `extent_oracle` differential; `extent_max_mips_matches_oracle_at_u32_max` (32-bit endpoints); oracle uses `bit_width` and agrees | PASS\* — `physical_size` multiplies with `saturating_mul` out of domain (F-7) |
| `Limits::defaults()` (61 fields) and WebGPU defaults | T-limits | `limits.rs:76-140` | `limits_oracle::defaults_match_wgpu_types_field_by_field`; oracle spot-checks the 9 fields validation consults | PASS |
| usage / flag bit layout and `KNOWN` masks | T-texture:185-214; T-format:1956-1985; T-buffer:72-119 | `flags.rs` | `oracle_constants_match_pinned_upstream_bit_layout` (literal upstream values, all constants); `format_oracle` channel bits | PASS\* — `BufferUsages::BLAS_INPUT`/`TLAS_INPUT` are re-homed from upstream's second u32 lane to bits 16/17 of one u32; names and disjointness are preserved (port-local representation); `Features`/`DownlevelFlags` are semantic subsets with private positions |
| `Features::ACCELERATION_STRUCTURES_ANY` helper | `require_acceleration_structures` (not in pinned excerpt) | `flags.rs:280-284`; `buffer.rs:90-106` | oracle goldens: either ray feature accepts; neither rejects with both bits | PASS\* — semantic mapping confirmed via upstream PR #8036 and current wgpu/Firefox-vendored `device/ray_tracing.rs`; see §4 F-1 and §7 |

## 4. Findings, deviations and their disposition

| ID | Severity | Status | Finding |
|---|---|---|---|
| F-1 | Medium (semantic/API) | **Fixed** | `Features::ACCELERATION_STRUCTURES` was invented: wgpu-types 31.0.1 / pinned `features.rs` has no such feature; only `EXPERIMENTAL_RAY_QUERY` and `EXPERIMENTAL_RAY_TRACING_PIPELINES` exist. Upstream `create_buffer_inner` (`C-device:1275-1281`) calls `require_acceleration_structures()`, defined outside the pinned excerpt; wgpu PR #8036 introduced it and current wgpu (e.g. Firefox-vendored `wgpu-core/src/device/ray_tracing.rs`) implements it as `require_features(EXPERIMENTAL_RAY_QUERY).or_else(\|_\| require_features(EXPERIMENTAL_RAY_TRACING_PIPELINES))`. The source now has both upstream-named features plus `ACCELERATION_STRUCTURES_ANY` (their union) and `buffer.rs` accepts either. `tests/validation_oracle.rs` goldens pin: neither → error; only RAY_QUERY → accept; only RAY_TRACING → accept; both → accept; unrelated feature → error. Evidence: `flags.rs:274-284`, `buffer.rs:90-106`, `buffer_golden_size_acceleration_index_and_usage_order`. |
| F-2 | Low (edge predicate) | **Fixed** | `units::is_multiple_of(value, multiple)` returned `false` whenever `multiple == 0`; Rust's `u64::is_multiple_of(0)` is `value == 0`. Only reachable through `validate_buffer_binding` with a hand-made zero alignment limit (wgpu device creation requires power-of-two alignments >= 32), but it made offset 0 diverge from upstream's alignment check. `units.rs:29-35` now matches `u64::is_multiple_of`; pinned by `zero_alignment_limit_matches_upstream_is_multiple_of` (alignment 0: offset 0 accepted, offset 1 rejected, storage alignment still enforced). |
| F-3 | Low (unreachable) | **Fixed** | `copy.rs` mapped `BufferTextureCopyInfoError::InvalidBlockDimensions` to `TransferError::InvalidFormatAspect` inside `validate_linear_texture_data`, contradicting its own `TransferError::InvalidBlockDimensions`. Now mapped correctly (`copy.rs:481-482`); unreachable for the closed `TextureFormat` enum because no format has a zero block dimension. |
| F-4 | Low (documentation) | **Fixed** | `docs/upstream-semantics.md` §11.2/§11.3 previously said `validate_texture_buffer_copy` was not ported, while `copy.rs:628` implements it and `copy_oracle` covers it. The analyst rewrote those sections; §9.4 now says **Ported** and the copy-range/pipeline remainder is listed as phase-1. Re-read: consistent. |
| F-5 | Info (context boundary) | **Open, documented** | `validate_texture_descriptor` does not implement upstream `describe_format_features` selection (`C-device:5580-5601`: `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` / `WEBGPU_TEXTURE_FORMAT_SUPPORT` choose between adapter features and `guaranteed_format_features`). The port takes the resulting `TextureFormatFeatures` in `TextureValidationContext` and only performs the `required_features` half itself. `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` exists in `Features` but is never read by `src/`. A caller that supplies inconsistent `allowed_usages`/`flags` gets a correspondingly different (but internally consistent) verdict. Documented in `texture.rs` module docs and `verification-plan.md` §"Context assumptions"; no oracle can validate an adapter table that is not modelled. |
| F-6 | Low (error payload) | **Open, documented in code** | When neither ray feature is enabled, upstream's `require_acceleration_structures` returns the single missing feature from its last `require_features` attempt (`EXPERIMENTAL_RAY_TRACING_PIPELINES`); the port returns `MissingFeatures(Features(RAY_QUERY \| RAY_TRACING_PIPELINES))` (both missing bits). Error category and ordering are unchanged; only the payload set differs. The code comment at `buffer.rs:95-98` says so, and `upstream-test-vectors.md:319` expects `ACCELERATION_STRUCTURES_ANY`. The oracle encodes the port's documented union adaptation. Suggest a one-line sentence in `upstream-semantics.md` §7.1/§2.2 if exact upstream payload parity is ever claimed. |
| F-7 | Info (out-of-domain totalisation) | **Open, documented** | `physical_size` (`extent.rs:65-66`), `theoretical_memory_footprint` (`format.rs:927-930`, `texture.rs:117`), `align_to` (`units.rs:44`) and `padded_buffer_size` (`buffer.rs:175`) use `saturating_*`, where upstream's debug build panics and release build wraps on extreme out-of-domain inputs. For every input admissible under `Limits::defaults()` (and under any limits that fit the validation domain) the values are identical. Documented in `docs/rattle-port-guide.md` §3.3/§9 and pinned by `src/tests.rs::extreme_helper_arithmetic_saturates_instead_of_panicking`. The oracle deliberately tests only in-domain values. |
| F-8 | Low (direct-call totalisation) | **Open, documented** | `validate_texture_buffer_copy` computes `format.block_copy_size(Some(aspect))` eagerly (`copy.rs:644-649`). Upstream (`C-transfer:442-446`) only calls `block_copy_size` for non-depth-stencil offset alignment or when `bytes_per_row` is `Some`; for a non-copyable depth-stencil aspect (e.g. `Depth24Plus/All`, `Depth24PlusStencil8/DepthOnly`) with `bytes_per_row: None` and an aligned offset it can return `Ok`, and panics if it does call `block_copy_size`. The port returns `InvalidFormatAspect`. In the real pipeline the direction guards reject those format/aspect pairs first, so the state is unreachable; documented in `copy.rs` module docs ("callers must run the direction-specific format check"). Oracle pins the port behaviour for `Depth24PlusStencil8/DepthOnly`. |
| F-9 | Info (API shape) | **Open, documented** | Error enums are validation-relevant subsets with portable payloads: `InvalidFormatUsages` drops upstream's downlevel boolean; `InvalidSampleCount` drops the guaranteed/adapter sample lists; `MissingFeatures`/`MissingDownlevelFlags` carry `Features`/`DownlevelFlags` sets instead of a one-feature newtype; `BindingError` range errors are folded into `CreateBindGroupError`; resource identifiers are replaced by sizes/offsets; `CopySide` is `Src`/`Dst` with `Source`/`Destination` aliases. Documented in the respective module headers; checked variant-by-variant against C-resource:2598-2730 and C-binding:167-295. |
| F-10 | Info (scope) | **Open, documented** | Not ported: `validate_texture_copy_range`, texture-to-texture copy rules, same-texture overlap, `create_view`/`CreateTextureViewError`, full bind-group entry/array/dynamic-offset validation, `Queue::write_texture`, `guaranteed_format_features`, adapter `Limits` clamping/comparison. Recorded in `upstream-semantics.md` §11.2 and `upstream-test-vectors.md` §8; matches the roadmap's phase-0 boundary. |

**No new critical/high bug was found after the fixes.** The only residual
behavioural difference that can change an `Ok`/`Err` decision (F-8) is
unreachable when the documented direction guards are run, and the only
reachable payload difference (F-6) leaves the variant/order intact.

### Defects reported during the audit (for the record)

Interim message to the lead listed F-1, F-2, F-3 and F-4. The lead fixed F-1,
F-2, F-3 and assigned F-4; all are re-verified here by reading the current
source and by the new tests passing.

## 5. Cross-check of `docs/upstream-test-vectors.md` gap vectors

Every gap vector relevant to the ported API was checked against the existing
suites and the new oracle. The oracle now pins all of them (and additionally
those that were already present, so the gap list cannot silently regress):

| Gap vector | Where pinned now |
|---|---|
| duplicate `view_formats`: self duplicates, self/sibling/self, duplicate non-self without `VIEW_FORMATS`, sRGB base with duplicate Unorm views, duplicate incompatible, duplicate with missing feature, valid first + late missing feature | `texture_golden_allowed_usages_view_formats_and_binding_view_dimension` (8 new cases) |
| NV12/P010 in D3 pass descriptor validation; NV12 D1 fails the height multiple | `texture_golden_multi_planar_and_format_features` (D3 accept cases, D1 2×1 reject case) |
| Cube binding view dimension on a non-square texture is descriptor-valid | `texture_golden_allowed_usages_view_formats_and_binding_view_dimension` ("Cube ... non-square") |
| `ARBITRARY_BINDING_VIEW_DIMENSIONS` skips the whole block: CubeArray 3 layers, 6 layers without `CUBE_ARRAY_TEXTURES`, 12 layers | same test (three cases) |
| `validate_texture_buffer_copy`: `rows_per_image` ignored; `aligned=false` still checks sample count; Stencil8 All ok / offset 2 error; Depth16Unorm All ok; NV12 Plane2 `CopyAspectNotOne` | `copy_texture_buffer_alignment_golden_vectors` |
| BLAS feature check (step 2) precedes INDEX downlevel (step 3); with one ray feature the downlevel error surfaces; with both + flag accepted | `buffer_golden_size_acceleration_index_and_usage_order` |
| `mapped_at_creation` with `MAP_WRITE\|COPY_SRC` at size 5 → `UnalignedSize`; size 8 ok; `MAP_READ\|COPY_DST` at 4 → Ok; `MAP_READ` only at 4 → Ok; unaligned `MAP_READ\|COPY_DST` → `UnalignedSize` | `buffer_golden_mapping_indirect_and_alignment` |
| offset `u64::MAX-255` with `None` size → `BindingOffsetTooLarge`; offset == buffer size at huge values → `BindingOffsetEqualsSize`; `Some(u64::MAX)` at offset 0 → `BindingRangeTooLarge` | `binding_golden_alignment_usage_and_zero_size_order` |
| `u32::MAX` extent endpoints for `max_mips` (D2/D3 = 32, D2 depth ignored, D1 = 1) | `extent_max_mips_matches_oracle_at_u32_max` |

**Remaining, intentionally uncovered:** `upstream-test-vectors.md` §8 lists
`validate_texture_copy_range` / full copy-pipeline ordering vectors (texture
overrun vs origin alignment, partial transfers, D1/D2/D3 layer mapping,
texture-to-texture compatibility and overlap). Those functions are not part of
the ported API (`upstream-semantics.md` §11.2); they are the phase-1 gap and
are not claimed by any port test.

## 6. Rattle compatibility audit (static; no Rattle run)

Sources: `/tmp/rattle-src/dialect-README.md`, `rattle__docs__GUIDE.md`,
`rattle__docs__REFERENCE.md`, `rules.bzl`, `tests-runner-README.md`, and the
port's `docs/rattle-port-guide.md` (reviewed against the dialect docs; its
"current clean signals" match the grep results below).

### 6.1 Hard constraints — all clear by inspection

| Constraint (dialect / Rattle) | Evidence in `src/` | Status |
|---|---|---|
| `.rs` = Rust dialect; no contract syntax (`requires`, `ensures`, `ghost`, `#[total]`, `#[never_panics]`, `#![dialect]`) | grep of all `src/*.rs`: only `#[derive(...)]`, `#[allow(non_upper_case_globals)]`, `#[must_use]`, `#[cfg(test)]`, `#[test]`, `#![forbid(unsafe_code)]`, `#![allow(dead_code)]` | PASS |
| no `unsafe`, raw-pointer arithmetic, FFI/`extern`, `#[link]`, `static mut`, `union`, `repr(packed/C)`, `asm!`, `core::arch`, `GlobalAlloc`, `include_bytes!` | no `unsafe` outside the erased `forbid(unsafe_code)` lint and comments; no `extern`, `static mut`, `union`, `repr`, `asm!`, `include_*` | PASS |
| no procedural macros, build scripts, crates.io deps in the Rattle crate | all bitflags hand-written (`flags.rs`, `TextureChannel`); `src` imports only `crate::…`; `Cargo.toml` dev-dependency `wgpu-types` is not used by `src/`; `tests/*.rs` are outside the Bazel crate (`BUILD.bazel`) | PASS |
| no `str`, `[T]`, `dyn Trait` as types; `?Sized`; `Box<dyn Error>` | none; only `&'static str` labels and `&[T]` parameters | PASS |
| no hand-written `PartialEq`/`Ord`/`Hash` (would need AnTT laws) | every comparison/hash is a `#[derive]`; only `Default`, `From<BufferTextureCopyInfoError>`, `Clone`, `Copy`, `Debug` are hand-implemented | PASS |
| no `HashMap`/`HashSet`/sorting assumptions | none | PASS |
| no `format!`/`Display`/`to_string`, no `unwrap`/`expect`/`panic!` in non-test source | grep finds them only inside doc comments describing upstream's panic; errors are explicit `Err` variants | PASS |
| no `unwrap`/`expect`/`panic!` in `src/tests.rs` either | only `assert!`/`assert_eq!` (a test may panic; Rattle runs each test in its own process) | PASS |
| `#[cfg(test)] mod tests;` must resolve; `src/tests.rs` must be dialect-compatible | `lib.rs:49-50`; `src/tests.rs` imports only `crate::…`, uses `#[test]`, `assert!`/`assert_eq!`, `Vec`/loops, derives | PASS (static); 11 tests = 11 Cargo unit tests |
| edition 2024 defaults (array `into_iter` yields values) | `for x in [..]` loops in `flags.rs:169`, `format.rs:937-1043`; `Cargo.toml` edition 2024; `.rs` defaults to 2024 | PASS |
| `allow`/`deny`/`forbid` erased, not errors | `lib.rs:36-37`, `copy.rs:314` | PASS |
| `#[must_use]` accepted (no-op) | only `limits.rs:75`; port guide cites `resolve/src/attributes.rt` "Nothing reads `must_use` yet" | PASS (per guide; unexecuted) |

### 6.2 Constructs that are legal but whose Rattle acceptance is inferred, not executed

| Item | Where | Assessment |
|---|---|---|
| `u32::leading_zeros` | `extent.rs:81, 85` | Rattle's core documents `leading_zeros` (port guide cites `library/core/src/num/bits.rt`); used by `max_mips`; **RISK LOW** — not executed here |
| `u64::from(u32)` widening `From` | `copy.rs:177-179, 195-196, 211, 224, 656, 668` | standard `From<u32> for u64`; **RISK LOW** |
| `checked_add/mul/sub` on `u64` | `copy.rs:237-268`, `binding.rs:192` | central to overflow→`Err` paths; **RISK LOW** (would fail loudly in a Rattle build) |
| `saturating_add/mul/sub` on `u32`/`u64` | `extent.rs:65-66`, `format.rs:927-930`, `texture.rs:117`, `units.rs:44`, `buffer.rs:175`, `copy.rs:433` | added for out-of-domain totality; **RISK LOW**; would need a fallback if Rattle lacked them, but they are ordinary primitive methods |
| `Option::is_some/is_none`, `Result::map_err` | `format.rs:373`, `copy.rs:503, 507`, `texture.rs:336` | common combinators; **RISK LOW** |
| `Vec::new`, `push`, `len`, indexing, array `for`, `while`, `matches!` | `format.rs:934-1046`, `copy.rs:503/507`, `binding.rs:230`, etc. | `Vec` and `matches!` explicitly supported (tests-runner README uses `matches!`); **RISK LOW** |
| `#[derive(Default)]` on tuple structs, `Hash` on enums, `Default` manual impls | `copy.rs:54`, `format.rs:223`, `extent.rs:37`, `limits.rs:143` | built-in derives; **RISK LOW** |
| `pub const Source`/`Destination` non-upper-case associated consts + `#[allow(non_upper_case_globals)]` | `copy.rs:314-320` | lints are erased; names are associated consts, not root constants named like a variant; **RISK LOW** |
| `const` arithmetic in constants | `flags.rs:16-32, 102-126, 184-209, 258-283`, `format.rs:116-157`, `units.rs:12-21`, `copy.rs:317-319` | all one-expression `u32` shifts/unions or enum values; no `usize`/`isize` shifts, no `const fn` calls, no statics; the guide's const notes are satisfied; **PASS by reasoning** |
| `64 << 10u64`, `128 << 20u64`, `256 << 20u64` | `limits.rs:99-102` (ordinary function body) | runtime dialect arithmetic, shift amount < 64; **PASS** |
| `i + 1` / `i < 3` / `i < view_formats.len()` on `usize` | `texture.rs:285-299, 576-589`; `src/tests.rs:117-124` | `usize` only as loop/index type; no 64-bit assumption; indexing is checked by the dialect; **PASS** |
| `#[allow(non_upper_case_globals)]`, `#[must_use]`, `#![forbid]`, `#![allow]` | see 6.1 | erased / unread; **PASS** (per dialect README) |

### 6.3 Tests under Rattle

* `src/tests.rs` is the in-crate oracle-free test target; `tests/*.rs` (including
  the new `tests/validation_oracle.rs`) are Cargo-only and are not listed in
  `BUILD.bazel`. The new oracle deliberately has **no** `wgpu-types`/`wgpu-core`
  dependency, but it is not part of the Rattle crate and no Rattle claim is made
  for it.
* `src/tests.rs` uses only the crate API and core macros (`assert!`,
  `assert_eq!`), `Vec`/indexing/while loops, and `#[test]` functions returning
  `()`. Its new extreme-arithmetic test expects the saturating values
  (`padded_buffer_size(u64::MAX, VERTEX) == u64::MAX`, etc.), which is
  consistent with the dialect's checked arithmetic because the helper itself
  saturates. Rattle proves tests like other functions; a failed assertion fails
  the test at run time (each test in its own process). No `#[should_panic]`,
  no `#[ignore]`, no IO in `src/tests.rs`.

### 6.4 Rattle conclusion

**No blocking incompatibility was identified by static review.** The remaining
uncertainty is that the Rattle compiler was not run: the dialect acceptance of
the listed std methods/attributes, the generated proof obligations and the
`const` goals are reasoned from the documentation, not observed. A Rattle build
on x86-64 Linux (`scripts/check-rattle.sh` / `bazel build //:wgpu_rattle` and
`bazel test //:wgpu_rattle_test`) is still required before any Rattle/AnTT
verdict is claimed.

## 7. What remains unverified

1. **No Rattle or AnTT execution.** This host is arm64 macOS; Rattle targets
   x86-64 Linux. No memory-safety verdict, no proof-objective discharge, no
   `#[total]`/`never_panics` claim. `specs/` and `proofs/` are empty; the
   verification plan's V1–V3/B1/R1/C1–C5/F1–F6/E1–E4 are target statements, not
   checked theorems. The Cargo tests are tests.
2. **No real wgpu device/adapter.** `Limits`, `Features`, `DownlevelFlags` and
   `TextureFormatFeatures` are inputs, not derived from an adapter. The
   `guaranteed_format_features` tables and the
   `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` / `WEBGPU_TEXTURE_FORMAT_SUPPORT`
   selection inside upstream `describe_format_features` are not ported
   (F-5). A wrong context yields a wrong verdict.
3. **`require_acceleration_structures` is not in the pinned excerpt.** Its
   definition was confirmed indirectly via wgpu PR #8036 and the current
   wgpu/Firefox-vendored `wgpu-core/src/device/ray_tracing.rs`
   (`EXPERIMENTAL_RAY_QUERY` or `EXPERIMENTAL_RAY_TRACING_PIPELINES`). If the
   pinned commit differed, the disjunction rule would need re-checking. The
   same caveat applies to `describe_format_features`/`guaranteed_format_features`
   and `hal::MAX_MIP_LEVELS` (the latter read in H:322).
4. **Differential oracle versions.** `tests/format_oracle.rs`, `copy_oracle.rs`,
   `limits_oracle.rs` compare against crates.io `wgpu-types` 31.0.1, not the
   pinned trunk commit; validation rules (private to wgpu-core) are covered by
   goldens/oracle from the pinned excerpt only.
5. **Oracle coverage is representative, not exhaustive.** The hand-written
   format table covers 20 formats used by the validation matrices; the other 98
   format variants rely on the differential `format_oracle` plus the shared
   table-driven code paths. The three matrices are deterministic but sampled
   (20,000 texture / 12,000 buffer / 25,000 binding draws, fixed seeds), not an
   exhaustive proof over all 2^32 usage masks, all 2^17 feature masks, etc.
   Golden vectors pin the boundary and precedence cases.
6. **Out-of-domain arithmetic.** Saturating helpers were checked only for
   in-domain inputs and the `src/tests.rs` extreme-value assertions; no claim is
   made that out-of-domain results match upstream release-mode wrapping (F-7).
7. **Copy-range and full command pipeline.** `validate_texture_copy_range`,
   texture-to-texture copies, same-texture overlap, texture usage checks,
   `Queue::write_texture`, and command-encoder ordering are not ported. The
   port's `validate_texture_buffer_copy` and linear-data helpers are only part
   of the upstream pipeline (F-10).
8. **Error strings / WebGPU error classes.** The port models error variants and
   categories, not upstream `Display` text, `ErrorType`, tracing or labels; the
   oracle compares variants/payloads, not rendered messages.
9. **Upstream helper `require_acceleration_structures` error payload** (F-6) and
   the totalisations (F-7/F-8) are adaptations; they are documented but are not
   bit-for-bit upstream behaviour.
10. **`tests/validation_oracle.rs` itself** has not been run under Rattle (it is
    Cargo-only, not in the Bazel target); it uses `vec!`, `panic!` in the
    oracle metadata lookup and `usize` indexing, which are fine for Cargo but
    would need a pass before any Rattle inclusion.

## 8. Reproduce

```sh
cd /Users/xiaojun/wgpu
export PATH=$HOME/.cargo/bin:$PATH
cargo test --test validation_oracle   # 21 passed, 0 failed, 0 ignored
cargo test                            # 147 passed, 0 failed, 0 ignored
```

Per-target results at the final snapshot: unit `src/lib.rs` 11; `copy_oracle`
19; `extent_oracle` 7; `format_oracle` 6; `limits_oracle` 3;
`validation_oracle` 21; `validation_tests` 80.

`tests/validation_oracle.rs` sections: independent spec/bit masks (§1),
hand format table, oracle functions for dimension/texture/buffer/binding/padded
size, oracle sanity + port comparison runners, bit-layout check, extent
endpoint check, 131 texture goldens, 67 buffer goldens, 60 binding goldens,
28 copy-alignment assertions, and four deterministic matrices. Every golden
case first asserts `oracle == hand-written expected`, then `port == expected`; a
matrix failure prints the sampled descriptor/context.

No `src/` file, `tests/validation_tests.rs`, other owner test, or other doc was
edited by this review; `docs/upstream-test-vectors.md` was read and its
relevant gap vectors were transcribed into `tests/validation_oracle.rs` and
listed in §5.
