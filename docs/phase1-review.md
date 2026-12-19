# Phase-1 independent conformance and Rattle-evidence review

Reviewer: `auditor` (independent of the phase-1 authors).
Repository: `/Users/xiaojun/wgpu`, working tree `src/` tree hash
`1a44580cf60e4e0a4b2a89aa75020922c543e43d10aa21680e1f26dc642ee69e`
(recomputed by the reviewer; matches `build/rattle-arm64/summary.txt`).
Upstream pin: wgpu commit `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`, excerpts
in `/tmp/wgpu-src`; Rattle docs in `/tmp/rattle-src` and
`docs/rattle-port-guide.md`.

**Scope of this review**: the phase-1 additions —
`src/limits.rs` operations, `src/origin.rs`, `src/copy.rs::validate_texture_copy_range`,
`src/sampler.rs`, the additive constants in `src/flags.rs`, the phase-1 tests
(`tests/limits_oracle.rs`, `tests/copy_range_oracle.rs`, `tests/sampler_tests.rs`,
and the in-crate tests added to `src/tests.rs`), and the Rattle `--proved`
evidence (full distribution, generated proof crate, logs, proved ELF, qemu run,
provenance).

**Files written by this audit**: `docs/phase1-review.md` and
`tests/phase1_audit.rs` (10 additional Cargo tests). No `src/` file, no
`src/tests.rs`, and no other owner's test/doc was modified.

**Snapshot note.** `local-rattle` was landing `prove.sh`, the full-Rattle
documentation section and its scripted `prove.sh` run while this review ran
(23:00–23:14). This report was finalised at ~23:15 after re-reading the updated
sources/docs/artifacts; the Rattle evidence section describes the final
artifacts (scripted rerun `RATTLE PROOF OK`).

## 1. Executive summary

* **No functional defect was found in the phase-1 validation logic.** Every
  phase-1 rule matches the pinned upstream code in predicate, ordering and
  error payload (allowing for the documented type adaptations), and the
  independent oracle in `tests/phase1_audit.rs` agrees with the port on:
  * 40,000 deterministic sampled `validate_texture_copy_range` cases (18
    formats × D1/D2/D3 × mips × samples × aspects × origins/sizes incl.
    `u32::MAX`, both `CopySide`s) — zero mismatches;
  * 20,000 deterministic sampled sampler descriptors (NaN/±infinity/−0.0 LODs,
    all anisotropy/filter/address/border combinations, both sampler features,
    anisotropic-filtering downlevel flag) — zero mismatches, with exact
    payload comparison;
  * `plane_size` for **all 118 formats** × 3 dimensions × mips 0..=4 × planes
    `None/0/1/2`;
  * `Limits` presets, `using_*` adapters, 61-field callback order, `or_better`/
    `or_worse` and `zero_native_only`.
* **Mechanical source checks corroborate the limits port**: the port's 61
  `check_limits_with_fail_fn` conditions, `check_limits`, `or_better` and
  `or_worse` assignments are in exact upstream `with_limits!` order with the
  correct direction for the two alignment minima, and its 24
  `zero_native_only` fields are exactly upstream's set in upstream's order.
* **Rattle evidence independently verified.** I re-ran
  `rattle-run --proved --build-only` inside the Alpine VM myself: **exit 0 in
  3m36.813s** (12 threads; the lead's recorded 2-thread run took 3m14.073s),
  and the rebuilt verdict ELF is **byte-identical** to the recorded proved ELF
  (SHA-256 `229b00837eb4c1862dcb6610829528bd94694abafca52aaaaf367726e0d68cb5`,
  230,152 bytes). Both the copied ELF and the rebuilt ELF exit 0 under
  `qemu-x86_64`. The proof crate's 11 module files are byte-identical to the
  current `src/*.rs`; it excludes `src/lib.rs` and `src/tests.rs` and adds the
  smoke `main.rs`.
* **No critical bug was reported during the audit**, and none was found after
  the fixes. The findings below are API/provenance/documentation observations
  (P1-1..P1-9), not wrong `Ok`/`Err` behaviour.
* **What the verdict is not**: it is Rattle's Rust-dialect **memory-safety**
  verdict for the generated single-crate bundle, with no AnTT
  `requires`/`ensures` contracts (`specs/`/`proofs/` are empty), produced by
  the x86-64 Linux full Rattle under qemu. It does not cover `src/tests.rs`
  or the Cargo tests and is not functional correctness or panic-freedom.
* **Test counts**: before this audit the Cargo suite was 209 tests
  (`README.md` quotes 209); adding
  `tests/phase1_audit.rs` (10 tests) makes it **219**. All 219 pass with
  `cargo test --locked`.

## 2. Method

* Read the new/changed sources and all phase-1 tests, `src/tests.rs`, the
  updated docs, `scripts/rattle-arm64/{env,lib,setup,build,run-linux,prove}.sh`,
  `tools/rattle-smoke/src/main.rs`, the proof crate, the v2 log/artifact files
  and the release metadata.
* Compared phase-1 code with the pinned upstream:
  * `wgpu-types/src/limits.rs` (`with_limits!` order, defaults, presets,
    `using_*`, `check_limits*`, `or_better`/`or_worse`, `zero_native_only`);
  * `wgpu-types/src/origin_extent.rs` (`Origin2d`, `Origin3d`),
    `wgpu-types/src/texture.rs` (`TextureSelector`, `plane_size`,
    `SamplerDescriptor` and sampler enums), `wgpu-types/src/texture/format.rs`
    (`subsampling_factors`, `block_dimensions`, `size_multiple_requirement`);
  * `wgpu-hal/src/lib.rs` (`CopyExtent`, `TextureCopyBase`,
    `FormatAspects::new`/`is_one`);
  * `wgpu-core/src/command/transfer.rs` (`validate_texture_copy_range`,
    `CopyRange`, `check_dimension` closure);
  * `wgpu-core/src/device/resource.rs::create_sampler_inner` and
    `wgpu-core/src/resource.rs` sampler error types.
* Mechanical extraction (Python) of the limits field order from both sources:
  61/61 names in `check_limits_with_fail_fn` and its `fail_fn` names, 61/61
  comparisons in each of `check_limits`, `or_better_values_from` and
  `or_worse_values_from`, 24/24 `zero_native_only` assignments — all equal to
  upstream, with the correct `max`/`min` directions.
* Wrote `tests/phase1_audit.rs`: an independent, Cargo-only oracle (no
  `wgpu-types`/`wgpu-core` dependency) with its own 18-format copy metadata
  table, its own mip/physical/bounds arithmetic, its own sampler rule order and
  a bit-exact verdict encoder, plus independent limits/preset/order checks.
* Executed:
  * `cargo test --locked` (219 passed, 0 failed, 0 ignored, no warnings);
  * an independent full `rattle-run --proved --build-only` rerun inside the
    Lima VM (exit 0, 3m36.813s), SHA-256 comparison of the rebuilt ELF, and
    `qemu-x86_64` runs of both the recorded and rebuilt ELF (both exit 0);
  * SHA-256 checks of the release tarball, `.sha256`, `BUILD-INFO`,
    `checked.tar.gz`, `bin/rattle.real`, `bin/rattle-run`, the proved ELF and
    the proof-crate module files; source tree hash recomputation.

## 3. Rule-by-rule matrix

Status legend: **PASS** = matches pinned upstream and is covered by the
phase-1 tests plus this audit's independent oracle; **PASS\*** = matches with a
documented adaptation/totalisation; **RISK** = relies on an assumption not
executable here; **GAP** = not ported (documented scope).

### 3.1 `Limits` operations (`src/limits.rs`)

Upstream `wgpu-types/src/limits.rs`. Port line numbers in `src/limits.rs`.

| Rule | Upstream | Port | Evidence | Status |
|---|---|---|---|---|
| `defaults()` (61 fields) | 453-585 | 86-151 | `limits_oracle::defaults_match_wgpu_types_field_by_field`; phase-0 limits test | PASS |
| `downlevel_defaults()`: 2048/2048/256, storage 4/4/4, uniform-binding 16<<10, inter-stage 15, color attachments 4, workgroup storage 16352, buffers+AS 24; rest inherited | 597-684 | 156-174 | `downlevel_defaults_match_wgpu_types_field_by_field`; independent pinned values in `phase1_audit::limits_presets_and_using_helpers_match_pinned_upstream` | PASS |
| `downlevel_webgl2_defaults()`: the 18 listed overrides, 19 buffers+AS, 15 inter-stage, inheritance from downlevel | 690-721 | 176-202 | `downlevel_webgl2_defaults_match_wgpu_types_field_by_field`; audit pinned values | PASS |
| `unlimited()`: every max = `i32::MAX as u32/u64`, both alignments **32** (pinned trunk; 31.0.1 still says 1) | 725-805 | 208-277 | `unlimited_matches_upstream_maxima_and_pinned_alignment`; audit checks both alignments and maxima | PASS\* every field pinned; alignment 32 follows pinned trunk, documented, differs from crates.io 31.0.1 |
| `using_resolution` (3 texture dims only) | 807-818 | 279-287 | `using_helpers_match_oracle`; audit checks ignored fields stay | PASS |
| `using_alignment` (2 alignment minima only) | 820-828 | 289-297 | same | PASS |
| `using_minimum_supported_acceleration_structure_values`: BLAS geometry/TLAS instance `(1<<24)-1`, BLAS primitive `1<<28`, per-stage 1, buffers+AS 29 | 830-843 | 299-309 | `using_helpers_match_oracle`; audit pinned | PASS |
| `using_acceleration_structure_values`: copies exactly the 5 AS fields | 845-859 | 311-322 | `using_helpers_match_oracle`; audit pinned | PASS |
| `using_minimum_supported_ray_tracing_pipeline_values`: dispatch `1<<30`, recursion depth 1 | 861-872 | 324-332 | `using_helpers_match_oracle`; audit pinned | PASS |
| `using_recommended_minimum_mesh_shader_values`: task total `1<<22`, task dim 65535, mesh total 1024, mesh dim 1024, task inv 128/64, mesh inv 128/128, payload 16352, outputs 256/256/8, multiview 0 | 874-910 | 334-348 | `using_helpers_match_oracle`; audit pinned | PASS |
| `check_limits`: maximum limits `<=`, the two alignment minima `>=`, strict comparisons | 913-926 | 358-549 | `check_limits_true_and_false_match_oracle_for_every_field`; audit `defaults` vs `unlimited` | PASS |
| `check_limits_with_fail_fn`: callback `(name, self, allowed)` in `with_limits!` order; `fatal=true` returns after the first failure; `fatal=false` reports all; equal limits never call | 929-948 | 551-929 | `check_limits_with_fail_fn_order_values_and_check_limits_agreement`, `..._per_field_matches_oracle`, `..._non_fatal_continues_past_early_failures`; audit 61-name order + `unlimited` as all-worse + values for fields 0/28/29/59/60 | PASS |
| `or_better_values_from`: max fields take max, alignments take min; equal unchanged | 961-978 | 931-1122 | `or_better_and_or_worse_match_oracle_for_every_field`, `or_better_or_worse_full_struct_against_oracle`; audit round trips `defaults`/`unlimited` + single field | PASS |
| `or_worse_values_from`: max fields take min, alignments take max | 985-1001 | 1124-1313 | same | PASS |
| `zero_native_only`: zeros exactly the 24 native-only fields, preserves all others incl. `max_non_sampler_bindings` | 1004-1070 | 1315-1341 | `zero_native_only_matches_oracle_exactly`; audit 24 zeros + preserved non-native values | PASS |
| `Default = defaults()` | 1115-1117 | 1344-1347 | `default_trait_is_defaults` | PASS |
| `const fn` on presets/usings (API detail) | `pub const fn` | ordinary `fn` | documented in `limits.rs` header / `rattle-port-guide.md` | PASS\* — not usable in const context; deliberate dialect choice, no validation effect |
| `Limits` derives `PartialOrd, Ord, Hash` (API detail) | struct derive | only `Clone, Debug, PartialEq, Eq` | — | GAP (out of scope; not needed for validation; see P1-6) |

### 3.2 `src/origin.rs` and `validate_texture_copy_range` (`src/copy.rs:813-1119`)

Upstream `validate_texture_copy_range` is `C-transfer:491-651`; `CopyRange` is
`C-transfer:474-479`; `CopyExtent`/`TextureCopyBase` are `H:3066-3085`;
`TextureSelector` is `T-texture:294-302`; `plane_size` is `T-texture:757-781`.

| Rule | Upstream | Port | Evidence | Status |
|---|---|---|---|---|
| `Origin2d`/`Origin3d`: fields, `ZERO`, `to_3d`/`to_2d`, `Default` on `Origin3d` | T-origin:13-81 | `origin.rs:31-73` | `copy_range_oracle::origin_helpers_match_upstream`; audit `origin_helpers_match_upstream` | PASS (port also adds `Default` on `Origin2d` and derives `Debug` instead of upstream's tuple `Debug`; P1-3) |
| `CopyExtent { width, height, depth }` | H:3076-3082 | `origin.rs:83-90` | construction checked in every accepted copy-range golden + 40k oracle | PASS |
| `TextureCopyBase { origin, array_layer, mip_level, aspect }` | H:3066-3075 | `origin.rs:104-117` | same | PASS\* `aspect` stores the requested `TextureAspect`, not upstream `FormatAspects` bitmask (documented; P1-2) |
| `TextureSelector`: mip range is always `mip..mip+1`; layer range D1 `0..1`, D2 `origin.z..origin.z+depth`, D3 `0..1` | T-texture:294-302, C-transfer:618-646 | `origin.rs:125-135`, `copy.rs:996-1028` | D1/D2/D3 goldens; 40k oracle; audit zero-size/end/`u32::MAX` edges | PASS\* mip range collapsed to `mip_level` (documented; equivalent) |
| `plane_size`: assert plane presence matches multi-planarity; mip-level size; divide W/H by `subsampling_factors`, depth unchanged | T-texture:757-781, T-format:555-568 | `origin.rs:147-185` | `plane_size_helper_matches_upstream_geometry`; audit all 118 formats × 3 dims × 5 mips × 4 planes | PASS\* upstream panics for invalid mip/plane; port returns `None` (totalised, documented) |
| Aspect validity: `FormatAspects::new(format, aspect).is_empty()`; `All` always valid; `DepthOnly`/`StencilOnly` need the aspect; `PlaneN` needs `planes > N` | H:2191-2235 | `copy.rs:1107-1119` | `aspect_validity_matrix`; audit `copy_range_aspect_matrix_matches_oracle` (18 formats × 6 aspects) | PASS |
| All-planes multi-planar selection: `is_multi_planar_all`; block dims = `size_multiple_requirement` (2×2) else `block_dimensions` | 519-530 | `copy.rs:899-907` | NV12/P010 goldens; 40k oracle | PASS |
| Mip check after aspect/block selection, before extent: `mip >= mip_level_count` → `InvalidTextureMipLevel { level, total }` | 533-540 | `copy.rs:909-917` | `mip_level_must_be_below_mip_level_count`; `invalid_aspect_precedes_mip_and_range_checks`; oracle | PASS |
| Logical extent = `plane_size(mip, plane.or(is_multi_planar_all.then_some(0)))`; then `physical_size(format)` | 541-549 | `copy.rs:919-937` | goldens + 40k oracle | PASS |
| `requires_exact_size = is_depth_stencil_format() \|\| sample_count > 1` | 551-553 | `copy.rs:939` | DS/MSAA goldens; audit | PASS |
| `check_dimension`: exact-size partial-transfer first (`UnsupportedPartialTransfer`), then overrun (`start > texture_size \|\| texture_size - start < size`), X then Y then Z; Z always `requires_exact_size=false`; `end_offset = wrapping_add` | 555-604 | `copy.rs:1039-1087`, `1089-1093` | `overrun_checks_x_then_y_then_z`, `..._plane_payload...`, `end_offset_wraps_at_u32_max...`, DS/MSAA goldens; audit `u32::MAX` wrap, partial-before-overrun, exact X/Y vs Z | PASS |
| `end_offset` wrapping is diagnostic only (`u32::wrapping_add`); no overflow in the comparison | 565, 576 | `copy.rs:1053, 1069, 1089-1093` | audit wrap cases (`u32::MAX + u32::MAX → u32::MAX-1`, `1 + u32::MAX → 0`); 40k oracle | PASS |
| Alignment after bounds, order origin.x, origin.y, width, height with the chosen block dims | 606-617 | `copy.rs:965-982` | BC/NV12 goldens; audit explicit order test; 40k oracle | PASS |
| Mapping: `(depth, array_layer_count)` D1 `(1,1)`, D2 `(1, copy depth)`, D3 `(copy depth, 1)`; layer range/origin z as above | 619-646 | `copy.rs:984-1028` | D1/D2/D3 goldens; audit zero-size end & D3 mip depth; 40k oracle | PASS |
| `CopyRange` field mapping: `copy_extent`, `base`, `array_layer_count`, `selector`; port names/adaptations | C-transfer:474-479 | `copy.rs:813-828` | all accepted goldens + oracle | PASS\* field names/origin-z mapping documented; see 3.2 notes |
| Totalisation: invalid mip/aspect rejected first; `plane_size` None fallback; saturating layer end (unreachable overflow) | upstream relies on panics/checked values | `copy.rs:930-937, 1020-1024` | audit | PASS\* documented |

Notes on 3.2:

* The D1/D2/D3 mapping was re-checked field by field: D1 → `copy_extent.depth
  = 1`, `array_layer_count = 1`, `base.origin.z = 0`, `base.array_layer = 0`,
  layer range `0..1`; D2 → depth 1, layer count = copy depth, `base.origin.z =
  0`, `base.array_layer = origin.z`, range `origin.z..origin.z + copy depth`;
  D3 → depth = copy depth, layer count 1, `base.origin.z = origin.z`,
  `base.array_layer = 0`, range `0..1`. Matches `C-transfer:619-646`.
* The extra `plane_size` `None` fallback returns `InvalidTextureMipLevel`;
  it is unreachable because aspect and mip checks guarantee `plane_size`
  accepts the arguments (proved by inspection; 40k oracle never hit a
  mismatch).
* Out-of-domain descriptors (e.g. a compressed D2 texture with width
  `u32::MAX`, which no `Limits`-valid descriptor can have) rely on
  `physical_size`'s saturating multiply from phase 0; such inputs diverge
  from upstream debug panic/release wrap (documented phase-0 deviation
  F-7). In-domain results are identical.

### 3.3 Sampler validation and effective anisotropy clamp (`src/sampler.rs`)

Upstream `wgpu-core/src/device/resource.rs::create_sampler_inner` (2481-2560)
and the sampler types in `wgpu-types/src/texture.rs` (837-1002) /
`wgpu-types/src/render.rs` (601-634); error types in
`wgpu-core/src/resource.rs:3320-3384`.

| Rule | Upstream | Port | Evidence | Status |
|---|---|---|---|---|
| Enums: `AddressMode` (ClampToEdge default), `FilterMode` (Nearest), `MipmapFilterMode` (Nearest), `SamplerBorderColor`, `CompareFunction` (Always; discr. 1..8 omitted) | T-texture:912-1002; T-render:601-623 | `sampler.rs:61-164` | `enums_and_defaults_correspond_to_the_wgpu_types_oracle`; audit default/payload tests | PASS |
| `CompareFunction::needs_ref_value`: false for Never/Always, true otherwise | T-render:625-634 | `sampler.rs:166-176` | audit golden loops all 8 variants | PASS |
| `SamplerDescriptor::default`: 3× ClampToEdge, Nearest×3, LOD 0.0..32.0, compare None, anisotropy 1, border None | T-texture:858-878 | `sampler.rs:211-229` | `defaults_match_upstream_sampler_defaults`; audit | PASS |
| 1. any `ClampToBorder` ⇒ `ADDRESS_MODE_CLAMP_TO_BORDER` | 2487-2493 | `sampler.rs:320-330` | `clamp_to_border_requires_feature_in_every_address_mode_position`; audit feature-order golden | PASS |
| 2. `border_color == Some(Zero)` ⇒ `ADDRESS_MODE_CLAMP_TO_ZERO`, regardless of address modes | 2495-2497 | `sampler.rs:332-338` | `zero_border_color_requires_its_own_feature_regardless_of_address_mode`; audit | PASS |
| 3. `lod_min_clamp < 0.0` → `InvalidLodMinClamp(lod_min_clamp)` | 2499-2504 | `sampler.rs:340-344` | `negative_lod_min_is_rejected`; audit full payload | PASS |
| 4. `lod_max_clamp < lod_min_clamp` → `InvalidLodMaxClamp { lod_min_clamp, lod_max_clamp }` | 2505-2510 | `sampler.rs:345-350` | `lod_max_below_lod_min_is_rejected_with_both_values`; audit | PASS |
| NaN LOD behaviour: ordinary IEEE comparisons, no `is_nan`; NaN bypasses `min<0` and `max<min`; later checks still run | 2499-2510 | `sampler.rs:340-350` | `nan_lod_clamps_pass_the_ieee_comparisons_like_upstream`; audit 20k matrix (NaN/±inf/−0) | PASS |
| 5. `anisotropy_clamp < 1` → `InvalidAnisotropy(u16)` | 2512-2516 | `sampler.rs:352-356` | `anisotropy_zero_is_rejected`; audit | PASS |
| 6. `anisotropy_clamp != 1`: min then mag then mipmap must be Linear; min/mag → `InvalidFilterModeWithAnisotropy { filter_type, filter_mode, anisotropic_clamp }`; mipmap → `InvalidMipmapFilterModeWithAnisotropy { ... }` | 2518-2545 | `sampler.rs:358-380` | `anisotropy_above_one_requires_linear_filters_min_then_mag_then_mipmap`, `anisotropy_filter_matrix_reports_the_first_non_linear_filter`, `unit_anisotropy_does_not_constrain_filter_modes`, `validation_order_...`; audit exact verdict encoding | PASS |
| Order: features → LOD → anisotropy → filters | 2487-2545 | `sampler.rs:316-383` | `validation_order_is_features_then_lod_then_anisotropy_then_filters`, `zero_border_color_feature_error_precedes_...`, `lod_min_check_precedes_...`; audit matrix | PASS |
| Error payloads: single missing feature bit; all clamp/anisotropy/filter fields carried | 3320-3384 | `sampler.rs:241-296` | audit `sampler_golden_payloads_and_effective_clamp_boundaries`; `missing_features_reports_only_the_missing_bit` | PASS |
| `effective_anisotropy_clamp`: with `DownlevelFlags::ANISOTROPIC_FILTERING`, `clamp.min(16)`; without, unconditional `1`; no validation inside | 2547-2558 | `sampler.rs:396-414` | `effective_anisotropy_clamp_*` tests; audit matrix + boundaries 0/1/16/17/65535 × downlevel | PASS |
| Comparison-sampler downlevel check | upstream `//TODO` | not present | documented | GAP (upstream TODO, out of scope) |
| Sampler `Debug` of `SamplerFilterErrorType` prints `minFilter`/`magFilter`/`mipmapFilter`; port derives `Debug` (`MinFilter`...) | 3326-3333 | derived | documented in `sampler.rs` module docs | PASS\* (documented; no Display/Error modelled) |
| `CreateSamplerError::Device` | resource.rs | omitted | documented | GAP (device state out of scope) |

### 3.4 Additive flag constants (`src/flags.rs`)

| Addition | Upstream meaning | Port | Evidence | Status |
|---|---|---|---|---|
| `Features::ADDRESS_MODE_CLAMP_TO_BORDER` | `wgpu-types Features` const 1<<18 | `flags.rs:280` (port-local bit 17) | `sampler_tests::sampler_feature_and_downlevel_constants_are_distinct_additions`; audit `phase1_flag_additions_are_semantic_and_distinct` | PASS\* private position |
| `Features::ADDRESS_MODE_CLAMP_TO_ZERO` | upstream const 1<<17 | `flags.rs:282` (port-local bit 18) | same | PASS\* private position; **numerically swapped vs upstream** — P1-1 |
| `DownlevelFlags::ANISOTROPIC_FILTERING` | upstream const 1<<10 | `flags.rs:338` (port-local bit 5) | same | PASS\* private position |
| Existing constants unchanged | — | bits 0-16 unchanged; `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` still 1<<16 | phase-0 oracle `oracle_constants_match_pinned_upstream_bit_layout` (still passes); audit distinctness | PASS |

### 3.5 Phase-1 test suites reviewed

| Suite | Tests | Main coverage | Gaps left to `phase1_audit.rs` / documented |
|---|---|---|---|
| `tests/limits_oracle.rs` | 15 | full 61-field differential vs `wgpu-types` 31.0.1; presets; `unlimited` pinned alignments; `using_*`; callback order/values/fatal/non-fatal; `or_better`/`or_worse` per-field + full; `zero_native_only`; order/kind macro consistency | no independent (non-`wgpu-types`) model; no pinned-trunk `using_*`/mesh/ray values separate from the oracle crate |
| `tests/copy_range_oracle.rs` | 26 | D1/D2/D3 mapping, BC rounding/alignment, NV12/P010 All/plane0/plane1/mips, aspect validity matrix, invalid-aspect-first, DS/MSAA exact-size vs layer subset, mip check/ordering, X→Y→Z overrun, plane payload, `u32::MAX` end wrap, zero-size copies, CopySide echo, plane_size/origin helpers | no sampled independent oracle; alignment-order golden absent; `plane_size` totality not exhaustive over all 118 formats (only formats used); some combined corners not exhaustive |
| `tests/sampler_tests.rs` | 21 | defaults, valid descriptors, every feature position, zero-border-color feature, missing-bit payload, LOD min/max payloads, NaN matrix, anisotropy 0, anisotropy filter matrix/order, unit anisotropy, effective clamp (downlevel flag/boundaries/ignores features), full validation order, compare no-effect, enums/defaults vs `wgpu-types` | no sampled independent oracle; explicit "address-mode feature before zero-border feature when both missing" order golden absent |
| `src/tests.rs` (Rattle side) | 14 (includes `limits_phase_one_operations_work`, `copy_range_phase_one_accepts_valid_range`, `sampler_phase_one_validation_works`) | smoke-level phase-0 + phase-1; compiled by stage-1 `--tests` (23:09 artifacts), not in the full `--proved` bundle | not executed/proved by full Rattle; no phase-1 edge coverage there (Cargo tests cover it) |
| `tests/phase1_audit.rs` (this audit) | 10 | independent 40k copy-range oracle, 20k sampler oracle, all-format `plane_size`, pinned limits presets/order/round trips, bit additions, edge vectors | see §5 |

## 4. Findings and observations

**No functional defect (wrong verdict, wrong error order, wrong payload,
reachable panic) was found in any phase-1 module.** The table lists API,
provenance and documentation observations; none changes an `Ok`/`Err` decision
within the documented preconditions.

| ID | Severity | Status | Observation |
|---|---|---|---|
| P1-1 | Low (raw-bit boundary) | Open, documented private positions | The two new sampler features are at port-local bit positions that are **numerically swapped** relative to upstream (`BORDER`=1<<17, `ZERO`=1<<18 here; upstream `ZERO`=1<<17, `BORDER`=1<<18), and `ANISOTROPIC_FILTERING` is 1<<5 here vs 1<<10 upstream. `flags.rs` and `rattle-port-guide.md` document that feature/downlevel bit positions are private to the port, and all current users use names. But `TextureUsages`, `BufferUsages` (except native bits) and `TextureFormatFeatureFlags` *do* share upstream bit values, and `tests/common/mod.rs` already bit-casts usage values; a future host adapter that bit-casts upstream `Features`/`DownlevelFlags` values would silently swap BORDER and ZERO. Recommendation: a line in `flags.rs`/adapter docs that Features/DownlevelFlags must be mapped by name (or re-home new bits in upstream numerical order). No current bug. |
| P1-2 | Info (API adaptation) | Open, documented | `CopyRange.base.aspect` stores the **requested** `TextureAspect` whereas upstream's `hal::TextureCopyBase.aspect` is the resolved `FormatAspects` bitmask (`FormatAspects::new(format, aspect)`). E.g. `All` and `DepthOnly` on `Depth32Float` both resolve to `DEPTH` upstream but stay distinct here; `All` on a colour format resolves to `COLOR` upstream. The resolved mask is recoverable from `format` + `aspect`, no consumer exists yet (the port stops at the validated range), and `origin.rs`/`copy.rs` document the adaptation. Revisit when a HAL-facing consumer is ported. |
| P1-3 | Info (Debug/API) | Open, undocumented detail | `Origin2d`/`Origin3d` derive `Debug` (`Origin3d { x: 1, y: 2, z: 3 }`) while upstream hand-writes a tuple-style `Debug` (`(1, 2, 3)`); the port also adds `Default` for `Origin2d` (upstream only has it for `Origin3d`). No validation effect; `origin.rs` says "Mirrors". |
| P1-4 | Info (totalisation) | Open, documented | `origin::plane_size` returns `None` for an out-of-range mip, a missing plane for a multi-planar format, an out-of-range plane, or a plane for a non-multi-planar format, where upstream `assert!`/`expect`/`subsampling_factors` panics. `validate_texture_copy_range` runs the aspect and mip checks first, so the `None` branch is unreachable there; direct callers must treat `None` as "invalid input", not as an upstream success (there is no upstream equivalent return). Documented in `origin.rs`. |
| P1-5 | Info (out-of-domain) | Open, documented phase-0 deviation | `validate_texture_copy_range` calls `physical_size`, whose multiply saturates. For an invalid descriptor with an extreme compressed extent (e.g. D2 BC1 width `u32::MAX`), the port's physical extent is `u32::MAX` whereas pinned upstream debug builds panic / release wraps. Such descriptors violate `Limits`; in-domain verdicts are identical (40k oracle with in-domain extents). Same documented saturation family as phase-0 F-7. |
| P1-6 | Info (API subset) | Open, documented scope | `Limits` does not implement upstream's `PartialOrd`, `Ord`, `Hash` derives, and the presets/`using_*` are ordinary `fn` instead of `const fn`. Not needed by validation; documented ("`const fn` is omitted throughout"). A consumer sorting or hashing `Limits` would need to add them. |
| P1-7 | Info (doc bookkeeping) | **Resolved after report** | At report time `README.md` quoted **209** Cargo tests (the pre-audit count); adding `tests/phase1_audit.rs` (10 tests) makes the suite **219**. The lead updated README/roadmap to **219** after this report; both still say Cargo tests are not in the proof bundle. |
| P1-8 | Info (doc state) | **Resolved** | During the audit `docs/local-rattle-arm64.md` described only the stage-1 compile ("no proof") while README/verification-plan already linked it for the full `--proved` verdict; it then had `@@PROVE_RERUN@@` placeholders and referenced a not-yet-present `build/rattle-arm64/proof/lead-manual/` while `local-rattle`'s scripted rerun was in flight (reported to `local-rattle`). Final state (23:14): `## Full Rattle proved verdict` documents both runs — lead 3m14.073s and scripted `prove.sh` 3m12.925s (`rattle-run` reported; host wall 193 s), `RATTLE PROOF OK`, SHA `229b0083…`; `lead-manual/` exists with `NOTE.txt`, original logs and the original ELF; `shasum -a 256 -c build/rattle-arm64/proof/SHA256SUMS` passes (22 files). `docs/upstream-semantics.md` carries an explicit phase-1 addendum superseding its stale phase-0 "not ported" §11.2/§11.3 statements. |
| P1-9 | Info (evidence completeness) | Corroborated by audit | The lead's original `rattle-run --proved` logs record the printed output path and timing (3m14.073s) but no explicit exit-code line; `rattle-run` only reaches the printed path and exits 0 after a non-empty verdict. I independently re-ran the same pipeline (`--proved --build-only`, 12 threads): exit 0 in 3m36.813s, rebuilt verdict ELF byte-identical (SHA-256 `229b0083…`). So the "exit 0 + deterministic proved ELF" claim is now independently corroborated; the original 3m14 timing is consistent with the 2-thread log. |

### What did **not** count as a defect

* `unlimited()` alignments 32 vs crates.io `wgpu-types` 31.0.1's 1: the pinned
  trunk (`wgpu-types/src/limits.rs:762-763`, test at 1425-1428) sets 32; the
  port follows the pinned source and `limits_oracle` documents the difference.
* `Some(0)` `min_binding_size`, `Src`/`Dst` `CopySide` spelling, error-enum
  payload folding: phase-0 documented adaptations (see
  `docs/conformance-review.md`); unchanged by phase 1.
* `InvalidTextureAspect`/`TextureOverrun`/`UnsupportedPartialTransfer` payload
  fields and `CopySide` echo: verified field by field against
  `C-transfer:555-604` and the upstream enum definitions.
* `effective_anisotropy_clamp` returning 0 for an invalid `anisotropy_clamp=0`
  when the downlevel flag is set: upstream evaluates `min(16)` without
  validating (the validator rejects 0 before this point); the audit matrix
  compares the raw expression for invalid descriptors too and they agree.

## 5. Test gaps and what `tests/phase1_audit.rs` adds

New file: `tests/phase1_audit.rs` (Cargo-only, no upstream dependency; 10
tests). It does **not** modify `src/tests.rs` or other owners' tests.

1. `copy_range_matrix_matches_independent_oracle` — 40,000 deterministic
   samples; a separate model with a hand-written 18-format copy table, own
   mip/`physical_size` rounding, own bounds/exact-size/wrap logic, own mapping.
   Biased to include valid ranges (aspect valid for the format, origin 0, small
   extents) and extreme origins/sizes (`u32::MAX`, `u32::MAX-1`), zero dims,
   `mip_level_count=0`, mips beyond count, D1/D2/D3, samples 1/4, all six
   aspects, both sides. Zero mismatches.
2. `copy_range_aspect_matrix_matches_oracle` — 18 formats × 6 aspects: invalid
   aspect is reported as `InvalidTextureAspect` iff the hand table says the
   aspect does not exist.
3. `copy_range_edge_vectors_are_pinned` — `u32::MAX` end-offset wrap
   (`(2^32-1)+(2^32-1) → 2^32-2`, `1+(2^32-1) → 0`), zero-size copy at the end
   of the layer range (accepted, checks selector/layer count), D3 mip depth
   shrink (2×2×2 at mip2; depth 3 overruns), D1 ignoring descriptor
   height/depth, bounds before alignment (BC1 12-wide overrun beats
   `UnalignedCopyWidth`; origin.x overrun beats `UnalignedCopyOriginX`),
   compressed mip1 rounding (8×8→4×4), NV12 all-plane 2×2 alignment vs plane1
   luma/2 texels + plane echo, DS exact-size-before-overrun, DS layer subset,
   full alignment order origin.x→origin.y→width→height, multisampled exact
   X/Y with allowed layer subset.
4. `plane_size_is_total_and_matches_upstream_geometry` — **all 118 formats** ×
   {D1,D2,D3} × mip 0..=4 (4 is out of range) × planes `None/0/1/2`; expected
   geometry independently computed (shift, subsampling only for plane 1);
   asserts `None` exactly for out-of-range mips and inadmissible planes.
5. `origin_helpers_match_upstream` — ZERO/to_3d/to_2d/default/round trips,
   `CopyExtent::default`, inequality sanity.
6. `sampler_matrix_matches_independent_oracle` — 20,000 samples; independent
   rule order and a verdict encoding that checks the exact error payload
   (missing feature bit, LOD value bits incl. NaN/−0.0, anisotropy clamp,
   filter kind/mode/clamp, correct variant for mipmap vs min/mag), plus
   `effective_anisotropy_clamp` for every sample (both downlevel values).
7. `sampler_golden_payloads_and_effective_clamp_boundaries` — full payloads for
   LOD min/max/anisotropy; "address-mode feature before zero-border feature
   when both are missing" (a gap in `sampler_tests.rs`); Zero border with
   `ClampToBorder` feature but not Zero feature; all 8 `needs_ref_value`
   values; effective clamp 0/1/2/15/16/17/100/65535 × downlevel.
8. `limits_presets_and_using_helpers_match_pinned_upstream` — hard-coded
   pinned-trunk values (not via `wgpu-types`) for downlevel/WebGL2, unlimited
   alignments, all `using_*` helpers incl. ray-tracing and mesh-shader values,
   and inherited/ignored fields.
9. `limits_order_or_better_or_worse_and_zero_native_only` — uses
   `Limits::unlimited()` as "worse in all 61 fields" than `defaults()` to
   check the exact 61-name callback order and values for fields 0, 28, 29, 59,
   60, fatal=true, equal-limits no-callback, `or_better`/`or_worse` extreme
   round trips + single-field directions, and `zero_native_only` zeros the 24
   native fields while preserving non-native ones.
10. `phase1_flag_additions_are_semantic_and_distinct` — the three new bits are
    distinct from all phase-0 bits and from each other; `Features::missing`
    with the new bits; combined mask.

**Test gaps that remain (not filled; documented scope):**

* Whole copy-command orchestration: `validate_texture_copy_range` is ported,
  but `validate_copy_within_same_texture`, texture-to-texture aspect/sample
  compatibility, command-level check order, texture usage checks,
  `Queue::write_texture` and `validate_texture_buffer_copy`/linear-data
  ordering in a full command are not. `docs/upstream-semantics.md` §10.6-§10.8
  /§11.2 and `upstream-test-vectors.md` §8 list the phase-1 vectors.
* No test of a **resolved** `CopyRange.base.aspect` because the port stores the
  requested aspect (P1-2); no HAL conversion exists.
* No non-`const` API compatibility tests (`Limits` `Ord`/`Hash` etc. absent,
  P1-6).
* Sampler comparison-sampler downlevel flag is an upstream TODO; no test.
* The full Rattle proof does not run `src/tests.rs` or Cargo tests; the
  Bazel `rattle_test` target (`wgpu_rattle_test`) has not been run (only the
  stage-1 `--tests` compile and the Cargo test binaries). `src/tests.rs`'
  phase-1 tests are Cargo-verified only; current 14 in-crate tests are not
  executed by Rattle.
* `tests/phase1_audit.rs` is Cargo-only and is not in the proof crate (like
  all `tests/*.rs`).
* The independent oracle is sampled, not exhaustive (40k/20k deterministic
  draws over the lists in the file); golden vectors cover the boundaries.
  `copy_range` oracle's hand table covers 18 formats; the all-118 coverage is
  for `plane_size` only.

## 6. Rattle proof evidence verification

This section records what I checked directly on 2026-12-19 ~23:06–23:14.

### 6.1 Artifacts checked

| Artifact | Check | Result |
|---|---|---|
| `/Users/xiaojun/rattle/local/full-rattle/` | present; `BUILD-INFO`, `UPSTREAM_COMMIT`, `bin/{rattle,rattle.real,rattle-run}`, `toolchain/` | yes; `UPSTREAM_COMMIT` = `3237c1496bb7566637d2bacf51c67d8c984d4e56` |
| archive `/Users/xiaojun/.local/rattle-linux/rattle-x86_64-linux.tar.zst` | size 924,747,905; SHA-256 `71fce15c…b3d78f` | matches `.sha256` and `env.sh` pin |
| `.sha256` file | SHA-256 `0e3a3497…a0a3f` | matches `env.sh` pin / doc |
| `BUILD-INFO` | SHA-256 `2dedb236…d3485`; `upstream_commit` 3237c149…; compiler `f33002fb…`; checked `5e7eba55…`; rattleup `9e70ea86…` | matches `SHA256SUMS`, `UPSTREAM_COMMIT`, `rattle.real` hash, `checked.tar.gz` hash |
| `bin/rattle.real` | SHA-256 `f33002fbf…5747e0`, 111,869,920 bytes | matches `BUILD-INFO.compiler_sha256` |
| `checked.tar.gz` | SHA-256 `5e7eba556…0f785` | matches `BUILD-INFO.checked_sha256` |
| `bin/rattle-run` | SHA-256 `894c6734…f83930` | matches `SHA256SUMS`; wrapper calls qemu on `rattle.real` |
| proof crate `.../proof-wgpu/src` | 11 module `.rs` files vs current `src/*.rs` | all **byte-identical** (`cmp`) to the audit-time source (tree hash `1a44580c…`); `main.rs` (7,933 bytes) = `lib.rs` with the `#[cfg(test)] mod tests;` pair removed + smoke main; no `lib.rs`, no `tests.rs`, no `specs/`/`proofs/` |
| lead's proved ELF (`build/rattle-arm64/proof/lead-manual/proof_wgpu.bin`), `proof-wgpu/proof_wgpu.bin`, `build/rattle-arm64/proof/proof_wgpu.bin` | SHA-256 | all `229b00837eb4c1862dcb6610829528bd94694abafca52aaaaf367726e0d68cb5`, 230,152 bytes; `shasum -a 256 -c build/rattle-arm64/proof/SHA256SUMS` passes (22 files) |
| ELF type | `file proof_wgpu.bin` | `ELF 64-bit LSB pie executable, x86-64, version 1 (SYSV), static-pie linked, BuildID[xxHash]=4544375bcfe79e45, not stripped` |
| `qemu-x86_64` run in VM | `qemu-x86_64 <ELF>` | exit **0** for both the lead's copied ELF and my rebuilt ELF |
| lead's original logs `/tmp/rattle-proof-wgpu.{out,err}` | `.out` = guest path; `.err` = 2 antt memory notices + `real 3m14.073s`, `user 4m3.997s`, `sys 0m3.373s` | byte-identical to `build/rattle-arm64/proof/lead-manual/rattle-proof-wgpu.{out,err}` (preserved before the scripted rerun replaced the top-level logs); **no explicit exit-code line** — see rerun |
| theorem artifact `proof_wgpu.theorem` | 34,366,838 bytes; header begins `rattle 178810e5606b0129 proof`, lists `std c05779…` + logic sources | `.verdict` artifact SHA equals `proof_wgpu.bin` SHA |
| **my independent rerun** | inside VM: `./bin/rattle-run --proved --build-only --name proof_wgpu /Users/xiaojun/rattle/local/proof-wgpu` (persisted cache; 12 threads) | **exit 0**; `real 3m36.813s`; rebuilt `proof_wgpu.bin`/`.verdict` SHA **identical** `229b0083…`; qemu run exit **0**. Logs preserved at `/tmp/rattle-audit-proof.{out,err}` (host) and guest `/tmp/` |
| scripted `prove.sh` rerun (local-rattle) | 2 threads, started 23:10:40; finished 23:13:54 | `rattle-run --proved: exit 0 in 193s` (`rattle-run` reported `real 3m12.925s`); proved ELF same SHA; qemu exit 0; `RATTLE PROOF OK`; artifacts copied to `build/rattle-arm64/proof/` incl. `src/`, `SHA256SUMS`, `proof-summary.txt`, `lead-manual/` |
| source tree hash | recomputed current `src/` | `1a44580c…` == `build/rattle-arm64/summary.txt` == doc's "final recorded state" |

Notes:

* The lead's original `.err` has only the two `antt: memory is short` notices
  (501/505 MiB free, 2 jobs) — scheduling waits, not failures. My 12-thread
  rerun produced more such notices (527/732 MiB free) and still exited 0.
* Both the lead's run and my rerun used the same `rattle-run` work directory
  (`~/.cache/rattleup/proof_wgpu-aaa8a771a68147d1`, keyed by crate path+mode).
  The rerun rebuilt `proof_wgpu.rtb`/`.rtg`/theorem/verdict and produced the
  same bytes. `prove.sh` now refuses to start while another `rattle-run` is
  active to avoid a collision (doc §"What prove.sh does").
* The proof crate snapshot predates the 23:05:45 `src/tests.rs` edit, but
  `tests.rs` is excluded; the 11 module files are unchanged and identical to
  the final tree (verified both at 23:00 and after prove.sh regenerated at
  23:10).

### 6.2 Provenance and its limits

Verified: the tarball hash matches its `.sha256`; the release `BUILD-INFO`
matches the extracted tree (`SHA256SUMS` entries for `BUILD-INFO`,
`UPSTREAM_COMMIT`, `bin/rattle-run`), `bin/rattle.real` matches
`BUILD-INFO.compiler_sha256`, `checked.tar.gz` matches `checked_sha256`;
`UPSTREAM_COMMIT` is `3237c1496…` (the commit this repo pins as its upstream
reference, 2026-12-17). `env.sh` names the source as
`https://github.com/mikamika06/rattleup` release `rattle-3237c1496` (a
third-party "rattleup" packaging of upstream `anthropics/rattle`; `rattleup`
commit `9e70ea86…`).

Not verified / caveats: the `.sha256` is a checksum published next to the
archive, **not a cryptographic signature**; the archive's origin rests on the
URL/release metadata and the hashes above. The download/extract path was not
re-run (the tree already existed; its hashes match the pins). The `rattleup`
packaging and upstream Rattle compiler/AnTT checker are trusted (as any
compiler must be). No independent rebuild of `rattle.real` from source was
performed.

### 6.3 What the verdict does and does not mean

* **Does**: Rattle's Rust-dialect memory-safety verdict (no UB; checked
  arithmetic/indexing/casts abort instead of wrapping/out-of-bounds) for the
  Rust-dialect functions in the generated single-crate proof snapshot (11
  `src/*.rs` modules + smoke `main`), plus a proof-carrying x86-64 static-pie
  ELF that exits 0 under qemu.
* **Does not**: prove AnTT functional contracts (the proof crate has no
  `specs/`/`proofs/`; no `requires`/`ensures`); prove functional correctness,
  termination or panic-freedom; cover `src/tests.rs` (14 tests) or any Cargo
  test (219, including this audit's 10); establish anything about the stage-1
  unproved compile path; or provide native arm64 code. The proof was produced
  by the **x86-64 Linux full Rattle under qemu**, and the ELF is x86-64.
* `src/lib.rs` itself is not the proof root: `main.rs` is generated from
  `lib.rs` (same `pub mod` list, `#![forbid(unsafe_code)]`, doc header) minus
  the `#[cfg(test)] mod tests;` pair plus the smoke main. The module files
  proved are byte-identical to the repo modules.
* The stage-1 arm64 compile (`build.sh`) separately compiled the final `src/`
  (tree hash `1a44580c…`, including `--tests` bodies) at 23:09; that path
  remains **unproved** and is not the source of the verdict.

### 6.4 Documentation state

* `docs/local-rattle-arm64.md` was updated during the audit with a "Full
  Rattle proved verdict" section (three-level table, provenance, `prove.sh`
  steps, recorded results, limits). Its final 23:14 state records the lead's
  3m14.073s run and the scripted `prove.sh` rerun (`rattle-run` 3m12.925s,
  193 s host wall, `RATTLE PROOF OK`, SHA `229b0083…`), and
  `build/rattle-arm64/proof/lead-manual/` now exists with the original logs,
  ELF and `NOTE.txt`; `SHA256SUMS` verifies. (While the scripted run was in
  flight I observed two `@@PROVE_RERUN@@` placeholders and the missing
  `lead-manual/`; `local-rattle` was notified.) `README.md` /
  `docs/verification-plan.md` describe the two-level status correctly
  (stage-1 compile unproved; full `--proved` verdict) and `prove.sh` exists;
  README's Cargo-test count was 209 at report time (P1-7), updated to 219 after this report.
* `docs/upstream-semantics.md` has a phase-1 addendum at the top explicitly
  superseding the stale phase-0 "not ported" statements in §11.2/§11.3.
* `README.md` counted **209** Cargo tests at report time; after adding
  `tests/phase1_audit.rs` the count is **219** (P1-7, fixed after report).

## 7. What remains unverified

1. **No AnTT functional contracts** for any phase-1 function; `specs/` and
   `proofs/` are empty. The Rattle verdict is memory safety only.
2. **Rattle ran on x86-64 Linux under qemu-x86_64 in an arm64 Lima VM**, not
   natively on this Mac; full native arm64 Rattle is future work. Stage-1
   compile path is unproved and only compiled the source.
3. **Tests excluded from the verdict**: `src/tests.rs` (14 tests, compiled by
   stage-1 `--tests` at 23:09 but not executed by the full Rattle run because
   `rattle-run` is single-crate without a test harness) and all Cargo
   integration tests (219 total). The Bazel `rattle_test` target has not been
   run; `BUILD.bazel` was not the full-proof path.
4. **Closure of the release provenance** relies on checksums, not a signature;
   third-party `rattleup` packaging and the compiler/AnTT checker are trusted.
   Download/extract was not re-run; only hash verification of the present
   tree.
5. **Independent oracle coverage is sampled** (40,000 copy-range, 20,000
   sampler, deterministic seeds) and its copy metadata table covers 18
   formats; the all-118 coverage is for `plane_size`. Golden suites cover the
   boundaries and remaining formats. It is not an exhaustive proof, and it
   shares my reading of upstream for the rules encoded (mitigated by literal
   upstream line review and independent arithmetic).
6. **Out-of-domain inputs** (descriptors beyond `Limits`, `u32::MAX` compressed
   extents) are governed by the phase-0 saturating helpers and intentionally
   differ from upstream debug/release wrap (P1-5).
7. **Not ported** (documented): full copy-command orchestration /
   `validate_copy_within_same_texture` / texture-to-texture compatibility /
   `Queue::write_texture`; `create_view`; bind-group entry/array/dynamic-offset
   checks; sampler comparison downlevel TODO; `Limits` `Ord`/`Hash`/`const fn`;
   a resolved-`FormatAspects` HAL mapping for `CopyRange`.
8. **Not verified here**: the new phase-1 `src/tests.rs` bodies under the
   Bazel `rattle_test` harness; `tests/phase1_audit.rs` under Rattle (it is
   Cargo-only); the full upstream `check-rattle.sh` Bazel path.

## 8. Reproduce

```sh
cd /Users/xiaojun/wgpu
export PATH=$HOME/.cargo/bin:$PATH

# Cargo shadow suite (includes the new independent audit file)
cargo test --locked --test phase1_audit   # 10 passed
cargo test --locked                       # 219 passed, 0 failed, 0 ignored

# Rattle: full --proved rerun (arm64 macOS + Lima VM rattle-alpine + qemu)
#   host-side helper (re-runs the pipeline and copies artifacts):
scripts/rattle-arm64/prove.sh
#   or the exact run I did, inside the VM:
#   cd /Users/xiaojun/rattle/local/full-rattle
#   ./bin/rattle-run --proved --build-only --name proof_wgpu \
#       /Users/xiaojun/rattle/local/proof-wgpu
#   (my rerun: --proved --build-only, 12 threads, exit 0, 3m36.813s;
#    rebuilt ELF SHA-256 229b0083… identical to the recorded ELF)
# qemu check:
#   limactl shell rattle-alpine -- qemu-x86_64 /path/to/proof_wgpu.bin
#   echo $?    # 0
```

Artifacts: `build/rattle-arm64/proof/` (proved ELF, logs, summary, `src/`,
`SHA256SUMS`), `/Users/xiaojun/rattle/local/proof-wgpu/` (working proof crate +
summary), `/Users/xiaojun/rattle/local/full-rattle/` (full distribution),
`/tmp/rattle-audit-proof.{out,err}` (this audit's rerun logs; guest `/tmp` copy
is separate).

Test count by target after this audit: `src/lib.rs` 14; `copy_oracle` 19;
`copy_range_oracle` 26; `extent_oracle` 7; `format_oracle` 6; `limits_oracle`
15; `phase1_audit` 10; `sampler_tests` 21; `validation_oracle` 21;
`validation_tests` 80 — **219**.
