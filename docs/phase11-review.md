# Phase-11 independent audit — v0.9.0: usage-scope compatibility layer (`src/usage_scope.rs`): `BufferUses` / `TextureUses`, `is_invalid` + depth/stencil override, whole-resource `UsageScope`, smoke/version/docs, fresh stage-1 + Rattle proof

Auditor: independent reviewer (`auditor`), 2026-12-21 15:14 – 16:00 CST.
The auditor did not write `src/`; the files written by the auditor are this report
and `tests/phase11_audit.rs` (15 new root probes), plus the v0.9.0 refresh of
`tests/phase9_audit.rs` / `tests/phase10_audit.rs`. `tests/phase7_audit.rs` and
`tests/phase8_audit.rs` needed no change (their version probes are
version-agnostic). Task: `task-97`.

**Batch (v0.9.0, minor release; one new `src/` module, 36 total):**
`src/usage_scope.rs` ports the first slice of wgpu-core's resource tracking — the
pure usage-scope compatibility rule. It defines the 16 `BufferUses` and 19
`TextureUses` bitflags (same names/bits/`INCLUSIVE`/`EXCLUSIVE`/`KNOWN` as
`wgpu-types`), `is_invalid` (the `any(exclusive) && popcount != 1` rule plus
upstream's seven-combination depth/stencil `valid_ds` override for textures), and
a whole-resource `UsageScope` with deterministic `BTreeMap` state
(`add_buffer`/`add_texture`, `merge`, `query_*`, `*_entries`, `clear`, lengths),
conflict errors carrying `InvalidUse { current_state, new_state }`, and a port
addition rejecting unsupported texture inputs (`TRANSIENT`/`COMPLEX`/`UNKNOWN` and
bits outside `KNOWN`) with `UnsupportedTextureUses`. A v0.9.0 smoke block
accumulates inclusive uses, rejects two exclusive conflicts (state retained) and
clears (sentinels 127/128); `docs/rattle_core.wasm` was rebuilt at 0.9.0 (same
size/schema/presets, new SHA); docs/versioning and the release narrative were
refreshed; stage-1 and a full Rattle `--proved` run were re-made for the new
36-module tree.

**Verdict:** one LOW-severity API/contract defect was found in the new bitflag
API, reported immediately, fixed and re-audited: **F1 — `is_all()` was
`self == KNOWN`, so `TextureUses::from_bits_retain(0x80000 | all()).is_all()`
returned `false` although every known flag is set**, contradicting the method's
doc (“True when every known flag is set”) and bitflags 2.x semantics (`is_all()`
is `contains(all())`; bitflags' own test has `ABC | from_bits_retain(1<<3)` →
true). Only reachable through retained unknown bits, which usage scopes reject as
inputs, so it is not an accept/reject or compatibility bug. The owner changed both
types to `self.contains(Self::KNOWN)` and added the regression test
`is_all_ignores_retained_unknown_bits_like_bitflags_2`; the auditor re-ran the
failing probe (now passes) and a full bitflags differential against
`wgpu_types` 31.0.1 (all 65,536 buffer values, all 2^19 texture states, 3,000
random u32 values with unknown bits) — 0 mismatches. `src/` changed `e3567ce8…` →
`53b190ba…`; the pre-fix stage-1/proof were discarded and the §10 evidence is
from `53b190ba…`.

Everything else passed and matched the pinned upstream source and the module's
documented contract: flag bits/masks/names; exhaustive `is_invalid` over all
65,536 buffer and 524,288 texture states against independent literal-mask oracles;
all seven `valid_ds` combinations and their near-misses; the scope-input gate and
its precedence; directed add/merge/query/clear/error behaviour; merge ordering and
partial-merge semantics; 20,000-step deterministic randomised differential against
an independent model transcribed from the upstream `merge`/`insert` loops (state,
exact error payloads, accessors) — 0 mismatches; owner tests 42/42. Findings
F2–F8 are documented limits / evidence notes / audit-scope notes. Final root
suite: **2031 passed, 0 failed, 4 ignored, 0 warnings = 2,021 unit/integration
across 47 targets + 10 doc-tests** (owner-only 1996 = 1986 + 10; auditor
`phase11_audit` 15, `phase10_audit` 12, `phase9_audit` 8, `phase8_audit` 12,
`phase7_audit` 13).

---

## 1. Snapshot (final)

### 1.1 Core source (`src/` tree `53b190bada1a200f5b6854860a26aeb121bbeff3754038c68f07b0c7748b10b1`, post-F1)

| file | bytes | lines | SHA-256 (first 16) |
|---|---:|---:|---|
| `src/usage_scope.rs` (new; post-F1) | 43376 | 1039 | `c9dda66831460c94` |
| `src/lib.rs` (+ `pub mod usage_scope;`) | 2556 | 77 | `33edf724fe6ff34d` |

`src/` is **38 `.rs` = 36 public modules + `lib.rs` + `tests.rs`** (was 37 = 35 +
2 at v0.8.0); `usage_scope` is module 36. `VERSION` is `0.9.0`; `Cargo.toml` /
`Cargo.lock` root `wgpu-rattle` 0.9.0; `tools/rattle-wasm` is `rattle-wasm` 0.9.0
→ `wgpu-rattle` 0.9.0; `tools/rattle-smoke/src` tree
`077af64ed2c695042d63883bde2312d65618992f6f3bdfec976917658106dd1d`
(`main.rs` 24,036 B / 728 lines / `56af989c95b8e90f`; the v0.9.0 usage-scope block
is in it).

### 1.2 Tests and tools

| file | bytes | lines | SHA-256 (first 16) |
|---|---:|---:|---|
| `tests/usage_scope_tests.rs` (new owner suite, 42 tests) | 67740 | 1821 | `bafca54772564b37` |
| `tests/phase11_audit.rs` (new, auditor, 15 probes) | 75518 | 1689 | `7344f733d3c73dd6` |
| `tests/phase9_audit.rs` (auditor, v0.9.0 refresh) | 22027 | 513 | `ba793857b5d004e1` |
| `tests/phase10_audit.rs` (auditor, version probe made agnostic) | 51422 | 930 | `e820b8cc84ed96f5` |
| `tests/phase8_audit.rs` (unchanged, `39f7222afd78f683`) | 47836 | 820 | `39f7222afd78f683` |
| `tests/phase7_audit.rs` (unchanged, version probe already agnostic) | — | — | — |
| `tools/rattle-smoke/src/main.rs` | 24036 | 728 | `56af989c95b8e90f` |
| `tools/rattle-wasm/Cargo.toml` (0.9.0) | 662 | 28 | `bb1e15f68a9736f2` |
| `tools/rattle-wasm/Cargo.lock` (0.9.0) | 242 | 14 | `d400a47094d0990a` |

Owner suite: 42 tests — 41 originally, plus F1's
`is_all_ignores_retained_unknown_bits_like_bitflags_2`. It uses `wgpu_types`
31.0.1 (dev-dependency) as a differential oracle for flags/masks/`is_invalid` and
an independent reference function for the exhaustive scans.

### 1.3 Wasm and docs (final; details in §9)

| file | bytes | lines | SHA-256 (first 16) |
|---|---:|---:|---|
| `docs/rattle_core.wasm` (v0.9.0) | **905608** | — | **`90a2f040208c3bde…`** |
| `docs/wgsl-lab.js` | 102962 | 2344 | cb978bacec5e07ad |
| `docs/wgsl-lab.html` | 25579 | 411 | 3db6d55ff5152f1c |
| `docs/wgsl-lab.css` | 74659 | 4056 | 98ad50bc18af740f |
| `docs/wgsl-lab.md` | 36990 | 560 | f311448c8b381936 |
| `tools/rattle-wasm/README.md` | 4473 | 90 | 81978ac5b6209201 |
| `docs/versioning.md` (v0.9.0 entry) | 2905 | 50 | `530ca6485deaecfa` |
| `README.md` | 151445 | 600 | 1505b1fe76fc3bd6 |
| `README.zh-CN.md` | 147868 | 611 | 285c34d15d79db53 |
| `docs/index.html` | 139736 | 1602 | 76a2e08e900e7c84 |
| `docs/demo.md` | 86566 | 1317 | e920d281afb2df1f |
| `docs/local-rattle-arm64.md` | 143334 | 1888 | 18f831e7b5085d5a |
| `docs/screenshot.png` | 1323857 | — | 774f20103c411ab5 |

Wasm SHA-256: `90a2f040208c3bde9c7f44d89aed7ecb28d5548dac27d56a57eec3e19a092564`
(905,608 B — byte size unchanged from v0.8.0 because the wasm report schema, 10
presets and `tools/rattle-wasm` sources are unchanged; only the embedded
`wgpu-rattle` version string became `0.9.0`). Docs hashes are re-read after the
v0.9.0 refresh.

---

## 2. Scope and method

* Read `src/usage_scope.rs` in full (header rules/deviations/API, flag tables,
  masks, `is_invalid`, `is_supported_scope_input`, error types, `UsageScope`) and
  the pinned upstream sources: `/tmp/wgpu-src/wgpu-types__src__buffer.rs`
  (`BufferUses` ~124-166), `/tmp/wgpu-src/wgpu-types__src__texture.rs`
  (`TextureUses` ~223-277), `/tmp/track-test.rs` (`ResourceUses` default
  `is_invalid`, `InvalidUse`, error constructors, `UsageScope` merge order),
  `/tmp/track-buffer.rs` (`BufferUsageScope`, `insert_or_merge`, `merge`),
  `/tmp/track-texture.rs` (`impl ResourceUses for TextureUses` with `valid_ds`,
  `TextureUsageScope`, `merge`) and `/tmp/track-metadata.rs` (`owned_indices`).
* Wrote an independent 15-probe suite, `tests/phase11_audit.rs`, from **literal
  copies of the upstream flag bits/masks** and independent predicates/models —
  not from `src/usage_scope.rs` constants. Oracles in the test: literal masks
  `BUF_INCLUSIVE=0xB2F5`, `BUF_EXCLUSIVE=0x090A`, `TEX_INCLUSIVE=0x0554`,
  `TEX_EXCLUSIVE=0x382A`, the seven literal `valid_ds` masks
  (`0x280, 0x180, 0x240, 0x190, 0x250, 0x40190, 0x20250`), and a `Model` scope
  transcribed from upstream `merge`/`insert` (union, conflict, `current_state`/
  `new_state`, buffers-then-textures ascending, partial merge, documented
  whole-resource totalization).
* Directed probes for add/merge/query/clear/accessors; exhaustive scans of
  `is_invalid` (all 65,536 buffer values, all 524,288 texture values) and of the
  texture input gate; bitflags API differential against `wgpu_types` 31.0.1;
  a 20,000-step deterministic randomised differential against the model.
* Ran the owner suite (42 tests), the full root suite, the wasm crate tests and
  the browser check after the wasm/docs refresh; verified the stage-1 and proof
  evidence (hashes, checksums, qemu runs, proof-crate regeneration, theorem and
  symbol counts) — §10.
* Audited the refreshed docs for version/test/module/wasm/proof numbers and links
  — §9/§11. The auditor did not modify `src/`, wasm, labs or docs other than this
  report and the test files.

---

## 3. Flags, masks and bit positions (probe `buffer_flag_table_and_masks_probe`, `texture_flag_table_and_masks_probe`)

**`BufferUses` — 16 flags, bits 0..15 (`u16`, all 16 bits known):**

| bit | name | bit | name |
|---:|---|---:|---|
| 0 | MAP_READ | 8 | STORAGE_READ_WRITE |
| 1 | MAP_WRITE | 9 | INDIRECT |
| 2 | COPY_SRC | 10 | QUERY_RESOLVE |
| 3 | COPY_DST | 11 | ACCELERATION_STRUCTURE_SCRATCH |
| 4 | INDEX | 12 | BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT |
| 5 | VERTEX | 13 | TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT |
| 6 | UNIFORM | 14 | ACCELERATION_STRUCTURE_QUERY |
| 7 | STORAGE_READ_ONLY | 15 | RAY_TRACING_PIPELINE_SHADER_DATA |

* `INCLUSIVE` bits = `0xB2F5` = MAP_READ | COPY_SRC | INDEX | VERTEX | UNIFORM |
  STORAGE_READ_ONLY | INDIRECT | BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT |
  TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT | RAY_TRACING_PIPELINE_SHADER_DATA.
* `EXCLUSIVE` bits = `0x090A` = MAP_WRITE | COPY_DST | STORAGE_READ_WRITE |
  ACCELERATION_STRUCTURE_SCRATCH. Masks are disjoint (`0xB2F5 & 0x090A == 0`);
  union `0xBBFF`.
* `KNOWN` = `0xFFFF` = `all()`; every u16 value is a known `BufferUses` value.
* **Neither mask:** `QUERY_RESOLVE` (bit 10) and `ACCELERATION_STRUCTURE_QUERY`
  (bit 14) — `0xFFFF & !(INCLUSIVE|EXCLUSIVE) == 0x4400`, exactly the two upstream
  bits. They behave as ordinary non-exclusive bits (see §4/§6).

**`TextureUses` — 19 flags, bits 0..18 (`u32`):**

| bit | name | bit | name |
|---:|---|---:|---|
| 0 | UNINITIALIZED | 10 | STORAGE_READ_ONLY |
| 1 | PRESENT | 11 | STORAGE_WRITE_ONLY |
| 2 | COPY_SRC | 12 | STORAGE_READ_WRITE |
| 3 | COPY_DST | 13 | STORAGE_ATOMIC |
| 4 | RESOURCE | 14 | TRANSIENT |
| 5 | COLOR_TARGET | 15 | COMPLEX |
| 6 | DEPTH_READ | 16 | UNKNOWN |
| 7 | DEPTH_WRITE | 17 | DEPTH_SAMPLED |
| 8 | STENCIL_READ | 18 | STENCIL_SAMPLED |
| 9 | STENCIL_WRITE | | |

* `INCLUSIVE` bits = `0x0554` = COPY_SRC | RESOURCE | DEPTH_READ | STENCIL_READ |
  STORAGE_READ_ONLY; `EXCLUSIVE` bits = `0x382A` = PRESENT | COPY_DST |
  COLOR_TARGET | STORAGE_WRITE_ONLY | STORAGE_READ_WRITE | STORAGE_ATOMIC
  (disjoint; union `0x3D7E`). Note, as upstream: `STORAGE_READ_ONLY` is *not* in
  `EXCLUSIVE` despite its doc comment; `DEPTH_WRITE`/`STENCIL_WRITE` are in
  neither mask.
* `KNOWN` = `0x7FFFF` = `all()`; `from_bits` accepts exactly bits 0..18.
* **Neither mask (8 flags):** UNINITIALIZED, DEPTH_WRITE, STENCIL_WRITE,
  TRANSIENT, COMPLEX, UNKNOWN, DEPTH_SAMPLED, STENCIL_SAMPLED —
  `0x7FFFF & !(INCLUSIVE|EXCLUSIVE) == 0x7C281`.
* `SCOPE_UNSUPPORTED` = `0x1C000` = TRANSIENT | COMPLEX | UNKNOWN (port addition;
  see §5).

Both types also match `wgpu_types 31.0.1` bit-for-bit in the differential probe
(§7): bits, masks, `all()`, `empty()`, `from_bits`, `from_bits_truncate`,
`from_bits_retain`, `is_empty`, `is_all`, `contains`, `intersects`, `complement`,
`union`, `intersection`, `difference`.

---

## 4. `is_invalid` — exhaustive oracle comparison (probes `buffer_is_invalid_exhaustive_probe`, `texture_is_invalid_exhaustive_probe`)

**Buffer rule** (`track/mod.rs` default): `(bits & 0x090A) != 0 && popcount != 1`.
All **65,536** u16 values match the literal-mask oracle (also `any_exclusive()`
matches `(bits & 0x090A) != 0`); **61,436** are invalid, 4,100 valid (the 4 single
exclusive flags + all 4,096 subsets of the 12 non-exclusive bits). Directed
cases: `INCLUSIVE` valid; `EXCLUSIVE` invalid; empty valid; a single exclusive
(`MAP_WRITE`, `COPY_DST`) valid; `MAP_READ|MAP_WRITE`/`MAP_WRITE|COPY_DST`/
`COPY_DST|VERTEX` invalid; inclusive unions valid; `QUERY_RESOLVE` and
`ACCELERATION_STRUCTURE_QUERY` alone and together valid, with `UNIFORM` valid,
with `COPY_DST`/`MAP_WRITE` invalid.

**Texture rule** (`track/texture.rs`): base rule **plus**
`intersects(DEPTH_WRITE | STENCIL_WRITE) && popcount != 1 && !valid_ds.contains(self)`.
All **524,288** 19-bit values match the independent literal-mask oracle
(`tex_invalid_exhaustive_probe`); **522,225** invalid — base-only 129,018,
override-only 6,135, both 387,072 — 2,063 valid. Directed:

* the seven `valid_ds` masks are valid and can be accumulated from valid
  intermediates: `DEPTH_WRITE → STENCIL_WRITE`; `DEPTH_WRITE → STENCIL_READ`;
  `STENCIL_WRITE → DEPTH_READ`; `DEPTH_WRITE → STENCIL_READ → RESOURCE`;
  `STENCIL_WRITE → DEPTH_READ → RESOURCE`;
  `DEPTH_WRITE → STENCIL_READ → RESOURCE → STENCIL_SAMPLED`;
  `STENCIL_WRITE → DEPTH_READ → RESOURCE → DEPTH_SAMPLED`. (The 3-/4-bit combos
  cannot be accumulated in a different order — e.g. `DEPTH_WRITE` then
  `RESOURCE` is already invalid; that is upstream's rule, and the probe pins it.)
* near-misses invalid: `DEPTH_WRITE|RESOURCE`, `STENCIL_WRITE|RESOURCE`,
  `DEPTH_WRITE|DEPTH_READ`, `STENCIL_WRITE|STENCIL_READ`,
  `DEPTH_WRITE|STENCIL_SAMPLED`, `STENCIL_WRITE|DEPTH_SAMPLED`,
  `DEPTH_WRITE|DEPTH_SAMPLED`, `STENCIL_WRITE|STENCIL_SAMPLED`,
  `DEPTH_WRITE|STENCIL_WRITE|RESOURCE`,
  `DEPTH_WRITE|STENCIL_READ|STENCIL_SAMPLED` (wrong sampled flag).
* base rule: `INCLUSIVE` valid, `EXCLUSIVE` invalid, single exclusive
  (`COLOR_TARGET`, `PRESENT`) valid, `COLOR_TARGET|RESOURCE` /
  `COPY_DST|RESOURCE` / `STORAGE_READ_ONLY|STORAGE_WRITE_ONLY` invalid,
  `STORAGE_READ_ONLY|RESOURCE` valid, `DEPTH_READ|RESOURCE` valid.
* tracker/sentinel flags are not compatibility conflicts by themselves:
  `UNINITIALIZED`, `TRANSIENT`, `COMPLEX`, `UNKNOWN`, `DEPTH_SAMPLED`,
  `STENCIL_SAMPLED` alone are all valid; `UNINITIALIZED|RESOURCE` valid,
  `UNINITIALIZED|COLOR_TARGET` invalid; `DEPTH_SAMPLED|STENCIL_SAMPLED` valid;
  `DEPTH_SAMPLED|RESOURCE` valid; `DEPTH_SAMPLED|DEPTH_WRITE` invalid.
* unknown bits: the predicate does **not** reject bits outside `KNOWN` (documented)
  and counts them in the popcount: `1<<19` alone is not invalid,
  `(1<<19)|COPY_DST` and `(1<<19)|DEPTH_WRITE` are. Scope inputs reject unknown
  bits before the compatibility check (§5).

---

## 5. Scope input gate (port addition) and precedence (probe `scope_input_gate_probe`)

Upstream usage scopes rely on a caller invariant (`insert` `strict_assert!`s that
an input state is not already invalid); this port validates inputs itself. The
documented rules are verified exhaustively:

* **Buffers:** `BufferUses` is a `u16` with all 16 bits defined, so every value is
  a supported scope input (`is_supported_scope_input() == true` for all 65,536;
  `from_bits` always `Some`). Buffer errors are always conflict errors.
* **Textures:** supported iff `(bits & !0x7FFFF) == 0 && (bits & 0x1C000) == 0`
  (`TRANSIENT | COMPLEX | UNKNOWN` rejected). Exhaustive over all 2^19 known-bit
  states matches the predicate; unknown bits `1<<19`, `1<<20`, `1<<31`, `0x80000`,
  `0xFFFFFFFF` are rejected (`from_bits` → `None`; `from_bits_retain` keeps them,
  `unknown_bits()`/`contains_unknown_bits()` expose them, `from_bits_truncate`
  masks to `KNOWN`).
* **Rejected even though `is_invalid()` is false:** `TRANSIENT`, `COMPLEX`,
  `UNKNOWN` (and unions with valid flags); they yield
  `ResourceUsageCompatibilityError::UnsupportedTextureUses { texture_id, uses }`
  with `uses` exactly as supplied, `resource_kind() == Texture`,
  `resource_id() == texture_id`, `is_unsupported() == true`,
  `is_conflict() == false`, and no state change (existing tracked state retained,
  no entry created when untracked). This includes `TRANSIENT|RESOURCE`,
  `COMPLEX|DEPTH_WRITE`, `UNKNOWN|DEPTH_READ`, `from_bits_retain(1<<19)`,
  `from_bits_retain(1<<31)`, `0x80000|RESOURCE`.
* **Accepted:** `UNINITIALIZED`, `DEPTH_SAMPLED`, `STENCIL_SAMPLED`,
  `DEPTH_WRITE`, `STENCIL_WRITE`, `PRESENT`, `COLOR_TARGET`, `STORAGE_ATOMIC`,
  `INCLUSIVE`, `EXCLUSIVE`, `UNINITIALIZED|RESOURCE`,
  `DEPTH_WRITE|RESOURCE`, `DEPTH_WRITE|STENCIL_WRITE` (supported inputs; their
  compatibility is decided separately).
* **Precedence:** input support is checked **before** compatibility:
  `EXCLUSIVE` alone is a supported input and yields a `Texture` *conflict*
  (current empty, new `EXCLUSIVE`), not `UnsupportedTextureUses`; a value that is
  both invalid and unsupported (`TRANSIENT|COLOR_TARGET`) yields
  `UnsupportedTextureUses`; on an already-tracked texture an unsupported value
  never changes the stored state. Invalid-only inputs (`DEPTH_WRITE|RESOURCE`,
  `EXCLUSIVE`) yield `Texture` conflict with `current_state = empty()` when
  untracked (totalized initial invalid state — port deviation, documented).

---

## 6. `UsageScope` behaviour (probes `buffer_scope_add_rules_probe`, `texture_scope_add_rules_probe`, `texture_depth_stencil_valid_ds_probe`, `scope_merge_order_and_partial_probe`, `scope_clear_queries_accessors_probe`)

### 6.1 Add / conflict / state

* Inclusive accumulation: `UNIFORM` then `VERTEX` → `UNIFORM|VERTEX`; textures
  `RESOURCE` then `DEPTH_READ` → union; state is the exact union.
* Conflict: adding `COPY_DST` to `UNIFORM|VERTEX` → `Buffer { buffer_id,
  invalid_use: InvalidUse { current_state: UNIFORM|VERTEX, new_state: COPY_DST } }`;
  state unchanged. Adding `COLOR_TARGET` to `RESOURCE|DEPTH_READ` → the
  `Texture` equivalent; state unchanged.
* `InvalidUse::exclusive_uses()` = `(current | new) & EXCLUSIVE` (verified for
  both kinds; e.g. current `UNIFORM|VERTEX` + new `COPY_DST` → `COPY_DST`;
  current `MAP_WRITE` + new `UNIFORM` → `MAP_WRITE`; texture depth/stencil
  conflicts without exclusive flags → empty; `COLOR_TARGET` conflicts →
  `COLOR_TARGET`).
* Same exclusive twice is valid (`MAP_WRITE` twice; `COLOR_TARGET` twice); a
  different exclusive conflicts (`MAP_WRITE` + `COPY_DST`; `COLOR_TARGET` +
  `STORAGE_ATOMIC`).
* Exclusive then inclusive conflicts; the error's `current_state` is the
  exclusive state, `new_state` the inclusive state.
* **Untracked + invalid first use** → conflict with `current_state == empty()`
  (`COPY_DST|VERTEX` buffer; `DEPTH_WRITE|RESOURCE` texture); query stays `None`,
  no entry, `is_empty()` — the documented totalization of upstream's
  `strict_assert!`. A single exclusive or `INCLUSIVE` is a valid first use; a
  combination of two exclusive flags is not.
* Empty use is accepted and tracks the resource with an empty state
  (`query == Some(empty)`, `len` counts it — upstream `insert` marks it owned);
  a later use unions from empty. Empty buffer then `UNIFORM`; empty texture then
  `UNINITIALIZED`, `RESOURCE`, `DEPTH_SAMPLED`, `STENCIL_SAMPLED`.
* Neither-mask buffer flags: `QUERY_RESOLVE` + `ACCELERATION_STRUCTURE_QUERY` +
  `UNIFORM` valid union; adding `COPY_DST` conflicts with current/new payload.
* Buffer/texture ids are independent namespaces (same id in both maps).

### 6.2 Texture depth/stencil chains

* All seven `valid_ds` states can be built from valid intermediates (see §4) and
  are accepted as a single input too.
* Adding another bit to a `valid_ds` state conflicts with the *previous* state as
  `current_state` (e.g. `DEPTH_WRITE|STENCIL_WRITE` + `RESOURCE`); no exclusive
  bit is involved → `exclusive_uses() == empty()`.
* `DEPTH_WRITE → STENCIL_READ → RESOURCE → STENCIL_SAMPLED` is valid; adding
  `DEPTH_SAMPLED` to it conflicts (the wrong sampled flag). `DEPTH_READ|RESOURCE`
  plus `STENCIL_READ`, `DEPTH_SAMPLED`, `STENCIL_SAMPLED` accumulates validly.
* Direct near-miss combinations on an untracked texture are conflicts with
  `current_state = empty()`, scope untouched (the eight masks listed in §4).

### 6.3 Merge: order, payloads, partial merge

`merge(&other)` = each buffer in ascending id order then each texture in ascending
id order, exactly `add_buffer`/`add_texture`; the first conflict returns and the
merge is **not** transactional (upstream's `?` loop):

* dest buffers 10=`UNIFORM`, 20=`VERTEX`, textures 10=`RESOURCE`,
  20=`DEPTH_READ`; other buffers 20=`COPY_DST`, 30=`UNIFORM`, textures
  10=`COLOR_TARGET`, 30=`RESOURCE` → error at buffer 20
  (`current=V`/`new=COPY_DST`); buffer 10 merged (with itself), 30 not inserted,
  textures untouched.
* Buffer conflict wins over a texture conflict even when the texture id is lower:
  dest buf 5 `UNIFORM` + tex 1 `RESOURCE`; other buf 5 `COPY_DST` + tex 1
  `COLOR_TARGET` → **Buffer** error id 5; tex 1 unchanged. (Buffers before
  textures.)
* Buffer merge succeeds then a texture conflict: dest buf 1 `UNIFORM` → union
  with other's `VERTEX`, buf 2 inserted; tex 1 conflict → both buffer merges
  remain, tex 1 unchanged.
* Textures ascending: dest tex 1/9 `RESOURCE`; other tex 1 `DEPTH_READ` (union
  ok), tex 9 `COLOR_TARGET` (conflict), tex 20 `RESOURCE` → error at 9; tex 1
  merged, tex 9 unchanged, tex 20 absent.
* Lowest conflicting buffer wins among several (7 before 9). Merging fresh
  entries inserts them with full state; merging the same scope again is
  idempotent; merging an empty scope is a no-op; merging into an empty scope
  copies; self-merge via clone is valid for a single exclusive state and textures.
* A merge forming a valid `valid_ds` union (`DEPTH_WRITE` + `STENCIL_WRITE`) is
  accepted; a merge forming `DEPTH_WRITE|RESOURCE` reports a Texture conflict with
  empty `exclusive_uses` and current/new.
* Merge errors carry `current_state` = destination state before that entry and
  `new_state` = incoming state; earlier entries stay merged; later ones not
  visited.

### 6.4 Queries, entries, clear, errors, traits

* `buffer_entries()`/`texture_entries()` return `(id, state)` in ascending id
  order; `buffer_len`/`texture_len`/`len`/`is_empty` agree with the maps; queries
  return `None` for untracked ids and `Some(state)` for tracked ones (including
  an empty state). `clear()` empties both maps and resets lengths; the scope is
  reusable; `UsageScope::default() == new()`.
* `Clone` is an independent deep copy; `Eq`/`Debug` behave; mutating the original
  after cloning does not change the clone.
* Error payloads: `Buffer { buffer_id, invalid_use }`,
  `Texture { texture_id, invalid_use }`, `UnsupportedTextureUses { texture_id,
  uses }`; accessors `resource_kind()`, `resource_id()`, `is_conflict()`,
  `is_unsupported()`; `ResourceKind::{Buffer, Texture}`; `InvalidUse` public
  fields; `exclusive_uses()`; errors are `Clone`/`Copy`/`Eq`/`Debug`.
* The `UsageScope` struct is `Clone/Debug/Default/PartialEq/Eq`; no closures /
  iterators / sorting / `unwrap` / `expect` / `panic!` appear in the validation
  paths (grep), as the header claims.

---

## 7. Differential oracles and randomised model (probes `scope_randomised_model_differential_probe`, `bitflags_differential_vs_wgpu_types_probe`, `bitflags_api_probe`, `bitflags_is_all_unknown_bits_probe`)

* **Independent model (textual transcription of upstream `merge` / `insert`):**
  `BTreeMap<u64,u16>` / `BTreeMap<u64,u32>`; add = union, reject when the union is
  invalid (`current` = existing state or empty; `new` = supplied); texture
  unsupported-input check first; merge = buffers ascending then textures
  ascending with `?`. The auditor's model does **not** share `src/usage_scope.rs`
  constants: it uses the literal mask/valid_ds tables and its own
  `upstream_texture_scope_input_ok`.
* **20,000-step deterministic run** (xorshift64, fixed seed) mixing
  `add_buffer` / `add_texture` (random u16 / 19-bit + deliberately invalid,
  valid_ds, unsupported, unknown-bit and mask values; ids 0..5), merges of
  freshly built random scopes (valid + conflicting), clone/self-merge, and
  `clear`. After **every** step: buffer/texture entries (order + bits),
  `query_buffer`/`query_texture` for all ids, lengths, `is_empty`, and the exact
  error variant/payload/accessors were compared to the model — **0 mismatches**;
  both successes and failures and merges occurred (asserted). This covers the
  `InvalidUse` current/new fields, partial merge, unsupported precedence and
  depth/stencil unions over many combinations beyond the directed cases above.
* **Owner tests** (42/42 pass) include exhaustive `is_invalid` scans against
  `wgpu_types`, the flag/mask tables, the depth/stencil table, add/merge/order
  cases and the F1 regression.
* **bitflags differential vs `wgpu_types` 31.0.1** (after F1): exhaustive all
  65,536 buffer values and all 2^19 texture values + 3,000 random u32 values
  (with retained unknown bits), comparing bits/`is_empty`/`is_all`/`contains`/
  `intersects`/`complement`/`union`/`intersection`/`difference`/`from_bits`/
  `from_bits_truncate` — 0 mismatches. This is the probe that found F1 before
  the fix.

---

## 8. F1 — LOW API/contract defect (found → fixed → re-audited)

* **Found:** `TextureUses::is_all()` (and `BufferUses::is_all()`) was implemented
  `self == Self::KNOWN`. `TextureUses::from_bits_retain(0x80000 | TextureUses::all().bits())`
  has every known flag set and retains an unknown bit; `is_all()` returned
  `false`, while (a) its own doc says “True when every known flag is set”, and
  (b) bitflags 2.x defines `is_all()` as `contains(all())` and explicitly returns
  true for `ABC | from_bits_retain(1<<3)` (`bitflags-2.13.2/src/tests/is_all.rs`).
  `unknown_bits() == 0x80000` and `contains(all()) == true` were already correct.
  Only reachable through `from_bits_retain` / the public tuple field with unknown
  bits; usage scopes reject unknown bits as inputs (`is_supported_scope_input`),
  so this is **not** an accept/reject, `is_invalid`, or scope-state bug — a
  bitflag-API contract mismatch. Reported to the lead at ~15:20 CST; the owner
  accepted it and fixed `src/usage_scope.rs`.
* **Fix:** both `is_all` implementations are now
  `self.contains(Self::KNOWN)` (masks to known flags; unknown retained bits no
  longer flip the answer). Owner regression test
  `is_all_ignores_retained_unknown_bits_like_bitflags_2` added
  (`tests/usage_scope_tests.rs` 41 → 42 tests). `src/` `e3567ce8…` → `53b190ba…`
  (`usage_scope.rs` 43,376 B / 1,039 lines after the fix).
* **Re-audited:** the originally failing probe
  `bitflags_is_all_unknown_bits_probe` now passes (`all | 1<<19` → `is_all()`
  true; partial / unknown-only → false); the full bitflags differential vs
  `wgpu_types` passes (0 mismatches, §7). F1 is closed. The pre-fix stage-1
  (151 s, `e3567ce8…`) and proof attempt were discarded; §10 is built from
  `53b190ba…`.

---

## 9. Wasm / lab / version and docs (v0.9.0)

* **`docs/rattle_core.wasm`**: rebuilt for v0.9.0 (first from `src/` `e3567ce8…`
  before F1; the F1-only change is in `usage_scope`, which the wasm crate does
  not reference, so rebuilding from the final `53b190ba…` tree reproduces the
  same SHA — the shipped file, mtime 15:28:43, has SHA `90a2f040…`; the embedded
  version and SHA changed, the byte size did not):
  **905,608 B**, SHA-256
  `90a2f040208c3bde9c7f44d89aed7ecb28d5548dac27d56a57eec3e19a092564` (was
  `8f58dd32…` in v0.8.0), embeds **`0.9.0`**. The auditor re-ran the wasm ABI
  probe (magic, no imports, no custom sections, exports, Rust pipeline strings,
  directive report strings, embedded current VERSION) — pass.
* **Compiler Lab unchanged in shape:** `docs/wgsl-lab.js` still has the same
  **10 presets** (`particles`, `textured`, `switch`, `overrides`, `directives`,
  `directive-gating`, `parse-error`, `semantic-error`, `validate-error`,
  `roundtrip-drift`), 7 stages, same report schema; only the version fallback
  string and page version labels changed to 0.9.0. `tools/rattle-wasm` remains
  **12 Cargo tests**; `browser_check.py` **250 checks**; docs say so.
* `tools/rattle-wasm/Cargo.toml`/`Cargo.lock` are `rattle-wasm` 0.9.0 →
  `wgpu-rattle` 0.9.0; `tools/rattle-wasm/README.md` and `docs/wgsl-lab.md` carry
  the new wasm size/SHA/version, 12 tests, 250 checks, 10 presets, and the
  “36 modules incl. usage_scope / 905,608 B unchanged” note.
* `docs/versioning.md` (2,905 B / 50 lines / `530ca648…`): adds **v0.9.0** —
  “usage-scope compatibility validation (`src/usage_scope.rs`): `BufferUses` /
  `TextureUses` flags, whole-resource usage accumulation and conflict detection
  following wgpu-core's `any(exclusive) XOR one(exclusive)` rule; new functional
  validation layer.” Previous series entries (v0.8.0 …) and the policy are kept.
* README / README.zh-CN / docs/index.html / docs/demo.md / docs/local-rattle-arm64.md
  / docs/screenshot.png were refreshed to **0.9.0**: 36 modules, 38 `src/*.rs`,
  2031 tests (2020 unit/integration + 10 doc-tests, 47 targets), the new stage-1
  and proof numbers (§10), the usage-scope feature, the phase-11 audit summary
  (F1), the new wasm SHA, and the 12/250/10 wasm counts. §11.1 records the
  audited bytes; the auditor grepped the docs for placeholder tokens (none), for
  the current numbers (consistent with suite/artifacts) and for old current-
  evidence numbers (only in historical/release-history/archive contexts).
* `docs/screenshot.png` (1,323,857 B / 1440×2600 / `774f20103c411ab5`; recaptured 2026-12-21 for v0.9.0 per demo.md, showing the usage-scope release banner and refreshed 2031-test stats).

### 9.1 Transient state during the batch

The first 15:13 stage-1 (151 s) and the first v0.9.0 wasm/docs refresh were for
`src/` `e3567ce8…` (151 s build: wgpu 143 s, smoke 3 s; smoke ELF 4,799,616 B /
`77a8e52e…` / BuildID `21999561b779e134`, qemu exit 0 — verified by the auditor
at 15:19). After the F1 fix (`53b190ba…`) the lead rebuilt stage-1 and the proof;
those earlier artifacts are **not accepted** and are marked stale in
`proof/README.txt` / local-rattle. The wasm is unchanged by F1: the wasm crate
does not reference `usage_scope`, rebuilding after the fix (mtime 15:28:43)
reproduces the same SHA `90a2f040…`, and `wgsl-lab.md` / the wasm README say so.

---

## 10. Evidence: fresh stage-1 build and full Rattle `--proved` for v0.9.0 (post-F1 `53b190ba…`)

The batch adds a module and changes the smoke, so stage-1 and the full proof were
re-made. The accepted evidence is from `src/`
`53b190bada1a200f5b6854860a26aeb121bbeff3754038c68f07b0c7748b10b1` + smoke
`077af64e…`.

### 10.1 Stage 1 (native arm64 → x86-64 Linux ELF)

* `build/rattle-arm64/summary.txt`: date 2026-12-21T07:21:14Z (= 15:21:14 CST);
  src `53b190ba…`; smoke `077af64e…`; `wgpu_rattle` steps **4 built**
  (interface 16 s, object 58 s, `--tests` interface 15 s, `--tests` object 57 s =
  146 s); smoke steps **3 built** (interface 1 s, object 1 s, link 3 s = 5 s);
  **total wall time 154 s**; 31 artifacts.
* `build/rattle-arm64/SHA256SUMS`: **31 entries, 31/31 OK**.
* smoke ELF: **4,799,616 B**, SHA-256
  `d2feec7b09170d093b0a862217d6e4ad6f3a20b9d804489a4a0108ab9b2c4f09`, BuildID
  `438500924fc59662` (xxHash), x86-64 static-pie. Ran under qemu: **exit 0**
  (`run-linux.sh`; the auditor ran it at 15:24 CST).
* smoke source: `tools/rattle-smoke/src/main.rs` 24,036 B / 728 lines
  (`56af989c…`); the v0.9.0 block adds `UsageScope::new()`, buffer
  `UNIFORM|VERTEX` + texture `RESOURCE|DEPTH_READ` accumulation and query, two
  conflict negatives (`COPY_DST`, `COLOR_TARGET`) with state-retained checks,
  `clear()` and the 127/128 failure sentinels (127 = unexpected positive result,
  128 = missing expected conflict — verified by reading the block; the binary
  exits 0, so the sentinels were not hit).
* The earlier 15:13 build (151 s; `e3567ce8…`; wgpu 143 s [15/56/15/57], smoke
  3 s; smoke ELF 4,799,616 B / `77a8e52e…` / BuildID `21999561b779e134`, qemu
  exit 0 — the auditor verified it at 15:19) is **pre-F1 and not accepted**;
  `proof/README.txt` and local-rattle mark it stale.

### 10.2 Proof crate regeneration (auditor check)

* proof crate: **37 `.rs` files** = 36 modules + generated `main.rs`; tree hash
  **`a7d6cd90afb16c63140b64477c5d33bafdb4ba456241ec1e5cb3658cdb2db27e`**;
  `main.rs` **26,087 B** (`16dd0697…`); generated from `src/` `53b190ba…` minus
  `lib.rs`/`tests.rs` + smoke `077af64e…`.
* The auditor regenerated the crate independently into `/tmp/p11-proof-src` with
  the `prove.sh` generator from the current `src/` + smoke main: 37 files,
  `main.rs` 26,087 B, tree hash `a7d6cd90…` — identical to the tree in
  `/Users/xiaojun/rattle/local/proof-wgpu/src` and to the prove log
  (`generated 37 Rust files … tree hash a7d6cd90…`).
* Rules checked: proof `src/` = 36 modules + main (no `lib.rs`/`tests.rs`, no
  `#[cfg(test)] mod tests;`), smoke leading `//!` lines stripped, `use
  wgpu_rattle::` → `use crate::`. The pre-F1 fixed `e3567ce8…` proof crate was
  37 files with tree `8fc7c7ed…` / main 26,087 B (stale, not accepted).

### 10.3 Full Rattle `--proved`

* command: `rattle-run --proved --build-only --threads 2` on the single-crate proof
  (36 modules + smoke main), in the arm64 Alpine Lima VM under qemu-x86_64;
  upstream commit `3237c1496…`, proof date **2026-12-21T07:23:55Z** (= 15:23:55 CST).
* **exit 0**, wall time `real 21m32.154s / user 41m47.704s / sys 0m25.547s`,
  **1292 s**.
* proof ELF: **2,434,704 B**, SHA-256
  `870732245d65eecc94c0fe193f817bd845d56ceaa72f656c6d69d9c218198676`,
  BuildID `bc2cdf68fe6ef467` (xxHash), x86-64 static-pie; re-ran under qemu at
  15:47 CST → **exit 0**.
* `proof/SHA256SUMS`: **262 entries, 262/262 OK**; §10.2 crate hash
  `a7d6cd90…`, `main.rs` 26,087 B.
* theorem/guest numbers (read from the VM cache
  `/home/xiaojun.guest/.cache/rattleup/proof_wgpu-aaa8a771a68147d1/` by the
  auditor via ssh): `proof_wgpu.theorem` **299,055,555 B**, SHA-256
  `df2cfb20bef97083288534043646d0fd825edd32e0c26d1dfed06ed5e814dd56`;
  `proof_wgpu.rtb` **6,826,511 B**, SHA-256
  `1c070892617ebae09b01d9b2ef415ff34d5c97f0fd6a4dc6c2de22be6aff16b8`;
  `proof_wgpu.rtg` **1,862,423 B**, SHA-256
  `aac06ba2c710cda0c327975d072e501e72c2966ca0cbb53ee6b24a33fed11cc7`;
  the verdict `proof_wgpu.verdict` is byte-identical to `proof_wgpu.bin` (same
  SHA-256).
* Reachability (`nm` on the proved ELF): **999 `proof_wgpu::` symbols** excluding
  `proof_wgpu::main` and `proof_wgpu::main.thunk` (1,001 raw lines; 997 unique
  names; v0.8.0 had 994 by the same raw-minus-main count) — `wgsl_semantics` 187,
  `wgsl_lower` 149, `wgsl_const_eval` 128, `naga_validate` 100, `wgsl_parser` 90,
  `wgsl_emit` 87, `wgsl_interface` 48, `wgsl_lexer` 45, `naga_ir` 34 (docs quote
  32 = unique names), `wgsl_pipeline` 10, **`usage_scope` 5** (`is_invalid`,
  `add_buffer`, `add_texture`, `clear`, `new`), `pipeline` 14, `format` 13,
  `bind_group`/`bind_group_resource` 13 each, `pass` 10, … **partial**: the smoke
  now also executes the usage-scope positive accumulation + queries + the two
  conflict negatives (state retained) + `clear` under qemu (plus the earlier
  pipeline/switch/directive blocks); most usage-scope edge cases (depth/stencil
  `valid_ds`, merge order/partial merge, unsupported-input gate, error payloads)
  are theorem-only — compiled and named in the theorem, not executed by qemu.
* The proof is from the final `53b190ba…` tree (after F1); the 15:13 stage-1 and
  15:15 proof attempt from `e3567ce8…` are stale and not accepted.

---

## 11. Tests and coverage

### 11.1 Final docs snapshot

Final docs snapshot (hashes re-read after the v0.9.0 refresh; no placeholder tokens remain in any of these files):

* `README.md` — **151,445 B / 600 lines / `1505b1fe76fc3bd6…`**: v0.9.0 (2026-12-21),
  usage-scope feature (16/19 flags, `is_invalid` + valid_ds, whole-resource
  `UsageScope`, documented whole-resource limits); **36 modules / 38 `src/*.rs`**;
  **2031 passed / 0 failed / 4 ignored**, 2,021 unit/integration across 47 targets
  + 10 doc-tests, 46 integration files, test mix 14 + 69 + **1,766** + **172** + 10;
  stage-1 **154 s** (`src/` `53b190ba…`, smoke `077af64e…`, smoke ELF 4,799,616 B /
  `d2feec7b…` / BuildID `438500924fc59662`); proof **1292 s** (wall 21m32.154s),
  ELF **2,434,704 B** / `87073224…` / BuildID `bc2cdf68fe6ef467`, theorem
  299,055,555 B / `df2cfb20…`, SUMS **262/262**, **999** `proof_wgpu::` symbols
  (`usage_scope` 5); wasm 905,608 B / `90a2f040…`; phase-11 audit row
  (`docs/phase11-review.md`, F1 LOW, 15 probes, 42/42 owner, 20,000-step
  differential, rechecked fresh proof) and the “What phase 11 verified”
  paragraph; “section 10 of docs/phase11-review.md” pointer. Old evidence numbers
  (`1279`, `2,414,080 B`, `994`, `e3567ce8…`) only in release history /
  phase-10 rows / v0.8.0-comparison contexts.
* `README.zh-CN.md` — **147,868 B / 611 lines / `285c34d15d79db53…`**: the same
  v0.9.0 numbers and F1 narrative in Chinese; pre-F1 `e3567ce8…` runs are marked
  not accepted; no placeholders.
* `docs/index.html` — **139,736 B / 1,602 lines / `76a2e08e900e7c84…`**: release
  banner `v0.9.0 · usage-scope layer` and usage-scope description; 2031 / 2,021 /
  47 targets / 46 integration files / 1,766 / 172; mixbar `usage scope · 42` and
  `phase-11 audit · 15`; phase-11 proof cards (1292 s / 2,434,704 B / `87073224…`
  / BuildID `bc2cdf68fe6ef467`, qemu exit 0); phase-11 review links/cards; 13
  defects + 15 phase-11 tests footnote; no placeholders.
* `docs/demo.md` — **86,566 B / 1,317 lines / `e920d281afb2df1f…`**: v0.9.0
  evidence block (1292 s / 2,434,704 B / `87073224…` / `bc2cdf68…`), test counts,
  usage-scope section (16/19 flags, valid_ds, scope API, unsupported gate), phase-11
  audit row (F1, 15 probes, 42 tests, fresh proof), screenshot row.
* `docs/local-rattle-arm64.md` — **143,334 B / 1,888 lines / `18f831e7b5085d5a…`**:
  v0.9.0 CURRENT (`src/` `53b190ba…`, smoke `077af64e…`; proof crate 37 files
  `a7d6cd90…` / main 26,087 B; proof ELF 2,434,704 B / `87073224…` / BuildID
  `bc2cdf68fe6ef467`; 1292 s from 15:23:55; qemu exit 0; stage-1 154 s at 15:21:14,
  wgpu 146 s [16/58/15/57], smoke 5 s [1/1/3]; smoke ELF 4,799,616 B / `d2feec7b…`
  / BuildID `438500924fc59662`; SUMS 31/31 and 262/262; 999/997 symbols); the
  pre-F1 15:11:11 stage-1 (`e3567ce8…`, 151 s; `77a8e52e…`, BuildID
  `21999561b779e134`) and the 15:15:28 proof attempt (`8fc7c7ed…`, unfinished)
  are explicitly **NOT accepted**; v0.7.1/v0.8.0 are historical. Matches the
  artifacts.
* `docs/screenshot.png` — **1,323,857 B / 1440×2600 / `774f20103c411ab5…`**:
  recaptured 2026-12-21 for v0.9.0 (usage-scope banner, 2031-test stats).
* `docs/wgsl-lab.md` — **36,990 B / 560 lines / `f311448c8b381936…`**: 905,608 B /
  `90a2f040…` / 0.9.0; says the wasm was built from `e3567ce8…` before F1 and
  that final `src/` is `53b190ba…`, the F1 `is_all` fix being in `usage_scope`
  which the wasm does not reference; rebuilding from `53b190ba…` reproduces the
  same SHA; 12 Cargo tests / 250 checks / 10 presets; links resolve.
* `tools/rattle-wasm/README.md` — **4,473 B / 90 lines / `81978ac5b6209201…`**:
  same wasm facts/version wording; 12 passed / 250 checks; Cargo versions 0.9.0.
* `docs/versioning.md` — 2,905 B / 50 lines / `530ca648…` (v0.9.0 entry).
* Links: README ↔ `docs/phase11-review.md` (audit table + §10 pointer), index
  phase-11 cards, demo phase-11 row and local-rattle all resolve; the reviewer
  grepped for placeholder markers (0 in every text doc, binary screenshot excluded) and for old
  current-evidence numbers (only historical/release-history/phase-10 rows; the
  pre-F1 hashes are only in “NOT accepted” notes or archives).

### 11.2 Root suite

* `cargo test --locked` (Rust 1.88, after the docs refresh): **2031 passed, 0
  failed, 4 ignored, 0 warnings** = **2,021 unit/integration across 47 `Running`
  targets + 10 doc-tests**. Composition: owner-only 1996 (= 1986 across 45 + 10)
  + 8 `phase9_audit` + 12 `phase10_audit` + 15 `phase11_audit`. `tests/` holds
  **46 integration files** + `src/lib.rs` unit target = 47 targets. Test mix:
  unit 14, differential 69, rules **1,766** (1,724 + 42 usage_scope tests),
  audits **172** (145 + 12 phase-10 + 15 phase-11), doc 10 → 2031. README's
  table matches (2031 / 2,021 / 47 targets / 1,766 / 172).
* **New owner suite** `tests/usage_scope_tests.rs`: **42 passed** — flag bits &
  masks vs `wgpu_types`; bitflags API; `is_invalid` exhaustive for buffers &
  textures vs the upstream formula; the seven `valid_ds` combos; add/conflict
  payloads; untracked-invalid totalization; unsupported-flag rejection; empty
  usage; query/clear/reuse; ids; sorted entries; merge order/partial/self;
  accessors; deterministic sequence vs reference; F1 regression
  (`is_all_ignores_retained_unknown_bits_like_bitflags_2`).
* **`tools/rattle-wasm`**: 12 / 12 tests; **headless Chrome**: 250 / 250 checks
  (10 presets; unchanged from v0.8.0 apart from version labels; re-run by the
  auditor after the wasm refresh — see §9).
* **Auditor probes** (`tests/phase11_audit.rs`, 15):
  `buffer_flag_table_and_masks_probe`, `texture_flag_table_and_masks_probe`,
  `buffer_is_invalid_exhaustive_probe`, `texture_is_invalid_exhaustive_probe`,
  `bitflags_is_all_unknown_bits_probe` (F1), `scope_input_gate_probe`,
  `bitflags_api_probe`, `buffer_scope_add_rules_probe`,
  `texture_scope_add_rules_probe`, `texture_depth_stencil_valid_ds_probe`,
  `scope_merge_order_and_partial_probe`, `scope_clear_queries_accessors_probe`,
  `scope_randomised_model_differential_probe` (20k steps),
  `bitflags_differential_vs_wgpu_types_probe` (65,536 + 2^19 + 3,000 values),
  `usage_scope_version_and_wiring_probe` (VERSION 0.9.0 / Cargo / locks /
  versioning / READMEs / 36 modules / 38 `.rs` / 42 owner tests / smoke block
  sentinels / local-rattle evidence numbers).
* **Refreshed audit probes:** `tests/phase9_audit.rs` — wasm ABI probe now
  expects 905,608 B and the embedded current VERSION (`0.9.0`), directive-report
  strings kept; `wgsl_lab` static & docs probes expect the new SHA
  `90a2f040…`, 0.9.0, 36 modules, 10 presets, 12 Cargo tests, 250 checks;
  `wasm_crate_and_build_script_probe` reads the new README SHA/0.9.0/12/250;
  `core_snapshot_probe` expects 36 public modules / 38 `.rs` / README “36
  modules”. `tests/phase10_audit.rs` — the phase-10 batch version probe is now
  version-agnostic (follows `VERSION`; still requires the v0.8.0 entry + module-
  directive text in versioning and the current version in README/zh/index/demo).
  `tests/phase8_audit.rs` / `phase7_audit.rs` needed no change. Refreshing these
  pins the new batch's numbers; it does not weaken any compatibility or
  semantics assertion (wording/expectation updates only, same test counts:
  phase9 8, phase10 12).
* `tests/phase4_audit.rs` is unchanged from v0.8.0 (its directive probes remain
  valid).

---

## 12. Reproduce

```sh
cd /Users/xiaojun/wgpu
export PATH="$HOME/.cargo/bin:$PATH"

# root suite (2031 = 2021 unit/integration, 47 targets + 10 doc-tests)
cargo test --locked
cargo test --locked --test phase11_audit
cargo test --locked --test usage_scope_tests

# wasm crate (12 tests) and headless-Chrome acceptance (250 checks)
cargo test --manifest-path tools/rattle-wasm/Cargo.toml
python3 tools/rattle-wasm/tests/browser_check.py --screenshots /tmp/p11-shots

# evidence
(cd build/rattle-arm64 && shasum -a 256 -c SHA256SUMS)
scripts/rattle-arm64/run-linux.sh build/rattle-arm64/wgpu_rattle_smoke.elf
(cd build/rattle-arm64/proof && shasum -a 256 -c SHA256SUMS)
scripts/rattle-arm64/run-linux.sh build/rattle-arm64/proof/proof_wgpu.bin
```

---

## 13. Unverified / residual risk

* Whole-resource only: subresource selectors (`TextureSelector`,
  `ComplexTextureState`, mip/layer ranges), tracker indices / `ResourceMetadata`,
  `remove_usage`, ordered-use masks, HAL transitions, command buffers, bind-group
  states, render bundles and the usage-scope pool are not modelled (documented).
  The audit checks the slice that exists, not upstream's full tracker.
* The input gate is a port addition (upstream assumes callers pass valid states):
  `TRANSIENT`/`COMPLEX`/`UNKNOWN` and unknown bits are rejected; an untracked
  already-invalid state is totalized as a conflict with `current_state=empty`.
  These are documented deviations; a different policy would also be defensible,
  but the implemented one is internally consistent and pinned by probes.
* No fuzzing beyond the 20,000-step deterministic differential and the exhaustive
  flag/`is_invalid` scans; the model is a direct transcription of upstream
  `merge`/`insert` for the whole-resource case (the complex-state branches are
  not modelled, as documented).
* Wasm/lab: the wasm crate is not affected by F1; the auditor re-ran the ABI
  probe, crate tests and browser check and inspected docs; the report schema and
  presets are byte-for-byte the v0.8.0 layout apart from version strings.
* The evidence is for `src/` `53b190ba…`; if `src/`, smoke, wasm, docs or the proof
  change after this snapshot, re-check the hashes/tables in §1/§9/§10.
* Stage-1 has no verdict and `--tests` bodies are only compiled; the proof is a
  memory-safety verdict for the proof crate, not functional correctness; qemu is
  emulation.

---

## 14. Findings

### F1 — LOW (found → fixed → re-audited): `is_all()` ignored the doc's “known flags” rule for retained unknown bits

* **Found:** `TextureUses::is_all()` / `BufferUses::is_all()` implemented as
  `self == Self::KNOWN`; `from_bits_retain(0x80000 | all())` → `false` while the
  doc says “True when every known flag is set” and bitflags 2.x `is_all()` is
  `contains(all())` (its own test accepts retained unknown bits). Only reachable
  through retained unknown bits, which `is_supported_scope_input` rejects, so no
  scope accept/reject or compatibility impact. Reported immediately.
* **Fix (owner):** both `is_all` = `self.contains(Self::KNOWN)`; regression test
  `is_all_ignores_retained_unknown_bits_like_bitflags_2`; `src/usage_scope.rs`
  43,376 B / 1,039 lines; `src/` `e3567ce8…` → `53b190ba…`.
* **Re-audited:** probe passes; bitflags differential vs `wgpu_types` 0
  mismatches; F1 closed. Pre-fix stage-1/proof discarded.
  **Status: FIXED, re-audited.**

### F2 — INFO: documented whole-resource limits and port deviations

Whole-resource only (no subresource ranges, `ComplexTextureState`, selectors,
tracker indices, `remove_usage`, ordered masks, HAL barriers, command/bind-group/
render-bundle state, pool); errors use `u64` ids instead of `ResourceErrorIdent`
and omit mip/layer ranges; no `Display`/`Error`; `ResourceUses` trait is inherent
methods; deterministic `BTreeMap` order; `UnsupportedTextureUses` +
`is_supported_scope_input` are port additions; untracked-invalid first use is
totalized with `current_state = empty()` (upstream `insert` `strict_assert!`s);
manual bitflags. All stated in the module header and verified; none is a defect.

### F3 — INFO: input gate / unknown-bit nuances

`is_invalid` deliberately does not reject bits outside `KNOWN` and counts them;
the scope gate rejects such inputs before compatibility. `TRANSIENT`, `COMPLEX`,
`UNKNOWN` are rejected as inputs even though `is_invalid` alone says they are
compatible. `EXCLUSIVE` (mask) is a supported input and a conflict; a
both-invalid-and-unsupported value reports `UnsupportedTextureUses` first. These
follow the header; recorded so the precedence is explicit.

### F4 — INFO: stale audit probes refreshed for v0.9.0

Phase-9 wasm/ABI/docs probes now expect 905,608 B, `90a2f040…`, 0.9.0, 36
modules / 38 `.rs`, 10 presets / 12 tests / 250 checks; phase-9 `core_snapshot`
expects 36 public modules; phase-10 version probe made version-agnostic;
phase-8/7 probes unchanged. No semantic/probe weakened; the only changed counts
are the genuinely changed module/wasm numbers and the 42-test owner suite.

### F5 — INFO: module/file/test-count bookkeeping

**36 modules, 38 `src/*.rs`** (= 36 + `lib.rs` + `tests.rs`; the batch task text
said “37 src .rs” — docs use 36/38). Final suite **2031 = 2,021
unit/integration across 47 targets + 10 doc-tests**; audit oracles 172; rules
1,766; owner 42; auditor 15. `tests/` 46 integration files. Docs (README, zh,
index, demo, local-rattle, wgsl-lab, wasm README) were refreshed to these
numbers and the new wasm/proof numbers; the auditor checked consistency.

### F6 — INFO: wasm byte size unchanged, SHA/version changed

`docs/rattle_core.wasm` is 905,608 B in both v0.8.0 and v0.9.0; report schema
and 10 presets are unchanged, so only the embedded version string and SHA-256
(`8f58dd32…` → `90a2f040…`) changed. `tools/rattle-wasm` sources are unchanged
except the version; Cargo versions bumped to 0.9.0. Confirmed by the ABI probe,
`wgsl_types`-independent docs cross-check and the 12 tests/250 checks.

### F7 — EVIDENCE (fresh, not carried forward): stage-1 + full `--proved` for v0.9.0

The accepted evidence is from `53b190ba…` after F1 (the 15:13 build from
`e3567ce8…` is stale and marked not accepted). See §10: stage-1
154 s; smoke 4,799,616 B / `d2feec7b…` / BuildID `438500924fc59662`, SUMS 31/31, qemu exit 0; proof crate 37 files (`main.rs` 26,087 B) tree `a7d6cd90…`;
`--proved` 1292 s (wall 21m32.154s), exit 0 with proof ELF 2,434,704 B / `87073224…` / BuildID `bc2cdf68fe6ef467`; sums
262 entries, 262/262 OK; qemu exit 0. **Verified by the auditor.**

### F8 — INFO: audit scope

Independent 15-probe suite against literal upstream tables/predicates and an
independent model; exhaustive flag & `is_invalid` scans; 20k-step randomised
differential; bitflags differential vs `wgpu_types`; owner suite; wasm tests /
browser check / docs / fresh evidence. Not covered: upstream's subresource
tracker, HAL, default `Display`, fuzzing beyond the model, AnTT contracts.
