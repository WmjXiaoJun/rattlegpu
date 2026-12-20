# Phase-9 independent audit — v0.7.1: real-wasm WGSL Compiler Lab, three new Validation Labs, unchanged core/proof

Auditor: independent reviewer (`auditor`), 2026-12-20 19:03–19:22 CST. The
auditor did not write `src/`; this report, `tests/phase9_audit.rs` (8 root
probes) and the two byte-cost regression checks are the only files written by
the auditor. Task: `task-84`.

**Batch (v0.7.1, front-end demo pack; core `src/` unchanged from v0.7.0):**
a **real WebAssembly build** of the Rust WGSL pipeline (`docs/rattle_core.wasm`,
883 796 B; `tools/rattle-wasm` crate with 10 tests; `scripts/build-wasm.sh`)
powering a standalone **`docs/wgsl-lab.html` Compiler Lab** (7-stage artifact
views, 8 presets incl. error/drift, no JS mirror); plus **three new interactive
Validation Labs** (`docs/labs.js` + `docs/index.html` + `docs/demo.js`): texture
view, vertex layout and render pipeline, with **45 presets** (14 view + 11
vertex + 20 pipeline; the batch started at 43, +2 byte-cost presets after F1).
`VERSION`/Cargo are 0.7.1; the v0.7.0 Rattle proof (1218 s, 2 362 336 B,
`319ff44d…`) is carried forward unchanged and was re-verified.

**Verdict:** one real functional defect was found in the new labs, reported
immediately, fixed and re-audited: **F1 — the Render Pipeline Lab's
`target_pixel_byte_cost` for `Rgba8Unorm` / `Rgba8UnormSrgb` / `Bgra8Unorm`
was 4 instead of Rust's 8**, so `bytes-per-sample` totals and verdicts diverged
from `src/pipeline.rs` (e.g. 5×`Rgba8Unorm`: JS accepted at 20 B, Rust rejects
with `TooManyBytesPerSample { total: 40, limit: 32 }`; the "remove one of 9
targets → accepted at 32 B" flip was wrong). The owner fixed `docs/labs.js`
(byteCost 8; presets 5×=40 / 8×=64 reject) and `docs/demo.md` at 19:10–19:12;
the auditor re-ran the differentials: **0 mismatches** (see §5). Everything
else passed: real-wasm build reproducibility & ABI, byte-identical wasm vs
native report JSON on 12 sources, 195/195 headless-Chrome checks, 45/45 preset
UI clicks, 38 view + 16 vertex + 43 pipeline hand-checked cases against the
Rust validators, and the unchanged core/proof evidence (§7). Findings F2–F8
are INFO notes / caveats. Final root suite: **1935 passed, 0 failed, 4
ignored, 0 warnings = 1925 unit/integration across 44 targets + 10 doc-tests**
(includes the 8 new `tests/phase9_audit.rs` probes; owner-only 1927 = 1917 + 10
across 43 targets).

---

## 1. Snapshot (final)

### 1.1 New / changed front-end artifacts

| file | bytes | lines | SHA-256 (first 16) |
|---|---:|---:|---|
| `docs/wgsl-lab.html` (new) | 25344 | 411 | `ac8e0bc0843c21b0` |
| `docs/wgsl-lab.css` (new) | 74537 | 4050 | `cf9151003300aada` |
| `docs/wgsl-lab.js` (new) | 96766 | 2251 | `6706556777b2aca2` |
| `docs/wgsl-lab.md` (new) | 28530 | 461 | `5abeac8c9f5b7d50` |
| `docs/rattle_core.wasm` (new build) | **883796** | — | **`97de34da83db5c16…`** |
| `docs/labs.js` (new; post-F1) | 152967 | 3862 | `f8568652e6f9373e` |
| `docs/demo.js` (updated) | 91447 | 2545 | `be777ac9ecd4b227` |
| `docs/demo.css` (updated) | 86340 | 4493 | `8fcf9cb8fcd71a36` |
| `docs/demo.md` (updated; post-F1) | 83476 | 1267 | `f18056b60e253046` |
| `docs/index.html` (updated) | 132465 | 1571 | `7808cdbae83c6214` |
| `docs/versioning.md` (0.7.1) | 2362 | 42 | `5da2a4d6567086f9` |
| `docs/local-rattle-arm64.md` (updated, proof carried forward) | 120242 | 1598 | `34ed26f4a87aaf71` |
| `scripts/build-wasm.sh` (new) | 5139 | 160 | `06d726485e99f94d` |
| `tests/phase9_audit.rs` (new, auditor) | 20706 | 489 | `87dc4d7e88a580c4` |
| `tests/phase7_audit.rs` (version probe made version-agnostic) | 43620 | 973 | `5d776190dcf63552` |
| `tests/phase8_audit.rs` (version probe made version-agnostic) | 47836 | 820 | `39f7222afd78f683` |
| `VERSION` | 6 | 1 | `902311c7bb38fa16` |
| `Cargo.toml` | 389 | 15 | `d13c4cc3f2fbd85e` |
| `Cargo.lock` (root 0.7.1) | 7951 | 296 | `2bf315e496b308ac` |

`docs/screenshot.png` was recaptured for v0.7.1: **1 386 839 B** / 1440×2600 /
`e4a143e06e1cc8f3…` — shows the v0.7.1 “FRONT-END RELEASE” banner, the WGSL
Compiler Lab link, 1 935 tests and the carried-forward 1218 s / 2 362 336 B /
`319ff44d…` proof. Docs README/README.zh/index/demo/local-rattle were
refreshed to 0.7.1 and are audited in §6.1; `docs/demo.js`/`demo.css` are
unchanged by the final refresh (91 447 B / `be777ac9…`; 86 340 B / `8fcf9cb8…`).

### 1.2 `tools/rattle-wasm` crate (new)

| file | bytes | lines | SHA-256 (first 16) |
|---|---:|---:|---|
| `README.md` | 3927 | 84 | `90abba1d2de96815` |
| `Cargo.toml` (crate-type cdylib+rlib; path dep wgpu-rattle; panic=abort, strip, opt-level=z, lto) | 662 | 28 | `02dfa168f9c68655` |
| `Cargo.lock` (wgpu-rattle 0.7.1) | 242 | 14 | `4679b79dd5e13996` |
| `src/lib.rs` (raw `extern "C"` ABI) | 3936 | 110 | `ba90e2996cfb8cb6` |
| `src/report.rs` (pipeline → JSON report) | 67493 | 1944 | `737c5814582a4f82` |
| `src/ast.rs` (AST → generic tree) | 26390 | 833 | `e4eb79612f24aa1f` |
| `src/json.rs` (hand-written JSON) | 6057 | 213 | `964270c57cfcb398` |
| `src/bin/rattle-report.rs` (native CLI) | 2814 | 90 | `f9ba72359dd57064` |
| `tests/presets.rs` (10 Cargo tests) | 15584 | 339 | `78dc5364b9bf3112` |
| `tests/browser_check.py` (195-check CDP acceptance) | 43982 | 933 | `0a14e8319c2a45fa` |
| `screenshots/` (12 PNGs; owner evidence) | — | — | — |

Crate `tools/rattle-wasm/src` tree: `2d77acad0c5a1323…` (new; not part of the
v0.7.0 proof crate). Core: `src/` tree still **`7ed15807…`** (37 `.rs` = 35
modules + lib + tests), smoke tree **`efd5bcbc…`** (22 142 B / 682 lines),
`tests/` tree `2b248c3bf829180e…` (changed by `phase9_audit.rs` and the two
version-probe edits; `src/` and smoke untouched).

---

## 2. Scope and method

1. Read `tools/rattle-wasm` (ABI, report builder, AST/JSON, native CLI, tests,
   build script) and the wasm artifact; parsed the wasm sections/exports;
   rebuilt it from scratch in a clean target dir and compared hashes.
2. Ran the wasm in headless Chrome through a probe page and compared its
   report JSON **byte-for-byte** against the native `rattle-report --raw`
   binary for 12 sources; exercised the raw ABI (alloc/dealloc/compile/
   result_len/free_result/version) incl. 50 repeat compiles, `alloc(0)` and a
   non-ASCII source.
3. Ran the owner's 195-check headless-Chrome acceptance test
   (`browser_check.py --screenshots /tmp/p9-shots`), read the `wgsl-lab.*`
   sources and verified 7 stages / 8 presets / no-JS-fallback.
4. Audited `docs/labs.js` against `src/view.rs`, `src/vertex.rs`,
   `src/pipeline.rs`: read the ordered checks, compared the 12-format metadata
   table, and ran 97 handcrafted differential cases (38 texture-view, 16
   vertex-layout, 43 render-pipeline) through both implementations. **F1** was
   found this way, reported, fixed, and all differentials were re-run.
5. Clicked all 45 lab presets in headless Chrome and compared the rendered
   verdict/error with the model; verified the 45 buttons/tables/tabs wiring.
6. Re-verified the unchanged v0.7.0 proof/stage-1 artifacts, version bump and
   (after refresh) the v0.7.1 docs.

**Out of scope:** no GPU/WebGPU rendering verification of the Render Lab; the
three labs are JS mirrors, not proof; no exhaustive fuzzing of the wasm ABI.

---

## 3. `rattle_core.wasm` — the real wasm build, ABI and report fidelity

### 3.1 Artifact

* `docs/rattle_core.wasm`: **883 796 B**, SHA-256
  `97de34da83db5c169c22e13e8d74795b1319751a2982b247ae851a73fee3203b`
  (matches `tools/rattle-wasm/README.md`, `docs/wgsl-lab.md`).
* wasm 1.0 header `0061736d 01000000`; sections: type(1), function(3),
  table(4), memory(5), global(6), export(7), element(9), code(10), data(11) —
  **no import section (2), no custom sections (0)** (also asserted by
  `phase9_audit::wasm_artifact_abi_probe`). 10 exports: `memory`, `alloc`,
  `dealloc`, `compile`, `result_len`, `free_result`, `version_ptr`,
  `version_len` + linker globals `__data_end`/`__heap_base`. The embedded
  version is **0.7.1**; the data section contains distinctive Rust pipeline
  strings (`wgsl_semantics`, "switch statement must have exactly one
  `default` clause", "duplicate switch case selector value ", `roundtrip_wgsl`,
  `wgsl_emit`), i.e. the real crate is compiled in.
* `tools/rattle-wasm` is a standalone crate (own `Cargo.lock`; `cdylib`+`rlib`;
  path dep on the root `wgpu-rattle`; `opt-level="z"`, `lto`, `codegen-units=1`,
  `panic="abort"`, `strip`). It is **not** a workspace member and **not** in the
  v0.7.0 proof crate.
* **Fresh rebuild in a clean target dir** (auditor:
  `RUSTFLAGS="-A arithmetic_overflow" CARGO_TARGET_DIR=/tmp/p9-wasm-target cargo
  build --manifest-path tools/rattle-wasm/Cargo.toml --lib --release --target
  wasm32-unknown-unknown`) → 9.29 s, **883 796 B, SHA-256 `97de34da…`** —
  byte-identical to `docs/rattle_core.wasm`. `scripts/build-wasm.sh --check`
  also passes and prints the same size/hash/export list.
* `build-wasm.sh` checks the wasm header + the five core exports; note its
  `wanted` list does **not** include `version_ptr`/`version_len`/`memory` — the
  page's `REQUIRED_EXPORTS` does, and the auditor's probe asserts all 8
  (F5, minor).

### 3.2 ABI behaviour (auditor probe under headless Chrome)

The probe page (`/tmp/p9-wasmprobe/index.html`) used the documented protocol:
`alloc` → write bytes → `compile(ptr,len)` → `dealloc` → `result_len()` →
read `memory.buffer` (re-read **after** compile, so memory growth is safe) →
`free_result`. Results:

* `version_ptr`/`version_len` → `"0.7.1"`.
* 12 sources compiled without trapping; `alloc(0)` + `compile(ptr,0)` gives a
  valid 2 276-byte report (`ok:true` for the empty module); `only-ws` also
  2 276 B.
* **50 repeat compiles** of the same switch source: same length (45 304),
  same first/last bytes, same FNV — stable, no leak/trap observed.
* Non-ASCII source (`// 你好 wgsl — ✓` + switch): report 9 065 B, compiled.
* Bad WGSL never traps: `parse-error` → `{ok:false, stage:"parse"}`,
  semantic → `stage:"semantics"`, validate → `stage:"validate"`.

### 3.3 Wasm report == native report (`report::run_report` is the single source)

The same `run_report` is behind the wasm `compile` export and the native
`rattle-report` binary. The auditor compiled 12 sources **in wasm** through the
probe page and via `rattle-report --raw` natively, and compared the full JSON
text byte-for-byte (length + FNV-1a):

| source | bytes | FNV | verdict |
|---|---:|---|---|
| `particles` preset | 62570 | `09fe1ffa` | ok, roundtripStable true |
| `switch` preset | 45304 | `5f741b04` | ok, true |
| `textured`/`overrides` presets | — | — | checked by presets.rs (7 ok stages) |
| `roundtrip-drift` preset | 9742 | `eb8511cf` | ok, **roundtripStable false** |
| `parse-error` preset | 11590 | `37da456b` | reject stage parse (`UnexpectedToken`) |
| `semantic-error` preset | 15509 | `878a2c41` | reject stage semantics |
| `validate-error` preset | 12162 | `8f87820b` | reject stage validate |
| custom u32 switch (2 clauses + default) | 10669 | `09a18282` | ok, stable |
| custom non-ASCII switch | 9065 | `48ee2880` | ok, stable |
| custom lex error (`0x`) | 1811 | `ba17ae3b` | reject stage parse |
| empty source | 2276 | `3778846f` | ok |
| only whitespace | 2276 | `c2f10de7` | ok |
| custom `array<f32, 2>` decl | 6301 | `4a0897bc` | ok |

**12/12 byte-identical** (length, FNV, `ok`, `stage`, `roundtripStable`) — the
wasm is not a reimplementation: it runs the same Rust code and serialises the
same report. The report builder is contract-shaped: success path =
`roundtrip_wgsl(source)` (`first` → AST/semantics/IR/ModuleInfo/emitted,
`second` → comparison); failure path = `compile_wgsl`'s `PipelineError` for
stage/kind/message/span plus a stage-by-stage re-run (`parse_module` →
`SemanticProgram::check` → `lower_module` → `validate_module` →
`emit_validated`) to keep earlier tabs useful; JSON is hand-written (`json.rs`,
explicit escaping) with no serde. `run_report` also drives the native
`rattle-report` CLI and `run_summary`.

---

## 4. `docs/wgsl-lab.html` — the Compiler Lab

* `wgsl-lab.html` (411 lines) loads only local `wgsl-lab.css` / `wgsl-lab.js`
  (links to GitHub in the prose only; no external scripts/styles/fonts).
  `wgsl-lab.js` (`WASM_URL = 'rattle_core.wasm'`) fetches the wasm, calls
  `WebAssembly.instantiate(buffer, {})`, checks the required exports/memory,
  reads the version, shows the SHA-256 (crypto.subtle) and runs the real
  compile. **No JS mirror/fallback:** `compileInWasm` only calls
  `ex.alloc` → `ex.compile` → `ex.result_len` → `ex.free_result`; `wgsl-lab.js`
  has no lexer/parser/semantics; on load failure the page shows "WASM
  unavailable" / "No wasm, no compiler" / "This Lab refuses to fall back to
  JavaScript" and disables Run.
* **Seven artifact stages** — `tokens`, `ast`, `semantics`, `ir`,
  `validation`, `emit`, `roundtrip` — rendered from the report JSON: token
  list/kinds with spans, AST tree, semantic tables (types/globals/functions/
  entry points), IR (types/globals/functions/entry points/bindings), validation
  info, emitted WGSL and the round-trip badge/hashes. 8 page presets:
  `particles`, `textured`, `switch`, `overrides` (compiling), `parse-error`,
  `semantic-error`, `validate-error` (error at different stages), and
  `roundtrip-drift` (valid on both passes, text differs → warn). Preset
  sources are read out of `docs/wgsl-lab.js` by `tests/presets.rs` (no duplicate
  copies).
* **Owner acceptance test, run by the auditor**:
  `python3 tools/rattle-wasm/tests/browser_check.py --screenshots /tmp/p9-shots`
  → **195 checks passed, 0 failed** (exit 0; log `/tmp/p9-browser-check.log`):
  all 8 presets × verdict/error spans/stage statuses/emitted WGSL/round-trip
  badge/DOM; every stage tab; token→editor selection; error-row jump; AST
  expand/collapse; typing + auto-run; Run/Reset/⌘↵; lex error; empty source;
  pipeline-card jump; raw report; mobile 390×844; **no-wasm state** (served
  without the wasm → "WASM unavailable", Run disabled, no fake report, only
  the expected 404); clean console/network otherwise.
* Auditor probe additionally compiled **custom** (non-preset) sources and
  inspected them (custom switch, non-ASCII, empty, whitespace, array decl):
  reports correct (§3.3). `browser_check` screenshots were written to
  `/tmp/p9-shots` (auditor did not overwrite `tools/rattle-wasm/screenshots`).
* The drift preset is the documented v0.6.1 canonicalisation case (a `let`
  before a `while` is hoisted): report `ok:true`, `roundtripStable:false`,
  stage `roundtrip` = warn — the Lab honestly shows it rather than hiding it.

No defect found in the Compiler Lab / wasm bridge.

---

## 5. The three new Validation Labs (`docs/labs.js` + `docs/index.html`) — and F1

### 5.1 Wiring and model scope

* `docs/labs.js` (3 862 lines; no external URLs; Node-testable via
  `module.exports`, also `window.RattleLabs`) implements the pure models:
  `validateTextureView` (mirror of `src/view.rs::validate_texture_view`, 15
  ordered checks + resolved `TextureViewInfo` fields + render-extent reason
  order), `validateVertexLayout` (mirror of `src/vertex.rs::
  validate_vertex_buffers`/`validate_vertex_steps`, 46 formats, the two
  attribute passes, derived `VertexStep {stride,last_stride,mode}`), and
  `validateRenderPipeline` (mirror of `src/pipeline.rs::
  validate_render_pipeline_state` + primitive/color/depth sub-validators,
  bytes-per-sample, depth bias). Its tail registers three tabs with
  `demo.js` (`window.RattleGPU.registerLab`) — the old `demo.js`/`demo.css`
  were extended, and `index.html` loads `demo.js` then `labs.js`.
* `index.html`: 6 tab panels (`panel-texture`, `panel-copy`, `panel-limits`,
  `panel-view`, `panel-vertex`, `panel-pipeline`) + one `role=tab` per panel;
  145 unique ids, no duplicates, all `aria-controls` targets exist; **45**
  `data-lab-preset` buttons whose ids exactly match the 45 preset table keys
  (`14 view + 11 vertex + 20 pipeline`; 0 button-only / 0 key-only).
* The owner's model tests were extended after F1: `docs/demo.md` now records
  **158 differential cases (44 view + 31 vertex + 83 pipeline) + 12 format
  rows, 0 mismatches**, and **128 browser checks** for the new labs. The owner
  harness is not checked in (same as v0.6.1's 142-case harness); the checked-in
  evidence remains `cargo test`, `cargo run --example demo`, the 8 root
  `phase9_audit` probes + this report.

### 5.2 Defect F1 — `byteCost` for four-byte colour formats (found → fixed → re-audited)

`docs/labs.js` `FORMATS` gave `Rgba8Unorm`, `Rgba8UnormSrgb` and `Bgra8Unorm`
`byteCost: 4`. Rust `src/pipeline.rs::target_pixel_byte_cost` returns
**`Some(8)`** for these (the `Rgba8Unorm | Rgba8UnormSrgb | Rgba8Snorm |
Bgra8Unorm | Bgra8UnormSrgb | Rgba16* | … => Some(8)` arm), and
`tests/pipeline_tests.rs:3465-3474` pins `validate_color_attachment_bytes_
per_sample(&[Rgba8Unorm], 8) == Ok` / limit 7 → `TooManyBytesPerSample {
total: 8, limit: 7 }`. Alignment (1) was right; only the byte cost was wrong.

Consequences were reachable in the UI: 5×`Rgba8Unorm` → JS accepted (total 20)
while Rust rejects `ColorAttachment::TooManyBytesPerSample { total: 40, limit:
32 }`; 8 targets (the documented "remove one of the 9 targets" flip) → JS
accepted at "32 B", Rust **64 B** → reject; the accepted card showed 4/4 B
instead of 8/8 B. (The old `bytes-per-sample` preset used 5×`Rgba16Float` =
40, correct in both, so all 43 old presets passed.)

Reported to the lead at 19:02; fixed at 19:10–19:12: `byteCost: 8` for the
three formats; the `bytes-per-sample` preset is now 5×`Rgba8Unorm` = 40 B >
32, new `bytes-per-sample-eight` (8× = 64 B) and `bytes-per-sample-float`
(5×`Rgba16Float` = 40 B) → **45 presets**; `demo.md` now states “cost 8 B per
target” and the corrected flip table. **Re-audit: 0 mismatches** (§5.3/§5.4),
regression pinned by `phase9_audit::labs_byte_cost_regression_probe`.

### 5.3 Differential against the Rust validators (auditor; after the fix)

The auditor wrote a temporary Rust harness (path dep on the root crate) and a
matching jsc harness; every case constructed the same input in both.

* **12-format metadata table** (`Rgba8Unorm`, `Rgba8UnormSrgb`, `Bgra8Unorm`,
  `Rg8Unorm`, `Rgba16Float`, `Bc1RgbaUnorm`, `Depth24Plus`, `Depth32Float`,
  `Depth24PlusStencil8`, `NV12`, `Stencil8`, `R8Unorm`): after F1, matches
  Rust on `required_features` bits, `allowed_usages` bits, `BLENDABLE`,
  sample-count support ([1,4] vs [1]), `target_pixel_byte_cost`,
  `target_component_alignment`. **46/46 vertex formats** names+sizes match
  `VertexFormat::all_formats()/size()` exactly.
* **Texture view — 38 cases, 0 diffs** (verdict, error variant name,
  resolved format, renderable flag): base; usage not subset
  (`InvalidTextureViewUsage`); transient narrowed/exact; swizzle w/o and with
  feature; invalid aspect; D24S8 depth aspect; NV12 All/Plane0/Plane1/Plane2;
  NV12 plane0 listed format; sRGB listed/unlisted; wrong aspect reinterpret;
  MSAA D2Array without / with `MULTISAMPLE_ARRAY` / + `MULTIVIEW`; D3 view on
  D2; cube non-square/ok; cube-array non-square & 7 layers; mip overrun;
  mip zero; base mip beyond; layer zero; layer overrun; D2 with 2 layers;
  cube with 4 layers; MSAA D2; sRGB storage; depth storage; storage with
  default usage; BC1 missing feature; BC1 renderable gate; D1 on D1.
* **Vertex layout — 16 cases, 0 diffs** (verdict, error name, derived
  `(stride, last_stride)` for accepted cases): valid; unaligned stride;
  stride too large; zero stride; attribute overrun; misaligned offset;
  location 16; duplicate across buffers; Float64 ± feature; 9 buffers;
  first-pass error before second-pass (Float64 missing feature + misaligned
  attribute → `InvalidVertexAttributeOffset`); missing feature before
  duplicate location; duplicate in one buffer; end 2044; zero-stride end 2048.
* **Render pipeline — 43 cases, 0 diffs** (verdict + hierarchical error name):
  base; 9 targets; independent-blend off/on; strip on list / strip ok;
  unclipped ± cap; polygon Line/Point ± caps; conservative ± caps; non-Fill
  conservative; write mask 31; BC1 not renderable; BC1 missing feature;
  depth format as colour target / with blend; sample 8; dual-source no cap /
  two targets / one target / on target 1; Min/Max with non-One; 5×Rgba16Float
  (40); **5×Rgba8Unorm (40)**; **4×Rgba8Unorm = 32 accept**; depth
  missing-write; depth write without compare; write false; write false +
  compare; stencil on depth-only; Stencil8 accepted; depth on Stencil8; bias
  clamp without cap; bias on LineList; no targets; count 0/3/33; Bgra8Unorm
  target; depth-only no colour target; write mask 0.

### 5.4 Preset clicks / wiring (headless Chrome, auditor)

`45` presets clicked in a real Chrome page via CDP: the rendered
`data-verdict` and error name matched `window.RattleLabs` for **45/45** (0 bad);
`aria-pressed` set; all 6 tab panels switch (`aria-selected`, hidden); only
the expected headless "WebGPU Context Provider" warnings in the console. The 45
preset verdicts also match the `docs/demo.md` tables and the Rust rules per
§5.3. No other model divergence was found.

---

## 6. Version discipline and docs (v0.7.1)

* `VERSION` **0.7.1** (`902311c7…`); `Cargo.toml` 0.7.1 (`d13c4cc3…`);
  `Cargo.lock` root `wgpu-rattle` 0.7.1 (`2bf315e4…`);
  `tools/rattle-wasm/Cargo.lock` `wgpu-rattle` 0.7.1. The wasm embeds 0.7.1
  (probe + `report.version`) and was rebuilt from the 0.7.1 tree (fresh-target
  rebuild = `97de34da…`).
* `docs/versioning.md` (`5da2a4d6…`, 42 lines): the series now lists **v0.7.1**
  — “front-end demo pack: in-browser WGSL Compiler Lab powered by a real
  WebAssembly build of the Rust pipeline, plus new interactive Validation Labs
  (texture view, vertex layout, render pipeline). Core `src/` and the v0.7.0
  Rattle proof are unchanged.” MINOR/PATCH examples and the release checklist
  are unchanged (0.7.1 is a front-end/demo + version patch).
* `docs/local-rattle-arm64.md` (118 995 B, `2984a0ff…`): §v0.7.1 front-end-only
  — “Core `src/` is **unchanged from v0.7.0** — tree hash `7ed15807…` … the
  Rattle proof evidence is carried forward unchanged — **no rerun**”; lists the
  new front-end files, the wasm (883 796 B, `97de34da…`) and the 0.7.1
  version. §7 below cross-checks this against the artifacts.
* `docs/wgsl-lab.md` (28 293 B, `d810e49e…`): page anatomy, report schema, ABI,
  build (`-A arithmetic_overflow` rationale), 10 Cargo tests, 195 browser
  checks, screenshots ✓ — matches the audited artifacts (size/sha/version).
### 6.1 Final docs audit (after the 19:18 refresh)

Final snapshot of the refreshed docs:

| document | bytes | lines | SHA-256 (first 16) |
|---|---:|---:|---|
| `README.md` | 131346 | 582 | `dac3e8fd9eb17d13` |
| `README.zh-CN.md` | 120002 | 583 | `a8b45345fe7fef7c` |
| `docs/index.html` | 132465 | 1571 | `7808cdbae83c6214` |
| `docs/demo.md` | 83476 | 1267 | `f18056b60e253046` |
| `docs/screenshot.png` (1440×2600) | 1386839 | — | `e4a143e06e1cc8f3` |
| `docs/local-rattle-arm64.md` | 120242 | 1598 | `34ed26f4a87aaf71` |
| `docs/versioning.md` | 2362 | 42 | `5da2a4d6567086f9` |
| `docs/wgsl-lab.md` | 28530 | 461 | `5abeac8c9f5b7d50` |
| `ARCHITECTURE.md` | 23401 | 332 | `71b7c289d711b596` |
| `docs/porting-roadmap.md` | 12868 | 230 | `a33fc67240c0bfeb` |
| `docs/verification-plan.md` | 15619 | 271 | `06b7d6afa70fe8e7` |

* **Counts verified against the actual cargo log and the owner's report.**
  README/README.zh/docs index/demo/local-rattle all say **1935 passed = 1,925
  unit/integration across 44 targets + 10 doc-tests**; the test-mix tables
  were matched pair-by-pair with `/tmp/phase9-cargo-final.log`: all 26 rules
  targets (1 697) and all 12 audit targets (145, incl. `phase9_audit` 8) match,
  as do the 69 differential, 14 unit and 10 doc-test counts; 14 + 69 + 1 697 +
  145 + 10 = **1 935**. `tests/` = 43 integration files → 44 targets with
  `src/tests.rs`; "twelve reports"/"十二份" and the phase-9 audit row/table entry
  are present in both READMEs and in docs/index; the phase-9 narrative matches
  this report (F1 byte-cost defect, F2–F8 INFO; "12 wasm-vs-native
  comparisons, 195-check Chrome run, 45 preset clicks, 97 lab cases").
  `docs/verification-plan.md`, ARCHITECTURE (v0.7.1 front-end demos) and the
  roadmap mention the v0.7.1 front-end release; `local-rattle` §v0.7.1 says
  “front-end only, no rerun, proof carried forward” (§7).
* **No stale current counts remain** in README (EN) / README.zh / index / demo /
  local-rattle: the remaining `1927` occurrences are the v0.7.0 release-history
  values (e.g. README lines 36/132, zh 36/135), `137` hits are hash digits
  (`…1370b4f…`) or the OOM exit `137`. (Mid-refresh, README.zh was briefly
  inconsistent — header said 0.7.1 while the middle tables still said
  1927/43/137; the owner finished at 19:18:11 and the final file is
  consistent; re-checked.) README.md's "/test-mix" line also now says
  "43 integration test files (44 Cargo test targets)" ✓.
* **Links:** README 199 markdown links (92 unique local, 12 external; v0.6.1
  was 171/82/12) and README.zh 217 (91 unique local, 12 external); every local
  target resolves. index.html: 102 hrefs, 2 unique local (`demo.css`,
  `wgsl-lab.html`) both exist; 145 unique ids, no duplicates, all
  `aria-controls` targets exist. demo.md 38 links/28 unique; local-rattle
  43/18; wgsl-lab.md 31/24; verification-plan 2 — all resolve. No external
  scripts/styles on index or wgsl-lab (only GitHub prose links).
* **Presets/wiring:** 45 `data-lab-preset` buttons, unique, = the 45 preset
  keys (14 view + 11 vertex + 20 pipeline); 6 tab panels; `labs.js` after
  `demo.js`; `wgsl-lab.html` linked from index.
* **Headless Chrome (final index):** `data-backend="2d"
  data-scene="crystal"`, DOM 179 422 B; contains v0.7.1 (8×), 1 935 (10×),
  1,925, "45 presets", "phase-9 audit" (6×), `wgsl-lab.html` (6×); 45/45
  preset clicks matched the model (`bad 0`), 3 new tabs switch correctly;
  console only the expected headless WebGPU-provider warnings. Screenshot
  viewed: v0.7.1 banner / WGSL Compiler Lab nav / 1 935 tests.
* Minor note: `docs/wgsl-lab.md` grew from 28 293 to 28 530 B during the
  refresh; the phase-9 probe (size/sha/0.7.1/10 tests/195 + local links) still
  passes.
* Findings F6 (docs) listed in §12; the stale `0.6.1` strings found in the
  phase-8 audit were already fixed before this batch.
* **Version-probe maintenance:** with VERSION now 0.7.1, the phase-7 and
  phase-8 version probes (which hard-coded 0.7.0) failed. The auditor made
  both **version-agnostic** (read `VERSION`, assert Cargo/lock/versioning/docs
  agree with the current release, keep the v0.7.0/v0.6.1 history assertions);
  `tests/phase9_audit.rs` keeps the batch-specific 0.7.1 assertions. This is
  the only edit outside `docs/phase9-review.md`/`tests/phase9_audit.rs`.

---

## 7. Core and v0.7.0 Rattle proof carried forward (verified, no rebuild/re-proof)

v0.7.1 changes no `src/` file and no smoke file, so the proof crate (35 module
`.rs` + generated `main.rs` from `lib.rs` minus tests + smoke main) is
byte-identical to the v0.7.0 one. Auditor re-checks (19:10–19:12 CST):

* `src/` tree **`7ed15807ea6c7858…`** (37 `.rs` = 35 modules + lib + tests);
  smoke tree **`efd5bcbc…`** (22 142 B / 682 lines) — identical to v0.7.0;
  `proof/src` tree **`fb5e4bd3…`**, main 24 178 B, unchanged.
* stage-1 artifacts (built 17:30:22, 145 s): `build/rattle-arm64/SHA256SUMS`
  **31/31 OK**; smoke ELF **4 585 800 B** / `10e7e71a…` / BuildID
  `9d46ed9d98a6657a`; re-ran under qemu at 19:11 → **exit 0**.
* proof artifacts (built 17:32:55, 1218 s): `proof_wgpu.bin` **2 362 336 B** /
  SHA-256 `319ff44dbd03669888235819a402c2271370b4f08ba4e4f2fa35ad5f4e6c103d` /
  BuildID `f2b15ae6d652d60c` (unchanged, mtime 17:53:14);
  `proof/SHA256SUMS` **173 entries, 173/173 OK** (183 files = 173 + 10
  unlisted manifests); proof `src/` 36 files / `fb5e4bd3…` / main 24 178 B.
  The guest artifacts are the phase-8 ones (theorem 286 643 106 B /
  `9045d5d3…`, rtb 6 613 177 B, rtg 1 778 878 B). Re-ran the proved ELF under
  qemu at 19:11 → **exit 0**.
* Why no re-proof is needed: `tools/rattle-wasm` is not in the proof crate;
  `VERSION` is not a proof input (`report.rs`'s `include_str!(VERSION)` is
  only in the wasm/native report crate); the proof crate is `src/*.rs` minus
  `lib.rs`/`tests.rs` + smoke main, all unchanged. The v0.7.0 evidence
  (`docs/local-rattle-arm64.md` says “no rerun”) therefore stands.

No issue found in the carried-forward evidence.

---

## 8. Tests and coverage

* **Root Cargo**: after refreshing docs to 0.7.1, `cargo test --locked` =
  **1935 passed, 0 failed, 4 ignored, 0 warnings** =
  **1925 unit/integration across 44 `Running` targets + 10 doc-tests**.
  Composition: owner-only 1927 (= 1917 across 43 + 10) + the auditor's 12
  `phase8_audit` + **8 `phase9_audit`**. `tests/` holds **43 integration
  files** + `src/lib.rs` unit target = 44 targets. Test mix: unit 14,
  differential 69, rules 1 697, audits 137 + 8 = 145, doc 10 → 1 935.
* **`tools/rattle-wasm`**: `cargo test --manifest-path tools/rattle-wasm/
  Cargo.toml` → **10 passed, 0 failed** (preset extraction & 7-stage reports;
  error paths & spans; drift valid-but-unstable; raw ABI alloc/compile/
  result_len/free_result; version; semantic multi-diagnostics; validate error
  without source span; all 8 presets). `cargo test` for the root does **not**
  include this crate (standalone, not a workspace member).
* **Owner headless-Chrome**: `browser_check.py` → **195 checks passed, 0
  failed** (auditor run; screenshots to `/tmp/p9-shots`).
* **Owner lab differential**: 158 cases (44 view + 31 vertex + 83 pipeline) +
  12 format rows, 0 mismatches; **128 browser checks** for the new labs
  (owner-recorded in `docs/demo.md`; harness not checked in).
* **Auditor differential**: 12 wasm-vs-native report comparisons (byte
  identical), 38 view + 16 vertex + 43 pipeline cases (0 diffs), 45/45 preset
  UI clicks, 12-format + 46-vertex-format tables.
* **New root probes** (`tests/phase9_audit.rs`, 8): version discipline 0.7.1
  (VERSION/Cargo/locks/versioning/READMEs/index/demo); wasm ABI/size/export/
  no-imports/no-custom/embedded Rust strings/0.7.1; wgsl-lab static (wasm
  fetch+instantiate, 7 stages, 8 presets, no fallback); labs wiring & 45
  presets (14/11/20, button↔table equality, 6 panels, load order, exports);
  **byte-cost regression** (8 for Rgba8Unorm/Srgb/Bgra8; 2/8/1; nulls; 3
  bytes-per-sample labels + demo statement); rattle-wasm crate/build-script
  contract; core snapshot (37 `.rs`, 35 modules, README proof numbers,
  local-rattle “front-end-only / no rerun”).

---

## 9. Reproduce

```sh
cd /Users/xiaojun/wgpu
export PATH="$HOME/.cargo/bin:$PATH"

# root suite (1935 = 1925 unit/integration, 44 targets + 10 doc-tests)
cargo test --locked
cargo test --locked --test phase9_audit

# wasm crate (10 tests) and the browser acceptance (195 checks)
cargo test --manifest-path tools/rattle-wasm/Cargo.toml
python3 tools/rattle-wasm/tests/browser_check.py --screenshots /tmp/shots

# rebuild the wasm from scratch and compare
RUSTFLAGS="-A arithmetic_overflow" CARGO_TARGET_DIR=/tmp/wasm-target \
  cargo build --manifest-path tools/rattle-wasm/Cargo.toml --lib --release \
  --target wasm32-unknown-unknown
shasum -a 256 docs/rattle_core.wasm /tmp/wasm-target/wasm32-unknown-unknown/release/rattle_wasm.wasm

# native report over the same builder; compare with the wasm probe page
cargo run --manifest-path tools/rattle-wasm/Cargo.toml --bin rattle-report -- shader.wgsl --raw

# carried-forward evidence (unchanged): sums + qemu runs
(cd build/rattle-arm64 && shasum -a 256 -c SHA256SUMS)
(cd build/rattle-arm64/proof && shasum -a 256 -c SHA256SUMS)
scripts/rattle-arm64/run-linux.sh build/rattle-arm64/wgpu_rattle_smoke.elf
scripts/rattle-arm64/run-linux.sh build/rattle-arm64/proof/proof_wgpu.bin
```

Auditor logs/artifacts: `/tmp/p9-browser-check.log`, `/tmp/p9-shots/`,
`/tmp/p9-wasmprobe/` + `/tmp/p9-wasm-results.json`,
`/tmp/p9-labs-ui-check.py`, `/tmp/p9-js-cases.js` + `/tmp/p9-rust-cases-all.txt`,
`/tmp/p9-js-pipe.js` + `/tmp/p9-rust-pipe-out.txt`, `/tmp/p9rust/` (the
temporary Rust harness), `/tmp/p9-wasm-target/` (clean rebuild).

---

## 10. Unverified / residual risk

* The three new labs are **JS mirrors**, not part of the proof; the Rust
  validators are authoritative. The auditor's 97 differential cases + the
  owner's 158 are samples, not exhaustive equivalence; the JS is a smaller
  model (fixed `Limits::defaults()`, 12 formats for view/pipeline, all
  downlevel flags, BC+NV12 features, fixed lab context).
* No GPU/WebGPU path was exercised by the auditor (headless Chrome → Canvas2D
  fallback / "WebGPU Context Provider" warning). `demo.md`'s owner reports of
  the WebGPU `apple · metal-3` 60 fps capture are owner evidence;
  `screenshot.png` was recaptured by the owner.
* The wasm ABI is a C-style contract: correct pointer/length usage is the
  caller's duty (the page follows it); no async/thread/reentrancy testing; the
  auditor ran it single-threaded in Chrome with 12 sources + 50 repeats.
* wasm32 `usize` is 32-bit: `build-wasm.sh` allows `arithmetic_overflow` only
  because the guarded `>> 32` helpers are dead on 32-bit (`u32::MAX as usize`),
  and the 12-source report equality incl. switches/unicode/errors supports
  behaviour parity; no exhaustive 32-bit-vs-64-bit study.
* The owner's 158-case differential harness and 128 browser checks are not
  checked in; only their recorded results exist. The checked-in evidence is
  `cargo test`, the 8 phase-9 probes, presets.rs, browser_check.py, and this
  report.
* The proof/stage-1 evidence is the v0.7.0 run carried forward; no v0.7.1
  proof/stage-1 rebuild was made (nothing in the proof inputs changed). The
  reachability caveat of phase-8 F7 is unchanged.

---

## 11. Findings

### F1 — FUNCTIONAL (found → fixed → re-audited): Render Pipeline Lab byte cost for 4-byte colour formats was 4, not 8

`docs/labs.js` `FORMATS.Rgba8Unorm/Rgba8UnormSrgb/Bgra8Unorm.byteCost` was 4;
Rust `target_pixel_byte_cost` is 8 (tests/pipeline_tests.rs asserts total 8 for
one `Rgba8Unorm`). So `bytes-per-sample` totals/verdicts diverged from the
Rust rule and from demo.md's “remove one of the 9 targets → accepted at 32 B”
flip: 5×Rgba8Unorm → JS accept (20 B) vs Rust reject `TooManyBytesPerSample
{ total: 40, limit: 32 }`; 8× → 64 B reject in Rust. Reported 19:02; fixed
19:10–19:12: byteCost 8; `bytes-per-sample` = 5×Rgba8Unorm 40 B, new
`bytes-per-sample-eight` (64 B) and `bytes-per-sample-float`; demo.md
corrected. **Re-audit:** 43 pipeline cases 0 diffs (incl 5×/4×Rgba8Unorm),
12-format table matches, 45/45 preset UI clicks, regression probe added
(`labs_byte_cost_regression_probe`). Resolved.

### F2 — INFO: wasm32 `-A arithmetic_overflow` and 32-bit `usize`

`build-wasm.sh` adds `-A arithmetic_overflow` because the root crate's guarded
`if value > u32::MAX as usize { value >> 32 }` shifts are dead code on wasm32
(`u32::MAX as usize == usize::MAX`); the root source is not edited. The 12
byte-identical reports (incl. u32/i32 switch, unicode, errors, empty) support
behaviour parity; no exhaustive 32/64-bit study was done. Documented in
wgsl-lab.md/README. Not a defect.

### F3 — INFO: owner differential harnesses are not checked in

The 158-case lab differential + 12 format rows and the 128 new-lab browser
checks are owner-recorded (`docs/demo.md`); the temporary harness is outside
the repo (as was v0.6.1's 142-case one). The checked-in evidence is
presets.rs (10), browser_check.py (195), the root suite and the 8 phase-9
probes + the auditor's 97 cases. A checked-in `labs` differential would make
the JS↔Rust claim reproducible (F1 is exactly the kind of gap it should catch).

### F4 — INFO: the labs are an independent JS mirror, not authoritative

`src/` (+ the Rattle verdict) is authoritative; `docs/labs.js`/`demo.js` are
smaller teaching models with a fixed context (Limits::defaults, 12 formats,
all downlevel flags, BC+NV12, `max_color_attachment_bytes_per_sample` 32).
The Rust validator is not called by the browser. Where they disagree the Rust
wins (F1). Not a defect.

### F5 — INFO: build-wasm.sh export check is narrower than the page's

`scripts/build-wasm.sh` asserts the wasm header and the five core exports
(`alloc`, `dealloc`, `compile`, `result_len`, `free_result`); it does not
check `version_ptr`/`version_len`/`memory` (the page's `REQUIRED_EXPORTS`
does; the auditor's probe asserts all 8 and they exist). Suggest adding them
to the script's `wanted` list — cosmetic.

### F6 — INFO: version / docs state

VERSION/Cargo/locks 0.7.1; versioning.md series + local-rattle “front-end
only, no re-proof”; the batch's earlier stale references (docs still at
v0.7.0 / 43 presets / 1927 tests during the refresh) were resolved by the
final docs refresh, which this audit re-checked in §6.1: 1935/1925/44/10,
145 audit tests (12 targets), 45 presets, 158 owner differential cases, 128
new-lab browser checks, 195 Chrome checks, 12 report comparisons, 97 lab
cases, 12 reports, all links resolve, no stale current counts remain. The
phase-7/phase-8 version probes were made version-agnostic (read `VERSION`).

### F7 — EVIDENCE CAVEAT: proof is carried forward (not re-run); reachability unchanged

The proof/stage-1 artifacts are the v0.7.0 run, unchanged because the proof
inputs are unchanged (src 7ed15807, smoke efd5bcbc); proof crate
fb5e4bd3…/main 24 178 B, proof ELF 2 362 336 B/319ff44d…/f2b15ae6…, sums
173/173 + 31/31, both ELFs re-run under qemu → exit 0. No v0.7.1 proof was
made; the v0.6.1 proof archive is still record-only. Reachability is exactly
phase-8 F7: the qemu smoke runs only the small switch round-trip success path;
the compiler-lab wasm and labs JS are not in the proof crate at all. The
Rattle verdict is memory safety of the 36-file crate, not functional
correctness.

### F8 — INFO: audit scope

Independent reviewer; wrote only `docs/phase9-review.md` and
`tests/phase9_audit.rs`; no `src/`, no `tools/rattle-wasm`, no docs fixes
(F1 was fixed by the owner after the report). WGSL-spec + Rust-contract
based, not a differential against naga/Tint; no GPU run; the 45 preset and 97
differential cases are a sample. The one real defect found (F1) was reported
before the fix and re-audited after it.

---

*End of report. Auditor: `auditor` (independent of the implementers); task-84.*
