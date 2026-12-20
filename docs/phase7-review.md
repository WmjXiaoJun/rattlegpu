# Phase-7 independent audit — v0.6.1: WGSL emitter/roundtrip pipeline, Render Lab gallery, version discipline

Auditor: independent reviewer (`auditor`), 2026-12-20 14:45–15:27 CST. The
auditor did not write `src/`; this report and `tests/phase7_audit.rs` are the
only files written by the auditor. Task: `task-71`.

**Batch:** `src/wgsl_emit.rs` (new: IR → WGSL emission, 4 972 lines / 30
tests), `src/wgsl_pipeline.rs` (new: parse → semantics → lower → validate →
emit, 406 lines / 14 tests), the Render Lab gallery (`docs/scenes.js`,
`docs/scene.js`, `docs/demo.css`, `docs/demo.md`, `docs/index.html`), and
version discipline (`VERSION`, `docs/versioning.md`, Cargo 0.6.1, tags
v0.1.0–v0.6.0, next release v0.6.1). READMEs/docs refresh and the
stage1/proof evidence are recorded in §9–§10.

**Verdict:** two real defects were found in the new emitter and both were
fixed and re-audited green during the audit: **F1** — chained
relational/equality (and shift) operators in module-scope expressions were
emitted without the parentheses the WGSL grammar/this parser requires, so
`const I: bool = (1 < 2) == true;` (and override defaults, global
initializers, shift chains) round-tripped to unparsable WGSL; **F2** —
module-scope `const A: i32 = -2147483648;` drifted `-((-2147483647i - 1i))` →
`-(-2147483647i - 1i)` on the first re-emission (an undocumented third
canonicalization; the header's bitcast claim only held for temporaries).
Both are fixed in the final `src/` (`8fc3b92d…`; `wgsl_emit.rs` 4 972 lines,
30 tests): comparisons form one non-associative class and shifts another;
module-scope i32::MIN emits the value-faithful unsuffixed abstract literal
`-2147483648` (the temp path keeps `bitcast<i32>(2147483648u)`). After the
fixes: **cargo test --locked = 1895 passed, 0 failed, 4 ignored, 0 warnings**
= 1885 unit/integration across 42 `Running` targets + 10 doc-tests
(owner-only 1882 = 1872 + 10; 44 owner tests + 13 auditor probes; baseline
pre-fix 1877). One INFO note (**F3**) records the intermediate F2 approach
(module-scope `-bitcast<i32>(2147483648u)`): it was textually stable but the
semantic mini-evaluator could not fold it (`ConstInfo.value == None` after
re-parse); the final abstract-literal spelling keeps the value `Some` on both
sides. Remaining items are INFO/scope notes (§12).

---

## 1. Snapshot (final, post-fix)

| file | bytes | lines | SHA-256 (first 16) |
|---|---|---|---|
| `src/wgsl_emit.rs` (new, post-fix) | 182534 | 4972 | `3c0c34c7865db963` |
| `src/wgsl_pipeline.rs` (new) | 14194 | 406 | `45bdaef70fc72f8f` |
| `src/lib.rs` (updated) | 2535 | 76 | `3d0797f422431b38` |
| `tests/wgsl_emit_tests.rs` (new, post-fix) | 58096 | 1649 | `f1694c8e83e1d651` |
| `tests/wgsl_pipeline_tests.rs` (new) | 18326 | 445 | `398a289d0a06b7d5` |
| `tests/phase7_audit.rs` (new, auditor) | 43149 | 961 | `a63ceb30db382d4b` |
| `VERSION` | 6 | 1 | `87b241b275c59169` |
| `docs/versioning.md` (new) | 1941 | 36 | `453acdf639cf593e` |
| `docs/scenes.js` (new) | 80991 | 2107 | `b6f3ed888dd451a6` |
| `docs/scene.js` (updated) | 83192 | 2318 | `39bc9aba7095bb6f` |
| `docs/demo.css` (updated) | 80109 | 4139 | `068a07c72712af20` |
| `docs/demo.md` (updated) | 52147 | 839 | `9c05049902ff7dff` |
| `docs/index.html` (updated) | 95496 | 1156 | `d446e3a8b45ffe30` |
| `docs/screenshot.png` (updated) | 1371787 | — | `431cd2894f800ad1` |
| `Cargo.toml` (0.6.1) | 389 | 15 | `e5b5124e90887be9` |
| `Cargo.lock` (root 0.6.1) | 7951 | 296 | `c2e5885367701463` |
| `src/` tree (37 `.rs` = 35 modules + `lib.rs` + `tests.rs`) | — | — | `8fc3b92d635aeba8…` |
| `tests/` tree | — | — | `3905a1af1855180b…` |
| `tools/rattle-smoke/src` tree (main 21 724 B / 673 lines) | — | — | `3858904d89c813e5…` |
| `README.md` (v0.6.1 refresh) | 104384 | 530 | `64ad1388e2b7a52d` |
| `README.zh-CN.md` (v0.6.1 refresh) | 93999 | 527 | `acc5c3aed495472c` |
| `docs/local-rattle-arm64.md` (v0.6.1 refresh) | 107003 | 1453 | `ef49399806c95467` |
| `ARCHITECTURE.md` (v0.6.1) | 22882 | 325 | `0202d16554e69580` |
| `docs/verification-plan.md` (v0.6.1) | 15516 | 271 | `03ed2748a34932e3` |
| `docs/porting-roadmap.md` (v0.6.1) | 12595 | 226 | `03f89790f8d88759` |
| `docs/rattle-port-guide.md` (v0.6.1) | 65704 | 1010 | `9ad1c06af0ec03b4` |
| `docs/upstream-semantics.md` (v0.6.1) | 110516 | 1944 | `e5190f339842211c` |
| `docs/upstream-test-vectors.md` (v0.6.1) | 23218 | 472 | `577c9e3fa78713d4` |

`src/` grew from 35 to 37 `.rs` (33 → 35 modules): `wgsl_emit`,
`wgsl_pipeline`; `wgsl_emit.rs` grew 4 829 → 4 972 lines, its tests 25 → 30
during the F1/F2 fixes (two fix iterations, see F2/F3). `src/lib.rs` has the two new `pub mod`s. Doc rows
are the final v0.6.1 refresh (15:19–15:23, §7).

The first audit snapshot was pre-fix (`src` `0deb501e…`, 1877 tests, 25
wgsl_emit tests) — F1/F2 were found on it. The table above is the final
post-fix state (`src` `8fc3b92d…`, 1895 tests = 44 + 13 audit + doc 10) and
the final post-fix stage1/proof. All accepted evidence (§9) is from
`8fc3b92d…`; the 14:45–14:48 run (144 s, `0deb501e…`), the 14:51–14:54 run
(149 s, `eba33a36…`) and the interim F2 bitcast tree were superseded. Doc rows
are the final v0.6.1 refresh, including the 4-scene Render Lab gallery.

---

## 2. Scope and method

The audit is WGSL-spec and contract based, with the repository's own
documentation/versioning policy as the reference for the version and gallery
parts:

1. Read `wgsl_emit.rs`/`wgsl_pipeline.rs` headers and public API, the owner
   suites' names, and `docs/versioning.md`; compared the emitter's claims
   (precedence, re-emission stability, canonicalizing cases, literal
   spellings, error kinds) with observed behaviour.
2. Wrote **13 independent probes** in `tests/phase7_audit.rs` (emit/intermediate
   pipeline tests; no src edits): a 15-shader round-trip corpus with structural
   comparison, chained comparison/shift regressions, i32::MIN stability,
   constant-value fidelity, emit error kinds from hand-built/mutated IR,
   indentation/determinism, documented canonicalization, static gallery wiring
   and version-file checks.
3. Ran headless Chrome on `docs/index.html?scene=crystal|wave|galaxy|plasma`
   (DOM inspection + screenshots) to exercise the gallery's scene selector
   and Canvas 2D fallback.
4. Ran `cargo test --locked` before/after the fixes, and verified the fresh
   stage1 and `--proved` artifacts, hashes, symbols and theorem counts once
   the post-fix runs completed (§9–§10).
5. Looked for valid WGSL that the emitter turns into text this crate cannot
   re-parse/re-lower — that is where **F1/F2** came from.

**Out of scope / not verified:** no differential against naga or Tint; no
WebGPU/WebGL2 browser execution was possible in the auditor's headless
environment (only Canvas 2D fallback: §6); no GPU pipeline or WGSL backend
beyond this crate; performance; no full verification of the owner's
24-combination headless matrix or luminance measurements.

---

## 3. `src/wgsl_emit.rs` — IR → WGSL (4 972 lines, 30 tests)

### 3.1 Contract

`emit_module(&Module) -> Result<String, EmitError>` validates the module with
the default `ValidationOptions` first (`InvalidIr` on failure), then calls
`emit_validated(&module, &ModuleInfo, &EmitOptions)`; `EmitOptions {
indent_width }` (default 2). 15 `EmitErrorKind` variants; the header promises
"the emitter never indexes an arena without a bounds check and never panics on
malformed IR". Emission is a three-address reconstruction: non-leaf
expressions become `let _emit_tN = …;` before their first use; leaves
(literals, constants, overrides, zero values, locals/globals, arguments,
opaque handles) inline; negative literals/specials use hex floats / bitcast /
`(-2147483647i - 1i)`; generated names come from a pool that avoids every user
identifier; local `var`s are reconstructed at their first `Store`;
`CallResult`/`AtomicResult`/`WorkGroupUniformLoadResult` are bound by their
statement (`ResultUsedBeforeDefinition` otherwise). Documented deviations:
`switch` is emitted but cannot be re-parsed here; compare-exchange, memory
decorations, sub-group/unknown barriers, non-representable layouts, 16-bit
ints, abstract/non-finite literals, handle-space pointers, acceleration
structures/ray queries are clear errors; arrayed sampling argument order
follows this front end; two canonicalizing cases (matrix constructors; `let`
captured before a loop).

### 3.2 What was verified by the probes

* **Round-trip corpus (15 shaders, all stable and structurally equal):**
  minimal compute; control flow (`for`, `if/else`, `while`, `loop`/
  `continuing`/`break if`, `select`, `bitcast`, vector/array constructors,
  indexing, swizzle, helper-free); vertex+fragment with a struct IO (`@builtin
  (position) @invariant`, `@location(0) @interpolate(flat)`, u32 id); texture
  sampling (`textureSample`); storage texture `textureStore`
  (`rgba8unorm, write`); `@align`/`@size` struct layout; override-sized
  workgroup array + `@workgroup_size(W + 1u, 2)`; workgroup atomics +
  `workgroupBarrier` + `workgroupUniformLoad`; literal extremes (i32::MIN,
  u32::MAX, hex float, `-0.0`); storage/uniform bindings, private initializer,
  `arrayLength`; swizzle/compound assignment; pointer argument & `&x`/`*p`;
  matrix type + constructor + multiply; shadowed `let`/alias names; `discard`
  under `if`. For each: `compile_wgsl` deterministic, `roundtrip_wgsl`
  succeeds, first and second emission are **textually identical**, a third
  emission is a fixed point, and `assert_same_structure` compares entry point
  names/stages/workgroup sizes/overrides presence, argument counts/bindings,
  result presence/binding, helper count and all named-struct member
  layouts (names, offsets, align, size, bindings).
* **Extra round-trip cases (24 shaders, all stable & fixed-point):**
  `_ = sin(1.0)` / `_ = atomicAdd(...)` phony results, `atomicStore`/
  `atomicExchange`/`atomicMax`, `textureLoad`/`textureDimensions`/
  `textureNumLevels`, `textureSampleLevel`, `@id(7)` override, `@blend_src`
  dual-source IO, `@interpolate(perspective, centroid)`, `frag_depth`,
  `sample_mask`, array-of-array const, nested structs, a storage struct with
  a runtime array + `arrayLength(&s.data)`, private array initializer,
  `bitcast<vec4<u32>>`, vector `select`, f16/f64/i64 ops, nested loops with
  `continue` and `loop`/`break`.
* **Operator precedence at module scope** (after the F1 fix): 22
  module-scope initializers with parenthesised comparisons/equality/shifts
  round-trip stably, emitted with the required parentheses
  (`(1i < 2i) == true`, `(1i << 2u) << 3u`, …); the same for global variable
  initializers and override defaults. `does not gain parentheses` cases
  (`1i + 2i * 3i`, `1i << 2u + 1u`, `-2147483647i - 1i`) stay unprefixed by
  redundant parentheses; arithmetic left-associativity (`1i - 2i - 3i`) and
  right-nested subtraction (`7i - (2i - 3i)`) are emitted correctly.
* **Constant-value fidelity** (19 `const`s: arithmetic, shift precedence,
  bitwise, modulo/division, casts, `i32(3.9)`, float subnormal/max,
  `vec2<f32>`, `bool` `&&`/comparison): every constant's
  `semantics.constants[i].value` is `Some` and identical after the round trip
  (spot checks: `(1+2)*3-4 == 5`, `1 << 2+1 == 8`, `7-(2-3) == 8`,
  `-7/2 == -3`, `7%3 == 1`, `~0 == -1`, `(1<2)==true == true`).
* **`emit_module`/`compile_wgsl` equivalence and determinism:**
  `emit_module(&c.module) == c.wgsl`; two fresh compiles give equal
  wgsl/module/info; `compile_ir` (validate+emit the lowered module) gives the
  same wgsl/module/info.
* **Indentation options:** `EmitOptions::default().with_indent_width(4)` and
  `0` both change the text (`4`-space `var` line present), differ from the
  default, and both re-compile to a module with one entry point.
* **Documented canonicalization:** `let t = x; while (t > 0) { x = x - 1; }`
  is non-stable on the first pass (load is hoisted before the loop, then
  falls into the loop condition); the second emission is a fixed point and
  the structure is preserved. A `let` before an `if` is stable. I did not
  reproduce the documented **matrix-constructor** canonicalization in my
  samples (2×2/2×3/3×3 constructors from vectors or scalars all stable);
  it remains owner-test evidence only.
* **Error paths (all stage Emit, from hand-built/mutated IR):**
  `InvalidIr` (empty struct), `UnsupportedMemoryDecoration` (`@coherent` on a
  validated storage global), `UnsupportedBarrier` (`Barrier::SUB_GROUP`),
  `UnsupportedLayout` (hand-picked member offset 8 after f32 at 0: validator
  accepts, emitter rejects), `DuplicateName` (two constants named `A`),
  `InvalidName` (`1bad`), `ResultUsedBeforeDefinition` (a `CallResult` used by
  a `Store` that precedes the `Call`; validator has no dominance check),
  `UnsupportedAtomic` (compare-exchange result struct accepted by the
  validator under the port convention). `compile_ir` maps these to
  `PipelineStage::Emit`.
* **Literal spellings:** `const A: i32 = -2147483648;` → emitted
  `const A: i32 = -2147483648;` (unsuffixed abstract literal; `ConstInfo.value
  == Some(I32(i32::MIN))` on both sides); `u32::MAX` → `4294967295u`;
  `-0.0f` → `-0x0p+0f`; subnormal `0x1p-149f` preserved; f16 hex; i64::MIN
  written as `-9223372036854775807li - 1li` stable; function-local
  `-2147483648` uses the temp bitcast path `bitcast<i32>(2147483648u)` and is
  stable.

### 3.3 Defects found in the emitter (both fixed, re-audited)

**F1 — chained relational/equality (and shift) operators in module-scope
expressions lost their required parentheses.** `const I: bool = (1 < 2) ==
true;` compiled and emitted `const I: bool = 1i < 2i == true;`; re-parsing it
failed with `Parse: shift and relational operators require parentheses when
chained`. Pre-fix, 6 of 24 precedence probes failed, including
`true == (1 < 2)`, `(1 < 2) != false`, `(1 == 1) == true`,
`(1 == 1) == (2 == 2)`, `(1 != 2) == (3 != 4)`, and shift chains
`(1 << 2) << 3`, `(1 << 4) >> 1`. It also hit `var<private> b: bool = (1 < 2)
== true;` and `override O: bool = (1 < 2) == true;`. Function bodies were
unaffected (each relational is its own `let _emit_tN` temp). Root cause:
`wgsl_emit.rs::binary_precedence` gave `<`/`<=`/`>`/`>=` precedence 50 and
`==`/`!=` 45 (shift 60), and the Binary arm parenthesized left only on
`<` and right on `<=`, so same-class chains were emitted bare. Fix (owner):
the six relational/equality operators share one non-associative precedence
class and both comparison operands that are comparisons are parenthesized;
shifts likewise parenthesize shift operands (`binary_is_comparison`,
`global_expr_is_comparison`; ~+65 lines, +4 tests:
`parenthesizes_chained_comparisons_and_shifts_in_global_initializers`,
`min_int_literals_are_textually_stable_in_global_initializers`,
`parenthesizes_hand_built_chained_shift_and_comparison_ir`). Re-audit:
24/24 + 14/14 valid precedence probes stable now; emitted text contains
`(1i < 2i) == true` and `(1i << 2u) << 3u`; the global-init and override-default
cases are stable. See §8 F1.

**F2 — module-scope `-2147483648` was not textually stable on the first
re-emission.** `const A: i32 = -2147483648;` emitted
`const A: i32 = -((-2147483647i - 1i));`; recompiling that re-emitted
`-(-2147483647i - 1i)` (one parenthesis pair fewer; stable afterwards). The
"Re-emission stability" header listed only two canonicalizing cases and said
i32::MIN/i64::MIN literals are written via `bitcast` — that was true only for
the temp path (`append_literal_temp`), not the inline/module-scope path
(`append_literal_inline`). **Final fix:** module-scope i32::MIN is emitted as
the value-faithful unsuffixed abstract literal `-2147483648` (identical to
the source spelling: lexer accepts 2147483648 as abstract int, unary minus +
i32 concretization = i32::MIN); i64::MIN stays
`-9223372036854775807li - 1li`; `-<min>` collapses to the min spelling (no
`--`); function-body temporaries keep `bitcast<i32>(2147483648u)` /
`bitcast<i64>(9223372036854775808lu)`. Re-audit: `const A: i32 = -2147483648`
is stable, emits `const A: i32 = -2147483648;`, and the semantic value is
`Some(I32(i32::MIN))` on **both** compiles; derived constants (alias,
workgroup size, array length, override default built from an expression
involving i32::MIN) round-trip stably with all values `Some` and equal. An
intermediate version of this fix used `-bitcast<i32>(2147483648u)` in module
scope — that was stable but the mini-evaluator no longer folded it
(`ConstInfo.value == None`, cascading to derived constants), which is why the
final fix switched to the abstract literal (see F3).

---

## 4. `src/wgsl_pipeline.rs` — parse → semantics → lower → validate → emit (406 lines, 14 tests)

`compile_wgsl`, `compile_wgsl_with_options`, `compile_ir`,
`compile_ir_with_options`, `roundtrip_wgsl`, `parse_and_check`;
`Compilation { ast, semantics, module, info, wgsl }`, `CompiledIr`, `Roundtrip
{ first, second }` with `wgsl_stable()`/`is_stable()`; `PipelineStage`
(Parse/Semantics/Lower/Validate/Emit, `as_str`), `PipelineError { stage,
message, span, error }` + `message()/span()/position(source)/stage()/
semantic_errors()`, `PipelineErrorDetail` variants carrying the original error
values (all semantic errors kept).

Probes (all pass):

* **Happy path & artifacts:** minimal compute → one entry point, one
  `ModuleInfo` entry, emitted text contains `@compute` and
  `@workgroup_size(1, 1, 1)`, `entry_point_count()`/`entry_point_names()`
  work; `roundtrip_wgsl` first==second text & module; `compile_ir` reproduces
  wgsl/module/info; `parse_and_check` returns ast/sem (1 item, 1 function,
  1 entry point); a f16 module compiles under default options.
* **Every stage's error payload:** Parse (malformed `@compute fn main( {`) —
  stage Parse, detail Parse, span Some, position line 1 col 19; Semantics
  (`@compute fn main() {}`) — detail Semantics, all errors kept and sorted by
  span, message = first error, position 1:13; Lower (`override N: u32;
  var<workgroup> w: array<f32, N * 2>;`) — stage Lower, span Some, message
  mentions the override-identifier restriction; Validate
  (`compile_wgsl_with_options` f16 with `ValidationOptions::wgsl_core()`) —
  stage Validate, span None, message mentions FLOAT16; Emit (storage
  `@coherent` via `compile_ir`) — stage Emit, span None, message mentions
  memory decorations; multi-line source maps the semantic span to line 2
  column 4. `parse_and_check` fails in Parse/Semantics with the same payloads.
* **Error kinds are stage-attributed correctly** in every case; `span` is
  present exactly for Parse/Semantics/Lower and absent for Validate/Emit.

No pipeline defect was found. The pipeline is a thin, predictable wrapper:
each stage's first error is forwarded; `validate` + `emit` failures keep the
original error in `PipelineErrorDetail`.

---

## 5. Version discipline (VERSION, Cargo, docs, tags)

* `VERSION` = `0.6.1` (6 B, single line, `87b241b2…`); `Cargo.toml` `version =
  "0.6.1"`; `Cargo.lock` root `wgpu-rattle` entry `0.6.1` — all three agree
  (checked by `version_discipline_probe`).
* `docs/versioning.md` (new, 36 lines, `453acdf6…`): pre-1.0 `0.MINOR.PATCH`
  policy (MINOR = new layer/capability, PATCH = demos/docs/fixes/small additive
  helpers), VERSION as single source of truth, 6-step release checklist
  (VERSION/Cargo/Cargo.lock → refresh docs → cargo + stage1 + proof + qemu →
  independent audit → commit/push + tag/release exactly matching VERSION →
  never reuse/delete a published 0.x tag), current series v0.6.0 then v0.6.1.
* Tags in the checkout: **v0.1.0 … v0.6.0** (six tags), matching the release
  history (v0.1.0…v0.5.0 had tags; v0.6.0 added on commit `965b257`). **v0.6.1
  is not tagged yet** — expected: the v0.6.1 commit/tag is the release step
  after this audit. `git log` ends at `965b257` (v0.6.0); the v0.6.1 batch is
  uncommitted working-tree changes (new `VERSION`, `docs/versioning.md`,
  `docs/scenes.js`, two src modules, tests, docs/versioning changes).
* No script reads `VERSION` (grep: only `docs/versioning.md` mentions it;
  build/prove scripts use their own `RATTLE_RECIPE_VERSION`). The "single
  source of truth" is therefore a documentation/policy statement, enforced by
  the release checklist and the audit's checks, not by automation. Not a
  defect; note for the next release.
* README/release history: at first snapshot READMEs/index/local-rattle were
  still the v0.6.0 refresh (README 92 219 B / v0.6.0 / 1837 tests; index
  1 837) — expected while the proof was pending. After the proof the docs were refreshed
to v0.6.1 (15:19–15:23) and re-audited — see §7.

---

## 6. Render Lab gallery — `docs/scenes.js`, `docs/scene.js`, `docs/index.html`, `docs/demo.md`, `docs/demo.css`

### 6.1 Static wiring (probe `gallery_static_wiring_probe`)

* `docs/scenes.js` (new, 80 991 B, 2 107 lines, `b6f3ed88…`): registers
  `window.RattleSceneDefs` with **wave**, **galaxy**, **plasma**; each def has
  `meta` + `createWebGPU` + `createWebGL2` + `createCanvas2D` (3 occurrences
  of each factory), a default crystal scene remains in `docs/scene.js` → four
  scenes total. No `fetch(`, `XMLHttpRequest`, `http://` or `https://` in the
  file (local only, no external assets). `?scene=wave` URL hook documented in
  the file header.
* `docs/scene.js` (updated, 83 192 B, `39bc9aba…`): reads
  `window.RattleSceneDefs` into `extraDefs`, builds `SCENE_META` (crystal +
  extras), `SCENE_ORDER`, reads `?scene=` (`crystal | wave | galaxy |
  plasma`), dispatches `def.createWebGPU/createWebGL2/createCanvas2D` for
  extras and its own crystal renderers for the default, with the WebGPU →
  WebGL2 → Canvas 2D fallback chain; crystal and wave get wireframe, pitch
  limits, readout hooks; `prefers-reduced-motion` respected.
* `docs/index.html`: four `scene-tab` buttons
  (`scene-tab-crystal|wave|galaxy|plasma`), one `render-shell` with
  `data-scene="crystal"` default, `scenes.js` then `scene.js` script tags
  (defer), the hero/Render Lab copy now says "Four real rasters", the
  "What you're looking at" paragraph describes all four scenes and the
  fallback ladder.
* `docs/demo.md` (51 706 B, `74b1d82b…`): §3 "The Render Lab: a four-scene
  live GPU gallery" documents the four scenes, the `?scene=` hook, the
  WebGPU/WebGL2/2D ladder, and records the owner's headless-Chrome
  24-combination matrix (4 scenes × 3 backends × 2 viewports) with luminance
  measurements; also references `docs/scenes.js` and `docs/screenshot.png`.
  `docs/demo.css` updated for the scene tabs (78 711 B). `docs/screenshot.png`
  updated to the gallery screenshot (1 395 897 B; will be refreshed for the
  v0.6.1 numbers).

### 6.2 Runtime check (auditor, headless Chrome)

I loaded `docs/index.html?scene=crystal|wave|galaxy|plasma` with
`Google Chrome --headless=new --disable-gpu` and inspected the DOM:
`#render-shell` gets `data-backend="2d"` and `data-scene` = the requested
scene; the matching tab has `aria-selected="true"` and the other three
`false`; **zero console messages** in stderr. Screenshots at 1440×2600 (viewed
by the auditor) show the four-tab gallery and:
* `?scene=wave`: wave-grid terrain painted by the **Canvas 2D fallback**
  (`CANVAS 2D PAINTER · FALLBACK`, "LIVE RASTER / WAVE GRID"), tab selected;
* `?scene=galaxy`: spiral particle vortex painted (canvas 2D), tab selected;
* `?scene=plasma`: animated Julia-set plasma painted (canvas 2D), tab selected;
* default crystal: `data-scene="crystal"`, crystal tab selected (Canvas 2D
  fallback in headless).

This confirms the selector, tab state, scene registration and the Canvas 2D
fallback for all four scenes. **What was not verifiable here:** WebGPU and
WebGL2 runs — in this headless environment no GPU backend was available
(adding GPU flags left `data-backend="boot"`); those paths and the owner's
24-combination matrix/luminance numbers are owner-evidence only (recorded in
`docs/demo.md`), not independently reproduced. No console errors were seen in
the 4 Canvas-2D runs.

---

## 7. Docs refresh (v0.6.1)

At first snapshot the READMEs/index/local-rattle were still the v0.6.0 state
(README 92 219 B / v0.6.0 / 1837 tests; index 1 837; local-rattle 1 150 s /
2 143 080 B) while `VERSION`/Cargo were already 0.6.1 — the docs agents were
scheduled to refresh after the proof. **Final docs refresh (v0.6.1, 15:19–15:23) audited — consistent:**
`README.md` **104 384 B / 530 lines / `64ad1388…`**: English default, exactly
**8 CJK chars** (简体中文 link labels only), **171 links, 0 broken**;
`README.zh-CN.md` **93 999 B / 527 lines / `acc5c3ae…`**: 11 836 CJK chars,
175 links, 0 broken; cross-links both ways. Both: **v0.6.1**, **35 modules** /
37 `.rs`, `cargo test --locked` **1895 passed = 1885 unit/integration across
42 targets + 10 doc-tests**, 4 ignored, 0 warnings; test-mix table sums to
**1 895** (14 + 69 + 1 677 + 125 + 10; rules 1 677 = 1 633 + 44 owner; audits
125 = 112 + 13); **1205 s**, proved ELF **2 323 616 B**, `6f588ad3…`, BuildID
`6e4afe9c1ed9863a`, **956** `proof_wgpu::` symbols (855 in v0.6.0), 169/169
sums, 36-file proof crate `9daf32db…` / main 23 760 B; stage1 **143 s** (135
wgpu + 4 smoke), smoke ELF 4 517 224 B `9fa97084…` / `66ea959caafeaad5`;
12 GiB VM; `VERSION`/`versioning.md` links; four-scene gallery; emitter/
pipeline rows; **ten reports** audit table with the `phase7-review.md` row;
F1/F2 described as found-and-fixed and F3–F9 as notes; old numbers only as
labelled history. `docs/index.html` **95 496 B / 1 156 lines /
`d446e3a8…`**: 1895, 1885, 35 modules, 1205, 2 323 616, `6f588ad3`,
`6e4afe9c`, 4 517 224 `9fa97084`, `66ea959c`, 143 s, four scenes/tabs; no old
current stats; **86** `href`/`src` refs, 4 local all exist.
`docs/screenshot.png` **1 371 787 B / 1440×2600 / `431cd289…`** recaptured and
viewed: **v0.6.1**, **1895**, **1205 s / 2 323 616 B / `6f588ad3…`**, the
four-scene gallery with the Wave grid tab selected (WebGPU · 60 fps).
`docs/local-rattle-arm64.md` **107 003 B / 1 453 lines / `ef493998…`**: v0.6.1
record (1205 s, 2 323 616 B, `6f588ad3…`, `6e4afe9c…`, proof crate
`9daf32db…` 36 files, 169-line `proof/SHA256SUMS`, 12 GiB, stage1 143 s,
35-module wording, history labelled). `docs/demo.md` 52 147 B / 839 /
`9c050499…`; `docs/demo.css` 80 109 B / 4 139 / `068a07c7…`;
`ARCHITECTURE.md` 22 882 B / 325 / `0202d165…` (35 modules incl
`wgsl_emit`/`wgsl_pipeline`, v0.6.1); `docs/verification-plan.md` 15 516 B /
`03ed2748…` (1205 s / 2 323 616 B / `6f588ad3…`); `docs/porting-roadmap.md`
12 595 B / `03f89790…`; `docs/rattle-port-guide.md` 65 704 B / `9ad1c06a…`;
`docs/upstream-semantics.md` 110 516 B / `e5190f33…`;
`docs/upstream-test-vectors.md` 23 218 B / `577c9e3f…`; `docs/versioning.md`
1 941 B / `453acdf6…`; `VERSION` 0.6.1. `git log` ends at `965b257` (v0.6.0);
tags v0.1.0–v0.6.0; the v0.6.1 batch (28 working-tree entries) is uncommitted
at audit close; its commit/tag is the release step. No stale current-release
claim or broken link found.

---

## 8. Tests and coverage

`cargo test --locked` at first snapshot (pre-fix, owner suites only):
**1877 passed, 0 failed, 4 ignored, 0 warnings** = **1867 unit/integration
across 41 `Running` targets + 10 doc-tests** (42 result lines incl
`Doc-tests wgpu_rattle`). Pre-batch was 1837 = 1828 + 9. The batch added
**39 owner tests** (wgsl_emit 25, wgsl_pipeline 14) and **1 doc-test**
(`src/wgsl_pipeline.rs` line 53; doc-tests 10 passed + 4 ignored). After the
F1/F2 fixes wgsl_emit_tests grew 25 → **30** (+5 regression tests) →
owner-only **1882 = 1872 unit/integration across 41 `Running` targets + 10
doc-tests**; with the auditor's **13 probes**:
**1895 passed, 0 failed, 4 ignored, 0 warnings** = **1885 unit/integration
across 42 `Running` targets + 10 doc-tests**.

| suite | tests | bytes | lines |
|---|---:|---:|---:|
| `tests/wgsl_emit_tests.rs` | 30 | 58096 | 1649 |
| `tests/wgsl_pipeline_tests.rs` | 14 | 18326 | 445 |
| `tests/phase7_audit.rs` (auditor) | 13 | 43149 | 961 |
| **new in batch** | **44 owner + 13 audit** | | |

Logs: `/tmp/phase7-cargo-baseline.log` (1877 pre-fix),
`/tmp/phase7-cargo-after-fix.log` (1893, intermediate F2 spelling),
`/tmp/phase7-cargo-final.log` (1894, before the extra probe),
`/tmp/phase7-cargo-final2.log` (1895, final). Owner coverage: roundtrip of real
compute and vertex+fragment shaders, control flow/pointers, texture/math/
constructor builtins, overrides/workgroup size, struct layouts and extra
scalars, atomics/barriers/workgroup uniform load, literal extremes, global
precedence, shadowed locals/named bindings, generated-temporary collision
avoidance, determinism, switch text & fall-through rejection, invalid IR,
unsupported types/memory decorations/sub-group barriers, duplicate/invalid
names, unnamed constants, result-before-definition, unrepresentable layout,
unnamed struct members (emit); all pipeline stages/artifacts, error payloads,
positions, semantic-error retention, compile_ir, option gating,
parse_and_check, roundtrip stability/canonicalization (pipeline). New
post-fix emit tests include
`parenthesizes_chained_comparisons_and_shifts_in_global_initializers`,
`min_int_literals_are_textually_stable_in_global_initializers`,
`parenthesizes_hand_built_chained_shift_and_comparison_ir` and one more
(5 added). The auditor's 13 probes: 15-shader main corpus, 24-shader extra
corpus (§3.2), chained-precedence regressions, i32::MIN stability/uses,
constant-value fidelity, emit error paths, options/determinism, documented
canonicalization, gallery wiring, version discipline.

---

## 9. Rattle evidence (v0.6.1)

### 9.1 Stage 1 — final (native arm64 stage1, post-fix `src` 8fc3b92d…)

Started 14:56:22 CST (`summary date 2026-12-20T06:56:22Z`), **143 s total** per
`build/rattle-arm64/summary.txt`: 7 library interfaces + 7 library objects
cached (0 s); `wgpu` 14 + 54 + 13 + 54 = **135 s**; smoke 1 + 1 + 2 = **4 s**;
~4 s copying/logs. `src/` = `8fc3b92d…` (the final post-fix tree),
`tools/rattle-smoke/src` tree = `3858904d…` (unchanged; main 21 724 B / 673
lines).

* `build/rattle-arm64/SHA256SUMS`: **31/31 OK** (auditor ran `shasum -c`).
* smoke ELF `build/rattle-arm64/wgpu_rattle_smoke.elf`: **4 517 224 B**,
  SHA-256 `9fa970844b9b715c5a5cf4a681f7ecee08ec10e5db7075b853979b08b09d0827`,
  BuildID `66ea959caafeaad5` (x86-64 static-pie).
* **auditor ran it under qemu** (`scripts/rattle-arm64/run-linux.sh
  build/rattle-arm64/wgpu_rattle_smoke.elf`, 14:59 CST): `exit code 0`.
* smoke ELF symbols (`nm -C`): `wgsl_emit` **238**, `wgsl_pipeline` **16**,
  `naga_validate` 382, `naga_ir` 337, `wgsl_lower` 445, `wgsl_semantics` 574,
  `wgsl_parser` 207, `wgsl_interface` 145, `wgsl_const_eval` 398;
  `wgsl_pipeline::compile_wgsl`, `wgsl_emit::emit_validated` and
  `impl-Emitter::emit_module` are present.
* The smoke's new block calls `compile_wgsl(interface_source)` after the
  parse→check→lower→validate chain on the two-entry vertex+fragment source
  (return 123 on failure), i.e. the full v0.6.1 pipeline success path runs
  under qemu.

Earlier stage1 runs were superseded and are not used: 14:45–14:48 from
`0deb501e…` (144 s, pre-F1), 14:51–14:54 from `eba33a36…` (149 s, after F1,
before the final F2 spelling), and the interim F2 bitcast tree. Only the
143 s build from `8fc3b92d…` is accepted.

### 9.2 `--proved` run — final (post-fix `src` 8fc3b92d…)

* Started 14:58:51 CST (date `2026-12-20T06:58:51Z`), finished ~15:19;
  `rattle-run --proved --build-only --threads 2`: **exit 0 in 1205 s**
  (`real 20m4.763s`). VM 4 CPUs / 12 GiB, guest MemTotal **12 231 984 kB**,
  preflight ≥ 11,000,000 kB OK; log ends `RATTLE PROOF OK` / `EXIT=0`.
* proof crate: **36 `.rs` files** (35 modules + `main.rs` 23 760 B), tree
  **`9daf32dbd98ac3760093fd59f72e1176a74fd2d67c79452cfc15e4434cbfa1d3`**; from
  `src/` `8fc3b92d…` + smoke tree `3858904d…`. The auditor regenerated the
  crate from `src/` + smoke main into `/tmp/auditor-p7-regen`: same tree hash,
  `diff -rq` clean, byte-identical; main 23 760 B.
* proved ELF `build/rattle-arm64/proof/proof_wgpu.bin`: **2 323 616 B**,
  SHA-256 **`6f588ad398011654ac296c935b5edc0855535f8494838ef643958f3960829b06`**,
  BuildID **`6e4afe9c1ed9863a`** (x86-64 static-pie); **auditor ran it under
  qemu → exit 0** (15:19 CST).
* `build/rattle-arm64/proof/SHA256SUMS`: **169 entries, 169/169 OK** (178
  files = 169 listed + 9 historical manifests incl `phase-6/SHA256SUMS`).
* guest artifacts: `proof_wgpu.rtb` 6 539 214 B
  `01ce1dd34b4a089fb03a7ff36cd251201e0bfca5c97edb3c619e9ef297eff981`;
  `proof_wgpu.rtg` 1 771 389 B
  `78f220e96417e304e488b1017903ba815412c95fc217354b44d83492469e610e`;
  `proof_wgpu.theorem` **284 762 133 B**
  `41999a5a45ca0ccc2165d29ddcf543f574e7098d21210075312a4cd867fa8a37`;
  `proof_wgpu.verdict` 2 323 616 B **== `proof_wgpu.bin`** (`6f588ad3…`).
* theorem name counts (`grep -o`; hyphenated `module-name-…`): `wgsl_emit-`
  **8 190**, `wgsl_pipeline-` **7 326**, `naga_validate-` 34 211,
  `wgsl_lower-` 7 660, `naga_ir-` 91 276; `compile_wgsl` 207,
  `emit_validated` 109, `emit_module` 219, `roundtrip_wgsl` 104,
  `compile_ir` 211, `emit_module_with_options` 106, `Emitter` 1 655,
  `wgsl_emit-impl-Emitter` 641, `wgsl_pipeline-PipelineStage` 978;
  `validate_module` 111, `lower_module` 103.
* proved-ELF symbol counts: **956 distinct `proof_wgpu::` symbols** (958 `nm`
  lines; 855 in v0.6.0, 580 in v0.5.0): `wgsl_emit` **85**, `wgsl_pipeline`
  **9**, `naga_validate` 99, `wgsl_lower` 145, `naga_ir` 32, `wgsl_semantics`
  179, `wgsl_parser` 72, `wgsl_interface` 46, `wgsl_const_eval` 128. Present:
  `wgsl_pipeline::compile_wgsl`, `compile_wgsl_with_options`,
  `PipelineError::from_{parse,semantics,lower,validate,emit}`;
  `impl-Emitter::emit_module/emit_struct_decl/emit_constant_decl/
  emit_override_decl/emit_global_decl/append_global_expr/append_zero_value/
  append_binding_attrs/append_conversion/...`; `prepare_names`,
  `natural_layout`, `append_literal_inline`, `append_min_int_inline`,
  `append_f32_hex/append_f64_hex/append_f16_hex`, `statement_direct_handles`,
  `walk_block_handles`, ...; plus `lower_module`, `validate_module` and the
  earlier IR helpers. Not standalone symbols (inlined / eliminated):
  `emit_module`, `emit_validated`, `emit_module_with_options`,
  `roundtrip_wgsl`, `compile_ir`, `parse_and_check` — only
  `compile_wgsl`/`compile_wgsl_with_options` + `PipelineError::from_*`
  survive as pipeline-module symbols.

### 9.3 Reachability of the new code in the proved ELF — **partial** (F8)

The smoke (21 724 B / 673 lines) keeps the phase-6 block and adds one call:
after `parse_module` → `validate_shader_interface` → `check_module` →
`lower_module` → `validate_module` on the two-entry vertex+fragment source, it
calls `compile_wgsl(interface_source)` and expects success (returns 123 on
failure). The source is:

```wgsl
@vertex fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
```

**Executed under qemu (success path only):** the full v0.6.1 pipeline
parse→semantics→lower→validate→emit on that shader: entry-point lowering,
types f32/u32/vec4, `@builtin(vertex_index)`, `@builtin(position)`,
`@location(0)`, `vec4<f32>(literal)` constructor, `Return`; the validator's
success path; then emission of those two entries (module header, bindings,
`vec4` construction, `return`). No emitted text is re-parsed and
`roundtrip_wgsl` is not called.

**Theorem-only, not executed by the smoke:** every emitter/pipeline error path
(the 15 `EmitErrorKind`s and the 5 `PipelineStage` failure paths; none of the 5
`PipelineErrorDetail` variants is constructed); `emit_module`/`emit_module_with_options`/
`roundtrip_wgsl`/`compile_ir`/`parse_and_check` (not even called); the
emitter's reconstruction of temporaries for expressions other than the
vec4-literal/splat path, statements other than `Return`, local vars, loops,
switch, atomics, textures, calls, struct/array/matrix emission, override
expressions, workgroup-size/override emission, IO struct emission,
`@interpolate`/`@blend_src`/`@invariant` emission, layout `@align`/`@size`
emission, literal extremes/hex floats/bitcast; the validator's rejection
paths; constant/global/override rules; and ~all of the phase-6 theorem-only
list. The 8 190 / 7 326 `wgsl_emit-` / `wgsl_pipeline-` theorem name
occurrences and 85 + 9 ELF symbols are theorem/symbol evidence, not executed
behaviour.

This is the same shape as phase-5 F2 / phase-6 F9: the proved ELF has 956
`proof_wgpu::` symbols (85 emitter + 9 pipeline new) but the qemu smoke runs a
small success path. **The Rattle verdict covers memory safety of the proven
crate, not functional correctness of the emitter/pipeline; the 13 audit
probes + 44 owner tests are the behavioural evidence.**

---

## 10. Reproduce

```sh
cd /Users/xiaojun/wgpu
export PATH="$HOME/.cargo/bin:$PATH"

# 1. full suite: 1895 = 1885 unit/integration (42 targets) + 10 doc-tests, 0 warnings
cargo test --locked

# 2. auditor probes (13)
cargo test --locked --test phase7_audit

# 3. stage 1 (final, post-fix) and sums
sh scripts/rattle-arm64/build.sh
(cd build/rattle-arm64 && shasum -a 256 -c SHA256SUMS)
scripts/rattle-arm64/run-linux.sh build/rattle-arm64/wgpu_rattle_smoke.elf

# 4. proof (VM 4 CPU / 12 GiB)
scripts/rattle-arm64/prove.sh --proved --threads 2
(cd build/rattle-arm64/proof && shasum -a 256 -c SHA256SUMS)
scripts/rattle-arm64/run-linux.sh build/rattle-arm64/proof/proof_wgpu.bin
```

Useful paths: `build/rattle-arm64/{summary.txt,SHA256SUMS}`,
`build/rattle-arm64/proof/{proof-summary.txt,SHA256SUMS}`; logs
`/private/tmp/rattle-build-phase7*.log`, `/private/tmp/rattle-prove-phase7*.out`,
`run-logs/`; `src/` tree `8fc3b92d…`; proof crate `9daf32db…` (36 files, main
23 760 B);
`/Users/xiaojun/rattle/local/proof-wgpu`; auditor evidence
`/tmp/phase7-cargo-baseline.log`, `/tmp/phase7-cargo-after-fix.log`,
`/tmp/p7-wave-full.png`, `/tmp/p7-galaxy-full.png`, `/tmp/p7-plasma-full.png`,
`/tmp/p7-dom-{crystal,wave,galaxy,plasma}.html`.

---

## 11. Unverified / residual risk

* **WebGPU/WebGL2 gallery paths were not independently reproduced** in the
  auditor's headless environment (only Canvas 2D fallback; §6.2); the owner's
  24-combination matrix, luminance numbers and 60 fps claims in `docs/demo.md`
  are owner evidence. The static wiring, scene selector, tab state and Canvas
  2D fallback for all four scenes were verified.
* No differential against naga/Tint; no GPU backend or WGSL compilation beyond
  this crate's own parser/semantics. Round-trip fidelity is measured against
  this crate's front end and structural/value comparisons, not against an
  external compiler.
* Emitter subset limits (documented, not defects): `switch` text cannot be
  re-parsed here (parser lacks switch); `fall_through` rejected;
  compare-exchange, memory decorations, sub-group barriers, unsupported
  types/literals/layouts are clear errors; arrayed sampling argument order
  follows this front end; matrix-constructor canonicalization not reproduced
  in my samples.
* The audit is a sample: 13 independent probes + 44 owner tests + source
  review; not a proof of correctness. Untested corners remain (obscure image
  operations, binding arrays, blend-src, exotic literal/spelling corners).
* The intermediate F2 spelling (bitcast in module scope) would have made
  `ConstInfo.value` `None` for constants involving i32::MIN (F3); the final
  abstract-literal spelling keeps the value `Some` and equal on both sides, so
  this is resolved — no remaining value-fidelity gap was observed.
* Evidence reachability is partial (F8/§9): the smoke calls `compile_wgsl` on
  one two-entry vertex+fragment source (success path), so the emitter's
  rejection branches and most expression/statement forms are theorem/owner-test
  evidence only.
* Release state at audit close: v0.6.1 commit/tag not yet created (expected);
  `VERSION` is policy-enforced only (no script reads it).

---

## 12. Findings

### F1 — functional: chained relational/equality & shift operators in module-scope expressions lost required parentheses (found → reported → fixed → re-audited RESOLVED)

`const I: bool = (1 < 2) == true;` (also `true == (1 < 2)`, `(1 < 2) !=
false`, `(1 == 1) == true`, `(1 == 1) == (2 == 2)`, `(1 != 2) == (3 != 4)`,
`(1 >= 2) == false`, `((1 < 2) == true) != false`, `(1 << 2) << 3`,
`(1 << 4) >> 1`, and the same in `override` defaults and global variable
initializers) emitted bare chains such as `const I: bool = 1i < 2i == true;`
which the parser rejects (`shift and relational operators require parentheses
when chained`); `roundtrip_wgsl` therefore failed at Parse on valid WGSL.
Found during the audit, reported immediately; owner fixed the precedence
classes in `wgsl_emit.rs` (six comparisons = one non-associative class; shifts
= another; both operands parenthesized); tests 25 → 30. Re-audit: 24/24 + 14/14
valid precedence probes stable, emitted text parenthesized as required
(`(1i < 2i) == true`, `(1i << 2u) << 3u`), global-init/override-default cases
stable. Severity: valid WGSL → unparsable emitted WGSL (medium/high).

### F2 — minor/roundtrip: module-scope `-2147483648` drifted `-((-2147483647i - 1i))` → `-(-2147483647i - 1i)` (fixed, re-audited RESOLVED)

Third canonicalizing case not listed in the header (which named only matrix
constructors and `let` before loops) and the header's "i32::MIN literals are
written using a bitcast" held only for the temp path. Fixed: module-scope
inline literals now emit `-bitcast<i32>(2147483648u)`; roundtrip stable; value
still i32::MIN. Re-audited. (`-2147483647i - 1i`/i64::MIN-as-subtraction stay
stable as before.)

### F3 — INFO/history: intermediate F2 spelling lost `ConstInfo.value` (replaced by the final fix)

While F2 was being fixed, an intermediate spelling emitted module-scope
i32::MIN as `-bitcast<i32>(2147483648u)`. That was textually stable, but the
semantic mini-evaluator does not fold `bitcast`: `semantics.constants[i].value`
was `Some(I32(-2147483648))` on the first compile and `None` on the
round-tripped one, and constants derived from it (`const B = A`,
`const K = u32(A - A) + 4u`) also became `None` (compile/lower/roundtrip still
succeeded and values were correct). The final fix instead emits the
value-faithful abstract literal `-2147483648`, which the mini evaluator folds:
values are `Some(I32(i32::MIN))` on both sides and derived constants stay
folded and equal (checked by `emit_min_int_const_stability_probe` and
`emit_min_int_const_uses_roundtrip_probe`). This note is kept as a rationale
for the final spelling; there is no remaining value-fidelity gap for
i32::MIN constants. (Function-local i32::MIN still uses the bitcast temp
spelling; it is stable and its length is not consumed as a `ConstInfo`.)

### F4 — INFO: documented canonicalization coverage

Confirmed: `let t = x; while (t > 0) { x = x - 1; }` is non-stable on the
first pass and a fixed point after the second; a `let` before `if` is stable.
Not reproduced: matrix-constructor canonicalization (all 2×2/2×3/3×3
constructors from vectors/scalars stable in my samples) — owner-test evidence
only.

### F5 — INFO: Render Lab gallery scope

Four scenes (crystal default in `scene.js`; wave/galaxy/plasma registered in
`scenes.js`), three renderer factories each, `?scene=` selector, four tabs,
no network calls, Canvas 2D fallback renders for all four in the auditor's
headless Chrome (0 console messages). WebGPU/WebGL2 paths, the 24-combination
matrix and the luminance/60 fps measurements in `docs/demo.md` were not
independently reproduced (headless offered no GPU backend). The gallery is a
showcase, not part of the validated/proved slice (as `docs/demo.md` states).

### F6 — INFO: version discipline

`VERSION` `0.6.1` == `Cargo.toml` == `Cargo.lock` root entry; `docs/versioning.md`
(new) documents the 0.x policy, VERSION-as-source-of-truth, release checklist
and v0.6.0→v0.6.1; tags v0.1.0–v0.6.0 exist, v0.6.1 pending at release; batch
uncommitted at audit close. No script reads `VERSION` (policy-enforced only).
At first snapshot READMEs/index/local-rattle were still v0.6.0; the v0.6.1
refresh was audited afterwards (§7).

### F7 — INFO: emitter/pipeline subset limits (documented)

`switch` emitted but not re-parseable; fall-through rejected; compare-exchange
rejected; `@coherent`/`@volatile` rejected; sub-group/unknown barriers rejected;
16-bit ints, abstract/non-finite literals, handle-space pointers, acceleration
structures/ray queries unsupported; unrepresentable/unnamed layouts/members
clear errors; arrayed sampling argument order is this front end's; the
`emit_module` path validates first (malformed IR → `InvalidIr`).

### F8 — EVIDENCE CAVEAT: proved-ELF reachability (partial)

The proved ELF has 956 distinct `proof_wgpu::` symbols (85 `wgsl_emit`, 9
`wgsl_pipeline` new; 855 in v0.6.0) and the theorem has 8 190 / 7 326 name
occurrences for the two new modules, but the qemu smoke executes only
`compile_wgsl` on one two-entry vertex+fragment source (success path: no
round-trip, no error paths, no other statement/expression forms, no
switch/atomics/textures/overrides/struct IO emission). Same shape as phase-5
F2 / phase-6 F9; see §9.3.

### F9 — INFO: audit scope

Independent reviewer; only `docs/phase7-review.md` and
`tests/phase7_audit.rs` written; no src edits; expectations adjusted where my
first guess was wrong (`1 << 2 + 1 == 8`, not 9; an invalid `vec2<bool> ==`
probe removed; `let`-before-`if` is stable). Not a differential against an
external compiler; WebGPU/WebGL2 not exercised; the audit is a sample, not a
proof.
