# WGSL Compiler Lab — the real Rust WGSL pipeline in your browser

[`docs/wgsl-lab.html`](./wgsl-lab.html) is a standalone, self-contained front
end for the `wgpu-rattle` WGSL compiler. It does **not** mirror the compiler in
JavaScript. The page fetches `docs/rattle_core.wasm` — the actual
`wgpu-rattle` crate compiled to `wasm32-unknown-unknown` — and renders the JSON
report produced inside WebAssembly by the same `compile_wgsl` /
`roundtrip_wgsl` functions the Cargo test suite calls.

Type WGSL on the left. Press **Run pipeline**. On the right you get the
verdict, the seven-stage rail (Tokens → AST → Semantics → IR → Validate → Emit →
Round-trip), the selected stage's real artifact, and the exact error stage,
message, kind, line and column from the Rust `PipelineError` / `Span`.

v0.8.0 adds WGSL module directives (`enable`, `requires`, `diagnostic`). The
`directives` and `directive-gating` presets show a valid `enable
primitive_index;` + `diagnostic(off, derivative_uniformity);` module and the
same fragment rejected with `BuiltinRequiresExtension` when the `enable`
directive is missing.

v0.9.0 rebuilt the wasm from the 36-module `src/` tree at `e3567ce8…` (new
`usage_scope` module: buffer/texture usage-scope merging and compatibility,
plus its `BufferUses`/`TextureUses` bitsets; audit F1 later touched only
`usage_scope`, which the wasm does not reference). The Lab's 10 presets and
report schema are unchanged, so the wasm is the same size — only its SHA-256
(and the embedded version string) changed.

The wasm artifact was built from `src/` tree `e3567ce8…`; the **final** v0.9.0
`src/` tree is `53b190ba…` (audit F1 `is_all` fix in `usage_scope`, which the
wasm does not reference). Rebuilding from `53b190ba…` reproduces the same
`90a2f040…` hash, so the artifact is valid for the final tree.

No CDN, no external fonts, no analytics, no server round-trip: one HTML file,
one CSS file, one JS file and one wasm module.

| Path | Role |
|---|---|
| [`docs/wgsl-lab.html`](./wgsl-lab.html) | The page: hero, compiler lab, pipeline cards, "what is real" fine print, raw-report drawer |
| [`docs/wgsl-lab.css`](./wgsl-lab.css) | All styles: RattleGPU ink + mint/cyan palette, two-pane workbench, syntax colours, responsive layout, reduced-motion |
| [`docs/wgsl-lab.js`](./wgsl-lab.js) | Presets, wasm ABI client, report renderers, syntax-highlight **presentation**, editor overlay, diff view, interactions. No compiler logic |
| [`docs/rattle_core.wasm`](./rattle_core.wasm) | The v0.9.0 release wasm build of `tools/rattle-wasm` (905,608 B, SHA-256 `90a2f040…`, wgpu-rattle 0.9.0, 36 modules incl. `usage_scope`) |
| [`docs/wgsl-lab.md`](./wgsl-lab.md) | This guide |
| [`tools/rattle-wasm/`](../tools/rattle-wasm/) | The `cdylib` bridge: raw exports, manual JSON writer, AST/IR/validation serializers, native CLI, tests |
| [`scripts/build-wasm.sh`](../scripts/build-wasm.sh) | Reproducible wasm build → `docs/rattle_core.wasm`; verifies header + exports, prints size/SHA-256 |
| [`tools/rattle-wasm/tests/`](../tools/rattle-wasm/tests/) | `presets.rs` (12 Cargo tests) and `browser_check.py` (250-check headless-Chrome acceptance) |
| [`tools/rattle-wasm/screenshots/`](../tools/rattle-wasm/screenshots/) | Captured evidence: desktop lab, every stage, all failure presets, mobile, no-wasm state |

## Quick start

```sh
# from the repository root
scripts/build-wasm.sh                 # rebuild docs/rattle_core.wasm (optional: it is checked in)
python3 -m http.server -d docs 8000   # any static server works
# → http://localhost:8000/wgsl-lab.html
```

`file://` cannot fetch the wasm module; serve `docs/` over HTTP. The page
refuses to fall back to JavaScript: if `rattle_core.wasm` is missing it shows
**WASM unavailable** and how to fix it (see the `no-wasm.png` screenshot).

## What is on the page

### 1. The compiler lab

| Area | What it is |
|---|---|
| **Preset bar** | 10 WGSL presets. Clicking one replaces the editor source, updates `?preset=<id>` in the URL and runs the pipeline. `?preset=directives` and `?preset=directive-gating` deep-link to the v0.8.0 directive pair. |
| **Editor** | A real `<textarea>` (so selection, undo, IME and keyboard all work) over a syntax-highlight *overlay* and a line-number gutter. Tab inserts two spaces; ⌘/Ctrl+Enter runs; auto-run debounces edits by 340 ms and can be switched off. Errors are underlined in the overlay and marked in the gutter. |
| **Verdict** | `Compiled` / `Compiled · drift` / `Lex error` / `Parse error` / `Semantics error` / `Lowering error` / `Validation error` / `Emit error`. Shows stage, message, kind, line & column, snippet + caret, all diagnostics, IR context, and the round-trip **STABLE / UNSTABLE** stamp. |
| **Stage rail** | 7 buttons with live statuses (`ok`, `error`, `warn` for round-trip drift, `skipped`) and per-stage summaries. A failed stage auto-selects; skipped stages explain which stage stopped the pipeline. |
| **Stage panel** | The selected stage's artifact: token table with line:col, collapsible AST tree, resolved semantic program (structs/layout, functions, globals, constants, overrides), Naga-style IR (arenas, entry points, globals, types), validation result (checks, interface, stage masks), pretty emitted WGSL with copy/download, and the round-trip facts + line diff when the text drifts. |
| **Raw WASM report** | A drawer with the exact pretty-printed JSON the wasm `compile` export returned — every number, string and error on the page is read from it. |
| **Pipeline cards** | Seven cards documenting the Rust call behind each stage; each also shows the live summary and jumps to that stage. |

### 2. Presets and expected outcomes

The sources live in the `PRESETS` array at the top of
[`docs/wgsl-lab.js`](./wgsl-lab.js). The Cargo regression tests read those
exact sources out of the JS file, so the shipped presets are the tested ones.

| # | Preset id | What it exercises | Expected verdict |
|---|---|---|---|
| 01 | `particles` | `@compute` + `@workgroup_size(8, 8, 1)`, storage buffer, uniform struct, helper fn, `arrayLength`, early return, one load/store | Compiles · round-trip **stable** · 3.6 KB emitted |
| 02 | `textured` | `@vertex` + `@fragment`, `@builtin(position)`, `@location` IO, sampled texture + sampler, uniforms | Compiles · **stable** · 2.3 KB emitted |
| 03 | `switch` | `switch`/`case`/`default` end-to-end: u32 multi-selectors, `const` case values, returns inside a switch | Compiles · **stable** · 2.5 KB emitted |
| 04 | `overrides` | `override` constants, `@id(7)`, override-sized workgroup array, `@workgroup_size(WORKGROUP, 2, 1)`, `workgroupBarrier`, loop | Compiles · **stable** · 1.1 KB emitted |
| 05 | `directives` | Module directives (v0.8.0): `enable primitive_index;` + `diagnostic(off, derivative_uniformity);`; a fragment using `@builtin(primitive_index)`; directives are parsed, gated, lowered, emitted first and re-parsed in the round trip | Compiles · **stable** · 475 B emitted · 2 directives · 28 AST nodes · `enabledExtensions: ["primitive_index"]` |
| 06 | `directive-gating` | The same fragment **without** `enable primitive_index;` — the semantics layer rejects the extension-gated built-in | **Semantics error** at stage 03 · line **4**, column **7** · `BuiltinRequiresExtension` (span = `@builtin(primitive_index)`) |
| 07 | `parse-error` | Missing semicolon; parser stops at the next token | **Parse error** at stage 02 · line **13**, column **5** · `UnexpectedToken` |
| 08 | `semantic-error` | Two type mismatches collected in one run | **Semantics error** at stage 03 · **2 diagnostics** (13:23 and 14:21) · `TypeMismatch` |
| 09 | `validate-error` | Semantically valid, validator-rejected: float depth sample level | **Validation error** at stage 05 · no source span · IR context `entry point fs · expression #4 · operand #3` |
| 10 | `roundtrip-drift` | Valid twice, text differs once: a hoisted `let` temporary moves into the loop on pass 2 | Compiles · round-trip **unstable** (`Roundtrip::wgsl_stable() == false`) |

Stage prefixes: 01 Tokens (lex), 02 AST (parse), 03 Semantics, 04 IR (lower),
05 Validate, 06 Emit, 07 Round-trip.

### 3. The honesty section

The page says what is and is not real:

* **Real:** every artifact is produced by `wgpu-rattle`'s Rust code inside the
  wasm module. The JSON is assembled by `tools/rattle-wasm` from real return
  values (`Compilation`, `SemanticProgram`, `Module`, `ModuleInfo`,
  `PipelineError`, `Span`); no compiler rule is reimplemented in JS.
* **Not:** a GPU runtime, a complete WGSL implementation, upstream naga, a JS
  fallback, or the Rattle proof. The wasm is ordinary Rust compiled by rustc;
  the Rattle `--proved` verdict covers the shared crate source separately.

JavaScript does exactly three presentational things that are not compiler
logic: syntax colouring (a regex tokenizer for display only), line numbering
and a line diff for the round-trip panel. None of it decides validity.

## The pipeline behind each stage

| Stage | Rust call in `wgpu-rattle` | Artifact the page shows |
|---|---|---|
| 01 Tokens | `wgsl_lexer::lex` | Every token's text, kind, byte span → line:column, plus kind totals |
| 02 AST | `wgsl_parser::parse_module` | Real `wgsl_parser` nodes: module directives (`Enable`, `Requires`, `Diagnostic` — first, as in the grammar), structs, globals, attrs, params, statements, expressions (`FunctionDecl`, `If`, `Switch`, `Binary`, …). Node labels are source-span slices |
| 03 Semantics | `wgsl_semantics::SemanticProgram::check` | Directives + canonical enabled/required extensions, extension gating (`BuiltinRequiresExtension`), resolved structs + layouts (offset/size/align), functions/signatures, globals + address space/access, folded constants, overrides, entry points |
| 04 IR | `wgsl_lower::lower_module` | Directives carried through lowering (no spans, spelling preserved) + Naga-style arenas: types (typed handles), constants, overrides, globals + bindings, helper functions, entry points (args, bindings, workgroup size, named lets, called functions, used globals) |
| 05 Validate | `naga_validate::validate_module` | `ModuleInfo` summary: enabled/required extension lists, per-entry-point interface (locations, built-ins, stage mask, used globals, calls), expression typing count, helper-function stage masks; or the `ValidationError` + `ValidationContext` |
| 06 Emit | `wgsl_emit::emit_validated` | Canonical WGSL text: directives first (in source order), then declarations; re-emittable SSA-style temporaries, hex float literals |
| 07 Round-trip | `wgsl_pipeline::roundtrip_wgsl` | Pass 1 + pass 2 emissions (directive order included), FNV-1a-64 hashes, byte/line counts, `Roundtrip::wgsl_stable()`, and a line diff when unstable |

`roundtrip_wgsl(source)` internally calls `compile_wgsl` for the source and
again for the emitted WGSL. On success its `first: Compilation` is the single
source of truth for stages 01–06 and its `second` compilation supplies the
round-trip comparison. On failure `compile_wgsl`'s `PipelineError` is the
source of truth for stage/message/kind/span; the stages *before* the failing
one are re-run one-by-one (the same functions `compile_wgsl` calls) so their
artifacts are still available to inspect. Nothing is guessed from the source.

### Error model

* `stage`: `parse` / `semantics` / `lower` / `validate` / `emit` (the
  `PipelineError::stage`; the page maps `parse` to the lexer or parser tab
  depending on which one failed).
* `message`, `kind`, `hasSpan`, `line`, `column`, `endLine`, `endColumn`,
  `offset` (byte), `length` (bytes), and `errors[]` (all diagnostics: all
  semantic errors, every span).
* Front-end diagnostics carry a source `Span`; line/column are 1-based,
  counted in Unicode scalar values by `wgsl_lexer::Span::start_position`.
* IR validation (`naga_validate`) has no source spans by design: the page
  shows `hasSpan: false`, line/column as `null`, and the serialized
  `ValidationContext` (entry point, function, expression, operand, …).
* The page computes editor selections from line/column (not byte offsets), so
  clicking a token or a diagnostic is correct even when the source contains
  non-ASCII text.
* Lexical errors surface as `Parse` stage failures with a span
  (`lexical error: invalid character`) and mark the **Tokens** stage as the
  error.
* Extension gating is a **semantics** error: `@builtin(primitive_index)`
  without `enable primitive_index;` yields `kind: "BuiltinRequiresExtension"`,
  a span on the `@builtin(...)` attribute (for `directive-gating`: line 4,
  column 7 → 4:32) and a message that names the missing `enable` directive.
  Unknown extension names (`UnknownExtension`), duplicate/conflicting
  directives and invalid diagnostic rules are semantic errors too; misplaced
  directives and bad directive syntax are parse-stage errors.

### Round-trip stability

`Roundtrip::wgsl_stable()` compares the two emitted texts byte-for-byte.
Stable means pass 2 is identical. Unstable does **not** mean invalid: both
compilations passed parsing, semantics, lowering, validation and emission; it
only means re-emitting changed text (for `roundtrip-drift`, the emitter hoists
`let _emit_t0 = x;` before the loop on pass 1 and the re-lowered emission
places it inside the loop). The badge and the round-trip tab surface exactly
that distinction. The page never treats text drift as a compile error.

Module directives take part in the round trip: pass 1 emits them first (before
every declaration) in source order, and pass 2 re-parses that emission; the
`directives` preset is stable and its emitted WGSL begins with the same
`enable primitive_index;` / `diagnostic(off, derivative_uniformity);` pair.

## WebAssembly bridge

`tools/rattle-wasm` is a `cdylib` with a path dependency on `wgpu-rattle`
(no other dependencies, no wasm-bindgen, no wasm-bindgen-generated glue).
Exports are plain `extern "C"` functions in
[`tools/rattle-wasm/src/lib.rs`](../tools/rattle-wasm/src/lib.rs):

| Export | Signature | Meaning |
|---|---|---|
| `alloc` | `(len: usize) -> *mut u8` | allocate the input buffer (0 bytes still returns a valid pointer) |
| `dealloc` | `(ptr: *mut u8, len: usize)` | release an `alloc` buffer |
| `compile` | `(src_ptr: *const u8, src_len: usize) -> *mut u8` | run the WGSL pipeline and return a UTF-8 JSON report |
| `result_len` | `() -> usize` | byte length of the most recent report |
| `free_result` | `(ptr: *mut u8, len: usize)` | release a report buffer |
| `version_ptr` / `version_len` | `() -> *const u8` / `() -> usize` | static UTF-8 `wgpu-rattle` version (`0.9.0`) |
| `memory` | `WebAssembly.Memory` | shared linear memory |

The page uses them like this (`docs/wgsl-lab.js`, `compileInWasm`):

```js
const input = encoder.encode(source);
const inPtr = ex.alloc(input.length);
new Uint8Array(ex.memory.buffer, inPtr, input.length).set(input);
const outPtr = ex.compile(inPtr, input.length);   // may grow memory
ex.dealloc(inPtr, input.length);
const n = ex.result_len();
const text = decoder.decode(new Uint8Array(ex.memory.buffer, outPtr, n));
ex.free_result(outPtr, n);
const report = JSON.parse(text);
```

Notes:

* Re-read `ex.memory.buffer` **after** `compile` — the call may grow memory and
  detach earlier `ArrayBuffer` views.
* `compile` never traps on bad WGSL: parse / semantic / lowering / validation /
  emission failures are serialized as data, including the error stage.
* The report is a self-contained `Box<[u8]>`; `result_len` is the only state
  carried between exports (single-threaded wasm; no atomics/threads).
* `compile(src_ptr, 0)` is a valid empty-module request (the page calls it for
  an empty editor).

The report builder lives in
[`tools/rattle-wasm/src/report.rs`](../tools/rattle-wasm/src/report.rs)
(orchestration, tokens, errors, round-trip, semantics, IR, validation),
[`ast.rs`](../tools/rattle-wasm/src/ast.rs) (real AST → generic tree) and
[`json.rs`](../tools/rattle-wasm/src/json.rs) (a tiny hand-written JSON writer;
no serde). `src/bin/rattle-report.rs` is the native CLI over the same function:

```sh
cargo run --manifest-path tools/rattle-wasm/Cargo.toml --bin rattle-report -- shader.wgsl
cargo run --manifest-path tools/rattle-wasm/Cargo.toml --bin rattle-report -- shader.wgsl --raw
# or read the source from stdin with `-`
```

### JSON report shape

Top-level keys, in order: `version`, `ok`, `stage`, `source`, `summary`,
`stages` (7 items: `id, label, tag, method, status, summary`), `error`,
`tokenKinds`, `tokens`, `ast`, `semantics`, `ir`, `validation`, `emitted`,
`roundtrip`.

* `ok` — whether the first compilation succeeded. A round-trip drift report is
  still `ok: true` with `roundtrip.stable: false` and `stages[6].status: "warn"`.
* `stage` — `null` on success, otherwise the failing `PipelineStage` string;
  `"roundtrip"` when only pass 2 failed.
* `error` — `null` or `{stage, label, message, kind, hasSpan, line, column,
  endLine, endColumn, offset, length, context, errors[]}`. `errors[]` holds
  every semantic error (sorted by span) or the single diagnostic for the other
  stages. `context` is the serialized `ValidationContext` for IR-level errors.
* `tokens[]` — `{kind, text, line, column, endLine, endColumn, offset, length}`
  (`kind`: `ident | keyword | number | punct | reserved | string | doc`).
* `ast` — `null` or a generic tree `{kind, tag, label, detail, children[]}`
  derived by walking the parsed AST (node `kind` drives the tag colour family:
  `module`, `directive.*`, `decl.*`, `stmt.*`, `expr.*`). `enable` / `requires`
  / `diagnostic` directives are `directive.enable` / `directive.requires` /
  `directive.diagnostic` nodes with tags `Enable` / `Requires` / `Diagnostic`,
  placed before the declarations; a `diagnostic` node's detail carries its
  severity. A module with directives has the detail
  `"2 directives · 1 item"` and their count is included in `summary.directives`.
* `semantics` — resolved program: `counts` (incl. `directives`), `directives[]`
  (`{kind, name, severity, rule}` in source order), `enabledExtensions[]`,
  `requiredExtensions[]`, `structs[]` (layout + members with offset/size/align),
  `aliases[]`, `globals[]`, `constants[]` (folded value), `overrides[]`,
  `functions[]`, `entryPoints[]`.
  For the `directives` preset:

  ```json
  "directives": [
    {"kind": "enable", "name": "primitive_index", "severity": null, "rule": null},
    {"kind": "diagnostic", "name": "derivative_uniformity", "severity": "off", "rule": "derivative_uniformity"}
  ],
  "enabledExtensions": ["primitive_index"],
  "requiredExtensions": []
  ```

* `ir` — `counts` (incl. `directives`), `directives[]` (`{kind, name, severity}`
  — the IR directive has no spans and keeps the source spelling),
  `enabledExtensions[]`, `requiredExtensions[]`, `types[]` (handle, kind,
  display, detail, struct members), `constants[]`, `overrides[]` (incl.
  `@id`), `globals[]` (space, binding, type), `functions[]`, `entryPoints[]`
  (workgroup size, args/bindings, named expressions, used globals, called
  functions, stage mask, input/output locations & built-ins). Writable
  storage's IR access bits include `ATOMIC` as a permission superset; the page
  displays that as `read_write (+atomic)`.
* `validation` — `counts` (incl. `directives`, `enabledExtensions`,
  `requiredExtensions`), `enabledExtensions[]`, `requiredExtensions[]` and
  per-entry-point/helper-function interface info from `ModuleInfo`; `null`
  when validation failed.
* `emitted` — the pass-1 WGSL string (or `null`).
* `roundtrip` — `{stable, passes, firstLength, secondLength, firstLines,
  secondLines, firstHash, secondHash, second, error}`; `firstHash` /
  `secondHash` are FNV-1a-64 hex; `second` is the pass-2 WGSL.
* `summary` — flat numbers for quick checks (`tokens`, `astNodes`,
  `directives`, `enabledExtensions`, `irTypes`, `emittedBytes`,
  `roundtripStable`, …; `null` where the stage never ran).

`offset` / `length` are UTF-8 byte offsets, matching Rust `Span`. The page
uses `line` / `column` (Unicode-scalar columns) for editor ranges.

### Build details

```sh
scripts/build-wasm.sh            # build + copy to docs/rattle_core.wasm
scripts/build-wasm.sh --check    # build only, leave docs/ untouched
```

* Target `wasm32-unknown-unknown`, Rust 2024 (`#[unsafe(no_mangle)]`),
  `cargo build --lib --release` → `Rattle wasm` cdylib.
* Profiles in [`tools/rattle-wasm/Cargo.toml`](../tools/rattle-wasm/Cargo.toml):
  `opt-level = "z"`, `lto = true`, `codegen-units = 1`, `panic = "abort"`,
  `strip = true`.
* The script verifies the wasm magic and that `alloc`, `dealloc`, `compile`,
  `result_len`, `free_result` are exported, then prints bytes + SHA-256.
* **`RUSTFLAGS=-A arithmetic_overflow`:** on wasm32 `usize` is 32 bits, so the
  root crate's guarded `if value > u32::MAX as usize { value >> 32 }` helpers
  (`src/wgsl_semantics.rs`, `src/naga_validate.rs`) contain a `>> 32` in a
  branch that is dead on 32-bit targets. Release rustc's `arithmetic_overflow`
  lint rejects that shift; the build script allows only that lint and leaves
  the root source untouched (no `src/` edits). On native 64-bit builds the
  branch is reachable and correct.
* Current artifact (`VERSION` = 0.9.0; the wasm was built from `src/` tree `e3567ce8…` — 36 modules incl. the new `usage_scope` module — before audit F1. Final `src/` tree is `53b190ba…`: the F1 `is_all` fix is in `usage_scope`, which the wasm does not reference, and rebuilding from `53b190ba…` reproduces the same hash below):

  | | |
  |---|---|
  | file | `docs/rattle_core.wasm` |
  | bytes | **905,608** (884.4 KB — unchanged from v0.8.0) |
  | SHA-256 | `90a2f040208c3bde9c7f44d89aed7ecb28d5548dac27d56a57eec3e19a092564` |
  | exports | `alloc`, `dealloc`, `compile`, `result_len`, `free_result`, `version_ptr`, `version_len`, `memory` |
  | metadata | no name/debug custom sections (`strip = true`); imports: none |
  | crate versions | `rattle-wasm` 0.9.0 → `wgpu-rattle` 0.9.0 (`tools/rattle-wasm/Cargo.toml` + `Cargo.lock` bumped 0.8.0 → 0.9.0 for this release) |

  The SHA-256 is for this checkout's wasm; rebuilds with another rustc version
  may produce different bytes. The page computes the SHA-256 of the fetched
  wasm at runtime with `crypto.subtle` and shows it in the hero and build
  facts, so a stale `docs/rattle_core.wasm` is visible immediately.
* Why not wasm-bindgen: the ABI is five tiny integers-and-pointers exports; a
  manual JSON writer avoids a dependency graph and a second build tool. The
  only non-Rust step is the Python export check inside the build script.
* `tools/rattle-wasm/src/bin/rattle-report.rs` is a normal host binary built
  from the same library (`cargo run`/`cargo test`), which is why the report
  path has fast native regression tests and a native CLI.

## Testing

All commands below were run on this checkout (macOS arm64, Chrome 159
headless). The wasm build is deterministic for a given rustc.

### 1. Cargo tests (report builder + raw ABI)

```sh
cargo test --manifest-path tools/rattle-wasm/Cargo.toml
# 12 passed; 0 failed
```

[`tools/rattle-wasm/tests/presets.rs`](../tools/rattle-wasm/tests/presets.rs)
extracts all 10 preset sources out of `docs/wgsl-lab.js` and checks:

* every compiled preset reports 7 `ok` stages and `roundtripStable: true`;
  `version: 0.9.0`; `tokens`, `ast`, `semantics`, `ir`, `validation`,
  `emitted`, `roundtrip` serialized;
* parse error → `ok:false`, `stage:"parse"`, `line:13,column:5`,
  `UnexpectedToken`, Tokens ok / AST error / rest skipped, AST & semantic
  artifacts `null`;
* semantic error → 2 reasons, spans 13:23 and 14:21, `2 semantic errors`,
  AST still serialized, IR skipped;
* validate error → `stage:"validate"`, `hasSpan:false`, line/column `null`,
  context `entry point `fs` · expression #4 · operand #3`, semantics + IR
  retained, validation/emitted `null`;
* round-trip drift → `ok:true`, `stable:false`, `roundtrip:warn`,
  `roundtripStable:false`, both hashes and the pass-2 emission present;
* directives (v0.8.0) → `ok:true`, `roundtripStable:true`; AST has
  `directive.enable` (`Enable`) and `directive.diagnostic` (`Diagnostic`)
  nodes before the function; semantics carries the two directives plus
  `enabledExtensions:["primitive_index"]`; IR carries the same directives
  without spans; validation counts are `directives:2, enabledExtensions:1`;
  emitted WGSL begins `enable primitive_index;\ndiagnostic(off,
  derivative_uniformity);\n@fragment fn fs(@builtin(primitive_index)`; stage
  summaries say `2 directives · 1 item · 28 nodes` / `2 directives · 2 types`;
* directive gating → `ok:false`, `stage:"semantics"`,
  `kind:"BuiltinRequiresExtension"`, span `line:4,column:7` → `4:32`; the
  message says `@builtin(primitive_index)` requires the `primitive_index`
  language extension and suggests adding `enable primitive_index;`. AST is
  retained without any directive node, IR/validation/emitted are `null` and
  later stages are skipped; only once the enable directive is added does it
  compile;
* presets cover the advertised features (`@workgroup_size(8, 8, 1)`,
  `arrayLength`, vertex+fragment IO locations `[0,1]`, switch/case/default
  AST nodes, `@id(7)`/override dims, `@workgroup_size(WORKGROUP, 2, 1)`,
  `enable primitive_index;` + `diagnostic(off, derivative_uniformity);`);
* the raw `alloc → compile → result_len → free_result` ABI round-trips a
  compiling shader, a failing shader and an empty source; the version export
  is exactly `0.9.0`.

### 2. Headless Chrome acceptance test

```sh
python3 tools/rattle-wasm/tests/browser_check.py
# 250 checks passed, 0 failed
# screenshots → tools/rattle-wasm/screenshots/
```

[`tools/rattle-wasm/tests/browser_check.py`](../tools/rattle-wasm/tests/browser_check.py)
is stdlib-only: it starts a local HTTP server for `docs/`, finds Chrome
(`--chrome` or `CHROME` env), drives it over the DevTools Protocol using a
tiny raw-WebSocket client, and asserts:

* the page boots, the wasm size/SHA-256 it computes match the file on disk
  (905,608 B / `90a2f040…`), the required raw exports exist,
  `version == 0.9.0`, and the preset bar has **10** presets;
* only `wgsl-lab.html`, `wgsl-lab.css`, `wgsl-lab.js` and `rattle_core.wasm`
  are requested — all from `127.0.0.1`; **no console errors, warnings or
  exceptions** on load or through every interaction;
* all 10 presets via real button clicks: `ok`, error stage, stage status list,
  round-trip stable/unstable, verdict heading, auto-selected stage, error
  line/column/kind/count/context, and rendered output text (message, snippet,
  emitted WGSL, local diff);
* directive artifacts (v0.8.0): the AST tab shows `Enable` + `Diagnostic`
  nodes (`primitive_index`, `derivative_uniformity`, `severity off`); the
  semantics tab shows the `Module directives` block + `enabled` extension; the
  IR tab shows the carried-through directives; the validation tab shows
  `Module directives — 2 directives checked`; `directive-gating` shows
  `BuiltinRequiresExtension`, `line 4, column 7`, the suggested
  `enable primitive_index;`, and exactly one error stage;
* all 7 stage tabs for `particles`: content renders, active state, stage
  title, artifact text (token table, AST tree, semantic program, IR, validation,
  emit, round-trip);
* interactions: token click selects the exact span; AST expand/collapse;
  clicking a verdict diagnostic selects its span; typing triggers auto-run;
  auto-run off means no recompile until **Run pipeline**; **Reset** restores
  the preset; ⌘/Ctrl+Enter runs; lex error → Tokens stage + `Lex error` + 1:18;
  empty source → valid empty module; pipeline card jumps to IR; raw-report
  drawer holds the pretty wasm JSON; Copy WGSL shows the toast;
* mobile 390×844: reloads, compiles, has zero page overflow (`scrollWidth ==
  innerWidth == 390`), no console errors;
* no-wasm state: a copy of html/css/js served without `rattle_core.wasm`
  shows **WASM unavailable**, disables Run, produces no report, explains how
  to serve `docs/`, and only logs the expected 404 for `rattle_core.wasm`.

The same test run saved the evidence screenshots (in
[`tools/rattle-wasm/screenshots/`](../tools/rattle-wasm/screenshots/)):

| File | Shows |
|---|---|
| `desktop-full.png` | 1440-wide full page: hero, lab (v0.9.0 + 10 presets), pipeline cards, what's-real, footer |
| `lab-particles.png` | Default preset: Compiled, STABLE, all 7 stages ok, Emit tab |
| `lab-directives.png` | `directives` preset (v0.8.0 feature): Compiled, STABLE, emit starts with `enable primitive_index;` + `diagnostic(off, derivative_uniformity);` |
| `stage-directives-ast.png` | AST: `Enable` + `Diagnostic` nodes (pink) before the fragment |
| `stage-directives-semantics.png` | `Module directives` block (enable / diagnostic severity off) + `enabled primitive_index` |
| `stage-directives-ir.png` | IR `Module directives` carried through lowering + `enabled primitive_index` |
| `stage-directives-validation.png` | Validation checklist: `Module directives — 2 directives checked; enabled: primitive_index` |
| `lab-directive-gating.png` | `BuiltinRequiresExtension` at 4:7 with the span on `@builtin(primitive_index)` + suggestion to add the enable directive |
| `stage-tokens.png` | Token table with kinds, lexemes, line:col |
| `stage-ast.png` | AST tree (156 nodes for `particles`) |
| `stage-semantics.png` | Resolved program: entry points, functions, struct layouts |
| `stage-ir.png` | Naga-style arenas, entry/helper functions, globals, types |
| `stage-validation.png` | Validation checklist + entry-point interface |
| `stage-roundtrip.png` | Stable round-trip facts + pass-2 code |
| `lab-parse-error.png` | Parse error: stage 02, line 13 column 5, snippet + caret, AST tab error |
| `lab-semantic-error.png` | Semantics error: 2 diagnostics with spans, both marked in the editor |
| `lab-validate-error.png` | Validation error: no source span, IR context, earlier tabs still fill in |
| `lab-roundtrip-drift.png` | `Compiled · drift`, UNSTABLE stamp, pass-1 vs pass-2 line diff |
| `mobile-full.png` | 390×844 full page (no horizontal overflow) |
| `no-wasm.png` | Honest failure state when `rattle_core.wasm` is missing |

### 3. Native report smoke checks

```sh
cargo run --manifest-path tools/rattle-wasm/Cargo.toml --bin rattle-report -- shader.wgsl
cargo run --manifest-path tools/rattle-wasm/Cargo.toml --bin rattle-report -- shader.wgsl --raw | python3 -m json.tool
```

The CLI prints the same summary fields the Cargo tests assert (`status`,
`stage`, `location: line/column`, `semantic_errors`, stage counts, emitted
bytes/lines, `roundtrip`), and `--raw` prints exactly the JSON the wasm
`compile` export returns. Useful for reproducing a diagnostic without a
browser.

### Results at a glance

| Preset | `ok` | `stage` | `stable` | Evidence |
|---|---|---|---|---|
| `particles` | true | — | true | 7 ok stages; 355 tokens; 156 AST nodes; 3,667 B emitted; `fnv1a-64 cc483ef2550a7d4b` |
| `textured` | true | — | true | vertex + fragment; locations 0,1; 2.3 KB emitted |
| `switch` | true | — | true | `Switch`/`Case` nodes; default case; 2.5 KB emitted |
| `overrides` | true | — | true | `@id(7)`, override dims, `@workgroup_size(WORKGROUP, 2, 1)` |
| `directives` | true | — | true | 69 tokens; 2 directives; 28 AST nodes; 475 B emitted; `fnv1a-64 934e99a5b62ee0c`; `enabledExtensions:["primitive_index"]` |
| `directive-gating` | false | semantics | — | `BuiltinRequiresExtension` on `@builtin(primitive_index)` at 4:7 → 4:32; AST retained; message suggests `enable primitive_index;` |
| `parse-error` | false | parse | — | 13:05 `UnexpectedToken`; tokens ok; AST/IR/semantics null |
| `semantic-error` | false | semantics | — | 2 × `TypeMismatch` at 13:23 & 14:21; AST retained |
| `validate-error` | false | validate | — | `InvalidImageOperation`, no span, IR context; semantics+IR retained |
| `roundtrip-drift` | true | — | false | 283 B → 285 B; `roundtrip:warn`; both passes valid |

## Adding or changing a preset

1. Add an entry to `PRESETS` in [`docs/wgsl-lab.js`](./wgsl-lab.js):
   `{id, name, title, expect, tone: 'ok'|'error'|'warn', focus, blurb, source}`.
   Keep the WGSL in a backtick template literal with no backticks inside.
2. Add the id (and assertions) to
   [`tools/rattle-wasm/tests/presets.rs`](../tools/rattle-wasm/tests/presets.rs).
3. Add the expected snapshot to `EXPECTED` in
   [`tools/rattle-wasm/tests/browser_check.py`](../tools/rattle-wasm/tests/browser_check.py).
4. Run `cargo test --manifest-path tools/rattle-wasm/Cargo.toml` and
   `python3 tools/rattle-wasm/tests/browser_check.py`.

No wasm rebuild is needed for preset-only changes. If you change
`tools/rattle-wasm/src/**`, run `scripts/build-wasm.sh` (it copies to
`docs/rattle_core.wasm`), then re-run both tests and update the hash/size in
this guide and the "current artifact" table.

## Limits and notes

* **Chrome tested, standards-only APIs used.** WebAssembly, `fetch`,
  `TextEncoder`/`TextDecoder`, `async`/`await`, `URLSearchParams`,
  `Element.closest`, `Array.from`, `String.padStart`, `<details>`. Chrome 159
  headless on macOS arm64 is what `browser_check.py` ran; the page should work
  in current Chrome/Edge/Firefox/Safari. `crypto.subtle` is optional: if it is
  unavailable the page still runs and shows sha256 `unavailable`.
* **Needs HTTP(S).** `fetch('rattle_core.wasm')` does not work from `file://`.
  The failure state tells the reader how to serve `docs/`.
* **Not a GPU runtime.** WGSL is compiled, never executed; no WebGPU, no
  pixels. (The separate Render Lab on the main page is the GPU showcase.)
* **WGSL subset.** `wgpu-rattle`'s front end is deliberately a subset; some
  valid WGSL may be rejected or produce a lowering/validation error. Those are
  real diagnostics from the crate and are shown as such. See
  [`docs/porting-roadmap.md`](./porting-roadmap.md).
* **Naga-shaped, not naga.** The IR is this crate's Naga-31-shaped model and
  validation uses this crate's rules. Type spellings in the IR tab are a
  display formatter in `report.rs`; they are not emitted WGSL (use the Emit
  tab for the real output).
* **Round-trip stability is textual.** `wgsl_stable()` compares bytes. An
  unstable result is a valid pair of compilations that canonicalize
  differently; the badge explains that and the Round-trip tab shows the diff.
* **Directives are recorded, not enforced in full (v0.8.0).** The parser
  enforces directive syntax/ordering; semantics validates registry names,
  duplicates/conflicts, diagnostic rules and gates the listed extension-only
  built-ins (`primitive_index`, `clip_distances`, `linear_indexing` pair,
  `subgroups`). `diagnostic(off, derivative_uniformity)` is parsed, validated
  and round-tripped, but the crate has no uniformity analysis, so it does not
  silence or filter any diagnostic. Scalar extension types (`f16`, `f64`,
  `i64`, `u64`) are not gated on `enable`, and duplicate `enable` entries are
  rejected even though WGSL permits redundancy. IR directives carry no spans.
* **Wasm SHA-256 is build-specific.** It is printed by `scripts/build-wasm.sh`
  and shown at runtime from the fetched bytes; a mismatch after a rebuild is a
  signal to refresh the guide (and the page will still report the true hash).
* **RUSTFLAGS workaround.** `scripts/build-wasm.sh` passes
  `-A arithmetic_overflow` for the dead-on-wasm32 `>> 32` helpers in the root
  crate (see Build details). It does not edit `src/`. Building the tool crate
  by hand with plain `cargo build --release --target wasm32-unknown-unknown`
  will hit that lint unless you pass the same flag.
* **Chrome headless evidence, not a CI matrix.** The browser check is a local
  script (`browser_check.py`); it needs Chrome/Chromium and a display-free
  environment with `--headless=new`.

## Related documents

* [`docs/index.html`](./index.html) — main showcase: Render Lab, six-tab Validation Lab and evidence
* [`docs/demo.md`](./demo.md) — main showcase, CLI report and Render Lab
* [`docs/porting-roadmap.md`](./porting-roadmap.md) — WGSL front-end/IR scope
* [`docs/phase11-review.md`](./phase11-review.md) — independent review of the v0.9.0 usage-scope layer, wasm refresh and fresh proof
* [`docs/phase10-review.md`](./phase10-review.md) — independent review of module directives, extension gating and the v0.8.0 wasm pipeline
* [`docs/phase9-review.md`](./phase9-review.md) — independent review of this lab, the wasm bridge and the three new Validation Labs
* [`docs/phase8-review.md`](./phase8-review.md) — switch end-to-end review
* [`docs/phase7-review.md`](./phase7-review.md) — emitter & round-trip review
* [`README.md`](../README.md) — project overview, test mix and evidence
* [`ARCHITECTURE.md`](../ARCHITECTURE.md) — module map of the crate
