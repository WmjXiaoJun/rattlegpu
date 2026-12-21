# rattle-wasm — raw WebAssembly bridge for the WGSL Compiler Lab

This crate compiles the real `wgpu-rattle` WGSL pipeline to
`wasm32-unknown-unknown` and exposes it to [`docs/wgsl-lab.html`](../../docs/wgsl-lab.html)
through a handful of plain `extern "C"` exports. No wasm-bindgen, no JS
mirror, no compiler logic in JavaScript.

See [`docs/wgsl-lab.md`](../../docs/wgsl-lab.md) for the full guide (page
anatomy, report JSON schema, wasm ABI, test evidence and screenshots).

## Files

| Path | Role |
|---|---|
| `src/lib.rs` | wasm ABI exports: `alloc`, `dealloc`, `compile`, `result_len`, `free_result`, `version_ptr`, `version_len` |
| `src/report.rs` | Runs `roundtrip_wgsl` / `compile_wgsl` and serializes tokens, AST (incl. module directives), semantics (directives + enabled/required extensions), IR (directives + arenas), validation, emitted WGSL, errors and the round-trip verdict; also the native plain-text summary |
| `src/ast.rs` | Walks the real `wgsl_parser` AST into the generic tree the AST tab renders |
| `src/json.rs` | Tiny hand-written JSON value/writer (no serde) |
| `src/bin/rattle-report.rs` | Native CLI over the same `report::run_report` / `run_summary` |
| `tests/presets.rs` | 12 Cargo tests: all 10 page presets (read out of `docs/wgsl-lab.js`), directives + gating, error paths, raw ABI |
| `tests/browser_check.py` | 250-check headless-Chrome acceptance test + screenshots |
| `screenshots/` | Evidence captures written by `browser_check.py` |

## Build

```sh
# from the repository root
scripts/build-wasm.sh            # builds this crate (release wasm32) and copies to docs/rattle_core.wasm
scripts/build-wasm.sh --check    # build only, leave docs/rattle_core.wasm alone
```

The script adds `-A arithmetic_overflow` to `RUSTFLAGS`: on wasm32 `usize` is
32-bit and the root crate's guarded `if value > u32::MAX as usize { value >> 32 }`
helpers contain a shift that is dead on 32-bit targets, but release rustc still
lints it. `src/` is not changed.

Current artifact (v0.9.0 usage-scope release): the wasm was built from
`src/` tree `e3567ce8…` — 36 modules incl. the new `usage_scope` module —
before audit F1. Final `src/` tree is `53b190ba…`: the F1 `is_all` fix in
`usage_scope` is not referenced by the wasm, and rebuilding from `53b190ba…`
reproduces the same hash.
`docs/rattle_core.wasm`, **905,608 B** (same size as v0.8.0), SHA-256
`90a2f040208c3bde9c7f44d89aed7ecb28d5548dac27d56a57eec3e19a092564`
(wgpu-rattle `0.9.0`, rustc 1.88, wasm32-unknown-unknown, opt-level=z, LTO,
strip, no custom sections, no imports). `Cargo.toml` / `Cargo.lock` are bumped
to `rattle-wasm` 0.9.0 + `wgpu-rattle` 0.9.0.

## Raw exports

| Export | Signature | Meaning |
|---|---|---|
| `alloc` | `(len) -> ptr` | allocate input buffer |
| `dealloc` | `(ptr, len)` | free an `alloc` buffer |
| `compile` | `(src_ptr, src_len) -> report_ptr` | run the pipeline; returns UTF-8 JSON |
| `result_len` | `() -> len` | byte length of the last report |
| `free_result` | `(ptr, len)` | free a report |
| `version_ptr` / `version_len` | `() -> ptr` / `() -> len` | static `wgpu-rattle` version string |

Protocol (see `docs/wgsl-lab.js` → `compileInWasm`):

```js
const inPtr = ex.alloc(input.length);
new Uint8Array(ex.memory.buffer, inPtr, input.length).set(input);
const outPtr = ex.compile(inPtr, input.length); // may grow memory: re-read ex.memory.buffer
ex.dealloc(inPtr, input.length);
const n = ex.result_len();
const text = new TextDecoder().decode(new Uint8Array(ex.memory.buffer, outPtr, n));
ex.free_result(outPtr, n);
const report = JSON.parse(text);
```

`compile` never traps on bad WGSL: errors are data (`{ok:false, stage, error}`).
`compile(ptr, 0)` handles an empty module.

## Test

```sh
cargo test --manifest-path tools/rattle-wasm/Cargo.toml          # 12 passed
python3 tools/rattle-wasm/tests/browser_check.py                 # 250 checks passed
cargo run --manifest-path tools/rattle-wasm/Cargo.toml --bin rattle-report -- shader.wgsl
cargo run --manifest-path tools/rattle-wasm/Cargo.toml --bin rattle-report -- shader.wgsl --raw
```

`browser_check.py` is stdlib-only Python (local `http.server` + raw-WebSocket
Chrome DevTools Protocol client; no selenium/playwright). It finds Chrome via
`CHROME` env / `--chrome` / usual paths, and writes screenshots to
`tools/rattle-wasm/screenshots/` by default.

The tool crate's `target/` is git-ignored. `Cargo.lock` only contains the
`wgpu-rattle` path dependency.
