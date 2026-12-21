# RattleGPU demo — CLI report, Render Lab, Validation Labs and WGSL Compiler Lab

RattleGPU has three small front ends:

- **`examples/demo.rs`** — a 16-scenario terminal report that calls the real
  `wgpu_rattle` validators and exits non-zero on any mismatch. This is the
  authoritative demo.
- **`docs/index.html` + `docs/demo.css` + `docs/demo.js` + `docs/labs.js` +
  `docs/scene.js` + `docs/scenes.js`** — a self-contained, offline showcase with
  a live **Render Lab** gallery (four selectable scenes — crystal, wave grid,
  particle vortex, fractal plasma — drawn by the browser's GPU through WebGPU or
  WebGL2, with a Canvas 2D fallback) and a live six-tab Validation Lab (texture
  descriptor, copy layout, limits, texture view, vertex layout, render
  pipeline). The Validation Lab is a deliberately small JavaScript **mirror** of
  the Rust rules, not the implementation under proof; the Render Lab is a real
  browser render and a showcase, not part of the proof.
- **`docs/wgsl-lab.html`** — the standalone **WGSL Compiler Lab**: the actual
  Rust WGSL pipeline compiled to WebAssembly (`docs/rattle_core.wasm`), showing
  seven real stages (tokens → AST → semantics → IR → validate → emit →
  round-trip), ten presets and edited WGSL, with no JavaScript compiler
  mirror. See [`docs/wgsl-lab.md`](./wgsl-lab.md).

Everything here works without Rattle installed and without any network
resource. The only files the showcase page loads are the five local assets next
to `index.html` (plus a data-URI favicon); the standalone Compiler Lab loads
its own `wgsl-lab.css`, `wgsl-lab.js` and `rattle_core.wasm`.

| Path | Role |
|---|---|
| [`examples/demo.rs`](../examples/demo.rs) | 16 validation scenarios, human report, `--json`, `--quiet`, colour control |
| [`docs/index.html`](./index.html) | Showcase page: hero, Render Lab, Live Validation Lab, evidence, architecture, docs, provenance |
| [`docs/scene.js`](./scene.js) | Render Lab controller: crystal scene geometry/shaders, scene tabs, camera, quality, pause, badges and the WebGPU → WebGL2 → Canvas 2D fallback ladder |
| [`docs/scenes.js`](./scenes.js) | Render Lab gallery scenes 02–04: wave grid, particle vortex, fractal plasma — WGSL + GLSL ES 3.00 + Canvas 2D renderers, registered on `window.RattleSceneDefs` |
| [`docs/demo.css`](./demo.css) | All page styles, including the Render Lab stage/controls; dark technical theme, responsive, reduced-motion aware |
| [`docs/demo.js`](./demo.js) | Validation Lab core + models/UI for texture descriptor, copy layout and limits (shared tabs, state, presets and permalink); exports the pure model for Node |
| [`docs/labs.js`](./labs.js) | Three newer Validation Lab models + UI wiring: texture view, vertex layout and render pipeline; registers its tabs with `demo.js`; exports the pure model as `window.RattleLabs` / a Node module |
| [`docs/wgsl-lab.html`](./wgsl-lab.html) | Standalone WGSL Compiler Lab: real wasm compiler, 7 stage artifacts, 10 presets, error stages/spans, round-trip stability |
| [`docs/wgsl-lab.md`](./wgsl-lab.md) | Guide to the Compiler Lab: wasm ABI, stage artifacts, presets, build script, browser checks and screenshots |
| [`docs/rattle_core.wasm`](./rattle_core.wasm) | Real wasm build of `tools/rattle-wasm` / `wgpu-rattle` 0.9.0 — 905,608 B, SHA-256 `90a2f040…` |
| [`tools/rattle-wasm/`](../tools/rattle-wasm/) | cdylib bridge, report serializers, native CLI, 12 Cargo tests, 250-check browser test, evidence screenshots |
| [`scripts/build-wasm.sh`](../scripts/build-wasm.sh) | Reproducible wasm build → `docs/rattle_core.wasm`; verifies header/exports and prints size + SHA-256 |
| [`docs/demo.md`](./demo.md) | This guide |
| [`docs/screenshot.png`](./screenshot.png) | 1440×2600 page capture: hero + live Render Lab gallery (WebGPU, Wave grid tab selected, 60 fps) |
| [`docs/versioning.md`](./versioning.md) | Pre-1.0 release policy, `VERSION` as source of truth, release checklist; `VERSION` is `0.9.0` |

Live: <https://wmjxiaojun.github.io/rattlegpu/> (GitHub Pages enabled from `main` / `docs`; HTTP 200).

> **Current v0.9.0 — usage-scope layer (phase-11 batch) evidence (2026-12-21):**
> 2031 Cargo tests passing (2021 unit/integration + 10 passing doc-tests; 0
> failed; 4 ignored doc-tests; 47 test targets); `src/` is 36 modules / 38
> `.rs` files and the proof crate is 37 files; a full Rattle `--proved` run
> exited 0 after 1292 s on the 12 GiB VM with a 2,434,704 B
> proved ELF (SHA-256 `87073224…`, BuildID `bc2cdf68fe6ef467`). The smoke
> ELF is 4,799,616 B (`d2feec7b…`, BuildID `43850092…`), from a 154 s stage-1
> full rebuild (146 s wgpu_rattle + 5 s smoke). New in v0.9.0: the whole-resource
> usage-scope compatibility layer (`BufferUses` / `TextureUses`, `is_invalid`,
> `UsageScope`); wasm `docs/rattle_core.wasm` 905,608 B, new SHA `90a2f040…`
> (same 10 WGSL Lab presets, 12 wasm tests, 250 browser checks). See
> [`docs/phase11-review.md`](./phase11-review.md),
> [`docs/versioning.md`](./versioning.md) and
> [`docs/local-rattle-arm64.md`](./local-rattle-arm64.md).

---

## 1. Run the CLI report

```sh
cargo run --example demo
cargo run --example demo -- --json
cargo run --example demo -- --quiet
```

Rust 1.88+ and Cargo are all that is needed. The example uses only `std` and
the crate's public API — no serde, no extra dependencies. (The crate itself
has `[dependencies]` empty; `wgpu-types` is a dev-dependency of the Cargo test
oracle and is not used by the example.)

Options (`cargo run --example demo -- --help`):

| Flag | Meaning |
|---|---|
| `--json` | Print the machine-readable report (no ANSI, no table, no chatter). Takes precedence over `--quiet`. |
| `--quiet`, `-q` | Print only failing scenarios and the summary |
| `--color=auto\|always\|never` | ANSI control; default `auto` (stdout is a TTY and `NO_COLOR` is unset) |
| `--no-color` | Alias for `--color=never` |
| `--help`, `-h` | Usage |
| `--version`, `-V` | `rattlegpu-demo 0.1.0` |

Exit codes: `0` — all 16 scenarios matched their expected verdict; `1` — at
least one mismatch (the report says which); `2` — invalid command line.
`--color=always` works even when piped (useful for screenshots), e.g.:

```sh
cargo run --example demo -- --color=always | less -R
```

### What the CLI checks

Each scenario calls one or more real validators in `src/` and compares the
actual verdict with a hard-coded expectation. A rejection must also match the
expected **Rust error variant name** (e.g. `InvalidDimension`,
`UnalignedVertexStride`), so accepting a bad descriptor *and* returning the
wrong error both fail.

| # | Scenario id | Area | Input | Expected |
|---|---|---|---|---|
| 01 | `texture.valid_rgba8` | texture descriptor | `Rgba8Unorm` 64x64, 7 mips, sample 1 | accept |
| 02 | `texture.reject_bc1_width` | texture descriptor | `Bc1RgbaUnorm` width 63 | reject `InvalidDimension` (`NotMultipleOfBlockWidth`) |
| 03 | `view.valid_srgb` | texture view | `Rgba8UnormSrgb` view via `view_formats` | accept |
| 04 | `view.reject_mip_range` | texture view | 3-mip view over a 1-mip texture | reject `TooManyMipLevels` |
| 05 | `vertex.valid_interleaved` | vertex buffer layout | `Float32x3` @0 + `Float32x2` @12, stride 20 | accept |
| 06 | `vertex.reject_unaligned_stride` | vertex buffer layout | stride 18 (not a multiple of 4) | reject `UnalignedVertexStride` |
| 07 | `bind_group.valid_basic` | bind-group layout | uniform + sampler + sampled texture | accept |
| 08 | `bind_group.reject_duplicate` | bind-group layout | two entries use binding 0 | reject `ConflictBinding` |
| 09 | `dynamic_offsets.valid` | dynamic offsets | uniform @256, storage @512; max 768, align 256 | accept |
| 10 | `dynamic_offsets.reject_unaligned` | dynamic offsets | uniform offset 128 (alignment 256) | reject `UnalignedDynamicBinding` |
| 11 | `copy_range.valid` | copy range | D2 `Rgba8Unorm`, 32x32 at origin (0,0) in 64x64 | accept |
| 12 | `copy_range.reject_overrun` | copy range | 32x32 at x=48 in a 64-wide texture | reject `TextureOverrun` |
| 13 | `sampler.valid_anisotropic` | sampler | linear min/mag/mip, anisotropy 4 | accept |
| 14 | `sampler.reject_anisotropy_filter` | sampler | anisotropy 4 with `Nearest` mag filter | reject `InvalidFilterModeWithAnisotropy` |
| 15 | `limits.valid_downlevel` | limits | `downlevel_webgl2_defaults().check_limits(&defaults())` | accept |
| 16 | `limits.reject_texture_2d` | limits | required 2D extent 16384 vs allowed 8192 | reject `LimitExceeded` (synthetic label; see below) |

The mapping from scenario id to the Rust function is one-to-one with the
imports at the top of `examples/demo.rs`. The expected `max_texture_dimension_2d`
limit in scenario 16 is 8192; the scenario uses
`check_limits_with_fail_fn` to show the first violating field and how many
fields are out of bounds.

### Context the CLI assumes

Validation is context-sensitive. The CLI constructs its context explicitly so
the assumptions are visible rather than hidden in an adapter:

- `Limits::defaults()` for texture, vertex, bind-group, dynamic-offset and
  sampler scenarios.
- `features = TEXTURE_COMPRESSION_BC | TEXTURE_FORMAT_NV12` for the texture
  scenarios. No MSAA-array, no 3D-compression, no 64-bit vertex, etc.
- all `DownlevelFlags` set.
- a per-format usage / MSAA table (`format_features_for` in
  `examples/demo.rs`) matching the WebGPU-guaranteed table in
  `docs/upstream-semantics.md` §4 for the formats exercised:
  - `Rgba8Unorm`, `Rgba16Float`: all content usages; all property flags.
  - `Rgba8UnormSrgb`, `Bgra8Unorm`, `Rg8Unorm`, `Depth24Plus`, `Depth32Float`,
    `Depth24PlusStencil8`: attachment usages; all property flags.
  - `Bc1RgbaUnorm`: `COPY_SRC | COPY_DST | TEXTURE_BINDING`; no MSAA flags.
  - `NV12`: attachment usages; no MSAA flags.
- `view_formats = []` for the texture descriptor scenarios; the valid-view
  scenario passes `texture_view_formats = [Rgba8UnormSrgb]`. View validation
  uses the resolved view format's features.
- bind-group scenarios: `features = empty`, all downlevel flags, permissive
  format features (the entries only use uniform buffer, sampler and sampled
  texture types).
- `validate_texture_view` is called with the port's context (features and
  format features of the resolved view format); the copy-range and dynamic
  offset scenarios use `Limits::defaults()`.

This is the same context the JavaScript lab advertises (default limits, all
downlevel flags, BC + NV12 features, per-format usage/MSAA table), so the same
inputs should agree in both front ends. See [§6](#6-js-demo-vs-rustrattle-authority-and-scope)
for the lab's narrower scope.

### `--json` output

`--json` writes one JSON object to stdout. There is no serde: strings are
escaped by hand (`"`, `\`, control characters via `\uXXXX`, etc.).

```json
{
  "schema": "rattlegpu.demo.report.v1",
  "tool": "rattlegpu-demo",
  "version": "0.1.0",
  "generated_from": "examples/demo.rs",
  "authority": "Rust validators in src/ are authoritative; docs/demo.js is an independent browser mirror.",
  "context": {
    "limits": "Limits::defaults()",
    "features": "TEXTURE_COMPRESSION_BC | TEXTURE_FORMAT_NV12",
    "downlevel": "all DownlevelFlags",
    "format_features": "per-format WebGPU usage/MSAA table (see format_features_for)"
  },
  "summary": {
    "total": 16,
    "passed": 16,
    "failed": 0,
    "expected_accept": 8,
    "expected_reject": 8,
    "all_passed": true
  },
  "scenarios": [
    {
      "id": "texture.valid_rgba8",
      "area": "texture descriptor",
      "title": "valid RGBA8 64x64, 7 mips",
      "expected": "accept",
      "expected_error": null,
      "actual": "accept",
      "actual_error": null,
      "error": null,
      "detail": "accepted: Rgba8Unorm 64x64x1, 7 mip levels, usage RENDER_ATTACHMENT|TEXTURE_BINDING|COPY_DST",
      "pass": true
    }
  ]
}
```

Field definitions:

- `expected` / `actual`: `"accept"` or `"reject"`.
- `expected_error` / `actual_error`: outer Rust error variant name for
  rejections, else `null`.
- `error`: full `Debug` rendering of the actual error (the payload preserves
  values such as `width: 63`), else `null`.
- `detail`: the success note for accepted scenarios, else `null`.
- `pass`: expected verdict (and expected error name, when rejecting) equals
  actual.
- `all_passed` is `summary.failed == 0`; the process exit code is 0/1
  accordingly.

Quick sanity check:

```sh
cargo run --quiet --example demo -- --json | python3 -m json.tool > /dev/null && echo 'valid JSON'
cargo run --quiet --example demo -- --json | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["summary"]["failed"] == 0; print(d["summary"])'
```

> **`LimitExceeded` is a report label, not a Rust enum variant.**
> `Limits::check_limits` returns `bool`. The CLI maps a `false` result to the
> synthetic error name `LimitExceeded` so the table and JSON have a consistent
> shape. Scenario 16 shows the first failing field and the count of out-of-bounds
> fields; it never pretends the Rust API returned an error type.

### Human report

The default output is a per-area table of **expected verdict**, **actual
verdict** and **PASS/FAIL**, followed by a detail line per scenario (the
scenario id plus either the accepted note or the full Rust error). Headings and
the PASS/FAIL column use ANSI colour on a TTY (or with `--color=always`); the
table layout itself is plain text and works when piped. `--quiet` collapses to
only failures and a one-line summary. All verdicts are computed by the real
validators; none of the report text is pre-seeded.

---

## 2. Run the site locally

The site is plain static HTML/CSS/JS — there is no build step and nothing to
install. From the repository root:

```sh
python3 -m http.server -d docs 8000
# open http://localhost:8000/
```

or equivalently:

```sh
cd docs && python3 -m http.server 8000
```

Why a server? Opening `docs/index.html` directly with `file://` also works
(`demo.css`, `demo.js`, `scenes.js` and `scene.js` are relative; there are no
modules or fetches), but some browsers restrict `navigator.clipboard` and
`history.replaceState` on `file://`, and **WebGPU requires a secure context**.
`http://localhost` and `https://` always qualify (and current Chrome also
allows `file://`; it rendered WebGPU there in testing). If a browser does not
expose WebGPU on `file://`, the Render Lab automatically uses WebGL2 — still a
real GPU render. The “Copy permalink” button and URL-hash state are most
predictable over `http://localhost`. The `--json` CLI output is not embedded
in the page: the lab computes live, and the site is never rebuilt from the
Rust run.

### The standalone WGSL Compiler Lab

`docs/wgsl-lab.html` is a separate static page in the same `docs/` folder. It
does not mirror the compiler in JavaScript: it loads `docs/rattle_core.wasm` —
the actual `wgpu-rattle` crate built for `wasm32-unknown-unknown` — and shows
the real 7-stage report (tokens → AST → semantics → IR → validate → emit →
round-trip) for 10 presets and edited WGSL. v0.8.0 added module directives:
the `directives` preset compiles `enable primitive_index;` +
`diagnostic(off, derivative_uniformity);` end-to-end and the
`directive-gating` preset shows the same fragment rejected with
`BuiltinRequiresExtension` when the `enable` is missing. The wasm is rebuilt
for v0.9.0 (same size/schema, new SHA `90a2f040…`). Serve the folder over HTTP
and open <http://localhost:8000/wgsl-lab.html> (`file://` cannot fetch the
wasm).

The module is 905,608 B, SHA-256 `90a2f040208c3bde9c7f44d89aed7ecb28d5548dac27d56a57eec3e19a092564`;
rebuild it with `scripts/build-wasm.sh`, which builds `tools/rattle-wasm`. That
crate has 12 Cargo tests (`cargo test --manifest-path tools/rattle-wasm/Cargo.toml`)
and a 250-check headless browser test (`tools/rattle-wasm/tests/browser_check.py`).
The [WGSL Lab guide](./wgsl-lab.md) documents the ABI, presets, stage views
and evidence; screenshots live in
[`tools/rattle-wasm/screenshots/`](../tools/rattle-wasm/screenshots/) (for
example [`desktop-full.png`](../tools/rattle-wasm/screenshots/desktop-full.png)).
The wasm bridge and the three Validation Labs are **front-end demos**; the
wasm module is built from `src/` but is not part of the Rattle proof crate.

### Module directives and extension gating (v0.8.0)

The WGSL front end now takes module-level directives end-to-end. `enable` and
`requires` directives are parsed (first, as the grammar requires) into the AST,
validated against the extension registry — aliases canonicalised, duplicates
and `enable`/`requires` conflicts rejected — carried through `naga_ir::Module`
(`directives` without spans), emitted first in canonical order, and preserved on
the round trip. `diagnostic(off|warning|info|error, rule)` is parsed and
round-tripped, but has no filtering effect because the crate has no uniformity
analysis.

The semantics and interface layers gate the extension-only built-ins:
`primitive_index`, `clip_distances`, `linear_indexing`
(`global_invocation_index` / `workgroup_index`) and the four `subgroups`
built-ins require the matching `enable`, otherwise they fail with
`BuiltinRequiresExtension` at the `@builtin(...)` span. This closes phase-5 F3
(`primitive_index` was treated as a core fragment input before); the validator
also carries matching capability bits, including `Capabilities::SUBGROUP`.
Documented limits: scalar `f16` / `f64` / `i64` / `u64` extension types remain
ungated, `@blend_src` is not gated on `enable dual_source_blending`, and
duplicate `enable` entries are rejected even though WGSL permits redundancy.

### Usage-scope compatibility layer (v0.9.0)

`src/usage_scope.rs` is the first slice of wgpu-core's resource tracking: the
pure usage-scope compatibility rule. It defines the 16 `BufferUses` and 19
`TextureUses` bitflags (same names, bits, `INCLUSIVE`/`EXCLUSIVE`/`KNOWN` masks
as `wgpu-types` 31.0.1), `is_invalid` — the inclusive/exclusive rule
(`any(exclusive) && popcount != 1`),
plus upstream's seven-combination depth/stencil `valid_ds` override for
textures — and a whole-resource `UsageScope` with deterministic `BTreeMap`
state (`add_buffer` / `add_texture`, `merge`, queries, `clear`, lengths).
Conflicts carry `InvalidUse { current_state, new_state }`; unsupported texture
inputs (`TRANSIENT`, `COMPLEX`, `UNKNOWN`, bits outside `KNOWN`) are rejected by
a port addition, `UnsupportedTextureUses`.

Documented limits: whole-resource only — no subresource/mip/layer selectors,
`ComplexTextureState`, tracker/HAL state, command/pass/render-bundle state or
pool; errors use `u64` ids and omit mip/layer ranges; no `Display`/`Error`;
untracked-invalid first use is totalized with an empty current state. The v0.9.0
smoke block accumulates inclusive buffer/texture uses, rejects two exclusive
conflicts without changing stored state, and clears the scope.

Requirements for the page: a modern evergreen browser. It uses CSS custom
properties, grid/flex, `clamp()`, `backdrop-filter` (progressively enhanced; the
page works without it), SVG `<use>`, and no external fonts or images. JavaScript
must be enabled for the lab; all other sections (hero stats, evidence,
architecture, docs, footer) are regular HTML and readable with JS disabled.
`<noscript>` tells a visitor where the CLI is.

The Render Lab needs JavaScript plus WebGPU or WebGL2 for its GPU paths; if
neither API can be created it paints every scene with the Canvas 2D API, and
with JavaScript disabled the stage keeps its static gradient backdrop.
`prefers-reduced-motion: reduce` starts the active scene paused on a single
still frame and disables the decorative CSS animations.

The site is responsive down to a 320 px viewport (layout smoke-tested at 1440,
1200, 1000, 900, 820, 768, 760, 700, 600, 480, 390, 360 and 320 px across all
four Render Lab scenes); the header stacks, tabs wrap (the scene tabs become a
2×2 grid under 760 px), inputs become single column where needed, the
architecture output row rotates to a vertical flow, and the Render Lab stage
switches from 16:8.6 to 4:3 on phones.

---

## 3. The Render Lab: a four-scene live GPU gallery

The first section after the hero is a live gallery, not a mockup or an image:
one zero-dependency controller in `docs/scene.js` draws four selectable scenes
on a `<canvas>` with a real GPU rasteriser. The default scene (01, the
24-facet "RattleGPU crystal") is built in `scene.js`; scenes 02–04 are
registered by `docs/scenes.js` through `window.RattleSceneDefs` and reuse the
same tabs, controls, badges, quality presets and fallback ladder.

| Tab | Scene | What is drawn | Scene-specific controls |
|---|---|---|---|
| 01 | **Crystal** (default) | 24 flat-shaded facets, three tilted orbit rings, an additive starfield and a fading ground grid | Wireframe, Quality, orbit/reset |
| 02 | **Wave grid** | animated heightfield `y = f(x, z, t)` (four summed waves/ripples, analytic in WGSL and GLSL), lit as a deep-cyan→mint surface with a glowing surface lattice and an additive geometric wireframe overlay | Wireframe (dims the surface, brightens the lattice), Quality (grid 48/72/96/112), orbit/reset |
| 03 | **Particle vortex** | 3-arm spiral + halo dust: 4,000–14,000 additive instanced sprites (4,000 Low, 6,500 Medium, 9,000 Auto, 14,000 High) turning with differential rotation around a warm core | Quality (sprite count), orbit/reset |
| 04 | **Fractal plasma** | full-screen animated Julia set (`z ↦ z² + c`) with orbit-trap filaments, banded palette and flowing veins; the orbit camera state steers `c` | Quality (iteration count 44/64/80/112), steer/reset |

Every scene first tries WebGPU, then WebGL2, then Canvas 2D:

| Order | Backend | What draws the frame | Notes |
|---|---|---|---|
| 1 | **WebGPU** | WGSL vertex/fragment shaders; the crystal uses 4× MSAA + `depth24plus`; the wave grid uses a depth-tested surface plus an additive `line-list` pass; the vortex uses instanced additive quads; plasma is one full-screen triangle | used when `navigator.gpu` returns an adapter + device in a secure context (`https://` or `http://localhost`) |
| 2 | **WebGL2** | GLSL ES 3.00 equivalent of each scene (browser MSAA + depth for crystal; depth + `GL_LINES` for wave; instanced quads for vortex; fullscreen triangle for plasma) | automatic fallback if WebGPU is missing, blocked, or a shader/pipeline/context step fails |
| 3 | **Canvas 2D** | painter fallbacks: the crystal's projected, depth-sorted facets; a projected, depth-sorted wave mesh with additive lattice and stars; additive radial-gradient sprites for the vortex; a low-resolution Julia field upscaled with smoothing for plasma | last resort when neither GPU API can be created |

The canvas drawing buffer is measured from the stage's CSS box and
`devicePixelRatio` through a `ResizeObserver` (and on window resize): `Auto`
uses the device pixel ratio capped at 2×, `High (2×)` forces a 2× buffer,
`Medium` 1.25×, `Low` 1×; a 3.6M-pixel cap stops oversized buffers on huge
displays. With JavaScript disabled, the stage keeps its static gradient
backdrop and the `<noscript>` note explains the lab needs JS.

### Controls, tabs, badge and legend

- **Scene tabs** — four tabs at the top of the Render Lab shell (Crystal, Wave
  grid, Particle vortex, Fractal plasma). Clicking a tab or pressing
  `ArrowLeft/Right/Up/Down`/`Home`/`End` while a tab has focus switches the
  scene: old GPU resources are disposed, a fresh canvas is swapped in and the
  same backend ladder runs for the new scene. `?scene=wave` (or `galaxy`,
  `plasma`) opens a scene directly. The tab pattern is `role="tablist"` /
  `role="tab"` with `aria-selected` and roving `tabindex`, matching the
  Validation Lab.
- **Pause motion / Resume motion** — freezes the active scene's clock (crystal
  spin and bob, wave motion, vortex rotation, plasma zoom/rotation/drift).
  Pausing really stops the `requestAnimationFrame` loop (the FPS chip reads
  `paused`); resuming restarts it. `prefers-reduced-motion: reduce` starts on
  one still frame.
- **Wireframe** — shown only where it is meaningful (crystal and wave grid;
  hidden for the vortex and plasma). In the crystal it switches to bright
  barycentric edge lines over a dark fill (a shader-side effect, identical in
  WebGPU and WebGL2; the 2D painter strokes projected triangles). In the wave
  scene it eases the surface down and the additive lattice up; orbit rings stay
  glowing. It is a real `aria-pressed` toggle.
- **Quality** — `Auto` (device DPR up to 2×), `High (2×)`, `Medium` (1.25×),
  `Low` (1×), plus per-scene density: crystal star density 85/100/60/35% of
  the 520 star quads (a shader discard threshold); wave grid 96/112/72/48
  cells per side; vortex 9,000/14,000/6,500/4,000 sprites; plasma 80/112/64/44
  Julia iterations. The 2D painters use the same quality setting with smaller
  grids/counts/iterations.
- **Reset view** — restores the active scene's default camera (or, for plasma,
  the Julia parameter `c`): crystal yaw 15° / pitch 7°; wave 36° / 29°; vortex
  24° / 30°; plasma `c ≈ -0.72 + 0.19i`.
- **Drag to orbit / drag to steer** — pointer drags orbit the camera (crystal,
  wave, vortex) or change the Julia parameter (plasma); the canvas is
  keyboard-focusable and `ArrowLeft/Right/Up/Down` move the same controls
  (`Shift` = larger steps, `Home` or `0` resets). On touch screens horizontal
  drags orbit while vertical page scrolling is kept (`touch-action: pan-y`).
  The hint under the controls swaps with the scene and shows the live yaw/pitch
  (or `c`) readout.
- **Live badge** — the chips at the top right show the active backend
  (`WebGPU`, `WebGL2` or `Canvas 2D`), the measured FPS (500 ms window;
  `paused` while paused) and the drawing-buffer resolution in device pixels.
  The backend chip's tooltip carries the adapter or GL renderer string when
  available (e.g. `apple · metal-3` for WebGPU; the ANGLE renderer for
  WebGL2).
- **Legend** — swaps with the scene: crystal/rings/starfield/grid for the
  crystal; heightfield/lattice wire/starfield for wave; warm core/3 spiral
  arms/additive sprites for the vortex; Julia set/orbit-trap filaments/plasma
  veins for plasma.

### What is real — and what is not

- The pixels are the browser's own GPU output: `navigator.gpu.requestAdapter`
  → `requestDevice` → compiled WGSL pipelines, or the WebGL2 equivalent, or
  the Canvas 2D painter. No pre-rendered image, video, sprite sheet or remote
  asset is involved; all geometry, matrices, lighting and shader source are
  generated in `docs/scene.js` (crystal + controller) and `docs/scenes.js`
  (scenes 02–04).
- RattleGPU does **not** rasterise, compile WGSL to GPU code, or run GLSL. The
  tie-in is architectural, not a claim that these frames are validated: the
  Rust/Rattle validators gate the CPU-side WebGPU descriptors (texture formats
  and format features, copy layouts, vertex strides, render-pipeline state,
  render passes, bind-group resources, pipeline layouts, queries, command state
  and attachment-overlap identities) — the layer a WebGPU implementation
  consumes before it rasterises. The WGSL front end in `src/` (lexer, parser
  with `switch`/`case`/`default`, name resolution / type checking / layout,
  entry-point interface checks and constant evaluator) plus the Naga-style IR,
  WGSL→IR lowering, IR validator, IR→WGSL emitter and round-trip pipeline are
  an analysis layer based on the WGSL spec and naga-31 source inspection; they
  are not used by the Render Lab and do not compile or execute these scenes'
  WGSL. There is no naga crate dependency or GPU backend; the emitter produces
  WGSL text only, not executable GPU code, so shader compilation remains
  explicitly outside the proof slice (§6).
- The scenes are deterministic toy showcases: 24 flat-shaded facets, three
  tilted tori (72×6 segments each), 520 star quads plus two halo quads and a
  projected ground grid; a 4-wave heightfield grid (up to 112×112 cells, 25k
  triangles) with ~25k lattice edges; a 3-arm spiral of 9,000 additive sprites
  by default (up to 14,000); and one full-screen Julia iteration bounded to
  112 steps. All parameters are listed in the table above.

### Forcing and inspecting a backend or scene

- `?renderer=webgl2` — try WebGL2 first (then WebGPU, then Canvas 2D).
- `?renderer=2d` — try the Canvas 2D painter first.
- `?renderer=webgpu` — try WebGPU first, then fall back normally.
- `?scene=wave` — start on the Wave grid tab (`crystal`, `galaxy`, `plasma`
  also work; the two query hooks compose, e.g. `?renderer=2d&scene=plasma`).
- `window.RattleRenderLab.state()` returns live state: `scene`, `sceneLabel`,
  `backend`, `backendDetail`, `width`/`height` (drawing buffer),
  `cssWidth`/`cssHeight`, `dpr`, `fps`, `frames`, `paused`, `wireframe`,
  `wireAvailable`, `wireMix`, `quality`, `starDensity`, `yaw`, `pitch`, `time`.
- `window.RattleRenderLab.setScene('wave')` switches scene programmatically
  (returns a promise that resolves once the new renderer is installed);
  `window.RattleRenderLab.scenes` lists the available scenes.
- `await window.RattleRenderLab.probe()` draws the current canvas into a
  64×36 probe canvas and returns luminance statistics (`meanLuminance`,
  `stdLuminance`, `uniqueColorBuckets`, …). It is a convenience for smoke
  checks; the screenshot analysis in §7 is the independent visual check.

These hooks are read-only debugging helpers; visitors never need them.

---

## 4. GitHub Pages

The site is served directly from `/docs` on `main`.

URL: **<https://wmjxiaojun.github.io/rattlegpu/>**

This repository's Pages site is already configured and live (checked
2026-12-20): build type `legacy`, source branch `main`, folder `/docs`, HTTPS
enforced; the URL above returned HTTP 200. Pages rebuilds on every push to
`main`.

If Pages is ever disabled or you are setting up a fresh fork, use
Settings → Pages:

1. Open <https://github.com/WmjXiaoJun/rattlegpu/settings/pages>.
2. **Build and deployment → Source:** `Deploy from a branch`.
3. **Branch:** `main`; **folder:** `/docs`; **Save**.
4. The GitHub Pages workflow builds the site; watch the `github-pages` environment
   / Actions run. The first deploy can take a minute.
5. Open <https://wmjxiaojun.github.io/rattlegpu/> and verify the lab updates
   live (optional: `curl -sI https://wmjxiaojun.github.io/rattlegpu/`).

The equivalent one-shot API call (needs a token with `repo` scope) is
`POST /repos/WmjXiaoJun/rattlegpu/pages` with
`{"source":{"branch":"main","path":"/docs"},"build_type":"legacy"}`.

Notes:

- No build command, framework, `_config.yml`, or custom domain is required.
  `docs/index.html` is the entry point; `demo.css` and `demo.js` are loaded
  relatively.
- `docs/.nojekyll` is checked in, so Pages serves the static files directly
  (including the raw `.md` files). Links to repo Markdown still point at
  `https://github.com/WmjXiaoJun/rattlegpu/blob/main/...` so they open in
  GitHub's Markdown view.
- The page is entirely static. There are no secrets, no server, no analytics,
  and no external requests on load. The only external URLs are ordinary
  hyperlinks (GitHub, the live Pages URL in canonical/OG tags).
- If a custom domain is added later, update `<link rel="canonical">` and the
  `og:url` meta tags near the top of `docs/index.html`.

The repository README links the live demo and the screenshot below; README
edits are outside this demo guide's maintenance scope.

---

## 5. What the Live Validation Lab covers

The lab is six tabs inside one panel: 01 texture descriptor, 02 copy layout,
03 limits check (models in `docs/demo.js`), and 04 texture view, 05 vertex
layout, 06 render pipeline (models in `docs/labs.js`). Everything is offline
and updates as you type/select; no state leaves the page. The tab grid is 3×2
on desktop and 2×3 under 600 px; tab keyboard handling (arrows/Home/End) covers
all six.

The four new-style tabs all share the same advertised context: `Limits::defaults()`,
all downlevel flags, features BC + NV12, and the WebGPU-guaranteed per-format
feature table (`docs/upstream-semantics.md` §4.6). The texture view tab can
additionally toggle three features, and the render pipeline tab exposes the
seven capability gates; everything else is fixed.

### 4.1 Texture descriptor (13 ordered checks)

Counterpart: `src/texture.rs::validate_texture_descriptor`, including
`validate_texture_dimension_size`. The JS function is `validateTexture` in
`docs/demo.js`; the numbered trace shown in the result panel mirrors the
numbered comments in `src/texture.rs`.

Controls: format (10 values: `Rgba8Unorm`, `Rgba8UnormSrgb`, `Bgra8Unorm`,
`Rg8Unorm`, `Rgba16Float`, `Bc1RgbaUnorm`, `Depth24Plus`, `Depth32Float`,
`Depth24PlusStencil8`, `NV12`), dimension D1/D2/D3, width, height, layers/depth,
mip levels, sample count (0/1/2/4/8/16), and the six classic usage flags
(`COPY_SRC`, `COPY_DST`, `TEXTURE_BINDING`, `STORAGE_BINDING`,
`RENDER_ATTACHMENT`, `TRANSIENT_ATTACHMENT`).

The trace and error names follow the Rust order:

1. usage non-empty and only known bits → `InvalidUsage`
2. extents (X then Y then Z: zero before over-limit) and sample count →
   `InvalidDimension` (`Zero`, `LimitExceeded`, `InvalidSampleCount`)
3. depth/stencil and `TRANSIENT_ATTACHMENT` require D2 →
   `InvalidDepthDimension` / `InvalidDimensionUsages`
4. D1 restrictions: no compressed formats, no `RENDER_ATTACHMENT` →
   `InvalidCompressedDimension` / `InvalidDimensionUsages`
5. compressed formats: block-aligned extents → `InvalidDimension`
   (`NotMultipleOfBlockWidth/Height`); 3D BC needs the sliced-3D feature →
   `MissingFeatures` (the lab does not enable that feature)
6. `mip_level_count` in `1..=min(max_mips, 16)` → `InvalidMipLevelCount`
7. width/height multiple requirement, including the multi-planar shift
   `2 << (mip_level_count - 1)` for NV12 → `InvalidDimension`
   (`WidthNotMultipleOf`, `HeightNotMultipleOf`)
8. transient: exact `TRANSIENT_ATTACHMENT | RENDER_ATTACHMENT` usage, one mip,
   one layer → `InvalidTransientTextureUsage`,
   `InvalidTransientTextureMipLevelCount`, `InvalidTransientTextureLayerCount`
9. required features (BC, NV12; plane aspect formats) → `MissingFeatures`
10. multisampled rules, in upstream order: mips, layers, storage, render
    attachment, format MSAA flags, sample count → `InvalidMipLevelCount`,
    `InvalidDimension`, `InvalidMultisampledStorageBinding`,
    `MultisampledNotRenderAttachment`, `InvalidMultisampledFormat`,
    `InvalidSampleCount`
11. usage allowed by the supplied format-feature table → `InvalidFormatUsages`
12. `view_formats` (the lab supplies none) — pass-through
13. `texture_binding_view_dimension` (the lab supplies `None`) — pass-through

The 10 formats' usage and MSAA entries come from `FORMAT_META` in
`docs/demo.js`, transcribed from the WebGPU-guaranteed table in
`docs/upstream-semantics.md` §4. `BC` and `NV12` device features are enabled;
all other optional features are off; limits are `Limits::defaults()`; all
downlevel flags are set. The lab does **not** expose `view_formats`,
`texture_binding_view_dimension`, `STORAGE_ATOMIC` usage, or ASTC/ETC2/other
formats.

Presets and expected results (verified against the Rust validators):

| Preset | What changes | Verdict |
|---|---|---|
| valid RGBA8 texture | `Rgba8Unorm` D2 64x64, 7 mips, sample 1, render + sample + copy-dst | accept |
| compressed BC1 bad width | `Bc1RgbaUnorm` width 63, 64 high | reject `InvalidDimension` (step 5, `NotMultipleOfBlockWidth`) |
| depth D1 invalid | `Depth24Plus` D1, 64x1x1 | reject `InvalidDepthDimension` (step 3) |
| transient misconfigured | `Rgba8Unorm` with only `TRANSIENT_ATTACHMENT` | reject `InvalidTransientTextureUsage` (step 8) |
| valid NV12, 2 mips | `NV12` 64x64, 2 mips, texture binding + copy-dst | accept |
| BC1 as render target | `Bc1RgbaUnorm` with `RENDER_ATTACHMENT` | reject `InvalidFormatUsages` (step 11) |

### 4.2 Copy layout calculator

Counterpart: `src/copy.rs` — in this order:

1. `validate_texture_buffer_copy` (aspect, block size, buffer-offset alignment,
   bytes-per-row alignment)
2. `validate_linear_texture_data` (which first calls
   `get_buffer_texture_copy_info`, then checks block extents, the “must be
   specified” rules, and buffer bounds)

The JS function is `calcCopyLayout`. It uses `BigInt` for the checked-u64
arithmetic, so `row_dense`, `row_stride`, `image_stride_bytes`,
`bytes_in_copy`, `contiguous`, and the other derived fields are computed with
the same operations as the Rust code. `bytes_in_copy` and the layout fields are
shown even when a later check rejects (they are labelled provisional when the
pipeline stopped at the alignment step). Inputs: format, copy width/height/depth,
optional `bytes_per_row` and `rows_per_image`, buffer offset, buffer size, and
the `UNRESTRICTED_BYTES_PER_ROW` feature toggle. Lab context: aspect = `All`,
sample count = 1, `aligned = true`; only that one feature is switchable.

The five fields the prompt asks for are displayed in the result card, along
with `width_blocks`, `height_blocks`, `image_bytes_dense`, `image_stride_rows`,
the verdict, the Rust error name and a human reason. `contiguous` is true when
the layout has no row padding (or only one row) and no image padding (or only
one image).

Presets and expected results:

| Preset | Result |
|---|---|
| valid copy layout | `Rgba8Unorm` 64x8x1, bpr 256, rpi 8, offset 0, buffer 2048 → accept; `row_dense 256`, `row_stride 256`, `image_stride_bytes 2048`, `bytes_in_copy 2048`, `contiguous true` |
| unaligned bytes-per-row | same but bpr 260 → reject `UnalignedBytesPerRow { bytes_per_row: 260, alignment: 256 }`; arithmetic `row_stride 260`, `image_stride_bytes 2080`, `bytes_in_copy 2076` |
| missing bytes_per_row | bpr blank with 8 rows → reject `UnspecifiedBytesPerRow` |
| buffer end overrun | 2048-byte copy at offset 256 in a 2048-byte buffer → reject `BufferEndOffsetOverrun` |
| BC1 unaligned width | `Bc1RgbaUnorm` width 6 → reject `UnalignedCopyWidth` |
| feature-relaxed row stride | `Rgba8Unorm` 4x4, bpr 20, `UNRESTRICTED_BYTES_PER_ROW` on → accept (`260`-style cases pass when bpr is a multiple of the 4-byte block) |
| offset not block-aligned | `Rgba16Float` offset 4 (8-byte block) → reject `UnalignedBufferOffset` |

The copy tab does **not** model texture creation (for example, a BC1 texture
still needs `TEXTURE_COMPRESSION_BC` to exist), the direction-specific
copy-format guards (`validate_texture_copy_src/dst_format`), `validate_texture_copy_range`,
or aspect/plane selection. The Rust CLI's `copy_range.valid` / `copy_range.reject_overrun`
scenarios cover `validate_texture_copy_range`; the copy-layout pipeline is
modelled in the lab.

### 4.3 Limits check

Counterpart: `src/limits.rs::Limits::check_limits` (and
`check_limits_with_fail_fn` for the first failing field / count). The JS
function is `checkLimits`.

Controls: required profile and allowed profile (`WebGPU defaults`,
`Downlevel (GLES 3.1)`, `WebGL2 downlevel`, `Unlimited (noop backend)`), plus an
optional override of one required field. The model checks all 61 fields in the
same order as Rust's `check_limits`: maximum limits must be `<=` the allowed
value, while the two alignment minimums must be `>=` the allowed value. Rust
short-circuits at the first violation; the lab collects **all** violations in
that same order and highlights the first one (the one Rust would report first).

Presets:

| Preset | Result |
|---|---|
| WebGL2 fits WebGPU defaults | accept (required WebGL2, allowed WebGPU defaults) |
| WebGPU defaults vs WebGL2 | reject: 23 of 61 fields out of bounds; first `max_texture_dimension_1d: 8192 > 2048` |
| require 16K 2D texture | reject `max_texture_dimension_2d: 16384 > 8192` |
| require 64-byte alignment | reject `min_uniform_buffer_offset_alignment: 64 < 256` (minimums must be `>=`) |
| unlimited adapter | accept (defaults inside the unlimited profile) |

The 61-field defaults/overrides were transcribed from `src/limits.rs`
(`LIMIT_KEYS`, `LIMIT_DEFAULTS`, `LIMIT_DOWNLEVEL_OVERRIDES`,
`LIMIT_WEBGL2_OVERRIDES` in `docs/demo.js`). `unlimited()` values are built
from the same rule as the Rust code (`i32::MAX` for maximums, 32 for the two
alignment minimums). The lab does not model `or_better_values_from`,
`or_worse_values_from`, `using_*`, or the other limits operations.

### 4.4 Texture view (15 ordered checks)

Counterpart: `src/view.rs::validate_texture_view`, `resolve_texture_view_defaults`
and `resolve_texture_view_usage`. The JS functions are `validateTextureView`,
`viewInputFromState` and `runViewPreset` in `docs/labs.js`; the hash state key
is `view`. The source texture descriptor is **assumed to exist** — this tab
mirrors view creation, not texture creation.

Controls:

- source texture: format (12 values: the texture tab's 10 plus `Stencil8` and
  `R8Unorm`, which appear as aspect-specific/plane view formats), dimension
  D1/D2/D3, width, height, layers/depth, mip levels, sample count (1/2/4/8),
  and a usage preset (`RA | TB | COPY_DST`, `TB | COPY_DST`,
  `RA | TB | STORAGE_BINDING`, `RA | TRANSIENT_ATTACHMENT`; RA =
  `RENDER_ATTACHMENT`, TB = `TEXTURE_BINDING`);
- view descriptor: format (`None` = `aspect_specific_format` then the texture
  format), dimension (`None` = the texture's default view dimension), aspect
  (`All`, `DepthOnly`, `StencilOnly`, `Plane0`, `Plane1`, `Plane2`), base mip,
  mip count (blank = rest), base layer, layer count (blank = rest), view usage
  (`None` = the texture's full usage, or an explicit subset), swizzle
  (`identity`, `bgra`, `alpha-to-red`), and one optional
  `texture.view_formats` entry;
- feature toggles: `TEXTURE_COMPONENT_SWIZZLE`, `MULTISAMPLE_ARRAY`,
  `MULTIVIEW` (BC + NV12 are always on).

Checks, in order (first failure wins):

1. non-identity swizzle requires `TEXTURE_COMPONENT_SWIZZLE` →
   `MissingFeatures`
2. resolve defaults: format (`aspect_specific_format`, else texture format),
   dimension (`default_view_dimension`), mip count (`texture.mip_level_count
   - base_mip_level`), array layer count (1 for D1/D2/D3, 6 for Cube, rest for
   D2Array/CubeArray)
3. resolve usage: empty → texture usage; explicit usage must be a subset →
   `InvalidTextureViewUsage`; on a transient texture it must equal the texture
   usage exactly → `InvalidTransientTextureViewUsage`
4. resolved format required features → `MissingFeatures`
5. resolved format allowed usages: `RENDER_ATTACHMENT` →
   `TextureViewFormatNotRenderable`, `STORAGE_BINDING` →
   `TextureViewFormatNotStorage`
6. aspect valid for the source format → `InvalidAspect`
7. `TextureAspect::All` on a multi-planar resolved format →
   `MultiplanarFullTexture`
8. `All`: a changed format must be in `texture.view_formats` →
   `FormatReinterpretation`; sub-aspect: the format must equal
   `aspect_specific_format` → `WrongAspectReinterpretation`
9. multisampled textures may only be viewed as D2, or D2Array with
   `MULTISAMPLE_ARRAY` → `InvalidMultisampledTextureViewDimension`
10. view/texture dimension compatibility → `InvalidTextureViewDimension`
11. layer counts per dimension: 1 for D1/D2/D3 → `InvalidArrayLayerCount`;
    6 for Cube → `InvalidCubemapTextureDepth`; a multiple of 6 for CubeArray →
    `InvalidCubemapArrayTextureDepth`; D2Array is unconstrained
12. Cube/CubeArray require square base-texture width and height →
    `InvalidCubeTextureViewSize`
13. mip level count: zero → `ZeroMipLevelCount`; range end beyond the
    texture's mip count → `TooManyMipLevels`
14. array layer count: zero → `ZeroArrayLayerCount`; range end beyond the
    texture's layer count → `TooManyArrayLayers`
15. render extent result (never an error): the not-renderable reasons are
    checked in upstream order — `Usage`, `Dimension`, `MipLevelCount`,
    `ArrayLayerCount`, `Aspects`, `Swizzle` — and shown in the result card.
    A view can be **accepted** while the render extent is `Err(reason)`.

The result card shows the resolved `TextureViewInfo` fields: resolved format,
dimension, `hal_format` (the combined depth-stencil format for a component
view), resolved usage, aspects, mip/layer ranges and ends, sample count, render
extent (or the not-renderable reason), and the swizzle. The trace follows the
15 steps above.

Presets and expected results:

| Preset | What changes | Verdict |
|---|---|---|
| valid RGBA8 view | Rgba8Unorm D2 64x64, 1 mip, default range | accept; render extent 64x64x1 |
| sRGB reinterpret (listed) | view format `Rgba8UnormSrgb`, listed in `view_formats` | accept; resolved Rgba8UnormSrgb, render extent 64x64x1 |
| sRGB reinterpret (not listed) | view format `Rgba8UnormSrgb`, `view_formats` empty | reject `FormatReinterpretation` (step 8) |
| full mip chain (not renderable) | 4-mip texture viewed with the default full range | accept; not renderable `MipLevelCount(4)` |
| cube view, 6 layers | 6 layers, view dimension Cube | accept; not renderable `Dimension(Cube)` |
| cube on non-square texture | 64x32, 6 layers, Cube | reject `InvalidCubeTextureViewSize` (step 12) |
| mip range past base | 1 mip, explicit mip count 3 | reject `TooManyMipLevels` (step 13) |
| MSAA array view (no feature) | sample_count 4, 2 layers, D2Array, no `MULTISAMPLE_ARRAY` | reject `InvalidMultisampledTextureViewDimension` (step 9) |
| swizzle without feature | `bgra` swizzle, feature off | reject `MissingFeatures(TEXTURE_COMPONENT_SWIZZLE)` (step 1) |
| depth aspect of D24S8 | D24S8 texture, aspect DepthOnly | accept; resolved `Depth24Plus`, `hal_format` D24S8; not renderable `Aspects(DEPTH)` |
| NV12 plane 0 view | NV12, Plane0, 1 of 2 mips | accept; resolved `R8Unorm`, render extent 64x64x1 |
| transient texture, narrowed usage | transient usage, view usage RENDER_ATTACHMENT | reject `InvalidTransientTextureViewUsage` (step 3) |
| storage view of sRGB format | Rgba8UnormSrgb, texture/view usage STORAGE_BINDING | reject `TextureViewFormatNotStorage` (step 5) |
| invalid aspect for format | Rgba8Unorm, aspect DepthOnly | reject `InvalidAspect` (step 6) |

Verdict flips worth trying: tick `TEXTURE_COMPONENT_SWIZZLE` on the swizzle
preset → accepted but not renderable (`Swizzle`); tick `MULTISAMPLE_ARRAY` on
the MSAA array preset → accepted, not renderable (`ArrayLayerCount(2)`); tick
`MULTIVIEW` as well → renderable 64x64x1.

### 4.5 Vertex layout (default limits)

Counterpart: `src/vertex.rs::validate_vertex_buffers` / `validate_vertex_steps`.
JS: `validateVertexLayout`, `vertexInputFromState`, `runVertexPreset` in
`docs/labs.js`; hash state key `vertex`. Limits are fixed to `Limits::defaults()`:
`max_vertex_buffers` 8, `max_vertex_attributes` 16,
`max_vertex_buffer_array_stride` 2048; `VERTEX_ALIGNMENT` is 4.

Controls: the `VERTEX_ATTRIBUTE_64BIT` feature toggle, and a dynamic list of
buffers. Each buffer has a “slot used” checkbox (`Some` layout vs a `None`
slot), `array_stride`, `step_mode` (Vertex/Instance), and any number of
attributes (format among all **46** `VertexFormat` variants with their exact
`size()`, byte offset, shader location). Buffers and attributes can be added
and removed; the UI caps buffers at 12 and attributes per buffer at 16.

Checks, in order:

1. `buffers.len() > max_vertex_buffers` → `TooManyVertexBuffers` (None slots
   count toward the limit)
2. for each buffer in input order (None slots skipped):
   a. `array_stride > max_vertex_buffer_array_stride` → `VertexStrideTooLarge`
   b. `array_stride % 4 != 0` → `UnalignedVertexStride`
   c. `max_stride` = `array_stride`, or the stride limit when stride is 0
   d. first attribute pass: `offset + format.size() > max_stride` →
      `VertexAttributeStrideTooLarge`; `offset % min(size, 4) != 0` →
      `InvalidVertexAttributeOffset`; `shader_location >= 16` →
      `VertexAttributeLocationTooLarge`; track `last_stride`
   e. second attribute pass: `offset >= 0x10000000` →
      `InvalidVertexAttributeOffset`; Float64* without the feature →
      `MissingFeatures(VERTEX_ATTRIBUTE_64BIT)`; a location already seen in
      any buffer → `ShaderLocationClash`
3. `total_attributes > max_vertex_attributes` → `TooManyVertexAttributes`
   (defensive upstream check; unreachable with consistent limits because
   locations are unique and below 16)

The result card lists the derived `VertexStep` values per buffer — `stride`,
`max_stride`, `last_stride` and `mode` — plus every attribute's
`format @ offset → end` and shader location, and a dynamic trace in the exact
evaluation order (stride checks, first and second pass per attribute across
buffers, then the total).

Presets:

| Preset | What changes | Verdict |
|---|---|---|
| valid interleaved layout | stride 20, Float32x3@0, Float32x2@12 | accept; last_stride 20 |
| vertex + instanced buffers | 2 buffers: stride 24 (Vertex) + stride 16 (Instance) | accept |
| zero stride (bounded by limit) | stride 0, Float32x3@0 | accept; max_stride 2048, last_stride 12 |
| unaligned stride (18) | stride 18 | reject `UnalignedVertexStride` (index 0) |
| stride 2052 > 2048 | stride 2052 | reject `VertexStrideTooLarge` (given 2052, limit 2048) |
| attribute past stride | stride 20, Float32x3@12 → end 24 | reject `VertexAttributeStrideTooLarge` (given 24, limit 20) |
| misaligned attribute offset | Float32x2@2 (alignment 4) | reject `InvalidVertexAttributeOffset` (offset 2) |
| duplicate location across buffers | buffer 0 and buffer 1 both use location 0 | reject `ShaderLocationClash(0)` |
| Float64 without feature | Float64x2 attribute, feature off | reject `MissingFeatures(VERTEX_ATTRIBUTE_64BIT)` |
| shader location 16 | Float32x4@0, location 16 | reject `VertexAttributeLocationTooLarge` (limit 16) |
| 9 slots (one None) > 8 | 9 buffer slots, the last a `None` slot | reject `TooManyVertexBuffers` (given 9, limit 8) |

Notes: a zero stride is bounded by the 2048 limit, not by zero; the
`offset >= 0x10000000` second-pass check is unreachable under the default
stride limit (the end-offset check fires first), exactly as the Rust module
documents; ticking `VERTEX_ATTRIBUTE_64BIT` turns the Float64 preset accepted.

### 4.6 Render pipeline (fixed-function state)

Counterpart: `src/pipeline.rs::validate_render_pipeline_state` and its
sub-validators. JS: `validateRenderPipeline`, `pipelineInputFromState`,
`runPipelinePreset` in `docs/labs.js`; hash state key `pipeline`. The context is
`Limits::defaults()` (`max_color_attachments` 8,
`max_color_attachment_bytes_per_sample` 32), features BC + NV12, and the seven
capability gates: `DEPTH_CLIP_CONTROL`, `POLYGON_MODE_LINE`,
`POLYGON_MODE_POINT`, `CONSERVATIVE_RASTERIZATION`, `DUAL_SOURCE_BLENDING`
(features, off by default) and `INDEPENDENT_BLEND`, `DEPTH_BIAS_CLAMP`
(downlevel flags, **on** by default because the shared context enables all
downlevel flags). Shader modules, interfaces, pipeline layout and multiview
masks are outside this slice.

Controls: topology, `strip_index_format` (None/Uint16/Uint32), front face, cull
mode, polygon mode, `unclipped_depth`, `conservative`; `multisample.count`
(0/1/2/3/4/8/16/32 — the pinned upstream code reads only `count`; `mask` and
`alpha_to_coverage_enabled` are not validated and not exposed); a dynamic list
of colour targets (slot used = `Some`/`None`, format, `write_mask` bits,
blend preset: none, alpha, premultiplied, additive, dual-source, min-invalid,
constant); depth/stencil state (enable, format among the 12, `depth_write_enabled`
unset/false/true, `depth_compare` unset or one of the 8 functions, stencil preset
disabled/enabled/depth-fail-replace, bias constant/slope/clamp); and the seven
capability checkboxes.

Checks, in upstream order:

1. `color_targets.len() > 8` → `ColorAttachment::TooMany` (None slots count)
2. Some targets differing in `write_mask` or `blend` require
   `INDEPENDENT_BLEND` → `MissingCapability`
3. primitive state: `strip_index_format` only on strip topologies →
   `StripIndexFormatForNonStripTopology`; `unclipped_depth` →
   `DEPTH_CLIP_CONTROL`; polygon Line/Point → their feature gates; conservative
   → `CONSERVATIVE_RASTERIZATION`, then requires Fill →
   `ConservativeRasterizationNonFillPolygonMode`
4. per Some colour target, first failure wins: unknown `write_mask` bits →
   `ColorState::InvalidWriteMask`; format required features →
   `MissingFeatures`; not `RENDER_ATTACHMENT` → `ColorState::FormatNotRenderable`;
   blend without `BLENDABLE` → `ColorState::FormatNotBlendable`; no colour
   aspect → `ColorState::FormatNotColor`; unsupported `sample_count > 1` →
   `ColorState::InvalidSampleCount`; blend factors: Src1* requires
   `DUAL_SOURCE_BLENDING` and target 0 → `ColorState::BlendFactorOnUnsupportedTarget`;
   Min/Max require factor One → `ColorState::InvalidMinMaxBlendFactor`
5. dual-source blending with more than one target slot →
   `DualSourceBlendingWithMultipleColorTargets`
6. bytes per sample (WebGPU alignment algorithm) > 32 →
   `ColorAttachment::TooManyBytesPerSample`
7. depth/stencil: format; required features; `RENDER_ATTACHMENT`; for a depth
   aspect `depth_write_enabled` must be `Some` → `MissingDepthWriteEnabled`,
   and `depth_compare` is required when writes are enabled or a stencil face's
   `depth_fail_op != Keep` → `MissingDepthCompare`; depth enabled on a
   stencil-only format → `FormatNotDepth`; stencil enabled without a stencil
   aspect → `FormatNotStencil`; unsupported sample count →
   `DepthStencilState::InvalidSampleCount`; `bias.clamp != 0` →
   `DEPTH_BIAS_CLAMP`; enabled bias (or non-zero clamp) requires a triangle
   topology → `DepthBiasWithIncompatibleTopology`
8. no Some colour target and no depth/stencil → `NoTargetSpecified`
9. `multisample.count` is 0, > 32 or not a power of two →
   `InvalidSampleCount` (late: per-format sample count errors fire first)

The result card shows target slots/used count, bytes per sample, sample count,
topology, cull/front face, polygon mode, depth/stencil summary, enabled
capabilities and a per-target summary (format, write mask, blend, byte cost,
alignment, colour aspect), plus a dynamic trace in evaluation order.

The byte-cost figures are the WebGPU target byte-cost table from
`src/pipeline.rs::target_pixel_byte_cost` / `target_component_alignment`, not
the texel size: **`Rgba8Unorm`, `Rgba8UnormSrgb` and `Bgra8Unorm` cost 8 B per
sample** (alignment 1), `Rgba16Float` 8 B (alignment 2), `Rg8Unorm` 2 B and
`R8Unorm` 1 B. So 4 Rgba8Unorm targets = 32 B (accepted), 5 = 40 B (rejected
`TooManyBytesPerSample`), and 8 = 64 B (still rejected — only 4 fit).
Depths/stencil, BC1 and NV12 targets have no byte cost and fail earlier
(renderable / colour-aspect) checks.

Presets:

| Preset | What changes | Verdict |
|---|---|---|
| valid triangle + RGBA8 target | TriangleList, cull Back, Rgba8Unorm target | accept |
| valid strip + depth 24 | TriangleStrip + Uint16, Rgba8UnormSrgb target, Depth24Plus write/Less | accept |
| strip index on TriangleList | strip_index_format Uint16 on TriangleList | reject `StripIndexFormatForNonStripTopology` |
| unclipped depth, no feature | `unclipped_depth`, no `DEPTH_CLIP_CONTROL` | reject `MissingCapability(DepthClipControl)` |
| conservative + Line polygon | conservative, Line, both gates on | reject `ConservativeRasterizationNonFillPolygonMode` |
| no color target, no depth | only a `None` target slot | reject `NoTargetSpecified` |
| 9 color targets > 8 | 9 Rgba8Unorm targets | reject `ColorAttachment::TooMany` |
| 5 x Rgba8Unorm = 40 B > 32 | 5 Rgba8Unorm targets (8 B each) | reject `ColorAttachment::TooManyBytesPerSample` (total 40, limit 32) |
| 8 x Rgba8Unorm = 64 B > 32 | 8 Rgba8Unorm targets | reject `ColorAttachment::TooManyBytesPerSample` (total 64, limit 32) |
| 5 x Rgba16Float = 40 B > 32 | 5 Rgba16Float targets (8 B, alignment 2) | reject `ColorAttachment::TooManyBytesPerSample` (total 40, limit 32) |
| write masks differ, no independent blend | 2 targets masks 15/7, `INDEPENDENT_BLEND` off | reject `MissingCapability(IndependentBlend)` |
| sample count 8 (x8 not guaranteed) | one Rgba8Unorm target, count 8 | reject `ColorState::InvalidSampleCount` (supported 1, 4) |
| sample count 0 | one target, count 0 | reject `InvalidSampleCount(0)` (top level) |
| dual-source + 2 targets | target 0 dual-source, feature on, 2 targets | reject `DualSourceBlendingWithMultipleColorTargets` (2) |
| depth_write_enabled unset | Depth24Plus, compare Less, write unset | reject `DepthStencilState::MissingDepthWriteEnabled` |
| depth writes without compare | Depth24Plus, write true, compare unset | reject `DepthStencilState::MissingDepthCompare` |
| stencil on Depth24Plus | write false, stencil enabled | reject `DepthStencilState::FormatNotStencil` |
| blend on Depth24Plus target | Depth24Plus colour target + alpha blend | reject `ColorState::FormatNotBlendable` |
| write mask with unknown bits | write_mask 31 (bits above 15) | reject `ColorState::InvalidWriteMask` |
| depth bias on LineList | LineList + bias.constant 1 | reject `DepthStencilState::DepthBiasWithIncompatibleTopology` |

Verdict flips: tick `DEPTH_CLIP_CONTROL` on the unclipped preset → accepted;
tick `INDEPENDENT_BLEND` on the differing-masks preset → accepted (or make
both masks 15 and turn the gate off); switch count 0 → 1 on the msaa-zero
preset → accepted; on the depth-write preset set write true → accepted, set
compare unset → `MissingDepthCompare`; re-enable the target slot on the
no-targets preset → accepted. For the byte limit, the `5 x Rgba8Unorm` preset
is the real flip: remove one target → 4 Rgba8Unorm targets = 32 B/sample
accepted. The `8 x Rgba8Unorm` preset stays rejected (`total 64`) after one
removal (7 = 56 B) and only becomes accepted at 4 targets (32 B) — removing
one of the old 9-target preset's targets gives 8 × 8 = 64 B and is still
rejected, not accepted at 32 B. The `5 x Rgba16Float` preset also flips to
accepted when reduced to 4 targets (32 B).

---

## 6. JS demo vs Rust/Rattle: authority and scope

**The Rust validators in `src/` — and Rattle's verdict over that source — are
authoritative.** The JavaScript in `docs/demo.js` and `docs/labs.js` is an
independent, smaller model for teaching and exploration. It is not called by the Rust code, is not
part of the proof bundle, and is not evidence for the proof. Where the two
disagree, the Rust implementation wins and the JS should be fixed.

`docs/scene.js` and `docs/scenes.js` (the Render Lab gallery) are not a
validator model at all. They are real browser renders and a showcase: the
WGSL/GLSL shaders, vertex buffers and pipeline objects they create are plain
browser objects, never consumed by `src/`, and not covered by any Rust test or
the Rattle proof. The crystal, camera and controller live in `scene.js` together
with its three backends; scenes 02–04 and their three backends each live in
`scenes.js`.

What is the same:

- The ordered checks for the supported texture subset, including the exact
  error variant names and the first-failure order.
- The copy pipeline order (alignment first, then linear-data checks) and the
  checked-u64 arithmetic, mirrored with `BigInt` for the calculator's inputs.
- All 61 limit fields, their `max`/`min` comparison direction, and the four
  profile presets.
- The fixed context advertised above (default limits, all downlevel flags,
  BC + NV12 features, WebGPU-guaranteed per-format features).
- The 15 ordered texture-view checks, the resolved `TextureViewInfo` fields
  (format, dimension, `hal_format`, aspects, mip/layer ranges, usage, render
  extent) and the not-renderable reason order.
- The vertex-layout checks in upstream order, all 46 `VertexFormat` byte sizes,
  the 4-byte stride alignment, default `Limits`, zero-stride handling, the
  64-bit feature gate, the 0x10000000 offset bound and global location
  uniqueness — plus the derived `VertexStep { stride, last_stride, mode }`.
- The render-pipeline fixed-function checks in upstream order: target count,
  independent blending, primitive gates, per-target write mask / format /
  blendable / colour aspect / sample count, blend factors, dual-source target
  count, bytes per sample, depth/stencil state, depth bias, target presence and
  pipeline sample count, with the same seven capability gates.
- The WebGPU-guaranteed format features for the 12 formats shared by the three
  new tabs (allowed usages, msaa x4, BLENDABLE, `target_pixel_byte_cost`,
  `target_component_alignment`), matching `src/format_features.rs` and
  `docs/upstream-semantics.md` §4.6.

What is intentionally different or missing:

- **Scope.** The browser lab covers six tabs: texture descriptor, copy layout,
  limits, texture view, vertex layout and render-pipeline fixed-function state.
  Bind-group layout entries, dynamic offsets, copy range and sampler remain
  CLI-only (the 16-scenario Rust CLI). Within its own module each new tab is
  still a slice: the texture-view tab takes the source texture descriptor as
  given, only mirrors view creation and offers one optional `view_formats`
  entry; the pipeline tab omits shader module/interface validation, pipeline
  layout and bind-group compatibility, multiview masks, render-pass pipeline
  flags and all HAL/driver work; the vertex tab fixes `Limits::defaults()` and
  (for UI sanity) caps the list at 12 buffers and 16 attributes per buffer.
- **Error payloads.** JS error names match Rust variant names; nested pipeline
  errors use the enum path (`ColorState::InvalidSampleCount`,
  `DepthStencilState::MissingDepthCompare`, `ColorAttachment::TooMany`, …).
  Payload strings are human-readable renderings (e.g.
  `NotMultipleOfBlockWidth { ... }`), not a byte-for-byte `Debug` output. JS
  error messages are explanatory; the CLI/JSON print the exact Rust `Debug`
  payload.
- **Trace.** The 13-step texture trace and 3-step copy trace are JS additions
  for teaching; Rust returns only the `Result`. The copy trace's step 2 is the
  raw copy-info arithmetic and step 3 is the rest of
  `validate_linear_texture_data`. The texture-view trace follows the 15 checks
  in `src/view.rs`; the vertex and pipeline traces are generated in evaluation
  order per buffer/attribute/target, so their length varies with the input.
- **Short-circuit vs collection.** Rust's `check_limits` returns at the first
  violation; the lab reports all violations (and notes which is first).
  `validate_texture_descriptor` and the copy pipeline do stop at the first
  failure, as the trace shows.
- **Context switches.** The texture lab fixes features to BC + NV12 and enables
  all downlevel flags; it does not expose view formats, binding view dimensions,
  `STORAGE_ATOMIC`, or optional MSAA-array/sliced-3D features. For example, a
  block-aligned D3 BC1 texture rejects with `MissingFeatures` in the lab because
  `TEXTURE_COMPRESSION_BC_SLICED_3D` is deliberately not enabled. The texture
  view tab adds toggles for `TEXTURE_COMPONENT_SWIZZLE`, `MULTISAMPLE_ARRAY`
  and `MULTIVIEW` (all off by default); the pipeline tab adds the seven
  capability gates (all downlevel flags on, optional feature gates off by
  default). Format required features are still evaluated against the fixed
  BC + NV12 feature set, so e.g. `Depth32FloatStencil8` is intentionally not in
  the format list.
- **Formats.** The texture lab's 10 formats and usage/MSAA values are the
  WebGPU-guaranteed baseline (x4 MSAA only; no x2/x8/x16, no adapter-specific
  features). The view/vertex/pipeline tabs add `Stencil8` and `R8Unorm` (the
  aspect-specific and NV12-plane view formats) to those 10; the guaranteed
  table also supplies BLENDABLE and the target byte cost/alignment used by the
  pipeline lab. Adapter-specific formats and feature toggles such as
  `BGRA8UNORM_STORAGE`, `RG11B10UFLOAT_RENDERABLE`, `FLOAT32_FILTERABLE` /
  `_BLENDABLE` are not exposed. The copy calculator supports five copyable
  colour formats and does not model depth/multi-planar aspects or the direction
  guards.
- **Input ranges.** JS numeric inputs are clamped to `u32` (0..=4294967295) or
  to `Number.MAX_SAFE_INTEGER` for buffer offsets/sizes; the CLI passes `u32`/
  `u64` values directly. The copy arithmetic uses `BigInt` and reports
  `SizeOverflow` where Rust's checked u64 does; inputs above JS's safe range are
  not round-tripped through the UI. The vertex tab clamps `array_stride` and
  attribute offsets to `u32` although Rust's `BufferAddress` is `u64` (which is
  why the UI cannot reach the `offset >= 0x10000000` second-pass check under
  the default 2048 stride limit); it caps buffers at 12 and attributes per
  buffer at 16. The pipeline tab caps colour target slots at 10 so the
  `9 > 8` error is reachable; `write_mask` accepts 0..65535 so unknown bits can
  be entered. The view tab allows at most one extra `view_formats` entry.
- **Proof status.** Neither front end is a proof. Rattle's `--proved` verdict
  is a Rust-dialect memory-safety verdict for the proof bundle, not functional
  correctness; Cargo tests and the JS model are separate.
- **Render Lab.** The crystal, wave-grid, particle-vortex and fractal-plasma
  scenes are a showcase of the browser rasterising — not a model of any
  `src/` validator and not evidence for the proof. They use the browser's
  WebGPU/WebGL2/Canvas 2D APIs directly; RattleGPU's `src/` has no device,
  queue, swapchain or shader-compilation code. The tie-in is that the same
  class of CPU-side descriptors (texture formats, copy layouts, vertex strides,
  pipeline state) is what the Rust validators gate before a real WebGPU
  implementation would consume them.

During development the JS model was cross-checked against the Rust validators
using a temporary harness: 1,417 generated cases (886 texture cases over all 10
formats/dimensions plus random extents, mips, sample counts and usages; 507 copy
cases over the five formats incl. optional bpr/rpi, offsets, buffer sizes and
the feature; 24 limits profile/override cases), **0 mismatches** in verdict and
error-name (and in `bytes_in_copy`, `image_stride_bytes`, `contiguous` for
accepted copy cases). That harness is not checked in; the checked-in authority
remains `cargo test` and `cargo run --example demo`. The JS model exposes
`window.RattleGPU` (and `module.exports` under Node) with `validateTexture`,
`calcCopyLayout`, `checkLimits`, the presets and the format/limit tables, so the
same comparison can be re-run from DevTools:

```js
const m = window.RattleGPU;
m.runTexturePreset('bc1-bad-width'); // { verdict: 'reject', error: { name: 'InvalidDimension', … } }
m.runCopyPreset('valid-copy');       // fields are BigInt; use m.fmtBig(fields.bytesInCopy)
m.runLimitsPreset('require-16k');
```

The three `docs/labs.js` models were cross-checked the same way against
`src/view.rs`, `src/vertex.rs` and `src/pipeline.rs` with a second temporary
harness: 158 cases (44 texture-view, 31 vertex-layout, 83 render-pipeline — all
presets plus hand-picked edge cases, error-order probes and byte-cost
regressions such as 4/5/7/8 × Rgba8Unorm), **0 mismatches** in verdict and
error-name path; pipeline bytes/sample totals also matched the Rust
`target_pixel_byte_cost` / `target_component_alignment` arithmetic, and the
12-format feature table (usages, BLENDABLE, x4 MSAA, required features,
aspects, byte cost, alignment) matched column-for-column. For accepted view
cases the resolved format, dimension, mip/layer ends, renderability and render
extent matched `TextureViewInfo`, and for vertex cases the derived
`VertexStep { stride, last_stride, mode }` list matched `validate_vertex_steps`.
That harness lives outside the repo and is not checked in; the authoritative
tests remain `cargo test` and `cargo run --example demo`.

The newer models are exposed as `window.RattleLabs` (and `module.exports` under
Node): `validateTextureView`, `validateVertexLayout`, `validateRenderPipeline`,
`runViewPreset`, `runVertexPreset`, `runPipelinePreset`, the preset tables and
the format/size tables. The older models remain on `window.RattleGPU`:

```js
const n = window.RattleLabs;
n.runViewPreset('cube-view');            // accept + not renderable Dimension(Cube)
n.runVertexPreset('nine-buffers');       // reject TooManyVertexBuffers { given: 9, limit: 8 }
n.runPipelinePreset('bytes-per-sample'); // reject ColorAttachment::TooManyBytesPerSample
```

### Interactive state in the URL hash

When you edit a lab control, the active tab and all six tabs' states are
mirrored (debounced) into the URL hash as
`#lab=<URI-encoded JSON>` via `history.replaceState`. The payload carries
`texture`, `copy`, `limits`, `view`, `vertex` and `pipeline` (the
`docs/labs.js` tabs normalise their own sub-state: unknown formats, enums,
swizzles and capability keys fall back to defaults; numeric fields are
clamped). Reloading or sharing that
URL restores the tab, controls and verdict; the **Copy permalink** button in the
lab toolbar writes the hash and tries `navigator.clipboard`, falling back to
“Link in address bar”. (`docs/demo.js` now boots on `DOMContentLoaded` so the
deferred `docs/labs.js` has registered its tabs before the hash is parsed.) Hash state is parsed defensively: unknown formats/
profiles/fields fall back to defaults, numbers are clamped, and usage names are
filtered to the known list. No query string or server is involved. Navigating to
a plain section anchor (`#lab`, `#proof`, …) replaces the hash; the fields keep
their current values.

### Keyboard and accessibility

- Tabs use the ARIA tab pattern: `role="tablist"`, `role="tab"`,
  `aria-selected`, roving `tabindex`, and `ArrowLeft/Right/Up/Down`, `Home`,
  `End` when focus is in the tab list; panels are `role="tabpanel"` with
  `aria-labelledby`.
- Every input has a label (explicit `for` or a wrapping label); fieldsets use
  `legend`; usage checkboxes and the dimension segmented control are native
  controls. The dynamic vertex-buffer and colour-target editors keep labels via
  `for`/`aria-label` on every generated control and `aria-label` on the
  add/remove buttons; the new feature/capability checkboxes are wrapping
  labels.
- Results are re-rendered in place; a visually hidden `role="status"`
  `aria-live="polite"` element per tab announces a concise accepted/rejected
  message so screen-reader users do not have to re-read the whole card.
- The trace and violations regions are real lists; the violations scroller is
  keyboard-focusable. Decorative SVGs/arrows are `aria-hidden`.
- Preset chips are `aria-pressed` toggles (one pressed when the current state
  equals a preset), updated after edits; the 14/11/20 preset chips of the new
  tabs use the same pattern as the older tabs.
- A skip link jumps to `<main>`; `:focus-visible` outlines are visible on dark
  backgrounds; `prefers-reduced-motion` disables animations.
- Colour is never the only signal: verdict badges include text and icons,
  errors are written out, and PASS/FAIL is labelled.
- Render Lab: the scene tabs follow the same `role="tablist"`/`role="tab"`
  pattern with `aria-selected`, roving `tabindex` and arrow/Home/End keys; the
  pause button swaps its label (`Pause motion` / `Resume motion`), `Wireframe`
  is a real `aria-pressed` toggle (hidden when it does not apply) and the
  quality `<select>` is labelled. The canvas is focusable with an `aria-label`
  that describes the active scene and its pointer/arrow-key control. A visually
  hidden `role="status"` announces the active scene, backend and control
  changes; the rapidly changing FPS chip is `aria-hidden`.
  `prefers-reduced-motion: reduce` starts the active scene paused on a still
  frame; switching scenes while paused renders exactly one still frame.

---

## 7. Verification performed (for this demo)

Run from the repository root with Rust 1.88.0 and Node 24.22.3:

| Check | Result |
|---|---|
| `cargo build --example demo` | clean (no warnings), no extra deps |
| `cargo run --quiet --example demo` | 16/16 matched; exit 0 |
| `cargo run --quiet --example demo -- --json` | valid JSON (`python3 -m json.tool`); summary 16/16, 8 accept / 8 reject; exit 0 |
| `cargo run --quiet --example demo -- --quiet` | `PASS 16/16 scenarios passed.`; exit 0 |
| `cargo run --quiet --example demo -- --help` | usage text; exit 0 |
| `cargo run --quiet --example demo -- --bogus` | exit 2 with usage error |
| `cargo run --quiet --example demo -- --color=always` | ANSI present; stripping SGR sequences gives the same aligned table |
| `node --check docs/demo.js`, `node --check docs/labs.js` | syntax OK |
| `node --check docs/scene.js`, `node --check docs/scenes.js` | syntax OK (Node 24.22.3) |
| JS model vs Rust harness (temporary) | 1,417 cases, 0 mismatches (see §6) |
| New lab models vs Rust harness (temporary) | 158 cases (44 view + 31 vertex + 83 pipeline): 0 mismatches in verdict/error-name path and in pipeline bytes/sample totals; accepted view resolved fields and vertex derived steps also matched; the 12-format feature table (usages, BLENDABLE, x4 MSAA, required features, aspects, byte cost, alignment) matched column-for-column (see §6) |
| New lab presets (headless Chrome) | 45 preset clicks (14 view + 11 vertex + 20 pipeline) match `docs/labs.js` verdict/error; all 18 old preset clicks still match `docs/demo.js`; one `aria-pressed` chip per state |
| New lab verdict flips | swizzle feature → accepted/not renderable `Swizzle`; `MULTISAMPLE_ARRAY` → accepted, `MULTIVIEW` → renderable; `VERTEX_ATTRIBUTE_64BIT` → Float64 accepted; stride 20→18→24 → reject/accept; add/remove buffer and attribute; `DEPTH_CLIP_CONTROL` → unclipped accepted; count 0→1 → accepted; `INDEPENDENT_BLEND` and matching masks → accepted; depth write true + compare unset → `MissingDepthCompare`; re-enable target slot → accepted; 9→8 Rgba8Unorm targets → `TooManyBytesPerSample` 64 B (not accepted); 4×Rgba8Unorm = 32 B accepted; 5×→4× Rgba8Unorm flip → accepted; 8×Rgba8Unorm = 64 B rejected; 5×Rgba16Float = 40 B rejected; valid Rgba8Unorm card shows 8 / 32 and `bytes/sample 8` |
| New lab layout (1440 / 390) | six-tab grid 3×2 at 1440 and 2×3 at 390; no horizontal page overflow and no element crossing the viewport in view/vertex/pipeline at either width; view labels wrap at 390; all six tabs' fresh-load layouts checked at 390 |
| New lab URL hash | selecting `view:nv12-plane0` + `pipeline:dual-source-two-targets` writes `view`/`pipeline` state into `#lab=…`; reload restores the pipeline tab, preset, verdict and (on switching tabs) the view state; six state keys present |
| New lab keyboard / a11y | all new-panel inputs/selects have accessible names; no duplicate ids; buttons are named; tablist ArrowRight walks the six tabs in order and wraps; `End` jumps to Render pipeline |
| Static checks (new tabs) | 45 `data-lab-preset` chips exactly match the preset tables; 6 `role=tab` buttons ↔ 6 `role=tabpanel` ids (`aria-controls`); `labs.js` loaded after `demo.js` via `defer`; no external resources added |
| HTML static checks | 145 unique `id`s, no duplicates; all `scene.js` `byId`/`getElementById` targets and `aria-controls` targets exist; only local CSS/JS referenced (`demo.css`, `demo.js`, `labs.js`, `scenes.js`, `scene.js`); no external fonts/scripts/images |
| `python3 -m http.server -d docs 8000` + `curl` | `index.html`, `demo.css`, `demo.js`, `labs.js`, `scenes.js`, `scene.js` served 200; page loads |
| Headless Chrome (1440 px and 390 px) | screenshots of hero, Render Lab gallery (4 scenes × 3 backends), lab tabs, presets, trace, limits list, proof, architecture, docs/footer reviewed; no page exceptions; 0 console/page problems in every run |
| Render Lab gallery — 24-combination matrix | 4 scenes × {WebGPU, WebGL2, Canvas 2D} × {1440×1100, 390×844}: 24/24 ready, expected backend chosen, 0 console errors/warnings; 1440 drawing buffer 1158×622; 390 buffer 356×267. WebGPU & WebGL2: 58–60 fps; Canvas 2D: 60 fps. Probe mean luminance 11.6–62.3 (WebGPU/WebGL2), 13.5–47.4 (2D); all non-flat (σ 12.8–53.2) |
| Render Lab gallery — WebGPU, 1440 | `apple · metal-3`; 60 fps; 1158×622; mean luminance 38.1 (crystal) / 44.4 (wave) / 11.7 (vortex) / 41.6 (plasma); notes `WGSL · 4× MSAA` / `wave lattice` / `additive sprites` / `Julia plasma`, 0 errors |
| Render Lab gallery — WebGL2, 1440 | `?renderer=webgl2` → `ANGLE Metal Renderer: Apple M1`; 60 fps; 1158×622; means 38.0 / 44.8 / 11.6 / 41.8 — matches the WebGPU frames within measurement noise; 0 errors |
| Render Lab gallery — Canvas 2D, 1440 | `?renderer=2d` → Canvas 2D painter; 60 fps; 1158×622; means 34.1 / 36.0 / 13.5 / 42.5 (crystal / wave / vortex / plasma); 0 errors |
| Render Lab gallery — 390×844 | all 12 scene×backend combinations render at 356×267 and 58–60 fps with 0 errors; WebGPU probe mean 45.0 / 62.3 / 28.6 / 46.2 (crystal / wave / vortex / plasma); 2×2 scene tabs 171×38, controls wrap without clipping, HUD note stays on one line |
| Render Lab — automatic fallbacks (gallery) | removing `navigator.gpu` → WebGL2 chosen automatically for wave and vortex (0 errors); making WebGPU + WebGL2 `getContext` return null → Canvas 2D for wave, vortex and plasma (0 errors); `?renderer=2d` persists across scene switches; four rapid tab clicks settle on the last scene with no stale renderer; `setScene('galaxy')` resolves true |
| Render Lab — controls (headless) | Wave: Wireframe `aria-pressed=true`, `wireMix` 0.974; drag yaw 0.62→1.30 / pitch 0.50→0.69, readout `yaw 74° · pitch 40°`; ArrowRight +0.08 rad; Reset restores 0.62 / 0.50. Plasma: drag steer 0.26→0.86 / 0.13→0.35, readout `c -0.47 + 0.30i`; Reset restores 0.26 / 0.13. Pause: time and frame counter frozen, fps chip `paused`, label `Resume motion`, resume restarts. Tabs: ArrowRight switches wave→galaxy, focus moves, roving `tabindex`, `aria-selected` follows; Wireframe hidden on vortex/plasma and visible again on crystal. Quality High → 2316×1244, Low → 1158×622. Resize 1440→390 → 356×267 |
| Render Lab — reduced motion (gallery) | `prefers-reduced-motion: reduce` → starts paused on one still frame (chip `paused`, time frozen, frames = 1); switching galaxy→plasma while paused renders one still frame (probe mean 40.3) and stays paused |
| Render Lab — layout (gallery) | no horizontal page overflow at 1440, 1200, 1000, 900, 820, 768, 760, 700, 600, 480, 390, 360, 320 px for each of the four scenes; scene tabs 4 columns → 2×2 below 760 px; hints and legends fit inside the shell |
| Interactive checks | preset clicks flip verdicts; editing fields updates live; feature toggle flips `UnalignedBytesPerRow` → accepted; limits override defaults; keyboard tab roving; URL hash restores tab/controls/verdict and scrolls to the lab |
| Link check | every `github.com/.../blob/main/...` path referenced by the page exists in the repo (at time of writing); `demo.md` is linked via GitHub because Pages may transform `.md` |
| Phase-11 audit (2026-12-21) | [`docs/phase11-review.md`](./phase11-review.md): `cargo test --locked` → 2031 passed (2021 unit/integration + 10 doc-tests), 0 failed, 4 ignored, 47 targets; 15 new independent probes; found and fixed one LOW API defect (`is_all()` used `== KNOWN`, so retained unknown bits made it false; now `contains(KNOWN)`); exhaustive 65,536-buffer / 2¹⁹-texture scans and a 20k-step model gave 0 mismatches; 42 usage-scope owner tests; whole-resource limits audited; wasm 905,608 B / `90a2f040…`, 10 presets, 12 tests, 250 checks; `--proved` exit 0 in 1292 s with the 2,434,704 B ELF (`87073224…`); CLI still PASS 16/16. |
| `docs/screenshot.png` recapture (2026-12-21) | 1440×2600 with Chrome 159 headless: WebGPU (`apple · metal-3`), Wave grid tab selected, 60 fps, drawing buffer 1158×622, 0 console/page errors; shows the v0.9.0 usage-scope banner, the WGSL Compiler Lab callout, refreshed 2031-test stats, the scene selector and the animated wave terrain. |

The page is fully static. The only browser artifact checked in is
[`docs/screenshot.png`](./screenshot.png) (1440×2600: hero + live Render Lab
gallery with Wave grid selected at 60 fps), recaptured for v0.9.0 (phase 11).

---

## 8. Maintenance notes and limitations

- **Keeping the mirror honest.** `docs/demo.js` is a model, not generated code.
  If `src/texture.rs`, `src/copy.rs` or `src/limits.rs` changes check order,
  error names, the format table, or limit fields, update the constants and
  `validateTexture` / `calcCopyLayout` / `checkLimits` in the same change.
  Likewise `docs/labs.js` mirrors `src/view.rs`, `src/vertex.rs` and
  `src/pipeline.rs`: if those modules change order, payloads, the 46-format
  vertex size table or the guaranteed format features, update `labs.js` in the
  same commit. The 12-format feature table there was transcribed from
  `docs/upstream-semantics.md` §4.6 and checked against
  `src/format_features.rs`; remember the shared context is part of the model
  (default limits, all downlevel flags, BC + NV12, WebGPU-guaranteed features). The
  JS step titles reference the numbered comments in `src/texture.rs`; the
  limits arrays were copied from `src/limits.rs`. The 16 CLI scenarios are the
  canary: if the Rust API changes shape, `cargo run --example demo` stops
  compiling or a scenario fails.
- **What the demo is not.** It is not a GPU implementation, not a drop-in wgpu
  API, not an AnTT functional-contract proof, and not a substitute for
  `cargo test`. `--proved` means Rattle's memory-safety verdict for the Rust
  dialect over the proof bundle; the Render Lab is browser rasterising, not a
  RattleGPU renderer. See
  [`docs/local-rattle-arm64.md`](./local-rattle-arm64.md) for exactly what was
  and was not established.
- **No network.** The page makes no fetches, loads no external fonts/scripts/
  images, and has no analytics. Links to GitHub are plain hyperlinks. Opening
  DevTools' Network tab should show only `index.html`, `demo.css`, `demo.js`,
  `labs.js`, `scenes.js` and `scene.js`.
- **Pages.** If GitHub Pages is not yet enabled, follow §4. If it is enabled and
  the URL 404s, check the Pages environment build and that the files are on
  `main` under `docs/`. A `.nojekyll` is only needed if you want raw `.md` files
  served; the page's documentation links go to GitHub so it is optional.
- **Copying state.** The permalink is a URL fragment only (no server state).
  The full state is a few KB at most (the nine-colour-target pipeline preset
  encodes to about 3 KB); some chat clients may truncate long URLs. The
  view/vertex/pipeline tabs normalise every field on restore, so truncated or
  hand-edited JSON falls back to defaults rather than throwing.
- **JavaScript off.** The Validation Lab and Render Lab are unavailable; the
  Render Lab stage keeps its static gradient, the rest of the page is readable
  and the `<noscript>` blocks point to the CLI. `cargo run --example demo` is
  the complete non-browser demo.
- **Browser support.** Modern Chrome, Safari, Firefox and Edge. CSS
  `backdrop-filter`, `mask-image` and `flex-grow` inline styles are used
  decoratively. `:has()` is not used. `BigInt` requires a 2020+ browser. The
  Render Lab needs WebGPU or WebGL2 for its GPU paths; if neither can be
  created, Canvas 2D painters draw all four scenes. WebGPU also needs a secure
  context (`https://`, `http://localhost`, and — in current Chrome —
  `file://`), otherwise the page falls back to WebGL2. The 2D painter needs
  only Canvas 2D.
- **Render Lab maintenance.** Two self-contained files: `docs/scene.js` holds
  the crystal geometry/matrices, the shared camera and the controller (scene
  tabs, fallback ladder, resize/FPS badges, controls); `docs/scenes.js` holds
  the wave-grid, particle-vortex and fractal-plasma scenes and registers them
  on `window.RattleSceneDefs`. Each extra scene keeps its three renderers
  (WGSL, GLSL ES 3.00, 2D painter) side by side in `scenes.js` and its metadata
  in the registry below; if you change a light, palette entry, wave constant or
  quality table, change it in all three places. The scene counts in the legend
  and docs (24 facets, 3 rings, 520 stars, 3–4 waves, sprite count, iteration
  count) are literal; update them if the geometry changes. After edits, check
  all four scenes on all three paths: `index.html` (WebGPU),
  `index.html?renderer=webgl2`, `index.html?renderer=2d`, `?scene=...` deep
  links, scene switching, the controls and a 390 px viewport. No build step,
  asset pipeline or dependency is involved. `docs/screenshot.png` is a fresh
  1440×2600 capture of the page (WebGPU, Wave grid selected, 60 fps).
- **WGSL Compiler Lab maintenance.** The standalone page is
  `docs/wgsl-lab.html` + `wgsl-lab.css` + `wgsl-lab.js`; its compiler is
  `docs/rattle_core.wasm`, built from `tools/rattle-wasm` by
  `scripts/build-wasm.sh`. The 10 presets live in `wgsl-lab.js` and are pinned by
  `tools/rattle-wasm/tests/presets.rs`; the 250-check browser acceptance lives
  in `tools/rattle-wasm/tests/browser_check.py`. Rebuild the wasm after any
  `src/` or bridge change (`scripts/build-wasm.sh`), and recheck
  `docs/rattle_core.wasm`'s size/SHA against `docs/wgsl-lab.md` and the page's
  build facts. The page must be served over HTTP (not `file://`) so the fetch
  can load the module; it deliberately has no JavaScript fallback. See
  [`docs/wgsl-lab.md`](./wgsl-lab.md).
- **Known bounded inputs.** `examples/demo.rs` uses `Limits::defaults()` and the
  per-format table shown above for every scenario; the CLI is not a general
  fuzzer. The JS lab mirrors only the subset listed in §5/§6. Neither replaces
  the Cargo differential suite or an audit (see
  [`docs/phase11-review.md`](./phase11-review.md),
  [`docs/phase10-review.md`](./phase10-review.md),
  [`docs/phase9-review.md`](./phase9-review.md),
  [`docs/phase8-review.md`](./phase8-review.md),
  [`docs/phase7-review.md`](./phase7-review.md),
  [`docs/phase6-review.md`](./phase6-review.md),
  [`docs/phase5-review.md`](./phase5-review.md),
  [`docs/phase4-review.md`](./phase4-review.md),
  [`docs/phase3-review.md`](./phase3-review.md),
  [`docs/phase2-review.md`](./phase2-review.md),
  [`docs/phase1-final-review.md`](./phase1-final-review.md) and
  [`docs/phase1-batch2-review.md`](./phase1-batch2-review.md)).
