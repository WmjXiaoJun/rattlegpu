# RattleGPU demo — CLI report, Render Lab and offline Validation Lab

RattleGPU has two small front ends:

- **`examples/demo.rs`** — a 16-scenario terminal report that calls the real
  `wgpu_rattle` validators and exits non-zero on any mismatch. This is the
  authoritative demo.
- **`docs/index.html` + `docs/demo.css` + `docs/demo.js` + `docs/scene.js` +
  `docs/scenes.js`** — a self-contained, offline showcase with a live
  **Render Lab** gallery (four selectable scenes — crystal, wave grid, particle
  vortex, fractal plasma — drawn by the browser's GPU through WebGPU or WebGL2,
  with a Canvas 2D fallback) and a live Validation Lab (texture descriptor,
  copy layout, limits). The Validation Lab is a deliberately small JavaScript
  **mirror** of the Rust rules, not the implementation under proof; the Render
  Lab is a real browser render and a showcase, not part of the proof.

Everything here works without Rattle installed and without any network
resource. The only files the site loads are the five local assets next to
`index.html` (plus a data-URI favicon).

| Path | Role |
|---|---|
| [`examples/demo.rs`](../examples/demo.rs) | 16 validation scenarios, human report, `--json`, `--quiet`, colour control |
| [`docs/index.html`](./index.html) | Showcase page: hero, Render Lab, Live Validation Lab, evidence, architecture, docs, provenance |
| [`docs/scene.js`](./scene.js) | Render Lab controller: crystal scene geometry/shaders, scene tabs, camera, quality, pause, badges and the WebGPU → WebGL2 → Canvas 2D fallback ladder |
| [`docs/scenes.js`](./scenes.js) | Render Lab gallery scenes 02–04: wave grid, particle vortex, fractal plasma — WGSL + GLSL ES 3.00 + Canvas 2D renderers, registered on `window.RattleSceneDefs` |
| [`docs/demo.css`](./demo.css) | All page styles, including the Render Lab stage/controls; dark technical theme, responsive, reduced-motion aware |
| [`docs/demo.js`](./demo.js) | Validation Lab model + UI wiring; also exports the pure model for Node |
| [`docs/demo.md`](./demo.md) | This guide |
| [`docs/screenshot.png`](./screenshot.png) | 1440×2600 page capture: hero + live Render Lab gallery (WebGPU, Wave grid tab selected, 60 fps) |
| [`docs/versioning.md`](./versioning.md) | Pre-1.0 release policy, `VERSION` as source of truth, release checklist; `VERSION` is `0.7.0` |

Live: <https://wmjxiaojun.github.io/rattlegpu/> (GitHub Pages enabled from `main` / `docs`; HTTP 200).

> **Current v0.7.0 — WGSL `switch` release (phase-8 switch batch) evidence (2026-12-20):**
> 1927 Cargo tests passing (1917 unit/integration + 10 passing doc-tests; 0
> failed; 4 ignored doc-tests; 43 test targets); `src/` is 35 modules and the
> proof crate is 36 files; a full Rattle `--proved` run exited 0 in 1218 s on
> the 12 GiB VM with a 2,362,336 B proved ELF (SHA-256 `319ff44d…`, BuildID
> `f2b15ae6d652d60c`). The smoke ELF is 4,585,800 B (`10e7e71a…`, BuildID
> `9d46ed9d…`), from a 145 s stage-1 full rebuild (138 s wgpu_rattle + 5 s
> smoke). See [`docs/phase8-review.md`](./phase8-review.md),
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

The lab is three tabs inside one panel. Everything is offline and updates as
you type/select; no state leaves the page.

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

---

## 6. JS demo vs Rust/Rattle: authority and scope

**The Rust validators in `src/` — and Rattle's verdict over that source — are
authoritative.** The JavaScript in `docs/demo.js` is an independent, smaller
model for teaching and exploration. It is not called by the Rust code, is not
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
  BC + NV12 features, per-format usage/MSAA table).

What is intentionally different or missing:

- **Scope.** The lab covers texture descriptor, copy layout and limits only.
  Texture view, vertex buffer layouts, bind-group layout entries, dynamic
  offsets, copy range and sampler are covered by the 16-scenario Rust CLI, not
  by the browser.
- **Error payloads.** JS error names match Rust variant names; payload strings
  are human-readable renderings (e.g. `NotMultipleOfBlockWidth { ... }`), not a
  byte-for-byte `Debug` output. JS error messages are explanatory; the CLI/JSON
  print the exact Rust `Debug` payload.
- **Trace.** The 13-step texture trace and 3-step copy trace are JS additions
  for teaching; Rust returns only the `Result`. The copy trace's step 2 is the
  raw copy-info arithmetic and step 3 is the rest of
  `validate_linear_texture_data`.
- **Short-circuit vs collection.** Rust's `check_limits` returns at the first
  violation; the lab reports all violations (and notes which is first).
  `validate_texture_descriptor` and the copy pipeline do stop at the first
  failure, as the trace shows.
- **Context switches.** The texture lab fixes features to BC + NV12 and enables
  all downlevel flags; it does not expose view formats, binding view dimensions,
  `STORAGE_ATOMIC`, or optional MSAA-array/sliced-3D features. For example, a
  block-aligned D3 BC1 texture rejects with `MissingFeatures` in the lab because
  `TEXTURE_COMPRESSION_BC_SLICED_3D` is deliberately not enabled.
- **Formats.** The texture lab's 10 formats and usage/MSAA values are the
  WebGPU-guaranteed baseline (x4 MSAA only; no x2/x8/x16, no adapter-specific
  features). The copy calculator supports five copyable colour formats and does
  not model depth/multi-planar aspects or the direction guards.
- **Input ranges.** JS numeric inputs are clamped to `u32` (0..=4294967295) or
  to `Number.MAX_SAFE_INTEGER` for buffer offsets/sizes; the CLI passes `u32`/
  `u64` values directly. The copy arithmetic uses `BigInt` and reports
  `SizeOverflow` where Rust's checked u64 does; inputs above JS's safe range are
  not round-tripped through the UI.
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

### Interactive state in the URL hash

When you edit a lab control, the active tab and all three tabs' states are
mirrored (debounced) into the URL hash as
`#lab=<URI-encoded JSON>` via `history.replaceState`. Reloading or sharing that
URL restores the tab, controls and verdict; the **Copy permalink** button in the
lab toolbar writes the hash and tries `navigator.clipboard`, falling back to
“Link in address bar”. Hash state is parsed defensively: unknown formats/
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
  controls.
- Results are re-rendered in place; a visually hidden `role="status"`
  `aria-live="polite"` element per tab announces a concise accepted/rejected
  message so screen-reader users do not have to re-read the whole card.
- The trace and violations regions are real lists; the violations scroller is
  keyboard-focusable. Decorative SVGs/arrows are `aria-hidden`.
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
| `node --check docs/demo.js` | syntax OK |
| `node --check docs/scene.js`, `node --check docs/scenes.js` | syntax OK (Node 24.22.3) |
| JS model vs Rust harness (temporary) | 1,417 cases, 0 mismatches (see §6) |
| HTML static checks | 80 unique `id`s, no duplicates; all `scene.js` `byId`/`getElementById` targets and `aria-controls` targets exist; only local CSS/JS referenced (`demo.css`, `demo.js`, `scenes.js`, `scene.js`); no external fonts/scripts/images |
| `python3 -m http.server -d docs 8000` + `curl` | `index.html`, `demo.css`, `demo.js`, `scenes.js`, `scene.js` served 200; page loads |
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
| Phase-8 audit (2026-12-20) | [`docs/phase8-review.md`](./phase8-review.md): `cargo test --locked` → 1927 passed (1917 unit/integration + 10 doc-tests), 0 failed, 4 ignored, 43 targets; 12 new independent probes; no functional defect found in `switch` / `case` / `default` parsing, semantics, lowering, emission or round-trip; INFO notes only; `--proved` exit 0 in 1218 s with the 2,362,336 B ELF (`319ff44d…`); CLI still PASS 16/16. This page's statistics were refreshed to those numbers. |
| `docs/screenshot.png` recapture (2026-12-20) | 1440×2600 with Chrome 159 headless: WebGPU (`apple · metal-3`), Wave grid tab selected, 60 fps, drawing buffer 1158×622, 0 console/page errors; shows the scene selector, the animated wave terrain, both legends, the v0.7.0 banner and refreshed 1927-test/1218 s stats. |

The page is fully static. The only browser artifact checked in is
[`docs/screenshot.png`](./screenshot.png) (1440×2600: hero + live Render Lab
gallery with Wave grid selected at 60 fps), recaptured for v0.7.0 (phase 8).

---

## 8. Maintenance notes and limitations

- **Keeping the mirror honest.** `docs/demo.js` is a model, not generated code.
  If `src/texture.rs`, `src/copy.rs` or `src/limits.rs` changes check order,
  error names, the format table, or limit fields, update the constants and
  `validateTexture` / `calcCopyLayout` / `checkLimits` in the same change. The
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
  `scenes.js` and `scene.js`.
- **Pages.** If GitHub Pages is not yet enabled, follow §4. If it is enabled and
  the URL 404s, check the Pages environment build and that the files are on
  `main` under `docs/`. A `.nojekyll` is only needed if you want raw `.md` files
  served; the page's documentation links go to GitHub so it is optional.
- **Copying state.** The permalink is a URL fragment only (no server state).
  Very long overrides are still small (the full state is under ~1 KB); some
  chat clients may truncate long URLs.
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
- **Known bounded inputs.** `examples/demo.rs` uses `Limits::defaults()` and the
  per-format table shown above for every scenario; the CLI is not a general
  fuzzer. The JS lab mirrors only the subset listed in §5/§6. Neither replaces
  the Cargo differential suite or an audit (see
  [`docs/phase8-review.md`](./phase8-review.md),
  [`docs/phase7-review.md`](./phase7-review.md),
  [`docs/phase6-review.md`](./phase6-review.md),
  [`docs/phase5-review.md`](./phase5-review.md),
  [`docs/phase4-review.md`](./phase4-review.md),
  [`docs/phase3-review.md`](./phase3-review.md),
  [`docs/phase2-review.md`](./phase2-review.md),
  [`docs/phase1-final-review.md`](./phase1-final-review.md) and
  [`docs/phase1-batch2-review.md`](./phase1-batch2-review.md)).
