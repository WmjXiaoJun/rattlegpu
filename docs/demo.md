# RattleGPU demo — CLI report and offline Validation Lab

RattleGPU has two small front ends:

- **`examples/demo.rs`** — a 16-scenario terminal report that calls the real
  `wgpu_rattle` validators and exits non-zero on any mismatch. This is the
  authoritative demo.
- **`docs/index.html` + `docs/demo.css` + `docs/demo.js`** — a self-contained,
  offline showcase with a live Validation Lab (texture descriptor, copy layout,
  limits). The lab is a deliberately small JavaScript **mirror** of the Rust
  rules, not the implementation under proof.

Everything here works without Rattle installed and without any network
resource. The only files the site loads are the three local assets next to
`index.html` (plus a data-URI favicon).

| Path | Role |
|---|---|
| [`examples/demo.rs`](../examples/demo.rs) | 16 validation scenarios, human report, `--json`, `--quiet`, colour control |
| [`docs/index.html`](./index.html) | Showcase page: hero, Live Validation Lab, evidence, architecture, docs, provenance |
| [`docs/demo.css`](./demo.css) | All page styles; dark technical theme, responsive, reduced-motion aware |
| [`docs/demo.js`](./demo.js) | Browser model + UI wiring; also exports the pure model for Node |
| [`docs/demo.md`](./demo.md) | This guide |

Live: <https://wmjxiaojun.github.io/rattlegpu/> (GitHub Pages is enabled from `main` / `docs`; the site publishes when the docs commit lands on `main`).

> **Current final-batch evidence (2026-12-20):** 619 Cargo tests passing
> (0 failed, 1 ignored doc-test); `src/` is 16 modules and the proof crate is
> 17 files; a full Rattle `--proved` run exited 0 in 336 s with a 295,592 B
> proved ELF (SHA-256 `d6ce51c7…`, BuildID `a129ffa1d200f3ea`). The final
> smoke ELF is 523,744 B (`6a8beb4d…`, BuildID `94073e45…`). See
> [`docs/phase1-final-review.md`](./phase1-final-review.md) and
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
inputs should agree in both front ends. See [§5](#5-js-demo-vs-rustrattle-authority-and-scope)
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
(`demo.css` and `demo.js` are relative, there are no modules or fetches), but
some browsers restrict `navigator.clipboard` and `history.replaceState` on
`file://`. The “Copy permalink” button and URL-hash state are most predictable
over `http://localhost`. The `--json` CLI output is not embedded in the page:
the lab computes live, and the site is never rebuilt from the Rust run.

Requirements for the page: a modern evergreen browser. It uses CSS custom
properties, grid/flex, `clamp()`, `backdrop-filter` (progressively enhanced; the
page works without it), SVG `<use>`, and no external fonts or images. JavaScript
must be enabled for the lab; all other sections (hero stats, evidence,
architecture, docs, footer) are regular HTML and readable with JS disabled.
`<noscript>` tells a visitor where the CLI is.

The site is responsive down to a 360 px viewport; the header stacks, tabs wrap,
inputs become single column where needed, and the architecture output row
rotates to a vertical flow. `prefers-reduced-motion` disables the small
decorative animations.

---

## 3. GitHub Pages

The site is served directly from `/docs` on `main`.

URL: **<https://wmjxiaojun.github.io/rattlegpu/>**

This repository's Pages site is already configured (checked 2026-12-20):
build type `legacy`, source branch `main`, folder `/docs`, HTTPS enforced. The
first build ran before the docs files were pushed and had no `index.html`, so
the URL stays 404 until the docs commit lands on `main`; Pages rebuilds on the
next push.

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
- `.nojekyll` is **not required**. GitHub Pages' classic build treats `*.md`
  files as Markdown pages rather than raw files; that is why every link to a
  repo Markdown file on the site points at
  `https://github.com/WmjXiaoJun/rattlegpu/blob/main/...` instead of a relative
  `.md` URL. `docs/demo.md` itself is readable on GitHub and from the local
  server. If you prefer raw `.md` files under Pages, add an empty `.nojekyll`
  at the repository root (or `docs/.nojekyll`) — neither is needed for the page
  to work.
- The page is entirely static. There are no secrets, no server, no analytics,
  and no external requests on load. The only external URLs are ordinary
  hyperlinks (GitHub, the live Pages URL in canonical/OG tags).
- If a custom domain is added later, update `<link rel="canonical">` and the
  `og:url` meta tags near the top of `docs/index.html`.

If the repository is viewed on GitHub before Pages is configured, the
rendered README of the repo should link to the site; this file does not modify
the README (out of the demo write scope).

---

## 4. What the Live Validation Lab covers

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

## 5. JS demo vs Rust/Rattle: authority and scope

**The Rust validators in `src/` — and Rattle's verdict over that source — are
authoritative.** The JavaScript in `docs/demo.js` is an independent, smaller
model for teaching and exploration. It is not called by the Rust code, is not
part of the proof bundle, and is not evidence for the proof. Where the two
disagree, the Rust implementation wins and the JS should be fixed.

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

---

## 6. Verification performed (for this demo)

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
| JS model vs Rust harness (temporary) | 1,417 cases, 0 mismatches (see §5) |
| HTML static checks | no duplicate `id`s; all 37 `byId`/`getElementById` targets exist; only local CSS/JS referenced; no external fonts/scripts/images |
| `python3 -m http.server -d docs 8000` + `curl` | `index.html`, `demo.css`, `demo.js` served 200; page loads |
| Headless Chrome (1440 px and 390 px) | screenshots of hero, lab tabs, presets, trace, limits list, proof, architecture, docs/footer reviewed; no page exceptions |
| Interactive checks | preset clicks flip verdicts; editing fields updates live; feature toggle flips `UnalignedBytesPerRow` → accepted; limits override defaults; keyboard tab roving; URL hash restores tab/controls/verdict and scrolls to the lab |
| Link check | every `github.com/.../blob/main/...` path referenced by the page exists in the repo (at time of writing); `demo.md` is linked via GitHub because Pages may transform `.md` |
| Final-batch audit (2026-12-20) | [`docs/phase1-final-review.md`](./phase1-final-review.md): `cargo test --locked` → 619 passed, 0 failed, 1 ignored; `--proved` exit 0 in 336 s with the 295,592 B ELF (`d6ce51c7…`); CLI still PASS 16/16. This page's statistics were refreshed to those numbers (the audit's F1). |

No screenshot or browser artifact is required to use the deliverables; the page
is fully static.

---

## 7. Maintenance notes and limitations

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
  dialect over the proof bundle; see
  [`docs/local-rattle-arm64.md`](./local-rattle-arm64.md) for exactly what was
  and was not established.
- **No network.** The page makes no fetches, loads no external fonts/scripts/
  images, and has no analytics. Links to GitHub are plain hyperlinks. Opening
  DevTools' Network tab should show only `index.html`, `demo.css`, `demo.js`.
- **Pages.** If GitHub Pages is not yet enabled, follow §3. If it is enabled and
  the URL 404s, check the Pages environment build and that the files are on
  `main` under `docs/`. A `.nojekyll` is only needed if you want raw `.md` files
  served; the page's documentation links go to GitHub so it is optional.
- **Copying state.** The permalink is a URL fragment only (no server state).
  Very long overrides are still small (the full state is under ~1 KB); some
  chat clients may truncate long URLs.
- **JavaScript off.** The lab is unavailable; the rest of the page is readable
  and the `<noscript>` block points to the CLI. `cargo run --example demo` is
  the complete non-browser demo.
- **Browser support.** Modern Chrome, Safari, Firefox and Edge. CSS
  `backdrop-filter`, `mask-image` and `flex-grow` inline styles are used
  decoratively. `:has()` is not used. `BigInt` requires a 2020+ browser.
- **Known bounded inputs.** `examples/demo.rs` uses `Limits::defaults()` and the
  per-format table shown above for every scenario; the CLI is not a general
  fuzzer. The JS lab mirrors only the subset listed in §4/§5. Neither replaces
  the Cargo differential suite or an audit (see
  [`docs/phase1-final-review.md`](./phase1-final-review.md) and
  [`docs/phase1-batch2-review.md`](./phase1-batch2-review.md)).
