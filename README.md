# RattleGPU

> **wgpu, rewritten in Rattle — from a parser-safe validation core to a proved executable.**

**[▶ Live demo](https://wmjxiaojun.github.io/rattlegpu/)** · **[GitHub](https://github.com/WmjXiaoJun/rattlegpu)** · **[简体中文](README.zh-CN.md)** · `cargo run --example demo`

[![RattleGPU live demo — Validation Lab, 3D Render Lab, proof evidence and architecture](docs/screenshot.png)](https://wmjxiaojun.github.io/rattlegpu/)

**v0.4** · Phase 1 validation core + phase 2 WGSL front end (phase-4 batch) · 2026-12-20 · Earlier releases: v0.3, v0.2, v0.1.0

> **Versioning:** RattleGPU is pre-1.0. Releases use `0.x`; there is no 1.0 yet. Earlier milestone labels were renumbered to `v0.1.0`–`v0.4.0`.

**Phase one of rewriting [wgpu](https://github.com/gfx-rs/wgpu) in [Anthropic Rattle](https://github.com/anthropics/rattle): the GPU-independent WebGPU validation core, ported to Rattle.**

> **To be clear up front: this is not a complete replacement for wgpu.** It has no device, queue, WGSL compiler, swapchain or GPU backend, and it is not a drop-in API you could swap in for wgpu. It is a vertical slice that can be verified on its own and differential-tested against upstream, plus an honest, executable roadmap for the rest of the port. The full analysis is in [`docs/porting-roadmap.md`](docs/porting-roadmap.md).

## Contents

- [What RattleGPU is](#what-rattlegpu-is) · [What the name means](#what-the-name-means)
- [Live demo](#live-demo)
- [Why this exists](#why-this-exists)
- [What is implemented](#what-is-implemented)
- [Verification and evidence](#verification-and-evidence)
- [Demo](#demo)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Boundaries and what is not done](#boundaries-and-what-is-not-done)
- [License and provenance](#license-and-provenance)

## What RattleGPU is

**RattleGPU is a vertical-slice rewrite of wgpu's validation layer.** It does not wrap wgpu or call into it: the code in `src/` is a reimplementation written in Rattle's Rust dialect, following pinned upstream algorithm by algorithm. The input is a WebGPU descriptor or copy request plus a **caller-supplied** capabilities context (`Limits`, `Features`, `DownlevelFlags`, `TextureFormatFeatures`); the output is either `Ok(())` or the one specific error selected in upstream check order. A second front end, started in v0.4, takes WGSL source: a lexer and a syntax-only parser/AST — no type checking, naga IR or code generation yet.

It covers texture and buffer descriptors, buffer bindings, samplers, texture views, vertex-buffer layouts, bind-group layouts (including binding counts and arrays) and bind-group resource entries, the four copy commands, the texture copy range, the fixed-function state of the render pipeline, render-pass descriptors and attachment subresource overlap, pipeline-layout descriptors, query sets / timestamps / query resolves, the command state for draw / draw_indexed / indirect draw / dispatch including mesh/task draws, the pass-level query and timestamp state machine, render-pipeline resource-count limits, and a WGSL lexer plus syntax-only parser — plus the format metadata those rules depend on (including the `sample_type` and `guaranteed_format_features` tables), geometry, and limit arithmetic. The 27 modules are listed under [What is implemented](#what-is-implemented).

> **Current version: v0.4 (2026-12-20).** Phase-4 batch: phase 2 starts and phase 3 is completed. On top of v0.3's 23 modules and 1,188 tests it adds `wgsl_lexer.rs` and `wgsl_parser.rs` (WGSL front end: a 4,102-line lexer and a 2,973-line syntax-only parser), `pass_query.rs` (the pass-level query and timestamp state machine, closing phase-3 F3) and `pipeline_limits.rs` (render-pipeline resource-count limits), and extends `command.rs` with mesh/task draw validation. There are now **27 modules**; `cargo test --locked` reports **1420 passed / 0 failed / 4 ignored** (1,416 unit/integration + 4 passing doc-tests, 31 targets); native arm64 stage 1 compiles the source; and official full Rattle `--proved` produced a **635,912-byte** proved ELF in **524 seconds** (SHA-256 `2cf62fe4…`, BuildID `f3ce270d33e3b5bd`, exit 0 under qemu). **v0.3 (23 modules / 1,188 tests / 400 s / 383,480 B), v0.2 (19 modules / 968 tests / 292 s / 360,896 B) and v0.1.0 (16 modules / 619 tests / 336 s / 295,592 B) remain prior releases.** This is a Rust-dialect **memory-safety verdict**, not a functional-correctness proof — see [Verification and evidence](#verification-and-evidence) and [Boundaries and what is not done](#boundaries-and-what-is-not-done) for details and limits.

### What the name means

**RattleGPU = Rattle + GPU.** Rattle is [Anthropic's open-source, verification-oriented Rust dialect and compiler](https://github.com/anthropics/rattle); GPU points at the domain it serves — [wgpu](https://github.com/gfx-rs/wgpu) and WebGPU. The crate is named `wgpu_rattle` (Cargo package `wgpu-rattle`), while the project and demo brand is **RattleGPU**; the English tagline is "**wgpu, rewritten in Rattle**".

The name is half literal and half self-deprecating. Literal, because it is wgpu's validation layer written in Rattle. Self-deprecating, because a rattle is a child's toy that makes a noise but is not a roaring graphics engine. So far this project has tightened only one screw: the purest layer, the one that most deserves strict checking, done carefully — and an honest account of what it does not do.

## Live demo

**<https://wmjxiaojun.github.io/rattlegpu/>**

The page is served straight from this repository's [`docs/`](docs) directory by GitHub Pages: plain static HTML/CSS/JS, **no build step, no external fonts, images or scripts, and no analytics**. A page load uses only the local `demo.css`, `demo.js` and `scene.js` (plus a data-URI favicon).

Three things you can play with once it opens:

- **Render Lab** — a 3D scene genuinely rasterized by the browser's GPU (this is the first section after the hero). See [Demo → 3D Render Lab](#3d-render-lab).
- **Validation Lab** — three tabs: a texture-descriptor validator (13 checks in upstream order), a copy-layout calculator (checked-u64 arithmetic simulated with `BigInt`), and a 61-field limits checker. Change one input and you get accept/reject and the error name immediately; presets, shareable URL-hash state and keyboard operation included.
- **Evidence and docs** — test counts, `--proved` numbers, the architecture diagram, and links into the source and documents.

> **Know which part is which.** The JavaScript in Validation Lab is only an **independent miniature mirror** of the Rust rules, for teaching and exploration: it takes no part in the proof, is not Rust, and is not the authoritative implementation. The authority is always the Rust validators in [`src/`](src) together with Rattle's verdict over them. The 3D Render Lab is an independent browser graphics program and is likewise **not** part of the Rattle validation core or the proof crate.

To open the page locally see [Quick start](#quick-start); for a detailed page guide (every preset, every check step, accessibility) see [`docs/demo.md`](docs/demo.md).

## Why this exists

Moving all of wgpu into Rattle in one go does not work today — not for lack of effort, but for structural reasons:

- **The target and the toolchain don't match.** Rattle currently generates x86-64 Linux code only; Metal, DX12 and WebGPU backends are not on its list. It has no verified FFI story, while almost every layer of wgpu crosses an external boundary (Vulkan loader, driver, window system, browser WebGPU). Rattle also has no package manager or procedural macros, and its standard library is incomplete; wgpu's runtime crates amount to roughly 900 Rust files, 15 MB of source and 380,000 lines.
- **But one slice fits exactly.** The pure-CPU, host-independent validation layer is the last pure-logic boundary before any untrusted pointer or driver handle appears: a wrong descriptor validation can become an out-of-bounds copy or a driver crash. It needs no GPU, window system, allocator or driver; the same input should get the same verdict on any host — which is what makes differential testing meaningful. The WebGPU specification and pinned upstream source give exact algorithms and check order to port rule by rule.
- **It can be adopted incrementally.** A pure validation function can later be wrapped by a host adapter, or compared against upstream behind a feature flag; the whole world does not have to be rewritten at once.

So this repository starts with the **validation core**: types and metadata aligned with upstream; every rule with an error branch and tests that pin the order; sources that stay acceptable to Rattle's Rust dialect; and documents that state, rule by rule, what is proved and what is not.

The fuller feasibility analysis and phased plan (phases 0–5, risk table) are in [`docs/porting-roadmap.md`](docs/porting-roadmap.md). The conclusion is blunt: **this is a start on a verifiable core, not "wgpu has been rewritten".**

## What is implemented

v0.4's validation core is **27 modules**: v0.3's 23 plus `wgsl_lexer.rs`, `wgsl_parser.rs`, `pass_query.rs` and `pipeline_limits.rs`; `command.rs` is extended with mesh/task draw validation. `src/` holds 29 `.rs` files (27 modules + `lib.rs` + `tests.rs`); `src/tests.rs` is 14 oracle-free unit tests. Together they cover the vertical path from "descriptor / command in" to "verdict in upstream order":

```text
  descriptor / copy request
        │
        │  explicit context: Limits · Features · DownlevelFlags · TextureFormatFeatures
        ▼
  validate_* (src/*.rs) ──►  Ok(())
                         └─►  Err(the specific error selected by upstream priority)
```

In parallel, the WGSL front end goes `WGSL source → wgsl_lexer::lex → tokens → wgsl_parser::parse_module → span-carrying AST`. It is **syntax only**: no name resolution, type checking, const evaluation, attribute validation or naga-IR lowering yet.

### The 27 modules, grouped

| Group | Module | What was ported |
|---|---|---|
| Types and metadata (6) | [`src/units.rs`](src/units.rs) | scalar aliases, helpers such as `align_to` and div-ceil, `MAX_MIP_LEVELS` |
| Types and metadata (6) | [`src/extent.rs`](src/extent.rs) | `Extent3d`, `TextureDimension` / `TextureViewDimension`, `max_mips`, `mip_level_size`, `physical_size` |
| Types and metadata (6) | [`src/format.rs`](src/format.rs) | all 77 `TextureFormat` variants (76 non-ASTC + `Astc`, 118 values in total): block geometry, aspect, sRGB, multi-planar and footprint metadata, `required_features()` |
| Types and metadata (6) | [`src/limits.rs`](src/limits.rs) | all 61 `Limits` fields, WebGPU defaults, and `check_limits` / `check_limits_with_fail_fn`, `or_better_values_from` / `or_worse_values_from`, `using_*`, `zero_native_only` |
| Types and metadata (6) | [`src/flags.rs`](src/flags.rs) | hand-written bitflags: texture/buffer usage, format feature bits, `Features` and `DownlevelFlags` subsets (no `bitflags` proc macro) |
| Types and metadata (6) | [`src/format_features.rs`](src/format_features.rs) | `TextureFormat::sample_type` and `guaranteed_format_features` / `guaranteed_format_features_checked`: sample types and the WebGPU-guaranteed feature table over all 118 formats × aspect × toggles; `FormatFeatureToggles` covers the 4 format gates beyond `Features` |
| Descriptor validation (5) | [`src/texture.rs`](src/texture.rs) | `validate_texture_descriptor` / `validate_texture_dimension_size`: usage, dimensions, mip, MSAA, format features, `view_formats`, binding view dimension |
| Descriptor validation (5) | [`src/buffer.rs`](src/buffer.rs) | `validate_buffer_descriptor` (size limit, mapped-at-creation usage, alignment, etc.) and `padded_buffer_size` |
| Descriptor validation (5) | [`src/binding.rs`](src/binding.rs) | `validate_buffer_binding`: usage, offset alignment, range resolution, storage size alignment, `min_binding_size` |
| Descriptor validation (5) | [`src/sampler.rs`](src/sampler.rs) | `validate_sampler_descriptor`: address-mode / border-color feature gates, LOD, anisotropy, filter-mode rules; `effective_anisotropy_clamp` |
| Descriptor validation (5) | [`src/view.rs`](src/view.rs) | `validate_texture_view` and defaults resolution: aspect/format reinterpretation, layer/cube/mip/array ranges, renderability |
| Copy and geometry (2) | [`src/origin.rs`](src/origin.rs) | `Origin2d` / `Origin3d`, copy extent/base/selector geometry, `plane_size` |
| Copy and geometry (2) | [`src/copy.rs`](src/copy.rs) | WebGPU's "validating linear texture data" algorithm, `validate_texture_copy_range`, direction-dependent source/destination format guards |
| Vertex and binding (3) | [`src/vertex.rs`](src/vertex.rs) | 46 `VertexFormat`s, vertex attributes and buffer layouts: stride, alignment, offset, duplicate locations, 64-bit features, etc. |
| Vertex and binding (3) | [`src/bind_group.rs`](src/bind_group.rs) | `ShaderStages`, the full `BindingType` (including acceleration structure / external texture), entry validation, ascending binding order, dynamic offsets, `BindingTypeMaxCountValidator` and binding-array constraints |
| Vertex and binding (3) | [`src/bind_group_resource.rs`](src/bind_group_resource.rs) | `validate_bind_group` / `validate_bind_group_entry`: entry count and layout-declaration lookup; Buffer / Sampler / TextureView / AccelerationStructure / ExternalTexture and arrays; buffer binding/alignment/range, sampler filtering/comparison, texture usage, duplicate bindings, dynamic offsets, late-sized bindings |
| Commands, pipelines and queries (9) | [`src/copy_command.rs`](src/copy_command.rs) | the four copy commands (buffer↔buffer, buffer→texture, texture→buffer, texture→texture) and same-texture overlap validation |
| Commands, pipelines and queries (9) | [`src/pipeline.rs`](src/pipeline.rs) | `validate_render_pipeline_state`: primitive, multisample, color-target compatibility/blending, bytes-per-sample, depth-stencil state |
| Commands, pipelines and queries (9) | [`src/pass.rs`](src/pass.rs) | `validate_render_pass`: two-phase render-pass validation — phase 1 `fill_arc_desc` checks attachment counts, load/store, transient and depth-stencil channels; phase 2 `RenderPassInfo::start` checks attachment formats/sample counts/extents, resolve targets, bytes-per-sample, multiview mask and dimension |
| Commands, pipelines and queries (9) | [`src/pipeline_layout.rs`](src/pipeline_layout.rs) | `validate_pipeline_layout`: bind-group-layout count limit, immediate-size feature/limit/4-byte alignment, and merging of each layout's binding counts in descriptor order with validation (preserving upstream `merge` semantics) |
| Commands, pipelines and queries (9) | [`src/query.rs`](src/query.rs) | `validate_query_set_descriptor`, `validate_query_use`, `validate_pass_timestamp_writes`, `validate_encoder_timestamp_write`, `validate_query_resolve`: query sets, query use, pass/encoder timestamp and resolve ordering and bound checks |
| Commands, pipelines and queries (9) | [`src/command.rs`](src/command.rs) | `validate_set_index_buffer` / `validate_set_vertex_buffer`, `validate_draw` / `validate_draw_indexed`, indirect / multi-draw families, `validate_dispatch_workgroups` and indirect dispatch, and the mesh/task draws (`validate_draw_mesh_tasks`, `validate_mesh_draw_multiview`, indirect / multi-draw / count wrappers, `WorkgroupSizeCheck`); `IndexState` / `VertexLimits` and binding-range resolution |
| Commands, pipelines and queries (9) | [`src/attachment_overlap.rs`](src/attachment_overlap.rs) | `validate_attachment_overlaps` / `validate_color_attachment_overlaps` / `validate_render_pass_attachment_overlaps`: caller-supplied `AttachmentIdentity` detects render-pass color / resolve (and port-extended depth) attachment subresource overlap, closing phase-2 F2; `pass.rs` unchanged |
| Commands, pipelines and queries (9) | [`src/pass_query.rs`](src/pass_query.rs) | `PassQueryState`: the pass-level query and timestamp state machine — the render-pass used-query map, separate active occlusion / pipeline-statistics slots, begin/end (`AlreadyStarted`, `AlreadyStopped`), end-of-pass `MissingEnd`, pass timestamp writes, and the compute-pass paths; closes phase-3 F3 |
| Commands, pipelines and queries (9) | [`src/pipeline_limits.rs`](src/pipeline_limits.rs) | `validate_vertex_pipeline_resource_limits` / `validate_render_pipeline_resource_limits`: render-pipeline resource counts — `max_bind_groups_plus_vertex_buffers`, `max_buffers_and_acceleration_structures_per_shader_stage` (skipped under strict WebGPU compliance); mesh pipelines skip both |
| WGSL front end (2) | [`src/wgsl_lexer.rs`](src/wgsl_lexer.rs) | WGSL lexer and numeric-literal parser (4,102 lines): 26 keywords, 146 reserved words, XID identifiers, all numeric literal forms, every syntactic token, comments and doc comments, template-list discovery, spans and line/column positions, `LexError` with spans |
| WGSL front end (2) | [`src/wgsl_parser.rs`](src/wgsl_parser.rs) | hand-written recursive-descent parser and span-carrying `Module` AST (2,973 lines): module items, types, statements, expressions with WGSL precedence, attributes and entry points; real vertex/fragment and compute shaders parse; syntax-only |

The groups are six layers: **types and metadata → descriptor validation → copy geometry → vertex and binding → commands, pipelines and queries → the WGSL front end**. For each module's upstream file, functions and line numbers, see the module map in [`ARCHITECTURE.md`](ARCHITECTURE.md) and the rule-level spec in [`docs/upstream-semantics.md`](docs/upstream-semantics.md).

**Release history.** v0.1.0 (2026-12-20) was phase 1's validation core: 16 modules, 619 tests, a 336 s / 295,592 B proof. v0.2 added the next batch's 3 modules (19 modules / 968 tests / 292 s / 360,896 B). v0.3 added `pipeline_layout`, `query`, `command` and `attachment_overlap` (23 modules / 1,188 tests / 400 s / 383,480 B). v0.4, the current release, starts the WGSL front end and finishes phase 3: `wgsl_lexer`, `wgsl_parser`, `pass_query`, `pipeline_limits`, and mesh/task draws in `command` (27 modules / 1,420 tests / 524 s / 635,912 B). **v0.3, v0.2 and v0.1.0 remain prior releases**; this README describes v0.4.

v0.4 spans phase 1 and phase 2: `pass_query` and `pipeline_limits` close the two remaining phase-3 gaps, while `wgsl_lexer` / `wgsl_parser` are the first slice of the phase-2 WGSL front end — lexing and parsing, not yet a semantic front end.

### Validation entry points

| What you want to validate | Entry point |
|---|---|
| Texture descriptor | `validate_texture_descriptor` (internally calls `validate_texture_dimension_size`) |
| Format sample type / guaranteed features | `TextureFormat::sample_type`, `TextureFormat::guaranteed_format_features` (with `guaranteed_format_features_checked`) |
| Buffer descriptor / allocation size | `validate_buffer_descriptor` / `padded_buffer_size` |
| Buffer binding (offset, range, size) | `validate_buffer_binding` |
| Linear layout for buffer↔texture copies | `validate_texture_buffer_copy` + `validate_linear_texture_data` |
| Texture copy range | `validate_texture_copy_range` (with the geometry types in `src/origin.rs`) |
| Sampler | `validate_sampler_descriptor` |
| Texture view | `validate_texture_view` (with `resolve_texture_view_defaults`) |
| Vertex buffer layout | `validate_vertex_buffers` / `validate_vertex_steps` |
| Bind-group layout / dynamic offsets | `validate_bind_group_layout_with_options` / `validate_dynamic_bindings` |
| Bind-group resource entries | `validate_bind_group` / `validate_bind_group_entry` |
| Pipeline-layout descriptor | `validate_pipeline_layout` |
| Query set / query use / timestamps / resolve | `validate_query_set_descriptor`, `validate_query_use`, `validate_pass_timestamp_writes`, `validate_encoder_timestamp_write`, `validate_query_resolve` |
| Pass-level query and timestamp state | `PassQueryState::new_render` / `new_compute` / `new_render_with_timestamp_writes`, `write_timestamp`, `begin_occlusion_query` / `end_occlusion_query`, `begin_pipeline_statistics_query` / `end_pipeline_statistics_query`, `apply_pass_timestamp_writes`, `finish` |
| Command state (index/vertex buffers, draw, indirect, dispatch) | `validate_set_index_buffer`, `validate_set_vertex_buffer`, `validate_draw` / `validate_draw_indexed`, `validate_draw_indirect` / `validate_multi_draw_indirect*`, `validate_dispatch_workgroups` / `validate_dispatch_workgroups_indirect` |
| Mesh/task draw commands | `validate_draw_mesh_tasks`, `validate_mesh_draw_multiview`, `validate_draw_mesh_tasks_indirect` / `validate_multi_draw_mesh_tasks_indirect` / `validate_multi_draw_mesh_tasks_indirect_count`, `WorkgroupSizeCheck` |
| Render-pipeline resource limits | `validate_vertex_pipeline_resource_limits` / `validate_render_pipeline_resource_limits` |
| Render-pass attachment overlap | `validate_color_attachment_overlaps` / `validate_render_pass_attachment_overlaps` |
| Four copy commands | `validate_buffer_to_buffer`, `validate_buffer_to_texture`, `validate_texture_to_buffer`, `validate_texture_to_texture`, `validate_copy_within_same_texture` |
| Render-pipeline fixed-function state | `validate_render_pipeline_state` (and per-part validators such as `validate_primitive_state`) |
| Render pass descriptor | `validate_render_pass` |
| WGSL lexer | `wgsl_lexer::lex` / `lex_with_options` / `Lexer`, `parse_number`, `parse_int_literal`, `parse_float_literal` |
| WGSL parser | `wgsl_parser::parse_module` / `parse_expression` / `parse_type`, `Parser` |

### Design conventions

- **Capabilities are explicit inputs.** Every adapter-dependent fact — `Limits`, `Features`, `DownlevelFlags`, `TextureFormatFeatures` — is passed in by the caller in a context; validators never query a GPU or hold device state.
- **Semantics and order follow upstream.** Rules, error-variant names and check priority are matched against pinned wgpu source; a rejection path must carry the specific upstream error category. Error payloads are adapted to this crate's own types (no resource identifiers, no verbatim `Display` text).
- **No `unsafe`, FFI, threads or proc macros.** `#![forbid(unsafe_code)]`; `[dependencies]` is empty; sources are ordinary `.rs` files acceptable to Rattle's Rust dialect. Cargo is only a **shadow project** for differential tests; `wgpu-types` 31.0.1 is an oracle in `[dev-dependencies]` and Rattle does not depend on it.
- **Each new batch keeps the same explicit boundary.** `pass` takes pure view state `AttachmentView` plus `PassValidationContext`; `bind_group_resource` takes metadata such as `BufferResource` / `SamplerResource` / `TextureViewResource`; `format_features` uses `FormatFeatureToggles` for the 4 format gates beyond the 32-bit `Features` (`RG11B10UFLOAT_RENDERABLE`, `BGRA8UNORM_STORAGE`, `FLOAT32_FILTERABLE`, `FLOAT32_BLENDABLE`) and wraps "check `required_features` first, then consult the guaranteed table" as `guaranteed_format_features_checked`. v0.3's `attachment_overlap` takes texture identity from the caller (`AttachmentIdentity`), so `pass.rs`'s `AttachmentView` stays pure view state and `validate_render_pass`'s signature is unchanged; `query` adds 4 feature gates via `QueryFeatureToggles`, `command` adds `MULTI_DRAW_INDIRECT_COUNT` / `BASE_VERTEX` via `CommandStateCapabilities`, and `pipeline_layout` accepts an already-validated `BindGroupLayoutSummary` instead of re-validating entries. v0.4 continues the pattern: `pass_query` identifies a query set with a caller-chosen `QuerySetRef { id, info }` rather than an `Arc`/tracker index; `pipeline_limits` consumes the `PipelineLayoutInfo` produced by `validate_pipeline_layout` plus a caller-selected `PipelineVertexProcessor`; and the mesh/task checks take `has_task_shader` as a caller boolean. The WGSL front end is deliberately syntax-only: the parser produces its own span-carrying AST, and name resolution, type checking, const evaluation, attribute validation and naga-IR lowering stay out of it.
- **Deliberate differences from upstream** (each covered by tests and docs): `label` and device/logging are omitted; `view_formats` is a separate parameter so descriptors carry no lifetime; `Features` / `DownlevelFlags` use local bit positions (named constants are the API; integer literals are not stable); two reachable upstream panics are totalized into explicit errors (`UnsupportedFormatAspect` / `InvalidFormatAspect`, `InvalidBlockDimensions`); `subsampling_factors` returns `(1,1)` instead of panicking for an invalid plane; `pass`'s bytes-per-sample returns `UnsupportedTargetFormat` instead of panicking for non-color/compressed formats, and `multiview_mask` `Some(0)` and ≥32 layers are totalized. v0.4 adds documented WGSL deviations (hex `f16` literals implemented where the naga pin returns `NotRepresentable`; hexadecimal mantissas wider than 128 bits handled instead of wrapping; lexical errors as `LexError { kind, span }` instead of naga tokens; keywords and reserved words classified at lex time; Unicode 13.0 XID tables) and parser choices (module directives and `switch` return an explicit `UnsupportedConstruct`; attributes are parsed generically; `MAX_RECURSION_DEPTH = 128`). `pass_query` adds a port-only `OcclusionQueryNotSupportedInComputePass` error and re-checks `TIMESTAMP_QUERY` in in-pass `write_timestamp`; `pipeline_limits` clamps a synthetic `given` value at `u32::MAX` where upstream would panic. The complete list is in [`ARCHITECTURE.md`](ARCHITECTURE.md), [`docs/rattle-port-guide.md`](docs/rattle-port-guide.md) and [`docs/phase4-review.md`](docs/phase4-review.md).

## Verification and evidence

Here is the whole picture first — **three layers of evidence answer three different questions, and none can stand in for another**:

| # | What was actually run | Result | What it establishes |
|---|---|---|---|
| 1 | `cargo test --locked` (Rust 1.88 shadow suite) | **1420 passed / 0 failed / 4 ignored** | Rules, check order and error payloads agree with pinned upstream (differential tests + independent oracles) |
| 2 | Native arm64 Rattle **stage 1** compile + smoke | Compiles and links; smoke ELF 1,197,512 B (`d8213451…`), exit 0 under qemu | The source parses, type-checks and lowers in the Rattle front end; a real run, **not a proof** |
| 3 | Official full Rattle **`--proved`** (x86-64 Linux, under qemu) | **524 s**; proved ELF **635,912 B**, SHA-256 `2cf62fe4…`, exit 0 under qemu | A Rust-dialect **memory-safety verdict** for the proof crate (27 modules + smoke main, 28 files) |

"qemu" here means `qemu-x86_64` inside an arm64 Alpine Linux VM. Each layer is examined in turn below.

### 1. Cargo shadow suite: 1,420 tests

`cargo test --locked` on Rust 1.88 gives **1420 passed, 0 failed, 4 ignored**, with no compiler warnings: 1,416 unit/integration tests across 31 targets plus 4 passing doc-tests (`wgsl_lexer` 3, `wgsl_parser` 1). The four ignored cases are `ignore` doc-test examples in context documentation in `src/view.rs`, `src/pass.rs`, `src/pipeline_layout.rs` and `src/pipeline_limits.rs` — not failing tests.

| Category | Test targets (count) | Subtotal |
|---|---|---:|
| Oracle-free unit tests | `unit` (`src/tests.rs`, also compiled by Rattle) 14 | 14 |
| Differential against crates.io `wgpu-types` 31.0.1 | `format_oracle` 6, `extent_oracle` 7, `copy_oracle` 19, `limits_oracle` 15, `format_features_tests` 22 (exhaustive) | 69 |
| Rules / boundaries / golden vectors | `validation_tests` 80, `view_tests` 82, `vertex_tests` 67, `bind_group_tests` 102, `copy_command_tests` 53, `pipeline_tests` 82, `sampler_tests` 21, `copy_range_oracle` 26, `pass_tests` 166, `bind_group_resource_tests` 155, `pipeline_layout_tests` 49, `query_tests` 35, `command_tests` 73, `attachment_overlap_tests` 70, `pass_query_tests` 50, `pipeline_limits_tests` 11, `wgsl_lexer_tests` 80, `wgsl_parser_tests` 63 | 1265 |
| Independent audit oracles | `validation_oracle` 21, `phase1_audit` 10, `phase1_batch2_audit` 9, `phase1_final_audit` 5, `phase2_audit` 6, `phase3_audit` 7, `phase4_audit` 10 | 68 |
| Passing doc-tests | `wgsl_lexer` 3, `wgsl_parser` 1 | 4 |
| **Total** | 31 test targets + 4 doc-tests | **1420** |

Three things give this suite its weight:

- **Differential testing against upstream.** `format_oracle` walks all 118 format values × 6 aspects; `extent_oracle` covers mip/physical sizes for 118 formats; `copy_oracle` compares every field of the linear copy layout with `wgpu-types` 31.0.1; `limits_oracle` covers all 61 fields and three sets of defaults; and `format_features_tests` runs 3,776 `guaranteed_format_features` comparisons (118 formats × 16 toggle masks × `TEXTURE_ATOMIC` on/off) plus 13,216 `sample_type` comparisons (118 × 7 aspects × 16 masks). The differential comparisons add up to millions of cases. Upstream serves only as an **oracle**; it is never part of the ported crate.
- **Rules and order.** Every error variant has an input that produces it; when several rules are violated at once, the test asserts the one upstream hits **first**. `copy_range_oracle` has no `wgpu-core` dependency and uses golden vectors derived rule by rule from the upstream implementation and the WebGPU spec. v0.4 adds token and number boundary vectors (`wgsl_lexer_tests`), grammar, precedence and error-span tests (`wgsl_parser_tests`), and the pass-query, pipeline-limit and mesh/task matrices.
- **Independent oracles.** `phase1_audit`, `phase1_batch2_audit` and `phase1_final_audit` were written by auditors who did not implement the code, and compare against a second implementation over random samples (25,000 texture-view descriptors, 25,000 vertex layouts, 30,000 bind-group entries, 20,000 random layouts, 20,000 dynamic-offset samples, 40,000 copy-range cases and 20,000 sampler descriptors). `phase2_audit` is 6 targeted probes covering the priority rules and success paths of the new modules; `phase3_audit` is 7 probes (6 fixed groups plus one naive-set model over 1,500 random identity lists); `phase4_audit` is 10 probes covering transcribed naga lexer test vectors and number boundaries, the render and compute pass-query state machine, pipeline limits, mesh/task commands and 3 parser probes (module/types, expression precedence, statements/errors/recursion). They **do not** call the port's own predicate functions, so they can catch a case where the implementation and its own tests are wrong together.

The auditor also noted that, except for the exhaustive `format_features` differential, these oracles are **representative samples**, not an exhaustive sweep of all `2^32` usage masks; boundaries and priority are pinned by golden vectors. The full list and the intent of each test are in [`tests/`](tests) and the seven audit reports.

### 2. Native arm64 macOS: stage 1 really compiled it

Upstream Rattle assumes an x86-64 Linux host (AVX2; bootstrapping needs 32 GiB of RAM and 4–6 hours). On an Apple M1 / arm64 macOS machine, this repository uses the prebuilt **stage 1** compiler from the `arm64-macos` fork `punnerud/rattle` and bundles the whole flow in [`scripts/rattle-arm64/`](scripts/rattle-arm64):

```sh
scripts/rattle-arm64/setup.sh      # sparse fork checkout + pinned stage 1 release, SHA-256 checks
scripts/rattle-arm64/build.sh      # native arm64 stage 1: src/, --tests bodies, smoke -> x86-64 Linux ELF
scripts/rattle-arm64/run-linux.sh  # run the smoke ELF under qemu-x86_64 in the arm64 Alpine Lima VM
scripts/rattle-arm64/prove.sh      # official full Rattle --proved (see the next section)
```

Actual results (`src/` tree hash `e1c19ce7…`, smoke source tree hash `2e110815…`):

- stage 1 **parsed, type-checked and lowered** `src/` (27 modules), the `--tests` bodies and the smoke main; `interface`, `object --baseline` and `link` all exited 0. This full rebuild took 66 s (the 4 `wgpu_rattle` steps 60 s + the 3 smoke steps 2 s; the 14 library steps were cached).
- The resulting **smoke ELF** is a 1,197,512-byte x86-64 Linux static-pie with SHA-256 `d8213451…` and BuildID `73387214b0c9c523`; it ran under `qemu-x86_64` 11.0.5 in an arm64 Alpine 3.24.4 Lima VM and **exited 0**. The extended smoke also calls `wgsl_lexer::lex`, `wgsl_parser::parse_module`, `PassQueryState::new_compute(QueryFeatureToggles::NONE)` + `finish()`, and `validate_render_pipeline_resource_limits(..., PipelineVertexProcessor::Mesh, ...)`, alongside the earlier batches' entry points (`validate_pipeline_layout`, `validate_query_set_descriptor` + `validate_query_resolve`, `validate_dispatch_workgroups` + `validate_set_vertex_buffer`, `validate_color_attachment_overlaps`).

**What this layer does not establish, stated plainly.** The stage 1 compiler has no verdict step (it is itself released unproved), and the `--tests` bodies are only compiled, not executed. Its output is an x86-64 Linux ELF: it cannot run natively on arm64, only through qemu. So "native arm64 stage 1 compiles it" establishes that **the Rattle front end accepts this source and lowers and links it**, plus one real smoke run; the **memory-safety verdict comes from full Rattle in the next section**. Full commands, checksums and target limits are in [`docs/local-rattle-arm64.md`](docs/local-rattle-arm64.md).

### 3. Official full Rattle --proved: a memory-safety verdict in 524 seconds

Official full Rattle (`rattle-3237c1496`, matching upstream commit `3237c1496…`) is an x86-64 Linux program. `prove.sh` runs `rattle-run --proved --build-only --threads 2` through qemu in the same arm64 Alpine VM, against a **single-crate proof bundle**:

- 27 `src/*.rs` modules (**byte-identical** to v0.4's `src/`) plus a `main.rs` generated from [`tools/rattle-smoke/src/main.rs`](tools/rattle-smoke/src/main.rs) (638 lines / 20,161 B) — 22,058 B of `main.rs` — for **28 `.rs` files** in total, tree hash `d0b05ec6…`.
- The proof crate **does not include** `src/lib.rs`, `src/tests.rs` or the Cargo integration tests in `tests/`.

This round (2026-12-20) gave:

| Item | Value |
|---|---|
| `rattle-run --proved --build-only --threads 2` | **exit 0, 524 s** (wall time 8m44.094s) |
| Proved ELF | **635,912 bytes**, x86-64 static-pie, BuildID `f3ce270d33e3b5bd` |
| Proved ELF SHA-256 | `2cf62fe47438f247f15b7af5e31fd1783bd92ae803ddb66296fb8d9fdd1f0641` |
| qemu-x86_64 run | exit 0 (run separately by the lead's script and the independent auditor) |
| Proof artifacts | theorem 150,458,151 B (SHA-256 `a48d9446…`); `proof/SHA256SUMS` 111/111 OK |
| Reachability | proved ELF contains **226 `proof_wgpu::` symbols** (117 in v0.3) — **partial**, see F9 below |

**What it proves.** Rattle returns a **memory-safety verdict** for this 28-file Rust-dialect bundle: under Rattle's checking model, the arithmetic, bounds and borrows in the bundle are safe. It is the strongest machine-checked result the project has, and it covers every path in the proof crate, not only the paths the tests exercise.

**Reachability (F9).** The proved ELF has 226 `proof_wgpu::` symbols (up from 117; `wgsl_lexer` 42, `wgsl_parser` 66, `pipeline_limits` 1, old `command` 3 — `pass_query` and the mesh/task validators are absent from the ELF, and `new_compute`/`finish` are inlined into `main`). But the smoke only calls a subset of the new API with valid inputs: `wgsl_lexer::lex` on one short program, `wgsl_parser::parse_module` on the same text, `PassQueryState::new_compute(QueryFeatureToggles::NONE)` + `finish()`, and `validate_render_pipeline_resource_limits(..., PipelineVertexProcessor::Mesh, ...)`. Not on any path from the smoke roots — compiled and named in the theorem, but not executed by qemu — are `write_timestamp`, `begin_*`/`end_*` occlusion and pipeline-statistics queries, `apply_pass_timestamp_writes`, `new_render*`, the Vertex branch of the pipeline limits, all mesh/task validators (`validate_mesh_draw_multiview`, `validate_draw_mesh_tasks*`, the indirect/count wrappers) and `WorkgroupSizeCheck`; the lexer/parser bodies are largely compiled, but only one tiny program is parsed at run time. The phase-3 theorem-only list (`validate_query_use`, `validate_pass_timestamp_writes`, `validate_encoder_timestamp_write`, `validate_draw` / `validate_draw_indexed`, the indirect draw family, `validate_set_index_buffer`, `validate_dispatch_workgroups_indirect`, `validate_render_pass_attachment_overlaps`, …) remains theorem-only. This is a coverage caveat, not a code defect — every function name is in the theorem, and it has the same shape as the phase-3 F9; extending the smoke and re-proving would remove the gap.

**What it does not prove.** It is not a functional-correctness proof, not a termination or panic-freedom proof, and not an AnTT `requires` / `ensures` contract proof — `specs/` and `proofs/` are empty, and the obligations are written in [`docs/verification-plan.md`](docs/verification-plan.md). The 1,420 Cargo tests and `src/tests.rs` are not in the proof crate; the smoke executes only **valid-input** paths, while invalid paths are covered by the theorem rather than executed by qemu; stage-1 compilation has no verdict of its own; and full Rattle is an x86-64 program running under qemu, not native arm64 code generation.

**The VM and the preflight.** v0.2's 292 s proof failed twice (a 1-second inline `wgpu_rattle::` path compile error; then an OOM kill in the theorem phase on a 2 GiB VM, exit 137 at 397 s). The VM was resized to 4 vCPU / 6 GiB for v0.3, and `prove.sh` gained a memory preflight: it reads the guest's `MemTotal` and exits 2 below the configured threshold, printing resize commands such as `limactl edit … --memory 8 --cpus 4` (it never resizes the VM itself); `--preflight` runs only the VM/tool/memory checks. This v0.4 run took place on **4 CPUs / 8 GiB**; the first line of `proof-summary.txt` records `VM memory preflight: guest MemTotal 8123708 kB (~7.75 GiB) >= 5500000 kB; OK` (the threshold at the time; it was raised to 7,500,000 kB after this run, and new-VM instructions now use `--cpus=4 --memory=8`), and the run succeeded on the first try (`prove.sh --threads 2`, started 2026-12-20 02:37:16 CST / 18:37:16Z, 524 s; host wall 8m44.094s).

All SHA-256 values, logs, historical archives and item-by-item limits are in [`docs/local-rattle-arm64.md`](docs/local-rattle-arm64.md); the independent audit's item-by-item check of this round is in section 11 of [`docs/phase4-review.md`](docs/phase4-review.md). The v0.3, v0.2 and v0.1.0 proof archives (`phase-3/`, `next-batch/`, `final-batch/` and so on) are kept under `build/rattle-arm64/proof/`.

### 4. Independent audits: seven reports, B2-1, and closing F2 and F3

The code cannot be its own witness. The repository keeps seven rule-by-rule reviews by **independent auditors** (people who did not implement the code and wrote only reports plus their own audit tests: `tests/validation_oracle.rs`, `tests/phase1_*_audit.rs`, `tests/phase2_audit.rs`, `tests/phase3_audit.rs`, `tests/phase4_audit.rs`) — one for phase 0, one for each of the three phase-1 rounds (batch 1, batch 2, final), one for phase 2, one for phase 3 and one for phase 4:

| Document | Reviewed | Conclusion |
|---|---|---|
| [`docs/conformance-review.md`](docs/conformance-review.md) | phase 0: extent, format, limits, flags, texture, buffer, binding, copy | rule-by-rule comparison with upstream; no functional defect; Rattle compatibility and coverage gaps recorded |
| [`docs/phase1-review.md`](docs/phase1-review.md) | phase 1: limits operations, copy range, sampler | no functional defect; independent oracle over 40,000 copy-range + 20,000 sampler samples, 0 mismatches; re-ran `--proved` and compared the ELF |
| [`docs/phase1-batch2-review.md`](docs/phase1-batch2-review.md) | batch 2: texture view, vertex layout, bind-group layout, dynamic offsets | **found one real defect, B2-1**; re-verified after the fix; independent oracle 0 mismatches |
| [`docs/phase1-final-review.md`](docs/phase1-final-review.md) | final batch: bind counts/arrays/accel/external, four copy commands, pipeline state, demo | no accept/reject or error-payload defect; rechecked the 619 tests and the 336 s / 295,592 B proof and demo (v0.1.0 snapshot); all remaining items Low/Info |
| [`docs/phase2-review.md`](docs/phase2-review.md) | phase 2 (next batch): render pass, bind-group resources, format features, Render Lab, Chinese README | no accept/reject or error-payload defect; 6 independent probe tests pass; the exhaustive `format_features` differential agrees with pinned upstream; rechecked the 292 s / 360,896 B proof; remaining items are documented gaps and toolchain notes |
| [`docs/phase3-review.md`](docs/phase3-review.md) | phase 3: pipeline layout, query, command state, attachment overlap, Render Lab / Chinese README state | no accept/reject, ordering or payload defect; 7 independent probes (including a naive-set model over 1,500 random identity lists) pass; F2 closed; rechecked the 400 s / 383,480 B proof; F9 records partial reachability |
| [`docs/phase4-review.md`](docs/phase4-review.md) | phase 4: WGSL lexer and parser, pass-query state machine, pipeline limits, mesh/task commands, READMEs | no accept/reject, ordering or payload defect; 10 independent probes (transcribed naga lexer vectors, number boundaries, the pass-query state machine, pipeline limits, mesh/task commands, 3 parser probes) pass; F3 closed; rechecked the 524 s / 635,912 B proof; F9 records partial reachability |

**What phase 4 closed.** `pass_query.rs` closes phase-3 F3: `QueryUseError::{AlreadyStarted, AlreadyStopped, MissingEnd}` are now produced — the render used-query map, the two separate active slots, `AlreadyStarted` taking and clearing the old active query, the `MissingEnd` order (occlusion before pipeline statistics) and the compute-pass paths are modelled. `command.rs` gains the mesh/task draws (`validate_draw_mesh_tasks`, `validate_mesh_draw_multiview`, the indirect and count wrappers, `WorkgroupSizeCheck`), and `pipeline_limits.rs` adds the two vertex-pipeline resource-count checks. The audit found no functional defect. Documented deviations remain: hex `f16`, wider hex mantissas, `LexError` spans and Unicode 13 tables in the lexer; a syntax-only parser with `UnsupportedConstruct` for module directives and `switch`; `QuerySetRef` identity and the extra `TIMESTAMP_QUERY` check in `pass_query`; and `u32::MAX` clamps in `pipeline_limits`.

**How F2 was closed (the overlap helper).** Phase-2 audit recorded F2: `validate_render_pass` had no texture identity and therefore accepted attachments that alias the same texture/mip/layer. v0.3 closes it with [`src/attachment_overlap.rs`](src/attachment_overlap.rs): the caller passes identity as `AttachmentIdentity` (`texture_id` replaces the tracker index). `validate_color_attachment_overlaps` reproduces upstream's color + resolve overlap set exactly (depth-stencil is not included); `validate_render_pass_attachment_overlaps` is a port extension that also includes depth-stencil (**stricter than upstream**; use the color helper for exact upstream behaviour). **`pass.rs` was not changed**: `validate_render_pass` itself still does not check overlap, and the caller must invoke the helper at the right point in the pass error order, with the same set of identities. The module's 1,500-trial random naive-set model and the targeted probes all pass.

**B2-1: whole-layout validation returned the wrong first error (fixed and re-verified).** Upstream's `create_bind_group_layout_impl` first pre-checks duplicate bindings in slice order through `EntryMap::from_entries`, then walks entries in ascending binding order. The old `validate_bind_group_layout` validated entries directly in slice order. Accept/reject were identical, but when two entries were invalid at once, the wrong error was returned. In the auditor's counterexample (binding 5 with invalid visibility, binding 2 with a multisampled float-filterable texture), upstream reports binding 2's `SampleTypeFloatFilterableBindingMultisampled`, while the old implementation reported binding 5's `InvalidVisibility`. The fix keeps the slice-order duplicate pre-check, then insertion-sorts indices by binding before validating each. Two old tests were updated to the ascending order, and the independent oracle checked 20,000 random layouts. B2-1 was the most valuable finding of that audit: it does not change accept/reject, but it changes the first error a caller sees — and error priority is part of upstream compatibility.

The remaining findings from the audit reports (gaps B2-2 onward, final-review F4–F10, phase-2 F2–F11, phase-3 F2–F9, phase-4 F1–F9 and so on) are not hidden: they are listed as known gaps in [Boundaries and what is not done](#boundaries-and-what-is-not-done). **No audit batch found an accept/reject or error-payload defect**; the only real defect found was B2-1 (error priority), which was fixed, tested and re-verified by the auditor; what phase 2, phase 3 and phase 4 found were documented gaps, deviations and evidence/toolchain notes (such as the 2 GiB VM OOM and the partial reachability F9).

## Demo

Demo has two front ends: a **Rust CLI (authoritative)** and a **browser page** (teaching and showcase, plus a 3D render scene).

### CLI: 16 scenarios

```sh
cargo run --example demo             # human-readable table; exit code 0 when 16/16 match
cargo run --example demo -- --json   # machine-readable: schema rattlegpu.demo.report.v1
cargo run --example demo -- --quiet  # only failures and the summary
cargo run --example demo -- --help
```

- 16 scenarios, **8 accept / 8 reject**, across 8 areas, one valid + one invalid each: texture descriptor, texture view, vertex layout, bind-group layout, dynamic offsets, copy range, sampler, limits.
- Every scenario calls a **real validator** in `src/` and compares the result with a hard-coded expectation; a rejecting scenario must also match the **specific Rust error variant name** — "right verdict, wrong error" fails too.
- Exit codes: 0 all match, 1 at least one mismatch, 2 command-line error. `--color=auto|always|never` and `--no-color` control ANSI; `--json` takes precedence over `--quiet`.
- The context is built explicitly (`Limits::defaults()`, `BC | NV12` features, all downlevel flags, a per-format usage/MSAA table), matching the context the web Lab declares.
- A full table of the 16 scenarios, `--json` fields and every assumed context are in [`docs/demo.md`](docs/demo.md). Source: [`examples/demo.rs`](examples/demo.rs).

### Browser Validation Lab

Online: **<https://wmjxiaojun.github.io/rattlegpu/>**. Three tabs, all offline, computed as you type, with no network requests:

| Tab | Rust counterpart | Capabilities |
|---|---|---|
| Texture descriptor | `src/texture.rs::validate_texture_descriptor` | 10 formats, D1/D2/D3, size/layers/mip/sample count/6 usage flags; a 13-step check trace in upstream order; presets |
| Copy layout calculator | `src/copy.rs` `validate_texture_buffer_copy` + `validate_linear_texture_data` | exact checked-u64 arithmetic with `BigInt`; shows `row_dense`, `row_stride`, `image_stride_bytes`, `bytes_in_copy`, `contiguous`, etc.; 7 presets |
| Limits check | `src/limits.rs::Limits::check_limits` | all 61 fields, 4 profiles (WebGPU defaults / Downlevel GLES 3.1 / WebGL2 downlevel / Unlimited), single-field overrides; lists every out-of-bounds field and marks the one Rust would report first |

The page also has URL-hash state (shareable permalinks), presets, keyboard accessibility and `prefers-reduced-motion` support. During development a temporary harness cross-checked the JS model against the Rust validators on 1,417 generated cases (0 mismatches); that harness is not checked in. **The Rust `src/`, `cargo test` and the CLI remain authoritative.**

The JS mirror's boundaries are explicit too: it covers only texture descriptor / copy layout / limits; it does not model texture creation, the direction-dependent copy format guards, `validate_texture_copy_range`, view formats, `STORAGE_ATOMIC` and so on. See sections 5 and 6 of [`docs/demo.md`](docs/demo.md).

### 3D Render Lab

The page's `#render-lab` is the first section after the hero (eyebrow: `01 · Render Lab · live GPU raster`), and it is a **real browser-GPU render**: a 24-facet "RattleGPU crystal" (hexagonal crown, twisted waist and hexagonal base; mint, cyan and purple flat-shaded facets, a key and a fill light, specular and Fresnel rim), with a wireframe overlay, three tilted orbit rings, a starfield of 520 additive quads plus 2 halo quads, and a fading ground grid, slowly rotating in 3D.

- **Backend order**: **WebGPU** first (WGSL vertex/fragment shaders, 4× MSAA, depth buffer); if unavailable, automatic fallback to **WebGL2** (GLSL ES 3.00, MSAA, depth buffer); if neither is available, a **Canvas 2D** painter's-algorithm soft renderer. The live badge shows the current backend (WebGPU / WebGL2 / Canvas 2D), FPS and the canvas drawing-buffer resolution.
- **Interaction**: `Pause rotation` / `Resume rotation`, a `Wireframe` toggle, a quality drop-down (Auto / High (2×) / Medium / Low, affecting resolution scale and star density), `Reset view`; drag on the canvas to orbit, or use the arrow keys (`Shift` for bigger steps, `Home` or `0` to reset; `prefers-reduced-motion` starts paused).
- **Debug hooks**: `?renderer=webgpu|webgl2|2d` tries the chosen backend first (falling back as usual); `window.RattleRenderLab.state()` / `.probe()` expose live state and a canvas luminance sample.
- **Zero external assets**: all scene logic is in [`docs/scene.js`](docs/scene.js) — geometry, lighting, matrices and the WGSL/GLSL shaders are generated inside the file; no library, model, texture, font or network request.
- **Measured**: headless Chrome 159 (Apple M1) on the automatic WebGPU path got 1158×622 / 356×267 drawing buffers at 1440 / 390 px width and 60 fps; forced WebGL2, forced Canvas 2D, automatic fallback, and the canvas swap after a simulated WebGPU configure failure all passed, with 0 console or page errors.

> **Where it fits.** The browser GPU rasterizer draws the scene's "real render output"; RattleGPU's Rust/Rattle validators guard the CPU-side descriptor boundary (formats, copy layouts, vertex strides, pipeline state). RattleGPU does not compile WGSL/GLSL or rasterize anything; the 3D scene itself is **not** something Rattle verifies or proves, and Render Lab is not in the `--proved` proof crate. It shows the division of labour between "the GPU actually drawing" and "the layer before the GPU being strictly validated".

### Run the web demo locally

```sh
python3 -m http.server -d docs 8000
# open http://localhost:8000/
```

There is no build step and nothing to install. The page loads only the local files [`docs/index.html`](docs/index.html), [`docs/demo.css`](docs/demo.css), [`docs/demo.js`](docs/demo.js) and [`docs/scene.js`](docs/scene.js); opening [`docs/index.html`](docs/index.html) directly via `file://` also works, but URL-hash state and "copy permalink" are most reliable over `http://localhost`. Also note that **WebGPU requires a secure context** (`https://` or `http://localhost`); if a browser does not expose WebGPU under `file://`, the Render Lab automatically falls back to WebGL2 — which is still real GPU rendering. The page is pure static, with no external fonts, images, scripts or analytics; [`docs/screenshot.png`](docs/screenshot.png) is its current screenshot.

## Quick start

The only hard requirement is **Rust 1.88+ and Cargo** (for the shadow tests and the CLI). Rattle itself does not have to be installed.

```sh
git clone https://github.com/WmjXiaoJun/rattlegpu.git
cd rattlegpu

# 1) 1420 Cargo tests: differential / oracle / rules and order
cargo test --locked

# 2) 16-scenario CLI demo
cargo run --example demo
cargo run --example demo -- --json
cargo run --example demo -- --quiet

# 3) offline web demo (Validation Lab + Render Lab)
python3 -m http.server -d docs 8000
# open http://localhost:8000/
```

The first run downloads the dev-dependency `wgpu-types = "31.0.1"` and the lockfile's dependencies through Cargo; the crate's own `[dependencies]` is empty, and the example uses only `std` and the public API. CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs `cargo test --locked` on `ubuntu-latest` and checks the bash syntax of the Rattle scripts — **it does not run the Rattle proof**.

### Reproducing the Rattle evidence on arm64 macOS

```sh
scripts/rattle-arm64/setup.sh      # sparse fork checkout + pinned stage 1 release, SHA-256 checks
scripts/rattle-arm64/build.sh      # native arm64 stage 1: compile src, --tests bodies, smoke
scripts/rattle-arm64/run-linux.sh  # run the smoke ELF under qemu-x86_64 in the arm64 Alpine VM
scripts/rattle-arm64/prove.sh      # official full Rattle --proved (524 s this round)
```

- `build.sh` alone needs no VM: an arm64 macOS host plus `git`, `curl` and `shasum`.
- `run-linux.sh` and `prove.sh` need Lima + an arm64 Alpine VM + `qemu-x86_64`; `prove.sh` first downloads and verifies the ~925 MB full Rattle distribution, then runs the whole `--proved` pipeline under qemu (524 s this round). **Memory**: the proof needs an 8 GiB-class VM (this round: 4 CPUs / 8 GiB, guest MemTotal 8,123,708 kB); `prove.sh` has a preflight on the guest's `MemTotal` — the threshold is now **7,500,000 kB**, below it the script exits 2 and prints the resize command (never resizes the VM itself); new-VM instructions use `--cpus=4 --memory=8`, and `--preflight` runs only the VM/tool/memory checks. The preflight line recorded for the v0.4 run passed under the earlier 5,500,000 kB threshold (see `proof-summary.txt`). For the history and F11 see [`docs/phase2-review.md`](docs/phase2-review.md).
- Do not mix the two paths: `build.sh` uses **native arm64 stage 1** and produces no verdict; `prove.sh` uses **official x86-64 full Rattle** and is the only source of `--proved`. Prerequisites, pinned SHA-256 values, exact commands and limits are in [`docs/local-rattle-arm64.md`](docs/local-rattle-arm64.md).

### Upstream x86-64 Linux / Bazel path (optional)

On an x86-64 Linux host with a sibling Rattle checkout (`../rattle`) and a bootstrapped `../rattle/rattle/build/rattle`:

```sh
./scripts/check-rattle.sh
# or, after setting up the environment described in docs/rattle-port-guide.md:
bazel build //:wgpu_rattle
bazel test //:wgpu_rattle_test
```

This is the upstream Rattle route: it needs x86-64 Linux + AVX2, 32 GiB of memory and 4–6 hours to bootstrap, and 16 GiB to run programs (see [`docs/rattle-port-guide.md`](docs/rattle-port-guide.md)). Most readers today do not need to take this path.

## Repository layout

```text
.
├── src/                    27 validation modules (incl. WGSL lexer/parser, pass-query state, pipeline limits) + lib.rs (crate root) + tests.rs (14 oracle-free unit tests)
├── tests/                  30 integration test files: Cargo differential / rule / independent-audit oracles (31 test targets total)
├── examples/demo.rs        16-scenario CLI demo
├── docs/                   static web demo (index.html / demo.css / demo.js / scene.js / screenshot.png)
│                           + specs, audits, verification evidence and roadmap documents
├── scripts/
│   ├── check-rattle.sh     x86-64 Linux upstream-Rattle preflight / test entry point
│   └── rattle-arm64/       reproducible arm64 macOS setup / build / run-linux / prove workflow
├── tools/rattle-smoke/     the smoke main compiled by Rattle (also the main of the proof crate)
├── ARCHITECTURE.md         architecture, module→upstream map, verification flow, design trade-offs
├── BUILD.bazel / MODULE.bazel / .bazelrc / .bazelversion   Rattle / Bazel integration
├── Cargo.toml / Cargo.lock Cargo shadow project (only dev-dependency: wgpu-types 31.0.1)
├── .github/workflows/ci.yml
├── LICENSE.MIT / LICENSE.APACHE / LICENSE.RATTLE / NOTICE.md
└── build/rattle-arm64/     local Rattle artifacts and proof evidence (gitignored; generate it yourself)
```

| Path | Contents |
|---|---|
| [`src/`](src) | v0.4's 27 validation modules + `lib.rs` + `tests.rs`; `src/tests.rs` is the oracle-free unit tests that both Cargo and Rattle compile |
| [`tests/`](tests) | 30 integration test files (31 Cargo test targets together with the `src/tests.rs` unit tests): differential tests against `wgpu-types` 31.0.1, golden vectors, rule/order tests, and the auditors' independent oracles |
| [`examples/demo.rs`](examples/demo.rs) | 16-scenario terminal report (`--json` / `--quiet` / `--color` / `--help`) |
| [`docs/`](docs) | the GitHub Pages site and all documents (see the index below) |
| [`scripts/rattle-arm64/`](scripts/rattle-arm64) | reproducible native arm64 stage 1 compile, qemu run and full Rattle `--proved` scripts |
| [`scripts/check-rattle.sh`](scripts/check-rattle.sh) | preflight + test entry point for the upstream x86-64 Linux Bazel path |
| [`tools/rattle-smoke/`](tools/rattle-smoke) | the smoke executable compiled into the proof crate (valid calls into the validation entry points) |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | what this slice is, the module-to-upstream map, the verification flow and design deviations |
| [`BUILD.bazel`](BUILD.bazel), [`MODULE.bazel`](MODULE.bazel), [`.bazelrc`](.bazelrc), [`.bazelversion`](.bazelversion) | Rattle / Bazel build integration |
| [`Cargo.toml`](Cargo.toml), [`Cargo.lock`](Cargo.lock) | the Cargo shadow project; `wgpu-types` is only in `[dev-dependencies]` |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | GitHub Actions: Cargo shadow tests + Rattle script syntax check |

### Documentation index

| Document | What it tells you |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | the structure of the slice, validation-flow details, trade-offs against upstream |
| [`docs/porting-roadmap.md`](docs/porting-roadmap.md) | why the validation layer first, the phase 0–5 route, feasibility and risks |
| [`docs/verification-plan.md`](docs/verification-plan.md) | the "safety" vs "functional" verification boundary, the formal model and AnTT proof obligations |
| [`docs/upstream-semantics.md`](docs/upstream-semantics.md) | rule-level upstream spec with line references at the pinned commit |
| [`docs/upstream-test-vectors.md`](docs/upstream-test-vectors.md) | literal vectors extracted or derived from upstream tests |
| [`docs/rattle-port-guide.md`](docs/rattle-port-guide.md) | Rattle Rust-dialect rules, build steps, limits and red flags |
| [`docs/local-rattle-arm64.md`](docs/local-rattle-arm64.md) | the arm64 Rattle toolchain, compile/prove results, qemu run, SHA-256 values and limits |
| [`docs/conformance-review.md`](docs/conformance-review.md) | phase-0 independent audit: rule-by-rule matrix and Rattle compatibility findings |
| [`docs/phase1-review.md`](docs/phase1-review.md) | phase-1 independent audit: limits operations, copy range, sampler |
| [`docs/phase1-batch2-review.md`](docs/phase1-batch2-review.md) | batch-2 independent audit: texture view, vertex layout, bind group (including B2-1) |
| [`docs/phase1-final-review.md`](docs/phase1-final-review.md) | final-batch independent audit: bind counts/arrays, copy commands, pipeline, demo |
| [`docs/phase2-review.md`](docs/phase2-review.md) | phase-2 (next batch) independent audit: render pass, bind-group resources, format features, Render Lab, Chinese README |
| [`docs/phase3-review.md`](docs/phase3-review.md) | phase-3 independent audit: pipeline layout, query, command state, attachment overlap, Render Lab / Chinese README state |
| [`docs/phase4-review.md`](docs/phase4-review.md) | phase-4 independent audit: WGSL lexer and parser, pass-query state machine, pipeline limits, mesh/task commands, READMEs |
| [`docs/demo.md`](docs/demo.md) | the complete guide to the CLI, Render Lab and Validation Lab, with presets and boundaries |
| [`NOTICE.md`](NOTICE.md) | upstream provenance, licenses and the "unofficial" statement |

## Boundaries and what is not done

v0.4 pushes the slice further — the WGSL front end has started and the phase-3 loose ends are closed — but it is still orders of magnitude away from a complete wgpu. This table is the honest boundary:

| Capability | v0.4 | Notes |
|---|---|---|
| Pure validation logic for the 27 modules, incl. the WGSL lexer and parser | ✅ | See [What is implemented](#what-is-implemented) |
| Cargo differential / oracle tests | ✅ 1420 passed | `cargo test --locked`: 1416 unit/integration + 4 doc-tests; plus 4 ignored doc-tests |
| Native arm64 Rattle stage 1 compile | ✅ | compile + smoke run pass; **not** a proof, and there is no verdict |
| Full Rattle `--proved` | ✅ memory-safety verdict | 524 s / 635,912 B / `2cf62fe4…`; for the 28-file proof crate only; qemu reachability is **partial** (F9) |
| WGSL lexer + syntax-only parser (new in v0.4) | ✅ start | 4,102-line lexer (80 tests) and 2,973-line parser (63 tests); real vertex/fragment and compute shaders parse; no name resolution, type checking, const evaluation, attribute validation, naga IR or codegen |
| mesh/task draws, pass-level query state, pipeline resource limits (new in v0.4) | ✅ | closes phase-3 F3; the pass-query state is pure (no tracker, encoder or HAL) |
| Render pass, bind-group resource entries, format feature tables (new in v0.2) | ✅ | the associated F2 overlap gap is closed in v0.3 by a helper (`pass.rs` unchanged) |
| pipeline-layout, query, command state, attachment overlap (new in v0.3) | ✅ | see below for the state-machine and tracker pieces still missing |
| AnTT functional contracts | ❌ | `specs/` and `proofs/` are empty; obligations are in `docs/verification-plan.md` |
| naga IR, WGSL type checking and code generation | ❌ | the v0.4 parser is syntax only |
| Complete command encoding and resource state machine | ❌ | phase 3: pure checks exist, but not a full encoder / resource tracker / state machine |
| GPU backends / FFI / device / queue / swapchain | ❌ | phase 4; today's Rattle cannot reach Metal / DX12 / WebGPU anyway |
| Native arm64 code generation | ❌ | stage 1 emits x86-64 code only |
| Drop-in wgpu API | ❌ | independent types; not a compatibility layer |

### Explicitly not included

- **naga / WGSL — only the front-end start exists.** v0.4 has a full WGSL lexer and a syntax-only parser/AST. Still missing: name resolution, type checking, const evaluation, attribute validation, shader module compilation, shader stage interfaces and inter-stage matching, pipeline layout compatibility, pipeline multiview mask, naga IR and any backend/code generation. The parser covers a substantial WGSL subset; module directives (`enable` / `requires` / `diagnostic`) and `switch` currently return `UnsupportedConstruct`, attributes are parsed generically (placement and arity are not validated), and there is no error recovery. The AST is the port's own, not naga's.
- **A complete command-encoding state machine.** v0.4 has: the four copy commands; render-pipeline fixed-function state (primitive / multisample / color / depth-stencil); render-pass descriptors and the attachment-overlap helper; bind-group resource entries; pipeline-layout descriptors; query sets / use / timestamps / resolve; the pass-level query state machine; mesh/task draws; the two render-pipeline resource-count limits; and command state for draw / draw_indexed / indirect draw / dispatch. Still missing: **command resource / pass state** and **indirect validation readback** (`is_ready`, missing pipeline/index/vertex buffer, bind groups / immediates, blend constant, error scope, encoder state; indirect argument contents, the `first_instance` feature and per-draw limits are not validated); **pipeline-layout validation takes a summary input** (entries are not re-validated; exclusive pipeline / derived layout / the HAL 8-layout limit are omitted), and the rest of pipeline creation is not covered; **query reset runs and the actual HAL calls** are omitted (`PassQueryState` is a pure state object, not an encoder; `finish` is non-consuming; pass timestamp writes are validated in the constructors); **compute passes** (upstream's `begin_compute_pass_inner` has no other descriptor validation besides timestamp writes); and resource tracking and initialization, submission order, device loss.
- **GPU backends and FFI.** No adapter enumeration, device creation, queue submission, resource allocation, shader compilation, swapchain or window system; no Vulkan / Metal / DX12 / GLES / browser WebGPU backend. Rattle currently targets x86-64 Linux only and has no verified FFI story.
- **AnTT functional-correctness proofs.** Only the Rust-dialect **memory-safety verdict** and Cargo tests exist; there are no `requires` / `ensures` contracts, and `specs/` and `proofs/` are empty. The Rattle verdict excludes `src/tests.rs` and the 1,420 tests, and does not imply functional correctness, termination or panic-freedom. The obligations to fill are listed in [`docs/verification-plan.md`](docs/verification-plan.md).
- **Adapter facts are inputs, not proved facts.** `Limits`, `Features`, `DownlevelFlags` and `TextureFormatFeatures` are supplied explicitly by the caller; the port does not query a GPU. If a caller supplies tables that do not match the real adapter, the verdict holds only for that table.
- **Known corners and adaptations (v0.3 and earlier).** `label` and device/logging are omitted; `view_formats` is a separate parameter; `Features` / `DownlevelFlags` use local bit positions; error payloads are adapted (not guaranteed to match upstream `Display` text verbatim); reachable upstream panics are totalized into errors. v0.3 adaptations: `attachment_overlap` uses `texture_id` instead of a tracker index, errors add `first_location`, and `validate_render_pass_attachment_overlaps` includes depth-stencil (stricter than upstream, F2); query uses `QueryFeatureToggles` for 4 feature gates, `end_query` uses u64, `bytes_used` saturates, and overflow is classified as `BufferOverrun` (F6); command uses `CommandStateCapabilities` for `MULTI_DRAW_INDIRECT_COUNT` / `BASE_VERTEX`, errors are flattened into `CommandStateError`, and `align_to` / `+1` saturate near `u64::MAX` (F6); pipeline_layout uses `immediates` / `strict_webgpu_compliance` booleans plus `PipelineLayoutFeature::Immediates` (F6). Upstream quirks kept in phase 3: `draw_indexed` does not check the vertex limit, the indirect count family's payload `count` is always 1, count-buffer offsets are not alignment-checked, pipeline-layout `merge` drops ray-tracing buckets, and unknown pipeline-statistics bits are counted (F7). Phase-2 leftovers: bytes-per-sample totalized (F4), multiview mask `Some(0)` / ≥32 layers totalized (F5), `strict_webgpu_compliance` / `selective_multiview` / `float32_filterable` are caller booleans (F6), `TextureViewResource` defaults (F7), the pass's format pre-checks and payload adaptations (F8). Earlier batches: the storage-texture format `required_features` gate is not modelled (the caller validates per entry), the pipeline's 7 capability gates are caller booleans, the smoke executes valid inputs only, and independent-audit random models are sampled (except the exhaustive `format_features`).
- **v0.4 corners and adaptations.** The WGSL lexer follows naga's grammar and number parser but deviates in documented places: hex `f16` literals are implemented where the naga pin returns `NotRepresentable`; hexadecimal mantissas wider than 128 bits are handled instead of wrapping; lexical errors are `LexError { kind, span }` rather than naga tokens; keywords and reserved words are classified at lex time; the XID tables are Unicode 13.0. The parser is syntax-only and has no error recovery; module directives and `switch` return `UnsupportedConstruct`; attributes are parsed generically; shift and relational operators are non-associative and must be parenthesised; recursion is bounded (`MAX_RECURSION_DEPTH = 128`). `pass_query` identifies query sets by `QuerySetRef { id, info }`, adds a port-only `OcclusionQueryNotSupportedInComputePass` error, re-checks `TIMESTAMP_QUERY` in in-pass `write_timestamp`, and validates pass timestamp writes in its constructors. `pipeline_limits` clamps a synthetic `given` at `u32::MAX` where upstream would panic and exposes the computed counts (`PipelineResourceCounts`). Mesh/task checks take `has_task_shader` as a caller boolean, totalize a `Some(0)` multiview mask to `None`, and map `EXPERIMENTAL_MESH_SHADER_MULTIVIEW` / `MeshPipelineMultiviewLimitsViolated`; `WorkgroupSizeCheck::Zero` is never produced by the helper. Upstream quirks kept in phase 4: the compute-pass `finish()` has no `MissingEnd` check (an active pipeline-statistics query survives it); `AlreadyStarted` takes and clears the old active query; a failed `begin_*` still marks its slot used in a render pass; `OutOfBounds` never touches the query map; pass timestamp writes require only `TIMESTAMP_QUERY` while in-pass `write_timestamp` requires `TIMESTAMP_QUERY_INSIDE_PASSES`; mesh/task draws use the mesh or task limit pair depending on `has_task_shader`; the compute dispatch limit is not consulted.
- **The Rattle Rust-dialect boundary.** Single crate, ordinary `.rs`, no external dependencies, no `unsafe`, no FFI, no threads, no proc macros; no package manager. `src/tests.rs` is compiled by Rattle, but it is not in the `--proved` proof crate.

**How F2 was closed, and its boundary.** Phase 2's F2 is closed in v0.3 by the helper in [`src/attachment_overlap.rs`](src/attachment_overlap.rs): the caller passes `AttachmentIdentity`, `validate_color_attachment_overlaps` reproduces upstream's color + resolve overlap set exactly, and `validate_render_pass_attachment_overlaps` additionally includes depth-stencil (stricter than upstream). **`pass.rs` is unchanged** — `validate_render_pass` itself still does not check overlap, and the caller must explicitly invoke the helper at a point consistent with the pass error order, with the same set of identities. See [Verification and evidence](#verification-and-evidence) and section 3 of [`docs/phase3-review.md`](docs/phase3-review.md).

**Phase-4 reachability (F9).** The proof crate is 28 files with 226 `proof_wgpu::` symbols (117 in v0.3), but the smoke still executes only a subset of the new API. On a qemu path: `wgsl_lexer::lex` on one short program, `wgsl_parser::parse_module` on the same text, `PassQueryState::new_compute(QueryFeatureToggles::NONE)` + `finish()`, and `validate_render_pipeline_resource_limits(..., PipelineVertexProcessor::Mesh, ...)`. Theorem-only (compiled and named, but not executed by qemu): `write_timestamp`, `begin_*`/`end_*` queries, `apply_pass_timestamp_writes`, `new_render*`, the Vertex branch of the pipeline limits, all mesh/task validators (`validate_mesh_draw_multiview`, `validate_draw_mesh_tasks*`, the indirect/count wrappers) and `WorkgroupSizeCheck`; most of the WGSL grammar is likewise compiled but only one tiny program is parsed at run time. The phase-3 theorem-only list (`validate_query_use`, `validate_pass_timestamp_writes`, `validate_encoder_timestamp_write`, `validate_draw` / `validate_draw_indexed`, indirect draws, `validate_set_index_buffer`, `validate_dispatch_workgroups_indirect`, `validate_render_pass_attachment_overlaps`, …) remains theorem-only. This is not a code defect; it is a recorded caveat of the evidence (see [Verification and evidence](#verification-and-evidence)).

Further ahead lie the rest of phase 2 (WGSL type checking, naga IR, shader interfaces), phase 3 (the wgpu-core resource state machine) and phase 4 (GPU backends); the full order and rationale are in [`docs/porting-roadmap.md`](docs/porting-roadmap.md).

## License and provenance

- **License**: **MIT OR Apache-2.0**, dual-licensed (your choice). Copies: [`LICENSE.MIT`](LICENSE.MIT), [`LICENSE.APACHE`](LICENSE.APACHE). Rattle's Apache-2.0 license copy is [`LICENSE.RATTLE`](LICENSE.RATTLE); this repository does not contain Rattle compiler code.
- **Provenance**: algorithms, constants, validation rules, types and some test vectors are adapted from [`gfx-rs/wgpu`](https://github.com/gfx-rs/wgpu) at pinned commit `cf742e1dc3c66830644fee5e7ce2b97712ecc64a` (trunk, 2026-12-18); Rattle build conventions follow [`anthropics/rattle`](https://github.com/anthropics/rattle) at commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`; `--proved` uses the official `rattle-3237c1496` distribution. Native arm64 stage 1 comes from the `arm64-macos` fork [`punnerud/rattle`](https://github.com/punnerud/rattle), with every release asset SHA-256 verified.
- **Disclaimer**: this is an **unofficial** research port, not affiliated with or endorsed by the wgpu maintainers or Anthropic. See [`NOTICE.md`](NOTICE.md) and the line-referenced source notes in [`docs/upstream-semantics.md`](docs/upstream-semantics.md).

---

**RattleGPU v0.4** · [Live demo](https://wmjxiaojun.github.io/rattlegpu/) · [GitHub](https://github.com/WmjXiaoJun/rattlegpu) · [简体中文](README.zh-CN.md) · [MIT OR Apache-2.0](LICENSE.MIT)

It is still far from a complete wgpu; but it stands on its own, and it says plainly what is still missing.
