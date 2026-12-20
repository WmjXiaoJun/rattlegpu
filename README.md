# RattleGPU

> **wgpu, rewritten in Rattle — from a parser-safe validation core to a proved executable.**

**[▶ Live demo](https://wmjxiaojun.github.io/rattlegpu/)** · **[GitHub](https://github.com/WmjXiaoJun/rattlegpu)** · **[简体中文](README.zh-CN.md)** · `cargo run --example demo`

[![RattleGPU live demo — Validation Lab, 3D Render Lab, proof evidence and architecture](docs/screenshot.png)](https://wmjxiaojun.github.io/rattlegpu/)

**v0.6.1** · Phase 1 validation core + phase 2 WGSL front end, semantic layer, Naga-style IR and round-trip emitter (phase-7 batch) · 2026-12-20 · Earlier releases: v0.6.0, v0.5.0, v0.4.0, v0.3.0, v0.2.0, v0.1.0

> **Versioning:** RattleGPU is pre-1.0. Releases use `0.MINOR.PATCH`; there is no 1.0 yet. Earlier milestone labels were renumbered to `v0.1.0`–`v0.6.0`. [`VERSION`](VERSION) is the single source of truth (currently `0.6.1`); see [`docs/versioning.md`](docs/versioning.md) for the 0.x policy and release checklist.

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

**RattleGPU is a vertical-slice rewrite of wgpu's validation layer.** It does not wrap wgpu or call into it: the code in `src/` is a reimplementation written in Rattle's Rust dialect, following pinned upstream algorithm by algorithm. The input is a WebGPU descriptor or copy request plus a **caller-supplied** capabilities context (`Limits`, `Features`, `DownlevelFlags`, `TextureFormatFeatures`); the output is either `Ok(())` or the one specific error selected in upstream check order. A second front end takes WGSL source all the way to a validated Naga-style IR: a lexer, a parser/AST, a semantic layer (name resolution, type system and layout, type checking, constant evaluation, entry-point interface and inter-stage matching) — v0.5.0 — and, new in v0.6.0, a Naga-style IR data model, a WGSL→IR lowerer and an IR validator — plus, new in v0.6.1, an IR→WGSL emitter and a round-trip compile pipeline. There is still no naga-crate integration or GPU code generation: emitted WGSL is re-parsed and re-compiled by this crate, not executed on a GPU.

It covers texture and buffer descriptors, buffer bindings, samplers, texture views, vertex-buffer layouts, bind-group layouts (including binding counts and arrays) and bind-group resource entries, the four copy commands, the texture copy range, the fixed-function state of the render pipeline, render-pass descriptors and attachment subresource overlap, pipeline-layout descriptors, query sets / timestamps / query resolves, the command state for draw / draw_indexed / indirect draw / dispatch including mesh/task draws, the pass-level query and timestamp state machine, render-pipeline resource-count limits, and a WGSL front end — lexer, parser and semantic layer (name resolution, types and layout, type checking, constant evaluation, entry-point interface and inter-stage matching) — followed by a Naga-style IR: data model, WGSL→IR lowering and an IR validator, an IR→WGSL emitter and a round-trip compile pipeline — plus the format metadata those rules depend on (including the `sample_type` and `guaranteed_format_features` tables), geometry, and limit arithmetic. The 35 modules are listed under [What is implemented](#what-is-implemented).

> **Current version: v0.6.1 (2026-12-20).** Phase-7 batch, a minor patch: an IR→WGSL emitter and a round-trip compile pipeline land on top of the v0.6.0 Naga-style IR. It adds `wgsl_emit.rs` (IR → WGSL: 4,972 lines, 30 tests) and `wgsl_pipeline.rs` (parse → semantics → lower → validate → emit: 406 lines, 14 tests), plus the four-scene Render Lab gallery and version-control hardening (`VERSION`, `docs/versioning.md`). There are now **35 modules**; `cargo test --locked` reports **1895 passed / 0 failed / 4 ignored** (1,885 unit/integration + 10 passing doc-tests, 42 targets); native arm64 stage 1 compiles the source; and official full Rattle `--proved` produced a **2,323,616-byte** proved ELF in **1205 seconds** (SHA-256 `6f588ad3…`, BuildID `6e4afe9c1ed9863a`, exit 0 under qemu). **v0.6.0 (33 modules / 1,837 tests / 1150 s / 2,143,080 B), v0.5.0 (30 modules / 1,678 tests / 792 s / 1,332,712 B), v0.4.0 (27 modules / 1,420 tests / 524 s / 635,912 B), v0.3.0 (23 modules / 1,188 tests / 400 s / 383,480 B), v0.2.0 (19 modules / 968 tests / 292 s / 360,896 B) and v0.1.0 (16 modules / 619 tests / 336 s / 295,592 B) remain prior releases.** This is a Rust-dialect **memory-safety verdict**, not a functional-correctness proof — see [Verification and evidence](#verification-and-evidence) and [Boundaries and what is not done](#boundaries-and-what-is-not-done) for details and limits.

### What the name means

**RattleGPU = Rattle + GPU.** Rattle is [Anthropic's open-source, verification-oriented Rust dialect and compiler](https://github.com/anthropics/rattle); GPU points at the domain it serves — [wgpu](https://github.com/gfx-rs/wgpu) and WebGPU. The crate is named `wgpu_rattle` (Cargo package `wgpu-rattle`), while the project and demo brand is **RattleGPU**; the English tagline is "**wgpu, rewritten in Rattle**".

The name is half literal and half self-deprecating. Literal, because it is wgpu's validation layer written in Rattle. Self-deprecating, because a rattle is a child's toy that makes a noise but is not a roaring graphics engine. So far this project has tightened only one screw: the purest layer, the one that most deserves strict checking, done carefully — and an honest account of what it does not do.

## Live demo

**<https://wmjxiaojun.github.io/rattlegpu/>**

The page is served straight from this repository's [`docs/`](docs) directory by GitHub Pages: plain static HTML/CSS/JS, **no build step, no external fonts, images or scripts, and no analytics**. A page load uses only the local `demo.css`, `demo.js`, `scenes.js` and `scene.js` (plus a data-URI favicon).

Three things you can play with once it opens:

- **Render Lab** — a four-scene gallery genuinely rasterized by the browser's GPU: Crystal (default), Wave grid, Particle vortex and Fractal plasma (this is the first section after the hero). See [Demo → 3D Render Lab](#3d-render-lab).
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

v0.6.1's validation core is **35 modules**: v0.6.0's 33 plus `wgsl_emit.rs` and `wgsl_pipeline.rs`. `src/` holds 37 `.rs` files (35 modules + `lib.rs` + `tests.rs`); `src/tests.rs` is 14 oracle-free unit tests. Together they cover the vertical path from "descriptor / command in" to "verdict in upstream order":

```text
  descriptor / copy request
        │
        │  explicit context: Limits · Features · DownlevelFlags · TextureFormatFeatures
        ▼
  validate_* (src/*.rs) ──►  Ok(())
                         └─►  Err(the specific error selected by upstream priority)
```

In parallel, the WGSL front end goes `WGSL source → wgsl_lexer::lex → tokens → wgsl_parser::parse_module → span-carrying AST → wgsl_semantics::check_module → SemanticProgram → wgsl_lower::lower_module → naga_ir::Module → naga_validate::validate_module → ModuleInfo → wgsl_emit::emit_module → WGSL text`; `wgsl_pipeline::compile_wgsl` runs the whole chain and `roundtrip_wgsl` compiles the emitted text again. `wgsl_interface::validate_shader_interface` / `validate_inter_stage` validate the entry-point and inter-stage interface, and `wgsl_const_eval` is a standalone evaluator for `const` / `override` expressions, array lengths and workgroup sizes. The semantic layer is a **real checker for a substantial WGSL subset**, and the v0.6.0 IR is a hand-written, Naga-style model, lowerer and validator — **not the naga crate**: there are flat expression arenas (no `Emit`), no short-circuit lowering for `&&` / `||` right-hand calls, no uniformity or dominance analysis, and several documented approximations remain. The v0.6.1 emitter closes the loop back to WGSL text, which the pipeline re-parses and re-compiles; it is still not GPU code generation.

### The 35 modules, grouped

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
| WGSL semantics (3) | [`src/wgsl_semantics.rs`](src/wgsl_semantics.rs) | WGSL semantic analysis (11,407 lines): name resolution, the type system (abstract/concrete scalars, vectors, matrices, arrays, structs, atomics, pointers, textures, samplers, binding arrays) and `AlignOf` / `SizeOf` layout with `@align` / `@size`, declaration and scope rules, expression/statement typing, pointer/reference rules and entry-point structure; `check_module` → `SemanticProgram` or span-carrying `SemanticError`s (up to `MAX_ERRORS = 200`) |
| WGSL semantics (3) | [`src/wgsl_interface.rs`](src/wgsl_interface.rs) | WGSL entry-point interface (3,817 lines): stage IO (`@location` / `@builtin`), the built-in table, interpolation, `@invariant` / `@blend_src`, compute workgroup size, `@group` / `@binding` resources, inter-stage matching and device limits; `validate_shader_interface`, `validate_inter_stage`, `InterfaceValidationContext` |
| WGSL semantics (3) | [`src/wgsl_const_eval.rs`](src/wgsl_const_eval.rs) | WGSL constant evaluator (6,310 lines): scalar/vector constant values and types, checked arithmetic, conversions, vector constructors, a builtin subset, module `const` / `override` resolution, `const_assert`, array lengths and workgroup sizes; `evaluate_expr`, `evaluate_module_constants*`, `eval_array_length`, `eval_workgroup_size*` |
| Naga-style IR (3) | [`src/naga_ir.rs`](src/naga_ir.rs) | Naga-style IR data model (3,409 lines): handle newtypes and `Arena<T>`, `Module` arenas (types, constants, overrides, global variables, functions, entry points), per-function expression arenas, `Type` / `TypeInner`, and naga-style `Expression`, `Statement`, `Block`, `SwitchCase` and operator enums; data only — no type checking, evaluation or emission |
| Naga-style IR (3) | [`src/wgsl_lower.rs`](src/wgsl_lower.rs) | WGSL AST + semantic program → IR lowering (7,503 lines): `lower_module(&ast, &semantics)` — types and layouts, constants/overrides/globals, functions and entry points, control flow, pointers, atomics/barriers/textures, IO bindings/interpolation/`@invariant`; span-carrying `LowerError` |
| Naga-style IR (3) | [`src/naga_validate.rs`](src/naga_validate.rs) | IR validator (9,083 lines): `validate_module(&Module, &ValidationOptions)` → `ModuleInfo` or `ValidationError { kind, message, context }`; 132 error kinds, `ValidationFlags` and capability masks, and a documented order (types → global expressions → initializers → constants → overrides → globals → signatures → bodies → call graph → entry points); never panics on malformed handles |
| WGSL emit & pipeline (2) | [`src/wgsl_emit.rs`](src/wgsl_emit.rs) | IR → WGSL emitter (4,972 lines): `emit_module(&Module)` validates first, then `emit_validated(&module, &ModuleInfo, &EmitOptions)` — three-address reconstruction with generated `_emit_tN` temporaries, precedence-aware parenthesisation, literal spellings (hex floats, bitcast temporaries, `-2147483648`), `EmitOptions { indent_width }` and `EmitErrorKind` diagnostics; never panics on malformed IR |
| WGSL emit & pipeline (2) | [`src/wgsl_pipeline.rs`](src/wgsl_pipeline.rs) | round-trip compile pipeline (406 lines): `compile_wgsl` / `compile_wgsl_with_options`, `compile_ir`, `roundtrip_wgsl`, `parse_and_check`; `Compilation { ast, semantics, module, info, wgsl }`, `Roundtrip`, `PipelineStage` (Parse/Semantics/Lower/Validate/Emit), and a stage-attributed `PipelineError` keeping the original error detail and spans |

The groups are nine layers: **types and metadata → descriptor validation → copy geometry → vertex and binding → commands, pipelines and queries → the WGSL front end → the WGSL semantic layer → the Naga-style IR → the WGSL emitter and round-trip pipeline**. For each module's upstream file, functions and line numbers, see the module map in [`ARCHITECTURE.md`](ARCHITECTURE.md) and the rule-level spec in [`docs/upstream-semantics.md`](docs/upstream-semantics.md).

**Release history.** v0.1.0 (2026-12-20) was phase 1's validation core: 16 modules, 619 tests, a 336 s / 295,592 B proof. v0.2.0 added the next batch's 3 modules (19 modules / 968 tests / 292 s / 360,896 B). v0.3.0 added `pipeline_layout`, `query`, `command` and `attachment_overlap` (23 modules / 1,188 tests / 400 s / 383,480 B). v0.4.0 added `wgsl_lexer`, `wgsl_parser`, `pass_query` and `pipeline_limits`, and mesh/task draws in `command` (27 modules / 1,420 tests / 524 s / 635,912 B). v0.5.0 added the WGSL semantic layer: `wgsl_semantics`, `wgsl_interface` and `wgsl_const_eval` (30 modules / 1,678 tests / 792 s / 1,332,712 B). v0.6.0 added the Naga-style IR layer: `naga_ir`, `wgsl_lower` and `naga_validate` (33 modules / 1,837 tests / 1150 s / 2,143,080 B). v0.6.1, the current release, is a minor patch: it adds the IR→WGSL emitter and round-trip pipeline (`wgsl_emit`, `wgsl_pipeline`), the four-scene Render Lab gallery and version-control hardening (35 modules / 1,895 tests / 1205 s / 2,323,616 B). **v0.6.0, v0.5.0, v0.4.0, v0.3.0, v0.2.0 and v0.1.0 remain prior releases**; this README describes v0.6.1.

v0.6.1 is a patch on v0.6.0: the lexer, parser, semantic layer, IR, lowerer and validator are unchanged; the batch adds `wgsl_emit` / `wgsl_pipeline` (IR → WGSL text and a round-trip compile pipeline), the four-scene Render Lab gallery (`docs/scenes.js`) and the version-control policy (`VERSION`, `docs/versioning.md`). The emitter closes the WGSL loop — parse → check → lower → validate → emit → re-parse — but emitted WGSL is not run on a GPU, and the documented emitter/pipeline subset limits remain.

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
| WGSL semantic check (names, types, layout) | `wgsl_semantics::check_module`, `SemanticProgram` (`layout_of`, `is_constructible`, `is_host_shareable`, `type_name`, `function_by_name`, …) |
| WGSL entry-point interface | `wgsl_interface::validate_shader_interface`, `validate_inter_stage`, `InterfaceValidationContext` |
| WGSL constant evaluation | `wgsl_const_eval::evaluate_expr`, `evaluate_module_constants` / `evaluate_module_constants_with_overrides`, `eval_array_length`, `eval_workgroup_size`, `eval_function_workgroup_size`, `eval_workgroup_size_exprs` |
| WGSL → Naga-style IR lowering | `wgsl_lower::lower_module(&ast, &semantics)`, `LowerError { kind, message, span }` |
| Naga-style IR data model | `naga_ir::Module`, `Arena<T>`, handle newtypes, `Type` / `TypeInner`, `Expression` / `Statement` / `Block`, `Function`, `EntryPoint` |
| IR validation | `naga_validate::validate_module(&Module, &ValidationOptions)`, `ModuleInfo`, `ValidationError`, `ValidationFlags`, `Capabilities` |
| IR → WGSL emission | `wgsl_emit::emit_module`, `emit_validated`, `EmitOptions`, `EmitError` |
| WGSL round-trip pipeline | `wgsl_pipeline::compile_wgsl` / `compile_wgsl_with_options`, `compile_ir`, `roundtrip_wgsl`, `parse_and_check`, `Compilation`, `Roundtrip` |

### Design conventions

- **Capabilities are explicit inputs.** Every adapter-dependent fact — `Limits`, `Features`, `DownlevelFlags`, `TextureFormatFeatures` — is passed in by the caller in a context; validators never query a GPU or hold device state.
- **Semantics and order follow upstream.** Rules, error-variant names and check priority are matched against pinned wgpu source; a rejection path must carry the specific upstream error category. Error payloads are adapted to this crate's own types (no resource identifiers, no verbatim `Display` text).
- **No `unsafe`, FFI, threads or proc macros.** `#![forbid(unsafe_code)]`; `[dependencies]` is empty; sources are ordinary `.rs` files acceptable to Rattle's Rust dialect. Cargo is only a **shadow project** for differential tests; `wgpu-types` 31.0.1 is an oracle in `[dev-dependencies]` and Rattle does not depend on it.
- **Each new batch keeps the same explicit boundary.** `pass` takes pure view state `AttachmentView` plus `PassValidationContext`; `bind_group_resource` takes metadata such as `BufferResource` / `SamplerResource` / `TextureViewResource`; `format_features` uses `FormatFeatureToggles` for the 4 format gates beyond the 32-bit `Features` (`RG11B10UFLOAT_RENDERABLE`, `BGRA8UNORM_STORAGE`, `FLOAT32_FILTERABLE`, `FLOAT32_BLENDABLE`) and wraps "check `required_features` first, then consult the guaranteed table" as `guaranteed_format_features_checked`. v0.3.0's `attachment_overlap` takes texture identity from the caller (`AttachmentIdentity`), so `pass.rs`'s `AttachmentView` stays pure view state and `validate_render_pass`'s signature is unchanged; `query` adds 4 feature gates via `QueryFeatureToggles`, `command` adds `MULTI_DRAW_INDIRECT_COUNT` / `BASE_VERTEX` via `CommandStateCapabilities`, and `pipeline_layout` accepts an already-validated `BindGroupLayoutSummary` instead of re-validating entries. v0.4.0 continues the pattern: `pass_query` identifies a query set with a caller-chosen `QuerySetRef { id, info }` rather than an `Arc`/tracker index; `pipeline_limits` consumes the `PipelineLayoutInfo` produced by `validate_pipeline_layout` plus a caller-selected `PipelineVertexProcessor`; and the mesh/task checks take `has_task_shader` as a caller boolean. v0.5.0 builds the semantic layer on the parser's own span-carrying AST: `wgsl_semantics::check_module` returns a `SemanticProgram` or up to `MAX_ERRORS = 200` span-carrying `SemanticError`s; `wgsl_interface::validate_shader_interface` takes an `InterfaceValidationContext` (device `Limits`, optional limit checks) and `validate_inter_stage` matches a vertex/fragment pair; `wgsl_const_eval` evaluates against a caller-built `ConstEnv` and is standalone. v0.6.0 adds the IR boundary: `wgsl_lower::lower_module(&ast, &semantics)` consumes an already-checked `SemanticProgram` and produces `naga_ir::Module` or a span-carrying `LowerError`; `naga_validate::validate_module(&module, &ValidationOptions)` returns `ModuleInfo` or `ValidationError { kind, message, context }`; its validation order (types → global expressions → initializers → constants → overrides → globals → all function signatures → all bodies → call graph → entry points) is part of the API contract, and `ValidationFlags` only skip optional rule groups, never handle/type/typing validation. v0.6.1 closes the loop at the text boundary: `wgsl_emit::emit_module(&module)` validates with the default options and then emits WGSL (`emit_validated(&module, &ModuleInfo, &EmitOptions)`); `wgsl_pipeline::compile_wgsl(source)` runs parse → semantic check → lower → validate → emit and returns a `Compilation { ast, semantics, module, info, wgsl }`, `roundtrip_wgsl` compiles the emitted text again (`Roundtrip { first, second }`), and `PipelineStage` attributes any failure to Parse / Semantics / Lower / Validate / Emit.
- **Deliberate differences from upstream** (each covered by tests and docs): `label` and device/logging are omitted; `view_formats` is a separate parameter so descriptors carry no lifetime; `Features` / `DownlevelFlags` use local bit positions (named constants are the API; integer literals are not stable); two reachable upstream panics are totalized into explicit errors (`UnsupportedFormatAspect` / `InvalidFormatAspect`, `InvalidBlockDimensions`); `subsampling_factors` returns `(1,1)` instead of panicking for an invalid plane; `pass`'s bytes-per-sample returns `UnsupportedTargetFormat` instead of panicking for non-color/compressed formats, and `multiview_mask` `Some(0)` and ≥32 layers are totalized. v0.4.0 adds documented WGSL deviations (hex `f16` literals implemented where the naga pin returns `NotRepresentable`; hexadecimal mantissas wider than 128 bits handled instead of wrapping; lexical errors as `LexError { kind, span }` instead of naga tokens; keywords and reserved words classified at lex time; Unicode 13.0 XID tables) and parser choices (module directives and `switch` return an explicit `UnsupportedConstruct`; attributes are parsed generically; `MAX_RECURSION_DEPTH = 128`). `pass_query` adds a port-only `OcclusionQueryNotSupportedInComputePass` error and re-checks `TIMESTAMP_QUERY` in in-pass `write_timestamp`; `pipeline_limits` clamps a synthetic `given` value at `u32::MAX` where upstream would panic. The complete list is in [`ARCHITECTURE.md`](ARCHITECTURE.md), [`docs/rattle-port-guide.md`](docs/rattle-port-guide.md) and [`docs/phase4-review.md`](docs/phase4-review.md).
- **The WGSL semantic layer is spec-derived and honest about its subset.** `wgsl_semantics` is a multi-diagnostic checker (`SemanticError { kind, message, span }`, sorted by span, up to `MAX_ERRORS = 200`) for a substantial WGSL subset: name resolution, the type system and layout, declarations and scopes, expression/statement typing, pointers and entry-point structure. `wgsl_interface` validates entry-point declarations, built-ins, interpolation, `@invariant` / `@blend_src`, workgroup size, resource bindings, inter-stage matching and device limits. `wgsl_const_eval` is a standalone evaluator for `const` / `override` expressions, array lengths and workgroup sizes. None of the three is a naga validator port: the audit is WGSL-spec based, and documented approximations remain (override values fall back to their defaults, a small const-evaluator subset, uniform-address-space array-stride rules not enforced, conservative return-path analysis, a documented builtin subset, no uniformity/behaviour analysis). The full list is in [Boundaries and what is not done](#boundaries-and-what-is-not-done) and [`docs/phase5-review.md`](docs/phase5-review.md).
- **The Naga-style IR is a hand-written subset, not the naga crate.** `naga_ir` is a data model modelled on naga 31's `ir` (handle newtypes, `Arena<T>`, per-entity module arenas, per-function expression arenas, naga-style expressions/statements/operators). `wgsl_lower` lowers a semantically checked WGSL module into it; `naga_validate` is a strict, ordered, panic-free validator (all handles bounds-checked; 132 `ValidationErrorKind` variants; `ModuleInfo` exposes resolved types, function info and entry-point interfaces). The data model and lowering use **flat expression arenas without `Emit`**, and `&&` / `||` do not short-circuit right-hand calls (documented); the validator has no uniformity, no dominance, no constant evaluation and no host-shareable layout re-derivation or address-space layout typing, and its rule set is deliberately narrower than naga in places (and wider in others: storage atomics require the `ATOMIC` bit, stage rules and override-aware workgroup sizes are checked). It is not a drop-in naga replacement and there is no naga-crate or backend round-trip. The complete list is in [`docs/phase6-review.md`](docs/phase6-review.md) and [Boundaries and what is not done](#boundaries-and-what-is-not-done).
- **The WGSL emitter reconstructs text; it is not a compiler backend.** `wgsl_emit` turns a **validated** `naga_ir::Module` back into WGSL (it validates with the default options first and returns `InvalidIr` otherwise): three-address reconstruction with generated `_emit_tN` temporaries, precedence-aware parenthesisation, value-faithful literal spellings (`-2147483648`, hex floats, bitcast temporaries), generated names that avoid user identifiers, and `EmitOptions { indent_width }`. Its `EmitErrorKind` diagnostics are explicit and it never panics on malformed IR. Documented limits: `switch` is emitted but cannot be re-parsed by this parser; fall-through is rejected; compare-exchange, memory decorations, sub-group/unknown barriers, 16-bit ints, abstract/non-finite literals, handle-space pointers, acceleration structures and ray queries are clear errors; two canonicalising cases (matrix constructors; a `let` captured before a loop) mean a first round trip can differ from the input, but the second emission is a fixed point. `wgsl_pipeline` is a thin stage-attributed wrapper whose errors keep the original stage error and span. Emitted WGSL is re-compiled by this crate only — there is no GPU execution or backend code generation.

## Verification and evidence

Here is the whole picture first — **three layers of evidence answer three different questions, and none can stand in for another**:

| # | What was actually run | Result | What it establishes |
|---|---|---|---|
| 1 | `cargo test --locked` (Rust 1.88 shadow suite) | **1895 passed / 0 failed / 4 ignored** | Rules, check order and error payloads agree with pinned upstream (differential tests + independent oracles) |
| 2 | Native arm64 Rattle **stage 1** compile + smoke | Compiles and links; smoke ELF 4,517,224 B (`9fa97084…`), exit 0 under qemu | The source parses, type-checks and lowers in the Rattle front end; a real run, **not a proof** |
| 3 | Official full Rattle **`--proved`** (x86-64 Linux, under qemu) | **1205 s**; proved ELF **2,323,616 B**, SHA-256 `6f588ad3…`, exit 0 under qemu | A Rust-dialect **memory-safety verdict** for the proof crate (35 modules + smoke main, 36 files) |

"qemu" here means `qemu-x86_64` inside an arm64 Alpine Linux VM. Each layer is examined in turn below.

### 1. Cargo shadow suite: 1,895 tests

`cargo test --locked` on Rust 1.88 gives **1895 passed, 0 failed, 4 ignored**, with no compiler warnings: 1,885 unit/integration tests across 42 targets plus 10 passing doc-tests (`wgsl_lexer` 3, `wgsl_parser` 1, `wgsl_semantics` 1, `wgsl_interface` 1, `wgsl_const_eval` 1, `naga_ir` 1, `wgsl_lower` 1, `wgsl_pipeline` 1). The four ignored cases are `ignore` doc-test examples in context documentation in `src/view.rs`, `src/pass.rs`, `src/pipeline_layout.rs` and `src/pipeline_limits.rs` — not failing tests.

| Category | Test targets (count) | Subtotal |
|---|---|---:|
| Oracle-free unit tests | `unit` (`src/tests.rs`, also compiled by Rattle) 14 | 14 |
| Differential against crates.io `wgpu-types` 31.0.1 | `format_oracle` 6, `extent_oracle` 7, `copy_oracle` 19, `limits_oracle` 15, `format_features_tests` 22 (exhaustive) | 69 |
| Rules / boundaries / golden vectors | `validation_tests` 80, `view_tests` 82, `vertex_tests` 67, `bind_group_tests` 102, `copy_command_tests` 53, `pipeline_tests` 82, `sampler_tests` 21, `copy_range_oracle` 26, `pass_tests` 166, `bind_group_resource_tests` 155, `pipeline_layout_tests` 49, `query_tests` 35, `command_tests` 73, `attachment_overlap_tests` 70, `pass_query_tests` 50, `pipeline_limits_tests` 11, `wgsl_lexer_tests` 80, `wgsl_parser_tests` 63, `wgsl_semantics_tests` 71, `wgsl_interface_tests` 57, `wgsl_const_eval_tests` 109, `naga_ir_tests` 41, `wgsl_lower_tests` 20, `naga_validate_tests` 70, `wgsl_emit_tests` 30, `wgsl_pipeline_tests` 14 | 1677 |
| Independent audit oracles | `validation_oracle` 21, `phase1_audit` 10, `phase1_batch2_audit` 9, `phase1_final_audit` 5, `phase2_audit` 6, `phase3_audit` 7, `phase4_audit` 10, `phase5_audit` 18, `phase6_audit` 26, `phase7_audit` 13 | 125 |
| Passing doc-tests | `wgsl_lexer` 3, `wgsl_parser` 1, `wgsl_semantics` 1, `wgsl_interface` 1, `wgsl_const_eval` 1, `naga_ir` 1, `wgsl_lower` 1, `wgsl_pipeline` 1 | 10 |
| **Total** | 42 test targets + 10 doc-tests | **1895** |

Three things give this suite its weight:

- **Differential testing against upstream.** `format_oracle` walks all 118 format values × 6 aspects; `extent_oracle` covers mip/physical sizes for 118 formats; `copy_oracle` compares every field of the linear copy layout with `wgpu-types` 31.0.1; `limits_oracle` covers all 61 fields and three sets of defaults; and `format_features_tests` runs 3,776 `guaranteed_format_features` comparisons (118 formats × 16 toggle masks × `TEXTURE_ATOMIC` on/off) plus 13,216 `sample_type` comparisons (118 × 7 aspects × 16 masks). The differential comparisons add up to millions of cases. Upstream serves only as an **oracle**; it is never part of the ported crate.
- **Rules and order.** Every error variant has an input that produces it; when several rules are violated at once, the test asserts the one upstream hits **first**. `copy_range_oracle` has no `wgpu-core` dependency and uses golden vectors derived rule by rule from the upstream implementation and the WebGPU spec. v0.4.0 adds token and number boundary vectors (`wgsl_lexer_tests`), grammar, precedence and error-span tests (`wgsl_parser_tests`), and the pass-query, pipeline-limit and mesh/task matrices. v0.5.0 adds the WGSL semantic, interface and constant-evaluator matrices (`wgsl_semantics_tests`, `wgsl_interface_tests`, `wgsl_const_eval_tests`). v0.6.0 adds the IR data-model, lowering and validator matrices (`naga_ir_tests`, `wgsl_lower_tests`, `naga_validate_tests`). v0.6.1 adds the emitter and round-trip pipeline matrices (`wgsl_emit_tests`, `wgsl_pipeline_tests`), including the F1/F2 regression tests.
- **Independent oracles.** `phase1_audit`, `phase1_batch2_audit` and `phase1_final_audit` were written by auditors who did not implement the code, and compare against a second implementation over random samples (25,000 texture-view descriptors, 25,000 vertex layouts, 30,000 bind-group entries, 20,000 random layouts, 20,000 dynamic-offset samples, 40,000 copy-range cases and 20,000 sampler descriptors). `phase2_audit` is 6 targeted probes covering the priority rules and success paths of the new modules; `phase3_audit` is 7 probes (6 fixed groups plus one naive-set model over 1,500 random identity lists); `phase4_audit` is 10 probes covering transcribed naga lexer test vectors and number boundaries, the render and compute pass-query state machine, pipeline limits, mesh/task commands and 3 parser probes (module/types, expression precedence, statements/errors/recursion); `phase5_audit` is 18 probes covering const-eval operators/conversions/built-ins, interface built-ins/locations/workgroup/interpolation/bindings/inter-stage, the semantics types/layout/scoping/declaration/expression/statement rules, must-use, cross-module consistency and the F1/F10 fixes (WGSL-spec based; no naga validator differential was possible); `phase6_audit` is 26 probes covering lowering → validation round-trips, hand-built valid and malformed IR, naga-31 enum-table comparison, rule precedence, malformed-handle robustness and the F1/F2 fixes (naga-31-source based; no naga-crate differential); `phase7_audit` is 13 probes covering a 15-shader round-trip corpus, 24 extra round-trip cases, chained comparison/shift precedence, `i32::MIN` stability, constant-value fidelity, emit error kinds, determinism/options, documented canonicalisation, gallery static wiring and version discipline. They **do not** call the port's own predicate functions, so they can catch a case where the implementation and its own tests are wrong together.

The auditor also noted that, except for the exhaustive `format_features` differential, these oracles are **representative samples**, not an exhaustive sweep of all `2^32` usage masks; boundaries and priority are pinned by golden vectors. The full list and the intent of each test are in [`tests/`](tests) and the ten audit reports.

### 2. Native arm64 macOS: stage 1 really compiled it

Upstream Rattle assumes an x86-64 Linux host (AVX2; bootstrapping needs 32 GiB of RAM and 4–6 hours). On an Apple M1 / arm64 macOS machine, this repository uses the prebuilt **stage 1** compiler from the `arm64-macos` fork `punnerud/rattle` and bundles the whole flow in [`scripts/rattle-arm64/`](scripts/rattle-arm64):

```sh
scripts/rattle-arm64/setup.sh      # sparse fork checkout + pinned stage 1 release, SHA-256 checks
scripts/rattle-arm64/build.sh      # native arm64 stage 1: src/, --tests bodies, smoke -> x86-64 Linux ELF
scripts/rattle-arm64/run-linux.sh  # run the smoke ELF under qemu-x86_64 in the arm64 Alpine Lima VM
scripts/rattle-arm64/prove.sh      # official full Rattle --proved (see the next section)
```

Actual results (`src/` tree hash `8fc3b92d…`, smoke source tree hash `3858904d…`):

- stage 1 **parsed, type-checked and lowered** `src/` (35 modules), the `--tests` bodies and the smoke main; `interface`, `object --baseline` and `link` all exited 0. This full rebuild took 143 s (the 4 `wgpu_rattle` steps 135 s + the 3 smoke steps 4 s; the 14 library steps were cached).
- The resulting **smoke ELF** is a 4,517,224-byte x86-64 Linux static-pie with SHA-256 `9fa97084…` and BuildID `66ea959caafeaad5`; it ran under `qemu-x86_64` 11.0.5 in an arm64 Alpine 3.24.4 Lima VM and **exited 0**. The extended smoke now runs the full v0.6.1 pipeline on a two-entry-point vertex+fragment module — `check_module` → `lower_module` → `validate_module` and then `wgsl_pipeline::compile_wgsl(interface_source)` (parse → check → lower → validate → emit → re-parse) — alongside the earlier calls (`wgsl_semantics::check_module` and `wgsl_const_eval::evaluate_module_constants` on `fn main() -> f32 { return 1.0; }`, `wgsl_interface::validate_shader_interface`, `wgsl_lexer::lex`, `wgsl_parser::parse_module`, `PassQueryState::new_compute` + `finish()`, `validate_render_pipeline_resource_limits(...)`, `validate_pipeline_layout`, `validate_query_set_descriptor` + `validate_query_resolve`, `validate_dispatch_workgroups` + `validate_set_vertex_buffer`, `validate_color_attachment_overlaps`).

**What this layer does not establish, stated plainly.** The stage 1 compiler has no verdict step (it is itself released unproved), and the `--tests` bodies are only compiled, not executed. Its output is an x86-64 Linux ELF: it cannot run natively on arm64, only through qemu. So "native arm64 stage 1 compiles it" establishes that **the Rattle front end accepts this source and lowers and links it**, plus one real smoke run; the **memory-safety verdict comes from full Rattle in the next section**. Full commands, checksums and target limits are in [`docs/local-rattle-arm64.md`](docs/local-rattle-arm64.md).

### 3. Official full Rattle --proved: a memory-safety verdict in 1205 seconds

Official full Rattle (`rattle-3237c1496`, matching upstream commit `3237c1496…`) is an x86-64 Linux program. `prove.sh` runs `rattle-run --proved --build-only --threads 2` through qemu in the same arm64 Alpine VM, against a **single-crate proof bundle**:

- 35 `src/*.rs` modules (**byte-identical** to v0.6.1's `src/`) plus a `main.rs` generated from [`tools/rattle-smoke/src/main.rs`](tools/rattle-smoke/src/main.rs) (673 lines / 21,724 B) — 23,760 B of `main.rs` — for **36 `.rs` files** in total, tree hash `9daf32db…`.
- The proof crate **does not include** `src/lib.rs`, `src/tests.rs` or the Cargo integration tests in `tests/`.

This round (2026-12-20) gave:

| Item | Value |
|---|---|
| `rattle-run --proved --build-only --threads 2` | **exit 0, 1205 s** (wall time 20m4.763s) |
| Proved ELF | **2,323,616 bytes**, x86-64 static-pie, BuildID `6e4afe9c1ed9863a` |
| Proved ELF SHA-256 | `6f588ad398011654ac296c935b5edc0855535f8494838ef643958f3960829b06` |
| qemu-x86_64 run | exit 0 (run separately by the lead's script and the independent auditor) |
| Proof artifacts | theorem 284,762,133 B (SHA-256 `41999a5a…`), naming the new emitter/pipeline modules; `proof/SHA256SUMS` 169/169 OK |
| Reachability | proved ELF contains **956 `proof_wgpu::` symbols** (855 in v0.6.0) — **partial**, see F8 below |

**What it proves.** Rattle returns a **memory-safety verdict** for this 36-file Rust-dialect bundle: under Rattle's checking model, the arithmetic, bounds and borrows in the bundle are safe. It is the strongest machine-checked result the project has, and it covers every path in the proof crate, not only the paths the tests exercise.

**Reachability (phase-7 F8).** The proved ELF has 956 `proof_wgpu::` symbols (up from 855; `wgsl_semantics` 179, `wgsl_lower` 145, `wgsl_const_eval` 128, `naga_validate` 99, `wgsl_emit` 85, `wgsl_parser` 72, `wgsl_interface` 46, `wgsl_lexer` 45, `naga_ir` 30, `wgsl_pipeline` 9, …). The smoke now runs `wgsl_pipeline::compile_wgsl` on the same two-entry-point vertex+fragment source after the manual parse → check → lower → validate chain — the full v0.6.1 pipeline success path — but only on one tiny module: no error/rejection path, no constants/overrides/globals, no helpers or calls, no structs/arrays/matrices, no statement except `Return`, no atomics/images/barriers, no flags or capability gating. Not on any path from the smoke roots — compiled and named in the theorem, but not executed by qemu — are the emitter's precedence, literal and canonicalisation paths and its error kinds, most of `wgsl_pipeline`'s stage-attribution paths, and the earlier theorem-only lists (the rest of `naga_ir`'s expression/statement variants, almost all of `wgsl_lower`'s coverage, the validator's rule matrix, phase-5 semantic paths, phase-4 validators, `write_timestamp`, mesh/task validators, …). This is a coverage caveat, not a code defect — every function name is in the theorem, the same shape as the earlier F9 caveats; extending the smoke and re-proving would remove the gap.

**What it does not prove.** It is not a functional-correctness proof, not a termination or panic-freedom proof, and not an AnTT `requires` / `ensures` contract proof — `specs/` and `proofs/` are empty, and the obligations are written in [`docs/verification-plan.md`](docs/verification-plan.md). The 1,895 Cargo tests and `src/tests.rs` are not in the proof crate; the smoke executes only **valid-input** paths, while invalid paths are covered by the theorem rather than executed by qemu; stage-1 compilation has no verdict of its own; and full Rattle is an x86-64 program running under qemu, not native arm64 code generation.

**The VM and the preflight.** v0.2.0's 292 s proof failed twice (a 1-second inline `wgpu_rattle::` path compile error; then an OOM kill in the theorem phase on a 2 GiB VM, exit 137 at 397 s). The VM was resized to 4 vCPU / 6 GiB for v0.3.0, 8 GiB for v0.4.0 and 12 GiB from v0.5.0 on, and `prove.sh` gained a memory preflight: it reads the guest's `MemTotal` and exits 2 below the configured threshold, printing resize commands such as `limactl edit … --memory 12 --cpus 4` (it never resizes the VM itself); `--preflight` runs only the VM/tool/memory checks. This v0.6.1 run took place on **4 CPUs / 12 GiB**; the first line of `proof-summary.txt` records `VM memory preflight: guest MemTotal 12231984 kB (~11.67 GiB) >= 11000000 kB; OK` (12 GiB passes; 8 GiB and below fail), and the run succeeded on the first try (`prove.sh --threads 2`, started 2026-12-20 14:58:51 CST / 06:58:51Z, 1205 s; host wall 20m4.763s).

All SHA-256 values, logs, historical archives and item-by-item limits are in [`docs/local-rattle-arm64.md`](docs/local-rattle-arm64.md); the independent audit's item-by-item check of this round is in section 9 of [`docs/phase7-review.md`](docs/phase7-review.md). The v0.6.0, v0.5.0, v0.4.0, v0.3.0, v0.2.0 and v0.1.0 proof archives (`phase-6/`, `phase-5/`, `phase-4/`, `phase-3/`, `next-batch/`, `final-batch/` and so on) are kept under `build/rattle-arm64/proof/`.

### 4. Independent audits: ten reports, B2-1, and the phase-5/6/7 fixes

The code cannot be its own witness. The repository keeps ten rule-by-rule reviews by **independent auditors** (people who did not implement the code and wrote only reports plus their own audit tests: `tests/validation_oracle.rs`, `tests/phase1_*_audit.rs`, `tests/phase2_audit.rs`, `tests/phase3_audit.rs`, `tests/phase4_audit.rs`, `tests/phase5_audit.rs`, `tests/phase6_audit.rs`, `tests/phase7_audit.rs`) — one for phase 0, one for each of the three phase-1 rounds (batch 1, batch 2, final), one for phase 2, one for phase 3, one for phase 4, one for phase 5, one for phase 6 and one for phase 7:

| Document | Reviewed | Conclusion |
|---|---|---|
| [`docs/conformance-review.md`](docs/conformance-review.md) | phase 0: extent, format, limits, flags, texture, buffer, binding, copy | rule-by-rule comparison with upstream; no functional defect; Rattle compatibility and coverage gaps recorded |
| [`docs/phase1-review.md`](docs/phase1-review.md) | phase 1: limits operations, copy range, sampler | no functional defect; independent oracle over 40,000 copy-range + 20,000 sampler samples, 0 mismatches; re-ran `--proved` and compared the ELF |
| [`docs/phase1-batch2-review.md`](docs/phase1-batch2-review.md) | batch 2: texture view, vertex layout, bind-group layout, dynamic offsets | **found one real defect, B2-1**; re-verified after the fix; independent oracle 0 mismatches |
| [`docs/phase1-final-review.md`](docs/phase1-final-review.md) | final batch: bind counts/arrays/accel/external, four copy commands, pipeline state, demo | no accept/reject or error-payload defect; rechecked the 619 tests and the 336 s / 295,592 B proof and demo (v0.1.0 snapshot); all remaining items Low/Info |
| [`docs/phase2-review.md`](docs/phase2-review.md) | phase 2 (next batch): render pass, bind-group resources, format features, Render Lab, Chinese README | no accept/reject or error-payload defect; 6 independent probe tests pass; the exhaustive `format_features` differential agrees with pinned upstream; rechecked the 292 s / 360,896 B proof; remaining items are documented gaps and toolchain notes |
| [`docs/phase3-review.md`](docs/phase3-review.md) | phase 3: pipeline layout, query, command state, attachment overlap, Render Lab / Chinese README state | no accept/reject, ordering or payload defect; 7 independent probes (including a naive-set model over 1,500 random identity lists) pass; F2 closed; rechecked the 400 s / 383,480 B proof; F9 records partial reachability |
| [`docs/phase4-review.md`](docs/phase4-review.md) | phase 4: WGSL lexer and parser, pass-query state machine, pipeline limits, mesh/task commands, READMEs | no accept/reject, ordering or payload defect; 10 independent probes (transcribed naga lexer vectors, number boundaries, the pass-query state machine, pipeline limits, mesh/task commands, 3 parser probes) pass; F3 closed; rechecked the 524 s / 635,912 B proof; F9 records partial reachability |
| [`docs/phase5-review.md`](docs/phase5-review.md) | phase 5: WGSL semantics (name resolution / type checker / layout), entry-point interface, constant evaluator, 0.x versioning and READMEs | **found two real defects, F1 and F10** (both fixed and re-audited); no other accept/reject, ordering or payload defect; 18 independent probes pass (WGSL-spec based; no naga validator differential); rechecked the 792 s / 1,332,712 B proof; F2 records partial reachability |
| [`docs/phase6-review.md`](docs/phase6-review.md) | phase 6: Naga-style IR data model, WGSL→IR lowering, IR validator, versioning and READMEs | **found two defects, F1 and F2** (F1 functional: shadowed `let` names / aliases → duplicate named expressions; F2 minor: `@invariant` loss in `EntryPointInfo`) — both fixed and re-audited; no other accept/reject, ordering or payload defect; 26 independent probes pass (naga-31 source based; no naga-crate differential); rechecked the 1150 s / 2,143,080 B proof; F9 records partial reachability |
| [`docs/phase7-review.md`](docs/phase7-review.md) | phase 7: WGSL emitter and round-trip pipeline, four-scene Render Lab gallery, version discipline, READMEs | **found two defects, F1 and F2** (F1 functional: chained comparison/shift operators lost required parentheses in module-scope expressions; F2 round-trip: module-scope `i32::MIN` drifted on re-emission) — both fixed and re-audited; no other accept/reject, ordering or payload defect; 13 independent probes pass (WGSL-spec/contract based; no naga or Tint differential); rechecked the 1205 s / 2,323,616 B proof; F8 records partial reachability |

**What phase 4 closed.** `pass_query.rs` closes phase-3 F3: `QueryUseError::{AlreadyStarted, AlreadyStopped, MissingEnd}` are now produced — the render used-query map, the two separate active slots, `AlreadyStarted` taking and clearing the old active query, the `MissingEnd` order (occlusion before pipeline statistics) and the compute-pass paths are modelled. `command.rs` gains the mesh/task draws (`validate_draw_mesh_tasks`, `validate_mesh_draw_multiview`, the indirect and count wrappers, `WorkgroupSizeCheck`), and `pipeline_limits.rs` adds the two vertex-pipeline resource-count checks. The audit found no functional defect. Documented deviations remain: hex `f16`, wider hex mantissas, `LexError` spans and Unicode 13 tables in the lexer; a syntax-only parser with `UnsupportedConstruct` for module directives and `switch`; `QuerySetRef` identity and the extra `TIMESTAMP_QUERY` check in `pass_query`; and `u32::MAX` clamps in `pipeline_limits`.

**What phase 5 found and fixed.** The phase-5 audit is WGSL-spec based (no naga validator source or crate was available), with 18 independent probes. It found **two real defects**, both reported immediately, fixed by the owners and re-audited before the report was finalized:

- **F1 — constant-evaluator operator typing.** `wgsl_const_eval` was out of date with current WGSL and contradicted `wgsl_semantics`: it rejected valid mixed scalar/vector `+ - * /` and floating-point `%`, accepted an `i32` shift amount and `bool ^`, and typed integer `dot` as an abstract float. The five behaviours now match WGSL and the semantic checker; value and boundary checks pin them.
- **F10 — `@must_use` was not enforced for built-ins and constructors.** `sin(1.0);` was accepted as a call statement. Built-in and constructor call statements now produce `MustUseResult`; `let x = sin(1.0);`, `_ = sin(1.0);` and `return sin(1.0);` remain accepted, and void/side-effecting built-ins still work as statements.

Alongside these, `wgsl_semantics` and `wgsl_interface` passed every probe without an accept/reject, ordering or payload defect; the remaining findings (F3–F9, including the resolved F7 tag note) are documented limitations, audit-scope notes or doc state, listed in [Boundaries and what is not done](#boundaries-and-what-is-not-done).

**What phase 6 found and fixed.** The phase-6 audit (WGSL-spec + naga-31 source based, 26 probes) found and reported two defects early; both were fixed and re-audited:

- **F1 — shadowed `let` names and `let` aliases lowered to duplicate named expressions.** The lowerer registered every local name in one flat per-function list, so valid WGSL such as `let x = 1; { let x = 2; let y = x; } let z = x;` — and even `let y = x` aliases — produced duplicate names/handles and the validator rejected the module with `DuplicateNamedExpression`. The fix gives later shadowing declarations unique names (`_2`, `_3`, …) and fresh identities for aliases; lowering tests grew 16 → 20 and the shadowing/alias round-trips pass.
- **F2 — `@invariant` was lost in `EntryPointInfo`.** `BuiltIn::Position { invariant }` was canonicalised in `input_builtins` / `output_builtins` (and for `has_*_builtin`), so a declared `@invariant` was not observable through the public `ModuleInfo`. The lists now preserve the declared `BuiltIn`; canonicalisation is used only for duplicate detection (validator tests 67 → 70).

The remaining findings are documented naga-fidelity notes: `AtomicResult { comparison: true }` requires both members to be the atomic's scalar where naga uses `exchanged: bool` (F3, only reachable with hand-built IR), `&&` / `||` do not short-circuit right-hand calls (F4, documented), and the lowering/IR/validator subsets (F5–F7). No other accept/reject, ordering or payload defect was found.

**What phase 7 found and fixed.** The phase-7 audit (WGSL-spec and contract based, 13 probes) found two defects in the new emitter; both were reported, fixed and re-audited:

- **F1 — chained relational/equality and shift operators lost required parentheses in module-scope expressions.** `const I: bool = (1 < 2) == true;`, `(1 << 2) << 3` and the same in `override` defaults and global initializers emitted bare chains such as `1i < 2i == true`, which this parser rejects (`shift and relational operators require parentheses when chained`), so valid WGSL failed to round-trip. The fix makes all six comparisons one non-associative class and shifts another, parenthesising both operands; emitter tests grew 25 → 30.
- **F2 — module-scope `-2147483648` (`i32::MIN`) drifted on the first re-emission** (`-((-2147483647i - 1i))` → `-(-2147483647i - 1i)`). Module-scope inline literals now emit the value-faithful abstract literal `-2147483648` (function-local temporaries keep the `bitcast<i32>(2147483648u)` path); constant-value fidelity on both sides is pinned by tests and probes.

The remaining findings are INFO notes: documented emitter/pipeline limits and canonicalisation coverage (F3–F4, F7: `switch` emitted but not re-parseable, fall-through/compare-exchange/memory decorations/sub-group barriers/16-bit ints/abstract/non-finite literals/handle-space pointers/acceleration structures rejected; two documented canonicalising cases), gallery scope (F5), version discipline (F6), and the reachability caveat (F8). No other accept/reject, ordering or payload defect was found.

**How F2 was closed (the overlap helper).** Phase-2 audit recorded F2: `validate_render_pass` had no texture identity and therefore accepted attachments that alias the same texture/mip/layer. v0.3.0 closes it with [`src/attachment_overlap.rs`](src/attachment_overlap.rs): the caller passes identity as `AttachmentIdentity` (`texture_id` replaces the tracker index). `validate_color_attachment_overlaps` reproduces upstream's color + resolve overlap set exactly (depth-stencil is not included); `validate_render_pass_attachment_overlaps` is a port extension that also includes depth-stencil (**stricter than upstream**; use the color helper for exact upstream behaviour). **`pass.rs` was not changed**: `validate_render_pass` itself still does not check overlap, and the caller must invoke the helper at the right point in the pass error order, with the same set of identities. The module's 1,500-trial random naive-set model and the targeted probes all pass.

**B2-1: whole-layout validation returned the wrong first error (fixed and re-verified).** Upstream's `create_bind_group_layout_impl` first pre-checks duplicate bindings in slice order through `EntryMap::from_entries`, then walks entries in ascending binding order. The old `validate_bind_group_layout` validated entries directly in slice order. Accept/reject were identical, but when two entries were invalid at once, the wrong error was returned. In the auditor's counterexample (binding 5 with invalid visibility, binding 2 with a multisampled float-filterable texture), upstream reports binding 2's `SampleTypeFloatFilterableBindingMultisampled`, while the old implementation reported binding 5's `InvalidVisibility`. The fix keeps the slice-order duplicate pre-check, then insertion-sorts indices by binding before validating each. Two old tests were updated to the ascending order, and the independent oracle checked 20,000 random layouts. B2-1 was the most valuable finding of that audit: it does not change accept/reject, but it changes the first error a caller sees — and error priority is part of upstream compatibility.

The remaining findings from the audit reports (gaps B2-2 onward, final-review F4–F10, phase-2 F2–F11, phase-3 F2–F9, phase-4 F1–F9, phase-5 F1–F10, phase-6 F1–F10, phase-7 F1–F9 and so on) are not hidden: they are listed as known gaps in [Boundaries and what is not done](#boundaries-and-what-is-not-done). **Real defects were found and fixed**: B2-1 (error priority) in batch 2; F1 (const-eval operator typing) and F10 (`@must_use` enforcement) in phase 5; F1 (shadowed `let` name collisions in lowering) and F2 (`@invariant` loss in `EntryPointInfo`) in phase 6; and F1 (emitter parentheses) and F2 (module-scope `i32::MIN` drift) in phase 7 — each reported by an independent auditor, fixed, tested and re-verified. Everything else was a documented gap, deviation or evidence/toolchain note (such as the 2 GiB VM OOM and the partial-reachability caveats); the phase-7 audit reports no open functional defect.

## Demo

Demo has two front ends: a **Rust CLI (authoritative)** and a **browser page** (teaching and showcase, plus a four-scene render gallery).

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

The page's `#render-lab` is the first section after the hero (eyebrow: `01 · Render Lab · live GPU raster`), and it is a **four-scene live GPU gallery** — a real browser-GPU raster, not a mockup or image. The Crystal scene is built in [`docs/scene.js`](docs/scene.js); the three extra scenes are registered by [`docs/scenes.js`](docs/scenes.js) through `window.RattleSceneDefs` and reuse the same tabs, controls, badges, quality presets and fallback ladder:

- **01 · Crystal** (default, `?scene=crystal`) — a 24-facet "RattleGPU crystal" (hexagonal crown, twisted waist and hexagonal base; mint, cyan and purple flat-shaded facets, a key and a fill light, specular and Fresnel rim), with a wireframe overlay, three tilted orbit rings, a starfield of 520 additive quads plus 2 halo quads, and a fading ground grid, slowly rotating in 3D.
- **02 · Wave grid** (`?scene=wave`) — an animated heightfield `y = f(x, z, t)` (four summed waves/ripples), lit as a deep-cyan→mint surface with a glowing surface lattice and an additive geometric wireframe overlay.
- **03 · Particle vortex** (`?scene=galaxy`) — a 3-arm spiral plus halo dust: 4,000–14,000 additive instanced sprites turning around a warm core; Quality selects the sprite count.
- **04 · Fractal plasma** (`?scene=plasma`) — a full-screen animated Julia set with orbit-trap filaments, banded palette and flowing veins; the orbit camera steers `c`, and Quality selects the iteration count (44–112).

- **Backend order**: every scene first tries **WebGPU** (WGSL vertex/fragment shaders; the crystal uses 4× MSAA + `depth24plus`, the wave a depth-tested surface plus an additive line-list pass, the vortex instanced additive quads, plasma one full-screen triangle); if unavailable, automatic fallback to **WebGL2** (GLSL ES 3.00 equivalent); if neither is available, a **Canvas 2D** painter fallback. The live badge shows the current backend (WebGPU / WebGL2 / Canvas 2D), FPS and the canvas drawing-buffer resolution.
- **Scene tabs and URL hooks**: four tabs (Crystal / Wave grid / Particle vortex / Fractal plasma) with `role="tablist"` / `role="tab"`, `aria-selected` and roving `tabindex`; arrow keys / `Home` / `End` switch scenes, old GPU resources are disposed and the backend ladder runs again. `?scene=wave|galaxy|plasma|crystal` opens a scene directly (it composes with `?renderer=...`).
- **Interaction**: `Pause motion` / `Resume motion`, a `Wireframe` toggle where meaningful (crystal and wave grid), a quality drop-down (Auto / High (2×) / Medium / Low, affecting resolution scale, grid size, sprite count, plasma iterations and star density), `Reset view`; drag on the canvas to orbit or steer, or use the arrow keys (`Shift` for bigger steps, `Home` or `0` to reset; `prefers-reduced-motion` starts paused).
- **Debug hooks**: `?renderer=webgpu|webgl2|2d` and `?scene=...`; `window.RattleRenderLab.state()` / `.probe()` expose live state and a canvas luminance sample; `.setScene('wave')` switches scene programmatically and `.scenes` lists the available scenes.
- **Zero external assets**: all scene logic and shaders are in [`docs/scene.js`](docs/scene.js) and [`docs/scenes.js`](docs/scenes.js) — geometry, lighting, matrices and the WGSL/GLSL shaders are generated inside those files; no library, model, texture, font or network request.
- **Measured**: the 24-combination matrix (4 scenes × WebGPU / WebGL2 / Canvas 2D × 1440×1100 and 390×844) is 24/24 ready with 0 console errors; the 1440 drawing buffer is 1158×622 and the 390 buffer 356×267; WebGPU/WebGL2 run at 58–60 fps, Canvas 2D at 60 fps, and WebGPU/WebGL2 frames match within measurement noise. The auditor independently ran headless Chrome for the Canvas 2D fallback across all four scenes (0 console messages); the WebGPU/WebGL2 paths and the luminance figures are owner evidence (see [`docs/demo.md`](docs/demo.md) §3 and §7).

> **Where it fits.** The browser GPU rasterizer draws the scenes' "real render output"; RattleGPU's Rust/Rattle validators guard the CPU-side descriptor boundary (formats, copy layouts, vertex strides, pipeline state). RattleGPU does not compile WGSL/GLSL for the browser or rasterize anything; the gallery itself is **not** something Rattle verifies or proves, and Render Lab is not in the `--proved` proof crate. It shows the division of labour between "the GPU actually drawing" and "the layer before the GPU being strictly validated".

### Run the web demo locally

```sh
python3 -m http.server -d docs 8000
# open http://localhost:8000/
```

There is no build step and nothing to install. The page loads only the local files [`docs/index.html`](docs/index.html), [`docs/demo.css`](docs/demo.css), [`docs/demo.js`](docs/demo.js), [`docs/scenes.js`](docs/scenes.js) and [`docs/scene.js`](docs/scene.js); opening [`docs/index.html`](docs/index.html) directly via `file://` also works, but URL-hash state and "copy permalink" are most reliable over `http://localhost`. Also note that **WebGPU requires a secure context** (`https://` or `http://localhost`); if a browser does not expose WebGPU under `file://`, the Render Lab automatically falls back to WebGL2 — which is still real GPU rendering. The page is pure static, with no external fonts, images, scripts or analytics; [`docs/screenshot.png`](docs/screenshot.png) is its current screenshot.

## Quick start

The only hard requirement is **Rust 1.88+ and Cargo** (for the shadow tests and the CLI). Rattle itself does not have to be installed.

```sh
git clone https://github.com/WmjXiaoJun/rattlegpu.git
cd rattlegpu

# 1) 1895 Cargo tests (1885 unit/integration + 10 doc-tests): differential / oracle / rules and order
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
scripts/rattle-arm64/prove.sh      # official full Rattle --proved (1205 s this round)
```

- `build.sh` alone needs no VM: an arm64 macOS host plus `git`, `curl` and `shasum`.
- `run-linux.sh` and `prove.sh` need Lima + an arm64 Alpine VM + `qemu-x86_64`; `prove.sh` first downloads and verifies the ~925 MB full Rattle distribution, then runs the whole `--proved` pipeline under qemu (1205 s this round). **Memory**: the proof needs a 12 GiB-class VM (this round: 4 CPUs / 12 GiB, guest MemTotal 12,231,984 kB); `prove.sh` has a preflight on the guest's `MemTotal` — the threshold is now **11,000,000 kB** (12 GiB passes; 8 GiB and below fail), below it the script exits 2 and prints the resize command (never resizes the VM itself); new-VM instructions use `--cpus=4 --memory=12`, and `--preflight` runs only the VM/tool/memory checks. For the history and F11 see [`docs/phase2-review.md`](docs/phase2-review.md).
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
├── src/                    35 validation modules (incl. WGSL lexer/parser/semantics, Naga-style IR/lowering/validator and emitter/pipeline) + lib.rs (crate root) + tests.rs (14 oracle-free unit tests)
├── tests/                  41 integration test files: Cargo differential / rule / independent-audit oracles (42 test targets total)
├── examples/demo.rs        16-scenario CLI demo
├── docs/                   static web demo (index.html / demo.css / demo.js / scene.js / scenes.js / screenshot.png)
│                           + specs, audits, verification evidence and roadmap documents
├── scripts/
│   ├── check-rattle.sh     x86-64 Linux upstream-Rattle preflight / test entry point
│   └── rattle-arm64/       reproducible arm64 macOS setup / build / run-linux / prove workflow
├── tools/rattle-smoke/     the smoke main compiled by Rattle (also the main of the proof crate)
├── ARCHITECTURE.md         architecture, module→upstream map, verification flow, design trade-offs
├── BUILD.bazel / MODULE.bazel / .bazelrc / .bazelversion   Rattle / Bazel integration
├── Cargo.toml / Cargo.lock Cargo shadow project (only dev-dependency: wgpu-types 31.0.1)
├── VERSION                  single source of truth for the current release (0.6.1)
├── .github/workflows/ci.yml
├── LICENSE.MIT / LICENSE.APACHE / LICENSE.RATTLE / NOTICE.md
└── build/rattle-arm64/     local Rattle artifacts and proof evidence (gitignored; generate it yourself)
```

| Path | Contents |
|---|---|
| [`src/`](src) | v0.6.1's 35 validation modules + `lib.rs` + `tests.rs`; `src/tests.rs` is the oracle-free unit tests that both Cargo and Rattle compile |
| [`tests/`](tests) | 41 integration test files (42 Cargo test targets together with the `src/tests.rs` unit tests): differential tests against `wgpu-types` 31.0.1, golden vectors, rule/order tests, and the auditors' independent oracles |
| [`examples/demo.rs`](examples/demo.rs) | 16-scenario terminal report (`--json` / `--quiet` / `--color` / `--help`) |
| [`docs/`](docs) | the GitHub Pages site and all documents (see the index below) |
| [`scripts/rattle-arm64/`](scripts/rattle-arm64) | reproducible native arm64 stage 1 compile, qemu run and full Rattle `--proved` scripts |
| [`scripts/check-rattle.sh`](scripts/check-rattle.sh) | preflight + test entry point for the upstream x86-64 Linux Bazel path |
| [`tools/rattle-smoke/`](tools/rattle-smoke) | the smoke executable compiled into the proof crate (valid calls into the validation entry points) |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | what this slice is, the module-to-upstream map, the verification flow and design deviations |
| [`BUILD.bazel`](BUILD.bazel), [`MODULE.bazel`](MODULE.bazel), [`.bazelrc`](.bazelrc), [`.bazelversion`](.bazelversion) | Rattle / Bazel build integration |
| [`Cargo.toml`](Cargo.toml), [`Cargo.lock`](Cargo.lock) | the Cargo shadow project; `wgpu-types` is only in `[dev-dependencies]` |
| [`VERSION`](VERSION), [`docs/versioning.md`](docs/versioning.md) | the release version (`0.6.1`) and the 0.x versioning policy / release checklist |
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
| [`docs/phase5-review.md`](docs/phase5-review.md) | phase-5 independent audit: WGSL semantics (name resolution, type checker, layout), entry-point interface, constant evaluator, 0.x versioning and READMEs |
| [`docs/phase6-review.md`](docs/phase6-review.md) | phase-6 independent audit: Naga-style IR data model, WGSL→IR lowering, IR validator, versioning and READMEs |
| [`docs/phase7-review.md`](docs/phase7-review.md) | phase-7 independent audit: WGSL emitter and round-trip pipeline, four-scene Render Lab gallery, version discipline, READMEs |
| [`docs/versioning.md`](docs/versioning.md) | the 0.x versioning rules, `VERSION` as the single source of truth, and the release checklist |
| [`docs/demo.md`](docs/demo.md) | the complete guide to the CLI, Render Lab and Validation Lab, with presets and boundaries |
| [`NOTICE.md`](NOTICE.md) | upstream provenance, licenses and the "unofficial" statement |

## Boundaries and what is not done

v0.6.1 pushes the slice further — the WGSL front end now closes the loop from source to emitted WGSL text — but it is still orders of magnitude away from a complete wgpu. This table is the honest boundary:

| Capability | v0.6.1 | Notes |
|---|---|---|
| Pure validation logic for the 35 modules, incl. the WGSL front end, Naga-style IR and emitter | ✅ | See [What is implemented](#what-is-implemented) |
| Cargo differential / oracle tests | ✅ 1895 passed | `cargo test --locked`: 1885 unit/integration + 10 doc-tests; plus 4 ignored doc-tests |
| Native arm64 Rattle stage 1 compile | ✅ | compile + smoke run pass; **not** a proof, and there is no verdict |
| Full Rattle `--proved` | ✅ memory-safety verdict | 1205 s / 2,323,616 B / `6f588ad3…`; for the 36-file proof crate only; qemu reachability is **partial** (phase-7 F8) |
| Naga-style IR: data model, WGSL→IR lowering, IR validator (new in v0.6.0) | ✅ subset | 3,409-line data model (41 tests), 7,503-line lowerer (20 tests), 9,083-line validator (70 tests); hand-written and naga-compatible in vocabulary, not the naga crate; no codegen |
| WGSL emitter and round-trip pipeline (new in v0.6.1) | ✅ | 4,972-line emitter (30 tests) and 406-line pipeline (14 tests); reconstructs WGSL from validated IR and re-parses/re-compiles it; no GPU execution; `switch` is emitted but not re-parseable |
| WGSL semantic layer (new in v0.5.0) | ✅ substantial subset | 11,407-line semantic checker (71 tests), 3,817-line entry-point interface (57 tests), 6,310-line constant evaluator (109 tests); no completeness claim, no codegen |
| WGSL lexer + syntax-only parser (new in v0.4.0) | ✅ | 4,102-line lexer (80 tests) and 2,973-line parser (63 tests); real vertex/fragment and compute shaders parse |
| mesh/task draws, pass-level query state, pipeline resource limits (new in v0.4.0) | ✅ | closes phase-3 F3; the pass-query state is pure (no tracker, encoder or HAL) |
| Render pass, bind-group resource entries, format feature tables (new in v0.2.0) | ✅ | the associated F2 overlap gap is closed in v0.3.0 by a helper (`pass.rs` unchanged) |
| pipeline-layout, query, command state, attachment overlap (new in v0.3.0) | ✅ | see below for the state-machine and tracker pieces still missing |
| AnTT functional contracts | ❌ | `specs/` and `proofs/` are empty; obligations are in `docs/verification-plan.md` |
| naga crate integration, uniformity/behaviour analysis and GPU/SPIR-V code generation | ❌ | the v0.6.1 IR/emitter is a hand-written Naga-style subset (flat arenas, no `Emit`, no uniformity/dominance), not the naga crate; the emitter produces WGSL text only — no SPIR-V/backend codegen, no GPU execution |
| Complete command encoding and resource state machine | ❌ | phase 3: pure checks exist, but not a full encoder / resource tracker / state machine |
| GPU backends / FFI / device / queue / swapchain | ❌ | phase 4; today's Rattle cannot reach Metal / DX12 / WebGPU anyway |
| Native arm64 code generation | ❌ | stage 1 emits x86-64 code only |
| Drop-in wgpu API | ❌ | independent types; not a compatibility layer |

### Explicitly not included

- **WGSL — a lexer, parser, semantic subset, Naga-style IR and round-trip emitter, not a full front end.** v0.6.1 has a lexer, a parser/AST, a semantic checker (name resolution, types and layout, expression/statement type checking, entry-point structure), an entry-point interface checker, a standalone constant evaluator, a Naga-style IR data model, a WGSL→IR lowerer, an IR validator, an IR→WGSL emitter and a round-trip compile pipeline. Still missing: the naga crate (this is a hand-written, Naga-style subset, not naga itself), naga-crate compatibility or IR round-trips, uniformity and behaviour analysis, code generation/backends (the emitter produces WGSL text only — no SPIR-V and no GPU execution), full WGSL completeness (the semantic checker is a documented subset — override values are approximated by their defaults, its mini const evaluator covers a subset, the uniform-address-space 16-byte array-stride rules are not enforced, return-path analysis is conservative, multi-letter swizzle assignment is unsupported, and the builtin set is a documented subset), pipeline-layout compatibility and pipeline multiview mask, `enable` directives and `switch` (parser-level `UnsupportedConstruct`, so `primitive_index` is treated as a core fragment input and extension scalar types are accepted ungated), and full attribute validation. The semantic layer is hand-written from the WGSL specification, not a port of naga's validator.
- **A complete command-encoding state machine.** v0.6.1 has: the four copy commands; render-pipeline fixed-function state (primitive / multisample / color / depth-stencil); render-pass descriptors and the attachment-overlap helper; bind-group resource entries; pipeline-layout descriptors; query sets / use / timestamps / resolve; the pass-level query state machine; mesh/task draws; the two render-pipeline resource-count limits; and command state for draw / draw_indexed / indirect draw / dispatch. Still missing: **command resource / pass state** and **indirect validation readback** (`is_ready`, missing pipeline/index/vertex buffer, bind groups / immediates, blend constant, error scope, encoder state; indirect argument contents, the `first_instance` feature and per-draw limits are not validated); **pipeline-layout validation takes a summary input** (entries are not re-validated; exclusive pipeline / derived layout / the HAL 8-layout limit are omitted), and the rest of pipeline creation is not covered; **query reset runs and the actual HAL calls** are omitted (`PassQueryState` is a pure state object, not an encoder; `finish` is non-consuming; pass timestamp writes are validated in the constructors); **compute passes** (upstream's `begin_compute_pass_inner` has no other descriptor validation besides timestamp writes); and resource tracking and initialization, submission order, device loss.
- **GPU backends and FFI.** No adapter enumeration, device creation, queue submission, resource allocation, shader compilation, swapchain or window system; no Vulkan / Metal / DX12 / GLES / browser WebGPU backend. Rattle currently targets x86-64 Linux only and has no verified FFI story.
- **AnTT functional-correctness proofs.** Only the Rust-dialect **memory-safety verdict** and Cargo tests exist; there are no `requires` / `ensures` contracts, and `specs/` and `proofs/` are empty. The Rattle verdict excludes `src/tests.rs` and the 1,895 tests, and does not imply functional correctness, termination or panic-freedom. The obligations to fill are listed in [`docs/verification-plan.md`](docs/verification-plan.md).
- **Adapter facts are inputs, not proved facts.** `Limits`, `Features`, `DownlevelFlags` and `TextureFormatFeatures` are supplied explicitly by the caller; the port does not query a GPU. If a caller supplies tables that do not match the real adapter, the verdict holds only for that table.
- **Known corners and adaptations (v0.3.0 and earlier).** `label` and device/logging are omitted; `view_formats` is a separate parameter; `Features` / `DownlevelFlags` use local bit positions; error payloads are adapted (not guaranteed to match upstream `Display` text verbatim); reachable upstream panics are totalized into errors. v0.3.0 adaptations: `attachment_overlap` uses `texture_id` instead of a tracker index, errors add `first_location`, and `validate_render_pass_attachment_overlaps` includes depth-stencil (stricter than upstream, F2); query uses `QueryFeatureToggles` for 4 feature gates, `end_query` uses u64, `bytes_used` saturates, and overflow is classified as `BufferOverrun` (F6); command uses `CommandStateCapabilities` for `MULTI_DRAW_INDIRECT_COUNT` / `BASE_VERTEX`, errors are flattened into `CommandStateError`, and `align_to` / `+1` saturate near `u64::MAX` (F6); pipeline_layout uses `immediates` / `strict_webgpu_compliance` booleans plus `PipelineLayoutFeature::Immediates` (F6). Upstream quirks kept in phase 3: `draw_indexed` does not check the vertex limit, the indirect count family's payload `count` is always 1, count-buffer offsets are not alignment-checked, pipeline-layout `merge` drops ray-tracing buckets, and unknown pipeline-statistics bits are counted (F7). Phase-2 leftovers: bytes-per-sample totalized (F4), multiview mask `Some(0)` / ≥32 layers totalized (F5), `strict_webgpu_compliance` / `selective_multiview` / `float32_filterable` are caller booleans (F6), `TextureViewResource` defaults (F7), the pass's format pre-checks and payload adaptations (F8). Earlier batches: the storage-texture format `required_features` gate is not modelled (the caller validates per entry), the pipeline's 7 capability gates are caller booleans, the smoke executes valid inputs only, and independent-audit random models are sampled (except the exhaustive `format_features`).
- **v0.4.0 corners and adaptations.** The WGSL lexer follows naga's grammar and number parser but deviates in documented places: hex `f16` literals are implemented where the naga pin returns `NotRepresentable`; hexadecimal mantissas wider than 128 bits are handled instead of wrapping; lexical errors are `LexError { kind, span }` rather than naga tokens; keywords and reserved words are classified at lex time; the XID tables are Unicode 13.0. The parser is syntax-only and has no error recovery; module directives and `switch` return `UnsupportedConstruct`; attributes are parsed generically; shift and relational operators are non-associative and must be parenthesised; recursion is bounded (`MAX_RECURSION_DEPTH = 128`). `pass_query` identifies query sets by `QuerySetRef { id, info }`, adds a port-only `OcclusionQueryNotSupportedInComputePass` error, re-checks `TIMESTAMP_QUERY` in in-pass `write_timestamp`, and validates pass timestamp writes in its constructors. `pipeline_limits` clamps a synthetic `given` at `u32::MAX` where upstream would panic and exposes the computed counts (`PipelineResourceCounts`). Mesh/task checks take `has_task_shader` as a caller boolean, totalize a `Some(0)` multiview mask to `None`, and map `EXPERIMENTAL_MESH_SHADER_MULTIVIEW` / `MeshPipelineMultiviewLimitsViolated`; `WorkgroupSizeCheck::Zero` is never produced by the helper. Upstream quirks kept in phase 4: the compute-pass `finish()` has no `MissingEnd` check (an active pipeline-statistics query survives it); `AlreadyStarted` takes and clears the old active query; a failed `begin_*` still marks its slot used in a render pass; `OutOfBounds` never touches the query map; pass timestamp writes require only `TIMESTAMP_QUERY` while in-pass `write_timestamp` requires `TIMESTAMP_QUERY_INSIDE_PASSES`; mesh/task draws use the mesh or task limit pair depending on `has_task_shader`; the compute dispatch limit is not consulted.
- **v0.5.0 semantic-layer corners and adaptations.** The semantic layer is a WGSL-spec checker, not a naga validator port (no naga validator source or crate was available for a differential; the phase-5 audit is WGSL-spec based with 18 probes). `wgsl_semantics` is multi-diagnostic (up to `MAX_ERRORS = 200`, span-sorted `SemanticError { kind, message, span }`), approximates overrides by their defaults, uses a small internal const evaluator for array lengths/workgroup sizes, does not enforce uniform-address-space 16-byte array-stride rules, uses conservative return-path analysis (`while`/`for` never count as always-returning), does not support multi-letter swizzle assignment or `pointer_composite_access`, and covers a documented attribute/builtin subset (`frexp`, `modf`, `atomicCompareExchangeWeak`, `atomicStoreMin/Max`, subgroup/quad, `bufferView`/`bufferArrayView` are `UnknownBuiltin`; texture-builtin overload checking is approximate). `wgsl_interface` does not inspect function bodies, uses an integer const-expression subset for `@location` / `@group` / `@binding` / `@workgroup_size`, treats `primitive_index` as a core fragment input (because `enable` is not parsed) and accepts extension scalar types ungated, rejects `clip_distances` / `linear_indexing` / `subgroups` built-ins, and omits per-entry-point resource usage, binding-type/pipeline-layout compatibility, workgroup-storage size, mesh/task limits and inter-stage `invariant` checks. `wgsl_const_eval` is scalar/vector-only, keeps abstract int/float as `i64`/`f64`, uses checked overflow and division-by-zero (stricter than WGSL's unbounded/wrapping const rules), simplifies shifts and supports a documented builtin subset (`Unsupported` otherwise). Two audit-found defects were fixed: F1 (const-eval operator typing: mixed scalar/vector arithmetic, float `%`, shift RHS, bool `^`, integer `dot`) and F10 (`@must_use` for built-ins and constructors).
- **v0.6.0 IR/lowering/validator corners and adaptations.** The IR layer is a hand-written Naga-style subset, not the naga crate and not a differential-tested naga replacement: the data model mirrors naga 31 enum tables for the implemented types (41 `StorageFormat`, 18 `BinaryOperator`, 79 `MathFunction`, 8 `AtomicFunction`, …; a WGSL-core `BuiltIn` subset of 20 of naga's 50) but omits `Emit`, `ValuePointer`, cooperative matrices, ray queries, mesh/task/ray stages and built-ins. Lowering uses flat expression arenas without `Emit`: side-effecting expressions are hoisted, and `&&` / `||` lower to `LogicalAnd` / `LogicalOr` **without short-circuiting right-hand calls**; local variables get explicit `Store`s; defaulted overrides fold to constants; only bare-override array lengths are supported; `switch` is not in the parser subset and `atomicCompareExchangeWeak` / `modf` / `frexp` are rejected before lowering; local types are re-resolved from the AST. The validator is a deliberate naga subset: no uniformity, no dominance, no constant evaluation beyond literal indices, no host-shareable layout re-derivation or address-space layout typing, no `special_types`, float atomics rejected, no image atomics/cooperative matrices/ray queries; it adds some port rules naga 31 does not have (storage atomics require the `ATOMIC` bit, stage rules are checked, override-aware workgroup sizes) and `AtomicResult { comparison: true }` requires both members to be the atomic scalar where naga uses `exchanged: bool` (F3; only reachable with hand-built IR). Two audit-found defects were fixed: F1 (shadowed `let` names / `let` aliases → duplicate named expressions; the lowerer now gives later declarations unique names and fresh alias identities) and F2 (`@invariant` was canonicalised away in `EntryPointInfo`; the declared `BuiltIn` is now preserved).
- **v0.6.1 emitter/pipeline corners and adaptations.** `wgsl_emit` is a reconstruction, not a compiler backend: it validates first (`InvalidIr`), rebuilds non-leaf expressions as `_emit_tN` temporaries, parenthesises by operator precedence (comparisons and shifts are non-associative — the F1 fix), spells literals value-faithfully (`-2147483648`, hex floats, bitcast temporaries), avoids user identifiers when generating names and offers `EmitOptions { indent_width }`; its `EmitErrorKind` diagnostics are explicit and it never panics on malformed IR. Limits: `switch` is emitted but cannot be re-parsed by this parser; fall-through is rejected; compare-exchange, memory decorations (`@coherent` / `@volatile`), sub-group/unknown barriers, 16-bit ints, abstract/non-finite literals, handle-space pointers, acceleration structures and ray queries are clear errors; arrayed sampling argument order is this front end's; two canonicalising cases (matrix constructors; a `let` captured before a loop) mean a first round trip can differ from the input, but the second emission is a fixed point. `wgsl_pipeline` is a thin stage-attributed wrapper: `parse → semantics → lower → validate → emit` (`compile_ir` starts from an IR module); errors keep the stage, the original error and its span. Round-trip success means the text re-parses/re-compiles with this crate, not that a GPU accepts it. Two audit-found defects were fixed: F1 (chained relational/equality and shift operators in module-scope expressions lost required parentheses) and F2 (module-scope `i32::MIN` drifted on re-emission; now the value-faithful abstract literal).
- **The Rattle Rust-dialect boundary.** Single crate, ordinary `.rs`, no external dependencies, no `unsafe`, no FFI, no threads, no proc macros; no package manager. `src/tests.rs` is compiled by Rattle, but it is not in the `--proved` proof crate.

**How F2 was closed, and its boundary.** Phase 2's F2 is closed in v0.3.0 by the helper in [`src/attachment_overlap.rs`](src/attachment_overlap.rs): the caller passes `AttachmentIdentity`, `validate_color_attachment_overlaps` reproduces upstream's color + resolve overlap set exactly, and `validate_render_pass_attachment_overlaps` additionally includes depth-stencil (stricter than upstream). **`pass.rs` is unchanged** — `validate_render_pass` itself still does not check overlap, and the caller must explicitly invoke the helper at a point consistent with the pass error order, with the same set of identities. See [Verification and evidence](#verification-and-evidence) and section 3 of [`docs/phase3-review.md`](docs/phase3-review.md).

**Phase-7 reachability (F8).** The proof crate is 36 files with 956 `proof_wgpu::` symbols (855 in v0.6.0), but the smoke executes only the happy path of the new emitter/pipeline: `wgsl_pipeline::compile_wgsl` on the same two-entry-point vertex+fragment module through `check_module` → `lower_module` → `validate_module` — one tiny module with no resources, no control flow, no pointers/atomics/textures. Theorem-only (compiled and named in the theorem, but not executed by qemu): the emitter's precedence, literal and canonicalisation paths and its error kinds, most of `wgsl_pipeline`'s stage-attribution paths, and the earlier theorem-only lists (the rest of `naga_ir`'s expression/statement variants, almost all of `wgsl_lower`'s WGSL coverage, the validator's rule matrix, phase-5 semantic paths, phase-4 validators, `write_timestamp`, mesh/task validators, etc.). This is not a code defect; it is a recorded caveat of the evidence (see [Verification and evidence](#verification-and-evidence)).

Further ahead lie the rest of phase 2 (uniformity and dominance analysis, a naga-crate-compatible IR/validator, SPIR-V/WGSL code generation and pipeline-layout compatibility), phase 3 (the wgpu-core resource state machine) and phase 4 (GPU backends); the full order and rationale are in [`docs/porting-roadmap.md`](docs/porting-roadmap.md).

## License and provenance

- **License**: **MIT OR Apache-2.0**, dual-licensed (your choice). Copies: [`LICENSE.MIT`](LICENSE.MIT), [`LICENSE.APACHE`](LICENSE.APACHE). Rattle's Apache-2.0 license copy is [`LICENSE.RATTLE`](LICENSE.RATTLE); this repository does not contain Rattle compiler code.
- **Provenance**: algorithms, constants, validation rules, types and some test vectors are adapted from [`gfx-rs/wgpu`](https://github.com/gfx-rs/wgpu) at pinned commit `cf742e1dc3c66830644fee5e7ce2b97712ecc64a` (trunk, 2026-12-18); Rattle build conventions follow [`anthropics/rattle`](https://github.com/anthropics/rattle) at commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`; `--proved` uses the official `rattle-3237c1496` distribution. Native arm64 stage 1 comes from the `arm64-macos` fork [`punnerud/rattle`](https://github.com/punnerud/rattle), with every release asset SHA-256 verified.
- **Disclaimer**: this is an **unofficial** research port, not affiliated with or endorsed by the wgpu maintainers or Anthropic. See [`NOTICE.md`](NOTICE.md) and the line-referenced source notes in [`docs/upstream-semantics.md`](docs/upstream-semantics.md).

---

**RattleGPU v0.6.1** · [Live demo](https://wmjxiaojun.github.io/rattlegpu/) · [GitHub](https://github.com/WmjXiaoJun/rattlegpu) · [简体中文](README.zh-CN.md) · [MIT OR Apache-2.0](LICENSE.MIT)

It is still far from a complete wgpu; but it stands on its own, and it says plainly what is still missing.
