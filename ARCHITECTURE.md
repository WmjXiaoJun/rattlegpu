# Architecture

## What kind of rewrite this is

`wgpu-rattle` is a **vertical slice** of wgpu, not a wrapper around wgpu. The
port reimplements the host-independent validation algorithms in source files
that follow Rattle's Rust dialect. It has no dependency on the Rust wgpu
crates. Upstream `wgpu-types` 31.0.1 is used only by Cargo integration tests
as a differential oracle.

The slice covers the path from a WebGPU descriptor/command to a validation
verdict:

```text
                 +-------------------------------------------+
                 | explicit context (not proved)             |
                 | Limits, Features, DownlevelFlags,         |
                 | TextureFormatFeatures                     |
                 +---------------------+---------------------+
                                       |
 Extent3d + TextureFormat + usage      v
         \                         validate_texture_descriptor
          +--> validate_texture_dimension_size
          |
 TextureFormat + TextureAspect + TexelCopyBufferLayout + Extent3d
          \+
           +--> get_buffer_texture_copy_info --> validate_linear_texture_data
                                              \-> validate_texture_copy_src/dst_format

 BufferDescriptor + limits/features/downlevel --> validate_buffer_descriptor

 buffer range + binding type + min size + limits --> validate_buffer_binding
```

Nothing in `src/` allocates a GPU resource, opens a device, loads a driver,
spawns a thread or calls foreign code. `#![forbid(unsafe_code)]` enforces the
no-`unsafe` part for Cargo; Rattle's Rust dialect additionally checks the
memory safety of safe code.

## Module map and upstream correspondence

| Module | Upstream source (pinned `cf742e1d`) | Role |
|---|---|---|
| `src/units.rs` | `wgpu-types/src/lib.rs` constants | scalar aliases, align/div-ceil helpers, `MAX_MIP_LEVELS` |
| `src/extent.rs` | `wgpu-types/src/origin_extent.rs`, `texture.rs` helpers | `TextureDimension`, `TextureViewDimension`, `Extent3d`, max mips, logical/physical extents |
| `src/limits.rs` | `wgpu-types/src/limits.rs` | 61-field `Limits` shape, defaults, and phase-1 clamp/compare/zero operations |
| `src/flags.rs` | `wgpu-types/src/texture.rs`, `buffer.rs`, `features.rs`, `wgpu-core/src` | manual bitflags: texture/buffer usages, format feature flags, feature and downlevel subsets |
| `src/format.rs` | `wgpu-types/src/texture/format.rs`, `texture.rs` | all 77 `TextureFormat` enum variants (76 non-ASTC + `Astc`), 118 values, metadata and aspect helpers |
| `src/texture.rs` | `wgpu-core/src/conv.rs` (`check_texture_dimension_size`), `device/resource.rs` (`validate_texture_descriptor_inner`) | texture descriptor validation |
| `src/buffer.rs` | `wgpu-core/src/device/resource.rs` (`create_buffer_inner` descriptor checks) | buffer descriptor validation and padded allocation size |
| `src/binding.rs` | `wgpu-core/src/device/resource.rs` (`create_buffer_binding`), `binding_model.rs` (`buffer_binding_type_alignment`) | uniform/storage buffer binding validation |
| `src/copy.rs` | `wgpu-types/src/transfers.rs`, `wgpu-core/src/command/transfer.rs` | linear texture data layout, direction-specific format guards, phase-1 `validate_texture_copy_range` |
| `src/origin.rs` | `wgpu-types/src/origin_extent.rs`, `wgpu-hal` copy base/selector | `Origin2d/3d`, copy extent/base/selector geometry, total `plane_size` |
| `src/sampler.rs` | `wgpu-core/src/device/resource.rs` (`create_sampler_inner`), `wgpu-types/src/texture.rs` | sampler descriptor validation, filter/anisotropy/LOD rules, effective anisotropy clamp |
| `src/view.rs` | `wgpu-core/src/resource.rs` (`create_view_inner`), `wgpu-types/src/texture.rs` | texture view descriptor defaults, aspect/format/layer/mip/renderability validation |
| `src/vertex.rs` | `naga-types/src/lib.rs` (`VertexFormat`), `wgpu-types/src/vertex.rs`, `wgpu-core/src/device/resource.rs` | 46 vertex formats, vertex attributes/buffer layouts, layout validation |
| `src/bind_group.rs` | `wgpu-core/src/device/resource.rs` (`create_bind_group_layout_impl`), `binding_model.rs` (`validate_dynamic_bindings`, `BindingTypeMaxCountValidator`), `wgpu-types/src/binding.rs` | full bind-group layout entry validation incl. counts/arrays/acceleration/external, ascending order, dynamic offsets |
| `src/copy_command.rs` | `wgpu-core/src/command/transfer.rs` | buffer↔buffer, buffer↔texture, texture↔texture copy-command validation, usage/alignment/depth-stencil/overlap |
| `src/pipeline.rs` | `wgpu-core/src/device/resource.rs` (`create_render_pipeline_or_error_inner`), `validation.rs` (`check_color_attachment_compatibility`) | primitive, multisample, color attachment and depth-stencil state validation |
| `src/pass.rs` | `wgpu-core/src/command/render.rs` (`begin_render_pass_inner`, `RenderPassInfo::start`) | render-pass attachment format/sample/extent/resolve/load-store/depth-stencil/multiview validation |
| `src/bind_group_resource.rs` | `wgpu-core/src/device/resource.rs` (`create_bind_group_inner`, binding helpers) | bind-group entries vs layout declarations, buffer/sampler/texture/array resources, dynamic binding data |
| `src/format_features.rs` | `wgpu-types/src/texture/format.rs` (`sample_type`, `guaranteed_format_features`) | format sample types and guaranteed feature tables with port-local toggles |
| `src/pipeline_layout.rs` | `wgpu-core/src/device/resource.rs` (`create_pipeline_layout_impl`) | pipeline-layout group/immediate checks and merged binding-count validation |
| `src/query.rs` | `wgpu-core/src/command/query.rs`, `command/mod.rs` (`validate_pass_timestamp_writes`), `device/resource.rs` (`create_query_set_inner`) | query set descriptors, query use/type, timestamp writes, query resolve |
| `src/command.rs` | `wgpu-core/src/command/render.rs`, `command/compute.rs` | vertex/index binding, draw, indirect draws, dispatch and indirect dispatch checks |
| `src/attachment_overlap.rs` | `wgpu-core/src/command/render.rs` (`check_attachment_overlap`) | color/resolve subresource-overlap validation from caller-supplied identities |
| `src/pass_query.rs` | `wgpu-core/src/command/render.rs`, `command/compute.rs`, `command/pass.rs` | per-pass query state: active occlusion/pipeline-statistics queries, used-query tracking, timestamps |
| `src/pipeline_limits.rs` | `wgpu-core/src/device/resource.rs` (`create_render_pipeline_or_error_inner` ~5274-5306) | bind-groups-plus-vertex-buffers and per-stage buffer/acceleration resource limits |
| `src/usage_scope.rs` | `wgpu-core/src/track/{mod,buffer,texture}.rs` (`BufferUses`, `TextureUses`, usage-scope `is_invalid`, `UsageScope`) | whole-resource usage compatibility: `BufferUses`/`TextureUses` flags, inclusive/exclusive invalid-combination rule, `UsageScope` add/merge/query and conflict errors |
| `src/wgsl_lexer.rs` | `naga/src/front/wgsl/parse/lexer.rs`, `number.rs` | full WGSL tokenizer, spans, keywords/reserved words, numeric literal parsing (f16/f32/f64/i32/u32/i64/u64) |
| `src/wgsl_parser.rs` | `naga/src/front/wgsl/parse/{ast,mod,conv}.rs` | recursive-descent WGSL parser + AST for the supported syntax subset |
| `src/wgsl_const_eval.rs` | WGSL constant-expression rules / naga const-eval | constant evaluation for const/override expressions, array lengths, workgroup sizes and value-returning pure builtins |
| `src/wgsl_semantics.rs` | naga semantic validation / WGSL spec | WGSL type model, type resolution, layout, name resolution and type checking for the supported subset |
| `src/wgsl_interface.rs` | WGSL §13 entry-point interface rules / naga validation | entry-point stage IO, builtins, locations, interpolation, inter-stage matching, workgroup sizes, resource bindings and limits |
| `src/naga_ir.rs` | `naga/src/ir/mod.rs`, `ir/block.rs` | Naga-style IR data model: handles/arenas, types, constants/overrides/globals, functions, expressions, statements, entry points, bindings |
| `src/wgsl_lower.rs` | WGSL AST + `SemanticProgram` → IR | lower WGSL types/layout, globals, functions, expressions and statements to the Naga-style IR |
| `src/naga_validate.rs` | `naga/src/valid/{mod,type,expression,function,interface}.rs` | validate IR types/layout, expression/statement typing, operand ordering, call graph, bindings and entry points |
| `src/wgsl_emit.rs` | IR → WGSL back-end (round-trip) | emit WGSL from the Naga-style IR: types/layout, globals, functions/entry points, expressions/statements with precedence and collision-free temporaries |
| `src/wgsl_pipeline.rs` | WGSL compiler pipeline orchestration | `compile_wgsl`/`compile_ir`/`roundtrip_wgsl`: parse → semantics → lower → validate → emit, with stage-aware errors |
| `src/tests.rs` | — | oracle-free tests compiled by both Cargo and Rattle |

`src/lib.rs` is the crate root. There is no dependency on an external crate in
the port itself; all relationships are between these modules.

## Design decisions and departures from upstream

The goal of the slice is to preserve *validation semantics and ordering* while
making the boundary explicit. The following differences are intentional and
are tested.

1. **No `label`, no device state, no logging.** Upstream descriptors carry a
   label and validation runs on `Device`. Labels never affect validity. The
   port's descriptors omit labels, and every adapter/device fact is passed in
   an explicit context. That makes a function deterministic and total over its
   declared inputs, and makes the unproved assumption visible.
2. **Capability inputs are explicit.** `TextureValidationContext` contains
   `limits`, `features`, `downlevel`, and `format_features`
   (`allowed_usages` + `TextureFormatFeatureFlags`). Upstream obtains the last
   from `describe_format_features` and the adapter; the actual feature table
   lookup is adapter code and is not part of this slice. A caller that models
   the WebGPU-guaranteed baseline supplies the corresponding table.
3. **`view_formats` is a separate slice argument.** Upstream's
   `TextureDescriptor` is generic over the view-format collection and borrows
   its data. Keeping the descriptor lifetime-free is simpler for Rattle and
   makes the lifetime of the view-format list explicit in the function call.
   The validation order is unchanged: view formats are checked after allowed
   usages and before the binding view dimension.
4. **Feature/bitflag encoding is local.** Manual bitflag wrappers replace the
   `bitflags`/`bitflags_array` procedural macros. `TextureUsages`,
   `BufferUsages`, `TextureFormatFeatureFlags` and `TextureChannel` keep the
   upstream bit values. `Features` and `DownlevelFlags` are semantic subsets
   with port-local bit positions (the named constants are the API; integer
   literals are not stable).
5. **Error payloads are adapted.** Resource identifiers, `Vec<u32>` sample
   lists, downlevel hint booleans and `MissingFeatures` wrappers do not carry
   over literally. Variant names and check order mirror upstream; payloads
   carry the port's own values. `CreateTextureError::MissingFeatures` stores
   the missing `Features` bits; `InvalidSampleCount` stores `(count, format)`;
   `CreateBufferError::{MissingFeatures, MissingDownlevelFlags}` carry bits.
   A consumer that needs the upstream `Display` text should format these
   itself rather than expecting byte-identical messages.
6. **Buffer-binding errors are folded.** Upstream separates range errors in
   `BindingError` from `CreateBindGroupError`; here they are variants of
   `CreateBindGroupError`. `binding_index` is a plain parameter used only to
   fill `BufferRangeTooLarge`.
7. **Totalization of reachable panics.** Upstream's
   `get_buffer_texture_copy_info` calls `block_copy_size(Some(aspect)).unwrap()`,
   which panics for non-copyable format/aspect pairs (the caller is expected to
   reject them first), and `block_dimensions()` could divide by zero if a
   format implementation were broken. The port returns
   `UnsupportedFormatAspect` / `InvalidFormatAspect` and
   `InvalidBlockDimensions` instead. For inputs in upstream's documented
   precondition the results are identical. `subsampling_factors` similarly
   returns `(1,1)` for an invalid plane on a multi-planar format rather than
   panicking; valid-plane results are identical.
8. **The Rust-dialect source is panic-free on invalid descriptors.** Every
   rejection path returns `Err`; checked arithmetic in copy layout returns the
   upstream overflow category. The arithmetic-heavy metadata/extent helpers
   (`align_to`, `padded_buffer_size`, `physical_size`,
   `theoretical_memory_footprint`) use saturating operations so extreme
   out-of-domain arguments cannot overflow-panic either; within the validation
   limits the results are identical to upstream. See
   `docs/rattle-port-guide.md` for the complete caveat list.

## What is intentionally not here

* No adapter enumeration, device creation, queue submission, resource
  allocation, shader module compilation or GPU backend.
* No `naga` (WGSL/SPIR-V/HLSL/MSL/GLSL), no command encoder or render/compute
  pass validation, no pipeline layout compatibility, no texture-view creation.
* No `wgpu` host API compatibility layer. The port's types are separate.
* No AnTT functional contracts or proofs yet. Rattle's Rust dialect gives the
  memory-safety verdict; the proof obligations for the validation functions
  are in `docs/verification-plan.md`.

## Validation flow in detail

### Texture descriptor

`validate_texture_descriptor` checks, in order:

1. usage is non-empty and has no unknown bits;
2. extents and sample count against per-dimension limits;
3. depth/stencil only 2D; transient attachment only 2D;
4. compressed formats and render attachments only 2D/3D;
5. compressed block multiples; 3D compressed requires BC/ASTC sliced-3D
   feature (ETC2 cannot be 3D);
6. `1 <= mip_level_count <= min(size.max_mips(dim), 16)`;
7. `size_multiple_requirement` for width/height, shifted for multi-planar
   formats by `mip_level_count - 1`;
8. transient usage exactly `TRANSIENT_ATTACHMENT | RENDER_ATTACHMENT`, one
   mip, one layer, empty view format list;
9. format required features and each plane's required features;
10. multisample rules (single mip, layer rule, no storage, render attachment,
    at least one MSAA flag, sample count supported);
11. requested usage subset of adapter-allowed usages;
12. view formats: required features, same sRGB class, `VIEW_FORMATS`
    downlevel flag for any non-self view format;
13. if arbitrary binding view dimensions are unavailable, D2/Cube/CubeArray
    layer-count rules.

The function never calls into a device; all context is supplied.

### Copy layout

`TexelCopyBufferLayout::get_buffer_texture_copy_info` computes the block
counts, dense row/image sizes, strides and total bytes with `u64` checked
arithmetic. It is the exact arithmetic core of WebGPU's "validating linear
texture data" algorithm.

`validate_linear_texture_data` adds the checks that depend on whether `bpr` /
`rpi` were explicitly supplied and on buffer bounds, preserving upstream
order:

1. layout computation (including overflow and minimum stride errors);
2. copy width/height must be whole blocks;
3. `bytes_per_row` required for multi-row; `rows_per_image` for multi-image;
4. offset within buffer; `bytes_in_copy` fits in `buffer_size - offset`;
5. returns `(bytes_in_copy, image_stride_bytes, is_contiguous)`.

`validate_texture_copy_src_format` and `..._dst_format` implement the
direction-specific depth/stencil restrictions.

### Buffer descriptor and buffer binding

`validate_buffer_descriptor` checks the descriptor portion of upstream
`create_buffer_inner`: max size, acceleration-structure feature, unrestricted
index-buffer downlevel flag, usage validity, mapping usage combinations and
mapped-at-creation alignment. `padded_buffer_size` ports the allocation-size
calculation from the same function.

`validate_buffer_binding` ports `create_buffer_binding`'s checks: required
usage, offset alignment, zero size, range resolution (including the distinct
offset-equals-size and offset-too-large errors), storage size alignment,
per-kind maximum and `min_binding_size`. It returns the resolved effective
binding size.

### Phase-1 additions

* **Limits operations** (`src/limits.rs`): `downlevel_defaults`,
  `downlevel_webgl2_defaults`, `unlimited`, the `using_*` helpers,
  `check_limits`, `check_limits_with_fail_fn`, `or_better_values_from`,
  `or_worse_values_from`, and `zero_native_only`, with the 61-field order
  metadata written explicitly instead of via macros.
* **Copy range** (`src/copy.rs`, `src/origin.rs`): `validate_texture_copy_range`
  ports the per-axis bounds/exactness checks, origin/size block alignment,
  multi-planar plane-subsampling coordinates, mip/layer selection and
  D1/D2/D3 layer mapping. `plane_size` is totalized to `None` for invalid
  plane/mip instead of panicking.
* **Sampler** (`src/sampler.rs`): `validate_sampler_descriptor` ports the
  clamp-to-border/zero feature gates, LOD, anisotropy and filter-mode rules in
  upstream order, plus `effective_anisotropy_clamp`. `CompareFunction` is
  ported for the descriptor's `compare` field; the comparison-sampler downlevel
  check remains an upstream TODO and is not invented here.
* **Texture view** (`src/view.rs`, batch 2): `TextureViewDescriptor`,
  `ImageSubresourceRange`, `TextureComponentSwizzle`/`ComponentSwizzle`,
  `FormatAspects`; `validate_texture_view` ports upstream defaults resolution,
  usage subset/transient rules, format feature gates, aspect and
  reinterpretation rules, multisample/dimension/layer/cube/mip/array checks,
  and render-extent validation.
* **Vertex layout** (`src/vertex.rs`, batch 2): all 46 `VertexFormat` variants
  with `size()`, vertex step/attribute/buffer-layout types, and
  `validate_vertex_buffers` / `validate_vertex_steps` preserving upstream's
  stride, alignment, offset, feature, duplicate-location and count checks.
* **Bind group and dynamic offsets** (`src/bind_group.rs`, batch 2):
  `ShaderStages`, common `BindingType` variants, bind-group layout entry
  validation, duplicate pre-pass plus ascending-binding per-entry order, and
  `validate_dynamic_bindings` (count/alignment/bounds).
* **Bind-group completion** (`src/bind_group.rs`, final batch):
  acceleration-structure and external-texture binding types, per-entry rules,
  `BindingTypeMaxCountValidator`, per-stage counters, binding-array
  constraints and whole-layout count validation.
* **Copy commands** (`src/copy_command.rs`, final batch): all four
  buffer/texture copy command validators, usage checks, alignments, buffer
  bounds, texture-copy compatibility, depth/stencil restrictions and
  same-texture overlap.
* **Pipeline state** (`src/pipeline.rs`, final batch): primitive topology/
  strip/feature gates, multisample count, color attachment count/compatibility/
  blending/bytes-per-sample, depth-stencil state checks.
* **Render pass** (`src/pass.rs`, next batch): attachment formats and
  required features, sample counts/extents, resolve targets, load/store ops,
  depth-stencil and multiview validation.
* **Bind-group resources** (`src/bind_group_resource.rs`, next batch):
  bind-group entries vs layout declarations, buffer/sampler/texture/array
  compatibility, dynamic binding info and late-sized bindings.
* **Format features** (`src/format_features.rs`, next batch): `sample_type`
  and `guaranteed_format_features` for all 118 format values.
* **Phase-3 batch**: pipeline-layout validation (`src/pipeline_layout.rs`),
  query sets/timestamps/resolves (`src/query.rs`), command-state checks for
  vertex/index buffers, draws, indirect draws and dispatches (`src/command.rs`),
  and the attachment-overlap helper (`src/attachment_overlap.rs`).
* **Phase-3 completion**: mesh/task draw validation (in `src/command.rs`),
  the per-pass query/timestamp state machine (`src/pass_query.rs`), and
  pipeline resource-limit checks (`src/pipeline_limits.rs`).
* **Phase-2 start**: a full WGSL lexer with numeric literal parsing
  (`src/wgsl_lexer.rs`) and a syntax-only recursive-descent WGSL parser with
  spans and AST (`src/wgsl_parser.rs`) for real vertex/fragment/compute
  shaders.
* **WGSL semantic validation (v0.5)**: a type system, layout calculation,
  name resolution and type checker (`src/wgsl_semantics.rs`), a constant
  evaluator for const/override expressions, array sizes and workgroup sizes
  (`src/wgsl_const_eval.rs`), and entry-point interface / builtin / binding /
  inter-stage validation (`src/wgsl_interface.rs`).
* **Naga-style IR, lowering and validation (v0.6)**: an IR data model
  (`src/naga_ir.rs`), a WGSL AST/semantic-program → IR lowering
  (`src/wgsl_lower.rs`), and an IR validator covering types/layout,
  expression/statement typing, operand ordering, call graph and entry points
  (`src/naga_validate.rs`). naga IR is a hand-written compatible model, not
  the naga crate; WGSL type checking remains a subset and GPU backends are
  still future work.
* **WGSL round-trip (v0.6.1)**: an IR→WGSL emitter (`src/wgsl_emit.rs`) and
  an end-to-end compiler pipeline (`src/wgsl_pipeline.rs`:
  parse → semantics → lower → validate → emit), with textual/structural
  round-trip tests. The live Render Lab now has four selectable scenes
  (crystal, wave grid, particle galaxy, fractal plasma) via `docs/scenes.js`.
* **Front-end demos (v0.7.1)**: a standalone WebAssembly-powered WGSL Compiler
  Lab (`docs/wgsl-lab.html`, `docs/rattle_core.wasm`, `tools/rattle-wasm`)
  that runs the real Rust pipeline in the browser and shows tokens, AST,
  semantics, IR, validation and emitted WGSL; plus three additional
  interactive validation labs in `docs/labs.js` (texture view, vertex layout,
  render pipeline) alongside the existing Validation Lab and four-scene
  Render Lab. Core `src/` and the Rattle proof are unchanged from v0.7.0.
* **WGSL module directives (v0.8.0)**: `enable` / `requires` / `diagnostic`
  directives are parsed, validated and carried through the Naga-style IR and
  WGSL emitter; extension-only built-ins (`primitive_index`, `clip_distances`,
  `linear_indexing`, `subgroups`) require their enabling directive in both
  semantics and interface validation. Scalar `f16`/`f64`/`i64` extension
  gating remains intentionally unenforced in this subset.
* **Usage-scope compatibility (v0.9.0)**: `src/usage_scope.rs` adds the first
  slice of wgpu-core's resource tracking: `BufferUses` / `TextureUses` flags,
  the upstream `any(exclusive) ⇒ exactly one bit` validity rule (including the
  depth/stencil override), and a whole-resource `UsageScope` with
  add/merge/query and conflict errors. Subresource selectors, HAL transitions
  and the state tracker remain future work.
* **Demo** (`examples/demo.rs`, `docs/index.html`, `docs/scene.js`): a
  16-scenario Rust CLI, an offline browser Validation Lab, and a live
  WebGPU→WebGL2→Canvas2D Render Lab drawing a 3D crystal.

`docs/phase1-review.md`, `docs/phase1-batch2-review.md`,
`docs/phase1-final-review.md`, `docs/phase2-review.md`,
`docs/phase3-review.md`, and `docs/phase4-review.md` record the independent
audits and remaining scope gaps (WGSL type checking/naga IR, full
encoder/resource-state tracking, GPU backends, etc.).

## Build systems

* **Rattle / Bazel** is the intended verification build. `BUILD.bazel` defines
  the `wgpu_rattle` library and `wgpu_rattle_test` test target. The sibling
  Rattle checkout supplies the compiler and standard library; see
  `docs/rattle-port-guide.md`.
* **Native arm64 macOS** (`scripts/rattle-arm64/`): the `punnerud/rattle`
  `arm64-macos` stage-1 compiler runs natively on this Mac, compiles `src/` and
  its test bodies, and links a smoke ELF. The full upstream Rattle distribution
  (`rattle-3237c1496`, x86-64 Linux) is run under `qemu-x86_64` in an Alpine
  arm64 VM for the actual `rattle-run --proved` verdict. See
  `docs/local-rattle-arm64.md` for provenance, checksums, evidence and limits.
* **Cargo** is a convenience for differential tests on any host. It shares the
  exact `src/*.rs` files and adds `wgpu-types` only under `[dev-dependencies]`.
  Cargo does not prove memory safety and does not run Rattle.

The two builds differ in one test-related detail: `tests/*.rs` are Cargo-only
oracles; `src/tests.rs` is the oracle-free subset Rattle can compile and run.
The Rattle `--proved` verdict was obtained for a generated single-crate bundle
containing all `src/*.rs` modules and the smoke main, **not** for
`src/tests.rs` or the Cargo integration tests.
