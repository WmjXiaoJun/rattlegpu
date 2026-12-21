# Porting roadmap: from a validation slice to wgpu in Rattle

## Executive summary

A wholesale rewrite of wgpu in Rattle is not currently possible, for reasons
that are structural rather than a matter of effort:

* **Rattle only targets x86-64 Linux.** Every wgpu backend except a Linux
  Vulkan/GLES path would need new targets. macOS/Metal, Windows/DX12 and the
  WebGPU backend are out of scope for the current compiler.
* **Rattle has no verified FFI story.** wgpu is a thin safety layer over Vulkan,
  Metal, DX12, GLES and browser WebGPU; nearly all of that work crosses a
  foreign boundary. Rattle can treat foreign calls as axioms or a conditional
  verdict, but it cannot prove the resulting executable. The Linux Vulkan
  backend, loader, drivers, window-system integration and presentation path
  would all remain trusted or unverified.
* **The toolchain lacks a package manager and procedural macros.** wgpu has a
  workspace of dozens of crates and relies heavily on `bitflags`, `serde`,
  `bytemuck`, `macro_rules_attribute`, derive macros and build scripts. The
  Rust dialect erases many `cfg`s but cannot import the Rust ecosystem. Types
  and derives have to be written out or generated; the dependency graph has to
  be expressed in Bazel.
* **Rattle's standard library is incomplete.** It has `Vec`, `String`, threads,
  async, atomics and mutexes, but lacks many methods and crates that wgpu's
  front end, validation bookkeeping and async device/queue implementation use.
* **The wgpu codebase is large.** The pinned trunk tree has about 900 Rust files
  and 15 MB of Rust source (roughly 380k lines) in the runtime crates alone:
  naga ~5.1 MB, wgpu-hal ~2.4 MB, wgpu-core ~1.9 MB, wgpu ~1.8 MB,
  wgpu-types ~0.7 MB. A credible port is a staged program, not a single change.

This repository therefore starts with the part where Rattle's guarantees are
most useful and the port is actually feasible without a GPU: **the pure,
host-independent WebGPU validation layer**. That layer decides whether resource
descriptors and copies are valid before any untrusted pointer or driver handle
is involved. It is also the layer where wgpu has historically had the most
security-relevant edge cases, and it maps directly to WebGPU's normative
algorithms.

## What this repository delivers (phase 0)

| Upstream area | Ported here |
|---|---|
| `wgpu-types`: `Extent3d` geometry, mip extents, physical extents | `src/extent.rs` |
| `wgpu-types`: all `TextureFormat` variants and block/aspect metadata | `src/format.rs` |
| `wgpu-types`: full 61-field `Limits` shape and WebGPU defaults | `src/limits.rs` |
| `wgpu-types`: usage/feature bitsets relevant to validation | `src/flags.rs` |
| `wgpu-core`: `check_texture_dimension_size`, `validate_texture_descriptor_inner` | `src/texture.rs` |
| `wgpu-core`: buffer creation checks from `create_buffer_inner` | `src/buffer.rs` |
| `wgpu-core`: uniform/storage buffer binding checks from `create_buffer_binding` | `src/binding.rs` |
| `wgpu-types`: `get_buffer_texture_copy_info` | `src/copy.rs` |
| `wgpu-core`: `validate_linear_texture_data`, copy source/destination format guards | `src/copy.rs` |

This is a vertical slice: types, metadata, validation, errors and tests for a
single subsystem, rather than a superficial stub of every wgpu module. It is
not a drop-in replacement for wgpu yet. The host-facing wrappers (converting
`wgpu`'s Rust types into these port types and back) remain future work.

The Rust-dialect build is intended for Rattle. The Cargo project is a shadow
harness for differential testing against crates.io `wgpu-types` 31.0.1 on any
host; Rattle does not use Cargo and never depends on upstream wgpu.

## Phased plan

### Phase 0 — validation core (this repository)

Status: implemented in Rust-dialect Rattle source, compiled natively on arm64
macOS and checked by the full Rattle `--proved` pipeline (Rust-dialect memory
safety verdict for the modules + smoke main). The Cargo differential/oracle
suite has 2031 passing tests (plus 4 ignored doc-tests); the latest phase-8 proof
run is recorded in docs/local-rattle-arm64.md. Functional contracts in
AnTT are designed but not yet checked; see `docs/verification-plan.md`,
`docs/local-rattle-arm64.md`, and `docs/phase1-batch2-review.md`.

Exit criteria:

1. Every upstream validation rule in the selected surface has a matching error
   case and a test that pins its ordering.
2. Texture-format metadata and copy-layout arithmetic agree with
   `wgpu-types` 31.0.1 for exhaustive/deterministic inputs.
3. Source is free of `unsafe`, foreign calls, procedural macros and
   host-only APIs; Rattle's Rust dialect can accept it unchanged.
4. The docs state exactly what is and is not verified.

### Phase 1 — complete the pure `wgpu-types` model

Status: in progress. Batch 1 added `Limits` comparison/clamping/default
operations, `validate_texture_copy_range` (with `src/origin.rs` helpers), and
`validate_sampler_descriptor`. Batch 2 added texture-view validation
(`src/view.rs`), 46 vertex formats and vertex-buffer layout validation
(`src/vertex.rs`), bind-group layout entry validation and dynamic-offset
validation (`src/bind_group.rs`). The final batch adds bind-group counts,
binding arrays and acceleration/external bindings, full copy-command
orchestration (`src/copy_command.rs`), and render-pipeline state validation
(`src/pipeline.rs`), plus a CLI/browser demo. The next batch adds render-pass
attachment validation (`src/pass.rs`), bind-group resource-entry validation
(`src/bind_group_resource.rs`), and the format sample-type/feature tables
(`src/format_features.rs`), alongside a real GPU-rendered demo scene. The phase-3 batch adds
pipeline-layout validation (`src/pipeline_layout.rs`), query sets/timestamp
writes/query resolve (`src/query.rs`), command-state checks for vertex/index
buffers, draws, indirect draws and dispatches (`src/command.rs`), and an
attachment-overlap helper (`src/attachment_overlap.rs`). See
`docs/phase1-review.md`, `docs/phase1-batch2-review.md`,
`docs/phase1-final-review.md`, `docs/phase2-review.md`,
`docs/phase3-review.md`, and `docs/demo.md`. The phase-4 batch begins
phase 2 with a full WGSL lexer (`src/wgsl_lexer.rs`) and a syntax-only
recursive-descent parser/AST (`src/wgsl_parser.rs`), and finishes the
phase-3 loose ends: mesh/task draws, pass-level query/timestamp state
(`src/pass_query.rs`), and pipeline resource limits
(`src/pipeline_limits.rs`). See `docs/phase4-review.md`. The next batch
(v0.5) adds WGSL semantic validation: a type system/layout + name resolution
+ type checker (`src/wgsl_semantics.rs`), constant evaluation
(`src/wgsl_const_eval.rs`), and entry-point interface/binding/inter-stage
validation (`src/wgsl_interface.rs`); see `docs/phase5-review.md`. The next
batch (v0.6) adds a Naga-style IR data model (`src/naga_ir.rs`), WGSL
AST/semantic → IR lowering (`src/wgsl_lower.rs`), and an IR validator
(`src/naga_validate.rs`); see `docs/phase6-review.md`. The v0.6.1 batch adds
IR→WGSL emission (`src/wgsl_emit.rs`) and a round-trip compiler pipeline
(`src/wgsl_pipeline.rs`), plus extra live Render Lab scenes; see
`docs/phase7-review.md`. The v0.7.0 batch adds WGSL `switch`/`case`/`default`
end-to-end (parser, semantics, lowering, emit round-trip); see
`docs/phase8-review.md`. The v0.7.1 patch is a front-end demo release (WASM
WGSL Compiler Lab + three new validation labs); core validation/IR is
unchanged. The v0.8.0 batch adds WGSL module directives (`enable`, `requires`,
`diagnostic`) and extension-gated builtins end-to-end; see
`docs/phase10-review.md`. The v0.9.0 batch starts wgpu-core resource tracking
with a usage-scope compatibility layer (`src/usage_scope.rs`); see
`docs/phase11-review.md`. Still to port below.

Port the rest of the host-independent types, keeping the same error enums and
ordering:

* render, vertex, sampler, surface and instance descriptors;
* `Features`, `DownlevelFlags`, `DownlevelCapabilities` and the adapter format
  feature tables (the current slice accepts `TextureFormatFeatures` from the
  context, which is the correct boundary for them);
* `Limits` clamping/comparison laws (`check_limits`, `or_better_values_from`,
  `or_worse_values_from`) and `is_webgpu_compliant`-style predicates;
* remaining copy-range validation (`validate_texture_copy_range`) and
  `compute_render_extent` / plane-size helpers;
* serialization is optional: Rattle has no serde ecosystem, so JSON/text
  conversion should be an explicit small parser or a host-side boundary.

Exit criteria: `wgpu-types`' pure API has a 1:1 mapping and every public
functional predicate has a differential test. This is the natural place to add
AnTT contracts for arithmetic lemmas (`align_to`, `max_mips`, copy layout).

### Phase 2 — WGSL front end and `naga` IR

This is the largest pure-Rust block (~5.1 MB). It is not GPU-specific, so it is
the next candidate after phase 1, but it needs:

* a hand-written lexer/parser without proc macros;
* an allocation-heavy, recursive data model (Rattle supports `Vec` and `Box`,
  but type depth/stack limits need measurement);
* error recovery and diagnostics (Rattle has no formatting ecosystem);
* constant evaluation, type checking and validation over functions, types and
  expressions.

A pragmatic route is to port the WGSL front end and validator first, leaving
the SPIR-V/HLSL/MSL/GLSL/WGSL backends for later. Until then, a Rust naga can be
kept behind a trusted boundary, or pre-validated shader modules can be passed
in as a trusted artifact. Neither gives an end-to-end theorem.

### Phase 3 — `wgpu-core` state machines

Port the device-independent core:

* typed ids and handle/resource state (`Arc` replacement needs a Rattle audit);
* bind group layout compatibility and pipeline layout validation;
* command encoding validation (render/compute passes, copy commands, query
  sets, indirect validation);
* resource tracking, initialization tracking and submission ordering;
* error scopes and device-lost state.

These are pure algorithms but much larger and more stateful than phase 0.
Threads, mutexes and async are supported by Rattle, yet deadlock freedom and
termination need explicit proofs or leveling; the current port has no shared
mutable state.

### Phase 4 — a real backend and the FFI boundary

At this point the pure core can be covered by a theorem, but a graphics library
needs a driver. On x86-64 Linux the shortest path is a Vulkan backend:

* define a narrow FFI shim for the Vulkan loader and the handful of entry
  points used;
* take the shim's contracts as axioms, or prove the ABI boundary manually; the
  end-to-end guarantee would be conditional;
* port or stub the `wgpu-hal` Vulkan module and surface/swapchain path;
* implement memory allocation and GPU memory initialization policies.

This phase is where the "verified whole wgpu" goal stops being realistic in the
near term. Metal/DX12/WebGPU/GLES and platform windowing each add separate
worlds, and Rattle's current x86-64 Linux target excludes them entirely.

### Phase 5 — compatibility and ecosystem

* host-facing Rust API shim or generated bindings; a drop-in replacement also
  needs `wgpu`'s public type semantics, tracing and serialization;
* integration with `winit`, `wgc`, `naga` consumers and the WebGPU CTS;
* performance work on Rattle's O3 backend and a stable build/release process.

## Why start with validation?

1. **Trust boundary.** It is the last pure layer before FFI and the first place
   malformed descriptors are rejected. A mistake here turns into out-of-bounds
   copies or driver crashes. Rattle's checked arithmetic and memory-safety
   verdict directly address that.
2. **Host independence.** No GPU, window system, allocator or driver is needed
   to specify or test it. The same inputs should produce the same verdicts on
   every host, which makes differential tests meaningful.
3. **Normative specification.** WebGPU and the upstream Rust code provide
   precise algorithms and ordering; we can port rule by rule.
4. **Incremental adoption.** A validated pure function can be wrapped in a host
   adapter or compared to upstream behind a flag. Later phases can use the same
   pattern without rewriting the world in one step.

## Effort and risk

No credible person-weeks estimate is offered without a compiler run. Relative
risk is clear:

| Area | Risk | Reason |
|---|---|---|
| Phase 0 correctness vs upstream | Medium | edge cases and omitted adapter state; addressed by tests |
| Phase 1 pure types | Low–medium | mechanical, but many types and feature tables |
| Phase 2 naga | High | size, recursion, diagnostics, missing std features |
| Phase 3 core state | High | interior mutability, handles, async, tracking invariants |
| Phase 4 backends | Very high | FFI, platform support, unverified trusted base |
| Whole-project verification | Research-scale | Rattle's own threat model lists known holes |

The honest conclusion is: **this is a verified-core bootstrap, not "wgpu has
been rewritten".** A full replacement would be a multi-phase effort and, with
today's Rattle, cannot include verified Metal/DX12/WebGPU support.
