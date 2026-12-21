# Verification plan and current assurance

## Status at a glance

| Claim | Status |
|---|---|
| The port has no `unsafe`, FFI, threads or host operating-system calls | **By construction / review** |
| The Rust-dialect source is accepted by Rattle (v0.9.0: usage-scope compatibility layer) | **Yes — actually run.** Native arm64 stage 1 `interface`/`object` accepted the v0.9.0 `src/` and `--tests` bodies; full Rattle `rattle-run --proved` succeeded after the usage-scope batch and extended smoke in 1292 and produced a 2,434,704-byte proved ELF (SHA-256 `87073224…`; evidence: `docs/local-rattle-arm64.md`, `docs/phase11-review.md`) |
| The Rattle memory-safety verdict is obtained | **Yes — for the proved bundle.** A generated single crate of all `src/*.rs` modules + smoke main (excluding `src/tests.rs` and Cargo tests) passed `bodies`/`theorem`/`verdict` and its ELF exited 0 under qemu-x86_64 |
| Format metadata and copy-layout arithmetic match `wgpu-types` 31.0.1 | **Differentially tested** by Cargo |
| Descriptor/binding and phase-1 decisions match upstream rules and error ordering | **Golden/oracle-tested** from pinned upstream source; independent phase-0, phase-1, batch-2, final, next-batch, phase-3, phase-4, phase-5, phase-6, phase-7, phase-8, phase-9, phase-10 and phase-11 reviews recorded in `docs/conformance-review.md`, `docs/phase1-review.md`, `docs/phase1-batch2-review.md`, `docs/phase1-final-review.md`, `docs/phase2-review.md`, `docs/phase3-review.md`, `docs/phase4-review.md`, `docs/phase5-review.md`, `docs/phase6-review.md`, `docs/phase7-review.md`, `docs/phase8-review.md`, `docs/phase9-review.md`, `docs/phase10-review.md`, and `docs/phase11-review.md` |
| Functional correctness is proved in AnTT | **Not yet.** Proof obligations are specified below; the Rattle verdict is Rust-dialect memory safety, not `ensures` theorems |
| End-to-end wgpu correctness, including GPU drivers | **No.** Out of scope; wgpu's backends are, and would remain, trusted |

The important distinction is between *safety* and *functional correctness*.
Rattle's Rust dialect gives the first for free: overflow, out-of-range shifts,
bad indices and invalid casts become checked operations, and the borrow checker
and MIR program logic rule out undefined behaviour. It gives the second only
when functions carry `requires`/`ensures` contracts and AnTT proves them.
Those contracts are **not written yet** for this slice, so this repository
must not be described as a verified implementation of WebGPU.

## What the Rust-dialect Rattle verdict establishes

`src/*.rs` is written as ordinary Rust source and selected by Rattle's `.rs`
Rust-dialect rule. The verdict was actually obtained on 2026-12-19, and refreshed after the
phase-1 batch-2 B2-1 ordering fix: the native arm64 stage-1 compilation and
the full Rattle `rattle-run --proved` run are documented in
[`local-rattle-arm64.md`](local-rattle-arm64.md) and
[`phase11-review.md`](phase11-review.md). On success, Rattle's normal safety
verdict applies:

* no out-of-bounds access, use-after-free, invalid pointer arithmetic or data
  races;
* integer arithmetic is checked (an overflow panics/aborts);
* a returning call did not panic, and the executable has no undefined
  behaviour from this code;
* a panic is not a validation error, so all externally reachable paths are
  written to return an `Err` variant for invalid input.

The port additionally avoids the two reachable upstream panics in the copy
helpers (`block_copy_size(..).unwrap()` and division by a zero block size) by
returning explicit errors (`UnsupportedFormatAspect`, `InvalidBlockDimensions`).

What this does **not** establish: that the chosen error is the one WebGPU
requires, that all invalid descriptors are rejected, or that the result of a
valid calculation is numerically right. That is the functional obligation.

## What the Cargo shadow suite establishes today

`cargo test` builds the same `src/*.rs` files with rustc and runs:

1. exhaustive/deterministic comparison of `TextureFormat` metadata and
   `get_buffer_texture_copy_info` against crates.io `wgpu-types` 31.0.1;
2. upstream-derived vectors for `Extent3d`, copy alignment, bounds and
   contiguity;
3. table-driven tests for texture, buffer and buffer-binding validation rules
   and their precedence;
4. invariant checks such as no duplicate formats, sample-count consistency,
   and success cases at exact boundaries.

These are *tests*, not proofs. They raise confidence and catch transcription
mistakes; they cannot replace an exhaustive theorem. Cargo is only a
development oracle: Rattle consumes the source through Bazel or the native
`scripts/rattle-arm64/` workflow and does not depend on `wgpu-types`.

The Rattle `--proved` bundle excludes `src/tests.rs` and all Cargo integration
tests (Rattle's single-crate `rattle-run` wrapper does not run a test harness).
The Rattle verdict therefore covers the library modules and the smoke `main`,
not the test code or the functional contract obligations below.

The tests do not prove that `wgpu-types` 31.0.1 is identical to the pinned
trunk commit. The oracle crate is a released version close to the pinned
source; for validation rules (not public in `wgpu-types`) the specification is
the pinned `wgpu-core` code and the vectors are extracted from it.

## Formal model (for the next iteration)

The following is the mathematical model that AnTT contracts should use. It is
written here as a specification sketch, not as checked AnTT syntax.

Notation: `ℕ` is the natural-number model of a `u32` or `u64`; `⌈a / b⌉` is
ceiling division; `a ↦ b` is a total function. Validation is a pure function
from the descriptor and an explicit capability context
`ctx = (limits, features, downlevel, format_features)` to `Ok` or an error
tag. The capability context is an assumption: adapter/driver discovery is
outside this slice and is not proved.

### Extent and mip obligations

```text
Extent3d = { width, height, depth : ℕ }

max_mips(D1, e)              = 1
max_mips(D2, e)              = 32 - leading_zeros(max(e.width, e.height))
max_mips(D3, e)              = 32 - leading_zeros(max(e.width, e.height, e.depth))

mip_level_size(e, l, D1)     = { max(1, e.width / 2^l), 1, 1 }
mip_level_size(e, l, D2)     = { max(1, e.width / 2^l), max(1, e.height / 2^l), e.depth }
mip_level_size(e, l, D3)     = { max(1, e.width / 2^l), max(1, e.height / 2^l),
                                 max(1, e.depth / 2^l) }

physical_size(e, f)          = { ⌈e.width / bw(f)⌉ * bw(f),
                                 ⌈e.height / bh(f)⌉ * bh(f), e.depth }
```

Obligations:

* **E1 (totality).** Every helper returns for all `u32` inputs and never
  overflows for inputs admissible under `Limits::defaults()`; the explicit
  shift helper returns zero for `l >= 32`.
* **E2 (max-mips).** `max_mips(D2, e) = k` iff `2^k` is the least power of two
  greater than `max(w,h)` for non-zero extents, and is zero for a zero extent;
  it is in `[1,32]` for non-zero extents.
* **E3 (mip-size).** `mip_level_size` equals the WebGPU logical extent formula,
  is monotonically non-increasing in `l`, and reaches `{1,1,1}` (D3: depth
  too) at `max_mips`.
* **E4 (physical-size).** `physical_size` is the least block-aligned extent
  whose width and height are multiples of the block dimensions and are not
  less than the logical extent. Uncompressed 1×1 formats are the identity.

### Texture format obligations

The metadata functions are finite matches over all 76 non-ASTC formats plus
the 42 ASTC `(block, channel)` combinations in `all_formats()` (118 formats in
total):

* **F1 (exhaustiveness).** Every `TextureFormat` variant is covered by
  `block_dimensions`, `block_copy_size` (for every aspect), `channels`,
  `aspect_specific_format`, and the sRGB maps; no catch-all silently guesses.
* **F2 (block).** `block_dimensions` returns `(1,1)` exactly for uncompressed
  formats and the ASTC/BC/ETC2 block size otherwise.
* **F3 (copy footprint).** `block_copy_size(Some(aspect))` is `None` exactly
  for combined depth-stencil `All`, multi-planar `All`, `Depth24Plus`, and
  depth aspects that have no copyable footprint. `block_copy_size` agrees with
  the upstream table for every format/aspect.
* **F4 (aspects).** `aspect_specific_format` maps only the permitted aspects
  (single aspect formats only `All`; combined depth-stencil to components;
  NV12/P010 only `Plane0`/`Plane1`); all others are `None`.
* **F5 (sRGB).** `remove_srgb_suffix`/`add_srgb_suffix` are inverse on the
  srgb-capable subset and identity elsewhere; `has_srgb_suffix` indicates a
  changed value.
* **F6 (footprint).** `theoretical_memory_footprint(f, e)` equals
  `⌈w/bw⌉ * ⌈h/bh⌉ * depth * cost(f, aspect=None)`, with the documented
  approximate cost for formats lacking a copy size (`Depth24Plus` = 4, NV12 =
  3, P010 = 6, etc.).

### Copy-layout obligations

Let `L = (offset, bpr?, rpi?)`, `f` format, `a` valid aspect, `c` copy
extent, `bw/bh` block dimensions, `B = block_copy_size(f,a)`.

```text
WB  = ⌈c.width / bw⌉          HB = ⌈c.height / bh⌉
ROW = WB * B                  STRIDE = bpr? or ROW
ROWS = HB                     ISTRIDE_ROWS = rpi? or ROWS
IBYTES = if HB = 0 then 0 else (ROWS-1)*STRIDE + ROW
ISTRIDE = STRIDE * ISTRIDE_ROWS
TOTAL = if c.depth <= 1 then c.depth*IBYTES
        else (c.depth-1)*ISTRIDE + IBYTES
```

* **C1 (layout agreement).** On every non-overflowing, valid input,
  `get_buffer_texture_copy_info` returns exactly `(WB, HB, ROW, STRIDE, ROWS,
  ISTRIDE, IBYTES, ISTRIDE_ROWS, ..., TOTAL)` with upstream field meanings.
* **C2 (overflow).** A `u64` overflow in `IBYTES` (mul vs add), `ISTRIDE`, or
  `TOTAL` returns the same `(false/true)` error category as upstream. No
  intermediate wraps.
* **C3 (minima).** `bpr < ROW` is `InvalidBytesPerRow`; `rpi < HB` is
  `InvalidRowsPerImage`; equal is accepted.
* **C4 (linear validation).** `validate_linear_texture_data` returns `Ok` iff
  all of: width/height are block multiples; `bpr` is specified if
  `depth > 1 || HB > 1`; `rpi` is specified if `depth > 1`; `offset <= buffer
  size`; `TOTAL <= buffer_size - offset`. The check order is the order listed
  and errors preserve it. It returns `(TOTAL, ISTRIDE, contiguous)` where
  `contiguous` is `(STRIDE = ROW or not multi-row) &&
  (ISTRIDE = IBYTES or not multi-image)`.
* **C5 (direction guards).** Source forbids `Depth24Plus` and
  `Depth24PlusStencil8/DepthOnly`; destination forbids `Depth24Plus` and
  `Depth32Float`, and depth aspects of both `*Stencil8` formats.

The port adds explicit `InvalidFormatAspect`/`UnsupportedFormatAspect` results
for inputs that upstream would panic on in the raw helper; obligations C1–C4
are for inputs within upstream's documented precondition (copyable format and
aspect). This is a deliberate totalization and must be noted in any theorem.

### Descriptor and binding obligations

Let `T(desc, view_formats, ctx)` be the port's `validate_texture_descriptor`.
The target theorem is a case split mirroring the upstream algorithm, in the
same order:

* **V1 (texture).** `T` returns `Ok` iff all of the following hold:
  non-empty known usage; dimensions non-zero and within the per-dimension
  limits; sample count in `{1,2,4,8,16}` and within the dimension's maximum;
  depth formats only D2; transient usage only D2; compressed/render usages
  only D2/D3; compressed dimensions are block multiples and 3D compression is
  licensed by the corresponding feature; mip count is in
  `1..=min(max_mips,16)`; width/height meet `size_multiple_requirement`
  (multi-planar shifted by mips−1); transient usage/layer/mip/view-format
  rules; required format and per-plane features are present; multisample
  rules (single mip, single layer unless MULTISAMPLE_ARRAY, no storage,
  render-attachment required, format supports that sample count); requested
  usage is a subset of allowed usage; each view format is feature-present and
  same sRGB class, and any non-self view format requires `VIEW_FORMATS`; and
  when arbitrary binding view dimensions are absent, the requested view
  dimension fits the layer count (D2 = 1, Cube = 6, CubeArray = multiple of 6
  and downlevel-enabled).
  * **V2 (error precedence).** If several conditions fail, the returned error
  is the first one in the upstream order enumerated above.
  * **V3 (dimension sub-check).** The extracted
  `validate_texture_dimension_size` is sound and complete for its stated
  input-only rules and preserves its error order (zero before limit; sample
  count check last).
* **B1 (buffer descriptor).** `validate_buffer_descriptor` accepts iff:
  size ≤ `max_buffer_size`; acceleration-structure usages have their feature;
  INDEX combined with other write/vertex/uniform/storage usage requires
  `UNRESTRICTED_INDEX_BUFFER`; INDIRECT requires `INDIRECT_EXECUTION`; usage
  non-empty and known; without `MAPPABLE_PRIMARY_BUFFERS`, MAP_WRITE is only
  combined with COPY_SRC and MAP_READ only with COPY_DST; and a
  `mapped_at_creation` size is a multiple of 4. Error order as in
  `src/buffer.rs`.
* **R1 (binding).** `validate_buffer_binding` accepts iff the buffer has the
  required usage; offset is aligned to the uniform/storage minimum alignment;
  a `Some(0)` size is rejected; the resolved range `[offset, offset+size)`
  lies in the buffer (with `None` meaning the remainder, reserving a distinct
  error for offset == buffer size and offset > buffer size); storage binding
  sizes are multiples of 4; effective size ≤ the per-kind binding limit; and
  `min_binding_size`, when present, is ≤ effective size. It returns the
  effective size, and the error order matches upstream's
  `create_buffer_binding` as documented.

### Context assumptions

The slice deliberately takes:

* `Limits` exactly as supplied by the device (the defaults match upstream);
* `Features` and `DownlevelFlags` as supplied;
* `format_features` (`allowed_usages` + `TextureFormatFeatureFlags`) for the
  descriptor format as supplied by an adapter/format table.

AnTT proofs will therefore be **conditional on the context**: no theorem here
claims that a particular GPU supports these flags. That is precisely where
`wgpu-types`' adapter-specific feature tables would become the next input to
verify.

## How to turn this into checked AnTT proofs

The Rattle crate root would move the pure helpers that need contracts from
`.rs` to plain `.rt` Rattle modules, add `requires`/`ensures` clauses that
reference the model above, and place the AnTT definitions in `specs/` and
proofs in `proofs/`. The compiler turns each clause into a goal record; the
proof files then discharge the arithmetic (mostly linear arithmetic over
`ℕ`, finite case splits and `omega`/`grind`-style automation already used in
Rattle's tests). The natural order is:

1. **E1–E4** and the arithmetic helper laws (small, pure, likely mostly
   automatic);
2. **C1–C5** (case split on `Option`, block dimensions and overflow checks;
   the existing upstream tests double as regression vectors);
3. **F1–F6** (large but finite exhaustive case analyses over the format
   enumeration; an `all_formats()` iterator helps generate both code and proof
   obligations);
4. **V1–V3, B1, R1** (rule-by-rule case split; error precedence follows the
   code order);
5. a theorem on the extracted validation result only after the adapter feature
   tables and host boundary are specified.

None of steps 1–5 should be reported as done until the Rattle/AnTT checker
prints a successful verdict. The current repository contains the executable
model and its tests so that those proofs have a precise target.
