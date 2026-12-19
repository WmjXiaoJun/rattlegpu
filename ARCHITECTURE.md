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
| `src/limits.rs` | `wgpu-types/src/limits.rs` | 61-field `Limits` shape and `defaults()` |
| `src/flags.rs` | `wgpu-types/src/texture.rs`, `buffer.rs`, `features.rs`, `wgpu-core/src` | manual bitflags: texture/buffer usages, format feature flags, feature and downlevel subsets |
| `src/format.rs` | `wgpu-types/src/texture/format.rs`, `texture.rs` | all 77 `TextureFormat` enum variants (76 non-ASTC + `Astc`), 118 values, metadata and aspect helpers |
| `src/texture.rs` | `wgpu-core/src/conv.rs` (`check_texture_dimension_size`), `device/resource.rs` (`validate_texture_descriptor_inner`) | texture descriptor validation |
| `src/buffer.rs` | `wgpu-core/src/device/resource.rs` (`create_buffer_inner` descriptor checks) | buffer descriptor validation and padded allocation size |
| `src/binding.rs` | `wgpu-core/src/device/resource.rs` (`create_buffer_binding`), `binding_model.rs` (`buffer_binding_type_alignment`) | uniform/storage buffer binding validation |
| `src/copy.rs` | `wgpu-types/src/transfers.rs`, `wgpu-core/src/command/transfer.rs` | linear texture data layout and direction-specific format guards |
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

## Build systems

* **Rattle / Bazel** is the intended verification build. `BUILD.bazel` defines
  the `wgpu_rattle` library and `wgpu_rattle_test` test target. The sibling
  Rattle checkout supplies the compiler and standard library; see
  `docs/rattle-port-guide.md`.
* **Cargo** is a convenience for differential tests on any host. It shares the
  exact `src/*.rs` files and adds `wgpu-types` only under `[dev-dependencies]`.
  Cargo does not prove memory safety and does not run Rattle.

The two builds differ in one test-related detail: `tests/*.rs` are Cargo-only
oracles; `src/tests.rs` is the oracle-free subset Rattle can compile and run.
