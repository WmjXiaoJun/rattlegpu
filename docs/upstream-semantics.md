# Upstream semantics for the host-independent wgpu validation slice

> **Phase-1 addendum (2026-12-19):** this document was written for the phase-0
> slice. The phase-1 port now also implements `Limits` comparison/clamping
> operations, `validate_texture_copy_range` (with `src/origin.rs` helpers), and
> `validate_sampler_descriptor`; see `docs/phase1-review.md` and the module
> headers. Statements below that those items are “not ported” or “phase-1
> gap” describe the phase-0 snapshot and are superseded for the APIs now
> present. Remaining copy-command orchestration, texture-view validation and
> bind-group entry/dynamic-offset work is still out of scope.
>
> **Phase-7 addendum (2026-12-20):** a round-trip WGSL emitter
> (`src/wgsl_emit.rs`) and a stage-aware compiler pipeline
> (`src/wgsl_pipeline.rs`: parse → semantics → lower → validate → emit) are
> now implemented; see `docs/phase7-review.md`. This is a WGSL round-trip
> back-end for the IR subset, not SPIR-V/GLSL/MSL code generation and not a
> GPU backend.
>
> **Phase-6 addendum (2026-12-20):** a Naga-style IR data model
> (`src/naga_ir.rs`), WGSL AST/semantic-program → IR lowering
> (`src/wgsl_lower.rs`), and an IR validator (`src/naga_validate.rs`) are now
> implemented; see `docs/phase6-review.md`. The IR is a hand-written
> Naga-compatible model (no naga crate), expression arenas are flat, and full
> naga validation, uniformity analysis and code generation remain out of scope.
>
> **Phase-5 addendum (2026-12-20):** WGSL semantic validation — type model,
> layout, name resolution and type checking (`src/wgsl_semantics.rs`),
> constant evaluation (`src/wgsl_const_eval.rs`), and entry-point interface /
> binding / inter-stage validation (`src/wgsl_interface.rs`) — is now
> implemented; see `docs/phase5-review.md`. Full WGSL semantic conformance,
> uniformity analysis, naga IR/validation and code generation remain out of
> scope.
>
> **Phase-4 addendum (2026-12-20):** mesh/task draws and pipeline resource
> limits, pass-level query/timestamp state (`src/pass_query.rs`), and the
> phase-2 start — WGSL lexer + numeric literal parsing (`src/wgsl_lexer.rs`)
> and a syntax-only WGSL parser/AST (`src/wgsl_parser.rs`, based on naga's
> WGSL parser at the pinned commit) — are now implemented; see
> `docs/phase4-review.md`. WGSL type checking, naga IR/validation and code
> generation remain out of scope.
>
> **Phase-3 addendum (2026-12-20):** pipeline-layout validation
> (`src/pipeline_layout.rs`), query set/timestamp/query-resolve validation
> (`src/query.rs`), command-state checks for vertex/index buffers, draws,
> indirect draws and dispatches (`src/command.rs`), and the subresource
> attachment-overlap helper (`src/attachment_overlap.rs`) are now
> implemented; see `docs/phase3-review.md`. Full encoder/resource tracking,
> shader interface/naga and GPU backends remain out of scope.
>
> **Next-batch addendum (2026-12-20):** render-pass attachment validation
> (`src/pass.rs`), bind-group resource-entry validation
> (`src/bind_group_resource.rs`), and format `sample_type` /
> `guaranteed_format_features` tables (`src/format_features.rs`) are now
> implemented; see `docs/phase2-review.md`. Full command encoding, resource
> tracking, shader interface/naga and GPU backends remain out of scope.
>
> **Batch-2 addendum (2026-12-19):** texture-view validation (`src/view.rs`),
> vertex formats/buffer layouts (`src/vertex.rs`), common bind-group layout
> entries and dynamic-offset validation (`src/bind_group.rs`) are now
> implemented; see `docs/phase1-batch2-review.md`. Acceleration/external
> binding types, `BindingTypeMaxCountValidator`, copy-command orchestration and
> texture-view creation side effects remain out of scope.

Pinned upstream revision: `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`
(gfx-rs/wgpu trunk, 2026-12-18). All references below are to the downloaded
snapshot under `/tmp/wgpu-src/`. Line numbers are 1-based and refer to the
snapshot files, not to a moving branch.

This document is the behavioural specification for the pure validation port.
It records **what upstream checks, in what order, with what exact arithmetic
and constants**. Section 3 explains which host-dependent parts of upstream are
deliberately omitted or passed in as parameters by the port; the remaining
sections follow the task-1 surface rule by rule.

## 0. Source map and abbreviations

| Tag | Snapshot file (upstream path) |
|---|---|
| `T-origin` | `/tmp/wgpu-src/wgpu-types__src__origin_extent.rs` (`wgpu-types/src/origin_extent.rs`) |
| `T-texture` | `/tmp/wgpu-src/wgpu-types__src__texture.rs` (`wgpu-types/src/texture.rs`) |
| `T-format` | `/tmp/wgpu-src/wgpu-types__src__texture__format.rs` (`wgpu-types/src/texture/format.rs`) |
| `T-transfers` | `/tmp/wgpu-src/wgpu-types__src__transfers.rs` (`wgpu-types/src/transfers.rs`) |
| `T-buffer` | `/tmp/wgpu-src/wgpu-types__src__buffer.rs` (`wgpu-types/src/buffer.rs`) |
| `T-limits` | `/tmp/wgpu-src/wgpu-types__src__limits.rs` (`wgpu-types/src/limits.rs`) |
| `T-lib` | `/tmp/wgpu-src/wgpu-types__src__lib.rs` (`wgpu-types/src/lib.rs`) |
| `C-conv` | `/tmp/wgpu-src/wgpu-core__src__conv.rs` (`wgpu-core/src/conv.rs`) |
| `C-device` | `/tmp/wgpu-src/wgpu-core__src__device__resource.rs` (`wgpu-core/src/device/resource.rs`) |
| `C-transfer` | `/tmp/wgpu-src/wgpu-core__src__command__transfer.rs` (`wgpu-core/src/command/transfer.rs`) |
| `C-binding` | `/tmp/wgpu-src/wgpu-core__src__binding_model.rs` (`wgpu-core/src/binding_model.rs`) |
| `C-resource` | `/tmp/wgpu-src/wgpu-core__src__resource.rs` (`wgpu-core/src/resource.rs`) |
| `H-lib` | `/tmp/wgpu-src/wgpu-hal__src__lib.rs` (`wgpu-hal/src/lib.rs`) |

The corresponding port modules are `src/extent.rs`, `src/format.rs`,
`src/limits.rs`, `src/flags.rs`, `src/texture.rs`, `src/buffer.rs`,
`src/binding.rs`, `src/copy.rs` and `src/units.rs`.

"Port" below means the phase-0 host-independent validation slice in this
repository. "Upstream" means the pinned wgpu code.

## 1. Constants and defaults

### 1.1 Arithmetic/validation constants

| Constant | Value | Upstream |
|---|---:|---|
| `COPY_BUFFER_ALIGNMENT` | 4 | `T-lib:232-233` |
| `COPY_BYTES_PER_ROW_ALIGNMENT` | 256 | `T-lib:215-225` |
| `VERTEX_ALIGNMENT` | 4 | `T-lib:243-247` |
| `STORAGE_BINDING_SIZE_ALIGNMENT` | 4 | `T-lib:260-262` |
| `MAX_MIP_LEVELS` (HAL-level cap) | **16** | `H-lib:322` |
| `MAX_BIND_GROUPS` | 8 | `H-lib:319` |
| `MAX_VERTEX_BUFFERS` | 16 | `H-lib:320` |
| `BufferAddress` | `u64` | `T-lib:193` |
| `BufferSize` (upstream) | `NonZeroU64` | `T-lib:202` |

`MAX_MIP_LEVELS` lives in `wgpu-hal` (not in `wgpu-types`) and is imported by
`wgpu-core` as `hal::MAX_MIP_LEVELS`. In the port it is in `src/units.rs`.
The only place it is used for validation is the mip-limit check at
`C-device:1956-1963`: `max_levels_allowed =
desc.size.max_mips(desc.dimension).min(hal::MAX_MIP_LEVELS)`.

### 1.2 Default limits relevant to this slice

`Limits::defaults()` is at `T-limits:453-521` (fields documented at
`T-limits:146-253`). The validation-relevant WebGPU defaults are:

| Limit | Default |
|---|---:|
| `max_texture_dimension_1d` | 8192 |
| `max_texture_dimension_2d` | 8192 |
| `max_texture_dimension_3d` | 2048 |
| `max_texture_array_layers` | 256 |
| `max_uniform_buffer_binding_size` | 65536 (64 KiB) |
| `max_storage_buffer_binding_size` | 134217728 (128 MiB) |
| `max_buffer_size` | 268435456 (256 MiB) |
| `min_uniform_buffer_offset_alignment` | 256 |
| `min_storage_buffer_offset_alignment` | 256 |
| `max_bindings_per_bind_group` | 1000 |
| `max_color_attachment_bytes_per_sample` | 32 |

Limits are always supplied by the caller in the port. Limit comparison and
clamping (`Limits::check_limits`, `or_better_values_from`, ...) are outside
this slice.

### 1.3 Usage bitsets

- `StorageBuffer`/`TextureUsages` etc. are bitflags in upstream. The
  "invalid usage" checks are exactly `usage.is_empty() || usage.contains_unknown_bits()`.
  Known `BufferUsages` are `MAP_READ`, `MAP_WRITE`, `COPY_SRC`, `COPY_DST`,
  `INDEX`, `VERTEX`, `UNIFORM`, `STORAGE`, `INDIRECT`, `QUERY_RESOLVE`
  (`T-buffer:72-103`) plus the native-only `BLAS_INPUT`, `TLAS_INPUT`
  (`T-buffer:111-116`). Known `TextureUsages` are listed at `T-texture:177-199`;
  `STORAGE_ATOMIC` is a native extension bit.
- `Features` / `DownlevelFlags` are passed to the port as the smaller semantic
  sets in `src/flags.rs`; the port's bit positions are intentionally local and
  must not be compared numerically with upstream `wgpu-types`.

## 2. What a pure port keeps, omits, and abstracts

This section is normative for the port's boundary. When an upstream check is
omitted, the port must behave as if it succeeded, and must still run every
remaining check in upstream order.

### 2.1 Device / adapter / resource state (omitted)

The following are host state and are not validation functions of descriptors:

- `Device::check_is_valid` (`C-device:1863`, `C-device:1266`), device-lost
  handling and error scopes;
- resource validity/destroyed/mapped checks: `same_device`, `check_is_valid`,
  `try_raw`, `try_inner`, `BufferNotAvailable`;
- HAL object creation (`raw().create_buffer`, `create_texture`,
  `create_texture_view`, `create_bind_group`, ...), allocator/padding details,
  `handle_hal_error`, `handle_hal_error_with_nonfatal_oom`, `handle_error`;
- trackers, barrier transitions, `TextureInitTracker` / `BufferInitTracker`,
  initialization/zeroing, `indirect_validation_bind_groups`,
  timestamp-normalization bind groups, `Queue::write_buffer` equivalents.

A pure validator assumes a valid device and valid, same-device resources
created by earlier successful validation. Errors whose only cause is
host state (`Device`, `DestroyedResource`, `InvalidResource`, `AccessError`,
`QueueWrite`, `DeviceError`) have no port counterpart.

### 2.2 Feature queries (passed in / parameterised)

Upstream reads these from `Device`:

| Upstream call | Where | Port boundary |
|---|---|---|
| `require_features(...)` | `C-device:500-506`; texture checks `C-device:1942-1946, 2033-2034, 2114-2115`; buffer checks `C-device:1279` | `Features` parameter; error variant `MissingFeatures(Features)` / upstream `MissingFeatures(feature)` |
| `require_downlevel_flags(...)` | `C-device:508-513`; `C-device:1290, 1314, 2125, 2158` | `DownlevelFlags` parameter; error `MissingDownlevelFlags(flag)` |
| `require_acceleration_structures()` | `C-device:1279` | feature query abstracted; upstream accepts **either** `EXPERIMENTAL_RAY_QUERY` **or** `EXPERIMENTAL_RAY_TRACING_PIPELINES`. The port exposes both and the helper `Features::ACCELERATION_STRUCTURES_ANY` (their union) for `BLAS_INPUT`/`TLAS_INPUT`; see §7.1 |
| `describe_format_features(format)` | `C-device:5580-5601` | **`TextureFormatFeatures` is passed in** (`TextureValidationContext::format_features`); see §2.3 |
| `get_texture_format_features(format)` | `C-device:5566-5578` | adapter-specific flags; not ported; caller supplies the resulting flags |

`Features` that matter to this slice (port `src/flags.rs`): compression
features, `TEXTURE_FORMAT_NV12`, `TEXTURE_FORMAT_P010`, `TEXTURE_FORMAT_16BIT_NORM`,
`TEXTURE_INT64_ATOMIC`, `DEPTH32FLOAT_STENCIL8`, `MULTISAMPLE_ARRAY`,
`MAPPABLE_PRIMARY_BUFFERS`, `UNRESTRICTED_BYTES_PER_ROW`,
`EXPERIMENTAL_RAY_QUERY`, `EXPERIMENTAL_RAY_TRACING_PIPELINES`,
`TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`, plus the helper
`ACCELERATION_STRUCTURES_ANY` (union of the two ray-tracing features,
mirroring upstream's `require_acceleration_structures` disjunction). When
computing `guaranteed_format_features` from §4.6 the upstream table also reads
`RG11B10UFLOAT_RENDERABLE`, `BGRA8UNORM_STORAGE`, `FLOAT32_FILTERABLE`,
`FLOAT32_BLENDABLE`, `TEXTURE_ATOMIC`; those five are not part of the port's
`Features` subset because the port takes `TextureFormatFeatures` from the
context instead of computing the table. `DownlevelFlags` that matter here:
`VIEW_FORMATS`, `ARBITRARY_BINDING_VIEW_DIMENSIONS`, `CUBE_ARRAY_TEXTURES`,
`UNRESTRICTED_INDEX_BUFFER`, `INDIRECT_EXECUTION`.

Because feature availability is an input, the port's verdict is conditional on
the supplied `Features`/`DownlevelFlags`; tests can pin both branches.

### 2.3 Adapter-specific format features (`TextureFormatFeatures`)

`describe_format_features` (`C-device:5580-5601`) first requires
`format.required_features()`, then chooses:

* if `Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` is enabled **or**
  the device lacks `DownlevelFlags::WEBGPU_TEXTURE_FORMAT_SUPPORT`, it returns
  `adapter.get_texture_format_features(format)` (the adapter's actual flags);
* otherwise it returns `format.guaranteed_format_features(device_features)`
  (the WebGPU-guaranteed table).

The pure port does not have an adapter or `WEBGPU_TEXTURE_FORMAT_SUPPORT`; it
accepts the final `TextureFormatFeatures { allowed_usages, flags }` as context.
For the guaranteed baseline the caller can compute the table in §4.6 from
`Format::guaranteed_format_features(features)`. `Describe` failure becomes
`CreateTextureError::MissingFeatures(format, missing)` if the port performs the
`required_features` check itself before accepting the supplied context.

Consequence for errors: upstream `CreateTextureError::InvalidSampleCount`
carries `(sample_count, format, guaranteed_supported_counts,
adapter_supported_counts)`; the port's error only carries `(sample_count,
format)` (`src/texture.rs`). The verdict-affecting part — whether the supplied
flags have the corresponding `MULTISAMPLE_X*` bit — is still exact §6.12.

### 2.4 Labels, error logging, trace (omitted)

- `desc.label` is never read by validation; the port's descriptors are
  lifetime-free and omit labels.
- `handle_error`, `api_log!`, `profiling::scope!`, `resource_log!`,
  trace recording, `ResourceErrorIdent` text and `Display` strings have no
  effect on the verdict and are omitted. Port errors keep only the payload
  data needed by programs/tests.
- `ErrorType` for every error in this slice is `Validation` (the upstream
  `WebGpuError` impls), so a pure port may omit `WebGpuError`.

### 2.5 Side effects after validation (omitted, but ordering matters)

The copy functions do real work only after all validation passes; they also
return early `Ok(())` for zero-sized copies **after** parameter validation
(`C-transfer:1322-1327`, `C-transfer:1447-1452`, `C-transfer:1629-1634`,
`C-transfer:1218-1223`). The pure port must not short-circuit zero-sized
copies before the checks above. Since it has no side effects, its result for a
zero-sized copy is simply the result of the full validation (and `Ok` when all
checks pass).

`Buffer::invalid` / `Texture::invalid` fallback objects (`C-device:1528-1535`,
`C-device:2279-2285`) are also omitted: the port returns the error.

### 2.6 Port-specific error-shape adaptations already chosen

These are recorded so the docs and tests do not accidentally demand upstream
payloads the port cannot express:

- `TextureDescriptor` in the port has no `label` or `view_formats` field;
  `view_formats: &[TextureFormat]` is a separate argument to
  `validate_texture_descriptor(desc, view_formats, ctx)`, with
  `TextureValidationContext { limits, features, downlevel, format_features }`.
- `CreateTextureError` in the port is a validation-relevant subset:
  `InvalidFormatUsages(TextureUsages, TextureFormat)` omits upstream's final
  "is this guaranteed-missing" bool; `InvalidSampleCount(u32, TextureFormat)`
  omits the supported-count lists; `MissingFeatures(TextureFormat, Features)`
  carries the missing bitset instead of a single feature wrapper;
  `MissingDownlevelFlags(DownlevelFlags)` is a direct variant.
- `validate_buffer_descriptor` returns `()`/`CreateBufferError`; its context is
  `BufferValidationContext { limits, features, downlevel }`.
- `validate_buffer_binding` takes plain buffer/entry data and returns the
  effective binding size; `CreateBindGroupError` folds `BindingError`'s range
  variants into the same enum and replaces resource-ident strings by sizes.
- `validate_texture_dimension_size` mirrors `conv::check_texture_dimension_size`
  and returns `TextureDimensionError`; `validate_texture_descriptor` wraps it in
  `CreateTextureError::InvalidDimension`.
- `Extent3d::array_layer_count(dimension)` lives on `Extent3d` in the port
  (upstream has `TextureDescriptor::array_layer_count`); the rule is identical.
- `get_buffer_texture_copy_info` in the port is total: where upstream does
  `format.block_copy_size(Some(aspect)).unwrap()`, the port returns
  `BufferTextureCopyInfoError::UnsupportedFormatAspect` (and
  `InvalidBlockDimensions` for a zero block dimension). `validate_linear_texture_data`
  maps both to `TransferError::InvalidFormatAspect { format, aspect }`.
- `CopySide` in the port is `CopySide::Src`/`Dst` (with `Source`/`Destination`
  aliases). Upstream's enum is `Source`/`Destination`.
- `format.subsampling_factors(plane)` is total in the port and returns `(1, 1)`
  for a missing/invalid plane where upstream panics. This differs only if a
  caller relies on the panic; copy-range validation is not in the phase-0
  module yet (§11).
- The copy module (`src/copy.rs`) ports `get_buffer_texture_copy_info`,
  `validate_linear_texture_data`, `validate_texture_buffer_copy` (offset /
  `bytes_per_row` alignment), and the source/destination format guards. Its
  `validate_texture_buffer_copy` has the adapted signature
  `(format, aspect, sample_count, layout, aligned, features)` and reports the
  upstream `InvalidSampleCount { sample_count }`, `CopyAspectNotOne`,
  `UnalignedBufferOffset`, and `UnalignedBytesPerRow` variants; the aspect
  single-ness check is done with `aspect_is_single` instead of
  `hal::FormatAspects::is_one()`, and a non-copyable format/aspect is
  `InvalidFormatAspect { format, aspect }` instead of a panic. Upstream's
  `validate_texture_copy_range` and `validate_copy_within_same_texture`
  (§10.6-§10.7) are still **not in the phase-0 API**; see §11 for the
  remaining gap.

## 3. `Extent3d` helpers (`T-origin:164-234`)

`Extent3d { width, height, depth_or_array_layers }`, `Default = (1, 1, 1)`
(`T-origin:154-162`). The port's `Extent3d` otherwise matches.

### 3.1 `physical_size(format)` — `T-origin:173-184`

```text
let (bw, bh) = format.block_dimensions();
width  = ceil(self.width  / bw) * bw
height = ceil(self.height / bh) * bh
depth_or_array_layers = self.depth_or_array_layers   // unchanged
```

- Only width and height are rounded; depth/layers is preserved.
- `div_ceil` is generic ceiling division; zero blocks with zero extent stays
  zero (`0.div_ceil(b) * b == 0`).
- Uncompressed formats have block `(1,1)` and the helper is the identity.
- Multi-planar `NV12`/`P010` have `block_dimensions == (1,1)`; use
  `size_multiple_requirement` (2,2) where that rule applies, not `physical_size`.
- Upstream tests (`T-texture:1214-1260`): `Bc1RgbaUnormSrgb` `7x7 -> 8x8`,
  `8x8 -> 8x8`; `Astc { block: B8x5, channel: Unorm }` `7x7 -> 8x10`.

### 3.2 `max_mips(dim)` — `T-origin:191-203`

```text
D1 => 1
D2 => let m = max(width, height);
      32 - m.leading_zeros()
D3 => let m = max(width, max(height, depth_or_array_layers));
      32 - m.leading_zeros()
```

This is the subtle "leading_zeros" rule:

- For `m > 0`, `32 - m.leading_zeros()` is `floor(log2(m)) + 1`: the number of
  bits needed to represent `m`.
  - `m = 1 -> 1`; `m = 2..3 -> 2`; `m = 4..7 -> 3`; `m = 8..15 -> 4`;
    `m = 2^k .. 2^(k+1)-1 -> k+1`.
- For `m == 0`, `leading_zeros == 32`, so `max_mips == 0`. A zero extent is
  rejected earlier by `check_texture_dimension_size` in the descriptor
  validator, but `max_mips` itself is total and returns 0.
- `D1` is always 1, regardless of width.
- `D2` ignores `depth_or_array_layers` entirely (array layers are not
  mipmapped). `D3` includes depth in the max.
- The helper does **not** apply `MAX_MIP_LEVELS` (16); the caller takes
  `.min(16)` in the texture-descriptor validator `C-device:1957`.
- `max_mips` can be up to 32 (`u32::MAX`). E.g. `(65536,1,1)` D2 -> 17;
  `(1,1,131072)` D3 -> 18.

Upstream vectors (`T-texture:1263-1312`): `(240,1,1)` D1 -> 1;
`(1,1,1)` D2 -> 1; `(60,60,1)` D2 -> 6; `(240,1,1000)` D2 -> 8;
`(16,30,60)` D3 -> 6.

### 3.3 `mip_level_size(level, dim)` — `T-origin:218-233`

Uses `u32::unbounded_shr`: shifting by 32 or more yields 0 (the port's
`units::shr_u32`). Each axis is `max(1, dimension.unbounded_shr(level))`.

```text
D1: width = max(1, width >> level); height = 1; depth = 1
D2: width = max(1, width >> level); height = max(1, height >> level);
    depth_or_array_layers unchanged
D3: width = max(1, width >> level); height = max(1, height >> level);
    depth = max(1, depth >> level)
```

- This is the **logical** extent; it does not round up to the block size.
- For `level >= 32`, every shifted value is 0, so every shifted axis becomes 1.
- `D2` never changes depth/layer count.
- `TextureDescriptor::mip_level_size(level)` (`T-texture:715-721`) wraps this
  and returns `None` if `level >= mip_level_count`; the bare
  `Extent3d::mip_level_size` has no `Option`.
- Upstream doc test (`T-texture:690-712`) for `(100,60,1)` D3:
  `0:(100,60,1), 1:(50,30,1), 2:(25,15,1), 3:(12,7,1), 4:(6,3,1),
  5:(3,1,1), 6:(1,1,1), 7: None`.

### 3.4 `array_layer_count`, `default_view_dimension`, `plane_size`

- `TextureDescriptor::array_layer_count()` (`T-texture:787-792`): D1 and D3
  -> 1; D2 -> `size.depth_or_array_layers`. (Port: `Extent3d::array_layer_count(dim)`.)
- `TextureDescriptor::default_view_dimension()` (`T-texture:814-826`):
  D1 -> `D1`; D2 -> `D2` if `array_layer_count() == 1` else `D2Array`;
  D3 -> `D3`. It is *not* Cube/CubeArray; those require an explicit view
  dimension.
- `TextureDescriptor::plane_size(mip_level, plane)` (`T-texture:757-781`):
  `assert_eq!(plane.is_some(), format.is_multi_planar_format())`; computes
  `mip_level_size(mip_level)`, divides width/height by
  `subsampling_factors(plane)` (only plane 1 of NV12/P010 is `(2,2)`), keeps
  depth. `compute_render_extent(mip, plane)` is the same with depth forced to 1
  (`T-texture:736-743`). Used by copy-range validation (`C-transfer:529-531`).
  Note: the port's `subsampling_factors` is total and returns `(1,1)` for
  invalid plane arguments instead of panicking (see §2.6).

### 3.5 `theoretical_memory_footprint`

`TextureFormat::theoretical_memory_footprint(size)` (`T-format:1654-1690`):

```text
(bw, bh) = format.block_dimensions()
block_bytes = format.block_copy_size(None)  // may be None
approx_block_bytes = block_bytes.unwrap_or(fallback(format))   // table below
width_blocks  = ceil(size.width  / bw)
height_blocks = ceil(size.height / bh)
total_blocks  = width_blocks * height_blocks * size.depth_or_array_layers
footprint     = total_blocks * approx_block_bytes
```

Fallback `approx_block_bytes` when `block_copy_size(None) == None`
(`T-format:1659-1682`):

| Format | approx bytes |
|---|---:|
| `Depth16Unorm` | 2 |
| `Depth24Plus` | 4 (u24 padded to 4) |
| `Depth24PlusStencil8` | 4 |
| `Depth32Float` | 4 |
| `Depth32FloatStencil8` | 8 (f32 + u8 + 3 padding) |
| `Stencil8` | 1 |
| `NV12` | 3 (two chroma + one luma per pixel; block dims 1x1) |
| `P010` | 6 |
| any other no-copy-size format | `unimplemented!` (all current formats are covered) |

- Arithmetic is unchecked `u64` multiplication upstream. For valid limits it
  cannot overflow; avoid pathological `Extent3d`s beyond limits in tests, or
  expect debug overflow/machine semantics. The port may not silently change
  the result for in-range inputs.
- `TextureDescriptor::theoretical_memory_footprint()` (`T-texture:798-807`)
  sums `format.theoretical_memory_footprint(mip_level_size(level))` over
  `0..mip_level_count` with `saturating_add`. Note that mip levels smaller than
  a block still count as one whole block, so e.g. BC1 `8x8` with 3 mips gives
  `32 + 8 + 8 = 48`, and 4 mips gives `56`.

## 4. `TextureFormat` metadata (`T-format`)

### 4.1 Variants and block dimensions

All variants are at `T-format:125-465`; ASTC has 14 block sizes × 3 channels
(`AstcChannel::{Unorm, UnormSrgb, Hdr}` at `T-format:51-62`; `AstcBlock` at
`T-format:14-47`). `block_dimensions()` (`T-format:710-808`):

- `(1,1)`: all uncompressed colour formats, all depth/stencil formats,
  `NV12`, `P010`.
- `(4,4)`: all BCn, ETC2 and EAC formats.
- ASTC table: `B4x4 (4,4)`, `B5x4 (5,4)`, `B5x5 (5,5)`, `B6x5 (6,5)`,
  `B6x6 (6,6)`, `B8x5 (8,5)`, `B8x6 (8,6)`, `B8x8 (8,8)`, `B10x5 (10,5)`,
  `B10x6 (10,6)`, `B10x8 (10,8)`, `B10x10 (10,10)`, `B12x10 (12,10)`,
  `B12x12 (12,12)`.

`is_compressed()` (`T-format:812-814`) is exactly
`block_dimensions() != (1,1)`. **Therefore NV12/P010 are multi-planar but not
"compressed" for this predicate**; `is_multi_planar_format()` is separate
(`T-format:531-533`). `is_bcn()` (`818-820`) is
`required_features() == TEXTURE_COMPRESSION_BC`; `is_astc()` (`824-827`) is
`required_features()` equal to ASTC or ASTC_HDR.

### 4.2 `block_copy_size(aspect)` and `block_size` — `T-format:1226-1315`

`block_size` is a deprecated alias (`T-format:1207-1211`). Grouped values:

| Bytes/block | Formats |
|---:|---|
| 1 | `R8Unorm`, `R8Snorm`, `R8Uint`, `R8Sint`, `Stencil8` |
| 2 | `Rg8*`, `R16Unorm`, `R16Snorm`, `R16Uint`, `R16Sint`, `R16Float`, `Depth16Unorm` |
| 4 | `Rgba8*`, `Bgra8Unorm`, `Bgra8UnormSrgb`, `Rg16*`, `R32*`, `Rgb9e5Ufloat`, `Rgb10a2*`, `Rg11b10Ufloat`, `Depth32Float` |
| 8 | `Rgba16*`, `R64Uint`, `Rg32*`, `Bc1Rgba*`, `Bc4*`, `Etc2Rgb8*`, `Etc2Rgb8A1*`, `EacR11*` |
| 16 | `Rgba32*`, `Bc2*`, `Bc3*`, `Bc5*`, `Bc6h*`, `Bc7*`, `Etc2Rgba8*`, `EacRg11*`, all `Astc*` |

(`*` = all variants in that family; check the explicit match arms
`T-format:1228-1314` for the exact list.)

`None` cases and aspect-dependent values (this is the important subtlety):

| Format / aspect | Result |
|---|---|
| `Depth24Plus` (any aspect) | `None` |
| `Depth24PlusStencil8` + `DepthOnly` | `None` |
| `Depth24PlusStencil8` + `StencilOnly` | `Some(1)` |
| `Depth24PlusStencil8` + `All` (or other) | `None` |
| `Depth32FloatStencil8` + `DepthOnly` | `Some(4)` |
| `Depth32FloatStencil8` + `StencilOnly` | `Some(1)` |
| `Depth32FloatStencil8` + `All` (or other) | `None` |
| `NV12` + `Plane0` | `Some(1)` |
| `NV12` + `Plane1` | `Some(2)` |
| `NV12` + `All`/other | `None` |
| `P010` + `Plane0` | `Some(2)` |
| `P010` + `Plane1` | `Some(4)` |
| `P010` + `All`/other | `None` |

For ordinary single-aspect formats the `aspect` argument is ignored:
`block_copy_size(Some(TextureAspect::DepthOnly))` on `Rgba8Unorm` still returns
`Some(4)`. Aspect validity is checked elsewhere (`hal::FormatAspects`); the
format helper does not validate it.

### 4.3 `size_multiple_requirement` and multi-planar helpers

- `size_multiple_requirement()` (`T-format:698-704`): `(2,2)` for `NV12` and
  `P010`; otherwise `block_dimensions()`. Used by the descriptor width/height
  multiple check (with the mip shift, §6.7) and by copy-range validation for
  all-plane copies of multi-planar formats (`C-transfer:505-515`).
- `planes()` (`T-format:537-543`): `Some(2)` for `NV12`/`P010`, else `None`.
- `subsampling_factors(plane)` (`T-format:555-565`): multi-planar plane 0 `(1,1)`,
  plane 1 `(2,2)`; a missing/invalid plane for a multi-planar format panics
  upstream; single-plane formats always `(1,1)` regardless of `plane`.
- `aspect_specific_format(aspect)` (`T-format:479-500`):
  - `Stencil8 + StencilOnly -> Stencil8`
  - `Depth16Unorm | Depth24Plus | Depth32Float` + `DepthOnly` -> itself
  - `Depth24PlusStencil8`/`Depth32FloatStencil8` + `StencilOnly -> Stencil8`;
    + `DepthOnly -> Depth24Plus` / `Depth32Float` respectively
  - `NV12`: `Plane0 -> R8Unorm`, `Plane1 -> Rg8Unorm`
  - `P010`: `Plane0 -> R16Unorm`, `Plane1 -> Rg16Unorm`
  - `(format, All)` for any **non-multi-planar** format -> `Some(format)`
    (this includes combined depth-stencil formats and Stencil8)
  - everything else -> `None` (notably `All` on NV12/P010, and any plane on a
    single-plane format).
- `is_depth_stencil_component(self, combined)` (`T-format:505-511`): true for
  `(Depth24Plus, Depth24PlusStencil8)`, `(Stencil8, Depth24PlusStencil8)`,
  `(Depth32Float, Depth32FloatStencil8)`, `(Stencil8, Depth32FloatStencil8)`.
- `channels()` (`T-format:590-672`) and predicates:
  - `is_depth_stencil_format()` = channels intersect `DEPTH_STENCIL`;
    true for `Stencil8`, `Depth16Unorm`, `Depth24Plus`, `Depth24PlusStencil8`,
    `Depth32Float`, `Depth32FloatStencil8`.
  - `is_combined_depth_stencil_format()` = contains both DEPTH and STENCIL;
    true for `Depth24PlusStencil8`, `Depth32FloatStencil8`.
  - `has_color_aspect()` = channels intersect `RGBA`; `has_depth_aspect()` =
    intersect DEPTH; `has_stencil_aspect()` = intersect STENCIL.
    (`NV12`/`P010` have luminance/chrominance channels, so `has_color_aspect()`
    is false for them.)

### 4.4 sRGB helpers — `T-format:1589-1648`

- `remove_srgb_suffix()` maps only: `Rgba8UnormSrgb -> Rgba8Unorm`,
  `Bgra8UnormSrgb -> Bgra8Unorm`, `Bc1RgbaUnormSrgb -> Bc1RgbaUnorm`,
  `Bc2RgbaUnormSrgb -> Bc2RgbaUnorm`, `Bc3RgbaUnormSrgb -> Bc3RgbaUnorm`,
  `Bc7RgbaUnormSrgb -> Bc7RgbaUnorm`, `Etc2Rgb8UnormSrgb -> Etc2Rgb8Unorm`,
  `Etc2Rgb8A1UnormSrgb -> Etc2Rgb8A1Unorm`,
  `Etc2Rgba8UnormSrgb -> Etc2Rgba8Unorm`, and
  `Astc { block, channel: UnormSrgb } -> Astc { block, channel: Unorm }`.
  Everything else is unchanged.
- `add_srgb_suffix()` is the inverse on those same pairs (and only `*Unorm` /
  `Astc::Unorm`); everything else unchanged.
- `has_srgb_suffix()` is implemented as `*self != self.remove_srgb_suffix()`.
  So it is true exactly for the formats with an sRGB suffix (including
  `Astc { channel: UnormSrgb }`); e.g. `Rgba8Unorm`, `Rgba8Snorm`,
  `Astc { channel: Hdr }` are false.
- View-format compatibility uses `desc.format.remove_srgb_suffix() ==
  view_format.remove_srgb_suffix()` (§6.14): only pairs differing solely by
  sRGB-ness are compatible. Examples: `Rgba8Unorm`/`Rgba8UnormSrgb`,
  `Bgra8Unorm`/`Bgra8UnormSrgb`, `Bc1RgbaUnorm`/`Bc1RgbaUnormSrgb`,
  `Etc2Rgb8Unorm`/`Etc2Rgb8UnormSrgb`, `Astc{B8x8,Unorm}` /
  `Astc{B8x8,UnormSrgb}`. `Rgba8Unorm` vs `Bgra8Unorm` is **not** compatible;
  `Astc{B4x4,Unorm}` vs `Astc{B8x8,UnormSrgb}` is **not** compatible.

### 4.5 `required_features` — `T-format:831-921`

| Required `Features` | Formats |
|---|---|
| empty | all ordinary uncompressed colour formats not listed below; all depth/stencil formats except `Depth32FloatStencil8`; `Rgb9e5Ufloat`, `Rg11b10Ufloat`, `Rg32*`, `Rgba16*`, `Rgba32*`, `Rgb10a2*`, `R8/Rg8/R16/R32` etc. |
| `TEXTURE_INT64_ATOMIC` | `R64Uint` |
| `DEPTH32FLOAT_STENCIL8` | `Depth32FloatStencil8` |
| `TEXTURE_FORMAT_NV12` | `NV12` |
| `TEXTURE_FORMAT_P010` | `P010` |
| `TEXTURE_FORMAT_16BIT_NORM` | `R16Unorm`, `R16Snorm`, `Rg16Unorm`, `Rg16Snorm`, `Rgba16Unorm`, `Rgba16Snorm` |
| `TEXTURE_COMPRESSION_BC` | all `Bc1`..`Bc7` variants |
| `TEXTURE_COMPRESSION_ETC2` | all `Etc2*` and `Eac*` variants |
| `TEXTURE_COMPRESSION_ASTC` | `Astc { channel: Unorm | UnormSrgb, .. }` |
| `TEXTURE_COMPRESSION_ASTC_HDR` | `Astc { channel: Hdr, .. }` |

`describe_format_features` calls `require_features(format.required_features())`
before reading any adapter/guaranteed features (`C-device:5584`); missing
required features therefore surface as `MissingFeatures(desc.format, ...)`
after the transient checks but before the multi-planar plane feature checks,
sample-count rules, and allowed-usage checks.

### 4.6 `sample_type` and guaranteed format features — `T-format:927-1193`

`sample_type(aspect, device_features)` (`T-format:1085-1193`) is used by the
binding validation (`texture_use_parameters`, `C-device:4200-4229`) and by
`guaranteed_format_features` to set `FILTERABLE`/`BLENDABLE`. It returns `None`
only for combined depth-stencil or multi-planar formats without a concrete
aspect. The exact `Float/Sint/Uint/Depth` assignment is at `T-format:1101-1192`;
it is not needed by the phase-0 descriptor validator except through
`TextureFormatFeatures`.

`guaranteed_format_features(device_features)` (`T-format:927-1078`) is the
WebGPU-guaranteed table. Shorthands used there:

```text
none        = TextureFormatFeatureFlags::empty()
msaa        = MULTISAMPLE_X4
msaa_resolve= MULTISAMPLE_X4 | MULTISAMPLE_RESOLVE
s_ro_wo     = STORAGE_READ_ONLY | STORAGE_WRITE_ONLY
s_all       = s_ro_wo | STORAGE_READ_WRITE
basic       = COPY_SRC | COPY_DST | TEXTURE_BINDING
attachment  = basic | RENDER_ATTACHMENT | TRANSIENT_ATTACHMENT
storage     = basic | STORAGE_BINDING
binding     = TEXTURE_BINDING
all_flags   = attachment | storage | binding
atomic_64   = (if TEXTURE_ATOMIC { STORAGE_ATOMIC } else {}) | storage | binding
atomic      = attachment | atomic_64
bgra8unorm_f  = if BGRA8UNORM_STORAGE { msaa_resolve | STORAGE_WRITE_ONLY } else { msaa_resolve }
bgra8unorm_u  = if BGRA8UNORM_STORAGE { attachment | STORAGE_BINDING } else { attachment }
rg11b10f_f    = if RG11B10UFLOAT_RENDERABLE { msaa_resolve } else { msaa }
rg11b10f_u    = if RG11B10UFLOAT_RENDERABLE { attachment } else { basic }
```

Per-format table (`T-format:971-1055`), `(flags, allowed_usages)`:

| Formats | flags | allowed_usages |
|---|---|---|
| `R8Unorm` | `msaa_resolve` | `attachment` |
| `R8Snorm` | `none` | `basic` |
| `R8Uint`, `R8Sint`, `R16Uint`, `R16Sint` | `msaa` | `attachment` |
| `R16Float`, `Rg8Unorm`, `Rg16Float` | `msaa_resolve` | `attachment` |
| `Rg8Uint`, `Rg8Sint`, `Rg16Uint`, `Rg16Sint` | `msaa` | `attachment` |
| `Rg8Snorm` | `none` | `basic` |
| `R32Uint`, `R32Sint` | `s_all` | `atomic` |
| `R32Float` | `msaa | s_all` | `all_flags` |
| `Rgba8Unorm` | `msaa_resolve | s_ro_wo` | `all_flags` |
| `Rgba8UnormSrgb` | `msaa_resolve` | `attachment` |
| `Rgba8Snorm` | `s_ro_wo` | `storage` |
| `Rgba8Uint`, `Rgba8Sint` | `msaa | s_ro_wo` | `all_flags` |
| `Bgra8Unorm` | `bgra8unorm_f` | `bgra8unorm_u` |
| `Bgra8UnormSrgb` | `msaa_resolve` | `attachment` |
| `Rgb10a2Uint` | `msaa` | `attachment` |
| `Rgb10a2Unorm` | `msaa_resolve` | `attachment` |
| `Rg11b10Ufloat` | `rg11b10f_f` | `rg11b10f_u` |
| `R64Uint` | `s_ro_wo` | `atomic_64` |
| `Rg32Uint`, `Rg32Sint`, `Rg32Float` | `s_ro_wo` | `all_flags` |
| `Rgba16Uint`, `Rgba16Sint` | `msaa | s_ro_wo` | `all_flags` |
| `Rgba16Float` | `msaa_resolve | s_ro_wo` | `all_flags` |
| `Rgba32Uint`, `Rgba32Sint`, `Rgba32Float` | `s_ro_wo` | `all_flags` |
| `Stencil8`, `Depth16Unorm`, `Depth24Plus`, `Depth24PlusStencil8`, `Depth32Float`, `Depth32FloatStencil8` | `msaa` | `attachment` |
| `NV12` | `none` | `attachment` |
| `P010` | `none` | `basic` |
| `R16Unorm`, `R16Snorm`, `Rg16Unorm`, `Rg16Snorm`, `Rgba16Unorm`, `Rgba16Snorm` | `msaa | s_ro_wo` | `storage` |
| `Rgb9e5Ufloat` | `none` | `basic` |
| all BCn, ETC2, EAC, ASTC | `none` | `basic` |

After the table (`T-format:1057-1072`):

- `FILTERABLE` is set iff `sample_type(None, Some(device_features))`
  equals `Float { filterable: true }`.
- `BLENDABLE` is set iff the non-feature `sample_type(None, None)` is a
  filterable float, or (`FLOAT32_BLENDABLE` && format is `R32Float` /
  `Rg32Float` / `Rgba32Float`).
- `STORAGE_ATOMIC` flag is set iff `allowed_usages` contains `STORAGE_ATOMIC`.

Guaranteed MSAA is **only x4** (plus `MULTISAMPLE_RESOLVE` where
`msaa_resolve` is shown). `MULTISAMPLE_X2`, `_X8`, `_X16` are never guaranteed;
adapter-specific features may set them. `supported_sample_counts()` always
uses the fixed list `[1, 2, 4, 8, 16]` (`T-format:2008-2014`);
`sample_count_supported(count)` (`T-format:1993-2004`) returns true for 1
always, and for 2/4/8/16 only if the corresponding flag is present; it returns
**false for 32 and for any other value**.

`TextureFormatFeatureFlags` bit meanings are at `T-format:1955-1985` (the port
mirrors them in `src/flags.rs`).

## 5. `conv::check_texture_dimension_size` (`C-conv:216-266`)

Signature: `(dimension, Extent3d, sample_size: u32, limits: &Limits) ->
Result<(), TextureDimensionError>`. The parameter named `sample_size` in
upstream is the texture's `sample_count`.

Ordered algorithm:

1. Choose `(extent_limits, sample_limit)` (`C-conv:229-247`):
   - `D1`: limits `[max_texture_dimension_1d, 1, 1]`, `sample_limit = 1`
   - `D2`: limits `[max_texture_dimension_2d, max_texture_dimension_2d,
     max_texture_array_layers]`, `sample_limit = 32`
   - `D3`: limits `[max_texture_dimension_3d, max_texture_dimension_3d,
     max_texture_dimension_3d]`, `sample_limit = 1`
2. For `(dim, given, limit)` in **X, Y, Z order** (`C-conv:249-260`):
   - `given == 0` -> `TextureDimensionError::Zero(dim)`
   - `given > limit` -> `TextureDimensionError::LimitExceeded { dim, given, limit }`
   Zero is checked before the limit for each axis. The loop stops at the first
   failing axis, so (for example) `D1 (0, 0, 1)` reports `Zero(X)`; `D1 (8, 2, 1)`
   reports `LimitExceeded{Y, 2, 1}` (not a sample error).
3. Only after all three extents pass: if `sample_count == 0 ||
   sample_count > sample_limit || !sample_count.is_power_of_two()` ->
   `TextureDimensionError::InvalidSampleCount(sample_count)` (`C-conv:261-263`).
   - D1/D3 `sample_limit == 1`: `sample_count` must be exactly 1.
   - D2 allows powers of two up to 32: 1, 2, 4, 8, 16, 32. Non-powers of two
     (3, 6, 0) and values > 32 are rejected here.
   - Note 32 passes this function for D2 but is subsequently rejected by
     `TextureFormatFeatureFlags::sample_count_supported` (§4.6, §6.12), because
     the flag vocabulary stops at 16.

There are **no** format checks in this function: compressed block alignment,
depth/texture dimension compatibility, mip counts, and format sample support
all live in `validate_texture_descriptor_inner`. The only sample-count checks
here are the basic range/power-of-two ones; `sample_count > 1` has a second,
ordered set of checks in the descriptor validator (§6.12). The comment at
`C-conv:205-215` says this explicitly.

In the port this is `validate_texture_dimension_size`; errors are wrapped by
`validate_texture_descriptor` into `CreateTextureError::InvalidDimension`.
Step 2 ordering and the zero-before-limit rule must be preserved.

## 6. `Device::validate_texture_descriptor_inner` (`C-device:1854-2173`)

`Device::validate_texture_descriptor` (`C-device:1840-1846`) is just this
function returning `()`. `create_texture_inner` (`C-device:2193-2276`) calls it,
then maps usages and creates the HAL texture; it adds no further validation.
The port's `validate_texture_descriptor` implements the same 13 stages below.

### 6.1 Ordered checks

1. **Device validity** — `self.check_is_valid()?` (`C-device:1863`).
   *Port: omitted; assume valid.*
2. **Usage validity** — `desc.usage.is_empty() ||
   desc.usage.contains_unknown_bits()` ->
   `CreateTextureError::InvalidUsage(desc.usage)` (`C-device:1865-1867`).
3. **Dimension extents and sample count** —
   `conv::check_texture_dimension_size(desc.dimension, desc.size,
   desc.sample_count, &self.limits)?`, wrapped by `?` into
   `CreateTextureError::InvalidDimension` (`C-device:1869-1874`; see §5).
4. **Non-2D: depth and transient** (`C-device:1876-1894`), in this order:
   - if `desc.dimension != D2` and `desc.format.is_depth_stencil_format()` ->
     `InvalidDepthDimension(desc.dimension, desc.format)`;
   - if `desc.dimension != D2` and usage contains `TRANSIENT_ATTACHMENT` ->
     `InvalidDimensionUsages(TRANSIENT_ATTACHMENT, desc.dimension)`.
5. **D1 only: compressed and render-attachment restrictions**
   (`C-device:1896-1914`), i.e. `dimension != D2 && dimension != D3`:
   - if `format.is_compressed()` -> `InvalidCompressedDimension(D1, format)`;
   - if usage contains `RENDER_ATTACHMENT` ->
     `InvalidDimensionUsages(RENDER_ATTACHMENT, D1)`.
6. **Compressed formats** (`C-device:1916-1954`), if
   `format.is_compressed()` (NV12/P010 are excluded by `is_compressed`):
   - `width % block_width != 0` ->
     `InvalidDimension(NotMultipleOfBlockWidth { width, block_width, format })`;
   - `height % block_height != 0` ->
     `InvalidDimension(NotMultipleOfBlockHeight { height, block_height, format })`;
   - if `dimension == D3`:
     - `format.is_bcn()` -> require `TEXTURE_COMPRESSION_BC_SLICED_3D`, else
       `MissingFeatures(format, error)`;
     - else if `format.is_astc()` -> require
       `TEXTURE_COMPRESSION_ASTC_SLICED_3D`, else `MissingFeatures`;
     - else (ETC2/EAC 3D) -> `InvalidCompressedDimension(D3, format)`.
   - Note the order: width, then height, then (for D3) feature/format check.
7. **Mip level count** (`C-device:1956-1963`):
   ```text
   mips = desc.mip_level_count
   max_levels_allowed = min(desc.size.max_mips(desc.dimension), MAX_MIP_LEVELS)
   if mips == 0 || mips > max_levels_allowed:
       InvalidMipLevelCount { requested: mips, maximum: max_levels_allowed }
   ```
   `MAX_MIP_LEVELS = 16`. The `minimum` reported can be 0 if `max_mips` is 0,
   but that path is unreachable with nonzero extents (step 3 would have
   failed first). Note `mips == 0` is always invalid even for a 1x1 texture.
8. **Width/height multiple requirement** (`C-device:1965-1995`):
   ```text
   (width_multiple, height_multiple) = format.size_multiple_requirement()
   if format.is_multi_planar_format():
       shift = desc.mip_level_count.saturating_sub(1)
       width_multiple  <<= shift
       height_multiple <<= shift
   if width  % width_multiple  != 0: InvalidDimension(WidthNotMultipleOf { width, multiple, format })
   if height % height_multiple != 0: InvalidDimension(HeightNotMultipleOf { height, multiple, format })
   ```
   **Multi-planar mip-multiple shift:** for NV12/P010 the base requirement is
   `(2,2)`, so with `mip_level_count = m` the required multiple is
   `2 << (m-1) == 2^m` for both width and height (the shift is applied even
   for 1D/D3? NV12/P010 can only be D2 because depth formats? no: D1 is
   rejected earlier only if compressed; NV12 `is_compressed` false, so D1 NV12
   passes step 4/5 and gets this check; D3 NV12 also passes since not
   compressed. Upstream's `TODO` at `C-device:1968-1974` notes this is a
   conservative restriction for mipmapped multi-planar formats.) Examples:
   NV12 `4x4`, mips 2 -> multiple 4, OK; NV12 `2x2`, mips 2 -> width
   `WidthNotMultipleOf { width: 2, multiple: 4, format: NV12 }`; NV12
   `1920x1080`, mips 4 -> multiple 16, `1080 % 16 == 8` ->
   `HeightNotMultipleOf { height: 1080, multiple: 16, format: NV12 }`.
   For non-multi-planar formats this is `block_dimensions()` (redundant with
   step 6 for compressed formats, always passes for uncompressed).
   Because step 7 bounds `mip_level_count` by `MAX_MIP_LEVELS = 16`, the shift
   is at most 15 and the `<<` cannot exceed u32 shift range; `2 << 15 = 65536`.
9. **Transient attachment rules** (`C-device:1997-2023`), if usage contains
   `TRANSIENT_ATTACHMENT` — exactness is the point:
   - usage must equal exactly
     `TRANSIENT_ATTACHMENT | RENDER_ATTACHMENT` (no more, no fewer bits) ->
     else `InvalidTransientTextureUsage(desc.usage)`;
   - `mip_level_count != 1` -> `InvalidTransientTextureMipLevelCount(mips)`;
   - `size.depth_or_array_layers != 1` ->
     `InvalidTransientTextureLayerCount(depth_or_array_layers)`;
   - `!view_formats.is_empty()` -> `InvalidTransientTextureViewFormats`.
   The dimension restriction for transient textures (must be D2) was already
   enforced in step 4. Transient usages must also be allowed by the format's
   `allowed_usages` later (step 13); for `attachment` formats that is covered.
10. **Format features** (`C-device:2025-2027`):
    `describe_format_features(desc.format)` ->
    `CreateTextureError::MissingFeatures(desc.format, error)` on feature lookup
    failure. As discussed in §2.3, this first requires
    `format.required_features()` and then returns either adapter-specific or
    guaranteed features; the port instead takes `format_features` in its
    context but must still run a required-features check (the port's step 9
    below does the missing-feature check explicitly).
11. **Multi-planar plane features** (`C-device:2029-2036`), if
    `format.planes() == Some(n)`:
    for plane in `0..n`:
    - `aspect = TextureAspect::from_plane(plane).unwrap()` (`Plane0`, `Plane1`)
    - `plane_format = format.aspect_specific_format(aspect).unwrap()`
    - `require_features(plane_format.required_features())`, mapped to
      `MissingFeatures(desc.format, error)`.
    E.g. P010 plane0 `R16Unorm` / plane1 `Rg16Unorm` require
    `TEXTURE_FORMAT_16BIT_NORM` (in addition to P010's own
    `TEXTURE_FORMAT_P010`).
12. **`sample_count > 1` rules** (`C-device:2038-2095`), in this exact order
    (note the 32-vs-16 sample count nuance from §4.6):
    a. `mip_level_count != 1` -> `InvalidMipLevelCount {
       requested: mip_level_count, maximum: 1 }`;
    b. `size.depth_or_array_layers != 1 && !features.contains(MULTISAMPLE_ARRAY)`
       -> `InvalidDimension(MultisampledDepthOrArrayLayer(layer_count))`;
    c. usage contains `STORAGE_BINDING` -> `InvalidMultisampledStorageBinding`;
    d. `!usage.contains(RENDER_ATTACHMENT)` -> `MultisampledNotRenderAttachment`;
    e. none of `MULTISAMPLE_X2 | _X4 | _X8 | _X16` in
       `format_features.flags` -> `InvalidMultisampledFormat(desc.format)`;
    f. `!format_features.flags.sample_count_supported(desc.sample_count)` ->
       `InvalidSampleCount(desc.sample_count, desc.format, guaranteed_counts,
       adapter_counts)` (port: `InvalidSampleCount(sample_count, format)`).
    Notes:
    - Step (a) runs even though step 7 already accepted a multi-mip count for
      a non-multisampled texture; with `sample_count > 1` the maximum is 1.
    - Step (b) uses `Features::MULTISAMPLE_ARRAY` (not a downlevel flag).
    - Step (e) fires before (f): a format with no MSAA bits reports
      `InvalidMultisampledFormat` even for `sample_count == 2`.
    - Supported counts per `sample_count_supported` are only 1/2/4/8/16, so
      `sample_count == 32` always fails (f), while 3/6/etc. already failed in
      step 3's power-of-two check.
    - For `sample_count == 1` none of these checks run (including no
      requirement for `RENDER_ATTACHMENT` or MSAA flags).
13. **Allowed usages** (`C-device:2097-2110`):
    ```text
    missing = desc.usage - format_features.allowed_usages
    if !missing.is_empty():
        wgpu_allowed = format.guaranteed_format_features(device_features).allowed_usages
        wgpu_missing = desc.usage - wgpu_allowed
        InvalidFormatUsages(missing, desc.format, wgpu_missing.is_empty())
    ```
    The bool (upstream) says "this is not merely a downlevel/adaptor
    restriction: the guaranteed WebGPU features also disallow it". The port
    omits the bool and returns `InvalidFormatUsages(missing, format)`. Use
    `format_features.allowed_usages` from the supplied context (guaranteed
    table in §4.6 for the WebGPU baseline).
14. **View formats** (`C-device:2112-2126`), loop in the order of
    `desc.view_formats`:
    for each `format`:
    - `require_features(format.required_features())` -> if missing,
      `MissingFeatures(*format, error)` (note: the *view* format is reported
      here, unlike the plane-feature error which uses `desc.format`);
    - if `desc.format == *format`: `continue` (always allowed, not added to
      `hal_view_formats`, and does not trigger the downlevel requirement);
    - if `desc.format.remove_srgb_suffix() != format.remove_srgb_suffix()` ->
      `InvalidViewFormat(*format, desc.format)`;
    - else push `*format` into `hal_view_formats`.
    After the loop, if `hal_view_formats` is nonempty ->
    `require_downlevel_flags(DownlevelFlags::VIEW_FORMATS)`, mapped to
    `MissingDownlevelFlags` (`C-device:2124-2126`).
    Subtleties:
    - **sRGB compatibility only**: `Rgba8Unorm` texture with
      `Rgba8UnormSrgb` view is allowed; `Rgba8Unorm` with `Bgra8Unorm` is
      `InvalidViewFormat`; `Bc1RgbaUnorm` with `Bc1RgbaUnormSrgb` allowed;
      different ASTC blocks are not compatible even if both channel types make
      the suffix comparison equal? They do not: `Astc{B4x4, UnormSrgb}` removes
      to `Astc{B4x4, Unorm}`, not `Astc{B8x8, Unorm}`.
    - The feature check for a view format runs **before** the sRGB check; e.g.
      `Rgba8Unorm` texture with `Bc1RgbaUnorm` view format and BC features
      missing reports `MissingFeatures(Bc1RgbaUnorm, ...)`, not
      `InvalidViewFormat`.
    - The `VIEW_FORMATS` downlevel requirement only fires when at least one
      declared format differs from the texture format (a list containing only
      copies of the base format needs no flag; duplicates are not rejected by
      this loop).
    - `view_formats` empty is a valid input and requires no downlevel flag.
15. **`texture_binding_view_dimension` cube-layer checks**
    (`C-device:2128-2170`), only if
    `!downlevel.flags.contains(ARBITRARY_BINDING_VIEW_DIMENSIONS)` and
    `desc.texture_binding_view_dimension == Some(dim)`:
    - `D2` -> `size.depth_or_array_layers != 1` ->
      `InvalidTextureBindingViewDimension(InvalidLayerCount { dimension: D2,
      required: 1, actual })`;
    - `Cube` -> `size.depth_or_array_layers != 6` ->
      `InvalidLayerCount { dimension: Cube, required: 6, actual }`;
    - `CubeArray` -> first `require_downlevel_flags(CUBE_ARRAY_TEXTURES)` (else
      `MissingDownlevelFlags`), then if layer count `% 6 != 0` ->
      `InvalidCubeArrayLayerCount(actual)`;
    - all other values (`D1`, `D2Array`, `D3`) are not restricted here.
    This is the **only** descriptor-time check on the field. There is no check
    that the requested binding view dimension is compatible with the texture's
    `dimension` or with `default_view_dimension`; e.g. a 2D texture may state
    `Some(D3)` and pass descriptor validation. It then cannot have a matching
    view created/bound (view creation checks dimension compatibility, and bind
    time requires view dimension == resolved binding view dimension), but that
    failure happens later.
    If `ARBITRARY_BINDING_VIEW_DIMENSIONS` is present, the field is ignored
    entirely at descriptor time and at binding time
    (`resolve_texture_binding_view_dimension` returns `None`,
    `C-device:2175-2191`).

Return value on success is `(format_features, hal_view_formats)`; only the
verdict matters to the pure port. The `view_formats` field is stored on the
texture so `create_view` can check membership (§6.3).

### 6.2 Ordering consequences (pin these in tests)

For a descriptor that is invalid in several ways, the first error is:

```text
InvalidUsage (empty/unknown)
> InvalidDimension(Zero / LimitExceeded / InvalidSampleCount-from-conv)
> InvalidDepthDimension / InvalidDimensionUsages(TRANSIENT)
> InvalidCompressedDimension / InvalidDimensionUsages(RENDER_ATTACHMENT)
> NotMultipleOfBlockWidth > NotMultipleOfBlockHeight > sliced-3D feature/format
> InvalidMipLevelCount (0 or > min(max_mips,16))
> WidthNotMultipleOf > HeightNotMultipleOf
> transient exact usage > transient mips > transient layers > transient view formats
> MissingFeatures(format) / plane MissingFeatures
> sample_count>1: mips(>1) > layers > storage usage > render usage > no MSAA flags > unsupported count
> InvalidFormatUsages
> view format MissingFeatures > InvalidViewFormat > MissingDownlevelFlags(VIEW_FORMATS)
> InvalidTextureBindingViewDimension
```

Notable consequences:

- A 1D depth texture (`Depth32Float`, D1) reports `InvalidDepthDimension` after
  the dimension checks, before any compressed/usage checks.
- A D1 compressed texture with `RENDER_ATTACHMENT` reports
  `InvalidCompressedDimension` first (step 5 order: compressed before
  render-attachment).
- A D1 texture with `TRANSIENT_ATTACHMENT` and a depth format reports
  `InvalidDepthDimension` (step 4 order: depth before transient).
- A compressed D2 texture with bad width and bad mip count reports the
  `NotMultipleOfBlockWidth` error first.
- A bad mip count is reported before size-multiple, transient, feature,
  sample-count and usage errors.
- Transient usage errors are reported before missing feature errors and
  before allowed-usage errors.
- Missing format features (e.g. BC without feature) are reported before the
  `sample_count > 1` checks and before `InvalidFormatUsages`.
- The `sample_count > 1` block is before `InvalidFormatUsages`, so a
  multisampled `Rgba8UnormSrgb` with invalid `STORAGE_BINDING` usage may report
  `InvalidMultisampledStorageBinding` (if sample>1) before
  `InvalidFormatUsages`. With sample=1 it instead reaches
  `InvalidFormatUsages(STORAGE_BINDING, Rgba8UnormSrgb)`.
- View-format validation is after allowed-usage validation.

### 6.3 View creation: `VIEW_FORMATS` membership and sRGB checks (`C-resource:2108-2479`)

The descriptor declares allowed view formats; when a view is actually created,
`Texture::create_view_inner` enforces membership. This is the second half of
the "view format sRGB-compat and VIEW_FORMATS requirement" rule. Relevant
ordered checks:

- Resolve defaults (`C-resource:2124-2156`):
  - `format = desc.format.unwrap_or_else(|| texture.format.aspect_specific_format(aspect).unwrap_or(texture.format))`;
  - `dimension = desc.dimension.unwrap_or_else(default_view_dimension)`;
  - `mip_level_count = desc.mip_level_count.unwrap_or(mip_count - base_mip_level)`
    (saturating);
  - `array_layer_count = desc.array_layer_count.unwrap_or(match dimension {
    D1|D2|D3 => 1, Cube => 6, D2Array|CubeArray => array_layer_count -
    base_array_layer (saturating) })`.
- Resolve usage: default is full texture usage; explicitly supplied usage must
  be a subset of texture usage (`InvalidTextureViewUsage`); a transient
  texture's view must have exactly the same usage
  (`InvalidTransientTextureViewUsage`) (`C-resource:2158-2183`).
- Format feature checks for the resolved view format (`C-resource:2185-2201`):
  renderable usage requires `allowed_usages` contain `RENDER_ATTACHMENT`, etc.
  (adapter-dependent; can be omitted with supplied format features).
- Aspect validity (`C-resource:2205-2211`): `hal::FormatAspects::new(texture
  format, aspect)` empty -> `InvalidAspect`.
- `aspect == All` on a multi-planar format -> `MultiplanarFullTexture`
  (`C-resource:2213-2218`).
- **View format membership** (`C-resource:2220-2248`):
  - if `aspect == All`: `resolved_format != texture.format` and
    `!texture.view_formats.contains(resolved_format)` ->
    `FormatReinterpretation { texture, view }`;
    otherwise (equal format) allowed.
  - if `aspect != All`: the requested format must equal
    `texture.format.aspect_specific_format(aspect)`; otherwise
    `WrongAspectReinterpretation { texture, aspect, aspect_format,
    requested_format }`.
- Multisampled dimensions (`C-resource:2249-2263`): non-D2 views on
  multisampled textures are rejected unless `D2Array` and `MULTISAMPLE_ARRAY`
  is enabled.
- View dimension compatibility (`C-resource:2265-2271`):
  `texture.dimension != resolved_dimension.compatible_texture_dimension()` ->
  `InvalidTextureViewDimension` (D2 covers D2/D2Array/Cube/CubeArray).
- Layer counts (`C-resource:2273-2297`): D1/D2/D3 require count 1; Cube
  requires 6; CubeArray requires a multiple of 6.
- Cube size (`C-resource:2299-2306`): Cube/CubeArray views require
  `texture.size.width == texture.size.height`.
- Mip count nonzero/in bounds (`C-resource:2308-2324`) and zero/too many layer
  counts (`C-resource:2326-2342`).
- Render-attachment views have further restrictions (`C-resource:2344-2388`):
  usage, dimension in `{D2,D2Array,D3}`, one mip level, one array layer unless
  `MULTIVIEW`, aspects must be all aspects of the texture (unless
  multi-planar), identity swizzle.

The pure port's phase-0 `src/texture.rs` does not port view creation; the
descriptor validation and the rules above are the authoritative reference for
when that surface is added. The important split: `sRGB-compat` is checked at
texture creation for declared `view_formats`; **membership** against those
declared formats is checked at view creation (`FormatReinterpretation`).

### 6.4 Binding-time check of `texture_binding_view_dimension`

`resolve_texture_binding_view_dimension` (`C-device:2175-2191`):
`Some(desc.texture_binding_view_dimension.unwrap_or(default_view_dimension))`
when `ARBITRARY_BINDING_VIEW_DIMENSIONS` is absent; `None` when present.

At bind time, in `texture_use_parameters` (`C-device:4171-4354`):

- For `BindingType::Texture`, after multisample and sample-type checks, the
  layout's `view_dimension` must equal `view.desc.dimension`
  (`InvalidTextureDimension`); then if the texture has a resolved binding view
  dimension, it must equal `view.desc.dimension` (`C-device:4238-4248`) or
  `InvalidTextureBindingViewDimension { binding, view_dimension,
  texture_binding_view_dimension }`. Then `view.check_usage(TEXTURE_BINDING)`.
- For `BindingType::StorageTexture`, the same texture-binding-view-dimension
  check comes after format and view-dimension checks and before mip-count,
  swizzle, usage checks (`C-device:4259-4312`).
- `CreateBindGroupError::InvalidTextureBindingViewDimension` is distinct from
  `CreateTextureError::InvalidTextureBindingViewDimension` (descriptor-time).

## 7. Buffer creation checks (`Device::create_buffer_inner`, `C-device:1262-1526`)

`Device::create_buffer` (`C-device:1528-1556`) calls `create_buffer_inner`,
logs on error, and substitutes an invalid buffer. The pure port validates the
descriptor only.

### 7.1 Ordered checks

1. **Device valid** (`C-device:1266`). *Port: omitted.*
2. **Max buffer size** (`C-device:1268-1273`):
   `desc.size > limits.max_buffer_size` -> `CreateBufferError::MaxBufferSize {
   requested: desc.size, maximum: limits.max_buffer_size }`.
   The comparison is strict `>`: `size == max_buffer_size` is accepted. This
   check is first, so a buffer that is both too large and has an invalid usage
   reports `MaxBufferSize`.
3. **Acceleration-structure input feature** (`C-device:1275-1280`): if
   `usage.intersects(BLAS_INPUT | TLAS_INPUT)` then
   `self.require_acceleration_structures()?`. This is a feature/downlevel query
   (error is `MissingFeatures` variant; helper not in the downloaded snapshot).
   Upstream's `require_acceleration_structures` accepts either
   `EXPERIMENTAL_RAY_QUERY` or `EXPERIMENTAL_RAY_TRACING_PIPELINES`; the port
   tests `Features::ACCELERATION_STRUCTURES_ANY` (their union) and, when
   neither is set, returns `MissingFeatures(features.missing(
   ACCELERATION_STRUCTURES_ANY))` (both missing bits). An input buffer with
   either feature enabled passes this check.
4. **Restricted index-buffer combinations** (`C-device:1282-1291`): if
   `usage.contains(INDEX) && usage.intersects(VERTEX | UNIFORM | INDIRECT |
   STORAGE)` then require `DownlevelFlags::UNRESTRICTED_INDEX_BUFFER` (else
   `MissingDownlevelFlags`). Copy usages (`COPY_SRC`, `COPY_DST`) are not in
   the forbidden set, so `INDEX | COPY_DST` does not trigger this check.
5. **Usage validity** (`C-device:1293-1295`): `usage.is_empty() ||
   contains_unknown_bits()` -> `InvalidUsage(desc.usage)`.
   Note checks 3 and 4 happen before this: e.g. `INDEX | STORAGE` without the
   downlevel flag reports `MissingDownlevelFlags` even if another unknown bit
   is also present; `BLAS_INPUT` without the feature reports `MissingFeatures`
   before `InvalidUsage`.
6. **Mapping-usage combinations** (`C-device:1297-1309`), only when
   `!features.contains(MAPPABLE_PRIMARY_BUFFERS)`:
   ```text
   write_mismatch = usage.contains(MAP_WRITE) && !(MAP_WRITE | COPY_SRC).contains(usage)
   read_mismatch  = usage.contains(MAP_READ)  && !(MAP_READ  | COPY_DST).contains(usage)
   if write_mismatch || read_mismatch: UsageMismatch(desc.usage)
   ```
   So `MAP_WRITE` alone or with `COPY_SRC` is allowed; `MAP_READ` alone or with
   `COPY_DST` is allowed; `MAP_WRITE | MAP_READ`, `MAP_READ | COPY_SRC`,
   `MAP_WRITE | STORAGE`, etc. are `UsageMismatch`. With
   `MAPPABLE_PRIMARY_BUFFERS`, all combinations pass this check.
7. **Internal usage mapping** (`C-device:1311-1322`): `map_buffer_usage`
   (`C-conv:29-80`) maps public usages to internal ones; `STORAGE` maps to
   both `STORAGE_READ_ONLY | STORAGE_READ_WRITE`. Then:
   - `INDIRECT` -> require `DownlevelFlags::INDIRECT_EXECUTION` (else
     `MissingDownlevelFlags`), and add internal
     `STORAGE_READ_ONLY | STORAGE_READ_WRITE` usages;
   - `QUERY_RESOLVE` adds timestamp-normalization internal usages.
   The `INDIRECT_EXECUTION` requirement is a *validation* check and must be
   kept in the port (it is after usage/mapping checks and before
   `mapped_at_creation` alignment); the added internal uses are not.
8. **`mapped_at_creation` alignment** (`C-device:1324-1336`): if
   `desc.mapped_at_creation`:
   - `!desc.size.is_multiple_of(COPY_BUFFER_ALIGNMENT)` (4) ->
     `CreateBufferError::UnalignedSize`;
   - if usage does not contain `MAP_WRITE`, add internal `COPY_DST`.
   Else (not mapped at creation) add internal `COPY_DST` (for zero-init).
   Only sizes are aligned here; normal (non-mapped-at-creation) buffers may
   have any byte-aligned size (the allocator rounds up).
   `size == 0` is a multiple of 4 and is allowed for mapped-at-creation.
   This step is after usage-validity, mapping-combination and indirect checks.
9. **Allocation padding** (`C-device:1356-1367`), not validation but part of
   the observable buffer size for the port helper:
   ```text
   padded_size = if size == 0 { 4 }
                 else if usage.intersects(VERTEX | INDEX) { align_to(size, 4) + 4 }
                 else { align_to(size, 4) }
   tail_start = size & !(COPY_BUFFER_ALIGNMENT - 1)
   ```
   So a zero-size buffer allocates 4 bytes; vertex/index buffers get one extra
   4-byte block after alignment; others round up to 4. `tail_start` rounds the
   tracked initialization range down to a multiple of 4. `padded_buffer_size`
   in `src/buffer.rs` mirrors the allocation-size part (given a raw size and
   usage); it is total and does not validate.

After these checks the HAL buffer is created, bind groups for indirect
validation/timestamp normalization are built, initialization is performed, and
trackers are updated (`C-device:1369-1525`) — all omitted from the pure port.

### 7.2 Buffer usage detail

`map_buffer_usage` (`C-conv:29-80`) is one-to-one with the public `BufferUsages`
bit set (not validation): `MAP_READ`, `MAP_WRITE`, `COPY_SRC`, `COPY_DST`,
`INDEX`, `VERTEX`, `UNIFORM`, `STORAGE` -> read-only+read-write, `INDIRECT`,
`QUERY_RESOLVE`, `BLAS_INPUT`, `TLAS_INPUT`. `map_buffer_usage` does not set
unknown bits; usage validity is checked before it.

## 8. Buffer binding validation

### 8.1 Where it sits

- Layout creation (`C-device:3106-3409`) does not validate a
  `min_binding_size` value; it only records `late_sized_bindings` = binding
  indices whose `BindingType::Buffer` has `min_binding_size: None`
  (`C-device:3379-3391`). Later, pipeline layout creation compares
  late-sized binding sizes against shader requirements
  (`LateMinBufferBindingSizeMismatch`, `C-binding:1934-1944`,
  `C-device:3011-3039`) — this is a pipeline/shader-validation concern outside
  the buffer-binding function and outside the phase-0 port.
- `Device::create_bind_group_inner` (`C-device:3875-4136`) validates entries in
  order. Upstream order:
  1. device valid, layout same-device, layout valid;
  2. descriptor entry count == layout entry count, else
     `BindingsNumMismatch { actual, expected }`;
  3. for each descriptor entry in the given order: look up layout entry
     (`MissingBindingDeclaration(binding)` if absent), dispatch by resource
     type, call `create_buffer_binding` for `Buffer`/`BufferArray`;
  4. after all entries: sort and detect duplicate binding indices ->
     `DuplicateBinding(binding)` (duplicates are *not* checked before per-entry
     validation);
  5. create HAL bind group (omitted).
  `check_array_binding` (`C-device:4138-4169`) runs before the per-element
  bindings for arrays: length/count mismatches (`BindingArrayPartialLengthMismatch`,
  `BindingArrayLengthMismatch`, `BindingArrayZeroLength`, `SingleBindingExpected`).
- The pure port currently exposes only `validate_buffer_binding` for one
  binding (plus `buffer_binding_type_alignment`), taking plain buffer/entry
  data. The surrounding count/duplicate/array checks are not yet ported.

### 8.2 `create_buffer_binding` ordered algorithm (`C-device:3411-3563`)

Inputs: `BufferBinding { buffer, offset, size: Option<BufferAddress> }` (note
upstream core's `size` is `Option<u64>`, so an explicit 0 is representable;
`T-texture`/`wgpu`'s `Option<NonZeroU64>` is a different API layer,
`C-binding:1603-1615`), the layout entry `BindingType::Buffer { ty,
has_dynamic_offset, min_binding_size }`, and the buffer (size, usage, validity).

1. **Binding type**: a non-buffer layout entry here -> `WrongBindingType` with
   expected `"UniformBuffer, StorageBuffer or ReadonlyStorageBuffer"`.
2. **Type-derived constants** (`C-device:3439-3454`):
   - `Uniform`: required public usage `UNIFORM`, internal
     `BufferUses::UNIFORM`, `range_limit = max_uniform_buffer_binding_size`;
   - `Storage { read_only }`: required public usage `STORAGE`, internal
     `STORAGE_READ_ONLY` if read_only else `STORAGE_READ_WRITE`,
     `range_limit = max_storage_buffer_binding_size`.
3. **Offset alignment** (`C-device:3456-3464`) via
   `buffer_binding_type_alignment` (`C-binding:1739-1753`):
   - `Uniform` -> `(min_uniform_buffer_offset_alignment, "min_uniform_buffer_offset_alignment")`;
   - `Storage{..}` -> `(min_storage_buffer_offset_alignment, "min_storage_buffer_offset_alignment")`.
   `!offset.is_multiple_of(align as u64)` ->
   `UnalignedBufferOffset(offset, align_limit_name, align)`.
   **This is checked before buffer validity, same-device, usage and range.**
   A misaligned offset wins over a wrong usage or overrun error.
4. `used.buffers.insert_single(buffer, internal_use)` (state bookkeeping, not a
   check).
5. Buffer validity (`buffer.check_is_valid()`) and same-device
   (`buffer.same_device(self)`): omitted in the pure port.
6. **Required usage** (`C-device:3473`): `buffer.check_usage(pub_usage)` ->
   `CreateBindGroupError::MissingBufferUsage` (upstream
   `MissingBufferUsageError`; port embeds required/provided usage).
   This is before size/range checks: bad usage wins over zero/oversize.
7. **Requested size** (`C-device:3475-3482`):
   - `size: None` -> `None` (means remaining buffer);
   - `size: Some(0)` -> `BindingZeroSize(buffer.error_ident())` (port:
     `CreateBindGroupError::BindingZeroSize`);
   - `size: Some(n)` (n != 0) -> `Some(BufferSize::new(n).unwrap())`.
   Zero-size is rejected **before** range resolution, so
   `offset == buffer_size, size == Some(0)` reports `BindingZeroSize`, not
   `BindingOffsetEqualsSize`.
8. **Resolve the range** (`C-device:3483`; `Buffer::binding` at
   `C-resource:791-806`; `resolve_binding_size` at `C-resource:714-751`):
   - explicit `Some(n)`: `offset.checked_add(n)`; if `Some(end)` and
     `end <= buffer_size` -> `n`; else (overflow or `end > buffer_size`) ->
     `BindingError::BindingRangeTooLarge { buffer, offset, binding_size: n,
     buffer_size }`.
   - explicit `None` (default size, "rest of buffer"):
     `buffer_size.checked_sub(offset)` then `BufferSize::try_from(remaining)`.
     - `offset > buffer_size` -> `BindingOffsetTooLarge { offset, buffer_size }`;
     - `offset == buffer_size` -> remaining 0 -> `BindingOffsetEqualsSize
       { offset, buffer_size }`;
     - `offset < buffer_size` -> effective size = `buffer_size - offset`.
   `BindingError` becomes `CreateBindGroupError::BindingError` via `#[from]`
   (upstream); the port folds fields into `CreateBindGroupError`.
   `bind_size` is the effective binding size.
   **Default size** is therefore: for a valid uniform/storage binding with
   `size: None` and `offset < buffer_size`, exactly `buffer_size - offset`;
   an offset equal to buffer size is an error for uniform/storage bindings
   (unlike vertex/index bindings, where offset==size is legal and zero-size
   is allowed via `resolve_vertex_or_index_binding_range`, `C-resource:760-778`).
9. **Storage size alignment** (`C-device:3486-3493`): if
   `binding_ty` is `Storage { .. }` and
   `bind_size % STORAGE_BINDING_SIZE_ALIGNMENT != 0` (4) ->
   `UnalignedEffectiveBufferBindingSizeForStorage { alignment: 4, size:
   bind_size }`. This happens before the range-limit check and before
   `min_binding_size`; it applies to both read-only and read-write storage.
10. `bind_end = offset + bind_size` (safe since range was validated).
11. **Binding size limit** (`C-device:3497-3503`): `bind_size > range_limit`
    -> `BufferRangeTooLarge { binding, given: bind_size, limit: range_limit }`
    (uniform 64 KiB, storage 128 MiB by default). Before min-size check.
12. **Dynamic binding data** (`C-device:3505-3514`), if
    `has_dynamic_offset`:
    `BindGroupDynamicBindingData { binding_idx, buffer_size,
    binding_range: offset..bind_end, maximum_dynamic_offset: buffer_size -
    bind_end, binding_type }`. (No error here; used by
    `validate_dynamic_bindings`, §8.4.)
13. **Minimum binding size / late-sized binding** (`C-device:3516-3529`):
    - `min_binding_size: Some(min)`: if `min > bind_size` ->
      `BindingSizeTooSmall { buffer, actual: bind_size, min }`;
    - `min_binding_size: None`: record `late_sizes_by_binding[binding] =
      BufferSize::new(bind_size)`; `bind_size == 0` would be
      `BindingZeroSize`, but here it is unreachable because steps 7 and 8
      already reject zero.
14. `assert_eq!(bb.offset % COPY_BUFFER_ALIGNMENT, 0)` (`C-device:3531-3533`):
    an invariant, not a runtime validation (the alignment limit is always a
    multiple of 4 for valid devices). No error.
15. Init tracking (`C-device:3535-3560`, not validation): dynamic bindings
    require the whole buffer initialized (`0..buffer_size`); non-dynamic bindings
    use `visible_size = align_to(bind_size, bounds_check_alignment)`, where
    `bounds_check_alignment` is `alignments.uniform_bounds_check_alignment`
    for uniform and `COPY_BUFFER_ALIGNMENT` (4) for storage
    (`C-binding:1755-1763`); range `offset..offset+visible_size`. Omitted.

### 8.3 Resolution order summary (for tests)

For `validate_buffer_binding` (port) the order is exactly:

```text
offset alignment (per binding type)
> required buffer usage
> explicit size == Some(0) -> BindingZeroSize
> range resolution (explicit: typed add/end <= buffer_size; default: offset > size,
  offset == size, else buffer_size - offset)
> storage effective-size multiple of 4
> bind_size <= max_*_buffer_binding_size
> min_binding_size <= bind_size; late-size zero defensive check
```

`BindingError` upstream variants are `BindingRangeTooLarge`,
`BindingOffsetTooLarge`, `BindingOffsetEqualsSize` (`C-binding:115-148`);
`buffer.binding` first does `self.try_raw(...)` (resource validity is
host state, omitted in the pure port) before `resolve_binding_size`
(`C-resource:791-806`). The port's `validate_buffer_binding` handles explicit
`size == Some(0)` before range resolution and explicitly implements
`BindingOffsetEqualsSize`/`BindingOffsetTooLarge` (upstream obtains
`BindingOffsetEqualsSize` through the non-zero `BufferSize` conversion).

`min_binding_size` upstream is `Option<BufferSize>` = `Option<NonZeroU64>`, so
`Some(0)` is not representable. The port accepts `Option<u64>` and treats
`Some(0)` as a trivially satisfied minimum (not `None`); this is a port-only
extension with no effect on upstream-equivalent inputs.

### 8.4 Dynamic offsets (`BindGroup::validate_dynamic_bindings`, `C-binding:1858-1907`)

Called when binding a group with dynamic offsets (not part of the phase-0
`validate_buffer_binding`, but the rules are an extension of it):

1. `dynamic_binding_info.len() != offsets.len()` ->
   `MismatchedDynamicOffsetCount { bind_group, group, expected, actual }`.
2. For each `(info, offset)` in sorted binding order:
   - alignment uses the same `buffer_binding_type_alignment`:
     `!offset.is_multiple_of(alignment)` -> `UnalignedDynamicBinding
     { bind_group, group, binding, idx, offset, alignment, limit_name }`;
   - `offset > info.maximum_dynamic_offset` -> `DynamicBindingOutOfBounds
     { bind_group, group, binding, idx, offset, buffer_size, binding_range,
     maximum_dynamic_offset }`.
   `maximum_dynamic_offset = buffer_size - (offset + bind_size)` at bind group
   creation (§8.2 step 12). An offset equal to `maximum_dynamic_offset` is
   allowed; only `>` fails. Alignment is checked before the bound check.

## 9. Buffer/texture copy layout and linear data

### 9.1 Types and constants

- `TexelCopyBufferLayout { offset: BufferAddress (u64), bytes_per_row:
  Option<u32>, rows_per_image: Option<u32> }` (`T-texture:1013-1047`); the
  derived `Default`/`ConstDefault` is `offset = 0`, both `Option`s `None`.
- `TexelCopyBufferInfo<B> { buffer, layout }` (`T-texture:1056-1061`).
- `TexelCopyTextureInfo<T> { texture, mip_level: u32, origin: Origin3d, aspect:
  TextureAspect }` (`T-texture:1070-1083`).
- `BufferTextureCopyInfo` (`T-transfers:111-163`) has the 16 fields listed in
  the algorithm below. `offset` is copied from `layout.offset`.
- `BufferTextureCopyInfoError` (`T-transfers:178-196`): `InvalidBytesPerRow`,
  `InvalidRowsPerImage`, `ImageStrideOverflow`, `ImageBytesOverflow(bool)`,
  `ArraySizeOverflow(bool)`. The bool is `false` for overflow in the
  multiplication and `true` for overflow in the addition
  (`T-transfers:185-194`).

### 9.2 `TexelCopyBufferLayout::get_buffer_texture_copy_info` (`T-transfers:18-104`)

Upstream algorithm, in exact order:

1. `copy_width = u64::from(copy_size.width)`,
   `copy_height = u64::from(copy_size.height)`,
   `depth_or_array_layers = u64::from(copy_size.depth_or_array_layers)`.
2. `block_size_bytes = u64::from(format.block_copy_size(Some(aspect)).unwrap())`.
   **Upstream panics** if `block_copy_size` is `None` (non-copyable
   format/aspect; callers are expected to have run
   `validate_texture_copy_src/dst_format` and `validate_texture_buffer_copy`
   first). Port: returns `UnsupportedFormatAspect` instead of panicking.
   `(block_width, block_height) = format.block_dimensions()`.
3. `width_blocks = copy_width.div_ceil(block_width_texels)`,
   `height_blocks = copy_height.div_ceil(block_height_texels)` — ceiling
   division in texel space. **The copy size need not be block-aligned here**;
   e.g. BC1 `7x13` gives `width_blocks = 2`, `height_blocks = 4`. The alignment
   check lives in `validate_linear_texture_data`.
4. `row_bytes_dense = width_blocks * block_size_bytes` (spec `bytesInLastRow`;
   not overflow-checked upstream; safe for u32 bounds because `width_blocks <=
   u32::MAX` and block size is small).
5. `row_stride_bytes`:
   - `bytes_per_row = Some(bpr)`: if `bpr >= row_bytes_dense` -> `bpr`, else
     `InvalidBytesPerRow`;
   - `None` -> `row_bytes_dense`.
6. `image_rows_dense = height_blocks`;
   `image_stride_rows`:
   - `rows_per_image = Some(rpi)`: if `rpi >= image_rows_dense` -> `rpi`, else
     `InvalidRowsPerImage`;
   - `None` -> `image_rows_dense`.
7. `image_bytes_dense` (`T-transfers:51-58`):
   ```text
   if image_rows_dense == 0: image_bytes_dense = 0
   else:
       rows_minus_one = image_rows_dense - 1
       image_bytes_dense = (rows_minus_one * row_stride_bytes) + row_bytes_dense
   ```
   The multiplication overflow -> `ImageBytesOverflow(false)`; the addition
   overflow -> `ImageBytesOverflow(true)`.
8. `image_stride_bytes = row_stride_bytes * image_stride_rows`
   (`T-transfers:65-67`); overflow -> `ImageStrideOverflow`.
   **This is checked even when the copy has depth <= 1 and the image stride
   would never be used** (the code comment at `T-transfers:60-64` says they
   don't handle that gracefully). So a huge `rows_per_image` can cause
   `ImageStrideOverflow` before `bytes_in_copy` is computed, even for a
   single-layer copy.
9. `bytes_in_copy` (`T-transfers:69-77`):
   ```text
   if depth_or_array_layers <= 1:
       bytes_in_copy = depth_or_array_layers * image_bytes_dense
       // depth==0 -> 0; depth==1 -> image_bytes_dense
   else:
       product = (depth_or_array_layers - 1) * image_stride_bytes
       bytes_in_copy = product + image_bytes_dense
       // product overflow -> ArraySizeOverflow(false)
       // addition overflow -> ArraySizeOverflow(true)
   ```
   `bytes_in_copy` includes padding between rows and between images (it uses
   `row_stride_bytes` for all but the last row and `image_stride_bytes` for all
   but the last image) but **not** trailing padding after the last row of the
   last image.
10. Return `BufferTextureCopyInfo` with all fields, including `offset =
    self.offset` (not used for overflow/bounds here; bounds are checked in
    `validate_linear_texture_data`).

**Error precedence inside `get_buffer_texture_copy_info`**: block-copy-size
unwrap (panic) -> `InvalidBytesPerRow` -> `InvalidRowsPerImage` ->
`ImageBytesOverflow(false)` -> `ImageBytesOverflow(true)` ->
`ImageStrideOverflow` -> `ArraySizeOverflow(false)` ->
`ArraySizeOverflow(true)`. Note `image_bytes_dense` is computed and its
overflow checked before `image_stride_bytes`; `ImageStrideOverflow` can fire
even for a single layer; `ArraySizeOverflow` is only for depth > 1, and
`depth == 0` yields `bytes_in_copy = 0` (no underflow, because the `<= 1`
branch is taken).

The raw helper deliberately does **not** enforce:
- block alignment of copy width/height (`UnalignedCopyWidth/Height`),
- `bytes_per_row` being specified for multi-row copies,
- `rows_per_image` being specified for multi-image copies,
- 256-byte `bytes_per_row` alignment,
- buffer offset alignment,
- buffer bounds.
All of those are in `validate_linear_texture_data` and (for the alignment
ones) `validate_texture_buffer_copy` in wgpu-core.

### 9.3 `validate_linear_texture_data` (`C-transfer:265-342`)

Signature: `(layout, format, aspect, buffer_size, buffer_side: CopySide,
copy_size) -> Result<(bytes, stride, is_contiguous), TransferError>`.

Ordered algorithm (after `get_buffer_texture_copy_info`, whose errors first
map `InvalidBytesPerRow`->`TransferError::InvalidBytesPerRow`,
`InvalidRowsPerImage`->`InvalidRowsPerImage`, and all three overflow variants->
`TransferError::SizeOverflow`; `C-transfer:242-252, 297`):

1. **Compute copy info** (`C-transfer:297`). Overflow and bytes-per-row /
   rows-per-image minima are reported here, before width/height alignment and
   before "must be specified" rules. E.g. `bytes_per_row: Some(20)` smaller
   than a dense row reports `InvalidBytesPerRow`, even if `copy_width` is also
   misaligned.
2. **Block alignment** (`C-transfer:299-304`):
   - `!copy_width.is_multiple_of(block_width_texels)` -> `UnalignedCopyWidth`;
   - `!copy_height.is_multiple_of(block_height_texels)` -> `UnalignedCopyHeight`.
3. `requires_multiple_rows = depth_or_array_layers > 1 || height_blocks > 1`
   and `requires_multiple_images = depth_or_array_layers > 1`
   (`C-transfer:306-307`).
4. **`bytes_per_row` must be specified when required** (`C-transfer:313-315`):
   `layout.bytes_per_row.is_none() && requires_multiple_rows` ->
   `UnspecifiedBytesPerRow`. (`height_blocks > 1` is equivalent to copy height
   spanning more than one block row, so e.g. compressed copy height 8 with
   block height 4 requires `bytes_per_row`, even though texel height is 8.)
5. **`rows_per_image` must be specified when required** (`C-transfer:317-319`):
   `layout.rows_per_image.is_none() && requires_multiple_images` ->
   `UnspecifiedRowsPerImage`. A 2D texture copy with `height > 1` and depth 1
   does **not** require `rows_per_image`; only depth > 1 does.
6. **Buffer start** (`C-transfer:321-327`):
   `offset > buffer_size` -> `BufferStartOffsetOverrun { start_offset,
   buffer_size, side: buffer_side }`. `offset == buffer_size` is allowed here
   (a zero-byte copy can start there; a nonzero copy fails the end check next).
7. **Buffer end** (`C-transfer:329-336`):
   `bytes_in_copy > buffer_size - offset` -> `BufferEndOffsetOverrun
   { start_offset, size: bytes_in_copy, buffer_size, side: buffer_side }`.
   (Safe subtraction because step 6 guarantees `offset <= buffer_size`.)
8. `is_contiguous` (`C-transfer:338-339`):
   ```text
   (row_stride_bytes == row_bytes_dense || !requires_multiple_rows)
   && (image_stride_bytes == image_bytes_dense || !requires_multiple_images)
   ```
   True means no padding between rows that are actually used and no padding
   between images that are actually used; used by buffer init tracking. Return
   `(bytes_in_copy, image_stride_bytes, is_contiguous)`.

`CopySide` values: `C-transfer:31-35` (`Source`/`Destination`; port
`Src`/`Dst` with aliases). In the two buffer/texture copy directions the
buffer side is `Source` for `copy_buffer_to_texture` and `Destination` for
`copy_texture_to_buffer` (`C-transfer:1305-1313`, `1425-1433`); texture range
errors get the opposite side in `validate_texture_copy_range` (§10.8).

**`bytes_in_copy` vs `image_stride_bytes` overflow subtlety**: the
`image_stride_bytes` multiplication (`row_stride * rows_per_image`) is
performed and checked *after* `image_bytes_dense` and *before* the
depth/layer loop. It can overflow even when `depth <= 1`, where
`image_stride_bytes` is not added into `bytes_in_copy`. Thus the order of
overflow errors is: `ImageBytesOverflow(false)` -> `ImageBytesOverflow(true)`
-> `ImageStrideOverflow` -> `ArraySizeOverflow(false)` ->
`ArraySizeOverflow(true)`; a huge `rows_per_image` alone may report
`ImageStrideOverflow` for a 2D single-image copy. All overflow variants
collapse to `TransferError::SizeOverflow` at the `validate_linear_texture_data`
boundary, though the port's raw `get_buffer_texture_copy_info` preserves the
distinct error/bool so tests can pin the exact cause.

### 9.4 `validate_texture_buffer_copy` — bytes-per-row/offset alignment (`C-transfer:424-472`)

**Ported** in `src/copy.rs::validate_texture_buffer_copy` (and covered by
`tests/copy_oracle.rs`). This is the upstream check behind "bytes_per_row
alignment only when specified" and buffer-offset alignment. It is called
before `validate_linear_texture_data` in both directions
(`C-transfer:1296-1303`, `1416-1423`) and after
`validate_texture_copy_src/dst_format` and usage checks.

Upstream arguments include `aligned: bool` (always `true` from both copy
directions), `features`, the `desc` (format + sample count),
`texture_copy_view.aspect`, and the `hal::FormatAspects` (`aspect` computed from
format + requested aspect). The port's adapted signature is
`validate_texture_buffer_copy(format, aspect, sample_count, layout, aligned,
features) -> Result<(), TransferError>`; `aspect` single-ness is resolved by
`aspect_is_single(format, aspect)` and non-copyable aspects return
`TransferError::InvalidFormatAspect { format, aspect }` instead of panicking
(`C-transfer:442-446` upstream).

Ordered checks:

1. **Sample count** (`C-transfer:432-436`): `desc.sample_count != 1` ->
   `TransferError::InvalidSampleCount { sample_count }`.
2. **Single aspect** (`C-transfer:438-440`): `!aspect.is_one()` ->
   `CopyAspectNotOne`. (`is_one()` means exactly one aspect bit is set,
   `H-lib:2204-2206`; e.g. `All` on a combined depth-stencil format is two
   aspects and fails; `All` on a normal colour format is just `COLOR` and
   passes; NV12 `All` is PLANE_0|PLANE_1 and fails.)
3. **Block copy size and offset alignment** (`C-transfer:442-455`):
   ```text
   block_copy_size = format.block_copy_size(Some(view.aspect)).expect("non-copyable ...")
   offset_alignment = if format.is_depth_stencil_format() { 4 } else { block_copy_size }
   if aligned && offset % offset_alignment != 0:
       UnalignedBufferOffset(offset)
   ```
   The `.expect` panics if the format/aspect is non-copyable; callers must
   have run the direction-specific format guard first. For depth/stencil
   formats the offset alignment is **4**, regardless of aspect/block size
   (e.g. `Depth16Unorm` block size 2 still requires offset multiple of 4;
   `Stencil8` block size 1 also requires 4). For ordinary formats it is the
   texel block copy size (e.g. BC1 8, RGBA8 4, R8 1). The `aligned` flag can
   disable only this check and the bytes-per-row check (upstream callers pass
   `true`; other callers such as some host paths pass `false`).
4. **`bytes_per_row` alignment — only if `Some`** (`C-transfer:457-469`):
   ```text
   if let Some(bytes_per_row) = layout.bytes_per_row:
       alignment = if features.contains(UNRESTRICTED_BYTES_PER_ROW)
                   { block_copy_size } else { COPY_BYTES_PER_ROW_ALIGNMENT (256) }
       if aligned && bytes_per_row % alignment != 0:
           UnalignedBytesPerRow { bytes_per_row, alignment }
   ```
   - The alignment check is applied **whenever `bytes_per_row` is specified**,
     even if the copy is a single row and the value could have been omitted
     (`C-transfer:409-411`). `bytes_per_row: Some(4)` for Rgba8Unorm 4x1 is
     therefore `UnalignedBytesPerRow { bytes_per_row: 4, alignment: 256 }`,
     whereas `bytes_per_row: None` passes this function (and
     `validate_linear_texture_data` also accepts it for a single row).
   - If omitted, this function does no alignment computation/check; the
     "must be specified for multiple rows" rule is in
     `validate_linear_texture_data` step 4, after copy-info computation and
     width/height alignment.
   - `UNRESTRICTED_BYTES_PER_ROW` lowers the alignment from 256 to the format's
     block copy size (e.g., 4 for Rgba8Unorm, 8 for BC1; still a multiple of 4
     instead of 256). It is feature-gated; if the feature is absent, 256 is
     required. `rows_per_image` has **no** alignment check.
   - The error is `UnalignedBytesPerRow { bytes_per_row: u32, alignment: u32 }`.

In the full copy pipeline this function runs before `validate_linear_texture_data`,
so `UnalignedBufferOffset` / `UnalignedBytesPerRow` take precedence over
`InvalidBytesPerRow`, `UnspecifiedBytesPerRow`, and buffer overrun errors. The
port exposes both functions separately: calling `validate_linear_texture_data`
alone does **not** check offset or row alignment, so tests that model the full
pipeline must call `validate_texture_buffer_copy` first (see
`tests/copy_oracle.rs`). `validate_texture_buffer_copy` checks
`sample_count != 1` before aspect/alignment; `aligned = false` skips only the
offset and bytes-per-row alignment checks, not the sample/aspect/copy-size
checks; `rows_per_image` is ignored by this function (it has no alignment
rule).

### 9.5 `validate_texture_copy_src_format` / `validate_texture_copy_dst_format`

`C-transfer:354-394`; these are the **direction-dependent** depth/stencil copy
guards. They are called before `validate_texture_buffer_copy` and before
`validate_linear_texture_data`:

- `copy_buffer_to_texture`: `validate_texture_copy_dst_format(dst format,
  dst aspect)` at `C-transfer:1294`.
- `copy_texture_to_buffer`: `validate_texture_copy_src_format(src format,
  src aspect)` at `C-transfer:1414`.

Source guard (`C-transfer:360-366`):
- `(Depth24Plus, _)` -> `CopyFromForbiddenTextureFormat(Depth24Plus)`;
- `(Depth24PlusStencil8, DepthOnly)` ->
  `CopyFromForbiddenTextureFormatAspect { format, aspect }`;
- everything else -> `Ok`. In particular `Depth32Float` is allowed as source,
  `Depth32FloatStencil8 + DepthOnly` is allowed as source, and
  `Depth24PlusStencil8 + StencilOnly` is allowed.

Destination guard (`C-transfer:385-393`):
- `(Depth24Plus | Depth32Float, _)` -> `CopyToForbiddenTextureFormat(format)`;
- `(Depth24PlusStencil8 | Depth32FloatStencil8, DepthOnly)` ->
  `CopyToForbiddenTextureFormatAspect { format, aspect }`;
- everything else -> `Ok`. `Depth32FloatStencil8 + DepthOnly` is forbidden as a
  destination but allowed as a source; `Depth32Float` is forbidden as
  destination but allowed as source.

The direction is why these two functions are separate. Combined depth/stencil
formats with `All` pass the format guard but then fail
`validate_texture_buffer_copy`'s `CopyAspectNotOne`; `validate_texture_copy_range`
also checks `hal::FormatAspects::new` non-empty (`InvalidTextureAspect`) and
`validate_texture_copy_src/dst_format` is run only for the direction-specific
forbidden cases. `get_buffer_texture_copy_info`'s `unwrap` precondition means
the guards (and single-aspect check) must be called first in a full pipeline;
a pure port that calls the raw helper directly must handle `None` explicitly
(the current port returns `UnsupportedFormatAspect`).

## 10. Full-copy-pipeline check order and `CopySide`

This section documents the surrounding order so that `CopySide` payloads and
precedence can be pinned. Only §10.1-§10.5 are directly relevant to phase-0
copy validation. `validate_texture_buffer_copy` is ported (§9.4); §10.6
(`validate_texture_copy_range`) and §10.7 (`validate_copy_within_same_texture`)
are upstream functions not yet ported. §10.8 catalogues the `CopySide` payloads
of both the ported buffer overruns and the unported texture range errors.

### 10.1 `copy_buffer_to_buffer` (`C-transfer:1102-1258`)

Ordered:
1. `src_buffer.is_equal(dst_buffer)` -> `SameSourceDestinationBuffer`;
2. `src_buffer.same_device`; tracker/usage `COPY_SRC`; `src_buffer.try_raw`;
   `dst_buffer.same_device`; tracker/usage `COPY_DST`; `dst_buffer.try_raw`
   (host-state parts omitted);
3. source start: `source_offset > src_buffer.size` ->
   `BufferStartOffsetOverrun { side: CopySide::Source }`;
4. default `size = src_buffer.size - source_offset` if `None`;
5. `size % COPY_BUFFER_ALIGNMENT != 0` -> `UnalignedCopySize(size)`;
6. `source_offset % 4 != 0` -> `UnalignedBufferOffset(source_offset)`;
7. `destination_offset % 4 != 0` -> `UnalignedBufferOffset(destination_offset)`;
8. INDEX-usage/downlevel restriction (`C-transfer:1163-1183`);
9. source end: `size > src_buffer.size - source_offset` ->
   `BufferEndOffsetOverrun { side: Source }`; `source_end = source_offset + size`;
10. destination start: `destination_offset > dst_buffer.size` ->
    `BufferStartOffsetOverrun { side: CopySide::Destination }`;
11. destination end: `size > dst_buffer.size - destination_offset` ->
    `BufferEndOffsetOverrun { side: Destination }`;
12. zero-size early return (`C-transfer:1218-1223`);
13. init tracking and HAL copy (omitted).

So buffer overruns carry `Source`/`Destination` according to which buffer is
too small, and both start/end errors for a given side use that side.

### 10.2 `copy_buffer_to_texture` (`C-transfer:1260-1380`)

Ordered:
1. `dst_texture.same_device`, `src_buffer.same_device` (omitted);
2. `validate_texture_copy_range(destination, dst.desc, CopySide::Destination,
   copy_size)` (`C-transfer:1272-1282`) -> texture range errors carry
   `side: Destination` (`TextureOverrun`, `UnsupportedPartialTransfer`);
3. source buffer raw/`COPY_SRC` usage (`MissingBufferUsage`);
4. dst texture raw/`COPY_DST` usage (`MissingTextureUsage`);
5. `validate_texture_copy_dst_format(dst.format, dst.aspect)` (`C-transfer:1294`);
6. `validate_texture_buffer_copy(destination, dst_aspect, dst.desc, source.layout,
   aligned=true, features)` (`C-transfer:1296-1303`) -> sample count, aspect,
   offset/bytes-per-row alignment errors;
7. `validate_linear_texture_data(source.layout, dst.format, dst.aspect,
   src_buffer.size, CopySide::Source, copy_size)` (`C-transfer:1305-1313`) ->
   buffer errors carry `side: Source`;
8. depth/stencil downlevel flag `DEPTH_TEXTURE_AND_BUFFER_COPIES` if
   `dst.format.is_depth_stencil_format()` (`C-transfer:1315-1320`);
9. zero-size early return (`C-transfer:1322-1327`);
10. destination texture init, trackers, barriers, per-layer regions (omitted).
Buffer overruns here are `CopySide::Source`; texture overruns/partials are
`CopySide::Destination`.

### 10.3 `copy_texture_to_buffer` (`C-transfer:1382-1508`)

Ordered:
1. same-device (omitted);
2. `validate_texture_copy_range(source, src.desc, CopySide::Source, copy_size)`
   (`C-transfer:1394-1399`) -> texture range errors carry `side: Source`;
3. source texture raw and `COPY_SRC` usage (`MissingTextureUsage`);
4. redundant explicit mip-level check: `source.mip_level >=
   src.desc.mip_level_count` -> `InvalidMipLevel { requested, count }`
   (`C-transfer:1406-1412`); note range validation already checked mip level
   and would have returned `InvalidTextureMipLevel` first, so this is
   effectively unreachable after step 2;
5. `validate_texture_copy_src_format(src.format, src.aspect)`
   (`C-transfer:1414`);
6. `validate_texture_buffer_copy(source, src_aspect, src.desc,
   destination.layout, aligned=true, features)` (`C-transfer:1416-1423`);
7. `validate_linear_texture_data(destination.layout, src.format, src.aspect,
   dst_buffer.size, CopySide::Destination, copy_size)` (`C-transfer:1425-1433`)
   -> buffer errors carry `side: Destination`;
8. depth/stencil downlevel flag (`C-transfer:1435-1440`);
9. destination buffer raw/`COPY_DST` usage (`MissingBufferUsage`);
10. zero-size early return (`C-transfer:1447-1452`);
11. init/trackers/barriers (omitted).
Texture range errors -> `side: Source`; buffer errors -> `side: Destination`.

### 10.4 `copy_texture_to_texture` (`C-transfer:1510-1734`)

Ordered:
1. same-device (omitted);
2. `validate_texture_copy_range(source, src.desc, CopySide::Source, copy_size)`
   -> `side: Source`;
3. `validate_texture_copy_range(destination, dst.desc,
   CopySide::Destination, copy_size)` -> `side: Destination`;
4. copy-compatibility: compute `copy_format` (per-plane format if aspect is
   `PlaneN`, else `format` and `format.remove_srgb_suffix()`); if
   `src_format_no_srgb != dst_format_no_srgb` ->
   `TextureFormatsNotCopyCompatible { src_format, src_multi_planar,
   dst_format, dst_multi_planar }` (`C-transfer:1553-1588`). Only sRGB-ness may
   differ.
5. if same texture (`Arc::as_ptr` equal): `validate_copy_within_same_texture`
   (`C-transfer:1590-1597`); overlapping same-aspect, same-mip, overlapping
   layer ranges are `InvalidCopyWithinSameTexture`; different aspects,
   non-overlapping layer ranges, or different mip levels are allowed (§10.7).
6. depth/stencil aspect-completeness checks:
   `src.format.is_depth_stencil_format() && src_aspect != all aspects of
   src.format` -> `CopySrcMissingAspects`; same for dst ->
   `CopyDstMissingAspects` (`C-transfer:1599-1610`).
7. `src.sample_count != dst.sample_count` -> `SampleCountNotEqual { src_sample_count,
   dst_sample_count }` (`C-transfer:1612-1618`).
8. source/destination texture raw and usage checks (`MissingTextureUsage`);
9. zero-size early return (`C-transfer:1629-1634`);
10. init/trackers/barriers and HAL copies (omitted).
Note the unusual placement of sample-count equality *after* usage/compat/aspect
checks and before usage checks; `CopySrcMissingAspects`/`CopyDstMissingAspects`
only apply to depth/stencil formats.

### 10.5 Zero-size copies

For all three texture copy directions (and buffer-to-buffer), the check is
`copy_size.width == 0 || copy_size.height == 0 ||
copy_size.depth_or_array_layers == 0`, and it happens **after** all parameter
validation and **before** any side effect. Consequently a zero-size copy can
still produce validation errors from range/origin/alignment/usage/format
checks; only if those all pass does it become `Ok(())` without touching
resources. In the pure port (no side effects) there is no special post-check
behavior; running the full validation and returning its result is equivalent.

### 10.6 `validate_texture_copy_range` (`C-transfer:491-651`) — upstream reference

Not in the current phase-0 port; documented because it produces
`TextureOverrun`/`UnsupportedPartialTransfer` with `CopySide` and supplies the
D1/D2/D3 layer mapping.

Ordered:
1. `hal_aspects = FormatAspects::new(desc.format, view.aspect)`; empty ->
   `InvalidTextureAspect { format, aspect }` (`C-transfer:497-503`).
   `FormatAspects` table is `H-lib:2165-2235`: normal formats -> COLOR; depth
   formats -> DEPTH; Stencil8 -> STENCIL; combined -> DEPTH|STENCIL;
   NV12/P010 -> PLANE_0|PLANE_1.
2. `is_multi_planar_all = format.is_multi_planar_format() && aspect == All`.
   Choose block dims: `format.size_multiple_requirement()` if
   `is_multi_planar_all`, else `format.block_dimensions()`
   (`C-transfer:505-515`). So all-plane copies of NV12/P010 must align to 2x2;
   single-plane copies use 1x1 block dims.
3. `mip_level >= desc.mip_level_count` -> `InvalidTextureMipLevel { level,
   total }` (`C-transfer:517-524`).
4. `extent = desc.plane_size(mip_level,
   aspect.to_plane().or(is_multi_planar_all.then_some(0))).physical_size(format)`
   (`C-transfer:525-531`): for a single plane, coordinates are **plane**
   texels (plane1 chroma is W/2 x H/2); for all-plane copy, plane 0 (luma)
   coordinates; then `physical_size` rounds to block dims. For normal formats
   this is `mip_level_size(mip).physical_size(format)`.
5. `requires_exact_size = format.is_depth_stencil_format() || sample_count > 1`
   (`C-transfer:533-535`).
6. `check_dimension` with `TextureOverrun`/`UnsupportedPartialTransfer`
   (`C-transfer:539-569`): for X, then Y, then Z:
   - if `requires_exact_size && (start_offset != 0 || size != texture_size)` ->
     `UnsupportedPartialTransfer { format, sample_count, start_offset,
     end_offset: start_offset.wrapping_add(size), texture_size, dimension,
     side }` (only X/Y use `requires_exact_size`; Z always `false`);
   - else if `start_offset > texture_size || texture_size - start_offset < size`
     -> `TextureOverrun { start_offset, end_offset: start_offset.wrapping_add(size),
     texture_size, dimension, side, plane }`.
   `end_offset` uses `wrapping_add`; overrun check avoids underflow by testing
   `start_offset > texture_size` first. Order X, Y, Z. A partial copy (origin
   nonzero or size smaller than extent) on X/Y of depth/stencil or multisampled
   is `UnsupportedPartialTransfer`; on Z it is allowed.
7. Alignment checks in order (`C-transfer:593-604`):
   - `origin.x % block_width != 0` -> `UnalignedCopyOriginX`;
   - `origin.y % block_height != 0` -> `UnalignedCopyOriginY`;
   - `copy_size.width % block_width != 0` -> `UnalignedCopyWidth`;
   - `copy_size.height % block_height != 0` -> `UnalignedCopyHeight`.
   These run **after** the overrun/partial checks: e.g. origin.x=1 with
   misaligned size can report overrun first if it overruns.
8. Dimension-dependent layer mapping (`C-transfer:606-643`):
   - D1: `depth = 1`, `array_layer_count = 1`, layers `0..1`, origin_z 0;
   - D2: `depth = 1`, `array_layer_count = copy_size.depth_or_array_layers`,
     layers `origin.z .. origin.z + copy_size.depth_or_array_layers`, origin_z 0;
   - D3: `depth = copy_size.depth_or_array_layers`, `array_layer_count = 1`,
     layers `0..1`, origin_z = view.origin.z.
   `hal_copy_extent = { width: copy_size.width, height: copy_size.height,
   depth }`; `selector = { mips: mip..mip+1, layers }`;
   `hal_base = { origin: {x,y,z: origin_z}, array_layer: layers.start,
   mip_level, aspect: hal_aspects }`.
   A D1 copy always touches one layer; D2 copies subset of array layers with
   depth 1; D3 copies a depth slice range with one array layer.

`validate_texture_buffer_copy` / `validate_linear_texture_data` use `format`
and `aspect` (not `plane_size`); the copy range's extent check is where D2 vs
D3 depth/layer semantics live.

### 10.7 `validate_copy_within_same_texture` (`C-transfer:663-695`)

Only called when source and destination are the same texture. Order:
1. `src_aspects & dst_aspects` empty -> Ok (different aspects may overlap);
2. `src.origin.z >= dst.origin.z + array_layer_count` or
   `dst.origin.z >= src.origin.z + array_layer_count` -> Ok (non-overlapping
   layers);
3. `src.mip_level != dst.mip_level` -> Ok (different mips are disjoint);
4. else `InvalidCopyWithinSameTexture { src_aspects: src.aspect, dst_aspects:
   dst.aspect, src_origin_z, dst_origin_z, array_layer_count }`.
Note: it compares full layer ranges using `array_layer_count` (from source
range validation), and treats any pair of different mip levels as disjoint.

### 10.8 CopySide error catalogue

| Error variant | `CopySide` value | Produced in |
|---|---|---|
| `BufferStartOffsetOverrun { side, start_offset, buffer_size }` | `Source` or `Destination` | `copy_buffer_to_buffer` (source start -> Source; destination start -> Destination); `validate_linear_texture_data` via `buffer_side` (`copy_buffer_to_texture` uses Source; `copy_texture_to_buffer` uses Destination) |
| `BufferEndOffsetOverrun { side, start_offset, size, buffer_size }` | same mapping | `copy_buffer_to_buffer`; `validate_linear_texture_data` |
| `TextureOverrun { side, start_offset, end_offset, texture_size, dimension, plane }` | `Source` or `Destination` | `validate_texture_copy_range` (source range in texture-to-buffer/texture-to-texture uses Source; destination range in buffer-to-texture/texture-to-texture uses Destination) |
| `UnsupportedPartialTransfer { side, format, sample_count, start_offset, end_offset, texture_size, dimension }` | same mapping | `validate_texture_copy_range` |
| `UnalignedCopyWidth/Height`, `UnspecifiedBytesPerRow`, `UnspecifiedRowsPerImage`, `InvalidBytesPerRow`, `InvalidRowsPerImage`, `SizeOverflow` | no side payload | `validate_linear_texture_data` |
| `UnalignedBufferOffset`, `UnalignedBytesPerRow` | no side payload | `validate_texture_buffer_copy` |

Detailed `CopySide` propagation:
- `copy_buffer_to_buffer`: `Source` is the source buffer; `Destination` is the
  destination buffer (`C-transfer:1141-1147`, `1185-1213`).
- `copy_buffer_to_texture`: buffer is the **source** (`CopySide::Source`,
  `C-transfer:1305-1313`); texture is the **destination**
  (`CopySide::Destination` in range validation).
- `copy_texture_to_buffer`: texture is the **source**
  (`CopySide::Source` in range validation); buffer is the **destination**
  (`CopySide::Destination`, `C-transfer:1425-1433`).
- `copy_texture_to_texture`: source texture range uses `CopySide::Source`;
  destination texture range uses `CopySide::Destination`
  (`C-transfer:1527-1538`).

The port's `validate_linear_texture_data` takes `buffer_side: CopySide` and
echoes it in buffer errors; the caller must pass `Src`/`Dst` as above.
`CopySide` errors are only the range/overrun/partial-transfer ones; linear-data
errors other than buffer overrun have no side field.

## 11. Port coverage, gaps, and risks

### 11.1 Covered by the current phase-0 port

- `src/extent.rs`: `Extent3d::{default, physical_size, max_mips, mip_level_size,
  array_layer_count}`.
- `src/format.rs`: all `TextureFormat` variants; `block_dimensions`,
  `block_copy_size`, `size_multiple_requirement`, `is_compressed`, `is_bcn`,
  `is_astc`, `aspect_specific_format`, `is_depth_stencil_format`,
  `is_combined_depth_stencil_format`, `is_multi_planar_format`, `planes`,
  channels/aspects, sRGB helpers, `required_features`,
  `theoretical_memory_footprint`, `subsampling_factors` (totalized),
  `all_formats()`.
- `src/texture.rs`: `validate_texture_dimension_size`,
  `validate_texture_descriptor` (all 13 stages), its error enums and the
  `TextureDescriptor` helpers `default_view_dimension`, `mip_level_size`,
  `theoretical_memory_footprint`.
- `src/buffer.rs`: `validate_buffer_descriptor` (checks 1-8 in §7.1 except
  internal usage/host parts), `padded_buffer_size`.
- `src/binding.rs`: `validate_buffer_binding` (buffer-binding subset of
  `create_buffer_binding`; returns effective size), `buffer_binding_type_alignment`,
  `CreateBindGroupError` subset.
- `src/copy.rs`: `get_buffer_texture_copy_info`,
  `validate_linear_texture_data`, `validate_texture_buffer_copy`,
  `validate_texture_copy_src_format`, `validate_texture_copy_dst_format`,
  `BufferTextureCopyInfo`, `BufferTextureCopyInfoError`, `CopySide`,
  `TransferError` subset (including `InvalidSampleCount`, `CopyAspectNotOne`,
  `UnalignedBufferOffset`, `UnalignedBytesPerRow`).

### 11.2 Not in the phase-0 API (documented for phase 1)

- `Texture::create_view_inner` / `CreateTextureViewError` rules (§6.3),
  including `VIEW_FORMATS` membership, cube size, mip/layer range checks.
- Remaining `create_bind_group_inner` checks: entry count, duplicate binding,
  arrays, binding type dispatch, texture/sampler bindings, dynamic binding
  validation (§8.4), late-sized buffer group comparison.
- `validate_texture_copy_range` / D1/D2/D3 layer mapping / `CopySide` texture
  errors (§10.6) and `validate_copy_within_same_texture` (§10.7). The copy
  module now catches non-block-aligned copy width/height, required
  `bytes_per_row`/`rows_per_image` specification, buffer offset/row alignment,
  and buffer overruns/overflow. It still does **not** model texture range
  overruns, origin block alignment, mip/plane extents, depth-stencil/
  multisampled partial-transfer restrictions, or same-texture overlap. If the
  phase-0 exit criterion ("every upstream validation rule in the selected
  surface has a matching error case") is read to include these, they are a
  real gap; see §11.3.
- texture-to-texture copy-compatibility, sample-count equality and texture
  aspect-completeness checks (`CopySrcMissingAspects` / `CopyDstMissingAspects`)
  from §10.4.
- `Queue::write_texture` path and external-texture copies (not read in the
  snapshot).
- `guaranteed_format_features` as a function: the port accepts
  `TextureFormatFeatures` in context; callers/tests must construct the
  guaranteed baseline from §4.6 when they want WebGPU-default behavior.
  Consequently the port does not itself map format + features to allowed
  usages/flags; the adapter-specific path is not represented.

### 11.3 Ambiguities / implementation risks to review

1. **Copy range / pipeline gap**: `validate_texture_buffer_copy` is now
   ported, but `validate_texture_copy_range` and the surrounding copy-command
   order are not. Callers that run only `validate_texture_buffer_copy` then
   `validate_linear_texture_data` get alignment, layout, and buffer-bound
   verdicts but will not reject a texture origin past the mip extent, a
   partial copy of a depth-stencil or multisampled texture, a non-copyable
   direction-specific format/aspect unless they call the format guards, or a
   same-texture overlap. The port's `validate_texture_buffer_copy` /
   `validate_linear_texture_data` signatures also take a format/aspect instead
   of a texture descriptor; range validation must be added separately if the
   full `copy_buffer_to_texture` / `copy_texture_to_buffer` verdict is a goal
   (see §10.6-§10.8). Tests that call only the two ported functions must not
   claim full-copy-command validation.
2. **`Some(0)` binding size**: upstream core supports explicit zero size and
   reports `BindingZeroSize`; `wgpu`'s public API uses `NonZeroU64` for
   `BufferSize`. The port's `validate_buffer_binding` accepts `Option<u64>`, so
   tests should include `Some(0)` -> `BindingZeroSize` to preserve core
   semantics. Do not accidentally coerce `Some(0)` to `None`.
3. **`min_binding_size: Some(0)`**: upstream cannot express it; port treats it
   as a present zero minimum. Low risk; keep test explicit if desired.
4. **Feature/downlevel split**: `MissingFeatures` and `MissingDownlevelFlags`
   must not be confused. `MULTISAMPLE_ARRAY`, `UNRESTRICTED_BYTES_PER_ROW`,
   `MAPPABLE_PRIMARY_BUFFERS` are features; `VIEW_FORMATS`,
   `ARBITRARY_BINDING_VIEW_DIMENSIONS`, `CUBE_ARRAY_TEXTURES`,
   `UNRESTRICTED_INDEX_BUFFER`, `INDIRECT_EXECUTION` are downlevel flags.
   `CUBE_ARRAY_TEXTURES` is checked only for `CubeArray` binding view
   dimension, not `Cube`; `Cube` has no downlevel requirement.
5. **`TextureFormat::is_compressed` excludes NV12/P010**, so multi-planar
   formats bypass all compressed checks (block multiple, D3 slice features)
   but still go through the width/height multiple check with the `2^mips`
   shift and the plane feature checks.
6. **`sample_count == 32`**: dimension check allows it for D2 (sample_limit
   32), but `sample_count_supported` returns false -> `InvalidSampleCount`.
   Do not "fix" the dimension check to 16 or the format check to accept 32.
7. **`max_mips == 0` for zero extents**, but `check_texture_dimension_size`
   rejects zero before the mip check; keep both functions total and ordered.
8. **`theoretical_memory_footprint` overflow**: upstream `u64` multiplication
   is unchecked; Rattle may trap/wrap differently. Tests should use in-limit
   extents. If port uses checked arithmetic, document the divergence.
9. **`subsampling_factors` totalization**: upstream panics for missing/invalid
   plane on multi-planar formats; the port returns `(1,1)`. No current phase-0
   caller depends on this, but a future copy-range port must not silently
   accept invalid planes because of it.
10. **`validate_texture_descriptor` order vs `format_features`**: the port's
    step 9 checks `required_features` explicitly before plane features; upstream
    folds that into `describe_format_features`. Ensure a missing required
    feature (e.g. BC without `TEXTURE_COMPRESSION_BC`) is reported before
    sample-count/allowed-usage checks; the port's tests should pin that.
11. **`InvalidFormatUsages` bool and `InvalidSampleCount` supported lists** are
    absent in the port; tests should assert the port's variant, not upstream's
    `Display` text.
12. **View format list**: duplicates and self-format entries are accepted;
    `VIEW_FORMATS` is required only when a *distinct* format is declared, and
    the feature check for the view format runs before the sRGB compatibility
    check. These three points are easy to get wrong.
13. **`texture_binding_view_dimension` has no compatibility check** with the
    texture's dimension at descriptor time; only the D2/Cube/CubeArray layer
    counts. Do not add an extra check that would reject upstream-valid
    descriptors; the mismatch is caught at view creation/binding.
14. **`CopySide` spelling**: upstream uses `Source`/`Destination`; the port
    exposes `Src`/`Dst` with aliases. Tests should canonicalize on `Src`/`Dst`
    to avoid ambiguity, while docs keep upstream names.
15. **`validate_linear_texture_data` overflow error collapsing**: raw
    `get_buffer_texture_copy_info` distinguishes `ImageStrideOverflow`,
    `ImageBytesOverflow(bool)`, `ArraySizeOverflow(bool)`, while
    `validate_linear_texture_data` maps them all to `TransferError::SizeOverflow`.
    Tests for the exact cause must call the raw helper; tests for the pipeline
    verdict expect `SizeOverflow`.
