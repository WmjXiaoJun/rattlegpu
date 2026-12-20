# Upstream test vectors — compact gap supplement

> **Phase-1 addendum (2026-12-19):** phase-1 vectors for `Limits` operations,
> `validate_texture_copy_range` and sampler validation now live in
> `tests/limits_oracle.rs`, `tests/copy_range_oracle.rs` and
> `tests/sampler_tests.rs`; see `docs/phase1-review.md`. The phase-0 gap notes
> below for those APIs are superseded.
>
> **Phase-7 addendum (2026-12-20):** emitter and round-trip pipeline tests
> live in `tests/wgsl_emit_tests.rs`, `tests/wgsl_pipeline_tests.rs` and
> `tests/phase7_audit.rs`; the Render Lab gallery covers four live scenes.
>
> **Phase-6 addendum (2026-12-20):** IR/lowering/validator tests live in
> `tests/naga_ir_tests.rs`, `tests/wgsl_lower_tests.rs` and
> `tests/naga_validate_tests.rs`; the independent phase-6 oracle is
> `tests/phase6_audit.rs` (if present).
>
> **Phase-5 addendum (2026-12-20):** WGSL semantics, interface and const-eval
> tests live in `tests/wgsl_semantics_tests.rs`, `tests/wgsl_interface_tests.rs`
> and `tests/wgsl_const_eval_tests.rs`.
>
> **Phase-4 addendum (2026-12-20):** WGSL lexer/parser and pass-query/pipeline
> limit tests live in `tests/wgsl_lexer_tests.rs`, `tests/wgsl_parser_tests.rs`,
> `tests/pass_query_tests.rs`, `tests/pipeline_limits_tests.rs`, extended
> `tests/command_tests.rs`, and `tests/phase4_audit.rs`.
>
> **Phase-3 addendum (2026-12-20):** pipeline-layout, query, command-state and
> attachment-overlap tests live in `tests/pipeline_layout_tests.rs`,
> `tests/query_tests.rs`, `tests/command_tests.rs` and
> `tests/attachment_overlap_tests.rs`.
>
> **Next-batch addendum (2026-12-20):** render-pass, bind-group-resource and
> format-feature tests live in `tests/pass_tests.rs`,
> `tests/bind_group_resource_tests.rs` and `tests/format_features_tests.rs`;
> the independent next-batch oracle is `tests/phase2_audit.rs` (if present).
>
> **Batch-2 addendum (2026-12-19):** texture-view, vertex-layout and
> bind-group/dynamic-offset tests now live in `tests/view_tests.rs`,
> `tests/vertex_tests.rs` and `tests/bind_group_tests.rs`; the independent
> batch-2 oracle is `tests/phase1_batch2_audit.rs`.

Literal, Rust-dialect vectors for the pinned wgpu validation slice
(`cf742e1dc3c66830644fee5e7ce2b97712ecc64a`; source abbreviations in
`docs/upstream-semantics.md` §0).

The main suites already cover the exhaustive matrix, so this file is a
**supplement for easy-to-miss / currently-uncovered cases**, not a duplicate of
the oracles:

| Suite | Already covered |
|---|---|
| `tests/extent_oracle.rs` | every `TextureFormat` × an extent spread; `physical_size`, `max_mips`, `mip_level_size`, levels `0..=32` and `31,32,33,100,u32::MAX`; descriptor helpers/footprint |
| `tests/format_oracle.rs` | all formats incl. all ASTC blocks; block dims/copy size; aspects; sRGB; required features; `subsampling_factors` totalisation |
| `tests/limits_oracle.rs` | `Limits::defaults()` field-by-field |
| `tests/copy_oracle.rs` | upstream `transfers.rs` 1D/2D/3D/compressed literals; differential copy-info matrix; overflow precedence; linear-data matrix; format guards; `validate_texture_buffer_copy` sample/aspect/offset/row alignment |
| `tests/validation_tests.rs` | all 13 texture-descriptor stages and their ordering; MSAA; view formats; binding-view-dimension rules; buffer checks; binding alignment/range/min-size/limits |

Notation: `[U]` = upstream-test source; `[D]` = derived from the cited upstream
code; `[G]` = gap vector (not currently pinned in the suites above; candidate
for `tests/validation_tests.rs` or `tests/copy_oracle.rs`). `[P]` = port
deviation.

## 1. Minimal test-local preamble

```rust
#![allow(dead_code)]
use wgpu_rattle::binding::{BufferBindingType, CreateBindGroupError, validate_buffer_binding};
use wgpu_rattle::buffer::{
    BufferDescriptor, BufferValidationContext, CreateBufferError, validate_buffer_descriptor,
};
use wgpu_rattle::copy::{
    TexelCopyBufferLayout, TransferError, validate_texture_buffer_copy,
};
use wgpu_rattle::extent::{Extent3d, TextureDimension, TextureViewDimension};
use wgpu_rattle::flags::{
    BufferUsages, DownlevelFlags, Features, TextureFormatFeatureFlags as FF,
    TextureUsages as TU,
};
use wgpu_rattle::format::{
    AstcBlock, AstcChannel, TextureAspect as A, TextureFormat as F,
    TextureFormatFeatures,
};
use wgpu_rattle::limits::Limits;
use wgpu_rattle::texture::{
    CreateTextureError, TextureBindingViewDimensionError, TextureDescriptor,
    TextureValidationContext, validate_texture_descriptor,
};

fn ext(w: u32, h: u32, d: u32) -> Extent3d {
    Extent3d { width: w, height: h, depth_or_array_layers: d }
}
fn layout(offset: u64, bpr: Option<u32>, rpi: Option<u32>) -> TexelCopyBufferLayout {
    TexelCopyBufferLayout { offset, bytes_per_row: bpr, rows_per_image: rpi }
}
fn tx(format: F, dimension: TextureDimension, size: Extent3d,
      mips: u32, samples: u32, usage: TU) -> TextureDescriptor {
    TextureDescriptor {
        size, mip_level_count: mips, sample_count: samples, dimension, format, usage,
        texture_binding_view_dimension: None,
    }
}
fn with_bvd(mut d: TextureDescriptor, bvd: TextureViewDimension) -> TextureDescriptor {
    d.texture_binding_view_dimension = Some(bvd);
    d
}
fn bd(size: u64, usage: BufferUsages, mapped_at_creation: bool) -> BufferDescriptor {
    BufferDescriptor { size, usage, mapped_at_creation }
}

// Subset of the guaranteed table (semantics §4.6), enough for the gap vectors.
fn f(allowed: &[TU], flags: &[FF]) -> TextureFormatFeatures {
    let mut a = TU::empty();
    for u in allowed { a = a.union(*u); }
    let mut fl = FF::empty();
    for x in flags { fl = fl.union(*x); }
    TextureFormatFeatures { allowed_usages: a, flags: fl }
}
fn basic_usage() -> TU { TU::COPY_SRC.union(TU::COPY_DST).union(TU::TEXTURE_BINDING) }
fn attachment_usage() -> TU {
    basic_usage().union(TU::RENDER_ATTACHMENT).union(TU::TRANSIENT_ATTACHMENT)
}
fn all_usage() -> TU { attachment_usage().union(TU::STORAGE_BINDING) }
fn guaranteed(fmt: F) -> TextureFormatFeatures {
    match fmt {
        F::Rgba8Unorm => f(
            &[TU::COPY_SRC, TU::COPY_DST, TU::TEXTURE_BINDING,
              TU::RENDER_ATTACHMENT, TU::TRANSIENT_ATTACHMENT, TU::STORAGE_BINDING],
            &[FF::MULTISAMPLE_X4, FF::MULTISAMPLE_RESOLVE,
              FF::STORAGE_READ_ONLY, FF::STORAGE_WRITE_ONLY],
        ),
        F::Rgba8UnormSrgb => f(
            &[TU::COPY_SRC, TU::COPY_DST, TU::TEXTURE_BINDING,
              TU::RENDER_ATTACHMENT, TU::TRANSIENT_ATTACHMENT],
            &[FF::MULTISAMPLE_X4, FF::MULTISAMPLE_RESOLVE],
        ),
        F::Bc1RgbaUnorm | F::NV12 | F::P010 => {
            if fmt == F::NV12 { f(&[attachment_usage()], &[]) }
            else { f(&[basic_usage()], &[]) }
        }
        F::Rgba8Snorm => f(&[basic_usage(), TU::STORAGE_BINDING],
                           &[FF::STORAGE_READ_ONLY, FF::STORAGE_WRITE_ONLY]),
        _ => panic!("gap helper: add guaranteed features for this format"),
    }
}
fn ctx(features: Features, downlevel: DownlevelFlags,
       format_features: TextureFormatFeatures) -> TextureValidationContext {
    TextureValidationContext { limits: Limits::defaults(), features, downlevel, format_features }
}
fn base_ctx(format: F) -> TextureValidationContext {
    let mut features = format.required_features();
    if format == F::P010 {
        features = features.union(Features::TEXTURE_FORMAT_16BIT_NORM);
    }
    ctx(features, DownlevelFlags::VIEW_FORMATS, guaranteed(format))
}
fn bctx(features: Features, downlevel: DownlevelFlags) -> BufferValidationContext {
    BufferValidationContext { limits: Limits::defaults(), features, downlevel }
}
fn tbc(format: F, aspect: A, samples: u32, l: TexelCopyBufferLayout,
       aligned: bool, features: Features) -> Result<(), TransferError> {
    validate_texture_buffer_copy(format, aspect, samples, &l, aligned, features)
}
fn us() -> BufferUsages { BufferUsages::UNIFORM.union(BufferUsages::STORAGE) }
fn bb(size: u64, usage: BufferUsages, offset: u64, len: Option<u64>,
      ty: BufferBindingType, min: Option<u64>, index: u32)
    -> Result<u64, CreateBindGroupError> {
    validate_buffer_binding(size, usage, offset, len, ty, min, &Limits::defaults(), index)
}
```
The `guaranteed` table here only covers the formats used below; extend from
semantics §4.6 if the suite materialises more.

## 2. Upstream literals (provenance; already transcribed in the suites)

Kept literal because the task asks for upstream-backed vectors, but these are
already present in the suites listed above: `tests/extent_oracle.rs`
(`test_max_mips`/`test_physical_size` equivalents),
`tests/copy_oracle.rs::upstream_vector_*`, `tests/format_oracle.rs`.

```rust
// [U] wgpu-types/src/texture.rs:1263-1312 — max_mips
let upstream_max_mips = [
    (ext(240, 1, 1), TextureDimension::D1, 1u32),
    (ext(1, 1, 1), TextureDimension::D2, 1),
    (ext(60, 60, 1), TextureDimension::D2, 6),
    (ext(240, 1, 1000), TextureDimension::D2, 8),
    (ext(16, 30, 60), TextureDimension::D3, 6),
];
// [U] wgpu-types/src/texture.rs:1214-1260 — physical_size
let upstream_physical = [
    (ext(7, 7, 1), F::Bc1RgbaUnormSrgb, ext(8, 8, 1)),
    (ext(8, 8, 1), F::Bc1RgbaUnormSrgb, ext(8, 8, 1)),
    (ext(7, 7, 1), F::Astc { block: AstcBlock::B8x5, channel: AstcChannel::Unorm },
     ext(8, 10, 1)),
];
// [U] transfers.rs:230-464 — `linear_texture_data_{1d,2d_3d,2d_3d_compressed}_copy`
// are transcribed in tests/copy_oracle.rs (§ upsteam_vector_linear_texture_data_*).
```

## 3. Gap vectors: texture / view formats

Type: `(&'static str, TextureDescriptor, &'static [F], TextureValidationContext,
Result<(), CreateTextureError>)`; call
`validate_texture_descriptor(desc, views, &context)`.

```rust
type TVec = (&'static str, TextureDescriptor, &'static [F],
             TextureValidationContext, Result<(), CreateTextureError>);
let gap_texture_vectors: &[TVec] = &[
    // [G] duplicate view_formats are accepted; no dedup and no error.
    ("view-dup-srgb-ok",
     tx(F::Rgba8Unorm, TextureDimension::D2, ext(8, 8, 1), 1, 1, TU::COPY_SRC),
     &[F::Rgba8UnormSrgb, F::Rgba8UnormSrgb], base_ctx(F::Rgba8Unorm), Ok(())),
    // [G] duplicates of the texture format need no VIEW_FORMATS downlevel flag.
    ("view-dup-self-no-downlevel",
     tx(F::Rgba8Unorm, TextureDimension::D2, ext(8, 8, 1), 1, 1, TU::COPY_SRC),
     &[F::Rgba8Unorm, F::Rgba8Unorm],
     ctx(Features::empty(), DownlevelFlags::empty(), guaranteed(F::Rgba8Unorm)),
     Ok(())),
    // [G] duplicate incompatible formats still report InvalidViewFormat.
    ("view-dup-invalid",
     tx(F::Rgba8Unorm, TextureDimension::D2, ext(8, 8, 1), 1, 1, TU::COPY_SRC),
     &[F::Bgra8Unorm, F::Bgra8Unorm], base_ctx(F::Rgba8Unorm),
     Err(CreateTextureError::InvalidViewFormat(F::Bgra8Unorm, F::Rgba8Unorm))),
    // [G] self, sibling, self in one list is accepted.
    ("view-self-sibling-self-ok",
     tx(F::Rgba8Unorm, TextureDimension::D2, ext(8, 8, 1), 1, 1, TU::COPY_SRC),
     &[F::Rgba8Unorm, F::Rgba8UnormSrgb, F::Rgba8Unorm], base_ctx(F::Rgba8Unorm),
     Ok(())),
    // [G] duplicates of a non-self sibling still require VIEW_FORMATS.
    ("view-dup-srgb-needs-view-formats",
     tx(F::Rgba8Unorm, TextureDimension::D2, ext(8, 8, 1), 1, 1, TU::COPY_SRC),
     &[F::Rgba8UnormSrgb, F::Rgba8UnormSrgb],
     ctx(Features::empty(), DownlevelFlags::empty(), guaranteed(F::Rgba8Unorm)),
     Err(CreateTextureError::MissingDownlevelFlags(DownlevelFlags::VIEW_FORMATS))),
    // [G] from an sRGB base, duplicate Unorm views are non-self siblings.
    ("view-dup-sibling-from-srgb-base",
     tx(F::Rgba8UnormSrgb, TextureDimension::D2, ext(8, 8, 1), 1, 1, TU::COPY_SRC),
     &[F::Rgba8Unorm, F::Rgba8Unorm],
     ctx(Features::empty(), DownlevelFlags::empty(), guaranteed(F::Rgba8UnormSrgb)),
     Err(CreateTextureError::MissingDownlevelFlags(DownlevelFlags::VIEW_FORMATS))),
    // [G] view-format required features are checked on every entry, including
    // duplicates, before compatibility (C-device:2113-2122).
    ("view-dup-feature-missing",
     tx(F::Rgba8Unorm, TextureDimension::D2, ext(8, 8, 1), 1, 1, TU::COPY_SRC),
     &[F::Bc1RgbaUnorm, F::Bc1RgbaUnorm], base_ctx(F::Rgba8Unorm),
     Err(CreateTextureError::MissingFeatures(
         F::Bc1RgbaUnorm, Features::TEXTURE_COMPRESSION_BC))),
    // [G] a valid first view does not mask the second entry's missing feature.
    ("view-dup-late-feature-missing",
     tx(F::Rgba8Unorm, TextureDimension::D2, ext(8, 8, 1), 1, 1, TU::COPY_SRC),
     &[F::Rgba8UnormSrgb, F::Bc1RgbaUnorm, F::Bc1RgbaUnorm],
     base_ctx(F::Rgba8Unorm),
     Err(CreateTextureError::MissingFeatures(
         F::Bc1RgbaUnorm, Features::TEXTURE_COMPRESSION_BC))),
];
```

### 3.1 Multi-planar non-2D dimensions `[G]` — `C-device:1896-1954`

`is_compressed()` is false for NV12/P010, so D3 multi-planar passes descriptor
validation. D1 fails only at the width/height multiple rule (height must be 1,
but multi-planar requires 2).

```rust
let gap_multiplanar_vectors: &[TVec] = &[
    ("nv12-d3-passes-descriptor",
     tx(F::NV12, TextureDimension::D3, ext(4, 4, 2), 1, 1, TU::COPY_SRC),
     &[], base_ctx(F::NV12), Ok(())),
    ("p010-d3-passes-descriptor",
     tx(F::P010, TextureDimension::D3, ext(4, 4, 2), 1, 1, TU::COPY_SRC),
     &[], base_ctx(F::P010), Ok(())),
    ("nv12-d1-height-multiple",
     tx(F::NV12, TextureDimension::D1, ext(8, 1, 1), 1, 1, TU::COPY_SRC),
     &[], base_ctx(F::NV12),
     Err(CreateTextureError::InvalidDimension(
         wgpu_rattle::texture::TextureDimensionError::HeightNotMultipleOf {
             height: 1, multiple: 2, format: F::NV12 }))),
];
```

### 3.2 Binding view dimension gaps `[G]` — `C-device:2128-2170`

There is no width==height check at descriptor time (only `create_view` checks
it), and `ARBITRARY_BINDING_VIEW_DIMENSIONS` skips the entire block, including
the CubeArray layer-multiple and CUBE_ARRAY_TEXTURES checks.

```rust
let gap_bvd_vectors: &[TVec] = &[
    // [G] Cube binding view dimension on a non-square texture: descriptor Ok;
    // view creation would reject InvalidCubeTextureViewSize later.
    ("bvd-cube-nonsquare-descriptor-ok",
     with_bvd(tx(F::Rgba8Unorm, TextureDimension::D2, ext(8, 4, 6), 1, 1, TU::COPY_SRC),
              TextureViewDimension::Cube),
     &[], base_ctx(F::Rgba8Unorm), Ok(())),
    // [G] arbitrary binding view dimensions skip CubeArray's layer-multiple and
    // CUBE_ARRAY_TEXTURES checks entirely.
    ("bvd-arbitrary-cubearray-3-ok",
     with_bvd(tx(F::Rgba8Unorm, TextureDimension::D2, ext(8, 8, 3), 1, 1, TU::COPY_SRC),
              TextureViewDimension::CubeArray),
     &[], ctx(Features::empty(), DownlevelFlags::ARBITRARY_BINDING_VIEW_DIMENSIONS,
              guaranteed(F::Rgba8Unorm)), Ok(())),
    ("bvd-arbitrary-cubearray-6-no-cube-flag-ok",
     with_bvd(tx(F::Rgba8Unorm, TextureDimension::D2, ext(8, 8, 6), 1, 1, TU::COPY_SRC),
              TextureViewDimension::CubeArray),
     &[], ctx(Features::empty(), DownlevelFlags::ARBITRARY_BINDING_VIEW_DIMENSIONS,
              guaranteed(F::Rgba8Unorm)), Ok(())),
];
```

## 4. Gap vectors: `validate_texture_buffer_copy`

Current signature:
`validate_texture_buffer_copy(format, aspect, sample_count, layout, aligned, features)`.
Existing tests cover sample/aspect/offset/row alignment extensively; these are
the remaining odd corners.

```rust
let gap_tbc_vectors:
    &[(&'static str, F, A, u32, TexelCopyBufferLayout, bool, Features,
       Result<(), TransferError>)] = &[
    // [G] rows_per_image is ignored by this function (no alignment rule).
    ("tbc-rows-per-image-ignored", F::Rgba8Unorm, A::All, 1,
     layout(0, None, Some(3)), true, Features::empty(), Ok(())),
    // [G] aligned=false skips alignment only; a nonzero invalid sample count is
    // still checked (copy_oracle covers sample_count 0..16 with aligned=true).
    ("tbc-sample-four-aligned-false", F::Rgba8Unorm, A::All, 4,
     layout(2, Some(6), None), false, Features::empty(),
     Err(TransferError::InvalidSampleCount { sample_count: 4 })),
    // [G] All is a single aspect for stencil-only/depth-only formats.
    ("tbc-stencil8-all-ok", F::Stencil8, A::All, 1,
     layout(0, None, None), true, Features::empty(), Ok(())),
    ("tbc-depth16-all-ok", F::Depth16Unorm, A::All, 1,
     layout(0, None, None), true, Features::empty(), Ok(())),
    // [G] single-aspect check precedes alignment: Stencil8 offset 2 has
    // block copy size 1 but depth/stencil offset alignment 4.
    ("tbc-stencil8-offset2", F::Stencil8, A::All, 1,
     layout(2, None, None), true, Features::empty(),
     Err(TransferError::UnalignedBufferOffset(2))),
    // [G] plane 2 does not exist on 2-plane NV12: aspect_is_single false.
    ("tbc-nv12-plane2-invalid", F::NV12, A::Plane2, 1,
     layout(0, None, None), true, Features::empty(),
     Err(TransferError::CopyAspectNotOne)),
];
```

## 5. Gap vectors: buffer descriptor and binding

```rust
let gap_buffer_vectors:
    &[(&'static str, BufferDescriptor, BufferValidationContext,
       Result<(), CreateBufferError>)] = &[
    // [G] BLAS feature (step 2) precedes the INDEX downlevel check (step 3).
    ("buf-blas-feature-before-index-downlevel",
     bd(4, BufferUsages::BLAS_INPUT.union(BufferUsages::INDEX)
              .union(BufferUsages::STORAGE), false),
     bctx(Features::empty(), DownlevelFlags::empty()),
     Err(CreateBufferError::MissingFeatures(Features::ACCELERATION_STRUCTURES_ANY))),
    // [G] with one ray feature, the index-combination downlevel error surfaces.
    ("buf-blas-feature-then-index-downlevel",
     bd(4, BufferUsages::BLAS_INPUT.union(BufferUsages::INDEX)
              .union(BufferUsages::STORAGE), false),
     bctx(Features::EXPERIMENTAL_RAY_QUERY, DownlevelFlags::empty()),
     Err(CreateBufferError::MissingDownlevelFlags(
         DownlevelFlags::UNRESTRICTED_INDEX_BUFFER))),
    // [G] MAP_WRITE|COPY_SRC passes the mapping rule, then fails the
    // mapped_at_creation alignment rule (step 8).
    ("buf-mapped-write-copy-src-unaligned",
     bd(5, BufferUsages::MAP_WRITE.union(BufferUsages::COPY_SRC), true),
     bctx(Features::empty(), DownlevelFlags::empty()),
     Err(CreateBufferError::UnalignedSize)),
    // [G] mapped_at_creation does not require MAP_WRITE; MAP_READ|COPY_DST is Ok
    // when the size is 4-aligned.
    ("buf-mapped-read-copy-dst-ok",
     bd(4, BufferUsages::MAP_READ.union(BufferUsages::COPY_DST), true),
     bctx(Features::empty(), DownlevelFlags::empty()), Ok(())),
    ("buf-mapped-read-only-ok",
     bd(4, BufferUsages::MAP_READ, true),
     bctx(Features::empty(), DownlevelFlags::empty()), Ok(())),
];

let gap_binding_vectors:
    &[(&'static str, Result<u64, CreateBindGroupError>)] = &[
    // [G] default size (None) at a huge aligned offset: offset > buffer_size,
    // not a range-add overflow.
    ("bind-offset-high-default",
     bb(1024, us(), u64::MAX - 255, None, BufferBindingType::Uniform, None, 0)),
    // [G] offset == buffer_size at huge values -> BindingOffsetEqualsSize.
    ("bind-offset-eq-high-size",
     bb(u64::MAX - 255, us(), u64::MAX - 255, None,
        BufferBindingType::Uniform, None, 0)),
    // [G] explicit size = u64::MAX with offset 0: end > buffer_size (no add
    // overflow) -> BindingRangeTooLarge.
    ("bind-size-u64-max",
     bb(1024, us(), 0, Some(u64::MAX), BufferBindingType::Uniform, None, 0)),
];
```

Expected results for the three binding rows:

```rust
assert_eq!(
    bb(1024, us(), u64::MAX - 255, None, BufferBindingType::Uniform, None, 0),
    Err(CreateBindGroupError::BindingOffsetTooLarge {
        offset: u64::MAX - 255, buffer_size: 1024 })
);
assert_eq!(
    bb(u64::MAX - 255, us(), u64::MAX - 255, None,
       BufferBindingType::Uniform, None, 0),
    Err(CreateBindGroupError::BindingOffsetEqualsSize {
        offset: u64::MAX - 255, buffer_size: u64::MAX - 255 })
);
assert_eq!(
    bb(1024, us(), 0, Some(u64::MAX), BufferBindingType::Uniform, None, 0),
    Err(CreateBindGroupError::BindingRangeTooLarge {
        offset: 0, binding_size: u64::MAX, buffer_size: 1024 })
);
```

## 6. Extent boundary gap `[G]`

`tests/extent_oracle.rs` exercises levels up to `u32::MAX` but its extent list
does not include `u32::MAX` dimensions. Add these two `leading_zeros` endpoints
(`T-origin:191-203`):

```rust
assert_eq!(ext(u32::MAX, 1, 1).max_mips(TextureDimension::D2), 32);
assert_eq!(ext(1, 1, u32::MAX).max_mips(TextureDimension::D3), 32);
// D2 ignores depth entirely, so an array layer count of u32::MAX changes nothing:
assert_eq!(ext(1, 1, u32::MAX).max_mips(TextureDimension::D2), 1);
```

## 7. Port-deviation vectors worth keeping separate from differential tests

`[P]`; these pin the port's totalised behavior where upstream panics. They are
covered in `copy_oracle.rs`/`validation_tests.rs`; keep them labelled so no one
compares them against upstream directly.

| Case | Port expectation | Upstream |
|---|---|---|
| `get_buffer_texture_copy_info(Depth24Plus, All, 1x1x1)` | `Err(UnsupportedFormatAspect)` | panics at `block_copy_size(...).unwrap()` (`T-transfers:28`) |
| `get_buffer_texture_copy_info(NV12, All, 2x2x1)` | `Err(UnsupportedFormatAspect)` | panics |
| `validate_linear_texture_data(... Depth24Plus ...)` | `Err(InvalidFormatAspect { format: Depth24Plus, aspect: All })` | panics |
| `NV12.subsampling_factors(None)` / `Some(2)` | `(1, 1)` | panics (`T-format:555-565`) |
| `validate_texture_buffer_copy(Depth24Plus, All, ...)` | `Err(InvalidFormatAspect { format, aspect })` | panics (`C-transfer:442-446`) |
| `min_binding_size: Some(0)` | treated as a trivially satisfied minimum | not representable (`BufferSize = NonZeroU64`) |

## 8. Not yet covered / follow-up (phase-1 gap)

`tests/copy_oracle.rs` now exercises `validate_texture_buffer_copy`, but the
surrounding `validate_texture_copy_range` / full copy command ordering is still
outside the ported API (`docs/upstream-semantics.md` §11.2-§11.3). When that is
added, the highest-value literal cases are:

```rust
// validate_texture_copy_range [phase 1], upstream C-transfer:491-651:
// - D1 8x1x1, copy (8,1,1): depth 1, array layers 1, selector layers 0..1, origin.z 0.
// - D2 8x8x4 mips3, mip2, origin z=1, copy z=2: extent (2,2,4), layers 1..3, hal depth 1.
// - D3 8x8x4 mips2, mip1, origin z=1, copy z=1: extent (4,4,2), origin_z 1, hal depth 1.
// - Bc1 8x8, origin (1,0,0), copy (8,8,1): TextureOverrun(X,1..9,8,side) before
//   UnalignedCopyOriginX (overrun is checked before alignment, C-transfer:571-604).
// - Depth32Float 8x8, origin 0, copy (4,8,1): UnsupportedPartialTransfer(X,...).
// - Rgba8 samples 4, copy (4,8,1): UnsupportedPartialTransfer(X,...); full (8,8,1) Ok.
// - Rgba8 D2 8x8 mips2, mip 2: InvalidTextureMipLevel { level: 2, total: 2 }.
// - NV12 All copy (3,4,1) on 4x4: UnalignedCopyWidth (2x2 size multiple);
//   NV12 Plane0 copy (3,3,1): Ok; NV12 Plane1 copy (3,2,1): TextureOverrun(X,0..3,2).
// CopySide: buffer overruns use Src for copy_buffer_to_texture and Dst for
// copy_texture_to_buffer; texture range errors use the opposite side; see
// semantics §10.8 for the full table.
```

No other vector categories are missing from the current suites.
