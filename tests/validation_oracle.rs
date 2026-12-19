//! Independent conformance oracle for the validation core.
//!
//! This file is deliberately *not* another differential test against
//! `wgpu-types`/`wgpu-core`. It contains a small, self-contained oracle for
//! the texture / buffer / buffer-binding rules written from the pinned
//! upstream algorithms:
//!
//! * `wgpu-types/src/texture.rs`, `origin_extent.rs`, `texture/format.rs`
//!   (usage/format-feature bit layout, format metadata);
//! * `wgpu-core/src/conv.rs::check_texture_dimension_size` (lines 216-266);
//! * `wgpu-core/src/device/resource.rs::validate_texture_descriptor_inner`
//!   (lines 1854-2173);
//! * `wgpu-core/src/device/resource.rs::create_buffer_inner` (lines 1262-1330);
//! * `wgpu-core/src/device/resource.rs::create_buffer_binding` (lines
//!   3411-3530) and `resource.rs::Buffer::resolve_binding_size` (714-755);
//! * `wgpu-core/src/command/transfer.rs::validate_texture_buffer_copy`
//!   (424-472).
//!
//! Everything the oracle expects is derived by hand from those rules:
//!
//! * format geometry/features come from a hand-written table of representative
//!   formats (`oracle_spec`), **not** from the port's `TextureFormat` methods;
//! * bit masks (`T_*`, `F_*`, `D_*`, `B_*`, `FF_*`) are literal values copied
//!   from the upstream bitflag definitions, not the port's constants;
//! * error payloads are constructed from those literal masks and from
//!   independent arithmetic (e.g. `bit_width` instead of `leading_zeros`).
//!
//! The exhaustive *metadata* tables (all 118 formats) and the full copy-layout
//! arithmetic are already differentially tested by `tests/format_oracle.rs`,
//! `tests/extent_oracle.rs`, `tests/limits_oracle.rs` and
//! `tests/copy_oracle.rs`; this file adds an oracle that does not call any
//! upstream crate, so a transcription mistake shared by the port and its
//! oracle cannot hide.
//!
//! No `wgpu-core` (or any upstream crate) is used here.

use wgpu_rattle::binding::{validate_buffer_binding, BufferBindingType, CreateBindGroupError};
use wgpu_rattle::buffer::{
    padded_buffer_size, validate_buffer_descriptor, BufferDescriptor, BufferValidationContext,
    CreateBufferError,
};
use wgpu_rattle::copy::{
    validate_texture_buffer_copy, TexelCopyBufferLayout, TransferError,
};
use wgpu_rattle::extent::{Extent3d, TextureDimension as Dim, TextureViewDimension as View};
use wgpu_rattle::flags::{
    BufferUsages, DownlevelFlags, Features, TextureFormatFeatureFlags, TextureUsages,
};
use wgpu_rattle::format::{
    AstcBlock, AstcChannel, TextureAspect, TextureFormat as F, TextureFormatFeatures,
};
use wgpu_rattle::limits::Limits;
use wgpu_rattle::texture::{
    validate_texture_descriptor, validate_texture_dimension_size, CreateTextureError,
    TextureBindingViewDimensionError, TextureDescriptor, TextureDimensionError,
    TextureErrorDimension, TextureValidationContext,
};

// ===========================================================================
// Bit layout copied from wgpu-types (not from the port's constants).
// ===========================================================================

// wgpu-types/src/texture.rs:185-214.
const T_COPY_SRC: u32 = 1 << 0;
const T_COPY_DST: u32 = 1 << 1;
const T_TEXTURE_BINDING: u32 = 1 << 2;
const T_STORAGE_BINDING: u32 = 1 << 3;
const T_RENDER_ATTACHMENT: u32 = 1 << 4;
const T_TRANSIENT_ATTACHMENT: u32 = 1 << 5;
const T_STORAGE_ATOMIC: u32 = 1 << 16;
const ALL_TEXTURE_USAGE_BITS: u32 = T_COPY_SRC
    | T_COPY_DST
    | T_TEXTURE_BINDING
    | T_STORAGE_BINDING
    | T_RENDER_ATTACHMENT
    | T_TRANSIENT_ATTACHMENT
    | T_STORAGE_ATOMIC;

// wgpu-types/src/texture/format.rs:1956-1985.
const FF_FILTERABLE: u32 = 1 << 0;
const FF_X2: u32 = 1 << 1;
const FF_X4: u32 = 1 << 2;
const FF_X8: u32 = 1 << 3;
const FF_X16: u32 = 1 << 4;
const FF_MSAA_MASK: u32 = FF_X2 | FF_X4 | FF_X8 | FF_X16;
const FF_MULTISAMPLE_RESOLVE: u32 = 1 << 5;
const FF_STORAGE_READ_ONLY: u32 = 1 << 6;
const FF_STORAGE_WRITE_ONLY: u32 = 1 << 7;
const FF_STORAGE_READ_WRITE: u32 = 1 << 8;
const FF_STORAGE_ATOMIC: u32 = 1 << 9;
const FF_BLENDABLE: u32 = 1 << 10;
const ALL_FF_BITS: u32 = (1 << 11) - 1;

// Feature bits. wgpu-types has no `ACCELERATION_STRUCTURES` feature; the port
// re-homes the upstream capabilities into a private subset (see
// docs/conformance-review.md). Only the port-local positions are used here.
const F_16BIT_NORM: u32 = 1 << 0;
const F_ASTC_HDR: u32 = 1 << 1;
const F_ASTC: u32 = 1 << 2;
const F_BC: u32 = 1 << 3;
const F_ETC2: u32 = 1 << 4;
const F_BC_SLICED_3D: u32 = 1 << 5;
const F_ASTC_SLICED_3D: u32 = 1 << 6;
const F_NV12: u32 = 1 << 7;
const F_P010: u32 = 1 << 8;
const F_INT64_ATOMIC: u32 = 1 << 9;
const F_DEPTH32FLOAT_STENCIL8: u32 = 1 << 10;
const F_MULTISAMPLE_ARRAY: u32 = 1 << 11;
const F_MAPPABLE_PRIMARY_BUFFERS: u32 = 1 << 12;
const F_UNRESTRICTED_BYTES_PER_ROW: u32 = 1 << 13;
const F_RAY_TRACING_PIPELINES: u32 = 1 << 14;
const F_RAY_QUERY: u32 = 1 << 15;
const F_ADAPTER_SPECIFIC_FORMAT_FEATURES: u32 = 1 << 16;
const ALL_FEATURE_BITS: u32 = (1 << 17) - 1;
// Both upstream features of which `require_acceleration_structures` needs at
// least one (wgpu-core/src/device/ray_tracing.rs).
const F_ACCELERATION_STRUCTURES_ANY: u32 = F_RAY_QUERY | F_RAY_TRACING_PIPELINES;

// Downlevel flags (port-local positions).
const D_VIEW_FORMATS: u32 = 1 << 0;
const D_ARBITRARY_BINDING_VIEW_DIMENSIONS: u32 = 1 << 1;
const D_CUBE_ARRAY_TEXTURES: u32 = 1 << 2;
const D_UNRESTRICTED_INDEX_BUFFER: u32 = 1 << 3;
const D_INDIRECT_EXECUTION: u32 = 1 << 4;
const ALL_DOWNLEVEL_BITS: u32 = (1 << 5) - 1;

// wgpu-types/src/buffer.rs:72-119.
const B_MAP_READ: u32 = 1 << 0;
const B_MAP_WRITE: u32 = 1 << 1;
const B_COPY_SRC: u32 = 1 << 2;
const B_COPY_DST: u32 = 1 << 3;
const B_INDEX: u32 = 1 << 4;
const B_VERTEX: u32 = 1 << 5;
const B_UNIFORM: u32 = 1 << 6;
const B_STORAGE: u32 = 1 << 7;
const B_INDIRECT: u32 = 1 << 8;
const B_QUERY_RESOLVE: u32 = 1 << 9;
// The port places the two native wgpu bits at 16/17 of one u32 (upstream uses
// bits 0/1 of a second u32 lane); the names, not the positions, are the
// contract, and both are outside the WebGPU lane in this representation.
const B_BLAS_INPUT: u32 = 1 << 16;
const B_TLAS_INPUT: u32 = 1 << 17;
const ALL_BUFFER_USAGE_BITS: u32 = ((1 << 10) - 1) | B_BLAS_INPUT | B_TLAS_INPUT;

const MAX_MIP_LEVELS: u32 = 16; // wgpu-hal/src/lib.rs:322
const COPY_BUFFER_ALIGNMENT: u64 = 4;
const COPY_BYTES_PER_ROW_ALIGNMENT: u32 = 256;
const STORAGE_BINDING_SIZE_ALIGNMENT: u64 = 4;

// ===========================================================================
// Small constructors so goldens read like the upstream rule text.
// ===========================================================================

fn ext(width: u32, height: u32, depth_or_array_layers: u32) -> Extent3d {
    Extent3d {
        width,
        height,
        depth_or_array_layers,
    }
}

fn tuse(bits: u32) -> TextureUsages {
    TextureUsages(bits)
}

fn feat(bits: u32) -> Features {
    Features(bits)
}

fn down(bits: u32) -> DownlevelFlags {
    DownlevelFlags(bits)
}

fn fflags(bits: u32) -> TextureFormatFeatureFlags {
    TextureFormatFeatureFlags(bits)
}

fn buse(bits: u32) -> BufferUsages {
    BufferUsages(bits)
}

/// The WebGPU baseline allowed-usages set used by the port's own tests:
/// COPY_SRC | COPY_DST | TEXTURE_BINDING | RENDER_ATTACHMENT.
const BASIC_ALLOWED: u32 = T_COPY_SRC | T_COPY_DST | T_TEXTURE_BINDING | T_RENDER_ATTACHMENT;

fn tctx(
    features: u32,
    downlevel: u32,
    allowed: u32,
    flags: u32,
    limits: Limits,
) -> TextureValidationContext {
    TextureValidationContext {
        limits,
        features: feat(features),
        downlevel: down(downlevel),
        format_features: TextureFormatFeatures {
            allowed_usages: tuse(allowed),
            flags: fflags(flags),
        },
    }
}

/// A context that models a plain WebGPU device: no optional features, no
/// optional downlevel flags, baseline usages, X4 MSAA only.
fn ctx_basic() -> TextureValidationContext {
    tctx(0, 0, BASIC_ALLOWED, FF_X4, Limits::defaults())
}

/// A context where every consulted feature, downlevel flag, allowed usage and
/// MSAA flag is present.
fn ctx_full() -> TextureValidationContext {
    tctx(
        ALL_FEATURE_BITS,
        ALL_DOWNLEVEL_BITS,
        ALL_TEXTURE_USAGE_BITS,
        ALL_FF_BITS,
        Limits::defaults(),
    )
}

/// The minimal context a valid transient-attachment descriptor needs.
fn ctx_transient() -> TextureValidationContext {
    tctx(
        0,
        0,
        T_TRANSIENT_ATTACHMENT | T_RENDER_ATTACHMENT,
        FF_X4,
        Limits::defaults(),
    )
}

fn td(
    format: F,
    dimension: Dim,
    size: Extent3d,
    mip_level_count: u32,
    sample_count: u32,
    usage: TextureUsages,
) -> TextureDescriptor {
    TextureDescriptor {
        size,
        mip_level_count,
        sample_count,
        dimension,
        format,
        usage,
        texture_binding_view_dimension: None,
    }
}

fn bd(size: u64, usage: BufferUsages, mapped_at_creation: bool) -> BufferDescriptor {
    BufferDescriptor {
        size,
        usage,
        mapped_at_creation,
    }
}

fn bctx(features: u32, downlevel: u32, limits: Limits) -> BufferValidationContext {
    BufferValidationContext {
        limits,
        features: feat(features),
        downlevel: down(downlevel),
    }
}

fn bctx_basic() -> BufferValidationContext {
    bctx(0, 0, Limits::defaults())
}

// ===========================================================================
// Format metadata, hand-written from wgpu-types.
// ===========================================================================

#[derive(Clone, Copy)]
struct Spec {
    bw: u32,
    bh: u32,
    compressed: bool,
    depth_stencil: bool,
    planes: u32,
    smw: u32,
    smh: u32,
    required: u32,
    plane_req: (u32, u32),
}

const PLAIN: Spec = Spec {
    bw: 1,
    bh: 1,
    compressed: false,
    depth_stencil: false,
    planes: 0,
    smw: 1,
    smh: 1,
    required: 0,
    plane_req: (0, 0),
};

/// Metadata for the representative formats used by this oracle.
///
/// Values are transcribed from `wgpu-types/src/texture/format.rs`:
/// `block_dimensions` (710-811), `size_multiple_requirement` (698-708),
/// `is_compressed` (812-816), channels/depth classification (590-695) and
/// `required_features` (831-921). `tests/format_oracle.rs` covers the complete
/// 118-format table; this table exists so the oracle never asks the port.
fn oracle_spec(format: F) -> Spec {
    match format {
        F::Rgba8Unorm
        | F::Rgba8UnormSrgb
        | F::Bgra8Unorm
        | F::Bgra8UnormSrgb
        | F::Rg8Unorm
        | F::Rgba16Float => PLAIN,
        F::R16Unorm => Spec {
            required: F_16BIT_NORM,
            ..PLAIN
        },
        F::R64Uint => Spec {
            required: F_INT64_ATOMIC,
            ..PLAIN
        },
        F::Stencil8 | F::Depth16Unorm | F::Depth24Plus | F::Depth32Float => Spec {
            depth_stencil: true,
            ..PLAIN
        },
        F::Depth24PlusStencil8 => Spec {
            depth_stencil: true,
            ..PLAIN
        },
        F::Depth32FloatStencil8 => Spec {
            depth_stencil: true,
            required: F_DEPTH32FLOAT_STENCIL8,
            ..PLAIN
        },
        F::NV12 => Spec {
            planes: 2,
            smw: 2,
            smh: 2,
            required: F_NV12,
            ..PLAIN
        },
        F::P010 => Spec {
            planes: 2,
            smw: 2,
            smh: 2,
            required: F_P010,
            plane_req: (F_16BIT_NORM, F_16BIT_NORM),
            ..PLAIN
        },
        F::Bc1RgbaUnorm | F::Bc7RgbaUnorm => Spec {
            bw: 4,
            bh: 4,
            compressed: true,
            smw: 4,
            smh: 4,
            required: F_BC,
            ..PLAIN
        },
        F::Etc2Rgb8Unorm => Spec {
            bw: 4,
            bh: 4,
            compressed: true,
            smw: 4,
            smh: 4,
            required: F_ETC2,
            ..PLAIN
        },
        F::Astc {
            block: AstcBlock::B4x4,
            channel: AstcChannel::Unorm,
        } => Spec {
            bw: 4,
            bh: 4,
            compressed: true,
            smw: 4,
            smh: 4,
            required: F_ASTC,
            ..PLAIN
        },
        F::Astc {
            block: AstcBlock::B5x4,
            channel: AstcChannel::Hdr,
        } => Spec {
            bw: 5,
            bh: 4,
            compressed: true,
            smw: 5,
            smh: 4,
            required: F_ASTC_HDR,
            ..PLAIN
        },
        _ => panic!("oracle metadata table does not cover this format"),
    }
}

/// sRGB stripping, from `wgpu-types/src/texture/format.rs:1589-1615`.
fn oracle_strip_srgb(format: F) -> F {
    match format {
        F::Rgba8UnormSrgb => F::Rgba8Unorm,
        F::Bgra8UnormSrgb => F::Bgra8Unorm,
        other => other,
    }
}

// ===========================================================================
// Independent arithmetic helpers.
// ===========================================================================

/// Number of significant bits of `value` (0 for zero).
///
/// This is `32 - leading_zeros()` for u32, computed a different way so the
/// oracle does not share the port's implementation.
fn bit_width(mut value: u32) -> u32 {
    let mut bits = 0;
    while value != 0 {
        bits += 1;
        value >>= 1;
    }
    bits
}

/// `Extent3d::max_mips` from wgpu-types/src/origin_extent.rs:191-203.
fn oracle_max_mips(size: Extent3d, dimension: Dim) -> u32 {
    match dimension {
        Dim::D1 => 1,
        Dim::D2 => {
            let mut max_dim = size.width;
            if size.height > max_dim {
                max_dim = size.height;
            }
            bit_width(max_dim)
        }
        Dim::D3 => {
            let mut max_dim = size.width;
            if size.height > max_dim {
                max_dim = size.height;
            }
            if size.depth_or_array_layers > max_dim {
                max_dim = size.depth_or_array_layers;
            }
            bit_width(max_dim)
        }
    }
}

// ===========================================================================
// Oracle: check_texture_dimension_size (conv.rs:216-266)
// ===========================================================================

fn oracle_dimension(
    dimension: Dim,
    size: Extent3d,
    sample_count: u32,
    limits: &Limits,
) -> Result<(), TextureDimensionError> {
    use TextureDimensionError as TDE;

    let (limit_x, limit_y, limit_z, sample_limit) = match dimension {
        Dim::D1 => (limits.max_texture_dimension_1d, 1, 1, 1),
        Dim::D2 => (
            limits.max_texture_dimension_2d,
            limits.max_texture_dimension_2d,
            limits.max_texture_array_layers,
            32,
        ),
        Dim::D3 => (
            limits.max_texture_dimension_3d,
            limits.max_texture_dimension_3d,
            limits.max_texture_dimension_3d,
            1,
        ),
    };

    let given = [size.width, size.height, size.depth_or_array_layers];
    let lims = [limit_x, limit_y, limit_z];
    let axes = [
        TextureErrorDimension::X,
        TextureErrorDimension::Y,
        TextureErrorDimension::Z,
    ];
    let mut i = 0;
    while i < 3 {
        if given[i] == 0 {
            return Err(TDE::Zero(axes[i]));
        }
        if given[i] > lims[i] {
            return Err(TDE::LimitExceeded {
                dim: axes[i],
                given: given[i],
                limit: lims[i],
            });
        }
        i += 1;
    }

    // Upstream: `sample_size == 0 || sample_size > sample_limit ||
    // !sample_size.is_power_of_two()`.
    if sample_count == 0 || sample_count > sample_limit || sample_count.count_ones() != 1 {
        return Err(TDE::InvalidSampleCount(sample_count));
    }
    Ok(())
}

// ===========================================================================
// Oracle: validate_texture_descriptor_inner (device/resource.rs:1854-2173)
// ===========================================================================

fn oracle_texture(
    desc: &TextureDescriptor,
    view_formats: &[F],
    ctx: &TextureValidationContext,
) -> Result<(), CreateTextureError> {
    use CreateTextureError as E;
    use TextureDimensionError as TDE;

    let spec = oracle_spec(desc.format);
    let usage = desc.usage.bits();
    let features = ctx.features.bits();
    let downlevel = ctx.downlevel.bits();
    let allowed = ctx.format_features.allowed_usages.bits();
    let flags = ctx.format_features.flags.bits();
    let size = desc.size;

    // 1. usage must be non-empty and contain no unknown bits (1855-1867).
    if usage == 0 || (usage & !ALL_TEXTURE_USAGE_BITS) != 0 {
        return Err(E::InvalidUsage(desc.usage));
    }

    // 2. extents and sample count (1869-1874).
    oracle_dimension(desc.dimension, size, desc.sample_count, &ctx.limits)
        .map_err(E::InvalidDimension)?;

    // 3. depth/stencil and transient textures can only be 2D (1876-1895).
    if desc.dimension != Dim::D2 {
        if spec.depth_stencil {
            return Err(E::InvalidDepthDimension(desc.dimension, desc.format));
        }
        if (usage & T_TRANSIENT_ATTACHMENT) != 0 {
            return Err(E::InvalidDimensionUsages(
                tuse(T_TRANSIENT_ATTACHMENT),
                desc.dimension,
            ));
        }
    }

    // 4. compressed and render-attachment textures can only be 2D or 3D
    //    (1897-1914).
    if desc.dimension != Dim::D2 && desc.dimension != Dim::D3 {
        if spec.compressed {
            return Err(E::InvalidCompressedDimension(desc.dimension, desc.format));
        }
        if (usage & T_RENDER_ATTACHMENT) != 0 {
            return Err(E::InvalidDimensionUsages(
                tuse(T_RENDER_ATTACHMENT),
                desc.dimension,
            ));
        }
    }

    // 5. compressed formats: block multiples, then 3D slice feature
    //    (1916-1954).
    if spec.compressed {
        if size.width % spec.bw != 0 {
            return Err(E::InvalidDimension(TDE::NotMultipleOfBlockWidth {
                width: size.width,
                block_width: spec.bw,
                format: desc.format,
            }));
        }
        if size.height % spec.bh != 0 {
            return Err(E::InvalidDimension(TDE::NotMultipleOfBlockHeight {
                height: size.height,
                block_height: spec.bh,
                format: desc.format,
            }));
        }
        if desc.dimension == Dim::D3 {
            if spec.required == F_BC {
                let missing = F_BC_SLICED_3D & !features;
                if missing != 0 {
                    return Err(E::MissingFeatures(desc.format, feat(missing)));
                }
            } else if spec.required == F_ASTC || spec.required == F_ASTC_HDR {
                let missing = F_ASTC_SLICED_3D & !features;
                if missing != 0 {
                    return Err(E::MissingFeatures(desc.format, feat(missing)));
                }
            } else {
                return Err(E::InvalidCompressedDimension(desc.dimension, desc.format));
            }
        }
    }

    // 6. mip level count, capped at 16 (1956-1963).
    let mips = desc.mip_level_count;
    let max_levels = if oracle_max_mips(size, desc.dimension) < MAX_MIP_LEVELS {
        oracle_max_mips(size, desc.dimension)
    } else {
        MAX_MIP_LEVELS
    };
    if mips == 0 || mips > max_levels {
        return Err(E::InvalidMipLevelCount {
            requested: mips,
            maximum: max_levels,
        });
    }

    // 7. size_multiple_requirement, shifted for multi-planar formats
    //    (1965-1996).
    let mut width_multiple = spec.smw;
    let mut height_multiple = spec.smh;
    if spec.planes >= 2 {
        let shift = mips - 1; // mips >= 1 after step 6
        let mut k = 0;
        while k < shift {
            width_multiple *= 2;
            height_multiple *= 2;
            k += 1;
        }
    }
    if size.width % width_multiple != 0 {
        return Err(E::InvalidDimension(TDE::WidthNotMultipleOf {
            width: size.width,
            multiple: width_multiple,
            format: desc.format,
        }));
    }
    if size.height % height_multiple != 0 {
        return Err(E::InvalidDimension(TDE::HeightNotMultipleOf {
            height: size.height,
            multiple: height_multiple,
            format: desc.format,
        }));
    }

    // 8. transient attachments (1998-2024).
    if (usage & T_TRANSIENT_ATTACHMENT) != 0 {
        if usage != (T_TRANSIENT_ATTACHMENT | T_RENDER_ATTACHMENT) {
            return Err(E::InvalidTransientTextureUsage(desc.usage));
        }
        if mips != 1 {
            return Err(E::InvalidTransientTextureMipLevelCount(mips));
        }
        if size.depth_or_array_layers != 1 {
            return Err(E::InvalidTransientTextureLayerCount(
                size.depth_or_array_layers,
            ));
        }
        if !view_formats.is_empty() {
            return Err(E::InvalidTransientTextureViewFormats);
        }
    }

    // 9. required features of the format and of each plane (2026-2034).
    //    (Upstream folds the base format check into describe_format_features.)
    let missing_base = spec.required & !features;
    if missing_base != 0 {
        return Err(E::MissingFeatures(desc.format, feat(missing_base)));
    }
    let mut plane = 0;
    while plane < spec.planes {
        let required = if plane == 0 {
            spec.plane_req.0
        } else {
            spec.plane_req.1
        };
        let missing = required & !features;
        if missing != 0 {
            return Err(E::MissingFeatures(desc.format, feat(missing)));
        }
        plane += 1;
    }

    // 10. sample_count > 1 rules, in upstream order (2038-2092).
    if desc.sample_count > 1 {
        if mips != 1 {
            return Err(E::InvalidMipLevelCount {
                requested: mips,
                maximum: 1,
            });
        }
        if size.depth_or_array_layers != 1 && (features & F_MULTISAMPLE_ARRAY) == 0 {
            return Err(E::InvalidDimension(
                TDE::MultisampledDepthOrArrayLayer(size.depth_or_array_layers),
            ));
        }
        if (usage & T_STORAGE_BINDING) != 0 {
            return Err(E::InvalidMultisampledStorageBinding);
        }
        if (usage & T_RENDER_ATTACHMENT) == 0 {
            return Err(E::MultisampledNotRenderAttachment);
        }
        if (flags & FF_MSAA_MASK) == 0 {
            return Err(E::InvalidMultisampledFormat(desc.format));
        }
        let supported = match desc.sample_count {
            2 => (flags & FF_X2) != 0,
            4 => (flags & FF_X4) != 0,
            8 => (flags & FF_X8) != 0,
            16 => (flags & FF_X16) != 0,
            _ => false,
        };
        if !supported {
            return Err(E::InvalidSampleCount(desc.sample_count, desc.format));
        }
    }

    // 11. usages allowed by the adapter's format features (2097-2110).
    let missing_allowed = usage & !allowed;
    if missing_allowed != 0 {
        return Err(E::InvalidFormatUsages(tuse(missing_allowed), desc.format));
    }

    // 12. view formats (2112-2127).
    let mut non_self = false;
    let mut i = 0;
    while i < view_formats.len() {
        let view_format = view_formats[i];
        let view_spec = oracle_spec(view_format);
        let missing = view_spec.required & !features;
        if missing != 0 {
            return Err(E::MissingFeatures(view_format, feat(missing)));
        }
        if view_format != desc.format {
            if oracle_strip_srgb(view_format) != oracle_strip_srgb(desc.format) {
                return Err(E::InvalidViewFormat(view_format, desc.format));
            }
            non_self = true;
        }
        i += 1;
    }
    if non_self && (downlevel & D_VIEW_FORMATS) == 0 {
        return Err(E::MissingDownlevelFlags(down(D_VIEW_FORMATS)));
    }

    // 13. texture_binding_view_dimension (2130-2172).
    if (downlevel & D_ARBITRARY_BINDING_VIEW_DIMENSIONS) == 0 {
        if let Some(binding_view_dimension) = desc.texture_binding_view_dimension {
            match binding_view_dimension {
                View::D2 => {
                    if size.depth_or_array_layers != 1 {
                        return Err(E::InvalidTextureBindingViewDimension(
                            TextureBindingViewDimensionError::InvalidLayerCount {
                                dimension: binding_view_dimension,
                                required: 1,
                                actual: size.depth_or_array_layers,
                            },
                        ));
                    }
                }
                View::Cube => {
                    if size.depth_or_array_layers != 6 {
                        return Err(E::InvalidTextureBindingViewDimension(
                            TextureBindingViewDimensionError::InvalidLayerCount {
                                dimension: binding_view_dimension,
                                required: 6,
                                actual: size.depth_or_array_layers,
                            },
                        ));
                    }
                }
                View::CubeArray => {
                    if (downlevel & D_CUBE_ARRAY_TEXTURES) == 0 {
                        return Err(E::MissingDownlevelFlags(down(D_CUBE_ARRAY_TEXTURES)));
                    }
                    if size.depth_or_array_layers % 6 != 0 {
                        return Err(E::InvalidTextureBindingViewDimension(
                            TextureBindingViewDimensionError::InvalidCubeArrayLayerCount(
                                size.depth_or_array_layers,
                            ),
                        ));
                    }
                }
                _ => {}
            }
        }
    }

    Ok(())
}

// ===========================================================================
// Oracle: create_buffer_inner descriptor checks (device/resource.rs:1262-1330)
// ===========================================================================

fn oracle_buffer(
    desc: &BufferDescriptor,
    ctx: &BufferValidationContext,
) -> Result<(), CreateBufferError> {
    use CreateBufferError as E;

    let usage = desc.usage.bits();
    let limits = &ctx.limits;

    // 1. max_buffer_size (1268-1273).
    if desc.size > limits.max_buffer_size {
        return Err(E::MaxBufferSize {
            requested: desc.size,
            maximum: limits.max_buffer_size,
        });
    }

    // 2. acceleration-structure inputs need EXPERIMENTAL_RAY_QUERY *or*
    //    EXPERIMENTAL_RAY_TRACING_PIPELINES (1275-1280 plus upstream's
    //    require_acceleration_structures helper in device/ray_tracing.rs).
    if (usage & (B_BLAS_INPUT | B_TLAS_INPUT)) != 0
        && (ctx.features.bits() & F_ACCELERATION_STRUCTURES_ANY) == 0
    {
        return Err(E::MissingFeatures(feat(F_ACCELERATION_STRUCTURES_ANY)));
    }

    // 3. INDEX mixed with VERTEX/UNIFORM/INDIRECT/STORAGE needs
    //    UNRESTRICTED_INDEX_BUFFER (1282-1291).
    if (usage & B_INDEX) != 0
        && (usage & (B_VERTEX | B_UNIFORM | B_INDIRECT | B_STORAGE)) != 0
        && (ctx.downlevel.bits() & D_UNRESTRICTED_INDEX_BUFFER) == 0
    {
        return Err(E::MissingDownlevelFlags(down(D_UNRESTRICTED_INDEX_BUFFER)));
    }

    // 4. usage must be non-empty and known (1293-1295).
    if usage == 0 || (usage & !ALL_BUFFER_USAGE_BITS) != 0 {
        return Err(E::InvalidUsage(desc.usage));
    }

    // 5. mapping-usage combinations without MAPPABLE_PRIMARY_BUFFERS
    //    (1297-1311).
    if (ctx.features.bits() & F_MAPPABLE_PRIMARY_BUFFERS) == 0 {
        let write_allowed = B_MAP_WRITE | B_COPY_SRC;
        let read_allowed = B_MAP_READ | B_COPY_DST;
        let write_mismatch = (usage & B_MAP_WRITE) != 0 && (usage & !write_allowed) != 0;
        let read_mismatch = (usage & B_MAP_READ) != 0 && (usage & !read_allowed) != 0;
        if write_mismatch || read_mismatch {
            return Err(E::UsageMismatch(desc.usage));
        }
    }

    // 6. INDIRECT needs INDIRECT_EXECUTION (1313-1318).
    if (usage & B_INDIRECT) != 0 && (ctx.downlevel.bits() & D_INDIRECT_EXECUTION) == 0 {
        return Err(E::MissingDownlevelFlags(down(D_INDIRECT_EXECUTION)));
    }

    // 7. mapped_at_creation size alignment (1324-1327).
    if desc.mapped_at_creation && desc.size % COPY_BUFFER_ALIGNMENT != 0 {
        return Err(E::UnalignedSize);
    }

    Ok(())
}

// ===========================================================================
// Oracle: padded_buffer_size (device/resource.rs:1355-1368)
// ===========================================================================

fn oracle_padded_size(size: u64, usage: u32) -> u64 {
    if size == 0 {
        COPY_BUFFER_ALIGNMENT
    } else if (usage & (B_VERTEX | B_INDEX)) != 0 {
        ((size + COPY_BUFFER_ALIGNMENT - 1) & !(COPY_BUFFER_ALIGNMENT - 1)) + COPY_BUFFER_ALIGNMENT
    } else {
        (size + COPY_BUFFER_ALIGNMENT - 1) & !(COPY_BUFFER_ALIGNMENT - 1)
    }
}

// ===========================================================================
// Oracle: create_buffer_binding (device/resource.rs:3411-3530) and
// Buffer::resolve_binding_size (resource.rs:714-755)
// ===========================================================================

fn binding_type_is_storage(binding_type: BufferBindingType) -> bool {
    matches!(binding_type, BufferBindingType::Storage { .. })
}

fn oracle_binding(
    buffer_size: u64,
    buffer_usage: u32,
    offset: u64,
    size: Option<u64>,
    binding_type: BufferBindingType,
    min_binding_size: Option<u64>,
    limits: &Limits,
    binding_index: u32,
) -> Result<u64, CreateBindGroupError> {
    use CreateBindGroupError as E;

    let storage = binding_type_is_storage(binding_type);
    let (required_usage, range_limit, alignment, limit_name) = if storage {
        (
            B_STORAGE,
            limits.max_storage_buffer_binding_size,
            limits.min_storage_buffer_offset_alignment,
            "min_storage_buffer_offset_alignment",
        )
    } else {
        (
            B_UNIFORM,
            limits.max_uniform_buffer_binding_size,
            limits.min_uniform_buffer_offset_alignment,
            "min_uniform_buffer_offset_alignment",
        )
    };

    // 1. offset alignment, before usage (3456-3464).
    //    Upstream calls `u64::is_multiple_of(align as u64)`; for align == 0
    //    that is true only for offset 0. (The port's helper differs only on
    //    that degenerate input; see the ignored test at the end of this file.)
    let aligned = if alignment == 0 {
        offset == 0
    } else {
        offset % (alignment as u64) == 0
    };
    if !aligned {
        return Err(E::UnalignedBufferOffset {
            offset,
            limit_name,
            alignment,
        });
    }

    // 2. required usage (3473).
    if (buffer_usage & required_usage) == 0 {
        return Err(E::MissingBufferUsage {
            required: buse(required_usage),
            provided: buse(buffer_usage),
        });
    }

    // 3. explicit zero size (3475-3482).
    if size == Some(0) {
        return Err(E::BindingZeroSize);
    }

    // 4. range resolution (3483-3485; resource.rs:714-755).
    let bind_size = match size {
        Some(requested) => match offset.checked_add(requested) {
            Some(end) if end <= buffer_size => requested,
            _ => {
                return Err(E::BindingRangeTooLarge {
                    offset,
                    binding_size: requested,
                    buffer_size,
                });
            }
        },
        None => {
            if offset > buffer_size {
                return Err(E::BindingOffsetTooLarge {
                    offset,
                    buffer_size,
                });
            }
            if offset == buffer_size {
                return Err(E::BindingOffsetEqualsSize {
                    offset,
                    buffer_size,
                });
            }
            buffer_size - offset
        }
    };

    // 5. storage binding size alignment (3487-3492).
    if storage && bind_size % STORAGE_BINDING_SIZE_ALIGNMENT != 0 {
        return Err(E::UnalignedEffectiveBufferBindingSizeForStorage {
            size: bind_size,
            alignment: 4,
        });
    }

    // 6. binding size limit (3494-3503).
    if bind_size > range_limit {
        return Err(E::BufferRangeTooLarge {
            binding: binding_index,
            given: bind_size,
            limit: range_limit,
        });
    }

    // 7. minimum binding size, then the late-size zero check (3516-3530).
    match min_binding_size {
        Some(min) => {
            if min > bind_size {
                return Err(E::BindingSizeTooSmall {
                    actual: bind_size,
                    min,
                });
            }
        }
        None => {
            if bind_size == 0 {
                return Err(E::BindingZeroSize);
            }
        }
    }

    Ok(bind_size)
}

// ===========================================================================
// Test case containers.
// ===========================================================================

struct TexCase {
    name: &'static str,
    desc: TextureDescriptor,
    views: Vec<F>,
    ctx: TextureValidationContext,
    expected: Result<(), CreateTextureError>,
}

fn tc(
    name: &'static str,
    desc: TextureDescriptor,
    views: &[F],
    ctx: TextureValidationContext,
    expected: Result<(), CreateTextureError>,
) -> TexCase {
    TexCase {
        name,
        desc,
        views: views.to_vec(),
        ctx,
        expected,
    }
}

fn run_texture_cases(cases: Vec<TexCase>) {
    for case in cases {
        let oracle = oracle_texture(&case.desc, &case.views, &case.ctx);
        assert_eq!(
            oracle, case.expected,
            "oracle sanity failed for texture case '{}'",
            case.name
        );
        let port = validate_texture_descriptor(&case.desc, &case.views, &case.ctx);
        assert_eq!(
            port, case.expected,
            "port disagrees with golden for texture case '{}'",
            case.name
        );
    }
}

struct BufCase {
    name: &'static str,
    desc: BufferDescriptor,
    ctx: BufferValidationContext,
    expected: Result<(), CreateBufferError>,
}

fn bc(
    name: &'static str,
    desc: BufferDescriptor,
    ctx: BufferValidationContext,
    expected: Result<(), CreateBufferError>,
) -> BufCase {
    BufCase {
        name,
        desc,
        ctx,
        expected,
    }
}

fn run_buffer_cases(cases: Vec<BufCase>) {
    for case in cases {
        let oracle = oracle_buffer(&case.desc, &case.ctx);
        assert_eq!(
            oracle, case.expected,
            "oracle sanity failed for buffer case '{}'",
            case.name
        );
        let port = validate_buffer_descriptor(&case.desc, &case.ctx);
        assert_eq!(
            port, case.expected,
            "port disagrees with golden for buffer case '{}'",
            case.name
        );
    }
}

struct BindCase {
    name: &'static str,
    buffer_size: u64,
    usage: u32,
    offset: u64,
    size: Option<u64>,
    ty: BufferBindingType,
    min: Option<u64>,
    limits: Limits,
    index: u32,
    expected: Result<u64, CreateBindGroupError>,
}

fn bindcase(
    name: &'static str,
    buffer_size: u64,
    usage: u32,
    offset: u64,
    size: Option<u64>,
    ty: BufferBindingType,
    min: Option<u64>,
    expected: Result<u64, CreateBindGroupError>,
) -> BindCase {
    BindCase {
        name,
        buffer_size,
        usage,
        offset,
        size,
        ty,
        min,
        limits: Limits::defaults(),
        index: 0,
        expected,
    }
}

fn bindcase_lim(
    name: &'static str,
    buffer_size: u64,
    usage: u32,
    offset: u64,
    size: Option<u64>,
    ty: BufferBindingType,
    min: Option<u64>,
    limits: Limits,
    index: u32,
    expected: Result<u64, CreateBindGroupError>,
) -> BindCase {
    BindCase {
        name,
        buffer_size,
        usage,
        offset,
        size,
        ty,
        min,
        limits,
        index,
        expected,
    }
}

fn run_bind_cases(cases: Vec<BindCase>) {
    for case in cases {
        let oracle = oracle_binding(
            case.buffer_size,
            case.usage,
            case.offset,
            case.size,
            case.ty,
            case.min,
            &case.limits,
            case.index,
        );
        assert_eq!(
            oracle, case.expected,
            "oracle sanity failed for binding case '{}'",
            case.name
        );
        let port = validate_buffer_binding(
            case.buffer_size,
            buse(case.usage),
            case.offset,
            case.size,
            case.ty,
            case.min,
            &case.limits,
            case.index,
        );
        assert_eq!(
            port, case.expected,
            "port disagrees with golden for binding case '{}'",
            case.name
        );
    }
}

fn uniform() -> BufferBindingType {
    BufferBindingType::Uniform
}

fn storage_ro() -> BufferBindingType {
    BufferBindingType::Storage { read_only: true }
}

fn storage_rw() -> BufferBindingType {
    BufferBindingType::Storage { read_only: false }
}

fn custom_binding_limits() -> Limits {
    let mut limits = Limits::defaults();
    limits.min_uniform_buffer_offset_alignment = 32;
    limits.min_storage_buffer_offset_alignment = 64;
    limits.max_uniform_buffer_binding_size = 64;
    limits.max_storage_buffer_binding_size = 128;
    limits
}

// ===========================================================================
// Tests: oracle constants vs pinned upstream bit layout
// ===========================================================================

#[test]
fn oracle_constants_match_pinned_upstream_bit_layout() {
    // wgpu-types/src/texture.rs:185-214.
    assert_eq!(TextureUsages::COPY_SRC.bits(), T_COPY_SRC);
    assert_eq!(TextureUsages::COPY_DST.bits(), T_COPY_DST);
    assert_eq!(TextureUsages::TEXTURE_BINDING.bits(), T_TEXTURE_BINDING);
    assert_eq!(TextureUsages::STORAGE_BINDING.bits(), T_STORAGE_BINDING);
    assert_eq!(TextureUsages::RENDER_ATTACHMENT.bits(), T_RENDER_ATTACHMENT);
    assert_eq!(
        TextureUsages::TRANSIENT_ATTACHMENT.bits(),
        T_TRANSIENT_ATTACHMENT
    );
    assert_eq!(TextureUsages::STORAGE_ATOMIC.bits(), T_STORAGE_ATOMIC);
    assert_eq!(TextureUsages::all().bits(), ALL_TEXTURE_USAGE_BITS);

    // wgpu-types/src/texture/format.rs:1956-1985.
    assert_eq!(
        TextureFormatFeatureFlags::FILTERABLE.bits(),
        FF_FILTERABLE
    );
    assert_eq!(TextureFormatFeatureFlags::MULTISAMPLE_X2.bits(), FF_X2);
    assert_eq!(TextureFormatFeatureFlags::MULTISAMPLE_X4.bits(), FF_X4);
    assert_eq!(TextureFormatFeatureFlags::MULTISAMPLE_X8.bits(), FF_X8);
    assert_eq!(TextureFormatFeatureFlags::MULTISAMPLE_X16.bits(), FF_X16);
    assert_eq!(
        TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE.bits(),
        FF_MULTISAMPLE_RESOLVE
    );
    assert_eq!(
        TextureFormatFeatureFlags::STORAGE_READ_ONLY.bits(),
        FF_STORAGE_READ_ONLY
    );
    assert_eq!(
        TextureFormatFeatureFlags::STORAGE_WRITE_ONLY.bits(),
        FF_STORAGE_WRITE_ONLY
    );
    assert_eq!(
        TextureFormatFeatureFlags::STORAGE_READ_WRITE.bits(),
        FF_STORAGE_READ_WRITE
    );
    assert_eq!(
        TextureFormatFeatureFlags::STORAGE_ATOMIC.bits(),
        FF_STORAGE_ATOMIC
    );
    assert_eq!(TextureFormatFeatureFlags::BLENDABLE.bits(), FF_BLENDABLE);
    assert_eq!(TextureFormatFeatureFlags::KNOWN.bits(), ALL_FF_BITS);

    // wgpu-types/src/buffer.rs:72-119: WebGPU lane bits 0-9.
    assert_eq!(BufferUsages::MAP_READ.bits(), B_MAP_READ);
    assert_eq!(BufferUsages::MAP_WRITE.bits(), B_MAP_WRITE);
    assert_eq!(BufferUsages::COPY_SRC.bits(), B_COPY_SRC);
    assert_eq!(BufferUsages::COPY_DST.bits(), B_COPY_DST);
    assert_eq!(BufferUsages::INDEX.bits(), B_INDEX);
    assert_eq!(BufferUsages::VERTEX.bits(), B_VERTEX);
    assert_eq!(BufferUsages::UNIFORM.bits(), B_UNIFORM);
    assert_eq!(BufferUsages::STORAGE.bits(), B_STORAGE);
    assert_eq!(BufferUsages::INDIRECT.bits(), B_INDIRECT);
    assert_eq!(BufferUsages::QUERY_RESOLVE.bits(), B_QUERY_RESOLVE);
    // Native bits: upstream puts BLAS_INPUT/TLAS_INPUT in a second u32 lane;
    // this port re-homes them in bits 16/17 of a single u32. Only their
    // names and disjointness from the WebGPU bits are meaningful here.
    assert_eq!(BufferUsages::BLAS_INPUT.bits(), B_BLAS_INPUT);
    assert_eq!(BufferUsages::TLAS_INPUT.bits(), B_TLAS_INPUT);
    assert_eq!(BufferUsages::BLAS_INPUT.bits() & 0x3ff, 0);
    assert_eq!(BufferUsages::TLAS_INPUT.bits() & 0x3ff, 0);
    assert_eq!(BufferUsages::KNOWN.bits(), ALL_BUFFER_USAGE_BITS);
    assert_eq!(BufferUsages::KNOWN.bits() & !BufferUsages::KNOWN.bits(), 0);
    assert!(!BufferUsages::KNOWN.contains_unknown_bits());
    assert!(buse(BLAS_INPUT_UNKNOWN).contains_unknown_bits());

    // Feature / downlevel flag constants consulted by validation. These are
    // port-local semantic bits, but the oracle's masks must agree with the
    // names the port exposes.
    assert_eq!(
        Features::TEXTURE_FORMAT_16BIT_NORM.bits(),
        F_16BIT_NORM
    );
    assert_eq!(
        Features::TEXTURE_COMPRESSION_ASTC_HDR.bits(),
        F_ASTC_HDR
    );
    assert_eq!(
        Features::TEXTURE_COMPRESSION_ASTC.bits(),
        F_ASTC
    );
    assert_eq!(Features::TEXTURE_COMPRESSION_BC.bits(), F_BC);
    assert_eq!(Features::TEXTURE_COMPRESSION_ETC2.bits(), F_ETC2);
    assert_eq!(
        Features::TEXTURE_COMPRESSION_BC_SLICED_3D.bits(),
        F_BC_SLICED_3D
    );
    assert_eq!(
        Features::TEXTURE_COMPRESSION_ASTC_SLICED_3D.bits(),
        F_ASTC_SLICED_3D
    );
    assert_eq!(Features::TEXTURE_FORMAT_NV12.bits(), F_NV12);
    assert_eq!(Features::TEXTURE_FORMAT_P010.bits(), F_P010);
    assert_eq!(Features::TEXTURE_INT64_ATOMIC.bits(), F_INT64_ATOMIC);
    assert_eq!(
        Features::DEPTH32FLOAT_STENCIL8.bits(),
        F_DEPTH32FLOAT_STENCIL8
    );
    assert_eq!(Features::MULTISAMPLE_ARRAY.bits(), F_MULTISAMPLE_ARRAY);
    assert_eq!(
        Features::MAPPABLE_PRIMARY_BUFFERS.bits(),
        F_MAPPABLE_PRIMARY_BUFFERS
    );
    assert_eq!(
        Features::UNRESTRICTED_BYTES_PER_ROW.bits(),
        F_UNRESTRICTED_BYTES_PER_ROW
    );
    assert_eq!(
        Features::EXPERIMENTAL_RAY_TRACING_PIPELINES.bits(),
        F_RAY_TRACING_PIPELINES
    );
    assert_eq!(Features::EXPERIMENTAL_RAY_QUERY.bits(), F_RAY_QUERY);
    assert_eq!(
        Features::ACCELERATION_STRUCTURES_ANY.bits(),
        F_ACCELERATION_STRUCTURES_ANY
    );
    assert_eq!(
        Features::ACCELERATION_STRUCTURES_ANY.bits(),
        Features::EXPERIMENTAL_RAY_QUERY.bits()
            | Features::EXPERIMENTAL_RAY_TRACING_PIPELINES.bits()
    );
    assert_eq!(
        Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES.bits(),
        F_ADAPTER_SPECIFIC_FORMAT_FEATURES
    );

    assert_eq!(DownlevelFlags::VIEW_FORMATS.bits(), D_VIEW_FORMATS);
    assert_eq!(
        DownlevelFlags::ARBITRARY_BINDING_VIEW_DIMENSIONS.bits(),
        D_ARBITRARY_BINDING_VIEW_DIMENSIONS
    );
    assert_eq!(
        DownlevelFlags::CUBE_ARRAY_TEXTURES.bits(),
        D_CUBE_ARRAY_TEXTURES
    );
    assert_eq!(
        DownlevelFlags::UNRESTRICTED_INDEX_BUFFER.bits(),
        D_UNRESTRICTED_INDEX_BUFFER
    );
    assert_eq!(
        DownlevelFlags::INDIRECT_EXECUTION.bits(),
        D_INDIRECT_EXECUTION
    );

    // The oracle's limit assumptions (Limits::defaults, wgpu-types/src/limits.rs).
    let limits = Limits::defaults();
    assert_eq!(limits.max_texture_dimension_1d, 8192);
    assert_eq!(limits.max_texture_dimension_2d, 8192);
    assert_eq!(limits.max_texture_dimension_3d, 2048);
    assert_eq!(limits.max_texture_array_layers, 256);
    assert_eq!(limits.max_buffer_size, 256 << 20);
    assert_eq!(limits.max_uniform_buffer_binding_size, 64 << 10);
    assert_eq!(limits.max_storage_buffer_binding_size, 128 << 20);
    assert_eq!(limits.min_uniform_buffer_offset_alignment, 256);
    assert_eq!(limits.min_storage_buffer_offset_alignment, 256);
}

// Unknown bit used by the constant-layout test: above every defined bit.
const BLAS_INPUT_UNKNOWN: u32 = 1 << 31;

// ===========================================================================
// Tests: texture dimension sub-check
// ===========================================================================

#[test]
fn dimension_golden_vectors_match_upstream_order() {
    use TextureDimensionError as TDE;
    use TextureErrorDimension as Axis;

    let limits = Limits::defaults();
    let ok = |dim, size, samples| validate_texture_dimension_size(dim, size, samples, &limits);

    // Success at each limit.
    assert_eq!(ok(Dim::D1, ext(8192, 1, 1), 1), Ok(()));
    assert_eq!(ok(Dim::D2, ext(8192, 8192, 256), 1), Ok(()));
    assert_eq!(ok(Dim::D3, ext(2048, 2048, 2048), 1), Ok(()));

    // Zero before limit, in axis order X then Y then Z.
    assert_eq!(ok(Dim::D2, ext(0, 0, 0), 1), Err(TDE::Zero(Axis::X)));
    assert_eq!(ok(Dim::D2, ext(4, 0, 0), 1), Err(TDE::Zero(Axis::Y)));
    assert_eq!(ok(Dim::D2, ext(4, 4, 0), 1), Err(TDE::Zero(Axis::Z)));
    // X is checked before Y's over-limit value; Y's zero is checked before
    // Z's over-limit value.
    assert_eq!(ok(Dim::D2, ext(0, 8193, 1), 1), Err(TDE::Zero(Axis::X)));
    assert_eq!(ok(Dim::D2, ext(4, 0, 257), 1), Err(TDE::Zero(Axis::Y)));
    assert_eq!(ok(Dim::D2, ext(8193, 0, 1), 1), Err(TDE::LimitExceeded {
        dim: Axis::X,
        given: 8193,
        limit: 8192,
    }));

    // Per-axis limits.
    assert_eq!(ok(Dim::D1, ext(8193, 1, 1), 1), Err(TDE::LimitExceeded {
        dim: Axis::X,
        given: 8193,
        limit: 8192,
    }));
    assert_eq!(ok(Dim::D1, ext(8, 2, 1), 1), Err(TDE::LimitExceeded {
        dim: Axis::Y,
        given: 2,
        limit: 1,
    }));
    assert_eq!(ok(Dim::D1, ext(8, 1, 2), 1), Err(TDE::LimitExceeded {
        dim: Axis::Z,
        given: 2,
        limit: 1,
    }));
    assert_eq!(ok(Dim::D2, ext(8193, 4, 1), 1), Err(TDE::LimitExceeded {
        dim: Axis::X,
        given: 8193,
        limit: 8192,
    }));
    assert_eq!(ok(Dim::D2, ext(4, 8193, 1), 1), Err(TDE::LimitExceeded {
        dim: Axis::Y,
        given: 8193,
        limit: 8192,
    }));
    assert_eq!(ok(Dim::D2, ext(4, 4, 257), 1), Err(TDE::LimitExceeded {
        dim: Axis::Z,
        given: 257,
        limit: 256,
    }));
    assert_eq!(ok(Dim::D3, ext(2049, 4, 4), 1), Err(TDE::LimitExceeded {
        dim: Axis::X,
        given: 2049,
        limit: 2048,
    }));
    assert_eq!(ok(Dim::D3, ext(4, 2049, 4), 1), Err(TDE::LimitExceeded {
        dim: Axis::Y,
        given: 2049,
        limit: 2048,
    }));
    assert_eq!(ok(Dim::D3, ext(4, 4, 2049), 1), Err(TDE::LimitExceeded {
        dim: Axis::Z,
        given: 2049,
        limit: 2048,
    }));

    // Sample count is checked after all three extents.
    assert_eq!(ok(Dim::D2, ext(0, 8193, 0), 0), Err(TDE::Zero(Axis::X)));
    assert_eq!(ok(Dim::D2, ext(4, 4, 1), 0), Err(TDE::InvalidSampleCount(0)));
    assert_eq!(ok(Dim::D2, ext(4, 4, 1), 3), Err(TDE::InvalidSampleCount(3)));
    assert_eq!(ok(Dim::D2, ext(4, 4, 1), 5), Err(TDE::InvalidSampleCount(5)));
    assert_eq!(ok(Dim::D2, ext(4, 4, 1), 33), Err(TDE::InvalidSampleCount(33)));
    // 32 is a power of two and <= the D2 sample limit of 32: the dimension
    // check accepts it (the format sample-count check later rejects it).
    assert_eq!(ok(Dim::D2, ext(4, 4, 1), 32), Ok(()));
    assert_eq!(ok(Dim::D2, ext(4, 4, 1), 16), Ok(()));
    assert_eq!(ok(Dim::D2, ext(4, 4, 1), 2), Ok(()));
    // 1D and 3D have a sample limit of 1.
    assert_eq!(ok(Dim::D1, ext(4, 1, 1), 2), Err(TDE::InvalidSampleCount(2)));
    assert_eq!(ok(Dim::D3, ext(4, 4, 1), 2), Err(TDE::InvalidSampleCount(2)));
    assert_eq!(ok(Dim::D1, ext(4, 1, 1), 1), Ok(()));
    assert_eq!(ok(Dim::D3, ext(4, 4, 1), 1), Ok(()));
}

#[test]
fn dimension_matrix_matches_oracle() {
    let limits = Limits::defaults();
    let dims = [Dim::D1, Dim::D2, Dim::D3];
    let extents = [
        ext(0, 0, 0),
        ext(0, 4, 1),
        ext(4, 0, 1),
        ext(4, 4, 0),
        ext(1, 1, 1),
        ext(4, 4, 1),
        ext(8192, 1, 1),
        ext(8193, 1, 1),
        ext(1, 8192, 1),
        ext(1, 8193, 1),
        ext(1, 1, 256),
        ext(1, 1, 257),
        ext(8192, 8192, 256),
        ext(8193, 8192, 1),
        ext(2048, 2048, 2048),
        ext(2049, 4, 4),
        ext(4, 2049, 4),
        ext(4, 4, 2049),
        ext(0, 8193, 257),
        ext(8193, 0, 257),
        ext(8193, 8193, 257),
    ];
    let samples = [
        0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 128, 255, 256,
        u32::MAX,
    ];

    for &dim in &dims {
        for &size in &extents {
            for &sample_count in &samples {
                let expected = oracle_dimension(dim, size, sample_count, &limits);
                let got = validate_texture_dimension_size(dim, size, sample_count, &limits);
                assert_eq!(
                    got, expected,
                    "dimension verdict for dim={:?} size={:?} samples={}",
                    dim, size, sample_count
                );
            }
        }
    }
}

/// `Extent3d::max_mips` endpoints with `u32::MAX` dimensions
/// (wgpu-types/src/origin_extent.rs:191-203). The oracle's `bit_width` and the
/// port's `leading_zeros` must agree on the 32-bit boundary.
#[test]
fn extent_max_mips_matches_oracle_at_u32_max() {
    assert_eq!(oracle_max_mips(ext(u32::MAX, 1, 1), Dim::D2), 32);
    assert_eq!(oracle_max_mips(ext(1, 1, u32::MAX), Dim::D3), 32);
    assert_eq!(oracle_max_mips(ext(1, 1, u32::MAX), Dim::D2), 1);
    assert_eq!(oracle_max_mips(ext(u32::MAX, u32::MAX, u32::MAX), Dim::D3), 32);
    assert_eq!(oracle_max_mips(ext(u32::MAX, u32::MAX, u32::MAX), Dim::D1), 1);

    assert_eq!(ext(u32::MAX, 1, 1).max_mips(Dim::D2), 32);
    assert_eq!(ext(1, 1, u32::MAX).max_mips(Dim::D3), 32);
    // D2 ignores depth entirely, so the array-layer count changes nothing.
    assert_eq!(ext(1, 1, u32::MAX).max_mips(Dim::D2), 1);
    assert_eq!(ext(u32::MAX, u32::MAX, u32::MAX).max_mips(Dim::D3), 32);
    // D1 always reports 1 regardless of width.
    assert_eq!(ext(u32::MAX, 1, 1).max_mips(Dim::D1), 1);

    assert_eq!(
        ext(u32::MAX, 1, 1).max_mips(Dim::D2),
        oracle_max_mips(ext(u32::MAX, 1, 1), Dim::D2)
    );
    assert_eq!(
        ext(1, 1, u32::MAX).max_mips(Dim::D3),
        oracle_max_mips(ext(1, 1, u32::MAX), Dim::D3)
    );
    assert_eq!(
        ext(1, 1, u32::MAX).max_mips(Dim::D2),
        oracle_max_mips(ext(1, 1, u32::MAX), Dim::D2)
    );
}

// ===========================================================================
// Tests: texture descriptor goldens
// ===========================================================================

#[test]
fn texture_golden_usage_dimensions_and_sample_counts() {
    use CreateTextureError as E;
    use TextureDimensionError as TDE;
    use TextureErrorDimension as Axis;

    run_texture_cases(vec![
        tc(
            "baseline valid descriptor",
            td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Ok(()),
        ),
        tc(
            "empty usage beats a zero extent",
            td(F::Rgba8Unorm, Dim::D2, ext(0, 0, 0), 1, 1, tuse(0)),
            &[],
            ctx_basic(),
            Err(E::InvalidUsage(tuse(0))),
        ),
        tc(
            "unknown usage bit beats a zero extent",
            td(
                F::Rgba8Unorm,
                Dim::D2,
                ext(0, 0, 0),
                1,
                1,
                tuse(T_COPY_DST | (1 << 20)),
            ),
            &[],
            ctx_basic(),
            Err(E::InvalidUsage(tuse(T_COPY_DST | (1 << 20)))),
        ),
        tc(
            "zero X before zero Y",
            td(F::Rgba8Unorm, Dim::D2, ext(0, 0, 0), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDimension(TDE::Zero(Axis::X))),
        ),
        tc(
            "zero Y",
            td(F::Rgba8Unorm, Dim::D2, ext(4, 0, 0), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDimension(TDE::Zero(Axis::Y))),
        ),
        tc(
            "zero Z",
            td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 0), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDimension(TDE::Zero(Axis::Z))),
        ),
        tc(
            "1D height limit is 1",
            td(F::Rgba8Unorm, Dim::D1, ext(8, 2, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDimension(TDE::LimitExceeded {
                dim: Axis::Y,
                given: 2,
                limit: 1,
            })),
        ),
        tc(
            "1D array-layer limit is 1",
            td(F::Rgba8Unorm, Dim::D1, ext(8, 1, 2), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDimension(TDE::LimitExceeded {
                dim: Axis::Z,
                given: 2,
                limit: 1,
            })),
        ),
        tc(
            "2D width limit 8192",
            td(F::Rgba8Unorm, Dim::D2, ext(8193, 4, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDimension(TDE::LimitExceeded {
                dim: Axis::X,
                given: 8193,
                limit: 8192,
            })),
        ),
        tc(
            "2D height limit 8192",
            td(F::Rgba8Unorm, Dim::D2, ext(4, 8193, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDimension(TDE::LimitExceeded {
                dim: Axis::Y,
                given: 8193,
                limit: 8192,
            })),
        ),
        tc(
            "2D array-layer limit 256",
            td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 257), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDimension(TDE::LimitExceeded {
                dim: Axis::Z,
                given: 257,
                limit: 256,
            })),
        ),
        tc(
            "3D depth limit is 2048",
            td(F::Rgba8Unorm, Dim::D3, ext(4, 4, 2049), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDimension(TDE::LimitExceeded {
                dim: Axis::Z,
                given: 2049,
                limit: 2048,
            })),
        ),
        tc(
            "sample count 0",
            td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 1), 1, 0, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDimension(TDE::InvalidSampleCount(0))),
        ),
        tc(
            "sample count 3 is not a power of two",
            td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 1), 1, 3, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDimension(TDE::InvalidSampleCount(3))),
        ),
        tc(
            "sample count 33 exceeds the D2 sample limit",
            td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 1), 1, 33, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDimension(TDE::InvalidSampleCount(33))),
        ),
        tc(
            "1D sample count 2 is rejected by dimension check",
            td(F::Rgba8Unorm, Dim::D1, ext(4, 1, 1), 1, 2, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDimension(TDE::InvalidSampleCount(2))),
        ),
        tc(
            "3D sample count 2 is rejected by dimension check",
            td(F::Rgba8Unorm, Dim::D3, ext(4, 4, 1), 1, 2, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDimension(TDE::InvalidSampleCount(2))),
        ),
    ]);
}

#[test]
fn texture_golden_dimension_gating() {
    use CreateTextureError as E;
    use TextureDimensionError as TDE;

    run_texture_cases(vec![
        tc(
            "depth format in 1D",
            td(F::Depth24Plus, Dim::D1, ext(4, 1, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDepthDimension(Dim::D1, F::Depth24Plus)),
        ),
        tc(
            "depth format in 3D",
            td(F::Depth24Plus, Dim::D3, ext(4, 4, 4), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDepthDimension(Dim::D3, F::Depth24Plus)),
        ),
        tc(
            "combined depth-stencil in 1D",
            td(
                F::Depth24PlusStencil8,
                Dim::D1,
                ext(4, 1, 1),
                1,
                1,
                tuse(T_COPY_DST),
            ),
            &[],
            ctx_basic(),
            Err(E::InvalidDepthDimension(Dim::D1, F::Depth24PlusStencil8)),
        ),
        tc(
            "stencil-only format in 3D",
            td(F::Stencil8, Dim::D3, ext(4, 4, 4), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDepthDimension(Dim::D3, F::Stencil8)),
        ),
        tc(
            "render attachment in 1D is an invalid dimension usage",
            td(
                F::Rgba8Unorm,
                Dim::D1,
                ext(4, 1, 1),
                1,
                1,
                tuse(T_RENDER_ATTACHMENT),
            ),
            &[],
            ctx_basic(),
            Err(E::InvalidDimensionUsages(
                tuse(T_RENDER_ATTACHMENT),
                Dim::D1,
            )),
        ),
        tc(
            "render attachment in 3D is allowed",
            td(
                F::Rgba8Unorm,
                Dim::D3,
                ext(4, 4, 4),
                1,
                1,
                tuse(T_RENDER_ATTACHMENT | T_COPY_DST),
            ),
            &[],
            ctx_basic(),
            Ok(()),
        ),
        tc(
            "transient attachment in 1D",
            td(
                F::Rgba8Unorm,
                Dim::D1,
                ext(4, 1, 1),
                1,
                1,
                tuse(T_TRANSIENT_ATTACHMENT | T_RENDER_ATTACHMENT),
            ),
            &[],
            ctx_transient(),
            Err(E::InvalidDimensionUsages(
                tuse(T_TRANSIENT_ATTACHMENT),
                Dim::D1,
            )),
        ),
        tc(
            "transient attachment in 3D",
            td(
                F::Rgba8Unorm,
                Dim::D3,
                ext(4, 4, 4),
                1,
                1,
                tuse(T_TRANSIENT_ATTACHMENT | T_RENDER_ATTACHMENT),
            ),
            &[],
            ctx_transient(),
            Err(E::InvalidDimensionUsages(
                tuse(T_TRANSIENT_ATTACHMENT),
                Dim::D3,
            )),
        ),
        tc(
            "compressed format in 1D",
            td(F::Bc1RgbaUnorm, Dim::D1, ext(4, 1, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_full(),
            Err(E::InvalidCompressedDimension(Dim::D1, F::Bc1RgbaUnorm)),
        ),
        tc(
            "compressed error precedes the 1D render-attachment error",
            td(
                F::Bc1RgbaUnorm,
                Dim::D1,
                ext(4, 1, 1),
                1,
                1,
                tuse(T_RENDER_ATTACHMENT),
            ),
            &[],
            ctx_full(),
            Err(E::InvalidCompressedDimension(Dim::D1, F::Bc1RgbaUnorm)),
        ),
        tc(
            "ETC2 in 1D is also an invalid compressed dimension",
            td(F::Etc2Rgb8Unorm, Dim::D1, ext(4, 1, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_full(),
            Err(E::InvalidCompressedDimension(Dim::D1, F::Etc2Rgb8Unorm)),
        ),
        tc(
            "ASTC in 1D is an invalid compressed dimension",
            td(
                F::Astc {
                    block: AstcBlock::B4x4,
                    channel: AstcChannel::Unorm,
                },
                Dim::D1,
                ext(4, 1, 1),
                1,
                1,
                tuse(T_COPY_DST),
            ),
            &[],
            ctx_full(),
            Err(E::InvalidCompressedDimension(
                Dim::D1,
                F::Astc {
                    block: AstcBlock::B4x4,
                    channel: AstcChannel::Unorm,
                },
            )),
        ),
        tc(
            "depth dimension error precedes the transient usage error",
            td(
                F::Depth24Plus,
                Dim::D1,
                ext(4, 1, 1),
                1,
                1,
                tuse(T_TRANSIENT_ATTACHMENT | T_RENDER_ATTACHMENT),
            ),
            &[],
            ctx_transient(),
            Err(E::InvalidDepthDimension(Dim::D1, F::Depth24Plus)),
        ),
        tc(
            "a D1 size with height > 1 is a limit error before depth-dimension",
            td(F::Depth24Plus, Dim::D1, ext(4, 2, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidDimension(TDE::LimitExceeded {
                dim: TextureErrorDimension::Y,
                given: 2,
                limit: 1,
            })),
        ),
    ]);
}

#[test]
fn texture_golden_compression_mips_and_multites() {
    use CreateTextureError as E;
    use TextureDimensionError as TDE;

    let base = |format, size| td(format, Dim::D2, size, 1, 1, tuse(T_COPY_DST));

    run_texture_cases(vec![
        tc(
            "BC width must be a block multiple",
            base(F::Bc1RgbaUnorm, ext(6, 4, 1)),
            &[],
            ctx_full(),
            Err(E::InvalidDimension(TDE::NotMultipleOfBlockWidth {
                width: 6,
                block_width: 4,
                format: F::Bc1RgbaUnorm,
            })),
        ),
        tc(
            "BC height must be a block multiple",
            base(F::Bc1RgbaUnorm, ext(4, 6, 1)),
            &[],
            ctx_full(),
            Err(E::InvalidDimension(TDE::NotMultipleOfBlockHeight {
                height: 6,
                block_height: 4,
                format: F::Bc1RgbaUnorm,
            })),
        ),
        tc(
            "BC width error precedes BC height error",
            base(F::Bc1RgbaUnorm, ext(6, 6, 1)),
            &[],
            ctx_full(),
            Err(E::InvalidDimension(TDE::NotMultipleOfBlockWidth {
                width: 6,
                block_width: 4,
                format: F::Bc1RgbaUnorm,
            })),
        ),
        tc(
            "BC requires TEXTURE_COMPRESSION_BC (after block multiples)",
            base(F::Bc1RgbaUnorm, ext(4, 4, 1)),
            &[],
            ctx_basic(),
            Err(E::MissingFeatures(F::Bc1RgbaUnorm, feat(F_BC))),
        ),
        tc(
            "BC with its feature is accepted",
            base(F::Bc1RgbaUnorm, ext(4, 4, 1)),
            &[],
            tctx(F_BC, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Ok(()),
        ),
        tc(
            "BC7 has the same BC feature requirement",
            base(F::Bc7RgbaUnorm, ext(4, 4, 1)),
            &[],
            tctx(F_BC, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Ok(()),
        ),
        tc(
            "ETC2 needs TEXTURE_COMPRESSION_ETC2, not BC",
            base(F::Etc2Rgb8Unorm, ext(4, 4, 1)),
            &[],
            tctx(F_BC, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Err(E::MissingFeatures(F::Etc2Rgb8Unorm, feat(F_ETC2))),
        ),
        tc(
            "ETC2 with its feature is accepted",
            base(F::Etc2Rgb8Unorm, ext(4, 4, 1)),
            &[],
            tctx(F_ETC2, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Ok(()),
        ),
        tc(
            "ASTC 4x4 Unorm needs TEXTURE_COMPRESSION_ASTC",
            base(
                F::Astc {
                    block: AstcBlock::B4x4,
                    channel: AstcChannel::Unorm,
                },
                ext(4, 4, 1),
            ),
            &[],
            ctx_basic(),
            Err(E::MissingFeatures(
                F::Astc {
                    block: AstcBlock::B4x4,
                    channel: AstcChannel::Unorm,
                },
                feat(F_ASTC),
            )),
        ),
        tc(
            "ASTC 5x4 block uses width multiple 5",
            base(
                F::Astc {
                    block: AstcBlock::B5x4,
                    channel: AstcChannel::Hdr,
                },
                ext(4, 4, 1),
            ),
            &[],
            ctx_full(),
            Err(E::InvalidDimension(TDE::NotMultipleOfBlockWidth {
                width: 4,
                block_width: 5,
                format: F::Astc {
                    block: AstcBlock::B5x4,
                    channel: AstcChannel::Hdr,
                },
            })),
        ),
        tc(
            "3D BC needs BC_SLICED_3D, before the base BC feature check",
            td(F::Bc1RgbaUnorm, Dim::D3, ext(4, 4, 2), 1, 1, tuse(T_COPY_DST)),
            &[],
            tctx(F_BC, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Err(E::MissingFeatures(
                F::Bc1RgbaUnorm,
                feat(F_BC_SLICED_3D),
            )),
        ),
        tc(
            "3D BC with BC + BC_SLICED_3D is accepted",
            td(F::Bc1RgbaUnorm, Dim::D3, ext(4, 4, 2), 1, 1, tuse(T_COPY_DST)),
            &[],
            tctx(F_BC | F_BC_SLICED_3D, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Ok(()),
        ),
        tc(
            "3D BC with only BC_SLICED_3D reaches the base feature check",
            td(F::Bc1RgbaUnorm, Dim::D3, ext(4, 4, 2), 1, 1, tuse(T_COPY_DST)),
            &[],
            tctx(
                F_BC_SLICED_3D,
                0,
                BASIC_ALLOWED,
                FF_X4,
                Limits::defaults(),
            ),
            Err(E::MissingFeatures(F::Bc1RgbaUnorm, feat(F_BC))),
        ),
        tc(
            "3D BC block-multiple error precedes the sliced-3D feature error",
            td(F::Bc1RgbaUnorm, Dim::D3, ext(4, 6, 2), 1, 1, tuse(T_COPY_DST)),
            &[],
            tctx(F_BC, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Err(E::InvalidDimension(TDE::NotMultipleOfBlockHeight {
                height: 6,
                block_height: 4,
                format: F::Bc1RgbaUnorm,
            })),
        ),
        tc(
            "3D ETC2 is an invalid compressed dimension",
            td(
                F::Etc2Rgb8Unorm,
                Dim::D3,
                ext(4, 4, 2),
                1,
                1,
                tuse(T_COPY_DST),
            ),
            &[],
            tctx(F_ETC2, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Err(E::InvalidCompressedDimension(Dim::D3, F::Etc2Rgb8Unorm)),
        ),
        tc(
            "3D ASTC needs ASTC_SLICED_3D",
            td(
                F::Astc {
                    block: AstcBlock::B4x4,
                    channel: AstcChannel::Unorm,
                },
                Dim::D3,
                ext(4, 4, 2),
                1,
                1,
                tuse(T_COPY_DST),
            ),
            &[],
            tctx(F_ASTC, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Err(E::MissingFeatures(
                F::Astc {
                    block: AstcBlock::B4x4,
                    channel: AstcChannel::Unorm,
                },
                feat(F_ASTC_SLICED_3D),
            )),
        ),
        tc(
            "3D ASTC HDR with ASTC_HDR + ASTC_SLICED_3D is accepted",
            td(
                F::Astc {
                    block: AstcBlock::B5x4,
                    channel: AstcChannel::Hdr,
                },
                Dim::D3,
                ext(5, 4, 2),
                1,
                1,
                tuse(T_COPY_DST),
            ),
            &[],
            tctx(
                F_ASTC_HDR | F_ASTC_SLICED_3D,
                0,
                BASIC_ALLOWED,
                FF_X4,
                Limits::defaults(),
            ),
            Ok(()),
        ),
        tc(
            "3D ASTC HDR needs ASTC_HDR in addition to ASTC_SLICED_3D",
            td(
                F::Astc {
                    block: AstcBlock::B5x4,
                    channel: AstcChannel::Hdr,
                },
                Dim::D3,
                ext(5, 4, 2),
                1,
                1,
                tuse(T_COPY_DST),
            ),
            &[],
            tctx(
                F_ASTC_SLICED_3D,
                0,
                BASIC_ALLOWED,
                FF_X4,
                Limits::defaults(),
            ),
            Err(E::MissingFeatures(
                F::Astc {
                    block: AstcBlock::B5x4,
                    channel: AstcChannel::Hdr,
                },
                feat(F_ASTC_HDR),
            )),
        ),
        tc(
            "mip count 0",
            td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 1), 0, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidMipLevelCount {
                requested: 0,
                maximum: 3,
            }),
        ),
        tc(
            "mip count 4 for a 4x4 texture (max 3)",
            td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 1), 4, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidMipLevelCount {
                requested: 4,
                maximum: 3,
            }),
        ),
        tc(
            "1x1 supports exactly one mip",
            td(F::Rgba8Unorm, Dim::D2, ext(1, 1, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Ok(()),
        ),
        tc(
            "1x1 with two mips",
            td(F::Rgba8Unorm, Dim::D2, ext(1, 1, 1), 2, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidMipLevelCount {
                requested: 2,
                maximum: 1,
            }),
        ),
        tc(
            "3D max mips includes depth (4x4x4 -> 3)",
            td(F::Rgba8Unorm, Dim::D3, ext(4, 4, 4), 3, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Ok(()),
        ),
        tc(
            "3D mip count 4 for 4x4x4",
            td(F::Rgba8Unorm, Dim::D3, ext(4, 4, 4), 4, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidMipLevelCount {
                requested: 4,
                maximum: 3,
            }),
        ),
        tc(
            "1D max mips is always 1",
            td(F::Rgba8Unorm, Dim::D1, ext(4, 1, 1), 2, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidMipLevelCount {
                requested: 2,
                maximum: 1,
            }),
        ),
        tc(
            "8192x8192 supports 14 mips",
            td(F::Rgba8Unorm, Dim::D2, ext(8192, 8192, 1), 14, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Ok(()),
        ),
        tc(
            "8192x8192 with 15 mips",
            td(F::Rgba8Unorm, Dim::D2, ext(8192, 8192, 1), 15, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::InvalidMipLevelCount {
                requested: 15,
                maximum: 14,
            }),
        ),
    ]);

    // Mip count is capped at MAX_MIP_LEVELS == 16 even when the extent would
    // allow more (needs a limit above the default 8192).
    let mut big = Limits::defaults();
    big.max_texture_dimension_2d = 1_000_000;
    let big_ctx = tctx(0, 0, BASIC_ALLOWED, FF_X4, big);
    run_texture_cases(vec![
        tc(
            "65536x1 accepts 16 mips (capped at 16)",
            td(F::Rgba8Unorm, Dim::D2, ext(65536, 1, 1), 16, 1, tuse(T_COPY_DST)),
            &[],
            tctx(0, 0, BASIC_ALLOWED, FF_X4, {
                let mut l = Limits::defaults();
                l.max_texture_dimension_2d = 1_000_000;
                l
            }),
            Ok(()),
        ),
        tc(
            "65536x1 rejects 17 mips with maximum 16",
            td(F::Rgba8Unorm, Dim::D2, ext(65536, 1, 1), 17, 1, tuse(T_COPY_DST)),
            &[],
            big_ctx,
            Err(E::InvalidMipLevelCount {
                requested: 17,
                maximum: 16,
            }),
        ),
    ]);
}

#[test]
fn texture_golden_multi_planar_and_format_features() {
    use CreateTextureError as E;
    use TextureDimensionError as TDE;

    let nv12_ctx = tctx(F_NV12, 0, BASIC_ALLOWED, FF_X4, Limits::defaults());
    let p010_ctx = tctx(F_P010, 0, BASIC_ALLOWED, FF_X4, Limits::defaults());
    let p010_full = tctx(
        F_P010 | F_16BIT_NORM,
        0,
        BASIC_ALLOWED,
        FF_X4,
        Limits::defaults(),
    );

    run_texture_cases(vec![
        tc(
            "NV12 requires TEXTURE_FORMAT_NV12",
            td(F::NV12, Dim::D2, ext(2, 2, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::MissingFeatures(F::NV12, feat(F_NV12))),
        ),
        tc(
            "NV12 with its feature is accepted",
            td(F::NV12, Dim::D2, ext(2, 2, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            tctx(F_NV12, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Ok(()),
        ),
        tc(
            "NV12 mips=2 shifts the width multiple to 4 (width 2 fails)",
            td(F::NV12, Dim::D2, ext(2, 2, 1), 2, 1, tuse(T_COPY_DST)),
            &[],
            tctx(F_NV12, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Err(E::InvalidDimension(TDE::WidthNotMultipleOf {
                width: 2,
                multiple: 4,
                format: F::NV12,
            })),
        ),
        tc(
            "NV12 mips=2, width 4, height 2 -> height multiple 4 fails",
            td(F::NV12, Dim::D2, ext(4, 2, 1), 2, 1, tuse(T_COPY_DST)),
            &[],
            tctx(F_NV12, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Err(E::InvalidDimension(TDE::HeightNotMultipleOf {
                height: 2,
                multiple: 4,
                format: F::NV12,
            })),
        ),
        tc(
            "NV12 mips=2, 4x4 satisfies the shifted multiple",
            td(F::NV12, Dim::D2, ext(4, 4, 1), 2, 1, tuse(T_COPY_DST)),
            &[],
            tctx(F_NV12, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Ok(()),
        ),
        tc(
            "P010 base feature P010 is checked before the plane feature",
            td(F::P010, Dim::D2, ext(2, 2, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            tctx(F_16BIT_NORM, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Err(E::MissingFeatures(F::P010, feat(F_P010))),
        ),
        tc(
            "P010 plane 0 (R16Unorm) requires TEXTURE_FORMAT_16BIT_NORM",
            td(F::P010, Dim::D2, ext(2, 2, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            tctx(F_P010, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Err(E::MissingFeatures(F::P010, feat(F_16BIT_NORM))),
        ),
        tc(
            "P010 with P010 + 16BIT_NORM is accepted",
            td(F::P010, Dim::D2, ext(2, 2, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            tctx(
                F_P010 | F_16BIT_NORM,
                0,
                BASIC_ALLOWED,
                FF_X4,
                Limits::defaults(),
            ),
            Ok(()),
        ),
        tc(
            "R16Unorm requires TEXTURE_FORMAT_16BIT_NORM",
            td(F::R16Unorm, Dim::D2, ext(4, 4, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::MissingFeatures(F::R16Unorm, feat(F_16BIT_NORM))),
        ),
        tc(
            "R16Unorm with its feature is accepted",
            td(F::R16Unorm, Dim::D2, ext(4, 4, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            tctx(F_16BIT_NORM, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Ok(()),
        ),
        tc(
            "R64Uint requires TEXTURE_INT64_ATOMIC",
            td(F::R64Uint, Dim::D2, ext(4, 4, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            ctx_basic(),
            Err(E::MissingFeatures(F::R64Uint, feat(F_INT64_ATOMIC))),
        ),
        tc(
            "Depth32FloatStencil8 requires DEPTH32FLOAT_STENCIL8",
            td(
                F::Depth32FloatStencil8,
                Dim::D2,
                ext(4, 4, 1),
                1,
                1,
                tuse(T_COPY_DST),
            ),
            &[],
            ctx_basic(),
            Err(E::MissingFeatures(
                F::Depth32FloatStencil8,
                feat(F_DEPTH32FLOAT_STENCIL8),
            )),
        ),
        tc(
            "Depth32FloatStencil8 with its feature is accepted",
            td(
                F::Depth32FloatStencil8,
                Dim::D2,
                ext(4, 4, 1),
                1,
                1,
                tuse(T_COPY_DST),
            ),
            &[],
            tctx(
                F_DEPTH32FLOAT_STENCIL8,
                0,
                BASIC_ALLOWED,
                FF_X4,
                Limits::defaults(),
            ),
            Ok(()),
        ),
        tc(
            "NV12 in D1 bypasses compressed checks but still checks size multiples",
            td(F::NV12, Dim::D1, ext(2, 1, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            nv12_ctx,
            Err(E::InvalidDimension(TDE::HeightNotMultipleOf {
                height: 1,
                multiple: 2,
                format: F::NV12,
            })),
        ),
        tc(
            "P010 in D1 also reaches the size-multiple check",
            td(F::P010, Dim::D1, ext(2, 1, 1), 1, 1, tuse(T_COPY_DST)),
            &[],
            p010_ctx.clone(),
            Err(E::InvalidDimension(TDE::HeightNotMultipleOf {
                height: 1,
                multiple: 2,
                format: F::P010,
            })),
        ),
        tc(
            "NV12 in D3 passes descriptor validation (is_compressed is false)",
            td(F::NV12, Dim::D3, ext(4, 4, 2), 1, 1, tuse(T_COPY_DST)),
            &[],
            tctx(F_NV12, 0, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Ok(()),
        ),
        tc(
            "P010 in D3 passes descriptor validation (is_compressed is false)",
            td(F::P010, Dim::D3, ext(4, 4, 2), 1, 1, tuse(T_COPY_DST)),
            &[],
            p010_full,
            Ok(()),
        ),
    ]);
}

#[test]
fn texture_golden_transient_attachments() {
    use CreateTextureError as E;

    let tr = |format, size, mips| {
        td(
            format,
            Dim::D2,
            size,
            mips,
            1,
            tuse(T_TRANSIENT_ATTACHMENT | T_RENDER_ATTACHMENT),
        )
    };

    run_texture_cases(vec![
        tc(
            "valid transient attachment",
            tr(F::Rgba8Unorm, ext(4, 4, 1), 1),
            &[],
            ctx_transient(),
            Ok(()),
        ),
        tc(
            "transient usage must be exactly TRANSIENT|RENDER",
            td(
                F::Rgba8Unorm,
                Dim::D2,
                ext(4, 4, 1),
                1,
                1,
                tuse(T_TRANSIENT_ATTACHMENT | T_RENDER_ATTACHMENT | T_COPY_DST),
            ),
            &[],
            ctx_transient(),
            Err(E::InvalidTransientTextureUsage(tuse(
                T_TRANSIENT_ATTACHMENT | T_RENDER_ATTACHMENT | T_COPY_DST,
            ))),
        ),
        tc(
            "transient mips must be 1",
            tr(F::Rgba8Unorm, ext(4, 4, 1), 2),
            &[],
            ctx_transient(),
            Err(E::InvalidTransientTextureMipLevelCount(2)),
        ),
        tc(
            "transient layers must be 1",
            tr(F::Rgba8Unorm, ext(4, 4, 2), 1),
            &[],
            ctx_transient(),
            Err(E::InvalidTransientTextureLayerCount(2)),
        ),
        tc(
            "transient view formats must be empty",
            tr(F::Rgba8Unorm, ext(4, 4, 1), 1),
            &[F::Rgba8Unorm],
            ctx_transient(),
            Err(E::InvalidTransientTextureViewFormats),
        ),
        tc(
            "transient view-format rule precedes sRGB compatibility",
            tr(F::Rgba8Unorm, ext(4, 4, 1), 1),
            &[F::Bgra8Unorm],
            ctx_transient(),
            Err(E::InvalidTransientTextureViewFormats),
        ),
        tc(
            "transient rules precede required-feature checks",
            tr(F::R64Uint, ext(4, 4, 1), 1),
            &[],
            ctx_transient(),
            Err(E::MissingFeatures(F::R64Uint, feat(F_INT64_ATOMIC))),
        ),
        tc(
            "transient rules precede allowed-usage checks",
            tr(F::Rgba8Unorm, ext(4, 4, 1), 1),
            &[],
            tctx(
                0,
                0,
                T_RENDER_ATTACHMENT, // TRANSIENT_ATTACHMENT not allowed
                FF_X4,
                Limits::defaults(),
            ),
            Err(E::InvalidFormatUsages(
                tuse(T_TRANSIENT_ATTACHMENT),
                F::Rgba8Unorm,
            )),
        ),
        tc(
            "transient mip error is reported before layer and view-format errors",
            tr(F::Rgba8Unorm, ext(4, 4, 2), 2),
            &[F::Rgba8Unorm],
            ctx_transient(),
            Err(E::InvalidTransientTextureMipLevelCount(2)),
        ),
        tc(
            "transient layer error is reported before the view-format error",
            tr(F::Rgba8Unorm, ext(4, 4, 2), 1),
            &[F::Rgba8Unorm],
            ctx_transient(),
            Err(E::InvalidTransientTextureLayerCount(2)),
        ),
    ]);
}

#[test]
fn texture_golden_allowed_usages_view_formats_and_binding_view_dimension() {
    use CreateTextureError as E;

    let basic = |size, usage| td(F::Rgba8Unorm, Dim::D2, size, 1, 1, usage);

    run_texture_cases(vec![
        // ---- allowed usages (step 11) -------------------------------------
        tc(
            "disallowed usage is reported as the missing difference",
            td(
                F::Rgba8Unorm,
                Dim::D2,
                ext(4, 4, 1),
                1,
                1,
                tuse(T_COPY_DST | T_TEXTURE_BINDING),
            ),
            &[],
            tctx(
                0,
                0,
                T_COPY_DST | T_RENDER_ATTACHMENT,
                FF_X4,
                Limits::defaults(),
            ),
            Err(E::InvalidFormatUsages(
                tuse(T_TEXTURE_BINDING),
                F::Rgba8Unorm,
            )),
        ),
        tc(
            "missing allowed-usage difference is computed with bit difference",
            td(
                F::Rgba8Unorm,
                Dim::D2,
                ext(4, 4, 1),
                1,
                1,
                tuse(T_COPY_DST | T_STORAGE_BINDING | T_RENDER_ATTACHMENT),
            ),
            &[],
            tctx(
                0,
                0,
                T_COPY_DST | T_RENDER_ATTACHMENT,
                FF_X4,
                Limits::defaults(),
            ),
            Err(E::InvalidFormatUsages(
                tuse(T_STORAGE_BINDING),
                F::Rgba8Unorm,
            )),
        ),
        tc(
            "allowed-usage check follows MSAA checks",
            td(
                F::Rgba8Unorm,
                Dim::D2,
                ext(4, 4, 1),
                1,
                4,
                tuse(T_RENDER_ATTACHMENT),
            ),
            &[],
            tctx(0, 0, T_COPY_DST, FF_X4, Limits::defaults()),
            Err(E::InvalidFormatUsages(
                tuse(T_RENDER_ATTACHMENT),
                F::Rgba8Unorm,
            )),
        ),
        tc(
            "required-feature error precedes allowed-usage check",
            td(F::Bc1RgbaUnorm, Dim::D2, ext(4, 4, 1), 1, 1, tuse(T_RENDER_ATTACHMENT)),
            &[],
            tctx(0, 0, T_COPY_DST, FF_X4, Limits::defaults()),
            Err(E::MissingFeatures(F::Bc1RgbaUnorm, feat(F_BC))),
        ),

        // ---- view formats (step 12) --------------------------------------
        tc(
            "self view format needs no VIEW_FORMATS downlevel flag",
            basic(ext(4, 4, 1), tuse(T_COPY_DST)),
            &[F::Rgba8Unorm],
            ctx_basic(),
            Ok(()),
        ),
        tc(
            "sRGB sibling view format needs VIEW_FORMATS",
            basic(ext(4, 4, 1), tuse(T_COPY_DST)),
            &[F::Rgba8UnormSrgb],
            ctx_basic(),
            Err(E::MissingDownlevelFlags(down(D_VIEW_FORMATS))),
        ),
        tc(
            "sRGB sibling view format with VIEW_FORMATS is accepted",
            basic(ext(4, 4, 1), tuse(T_COPY_DST)),
            &[F::Rgba8UnormSrgb],
            tctx(0, D_VIEW_FORMATS, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Ok(()),
        ),
        tc(
            "non-sRGB-sibling view format is invalid even with VIEW_FORMATS",
            basic(ext(4, 4, 1), tuse(T_COPY_DST)),
            &[F::Bgra8Unorm],
            tctx(0, D_VIEW_FORMATS, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Err(E::InvalidViewFormat(F::Bgra8Unorm, F::Rgba8Unorm)),
        ),
        tc(
            "view-format feature check precedes the sRGB-sibling check",
            basic(ext(4, 4, 1), tuse(T_COPY_DST)),
            &[F::R16Unorm],
            tctx(0, D_VIEW_FORMATS, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Err(E::MissingFeatures(F::R16Unorm, feat(F_16BIT_NORM))),
        ),
        tc(
            "first invalid sRGB sibling in the list wins",
            basic(ext(4, 4, 1), tuse(T_COPY_DST)),
            &[F::Rgba8UnormSrgb, F::Bgra8Unorm],
            ctx_basic(),
            Err(E::InvalidViewFormat(F::Bgra8Unorm, F::Rgba8Unorm)),
        ),
        tc(
            "view format feature check is per format, in list order",
            basic(ext(4, 4, 1), tuse(T_COPY_DST)),
            &[F::Rgba8UnormSrgb, F::R64Uint],
            tctx(0, D_VIEW_FORMATS, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Err(E::MissingFeatures(F::R64Uint, feat(F_INT64_ATOMIC))),
        ),
        tc(
            "self entry followed by an invalid format reports the invalid one",
            basic(ext(4, 4, 1), tuse(T_COPY_DST)),
            &[F::Rgba8Unorm, F::Bgra8Unorm],
            ctx_basic(),
            Err(E::InvalidViewFormat(F::Bgra8Unorm, F::Rgba8Unorm)),
        ),
        tc(
            "duplicate sRGB sibling view formats are accepted",
            basic(ext(4, 4, 1), tuse(T_COPY_DST)),
            &[F::Rgba8UnormSrgb, F::Rgba8UnormSrgb],
            tctx(0, D_VIEW_FORMATS, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Ok(()),
        ),
        tc(
            "sRGB base format accepts its non-sRGB sibling only with VIEW_FORMATS",
            td(
                F::Rgba8UnormSrgb,
                Dim::D2,
                ext(4, 4, 1),
                1,
                1,
                tuse(T_COPY_DST),
            ),
            &[F::Rgba8Unorm],
            ctx_basic(),
            Err(E::MissingDownlevelFlags(down(D_VIEW_FORMATS))),
        ),
        tc(
            "sRGB base format accepts its non-sRGB sibling with VIEW_FORMATS",
            td(
                F::Rgba8UnormSrgb,
                Dim::D2,
                ext(4, 4, 1),
                1,
                1,
                tuse(T_COPY_DST),
            ),
            &[F::Rgba8Unorm],
            tctx(0, D_VIEW_FORMATS, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Ok(()),
        ),
        tc(
            "Rgba8UnormSrgb and Bgra8UnormSrgb are not siblings",
            td(
                F::Rgba8UnormSrgb,
                Dim::D2,
                ext(4, 4, 1),
                1,
                1,
                tuse(T_COPY_DST),
            ),
            &[F::Bgra8UnormSrgb],
            tctx(0, D_VIEW_FORMATS, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Err(E::InvalidViewFormat(F::Bgra8UnormSrgb, F::Rgba8UnormSrgb)),
        ),
        tc(
            "view-format check precedes the binding-view-dimension check",
            with_bvd(
                td(
                    F::Rgba8Unorm,
                    Dim::D2,
                    ext(4, 4, 2),
                    1,
                    1,
                    tuse(T_COPY_DST),
                ),
                View::Cube,
            ),
            &[F::Bgra8Unorm],
            ctx_basic(),
            Err(E::InvalidViewFormat(F::Bgra8Unorm, F::Rgba8Unorm)),
        ),
        // ---- duplicate view_formats (gap vectors from upstream-test-vectors.md) ----
        tc(
            "duplicate self view formats need no VIEW_FORMATS downlevel flag",
            basic(ext(4, 4, 1), tuse(T_COPY_DST)),
            &[F::Rgba8Unorm, F::Rgba8Unorm],
            ctx_basic(),
            Ok(()),
        ),
        tc(
            "self, sibling, self view formats are accepted with VIEW_FORMATS",
            basic(ext(4, 4, 1), tuse(T_COPY_DST)),
            &[F::Rgba8Unorm, F::Rgba8UnormSrgb, F::Rgba8Unorm],
            tctx(0, D_VIEW_FORMATS, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Ok(()),
        ),
        tc(
            "duplicate non-self sibling view formats still need VIEW_FORMATS",
            basic(ext(4, 4, 1), tuse(T_COPY_DST)),
            &[F::Rgba8UnormSrgb, F::Rgba8UnormSrgb],
            ctx_basic(),
            Err(E::MissingDownlevelFlags(down(D_VIEW_FORMATS))),
        ),
        tc(
            "sRGB base with duplicate Unorm views needs VIEW_FORMATS",
            td(
                F::Rgba8UnormSrgb,
                Dim::D2,
                ext(4, 4, 1),
                1,
                1,
                tuse(T_COPY_DST),
            ),
            &[F::Rgba8Unorm, F::Rgba8Unorm],
            ctx_basic(),
            Err(E::MissingDownlevelFlags(down(D_VIEW_FORMATS))),
        ),
        tc(
            "duplicate incompatible view formats still report InvalidViewFormat",
            basic(ext(4, 4, 1), tuse(T_COPY_DST)),
            &[F::Bgra8Unorm, F::Bgra8Unorm],
            tctx(0, D_VIEW_FORMATS, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Err(E::InvalidViewFormat(F::Bgra8Unorm, F::Rgba8Unorm)),
        ),
        tc(
            "duplicate view formats with a missing feature report it first",
            basic(ext(4, 4, 1), tuse(T_COPY_DST)),
            &[F::Bc1RgbaUnorm, F::Bc1RgbaUnorm],
            ctx_basic(),
            Err(E::MissingFeatures(F::Bc1RgbaUnorm, feat(F_BC))),
        ),
        tc(
            "a valid first view does not mask a later entry's missing feature",
            basic(ext(4, 4, 1), tuse(T_COPY_DST)),
            &[F::Rgba8UnormSrgb, F::Bc1RgbaUnorm, F::Bc1RgbaUnorm],
            tctx(0, D_VIEW_FORMATS, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Err(E::MissingFeatures(F::Bc1RgbaUnorm, feat(F_BC))),
        ),
        tc(
            "with feature present, duplicate BC views fail the sRGB-sibling check",
            basic(ext(4, 4, 1), tuse(T_COPY_DST)),
            &[F::Bc1RgbaUnorm, F::Bc1RgbaUnorm],
            tctx(
                F_BC,
                D_VIEW_FORMATS,
                BASIC_ALLOWED,
                FF_X4,
                Limits::defaults(),
            ),
            Err(E::InvalidViewFormat(F::Bc1RgbaUnorm, F::Rgba8Unorm)),
        ),

        // ---- texture_binding_view_dimension (step 13) --------------------
        tc(
            "D2 binding view dimension requires one layer",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 2), 1, 1, tuse(T_COPY_DST)),
                View::D2,
            ),
            &[],
            ctx_basic(),
            Err(E::InvalidTextureBindingViewDimension(
                TextureBindingViewDimensionError::InvalidLayerCount {
                    dimension: View::D2,
                    required: 1,
                    actual: 2,
                },
            )),
        ),
        tc(
            "D2 binding view dimension with one layer is accepted",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 1), 1, 1, tuse(T_COPY_DST)),
                View::D2,
            ),
            &[],
            ctx_basic(),
            Ok(()),
        ),
        tc(
            "Cube binding view dimension requires six layers",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 5), 1, 1, tuse(T_COPY_DST)),
                View::Cube,
            ),
            &[],
            ctx_basic(),
            Err(E::InvalidTextureBindingViewDimension(
                TextureBindingViewDimensionError::InvalidLayerCount {
                    dimension: View::Cube,
                    required: 6,
                    actual: 5,
                },
            )),
        ),
        tc(
            "Cube binding view dimension with six layers is accepted",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 6), 1, 1, tuse(T_COPY_DST)),
                View::Cube,
            ),
            &[],
            ctx_basic(),
            Ok(()),
        ),
        tc(
            "Cube binding view dimension on a non-square texture is descriptor-valid",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(8, 4, 6), 1, 1, tuse(T_COPY_DST)),
                View::Cube,
            ),
            &[],
            ctx_basic(),
            Ok(()),
        ),
        tc(
            "Cube binding view dimension ignores a 7-layer texture",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 7), 1, 1, tuse(T_COPY_DST)),
                View::Cube,
            ),
            &[],
            ctx_basic(),
            Err(E::InvalidTextureBindingViewDimension(
                TextureBindingViewDimensionError::InvalidLayerCount {
                    dimension: View::Cube,
                    required: 6,
                    actual: 7,
                },
            )),
        ),
        tc(
            "CubeArray requires CUBE_ARRAY_TEXTURES first",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 12), 1, 1, tuse(T_COPY_DST)),
                View::CubeArray,
            ),
            &[],
            ctx_basic(),
            Err(E::MissingDownlevelFlags(down(D_CUBE_ARRAY_TEXTURES))),
        ),
        tc(
            "CubeArray layer count must be a multiple of 6",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 7), 1, 1, tuse(T_COPY_DST)),
                View::CubeArray,
            ),
            &[],
            tctx(0, D_CUBE_ARRAY_TEXTURES, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Err(E::InvalidTextureBindingViewDimension(
                TextureBindingViewDimensionError::InvalidCubeArrayLayerCount(7),
            )),
        ),
        tc(
            "CubeArray with CUBE_ARRAY_TEXTURES and 12 layers is accepted",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 12), 1, 1, tuse(T_COPY_DST)),
                View::CubeArray,
            ),
            &[],
            tctx(0, D_CUBE_ARRAY_TEXTURES, BASIC_ALLOWED, FF_X4, Limits::defaults()),
            Ok(()),
        ),
        tc(
            "ARBITRARY_BINDING_VIEW_DIMENSIONS skips the CubeArray downlevel check",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 12), 1, 1, tuse(T_COPY_DST)),
                View::CubeArray,
            ),
            &[],
            tctx(
                0,
                D_ARBITRARY_BINDING_VIEW_DIMENSIONS,
                BASIC_ALLOWED,
                FF_X4,
                Limits::defaults(),
            ),
            Ok(()),
        ),
        tc(
            "ARBITRARY_BINDING_VIEW_DIMENSIONS also skips the layer-multiple check",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(8, 8, 3), 1, 1, tuse(T_COPY_DST)),
                View::CubeArray,
            ),
            &[],
            tctx(
                0,
                D_ARBITRARY_BINDING_VIEW_DIMENSIONS,
                BASIC_ALLOWED,
                FF_X4,
                Limits::defaults(),
            ),
            Ok(()),
        ),
        tc(
            "ARBITRARY_BINDING_VIEW_DIMENSIONS skips CubeArray with 6 layers and no cube flag",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(8, 8, 6), 1, 1, tuse(T_COPY_DST)),
                View::CubeArray,
            ),
            &[],
            tctx(
                0,
                D_ARBITRARY_BINDING_VIEW_DIMENSIONS,
                BASIC_ALLOWED,
                FF_X4,
                Limits::defaults(),
            ),
            Ok(()),
        ),
        tc(
            "ARBITRARY_BINDING_VIEW_DIMENSIONS skips the D2 layer-count check",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 2), 1, 1, tuse(T_COPY_DST)),
                View::D2,
            ),
            &[],
            tctx(
                0,
                D_ARBITRARY_BINDING_VIEW_DIMENSIONS,
                BASIC_ALLOWED,
                FF_X4,
                Limits::defaults(),
            ),
            Ok(()),
        ),
        tc(
            "D2Array binding view dimension needs no layer count",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 2), 1, 1, tuse(T_COPY_DST)),
                View::D2Array,
            ),
            &[],
            ctx_basic(),
            Ok(()),
        ),
        tc(
            "D1 binding view dimension is ignored by the layer-count check",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 5), 1, 1, tuse(T_COPY_DST)),
                View::D1,
            ),
            &[],
            ctx_basic(),
            Ok(()),
        ),
        tc(
            "D3 binding view dimension is ignored by the layer-count check",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 5), 1, 1, tuse(T_COPY_DST)),
                View::D3,
            ),
            &[],
            ctx_basic(),
            Ok(()),
        ),
        tc(
            "Cube layer check uses the raw depth field even for a 3D texture",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D3, ext(4, 4, 6), 1, 1, tuse(T_COPY_DST)),
                View::Cube,
            ),
            &[],
            ctx_basic(),
            Ok(()),
        ),
        tc(
            "Cube layer check on a 3D texture with depth 5 fails",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D3, ext(4, 4, 5), 1, 1, tuse(T_COPY_DST)),
                View::Cube,
            ),
            &[],
            ctx_basic(),
            Err(E::InvalidTextureBindingViewDimension(
                TextureBindingViewDimensionError::InvalidLayerCount {
                    dimension: View::Cube,
                    required: 6,
                    actual: 5,
                },
            )),
        ),
        tc(
            "allowed-usage error precedes the binding-view-dimension check",
            with_bvd(
                td(F::Rgba8Unorm, Dim::D2, ext(4, 4, 2), 1, 1, tuse(T_COPY_DST)),
                View::Cube,
            ),
            &[],
            tctx(0, 0, T_COPY_SRC, FF_X4, Limits::defaults()),
            Err(E::InvalidFormatUsages(tuse(T_COPY_DST), F::Rgba8Unorm)),
        ),
    ]);
}

fn with_bvd(mut desc: TextureDescriptor, view: View) -> TextureDescriptor {
    desc.texture_binding_view_dimension = Some(view);
    desc
}

// ===========================================================================
// Tests: texture matrix against the independent oracle
// ===========================================================================

fn matrix_views(kind: usize, base: F) -> Vec<F> {
    match kind {
        0 => Vec::new(),
        1 => vec![base],
        2 => vec![F::Rgba8UnormSrgb],
        3 => vec![F::Bgra8Unorm],
        4 => vec![base, F::Rgba8UnormSrgb],
        5 => vec![F::Rgba8UnormSrgb, F::Bgra8Unorm],
        6 => vec![F::R16Unorm],
        7 => vec![F::R64Uint],
        8 => vec![F::Rgba8UnormSrgb, F::Rgba8UnormSrgb],
        9 => vec![base, base],
        _ => Vec::new(),
    }
}

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Rng { state: seed }
    }

    fn next(&mut self) -> u64 {
        // xorshift64: deterministic, dependency-free.
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % (n as u64)) as usize
    }

    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len())]
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
}

#[test]
fn texture_matrix_matches_independent_oracle() {
    let formats = [
        F::Rgba8Unorm,
        F::Rgba8UnormSrgb,
        F::Bgra8Unorm,
        F::Rg8Unorm,
        F::Rgba16Float,
        F::R16Unorm,
        F::R64Uint,
        F::Stencil8,
        F::Depth16Unorm,
        F::Depth24Plus,
        F::Depth24PlusStencil8,
        F::Depth32Float,
        F::Depth32FloatStencil8,
        F::NV12,
        F::P010,
        F::Bc1RgbaUnorm,
        F::Bc7RgbaUnorm,
        F::Etc2Rgb8Unorm,
        F::Astc {
            block: AstcBlock::B4x4,
            channel: AstcChannel::Unorm,
        },
        F::Astc {
            block: AstcBlock::B5x4,
            channel: AstcChannel::Hdr,
        },
    ];
    let dims = [Dim::D2, Dim::D2, Dim::D2, Dim::D1, Dim::D3];
    let extents = [
        ext(1, 1, 1),
        ext(2, 2, 1),
        ext(4, 4, 1),
        ext(4, 4, 4),
        ext(8, 8, 1),
        ext(8, 8, 6),
        ext(6, 4, 1),
        ext(4, 6, 1),
        ext(5, 4, 1),
        ext(16, 16, 3),
        ext(8192, 8192, 1),
        ext(8192, 1, 1),
        ext(4, 4, 256),
        ext(0, 4, 1),
        ext(4, 0, 1),
        ext(4, 4, 0),
        ext(2049, 4, 4),
        ext(4, 4, 2049),
        ext(1, 1, 6),
        ext(2, 2, 2),
        ext(4, 2, 1),
        ext(2, 4, 1),
        ext(4, 4, 257),
        ext(4, 4, 3),
        ext(65536, 1, 1),
        ext(4, 4, 7),
        ext(4, 4, 12),
    ];
    let mip_counts = [0u32, 1, 1, 1, 2, 2, 3, 4, 8, 14, 16, 17];
    let sample_counts = [1u32, 1, 1, 1, 2, 4, 8, 16, 32, 3, 0, 6];
    let usages = [
        tuse(T_COPY_DST),
        tuse(T_COPY_SRC | T_COPY_DST),
        tuse(T_TEXTURE_BINDING),
        tuse(T_RENDER_ATTACHMENT),
        tuse(T_RENDER_ATTACHMENT | T_COPY_DST),
        tuse(T_STORAGE_BINDING),
        tuse(T_STORAGE_BINDING | T_COPY_DST),
        tuse(T_TRANSIENT_ATTACHMENT | T_RENDER_ATTACHMENT),
        tuse(T_TRANSIENT_ATTACHMENT | T_RENDER_ATTACHMENT | T_COPY_DST),
        tuse(T_STORAGE_ATOMIC | T_COPY_DST),
        tuse(0),
        tuse(T_COPY_DST | (1 << 20)),
        tuse(T_RENDER_ATTACHMENT | T_STORAGE_BINDING),
    ];
    let view_dims = [
        None,
        None,
        Some(View::D2),
        Some(View::Cube),
        Some(View::CubeArray),
        Some(View::D2Array),
        Some(View::D1),
        Some(View::D3),
    ];

    let mut rng = Rng::new(0x5eed_1234_abcd_0001);
    let mut accepted = 0usize;
    let samples = 20_000usize;

    for i in 0..samples {
        let format = rng.pick(&formats);
        let dimension = rng.pick(&dims);
        let size = rng.pick(&extents);
        let mip_level_count = rng.pick(&mip_counts);
        let sample_count = rng.pick(&sample_counts);
        let usage = rng.pick(&usages);
        let texture_binding_view_dimension = rng.pick(&view_dims);
        let views = matrix_views(rng.below(10), format);

        let mut desc = td(
            format,
            dimension,
            size,
            mip_level_count,
            sample_count,
            usage,
        );
        desc.texture_binding_view_dimension = texture_binding_view_dimension;

        // Limits: mostly defaults, sometimes tiny limits (to hit dimension /
        // array-layer errors), sometimes a large 2D limit (to hit the 16-mip
        // cap).
        let limits = match rng.below(10) {
            0..=6 => Limits::defaults(),
            7..=8 => {
                let mut l = Limits::defaults();
                l.max_texture_dimension_1d = 8;
                l.max_texture_dimension_2d = 8;
                l.max_texture_dimension_3d = 8;
                l.max_texture_array_layers = 8;
                l
            }
            _ => {
                let mut l = Limits::defaults();
                l.max_texture_dimension_2d = 1_000_000;
                l
            }
        };

        // Mostly "supporting" contexts so that deep checks are exercised;
        // about half get arbitrary subsets.
        let features = if rng.chance(55) {
            ALL_FEATURE_BITS
        } else {
            (rng.next() as u32) & ALL_FEATURE_BITS
        };
        let downlevel = if rng.chance(40) {
            ALL_DOWNLEVEL_BITS
        } else {
            (rng.next() as u32) & ALL_DOWNLEVEL_BITS
        };
        let allowed = if rng.chance(55) {
            ALL_TEXTURE_USAGE_BITS
        } else {
            (rng.next() as u32) & ALL_TEXTURE_USAGE_BITS
        };
        let flags = if rng.chance(55) {
            ALL_FF_BITS
        } else {
            (rng.next() as u32) & ALL_FF_BITS
        };
        let ctx = tctx(features, downlevel, allowed, flags, limits);

        let expected = oracle_texture(&desc, &views, &ctx);
        let got = validate_texture_descriptor(&desc, &views, &ctx);
        assert_eq!(
            got, expected,
            "texture matrix sample {}: desc={:?} views={:?} ctx={:?}",
            i, desc, views, ctx
        );
        if got.is_ok() {
            accepted += 1;
        }
    }

    assert!(
        accepted > 200,
        "expected the matrix to contain a meaningful number of accepted descriptors, got {}",
        accepted
    );
    assert!(accepted < samples, "expected some rejections in the matrix");
}

// ===========================================================================
// Tests: buffer descriptor goldens
// ===========================================================================

#[test]
fn buffer_golden_size_acceleration_index_and_usage_order() {
    use CreateBufferError as E;

    let max = 256u64 << 20;
    let x = |name, desc, ctx, expected| bc(name, desc, ctx, expected);

    run_buffer_cases(vec![
        x(
            "baseline buffer",
            bd(16, buse(B_COPY_DST), false),
            bctx_basic(),
            Ok(()),
        ),
        x(
            "size == max_buffer_size is accepted",
            bd(max, buse(B_COPY_DST), false),
            bctx_basic(),
            Ok(()),
        ),
        x(
            "size == max_buffer_size + 1 is rejected",
            bd(max + 1, buse(B_COPY_DST), false),
            bctx_basic(),
            Err(E::MaxBufferSize {
                requested: max + 1,
                maximum: max,
            }),
        ),
        x(
            "max size error precedes invalid usage and mapped alignment",
            bd(max + 1, buse(0), true),
            bctx_basic(),
            Err(E::MaxBufferSize {
                requested: max + 1,
                maximum: max,
            }),
        ),
        x(
            "u64::MAX size is rejected by max_buffer_size",
            bd(u64::MAX, buse(B_COPY_DST), false),
            bctx_basic(),
            Err(E::MaxBufferSize {
                requested: u64::MAX,
                maximum: max,
            }),
        ),
        x(
            "BLAS_INPUT requires the acceleration feature",
            bd(16, buse(B_BLAS_INPUT), false),
            bctx_basic(),
            Err(E::MissingFeatures(feat(F_ACCELERATION_STRUCTURES_ANY))),
        ),
        x(
            "TLAS_INPUT requires the acceleration feature",
            bd(16, buse(B_TLAS_INPUT), false),
            bctx_basic(),
            Err(E::MissingFeatures(feat(F_ACCELERATION_STRUCTURES_ANY))),
        ),
        x(
            "BLAS_INPUT with the feature is accepted",
            bd(16, buse(B_BLAS_INPUT), false),
            bctx(ALL_FEATURE_BITS, 0, Limits::defaults()),
            Ok(()),
        ),
        x(
            "BLAS_INPUT with the feature and COPY_DST is accepted",
            bd(16, buse(B_BLAS_INPUT | B_COPY_DST), false),
            bctx(ALL_FEATURE_BITS, 0, Limits::defaults()),
            Ok(()),
        ),
        x(
            "BLAS_INPUT is accepted with EXPERIMENTAL_RAY_QUERY alone",
            bd(16, buse(B_BLAS_INPUT), false),
            bctx(F_RAY_QUERY, 0, Limits::defaults()),
            Ok(()),
        ),
        x(
            "BLAS_INPUT is accepted with EXPERIMENTAL_RAY_TRACING_PIPELINES alone",
            bd(16, buse(B_BLAS_INPUT), false),
            bctx(F_RAY_TRACING_PIPELINES, 0, Limits::defaults()),
            Ok(()),
        ),
        x(
            "TLAS_INPUT is accepted with EXPERIMENTAL_RAY_TRACING_PIPELINES alone",
            bd(16, buse(B_TLAS_INPUT), false),
            bctx(F_RAY_TRACING_PIPELINES, 0, Limits::defaults()),
            Ok(()),
        ),
        x(
            "BLAS_INPUT with an unrelated feature is still rejected",
            bd(16, buse(B_BLAS_INPUT), false),
            bctx(F_BC | F_MULTISAMPLE_ARRAY, 0, Limits::defaults()),
            Err(E::MissingFeatures(feat(F_ACCELERATION_STRUCTURES_ANY))),
        ),
        x(
            "BLAS feature check (step 2) precedes the INDEX downlevel check (step 3)",
            bd(4, buse(B_BLAS_INPUT | B_INDEX | B_STORAGE), false),
            bctx_basic(),
            Err(E::MissingFeatures(feat(F_ACCELERATION_STRUCTURES_ANY))),
        ),
        x(
            "with one ray feature the BLAS+INDEX case reaches the downlevel error",
            bd(4, buse(B_BLAS_INPUT | B_INDEX | B_STORAGE), false),
            bctx(F_RAY_QUERY, 0, Limits::defaults()),
            Err(E::MissingDownlevelFlags(down(
                D_UNRESTRICTED_INDEX_BUFFER,
            ))),
        ),
        x(
            "with a ray feature and UNRESTRICTED_INDEX_BUFFER, BLAS+INDEX is accepted",
            bd(4, buse(B_BLAS_INPUT | B_INDEX | B_STORAGE), false),
            bctx(F_RAY_QUERY, D_UNRESTRICTED_INDEX_BUFFER, Limits::defaults()),
            Ok(()),
        ),
        x(
            "BLAS feature error precedes mapping mismatch and mapped alignment",
            bd(5, buse(B_BLAS_INPUT | B_MAP_READ), true),
            bctx_basic(),
            Err(E::MissingFeatures(feat(F_ACCELERATION_STRUCTURES_ANY))),
        ),
        x(
            "acceleration feature check precedes unknown usage bits",
            bd(16, buse(B_BLAS_INPUT | (1 << 30)), false),
            bctx_basic(),
            Err(E::MissingFeatures(feat(F_ACCELERATION_STRUCTURES_ANY))),
        ),
        x(
            "with the feature, unknown usage bits are reported",
            bd(16, buse(B_BLAS_INPUT | (1 << 30)), false),
            bctx(ALL_FEATURE_BITS, 0, Limits::defaults()),
            Err(E::InvalidUsage(buse(B_BLAS_INPUT | (1 << 30)))),
        ),
        x(
            "empty usage",
            bd(16, buse(0), false),
            bctx_basic(),
            Err(E::InvalidUsage(buse(0))),
        ),
        x(
            "unknown bit only",
            bd(16, buse(1 << 31), false),
            bctx_basic(),
            Err(E::InvalidUsage(buse(1 << 31))),
        ),
        x(
            "known usage plus unknown bit",
            bd(16, buse(B_COPY_DST | (1 << 20)), false),
            bctx_basic(),
            Err(E::InvalidUsage(buse(B_COPY_DST | (1 << 20)))),
        ),
        x(
            "INDEX | VERTEX needs UNRESTRICTED_INDEX_BUFFER",
            bd(16, buse(B_INDEX | B_VERTEX), false),
            bctx_basic(),
            Err(E::MissingDownlevelFlags(down(
                D_UNRESTRICTED_INDEX_BUFFER,
            ))),
        ),
        x(
            "INDEX | UNIFORM needs UNRESTRICTED_INDEX_BUFFER",
            bd(16, buse(B_INDEX | B_UNIFORM), false),
            bctx_basic(),
            Err(E::MissingDownlevelFlags(down(
                D_UNRESTRICTED_INDEX_BUFFER,
            ))),
        ),
        x(
            "INDEX | INDIRECT needs UNRESTRICTED_INDEX_BUFFER",
            bd(16, buse(B_INDEX | B_INDIRECT), false),
            bctx_basic(),
            Err(E::MissingDownlevelFlags(down(
                D_UNRESTRICTED_INDEX_BUFFER,
            ))),
        ),
        x(
            "INDEX | STORAGE needs UNRESTRICTED_INDEX_BUFFER",
            bd(16, buse(B_INDEX | B_STORAGE), false),
            bctx_basic(),
            Err(E::MissingDownlevelFlags(down(
                D_UNRESTRICTED_INDEX_BUFFER,
            ))),
        ),
        x(
            "INDEX | COPY_DST does not trigger the unrestricted-index rule",
            bd(16, buse(B_INDEX | B_COPY_DST), false),
            bctx_basic(),
            Ok(()),
        ),
        x(
            "INDEX | VERTEX with the downlevel flag is accepted",
            bd(16, buse(B_INDEX | B_VERTEX), false),
            bctx(0, D_UNRESTRICTED_INDEX_BUFFER, Limits::defaults()),
            Ok(()),
        ),
        x(
            "unrestricted-index error precedes unknown usage bits",
            bd(16, buse(B_INDEX | B_VERTEX | (1 << 30)), false),
            bctx_basic(),
            Err(E::MissingDownlevelFlags(down(
                D_UNRESTRICTED_INDEX_BUFFER,
            ))),
        ),
        x(
            "with the downlevel flag, unknown usage bits are reported",
            bd(16, buse(B_INDEX | B_VERTEX | (1 << 30)), false),
            bctx(0, D_UNRESTRICTED_INDEX_BUFFER, Limits::defaults()),
            Err(E::InvalidUsage(buse(
                B_INDEX | B_VERTEX | (1 << 30),
            ))),
        ),
        x(
            "unrestricted-index error precedes the mapping-usage mismatch",
            bd(16, buse(B_INDEX | B_VERTEX | B_MAP_READ), false),
            bctx_basic(),
            Err(E::MissingDownlevelFlags(down(
                D_UNRESTRICTED_INDEX_BUFFER,
            ))),
        ),
        x(
            "with the downlevel flag, the mapping mismatch is reported",
            bd(16, buse(B_INDEX | B_VERTEX | B_MAP_READ), false),
            bctx(0, D_UNRESTRICTED_INDEX_BUFFER, Limits::defaults()),
            Err(E::UsageMismatch(buse(
                B_INDEX | B_VERTEX | B_MAP_READ,
            ))),
        ),
    ]);
}

#[test]
fn buffer_golden_mapping_indirect_and_alignment() {
    use CreateBufferError as E;

    let all = ALL_FEATURE_BITS;
    let feat_all = || bctx(all, 0, Limits::defaults());
    let idx = || bctx(0, D_UNRESTRICTED_INDEX_BUFFER, Limits::defaults());

    run_buffer_cases(vec![
        bc(
            "MAP_READ alone is accepted",
            bd(16, buse(B_MAP_READ), false),
            bctx_basic(),
            Ok(()),
        ),
        bc(
            "MAP_WRITE alone is accepted",
            bd(16, buse(B_MAP_WRITE), false),
            bctx_basic(),
            Ok(()),
        ),
        bc(
            "MAP_WRITE | COPY_SRC is accepted",
            bd(16, buse(B_MAP_WRITE | B_COPY_SRC), false),
            bctx_basic(),
            Ok(()),
        ),
        bc(
            "MAP_READ | COPY_DST is accepted",
            bd(16, buse(B_MAP_READ | B_COPY_DST), false),
            bctx_basic(),
            Ok(()),
        ),
        bc(
            "MAP_WRITE | COPY_DST is a usage mismatch",
            bd(16, buse(B_MAP_WRITE | B_COPY_DST), false),
            bctx_basic(),
            Err(E::UsageMismatch(buse(B_MAP_WRITE | B_COPY_DST))),
        ),
        bc(
            "MAP_READ | COPY_SRC is a usage mismatch",
            bd(16, buse(B_MAP_READ | B_COPY_SRC), false),
            bctx_basic(),
            Err(E::UsageMismatch(buse(B_MAP_READ | B_COPY_SRC))),
        ),
        bc(
            "MAP_READ | MAP_WRITE is a usage mismatch",
            bd(16, buse(B_MAP_READ | B_MAP_WRITE), false),
            bctx_basic(),
            Err(E::UsageMismatch(buse(B_MAP_READ | B_MAP_WRITE))),
        ),
        bc(
            "MAP_READ | COPY_DST | VERTEX is a usage mismatch",
            bd(16, buse(B_MAP_READ | B_COPY_DST | B_VERTEX), false),
            bctx_basic(),
            Err(E::UsageMismatch(buse(
                B_MAP_READ | B_COPY_DST | B_VERTEX,
            ))),
        ),
        bc(
            "MAPPABLE_PRIMARY_BUFFERS allows MAP_WRITE | COPY_DST",
            bd(16, buse(B_MAP_WRITE | B_COPY_DST), false),
            bctx(F_MAPPABLE_PRIMARY_BUFFERS, 0, Limits::defaults()),
            Ok(()),
        ),
        bc(
            "MAPPABLE_PRIMARY_BUFFERS allows MAP_READ | VERTEX",
            bd(16, buse(B_MAP_READ | B_VERTEX), false),
            bctx(F_MAPPABLE_PRIMARY_BUFFERS, 0, Limits::defaults()),
            Ok(()),
        ),
        bc(
            "INDIRECT needs INDIRECT_EXECUTION",
            bd(16, buse(B_INDIRECT), false),
            bctx_basic(),
            Err(E::MissingDownlevelFlags(down(D_INDIRECT_EXECUTION))),
        ),
        bc(
            "INDIRECT with INDIRECT_EXECUTION is accepted",
            bd(16, buse(B_INDIRECT), false),
            bctx(0, D_INDIRECT_EXECUTION, Limits::defaults()),
            Ok(()),
        ),
        bc(
            "mapping mismatch precedes the INDIRECT downlevel check",
            bd(16, buse(B_INDIRECT | B_MAP_READ), false),
            bctx_basic(),
            Err(E::UsageMismatch(buse(B_INDIRECT | B_MAP_READ))),
        ),
        bc(
            "with MAPPABLE_PRIMARY_BUFFERS the INDIRECT flag is still required",
            bd(16, buse(B_INDIRECT | B_MAP_READ), false),
            bctx(F_MAPPABLE_PRIMARY_BUFFERS, 0, Limits::defaults()),
            Err(E::MissingDownlevelFlags(down(D_INDIRECT_EXECUTION))),
        ),
        bc(
            "mapped_at_creation requires a 4-byte-aligned size",
            bd(5, buse(B_COPY_DST), true),
            bctx_basic(),
            Err(E::UnalignedSize),
        ),
        bc(
            "mapped_at_creation size 1",
            bd(1, buse(B_COPY_DST), true),
            bctx_basic(),
            Err(E::UnalignedSize),
        ),
        bc(
            "mapped_at_creation size 2",
            bd(2, buse(B_COPY_DST), true),
            bctx_basic(),
            Err(E::UnalignedSize),
        ),
        bc(
            "mapped_at_creation size 3",
            bd(3, buse(B_COPY_DST), true),
            bctx_basic(),
            Err(E::UnalignedSize),
        ),
        bc(
            "mapped_at_creation size 4 is accepted",
            bd(4, buse(B_COPY_DST), true),
            bctx_basic(),
            Ok(()),
        ),
        bc(
            "mapped_at_creation size 0 is accepted",
            bd(0, buse(B_COPY_DST), true),
            bctx_basic(),
            Ok(()),
        ),
        bc(
            "mapped_at_creation size 8 is accepted",
            bd(8, buse(B_COPY_DST), true),
            bctx_basic(),
            Ok(()),
        ),
        bc(
            "mapped_at_creation MAP_WRITE|COPY_SRC at size 5 fails alignment",
            bd(5, buse(B_MAP_WRITE | B_COPY_SRC), true),
            bctx_basic(),
            Err(E::UnalignedSize),
        ),
        bc(
            "mapped_at_creation MAP_WRITE|COPY_SRC at size 8 is accepted",
            bd(8, buse(B_MAP_WRITE | B_COPY_SRC), true),
            bctx_basic(),
            Ok(()),
        ),
        bc(
            "mapped_at_creation does not require MAP_WRITE: MAP_READ|COPY_DST is Ok",
            bd(4, buse(B_MAP_READ | B_COPY_DST), true),
            bctx_basic(),
            Ok(()),
        ),
        bc(
            "mapped_at_creation MAP_READ only is Ok at an aligned size",
            bd(4, buse(B_MAP_READ), true),
            bctx_basic(),
            Ok(()),
        ),
        bc(
            "mapped_at_creation MAP_READ|COPY_DST at size 5 still fails alignment",
            bd(5, buse(B_MAP_READ | B_COPY_DST), true),
            bctx_basic(),
            Err(E::UnalignedSize),
        ),
        bc(
            "an unaligned size is fine when not mapped at creation",
            bd(5, buse(B_COPY_DST), false),
            bctx_basic(),
            Ok(()),
        ),
        bc(
            "INDIRECT downlevel error precedes mapped alignment",
            bd(5, buse(B_INDIRECT), true),
            bctx_basic(),
            Err(E::MissingDownlevelFlags(down(D_INDIRECT_EXECUTION))),
        ),
        bc(
            "mapping mismatch precedes mapped alignment",
            bd(5, buse(B_MAP_WRITE | B_COPY_DST), true),
            bctx_basic(),
            Err(E::UsageMismatch(buse(B_MAP_WRITE | B_COPY_DST))),
        ),
        bc(
            "acceleration feature error precedes mapped alignment",
            bd(5, buse(B_BLAS_INPUT), true),
            bctx_basic(),
            Err(E::MissingFeatures(feat(F_ACCELERATION_STRUCTURES_ANY))),
        ),
        bc(
            "unrestricted-index error precedes mapped alignment",
            bd(5, buse(B_INDEX | B_VERTEX), true),
            bctx_basic(),
            Err(E::MissingDownlevelFlags(down(
                D_UNRESTRICTED_INDEX_BUFFER,
            ))),
        ),
        bc(
            "zero-size mapped_at_creation buffer still rejects empty usage",
            bd(0, buse(0), true),
            bctx_basic(),
            Err(E::InvalidUsage(buse(0))),
        ),
        bc(
            "acceleration feature error precedes index mixing",
            bd(16, buse(B_INDEX | B_VERTEX | B_BLAS_INPUT), false),
            bctx_basic(),
            Err(E::MissingFeatures(feat(F_ACCELERATION_STRUCTURES_ANY))),
        ),
        bc(
            "acceleration feature error precedes mapping mismatch",
            bd(16, buse(B_INDEX | B_VERTEX | B_MAP_READ | B_BLAS_INPUT), false),
            bctx_basic(),
            Err(E::MissingFeatures(feat(F_ACCELERATION_STRUCTURES_ANY))),
        ),
        bc(
            "INDEX | COPY_SRC | COPY_DST does not trigger unrestricted index",
            bd(16, buse(B_INDEX | B_COPY_SRC | B_COPY_DST), false),
            bctx_basic(),
            Ok(()),
        ),
    ]);

    // Keep helpers used; avoids unused warnings while they document intent.
    let _ = feat_all();
    let _ = idx();
}

#[test]
fn padded_buffer_size_matches_upstream_formula() {
    let sizes = [
        0u64,
        1,
        2,
        3,
        4,
        5,
        7,
        8,
        9,
        15,
        16,
        255,
        256,
        257,
        1024,
        65536,
        256 << 20,
    ];
    let usages = [
        buse(0),
        buse(B_VERTEX),
        buse(B_INDEX),
        buse(B_VERTEX | B_INDEX),
        buse(B_COPY_DST),
        buse(B_VERTEX | B_COPY_DST),
        buse(B_INDEX | B_COPY_SRC),
    ];
    for &size in &sizes {
        for &usage in &usages {
            let expected = oracle_padded_size(size, usage.bits());
            let got = padded_buffer_size(size, usage);
            assert_eq!(
                got, expected,
                "padded_buffer_size({}, {:?})",
                size, usage
            );
        }
    }
    // Hard-coded boundary values from the upstream formula.
    assert_eq!(padded_buffer_size(0, buse(0)), 4);
    assert_eq!(padded_buffer_size(0, buse(B_VERTEX)), 4);
    assert_eq!(padded_buffer_size(1, buse(B_VERTEX)), 8);
    assert_eq!(padded_buffer_size(4, buse(B_VERTEX)), 8);
    assert_eq!(padded_buffer_size(8, buse(B_VERTEX)), 12);
    assert_eq!(padded_buffer_size(5, buse(B_INDEX)), 12);
    assert_eq!(padded_buffer_size(5, buse(B_COPY_DST)), 8);
    assert_eq!(padded_buffer_size(8, buse(B_COPY_DST)), 8);
}

// ===========================================================================
// Tests: buffer binding goldens
// ===========================================================================

#[test]
fn binding_golden_alignment_usage_and_zero_size_order() {
    use CreateBindGroupError as E;

    run_bind_cases(vec![
        bindcase(
            "uniform binding baseline",
            1024,
            B_UNIFORM,
            0,
            Some(64),
            uniform(),
            None,
            Ok(64),
        ),
        bindcase(
            "storage binding baseline",
            1024,
            B_STORAGE,
            0,
            Some(64),
            storage_ro(),
            None,
            Ok(64),
        ),
        bindcase(
            "uniform offset must be aligned to 256",
            1024,
            B_UNIFORM,
            128,
            Some(64),
            uniform(),
            None,
            Err(E::UnalignedBufferOffset {
                offset: 128,
                limit_name: "min_uniform_buffer_offset_alignment",
                alignment: 256,
            }),
        ),
        bindcase(
            "offset alignment precedes the usage check",
            1024,
            B_COPY_DST,
            128,
            Some(64),
            uniform(),
            None,
            Err(E::UnalignedBufferOffset {
                offset: 128,
                limit_name: "min_uniform_buffer_offset_alignment",
                alignment: 256,
            }),
        ),
        bindcase(
            "uniform binding requires UNIFORM usage",
            1024,
            B_COPY_DST,
            0,
            Some(64),
            uniform(),
            None,
            Err(E::MissingBufferUsage {
                required: buse(B_UNIFORM),
                provided: buse(B_COPY_DST),
            }),
        ),
        bindcase(
            "storage binding requires STORAGE usage",
            1024,
            B_UNIFORM,
            0,
            Some(64),
            storage_rw(),
            None,
            Err(E::MissingBufferUsage {
                required: buse(B_STORAGE),
                provided: buse(B_UNIFORM),
            }),
        ),
        bindcase(
            "explicit zero size is reported before range resolution",
            1024,
            B_UNIFORM,
            0,
            Some(0),
            uniform(),
            None,
            Err(E::BindingZeroSize),
        ),
        bindcase(
            "explicit zero size wins over an out-of-range offset",
            256,
            B_UNIFORM,
            512,
            Some(0),
            uniform(),
            None,
            Err(E::BindingZeroSize),
        ),
        bindcase(
            "offset alignment precedes the explicit zero-size check",
            1024,
            B_COPY_DST,
            128,
            Some(0),
            uniform(),
            None,
            Err(E::UnalignedBufferOffset {
                offset: 128,
                limit_name: "min_uniform_buffer_offset_alignment",
                alignment: 256,
            }),
        ),
        bindcase(
            "usage check precedes the explicit zero-size check",
            1024,
            B_COPY_DST,
            0,
            Some(0),
            uniform(),
            None,
            Err(E::MissingBufferUsage {
                required: buse(B_UNIFORM),
                provided: buse(B_COPY_DST),
            }),
        ),
        bindcase(
            "storage read-only and read-write share the same rules",
            1024,
            B_STORAGE,
            0,
            Some(0),
            storage_ro(),
            None,
            Err(E::BindingZeroSize),
        ),
        bindcase(
            "Some(size) range must end inside the buffer",
            1024,
            B_UNIFORM,
            0,
            Some(2000),
            uniform(),
            None,
            Err(E::BindingRangeTooLarge {
                offset: 0,
                binding_size: 2000,
                buffer_size: 1024,
            }),
        ),
        bindcase(
            "Some(size) ending one past the buffer",
            1024,
            B_UNIFORM,
            256,
            Some(769),
            uniform(),
            None,
            Err(E::BindingRangeTooLarge {
                offset: 256,
                binding_size: 769,
                buffer_size: 1024,
            }),
        ),
        bindcase(
            "Some(size) ending exactly at the buffer end is accepted",
            1024,
            B_UNIFORM,
            256,
            Some(768),
            uniform(),
            None,
            Ok(768),
        ),
        bindcase(
            "Some(size) addition overflow is a range error",
            1024,
            B_UNIFORM,
            256,
            Some(u64::MAX),
            uniform(),
            None,
            Err(E::BindingRangeTooLarge {
                offset: 256,
                binding_size: u64::MAX,
                buffer_size: 1024,
            }),
        ),
        bindcase(
            "None size uses the rest of the buffer",
            1024,
            B_UNIFORM,
            512,
            None,
            uniform(),
            None,
            Ok(512),
        ),
        bindcase(
            "None size from offset 768 leaves 256 bytes",
            1024,
            B_UNIFORM,
            768,
            None,
            uniform(),
            None,
            Ok(256),
        ),
        bindcase(
            "None size at offset == buffer_size is a distinct error",
            1024,
            B_UNIFORM,
            1024,
            None,
            uniform(),
            None,
            Err(E::BindingOffsetEqualsSize {
                offset: 1024,
                buffer_size: 1024,
            }),
        ),
        bindcase(
            "None size with offset > buffer_size",
            1024,
            B_UNIFORM,
            1280,
            None,
            uniform(),
            None,
            Err(E::BindingOffsetTooLarge {
                offset: 1280,
                buffer_size: 1024,
            }),
        ),
        bindcase(
            "offset 0 on a zero-size buffer with None size is equals-size",
            0,
            B_UNIFORM,
            0,
            None,
            uniform(),
            None,
            Err(E::BindingOffsetEqualsSize {
                offset: 0,
                buffer_size: 0,
            }),
        ),
        bindcase(
            "offset 256 on a zero-size buffer with None size is too large",
            0,
            B_UNIFORM,
            256,
            None,
            uniform(),
            None,
            Err(E::BindingOffsetTooLarge {
                offset: 256,
                buffer_size: 0,
            }),
        ),
        bindcase(
            "None size at a huge aligned offset is greater than the buffer size",
            1024,
            B_UNIFORM,
            u64::MAX - 255,
            None,
            uniform(),
            None,
            Err(E::BindingOffsetTooLarge {
                offset: u64::MAX - 255,
                buffer_size: 1024,
            }),
        ),
        bindcase(
            "None size with offset == buffer_size at huge values",
            u64::MAX - 255,
            B_UNIFORM,
            u64::MAX - 255,
            None,
            uniform(),
            None,
            Err(E::BindingOffsetEqualsSize {
                offset: u64::MAX - 255,
                buffer_size: u64::MAX - 255,
            }),
        ),
        bindcase(
            "explicit size u64::MAX at offset 0 exceeds the buffer without overflowing",
            1024,
            B_UNIFORM,
            0,
            Some(u64::MAX),
            uniform(),
            None,
            Err(E::BindingRangeTooLarge {
                offset: 0,
                binding_size: u64::MAX,
                buffer_size: 1024,
            }),
        ),
    ]);
}

#[test]
fn binding_golden_storage_alignment_limits_and_min_size() {
    use CreateBindGroupError as E;

    run_bind_cases(vec![
        bindcase(
            "storage effective size must be a multiple of 4",
            1024,
            B_STORAGE,
            0,
            Some(6),
            storage_rw(),
            None,
            Err(E::UnalignedEffectiveBufferBindingSizeForStorage {
                size: 6,
                alignment: 4,
            }),
        ),
        bindcase(
            "storage size 8 is aligned",
            1024,
            B_STORAGE,
            0,
            Some(8),
            storage_rw(),
            None,
            Ok(8),
        ),
        bindcase(
            "storage size 4 is aligned and has no minimum-size rule here",
            1024,
            B_STORAGE,
            0,
            Some(4),
            storage_rw(),
            None,
            Ok(4),
        ),
        bindcase(
            "storage None-size remainder must also be 4-byte aligned",
            514,
            B_STORAGE,
            256,
            None,
            storage_rw(),
            None,
            Err(E::UnalignedEffectiveBufferBindingSizeForStorage {
                size: 258,
                alignment: 4,
            }),
        ),
        bindcase(
            "storage alignment check precedes the min_binding_size check",
            1024,
            B_STORAGE,
            0,
            Some(6),
            storage_rw(),
            Some(100),
            Err(E::UnalignedEffectiveBufferBindingSizeForStorage {
                size: 6,
                alignment: 4,
            }),
        ),
        bindcase(
            "storage range check precedes the storage alignment check",
            1024,
            B_STORAGE,
            0,
            Some(1030),
            storage_rw(),
            None,
            Err(E::BindingRangeTooLarge {
                offset: 0,
                binding_size: 1030,
                buffer_size: 1024,
            }),
        ),
        bindcase(
            "uniform binding size need not be 4-byte aligned",
            1024,
            B_UNIFORM,
            0,
            Some(6),
            uniform(),
            None,
            Ok(6),
        ),
        bindcase(
            "uniform binding size 2 is accepted without min_binding_size",
            1024,
            B_UNIFORM,
            0,
            Some(2),
            uniform(),
            None,
            Ok(2),
        ),
        bindcase(
            "uniform effective size equal to the limit is accepted",
            70000,
            B_UNIFORM,
            0,
            Some(65536),
            uniform(),
            None,
            Ok(65536),
        ),
        bindcase(
            "uniform effective size above the limit",
            70000,
            B_UNIFORM,
            0,
            Some(65537),
            uniform(),
            None,
            Err(E::BufferRangeTooLarge {
                binding: 0,
                given: 65537,
                limit: 65536,
            }),
        ),
        bindcase(
            "uniform range limit precedes min_binding_size",
            70000,
            B_UNIFORM,
            0,
            Some(65537),
            uniform(),
            Some(100000),
            Err(E::BufferRangeTooLarge {
                binding: 0,
                given: 65537,
                limit: 65536,
            }),
        ),
        bindcase_lim(
            "BufferRangeTooLarge carries the caller's binding index",
            70000,
            B_UNIFORM,
            0,
            Some(65537),
            uniform(),
            None,
            Limits::defaults(),
            7,
            Err(E::BufferRangeTooLarge {
                binding: 7,
                given: 65537,
                limit: 65536,
            }),
        ),
        bindcase(
            "None size is subject to the range limit too",
            70000,
            B_UNIFORM,
            0,
            None,
            uniform(),
            None,
            Err(E::BufferRangeTooLarge {
                binding: 0,
                given: 70000,
                limit: 65536,
            }),
        ),
        bindcase(
            "storage effective size equal to the limit is accepted",
            134217732,
            B_STORAGE,
            0,
            Some(134217728),
            storage_rw(),
            None,
            Ok(134217728),
        ),
        bindcase(
            "storage effective size above the limit",
            134217732,
            B_STORAGE,
            0,
            Some(134217732),
            storage_rw(),
            None,
            Err(E::BufferRangeTooLarge {
                binding: 0,
                given: 134217732,
                limit: 134217728,
            }),
        ),
        bindcase(
            "min_binding_size greater than the effective size",
            1024,
            B_UNIFORM,
            0,
            Some(64),
            uniform(),
            Some(128),
            Err(E::BindingSizeTooSmall {
                actual: 64,
                min: 128,
            }),
        ),
        bindcase(
            "min_binding_size equal to the effective size is accepted",
            1024,
            B_UNIFORM,
            0,
            Some(64),
            uniform(),
            Some(64),
            Ok(64),
        ),
        bindcase(
            "min_binding_size below the effective size is accepted",
            1024,
            B_UNIFORM,
            0,
            Some(64),
            uniform(),
            Some(8),
            Ok(64),
        ),
        bindcase(
            "Some(0) min_binding_size is a present, trivially satisfied minimum",
            1024,
            B_UNIFORM,
            0,
            Some(64),
            uniform(),
            Some(0),
            Ok(64),
        ),
        bindcase(
            "min_binding_size on a None-size binding",
            1024,
            B_UNIFORM,
            768,
            None,
            uniform(),
            Some(512),
            Err(E::BindingSizeTooSmall {
                actual: 256,
                min: 512,
            }),
        ),
    ]);
}

#[test]
fn binding_golden_custom_limits_and_limit_names() {
    use CreateBindGroupError as E;

    let custom = custom_binding_limits();

    run_bind_cases(vec![
        bindcase_lim(
            "uniform offset aligned to the custom 32-byte alignment",
            1024,
            B_UNIFORM,
            32,
            Some(32),
            uniform(),
            None,
            custom.clone(),
            0,
            Ok(32),
        ),
        bindcase_lim(
            "uniform offset 16 is misaligned for the custom 32-byte alignment",
            1024,
            B_UNIFORM,
            16,
            Some(32),
            uniform(),
            None,
            custom.clone(),
            0,
            Err(E::UnalignedBufferOffset {
                offset: 16,
                limit_name: "min_uniform_buffer_offset_alignment",
                alignment: 32,
            }),
        ),
        bindcase_lim(
            "storage offset 32 is misaligned for the custom 64-byte alignment",
            1024,
            B_STORAGE,
            32,
            Some(32),
            storage_ro(),
            None,
            custom.clone(),
            0,
            Err(E::UnalignedBufferOffset {
                offset: 32,
                limit_name: "min_storage_buffer_offset_alignment",
                alignment: 64,
            }),
        ),
        bindcase_lim(
            "storage offset 64 is aligned for the custom 64-byte alignment",
            1024,
            B_STORAGE,
            64,
            Some(64),
            storage_ro(),
            None,
            custom.clone(),
            0,
            Ok(64),
        ),
        bindcase_lim(
            "uniform binding limit 64 accepts exactly 64",
            1024,
            B_UNIFORM,
            0,
            Some(64),
            uniform(),
            None,
            custom.clone(),
            0,
            Ok(64),
        ),
        bindcase_lim(
            "uniform binding limit 64 rejects 68",
            1024,
            B_UNIFORM,
            0,
            Some(68),
            uniform(),
            None,
            custom.clone(),
            0,
            Err(E::BufferRangeTooLarge {
                binding: 0,
                given: 68,
                limit: 64,
            }),
        ),
        bindcase_lim(
            "storage binding limit 128 accepts exactly 128",
            1024,
            B_STORAGE,
            0,
            Some(128),
            storage_rw(),
            None,
            custom.clone(),
            0,
            Ok(128),
        ),
        bindcase_lim(
            "storage binding limit 128 rejects 132",
            1024,
            B_STORAGE,
            0,
            Some(132),
            storage_rw(),
            None,
            custom.clone(),
            0,
            Err(E::BufferRangeTooLarge {
                binding: 0,
                given: 132,
                limit: 128,
            }),
        ),
        bindcase_lim(
            "storage size alignment error precedes the range limit",
            1024,
            B_STORAGE,
            0,
            Some(66),
            storage_rw(),
            None,
            custom.clone(),
            0,
            Err(E::UnalignedEffectiveBufferBindingSizeForStorage {
                size: 66,
                alignment: 4,
            }),
        ),
        bindcase_lim(
            "storage size 68 passes alignment and is under the 128 limit",
            1024,
            B_STORAGE,
            0,
            Some(68),
            storage_rw(),
            None,
            custom,
            0,
            Ok(68),
        ),
    ]);
}

// ===========================================================================
// Tests: buffer / binding matrices against the independent oracle
// ===========================================================================

#[test]
fn buffer_matrix_matches_independent_oracle() {
    let max = 256u64 << 20;
    let sizes = [
        0u64,
        1,
        2,
        3,
        4,
        5,
        7,
        8,
        16,
        256,
        1024,
        max - 1,
        max,
        max + 1,
        u64::MAX,
    ];
    let usages = [
        buse(0),
        buse(B_COPY_DST),
        buse(B_MAP_READ),
        buse(B_MAP_WRITE),
        buse(B_MAP_READ | B_COPY_DST),
        buse(B_MAP_WRITE | B_COPY_SRC),
        buse(B_MAP_WRITE | B_COPY_DST),
        buse(B_MAP_READ | B_MAP_WRITE),
        buse(B_MAP_READ | B_VERTEX),
        buse(B_VERTEX),
        buse(B_INDEX),
        buse(B_INDEX | B_VERTEX),
        buse(B_INDEX | B_UNIFORM),
        buse(B_INDEX | B_STORAGE),
        buse(B_INDEX | B_INDIRECT),
        buse(B_INDEX | B_COPY_DST),
        buse(B_INDEX | B_COPY_SRC | B_COPY_DST),
        buse(B_BLAS_INPUT),
        buse(B_TLAS_INPUT),
        buse(B_BLAS_INPUT | B_COPY_DST),
        buse(B_BLAS_INPUT | B_TLAS_INPUT | B_MAP_READ),
        buse(B_INDIRECT),
        buse(B_INDIRECT | B_MAP_READ),
        buse(B_QUERY_RESOLVE),
        buse(B_INDEX | B_VERTEX | B_MAP_READ | B_BLAS_INPUT),
        buse(B_COPY_DST | (1 << 20)),
        buse(1 << 31),
        buse(B_BLAS_INPUT | (1 << 30)),
    ];

    let mut rng = Rng::new(0x5eed_1234_abcd_0002);
    let mut accepted = 0usize;
    let samples = 12_000usize;

    for i in 0..samples {
        let size = rng.pick(&sizes);
        let usage = rng.pick(&usages);
        let mapped_at_creation = rng.chance(40);
        let desc = bd(size, usage, mapped_at_creation);

        let limits = if rng.chance(75) {
            Limits::defaults()
        } else {
            let mut l = Limits::defaults();
            l.max_buffer_size = 64;
            l
        };
        let features = if rng.chance(60) {
            ALL_FEATURE_BITS
        } else {
            (rng.next() as u32) & ALL_FEATURE_BITS
        };
        let downlevel = if rng.chance(50) {
            ALL_DOWNLEVEL_BITS
        } else {
            (rng.next() as u32) & ALL_DOWNLEVEL_BITS
        };
        let ctx = bctx(features, downlevel, limits);

        let expected = oracle_buffer(&desc, &ctx);
        let got = validate_buffer_descriptor(&desc, &ctx);
        assert_eq!(
            got, expected,
            "buffer matrix sample {}: desc={:?} ctx={:?}",
            i, desc, ctx
        );
        if got.is_ok() {
            accepted += 1;
        }
    }

    assert!(
        accepted > 100,
        "expected a meaningful number of accepted buffers, got {}",
        accepted
    );
    assert!(accepted < samples, "expected some rejections in the matrix");
}

#[test]
fn binding_matrix_matches_independent_oracle() {
    let buffer_sizes = [
        0u64, 4, 8, 252, 256, 257, 512, 768, 1000, 1024, 4096, 65536, 65540, 131072,
        134217728, 134217732,
    ];
    let usage_bits = [
        0u32,
        B_UNIFORM,
        B_STORAGE,
        B_UNIFORM | B_STORAGE,
        B_COPY_DST,
        B_MAP_READ,
        B_UNIFORM | B_COPY_DST,
    ];
    let offsets = [
        0u64, 1, 16, 32, 64, 128, 255, 256, 512, 768, 1024, 1280,
    ];
    let sizes = [
        None,
        Some(0u64),
        Some(1),
        Some(4),
        Some(6),
        Some(8),
        Some(16),
        Some(64),
        Some(256),
        Some(65536),
        Some(u64::MAX),
    ];
    let kinds = [uniform(), storage_ro(), storage_rw()];
    let mins = [None, Some(0u64), Some(8), Some(64), Some(128)];
    let indices = [0u32, 3, 7];

    let mut rng = Rng::new(0x5eed_1234_abcd_0003);
    let mut accepted = 0usize;
    let samples = 25_000usize;

    for i in 0..samples {
        let buffer_size = rng.pick(&buffer_sizes);
        let usage = rng.pick(&usage_bits);
        let offset = rng.pick(&offsets);
        let size = rng.pick(&sizes);
        let ty = rng.pick(&kinds);
        let min = rng.pick(&mins);
        let index = rng.pick(&indices);
        let limits = if rng.chance(65) {
            Limits::defaults()
        } else {
            custom_binding_limits()
        };

        let expected = oracle_binding(
            buffer_size, usage, offset, size, ty, min, &limits, index,
        );
        let got = validate_buffer_binding(
            buffer_size,
            buse(usage),
            offset,
            size,
            ty,
            min,
            &limits,
            index,
        );
        assert_eq!(
            got, expected,
            "binding matrix sample {}: buffer_size={} usage_bits={:#x} offset={} size={:?} ty={:?} min={:?} index={} limits={:?}",
            i, buffer_size, usage, offset, size, ty, min, index, limits
        );
        if got.is_ok() {
            accepted += 1;
        }
    }

    assert!(
        accepted > 100,
        "expected a meaningful number of accepted bindings, got {}",
        accepted
    );
    assert!(accepted < samples, "expected some rejections in the matrix");
}

// ===========================================================================
// Tests: copy alignment checks (validate_texture_buffer_copy)
// ===========================================================================
//
// `validate_texture_buffer_copy` is `command/transfer.rs:424-472`. It is a
// different function from the copy-layout arithmetic covered by
// `tests/copy_oracle.rs`; these goldens pin its 256-byte row alignment,
// feature relaxation, offset alignment and argument order.

fn layout(offset: u64, bytes_per_row: Option<u32>, rows_per_image: Option<u32>) -> TexelCopyBufferLayout {
    TexelCopyBufferLayout {
        offset,
        bytes_per_row,
        rows_per_image,
    }
}

#[test]
fn copy_texture_buffer_alignment_golden_vectors() {
    use TransferError as E;

    let none = Features::empty();
    let unrestricted = feat(F_UNRESTRICTED_BYTES_PER_ROW);
    assert_eq!(COPY_BYTES_PER_ROW_ALIGNMENT, 256);

    // ---- sample count first ----------------------------------------------
    assert_eq!(
        validate_texture_buffer_copy(
            F::Rgba8Unorm,
            TextureAspect::All,
            2,
            &layout(1, Some(4), None),
            true,
            none
        ),
        Err(E::InvalidSampleCount { sample_count: 2 })
    );
    // ---- exactly one aspect before any alignment/block-size check ---------
    assert_eq!(
        validate_texture_buffer_copy(
            F::Depth24PlusStencil8,
            TextureAspect::All,
            1,
            &layout(1, Some(4), None),
            true,
            none
        ),
        Err(E::CopyAspectNotOne)
    );
    assert_eq!(
        validate_texture_buffer_copy(
            F::NV12,
            TextureAspect::All,
            1,
            &layout(0, None, None),
            true,
            none
        ),
        Err(E::CopyAspectNotOne)
    );
    // Plane 2 does not exist on a 2-plane NV12 texture.
    assert_eq!(
        validate_texture_buffer_copy(
            F::NV12,
            TextureAspect::Plane2,
            1,
            &layout(0, None, None),
            true,
            none
        ),
        Err(E::CopyAspectNotOne)
    );
    // `rows_per_image` is ignored by this function (it has no alignment rule).
    assert_eq!(
        validate_texture_buffer_copy(
            F::Rgba8Unorm,
            TextureAspect::All,
            1,
            &layout(0, None, Some(3)),
            true,
            none
        ),
        Ok(())
    );
    // aligned=false skips alignment only; an invalid sample count is still
    // checked first.
    assert_eq!(
        validate_texture_buffer_copy(
            F::Rgba8Unorm,
            TextureAspect::All,
            4,
            &layout(2, Some(6), None),
            false,
            none
        ),
        Err(E::InvalidSampleCount { sample_count: 4 })
    );
    // All is a single aspect for stencil-only and depth-only formats.
    assert_eq!(
        validate_texture_buffer_copy(
            F::Stencil8,
            TextureAspect::All,
            1,
            &layout(0, None, None),
            true,
            none
        ),
        Ok(())
    );
    assert_eq!(
        validate_texture_buffer_copy(
            F::Depth16Unorm,
            TextureAspect::All,
            1,
            &layout(0, None, None),
            true,
            none
        ),
        Ok(())
    );
    // Single-aspect check precedes alignment: Stencil8 has block copy size 1
    // but its offset alignment is the fixed depth/stencil 4.
    assert_eq!(
        validate_texture_buffer_copy(
            F::Stencil8,
            TextureAspect::All,
            1,
            &layout(2, None, None),
            true,
            none
        ),
        Err(E::UnalignedBufferOffset(2))
    );
    assert_eq!(
        validate_texture_buffer_copy(
            F::Stencil8,
            TextureAspect::All,
            1,
            &layout(4, None, None),
            true,
            none
        ),
        Ok(())
    );
    // ---- offset alignment: non-depth-stencil uses block copy size ---------
    assert_eq!(
        validate_texture_buffer_copy(
            F::Rgba8Unorm,
            TextureAspect::All,
            1,
            &layout(2, None, None),
            true,
            none
        ),
        Err(E::UnalignedBufferOffset(2))
    );
    assert_eq!(
        validate_texture_buffer_copy(
            F::Rgba8Unorm,
            TextureAspect::All,
            1,
            &layout(4, None, None),
            true,
            none
        ),
        Ok(())
    );
    assert_eq!(
        validate_texture_buffer_copy(
            F::Bc1RgbaUnorm,
            TextureAspect::All,
            1,
            &layout(4, None, None),
            true,
            none
        ),
        Err(E::UnalignedBufferOffset(4))
    );
    assert_eq!(
        validate_texture_buffer_copy(
            F::Bc1RgbaUnorm,
            TextureAspect::All,
            1,
            &layout(8, None, None),
            true,
            none
        ),
        Ok(())
    );
    // Depth/stencil formats always use the fixed 4-byte offset alignment.
    assert_eq!(
        validate_texture_buffer_copy(
            F::Depth16Unorm,
            TextureAspect::All,
            1,
            &layout(2, None, None),
            true,
            none
        ),
        Err(E::UnalignedBufferOffset(2))
    );
    assert_eq!(
        validate_texture_buffer_copy(
            F::Depth16Unorm,
            TextureAspect::All,
            1,
            &layout(4, None, None),
            true,
            none
        ),
        Ok(())
    );
    // ---- bytes_per_row: 256 unless UNRESTRICTED_BYTES_PER_ROW -------------
    assert_eq!(
        validate_texture_buffer_copy(
            F::Rgba8Unorm,
            TextureAspect::All,
            1,
            &layout(0, Some(4), None),
            true,
            none
        ),
        Err(E::UnalignedBytesPerRow {
            bytes_per_row: 4,
            alignment: 256,
        })
    );
    assert_eq!(
        validate_texture_buffer_copy(
            F::Rgba8Unorm,
            TextureAspect::All,
            1,
            &layout(0, Some(256), None),
            true,
            none
        ),
        Ok(())
    );
    assert_eq!(
        validate_texture_buffer_copy(
            F::Rgba8Unorm,
            TextureAspect::All,
            1,
            &layout(0, Some(4), None),
            true,
            unrestricted
        ),
        Ok(())
    );
    assert_eq!(
        validate_texture_buffer_copy(
            F::Rgba8Unorm,
            TextureAspect::All,
            1,
            &layout(0, Some(260), None),
            true,
            unrestricted
        ),
        Ok(())
    );
    assert_eq!(
        validate_texture_buffer_copy(
            F::Rgba8Unorm,
            TextureAspect::All,
            1,
            &layout(0, Some(258), None),
            true,
            unrestricted
        ),
        Err(E::UnalignedBytesPerRow {
            bytes_per_row: 258,
            alignment: 4,
        })
    );
    // Under UNRESTRICTED_BYTES_PER_ROW the row alignment is the block copy
    // size, which is 2 for Depth16Unorm even though the offset alignment is 4.
    assert_eq!(
        validate_texture_buffer_copy(
            F::Depth16Unorm,
            TextureAspect::All,
            1,
            &layout(0, Some(2), None),
            true,
            unrestricted
        ),
        Ok(())
    );
    assert_eq!(
        validate_texture_buffer_copy(
            F::Depth16Unorm,
            TextureAspect::All,
            1,
            &layout(0, Some(2), None),
            true,
            none
        ),
        Err(E::UnalignedBytesPerRow {
            bytes_per_row: 2,
            alignment: 256,
        })
    );
    // The byte-per-row alignment applies even to a single-row copy.
    assert_eq!(
        validate_texture_buffer_copy(
            F::Rgba8Unorm,
            TextureAspect::All,
            1,
            &layout(0, Some(4), None),
            true,
            none
        ),
        Err(E::UnalignedBytesPerRow {
            bytes_per_row: 4,
            alignment: 256,
        })
    );
    // ---- `aligned == false` skips both alignment checks -------------------
    assert_eq!(
        validate_texture_buffer_copy(
            F::Rgba8Unorm,
            TextureAspect::All,
            1,
            &layout(2, Some(4), None),
            false,
            none
        ),
        Ok(())
    );
    // ---- storage/uniform aspects of combined depth-stencil ----------------
    assert_eq!(
        validate_texture_buffer_copy(
            F::Depth24PlusStencil8,
            TextureAspect::StencilOnly,
            1,
            &layout(4, None, None),
            true,
            none
        ),
        Ok(())
    );
    // The port totalizes upstream's `block_copy_size(..).expect(..)` panic:
    // the depth aspect of Depth24PlusStencil8 has no copy size and is reported
    // as InvalidFormatAspect instead. (Both direction guards reject this
    // aspect before this function in the full pipeline.)
    assert_eq!(
        validate_texture_buffer_copy(
            F::Depth24PlusStencil8,
            TextureAspect::DepthOnly,
            1,
            &layout(4, None, None),
            true,
            none
        ),
        Err(E::InvalidFormatAspect {
            format: F::Depth24PlusStencil8,
            aspect: TextureAspect::DepthOnly,
        })
    );
}

// ===========================================================================
// Zero alignment limit: `u64::is_multiple_of(0)` is `self == 0`
// ===========================================================================

/// Upstream checks `bb.offset.is_multiple_of(align as u64)` (device/resource.rs
/// 3458). Rust's `u64::is_multiple_of(0)` is `self == 0`, so with a degenerate
/// zero alignment limit only offset 0 passes the alignment check. This was a
/// gap in an earlier `units::is_multiple_of` (which returned `false` for a
/// zero divisor); the source now matches `u64::is_multiple_of` and these
/// goldens pin it. wgpu itself requires alignments to be powers of two >= 32,
/// so this context is synthetic.
#[test]
fn zero_alignment_limit_matches_upstream_is_multiple_of() {
    use CreateBindGroupError as E;

    let mut limits = Limits::defaults();
    limits.min_uniform_buffer_offset_alignment = 0;
    limits.min_storage_buffer_offset_alignment = 0;

    run_bind_cases(vec![
        bindcase_lim(
            "alignment limit 0 accepts offset 0",
            1024,
            B_UNIFORM,
            0,
            Some(64),
            uniform(),
            None,
            limits.clone(),
            0,
            Ok(64),
        ),
        bindcase_lim(
            "alignment limit 0 rejects a non-zero offset",
            1024,
            B_UNIFORM,
            1,
            Some(64),
            uniform(),
            None,
            limits.clone(),
            0,
            Err(E::UnalignedBufferOffset {
                offset: 1,
                limit_name: "min_uniform_buffer_offset_alignment",
                alignment: 0,
            }),
        ),
        bindcase_lim(
            "alignment limit 0 with None size uses the whole buffer",
            1024,
            B_UNIFORM,
            0,
            None,
            uniform(),
            None,
            limits.clone(),
            0,
            Ok(1024),
        ),
        bindcase_lim(
            "alignment limit 0, offset 0 on an empty buffer is equals-size",
            0,
            B_UNIFORM,
            0,
            None,
            uniform(),
            None,
            limits.clone(),
            0,
            Err(E::BindingOffsetEqualsSize {
                offset: 0,
                buffer_size: 0,
            }),
        ),
        bindcase_lim(
            "alignment limit 0, storage binding still requires size alignment",
            1024,
            B_STORAGE,
            0,
            Some(6),
            storage_rw(),
            None,
            limits.clone(),
            0,
            Err(E::UnalignedEffectiveBufferBindingSizeForStorage {
                size: 6,
                alignment: 4,
            }),
        ),
        bindcase_lim(
            "alignment limit 0, storage offset 0 size 8 is accepted",
            1024,
            B_STORAGE,
            0,
            Some(8),
            storage_ro(),
            None,
            limits,
            0,
            Ok(8),
        ),
    ]);
}
