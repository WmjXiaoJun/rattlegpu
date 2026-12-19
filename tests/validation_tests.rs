//! Rule-by-rule and ordering tests for the validation layer.
//!
//! These tests use only the crate's own API (`wgpu_rattle::texture`,
//! `buffer`, `binding`, `format`, `flags`, `extent`, `limits`). Every expected
//! error mirrors a specific upstream check from pinned wgpu commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`:
//!
//! * `wgpu_core::conv::check_texture_dimension_size`
//! * `Device::validate_texture_descriptor_inner`
//! * `Device::create_buffer_inner`
//! * `Device::create_buffer_binding` / `Buffer::resolve_binding_size`
//!
//! Where a descriptor violates several rules, the test asserts the error of
//! the earliest check in upstream order.

use wgpu_rattle::binding::{
    buffer_binding_type_alignment, validate_buffer_binding, BufferBindingType,
    CreateBindGroupError,
};
use wgpu_rattle::buffer::{
    padded_buffer_size, validate_buffer_descriptor, BufferDescriptor, BufferValidationContext,
    CreateBufferError,
};
use wgpu_rattle::extent::{Extent3d, TextureDimension, TextureViewDimension};
use wgpu_rattle::flags::{
    BufferUsages, DownlevelFlags, Features, TextureFormatFeatureFlags, TextureUsages,
};
use wgpu_rattle::format::{AstcBlock, AstcChannel, TextureFormat, TextureFormatFeatures};
use wgpu_rattle::limits::Limits;
use wgpu_rattle::texture::{
    validate_texture_descriptor, validate_texture_dimension_size, CreateTextureError,
    TextureBindingViewDimensionError, TextureDescriptor, TextureDimensionError,
    TextureErrorDimension, TextureValidationContext,
};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn ext(width: u32, height: u32, depth_or_array_layers: u32) -> Extent3d {
    Extent3d {
        width,
        height,
        depth_or_array_layers,
    }
}

fn all_downlevel() -> DownlevelFlags {
    DownlevelFlags::VIEW_FORMATS
        .union(DownlevelFlags::ARBITRARY_BINDING_VIEW_DIMENSIONS)
        .union(DownlevelFlags::CUBE_ARRAY_TEXTURES)
        .union(DownlevelFlags::UNRESTRICTED_INDEX_BUFFER)
        .union(DownlevelFlags::INDIRECT_EXECUTION)
}

/// Every downlevel flag except `INDIRECT_EXECUTION`, for ordering tests.
fn downlevel_without_indirect_execution() -> DownlevelFlags {
    DownlevelFlags::VIEW_FORMATS
        .union(DownlevelFlags::ARBITRARY_BINDING_VIEW_DIMENSIONS)
        .union(DownlevelFlags::CUBE_ARRAY_TEXTURES)
        .union(DownlevelFlags::UNRESTRICTED_INDEX_BUFFER)
}

/// The permissive default texture context: no optional device features, every
/// downlevel flag, every usage allowed, and every format feature flag set.
/// Individual tests narrow exactly the field they exercise.
fn texture_ctx() -> TextureValidationContext {
    TextureValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
        downlevel: all_downlevel(),
        format_features: TextureFormatFeatures {
            allowed_usages: TextureUsages::all(),
            flags: TextureFormatFeatureFlags::KNOWN,
        },
    }
}

fn base_texture() -> TextureDescriptor {
    TextureDescriptor {
        size: ext(64, 64, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING.union(TextureUsages::COPY_DST),
        texture_binding_view_dimension: None,
    }
}

fn check(desc: &TextureDescriptor, ctx: &TextureValidationContext) -> Result<(), CreateTextureError> {
    validate_texture_descriptor(desc, &[], ctx)
}

fn check_views(
    desc: &TextureDescriptor,
    views: &[TextureFormat],
    ctx: &TextureValidationContext,
) -> Result<(), CreateTextureError> {
    validate_texture_descriptor(desc, views, ctx)
}

fn transient_usage() -> TextureUsages {
    TextureUsages::TRANSIENT_ATTACHMENT.union(TextureUsages::RENDER_ATTACHMENT)
}

fn buffer_ctx() -> BufferValidationContext {
    BufferValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
        downlevel: all_downlevel(),
    }
}

fn base_buffer() -> BufferDescriptor {
    BufferDescriptor {
        size: 16,
        usage: BufferUsages::COPY_DST,
        mapped_at_creation: false,
    }
}

fn check_buffer(
    desc: &BufferDescriptor,
    ctx: &BufferValidationContext,
) -> Result<(), CreateBufferError> {
    validate_buffer_descriptor(desc, ctx)
}

const UNIFORM: BufferBindingType = BufferBindingType::Uniform;
const STORAGE_RO: BufferBindingType = BufferBindingType::Storage { read_only: true };
const STORAGE_RW: BufferBindingType = BufferBindingType::Storage { read_only: false };

fn uniform(
    buffer_size: u64,
    buffer_usage: BufferUsages,
    offset: u64,
    size: Option<u64>,
    min_binding_size: Option<u64>,
) -> Result<u64, CreateBindGroupError> {
    validate_buffer_binding(
        buffer_size,
        buffer_usage,
        offset,
        size,
        UNIFORM,
        min_binding_size,
        &Limits::defaults(),
        0,
    )
}

fn storage(
    buffer_size: u64,
    buffer_usage: BufferUsages,
    offset: u64,
    size: Option<u64>,
    min_binding_size: Option<u64>,
) -> Result<u64, CreateBindGroupError> {
    validate_buffer_binding(
        buffer_size,
        buffer_usage,
        offset,
        size,
        STORAGE_RW,
        min_binding_size,
        &Limits::defaults(),
        0,
    )
}

// ===========================================================================
// Texture dimension and sample-count checks
// ===========================================================================

#[test]
fn dimension_zero_is_reported_per_axis_and_before_limits() {
    let limits = Limits::defaults();

    // 2D: X, then Y, then Z.
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(0, 8, 1), 1, &limits),
        Err(TextureDimensionError::Zero(TextureErrorDimension::X))
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(8, 0, 1), 1, &limits),
        Err(TextureDimensionError::Zero(TextureErrorDimension::Y))
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(8, 8, 0), 1, &limits),
        Err(TextureDimensionError::Zero(TextureErrorDimension::Z))
    );

    // 1D still checks all three axes against the [1d, 1, 1] limits.
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D1, ext(0, 1, 1), 1, &limits),
        Err(TextureDimensionError::Zero(TextureErrorDimension::X))
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D1, ext(8, 0, 1), 1, &limits),
        Err(TextureDimensionError::Zero(TextureErrorDimension::Y))
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D1, ext(8, 1, 0), 1, &limits),
        Err(TextureDimensionError::Zero(TextureErrorDimension::Z))
    );

    // 3D checks all three axes.
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D3, ext(8, 8, 0), 1, &limits),
        Err(TextureDimensionError::Zero(TextureErrorDimension::Z))
    );

    // Zero on an earlier axis wins over an over-limit value on a later axis.
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(0, 9000, 1), 1, &limits),
        Err(TextureDimensionError::Zero(TextureErrorDimension::X))
    );
    // ...and zero on a later axis loses to an over-limit value on an earlier one.
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(9000, 0, 1), 1, &limits),
        Err(TextureDimensionError::LimitExceeded {
            dim: TextureErrorDimension::X,
            given: 9000,
            limit: 8192,
        })
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(8, 0, 9000), 1, &limits),
        Err(TextureDimensionError::Zero(TextureErrorDimension::Y))
    );
}

#[test]
fn dimension_limits_are_per_dimension() {
    let limits = Limits::defaults();

    // 1D: only width may exceed 1; Y/Z limits are 1.
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D1, ext(8192, 1, 1), 1, &limits),
        Ok(())
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D1, ext(8193, 1, 1), 1, &limits),
        Err(TextureDimensionError::LimitExceeded {
            dim: TextureErrorDimension::X,
            given: 8193,
            limit: 8192,
        })
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D1, ext(1, 2, 1), 1, &limits),
        Err(TextureDimensionError::LimitExceeded {
            dim: TextureErrorDimension::Y,
            given: 2,
            limit: 1,
        })
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D1, ext(1, 1, 2), 1, &limits),
        Err(TextureDimensionError::LimitExceeded {
            dim: TextureErrorDimension::Z,
            given: 2,
            limit: 1,
        })
    );

    // 2D: X/Y use max_texture_dimension_2d, Z is the array-layer limit.
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(8192, 8192, 256), 1, &limits),
        Ok(())
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(8193, 8, 1), 1, &limits),
        Err(TextureDimensionError::LimitExceeded {
            dim: TextureErrorDimension::X,
            given: 8193,
            limit: 8192,
        })
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(8, 8193, 1), 1, &limits),
        Err(TextureDimensionError::LimitExceeded {
            dim: TextureErrorDimension::Y,
            given: 8193,
            limit: 8192,
        })
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(8, 8, 257), 1, &limits),
        Err(TextureDimensionError::LimitExceeded {
            dim: TextureErrorDimension::Z,
            given: 257,
            limit: 256,
        })
    );

    // 3D: all three axes use max_texture_dimension_3d.
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D3, ext(2048, 2048, 2048), 1, &limits),
        Ok(())
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D3, ext(2049, 8, 1), 1, &limits),
        Err(TextureDimensionError::LimitExceeded {
            dim: TextureErrorDimension::X,
            given: 2049,
            limit: 2048,
        })
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D3, ext(8, 2049, 1), 1, &limits),
        Err(TextureDimensionError::LimitExceeded {
            dim: TextureErrorDimension::Y,
            given: 2049,
            limit: 2048,
        })
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D3, ext(8, 8, 2049), 1, &limits),
        Err(TextureDimensionError::LimitExceeded {
            dim: TextureErrorDimension::Z,
            given: 2049,
            limit: 2048,
        })
    );
}

#[test]
fn sample_count_validity_and_dimension_limits() {
    let limits = Limits::defaults();

    // 2D allows 1..=32; zero, non-powers of two and > 32 are invalid.
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(8, 8, 1), 1, &limits),
        Ok(())
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(8, 8, 1), 2, &limits),
        Ok(())
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(8, 8, 1), 32, &limits),
        Ok(())
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(8, 8, 1), 0, &limits),
        Err(TextureDimensionError::InvalidSampleCount(0))
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(8, 8, 1), 3, &limits),
        Err(TextureDimensionError::InvalidSampleCount(3))
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(8, 8, 1), 33, &limits),
        Err(TextureDimensionError::InvalidSampleCount(33))
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(8, 8, 1), 64, &limits),
        Err(TextureDimensionError::InvalidSampleCount(64))
    );

    // 1D and 3D only permit sample count 1.
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D1, ext(8, 1, 1), 1, &limits),
        Ok(())
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D3, ext(8, 8, 8), 1, &limits),
        Ok(())
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D1, ext(8, 1, 1), 2, &limits),
        Err(TextureDimensionError::InvalidSampleCount(2))
    );
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D3, ext(8, 8, 8), 2, &limits),
        Err(TextureDimensionError::InvalidSampleCount(2))
    );

    // Zero dimensions are reported before an invalid sample count.
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(0, 8, 1), 0, &limits),
        Err(TextureDimensionError::Zero(TextureErrorDimension::X))
    );
    // Dimension limits are also reported before an invalid sample count.
    assert_eq!(
        validate_texture_dimension_size(TextureDimension::D2, ext(9000, 8, 1), 0, &limits),
        Err(TextureDimensionError::LimitExceeded {
            dim: TextureErrorDimension::X,
            given: 9000,
            limit: 8192,
        })
    );
}

// ===========================================================================
// validate_texture_descriptor: usage, dimensions, dimensions usages
// ===========================================================================

#[test]
fn texture_usage_must_be_non_empty_and_known() {
    let ctx = texture_ctx();

    let mut d = base_texture();
    d.usage = TextureUsages::empty();
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidUsage(TextureUsages::empty()))
    );

    let unknown = TextureUsages(1 << 31);
    let mut d = base_texture();
    d.usage = unknown;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidUsage(unknown))
    );

    let mixed = TextureUsages::TEXTURE_BINDING.union(TextureUsages(1 << 31));
    let mut d = base_texture();
    d.usage = mixed;
    assert_eq!(check(&d, &ctx), Err(CreateTextureError::InvalidUsage(mixed)));
}

#[test]
fn texture_invalid_usage_precedes_dimension_size() {
    let ctx = texture_ctx();
    let mut d = base_texture();
    d.size = ext(0, 0, 0);
    d.usage = TextureUsages::empty();
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidUsage(TextureUsages::empty()))
    );
}

#[test]
fn texture_dimension_errors_are_wrapped_in_invalid_dimension() {
    let ctx = texture_ctx();

    let mut d = base_texture();
    d.size.width = 0;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::Zero(TextureErrorDimension::X)
        ))
    );

    let mut d = base_texture();
    d.size.height = 9000;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::LimitExceeded {
                dim: TextureErrorDimension::Y,
                given: 9000,
                limit: 8192,
            }
        ))
    );

    let mut d = base_texture();
    d.sample_count = 3;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::InvalidSampleCount(3)
        ))
    );

    // 3D sample counts > 1 are rejected by the dimension step.
    let mut d = base_texture();
    d.dimension = TextureDimension::D3;
    d.size = ext(8, 8, 2);
    d.sample_count = 2;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::InvalidSampleCount(2)
        ))
    );
}

#[test]
fn depth_stencil_formats_must_be_2d() {
    let ctx = texture_ctx();
    for format in [
        TextureFormat::Depth32Float,
        TextureFormat::Stencil8,
        TextureFormat::Depth24PlusStencil8,
        TextureFormat::Depth16Unorm,
    ] {
        // 1D
        let mut d = base_texture();
        d.dimension = TextureDimension::D1;
        d.size = ext(64, 1, 1);
        d.format = format;
        assert_eq!(
            check(&d, &ctx),
            Err(CreateTextureError::InvalidDepthDimension(
                TextureDimension::D1,
                format
            ))
        );

        // 3D
        let mut d = base_texture();
        d.dimension = TextureDimension::D3;
        d.size = ext(8, 8, 2);
        d.format = format;
        assert_eq!(
            check(&d, &ctx),
            Err(CreateTextureError::InvalidDepthDimension(
                TextureDimension::D3,
                format
            ))
        );
    }

    // 2D depth/stencil is accepted.
    let mut d = base_texture();
    d.format = TextureFormat::Depth32Float;
    assert_eq!(check(&d, &ctx), Ok(()));
}

#[test]
fn depth_dimension_error_precedes_transient_dimension_error() {
    let ctx = texture_ctx();
    let mut d = base_texture();
    d.dimension = TextureDimension::D1;
    d.size = ext(64, 1, 1);
    d.format = TextureFormat::Depth32Float;
    d.usage = transient_usage();
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDepthDimension(
            TextureDimension::D1,
            TextureFormat::Depth32Float
        ))
    );
}

#[test]
fn transient_attachment_must_be_2d() {
    let ctx = texture_ctx();
    let mut d = base_texture();
    d.dimension = TextureDimension::D1;
    d.size = ext(64, 1, 1);
    d.usage = transient_usage();
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimensionUsages(
            TextureUsages::TRANSIENT_ATTACHMENT,
            TextureDimension::D1
        ))
    );

    let mut d = base_texture();
    d.dimension = TextureDimension::D3;
    d.size = ext(8, 8, 2);
    d.usage = transient_usage();
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimensionUsages(
            TextureUsages::TRANSIENT_ATTACHMENT,
            TextureDimension::D3
        ))
    );
}

#[test]
fn compressed_formats_must_be_2d_or_3d() {
    let ctx = texture_ctx();
    let mut d = base_texture();
    d.dimension = TextureDimension::D1;
    d.size = ext(64, 1, 1);
    d.format = TextureFormat::Bc1RgbaUnorm;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidCompressedDimension(
            TextureDimension::D1,
            TextureFormat::Bc1RgbaUnorm
        ))
    );

    // A 1D compressed texture reports the compressed-dimension error even
    // when it also asks for RENDER_ATTACHMENT and lacks the BC feature.
    let mut d = base_texture();
    d.dimension = TextureDimension::D1;
    d.size = ext(64, 1, 1);
    d.format = TextureFormat::Bc1RgbaUnorm;
    d.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidCompressedDimension(
            TextureDimension::D1,
            TextureFormat::Bc1RgbaUnorm
        ))
    );
}

#[test]
fn render_attachment_must_be_2d_or_3d() {
    let ctx = texture_ctx();
    let mut d = base_texture();
    d.dimension = TextureDimension::D1;
    d.size = ext(64, 1, 1);
    d.usage = TextureUsages::RENDER_ATTACHMENT;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimensionUsages(
            TextureUsages::RENDER_ATTACHMENT,
            TextureDimension::D1
        ))
    );
}

// ===========================================================================
// Compressed block multiples and sliced 3D
// ===========================================================================

#[test]
fn compressed_block_multiple_checks_width_then_height() {
    let ctx = texture_ctx();

    // Width is checked before height.
    let mut d = base_texture();
    d.format = TextureFormat::Bc1RgbaUnorm;
    d.size = ext(6, 8, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::NotMultipleOfBlockWidth {
                width: 6,
                block_width: 4,
                format: TextureFormat::Bc1RgbaUnorm,
            }
        ))
    );

    let mut d = base_texture();
    d.format = TextureFormat::Bc1RgbaUnorm;
    d.size = ext(8, 6, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::NotMultipleOfBlockHeight {
                height: 6,
                block_height: 4,
                format: TextureFormat::Bc1RgbaUnorm,
            }
        ))
    );

    let mut d = base_texture();
    d.format = TextureFormat::Bc1RgbaUnorm;
    d.size = ext(6, 6, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::NotMultipleOfBlockWidth {
                width: 6,
                block_width: 4,
                format: TextureFormat::Bc1RgbaUnorm,
            }
        ))
    );

    // Non-square ASTC blocks: B6x5.
    let astc = TextureFormat::Astc {
        block: AstcBlock::B6x5,
        channel: AstcChannel::Unorm,
    };
    let mut d = base_texture();
    d.format = astc;
    d.size = ext(10, 10, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::NotMultipleOfBlockWidth {
                width: 10,
                block_width: 6,
                format: astc,
            }
        ))
    );

    let mut d = base_texture();
    d.format = astc;
    d.size = ext(12, 9, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::NotMultipleOfBlockHeight {
                height: 9,
                block_height: 5,
                format: astc,
            }
        ))
    );
}

#[test]
fn compressed_block_check_precedes_mip_and_feature_checks() {
    let ctx = texture_ctx();

    // Block multiple before mip count: even mip 0 does not win.
    let mut d = base_texture();
    d.format = TextureFormat::Bc1RgbaUnorm;
    d.size = ext(6, 8, 1);
    d.mip_level_count = 0;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::NotMultipleOfBlockWidth {
                width: 6,
                block_width: 4,
                format: TextureFormat::Bc1RgbaUnorm,
            }
        ))
    );

    // Block multiple before missing required features.
    let mut d = base_texture();
    d.format = TextureFormat::Bc1RgbaUnorm;
    d.size = ext(6, 8, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::NotMultipleOfBlockWidth {
                width: 6,
                block_width: 4,
                format: TextureFormat::Bc1RgbaUnorm,
            }
        ))
    );
}

#[test]
fn bc_3d_requires_bc_sliced_3d_feature() {
    let mut d = base_texture();
    d.dimension = TextureDimension::D3;
    d.size = ext(8, 8, 2);
    d.format = TextureFormat::Bc1RgbaUnorm;

    // Missing feature: the sliced-3D feature is reported first, even when the
    // base BC feature is also missing.
    let ctx = texture_ctx();
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            TextureFormat::Bc1RgbaUnorm,
            Features::TEXTURE_COMPRESSION_BC_SLICED_3D
        ))
    );

    let mut ctx = texture_ctx();
    ctx.features = Features::TEXTURE_COMPRESSION_BC;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            TextureFormat::Bc1RgbaUnorm,
            Features::TEXTURE_COMPRESSION_BC_SLICED_3D
        ))
    );

    // Sliced-3D present but base BC absent: the base required-feature check
    // runs later and reports the base feature.
    let mut ctx = texture_ctx();
    ctx.features = Features::TEXTURE_COMPRESSION_BC_SLICED_3D;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            TextureFormat::Bc1RgbaUnorm,
            Features::TEXTURE_COMPRESSION_BC
        ))
    );

    let mut ctx = texture_ctx();
    ctx.features = Features::TEXTURE_COMPRESSION_BC
        .union(Features::TEXTURE_COMPRESSION_BC_SLICED_3D);
    assert_eq!(check(&d, &ctx), Ok(()));

    // Block-size multiples are checked before the sliced-3D feature.
    let mut d_bad = d.clone();
    d_bad.size = ext(6, 8, 2);
    let ctx = texture_ctx();
    assert_eq!(
        check(&d_bad, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::NotMultipleOfBlockWidth {
                width: 6,
                block_width: 4,
                format: TextureFormat::Bc1RgbaUnorm,
            }
        ))
    );
}

#[test]
fn astc_3d_requires_astc_sliced_3d_feature() {
    let astc = TextureFormat::Astc {
        block: AstcBlock::B4x4,
        channel: AstcChannel::Unorm,
    };
    let mut d = base_texture();
    d.dimension = TextureDimension::D3;
    d.size = ext(8, 8, 2);
    d.format = astc;

    let ctx = texture_ctx();
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            astc,
            Features::TEXTURE_COMPRESSION_ASTC_SLICED_3D
        ))
    );

    let mut ctx = texture_ctx();
    ctx.features = Features::TEXTURE_COMPRESSION_ASTC;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            astc,
            Features::TEXTURE_COMPRESSION_ASTC_SLICED_3D
        ))
    );

    let mut ctx = texture_ctx();
    ctx.features = Features::TEXTURE_COMPRESSION_ASTC_SLICED_3D;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            astc,
            Features::TEXTURE_COMPRESSION_ASTC
        ))
    );

    let mut ctx = texture_ctx();
    ctx.features =
        Features::TEXTURE_COMPRESSION_ASTC.union(Features::TEXTURE_COMPRESSION_ASTC_SLICED_3D);
    assert_eq!(check(&d, &ctx), Ok(()));

    // ASTC HDR has the same sliced-3D requirement, plus its own channel feature.
    let hdr = TextureFormat::Astc {
        block: AstcBlock::B4x4,
        channel: AstcChannel::Hdr,
    };
    let mut d_hdr = d.clone();
    d_hdr.format = hdr;
    let ctx = texture_ctx();
    assert_eq!(
        check(&d_hdr, &ctx),
        Err(CreateTextureError::MissingFeatures(
            hdr,
            Features::TEXTURE_COMPRESSION_ASTC_SLICED_3D
        ))
    );
    let mut ctx = texture_ctx();
    ctx.features = Features::TEXTURE_COMPRESSION_ASTC_HDR
        .union(Features::TEXTURE_COMPRESSION_ASTC_SLICED_3D);
    assert_eq!(check(&d_hdr, &ctx), Ok(()));
}

#[test]
fn non_bc_astc_compressed_3d_is_invalid() {
    let ctx = texture_ctx();
    let mut d = base_texture();
    d.dimension = TextureDimension::D3;
    d.size = ext(8, 8, 2);
    d.format = TextureFormat::Etc2Rgb8Unorm;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidCompressedDimension(
            TextureDimension::D3,
            TextureFormat::Etc2Rgb8Unorm
        ))
    );
}

// ===========================================================================
// Mip level count
// ===========================================================================

#[test]
fn mip_level_count_zero_and_over_maximum() {
    let ctx = texture_ctx();

    let mut d = base_texture();
    d.mip_level_count = 0;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidMipLevelCount {
            requested: 0,
            maximum: 7,
        })
    );

    let mut d = base_texture();
    d.mip_level_count = 8;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidMipLevelCount {
            requested: 8,
            maximum: 7,
        })
    );

    let mut d = base_texture();
    d.mip_level_count = 7;
    assert_eq!(check(&d, &ctx), Ok(()));

    // 1D textures have exactly one mip level.
    let mut d = base_texture();
    d.dimension = TextureDimension::D1;
    d.size = ext(64, 1, 1);
    d.mip_level_count = 2;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidMipLevelCount {
            requested: 2,
            maximum: 1,
        })
    );
    let mut d = base_texture();
    d.dimension = TextureDimension::D1;
    d.size = ext(64, 1, 1);
    assert_eq!(check(&d, &ctx), Ok(()));
}

#[test]
fn mip_level_count_is_capped_at_max_mip_levels() {
    let mut ctx = texture_ctx();
    ctx.limits.max_texture_dimension_2d = 1 << 20;

    let mut d = base_texture();
    d.size = ext(1 << 20, 1, 1);
    d.mip_level_count = 17;
    // max_mips is 21, but MAX_MIP_LEVELS caps the maximum at 16.
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidMipLevelCount {
            requested: 17,
            maximum: 16,
        })
    );

    d.mip_level_count = 16;
    assert_eq!(check(&d, &ctx), Ok(()));
}

#[test]
fn zero_dimension_and_block_multiple_precede_mip_count_errors() {
    let ctx = texture_ctx();

    let mut d = base_texture();
    d.size = ext(0, 64, 1);
    d.mip_level_count = 0;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::Zero(TextureErrorDimension::X)
        ))
    );

    let mut d = base_texture();
    d.format = TextureFormat::Bc1RgbaUnorm;
    d.size = ext(6, 8, 1);
    d.mip_level_count = 0;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::NotMultipleOfBlockWidth {
                width: 6,
                block_width: 4,
                format: TextureFormat::Bc1RgbaUnorm,
            }
        ))
    );
}

// ===========================================================================
// Multi-planar size multiple requirement
// ===========================================================================

#[test]
fn multi_planar_size_multiple_checks() {
    let ctx = texture_ctx();

    // NV12 requires width and height to be multiples of 2.
    let mut d = base_texture();
    d.format = TextureFormat::NV12;
    d.size = ext(3, 4, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::WidthNotMultipleOf {
                width: 3,
                multiple: 2,
                format: TextureFormat::NV12,
            }
        ))
    );

    let mut d = base_texture();
    d.format = TextureFormat::NV12;
    d.size = ext(4, 3, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::HeightNotMultipleOf {
                height: 3,
                multiple: 2,
                format: TextureFormat::NV12,
            }
        ))
    );

    // With mip_level_count == 2 the requirement is shifted by one: 2 * 2 = 4.
    let mut d = base_texture();
    d.format = TextureFormat::NV12;
    d.size = ext(2, 2, 1);
    d.mip_level_count = 2;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::WidthNotMultipleOf {
                width: 2,
                multiple: 4,
                format: TextureFormat::NV12,
            }
        ))
    );

    // Height is checked after width with the shifted requirement.
    let mut d = base_texture();
    d.format = TextureFormat::NV12;
    d.size = ext(4, 2, 1);
    d.mip_level_count = 2;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::HeightNotMultipleOf {
                height: 2,
                multiple: 4,
                format: TextureFormat::NV12,
            }
        ))
    );

    // 4x4 with 2 mips satisfies the shifted requirement.
    let mut ctx = texture_ctx();
    ctx.features = Features::TEXTURE_FORMAT_NV12;
    let mut d = base_texture();
    d.format = TextureFormat::NV12;
    d.size = ext(4, 4, 1);
    d.mip_level_count = 2;
    assert_eq!(check(&d, &ctx), Ok(()));
}

#[test]
fn mip_count_precedes_multi_planar_size_multiple() {
    let ctx = texture_ctx();
    let mut d = base_texture();
    d.format = TextureFormat::NV12;
    d.size = ext(3, 4, 1);
    d.mip_level_count = 0;
    // max_mips(3x4) = 3, so the mip error wins over the width multiple error.
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidMipLevelCount {
            requested: 0,
            maximum: 3,
        })
    );
}

#[test]
fn multi_planar_size_multiple_precedes_required_features_and_transient_rules() {
    let ctx = texture_ctx();

    // P010 2x2 with 2 mips needs multiples of 4; missing features lose.
    let mut d = base_texture();
    d.format = TextureFormat::P010;
    d.size = ext(2, 2, 1);
    d.mip_level_count = 2;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::WidthNotMultipleOf {
                width: 2,
                multiple: 4,
                format: TextureFormat::P010,
            }
        ))
    );

    // Size multiple also runs before the transient-usage checks.
    let mut d = base_texture();
    d.format = TextureFormat::NV12;
    d.size = ext(3, 4, 1);
    d.usage = transient_usage();
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::WidthNotMultipleOf {
                width: 3,
                multiple: 2,
                format: TextureFormat::NV12,
            }
        ))
    );
}

// ===========================================================================
// Transient attachment rules
// ===========================================================================

#[test]
fn transient_usage_must_be_exactly_transient_or_render() {
    let ctx = texture_ctx();

    let mut d = base_texture();
    d.usage = TextureUsages::TRANSIENT_ATTACHMENT;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidTransientTextureUsage(
            TextureUsages::TRANSIENT_ATTACHMENT
        ))
    );

    let extra = transient_usage().union(TextureUsages::COPY_DST);
    let mut d = base_texture();
    d.usage = extra;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidTransientTextureUsage(extra))
    );

    let only_render = TextureUsages::RENDER_ATTACHMENT;
    let mut d = base_texture();
    d.usage = only_render;
    // No TRANSIENT_ATTACHMENT bit: not a transient descriptor at all, and
    // RENDER_ATTACHMENT alone is a valid usage.
    assert_eq!(check(&d, &ctx), Ok(()));

    let mut d = base_texture();
    d.usage = transient_usage();
    assert_eq!(check(&d, &ctx), Ok(()));
}

#[test]
fn transient_attachment_mip_layer_and_view_format_rules() {
    let ctx = texture_ctx();

    // Exactly one mip level.
    let mut d = base_texture();
    d.usage = transient_usage();
    d.mip_level_count = 2;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidTransientTextureMipLevelCount(2))
    );

    // Exactly one layer.
    let mut d = base_texture();
    d.usage = transient_usage();
    d.size = ext(64, 64, 2);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidTransientTextureLayerCount(2))
    );

    // No view formats.
    let mut d = base_texture();
    d.usage = transient_usage();
    assert_eq!(
        check_views(&d, &[TextureFormat::Rgba8UnormSrgb], &ctx),
        Err(CreateTextureError::InvalidTransientTextureViewFormats)
    );

    // Self view format is also rejected on a transient texture.
    let mut d = base_texture();
    d.usage = transient_usage();
    assert_eq!(
        check_views(&d, &[TextureFormat::Rgba8Unorm], &ctx),
        Err(CreateTextureError::InvalidTransientTextureViewFormats)
    );

    // A transient texture with no view formats is valid.
    let mut d = base_texture();
    d.usage = transient_usage();
    assert_eq!(check(&d, &ctx), Ok(()));
}

#[test]
fn transient_rule_order_is_mip_then_layer_then_view_formats() {
    let ctx = texture_ctx();

    // Mip beats layer and view formats.
    let mut d = base_texture();
    d.usage = transient_usage();
    d.mip_level_count = 2;
    d.size = ext(64, 64, 2);
    assert_eq!(
        check_views(&d, &[TextureFormat::Rgba8UnormSrgb], &ctx),
        Err(CreateTextureError::InvalidTransientTextureMipLevelCount(2))
    );

    // Layer beats view formats.
    let mut d = base_texture();
    d.usage = transient_usage();
    d.size = ext(64, 64, 2);
    assert_eq!(
        check_views(&d, &[TextureFormat::Rgba8UnormSrgb], &ctx),
        Err(CreateTextureError::InvalidTransientTextureLayerCount(2))
    );
}

#[test]
fn transient_rules_precede_feature_and_allowed_usage_checks() {
    // Invalid transient usage beats missing format features.
    let ctx = texture_ctx();
    let mut d = base_texture();
    d.format = TextureFormat::Bc1RgbaUnorm;
    d.usage = TextureUsages::TRANSIENT_ATTACHMENT;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidTransientTextureUsage(
            TextureUsages::TRANSIENT_ATTACHMENT
        ))
    );

    // Invalid transient usage beats missing allowed usages.
    let mut ctx = texture_ctx();
    ctx.format_features.allowed_usages = TextureUsages::empty();
    let bad_usage = transient_usage().union(TextureUsages::COPY_DST);
    let mut d = base_texture();
    d.usage = bad_usage;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidTransientTextureUsage(bad_usage))
    );

    // An exactly-valid transient usage still goes through the allowed-usage
    // check afterwards.
    let mut d = base_texture();
    d.usage = transient_usage();
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidFormatUsages(
            transient_usage(),
            TextureFormat::Rgba8Unorm
        ))
    );
}

// ===========================================================================
// Required format features
// ===========================================================================

#[test]
fn required_features_for_compressed_and_special_formats() {
    let ctx = texture_ctx(); // no features

    // BC
    let mut d = base_texture();
    d.format = TextureFormat::Bc1RgbaUnorm;
    d.size = ext(8, 8, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            TextureFormat::Bc1RgbaUnorm,
            Features::TEXTURE_COMPRESSION_BC
        ))
    );
    let mut ctx_bc = texture_ctx();
    ctx_bc.features = Features::TEXTURE_COMPRESSION_BC;
    let mut d = base_texture();
    d.format = TextureFormat::Bc1RgbaUnorm;
    d.size = ext(8, 8, 1);
    assert_eq!(check(&d, &ctx_bc), Ok(()));

    // ETC2
    let mut d = base_texture();
    d.format = TextureFormat::Etc2Rgb8Unorm;
    d.size = ext(8, 8, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            TextureFormat::Etc2Rgb8Unorm,
            Features::TEXTURE_COMPRESSION_ETC2
        ))
    );
    let mut ctx_etc2 = texture_ctx();
    ctx_etc2.features = Features::TEXTURE_COMPRESSION_ETC2;
    let mut d = base_texture();
    d.format = TextureFormat::Etc2Rgb8Unorm;
    d.size = ext(8, 8, 1);
    assert_eq!(check(&d, &ctx_etc2), Ok(()));

    // NV12
    let mut d = base_texture();
    d.format = TextureFormat::NV12;
    d.size = ext(4, 4, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            TextureFormat::NV12,
            Features::TEXTURE_FORMAT_NV12
        ))
    );
    let mut ctx_nv12 = texture_ctx();
    ctx_nv12.features = Features::TEXTURE_FORMAT_NV12;
    let mut d = base_texture();
    d.format = TextureFormat::NV12;
    d.size = ext(4, 4, 1);
    assert_eq!(check(&d, &ctx_nv12), Ok(()));

    // ASTC UNORM
    let astc = TextureFormat::Astc {
        block: AstcBlock::B4x4,
        channel: AstcChannel::Unorm,
    };
    let mut d = base_texture();
    d.format = astc;
    d.size = ext(8, 8, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            astc,
            Features::TEXTURE_COMPRESSION_ASTC
        ))
    );
    let mut ctx_astc = texture_ctx();
    ctx_astc.features = Features::TEXTURE_COMPRESSION_ASTC;
    let mut d = base_texture();
    d.format = astc;
    d.size = ext(8, 8, 1);
    assert_eq!(check(&d, &ctx_astc), Ok(()));

    // ASTC UNORM sRGB requires the same ASTC feature.
    let astc_srgb = TextureFormat::Astc {
        block: AstcBlock::B4x4,
        channel: AstcChannel::UnormSrgb,
    };
    let mut d = base_texture();
    d.format = astc_srgb;
    d.size = ext(8, 8, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            astc_srgb,
            Features::TEXTURE_COMPRESSION_ASTC
        ))
    );

    // ASTC HDR requires the HDR feature.
    let astc_hdr = TextureFormat::Astc {
        block: AstcBlock::B4x4,
        channel: AstcChannel::Hdr,
    };
    let mut d = base_texture();
    d.format = astc_hdr;
    d.size = ext(8, 8, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            astc_hdr,
            Features::TEXTURE_COMPRESSION_ASTC_HDR
        ))
    );
    let mut ctx_hdr = texture_ctx();
    ctx_hdr.features = Features::TEXTURE_COMPRESSION_ASTC_HDR;
    let mut d = base_texture();
    d.format = astc_hdr;
    d.size = ext(8, 8, 1);
    assert_eq!(check(&d, &ctx_hdr), Ok(()));

    // R64Uint
    let mut d = base_texture();
    d.format = TextureFormat::R64Uint;
    d.size = ext(4, 4, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            TextureFormat::R64Uint,
            Features::TEXTURE_INT64_ATOMIC
        ))
    );

    // Depth32FloatStencil8
    let mut d = base_texture();
    d.format = TextureFormat::Depth32FloatStencil8;
    d.size = ext(8, 8, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            TextureFormat::Depth32FloatStencil8,
            Features::DEPTH32FLOAT_STENCIL8
        ))
    );

    // 16-bit normalized formats
    let mut d = base_texture();
    d.format = TextureFormat::R16Unorm;
    d.size = ext(4, 4, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            TextureFormat::R16Unorm,
            Features::TEXTURE_FORMAT_16BIT_NORM
        ))
    );
}

#[test]
fn multi_planar_plane_feature_requirement_is_checked_after_base_format() {
    let ctx = texture_ctx();

    // P010 itself needs TEXTURE_FORMAT_P010...
    let mut d = base_texture();
    d.format = TextureFormat::P010;
    d.size = ext(2, 2, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            TextureFormat::P010,
            Features::TEXTURE_FORMAT_P010
        ))
    );

    // ...and its R16Unorm/Rg16Unorm planes need TEXTURE_FORMAT_16BIT_NORM.
    let mut ctx_p010 = texture_ctx();
    ctx_p010.features = Features::TEXTURE_FORMAT_P010;
    let mut d = base_texture();
    d.format = TextureFormat::P010;
    d.size = ext(2, 2, 1);
    assert_eq!(
        check(&d, &ctx_p010),
        Err(CreateTextureError::MissingFeatures(
            TextureFormat::P010,
            Features::TEXTURE_FORMAT_16BIT_NORM
        ))
    );

    let mut ctx_both = texture_ctx();
    ctx_both.features =
        Features::TEXTURE_FORMAT_P010.union(Features::TEXTURE_FORMAT_16BIT_NORM);
    let mut d = base_texture();
    d.format = TextureFormat::P010;
    d.size = ext(2, 2, 1);
    assert_eq!(check(&d, &ctx_both), Ok(()));
}

#[test]
fn required_features_precede_sample_count_rules_and_allowed_usage() {
    // BC1 with sample_count 4 and RENDER_ATTACHMENT: missing BC feature wins
    // over the multisample rules.
    let ctx = texture_ctx();
    let mut d = base_texture();
    d.format = TextureFormat::Bc1RgbaUnorm;
    d.size = ext(8, 8, 1);
    d.sample_count = 4;
    d.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            TextureFormat::Bc1RgbaUnorm,
            Features::TEXTURE_COMPRESSION_BC
        ))
    );

    // Missing features also wins over an allowed-usage mismatch.
    let mut ctx = texture_ctx();
    ctx.format_features.allowed_usages = TextureUsages::empty();
    let mut d = base_texture();
    d.format = TextureFormat::Bc1RgbaUnorm;
    d.size = ext(8, 8, 1);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            TextureFormat::Bc1RgbaUnorm,
            Features::TEXTURE_COMPRESSION_BC
        ))
    );
}

// ===========================================================================
// Multisampling rules for sample_count > 1
// ===========================================================================

#[test]
fn multisampled_valid_samples_and_flags() {
    for sample_count in [2u32, 4, 8, 16] {
        let mut d = base_texture();
        d.size = ext(8, 8, 1);
        d.sample_count = sample_count;
        d.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);
        let ctx = texture_ctx();
        assert_eq!(check(&d, &ctx), Ok(()), "sample_count {sample_count}");
    }

    // A format with only X2|X8 supports those counts but not 4.
    let mut ctx = texture_ctx();
    ctx.format_features.flags =
        TextureFormatFeatureFlags::MULTISAMPLE_X2.union(TextureFormatFeatureFlags::MULTISAMPLE_X8);
    for sample_count in [2u32, 8] {
        let mut d = base_texture();
        d.size = ext(8, 8, 1);
        d.sample_count = sample_count;
        d.usage = TextureUsages::RENDER_ATTACHMENT;
        assert_eq!(check(&d, &ctx), Ok(()));
    }
    let mut d = base_texture();
    d.size = ext(8, 8, 1);
    d.sample_count = 4;
    d.usage = TextureUsages::RENDER_ATTACHMENT;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidSampleCount(
            4,
            TextureFormat::Rgba8Unorm
        ))
    );
}

#[test]
fn multisampled_mip_count_must_be_one() {
    let ctx = texture_ctx();
    let mut d = base_texture();
    d.size = ext(8, 8, 1);
    d.mip_level_count = 2;
    d.sample_count = 4;
    d.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidMipLevelCount {
            requested: 2,
            maximum: 1,
        })
    );
}

#[test]
fn multisampled_layers_require_multisample_array_feature() {
    let ctx = texture_ctx();
    let mut d = base_texture();
    d.size = ext(8, 8, 2);
    d.sample_count = 4;
    d.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::MultisampledDepthOrArrayLayer(2)
        ))
    );

    let mut ctx_msaa_array = texture_ctx();
    ctx_msaa_array.features = Features::MULTISAMPLE_ARRAY;
    let mut d = base_texture();
    d.size = ext(8, 8, 2);
    d.sample_count = 4;
    d.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);
    assert_eq!(check(&d, &ctx_msaa_array), Ok(()));

    // Still requires RENDER_ATTACHMENT even with MULTISAMPLE_ARRAY.
    let mut d = base_texture();
    d.size = ext(8, 8, 2);
    d.sample_count = 4;
    d.usage = TextureUsages::TEXTURE_BINDING;
    assert_eq!(
        check(&d, &ctx_msaa_array),
        Err(CreateTextureError::MultisampledNotRenderAttachment)
    );
}

#[test]
fn multisampled_storage_binding_is_rejected() {
    let ctx = texture_ctx();
    let mut d = base_texture();
    d.size = ext(8, 8, 1);
    d.sample_count = 4;
    d.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::STORAGE_BINDING);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidMultisampledStorageBinding)
    );

    // STORAGE_BINDING is checked before the missing RENDER_ATTACHMENT.
    let mut d = base_texture();
    d.size = ext(8, 8, 1);
    d.sample_count = 4;
    d.usage = TextureUsages::STORAGE_BINDING;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidMultisampledStorageBinding)
    );
}

#[test]
fn multisampled_texture_must_be_render_attachment() {
    let ctx = texture_ctx();
    let mut d = base_texture();
    d.size = ext(8, 8, 1);
    d.sample_count = 4;
    d.usage = TextureUsages::TEXTURE_BINDING;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MultisampledNotRenderAttachment)
    );
}

#[test]
fn multisampled_format_flags_and_sample_count_support() {
    // No MSAA flags at all -> InvalidMultisampledFormat.
    let mut ctx = texture_ctx();
    ctx.format_features.flags = TextureFormatFeatureFlags::FILTERABLE;
    let mut d = base_texture();
    d.size = ext(8, 8, 1);
    d.sample_count = 4;
    d.usage = TextureUsages::RENDER_ATTACHMENT;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidMultisampledFormat(
            TextureFormat::Rgba8Unorm
        ))
    );

    // Some MSAA flag exists, but not for the requested sample count.
    let mut ctx = texture_ctx();
    ctx.format_features.flags = TextureFormatFeatureFlags::MULTISAMPLE_X4;
    for sample_count in [2u32, 8, 16] {
        let mut d = base_texture();
        d.size = ext(8, 8, 1);
        d.sample_count = sample_count;
        d.usage = TextureUsages::RENDER_ATTACHMENT;
        assert_eq!(
            check(&d, &ctx),
            Err(CreateTextureError::InvalidSampleCount(
                sample_count,
                TextureFormat::Rgba8Unorm
            )),
            "sample_count {sample_count}"
        );
    }
    let mut d = base_texture();
    d.size = ext(8, 8, 1);
    d.sample_count = 4;
    d.usage = TextureUsages::RENDER_ATTACHMENT;
    assert_eq!(check(&d, &ctx), Ok(()));
}

#[test]
fn multisample_rule_order() {
    // Mip error beats layers/storage/format errors.
    let mut ctx = texture_ctx();
    ctx.format_features.flags = TextureFormatFeatureFlags::empty();
    let mut d = base_texture();
    d.size = ext(8, 8, 2);
    d.mip_level_count = 2;
    d.sample_count = 4;
    d.usage = TextureUsages::STORAGE_BINDING;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidMipLevelCount {
            requested: 2,
            maximum: 1,
        })
    );

    // Layer error beats storage and format errors.
    let mut d = base_texture();
    d.size = ext(8, 8, 2);
    d.sample_count = 4;
    d.usage = TextureUsages::STORAGE_BINDING;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::MultisampledDepthOrArrayLayer(2)
        ))
    );

    // Storage error beats missing RENDER_ATTACHMENT and format flags.
    let mut d = base_texture();
    d.size = ext(8, 8, 1);
    d.sample_count = 4;
    d.usage = TextureUsages::STORAGE_BINDING;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidMultisampledStorageBinding)
    );

    // Missing RENDER_ATTACHMENT beats the format flag checks.
    let mut d = base_texture();
    d.size = ext(8, 8, 1);
    d.sample_count = 4;
    d.usage = TextureUsages::TEXTURE_BINDING;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MultisampledNotRenderAttachment)
    );

    // The format flag check beats the per-sample-count check.
    let mut ctx = texture_ctx();
    ctx.format_features.flags = TextureFormatFeatureFlags::empty();
    let mut d = base_texture();
    d.size = ext(8, 8, 1);
    d.sample_count = 4;
    d.usage = TextureUsages::RENDER_ATTACHMENT;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidMultisampledFormat(
            TextureFormat::Rgba8Unorm
        ))
    );
}

#[test]
fn multisample_rules_precede_allowed_usage_check() {
    // RENDER_ATTACHMENT is absent, so the multisample rule fires even though
    // the format also does not allow the usage.
    let mut ctx = texture_ctx();
    ctx.format_features.allowed_usages = TextureUsages::empty();
    let mut d = base_texture();
    d.size = ext(8, 8, 1);
    d.sample_count = 4;
    d.usage = TextureUsages::TEXTURE_BINDING;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MultisampledNotRenderAttachment)
    );

    // With all sample rules satisfied, the allowed-usage mismatch surfaces.
    let mut d = base_texture();
    d.size = ext(8, 8, 1);
    d.sample_count = 4;
    d.usage = TextureUsages::RENDER_ATTACHMENT;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidFormatUsages(
            TextureUsages::RENDER_ATTACHMENT,
            TextureFormat::Rgba8Unorm
        ))
    );
}

#[test]
fn sample_count_one_ignores_msaa_flags_but_sample_32_is_unsupported() {
    // No MSAA flags at all: sample_count == 1 skips every multisample rule.
    let mut ctx = texture_ctx();
    ctx.format_features.flags = TextureFormatFeatureFlags::empty();
    let d = base_texture();
    assert_eq!(check(&d, &ctx), Ok(()));

    // 32 is a valid power-of-two count for the 2D dimension step, but no
    // format's sample_count_supported accepts it.
    let ctx = texture_ctx();
    let mut d = base_texture();
    d.size = ext(8, 8, 1);
    d.sample_count = 32;
    d.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidSampleCount(
            32,
            TextureFormat::Rgba8Unorm
        ))
    );
}

#[test]
fn mip_count_error_precedes_transient_feature_and_sample_count_errors() {
    let ctx = texture_ctx();

    // Bad mip count on a transient BC texture: mip error beats the transient
    // usage/mip checks and missing BC features. max_mips(8x8) == 4.
    let mut d = base_texture();
    d.format = TextureFormat::Bc1RgbaUnorm;
    d.size = ext(8, 8, 1);
    d.mip_level_count = 0;
    d.usage = transient_usage();
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidMipLevelCount {
            requested: 0,
            maximum: 4,
        })
    );

    // Bad general mip count beats the later sample_count > 1 mip check.
    let mut d = base_texture();
    d.size = ext(8, 8, 1);
    d.mip_level_count = 0;
    d.sample_count = 4;
    d.usage = TextureUsages::RENDER_ATTACHMENT;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidMipLevelCount {
            requested: 0,
            maximum: 4,
        })
    );

    // ...and beats allowed-usage errors.
    let mut ctx = texture_ctx();
    ctx.format_features.allowed_usages = TextureUsages::empty();
    let mut d = base_texture();
    d.mip_level_count = 0;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidMipLevelCount {
            requested: 0,
            maximum: 7,
        })
    );
}

// ===========================================================================
// Allowed usages from adapter format features
// ===========================================================================

#[test]
fn allowed_usages_mismatch_is_reported_as_difference() {
    let mut ctx = texture_ctx();
    ctx.format_features.allowed_usages =
        TextureUsages::COPY_SRC.union(TextureUsages::COPY_DST);

    let mut d = base_texture();
    d.usage = TextureUsages::COPY_SRC.union(TextureUsages::TEXTURE_BINDING);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidFormatUsages(
            TextureUsages::TEXTURE_BINDING,
            TextureFormat::Rgba8Unorm
        ))
    );

    let mut d = base_texture();
    d.usage = TextureUsages::COPY_SRC.union(TextureUsages::COPY_DST).union(
        TextureUsages::TEXTURE_BINDING.union(TextureUsages::RENDER_ATTACHMENT),
    );
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidFormatUsages(
            TextureUsages::TEXTURE_BINDING.union(TextureUsages::RENDER_ATTACHMENT),
            TextureFormat::Rgba8Unorm
        ))
    );

    // A usage fully contained in the allowed set is accepted.
    let mut d = base_texture();
    d.usage = TextureUsages::COPY_SRC;
    assert_eq!(check(&d, &ctx), Ok(()));

    // Empty allowed usages reject any non-empty usage.
    let mut ctx = texture_ctx();
    ctx.format_features.allowed_usages = TextureUsages::empty();
    let mut d = base_texture();
    d.usage = TextureUsages::TEXTURE_BINDING;
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidFormatUsages(
            TextureUsages::TEXTURE_BINDING,
            TextureFormat::Rgba8Unorm
        ))
    );
}

#[test]
fn allowed_usage_error_precedes_view_format_checks() {
    let mut ctx = texture_ctx();
    ctx.format_features.allowed_usages = TextureUsages::empty();
    ctx.downlevel = DownlevelFlags::VIEW_FORMATS;
    let mut d = base_texture();
    d.usage = TextureUsages::TEXTURE_BINDING;
    assert_eq!(
        check_views(&d, &[TextureFormat::Rgba8Snorm], &ctx),
        Err(CreateTextureError::InvalidFormatUsages(
            TextureUsages::TEXTURE_BINDING,
            TextureFormat::Rgba8Unorm
        ))
    );
}

#[test]
fn allowed_usage_error_precedes_binding_view_dimension_check() {
    let mut ctx = texture_ctx();
    ctx.format_features.allowed_usages = TextureUsages::empty();
    ctx.downlevel = DownlevelFlags::empty(); // no ARBITRARY_BINDING_VIEW_DIMENSIONS
    let mut d = base_texture();
    d.usage = TextureUsages::TEXTURE_BINDING;
    d.size = ext(64, 64, 2);
    d.texture_binding_view_dimension = Some(TextureViewDimension::D2);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidFormatUsages(
            TextureUsages::TEXTURE_BINDING,
            TextureFormat::Rgba8Unorm
        ))
    );
}

// ===========================================================================
// View formats
// ===========================================================================

#[test]
fn srgb_sibling_view_formats_are_allowed_with_downlevel_flag() {
    let ctx = texture_ctx();

    // Rgba8Unorm + Rgba8UnormSrgb
    let d = base_texture();
    assert_eq!(
        check_views(&d, &[TextureFormat::Rgba8UnormSrgb], &ctx),
        Ok(())
    );

    // Rgba8UnormSrgb + Rgba8Unorm
    let mut d = base_texture();
    d.format = TextureFormat::Rgba8UnormSrgb;
    assert_eq!(
        check_views(&d, &[TextureFormat::Rgba8Unorm], &ctx),
        Ok(())
    );

    // Bgra8Unorm + Bgra8UnormSrgb
    let mut d = base_texture();
    d.format = TextureFormat::Bgra8Unorm;
    assert_eq!(
        check_views(&d, &[TextureFormat::Bgra8UnormSrgb], &ctx),
        Ok(())
    );

    // BC sRGB pair, given the BC feature.
    let mut ctx_bc = texture_ctx();
    ctx_bc.features = Features::TEXTURE_COMPRESSION_BC;
    let mut d = base_texture();
    d.format = TextureFormat::Bc1RgbaUnorm;
    d.size = ext(8, 8, 1);
    assert_eq!(
        check_views(&d, &[TextureFormat::Bc1RgbaUnormSrgb], &ctx_bc),
        Ok(())
    );

    // Multiple valid view formats are fine.
    let d = base_texture();
    assert_eq!(
        check_views(
            &d,
            &[
                TextureFormat::Rgba8Unorm,
                TextureFormat::Rgba8UnormSrgb
            ],
            &ctx
        ),
        Ok(())
    );
}

#[test]
fn non_self_view_format_requires_view_formats_downlevel_flag() {
    let mut ctx = texture_ctx();
    ctx.downlevel = DownlevelFlags::empty();

    // A non-self view format needs VIEW_FORMATS...
    let d = base_texture();
    assert_eq!(
        check_views(&d, &[TextureFormat::Rgba8UnormSrgb], &ctx),
        Err(CreateTextureError::MissingDownlevelFlags(
            DownlevelFlags::VIEW_FORMATS
        ))
    );

    // ...even if the self format is also listed.
    assert_eq!(
        check_views(
            &d,
            &[
                TextureFormat::Rgba8Unorm,
                TextureFormat::Rgba8UnormSrgb
            ],
            &ctx
        ),
        Err(CreateTextureError::MissingDownlevelFlags(
            DownlevelFlags::VIEW_FORMATS
        ))
    );

    // Listing only the self format does not need the flag.
    assert_eq!(
        check_views(&d, &[TextureFormat::Rgba8Unorm], &ctx),
        Ok(())
    );

    // No view formats at all does not need the flag.
    assert_eq!(check(&d, &ctx), Ok(()));
}

#[test]
fn incompatible_view_format_is_rejected_before_downlevel_check() {
    let ctx = texture_ctx();

    // Rgba8Unorm can only be viewed as Rgba8Unorm or Rgba8UnormSrgb.
    let d = base_texture();
    assert_eq!(
        check_views(&d, &[TextureFormat::Rgba8Snorm], &ctx),
        Err(CreateTextureError::InvalidViewFormat(
            TextureFormat::Rgba8Snorm,
            TextureFormat::Rgba8Unorm
        ))
    );

    // The error names (view format, texture format) in that order.
    let mut d = base_texture();
    d.format = TextureFormat::Rgba8UnormSrgb;
    assert_eq!(
        check_views(&d, &[TextureFormat::Rgba8Snorm], &ctx),
        Err(CreateTextureError::InvalidViewFormat(
            TextureFormat::Rgba8Snorm,
            TextureFormat::Rgba8UnormSrgb
        ))
    );

    // Incompatible view format beats missing VIEW_FORMATS downlevel flag.
    let mut ctx = texture_ctx();
    ctx.downlevel = DownlevelFlags::empty();
    let d = base_texture();
    assert_eq!(
        check_views(&d, &[TextureFormat::Rgba8Snorm], &ctx),
        Err(CreateTextureError::InvalidViewFormat(
            TextureFormat::Rgba8Snorm,
            TextureFormat::Rgba8Unorm
        ))
    );

    // A valid sibling earlier in the list does not mask a later invalid one:
    // the compatibility check is inside the loop, the downlevel check after it.
    assert_eq!(
        check_views(
            &d,
            &[
                TextureFormat::Rgba8UnormSrgb,
                TextureFormat::Rgba8Snorm
            ],
            &ctx
        ),
        Err(CreateTextureError::InvalidViewFormat(
            TextureFormat::Rgba8Snorm,
            TextureFormat::Rgba8Unorm
        ))
    );
}

#[test]
fn view_format_required_features_are_checked_first() {
    let ctx = texture_ctx();

    // Rgba16Unorm needs TEXTURE_FORMAT_16BIT_NORM; the missing feature is
    // reported before the would-be incompatibility with Rgba8Unorm.
    let d = base_texture();
    assert_eq!(
        check_views(&d, &[TextureFormat::Rgba16Unorm], &ctx),
        Err(CreateTextureError::MissingFeatures(
            TextureFormat::Rgba16Unorm,
            Features::TEXTURE_FORMAT_16BIT_NORM
        ))
    );

    // With the feature present, the compatibility error surfaces.
    let mut ctx = texture_ctx();
    ctx.features = Features::TEXTURE_FORMAT_16BIT_NORM;
    let d = base_texture();
    assert_eq!(
        check_views(&d, &[TextureFormat::Rgba16Unorm], &ctx),
        Err(CreateTextureError::InvalidViewFormat(
            TextureFormat::Rgba16Unorm,
            TextureFormat::Rgba8Unorm
        ))
    );
}

#[test]
fn view_format_checks_follow_transient_and_precede_binding_view_dimension() {
    // Transient view-formats error wins over the view format's feature check.
    let ctx = texture_ctx();
    let mut d = base_texture();
    d.usage = transient_usage();
    assert_eq!(
        check_views(&d, &[TextureFormat::Rgba16Unorm], &ctx),
        Err(CreateTextureError::InvalidTransientTextureViewFormats)
    );

    // VIEW_FORMATS downlevel is checked before texture_binding_view_dimension.
    let mut ctx = texture_ctx();
    ctx.downlevel = DownlevelFlags::CUBE_ARRAY_TEXTURES;
    let mut d = base_texture();
    d.size = ext(64, 64, 2);
    d.texture_binding_view_dimension = Some(TextureViewDimension::D2);
    assert_eq!(
        check_views(&d, &[TextureFormat::Rgba8UnormSrgb], &ctx),
        Err(CreateTextureError::MissingDownlevelFlags(
            DownlevelFlags::VIEW_FORMATS
        ))
    );
}

// ===========================================================================
// texture_binding_view_dimension
// ===========================================================================

fn no_arbitrary_ctx() -> TextureValidationContext {
    let mut ctx = texture_ctx();
    ctx.downlevel = DownlevelFlags::empty();
    ctx
}

#[test]
fn binding_view_dimension_is_ignored_when_arbitrary_dimensions_are_available() {
    let ctx = texture_ctx(); // includes ARBITRARY_BINDING_VIEW_DIMENSIONS

    let mut d = base_texture();
    d.size = ext(64, 64, 2);
    d.texture_binding_view_dimension = Some(TextureViewDimension::D2);
    assert_eq!(check(&d, &ctx), Ok(()));

    // Arbitrary binding view dimensions also bypass the square-layer and
    // CUBE_ARRAY_TEXTURES requirements.
    let mut ctx_arb = texture_ctx();
    ctx_arb.downlevel = DownlevelFlags::ARBITRARY_BINDING_VIEW_DIMENSIONS;
    let mut d = base_texture();
    d.size = ext(64, 64, 3);
    d.texture_binding_view_dimension = Some(TextureViewDimension::CubeArray);
    assert_eq!(check(&d, &ctx_arb), Ok(()));
}

#[test]
fn binding_view_dimension_d2_requires_single_layer() {
    let ctx = no_arbitrary_ctx();

    let mut d = base_texture();
    d.size = ext(64, 64, 2);
    d.texture_binding_view_dimension = Some(TextureViewDimension::D2);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidTextureBindingViewDimension(
            TextureBindingViewDimensionError::InvalidLayerCount {
                dimension: TextureViewDimension::D2,
                required: 1,
                actual: 2,
            }
        ))
    );

    let mut d = base_texture();
    d.size = ext(64, 64, 1);
    d.texture_binding_view_dimension = Some(TextureViewDimension::D2);
    assert_eq!(check(&d, &ctx), Ok(()));
}

#[test]
fn binding_view_dimension_cube_requires_six_layers() {
    let ctx = no_arbitrary_ctx();

    let mut d = base_texture();
    d.size = ext(64, 64, 6);
    d.texture_binding_view_dimension = Some(TextureViewDimension::Cube);
    assert_eq!(check(&d, &ctx), Ok(()));

    for actual in [1u32, 2, 5, 7, 12] {
        let mut d = base_texture();
        d.size = ext(64, 64, actual);
        d.texture_binding_view_dimension = Some(TextureViewDimension::Cube);
        assert_eq!(
            check(&d, &ctx),
            Err(CreateTextureError::InvalidTextureBindingViewDimension(
                TextureBindingViewDimensionError::InvalidLayerCount {
                    dimension: TextureViewDimension::Cube,
                    required: 6,
                    actual,
                }
            )),
            "actual {actual}"
        );
    }
}

#[test]
fn binding_view_dimension_cube_array_rules() {
    let mut ctx = no_arbitrary_ctx();
    ctx.downlevel = DownlevelFlags::CUBE_ARRAY_TEXTURES;

    for actual in [6u32, 12, 18] {
        let mut d = base_texture();
        d.size = ext(64, 64, actual);
        d.texture_binding_view_dimension = Some(TextureViewDimension::CubeArray);
        assert_eq!(check(&d, &ctx), Ok(()), "actual {actual}");
    }

    for actual in [1u32, 2, 5, 7, 8] {
        let mut d = base_texture();
        d.size = ext(64, 64, actual);
        d.texture_binding_view_dimension = Some(TextureViewDimension::CubeArray);
        assert_eq!(
            check(&d, &ctx),
            Err(CreateTextureError::InvalidTextureBindingViewDimension(
                TextureBindingViewDimensionError::InvalidCubeArrayLayerCount(actual)
            )),
            "actual {actual}"
        );
    }

    // Missing CUBE_ARRAY_TEXTURES is reported before the layer-multiple check.
    let ctx_no_cube_array = no_arbitrary_ctx();
    for actual in [5u32, 6] {
        let mut d = base_texture();
        d.size = ext(64, 64, actual);
        d.texture_binding_view_dimension = Some(TextureViewDimension::CubeArray);
        assert_eq!(
            check(&d, &ctx_no_cube_array),
            Err(CreateTextureError::MissingDownlevelFlags(
                DownlevelFlags::CUBE_ARRAY_TEXTURES
            )),
            "actual {actual}"
        );
    }
}

#[test]
fn binding_view_dimension_ignores_other_dimensions_and_none() {
    let ctx = no_arbitrary_ctx();

    // View dimensions other than D2/Cube/CubeArray are not subject to the
    // layer-count checks.
    let mut d = base_texture();
    d.size = ext(64, 64, 2);
    d.texture_binding_view_dimension = Some(TextureViewDimension::D2Array);
    assert_eq!(check(&d, &ctx), Ok(()));

    // 1D textures: the single layer happens to satisfy the D2 requirement.
    let mut d = base_texture();
    d.dimension = TextureDimension::D1;
    d.size = ext(64, 1, 1);
    d.texture_binding_view_dimension = Some(TextureViewDimension::D2);
    assert_eq!(check(&d, &ctx), Ok(()));

    // Upstream's check has no texture-dimension guard: for a 3D texture it
    // still compares depth_or_array_layers against Cube's required 6.
    let mut d = base_texture();
    d.dimension = TextureDimension::D3;
    d.size = ext(8, 8, 2);
    d.texture_binding_view_dimension = Some(TextureViewDimension::Cube);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidTextureBindingViewDimension(
            TextureBindingViewDimensionError::InvalidLayerCount {
                dimension: TextureViewDimension::Cube,
                required: 6,
                actual: 2,
            }
        ))
    );

    // None is always fine.
    let mut d = base_texture();
    d.size = ext(64, 64, 2);
    d.texture_binding_view_dimension = None;
    assert_eq!(check(&d, &ctx), Ok(()));
}

#[test]
fn binding_view_dimension_check_is_last() {
    // Earlier missing features win.
    let ctx = no_arbitrary_ctx();
    let mut d = base_texture();
    d.format = TextureFormat::Bc1RgbaUnorm;
    d.size = ext(8, 8, 2);
    d.texture_binding_view_dimension = Some(TextureViewDimension::D2);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::MissingFeatures(
            TextureFormat::Bc1RgbaUnorm,
            Features::TEXTURE_COMPRESSION_BC
        ))
    );

    // Earlier multisample rules win.
    let mut d = base_texture();
    d.size = ext(8, 8, 2);
    d.sample_count = 4;
    d.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);
    d.texture_binding_view_dimension = Some(TextureViewDimension::D2);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::MultisampledDepthOrArrayLayer(2)
        ))
    );

    // Earlier mip errors win.
    let mut d = base_texture();
    d.size = ext(8, 8, 2);
    d.mip_level_count = 0;
    d.texture_binding_view_dimension = Some(TextureViewDimension::D2);
    assert_eq!(
        check(&d, &ctx),
        Err(CreateTextureError::InvalidMipLevelCount {
            requested: 0,
            maximum: 4,
        })
    );
}

// ===========================================================================
// Texture descriptor helper methods
// ===========================================================================

#[test]
fn descriptor_default_view_dimension() {
    let mut d = base_texture();
    d.dimension = TextureDimension::D1;
    d.size = ext(64, 1, 1);
    assert_eq!(d.default_view_dimension(), TextureViewDimension::D1);

    let mut d = base_texture();
    d.size = ext(64, 64, 1);
    assert_eq!(d.default_view_dimension(), TextureViewDimension::D2);

    let mut d = base_texture();
    d.size = ext(64, 64, 2);
    assert_eq!(d.default_view_dimension(), TextureViewDimension::D2Array);

    let mut d = base_texture();
    d.size = ext(64, 64, 6);
    assert_eq!(d.default_view_dimension(), TextureViewDimension::D2Array);

    let mut d = base_texture();
    d.dimension = TextureDimension::D3;
    d.size = ext(8, 8, 2);
    assert_eq!(d.default_view_dimension(), TextureViewDimension::D3);
}

#[test]
fn descriptor_mip_level_size_and_footprint() {
    let mut d = base_texture();
    d.size = ext(64, 64, 1);
    d.mip_level_count = 7;
    assert_eq!(d.mip_level_size(0), Some(ext(64, 64, 1)));
    assert_eq!(d.mip_level_size(1), Some(ext(32, 32, 1)));
    assert_eq!(d.mip_level_size(2), Some(ext(16, 16, 1)));
    assert_eq!(d.mip_level_size(3), Some(ext(8, 8, 1)));
    assert_eq!(d.mip_level_size(4), Some(ext(4, 4, 1)));
    assert_eq!(d.mip_level_size(5), Some(ext(2, 2, 1)));
    assert_eq!(d.mip_level_size(6), Some(ext(1, 1, 1)));
    assert_eq!(d.mip_level_size(7), None);
    assert_eq!(d.mip_level_size(100), None);

    // 3D mips shrink the depth as well.
    let mut d = base_texture();
    d.dimension = TextureDimension::D3;
    d.size = ext(8, 8, 4);
    d.mip_level_count = 4;
    assert_eq!(d.mip_level_size(0), Some(ext(8, 8, 4)));
    assert_eq!(d.mip_level_size(1), Some(ext(4, 4, 2)));
    assert_eq!(d.mip_level_size(2), Some(ext(2, 2, 1)));
    assert_eq!(d.mip_level_size(3), Some(ext(1, 1, 1)));
    assert_eq!(d.mip_level_size(4), None);

    // D1 mips do not change the other axes.
    let mut d = base_texture();
    d.dimension = TextureDimension::D1;
    d.size = ext(64, 1, 1);
    d.mip_level_count = 1;
    assert_eq!(d.mip_level_size(0), Some(ext(64, 1, 1)));
    assert_eq!(d.mip_level_size(1), None);

    // Footprint: Rgba8Unorm is 4 bytes per pixel: 4x4x4 + 2x2x4 + 1x1x4 = 84.
    let mut d = base_texture();
    d.size = ext(4, 4, 1);
    d.mip_level_count = 3;
    assert_eq!(d.theoretical_memory_footprint(), 84);

    // BC1 is 8 bytes per 4x4 block: 2x2 blocks at level 0 (32 bytes) plus one
    // block at level 1 (8 bytes) = 40.
    let mut d = base_texture();
    d.format = TextureFormat::Bc1RgbaUnorm;
    d.size = ext(8, 8, 1);
    d.mip_level_count = 2;
    assert_eq!(d.theoretical_memory_footprint(), 40);
}

// ===========================================================================
// Buffer descriptor validation
// ===========================================================================

#[test]
fn buffer_max_size_is_checked_first() {
    let mut ctx = buffer_ctx();
    ctx.limits.max_buffer_size = 64;

    let mut d = base_buffer();
    d.size = 64;
    assert_eq!(check_buffer(&d, &ctx), Ok(()));

    let mut d = base_buffer();
    d.size = 65;
    assert_eq!(
        check_buffer(&d, &ctx),
        Err(CreateBufferError::MaxBufferSize {
            requested: 65,
            maximum: 64,
        })
    );

    // Max size beats feature, downlevel and invalid-usage errors.
    let mut d = base_buffer();
    d.size = 65;
    d.usage = BufferUsages::BLAS_INPUT;
    let mut ctx2 = buffer_ctx();
    ctx2.limits.max_buffer_size = 64;
    assert_eq!(
        check_buffer(&d, &ctx2),
        Err(CreateBufferError::MaxBufferSize {
            requested: 65,
            maximum: 64,
        })
    );

    let mut d = base_buffer();
    d.size = 65;
    d.usage = BufferUsages::empty();
    assert_eq!(
        check_buffer(&d, &ctx),
        Err(CreateBufferError::MaxBufferSize {
            requested: 65,
            maximum: 64,
        })
    );
}

#[test]
fn buffer_usage_must_be_non_empty_and_known() {
    let ctx = buffer_ctx();

    let mut d = base_buffer();
    d.usage = BufferUsages::empty();
    assert_eq!(
        check_buffer(&d, &ctx),
        Err(CreateBufferError::InvalidUsage(BufferUsages::empty()))
    );

    let unknown = BufferUsages(1 << 31);
    let mut d = base_buffer();
    d.usage = unknown;
    assert_eq!(
        check_buffer(&d, &ctx),
        Err(CreateBufferError::InvalidUsage(unknown))
    );

    let mixed = BufferUsages::COPY_DST.union(BufferUsages(1 << 31));
    let mut d = base_buffer();
    d.usage = mixed;
    assert_eq!(
        check_buffer(&d, &ctx),
        Err(CreateBufferError::InvalidUsage(mixed))
    );

    // An ordinary valid usage passes.
    let mut d = base_buffer();
    d.usage = BufferUsages::QUERY_RESOLVE;
    assert_eq!(check_buffer(&d, &ctx), Ok(()));
}

#[test]
fn buffer_blas_tlas_require_acceleration_structures_feature() {
    let ctx = buffer_ctx();

    for usage in [BufferUsages::BLAS_INPUT, BufferUsages::TLAS_INPUT] {
        let mut d = base_buffer();
        d.usage = usage;
        assert_eq!(
            check_buffer(&d, &ctx),
            Err(CreateBufferError::MissingFeatures(
                Features::ACCELERATION_STRUCTURES_ANY
            ))
        );
    }

    let mut d = base_buffer();
    d.usage = BufferUsages::BLAS_INPUT.union(BufferUsages::TLAS_INPUT);
    assert_eq!(
        check_buffer(&d, &ctx),
        Err(CreateBufferError::MissingFeatures(
            Features::ACCELERATION_STRUCTURES_ANY
        ))
    );

    for enabling in [
        Features::EXPERIMENTAL_RAY_QUERY,
        Features::EXPERIMENTAL_RAY_TRACING_PIPELINES,
        Features::ACCELERATION_STRUCTURES_ANY,
    ] {
        let mut ctx_as = buffer_ctx();
        ctx_as.features = enabling;
        for usage in [
            BufferUsages::BLAS_INPUT,
            BufferUsages::TLAS_INPUT,
            BufferUsages::BLAS_INPUT.union(BufferUsages::TLAS_INPUT),
        ] {
            let mut d = base_buffer();
            d.usage = usage;
            assert_eq!(check_buffer(&d, &ctx_as), Ok(()));
        }
    }

    // Feature check precedes the invalid-usage check.
    let mut d = base_buffer();
    d.usage = BufferUsages::BLAS_INPUT.union(BufferUsages(1 << 31));
    assert_eq!(
        check_buffer(&d, &ctx),
        Err(CreateBufferError::MissingFeatures(
            Features::ACCELERATION_STRUCTURES_ANY
        ))
    );
}

#[test]
fn buffer_index_mixing_requires_unrestricted_index_buffer() {
    let ctx = buffer_ctx(); // all downlevel flags

    for other in [
        BufferUsages::VERTEX,
        BufferUsages::UNIFORM,
        BufferUsages::INDIRECT,
        BufferUsages::STORAGE,
    ] {
        let usage = BufferUsages::INDEX.union(other);

        let mut d = base_buffer();
        d.usage = usage;
        assert_eq!(check_buffer(&d, &ctx), Ok(()), "with flag: {other:?}");

        let mut ctx_no_flag = buffer_ctx();
        ctx_no_flag.downlevel = DownlevelFlags::INDIRECT_EXECUTION;
        let mut d = base_buffer();
        d.usage = usage;
        assert_eq!(
            check_buffer(&d, &ctx_no_flag),
            Err(CreateBufferError::MissingDownlevelFlags(
                DownlevelFlags::UNRESTRICTED_INDEX_BUFFER
            )),
            "without flag: {other:?}"
        );
    }

    // INDEX alone, or INDEX with COPY_*, does not need the flag.
    let mut ctx_no_flag = buffer_ctx();
    ctx_no_flag.downlevel = DownlevelFlags::empty();
    for usage in [
        BufferUsages::INDEX,
        BufferUsages::INDEX.union(BufferUsages::COPY_DST),
        BufferUsages::INDEX.union(BufferUsages::COPY_SRC),
    ] {
        let mut d = base_buffer();
        d.usage = usage;
        assert_eq!(check_buffer(&d, &ctx_no_flag), Ok(()));
    }
}

#[test]
fn buffer_index_mix_check_precedes_invalid_usage_and_indirect() {
    // Missing UNRESTRICTED_INDEX_BUFFER wins over an unknown usage bit.
    let mut ctx = buffer_ctx();
    ctx.downlevel = DownlevelFlags::empty();
    let mut d = base_buffer();
    d.usage = BufferUsages::INDEX
        .union(BufferUsages::VERTEX)
        .union(BufferUsages(1 << 31));
    assert_eq!(
        check_buffer(&d, &ctx),
        Err(CreateBufferError::MissingDownlevelFlags(
            DownlevelFlags::UNRESTRICTED_INDEX_BUFFER
        ))
    );

    // With UNRESTRICTED_INDEX_BUFFER present, INDEX|INDIRECT then needs
    // INDIRECT_EXECUTION.
    let mut ctx = buffer_ctx();
    ctx.downlevel = DownlevelFlags::UNRESTRICTED_INDEX_BUFFER;
    let mut d = base_buffer();
    d.usage = BufferUsages::INDEX.union(BufferUsages::INDIRECT);
    assert_eq!(
        check_buffer(&d, &ctx),
        Err(CreateBufferError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );
}

#[test]
fn buffer_map_usage_mismatch_without_mappable_primary_buffers() {
    let ctx = buffer_ctx(); // no MAPPABLE_PRIMARY_BUFFERS

    // Upstream's check is a subset test: MAP_READ may only be combined with
    // COPY_DST and MAP_WRITE only with COPY_SRC. MAP_READ or MAP_WRITE alone
    // is already a subset of its permitted set, so it is allowed.
    for usage in [
        BufferUsages::MAP_READ,
        BufferUsages::MAP_WRITE,
        BufferUsages::MAP_READ.union(BufferUsages::COPY_DST),
        BufferUsages::MAP_WRITE.union(BufferUsages::COPY_SRC),
    ] {
        let mut d = base_buffer();
        d.usage = usage;
        assert_eq!(check_buffer(&d, &ctx), Ok(()), "usage {usage:?}");
    }

    // Invalid combinations: a mapping usage paired with anything outside its
    // permitted set.
    for usage in [
        BufferUsages::MAP_READ.union(BufferUsages::COPY_SRC),
        BufferUsages::MAP_READ.union(BufferUsages::INDEX),
        BufferUsages::MAP_READ.union(BufferUsages::VERTEX),
        BufferUsages::MAP_READ.union(BufferUsages::UNIFORM),
        BufferUsages::MAP_READ.union(BufferUsages::STORAGE),
        BufferUsages::MAP_READ.union(BufferUsages::INDIRECT),
        BufferUsages::MAP_READ.union(BufferUsages::QUERY_RESOLVE),
        BufferUsages::MAP_READ
            .union(BufferUsages::COPY_DST)
            .union(BufferUsages::COPY_SRC),
        BufferUsages::MAP_WRITE.union(BufferUsages::COPY_DST),
        BufferUsages::MAP_WRITE.union(BufferUsages::INDEX),
        BufferUsages::MAP_WRITE.union(BufferUsages::VERTEX),
        BufferUsages::MAP_WRITE.union(BufferUsages::UNIFORM),
        BufferUsages::MAP_WRITE.union(BufferUsages::STORAGE),
        BufferUsages::MAP_WRITE.union(BufferUsages::INDIRECT),
        BufferUsages::MAP_WRITE
            .union(BufferUsages::COPY_SRC)
            .union(BufferUsages::COPY_DST),
        BufferUsages::MAP_READ.union(BufferUsages::MAP_WRITE),
        BufferUsages::MAP_READ
            .union(BufferUsages::MAP_WRITE)
            .union(BufferUsages::COPY_DST),
    ] {
        let mut d = base_buffer();
        d.usage = usage;
        assert_eq!(
            check_buffer(&d, &ctx),
            Err(CreateBufferError::UsageMismatch(usage)),
            "usage {usage:?}"
        );
    }

    // With MAPPABLE_PRIMARY_BUFFERS, any combination is allowed.
    let mut ctx_map = buffer_ctx();
    ctx_map.features = Features::MAPPABLE_PRIMARY_BUFFERS;
    for usage in [
        BufferUsages::MAP_READ,
        BufferUsages::MAP_WRITE,
        BufferUsages::MAP_READ.union(BufferUsages::COPY_SRC),
        BufferUsages::MAP_WRITE.union(BufferUsages::COPY_DST),
        BufferUsages::MAP_READ
            .union(BufferUsages::MAP_WRITE)
            .union(BufferUsages::STORAGE),
    ] {
        let mut d = base_buffer();
        d.usage = usage;
        assert_eq!(check_buffer(&d, &ctx_map), Ok(()), "usage {usage:?}");
    }
}

#[test]
fn buffer_map_usage_mismatch_precedes_indirect_and_mapped_alignment_checks() {
    // UsageMismatch (step 5) beats INDIRECT_EXECUTION (step 6): this context
    // does not have INDIRECT_EXECUTION, yet the mismatch is reported.
    let mut ctx_no_indirect = buffer_ctx();
    ctx_no_indirect.downlevel = downlevel_without_indirect_execution();
    let bad_map = BufferUsages::MAP_WRITE.union(BufferUsages::INDIRECT);
    let mut d = base_buffer();
    d.usage = bad_map;
    assert_eq!(
        check_buffer(&d, &ctx_no_indirect),
        Err(CreateBufferError::UsageMismatch(bad_map))
    );

    // UsageMismatch (step 5) also beats mapped_at_creation alignment (step 7).
    let ctx = buffer_ctx();
    let bad_map = BufferUsages::MAP_READ.union(BufferUsages::COPY_SRC);
    let mut d = base_buffer();
    d.size = 5;
    d.mapped_at_creation = true;
    d.usage = bad_map;
    assert_eq!(
        check_buffer(&d, &ctx),
        Err(CreateBufferError::UsageMismatch(bad_map))
    );

    // MAP_READ alone is permitted, so no mismatch occurs and the alignment
    // check is the one that fires.
    let mut d = base_buffer();
    d.size = 5;
    d.mapped_at_creation = true;
    d.usage = BufferUsages::MAP_READ;
    assert_eq!(check_buffer(&d, &ctx), Err(CreateBufferError::UnalignedSize));

    // InvalidUsage (step 4) beats UsageMismatch (step 5).
    let mut d = base_buffer();
    d.usage = BufferUsages::MAP_READ.union(BufferUsages(1 << 31));
    assert_eq!(
        check_buffer(&d, &ctx),
        Err(CreateBufferError::InvalidUsage(
            BufferUsages::MAP_READ.union(BufferUsages(1 << 31))
        ))
    );
}

#[test]
fn buffer_indirect_requires_indirect_execution_downlevel_flag() {
    let ctx = buffer_ctx(); // all downlevel flags
    let mut d = base_buffer();
    d.usage = BufferUsages::INDIRECT;
    assert_eq!(check_buffer(&d, &ctx), Ok(()));

    let mut ctx_no_flag = buffer_ctx();
    ctx_no_flag.downlevel = DownlevelFlags::empty();
    let mut d = base_buffer();
    d.usage = BufferUsages::INDIRECT;
    assert_eq!(
        check_buffer(&d, &ctx_no_flag),
        Err(CreateBufferError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );

    // INDIRECT downlevel check precedes the mapped_at_creation alignment.
    let mut d = base_buffer();
    d.size = 5;
    d.mapped_at_creation = true;
    d.usage = BufferUsages::INDIRECT;
    assert_eq!(
        check_buffer(&d, &ctx_no_flag),
        Err(CreateBufferError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );
}

#[test]
fn buffer_mapped_at_creation_requires_aligned_size() {
    let ctx = buffer_ctx();

    for size in [0u64, 4, 8, 16, 64] {
        let mut d = base_buffer();
        d.size = size;
        d.mapped_at_creation = true;
        assert_eq!(check_buffer(&d, &ctx), Ok(()), "size {size}");
    }

    for size in [1u64, 2, 3, 5, 6, 7, 15] {
        let mut d = base_buffer();
        d.size = size;
        d.mapped_at_creation = true;
        assert_eq!(
            check_buffer(&d, &ctx),
            Err(CreateBufferError::UnalignedSize),
            "size {size}"
        );
    }

    // Without mapped_at_creation, an unaligned size is fine.
    let mut d = base_buffer();
    d.size = 5;
    d.mapped_at_creation = false;
    assert_eq!(check_buffer(&d, &ctx), Ok(()));
}

#[test]
fn buffer_padded_size_matches_upstream_padding_rules() {
    // Zero-sized buffers are padded to 4 bytes, even with VERTEX/INDEX.
    assert_eq!(padded_buffer_size(0, BufferUsages::COPY_DST), 4);
    assert_eq!(padded_buffer_size(0, BufferUsages::VERTEX), 4);
    assert_eq!(padded_buffer_size(0, BufferUsages::INDEX), 4);

    // Other buffers only round up to COPY_BUFFER_ALIGNMENT.
    assert_eq!(padded_buffer_size(5, BufferUsages::COPY_DST), 8);
    assert_eq!(padded_buffer_size(8, BufferUsages::STORAGE), 8);
    assert_eq!(padded_buffer_size(1, BufferUsages::UNIFORM), 4);

    // VERTEX/INDEX buffers get an extra 4-byte block of tail padding.
    assert_eq!(padded_buffer_size(4, BufferUsages::VERTEX), 8);
    assert_eq!(padded_buffer_size(5, BufferUsages::VERTEX), 12);
    assert_eq!(padded_buffer_size(5, BufferUsages::INDEX), 12);
    assert_eq!(padded_buffer_size(1, BufferUsages::VERTEX), 8);
    assert_eq!(
        padded_buffer_size(5, BufferUsages::VERTEX.union(BufferUsages::INDEX)),
        12
    );
}

// ===========================================================================
// Buffer binding validation
// ===========================================================================

#[test]
fn binding_alignment_helper_names_and_values() {
    let limits = Limits::defaults();
    assert_eq!(
        buffer_binding_type_alignment(&limits, UNIFORM),
        (256, "min_uniform_buffer_offset_alignment")
    );
    assert_eq!(
        buffer_binding_type_alignment(&limits, STORAGE_RO),
        (256, "min_storage_buffer_offset_alignment")
    );
    assert_eq!(
        buffer_binding_type_alignment(&limits, STORAGE_RW),
        (256, "min_storage_buffer_offset_alignment")
    );

    let mut custom = Limits::defaults();
    custom.min_uniform_buffer_offset_alignment = 64;
    custom.min_storage_buffer_offset_alignment = 32;
    assert_eq!(
        buffer_binding_type_alignment(&custom, UNIFORM),
        (64, "min_uniform_buffer_offset_alignment")
    );
    assert_eq!(
        buffer_binding_type_alignment(&custom, STORAGE_RW),
        (32, "min_storage_buffer_offset_alignment")
    );
}

#[test]
fn binding_offset_alignment_is_checked_before_usage() {
    let limits = Limits::defaults();

    // Uniform: unaligned offset is reported even though UNIFORM usage is
    // missing from the buffer.
    for offset in [1u64, 128, 255] {
        assert_eq!(
            validate_buffer_binding(
                1024,
                BufferUsages::COPY_DST,
                offset,
                None,
                UNIFORM,
                None,
                &limits,
                0
            ),
            Err(CreateBindGroupError::UnalignedBufferOffset {
                offset,
                limit_name: "min_uniform_buffer_offset_alignment",
                alignment: 256,
            })
        );
    }

    // Storage: same ordering, storage limit name.
    assert_eq!(
        validate_buffer_binding(
            1024,
            BufferUsages::COPY_DST,
            128,
            None,
            STORAGE_RW,
            None,
            &limits,
            0
        ),
        Err(CreateBindGroupError::UnalignedBufferOffset {
            offset: 128,
            limit_name: "min_storage_buffer_offset_alignment",
            alignment: 256,
        })
    );

    // Once aligned, the missing usage is reported.
    assert_eq!(
        validate_buffer_binding(
            1024,
            BufferUsages::COPY_DST,
            256,
            None,
            UNIFORM,
            None,
            &limits,
            0
        ),
        Err(CreateBindGroupError::MissingBufferUsage {
            required: BufferUsages::UNIFORM,
            provided: BufferUsages::COPY_DST,
        })
    );

    // Alignment error beats an explicit zero size.
    assert_eq!(
        validate_buffer_binding(
            1024,
            BufferUsages::UNIFORM,
            128,
            Some(0),
            UNIFORM,
            None,
            &limits,
            0
        ),
        Err(CreateBindGroupError::UnalignedBufferOffset {
            offset: 128,
            limit_name: "min_uniform_buffer_offset_alignment",
            alignment: 256,
        })
    );
}

#[test]
fn binding_offset_alignment_uses_custom_limits() {
    let mut limits = Limits::defaults();
    limits.min_uniform_buffer_offset_alignment = 64;
    limits.min_storage_buffer_offset_alignment = 32;

    assert_eq!(
        validate_buffer_binding(
            1024,
            BufferUsages::UNIFORM,
            64,
            Some(16),
            UNIFORM,
            None,
            &limits,
            0
        ),
        Ok(16)
    );
    assert_eq!(
        validate_buffer_binding(
            1024,
            BufferUsages::UNIFORM,
            32,
            Some(16),
            UNIFORM,
            None,
            &limits,
            0
        ),
        Err(CreateBindGroupError::UnalignedBufferOffset {
            offset: 32,
            limit_name: "min_uniform_buffer_offset_alignment",
            alignment: 64,
        })
    );
    assert_eq!(
        validate_buffer_binding(
            1024,
            BufferUsages::STORAGE,
            32,
            Some(8),
            STORAGE_RW,
            None,
            &limits,
            0
        ),
        Ok(8)
    );
    assert_eq!(
        validate_buffer_binding(
            1024,
            BufferUsages::STORAGE,
            16,
            Some(8),
            STORAGE_RW,
            None,
            &limits,
            0
        ),
        Err(CreateBindGroupError::UnalignedBufferOffset {
            offset: 16,
            limit_name: "min_storage_buffer_offset_alignment",
            alignment: 32,
        })
    );
}

#[test]
fn binding_required_usage_is_uniform_or_storage() {
    // Uniform needs UNIFORM.
    assert_eq!(
        uniform(1024, BufferUsages::COPY_DST, 0, None, None),
        Err(CreateBindGroupError::MissingBufferUsage {
            required: BufferUsages::UNIFORM,
            provided: BufferUsages::COPY_DST,
        })
    );
    assert_eq!(
        uniform(
            1024,
            BufferUsages::UNIFORM.union(BufferUsages::COPY_DST),
            0,
            None,
            None
        ),
        Ok(1024)
    );

    // Both storage flavours need STORAGE.
    for binding_type in [STORAGE_RO, STORAGE_RW] {
        assert_eq!(
            validate_buffer_binding(
                1024,
                BufferUsages::UNIFORM,
                0,
                None,
                binding_type,
                None,
                &Limits::defaults(),
                0
            ),
            Err(CreateBindGroupError::MissingBufferUsage {
                required: BufferUsages::STORAGE,
                provided: BufferUsages::UNIFORM,
            })
        );
        assert_eq!(
            validate_buffer_binding(
                1024,
                BufferUsages::STORAGE.union(BufferUsages::COPY_SRC),
                0,
                Some(16),
                binding_type,
                None,
                &Limits::defaults(),
                0
            ),
            Ok(16)
        );
    }

    // Usage is checked before an explicit zero size.
    assert_eq!(
        uniform(1024, BufferUsages::COPY_DST, 0, Some(0), None),
        Err(CreateBindGroupError::MissingBufferUsage {
            required: BufferUsages::UNIFORM,
            provided: BufferUsages::COPY_DST,
        })
    );
}

#[test]
fn binding_explicit_zero_size_is_reported_before_range_resolution() {
    // Some(0) is BindingZeroSize even when the range would otherwise be valid.
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 0, Some(0), None),
        Err(CreateBindGroupError::BindingZeroSize)
    );
    assert_eq!(
        storage(1024, BufferUsages::STORAGE, 0, Some(0), None),
        Err(CreateBindGroupError::BindingZeroSize)
    );

    // ...even when offset == buffer_size (which would be EqualsSize for None).
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 1024, Some(0), None),
        Err(CreateBindGroupError::BindingZeroSize)
    );

    // ...and even when the offset is past the end (which would be
    // BindingRangeTooLarge for a nonzero size).
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 2048, Some(0), None),
        Err(CreateBindGroupError::BindingZeroSize)
    );
}

#[test]
fn binding_none_size_uses_rest_of_buffer() {
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 256, None, None),
        Ok(768)
    );
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 0, None, None),
        Ok(1024)
    );
    assert_eq!(
        uniform(2048, BufferUsages::UNIFORM, 256, None, None),
        Ok(1792)
    );
    assert_eq!(
        uniform(131072, BufferUsages::UNIFORM, 256, None, None),
        Err(CreateBindGroupError::BufferRangeTooLarge {
            binding: 0,
            given: 130816,
            limit: 65536,
        })
    );

    // Storage effective size from None is the remaining buffer bytes.
    assert_eq!(
        storage(1024, BufferUsages::STORAGE, 256, None, None),
        Ok(768)
    );
    assert_eq!(
        storage(1028, BufferUsages::STORAGE, 0, None, None),
        Ok(1028)
    );
    // ...and it must still be a multiple of 4.
    assert_eq!(
        storage(1026, BufferUsages::STORAGE, 256, None, None),
        Err(
            CreateBindGroupError::UnalignedEffectiveBufferBindingSizeForStorage {
                size: 770,
                alignment: 4,
            }
        )
    );
    assert_eq!(
        storage(1029, BufferUsages::STORAGE, 256, None, None),
        Err(
            CreateBindGroupError::UnalignedEffectiveBufferBindingSizeForStorage {
                size: 773,
                alignment: 4,
            }
        )
    );
}

#[test]
fn binding_offset_equal_to_buffer_size_is_reported() {
    // Uniform and storage both reject offset == buffer_size when size is None.
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 1024, None, None),
        Err(CreateBindGroupError::BindingOffsetEqualsSize {
            offset: 1024,
            buffer_size: 1024,
        })
    );
    assert_eq!(
        storage(1024, BufferUsages::STORAGE, 1024, None, None),
        Err(CreateBindGroupError::BindingOffsetEqualsSize {
            offset: 1024,
            buffer_size: 1024,
        })
    );
    assert_eq!(
        uniform(0, BufferUsages::UNIFORM, 0, None, None),
        Err(CreateBindGroupError::BindingOffsetEqualsSize {
            offset: 0,
            buffer_size: 0,
        })
    );
    assert_eq!(
        uniform(256, BufferUsages::UNIFORM, 256, None, None),
        Err(CreateBindGroupError::BindingOffsetEqualsSize {
            offset: 256,
            buffer_size: 256,
        })
    );
}

#[test]
fn binding_offset_greater_than_buffer_size_is_reported() {
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 1280, None, None),
        Err(CreateBindGroupError::BindingOffsetTooLarge {
            offset: 1280,
            buffer_size: 1024,
        })
    );
    assert_eq!(
        storage(1024, BufferUsages::STORAGE, 2048, None, None),
        Err(CreateBindGroupError::BindingOffsetTooLarge {
            offset: 2048,
            buffer_size: 1024,
        })
    );
    assert_eq!(
        uniform(768, BufferUsages::UNIFORM, 1024, None, None),
        Err(CreateBindGroupError::BindingOffsetTooLarge {
            offset: 1024,
            buffer_size: 768,
        })
    );
}

#[test]
fn binding_some_size_range_resolution() {
    // Valid ranges, including the exact end boundary.
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 256, Some(768), None),
        Ok(768)
    );
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 256, Some(512), None),
        Ok(512)
    );
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 0, Some(1024), None),
        Ok(1024)
    );

    // Range ending one byte past the buffer.
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 256, Some(769), None),
        Err(CreateBindGroupError::BindingRangeTooLarge {
            offset: 256,
            binding_size: 769,
            buffer_size: 1024,
        })
    );
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 0, Some(1025), None),
        Err(CreateBindGroupError::BindingRangeTooLarge {
            offset: 0,
            binding_size: 1025,
            buffer_size: 1024,
        })
    );

    // With an explicit size, an offset beyond the buffer is also a range
    // error, not an offset error.
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 2048, Some(256), None),
        Err(CreateBindGroupError::BindingRangeTooLarge {
            offset: 2048,
            binding_size: 256,
            buffer_size: 1024,
        })
    );

    // offset + size overflow is reported as a range error.
    let high_offset = u64::MAX - 255; // still a multiple of 256
    assert_eq!(high_offset % 256, 0);
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, high_offset, Some(256), None),
        Err(CreateBindGroupError::BindingRangeTooLarge {
            offset: high_offset,
            binding_size: 256,
            buffer_size: 1024,
        })
    );
    // Adding 255 does not overflow but still ends past the buffer.
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, high_offset, Some(255), None),
        Err(CreateBindGroupError::BindingRangeTooLarge {
            offset: high_offset,
            binding_size: 255,
            buffer_size: 1024,
        })
    );
}

#[test]
fn binding_storage_effective_size_alignment() {
    for size in [1u64, 2, 3, 5, 6, 7] {
        assert_eq!(
            storage(1024, BufferUsages::STORAGE, 0, Some(size), None),
            Err(
                CreateBindGroupError::UnalignedEffectiveBufferBindingSizeForStorage {
                    size,
                    alignment: 4,
                }
            ),
            "size {size}"
        );
    }

    for size in [4u64, 8, 12, 16, 1024] {
        assert_eq!(
            storage(1024, BufferUsages::STORAGE, 0, Some(size), None),
            Ok(size),
            "size {size}"
        );
    }

    // Uniform bindings have no effective-size alignment requirement.
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 0, Some(6), None),
        Ok(6)
    );
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 0, Some(3), None),
        Ok(3)
    );

    // Range overflow is checked before the storage alignment check.
    assert_eq!(
        storage(1024, BufferUsages::STORAGE, 1024, Some(6), None),
        Err(CreateBindGroupError::BindingRangeTooLarge {
            offset: 1024,
            binding_size: 6,
            buffer_size: 1024,
        })
    );

    // Storage alignment is checked before the binding size limit.
    let mut limits = Limits::defaults();
    limits.max_storage_buffer_binding_size = 4;
    assert_eq!(
        validate_buffer_binding(
            1024,
            BufferUsages::STORAGE,
            0,
            Some(6),
            STORAGE_RW,
            None,
            &limits,
            0
        ),
        Err(
            CreateBindGroupError::UnalignedEffectiveBufferBindingSizeForStorage {
                size: 6,
                alignment: 4,
            }
        )
    );
}

#[test]
fn binding_size_limit_uniform() {
    let limits = Limits::defaults();

    // Exactly at the limit is allowed.
    assert_eq!(
        uniform(200000, BufferUsages::UNIFORM, 0, Some(65536), None),
        Ok(65536)
    );
    // One block over the limit is rejected, echoing the binding index.
    assert_eq!(
        validate_buffer_binding(
            200000,
            BufferUsages::UNIFORM,
            0,
            Some(65540),
            UNIFORM,
            None,
            &limits,
            7
        ),
        Err(CreateBindGroupError::BufferRangeTooLarge {
            binding: 7,
            given: 65540,
            limit: 65536,
        })
    );
    // A late-sized binding is limited by the same maximum.
    assert_eq!(
        uniform(131072, BufferUsages::UNIFORM, 0, None, None),
        Err(CreateBindGroupError::BufferRangeTooLarge {
            binding: 0,
            given: 131072,
            limit: 65536,
        })
    );
    // A valid late-sized binding.
    assert_eq!(
        uniform(65536, BufferUsages::UNIFORM, 0, None, None),
        Ok(65536)
    );
}

#[test]
fn binding_size_limit_storage() {
    let mut limits = Limits::defaults();
    limits.max_storage_buffer_binding_size = 1024;

    // Exactly at the limit is allowed.
    assert_eq!(
        validate_buffer_binding(
            4096,
            BufferUsages::STORAGE,
            0,
            Some(1024),
            STORAGE_RW,
            None,
            &limits,
            3
        ),
        Ok(1024)
    );
    // Multiple of 4 above the limit.
    assert_eq!(
        validate_buffer_binding(
            4096,
            BufferUsages::STORAGE,
            0,
            Some(1028),
            STORAGE_RW,
            None,
            &limits,
            3
        ),
        Err(CreateBindGroupError::BufferRangeTooLarge {
            binding: 3,
            given: 1028,
            limit: 1024,
        })
    );
    // Late-sized binding.
    assert_eq!(
        validate_buffer_binding(
            4096,
            BufferUsages::STORAGE,
            0,
            None,
            STORAGE_RW,
            None,
            &limits,
            3
        ),
        Err(CreateBindGroupError::BufferRangeTooLarge {
            binding: 3,
            given: 4096,
            limit: 1024,
        })
    );

    // Default storage limit is 128 MiB.
    let defaults = Limits::defaults();
    let limit = defaults.max_storage_buffer_binding_size;
    assert_eq!(limit, 128 << 20);
    assert_eq!(
        uniform(1, BufferUsages::UNIFORM, 0, None, None),
        Ok(1)
    );
    assert_eq!(
        storage(limit + 4, BufferUsages::STORAGE, 0, Some(limit), None),
        Ok(limit)
    );
    assert_eq!(
        storage(limit + 8, BufferUsages::STORAGE, 0, Some(limit + 4), None),
        Err(CreateBindGroupError::BufferRangeTooLarge {
            binding: 0,
            given: limit + 4,
            limit,
        })
    );
}

#[test]
fn binding_range_error_precedes_binding_size_limit_and_min_size() {
    // Buffer-bound range error beats the max binding size error.
    assert_eq!(
        uniform(200000, BufferUsages::UNIFORM, 256, Some(200000), None),
        Err(CreateBindGroupError::BindingRangeTooLarge {
            offset: 256,
            binding_size: 200000,
            buffer_size: 200000,
        })
    );

    // Binding size limit beats min_binding_size.
    assert_eq!(
        uniform(
            200000,
            BufferUsages::UNIFORM,
            0,
            Some(65540),
            Some(100000)
        ),
        Err(CreateBindGroupError::BufferRangeTooLarge {
            binding: 0,
            given: 65540,
            limit: 65536,
        })
    );

    // Range error beats min_binding_size.
    assert_eq!(
        uniform(512, BufferUsages::UNIFORM, 0, Some(513), Some(512)),
        Err(CreateBindGroupError::BindingRangeTooLarge {
            offset: 0,
            binding_size: 513,
            buffer_size: 512,
        })
    );
}

#[test]
fn binding_min_binding_size_is_checked_after_limit() {
    // Actual binding size smaller than min.
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 0, Some(256), Some(512)),
        Err(CreateBindGroupError::BindingSizeTooSmall {
            actual: 256,
            min: 512,
        })
    );
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 0, Some(256), Some(256)),
        Ok(256)
    );

    // Late-sized binding: full remainder.
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 256, None, Some(512)),
        Ok(768)
    );
    assert_eq!(
        uniform(768, BufferUsages::UNIFORM, 256, None, Some(512)),
        Ok(512)
    );
    assert_eq!(
        uniform(512, BufferUsages::UNIFORM, 256, None, Some(512)),
        Err(CreateBindGroupError::BindingSizeTooSmall {
            actual: 256,
            min: 512,
        })
    );

    // Storage binding: actual size must still be 4-aligned first.
    assert_eq!(
        storage(1024, BufferUsages::STORAGE, 0, Some(4), Some(8)),
        Err(CreateBindGroupError::BindingSizeTooSmall {
            actual: 4,
            min: 8,
        })
    );
    assert_eq!(
        storage(1024, BufferUsages::STORAGE, 0, Some(8), Some(8)),
        Ok(8)
    );

    // The minimum is only a minimum: a larger resolved binding is fine.
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 0, Some(512), Some(64)),
        Ok(512)
    );

    // Some(0) is a trivially satisfied minimum, not "no minimum".
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 0, Some(16), Some(0)),
        Ok(16)
    );

    // offset == buffer_size is still reported before the minimum check.
    assert_eq!(
        uniform(1024, BufferUsages::UNIFORM, 1024, None, Some(512)),
        Err(CreateBindGroupError::BindingOffsetEqualsSize {
            offset: 1024,
            buffer_size: 1024,
        })
    );
}

#[test]
fn binding_storage_read_only_and_read_write_share_rules() {
    let limits = Limits::defaults();
    for binding_type in [STORAGE_RO, STORAGE_RW] {
        // Usage.
        assert_eq!(
            validate_buffer_binding(
                1024,
                BufferUsages::UNIFORM,
                0,
                None,
                binding_type,
                None,
                &limits,
                0
            ),
            Err(CreateBindGroupError::MissingBufferUsage {
                required: BufferUsages::STORAGE,
                provided: BufferUsages::UNIFORM,
            })
        );

        // Alignment.
        assert_eq!(
            validate_buffer_binding(
                1024,
                BufferUsages::STORAGE,
                128,
                None,
                binding_type,
                None,
                &limits,
                0
            ),
            Err(CreateBindGroupError::UnalignedBufferOffset {
                offset: 128,
                limit_name: "min_storage_buffer_offset_alignment",
                alignment: 256,
            })
        );

        // Effective size alignment.
        assert_eq!(
            validate_buffer_binding(
                1024,
                BufferUsages::STORAGE,
                0,
                Some(6),
                binding_type,
                None,
                &limits,
                0
            ),
            Err(
                CreateBindGroupError::UnalignedEffectiveBufferBindingSizeForStorage {
                    size: 6,
                    alignment: 4,
                }
            )
        );

        // Valid.
        assert_eq!(
            validate_buffer_binding(
                1024,
                BufferUsages::STORAGE,
                256,
                Some(16),
                binding_type,
                None,
                &limits,
                0
            ),
            Ok(16)
        );
    }
}
