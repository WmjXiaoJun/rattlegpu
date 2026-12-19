//! Oracle-free tests for the Rattle test target.
//!
//! These tests use only the crate's own API so that Rattle (which cannot
//! consume Cargo dev-dependencies such as upstream `wgpu-types`) can compile
//! and run them. The more exhaustive differential oracle lives in
//! `tests/*_oracle.rs` and is Cargo-only.

use crate::binding::{
    validate_buffer_binding, BufferBindingType, CreateBindGroupError,
};
use crate::buffer::{
    padded_buffer_size, validate_buffer_descriptor, BufferDescriptor, BufferValidationContext,
    CreateBufferError,
};
use crate::copy::{
    validate_linear_texture_data, validate_texture_copy_dst_format,
    validate_texture_copy_range, validate_texture_copy_src_format,
    BufferTextureCopyInfoError, CopySide, TexelCopyBufferLayout, TexelCopyTextureInfo,
    TransferError,
};
use crate::extent::{Extent3d, TextureDimension, TextureViewDimension};
use crate::flags::{
    BufferUsages, DownlevelFlags, Features, TextureFormatFeatureFlags, TextureUsages,
};
use crate::format::{TextureAspect, TextureFormat, TextureFormatFeatures};
use crate::limits::Limits;
use crate::origin::Origin3d;
use crate::sampler::{
    validate_sampler_descriptor, CreateSamplerError, SamplerDescriptor,
    SamplerFilterErrorType, SamplerValidationContext,
};
use crate::texture::{
    validate_texture_descriptor, validate_texture_dimension_size, CreateTextureError,
    TextureBindingViewDimensionError, TextureDescriptor, TextureDimensionError,
    TextureErrorDimension, TextureValidationContext,
};

fn rgba_ctx() -> TextureValidationContext {
    TextureValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
        format_features: TextureFormatFeatures {
            allowed_usages: TextureUsages::COPY_SRC
                .union(TextureUsages::COPY_DST)
                .union(TextureUsages::TEXTURE_BINDING)
                .union(TextureUsages::RENDER_ATTACHMENT),
            flags: TextureFormatFeatureFlags::MULTISAMPLE_X4,
        },
    }
}

fn rgba_desc() -> TextureDescriptor {
    TextureDescriptor {
        size: Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::COPY_DST
            .union(TextureUsages::TEXTURE_BINDING)
            .union(TextureUsages::RENDER_ATTACHMENT),
        texture_binding_view_dimension: None,
    }
}

#[test]
fn extent_geometry_matches_known_vectors() {
    let e = Extent3d {
        width: 100,
        height: 60,
        depth_or_array_layers: 1,
    };
    assert_eq!(e.max_mips(TextureDimension::D1), 1);
    assert_eq!(e.max_mips(TextureDimension::D2), 7);
    assert_eq!(e.mip_level_size(0, TextureDimension::D2), e);
    assert_eq!(
        e.mip_level_size(3, TextureDimension::D2),
        Extent3d {
            width: 12,
            height: 7,
            depth_or_array_layers: 1
        }
    );
    assert_eq!(
        e.mip_level_size(6, TextureDimension::D2),
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1
        }
    );
    assert_eq!(e.max_mips(TextureDimension::D3), 7);

    let bc1 = Extent3d {
        width: 5,
        height: 6,
        depth_or_array_layers: 1,
    };
    assert_eq!(
        bc1.physical_size(TextureFormat::Bc1RgbaUnorm),
        Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1
        }
    );
    assert_eq!(
        bc1.physical_size(TextureFormat::Rgba8Unorm),
        bc1
    );
}

#[test]
fn format_table_is_complete_and_spot_checks_are_right() {
    let formats = TextureFormat::all_formats();
    assert_eq!(formats.len(), 118);
    let mut i = 0;
    while i < formats.len() {
        let a = formats[i];
        let mut j = i + 1;
        while j < formats.len() {
            assert!(a != formats[j]);
            j += 1;
        }
        i += 1;
    }

    assert_eq!(TextureFormat::Rgba8Unorm.block_dimensions(), (1, 1));
    assert_eq!(TextureFormat::Rgba8Unorm.block_copy_size(None), Some(4));
    assert_eq!(TextureFormat::Bc1RgbaUnorm.block_dimensions(), (4, 4));
    assert_eq!(TextureFormat::Bc1RgbaUnorm.block_copy_size(None), Some(8));
    assert_eq!(TextureFormat::Depth24Plus.block_copy_size(None), None);
    assert_eq!(TextureFormat::NV12.block_copy_size(None), None);
    assert_eq!(
        TextureFormat::NV12.block_copy_size(Some(TextureAspect::Plane0)),
        Some(1)
    );
    assert_eq!(
        TextureFormat::NV12.block_copy_size(Some(TextureAspect::Plane1)),
        Some(2)
    );
    assert_eq!(
        TextureFormat::Rgba8UnormSrgb.remove_srgb_suffix(),
        TextureFormat::Rgba8Unorm
    );
    assert!(TextureFormat::Rgba8UnormSrgb.has_srgb_suffix());
    assert!(!TextureFormat::Rgba8Unorm.has_srgb_suffix());
    assert_eq!(
        TextureFormat::Rgba8Unorm
            .theoretical_memory_footprint(Extent3d {
                width: 7,
                height: 12,
                depth_or_array_layers: 2,
            }),
        7u64 * 12u64 * 2u64 * 4u64
    );
}

#[test]
fn copy_layout_known_3d_vector_agrees() {
    let layout = TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(48),
        rows_per_image: Some(20),
    };
    let size = Extent3d {
        width: 7,
        height: 12,
        depth_or_array_layers: 4,
    };
    let info = layout.get_buffer_texture_copy_info(
        TextureFormat::Rgba8Unorm,
        TextureAspect::All,
        &size,
    );
    match info {
        Ok(info) => {
            assert_eq!(info.width_blocks, 7);
            assert_eq!(info.height_blocks, 12);
            assert_eq!(info.row_bytes_dense, 28);
            assert_eq!(info.row_stride_bytes, 48);
            assert_eq!(info.image_stride_rows, 20);
            assert_eq!(info.image_bytes_dense, 556);
            assert_eq!(info.image_stride_bytes, 960);
            assert_eq!(info.bytes_in_copy, 3436);
        }
        Err(_) => {
            assert!(false);
        }
    }

    assert_eq!(
        validate_linear_texture_data(
            &layout,
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            4000,
            CopySide::Dst,
            &size
        ),
        Ok((3436, 960, false))
    );
}

#[test]
fn copy_layout_rejects_bad_strides_and_ranges() {
    let size = Extent3d {
        width: 7,
        height: 12,
        depth_or_array_layers: 1,
    };

    let no_bpr = TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: None,
        rows_per_image: None,
    };
    assert_eq!(
        validate_linear_texture_data(
            &no_bpr,
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            1000,
            CopySide::Src,
            &size
        ),
        Err(TransferError::UnspecifiedBytesPerRow)
    );

    let too_small = TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(20),
        rows_per_image: None,
    };
    assert_eq!(
        too_small.get_buffer_texture_copy_info(
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            &size
        ),
        Err(BufferTextureCopyInfoError::InvalidBytesPerRow)
    );

    let exact = TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(28),
        rows_per_image: Some(12),
    };
    assert_eq!(
        validate_linear_texture_data(
            &exact,
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            336,
            CopySide::Src,
            &size
        ),
        Ok((336, 336, true))
    );

    assert_eq!(
        validate_linear_texture_data(
            &exact,
            TextureFormat::Rgba8Unorm,
            TextureAspect::All,
            335,
            CopySide::Dst,
            &size
        ),
        Err(TransferError::BufferEndOffsetOverrun {
            start_offset: 0,
            size: 336,
            buffer_size: 335,
            side: CopySide::Dst,
        })
    );

    // A non-copyable aspect is an error in this port, never a panic.
    assert_eq!(
        validate_linear_texture_data(
            &exact,
            TextureFormat::Depth24PlusStencil8,
            TextureAspect::All,
            1000,
            CopySide::Dst,
            &size
        ),
        Err(TransferError::InvalidFormatAspect {
            format: TextureFormat::Depth24PlusStencil8,
            aspect: TextureAspect::All,
        })
    );

    assert_eq!(
        validate_texture_copy_src_format(
            TextureFormat::Depth24PlusStencil8,
            TextureAspect::DepthOnly
        ),
        Err(TransferError::CopyFromForbiddenTextureFormatAspect {
            format: TextureFormat::Depth24PlusStencil8,
            aspect: TextureAspect::DepthOnly,
        })
    );
    assert_eq!(
        validate_texture_copy_dst_format(TextureFormat::Depth32Float, TextureAspect::All),
        Err(TransferError::CopyToForbiddenTextureFormat(
            TextureFormat::Depth32Float
        ))
    );
    assert_eq!(
        validate_texture_copy_dst_format(TextureFormat::Rgba8Unorm, TextureAspect::All),
        Ok(())
    );
}

#[test]
fn texture_accepts_a_baseline_descriptor() {
    let ctx = rgba_ctx();
    let desc = rgba_desc();
    assert_eq!(validate_texture_descriptor(&desc, &[], &ctx), Ok(()));
    assert_eq!(desc.default_view_dimension(), TextureViewDimension::D2);
    assert_eq!(desc.mip_level_size(0), Some(desc.size));
    assert_eq!(desc.mip_level_size(1), None);
    assert_eq!(desc.theoretical_memory_footprint(), 64u64);
}

#[test]
fn texture_rejects_invalid_usage_and_dimensions_in_order() {
    let ctx = rgba_ctx();

    let mut desc = rgba_desc();
    desc.usage = TextureUsages::empty();
    assert_eq!(
        validate_texture_descriptor(&desc, &[], &ctx),
        Err(CreateTextureError::InvalidUsage(TextureUsages::empty()))
    );

    // The empty usage check precedes dimension validation.
    desc.size.width = 0;
    desc.usage = TextureUsages::empty();
    assert_eq!(
        validate_texture_descriptor(&desc, &[], &ctx),
        Err(CreateTextureError::InvalidUsage(TextureUsages::empty()))
    );

    let mut desc = rgba_desc();
    desc.size.width = 0;
    assert_eq!(
        validate_texture_descriptor(&desc, &[], &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::Zero(TextureErrorDimension::X)
        ))
    );

    let mut desc = rgba_desc();
    desc.size.width = 8193;
    assert_eq!(
        validate_texture_descriptor(&desc, &[], &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::LimitExceeded {
                dim: TextureErrorDimension::X,
                given: 8193,
                limit: 8192,
            }
        ))
    );

    // D1 height must be 1; it is reported as a limit failure, not zero.
    assert_eq!(
        validate_texture_dimension_size(
            TextureDimension::D1,
            Extent3d {
                width: 8,
                height: 2,
                depth_or_array_layers: 1
            },
            1,
            &Limits::defaults()
        ),
        Err(TextureDimensionError::LimitExceeded {
            dim: TextureErrorDimension::Y,
            given: 2,
            limit: 1,
        })
    );
    assert_eq!(
        validate_texture_dimension_size(
            TextureDimension::D2,
            Extent3d {
                width: 8,
                height: 8,
                depth_or_array_layers: 1
            },
            3,
            &Limits::defaults()
        ),
        Err(TextureDimensionError::InvalidSampleCount(3))
    );
}

#[test]
fn texture_rejects_bad_mips_compression_and_depth_dimensions() {
    let ctx = rgba_ctx();

    let mut desc = rgba_desc();
    desc.mip_level_count = 4; // 4x4 supports at most 3 mips.
    assert_eq!(
        validate_texture_descriptor(&desc, &[], &ctx),
        Err(CreateTextureError::InvalidMipLevelCount {
            requested: 4,
            maximum: 3,
        })
    );

    let mut desc = rgba_desc();
    desc.format = TextureFormat::Bc1RgbaUnorm;
    desc.size.width = 6;
    assert_eq!(
        validate_texture_descriptor(&desc, &[], &ctx),
        Err(CreateTextureError::InvalidDimension(
            TextureDimensionError::NotMultipleOfBlockWidth {
                width: 6,
                block_width: 4,
                format: TextureFormat::Bc1RgbaUnorm,
            }
        ))
    );

    let mut desc = rgba_desc();
    desc.format = TextureFormat::Depth24Plus;
    desc.dimension = TextureDimension::D1;
    desc.size.height = 1;
    assert_eq!(
        validate_texture_descriptor(&desc, &[], &ctx),
        Err(CreateTextureError::InvalidDepthDimension(
            TextureDimension::D1,
            TextureFormat::Depth24Plus
        ))
    );
}

#[test]
fn texture_rejects_bad_sample_count_view_formats_and_binding_dimension() {
    let mut ctx = rgba_ctx();
    ctx.format_features.flags = TextureFormatFeatureFlags::MULTISAMPLE_X4;

    let mut desc = rgba_desc();
    desc.sample_count = 4;
    assert_eq!(validate_texture_descriptor(&desc, &[], &ctx), Ok(()));

    desc.usage = TextureUsages::COPY_DST;
    assert_eq!(
        validate_texture_descriptor(&desc, &[], &ctx),
        Err(CreateTextureError::MultisampledNotRenderAttachment)
    );

    let mut context_without_texture_binding = rgba_ctx();
    context_without_texture_binding.format_features.allowed_usages =
        TextureUsages::COPY_DST.union(TextureUsages::RENDER_ATTACHMENT);
    let mut desc = rgba_desc();
    desc.usage = TextureUsages::TEXTURE_BINDING;
    assert_eq!(
        validate_texture_descriptor(&desc, &[], &context_without_texture_binding),
        Err(CreateTextureError::InvalidFormatUsages(
            TextureUsages::TEXTURE_BINDING,
            TextureFormat::Rgba8Unorm
        ))
    );

    let desc = rgba_desc();
    assert_eq!(
        validate_texture_descriptor(&desc, &[TextureFormat::Bgra8Unorm], &rgba_ctx()),
        Err(CreateTextureError::InvalidViewFormat(
            TextureFormat::Bgra8Unorm,
            TextureFormat::Rgba8Unorm
        ))
    );
    assert_eq!(
        validate_texture_descriptor(
            &desc,
            &[TextureFormat::Rgba8UnormSrgb],
            &rgba_ctx()
        ),
        Err(CreateTextureError::MissingDownlevelFlags(
            DownlevelFlags::VIEW_FORMATS
        ))
    );
    let mut ctx_with_view_formats = rgba_ctx();
    ctx_with_view_formats.downlevel = DownlevelFlags::VIEW_FORMATS;
    assert_eq!(
        validate_texture_descriptor(
            &desc,
            &[TextureFormat::Rgba8UnormSrgb],
            &ctx_with_view_formats
        ),
        Ok(())
    );

    let mut desc = rgba_desc();
    desc.size.depth_or_array_layers = 2;
    desc.texture_binding_view_dimension = Some(TextureViewDimension::Cube);
    assert_eq!(
        validate_texture_descriptor(&desc, &[], &rgba_ctx()),
        Err(CreateTextureError::InvalidTextureBindingViewDimension(
            TextureBindingViewDimensionError::InvalidLayerCount {
                dimension: TextureViewDimension::Cube,
                required: 6,
                actual: 2,
            }
        ))
    );
}

#[test]
fn extreme_helper_arithmetic_saturates_instead_of_panicking() {
    // These are outside the validation limits, so the exact value is not a
    // WebGPU answer; the point is that the helpers stay total.
    assert_eq!(padded_buffer_size(u64::MAX, BufferUsages::VERTEX), u64::MAX);
    assert_eq!(padded_buffer_size(u64::MAX, BufferUsages::COPY_DST), u64::MAX - 3);
    assert_eq!(
        TextureFormat::Rgba8Unorm.theoretical_memory_footprint(Extent3d {
            width: u32::MAX,
            height: u32::MAX,
            depth_or_array_layers: u32::MAX,
        }),
        u64::MAX
    );
    let huge = Extent3d {
        width: u32::MAX,
        height: u32::MAX,
        depth_or_array_layers: 1,
    };
    assert_eq!(huge.physical_size(TextureFormat::Bc1RgbaUnorm).width, u32::MAX);
}

#[test]
fn buffer_descriptor_validation_rules_and_order() {
    let mut ctx = BufferValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
    };

    let good = BufferDescriptor {
        size: 16,
        usage: BufferUsages::UNIFORM.union(BufferUsages::COPY_DST),
        mapped_at_creation: false,
    };
    assert_eq!(validate_buffer_descriptor(&good, &ctx), Ok(()));

    let mut desc = good.clone();
    desc.size = 5;
    desc.mapped_at_creation = true;
    assert_eq!(
        validate_buffer_descriptor(&desc, &ctx),
        Err(CreateBufferError::UnalignedSize)
    );

    let usage = BufferUsages::MAP_READ.union(BufferUsages::VERTEX);
    let desc = BufferDescriptor {
        size: 16,
        usage,
        mapped_at_creation: false,
    };
    assert_eq!(
        validate_buffer_descriptor(&desc, &ctx),
        Err(CreateBufferError::UsageMismatch(usage))
    );

    let desc = BufferDescriptor {
        size: 16,
        usage: BufferUsages::INDEX.union(BufferUsages::VERTEX),
        mapped_at_creation: false,
    };
    assert_eq!(
        validate_buffer_descriptor(&desc, &ctx),
        Err(CreateBufferError::MissingDownlevelFlags(
            DownlevelFlags::UNRESTRICTED_INDEX_BUFFER
        ))
    );
    ctx.downlevel = ctx.downlevel.union(DownlevelFlags::UNRESTRICTED_INDEX_BUFFER);
    assert_eq!(validate_buffer_descriptor(&desc, &ctx), Ok(()));

    let desc = BufferDescriptor {
        size: 16,
        usage: BufferUsages::INDIRECT,
        mapped_at_creation: false,
    };
    assert_eq!(
        validate_buffer_descriptor(&desc, &ctx),
        Err(CreateBufferError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );

    let desc = BufferDescriptor {
        size: Limits::defaults().max_buffer_size + 1,
        usage: BufferUsages::COPY_DST,
        mapped_at_creation: false,
    };
    assert_eq!(
        validate_buffer_descriptor(&desc, &ctx),
        Err(CreateBufferError::MaxBufferSize {
            requested: Limits::defaults().max_buffer_size + 1,
            maximum: Limits::defaults().max_buffer_size,
        })
    );

    assert_eq!(padded_buffer_size(0, BufferUsages::empty()), 4);
    assert_eq!(padded_buffer_size(8, BufferUsages::VERTEX), 12);
    assert_eq!(padded_buffer_size(5, BufferUsages::COPY_DST), 8);
}

#[test]
fn buffer_binding_validation_rules() {
    let limits = Limits::defaults();
    let uniform = BufferBindingType::Uniform;
    let storage = BufferBindingType::Storage { read_only: false };

    assert_eq!(
        validate_buffer_binding(
            1024,
            BufferUsages::UNIFORM,
            128,
            Some(64),
            uniform,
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

    assert_eq!(
        validate_buffer_binding(
            1024,
            BufferUsages::COPY_DST,
            0,
            Some(64),
            uniform,
            None,
            &limits,
            0
        ),
        Err(CreateBindGroupError::MissingBufferUsage {
            required: BufferUsages::UNIFORM,
            provided: BufferUsages::COPY_DST,
        })
    );

    assert_eq!(
        validate_buffer_binding(
            1024,
            BufferUsages::UNIFORM,
            0,
            Some(64),
            uniform,
            None,
            &limits,
            0
        ),
        Ok(64)
    );
    assert_eq!(
        validate_buffer_binding(
            1024,
            BufferUsages::UNIFORM,
            0,
            Some(0),
            uniform,
            None,
            &limits,
            0
        ),
        Err(CreateBindGroupError::BindingZeroSize)
    );
    assert_eq!(
        validate_buffer_binding(
            1024,
            BufferUsages::UNIFORM,
            0,
            Some(2000),
            uniform,
            None,
            &limits,
            0
        ),
        Err(CreateBindGroupError::BindingRangeTooLarge {
            offset: 0,
            binding_size: 2000,
            buffer_size: 1024,
        })
    );

    assert_eq!(
        validate_buffer_binding(
            256,
            BufferUsages::UNIFORM,
            256,
            None,
            uniform,
            None,
            &limits,
            0
        ),
        Err(CreateBindGroupError::BindingOffsetEqualsSize {
            offset: 256,
            buffer_size: 256,
        })
    );
    assert_eq!(
        validate_buffer_binding(
            256,
            BufferUsages::UNIFORM,
            512,
            None,
            uniform,
            None,
            &limits,
            0
        ),
        Err(CreateBindGroupError::BindingOffsetTooLarge {
            offset: 512,
            buffer_size: 256,
        })
    );

    assert_eq!(
        validate_buffer_binding(
            16,
            BufferUsages::STORAGE,
            0,
            Some(6),
            storage,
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

    assert_eq!(
        validate_buffer_binding(
            100000,
            BufferUsages::UNIFORM,
            0,
            Some(65537),
            uniform,
            None,
            &limits,
            3
        ),
        Err(CreateBindGroupError::BufferRangeTooLarge {
            binding: 3,
            given: 65537,
            limit: 65536,
        })
    );

    assert_eq!(
        validate_buffer_binding(
            1024,
            BufferUsages::UNIFORM,
            0,
            Some(64),
            uniform,
            Some(128),
            &limits,
            0
        ),
        Err(CreateBindGroupError::BindingSizeTooSmall {
            actual: 64,
            min: 128,
        })
    );
}

#[test]
fn limits_phase_one_operations_work() {
    let defaults = Limits::defaults();
    assert!(defaults.check_limits(&Limits::defaults()));
    assert!(Limits::downlevel_defaults().check_limits(&defaults));
    let better = Limits::downlevel_defaults().or_better_values_from(&defaults);
    assert!(better.check_limits(&defaults));
    let mut native_zeroed = Limits::defaults();
    native_zeroed.zero_native_only();
    assert_eq!(native_zeroed.max_texture_dimension_1d, 8192);
    assert_eq!(native_zeroed.max_texture_dimension_2d, 8192);
}

#[test]
fn copy_range_phase_one_accepts_valid_range() {
    let desc = TextureDescriptor {
        size: Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        },
        mip_level_count: 2,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::COPY_SRC,
        texture_binding_view_dimension: None,
    };
    let view = TexelCopyTextureInfo {
        mip_level: 1,
        origin: Origin3d::ZERO,
        aspect: TextureAspect::All,
    };
    let size = Extent3d {
        width: 4,
        height: 4,
        depth_or_array_layers: 1,
    };
    let range = validate_texture_copy_range(&view, &desc, CopySide::Src, &size);
    match range {
        Ok(range) => {
            assert_eq!(range.copy_extent.width, 4);
            assert_eq!(range.copy_extent.height, 4);
            assert_eq!(range.array_layer_count, 1);
        }
        Err(_) => assert!(false),
    }

    let bad_view = TexelCopyTextureInfo {
        mip_level: 2,
        origin: Origin3d::ZERO,
        aspect: TextureAspect::All,
    };
    assert_eq!(
        validate_texture_copy_range(&bad_view, &desc, CopySide::Src, &size),
        Err(TransferError::InvalidTextureMipLevel {
            level: 2,
            total: 2,
        })
    );
}

#[test]
fn sampler_phase_one_validation_works() {
    let ctx = SamplerValidationContext {
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
    };
    let good = SamplerDescriptor::default();
    assert_eq!(validate_sampler_descriptor(&good, &ctx), Ok(()));

    let mut bad = SamplerDescriptor::default();
    bad.lod_min_clamp = -1.0;
    assert_eq!(
        validate_sampler_descriptor(&bad, &ctx),
        Err(CreateSamplerError::InvalidLodMinClamp(-1.0))
    );

    let mut anisotropic = SamplerDescriptor::default();
    anisotropic.anisotropy_clamp = 2;
    assert_eq!(
        validate_sampler_descriptor(&anisotropic, &ctx),
        Err(CreateSamplerError::InvalidFilterModeWithAnisotropy {
            filter_type: SamplerFilterErrorType::MinFilter,
            filter_mode: crate::sampler::FilterMode::Nearest,
            anisotropic_clamp: 2,
        })
    );
}
