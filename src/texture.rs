//! Texture descriptor validation.
//!
//! This module ports the host-independent part of wgpu-core's texture creation
//! validation:
//!
//! * [`validate_texture_dimension_size`] is a port of
//!   `wgpu_core::conv::check_texture_dimension_size`;
//! * [`validate_texture_descriptor`] is a port of
//!   `Device::validate_texture_descriptor_inner`, up to and including the
//!   `texture_binding_view_dimension` check.
//!
//! The checks run in the same order as upstream, so the first reported error
//! for an invalid descriptor is the same one wgpu reports. In particular:
//!
//! 1. `usage` must be non-empty and contain no unknown bits;
//! 2. dimensions and sample count are checked against the limits;
//! 3. depth textures and transient attachments must be 2D;
//! 4. compressed and render-attachment textures must be 2D or 3D;
//! 5. compressed block-size multiples, then the sliced-3D feature for 3D
//!    compressed textures;
//! 6. mip level count (capped at `MAX_MIP_LEVELS`);
//! 7. the format's width/height multiple requirement (with the multi-planar
//!    mip shift);
//! 8. the exact transient-attachment usage, mip count, layer count and empty
//!    view formats;
//! 9. the format's required features, then those of each multi-planar plane;
//! 10. the `sample_count > 1` rules (mips, array layers, storage binding,
//!     render attachment, MSAA format flags, supported sample count);
//! 11. usages allowed by the adapter's format features;
//! 12. view formats (required features, sRGB-sibling compatibility and the
//!     `VIEW_FORMATS` downlevel flag);
//! 13. `texture_binding_view_dimension` when arbitrary binding view dimensions
//!     are unavailable.
//!
//! The label and the `view_formats` list are not part of
//! [`TextureDescriptor`]: the label is irrelevant to validation and the view
//! formats are passed separately to [`validate_texture_descriptor`], so the
//! descriptor needs no lifetime parameter.

use crate::extent::{Extent3d, TextureDimension, TextureViewDimension};
use crate::flags::{DownlevelFlags, Features, TextureFormatFeatureFlags, TextureUsages};
use crate::format::{TextureAspect, TextureFormat, TextureFormatFeatures};
use crate::limits::Limits;
use crate::units::{is_multiple_of, MAX_MIP_LEVELS};

/// Everything [`validate_texture_descriptor`] needs beyond the descriptor.
///
/// `format_features` is the feature set the adapter reports for
/// `descriptor.format` (allowed usages and property flags). Passing it in
/// keeps this module independent of adapter queries; callers that model the
/// WebGPU-guaranteed baseline can build it from the format's guaranteed
/// format features.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureValidationContext {
    pub limits: Limits,
    pub features: Features,
    pub downlevel: DownlevelFlags,
    pub format_features: TextureFormatFeatures,
}

/// A texture descriptor without a label or view formats.
///
/// The fields match `wgpu_types::TextureDescriptor` apart from `label` and
/// `view_formats`; `view_formats` is passed separately to
/// [`validate_texture_descriptor`] because this crate's descriptors are
/// lifetime-free.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureDescriptor {
    pub size: Extent3d,
    pub mip_level_count: u32,
    pub sample_count: u32,
    pub dimension: TextureDimension,
    pub format: TextureFormat,
    pub usage: TextureUsages,
    pub texture_binding_view_dimension: Option<TextureViewDimension>,
}

impl TextureDescriptor {
    /// Infer the view dimension from the descriptor.
    ///
    /// This matches upstream's `TextureDescriptor::default_view_dimension` and
    /// is used when `ARBITRARY_BINDING_VIEW_DIMENSIONS` is not available.
    pub fn default_view_dimension(&self) -> TextureViewDimension {
        match self.dimension {
            TextureDimension::D1 => TextureViewDimension::D1,
            TextureDimension::D2 => {
                if self.size.array_layer_count(self.dimension) == 1 {
                    TextureViewDimension::D2
                } else {
                    TextureViewDimension::D2Array
                }
            }
            TextureDimension::D3 => TextureViewDimension::D3,
        }
    }

    /// The logical extent of `level`, or `None` when `level` is out of range.
    ///
    /// Mirrors upstream's `Texture::mip_level_size`.
    pub fn mip_level_size(&self, level: u32) -> Option<Extent3d> {
        if level >= self.mip_level_count {
            return None;
        }
        Some(self.size.mip_level_size(level, self.dimension))
    }

    /// The theoretical memory footprint of the texture in bytes.
    ///
    /// Sums the format's theoretical footprint over every mip level. As
    /// upstream documents, actual memory usage may greatly exceed this value
    /// due to alignment and padding.
    pub fn theoretical_memory_footprint(&self) -> u64 {
        let mut total: u64 = 0;
        let mut level: u32 = 0;
        while level < self.mip_level_count {
            let size = self.size.mip_level_size(level, self.dimension);
            total = total.saturating_add(self.format.theoretical_memory_footprint(size));
            level += 1;
        }
        total
    }
}

/// The axis of a texture extent. Mirrors `wgpu_core::resource::TextureErrorDimension`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureErrorDimension {
    X,
    Y,
    Z,
}

/// An error from [`validate_texture_dimension_size`].
///
/// The variants mirror `wgpu_core::resource::TextureDimensionError`; the
/// `InvalidSampleCount` variant has the one `u32` payload of upstream (the
/// extra guaranteed/adapter sample lists in the message are not part of the
/// error value).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TextureDimensionError {
    /// A dimension is zero. Checked before the limit for that axis.
    Zero(TextureErrorDimension),
    /// A dimension exceeds the limit for its axis.
    LimitExceeded {
        dim: TextureErrorDimension,
        given: u32,
        limit: u32,
    },
    /// The sample count is zero, not a power of two, or above the dimension's
    /// sample limit.
    InvalidSampleCount(u32),
    /// Width is not a multiple of the compressed format's block width.
    NotMultipleOfBlockWidth {
        width: u32,
        block_width: u32,
        format: TextureFormat,
    },
    /// Height is not a multiple of the compressed format's block height.
    NotMultipleOfBlockHeight {
        height: u32,
        block_height: u32,
        format: TextureFormat,
    },
    /// Width is not a multiple of the format's width multiple requirement.
    WidthNotMultipleOf {
        width: u32,
        multiple: u32,
        format: TextureFormat,
    },
    /// Height is not a multiple of the format's height multiple requirement.
    HeightNotMultipleOf {
        height: u32,
        multiple: u32,
        format: TextureFormat,
    },
    /// A multisampled texture has more than one depth or array layer.
    MultisampledDepthOrArrayLayer(u32),
}

/// An error from the `texture_binding_view_dimension` check.
///
/// Mirrors `wgpu_core::resource::TextureBindingViewDimensionError`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TextureBindingViewDimensionError {
    /// The binding view dimension requires a specific layer count.
    InvalidLayerCount {
        dimension: TextureViewDimension,
        required: u32,
        actual: u32,
    },
    /// `CubeArray` requires the layer count to be a multiple of 6.
    InvalidCubeArrayLayerCount(u32),
}

/// An error from [`validate_texture_descriptor`].
///
/// The variants mirror the validation-relevant subset of
/// `wgpu_core::resource::CreateTextureError`. Payloads are adapted to this
/// crate's types: `MissingFeatures` carries the missing [`Features`] bits (the
/// upstream error carries a single missing feature), `InvalidFormatUsages`
/// omits upstream's trailing downlevel hint boolean, and `InvalidSampleCount`
/// omits the two sample-count lists from the upstream message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CreateTextureError {
    /// `usage` was empty or contained unknown bits.
    InvalidUsage(TextureUsages),
    /// A dimension or sample-count problem from
    /// [`validate_texture_dimension_size`].
    InvalidDimension(TextureDimensionError),
    /// A depth/stencil format was requested with a dimension other than 2D.
    InvalidDepthDimension(TextureDimension, TextureFormat),
    /// A compressed format was requested for a 1D or non-BC/ASTC 3D texture.
    InvalidCompressedDimension(TextureDimension, TextureFormat),
    /// The mip level count is zero or exceeds the maximum allowed.
    InvalidMipLevelCount { requested: u32, maximum: u32 },
    /// The usage requests operations the format's features do not allow.
    InvalidFormatUsages(TextureUsages, TextureFormat),
    /// A view format is not the same format or its sRGB sibling.
    InvalidViewFormat(TextureFormat, TextureFormat),
    /// A transient texture must have exactly `TRANSIENT_ATTACHMENT |
    /// RENDER_ATTACHMENT` usage.
    InvalidTransientTextureUsage(TextureUsages),
    /// A transient texture must not declare any view formats.
    InvalidTransientTextureViewFormats,
    /// The usage is not allowed for the texture's dimension.
    InvalidDimensionUsages(TextureUsages, TextureDimension),
    /// Multisampled textures cannot be used as storage bindings.
    InvalidMultisampledStorageBinding,
    /// The format has no MSAA property flags at all.
    InvalidMultisampledFormat(TextureFormat),
    /// The format does not support the requested sample count.
    InvalidSampleCount(u32, TextureFormat),
    /// A multisampled texture must have `RENDER_ATTACHMENT` usage.
    MultisampledNotRenderAttachment,
    /// A transient texture must have exactly one mip level.
    InvalidTransientTextureMipLevelCount(u32),
    /// A transient texture must have exactly one layer.
    InvalidTransientTextureLayerCount(u32),
    /// Required format features are missing.
    MissingFeatures(TextureFormat, Features),
    /// Required downlevel flags are missing.
    MissingDownlevelFlags(DownlevelFlags),
    /// `texture_binding_view_dimension` is invalid for the layer count.
    InvalidTextureBindingViewDimension(TextureBindingViewDimensionError),
}

/// Check a texture's dimension extents and sample count against `limits`.
///
/// This is an exact port of `wgpu_core::conv::check_texture_dimension_size`.
/// For each of X, Y and Z in order, a zero value is reported before an
/// over-limit value. Only after all three dimensions pass is the sample count
/// checked: it must be non-zero, at most the dimension's sample limit (1 for
/// 1D and 3D, 32 for 2D) and a power of two.
pub fn validate_texture_dimension_size(
    dimension: TextureDimension,
    size: Extent3d,
    sample_count: u32,
    limits: &Limits,
) -> Result<(), TextureDimensionError> {
    let extent_limits: [u32; 3] = match dimension {
        TextureDimension::D1 => [limits.max_texture_dimension_1d, 1, 1],
        TextureDimension::D2 => [
            limits.max_texture_dimension_2d,
            limits.max_texture_dimension_2d,
            limits.max_texture_array_layers,
        ],
        TextureDimension::D3 => [
            limits.max_texture_dimension_3d,
            limits.max_texture_dimension_3d,
            limits.max_texture_dimension_3d,
        ],
    };
    let sample_limit: u32 = match dimension {
        TextureDimension::D1 => 1,
        TextureDimension::D2 => 32,
        TextureDimension::D3 => 1,
    };

    let given_values: [u32; 3] = [size.width, size.height, size.depth_or_array_layers];
    let axes: [TextureErrorDimension; 3] = [
        TextureErrorDimension::X,
        TextureErrorDimension::Y,
        TextureErrorDimension::Z,
    ];

    let mut i: usize = 0;
    while i < 3 {
        let given = given_values[i];
        let limit = extent_limits[i];
        if given == 0 {
            return Err(TextureDimensionError::Zero(axes[i]));
        }
        if given > limit {
            return Err(TextureDimensionError::LimitExceeded {
                dim: axes[i],
                given,
                limit,
            });
        }
        i += 1;
    }

    if sample_count == 0 || sample_count > sample_limit || !is_power_of_two(sample_count) {
        return Err(TextureDimensionError::InvalidSampleCount(sample_count));
    }

    Ok(())
}

fn is_power_of_two(value: u32) -> bool {
    value != 0 && (value & (value - 1)) == 0
}

/// Validate a texture descriptor, including its separate view formats.
///
/// This mirrors `Device::validate_texture_descriptor_inner` in check order and
/// error categories; see the module documentation for the ordered list. The
/// first failing check determines the returned error.
///
/// `view_formats` is the list that would be stored in the upstream
/// `TextureDescriptor::view_formats` field. A view format equal to the
/// texture format is always accepted without consulting downlevel flags; a
/// different but sRGB-equivalent view format requires
/// [`DownlevelFlags::VIEW_FORMATS`].
pub fn validate_texture_descriptor(
    desc: &TextureDescriptor,
    view_formats: &[TextureFormat],
    ctx: &TextureValidationContext,
) -> Result<(), CreateTextureError> {
    // 1. Usage must be non-empty and contain only known bits.
    if desc.usage.is_empty() || desc.usage.contains_unknown_bits() {
        return Err(CreateTextureError::InvalidUsage(desc.usage));
    }

    // 2. Dimension extents and sample count.
    validate_texture_dimension_size(desc.dimension, desc.size, desc.sample_count, &ctx.limits)
        .map_err(CreateTextureError::InvalidDimension)?;

    // 3. Depth textures and transient attachments can only be 2D.
    if desc.dimension != TextureDimension::D2 {
        if desc.format.is_depth_stencil_format() {
            return Err(CreateTextureError::InvalidDepthDimension(
                desc.dimension,
                desc.format,
            ));
        }
        if desc.usage.contains(TextureUsages::TRANSIENT_ATTACHMENT) {
            return Err(CreateTextureError::InvalidDimensionUsages(
                TextureUsages::TRANSIENT_ATTACHMENT,
                desc.dimension,
            ));
        }
    }

    // 4. Compressed textures and render attachments can only be 2D or 3D.
    if desc.dimension != TextureDimension::D2 && desc.dimension != TextureDimension::D3 {
        if desc.format.is_compressed() {
            return Err(CreateTextureError::InvalidCompressedDimension(
                desc.dimension,
                desc.format,
            ));
        }
        if desc.usage.contains(TextureUsages::RENDER_ATTACHMENT) {
            return Err(CreateTextureError::InvalidDimensionUsages(
                TextureUsages::RENDER_ATTACHMENT,
                desc.dimension,
            ));
        }
    }

    // 5. Compressed formats require block-aligned extents, and 3D compressed
    //    textures are limited to BC/ASTC with the sliced-3D feature.
    if desc.format.is_compressed() {
        let (block_width, block_height) = desc.format.block_dimensions();

        if !is_multiple_of(desc.size.width as u64, block_width as u64) {
            return Err(CreateTextureError::InvalidDimension(
                TextureDimensionError::NotMultipleOfBlockWidth {
                    width: desc.size.width,
                    block_width,
                    format: desc.format,
                },
            ));
        }

        if !is_multiple_of(desc.size.height as u64, block_height as u64) {
            return Err(CreateTextureError::InvalidDimension(
                TextureDimensionError::NotMultipleOfBlockHeight {
                    height: desc.size.height,
                    block_height,
                    format: desc.format,
                },
            ));
        }

        if desc.dimension == TextureDimension::D3 {
            if desc.format.is_bcn() {
                let required = Features::TEXTURE_COMPRESSION_BC_SLICED_3D;
                let missing = ctx.features.missing(required);
                if !missing.is_empty() {
                    return Err(CreateTextureError::MissingFeatures(desc.format, missing));
                }
            } else if desc.format.is_astc() {
                let required = Features::TEXTURE_COMPRESSION_ASTC_SLICED_3D;
                let missing = ctx.features.missing(required);
                if !missing.is_empty() {
                    return Err(CreateTextureError::MissingFeatures(desc.format, missing));
                }
            } else {
                return Err(CreateTextureError::InvalidCompressedDimension(
                    desc.dimension,
                    desc.format,
                ));
            }
        }
    }

    // 6. Mip level count, capped at 16 by the backends.
    let mips = desc.mip_level_count;
    let max_levels_allowed = min_u32(desc.size.max_mips(desc.dimension), MAX_MIP_LEVELS);
    if mips == 0 || mips > max_levels_allowed {
        return Err(CreateTextureError::InvalidMipLevelCount {
            requested: mips,
            maximum: max_levels_allowed,
        });
    }

    // 7. Width/height multiple requirement. Multi-planar formats shift the
    //    requirement up by the mip level count (matching upstream's
    //    conservative treatment of mipmapped multi-planar textures).
    {
        let (mut width_multiple, mut height_multiple) = desc.format.size_multiple_requirement();
        if desc.format.is_multi_planar_format() {
            let shift = desc.mip_level_count.saturating_sub(1);
            // `shift` is at most 15 here: step 6 bounds mip_level_count by
            // MAX_MIP_LEVELS == 16.
            width_multiple = width_multiple << shift;
            height_multiple = height_multiple << shift;
        }

        if !is_multiple_of(desc.size.width as u64, width_multiple as u64) {
            return Err(CreateTextureError::InvalidDimension(
                TextureDimensionError::WidthNotMultipleOf {
                    width: desc.size.width,
                    multiple: width_multiple,
                    format: desc.format,
                },
            ));
        }

        if !is_multiple_of(desc.size.height as u64, height_multiple as u64) {
            return Err(CreateTextureError::InvalidDimension(
                TextureDimensionError::HeightNotMultipleOf {
                    height: desc.size.height,
                    multiple: height_multiple,
                    format: desc.format,
                },
            ));
        }
    }

    // 8. Transient attachments: exact usage, one mip, one layer, no view
    //    formats.
    if desc.usage.contains(TextureUsages::TRANSIENT_ATTACHMENT) {
        let required_usage =
            TextureUsages::TRANSIENT_ATTACHMENT.union(TextureUsages::RENDER_ATTACHMENT);
        if desc.usage != required_usage {
            return Err(CreateTextureError::InvalidTransientTextureUsage(desc.usage));
        }

        if desc.mip_level_count != 1 {
            return Err(CreateTextureError::InvalidTransientTextureMipLevelCount(
                desc.mip_level_count,
            ));
        }

        if desc.size.depth_or_array_layers != 1 {
            return Err(CreateTextureError::InvalidTransientTextureLayerCount(
                desc.size.depth_or_array_layers,
            ));
        }

        if !view_formats.is_empty() {
            return Err(CreateTextureError::InvalidTransientTextureViewFormats);
        }
    }

    // 9. Required features of the format, then each plane's aspect-specific
    //    format for multi-planar formats.
    let missing_format_features = ctx.features.missing(desc.format.required_features());
    if !missing_format_features.is_empty() {
        return Err(CreateTextureError::MissingFeatures(
            desc.format,
            missing_format_features,
        ));
    }

    if let Some(planes) = desc.format.planes() {
        let mut plane: u32 = 0;
        while plane < planes {
            let aspect = match plane {
                0 => TextureAspect::Plane0,
                1 => TextureAspect::Plane1,
                _ => TextureAspect::Plane2,
            };
            if let Some(aspect_format) = desc.format.aspect_specific_format(aspect) {
                let missing = ctx.features.missing(aspect_format.required_features());
                if !missing.is_empty() {
                    return Err(CreateTextureError::MissingFeatures(desc.format, missing));
                }
            }
            plane += 1;
        }
    }

    // 10. `sample_count > 1` rules, in upstream order.
    if desc.sample_count > 1 {
        if desc.mip_level_count != 1 {
            return Err(CreateTextureError::InvalidMipLevelCount {
                requested: desc.mip_level_count,
                maximum: 1,
            });
        }

        if desc.size.depth_or_array_layers != 1
            && !ctx.features.contains(Features::MULTISAMPLE_ARRAY)
        {
            return Err(CreateTextureError::InvalidDimension(
                TextureDimensionError::MultisampledDepthOrArrayLayer(
                    desc.size.depth_or_array_layers,
                ),
            ));
        }

        if desc.usage.contains(TextureUsages::STORAGE_BINDING) {
            return Err(CreateTextureError::InvalidMultisampledStorageBinding);
        }

        if !desc.usage.contains(TextureUsages::RENDER_ATTACHMENT) {
            return Err(CreateTextureError::MultisampledNotRenderAttachment);
        }

        let msaa_flags = TextureFormatFeatureFlags::MULTISAMPLE_X2
            .union(TextureFormatFeatureFlags::MULTISAMPLE_X4)
            .union(TextureFormatFeatureFlags::MULTISAMPLE_X8)
            .union(TextureFormatFeatureFlags::MULTISAMPLE_X16);
        if !ctx.format_features.flags.intersects(msaa_flags) {
            return Err(CreateTextureError::InvalidMultisampledFormat(desc.format));
        }

        if !ctx
            .format_features
            .flags
            .sample_count_supported(desc.sample_count)
        {
            return Err(CreateTextureError::InvalidSampleCount(
                desc.sample_count,
                desc.format,
            ));
        }
    }

    // 11. Usages allowed by the adapter's format features.
    let missing_allowed_usages = desc
        .usage
        .difference(ctx.format_features.allowed_usages);
    if !missing_allowed_usages.is_empty() {
        return Err(CreateTextureError::InvalidFormatUsages(
            missing_allowed_usages,
            desc.format,
        ));
    }

    // 12. View formats: required features, sRGB-sibling compatibility, and
    //     the VIEW_FORMATS downlevel flag for any non-self view format.
    let mut needs_view_formats_downlevel = false;
    let mut i: usize = 0;
    while i < view_formats.len() {
        let format = view_formats[i];
        let missing = ctx.features.missing(format.required_features());
        if !missing.is_empty() {
            return Err(CreateTextureError::MissingFeatures(format, missing));
        }
        if desc.format != format {
            if desc.format.remove_srgb_suffix() != format.remove_srgb_suffix() {
                return Err(CreateTextureError::InvalidViewFormat(format, desc.format));
            }
            needs_view_formats_downlevel = true;
        }
        i += 1;
    }
    if needs_view_formats_downlevel && !ctx.downlevel.contains(DownlevelFlags::VIEW_FORMATS) {
        return Err(CreateTextureError::MissingDownlevelFlags(
            DownlevelFlags::VIEW_FORMATS,
        ));
    }

    // 13. `texture_binding_view_dimension` restrictions when arbitrary binding
    //     view dimensions are unavailable.
    if !ctx
        .downlevel
        .contains(DownlevelFlags::ARBITRARY_BINDING_VIEW_DIMENSIONS)
    {
        if let Some(texture_binding_view_dimension) = desc.texture_binding_view_dimension {
            match texture_binding_view_dimension {
                TextureViewDimension::D2 => {
                    if desc.size.depth_or_array_layers != 1 {
                        return Err(CreateTextureError::InvalidTextureBindingViewDimension(
                            TextureBindingViewDimensionError::InvalidLayerCount {
                                dimension: texture_binding_view_dimension,
                                required: 1,
                                actual: desc.size.depth_or_array_layers,
                            },
                        ));
                    }
                }
                TextureViewDimension::Cube => {
                    if desc.size.depth_or_array_layers != 6 {
                        return Err(CreateTextureError::InvalidTextureBindingViewDimension(
                            TextureBindingViewDimensionError::InvalidLayerCount {
                                dimension: texture_binding_view_dimension,
                                required: 6,
                                actual: desc.size.depth_or_array_layers,
                            },
                        ));
                    }
                }
                TextureViewDimension::CubeArray => {
                    if !ctx
                        .downlevel
                        .contains(DownlevelFlags::CUBE_ARRAY_TEXTURES)
                    {
                        return Err(CreateTextureError::MissingDownlevelFlags(
                            DownlevelFlags::CUBE_ARRAY_TEXTURES,
                        ));
                    }
                    if !is_multiple_of(desc.size.depth_or_array_layers as u64, 6) {
                        return Err(CreateTextureError::InvalidTextureBindingViewDimension(
                            TextureBindingViewDimensionError::InvalidCubeArrayLayerCount(
                                desc.size.depth_or_array_layers,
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

fn min_u32(a: u32, b: u32) -> u32 {
    if a < b {
        a
    } else {
        b
    }
}
