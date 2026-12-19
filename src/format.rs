//! Texture format metadata, ported from `wgpu-types`.
//!
//! The enum shapes and metadata helpers mirror `wgpu-types` 31.0.1 so that
//! validation code can query texel-block geometry, aspects, sRGB pairs,
//! required features and theoretical footprint without any GPU dependency.
//! The guaranteed format feature table is intentionally out of scope: callers
//! supply [`TextureFormatFeatures`] from adapter capability resolution.
//!
//! Everything here is plain Rust (no bitflags or proc macros); the same file
//! is compiled by Cargo and read by Rattle's Rust dialect.

use crate::extent::Extent3d;
use crate::flags::{Features, TextureFormatFeatureFlags, TextureUsages};
use crate::units::div_ceil_u64;

/// ASTC block dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AstcBlock {
    /// 4x4 texel block.
    B4x4,
    /// 5x4 texel block.
    B5x4,
    /// 5x5 texel block.
    B5x5,
    /// 6x5 texel block.
    B6x5,
    /// 6x6 texel block.
    B6x6,
    /// 8x5 texel block.
    B8x5,
    /// 8x6 texel block.
    B8x6,
    /// 8x8 texel block.
    B8x8,
    /// 10x5 texel block.
    B10x5,
    /// 10x6 texel block.
    B10x6,
    /// 10x8 texel block.
    B10x8,
    /// 10x10 texel block.
    B10x10,
    /// 12x10 texel block.
    B12x10,
    /// 12x12 texel block.
    B12x12,
}

/// ASTC RGBA channel encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AstcChannel {
    /// 8-bit integer RGBA, UNORM.
    Unorm,
    /// 8-bit integer RGBA, sRGB.
    UnormSrgb,
    /// Floating-point RGBA, linear HDR.
    Hdr,
}

/// Selects a subset of the data a texture holds.
///
/// Corresponds to WebGPU `GPUTextureAspect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureAspect {
    /// All applicable aspects of the format.
    All,
    /// The stencil aspect only.
    StencilOnly,
    /// The depth aspect only.
    DepthOnly,
    /// Plane 0 of a multi-planar format.
    Plane0,
    /// Plane 1 of a multi-planar format.
    Plane1,
    /// Plane 2 of a multi-planar format.
    Plane2,
}

impl Default for TextureAspect {
    fn default() -> Self {
        Self::All
    }
}

impl TextureAspect {
    /// Returns the aspect for a given plane index (0, 1 or 2).
    pub fn from_plane(plane: u32) -> Option<Self> {
        match plane {
            0 => Some(Self::Plane0),
            1 => Some(Self::Plane1),
            2 => Some(Self::Plane2),
            _ => None,
        }
    }

    /// Returns the plane index for a plane aspect.
    pub fn to_plane(&self) -> Option<u32> {
        match self {
            Self::Plane0 => Some(0),
            Self::Plane1 => Some(1),
            Self::Plane2 => Some(2),
            _ => None,
        }
    }
}

/// Bitset of the channels a texture format contains.
///
/// Hand-written equivalent of upstream's `bitflags!` newtype: the bit values
/// and helper operations match, and the newtype keeps the same `u16` layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureChannel(pub u16);

impl TextureChannel {
    /// The format has a red channel.
    pub const RED: Self = Self(1 << 0);
    /// The format has a green channel.
    pub const GREEN: Self = Self(1 << 1);
    /// The format has a blue channel.
    pub const BLUE: Self = Self(1 << 2);
    /// The format has an alpha channel.
    pub const ALPHA: Self = Self(1 << 3);
    /// The format has a stencil channel.
    pub const STENCIL: Self = Self(1 << 4);
    /// The format has a depth channel.
    pub const DEPTH: Self = Self(1 << 5);
    /// The format has a luminance channel.
    pub const LUMINANCE: Self = Self(1 << 6);
    /// The format has a blue-difference chrominance channel.
    pub const CHROMINANCE_BLUE: Self = Self(1 << 7);
    /// The format has a red-difference chrominance channel.
    pub const CHROMINANCE_RED: Self = Self(1 << 8);

    /// Red and green channels.
    pub const RG: Self = Self(Self::RED.0 | Self::GREEN.0);
    /// Red, green and blue channels.
    pub const RGB: Self = Self(Self::RG.0 | Self::BLUE.0);
    /// Red, green, blue and alpha channels.
    pub const RGBA: Self = Self(Self::RGB.0 | Self::ALPHA.0);
    /// Depth and stencil channels.
    pub const DEPTH_STENCIL: Self = Self(Self::DEPTH.0 | Self::STENCIL.0);
    /// Luminance plus blue-difference and red-difference chrominance channels.
    pub const LUMINANCE_CHROMINANCE: Self =
        Self(Self::LUMINANCE.0 | Self::CHROMINANCE_BLUE.0 | Self::CHROMINANCE_RED.0);

    /// All known channel bits.
    pub const KNOWN: Self = Self(
        Self::RED.0
            | Self::GREEN.0
            | Self::BLUE.0
            | Self::ALPHA.0
            | Self::STENCIL.0
            | Self::DEPTH.0
            | Self::LUMINANCE.0
            | Self::CHROMINANCE_BLUE.0
            | Self::CHROMINANCE_RED.0,
    );

    /// The empty channel set.
    pub fn empty() -> Self {
        Self(0)
    }

    /// All known channel bits.
    pub fn all() -> Self {
        Self::KNOWN
    }

    /// The raw bit representation.
    pub fn bits(self) -> u16 {
        self.0
    }

    /// Builds a channel set from raw bits, rejecting unknown bits.
    pub fn from_bits(bits: u16) -> Option<Self> {
        if (bits & !Self::KNOWN.0) == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    /// Builds a channel set from raw bits, dropping unknown bits.
    pub fn from_bits_truncate(bits: u16) -> Self {
        Self(bits & Self::KNOWN.0)
    }

    /// Returns `true` when no channel bit is set.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` when all bits of `other` are set in `self`.
    pub fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` when `self` and `other` share at least one bit.
    pub fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// The union of two channel sets.
    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// The intersection of two channel sets.
    pub fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// The bits in `self` that are not in `other`.
    pub fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

/// Format in which a texture's texels are stored in GPU memory.
///
/// Corresponds to WebGPU `GPUTextureFormat`. Every upstream variant is
/// present, including `Astc { block, channel }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureFormat {
    // Normal 8-bit formats.
    R8Unorm,
    R8Snorm,
    R8Uint,
    R8Sint,

    // Normal 16-bit formats.
    R16Uint,
    R16Sint,
    R16Unorm,
    R16Snorm,
    R16Float,
    Rg8Unorm,
    Rg8Snorm,
    Rg8Uint,
    Rg8Sint,

    // Normal 32-bit formats.
    R32Uint,
    R32Sint,
    R32Float,
    Rg16Uint,
    Rg16Sint,
    Rg16Unorm,
    Rg16Snorm,
    Rg16Float,
    Rgba8Unorm,
    Rgba8UnormSrgb,
    Rgba8Snorm,
    Rgba8Uint,
    Rgba8Sint,
    Bgra8Unorm,
    Bgra8UnormSrgb,

    // Packed 32-bit formats.
    Rgb9e5Ufloat,
    Rgb10a2Uint,
    Rgb10a2Unorm,
    Rg11b10Ufloat,

    // Normal 64-bit formats.
    R64Uint,
    Rg32Uint,
    Rg32Sint,
    Rg32Float,
    Rgba16Uint,
    Rgba16Sint,
    Rgba16Unorm,
    Rgba16Snorm,
    Rgba16Float,

    // Normal 128-bit formats.
    Rgba32Uint,
    Rgba32Sint,
    Rgba32Float,

    // Depth and stencil formats.
    Stencil8,
    Depth16Unorm,
    Depth24Plus,
    Depth24PlusStencil8,
    Depth32Float,
    Depth32FloatStencil8,
    NV12,
    P010,

    // BC compressed formats (`TEXTURE_COMPRESSION_BC`).
    Bc1RgbaUnorm,
    Bc1RgbaUnormSrgb,
    Bc2RgbaUnorm,
    Bc2RgbaUnormSrgb,
    Bc3RgbaUnorm,
    Bc3RgbaUnormSrgb,
    Bc4RUnorm,
    Bc4RSnorm,
    Bc5RgUnorm,
    Bc5RgSnorm,
    Bc6hRgbUfloat,
    Bc6hRgbFloat,
    Bc7RgbaUnorm,
    Bc7RgbaUnormSrgb,

    // ETC2/EAC compressed formats (`TEXTURE_COMPRESSION_ETC2`).
    Etc2Rgb8Unorm,
    Etc2Rgb8UnormSrgb,
    Etc2Rgb8A1Unorm,
    Etc2Rgb8A1UnormSrgb,
    Etc2Rgba8Unorm,
    Etc2Rgba8UnormSrgb,
    EacR11Unorm,
    EacR11Snorm,
    EacRg11Unorm,
    EacRg11Snorm,

    // ASTC compressed formats.
    Astc { block: AstcBlock, channel: AstcChannel },
}

impl TextureFormat {
    /// Returns the view format for a given aspect of this format.
    ///
    /// Combined depth/stencil formats may be viewed whole (`All`) or as their
    /// depth or stencil component. Multi-planar formats must name a plane.
    pub fn aspect_specific_format(&self, aspect: TextureAspect) -> Option<Self> {
        match (*self, aspect) {
            (Self::Stencil8, TextureAspect::StencilOnly) => Some(*self),
            (
                Self::Depth16Unorm | Self::Depth24Plus | Self::Depth32Float,
                TextureAspect::DepthOnly,
            ) => Some(*self),
            (
                Self::Depth24PlusStencil8 | Self::Depth32FloatStencil8,
                TextureAspect::StencilOnly,
            ) => Some(Self::Stencil8),
            (Self::Depth24PlusStencil8, TextureAspect::DepthOnly) => Some(Self::Depth24Plus),
            (Self::Depth32FloatStencil8, TextureAspect::DepthOnly) => Some(Self::Depth32Float),
            (Self::NV12, TextureAspect::Plane0) => Some(Self::R8Unorm),
            (Self::NV12, TextureAspect::Plane1) => Some(Self::Rg8Unorm),
            (Self::P010, TextureAspect::Plane0) => Some(Self::R16Unorm),
            (Self::P010, TextureAspect::Plane1) => Some(Self::Rg16Unorm),
            // A whole view is only valid when the format is not multi-planar.
            (format, TextureAspect::All) if !format.is_multi_planar_format() => Some(format),
            _ => None,
        }
    }

    /// Returns `true` if `self` is a depth or stencil component of the given
    /// combined depth-stencil format.
    pub fn is_depth_stencil_component(&self, combined_format: Self) -> bool {
        match (combined_format, *self) {
            (Self::Depth24PlusStencil8, Self::Depth24Plus | Self::Stencil8)
            | (Self::Depth32FloatStencil8, Self::Depth32Float | Self::Stencil8) => true,
            _ => false,
        }
    }

    /// Returns `true` if the format has a depth and/or stencil aspect.
    pub fn is_depth_stencil_format(&self) -> bool {
        self.channels().intersects(TextureChannel::DEPTH_STENCIL)
    }

    /// Returns `true` if the format has both a depth and a stencil aspect.
    pub fn is_combined_depth_stencil_format(&self) -> bool {
        self.channels().contains(TextureChannel::DEPTH_STENCIL)
    }

    /// Returns `true` if the format is multi-planar.
    pub fn is_multi_planar_format(&self) -> bool {
        self.planes().is_some()
    }

    /// Returns the number of planes for a multi-planar format.
    pub fn planes(&self) -> Option<u32> {
        match *self {
            Self::NV12 => Some(2),
            Self::P010 => Some(2),
            _ => None,
        }
    }

    /// Returns the `(horizontal, vertical)` subsampling factors for a plane.
    ///
    /// Single-plane formats always return `(1, 1)` regardless of `plane`.
    ///
    /// Upstream panics when `self` is multi-planar and `plane` is missing or
    /// out of range. This port is total instead: those cases return `(1, 1)`,
    /// and callers that need to reject invalid planes should validate the
    /// plane separately.
    pub fn subsampling_factors(&self, plane: Option<u32>) -> (u32, u32) {
        match *self {
            Self::NV12 | Self::P010 => match plane {
                Some(0) => (1, 1),
                Some(1) => (2, 2),
                // Upstream panics here. Keep the port free of panics and
                // return the neutral factor.
                _ => (1, 1),
            },
            _ => (1, 1),
        }
    }

    /// Returns the channel bitset of this format.
    pub fn channels(&self) -> TextureChannel {
        match self {
            Self::R8Unorm
            | Self::R8Snorm
            | Self::R8Uint
            | Self::R8Sint
            | Self::R16Uint
            | Self::R16Sint
            | Self::R16Unorm
            | Self::R16Snorm
            | Self::R32Uint
            | Self::R32Sint
            | Self::R32Float
            | Self::R16Float
            | Self::R64Uint
            | Self::Bc4RUnorm
            | Self::Bc4RSnorm
            | Self::EacR11Unorm
            | Self::EacR11Snorm => TextureChannel::RED,

            Self::Rg8Unorm
            | Self::Rg8Snorm
            | Self::Rg8Uint
            | Self::Rg8Sint
            | Self::Rg16Uint
            | Self::Rg16Sint
            | Self::Rg16Unorm
            | Self::Rg16Snorm
            | Self::Rg16Float
            | Self::Rg32Uint
            | Self::Rg32Sint
            | Self::Rg32Float
            | Self::Bc5RgUnorm
            | Self::Bc5RgSnorm
            | Self::EacRg11Unorm
            | Self::EacRg11Snorm => TextureChannel::RG,

            Self::Rgb9e5Ufloat
            | Self::Rg11b10Ufloat
            | Self::Bc6hRgbUfloat
            | Self::Bc6hRgbFloat
            | Self::Etc2Rgb8Unorm
            | Self::Etc2Rgb8UnormSrgb => TextureChannel::RGB,

            Self::Rgba8Unorm
            | Self::Rgba8UnormSrgb
            | Self::Rgba8Snorm
            | Self::Rgba8Uint
            | Self::Rgba8Sint
            | Self::Bgra8Unorm
            | Self::Bgra8UnormSrgb
            | Self::Rgb10a2Uint
            | Self::Rgb10a2Unorm
            | Self::Rgba16Uint
            | Self::Rgba16Sint
            | Self::Rgba16Unorm
            | Self::Rgba16Snorm
            | Self::Rgba16Float
            | Self::Rgba32Uint
            | Self::Rgba32Sint
            | Self::Rgba32Float
            | Self::Bc1RgbaUnorm
            | Self::Bc1RgbaUnormSrgb
            | Self::Bc2RgbaUnorm
            | Self::Bc2RgbaUnormSrgb
            | Self::Bc3RgbaUnorm
            | Self::Bc3RgbaUnormSrgb
            | Self::Bc7RgbaUnorm
            | Self::Bc7RgbaUnormSrgb
            | Self::Etc2Rgb8A1Unorm
            | Self::Etc2Rgb8A1UnormSrgb
            | Self::Etc2Rgba8Unorm
            | Self::Etc2Rgba8UnormSrgb
            | Self::Astc { .. } => TextureChannel::RGBA,

            Self::Stencil8 => TextureChannel::STENCIL,
            Self::Depth16Unorm | Self::Depth24Plus | Self::Depth32Float => TextureChannel::DEPTH,

            Self::Depth24PlusStencil8 | Self::Depth32FloatStencil8 => {
                TextureChannel::DEPTH_STENCIL
            }

            Self::NV12 | Self::P010 => TextureChannel::LUMINANCE_CHROMINANCE,
        }
    }

    /// Returns `true` if the format has a color aspect.
    pub fn has_color_aspect(&self) -> bool {
        self.channels().intersects(TextureChannel::RGBA)
    }

    /// Returns `true` if the format has a depth aspect.
    pub fn has_depth_aspect(&self) -> bool {
        self.channels().intersects(TextureChannel::DEPTH)
    }

    /// Returns `true` if the format has a stencil aspect.
    pub fn has_stencil_aspect(&self) -> bool {
        self.channels().intersects(TextureChannel::STENCIL)
    }

    /// Returns the `(width, height)` multiple a texture extent must satisfy.
    pub fn size_multiple_requirement(&self) -> (u32, u32) {
        match *self {
            Self::NV12 => (2, 2),
            Self::P010 => (2, 2),
            _ => self.block_dimensions(),
        }
    }

    /// Returns the `(width, height)` of one texel block.
    ///
    /// Uncompressed formats have a block dimension of `(1, 1)`.
    pub fn block_dimensions(&self) -> (u32, u32) {
        match *self {
            Self::R8Unorm
            | Self::R8Snorm
            | Self::R8Uint
            | Self::R8Sint
            | Self::R16Uint
            | Self::R16Sint
            | Self::R16Unorm
            | Self::R16Snorm
            | Self::R16Float
            | Self::Rg8Unorm
            | Self::Rg8Snorm
            | Self::Rg8Uint
            | Self::Rg8Sint
            | Self::R32Uint
            | Self::R32Sint
            | Self::R32Float
            | Self::Rg16Uint
            | Self::Rg16Sint
            | Self::Rg16Unorm
            | Self::Rg16Snorm
            | Self::Rg16Float
            | Self::Rgba8Unorm
            | Self::Rgba8UnormSrgb
            | Self::Rgba8Snorm
            | Self::Rgba8Uint
            | Self::Rgba8Sint
            | Self::Bgra8Unorm
            | Self::Bgra8UnormSrgb
            | Self::Rgb9e5Ufloat
            | Self::Rgb10a2Uint
            | Self::Rgb10a2Unorm
            | Self::Rg11b10Ufloat
            | Self::R64Uint
            | Self::Rg32Uint
            | Self::Rg32Sint
            | Self::Rg32Float
            | Self::Rgba16Uint
            | Self::Rgba16Sint
            | Self::Rgba16Unorm
            | Self::Rgba16Snorm
            | Self::Rgba16Float
            | Self::Rgba32Uint
            | Self::Rgba32Sint
            | Self::Rgba32Float
            | Self::Stencil8
            | Self::Depth16Unorm
            | Self::Depth24Plus
            | Self::Depth24PlusStencil8
            | Self::Depth32Float
            | Self::Depth32FloatStencil8
            | Self::NV12
            | Self::P010 => (1, 1),

            Self::Bc1RgbaUnorm
            | Self::Bc1RgbaUnormSrgb
            | Self::Bc2RgbaUnorm
            | Self::Bc2RgbaUnormSrgb
            | Self::Bc3RgbaUnorm
            | Self::Bc3RgbaUnormSrgb
            | Self::Bc4RUnorm
            | Self::Bc4RSnorm
            | Self::Bc5RgUnorm
            | Self::Bc5RgSnorm
            | Self::Bc6hRgbUfloat
            | Self::Bc6hRgbFloat
            | Self::Bc7RgbaUnorm
            | Self::Bc7RgbaUnormSrgb
            | Self::Etc2Rgb8Unorm
            | Self::Etc2Rgb8UnormSrgb
            | Self::Etc2Rgb8A1Unorm
            | Self::Etc2Rgb8A1UnormSrgb
            | Self::Etc2Rgba8Unorm
            | Self::Etc2Rgba8UnormSrgb
            | Self::EacR11Unorm
            | Self::EacR11Snorm
            | Self::EacRg11Unorm
            | Self::EacRg11Snorm => (4, 4),

            Self::Astc { block, .. } => match block {
                AstcBlock::B4x4 => (4, 4),
                AstcBlock::B5x4 => (5, 4),
                AstcBlock::B5x5 => (5, 5),
                AstcBlock::B6x5 => (6, 5),
                AstcBlock::B6x6 => (6, 6),
                AstcBlock::B8x5 => (8, 5),
                AstcBlock::B8x6 => (8, 6),
                AstcBlock::B8x8 => (8, 8),
                AstcBlock::B10x5 => (10, 5),
                AstcBlock::B10x6 => (10, 6),
                AstcBlock::B10x8 => (10, 8),
                AstcBlock::B10x10 => (10, 10),
                AstcBlock::B12x10 => (12, 10),
                AstcBlock::B12x12 => (12, 12),
            },
        }
    }

    /// Returns `true` for compressed formats.
    pub fn is_compressed(&self) -> bool {
        self.block_dimensions() != (1, 1)
    }

    /// Returns `true` for BCn compressed formats.
    ///
    /// Matches upstream's definition: the format's required features are
    /// exactly `TEXTURE_COMPRESSION_BC`.
    pub fn is_bcn(&self) -> bool {
        self.required_features() == Features::TEXTURE_COMPRESSION_BC
    }

    /// Returns `true` for ASTC compressed formats.
    ///
    /// Matches upstream's definition: the format's required features are
    /// exactly `TEXTURE_COMPRESSION_ASTC` or `TEXTURE_COMPRESSION_ASTC_HDR`.
    pub fn is_astc(&self) -> bool {
        let features = self.required_features();
        features == Features::TEXTURE_COMPRESSION_ASTC
            || features == Features::TEXTURE_COMPRESSION_ASTC_HDR
    }

    /// Returns the features required to use this texture format.
    pub fn required_features(&self) -> Features {
        match *self {
            Self::R8Unorm
            | Self::R8Snorm
            | Self::R8Uint
            | Self::R8Sint
            | Self::R16Uint
            | Self::R16Sint
            | Self::R16Float
            | Self::Rg8Unorm
            | Self::Rg8Snorm
            | Self::Rg8Uint
            | Self::Rg8Sint
            | Self::R32Uint
            | Self::R32Sint
            | Self::R32Float
            | Self::Rg16Uint
            | Self::Rg16Sint
            | Self::Rg16Float
            | Self::Rgba8Unorm
            | Self::Rgba8UnormSrgb
            | Self::Rgba8Snorm
            | Self::Rgba8Uint
            | Self::Rgba8Sint
            | Self::Bgra8Unorm
            | Self::Bgra8UnormSrgb
            | Self::Rgb9e5Ufloat
            | Self::Rgb10a2Uint
            | Self::Rgb10a2Unorm
            | Self::Rg11b10Ufloat
            | Self::Rg32Uint
            | Self::Rg32Sint
            | Self::Rg32Float
            | Self::Rgba16Uint
            | Self::Rgba16Sint
            | Self::Rgba16Float
            | Self::Rgba32Uint
            | Self::Rgba32Sint
            | Self::Rgba32Float
            | Self::Stencil8
            | Self::Depth16Unorm
            | Self::Depth24Plus
            | Self::Depth24PlusStencil8
            | Self::Depth32Float => Features::empty(),

            Self::R64Uint => Features::TEXTURE_INT64_ATOMIC,

            Self::Depth32FloatStencil8 => Features::DEPTH32FLOAT_STENCIL8,

            Self::NV12 => Features::TEXTURE_FORMAT_NV12,
            Self::P010 => Features::TEXTURE_FORMAT_P010,

            Self::R16Unorm
            | Self::R16Snorm
            | Self::Rg16Unorm
            | Self::Rg16Snorm
            | Self::Rgba16Unorm
            | Self::Rgba16Snorm => Features::TEXTURE_FORMAT_16BIT_NORM,

            Self::Bc1RgbaUnorm
            | Self::Bc1RgbaUnormSrgb
            | Self::Bc2RgbaUnorm
            | Self::Bc2RgbaUnormSrgb
            | Self::Bc3RgbaUnorm
            | Self::Bc3RgbaUnormSrgb
            | Self::Bc4RUnorm
            | Self::Bc4RSnorm
            | Self::Bc5RgUnorm
            | Self::Bc5RgSnorm
            | Self::Bc6hRgbUfloat
            | Self::Bc6hRgbFloat
            | Self::Bc7RgbaUnorm
            | Self::Bc7RgbaUnormSrgb => Features::TEXTURE_COMPRESSION_BC,

            Self::Etc2Rgb8Unorm
            | Self::Etc2Rgb8UnormSrgb
            | Self::Etc2Rgb8A1Unorm
            | Self::Etc2Rgb8A1UnormSrgb
            | Self::Etc2Rgba8Unorm
            | Self::Etc2Rgba8UnormSrgb
            | Self::EacR11Unorm
            | Self::EacR11Snorm
            | Self::EacRg11Unorm
            | Self::EacRg11Snorm => Features::TEXTURE_COMPRESSION_ETC2,

            Self::Astc { channel, .. } => match channel {
                AstcChannel::Hdr => Features::TEXTURE_COMPRESSION_ASTC_HDR,
                AstcChannel::Unorm | AstcChannel::UnormSrgb => Features::TEXTURE_COMPRESSION_ASTC,
            },
        }
    }

    /// Bytes one texel block occupies during an image copy, if applicable.
    ///
    /// Returns `None` when `self` is a combined depth-stencil or multi-planar
    /// format and `aspect` is missing, for `Depth24Plus`, and for the depth
    /// aspect of `Depth24PlusStencil8`.
    pub fn block_copy_size(&self, aspect: Option<TextureAspect>) -> Option<u32> {
        match *self {
            Self::R8Unorm | Self::R8Snorm | Self::R8Uint | Self::R8Sint => Some(1),

            Self::Rg8Unorm | Self::Rg8Snorm | Self::Rg8Uint | Self::Rg8Sint => Some(2),
            Self::R16Unorm | Self::R16Snorm | Self::R16Uint | Self::R16Sint | Self::R16Float => {
                Some(2)
            }

            Self::Rgba8Unorm
            | Self::Rgba8UnormSrgb
            | Self::Rgba8Snorm
            | Self::Rgba8Uint
            | Self::Rgba8Sint
            | Self::Bgra8Unorm
            | Self::Bgra8UnormSrgb => Some(4),
            Self::Rg16Unorm
            | Self::Rg16Snorm
            | Self::Rg16Uint
            | Self::Rg16Sint
            | Self::Rg16Float => Some(4),
            Self::R32Uint | Self::R32Sint | Self::R32Float => Some(4),
            Self::Rgb9e5Ufloat | Self::Rgb10a2Uint | Self::Rgb10a2Unorm | Self::Rg11b10Ufloat => {
                Some(4)
            }

            Self::Rgba16Unorm
            | Self::Rgba16Snorm
            | Self::Rgba16Uint
            | Self::Rgba16Sint
            | Self::Rgba16Float => Some(8),
            Self::R64Uint | Self::Rg32Uint | Self::Rg32Sint | Self::Rg32Float => Some(8),

            Self::Rgba32Uint | Self::Rgba32Sint | Self::Rgba32Float => Some(16),

            Self::Stencil8 => Some(1),
            Self::Depth16Unorm => Some(2),
            Self::Depth32Float => Some(4),
            Self::Depth24Plus => None,
            Self::Depth24PlusStencil8 => match aspect {
                Some(TextureAspect::DepthOnly) => None,
                Some(TextureAspect::StencilOnly) => Some(1),
                _ => None,
            },
            Self::Depth32FloatStencil8 => match aspect {
                Some(TextureAspect::DepthOnly) => Some(4),
                Some(TextureAspect::StencilOnly) => Some(1),
                _ => None,
            },

            Self::NV12 => match aspect {
                Some(TextureAspect::Plane0) => Some(1),
                Some(TextureAspect::Plane1) => Some(2),
                _ => None,
            },

            Self::P010 => match aspect {
                Some(TextureAspect::Plane0) => Some(2),
                Some(TextureAspect::Plane1) => Some(4),
                _ => None,
            },

            Self::Bc1RgbaUnorm | Self::Bc1RgbaUnormSrgb | Self::Bc4RUnorm | Self::Bc4RSnorm => {
                Some(8)
            }
            Self::Bc2RgbaUnorm
            | Self::Bc2RgbaUnormSrgb
            | Self::Bc3RgbaUnorm
            | Self::Bc3RgbaUnormSrgb
            | Self::Bc5RgUnorm
            | Self::Bc5RgSnorm
            | Self::Bc6hRgbUfloat
            | Self::Bc6hRgbFloat
            | Self::Bc7RgbaUnorm
            | Self::Bc7RgbaUnormSrgb => Some(16),

            Self::Etc2Rgb8Unorm
            | Self::Etc2Rgb8UnormSrgb
            | Self::Etc2Rgb8A1Unorm
            | Self::Etc2Rgb8A1UnormSrgb
            | Self::EacR11Unorm
            | Self::EacR11Snorm => Some(8),
            Self::Etc2Rgba8Unorm
            | Self::Etc2Rgba8UnormSrgb
            | Self::EacRg11Unorm
            | Self::EacRg11Snorm => Some(16),

            Self::Astc { .. } => Some(16),
        }
    }

    /// Converts an `*UnormSrgb` format to the corresponding `*Unorm` format.
    ///
    /// All other formats are returned unchanged.
    pub fn remove_srgb_suffix(&self) -> TextureFormat {
        match *self {
            Self::Rgba8UnormSrgb => Self::Rgba8Unorm,
            Self::Bgra8UnormSrgb => Self::Bgra8Unorm,
            Self::Bc1RgbaUnormSrgb => Self::Bc1RgbaUnorm,
            Self::Bc2RgbaUnormSrgb => Self::Bc2RgbaUnorm,
            Self::Bc3RgbaUnormSrgb => Self::Bc3RgbaUnorm,
            Self::Bc7RgbaUnormSrgb => Self::Bc7RgbaUnorm,
            Self::Etc2Rgb8UnormSrgb => Self::Etc2Rgb8Unorm,
            Self::Etc2Rgb8A1UnormSrgb => Self::Etc2Rgb8A1Unorm,
            Self::Etc2Rgba8UnormSrgb => Self::Etc2Rgba8Unorm,
            Self::Astc {
                block,
                channel: AstcChannel::UnormSrgb,
            } => Self::Astc {
                block,
                channel: AstcChannel::Unorm,
            },
            _ => *self,
        }
    }

    /// Converts an `*Unorm` format to the corresponding `*UnormSrgb` format.
    ///
    /// All other formats are returned unchanged.
    pub fn add_srgb_suffix(&self) -> TextureFormat {
        match *self {
            Self::Rgba8Unorm => Self::Rgba8UnormSrgb,
            Self::Bgra8Unorm => Self::Bgra8UnormSrgb,
            Self::Bc1RgbaUnorm => Self::Bc1RgbaUnormSrgb,
            Self::Bc2RgbaUnorm => Self::Bc2RgbaUnormSrgb,
            Self::Bc3RgbaUnorm => Self::Bc3RgbaUnormSrgb,
            Self::Bc7RgbaUnorm => Self::Bc7RgbaUnormSrgb,
            Self::Etc2Rgb8Unorm => Self::Etc2Rgb8UnormSrgb,
            Self::Etc2Rgb8A1Unorm => Self::Etc2Rgb8A1UnormSrgb,
            Self::Etc2Rgba8Unorm => Self::Etc2Rgba8UnormSrgb,
            Self::Astc {
                block,
                channel: AstcChannel::Unorm,
            } => Self::Astc {
                block,
                channel: AstcChannel::UnormSrgb,
            },
            _ => *self,
        }
    }

    /// Returns `true` for formats that carry an sRGB suffix.
    pub fn has_srgb_suffix(&self) -> bool {
        *self != self.remove_srgb_suffix()
    }

    /// Returns the theoretical memory footprint of a texture with this format
    /// and the given dimensions.
    ///
    /// Actual memory usage may exceed this due to alignment and padding. The
    /// block count is computed with ceiling division per dimension, matching
    /// upstream; `None` aspect-free copy sizes use upstream's approximate
    /// per-block sizes.
    pub fn theoretical_memory_footprint(&self, size: Extent3d) -> u64 {
        let (block_width, block_height) = self.block_dimensions();

        let approximate_block_size: u32 = match self.block_copy_size(None) {
            Some(size) => size,
            None => match self {
                // One f16 per pixel.
                Self::Depth16Unorm => 2,
                // One u24 per pixel, padded to 4 bytes.
                Self::Depth24Plus => 4,
                // One u24 per pixel plus one u8 per pixel.
                Self::Depth24PlusStencil8 => 4,
                // One f32 per pixel.
                Self::Depth32Float => 4,
                // One f32 per pixel plus one u8 per pixel, with padding.
                Self::Depth32FloatStencil8 => 8,
                // One u8 per pixel.
                Self::Stencil8 => 1,
                // Two chroma bytes and one luma byte per block.
                Self::NV12 => 3,
                // Two chroma u16s and one luma u16 per block.
                Self::P010 => 6,
                // Every current no-copy-size format is listed above; this
                // fallback only keeps the function total.
                _ => 0,
            },
        };

        let width_blocks = div_ceil_u64(size.width as u64, block_width as u64);
        let height_blocks = div_ceil_u64(size.height as u64, block_height as u64);
        // Upstream multiplies directly. We saturate for extreme out-of-domain
        // extents so the helper is total (within the validation limits this is
        // identical); see docs/rattle-port-guide.md.
        let total_blocks = width_blocks
            .saturating_mul(height_blocks)
            .saturating_mul(size.depth_or_array_layers as u64);

        total_blocks.saturating_mul(approximate_block_size as u64)
    }

    /// Returns every `TextureFormat` value, including all 14x3 ASTC
    /// block/channel combinations.
    ///
    /// The order is the upstream enum declaration order; the result contains
    /// no duplicates.
    pub fn all_formats() -> Vec<TextureFormat> {
        let mut formats: Vec<TextureFormat> = Vec::new();

        for format in [
            Self::R8Unorm,
            Self::R8Snorm,
            Self::R8Uint,
            Self::R8Sint,
            Self::R16Uint,
            Self::R16Sint,
            Self::R16Unorm,
            Self::R16Snorm,
            Self::R16Float,
            Self::Rg8Unorm,
            Self::Rg8Snorm,
            Self::Rg8Uint,
            Self::Rg8Sint,
            Self::R32Uint,
            Self::R32Sint,
            Self::R32Float,
            Self::Rg16Uint,
            Self::Rg16Sint,
            Self::Rg16Unorm,
            Self::Rg16Snorm,
            Self::Rg16Float,
            Self::Rgba8Unorm,
            Self::Rgba8UnormSrgb,
            Self::Rgba8Snorm,
            Self::Rgba8Uint,
            Self::Rgba8Sint,
            Self::Bgra8Unorm,
            Self::Bgra8UnormSrgb,
            Self::Rgb9e5Ufloat,
            Self::Rgb10a2Uint,
            Self::Rgb10a2Unorm,
            Self::Rg11b10Ufloat,
            Self::R64Uint,
            Self::Rg32Uint,
            Self::Rg32Sint,
            Self::Rg32Float,
            Self::Rgba16Uint,
            Self::Rgba16Sint,
            Self::Rgba16Unorm,
            Self::Rgba16Snorm,
            Self::Rgba16Float,
            Self::Rgba32Uint,
            Self::Rgba32Sint,
            Self::Rgba32Float,
            Self::Stencil8,
            Self::Depth16Unorm,
            Self::Depth24Plus,
            Self::Depth24PlusStencil8,
            Self::Depth32Float,
            Self::Depth32FloatStencil8,
            Self::NV12,
            Self::P010,
            Self::Bc1RgbaUnorm,
            Self::Bc1RgbaUnormSrgb,
            Self::Bc2RgbaUnorm,
            Self::Bc2RgbaUnormSrgb,
            Self::Bc3RgbaUnorm,
            Self::Bc3RgbaUnormSrgb,
            Self::Bc4RUnorm,
            Self::Bc4RSnorm,
            Self::Bc5RgUnorm,
            Self::Bc5RgSnorm,
            Self::Bc6hRgbUfloat,
            Self::Bc6hRgbFloat,
            Self::Bc7RgbaUnorm,
            Self::Bc7RgbaUnormSrgb,
            Self::Etc2Rgb8Unorm,
            Self::Etc2Rgb8UnormSrgb,
            Self::Etc2Rgb8A1Unorm,
            Self::Etc2Rgb8A1UnormSrgb,
            Self::Etc2Rgba8Unorm,
            Self::Etc2Rgba8UnormSrgb,
            Self::EacR11Unorm,
            Self::EacR11Snorm,
            Self::EacRg11Unorm,
            Self::EacRg11Snorm,
        ] {
            formats.push(format);
        }

        let blocks = [
            AstcBlock::B4x4,
            AstcBlock::B5x4,
            AstcBlock::B5x5,
            AstcBlock::B6x5,
            AstcBlock::B6x6,
            AstcBlock::B8x5,
            AstcBlock::B8x6,
            AstcBlock::B8x8,
            AstcBlock::B10x5,
            AstcBlock::B10x6,
            AstcBlock::B10x8,
            AstcBlock::B10x10,
            AstcBlock::B12x10,
            AstcBlock::B12x12,
        ];
        let channels = [
            AstcChannel::Unorm,
            AstcChannel::UnormSrgb,
            AstcChannel::Hdr,
        ];
        for block in blocks {
            for channel in channels {
                formats.push(Self::Astc { block, channel });
            }
        }

        formats
    }
}

/// Features supported by a given texture format.
///
/// Mirrors `wgpu_types::TextureFormatFeatures`. This port only carries the
/// data shape; adapter capability resolution supplies the values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureFormatFeatures {
    /// Valid `TextureUsages` bits for a texture of this format.
    pub allowed_usages: TextureUsages,
    /// Additional properties of the format.
    pub flags: TextureFormatFeatureFlags,
}
