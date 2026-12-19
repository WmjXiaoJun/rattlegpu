//! Texture dimensions and extents, following `wgpu-types` and WebGPU.
//!
//! The helpers here are the pure geometric core of texture validation:
//! mip-level extents, physical (block-aligned) extents, and valid mip counts.

use crate::format::TextureFormat;
use crate::units::shr_u32;

/// Dimensionality of a texture. Corresponds to WebGPU `GPUTextureDimension`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureDimension {
    D1,
    D2,
    D3,
}

/// Dimensionality of a texture view. Corresponds to WebGPU
/// `GPUTextureViewDimension`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureViewDimension {
    D1,
    D2,
    D2Array,
    Cube,
    CubeArray,
    D3,
}

/// Extent of a texture-related operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent3d {
    pub width: u32,
    pub height: u32,
    pub depth_or_array_layers: u32,
}

impl Default for Extent3d {
    fn default() -> Self {
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        }
    }
}

impl Extent3d {
    /// The number of array layers for a texture of this extent and dimension.
    ///
    /// A 1D or 3D texture has one layer; the depth of a 2D texture is its
    /// array-layer count.
    pub fn array_layer_count(&self, dimension: TextureDimension) -> u32 {
        match dimension {
            TextureDimension::D1 | TextureDimension::D3 => 1,
            TextureDimension::D2 => self.depth_or_array_layers,
        }
    }

    /// Physical size after rounding each dimension up to a whole texel block.
    ///
    /// For uncompressed formats the block size is 1x1 and this is the identity.
    pub fn physical_size(&self, format: TextureFormat) -> Extent3d {
        let (block_width, block_height) = format.block_dimensions();
        Extent3d {
            width: div_ceil_u32(self.width, block_width).saturating_mul(block_width),
            height: div_ceil_u32(self.height, block_height).saturating_mul(block_height),
            depth_or_array_layers: self.depth_or_array_layers,
        }
    }

    /// Maximum possible mip count, treating depth as part of the mip chain
    /// for 3D textures and ignoring array layers for 2D textures.
    ///
    /// Mirrors upstream's `32 - max_dim.leading_zeros()`: a zero extent
    /// yields zero.
    pub fn max_mips(&self, dimension: TextureDimension) -> u32 {
        match dimension {
            TextureDimension::D1 => 1,
            TextureDimension::D2 => {
                let max_dim = max_u32(self.width, self.height);
                32 - max_dim.leading_zeros()
            }
            TextureDimension::D3 => {
                let max_dim = max_u32(self.width, max_u32(self.height, self.depth_or_array_layers));
                32 - max_dim.leading_zeros()
            }
        }
    }

    /// Logical extent at a mip level. This does not round up to a block size.
    /// `level` may be any `u32`; shifts of 32 or more produce zero.
    pub fn mip_level_size(&self, level: u32, dimension: TextureDimension) -> Extent3d {
        let width = max_u32(1, shr_u32(self.width, level));
        let height = match dimension {
            TextureDimension::D1 => 1,
            _ => max_u32(1, shr_u32(self.height, level)),
        };
        let depth_or_array_layers = match dimension {
            TextureDimension::D1 => 1,
            TextureDimension::D2 => self.depth_or_array_layers,
            TextureDimension::D3 => max_u32(1, shr_u32(self.depth_or_array_layers, level)),
        };
        Extent3d {
            width,
            height,
            depth_or_array_layers,
        }
    }
}

fn div_ceil_u32(value: u32, divisor: u32) -> u32 {
    value / divisor + if value % divisor == 0 { 0 } else { 1 }
}

fn max_u32(a: u32, b: u32) -> u32 {
    if a > b { a } else { b }
}
