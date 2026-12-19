// Shared test helpers. This file is compiled by Cargo only, not by Rattle.
#![allow(dead_code)]

use wgpu_rattle::extent::{TextureDimension as OurDimension, TextureViewDimension as OurView};
use wgpu_rattle::flags::{BufferUsages as OurBufferUsages, TextureFormatFeatureFlags as OurFormatFlags, TextureUsages as OurTextureUsages};
use wgpu_rattle::format::{AstcBlock as OurBlock, AstcChannel as OurChannel, TextureAspect as OurAspect, TextureFormat as OurFormat};

pub fn upstream_format(f: OurFormat) -> wgpu_types::TextureFormat {
    match f {
        OurFormat::R8Unorm => wgpu_types::TextureFormat::R8Unorm,
        OurFormat::R8Snorm => wgpu_types::TextureFormat::R8Snorm,
        OurFormat::R8Uint => wgpu_types::TextureFormat::R8Uint,
        OurFormat::R8Sint => wgpu_types::TextureFormat::R8Sint,
        OurFormat::R16Uint => wgpu_types::TextureFormat::R16Uint,
        OurFormat::R16Sint => wgpu_types::TextureFormat::R16Sint,
        OurFormat::R16Unorm => wgpu_types::TextureFormat::R16Unorm,
        OurFormat::R16Snorm => wgpu_types::TextureFormat::R16Snorm,
        OurFormat::R16Float => wgpu_types::TextureFormat::R16Float,
        OurFormat::Rg8Unorm => wgpu_types::TextureFormat::Rg8Unorm,
        OurFormat::Rg8Snorm => wgpu_types::TextureFormat::Rg8Snorm,
        OurFormat::Rg8Uint => wgpu_types::TextureFormat::Rg8Uint,
        OurFormat::Rg8Sint => wgpu_types::TextureFormat::Rg8Sint,
        OurFormat::R32Uint => wgpu_types::TextureFormat::R32Uint,
        OurFormat::R32Sint => wgpu_types::TextureFormat::R32Sint,
        OurFormat::R32Float => wgpu_types::TextureFormat::R32Float,
        OurFormat::Rg16Uint => wgpu_types::TextureFormat::Rg16Uint,
        OurFormat::Rg16Sint => wgpu_types::TextureFormat::Rg16Sint,
        OurFormat::Rg16Unorm => wgpu_types::TextureFormat::Rg16Unorm,
        OurFormat::Rg16Snorm => wgpu_types::TextureFormat::Rg16Snorm,
        OurFormat::Rg16Float => wgpu_types::TextureFormat::Rg16Float,
        OurFormat::Rgba8Unorm => wgpu_types::TextureFormat::Rgba8Unorm,
        OurFormat::Rgba8UnormSrgb => wgpu_types::TextureFormat::Rgba8UnormSrgb,
        OurFormat::Rgba8Snorm => wgpu_types::TextureFormat::Rgba8Snorm,
        OurFormat::Rgba8Uint => wgpu_types::TextureFormat::Rgba8Uint,
        OurFormat::Rgba8Sint => wgpu_types::TextureFormat::Rgba8Sint,
        OurFormat::Bgra8Unorm => wgpu_types::TextureFormat::Bgra8Unorm,
        OurFormat::Bgra8UnormSrgb => wgpu_types::TextureFormat::Bgra8UnormSrgb,
        OurFormat::Rgb9e5Ufloat => wgpu_types::TextureFormat::Rgb9e5Ufloat,
        OurFormat::Rgb10a2Uint => wgpu_types::TextureFormat::Rgb10a2Uint,
        OurFormat::Rgb10a2Unorm => wgpu_types::TextureFormat::Rgb10a2Unorm,
        OurFormat::Rg11b10Ufloat => wgpu_types::TextureFormat::Rg11b10Ufloat,
        OurFormat::R64Uint => wgpu_types::TextureFormat::R64Uint,
        OurFormat::Rg32Uint => wgpu_types::TextureFormat::Rg32Uint,
        OurFormat::Rg32Sint => wgpu_types::TextureFormat::Rg32Sint,
        OurFormat::Rg32Float => wgpu_types::TextureFormat::Rg32Float,
        OurFormat::Rgba16Uint => wgpu_types::TextureFormat::Rgba16Uint,
        OurFormat::Rgba16Sint => wgpu_types::TextureFormat::Rgba16Sint,
        OurFormat::Rgba16Unorm => wgpu_types::TextureFormat::Rgba16Unorm,
        OurFormat::Rgba16Snorm => wgpu_types::TextureFormat::Rgba16Snorm,
        OurFormat::Rgba16Float => wgpu_types::TextureFormat::Rgba16Float,
        OurFormat::Rgba32Uint => wgpu_types::TextureFormat::Rgba32Uint,
        OurFormat::Rgba32Sint => wgpu_types::TextureFormat::Rgba32Sint,
        OurFormat::Rgba32Float => wgpu_types::TextureFormat::Rgba32Float,
        OurFormat::Stencil8 => wgpu_types::TextureFormat::Stencil8,
        OurFormat::Depth16Unorm => wgpu_types::TextureFormat::Depth16Unorm,
        OurFormat::Depth24Plus => wgpu_types::TextureFormat::Depth24Plus,
        OurFormat::Depth24PlusStencil8 => wgpu_types::TextureFormat::Depth24PlusStencil8,
        OurFormat::Depth32Float => wgpu_types::TextureFormat::Depth32Float,
        OurFormat::Depth32FloatStencil8 => wgpu_types::TextureFormat::Depth32FloatStencil8,
        OurFormat::NV12 => wgpu_types::TextureFormat::NV12,
        OurFormat::P010 => wgpu_types::TextureFormat::P010,
        OurFormat::Bc1RgbaUnorm => wgpu_types::TextureFormat::Bc1RgbaUnorm,
        OurFormat::Bc1RgbaUnormSrgb => wgpu_types::TextureFormat::Bc1RgbaUnormSrgb,
        OurFormat::Bc2RgbaUnorm => wgpu_types::TextureFormat::Bc2RgbaUnorm,
        OurFormat::Bc2RgbaUnormSrgb => wgpu_types::TextureFormat::Bc2RgbaUnormSrgb,
        OurFormat::Bc3RgbaUnorm => wgpu_types::TextureFormat::Bc3RgbaUnorm,
        OurFormat::Bc3RgbaUnormSrgb => wgpu_types::TextureFormat::Bc3RgbaUnormSrgb,
        OurFormat::Bc4RUnorm => wgpu_types::TextureFormat::Bc4RUnorm,
        OurFormat::Bc4RSnorm => wgpu_types::TextureFormat::Bc4RSnorm,
        OurFormat::Bc5RgUnorm => wgpu_types::TextureFormat::Bc5RgUnorm,
        OurFormat::Bc5RgSnorm => wgpu_types::TextureFormat::Bc5RgSnorm,
        OurFormat::Bc6hRgbUfloat => wgpu_types::TextureFormat::Bc6hRgbUfloat,
        OurFormat::Bc6hRgbFloat => wgpu_types::TextureFormat::Bc6hRgbFloat,
        OurFormat::Bc7RgbaUnorm => wgpu_types::TextureFormat::Bc7RgbaUnorm,
        OurFormat::Bc7RgbaUnormSrgb => wgpu_types::TextureFormat::Bc7RgbaUnormSrgb,
        OurFormat::Etc2Rgb8Unorm => wgpu_types::TextureFormat::Etc2Rgb8Unorm,
        OurFormat::Etc2Rgb8UnormSrgb => wgpu_types::TextureFormat::Etc2Rgb8UnormSrgb,
        OurFormat::Etc2Rgb8A1Unorm => wgpu_types::TextureFormat::Etc2Rgb8A1Unorm,
        OurFormat::Etc2Rgb8A1UnormSrgb => wgpu_types::TextureFormat::Etc2Rgb8A1UnormSrgb,
        OurFormat::Etc2Rgba8Unorm => wgpu_types::TextureFormat::Etc2Rgba8Unorm,
        OurFormat::Etc2Rgba8UnormSrgb => wgpu_types::TextureFormat::Etc2Rgba8UnormSrgb,
        OurFormat::EacR11Unorm => wgpu_types::TextureFormat::EacR11Unorm,
        OurFormat::EacR11Snorm => wgpu_types::TextureFormat::EacR11Snorm,
        OurFormat::EacRg11Unorm => wgpu_types::TextureFormat::EacRg11Unorm,
        OurFormat::EacRg11Snorm => wgpu_types::TextureFormat::EacRg11Snorm,
        OurFormat::Astc { block, channel } => wgpu_types::TextureFormat::Astc {
            block: upstream_block(block),
            channel: upstream_channel(channel),
        },
    }
}

pub fn upstream_block(b: OurBlock) -> wgpu_types::AstcBlock {
    match b {
        OurBlock::B4x4 => wgpu_types::AstcBlock::B4x4,
        OurBlock::B5x4 => wgpu_types::AstcBlock::B5x4,
        OurBlock::B5x5 => wgpu_types::AstcBlock::B5x5,
        OurBlock::B6x5 => wgpu_types::AstcBlock::B6x5,
        OurBlock::B6x6 => wgpu_types::AstcBlock::B6x6,
        OurBlock::B8x5 => wgpu_types::AstcBlock::B8x5,
        OurBlock::B8x6 => wgpu_types::AstcBlock::B8x6,
        OurBlock::B8x8 => wgpu_types::AstcBlock::B8x8,
        OurBlock::B10x5 => wgpu_types::AstcBlock::B10x5,
        OurBlock::B10x6 => wgpu_types::AstcBlock::B10x6,
        OurBlock::B10x8 => wgpu_types::AstcBlock::B10x8,
        OurBlock::B10x10 => wgpu_types::AstcBlock::B10x10,
        OurBlock::B12x10 => wgpu_types::AstcBlock::B12x10,
        OurBlock::B12x12 => wgpu_types::AstcBlock::B12x12,
    }
}

pub fn upstream_channel(c: OurChannel) -> wgpu_types::AstcChannel {
    match c {
        OurChannel::Unorm => wgpu_types::AstcChannel::Unorm,
        OurChannel::UnormSrgb => wgpu_types::AstcChannel::UnormSrgb,
        OurChannel::Hdr => wgpu_types::AstcChannel::Hdr,
    }
}

pub fn upstream_aspect(a: OurAspect) -> wgpu_types::TextureAspect {
    match a {
        OurAspect::All => wgpu_types::TextureAspect::All,
        OurAspect::StencilOnly => wgpu_types::TextureAspect::StencilOnly,
        OurAspect::DepthOnly => wgpu_types::TextureAspect::DepthOnly,
        OurAspect::Plane0 => wgpu_types::TextureAspect::Plane0,
        OurAspect::Plane1 => wgpu_types::TextureAspect::Plane1,
        OurAspect::Plane2 => wgpu_types::TextureAspect::Plane2,
    }
}

pub fn our_aspect(a: wgpu_types::TextureAspect) -> OurAspect {
    match a {
        wgpu_types::TextureAspect::All => OurAspect::All,
        wgpu_types::TextureAspect::StencilOnly => OurAspect::StencilOnly,
        wgpu_types::TextureAspect::DepthOnly => OurAspect::DepthOnly,
        wgpu_types::TextureAspect::Plane0 => OurAspect::Plane0,
        wgpu_types::TextureAspect::Plane1 => OurAspect::Plane1,
        wgpu_types::TextureAspect::Plane2 => OurAspect::Plane2,
    }
}

pub fn upstream_dimension(d: OurDimension) -> wgpu_types::TextureDimension {
    match d {
        OurDimension::D1 => wgpu_types::TextureDimension::D1,
        OurDimension::D2 => wgpu_types::TextureDimension::D2,
        OurDimension::D3 => wgpu_types::TextureDimension::D3,
    }
}

pub fn upstream_view(v: OurView) -> wgpu_types::TextureViewDimension {
    match v {
        OurView::D1 => wgpu_types::TextureViewDimension::D1,
        OurView::D2 => wgpu_types::TextureViewDimension::D2,
        OurView::D2Array => wgpu_types::TextureViewDimension::D2Array,
        OurView::Cube => wgpu_types::TextureViewDimension::Cube,
        OurView::CubeArray => wgpu_types::TextureViewDimension::CubeArray,
        OurView::D3 => wgpu_types::TextureViewDimension::D3,
    }
}

pub fn upstream_extent(e: wgpu_rattle::extent::Extent3d) -> wgpu_types::Extent3d {
    wgpu_types::Extent3d { width: e.width, height: e.height, depth_or_array_layers: e.depth_or_array_layers }
}

pub fn our_extent(e: wgpu_types::Extent3d) -> wgpu_rattle::extent::Extent3d {
    wgpu_rattle::extent::Extent3d { width: e.width, height: e.height, depth_or_array_layers: e.depth_or_array_layers }
}

pub fn upstream_texture_usage(u: OurTextureUsages) -> wgpu_types::TextureUsages {
    wgpu_types::TextureUsages::from_bits_truncate(u.bits())
}

pub fn upstream_buffer_usage(u: OurBufferUsages) -> wgpu_types::BufferUsages {
    // Upstream BufferUsages is a 2x u32 bitflags_array; its WebGPU low bits and
    // native high bits occupy different lanes. Only the validation-relevant bits
    // are mapped here, and this helper is used for constants in tests, not for
    // equality against our representation.
    let mut out = wgpu_types::BufferUsages::empty();
    macro_rules! map { ($($name:ident),* $(,)?) => { $( if u.contains(OurBufferUsages::$name) { out |= wgpu_types::BufferUsages::$name; } )* } }
    map!(MAP_READ, MAP_WRITE, COPY_SRC, COPY_DST, INDEX, VERTEX, UNIFORM, STORAGE, INDIRECT, QUERY_RESOLVE, BLAS_INPUT, TLAS_INPUT);
    out
}

pub fn upstream_format_flags(f: OurFormatFlags) -> wgpu_types::TextureFormatFeatureFlags {
    wgpu_types::TextureFormatFeatureFlags::from_bits_truncate(f.bits())
}
