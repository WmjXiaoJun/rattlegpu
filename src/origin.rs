//! Origin, copy-extent and selector geometry for texture copy validation.
//!
//! These are the small value types that upstream keeps in
//! `wgpu-types/src/origin_extent.rs` ([`Origin2d`], [`Origin3d`]) and in
//! `wgpu-hal`'s copy types ([`CopyExtent`], [`TextureCopyBase`],
//! [`TextureSelector`]), adapted to this port's plain data types:
//!
//! * upstream's `hal::TextureCopyBase::aspect` is a `FormatAspects` bit set.
//!   This port stores the requested [`TextureAspect`] instead; the copy-range
//!   validation has already checked that it is a valid aspect of the format;
//! * upstream's `TextureSelector` holds `Range<u32>` values. This port stores
//!   the equivalent scalar fields (`mip_level`, `layer_start`, `layer_end`),
//!   because the validation slice does not rely on `Range`.
//!
//! [`plane_size`] is the port's total counterpart of upstream's
//! `TextureDescriptor::plane_size`, which panics for an out-of-range mip level
//! or a plane that does not match the format.

use crate::extent::Extent3d;
use crate::format::TextureAspect;
use crate::texture::TextureDescriptor;

/// Re-export of the error axis type. Upstream keeps it in
/// `wgpu_core::resource`; this port defines it in [`crate::texture`].
pub use crate::texture::TextureErrorDimension;

/// Origin of a copy from a 2D image.
///
/// Mirrors `wgpu_types::Origin2d`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Origin2d {
    /// X position of the origin.
    pub x: u32,
    /// Y position of the origin.
    pub y: u32,
}

impl Origin2d {
    /// Zero origin.
    pub const ZERO: Self = Self { x: 0, y: 0 };

    /// Adds the third dimension to this origin.
    pub fn to_3d(self, z: u32) -> Origin3d {
        Origin3d {
            x: self.x,
            y: self.y,
            z,
        }
    }
}

/// Origin of a copy to or from a texture.
///
/// Mirrors `wgpu_types::Origin3d`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Origin3d {
    /// X position of the origin.
    pub x: u32,
    /// Y position of the origin.
    pub y: u32,
    /// Z position of the origin.
    pub z: u32,
}

impl Origin3d {
    /// Zero origin.
    pub const ZERO: Self = Self { x: 0, y: 0, z: 0 };

    /// Removes the third dimension from this origin.
    pub fn to_2d(self) -> Origin2d {
        Origin2d {
            x: self.x,
            y: self.y,
        }
    }
}

/// Extent of a single copied layer or depth slice.
///
/// Mirrors `wgpu_hal::CopyExtent`: `depth` is the number of depth slices for
/// a 3D texture and `1` for a 1D or 2D texture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CopyExtent {
    /// Width of the copy in texels.
    pub width: u32,
    /// Height of the copy in texels.
    pub height: u32,
    /// Number of depth slices in the copy (`1` for D1/D2).
    pub depth: u32,
}

/// The origin, array layer, mip level and aspect of a validated copy.
///
/// Mirrors `wgpu_hal::TextureCopyBase`, except that `aspect` is the port's
/// [`TextureAspect`] rather than a `FormatAspects` bit set.
///
/// The D1/D2/D3 mapping applied by [`crate::copy::validate_texture_copy_range`]
/// is:
///
/// * D1: `origin.z = 0`, `array_layer = 0`;
/// * D2: `origin.z = 0`, `array_layer = view.origin.z`;
/// * D3: `origin.z = view.origin.z`, `array_layer = 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureCopyBase {
    /// Origin within one copied layer/depth slice.
    pub origin: Origin3d,
    /// First selected array layer. Upstream increments this per copied layer.
    pub array_layer: u32,
    /// The selected mip level.
    pub mip_level: u32,
    /// The requested texture aspect.
    pub aspect: TextureAspect,
}

/// The texture subresources selected by a validated copy range.
///
/// Mirrors `wgpu_hal::TextureSelector`. Upstream stores `mips: Range<u32>` and
/// `layers: Range<u32>`; a copy range always selects a single mip level, so
/// the mip range is `mip_level..mip_level + 1` and only its start is stored
/// here. `layer_start..layer_end` is upstream's `layers` range: it is the
/// array-layer range for D2 textures, and the whole single layer `0..1` for
/// D1 and D3 textures (for D3 the depth slice is carried by
/// [`TextureCopyBase::origin`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureSelector {
    /// The selected mip level; the selected mip range is
    /// `mip_level..mip_level + 1`.
    pub mip_level: u32,
    /// First selected array layer.
    pub layer_start: u32,
    /// One past the last selected array layer.
    pub layer_end: u32,
}

/// Logical extent of one plane of `desc` at `mip_level`, in plane texels.
///
/// This is the port's counterpart of `wgpu_types::TextureDescriptor::plane_size`:
/// the logical mip-level extent is divided by the format's
/// `(horizontal, vertical)` subsampling factors. For a multi-planar format
/// `plane` must be `Some` and name an existing plane; for any other format it
/// must be `None`. The returned depth/array-layer count is unchanged by
/// subsampling (upstream divides only width and height).
///
/// Upstream panics when the mip level is out of range (`mip_level >=
/// desc.mip_level_count`) or when `plane` does not match the format. This port
/// is total and returns `None` for those invalid inputs.
pub fn plane_size(
    desc: &TextureDescriptor,
    mip_level: u32,
    plane: Option<u32>,
) -> Option<Extent3d> {
    let mip_size = match desc.mip_level_size(mip_level) {
        Some(size) => size,
        None => return None,
    };

    if desc.format.is_multi_planar_format() {
        match plane {
            Some(plane_index) => match desc.format.planes() {
                Some(plane_count) => {
                    if plane_index >= plane_count {
                        return None;
                    }
                }
                None => return None,
            },
            None => return None,
        }
    } else if plane.is_some() {
        return None;
    }

    let (w_subsampling, h_subsampling) = desc.format.subsampling_factors(plane);
    if w_subsampling == 0 || h_subsampling == 0 {
        // No format has a zero subsampling factor; guard the divisions anyway
        // so this helper stays total even for a malformed format implementation.
        return None;
    }

    Some(Extent3d {
        width: mip_size.width / w_subsampling,
        height: mip_size.height / h_subsampling,
        depth_or_array_layers: mip_size.depth_or_array_layers,
    })
}
