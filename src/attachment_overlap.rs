//! Render-pass attachment subresource-overlap validation.
//!
//! This module closes the render-pass "F2" gap recorded in
//! `docs/phase2-review.md`: [`crate::pass::AttachmentView`] is pure view state
//! and carries no texture identity, so [`crate::pass::validate_render_pass`]
//! cannot reproduce upstream's `check_attachment_overlap` and accepts passes
//! whose attachments alias the same texture subresource. The helpers here
//! perform that overlap check over caller-supplied [`AttachmentIdentity`]
//! values, without changing the render-pass descriptor types in
//! [`crate::pass`].
//!
//! # Upstream rule
//!
//! Source: `wgpu-core/src/command/render.rs` at pinned commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`.
//!
//! `RenderPassInfo::start` declares
//! `attachment_set: FastHashSet<(TrackerIndex, u32, u32)>` (~1475) and calls
//! the nested `check_attachment_overlap` (~1545-1585) for:
//!
//! * every `Some` color attachment, with the view and `at.depth_slice`
//!   (~1583), after the format, depth-slice and bytes-per-sample checks;
//! * every `Some` resolve target, with the resolve view and
//!   `depth_slice = None` (~1601), before the resolve extent/sample/format
//!   checks.
//!
//! For each call the helper inserts one `(texture, mip, layer)` key per
//! subresource selected by the view's dimension:
//!
//! * `D2`: `base_array_layer` alone (~1570-1572);
//! * `D2Array`: every layer in `selector.layers`, i.e.
//!   `base_array_layer .. base_array_layer + array_layer_count`
//!   (~1573-1577);
//! * `D3`: the supplied `depth_slice` (upstream `depth_slice.unwrap()`,
//!   ~1578-1580);
//! * `D1`, `Cube`, `CubeArray`: `unreachable!()` (~1581), because a view
//!   with one of those dimensions is not renderable and fails earlier.
//!
//! The key's first component is the parent texture's tracker index, so the
//! key spaces are shared across dimensions: a `D3` depth slice, a `D2`
//! base layer and a `D2Array` layer with the same texture, mip level and
//! index collide. A duplicate key produces
//! `ColorAttachmentError::SubresourceOverlap { view, mip_level,
//! depth_or_array_layer }` (~818-823), where `view` is the offending view's
//! `ResourceErrorIdent`.
//!
//! The depth-stencil attachment is handled *first* in `RenderPassInfo::start`
//! (~1324-1473), but upstream never inserts it into `attachment_set`; its
//! overlap coverage is only color views and resolve targets.
//!
//! # API
//!
//! [`AttachmentIdentity`] is the pure identity of one attachment: texture id,
//! view dimension, base mip and array layer, selected array-layer count, the
//! selected mip's `depth_or_array_layers`, and the D3 `depth_slice`. The
//! caller supplies `texture_id`; it replaces upstream's tracker index and only
//! equality matters. [`AttachmentIdentity::from_view_info`] builds one from a
//! validated [`crate::view::TextureViewInfo`] plus its
//! [`crate::texture::TextureDescriptor`].
//!
//! [`AttachmentIdentity::subresources`] enumerates the `(texture_id,
//! mip_level, depth_or_array_layer)` keys selected by an identity: one key
//! for `D2` and `D3`, and the selected layers in ascending order for
//! `D2Array`.
//!
//! [`validate_attachment_overlaps`] walks [`AttachmentOverlapEntry`] values in
//! order, enumerates each identity and rejects the first key already selected
//! by an earlier entry. The error is [`SubresourceOverlapError`]: its
//! [`SubresourceOverlapError::SubresourceOverlap`] variant mirrors upstream's
//! `ColorAttachmentError::SubresourceOverlap` payload and adds the offending
//! and first locations in place of `ResourceErrorIdent`.
//!
//! [`validate_color_attachment_overlaps`] builds the exact upstream set and
//! order: for every color slot index in ascending order, the color view and
//! then its resolve target. It covers what upstream's
//! `check_attachment_overlap` covers (depth-stencil excluded).
//!
//! [`validate_render_pass_attachment_overlaps`] additionally accepts the
//! depth-stencil identity. It visits the depth-stencil attachment first and
//! then the color/resolve attachments as above, matching `RenderPassInfo::
//! start`'s traversal order, but it also inserts the depth-stencil keys into
//! the overlap set; upstream does not (see "Deviations").
//!
//! # Check order
//!
//! Entries are processed in caller order. For D2Array entries the selected
//! layers are enumerated in ascending layer order. Each entry's identity is
//! enumerated (and any identity error reported) before its keys are inserted.
//! A key collides with the first earlier entry that selected it; the error's
//! `location` is the current entry and `first_location` is that earlier
//! entry.
//!
//! The convenience functions place entries in upstream traversal order:
//!
//! 1. the depth-stencil attachment, if present ([`validate_render_pass_attachment_overlaps`]
//!    only);
//! 2. for each color slot index in ascending order, the color attachment
//!    (`Color { index, resolve: false }`), then its resolve target
//!    (`Color { index, resolve: true }`).
//!
//! A `Some` resolve target is visited at its slot even when the color slot is
//! `None` or the slice is longer than the color slice; a
//! [`crate::pass::RenderPassDescriptor`] cannot express either state, so it
//! is a port totalization. A resolve target's `depth_slice` field is used
//! like any other identity's; upstream always passes `None` for resolve
//! targets, so a D3 resolve identity with `depth_slice: None` is totalized as
//! [`AttachmentIdentityError::MissingDepthSlice`] where upstream would panic.
//! Supplying `Some` on a D3 resolve identity is a port extension: a render
//! pass descriptor has no resolve depth-slice field.
//!
//! # Totalizations (port additions)
//!
//! Upstream's `check_attachment_overlap` assumes a validated view, and one
//! branch (`D3` resolve target) panics on `depth_slice.unwrap()`. The port
//! reports errors instead:
//!
//! * a `D3` identity with `depth_slice: None` ->
//!   [`AttachmentIdentityError::MissingDepthSlice`];
//! * a `D3` identity with `depth_slice >= mip_depth_or_array_layers` ->
//!   [`AttachmentIdentityError::DepthSliceLimit`] (mirroring
//!   [`crate::pass::ColorAttachmentError::DepthSliceLimit`]'s `given`/`limit`,
//!   plus the mip and texture). Upstream's pass code checks this before the
//!   overlap call; the helper repeats it so enumeration is total;
//! * a `D1`, `Cube` or `CubeArray` identity ->
//!   [`AttachmentIdentityError::UnsupportedDimension`] (upstream would hit
//!   `unreachable!()`; such views fail renderability earlier);
//! * a `D2Array` identity with `array_layer_count == 0` ->
//!   [`AttachmentIdentityError::EmptyArrayLayerRange`];
//! * a `D2Array` identity whose `base_array_layer + array_layer_count`
//!   overflows `u32` ->
//!   [`AttachmentIdentityError::ArrayLayerRangeOverflow`] (the sum is
//!   computed with `checked_add`).
//!
//! Two upstream per-dimension details are kept deliberately:
//!
//! * `D2` selects only `base_array_layer`; `array_layer_count` and
//!   `depth_slice` are ignored;
//! * `D2Array` ignores `depth_slice`, and `D3` ignores `base_array_layer` and
//!   `array_layer_count`.
//!
//! `RenderPassInfo::start` rejects an `UnneededDepthSlice` before the overlap
//! call, so ignoring `depth_slice` for non-D3 identities here matches upstream
//! ordering rather than accepting invalid render passes.
//!
//! # Deviations from upstream
//!
//! * **Depth-stencil participation.** Upstream's `attachment_set` contains
//!   only color views and resolve targets. [`validate_color_attachment_overlaps`]
//!   mirrors that exactly. [`validate_render_pass_attachment_overlaps`]
//!   inserts the depth-stencil identity too (visited first, as in
//!   `RenderPassInfo::start`), so a depth-stencil view that aliases a color or
//!   resolve subresource is rejected. This is a port addition: upstream's
//!   overlap helper accepts such a pass (other usage/tracker checks may still
//!   reject it). Call [`validate_color_attachment_overlaps`] for the exact
//!   upstream overlap set, or build [`AttachmentOverlapEntry`] values directly
//!   for any other set/order.
//! * **Payload.** There is no `ResourceErrorIdent` in this crate. The
//!   `SubresourceOverlap` error carries the offending `texture_id` and both
//!   `AttachmentErrorLocation`s instead of the view ident.
//! * **No `HashSet`.** Rattle's dialect has no lawful `HashSet`/`HashMap`, so
//!   the seen-key set is a `Vec` scanned linearly. A pass has at most
//!   `max_color_attachments` (+ resolve targets, + one depth-stencil)
//!   attachments, each with a small slice count, so the quadratic scan is
//!   bounded and deterministic.
//! * **Identity validation.** Upstream validates the view (and the D3
//!   depth-slice range) before the overlap call. The identity helper repeats
//!   the D3 and dimension checks as totalizations; it does not validate the
//!   texture/view itself.
//!
//! # Omitted upstream checks
//!
//! * resource validity, `same_device`, and tracker/usage/init bookkeeping;
//! * the rest of `RenderPassInfo::start` (multiview, renderability, extents,
//!   sample counts, formats, bytes per sample, resolve rules), which
//!   [`crate::pass::validate_render_pass`] already ports;
//! * pass-level ordering relative to other errors: callers that need full
//!   pass error ordering must run the pass validator and this helper in the
//!   same place upstream runs the overlap check. Upstream validates a color
//!   view's `D3` depth slice (`DepthSliceLimit` / `MissingDepthSlice`) before
//!   its overlap call; [`crate::pass::validate_render_pass`] already does
//!   that, while this helper rechecks the slice range on the identity so that
//!   enumeration is total.
//!
//! No closures, iterator adapters, `unwrap` or `panic!` are used in the
//! validation paths.

use crate::extent::TextureViewDimension;
use crate::pass::AttachmentErrorLocation;
use crate::texture::TextureDescriptor;
use crate::view::TextureViewInfo;

// ---------------------------------------------------------------------------
// Identity and subresource keys
// ---------------------------------------------------------------------------

/// Caller-supplied identity of one render-pass attachment.
///
/// This is the pure information upstream's `check_attachment_overlap` reads
/// from a `TextureView` plus its `(view, depth_slice)` call argument, except
/// that the parent texture is identified by `texture_id` instead of a tracker
/// index. Only equality of `texture_id` is significant.
///
/// The fields map to upstream as follows:
///
/// | field | upstream source |
/// |---|---|
/// | `texture_id` | `view.parent.tracking_data.tracker_index()` (caller-supplied equivalent) |
/// | `dimension` | `view.desc.dimension` |
/// | `base_mip_level` | `view.desc.range.base_mip_level` (`selector.mips.start`) |
/// | `base_array_layer` | `view.desc.range.base_array_layer` (`selector.layers.start`) |
/// | `array_layer_count` | `view.selector.layers.end - view.selector.layers.start` |
/// | `mip_depth_or_array_layers` | `parent.desc.size.mip_level_size(base_mip_level, parent.desc.dimension).depth_or_array_layers` |
/// | `depth_slice` | the `depth_slice` argument of `check_attachment_overlap` (`RenderPassColorAttachment::depth_slice`; `None` for resolve targets) |
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttachmentIdentity {
    /// Caller-supplied texture identity (equality is texture identity).
    pub texture_id: u64,
    /// Resolved view dimension (upstream `view.desc.dimension`).
    pub dimension: TextureViewDimension,
    /// Base mip level of the view.
    pub base_mip_level: u32,
    /// Base array layer of the view.
    pub base_array_layer: u32,
    /// Number of array layers selected by the view
    /// (`selector.layers.end - selector.layers.start`).
    ///
    /// Read for `D2Array` enumeration only; `D2` selects the single
    /// `base_array_layer`, and `D3` uses `depth_slice`.
    pub array_layer_count: u32,
    /// `depth_or_array_layers` of the source texture at `base_mip_level`.
    ///
    /// The limit for a `D3` identity's `depth_slice`; ignored for other
    /// dimensions (upstream `AttachmentView::mip_depth_or_array_layers`).
    pub mip_depth_or_array_layers: u32,
    /// Depth slice of a `D3` attachment; `None` for non-`D3` views.
    ///
    /// Read only for `D3`; ignored for other dimensions.
    pub depth_slice: Option<u32>,
}

impl AttachmentIdentity {
    /// Identity of a `D2` attachment: one layer, `base_array_layer`.
    pub fn d2(texture_id: u64, base_mip_level: u32, base_array_layer: u32) -> Self {
        AttachmentIdentity {
            texture_id,
            dimension: TextureViewDimension::D2,
            base_mip_level,
            base_array_layer,
            array_layer_count: 1,
            mip_depth_or_array_layers: 1,
            depth_slice: None,
        }
    }

    /// Identity of a `D2Array` attachment spanning `array_layer_count` layers
    /// from `base_array_layer`.
    ///
    /// `mip_depth_or_array_layers` is set to `array_layer_count` because it
    /// is not read for `D2Array`.
    pub fn d2_array(
        texture_id: u64,
        base_mip_level: u32,
        base_array_layer: u32,
        array_layer_count: u32,
    ) -> Self {
        AttachmentIdentity {
            texture_id,
            dimension: TextureViewDimension::D2Array,
            base_mip_level,
            base_array_layer,
            array_layer_count,
            mip_depth_or_array_layers: array_layer_count,
            depth_slice: None,
        }
    }

    /// Identity of a `D3` attachment selecting `depth_slice`, where the
    /// selected mip has `mip_depth_or_array_layers` depth slices.
    pub fn d3(
        texture_id: u64,
        base_mip_level: u32,
        depth_slice: u32,
        mip_depth_or_array_layers: u32,
    ) -> Self {
        AttachmentIdentity {
            texture_id,
            dimension: TextureViewDimension::D3,
            base_mip_level,
            base_array_layer: 0,
            array_layer_count: 1,
            mip_depth_or_array_layers,
            depth_slice: Some(depth_slice),
        }
    }

    /// Derive an identity from a validated [`TextureViewInfo`] and its source
    /// [`TextureDescriptor`].
    ///
    /// `texture_id` is the caller's texture identity and `depth_slice` is the
    /// attachment's depth slice (`Some` for a D3 color attachment, `None`
    /// otherwise). Returns `None` when `base_mip_level` is not below
    /// `texture.mip_level_count`, in which case the descriptor/texture pair
    /// is not a validated view.
    ///
    /// The selected mip's `depth_or_array_layers` is recomputed from
    /// `texture.size.mip_level_size(view.selector.base_mip_level,
    /// texture.dimension)` exactly as upstream does for the D3 limit.
    pub fn from_view_info(
        view: &TextureViewInfo,
        texture: &TextureDescriptor,
        texture_id: u64,
        depth_slice: Option<u32>,
    ) -> Option<Self> {
        let mip = match texture.mip_level_size(view.selector.base_mip_level) {
            Some(mip) => mip,
            None => return None,
        };
        Some(AttachmentIdentity {
            texture_id,
            dimension: view.dimension,
            base_mip_level: view.selector.base_mip_level,
            base_array_layer: view.selector.base_array_layer,
            array_layer_count: view.array_layer_count,
            mip_depth_or_array_layers: mip.depth_or_array_layers,
            depth_slice,
        })
    }

    /// Enumerate the `(texture_id, mip_level, depth_or_array_layer)` keys
    /// this identity selects.
    ///
    /// * `D2`: one key at `base_array_layer`. `array_layer_count` and
    ///   `depth_slice` are ignored, mirroring upstream's `D2` branch.
    /// * `D2Array`: one key per layer in ascending order, from
    ///   `base_array_layer` for `array_layer_count` layers.
    /// * `D3`: one key at `depth_slice`; `depth_slice` must be present and
    ///   below `mip_depth_or_array_layers`, otherwise
    ///   [`AttachmentIdentityError::MissingDepthSlice`] /
    ///   [`AttachmentIdentityError::DepthSliceLimit`] is returned.
    /// * `D1`, `Cube`, `CubeArray`:
    ///   [`AttachmentIdentityError::UnsupportedDimension`] (`unreachable!()`
    ///   upstream, where such views cannot be render attachments).
    ///
    /// This is the slice-enumeration API behind
    /// [`validate_attachment_overlaps`]. It is total: no panicking `unwrap`
    /// on the `D3` depth slice and no overflowing layer arithmetic.
    pub fn subresources(&self) -> Result<Vec<AttachmentSubresource>, AttachmentIdentityError> {
        let mut slices: Vec<AttachmentSubresource> = Vec::new();
        match self.dimension {
            TextureViewDimension::D2 => {
                slices.push(AttachmentSubresource {
                    texture_id: self.texture_id,
                    mip_level: self.base_mip_level,
                    depth_or_array_layer: self.base_array_layer,
                });
            }
            TextureViewDimension::D2Array => {
                if self.array_layer_count == 0 {
                    return Err(AttachmentIdentityError::EmptyArrayLayerRange {
                        texture_id: self.texture_id,
                    });
                }
                let end = match self
                    .base_array_layer
                    .checked_add(self.array_layer_count)
                {
                    Some(end) => end,
                    None => {
                        return Err(AttachmentIdentityError::ArrayLayerRangeOverflow {
                            texture_id: self.texture_id,
                            base_array_layer: self.base_array_layer,
                            array_layer_count: self.array_layer_count,
                        });
                    }
                };
                let mut layer = self.base_array_layer;
                while layer < end {
                    slices.push(AttachmentSubresource {
                        texture_id: self.texture_id,
                        mip_level: self.base_mip_level,
                        depth_or_array_layer: layer,
                    });
                    layer += 1;
                }
            }
            TextureViewDimension::D3 => {
                let depth_slice = match self.depth_slice {
                    Some(depth_slice) => depth_slice,
                    None => {
                        return Err(AttachmentIdentityError::MissingDepthSlice {
                            texture_id: self.texture_id,
                        });
                    }
                };
                if depth_slice >= self.mip_depth_or_array_layers {
                    return Err(AttachmentIdentityError::DepthSliceLimit {
                        texture_id: self.texture_id,
                        mip_level: self.base_mip_level,
                        given: depth_slice,
                        limit: self.mip_depth_or_array_layers,
                    });
                }
                slices.push(AttachmentSubresource {
                    texture_id: self.texture_id,
                    mip_level: self.base_mip_level,
                    depth_or_array_layer: depth_slice,
                });
            }
            TextureViewDimension::D1
            | TextureViewDimension::Cube
            | TextureViewDimension::CubeArray => {
                return Err(AttachmentIdentityError::UnsupportedDimension {
                    texture_id: self.texture_id,
                    dimension: self.dimension,
                });
            }
        }
        Ok(slices)
    }
}

/// One `(texture_id, mip_level, depth_or_array_layer)` key selected by an
/// attachment.
///
/// Mirrors the tuple upstream stores in `attachment_set`:
/// `(TrackerIndex, u32, u32)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttachmentSubresource {
    /// Caller-supplied texture identity.
    pub texture_id: u64,
    /// Mip level of the selected subresource.
    pub mip_level: u32,
    /// Array layer or 3D depth slice of the selected subresource.
    pub depth_or_array_layer: u32,
}

/// One attachment in the order the caller wants overlaps validated.
///
/// `location` is reported in errors; `identity` supplies the subresources.
/// Entries are visited in slice order. Build them directly for custom
/// sets/orders, or use [`validate_color_attachment_overlaps`] /
/// [`validate_render_pass_attachment_overlaps`] for the render-pass order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttachmentOverlapEntry {
    /// Where this attachment sits in the pass (reported in errors).
    pub location: AttachmentErrorLocation,
    /// The attachment's pure identity.
    pub identity: AttachmentIdentity,
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Why an [`AttachmentIdentity`] cannot be enumerated into subresources.
///
/// These are port totalizations of states upstream's
/// `check_attachment_overlap` assumes away (a validated renderable view) or
/// panics on (`D3` resolve target `depth_slice.unwrap()`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttachmentIdentityError {
    /// A `D3` identity supplied no `depth_slice`.
    ///
    /// Upstream's resolve-target call passes `None` and then panics on
    /// `depth_slice.unwrap()`.
    MissingDepthSlice {
        /// Identity of the texture.
        texture_id: u64,
    },
    /// A `D3` identity's `depth_slice` is not below the selected mip's
    /// `depth_or_array_layers`.
    ///
    /// Mirrors [`crate::pass::ColorAttachmentError::DepthSliceLimit`]'s
    /// `given`/`limit`, plus the texture and mip level.
    DepthSliceLimit {
        /// Identity of the texture.
        texture_id: u64,
        /// Base mip level of the view.
        mip_level: u32,
        /// Supplied `depth_slice`.
        given: u32,
        /// `depth_or_array_layers` of the selected mip.
        limit: u32,
    },
    /// A `D2Array` identity selected zero array layers.
    EmptyArrayLayerRange {
        /// Identity of the texture.
        texture_id: u64,
    },
    /// A `D2Array` identity's
    /// `base_array_layer + array_layer_count` does not fit in `u32`.
    ArrayLayerRangeOverflow {
        /// Identity of the texture.
        texture_id: u64,
        /// Supplied `base_array_layer`.
        base_array_layer: u32,
        /// Supplied `array_layer_count`.
        array_layer_count: u32,
    },
    /// The view dimension is `D1`, `Cube` or `CubeArray`.
    ///
    /// Upstream's `check_attachment_overlap` reaches `unreachable!()` for
    /// these dimensions; the pass validator reports such views as
    /// non-renderable before the overlap check runs.
    UnsupportedDimension {
        /// Identity of the texture.
        texture_id: u64,
        /// The unsupported view dimension.
        dimension: TextureViewDimension,
    },
}

/// Error from attachment overlap validation.
///
/// [`Self::SubresourceOverlap`] mirrors upstream
/// `ColorAttachmentError::SubresourceOverlap { view, mip_level,
/// depth_or_array_layer }`; the `view` ident is replaced by the offending
/// `texture_id` and the attachment locations. [`Self::InvalidIdentity`] wraps
/// an [`AttachmentIdentityError`] with the location being validated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubresourceOverlapError {
    /// A subresource selected by this attachment was already selected by an
    /// earlier attachment.
    SubresourceOverlap {
        /// Caller-supplied identity of the texture (equality only).
        texture_id: u64,
        /// Mip level of the duplicated subresource.
        mip_level: u32,
        /// Array layer or 3D depth slice of the duplicated subresource.
        depth_or_array_layer: u32,
        /// Location of the attachment whose slice collided.
        location: AttachmentErrorLocation,
        /// Location of the earlier attachment that first selected the
        /// subresource.
        first_location: AttachmentErrorLocation,
    },
    /// An attachment's identity could not be enumerated; see
    /// [`AttachmentIdentityError`].
    InvalidIdentity {
        /// Location of the attachment whose identity is invalid.
        location: AttachmentErrorLocation,
        /// The identity/enumeration error.
        error: AttachmentIdentityError,
    },
}

// ---------------------------------------------------------------------------
// Validators
// ---------------------------------------------------------------------------

/// Validate that no two entries select the same texture subresource.
///
/// Port of upstream `check_attachment_overlap` (~1545-1585) over
/// caller-supplied entries. Entries are visited in slice order; each
/// identity's [`AttachmentIdentity::subresources`] are enumerated in ascending
/// layer order and checked against the keys inserted by earlier entries. The
/// first duplicate returns [`SubresourceOverlapError::SubresourceOverlap`]
/// with the current entry as `location` and the earlier entry that first
/// selected the key as `first_location`.
///
/// An identity that cannot be enumerated returns
/// [`SubresourceOverlapError::InvalidIdentity`] for the current entry before
/// any of its keys are inserted.
///
/// This core has no built-in traversal order; see
/// [`validate_color_attachment_overlaps`] and
/// [`validate_render_pass_attachment_overlaps`] for the render-pass helpers
/// matching upstream order.
pub fn validate_attachment_overlaps(
    entries: &[AttachmentOverlapEntry],
) -> Result<(), SubresourceOverlapError> {
    let mut seen_keys: Vec<AttachmentSubresource> = Vec::new();
    let mut seen_locations: Vec<AttachmentErrorLocation> = Vec::new();

    let mut entry_index: usize = 0;
    while entry_index < entries.len() {
        let entry = &entries[entry_index];
        let slices = match entry.identity.subresources() {
            Ok(slices) => slices,
            Err(error) => {
                return Err(SubresourceOverlapError::InvalidIdentity {
                    location: entry.location,
                    error,
                });
            }
        };

        let mut slice_index: usize = 0;
        while slice_index < slices.len() {
            let slice = slices[slice_index];
            let mut first_index: Option<usize> = None;
            let mut seen_index: usize = 0;
            while seen_index < seen_keys.len() {
                if seen_keys[seen_index] == slice {
                    first_index = Some(seen_index);
                    break;
                }
                seen_index += 1;
            }
            match first_index {
                Some(seen_index) => {
                    return Err(SubresourceOverlapError::SubresourceOverlap {
                        texture_id: slice.texture_id,
                        mip_level: slice.mip_level,
                        depth_or_array_layer: slice.depth_or_array_layer,
                        location: entry.location,
                        first_location: seen_locations[seen_index],
                    });
                }
                None => {
                    seen_keys.push(slice);
                    seen_locations.push(entry.location);
                }
            }
            slice_index += 1;
        }
        entry_index += 1;
    }

    Ok(())
}

/// Validate color/resolve attachment overlaps in upstream order, excluding
/// depth-stencil.
///
/// This is the exact coverage of upstream `check_attachment_overlap`: the
/// color views and resolve targets are the only attachments upstream inserts
/// into `attachment_set`. Entries are ordered by color slot index; within a
/// slot the color view (`Color { index, resolve: false }`) is visited before
/// its resolve target (`Color { index, resolve: true }`).
///
/// `resolve_targets` is indexed in parallel with `color_attachments`. A
/// `Some` resolve target is visited at its slot even if the color slot is
/// `None` or beyond the color slice; such a state cannot be expressed by a
/// [`crate::pass::RenderPassDescriptor`] and is totalized by visiting only the
/// entries that are `Some`. `None` slots still count for the reported slot
/// index.
///
/// For a helper that also rejects depth-stencil aliasing, see
/// [`validate_render_pass_attachment_overlaps`].
pub fn validate_color_attachment_overlaps(
    color_attachments: &[Option<AttachmentIdentity>],
    resolve_targets: &[Option<AttachmentIdentity>],
) -> Result<(), SubresourceOverlapError> {
    let mut entries: Vec<AttachmentOverlapEntry> = Vec::new();
    append_color_entries(&mut entries, color_attachments, resolve_targets);
    validate_attachment_overlaps(&entries)
}

/// Validate render-pass attachment overlaps in upstream traversal order,
/// including the depth-stencil attachment.
///
/// Entries are visited in `RenderPassInfo::start` order:
///
/// 1. the depth-stencil attachment (`AttachmentErrorLocation::Depth`), if
///    present;
/// 2. for each color slot index in ascending order, the color view
///    (`Color { index, resolve: false }`) and then its resolve target
///    (`Color { index, resolve: true }`).
///
/// **Deviation:** upstream processes the depth-stencil attachment first but
/// never inserts it into `attachment_set`, so upstream's overlap check covers
/// only color views and resolve targets. This convenience also inserts the
/// depth-stencil keys, so a depth-stencil view that aliases a color or resolve
/// subresource fails with the color/resolve location as `location` and
/// `AttachmentErrorLocation::Depth` as `first_location`. Use
/// [`validate_color_attachment_overlaps`] for the exact upstream overlap
/// set.
///
/// `resolve_targets` follows the same parallel-slice rules as in
/// [`validate_color_attachment_overlaps`].
pub fn validate_render_pass_attachment_overlaps(
    color_attachments: &[Option<AttachmentIdentity>],
    resolve_targets: &[Option<AttachmentIdentity>],
    depth_stencil: Option<AttachmentIdentity>,
) -> Result<(), SubresourceOverlapError> {
    let mut entries: Vec<AttachmentOverlapEntry> = Vec::new();
    match depth_stencil {
        Some(identity) => entries.push(AttachmentOverlapEntry {
            location: AttachmentErrorLocation::Depth,
            identity,
        }),
        None => {}
    }
    append_color_entries(&mut entries, color_attachments, resolve_targets);
    validate_attachment_overlaps(&entries)
}

/// Append the color and resolve entries for one pass in upstream order:
/// slot index ascending, color view before its resolve target.
fn append_color_entries(
    entries: &mut Vec<AttachmentOverlapEntry>,
    color_attachments: &[Option<AttachmentIdentity>],
    resolve_targets: &[Option<AttachmentIdentity>],
) {
    let color_len = color_attachments.len();
    let resolve_len = resolve_targets.len();
    let slot_count = if color_len > resolve_len {
        color_len
    } else {
        resolve_len
    };

    let mut index: usize = 0;
    while index < slot_count {
        if index < color_len {
            match &color_attachments[index] {
                Some(identity) => entries.push(AttachmentOverlapEntry {
                    location: AttachmentErrorLocation::Color {
                        index,
                        resolve: false,
                    },
                    identity: *identity,
                }),
                None => {}
            }
        }
        if index < resolve_len {
            match &resolve_targets[index] {
                Some(identity) => entries.push(AttachmentOverlapEntry {
                    location: AttachmentErrorLocation::Color {
                        index,
                        resolve: true,
                    },
                    identity: *identity,
                }),
                None => {}
            }
        }
        index += 1;
    }
}
