//! Owner tests for `src/attachment_overlap.rs`.
//!
//! Expected results are derived from pinned upstream
//! `wgpu-core/src/command/render.rs` `RenderPassInfo::start`:
//! `check_attachment_overlap` (~1545-1585), its color (~1583) and resolve
//! target (~1601) call sites, the `attachment_set` declaration (~1475), and
//! `ColorAttachmentError::SubresourceOverlap` (~818-823). The depth-stencil
//! insertion/participation in
//! [`validate_render_pass_attachment_overlaps`] is a documented port
//! extension (upstream processes depth-stencil first but does not insert it
//! into `attachment_set`); tests pin both that extension and the exact
//! upstream set via [`validate_color_attachment_overlaps`].
//!
//! The test file also documents the identity totalizations: D1/Cube/CubeArray
//! (`unreachable!()` upstream), D3 missing/out-of-range depth slice (upstream
//! would panic on `depth_slice.unwrap()` for resolve targets, and validates
//! the slice before the overlap call for colors), empty/overflowing D2Array
//! layer ranges.

use wgpu_rattle::attachment_overlap::{
    AttachmentIdentity, AttachmentIdentityError, AttachmentOverlapEntry, AttachmentSubresource,
    SubresourceOverlapError, validate_attachment_overlaps,
    validate_color_attachment_overlaps, validate_render_pass_attachment_overlaps,
};
use wgpu_rattle::extent::{Extent3d, TextureDimension, TextureViewDimension};
use wgpu_rattle::flags::{Features, TextureFormatFeatureFlags, TextureUsages};
use wgpu_rattle::format::{TextureAspect, TextureFormat, TextureFormatFeatures};
use wgpu_rattle::pass::AttachmentErrorLocation;
use wgpu_rattle::texture::TextureDescriptor;
use wgpu_rattle::view::{
    ImageSubresourceRange, TextureViewDescriptor, TextureViewValidationContext,
    validate_texture_view,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const D2: TextureViewDimension = TextureViewDimension::D2;
const D2_ARRAY: TextureViewDimension = TextureViewDimension::D2Array;
const D3: TextureViewDimension = TextureViewDimension::D3;

fn color(index: usize) -> AttachmentErrorLocation {
    AttachmentErrorLocation::Color {
        index,
        resolve: false,
    }
}

fn resolve(index: usize) -> AttachmentErrorLocation {
    AttachmentErrorLocation::Color {
        index,
        resolve: true,
    }
}

fn depth() -> AttachmentErrorLocation {
    AttachmentErrorLocation::Depth
}

fn entry(
    location: AttachmentErrorLocation,
    identity: AttachmentIdentity,
) -> AttachmentOverlapEntry {
    AttachmentOverlapEntry {
        location,
        identity,
    }
}

fn key(
    texture_id: u64,
    mip_level: u32,
    depth_or_array_layer: u32,
) -> AttachmentSubresource {
    AttachmentSubresource {
        texture_id,
        mip_level,
        depth_or_array_layer,
    }
}

fn overlap(
    texture_id: u64,
    mip_level: u32,
    depth_or_array_layer: u32,
    location: AttachmentErrorLocation,
    first_location: AttachmentErrorLocation,
) -> SubresourceOverlapError {
    SubresourceOverlapError::SubresourceOverlap {
        texture_id,
        mip_level,
        depth_or_array_layer,
        location,
        first_location,
    }
}

fn invalid(
    location: AttachmentErrorLocation,
    error: AttachmentIdentityError,
) -> SubresourceOverlapError {
    SubresourceOverlapError::InvalidIdentity { location, error }
}

/// Validate a pair of color/resolve arrays with the color-only helper.
fn color_only(
    colors: Vec<Option<AttachmentIdentity>>,
    resolves: Vec<Option<AttachmentIdentity>>,
) -> Result<(), SubresourceOverlapError> {
    validate_color_attachment_overlaps(&colors, &resolves)
}

/// Validate colors/resolves/depth with the full render-pass helper.
fn render_pass(
    colors: Vec<Option<AttachmentIdentity>>,
    resolves: Vec<Option<AttachmentIdentity>>,
    depth_stencil: Option<AttachmentIdentity>,
) -> Result<(), SubresourceOverlapError> {
    validate_render_pass_attachment_overlaps(&colors, &resolves, depth_stencil)
}

// ---------------------------------------------------------------------------
// Identity constructors and slice enumeration
// ---------------------------------------------------------------------------

#[test]
fn d2_constructor_and_enumeration() {
    let identity = AttachmentIdentity::d2(7, 2, 3);
    assert_eq!(
        identity,
        AttachmentIdentity {
            texture_id: 7,
            dimension: D2,
            base_mip_level: 2,
            base_array_layer: 3,
            array_layer_count: 1,
            mip_depth_or_array_layers: 1,
            depth_slice: None,
        }
    );
    assert_eq!(identity.subresources(), Ok(vec![key(7, 2, 3)]));
}

#[test]
fn d2_ignores_array_layer_count_and_depth_slice() {
    // Upstream's D2 branch inserts only `base_array_layer`; the view selector
    // of a D2 view is one layer and `depth_slice` is ignored (the pass
    // validator rejects `UnneededDepthSlice` before the overlap call).
    let mut identity = AttachmentIdentity::d2(7, 2, 3);
    identity.array_layer_count = 5;
    identity.depth_slice = Some(4);
    assert_eq!(identity.subresources(), Ok(vec![key(7, 2, 3)]));
}

#[test]
fn d2_array_constructor_and_ascending_enumeration() {
    let identity = AttachmentIdentity::d2_array(9, 1, 2, 3);
    assert_eq!(
        identity,
        AttachmentIdentity {
            texture_id: 9,
            dimension: D2_ARRAY,
            base_mip_level: 1,
            base_array_layer: 2,
            array_layer_count: 3,
            mip_depth_or_array_layers: 3,
            depth_slice: None,
        }
    );
    assert_eq!(
        identity.subresources(),
        Ok(vec![key(9, 1, 2), key(9, 1, 3), key(9, 1, 4)])
    );
}

#[test]
fn d2_array_ignores_depth_slice() {
    let mut identity = AttachmentIdentity::d2_array(9, 1, 2, 2);
    identity.depth_slice = Some(1);
    assert_eq!(
        identity.subresources(),
        Ok(vec![key(9, 1, 2), key(9, 1, 3)])
    );
}

#[test]
fn d2_array_single_layer_is_the_base_layer() {
    let identity = AttachmentIdentity::d2_array(4, 3, 5, 1);
    assert_eq!(identity.subresources(), Ok(vec![key(4, 3, 5)]));
}

#[test]
fn d2_array_zero_layer_count_is_totalized() {
    assert_eq!(
        AttachmentIdentity::d2_array(1, 0, 0, 0).subresources(),
        Err(AttachmentIdentityError::EmptyArrayLayerRange { texture_id: 1 })
    );
    assert_eq!(
        AttachmentIdentity::d2_array(2, 4, 7, 0).subresources(),
        Err(AttachmentIdentityError::EmptyArrayLayerRange { texture_id: 2 })
    );
}

#[test]
fn d2_array_layer_range_overflow_is_totalized() {
    assert_eq!(
        AttachmentIdentity::d2_array(1, 0, u32::MAX, 2).subresources(),
        Err(AttachmentIdentityError::ArrayLayerRangeOverflow {
            texture_id: 1,
            base_array_layer: u32::MAX,
            array_layer_count: 2,
        })
    );
    // `u32::MAX + 1` does not fit in u32 even though only one layer is
    // selected; upstream's exclusive range end would overflow.
    assert_eq!(
        AttachmentIdentity::d2_array(1, 0, u32::MAX, 1).subresources(),
        Err(AttachmentIdentityError::ArrayLayerRangeOverflow {
            texture_id: 1,
            base_array_layer: u32::MAX,
            array_layer_count: 1,
        })
    );
    // The largest representable one-layer range is still accepted.
    assert_eq!(
        AttachmentIdentity::d2_array(1, 0, u32::MAX - 1, 1).subresources(),
        Ok(vec![key(1, 0, u32::MAX - 1)])
    );
    // ... and it cannot be followed by another layer.
    assert_eq!(
        AttachmentIdentity::d2_array(1, 0, u32::MAX - 1, 2).subresources(),
        Err(AttachmentIdentityError::ArrayLayerRangeOverflow {
            texture_id: 1,
            base_array_layer: u32::MAX - 1,
            array_layer_count: 2,
        })
    );
}

#[test]
fn d3_constructor_and_enumeration() {
    let identity = AttachmentIdentity::d3(5, 1, 2, 8);
    assert_eq!(
        identity,
        AttachmentIdentity {
            texture_id: 5,
            dimension: D3,
            base_mip_level: 1,
            base_array_layer: 0,
            array_layer_count: 1,
            mip_depth_or_array_layers: 8,
            depth_slice: Some(2),
        }
    );
    assert_eq!(identity.subresources(), Ok(vec![key(5, 1, 2)]));
}

#[test]
fn d3_ignores_base_array_layer_and_array_layer_count() {
    let mut identity = AttachmentIdentity::d3(5, 1, 2, 4);
    identity.base_array_layer = 9;
    identity.array_layer_count = 9;
    assert_eq!(identity.subresources(), Ok(vec![key(5, 1, 2)]));
}

#[test]
fn d3_missing_depth_slice_is_totalized() {
    let mut identity = AttachmentIdentity::d3(5, 1, 2, 8);
    identity.depth_slice = None;
    assert_eq!(
        identity.subresources(),
        Err(AttachmentIdentityError::MissingDepthSlice { texture_id: 5 })
    );
}

#[test]
fn d3_depth_slice_limit_boundaries() {
    // Last valid slice.
    assert_eq!(
        AttachmentIdentity::d3(5, 3, 7, 8).subresources(),
        Ok(vec![key(5, 3, 7)])
    );
    // Exactly at the limit.
    assert_eq!(
        AttachmentIdentity::d3(5, 3, 8, 8).subresources(),
        Err(AttachmentIdentityError::DepthSliceLimit {
            texture_id: 5,
            mip_level: 3,
            given: 8,
            limit: 8,
        })
    );
    // Above the limit.
    assert_eq!(
        AttachmentIdentity::d3(5, 3, 9, 8).subresources(),
        Err(AttachmentIdentityError::DepthSliceLimit {
            texture_id: 5,
            mip_level: 3,
            given: 9,
            limit: 8,
        })
    );
    // A zero depth limit has no valid slice.
    assert_eq!(
        AttachmentIdentity::d3(5, 0, 0, 0).subresources(),
        Err(AttachmentIdentityError::DepthSliceLimit {
            texture_id: 5,
            mip_level: 0,
            given: 0,
            limit: 0,
        })
    );
}

#[test]
fn unsupported_view_dimensions_are_totalized() {
    // Upstream's `check_attachment_overlap` ends in `_ => unreachable!()`;
    // such views are not renderable and fail `render_extent` before the
    // overlap call. The identity helper reports an error instead.
    for dimension in [
        TextureViewDimension::D1,
        TextureViewDimension::Cube,
        TextureViewDimension::CubeArray,
    ] {
        let mut identity = AttachmentIdentity::d2(3, 0, 0);
        identity.dimension = dimension;
        assert_eq!(
            identity.subresources(),
            Err(AttachmentIdentityError::UnsupportedDimension {
                texture_id: 3,
                dimension,
            })
        );
    }
}

#[test]
fn unsupported_dimension_is_reported_even_with_a_depth_slice() {
    let mut identity = AttachmentIdentity::d3(3, 4, 1, 8);
    identity.dimension = TextureViewDimension::Cube;
    assert_eq!(
        identity.subresources(),
        Err(AttachmentIdentityError::UnsupportedDimension {
            texture_id: 3,
            dimension: TextureViewDimension::Cube,
        })
    );
}

// ---------------------------------------------------------------------------
// Core validator: D2, D2Array, cross-dimension
// ---------------------------------------------------------------------------

#[test]
fn duplicate_d2_layer_reports_full_payload() {
    let entries = [
        entry(color(0), AttachmentIdentity::d2(7, 2, 1)),
        entry(color(1), AttachmentIdentity::d2(7, 2, 1)),
    ];
    assert_eq!(
        validate_attachment_overlaps(&entries),
        Err(overlap(7, 2, 1, color(1), color(0)))
    );
}

#[test]
fn d2_distinct_layers_same_mip_are_accepted() {
    // Upstream's D2 branch keys on base_array_layer, so two D2 views with
    // different base layers do not collide.
    let entries = [
        entry(color(0), AttachmentIdentity::d2(7, 0, 0)),
        entry(color(1), AttachmentIdentity::d2(7, 0, 1)),
        entry(color(2), AttachmentIdentity::d2(7, 0, 7)),
        entry(color(3), AttachmentIdentity::d2(7, 0, 2)),
    ];
    assert_eq!(validate_attachment_overlaps(&entries), Ok(()));
}

#[test]
fn d2_duplicate_nonzero_base_layer_reports_that_layer() {
    let entries = [
        entry(color(0), AttachmentIdentity::d2(7, 0, 0)),
        entry(color(1), AttachmentIdentity::d2(7, 0, 7)),
        entry(color(2), AttachmentIdentity::d2(7, 0, 7)),
    ];
    assert_eq!(
        validate_attachment_overlaps(&entries),
        Err(overlap(7, 0, 7, color(2), color(1)))
    );
}

#[test]
fn d2_same_layer_different_mips_are_accepted() {
    let entries = [
        entry(color(0), AttachmentIdentity::d2(7, 0, 0)),
        entry(color(1), AttachmentIdentity::d2(7, 1, 0)),
        entry(color(2), AttachmentIdentity::d2(7, 2, 0)),
    ];
    assert_eq!(validate_attachment_overlaps(&entries), Ok(()));
}

#[test]
fn d2_same_subresource_on_different_textures_is_accepted() {
    let entries = [
        entry(color(0), AttachmentIdentity::d2(1, 0, 0)),
        entry(color(1), AttachmentIdentity::d2(2, 0, 0)),
        entry(color(2), AttachmentIdentity::d2(3, 0, 0)),
    ];
    assert_eq!(validate_attachment_overlaps(&entries), Ok(()));
}

#[test]
fn d2_array_overlapping_ranges_report_first_colliding_layer() {
    // A = layers 0,1,2; B = layers 1,2. B's ascending enumeration hits 1
    // first, so the payload must name layer 1 (not 2).
    let entries = [
        entry(color(0), AttachmentIdentity::d2_array(4, 0, 0, 3)),
        entry(color(1), AttachmentIdentity::d2_array(4, 0, 1, 2)),
    ];
    assert_eq!(
        validate_attachment_overlaps(&entries),
        Err(overlap(4, 0, 1, color(1), color(0)))
    );
}

#[test]
fn d2_array_identical_views_report_the_base_layer() {
    let entries = [
        entry(color(0), AttachmentIdentity::d2_array(4, 2, 3, 4)),
        entry(color(1), AttachmentIdentity::d2_array(4, 2, 3, 4)),
    ];
    assert_eq!(
        validate_attachment_overlaps(&entries),
        Err(overlap(4, 2, 3, color(1), color(0)))
    );
}

#[test]
fn d2_array_disjoint_ranges_are_accepted() {
    let entries = [
        entry(color(0), AttachmentIdentity::d2_array(4, 0, 0, 2)), // 0,1
        entry(color(1), AttachmentIdentity::d2_array(4, 0, 2, 2)), // 2,3
        entry(color(2), AttachmentIdentity::d2_array(4, 0, 4, 1)), // 4
    ];
    assert_eq!(validate_attachment_overlaps(&entries), Ok(()));
}

#[test]
fn d2_array_different_mips_are_accepted() {
    let entries = [
        entry(color(0), AttachmentIdentity::d2_array(4, 0, 0, 3)),
        entry(color(1), AttachmentIdentity::d2_array(4, 1, 0, 3)),
        entry(color(2), AttachmentIdentity::d2_array(4, 2, 1, 2)),
    ];
    assert_eq!(validate_attachment_overlaps(&entries), Ok(()));
}

#[test]
fn d2_array_same_layers_on_different_textures_are_accepted() {
    let entries = [
        entry(color(0), AttachmentIdentity::d2_array(1, 0, 0, 4)),
        entry(color(1), AttachmentIdentity::d2_array(2, 0, 0, 4)),
    ];
    assert_eq!(validate_attachment_overlaps(&entries), Ok(()));
}

#[test]
fn d2_and_d2_array_share_the_layer_key_space() {
    // D2Array first (layers 0,1), D2 base layer 1 second.
    let entries = [
        entry(color(0), AttachmentIdentity::d2_array(4, 0, 0, 2)),
        entry(color(1), AttachmentIdentity::d2(4, 0, 1)),
    ];
    assert_eq!(
        validate_attachment_overlaps(&entries),
        Err(overlap(4, 0, 1, color(1), color(0)))
    );

    // D2 base layer 3 first, D2Array 2..5 second: layer 3 is B's first
    // collision after layer 2 is inserted.
    let entries = [
        entry(color(0), AttachmentIdentity::d2(4, 0, 3)),
        entry(color(1), AttachmentIdentity::d2_array(4, 0, 2, 3)),
    ];
    assert_eq!(
        validate_attachment_overlaps(&entries),
        Err(overlap(4, 0, 3, color(1), color(0)))
    );
}

#[test]
fn d2_and_d2_array_disjoint_layers_are_accepted() {
    let entries = [
        entry(color(0), AttachmentIdentity::d2(4, 0, 0)),
        entry(color(1), AttachmentIdentity::d2_array(4, 0, 1, 3)),
    ];
    assert_eq!(validate_attachment_overlaps(&entries), Ok(()));
}

#[test]
fn generic_entries_support_arbitrary_locations_and_textures() {
    let entries = [
        entry(depth(), AttachmentIdentity::d2_array(1, 0, 1, 2)), // 1,2
        entry(color(0), AttachmentIdentity::d2(2, 0, 0)),
        entry(resolve(0), AttachmentIdentity::d2_array(1, 0, 2, 2)), // 2,3 -> 2 collides
    ];
    assert_eq!(
        validate_attachment_overlaps(&entries),
        Err(overlap(1, 0, 2, resolve(0), depth()))
    );
}

#[test]
fn entry_order_controls_location_and_first_location() {
    let a = AttachmentIdentity::d2(8, 1, 1);
    let b = AttachmentIdentity::d2(8, 1, 1);

    let ab = [entry(color(0), a), entry(color(1), b)];
    assert_eq!(
        validate_attachment_overlaps(&ab),
        Err(overlap(8, 1, 1, color(1), color(0)))
    );

    let ba = [entry(color(1), b), entry(color(0), a)];
    assert_eq!(
        validate_attachment_overlaps(&ba),
        Err(overlap(8, 1, 1, color(0), color(1)))
    );
}

#[test]
fn entry_order_controls_first_collision_for_overlapping_ranges() {
    // 0..2 then 1..3: layer 1 is the first B slice colliding with A.
    let forward = [
        entry(color(0), AttachmentIdentity::d2_array(8, 0, 0, 2)),
        entry(color(1), AttachmentIdentity::d2_array(8, 0, 1, 2)),
    ];
    assert_eq!(
        validate_attachment_overlaps(&forward),
        Err(overlap(8, 0, 1, color(1), color(0)))
    );

    // 1..3 then 0..2: B's layer 0 is new and its layer 1 collides with A's
    // layer 1, so the reported layer is still 1 but the locations swap.
    let backward = [
        entry(color(0), AttachmentIdentity::d2_array(8, 0, 1, 2)),
        entry(color(1), AttachmentIdentity::d2_array(8, 0, 0, 2)),
    ];
    assert_eq!(
        validate_attachment_overlaps(&backward),
        Err(overlap(8, 0, 1, color(1), color(0)))
    );

    // Reversing the entry locations as well moves both locations.
    let swapped = [
        entry(color(1), AttachmentIdentity::d2_array(8, 0, 1, 2)),
        entry(color(0), AttachmentIdentity::d2_array(8, 0, 0, 2)),
    ];
    assert_eq!(
        validate_attachment_overlaps(&swapped),
        Err(overlap(8, 0, 1, color(0), color(1)))
    );
}

// ---------------------------------------------------------------------------
// Core validator: D3 and cross-dimension
// ---------------------------------------------------------------------------

#[test]
fn d3_same_slice_is_rejected_with_full_payload() {
    let entries = [
        entry(color(0), AttachmentIdentity::d3(5, 1, 2, 4)),
        entry(color(1), AttachmentIdentity::d3(5, 1, 2, 4)),
    ];
    assert_eq!(
        validate_attachment_overlaps(&entries),
        Err(overlap(5, 1, 2, color(1), color(0)))
    );
}

#[test]
fn d3_same_slice_different_mips_are_accepted() {
    let entries = [
        entry(color(0), AttachmentIdentity::d3(5, 0, 1, 8)),
        entry(color(1), AttachmentIdentity::d3(5, 1, 1, 4)),
    ];
    assert_eq!(validate_attachment_overlaps(&entries), Ok(()));
}

#[test]
fn d3_same_slice_on_different_textures_is_accepted() {
    let entries = [
        entry(color(0), AttachmentIdentity::d3(5, 0, 1, 4)),
        entry(color(1), AttachmentIdentity::d3(6, 0, 1, 4)),
    ];
    assert_eq!(validate_attachment_overlaps(&entries), Ok(()));
}

#[test]
fn d3_distinct_depth_slices_are_accepted() {
    let entries = [
        entry(color(0), AttachmentIdentity::d3(5, 0, 0, 4)),
        entry(color(1), AttachmentIdentity::d3(5, 0, 1, 4)),
        entry(color(2), AttachmentIdentity::d3(5, 0, 2, 4)),
        entry(color(3), AttachmentIdentity::d3(5, 0, 3, 4)),
    ];
    assert_eq!(validate_attachment_overlaps(&entries), Ok(()));
}

#[test]
fn d3_slices_and_d2_array_layers_share_the_key_space() {
    // D3 slice 1 first, D2Array layers 0..3 second -> layer 1 collides.
    let d3_first = [
        entry(color(0), AttachmentIdentity::d3(5, 1, 1, 4)),
        entry(color(1), AttachmentIdentity::d2_array(5, 1, 0, 3)),
    ];
    assert_eq!(
        validate_attachment_overlaps(&d3_first),
        Err(overlap(5, 1, 1, color(1), color(0)))
    );

    // D2Array layers 0..3 first, D3 slice 2 second -> slice 2 collides.
    let array_first = [
        entry(color(0), AttachmentIdentity::d2_array(5, 1, 0, 3)),
        entry(color(1), AttachmentIdentity::d3(5, 1, 2, 4)),
    ];
    assert_eq!(
        validate_attachment_overlaps(&array_first),
        Err(overlap(5, 1, 2, color(1), color(0)))
    );

    // D3 slice 3 and D2Array layers 0..3 (0,1,2) are disjoint.
    let disjoint = [
        entry(color(0), AttachmentIdentity::d3(5, 1, 3, 4)),
        entry(color(1), AttachmentIdentity::d2_array(5, 1, 0, 3)),
    ];
    assert_eq!(validate_attachment_overlaps(&disjoint), Ok(()));
}

#[test]
fn d3_slices_and_d2_base_layers_share_the_key_space() {
    let d2_first = [
        entry(color(0), AttachmentIdentity::d2(5, 2, 2)),
        entry(color(1), AttachmentIdentity::d3(5, 2, 2, 8)),
    ];
    assert_eq!(
        validate_attachment_overlaps(&d2_first),
        Err(overlap(5, 2, 2, color(1), color(0)))
    );

    let d3_first = [
        entry(color(0), AttachmentIdentity::d3(5, 2, 0, 8)),
        entry(color(1), AttachmentIdentity::d2(5, 2, 0)),
    ];
    assert_eq!(
        validate_attachment_overlaps(&d3_first),
        Err(overlap(5, 2, 0, color(1), color(0)))
    );

    // D2 layer 0 and D3 slice 1 at the same mip are disjoint.
    let disjoint = [
        entry(color(0), AttachmentIdentity::d2(5, 2, 0)),
        entry(color(1), AttachmentIdentity::d3(5, 2, 1, 8)),
    ];
    assert_eq!(validate_attachment_overlaps(&disjoint), Ok(()));
}

// ---------------------------------------------------------------------------
// Core validator: invalid identities
// ---------------------------------------------------------------------------

#[test]
fn invalid_identity_is_reported_with_its_location() {
    let mut missing_slice = AttachmentIdentity::d3(5, 0, 0, 4);
    missing_slice.depth_slice = None;
    let entries = [
        entry(color(0), AttachmentIdentity::d2(1, 0, 0)),
        entry(color(1), missing_slice),
    ];
    assert_eq!(
        validate_attachment_overlaps(&entries),
        Err(invalid(
            color(1),
            AttachmentIdentityError::MissingDepthSlice { texture_id: 5 }
        ))
    );
}

#[test]
fn out_of_range_depth_slice_is_reported_with_its_location() {
    let entries = [
        entry(color(0), AttachmentIdentity::d3(7, 1, 4, 4)),
        entry(color(1), AttachmentIdentity::d2(8, 0, 0)),
    ];
    assert_eq!(
        validate_attachment_overlaps(&entries),
        Err(invalid(
            color(0),
            AttachmentIdentityError::DepthSliceLimit {
                texture_id: 7,
                mip_level: 1,
                given: 4,
                limit: 4,
            }
        ))
    );
}

#[test]
fn invalid_identity_is_reported_before_a_later_overlap() {
    let mut missing_slice = AttachmentIdentity::d3(5, 0, 0, 4);
    missing_slice.depth_slice = None;
    let entries = [
        entry(color(0), AttachmentIdentity::d2(1, 0, 0)),
        entry(color(1), missing_slice),
        entry(color(2), AttachmentIdentity::d2(1, 0, 0)), // would overlap slot 0
    ];
    assert_eq!(
        validate_attachment_overlaps(&entries),
        Err(invalid(
            color(1),
            AttachmentIdentityError::MissingDepthSlice { texture_id: 5 }
        ))
    );
}

#[test]
fn invalid_identity_wins_over_its_own_would_be_keys() {
    // The identity is enumerated (and rejected) before any keys are inserted;
    // a valid earlier entry selecting the same underlying texture does not
    // turn the invalid identity error into an overlap error.
    let mut missing_slice = AttachmentIdentity::d3(1, 0, 0, 4);
    missing_slice.depth_slice = None;
    let entries = [
        entry(color(0), AttachmentIdentity::d2(1, 0, 0)),
        entry(color(1), missing_slice),
    ];
    assert_eq!(
        validate_attachment_overlaps(&entries),
        Err(invalid(
            color(1),
            AttachmentIdentityError::MissingDepthSlice { texture_id: 1 }
        ))
    );
}

#[test]
fn empty_array_range_and_unsupported_dimension_are_reported_with_location() {
    let entries = [
        entry(color(0), AttachmentIdentity::d2_array(1, 0, 0, 0)),
        entry(color(1), AttachmentIdentity::d2(2, 0, 0)),
    ];
    assert_eq!(
        validate_attachment_overlaps(&entries),
        Err(invalid(
            color(0),
            AttachmentIdentityError::EmptyArrayLayerRange { texture_id: 1 }
        ))
    );

    let mut cube = AttachmentIdentity::d2(3, 0, 0);
    cube.dimension = TextureViewDimension::Cube;
    let entries = [entry(resolve(2), cube)];
    assert_eq!(
        validate_attachment_overlaps(&entries),
        Err(invalid(
            resolve(2),
            AttachmentIdentityError::UnsupportedDimension {
                texture_id: 3,
                dimension: TextureViewDimension::Cube,
            }
        ))
    );
}

// ---------------------------------------------------------------------------
// Color/resolve convenience: exact upstream overlap set and order
// ---------------------------------------------------------------------------

#[test]
fn color_only_rejects_duplicate_color_attachments() {
    let t = AttachmentIdentity::d2(7, 2, 1);
    assert_eq!(
        color_only(vec![Some(t), Some(t)], vec![None, None]),
        Err(overlap(7, 2, 1, color(1), color(0)))
    );
}

#[test]
fn color_only_none_slots_still_count_for_slot_indices() {
    let t = AttachmentIdentity::d2(4, 0, 0);
    assert_eq!(
        color_only(
            vec![Some(t), None, Some(t)],
            vec![None, None, None]
        ),
        Err(overlap(4, 0, 0, color(2), color(0)))
    );
}

#[test]
fn color_only_rejects_color_resolve_alias() {
    // Upstream checks the resolve target against the color view that was
    // inserted immediately before it.
    let t = AttachmentIdentity::d2(9, 2, 1);
    assert_eq!(
        color_only(vec![Some(t)], vec![Some(t)]),
        Err(overlap(9, 2, 1, resolve(0), color(0)))
    );
}

#[test]
fn color_only_resolve_is_checked_before_the_next_color() {
    // Slot 0: color t1, resolve t2. Slot 1: color t2 -> the resolve target of
    // slot 0 was inserted before slot 1's color view.
    let t1 = AttachmentIdentity::d2(1, 0, 0);
    let t2 = AttachmentIdentity::d2(2, 0, 0);
    assert_eq!(
        color_only(vec![Some(t1), Some(t2)], vec![Some(t2), None]),
        Err(overlap(2, 0, 0, color(1), resolve(0)))
    );
    // With the resolve target on a distinct texture the pass is accepted.
    let t3 = AttachmentIdentity::d2(3, 0, 0);
    assert_eq!(
        color_only(vec![Some(t1), Some(t2)], vec![Some(t3), None]),
        Ok(())
    );
}

#[test]
fn color_only_resolve_targets_can_alias_each_other() {
    let t = AttachmentIdentity::d2(6, 1, 0);
    let c0 = AttachmentIdentity::d2(1, 0, 0);
    let c1 = AttachmentIdentity::d2(2, 0, 0);
    assert_eq!(
        color_only(vec![Some(c0), Some(c1)], vec![Some(t), Some(t)]),
        Err(overlap(6, 1, 0, resolve(1), resolve(0)))
    );
}

#[test]
fn color_only_resolve_array_partial_overlap_reports_the_layer() {
    // Color covers layers 0..2, resolve covers 1..3 -> layer 1 collides.
    let color_view = AttachmentIdentity::d2_array(3, 0, 0, 2);
    let resolve_view = AttachmentIdentity::d2_array(3, 0, 1, 2);
    assert_eq!(
        color_only(vec![Some(color_view)], vec![Some(resolve_view)]),
        Err(overlap(3, 0, 1, resolve(0), color(0)))
    );
}

#[test]
fn color_only_disjoint_resolve_array_layers_are_accepted() {
    let color_view = AttachmentIdentity::d2_array(3, 0, 0, 2);
    let resolve_view = AttachmentIdentity::d2_array(3, 0, 2, 2);
    assert_eq!(
        color_only(vec![Some(color_view)], vec![Some(resolve_view)]),
        Ok(())
    );
}

#[test]
fn color_only_resolve_target_at_a_none_color_slot_is_still_visited() {
    // Not expressible with RenderPassDescriptor (a resolve target only exists
    // inside a Some color attachment). The port visits any Some entry at its
    // slot, so it cannot silently hide an alias.
    let t = AttachmentIdentity::d2(4, 0, 0);
    assert_eq!(
        color_only(
            vec![None, None, None, None],
            vec![None, None, Some(t), Some(t)]
        ),
        Err(overlap(4, 0, 0, resolve(3), resolve(2)))
    );
}

#[test]
fn color_only_resolve_target_beyond_the_color_slice_is_still_visited() {
    let t = AttachmentIdentity::d2(4, 0, 0);
    assert_eq!(
        color_only(vec![Some(t)], vec![None, Some(t)]),
        Err(overlap(4, 0, 0, resolve(1), color(0)))
    );
}

#[test]
fn color_only_rejects_cross_dimension_alias_between_color_and_resolve() {
    let color_view = AttachmentIdentity::d2_array(5, 1, 0, 3); // layers 0,1,2
    let resolve_view = AttachmentIdentity::d3(5, 1, 2, 8); // depth slice 2
    assert_eq!(
        color_only(vec![Some(color_view)], vec![Some(resolve_view)]),
        Err(overlap(5, 1, 2, resolve(0), color(0)))
    );
}

#[test]
fn color_only_d3_color_and_resolve_use_the_resolve_identity_depth_slice() {
    // Port extension for totalizing upstream's resolve call, which passes
    // `None` to `check_attachment_overlap` and would panic on a D3 resolve
    // view. When the resolve identity supplies a slice, it is used like any
    // other D3 identity; `None` is totalized as MissingDepthSlice below.
    let t = AttachmentIdentity::d3(1, 0, 2, 4);
    assert_eq!(
        color_only(vec![Some(t)], vec![Some(t)]),
        Err(overlap(1, 0, 2, resolve(0), color(0)))
    );
}

#[test]
fn color_only_d3_resolve_without_depth_slice_is_totalized() {
    // Upstream passes `None` here and panics on `depth_slice.unwrap()`
    // (`render.rs:1601` + ~1580); the port returns an error.
    let color_view = AttachmentIdentity::d3(1, 0, 0, 4);
    let mut resolve_view = AttachmentIdentity::d3(2, 0, 0, 4);
    resolve_view.depth_slice = None;
    assert_eq!(
        color_only(vec![Some(color_view)], vec![Some(resolve_view)]),
        Err(invalid(
            resolve(0),
            AttachmentIdentityError::MissingDepthSlice { texture_id: 2 }
        ))
    );
}

#[test]
fn color_only_d3_resolve_out_of_range_is_totalized() {
    let color_view = AttachmentIdentity::d3(1, 1, 0, 4);
    let resolve_view = AttachmentIdentity::d3(2, 1, 4, 4);
    assert_eq!(
        color_only(vec![Some(color_view)], vec![Some(resolve_view)]),
        Err(invalid(
            resolve(0),
            AttachmentIdentityError::DepthSliceLimit {
                texture_id: 2,
                mip_level: 1,
                given: 4,
                limit: 4,
            }
        ))
    );
}

#[test]
fn color_only_accepts_a_full_pass_with_distinct_subresources() {
    let c0 = AttachmentIdentity::d2(1, 0, 0);
    let r0 = AttachmentIdentity::d2(2, 0, 0);
    let c1 = AttachmentIdentity::d2_array(1, 0, 1, 2); // layers 1,2
    let r1 = AttachmentIdentity::d3(3, 0, 1, 4);
    let c2 = AttachmentIdentity::d2_array(2, 1, 0, 4); // different mip
    assert_eq!(
        color_only(
            vec![Some(c0), Some(c1), Some(c2), None],
            vec![Some(r0), Some(r1), None, None]
        ),
        Ok(())
    );
}

#[test]
fn color_only_empty_and_all_none_passes_are_accepted() {
    assert_eq!(color_only(vec![], vec![]), Ok(()));
    assert_eq!(
        color_only(vec![None, None], vec![None, None, None]),
        Ok(())
    );
}

// ---------------------------------------------------------------------------
// Render-pass convenience (upstream order + depth-stencil extension)
// ---------------------------------------------------------------------------

#[test]
fn render_pass_rejects_color_aliasing_depth_stencil() {
    // Port extension: upstream never inserts the depth-stencil view into
    // `attachment_set`. The color-only helper (exact upstream set) accepts;
    // the render-pass helper rejects with the color location.
    let t = AttachmentIdentity::d2(1, 0, 0);
    assert_eq!(
        render_pass(vec![Some(t)], vec![None], Some(t)),
        Err(overlap(1, 0, 0, color(0), depth()))
    );
    assert_eq!(color_only(vec![Some(t)], vec![None]), Ok(()));
}

#[test]
fn render_pass_rejects_color_array_aliasing_depth_stencil_base_layer() {
    let t = AttachmentIdentity::d2_array(5, 0, 0, 3); // 0,1,2
    let color_view = AttachmentIdentity::d2_array(5, 0, 1, 2); // 1,2
    assert_eq!(
        render_pass(vec![Some(color_view)], vec![None], Some(t)),
        Err(overlap(5, 0, 1, color(0), depth()))
    );
}

#[test]
fn render_pass_rejects_resolve_aliasing_depth_stencil() {
    let t = AttachmentIdentity::d3(2, 0, 1, 4);
    let color_view = AttachmentIdentity::d2(3, 0, 0);
    assert_eq!(
        render_pass(vec![Some(color_view)], vec![Some(t)], Some(t)),
        Err(overlap(2, 0, 1, resolve(0), depth()))
    );
    // Exact upstream set: resolve vs color/resolve only, so depth is ignored.
    assert_eq!(
        color_only(vec![Some(color_view)], vec![Some(t)]),
        Ok(())
    );
}

#[test]
fn render_pass_depth_stencil_is_visited_before_colors() {
    // Depth D2Array covers layers 0,1,2. Color slot 0 is a different texture;
    // color slot 1 covers layers 1,2 of the depth texture. Depth is visited
    // first, so it is `first_location` and the reported collision is layer 1.
    let depth_view = AttachmentIdentity::d2_array(5, 0, 0, 3);
    let color0 = AttachmentIdentity::d2(6, 0, 0);
    let color1 = AttachmentIdentity::d2_array(5, 0, 1, 2);
    assert_eq!(
        render_pass(
            vec![Some(color0), Some(color1)],
            vec![None, None],
            Some(depth_view)
        ),
        Err(overlap(5, 0, 1, color(1), depth()))
    );
}

#[test]
fn render_pass_resolve_is_visited_before_the_next_color_and_after_depth() {
    // Depth t1 layer 0. Slot 0: color t2, resolve t1 layer 0 -> resolve
    // collides with depth before slot 1 is considered.
    let depth_view = AttachmentIdentity::d2(1, 0, 0);
    let color0 = AttachmentIdentity::d2(2, 0, 0);
    let resolve0 = AttachmentIdentity::d2(1, 0, 0);
    let color1 = AttachmentIdentity::d2(3, 0, 0);
    assert_eq!(
        render_pass(
            vec![Some(color0), Some(color1)],
            vec![Some(resolve0), None],
            Some(depth_view)
        ),
        Err(overlap(1, 0, 0, resolve(0), depth()))
    );

    // Without the depth-stencil attachment, the same resolve colliding with
    // color0 is reported at resolve(0) with color(0) as first_location.
    let resolve0_alias = AttachmentIdentity::d2(2, 0, 0);
    assert_eq!(
        render_pass(
            vec![Some(color0), Some(color1)],
            vec![Some(resolve0_alias), None],
            None
        ),
        Err(overlap(2, 0, 0, resolve(0), color(0)))
    );
}

#[test]
fn render_pass_accepts_disjoint_depth_color_resolve_attachments() {
    let depth_view = AttachmentIdentity::d2_array(1, 0, 1, 2); // layers 1,2
    let color0 = AttachmentIdentity::d2_array(1, 0, 0, 1); // layer 0
    let resolve0 = AttachmentIdentity::d2_array(2, 0, 0, 2); // other texture
    let color1 = AttachmentIdentity::d2_array(1, 0, 3, 2); // layers 3,4
    assert_eq!(
        render_pass(
            vec![Some(color0), Some(color1)],
            vec![Some(resolve0), None],
            Some(depth_view)
        ),
        Ok(())
    );
}

#[test]
fn render_pass_accepts_depth_and_color_on_different_d2_layers_of_one_texture() {
    // Upstream's D2 branch keys only base_array_layer.
    let depth_view = AttachmentIdentity::d2(1, 0, 1);
    let color_view = AttachmentIdentity::d2(1, 0, 0);
    assert_eq!(
        render_pass(vec![Some(color_view)], vec![None], Some(depth_view)),
        Ok(())
    );
    // Same layer does collide.
    let depth_same = AttachmentIdentity::d2(1, 0, 0);
    assert_eq!(
        render_pass(vec![Some(color_view)], vec![None], Some(depth_same)),
        Err(overlap(1, 0, 0, color(0), depth()))
    );
}

#[test]
fn render_pass_accepts_depth_on_a_different_mip() {
    let depth_view = AttachmentIdentity::d2(1, 1, 0);
    let color_view = AttachmentIdentity::d2(1, 0, 0);
    assert_eq!(
        render_pass(vec![Some(color_view)], vec![None], Some(depth_view)),
        Ok(())
    );
}

#[test]
fn render_pass_only_depth_or_only_one_color_is_accepted() {
    let depth_view = AttachmentIdentity::d2(1, 0, 0);
    assert_eq!(render_pass(vec![], vec![], Some(depth_view)), Ok(()));
    assert_eq!(render_pass(vec![], vec![], None), Ok(()));
    assert_eq!(render_pass(vec![None, None], vec![None], None), Ok(()));
    assert_eq!(
        render_pass(vec![Some(AttachmentIdentity::d2(2, 0, 0))], vec![None], None),
        Ok(())
    );
}

#[test]
fn render_pass_reports_invalid_depth_identity_at_the_depth_location() {
    let mut missing = AttachmentIdentity::d3(2, 0, 0, 4);
    missing.depth_slice = None;
    assert_eq!(
        render_pass(vec![], vec![], Some(missing)),
        Err(invalid(
            depth(),
            AttachmentIdentityError::MissingDepthSlice { texture_id: 2 }
        ))
    );

    let out_of_range = AttachmentIdentity::d3(2, 1, 4, 4);
    assert_eq!(
        render_pass(vec![], vec![], Some(out_of_range)),
        Err(invalid(
            depth(),
            AttachmentIdentityError::DepthSliceLimit {
                texture_id: 2,
                mip_level: 1,
                given: 4,
                limit: 4,
            }
        ))
    );
}

#[test]
fn render_pass_reports_invalid_resolve_identity_at_the_resolve_location() {
    let mut missing = AttachmentIdentity::d3(2, 0, 0, 4);
    missing.depth_slice = None;
    let color_view = AttachmentIdentity::d2(1, 0, 0);
    assert_eq!(
        render_pass(vec![Some(color_view)], vec![Some(missing)], None),
        Err(invalid(
            resolve(0),
            AttachmentIdentityError::MissingDepthSlice { texture_id: 2 }
        ))
    );
}

#[test]
fn render_pass_orders_depth_then_color0_resolve0_color1_resolve1() {
    // A collision is planted at every later step and each earlier step is
    // changed so the expected first error moves forward in traversal order.
    let depth_view = AttachmentIdentity::d2(1, 0, 0);
    let c0 = AttachmentIdentity::d2(2, 0, 0);
    let r0 = AttachmentIdentity::d2(3, 0, 0);
    let c1 = AttachmentIdentity::d2(4, 0, 0);
    let r1 = AttachmentIdentity::d2(5, 0, 0);

    // First: resolve 1 aliases depth -> reported at resolve(1).
    assert_eq!(
        render_pass(
            vec![Some(c0), Some(c1)],
            vec![Some(r0), Some(depth_view)],
            Some(depth_view)
        ),
        Err(overlap(1, 0, 0, resolve(1), depth()))
    );

    // If resolve 1 aliases color 0 instead, it is still reported at
    // resolve(1), with color(0) as first_location.
    assert_eq!(
        render_pass(
            vec![Some(c0), Some(c1)],
            vec![Some(r0), Some(c0)],
            Some(depth_view)
        ),
        Err(overlap(2, 0, 0, resolve(1), color(0)))
    );

    // If color 1 aliases resolve 0, the error moves back to color(1).
    assert_eq!(
        render_pass(
            vec![Some(c0), Some(r0)],
            vec![Some(r0), Some(r1)],
            Some(depth_view)
        ),
        Err(overlap(3, 0, 0, color(1), resolve(0)))
    );

    // If color 0 aliases depth, the error is at color(0) with depth first.
    assert_eq!(
        render_pass(
            vec![Some(depth_view), Some(c1)],
            vec![None, None],
            Some(depth_view)
        ),
        Err(overlap(1, 0, 0, color(0), depth()))
    );

    // All distinct -> Ok.
    assert_eq!(
        render_pass(
            vec![Some(c0), Some(c1)],
            vec![Some(r0), Some(r1)],
            Some(depth_view)
        ),
        Ok(())
    );
}

// ---------------------------------------------------------------------------
// `from_view_info` integration with validated view info
// ---------------------------------------------------------------------------

fn view_context(features: Features) -> TextureViewValidationContext {
    TextureViewValidationContext {
        features,
        format_features: TextureFormatFeatures {
            allowed_usages: TextureUsages::all(),
            flags: TextureFormatFeatureFlags::empty(),
        },
    }
}

fn rgba_texture(
    dimension: TextureDimension,
    extent: Extent3d,
    mip_level_count: u32,
) -> TextureDescriptor {
    TextureDescriptor {
        size: extent,
        mip_level_count,
        sample_count: 1,
        dimension,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT,
        texture_binding_view_dimension: None,
    }
}

#[test]
fn from_view_info_derives_d3_identity_and_mip_depth_limit() {
    let texture = rgba_texture(
        TextureDimension::D3,
        Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 8,
        },
        2,
    );
    let descriptor = TextureViewDescriptor {
        dimension: Some(D3),
        range: ImageSubresourceRange {
            aspect: TextureAspect::All,
            base_mip_level: 1,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(1),
        },
        ..TextureViewDescriptor::default()
    };
    let view = validate_texture_view(&texture, &descriptor, &[], &view_context(Features::empty()))
        .expect("D3 view should validate");

    let identity = AttachmentIdentity::from_view_info(&view, &texture, 11, Some(3))
        .expect("base mip 1 exists in a 2-mip texture");
    assert_eq!(
        identity,
        AttachmentIdentity {
            texture_id: 11,
            dimension: D3,
            base_mip_level: 1,
            base_array_layer: 0,
            array_layer_count: 1,
            // mip 1 of 8 depth slices is 4.
            mip_depth_or_array_layers: 4,
            depth_slice: Some(3),
        }
    );
    assert_eq!(identity.subresources(), Ok(vec![key(11, 1, 3)]));

    // Slice 3 is valid, slice 4 is exactly at the mip-1 limit.
    let at_limit = AttachmentIdentity::from_view_info(&view, &texture, 11, Some(4))
        .expect("base mip 1 exists");
    assert_eq!(
        at_limit.subresources(),
        Err(AttachmentIdentityError::DepthSliceLimit {
            texture_id: 11,
            mip_level: 1,
            given: 4,
            limit: 4,
        })
    );

    // A pair whose base mip does not exist is rejected without panicking:
    // `TextureDescriptor::mip_level_size` returns None.
    let mut short_texture = texture.clone();
    short_texture.mip_level_count = 1;
    assert_eq!(
        AttachmentIdentity::from_view_info(&view, &short_texture, 11, Some(3)),
        None
    );
}

#[test]
fn from_view_info_derives_d2_array_identity() {
    let texture = rgba_texture(
        TextureDimension::D2,
        Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 6,
        },
        3,
    );
    let descriptor = TextureViewDescriptor {
        dimension: Some(D2_ARRAY),
        range: ImageSubresourceRange {
            aspect: TextureAspect::All,
            base_mip_level: 1,
            mip_level_count: Some(1),
            base_array_layer: 2,
            array_layer_count: Some(2),
        },
        ..TextureViewDescriptor::default()
    };
    let view = validate_texture_view(
        &texture,
        &descriptor,
        &[],
        &view_context(Features::MULTIVIEW),
    )
    .expect("D2Array view should validate");

    let identity = AttachmentIdentity::from_view_info(&view, &texture, 21, None)
        .expect("base mip 1 exists");
    assert_eq!(
        identity,
        AttachmentIdentity {
            texture_id: 21,
            dimension: D2_ARRAY,
            base_mip_level: 1,
            base_array_layer: 2,
            array_layer_count: 2,
            // D2 textures keep the full array layer count at every mip; the
            // field is not read for D2Array.
            mip_depth_or_array_layers: 6,
            depth_slice: None,
        }
    );
    assert_eq!(
        identity.subresources(),
        Ok(vec![key(21, 1, 2), key(21, 1, 3)])
    );
}

#[test]
fn from_view_info_identity_participates_in_overlap_validation() {
    let texture = rgba_texture(
        TextureDimension::D2,
        Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        1,
    );
    let descriptor = TextureViewDescriptor::default();
    let view = validate_texture_view(&texture, &descriptor, &[], &view_context(Features::empty()))
        .expect("default D2 view should validate");
    let identity = AttachmentIdentity::from_view_info(&view, &texture, 42, None)
        .expect("base mip 0 exists");

    // The same texture/view used as color and resolve target aliases.
    assert_eq!(
        validate_color_attachment_overlaps(&[Some(identity)], &[Some(identity)]),
        Err(overlap(42, 0, 0, resolve(0), color(0)))
    );
    // A second texture with the same shape does not.
    let other = AttachmentIdentity::from_view_info(&view, &texture, 43, None)
        .expect("base mip 0 exists");
    assert_eq!(
        validate_color_attachment_overlaps(
            &[Some(identity), Some(other)],
            &[None, None]
        ),
        Ok(())
    );
}

// ---------------------------------------------------------------------------
// Independent pairwise model
// ---------------------------------------------------------------------------

/// Independent slice enumeration straight from upstream's match: D2 ->
/// base_array_layer, D2Array -> selector.layers, D3 -> depth_slice.
fn model_slices(identity: &AttachmentIdentity) -> Vec<AttachmentSubresource> {
    let mut out = Vec::new();
    match identity.dimension {
        TextureViewDimension::D2 => out.push(key(
            identity.texture_id,
            identity.base_mip_level,
            identity.base_array_layer,
        )),
        TextureViewDimension::D2Array => {
            for layer in identity.base_array_layer
                ..identity.base_array_layer + identity.array_layer_count
            {
                out.push(key(identity.texture_id, identity.base_mip_level, layer));
            }
        }
        TextureViewDimension::D3 => out.push(key(
            identity.texture_id,
            identity.base_mip_level,
            identity.depth_slice.unwrap(),
        )),
        _ => {}
    }
    out
}

#[test]
fn pairwise_model_matches_validator_for_all_valid_identities() {
    let mut identities: Vec<AttachmentIdentity> = Vec::new();

    // D2: 2 textures x 2 mips x 3 base layers.
    for texture_id in [0u64, 1] {
        for mip in [0u32, 1] {
            for layer in [0u32, 1, 2] {
                identities.push(AttachmentIdentity::d2(texture_id, mip, layer));
            }
        }
    }

    // D2Array: 2 textures x 2 mips x bases 0..=2 x counts 1..=2.
    for texture_id in [0u64, 1] {
        for mip in [0u32, 1] {
            for base in [0u32, 1, 2] {
                for count in [1u32, 2] {
                    identities.push(AttachmentIdentity::d2_array(texture_id, mip, base, count));
                }
            }
        }
    }

    // D3: 2 textures x 2 mips x 3 slices (limit 4).
    for texture_id in [0u64, 1] {
        for mip in [0u32, 1] {
            for slice in [0u32, 1, 2] {
                identities.push(AttachmentIdentity::d3(texture_id, mip, slice, 4));
            }
        }
    }

    let mut first_index = 0usize;
    while first_index < identities.len() {
        let a = identities[first_index];
        let a_slices = model_slices(&a);
        let mut second_index = 0usize;
        while second_index < identities.len() {
            let b = identities[second_index];
            let b_slices = model_slices(&b);

            // Expected collision: B's first slice (ascending) that is already
            // in A. A and B each enumerate distinct keys.
            let mut expected: Option<AttachmentSubresource> = None;
            for b_slice in &b_slices {
                if a_slices.contains(b_slice) {
                    expected = Some(*b_slice);
                    break;
                }
            }

            let entries = [
                entry(color(0), a),
                entry(color(1), b),
            ];
            let result = validate_attachment_overlaps(&entries);
            match expected {
                Some(collision) => assert_eq!(
                    result,
                    Err(overlap(
                        collision.texture_id,
                        collision.mip_level,
                        collision.depth_or_array_layer,
                        color(1),
                        color(0),
                    )),
                    "a = {a:?}, b = {b:?}"
                ),
                None => assert_eq!(result, Ok(()), "a = {a:?}, b = {b:?}"),
            }
            second_index += 1;
        }
        first_index += 1;
    }
}
