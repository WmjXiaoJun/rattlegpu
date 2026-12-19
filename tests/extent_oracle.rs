//! Differential tests for `src/extent.rs` against `wgpu-types` 31.0.1.
//!
//! These tests deliberately enumerate every `TextureFormat` and a spread of
//! extents, so the geometry rules are checked for compressed, depth/stencil
//! and multi-planar formats as well as ordinary uncompressed ones.

mod common;

use common::{our_extent, upstream_dimension, upstream_extent, upstream_format};
use wgpu_rattle::extent::{Extent3d, TextureDimension};
use wgpu_rattle::format::TextureFormat;

fn extents() -> Vec<Extent3d> {
    let mut out = Vec::new();
    for (w, h, d) in [
        (0, 0, 0),
        (0, 7, 3),
        (1, 1, 1),
        (1, 1, 2),
        (2, 3, 4),
        (3, 3, 3),
        (4, 4, 1),
        (5, 5, 6),
        (7, 9, 2),
        (8, 8, 8),
        (9, 15, 3),
        (16, 16, 17),
        (31, 32, 33),
        (64, 48, 1),
        (100, 60, 1),
        (256, 257, 5),
        (1024, 512, 1),
        (2048, 2048, 2048),
        (8192, 8192, 256),
        (4096, 3, 7),
    ] {
        out.push(Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: d,
        });
    }
    out
}

#[test]
fn extent3d_default_matches_upstream() {
    let ours = Extent3d::default();
    let theirs = wgpu_types::Extent3d::default();
    assert_eq!(ours.width, theirs.width);
    assert_eq!(ours.height, theirs.height);
    assert_eq!(ours.depth_or_array_layers, theirs.depth_or_array_layers);
    assert_eq!((ours.width, ours.height, ours.depth_or_array_layers), (1, 1, 1));
}

#[test]
fn physical_size_matches_upstream_for_every_format_and_extent() {
    let formats = TextureFormat::all_formats();
    assert!(!formats.is_empty());
    for format in formats {
        let up_format = upstream_format(format);
        for extent in extents() {
            let ours = extent.physical_size(format);
            let theirs = our_extent(upstream_extent(extent).physical_size(up_format));
            assert_eq!(
                ours, theirs,
                "physical_size mismatch for {format:?} at {extent:?}"
            );

            // Physical size must never be smaller than the logical extent and
            // is block-aligned.
            let (bw, bh) = format.block_dimensions();
            assert!(ours.width >= extent.width);
            assert!(ours.height >= extent.height);
            assert_eq!(ours.width % bw, 0);
            assert_eq!(ours.height % bh, 0);
            assert_eq!(ours.depth_or_array_layers, extent.depth_or_array_layers);
        }
    }
}

#[test]
fn max_mips_matches_upstream_for_every_format_and_extent() {
    let formats = TextureFormat::all_formats();
    for format in formats {
        for extent in extents() {
            let up_extent = upstream_extent(extent);
            for dimension in [
                TextureDimension::D1,
                TextureDimension::D2,
                TextureDimension::D3,
            ] {
                let ours = extent.max_mips(dimension);
                let theirs = up_extent.max_mips(upstream_dimension(dimension));
                assert_eq!(
                    ours, theirs,
                    "max_mips mismatch for {format:?} {extent:?} {dimension:?}"
                );
            }
            // Different formats do not affect max_mips.
            if format == TextureFormat::Rgba8Unorm {
                assert!(extent.max_mips(TextureDimension::D1) <= 1);
                assert_eq!(
                    extent.max_mips(TextureDimension::D2),
                    if extent.width == 0 && extent.height == 0 {
                        0
                    } else {
                        32 - extent.width.max(extent.height).leading_zeros()
                    }
                );
            }
        }
    }
}

#[test]
fn mip_level_size_matches_upstream_for_every_format_and_extent() {
    let formats = TextureFormat::all_formats();
    for format in formats {
        for extent in extents() {
            let up_extent = upstream_extent(extent);
            for dimension in [
                TextureDimension::D1,
                TextureDimension::D2,
                TextureDimension::D3,
            ] {
                for level in 0..=32u32 {
                    let ours = extent.mip_level_size(level, dimension);
                    let theirs = our_extent(up_extent.mip_level_size(
                        level,
                        upstream_dimension(dimension),
                    ));
                    assert_eq!(
                        ours, theirs,
                        "mip_level_size mismatch for {format:?} {extent:?} {dimension:?} level {level}"
                    );
                    assert!(ours.width >= 1);
                    assert!(ours.height >= 1);
                    if dimension != TextureDimension::D2 {
                        assert!(ours.depth_or_array_layers >= 1);
                    }
                }
            }
        }
    }
}

#[test]
fn mip_extent_is_monotonic_and_ends_at_one_for_nonzero_extents() {
    for extent in extents() {
        if extent.width == 0 || extent.height == 0 {
            continue;
        }
        for dimension in [
            TextureDimension::D1,
            TextureDimension::D2,
            TextureDimension::D3,
        ] {
            let count = extent.max_mips(dimension);
            if count == 0 {
                continue;
            }
            let mut previous = extent;
            for level in 0..count {
                let current = extent.mip_level_size(level, dimension);
                assert!(current.width <= previous.width);
                assert!(current.height <= previous.height);
                assert!(current.depth_or_array_layers <= previous.depth_or_array_layers);
                previous = current;
            }
            // 1D textures have one mip, whose extent is not shrunk.
            if dimension != TextureDimension::D1 {
                let last = extent.mip_level_size(count - 1, dimension);
                assert_eq!(last.width, 1);
                assert_eq!(last.height, 1);
                if dimension == TextureDimension::D3 {
                    assert_eq!(last.depth_or_array_layers, 1);
                }
            }
        }
    }
}

#[test]
fn max_mips_known_vectors() {
    let e = Extent3d {
        width: 100,
        height: 60,
        depth_or_array_layers: 1,
    };
    assert_eq!(e.max_mips(TextureDimension::D1), 1);
    assert_eq!(e.max_mips(TextureDimension::D2), 7);
    assert_eq!(e.max_mips(TextureDimension::D3), 7);

    let e = Extent3d {
        width: 1,
        height: 1,
        depth_or_array_layers: 1,
    };
    assert_eq!(e.max_mips(TextureDimension::D2), 1);

    let e = Extent3d {
        width: 2,
        height: 1,
        depth_or_array_layers: 1,
    };
    assert_eq!(e.max_mips(TextureDimension::D2), 2);

    let e = Extent3d {
        width: 0,
        height: 8,
        depth_or_array_layers: 1,
    };
    assert_eq!(e.max_mips(TextureDimension::D2), 4);
}

#[test]
fn unknown_or_out_of_range_mip_shift_never_panics() {
    let e = Extent3d {
        width: 64,
        height: 48,
        depth_or_array_layers: 1,
    };
    for level in [31u32, 32, 33, 100, u32::MAX] {
        let s = e.mip_level_size(level, TextureDimension::D2);
        assert_eq!(s, Extent3d { width: 1, height: 1, depth_or_array_layers: 1 });
    }
}
