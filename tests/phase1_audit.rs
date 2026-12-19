//! Independent audit oracle for the phase-1 modules.
//!
//! Written by the independent reviewer (not the phase-1 authors). It adds a
//! second implementation of the two non-trivial phase-1 algorithms that does
//! not call the port's validation predicates:
//!
//! * `validate_texture_copy_range` (pinned upstream
//!   `wgpu-core/src/command/transfer.rs`, `C-transfer:491-651`), against an
//!   independent model with a hand-written format table and its own mip /
//!   physical-extent / bounds arithmetic (`copy_range_matrix_...`);
//! * `validate_sampler_descriptor` and `effective_anisotropy_clamp` (pinned
//!   `device/resource.rs:2481-2560`), against an independent rule order and a
//!   bit-exact verdict encoding (`sampler_matrix_...`).
//!
//! It also pins the pinned-trunk-specific `Limits` values that crates.io
//! `wgpu-types` 31.0.1 does not share (`unlimited` alignments 32, the
//! `using_*` tables), the 61-field callback order of
//! `check_limits_with_fail_fn`, `or_better`/`or_worse` round trips against
//! `unlimited`, `zero_native_only`, `plane_size` totality/geometry for all 118
//! formats and the new sampler feature/downlevel bits.
//!
//! Cargo-only; no `wgpu-types`/`wgpu-core` dependency. `tests/copy_range_oracle.rs`,
//! `tests/limits_oracle.rs` and `tests/sampler_tests.rs` remain the primary
//! golden/differential suites; this file is the reviewer's independent check.

use wgpu_rattle::copy::{
    validate_texture_copy_range, CopyRange, CopySide, TexelCopyTextureInfo, TransferError,
};
use wgpu_rattle::extent::{Extent3d, TextureDimension as Dim};
use wgpu_rattle::flags::{DownlevelFlags, Features, TextureUsages};
use wgpu_rattle::format::{AstcBlock, AstcChannel, TextureAspect as A, TextureFormat as F};
use wgpu_rattle::limits::Limits;
use wgpu_rattle::origin::{
    plane_size, CopyExtent, Origin2d, Origin3d, TextureCopyBase, TextureErrorDimension as Axis,
    TextureSelector,
};
use wgpu_rattle::sampler::{
    effective_anisotropy_clamp, validate_sampler_descriptor, AddressMode, CompareFunction,
    CreateSamplerError, FilterMode, MipmapFilterMode, SamplerBorderColor, SamplerDescriptor,
    SamplerFilterErrorType, SamplerValidationContext,
};
use wgpu_rattle::texture::TextureDescriptor;

// ===========================================================================
// Deterministic PRNG (same small xorshift shape as the phase-0 oracle).
// ===========================================================================

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Rng { state: seed }
    }

    fn next(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % (n as u64)) as usize
    }

    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len())]
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
}

// ===========================================================================
// Phase-1 flag additions
// ===========================================================================

// Port-local bit positions (private representation; names are upstream's).
const F_ADDRESS_MODE_CLAMP_TO_BORDER: u32 = 1 << 17;
const F_ADDRESS_MODE_CLAMP_TO_ZERO: u32 = 1 << 18;
const D_ANISOTROPIC_FILTERING: u32 = 1 << 5;

#[test]
fn phase1_flag_additions_are_semantic_and_distinct() {
    assert_eq!(
        Features::ADDRESS_MODE_CLAMP_TO_BORDER.bits(),
        F_ADDRESS_MODE_CLAMP_TO_BORDER
    );
    assert_eq!(
        Features::ADDRESS_MODE_CLAMP_TO_ZERO.bits(),
        F_ADDRESS_MODE_CLAMP_TO_ZERO
    );
    assert_eq!(
        DownlevelFlags::ANISOTROPIC_FILTERING.bits(),
        D_ANISOTROPIC_FILTERING
    );

    // They must not collide with any feature consulted by the phase-0 slice.
    assert_eq!(
        Features::ADDRESS_MODE_CLAMP_TO_BORDER.bits() & ((1 << 17) - 1),
        0
    );
    assert_eq!(
        Features::ADDRESS_MODE_CLAMP_TO_ZERO.bits() & ((1 << 17) - 1),
        0
    );
    assert!(!Features::ADDRESS_MODE_CLAMP_TO_BORDER
        .intersects(Features::ADDRESS_MODE_CLAMP_TO_ZERO));
    assert!(!DownlevelFlags::ANISOTROPIC_FILTERING
        .contains(DownlevelFlags::INDIRECT_EXECUTION));
    assert_ne!(
        DownlevelFlags::ANISOTROPIC_FILTERING.bits() & D_ANISOTROPIC_FILTERING,
        0
    );

    // `missing` returns exactly the missing bit.
    assert_eq!(
        Features::empty().missing(Features::ADDRESS_MODE_CLAMP_TO_BORDER),
        Features::ADDRESS_MODE_CLAMP_TO_BORDER
    );
    assert_eq!(
        Features::ADDRESS_MODE_CLAMP_TO_BORDER
            .missing(Features::ADDRESS_MODE_CLAMP_TO_BORDER),
        Features::empty()
    );
    // A features value carrying only one sampler feature does not imply the other.
    assert!(!Features::ADDRESS_MODE_CLAMP_TO_BORDER
        .contains(Features::ADDRESS_MODE_CLAMP_TO_ZERO));
    assert!(Features(
        F_ADDRESS_MODE_CLAMP_TO_BORDER | F_ADDRESS_MODE_CLAMP_TO_ZERO
    )
    .contains(Features::ADDRESS_MODE_CLAMP_TO_BORDER));
}

// ===========================================================================
// Independent copy-range model
// ===========================================================================

fn e(width: u32, height: u32, depth_or_array_layers: u32) -> Extent3d {
    Extent3d {
        width,
        height,
        depth_or_array_layers,
    }
}

fn td(
    format: F,
    dimension: Dim,
    size: Extent3d,
    mip_level_count: u32,
    sample_count: u32,
) -> TextureDescriptor {
    TextureDescriptor {
        size,
        mip_level_count,
        sample_count,
        dimension,
        format,
        usage: TextureUsages::COPY_SRC.union(TextureUsages::COPY_DST),
        texture_binding_view_dimension: None,
    }
}

#[derive(Clone, Copy)]
struct CSpec {
    bw: u32,
    bh: u32,
    smw: u32,
    smh: u32,
    planes: u32,
    ds: bool,
    has_depth: bool,
    has_stencil: bool,
    sub: [(u32, u32); 2],
}

impl CSpec {
    fn plain() -> Self {
        CSpec {
            bw: 1,
            bh: 1,
            smw: 1,
            smh: 1,
            planes: 0,
            ds: false,
            has_depth: false,
            has_stencil: false,
            sub: [(1, 1), (1, 1)],
        }
    }

    fn compressed(bw: u32, bh: u32) -> Self {
        CSpec {
            bw,
            bh,
            smw: bw,
            smh: bh,
            ..CSpec::plain()
        }
    }

    fn ds(has_depth: bool, has_stencil: bool) -> Self {
        CSpec {
            ds: true,
            has_depth,
            has_stencil,
            ..CSpec::plain()
        }
    }

    fn multi_planar() -> Self {
        CSpec {
            planes: 2,
            smw: 2,
            smh: 2,
            sub: [(1, 1), (2, 2)],
            ..CSpec::plain()
        }
    }
}

/// Hand-written copy-relevant metadata for the representative formats used by
/// this audit (from `wgpu-types/src/texture/format.rs`: block_dimensions,
/// size_multiple_requirement, channels, planes, subsampling_factors).
fn cspec(format: F) -> CSpec {
    match format {
        F::Rgba8Unorm
        | F::Rgba8UnormSrgb
        | F::Bgra8Unorm
        | F::Rgba16Float
        | F::R8Unorm
        | F::R16Unorm => CSpec::plain(),
        F::Bc1RgbaUnorm | F::Bc7RgbaUnorm | F::Etc2Rgb8Unorm => CSpec::compressed(4, 4),
        F::Astc {
            block: AstcBlock::B5x4,
            channel: AstcChannel::Hdr,
        } => CSpec::compressed(5, 4),
        F::NV12 | F::P010 => CSpec::multi_planar(),
        F::Depth16Unorm | F::Depth24Plus | F::Depth32Float => CSpec::ds(true, false),
        F::Depth24PlusStencil8 | F::Depth32FloatStencil8 => CSpec::ds(true, true),
        F::Stencil8 => CSpec::ds(false, true),
        _ => panic!("phase1_audit cspec: format not covered by the audit table"),
    }
}

const AUDIT_FORMATS: [F; 18] = [
    F::Rgba8Unorm,
    F::Rgba8UnormSrgb,
    F::Bgra8Unorm,
    F::Rgba16Float,
    F::R8Unorm,
    F::R16Unorm,
    F::Bc1RgbaUnorm,
    F::Bc7RgbaUnorm,
    F::Etc2Rgb8Unorm,
    F::Astc {
        block: AstcBlock::B5x4,
        channel: AstcChannel::Hdr,
    },
    F::NV12,
    F::P010,
    F::Depth16Unorm,
    F::Depth24Plus,
    F::Depth32Float,
    F::Depth24PlusStencil8,
    F::Depth32FloatStencil8,
    F::Stencil8,
];

fn oracle_aspect_plane(aspect: A) -> Option<u32> {
    match aspect {
        A::Plane0 => Some(0),
        A::Plane1 => Some(1),
        A::Plane2 => Some(2),
        _ => None,
    }
}

fn oracle_aspect_valid(spec: CSpec, aspect: A) -> bool {
    match aspect {
        A::All => true,
        A::DepthOnly => spec.has_depth,
        A::StencilOnly => spec.has_stencil,
        A::Plane0 => spec.planes > 0,
        A::Plane1 => spec.planes > 1,
        A::Plane2 => spec.planes > 2,
    }
}

/// Logical mip-level extent (`Extent3d::mip_level_size`), written
/// independently with `>>` (the level is below `mip_level_count` before the
/// oracle calls this, but it stays total for any `u32` level).
fn oracle_mip_size(size: Extent3d, dim: Dim, level: u32) -> Extent3d {
    let shr = |v: u32| -> u32 {
        let shifted = if level >= 32 { 0 } else { v >> level };
        if shifted < 1 {
            1
        } else {
            shifted
        }
    };
    match dim {
        Dim::D1 => e(shr(size.width), 1, 1),
        Dim::D2 => e(shr(size.width), shr(size.height), size.depth_or_array_layers),
        Dim::D3 => e(
            shr(size.width),
            shr(size.height),
            shr(size.depth_or_array_layers),
        ),
    }
}

/// Physical size: round width/height up to whole texel blocks. In-domain only
/// (all extents here are well below the default texture limits).
fn round_up_to_block(value: u32, block: u32) -> u32 {
    let q = value / block;
    if value % block == 0 {
        q * block
    } else {
        (q + 1) * block
    }
}

fn oracle_check_dimension(
    format: F,
    sample_count: u32,
    side: CopySide,
    plane: Option<u32>,
    dimension: Axis,
    start_offset: u32,
    size: u32,
    texture_size: u32,
    requires_exact_size: bool,
) -> Result<(), TransferError> {
    if requires_exact_size && (start_offset != 0 || size != texture_size) {
        return Err(TransferError::UnsupportedPartialTransfer {
            format,
            sample_count,
            start_offset,
            end_offset: start_offset.wrapping_add(size),
            texture_size,
            dimension,
            side,
        });
    }
    let overruns = if start_offset > texture_size {
        true
    } else {
        texture_size - start_offset < size
    };
    if overruns {
        return Err(TransferError::TextureOverrun {
            start_offset,
            end_offset: start_offset.wrapping_add(size),
            texture_size,
            dimension,
            side,
            plane,
        });
    }
    Ok(())
}

fn oracle_copy_range(
    view: &TexelCopyTextureInfo,
    desc: &TextureDescriptor,
    side: CopySide,
    copy_size: &Extent3d,
) -> Result<CopyRange, TransferError> {
    let spec = cspec(desc.format);
    let aspect = view.aspect;
    if !oracle_aspect_valid(spec, aspect) {
        return Err(TransferError::InvalidTextureAspect {
            format: desc.format,
            aspect,
        });
    }

    let is_all_multi_planar = spec.planes > 0 && aspect == A::All;
    let (block_w, block_h) = if is_all_multi_planar {
        (spec.smw, spec.smh)
    } else {
        (spec.bw, spec.bh)
    };

    if view.mip_level >= desc.mip_level_count {
        return Err(TransferError::InvalidTextureMipLevel {
            level: view.mip_level,
            total: desc.mip_level_count,
        });
    }

    let plane = oracle_aspect_plane(aspect);
    let extent_plane = if is_all_multi_planar { Some(0) } else { plane };
    let mip = oracle_mip_size(desc.size, desc.dimension, view.mip_level);
    let (sub_w, sub_h) = match extent_plane {
        Some(p) if spec.planes > 0 => spec.sub[p as usize],
        _ => (1, 1),
    };
    let extent_w = round_up_to_block(mip.width / sub_w, spec.bw);
    let extent_h = round_up_to_block(mip.height / sub_h, spec.bh);
    let extent_d = mip.depth_or_array_layers;

    let requires_exact_size = spec.ds || desc.sample_count > 1;

    oracle_check_dimension(
        desc.format,
        desc.sample_count,
        side,
        plane,
        Axis::X,
        view.origin.x,
        copy_size.width,
        extent_w,
        requires_exact_size,
    )?;
    oracle_check_dimension(
        desc.format,
        desc.sample_count,
        side,
        plane,
        Axis::Y,
        view.origin.y,
        copy_size.height,
        extent_h,
        requires_exact_size,
    )?;
    oracle_check_dimension(
        desc.format,
        desc.sample_count,
        side,
        plane,
        Axis::Z,
        view.origin.z,
        copy_size.depth_or_array_layers,
        extent_d,
        false,
    )?;

    if view.origin.x % block_w != 0 {
        return Err(TransferError::UnalignedCopyOriginX);
    }
    if view.origin.y % block_h != 0 {
        return Err(TransferError::UnalignedCopyOriginY);
    }
    if copy_size.width % block_w != 0 {
        return Err(TransferError::UnalignedCopyWidth);
    }
    if copy_size.height % block_h != 0 {
        return Err(TransferError::UnalignedCopyHeight);
    }

    let (depth, array_layer_count) = match desc.dimension {
        Dim::D1 => (1, 1),
        Dim::D2 => (1, copy_size.depth_or_array_layers),
        Dim::D3 => (copy_size.depth_or_array_layers, 1),
    };

    let (layer_start, layer_end, origin_z) = match desc.dimension {
        Dim::D1 => (0, 1, 0),
        Dim::D2 => (
            view.origin.z,
            view.origin.z.saturating_add(copy_size.depth_or_array_layers),
            0,
        ),
        Dim::D3 => (0, 1, view.origin.z),
    };

    Ok(CopyRange {
        copy_extent: CopyExtent {
            width: copy_size.width,
            height: copy_size.height,
            depth,
        },
        base: TextureCopyBase {
            origin: Origin3d {
                x: view.origin.x,
                y: view.origin.y,
                z: origin_z,
            },
            array_layer: layer_start,
            mip_level: view.mip_level,
            aspect,
        },
        array_layer_count,
        selector: TextureSelector {
            mip_level: view.mip_level,
            layer_start,
            layer_end,
        },
    })
}

#[test]
fn copy_range_matrix_matches_independent_oracle() {
    let dims = [Dim::D2, Dim::D2, Dim::D2, Dim::D1, Dim::D3];
    let extents = [
        e(1, 1, 1),
        e(2, 2, 1),
        e(4, 4, 1),
        e(4, 4, 2),
        e(5, 4, 1),
        e(8, 8, 4),
        e(8, 4, 6),
        e(16, 8, 2),
        e(12, 12, 1),
        e(7, 7, 1),
        e(3, 3, 3),
        e(4, 2, 1),
        e(2, 4, 1),
        e(1, 1, 6),
        e(8, 8, 1),
        e(6, 6, 1),
        e(10, 4, 1),
        e(4, 4, 12),
        e(4, 4, 0),
        e(0, 0, 0),
        e(0, 4, 1),
        e(8192, 8192, 1),
    ];
    let mip_counts = [0u32, 1, 1, 1, 2, 2, 3, 4];
    let sample_counts = [1u32, 1, 1, 1, 4];
    let aspects = [
        A::All,
        A::All,
        A::All,
        A::DepthOnly,
        A::StencilOnly,
        A::Plane0,
        A::Plane1,
        A::Plane2,
    ];
    let xs = [
        0u32, 0, 0, 0, 1, 2, 3, 4, 5, 7, 8, 12, u32::MAX - 1, u32::MAX,
    ];
    let ys = [
        0u32, 0, 0, 0, 1, 2, 3, 4, 6, 8, 12, u32::MAX - 1, u32::MAX,
    ];
    let zs = [
        0u32, 0, 0, 0, 1, 2, 3, 4, 6, 8, 12, u32::MAX - 1, u32::MAX,
    ];
    let widths = [
        0u32, 0, 1, 2, 3, 4, 5, 8, 16, u32::MAX - 1, u32::MAX,
    ];
    let heights = [
        0u32, 0, 1, 2, 3, 4, 5, 8, 16, u32::MAX - 1, u32::MAX,
    ];
    let depths = [0u32, 0, 1, 1, 2, 3, 4, 8, u32::MAX];
    let sides = [CopySide::Src, CopySide::Dst];

    let mut rng = Rng::new(0x5eed_1234_abcd_0011);
    let mut accepted = 0usize;
    let samples = 40_000usize;

    for i in 0..samples {
        let format = rng.pick(&AUDIT_FORMATS);
        let dimension = rng.pick(&dims);
        let size = rng.pick(&extents);
        let mip_level_count = rng.pick(&mip_counts);
        let sample_count = rng.pick(&sample_counts);
        let desc = td(format, dimension, size, mip_level_count, sample_count);

        // Bias most samples towards an aspect the format actually has, so
        // that valid ranges and the later checks are exercised too.
        let aspect = if rng.chance(65) {
            let spec = cspec(format);
            let valid: Vec<A> = aspects
                .iter()
                .copied()
                .filter(|candidate| oracle_aspect_valid(spec, *candidate))
                .collect();
            rng.pick(&valid)
        } else {
            rng.pick(&aspects)
        };
        let origin = if rng.chance(70) {
            Origin3d::ZERO
        } else {
            Origin3d {
                x: rng.pick(&xs),
                y: rng.pick(&ys),
                z: rng.pick(&zs),
            }
        };
        let view = TexelCopyTextureInfo {
            mip_level: rng.below(5) as u32,
            origin,
            aspect,
        };
        let small_widths = [0u32, 0, 1, 2, 3, 4, 5, 8];
        let small_heights = [0u32, 0, 1, 2, 3, 4, 5, 8];
        let small_depths = [0u32, 0, 1, 1, 2, 2, 4];
        let copy_size = if rng.chance(65) {
            e(
                rng.pick(&small_widths),
                rng.pick(&small_heights),
                rng.pick(&small_depths),
            )
        } else {
            e(
                rng.pick(&widths),
                rng.pick(&heights),
                rng.pick(&depths),
            )
        };
        let side = rng.pick(&sides);

        let expected = oracle_copy_range(&view, &desc, side, &copy_size);
        let got = validate_texture_copy_range(&view, &desc, side, &copy_size);
        assert_eq!(
            got, expected,
            "copy-range matrix sample {}: desc={:?} view={:?} copy={:?} side={:?}",
            i, desc, view, copy_size, side
        );
        if got.is_ok() {
            accepted += 1;
        }
    }

    assert!(
        accepted > 200,
        "expected a meaningful number of accepted copy ranges, got {}",
        accepted
    );
    assert!(
        accepted < samples,
        "expected rejections in the copy-range matrix"
    );
}

#[test]
fn copy_range_aspect_matrix_matches_oracle() {
    // For each representative format and all six aspects, the first check is
    // aspect validity. A zero-size copy at origin 0 is used so the result
    // either is `InvalidTextureAspect` (invalid aspect) or is not (valid
    // aspect; it may still be an exact-size error for depth/stencil formats).
    let aspects = [
        A::All,
        A::DepthOnly,
        A::StencilOnly,
        A::Plane0,
        A::Plane1,
        A::Plane2,
    ];
    for &format in &AUDIT_FORMATS {
        let spec = cspec(format);
        let desc = td(format, Dim::D2, e(8, 8, 1), 1, 1);
        for &aspect in &aspects {
            let view = TexelCopyTextureInfo {
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect,
            };
            let got = validate_texture_copy_range(&view, &desc, CopySide::Src, &e(0, 0, 0));
            let valid = oracle_aspect_valid(spec, aspect);
            match got {
                Err(TransferError::InvalidTextureAspect {
                    format: f,
                    aspect: a,
                }) => {
                    assert_eq!(f, format);
                    assert_eq!(a, aspect);
                    assert!(
                        !valid,
                        "{format:?}/{aspect:?} was rejected as an invalid aspect but the oracle says valid"
                    );
                }
                _ => assert!(
                    valid,
                    "{format:?}/{aspect:?} should have been InvalidTextureAspect, got {got:?}"
                ),
            }
        }
    }
}

#[test]
fn copy_range_edge_vectors_are_pinned() {
    // ---- u32::MAX diagnostic wrapping -------------------------------------
    let d = td(F::Rgba8Unorm, Dim::D2, e(8, 8, 2), 1, 1);
    let view = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d {
            x: u32::MAX,
            y: 0,
            z: 0,
        },
        aspect: A::All,
    };
    assert_eq!(
        validate_texture_copy_range(&view, &d, CopySide::Src, &e(u32::MAX, 8, 1)),
        Err(TransferError::TextureOverrun {
            start_offset: u32::MAX,
            // (2^32-1) + (2^32-1) wraps to 2^32-2.
            end_offset: u32::MAX - 1,
            texture_size: 8,
            dimension: Axis::X,
            side: CopySide::Src,
            plane: None,
        })
    );
    let view = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d { x: 1, y: 0, z: 0 },
        aspect: A::All,
    };
    assert_eq!(
        validate_texture_copy_range(&view, &d, CopySide::Dst, &e(u32::MAX, 8, 1)),
        Err(TransferError::TextureOverrun {
            start_offset: 1,
            // 1 + (2^32-1) wraps to 0.
            end_offset: 0,
            texture_size: 8,
            dimension: Axis::X,
            side: CopySide::Dst,
            plane: None,
        })
    );

    // ---- a zero-size copy at the end of the array-layer range is accepted --
    let layers = td(F::Rgba8Unorm, Dim::D2, e(8, 8, 4), 1, 1);
    let view = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d { x: 0, y: 0, z: 4 },
        aspect: A::All,
    };
    assert_eq!(
        validate_texture_copy_range(&view, &layers, CopySide::Src, &e(0, 0, 0)),
        Ok(CopyRange {
            copy_extent: CopyExtent {
                width: 0,
                height: 0,
                depth: 1,
            },
            base: TextureCopyBase {
                origin: Origin3d { x: 0, y: 0, z: 0 },
                array_layer: 4,
                mip_level: 0,
                aspect: A::All,
            },
            array_layer_count: 0,
            selector: TextureSelector {
                mip_level: 0,
                layer_start: 4,
                layer_end: 4,
            },
        })
    );

    // ---- D3 mip level shrinks the depth extent -----------------------------
    let d3 = td(F::Rgba8Unorm, Dim::D3, e(8, 8, 8), 3, 1);
    let view = TexelCopyTextureInfo {
        mip_level: 2,
        origin: Origin3d { x: 0, y: 0, z: 0 },
        aspect: A::All,
    };
    assert_eq!(
        validate_texture_copy_range(&view, &d3, CopySide::Src, &e(2, 2, 2)),
        Ok(CopyRange {
            copy_extent: CopyExtent {
                width: 2,
                height: 2,
                depth: 2,
            },
            base: TextureCopyBase {
                origin: Origin3d { x: 0, y: 0, z: 0 },
                array_layer: 0,
                mip_level: 2,
                aspect: A::All,
            },
            array_layer_count: 1,
            selector: TextureSelector {
                mip_level: 2,
                layer_start: 0,
                layer_end: 1,
            },
        })
    );
    // mip2 of 8x8x8 is 2x2x2: a depth of 3 overruns.
    assert_eq!(
        validate_texture_copy_range(&view, &d3, CopySide::Src, &e(2, 2, 3)),
        Err(TransferError::TextureOverrun {
            start_offset: 0,
            end_offset: 3,
            texture_size: 2,
            dimension: Axis::Z,
            side: CopySide::Src,
            plane: None,
        })
    );

    // ---- D1 ignores height/depth of the descriptor and always selects one layer
    let d1 = td(F::Rgba8Unorm, Dim::D1, e(8, 4, 5), 1, 1);
    let view = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d::ZERO,
        aspect: A::All,
    };
    assert_eq!(
        validate_texture_copy_range(&view, &d1, CopySide::Src, &e(8, 1, 1)),
        Ok(CopyRange {
            copy_extent: CopyExtent {
                width: 8,
                height: 1,
                depth: 1,
            },
            base: TextureCopyBase {
                origin: Origin3d::ZERO,
                array_layer: 0,
                mip_level: 0,
                aspect: A::All,
            },
            array_layer_count: 1,
            selector: TextureSelector {
                mip_level: 0,
                layer_start: 0,
                layer_end: 1,
            },
        })
    );
    assert_eq!(
        validate_texture_copy_range(&view, &d1, CopySide::Src, &e(8, 2, 1)),
        Err(TransferError::TextureOverrun {
            start_offset: 0,
            end_offset: 2,
            texture_size: 1,
            dimension: Axis::Y,
            side: CopySide::Src,
            plane: None,
        })
    );

    // ---- bounds are checked before alignment ------------------------------
    let bc = td(F::Bc1RgbaUnorm, Dim::D2, e(8, 8, 1), 1, 1);
    let view = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d::ZERO,
        aspect: A::All,
    };
    // Width 12 overruns the 8-texel extent; the 4-texel alignment error must
    // not mask the overrun.
    assert_eq!(
        validate_texture_copy_range(&view, &bc, CopySide::Src, &e(12, 8, 1)),
        Err(TransferError::TextureOverrun {
            start_offset: 0,
            end_offset: 12,
            texture_size: 8,
            dimension: Axis::X,
            side: CopySide::Src,
            plane: None,
        })
    );
    // Width 5 is inside the extent but not a block multiple.
    assert_eq!(
        validate_texture_copy_range(&view, &bc, CopySide::Src, &e(5, 8, 1)),
        Err(TransferError::UnalignedCopyWidth)
    );
    // Origin X = 1 both overruns (1 + 8 > 8) and is misaligned; overrun wins.
    let view = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d { x: 1, y: 0, z: 0 },
        aspect: A::All,
    };
    assert_eq!(
        validate_texture_copy_range(&view, &bc, CopySide::Src, &e(8, 8, 1)),
        Err(TransferError::TextureOverrun {
            start_offset: 1,
            end_offset: 9,
            texture_size: 8,
            dimension: Axis::X,
            side: CopySide::Src,
            plane: None,
        })
    );
    // A 4x4 block-aligned copy is accepted.
    let view = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d::ZERO,
        aspect: A::All,
    };
    assert!(validate_texture_copy_range(&view, &bc, CopySide::Src, &e(4, 4, 1)).is_ok());

    // ---- compressed physical rounding at mip 1: 8x8 -> 4x4 -----------------
    let bc_mips = td(F::Bc1RgbaUnorm, Dim::D2, e(8, 8, 1), 2, 1);
    let view = TexelCopyTextureInfo {
        mip_level: 1,
        origin: Origin3d::ZERO,
        aspect: A::All,
    };
    assert!(validate_texture_copy_range(&view, &bc_mips, CopySide::Src, &e(4, 4, 1)).is_ok());
    assert_eq!(
        validate_texture_copy_range(&view, &bc_mips, CopySide::Src, &e(8, 4, 1)),
        Err(TransferError::TextureOverrun {
            start_offset: 0,
            end_offset: 8,
            texture_size: 4,
            dimension: Axis::X,
            side: CopySide::Src,
            plane: None,
        })
    );

    // ---- all-plane NV12 uses 2x2 alignment; plane 1 uses luma/2 texels ----
    let nv12 = td(F::NV12, Dim::D2, e(4, 4, 1), 1, 1);
    let view = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d { x: 1, y: 0, z: 0 },
        aspect: A::All,
    };
    assert_eq!(
        validate_texture_copy_range(&view, &nv12, CopySide::Src, &e(2, 2, 1)),
        Err(TransferError::UnalignedCopyOriginX)
    );
    // Plane 1 has a 2x2 extent; origin (1,0) + width 1 is inside it and the
    // explicit-plane alignment uses block_dimensions() = (1,1).
    let view = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d { x: 1, y: 0, z: 0 },
        aspect: A::Plane1,
    };
    assert!(validate_texture_copy_range(&view, &nv12, CopySide::Src, &e(1, 2, 1)).is_ok());
    // An explicit-plane overrun echoes plane = Some(1).
    let view = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d { x: 1, y: 0, z: 0 },
        aspect: A::Plane1,
    };
    assert_eq!(
        validate_texture_copy_range(&view, &nv12, CopySide::Src, &e(2, 2, 1)),
        Err(TransferError::TextureOverrun {
            start_offset: 1,
            end_offset: 3,
            texture_size: 2,
            dimension: Axis::X,
            side: CopySide::Src,
            plane: Some(1),
        })
    );

    // ---- depth/stencil: exact-size error precedes overrun -----------------
    let depth = td(F::Depth32Float, Dim::D2, e(8, 8, 1), 1, 1);
    let view = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d { x: 9, y: 0, z: 0 },
        aspect: A::All,
    };
    assert_eq!(
        validate_texture_copy_range(&view, &depth, CopySide::Dst, &e(8, 8, 1)),
        Err(TransferError::UnsupportedPartialTransfer {
            format: F::Depth32Float,
            sample_count: 1,
            start_offset: 9,
            end_offset: 17,
            texture_size: 8,
            dimension: Axis::X,
            side: CopySide::Dst,
        })
    );
    // A subset of layers is allowed on Z.
    let depth_layers = td(F::Depth32Float, Dim::D2, e(8, 8, 4), 1, 1);
    let view = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d { x: 0, y: 0, z: 1 },
        aspect: A::All,
    };
    assert!(validate_texture_copy_range(&view, &depth_layers, CopySide::Src, &e(8, 8, 2)).is_ok());

    // ---- alignment check order: origin.x, origin.y, width, height ---------
    // All four are misaligned and inside the 8x8 extent; the first in
    // upstream order is reported.
    let bc = td(F::Bc1RgbaUnorm, Dim::D2, e(8, 8, 1), 1, 1);
    let all_bad = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d { x: 1, y: 1, z: 0 },
        aspect: A::All,
    };
    assert_eq!(
        validate_texture_copy_range(&all_bad, &bc, CopySide::Src, &e(5, 5, 1)),
        Err(TransferError::UnalignedCopyOriginX)
    );
    let y_bad = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d { x: 0, y: 1, z: 0 },
        aspect: A::All,
    };
    assert_eq!(
        validate_texture_copy_range(&y_bad, &bc, CopySide::Src, &e(5, 5, 1)),
        Err(TransferError::UnalignedCopyOriginY)
    );
    let size_bad = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d::ZERO,
        aspect: A::All,
    };
    assert_eq!(
        validate_texture_copy_range(&size_bad, &bc, CopySide::Src, &e(5, 5, 1)),
        Err(TransferError::UnalignedCopyWidth)
    );
    assert_eq!(
        validate_texture_copy_range(&size_bad, &bc, CopySide::Src, &e(4, 5, 1)),
        Err(TransferError::UnalignedCopyHeight)
    );

    // ---- multisampled: exact X/Y, layer subset allowed on Z ----------------
    let ms = td(F::Rgba8Unorm, Dim::D2, e(8, 8, 4), 1, 4);
    let view = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d::ZERO,
        aspect: A::All,
    };
    assert!(validate_texture_copy_range(&view, &ms, CopySide::Src, &e(8, 8, 4)).is_ok());
    assert_eq!(
        validate_texture_copy_range(&view, &ms, CopySide::Src, &e(4, 8, 4)),
        Err(TransferError::UnsupportedPartialTransfer {
            format: F::Rgba8Unorm,
            sample_count: 4,
            start_offset: 0,
            end_offset: 4,
            texture_size: 8,
            dimension: Axis::X,
            side: CopySide::Src,
        })
    );
    let view = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d { x: 0, y: 0, z: 1 },
        aspect: A::All,
    };
    assert!(validate_texture_copy_range(&view, &ms, CopySide::Src, &e(8, 8, 2)).is_ok());
}

// ===========================================================================
// plane_size totality/geometry and origin helpers
// ===========================================================================

#[test]
fn plane_size_is_total_and_matches_upstream_geometry() {
    let formats = F::all_formats();
    let dims = [Dim::D1, Dim::D2, Dim::D3];
    let size = e(8, 8, 4);
    let mips = 4u32;

    for &format in &formats {
        let multi = format.is_multi_planar_format();
        let plane_count = format.planes().unwrap_or(0);
        for &dim in &dims {
            let desc = td(format, dim, size, mips, 1);
            for mip in 0..=mips {
                for plane in [None, Some(0u32), Some(1), Some(2)] {
                    let got = plane_size(&desc, mip, plane);
                    if mip >= mips {
                        // Out-of-range mip: totalised to None (upstream panics).
                        assert!(got.is_none());
                        continue;
                    }
                    let admissible = if multi {
                        matches!(plane, Some(p) if p < plane_count)
                    } else {
                        plane.is_none()
                    };
                    if !admissible {
                        assert!(
                            got.is_none(),
                            "plane_size({format:?}, {dim:?}, mip {mip}, plane {plane:?}) should be None"
                        );
                        continue;
                    }
                    // Independent geometry: logical mip extent divided by the
                    // plane's subsampling.
                    let shr = |v: u32| {
                        let s = v >> mip;
                        if s < 1 {
                            1
                        } else {
                            s
                        }
                    };
                    let (mw, mh, md) = match dim {
                        Dim::D1 => (shr(8), 1u32, 1u32),
                        Dim::D2 => (shr(8), shr(8), 4u32),
                        Dim::D3 => (shr(8), shr(8), shr(4)),
                    };
                    let (sw, sh) = match plane {
                        Some(1) => (2u32, 2u32),
                        _ => (1u32, 1u32),
                    };
                    assert_eq!(
                        got,
                        Some(e(mw / sw, mh / sh, md)),
                        "plane_size({format:?}, {dim:?}, mip {mip}, plane {plane:?})"
                    );
                }
            }
        }
    }
}

#[test]
fn origin_helpers_match_upstream() {
    assert_eq!(Origin2d::ZERO, Origin2d { x: 0, y: 0 });
    assert_eq!(Origin3d::ZERO, Origin3d { x: 0, y: 0, z: 0 });
    assert_eq!(Origin3d::default(), Origin3d::ZERO);
    assert_eq!(Origin2d::default(), Origin2d::ZERO);
    assert_eq!(Origin2d::ZERO.to_3d(7), Origin3d { x: 0, y: 0, z: 7 });
    assert_eq!(Origin3d::ZERO.to_2d(), Origin2d::ZERO);
    let o = Origin3d { x: 1, y: 2, z: 3 };
    assert_eq!(o.to_2d().to_3d(3), o);
    assert_eq!(o.to_2d(), Origin2d { x: 1, y: 2 });
    // `CopyExtent` defaults to all-zero (the derives are additive).
    assert_eq!(
        CopyExtent::default(),
        CopyExtent {
            width: 0,
            height: 0,
            depth: 0
        }
    );
    // Hash/equality sanity: distinct origins are unequal.
    assert_ne!(Origin3d { x: 1, y: 2, z: 3 }, Origin3d { x: 3, y: 2, z: 1 });
}

// ===========================================================================
// Independent sampler oracle
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    Ok,
    /// `MissingFeatures(bits)` with a single bit.
    Missing(u32),
    LodMin(u32),
    LodMax(u32, u32),
    Anisotropy(u16),
    /// Non-linear filter with non-unit anisotropy.
    /// kind: 0 = min_filter, 1 = mag_filter, 2 = mipmap_filter;
    /// mode: 0 = nearest, 1 = linear.
    Filter { kind: u8, mode: u8, clamp: u16 },
    /// The port used a variant/filter-type combination the oracle never expects.
    WrongVariant,
}

fn encode_filter(mode: FilterMode) -> u8 {
    match mode {
        FilterMode::Nearest => 0,
        FilterMode::Linear => 1,
    }
}

fn encode_mipmap_filter(mode: MipmapFilterMode) -> u8 {
    match mode {
        MipmapFilterMode::Nearest => 0,
        MipmapFilterMode::Linear => 1,
    }
}

fn oracle_sampler(desc: &SamplerDescriptor, features: u32) -> Verdict {
    if desc
        .address_modes
        .iter()
        .any(|mode| *mode == AddressMode::ClampToBorder)
        && (features & F_ADDRESS_MODE_CLAMP_TO_BORDER) == 0
    {
        return Verdict::Missing(F_ADDRESS_MODE_CLAMP_TO_BORDER);
    }
    if desc.border_color == Some(SamplerBorderColor::Zero)
        && (features & F_ADDRESS_MODE_CLAMP_TO_ZERO) == 0
    {
        return Verdict::Missing(F_ADDRESS_MODE_CLAMP_TO_ZERO);
    }
    if desc.lod_min_clamp < 0.0 {
        return Verdict::LodMin(desc.lod_min_clamp.to_bits());
    }
    if desc.lod_max_clamp < desc.lod_min_clamp {
        return Verdict::LodMax(
            desc.lod_min_clamp.to_bits(),
            desc.lod_max_clamp.to_bits(),
        );
    }
    if desc.anisotropy_clamp < 1 {
        return Verdict::Anisotropy(desc.anisotropy_clamp);
    }
    if desc.anisotropy_clamp != 1 {
        if desc.min_filter != FilterMode::Linear {
            return Verdict::Filter {
                kind: 0,
                mode: encode_filter(desc.min_filter),
                clamp: desc.anisotropy_clamp,
            };
        }
        if desc.mag_filter != FilterMode::Linear {
            return Verdict::Filter {
                kind: 1,
                mode: encode_filter(desc.mag_filter),
                clamp: desc.anisotropy_clamp,
            };
        }
        if desc.mipmap_filter != MipmapFilterMode::Linear {
            return Verdict::Filter {
                kind: 2,
                mode: encode_mipmap_filter(desc.mipmap_filter),
                clamp: desc.anisotropy_clamp,
            };
        }
    }
    Verdict::Ok
}

fn port_sampler_verdict(result: Result<(), CreateSamplerError>) -> Verdict {
    match result {
        Ok(()) => Verdict::Ok,
        Err(CreateSamplerError::MissingFeatures(features)) => Verdict::Missing(features.bits()),
        Err(CreateSamplerError::InvalidLodMinClamp(value)) => Verdict::LodMin(value.to_bits()),
        Err(CreateSamplerError::InvalidLodMaxClamp {
            lod_min_clamp,
            lod_max_clamp,
        }) => Verdict::LodMax(lod_min_clamp.to_bits(), lod_max_clamp.to_bits()),
        Err(CreateSamplerError::InvalidAnisotropy(clamp)) => Verdict::Anisotropy(clamp),
        Err(CreateSamplerError::InvalidFilterModeWithAnisotropy {
            filter_type,
            filter_mode,
            anisotropic_clamp,
        }) => match filter_type {
            SamplerFilterErrorType::MinFilter => Verdict::Filter {
                kind: 0,
                mode: encode_filter(filter_mode),
                clamp: anisotropic_clamp,
            },
            SamplerFilterErrorType::MagFilter => Verdict::Filter {
                kind: 1,
                mode: encode_filter(filter_mode),
                clamp: anisotropic_clamp,
            },
            // Upstream/port use InvalidMipmapFilterModeWithAnisotropy for mipmap.
            SamplerFilterErrorType::MipmapFilter => Verdict::WrongVariant,
        },
        Err(CreateSamplerError::InvalidMipmapFilterModeWithAnisotropy {
            filter_type,
            filter_mode,
            anisotropic_clamp,
        }) => {
            if filter_type != SamplerFilterErrorType::MipmapFilter {
                Verdict::WrongVariant
            } else {
                Verdict::Filter {
                    kind: 2,
                    mode: encode_mipmap_filter(filter_mode),
                    clamp: anisotropic_clamp,
                }
            }
        }
    }
}

fn oracle_effective_anisotropy(clamp: u16, downlevel: bool) -> u16 {
    if downlevel {
        if clamp < 16 {
            clamp
        } else {
            16
        }
    } else {
        1
    }
}

#[test]
fn sampler_matrix_matches_independent_oracle() {
    let address_modes = [
        AddressMode::ClampToEdge,
        AddressMode::Repeat,
        AddressMode::MirrorRepeat,
        AddressMode::ClampToBorder,
    ];
    let filters = [FilterMode::Nearest, FilterMode::Linear];
    let mip_filters = [MipmapFilterMode::Nearest, MipmapFilterMode::Linear];
    let lods = [
        0.0f32,
        -0.0,
        -1.0,
        0.5,
        1.0,
        32.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.5,
        1e30,
    ];
    let anisotropies = [0u16, 1, 2, 3, 4, 8, 16, 17, 65535];
    let borders = [
        None,
        Some(SamplerBorderColor::TransparentBlack),
        Some(SamplerBorderColor::OpaqueBlack),
        Some(SamplerBorderColor::OpaqueWhite),
        Some(SamplerBorderColor::Zero),
    ];
    let compares = [
        None,
        Some(CompareFunction::Always),
        Some(CompareFunction::Never),
        Some(CompareFunction::Less),
        Some(CompareFunction::GreaterEqual),
    ];
    let feature_sets = [0u32, F_ADDRESS_MODE_CLAMP_TO_BORDER, F_ADDRESS_MODE_CLAMP_TO_ZERO, F_ADDRESS_MODE_CLAMP_TO_BORDER | F_ADDRESS_MODE_CLAMP_TO_ZERO];

    let mut rng = Rng::new(0x5eed_1234_abcd_0021);
    let mut accepted = 0usize;
    let samples = 20_000usize;

    for i in 0..samples {
        let desc = SamplerDescriptor {
            address_modes: [
                rng.pick(&address_modes),
                rng.pick(&address_modes),
                rng.pick(&address_modes),
            ],
            mag_filter: rng.pick(&filters),
            min_filter: rng.pick(&filters),
            mipmap_filter: rng.pick(&mip_filters),
            lod_min_clamp: rng.pick(&lods),
            lod_max_clamp: rng.pick(&lods),
            compare: rng.pick(&compares),
            anisotropy_clamp: rng.pick(&anisotropies),
            border_color: rng.pick(&borders),
        };
        let features = rng.pick(&feature_sets);
        let downlevel = rng.chance(50);
        let ctx = SamplerValidationContext {
            features: Features(features),
            downlevel: DownlevelFlags(if downlevel {
                D_ANISOTROPIC_FILTERING
            } else {
                0
            }),
        };

        let expected = oracle_sampler(&desc, features);
        let got = port_sampler_verdict(validate_sampler_descriptor(&desc, &ctx));
        assert_eq!(
            got, expected,
            "sampler matrix sample {}: desc={:?} features={:#x} downlevel={}",
            i, desc, features, downlevel
        );
        if got == Verdict::Ok {
            accepted += 1;
        }

        // `effective_anisotropy_clamp` mirrors upstream's post-validation
        // expression for *any* descriptor value (it does no checking itself).
        assert_eq!(
            effective_anisotropy_clamp(&desc, &ctx),
            oracle_effective_anisotropy(desc.anisotropy_clamp, downlevel),
            "effective anisotropy for clamp {} downlevel {}",
            desc.anisotropy_clamp,
            downlevel
        );
    }

    assert!(
        accepted > 200,
        "expected a meaningful number of accepted samplers, got {}",
        accepted
    );
    assert!(accepted < samples, "expected rejected samplers in the matrix");
}

#[test]
fn sampler_golden_payloads_and_effective_clamp_boundaries() {
    let ctx = SamplerValidationContext {
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
    };

    // Full payload checks for the two clamp and anisotropy errors.
    let mut desc = SamplerDescriptor::default();
    desc.lod_min_clamp = -2.5;
    assert_eq!(
        validate_sampler_descriptor(&desc, &ctx),
        Err(CreateSamplerError::InvalidLodMinClamp(-2.5))
    );

    let mut desc = SamplerDescriptor::default();
    desc.lod_min_clamp = 4.0;
    desc.lod_max_clamp = 3.0;
    assert_eq!(
        validate_sampler_descriptor(&desc, &ctx),
        Err(CreateSamplerError::InvalidLodMaxClamp {
            lod_min_clamp: 4.0,
            lod_max_clamp: 3.0,
        })
    );

    let mut desc = SamplerDescriptor::default();
    desc.anisotropy_clamp = 0;
    assert_eq!(
        validate_sampler_descriptor(&desc, &ctx),
        Err(CreateSamplerError::InvalidAnisotropy(0))
    );

    // Feature errors carry exactly the single missing bit and are reported in
    // upstream order (address mode before border color).
    let mut desc = SamplerDescriptor::default();
    desc.address_modes[2] = AddressMode::ClampToBorder;
    desc.border_color = Some(SamplerBorderColor::Zero);
    assert_eq!(
        validate_sampler_descriptor(&desc, &ctx),
        Err(CreateSamplerError::MissingFeatures(
            Features::ADDRESS_MODE_CLAMP_TO_BORDER
        ))
    );
    let mut only_zero = SamplerDescriptor::default();
    only_zero.border_color = Some(SamplerBorderColor::Zero);
    assert_eq!(
        validate_sampler_descriptor(&only_zero, &ctx),
        Err(CreateSamplerError::MissingFeatures(
            Features::ADDRESS_MODE_CLAMP_TO_ZERO
        ))
    );
    // The Zero border color needs its feature even without ClampToBorder.
    let border_ctx = SamplerValidationContext {
        features: Features::ADDRESS_MODE_CLAMP_TO_BORDER,
        downlevel: DownlevelFlags::empty(),
    };
    assert_eq!(
        validate_sampler_descriptor(&only_zero, &border_ctx),
        Err(CreateSamplerError::MissingFeatures(
            Features::ADDRESS_MODE_CLAMP_TO_ZERO
        ))
    );

    // `CompareFunction::needs_ref_value`: only Always/Never are false.
    for (function, expected) in [
        (CompareFunction::Never, false),
        (CompareFunction::Less, true),
        (CompareFunction::Equal, true),
        (CompareFunction::LessEqual, true),
        (CompareFunction::Greater, true),
        (CompareFunction::NotEqual, true),
        (CompareFunction::GreaterEqual, true),
        (CompareFunction::Always, false),
    ] {
        assert_eq!(function.needs_ref_value(), expected);
    }

    // Effective anisotropy boundaries: 0, 1, 16, 17 and 65535 with and
    // without the downlevel flag (upstream is `min(16)` / unconditional 1).
    for clamp in [0u16, 1, 2, 15, 16, 17, 100, 65535] {
        for downlevel in [false, true] {
            let mut desc = SamplerDescriptor::default();
            desc.anisotropy_clamp = clamp;
            let ctx = SamplerValidationContext {
                features: Features::empty(),
                downlevel: DownlevelFlags(if downlevel {
                    D_ANISOTROPIC_FILTERING
                } else {
                    0
                }),
            };
            assert_eq!(
                effective_anisotropy_clamp(&desc, &ctx),
                if downlevel {
                    if clamp < 16 {
                        clamp
                    } else {
                        16
                    }
                } else {
                    1
                }
            );
        }
    }
}

// ===========================================================================
// Limits: pinned-trunk values, callback order, or_better/or_worse, zeroing
// ===========================================================================

#[test]
fn limits_presets_and_using_helpers_match_pinned_upstream() {
    // --- downlevel_defaults (pinned limits.rs:597-684) ---------------------
    let defaults = Limits::defaults();
    let downlevel = Limits::downlevel_defaults();
    assert_eq!(downlevel.max_texture_dimension_1d, 2048);
    assert_eq!(downlevel.max_texture_dimension_2d, 2048);
    assert_eq!(downlevel.max_texture_dimension_3d, 256);
    assert_eq!(downlevel.max_storage_buffers_per_shader_stage, 4);
    assert_eq!(downlevel.max_storage_buffers_in_vertex_stage, 4);
    assert_eq!(downlevel.max_storage_buffers_in_fragment_stage, 4);
    assert_eq!(downlevel.max_uniform_buffer_binding_size, 16 << 10);
    assert_eq!(downlevel.max_inter_stage_shader_variables, 15);
    assert_eq!(downlevel.max_color_attachments, 4);
    assert_eq!(downlevel.max_compute_workgroup_storage_size, 16352);
    assert_eq!(
        downlevel.max_buffers_and_acceleration_structures_per_shader_stage,
        24
    );
    // Everything else is inherited unchanged from defaults.
    assert_eq!(downlevel.max_texture_array_layers, 256);
    assert_eq!(downlevel.max_uniform_buffers_per_shader_stage, 12);
    assert_eq!(downlevel.max_vertex_attributes, 16);
    assert_eq!(downlevel.max_buffer_size, 256 << 20);
    assert_eq!(downlevel.min_uniform_buffer_offset_alignment, 256);
    assert_eq!(downlevel.max_ray_dispatch_count, 0);

    // --- downlevel_webgl2_defaults (pinned limits.rs:690-721) --------------
    let webgl2 = Limits::downlevel_webgl2_defaults();
    assert_eq!(webgl2.max_uniform_buffers_per_shader_stage, 11);
    assert_eq!(webgl2.max_storage_buffers_per_shader_stage, 0);
    assert_eq!(webgl2.max_storage_buffers_in_vertex_stage, 0);
    assert_eq!(webgl2.max_storage_buffers_in_fragment_stage, 0);
    assert_eq!(webgl2.max_storage_textures_per_shader_stage, 0);
    assert_eq!(webgl2.max_storage_textures_in_vertex_stage, 0);
    assert_eq!(webgl2.max_storage_textures_in_fragment_stage, 0);
    assert_eq!(webgl2.max_dynamic_storage_buffers_per_pipeline_layout, 0);
    assert_eq!(webgl2.max_storage_buffer_binding_size, 0);
    assert_eq!(webgl2.max_vertex_buffer_array_stride, 255);
    assert_eq!(webgl2.max_compute_workgroup_storage_size, 0);
    assert_eq!(webgl2.max_compute_invocations_per_workgroup, 0);
    assert_eq!(webgl2.max_compute_workgroup_size_x, 0);
    assert_eq!(webgl2.max_compute_workgroup_size_y, 0);
    assert_eq!(webgl2.max_compute_workgroup_size_z, 0);
    assert_eq!(webgl2.max_compute_workgroups_per_dimension, 0);
    assert_eq!(webgl2.max_inter_stage_shader_variables, 15);
    assert_eq!(
        webgl2.max_buffers_and_acceleration_structures_per_shader_stage,
        19
    );
    // Inherited from downlevel_defaults.
    assert_eq!(webgl2.max_texture_dimension_1d, 2048);
    assert_eq!(webgl2.max_uniform_buffer_binding_size, 16 << 10);
    // Not changed by webgl2.
    assert_eq!(webgl2.max_bind_groups, 4);
    assert_eq!(webgl2.max_vertex_buffers, 8);

    // --- unlimited (pinned limits.rs:725-805) -------------------------------
    let unlimited = Limits::unlimited();
    assert_eq!(unlimited.max_texture_dimension_1d, i32::MAX as u32);
    assert_eq!(unlimited.max_texture_array_layers, i32::MAX as u32);
    assert_eq!(unlimited.max_bindings_per_bind_group, i32::MAX as u32);
    assert_eq!(unlimited.max_uniform_buffer_binding_size, i32::MAX as u64);
    assert_eq!(unlimited.max_storage_buffer_binding_size, i32::MAX as u64);
    assert_eq!(unlimited.max_buffer_size, i32::MAX as u64);
    assert_eq!(unlimited.max_ray_recursion_depth, i32::MAX as u32);
    // Pinned trunk sets both alignments to 32 (crates.io wgpu-types 31.0.1
    // still has 1; limits_oracle documents that difference).
    assert_eq!(unlimited.min_uniform_buffer_offset_alignment, 32);
    assert_eq!(unlimited.min_storage_buffer_offset_alignment, 32);

    // --- using_resolution / using_alignment ---------------------------------
    let mut other = Limits::defaults();
    other.max_texture_dimension_1d = 123;
    other.max_texture_dimension_2d = 456;
    other.max_texture_dimension_3d = 789;
    other.max_buffer_size = 999;
    other.min_uniform_buffer_offset_alignment = 64;
    let r = defaults.clone().using_resolution(other.clone());
    assert_eq!(r.max_texture_dimension_1d, 123);
    assert_eq!(r.max_texture_dimension_2d, 456);
    assert_eq!(r.max_texture_dimension_3d, 789);
    assert_eq!(r.max_buffer_size, defaults.max_buffer_size);
    assert_eq!(r.min_uniform_buffer_offset_alignment, 256);
    let a = defaults.clone().using_alignment(other.clone());
    assert_eq!(a.min_uniform_buffer_offset_alignment, 64);
    assert_eq!(a.min_storage_buffer_offset_alignment, defaults.min_storage_buffer_offset_alignment);
    assert_eq!(a.max_texture_dimension_1d, defaults.max_texture_dimension_1d);
    assert_eq!(a.max_buffer_size, defaults.max_buffer_size);

    // --- using_minimum_supported_acceleration_structure_values (830-843) ----
    let min_as = defaults
        .clone()
        .using_minimum_supported_acceleration_structure_values();
    assert_eq!(min_as.max_blas_geometry_count, (1 << 24) - 1);
    assert_eq!(min_as.max_tlas_instance_count, (1 << 24) - 1);
    assert_eq!(min_as.max_blas_primitive_count, 1 << 28);
    assert_eq!(min_as.max_acceleration_structures_per_shader_stage, 1);
    assert_eq!(
        min_as.max_buffers_and_acceleration_structures_per_shader_stage,
        29
    );
    // Untouched.
    assert_eq!(min_as.max_texture_dimension_2d, 8192);
    assert_eq!(min_as.max_buffer_size, 256 << 20);
    assert_eq!(min_as.max_ray_dispatch_count, 0);

    // --- using_acceleration_structure_values (845-859) ----------------------
    let mut as_other = Limits::defaults();
    as_other.max_blas_geometry_count = 11;
    as_other.max_tlas_instance_count = 12;
    as_other.max_blas_primitive_count = 13;
    as_other.max_acceleration_structures_per_shader_stage = 14;
    as_other.max_buffers_and_acceleration_structures_per_shader_stage = 15;
    as_other.max_texture_dimension_2d = 999; // must be ignored
    let as_values = defaults
        .clone()
        .using_acceleration_structure_values(as_other.clone());
    assert_eq!(as_values.max_blas_geometry_count, 11);
    assert_eq!(as_values.max_tlas_instance_count, 12);
    assert_eq!(as_values.max_blas_primitive_count, 13);
    assert_eq!(as_values.max_acceleration_structures_per_shader_stage, 14);
    assert_eq!(
        as_values.max_buffers_and_acceleration_structures_per_shader_stage,
        15
    );
    assert_eq!(as_values.max_texture_dimension_2d, 8192);

    // --- using_minimum_supported_ray_tracing_pipeline_values (861-872) ------
    let min_rt = defaults
        .clone()
        .using_minimum_supported_ray_tracing_pipeline_values();
    assert_eq!(min_rt.max_ray_dispatch_count, 1 << 30);
    assert_eq!(min_rt.max_ray_recursion_depth, 1);
    assert_eq!(min_rt.max_texture_dimension_2d, 8192);
    assert_eq!(min_rt.max_ray_dispatch_count, 1 << 30);

    // --- using_recommended_minimum_mesh_shader_values (874-910) -------------
    let mesh = defaults
        .clone()
        .using_recommended_minimum_mesh_shader_values();
    assert_eq!(mesh.max_task_workgroup_total_count, 1 << 22);
    assert_eq!(mesh.max_task_workgroups_per_dimension, 65535);
    assert_eq!(mesh.max_mesh_workgroup_total_count, 1024);
    assert_eq!(mesh.max_mesh_workgroups_per_dimension, 1024);
    assert_eq!(mesh.max_task_invocations_per_workgroup, 128);
    assert_eq!(mesh.max_task_invocations_per_dimension, 64);
    assert_eq!(mesh.max_mesh_invocations_per_workgroup, 128);
    assert_eq!(mesh.max_mesh_invocations_per_dimension, 128);
    assert_eq!(mesh.max_task_payload_size, 16352);
    assert_eq!(mesh.max_mesh_output_vertices, 256);
    assert_eq!(mesh.max_mesh_output_primitives, 256);
    assert_eq!(mesh.max_mesh_output_layers, 8);
    assert_eq!(mesh.max_mesh_multiview_view_count, 0);
    assert_eq!(mesh.max_texture_dimension_2d, 8192);
    assert_eq!(mesh.max_ray_dispatch_count, 0);
}

/// Upstream `with_limits!` field order (`wgpu-types/src/limits.rs:20-101`).
const UPSTREAM_LIMIT_ORDER: [&str; 61] = [
    "max_texture_dimension_1d",
    "max_texture_dimension_2d",
    "max_texture_dimension_3d",
    "max_texture_array_layers",
    "max_bind_groups",
    "max_bind_groups_plus_vertex_buffers",
    "max_bindings_per_bind_group",
    "max_dynamic_uniform_buffers_per_pipeline_layout",
    "max_dynamic_storage_buffers_per_pipeline_layout",
    "max_sampled_textures_per_shader_stage",
    "max_samplers_per_shader_stage",
    "max_storage_buffers_per_shader_stage",
    "max_storage_buffers_in_vertex_stage",
    "max_storage_buffers_in_fragment_stage",
    "max_storage_textures_per_shader_stage",
    "max_storage_textures_in_vertex_stage",
    "max_storage_textures_in_fragment_stage",
    "max_uniform_buffers_per_shader_stage",
    "max_binding_array_elements_per_shader_stage",
    "max_binding_array_acceleration_structure_elements_per_shader_stage",
    "max_binding_array_sampler_elements_per_shader_stage",
    "max_uniform_buffer_binding_size",
    "max_storage_buffer_binding_size",
    "max_vertex_buffers",
    "max_buffer_size",
    "max_vertex_attributes",
    "max_vertex_buffer_array_stride",
    "max_inter_stage_shader_variables",
    "min_uniform_buffer_offset_alignment",
    "min_storage_buffer_offset_alignment",
    "max_color_attachments",
    "max_color_attachment_bytes_per_sample",
    "max_compute_workgroup_storage_size",
    "max_compute_invocations_per_workgroup",
    "max_compute_workgroup_size_x",
    "max_compute_workgroup_size_y",
    "max_compute_workgroup_size_z",
    "max_compute_workgroups_per_dimension",
    "max_immediate_size",
    "max_non_sampler_bindings",
    "max_task_workgroup_total_count",
    "max_task_workgroups_per_dimension",
    "max_mesh_workgroup_total_count",
    "max_mesh_workgroups_per_dimension",
    "max_task_invocations_per_workgroup",
    "max_task_invocations_per_dimension",
    "max_mesh_invocations_per_workgroup",
    "max_mesh_invocations_per_dimension",
    "max_task_payload_size",
    "max_mesh_output_vertices",
    "max_mesh_output_primitives",
    "max_mesh_output_layers",
    "max_mesh_multiview_view_count",
    "max_blas_primitive_count",
    "max_blas_geometry_count",
    "max_tlas_instance_count",
    "max_acceleration_structures_per_shader_stage",
    "max_buffers_and_acceleration_structures_per_shader_stage",
    "max_multiview_view_count",
    "max_ray_dispatch_count",
    "max_ray_recursion_depth",
];

#[test]
fn limits_order_or_better_or_worse_and_zero_native_only() {
    let allowed = Limits::defaults();
    // `unlimited()` is "worse" than `defaults()` in every one of the 61
    // fields: every maximum is larger, and both alignment minima are smaller
    // (32 < 256).
    let worse = Limits::unlimited();
    assert!(allowed.check_limits(&worse));
    assert!(!worse.check_limits(&allowed));

    let mut calls: Vec<(&'static str, u64, u64)> = Vec::new();
    worse.check_limits_with_fail_fn(&allowed, false, |name, value, permitted| {
        calls.push((name, value, permitted));
    });
    assert_eq!(calls.len(), 61, "one callback per violated upstream field");
    for (i, expected_name) in UPSTREAM_LIMIT_ORDER.iter().enumerate() {
        assert_eq!(
            calls[i].0, *expected_name,
            "callback {} name/order mismatch",
            i
        );
    }
    assert_eq!(
        calls[0],
        ("max_texture_dimension_1d", i32::MAX as u64, 8192)
    );
    // The two minimum (alignment) limits are reported with self < allowed.
    assert_eq!(
        calls[28],
        ("min_uniform_buffer_offset_alignment", 32, 256)
    );
    assert_eq!(
        calls[29],
        ("min_storage_buffer_offset_alignment", 32, 256)
    );
    assert_eq!(calls[60].0, "max_ray_recursion_depth");
    assert_eq!(calls[59].0, "max_ray_dispatch_count");

    // fatal = true stops after the first violated field.
    let mut fatal: Vec<(&'static str, u64, u64)> = Vec::new();
    worse.check_limits_with_fail_fn(&allowed, true, |name, value, permitted| {
        fatal.push((name, value, permitted));
    });
    assert_eq!(fatal.len(), 1);
    assert_eq!(fatal[0], calls[0]);

    // Equal limits invoke no callback and pass check_limits.
    for fatal_flag in [false, true] {
        let mut count = 0u32;
        allowed.check_limits_with_fail_fn(&allowed, fatal_flag, |_, _, _| count += 1);
        assert_eq!(count, 0);
    }
    assert!(allowed.check_limits(&allowed));
    assert!(worse.check_limits(&worse));

    // `or_better_values_from` / `or_worse_values_from` on extremes.
    assert_eq!(allowed.clone().or_better_values_from(&worse), worse);
    assert_eq!(worse.clone().or_better_values_from(&allowed), worse);
    assert_eq!(worse.clone().or_worse_values_from(&allowed), allowed);
    assert_eq!(allowed.clone().or_worse_values_from(&worse), allowed);

    // A single better/worse field changes only that field.
    let mut one_worse = Limits::defaults();
    one_worse.max_buffer_size = 1;
    one_worse.min_storage_buffer_offset_alignment = 1024;
    let better = Limits::defaults().or_better_values_from(&one_worse);
    assert_eq!(better.max_buffer_size, 256 << 20);
    assert_eq!(better.min_storage_buffer_offset_alignment, 256);
    assert_eq!(better.max_texture_dimension_2d, 8192);
    let worse_dir = Limits::defaults().or_worse_values_from(&one_worse);
    assert_eq!(worse_dir.max_buffer_size, 1);
    assert_eq!(worse_dir.min_storage_buffer_offset_alignment, 1024);
    assert_eq!(worse_dir.max_texture_dimension_2d, 8192);

    // ---- zero_native_only: clears the 24 native-only fields, keeps the rest
    macro_rules! each_native {
        ($mac:ident) => {
            $mac!(max_binding_array_elements_per_shader_stage);
            $mac!(max_binding_array_acceleration_structure_elements_per_shader_stage);
            $mac!(max_binding_array_sampler_elements_per_shader_stage);
            $mac!(max_task_workgroup_total_count);
            $mac!(max_task_workgroups_per_dimension);
            $mac!(max_mesh_workgroup_total_count);
            $mac!(max_mesh_workgroups_per_dimension);
            $mac!(max_task_invocations_per_workgroup);
            $mac!(max_task_invocations_per_dimension);
            $mac!(max_mesh_invocations_per_workgroup);
            $mac!(max_mesh_invocations_per_dimension);
            $mac!(max_task_payload_size);
            $mac!(max_mesh_output_vertices);
            $mac!(max_mesh_output_primitives);
            $mac!(max_mesh_output_layers);
            $mac!(max_mesh_multiview_view_count);
            $mac!(max_blas_primitive_count);
            $mac!(max_blas_geometry_count);
            $mac!(max_tlas_instance_count);
            $mac!(max_acceleration_structures_per_shader_stage);
            $mac!(max_buffers_and_acceleration_structures_per_shader_stage);
            $mac!(max_multiview_view_count);
            $mac!(max_ray_dispatch_count);
            $mac!(max_ray_recursion_depth);
        };
    }
    let mut zeroed = Limits::unlimited();
    zeroed.zero_native_only();
    macro_rules! check_zeroed {
        ($name:ident) => {
            assert_eq!(zeroed.$name, 0, "{} should be zeroed", stringify!($name));
        };
    }
    each_native!(check_zeroed);
    // Non-native limits are preserved (including the special-cased
    // max_non_sampler_bindings and the two alignment minima).
    assert_eq!(zeroed.max_texture_dimension_1d, i32::MAX as u32);
    assert_eq!(zeroed.max_texture_dimension_2d, i32::MAX as u32);
    assert_eq!(zeroed.max_buffer_size, i32::MAX as u64);
    assert_eq!(zeroed.max_uniform_buffer_binding_size, i32::MAX as u64);
    assert_eq!(zeroed.max_non_sampler_bindings, i32::MAX as u32);
    assert_eq!(zeroed.min_uniform_buffer_offset_alignment, 32);
    assert_eq!(zeroed.min_storage_buffer_offset_alignment, 32);
    assert_eq!(zeroed.max_compute_workgroup_storage_size, i32::MAX as u32);

    // `or_better` / `or_worse` on defaults and downlevel defaults: defaults is
    // better than, or equal to, downlevel defaults for every field.
    let downlevel = Limits::downlevel_defaults();
    assert!(downlevel.check_limits(&Limits::defaults()));
    assert!(!Limits::defaults().check_limits(&downlevel));
    assert_eq!(
        Limits::defaults().or_worse_values_from(&downlevel),
        downlevel
    );
    assert_eq!(
        downlevel.clone().or_better_values_from(&Limits::defaults()),
        Limits::defaults()
    );
}
