//! Rule-by-rule, boundary and ordering tests for texture view validation.
//!
//! These tests use only the crate's own API (`wgpu_rattle::view` plus the
//! existing `extent`, `flags`, `format` and `texture` modules). Expected
//! values mirror `Texture::create_view_inner` in pinned wgpu commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`
//! (`wgpu-core/src/resource.rs` ~2111-2470 and its error enum ~2961-3060),
//! and the view types in `wgpu-types/src/texture.rs` ~464-610 and ~1109-1220.
//!
//! Checked order (first failing check wins):
//!
//! 1. non-identity swizzle requires `TEXTURE_COMPONENT_SWIZZLE`;
//! 2. descriptor defaults (format, dimension, mip count, array layer count);
//! 3. usage resolution (default, subset, transient equality);
//! 4. resolved format's required features, then renderable/storage allowed
//!    usages;
//! 5. aspect validity against the texture format;
//! 6. `All` on a multi-planar *resolved* format;
//! 7. view-format membership (`All`) or aspect-specific format equality
//!    (sub-aspect);
//! 8. multisampled view dimension (`D2`, or `D2Array` + `MULTISAMPLE_ARRAY`);
//! 9. view/texture dimension compatibility;
//! 10. layer count per view dimension;
//! 11. cube width == height;
//! 12. mip count zero / range end;
//! 13. array layer count zero / range end;
//! 14. render extent result: usage, dimension, mip count, array count,
//!     aspects, swizzle, then `Ok(extent)`.
//!
//! The context's `format_features` describes the *resolved* view format (use
//! `resolve_texture_view_defaults` first), and tests that use formats with
//! required features (`NV12`, `P010`, `Depth32FloatStencil8`, compressed or
//! 16-bit norm formats) enable those features in the context, as a real
//! device must to create the texture at all.

use wgpu_rattle::extent::{Extent3d, TextureDimension, TextureViewDimension};
use wgpu_rattle::flags::{Features, TextureFormatFeatureFlags, TextureUsages};
use wgpu_rattle::format::{TextureAspect, TextureFormat, TextureFormatFeatures};
use wgpu_rattle::texture::TextureDescriptor;
use wgpu_rattle::view::{
    compatible_texture_dimension, resolve_texture_view_defaults, resolve_texture_view_usage,
    validate_texture_view, ComponentSwizzle, CreateTextureViewError, FormatAspects,
    ImageSubresourceRange, ResolvedTextureViewDefaults, TextureComponentSwizzle,
    TextureViewDescriptor, TextureViewInfo, TextureViewNotRenderableReason, TextureViewSelector,
    TextureViewValidationContext,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn ext(width: u32, height: u32, depth_or_array_layers: u32) -> Extent3d {
    Extent3d {
        width,
        height,
        depth_or_array_layers,
    }
}

fn base_usage() -> TextureUsages {
    TextureUsages::RENDER_ATTACHMENT
        .union(TextureUsages::TEXTURE_BINDING)
        .union(TextureUsages::COPY_SRC)
}

fn texture_2d() -> TextureDescriptor {
    TextureDescriptor {
        size: ext(8, 8, 1),
        mip_level_count: 4,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: base_usage(),
        texture_binding_view_dimension: None,
    }
}

fn default_view() -> TextureViewDescriptor {
    TextureViewDescriptor::default()
}

fn range(
    aspect: TextureAspect,
    base_mip_level: u32,
    mip_level_count: Option<u32>,
    base_array_layer: u32,
    array_layer_count: Option<u32>,
) -> ImageSubresourceRange {
    ImageSubresourceRange {
        aspect,
        base_mip_level,
        mip_level_count,
        base_array_layer,
        array_layer_count,
    }
}

fn ctx() -> TextureViewValidationContext {
    TextureViewValidationContext {
        features: Features::empty(),
        format_features: TextureFormatFeatures {
            allowed_usages: TextureUsages::all(),
            flags: TextureFormatFeatureFlags::KNOWN,
        },
    }
}

fn ctx_with(features: Features) -> TextureViewValidationContext {
    TextureViewValidationContext {
        features,
        format_features: TextureFormatFeatures {
            allowed_usages: TextureUsages::all(),
            flags: TextureFormatFeatureFlags::KNOWN,
        },
    }
}

fn ctx_allowed(allowed_usages: TextureUsages) -> TextureViewValidationContext {
    TextureViewValidationContext {
        features: Features::empty(),
        format_features: TextureFormatFeatures {
            allowed_usages,
            flags: TextureFormatFeatureFlags::KNOWN,
        },
    }
}

fn ctx_both(features: Features, allowed_usages: TextureUsages) -> TextureViewValidationContext {
    TextureViewValidationContext {
        features,
        format_features: TextureFormatFeatures {
            allowed_usages,
            flags: TextureFormatFeatureFlags::KNOWN,
        },
    }
}

fn check(
    texture: &TextureDescriptor,
    view: &TextureViewDescriptor,
) -> Result<TextureViewInfo, CreateTextureViewError> {
    validate_texture_view(texture, view, &[], &ctx())
}

fn check_in(
    texture: &TextureDescriptor,
    view: &TextureViewDescriptor,
    view_formats: &[TextureFormat],
    ctx: &TextureViewValidationContext,
) -> Result<TextureViewInfo, CreateTextureViewError> {
    validate_texture_view(texture, view, view_formats, ctx)
}

fn ok(result: Result<TextureViewInfo, CreateTextureViewError>) -> TextureViewInfo {
    match result {
        Ok(info) => info,
        Err(error) => panic!("expected Ok, got {error:?}"),
    }
}

fn err(result: Result<TextureViewInfo, CreateTextureViewError>) -> CreateTextureViewError {
    match result {
        Ok(info) => panic!("expected an error, got {info:?}"),
        Err(error) => error,
    }
}

/// The upstream doc-example swizzle: maps `rgba` to `ag01` (a non-identity
/// swizzle; `r = A` alone makes it non-identity).
fn swizzle_ag01() -> TextureComponentSwizzle {
    TextureComponentSwizzle {
        r: ComponentSwizzle::A,
        g: ComponentSwizzle::G,
        b: ComponentSwizzle::Zero,
        a: ComponentSwizzle::One,
    }
}

fn swizzle_gbra() -> TextureComponentSwizzle {
    TextureComponentSwizzle {
        r: ComponentSwizzle::G,
        g: ComponentSwizzle::B,
        b: ComponentSwizzle::R,
        a: ComponentSwizzle::A,
    }
}

// ---------------------------------------------------------------------------
// Types: swizzle, range and descriptor defaults
// ---------------------------------------------------------------------------

#[test]
fn component_swizzle_variants_are_distinct() {
    let all = [
        ComponentSwizzle::Zero,
        ComponentSwizzle::One,
        ComponentSwizzle::R,
        ComponentSwizzle::G,
        ComponentSwizzle::B,
        ComponentSwizzle::A,
    ];
    let mut i = 0;
    while i < all.len() {
        let mut j = 0;
        while j < all.len() {
            if i == j {
                assert_eq!(all[i], all[j]);
            } else {
                assert_ne!(all[i], all[j]);
            }
            j += 1;
        }
        i += 1;
    }
}

#[test]
fn texture_component_swizzle_default_is_identity() {
    let swizzle = TextureComponentSwizzle::default();
    assert_eq!(swizzle.r, ComponentSwizzle::R);
    assert_eq!(swizzle.g, ComponentSwizzle::G);
    assert_eq!(swizzle.b, ComponentSwizzle::B);
    assert_eq!(swizzle.a, ComponentSwizzle::A);
    assert!(swizzle.is_identity());
    assert_eq!(TextureComponentSwizzle::identity(), swizzle);
}

#[test]
fn texture_component_swizzle_is_identity_checks_every_channel() {
    let base = TextureComponentSwizzle::default();
    let non_identity = [
        TextureComponentSwizzle {
            r: ComponentSwizzle::Zero,
            ..base
        },
        TextureComponentSwizzle {
            r: ComponentSwizzle::One,
            ..base
        },
        TextureComponentSwizzle {
            r: ComponentSwizzle::G,
            ..base
        },
        TextureComponentSwizzle {
            r: ComponentSwizzle::B,
            ..base
        },
        TextureComponentSwizzle {
            r: ComponentSwizzle::A,
            ..base
        },
        TextureComponentSwizzle {
            g: ComponentSwizzle::R,
            ..base
        },
        TextureComponentSwizzle {
            b: ComponentSwizzle::A,
            ..base
        },
        TextureComponentSwizzle {
            a: ComponentSwizzle::Zero,
            ..base
        },
        swizzle_ag01(),
        swizzle_gbra(),
    ];
    let mut i = 0;
    while i < non_identity.len() {
        assert!(!non_identity[i].is_identity());
        assert_ne!(non_identity[i], TextureComponentSwizzle::default());
        i += 1;
    }
}

#[test]
fn texture_component_swizzle_compose_matches_upstream() {
    let identity = TextureComponentSwizzle::default();
    let a = swizzle_ag01();
    let b = swizzle_gbra();

    // Composing with identity on either side is a no-op.
    assert_eq!(identity.compose(identity), identity);
    assert_eq!(a.compose(identity), a);
    assert_eq!(identity.compose(a), a);
    assert_eq!(b.compose(identity), b);
    assert_eq!(identity.compose(b), b);

    // a.rgba.rgba-style composition: apply a first, then the second swizzle.
    // Selected components of b: A -> a.a = One; R -> a.r = A; G -> a.g = G;
    // B -> a.b = Zero.
    assert_eq!(
        a.compose(b),
        TextureComponentSwizzle {
            r: ComponentSwizzle::G,
            g: ComponentSwizzle::Zero,
            b: ComponentSwizzle::A,
            a: ComponentSwizzle::One,
        }
    );

    // Zero/One channels of the second swizzle are fixed regardless of a.
    let c = TextureComponentSwizzle {
        r: ComponentSwizzle::Zero,
        g: ComponentSwizzle::One,
        b: ComponentSwizzle::R,
        a: ComponentSwizzle::G,
    };
    assert_eq!(
        a.compose(c),
        TextureComponentSwizzle {
            r: ComponentSwizzle::Zero,
            g: ComponentSwizzle::One,
            b: ComponentSwizzle::A,
            a: ComponentSwizzle::G,
        }
    );
}

#[test]
fn image_subresource_range_default_matches_upstream() {
    assert_eq!(
        ImageSubresourceRange::default(),
        ImageSubresourceRange {
            aspect: TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: None,
            base_array_layer: 0,
            array_layer_count: None,
        }
    );
}

#[test]
fn image_subresource_range_is_full_resource() {
    let none = range(TextureAspect::All, 0, None, 0, None);
    let some = range(TextureAspect::All, 0, Some(5), 0, Some(10));

    // Upstream doc examples.
    assert!(none.is_full_resource(TextureFormat::Stencil8, 5, 10));
    assert!(some.is_full_resource(TextureFormat::Stencil8, 5, 10));
    assert!(!range(TextureAspect::StencilOnly, 0, Some(3), 0, None)
        .is_full_resource(TextureFormat::Stencil8, 5, 10));

    // Base offsets must be zero.
    assert!(!range(TextureAspect::All, 1, None, 0, None)
        .is_full_resource(TextureFormat::Rgba8Unorm, 5, 10));
    assert!(!range(TextureAspect::All, 0, None, 1, None)
        .is_full_resource(TextureFormat::Rgba8Unorm, 5, 10));

    // Counts must match the resource counts.
    assert!(!range(TextureAspect::All, 0, Some(4), 0, Some(10))
        .is_full_resource(TextureFormat::Rgba8Unorm, 5, 10));
    assert!(!range(TextureAspect::All, 0, Some(5), 0, Some(9))
        .is_full_resource(TextureFormat::Rgba8Unorm, 5, 10));

    // Aspect must be format-equivalent: All on color and single-aspect
    // formats; component aspects are not "full".
    assert!(none.is_full_resource(TextureFormat::Rgba8Unorm, 5, 10));
    assert!(none.is_full_resource(TextureFormat::Depth24PlusStencil8, 5, 10));
    assert!(!range(TextureAspect::StencilOnly, 0, None, 0, None)
        .is_full_resource(TextureFormat::Depth24PlusStencil8, 5, 10));
    assert!(!range(TextureAspect::DepthOnly, 0, None, 0, None)
        .is_full_resource(TextureFormat::Depth24PlusStencil8, 5, 10));
    // Multi-planar formats have no All format; a plane is not full-resource.
    assert!(!none.is_full_resource(TextureFormat::NV12, 5, 10));
    assert!(!range(TextureAspect::Plane0, 0, None, 0, None)
        .is_full_resource(TextureFormat::NV12, 5, 10));
}

#[test]
fn texture_view_descriptor_default_matches_upstream() {
    let desc = TextureViewDescriptor::default();
    assert_eq!(desc.format, None);
    assert_eq!(desc.dimension, None);
    assert_eq!(desc.usage, None);
    assert_eq!(desc.range, ImageSubresourceRange::default());
    assert_eq!(desc.swizzle, TextureComponentSwizzle::default());
    assert!(desc.swizzle.is_identity());
}

// ---------------------------------------------------------------------------
// FormatAspects
// ---------------------------------------------------------------------------

#[test]
fn format_aspects_from_format_covers_all_classes() {
    let color_formats = [
        TextureFormat::R8Unorm,
        TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8UnormSrgb,
        TextureFormat::Bgra8Unorm,
        TextureFormat::Bc1RgbaUnorm,
        TextureFormat::Bc1RgbaUnormSrgb,
        TextureFormat::Etc2Rgba8Unorm,
        TextureFormat::Astc {
            block: wgpu_rattle::format::AstcBlock::B4x4,
            channel: wgpu_rattle::format::AstcChannel::Unorm,
        },
    ];
    let mut i = 0;
    while i < color_formats.len() {
        assert_eq!(
            FormatAspects::from_format(color_formats[i]),
            FormatAspects::COLOR
        );
        i += 1;
    }

    assert_eq!(
        FormatAspects::from_format(TextureFormat::Stencil8),
        FormatAspects::STENCIL
    );
    assert_eq!(
        FormatAspects::from_format(TextureFormat::Depth16Unorm),
        FormatAspects::DEPTH
    );
    assert_eq!(
        FormatAspects::from_format(TextureFormat::Depth24Plus),
        FormatAspects::DEPTH
    );
    assert_eq!(
        FormatAspects::from_format(TextureFormat::Depth32Float),
        FormatAspects::DEPTH
    );
    assert_eq!(
        FormatAspects::from_format(TextureFormat::Depth24PlusStencil8),
        FormatAspects::DEPTH_STENCIL
    );
    assert_eq!(
        FormatAspects::from_format(TextureFormat::Depth32FloatStencil8),
        FormatAspects::DEPTH_STENCIL
    );
    assert_eq!(
        FormatAspects::from_format(TextureFormat::NV12),
        FormatAspects::PLANE_0.union(FormatAspects::PLANE_1)
    );
    assert_eq!(
        FormatAspects::from_format(TextureFormat::P010),
        FormatAspects::PLANE_0.union(FormatAspects::PLANE_1)
    );
}

#[test]
fn format_aspects_new_filters_by_aspect() {
    use TextureAspect as A;
    use TextureFormat as F;

    assert_eq!(FormatAspects::new(F::Rgba8Unorm, A::All), FormatAspects::COLOR);
    assert!(FormatAspects::new(F::Rgba8Unorm, A::DepthOnly).is_empty());
    assert!(FormatAspects::new(F::Rgba8Unorm, A::StencilOnly).is_empty());
    assert!(FormatAspects::new(F::Rgba8Unorm, A::Plane0).is_empty());
    assert!(FormatAspects::new(F::Rgba8Unorm, A::Plane1).is_empty());
    assert!(FormatAspects::new(F::Rgba8Unorm, A::Plane2).is_empty());

    assert_eq!(FormatAspects::new(F::Stencil8, A::All), FormatAspects::STENCIL);
    assert_eq!(
        FormatAspects::new(F::Stencil8, A::StencilOnly),
        FormatAspects::STENCIL
    );
    assert!(FormatAspects::new(F::Stencil8, A::DepthOnly).is_empty());
    assert!(FormatAspects::new(F::Stencil8, A::Plane0).is_empty());

    assert_eq!(
        FormatAspects::new(F::Depth16Unorm, A::All),
        FormatAspects::DEPTH
    );
    assert_eq!(
        FormatAspects::new(F::Depth16Unorm, A::DepthOnly),
        FormatAspects::DEPTH
    );
    assert!(FormatAspects::new(F::Depth16Unorm, A::StencilOnly).is_empty());

    assert_eq!(
        FormatAspects::new(F::Depth24PlusStencil8, A::All),
        FormatAspects::DEPTH_STENCIL
    );
    assert_eq!(
        FormatAspects::new(F::Depth24PlusStencil8, A::DepthOnly),
        FormatAspects::DEPTH
    );
    assert_eq!(
        FormatAspects::new(F::Depth24PlusStencil8, A::StencilOnly),
        FormatAspects::STENCIL
    );
    assert!(FormatAspects::new(F::Depth24PlusStencil8, A::Plane0).is_empty());

    assert_eq!(
        FormatAspects::new(F::Depth32FloatStencil8, A::All),
        FormatAspects::DEPTH_STENCIL
    );
    assert_eq!(
        FormatAspects::new(F::Depth32FloatStencil8, A::DepthOnly),
        FormatAspects::DEPTH
    );
    assert_eq!(
        FormatAspects::new(F::Depth32FloatStencil8, A::StencilOnly),
        FormatAspects::STENCIL
    );

    assert_eq!(
        FormatAspects::new(F::NV12, A::All),
        FormatAspects::PLANE_0.union(FormatAspects::PLANE_1)
    );
    assert_eq!(FormatAspects::new(F::NV12, A::Plane0), FormatAspects::PLANE_0);
    assert_eq!(FormatAspects::new(F::NV12, A::Plane1), FormatAspects::PLANE_1);
    assert!(FormatAspects::new(F::NV12, A::Plane2).is_empty());
    assert!(FormatAspects::new(F::NV12, A::DepthOnly).is_empty());
    assert!(FormatAspects::new(F::NV12, A::StencilOnly).is_empty());

    assert_eq!(FormatAspects::new(F::P010, A::Plane0), FormatAspects::PLANE_0);
    assert_eq!(FormatAspects::new(F::P010, A::Plane1), FormatAspects::PLANE_1);
    assert_eq!(
        FormatAspects::new(F::P010, A::All),
        FormatAspects::PLANE_0.union(FormatAspects::PLANE_1)
    );
}

#[test]
fn format_aspects_bitset_operations() {
    assert!(FormatAspects::empty().is_empty());
    assert!(!FormatAspects::all().is_empty());
    assert_eq!(FormatAspects::all(), FormatAspects::ALL);
    assert_eq!(FormatAspects::ALL.bits(), 0b0011_1111);
    assert_eq!(
        FormatAspects::ALL,
        FormatAspects::COLOR
            .union(FormatAspects::DEPTH)
            .union(FormatAspects::STENCIL)
            .union(FormatAspects::PLANE_0)
            .union(FormatAspects::PLANE_1)
            .union(FormatAspects::PLANE_2)
    );
    assert!(FormatAspects::DEPTH_STENCIL.contains(FormatAspects::DEPTH));
    assert!(FormatAspects::DEPTH_STENCIL.contains(FormatAspects::STENCIL));
    assert!(!FormatAspects::DEPTH_STENCIL.contains(FormatAspects::COLOR));
    assert!(FormatAspects::DEPTH_STENCIL.intersects(FormatAspects::STENCIL));
    assert!(!FormatAspects::COLOR.intersects(FormatAspects::DEPTH));
    assert_eq!(
        FormatAspects::DEPTH.union(FormatAspects::STENCIL),
        FormatAspects::DEPTH_STENCIL
    );
    assert_eq!(
        FormatAspects::ALL.intersection(FormatAspects::PLANE_0.union(FormatAspects::PLANE_1)),
        FormatAspects::PLANE_0.union(FormatAspects::PLANE_1)
    );
    assert!(FormatAspects::COLOR.is_one());
    assert!(!FormatAspects::DEPTH_STENCIL.is_one());
    assert!(!FormatAspects::empty().is_one());
    assert_eq!(
        FormatAspects::ALL.intersection(FormatAspects::empty()),
        FormatAspects::empty()
    );
}

// ---------------------------------------------------------------------------
// Default resolution
// ---------------------------------------------------------------------------

#[test]
fn resolve_defaults_basic_2d() {
    let texture = texture_2d();
    assert_eq!(
        resolve_texture_view_defaults(&texture, &default_view()),
        ResolvedTextureViewDefaults {
            format: TextureFormat::Rgba8Unorm,
            dimension: TextureViewDimension::D2,
            mip_level_count: 4,
            array_layer_count: 1,
        }
    );
}

#[test]
fn resolve_defaults_2d_array_and_base_offsets() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 6);

    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 1, None, 2, None),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view),
        ResolvedTextureViewDefaults {
            format: TextureFormat::Rgba8Unorm,
            dimension: TextureViewDimension::D2Array,
            mip_level_count: 3,
            array_layer_count: 4,
        }
    );

    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 1, Some(2), 2, Some(3)),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view),
        ResolvedTextureViewDefaults {
            format: TextureFormat::Rgba8Unorm,
            dimension: TextureViewDimension::D2Array,
            mip_level_count: 2,
            array_layer_count: 3,
        }
    );

    // Saturating subtraction: defaults never underflow.
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 5, None, 6, None),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view),
        ResolvedTextureViewDefaults {
            format: TextureFormat::Rgba8Unorm,
            dimension: TextureViewDimension::D2Array,
            mip_level_count: 0,
            array_layer_count: 0,
        }
    );

    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, u32::MAX, None, u32::MAX, None),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view),
        ResolvedTextureViewDefaults {
            format: TextureFormat::Rgba8Unorm,
            dimension: TextureViewDimension::D2Array,
            mip_level_count: 0,
            array_layer_count: 0,
        }
    );
}

#[test]
fn resolve_defaults_1d_and_3d() {
    let mut texture = texture_2d();
    texture.dimension = TextureDimension::D1;
    texture.size = ext(8, 1, 1);
    texture.mip_level_count = 1;

    assert_eq!(
        resolve_texture_view_defaults(&texture, &default_view()),
        ResolvedTextureViewDefaults {
            format: TextureFormat::Rgba8Unorm,
            dimension: TextureViewDimension::D1,
            mip_level_count: 1,
            array_layer_count: 1,
        }
    );
    // D1/D2/D3 default layer count is always 1, regardless of base offset.
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 0, None, 2, None),
        ..Default::default()
    };
    assert_eq!(resolve_texture_view_defaults(&texture, &view).array_layer_count, 1);

    let mut texture = texture_2d();
    texture.dimension = TextureDimension::D3;
    texture.size = ext(8, 8, 4);
    texture.mip_level_count = 3;
    assert_eq!(
        resolve_texture_view_defaults(&texture, &default_view()),
        ResolvedTextureViewDefaults {
            format: TextureFormat::Rgba8Unorm,
            dimension: TextureViewDimension::D3,
            mip_level_count: 3,
            array_layer_count: 1,
        }
    );
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 0, None, 2, None),
        ..Default::default()
    };
    assert_eq!(resolve_texture_view_defaults(&texture, &view).array_layer_count, 1);
}

#[test]
fn resolve_defaults_cube_dimensions() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 12);

    // Cube defaults to 6 regardless of `base_array_layer`.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 0, None, 3, None),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view),
        ResolvedTextureViewDefaults {
            format: TextureFormat::Rgba8Unorm,
            dimension: TextureViewDimension::Cube,
            mip_level_count: 4,
            array_layer_count: 6,
        }
    );
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 0, None, 0, Some(3)),
        ..Default::default()
    };
    assert_eq!(resolve_texture_view_defaults(&texture, &view).array_layer_count, 3);

    // CubeArray defaults to the remaining layers.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        range: range(TextureAspect::All, 0, None, 3, None),
        ..Default::default()
    };
    assert_eq!(resolve_texture_view_defaults(&texture, &view).array_layer_count, 9);
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        range: range(TextureAspect::All, 0, None, 12, None),
        ..Default::default()
    };
    assert_eq!(resolve_texture_view_defaults(&texture, &view).array_layer_count, 0);
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        range: range(TextureAspect::All, 0, None, 20, None),
        ..Default::default()
    };
    assert_eq!(resolve_texture_view_defaults(&texture, &view).array_layer_count, 0);
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        range: range(TextureAspect::All, 0, None, 0, Some(4)),
        ..Default::default()
    };
    assert_eq!(resolve_texture_view_defaults(&texture, &view).array_layer_count, 4);

    // An explicit flat dimension ignores `base_array_layer` for the default.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2),
        range: range(TextureAspect::All, 0, None, 2, None),
        ..Default::default()
    };
    assert_eq!(resolve_texture_view_defaults(&texture, &view).array_layer_count, 1);
}

#[test]
fn resolve_defaults_format_from_aspect() {
    let mut texture = texture_2d();
    texture.format = TextureFormat::NV12;
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 2;

    let expects = [
        (TextureAspect::All, TextureFormat::NV12),
        (TextureAspect::Plane0, TextureFormat::R8Unorm),
        (TextureAspect::Plane1, TextureFormat::Rg8Unorm),
        // Invalid for NV12: falls back to the texture format.
        (TextureAspect::Plane2, TextureFormat::NV12),
        (TextureAspect::DepthOnly, TextureFormat::NV12),
    ];
    let mut i = 0;
    while i < expects.len() {
        let view = TextureViewDescriptor {
            range: range(expects[i].0, 0, None, 0, None),
            ..Default::default()
        };
        assert_eq!(
            resolve_texture_view_defaults(&texture, &view).format,
            expects[i].1
        );
        i += 1;
    }

    texture.format = TextureFormat::P010;
    let view = TextureViewDescriptor {
        range: range(TextureAspect::Plane0, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view).format,
        TextureFormat::R16Unorm
    );
    let view = TextureViewDescriptor {
        range: range(TextureAspect::Plane1, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view).format,
        TextureFormat::Rg16Unorm
    );
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view).format,
        TextureFormat::P010
    );

    texture.format = TextureFormat::Depth24PlusStencil8;
    let expects = [
        (TextureAspect::All, TextureFormat::Depth24PlusStencil8),
        (TextureAspect::StencilOnly, TextureFormat::Stencil8),
        (TextureAspect::DepthOnly, TextureFormat::Depth24Plus),
    ];
    let mut i = 0;
    while i < expects.len() {
        let view = TextureViewDescriptor {
            range: range(expects[i].0, 0, None, 0, None),
            ..Default::default()
        };
        assert_eq!(
            resolve_texture_view_defaults(&texture, &view).format,
            expects[i].1
        );
        i += 1;
    }

    texture.format = TextureFormat::Depth32FloatStencil8;
    let view = TextureViewDescriptor {
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view).format,
        TextureFormat::Stencil8
    );
    let view = TextureViewDescriptor {
        range: range(TextureAspect::DepthOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view).format,
        TextureFormat::Depth32Float
    );

    texture.format = TextureFormat::Stencil8;
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view).format,
        TextureFormat::Stencil8
    );
    let view = TextureViewDescriptor {
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view).format,
        TextureFormat::Stencil8
    );

    texture.format = TextureFormat::Depth16Unorm;
    let view = TextureViewDescriptor {
        range: range(TextureAspect::DepthOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view).format,
        TextureFormat::Depth16Unorm
    );
    let view = TextureViewDescriptor {
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view).format,
        TextureFormat::Depth16Unorm
    );

    // Color formats: `All` resolves to the format itself, invalid aspects fall
    // back to the format itself.
    texture.format = TextureFormat::Rgba8Unorm;
    let view = TextureViewDescriptor {
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view).format,
        TextureFormat::Rgba8Unorm
    );
}

#[test]
fn resolve_defaults_explicit_format_overrides_aspect_format() {
    let mut texture = texture_2d();
    texture.format = TextureFormat::NV12;
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 1;

    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Rgba8Unorm),
        range: range(TextureAspect::Plane0, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view).format,
        TextureFormat::Rgba8Unorm
    );

    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Rgba8UnormSrgb),
        ..Default::default()
    };
    assert_eq!(
        resolve_texture_view_defaults(&texture, &view).format,
        TextureFormat::Rgba8UnormSrgb
    );
}

// ---------------------------------------------------------------------------
// Usage resolution helper
// ---------------------------------------------------------------------------

#[test]
fn resolve_usage_helper_covers_defaults_subsets_and_transient() {
    let usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::COPY_SRC);

    // None and Some(empty) both default to the full texture usage.
    assert_eq!(resolve_texture_view_usage(usage, None), Ok(usage));
    assert_eq!(
        resolve_texture_view_usage(usage, Some(TextureUsages::empty())),
        Ok(usage)
    );
    assert_eq!(
        resolve_texture_view_usage(usage, Some(TextureUsages::RENDER_ATTACHMENT)),
        Ok(TextureUsages::RENDER_ATTACHMENT)
    );
    assert_eq!(
        resolve_texture_view_usage(usage, Some(usage)),
        Ok(usage)
    );
    assert_eq!(
        resolve_texture_view_usage(usage, Some(TextureUsages::COPY_DST)),
        Err(CreateTextureViewError::InvalidTextureViewUsage {
            view: TextureUsages::COPY_DST,
            texture: usage,
        })
    );
    assert_eq!(
        resolve_texture_view_usage(
            usage,
            Some(
                TextureUsages::RENDER_ATTACHMENT
                    .union(TextureUsages::COPY_DST)
            )
        ),
        Err(CreateTextureViewError::InvalidTextureViewUsage {
            view: TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::COPY_DST),
            texture: usage,
        })
    );

    let transient = TextureUsages::TRANSIENT_ATTACHMENT.union(TextureUsages::RENDER_ATTACHMENT);
    assert_eq!(resolve_texture_view_usage(transient, None), Ok(transient));
    assert_eq!(
        resolve_texture_view_usage(transient, Some(transient)),
        Ok(transient)
    );
    assert_eq!(
        resolve_texture_view_usage(transient, Some(TextureUsages::RENDER_ATTACHMENT)),
        Err(CreateTextureViewError::InvalidTransientTextureViewUsage {
            texture: transient,
            view: TextureUsages::RENDER_ATTACHMENT,
        })
    );
    assert_eq!(
        resolve_texture_view_usage(transient, Some(TextureUsages::TRANSIENT_ATTACHMENT)),
        Err(CreateTextureViewError::InvalidTransientTextureViewUsage {
            texture: transient,
            view: TextureUsages::TRANSIENT_ATTACHMENT,
        })
    );
    // A superset is not a subset: InvalidTextureViewUsage wins.
    assert_eq!(
        resolve_texture_view_usage(
            transient,
            Some(
                transient
                    .union(TextureUsages::COPY_SRC)
            )
        ),
        Err(CreateTextureViewError::InvalidTextureViewUsage {
            view: transient.union(TextureUsages::COPY_SRC),
            texture: transient,
        })
    );
}

// ---------------------------------------------------------------------------
// Valid views (golden resolved values)
// ---------------------------------------------------------------------------

#[test]
fn valid_basic_2d_view_resolves_all_fields() {
    let texture = texture_2d();
    let info = ok(check(&texture, &default_view()));

    assert_eq!(
        info,
        TextureViewInfo {
            texture_format: TextureFormat::Rgba8Unorm,
            format: TextureFormat::Rgba8Unorm,
            hal_format: TextureFormat::Rgba8Unorm,
            dimension: TextureViewDimension::D2,
            usage: base_usage(),
            range: ImageSubresourceRange {
                aspect: TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: Some(4),
                base_array_layer: 0,
                array_layer_count: Some(1),
            },
            aspects: FormatAspects::COLOR,
            sample_count: 1,
            mip_level_count: 4,
            array_layer_count: 1,
            mip_level_end: 4,
            array_layer_end: 1,
            selector: TextureViewSelector {
                base_mip_level: 0,
                mip_level_end: 4,
                base_array_layer: 0,
                array_layer_end: 1,
            },
            render_extent: Err(TextureViewNotRenderableReason::MipLevelCount(4)),
        }
    );
}

#[test]
fn valid_2d_view_single_mip_is_renderable() {
    let texture = texture_2d();

    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 0, Some(1), 0, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.mip_level_count, 1);
    assert_eq!(info.mip_level_end, 1);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    // Base mip 1 of an 8x8 mip chain is 4x4.
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 1, Some(1), 0, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.mip_level_count, 1);
    assert_eq!(info.mip_level_end, 2);
    assert_eq!(info.render_extent, Ok(ext(4, 4, 1)));
    assert_eq!(info.selector.base_mip_level, 1);
    assert_eq!(info.selector.mip_level_end, 2);

    // Base mip 2 -> 2x2; base mip 3 -> 1x1.
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 2, Some(1), 0, None),
        ..Default::default()
    };
    assert_eq!(ok(check(&texture, &view)).render_extent, Ok(ext(2, 2, 1)));
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 3, Some(1), 0, None),
        ..Default::default()
    };
    assert_eq!(ok(check(&texture, &view)).render_extent, Ok(ext(1, 1, 1)));

    // Default count from base 2 is 2 mips -> not renderable.
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 2, None, 0, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.mip_level_count, 2);
    assert_eq!(info.mip_level_end, 4);
    assert_eq!(info.render_extent, Err(TextureViewNotRenderableReason::MipLevelCount(2)));
}

#[test]
fn valid_2d_array_view_and_selector() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 6);

    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        range: range(TextureAspect::All, 1, Some(1), 2, Some(2)),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.format, TextureFormat::Rgba8Unorm);
    assert_eq!(info.dimension, TextureViewDimension::D2Array);
    assert_eq!(info.usage, base_usage());
    assert_eq!(info.mip_level_count, 1);
    assert_eq!(info.mip_level_end, 2);
    assert_eq!(info.array_layer_count, 2);
    assert_eq!(info.array_layer_end, 4);
    assert_eq!(
        info.selector,
        TextureViewSelector {
            base_mip_level: 1,
            mip_level_end: 2,
            base_array_layer: 2,
            array_layer_end: 4,
        }
    );
    assert_eq!(
        info.range,
        ImageSubresourceRange {
            aspect: TextureAspect::All,
            base_mip_level: 1,
            mip_level_count: Some(1),
            base_array_layer: 2,
            array_layer_count: Some(2),
        }
    );
    // More than one array layer requires MULTIVIEW to be renderable.
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::ArrayLayerCount(2))
    );

    // With MULTIVIEW the same view is renderable; the render extent is the
    // mip-1 plane extent with one depth/layer slice.
    let info = ok(check_in(&texture, &view, &[], &ctx_with(Features::MULTIVIEW)));
    assert_eq!(info.render_extent, Ok(ext(4, 4, 1)));

    // A full six-layer D2Array view is also renderable with MULTIVIEW.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        range: range(TextureAspect::All, 0, Some(1), 0, None),
        ..Default::default()
    };
    let info = ok(check_in(&texture, &view, &[], &ctx_with(Features::MULTIVIEW)));
    assert_eq!(info.array_layer_count, 6);
    assert_eq!(info.array_layer_end, 6);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));
}

#[test]
fn valid_d2_view_on_layered_texture() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 4);
    texture.mip_level_count = 1;

    // A flat D2 view takes exactly one layer, even from a layered texture.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2),
        range: range(TextureAspect::All, 0, None, 2, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.dimension, TextureViewDimension::D2);
    assert_eq!(info.array_layer_count, 1);
    assert_eq!(info.array_layer_end, 3);
    assert_eq!(info.selector.base_array_layer, 2);
    assert_eq!(info.selector.array_layer_end, 3);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    // The last layer is also valid.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2),
        range: range(TextureAspect::All, 0, None, 3, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.array_layer_end, 4);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));
}

#[test]
fn valid_d1_view() {
    let mut texture = texture_2d();
    texture.dimension = TextureDimension::D1;
    texture.size = ext(8, 1, 1);
    texture.mip_level_count = 1;
    texture.usage = TextureUsages::TEXTURE_BINDING.union(TextureUsages::COPY_SRC);

    let info = ok(check(&texture, &default_view()));
    assert_eq!(info.dimension, TextureViewDimension::D1);
    assert_eq!(info.format, TextureFormat::Rgba8Unorm);
    assert_eq!(info.array_layer_count, 1);
    assert_eq!(info.array_layer_end, 1);
    assert_eq!(info.mip_level_count, 1);
    assert_eq!(info.render_extent, Err(TextureViewNotRenderableReason::Usage(texture.usage)));

    // With render usage, D1 is rejected as a render dimension.
    texture.usage = TextureUsages::RENDER_ATTACHMENT;
    let info = ok(check(&texture, &default_view()));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Dimension(TextureViewDimension::D1))
    );
}

#[test]
fn valid_d3_view_and_render_extent() {
    let mut texture = texture_2d();
    texture.dimension = TextureDimension::D3;
    texture.size = ext(8, 8, 4);
    texture.mip_level_count = 3;
    texture.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);

    let info = ok(check(&texture, &default_view()));
    assert_eq!(info.format, TextureFormat::Rgba8Unorm);
    assert_eq!(info.dimension, TextureViewDimension::D3);
    assert_eq!(info.array_layer_count, 1);
    assert_eq!(info.array_layer_end, 1);
    assert_eq!(info.mip_level_count, 3);
    assert_eq!(info.mip_level_end, 3);
    assert_eq!(info.render_extent, Err(TextureViewNotRenderableReason::MipLevelCount(3)));

    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 0, Some(1), 0, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 1, Some(1), 0, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.render_extent, Ok(ext(4, 4, 1)));

    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 2, Some(1), 0, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.render_extent, Ok(ext(2, 2, 1)));
}

#[test]
fn valid_cube_view() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 6);
    texture.mip_level_count = 2;
    texture.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);

    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 0, Some(1), 0, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.format, TextureFormat::Rgba8Unorm);
    assert_eq!(info.dimension, TextureViewDimension::Cube);
    assert_eq!(info.array_layer_count, 6);
    assert_eq!(info.array_layer_end, 6);
    assert_eq!(info.mip_level_count, 1);
    assert_eq!(info.mip_level_end, 1);
    assert_eq!(
        info.selector,
        TextureViewSelector {
            base_mip_level: 0,
            mip_level_end: 1,
            base_array_layer: 0,
            array_layer_end: 6,
        }
    );
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Dimension(
            TextureViewDimension::Cube
        ))
    );

    // The default mip count (2) is still valid: Cube is not a render
    // dimension, which is reported before MipLevelCount.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.mip_level_count, 2);
    assert_eq!(info.mip_level_end, 2);
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Dimension(
            TextureViewDimension::Cube
        ))
    );
}

#[test]
fn valid_cube_array_view() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 12);
    texture.mip_level_count = 1;

    let info = ok(check(
        &texture,
        &TextureViewDescriptor {
            dimension: Some(TextureViewDimension::CubeArray),
            ..Default::default()
        },
    ));
    assert_eq!(info.dimension, TextureViewDimension::CubeArray);
    assert_eq!(info.array_layer_count, 12);
    assert_eq!(info.array_layer_end, 12);
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Dimension(
            TextureViewDimension::CubeArray
        ))
    );

    // A six-layer subset is valid.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        range: range(TextureAspect::All, 0, None, 3, Some(6)),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.array_layer_count, 6);
    assert_eq!(info.array_layer_end, 9);
    assert_eq!(info.selector.base_array_layer, 3);
    assert_eq!(info.selector.array_layer_end, 9);

    // Default count from base 6 is 6.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        range: range(TextureAspect::All, 0, None, 6, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.array_layer_count, 6);
    assert_eq!(info.array_layer_end, 12);

    // Six layers is already a valid CubeArray count.
    let mut six = texture.clone();
    six.size = ext(8, 8, 6);
    let info = ok(check(
        &six,
        &TextureViewDescriptor {
            dimension: Some(TextureViewDimension::CubeArray),
            ..Default::default()
        },
    ));
    assert_eq!(info.array_layer_count, 6);
    assert_eq!(info.array_layer_end, 6);
}

#[test]
fn valid_cube_view_on_layered_texture_with_base_layer() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 12);
    texture.mip_level_count = 1;

    // Cube's default count is 6, independent of the base layer. Layer 1..7
    // is inside the 12-layer texture.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 0, None, 1, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.array_layer_count, 6);
    assert_eq!(info.array_layer_end, 7);
    assert_eq!(info.selector.base_array_layer, 1);
    assert_eq!(info.selector.array_layer_end, 7);
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Dimension(
            TextureViewDimension::Cube
        ))
    );
}

#[test]
fn valid_depth_stencil_combined_and_component_views() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 1;
    texture.format = TextureFormat::Depth24PlusStencil8;
    texture.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);

    // Whole view: combined format is both resolved and HAL format.
    let info = ok(check(&texture, &default_view()));
    assert_eq!(info.texture_format, TextureFormat::Depth24PlusStencil8);
    assert_eq!(info.format, TextureFormat::Depth24PlusStencil8);
    assert_eq!(info.hal_format, TextureFormat::Depth24PlusStencil8);
    assert_eq!(info.aspects, FormatAspects::DEPTH_STENCIL);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    // StencilOnly: resolved Stencil8, HAL keeps the combined format.
    let view = TextureViewDescriptor {
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.format, TextureFormat::Stencil8);
    assert_eq!(info.hal_format, TextureFormat::Depth24PlusStencil8);
    assert_eq!(info.aspects, FormatAspects::STENCIL);
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Aspects(FormatAspects::STENCIL))
    );

    // DepthOnly: resolved Depth24Plus, HAL keeps the combined format.
    let view = TextureViewDescriptor {
        range: range(TextureAspect::DepthOnly, 0, None, 0, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.format, TextureFormat::Depth24Plus);
    assert_eq!(info.hal_format, TextureFormat::Depth24PlusStencil8);
    assert_eq!(info.aspects, FormatAspects::DEPTH);
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Aspects(FormatAspects::DEPTH))
    );

    // Explicit matching component formats are accepted.
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Stencil8),
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(ok(check(&texture, &view)).format, TextureFormat::Stencil8);
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Depth24Plus),
        range: range(TextureAspect::DepthOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(ok(check(&texture, &view)).format, TextureFormat::Depth24Plus);
}

#[test]
fn valid_depth32float_stencil8_views() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 1;
    texture.format = TextureFormat::Depth32FloatStencil8;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;

    let with_feature = ctx_with(Features::DEPTH32FLOAT_STENCIL8);

    let info = ok(check_in(&texture, &default_view(), &[], &with_feature));
    assert_eq!(info.format, TextureFormat::Depth32FloatStencil8);
    assert_eq!(info.hal_format, TextureFormat::Depth32FloatStencil8);
    assert_eq!(info.aspects, FormatAspects::DEPTH_STENCIL);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    let view = TextureViewDescriptor {
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    let info = ok(check_in(&texture, &view, &[], &with_feature));
    assert_eq!(info.format, TextureFormat::Stencil8);
    assert_eq!(info.hal_format, TextureFormat::Depth32FloatStencil8);
    assert_eq!(info.aspects, FormatAspects::STENCIL);
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Aspects(FormatAspects::STENCIL))
    );

    let view = TextureViewDescriptor {
        range: range(TextureAspect::DepthOnly, 0, None, 0, None),
        ..Default::default()
    };
    let info = ok(check_in(&texture, &view, &[], &with_feature));
    assert_eq!(info.format, TextureFormat::Depth32Float);
    assert_eq!(info.hal_format, TextureFormat::Depth32FloatStencil8);
    assert_eq!(info.aspects, FormatAspects::DEPTH);
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Aspects(FormatAspects::DEPTH))
    );
}

#[test]
fn valid_single_aspect_depth_and_stencil_views() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 1;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;

    // Stencil8: All and StencilOnly both resolve to Stencil8 and are
    // renderable (the view aspects equal all aspects of the texture).
    texture.format = TextureFormat::Stencil8;
    let info = ok(check(&texture, &default_view()));
    assert_eq!(info.format, TextureFormat::Stencil8);
    assert_eq!(info.aspects, FormatAspects::STENCIL);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    let view = TextureViewDescriptor {
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.format, TextureFormat::Stencil8);
    assert_eq!(info.hal_format, TextureFormat::Stencil8);
    assert_eq!(info.aspects, FormatAspects::STENCIL);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    // Single-aspect depth formats: All and DepthOnly are renderable.
    let depth_formats = [
        TextureFormat::Depth16Unorm,
        TextureFormat::Depth24Plus,
        TextureFormat::Depth32Float,
    ];
    let mut i = 0;
    while i < depth_formats.len() {
        texture.format = depth_formats[i];

        let info = ok(check(&texture, &default_view()));
        assert_eq!(info.format, depth_formats[i]);
        assert_eq!(info.hal_format, depth_formats[i]);
        assert_eq!(info.aspects, FormatAspects::DEPTH);
        assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

        let view = TextureViewDescriptor {
            range: range(TextureAspect::DepthOnly, 0, None, 0, None),
            ..Default::default()
        };
        let info = ok(check(&texture, &view));
        assert_eq!(info.format, depth_formats[i]);
        assert_eq!(info.hal_format, depth_formats[i]);
        assert_eq!(info.aspects, FormatAspects::DEPTH);
        assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

        i += 1;
    }
}

#[test]
fn valid_nv12_plane_views() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 2;
    texture.format = TextureFormat::NV12;
    texture.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);
    let nv12_ctx = ctx_with(Features::TEXTURE_FORMAT_NV12);

    // Plane 0: R8Unorm, full extents.
    let view = TextureViewDescriptor {
        range: range(TextureAspect::Plane0, 0, Some(1), 0, None),
        ..Default::default()
    };
    let info = ok(check_in(&texture, &view, &[], &nv12_ctx));
    assert_eq!(info.format, TextureFormat::R8Unorm);
    assert_eq!(info.hal_format, TextureFormat::R8Unorm);
    assert_eq!(info.dimension, TextureViewDimension::D2);
    assert_eq!(info.aspects, FormatAspects::PLANE_0);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    let view = TextureViewDescriptor {
        range: range(TextureAspect::Plane0, 1, Some(1), 0, None),
        ..Default::default()
    };
    let info = ok(check_in(&texture, &view, &[], &nv12_ctx));
    assert_eq!(info.format, TextureFormat::R8Unorm);
    assert_eq!(info.render_extent, Ok(ext(4, 4, 1)));

    // Plane 1: Rg8Unorm, half width and height.
    let view = TextureViewDescriptor {
        range: range(TextureAspect::Plane1, 0, Some(1), 0, None),
        ..Default::default()
    };
    let info = ok(check_in(&texture, &view, &[], &nv12_ctx));
    assert_eq!(info.format, TextureFormat::Rg8Unorm);
    assert_eq!(info.hal_format, TextureFormat::Rg8Unorm);
    assert_eq!(info.aspects, FormatAspects::PLANE_1);
    assert_eq!(info.render_extent, Ok(ext(4, 4, 1)));

    let view = TextureViewDescriptor {
        range: range(TextureAspect::Plane1, 1, Some(1), 0, None),
        ..Default::default()
    };
    let info = ok(check_in(&texture, &view, &[], &nv12_ctx));
    assert_eq!(info.format, TextureFormat::Rg8Unorm);
    assert_eq!(info.render_extent, Ok(ext(2, 2, 1)));

    // Explicit matching plane formats are accepted without view_formats.
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::R8Unorm),
        range: range(TextureAspect::Plane0, 0, Some(1), 0, None),
        ..Default::default()
    };
    assert_eq!(
        ok(check_in(&texture, &view, &[], &nv12_ctx)).format,
        TextureFormat::R8Unorm
    );
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Rg8Unorm),
        range: range(TextureAspect::Plane1, 0, Some(1), 0, None),
        ..Default::default()
    };
    assert_eq!(
        ok(check_in(&texture, &view, &[], &nv12_ctx)).format,
        TextureFormat::Rg8Unorm
    );

    // Default mip count is 2 -> validation succeeds, not renderable.
    let view = TextureViewDescriptor {
        range: range(TextureAspect::Plane0, 0, None, 0, None),
        ..Default::default()
    };
    let info = ok(check_in(&texture, &view, &[], &nv12_ctx));
    assert_eq!(info.mip_level_count, 2);
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::MipLevelCount(2))
    );
}

#[test]
fn valid_p010_plane_views() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 1;
    texture.format = TextureFormat::P010;
    texture.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);
    // Plane views resolve to R16Unorm / Rg16Unorm, which require the 16-bit
    // normalized format feature in addition to the P010 texture feature.
    let p010_ctx = ctx_with(
        Features::TEXTURE_FORMAT_P010.union(Features::TEXTURE_FORMAT_16BIT_NORM),
    );

    let view = TextureViewDescriptor {
        range: range(TextureAspect::Plane0, 0, None, 0, None),
        ..Default::default()
    };
    let info = ok(check_in(&texture, &view, &[], &p010_ctx));
    assert_eq!(info.format, TextureFormat::R16Unorm);
    assert_eq!(info.hal_format, TextureFormat::R16Unorm);
    assert_eq!(info.aspects, FormatAspects::PLANE_0);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    let view = TextureViewDescriptor {
        range: range(TextureAspect::Plane1, 0, None, 0, None),
        ..Default::default()
    };
    let info = ok(check_in(&texture, &view, &[], &p010_ctx));
    assert_eq!(info.format, TextureFormat::Rg16Unorm);
    assert_eq!(info.hal_format, TextureFormat::Rg16Unorm);
    assert_eq!(info.aspects, FormatAspects::PLANE_1);
    assert_eq!(info.render_extent, Ok(ext(4, 4, 1)));

    let view = TextureViewDescriptor {
        format: Some(TextureFormat::R16Unorm),
        range: range(TextureAspect::Plane0, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        ok(check_in(&texture, &view, &[], &p010_ctx)).format,
        TextureFormat::R16Unorm
    );
}

#[test]
fn valid_srgb_view_format_reinterpretation() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 1;

    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Rgba8UnormSrgb),
        ..Default::default()
    };
    let info = ok(check_in(
        &texture,
        &view,
        &[TextureFormat::Rgba8UnormSrgb],
        &ctx(),
    ));
    assert_eq!(info.texture_format, TextureFormat::Rgba8Unorm);
    assert_eq!(info.format, TextureFormat::Rgba8UnormSrgb);
    assert_eq!(info.hal_format, TextureFormat::Rgba8UnormSrgb);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    // Declared view formats do not change the default view format.
    let info = ok(check_in(
        &texture,
        &default_view(),
        &[TextureFormat::Rgba8UnormSrgb],
        &ctx(),
    ));
    assert_eq!(info.format, TextureFormat::Rgba8Unorm);

    // Bgra sRGB pair.
    texture.format = TextureFormat::Bgra8Unorm;
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Bgra8UnormSrgb),
        ..Default::default()
    };
    let info = ok(check_in(
        &texture,
        &view,
        &[TextureFormat::Bgra8UnormSrgb],
        &ctx(),
    ));
    assert_eq!(info.format, TextureFormat::Bgra8UnormSrgb);
    assert_eq!(info.hal_format, TextureFormat::Bgra8UnormSrgb);

    // Compressed sRGB pair: the resolved format needs TEXTURE_COMPRESSION_BC.
    let mut bc = texture_2d();
    bc.size = ext(8, 8, 1);
    bc.mip_level_count = 1;
    bc.format = TextureFormat::Bc1RgbaUnorm;
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Bc1RgbaUnormSrgb),
        ..Default::default()
    };
    let info = ok(check_in(
        &bc,
        &view,
        &[TextureFormat::Bc1RgbaUnormSrgb],
        &ctx_with(Features::TEXTURE_COMPRESSION_BC),
    ));
    assert_eq!(info.format, TextureFormat::Bc1RgbaUnormSrgb);
    assert_eq!(info.hal_format, TextureFormat::Bc1RgbaUnormSrgb);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));
}

#[test]
fn valid_swizzle_with_feature() {
    let mut texture = texture_2d();
    texture.mip_level_count = 1;

    let swizzle = swizzle_ag01();
    let view = TextureViewDescriptor {
        swizzle,
        ..Default::default()
    };
    let info = ok(check_in(
        &texture,
        &view,
        &[],
        &ctx_with(Features::TEXTURE_COMPONENT_SWIZZLE),
    ));
    assert_eq!(info.usage, base_usage());
    assert_eq!(info.format, TextureFormat::Rgba8Unorm);
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Swizzle(swizzle))
    );

    // Identity swizzle needs no feature and stays renderable.
    let info = ok(check(&texture, &default_view()));
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));
}

#[test]
fn valid_multisampled_2d_view() {
    let mut texture = texture_2d();
    texture.size = ext(4, 4, 1);
    texture.mip_level_count = 1;
    texture.sample_count = 4;
    texture.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);

    let info = ok(check(&texture, &default_view()));
    assert_eq!(info.format, TextureFormat::Rgba8Unorm);
    assert_eq!(info.dimension, TextureViewDimension::D2);
    assert_eq!(info.sample_count, 4);
    assert_eq!(info.array_layer_count, 1);
    assert_eq!(info.mip_level_count, 1);
    assert_eq!(info.render_extent, Ok(ext(4, 4, 1)));

    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.sample_count, 4);
    assert_eq!(info.render_extent, Ok(ext(4, 4, 1)));
}

#[test]
fn valid_multisampled_array_view_with_features() {
    let mut texture = texture_2d();
    texture.size = ext(4, 4, 2);
    texture.mip_level_count = 1;
    texture.sample_count = 4;
    texture.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);

    // D2Array is allowed with MULTISAMPLE_ARRAY; the default view dimension
    // of a two-layer texture is D2Array.
    let ctx = ctx_with(Features::MULTISAMPLE_ARRAY.union(Features::MULTIVIEW));
    let info = ok(check_in(&texture, &default_view(), &[], &ctx));
    assert_eq!(info.dimension, TextureViewDimension::D2Array);
    assert_eq!(info.sample_count, 4);
    assert_eq!(info.array_layer_count, 2);
    assert_eq!(info.array_layer_end, 2);
    assert_eq!(info.render_extent, Ok(ext(4, 4, 1)));

    // Without MULTIVIEW the view is still valid, just not renderable.
    let ctx = ctx_with(Features::MULTISAMPLE_ARRAY);
    let info = ok(check_in(&texture, &default_view(), &[], &ctx));
    assert_eq!(info.dimension, TextureViewDimension::D2Array);
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::ArrayLayerCount(2))
    );

    // An explicit D2 view takes one layer and needs no MULTISAMPLE_ARRAY.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.dimension, TextureViewDimension::D2);
    assert_eq!(info.array_layer_count, 1);
    assert_eq!(info.render_extent, Ok(ext(4, 4, 1)));
}

#[test]
fn valid_transient_view_usages() {
    let mut texture = texture_2d();
    texture.mip_level_count = 1;
    texture.size = ext(8, 8, 1);
    texture.usage = TextureUsages::TRANSIENT_ATTACHMENT.union(TextureUsages::RENDER_ATTACHMENT);
    let transient = texture.usage;

    // Default, explicit empty and explicit equal usages all resolve to the
    // full transient usage.
    let info = ok(check(&texture, &default_view()));
    assert_eq!(info.usage, transient);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    let view = TextureViewDescriptor {
        usage: Some(TextureUsages::empty()),
        ..Default::default()
    };
    assert_eq!(ok(check(&texture, &view)).usage, transient);

    let view = TextureViewDescriptor {
        usage: Some(transient),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.usage, transient);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));
}

// ---------------------------------------------------------------------------
// Swizzle feature and usage errors
// ---------------------------------------------------------------------------

#[test]
fn swizzle_feature_missing_is_reported_before_anything_else() {
    let mut texture = texture_2d();
    texture.mip_level_count = 1;

    // This view violates usage, aspect and mip rules too, but the swizzle
    // feature check runs first.
    let view = TextureViewDescriptor {
        usage: Some(TextureUsages::COPY_DST),
        range: range(TextureAspect::StencilOnly, 0, Some(0), 0, None),
        swizzle: swizzle_ag01(),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::MissingFeatures(Features::TEXTURE_COMPONENT_SWIZZLE)
    );

    // Other features do not satisfy the swizzle requirement.
    let other_features = ctx_with(
        Features::MULTIVIEW
            .union(Features::MULTISAMPLE_ARRAY)
            .union(Features::TEXTURE_FORMAT_NV12),
    );
    assert_eq!(
        err(check_in(&texture, &view, &[], &other_features)),
        CreateTextureViewError::MissingFeatures(Features::TEXTURE_COMPONENT_SWIZZLE)
    );

    // With the feature enabled, the next check (usage) is the reported error.
    let swizzle_ctx = ctx_with(Features::TEXTURE_COMPONENT_SWIZZLE);
    assert_eq!(
        err(check_in(&texture, &view, &[], &swizzle_ctx)),
        CreateTextureViewError::InvalidTextureViewUsage {
            view: TextureUsages::COPY_DST,
            texture: base_usage(),
        }
    );

    // An identity swizzle needs no feature: usage is reported right away.
    let view = TextureViewDescriptor {
        usage: Some(TextureUsages::COPY_DST),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidTextureViewUsage {
            view: TextureUsages::COPY_DST,
            texture: base_usage(),
        }
    );
}

#[test]
fn invalid_view_usage_when_not_a_subset() {
    let mut texture = texture_2d();
    texture.mip_level_count = 1;
    texture.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::COPY_SRC);
    let texture_usage = texture.usage;

    let view = TextureViewDescriptor {
        usage: Some(TextureUsages::COPY_DST),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidTextureViewUsage {
            view: TextureUsages::COPY_DST,
            texture: texture_usage,
        }
    );

    // The payload carries the requested usage exactly, including a bit that
    // was never a valid texture usage: view validation has no unknown-bit
    // check of its own (texture creation does that).
    let unknown = TextureUsages(1 << 30);
    let view = TextureViewDescriptor {
        usage: Some(unknown),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidTextureViewUsage {
            view: unknown,
            texture: texture_usage,
        }
    );

    let view = TextureViewDescriptor {
        usage: Some(TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::COPY_DST)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidTextureViewUsage {
            view: TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::COPY_DST),
            texture: texture_usage,
        }
    );

    // A valid subset is accepted and kept as the resolved usage.
    let view = TextureViewDescriptor {
        usage: Some(TextureUsages::RENDER_ATTACHMENT),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.usage, TextureUsages::RENDER_ATTACHMENT);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    // Some(empty) defaults to the texture's full usage.
    let view = TextureViewDescriptor {
        usage: Some(TextureUsages::empty()),
        ..Default::default()
    };
    assert_eq!(ok(check(&texture, &view)).usage, texture_usage);
}

#[test]
fn transient_view_usage_must_equal_texture_usage() {
    let mut texture = texture_2d();
    texture.mip_level_count = 1;
    texture.size = ext(8, 8, 1);
    let transient = TextureUsages::TRANSIENT_ATTACHMENT.union(TextureUsages::RENDER_ATTACHMENT);
    texture.usage = transient;

    // Any non-empty proper subset is rejected as a transient mismatch.
    let subsets = [
        TextureUsages::RENDER_ATTACHMENT,
        TextureUsages::TRANSIENT_ATTACHMENT,
    ];
    let mut i = 0;
    while i < subsets.len() {
        let view = TextureViewDescriptor {
            usage: Some(subsets[i]),
            ..Default::default()
        };
        assert_eq!(
            err(check(&texture, &view)),
            CreateTextureViewError::InvalidTransientTextureViewUsage {
                texture: transient,
                view: subsets[i],
            }
        );
        i += 1;
    }

    // A non-subset reports InvalidTextureViewUsage first, including a
    // transient usage that adds an unrelated bit.
    let view = TextureViewDescriptor {
        usage: Some(TextureUsages::COPY_SRC),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidTextureViewUsage {
            view: TextureUsages::COPY_SRC,
            texture: transient,
        }
    );
    let view = TextureViewDescriptor {
        usage: Some(transient.union(TextureUsages::COPY_SRC)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidTextureViewUsage {
            view: transient.union(TextureUsages::COPY_SRC),
            texture: transient,
        }
    );

    // None, Some(empty) and an equal explicit usage all pass.
    let info = ok(check(&texture, &default_view()));
    assert_eq!(info.usage, transient);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    // Upstream checks equality, not just the transient bits: a transient
    // texture with an extra bit requires the view to carry that bit too.
    let mut extra = texture.clone();
    extra.usage = transient.union(TextureUsages::COPY_SRC);
    let view = TextureViewDescriptor {
        usage: Some(transient),
        ..Default::default()
    };
    assert_eq!(
        err(check(&extra, &view)),
        CreateTextureViewError::InvalidTransientTextureViewUsage {
            texture: extra.usage,
            view: transient,
        }
    );
    let view = TextureViewDescriptor {
        usage: Some(extra.usage),
        ..Default::default()
    };
    let info = ok(check(&extra, &view));
    assert_eq!(info.usage, extra.usage);
}

#[test]
fn usage_errors_precede_format_feature_and_aspect_checks() {
    let mut texture = texture_2d();
    texture.mip_level_count = 1;

    let view = TextureViewDescriptor {
        usage: Some(TextureUsages::STORAGE_BINDING),
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    // STORAGE_BINDING is not in the texture usage; format features (empty)
    // and the invalid aspect are not reached.
    assert_eq!(
        err(check_in(&texture, &view, &[], &ctx_allowed(TextureUsages::empty()))),
        CreateTextureViewError::InvalidTextureViewUsage {
            view: TextureUsages::STORAGE_BINDING,
            texture: base_usage(),
        }
    );

    // Usage resolution happens before the resolved format's required
    // features are checked: a bad usage on a feature-gated format reports the
    // usage error.
    let mut nv12 = texture.clone();
    nv12.format = TextureFormat::NV12;
    let view = TextureViewDescriptor {
        usage: Some(TextureUsages::COPY_DST),
        ..Default::default()
    };
    assert_eq!(
        err(check(&nv12, &view)),
        CreateTextureViewError::InvalidTextureViewUsage {
            view: TextureUsages::COPY_DST,
            texture: base_usage(),
        }
    );
}

#[test]
fn invalid_transient_usage_precedes_format_checks() {
    let mut texture = texture_2d();
    texture.mip_level_count = 1;
    texture.usage = TextureUsages::TRANSIENT_ATTACHMENT.union(TextureUsages::RENDER_ATTACHMENT);
    let view = TextureViewDescriptor {
        usage: Some(TextureUsages::RENDER_ATTACHMENT),
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(&texture, &view, &[], &ctx_allowed(TextureUsages::empty()))),
        CreateTextureViewError::InvalidTransientTextureViewUsage {
            texture: texture.usage,
            view: TextureUsages::RENDER_ATTACHMENT,
        }
    );
}

// ---------------------------------------------------------------------------
// Format feature checks
// ---------------------------------------------------------------------------

#[test]
fn format_not_renderable() {
    let mut texture = texture_2d();
    texture.mip_level_count = 1;

    // The default view usage contains RENDER_ATTACHMENT; the format does not
    // allow it.
    let allowed = TextureUsages::TEXTURE_BINDING.union(TextureUsages::COPY_SRC);
    assert_eq!(
        err(check_in(&texture, &default_view(), &[], &ctx_allowed(allowed))),
        CreateTextureViewError::TextureViewFormatNotRenderable(TextureFormat::Rgba8Unorm)
    );
    assert_eq!(
        err(check_in(&texture, &default_view(), &[], &ctx_allowed(TextureUsages::empty()))),
        CreateTextureViewError::TextureViewFormatNotRenderable(TextureFormat::Rgba8Unorm)
    );

    // A view usage without RENDER_ATTACHMENT is unaffected by the missing
    // renderable flag; it is valid but not renderable.
    let view = TextureViewDescriptor {
        usage: Some(TextureUsages::TEXTURE_BINDING),
        ..Default::default()
    };
    let info = ok(check_in(&texture, &view, &[], &ctx_allowed(TextureUsages::empty())));
    assert_eq!(info.usage, TextureUsages::TEXTURE_BINDING);
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Usage(TextureUsages::TEXTURE_BINDING))
    );

    // The error payload is the resolved view format, not the texture format.
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Rgba8UnormSrgb),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(
            &texture,
            &view,
            &[TextureFormat::Rgba8UnormSrgb],
            &ctx_allowed(TextureUsages::empty())
        )),
        CreateTextureViewError::TextureViewFormatNotRenderable(TextureFormat::Rgba8UnormSrgb)
    );
}

#[test]
fn format_not_storage() {
    let mut texture = texture_2d();
    texture.mip_level_count = 1;
    texture.usage = TextureUsages::RENDER_ATTACHMENT
        .union(TextureUsages::STORAGE_BINDING)
        .union(TextureUsages::TEXTURE_BINDING);

    // STORAGE_BINDING is not in the format's allowed usages.
    let allowed = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);
    assert_eq!(
        err(check_in(&texture, &default_view(), &[], &ctx_allowed(allowed))),
        CreateTextureViewError::TextureViewFormatNotStorage(TextureFormat::Rgba8Unorm)
    );

    // View usage narrowing to RENDER_ATTACHMENT avoids the storage check.
    let view = TextureViewDescriptor {
        usage: Some(TextureUsages::RENDER_ATTACHMENT),
        ..Default::default()
    };
    let info = ok(check_in(&texture, &view, &[], &ctx_allowed(allowed)));
    assert_eq!(info.usage, TextureUsages::RENDER_ATTACHMENT);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    // View usage narrowing to STORAGE_BINDING reports the storage error.
    let view = TextureViewDescriptor {
        usage: Some(TextureUsages::STORAGE_BINDING),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(&texture, &view, &[], &ctx_allowed(allowed))),
        CreateTextureViewError::TextureViewFormatNotStorage(TextureFormat::Rgba8Unorm)
    );

    // When both renderable and storage flags are missing, the renderable
    // check runs first.
    assert_eq!(
        err(check_in(&texture, &default_view(), &[], &ctx_allowed(TextureUsages::empty()))),
        CreateTextureViewError::TextureViewFormatNotRenderable(TextureFormat::Rgba8Unorm)
    );
    let view = TextureViewDescriptor {
        usage: Some(TextureUsages::STORAGE_BINDING),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(&texture, &view, &[], &ctx_allowed(TextureUsages::empty()))),
        CreateTextureViewError::TextureViewFormatNotStorage(TextureFormat::Rgba8Unorm)
    );
}

#[test]
fn format_checks_use_resolved_view_format() {
    let mut texture = texture_2d();
    texture.mip_level_count = 1;
    texture.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::STORAGE_BINDING);

    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Rgba8UnormSrgb),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(
            &texture,
            &view,
            &[TextureFormat::Rgba8UnormSrgb],
            &ctx_allowed(TextureUsages::empty())
        )),
        CreateTextureViewError::TextureViewFormatNotRenderable(TextureFormat::Rgba8UnormSrgb)
    );

    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Rgba8UnormSrgb),
        usage: Some(TextureUsages::STORAGE_BINDING),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(
            &texture,
            &view,
            &[TextureFormat::Rgba8UnormSrgb],
            &ctx_allowed(TextureUsages::RENDER_ATTACHMENT)
        )),
        CreateTextureViewError::TextureViewFormatNotStorage(TextureFormat::Rgba8UnormSrgb)
    );
}

#[test]
fn format_feature_checks_precede_aspect_validity_and_multiplanar_check() {
    let mut texture = texture_2d();
    texture.mip_level_count = 1;

    // Empty allowed usages: NotRenderable precedes the invalid aspect.
    let view = TextureViewDescriptor {
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(&texture, &view, &[], &ctx_allowed(TextureUsages::empty()))),
        CreateTextureViewError::TextureViewFormatNotRenderable(TextureFormat::Rgba8Unorm)
    );

    // NV12 with All aspect: the renderable check happens before
    // MultiplanarFullTexture.
    let mut nv12 = texture_2d();
    nv12.mip_level_count = 1;
    nv12.format = TextureFormat::NV12;
    nv12.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);
    assert_eq!(
        err(check_in(
            &nv12,
            &default_view(),
            &[],
            &ctx_both(Features::TEXTURE_FORMAT_NV12, TextureUsages::empty())
        )),
        CreateTextureViewError::TextureViewFormatNotRenderable(TextureFormat::NV12)
    );
    assert_eq!(
        err(check_in(
            &nv12,
            &default_view(),
            &[],
            &ctx_with(Features::TEXTURE_FORMAT_NV12)
        )),
        CreateTextureViewError::MultiplanarFullTexture(TextureFormat::NV12)
    );
}

#[test]
fn required_features_of_resolved_format_are_checked_before_aspect_validity() {
    let mut texture = texture_2d();
    texture.mip_level_count = 1;

    // Resolved Bc1RgbaUnorm requires TEXTURE_COMPRESSION_BC. Even with an
    // invalid aspect, the feature error is reported first (upstream
    // describe_format_features runs before aspect validation).
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Bc1RgbaUnorm),
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(
            &texture,
            &view,
            &[TextureFormat::Bc1RgbaUnorm],
            &ctx()
        )),
        CreateTextureViewError::MissingFeatures(Features::TEXTURE_COMPRESSION_BC)
    );

    // With the feature enabled, the invalid aspect is reported.
    assert_eq!(
        err(check_in(
            &texture,
            &view,
            &[TextureFormat::Bc1RgbaUnorm],
            &ctx_with(Features::TEXTURE_COMPRESSION_BC)
        )),
        CreateTextureViewError::InvalidAspect {
            texture_format: TextureFormat::Rgba8Unorm,
            requested_aspect: TextureAspect::StencilOnly,
        }
    );

    // A P010 plane view resolves to R16Unorm, which needs the 16-bit norm
    // feature even though the texture format itself is P010.
    let mut p010 = texture_2d();
    p010.size = ext(8, 8, 1);
    p010.mip_level_count = 1;
    p010.format = TextureFormat::P010;
    let view = TextureViewDescriptor {
        range: range(TextureAspect::Plane0, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(
            &p010,
            &view,
            &[],
            &ctx_with(Features::TEXTURE_FORMAT_P010)
        )),
        CreateTextureViewError::MissingFeatures(Features::TEXTURE_FORMAT_16BIT_NORM)
    );
    assert_eq!(
        ok(check_in(
            &p010,
            &view,
            &[],
            &ctx_with(
                Features::TEXTURE_FORMAT_P010.union(Features::TEXTURE_FORMAT_16BIT_NORM)
            )
        ))
        .format,
        TextureFormat::R16Unorm
    );

    // Depth32FloatStencil8 needs its feature for the combined default format.
    let mut ds = texture_2d();
    ds.size = ext(8, 8, 1);
    ds.mip_level_count = 1;
    ds.format = TextureFormat::Depth32FloatStencil8;
    assert_eq!(
        err(check(&ds, &default_view())),
        CreateTextureViewError::MissingFeatures(Features::DEPTH32FLOAT_STENCIL8)
    );
    assert_eq!(
        ok(check_in(
            &ds,
            &default_view(),
            &[],
            &ctx_with(Features::DEPTH32FLOAT_STENCIL8)
        ))
        .format,
        TextureFormat::Depth32FloatStencil8
    );

    // A StencilOnly view resolves to Stencil8, which has no required
    // feature. Upstream's describe_format_features checks the resolved
    // format, so this passes even with an empty feature set (a real texture
    // of this format could not have been created without the feature, so
    // the case is only reachable in a standalone view validation).
    let view = TextureViewDescriptor {
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        ok(check(&ds, &view)).format,
        TextureFormat::Stencil8
    );

    // NV12 with All aspect and no features: the resolved NV12 format's
    // feature error is reported before MultiplanarFullTexture.
    let mut nv12 = texture_2d();
    nv12.mip_level_count = 1;
    nv12.format = TextureFormat::NV12;
    assert_eq!(
        err(check(&nv12, &default_view())),
        CreateTextureViewError::MissingFeatures(Features::TEXTURE_FORMAT_NV12)
    );
}

// ---------------------------------------------------------------------------
// Aspect validity and multi-planar rules
// ---------------------------------------------------------------------------

#[test]
fn invalid_aspect_for_color_format() {
    let mut texture = texture_2d();
    texture.mip_level_count = 1;

    let aspects = [
        TextureAspect::DepthOnly,
        TextureAspect::StencilOnly,
        TextureAspect::Plane0,
        TextureAspect::Plane1,
        TextureAspect::Plane2,
    ];
    let mut i = 0;
    while i < aspects.len() {
        let view = TextureViewDescriptor {
            range: range(aspects[i], 0, None, 0, None),
            ..Default::default()
        };
        assert_eq!(
            err(check(&texture, &view)),
            CreateTextureViewError::InvalidAspect {
                texture_format: TextureFormat::Rgba8Unorm,
                requested_aspect: aspects[i],
            }
        );
        i += 1;
    }
}

#[test]
fn invalid_aspect_for_depth_stencil_and_multiplanar_formats() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 1;

    // Stencil8 has only the stencil aspect.
    texture.format = TextureFormat::Stencil8;
    let view = TextureViewDescriptor {
        range: range(TextureAspect::DepthOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidAspect {
            texture_format: TextureFormat::Stencil8,
            requested_aspect: TextureAspect::DepthOnly,
        }
    );

    // Depth16Unorm has only the depth aspect.
    texture.format = TextureFormat::Depth16Unorm;
    let view = TextureViewDescriptor {
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidAspect {
            texture_format: TextureFormat::Depth16Unorm,
            requested_aspect: TextureAspect::StencilOnly,
        }
    );

    // Combined depth-stencil formats have no planes.
    texture.format = TextureFormat::Depth24PlusStencil8;
    let view = TextureViewDescriptor {
        range: range(TextureAspect::Plane0, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidAspect {
            texture_format: TextureFormat::Depth24PlusStencil8,
            requested_aspect: TextureAspect::Plane0,
        }
    );

    // NV12 has planes 0 and 1 only.
    texture.format = TextureFormat::NV12;
    let nv12_ctx = ctx_with(Features::TEXTURE_FORMAT_NV12);
    let aspects = [
        TextureAspect::Plane2,
        TextureAspect::DepthOnly,
        TextureAspect::StencilOnly,
    ];
    let mut i = 0;
    while i < aspects.len() {
        let view = TextureViewDescriptor {
            range: range(aspects[i], 0, None, 0, None),
            ..Default::default()
        };
        assert_eq!(
            err(check_in(&texture, &view, &[], &nv12_ctx)),
            CreateTextureViewError::InvalidAspect {
                texture_format: TextureFormat::NV12,
                requested_aspect: aspects[i],
            }
        );
        i += 1;
    }

    // P010 likewise.
    texture.format = TextureFormat::P010;
    let p010_ctx = ctx_with(Features::TEXTURE_FORMAT_P010);
    let view = TextureViewDescriptor {
        range: range(TextureAspect::Plane2, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(&texture, &view, &[], &p010_ctx)),
        CreateTextureViewError::InvalidAspect {
            texture_format: TextureFormat::P010,
            requested_aspect: TextureAspect::Plane2,
        }
    );
}

#[test]
fn multiplanar_all_is_invalid() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 1;
    texture.format = TextureFormat::NV12;
    texture.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);
    let nv12_ctx = ctx_with(Features::TEXTURE_FORMAT_NV12);

    // Default view: All aspect, resolved format NV12 (multi-planar).
    assert_eq!(
        err(check_in(&texture, &default_view(), &[], &nv12_ctx)),
        CreateTextureViewError::MultiplanarFullTexture(TextureFormat::NV12)
    );

    // Explicit NV12 view format: same error.
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::NV12),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(&texture, &view, &[], &nv12_ctx)),
        CreateTextureViewError::MultiplanarFullTexture(TextureFormat::NV12)
    );

    // P010 with All aspect.
    let mut p010 = texture.clone();
    p010.format = TextureFormat::P010;
    assert_eq!(
        err(check_in(
            &p010,
            &default_view(),
            &[],
            &ctx_with(Features::TEXTURE_FORMAT_P010)
        )),
        CreateTextureViewError::MultiplanarFullTexture(TextureFormat::P010)
    );
}

#[test]
fn multiplanar_check_uses_resolved_format_like_upstream() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 1;
    texture.format = TextureFormat::NV12;
    texture.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);
    let nv12_ctx = ctx_with(Features::TEXTURE_FORMAT_NV12);

    // Upstream tests `resolved_format.is_multi_planar_format()`, not the
    // texture format. With a non-multi-planar explicit format and All aspect,
    // the multi-planar check is skipped and membership is checked next.
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::R8Unorm),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(&texture, &view, &[], &nv12_ctx)),
        CreateTextureViewError::FormatReinterpretation {
            texture: TextureFormat::NV12,
            view: TextureFormat::R8Unorm,
        }
    );

    // With the resolved format listed in view_formats, upstream's order
    // accepts this view. (A validated texture could never list R8Unorm for
    // NV12, because texture creation requires sRGB-sibling compatibility.)
    // The texture has RENDER_ATTACHMENT, so the render extent runs on the
    // source-faithful odd path where upstream would compute
    // `aspect.to_plane() == None` on a multi-planar texture and panic; the
    // port's total fallback is covered by the test below.
    let info = ok(check_in(
        &texture,
        &view,
        &[TextureFormat::R8Unorm],
        &ctx_with(Features::TEXTURE_FORMAT_NV12)
    ));
    assert_eq!(info.format, TextureFormat::R8Unorm);
    assert_eq!(info.aspects, FormatAspects::PLANE_0.union(FormatAspects::PLANE_1));

    // A multi-planar explicit format that differs from the texture format is
    // still rejected by MultiplanarFullTexture before any membership check.
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::P010),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(
            &texture,
            &view,
            &[],
            &ctx_with(
                Features::TEXTURE_FORMAT_NV12.union(Features::TEXTURE_FORMAT_P010)
            )
        )),
        CreateTextureViewError::MultiplanarFullTexture(TextureFormat::P010)
    );
}

#[test]
fn multiplanar_all_resolved_nonplanar_render_extent_is_total() {
    // This is the source-faithful odd path described in the module docs:
    // All aspect + non-multi-planar resolved format on a multi-planar texture
    // is accepted by create_view_inner if the format is listed in
    // view_formats. Upstream would then panic in compute_render_extent when
    // the view is renderable; the port returns the un-subsampled mip extent
    // instead of aborting.
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 1;
    texture.format = TextureFormat::NV12;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;

    let view = TextureViewDescriptor {
        format: Some(TextureFormat::R8Unorm),
        ..Default::default()
    };
    let info = ok(check_in(
        &texture,
        &view,
        &[TextureFormat::R8Unorm],
        &ctx_with(Features::TEXTURE_FORMAT_NV12)
    ));
    assert_eq!(
        info.render_extent,
        Ok(ext(8, 8, 1)),
        "total fallback is the mip extent with depth 1"
    );
}

// ---------------------------------------------------------------------------
// Reinterpretation rules
// ---------------------------------------------------------------------------

#[test]
fn format_reinterpretation_requires_view_formats_membership() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 1;

    let srgb_view = TextureViewDescriptor {
        format: Some(TextureFormat::Rgba8UnormSrgb),
        ..Default::default()
    };

    // Not listed -> error.
    assert_eq!(
        err(check(&texture, &srgb_view)),
        CreateTextureViewError::FormatReinterpretation {
            texture: TextureFormat::Rgba8Unorm,
            view: TextureFormat::Rgba8UnormSrgb,
        }
    );

    // Listed -> accepted.
    assert_eq!(
        ok(check_in(&texture, &srgb_view, &[TextureFormat::Rgba8UnormSrgb], &ctx())).format,
        TextureFormat::Rgba8UnormSrgb
    );

    // Membership is exact: another sRGB format in the list does not help.
    assert_eq!(
        err(check_in(
            &texture,
            &srgb_view,
            &[TextureFormat::Bgra8UnormSrgb],
            &ctx()
        )),
        CreateTextureViewError::FormatReinterpretation {
            texture: TextureFormat::Rgba8Unorm,
            view: TextureFormat::Rgba8UnormSrgb,
        }
    );
    let bgra_view = TextureViewDescriptor {
        format: Some(TextureFormat::Bgra8UnormSrgb),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(
            &texture,
            &bgra_view,
            &[TextureFormat::Rgba8UnormSrgb],
            &ctx()
        )),
        CreateTextureViewError::FormatReinterpretation {
            texture: TextureFormat::Rgba8Unorm,
            view: TextureFormat::Bgra8UnormSrgb,
        }
    );

    // A list with several entries: any exact match works.
    assert_eq!(
        ok(check_in(
            &texture,
            &srgb_view,
            &[
                TextureFormat::Bgra8UnormSrgb,
                TextureFormat::Rgba8UnormSrgb
            ],
            &ctx()
        ))
        .format,
        TextureFormat::Rgba8UnormSrgb
    );

    // The texture's own format needs no list entry.
    let same_view = TextureViewDescriptor {
        format: Some(TextureFormat::Rgba8Unorm),
        ..Default::default()
    };
    assert_eq!(
        ok(check_in(&texture, &same_view, &[], &ctx())).format,
        TextureFormat::Rgba8Unorm
    );
    assert_eq!(
        ok(check_in(&texture, &default_view(), &[], &ctx())).format,
        TextureFormat::Rgba8Unorm
    );

    // Different non-sRGB format without listing -> error.
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Bgra8Unorm),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::FormatReinterpretation {
            texture: TextureFormat::Rgba8Unorm,
            view: TextureFormat::Bgra8Unorm,
        }
    );

    // Bgra8Unorm -> Bgra8UnormSrgb pair.
    let mut bgra = texture.clone();
    bgra.format = TextureFormat::Bgra8Unorm;
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Bgra8UnormSrgb),
        ..Default::default()
    };
    assert_eq!(
        err(check(&bgra, &view)),
        CreateTextureViewError::FormatReinterpretation {
            texture: TextureFormat::Bgra8Unorm,
            view: TextureFormat::Bgra8UnormSrgb,
        }
    );
    assert_eq!(
        ok(check_in(
            &bgra,
            &view,
            &[TextureFormat::Bgra8UnormSrgb],
            &ctx()
        ))
        .format,
        TextureFormat::Bgra8UnormSrgb
    );
}

#[test]
fn format_reinterpretation_precedes_multisampled_dimension_check() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 6);
    texture.mip_level_count = 1;
    texture.sample_count = 4;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;

    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Rgba8UnormSrgb),
        dimension: Some(TextureViewDimension::Cube),
        ..Default::default()
    };
    // Reinterpretation is checked before the multisampled dimension rule.
    assert_eq!(
        err(check_in(
            &texture,
            &view,
            &[],
            &ctx_with(Features::MULTISAMPLE_ARRAY)
        )),
        CreateTextureViewError::FormatReinterpretation {
            texture: TextureFormat::Rgba8Unorm,
            view: TextureFormat::Rgba8UnormSrgb,
        }
    );
    // With the format listed, the multisampled dimension error is next.
    assert_eq!(
        err(check_in(
            &texture,
            &view,
            &[TextureFormat::Rgba8UnormSrgb],
            &ctx_with(Features::MULTISAMPLE_ARRAY)
        )),
        CreateTextureViewError::InvalidMultisampledTextureViewDimension(
            TextureViewDimension::Cube
        )
    );
}

#[test]
fn sub_aspect_reinterpretation_must_match_aspect_format() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 1;
    texture.format = TextureFormat::Depth24PlusStencil8;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;

    // StencilOnly requests Stencil8.
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Depth24PlusStencil8),
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::WrongAspectReinterpretation {
            texture: TextureFormat::Depth24PlusStencil8,
            aspect: TextureAspect::StencilOnly,
            aspect_format: TextureFormat::Stencil8,
            requested_format: TextureFormat::Depth24PlusStencil8,
        }
    );

    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Depth24Plus),
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::WrongAspectReinterpretation {
            texture: TextureFormat::Depth24PlusStencil8,
            aspect: TextureAspect::StencilOnly,
            aspect_format: TextureFormat::Stencil8,
            requested_format: TextureFormat::Depth24Plus,
        }
    );

    // DepthOnly requests Depth24Plus.
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Depth24PlusStencil8),
        range: range(TextureAspect::DepthOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::WrongAspectReinterpretation {
            texture: TextureFormat::Depth24PlusStencil8,
            aspect: TextureAspect::DepthOnly,
            aspect_format: TextureFormat::Depth24Plus,
            requested_format: TextureFormat::Depth24PlusStencil8,
        }
    );

    // The matching component formats are accepted without view_formats.
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Stencil8),
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(ok(check_in(&texture, &view, &[], &ctx())).format, TextureFormat::Stencil8);
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Depth24Plus),
        range: range(TextureAspect::DepthOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        ok(check_in(&texture, &view, &[], &ctx())).format,
        TextureFormat::Depth24Plus
    );

    // NV12 plane 0 requests R8Unorm; even listing Rgba8Unorm in view_formats
    // does not help a sub-aspect view.
    let mut nv12 = texture.clone();
    nv12.format = TextureFormat::NV12;
    let nv12_ctx = ctx_with(Features::TEXTURE_FORMAT_NV12);
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Rgba8Unorm),
        range: range(TextureAspect::Plane0, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(
            &nv12,
            &view,
            &[TextureFormat::Rgba8Unorm],
            &nv12_ctx
        )),
        CreateTextureViewError::WrongAspectReinterpretation {
            texture: TextureFormat::NV12,
            aspect: TextureAspect::Plane0,
            aspect_format: TextureFormat::R8Unorm,
            requested_format: TextureFormat::Rgba8Unorm,
        }
    );

    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Rg8Unorm),
        range: range(TextureAspect::Plane0, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(&nv12, &view, &[], &nv12_ctx)),
        CreateTextureViewError::WrongAspectReinterpretation {
            texture: TextureFormat::NV12,
            aspect: TextureAspect::Plane0,
            aspect_format: TextureFormat::R8Unorm,
            requested_format: TextureFormat::Rg8Unorm,
        }
    );

    // Plane 1 of NV12 requests Rg8Unorm, not R8Unorm.
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::R8Unorm),
        range: range(TextureAspect::Plane1, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(&nv12, &view, &[], &nv12_ctx)),
        CreateTextureViewError::WrongAspectReinterpretation {
            texture: TextureFormat::NV12,
            aspect: TextureAspect::Plane1,
            aspect_format: TextureFormat::Rg8Unorm,
            requested_format: TextureFormat::R8Unorm,
        }
    );

    // P010 planes request R16Unorm / Rg16Unorm.
    let mut p010 = texture.clone();
    p010.format = TextureFormat::P010;
    let p010_ctx =
        ctx_with(Features::TEXTURE_FORMAT_P010.union(Features::TEXTURE_FORMAT_16BIT_NORM));
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Rg16Unorm),
        range: range(TextureAspect::Plane0, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(&p010, &view, &[], &p010_ctx)),
        CreateTextureViewError::WrongAspectReinterpretation {
            texture: TextureFormat::P010,
            aspect: TextureAspect::Plane0,
            aspect_format: TextureFormat::R16Unorm,
            requested_format: TextureFormat::Rg16Unorm,
        }
    );
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::R16Unorm),
        range: range(TextureAspect::Plane1, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(&p010, &view, &[], &p010_ctx)),
        CreateTextureViewError::WrongAspectReinterpretation {
            texture: TextureFormat::P010,
            aspect: TextureAspect::Plane1,
            aspect_format: TextureFormat::Rg16Unorm,
            requested_format: TextureFormat::R16Unorm,
        }
    );

    // Stencil8's only aspect requests Stencil8, not a combined format.
    let mut stencil = texture.clone();
    stencil.format = TextureFormat::Stencil8;
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Depth24PlusStencil8),
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check(&stencil, &view)),
        CreateTextureViewError::WrongAspectReinterpretation {
            texture: TextureFormat::Stencil8,
            aspect: TextureAspect::StencilOnly,
            aspect_format: TextureFormat::Stencil8,
            requested_format: TextureFormat::Depth24PlusStencil8,
        }
    );
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Stencil8),
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(ok(check(&stencil, &view)).format, TextureFormat::Stencil8);
}

#[test]
fn aspect_validity_precedes_multiplanar_and_reinterpretation() {
    let mut texture = texture_2d();
    texture.mip_level_count = 1;
    texture.format = TextureFormat::NV12;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;
    let nv12_ctx = ctx_with(Features::TEXTURE_FORMAT_NV12);

    // Plane2 is not a valid aspect, so the aspect error beats everything
    // that would follow.
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Rgba8Unorm),
        range: range(TextureAspect::Plane2, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(
            &texture,
            &view,
            &[TextureFormat::Rgba8Unorm],
            &nv12_ctx
        )),
        CreateTextureViewError::InvalidAspect {
            texture_format: TextureFormat::NV12,
            requested_aspect: TextureAspect::Plane2,
        }
    );

    // Rgba8 with a plane aspect: invalid aspect, not reinterpretation.
    let mut rgba = texture_2d();
    rgba.mip_level_count = 1;
    let view = TextureViewDescriptor {
        format: Some(TextureFormat::Rgba8UnormSrgb),
        range: range(TextureAspect::Plane0, 0, None, 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(
            &rgba,
            &view,
            &[TextureFormat::Rgba8UnormSrgb],
            &ctx()
        )),
        CreateTextureViewError::InvalidAspect {
            texture_format: TextureFormat::Rgba8Unorm,
            requested_aspect: TextureAspect::Plane0,
        }
    );
}

// ---------------------------------------------------------------------------
// Multisampled dimension rule
// ---------------------------------------------------------------------------

#[test]
fn multisampled_dimension_rules() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 1;
    texture.sample_count = 4;
    texture.usage = TextureUsages::RENDER_ATTACHMENT.union(TextureUsages::TEXTURE_BINDING);

    // D3 and D1 are rejected before dimension compatibility.
    let dimensions = [TextureViewDimension::D3, TextureViewDimension::D1];
    let mut i = 0;
    while i < dimensions.len() {
        let view = TextureViewDescriptor {
            dimension: Some(dimensions[i]),
            ..Default::default()
        };
        assert_eq!(
            err(check(&texture, &view)),
            CreateTextureViewError::InvalidMultisampledTextureViewDimension(dimensions[i])
        );
        i += 1;
    }

    // D2Array is rejected unless MULTISAMPLE_ARRAY is enabled.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidMultisampledTextureViewDimension(
            TextureViewDimension::D2Array
        )
    );
    assert_eq!(
        ok(check_in(
            &texture,
            &view,
            &[],
            &ctx_with(Features::MULTISAMPLE_ARRAY)
        ))
        .dimension,
        TextureViewDimension::D2Array
    );

    // Cube is never allowed for a multisampled texture, even with
    // MULTISAMPLE_ARRAY.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..Default::default()
    };
    assert_eq!(
        err(check_in(
            &texture,
            &view,
            &[],
            &ctx_with(Features::MULTISAMPLE_ARRAY)
        )),
        CreateTextureViewError::InvalidMultisampledTextureViewDimension(
            TextureViewDimension::Cube
        )
    );

    // A six-layer multisampled texture defaults to D2Array, which is rejected
    // without MULTISAMPLE_ARRAY, accepted with it (but needs MULTIVIEW to be
    // renderable), and can instead be viewed as D2 across one layer.
    let mut layered = texture.clone();
    layered.size = ext(8, 8, 6);
    assert_eq!(
        err(check(&layered, &default_view())),
        CreateTextureViewError::InvalidMultisampledTextureViewDimension(
            TextureViewDimension::D2Array
        )
    );
    let info = ok(check_in(
        &layered,
        &default_view(),
        &[],
        &ctx_with(Features::MULTISAMPLE_ARRAY.union(Features::MULTIVIEW)),
    ));
    assert_eq!(info.dimension, TextureViewDimension::D2Array);
    assert_eq!(info.array_layer_count, 6);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    let info = ok(check_in(
        &layered,
        &default_view(),
        &[],
        &ctx_with(Features::MULTISAMPLE_ARRAY),
    ));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::ArrayLayerCount(6))
    );

    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2),
        ..Default::default()
    };
    let info = ok(check(&layered, &view));
    assert_eq!(info.dimension, TextureViewDimension::D2);
    assert_eq!(info.array_layer_count, 1);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));
}

#[test]
fn multisampled_error_precedes_dimension_layer_cube_and_range_checks() {
    let mut texture = texture_2d();
    texture.size = ext(8, 4, 6);
    texture.mip_level_count = 1;
    texture.sample_count = 4;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;

    // Cube with a bad layer count, zero mip count and non-square texture:
    // the multisampled dimension rule is first.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 0, Some(0), 0, Some(3)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidMultisampledTextureViewDimension(
            TextureViewDimension::Cube
        )
    );

    // D3 on a multisampled 2D texture: multisampled error, not
    // InvalidTextureViewDimension, and before ZeroMipLevelCount.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D3),
        range: range(TextureAspect::All, 0, Some(0), 0, None),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidMultisampledTextureViewDimension(
            TextureViewDimension::D3
        )
    );

    // With sample_count 1 the same D3 view reaches dimension compatibility.
    let mut single = texture.clone();
    single.sample_count = 1;
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D3),
        ..Default::default()
    };
    assert_eq!(
        err(check(&single, &view)),
        CreateTextureViewError::InvalidTextureViewDimension {
            view: TextureViewDimension::D3,
            texture: TextureDimension::D2,
        }
    );
}

// ---------------------------------------------------------------------------
// Dimension compatibility
// ---------------------------------------------------------------------------

#[test]
fn compatible_texture_dimension_matches_upstream() {
    assert_eq!(
        compatible_texture_dimension(TextureViewDimension::D1),
        TextureDimension::D1
    );
    assert_eq!(
        compatible_texture_dimension(TextureViewDimension::D2),
        TextureDimension::D2
    );
    assert_eq!(
        compatible_texture_dimension(TextureViewDimension::D2Array),
        TextureDimension::D2
    );
    assert_eq!(
        compatible_texture_dimension(TextureViewDimension::Cube),
        TextureDimension::D2
    );
    assert_eq!(
        compatible_texture_dimension(TextureViewDimension::CubeArray),
        TextureDimension::D2
    );
    assert_eq!(
        compatible_texture_dimension(TextureViewDimension::D3),
        TextureDimension::D3
    );
}

#[test]
fn dimension_compatibility_table() {
    // 1D texture: only D1 is compatible.
    let mut texture = texture_2d();
    texture.dimension = TextureDimension::D1;
    texture.size = ext(8, 1, 1);
    texture.mip_level_count = 1;
    texture.usage = TextureUsages::TEXTURE_BINDING.union(TextureUsages::COPY_SRC);
    let one_d = texture.usage;

    let info = ok(check(&texture, &default_view()));
    assert_eq!(info.dimension, TextureViewDimension::D1);
    assert_eq!(info.render_extent, Err(TextureViewNotRenderableReason::Usage(one_d)));

    let incompatible = [
        TextureViewDimension::D2,
        TextureViewDimension::D2Array,
        TextureViewDimension::Cube,
        TextureViewDimension::CubeArray,
        TextureViewDimension::D3,
    ];
    let mut i = 0;
    while i < incompatible.len() {
        let view = TextureViewDescriptor {
            dimension: Some(incompatible[i]),
            ..Default::default()
        };
        assert_eq!(
            err(check(&texture, &view)),
            CreateTextureViewError::InvalidTextureViewDimension {
                view: incompatible[i],
                texture: TextureDimension::D1,
            }
        );
        i += 1;
    }

    // 2D texture: D2, D2Array, Cube, CubeArray are compatible; D1 and D3 are
    // not.
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 6);
    texture.mip_level_count = 1;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;

    let views = [
        TextureViewDimension::D1,
        TextureViewDimension::D3,
    ];
    let mut i = 0;
    while i < views.len() {
        let view = TextureViewDescriptor {
            dimension: Some(views[i]),
            ..Default::default()
        };
        assert_eq!(
            err(check(&texture, &view)),
            CreateTextureViewError::InvalidTextureViewDimension {
                view: views[i],
                texture: TextureDimension::D2,
            }
        );
        i += 1;
    }

    let info = ok(check(
        &texture,
        &TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2),
            ..Default::default()
        },
    ));
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));
    let info = ok(check(
        &texture,
        &TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        },
    ));
    assert_eq!(info.dimension, TextureViewDimension::D2Array);
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::ArrayLayerCount(6))
    );
    let info = ok(check(
        &texture,
        &TextureViewDescriptor {
            dimension: Some(TextureViewDimension::Cube),
            ..Default::default()
        },
    ));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Dimension(
            TextureViewDimension::Cube
        ))
    );
    let info = ok(check(
        &texture,
        &TextureViewDescriptor {
            dimension: Some(TextureViewDimension::CubeArray),
            ..Default::default()
        },
    ));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Dimension(
            TextureViewDimension::CubeArray
        ))
    );

    // 3D texture: only D3 is compatible.
    let mut texture = texture_2d();
    texture.dimension = TextureDimension::D3;
    texture.size = ext(8, 8, 4);
    texture.mip_level_count = 1;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;

    let incompatible = [
        TextureViewDimension::D1,
        TextureViewDimension::D2,
        TextureViewDimension::D2Array,
        TextureViewDimension::Cube,
        TextureViewDimension::CubeArray,
    ];
    let mut i = 0;
    while i < incompatible.len() {
        let view = TextureViewDescriptor {
            dimension: Some(incompatible[i]),
            ..Default::default()
        };
        assert_eq!(
            err(check(&texture, &view)),
            CreateTextureViewError::InvalidTextureViewDimension {
                view: incompatible[i],
                texture: TextureDimension::D3,
            }
        );
        i += 1;
    }
    let info = ok(check(&texture, &default_view()));
    assert_eq!(info.dimension, TextureViewDimension::D3);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));
}

#[test]
fn dimension_compatibility_precedes_layer_count_and_cube_checks() {
    // 1D texture with an incompatible Cube view that also has a bad layer
    // count and a zero mip count: dimension compatibility is reported first.
    let mut texture = texture_2d();
    texture.dimension = TextureDimension::D1;
    texture.size = ext(8, 1, 1);
    texture.mip_level_count = 1;
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 0, Some(0), 0, Some(3)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidTextureViewDimension {
            view: TextureViewDimension::Cube,
            texture: TextureDimension::D1,
        }
    );

    // 3D texture with a Cube view, bad layer count and non-square faces:
    // dimension compatibility is reported first.
    let mut texture = texture_2d();
    texture.dimension = TextureDimension::D3;
    texture.size = ext(8, 4, 4);
    texture.mip_level_count = 1;
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 0, Some(0), 0, Some(3)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidTextureViewDimension {
            view: TextureViewDimension::Cube,
            texture: TextureDimension::D3,
        }
    );
}

// ---------------------------------------------------------------------------
// Layer count rules and cube size
// ---------------------------------------------------------------------------

#[test]
fn flat_dimension_layer_count_must_be_one() {
    // 2D texture with four array layers.
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 4);
    texture.mip_level_count = 1;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;

    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2),
        range: range(TextureAspect::All, 0, None, 0, Some(2)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidArrayLayerCount {
            requested: 2,
            dim: TextureViewDimension::D2,
        }
    );

    // Zero is caught by the layer-count rule for flat dimensions, before the
    // later ZeroArrayLayerCount check.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2),
        range: range(TextureAspect::All, 0, None, 0, Some(0)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidArrayLayerCount {
            requested: 0,
            dim: TextureViewDimension::D2,
        }
    );

    // Count 1 at any valid base layer is accepted.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2),
        range: range(TextureAspect::All, 0, None, 3, Some(1)),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.array_layer_end, 4);
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    // D1: any count other than 1.
    let mut one_d = texture.clone();
    one_d.dimension = TextureDimension::D1;
    one_d.size = ext(8, 1, 1);
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 0, None, 0, Some(2)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&one_d, &view)),
        CreateTextureViewError::InvalidArrayLayerCount {
            requested: 2,
            dim: TextureViewDimension::D1,
        }
    );
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 0, None, 0, Some(0)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&one_d, &view)),
        CreateTextureViewError::InvalidArrayLayerCount {
            requested: 0,
            dim: TextureViewDimension::D1,
        }
    );

    // D3: any count other than 1.
    let mut three_d = texture.clone();
    three_d.dimension = TextureDimension::D3;
    three_d.size = ext(8, 8, 4);
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 0, None, 0, Some(2)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&three_d, &view)),
        CreateTextureViewError::InvalidArrayLayerCount {
            requested: 2,
            dim: TextureViewDimension::D3,
        }
    );
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 0, None, 0, Some(0)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&three_d, &view)),
        CreateTextureViewError::InvalidArrayLayerCount {
            requested: 0,
            dim: TextureViewDimension::D3,
        }
    );
}

#[test]
fn cube_layer_count_rules() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 6);
    texture.mip_level_count = 1;

    // Cube requires exactly 6 layers.
    let bad_counts = [3u32, 0, 7, 5];
    let mut i = 0;
    while i < bad_counts.len() {
        let view = TextureViewDescriptor {
            dimension: Some(TextureViewDimension::Cube),
            range: range(TextureAspect::All, 0, None, 0, Some(bad_counts[i])),
            ..Default::default()
        };
        assert_eq!(
            err(check(&texture, &view)),
            CreateTextureViewError::InvalidCubemapTextureDepth {
                depth: bad_counts[i],
            }
        );
        i += 1;
    }

    // Count 6 with base 0 is valid; base 1 on a 6-layer texture overflows the
    // layer range (TooManyArrayLayers, not a cube-depth error).
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 0, None, 0, Some(6)),
        ..Default::default()
    };
    assert_eq!(
        ok(check(&texture, &view)).array_layer_count,
        6
    );
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 0, None, 1, Some(6)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::TooManyArrayLayers {
            base_array_layer: 1,
            array_layer_count: 6,
            total: 6,
        }
    );

    // 12-layer texture: Cube default (6) from base 1 is valid, base 7 is
    // out of range.
    let mut twelve = texture.clone();
    twelve.size = ext(8, 8, 12);
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 0, None, 1, None),
        ..Default::default()
    };
    assert_eq!(ok(check(&twelve, &view)).array_layer_end, 7);
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 0, None, 7, None),
        ..Default::default()
    };
    assert_eq!(
        err(check(&twelve, &view)),
        CreateTextureViewError::TooManyArrayLayers {
            base_array_layer: 7,
            array_layer_count: 6,
            total: 12,
        }
    );

    // CubeArray requires a multiple of 6.
    let bad_counts = [5u32, 7, 1, 11];
    let mut i = 0;
    while i < bad_counts.len() {
        let view = TextureViewDescriptor {
            dimension: Some(TextureViewDimension::CubeArray),
            range: range(TextureAspect::All, 0, None, 0, Some(bad_counts[i])),
            ..Default::default()
        };
        assert_eq!(
            err(check(&twelve, &view)),
            CreateTextureViewError::InvalidCubemapArrayTextureDepth {
                depth: bad_counts[i],
            }
        );
        i += 1;
    }

    // Zero is a multiple of 6 for `is_multiple_of`, so it passes the
    // CubeArray layer rule and later reports ZeroArrayLayerCount. (Cube's
    // `!= 6` check catches zero earlier, as tested above.)
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        range: range(TextureAspect::All, 0, None, 0, Some(0)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&twelve, &view)),
        CreateTextureViewError::ZeroArrayLayerCount
    );

    // Valid CubeArray counts: 6 and 12 and a 6-layer subset at base 3.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        range: range(TextureAspect::All, 0, None, 0, Some(6)),
        ..Default::default()
    };
    assert_eq!(ok(check(&twelve, &view)).array_layer_count, 6);
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        range: range(TextureAspect::All, 0, None, 0, Some(12)),
        ..Default::default()
    };
    assert_eq!(ok(check(&twelve, &view)).array_layer_count, 12);
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        range: range(TextureAspect::All, 0, None, 3, Some(6)),
        ..Default::default()
    };
    assert_eq!(ok(check(&twelve, &view)).array_layer_end, 9);

    // Default count on 12 layers is 12; on 7 layers it is 7 (not a multiple
    // of 6) and is rejected.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        ..Default::default()
    };
    assert_eq!(ok(check(&twelve, &view)).array_layer_count, 12);
    let mut seven = texture.clone();
    seven.size = ext(8, 8, 7);
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        ..Default::default()
    };
    assert_eq!(
        err(check(&seven, &view)),
        CreateTextureViewError::InvalidCubemapArrayTextureDepth { depth: 7 }
    );

    // A 7-layer texture can still be viewed with an explicit 6-layer range
    // starting at layer 1: base offsets need not be multiples of 6.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        range: range(TextureAspect::All, 0, None, 1, Some(6)),
        ..Default::default()
    };
    assert_eq!(ok(check(&seven, &view)).array_layer_end, 7);

    // CubeArray on a 6-layer texture with explicit zero count: zero layer
    // error, not cube-array depth.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        range: range(TextureAspect::All, 0, None, 0, Some(0)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::ZeroArrayLayerCount
    );
}

#[test]
fn cube_size_requires_square_base_texture() {
    let mut texture = texture_2d();
    texture.size = ext(8, 4, 6);
    texture.mip_level_count = 1;

    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..Default::default()
    };
    assert_eq!(err(check(&texture, &view)), CreateTextureViewError::InvalidCubeTextureViewSize);

    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        ..Default::default()
    };
    assert_eq!(err(check(&texture, &view)), CreateTextureViewError::InvalidCubeTextureViewSize);

    // 4x8 is also non-square.
    let mut tall = texture.clone();
    tall.size = ext(4, 8, 6);
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..Default::default()
    };
    assert_eq!(err(check(&tall, &view)), CreateTextureViewError::InvalidCubeTextureViewSize);

    // Square 8x8x6 is valid for both.
    let mut square = texture.clone();
    square.size = ext(8, 8, 6);
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..Default::default()
    };
    assert!(check(&square, &view).is_ok());
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        ..Default::default()
    };
    assert!(check(&square, &view).is_ok());

    // The layer-count rule runs before the cube-size rule.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 0, None, 0, Some(3)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidCubemapTextureDepth { depth: 3 }
    );
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        range: range(TextureAspect::All, 0, None, 0, Some(5)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidCubemapArrayTextureDepth { depth: 5 }
    );
}

#[test]
fn cube_size_uses_base_texture_not_mip_extent() {
    // 16x8 mips down to a square 1x1 mip. Cube size is checked against the
    // base texture width/height (16 != 8), not the selected mip extent.
    let mut texture = texture_2d();
    texture.size = ext(16, 8, 6);
    texture.mip_level_count = 5;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;

    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 4, Some(1), 0, None),
        ..Default::default()
    };
    assert_eq!(err(check(&texture, &view)), CreateTextureViewError::InvalidCubeTextureViewSize);

    // A square base with a square selected mip is valid.
    let mut square = texture.clone();
    square.size = ext(8, 8, 6);
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 2, Some(1), 0, None),
        ..Default::default()
    };
    let info = ok(check(&square, &view));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Dimension(
            TextureViewDimension::Cube
        ))
    );
}

// ---------------------------------------------------------------------------
// Mip and array range checks
// ---------------------------------------------------------------------------

#[test]
fn zero_mip_level_count_rules() {
    let mut texture = texture_2d();
    texture.mip_level_count = 4;

    // Explicit Some(0), at base 0 or a non-zero base.
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 0, Some(0), 0, None),
        ..Default::default()
    };
    assert_eq!(err(check(&texture, &view)), CreateTextureViewError::ZeroMipLevelCount);
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 1, Some(0), 0, None),
        ..Default::default()
    };
    assert_eq!(err(check(&texture, &view)), CreateTextureViewError::ZeroMipLevelCount);

    // Default count saturates to zero when the base is at or past the end.
    let bases = [4u32, 5, u32::MAX];
    let mut i = 0;
    while i < bases.len() {
        let view = TextureViewDescriptor {
            range: range(TextureAspect::All, bases[i], None, 0, None),
            ..Default::default()
        };
        assert_eq!(
            err(check(&texture, &view)),
            CreateTextureViewError::ZeroMipLevelCount,
            "base_mip_level = {}",
            bases[i]
        );
        i += 1;
    }

    // A zero explicit count beats even the too-many check at a huge base.
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, u32::MAX, Some(0), 0, None),
        ..Default::default()
    };
    assert_eq!(err(check(&texture, &view)), CreateTextureViewError::ZeroMipLevelCount);

    // A one-mip texture with base 1 and no explicit count.
    let mut one_mip = texture.clone();
    one_mip.mip_level_count = 1;
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 1, None, 0, None),
        ..Default::default()
    };
    assert_eq!(err(check(&one_mip, &view)), CreateTextureViewError::ZeroMipLevelCount);
}

#[test]
fn too_many_mip_levels() {
    let mut texture = texture_2d();
    texture.mip_level_count = 4;

    let cases = [
        (3u32, 2u32, 4u32),
        (4, 1, 4),
        (0, 5, 4),
        (u32::MAX, 1, 4),
        (0, u32::MAX, 4),
    ];
    let mut i = 0;
    while i < cases.len() {
        let (base, count, total) = cases[i];
        let view = TextureViewDescriptor {
            range: range(TextureAspect::All, base, Some(count), 0, None),
            ..Default::default()
        };
        assert_eq!(
            err(check(&texture, &view)),
            CreateTextureViewError::TooManyMipLevels {
                base_mip_level: base,
                mip_level_count: count,
                total,
            }
        );
        i += 1;
    }

    // In-range boundaries are accepted.
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 2, Some(2), 0, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.mip_level_count, 2);
    assert_eq!(info.mip_level_end, 4);
    assert_eq!(info.render_extent, Err(TextureViewNotRenderableReason::MipLevelCount(2)));

    // Default count from base 1 is 3.
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 1, None, 0, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.mip_level_count, 3);
    assert_eq!(info.mip_level_end, 4);
    assert_eq!(info.render_extent, Err(TextureViewNotRenderableReason::MipLevelCount(3)));

    // Base 3 with default count 1: renderable 1x1 mip.
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 3, None, 0, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.mip_level_count, 1);
    assert_eq!(info.mip_level_end, 4);
    assert_eq!(info.render_extent, Ok(ext(1, 1, 1)));
}

#[test]
fn zero_array_layer_count_rules() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 4);
    texture.mip_level_count = 1;

    // D2Array default count saturates to zero at or past the layer count.
    let bases = [4u32, 5, u32::MAX];
    let mut i = 0;
    while i < bases.len() {
        let view = TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            range: range(TextureAspect::All, 0, None, bases[i], None),
            ..Default::default()
        };
        assert_eq!(
            err(check(&texture, &view)),
            CreateTextureViewError::ZeroArrayLayerCount,
            "base_array_layer = {}",
            bases[i]
        );
        i += 1;
    }

    // Explicit Some(0) for D2Array.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        range: range(TextureAspect::All, 0, None, 0, Some(0)),
        ..Default::default()
    };
    assert_eq!(err(check(&texture, &view)), CreateTextureViewError::ZeroArrayLayerCount);
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        range: range(TextureAspect::All, 0, None, 2, Some(0)),
        ..Default::default()
    };
    assert_eq!(err(check(&texture, &view)), CreateTextureViewError::ZeroArrayLayerCount);

    // Full-range D2Array is valid and not renderable without MULTIVIEW.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.array_layer_count, 4);
    assert_eq!(info.array_layer_end, 4);
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::ArrayLayerCount(4))
    );
}

#[test]
fn too_many_array_layers() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 4);
    texture.mip_level_count = 1;

    let cases = [
        (3u32, 2u32, 4u32),
        (4, 1, 4),
        (0, 5, 4),
        (u32::MAX, 1, 4),
        (0, u32::MAX, 4),
    ];
    let mut i = 0;
    while i < cases.len() {
        let (base, count, total) = cases[i];
        let view = TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            range: range(TextureAspect::All, 0, None, base, Some(count)),
            ..Default::default()
        };
        assert_eq!(
            err(check(&texture, &view)),
            CreateTextureViewError::TooManyArrayLayers {
                base_array_layer: base,
                array_layer_count: count,
                total,
            }
        );
        i += 1;
    }

    // A flat D2 view with base 4 (count 1) overflows as well; base 3 is fine.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2),
        range: range(TextureAspect::All, 0, None, 4, None),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::TooManyArrayLayers {
            base_array_layer: 4,
            array_layer_count: 1,
            total: 4,
        }
    );
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2),
        range: range(TextureAspect::All, 0, None, 3, None),
        ..Default::default()
    };
    assert_eq!(ok(check(&texture, &view)).array_layer_end, 4);

    // D3 and D1 textures have exactly one array layer, so base 1 overflows.
    let mut three_d = texture.clone();
    three_d.dimension = TextureDimension::D3;
    three_d.size = ext(8, 8, 4);
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 0, None, 1, None),
        ..Default::default()
    };
    assert_eq!(
        err(check(&three_d, &view)),
        CreateTextureViewError::TooManyArrayLayers {
            base_array_layer: 1,
            array_layer_count: 1,
            total: 1,
        }
    );

    let mut one_d = texture.clone();
    one_d.dimension = TextureDimension::D1;
    one_d.size = ext(8, 1, 1);
    let view = TextureViewDescriptor {
        range: range(TextureAspect::All, 0, None, 1, None),
        ..Default::default()
    };
    assert_eq!(
        err(check(&one_d, &view)),
        CreateTextureViewError::TooManyArrayLayers {
            base_array_layer: 1,
            array_layer_count: 1,
            total: 1,
        }
    );

    // In-range boundary for D2Array: base 2 count Some(2).
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        range: range(TextureAspect::All, 0, None, 2, Some(2)),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.array_layer_count, 2);
    assert_eq!(info.array_layer_end, 4);
}

#[test]
fn mip_checks_precede_array_layer_checks() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 1;

    // Both counts default to zero: mip error wins.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        range: range(TextureAspect::All, 1, None, 1, None),
        ..Default::default()
    };
    assert_eq!(err(check(&texture, &view)), CreateTextureViewError::ZeroMipLevelCount);

    // Both ranges overflow: mip error wins.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        range: range(TextureAspect::All, 0, Some(2), 0, Some(2)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::TooManyMipLevels {
            base_mip_level: 0,
            mip_level_count: 2,
            total: 1,
        }
    );

    // Too many mips + zero array layers: mip error wins.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        range: range(TextureAspect::All, 0, Some(2), 0, Some(0)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::TooManyMipLevels {
            base_mip_level: 0,
            mip_level_count: 2,
            total: 1,
        }
    );

    // Valid mip range + zero array layers: zero array error.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        range: range(TextureAspect::All, 0, Some(1), 0, Some(0)),
        ..Default::default()
    };
    assert_eq!(err(check(&texture, &view)), CreateTextureViewError::ZeroArrayLayerCount);
}

#[test]
fn layer_count_rules_precede_mip_and_array_range_checks() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 6);
    texture.mip_level_count = 4;

    // Cube with count 3, zero mip count and a base layer: cube layer error.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 0, Some(0), 1, Some(3)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidCubemapTextureDepth { depth: 3 }
    );

    // CubeArray with count 5: cube-array layer error.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        range: range(TextureAspect::All, 0, Some(0), 1, Some(5)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidCubemapArrayTextureDepth { depth: 5 }
    );

    // D2 with count 2: flat layer error.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2),
        range: range(TextureAspect::All, 0, Some(0), 0, Some(2)),
        ..Default::default()
    };
    assert_eq!(
        err(check(&texture, &view)),
        CreateTextureViewError::InvalidArrayLayerCount {
            requested: 2,
            dim: TextureViewDimension::D2,
        }
    );
}

#[test]
fn cube_size_check_precedes_mip_and_array_range_checks() {
    let mut texture = texture_2d();
    texture.size = ext(8, 4, 6);
    texture.mip_level_count = 4;

    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 0, Some(0), 1, None),
        ..Default::default()
    };
    assert_eq!(err(check(&texture, &view)), CreateTextureViewError::InvalidCubeTextureViewSize);

    // CubeArray with zero mips and an out-of-range layer count: cube size
    // error still comes first.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        range: range(TextureAspect::All, 0, Some(0), 1, Some(6)),
        ..Default::default()
    };
    assert_eq!(err(check(&texture, &view)), CreateTextureViewError::InvalidCubeTextureViewSize);

    // A one-mip variant where only the layer range would overflow.
    let mut one_mip = texture.clone();
    one_mip.mip_level_count = 1;
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        range: range(TextureAspect::All, 0, None, 1, None),
        ..Default::default()
    };
    assert_eq!(err(check(&one_mip, &view)), CreateTextureViewError::InvalidCubeTextureViewSize);
}

// ---------------------------------------------------------------------------
// Render extent and not-renderable reasons
// ---------------------------------------------------------------------------

#[test]
fn render_usage_reason_precedes_all_other_reasons() {
    // D1 with a two-mip chain and a non-identity swizzle, but no
    // RENDER_ATTACHMENT usage: Usage wins over Dimension, MipLevelCount and
    // Swizzle.
    let mut texture = texture_2d();
    texture.dimension = TextureDimension::D1;
    texture.size = ext(8, 1, 1);
    texture.mip_level_count = 2;
    texture.usage = TextureUsages::TEXTURE_BINDING.union(TextureUsages::COPY_SRC);
    let view = TextureViewDescriptor {
        swizzle: swizzle_ag01(),
        ..Default::default()
    };
    let ctx = ctx_with(Features::TEXTURE_COMPONENT_SWIZZLE);
    let info = ok(check_in(&texture, &view, &[], &ctx));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Usage(texture.usage))
    );

    // Same for a 3D view with multiple mips and swizzle: Usage first.
    let mut texture = texture_2d();
    texture.dimension = TextureDimension::D3;
    texture.size = ext(8, 8, 4);
    texture.mip_level_count = 2;
    texture.usage = TextureUsages::TEXTURE_BINDING;
    let view = TextureViewDescriptor {
        swizzle: swizzle_ag01(),
        ..Default::default()
    };
    let info = ok(check_in(&texture, &view, &[], &ctx));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Usage(texture.usage))
    );
}

#[test]
fn render_dimension_reason_precedes_mip_count() {
    // D1 with two mips: Dimension(D1) before MipLevelCount(2).
    let mut texture = texture_2d();
    texture.dimension = TextureDimension::D1;
    texture.size = ext(8, 1, 1);
    texture.mip_level_count = 2;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;
    let info = ok(check(&texture, &default_view()));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Dimension(TextureViewDimension::D1))
    );

    // Cube with two mips and six layers: Dimension(Cube) before
    // MipLevelCount(2).
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 6);
    texture.mip_level_count = 2;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Dimension(TextureViewDimension::Cube))
    );

    // CubeArray with two mips and six layers: Dimension(CubeArray) before
    // MipLevelCount(2).
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::CubeArray),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Dimension(
            TextureViewDimension::CubeArray
        ))
    );
}

#[test]
fn render_mip_level_count_reason_precedes_array_aspects_and_swizzle() {
    // 2DArray, 4 layers, 4 mips, non-identity swizzle: MipLevelCount(4) is
    // reported before ArrayLayerCount(4), Aspects and Swizzle.
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 4);
    texture.mip_level_count = 4;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        swizzle: swizzle_ag01(),
        ..Default::default()
    };
    let info = ok(check_in(
        &texture,
        &view,
        &[],
        &ctx_with(Features::TEXTURE_COMPONENT_SWIZZLE.union(Features::MULTIVIEW)),
    ));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::MipLevelCount(4))
    );

    // Combined depth-stencil with a component aspect, two layers, two mips
    // and non-identity swizzle: MipLevelCount(2) precedes ArrayLayerCount,
    // Aspects and Swizzle.
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 2);
    texture.mip_level_count = 2;
    texture.format = TextureFormat::Depth24PlusStencil8;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        range: range(TextureAspect::StencilOnly, 0, None, 0, Some(2)),
        swizzle: swizzle_ag01(),
        ..Default::default()
    };
    let info = ok(check_in(
        &texture,
        &view,
        &[],
        &ctx_with(Features::TEXTURE_COMPONENT_SWIZZLE),
    ));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::MipLevelCount(2))
    );
}

#[test]
fn render_array_layer_count_reason_precedes_aspects_and_swizzle() {
    // Combined depth-stencil D2Array view, one mip, two layers, StencilOnly,
    // non-identity swizzle, no MULTIVIEW: ArrayLayerCount(2) is first.
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 2);
    texture.mip_level_count = 1;
    texture.format = TextureFormat::Depth24PlusStencil8;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        range: range(TextureAspect::StencilOnly, 0, None, 0, Some(2)),
        swizzle: swizzle_ag01(),
        ..Default::default()
    };
    let swizzle_ctx = ctx_with(Features::TEXTURE_COMPONENT_SWIZZLE);
    let info = ok(check_in(&texture, &view, &[], &swizzle_ctx));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::ArrayLayerCount(2))
    );

    // With MULTIVIEW, the array layer count passes and Aspects(STENCIL) is
    // reported before Swizzle.
    let multiview_ctx = ctx_with(
        Features::TEXTURE_COMPONENT_SWIZZLE.union(Features::MULTIVIEW),
    );
    let info = ok(check_in(&texture, &view, &[], &multiview_ctx));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Aspects(FormatAspects::STENCIL))
    );

    // With MULTIVIEW and All aspect, the aspects pass and Swizzle is last.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        range: range(TextureAspect::All, 0, None, 0, Some(2)),
        swizzle: swizzle_ag01(),
        ..Default::default()
    };
    let info = ok(check_in(&texture, &view, &[], &multiview_ctx));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Swizzle(swizzle_ag01()))
    );

    // Identity swizzle and All aspect: renderable, one depth slice.
    let info = ok(check_in(
        &texture,
        &TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            range: range(TextureAspect::All, 0, None, 0, Some(2)),
            ..Default::default()
        },
        &[],
        &ctx_with(Features::MULTIVIEW),
    ));
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));
}

#[test]
fn render_aspects_reason_for_component_and_multiplanar_views() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 1;
    texture.format = TextureFormat::Depth24PlusStencil8;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;

    let view = TextureViewDescriptor {
        range: range(TextureAspect::StencilOnly, 0, None, 0, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Aspects(FormatAspects::STENCIL))
    );

    let view = TextureViewDescriptor {
        range: range(TextureAspect::DepthOnly, 0, None, 0, None),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Aspects(FormatAspects::DEPTH))
    );

    // The whole combined view is renderable.
    let info = ok(check(&texture, &default_view()));
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));

    // Multi-planar views skip the aspects check entirely: a plane view with
    // RENDER_ATTACHMENT is renderable.
    let mut nv12 = texture_2d();
    nv12.size = ext(8, 8, 1);
    nv12.mip_level_count = 1;
    nv12.format = TextureFormat::NV12;
    nv12.usage = TextureUsages::RENDER_ATTACHMENT;
    let nv12_ctx = ctx_with(Features::TEXTURE_FORMAT_NV12);
    let view = TextureViewDescriptor {
        range: range(TextureAspect::Plane0, 0, None, 0, None),
        ..Default::default()
    };
    let info = ok(check_in(&nv12, &view, &[], &nv12_ctx));
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));
    let view = TextureViewDescriptor {
        range: range(TextureAspect::Plane1, 0, None, 0, None),
        ..Default::default()
    };
    let info = ok(check_in(&nv12, &view, &[], &nv12_ctx));
    assert_eq!(info.render_extent, Ok(ext(4, 4, 1)));
}

#[test]
fn render_swizzle_reason_is_last_and_identity_is_renderable() {
    let mut texture = texture_2d();
    texture.mip_level_count = 1;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;

    let view = TextureViewDescriptor {
        swizzle: swizzle_gbra(),
        ..Default::default()
    };
    let ctx = ctx_with(Features::TEXTURE_COMPONENT_SWIZZLE);
    let info = ok(check_in(&texture, &view, &[], &ctx));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::Swizzle(swizzle_gbra()))
    );

    // A renderable view with identity swizzle reports the extent.
    let info = ok(check(&texture, &default_view()));
    assert_eq!(info.render_extent, Ok(ext(8, 8, 1)));
}

#[test]
fn render_extent_ok_for_2d_mip_chain() {
    let mut texture = texture_2d();
    texture.size = ext(16, 8, 1);
    texture.mip_level_count = 5;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;

    let extents = [
        ext(16, 8, 1),
        ext(8, 4, 1),
        ext(4, 2, 1),
        ext(2, 1, 1),
        ext(1, 1, 1),
    ];
    let mut level = 0;
    while level < 5 {
        let view = TextureViewDescriptor {
            range: range(TextureAspect::All, level, Some(1), 0, None),
            ..Default::default()
        };
        let info = ok(check(&texture, &view));
        assert_eq!(info.render_extent, Ok(extents[level as usize]));
        assert_eq!(info.selector.base_mip_level, level);
        assert_eq!(info.selector.mip_level_end, level + 1);
        level += 1;
    }
}

#[test]
fn render_extent_ignores_base_array_layer_and_requires_multiview_for_layers() {
    let mut texture = texture_2d();
    texture.size = ext(16, 8, 4);
    texture.mip_level_count = 1;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;

    // One layer at base 3 is renderable; the extent has depth 1.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        range: range(TextureAspect::All, 0, None, 3, Some(1)),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(info.render_extent, Ok(ext(16, 8, 1)));

    // Two layers need MULTIVIEW.
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        range: range(TextureAspect::All, 0, None, 2, Some(2)),
        ..Default::default()
    };
    let info = ok(check(&texture, &view));
    assert_eq!(
        info.render_extent,
        Err(TextureViewNotRenderableReason::ArrayLayerCount(2))
    );
    let info = ok(check_in(&texture, &view, &[], &ctx_with(Features::MULTIVIEW)));
    assert_eq!(info.render_extent, Ok(ext(16, 8, 1)));
}

#[test]
fn render_extent_for_3d_texture_has_depth_one() {
    let mut texture = texture_2d();
    texture.dimension = TextureDimension::D3;
    texture.size = ext(8, 8, 4);
    texture.mip_level_count = 3;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;

    let extents = [ext(8, 8, 1), ext(4, 4, 1), ext(2, 2, 1)];
    let mut level = 0;
    while level < 3 {
        let view = TextureViewDescriptor {
            range: range(TextureAspect::All, level, Some(1), 0, None),
            ..Default::default()
        };
        let info = ok(check(&texture, &view));
        assert_eq!(info.dimension, TextureViewDimension::D3);
        assert_eq!(info.render_extent, Ok(extents[level as usize]));
        level += 1;
    }
}

#[test]
fn render_extent_for_nv12_and_p010_planes() {
    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 2;
    texture.format = TextureFormat::NV12;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;
    let nv12_ctx = ctx_with(Features::TEXTURE_FORMAT_NV12);

    let cases = [
        (TextureAspect::Plane0, 0u32, ext(8, 8, 1)),
        (TextureAspect::Plane0, 1, ext(4, 4, 1)),
        (TextureAspect::Plane1, 0, ext(4, 4, 1)),
        (TextureAspect::Plane1, 1, ext(2, 2, 1)),
    ];
    let mut i = 0;
    while i < cases.len() {
        let (aspect, base_mip, expected) = cases[i];
        let view = TextureViewDescriptor {
            range: range(aspect, base_mip, Some(1), 0, None),
            ..Default::default()
        };
        let info = ok(check_in(&texture, &view, &[], &nv12_ctx));
        assert_eq!(info.render_extent, Ok(expected));
        i += 1;
    }

    let mut texture = texture_2d();
    texture.size = ext(8, 8, 1);
    texture.mip_level_count = 2;
    texture.format = TextureFormat::P010;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;
    let p010_ctx = ctx_with(
        Features::TEXTURE_FORMAT_P010.union(Features::TEXTURE_FORMAT_16BIT_NORM),
    );
    let cases = [
        (TextureAspect::Plane0, 0u32, ext(8, 8, 1)),
        (TextureAspect::Plane0, 1, ext(4, 4, 1)),
        (TextureAspect::Plane1, 0, ext(4, 4, 1)),
        (TextureAspect::Plane1, 1, ext(2, 2, 1)),
    ];
    let mut i = 0;
    while i < cases.len() {
        let (aspect, base_mip, expected) = cases[i];
        let view = TextureViewDescriptor {
            range: range(aspect, base_mip, Some(1), 0, None),
            ..Default::default()
        };
        let info = ok(check_in(&texture, &view, &[], &p010_ctx));
        assert_eq!(info.render_extent, Ok(expected));
        i += 1;
    }
}

#[test]
fn render_extent_uses_logical_mip_extent_for_non_square_2d() {
    let mut texture = texture_2d();
    texture.size = ext(6, 4, 1);
    texture.mip_level_count = 3;
    texture.usage = TextureUsages::RENDER_ATTACHMENT;

    let extents = [ext(6, 4, 1), ext(3, 2, 1), ext(1, 1, 1)];
    let mut level = 0;
    while level < 3 {
        let view = TextureViewDescriptor {
            range: range(TextureAspect::All, level, Some(1), 0, None),
            ..Default::default()
        };
        assert_eq!(ok(check(&texture, &view)).render_extent, Ok(extents[level as usize]));
        level += 1;
    }
}
