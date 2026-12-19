//! Rule-by-rule, boundary and ordering tests for sampler descriptor validation.
//!
//! These tests use the crate's own API (`wgpu_rattle::sampler` and
//! `wgpu_rattle::flags`), plus a small correspondence check against the pinned
//! `wgpu-types` 31.0.1 dev-dependency. Expected errors mirror the validation
//! steps of `Device::create_sampler_inner` in pinned wgpu commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`:
//!
//! 1. any `AddressMode::ClampToBorder` requires
//!    `Features::ADDRESS_MODE_CLAMP_TO_BORDER`;
//! 2. `border_color == Some(SamplerBorderColor::Zero)` requires
//!    `Features::ADDRESS_MODE_CLAMP_TO_ZERO`;
//! 3. `lod_min_clamp < 0.0` is rejected;
//! 4. `lod_max_clamp < lod_min_clamp` is rejected;
//! 5. `anisotropy_clamp < 1` is rejected;
//! 6. with non-unit anisotropy, `min_filter`, then `mag_filter`, then
//!    `mipmap_filter` must be linear.
//!
//! Where a descriptor violates several rules, each test asserts the error of
//! the earliest check in that upstream order. NaN expectations follow ordinary
//! IEEE-754/Rust comparisons: upstream has no `is_nan` check, so NaN LOD clamps
//! pass the `<` tests.

use wgpu_rattle::flags::{DownlevelFlags, Features};
use wgpu_rattle::sampler::{
    effective_anisotropy_clamp, validate_sampler_descriptor, AddressMode, CompareFunction,
    CreateSamplerError, FilterMode, MipmapFilterMode, SamplerBorderColor, SamplerDescriptor,
    SamplerFilterErrorType, SamplerValidationContext,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn sampler_features() -> Features {
    Features::ADDRESS_MODE_CLAMP_TO_BORDER.union(Features::ADDRESS_MODE_CLAMP_TO_ZERO)
}

fn empty_context() -> SamplerValidationContext {
    SamplerValidationContext {
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
    }
}

fn full_context() -> SamplerValidationContext {
    SamplerValidationContext {
        features: sampler_features(),
        downlevel: DownlevelFlags::ANISOTROPIC_FILTERING,
    }
}

fn features_only_context(features: Features) -> SamplerValidationContext {
    SamplerValidationContext {
        features,
        downlevel: DownlevelFlags::empty(),
    }
}

fn downlevel_only_context(downlevel: DownlevelFlags) -> SamplerValidationContext {
    SamplerValidationContext {
        features: Features::empty(),
        downlevel,
    }
}

/// A descriptor whose three filter modes are linear, i.e. valid for any
/// anisotropy clamp of at least 1.
fn all_linear() -> SamplerDescriptor {
    let mut desc = SamplerDescriptor::default();
    desc.min_filter = FilterMode::Linear;
    desc.mag_filter = FilterMode::Linear;
    desc.mipmap_filter = MipmapFilterMode::Linear;
    desc
}

fn check(
    desc: &SamplerDescriptor,
    ctx: &SamplerValidationContext,
) -> Result<(), CreateSamplerError> {
    validate_sampler_descriptor(desc, ctx)
}

// ---------------------------------------------------------------------------
// Defaults and descriptor data model
// ---------------------------------------------------------------------------

#[test]
fn defaults_match_upstream_sampler_defaults() {
    let desc = SamplerDescriptor::default();
    assert_eq!(
        desc.address_modes,
        [
            AddressMode::ClampToEdge,
            AddressMode::ClampToEdge,
            AddressMode::ClampToEdge
        ]
    );
    assert_eq!(desc.mag_filter, FilterMode::Nearest);
    assert_eq!(desc.min_filter, FilterMode::Nearest);
    assert_eq!(desc.mipmap_filter, MipmapFilterMode::Nearest);
    assert_eq!(desc.lod_min_clamp, 0.0);
    assert_eq!(desc.lod_max_clamp, 32.0);
    assert_eq!(desc.compare, None);
    assert_eq!(desc.anisotropy_clamp, 1);
    assert_eq!(desc.border_color, None);

    assert_eq!(AddressMode::default(), AddressMode::ClampToEdge);
    assert_eq!(FilterMode::default(), FilterMode::Nearest);
    assert_eq!(MipmapFilterMode::default(), MipmapFilterMode::Nearest);
    assert_eq!(CompareFunction::default(), CompareFunction::Always);

    // The upstream defaults need no features and no downlevel flags.
    assert_eq!(check(&desc, &empty_context()), Ok(()));
}

#[test]
fn valid_sampler_descriptors_are_accepted() {
    // All non-border address modes are valid without any feature.
    for mode in [
        AddressMode::ClampToEdge,
        AddressMode::Repeat,
        AddressMode::MirrorRepeat,
    ] {
        let mut desc = SamplerDescriptor::default();
        desc.address_modes = [mode, mode, mode];
        assert_eq!(check(&desc, &empty_context()), Ok(()));
    }

    // A border address mode is valid with the border feature, for every
    // non-zero border color, in any position.
    let border_feature = features_only_context(Features::ADDRESS_MODE_CLAMP_TO_BORDER);
    for color in [
        SamplerBorderColor::TransparentBlack,
        SamplerBorderColor::OpaqueBlack,
        SamplerBorderColor::OpaqueWhite,
    ] {
        for index in 0..3 {
            let mut desc = SamplerDescriptor::default();
            desc.address_modes[index] = AddressMode::ClampToBorder;
            desc.border_color = Some(color);
            assert_eq!(check(&desc, &border_feature), Ok(()));
        }
    }

    // Any non-negative LOD interval with max >= min is valid.
    for (lod_min, lod_max) in [
        (0.0_f32, 0.0_f32),
        (0.0, 32.0),
        (1.5, 1.5),
        (2.0, 100.0),
        (0.0, f32::INFINITY),
        (f32::INFINITY, f32::INFINITY),
        (-0.0, 0.0),
    ] {
        let mut desc = SamplerDescriptor::default();
        desc.lod_min_clamp = lod_min;
        desc.lod_max_clamp = lod_max;
        assert_eq!(check(&desc, &empty_context()), Ok(()));
    }

    // Anisotropy of 1 needs no linear filters and no downlevel flag.
    let mut desc = SamplerDescriptor::default();
    desc.anisotropy_clamp = 1;
    assert_eq!(check(&desc, &empty_context()), Ok(()));

    // Values above 16 pass validation; the HAL clamp happens afterwards.
    for anisotropy_clamp in [2_u16, 4, 16, 17, 255, 65535] {
        let mut desc = all_linear();
        desc.anisotropy_clamp = anisotropy_clamp;
        assert_eq!(check(&desc, &empty_context()), Ok(()));
        assert_eq!(check(&desc, &full_context()), Ok(()));
    }
}

// ---------------------------------------------------------------------------
// Feature requirements
// ---------------------------------------------------------------------------

#[test]
fn clamp_to_border_requires_feature_in_every_address_mode_position() {
    let required = Features::ADDRESS_MODE_CLAMP_TO_BORDER;
    let mut index = 0;
    while index < 3 {
        let mut desc = SamplerDescriptor::default();
        desc.address_modes[index] = AddressMode::ClampToBorder;

        assert_eq!(
            check(&desc, &empty_context()),
            Err(CreateSamplerError::MissingFeatures(required))
        );

        // The clamp-to-zero feature does not satisfy this requirement.
        assert_eq!(
            check(
                &desc,
                &features_only_context(Features::ADDRESS_MODE_CLAMP_TO_ZERO)
            ),
            Err(CreateSamplerError::MissingFeatures(required))
        );

        // The border feature alone is sufficient.
        assert_eq!(
            check(&desc, &features_only_context(required)),
            Ok(())
        );
        index += 1;
    }
}

#[test]
fn zero_border_color_requires_its_own_feature_regardless_of_address_mode() {
    let zero_feature = Features::ADDRESS_MODE_CLAMP_TO_ZERO;
    let border_feature = Features::ADDRESS_MODE_CLAMP_TO_BORDER;

    // Non-zero border colors have no feature requirement of their own, even
    // with clamp-to-edge addressing.
    for color in [
        SamplerBorderColor::TransparentBlack,
        SamplerBorderColor::OpaqueBlack,
        SamplerBorderColor::OpaqueWhite,
    ] {
        let mut desc = SamplerDescriptor::default();
        desc.border_color = Some(color);
        assert_eq!(check(&desc, &empty_context()), Ok(()));
    }

    // `Zero` requires ADDRESS_MODE_CLAMP_TO_ZERO even when no address mode is
    // ClampToBorder (upstream checks the color independently).
    let mut desc = SamplerDescriptor::default();
    desc.border_color = Some(SamplerBorderColor::Zero);
    assert_eq!(
        check(&desc, &empty_context()),
        Err(CreateSamplerError::MissingFeatures(zero_feature))
    );
    assert_eq!(
        check(&desc, &features_only_context(border_feature)),
        Err(CreateSamplerError::MissingFeatures(zero_feature))
    );
    assert_eq!(
        check(&desc, &features_only_context(zero_feature)),
        Ok(())
    );

    // With ClampToBorder as well, the border-feature check runs first and
    // each feature is reported on its own.
    desc.address_modes[1] = AddressMode::ClampToBorder;
    assert_eq!(
        check(&desc, &features_only_context(zero_feature)),
        Err(CreateSamplerError::MissingFeatures(border_feature))
    );
    assert_eq!(
        check(&desc, &features_only_context(border_feature)),
        Err(CreateSamplerError::MissingFeatures(zero_feature))
    );
    assert_eq!(
        check(&desc, &features_only_context(sampler_features())),
        Ok(())
    );
    assert_eq!(check(&desc, &full_context()), Ok(()));
}

#[test]
fn missing_features_reports_only_the_missing_bit() {
    let border_feature = Features::ADDRESS_MODE_CLAMP_TO_BORDER;
    let zero_feature = Features::ADDRESS_MODE_CLAMP_TO_ZERO;

    let mut border_desc = SamplerDescriptor::default();
    border_desc.address_modes[0] = AddressMode::ClampToBorder;
    match check(&border_desc, &empty_context()) {
        Err(CreateSamplerError::MissingFeatures(missing)) => {
            assert_eq!(missing, border_feature);
            assert!(missing.contains(border_feature));
            assert!(!missing.contains(zero_feature));
        }
        other => panic!("expected MissingFeatures, got {other:?}"),
    }

    let mut zero_desc = SamplerDescriptor::default();
    zero_desc.border_color = Some(SamplerBorderColor::Zero);
    match check(&zero_desc, &empty_context()) {
        Err(CreateSamplerError::MissingFeatures(missing)) => {
            assert_eq!(missing, zero_feature);
            assert!(missing.contains(zero_feature));
            assert!(!missing.contains(border_feature));
        }
        other => panic!("expected MissingFeatures, got {other:?}"),
    }
}

#[test]
fn sampler_feature_and_downlevel_constants_are_distinct_additions() {
    let border = Features::ADDRESS_MODE_CLAMP_TO_BORDER;
    let zero = Features::ADDRESS_MODE_CLAMP_TO_ZERO;

    assert!(!border.is_empty());
    assert!(!zero.is_empty());
    assert_ne!(border, zero);
    assert!(!border.contains(zero));
    assert!(!zero.contains(border));
    assert_eq!(border.union(zero).missing(border), Features::empty());
    assert_eq!(border.union(zero).missing(zero), Features::empty());
    assert_eq!(Features::empty().missing(border), border);
    assert_eq!(Features::empty().missing(zero), zero);

    // Neither new feature reuses a bit of the pre-existing feature set.
    let existing_features = [
        Features::TEXTURE_FORMAT_16BIT_NORM,
        Features::TEXTURE_COMPRESSION_ASTC_HDR,
        Features::TEXTURE_COMPRESSION_ASTC,
        Features::TEXTURE_COMPRESSION_BC,
        Features::TEXTURE_COMPRESSION_ETC2,
        Features::TEXTURE_COMPRESSION_BC_SLICED_3D,
        Features::TEXTURE_COMPRESSION_ASTC_SLICED_3D,
        Features::TEXTURE_FORMAT_NV12,
        Features::TEXTURE_FORMAT_P010,
        Features::TEXTURE_INT64_ATOMIC,
        Features::DEPTH32FLOAT_STENCIL8,
        Features::MULTISAMPLE_ARRAY,
        Features::MAPPABLE_PRIMARY_BUFFERS,
        Features::UNRESTRICTED_BYTES_PER_ROW,
        Features::EXPERIMENTAL_RAY_TRACING_PIPELINES,
        Features::EXPERIMENTAL_RAY_QUERY,
        Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
    ];
    for feature in existing_features {
        assert!(!feature.intersects(border));
        assert!(!feature.intersects(zero));
    }

    let anisotropic = DownlevelFlags::ANISOTROPIC_FILTERING;
    assert!(!anisotropic.is_empty());
    let existing_downlevel = [
        DownlevelFlags::VIEW_FORMATS,
        DownlevelFlags::ARBITRARY_BINDING_VIEW_DIMENSIONS,
        DownlevelFlags::CUBE_ARRAY_TEXTURES,
        DownlevelFlags::UNRESTRICTED_INDEX_BUFFER,
        DownlevelFlags::INDIRECT_EXECUTION,
    ];
    for flag in existing_downlevel {
        // DownlevelFlags has no `intersects` helper; adding the new bit must
        // change every pre-existing flag value.
        assert_ne!(flag.union(anisotropic), flag);
        assert_ne!(anisotropic.union(flag), anisotropic);
    }
}

// ---------------------------------------------------------------------------
// LOD clamp checks
// ---------------------------------------------------------------------------

#[test]
fn negative_lod_min_is_rejected() {
    for bad in [-0.5_f32, -1.0, -0.001, f32::NEG_INFINITY] {
        let mut desc = SamplerDescriptor::default();
        desc.lod_min_clamp = bad;
        desc.lod_max_clamp = 32.0;
        assert_eq!(
            check(&desc, &full_context()),
            Err(CreateSamplerError::InvalidLodMinClamp(bad))
        );
    }

    // `-0.0 < 0.0` is false in IEEE-754, so negative zero is accepted.
    let mut desc = SamplerDescriptor::default();
    desc.lod_min_clamp = -0.0;
    desc.lod_max_clamp = 0.0;
    assert_eq!(check(&desc, &full_context()), Ok(()));
}

#[test]
fn lod_max_below_lod_min_is_rejected_with_both_values() {
    for (lod_min, lod_max) in [(2.0_f32, 1.0_f32), (1.0, 0.0), (0.5, 0.25)] {
        let mut desc = SamplerDescriptor::default();
        desc.lod_min_clamp = lod_min;
        desc.lod_max_clamp = lod_max;
        assert_eq!(
            check(&desc, &full_context()),
            Err(CreateSamplerError::InvalidLodMaxClamp {
                lod_min_clamp: lod_min,
                lod_max_clamp: lod_max,
            })
        );
    }

    // The boundary `lod_max == lod_min` is accepted.
    for value in [0.0_f32, 1.0, 32.0] {
        let mut desc = SamplerDescriptor::default();
        desc.lod_min_clamp = value;
        desc.lod_max_clamp = value;
        assert_eq!(check(&desc, &full_context()), Ok(()));
    }

    // Infinities follow the same `<` comparison as upstream.
    let mut desc = SamplerDescriptor::default();
    desc.lod_min_clamp = 1.0;
    desc.lod_max_clamp = f32::INFINITY;
    assert_eq!(check(&desc, &full_context()), Ok(()));

    desc.lod_min_clamp = 1.0;
    desc.lod_max_clamp = f32::NEG_INFINITY;
    assert_eq!(
        check(&desc, &full_context()),
        Err(CreateSamplerError::InvalidLodMaxClamp {
            lod_min_clamp: 1.0,
            lod_max_clamp: f32::NEG_INFINITY,
        })
    );

    desc.lod_min_clamp = f32::INFINITY;
    desc.lod_max_clamp = 1.0;
    assert_eq!(
        check(&desc, &full_context()),
        Err(CreateSamplerError::InvalidLodMaxClamp {
            lod_min_clamp: f32::INFINITY,
            lod_max_clamp: 1.0,
        })
    );

    desc.lod_min_clamp = f32::INFINITY;
    desc.lod_max_clamp = f32::INFINITY;
    assert_eq!(check(&desc, &full_context()), Ok(()));

    desc.lod_min_clamp = f32::MAX;
    desc.lod_max_clamp = f32::MAX;
    assert_eq!(check(&desc, &full_context()), Ok(()));
}

#[test]
fn nan_lod_clamps_pass_the_ieee_comparisons_like_upstream() {
    let nan = f32::NAN;

    // (lod_min, lod_max, expected result). Upstream checks only
    // `lod_min < 0.0` and `lod_max < lod_min`; both are false when either
    // operand is NaN.
    let cases: [(f32, f32, bool); 8] = [
        (nan, 32.0, true),
        (0.0, nan, true),
        (1.0, nan, true),
        (nan, nan, true),
        (nan, -1.0, true),
        (nan, f32::NEG_INFINITY, true),
        (-0.0, nan, true),
        (-1.0, nan, false),
    ];
    for (lod_min, lod_max, valid) in cases {
        let mut desc = SamplerDescriptor::default();
        desc.lod_min_clamp = lod_min;
        desc.lod_max_clamp = lod_max;
        if valid {
            assert_eq!(
                check(&desc, &full_context()),
                Ok(()),
                "({lod_min:?}, {lod_max:?}) should pass"
            );
        } else {
            // `-1.0 < 0.0` still rejects before the NaN max is compared.
            assert_eq!(
                check(&desc, &full_context()),
                Err(CreateSamplerError::InvalidLodMinClamp(-1.0))
            );
        }
    }

    // NaN LOD values only bypass the LOD checks; later checks still run.
    let mut desc = SamplerDescriptor::default();
    desc.lod_min_clamp = nan;
    desc.lod_max_clamp = nan;
    desc.anisotropy_clamp = 0;
    assert_eq!(
        check(&desc, &full_context()),
        Err(CreateSamplerError::InvalidAnisotropy(0))
    );

    let mut desc = SamplerDescriptor::default();
    desc.lod_min_clamp = nan;
    desc.lod_max_clamp = nan;
    desc.anisotropy_clamp = 2;
    assert_eq!(
        check(&desc, &full_context()),
        Err(CreateSamplerError::InvalidFilterModeWithAnisotropy {
            filter_type: SamplerFilterErrorType::MinFilter,
            filter_mode: FilterMode::Nearest,
            anisotropic_clamp: 2,
        })
    );
}

// ---------------------------------------------------------------------------
// Anisotropy checks
// ---------------------------------------------------------------------------

#[test]
fn anisotropy_zero_is_rejected() {
    let mut desc = SamplerDescriptor::default();
    desc.anisotropy_clamp = 0;
    assert_eq!(
        check(&desc, &full_context()),
        Err(CreateSamplerError::InvalidAnisotropy(0))
    );

    // The anisotropy range check runs before the filter-mode checks.
    let mut desc = all_linear();
    desc.anisotropy_clamp = 0;
    assert_eq!(
        check(&desc, &full_context()),
        Err(CreateSamplerError::InvalidAnisotropy(0))
    );
}

#[test]
fn anisotropy_above_one_requires_linear_filters_min_then_mag_then_mipmap() {
    for anisotropy_clamp in [2_u16, 4, 16, 17, 65535] {
        // min_filter is checked first, even when all three are non-linear.
        let mut desc = SamplerDescriptor::default();
        desc.anisotropy_clamp = anisotropy_clamp;
        assert_eq!(
            check(&desc, &full_context()),
            Err(CreateSamplerError::InvalidFilterModeWithAnisotropy {
                filter_type: SamplerFilterErrorType::MinFilter,
                filter_mode: FilterMode::Nearest,
                anisotropic_clamp: anisotropy_clamp,
            })
        );

        // min linear, mag nearest, mipmap nearest -> MagFilter.
        let mut desc = SamplerDescriptor::default();
        desc.anisotropy_clamp = anisotropy_clamp;
        desc.min_filter = FilterMode::Linear;
        assert_eq!(
            check(&desc, &full_context()),
            Err(CreateSamplerError::InvalidFilterModeWithAnisotropy {
                filter_type: SamplerFilterErrorType::MagFilter,
                filter_mode: FilterMode::Nearest,
                anisotropic_clamp: anisotropy_clamp,
            })
        );

        // min and mag linear, mipmap nearest -> MipmapFilter.
        let mut desc = SamplerDescriptor::default();
        desc.anisotropy_clamp = anisotropy_clamp;
        desc.min_filter = FilterMode::Linear;
        desc.mag_filter = FilterMode::Linear;
        assert_eq!(
            check(&desc, &full_context()),
            Err(CreateSamplerError::InvalidMipmapFilterModeWithAnisotropy {
                filter_type: SamplerFilterErrorType::MipmapFilter,
                filter_mode: MipmapFilterMode::Nearest,
                anisotropic_clamp: anisotropy_clamp,
            })
        );

        // All linear passes for every anisotropy value >= 1.
        let mut desc = all_linear();
        desc.anisotropy_clamp = anisotropy_clamp;
        assert_eq!(check(&desc, &full_context()), Ok(()));
    }
}

#[test]
fn anisotropy_filter_matrix_reports_the_first_non_linear_filter() {
    let filter_modes = [FilterMode::Nearest, FilterMode::Linear];
    let mipmap_modes = [MipmapFilterMode::Nearest, MipmapFilterMode::Linear];

    for min in filter_modes {
        for mag in filter_modes {
            for mipmap in mipmap_modes {
                let mut desc = SamplerDescriptor::default();
                desc.anisotropy_clamp = 3;
                desc.min_filter = min;
                desc.mag_filter = mag;
                desc.mipmap_filter = mipmap;

                let expected: Result<(), CreateSamplerError> =
                    if min != FilterMode::Linear {
                        Err(CreateSamplerError::InvalidFilterModeWithAnisotropy {
                            filter_type: SamplerFilterErrorType::MinFilter,
                            filter_mode: min,
                            anisotropic_clamp: 3,
                        })
                    } else if mag != FilterMode::Linear {
                        Err(CreateSamplerError::InvalidFilterModeWithAnisotropy {
                            filter_type: SamplerFilterErrorType::MagFilter,
                            filter_mode: mag,
                            anisotropic_clamp: 3,
                        })
                    } else if mipmap != MipmapFilterMode::Linear {
                        Err(CreateSamplerError::InvalidMipmapFilterModeWithAnisotropy {
                            filter_type: SamplerFilterErrorType::MipmapFilter,
                            filter_mode: mipmap,
                            anisotropic_clamp: 3,
                        })
                    } else {
                        Ok(())
                    };

                // Validation of these filter rules does not depend on features
                // or downlevel flags.
                assert_eq!(check(&desc, &full_context()), expected);
                assert_eq!(check(&desc, &empty_context()), expected);
            }
        }
    }
}

#[test]
fn unit_anisotropy_does_not_constrain_filter_modes() {
    let filter_modes = [FilterMode::Nearest, FilterMode::Linear];
    let mipmap_modes = [MipmapFilterMode::Nearest, MipmapFilterMode::Linear];

    for min in filter_modes {
        for mag in filter_modes {
            for mipmap in mipmap_modes {
                let mut desc = SamplerDescriptor::default();
                desc.anisotropy_clamp = 1;
                desc.min_filter = min;
                desc.mag_filter = mag;
                desc.mipmap_filter = mipmap;

                assert_eq!(check(&desc, &empty_context()), Ok(()));
                assert_eq!(check(&desc, &full_context()), Ok(()));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Effective anisotropy clamp (downlevel-dependent, after validation)
// ---------------------------------------------------------------------------

#[test]
fn effective_anisotropy_clamp_is_clamped_to_16_only_with_the_downlevel_flag() {
    let with_downlevel = downlevel_only_context(DownlevelFlags::ANISOTROPIC_FILTERING);
    let without_downlevel = downlevel_only_context(DownlevelFlags::empty());

    // (requested anisotropy, expected effective clamp with downlevel).
    let cases: [(u16, u16); 11] = [
        (1, 1),
        (2, 2),
        (3, 3),
        (8, 8),
        (15, 15),
        (16, 16),
        (17, 16),
        (32, 16),
        (255, 16),
        (256, 16),
        (65535, 16),
    ];
    for (requested, expected_with_downlevel) in cases {
        let mut desc = all_linear();
        desc.anisotropy_clamp = requested;

        // All of these values pass validation both with and without the
        // downlevel flag; the flag only affects the effective clamp.
        assert_eq!(check(&desc, &with_downlevel), Ok(()));
        assert_eq!(check(&desc, &without_downlevel), Ok(()));

        assert_eq!(
            effective_anisotropy_clamp(&desc, &with_downlevel),
            expected_with_downlevel,
            "with ANISOTROPIC_FILTERING, requested {requested}"
        );
        assert_eq!(
            effective_anisotropy_clamp(&desc, &without_downlevel),
            1,
            "without ANISOTROPIC_FILTERING, requested {requested}"
        );
    }
}

#[test]
fn effective_anisotropy_clamp_boundary_1_and_16() {
    let with_downlevel = SamplerValidationContext {
        features: sampler_features(),
        downlevel: DownlevelFlags::ANISOTROPIC_FILTERING,
    };
    let without_downlevel = SamplerValidationContext {
        features: sampler_features(),
        downlevel: DownlevelFlags::empty(),
    };

    let mut desc = all_linear();

    desc.anisotropy_clamp = 1;
    assert_eq!(check(&desc, &with_downlevel), Ok(()));
    assert_eq!(effective_anisotropy_clamp(&desc, &with_downlevel), 1);
    assert_eq!(effective_anisotropy_clamp(&desc, &without_downlevel), 1);

    desc.anisotropy_clamp = 16;
    assert_eq!(check(&desc, &with_downlevel), Ok(()));
    assert_eq!(effective_anisotropy_clamp(&desc, &with_downlevel), 16);
    assert_eq!(effective_anisotropy_clamp(&desc, &without_downlevel), 1);

    // 17 is accepted by validation; the effective clamp saturates at 16.
    desc.anisotropy_clamp = 17;
    assert_eq!(check(&desc, &with_downlevel), Ok(()));
    assert_eq!(effective_anisotropy_clamp(&desc, &with_downlevel), 16);
    assert_eq!(effective_anisotropy_clamp(&desc, &without_downlevel), 1);

    // 65535 (u16::MAX) is accepted and clamped to 16.
    desc.anisotropy_clamp = u16::MAX;
    assert_eq!(check(&desc, &with_downlevel), Ok(()));
    assert_eq!(effective_anisotropy_clamp(&desc, &with_downlevel), 16);
    assert_eq!(effective_anisotropy_clamp(&desc, &without_downlevel), 1);
}

#[test]
fn effective_anisotropy_clamp_ignores_features_and_other_downlevel_flags() {
    let mut desc = all_linear();
    desc.anisotropy_clamp = 8;

    // Features do not affect the clamp.
    assert_eq!(
        effective_anisotropy_clamp(
            &desc,
            &SamplerValidationContext {
                features: Features::empty(),
                downlevel: DownlevelFlags::ANISOTROPIC_FILTERING,
            }
        ),
        8
    );
    assert_eq!(
        effective_anisotropy_clamp(&desc, &full_context()),
        8
    );

    // Other downlevel flags do not enable anisotropic filtering.
    let other_flags = DownlevelFlags::VIEW_FORMATS
        .union(DownlevelFlags::ARBITRARY_BINDING_VIEW_DIMENSIONS)
        .union(DownlevelFlags::CUBE_ARRAY_TEXTURES)
        .union(DownlevelFlags::UNRESTRICTED_INDEX_BUFFER)
        .union(DownlevelFlags::INDIRECT_EXECUTION);
    assert_eq!(
        effective_anisotropy_clamp(
            &desc,
            &SamplerValidationContext {
                features: sampler_features(),
                downlevel: other_flags,
            }
        ),
        1
    );

    // Adding the flag to those others enables the clamp.
    assert_eq!(
        effective_anisotropy_clamp(
            &desc,
            &SamplerValidationContext {
                features: sampler_features(),
                downlevel: other_flags.union(DownlevelFlags::ANISOTROPIC_FILTERING),
            }
        ),
        8
    );
}

// ---------------------------------------------------------------------------
// Validation order
// ---------------------------------------------------------------------------

#[test]
fn validation_order_is_features_then_lod_then_anisotropy_then_filters() {
    let border_feature = Features::ADDRESS_MODE_CLAMP_TO_BORDER;
    let zero_feature = Features::ADDRESS_MODE_CLAMP_TO_ZERO;

    let mut desc = SamplerDescriptor::default();
    desc.address_modes[2] = AddressMode::ClampToBorder;
    desc.border_color = Some(SamplerBorderColor::Zero);
    desc.lod_min_clamp = -1.0;
    desc.lod_max_clamp = -2.0;
    desc.anisotropy_clamp = 0;
    desc.min_filter = FilterMode::Nearest;
    desc.mag_filter = FilterMode::Nearest;
    desc.mipmap_filter = MipmapFilterMode::Nearest;

    // 1. ClampToBorder feature.
    assert_eq!(
        check(&desc, &empty_context()),
        Err(CreateSamplerError::MissingFeatures(border_feature))
    );

    // 2. Border color Zero feature (once the border feature is present).
    let border_only = features_only_context(border_feature);
    assert_eq!(
        check(&desc, &border_only),
        Err(CreateSamplerError::MissingFeatures(zero_feature))
    );

    // 3. lod_min < 0.
    let all_features = features_only_context(sampler_features());
    assert_eq!(
        check(&desc, &all_features),
        Err(CreateSamplerError::InvalidLodMinClamp(-1.0))
    );

    // 4. lod_max < lod_min.
    desc.lod_min_clamp = 1.0;
    desc.lod_max_clamp = 0.0;
    assert_eq!(
        check(&desc, &all_features),
        Err(CreateSamplerError::InvalidLodMaxClamp {
            lod_min_clamp: 1.0,
            lod_max_clamp: 0.0,
        })
    );

    // 5. anisotropy < 1.
    desc.lod_max_clamp = 32.0;
    assert_eq!(
        check(&desc, &all_features),
        Err(CreateSamplerError::InvalidAnisotropy(0))
    );

    // 6. min_filter, then mag_filter, then mipmap_filter.
    desc.anisotropy_clamp = 4;
    assert_eq!(
        check(&desc, &all_features),
        Err(CreateSamplerError::InvalidFilterModeWithAnisotropy {
            filter_type: SamplerFilterErrorType::MinFilter,
            filter_mode: FilterMode::Nearest,
            anisotropic_clamp: 4,
        })
    );

    desc.min_filter = FilterMode::Linear;
    assert_eq!(
        check(&desc, &all_features),
        Err(CreateSamplerError::InvalidFilterModeWithAnisotropy {
            filter_type: SamplerFilterErrorType::MagFilter,
            filter_mode: FilterMode::Nearest,
            anisotropic_clamp: 4,
        })
    );

    desc.mag_filter = FilterMode::Linear;
    assert_eq!(
        check(&desc, &all_features),
        Err(CreateSamplerError::InvalidMipmapFilterModeWithAnisotropy {
            filter_type: SamplerFilterErrorType::MipmapFilter,
            filter_mode: MipmapFilterMode::Nearest,
            anisotropic_clamp: 4,
        })
    );

    desc.mipmap_filter = MipmapFilterMode::Linear;
    assert_eq!(check(&desc, &all_features), Ok(()));
    // The downlevel flag does not change validation.
    assert_eq!(check(&desc, &full_context()), Ok(()));
    assert_eq!(effective_anisotropy_clamp(&desc, &all_features), 1);
    assert_eq!(effective_anisotropy_clamp(&desc, &full_context()), 4);
}

#[test]
fn zero_border_color_feature_error_precedes_lod_and_anisotropy_errors() {
    let mut desc = SamplerDescriptor::default();
    desc.border_color = Some(SamplerBorderColor::Zero);
    desc.lod_min_clamp = -5.0;
    desc.lod_max_clamp = -10.0;
    desc.anisotropy_clamp = 0;

    assert_eq!(
        check(&desc, &empty_context()),
        Err(CreateSamplerError::MissingFeatures(
            Features::ADDRESS_MODE_CLAMP_TO_ZERO
        ))
    );
    assert_eq!(
        check(
            &desc,
            &features_only_context(Features::ADDRESS_MODE_CLAMP_TO_ZERO)
        ),
        Err(CreateSamplerError::InvalidLodMinClamp(-5.0))
    );
}

#[test]
fn lod_min_check_precedes_lod_max_and_later_checks() {
    // lod_min is negative and lod_max is below lod_min: lod_min wins.
    let mut desc = SamplerDescriptor::default();
    desc.lod_min_clamp = -5.0;
    desc.lod_max_clamp = -10.0;
    desc.anisotropy_clamp = 0;
    assert_eq!(
        check(&desc, &full_context()),
        Err(CreateSamplerError::InvalidLodMinClamp(-5.0))
    );

    // lod max error beats anisotropy and filter errors.
    let mut desc = SamplerDescriptor::default();
    desc.lod_min_clamp = 2.0;
    desc.lod_max_clamp = 1.0;
    desc.anisotropy_clamp = 0;
    assert_eq!(
        check(&desc, &full_context()),
        Err(CreateSamplerError::InvalidLodMaxClamp {
            lod_min_clamp: 2.0,
            lod_max_clamp: 1.0,
        })
    );

    // anisotropy error beats filter errors.
    let mut desc = SamplerDescriptor::default();
    desc.anisotropy_clamp = 0;
    desc.min_filter = FilterMode::Nearest;
    assert_eq!(
        check(&desc, &full_context()),
        Err(CreateSamplerError::InvalidAnisotropy(0))
    );
}

// ---------------------------------------------------------------------------
// Compare function data model
// ---------------------------------------------------------------------------

#[test]
fn compare_function_does_not_affect_validation() {
    let all = [
        CompareFunction::Never,
        CompareFunction::Less,
        CompareFunction::Equal,
        CompareFunction::LessEqual,
        CompareFunction::Greater,
        CompareFunction::NotEqual,
        CompareFunction::GreaterEqual,
        CompareFunction::Always,
    ];
    for compare in all {
        let mut desc = SamplerDescriptor::default();
        desc.compare = Some(compare);
        assert_eq!(check(&desc, &empty_context()), Ok(()));
    }

    assert!(!CompareFunction::Never.needs_ref_value());
    assert!(!CompareFunction::Always.needs_ref_value());
    for compare in [
        CompareFunction::Less,
        CompareFunction::Equal,
        CompareFunction::LessEqual,
        CompareFunction::Greater,
        CompareFunction::NotEqual,
        CompareFunction::GreaterEqual,
    ] {
        assert!(compare.needs_ref_value());
    }
}

// ---------------------------------------------------------------------------
// Correspondence with the wgpu-types 31.0.1 dev-dependency
// ---------------------------------------------------------------------------

fn oracle_address_mode(mode: AddressMode) -> wgpu_types::AddressMode {
    match mode {
        AddressMode::ClampToEdge => wgpu_types::AddressMode::ClampToEdge,
        AddressMode::Repeat => wgpu_types::AddressMode::Repeat,
        AddressMode::MirrorRepeat => wgpu_types::AddressMode::MirrorRepeat,
        AddressMode::ClampToBorder => wgpu_types::AddressMode::ClampToBorder,
    }
}

fn oracle_filter_mode(mode: FilterMode) -> wgpu_types::FilterMode {
    match mode {
        FilterMode::Nearest => wgpu_types::FilterMode::Nearest,
        FilterMode::Linear => wgpu_types::FilterMode::Linear,
    }
}

fn oracle_mipmap_filter_mode(mode: MipmapFilterMode) -> wgpu_types::MipmapFilterMode {
    match mode {
        MipmapFilterMode::Nearest => wgpu_types::MipmapFilterMode::Nearest,
        MipmapFilterMode::Linear => wgpu_types::MipmapFilterMode::Linear,
    }
}

fn oracle_border_color(color: SamplerBorderColor) -> wgpu_types::SamplerBorderColor {
    match color {
        SamplerBorderColor::TransparentBlack => wgpu_types::SamplerBorderColor::TransparentBlack,
        SamplerBorderColor::OpaqueBlack => wgpu_types::SamplerBorderColor::OpaqueBlack,
        SamplerBorderColor::OpaqueWhite => wgpu_types::SamplerBorderColor::OpaqueWhite,
        SamplerBorderColor::Zero => wgpu_types::SamplerBorderColor::Zero,
    }
}

fn oracle_compare_function(compare: CompareFunction) -> wgpu_types::CompareFunction {
    match compare {
        CompareFunction::Never => wgpu_types::CompareFunction::Never,
        CompareFunction::Less => wgpu_types::CompareFunction::Less,
        CompareFunction::Equal => wgpu_types::CompareFunction::Equal,
        CompareFunction::LessEqual => wgpu_types::CompareFunction::LessEqual,
        CompareFunction::Greater => wgpu_types::CompareFunction::Greater,
        CompareFunction::NotEqual => wgpu_types::CompareFunction::NotEqual,
        CompareFunction::GreaterEqual => wgpu_types::CompareFunction::GreaterEqual,
        CompareFunction::Always => wgpu_types::CompareFunction::Always,
    }
}

#[test]
fn enums_and_defaults_correspond_to_the_wgpu_types_oracle() {
    // Defaults agree with wgpu-types 31.0.1.
    assert_eq!(
        oracle_address_mode(AddressMode::default()),
        wgpu_types::AddressMode::default()
    );
    assert_eq!(
        oracle_filter_mode(FilterMode::default()),
        wgpu_types::FilterMode::default()
    );
    assert_eq!(
        oracle_mipmap_filter_mode(MipmapFilterMode::default()),
        wgpu_types::MipmapFilterMode::default()
    );
    assert_eq!(
        oracle_compare_function(CompareFunction::default()),
        wgpu_types::CompareFunction::default()
    );

    // Every port variant maps, via the exhaustive helpers above, onto the
    // same-named oracle variant.
    assert_eq!(
        oracle_address_mode(AddressMode::ClampToEdge),
        wgpu_types::AddressMode::ClampToEdge
    );
    assert_eq!(
        oracle_address_mode(AddressMode::Repeat),
        wgpu_types::AddressMode::Repeat
    );
    assert_eq!(
        oracle_address_mode(AddressMode::MirrorRepeat),
        wgpu_types::AddressMode::MirrorRepeat
    );
    assert_eq!(
        oracle_address_mode(AddressMode::ClampToBorder),
        wgpu_types::AddressMode::ClampToBorder
    );
    assert_eq!(
        oracle_filter_mode(FilterMode::Nearest),
        wgpu_types::FilterMode::Nearest
    );
    assert_eq!(
        oracle_filter_mode(FilterMode::Linear),
        wgpu_types::FilterMode::Linear
    );
    assert_eq!(
        oracle_mipmap_filter_mode(MipmapFilterMode::Nearest),
        wgpu_types::MipmapFilterMode::Nearest
    );
    assert_eq!(
        oracle_mipmap_filter_mode(MipmapFilterMode::Linear),
        wgpu_types::MipmapFilterMode::Linear
    );
    assert_eq!(
        oracle_border_color(SamplerBorderColor::TransparentBlack),
        wgpu_types::SamplerBorderColor::TransparentBlack
    );
    assert_eq!(
        oracle_border_color(SamplerBorderColor::OpaqueBlack),
        wgpu_types::SamplerBorderColor::OpaqueBlack
    );
    assert_eq!(
        oracle_border_color(SamplerBorderColor::OpaqueWhite),
        wgpu_types::SamplerBorderColor::OpaqueWhite
    );
    assert_eq!(
        oracle_border_color(SamplerBorderColor::Zero),
        wgpu_types::SamplerBorderColor::Zero
    );
    for compare in [
        CompareFunction::Never,
        CompareFunction::Less,
        CompareFunction::Equal,
        CompareFunction::LessEqual,
        CompareFunction::Greater,
        CompareFunction::NotEqual,
        CompareFunction::GreaterEqual,
        CompareFunction::Always,
    ] {
        assert_eq!(
            compare.needs_ref_value(),
            oracle_compare_function(compare).needs_ref_value()
        );
    }

    // The descriptor defaults agree field by field with the oracle.
    let oracle = wgpu_types::SamplerDescriptor::<&'static str>::default();
    let desc = SamplerDescriptor::default();
    assert_eq!(
        oracle_address_mode(desc.address_modes[0]),
        oracle.address_mode_u
    );
    assert_eq!(
        oracle_address_mode(desc.address_modes[1]),
        oracle.address_mode_v
    );
    assert_eq!(
        oracle_address_mode(desc.address_modes[2]),
        oracle.address_mode_w
    );
    assert_eq!(oracle_filter_mode(desc.mag_filter), oracle.mag_filter);
    assert_eq!(oracle_filter_mode(desc.min_filter), oracle.min_filter);
    assert_eq!(
        oracle_mipmap_filter_mode(desc.mipmap_filter),
        oracle.mipmap_filter
    );
    assert_eq!(desc.lod_min_clamp, oracle.lod_min_clamp);
    assert_eq!(desc.lod_max_clamp, oracle.lod_max_clamp);
    assert_eq!(
        desc.compare.map(oracle_compare_function),
        oracle.compare
    );
    assert_eq!(desc.anisotropy_clamp, oracle.anisotropy_clamp);
    assert_eq!(
        desc.border_color.map(oracle_border_color),
        oracle.border_color
    );
}
