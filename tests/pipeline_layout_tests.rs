//! Rule-by-rule, boundary and ordering tests for pipeline-layout validation.
//!
//! The expected behaviour is derived from the pinned upstream commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`:
//!
//! * `wgpu-core/src/device/resource.rs`, `Device::create_pipeline_layout_impl`
//!   (lines 4382-4493): bind-group count, immediate feature/range/alignment,
//!   per-layout merge and merged count validation;
//! * `wgpu-core/src/binding_model.rs`: `CreatePipelineLayoutError`
//!   (lines 1389-1435), `PipelineLayoutDescriptor` (lines 1476-1499),
//!   `PipelineLayout` (lines 1501-1512), and the existing
//!   `BindingTypeMaxCountValidator` / `PerStageBindingTypeCounter` semantics;
//! * `wgpu-types`: `IMMEDIATE_DATA_ALIGNMENT = 4`, `Limits::max_immediate_size`
//!   and `Features::IMMEDIATES`.
//!
//! Only public crate APIs are used. The oracle checks compare
//! `IMMEDIATE_DATA_ALIGNMENT`, the default `max_immediate_size` and the
//! existence of `Features::IMMEDIATES` against the `wgpu-types` 31.0.1
//! dev-dependency. There is no `wgpu-core` dependency, so the merged-count
//! expectations are hand-written from the pinned sources.
//!
//! Where an input violates several rules, the test asserts the error of the
//! earliest check in upstream order (documented in `src/pipeline_layout.rs`).
//! Summaries are built with `BindGroupLayoutSummary::from_entries`, which
//! reproduces the validator upstream builds during bind-group-layout
//! creation; per-layout entry validation itself is tested in
//! `tests/bind_group_tests.rs` and is deliberately not repeated here.

use wgpu_rattle::bind_group::{
    BindGroupLayoutEntry, BindingType, BindingTypeMaxCountError, BindingTypeMaxCountErrorKind,
    BindingTypeMaxCountValidator, BindingZone, CreateBindGroupLayoutError, SamplerBindingType,
    ShaderStages, StorageTextureAccess, TextureSampleType,
};
use wgpu_rattle::binding::BufferBindingType;
use wgpu_rattle::extent::TextureViewDimension;
use wgpu_rattle::format::TextureFormat;
use wgpu_rattle::limits::Limits;
use wgpu_rattle::pipeline_layout::{
    validate_pipeline_layout, BindGroupLayoutSummary, CreatePipelineLayoutError,
    PipelineLayoutDescriptor, PipelineLayoutFeature, PipelineLayoutInfo,
    PipelineLayoutValidationContext, IMMEDIATE_DATA_ALIGNMENT,
};

// ---------------------------------------------------------------------------
// Stage shorthands and entry helpers
// ---------------------------------------------------------------------------

const VERTEX: ShaderStages = ShaderStages::VERTEX;
const FRAGMENT: ShaderStages = ShaderStages::FRAGMENT;
const COMPUTE: ShaderStages = ShaderStages::COMPUTE;
const VERTEX_FRAGMENT: ShaderStages = ShaderStages::VERTEX_FRAGMENT;
const CLOSEST_HIT: ShaderStages = ShaderStages::CLOSEST_HIT;

fn uniform_type() -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn dynamic_uniform_type() -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Uniform,
        has_dynamic_offset: true,
        min_binding_size: None,
    }
}

fn storage_type() -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Storage { read_only: false },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn dynamic_storage_type() -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Storage { read_only: false },
        has_dynamic_offset: true,
        min_binding_size: None,
    }
}

fn sampler_type() -> BindingType {
    BindingType::Sampler(SamplerBindingType::Filtering)
}

fn texture_type() -> BindingType {
    BindingType::Texture {
        sample_type: TextureSampleType::Float { filterable: true },
        view_dimension: TextureViewDimension::D2,
        multisampled: false,
    }
}

fn storage_texture_type() -> BindingType {
    BindingType::StorageTexture {
        access: StorageTextureAccess::WriteOnly,
        format: TextureFormat::Rgba8Unorm,
        view_dimension: TextureViewDimension::D2,
    }
}

fn accel_type() -> BindingType {
    BindingType::AccelerationStructure {
        vertex_return: false,
    }
}

fn external_type() -> BindingType {
    BindingType::ExternalTexture
}

fn entry(binding: u32, visibility: ShaderStages, ty: BindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    }
}

fn with_count(mut entry: BindGroupLayoutEntry, count: u32) -> BindGroupLayoutEntry {
    entry.count = Some(count);
    entry
}

/// Append `count` entries of the same type, with binding indices starting at
/// `start_binding`.
fn add_entries(
    entries: &mut Vec<BindGroupLayoutEntry>,
    start_binding: u32,
    count: u32,
    visibility: ShaderStages,
    ty: BindingType,
) {
    let mut i = 0;
    while i < count {
        entries.push(entry(start_binding + i, visibility, ty));
        i += 1;
    }
}

fn repeated_entries(
    start_binding: u32,
    count: u32,
    visibility: ShaderStages,
    ty: BindingType,
) -> Vec<BindGroupLayoutEntry> {
    let mut entries = Vec::new();
    add_entries(&mut entries, start_binding, count, visibility, ty);
    entries
}

/// `BindGroupLayoutSummary::from_entries` for a raw entry list.
fn layout_of(entries: Vec<BindGroupLayoutEntry>) -> BindGroupLayoutSummary {
    BindGroupLayoutSummary::from_entries(entries)
}

/// A layout with `count` non-array bindings of one type/visibility, using
/// binding indices `0..count`.
fn layout_count(count: u32, visibility: ShaderStages, ty: BindingType) -> BindGroupLayoutSummary {
    layout_of(repeated_entries(0, count, visibility, ty))
}

/// The validator `BindingTypeMaxCountValidator::add_binding` builds from
/// `entries`, computed here independently of `from_entries`.
fn validator_of(entries: &[BindGroupLayoutEntry]) -> BindingTypeMaxCountValidator {
    let mut validator = BindingTypeMaxCountValidator::default();
    let mut i = 0;
    while i < entries.len() {
        validator.add_binding(&entries[i]);
        i += 1;
    }
    validator
}

// ---------------------------------------------------------------------------
// Context and descriptor helpers
// ---------------------------------------------------------------------------

fn ctx() -> PipelineLayoutValidationContext {
    PipelineLayoutValidationContext::new(Limits::defaults())
}

fn ctx_limits(limits: Limits) -> PipelineLayoutValidationContext {
    PipelineLayoutValidationContext::new(limits)
}

fn ctx_immediates(limits: Limits) -> PipelineLayoutValidationContext {
    PipelineLayoutValidationContext::new(limits).with_immediates(true)
}

fn ctx_strict(limits: Limits) -> PipelineLayoutValidationContext {
    PipelineLayoutValidationContext::new(limits).with_strict_webgpu_compliance(true)
}

fn desc(
    bind_group_layouts: Vec<Option<BindGroupLayoutSummary>>,
    immediate_size: u32,
) -> PipelineLayoutDescriptor {
    PipelineLayoutDescriptor::new(bind_group_layouts, immediate_size)
}

fn max_count_error(
    kind: BindingTypeMaxCountErrorKind,
    zone: BindingZone,
    limit: u32,
    count: u32,
) -> BindingTypeMaxCountError {
    BindingTypeMaxCountError {
        kind,
        zone,
        limit,
        count,
    }
}

fn expect_too_many_bindings(
    result: Result<PipelineLayoutInfo, CreatePipelineLayoutError>,
    kind: BindingTypeMaxCountErrorKind,
    zone: BindingZone,
    limit: u32,
    count: u32,
) {
    assert_eq!(
        result,
        Err(CreatePipelineLayoutError::TooManyBindings(
            max_count_error(kind, zone, limit, count)
        ))
    );
}

/// Assert that validation succeeds and return the info.
fn expect_ok(result: Result<PipelineLayoutInfo, CreatePipelineLayoutError>) -> PipelineLayoutInfo {
    match result {
        Ok(info) => info,
        Err(error) => panic!("expected Ok, got {:?}", error),
    }
}

// ---------------------------------------------------------------------------
// Constants and context shape
// ---------------------------------------------------------------------------

#[test]
fn immediate_data_alignment_matches_wgpu_types_oracle() {
    // Pinned constant from wgpu-types/src/lib.rs line 258.
    assert_eq!(IMMEDIATE_DATA_ALIGNMENT, 4);
    assert_eq!(
        IMMEDIATE_DATA_ALIGNMENT,
        wgpu_types::IMMEDIATE_DATA_ALIGNMENT
    );

    // Default `max_immediate_size` is zero both upstream and in the port.
    assert_eq!(
        Limits::defaults().max_immediate_size,
        wgpu_types::Limits::defaults().max_immediate_size
    );
    assert_eq!(Limits::defaults().max_immediate_size, 0);

    // Upstream has a real feature bit for immediates. The port's `Features`
    // has all 32 bits allocated, so this module's context uses the explicit
    // `immediates: bool` toggle instead.
    assert!(!wgpu_types::Features::IMMEDIATES.is_empty());
}

#[test]
fn context_defaults_and_builders() {
    let default_ctx = PipelineLayoutValidationContext::default();
    assert_eq!(default_ctx.limits, Limits::defaults());
    assert!(!default_ctx.immediates);
    assert!(!default_ctx.strict_webgpu_compliance);
    assert_eq!(
        default_ctx,
        PipelineLayoutValidationContext::new(Limits::defaults())
    );

    let mut limits = Limits::defaults();
    limits.max_bind_groups = 7;
    let custom = PipelineLayoutValidationContext::new(limits.clone())
        .with_immediates(true)
        .with_strict_webgpu_compliance(true);
    assert_eq!(custom.limits, limits);
    assert!(custom.immediates);
    assert!(custom.strict_webgpu_compliance);

    // Builders can also turn a flag back off.
    let off = custom
        .with_immediates(false)
        .with_strict_webgpu_compliance(false);
    assert!(!off.immediates);
    assert!(!off.strict_webgpu_compliance);
}

#[test]
fn descriptor_default_and_new_helpers() {
    assert_eq!(
        PipelineLayoutDescriptor::default(),
        PipelineLayoutDescriptor::new(Vec::new(), 0)
    );
    assert_eq!(PipelineLayoutDescriptor::default().label, None);
    assert!(PipelineLayoutDescriptor::default().bind_group_layouts.is_empty());
    assert_eq!(PipelineLayoutDescriptor::default().immediate_size, 0);
}

#[test]
fn empty_descriptor_passes_with_no_bind_groups() {
    let info = expect_ok(validate_pipeline_layout(&desc(Vec::new(), 0), &ctx()));
    assert_eq!(info.label, "");
    assert!(info.bind_group_layouts.is_empty());
    assert!(info.non_empty_layout_indices.is_empty());
    assert_eq!(info.immediate_size, 0);
    assert_eq!(
        info.binding_count_validator,
        BindingTypeMaxCountValidator::default()
    );
    assert_eq!(
        info.buffers_and_acceleration_structures_in_vertex_stage,
        0
    );

    // An empty descriptor still runs the immediate checks.
    let mut limits = Limits::defaults();
    limits.max_immediate_size = 4;
    let info = expect_ok(validate_pipeline_layout(
        &desc(Vec::new(), 4),
        &ctx_immediates(limits),
    ));
    assert_eq!(info.immediate_size, 4);
}

// ---------------------------------------------------------------------------
// Bind-group layout count (upstream step 1)
// ---------------------------------------------------------------------------

#[test]
fn bind_group_count_default_limit_boundary() {
    let layouts = vec![
        Some(layout_count(1, VERTEX, uniform_type())),
        Some(layout_count(1, VERTEX, uniform_type())),
        Some(layout_count(1, VERTEX, uniform_type())),
        Some(layout_count(1, VERTEX, uniform_type())),
    ];
    let info = expect_ok(validate_pipeline_layout(&desc(layouts, 0), &ctx()));
    assert_eq!(info.non_empty_layout_indices, vec![0, 1, 2, 3]);
    assert_eq!(
        info.buffers_and_acceleration_structures_in_vertex_stage,
        4
    );

    // Exactly one more slot than `max_bind_groups = 4`.
    assert_eq!(
        validate_pipeline_layout(
            &desc(
                vec![
                    Some(layout_count(1, VERTEX, uniform_type())),
                    Some(layout_count(1, VERTEX, uniform_type())),
                    Some(layout_count(1, VERTEX, uniform_type())),
                    Some(layout_count(1, VERTEX, uniform_type())),
                    Some(layout_count(1, VERTEX, uniform_type())),
                ],
                0,
            ),
            &ctx(),
        ),
        Err(CreatePipelineLayoutError::TooManyGroups {
            actual: 5,
            max: 4,
        })
    );
}

#[test]
fn none_slots_still_count_toward_max_bind_groups() {
    // Four `None` slots: within `max_bind_groups = 4`.
    let info = expect_ok(validate_pipeline_layout(
        &desc(vec![None, None, None, None], 0),
        &ctx(),
    ));
    assert_eq!(info.bind_group_layouts, vec![None, None, None, None]);
    assert!(info.non_empty_layout_indices.is_empty());

    // Five `None` slots: `len()` exceeds the limit before any slot is skipped.
    assert_eq!(
        validate_pipeline_layout(&desc(vec![None, None, None, None, None], 0), &ctx()),
        Err(CreatePipelineLayoutError::TooManyGroups {
            actual: 5,
            max: 4,
        })
    );
}

#[test]
fn bind_group_count_custom_limits_including_zero() {
    let mut zero_limits = Limits::defaults();
    zero_limits.max_bind_groups = 0;
    let zero = ctx_limits(zero_limits);
    // Zero slots fit a zero limit; one `None` slot does not.
    assert!(validate_pipeline_layout(&desc(Vec::new(), 0), &zero).is_ok());
    assert_eq!(
        validate_pipeline_layout(&desc(vec![None], 0), &zero),
        Err(CreatePipelineLayoutError::TooManyGroups {
            actual: 1,
            max: 0,
        })
    );

    let mut three_limits = Limits::defaults();
    three_limits.max_bind_groups = 3;
    let three = ctx_limits(three_limits);
    assert!(validate_pipeline_layout(&desc(vec![None, None, None], 0), &three).is_ok());
    assert_eq!(
        validate_pipeline_layout(&desc(vec![None, None, None, None], 0), &three),
        Err(CreatePipelineLayoutError::TooManyGroups {
            actual: 4,
            max: 3,
        })
    );

    // u32::MAX converts to usize without truncation on the supported host.
    let mut huge_limits = Limits::defaults();
    huge_limits.max_bind_groups = u32::MAX;
    let huge = ctx_limits(huge_limits);
    assert!(validate_pipeline_layout(&desc(vec![None, None, None, None, None], 0), &huge).is_ok());
}

#[test]
fn too_many_groups_is_checked_before_immediate_checks() {
    let mut limits = Limits::defaults();
    limits.max_bind_groups = 2;
    // The layouts also exceed the sampled-texture count limit, and the
    // immediate size needs a feature, exceeds the range and is misaligned.
    // `TooManyGroups` still wins because it is upstream's first check.
    let heavy = layout_count(9, VERTEX, texture_type());
    let d = desc(
        vec![Some(heavy.clone()), Some(heavy.clone()), None],
        3,
    );
    assert_eq!(
        validate_pipeline_layout(&d, &ctx_limits(limits.clone())),
        Err(CreatePipelineLayoutError::TooManyGroups {
            actual: 3,
            max: 2,
        })
    );
    let immediate_on = ctx_immediates(limits);
    assert_eq!(
        validate_pipeline_layout(&d, &immediate_on),
        Err(CreatePipelineLayoutError::TooManyGroups {
            actual: 3,
            max: 2,
        })
    );
}

// ---------------------------------------------------------------------------
// Immediate data (upstream steps 2-4)
// ---------------------------------------------------------------------------

#[test]
fn immediate_zero_is_always_accepted() {
    // Default limits have `max_immediate_size == 0`; zero needs no feature.
    let info = expect_ok(validate_pipeline_layout(&desc(Vec::new(), 0), &ctx()));
    assert_eq!(info.immediate_size, 0);

    // Zero stays valid with the feature on, with a non-zero limit and with
    // binding groups present.
    let mut limits = Limits::defaults();
    limits.max_immediate_size = 4;
    let info = expect_ok(validate_pipeline_layout(
        &desc(
            vec![Some(layout_count(1, VERTEX, uniform_type()))],
            0,
        ),
        &ctx_immediates(limits),
    ));
    assert_eq!(info.immediate_size, 0);
}

#[test]
fn nonzero_immediate_size_requires_the_immediates_toggle() {
    // Default context: feature off and max_immediate_size = 0. The feature
    // check is first, so a range violation is not reported.
    assert_eq!(
        validate_pipeline_layout(&desc(Vec::new(), 4), &ctx()),
        Err(CreatePipelineLayoutError::MissingFeatures(
            PipelineLayoutFeature::Immediates
        ))
    );

    // Feature check also precedes alignment: size 3 is misaligned.
    assert_eq!(
        validate_pipeline_layout(&desc(Vec::new(), 3), &ctx()),
        Err(CreatePipelineLayoutError::MissingFeatures(
            PipelineLayoutFeature::Immediates
        ))
    );

    // Feature check precedes range: size 12 exceeds a limit of 8.
    let mut limits = Limits::defaults();
    limits.max_immediate_size = 8;
    assert_eq!(
        validate_pipeline_layout(&desc(Vec::new(), 12), &ctx_limits(limits.clone())),
        Err(CreatePipelineLayoutError::MissingFeatures(
            PipelineLayoutFeature::Immediates
        ))
    );

    // With the toggle on, the same size 12 reports the range error...
    assert_eq!(
        validate_pipeline_layout(&desc(Vec::new(), 12), &ctx_immediates(limits.clone())),
        Err(CreatePipelineLayoutError::ImmediateRangeTooLarge {
            size: 12,
            max: 8,
        })
    );

    // ...and feasible aligned sizes pass.
    let info = expect_ok(validate_pipeline_layout(
        &desc(Vec::new(), 8),
        &ctx_immediates(limits.clone()),
    ));
    assert_eq!(info.immediate_size, 8);
    assert!(validate_pipeline_layout(&desc(Vec::new(), 4), &ctx_immediates(limits)).is_ok());
}

#[test]
fn immediate_range_is_checked_before_alignment() {
    let mut limits = Limits::defaults();
    limits.max_immediate_size = 8;
    let immediate_ctx = ctx_immediates(limits);

    // 12 is aligned but over the limit -> range error.
    assert_eq!(
        validate_pipeline_layout(&desc(Vec::new(), 12), &immediate_ctx),
        Err(CreatePipelineLayoutError::ImmediateRangeTooLarge {
            size: 12,
            max: 8,
        })
    );
    // 9 is both misaligned and over the limit -> range error wins.
    assert_eq!(
        validate_pipeline_layout(&desc(Vec::new(), 9), &immediate_ctx),
        Err(CreatePipelineLayoutError::ImmediateRangeTooLarge {
            size: 9,
            max: 8,
        })
    );
    // 6 is misaligned but within the limit -> alignment error.
    assert_eq!(
        validate_pipeline_layout(&desc(Vec::new(), 6), &immediate_ctx),
        Err(CreatePipelineLayoutError::MisalignedImmediateSize { size: 6 })
    );

    // With max = 4, an over-limit misaligned size is a range error, not an
    // alignment error.
    let mut four_limits = Limits::defaults();
    four_limits.max_immediate_size = 4;
    let four_ctx = ctx_immediates(four_limits);
    assert_eq!(
        validate_pipeline_layout(&desc(Vec::new(), 5), &four_ctx),
        Err(CreatePipelineLayoutError::ImmediateRangeTooLarge {
            size: 5,
            max: 4,
        })
    );
    assert_eq!(
        validate_pipeline_layout(&desc(Vec::new(), 6), &four_ctx),
        Err(CreatePipelineLayoutError::ImmediateRangeTooLarge {
            size: 6,
            max: 4,
        })
    );
    assert_eq!(
        validate_pipeline_layout(&desc(Vec::new(), 3), &four_ctx),
        Err(CreatePipelineLayoutError::MisalignedImmediateSize { size: 3 })
    );
    assert!(validate_pipeline_layout(&desc(Vec::new(), 4), &four_ctx).is_ok());

    // With max = 0, every non-zero size is out of range before alignment.
    let zero_ctx = ctx_immediates(Limits::defaults());
    let mut size = 1u32;
    while size <= 8 {
        assert_eq!(
            validate_pipeline_layout(&desc(Vec::new(), size), &zero_ctx),
            Err(CreatePipelineLayoutError::ImmediateRangeTooLarge {
                size,
                max: 0,
            })
        );
        size += 1;
    }
}

#[test]
fn immediate_alignment_boundaries() {
    let mut limits = Limits::defaults();
    limits.max_immediate_size = 16;
    let immediate_ctx = ctx_immediates(limits);

    // Multiples of 4 up to the limit pass.
    let mut size = 0u32;
    while size <= 16 {
        assert!(validate_pipeline_layout(&desc(Vec::new(), size), &immediate_ctx).is_ok());
        size += 4;
    }

    // Every other size in 0..=16 is rejected for alignment.
    let misaligned = [1u32, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15];
    let mut i = 0;
    while i < misaligned.len() {
        let size = misaligned[i];
        assert_eq!(
            validate_pipeline_layout(&desc(Vec::new(), size), &immediate_ctx),
            Err(CreatePipelineLayoutError::MisalignedImmediateSize { size })
        );
        i += 1;
    }

    // u32 boundary with max_immediate_size = u32::MAX: the range check passes
    // and only alignment distinguishes sizes.
    let mut max_limits = Limits::defaults();
    max_limits.max_immediate_size = u32::MAX;
    let max_ctx = ctx_immediates(max_limits);
    assert!(validate_pipeline_layout(
        &desc(Vec::new(), u32::MAX - 3),
        &max_ctx
    )
    .is_ok());
    assert_eq!(
        validate_pipeline_layout(&desc(Vec::new(), u32::MAX), &max_ctx),
        Err(CreatePipelineLayoutError::MisalignedImmediateSize { size: u32::MAX })
    );
    assert_eq!(
        validate_pipeline_layout(&desc(Vec::new(), u32::MAX - 1), &max_ctx),
        Err(CreatePipelineLayoutError::MisalignedImmediateSize {
            size: u32::MAX - 1,
        })
    );
    assert_eq!(
        validate_pipeline_layout(&desc(Vec::new(), u32::MAX - 2), &max_ctx),
        Err(CreatePipelineLayoutError::MisalignedImmediateSize {
            size: u32::MAX - 2,
        })
    );
}

#[test]
fn immediate_checks_precede_merged_binding_count_validation() {
    // Two layouts, each with 9 vertex sampled textures (within the per-layout
    // limit of 16). Merged they are 18, over the limit.
    let heavy = vec![
        Some(layout_count(9, VERTEX, texture_type())),
        Some(layout_count(9, VERTEX, texture_type())),
    ];

    // No IMMEDIATES feature: MissingFeatures wins over TooManyBindings.
    assert_eq!(
        validate_pipeline_layout(&desc(heavy.clone(), 3), &ctx()),
        Err(CreatePipelineLayoutError::MissingFeatures(
            PipelineLayoutFeature::Immediates
        ))
    );

    // Feature on, too large: ImmediateRangeTooLarge wins over TooManyBindings.
    let mut small_limits = Limits::defaults();
    small_limits.max_immediate_size = 4;
    assert_eq!(
        validate_pipeline_layout(
            &desc(heavy.clone(), 8),
            &ctx_immediates(small_limits.clone())
        ),
        Err(CreatePipelineLayoutError::ImmediateRangeTooLarge {
            size: 8,
            max: 4,
        })
    );

    // Feature on, in range, misaligned: MisalignedImmediateSize wins.
    let mut big_limits = Limits::defaults();
    big_limits.max_immediate_size = 16;
    assert_eq!(
        validate_pipeline_layout(
            &desc(heavy.clone(), 6),
            &ctx_immediates(big_limits.clone())
        ),
        Err(CreatePipelineLayoutError::MisalignedImmediateSize { size: 6 })
    );

    // Feature on, in range and aligned: the count error is finally reported.
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(heavy, 8), &ctx_immediates(big_limits)),
        BindingTypeMaxCountErrorKind::SampledTextures,
        BindingZone::Stage(VERTEX),
        16,
        18,
    );
}

// ---------------------------------------------------------------------------
// Merged per-stage counts
// ---------------------------------------------------------------------------

#[test]
fn merged_sampled_textures_across_layouts() {
    // Each layout alone has 8 sampled textures (<= 16); merged they are 16.
    let a = layout_count(8, VERTEX, texture_type());
    let b = layout_count(8, VERTEX, texture_type());
    let info = expect_ok(validate_pipeline_layout(
        &desc(vec![Some(a.clone()), Some(b.clone())], 0),
        &ctx(),
    ));
    assert_eq!(info.non_empty_layout_indices, vec![0, 1]);

    // A third layout's single sampled texture pushes the merged count to 17.
    let c = layout_count(1, VERTEX, texture_type());
    expect_too_many_bindings(
        validate_pipeline_layout(
            &desc(vec![Some(a), Some(b), Some(c)], 0),
            &ctx(),
        ),
        BindingTypeMaxCountErrorKind::SampledTextures,
        BindingZone::Stage(VERTEX),
        16,
        17,
    );
}

#[test]
fn merged_counts_use_the_per_stage_maximum_not_the_total() {
    let mut limits = Limits::defaults();
    limits.max_sampled_textures_per_shader_stage = 5;
    let five = ctx_limits(limits.clone());

    // 5 vertex + 5 fragment sampled textures: per-stage maxima are both 5,
    // so the pipeline layout passes even though the sum is 10.
    let vertex = layout_count(5, VERTEX, texture_type());
    let fragment = layout_count(5, FRAGMENT, texture_type());
    assert!(validate_pipeline_layout(
        &desc(vec![Some(vertex.clone()), Some(fragment.clone())], 0),
        &five
    )
    .is_ok());

    // Adding one more vertex-visible texture makes the vertex stage 6.
    let extra = layout_count(1, VERTEX, texture_type());
    expect_too_many_bindings(
        validate_pipeline_layout(
            &desc(vec![Some(vertex), Some(fragment), Some(extra)], 0),
            &five,
        ),
        BindingTypeMaxCountErrorKind::SampledTextures,
        BindingZone::Stage(VERTEX),
        5,
        6,
    );
}

#[test]
fn merged_stage_tie_reports_every_maximal_stage() {
    let mut limits = Limits::defaults();
    limits.max_uniform_buffers_per_shader_stage = 5;
    let five = ctx_limits(limits);

    // vertex = 3 + 2 = 5, fragment = 3 + 2 = 5: exactly at the limit.
    let a = layout_count(3, VERTEX, uniform_type());
    let b = layout_count(3, FRAGMENT, uniform_type());
    let c = layout_count(2, VERTEX_FRAGMENT, uniform_type());
    assert!(validate_pipeline_layout(
        &desc(vec![Some(a.clone()), Some(b.clone()), Some(c.clone())], 0),
        &five
    )
    .is_ok());

    // One more vertex+fragment uniform makes both stages 6, so the zone is the
    // union of the tied stages.
    let d = layout_count(1, VERTEX_FRAGMENT, uniform_type());
    expect_too_many_bindings(
        validate_pipeline_layout(
            &desc(
                vec![Some(a), Some(b), Some(c), Some(d)],
                0,
            ),
            &five,
        ),
        BindingTypeMaxCountErrorKind::UniformBuffers,
        BindingZone::Stage(VERTEX_FRAGMENT),
        5,
        6,
    );
}

#[test]
fn merged_samplers_limit() {
    // Each layout alone is valid (9 and 8 <= 16); merged = 17 > 16.
    let a = layout_count(9, VERTEX, sampler_type());
    let b = layout_count(8, VERTEX, sampler_type());
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(vec![Some(a), Some(b)], 0), &ctx()),
        BindingTypeMaxCountErrorKind::Samplers,
        BindingZone::Stage(VERTEX),
        16,
        17,
    );
}

#[test]
fn merged_storage_textures_limit() {
    // Each layout alone is valid (2 and 3 <= 4); merged = 5 > 4.
    let a = layout_count(2, COMPUTE, storage_texture_type());
    let b = layout_count(3, COMPUTE, storage_texture_type());
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(vec![Some(a), Some(b)], 0), &ctx()),
        BindingTypeMaxCountErrorKind::StorageTextures,
        BindingZone::Stage(COMPUTE),
        4,
        5,
    );
}

#[test]
fn merged_uniform_buffers_limit() {
    // 6 + 6 = 12 == limit passes.
    let a = layout_count(6, VERTEX, uniform_type());
    let b = layout_count(6, VERTEX, uniform_type());
    assert!(validate_pipeline_layout(
        &desc(vec![Some(a.clone()), Some(b.clone())], 0),
        &ctx()
    )
    .is_ok());

    // One more -> 13 > 12.
    let c = layout_count(1, VERTEX, uniform_type());
    expect_too_many_bindings(
        validate_pipeline_layout(
            &desc(vec![Some(a), Some(b), Some(c)], 0),
            &ctx(),
        ),
        BindingTypeMaxCountErrorKind::UniformBuffers,
        BindingZone::Stage(VERTEX),
        12,
        13,
    );
}

#[test]
fn merged_storage_buffers_limit() {
    // 4 + 4 = 8 == limit passes.
    let a = layout_count(4, VERTEX, storage_type());
    let b = layout_count(4, VERTEX, storage_type());
    assert!(validate_pipeline_layout(
        &desc(vec![Some(a.clone()), Some(b.clone())], 0),
        &ctx()
    )
    .is_ok());

    // One more -> 9 > 8.
    let c = layout_count(1, VERTEX, storage_type());
    expect_too_many_bindings(
        validate_pipeline_layout(
            &desc(vec![Some(a), Some(b), Some(c)], 0),
            &ctx(),
        ),
        BindingTypeMaxCountErrorKind::StorageBuffers,
        BindingZone::Stage(VERTEX),
        8,
        9,
    );
}

#[test]
fn merged_external_textures_use_conservative_counts() {
    // Each external texture counts as 4 sampled textures, 1 sampler and 1
    // uniform buffer. Two layouts with 2 external textures each total
    // 16 sampled textures, 4 samplers and 4 uniform buffers: all within the
    // default limits (sampled 16, samplers 16, uniform 12).
    let a = layout_count(2, VERTEX, external_type());
    let b = layout_count(2, VERTEX, external_type());
    let info = expect_ok(validate_pipeline_layout(
        &desc(vec![Some(a.clone()), Some(b.clone())], 0),
        &ctx(),
    ));
    // The vertex-stage combined counter includes the 4 uniform buffers the
    // external textures contribute.
    assert_eq!(
        info.buffers_and_acceleration_structures_in_vertex_stage,
        4
    );

    // The merged validator equals a manual merge of the two layouts.
    let mut expected = BindingTypeMaxCountValidator::default();
    expected.merge(&a.binding_count_validator);
    expected.merge(&b.binding_count_validator);
    assert_eq!(info.binding_count_validator, expected);

    // One more external texture pushes sampled textures to 20 > 16.
    let c = layout_count(1, VERTEX, external_type());
    expect_too_many_bindings(
        validate_pipeline_layout(
            &desc(vec![Some(a), Some(b), Some(c)], 0),
            &ctx(),
        ),
        BindingTypeMaxCountErrorKind::SampledTextures,
        BindingZone::Stage(VERTEX),
        16,
        20,
    );
}

#[test]
fn merged_external_texture_uniforms_feed_the_combined_check() {
    let mut limits = Limits::defaults();
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 3;
    let combined_ctx = ctx_limits(limits.clone());

    // 2 external textures per layout -> 2 uniform buffers each; merged = 4
    // uniform buffers > combined limit 3. Sampled (16) sits exactly at its
    // limit; samplers (4) and uniform (4) are under theirs.
    let a = layout_count(2, VERTEX, external_type());
    let b = layout_count(2, VERTEX, external_type());
    let d = desc(vec![Some(a), Some(b)], 0);
    expect_too_many_bindings(
        validate_pipeline_layout(&d, &combined_ctx),
        BindingTypeMaxCountErrorKind::BuffersAndAccelerationStructures,
        BindingZone::Stage(VERTEX),
        3,
        4,
    );

    // Strict compliance skips only that combined check.
    assert!(validate_pipeline_layout(&d, &ctx_strict(limits)).is_ok());
}

// ---------------------------------------------------------------------------
// Dynamic buffers
// ---------------------------------------------------------------------------

#[test]
fn merged_dynamic_uniform_buffers_across_layouts() {
    // 3 (vertex) + 3 (fragment) + 2 (compute) = 8 == default limit 8.
    // The dynamic total is visibility-independent; per-stage uniform maxima
    // are only 3.
    let a = layout_count(3, VERTEX, dynamic_uniform_type());
    let b = layout_count(3, FRAGMENT, dynamic_uniform_type());
    let c = layout_count(2, COMPUTE, dynamic_uniform_type());
    assert!(validate_pipeline_layout(
        &desc(vec![Some(a.clone()), Some(b.clone()), Some(c.clone())], 0),
        &ctx()
    )
    .is_ok());

    // One more dynamic uniform buffer -> 9 > 8.
    let d = layout_count(1, VERTEX, dynamic_uniform_type());
    expect_too_many_bindings(
        validate_pipeline_layout(
            &desc(
                vec![Some(a), Some(b), Some(c), Some(d)],
                0,
            ),
            &ctx(),
        ),
        BindingTypeMaxCountErrorKind::DynamicUniformBuffers,
        BindingZone::Pipeline,
        8,
        9,
    );
}

#[test]
fn merged_dynamic_storage_buffers_across_layouts() {
    // 2 (vertex) + 2 (fragment) = 4 == default limit 4.
    let a = layout_count(2, VERTEX, dynamic_storage_type());
    let b = layout_count(2, FRAGMENT, dynamic_storage_type());
    assert!(validate_pipeline_layout(
        &desc(vec![Some(a.clone()), Some(b.clone())], 0),
        &ctx()
    )
    .is_ok());

    // One more -> 5 > 4.
    let c = layout_count(1, COMPUTE, dynamic_storage_type());
    expect_too_many_bindings(
        validate_pipeline_layout(
            &desc(vec![Some(a), Some(b), Some(c)], 0),
            &ctx(),
        ),
        BindingTypeMaxCountErrorKind::DynamicStorageBuffers,
        BindingZone::Pipeline,
        4,
        5,
    );
}

#[test]
fn dynamic_totals_are_checked_before_per_stage_type_limits() {
    // Four layouts each with 4 dynamic uniform buffers visible to vertex:
    // every layout alone is valid (dynamic 4 <= 8, uniform 4 <= 12), but the
    // merged totals are 16 dynamic uniform buffers and 16 vertex uniforms.
    // DynamicUniformBuffers (check 1) must win over UniformBuffers (check 7).
    let layout = layout_count(4, VERTEX, dynamic_uniform_type());
    let layouts = vec![
        Some(layout.clone()),
        Some(layout.clone()),
        Some(layout.clone()),
        Some(layout),
    ];
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(layouts, 0), &ctx()),
        BindingTypeMaxCountErrorKind::DynamicUniformBuffers,
        BindingZone::Pipeline,
        8,
        16,
    );

    // Four layouts each with 4 dynamic storage buffers: every layout alone is
    // valid (dynamic 4 <= 4, storage 4 <= 8); merged = 16 for both counters.
    // DynamicStorageBuffers (check 2) must win over StorageBuffers (check 5).
    let layout = layout_count(4, VERTEX, dynamic_storage_type());
    let layouts = vec![
        Some(layout.clone()),
        Some(layout.clone()),
        Some(layout.clone()),
        Some(layout),
    ];
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(layouts, 0), &ctx()),
        BindingTypeMaxCountErrorKind::DynamicStorageBuffers,
        BindingZone::Pipeline,
        4,
        16,
    );
}

// ---------------------------------------------------------------------------
// Binding arrays
// ---------------------------------------------------------------------------

#[test]
fn binding_arrays_feed_only_the_binding_array_counters() {
    let mut limits = Limits::defaults();
    limits.max_binding_array_elements_per_shader_stage = 4;
    let array_ctx = ctx_limits(limits.clone());

    let a = layout_of(vec![with_count(entry(0, VERTEX, uniform_type()), 3)]);
    let c = layout_of(vec![with_count(entry(0, VERTEX, uniform_type()), 1)]);
    let b = layout_of(vec![with_count(entry(0, VERTEX, uniform_type()), 2)]);

    // 3 + 1 = 4 == limit passes.
    assert!(validate_pipeline_layout(
        &desc(vec![Some(a.clone()), Some(c.clone())], 0),
        &array_ctx
    )
    .is_ok());

    // 3 + 2 = 5 > 4.
    expect_too_many_bindings(
        validate_pipeline_layout(
            &desc(vec![Some(a), Some(b)], 0),
            &array_ctx,
        ),
        BindingTypeMaxCountErrorKind::BindingArrayElements,
        BindingZone::Stage(VERTEX),
        4,
        5,
    );

    // Array entries do not feed the ordinary uniform-buffer or combined
    // counters: zero those limits and the same arrays still pass.
    let mut zero_ordinary = limits;
    zero_ordinary.max_uniform_buffers_per_shader_stage = 0;
    zero_ordinary.max_buffers_and_acceleration_structures_per_shader_stage = 0;
    let info = expect_ok(validate_pipeline_layout(
        &desc(vec![Some(c)], 0),
        &ctx_limits(zero_ordinary),
    ));
    assert_eq!(
        info.buffers_and_acceleration_structures_in_vertex_stage,
        0
    );
}

#[test]
fn binding_array_limits_default_to_zero() {
    // With default limits any non-empty binding array exceeds
    // `max_binding_array_elements_per_shader_stage` (0); that check precedes
    // the sampler/acceleration-structure array-specific checks.
    let uniform_array = layout_of(vec![with_count(entry(0, VERTEX, uniform_type()), 1)]);
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(vec![Some(uniform_array)], 0), &ctx()),
        BindingTypeMaxCountErrorKind::BindingArrayElements,
        BindingZone::Stage(VERTEX),
        0,
        1,
    );

    let sampler_array = layout_of(vec![with_count(entry(0, VERTEX, sampler_type()), 1)]);
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(vec![Some(sampler_array)], 0), &ctx()),
        BindingTypeMaxCountErrorKind::BindingArrayElements,
        BindingZone::Stage(VERTEX),
        0,
        1,
    );

    let accel_array = layout_of(vec![with_count(entry(0, VERTEX, accel_type()), 1)]);
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(vec![Some(accel_array)], 0), &ctx()),
        BindingTypeMaxCountErrorKind::BindingArrayElements,
        BindingZone::Stage(VERTEX),
        0,
        1,
    );
}

#[test]
fn binding_array_sampler_elements_limit() {
    let mut limits = Limits::defaults();
    limits.max_binding_array_elements_per_shader_stage = 10;
    limits.max_binding_array_sampler_elements_per_shader_stage = 2;
    // Arrays must not feed the ordinary sampler counter.
    limits.max_samplers_per_shader_stage = 0;
    let array_ctx = ctx_limits(limits);

    let a = layout_of(vec![with_count(entry(0, VERTEX, sampler_type()), 2)]);
    let b = layout_of(vec![with_count(entry(0, VERTEX, sampler_type()), 1)]);

    // 2 elements == sampler-array limit; plain array total 2 <= 10.
    assert!(validate_pipeline_layout(&desc(vec![Some(a.clone())], 0), &array_ctx).is_ok());

    // 2 + 1 = 3 > 2 sampler-array elements, still within the 10-element
    // binding-array total.
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(vec![Some(a), Some(b)], 0), &array_ctx),
        BindingTypeMaxCountErrorKind::BindingArraySamplerElements,
        BindingZone::Stage(VERTEX),
        2,
        3,
    );
}

#[test]
fn binding_array_acceleration_structure_elements_limit() {
    let mut limits = Limits::defaults();
    limits.max_binding_array_elements_per_shader_stage = 10;
    limits.max_binding_array_acceleration_structure_elements_per_shader_stage = 2;
    // `max_acceleration_structures_per_shader_stage` stays at its default 0:
    // acceleration-structure arrays only feed the array counters.
    let array_ctx = ctx_limits(limits);

    let a = layout_of(vec![with_count(entry(0, VERTEX, accel_type()), 1)]);
    let b = layout_of(vec![with_count(entry(0, FRAGMENT, accel_type()), 2)]);
    let c = layout_of(vec![with_count(entry(0, VERTEX, accel_type()), 1)]);
    let d = layout_of(vec![with_count(entry(0, VERTEX, accel_type()), 1)]);

    // A + B: vertex 1, fragment 2 -> per-stage max 2 == limit.
    assert!(validate_pipeline_layout(
        &desc(vec![Some(a.clone()), Some(b.clone())], 0),
        &array_ctx
    )
    .is_ok());

    // Add C: vertex 2, fragment 2 -> both stages tie at the limit.
    assert!(validate_pipeline_layout(
        &desc(
            vec![Some(a.clone()), Some(b.clone()), Some(c.clone())],
            0
        ),
        &array_ctx
    )
    .is_ok());

    // Add D: vertex 3 > 2 -> error; total array elements 5 <= 10.
    expect_too_many_bindings(
        validate_pipeline_layout(
            &desc(vec![Some(a), Some(b), Some(c), Some(d)], 0),
            &array_ctx,
        ),
        BindingTypeMaxCountErrorKind::BindingArrayAccelerationStructureElements,
        BindingZone::Stage(VERTEX),
        2,
        3,
    );
}

#[test]
fn binding_array_elements_are_checked_before_element_specific_array_limits() {
    let mut limits = Limits::defaults();
    limits.max_binding_array_elements_per_shader_stage = 1;
    limits.max_binding_array_sampler_elements_per_shader_stage = 1;
    limits.max_binding_array_acceleration_structure_elements_per_shader_stage = 1;
    let array_ctx = ctx_limits(limits);

    // A sampler array of 2 exceeds the 1-element total AND the 1-element
    // sampler-array limit; `BindingArrayElements` is checked first.
    let sampler_array = layout_of(vec![with_count(entry(0, VERTEX, sampler_type()), 2)]);
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(vec![Some(sampler_array)], 0), &array_ctx),
        BindingTypeMaxCountErrorKind::BindingArrayElements,
        BindingZone::Stage(VERTEX),
        1,
        2,
    );

    // Same for an acceleration-structure array: the generic array-element
    // check (8) precedes the acceleration-structure array check (10).
    let accel_array = layout_of(vec![with_count(entry(0, VERTEX, accel_type()), 2)]);
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(vec![Some(accel_array)], 0), &array_ctx),
        BindingTypeMaxCountErrorKind::BindingArrayElements,
        BindingZone::Stage(VERTEX),
        1,
        2,
    );
}

#[test]
fn arrays_do_not_feed_ordinary_or_dynamic_counters() {
    // Every ordinary/dynamic counter is zero; only the array counters allow
    // an element count of 10. Any accidental leakage into the ordinary
    // counters would fail one of these limits.
    let mut limits = Limits::defaults();
    limits.max_uniform_buffers_per_shader_stage = 0;
    limits.max_storage_buffers_per_shader_stage = 0;
    limits.max_samplers_per_shader_stage = 0;
    limits.max_dynamic_uniform_buffers_per_pipeline_layout = 0;
    limits.max_dynamic_storage_buffers_per_pipeline_layout = 0;
    limits.max_acceleration_structures_per_shader_stage = 0;
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 0;
    limits.max_binding_array_elements_per_shader_stage = 10;
    limits.max_binding_array_sampler_elements_per_shader_stage = 10;
    limits.max_binding_array_acceleration_structure_elements_per_shader_stage = 10;
    let array_ctx = ctx_limits(limits);

    let mut layouts: Vec<BindGroupLayoutSummary> = Vec::new();
    layouts.push(layout_of(vec![with_count(
        entry(0, VERTEX, uniform_type()),
        10,
    )]));
    layouts.push(layout_of(vec![with_count(
        entry(0, VERTEX, storage_type()),
        10,
    )]));
    layouts.push(layout_of(vec![with_count(
        entry(0, VERTEX, sampler_type()),
        10,
    )]));
    layouts.push(layout_of(vec![with_count(
        entry(0, VERTEX, accel_type()),
        10,
    )]));
    layouts.push(layout_of(vec![with_count(
        entry(0, VERTEX, dynamic_uniform_type()),
        10,
    )]));
    layouts.push(layout_of(vec![with_count(
        entry(0, VERTEX, dynamic_storage_type()),
        10,
    )]));

    let mut i = 0;
    while i < layouts.len() {
        let d = desc(vec![Some(layouts[i].clone())], 0);
        let info = expect_ok(validate_pipeline_layout(&d, &array_ctx));
        assert_eq!(
            info.buffers_and_acceleration_structures_in_vertex_stage,
            0
        );
        i += 1;
    }
}

#[test]
fn some_zero_count_array_adds_zero_elements() {
    // `count: Some(0)` is representable only in the port (upstream uses
    // `NonZeroU32`). `add_binding` still takes the array branch, adds zero
    // elements and sets the bindless flag, so default zero array limits pass.
    let summary = layout_of(vec![with_count(entry(0, VERTEX, sampler_type()), 0)]);
    assert!(!summary.is_empty());
    let info = expect_ok(validate_pipeline_layout(
        &desc(vec![Some(summary)], 0),
        &ctx(),
    ));
    assert_eq!(info.non_empty_layout_indices, vec![0]);
    assert_eq!(
        info.binding_count_validator.validate(&Limits::defaults(), false),
        Ok(())
    );
}

#[test]
fn pipeline_layout_does_not_repeat_binding_array_conflict_checks() {
    // `validate_binding_arrays` belongs to bind-group-layout creation.
    // Upstream `create_pipeline_layout_impl` never calls it; it only merges
    // each layout's stored validator and calls `validate`. These hand-built
    // summaries pin that the pipeline validator adds no such check.
    let mut limits = Limits::defaults();
    limits.max_binding_array_elements_per_shader_stage = 10;
    limits.max_binding_array_sampler_elements_per_shader_stage = 10;
    limits.max_binding_array_acceleration_structure_elements_per_shader_stage = 10;
    let array_ctx = ctx_limits(limits);

    // A uniform buffer + a sampler array: a layout-level conflict
    // (`ContainsBothBindingArrayAndUniformBuffer`), but counts fit.
    let mut entries = Vec::new();
    entries.push(entry(0, VERTEX, uniform_type()));
    entries.push(with_count(entry(1, VERTEX, sampler_type()), 2));
    let uniform_and_array = layout_of(entries);
    assert_eq!(
        uniform_and_array
            .binding_count_validator
            .validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer)
    );
    // `merge` does not propagate `has_bindless_array`, so the merged
    // validator no longer even remembers the array. Upstream never calls
    // `validate_binding_arrays` at pipeline-layout time; this pins the literal
    // merge behaviour.
    let mut merged = BindingTypeMaxCountValidator::default();
    merged.merge(&uniform_and_array.binding_count_validator);
    assert_eq!(merged.validate_binding_arrays(), Ok(()));
    assert!(validate_pipeline_layout(
        &desc(vec![Some(uniform_and_array)], 0),
        &array_ctx
    )
    .is_ok());

    // A dynamic uniform buffer + a sampler array: the other layout-level
    // conflict (`ContainsBothBindingArrayAndDynamicOffsetArray`), but again
    // the merged counts are within limits.
    let mut entries = Vec::new();
    entries.push(entry(0, VERTEX, dynamic_uniform_type()));
    entries.push(with_count(entry(1, VERTEX, sampler_type()), 2));
    let dynamic_and_array = layout_of(entries);
    assert_eq!(
        dynamic_and_array
            .binding_count_validator
            .validate_binding_arrays(),
        Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndDynamicOffsetArray)
    );
    assert!(validate_pipeline_layout(
        &desc(vec![Some(dynamic_and_array)], 0),
        &array_ctx
    )
    .is_ok());
}

// ---------------------------------------------------------------------------
// Strict WebGPU compliance
// ---------------------------------------------------------------------------

#[test]
fn strict_compliance_skips_only_the_combined_limit() {
    let mut limits = Limits::defaults();
    limits.max_uniform_buffers_per_shader_stage = 100;
    limits.max_storage_buffers_per_shader_stage = 100;
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 2;

    // 2 uniform + 1 storage, all vertex-visible: combined = 3 > 2.
    let mut entries = Vec::new();
    add_entries(&mut entries, 0, 2, VERTEX, uniform_type());
    add_entries(&mut entries, 2, 1, VERTEX, storage_type());
    let layout = layout_of(entries);
    let d = desc(vec![Some(layout)], 0);

    expect_too_many_bindings(
        validate_pipeline_layout(&d, &ctx_limits(limits.clone())),
        BindingTypeMaxCountErrorKind::BuffersAndAccelerationStructures,
        BindingZone::Stage(VERTEX),
        2,
        3,
    );

    // Strict compliance skips the combined check; the other checks pass.
    let info = expect_ok(validate_pipeline_layout(&d, &ctx_strict(limits.clone())));
    assert_eq!(
        info.buffers_and_acceleration_structures_in_vertex_stage,
        3
    );

    // Exactly at the combined limit passes for both settings.
    let boundary = layout_count(2, VERTEX, uniform_type());
    let boundary_desc = desc(vec![Some(boundary)], 0);
    assert!(validate_pipeline_layout(&boundary_desc, &ctx_limits(limits.clone())).is_ok());
    assert!(validate_pipeline_layout(&boundary_desc, &ctx_strict(limits)).is_ok());
}

#[test]
fn strict_compliance_skips_the_combined_limit_across_layouts() {
    let mut limits = Limits::defaults();
    limits.max_uniform_buffers_per_shader_stage = 100;
    limits.max_storage_buffers_per_shader_stage = 100;
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 1;

    // 1 uniform (layout A) + 1 storage (layout B) = 2 > 1 after merging.
    let a = layout_count(1, VERTEX, uniform_type());
    let b = layout_count(1, VERTEX, storage_type());
    let d = desc(vec![Some(a), Some(b)], 0);

    expect_too_many_bindings(
        validate_pipeline_layout(&d, &ctx_limits(limits.clone())),
        BindingTypeMaxCountErrorKind::BuffersAndAccelerationStructures,
        BindingZone::Stage(VERTEX),
        1,
        2,
    );
    assert!(validate_pipeline_layout(&d, &ctx_strict(limits)).is_ok());
}

#[test]
fn strict_compliance_still_checks_every_other_count_kind() {
    // Uniform limit too low: the per-type check runs before the combined
    // check, so strict compliance does not hide it.
    let mut limits = Limits::defaults();
    limits.max_uniform_buffers_per_shader_stage = 2;
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 1;
    let layout = layout_count(3, VERTEX, uniform_type());
    let d = desc(vec![Some(layout)], 0);
    let expected = Err(CreatePipelineLayoutError::TooManyBindings(
        max_count_error(
            BindingTypeMaxCountErrorKind::UniformBuffers,
            BindingZone::Stage(VERTEX),
            2,
            3,
        ),
    ));
    assert_eq!(validate_pipeline_layout(&d, &ctx_limits(limits.clone())), expected);
    assert_eq!(validate_pipeline_layout(&d, &ctx_strict(limits)), expected);

    // Dynamic uniform totals are also still enforced under strict compliance.
    let mut limits = Limits::defaults();
    limits.max_dynamic_uniform_buffers_per_pipeline_layout = 1;
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 1;
    let layout = layout_count(2, VERTEX, dynamic_uniform_type());
    let d = desc(vec![Some(layout)], 0);
    let expected = Err(CreatePipelineLayoutError::TooManyBindings(
        max_count_error(
            BindingTypeMaxCountErrorKind::DynamicUniformBuffers,
            BindingZone::Pipeline,
            1,
            2,
        ),
    ));
    assert_eq!(validate_pipeline_layout(&d, &ctx_limits(limits.clone())), expected);
    assert_eq!(validate_pipeline_layout(&d, &ctx_strict(limits)), expected);

    // Sampled textures are also still enforced.
    let mut limits = Limits::defaults();
    limits.max_sampled_textures_per_shader_stage = 1;
    let layout = layout_count(2, VERTEX, texture_type());
    let d = desc(vec![Some(layout)], 0);
    expect_too_many_bindings(
        validate_pipeline_layout(&d, &ctx_strict(limits)),
        BindingTypeMaxCountErrorKind::SampledTextures,
        BindingZone::Stage(VERTEX),
        1,
        2,
    );
}

#[test]
fn combined_check_includes_acceleration_structures_and_runs_last() {
    let mut limits = Limits::defaults();
    limits.max_acceleration_structures_per_shader_stage = 4;
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 2;

    // 1 uniform + 1 acceleration structure = combined 2 == limit passes.
    let mut entries = Vec::new();
    entries.push(entry(0, VERTEX, uniform_type()));
    entries.push(entry(1, VERTEX, accel_type()));
    let a = layout_of(entries);
    assert!(validate_pipeline_layout(
        &desc(vec![Some(a.clone())], 0),
        &ctx_limits(limits.clone())
    )
    .is_ok());

    // A second acceleration structure -> combined 3 > 2; acceleration count
    // itself is 2 <= 4.
    let b = layout_of(vec![entry(0, VERTEX, accel_type())]);
    expect_too_many_bindings(
        validate_pipeline_layout(
            &desc(vec![Some(a), Some(b)], 0),
            &ctx_limits(limits.clone()),
        ),
        BindingTypeMaxCountErrorKind::BuffersAndAccelerationStructures,
        BindingZone::Stage(VERTEX),
        2,
        3,
    );

    // Acceleration-structure limit is checked before the combined limit:
    // 2 accel structures with a limit of 1 -> AccelerationStructures.
    let mut accel_limits = Limits::defaults();
    accel_limits.max_acceleration_structures_per_shader_stage = 1;
    accel_limits.max_buffers_and_acceleration_structures_per_shader_stage = 2;
    let two_accel = layout_count(2, VERTEX, accel_type());
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(vec![Some(two_accel)], 0), &ctx_limits(accel_limits)),
        BindingTypeMaxCountErrorKind::AccelerationStructures,
        BindingZone::Stage(VERTEX),
        1,
        2,
    );

    // Binding arrays do not feed the combined counter: with a combined limit
    // of 1, a 10-element uniform-buffer array in vertex passes.
    let mut array_limits = Limits::defaults();
    array_limits.max_binding_array_elements_per_shader_stage = 10;
    array_limits.max_buffers_and_acceleration_structures_per_shader_stage = 1;
    let array = layout_of(vec![with_count(entry(0, VERTEX, uniform_type()), 10)]);
    assert!(validate_pipeline_layout(
        &desc(vec![Some(array)], 0),
        &ctx_limits(array_limits)
    )
    .is_ok());
}

// ---------------------------------------------------------------------------
// Returned info
// ---------------------------------------------------------------------------

#[test]
fn info_reports_filtered_layouts_label_and_merged_validator() {
    let mut limits = Limits::defaults();
    limits.max_bind_groups = 8;
    let info_ctx = ctx_limits(limits);

    // Slot 0: None, slot 1: empty Some, slot 2: 2 vertex uniforms,
    // slot 3: empty Some, slot 4: 3 fragment sampled textures.
    let a = layout_count(2, VERTEX, uniform_type());
    let b = layout_count(3, FRAGMENT, texture_type());
    let empty = BindGroupLayoutSummary::empty();
    let d = PipelineLayoutDescriptor {
        label: Some("main-layout".to_string()),
        bind_group_layouts: vec![
            None,
            Some(empty),
            Some(a.clone()),
            Some(BindGroupLayoutSummary::from_entries(Vec::new())),
            Some(b.clone()),
        ],
        immediate_size: 0,
    };
    let info = expect_ok(validate_pipeline_layout(&d, &info_ctx));

    let mut expected_validator = BindingTypeMaxCountValidator::default();
    expected_validator.merge(&a.binding_count_validator);
    expected_validator.merge(&b.binding_count_validator);

    let expected = PipelineLayoutInfo {
        label: "main-layout".to_string(),
        bind_group_layouts: vec![None, None, Some(a), None, Some(b)],
        non_empty_layout_indices: vec![2, 4],
        immediate_size: 0,
        binding_count_validator: expected_validator,
        buffers_and_acceleration_structures_in_vertex_stage: 2,
    };
    assert_eq!(info, expected);

    // `None` label becomes "" in the info (upstream `label.to_string()`).
    let unlabeled = expect_ok(validate_pipeline_layout(&desc(Vec::new(), 0), &ctx()));
    assert_eq!(unlabeled.label, "");
}

#[test]
fn info_vertex_stage_buffers_and_acceleration_structures_count() {
    let mut limits = Limits::defaults();
    limits.max_acceleration_structures_per_shader_stage = 2;
    limits.max_buffers_and_acceleration_structures_per_shader_stage = 100;
    let info_ctx = ctx_limits(limits.clone());

    // Layout A: 2 vertex uniforms, 1 vertex storage buffer, 1 fragment uniform.
    let mut entries = Vec::new();
    add_entries(&mut entries, 0, 2, VERTEX, uniform_type());
    entries.push(entry(2, VERTEX, storage_type()));
    entries.push(entry(3, FRAGMENT, uniform_type()));
    let a = layout_of(entries);

    // Layout B: 1 vertex uniform, 1 vertex acceleration structure.
    let mut entries = Vec::new();
    entries.push(entry(0, VERTEX, uniform_type()));
    entries.push(entry(1, VERTEX, accel_type()));
    let b = layout_of(entries);

    // Layout C: 5 compute storage buffers (not vertex-visible).
    let c = layout_count(5, COMPUTE, storage_type());

    let info = expect_ok(validate_pipeline_layout(
        &desc(
            vec![Some(a.clone()), Some(b.clone()), Some(c.clone())],
            0,
        ),
        &info_ctx,
    ));

    // Vertex: uniform 2 + 1 = 3, storage 1, acceleration structures 1 -> 5.
    // Fragment: uniform 1. Compute: storage 5. None of those are added to
    // the vertex-stage count.
    assert_eq!(info.buffers_and_acceleration_structures_in_vertex_stage, 5);
    assert_eq!(
        info.binding_count_validator
            .buffers_and_acceleration_structures_in_vertex_stage(),
        5
    );

    let mut expected = BindingTypeMaxCountValidator::default();
    expected.merge(&a.binding_count_validator);
    expected.merge(&b.binding_count_validator);
    expected.merge(&c.binding_count_validator);
    assert_eq!(info.binding_count_validator, expected);

    // A fragment-only layout contributes zero to the vertex-stage count, even
    // though it has uniform buffers and acceleration structures.
    let mut entries = Vec::new();
    add_entries(&mut entries, 0, 3, FRAGMENT, uniform_type());
    entries.push(entry(3, FRAGMENT, accel_type()));
    let d = layout_of(entries);
    let info = expect_ok(validate_pipeline_layout(&desc(vec![Some(d)], 0), &info_ctx));
    assert_eq!(info.buffers_and_acceleration_structures_in_vertex_stage, 0);

    // Arrays do not contribute: a 10-element vertex uniform array still
    // yields a vertex-stage count of 0.
    let mut array_limits = limits;
    array_limits.max_binding_array_elements_per_shader_stage = 10;
    let array = layout_of(vec![with_count(entry(0, VERTEX, uniform_type()), 10)]);
    let info = expect_ok(validate_pipeline_layout(
        &desc(vec![Some(array)], 0),
        &ctx_limits(array_limits),
    ));
    assert_eq!(info.buffers_and_acceleration_structures_in_vertex_stage, 0);
}

#[test]
fn info_merges_only_some_layouts_and_keeps_empty_slots() {
    let a = layout_count(2, VERTEX, uniform_type());
    let empty = BindGroupLayoutSummary::empty();
    let info = expect_ok(validate_pipeline_layout(
        &desc(vec![Some(empty), Some(a.clone())], 0),
        &ctx(),
    ));

    assert_eq!(info.bind_group_layouts.len(), 2);
    assert_eq!(
        info.bind_group_layouts,
        vec![None, Some(a.clone())]
    );
    assert_eq!(info.non_empty_layout_indices, vec![1]);
    assert_eq!(info.binding_count_validator, a.binding_count_validator);
    assert_eq!(
        info.buffers_and_acceleration_structures_in_vertex_stage,
        2
    );
}

#[test]
fn info_reflects_the_descriptor_immediate_size() {
    let mut limits = Limits::defaults();
    limits.max_immediate_size = 8;
    let info = expect_ok(validate_pipeline_layout(
        &desc(Vec::new(), 8),
        &ctx_immediates(limits),
    ));
    assert_eq!(info.immediate_size, 8);
}

// ---------------------------------------------------------------------------
// BindGroupLayoutSummary construction
// ---------------------------------------------------------------------------

#[test]
fn from_entries_matches_manual_add_binding() {
    let mut entries = Vec::new();
    entries.push(entry(0, VERTEX, uniform_type()));
    entries.push(entry(1, FRAGMENT, dynamic_uniform_type()));
    entries.push(entry(2, COMPUTE, storage_type()));
    entries.push(entry(3, VERTEX_FRAGMENT, dynamic_storage_type()));
    entries.push(entry(4, VERTEX, sampler_type()));
    entries.push(entry(5, FRAGMENT, texture_type()));
    entries.push(entry(6, COMPUTE, storage_texture_type()));
    entries.push(entry(7, VERTEX, accel_type()));
    entries.push(entry(8, VERTEX, external_type()));
    entries.push(with_count(entry(9, VERTEX, uniform_type()), 3));
    entries.push(with_count(entry(10, FRAGMENT, sampler_type()), 2));
    entries.push(with_count(entry(11, COMPUTE, accel_type()), 4));

    let summary = layout_of(entries.clone());
    assert_eq!(summary.entries, entries);
    assert!(!summary.is_empty());
    assert_eq!(summary.binding_count_validator, validator_of(&entries));

    // `add_binding` accumulation is order-independent, so reversing the
    // entries yields the same validator.
    let mut reversed = Vec::new();
    let mut i = entries.len();
    while i > 0 {
        i -= 1;
        reversed.push(entries[i]);
    }
    let reversed_summary = layout_of(reversed);
    assert_eq!(
        reversed_summary.binding_count_validator,
        summary.binding_count_validator
    );

    // The empty summary has no entries and a default validator.
    let empty = BindGroupLayoutSummary::empty();
    assert!(empty.is_empty());
    assert_eq!(empty, BindGroupLayoutSummary::default());
    assert_eq!(
        empty.binding_count_validator,
        BindingTypeMaxCountValidator::default()
    );
}

#[test]
fn from_validator_uses_the_supplied_summary_as_is() {
    // A supplied validator that counts 20 sampled textures, while the
    // accompanying single entry is a uniform buffer. Recomputing from entries
    // would pass; trusting the summary must fail.
    let mut supplied = BindingTypeMaxCountValidator::default();
    let mut i = 0;
    while i < 20 {
        supplied.add_binding(&entry(i, VERTEX, texture_type()));
        i += 1;
    }
    let summary = BindGroupLayoutSummary::from_validator(
        vec![entry(0, VERTEX, uniform_type())],
        supplied.clone(),
    );
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(vec![Some(summary)], 0), &ctx()),
        BindingTypeMaxCountErrorKind::SampledTextures,
        BindingZone::Stage(VERTEX),
        16,
        20,
    );

    // Validation happens before the non-empty filter: an empty `entries` list
    // does not prevent the supplied validator from being merged and checked.
    let empty_entries = BindGroupLayoutSummary::from_validator(Vec::new(), supplied);
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(vec![Some(empty_entries)], 0), &ctx()),
        BindingTypeMaxCountErrorKind::SampledTextures,
        BindingZone::Stage(VERTEX),
        16,
        20,
    );

    // Conversely, entries that would count a uniform buffer are trusted to
    // carry the supplied default validator: the vertex-stage count stays 0.
    let default_summary = BindGroupLayoutSummary::from_validator(
        vec![entry(0, VERTEX, uniform_type())],
        BindingTypeMaxCountValidator::default(),
    );
    let info = expect_ok(validate_pipeline_layout(
        &desc(vec![Some(default_summary)], 0),
        &ctx(),
    ));
    assert_eq!(
        info.buffers_and_acceleration_structures_in_vertex_stage,
        0
    );
    assert_eq!(info.non_empty_layout_indices, vec![0]);
}

// ---------------------------------------------------------------------------
// Upstream quirks preserved by the shared validator
// ---------------------------------------------------------------------------

#[test]
fn ray_tracing_stage_counts_are_dropped_by_the_merge() {
    // 20 sampled textures visible only from CLOSEST_HIT: the layout's own
    // validator fails its per-layout check (count 20 > 16)...
    let ray_only = layout_count(20, CLOSEST_HIT, texture_type());
    assert_eq!(
        ray_only
            .binding_count_validator
            .validate(&Limits::defaults(), false),
        Err(max_count_error(
            BindingTypeMaxCountErrorKind::SampledTextures,
            BindingZone::Stage(CLOSEST_HIT),
            16,
            20,
        ))
    );

    // ...but `PerStageBindingTypeCounter::merge` only sums vertex, fragment
    // and compute, so merging into the pipeline validator drops the ray
    // buckets and the pipeline layout passes with an all-zero validator.
    let info = expect_ok(validate_pipeline_layout(
        &desc(vec![Some(ray_only)], 0),
        &ctx(),
    ));
    assert_eq!(
        info.binding_count_validator,
        BindingTypeMaxCountValidator::default()
    );
    assert_eq!(
        info.buffers_and_acceleration_structures_in_vertex_stage,
        0
    );

    // Same for a mixed layout: only the vertex bucket survives the merge.
    let mut entries = Vec::new();
    entries.push(entry(0, VERTEX, texture_type()));
    add_entries(&mut entries, 100, 20, CLOSEST_HIT, texture_type());
    let mixed = layout_of(entries);
    assert!(mixed
        .binding_count_validator
        .validate(&Limits::defaults(), false)
        .is_err());
    let info = expect_ok(validate_pipeline_layout(
        &desc(vec![Some(mixed)], 0),
        &ctx(),
    ));
    let expected = layout_count(1, VERTEX, texture_type());
    assert_eq!(
        info.binding_count_validator,
        expected.binding_count_validator
    );

    // Two layouts, each at the per-layout limit of 16 closest-hit sampled
    // textures, merge to zero. Per-layout validation is where ray counts are
    // enforced; the pipeline layout does not re-check them.
    let a = layout_count(16, CLOSEST_HIT, texture_type());
    let b = layout_count(16, CLOSEST_HIT, texture_type());
    assert!(a
        .binding_count_validator
        .validate(&Limits::defaults(), false)
        .is_ok());
    let info = expect_ok(validate_pipeline_layout(
        &desc(vec![Some(a), Some(b)], 0),
        &ctx(),
    ));
    assert_eq!(
        info.binding_count_validator,
        BindingTypeMaxCountValidator::default()
    );
}

#[test]
fn merged_validation_order_ignores_layout_order() {
    // Layouts 0 and 1: 9 sampled textures each (merged 18 > 16).
    // Layouts 2 and 3: 5 and 4 dynamic uniform buffers (merged 9 > 8).
    // Every layout is valid on its own (9 <= 16; 5,4 <= 8; uniforms <= 12).
    // `DynamicUniformBuffers` is checked before `SampledTextures`, so it wins
    // even though the sampled-texture layouts come first in descriptor order.
    let a = layout_count(9, VERTEX, texture_type());
    let b = layout_count(9, VERTEX, texture_type());
    let c = layout_count(5, VERTEX, dynamic_uniform_type());
    let d = layout_count(4, VERTEX, dynamic_uniform_type());
    expect_too_many_bindings(
        validate_pipeline_layout(
            &desc(vec![Some(a), Some(b), Some(c), Some(d)], 0),
            &ctx(),
        ),
        BindingTypeMaxCountErrorKind::DynamicUniformBuffers,
        BindingZone::Pipeline,
        8,
        9,
    );
}

#[test]
fn merged_order_sampled_textures_before_samplers() {
    // Each layout: 9 sampled textures (bindings 0..9) + 9 samplers
    // (bindings 100..109), both vertex-visible. Each layout is valid alone.
    let mut entries = Vec::new();
    add_entries(&mut entries, 0, 9, VERTEX, texture_type());
    add_entries(&mut entries, 100, 9, VERTEX, sampler_type());
    let a = layout_of(entries.clone());
    let b = layout_of(entries);
    // Merged: sampled 18 > 16 and samplers 18 > 16; SampledTextures (check 3)
    // precedes Samplers (check 4).
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(vec![Some(a), Some(b)], 0), &ctx()),
        BindingTypeMaxCountErrorKind::SampledTextures,
        BindingZone::Stage(VERTEX),
        16,
        18,
    );
}

#[test]
fn merged_order_samplers_before_storage_buffers() {
    // Each layout: 9 samplers (bindings 0..9) + 5 storage buffers
    // (bindings 100..105), vertex-visible. Each layout is valid alone.
    let mut entries = Vec::new();
    add_entries(&mut entries, 0, 9, VERTEX, sampler_type());
    add_entries(&mut entries, 100, 5, VERTEX, storage_type());
    let a = layout_of(entries.clone());
    let b = layout_of(entries);
    // Merged: samplers 18 > 16, storage buffers 10 > 8; Samplers wins.
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(vec![Some(a), Some(b)], 0), &ctx()),
        BindingTypeMaxCountErrorKind::Samplers,
        BindingZone::Stage(VERTEX),
        16,
        18,
    );
}

#[test]
fn merged_order_storage_buffers_before_storage_textures() {
    // Each layout: 5 storage buffers (bindings 0..5) + 3 storage textures
    // (bindings 100..103), vertex-visible. Each layout is valid alone.
    let mut entries = Vec::new();
    add_entries(&mut entries, 0, 5, VERTEX, storage_type());
    add_entries(&mut entries, 100, 3, VERTEX, storage_texture_type());
    let a = layout_of(entries.clone());
    let b = layout_of(entries);
    // Merged: storage buffers 10 > 8, storage textures 6 > 4;
    // StorageBuffers (check 5) precedes StorageTextures (check 6).
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(vec![Some(a), Some(b)], 0), &ctx()),
        BindingTypeMaxCountErrorKind::StorageBuffers,
        BindingZone::Stage(VERTEX),
        8,
        10,
    );
}

#[test]
fn merged_order_storage_textures_before_uniform_buffers() {
    // Each layout: 3 storage textures (bindings 0..3) + 7 uniform buffers
    // (bindings 100..107), vertex-visible. Each layout is valid alone.
    let mut entries = Vec::new();
    add_entries(&mut entries, 0, 3, VERTEX, storage_texture_type());
    add_entries(&mut entries, 100, 7, VERTEX, uniform_type());
    let a = layout_of(entries.clone());
    let b = layout_of(entries);
    // Merged: storage textures 6 > 4, uniform buffers 14 > 12;
    // StorageTextures (check 6) precedes UniformBuffers (check 7).
    expect_too_many_bindings(
        validate_pipeline_layout(&desc(vec![Some(a), Some(b)], 0), &ctx()),
        BindingTypeMaxCountErrorKind::StorageTextures,
        BindingZone::Stage(VERTEX),
        4,
        6,
    );
}
