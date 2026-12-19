//! Rule-by-rule, boundary and ordering tests for render-pipeline resource-count
//! limits.
//!
//! Expected values are hand-written from the pinned upstream snapshot (commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`):
//!
//! * `wgpu-core/src/device/resource.rs`,
//!   `Device::create_render_pipeline_or_error_inner` lines ~5274-5306:
//!   the `if let RenderPipelineVertexProcessor::Vertex(ref vertex)` block with
//!   the `bind_groups_plus_vertex_buffers` check and the
//!   `buffers_and_acceleration_structures_in_vertex_stage` check guarded by
//!   `!instance_flags.contains(InstanceFlags::STRICT_WEBGPU_COMPLIANCE)`;
//! * `wgpu-core/src/pipeline.rs`: `RenderError::TooManyBindGroupsPlusVertexBuffers`
//!   and `RenderError::TooManyBuffersAndAccelerationStructuresInVertexStage`
//!   (~1124-1126), `RenderPipelineVertexProcessor` (~890-895);
//! * `wgpu-core/src/pipeline_layout.rs` / `device/resource.rs`:
//!   `PipelineLayout::bind_group_layouts` (filtered, one slot per descriptor
//!   slot) and `PipelineLayout::buffers_and_acceleration_structures_in_vertex_stage`.
//!
//! The first test compares the two default limits against the `wgpu-types`
//! 31.0.1 dev-dependency; everything else uses this crate's types. The layout
//! arithmetic is tested both with hand-built `PipelineLayoutInfo` values (so
//! saturation and `u32::MAX` boundaries are reachable) and end-to-end with
//! layouts built by `validate_pipeline_layout` / `BindGroupLayoutSummary` so
//! that the filtered slot count and the vertex-stage buffer count are the real
//! values produced by the pipeline-layout module.
//!
//! Ordering tests deliberately violate both checks and assert that
//! `TooManyBindGroupsPlusVertexBuffers` wins, as upstream checks it first.
//! Strict WebGPU compliance is shown to skip only the second check.

use wgpu_rattle::bind_group::{
    BindGroupLayoutEntry, BindingType, BindingTypeMaxCountValidator, ShaderStages,
};
use wgpu_rattle::binding::BufferBindingType;
use wgpu_rattle::limits::Limits;
use wgpu_rattle::pipeline_layout::{
    validate_pipeline_layout, BindGroupLayoutSummary, PipelineLayoutDescriptor,
    PipelineLayoutInfo, PipelineLayoutValidationContext,
};
use wgpu_rattle::pipeline_limits::{
    validate_render_pipeline_resource_limits, validate_vertex_pipeline_resource_limits,
    PipelineLimitsContext, PipelineLimitsError, PipelineResourceCounts, PipelineVertexProcessor,
};

const VERTEX: ShaderStages = ShaderStages::VERTEX;
const FRAGMENT: ShaderStages = ShaderStages::FRAGMENT;

// ===========================================================================
// Helpers
// ===========================================================================

fn uniform_entry(binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Limits with the two checked limits set; every other limit is the default.
fn limits_with(
    max_bind_groups_plus_vertex_buffers: u32,
    max_buffers_and_acceleration_structures_per_shader_stage: u32,
) -> Limits {
    let mut limits = Limits::defaults();
    limits.max_bind_groups_plus_vertex_buffers = max_bind_groups_plus_vertex_buffers;
    limits.max_buffers_and_acceleration_structures_per_shader_stage =
        max_buffers_and_acceleration_structures_per_shader_stage;
    limits
}

/// Hand-built [`PipelineLayoutInfo`] with `slot_count` bind-group slots (all
/// `None`) and an explicit vertex-stage buffers-and-acceleration-structures
/// count. Used to reach synthetic `u32::MAX` boundaries directly; the
/// end-to-end tests build the same values through `validate_pipeline_layout`.
fn layout_info(slot_count: usize, vertex_stage_count: u32) -> PipelineLayoutInfo {
    PipelineLayoutInfo {
        label: String::new(),
        bind_group_layouts: vec![None; slot_count],
        non_empty_layout_indices: Vec::new(),
        immediate_size: 0,
        binding_count_validator: BindingTypeMaxCountValidator::default(),
        buffers_and_acceleration_structures_in_vertex_stage: vertex_stage_count,
    }
}

/// Validate a pipeline layout with `limits` (the layout-level count checks
/// must also pass) and return the resulting [`PipelineLayoutInfo`].
fn validated_layout(
    desc: &PipelineLayoutDescriptor,
    limits: Limits,
) -> PipelineLayoutInfo {
    let ctx = PipelineLayoutValidationContext::new(limits);
    validate_pipeline_layout(desc, &ctx).unwrap()
}

// ===========================================================================
// Defaults, context helpers and wgpu-types oracle
// ===========================================================================

#[test]
fn context_defaults_and_wgpu_types_oracle() {
    let ctx = PipelineLimitsContext::default();
    assert_eq!(ctx.limits, Limits::defaults());
    assert!(!ctx.strict_webgpu_compliance);

    let strict = PipelineLimitsContext::new(Limits::defaults()).with_strict_webgpu_compliance(true);
    assert!(strict.strict_webgpu_compliance);
    assert_eq!(strict.limits, Limits::defaults());

    // The defaults equal wgpu-types 31.0.1 and the documented WebGPU values.
    let oracle = wgpu_types::Limits::defaults();
    assert_eq!(
        Limits::defaults().max_bind_groups_plus_vertex_buffers,
        oracle.max_bind_groups_plus_vertex_buffers
    );
    assert_eq!(
        Limits::defaults().max_bind_groups_plus_vertex_buffers,
        24
    );
    assert_eq!(
        Limits::defaults().max_buffers_and_acceleration_structures_per_shader_stage,
        oracle.max_buffers_and_acceleration_structures_per_shader_stage
    );
    assert_eq!(
        Limits::defaults().max_buffers_and_acceleration_structures_per_shader_stage,
        28
    );
    assert_eq!(
        Limits::downlevel_defaults().max_buffers_and_acceleration_structures_per_shader_stage,
        wgpu_types::Limits::downlevel_defaults()
            .max_buffers_and_acceleration_structures_per_shader_stage
    );

    assert_eq!(PipelineResourceCounts::default(), PipelineResourceCounts {
        bind_groups_plus_vertex_buffers: 0,
        buffers_and_acceleration_structures_in_vertex_stage: 0,
    });
    assert_ne!(PipelineVertexProcessor::Mesh, PipelineVertexProcessor::Vertex { vertex_buffer_count: 0 });
    assert_eq!(
        PipelineVertexProcessor::Vertex { vertex_buffer_count: 4 },
        PipelineVertexProcessor::Vertex { vertex_buffer_count: 4 }
    );
}

// ===========================================================================
// Check 1: bind groups + vertex buffers
// ===========================================================================

#[test]
fn bind_groups_plus_vertex_buffers_boundary_and_payload() {
    // Default WebGPU limits (24 / 28): 4 bind-group slots + 20 vertex buffers
    // reaches but does not exceed the combined limit, and the vertex-stage
    // count (4 + 20 = 24) stays within 28.
    let defaults = PipelineLimitsContext::default();
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout_info(4, 4), 20, &defaults),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 24,
            buffers_and_acceleration_structures_in_vertex_stage: 24,
        })
    );
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout_info(4, 4), 21, &defaults),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: 25,
            limit: 24,
        })
    );

    // 4 bind-group slots + 20 vertex buffers = 24 == limit -> accepted.
    let ctx = PipelineLimitsContext::new(limits_with(24, 100));
    let layout = layout_info(4, 0);
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, 20, &ctx),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 24,
            buffers_and_acceleration_structures_in_vertex_stage: 20,
        })
    );

    // One more vertex buffer: 25 > 24 -> error with given 25, limit 24.
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, 21, &ctx),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: 25,
            limit: 24,
        })
    );

    // No bind-group slots: the vertex buffers alone fill the limit.
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout_info(0, 0), 24, &ctx),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 24,
            buffers_and_acceleration_structures_in_vertex_stage: 24,
        })
    );
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout_info(0, 0), 25, &ctx),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: 25,
            limit: 24,
        })
    );

    // A zero limit accepts only 0 bind groups + 0 vertex buffers.
    let zero = PipelineLimitsContext::new(limits_with(0, 100));
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout_info(0, 0), 0, &zero),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 0,
            buffers_and_acceleration_structures_in_vertex_stage: 0,
        })
    );
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout_info(0, 0), 1, &zero),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: 1,
            limit: 0,
        })
    );
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout_info(1, 0), 0, &zero),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: 1,
            limit: 0,
        })
    );
}

#[test]
fn bind_group_slots_count_none_and_empty_layouts() {
    // Upstream's `PipelineLayout::bind_group_layouts` keeps one slot per
    // descriptor slot: here 4 slots = None + empty Some + non-empty Some + None.
    // The empty/non-empty layouts are fragment-only, so the vertex-stage
    // buffers-and-acceleration-structures count is 0.
    let mut entries = Vec::new();
    entries.push(uniform_entry(0, FRAGMENT));
    let non_empty = BindGroupLayoutSummary::from_entries(entries);
    let desc = PipelineLayoutDescriptor::new(
        vec![
            None,
            Some(BindGroupLayoutSummary::empty()),
            Some(non_empty),
            None,
        ],
        0,
    );
    let limits = limits_with(24, 100);
    let layout = validated_layout(&desc, limits.clone());
    assert_eq!(layout.bind_group_layouts.len(), 4);
    assert_eq!(layout.non_empty_layout_indices, vec![2]);
    assert_eq!(layout.buffers_and_acceleration_structures_in_vertex_stage, 0);

    let ctx = PipelineLimitsContext::new(limits);
    // 4 slots + 20 vertex buffers == 24 passes; 21 fails at 25.
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, 20, &ctx),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 24,
            buffers_and_acceleration_structures_in_vertex_stage: 20,
        })
    );
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, 21, &ctx),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: 25,
            limit: 24,
        })
    );
}

// ===========================================================================
// Check 2: vertex-stage buffers and acceleration structures + vertex buffers
// ===========================================================================

#[test]
fn vertex_stage_buffers_boundary_exact_and_plus_one() {
    // 2 bind-group slots + 2 vertex buffers = 4 (check 1 passes), and
    // 3 vertex-stage buffers + 2 vertex buffers = 5 == limit -> accepted.
    let ctx = PipelineLimitsContext::new(limits_with(100, 5));
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout_info(2, 3), 2, &ctx),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 4,
            buffers_and_acceleration_structures_in_vertex_stage: 5,
        })
    );
    // One more vertex buffer: 3 + 3 = 6 > 5 -> error given 6, limit 5.
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout_info(2, 3), 3, &ctx),
        Err(
            PipelineLimitsError::TooManyBuffersAndAccelerationStructuresInVertexStage {
                given: 6,
                limit: 5,
            }
        )
    );

    // Zero limit: 0 layout buffers + 0 vertex buffers passes; a single layout
    // buffer fails even with no vertex buffers.
    let zero = PipelineLimitsContext::new(limits_with(100, 0));
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout_info(0, 0), 0, &zero),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 0,
            buffers_and_acceleration_structures_in_vertex_stage: 0,
        })
    );
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout_info(0, 1), 0, &zero),
        Err(
            PipelineLimitsError::TooManyBuffersAndAccelerationStructuresInVertexStage {
                given: 1,
                limit: 0,
            }
        )
    );
}

#[test]
fn vertex_stage_count_combines_uniform_and_storage_vertex_bindings() {
    // Layout A: two vertex-stage uniform buffers + one fragment uniform buffer.
    // Layout B: one vertex-stage storage buffer.
    // Merged vertex-stage buffers-and-acceleration-structures count is 3;
    // the two bind-group slots themselves count toward check 1.
    let mut a_entries = Vec::new();
    a_entries.push(uniform_entry(0, VERTEX));
    a_entries.push(uniform_entry(1, VERTEX));
    a_entries.push(uniform_entry(2, FRAGMENT));
    let mut b_entries = Vec::new();
    b_entries.push(storage_entry(0, VERTEX));
    let desc = PipelineLayoutDescriptor::new(
        vec![
            Some(BindGroupLayoutSummary::from_entries(a_entries)),
            Some(BindGroupLayoutSummary::from_entries(b_entries)),
        ],
        0,
    );

    let limits = limits_with(10, 5);
    // Layout validation itself sees the merged vertex-stage count (3 <= 5).
    let layout = validated_layout(&desc, limits.clone());
    assert_eq!(layout.bind_group_layouts.len(), 2);
    assert_eq!(layout.non_empty_layout_indices, vec![0, 1]);
    assert_eq!(layout.buffers_and_acceleration_structures_in_vertex_stage, 3);

    let ctx = PipelineLimitsContext::new(limits);
    // 2 slots + 2 vertex buffers = 4 <= 10; 3 vertex-stage + 2 = 5 == 5.
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, 2, &ctx),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 4,
            buffers_and_acceleration_structures_in_vertex_stage: 5,
        })
    );
    // 3 vertex buffers: 3 + 3 = 6 > 5; check 1's 2 + 3 = 5 <= 10 passes.
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, 3, &ctx),
        Err(
            PipelineLimitsError::TooManyBuffersAndAccelerationStructuresInVertexStage {
                given: 6,
                limit: 5,
            }
        )
    );
    // 9 vertex buffers: 2 + 9 = 11 > 10, reported by check 1 first.
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, 9, &ctx),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: 11,
            limit: 10,
        })
    );
}

// ===========================================================================
// Strict WebGPU compliance and ordering
// ===========================================================================

#[test]
fn strict_webgpu_compliance_skips_only_the_second_check() {
    // 2 slots + 3 vertex buffers = 5 <= 8; 3 layout buffers + 3 = 6 > 5.
    let limits = limits_with(8, 5);
    let layout = layout_info(2, 3);
    let non_strict = PipelineLimitsContext::new(limits.clone());
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, 3, &non_strict),
        Err(
            PipelineLimitsError::TooManyBuffersAndAccelerationStructuresInVertexStage {
                given: 6,
                limit: 5,
            }
        )
    );

    let strict = PipelineLimitsContext::new(limits).with_strict_webgpu_compliance(true);
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, 3, &strict),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 5,
            buffers_and_acceleration_structures_in_vertex_stage: 6,
        })
    );

    // The first check still runs under strict compliance: 4 slots + 5 vertex
    // buffers = 9 > 8 is rejected with the first error.
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout_info(4, 0), 5, &strict),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: 9,
            limit: 8,
        })
    );
    // Its boundary at 8 is unchanged.
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout_info(4, 0), 4, &strict),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 8,
            buffers_and_acceleration_structures_in_vertex_stage: 4,
        })
    );
}

#[test]
fn both_checks_fail_reports_bind_groups_plus_vertex_buffers_first() {
    // 4 slots + 30 vertex buffers = 34 > 24 (check 1), and 4 vertex-stage
    // buffers + 30 = 34 > 28 (check 2). Check 1 wins.
    let limits = limits_with(24, 28);
    let layout = layout_info(4, 4);
    let ctx = PipelineLimitsContext::new(limits.clone());
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, 30, &ctx),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: 34,
            limit: 24,
        })
    );
    // Strict compliance skips only check 2; check 1 still wins.
    let strict = PipelineLimitsContext::new(limits.clone()).with_strict_webgpu_compliance(true);
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, 30, &strict),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: 34,
            limit: 24,
        })
    );

    // Raising only check 1's limit exposes check 2's error.
    let raised = PipelineLimitsContext::new(limits_with(100, 28));
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, 30, &raised),
        Err(
            PipelineLimitsError::TooManyBuffersAndAccelerationStructuresInVertexStage {
                given: 34,
                limit: 28,
            }
        )
    );
    // Strict compliance then accepts that input.
    let raised_strict =
        PipelineLimitsContext::new(limits_with(100, 28)).with_strict_webgpu_compliance(true);
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, 30, &raised_strict),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 34,
            buffers_and_acceleration_structures_in_vertex_stage: 34,
        })
    );
}

// ===========================================================================
// Saturation and totalization
// ===========================================================================

#[test]
fn vertex_stage_add_saturates_instead_of_overflowing() {
    // u32::MAX - 1 layout buffers + 4 vertex buffers would overflow; upstream
    // `saturating_add` yields u32::MAX and compares it against the limit.
    let layout = layout_info(1, u32::MAX - 1);
    let ctx = PipelineLimitsContext::new(limits_with(10, 10));
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, 4, &ctx),
        Err(
            PipelineLimitsError::TooManyBuffersAndAccelerationStructuresInVertexStage {
                given: u32::MAX,
                limit: 10,
            }
        )
    );
    // With a u32::MAX limit the saturated value is not greater than the limit,
    // so the check passes and returns the saturated count.
    let max_ctx = PipelineLimitsContext::new(limits_with(10, u32::MAX));
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, 4, &max_ctx),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 5,
            buffers_and_acceleration_structures_in_vertex_stage: u32::MAX,
        })
    );
    // A u32::MAX layout count with a non-zero vertex count also saturates.
    let max_layout = layout_info(1, u32::MAX);
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&max_layout, 1, &max_ctx),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 2,
            buffers_and_acceleration_structures_in_vertex_stage: u32::MAX,
        })
    );
}

#[test]
fn bind_groups_plus_vertex_buffers_saturates_for_synthetic_counts() {
    // Upstream does `u32::try_from(4 + u32::MAX).unwrap()` here, which would
    // panic. The port saturates the reported `given` at u32::MAX.
    let layout = layout_info(4, 0);
    let max_ctx = PipelineLimitsContext::new(limits_with(u32::MAX, u32::MAX));
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, u32::MAX, &max_ctx),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: u32::MAX,
            buffers_and_acceleration_structures_in_vertex_stage: u32::MAX,
        })
    );
    // One below the maximum limit makes the saturated `given` exceed it.
    let low_ctx = PipelineLimitsContext::new(limits_with(u32::MAX - 1, u32::MAX));
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, u32::MAX, &low_ctx),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: u32::MAX,
            limit: u32::MAX - 1,
        })
    );
    // With no vertex buffers the slot count itself is exact.
    assert_eq!(
        validate_vertex_pipeline_resource_limits(&layout, 0, &max_ctx),
        Ok(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 4,
            buffers_and_acceleration_structures_in_vertex_stage: 0,
        })
    );
}

// ===========================================================================
// Vertex processor dispatch: mesh pipelines skip both checks
// ===========================================================================

#[test]
fn mesh_pipeline_skips_both_checks_and_vertex_pipeline_runs_them() {
    // Even with zero limits and over-limit counts, the Mesh branch returns
    // Ok(None): upstream evaluates neither check inside its Vertex-only `if`.
    let zero_ctx = PipelineLimitsContext::new(limits_with(0, 0));
    let layout = layout_info(4, 100);
    assert_eq!(
        validate_render_pipeline_resource_limits(
            &layout,
            PipelineVertexProcessor::Mesh,
            &zero_ctx,
        ),
        Ok(None)
    );

    // The same input through the Vertex branch fails check 1 first.
    assert_eq!(
        validate_render_pipeline_resource_limits(
            &layout,
            PipelineVertexProcessor::Vertex {
                vertex_buffer_count: 1,
            },
            &zero_ctx,
        ),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: 5,
            limit: 0,
        })
    );

    // A passing Vertex branch returns the two computed counts wrapped in Some.
    let ctx = PipelineLimitsContext::new(limits_with(8, 8));
    let layout = layout_info(2, 3);
    assert_eq!(
        validate_render_pipeline_resource_limits(
            &layout,
            PipelineVertexProcessor::Vertex {
                vertex_buffer_count: 2,
            },
            &ctx,
        ),
        Ok(Some(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 4,
            buffers_and_acceleration_structures_in_vertex_stage: 5,
        }))
    );
    // 2 slots + 4 vertex buffers = 6 <= 8 and 3 layout buffers + 4 = 7 <= 8.
    assert_eq!(
        validate_render_pipeline_resource_limits(
            &layout,
            PipelineVertexProcessor::Vertex {
                vertex_buffer_count: 4,
            },
            &ctx,
        ),
        Ok(Some(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 6,
            buffers_and_acceleration_structures_in_vertex_stage: 7,
        }))
    );
    // 2 + 5 = 7 <= 8 and 3 + 5 = 8 == 8, so equality still passes.
    assert_eq!(
        validate_render_pipeline_resource_limits(
            &layout,
            PipelineVertexProcessor::Vertex {
                vertex_buffer_count: 5,
            },
            &ctx,
        ),
        Ok(Some(PipelineResourceCounts {
            bind_groups_plus_vertex_buffers: 7,
            buffers_and_acceleration_structures_in_vertex_stage: 8,
        }))
    );
    // 2 + 6 = 8 <= 8 but 3 + 6 = 9 > 8: the Vertex branch reports the second
    // error when only check 2 fails.
    assert_eq!(
        validate_render_pipeline_resource_limits(
            &layout,
            PipelineVertexProcessor::Vertex {
                vertex_buffer_count: 6,
            },
            &ctx,
        ),
        Err(
            PipelineLimitsError::TooManyBuffersAndAccelerationStructuresInVertexStage {
                given: 9,
                limit: 8,
            }
        )
    );
}

#[test]
fn mesh_pipeline_never_reads_either_limit_but_vertex_does() {
    // Default limits: 2 slots + 20 vertex buffers = 22 <= 24 and
    // 3 layout buffers + 20 = 23 <= 28 would pass anyway, so use limits that
    // are deliberately impossible for the Vertex branch.
    let ctx = PipelineLimitsContext::new(limits_with(0, 0));
    let layout = layout_info(2, 3);

    // Mesh: no error, no count result.
    assert_eq!(
        validate_render_pipeline_resource_limits(
            &layout,
            PipelineVertexProcessor::Mesh,
            &ctx,
        ),
        Ok(None)
    );
    // Vertex: check 1 fails immediately, proving the limits were read.
    assert_eq!(
        validate_render_pipeline_resource_limits(
            &layout,
            PipelineVertexProcessor::Vertex {
                vertex_buffer_count: 0,
            },
            &ctx,
        ),
        Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: 2,
            limit: 0,
        })
    );
}
