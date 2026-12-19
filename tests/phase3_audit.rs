//! Independent auditor probes for the phase-3 batch:
//! `pipeline_layout.rs` (pipeline-layout descriptor validation), `query.rs`
//! (query sets, query use, pass timestamps, query resolve), `command.rs`
//! (buffer binding / draw / dispatch state) and `attachment_overlap.rs`
//! (render-pass subresource overlap, which closes the phase-2 F2 gap).
//!
//! These are *not* a second full implementation. Each probe picks a point in
//! the upstream check order where two rules conflict and asserts which error
//! wins; success probes check the produced layout/query/command state. The
//! expected winner and payload were read from the pinned upstream sources
//! (`wgpu-core/src/device/resource.rs` create_pipeline_layout_impl,
//! `wgpu-core/src/command/{query,render,compute}.rs`, `command/mod.rs`,
//! `wgpu-types/src/lib.rs`), not from the port's documentation.
//!
//! The overlap test additionally runs a small independent naive-set model over
//! deterministic pseudo-random identity lists and compares it to
//! `validate_attachment_overlaps` result-for-result.

use wgpu_rattle::attachment_overlap::{
    validate_attachment_overlaps, validate_color_attachment_overlaps,
    validate_render_pass_attachment_overlaps, AttachmentIdentity, AttachmentIdentityError,
    AttachmentOverlapEntry, SubresourceOverlapError,
};
use wgpu_rattle::bind_group::{
    BindGroupLayoutEntry, BindingType, BindingTypeMaxCountError, BindingTypeMaxCountErrorKind,
    BindingZone, ShaderStages, TextureSampleType,
};
use wgpu_rattle::binding::BufferBindingType;
use wgpu_rattle::command::{
    resolve_vertex_or_index_binding_range, validate_dispatch_workgroups,
    validate_dispatch_workgroups_indirect, validate_draw, validate_draw_indexed,
    validate_draw_indexed_indirect, validate_indirect_draw,
    validate_indirect_draw_count, validate_multi_draw_indexed_indirect,
    validate_multi_draw_indexed_indirect_count, validate_multi_draw_indirect,
    validate_multi_draw_indirect_count, validate_set_index_buffer, validate_set_vertex_buffer,
    BufferMetadata, BufferRange, CommandCapability, CommandStateCapabilities, CommandStateContext,
    CommandStateError, DrawCommandFamily, IndexFormat, IndexState, VertexLimits, VertexStep,
    VertexStepMode,
};
use wgpu_rattle::copy_command::BufferInfo;
use wgpu_rattle::extent::TextureViewDimension;
use wgpu_rattle::flags::{BufferUsages, DownlevelFlags};
use wgpu_rattle::limits::Limits;
use wgpu_rattle::pass::AttachmentErrorLocation;
use wgpu_rattle::pipeline_layout::{
    validate_pipeline_layout, BindGroupLayoutSummary, CreatePipelineLayoutError,
    PipelineLayoutDescriptor, PipelineLayoutFeature, PipelineLayoutValidationContext,
    IMMEDIATE_DATA_ALIGNMENT,
};
use wgpu_rattle::query::{
    validate_encoder_timestamp_write, validate_pass_timestamp_writes, validate_query_resolve,
    validate_query_set_descriptor, validate_query_use, CreateQuerySetError, PassTimestampWrites,
    PassTimestampWritesError, PipelineStatisticsTypes, QueryFeature, QueryFeatureToggles,
    QuerySetDescriptor, QuerySetInfo, QueryType, QueryUseError, QueryUseTracker, ResolveError,
    SimplifiedQueryType, TimestampWriteError, TimestampWritesError,
};

// ===========================================================================
// Helpers
// ===========================================================================

fn limits_with(f: impl FnOnce(&mut Limits)) -> Limits {
    let mut limits = Limits::defaults();
    f(&mut limits);
    limits
}

// ---------------------------------------------------------------------------
// pipeline_layout helpers
// ---------------------------------------------------------------------------

fn pl_entry(binding: u32, visibility: ShaderStages, ty: BindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    }
}

fn uniform_buffer_type() -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn storage_buffer_type() -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Storage { read_only: false },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn accel_type() -> BindingType {
    BindingType::AccelerationStructure {
        vertex_return: false,
    }
}

fn sampled_texture_type() -> BindingType {
    BindingType::Texture {
        sample_type: TextureSampleType::Float { filterable: true },
        view_dimension: TextureViewDimension::D2,
        multisampled: false,
    }
}

fn pl_layout(entries: Vec<BindGroupLayoutEntry>) -> BindGroupLayoutSummary {
    BindGroupLayoutSummary::from_entries(entries)
}

fn pl_desc(
    layouts: Vec<Option<BindGroupLayoutSummary>>,
    immediate_size: u32,
) -> PipelineLayoutDescriptor {
    PipelineLayoutDescriptor::new(layouts, immediate_size)
}

// ---------------------------------------------------------------------------
// query helpers
// ---------------------------------------------------------------------------

fn qdesc(ty: QueryType, count: u32) -> QuerySetDescriptor {
    QuerySetDescriptor { ty, count }
}

fn resolve_dest(size: u64) -> BufferInfo {
    BufferInfo::new(size, BufferUsages::QUERY_RESOLVE)
}

fn toggles(ts: bool, ps: bool, enc: bool, pass: bool) -> QueryFeatureToggles {
    QueryFeatureToggles {
        timestamp_query: ts,
        pipeline_statistics_query: ps,
        timestamp_query_inside_encoders: enc,
        timestamp_query_inside_passes: pass,
    }
}

fn tw(
    info: QuerySetInfo,
    begin: Option<u32>,
    end: Option<u32>,
) -> PassTimestampWrites {
    PassTimestampWrites {
        query_set: info,
        beginning_of_pass_write_index: begin,
        end_of_pass_write_index: end,
    }
}

// ---------------------------------------------------------------------------
// command helpers
// ---------------------------------------------------------------------------

fn ctx() -> CommandStateContext {
    CommandStateContext::default()
}

fn ctx_indirect() -> CommandStateContext {
    let mut c = CommandStateContext::default();
    c.downlevel = DownlevelFlags::INDIRECT_EXECUTION;
    c
}

fn ctx_full() -> CommandStateContext {
    let mut c = ctx_indirect();
    c.capabilities = CommandStateCapabilities::all();
    c
}

fn buf(size: u64, usage: BufferUsages) -> BufferMetadata {
    BufferMetadata::new(size, usage)
}

fn vstep(mode: VertexStepMode, stride: u64, last_stride: u64) -> VertexStep {
    VertexStep {
        stride,
        last_stride,
        mode,
    }
}

// ===========================================================================
// 1. pipeline_layout.rs
// ===========================================================================

#[test]
fn pipeline_layout_order_and_arrangement_probes() {
    // 1. TooManyGroups (all slots, including None) is the first check.
    let limits = limits_with(|l| l.max_bind_groups = 2);
    let none = || -> Option<BindGroupLayoutSummary> { None };
    let d = pl_desc(vec![none(), none(), none()], 8);
    assert_eq!(
        validate_pipeline_layout(&d, &PipelineLayoutValidationContext::new(limits.clone())),
        Err(CreatePipelineLayoutError::TooManyGroups {
            actual: 3,
            max: 2
        })
    );

    // 2. Missing IMMEDIATES precedes the range and alignment checks.
    let limits = limits_with(|l| l.max_immediate_size = 4);
    let d = pl_desc(vec![], 8);
    assert_eq!(
        validate_pipeline_layout(&d, &PipelineLayoutValidationContext::new(limits.clone())),
        Err(CreatePipelineLayoutError::MissingFeatures(
            PipelineLayoutFeature::Immediates
        ))
    );

    // 3. Range precedes alignment (8 is > 4 and also 4-aligned; use 6 in the
    // next case to show the range still wins).
    let d = pl_desc(vec![], 6);
    assert_eq!(
        validate_pipeline_layout(&d, &PipelineLayoutValidationContext::new(limits.clone())),
        Err(CreatePipelineLayoutError::MissingFeatures(
            PipelineLayoutFeature::Immediates
        ))
    );
    assert_eq!(
        validate_pipeline_layout(
            &d,
            &PipelineLayoutValidationContext::new(limits.clone()).with_immediates(true)
        ),
        Err(CreatePipelineLayoutError::ImmediateRangeTooLarge {
            size: 6,
            max: 4
        })
    );

    // 4. Alignment is last among the immediate checks; 0 needs neither
    // feature nor range and is always aligned.
    let wide = limits_with(|l| l.max_immediate_size = 10);
    let d = pl_desc(vec![], 6);
    assert_eq!(
        validate_pipeline_layout(
            &d,
            &PipelineLayoutValidationContext::new(wide.clone()).with_immediates(true)
        ),
        Err(CreatePipelineLayoutError::MisalignedImmediateSize { size: 6 })
    );
    assert_eq!(IMMEDIATE_DATA_ALIGNMENT, 4);
    let d = pl_desc(vec![], 8);
    let info = validate_pipeline_layout(
        &d,
        &PipelineLayoutValidationContext::new(wide.clone()).with_immediates(true),
    )
    .expect("8 is aligned and within 10");
    assert_eq!(info.immediate_size, 8);
    assert_eq!(info.label, "");
    let info0 = validate_pipeline_layout(
        &pl_desc(vec![], 0),
        &PipelineLayoutValidationContext::new(limits_with(|l| l.max_immediate_size = 0)),
    )
    .expect("immediate_size 0 needs no feature");
    assert_eq!(info0.immediate_size, 0);

    // 5. Layouts are merged before validation: two layouts with one sampled
    // texture each (same stage) exceed a per-stage limit of 1 only after merge.
    let limits = limits_with(|l| l.max_sampled_textures_per_shader_stage = 1);
    let one_tex = |ty: BindingType| -> Option<BindGroupLayoutSummary> {
        Some(pl_layout(vec![pl_entry(
            0,
            ShaderStages::VERTEX,
            ty,
        )]))
    };
    let d = pl_desc(
        vec![
            one_tex(sampled_texture_type()),
            one_tex(sampled_texture_type()),
        ],
        0,
    );
    assert_eq!(
        validate_pipeline_layout(&d, &PipelineLayoutValidationContext::new(limits.clone())),
        Err(CreatePipelineLayoutError::TooManyBindings(
            BindingTypeMaxCountError {
                kind: BindingTypeMaxCountErrorKind::SampledTextures,
                zone: BindingZone::Stage(ShaderStages::VERTEX),
                limit: 1,
                count: 2,
            }
        ))
    );
    // One layout with one sampled texture in vertex and one in fragment is
    // fine: the per-stage maximum is 1.
    let split = pl_layout(vec![
        pl_entry(0, ShaderStages::VERTEX, sampled_texture_type()),
        pl_entry(1, ShaderStages::FRAGMENT, sampled_texture_type()),
    ]);
    let d = pl_desc(vec![Some(split)], 0);
    assert!(validate_pipeline_layout(&d, &PipelineLayoutValidationContext::new(limits.clone())).is_ok());

    // 6. Upstream quirk preserved: `merge` only sums vertex/fragment/compute
    // buckets, so a layout's ray-tracing counts are dropped in the pipeline
    // validator (per-layout validation is where they are enforced).
    let limits = limits_with(|l| l.max_sampled_textures_per_shader_stage = 0);
    let ray = pl_layout(vec![pl_entry(
        0,
        ShaderStages::CLOSEST_HIT,
        sampled_texture_type(),
    )]);
    let d = pl_desc(vec![Some(ray)], 0);
    assert!(
        validate_pipeline_layout(&d, &PipelineLayoutValidationContext::new(limits.clone())).is_ok(),
        "merge drops ray-tracing buckets (upstream quirk)"
    );

    // 7. Binding arrays feed only the binding-array counters, not the element
    // type's per-stage counter.
    let mut arr = pl_layout(vec![BindGroupLayoutEntry {
        binding: 0,
        visibility: ShaderStages::VERTEX,
        ty: sampled_texture_type(),
        count: Some(4),
    }]);
    let limits = limits_with(|l| {
        l.max_sampled_textures_per_shader_stage = 0;
        l.max_binding_array_elements_per_shader_stage = 4;
    });
    assert!(validate_pipeline_layout(
        &pl_desc(vec![Some(arr.clone())], 0),
        &PipelineLayoutValidationContext::new(limits.clone())
    )
    .is_ok());
    let limits = limits_with(|l| {
        l.max_sampled_textures_per_shader_stage = 0;
        l.max_binding_array_elements_per_shader_stage = 3;
    });
    assert_eq!(
        validate_pipeline_layout(
            &pl_desc(vec![Some(arr.clone())], 0),
            &PipelineLayoutValidationContext::new(limits.clone())
        ),
        Err(CreatePipelineLayoutError::TooManyBindings(
            BindingTypeMaxCountError {
                kind: BindingTypeMaxCountErrorKind::BindingArrayElements,
                zone: BindingZone::Stage(ShaderStages::VERTEX),
                limit: 3,
                count: 4,
            }
        ))
    );
    arr.entries.clear();

    // 8. Success arrangement: None and empty layouts become None in place;
    // non-empty ones are kept at their slot; the vertex-stage buffer/AS count
    // comes from the merged validator.
    let a = pl_layout(vec![
        pl_entry(0, ShaderStages::VERTEX, uniform_buffer_type()),
        pl_entry(1, ShaderStages::VERTEX, storage_buffer_type()),
        pl_entry(2, ShaderStages::VERTEX, accel_type()),
    ]);
    let b = pl_layout(vec![pl_entry(0, ShaderStages::VERTEX, uniform_buffer_type())]);
    let mut d = pl_desc(vec![Some(a), None, Some(pl_layout(vec![])), Some(b)], 0);
    d.label = Some("layout".to_owned());
    let arrangement_limits = limits_with(|l| l.max_acceleration_structures_per_shader_stage = 1);
    let info = validate_pipeline_layout(
        &d,
        &PipelineLayoutValidationContext::new(arrangement_limits),
    )
    .expect("valid arrangement");
    assert_eq!(info.label, "layout");
    assert_eq!(info.non_empty_layout_indices, vec![0, 3]);
    assert_eq!(info.bind_group_layouts.len(), 4);
    assert!(info.bind_group_layouts[0].is_some());
    assert!(info.bind_group_layouts[1].is_none());
    assert!(info.bind_group_layouts[2].is_none(), "empty layout is filtered out");
    assert!(info.bind_group_layouts[3].is_some());
    // Vertex: A has 1 uniform + 1 storage + 1 accel = 3; B has 1 uniform.
    assert_eq!(info.buffers_and_acceleration_structures_in_vertex_stage, 4);
}

// ===========================================================================
// 2. query.rs — query set, query use, timestamp writes
// ===========================================================================

#[test]
fn query_set_use_and_timestamp_probes() {
    let ts = QueryType::Timestamp;
    let occ = QueryType::Occlusion;
    let ps = QueryType::PipelineStatistics(
        PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS
            .union(PipelineStatisticsTypes::CLIPPER_INVOCATIONS),
    );

    // Query set creation: feature gate precedes the count checks.
    assert_eq!(
        validate_query_set_descriptor(&qdesc(ts, 0), QueryFeatureToggles::NONE),
        Err(CreateQuerySetError::MissingFeatures(QueryFeature::TimestampQuery))
    );
    assert_eq!(
        validate_query_set_descriptor(&qdesc(ps, 0), QueryFeatureToggles::NONE),
        Err(CreateQuerySetError::MissingFeatures(
            QueryFeature::PipelineStatisticsQuery
        ))
    );
    // Occlusion needs no feature: ZeroCount then TooManyQueries.
    assert_eq!(
        validate_query_set_descriptor(&qdesc(occ, 0), QueryFeatureToggles::NONE),
        Err(CreateQuerySetError::ZeroCount)
    );
    assert_eq!(
        validate_query_set_descriptor(&qdesc(occ, 4097), QueryFeatureToggles::NONE),
        Err(CreateQuerySetError::TooManyQueries {
            count: 4097,
            maximum: 4096
        })
    );
    let ok = validate_query_set_descriptor(&qdesc(occ, 4096), QueryFeatureToggles::NONE)
        .expect("4096 is the inclusive maximum");
    assert_eq!(ok.count, 4096);
    assert_eq!(ok.stride, 8);
    assert_eq!(ok.elements_per_query, 1);
    let ok_ts = validate_query_set_descriptor(
        &qdesc(ts, 2),
        QueryFeatureToggles::ALL,
    )
    .expect("timestamp set with the feature");
    assert_eq!(ok_ts.stride, 8);
    let ok_ps = validate_query_set_descriptor(&qdesc(ps, 3), QueryFeatureToggles::ALL)
        .expect("pipeline statistics set");
    assert_eq!(ok_ps.elements_per_query, 2);
    assert_eq!(ok_ps.stride, 16);
    // Unknown pipeline-statistics bits are accepted and counted, as upstream
    // counts `ps.bits()` (the descriptor validator does not reject them).
    let unknown = QueryType::PipelineStatistics(PipelineStatisticsTypes(0xFF));
    let info_unknown = validate_query_set_descriptor(
        &qdesc(unknown, 1),
        toggles(false, true, false, false),
    )
    .expect("unknown bits are accepted by create_query_set_inner");
    assert_eq!(info_unknown.elements_per_query, 8);
    assert_eq!(info_unknown.stride, 64);

    // Query use: bounds first, then tracker mark (kept on later type failure),
    // then the type comparison.
    let info = QuerySetInfo::new(ts, 3);
    let mut tracker = QueryUseTracker::new(3);
    assert_eq!(
        validate_query_use(&info, SimplifiedQueryType::Timestamp, 3, Some(&mut tracker)),
        Err(QueryUseError::OutOfBounds {
            query_index: 3,
            query_set_size: 3
        })
    );
    assert!(!tracker.is_used(3), "out-of-bounds use must not mark anything");
    // Wrong command type: marks the slot, then reports IncompatibleType.
    assert_eq!(
        validate_query_use(&info, SimplifiedQueryType::Occlusion, 0, Some(&mut tracker)),
        Err(QueryUseError::IncompatibleType {
            set_type: SimplifiedQueryType::Timestamp,
            query_type: SimplifiedQueryType::Occlusion,
        })
    );
    assert!(tracker.is_used(0), "the mark is kept after the type error");
    assert_eq!(
        validate_query_use(&info, SimplifiedQueryType::Timestamp, 0, Some(&mut tracker)),
        Err(QueryUseError::UsedTwiceInsideRenderpass { query_index: 0 })
    );
    assert!(validate_query_use(&info, SimplifiedQueryType::Timestamp, 1, Some(&mut tracker)).is_ok());
    // No tracker: repeated use is allowed.
    assert!(validate_query_use(&info, SimplifiedQueryType::Timestamp, 0, None).is_ok());
    assert!(validate_query_use(&info, SimplifiedQueryType::Timestamp, 0, None).is_ok());
    tracker.reset();
    assert!(!tracker.is_used(1));
    assert!(tracker.is_used(0) == false);

    // Pass timestamp writes: feature gate, then beginning index, then end
    // index, then equal indices, then missing indices.
    let info4 = QuerySetInfo::new(ts, 4);
    let with_ts = toggles(true, false, false, false);
    assert_eq!(
        validate_pass_timestamp_writes(&tw(info4, Some(0), Some(1)), QueryFeatureToggles::NONE),
        Err(PassTimestampWritesError::MissingFeatures(
            QueryFeature::TimestampQuery
        ))
    );
    // TIMESTAMP_QUERY_INSIDE_PASSES is not the gate here.
    assert_eq!(
        validate_pass_timestamp_writes(
            &tw(info4, Some(0), Some(1)),
            toggles(false, false, false, true)
        ),
        Err(PassTimestampWritesError::MissingFeatures(
            QueryFeature::TimestampQuery
        ))
    );
    // Beginning is checked before end: beginning out of bounds wins.
    assert_eq!(
        validate_pass_timestamp_writes(&tw(info4, Some(4), Some(9)), with_ts),
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::OutOfBounds {
                query_index: 4,
                query_set_size: 4
            }
        ))
    );
    // End out of bounds after a valid beginning.
    assert_eq!(
        validate_pass_timestamp_writes(&tw(info4, Some(0), Some(9)), with_ts),
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::OutOfBounds {
                query_index: 9,
                query_set_size: 4
            }
        ))
    );
    // Type mismatch surfaces from the index checks before the equal/None rules.
    let occ4 = QuerySetInfo::new(occ, 4);
    assert_eq!(
        validate_pass_timestamp_writes(&tw(occ4, Some(0), Some(0)), with_ts),
        Err(PassTimestampWritesError::QueryUse(
            QueryUseError::IncompatibleType {
                set_type: SimplifiedQueryType::Occlusion,
                query_type: SimplifiedQueryType::Timestamp,
            }
        ))
    );
    // Both indices None: no index is type-checked, so a non-timestamp set is
    // reported as IndicesMissing.
    assert_eq!(
        validate_pass_timestamp_writes(&tw(occ4, None, None), with_ts),
        Err(PassTimestampWritesError::TimestampWrites(
            TimestampWritesError::IndicesMissing
        ))
    );
    // Equal valid indices -> IndicesEqual.
    assert_eq!(
        validate_pass_timestamp_writes(&tw(info4, Some(2), Some(2)), with_ts),
        Err(PassTimestampWritesError::TimestampWrites(
            TimestampWritesError::IndicesEqual { idx: 2 }
        ))
    );
    // One index is enough; both distinct indices are fine.
    assert!(validate_pass_timestamp_writes(&tw(info4, Some(0), None), with_ts).is_ok());
    assert!(validate_pass_timestamp_writes(&tw(info4, None, Some(1)), with_ts).is_ok());
    assert!(validate_pass_timestamp_writes(&tw(info4, Some(0), Some(3)), with_ts).is_ok());

    // Encoder write_timestamp: requires TIMESTAMP_QUERY_INSIDE_ENCODERS (not
    // TIMESTAMP_QUERY), then validate_query without a tracker.
    assert_eq!(
        validate_encoder_timestamp_write(
            &info,
            0,
            toggles(true, false, false, false)
        ),
        Err(TimestampWriteError::MissingFeatures(
            QueryFeature::TimestampQueryInsideEncoders
        ))
    );
    // Only the encoder feature is required: timestamp_query alone is not.
    let only_enc = toggles(false, false, true, false);
    assert!(validate_encoder_timestamp_write(&info, 0, only_enc).is_ok());
    assert_eq!(
        validate_encoder_timestamp_write(&info, 3, only_enc),
        Err(TimestampWriteError::QueryUse(QueryUseError::OutOfBounds {
            query_index: 3,
            query_set_size: 3
        }))
    );
    assert_eq!(
        validate_encoder_timestamp_write(
            &QuerySetInfo::new(occ, 3),
            0,
            only_enc
        ),
        Err(TimestampWriteError::QueryUse(QueryUseError::IncompatibleType {
            set_type: SimplifiedQueryType::Occlusion,
            query_type: SimplifiedQueryType::Timestamp,
        }))
    );
}

// ===========================================================================
// 3. query.rs — resolve_query_set
// ===========================================================================

#[test]
fn query_resolve_probes() {
    let info = QuerySetInfo::new(QueryType::Timestamp, 8);

    // 1. Offset alignment is checked before usage, overrun and buffer size.
    assert_eq!(
        validate_query_resolve(&info, 99, 99, 1, &BufferInfo::new(0, BufferUsages::empty())),
        Err(ResolveError::BufferOffsetAlignment)
    );
    // 2. Usage comes before overrun / buffer bounds.
    assert_eq!(
        validate_query_resolve(&info, 99, 99, 0, &BufferInfo::new(0, BufferUsages::empty())),
        Err(ResolveError::MissingBufferUsage {
            actual: BufferUsages::empty(),
            expected: BufferUsages::QUERY_RESOLVE,
        })
    );
    // 3. Query overrun precedes the buffer check (dest buffer is too small too).
    assert_eq!(
        validate_query_resolve(&info, 7, 2, 0, &resolve_dest(0)),
        Err(ResolveError::QueryOverrun {
            start_query: 7,
            end_query: 9,
            query_set_size: 8,
        })
    );
    // start == count with zero count is accepted (end == count), and a zero
    // range at offset 0 in a zero-size buffer fits.
    let zero = validate_query_resolve(&info, 8, 0, 0, &resolve_dest(0))
        .expect("empty range at the end of the set");
    assert_eq!(zero.end_query, 8);
    assert_eq!(zero.bytes_used, 0);
    assert_eq!(zero.buffer_end_offset, 0);
    assert_eq!(
        validate_query_resolve(&info, 9, 0, 0, &resolve_dest(0)),
        Err(ResolveError::QueryOverrun {
            start_query: 9,
            end_query: 9,
            query_set_size: 8,
        })
    );

    // 4. Buffer boundary: bytes_used = stride * count; equality is allowed,
    // one byte short is BufferOverrun with the full payload.
    let ok = validate_query_resolve(&info, 0, 4, 0, &resolve_dest(32)).expect("32 bytes fit");
    assert_eq!(ok.end_query, 4);
    assert_eq!(ok.stride, 8);
    assert_eq!(ok.bytes_used, 32);
    assert_eq!(ok.buffer_start_offset, 0);
    assert_eq!(ok.buffer_end_offset, 32);
    assert_eq!(
        validate_query_resolve(&info, 0, 4, 0, &resolve_dest(31)),
        Err(ResolveError::BufferOverrun {
            start_query: 0,
            end_query: 4,
            stride: 8,
            buffer_size: 31,
            buffer_start_offset: 0,
            bytes_used: 32,
        })
    );
    // Offset 256 + 32 bytes = 288 fits in 288; 287 is an overrun.
    assert!(validate_query_resolve(&info, 0, 4, 256, &resolve_dest(288)).is_ok());
    assert_eq!(
        validate_query_resolve(&info, 0, 4, 256, &resolve_dest(287)),
        Err(ResolveError::BufferOverrun {
            start_query: 0,
            end_query: 4,
            stride: 8,
            buffer_size: 287,
            buffer_start_offset: 256,
            bytes_used: 32,
        })
    );

    // 5. Pipeline-statistics stride = set bits * 8; empty bits => stride 0.
    let ps = QuerySetInfo::new(
        QueryType::PipelineStatistics(
            PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS
                .union(PipelineStatisticsTypes::CLIPPER_INVOCATIONS)
                .union(PipelineStatisticsTypes::COMPUTE_SHADER_INVOCATIONS),
        ),
        2,
    );
    let ps_ok = validate_query_resolve(&ps, 0, 2, 0, &resolve_dest(48))
        .expect("3 elements * 8 bytes * 2 queries = 48");
    assert_eq!(ps_ok.stride, 24);
    assert_eq!(ps_ok.bytes_used, 48);
    assert_eq!(ps_ok.end_query, 2);
    assert_eq!(
        validate_query_resolve(&ps, 0, 2, 0, &resolve_dest(47)),
        Err(ResolveError::BufferOverrun {
            start_query: 0,
            end_query: 2,
            stride: 24,
            buffer_size: 47,
            buffer_start_offset: 0,
            bytes_used: 48,
        })
    );
    let ps_empty = QuerySetInfo::new(
        QueryType::PipelineStatistics(PipelineStatisticsTypes::empty()),
        2,
    );
    let z = validate_query_resolve(&ps_empty, 0, 2, 256, &resolve_dest(256))
        .expect("zero stride still requires an aligned in-range offset");
    assert_eq!(z.stride, 0);
    assert_eq!(z.bytes_used, 0);
    assert_eq!(z.buffer_end_offset, 256);
    assert_eq!(
        validate_query_resolve(&ps_empty, 0, 2, 512, &resolve_dest(256)),
        Err(ResolveError::BufferOverrun {
            start_query: 0,
            end_query: 2,
            stride: 0,
            buffer_size: 256,
            buffer_start_offset: 512,
            bytes_used: 0,
        })
    );

    // 6. end_query is computed in u64 and reported untruncated.
    let huge = QuerySetInfo::new(QueryType::Occlusion, u32::MAX);
    assert_eq!(
        validate_query_resolve(&huge, u32::MAX, u32::MAX, 0, &resolve_dest(1 << 20)),
        Err(ResolveError::QueryOverrun {
            start_query: u32::MAX,
            end_query: 8589934590,
            query_set_size: u32::MAX,
        })
    );

    // 7. destination_offset + bytes_used overflow -> BufferOverrun even with
    // buffer_size == u64::MAX: (u64::MAX - 255) is 256-aligned; + 8 overflows.
    let offset = u64::MAX - 255;
    assert_eq!(offset % 256, 0);
    // 32 queries = 256 bytes; offset (2^64 - 256) + 256 overflows u64.
    let info64 = QuerySetInfo::new(QueryType::Timestamp, 64);
    assert_eq!(
        validate_query_resolve(&info64, 0, 32, offset, &resolve_dest(u64::MAX)),
        Err(ResolveError::BufferOverrun {
            start_query: 0,
            end_query: 32,
            stride: 8,
            buffer_size: u64::MAX,
            buffer_start_offset: offset,
            bytes_used: 256,
        })
    );
    // Zero bytes at that offset do not overflow: end == offset <= size.
    assert!(validate_query_resolve(&info, 0, 0, offset, &resolve_dest(u64::MAX)).is_ok());

    // 8. The returned stride is recomputed from `ty`, not trusted from the
    // informational QuerySetInfo fields.
    let forged = QuerySetInfo {
        ty: QueryType::Timestamp,
        count: 4,
        elements_per_query: 0,
        query_size: 0,
        stride: 0,
    };
    let out = validate_query_resolve(&forged, 0, 4, 0, &resolve_dest(32))
        .expect("stride comes from ty");
    assert_eq!(out.stride, 8);
    assert_eq!(out.bytes_used, 32);
}

// ===========================================================================
// 4. command.rs — buffer binding and draw state
// ===========================================================================

#[test]
fn command_binding_and_draw_probes() {
    let idx = BufferUsages::INDEX;
    let vtx = BufferUsages::VERTEX;

    // set_index_buffer: usage -> offset alignment -> range -> index limit.
    assert_eq!(
        validate_set_index_buffer(
            &buf(16, BufferUsages::empty()),
            IndexFormat::Uint16,
            1,
            None
        ),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::empty(),
            expected: idx
        })
    );
    assert_eq!(
        validate_set_index_buffer(&buf(16, idx), IndexFormat::Uint16, 1, None),
        Err(CommandStateError::UnalignedIndexBuffer {
            offset: 1,
            alignment: 2
        })
    );
    assert_eq!(
        validate_set_index_buffer(&buf(16, idx), IndexFormat::Uint32, 2, None),
        Err(CommandStateError::UnalignedIndexBuffer {
            offset: 2,
            alignment: 4
        })
    );
    assert_eq!(
        validate_set_index_buffer(&buf(2, idx), IndexFormat::Uint16, 0, Some(3)),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: 0,
            binding_size: 3,
            buffer_size: 2
        })
    );
    // offset == size with size None is an implicit zero-size binding -> Ok
    // (relocated to align_to(size, 4)..align_to(size, 4)); offset > size is
    // the implicit-binding overrun.
    let at_end = validate_set_index_buffer(&buf(4, idx), IndexFormat::Uint16, 4, None)
        .expect("offset == size with size None resolves to zero size");
    assert_eq!(at_end.range, BufferRange::new(4, 4));
    assert_eq!(at_end.index_limit, 0);
    assert_eq!(
        validate_set_index_buffer(&buf(4, idx), IndexFormat::Uint16, 6, None),
        Err(CommandStateError::BindingOffsetTooLarge {
            offset: 6,
            buffer_size: 4
        })
    );
    let b = validate_set_index_buffer(&buf(8, idx), IndexFormat::Uint32, 0, Some(7))
        .expect("Uint32 range 0..7");
    assert_eq!(b.range, BufferRange::new(0, 7));
    assert_eq!(b.index_limit, 1, "7 >> 2");
    let b = validate_set_index_buffer(&buf(8, idx), IndexFormat::Uint16, 0, Some(7))
        .expect("Uint16 range 0..7");
    assert_eq!(b.index_limit, 3, "7 >> 1");
    // Zero-size explicit and implicit bindings relocate to align_to(size, 4).
    let b = validate_set_index_buffer(&buf(8, idx), IndexFormat::Uint16, 4, Some(0))
        .expect("explicit zero size");
    assert_eq!(b.range, BufferRange::new(8, 8));
    assert_eq!(b.index_limit, 0);
    let b = validate_set_index_buffer(&buf(6, idx), IndexFormat::Uint16, 6, None)
        .expect("implicit zero size at the end");
    assert_eq!(b.range, BufferRange::new(8, 8), "align_to(6, 4) = 8");
    assert_eq!(b.index_limit, 0);

    // set_vertex_buffer: slot check first (also for unbind), then usage,
    // alignment, range; unbind checks offset then size.
    let mut c = CommandStateContext::default();
    c.limits = limits_with(|l| l.max_vertex_buffers = 2);
    assert_eq!(
        validate_set_vertex_buffer(2, None, 0, None, &c),
        Err(CommandStateError::VertexBufferIndexOutOfRange {
            index: 2,
            max: 2
        })
    );
    assert_eq!(
        validate_set_vertex_buffer(0, Some(&buf(16, BufferUsages::empty())), 1, None, &c),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::empty(),
            expected: vtx
        })
    );
    assert_eq!(
        validate_set_vertex_buffer(0, Some(&buf(16, vtx)), 1, None, &c),
        Err(CommandStateError::UnalignedVertexBuffer { slot: 0, offset: 1 })
    );
    assert_eq!(
        validate_set_vertex_buffer(0, Some(&buf(4, vtx)), 0, Some(5), &c),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: 0,
            binding_size: 5,
            buffer_size: 4
        })
    );
    assert_eq!(
        validate_set_vertex_buffer(0, None, 4, None, &c),
        Err(CommandStateError::UnbindingVertexBufferOffsetNotZero {
            slot: 0,
            offset: 4
        })
    );
    assert_eq!(
        validate_set_vertex_buffer(0, None, 0, Some(8), &c),
        Err(CommandStateError::UnbindingVertexBufferSizeNotZero {
            slot: 0,
            size: 8
        })
    );
    assert_eq!(
        validate_set_vertex_buffer(0, None, 4, Some(8), &c),
        Err(CommandStateError::UnbindingVertexBufferOffsetNotZero {
            slot: 0,
            offset: 4
        }),
        "offset check precedes size check"
    );
    assert!(validate_set_vertex_buffer(0, None, 0, None, &c).unwrap().is_none());
    assert!(validate_set_vertex_buffer(0, None, 0, Some(0), &c).unwrap().is_none());
    let vk = validate_set_vertex_buffer(1, Some(&buf(8, vtx)), 4, None, &c)
        .expect("vertex range 4..8")
        .expect("Some binding");
    assert_eq!(vk.slot, 1);
    assert_eq!(vk.range, BufferRange::new(4, 8));

    // VertexLimits::new model.
    let sizes = vec![Some(100u64), Some(24)];
    let steps = vec![
        Some(vstep(VertexStepMode::Vertex, 8, 8)),
        Some(vstep(VertexStepMode::Instance, 4, 4)),
    ];
    let lim = VertexLimits::new(&sizes, &steps);
    assert_eq!(lim.vertex_limit, 12, "(100-8)/8 + 1");
    assert_eq!(lim.vertex_limit_slot, 0);
    assert_eq!(lim.instance_limit, 6, "(24-4)/4 + 1");
    assert_eq!(lim.instance_limit_slot, 1);
    // A missing required buffer -> sentinel default (all zero).
    let lim_missing = VertexLimits::new(&[Some(100), None], &steps);
    assert_eq!(lim_missing, VertexLimits::default());
    // buffer_size < last_stride -> limit 0 for that slot (but other slots count).
    let lim_short = VertexLimits::new(&[Some(4)], &[Some(vstep(VertexStepMode::Vertex, 8, 8))]);
    assert_eq!(lim_short.vertex_limit, 0);
    // stride 0 after the last_stride fit check -> unlimited, ignored.
    let lim_zero = VertexLimits::new(&[Some(8)], &[Some(vstep(VertexStepMode::Vertex, 0, 8))]);
    assert_eq!(lim_zero.vertex_limit, u64::MAX);
    assert_eq!(lim_zero.vertex_limit_slot, 0);
    // No pipeline steps -> unlimited limits.
    let none_steps: Vec<Option<VertexStep>> = Vec::new();
    let lim_none = VertexLimits::new(&sizes, &none_steps);
    assert_eq!(lim_none.vertex_limit, u64::MAX);
    assert_eq!(lim_none.instance_limit, u64::MAX);
    // Ties keep the lower slot (strict `limit < current`).
    let tie = VertexLimits::new(
        &[Some(100), Some(100)],
        &[
            Some(vstep(VertexStepMode::Vertex, 8, 8)),
            Some(vstep(VertexStepMode::Vertex, 8, 8)),
        ],
    );
    assert_eq!(tie.vertex_limit, 12);
    assert_eq!(tie.vertex_limit_slot, 0);
    // Only the min of the two slices is visited (zip semantics).
    let zip = VertexLimits::new(
        &[Some(100)],
        &[
            Some(vstep(VertexStepMode::Vertex, 8, 8)),
            Some(vstep(VertexStepMode::Vertex, 8, 8)),
        ],
    );
    assert_eq!(zip.vertex_limit, 12);

    // draw: vertex limit then instance limit; zero counts still checked.
    let lim = VertexLimits {
        vertex_limit: 2,
        vertex_limit_slot: 0,
        instance_limit: 1,
        instance_limit_slot: 0,
    };
    assert_eq!(
        validate_draw(1, 99, 2, 0, &lim),
        Err(CommandStateError::VertexBeyondLimit {
            last_vertex: 3,
            vertex_limit: 2,
            slot: 0
        }),
        "vertex limit is checked first"
    );
    assert_eq!(
        validate_draw(1, 2, 1, 0, &lim),
        Err(CommandStateError::InstanceBeyondLimit {
            last_instance: 2,
            instance_limit: 1,
            slot: 0
        })
    );
    assert!(validate_draw(0, 0, 0, 0, &lim).is_ok());
    assert_eq!(
        validate_draw(0, 0, 3, 0, &lim),
        Err(CommandStateError::VertexBeyondLimit {
            last_vertex: 3,
            vertex_limit: 2,
            slot: 0
        }),
        "zero counts still go through the limit checks"
    );
    assert!(validate_draw(1, 1, 1, 0, &lim).is_ok());

    // draw_indexed: index limit -> instance limit -> base_vertex capability.
    // The vertex_rate limit is deliberately smaller so that a wrong vertex
    // check would show up.
    let lim2 = VertexLimits {
        vertex_limit: 0,
        vertex_limit_slot: 0,
        instance_limit: 1,
        instance_limit_slot: 0,
    };
    let index = IndexState {
        buffer_format: Some(IndexFormat::Uint16),
        limit: 2,
    };
    let mut c = CommandStateContext::default();
    assert_eq!(
        validate_draw_indexed(1, 99, 2, 5, 99, &index, &lim2, &c),
        Err(CommandStateError::IndexBeyondLimit {
            last_index: 3,
            index_limit: 2
        }),
        "index limit is checked first"
    );
    assert_eq!(
        validate_draw_indexed(1, 2, 1, 5, 0, &index, &lim2, &c),
        Err(CommandStateError::InstanceBeyondLimit {
            last_instance: 2,
            instance_limit: 1,
            slot: 0
        }),
        "instance limit precedes base_vertex capability"
    );
    assert_eq!(
        validate_draw_indexed(1, 1, 1, 5, 0, &index, &lim2, &c),
        Err(CommandStateError::MissingCapability(
            CommandCapability::BaseVertex
        )),
        "base_vertex != 0 needs BASE_VERTEX"
    );
    assert!(validate_draw_indexed(1, 1, 1, 0, 0, &index, &lim2, &c).is_ok());
    c.capabilities.base_vertex = true;
    assert!(validate_draw_indexed(1, 1, 1, -3, 0, &index, &lim2, &c).is_ok());
    // Zero index_count still checks first_index <= limit.
    assert_eq!(
        validate_draw_indexed(0, 1, 3, 0, 0, &index, &lim2, &c),
        Err(CommandStateError::IndexBeyondLimit {
            last_index: 3,
            index_limit: 2
        })
    );
    // draw_indexed does not consult the vertex_rate limit.
    assert!(validate_draw_indexed(2, 1, 0, 0, 0, &index, &lim2, &c).is_ok());

    // resolve_vertex_or_index_binding_range direct probes.
    assert_eq!(
        resolve_vertex_or_index_binding_range(8, 4, Some(0)),
        Ok(BufferRange::new(8, 8))
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(6, 6, Some(0)),
        Ok(BufferRange::new(8, 8)),
        "zero size relocates to align_to(size, 4)"
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(8, 8, None),
        Ok(BufferRange::new(8, 8))
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(8, 9, None),
        Err(CommandStateError::BindingOffsetTooLarge {
            offset: 9,
            buffer_size: 8
        })
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(8, 4, Some(5)),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: 4,
            binding_size: 5,
            buffer_size: 8
        })
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(8, 4, None),
        Ok(BufferRange::new(4, 8))
    );
}

// ===========================================================================
// 5. command.rs — indirect draws and compute dispatch
// ===========================================================================

#[test]
fn command_indirect_and_dispatch_probes() {
    let ind = BufferUsages::INDIRECT;

    // indirect draws: downlevel -> usage -> alignment -> bounds.
    assert_eq!(
        validate_indirect_draw(
            DrawCommandFamily::Draw,
            &buf(16, BufferUsages::empty()),
            1,
            0,
            &ctx()
        ),
        Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );
    assert_eq!(
        validate_indirect_draw(
            DrawCommandFamily::Draw,
            &buf(16, BufferUsages::empty()),
            1,
            0,
            &ctx_indirect()
        ),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::empty(),
            expected: ind
        })
    );
    assert_eq!(
        validate_indirect_draw(
            DrawCommandFamily::Draw,
            &buf(16, ind),
            2,
            0,
            &ctx_indirect()
        ),
        Err(CommandStateError::UnalignedIndirectBufferOffset(2))
    );
    // 16-byte and 20-byte argument structs; offset + stride*count <= size.
    let ok = validate_indirect_draw(
        DrawCommandFamily::Draw,
        &buf(32, ind),
        16,
        1,
        &ctx_indirect(),
    )
    .expect("16 bytes at offset 16 in a 32-byte buffer");
    assert_eq!(ok.stride, 16);
    assert_eq!(ok.args_size, 16);
    assert_eq!(ok.offset, 16);
    assert_eq!(
        validate_indirect_draw(
            DrawCommandFamily::Draw,
            &buf(31, ind),
            16,
            1,
            &ctx_indirect()
        ),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 16,
            args_size: 16,
            buffer_size: 31,
        })
    );
    let ok = validate_draw_indexed_indirect(&buf(40, ind), 0, &ctx_indirect())
        .expect("one 20-byte indexed indirect struct");
    assert_eq!(ok.stride, 20);
    assert_eq!(ok.args_size, 20);
    assert_eq!(
        validate_draw_indexed_indirect(&buf(19, ind), 0, &ctx_indirect()),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 0,
            args_size: 20,
            buffer_size: 19,
        })
    );
    let ok = validate_multi_draw_indirect(&buf(48, ind), 0, 3, &ctx_indirect())
        .expect("three 16-byte structs");
    assert_eq!(ok.count, 3);
    assert_eq!(ok.args_size, 48);
    let ok = validate_multi_draw_indexed_indirect(&buf(40, ind), 0, 2, &ctx_indirect())
        .expect("two 20-byte structs");
    assert_eq!(ok.args_size, 40);
    // count == 0 still runs all checks: offset may equal size, not exceed it.
    let z = validate_indirect_draw(
        DrawCommandFamily::Draw,
        &buf(32, ind),
        32,
        0,
        &ctx_indirect(),
    )
    .expect("zero count at offset == size");
    assert_eq!(z.args_size, 0);
    assert_eq!(
        validate_indirect_draw(
            DrawCommandFamily::Draw,
            &buf(32, ind),
            36,
            0,
            &ctx_indirect()
        ),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 0,
            offset: 36,
            args_size: 0,
            buffer_size: 32,
        })
    );

    // multi_draw_indirect_count:
    // capability -> downlevel -> indirect usage -> count usage -> alignment
    // -> indirect bounds (count: 1 in the payload) -> count-buffer bounds.
    assert_eq!(
        validate_indirect_draw_count(
            DrawCommandFamily::Draw,
            &buf(32, ind),
            0,
            &buf(4, ind),
            0,
            2,
            &ctx() // downlevel off, capability off
        ),
        Err(CommandStateError::MissingCapability(
            CommandCapability::MultiDrawIndirectCount
        ))
    );
    let mut c = ctx();
    c.capabilities.multi_draw_indirect_count = true;
    assert_eq!(
        validate_indirect_draw_count(
            DrawCommandFamily::Draw,
            &buf(32, ind),
            0,
            &buf(4, ind),
            0,
            2,
            &c
        ),
        Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );
    let count_ctx = ctx_full();
    assert_eq!(
        validate_indirect_draw_count(
            DrawCommandFamily::Draw,
            &buf(32, BufferUsages::empty()),
            0,
            &buf(4, ind),
            0,
            2,
            &count_ctx
        ),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::empty(),
            expected: ind
        })
    );
    assert_eq!(
        validate_indirect_draw_count(
            DrawCommandFamily::Draw,
            &buf(32, ind),
            0,
            &buf(4, BufferUsages::empty()),
            0,
            2,
            &count_ctx
        ),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::empty(),
            expected: ind
        })
    );
    assert_eq!(
        validate_indirect_draw_count(
            DrawCommandFamily::Draw,
            &buf(32, ind),
            2,
            &buf(4, ind),
            0,
            2,
            &count_ctx
        ),
        Err(CommandStateError::UnalignedIndirectBufferOffset(2))
    );
    // count-buffer offset alignment is NOT checked (only the indirect offset).
    let ok = validate_indirect_draw_count(
        DrawCommandFamily::Draw,
        &buf(32, ind),
        0,
        &buf(5, ind),
        1,
        2,
        &count_ctx,
    )
    .expect("count_buffer_offset 1 is allowed");
    assert_eq!(ok.max_count, 2);
    assert_eq!(ok.stride, 16);
    assert_eq!(ok.args_size, 32);
    assert_eq!(ok.count_buffer_offset, 1);
    assert_eq!(ok.count_bytes, 4);
    // Indirect overrun wins over a bad count buffer; payload count is 1.
    assert_eq!(
        validate_indirect_draw_count(
            DrawCommandFamily::Draw,
            &buf(31, ind),
            0,
            &buf(0, ind),
            0,
            2,
            &count_ctx
        ),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 0,
            args_size: 32,
            buffer_size: 31,
        })
    );
    // Count-buffer bounds: size < 4 or size - 4 < offset.
    assert_eq!(
        validate_indirect_draw_count(
            DrawCommandFamily::Draw,
            &buf(32, ind),
            0,
            &buf(3, ind),
            0,
            2,
            &count_ctx
        ),
        Err(CommandStateError::IndirectCountBufferOverrun {
            begin_count_offset: 0,
            count_bytes: 4,
            count_buffer_size: 3,
        })
    );
    assert_eq!(
        validate_indirect_draw_count(
            DrawCommandFamily::Draw,
            &buf(32, ind),
            0,
            &buf(8, ind),
            5,
            2,
            &count_ctx
        ),
        Err(CommandStateError::IndirectCountBufferOverrun {
            begin_count_offset: 5,
            count_bytes: 4,
            count_buffer_size: 8,
        })
    );
    // max_count == 0 still runs all checks, including the 4-byte count bounds.
    assert_eq!(
        validate_indirect_draw_count(
            DrawCommandFamily::Draw,
            &buf(0, ind),
            0,
            &buf(3, ind),
            0,
            0,
            &count_ctx
        ),
        Err(CommandStateError::IndirectCountBufferOverrun {
            begin_count_offset: 0,
            count_bytes: 4,
            count_buffer_size: 3,
        })
    );
    // The non-indexed wrapper forwards to the same core (16-byte stride).
    let ok_draw = validate_multi_draw_indirect_count(
        &buf(32, ind),
        0,
        &buf(4, ind),
        0,
        2,
        &count_ctx,
    )
    .expect("non-indexed count wrapper");
    assert_eq!(ok_draw.stride, 16);
    assert_eq!(ok_draw.args_size, 32);
    let z = validate_indirect_draw_count(
        DrawCommandFamily::DrawIndexed,
        &buf(0, ind),
        0,
        &buf(4, ind),
        0,
        0,
        &count_ctx,
    )
    .expect("zero max_count with a valid 4-byte count slot");
    assert_eq!(z.args_size, 0);
    assert_eq!(z.stride, 20);
    // Indexed family uses the 20-byte stride for the indirect bounds.
    assert_eq!(
        validate_multi_draw_indexed_indirect_count(
            &buf(39, ind),
            0,
            &buf(4, ind),
            0,
            2,
            &count_ctx
        ),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 0,
            args_size: 40,
            buffer_size: 39,
        })
    );

    // dispatch_workgroups: each dimension <= limit, inclusive, zero allowed.
    let mut c = ctx();
    c.limits = limits_with(|l| l.max_compute_workgroups_per_dimension = 4);
    assert!(validate_dispatch_workgroups([4, 0, 4], &c).is_ok());
    assert_eq!(
        validate_dispatch_workgroups([4, 5, 1], &c),
        Err(CommandStateError::InvalidGroupSize {
            current: [4, 5, 1],
            limit: 4
        })
    );
    assert_eq!(
        validate_dispatch_workgroups([0, 0, 5], &c),
        Err(CommandStateError::InvalidGroupSize {
            current: [0, 0, 5],
            limit: 4
        })
    );

    // dispatch_workgroups_indirect: downlevel -> usage -> alignment -> 12 bytes.
    assert_eq!(
        validate_dispatch_workgroups_indirect(&buf(12, BufferUsages::empty()), 0, &ctx()),
        Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );
    assert_eq!(
        validate_dispatch_workgroups_indirect(
            &buf(12, BufferUsages::empty()),
            0,
            &ctx_indirect()
        ),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::empty(),
            expected: ind
        })
    );
    assert_eq!(
        validate_dispatch_workgroups_indirect(&buf(12, ind), 2, &ctx_indirect()),
        Err(CommandStateError::UnalignedIndirectBufferOffset(2))
    );
    assert!(validate_dispatch_workgroups_indirect(&buf(12, ind), 0, &ctx_indirect()).is_ok());
    assert!(validate_dispatch_workgroups_indirect(&buf(16, ind), 4, &ctx_indirect()).is_ok());
    assert_eq!(
        validate_dispatch_workgroups_indirect(&buf(11, ind), 0, &ctx_indirect()),
        Err(CommandStateError::DispatchIndirectBufferOverrun {
            args_size: 12,
            offset: 0,
            buffer_size: 11
        })
    );
    assert_eq!(
        validate_dispatch_workgroups_indirect(&buf(15, ind), 4, &ctx_indirect()),
        Err(CommandStateError::DispatchIndirectBufferOverrun {
            args_size: 12,
            offset: 4,
            buffer_size: 15
        })
    );
}

// ===========================================================================
// 6. attachment_overlap.rs — fixed probes
// ===========================================================================

fn color_loc(index: usize) -> AttachmentErrorLocation {
    AttachmentErrorLocation::Color {
        index,
        resolve: false,
    }
}

fn resolve_loc(index: usize) -> AttachmentErrorLocation {
    AttachmentErrorLocation::Color {
        index,
        resolve: true,
    }
}

fn oe(location: AttachmentErrorLocation, identity: AttachmentIdentity) -> AttachmentOverlapEntry {
    AttachmentOverlapEntry {
        location,
        identity,
    }
}

#[test]
fn attachment_overlap_fixed_probes() {
    use TextureViewDimension as D;

    // Same key: D2 duplicate in the same mip/layer -> overlap; other texture,
    // mip or layer is fine.
    let e = validate_attachment_overlaps(&[
        oe(color_loc(0), AttachmentIdentity::d2(1, 0, 2)),
        oe(color_loc(1), AttachmentIdentity::d2(1, 0, 2)),
    ]);
    assert_eq!(
        e,
        Err(SubresourceOverlapError::SubresourceOverlap {
            texture_id: 1,
            mip_level: 0,
            depth_or_array_layer: 2,
            location: color_loc(1),
            first_location: color_loc(0),
        })
    );
    assert!(validate_attachment_overlaps(&[
        oe(color_loc(0), AttachmentIdentity::d2(1, 0, 2)),
        oe(color_loc(1), AttachmentIdentity::d2(2, 0, 2)),
    ])
    .is_ok());
    assert!(validate_attachment_overlaps(&[
        oe(color_loc(0), AttachmentIdentity::d2(1, 0, 2)),
        oe(color_loc(1), AttachmentIdentity::d2(1, 1, 2)),
    ])
    .is_ok());
    assert!(validate_attachment_overlaps(&[
        oe(color_loc(0), AttachmentIdentity::d2(1, 0, 2)),
        oe(color_loc(1), AttachmentIdentity::d2(1, 0, 3)),
    ])
    .is_ok());

    // D2Array enumerates base..base+count in ascending order; the first
    // colliding layer is reported.
    let arr = AttachmentIdentity::d2_array(7, 1, 2, 3); // layers 2, 3, 4
    assert_eq!(
        validate_attachment_overlaps(&[
            oe(color_loc(0), arr),
            oe(color_loc(1), AttachmentIdentity::d2(7, 1, 4)),
        ]),
        Err(SubresourceOverlapError::SubresourceOverlap {
            texture_id: 7,
            mip_level: 1,
            depth_or_array_layer: 4,
            location: color_loc(1),
            first_location: color_loc(0),
        })
    );
    // Partial overlap: earlier base 2 count 3 (2,3,4), current base 4 count 2
    // (4,5) -> duplicate at 4.
    assert_eq!(
        validate_attachment_overlaps(&[
            oe(color_loc(0), arr),
            oe(color_loc(1), AttachmentIdentity::d2_array(7, 1, 4, 2)),
        ]),
        Err(SubresourceOverlapError::SubresourceOverlap {
            texture_id: 7,
            mip_level: 1,
            depth_or_array_layer: 4,
            location: color_loc(1),
            first_location: color_loc(0),
        })
    );
    // Reverse order: earlier D2 at layer 1, current D2Array 0..3 (0,1,2) ->
    // collides at layer 1, reported at the current entry.
    assert_eq!(
        validate_attachment_overlaps(&[
            oe(color_loc(0), AttachmentIdentity::d2(7, 0, 1)),
            oe(color_loc(1), AttachmentIdentity::d2_array(7, 0, 0, 3)),
        ]),
        Err(SubresourceOverlapError::SubresourceOverlap {
            texture_id: 7,
            mip_level: 0,
            depth_or_array_layer: 1,
            location: color_loc(1),
            first_location: color_loc(0),
        })
    );

    // D3 uses depth_slice as the third key component, in the same key space
    // as D2 layers. `D3` ignores base_array_layer; `D2` ignores depth_slice.
    assert_eq!(
        validate_attachment_overlaps(&[
            oe(color_loc(0), AttachmentIdentity::d3(9, 2, 1, 8)),
            oe(color_loc(1), AttachmentIdentity::d2(9, 2, 1)),
        ]),
        Err(SubresourceOverlapError::SubresourceOverlap {
            texture_id: 9,
            mip_level: 2,
            depth_or_array_layer: 1,
            location: color_loc(1),
            first_location: color_loc(0),
        })
    );
    assert!(validate_attachment_overlaps(&[
        oe(color_loc(0), AttachmentIdentity::d3(9, 2, 1, 8)),
        oe(color_loc(1), AttachmentIdentity::d3(9, 2, 3, 8)),
    ])
    .is_ok());
    // D2 with a stray depth_slice still selects base_array_layer only.
    let mut stray = AttachmentIdentity::d2(9, 0, 5);
    stray.depth_slice = Some(99);
    assert!(validate_attachment_overlaps(&[
        oe(color_loc(0), stray),
        oe(color_loc(1), AttachmentIdentity::d2(9, 0, 5)),
    ])
    .is_err());
    assert!(validate_attachment_overlaps(&[
        oe(color_loc(0), stray),
        oe(color_loc(1), AttachmentIdentity::d2(9, 0, 4)),
    ])
    .is_ok());

    // Totalizations: invalid identities produce InvalidIdentity before any
    // keys are inserted, and never panic.
    let mut no_slice = AttachmentIdentity::d3(3, 0, 0, 8);
    no_slice.depth_slice = None;
    assert_eq!(
        validate_attachment_overlaps(&[
            oe(color_loc(0), no_slice),
            oe(color_loc(0), AttachmentIdentity::d2(3, 0, 0)),
        ]),
        Err(SubresourceOverlapError::InvalidIdentity {
            location: color_loc(0),
            error: AttachmentIdentityError::MissingDepthSlice { texture_id: 3 },
        })
    );
    assert_eq!(
        validate_attachment_overlaps(&[oe(
            color_loc(0),
            AttachmentIdentity::d3(3, 4, 8, 8)
        )]),
        Err(SubresourceOverlapError::InvalidIdentity {
            location: color_loc(0),
            error: AttachmentIdentityError::DepthSliceLimit {
                texture_id: 3,
                mip_level: 4,
                given: 8,
                limit: 8,
            },
        })
    );
    assert_eq!(
        validate_attachment_overlaps(&[oe(
            color_loc(0),
            AttachmentIdentity::d2_array(3, 0, 0, 0)
        )]),
        Err(SubresourceOverlapError::InvalidIdentity {
            location: color_loc(0),
            error: AttachmentIdentityError::EmptyArrayLayerRange { texture_id: 3 },
        })
    );
    assert_eq!(
        validate_attachment_overlaps(&[oe(
            color_loc(0),
            AttachmentIdentity::d2_array(3, 0, u32::MAX, 2)
        )]),
        Err(SubresourceOverlapError::InvalidIdentity {
            location: color_loc(0),
            error: AttachmentIdentityError::ArrayLayerRangeOverflow {
                texture_id: 3,
                base_array_layer: u32::MAX,
                array_layer_count: 2,
            },
        })
    );
    let mut d1 = AttachmentIdentity::d2(3, 0, 0);
    d1.dimension = D::D1;
    assert_eq!(
        validate_attachment_overlaps(&[oe(color_loc(0), d1)]),
        Err(SubresourceOverlapError::InvalidIdentity {
            location: color_loc(0),
            error: AttachmentIdentityError::UnsupportedDimension {
                texture_id: 3,
                dimension: D::D1,
            },
        })
    );
    let mut cube = AttachmentIdentity::d2(3, 0, 0);
    cube.dimension = D::Cube;
    assert!(matches!(
        validate_attachment_overlaps(&[oe(color_loc(0), cube)]),
        Err(SubresourceOverlapError::InvalidIdentity {
            error: AttachmentIdentityError::UnsupportedDimension {
                dimension: D::Cube,
                ..
            },
            ..
        })
    ));

    // Color/resolve traversal order: slot ascending, color before its resolve
    // target. resolve(slot 0) is visited before color(slot 1).
    let id = |layer| AttachmentIdentity::d2(1, 0, layer);
    let colors: Vec<Option<AttachmentIdentity>> = vec![None, Some(id(3))];
    let resolves: Vec<Option<AttachmentIdentity>> = vec![Some(id(3)), None];
    assert_eq!(
        validate_color_attachment_overlaps(&colors, &resolves),
        Err(SubresourceOverlapError::SubresourceOverlap {
            texture_id: 1,
            mip_level: 0,
            depth_or_array_layer: 3,
            location: color_loc(1),
            first_location: resolve_loc(0),
        }),
        "resolve at slot 0 is visited before color at slot 1"
    );
    // Same slot: color first, then resolve.
    assert_eq!(
        validate_color_attachment_overlaps(
            &[Some(id(0))],
            &[Some(id(0))]
        ),
        Err(SubresourceOverlapError::SubresourceOverlap {
            texture_id: 1,
            mip_level: 0,
            depth_or_array_layer: 0,
            location: resolve_loc(0),
            first_location: color_loc(0),
        })
    );
    // A resolve slice longer than the color slice still visits its Some slots.
    assert_eq!(
        validate_color_attachment_overlaps(
            &[],
            &[None, Some(id(1)), Some(id(1))]
        ),
        Err(SubresourceOverlapError::SubresourceOverlap {
            texture_id: 1,
            mip_level: 0,
            depth_or_array_layer: 1,
            location: resolve_loc(2),
            first_location: resolve_loc(1),
        })
    );
    // Two color D2 views of different textures at the same layer: no overlap.
    assert!(validate_color_attachment_overlaps(
        &[
            Some(AttachmentIdentity::d2(1, 0, 0)),
            Some(AttachmentIdentity::d2(2, 0, 0))
        ],
        &[None, None]
    )
    .is_ok());

    // Depth-stencil: the exact-upstream color helper excludes it; the
    // render-pass helper includes it (documented port addition).
    let depth = AttachmentIdentity::d2(1, 0, 0);
    let colors = vec![Some(AttachmentIdentity::d2(1, 0, 0))];
    let resolves: Vec<Option<AttachmentIdentity>> = vec![None];
    assert!(
        validate_color_attachment_overlaps(&colors, &resolves).is_ok(),
        "upstream attachment_set excludes the depth-stencil view"
    );
    assert_eq!(
        validate_render_pass_attachment_overlaps(&colors, &resolves, Some(depth)),
        Err(SubresourceOverlapError::SubresourceOverlap {
            texture_id: 1,
            mip_level: 0,
            depth_or_array_layer: 0,
            location: color_loc(0),
            first_location: AttachmentErrorLocation::Depth,
        })
    );
    // Depth that does not alias is fine; a depth duplicate cannot occur alone
    // (one depth entry) and is not in the color helper's set.
    assert!(
        validate_render_pass_attachment_overlaps(&colors, &resolves, Some(AttachmentIdentity::d2(2, 0, 0)))
            .is_ok()
    );
    assert!(validate_render_pass_attachment_overlaps(
        &[Some(AttachmentIdentity::d2(2, 0, 0))],
        &[None],
        Some(AttachmentIdentity::d2(2, 2, 0))
    )
    .is_ok());
}

// ===========================================================================
// 7. attachment_overlap.rs — independent naive-set model over random lists
// ===========================================================================

fn model_location_index(loc: AttachmentErrorLocation) -> u32 {
    match loc {
        AttachmentErrorLocation::Color { index, resolve } => {
            (index as u32) * 2 + if resolve { 1 } else { 0 }
        }
        AttachmentErrorLocation::Depth => u32::MAX,
    }
}

/// Independent model of `validate_attachment_overlaps`: enumerate each
/// identity's keys (ascending layers for D2Array) and compare against a linear
/// list of previously seen keys, exactly like upstream's `attachment_set`.
fn overlap_model(
    entries: &[AttachmentOverlapEntry],
) -> Result<(), SubresourceOverlapError> {
    let mut seen: Vec<((u64, u32, u32), AttachmentErrorLocation)> = Vec::new();
    for (i, entry) in entries.iter().enumerate() {
        let id = entry.identity;
        let mut keys: Vec<(u64, u32, u32)> = Vec::new();
        match id.dimension {
            TextureViewDimension::D2 => keys.push((id.texture_id, id.base_mip_level, id.base_array_layer)),
            TextureViewDimension::D2Array => {
                if id.array_layer_count == 0 {
                    return Err(SubresourceOverlapError::InvalidIdentity {
                        location: entries[i].location,
                        error: AttachmentIdentityError::EmptyArrayLayerRange {
                            texture_id: id.texture_id,
                        },
                    });
                }
                let end = match id.base_array_layer.checked_add(id.array_layer_count) {
                    Some(e) => e,
                    None => {
                        return Err(SubresourceOverlapError::InvalidIdentity {
                            location: entries[i].location,
                            error: AttachmentIdentityError::ArrayLayerRangeOverflow {
                                texture_id: id.texture_id,
                                base_array_layer: id.base_array_layer,
                                array_layer_count: id.array_layer_count,
                            },
                        })
                    }
                };
                let mut l = id.base_array_layer;
                while l < end {
                    keys.push((id.texture_id, id.base_mip_level, l));
                    l += 1;
                }
            }
            TextureViewDimension::D3 => match id.depth_slice {
                None => {
                    return Err(SubresourceOverlapError::InvalidIdentity {
                        location: entries[i].location,
                        error: AttachmentIdentityError::MissingDepthSlice {
                            texture_id: id.texture_id,
                        },
                    });
                }
                Some(s) if s >= id.mip_depth_or_array_layers => {
                    return Err(SubresourceOverlapError::InvalidIdentity {
                        location: entries[i].location,
                        error: AttachmentIdentityError::DepthSliceLimit {
                            texture_id: id.texture_id,
                            mip_level: id.base_mip_level,
                            given: s,
                            limit: id.mip_depth_or_array_layers,
                        },
                    });
                }
                Some(s) => keys.push((id.texture_id, id.base_mip_level, s)),
            },
            other => {
                return Err(SubresourceOverlapError::InvalidIdentity {
                    location: entries[i].location,
                    error: AttachmentIdentityError::UnsupportedDimension {
                        texture_id: id.texture_id,
                        dimension: other,
                    },
                });
            }
        }
        for key in keys {
            if let Some((_, first)) = seen.iter().find(|(k, _)| *k == key) {
                return Err(SubresourceOverlapError::SubresourceOverlap {
                    texture_id: key.0,
                    mip_level: key.1,
                    depth_or_array_layer: key.2,
                    location: entries[i].location,
                    first_location: *first,
                });
            }
            seen.push((key, entries[i].location));
        }
    }
    Ok(())
}

fn lcg(seed: &mut u64) -> u32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 33) as u32
}

#[test]
fn attachment_overlap_random_model_matches() {
    let dims = [
        TextureViewDimension::D2,
        TextureViewDimension::D2Array,
        TextureViewDimension::D3,
        TextureViewDimension::D1,
        TextureViewDimension::Cube,
    ];
    let mut seed: u64 = 0x5EED_0F_0B_EA7;
    let mut comparisons = 0u32;
    let mut overlaps = 0u32;
    let mut invalids = 0u32;

    for trial in 0..1500 {
        let entry_count = 2 + (lcg(&mut seed) % 4) as usize; // 2..5
        let mut entries: Vec<AttachmentOverlapEntry> = Vec::new();
        for i in 0..entry_count {
            let dim = dims[(lcg(&mut seed) % dims.len() as u32) as usize];
            let texture_id = (lcg(&mut seed) % 3) as u64;
            let mip = lcg(&mut seed) % 3;
            let base_layer = lcg(&mut seed) % 5;
            let count = lcg(&mut seed) % 4;
            let slice = lcg(&mut seed) % 6;
            let limit = lcg(&mut seed) % 6;
            // Bias one identity per trial toward the overflow edge.
            let (base_layer, count) = if trial % 37 == 0 && i == 0 {
                (u32::MAX - 1, 3)
            } else {
                (base_layer, count)
            };
            let mut identity = AttachmentIdentity {
                texture_id,
                dimension: dim,
                base_mip_level: mip,
                base_array_layer: base_layer,
                array_layer_count: count,
                mip_depth_or_array_layers: limit,
                depth_slice: None,
            };
            if dim == TextureViewDimension::D3 {
                identity.depth_slice = if lcg(&mut seed) % 7 == 0 {
                    None
                } else {
                    Some(slice)
                };
            }
            let location = if i % 2 == 0 {
                color_loc(i / 2)
            } else {
                resolve_loc(i / 2)
            };
            entries.push(oe(location, identity));
        }
        // Every third trial forces a duplicate pair so the random walk hits
        // the SubresourceOverlap path often enough to matter.
        if trial % 3 == 0 {
            entries[1].identity = entries[0].identity;
        }

        let expected = overlap_model(&entries);
        let actual = validate_attachment_overlaps(&entries);
        assert_eq!(
            actual, expected,
            "trial {trial}: entries = {entries:?}"
        );
        comparisons += 1;
        match &actual {
            Ok(()) => {}
            Err(SubresourceOverlapError::SubresourceOverlap { .. }) => overlaps += 1,
            Err(SubresourceOverlapError::InvalidIdentity { .. }) => invalids += 1,
        }
        // The model must really hit all three outcome kinds.
        let _ = model_location_index(color_loc(0));
    }
    assert_eq!(comparisons, 1500);
    assert!(overlaps > 30, "random model should hit overlaps: {overlaps}");
    assert!(invalids > 30, "random model should hit invalid identities: {invalids}");
}
