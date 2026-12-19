//! Host-independent render-pipeline resource-count limits.
//!
//! Ports the two remaining pure resource-count checks of
//! `Device::create_render_pipeline_or_error_inner` in
//! `wgpu-core/src/device/resource.rs` (pinned commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`, lines ~5274-5306):
//!
//! ```text
//! if let RenderPipelineVertexProcessor::Vertex(ref vertex) = desc.vertex {
//!     let bind_groups_plus_vertex_buffers =
//!         u32::try_from(pipeline_layout.bind_group_layouts.len() + vertex.buffers.len()).unwrap();
//!     if bind_groups_plus_vertex_buffers > limits.max_bind_groups_plus_vertex_buffers {
//!         return Err(RenderError::TooManyBindGroupsPlusVertexBuffers { given, limit });
//!     }
//!
//!     let given = pipeline_layout.buffers_and_acceleration_structures_in_vertex_stage
//!         .saturating_add(vertex.buffers.len() as u32);
//!     if !instance_flags.contains(InstanceFlags::STRICT_WEBGPU_COMPLIANCE) {
//!         let limit = limits.max_buffers_and_acceleration_structures_per_shader_stage;
//!         if given > limit {
//!             return Err(RenderError::TooManyBuffersAndAccelerationStructuresInVertexStage { given, limit });
//!         }
//!     }
//! }
//! ```
//!
//! # Checks and order
//!
//! Both checks run only for a standard vertex-shader pipeline. Upstream guards
//! them with `if let RenderPipelineVertexProcessor::Vertex(ref vertex)`; a
//! mesh-shader pipeline skips both, which [`PipelineVertexProcessor::Mesh`]
//! models in [`validate_render_pipeline_resource_limits`].
//!
//! For [`PipelineVertexProcessor::Vertex`], in upstream order:
//!
//! 1. `bind_groups_plus_vertex_buffers =
//!    pipeline_layout.bind_group_layouts.len() + vertex.buffers.len()`; when it
//!    exceeds `limits.max_bind_groups_plus_vertex_buffers` →
//!    [`PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers`]
//!    `{ given, limit }`. Equality is allowed.
//! 2. `given = pipeline_layout.buffers_and_acceleration_structures_in_vertex_stage
//!    + vertex.buffers.len()` (saturating `u32` addition); **unless**
//!    `strict_webgpu_compliance` is set, `given >
//!    limits.max_buffers_and_acceleration_structures_per_shader_stage` →
//!    [`PipelineLimitsError::TooManyBuffersAndAccelerationStructuresInVertexStage`]
//!    `{ given, limit }`. Equality is allowed.
//!
//! `strict_webgpu_compliance` models upstream
//! `InstanceFlags::STRICT_WEBGPU_COMPLIANCE`. It skips only the second check:
//! the first one (`max_bind_groups_plus_vertex_buffers`) still runs when strict
//! compliance is enabled, exactly as upstream.
//!
//! # Count inputs
//!
//! * `pipeline_layout` is a [`PipelineLayoutInfo`] produced by
//!   [`crate::pipeline_layout::validate_pipeline_layout`] (or built by the
//!   caller). Its `bind_group_layouts` vector is upstream's filtered
//!   `PipelineLayout::bind_group_layouts`: one slot per descriptor slot, with
//!   `None` for both absent and empty layouts. Its length therefore equals
//!   `desc.bind_group_layouts.len()` and counts `None`/empty slots, matching
//!   upstream's `.len()`.
//! * `vertex_buffer_count` is `vertex.buffers.len()` from the pipeline
//!   descriptor. As upstream's `vertex.buffers` is `Cow<[Option<VertexBufferLayout>]>`,
//!   this counts **every** slot, including unused `None` slots.
//!   The port takes it as `u32`; for a pipeline that reached this point
//!   upstream's earlier `TooManyVertexBuffers` check
//!   (`vertex.buffers.len() <= limits.max_vertex_buffers`, a `u32`) guarantees
//!   that `vertex.buffers.len()` fits in `u32`.
//! * `pipeline_layout.buffers_and_acceleration_structures_in_vertex_stage` is
//!   computed by [`crate::pipeline_layout`] from the merged
//!   [`crate::bind_group::BindingTypeMaxCountValidator`]: vertex-stage uniform
//!   buffers + storage buffers + acceleration structures. This module only
//!   adds the vertex-buffer count to that stored value.
//!
//! # Other pipeline-creation count limits (handled elsewhere)
//!
//! These are the resource-count checks from the same upstream function that
//! are already ported by other modules; they are not duplicated here:
//!
//! | Upstream check | Module |
//! |---|---|
//! | `TooManyVertexBuffers`, `TooManyVertexAttributes`, `VertexAttributeLocationTooLarge`, `VertexStrideTooLarge`, `VertexAttributeStrideTooLarge` | [`crate::vertex`] |
//! | `max_color_attachments` (`ColorAttachmentError::TooMany`), `max_color_attachment_bytes_per_sample` | [`crate::pipeline`] |
//! | `max_bind_groups` (`TooManyGroups`), merged per-stage binding counts (`TooManyBindings`), `max_immediate_size` | [`crate::pipeline_layout`] |
//! | per-bind-group binding counts, binding-array limits | [`crate::bind_group`] |
//!
//! Shader-interface count limits evaluated during shader-module validation
//! (`max_inter_stage_shader_variables`, mesh output vertex/primitive/layer
//! limits, `max_task_payload_size`, invocation-dimension limits enforced with
//! `WorkgroupSizeCheck` in `validation.rs`) are not modelled here: they need
//! shader-interface metadata, not the pipeline layout and vertex-buffer count.
//! The pure `WorkgroupSizeCheck` helper itself lives in [`crate::command`],
//! where the mesh/task draw path uses it.
//!
//! # Omitted upstream work
//!
//! * resource validity, `same_device`, error scopes and `CreatePipelineError`
//!   wrappers (the port flattens the two `RenderError` variants into
//!   [`PipelineLimitsError`]);
//! * shader compilation, validation and stage-interface checks;
//! * derived pipeline layouts, late-sized buffer groups, HAL pipeline creation
//!   and the pipeline cache;
//! * all feature/downlevel/format checks.
//!
//! # Port adaptations
//!
//! * Upstream computes `bind_groups_plus_vertex_buffers` with
//!   `u32::try_from(len + len).unwrap()`. A realistic pipeline cannot make the
//!   two counts sum above `u32::MAX` (earlier `max_bind_groups` and
//!   `max_vertex_buffers` checks bound them, and a `Vec` that long cannot be
//!   allocated), but a synthetic call can, and upstream would panic. The port
//!   sums in `u64` and saturates the reported `given` at `u32::MAX` (the same
//!   `unwrap_or(u32::MAX)` totalization used elsewhere in the port), so it
//!   returns an `Err` instead of aborting. For any sum that fits in `u32` the
//!   result is identical to upstream. For a synthetic overflow with a
//!   `u32::MAX` limit, the saturated `given` equals the limit and the call
//!   passes (upstream would have aborted); with any lower limit it errors with
//!   `given: u32::MAX`.
//! * The second `given` uses `saturating_add`, exactly like upstream.
//! * Upstream reads `InstanceFlags::STRICT_WEBGPU_COMPLIANCE` from the device
//!   instance flags; the port takes `strict_webgpu_compliance: bool` in
//!   [`PipelineLimitsContext`].
//! * The port returns [`PipelineResourceCounts`] with the two computed `given`
//!   values on success (upstream discards them).
//! * The port guards the checks with the [`PipelineVertexProcessor`] enum
//!   instead of reading a `RenderPipelineVertexProcessor` value.

use crate::limits::Limits;
use crate::pipeline_layout::PipelineLayoutInfo;

/// Device inputs for the pipeline resource-count checks.
///
/// `limits` supplies `max_bind_groups_plus_vertex_buffers` and
/// `max_buffers_and_acceleration_structures_per_shader_stage`.
/// `strict_webgpu_compliance` is the port stand-in for upstream
/// `InstanceFlags::STRICT_WEBGPU_COMPLIANCE`; when `true`, the
/// vertex-stage buffers-and-acceleration-structures check is skipped (the
/// bind-groups-plus-vertex-buffers check still runs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineLimitsContext {
    /// Device limits. Read: `max_bind_groups_plus_vertex_buffers` and
    /// `max_buffers_and_acceleration_structures_per_shader_stage`.
    pub limits: Limits,
    /// Port stand-in for upstream
    /// `InstanceFlags::STRICT_WEBGPU_COMPLIANCE`: skip the second check when
    /// `true`.
    pub strict_webgpu_compliance: bool,
}

impl PipelineLimitsContext {
    /// Context with the given limits and strict WebGPU compliance off
    /// (upstream `InstanceFlags::default()`).
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            strict_webgpu_compliance: false,
        }
    }

    /// Set whether upstream `STRICT_WEBGPU_COMPLIANCE` is enabled.
    pub fn with_strict_webgpu_compliance(mut self, strict_webgpu_compliance: bool) -> Self {
        self.strict_webgpu_compliance = strict_webgpu_compliance;
        self
    }
}

impl Default for PipelineLimitsContext {
    /// `Limits::defaults()` with strict WebGPU compliance off.
    fn default() -> Self {
        Self::new(Limits::defaults())
    }
}

/// The vertex processor of a general render pipeline, narrowed to what the
/// resource-count checks read.
///
/// Upstream `wgpu_core::pipeline::RenderPipelineVertexProcessor`
/// (`pipeline.rs` ~890-895) is `Vertex(VertexState)` or
/// `Mesh(Option<TaskState>, MeshState)`. The two checks ported here sit inside
/// `if let RenderPipelineVertexProcessor::Vertex(ref vertex)`, so a mesh
/// pipeline skips both. This enum models that branch without the shader state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineVertexProcessor {
    /// Standard vertex-shader pipeline. `vertex_buffer_count` is
    /// `vertex.buffers.len()`, including unused (`None`) slots.
    Vertex {
        /// Number of `vertex.buffers` entries, including `None` slots.
        vertex_buffer_count: u32,
    },
    /// Mesh-shader pipeline (with or without a task shader). Upstream evaluates
    /// neither check for this branch.
    Mesh,
}

/// Computed counts of a successful
/// [`validate_vertex_pipeline_resource_limits`] call.
///
/// These are the two `given` values upstream computes inline; returning them
/// makes the saturation/boundary behaviour observable. For a mesh pipeline
/// [`validate_render_pipeline_resource_limits`] returns `Ok(None)` instead of
/// this struct because upstream does not compute either value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineResourceCounts {
    /// `pipeline_layout.bind_group_layouts.len() + vertex_buffer_count`.
    pub bind_groups_plus_vertex_buffers: u32,
    /// `pipeline_layout.buffers_and_acceleration_structures_in_vertex_stage
    /// .saturating_add(vertex_buffer_count)`.
    pub buffers_and_acceleration_structures_in_vertex_stage: u32,
}

/// An error from the pipeline resource-count checks.
///
/// Mirrors the validation-relevant variants of upstream
/// `wgpu_core::pipeline::RenderError` (`pipeline.rs` ~1124-1126), flattened
/// out of `CreatePipelineError::Render`. Variant order matches upstream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineLimitsError {
    /// `bind_groups_plus_vertex_buffers` exceeds
    /// `limits.max_bind_groups_plus_vertex_buffers`.
    ///
    /// Upstream message: "The number of bind groups + vertex buffers {given}
    /// exceeds the limit {limit}".
    TooManyBindGroupsPlusVertexBuffers {
        /// `pipeline_layout.bind_group_layouts.len() + vertex.buffers.len()`.
        given: u32,
        /// `limits.max_bind_groups_plus_vertex_buffers`.
        limit: u32,
    },
    /// Vertex-stage buffers and acceleration structures plus vertex buffers
    /// exceed `limits.max_buffers_and_acceleration_structures_per_shader_stage`
    /// (only when strict WebGPU compliance is off).
    ///
    /// Upstream message: "The number of vertex-stage buffers and acceleration
    /// structures {given} exceeds the limit {limit}".
    TooManyBuffersAndAccelerationStructuresInVertexStage {
        /// `buffers_and_acceleration_structures_in_vertex_stage +
        /// vertex.buffers.len()` (saturating).
        given: u32,
        /// `limits.max_buffers_and_acceleration_structures_per_shader_stage`.
        limit: u32,
    },
}

/// Validate the two vertex-pipeline resource-count limits of upstream
/// `Device::create_render_pipeline_or_error_inner` (~5274-5306).
///
/// Upstream order (equality is allowed at both bounds):
///
/// 1. `pipeline_layout.bind_group_layouts.len() + vertex_buffer_count >
///    limits.max_bind_groups_plus_vertex_buffers` →
///    [`PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers`].
/// 2. Unless `ctx.strict_webgpu_compliance`:
///    `pipeline_layout.buffers_and_acceleration_structures_in_vertex_stage
///    .saturating_add(vertex_buffer_count) >
///    limits.max_buffers_and_acceleration_structures_per_shader_stage` →
///    [`PipelineLimitsError::TooManyBuffersAndAccelerationStructuresInVertexStage`].
///
/// This is the `RenderPipelineVertexProcessor::Vertex` branch only. For a
/// mesh-shader pipeline call
/// [`validate_render_pipeline_resource_limits`] with
/// [`PipelineVertexProcessor::Mesh`] instead: upstream skips both checks for
/// mesh pipelines. `vertex_buffer_count` counts every `vertex.buffers` slot,
/// including `None`; `pipeline_layout.bind_group_layouts.len()` counts every
/// descriptor slot, including `None` and empty layouts.
///
/// # Examples
///
/// ```ignore
/// let layout = validate_pipeline_layout(&layout_desc, &layout_ctx)?;
/// let ctx = PipelineLimitsContext::new(limits);
/// let counts = validate_vertex_pipeline_resource_limits(&layout, vertex_buffer_count, &ctx)?;
/// ```
pub fn validate_vertex_pipeline_resource_limits(
    pipeline_layout: &PipelineLayoutInfo,
    vertex_buffer_count: u32,
    ctx: &PipelineLimitsContext,
) -> Result<PipelineResourceCounts, PipelineLimitsError> {
    // 1. bind group layout slots + vertex buffers, then compare to the
    //    combined limit. Upstream: `u32::try_from(len + len).unwrap()`.
    let bind_group_count = pipeline_layout.bind_group_layouts.len() as u64;
    let unclamped = bind_group_count.saturating_add(u64::from(vertex_buffer_count));
    let bind_groups_plus_vertex_buffers = if unclamped > u64::from(u32::MAX) {
        u32::MAX
    } else {
        unclamped as u32
    };
    let bind_groups_limit = ctx.limits.max_bind_groups_plus_vertex_buffers;
    if bind_groups_plus_vertex_buffers > bind_groups_limit {
        return Err(PipelineLimitsError::TooManyBindGroupsPlusVertexBuffers {
            given: bind_groups_plus_vertex_buffers,
            limit: bind_groups_limit,
        });
    }

    // 2. vertex-stage buffers + acceleration structures, saturated-add the
    //    vertex buffers, and check unless strict WebGPU compliance is enabled.
    let buffers_and_acceleration_structures_in_vertex_stage = pipeline_layout
        .buffers_and_acceleration_structures_in_vertex_stage
        .saturating_add(vertex_buffer_count);
    if !ctx.strict_webgpu_compliance {
        let limit = ctx
            .limits
            .max_buffers_and_acceleration_structures_per_shader_stage;
        if buffers_and_acceleration_structures_in_vertex_stage > limit {
            return Err(
                PipelineLimitsError::TooManyBuffersAndAccelerationStructuresInVertexStage {
                    given: buffers_and_acceleration_structures_in_vertex_stage,
                    limit,
                },
            );
        }
    }

    Ok(PipelineResourceCounts {
        bind_groups_plus_vertex_buffers,
        buffers_and_acceleration_structures_in_vertex_stage,
    })
}

/// Validate a general render pipeline's resource-count limits, dispatching on
/// the vertex processor exactly like upstream's
/// `if let RenderPipelineVertexProcessor::Vertex(ref vertex)` guard.
///
/// * [`PipelineVertexProcessor::Vertex`] →
///   [`validate_vertex_pipeline_resource_limits`] and `Ok(Some(counts))`.
/// * [`PipelineVertexProcessor::Mesh`] → upstream evaluates neither check, so
///   this returns `Ok(None)` without reading either limit. (A mesh pipeline is
///   still subject to the pipeline-layout and bind-group count limits checked
///   when the layout is created; those live in [`crate::pipeline_layout`].)
pub fn validate_render_pipeline_resource_limits(
    pipeline_layout: &PipelineLayoutInfo,
    vertex_processor: PipelineVertexProcessor,
    ctx: &PipelineLimitsContext,
) -> Result<Option<PipelineResourceCounts>, PipelineLimitsError> {
    match vertex_processor {
        PipelineVertexProcessor::Mesh => Ok(None),
        PipelineVertexProcessor::Vertex {
            vertex_buffer_count,
        } => match validate_vertex_pipeline_resource_limits(
            pipeline_layout,
            vertex_buffer_count,
            ctx,
        ) {
            Ok(counts) => Ok(Some(counts)),
            Err(error) => Err(error),
        },
    }
}
