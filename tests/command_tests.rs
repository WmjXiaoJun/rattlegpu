//! Upstream-derived tests for host-independent command-state validation.
//!
//! Expected values are hand-written from the pinned upstream snapshot (commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`):
//!
//! * `wgpu-core/src/command/render.rs`: `set_index_buffer` (~2814-2868),
//!   `set_vertex_buffer` (~2870-2907), `draw` (~3065-3099), `draw_indexed`
//!   (~3101-3149), `draw_mesh_tasks` (~3151-3199),
//!   `multi_draw_indirect` (~3201-3395),
//!   `multi_draw_indirect_count` (~3397-3537), `IndexState` (~409-429),
//!   `VertexLimits` (~431-545), `get_src_stride_of_indirect_args`
//!   (~4560-4568);
//! * `wgpu-core/src/command/draw.rs`: `validate_mesh_draw_multiview`
//!   (~176-197) and `DrawError::MeshPipelineMultiviewLimitsViolated`
//!   (~80-86);
//! * `wgpu-core/src/validation.rs`: `InvalidWorkgroupSizeError`
//!   (~2311-2330) and `WorkgroupSizeCheck`
//!   (~2332-2379);
//! * `wgpu-core/src/command/compute.rs`: `dispatch_workgroups` (~944-972),
//!   `dispatch_workgroups_indirect` (~974-1060);
//! * `wgpu-core/src/resource.rs`: `Buffer::check_usage` (~658-671) and
//!   `Buffer::resolve_binding_size` / `resolve_vertex_or_index_binding_range`
//!   (~712-778);
//! * `wgpu-core/src/binding_model.rs`: `BindingError` (~117-148);
//! * `wgpu-types/src/render.rs`: `DrawIndirectArgs` (16 bytes),
//!   `DrawIndexedIndirectArgs` (20 bytes), `DispatchIndirectArgs` (12 bytes),
//!   `IndexFormat::byte_size` (2 / 4); `wgpu-types/src/lib.rs`:
//!   `VERTEX_ALIGNMENT = 4`.
//!
//! The first test compares the hard-coded argument sizes and index-format
//! widths against the `wgpu-types` 31.0.1 dev-dependency. The remaining tests
//! use only this crate's types. Ordering tests deliberately break several
//! rules at once and assert which error upstream reports first: usage before
//! alignment, slot before usage, alignment before range, vertex before
//! instance before base-vertex, index before instance before base-vertex, and
//! flag/usage/alignment/overrun before count-buffer bounds.

use std::mem::size_of;

use wgpu_rattle::command::{
    get_src_stride_of_indirect_args, resolve_vertex_or_index_binding_range,
    validate_dispatch_workgroups, validate_dispatch_workgroups_indirect, validate_draw,
    validate_draw_indexed, validate_draw_indexed_indirect, validate_draw_indirect,
    validate_draw_mesh_tasks, validate_draw_mesh_tasks_indirect, validate_indirect_draw,
    validate_indirect_draw_count, validate_mesh_draw_multiview,
    validate_multi_draw_indexed_indirect, validate_multi_draw_indexed_indirect_count,
    validate_multi_draw_indirect, validate_multi_draw_indirect_count,
    validate_multi_draw_mesh_tasks_indirect, validate_multi_draw_mesh_tasks_indirect_count,
    validate_set_index_buffer, validate_set_vertex_buffer, BufferMetadata, BufferRange,
    CommandCapability, CommandStateCapabilities, CommandStateContext, CommandStateError,
    DrawCommandFamily, IndexBufferBinding, IndexFormat, IndexState, IndirectDrawCountInfo,
    IndirectDrawInfo, InvalidWorkgroupSizeError, VertexBufferBinding, VertexLimits, VertexStep,
    VertexStepMode, WorkgroupSizeCheck, DISPATCH_INDIRECT_ARGS_SIZE,
    DRAW_INDEXED_INDIRECT_ARGS_SIZE, DRAW_INDIRECT_ARGS_SIZE,
    DRAW_MESH_TASKS_INDIRECT_ARGS_SIZE, INDIRECT_COUNT_BYTES, INDIRECT_OFFSET_ALIGNMENT,
    VERTEX_ALIGNMENT,
};
use wgpu_rattle::flags::{BufferUsages, DownlevelFlags, Features};
use wgpu_rattle::limits::Limits;

// ===========================================================================
// Helpers
// ===========================================================================

/// Default device context: WebGPU default limits, no features/downlevel,
/// no port-local capabilities.
fn base_ctx() -> CommandStateContext {
    CommandStateContext::default()
}

/// Context with `INDIRECT_EXECUTION` but no port-local capabilities.
fn indirect_ctx() -> CommandStateContext {
    let mut ctx = CommandStateContext::default();
    ctx.downlevel = DownlevelFlags::INDIRECT_EXECUTION;
    ctx
}

/// Context with `INDIRECT_EXECUTION` and both port-local capabilities
/// (`MULTI_DRAW_INDIRECT_COUNT` and `BASE_VERTEX`).
fn full_ctx() -> CommandStateContext {
    let mut ctx = CommandStateContext::default();
    ctx.downlevel = DownlevelFlags::INDIRECT_EXECUTION;
    ctx.capabilities = CommandStateCapabilities::all();
    ctx
}

/// Context whose `max_vertex_buffers` is `max`.
fn ctx_with_max_vertex_buffers(max: u32) -> CommandStateContext {
    let mut limits = Limits::defaults();
    limits.max_vertex_buffers = max;
    let mut ctx = CommandStateContext::default();
    ctx.limits = limits;
    ctx
}

/// Context whose `max_compute_workgroups_per_dimension` is `limit`.
fn ctx_with_workgroup_limit(limit: u32) -> CommandStateContext {
    let mut limits = Limits::defaults();
    limits.max_compute_workgroups_per_dimension = limit;
    let mut ctx = CommandStateContext::default();
    ctx.limits = limits;
    ctx
}

fn vbuf(size: u64) -> BufferMetadata {
    BufferMetadata::new(size, BufferUsages::VERTEX)
}

fn ibuf(size: u64) -> BufferMetadata {
    BufferMetadata::new(size, BufferUsages::INDEX)
}

fn indirect_buf(size: u64) -> BufferMetadata {
    BufferMetadata::new(size, BufferUsages::INDIRECT)
}

fn count_buf(size: u64) -> BufferMetadata {
    BufferMetadata::new(size, BufferUsages::INDIRECT)
}

fn vertex_step(stride: u64, last_stride: u64) -> VertexStep {
    VertexStep {
        stride,
        last_stride,
        mode: VertexStepMode::Vertex,
    }
}

fn instance_step(stride: u64, last_stride: u64) -> VertexStep {
    VertexStep {
        stride,
        last_stride,
        mode: VertexStepMode::Instance,
    }
}

fn vertex_limits(
    vertex_limit: u64,
    vertex_limit_slot: u32,
    instance_limit: u64,
    instance_limit_slot: u32,
) -> VertexLimits {
    VertexLimits {
        vertex_limit,
        vertex_limit_slot,
        instance_limit,
        instance_limit_slot,
    }
}

fn index_state(limit: u64) -> IndexState {
    IndexState {
        buffer_format: Some(IndexFormat::Uint16),
        limit,
    }
}

/// Context with the upstream recommended mesh-shader limits
/// (`max_task_workgroups_per_dimension = 65535`,
/// `max_task_workgroup_total_count = 1 << 22`,
/// `max_mesh_workgroups_per_dimension = 1024`,
/// `max_mesh_workgroup_total_count = 1024`), no downlevel flags and no
/// port-local capabilities.
fn mesh_ctx() -> CommandStateContext {
    let mut ctx = CommandStateContext::default();
    ctx.limits = Limits::defaults().using_recommended_minimum_mesh_shader_values();
    ctx
}

/// `mesh_ctx` plus `INDIRECT_EXECUTION` (still no port-local capabilities).
fn mesh_indirect_ctx() -> CommandStateContext {
    let mut ctx = mesh_ctx();
    ctx.downlevel = DownlevelFlags::INDIRECT_EXECUTION;
    ctx
}

/// `mesh_indirect_ctx` plus every port-local capability.
fn mesh_full_ctx() -> CommandStateContext {
    let mut ctx = mesh_indirect_ctx();
    ctx.capabilities = CommandStateCapabilities::all();
    ctx
}

/// Context whose task or mesh workgroup limits are `(per_dimension, total)`;
/// all other limits are defaults.
fn ctx_with_mesh_workgroup_limits(
    task_shader: bool,
    per_dimension: u32,
    total: u32,
) -> CommandStateContext {
    let mut limits = Limits::defaults();
    if task_shader {
        limits.max_task_workgroups_per_dimension = per_dimension;
        limits.max_task_workgroup_total_count = total;
    } else {
        limits.max_mesh_workgroups_per_dimension = per_dimension;
        limits.max_mesh_workgroup_total_count = total;
    }
    let mut ctx = CommandStateContext::default();
    ctx.limits = limits;
    ctx
}

/// Context with `max_mesh_multiview_view_count = max_multiviews`, optionally
/// enabling `Features::EXPERIMENTAL_MESH_SHADER_MULTIVIEW`.
fn ctx_with_mesh_multiview(max_multiviews: u32, feature: bool) -> CommandStateContext {
    let mut ctx = CommandStateContext::default();
    ctx.limits.max_mesh_multiview_view_count = max_multiviews;
    ctx.capabilities.experimental_mesh_shader_multiview = feature;
    ctx
}

/// The `InvalidWorkgroupSizeError::LimitExceeded` error that a mesh/task draw
/// lookup produces for `dimensions` against a uniform per-dimension limit
/// `per_dimension` and a total limit `total_limit`, with the fixed upstream
/// description strings.
fn mesh_limit_exceeded(
    dimensions: [u32; 3],
    per_dimension: u32,
    total: u32,
    total_limit: u32,
) -> CommandStateError {
    CommandStateError::InvalidWorkgroupSize(InvalidWorkgroupSizeError::LimitExceeded {
        dimensions,
        per_dimension_limits: [per_dimension, per_dimension, per_dimension],
        per_dimension_limits_desc: "max_task_mesh_workgroups_per_dimension",
        total,
        total_limit,
        total_limit_desc: "max_task_mesh_workgroup_total_count",
    })
}

/// Run a `WorkgroupSizeCheck` with the supplied limits and placeholder
/// descriptions; used to test the helper's arithmetic independently from
/// `validate_draw_mesh_tasks`.
fn workgroup_check(
    dimensions: [u32; 3],
    per_dimension_limits: [u32; 3],
    total_limit: u32,
) -> Result<u32, InvalidWorkgroupSizeError> {
    WorkgroupSizeCheck {
        dimensions,
        per_dimension_limits,
        per_dimension_limits_desc: "per_dimension_limits_desc",
        total_limit,
        total_limit_desc: "total_limit_desc",
    }
    .check_and_compute_total_invocations()
}

// ===========================================================================
// Constants and wgpu-types oracle
// ===========================================================================

#[test]
fn constants_and_arg_sizes_match_wgpu_types() {
    assert_eq!(DRAW_INDIRECT_ARGS_SIZE, 16);
    assert_eq!(DRAW_INDEXED_INDIRECT_ARGS_SIZE, 20);
    assert_eq!(DISPATCH_INDIRECT_ARGS_SIZE, 12);
    assert_eq!(DRAW_MESH_TASKS_INDIRECT_ARGS_SIZE, 12);
    assert_eq!(INDIRECT_OFFSET_ALIGNMENT, 4);
    assert_eq!(INDIRECT_COUNT_BYTES, 4);
    assert_eq!(VERTEX_ALIGNMENT, 4);

    // Differential oracle: the hard-coded sizes must equal the layout of the
    // upstream argument structs re-exported by wgpu-types 31.0.1.
    assert_eq!(
        DRAW_INDIRECT_ARGS_SIZE,
        size_of::<wgpu_types::DrawIndirectArgs>() as u64
    );
    assert_eq!(
        DRAW_INDEXED_INDIRECT_ARGS_SIZE,
        size_of::<wgpu_types::DrawIndexedIndirectArgs>() as u64
    );
    assert_eq!(
        DISPATCH_INDIRECT_ARGS_SIZE,
        size_of::<wgpu_types::DispatchIndirectArgs>() as u64
    );
    // Upstream `get_src_stride_of_indirect_args(DrawMeshTasks)` is
    // `size_of::<wgt::DispatchIndirectArgs>()`, so the mesh-task stride is 12.
    assert_eq!(
        DRAW_MESH_TASKS_INDIRECT_ARGS_SIZE,
        size_of::<wgpu_types::DispatchIndirectArgs>() as u64
    );

    assert_eq!(VERTEX_ALIGNMENT, wgpu_types::VERTEX_ALIGNMENT);
    assert_eq!(
        IndexFormat::Uint16.byte_size(),
        wgpu_types::IndexFormat::Uint16.byte_size()
    );
    assert_eq!(
        IndexFormat::Uint32.byte_size(),
        wgpu_types::IndexFormat::Uint32.byte_size()
    );

    assert_eq!(get_src_stride_of_indirect_args(DrawCommandFamily::Draw), 16);
    assert_eq!(
        get_src_stride_of_indirect_args(DrawCommandFamily::DrawIndexed),
        20
    );
    assert_eq!(get_src_stride_of_indirect_args(DrawCommandFamily::Draw), DRAW_INDIRECT_ARGS_SIZE);
    assert_eq!(
        get_src_stride_of_indirect_args(DrawCommandFamily::DrawIndexed),
        DRAW_INDEXED_INDIRECT_ARGS_SIZE
    );
    assert_eq!(
        get_src_stride_of_indirect_args(DrawCommandFamily::DrawMeshTasks),
        12
    );
    assert_eq!(
        get_src_stride_of_indirect_args(DrawCommandFamily::DrawMeshTasks),
        DRAW_MESH_TASKS_INDIRECT_ARGS_SIZE
    );
    assert_eq!(
        get_src_stride_of_indirect_args(DrawCommandFamily::DrawMeshTasks),
        size_of::<wgpu_types::DispatchIndirectArgs>() as u64
    );
}

#[test]
fn context_defaults_and_capability_helpers() {
    let ctx = CommandStateContext::default();
    assert_eq!(ctx.limits.max_vertex_buffers, 8);
    assert_eq!(ctx.limits.max_compute_workgroups_per_dimension, 65535);
    assert_eq!(ctx.features, Features::empty());
    assert_eq!(ctx.downlevel, DownlevelFlags::empty());
    assert_eq!(ctx.capabilities, CommandStateCapabilities::empty());
    assert_eq!(ctx.capabilities, CommandStateCapabilities::default());
    assert!(!ctx
        .capabilities
        .allows(CommandCapability::MultiDrawIndirectCount));
    assert!(!ctx.capabilities.allows(CommandCapability::BaseVertex));
    assert!(!ctx
        .capabilities
        .allows(CommandCapability::ExperimentalMeshShaderMultiview));
    assert!(!ctx.capabilities.experimental_mesh_shader_multiview);

    let caps = CommandStateCapabilities::all();
    assert!(caps.allows(CommandCapability::MultiDrawIndirectCount));
    assert!(caps.allows(CommandCapability::BaseVertex));
    assert!(caps.allows(CommandCapability::ExperimentalMeshShaderMultiview));
    assert!(caps.experimental_mesh_shader_multiview);

    let mut one = CommandStateCapabilities::empty();
    one.experimental_mesh_shader_multiview = true;
    assert!(one.allows(CommandCapability::ExperimentalMeshShaderMultiview));
    assert!(!one.allows(CommandCapability::BaseVertex));

    let ctx = CommandStateContext::new(
        Limits::defaults(),
        Features::empty(),
        DownlevelFlags::INDIRECT_EXECUTION,
    )
    .with_capabilities(CommandStateCapabilities::all());
    assert_eq!(ctx.downlevel, DownlevelFlags::INDIRECT_EXECUTION);
    assert_eq!(ctx.capabilities, CommandStateCapabilities::all());
}

#[test]
fn buffer_range_and_metadata_helpers() {
    let range = BufferRange::new(4, 12);
    assert_eq!(range.size(), 8);
    assert!(!range.is_empty());
    assert_eq!(BufferRange::default(), BufferRange::new(0, 0));
    assert!(BufferRange::new(7, 7).is_empty());
    // Caller-built reversed ranges saturate in `size` instead of underflowing.
    assert_eq!(BufferRange::new(12, 4).size(), 0);
    assert!(!BufferRange::new(12, 4).is_empty());

    let both_usages = BufferUsages::VERTEX.union(BufferUsages::COPY_DST);
    let b = BufferMetadata::new(16, both_usages);
    assert_eq!(b.size, 16);
    assert_eq!(b.usage, both_usages);
    assert_eq!(b.check_usage(BufferUsages::VERTEX), Ok(()));
    assert_eq!(
        b.check_usage(BufferUsages::INDEX),
        Err(CommandStateError::MissingBufferUsage {
            actual: both_usages,
            expected: BufferUsages::INDEX,
        })
    );

    let binding = VertexBufferBinding {
        slot: 3,
        range: BufferRange::new(4, 20),
    };
    assert_eq!(binding.size(), 16);
}

// ===========================================================================
// resolve_vertex_or_index_binding_range
// ===========================================================================

#[test]
fn range_resolution_explicit_sizes() {
    assert_eq!(
        resolve_vertex_or_index_binding_range(32, 0, Some(16)),
        Ok(BufferRange::new(0, 16))
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(32, 4, Some(28)),
        Ok(BufferRange::new(4, 32))
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(32, 8, Some(24)),
        Ok(BufferRange::new(8, 32))
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(32, 4, Some(29)),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: 4,
            binding_size: 29,
            buffer_size: 32,
        })
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(32, 0, Some(33)),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: 0,
            binding_size: 33,
            buffer_size: 32,
        })
    );
    // `offset > buffer_size` with an explicit (even zero) size takes the
    // explicit-size branch, so it reports BindingRangeTooLarge, not
    // BindingOffsetTooLarge.
    assert_eq!(
        resolve_vertex_or_index_binding_range(32, 32, Some(1)),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: 32,
            binding_size: 1,
            buffer_size: 32,
        })
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(32, 36, Some(0)),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: 36,
            binding_size: 0,
            buffer_size: 32,
        })
    );
    // `offset + size` overflow is reported as BindingRangeTooLarge too
    // (upstream `checked_add` returns None -> same error).
    assert_eq!(
        resolve_vertex_or_index_binding_range(u64::MAX, u64::MAX, Some(1)),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: u64::MAX,
            binding_size: 1,
            buffer_size: u64::MAX,
        })
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(u64::MAX, u64::MAX - 3, Some(4)),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: u64::MAX - 3,
            binding_size: 4,
            buffer_size: u64::MAX,
        })
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(u64::MAX, u64::MAX - 3, Some(3)),
        Ok(BufferRange::new(u64::MAX - 3, u64::MAX))
    );
}

#[test]
fn range_resolution_implicit_sizes() {
    assert_eq!(
        resolve_vertex_or_index_binding_range(32, 0, None),
        Ok(BufferRange::new(0, 32))
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(32, 4, None),
        Ok(BufferRange::new(4, 32))
    );
    // offset == buffer_size is a zero-size binding: relocated to the aligned
    // end of the buffer (32 is already 4-aligned).
    assert_eq!(
        resolve_vertex_or_index_binding_range(32, 32, None),
        Ok(BufferRange::new(32, 32))
    );
    // Non-4-aligned buffer size: the zero-size target rounds up.
    assert_eq!(
        resolve_vertex_or_index_binding_range(10, 10, None),
        Ok(BufferRange::new(12, 12))
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(10, 8, None),
        Ok(BufferRange::new(8, 10))
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(10, 11, None),
        Err(CommandStateError::BindingOffsetTooLarge {
            offset: 11,
            buffer_size: 10,
        })
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(10, u64::MAX, None),
        Err(CommandStateError::BindingOffsetTooLarge {
            offset: u64::MAX,
            buffer_size: 10,
        })
    );
    // offset == buffer_size == u64::MAX resolves to a zero-size range. The
    // port's saturating align_to yields u64::MAX - 3 (upstream would overflow
    // its byte addition in debug builds; this case is unreachable for real
    // buffers).
    assert_eq!(
        resolve_vertex_or_index_binding_range(u64::MAX, u64::MAX, None),
        Ok(BufferRange::new(u64::MAX - 3, u64::MAX - 3))
    );
}

#[test]
fn range_resolution_zero_size_relocation() {
    // `Some(0)` at any in-bounds offset resolves to align_to(size, 4)..same.
    assert_eq!(
        resolve_vertex_or_index_binding_range(10, 0, Some(0)),
        Ok(BufferRange::new(12, 12))
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(10, 4, Some(0)),
        Ok(BufferRange::new(12, 12))
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(10, 8, Some(0)),
        Ok(BufferRange::new(12, 12))
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(10, 10, Some(0)),
        Ok(BufferRange::new(12, 12))
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(4, 4, Some(0)),
        Ok(BufferRange::new(4, 4))
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(0, 0, Some(0)),
        Ok(BufferRange::new(0, 0))
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(11, 0, Some(0)),
        Ok(BufferRange::new(12, 12))
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(10, 12, Some(0)),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: 12,
            binding_size: 0,
            buffer_size: 10,
        })
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(0, 1, Some(0)),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: 1,
            binding_size: 0,
            buffer_size: 0,
        })
    );
    assert_eq!(
        resolve_vertex_or_index_binding_range(u64::MAX, u64::MAX, Some(0)),
        Ok(BufferRange::new(u64::MAX - 3, u64::MAX - 3))
    );
}

// ===========================================================================
// set_index_buffer (validate_set_index_buffer)
// ===========================================================================

#[test]
fn set_index_buffer_accepts_valid_uint16_and_uint32_bindings() {
    assert_eq!(
        validate_set_index_buffer(&ibuf(32), IndexFormat::Uint16, 0, None),
        Ok(IndexBufferBinding {
            format: IndexFormat::Uint16,
            range: BufferRange::new(0, 32),
            index_limit: 16,
        })
    );
    // 7 bytes hold floor(7 / 2) = 3 complete Uint16 indices.
    assert_eq!(
        validate_set_index_buffer(&ibuf(32), IndexFormat::Uint16, 2, Some(7)),
        Ok(IndexBufferBinding {
            format: IndexFormat::Uint16,
            range: BufferRange::new(2, 9),
            index_limit: 3,
        })
    );
    assert_eq!(
        validate_set_index_buffer(&ibuf(32), IndexFormat::Uint32, 4, Some(16)),
        Ok(IndexBufferBinding {
            format: IndexFormat::Uint32,
            range: BufferRange::new(4, 20),
            index_limit: 4,
        })
    );
    // 7 bytes hold floor(7 / 4) = 1 complete Uint32 index.
    assert_eq!(
        validate_set_index_buffer(&ibuf(32), IndexFormat::Uint32, 0, None),
        Ok(IndexBufferBinding {
            format: IndexFormat::Uint32,
            range: BufferRange::new(0, 32),
            index_limit: 8,
        })
    );
    assert_eq!(
        validate_set_index_buffer(&ibuf(7), IndexFormat::Uint32, 0, None),
        Ok(IndexBufferBinding {
            format: IndexFormat::Uint32,
            range: BufferRange::new(0, 7),
            index_limit: 1,
        })
    );
    // A single trailing byte yields no complete Uint16 index.
    assert_eq!(
        validate_set_index_buffer(&ibuf(1), IndexFormat::Uint16, 0, None),
        Ok(IndexBufferBinding {
            format: IndexFormat::Uint16,
            range: BufferRange::new(0, 1),
            index_limit: 0,
        })
    );
    // Offset 2 is 4-aligned? No, but it is 2-aligned, which is all Uint16
    // requires.
    assert_eq!(
        validate_set_index_buffer(&ibuf(10), IndexFormat::Uint16, 2, None),
        Ok(IndexBufferBinding {
            format: IndexFormat::Uint16,
            range: BufferRange::new(2, 10),
            index_limit: 4,
        })
    );
}

#[test]
fn set_index_buffer_usage_is_checked_before_alignment_and_bounds() {
    let no_index = BufferMetadata::new(32, BufferUsages::VERTEX);
    assert_eq!(
        validate_set_index_buffer(&no_index, IndexFormat::Uint32, 1, Some(99)),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::VERTEX,
            expected: BufferUsages::INDEX,
        })
    );
    let empty = BufferMetadata::new(0, BufferUsages::empty());
    assert_eq!(
        validate_set_index_buffer(&empty, IndexFormat::Uint16, 1, Some(1)),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::empty(),
            expected: BufferUsages::INDEX,
        })
    );
    // Any extra usage bits are fine as long as INDEX is present.
    let combined = BufferMetadata::new(
        32,
        BufferUsages::INDEX
            .union(BufferUsages::VERTEX)
            .union(BufferUsages::COPY_DST),
    );
    assert_eq!(
        validate_set_index_buffer(&combined, IndexFormat::Uint16, 4, Some(8)),
        Ok(IndexBufferBinding {
            format: IndexFormat::Uint16,
            range: BufferRange::new(4, 12),
            index_limit: 4,
        })
    );
    // The usage check uses `contains` only: unknown extra bits do not matter
    // to command-state validation (they are checked at buffer creation).
    let unknown_bits = BufferMetadata::new(16, BufferUsages(1 << 31).union(BufferUsages::INDEX));
    assert_eq!(
        validate_set_index_buffer(&unknown_bits, IndexFormat::Uint32, 0, None),
        Ok(IndexBufferBinding {
            format: IndexFormat::Uint32,
            range: BufferRange::new(0, 16),
            index_limit: 4,
        })
    );
}

#[test]
fn set_index_buffer_format_alignment_rules() {
    // Uint16 requires only 2-byte alignment.
    assert_eq!(
        validate_set_index_buffer(&ibuf(32), IndexFormat::Uint16, 1, None),
        Err(CommandStateError::UnalignedIndexBuffer {
            offset: 1,
            alignment: 2,
        })
    );
    assert_eq!(
        validate_set_index_buffer(&ibuf(32), IndexFormat::Uint16, 3, Some(4)),
        Err(CommandStateError::UnalignedIndexBuffer {
            offset: 3,
            alignment: 2,
        })
    );
    assert_eq!(
        validate_set_index_buffer(&ibuf(32), IndexFormat::Uint16, 5, None),
        Err(CommandStateError::UnalignedIndexBuffer {
            offset: 5,
            alignment: 2,
        })
    );
    // Uint32 requires 4-byte alignment; offsets 2 and 6 are valid for Uint16
    // but not for Uint32.
    for offset in [1u64, 2, 3, 5, 6, 7] {
        assert_eq!(
            validate_set_index_buffer(&ibuf(32), IndexFormat::Uint32, offset, None),
            Err(CommandStateError::UnalignedIndexBuffer {
                offset,
                alignment: 4,
            })
        );
    }
    assert!(validate_set_index_buffer(&ibuf(32), IndexFormat::Uint32, 4, None).is_ok());
    assert!(validate_set_index_buffer(&ibuf(32), IndexFormat::Uint32, 8, Some(0)).is_ok());
}

#[test]
fn set_index_buffer_alignment_precedes_range_resolution() {
    // Offset 2 is unaligned for Uint32 and also starts past the 1-byte buffer;
    // the alignment check fires first.
    assert_eq!(
        validate_set_index_buffer(&ibuf(1), IndexFormat::Uint32, 2, Some(100)),
        Err(CommandStateError::UnalignedIndexBuffer {
            offset: 2,
            alignment: 4,
        })
    );
    assert_eq!(
        validate_set_index_buffer(&ibuf(4), IndexFormat::Uint32, 5, None),
        Err(CommandStateError::UnalignedIndexBuffer {
            offset: 5,
            alignment: 4,
        })
    );
    // Offset 4 is aligned for Uint16 but overruns; the range error wins there.
    assert_eq!(
        validate_set_index_buffer(&ibuf(2), IndexFormat::Uint16, 4, None),
        Err(CommandStateError::BindingOffsetTooLarge {
            offset: 4,
            buffer_size: 2,
        })
    );
}

#[test]
fn set_index_buffer_range_errors_and_boundaries() {
    assert_eq!(
        validate_set_index_buffer(&ibuf(10), IndexFormat::Uint32, 8, Some(4)),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: 8,
            binding_size: 4,
            buffer_size: 10,
        })
    );
    assert_eq!(
        validate_set_index_buffer(&ibuf(10), IndexFormat::Uint32, 12, None),
        Err(CommandStateError::BindingOffsetTooLarge {
            offset: 12,
            buffer_size: 10,
        })
    );
    // Explicit size ending exactly at the buffer end is valid.
    assert_eq!(
        validate_set_index_buffer(&ibuf(10), IndexFormat::Uint16, 8, Some(2)),
        Ok(IndexBufferBinding {
            format: IndexFormat::Uint16,
            range: BufferRange::new(8, 10),
            index_limit: 1,
        })
    );
    assert_eq!(
        validate_set_index_buffer(&ibuf(10), IndexFormat::Uint16, 8, None),
        Ok(IndexBufferBinding {
            format: IndexFormat::Uint16,
            range: BufferRange::new(8, 10),
            index_limit: 1,
        })
    );
    // Explicit zero size past the buffer end is BindingRangeTooLarge (not
    // BindingOffsetTooLarge), as in the explicit-size branch.
    assert_eq!(
        validate_set_index_buffer(&ibuf(10), IndexFormat::Uint16, 12, Some(0)),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: 12,
            binding_size: 0,
            buffer_size: 10,
        })
    );
    // Overflow: offset u64::MAX - 3 is 4-aligned; offset + 8 overflows u64.
    assert_eq!(
        validate_set_index_buffer(&ibuf(u64::MAX), IndexFormat::Uint32, u64::MAX - 3, Some(8)),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: u64::MAX - 3,
            binding_size: 8,
            buffer_size: u64::MAX,
        })
    );
    // The same offset with no explicit size is fine: range to u64::MAX.
    assert_eq!(
        validate_set_index_buffer(&ibuf(u64::MAX), IndexFormat::Uint32, u64::MAX - 3, None),
        Ok(IndexBufferBinding {
            format: IndexFormat::Uint32,
            range: BufferRange::new(u64::MAX - 3, u64::MAX),
            index_limit: 0,
        })
    );
    // A zero-sized buffer only accepts offset 0.
    assert_eq!(
        validate_set_index_buffer(&ibuf(0), IndexFormat::Uint16, 0, None),
        Ok(IndexBufferBinding {
            format: IndexFormat::Uint16,
            range: BufferRange::new(0, 0),
            index_limit: 0,
        })
    );
    assert_eq!(
        validate_set_index_buffer(&ibuf(0), IndexFormat::Uint16, 4, None),
        Err(CommandStateError::BindingOffsetTooLarge {
            offset: 4,
            buffer_size: 0,
        })
    );
}

#[test]
fn set_index_buffer_zero_size_bindings_relocate_and_have_limit_zero() {
    assert_eq!(
        validate_set_index_buffer(&ibuf(10), IndexFormat::Uint16, 8, Some(0)),
        Ok(IndexBufferBinding {
            format: IndexFormat::Uint16,
            range: BufferRange::new(12, 12),
            index_limit: 0,
        })
    );
    assert_eq!(
        validate_set_index_buffer(&ibuf(12), IndexFormat::Uint16, 12, None),
        Ok(IndexBufferBinding {
            format: IndexFormat::Uint16,
            range: BufferRange::new(12, 12),
            index_limit: 0,
        })
    );
    assert_eq!(
        validate_set_index_buffer(&ibuf(10), IndexFormat::Uint32, 8, Some(0)),
        Ok(IndexBufferBinding {
            format: IndexFormat::Uint32,
            range: BufferRange::new(12, 12),
            index_limit: 0,
        })
    );
    // Zero-size relocation must not hide an out-of-range explicit zero binding.
    assert_eq!(
        validate_set_index_buffer(&ibuf(10), IndexFormat::Uint32, 12, Some(0)),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: 12,
            binding_size: 0,
            buffer_size: 10,
        })
    );
}

#[test]
fn index_state_update_from_binding_and_reset() {
    let binding = validate_set_index_buffer(&ibuf(20), IndexFormat::Uint16, 4, Some(12)).unwrap();
    assert_eq!(binding.range, BufferRange::new(4, 16));
    assert_eq!(binding.index_limit, 6);

    let state = IndexState::from_binding(&binding);
    assert_eq!(
        state,
        IndexState {
            buffer_format: Some(IndexFormat::Uint16),
            limit: 6,
        }
    );
    assert_eq!(binding.index_state(), state);

    let mut state = IndexState::default();
    assert_eq!(state.buffer_format, None);
    assert_eq!(state.limit, 0);
    state.update_buffer(BufferRange::new(0, 16), IndexFormat::Uint32);
    assert_eq!(
        state,
        IndexState {
            buffer_format: Some(IndexFormat::Uint32),
            limit: 4,
        }
    );
    // Trailing bytes after a non-multiple range are ignored.
    state.update_buffer(BufferRange::new(2, 9), IndexFormat::Uint16);
    assert_eq!(state.limit, 3);
    state.update_buffer(BufferRange::new(12, 12), IndexFormat::Uint16);
    assert_eq!(state.limit, 0);
    state.update_buffer(BufferRange::new(0, 7), IndexFormat::Uint32);
    assert_eq!(state.limit, 1);
    state.reset();
    assert_eq!(state, IndexState::default());
}

// ===========================================================================
// set_vertex_buffer (validate_set_vertex_buffer)
// ===========================================================================

#[test]
fn set_vertex_buffer_accepts_valid_bindings() {
    let ctx = base_ctx();
    assert_eq!(
        validate_set_vertex_buffer(0, Some(&vbuf(32)), 0, None, &ctx),
        Ok(Some(VertexBufferBinding {
            slot: 0,
            range: BufferRange::new(0, 32),
        }))
    );
    // Highest slot under the default limit (8) is 7.
    assert_eq!(
        validate_set_vertex_buffer(7, Some(&vbuf(32)), 4, Some(16), &ctx),
        Ok(Some(VertexBufferBinding {
            slot: 7,
            range: BufferRange::new(4, 20),
        }))
    );
    // Implicit size runs to the buffer end.
    assert_eq!(
        validate_set_vertex_buffer(5, Some(&vbuf(10)), 8, None, &ctx),
        Ok(Some(VertexBufferBinding {
            slot: 5,
            range: BufferRange::new(8, 10),
        }))
    );
    // Explicit size ending exactly at the buffer end.
    assert_eq!(
        validate_set_vertex_buffer(2, Some(&vbuf(32)), 4, Some(28), &ctx),
        Ok(Some(VertexBufferBinding {
            slot: 2,
            range: BufferRange::new(4, 32),
        }))
    );
    // Additional usages and unknown bits do not affect the VERTEX `contains`.
    let combined = BufferMetadata::new(
        16,
        BufferUsages(1 << 31)
            .union(BufferUsages::VERTEX)
            .union(BufferUsages::COPY_DST),
    );
    assert_eq!(
        validate_set_vertex_buffer(1, Some(&combined), 0, None, &ctx),
        Ok(Some(VertexBufferBinding {
            slot: 1,
            range: BufferRange::new(0, 16),
        }))
    );
}

#[test]
fn set_vertex_buffer_slot_limit_boundaries() {
    let ctx = base_ctx();
    // Default limit 8: slot 7 is valid, 8 is out of range.
    assert!(validate_set_vertex_buffer(7, Some(&vbuf(16)), 0, None, &ctx).is_ok());
    assert_eq!(
        validate_set_vertex_buffer(8, Some(&vbuf(16)), 0, None, &ctx),
        Err(CommandStateError::VertexBufferIndexOutOfRange { index: 8, max: 8 })
    );
    assert_eq!(
        validate_set_vertex_buffer(9, Some(&vbuf(16)), 0, None, &ctx),
        Err(CommandStateError::VertexBufferIndexOutOfRange { index: 9, max: 8 })
    );
    assert_eq!(
        validate_set_vertex_buffer(u32::MAX, Some(&vbuf(16)), 0, None, &ctx),
        Err(CommandStateError::VertexBufferIndexOutOfRange {
            index: u32::MAX,
            max: 8,
        })
    );
    // Custom limit 2: slots 0 and 1 are valid, 2 is not.
    let ctx2 = ctx_with_max_vertex_buffers(2);
    assert!(validate_set_vertex_buffer(0, Some(&vbuf(16)), 0, None, &ctx2).is_ok());
    assert!(validate_set_vertex_buffer(1, Some(&vbuf(16)), 0, None, &ctx2).is_ok());
    assert_eq!(
        validate_set_vertex_buffer(2, Some(&vbuf(16)), 0, None, &ctx2),
        Err(CommandStateError::VertexBufferIndexOutOfRange { index: 2, max: 2 })
    );
    // A limit of zero rejects every slot, including slot 0 and unbinds.
    let ctx0 = ctx_with_max_vertex_buffers(0);
    assert_eq!(
        validate_set_vertex_buffer(0, Some(&vbuf(16)), 0, None, &ctx0),
        Err(CommandStateError::VertexBufferIndexOutOfRange { index: 0, max: 0 })
    );
    assert_eq!(
        validate_set_vertex_buffer(0, None, 0, None, &ctx0),
        Err(CommandStateError::VertexBufferIndexOutOfRange { index: 0, max: 0 })
    );
    // The pure check consults only limits.max_vertex_buffers; it does not
    // model the fixed 16-slot HAL array.
    let big = ctx_with_max_vertex_buffers(20);
    assert!(validate_set_vertex_buffer(19, Some(&vbuf(16)), 0, None, &big).is_ok());
    // u32 boundary: the last representable slot is accepted only when the
    // limit is u32::MAX, so `slot >= max` never wraps.
    let max = ctx_with_max_vertex_buffers(u32::MAX);
    assert!(validate_set_vertex_buffer(u32::MAX - 1, Some(&vbuf(16)), 0, None, &max).is_ok());
    assert_eq!(
        validate_set_vertex_buffer(u32::MAX, Some(&vbuf(16)), 0, None, &max),
        Err(CommandStateError::VertexBufferIndexOutOfRange {
            index: u32::MAX,
            max: u32::MAX,
        })
    );
}

#[test]
fn set_vertex_buffer_slot_error_precedes_buffer_checks() {
    // Invalid slot + missing usage + unaligned offset + out-of-range size:
    // the slot check runs first.
    let not_vertex = BufferMetadata::new(4, BufferUsages::COPY_DST);
    assert_eq!(
        validate_set_vertex_buffer(8, Some(&not_vertex), 1, Some(100), &base_ctx()),
        Err(CommandStateError::VertexBufferIndexOutOfRange { index: 8, max: 8 })
    );
    // Invalid slot + bad unbind offset: slot check still wins.
    assert_eq!(
        validate_set_vertex_buffer(8, None, 4, Some(8), &base_ctx()),
        Err(CommandStateError::VertexBufferIndexOutOfRange { index: 8, max: 8 })
    );
}

#[test]
fn set_vertex_buffer_usage_is_checked_before_alignment_and_range() {
    let ctx = base_ctx();
    let usage = BufferUsages::COPY_DST;
    assert_eq!(
        validate_set_vertex_buffer(3, Some(&BufferMetadata::new(32, usage)), 1, Some(99), &ctx),
        Err(CommandStateError::MissingBufferUsage {
            actual: usage,
            expected: BufferUsages::VERTEX,
        })
    );
    let empty = BufferMetadata::new(0, BufferUsages::empty());
    assert_eq!(
        validate_set_vertex_buffer(0, Some(&empty), 1, Some(1), &ctx),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::empty(),
            expected: BufferUsages::VERTEX,
        })
    );
    // Buffer has VERTEX but offset is unaligned and explicit size overruns:
    // alignment wins over range resolution.
    assert_eq!(
        validate_set_vertex_buffer(2, Some(&vbuf(8)), 9, Some(100), &ctx),
        Err(CommandStateError::UnalignedVertexBuffer {
            slot: 2,
            offset: 9,
        })
    );
}

#[test]
fn set_vertex_buffer_alignment_rules() {
    let ctx = base_ctx();
    for offset in [1u64, 2, 3, 5, 6, 7, 10, 11] {
        assert_eq!(
            validate_set_vertex_buffer(4, Some(&vbuf(32)), offset, None, &ctx),
            Err(CommandStateError::UnalignedVertexBuffer { slot: 4, offset })
        );
    }
    assert!(validate_set_vertex_buffer(4, Some(&vbuf(32)), 0, None, &ctx).is_ok());
    assert!(validate_set_vertex_buffer(4, Some(&vbuf(32)), 4, None, &ctx).is_ok());
    assert!(validate_set_vertex_buffer(4, Some(&vbuf(32)), 28, Some(4), &ctx).is_ok());
    // An offset equal to a non-aligned buffer size is rejected by alignment
    // before the zero-size relocation can happen.
    assert_eq!(
        validate_set_vertex_buffer(0, Some(&vbuf(10)), 10, None, &ctx),
        Err(CommandStateError::UnalignedVertexBuffer {
            slot: 0,
            offset: 10,
        })
    );
    // Since 4-aligned offsets only can satisfy offset <= buffer_size, an
    // unaligned offset above the buffer size reports alignment, not range.
    assert_eq!(
        validate_set_vertex_buffer(0, Some(&vbuf(8)), 9, None, &ctx),
        Err(CommandStateError::UnalignedVertexBuffer {
            slot: 0,
            offset: 9,
        })
    );
}

#[test]
fn set_vertex_buffer_range_errors_and_boundaries() {
    let ctx = base_ctx();
    assert_eq!(
        validate_set_vertex_buffer(0, Some(&vbuf(10)), 8, Some(4), &ctx),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: 8,
            binding_size: 4,
            buffer_size: 10,
        })
    );
    assert_eq!(
        validate_set_vertex_buffer(0, Some(&vbuf(10)), 12, None, &ctx),
        Err(CommandStateError::BindingOffsetTooLarge {
            offset: 12,
            buffer_size: 10,
        })
    );
    // Explicit zero size past the buffer end is BindingRangeTooLarge.
    assert_eq!(
        validate_set_vertex_buffer(0, Some(&vbuf(10)), 12, Some(0), &ctx),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: 12,
            binding_size: 0,
            buffer_size: 10,
        })
    );
    assert_eq!(
        validate_set_vertex_buffer(0, Some(&vbuf(8)), 8, None, &ctx),
        Ok(Some(VertexBufferBinding {
            slot: 0,
            range: BufferRange::new(8, 8),
        }))
    );
    assert_eq!(
        validate_set_vertex_buffer(0, Some(&vbuf(0)), 0, None, &ctx),
        Ok(Some(VertexBufferBinding {
            slot: 0,
            range: BufferRange::new(0, 0),
        }))
    );
    // Overflow in offset + explicit size -> BindingRangeTooLarge.
    assert_eq!(
        validate_set_vertex_buffer(
            0,
            Some(&vbuf(u64::MAX)),
            u64::MAX - 3,
            Some(8),
            &ctx
        ),
        Err(CommandStateError::BindingRangeTooLarge {
            offset: u64::MAX - 3,
            binding_size: 8,
            buffer_size: u64::MAX,
        })
    );
    assert_eq!(
        validate_set_vertex_buffer(0, Some(&vbuf(u64::MAX)), u64::MAX - 3, None, &ctx),
        Ok(Some(VertexBufferBinding {
            slot: 0,
            range: BufferRange::new(u64::MAX - 3, u64::MAX),
        }))
    );
}

#[test]
fn set_vertex_buffer_zero_size_relocation() {
    let ctx = base_ctx();
    // Non-4-aligned buffer size 10: a zero-size binding anywhere in bounds is
    // relocated to 12..12, not to its requested offset.
    for offset in [0u64, 4, 8] {
        assert_eq!(
            validate_set_vertex_buffer(1, Some(&vbuf(10)), offset, Some(0), &ctx),
            Ok(Some(VertexBufferBinding {
                slot: 1,
                range: BufferRange::new(12, 12),
            }))
        );
    }
    assert_eq!(
        validate_set_vertex_buffer(1, Some(&vbuf(12)), 12, None, &ctx),
        Ok(Some(VertexBufferBinding {
            slot: 1,
            range: BufferRange::new(12, 12),
        }))
    );
    assert_eq!(
        validate_set_vertex_buffer(1, Some(&vbuf(10)), 8, Some(0), &ctx),
        Ok(Some(VertexBufferBinding {
            slot: 1,
            range: BufferRange::new(12, 12),
        }))
    );
}

#[test]
fn set_vertex_buffer_unbind_rules() {
    let ctx = base_ctx();
    // Unbinding allows size None or Some(0), and requires offset 0.
    assert_eq!(validate_set_vertex_buffer(2, None, 0, None, &ctx), Ok(None));
    assert_eq!(
        validate_set_vertex_buffer(2, None, 0, Some(0), &ctx),
        Ok(None)
    );
    assert_eq!(
        validate_set_vertex_buffer(2, None, 4, None, &ctx),
        Err(CommandStateError::UnbindingVertexBufferOffsetNotZero {
            slot: 2,
            offset: 4,
        })
    );
    assert_eq!(
        validate_set_vertex_buffer(2, None, 1, None, &ctx),
        Err(CommandStateError::UnbindingVertexBufferOffsetNotZero {
            slot: 2,
            offset: 1,
        })
    );
    assert_eq!(
        validate_set_vertex_buffer(2, None, 0, Some(1), &ctx),
        Err(CommandStateError::UnbindingVertexBufferSizeNotZero { slot: 2, size: 1 })
    );
    assert_eq!(
        validate_set_vertex_buffer(2, None, 0, Some(u64::MAX), &ctx),
        Err(CommandStateError::UnbindingVertexBufferSizeNotZero {
            slot: 2,
            size: u64::MAX,
        })
    );
    // Offset is checked before size when both are invalid.
    assert_eq!(
        validate_set_vertex_buffer(2, None, 8, Some(3), &ctx),
        Err(CommandStateError::UnbindingVertexBufferOffsetNotZero {
            slot: 2,
            offset: 8,
        })
    );
    // Unbinding does not inspect any buffer usage or size; the slot only
    // needs to be in range.
    assert_eq!(
        validate_set_vertex_buffer(7, None, 0, Some(0), &ctx),
        Ok(None)
    );
}

// ===========================================================================
// VertexLimits
// ===========================================================================

#[test]
fn vertex_limits_single_buffer_arithmetic() {
    let step = vertex_step(12, 8);
    let steps = [Some(step)];
    assert_eq!(VertexLimits::new(&[Some(8)], &steps).vertex_limit, 1);
    assert_eq!(VertexLimits::new(&[Some(7)], &steps).vertex_limit, 0);
    assert_eq!(VertexLimits::new(&[Some(19)], &steps).vertex_limit, 1);
    assert_eq!(VertexLimits::new(&[Some(20)], &steps).vertex_limit, 2);
    assert_eq!(VertexLimits::new(&[Some(31)], &steps).vertex_limit, 2);
    assert_eq!(VertexLimits::new(&[Some(32)], &steps).vertex_limit, 3);
    assert_eq!(VertexLimits::new(&[Some(0)], &steps).vertex_limit, 0);

    let step = vertex_step(4, 0);
    assert_eq!(VertexLimits::new(&[Some(0)], &[Some(step)]).vertex_limit, 1);
    assert_eq!(VertexLimits::new(&[Some(4)], &[Some(step)]).vertex_limit, 2);
    assert_eq!(VertexLimits::new(&[Some(16)], &[Some(step)]).vertex_limit, 5);

    // Every limit produced by this constructor uses slot 0 for a one-slot
    // pipeline.
    let limits = VertexLimits::new(&[Some(20)], &steps);
    assert_eq!(limits.vertex_limit_slot, 0);
    assert_eq!(limits.instance_limit, u64::MAX);
    assert_eq!(limits.instance_limit_slot, 0);
}

#[test]
fn vertex_limits_zero_stride_rules() {
    // Zero stride with last_stride 8: a buffer too short for one vertex gives
    // limit 0; a buffer that fits the last stride is unlimited and skipped.
    let step = vertex_step(0, 8);
    let steps = [Some(step)];
    assert_eq!(VertexLimits::new(&[Some(7)], &steps).vertex_limit, 0);
    assert_eq!(VertexLimits::new(&[Some(8)], &steps).vertex_limit, u64::MAX);
    assert_eq!(VertexLimits::new(&[Some(100)], &steps).vertex_limit, u64::MAX);
    // Zero stride and zero last stride is always unlimited, even for an empty
    // buffer (the `buffer_size < last_stride` check is false for 0 < 0).
    let step = vertex_step(0, 0);
    assert_eq!(
        VertexLimits::new(&[Some(0)], &[Some(step)]).vertex_limit,
        u64::MAX
    );
    // A zero-stride slot does not lower a later slot's finite limit.
    let steps = [Some(vertex_step(0, 0)), Some(vertex_step(4, 0))];
    let limits = VertexLimits::new(&[Some(0), Some(8)], &steps);
    assert_eq!(limits.vertex_limit, 3);
    assert_eq!(limits.vertex_limit_slot, 1);
}

#[test]
fn vertex_limits_selects_minimum_and_tie_keeps_lower_slot() {
    // Slot 0: (16-0)/4+1 = 5; slot 1: (12-0)/4+1 = 4; slot 2: (16-0)/4+1=5.
    let steps = [
        Some(vertex_step(4, 0)),
        Some(vertex_step(4, 0)),
        Some(vertex_step(4, 0)),
    ];
    let limits = VertexLimits::new(&[Some(16), Some(12), Some(16)], &steps);
    assert_eq!(limits.vertex_limit, 4);
    assert_eq!(limits.vertex_limit_slot, 1);

    // Tie: strict `<` keeps the earlier slot.
    let limits = VertexLimits::new(&[Some(12), Some(12)], &steps[0..2]);
    assert_eq!(limits.vertex_limit, 4);
    assert_eq!(limits.vertex_limit_slot, 0);

    // Vertex-rate and instance-rate minima are tracked independently.
    let steps = [Some(vertex_step(4, 0)), Some(instance_step(8, 4))];
    let limits = VertexLimits::new(&[Some(12), Some(20)], &steps);
    assert_eq!(limits.vertex_limit, 4);
    assert_eq!(limits.vertex_limit_slot, 0);
    // Slot 1: (20-4)/8+1 = 3.
    assert_eq!(limits.instance_limit, 3);
    assert_eq!(limits.instance_limit_slot, 1);

    // Several instance slots: minimum with its own slot.
    let steps = [
        Some(instance_step(4, 0)),
        Some(vertex_step(4, 0)),
        Some(instance_step(4, 0)),
    ];
    let limits = VertexLimits::new(&[Some(8), Some(100), Some(20)], &steps);
    assert_eq!(limits.vertex_limit, 26);
    assert_eq!(limits.vertex_limit_slot, 1);
    assert_eq!(limits.instance_limit, 3);
    assert_eq!(limits.instance_limit_slot, 0);
}

#[test]
fn vertex_limits_none_steps_missing_buffers_and_zip_semantics() {
    // No steps and no sizes -> unlimited both, slot 0.
    assert_eq!(
        VertexLimits::new(&[], &[]),
        vertex_limits(u64::MAX, 0, u64::MAX, 0)
    );
    // A pipeline step whose buffer is unbound returns the upstream
    // `Self::default()` sentinel (all limits 0), discarding earlier results.
    let steps = [Some(vertex_step(4, 0)), Some(vertex_step(4, 0))];
    assert_eq!(
        VertexLimits::new(&[Some(100), None], &steps),
        VertexLimits::default()
    );
    assert_eq!(
        VertexLimits::new(&[None, Some(100)], &steps),
        VertexLimits::default()
    );
    // Unused pipeline step (`None`) skips an unbound slot.
    let steps = [None, Some(vertex_step(4, 0))];
    let limits = VertexLimits::new(&[None, Some(8)], &steps);
    assert_eq!(limits.vertex_limit, 3);
    assert_eq!(limits.vertex_limit_slot, 1);
    // `zip` stops at the shorter slice: extra sizes are ignored.
    let steps = [Some(vertex_step(4, 0))];
    let limits = VertexLimits::new(&[Some(8), None], &steps);
    assert_eq!(limits.vertex_limit, 3);
    assert_eq!(limits.vertex_limit_slot, 0);
    // Extra steps beyond the available sizes are ignored too.
    let steps = [Some(vertex_step(4, 0)), Some(vertex_step(4, 0))];
    let limits = VertexLimits::new(&[Some(8)], &steps);
    assert_eq!(limits.vertex_limit, 3);
    // A missing buffer at an index past the shorter slice is not visited.
    let steps = [Some(vertex_step(4, 0))];
    let limits = VertexLimits::new(&[Some(8)], &steps);
    assert_eq!(limits.vertex_limit, 3);
    // A `None` step beyond the sizes is ignored as well.
    let sizes = [Some(8)];
    let steps = [None];
    let limits = VertexLimits::new(&sizes, &steps);
    assert_eq!(limits.vertex_limit, u64::MAX);
    assert_eq!(limits.instance_limit, u64::MAX);
}

#[test]
fn vertex_limits_saturates_only_at_extreme_synthetic_sizes() {
    // In-domain sizes match the plain formula; the final +1 saturates at
    // u64::MAX when a synthetic u64::MAX buffer has stride 1 / last_stride 0.
    let step = vertex_step(1, 0);
    let limits = VertexLimits::new(&[Some(u64::MAX)], &[Some(step)]);
    assert_eq!(limits.vertex_limit, u64::MAX);
    assert_eq!(limits.vertex_limit_slot, 0);

    // A more ordinary large size is exact.
    let step = vertex_step(1, 0);
    let limits = VertexLimits::new(&[Some(u64::MAX - 1)], &[Some(step)]);
    assert_eq!(limits.vertex_limit, u64::MAX);
    let limits = VertexLimits::new(&[Some(u64::MAX - 2)], &[Some(step)]);
    assert_eq!(limits.vertex_limit, u64::MAX - 1);
}

#[test]
fn vertex_limits_default_is_zero_sentinel() {
    let limits = VertexLimits::default();
    assert_eq!(limits, vertex_limits(0, 0, 0, 0));
    // A default state rejects any non-empty draw rather than acting
    // "unlimited".
    assert_eq!(
        validate_draw(1, 0, 0, 0, &limits),
        Err(CommandStateError::VertexBeyondLimit {
            last_vertex: 1,
            vertex_limit: 0,
            slot: 0,
        })
    );
    assert_eq!(
        validate_draw(0, 1, 0, 0, &limits),
        Err(CommandStateError::InstanceBeyondLimit {
            last_instance: 1,
            instance_limit: 0,
            slot: 0,
        })
    );
    // Empty ranges still fit a zero limit.
    assert_eq!(validate_draw(0, 0, 0, 0, &limits), Ok(()));
}

#[test]
fn vertex_limit_validation_boundaries_and_payloads() {
    let limits = vertex_limits(10, 2, 5, 3);
    assert_eq!(limits.validate_vertex_limit(0, 10), Ok(()));
    assert_eq!(limits.validate_vertex_limit(10, 0), Ok(()));
    assert_eq!(
        limits.validate_vertex_limit(1, 10),
        Err(CommandStateError::VertexBeyondLimit {
            last_vertex: 11,
            vertex_limit: 10,
            slot: 2,
        })
    );
    assert_eq!(
        limits.validate_vertex_limit(11, 0),
        Err(CommandStateError::VertexBeyondLimit {
            last_vertex: 11,
            vertex_limit: 10,
            slot: 2,
        })
    );
    // u32::MAX + 1 is computed in u64 and does not wrap to 0.
    assert_eq!(
        limits.validate_vertex_limit(u32::MAX, 1),
        Err(CommandStateError::VertexBeyondLimit {
            last_vertex: 4294967296,
            vertex_limit: 10,
            slot: 2,
        })
    );
    // Both operands at u32::MAX: 2 * (2^32 - 1) = 8589934590.
    let wide = vertex_limits(8589934590, 4, 8589934590, 5);
    assert_eq!(
        wide.validate_vertex_limit(u32::MAX, u32::MAX),
        Ok(())
    );
    assert_eq!(
        wide.validate_instance_limit(u32::MAX, u32::MAX),
        Ok(())
    );
    let narrow = vertex_limits(8589934589, 4, 8589934589, 5);
    assert_eq!(
        narrow.validate_vertex_limit(u32::MAX, u32::MAX),
        Err(CommandStateError::VertexBeyondLimit {
            last_vertex: 8589934590,
            vertex_limit: 8589934589,
            slot: 4,
        })
    );
    assert_eq!(
        narrow.validate_instance_limit(u32::MAX, u32::MAX),
        Err(CommandStateError::InstanceBeyondLimit {
            last_instance: 8589934590,
            instance_limit: 8589934589,
            slot: 5,
        })
    );

    // Instance-limit boundary and payload.
    assert_eq!(limits.validate_instance_limit(0, 5), Ok(()));
    assert_eq!(limits.validate_instance_limit(5, 0), Ok(()));
    assert_eq!(
        limits.validate_instance_limit(2, 4),
        Err(CommandStateError::InstanceBeyondLimit {
            last_instance: 6,
            instance_limit: 5,
            slot: 3,
        })
    );
    assert_eq!(
        limits.validate_instance_limit(6, 0),
        Err(CommandStateError::InstanceBeyondLimit {
            last_instance: 6,
            instance_limit: 5,
            slot: 3,
        })
    );
}

// ===========================================================================
// draw (validate_draw)
// ===========================================================================

#[test]
fn draw_accepts_valid_ranges_and_zero_counts() {
    let limits = vertex_limits(10, 2, 5, 3);
    assert_eq!(validate_draw(10, 5, 0, 0, &limits), Ok(()));
    assert_eq!(validate_draw(4, 3, 6, 2, &limits), Ok(()));
    // Zero counts are valid when the end points fit.
    assert_eq!(validate_draw(0, 0, 10, 5, &limits), Ok(()));
    assert_eq!(validate_draw(0, 3, 10, 2, &limits), Ok(()));
    assert_eq!(validate_draw(4, 0, 6, 5, &limits), Ok(()));
    // Both operands at their u32 maximum use u64 arithmetic.
    let wide = vertex_limits(
        u32::MAX as u64 + u32::MAX as u64,
        0,
        u32::MAX as u64 + u32::MAX as u64,
        0,
    );
    assert_eq!(
        validate_draw(u32::MAX, u32::MAX, u32::MAX, u32::MAX, &wide),
        Ok(())
    );
}

#[test]
fn draw_precedence_and_zero_count_checks() {
    let limits = vertex_limits(4, 2, 3, 1);

    // Valid exact boundary.
    assert_eq!(validate_draw(4, 3, 0, 0, &limits), Ok(()));

    // Instance error when vertices fit.
    assert_eq!(
        validate_draw(4, 4, 0, 0, &limits),
        Err(CommandStateError::InstanceBeyondLimit {
            last_instance: 4,
            instance_limit: 3,
            slot: 1,
        })
    );

    // Vertex error wins over instance error.
    assert_eq!(
        validate_draw(5, 4, 0, 0, &limits),
        Err(CommandStateError::VertexBeyondLimit {
            last_vertex: 5,
            vertex_limit: 4,
            slot: 2,
        })
    );

    // Zero counts do not bypass the limit checks: first_vertex 5 with count 0
    // still ends at 5 > 4.
    assert_eq!(
        validate_draw(0, 0, 5, 4, &limits),
        Err(CommandStateError::VertexBeyondLimit {
            last_vertex: 5,
            vertex_limit: 4,
            slot: 2,
        })
    );
    // Vertices fit, but zero-count instance end (4) exceeds instance_limit 3.
    assert_eq!(
        validate_draw(0, 0, 4, 4, &limits),
        Err(CommandStateError::InstanceBeyondLimit {
            last_instance: 4,
            instance_limit: 3,
            slot: 1,
        })
    );
    // first_vertex = limit with count 0 is allowed.
    assert_eq!(validate_draw(0, 0, 4, 3, &limits), Ok(()));
}

// ===========================================================================
// draw_indexed (validate_draw_indexed)
// ===========================================================================

#[test]
fn draw_indexed_accepts_valid_index_and_instance_ranges() {
    let ctx = base_ctx();
    let limits = vertex_limits(0, 0, 3, 1);
    let state = index_state(10);

    // last_index = 2 + 8 = 10 == limit; first_instance + instance_count = 3.
    assert_eq!(
        validate_draw_indexed(8, 3, 2, 0, 0, &state, &limits, &ctx),
        Ok(())
    );
    assert_eq!(
        validate_draw_indexed(7, 3, 2, 0, 0, &state, &limits, &ctx),
        Ok(())
    );
    assert_eq!(
        validate_draw_indexed(10, 1, 0, 0, 0, &state, &limits, &ctx),
        Ok(())
    );

    // First index may equal the limit when index_count is zero.
    assert_eq!(
        validate_draw_indexed(0, 0, 10, 0, 0, &state, &limits, &ctx),
        Ok(())
    );
    let zero_state = index_state(0);
    assert_eq!(
        validate_draw_indexed(0, 0, 0, 0, 0, &zero_state, &limits, &ctx),
        Ok(())
    );

    // `draw_indexed` ignores IndexState.buffer_format and only reads `limit`.
    let formatless = IndexState {
        buffer_format: None,
        limit: 10,
    };
    assert_eq!(
        validate_draw_indexed(10, 0, 0, 0, 0, &formatless, &limits, &ctx),
        Ok(())
    );

    // Large u32 boundaries: last_index = u32::MAX + 1 = 2^32.
    let state = index_state(4294967296);
    assert_eq!(
        validate_draw_indexed(1, 0, u32::MAX, 0, 0, &state, &limits, &ctx),
        Ok(())
    );
    let state = index_state(8589934590);
    assert_eq!(
        validate_draw_indexed(u32::MAX, 0, u32::MAX, 0, 0, &state, &limits, &ctx),
        Ok(())
    );
}

#[test]
fn draw_indexed_index_limit_boundaries_and_payloads() {
    let ctx = base_ctx();
    let limits = vertex_limits(0, 0, 100, 1);
    let state = index_state(10);

    assert_eq!(
        validate_draw_indexed(8, 0, 3, 0, 0, &state, &limits, &ctx),
        Err(CommandStateError::IndexBeyondLimit {
            last_index: 11,
            index_limit: 10,
        })
    );
    // Zero index_count still checks first_index > limit.
    assert_eq!(
        validate_draw_indexed(0, 0, 11, 0, 0, &state, &limits, &ctx),
        Err(CommandStateError::IndexBeyondLimit {
            last_index: 11,
            index_limit: 10,
        })
    );

    // The default IndexState has limit 0: one index starts beyond it.
    let empty = IndexState::default();
    assert_eq!(
        validate_draw_indexed(1, 0, 0, 0, 0, &empty, &limits, &ctx),
        Err(CommandStateError::IndexBeyondLimit {
            last_index: 1,
            index_limit: 0,
        })
    );

    // u32::MAX + 1 does not wrap to zero.
    let state = index_state(4294967295);
    assert_eq!(
        validate_draw_indexed(1, 0, u32::MAX, 0, 0, &state, &limits, &ctx),
        Err(CommandStateError::IndexBeyondLimit {
            last_index: 4294967296,
            index_limit: 4294967295,
        })
    );
    // 2 * (2^32 - 1) = 8589934590.
    let state = index_state(8589934589);
    assert_eq!(
        validate_draw_indexed(u32::MAX, 0, u32::MAX, 0, 0, &state, &limits, &ctx),
        Err(CommandStateError::IndexBeyondLimit {
            last_index: 8589934590,
            index_limit: 8589934589,
        })
    );
}

#[test]
fn draw_indexed_instance_check_and_no_vertex_limit_check() {
    let ctx = base_ctx();
    // vertex_limit is deliberately 0 and would fail any non-indexed draw;
    // draw_indexed does not consult it.
    let limits = vertex_limits(0, 4, 3, 1);
    let state = index_state(10);
    assert_eq!(
        validate_draw_indexed(10, 3, 0, 0, 0, &state, &limits, &ctx),
        Ok(())
    );
    // Instance error reported with its slot.
    assert_eq!(
        validate_draw_indexed(10, 4, 0, 0, 0, &state, &limits, &ctx),
        Err(CommandStateError::InstanceBeyondLimit {
            last_instance: 4,
            instance_limit: 3,
            slot: 1,
        })
    );
    // Zero instance_count still checks first_instance.
    assert_eq!(
        validate_draw_indexed(0, 0, 0, 0, 4, &state, &limits, &ctx),
        Err(CommandStateError::InstanceBeyondLimit {
            last_instance: 4,
            instance_limit: 3,
            slot: 1,
        })
    );
    // u32::MAX instance arithmetic is done in u64.
    let limits = vertex_limits(0, 0, 4294967296, 2);
    assert_eq!(
        validate_draw_indexed(0, 1, 0, 0, u32::MAX, &index_state(0), &limits, &ctx),
        Ok(())
    );
    let limits = vertex_limits(0, 0, 4294967295, 2);
    assert_eq!(
        validate_draw_indexed(0, 1, 0, 0, u32::MAX, &index_state(0), &limits, &ctx),
        Err(CommandStateError::InstanceBeyondLimit {
            last_instance: 4294967296,
            instance_limit: 4294967295,
            slot: 2,
        })
    );
}

#[test]
fn draw_indexed_precedence_index_then_instance_then_base_vertex() {
    let ctx = base_ctx();
    let limits = vertex_limits(100, 0, 3, 1);
    let state = index_state(10);

    // Index error wins over an instance error and a missing BASE_VERTEX.
    assert_eq!(
        validate_draw_indexed(11, 10, 0, 1, 5, &state, &limits, &ctx),
        Err(CommandStateError::IndexBeyondLimit {
            last_index: 11,
            index_limit: 10,
        })
    );

    // Instance error wins over the missing BASE_VERTEX gate.
    assert_eq!(
        validate_draw_indexed(1, 10, 0, 1, 5, &state, &limits, &ctx),
        Err(CommandStateError::InstanceBeyondLimit {
            last_instance: 15,
            instance_limit: 3,
            slot: 1,
        })
    );

    // Indices and instances fit, but base_vertex != 0 needs the capability.
    assert_eq!(
        validate_draw_indexed(1, 1, 0, 1, 0, &state, &limits, &ctx),
        Err(CommandStateError::MissingCapability(
            CommandCapability::BaseVertex
        ))
    );
    assert_eq!(
        validate_draw_indexed(1, 1, 0, -1, 0, &state, &limits, &ctx),
        Err(CommandStateError::MissingCapability(
            CommandCapability::BaseVertex
        ))
    );
    assert_eq!(
        validate_draw_indexed(1, 1, 0, i32::MIN, 0, &state, &limits, &ctx),
        Err(CommandStateError::MissingCapability(
            CommandCapability::BaseVertex
        ))
    );
    assert_eq!(
        validate_draw_indexed(1, 1, 0, i32::MAX, 0, &state, &limits, &ctx),
        Err(CommandStateError::MissingCapability(
            CommandCapability::BaseVertex
        ))
    );
    // base_vertex == 0 never needs the capability.
    assert_eq!(
        validate_draw_indexed(1, 1, 0, 0, 0, &state, &limits, &ctx),
        Ok(())
    );

    // Enable only BASE_VERTEX: nonzero base_vertex is accepted.
    let mut ctx = base_ctx();
    ctx.capabilities.base_vertex = true;
    assert_eq!(
        validate_draw_indexed(10, 3, 0, 1, 0, &state, &limits, &ctx),
        Ok(())
    );
    assert_eq!(
        validate_draw_indexed(10, 3, 0, -123, 0, &state, &limits, &ctx),
        Ok(())
    );
    // The MULTI_DRAW_INDIRECT_COUNT bit alone does not enable BASE_VERTEX.
    let mut ctx = base_ctx();
    ctx.capabilities.multi_draw_indirect_count = true;
    assert_eq!(
        validate_draw_indexed(1, 1, 0, 1, 0, &state, &limits, &ctx),
        Err(CommandStateError::MissingCapability(
            CommandCapability::BaseVertex
        ))
    );
}

#[test]
fn set_index_buffer_to_draw_indexed_flow() {
    let ctx = base_ctx();
    let limits = vertex_limits(0, 0, 10, 0);

    // 8 bytes of Uint16 -> limit 4.
    let binding = validate_set_index_buffer(&ibuf(8), IndexFormat::Uint16, 0, None).unwrap();
    let state = binding.index_state();
    assert_eq!(state.limit, 4);
    assert_eq!(
        validate_draw_indexed(4, 1, 0, 0, 0, &state, &limits, &ctx),
        Ok(())
    );
    assert_eq!(
        validate_draw_indexed(5, 1, 0, 0, 0, &state, &limits, &ctx),
        Err(CommandStateError::IndexBeyondLimit {
            last_index: 5,
            index_limit: 4,
        })
    );

    // 7 bytes of Uint32 -> floor(7 / 4) = limit 1.
    let binding = validate_set_index_buffer(&ibuf(7), IndexFormat::Uint32, 0, None).unwrap();
    let state = binding.index_state();
    assert_eq!(state.limit, 1);
    assert_eq!(
        validate_draw_indexed(1, 1, 0, 0, 0, &state, &limits, &ctx),
        Ok(())
    );
    assert_eq!(
        validate_draw_indexed(2, 1, 0, 0, 0, &state, &limits, &ctx),
        Err(CommandStateError::IndexBeyondLimit {
            last_index: 2,
            index_limit: 1,
        })
    );

    // Offset 4 and size 12 in a 20-byte Uint16 buffer -> 6 indices.
    let binding =
        validate_set_index_buffer(&ibuf(20), IndexFormat::Uint16, 4, Some(12)).unwrap();
    let state = binding.index_state();
    assert_eq!(state.limit, 6);
    assert_eq!(
        validate_draw_indexed(4, 1, 2, 0, 0, &state, &limits, &ctx),
        Ok(())
    );
    assert_eq!(
        validate_draw_indexed(5, 1, 2, 0, 0, &state, &limits, &ctx),
        Err(CommandStateError::IndexBeyondLimit {
            last_index: 7,
            index_limit: 6,
        })
    );

    // A zero-size binding has limit 0: any index is beyond it.
    let binding = validate_set_index_buffer(&ibuf(8), IndexFormat::Uint16, 8, None).unwrap();
    let state = binding.index_state();
    assert_eq!(state.limit, 0);
    assert_eq!(
        validate_draw_indexed(1, 0, 0, 0, 0, &state, &limits, &ctx),
        Err(CommandStateError::IndexBeyondLimit {
            last_index: 1,
            index_limit: 0,
        })
    );
}

// ===========================================================================
// Indirect draws: validate_indirect_draw / wrappers
// ===========================================================================

#[test]
fn draw_indirect_accepts_exact_fits_and_reports_info() {
    let ctx = indirect_ctx();
    assert_eq!(
        validate_draw_indirect(&indirect_buf(16), 0, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::Draw,
            count: 1,
            stride: 16,
            args_size: 16,
            offset: 0,
        })
    );
    // Offset 4 + 16 bytes ends exactly at 20.
    assert_eq!(
        validate_draw_indirect(&indirect_buf(20), 4, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::Draw,
            count: 1,
            stride: 16,
            args_size: 16,
            offset: 4,
        })
    );
    assert!(validate_draw_indirect(&indirect_buf(17), 0, &ctx).is_ok());
    assert!(validate_draw_indirect(&indirect_buf(32), 16, &ctx).is_ok());

    // One byte short at each end.
    assert_eq!(
        validate_draw_indirect(&indirect_buf(15), 0, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 0,
            args_size: 16,
            buffer_size: 15,
        })
    );
    assert_eq!(
        validate_draw_indirect(&indirect_buf(16), 4, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 4,
            args_size: 16,
            buffer_size: 16,
        })
    );
    assert_eq!(
        validate_draw_indirect(&indirect_buf(17), 4, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 4,
            args_size: 16,
            buffer_size: 17,
        })
    );
    assert_eq!(
        validate_draw_indirect(&indirect_buf(0), 0, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 0,
            args_size: 16,
            buffer_size: 0,
        })
    );
}

#[test]
fn draw_indirect_overflow_safe_bounds() {
    let ctx = indirect_ctx();
    // u64::MAX == 3 (mod 4), so aligned offsets are u64::MAX - 3, u64::MAX - 7,
    // ...; u64::MAX - 19 is 4-aligned and leaves exactly 19 bytes, so the
    // 16-byte argument fits at its start.
    assert_eq!(
        validate_draw_indirect(&indirect_buf(u64::MAX), u64::MAX - 19, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::Draw,
            count: 1,
            stride: 16,
            args_size: 16,
            offset: u64::MAX - 19,
        })
    );
    // u64::MAX - 15 is also 4-aligned, but one byte too far.
    assert_eq!(
        validate_draw_indirect(&indirect_buf(u64::MAX), u64::MAX - 15, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: u64::MAX - 15,
            args_size: 16,
            buffer_size: u64::MAX,
        })
    );
    // A small buffer with a huge aligned offset.
    assert_eq!(
        validate_draw_indirect(&indirect_buf(16), u64::MAX - 3, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: u64::MAX - 3,
            args_size: 16,
            buffer_size: 16,
        })
    );
}

#[test]
fn draw_indexed_indirect_uses_20_byte_args() {
    let ctx = indirect_ctx();
    assert_eq!(
        validate_draw_indexed_indirect(&indirect_buf(20), 0, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::DrawIndexed,
            count: 1,
            stride: 20,
            args_size: 20,
            offset: 0,
        })
    );
    assert_eq!(
        validate_draw_indexed_indirect(&indirect_buf(24), 4, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::DrawIndexed,
            count: 1,
            stride: 20,
            args_size: 20,
            offset: 4,
        })
    );
    // 20 bytes is not enough for offset 4, and 19 bytes is short at offset 0.
    assert_eq!(
        validate_draw_indexed_indirect(&indirect_buf(20), 4, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 4,
            args_size: 20,
            buffer_size: 20,
        })
    );
    assert_eq!(
        validate_draw_indexed_indirect(&indirect_buf(19), 0, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 0,
            args_size: 20,
            buffer_size: 19,
        })
    );
    assert_eq!(
        validate_draw_indexed_indirect(&indirect_buf(0), 0, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 0,
            args_size: 20,
            buffer_size: 0,
        })
    );
}

#[test]
fn multi_draw_indirect_strides_bounds_and_zero_count() {
    let ctx = indirect_ctx();
    assert_eq!(
        validate_multi_draw_indirect(&indirect_buf(32), 0, 2, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::Draw,
            count: 2,
            stride: 16,
            args_size: 32,
            offset: 0,
        })
    );
    assert_eq!(
        validate_multi_draw_indirect(&indirect_buf(48), 16, 2, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::Draw,
            count: 2,
            stride: 16,
            args_size: 32,
            offset: 16,
        })
    );
    // One byte short for two structs.
    assert_eq!(
        validate_multi_draw_indirect(&indirect_buf(31), 0, 2, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 2,
            offset: 0,
            args_size: 32,
            buffer_size: 31,
        })
    );
    assert_eq!(
        validate_multi_draw_indirect(&indirect_buf(47), 16, 2, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 2,
            offset: 16,
            args_size: 32,
            buffer_size: 47,
        })
    );

    // count == 0: allowed at offset 0 even for a zero-size buffer, with
    // args_size 0.
    assert_eq!(
        validate_multi_draw_indirect(&indirect_buf(0), 0, 0, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::Draw,
            count: 0,
            stride: 16,
            args_size: 0,
            offset: 0,
        })
    );
    assert_eq!(
        validate_multi_draw_indirect(&indirect_buf(4), 0, 0, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::Draw,
            count: 0,
            stride: 16,
            args_size: 0,
            offset: 0,
        })
    );
    assert_eq!(
        validate_multi_draw_indirect(&indirect_buf(4), 4, 0, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::Draw,
            count: 0,
            stride: 16,
            args_size: 0,
            offset: 4,
        })
    );
    // count == 0 with offset past the buffer still fails: `buffer.size -
    // args_size >= offset` is `0 >= offset`.
    assert_eq!(
        validate_multi_draw_indirect(&indirect_buf(0), 4, 0, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 0,
            offset: 4,
            args_size: 0,
            buffer_size: 0,
        })
    );
    assert_eq!(
        validate_multi_draw_indirect(&indirect_buf(4), 8, 0, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 0,
            offset: 8,
            args_size: 0,
            buffer_size: 4,
        })
    );
}

#[test]
fn multi_draw_indirect_huge_counts_report_unclamped_args_size() {
    let ctx = indirect_ctx();

    // 16 * u32::MAX = 68719476720, fits in u64.
    assert_eq!(
        validate_multi_draw_indirect(&indirect_buf(0), 0, u32::MAX, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: u32::MAX,
            offset: 0,
            args_size: 68719476720,
            buffer_size: 0,
        })
    );
    // 20 * u32::MAX = 85899345900.
    assert_eq!(
        validate_multi_draw_indexed_indirect(&indirect_buf(0), 0, u32::MAX, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: u32::MAX,
            offset: 0,
            args_size: 85899345900,
            buffer_size: 0,
        })
    );
    // And a buffer large enough (synthetic) accepts it.
    assert_eq!(
        validate_multi_draw_indexed_indirect(&indirect_buf(85899345900), 0, u32::MAX, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::DrawIndexed,
            count: u32::MAX,
            stride: 20,
            args_size: 85899345900,
            offset: 0,
        })
    );
}

#[test]
fn indirect_draw_flags_usage_alignment_precedence() {
    // Missing INDIRECT_EXECUTION wins over every other problem.
    let mut ctx = base_ctx();
    let bad_usage = BufferMetadata::new(0, BufferUsages::COPY_SRC);
    assert_eq!(
        validate_draw_indirect(&bad_usage, 1, &ctx),
        Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );
    // Other downlevel flags do not substitute for INDIRECT_EXECUTION.
    ctx.downlevel = DownlevelFlags::VIEW_FORMATS.union(DownlevelFlags::UNRESTRICTED_INDEX_BUFFER);
    assert_eq!(
        validate_draw_indirect(&indirect_buf(16), 0, &ctx),
        Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );

    // With the flag, usage wins over alignment and overrun.
    let ctx = indirect_ctx();
    assert_eq!(
        validate_draw_indirect(&bad_usage, 1, &ctx),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::COPY_SRC,
            expected: BufferUsages::INDIRECT,
        })
    );
    let vertex_usage = BufferMetadata::new(
        0,
        BufferUsages::VERTEX.union(BufferUsages::COPY_DST),
    );
    assert_eq!(
        validate_draw_indirect(&vertex_usage, 4, &ctx),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::VERTEX.union(BufferUsages::COPY_DST),
            expected: BufferUsages::INDIRECT,
        })
    );
    // Any extra usage bits are accepted when INDIRECT is present.
    let combined = BufferMetadata::new(
        16,
        BufferUsages::INDIRECT
            .union(BufferUsages::VERTEX)
            .union(BufferUsages::INDEX),
    );
    assert!(validate_draw_indirect(&combined, 0, &ctx).is_ok());

    // Alignment precedes bounds: offset 2 in a 16-byte buffer would otherwise
    // fit, and offset 2 in a 0-byte buffer would be an overrun.
    for offset in [1u64, 2, 3] {
        assert_eq!(
            validate_draw_indirect(&indirect_buf(16), offset, &ctx),
            Err(CommandStateError::UnalignedIndirectBufferOffset(offset))
        );
    }
    assert_eq!(
        validate_draw_indirect(&indirect_buf(0), 2, &ctx),
        Err(CommandStateError::UnalignedIndirectBufferOffset(2))
    );
    // Offset 4 is aligned and therefore reaches the bounds check.
    assert_eq!(
        validate_draw_indirect(&indirect_buf(0), 4, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 4,
            args_size: 16,
            buffer_size: 0,
        })
    );
}

#[test]
fn indirect_draw_zero_count_still_checks_flags_usage_and_alignment() {
    let ctx = indirect_ctx();
    // Zero count with a missing downlevel flag fails.
    assert_eq!(
        validate_multi_draw_indirect(&indirect_buf(0), 0, 0, &base_ctx()),
        Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );
    // Zero count with missing usage fails.
    assert_eq!(
        validate_multi_draw_indirect(
            &BufferMetadata::new(0, BufferUsages::COPY_SRC),
            0,
            0,
            &ctx
        ),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::COPY_SRC,
            expected: BufferUsages::INDIRECT,
        })
    );
    // Zero count with an unaligned offset fails.
    assert_eq!(
        validate_multi_draw_indirect(&indirect_buf(0), 2, 0, &ctx),
        Err(CommandStateError::UnalignedIndirectBufferOffset(2))
    );
    // Zero count at offset 0 in an empty buffer passes.
    assert!(validate_multi_draw_indirect(&indirect_buf(0), 0, 0, &ctx).is_ok());
}

#[test]
fn indirect_draw_wrappers_report_family_and_count() {
    let ctx = indirect_ctx();
    assert_eq!(
        validate_multi_draw_indexed_indirect(&indirect_buf(60), 0, 3, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::DrawIndexed,
            count: 3,
            stride: 20,
            args_size: 60,
            offset: 0,
        })
    );
    assert_eq!(
        validate_multi_draw_indirect(&indirect_buf(48), 0, 3, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::Draw,
            count: 3,
            stride: 16,
            args_size: 48,
            offset: 0,
        })
    );
    // `validate_indirect_draw` is the family-parameterised core.
    assert_eq!(
        validate_indirect_draw(DrawCommandFamily::DrawIndexed, &indirect_buf(20), 0, 1, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::DrawIndexed,
            count: 1,
            stride: 20,
            args_size: 20,
            offset: 0,
        })
    );
}

// ===========================================================================
// multi_draw_indirect_count (validate_indirect_draw_count)
// ===========================================================================

#[test]
fn multi_draw_count_accepts_valid_bindings_and_reports_info() {
    let ctx = full_ctx();
    assert_eq!(
        validate_multi_draw_indirect_count(
            &indirect_buf(16),
            0,
            &count_buf(4),
            0,
            1,
            &ctx
        ),
        Ok(IndirectDrawCountInfo {
            family: DrawCommandFamily::Draw,
            max_count: 1,
            stride: 16,
            args_size: 16,
            indirect_offset: 0,
            count_buffer_offset: 0,
            count_bytes: 4,
        })
    );
    // Count buffer offset is NOT alignment-checked: offset 1 in a 5-byte
    // count buffer holds the 4 count bytes at [1, 5).
    assert_eq!(
        validate_multi_draw_indirect_count(
            &indirect_buf(16),
            0,
            &count_buf(5),
            1,
            1,
            &ctx
        ),
        Ok(IndirectDrawCountInfo {
            family: DrawCommandFamily::Draw,
            max_count: 1,
            stride: 16,
            args_size: 16,
            indirect_offset: 0,
            count_buffer_offset: 1,
            count_bytes: 4,
        })
    );
    assert_eq!(
        validate_multi_draw_indirect_count(
            &indirect_buf(16),
            0,
            &count_buf(6),
            2,
            1,
            &ctx
        ),
        Ok(IndirectDrawCountInfo {
            family: DrawCommandFamily::Draw,
            max_count: 1,
            stride: 16,
            args_size: 16,
            indirect_offset: 0,
            count_buffer_offset: 2,
            count_bytes: 4,
        })
    );
    // Exact count-buffer end: 4 bytes at offset 0, or 8 bytes at offset 4.
    assert!(validate_multi_draw_indirect_count(
        &indirect_buf(16),
        0,
        &count_buf(4),
        0,
        1,
        &ctx
    )
    .is_ok());
    assert!(validate_multi_draw_indirect_count(
        &indirect_buf(16),
        0,
        &count_buf(8),
        4,
        1,
        &ctx
    )
    .is_ok());

    // max_count 0 still requires the count buffer to hold 4 readable bytes;
    // indirect args_size is 0 and the indirect buffer only needs offset to fit.
    assert_eq!(
        validate_multi_draw_indirect_count(
            &indirect_buf(0),
            0,
            &count_buf(4),
            0,
            0,
            &ctx
        ),
        Ok(IndirectDrawCountInfo {
            family: DrawCommandFamily::Draw,
            max_count: 0,
            stride: 16,
            args_size: 0,
            indirect_offset: 0,
            count_buffer_offset: 0,
            count_bytes: 4,
        })
    );
    // 100 draws x 16 bytes = 1600 bytes.
    assert_eq!(
        validate_multi_draw_indirect_count(
            &indirect_buf(1600),
            0,
            &count_buf(4),
            0,
            100,
            &ctx
        ),
        Ok(IndirectDrawCountInfo {
            family: DrawCommandFamily::Draw,
            max_count: 100,
            stride: 16,
            args_size: 1600,
            indirect_offset: 0,
            count_buffer_offset: 0,
            count_bytes: 4,
        })
    );
}

#[test]
fn multi_draw_count_feature_and_downlevel_precedence() {
    // 1. Missing MULTI_DRAW_INDIRECT_COUNT beats everything else.
    let mut ctx = base_ctx();
    let bad_indirect = BufferMetadata::new(0, BufferUsages::COPY_SRC);
    let bad_count = BufferMetadata::new(0, BufferUsages::COPY_DST);
    assert_eq!(
        validate_multi_draw_indirect_count(&bad_indirect, 1, &bad_count, 1, 1, &ctx),
        Err(CommandStateError::MissingCapability(
            CommandCapability::MultiDrawIndirectCount
        ))
    );

    // 2. Feature present but INDIRECT_EXECUTION missing.
    ctx.capabilities = CommandStateCapabilities::all();
    assert_eq!(
        validate_multi_draw_indirect_count(&bad_indirect, 1, &bad_count, 1, 1, &ctx),
        Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );

    // 3. Both flags present: indirect buffer usage is checked first.
    ctx.downlevel = DownlevelFlags::INDIRECT_EXECUTION;
    assert_eq!(
        validate_multi_draw_indirect_count(&bad_indirect, 1, &bad_count, 1, 1, &ctx),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::COPY_SRC,
            expected: BufferUsages::INDIRECT,
        })
    );

    // 4. Indirect usage ok, count usage missing.
    let indirect = BufferMetadata::new(16, BufferUsages::INDIRECT);
    assert_eq!(
        validate_multi_draw_indirect_count(&indirect, 1, &bad_count, 1, 1, &ctx),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::COPY_DST,
            expected: BufferUsages::INDIRECT,
        })
    );

    // 5. Both usages ok: unaligned indirect offset is next, even if the count
    // buffer bounds are also invalid.
    let count = BufferMetadata::new(4, BufferUsages::INDIRECT);
    assert_eq!(
        validate_multi_draw_indirect_count(&indirect, 1, &count, 99, 1, &ctx),
        Err(CommandStateError::UnalignedIndirectBufferOffset(1))
    );
    assert_eq!(
        validate_multi_draw_indirect_count(&indirect, 2, &count, 99, 1, &ctx),
        Err(CommandStateError::UnalignedIndirectBufferOffset(2))
    );
    assert_eq!(
        validate_multi_draw_indirect_count(&indirect, 3, &count, 99, 1, &ctx),
        Err(CommandStateError::UnalignedIndirectBufferOffset(3))
    );

    // Only the multi-draw capability is needed here; BASE_VERTEX is irrelevant.
    let mut ctx = base_ctx();
    ctx.downlevel = DownlevelFlags::INDIRECT_EXECUTION;
    ctx.capabilities.multi_draw_indirect_count = true;
    assert!(validate_multi_draw_indirect_count(&indirect, 0, &count, 0, 1, &ctx).is_ok());
}

#[test]
fn multi_draw_count_indirect_overrun_wins_over_count_buffer_bounds() {
    let ctx = full_ctx();
    let count = count_buf(4);
    // Indirect args (16) do not fit in 15 bytes; count buffer is also unusable
    // (offset 99). The indirect overrun is reported first.
    assert_eq!(
        validate_multi_draw_indirect_count(&indirect_buf(15), 0, &count, 99, 1, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 0,
            args_size: 16,
            buffer_size: 15,
        })
    );
    // max_count 3 needs 48 bytes; 47 is one short, payload count is hard-coded
    // to 1 (upstream always passes count: 1 in this error).
    assert_eq!(
        validate_multi_draw_indirect_count(
            &indirect_buf(47),
            0,
            &count_buf(0),
            0,
            3,
            &ctx
        ),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 0,
            args_size: 48,
            buffer_size: 47,
        })
    );
    // max_count 0 with offset 4 in an empty buffer: args_size 0, count 1.
    assert_eq!(
        validate_multi_draw_indirect_count(
            &indirect_buf(0),
            4,
            &count_buf(0),
            0,
            0,
            &ctx
        ),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 4,
            args_size: 0,
            buffer_size: 0,
        })
    );
    // Indexed family uses 20-byte stride: 39 bytes is one short of 40.
    assert_eq!(
        validate_multi_draw_indexed_indirect_count(
            &indirect_buf(39),
            0,
            &count_buf(0),
            0,
            2,
            &ctx
        ),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 0,
            args_size: 40,
            buffer_size: 39,
        })
    );
}

#[test]
fn multi_draw_count_buffer_bounds_and_payloads() {
    let ctx = full_ctx();
    let indirect = indirect_buf(16);
    let cases = [
        // (count_buffer_size, count_buffer_offset, expected begin_count_offset)
        (0u64, 0u64, 0u64),
        (3, 0, 0),
        (4, 1, 1),
        (4, 4, 4),
        (8, 5, 5),
        (u64::MAX, u64::MAX - 3, u64::MAX - 3),
        (u64::MAX, u64::MAX, u64::MAX),
    ];
    for (size, offset, expected_offset) in cases {
        assert_eq!(
            validate_multi_draw_indirect_count(
                &indirect,
                0,
                &count_buf(size),
                offset,
                1,
                &ctx
            ),
            Err(CommandStateError::IndirectCountBufferOverrun {
                begin_count_offset: expected_offset,
                count_bytes: 4,
                count_buffer_size: size,
            })
        );
    }

    // Valid u64 boundaries: size - 4 == offset.
    assert!(validate_multi_draw_indirect_count(
        &indirect,
        0,
        &count_buf(u64::MAX),
        u64::MAX - 4,
        1,
        &ctx
    )
    .is_ok());

    // The count-buffer check runs even when max_count is 0.
    assert_eq!(
        validate_multi_draw_indirect_count(
            &indirect_buf(0),
            0,
            &count_buf(3),
            0,
            0,
            &ctx
        ),
        Err(CommandStateError::IndirectCountBufferOverrun {
            begin_count_offset: 0,
            count_bytes: 4,
            count_buffer_size: 3,
        })
    );
}

#[test]
fn multi_draw_count_indexed_wrapper_and_large_max_count() {
    let ctx = full_ctx();
    assert_eq!(
        validate_multi_draw_indexed_indirect_count(
            &indirect_buf(40),
            0,
            &count_buf(4),
            0,
            2,
            &ctx
        ),
        Ok(IndirectDrawCountInfo {
            family: DrawCommandFamily::DrawIndexed,
            max_count: 2,
            stride: 20,
            args_size: 40,
            indirect_offset: 0,
            count_buffer_offset: 0,
            count_bytes: 4,
        })
    );
    // 20 * u32::MAX = 85899345900 fits in u64.
    assert_eq!(
        validate_multi_draw_indexed_indirect_count(
            &indirect_buf(85899345900),
            0,
            &count_buf(4),
            0,
            u32::MAX,
            &ctx
        ),
        Ok(IndirectDrawCountInfo {
            family: DrawCommandFamily::DrawIndexed,
            max_count: u32::MAX,
            stride: 20,
            args_size: 85899345900,
            indirect_offset: 0,
            count_buffer_offset: 0,
            count_bytes: 4,
        })
    );
    // 16 * u32::MAX = 68719476720; one byte short fails.
    assert_eq!(
        validate_multi_draw_indirect_count(
            &indirect_buf(68719476719),
            0,
            &count_buf(4),
            0,
            u32::MAX,
            &ctx
        ),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 0,
            args_size: 68719476720,
            buffer_size: 68719476719,
        })
    );

    // Offset 4 with 2 indexed structs: 4 + 40 = 44 bytes exact.
    assert_eq!(
        validate_multi_draw_indexed_indirect_count(
            &indirect_buf(44),
            4,
            &count_buf(4),
            0,
            2,
            &ctx
        ),
        Ok(IndirectDrawCountInfo {
            family: DrawCommandFamily::DrawIndexed,
            max_count: 2,
            stride: 20,
            args_size: 40,
            indirect_offset: 4,
            count_buffer_offset: 0,
            count_bytes: 4,
        })
    );
}

#[test]
fn multi_draw_count_direct_core_matches_wrappers() {
    let ctx = full_ctx();
    let info = validate_indirect_draw_count(
        DrawCommandFamily::DrawIndexed,
        &indirect_buf(20),
        0,
        &count_buf(4),
        0,
        1,
        &ctx,
    )
    .unwrap();
    assert_eq!(info.family, DrawCommandFamily::DrawIndexed);
    assert_eq!(info.stride, 20);
    assert_eq!(info.args_size, 20);

    // The direct core also validates flags in the same order.
    assert_eq!(
        validate_indirect_draw_count(
            DrawCommandFamily::Draw,
            &indirect_buf(16),
            0,
            &count_buf(4),
            0,
            1,
            &base_ctx()
        ),
        Err(CommandStateError::MissingCapability(
            CommandCapability::MultiDrawIndirectCount
        ))
    );
}

// ===========================================================================
// dispatch_workgroups (validate_dispatch_workgroups)
// ===========================================================================

#[test]
fn dispatch_workgroups_accepts_dimensions_up_to_limit() {
    let ctx = base_ctx();
    assert_eq!(validate_dispatch_workgroups([0, 0, 0], &ctx), Ok(()));
    assert_eq!(validate_dispatch_workgroups([1, 1, 1], &ctx), Ok(()));
    // Equality with the default limit 65535 is allowed on every dimension.
    assert_eq!(
        validate_dispatch_workgroups([65535, 65535, 65535], &ctx),
        Ok(())
    );
    assert_eq!(
        validate_dispatch_workgroups([65535, 0, 65535], &ctx),
        Ok(())
    );
    // There is no total-count/product check (unlike mesh/task workgroups):
    // 65535^3 is accepted.
    assert_eq!(
        validate_dispatch_workgroups([65535, 65535, 65535], &ctx),
        Ok(())
    );
}

#[test]
fn dispatch_workgroups_reports_each_exceeding_dimension_with_full_payload() {
    let ctx = base_ctx();
    assert_eq!(
        validate_dispatch_workgroups([65536, 0, 0], &ctx),
        Err(CommandStateError::InvalidGroupSize {
            current: [65536, 0, 0],
            limit: 65535,
        })
    );
    assert_eq!(
        validate_dispatch_workgroups([0, 65536, 0], &ctx),
        Err(CommandStateError::InvalidGroupSize {
            current: [0, 65536, 0],
            limit: 65535,
        })
    );
    assert_eq!(
        validate_dispatch_workgroups([0, 0, 65536], &ctx),
        Err(CommandStateError::InvalidGroupSize {
            current: [0, 0, 65536],
            limit: 65535,
        })
    );
    assert_eq!(
        validate_dispatch_workgroups([1, 2, 70000], &ctx),
        Err(CommandStateError::InvalidGroupSize {
            current: [1, 2, 70000],
            limit: 65535,
        })
    );
    assert_eq!(
        validate_dispatch_workgroups([u32::MAX, u32::MAX, u32::MAX], &ctx),
        Err(CommandStateError::InvalidGroupSize {
            current: [u32::MAX, u32::MAX, u32::MAX],
            limit: 65535,
        })
    );
}

#[test]
fn dispatch_workgroups_custom_limits_and_zero_boundary() {
    let ctx = ctx_with_workgroup_limit(3);
    assert_eq!(validate_dispatch_workgroups([3, 3, 3], &ctx), Ok(()));
    assert_eq!(
        validate_dispatch_workgroups([3, 4, 3], &ctx),
        Err(CommandStateError::InvalidGroupSize {
            current: [3, 4, 3],
            limit: 3,
        })
    );
    assert_eq!(
        validate_dispatch_workgroups([4, 0, 0], &ctx),
        Err(CommandStateError::InvalidGroupSize {
            current: [4, 0, 0],
            limit: 3,
        })
    );

    // Limit 0: only an all-zero dispatch is valid.
    let ctx0 = ctx_with_workgroup_limit(0);
    assert_eq!(validate_dispatch_workgroups([0, 0, 0], &ctx0), Ok(()));
    assert_eq!(
        validate_dispatch_workgroups([1, 0, 0], &ctx0),
        Err(CommandStateError::InvalidGroupSize {
            current: [1, 0, 0],
            limit: 0,
        })
    );
    assert_eq!(
        validate_dispatch_workgroups([0, 1, 0], &ctx0),
        Err(CommandStateError::InvalidGroupSize {
            current: [0, 1, 0],
            limit: 0,
        })
    );
    assert_eq!(
        validate_dispatch_workgroups([0, 0, 1], &ctx0),
        Err(CommandStateError::InvalidGroupSize {
            current: [0, 0, 1],
            limit: 0,
        })
    );

    // u32::MAX limit accepts every possible dimension; one below rejects
    // u32::MAX.
    let ctx_max = ctx_with_workgroup_limit(u32::MAX);
    assert_eq!(
        validate_dispatch_workgroups([u32::MAX, u32::MAX, u32::MAX], &ctx_max),
        Ok(())
    );
    let ctx_max_minus_one = ctx_with_workgroup_limit(u32::MAX - 1);
    assert_eq!(
        validate_dispatch_workgroups([u32::MAX, 0, 0], &ctx_max_minus_one),
        Err(CommandStateError::InvalidGroupSize {
            current: [u32::MAX, 0, 0],
            limit: u32::MAX - 1,
        })
    );
    assert_eq!(
        validate_dispatch_workgroups(
            [u32::MAX - 1, u32::MAX - 1, u32::MAX - 1],
            &ctx_max_minus_one
        ),
        Ok(())
    );
}

// ===========================================================================
// dispatch_workgroups_indirect (validate_dispatch_workgroups_indirect)
// ===========================================================================

#[test]
fn dispatch_indirect_accepts_exact_12_byte_fit() {
    let ctx = indirect_ctx();
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(12), 0, &ctx),
        Ok(())
    );
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(16), 4, &ctx),
        Ok(())
    );
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(20), 8, &ctx),
        Ok(())
    );
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(100), 80, &ctx),
        Ok(())
    );

    // One byte short at the start, at offset 4, and at offset 8.
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(11), 0, &ctx),
        Err(CommandStateError::DispatchIndirectBufferOverrun {
            args_size: 12,
            offset: 0,
            buffer_size: 11,
        })
    );
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(15), 4, &ctx),
        Err(CommandStateError::DispatchIndirectBufferOverrun {
            args_size: 12,
            offset: 4,
            buffer_size: 15,
        })
    );
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(19), 8, &ctx),
        Err(CommandStateError::DispatchIndirectBufferOverrun {
            args_size: 12,
            offset: 8,
            buffer_size: 19,
        })
    );
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(12), 4, &ctx),
        Err(CommandStateError::DispatchIndirectBufferOverrun {
            args_size: 12,
            offset: 4,
            buffer_size: 12,
        })
    );
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(0), 0, &ctx),
        Err(CommandStateError::DispatchIndirectBufferOverrun {
            args_size: 12,
            offset: 0,
            buffer_size: 0,
        })
    );
}

#[test]
fn dispatch_indirect_flag_usage_alignment_precedence() {
    let bad_usage = BufferMetadata::new(0, BufferUsages::COPY_SRC);

    // Missing INDIRECT_EXECUTION wins over missing usage, alignment and size.
    let mut ctx = base_ctx();
    assert_eq!(
        validate_dispatch_workgroups_indirect(&bad_usage, 1, &ctx),
        Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );
    ctx.downlevel = DownlevelFlags::VIEW_FORMATS;
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(12), 0, &ctx),
        Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );

    // With the flag: usage wins over alignment and overrun.
    let ctx = indirect_ctx();
    assert_eq!(
        validate_dispatch_workgroups_indirect(&bad_usage, 1, &ctx),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::COPY_SRC,
            expected: BufferUsages::INDIRECT,
        })
    );
    let no_indirect = BufferMetadata::new(
        100,
        BufferUsages::UNIFORM.union(BufferUsages::STORAGE),
    );
    assert_eq!(
        validate_dispatch_workgroups_indirect(&no_indirect, 0, &ctx),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::UNIFORM.union(BufferUsages::STORAGE),
            expected: BufferUsages::INDIRECT,
        })
    );
    // Any extra usage bits are fine when INDIRECT is present.
    let combined = BufferMetadata::new(
        12,
        BufferUsages::INDIRECT
            .union(BufferUsages::UNIFORM)
            .union(BufferUsages::COPY_DST),
    );
    assert_eq!(
        validate_dispatch_workgroups_indirect(&combined, 0, &ctx),
        Ok(())
    );

    // Alignment is checked before bounds.
    for offset in [1u64, 2, 3, 5, 6, 7] {
        assert_eq!(
            validate_dispatch_workgroups_indirect(&indirect_buf(12), offset, &ctx),
            Err(CommandStateError::UnalignedIndirectBufferOffset(offset))
        );
    }
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(0), 2, &ctx),
        Err(CommandStateError::UnalignedIndirectBufferOffset(2))
    );
    // Offset 4 is aligned and reaches the overrun check.
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(12), 4, &ctx),
        Err(CommandStateError::DispatchIndirectBufferOverrun {
            args_size: 12,
            offset: 4,
            buffer_size: 12,
        })
    );

    // Other downlevel flags may accompany INDIRECT_EXECUTION.
    let mut ctx = indirect_ctx();
    ctx.downlevel = ctx.downlevel.union(DownlevelFlags::VIEW_FORMATS);
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(12), 0, &ctx),
        Ok(())
    );
}

#[test]
fn dispatch_indirect_overflow_safe_bounds() {
    let ctx = indirect_ctx();
    // u64::MAX - 15 is 4-aligned; buffer.size - 12 = u64::MAX - 12 >=
    // u64::MAX - 15, so 12 bytes fit.
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(u64::MAX), u64::MAX - 15, &ctx),
        Ok(())
    );
    // u64::MAX - 11 is 4-aligned, but one byte too far.
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(u64::MAX), u64::MAX - 11, &ctx),
        Err(CommandStateError::DispatchIndirectBufferOverrun {
            args_size: 12,
            offset: u64::MAX - 11,
            buffer_size: u64::MAX,
        })
    );
    // Small buffer + huge aligned offset.
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(12), u64::MAX - 3, &ctx),
        Err(CommandStateError::DispatchIndirectBufferOverrun {
            args_size: 12,
            offset: u64::MAX - 3,
            buffer_size: 12,
        })
    );
    // Buffer size 11 at a huge offset: subtraction is skipped by the short
    // buffer check and the payload still reports the full size.
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(11), u64::MAX - 3, &ctx),
        Err(CommandStateError::DispatchIndirectBufferOverrun {
            args_size: 12,
            offset: u64::MAX - 3,
            buffer_size: 11,
        })
    );
}

#[test]
fn dispatch_does_not_consult_capabilities_or_features() {
    let mut ctx = base_ctx();
    ctx.capabilities = CommandStateCapabilities::empty();
    ctx.features = Features::empty();
    assert_eq!(
        validate_dispatch_workgroups([65535, 65535, 65535], &ctx),
        Ok(())
    );
    // dispatch_workgroups has no downlevel requirement either.
    let mut ctx = base_ctx();
    ctx.downlevel = DownlevelFlags::empty();
    assert_eq!(
        validate_dispatch_workgroups_indirect(&indirect_buf(12), 0, &ctx),
        Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );
}

// ===========================================================================
// Integrated set_buffer -> limits -> draw flows
// ===========================================================================

#[test]
fn vertex_buffers_to_vertex_limits_to_draw_flow() {
    let ctx = base_ctx();
    // Pipeline steps: slot 0 vertex-rate stride 12 / last_stride 8; slot 1
    // instance-rate stride 4 / last_stride 4.
    let steps = [Some(vertex_step(12, 8)), Some(instance_step(4, 4))];

    let b0 = validate_set_vertex_buffer(0, Some(&vbuf(20)), 0, None, &ctx)
        .unwrap()
        .unwrap();
    let b1 = validate_set_vertex_buffer(1, Some(&vbuf(8)), 0, None, &ctx)
        .unwrap()
        .unwrap();
    assert_eq!(b0.range, BufferRange::new(0, 20));
    assert_eq!(b1.range, BufferRange::new(0, 8));

    // Slot 0: (20 - 8) / 12 + 1 = 2 vertices. Slot 1: (8 - 4) / 4 + 1 = 2
    // instances.
    let limits = VertexLimits::new(&[Some(b0.size()), Some(b1.size())], &steps);
    assert_eq!(limits.vertex_limit, 2);
    assert_eq!(limits.vertex_limit_slot, 0);
    assert_eq!(limits.instance_limit, 2);
    assert_eq!(limits.instance_limit_slot, 1);

    assert_eq!(validate_draw(2, 2, 0, 0, &limits), Ok(()));
    assert_eq!(
        validate_draw(2, 2, 1, 0, &limits),
        Err(CommandStateError::VertexBeyondLimit {
            last_vertex: 3,
            vertex_limit: 2,
            slot: 0,
        })
    );
    assert_eq!(
        validate_draw(2, 2, 0, 1, &limits),
        Err(CommandStateError::InstanceBeyondLimit {
            last_instance: 3,
            instance_limit: 2,
            slot: 1,
        })
    );

    // Narrowing the vertex binding with an explicit size: offset 4, size 16
    // gives a 16-byte range -> (16 - 8) / 12 + 1 = 1 vertex.
    let b0 = validate_set_vertex_buffer(0, Some(&vbuf(32)), 4, Some(16), &ctx)
        .unwrap()
        .unwrap();
    assert_eq!(b0.range, BufferRange::new(4, 20));
    let limits = VertexLimits::new(&[Some(b0.size()), Some(b1.size())], &steps);
    assert_eq!(limits.vertex_limit, 1);
    assert_eq!(validate_draw(1, 2, 0, 0, &limits), Ok(()));
    assert_eq!(
        validate_draw(2, 2, 0, 0, &limits),
        Err(CommandStateError::VertexBeyondLimit {
            last_vertex: 2,
            vertex_limit: 1,
            slot: 0,
        })
    );

    // A zero-size binding gives vertex_limit 0: only an empty draw fits.
    let zero = validate_set_vertex_buffer(0, Some(&vbuf(20)), 20, None, &ctx)
        .unwrap()
        .unwrap();
    assert_eq!(zero.range, BufferRange::new(20, 20));
    assert_eq!(zero.size(), 0);
    let limits = VertexLimits::new(&[Some(zero.size()), Some(b1.size())], &steps);
    assert_eq!(limits.vertex_limit, 0);
    assert_eq!(validate_draw(0, 2, 0, 0, &limits), Ok(()));
    assert_eq!(
        validate_draw(1, 2, 0, 0, &limits),
        Err(CommandStateError::VertexBeyondLimit {
            last_vertex: 1,
            vertex_limit: 0,
            slot: 0,
        })
    );

    // Unbinding a pipeline-required slot leaves a missing buffer; upstream's
    // VertexLimits::new returns the default sentinel in that case.
    assert_eq!(
        validate_set_vertex_buffer(1, None, 0, None, &ctx),
        Ok(None)
    );
    let limits = VertexLimits::new(&[Some(20), None], &steps);
    assert_eq!(limits, VertexLimits::default());
}

#[test]
fn index_buffer_and_vertex_buffers_to_draw_indexed_flow() {
    let ctx = base_ctx();

    // Index buffer: 12-byte Uint16 buffer, range [2, 10) -> 4 indices.
    let index_binding =
        validate_set_index_buffer(&ibuf(12), IndexFormat::Uint16, 2, Some(8)).unwrap();
    assert_eq!(index_binding.range, BufferRange::new(2, 10));
    assert_eq!(index_binding.index_limit, 4);
    let state = index_binding.index_state();
    assert_eq!(state.limit, 4);
    assert_eq!(state.buffer_format, Some(IndexFormat::Uint16));

    // Instance buffer for 2 instances; vertex_limit is irrelevant to indexed
    // draws (set to a tiny value on purpose).
    let instance_binding = validate_set_vertex_buffer(1, Some(&vbuf(8)), 0, None, &ctx)
        .unwrap()
        .unwrap();
    let steps = [Some(vertex_step(4, 0)), Some(instance_step(4, 4))];
    let limits = VertexLimits::new(
        &[Some(0), Some(instance_binding.size())],
        &steps,
    );
    assert_eq!(limits.instance_limit, 2);
    assert_eq!(limits.vertex_limit, 1);

    // 4 indices from first_index 0, base_vertex 0, 2 instances: valid.
    assert_eq!(
        validate_draw_indexed(4, 2, 0, 0, 0, &state, &limits, &ctx),
        Ok(())
    );
    // Index range beyond the resolved binding: IndexBeyondLimit.
    assert_eq!(
        validate_draw_indexed(5, 2, 0, 0, 0, &state, &limits, &ctx),
        Err(CommandStateError::IndexBeyondLimit {
            last_index: 5,
            index_limit: 4,
        })
    );
    // Instance range beyond the binding.
    assert_eq!(
        validate_draw_indexed(4, 2, 0, 0, 1, &state, &limits, &ctx),
        Err(CommandStateError::InstanceBeyondLimit {
            last_instance: 3,
            instance_limit: 2,
            slot: 1,
        })
    );
    // Nonzero base_vertex without the capability fails after index/instance.
    assert_eq!(
        validate_draw_indexed(4, 2, 0, 7, 0, &state, &limits, &ctx),
        Err(CommandStateError::MissingCapability(
            CommandCapability::BaseVertex
        ))
    );
    // Enabling BASE_VERTEX allows the same draw.
    let mut ctx = base_ctx();
    ctx.capabilities.base_vertex = true;
    assert_eq!(
        validate_draw_indexed(4, 2, 0, 7, 0, &state, &limits, &ctx),
        Ok(())
    );

    // Replacing the index buffer updates the state (a zero-size binding has
    // index limit 0).
    let zero_binding =
        validate_set_index_buffer(&ibuf(12), IndexFormat::Uint16, 12, None).unwrap();
    let state = zero_binding.index_state();
    assert_eq!(state.limit, 0);
    assert_eq!(
        validate_draw_indexed(1, 0, 0, 0, 0, &state, &limits, &base_ctx()),
        Err(CommandStateError::IndexBeyondLimit {
            last_index: 1,
            index_limit: 0,
        })
    );
}

#[test]
fn capability_error_payloads_are_stable() {
    // Pin the exact capability names so a future refactor cannot silently
    // change which upstream flag is reported as missing.
    assert_eq!(
        format!("{:?}", CommandCapability::MultiDrawIndirectCount),
        "MultiDrawIndirectCount"
    );
    assert_eq!(format!("{:?}", CommandCapability::BaseVertex), "BaseVertex");
    let err = validate_draw_indexed(
        0,
        0,
        0,
        1,
        0,
        &index_state(0),
        &vertex_limits(u64::MAX, 0, u64::MAX, 0),
        &base_ctx(),
    )
    .unwrap_err();
    assert_eq!(
        err,
        CommandStateError::MissingCapability(CommandCapability::BaseVertex)
    );
}

// ===========================================================================
// Mesh/task draw validation: WorkgroupSizeCheck, multiview gate, draw_mesh_tasks
// ===========================================================================

#[test]
fn workgroup_size_check_arithmetic_and_boundaries() {
    // 2 * 3 * 4 = 24: every dimension and the total are below the limits.
    assert_eq!(workgroup_check([2, 3, 4], [10, 10, 10], 100), Ok(24));
    // Equality at both the per-dimension and total limits is allowed.
    assert_eq!(workgroup_check([10, 10, 1], [10, 10, 10], 100), Ok(100));

    // Total-only violation: every dimension is within its per-dimension limit.
    assert_eq!(
        workgroup_check([10, 10, 2], [10, 10, 10], 100),
        Err(InvalidWorkgroupSizeError::LimitExceeded {
            dimensions: [10, 10, 2],
            per_dimension_limits: [10, 10, 10],
            per_dimension_limits_desc: "per_dimension_limits_desc",
            total: 200,
            total_limit: 100,
            total_limit_desc: "total_limit_desc",
        })
    );

    // Per-dimension-only violation: the total is within the total limit, but
    // the error still reports the computed total.
    assert_eq!(
        workgroup_check([11, 10, 1], [10, 10, 10], 100),
        Err(InvalidWorkgroupSizeError::LimitExceeded {
            dimensions: [11, 10, 1],
            per_dimension_limits: [10, 10, 10],
            per_dimension_limits_desc: "per_dimension_limits_desc",
            total: 110,
            total_limit: 100,
            total_limit_desc: "total_limit_desc",
        })
    );

    // Both conditions at once still yield one error with the full payload and
    // the unclamped (but saturating) product.
    assert_eq!(
        workgroup_check([11, 10, 2], [10, 10, 10], 100),
        Err(InvalidWorkgroupSizeError::LimitExceeded {
            dimensions: [11, 10, 2],
            per_dimension_limits: [10, 10, 10],
            per_dimension_limits_desc: "per_dimension_limits_desc",
            total: 220,
            total_limit: 100,
            total_limit_desc: "total_limit_desc",
        })
    );

    // Zero dimensions are accepted by this helper and make the product zero,
    // even when the total limit is zero (`[10, 0, 10]` → total 0).
    assert_eq!(workgroup_check([0, 0, 0], [10, 10, 10], 100), Ok(0));
    assert_eq!(workgroup_check([10, 0, 10], [10, 10, 10], 0), Ok(0));

    // A zero total does not bypass the per-dimension check.
    assert_eq!(
        workgroup_check([0, 11, 0], [10, 10, 10], 100),
        Err(InvalidWorkgroupSizeError::LimitExceeded {
            dimensions: [0, 11, 0],
            per_dimension_limits: [10, 10, 10],
            per_dimension_limits_desc: "per_dimension_limits_desc",
            total: 0,
            total_limit: 100,
            total_limit_desc: "total_limit_desc",
        })
    );

    // Saturation quirk preserved from upstream: the product saturates to
    // u32::MAX, so a u32::MAX total limit does not see it as "invalid_total".
    // With all per-dimension limits also u32::MAX the check succeeds.
    assert_eq!(
        workgroup_check(
            [u32::MAX, u32::MAX, u32::MAX],
            [u32::MAX, u32::MAX, u32::MAX],
            u32::MAX
        ),
        Ok(u32::MAX)
    );
    assert_eq!(
        workgroup_check(
            [u32::MAX, u32::MAX, 2],
            [u32::MAX, u32::MAX, u32::MAX],
            u32::MAX - 1
        ),
        Err(InvalidWorkgroupSizeError::LimitExceeded {
            dimensions: [u32::MAX, u32::MAX, 2],
            per_dimension_limits: [u32::MAX, u32::MAX, u32::MAX],
            per_dimension_limits_desc: "per_dimension_limits_desc",
            total: u32::MAX,
            total_limit: u32::MAX - 1,
            total_limit_desc: "total_limit_desc",
        })
    );
    // The same saturated product fails the per-dimension check when only the
    // total limit is u32::MAX.
    assert_eq!(
        workgroup_check(
            [u32::MAX, u32::MAX, u32::MAX],
            [10, 10, 10],
            u32::MAX
        ),
        Err(InvalidWorkgroupSizeError::LimitExceeded {
            dimensions: [u32::MAX, u32::MAX, u32::MAX],
            per_dimension_limits: [10, 10, 10],
            per_dimension_limits_desc: "per_dimension_limits_desc",
            total: u32::MAX,
            total_limit: u32::MAX,
            total_limit_desc: "total_limit_desc",
        })
    );
}

#[test]
fn mesh_task_workgroup_limits_select_task_or_mesh_limits() {
    // Recommended upstream mesh-shader limits:
    //   mesh-only: per-dimension 1024, total 1024
    //   task shader: per-dimension 65535, total 1 << 22
    let ctx = mesh_ctx();

    // Mesh-only pipeline: dimensions and total below 1024.
    assert_eq!(validate_draw_mesh_tasks([1, 1, 1], false, None, &ctx), Ok(1));
    assert_eq!(
        validate_draw_mesh_tasks([1024, 1, 1], false, None, &ctx),
        Ok(1024)
    );
    assert_eq!(
        validate_draw_mesh_tasks([512, 2, 1], false, None, &ctx),
        Ok(1024)
    );
    // Total-only violation: each dimension is <= 1024 but the product is 1028.
    assert_eq!(
        validate_draw_mesh_tasks([2, 2, 257], false, None, &ctx),
        Err(mesh_limit_exceeded([2, 2, 257], 1024, 1028, 1024))
    );
    // Per-dimension-only violation: 1025 > 1024 even though the total is only
    // 1025, and the payload reports both `total` and `total_limit`.
    assert_eq!(
        validate_draw_mesh_tasks([1025, 1, 1], false, None, &ctx),
        Err(mesh_limit_exceeded([1025, 1, 1], 1024, 1025, 1024))
    );

    // Task-shader pipeline: the same limits are 65535 / 1 << 22.
    assert_eq!(
        validate_draw_mesh_tasks([65535, 1, 1], true, None, &ctx),
        Ok(65535)
    );
    assert_eq!(
        validate_draw_mesh_tasks([1024, 4096, 1], true, None, &ctx),
        Ok(4194304)
    );
    assert_eq!(
        validate_draw_mesh_tasks([2000, 1, 1], true, None, &ctx),
        Ok(2000)
    );
    assert_eq!(
        validate_draw_mesh_tasks([65536, 1, 1], true, None, &ctx),
        Err(mesh_limit_exceeded([65536, 1, 1], 65535, 65536, 4194304))
    );
    // 2048 * 2048 * 2 = 8388608 > 1 << 22, while every dimension is <= 65535.
    assert_eq!(
        validate_draw_mesh_tasks([2048, 2048, 2], true, None, &ctx),
        Err(mesh_limit_exceeded(
            [2048, 2048, 2],
            65535,
            8388608,
            4194304
        ))
    );

    // Crossing the `has_task_shader` switch flips the outcome for the same
    // counts: [1025,1,1] is fine with a task shader, [65535,1,1] is not
    // mesh-only.
    assert_eq!(
        validate_draw_mesh_tasks([1025, 1, 1], true, None, &ctx),
        Ok(1025)
    );
    assert_eq!(
        validate_draw_mesh_tasks([65535, 1, 1], false, None, &ctx),
        Err(mesh_limit_exceeded([65535, 1, 1], 1024, 65535, 1024))
    );
}

#[test]
fn mesh_task_zero_counts_and_default_limits() {
    // `Limits::defaults()` has all four mesh/task workgroup limits at zero:
    // a zero total passes (0 <= 0 and all dimensions 0 <= 0) and any non-zero
    // dimension fails the per-dimension check, even though the total is 0.
    let defaults = CommandStateContext::default();
    assert_eq!(
        validate_draw_mesh_tasks([0, 0, 0], false, None, &defaults),
        Ok(0)
    );
    assert_eq!(
        validate_draw_mesh_tasks([0, 0, 0], true, None, &defaults),
        Ok(0)
    );
    assert_eq!(
        validate_draw_mesh_tasks([1, 0, 0], false, None, &defaults),
        Err(mesh_limit_exceeded([1, 0, 0], 0, 0, 0))
    );
    assert_eq!(
        validate_draw_mesh_tasks([0, 0, 1], true, None, &defaults),
        Err(mesh_limit_exceeded([0, 0, 1], 0, 0, 0))
    );

    let ctx = mesh_ctx();
    assert_eq!(
        validate_draw_mesh_tasks([0, 0, 0], false, None, &ctx),
        Ok(0)
    );
    // A zero dimension puts the total at 0; the other dimensions are still
    // checked against the per-dimension limit.
    assert_eq!(
        validate_draw_mesh_tasks([0, 1024, 0], false, None, &ctx),
        Ok(0)
    );
    assert_eq!(
        validate_draw_mesh_tasks([0, 1025, 0], false, None, &ctx),
        Err(mesh_limit_exceeded([0, 1025, 0], 1024, 0, 1024))
    );
    assert_eq!(
        validate_draw_mesh_tasks([0, 65535, 0], true, None, &ctx),
        Ok(0)
    );
    assert_eq!(
        validate_draw_mesh_tasks([0, 65536, 0], true, None, &ctx),
        Err(mesh_limit_exceeded([0, 65536, 0], 65535, 0, 4194304))
    );
}

#[test]
fn mesh_task_draw_does_not_consult_compute_or_other_branch_limits() {
    // The compute dispatch limit `max_compute_workgroups_per_dimension` is
    // never read by `draw_mesh_tasks`.
    let mut ctx = mesh_ctx();
    ctx.limits.max_compute_workgroups_per_dimension = 1;
    assert_eq!(
        validate_draw_mesh_tasks([1024, 1, 1], false, None, &ctx),
        Ok(1024)
    );
    ctx.limits.max_compute_workgroups_per_dimension = 0;
    assert_eq!(
        validate_draw_mesh_tasks([1, 1, 1], true, None, &ctx),
        Ok(1)
    );

    // Task-shader limits do not leak into a mesh-only pipeline and vice versa.
    let mut custom = ctx_with_mesh_workgroup_limits(false, 7, 100);
    custom.limits.max_task_workgroups_per_dimension = 1;
    custom.limits.max_task_workgroup_total_count = 1;
    assert_eq!(
        validate_draw_mesh_tasks([7, 1, 1], false, None, &custom),
        Ok(7)
    );
    assert_eq!(
        validate_draw_mesh_tasks([7, 1, 1], true, None, &custom),
        Err(mesh_limit_exceeded([7, 1, 1], 1, 7, 1))
    );

    let mut custom = ctx_with_mesh_workgroup_limits(true, 7, 100);
    custom.limits.max_mesh_workgroups_per_dimension = 1;
    custom.limits.max_mesh_workgroup_total_count = 1;
    assert_eq!(
        validate_draw_mesh_tasks([7, 1, 1], true, None, &custom),
        Ok(7)
    );
    assert_eq!(
        validate_draw_mesh_tasks([7, 1, 1], false, None, &custom),
        Err(mesh_limit_exceeded([7, 1, 1], 1, 7, 1))
    );
}

#[test]
fn mesh_task_saturation_preserves_upstream_quirk() {
    // Product `u32::MAX * u32::MAX * 2` saturates to u32::MAX. With
    // `total_limit == u32::MAX` upstream sees `total > total_limit` as false
    // and accepts the draw, returning the saturated total.
    let ctx = ctx_with_mesh_workgroup_limits(true, u32::MAX, u32::MAX);
    assert_eq!(
        validate_draw_mesh_tasks([u32::MAX, u32::MAX, 2], true, None, &ctx),
        Ok(u32::MAX)
    );

    // Lowering the total limit by one makes the same saturated total fail.
    let ctx = ctx_with_mesh_workgroup_limits(true, u32::MAX, u32::MAX - 1);
    assert_eq!(
        validate_draw_mesh_tasks([u32::MAX, u32::MAX, 2], true, None, &ctx),
        Err(mesh_limit_exceeded(
            [u32::MAX, u32::MAX, 2],
            u32::MAX,
            u32::MAX,
            u32::MAX - 1
        ))
    );

    // A small per-dimension limit still rejects the saturated product.
    let ctx = ctx_with_mesh_workgroup_limits(true, 10, u32::MAX);
    assert_eq!(
        validate_draw_mesh_tasks([u32::MAX, u32::MAX, u32::MAX], true, None, &ctx),
        Err(mesh_limit_exceeded(
            [u32::MAX, u32::MAX, u32::MAX],
            10,
            u32::MAX,
            u32::MAX
        ))
    );
}

#[test]
fn mesh_draw_multiview_gate_covers_feature_and_highest_view() {
    // No mask: always valid, even without the feature and with a zero limit.
    let defaults = CommandStateContext::default();
    assert_eq!(validate_mesh_draw_multiview(None, &defaults), Ok(()));

    // Mask present with the feature off and the default zero limit.
    assert_eq!(
        validate_mesh_draw_multiview(Some(1), &defaults),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 0,
            max_multiviews: 0,
        })
    );
    // `Some(0)` is unrepresentable upstream (NonZeroU32) and is totalized as
    // `None` here: no view is selected, so the gate passes.
    assert_eq!(validate_mesh_draw_multiview(Some(0), &defaults), Ok(()));

    // Feature enabled but no allowed view count.
    assert_eq!(
        validate_mesh_draw_multiview(Some(1), &ctx_with_mesh_multiview(0, true)),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 0,
            max_multiviews: 0,
        })
    );
    // Feature disabled even though the view count would allow the mask:
    // upstream combines both conditions into one error, and `max_multiviews`
    // reports the configured limit (8), not zero.
    assert_eq!(
        validate_mesh_draw_multiview(Some(1), &ctx_with_mesh_multiview(8, false)),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 0,
            max_multiviews: 8,
        })
    );

    // Feature on, limit 8: highest set bit must be < 8.
    let ctx = ctx_with_mesh_multiview(8, true);
    assert_eq!(validate_mesh_draw_multiview(Some(1), &ctx), Ok(())); // bit 0
    assert_eq!(validate_mesh_draw_multiview(Some(2), &ctx), Ok(())); // bit 1
    assert_eq!(validate_mesh_draw_multiview(Some(3), &ctx), Ok(())); // bits 0,1
    assert_eq!(validate_mesh_draw_multiview(Some(7), &ctx), Ok(())); // bits 0..2
    assert_eq!(validate_mesh_draw_multiview(Some(255), &ctx), Ok(())); // bits 0..7
    assert_eq!(validate_mesh_draw_multiview(Some(128), &ctx), Ok(())); // bit 7
    assert_eq!(
        validate_mesh_draw_multiview(Some(256), &ctx),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 8,
            max_multiviews: 8,
        })
    );
    assert_eq!(
        validate_mesh_draw_multiview(Some(1u32 << 31), &ctx),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 31,
            max_multiviews: 8,
        })
    );

    // Boundary: limit == highest bit fails; limit == highest bit + 1 passes.
    let ctx = ctx_with_mesh_multiview(7, true);
    assert_eq!(
        validate_mesh_draw_multiview(Some(64), &ctx),
        Ok(())
    ); // highest bit 6 < 7
    assert_eq!(
        validate_mesh_draw_multiview(Some(128), &ctx),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 7,
            max_multiviews: 7,
        })
    );
    let ctx = ctx_with_mesh_multiview(32, true);
    assert_eq!(validate_mesh_draw_multiview(Some(1u32 << 31), &ctx), Ok(()));
    let ctx = ctx_with_mesh_multiview(u32::MAX, true);
    assert_eq!(validate_mesh_draw_multiview(Some(u32::MAX), &ctx), Ok(()));
}

#[test]
fn mesh_draw_multiview_precedes_workgroup_limits() {
    // Multiview is checked before the WorkgroupSizeCheck (upstream order).
    // Feature off with a within-range mask: the multiview error wins over any
    // workgroup overrun.
    let mut ctx = mesh_ctx();
    ctx.limits.max_mesh_multiview_view_count = 8;
    assert_eq!(
        validate_draw_mesh_tasks([5000, 1, 1], false, Some(1), &ctx),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 0,
            max_multiviews: 8,
        })
    );

    // With the feature enabled, the same mask is valid and the workgroup
    // error is reported.
    ctx.capabilities.experimental_mesh_shader_multiview = true;
    assert_eq!(
        validate_draw_mesh_tasks([5000, 1, 1], false, Some(1), &ctx),
        Err(mesh_limit_exceeded([5000, 1, 1], 1024, 5000, 1024))
    );
    // An out-of-range view index still wins over the workgroup error.
    assert_eq!(
        validate_draw_mesh_tasks([5000, 1, 1], false, Some(256), &ctx),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 8,
            max_multiviews: 8,
        })
    );
    // No mask: only the workgroup limits apply.
    assert_eq!(
        validate_draw_mesh_tasks([5000, 1, 1], false, None, &ctx),
        Err(mesh_limit_exceeded([5000, 1, 1], 1024, 5000, 1024))
    );

    // With the default (all-zero) limits a mask error still precedes the
    // per-dimension failure.
    assert_eq!(
        validate_draw_mesh_tasks([1, 0, 0], false, Some(1), &CommandStateContext::default()),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 0,
            max_multiviews: 0,
        })
    );
}

// ===========================================================================
// Mesh/task indirect draws
// ===========================================================================

#[test]
fn mesh_tasks_indirect_draw_accepts_exact_12_byte_fit() {
    let ctx = mesh_indirect_ctx();

    let info = validate_draw_mesh_tasks_indirect(&indirect_buf(12), 0, None, &ctx).unwrap();
    assert_eq!(
        info,
        IndirectDrawInfo {
            family: DrawCommandFamily::DrawMeshTasks,
            count: 1,
            stride: 12,
            args_size: 12,
            offset: 0,
        }
    );
    assert_eq!(info.stride, DRAW_MESH_TASKS_INDIRECT_ARGS_SIZE);

    // Offset 4 in a 16-byte buffer: 4 + 12 == 16, exact fit.
    assert_eq!(
        validate_draw_mesh_tasks_indirect(&indirect_buf(16), 4, None, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::DrawMeshTasks,
            count: 1,
            stride: 12,
            args_size: 12,
            offset: 4,
        })
    );
    // One byte short at offset 0.
    assert_eq!(
        validate_draw_mesh_tasks_indirect(&indirect_buf(11), 0, None, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 0,
            args_size: 12,
            buffer_size: 11,
        })
    );
    // Sixteen bytes at offset 4: 4 + 12 == 16, but the buffer has 15.
    assert_eq!(
        validate_draw_mesh_tasks_indirect(&indirect_buf(15), 4, None, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 4,
            args_size: 12,
            buffer_size: 15,
        })
    );

    // Precedence: downlevel → usage → alignment → bounds.
    let no_downlevel = CommandStateContext::default();
    assert_eq!(
        validate_draw_mesh_tasks_indirect(&vbuf(12), 2, None, &no_downlevel),
        Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );
    assert_eq!(
        validate_draw_mesh_tasks_indirect(&vbuf(12), 2, None, &ctx),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::VERTEX,
            expected: BufferUsages::INDIRECT,
        })
    );
    assert_eq!(
        validate_draw_mesh_tasks_indirect(&indirect_buf(0), 2, None, &ctx),
        Err(CommandStateError::UnalignedIndirectBufferOffset(2))
    );
    // Alignment is checked before bounds: buffer 0 at aligned offset 4 is an
    // overrun, not an alignment error.
    assert_eq!(
        validate_draw_mesh_tasks_indirect(&indirect_buf(0), 4, None, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 4,
            args_size: 12,
            buffer_size: 0,
        })
    );
}

#[test]
fn mesh_tasks_indirect_multiview_precedes_common_checks() {
    // A bad mask (or missing mesh multiview support) wins over downlevel,
    // usage, alignment and bounds.
    let mut ctx = mesh_indirect_ctx();
    ctx.limits.max_mesh_multiview_view_count = 0;
    assert_eq!(
        validate_draw_mesh_tasks_indirect(&vbuf(0), 2, Some(1), &ctx),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 0,
            max_multiviews: 0,
        })
    );
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect(&indirect_buf(11), 0, 1, Some(1), &ctx),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 0,
            max_multiviews: 0,
        })
    );

    // Feature enabled and limit 8: masks 1..=255 pass the gate, and the
    // common checks run. Mask 256 fails the gate before the 11-byte overrun.
    ctx.capabilities.experimental_mesh_shader_multiview = true;
    ctx.limits.max_mesh_multiview_view_count = 8;
    assert_eq!(
        validate_draw_mesh_tasks_indirect(&indirect_buf(12), 0, Some(1), &ctx).unwrap(),
        IndirectDrawInfo {
            family: DrawCommandFamily::DrawMeshTasks,
            count: 1,
            stride: 12,
            args_size: 12,
            offset: 0,
        }
    );
    assert_eq!(
        validate_draw_mesh_tasks_indirect(&indirect_buf(12), 0, Some(256), &ctx),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 8,
            max_multiviews: 8,
        })
    );
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect(&indirect_buf(11), 0, 1, Some(256), &ctx),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 8,
            max_multiviews: 8,
        })
    );
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect(&indirect_buf(11), 0, 1, Some(1), &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 0,
            args_size: 12,
            buffer_size: 11,
        })
    );
}

#[test]
fn multi_draw_mesh_tasks_indirect_uses_12_byte_stride_and_bounds() {
    let ctx = mesh_indirect_ctx();

    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect(&indirect_buf(24), 0, 2, None, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::DrawMeshTasks,
            count: 2,
            stride: 12,
            args_size: 24,
            offset: 0,
        })
    );
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect(&indirect_buf(28), 4, 2, None, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::DrawMeshTasks,
            count: 2,
            stride: 12,
            args_size: 24,
            offset: 4,
        })
    );
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect(&indirect_buf(23), 0, 2, None, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 2,
            offset: 0,
            args_size: 24,
            buffer_size: 23,
        })
    );
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect(&indirect_buf(24), 4, 2, None, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 2,
            offset: 4,
            args_size: 24,
            buffer_size: 24,
        })
    );

    // count == 0 still checks downlevel, usage, alignment and offset bounds,
    // and reports args_size 0 with the caller's count.
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect(&indirect_buf(0), 0, 0, None, &ctx),
        Ok(IndirectDrawInfo {
            family: DrawCommandFamily::DrawMeshTasks,
            count: 0,
            stride: 12,
            args_size: 0,
            offset: 0,
        })
    );
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect(&indirect_buf(0), 1, 0, None, &ctx),
        Err(CommandStateError::UnalignedIndirectBufferOffset(1))
    );
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect(&indirect_buf(0), 4, 0, None, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 0,
            offset: 4,
            args_size: 0,
            buffer_size: 0,
        })
    );
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect(&indirect_buf(0), 0, 0, None, &mesh_ctx()),
        Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );

    // 12 * u32::MAX fits in u64: 51539607540 bytes.
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect(&indirect_buf(12), 0, u32::MAX, None, &ctx),
        Err(CommandStateError::IndirectBufferOverrun {
            count: u32::MAX,
            offset: 0,
            args_size: 51_539_607_540,
            buffer_size: 12,
        })
    );
}

#[test]
fn generic_indirect_core_accepts_mesh_tasks_family() {
    let ctx = mesh_indirect_ctx();
    assert!(!ctx
        .capabilities
        .allows(CommandCapability::ExperimentalMeshShaderMultiview));

    // The family-generic core uses the 12-byte mesh-task stride.
    let info = validate_indirect_draw(
        DrawCommandFamily::DrawMeshTasks,
        &indirect_buf(12),
        0,
        1,
        &ctx,
    )
    .unwrap();
    assert_eq!(info.family, DrawCommandFamily::DrawMeshTasks);
    assert_eq!(info.stride, 12);
    assert_eq!(info.args_size, 12);

    // It performs no multiview check (it has no mask parameter); the mesh
    // wrappers are what add the upstream-ordered gate.
    let info = validate_multi_draw_mesh_tasks_indirect(&indirect_buf(48), 0, 4, None, &ctx)
        .unwrap();
    assert_eq!(info.args_size, 48);

    // The count core likewise supports DrawMeshTasks with a 12-byte stride; a
    // caller using it directly must have checked multiview already.
    let mut count_ctx = ctx;
    count_ctx.capabilities.multi_draw_indirect_count = true;
    let info = validate_indirect_draw_count(
        DrawCommandFamily::DrawMeshTasks,
        &indirect_buf(12),
        0,
        &count_buf(4),
        0,
        1,
        &count_ctx,
    )
    .unwrap();
    assert_eq!(info.family, DrawCommandFamily::DrawMeshTasks);
    assert_eq!(info.stride, 12);
    assert_eq!(info.args_size, 12);
    assert_eq!(info.count_bytes, 4);
}

#[test]
fn multi_draw_mesh_tasks_indirect_count_accepts_and_bounds() {
    let ctx = mesh_full_ctx();

    let info = validate_multi_draw_mesh_tasks_indirect_count(
        &indirect_buf(24),
        0,
        &count_buf(4),
        0,
        2,
        None,
        &ctx,
    )
    .unwrap();
    assert_eq!(
        info,
        IndirectDrawCountInfo {
            family: DrawCommandFamily::DrawMeshTasks,
            max_count: 2,
            stride: 12,
            args_size: 24,
            indirect_offset: 0,
            count_buffer_offset: 0,
            count_bytes: 4,
        }
    );

    // No alignment requirement is imposed on `count_buffer_offset`: offset 1
    // in an 8-byte count buffer is accepted.
    let info = validate_multi_draw_mesh_tasks_indirect_count(
        &indirect_buf(24),
        0,
        &count_buf(8),
        1,
        2,
        None,
        &ctx,
    )
    .unwrap();
    assert_eq!(info.count_buffer_offset, 1);
    assert_eq!(info.args_size, 24);

    // Count buffer has exactly 4 bytes but the offset is 1: 4 - 4 < 1.
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &indirect_buf(24),
            0,
            &count_buf(4),
            1,
            2,
            None,
            &ctx,
        ),
        Err(CommandStateError::IndirectCountBufferOverrun {
            begin_count_offset: 1,
            count_bytes: 4,
            count_buffer_size: 4,
        })
    );

    // max_count == 0 still checks the 4-byte count buffer; the indirect
    // argument buffer has args_size 0.
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &indirect_buf(0),
            0,
            &count_buf(4),
            0,
            0,
            None,
            &ctx,
        ),
        Ok(IndirectDrawCountInfo {
            family: DrawCommandFamily::DrawMeshTasks,
            max_count: 0,
            stride: 12,
            args_size: 0,
            indirect_offset: 0,
            count_buffer_offset: 0,
            count_bytes: 4,
        })
    );
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &indirect_buf(0),
            0,
            &count_buf(3),
            0,
            0,
            None,
            &ctx,
        ),
        Err(CommandStateError::IndirectCountBufferOverrun {
            begin_count_offset: 0,
            count_bytes: 4,
            count_buffer_size: 3,
        })
    );
    // max_count == 0 with an unaligned offset fails before the count check.
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &indirect_buf(0),
            2,
            &count_buf(0),
            0,
            0,
            None,
            &ctx,
        ),
        Err(CommandStateError::UnalignedIndirectBufferOffset(2))
    );

    // The IndirectBufferOverrun payload hard-codes count: 1 even when
    // max_count is 2, and this overrun is reported before count-buffer bounds.
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &indirect_buf(23),
            0,
            &count_buf(4),
            0,
            2,
            None,
            &ctx,
        ),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 0,
            args_size: 24,
            buffer_size: 23,
        })
    );
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &indirect_buf(23),
            0,
            &count_buf(0),
            0,
            2,
            None,
            &ctx,
        ),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 0,
            args_size: 24,
            buffer_size: 23,
        })
    );
    // 24 bytes at offset 4 need 28.
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &indirect_buf(24),
            4,
            &count_buf(4),
            0,
            2,
            None,
            &ctx,
        ),
        Err(CommandStateError::IndirectBufferOverrun {
            count: 1,
            offset: 4,
            args_size: 24,
            buffer_size: 24,
        })
    );
    // Offset alignment is checked before the argument bounds.
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &indirect_buf(0),
            2,
            &count_buf(0),
            0,
            2,
            None,
            &ctx,
        ),
        Err(CommandStateError::UnalignedIndirectBufferOffset(2))
    );

    // Usage checks: indirect buffer first, then count buffer.
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &vbuf(24),
            0,
            &vbuf(4),
            0,
            2,
            None,
            &ctx,
        ),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::VERTEX,
            expected: BufferUsages::INDIRECT,
        })
    );
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &indirect_buf(24),
            0,
            &vbuf(4),
            0,
            2,
            None,
            &ctx,
        ),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::VERTEX,
            expected: BufferUsages::INDIRECT,
        })
    );
}

#[test]
fn multi_draw_mesh_tasks_indirect_count_check_order() {
    let mut ctx = mesh_full_ctx();
    ctx.limits.max_mesh_multiview_view_count = 8;

    // 1. Multiview gate precedes the MULTI_DRAW_INDIRECT_COUNT capability:
    //    bad mask (highest bit 31) with the capability off reports the
    //    multiview error, not MissingCapability.
    ctx.capabilities.multi_draw_indirect_count = false;
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &vbuf(0),
            2,
            &vbuf(0),
            0,
            1,
            Some(u32::MAX),
            &ctx,
        ),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 31,
            max_multiviews: 8,
        })
    );

    // With a valid mask the capability is checked before downlevel/usages.
    ctx.downlevel = DownlevelFlags::empty();
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &vbuf(0),
            2,
            &vbuf(0),
            0,
            1,
            Some(1),
            &ctx,
        ),
        Err(CommandStateError::MissingCapability(
            CommandCapability::MultiDrawIndirectCount
        ))
    );

    // 2. Capability enabled: downlevel comes next.
    ctx.capabilities.multi_draw_indirect_count = true;
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &vbuf(0),
            2,
            &vbuf(0),
            0,
            1,
            Some(1),
            &ctx,
        ),
        Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION
        ))
    );

    // 3. Downlevel present: indirect-buffer usage before count-buffer usage.
    ctx.downlevel = DownlevelFlags::INDIRECT_EXECUTION;
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &vbuf(0),
            2,
            &vbuf(0),
            0,
            1,
            Some(1),
            &ctx,
        ),
        Err(CommandStateError::MissingBufferUsage {
            actual: BufferUsages::VERTEX,
            expected: BufferUsages::INDIRECT,
        })
    );

    // 4. Both buffers have INDIRECT usage: alignment before bounds.
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &indirect_buf(0),
            2,
            &count_buf(0),
            0,
            1,
            Some(1),
            &ctx,
        ),
        Err(CommandStateError::UnalignedIndirectBufferOffset(2))
    );

    // 5. All earlier checks pass: the count-buffer bounds are reported.
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &indirect_buf(12),
            0,
            &count_buf(3),
            0,
            1,
            Some(1),
            &ctx,
        ),
        Err(CommandStateError::IndirectCountBufferOverrun {
            begin_count_offset: 0,
            count_bytes: 4,
            count_buffer_size: 3,
        })
    );

    // 6. An out-of-range mask wins over a count-buffer overrun as well.
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &indirect_buf(12),
            0,
            &count_buf(3),
            0,
            1,
            Some(256),
            &ctx,
        ),
        Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 8,
            max_multiviews: 8,
        })
    );

    // 7. Valid mask and all bounds satisfied.
    assert_eq!(
        validate_multi_draw_mesh_tasks_indirect_count(
            &indirect_buf(12),
            0,
            &count_buf(4),
            0,
            1,
            Some(255),
            &ctx,
        )
        .unwrap()
        .args_size,
        12
    );
}

#[test]
fn mesh_multiview_capability_and_error_names_are_stable() {
    // Pin the new capability/error names so a refactor cannot silently change
    // which upstream gate is reported.
    assert_eq!(
        format!("{:?}", CommandCapability::ExperimentalMeshShaderMultiview),
        "ExperimentalMeshShaderMultiview"
    );
    let err = validate_mesh_draw_multiview(
        Some(2),
        &ctx_with_mesh_multiview(1, true),
    )
    .unwrap_err();
    assert_eq!(
        err,
        CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index: 1,
            max_multiviews: 1,
        }
    );
    match err {
        CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index,
            max_multiviews,
        } => {
            assert_eq!(highest_view_index, 1);
            assert_eq!(max_multiviews, 1);
        }
        _ => panic!("expected MeshPipelineMultiviewLimitsViolated"),
    }
}
