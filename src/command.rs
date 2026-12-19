//! Host-independent command-state validation for draw and dispatch commands.
//!
//! This module ports the pure checks, their order and their error payloads from
//! the pinned upstream snapshot (commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`):
//!
//! * `wgpu-core/src/command/render.rs`:
//!   * `set_index_buffer` (~2814-2868),
//!   * `set_vertex_buffer` (~2870-2907),
//!   * `draw` (~3065-3099),
//!   * `draw_indexed` (~3101-3149),
//!   * `draw_mesh_tasks` (~3151-3199),
//!   * `multi_draw_indirect` (~3201-3395),
//!   * `multi_draw_indirect_count` (~3397-3537),
//!   * `get_src_stride_of_indirect_args` (~4560-4568),
//!   * the helpers `IndexState` (~409-429) and `VertexLimits` (~431-545);
//! * `wgpu-core/src/command/draw.rs`:
//!   * `validate_mesh_draw_multiview` (~176-197),
//!   * `DrawError::MeshPipelineMultiviewLimitsViolated` (~80-86);
//! * `wgpu-core/src/validation.rs`:
//!   * `InvalidWorkgroupSizeError` (~2311-2330),
//!   * `WorkgroupSizeCheck::check_and_compute_total_invocations`
//!     (~2332-2379);
//! * `wgpu-core/src/command/compute.rs`:
//!   * `dispatch_workgroups` (~944-972),
//!   * `dispatch_workgroups_indirect` (~974-1060),
//!   * `DispatchError::InvalidGroupSize` (~137-147);
//! * `wgpu-core/src/resource.rs`:
//!   * `Buffer::check_usage` (~658-671),
//!   * `Buffer::resolve_vertex_or_index_binding_range` (~760-778), which
//!     delegates to `Buffer::resolve_binding_size` (~714-750);
//! * `wgpu-core/src/binding_model.rs`: `BindingError` (~117-148);
//! * `wgpu-types/src/render.rs`: `IndexFormat`, `DrawIndirectArgs`,
//!   `DrawIndexedIndirectArgs`, `DispatchIndirectArgs`;
//! * `wgpu-types/src/lib.rs`: `VERTEX_ALIGNMENT = 4`.
//!
//! The module is a pure state validator: it reads buffer metadata and
//! caller-supplied draw/dispatch state, and it returns either resolved binding
//! information or a [`CommandStateError`]. It performs no GPU calls, has no
//! `unsafe`, no closures, no `Range` values (ranges are plain two-field
//! structs) and no external dependencies, so the same source is accepted by
//! Rattle's Rust dialect.
//!
//! # Entry points
//!
//! Buffer binding:
//!
//! * [`validate_set_index_buffer`] — `RenderPass::set_index_buffer`. Returns
//!   the resolved range and the resulting index limit in an
//!   [`IndexBufferBinding`]; [`IndexState::from_binding`] applies it.
//! * [`validate_set_vertex_buffer`] — `RenderPass::set_vertex_buffer`. Returns
//!   `Some` with the resolved range for a real binding and `None` for the
//!   unbind (`buffer == None`) case.
//! * [`resolve_vertex_or_index_binding_range`] — the shared range-resolution
//!   helper from `Buffer::resolve_vertex_or_index_binding_range`, including
//!   the zero-size relocation to `align_to(buffer.size, VERTEX_ALIGNMENT)`.
//!
//! Draw state:
//!
//! * [`VertexLimits`] — the cached per-slot vertex/instance limits built by
//!   `VertexLimits::new` from the bound vertex-buffer lengths and the
//!   pipeline's [`VertexStep`]s, plus `validate_vertex_limit` /
//!   `validate_instance_limit`.
//! * [`IndexState`] — `buffer_format` and the index count limit derived from
//!   the last `set_index_buffer`; `validate_index_limit` factors the inline
//!   check performed by `draw_indexed`.
//! * [`validate_draw`] — `RenderPass::draw`.
//! * [`validate_draw_indexed`] — `RenderPass::draw_indexed`.
//! * [`validate_draw_mesh_tasks`] — `RenderPass::draw_mesh_tasks`; applies the
//!   mesh/task workgroup limits through [`WorkgroupSizeCheck`], with the
//!   task-vs-mesh limit pair selected by `has_task_shader`.
//! * [`validate_mesh_draw_multiview`] — the shared mesh-shader multiview gate
//!   from `command/draw.rs` (also called first by every mesh/task indirect
//!   wrapper).
//!
//! Indirect draws:
//!
//! * [`validate_indirect_draw`] and the family-specific wrappers
//!   [`validate_draw_indirect`], [`validate_draw_indexed_indirect`],
//!   [`validate_multi_draw_indirect`],
//!   [`validate_multi_draw_indexed_indirect`],
//!   [`validate_draw_mesh_tasks_indirect`] and
//!   [`validate_multi_draw_mesh_tasks_indirect`].
//! * [`validate_indirect_draw_count`] and the wrappers
//!   [`validate_multi_draw_indirect_count`] and
//!   [`validate_multi_draw_indexed_indirect_count`], plus the mesh/task
//!   wrapper [`validate_multi_draw_mesh_tasks_indirect_count`].
//! * [`get_src_stride_of_indirect_args`] — 16 bytes for a non-indexed draw,
//!   20 for an indexed draw and 12 for mesh/task draws (upstream uses
//!   `size_of::<DispatchIndirectArgs>()` for the mesh-task family).
//!
//! Compute dispatches:
//!
//! * [`validate_dispatch_workgroups`] — direct dispatch group-size limits.
//! * [`validate_dispatch_workgroups_indirect`] — indirect dispatch buffer
//!   checks.
//!
//! # Inputs and context
//!
//! Upstream validates against `Arc<Buffer>` (its `size` and `usage` fields) and
//! reads device state through `state.pass.base.device`. The port replaces the
//! buffer handle with [`BufferMetadata`] (`size` + `usage`) and supplies device
//! state through [`CommandStateContext`].
//!
//! Resource identity, labels and error-scope information are not modelled:
//! upstream's `same_device` checks, `check_destroyed`/`try_raw`/`snatch_guard`
//! accesses and `RenderPassError`/`ComputePassError` pass scopes have no
//! host-independent counterpart. `MissingBufferUsageError`'s `res` identifier
//! is likewise omitted from [`CommandStateError::MissingBufferUsage`]; the
//! `actual`/`expected` usages are kept. Every other error carries the numeric
//! payload from upstream (see the error type and the per-entry-point order
//! below).
//!
//! [`CommandStateContext`] carries:
//!
//! * `limits` — only `max_vertex_buffers` (by
//!   [`validate_set_vertex_buffer`]),
//!   `max_compute_workgroups_per_dimension` (by
//!   [`validate_dispatch_workgroups`]), and the mesh/task limits
//!   `max_task_workgroups_per_dimension`, `max_task_workgroup_total_count`,
//!   `max_mesh_workgroups_per_dimension`, `max_mesh_workgroup_total_count` and
//!   `max_mesh_multiview_view_count` (by [`validate_draw_mesh_tasks`] and
//!   [`validate_mesh_draw_multiview`]) are read;
//! * `downlevel` — only [`DownlevelFlags::INDIRECT_EXECUTION`] is read (by
//!   the indirect entry points; upstream checks it in `multi_draw_indirect`,
//!   `multi_draw_indirect_count` and `dispatch_workgroups_indirect`);
//! * `features` — carried for context-shape parity with the other validation
//!   modules. No bit of this crate's [`Features`] subset is read by this
//!   slice. The upstream features consulted (`MULTI_DRAW_INDIRECT_COUNT` and
//!   `EXPERIMENTAL_MESH_SHADER_MULTIVIEW`) have no bits in [`Features`] and
//!   are modelled by [`CommandStateCapabilities`];
//! * `capabilities` — port-local gates for the three upstream flags that
//!   [`crate::flags`] does not declare:
//!
//! | Capability | Upstream flag | Checked by |
//! |---|---|---|
//! | [`CommandCapability::MultiDrawIndirectCount`] | `Features::MULTI_DRAW_INDIRECT_COUNT` | [`validate_indirect_draw_count`] (first check) |
//! | [`CommandCapability::BaseVertex`] | `DownlevelFlags::BASE_VERTEX` | [`validate_draw_indexed`] when `base_vertex != 0` (last check) |
//! | [`CommandCapability::ExperimentalMeshShaderMultiview`] | `Features::EXPERIMENTAL_MESH_SHADER_MULTIVIEW` | [`validate_mesh_draw_multiview`] when `multiview_mask` is `Some` |
//!
//! When a capability is disabled the port reports
//! [`CommandStateError::MissingCapability`] with the corresponding
//! [`CommandCapability`]. This mirrors `MissingFeatures(MULTI_DRAW_INDIRECT_COUNT)`
//! and `MissingDownlevelFlags(BASE_VERTEX)` respectively. The two upstream
//! error types remain the shape of [`CommandStateError::MissingDownlevelFlags`]
//! (used for `INDIRECT_EXECUTION`) and of the port-local capability error.
//! The mesh-shader multiview gate is an exception: upstream raises
//! `DrawError::MeshPipelineMultiviewLimitsViolated` for a missing feature as
//! well as for an out-of-range view index, so [`validate_mesh_draw_multiview`]
//! reports that error (not `MissingCapability`) when the capability is off.
//!
//! # Check order
//!
//! Upstream's host-state steps (pipeline readiness, binding flushes, tracker
//! merges, `same_device`, `check_destroyed`, memory-init actions, HAL raw
//! encoder calls) are omitted, but every surviving check keeps its upstream
//! position. The lists below are therefore the exact precedence between
//! reported errors.
//!
//! ## `set_index_buffer` ([`validate_set_index_buffer`])
//!
//! 1. The buffer has [`BufferUsages::INDEX`] →
//!    [`CommandStateError::MissingBufferUsage`] (`actual`/`expected`).
//!    Upstream's resource-scope merge comes before this, but it is tracker
//!    state and has no pure counterpart.
//! 2. `offset % index_format.byte_size() == 0` (2 for `Uint16`, 4 for `Uint32`)
//!    → [`CommandStateError::UnalignedIndexBuffer`] with
//!    `alignment = byte_size as usize`.
//! 3. Range resolution via
//!    [`resolve_vertex_or_index_binding_range`] →
//!    [`CommandStateError::BindingRangeTooLarge`] or
//!    [`CommandStateError::BindingOffsetTooLarge`].
//! 4. The new index limit is `(range.end - range.start) >> 1` for `Uint16`
//!    and `>> 2` for `Uint32` (upstream `IndexState::update_buffer`). A
//!    trailing odd byte (or 1-3 trailing bytes for `Uint32`) is ignored.
//!
//! A zero size (whether `size == Some(0)` or `offset == buffer.size` with
//! `size == None`) resolves to `align_to(buffer.size, 4)..align_to(buffer.size, 4)`
//! and therefore to an index limit of 0. `offset` alignment is still required
//! before range resolution, so an unaligned zero-size binding fails step 2.
//!
//! ## `set_vertex_buffer` ([`validate_set_vertex_buffer`])
//!
//! 1. `slot < limits.max_vertex_buffers`, checked first even when unbinding →
//!    [`CommandStateError::VertexBufferIndexOutOfRange`] `{ index, max }`.
//! 2. When `buffer` is `Some`:
//!    a. usage [`BufferUsages::VERTEX`] → `MissingBufferUsage`;
//!    b. `offset % VERTEX_ALIGNMENT == 0` (4) →
//!       [`CommandStateError::UnalignedVertexBuffer`] `{ slot, offset }`;
//!    c. range resolution as for index buffers →
//!       `BindingRangeTooLarge` / `BindingOffsetTooLarge`;
//!    d. success returns `Some(VertexBufferBinding { slot, range })`.
//! 3. When `buffer` is `None` (unbind):
//!    a. `offset != 0` →
//!       [`CommandStateError::UnbindingVertexBufferOffsetNotZero`]
//!       `{ slot, offset }`;
//!    b. `size == Some(n)` with `n != 0` →
//!       [`CommandStateError::UnbindingVertexBufferSizeNotZero`]
//!       `{ slot, size }` (after the offset check);
//!    c. success returns `None` (the slot is cleared).
//!
//! ## `draw` ([`validate_draw`])
//!
//! 1. `first_vertex + vertex_count > vertex_limits.vertex_limit` (computed in
//!    `u64`) → [`CommandStateError::VertexBeyondLimit`] `{ last_vertex,
//!    vertex_limit, slot }`.
//! 2. `first_instance + instance_count > vertex_limits.instance_limit` →
//!    [`CommandStateError::InstanceBeyondLimit`] `{ last_instance,
//!    instance_limit, slot }`.
//! 3. Zero counts still pass through both checks (upstream switches the raw
//!    draw call off only after them); they are valid when the computed end
//!    points do not exceed the limits.
//!
//! ## `draw_indexed` ([`validate_draw_indexed`])
//!
//! 1. `last_index = first_index as u64 + index_count as u64`; if
//!    `last_index > index_state.limit` →
//!    [`CommandStateError::IndexBeyondLimit`] `{ last_index, index_limit }`.
//!    The check runs even when `index_count == 0`.
//! 2. `first_instance + instance_count > instance_limit` →
//!    [`CommandStateError::InstanceBeyondLimit`].
//! 3. `base_vertex != 0` requires
//!    [`CommandCapability::BaseVertex`] (`DownlevelFlags::BASE_VERTEX`) →
//!    [`CommandStateError::MissingCapability`].
//! 4. `draw_indexed` does **not** consult `vertex_limits.vertex_limit`; it
//!    only uses the instance limit and the index limit. Upstream validates the
//!    index range at draw time and leaves vertex fetch bounds to the index
//!    limit and vertex-buffer validation.
//!
//! The readiness checks upstream performs before these (`MissingPipeline`,
//! `MissingIndexBuffer`, strip-index-format matching, missing vertex buffers,
//! `TooManyBindGroupsPlusVertexBuffers`, blend/immediate state) are omitted.
//! In particular, a fresh [`IndexState`] has `limit == 0`; calling
//! `validate_draw_indexed` with `index_count > 0` against it yields
//! `IndexBeyondLimit` where a full wgpu pass would first report
//! `MissingIndexBuffer` in `is_ready`.
//!
//! ## `draw_mesh_tasks` ([`validate_draw_mesh_tasks`])
//!
//! 1. If `multiview_mask` is `Some`, [`validate_mesh_draw_multiview`] requires
//!    [`CommandCapability::ExperimentalMeshShaderMultiview`] (upstream
//!    `Features::EXPERIMENTAL_MESH_SHADER_MULTIVIEW`) and
//!    `highest_view_index < limits.max_mesh_multiview_view_count`; otherwise
//!    [`CommandStateError::MeshPipelineMultiviewLimitsViolated`]
//!    `{ highest_view_index, max_multiviews }`. `None` always passes.
//! 2. `WorkgroupSizeCheck` picks its limits from `has_task_shader`:
//!    task shader → `max_task_workgroups_per_dimension` and
//!    `max_task_workgroup_total_count`; mesh-only →
//!    `max_mesh_workgroups_per_dimension` and
//!    `max_mesh_workgroup_total_count`. The per-dimension limit is passed three
//!    times (`[limit; 3]`), the total is
//!    `x.saturating_mul(y).saturating_mul(z)` in `u32`.
//! 3. The check fails when the total exceeds the total limit **or** any
//!    dimension exceeds the per-dimension limit →
//!    [`CommandStateError::InvalidWorkgroupSize`] wrapping
//!    [`InvalidWorkgroupSizeError::LimitExceeded`] `{ dimensions,
//!    per_dimension_limits: [limit; 3], per_dimension_limits_desc:
//!    "max_task_mesh_workgroups_per_dimension", total, total_limit,
//!    total_limit_desc: "max_task_mesh_workgroup_total_count" }`. The two
//!    description strings are the same for both `has_task_shader` branches,
//!    exactly as upstream.
//! 4. A zero total (any zero dimension) is allowed and the function returns
//!    `Ok(total)`; upstream only skips the raw draw when `total_count == 0`.
//!    Because `Limits::defaults()` has all four mesh/task workgroup limits at
//!    zero, `[0, 0, 0]` passes with defaults while any non-zero dimension
//!    fails. The compute limit `max_compute_workgroups_per_dimension` is not
//!    consulted.
//!
//! The `is_ready` check (including upstream `WrongPipelineType`, pipeline
//! presence, bind groups and immediates) and the binding/immediate flushes are
//! omitted, as for the other direct draws. `has_task_shader` stands in for the
//! upstream `RenderPipeline::has_task_shader` field.
//!
//! ## Indirect draws ([`validate_indirect_draw`] family)
//!
//! 1. `downlevel` has [`DownlevelFlags::INDIRECT_EXECUTION`] →
//!    [`CommandStateError::MissingDownlevelFlags`].
//! 2. The indirect buffer has [`BufferUsages::INDIRECT`] →
//!    `MissingBufferUsage`.
//! 3. `offset % 4 == 0` →
//!    [`CommandStateError::UnalignedIndirectBufferOffset`] `(offset)`.
//! 4. `stride = get_src_stride_of_indirect_args(family)` (16, 20 or 12) and
//!    `args_size = stride * count` in `u64`. The binding fits exactly when
//!    `args_size <= buffer.size && buffer.size - args_size >= offset`
//!    (overflow-safe form of `offset + args_size <= buffer.size`). Otherwise
//!    → [`CommandStateError::IndirectBufferOverrun`] `{ count, offset,
//!    args_size, buffer_size }`. On a `u64` multiplication overflow the
//!    payload carries `args_size = u64::MAX` (upstream's `unwrap_or(u64::MAX)`);
//!    for a `u32` count and a 16/20/12-byte stride the product always fits.
//! 5. If `count == 0`, upstream returns after the checks above (skipping
//!    memory initialization and the raw draw). The port returns `Ok` after
//!    the same checks; note that `count == 0` still fails a missing flag,
//!    usage, unaligned offset, or `offset > buffer.size`.
//!
//! For the mesh-task family, upstream runs
//! [`validate_mesh_draw_multiview`] before the downlevel/usages/alignment/bounds
//! sequence above. [`validate_indirect_draw`] is the family-generic post-
//! multiview core and does **not** perform that check; the mesh-task wrappers
//! [`validate_draw_mesh_tasks_indirect`] and
//! [`validate_multi_draw_mesh_tasks_indirect`] call
//! `validate_mesh_draw_multiview` first and then delegate here, preserving the
//! upstream order. `draw_mesh_tasks_indirect` is `count = 1`; the multi wrapper
//! uses the caller's count. Upstream does not inspect the group-count contents
//! of mesh-task indirect arguments in this path (nor validate them against the
//! mesh/task workgroup limits), so `has_task_shader` is not a parameter here.
//!
//! The indirect-validation pass (`device.indirect_validation`) is omitted: the
//! port never reads an indirect argument buffer, so it does not validate
//! `first_instance`, per-draw vertex/index/instance limits or D3D12's
//! `get_dst_stride_of_indirect_args` constants, and it does not reject
//! `first_instance != 0` when `Features::INDIRECT_FIRST_INSTANCE` is off (the
//! check upstream performs only on the validation-path readback).
//! Upstream also disables that readback pass for `DrawMeshTasks`.
//!
//! ## `multi_draw_indirect_count`
//! ([`validate_indirect_draw_count`])
//!
//! 1. [`CommandCapability::MultiDrawIndirectCount`] (`Features::
//!    MULTI_DRAW_INDIRECT_COUNT`) → `MissingCapability`.
//! 2. `downlevel` has `INDIRECT_EXECUTION` → `MissingDownlevelFlags`.
//! 3. The indirect buffer has `INDIRECT` usage → `MissingBufferUsage`.
//! 4. The count buffer has `INDIRECT` usage → `MissingBufferUsage`.
//! 5. `offset % 4 == 0` → `UnalignedIndirectBufferOffset`. Only the indirect
//!    buffer's offset is aligned; upstream imposes **no** alignment on
//!    `count_buffer_offset`.
//! 6. `args_size = stride * max_count` with the same fit test as above.
//!    Upstream hard-codes `count: 1` in the `IndirectBufferOverrun` payload
//!    here (the error field reports 1 regardless of `max_count`); the port
//!    preserves that.
//! 7. The count buffer must contain 4 bytes at `count_buffer_offset`:
//!    `count_buffer.size >= 4 && count_buffer.size - 4 >= count_buffer_offset`.
//!    Otherwise [`CommandStateError::IndirectCountBufferOverrun`]
//!    `{ begin_count_offset, count_bytes: 4, count_buffer_size }`.
//!
//! `max_count == 0` still runs all checks, including the 4-byte count-buffer
//! bounds check. Upstream checks the count buffer's bounds after the indirect
//! argument buffer's bounds, so an indirect overrun wins over a count-buffer
//! overrun.
//!
//! For `DrawMeshTasks`, [`validate_multi_draw_mesh_tasks_indirect_count`] runs
//! [`validate_mesh_draw_multiview`] **before** this sequence, mirroring
//! upstream `multi_draw_indirect_count` (where the check precedes the
//! `MULTI_DRAW_INDIRECT_COUNT` feature requirement, downlevel, usages,
//! `offset % 4`, the 12-byte-stride argument bounds and the count-buffer
//! bounds). The generic [`validate_indirect_draw_count`] core does not run the
//! multiview check.
//!
//! ## `dispatch_workgroups` ([`validate_dispatch_workgroups`])
//!
//! Each of the three `groups` dimensions must be `<=` the device limit
//! `limits.max_compute_workgroups_per_dimension`; otherwise
//! [`CommandStateError::InvalidGroupSize`] carries the whole `[u32; 3]` and the
//! limit. Equality is allowed, zeros are allowed, and there is no total-count
//! or product check (unlike mesh/task workgroups).
//!
//! ## `dispatch_workgroups_indirect`
//! ([`validate_dispatch_workgroups_indirect`])
//!
//! 1. `downlevel` has `INDIRECT_EXECUTION` → `MissingDownlevelFlags`.
//! 2. The buffer has `INDIRECT` usage → `MissingBufferUsage`.
//! 3. `offset % 4 == 0` → `UnalignedIndirectBufferOffset`.
//! 4. `args_size = 12` (three `u32`), and the binding must fit:
//!    `buffer.size >= 12 && buffer.size - 12 >= offset`; otherwise
//!    [`CommandStateError::DispatchIndirectBufferOverrun`] `{ args_size: 12,
//!    offset, buffer_size }` (upstream's compute-pass `IndirectBufferOverrun`,
//!    which has no `count` field).
//!
//! Upstream reads the three group counts in the omitted indirect-validation
//! pass (or on the GPU); this pure validator does not inspect the contents.
//!
//! # Omitted upstream work
//!
//! In addition to the points noted per entry point:
//!
//! * **Resource tracker / encoder / pass state**: encoder open/ended/valid
//!   state (`EncoderStateError`, `PassStateError`) and error scopes; usage
//!   scopes (`merge_single`), transitions, `is_ready` (pipeline compatibility,
//!   bind groups and immediates, missing blend constant, missing vertex/index
//!   buffer, strip index format mismatch, wrong pipeline type, immediate
//!   coverage), `flush_vertex_buffers` / `flush_bindings` /
//!   `flush_immediates`, `VertexState::validate` (`MissingVertexBuffer`,
//!   `TooManyBindGroupsPlusVertexBuffers`) and
//!   `VertexState::update_limits`/dirty tracking;
//! * **Resource validity**: `same_device`, `check_is_valid`, destroyed or
//!   invalid resources, `snatch_guard`/`try_raw`, buffer initialization and
//!   memory-init tracker actions;
//! * **HAL / side effects**: every `raw_encoder.*` call, the `if count > 0`
//!   raw-draw guards, and the `indirect_validation` feature path including
//!   its validation shader/bind-group machinery and destination-buffer
//!   rewriting;
//! * **Mesh/task shader-side limits**: shader-module validation's
//!   `WorkgroupSizeCheck` limits for compute/task/mesh invocation dimensions
//!   and its `Zero` check (`max_task_invocations_per_*`,
//!   `max_mesh_invocations_per_*`, `max_compute_workgroup_size_*`), and mesh
//!   output/task-payload limits, are not part of draw validation. Draw
//!   validation only checks the mesh/task workgroup counts against
//!   `max_*_workgroups_per_dimension` / `max_*_workgroup_total_count` (as
//!   upstream `draw_mesh_tasks` does) and the multiview gate. `is_ready`'s
//!   `WrongPipelineType` / `has_task_shader` derivation from a pipeline object
//!   is omitted; the caller passes `has_task_shader` directly.
//! * **Readback-based draw-range validation pass**: the upstream
//!   indirect-validation pass that inspects indirect arguments for
//!   vertex/index/instance limits and `first_instance` feature validity
//!   (`INDIRECT_FIRST_INSTANCE`);
//! * **Pass scopes and labels**: `PassErrorScope`, `RenderPassError`,
//!   `ComputePassError`, `RenderCommandError` wrappers are flattened into
//!   [`CommandStateError`];
//! * **Buffer creation-level checks**: unknown usage bits and buffer size
//!   limits are checked when the buffer is created; this module only asks
//!   `usage.contains(required)` exactly like upstream `Buffer::check_usage`.
//!
//! # Port adaptations
//!
//! * Error types are flattened into one [`CommandStateError`]. Upstream's
//!   `MissingBufferUsageError.res`, `RenderCommandError::BindingError` wrapper,
//!   `DrawError` wrapper and the pass scope are not represented.
//! * Upstream's compute `IndirectBufferOverrun { args_size, offset,
//!   buffer_size }` and render `IndirectBufferOverrun { count, offset,
//!   args_size, buffer_size }` have the same name but different fields; the
//!   port keeps both shapes as
//!   [`CommandStateError::DispatchIndirectBufferOverrun`] and
//!   [`CommandStateError::IndirectBufferOverrun`].
//! * `BindingError::BindingOffsetEqualsSize` is unreachable for vertex/index
//!   range resolution with `size: Option<u64>` (the generic `TryFrom<u64>`
//!   conversion cannot fail, so `offset == buffer.size` succeeds with a
//!   zero-size range). It is therefore not a variant.
//! * `align_to(buffer.size, 4)` uses the crate's saturating helper. Upstream's
//!   buffer sizes are validated and padded at creation, so for every
//!   in-domain buffer the relocation target is identical; only a synthetic
//!   `size` near `u64::MAX` saturates instead of overflowing.
//! * `VertexLimits::new` uses `saturating_add(1)` for its final `+ 1`. For
//!   any buffer size within `max_buffer_size` the value is identical to
//!   upstream; only a synthetic `(u64::MAX - last_stride) / 1` saturates.
//! * [`VertexLimits::default`] is the upstream derive value (all limits 0,
//!   slots 0), including its role as the value returned by
//!   `VertexLimits::new` when a pipeline-required buffer is missing.
//!   Upstream reports `MissingVertexBuffer` in `is_ready` before a draw can
//!   observe that sentinel; this slice skips `is_ready`, so callers must not
//!   interpret a zero limit as "unbounded" (use `u64::MAX` limits, as
//!   `VertexLimits::new` produces for a pipeline with no steps).
//! * `validate_set_vertex_buffer` does not model the fixed slot array
//!   (`hal::MAX_VERTEX_BUFFERS = 16`); like upstream's check it only compares
//!   `slot` against `limits.max_vertex_buffers`. Callers supplying a limit
//!   above 16 would have panicked in upstream's state array, which is a
//!   host-state detail outside this pure check.
//! * `validate_draw` and `validate_draw_indexed` return `Ok(())`; they do not
//!   report whether a raw draw would be issued for zero counts.
//! * [`WorkgroupSizeCheck`] stores its `dimensions` and `per_dimension_limits`
//!   as `[u32; 3]` values rather than upstream's `&[u32; 3]` references; the
//!   computation and payload fields are identical.
//!   [`InvalidWorkgroupSizeError::Zero`] is retained for shape parity but is
//!   never returned by `check_and_compute_total_invocations` (upstream callers
//!   check zero separately; mesh/task draws allow a zero total). Only the mesh
//!   draw path returns `InvalidWorkgroupSizeError` here; compute dispatch keeps
//!   its separate upstream `DispatchError::InvalidGroupSize` shape
//!   ([`CommandStateError::InvalidGroupSize`]).
//! * [`validate_draw_mesh_tasks`] returns the `WorkgroupSizeCheck` total
//!   (`Ok(u32)`) rather than `Ok(())`, so callers can mirror upstream's
//!   `if total_count > 0` raw-draw guard. Zero is a valid return value.
//! * `multiview_mask` is `Option<u32>` (upstream `Option<NonZeroU32>`); `Some(0)`
//!   cannot occur upstream (the render-pass descriptor rejects it) and is
//!   totalized as `None` here. For every other mask the highest set bit is
//!   `31 - mask.leading_zeros()`, exactly as upstream.
//! * Upstream's `Features::EXPERIMENTAL_MESH_SHADER_MULTIVIEW` has no bit in
//!   [`Features`] and is modelled by
//!   [`CommandCapability::ExperimentalMeshShaderMultiview`]. As upstream's
//!   `validate_mesh_draw_multiview` combines the missing-feature and
//!   out-of-range conditions in one `if`, both report
//!   [`CommandStateError::MeshPipelineMultiviewLimitsViolated`], not
//!   `MissingCapability`.

use crate::flags::{BufferUsages, DownlevelFlags, Features};
use crate::limits::Limits;
use crate::units::{align_to, is_multiple_of, BufferAddress};

pub use crate::pipeline::IndexFormat;
pub use crate::vertex::{VertexStep, VertexStepMode, VERTEX_ALIGNMENT};

/// Byte size of `wgpu_types::DrawIndirectArgs`: `vertex_count`,
/// `instance_count`, `first_vertex`, `first_instance` (four `u32`s).
pub const DRAW_INDIRECT_ARGS_SIZE: u64 = 16;

/// Byte size of `wgpu_types::DrawIndexedIndirectArgs`: `index_count`,
/// `instance_count`, `first_index`, `base_vertex`, `first_instance`
/// (four `u32`s and one `i32`).
pub const DRAW_INDEXED_INDIRECT_ARGS_SIZE: u64 = 20;

/// Byte size of `wgpu_types::DispatchIndirectArgs`: `x`, `y`, `z`
/// (three `u32`s).
pub const DISPATCH_INDIRECT_ARGS_SIZE: u64 = 12;

/// Byte size of the mesh/task indirect argument struct.
///
/// Upstream `get_src_stride_of_indirect_args` returns
/// `size_of::<wgt::DispatchIndirectArgs>()` for
/// [`DrawCommandFamily::DrawMeshTasks`], so the mesh-task stride equals
/// [`DISPATCH_INDIRECT_ARGS_SIZE`] (12).
pub const DRAW_MESH_TASKS_INDIRECT_ARGS_SIZE: u64 = 12;

/// Required alignment of an indirect buffer offset, in bytes. Upstream spells
/// this as the inline literal `4` at every indirect entry point.
pub const INDIRECT_OFFSET_ALIGNMENT: u64 = 4;

/// Size of the draw count read by `multi_draw_indirect_count`, in bytes.
/// Upstream spells this as the inline local `let count_bytes = 4;`.
pub const INDIRECT_COUNT_BYTES: u64 = 4;

/// The kind of indirect draw command, mirroring upstream
/// `wgpu_core::command::DrawCommandFamily`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DrawCommandFamily {
    /// Non-indexed draw: 16-byte `DrawIndirectArgs`.
    Draw,
    /// Indexed draw: 20-byte `DrawIndexedIndirectArgs`.
    DrawIndexed,
    /// Mesh/task draw: 12-byte `DispatchIndirectArgs`.
    DrawMeshTasks,
}

/// Upstream `get_src_stride_of_indirect_args`: the byte stride between
/// consecutive argument structs in an indirect draw buffer.
///
/// Mirrors the pinned `const fn`: 16 for [`DrawCommandFamily::Draw`], 20 for
/// [`DrawCommandFamily::DrawIndexed`], and 12 for
/// [`DrawCommandFamily::DrawMeshTasks`] (upstream uses
/// `size_of::<DispatchIndirectArgs>()`).
pub fn get_src_stride_of_indirect_args(family: DrawCommandFamily) -> u64 {
    match family {
        DrawCommandFamily::Draw => DRAW_INDIRECT_ARGS_SIZE,
        DrawCommandFamily::DrawIndexed => DRAW_INDEXED_INDIRECT_ARGS_SIZE,
        DrawCommandFamily::DrawMeshTasks => DRAW_MESH_TASKS_INDIRECT_ARGS_SIZE,
    }
}

/// A feature or downlevel gate that [`crate::flags`] does not declare.
///
/// Used as the payload of [`CommandStateError::MissingCapability`]. Each
/// variant corresponds to one upstream flag; see the module table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CommandCapability {
    /// Upstream `Features::MULTI_DRAW_INDIRECT_COUNT`; required by
    /// [`validate_indirect_draw_count`].
    MultiDrawIndirectCount,
    /// Upstream `DownlevelFlags::BASE_VERTEX`; required by
    /// [`validate_draw_indexed`] when `base_vertex != 0`.
    BaseVertex,
    /// Upstream `Features::EXPERIMENTAL_MESH_SHADER_MULTIVIEW`; required by
    /// [`validate_mesh_draw_multiview`] when `multiview_mask` is `Some`.
    ExperimentalMeshShaderMultiview,
}

/// Feature/downlevel gates not declared in [`crate::flags`].
///
/// `Default` leaves every gate disabled; [`CommandStateCapabilities::all`]
/// enables every gate. See the module documentation for the mapping to
/// upstream flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommandStateCapabilities {
    /// Upstream `Features::MULTI_DRAW_INDIRECT_COUNT`.
    pub multi_draw_indirect_count: bool,
    /// Upstream `DownlevelFlags::BASE_VERTEX`.
    pub base_vertex: bool,
    /// Upstream `Features::EXPERIMENTAL_MESH_SHADER_MULTIVIEW`.
    pub experimental_mesh_shader_multiview: bool,
}

impl CommandStateCapabilities {
    /// Enable every capability.
    pub fn all() -> Self {
        Self {
            multi_draw_indirect_count: true,
            base_vertex: true,
            experimental_mesh_shader_multiview: true,
        }
    }

    /// Disable every capability (same as `Default::default()`).
    pub fn empty() -> Self {
        Self::default()
    }

    /// `true` when the named capability is enabled.
    pub fn allows(self, capability: CommandCapability) -> bool {
        match capability {
            CommandCapability::MultiDrawIndirectCount => self.multi_draw_indirect_count,
            CommandCapability::BaseVertex => self.base_vertex,
            CommandCapability::ExperimentalMeshShaderMultiview => {
                self.experimental_mesh_shader_multiview
            }
        }
    }
}

/// Device state consulted by command-state validation.
///
/// `limits` supplies `max_vertex_buffers`,
/// `max_compute_workgroups_per_dimension`, the mesh/task workgroup limits and
/// `max_mesh_multiview_view_count`; `downlevel` supplies `INDIRECT_EXECUTION`;
/// `capabilities` supplies the three upstream flags that [`crate::flags`]
/// cannot express. `features` is carried for context-shape parity and is not
/// read by this slice; see the module documentation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommandStateContext {
    /// Device limits. Read: `max_vertex_buffers`,
    /// `max_compute_workgroups_per_dimension`,
    /// `max_task_workgroups_per_dimension`, `max_task_workgroup_total_count`,
    /// `max_mesh_workgroups_per_dimension`, `max_mesh_workgroup_total_count`
    /// and `max_mesh_multiview_view_count`.
    pub limits: Limits,
    /// Enabled device features (not read by this slice; context-shape parity).
    pub features: Features,
    /// Supported downlevel flags. Read: `INDIRECT_EXECUTION`.
    pub downlevel: DownlevelFlags,
    /// Port-local gates for upstream flags absent from [`crate::flags`].
    pub capabilities: CommandStateCapabilities,
}

impl CommandStateContext {
    /// Build a context with the given device values and every port-local
    /// capability disabled.
    ///
    /// Populate `capabilities` (for example with
    /// [`CommandStateCapabilities::all`]) to enable
    /// `MULTI_DRAW_INDIRECT_COUNT`, `BASE_VERTEX` and
    /// `EXPERIMENTAL_MESH_SHADER_MULTIVIEW`.
    pub fn new(limits: Limits, features: Features, downlevel: DownlevelFlags) -> Self {
        Self {
            limits,
            features,
            downlevel,
            capabilities: CommandStateCapabilities::empty(),
        }
    }

    /// Replace the port-local capabilities and return the context.
    pub fn with_capabilities(mut self, capabilities: CommandStateCapabilities) -> Self {
        self.capabilities = capabilities;
        self
    }
}

impl Default for CommandStateContext {
    /// `Limits::defaults()`, no features, no downlevel flags and no
    /// capabilities.
    fn default() -> Self {
        Self::new(
            Limits::defaults(),
            Features::empty(),
            DownlevelFlags::empty(),
        )
    }
}

/// The parts of an upstream `wgpu_core::resource::Buffer` read by command-state
/// validation: its size and creation usage flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferMetadata {
    /// Total size of the buffer in bytes.
    pub size: BufferAddress,
    /// Usage flags the buffer was created with.
    pub usage: BufferUsages,
}

impl BufferMetadata {
    /// Build buffer metadata from its size and usage flags.
    pub fn new(size: BufferAddress, usage: BufferUsages) -> Self {
        Self { size, usage }
    }

    /// Mirror `Buffer::check_usage`: require every bit of `expected` to be
    /// present in `self.usage`.
    ///
    /// Upstream returns `MissingBufferUsageError { res, actual, expected }`;
    /// the port omits the resource identifier and keeps `actual`/`expected`.
    pub fn check_usage(&self, expected: BufferUsages) -> Result<(), CommandStateError> {
        if self.usage.contains(expected) {
            Ok(())
        } else {
            Err(CommandStateError::MissingBufferUsage {
                actual: self.usage,
                expected,
            })
        }
    }
}

/// A resolved byte range in a buffer, replacing upstream's
/// `Range<BufferAddress>` so the port does not depend on `core::ops::Range`.
///
/// Range resolution through [`resolve_vertex_or_index_binding_range`] always
/// produces `start <= end`; [`BufferRange::size`] uses `saturating_sub` so an
/// arbitrary caller-built value cannot underflow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferRange {
    /// Inclusive start offset in bytes.
    pub start: BufferAddress,
    /// Exclusive end offset in bytes.
    pub end: BufferAddress,
}

impl BufferRange {
    /// Build a range from its start and end offsets.
    pub fn new(start: BufferAddress, end: BufferAddress) -> Self {
        Self { start, end }
    }

    /// `end - start`, saturating at 0 for a reversed caller-built range.
    pub fn size(&self) -> BufferAddress {
        self.end.saturating_sub(self.start)
    }

    /// `true` when `start == end`.
    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }
}

/// The resolved state produced by `RenderPass::set_index_buffer`.
///
/// `index_limit` is the value upstream stores in `IndexState::limit`:
/// the number of complete indices in `range`, ignoring any trailing partial
/// index bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexBufferBinding {
    /// Format of the index buffer.
    pub format: IndexFormat,
    /// Resolved index-buffer range (after zero-size relocation).
    pub range: BufferRange,
    /// Number of indices that fit in `range`.
    pub index_limit: u64,
}

impl IndexBufferBinding {
    /// Build the `IndexState` that upstream would store for this binding.
    pub fn index_state(&self) -> IndexState {
        IndexState::from_binding(self)
    }
}

/// The resolved state produced by a successful `set_vertex_buffer` call.
///
/// Upstream stores the buffer, the resolved range and a dirty flag in
/// `VertexState::slots`; the port returns `slot` and `range`, leaving slot
/// bookkeeping to the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexBufferBinding {
    /// Slot the buffer was bound to.
    pub slot: u32,
    /// Resolved vertex-buffer range (after zero-size relocation).
    pub range: BufferRange,
}

impl VertexBufferBinding {
    /// Resolved binding length in bytes.
    pub fn size(&self) -> BufferAddress {
        self.range.size()
    }
}

/// Upstream `IndexState`: the last index buffer format and its index limit.
///
/// The state starts empty (`buffer_format = None`, `limit = 0`), exactly like
/// upstream's `Default`. `draw_indexed` only reads `limit`; `buffer_format` is
/// stored for parity and for the omitted `is_ready` checks (missing index
/// buffer, strip index format).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexState {
    /// Format of the last bound index buffer, if any.
    pub buffer_format: Option<IndexFormat>,
    /// Maximum number of indices available from the bound range.
    pub limit: u64,
}

impl IndexState {
    /// Apply an index-buffer binding, mirroring upstream
    /// `IndexState::update_buffer`.
    ///
    /// `limit = (range.end - range.start) >> shift`, where `shift` is 1 for
    /// `Uint16` and 2 for `Uint32`. Trailing partial index bytes are ignored.
    pub fn update_buffer(&mut self, range: BufferRange, format: IndexFormat) {
        self.buffer_format = Some(format);
        let shift = match format {
            IndexFormat::Uint16 => 1u32,
            IndexFormat::Uint32 => 2u32,
        };
        self.limit = range.size() >> shift;
    }

    /// Build the state for a resolved [`IndexBufferBinding`].
    pub fn from_binding(binding: &IndexBufferBinding) -> Self {
        let mut state = Self::default();
        state.update_buffer(binding.range, binding.format);
        state
    }

    /// Mirror upstream `IndexState::reset`: clear the format and limit.
    pub fn reset(&mut self) {
        self.buffer_format = None;
        self.limit = 0;
    }

    /// Factor of the inline check in upstream `draw_indexed`:
    /// `last_index = first_index + index_count` (in `u64`); error when
    /// `last_index > self.limit`.
    ///
    /// The check runs even when `index_count == 0`.
    pub fn validate_index_limit(
        &self,
        first_index: u32,
        index_count: u32,
    ) -> Result<(), CommandStateError> {
        let last_index = first_index as u64 + index_count as u64;
        if last_index > self.limit {
            return Err(CommandStateError::IndexBeyondLimit {
                last_index,
                index_limit: self.limit,
            });
        }
        Ok(())
    }
}

/// Resolve the byte range of a vertex or index buffer binding.
///
/// Mirrors `Buffer::resolve_vertex_or_index_binding_range` (which delegates to
/// `Buffer::resolve_binding_size`) with `S = u64`:
///
/// * `size == Some(binding_size)`: `offset + binding_size` must not overflow
///   and must be `<= buffer_size`, otherwise
///   [`CommandStateError::BindingRangeTooLarge`] `{ offset, binding_size,
///   buffer_size }` (checked-addition overflow is reported the same way, as
///   upstream's `checked_add` does).
/// * `size == None`: the range runs from `offset` to `buffer_size`; if
///   `offset > buffer_size`, [`CommandStateError::BindingOffsetTooLarge`]
///   `{ offset, buffer_size }`.
/// * A zero-size result (including `offset == buffer_size` with no explicit
///   size, and `Some(0)` at any offset `<= buffer_size`) is relocated to
///   `align_to(buffer_size, VERTEX_ALIGNMENT)..align_to(buffer_size,
///   VERTEX_ALIGNMENT)`. Upstream does this because HAL ignores zero-size
///   bindings; buffer creation is expected to have added the padding.
pub fn resolve_vertex_or_index_binding_range(
    buffer_size: BufferAddress,
    offset: BufferAddress,
    size: Option<BufferAddress>,
) -> Result<BufferRange, CommandStateError> {
    match size {
        Some(binding_size) => match offset.checked_add(binding_size) {
            Some(end) => {
                if end <= buffer_size {
                    if binding_size == 0 {
                        let target = align_to(buffer_size, VERTEX_ALIGNMENT);
                        Ok(BufferRange::new(target, target))
                    } else {
                        Ok(BufferRange::new(offset, end))
                    }
                } else {
                    Err(CommandStateError::BindingRangeTooLarge {
                        offset,
                        binding_size,
                        buffer_size,
                    })
                }
            }
            None => Err(CommandStateError::BindingRangeTooLarge {
                offset,
                binding_size,
                buffer_size,
            }),
        },
        None => match buffer_size.checked_sub(offset) {
            Some(remaining) => {
                if remaining == 0 {
                    let target = align_to(buffer_size, VERTEX_ALIGNMENT);
                    Ok(BufferRange::new(target, target))
                } else {
                    Ok(BufferRange::new(offset, buffer_size))
                }
            }
            None => Err(CommandStateError::BindingOffsetTooLarge {
                offset,
                buffer_size,
            }),
        },
    }
}

/// Validate `RenderPass::set_index_buffer`.
///
/// Upstream order: buffer has `INDEX` usage; offset is a multiple of
/// `index_format.byte_size()`; range resolution (see
/// [`resolve_vertex_or_index_binding_range`]); compute the index limit.
///
/// On success returns the [`IndexBufferBinding`] with the resolved range and
/// index limit. Use [`IndexState::from_binding`] or
/// [`IndexBufferBinding::index_state`] to obtain the state passed to
/// [`validate_draw_indexed`].
///
/// The upstream tracker merge (`merge_single` with `INDEX`) precedes the usage
/// check but is host state and omitted.
pub fn validate_set_index_buffer(
    buffer: &BufferMetadata,
    index_format: IndexFormat,
    offset: BufferAddress,
    size: Option<BufferAddress>,
) -> Result<IndexBufferBinding, CommandStateError> {
    buffer.check_usage(BufferUsages::INDEX)?;

    let alignment = index_format.byte_size() as usize;
    if !is_multiple_of(offset, u64::from(index_format.byte_size())) {
        return Err(CommandStateError::UnalignedIndexBuffer { offset, alignment });
    }

    let range = resolve_vertex_or_index_binding_range(buffer.size, offset, size)?;
    let mut state = IndexState::default();
    state.update_buffer(range, index_format);
    Ok(IndexBufferBinding {
        format: index_format,
        range,
        index_limit: state.limit,
    })
}

/// Validate `RenderPass::set_vertex_buffer`.
///
/// `buffer == None` is the unbind path and returns `Ok(None)`. Upstream order:
///
/// 1. `slot < limits.max_vertex_buffers`, before anything else (also for
///    `None`);
/// 2. for `Some`: `VERTEX` usage, `offset % VERTEX_ALIGNMENT == 0`, range
///    resolution;
/// 3. for `None`: `offset == 0`, then `size` must be absent or zero.
///
/// On success `Some(VertexBufferBinding { slot, range })` is returned for a
/// real binding and `None` after clearing the slot. The upstream slot array
/// update (`VertexState::set_buffer`/`clear_buffer`) and its vertex-limit
/// refresh are caller state and not modelled.
pub fn validate_set_vertex_buffer(
    slot: u32,
    buffer: Option<&BufferMetadata>,
    offset: BufferAddress,
    size: Option<BufferAddress>,
    ctx: &CommandStateContext,
) -> Result<Option<VertexBufferBinding>, CommandStateError> {
    let max_vertex_buffers = ctx.limits.max_vertex_buffers;
    if slot >= max_vertex_buffers {
        return Err(CommandStateError::VertexBufferIndexOutOfRange {
            index: slot,
            max: max_vertex_buffers,
        });
    }

    match buffer {
        Some(buffer) => {
            buffer.check_usage(BufferUsages::VERTEX)?;

            if !is_multiple_of(offset, VERTEX_ALIGNMENT) {
                return Err(CommandStateError::UnalignedVertexBuffer { slot, offset });
            }

            let range = resolve_vertex_or_index_binding_range(buffer.size, offset, size)?;
            Ok(Some(VertexBufferBinding { slot, range }))
        }
        None => {
            if offset != 0 {
                return Err(CommandStateError::UnbindingVertexBufferOffsetNotZero { slot, offset });
            }
            if let Some(size) = size {
                if size != 0 {
                    return Err(CommandStateError::UnbindingVertexBufferSizeNotZero { slot, size });
                }
            }
            Ok(None)
        }
    }
}

/// Cached vertex/instance draw limits, mirroring upstream `VertexLimits`.
///
/// Upstream builds these once per pipeline/vertex-buffer change with
/// [`VertexLimits::new`] and validates each draw against them. The arithmetic
/// is:
///
/// * a pipeline step with no bound buffer (`None` buffer size) makes `new`
///   return `VertexLimits::default()` — all limits 0, slots 0. Upstream's
///   `VertexState::validate` reports `MissingVertexBuffer` before any draw can
///   observe this sentinel;
/// * if `buffer_size < step.last_stride` the slot's limit is 0;
/// * a zero `step.stride` (after the `last_stride` fit check) gives the slot
///   unlimited capacity (`u64::MAX`), so it does not affect the minimum;
/// * otherwise the slot's limit is
///   `(buffer_size - step.last_stride) / step.stride + 1`;
/// * the minimum vertex-rate limit and minimum instance-rate limit are tracked
///   separately; ties keep the lower slot index (strict `<` comparison);
/// * slots whose pipeline step is `None` are ignored; extra buffer sizes or
///   steps beyond the shorter slice are ignored (`zip` semantics).
///
/// `Default` is the upstream derive value (limits 0, slots 0), **not**
/// "unlimited"; `new` with no pipeline steps yields `u64::MAX` limits. For
/// in-domain buffer sizes the arithmetic is identical to upstream;
/// `saturating_add(1)` totalizes the final `+ 1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VertexLimits {
    /// Minimum number of vertices addressable across vertex-rate buffers.
    pub vertex_limit: u64,
    /// Slot that determined `vertex_limit` (0 when none/tie at slot 0).
    pub vertex_limit_slot: u32,
    /// Minimum number of instances addressable across instance-rate buffers.
    pub instance_limit: u64,
    /// Slot that determined `instance_limit` (0 when none/tie at slot 0).
    pub instance_limit_slot: u32,
}

impl VertexLimits {
    /// Build limits from bound vertex-buffer lengths and the pipeline's vertex
    /// steps.
    ///
    /// `buffer_sizes[i]` is `bound_range.size()` for slot `i` (`None` when the
    /// slot is unbound); `pipeline_steps[i]` is the step for slot `i` (`None`
    /// when the pipeline does not use that slot). The two slices are zipped,
    /// so only indices below `min(buffer_sizes.len(), pipeline_steps.len())`
    /// are visited. Mirrors upstream `VertexLimits::new`.
    pub fn new(
        buffer_sizes: &[Option<BufferAddress>],
        pipeline_steps: &[Option<VertexStep>],
    ) -> Self {
        let mut vertex_limit = u64::MAX;
        let mut vertex_limit_slot = 0u32;
        let mut instance_limit = u64::MAX;
        let mut instance_limit_slot = 0u32;

        let count = if buffer_sizes.len() < pipeline_steps.len() {
            buffer_sizes.len()
        } else {
            pipeline_steps.len()
        };
        let mut idx = 0usize;
        while idx < count {
            let step = match &pipeline_steps[idx] {
                Some(step) => step,
                None => {
                    idx += 1;
                    continue;
                }
            };
            let buffer_size = match buffer_sizes[idx] {
                Some(size) => size,
                None => return Self::default(),
            };

            let limit;
            if buffer_size < step.last_stride {
                limit = 0u64;
            } else if step.stride == 0 {
                idx += 1;
                continue;
            } else {
                limit = ((buffer_size - step.last_stride) / step.stride).saturating_add(1);
            }

            match step.mode {
                VertexStepMode::Vertex => {
                    if limit < vertex_limit {
                        vertex_limit = limit;
                        vertex_limit_slot = idx as u32;
                    }
                }
                VertexStepMode::Instance => {
                    if limit < instance_limit {
                        instance_limit = limit;
                        instance_limit_slot = idx as u32;
                    }
                }
            }
            idx += 1;
        }

        Self {
            vertex_limit,
            vertex_limit_slot,
            instance_limit,
            instance_limit_slot,
        }
    }

    /// Upstream `VertexLimits::validate_vertex_limit`: error when
    /// `first_vertex + vertex_count > vertex_limit` (computed in `u64`).
    pub fn validate_vertex_limit(
        &self,
        first_vertex: u32,
        vertex_count: u32,
    ) -> Result<(), CommandStateError> {
        let last_vertex = first_vertex as u64 + vertex_count as u64;
        if last_vertex > self.vertex_limit {
            return Err(CommandStateError::VertexBeyondLimit {
                last_vertex,
                vertex_limit: self.vertex_limit,
                slot: self.vertex_limit_slot,
            });
        }
        Ok(())
    }

    /// Upstream `VertexLimits::validate_instance_limit`: error when
    /// `first_instance + instance_count > instance_limit` (computed in `u64`).
    pub fn validate_instance_limit(
        &self,
        first_instance: u32,
        instance_count: u32,
    ) -> Result<(), CommandStateError> {
        let last_instance = first_instance as u64 + instance_count as u64;
        if last_instance > self.instance_limit {
            return Err(CommandStateError::InstanceBeyondLimit {
                last_instance,
                instance_limit: self.instance_limit,
                slot: self.instance_limit_slot,
            });
        }
        Ok(())
    }
}

/// Validate `RenderPass::draw`.
///
/// Upstream's surviving checks, in order:
///
/// 1. `VertexLimits::validate_vertex_limit(first_vertex, vertex_count)`;
/// 2. `VertexLimits::validate_instance_limit(first_instance, instance_count)`.
///
/// Zero counts still pass through both checks. The upstream `is_ready` and
/// buffer/binding flush steps are omitted (see the module documentation).
pub fn validate_draw(
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
    vertex_limits: &VertexLimits,
) -> Result<(), CommandStateError> {
    vertex_limits.validate_vertex_limit(first_vertex, vertex_count)?;
    vertex_limits.validate_instance_limit(first_instance, instance_count)?;
    Ok(())
}

/// Validate `RenderPass::draw_indexed`.
///
/// Upstream's surviving checks, in order:
///
/// 1. `last_index = first_index + index_count` against `index_state.limit` →
///    [`CommandStateError::IndexBeyondLimit`] (runs even when `index_count`
///    is 0);
/// 2. `VertexLimits::validate_instance_limit(first_instance, instance_count)`;
/// 3. `base_vertex != 0` requires [`CommandCapability::BaseVertex`]
///    (`DownlevelFlags::BASE_VERTEX`) → [`CommandStateError::MissingCapability`].
///
/// Notably this function does **not** check `vertex_limits.vertex_limit`:
/// upstream `draw_indexed` does not call `validate_vertex_limit`.
///
/// The upstream `is_ready` checks (`MissingPipeline`, `MissingIndexBuffer`,
/// strip-index-format compatibility, `MissingVertexBuffer`, bind groups,
/// immediates) are omitted. See the module documentation.
pub fn validate_draw_indexed(
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
    index_state: &IndexState,
    vertex_limits: &VertexLimits,
    ctx: &CommandStateContext,
) -> Result<(), CommandStateError> {
    index_state.validate_index_limit(first_index, index_count)?;
    vertex_limits.validate_instance_limit(first_instance, instance_count)?;

    if base_vertex != 0 {
        if !ctx.capabilities.allows(CommandCapability::BaseVertex) {
            return Err(CommandStateError::MissingCapability(
                CommandCapability::BaseVertex,
            ));
        }
    }

    Ok(())
}

/// Upstream `wgpu_core::validation::InvalidWorkgroupSizeError` (~2311-2330).
///
/// The mesh/task draw path reaches this through upstream
/// `DrawError::InvalidGroupSize(InvalidWorkgroupSizeError)`; the port exposes
/// it as the payload of [`CommandStateError::InvalidWorkgroupSize`]. Compute
/// dispatches keep their separate upstream `DispatchError::InvalidGroupSize`
/// shape ([`CommandStateError::InvalidGroupSize`]).
///
/// `Zero` is part of the upstream enum for shader/pipeline creation, where a
/// caller checks for a zero total separately; it is never returned by
/// [`WorkgroupSizeCheck::check_and_compute_total_invocations`], and a
/// mesh/task draw with a zero total is valid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InvalidWorkgroupSizeError {
    /// A dimension or the total invocation count exceeds its limit.
    LimitExceeded {
        /// The requested `[x, y, z]` dimensions.
        dimensions: [u32; 3],
        /// The per-axis limits (upstream passes the same limit three times).
        per_dimension_limits: [u32; 3],
        /// Name of the per-dimension limit for the error message.
        per_dimension_limits_desc: &'static str,
        /// The product of the three dimensions, computed with
        /// `saturating_mul` in `u32`.
        total: u32,
        /// The total invocation limit.
        total_limit: u32,
        /// Name of the total limit for the error message.
        total_limit_desc: &'static str,
    },
    /// A workgroup size has a zero total (at least one dimension is zero).
    ///
    /// Upstream shader/pipeline validation returns this separately when it
    /// requires a non-zero workgroup size; this helper never produces it.
    Zero {
        /// The dimensions whose product is zero.
        dimensions: [u32; 3],
    },
}

/// Upstream `wgpu_core::validation::WorkgroupSizeCheck` (~2332-2379).
///
/// A by-value port used by [`validate_draw_mesh_tasks`]. Upstream borrows
/// `dimensions` and `per_dimension_limits` as `&[u32; 3]`; the port stores
/// copies of the fixed-size arrays.
///
/// [`Self::check_and_compute_total_invocations`] computes the product of the
/// three dimensions with `saturating_mul` (a synthetic product above
/// `u32::MAX` therefore saturates to `u32::MAX`), then fails with
/// [`InvalidWorkgroupSizeError::LimitExceeded`] when the total exceeds
/// `total_limit` **or** any dimension exceeds its per-dimension limit. Zero
/// dimensions are allowed: this helper does not implement upstream's separate
/// zero-size check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkgroupSizeCheck {
    /// Requested `[x, y, z]` dimensions.
    pub dimensions: [u32; 3],
    /// Per-axis limits.
    pub per_dimension_limits: [u32; 3],
    /// Name of the per-dimension limit for the error message.
    pub per_dimension_limits_desc: &'static str,
    /// Total invocation limit.
    pub total_limit: u32,
    /// Name of the total limit for the error message.
    pub total_limit_desc: &'static str,
}

impl WorkgroupSizeCheck {
    /// Check the dimensions against the per-dimension and total limits and
    /// return the (saturating) total invocation count.
    ///
    /// Mirrors upstream
    /// `WorkgroupSizeCheck::check_and_compute_total_invocations`: the total is
    /// computed first, then `total > total_limit` and any
    /// `dimension > per_dimension_limit` are combined into one
    /// [`InvalidWorkgroupSizeError::LimitExceeded`] carrying all fields (even
    /// when both conditions hold). Zero dimensions are accepted.
    pub fn check_and_compute_total_invocations(
        self,
    ) -> Result<u32, InvalidWorkgroupSizeError> {
        let mut total: u32 = 1u32;
        let mut index: usize = 0;
        while index < 3 {
            total = total.saturating_mul(self.dimensions[index]);
            index += 1;
        }

        let invalid_total_invocations = total > self.total_limit;

        let mut dimension_too_large = false;
        index = 0;
        while index < 3 {
            if self.dimensions[index] > self.per_dimension_limits[index] {
                dimension_too_large = true;
            }
            index += 1;
        }

        if invalid_total_invocations || dimension_too_large {
            Err(InvalidWorkgroupSizeError::LimitExceeded {
                dimensions: self.dimensions,
                per_dimension_limits: self.per_dimension_limits,
                per_dimension_limits_desc: self.per_dimension_limits_desc,
                total,
                total_limit: self.total_limit,
                total_limit_desc: self.total_limit_desc,
            })
        } else {
            Ok(total)
        }
    }
}

/// Validate the mesh-shader multiview gate, mirroring upstream
/// `wgpu_core::command::draw::validate_mesh_draw_multiview` (~176-197).
///
/// When `multiview_mask` is `Some(mask)`, the highest set bit is the highest
/// view index (`31 - mask.leading_zeros()`). Upstream accepts the mask only
/// when `Features::EXPERIMENTAL_MESH_SHADER_MULTIVIEW` is enabled — modelled
/// by [`CommandCapability::ExperimentalMeshShaderMultiview`] — **and**
/// `highest_view_index < limits.max_mesh_multiview_view_count`; otherwise it
/// reports upstream `DrawError::MeshPipelineMultiviewLimitsViolated`, here
/// [`CommandStateError::MeshPipelineMultiviewLimitsViolated`]
/// `{ highest_view_index, max_multiviews }`. A missing feature and an
/// out-of-range index produce the same error (upstream combines them in one
/// `if`).
///
/// `None` always succeeds, even without the feature and with a zero limit.
/// Upstream's mask is `Option<NonZeroU32>`; the port uses `Option<u32>` and
/// totalizes `Some(0)` as `None` (a zero mask selects no view and cannot occur
/// in a validated render pass, which rejects it before a draw is recorded).
pub fn validate_mesh_draw_multiview(
    multiview_mask: Option<u32>,
    ctx: &CommandStateContext,
) -> Result<(), CommandStateError> {
    let mask = match multiview_mask {
        Some(mask) => mask,
        None => return Ok(()),
    };
    if mask == 0 {
        return Ok(());
    }

    let highest_view_index = 31u32 - mask.leading_zeros();
    let max_multiviews = ctx.limits.max_mesh_multiview_view_count;
    if !ctx
        .capabilities
        .allows(CommandCapability::ExperimentalMeshShaderMultiview)
        || highest_view_index >= max_multiviews
    {
        return Err(CommandStateError::MeshPipelineMultiviewLimitsViolated {
            highest_view_index,
            max_multiviews,
        });
    }
    Ok(())
}

/// Validate `RenderPass::draw_mesh_tasks`, mirroring upstream `draw_mesh_tasks`
/// (~3151-3199) after the omitted `is_ready` and flush steps.
///
/// Upstream's surviving checks, in order:
///
/// 1. [`validate_mesh_draw_multiview`] (when the pass has a multiview mask);
/// 2. `WorkgroupSizeCheck::check_and_compute_total_invocations` with the limit
///    pair chosen by `has_task_shader` (upstream
///    `RenderPipeline::has_task_shader`):
///    * `true` → `max_task_workgroups_per_dimension` and
///      `max_task_workgroup_total_count`;
///    * `false` → `max_mesh_workgroups_per_dimension` and
///      `max_mesh_workgroup_total_count`;
///    The per-dimension limit is `[limit; 3]`, the total is
///    `x.saturating_mul(y).saturating_mul(z)`. The two description strings are
///    always `"max_task_mesh_workgroups_per_dimension"` and
///    `"max_task_mesh_workgroup_total_count"`, exactly as upstream, in both
///    branches.
///
/// A dimension or total over its limit returns
/// [`CommandStateError::InvalidWorkgroupSize`] wrapping
/// [`InvalidWorkgroupSizeError::LimitExceeded`]. Zero counts are valid and do
/// not error; the returned total (which may be 0) is the value upstream uses
/// for its `if total_count > 0` raw-draw guard. All four mesh/task workgroup
/// limits are `0` in `Limits::defaults()`, so `[0, 0, 0]` passes with defaults
/// and any non-zero dimension fails the per-dimension check. The compute
/// dispatch limit `max_compute_workgroups_per_dimension` is not consulted.
///
/// Upstream's `is_ready` (`WrongPipelineType`, `MissingPipeline`, bind
/// groups/immediates, missing blend constant/vertex buffers), binding and
/// immediate flushes, and the HAL call are omitted. `has_task_shader` is
/// supplied by the caller instead of being read from a pipeline object.
pub fn validate_draw_mesh_tasks(
    group_count: [u32; 3],
    has_task_shader: bool,
    multiview_mask: Option<u32>,
    ctx: &CommandStateContext,
) -> Result<u32, CommandStateError> {
    validate_mesh_draw_multiview(multiview_mask, ctx)?;

    let mut groups_size_limit = ctx.limits.max_mesh_workgroups_per_dimension;
    let mut max_groups = ctx.limits.max_mesh_workgroup_total_count;
    if has_task_shader {
        groups_size_limit = ctx.limits.max_task_workgroups_per_dimension;
        max_groups = ctx.limits.max_task_workgroup_total_count;
    }

    let check = WorkgroupSizeCheck {
        dimensions: group_count,
        per_dimension_limits: [groups_size_limit, groups_size_limit, groups_size_limit],
        per_dimension_limits_desc: "max_task_mesh_workgroups_per_dimension",
        total_limit: max_groups,
        total_limit_desc: "max_task_mesh_workgroup_total_count",
    };
    match check.check_and_compute_total_invocations() {
        Ok(total) => Ok(total),
        Err(error) => Err(CommandStateError::InvalidWorkgroupSize(error)),
    }
}

/// Resolved information from a successful [`validate_indirect_draw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndirectDrawInfo {
    /// Draw family whose stride was used.
    pub family: DrawCommandFamily,
    /// Number of indirect draws requested by the caller (1 for `draw_indirect`
    /// and `draw_mesh_tasks_indirect`).
    pub count: u32,
    /// Source stride between argument structs (`get_src_stride_of_indirect_args`):
    /// 16, 20 or 12 bytes.
    pub stride: u64,
    /// Total bytes spanned by the arguments: `stride * count` (0 when `count == 0`).
    pub args_size: u64,
    /// Offset of the first argument struct.
    pub offset: BufferAddress,
}

/// Validate an indirect draw command family, mirroring upstream
/// `multi_draw_indirect`.
///
/// `count` is 1 for `draw_indirect` / `draw_indexed_indirect` /
/// `draw_mesh_tasks_indirect` and the caller's count for
/// `multi_draw_indirect` / `multi_draw_indexed_indirect` /
/// `multi_draw_mesh_tasks_indirect`. Checks, in order (see the module
/// documentation for detail):
///
/// 1. `downlevel` has `INDIRECT_EXECUTION`;
/// 2. the indirect buffer has `INDIRECT` usage;
/// 3. `offset % 4 == 0`;
/// 4. `stride * count` fits at `offset` (`args_size <= buffer.size &&
///    buffer.size - args_size >= offset`). `stride` is 16 for `Draw`, 20 for
///    `DrawIndexed` and 12 for `DrawMeshTasks`.
///
/// A zero count still runs every check above and then returns `Ok`; upstream
/// skips memory initialization and the raw draw after those checks.
///
/// This is the family-generic core **after** upstream's mesh-shader multiview
/// gate. It does not run [`validate_mesh_draw_multiview`]; a caller passing
/// [`DrawCommandFamily::DrawMeshTasks`] directly is responsible for that check
/// (upstream runs it before the checks above). The mesh-task wrappers
/// [`validate_draw_mesh_tasks_indirect`] and
/// [`validate_multi_draw_mesh_tasks_indirect`] run it first.
pub fn validate_indirect_draw(
    family: DrawCommandFamily,
    buffer: &BufferMetadata,
    offset: BufferAddress,
    count: u32,
    ctx: &CommandStateContext,
) -> Result<IndirectDrawInfo, CommandStateError> {
    if !ctx
        .downlevel
        .contains(DownlevelFlags::INDIRECT_EXECUTION)
    {
        return Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION,
        ));
    }

    buffer.check_usage(BufferUsages::INDIRECT)?;

    if !is_multiple_of(offset, INDIRECT_OFFSET_ALIGNMENT) {
        return Err(CommandStateError::UnalignedIndirectBufferOffset(offset));
    }

    let stride = get_src_stride_of_indirect_args(family);
    let args_size = match stride.checked_mul(u64::from(count)) {
        Some(size) => {
            if size <= buffer.size && buffer.size - size >= offset {
                size
            } else {
                return Err(CommandStateError::IndirectBufferOverrun {
                    count,
                    offset,
                    args_size: size,
                    buffer_size: buffer.size,
                });
            }
        }
        None => {
            return Err(CommandStateError::IndirectBufferOverrun {
                count,
                offset,
                args_size: u64::MAX,
                buffer_size: buffer.size,
            });
        }
    };

    Ok(IndirectDrawInfo {
        family,
        count,
        stride,
        args_size,
        offset,
    })
}

/// Validate `RenderPass::draw_indirect` (non-indexed, one 16-byte argument
/// struct).
pub fn validate_draw_indirect(
    buffer: &BufferMetadata,
    offset: BufferAddress,
    ctx: &CommandStateContext,
) -> Result<IndirectDrawInfo, CommandStateError> {
    validate_indirect_draw(DrawCommandFamily::Draw, buffer, offset, 1, ctx)
}

/// Validate `RenderPass::draw_indexed_indirect` (indexed, one 20-byte argument
/// struct).
pub fn validate_draw_indexed_indirect(
    buffer: &BufferMetadata,
    offset: BufferAddress,
    ctx: &CommandStateContext,
) -> Result<IndirectDrawInfo, CommandStateError> {
    validate_indirect_draw(DrawCommandFamily::DrawIndexed, buffer, offset, 1, ctx)
}

/// Validate `RenderPass::multi_draw_indirect` (non-indexed, `count` 16-byte
/// argument structs).
pub fn validate_multi_draw_indirect(
    buffer: &BufferMetadata,
    offset: BufferAddress,
    count: u32,
    ctx: &CommandStateContext,
) -> Result<IndirectDrawInfo, CommandStateError> {
    validate_indirect_draw(DrawCommandFamily::Draw, buffer, offset, count, ctx)
}

/// Validate `RenderPass::multi_draw_indexed_indirect` (indexed, `count`
/// 20-byte argument structs).
pub fn validate_multi_draw_indexed_indirect(
    buffer: &BufferMetadata,
    offset: BufferAddress,
    count: u32,
    ctx: &CommandStateContext,
) -> Result<IndirectDrawInfo, CommandStateError> {
    validate_indirect_draw(DrawCommandFamily::DrawIndexed, buffer, offset, count, ctx)
}

/// Validate `RenderPass::draw_mesh_tasks_indirect` (mesh/task pipeline, one
/// 12-byte `DispatchIndirectArgs` argument struct).
///
/// Upstream routes this through `multi_draw_indirect` with
/// `DrawCommandFamily::DrawMeshTasks` and `count = 1`. Order after the omitted
/// `is_ready`/flush steps: [`validate_mesh_draw_multiview`] first, then the
/// common indirect checks of [`validate_indirect_draw`] — `INDIRECT_EXECUTION`,
/// `INDIRECT` usage, `offset % 4 == 0`, and a 12-byte fit at `offset`.
pub fn validate_draw_mesh_tasks_indirect(
    buffer: &BufferMetadata,
    offset: BufferAddress,
    multiview_mask: Option<u32>,
    ctx: &CommandStateContext,
) -> Result<IndirectDrawInfo, CommandStateError> {
    validate_mesh_draw_multiview(multiview_mask, ctx)?;
    validate_indirect_draw(DrawCommandFamily::DrawMeshTasks, buffer, offset, 1, ctx)
}

/// Validate `RenderPass::multi_draw_mesh_tasks_indirect` (mesh/task pipeline,
/// `count` 12-byte `DispatchIndirectArgs` argument structs).
///
/// Same order as [`validate_draw_mesh_tasks_indirect`]:
/// [`validate_mesh_draw_multiview`] first, then the family-generic indirect
/// checks with a 12-byte stride. `count == 0` still runs every check.
pub fn validate_multi_draw_mesh_tasks_indirect(
    buffer: &BufferMetadata,
    offset: BufferAddress,
    count: u32,
    multiview_mask: Option<u32>,
    ctx: &CommandStateContext,
) -> Result<IndirectDrawInfo, CommandStateError> {
    validate_mesh_draw_multiview(multiview_mask, ctx)?;
    validate_indirect_draw(DrawCommandFamily::DrawMeshTasks, buffer, offset, count, ctx)
}

/// Resolved information from a successful [`validate_indirect_draw_count`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndirectDrawCountInfo {
    /// Draw family whose stride was used.
    pub family: DrawCommandFamily,
    /// Maximum number of draws the caller may execute.
    pub max_count: u32,
    /// Source stride between argument structs (16, 20 or 12).
    pub stride: u64,
    /// Total bytes spanned by the indirect arguments: `stride * max_count`.
    pub args_size: u64,
    /// Offset of the first indirect argument struct.
    pub indirect_offset: BufferAddress,
    /// Offset of the 4-byte draw count in the count buffer.
    pub count_buffer_offset: BufferAddress,
    /// Number of count bytes required (always 4).
    pub count_bytes: u64,
}

/// Validate a `multi_draw_indirect_count` command family, mirroring upstream
/// `multi_draw_indirect_count`.
///
/// Checks, in order (see the module documentation for detail):
///
/// 1. [`CommandCapability::MultiDrawIndirectCount`] is enabled;
/// 2. `downlevel` has `INDIRECT_EXECUTION`;
/// 3. the indirect buffer has `INDIRECT` usage;
/// 4. the count buffer has `INDIRECT` usage;
/// 5. `offset % 4 == 0` (the count buffer offset is not alignment-checked);
/// 6. `stride * max_count` fits at `offset` (upstream reports `count: 1` in
///    the `IndirectBufferOverrun` payload regardless of `max_count`);
/// 7. the count buffer holds 4 bytes at `count_buffer_offset`.
///
/// `stride` is 16 for `Draw`, 20 for `DrawIndexed` and 12 for `DrawMeshTasks`.
/// This is the family-generic core **after** upstream's mesh-shader multiview
/// gate; a caller passing [`DrawCommandFamily::DrawMeshTasks`] directly is
/// responsible for [`validate_mesh_draw_multiview`] (which upstream runs before
/// even the `MULTI_DRAW_INDIRECT_COUNT` feature check). The mesh-task wrapper
/// [`validate_multi_draw_mesh_tasks_indirect_count`] runs it first.
pub fn validate_indirect_draw_count(
    family: DrawCommandFamily,
    indirect_buffer: &BufferMetadata,
    offset: BufferAddress,
    count_buffer: &BufferMetadata,
    count_buffer_offset: BufferAddress,
    max_count: u32,
    ctx: &CommandStateContext,
) -> Result<IndirectDrawCountInfo, CommandStateError> {
    if !ctx
        .capabilities
        .allows(CommandCapability::MultiDrawIndirectCount)
    {
        return Err(CommandStateError::MissingCapability(
            CommandCapability::MultiDrawIndirectCount,
        ));
    }

    if !ctx
        .downlevel
        .contains(DownlevelFlags::INDIRECT_EXECUTION)
    {
        return Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION,
        ));
    }

    indirect_buffer.check_usage(BufferUsages::INDIRECT)?;
    count_buffer.check_usage(BufferUsages::INDIRECT)?;

    if !is_multiple_of(offset, INDIRECT_OFFSET_ALIGNMENT) {
        return Err(CommandStateError::UnalignedIndirectBufferOffset(offset));
    }

    let stride = get_src_stride_of_indirect_args(family);
    let args_size = match stride.checked_mul(u64::from(max_count)) {
        Some(size) => {
            if size <= indirect_buffer.size && indirect_buffer.size - size >= offset {
                size
            } else {
                return Err(CommandStateError::IndirectBufferOverrun {
                    count: 1,
                    offset,
                    args_size: size,
                    buffer_size: indirect_buffer.size,
                });
            }
        }
        None => {
            return Err(CommandStateError::IndirectBufferOverrun {
                count: 1,
                offset,
                args_size: u64::MAX,
                buffer_size: indirect_buffer.size,
            });
        }
    };

    let count_bytes = INDIRECT_COUNT_BYTES;
    let count_fits = if count_buffer.size < count_bytes {
        false
    } else {
        count_buffer.size - count_bytes >= count_buffer_offset
    };
    if !count_fits {
        return Err(CommandStateError::IndirectCountBufferOverrun {
            begin_count_offset: count_buffer_offset,
            count_bytes,
            count_buffer_size: count_buffer.size,
        });
    }

    Ok(IndirectDrawCountInfo {
        family,
        max_count,
        stride,
        args_size,
        indirect_offset: offset,
        count_buffer_offset,
        count_bytes,
    })
}

/// Validate `RenderPass::multi_draw_indirect_count` (non-indexed, 16-byte
/// indirect arguments).
pub fn validate_multi_draw_indirect_count(
    indirect_buffer: &BufferMetadata,
    offset: BufferAddress,
    count_buffer: &BufferMetadata,
    count_buffer_offset: BufferAddress,
    max_count: u32,
    ctx: &CommandStateContext,
) -> Result<IndirectDrawCountInfo, CommandStateError> {
    validate_indirect_draw_count(
        DrawCommandFamily::Draw,
        indirect_buffer,
        offset,
        count_buffer,
        count_buffer_offset,
        max_count,
        ctx,
    )
}

/// Validate `RenderPass::multi_draw_indexed_indirect_count` (indexed, 20-byte
/// indirect arguments).
pub fn validate_multi_draw_indexed_indirect_count(
    indirect_buffer: &BufferMetadata,
    offset: BufferAddress,
    count_buffer: &BufferMetadata,
    count_buffer_offset: BufferAddress,
    max_count: u32,
    ctx: &CommandStateContext,
) -> Result<IndirectDrawCountInfo, CommandStateError> {
    validate_indirect_draw_count(
        DrawCommandFamily::DrawIndexed,
        indirect_buffer,
        offset,
        count_buffer,
        count_buffer_offset,
        max_count,
        ctx,
    )
}

/// Validate `RenderPass::multi_draw_mesh_tasks_indirect_count` (mesh/task
/// pipeline, `max_count` 12-byte `DispatchIndirectArgs` structs plus a 4-byte
/// draw count).
///
/// Upstream `multi_draw_indirect_count` order, after the omitted `is_ready` and
/// flush steps:
///
/// 1. [`validate_mesh_draw_multiview`] (`DrawMeshTasks` family only);
/// 2. [`CommandCapability::MultiDrawIndirectCount`];
/// 3. `downlevel` has `INDIRECT_EXECUTION`;
/// 4. the indirect buffer has `INDIRECT` usage;
/// 5. the count buffer has `INDIRECT` usage;
/// 6. `offset % 4 == 0`;
/// 7. `12 * max_count` fits at `offset` (the `IndirectBufferOverrun` payload
///    hard-codes `count: 1`);
/// 8. the count buffer holds 4 bytes at `count_buffer_offset`.
///
/// Steps 2-8 are [`validate_indirect_draw_count`] with
/// [`DrawCommandFamily::DrawMeshTasks`]; the multiview gate runs before all of
/// them because upstream performs it before the feature requirement.
pub fn validate_multi_draw_mesh_tasks_indirect_count(
    indirect_buffer: &BufferMetadata,
    offset: BufferAddress,
    count_buffer: &BufferMetadata,
    count_buffer_offset: BufferAddress,
    max_count: u32,
    multiview_mask: Option<u32>,
    ctx: &CommandStateContext,
) -> Result<IndirectDrawCountInfo, CommandStateError> {
    validate_mesh_draw_multiview(multiview_mask, ctx)?;
    validate_indirect_draw_count(
        DrawCommandFamily::DrawMeshTasks,
        indirect_buffer,
        offset,
        count_buffer,
        count_buffer_offset,
        max_count,
        ctx,
    )
}

/// Validate `ComputePass::dispatch_workgroups`.
///
/// Each `groups[i]` must be `<= limits.max_compute_workgroups_per_dimension`;
/// if any exceeds it, [`CommandStateError::InvalidGroupSize`] carries the whole
/// `groups` array and the limit. Equality and zero are allowed, and upstream
/// imposes no total-count or product check here. Upstream's `is_ready`,
/// binding flush and immediate flush are omitted.
pub fn validate_dispatch_workgroups(
    groups: [u32; 3],
    ctx: &CommandStateContext,
) -> Result<(), CommandStateError> {
    let groups_size_limit = ctx.limits.max_compute_workgroups_per_dimension;
    let mut idx = 0usize;
    while idx < 3 {
        if groups[idx] > groups_size_limit {
            return Err(CommandStateError::InvalidGroupSize {
                current: groups,
                limit: groups_size_limit,
            });
        }
        idx += 1;
    }
    Ok(())
}

/// Validate `ComputePass::dispatch_workgroups_indirect`.
///
/// Upstream checks, in order:
///
/// 1. `downlevel` has `INDIRECT_EXECUTION` → `MissingDownlevelFlags`;
/// 2. the buffer has `INDIRECT` usage → `MissingBufferUsage`;
/// 3. `offset % 4 == 0` → `UnalignedIndirectBufferOffset`;
/// 4. 12 bytes fit at `offset`: `buffer.size >= 12 && buffer.size - 12 >=
///    offset` → [`CommandStateError::DispatchIndirectBufferOverrun`]
///    `{ args_size: 12, offset, buffer_size }`.
///
/// Upstream computes the argument size with
/// `size_of::<wgpu_types::DispatchIndirectArgs>()` (12). The argument contents
/// are read only by the omitted indirect-validation pass (or the GPU).
pub fn validate_dispatch_workgroups_indirect(
    buffer: &BufferMetadata,
    offset: BufferAddress,
    ctx: &CommandStateContext,
) -> Result<(), CommandStateError> {
    if !ctx
        .downlevel
        .contains(DownlevelFlags::INDIRECT_EXECUTION)
    {
        return Err(CommandStateError::MissingDownlevelFlags(
            DownlevelFlags::INDIRECT_EXECUTION,
        ));
    }

    buffer.check_usage(BufferUsages::INDIRECT)?;

    if !is_multiple_of(offset, INDIRECT_OFFSET_ALIGNMENT) {
        return Err(CommandStateError::UnalignedIndirectBufferOffset(offset));
    }

    let args_size = DISPATCH_INDIRECT_ARGS_SIZE;
    let fits = if buffer.size < args_size {
        false
    } else {
        buffer.size - args_size >= offset
    };
    if !fits {
        return Err(CommandStateError::DispatchIndirectBufferOverrun {
            args_size,
            offset,
            buffer_size: buffer.size,
        });
    }

    Ok(())
}

/// An error from any command-state validator in this module.
///
/// Mirrors the validation-relevant variants of upstream
/// `RenderPassErrorInner` / `RenderCommandError` / `DrawError` /
/// `BindingError` and `ComputePassErrorInner` / `DispatchError`, flattened.
/// Pass scopes, resource identifiers (`MissingBufferUsageError.res`,
/// `BindingError.buffer`) and the distinction between a direct
/// `RenderCommandError` and a nested `BindingError` are omitted; numeric
/// payloads and field names follow upstream.
///
/// `MissingBufferUsage` carries the actual and expected usages.
/// `MissingDownlevelFlags` is used for `INDIRECT_EXECUTION`.
/// `MissingCapability` carries the upstream flag (absent from
/// [`crate::flags`]) that is missing: `MULTI_DRAW_INDIRECT_COUNT` (upstream
/// `MissingFeatures`), `BASE_VERTEX` (upstream `MissingDownlevelFlags`), or
/// `EXPERIMENTAL_MESH_SHADER_MULTIVIEW` (upstream `MissingFeatures` for calls
/// that go through `MissingCapability`). The mesh-shader multiview gate
/// itself reports [`CommandStateError::MeshPipelineMultiviewLimitsViolated`]
/// even when only the feature is missing, exactly like upstream
/// `validate_mesh_draw_multiview`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CommandStateError {
    /// A buffer lacks the usage required by the command.
    MissingBufferUsage {
        /// Usage flags the buffer actually has.
        actual: BufferUsages,
        /// Usage flag the command requires (`INDEX`, `VERTEX` or `INDIRECT`).
        expected: BufferUsages,
    },
    /// A required downlevel flag from [`crate::flags::DownlevelFlags`] is not
    /// available (`INDIRECT_EXECUTION`).
    MissingDownlevelFlags(DownlevelFlags),
    /// A required feature/downlevel gate absent from [`crate::flags`] is not
    /// enabled; see [`CommandCapability`].
    MissingCapability(CommandCapability),
    /// `set_vertex_buffer` slot is `>= limits.max_vertex_buffers`.
    VertexBufferIndexOutOfRange {
        /// Requested slot.
        index: u32,
        /// `limits.max_vertex_buffers`.
        max: u32,
    },
    /// `set_vertex_buffer` offset is not a multiple of `VERTEX_ALIGNMENT` (4).
    UnalignedVertexBuffer {
        /// Slot being bound.
        slot: u32,
        /// Requested byte offset.
        offset: BufferAddress,
    },
    /// `set_index_buffer` offset is not a multiple of the index format's byte
    /// size.
    UnalignedIndexBuffer {
        /// Requested byte offset.
        offset: BufferAddress,
        /// Required alignment in bytes: 2 for `Uint16`, 4 for `Uint32`.
        alignment: usize,
    },
    /// An explicit binding size overruns the buffer (or `offset + size`
    /// overflows `u64`).
    BindingRangeTooLarge {
        /// Requested byte offset.
        offset: BufferAddress,
        /// Requested explicit binding size.
        binding_size: BufferAddress,
        /// Total buffer size.
        buffer_size: BufferAddress,
    },
    /// An implicit (`size == None`) binding starts past the end of the buffer.
    BindingOffsetTooLarge {
        /// Requested byte offset.
        offset: BufferAddress,
        /// Total buffer size.
        buffer_size: BufferAddress,
    },
    /// Unbinding a vertex buffer slot requires `offset == 0`.
    UnbindingVertexBufferOffsetNotZero {
        /// Slot being unbound.
        slot: u32,
        /// Requested nonzero offset.
        offset: BufferAddress,
    },
    /// Unbinding a vertex buffer slot requires `size` to be absent or zero.
    UnbindingVertexBufferSizeNotZero {
        /// Slot being unbound.
        slot: u32,
        /// Requested nonzero size.
        size: BufferAddress,
    },
    /// `draw_indexed`'s index range ends past the index limit.
    IndexBeyondLimit {
        /// `first_index + index_count`, computed in `u64`.
        last_index: u64,
        /// `IndexState::limit` (number of complete indices in the binding).
        index_limit: u64,
    },
    /// A non-indexed draw's vertex range ends past the shortest vertex-rate
    /// buffer's limit.
    VertexBeyondLimit {
        /// `first_vertex + vertex_count`, computed in `u64`.
        last_vertex: u64,
        /// `VertexLimits::vertex_limit`.
        vertex_limit: u64,
        /// Slot that determined the limit.
        slot: u32,
    },
    /// A draw's instance range ends past the shortest instance-rate buffer's
    /// limit.
    InstanceBeyondLimit {
        /// `first_instance + instance_count`, computed in `u64`.
        last_instance: u64,
        /// `VertexLimits::instance_limit`.
        instance_limit: u64,
        /// Slot that determined the limit.
        slot: u32,
    },
    /// A mesh/task draw in a multiview render pass lacks upstream
    /// `Features::EXPERIMENTAL_MESH_SHADER_MULTIVIEW` (modelled by
    /// [`CommandCapability::ExperimentalMeshShaderMultiview`]) or addresses a
    /// view above `limits.max_mesh_multiview_view_count`.
    ///
    /// Upstream `DrawError::MeshPipelineMultiviewLimitsViolated`: the highest
    /// set bit of the pass's multiview mask must be below `max_multiviews`
    /// when the feature is enabled; otherwise this error carries both values.
    MeshPipelineMultiviewLimitsViolated {
        /// Highest set bit (0-based view index) of the multiview mask.
        highest_view_index: u32,
        /// `limits.max_mesh_multiview_view_count`.
        max_multiviews: u32,
    },
    /// A mesh/task draw's group counts exceed the per-dimension or total
    /// workgroup limits.
    ///
    /// Upstream `DrawError::InvalidGroupSize(InvalidWorkgroupSizeError)`; the
    /// payload is [`InvalidWorkgroupSizeError::LimitExceeded`] with
    /// `{ dimensions, per_dimension_limits, per_dimension_limits_desc, total,
    /// total_limit, total_limit_desc }`. Compute dispatch's separate
    /// `DispatchError::InvalidGroupSize` shape is
    /// [`CommandStateError::InvalidGroupSize`].
    InvalidWorkgroupSize(InvalidWorkgroupSizeError),
    /// A dispatch group dimension exceeds
    /// `limits.max_compute_workgroups_per_dimension`.
    InvalidGroupSize {
        /// The full requested `[x, y, z]` group size.
        current: [u32; 3],
        /// `limits.max_compute_workgroups_per_dimension`.
        limit: u32,
    },
    /// An indirect buffer offset is not a multiple of 4.
    UnalignedIndirectBufferOffset(BufferAddress),
    /// The indirect draw arguments (`stride * count` bytes at `offset`) do not
    /// fit in the indirect buffer.
    ///
    /// Used by the render-pass indirect draw and count paths. Upstream's
    /// `multi_draw_indirect_count` reports `count: 1` here regardless of
    /// `max_count`.
    IndirectBufferOverrun {
        /// Draw count from the request (1 for count-buffer variants).
        count: u32,
        /// Requested offset of the first argument struct.
        offset: BufferAddress,
        /// Total bytes required (`stride * count`, or `u64::MAX` on overflow).
        args_size: u64,
        /// Total size of the indirect buffer.
        buffer_size: BufferAddress,
    },
    /// The 12-byte dispatch indirect arguments do not fit at `offset`.
    ///
    /// Upstream's compute-pass `IndirectBufferOverrun` has no `count` field;
    /// this variant preserves that payload shape.
    DispatchIndirectBufferOverrun {
        /// Required argument size (12).
        args_size: u64,
        /// Requested offset of the arguments.
        offset: BufferAddress,
        /// Total size of the indirect buffer.
        buffer_size: BufferAddress,
    },
    /// The 4-byte draw count does not fit at `count_buffer_offset` in the
    /// count buffer.
    IndirectCountBufferOverrun {
        /// Offset of the count in the count buffer.
        begin_count_offset: BufferAddress,
        /// Number of count bytes required (4).
        count_bytes: u64,
        /// Total size of the count buffer.
        count_buffer_size: BufferAddress,
    },
}
