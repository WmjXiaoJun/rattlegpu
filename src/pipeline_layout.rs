//! Pipeline-layout descriptor validation (phase 3 batch).
//!
//! This module ports the host-independent validation performed by
//! `Device::create_pipeline_layout_impl` in pinned
//! `wgpu-core/src/device/resource.rs` (lines 4382-4493), together with the
//! validation-relevant parts of `PipelineLayoutDescriptor` and
//! `CreatePipelineLayoutError` from `wgpu-core/src/binding_model.rs`
//! (lines 1389-1435 and 1476-1499), the fields of upstream's
//! `PipelineLayout` result (lines 1501-1512), and the immediate-data
//! constants from `wgpu-types` (`IMMEDIATE_DATA_ALIGNMENT`,
//! `Features::IMMEDIATES` and `Limits::max_immediate_size`).
//!
//! Upstream is pinned at commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`.
//!
//! # What is checked, in upstream order
//!
//! [`validate_pipeline_layout`] performs exactly the checks below in exactly
//! the order upstream performs them. The first failure is returned.
//!
//! 1. `desc.bind_group_layouts.len() > limits.max_bind_groups as usize` ->
//!    [`CreatePipelineLayoutError::TooManyGroups`]. Every slot counts,
//!    including `None` slots: upstream compares the slice length before it
//!    iterates over the options.
//! 2. `desc.immediate_size != 0` requires upstream
//!    `wgpu_types::Features::IMMEDIATES` ->
//!    [`CreatePipelineLayoutError::MissingFeatures`]. The port's
//!    [`crate::flags::Features`] has all 32 bits allocated and cannot carry
//!    `IMMEDIATES`, so the context has an explicit
//!    [`PipelineLayoutValidationContext::immediates`] boolean standing in for
//!    that feature.
//! 3. `limits.max_immediate_size < desc.immediate_size` ->
//!    [`CreatePipelineLayoutError::ImmediateRangeTooLarge`].
//! 4. `desc.immediate_size` is not a multiple of
//!    [`IMMEDIATE_DATA_ALIGNMENT`] (4) ->
//!    [`CreatePipelineLayoutError::MisalignedImmediateSize`].
//!
//!    Steps 2 and 3 precede the alignment check. A non-zero misaligned size
//!    without the feature reports `MissingFeatures`; a size over the limit
//!    reports `ImmediateRangeTooLarge` even when it is also misaligned. `0`
//!    needs neither the feature nor the limit and is always aligned.
//! 5. For every `Some(layout)` slot, in descriptor order, merge that
//!    layout's `binding_count_validator` into one pipeline-wide
//!    [`BindingTypeMaxCountValidator`]; `None` slots are skipped. (Upstream
//!    also checks device ownership and the layout's exclusive-pipeline
//!    marker at this point; both checks are omitted here, see below.)
//! 6. `merged_validator.validate(&limits, strict_webgpu_compliance)` ->
//!    [`CreatePipelineLayoutError::TooManyBindings`]. The validator's own
//!    check order is documented on
//!    [`BindingTypeMaxCountValidator::validate`];
//!    [`PipelineLayoutValidationContext::strict_webgpu_compliance`] is the
//!    port's stand-in for upstream
//!    `InstanceFlags::STRICT_WEBGPU_COMPLIANCE` and only skips the final
//!    combined `max_buffers_and_acceleration_structures_per_shader_stage`
//!    check.
//! 7. On success the result records the merged validator, the vertex-stage
//!    buffers-and-acceleration-structures count and the non-empty layouts;
//!    see [`PipelineLayoutInfo`].
//!
//! All immediate-size checks happen before any layout is inspected, and the
//! binding-count validation happens only after *all* layouts have been
//! merged. A layout whose own counts would fail is therefore not reported
//! until the full merge has been accumulated, and errors carry the merged
//! totals.
//!
//! # Merging and count semantics
//!
//! The pipeline-wide validator is built only by
//! [`BindingTypeMaxCountValidator::merge`], never by re-adding entries.
//! Each [`BindGroupLayoutSummary`] carries the layout's stored
//! `binding_count_validator` (upstream `BindGroupLayoutState::
//! binding_count_validator`); [`BindGroupLayoutSummary::from_entries`]
//! computes it with upstream's `add_binding` for every entry, and
//! [`BindGroupLayoutSummary::from_validator`] accepts an already-computed
//! summary. The merge and validate arithmetic is the existing
//! [`crate::bind_group`] implementation, so counts, zones, limits and their
//! check priority are identical to upstream's:
//!
//! 1. `max_dynamic_uniform_buffers_per_pipeline_layout` (pipeline total);
//! 2. `max_dynamic_storage_buffers_per_pipeline_layout` (pipeline total);
//! 3. `max_sampled_textures_per_shader_stage`;
//! 4. `max_samplers_per_shader_stage`;
//! 5. `max_storage_buffers_per_shader_stage`;
//! 6. `max_storage_textures_per_shader_stage`;
//! 7. `max_uniform_buffers_per_shader_stage`;
//! 8. `max_binding_array_elements_per_shader_stage`;
//! 9. `max_binding_array_sampler_elements_per_shader_stage`;
//! 10. `max_binding_array_acceleration_structure_elements_per_shader_stage`;
//! 11. `max_acceleration_structures_per_shader_stage`;
//! 12. `max_buffers_and_acceleration_structures_per_shader_stage` — skipped
//!     when `strict_webgpu_compliance` is `true`.
//!
//! Limits are inclusive (`count == limit` passes). Per-stage checks use the
//! maximum count over the tracked stages and report every stage tied for
//! that maximum in [`crate::bind_group::BindingZone::Stage`].
//!
//! Some upstream quirks of the merged validator are preserved literally
//! because this module reuses [`BindingTypeMaxCountValidator::merge`]:
//!
//! * `PerStageBindingTypeCounter::merge` sums only the vertex, fragment and
//!   compute buckets. The four ray-tracing buckets (ray generation, miss,
//!   any hit, closest hit) are **not** merged, so a layout's ray-tracing
//!   counts are dropped when its validator is merged into the pipeline
//!   validator. Per-layout validation (`create_bind_group_layout_impl`) is
//!   where those counts are enforced; the pipeline layout does not re-check
//!   them. This mirrors upstream's `merge` literally.
//! * `has_bindless_array` is not propagated by `merge`. Pipeline-layout
//!   validation never reads it (it never calls
//!   [`BindingTypeMaxCountValidator::validate_binding_arrays`]).
//! * Binding-array entries (`count.is_some()`) feed only the binding-array
//!   counters, not their element type's ordinary per-stage counter, not the
//!   dynamic-buffer totals and not the uniform-buffer counter. A
//!   non-array `ExternalTexture` conservatively adds 4 sampled textures, 1
//!   sampler and 1 uniform buffer per binding.
//!
//! Upstream `create_pipeline_layout_impl` does **not** call
//! `validate_binding_arrays`: the "no binding array together with a dynamic
//! offset array or uniform buffer" rules belong to bind-group-layout
//! creation and are not repeated here. Layouts are assumed to have passed
//! [`crate::bind_group::validate_bind_group_layout`] (or its
//! `_with_options` variant) already; this module only merges their count
//! summaries.
//!
//! # Inputs: bind-group layout summaries
//!
//! The port has no device-owned `BindGroupLayout` resource. A
//! [`BindGroupLayoutSummary`] carries the two pieces of upstream layout state
//! that `create_pipeline_layout_impl` reads:
//!
//! * `entries`, inspected only for emptiness (upstream keeps a layout only
//!   when it is `Some` and its `entries` map is non-empty); and
//! * `binding_count_validator`, merged into the pipeline validator.
//!
//! Entries are **not** validated or re-counted by this module. Binding-index
//! limits, visibility/feature/downlevel checks, storage-texture format
//! checks, duplicate bindings, per-layout count limits and binding-array
//! conflicts are all enforced when the layout is created, via
//! [`crate::bind_group::validate_bind_group_layout`]. Construct summaries
//! from already-validated layouts with
//! [`BindGroupLayoutSummary::from_entries`], or wrap a stored validator with
//! [`BindGroupLayoutSummary::from_validator`].
//!
//! # Omissions and deviations
//!
//! * **Device and resource state.** Upstream starts with
//!   `self.check_is_valid()?`, calls `bgl.same_device(self)?` and
//!   `bgl.state()?`, and reports `Device` / `InvalidResource` errors. The
//!   port has no device, no resource ownership and no invalid-resource state,
//!   so those checks and error variants are omitted. The caller supplies
//!   summaries of layouts it already validated.
//! * **Exclusive pipelines.** Upstream rejects a layout whose
//!   `exclusive_pipeline` marker is not `ExclusivePipeline::None` with
//!   `BglHasExclusivePipeline { index, pipeline }` (unless the private
//!   `ignore_exclusive_pipeline_check` flag is set by the derived-layout
//!   path). Exclusive-pipeline ownership and that internal flag have no
//!   counterpart in this port; the check and its error variant are omitted.
//!   All remaining checks keep their upstream relative order.
//! * **HAL and device creation.** The HAL pipeline layout creation, its
//!   `FIRST_VERTEX_INSTANCE` / `NUM_WORK_GROUPS` /
//!   `INDIRECT_BUILTIN_UPDATE` flags, raw layout collection, tracing, error
//!   logging and the `Device` error variant are omitted. Only pure
//!   validation is ported.
//! * **Late-sized buffer groups.** Upstream computes
//!   `late_sized_buffer_groups` during render/compute pipeline creation
//!   (`make_late_sized_buffer_groups`), not during pipeline-layout creation.
//!   That pipeline-creation check and the layouts' `late_sized_bindings`
//!   list are outside this module.
//! * **Derived pipeline layouts.** `create_derived_pipeline_layout`
//!   (implicit/default pipeline layouts, `ImplicitLayoutError`) is a separate
//!   upstream entry point and is not ported here.
//! * **HAL layout cap.** Upstream collects the filtered layouts into
//!   `ArrayVec<_, { hal::MAX_BIND_GROUPS }>` (`MAX_BIND_GROUPS = 8`) after
//!   checking `limits.max_bind_groups`; the HAL independently asserts
//!   `limits.max_bind_groups <= MAX_BIND_GROUPS` (wgpu-hal `lib.rs` line
//!   3190). The port has no HAL and uses a `Vec`, so it enforces the
//!   configured `max_bind_groups` limit only and imposes no separate
//!   8-layout cap.
//! * **Immediate feature toggle.** [`crate::flags::Features`] has no spare
//!   bit, so upstream `Features::IMMEDIATES` is represented by
//!   [`PipelineLayoutValidationContext::immediates`]. The missing-feature
//!   error payload is [`PipelineLayoutFeature::Immediates`] rather than a
//!   `Features` bitset.
//! * **Strict compliance toggle.** Upstream passes its whole `InstanceFlags`
//!   and the validator reads only `STRICT_WEBGPU_COMPLIANCE`;
//!   [`PipelineLayoutValidationContext::strict_webgpu_compliance`] carries
//!   that one bit.
//! * **Labels.** `PipelineLayoutDescriptor::label` is an owned
//!   `Option<String>` (upstream `Label<'a> = Option<&'a str>`);
//!   [`PipelineLayoutInfo::label`] is the `String` upstream stores
//!   (`None` becomes `""`).
//! * **Error formatting.** Like the rest of this crate, the port's error
//!   enum does not implement `Display`; the variant names and payload fields
//!   mirror upstream's `CreatePipelineLayoutError`. `Device`,
//!   `InvalidResource` and `BglHasExclusivePipeline` are the omitted
//!   variants.

use crate::bind_group::{
    BindGroupLayoutEntry, BindingTypeMaxCountError, BindingTypeMaxCountValidator,
};
use crate::limits::Limits;
use crate::units::is_multiple_of;

/// Alignment required for a pipeline layout's `immediate_size`.
///
/// Mirrors `wgpu_types::IMMEDIATE_DATA_ALIGNMENT` at the pinned commit (and
/// crates.io `wgpu-types` 31.0.1): `4` bytes.
pub const IMMEDIATE_DATA_ALIGNMENT: u32 = 4;

// ---------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------

/// A feature that pipeline-layout validation can require but for which
/// [`crate::flags::Features`] has no bit.
///
/// All 32 bits of [`crate::flags::Features`] are allocated to other upstream
/// features, so upstream `wgpu_types::Features::IMMEDIATES` is supplied
/// through [`PipelineLayoutValidationContext::immediates`]. The payload of
/// [`CreatePipelineLayoutError::MissingFeatures`] names the missing gate and
/// plays the role of upstream's `MissingFeatures` wrapper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineLayoutFeature {
    /// Upstream `wgpu_types::Features::IMMEDIATES`.
    ///
    /// Required when `PipelineLayoutDescriptor::immediate_size` is non-zero.
    Immediates,
}

/// Device inputs for [`validate_pipeline_layout`].
///
/// Upstream `create_pipeline_layout_impl` reads the device limits, the
/// enabled features (on this path only `Features::IMMEDIATES`) and the
/// instance flags (only `STRICT_WEBGPU_COMPLIANCE`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineLayoutValidationContext {
    /// Device limits. Read: `max_bind_groups`, `max_immediate_size`, and every
    /// count limit consulted by
    /// [`BindingTypeMaxCountValidator::validate`].
    pub limits: Limits,
    /// Port-local stand-in for upstream `Features::IMMEDIATES`: must be
    /// `true` for a non-zero `immediate_size`. `false` models a device
    /// without the feature (and the WebGPU default limits, whose
    /// `max_immediate_size` is zero).
    pub immediates: bool,
    /// Port-local stand-in for upstream
    /// `InstanceFlags::STRICT_WEBGPU_COMPLIANCE`. When `true`, the combined
    /// `max_buffers_and_acceleration_structures_per_shader_stage` check is
    /// skipped; every other count check still runs.
    pub strict_webgpu_compliance: bool,
}

impl PipelineLayoutValidationContext {
    /// Context with the given limits, no immediate-data feature and strict
    /// WebGPU compliance off (upstream `InstanceFlags::default()`).
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            immediates: false,
            strict_webgpu_compliance: false,
        }
    }

    /// Set whether upstream `Features::IMMEDIATES` is enabled.
    pub fn with_immediates(mut self, immediates: bool) -> Self {
        self.immediates = immediates;
        self
    }

    /// Set the strict WebGPU compliance flag.
    pub fn with_strict_webgpu_compliance(mut self, strict_webgpu_compliance: bool) -> Self {
        self.strict_webgpu_compliance = strict_webgpu_compliance;
        self
    }
}

impl Default for PipelineLayoutValidationContext {
    /// Default limits, no immediate-data feature, strict compliance off.
    fn default() -> Self {
        Self::new(Limits::defaults())
    }
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

/// Host-independent summary of a created bind-group layout.
///
/// Upstream `create_pipeline_layout_impl` reads two things from each
/// non-`None` `Arc<BindGroupLayout>`:
///
/// * `entries`, only to decide whether the layout is empty (upstream
///   `bgl.entries.is_empty()`), and
/// * its stored `binding_count_validator`, merged into the pipeline-wide
///   validator.
///
/// This struct carries those two values. The entries are never validated or
/// re-counted here: entry checks, duplicate-binding detection, per-layout
/// count validation and binding-array conflict checks all happen in
/// [`crate::bind_group::validate_bind_group_layout`] (upstream
/// `create_bind_group_layout_impl`). Pass the summary of a layout that has
/// already passed that validation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BindGroupLayoutSummary {
    /// Entries of the layout. Pipeline-layout validation only inspects
    /// `entries.is_empty()`; the entries are cloned into
    /// [`PipelineLayoutInfo::bind_group_layouts`] for the caller's use.
    pub entries: Vec<BindGroupLayoutEntry>,
    /// The layout's stored count-validator summary (upstream
    /// `BindGroupLayoutState::binding_count_validator`). Pipeline-layout
    /// validation merges this value and never recomputes it from `entries`.
    pub binding_count_validator: BindingTypeMaxCountValidator,
}

impl BindGroupLayoutSummary {
    /// Summary of an empty layout: no entries and a default validator.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Build a summary from entries, computing the validator exactly as
    /// upstream `create_bind_group_layout_impl` does: call
    /// [`BindingTypeMaxCountValidator::add_binding`] for each entry.
    ///
    /// Entries are added in slice order. `add_binding` only accumulates
    /// counts (with saturating arithmetic), so the resulting validator does
    /// not depend on entry order; upstream builds it in ascending
    /// binding-index order from its entry map and gets the same totals.
    ///
    /// This does not validate the entries. Use
    /// [`crate::bind_group::validate_bind_group_layout`] for that first.
    pub fn from_entries(entries: Vec<BindGroupLayoutEntry>) -> Self {
        let mut validator = BindingTypeMaxCountValidator::default();
        let mut index: usize = 0;
        while index < entries.len() {
            validator.add_binding(&entries[index]);
            index += 1;
        }
        Self {
            entries,
            binding_count_validator: validator,
        }
    }

    /// Build a summary from entries and an already-computed validator
    /// summary (upstream `BindGroupLayoutState::binding_count_validator`).
    ///
    /// The supplied validator is used as-is; `entries` is inspected only for
    /// emptiness. This lets a caller that stored the validator from layout
    /// creation avoid recomputing it, and lets tests exercise the merge with
    /// hand-built summaries.
    pub fn from_validator(
        entries: Vec<BindGroupLayoutEntry>,
        binding_count_validator: BindingTypeMaxCountValidator,
    ) -> Self {
        Self {
            entries,
            binding_count_validator,
        }
    }

    /// `true` when the layout has no entries (upstream
    /// `bgl.entries.is_empty()`).
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Port of upstream `wgpu_core::binding_model::PipelineLayoutDescriptor`.
///
/// Upstream is generic over the layout handle (`Arc<BindGroupLayout>`); the
/// port takes owned [`BindGroupLayoutSummary`] values. A `None` slot means
/// "no layout at this group index" and still counts toward
/// `limits.max_bind_groups`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PipelineLayoutDescriptor {
    /// Debug label of the pipeline layout (upstream `Label<'a>`).
    pub label: Option<String>,
    /// Bind groups used by the pipeline, in set-index order. The first entry
    /// provides the bindings for set 0, the second for set 1, and so on.
    pub bind_group_layouts: Vec<Option<BindGroupLayoutSummary>>,
    /// Bytes of immediate data allocated for the pipeline's shaders. Must be
    /// zero or a multiple of [`IMMEDIATE_DATA_ALIGNMENT`], within
    /// `limits.max_immediate_size`, and requires upstream
    /// `Features::IMMEDIATES` when non-zero.
    pub immediate_size: u32,
}

impl PipelineLayoutDescriptor {
    /// Descriptor with the given layouts and immediate size and no label.
    pub fn new(
        bind_group_layouts: Vec<Option<BindGroupLayoutSummary>>,
        immediate_size: u32,
    ) -> Self {
        Self {
            label: None,
            bind_group_layouts,
            immediate_size,
        }
    }
}

// ---------------------------------------------------------------------------
// Result
// ---------------------------------------------------------------------------

/// The validation-relevant state of a successfully created pipeline layout.
///
/// Mirrors the fields of upstream `wgpu_core::binding_model::PipelineLayout`
/// that this port can represent (label, filtered layouts, immediate size,
/// vertex-stage buffer/acceleration-structure count) and additionally
/// exposes the merged count validator that upstream uses transiently and
/// then drops.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineLayoutInfo {
    /// `desc.label.unwrap_or_default()`, matching upstream's
    /// `label.to_string()` (`None` becomes the empty string).
    pub label: String,
    /// The filtered layouts upstream stores in `PipelineLayout::
    /// bind_group_layouts`: one slot per descriptor slot, in the same order,
    /// with `Some(layout)` only where the descriptor had a `Some` layout with
    /// a non-empty `entries` list. Both `None` descriptor slots and empty
    /// `Some` layouts become `None` in place.
    pub bind_group_layouts: Vec<Option<BindGroupLayoutSummary>>,
    /// Indices into the descriptor's `bind_group_layouts` of the layouts that
    /// remained `Some` in [`Self::bind_group_layouts`], in ascending order.
    /// These are the non-empty layouts; an empty or `None` slot is absent.
    pub non_empty_layout_indices: Vec<usize>,
    /// The descriptor's `immediate_size`, copied through.
    pub immediate_size: u32,
    /// The merged count validator that step 6 validated. Upstream discards
    /// it after computing the vertex-stage count; it is returned here so
    /// callers can inspect or reuse the totals.
    pub binding_count_validator: BindingTypeMaxCountValidator,
    /// Upstream `PipelineLayout::buffers_and_acceleration_structures_in_vertex_stage`,
    /// computed as `binding_count_validator.
    /// buffers_and_acceleration_structures_in_vertex_stage()`: vertex-stage
    /// uniform buffers + storage buffers + acceleration structures.
    pub buffers_and_acceleration_structures_in_vertex_stage: u32,
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// An error from [`validate_pipeline_layout`].
///
/// Mirrors the validation-relevant subset of upstream
/// `wgpu_core::binding_model::CreatePipelineLayoutError`, keeping the
/// upstream variant names, payload fields and declaration order. Upstream's
/// `Device`, `InvalidResource` and `BglHasExclusivePipeline` variants are
/// omitted because the port has no device, resource state or exclusive
/// pipeline (see the module documentation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CreatePipelineLayoutError {
    /// `immediate_size` is not a multiple of [`IMMEDIATE_DATA_ALIGNMENT`].
    ///
    /// Upstream message: "Immediate data has range bound {size} which is not
    /// aligned to IMMEDIATE_DATA_ALIGNMENT (4)". Checked after the range
    /// check.
    MisalignedImmediateSize {
        /// The offending `immediate_size`.
        size: u32,
    },
    /// A required feature is missing. On this path the only such feature is
    /// upstream `Features::IMMEDIATES`, required by a non-zero
    /// `immediate_size`.
    MissingFeatures(PipelineLayoutFeature),
    /// `immediate_size` exceeds `limits.max_immediate_size`.
    ///
    /// Upstream message: "Immediate data has size {size} which exceeds device
    /// immediate data size limit 0..{max}".
    ImmediateRangeTooLarge {
        /// The requested `immediate_size`.
        size: u32,
        /// `limits.max_immediate_size`.
        max: u32,
    },
    /// The merged binding counts exceed a limit.
    ///
    /// Wraps the validator's [`BindingTypeMaxCountError`], which names the
    /// count kind, zone, limit and merged count.
    TooManyBindings(BindingTypeMaxCountError),
    /// The number of bind group layout slots exceeds `limits.max_bind_groups`.
    ///
    /// Upstream message: "Bind group layout count {actual} exceeds device
    /// bind group limit {max}".
    TooManyGroups {
        /// `desc.bind_group_layouts.len()`, including `None` slots.
        actual: usize,
        /// `limits.max_bind_groups as usize`.
        max: usize,
    },
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

/// Validate a pipeline layout descriptor.
///
/// Runs the host-independent checks of upstream
/// `Device::create_pipeline_layout_impl` in upstream order (see the module
/// documentation for the numbered list): bind-group count, immediate-data
/// feature / range / alignment, merge of every `Some` layout's count
/// validator, then count validation with the strict-compliance flag. On
/// success returns a [`PipelineLayoutInfo`] with the merged validator, the
/// non-empty layouts and the vertex-stage buffers-and-acceleration-structures
/// count.
///
/// Layout entries are not validated here; each supplied
/// [`BindGroupLayoutSummary`] must describe a layout that already passed
/// [`crate::bind_group::validate_bind_group_layout`].
///
/// # Examples
///
/// ```ignore
/// let ctx = PipelineLayoutValidationContext::new(Limits::defaults());
/// let info = validate_pipeline_layout(&desc, &ctx)?;
/// ```
pub fn validate_pipeline_layout(
    desc: &PipelineLayoutDescriptor,
    ctx: &PipelineLayoutValidationContext,
) -> Result<PipelineLayoutInfo, CreatePipelineLayoutError> {
    // 1. Bind group layout count, including `None` slots.
    let bind_group_layouts_count = desc.bind_group_layouts.len();
    let device_max_bind_groups = ctx.limits.max_bind_groups as usize;
    if bind_group_layouts_count > device_max_bind_groups {
        return Err(CreatePipelineLayoutError::TooManyGroups {
            actual: bind_group_layouts_count,
            max: device_max_bind_groups,
        });
    }

    // 2. Non-zero immediate size requires `Features::IMMEDIATES`.
    if desc.immediate_size != 0 && !ctx.immediates {
        return Err(CreatePipelineLayoutError::MissingFeatures(
            PipelineLayoutFeature::Immediates,
        ));
    }

    // 3. Immediate size range, before the alignment check.
    if ctx.limits.max_immediate_size < desc.immediate_size {
        return Err(CreatePipelineLayoutError::ImmediateRangeTooLarge {
            size: desc.immediate_size,
            max: ctx.limits.max_immediate_size,
        });
    }

    // 4. Immediate size alignment.
    if !is_multiple_of(
        u64::from(desc.immediate_size),
        u64::from(IMMEDIATE_DATA_ALIGNMENT),
    ) {
        return Err(CreatePipelineLayoutError::MisalignedImmediateSize {
            size: desc.immediate_size,
        });
    }

    // 5. Merge every `Some` layout's stored validator, in descriptor order.
    let mut count_validator = BindingTypeMaxCountValidator::default();
    let mut merge_index: usize = 0;
    while merge_index < desc.bind_group_layouts.len() {
        match &desc.bind_group_layouts[merge_index] {
            Some(layout) => {
                count_validator.merge(&layout.binding_count_validator);
            }
            None => {}
        }
        merge_index += 1;
    }

    // 6. Validate the merged totals against the limits.
    match count_validator.validate(&ctx.limits, ctx.strict_webgpu_compliance) {
        Ok(()) => {}
        Err(error) => {
            return Err(CreatePipelineLayoutError::TooManyBindings(error));
        }
    }

    let buffers_and_acceleration_structures_in_vertex_stage =
        count_validator.buffers_and_acceleration_structures_in_vertex_stage();

    // 7. Build the filtered layout list upstream stores in `PipelineLayout`.
    let mut bind_group_layouts: Vec<Option<BindGroupLayoutSummary>> = Vec::new();
    let mut non_empty_layout_indices: Vec<usize> = Vec::new();
    let mut filter_index: usize = 0;
    while filter_index < desc.bind_group_layouts.len() {
        match &desc.bind_group_layouts[filter_index] {
            Some(layout) => {
                if layout.entries.is_empty() {
                    bind_group_layouts.push(None);
                } else {
                    bind_group_layouts.push(Some(layout.clone()));
                    non_empty_layout_indices.push(filter_index);
                }
            }
            None => {
                bind_group_layouts.push(None);
            }
        }
        filter_index += 1;
    }

    let label = match &desc.label {
        Some(label) => label.clone(),
        None => String::new(),
    };

    Ok(PipelineLayoutInfo {
        label,
        bind_group_layouts,
        non_empty_layout_indices,
        immediate_size: desc.immediate_size,
        binding_count_validator: count_validator,
        buffers_and_acceleration_structures_in_vertex_stage,
    })
}
