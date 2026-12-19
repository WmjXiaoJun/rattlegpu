//! Bind-group layout, binding-count and dynamic-offset validation.
//!
//! This module ports the host-independent validation performed while creating
//! a bind group layout and while binding a bind group with dynamic offsets:
//!
//! * entry, layout, count and binding-array validation from wgpu-core's
//!   `Device::create_bind_group_layout_impl` (`wgpu-core/src/device/resource.rs`)
//!   together with `bgl::EntryMap::from_entries`'s duplicate-binding check;
//!   the count validators are `PerStageBindingTypeCounter` and
//!   `BindingTypeMaxCountValidator` from `wgpu-core/src/binding_model.rs`;
//! * dynamic-offset validation from `BindGroup::validate_dynamic_bindings`
//!   (`wgpu-core/src/binding_model.rs`);
//! * the public data model from `wgpu-types/src/binding.rs` and
//!   `wgpu-types/src/texture.rs`.
//!
//! Upstream is pinned at commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`.
//!
//! # Per-entry check order
//!
//! [`validate_bind_group_layout_entry`] follows the body of the upstream loop
//! exactly. For one entry:
//!
//! 1. `binding >= limits.max_bindings_per_bind_group` ->
//!    [`CreateBindGroupLayoutError::InvalidBindingIndex`];
//! 2. the `ty` match:
//!    * buffer, sampler and texture entries select their required array
//!      feature and whether they are writable storage;
//!    * a multisampled `Float { filterable: true }` texture ->
//!      [`BindGroupLayoutEntryError::SampleTypeFloatFilterableBindingMultisampled`];
//!    * a multisampled non-`D2` texture ->
//!      [`BindGroupLayoutEntryError::Non2DMultisampled`];
//!    * a `Cube` or `CubeArray` storage texture ->
//!      [`BindGroupLayoutEntryError::StorageTextureCube`];
//!    * `Atomic` storage texture without [`Features::TEXTURE_ATOMIC`] ->
//!      [`BindGroupLayoutEntryError::StorageTextureAtomic`];
//!    * a storage texture whose format flags lack the flag for its access mode
//!      -> [`CreateBindGroupLayoutError::UnsupportedStorageTextureAccess`];
//!    * an `AccelerationStructure` immediately requires either
//!      [`Features::EXPERIMENTAL_RAY_QUERY`] or
//!      [`Features::EXPERIMENTAL_RAY_TRACING_PIPELINES`] (upstream
//!      `require_acceleration_structures`), then, if `vertex_return`,
//!      [`Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN`]; its array feature is
//!      [`Features::ACCELERATION_STRUCTURE_BINDING_ARRAY`];
//!    * an `ExternalTexture` immediately requires
//!      [`Features::EXTERNAL_TEXTURE`]; it has no array feature;
//! 3. `count.is_some()` adds the array feature for the binding type; an
//!    unsupported array type (`ExternalTexture`) ->
//!    [`BindGroupLayoutEntryError::ArrayUnsupported`];
//! 4. `visibility` with bits outside the known shader stages ->
//!    [`CreateBindGroupLayoutError::InvalidVisibility`];
//! 5. `TASK`/`MESH` visibility requires
//!    [`Features::EXPERIMENTAL_MESH_SHADER`]; ray-tracing stage visibility
//!    requires [`Features::EXPERIMENTAL_RAY_TRACING_PIPELINES`];
//! 6. `VERTEX` visibility of writable storage requires
//!    [`Features::VERTEX_WRITABLE_STORAGE`], and `VERTEX` visibility of a
//!    storage buffer requires [`DownlevelFlags::VERTEX_STORAGE`];
//! 7. `FRAGMENT` visibility of writable storage requires
//!    [`DownlevelFlags::FRAGMENT_WRITABLE_STORAGE`];
//! 8. all accumulated required features are checked (first), then all
//!    accumulated required downlevel flags.
//!
//! Step 8 is one combined check per category, exactly as upstream's
//! `require_features(required_features)` / `require_downlevel_flags(...)`
//! calls: when several features are missing, the error carries all of the
//! missing feature bits in one [`BindGroupLayoutEntryError::MissingFeatures`].
//! The early acceleration-structure and external-texture feature checks sit
//! inside step 2 and therefore precede count, visibility and accumulated
//! feature errors.
//!
//! # Whole-layout order
//!
//! [`validate_bind_group_layout_with_options`] (and the default-options
//! [`validate_bind_group_layout`]) run upstream's layout-creation steps in
//! this order:
//!
//! 1. duplicate binding indices are detected in slice order (upstream
//!    `EntryMap::from_entries`, producing
//!    [`CreateBindGroupLayoutError::ConflictBinding`] for the first repeated
//!    index);
//! 2. every entry is validated in **ascending binding-index order** with
//!    [`validate_bind_group_layout_entry`], matching `entry_map.values()`
//!    after upstream's key sort;
//! 3. the same sorted entries are added to a
//!    [`BindingTypeMaxCountValidator`], whose `validate` is called with
//!    `ctx.limits` and the strict-compliance option (an error becomes
//!    [`CreateBindGroupLayoutError::TooManyBindings`]);
//! 4. the validator's
//!    [`validate_binding_arrays`](BindingTypeMaxCountValidator::validate_binding_arrays)
//!    rejects mixing a binding array with dynamic offsets or a uniform buffer.
//!
//! Thus a duplicate binding wins over any per-entry error, which wins over a
//! count error, which wins over a binding-array conflict. Among per-entry
//! errors the lowest binding index wins regardless of slice order; count
//! errors follow the order documented on
//! [`BindingTypeMaxCountValidator::validate`].
//!
//! # Count-validation and binding-array semantics
//!
//! * A binding with `count.is_some()` is an **array**. Upstream's
//!   `add_binding` puts it only in `binding_array_elements` (plus
//!   `binding_array_sampler_elements` for samplers and
//!   `binding_array_acceleration_structure_elements` for acceleration
//!   structures) and sets the bindless flag. It does **not** increment its
//!   element type's ordinary counter, the dynamic-buffer totals, or the
//!   uniform-buffer counter. In particular a dynamically offset uniform array
//!   alone does not feed `validate_binding_arrays`'s dynamic-offset conflict,
//!   and an acceleration-structure array does not count against
//!   `max_acceleration_structures_per_shader_stage`.
//! * A non-array `ExternalTexture` conservatively counts as 4 sampled
//!   textures, 1 sampler and 1 uniform buffer per binding (for count 1);
//!   because it feeds the uniform-buffer counter, an `ExternalTexture` plus
//!   any binding array triggers
//!   [`CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer`].
//!   An `ExternalTexture` with `count.is_some()` is rejected earlier by
//!   `ArrayUnsupported` during layout validation; if fed directly to the
//!   validator it follows the array branch like upstream (only
//!   `binding_array_elements`).
//! * `PerStageBindingTypeCounter` tracks upstream's seven fields (vertex,
//!   fragment, compute and the four ray-tracing stages). Upstream has no
//!   task/mesh fields, so `TASK`/`MESH` visibility contributes to no per-stage
//!   bucket; the two dynamic-buffer totals are visibility-independent and do
//!   include every non-array dynamic-buffer entry. `max` reports every tracked
//!   stage tied for the
//!   maximum (all seven when everything is zero), and `merge` sums only the
//!   vertex/fragment/compute fields, exactly like upstream.
//! * `BindingTypeMaxCountValidator::merge` copies upstream literally and does
//!   not propagate `has_bindless_array`; upstream only merges into the
//!   pipeline-layout validator, which calls `validate`, never
//!   `validate_binding_arrays`.
//! * `strict_webgpu_compliance` mirrors the one `InstanceFlags` bit upstream's
//!   count validation reads: when `true`, only check 12
//!   (`max_buffers_and_acceleration_structures_per_shader_stage`) is skipped;
//!   every other check still runs.
//! * The limits are inclusive: a count equal to the limit passes
//!   (`limit < count` is the failure condition).
//!
//! # Dynamic-offset check order
//!
//! [`validate_dynamic_bindings`] mirrors
//! `BindGroup::validate_dynamic_bindings`:
//!
//! 1. `data.len() != offsets.len()` ->
//!    [`BindError::MismatchedDynamicOffsetCount`] (before any offset is read);
//! 2. for each `(data, offset)` pair in the supplied order:
//!    * alignment from
//!      [`crate::binding::buffer_binding_type_alignment`] ->
//!      [`BindError::UnalignedDynamicBinding`];
//!    * `offset > maximum_dynamic_offset` ->
//!      [`BindError::DynamicBindingOutOfBounds`].
//!
//! An offset exactly equal to `maximum_dynamic_offset` is accepted. Alignment
//! is checked before the bound. The caller supplies `data` in increasing
//! binding-index order, as upstream's `BindGroup::dynamic_binding_info` is
//! sorted by binding index; this function does not sort it.
//!
//! # Data model, quirks and deviations
//!
//! * [`ShaderStages`] is a single `u32` wrapper rather than upstream's
//!   two-word `[u32; 2]` array. The WebGPU stage bits keep their upstream
//!   values (`VERTEX = 1 << 0`, `FRAGMENT = 1 << 1`, `COMPUTE = 1 << 2`); the
//!   native `TASK`/`MESH`/ray stage bits use port-local contiguous positions
//!   `1 << 3` through `1 << 8` (the encoding older wgpu releases used before
//!   the split into a WebGPU word and a WGPU word). Use the named constants,
//!   not integer literals. `contains_unknown_bits` tests against the port's
//!   known set.
//! * [`BindingType`] now includes all upstream variants. The three new
//!   feature bits added to `src/flags.rs` for this batch are
//!   [`Features::EXTERNAL_TEXTURE`] (bit 29),
//!   [`Features::ACCELERATION_STRUCTURE_BINDING_ARRAY`] (bit 30) and
//!   [`Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN`] (bit 31); the other
//!   features and downlevel flags keep their previous values.
//! * When neither `EXPERIMENTAL_RAY_QUERY` nor
//!   `EXPERIMENTAL_RAY_TRACING_PIPELINES` is enabled, an acceleration
//!   structure's error carries both missing bits
//!   ([`Features::ACCELERATION_STRUCTURES_ANY`]). Upstream's
//!   `require_acceleration_structures` tries RAY_QUERY and then RAY_TRACING,
//!   so its payload would hold only RAY_TRACING_PIPELINES; this port follows
//!   the crate's established `buffer.rs` precedent of reporting the full
//!   missing disjunction. Error kind and ordering are unchanged.
//! * The context has no strict-compliance field (adding one would break
//!   existing struct-literal callers outside this module). The flag is carried
//!   by [`BindGroupLayoutValidationOptions`] through
//!   [`validate_bind_group_layout_with_options`], or passed directly to
//!   [`BindingTypeMaxCountValidator::validate`]. The default options (strict
//!   off) match `InstanceFlags::default()`, where
//!   `STRICT_WEBGPU_COMPLIANCE` is opt-in.
//! * The format lookup `Device::describe_format_features(format)` is not
//!   performed here. The caller supplies the already-resolved
//!   [`TextureFormatFeatures`] in
//!   [`BindGroupLayoutValidationContext::format_features`]; the context
//!   carries one such value for the storage texture format under validation.
//!   Consequently the `MissingFeatures` error that upstream can raise from a
//!   format's own `required_features` (for example `R64Uint` needing
//!   `TEXTURE_INT64_ATOMIC`) is the caller's responsibility, and the
//!   format-feature lookup's adapter/downlevel logic is out of scope. A layout
//!   with storage textures of several different formats cannot be described by
//!   one `format_features`; validate such layouts entry by entry with the
//!   matching context, and use [`validate_bind_group_layout`] when the single
//!   supplied format features describe every storage texture in it.
//! * As elsewhere in the port, upstream's `MissingFeatures` and
//!   `MissingDownlevelFlags` wrappers hold the *whole* requested set; this
//!   port's variants carry only the bits missing from the context (the crate's
//!   established convention). For a single requirement the two are identical.
//! * `count` is `Option<u32>` (upstream is `Option<NonZeroU32>`), so `Some(0)`
//!   is representable. Like `Some(n)` for any `n`, it counts as "present" for
//!   the array-feature requirement and the validator treats it as an array
//!   (adds zero elements, sets the bindless flag); the port adds no zero-count
//!   rejection because upstream's type system already excludes it.
//! * Dynamic-buffer totals and `ExternalTexture`'s `count * 4` sampled-texture
//!   contribution use saturating arithmetic so arbitrary `Some(u32::MAX)`
//!   counts cannot overflow. Upstream uses plain `u32` arithmetic there
//!   (per-stage counters are already `Saturating<u32>`); behaviour differs
//!   only on overflow.
//! * Upstream does not check `max_storage_buffers_in_vertex_stage`,
//!   `max_storage_buffers_in_fragment_stage` or the storage-texture stage
//!   variants separately in this validator; the port keeps that behaviour.
//! * Upstream's `BindingTypeMaxCountErrorKind::to_config_str` is private;
//!   [`BindingTypeMaxCountErrorKind::limit_name`] exposes the same string
//!   mapping. [`BindingZone`], [`BindingTypeMaxCountError`],
//!   [`PerStageBindingTypeCounter`] and [`BindingTypeMaxCountValidator`] are
//!   public here (upstream keeps the validators `pub(crate)`) so tests and
//!   callers can drive them directly.
//! * Upstream places `UnsupportedStorageTextureAccess` on
//!   `CreateBindGroupLayoutError` (not inside `Entry`), and this port keeps
//!   that placement even though the error is produced inside the entry's
//!   `ty` match.
//! * [`BindError`] contains only the three dynamic-offset variants requested by
//!   the validation slice. Upstream also has `DynamicOffsetCountNotZero` for a
//!   null bind group, which is not represented here, and upstream's
//!   `bind_group: ResourceErrorIdent` field is replaced by the plain `group`
//!   index. `binding_range` is flattened into `binding_range_start` and
//!   `binding_range_end`.
//! * `min_binding_size` is `Option<u64>` (upstream `Option<BufferSize>`), and
//!   no `min_binding_size` validation happens during layout creation upstream;
//!   this module matches that. `Some(0)` is representable here and is passed
//!   through unvalidated.
//! * [`BindingType`] and [`BindGroupLayoutEntry`] do not derive `Hash`
//!   (upstream does): the re-used [`BufferBindingType`] and
//!   [`TextureViewDimension`] types in this crate derive only `PartialEq`/`Eq`.
//!   Equality comparisons are unaffected.
//! * Device/resource validity, labels, HAL descriptor creation, late-sized
//!   binding comparison and bind-group entry validation are not part of this
//!   module. `Device` remains the only omitted `CreateBindGroupLayoutError`
//!   variant.

use crate::binding::{buffer_binding_type_alignment, BufferBindingType};
use crate::extent::TextureViewDimension;
use crate::flags::{DownlevelFlags, Features, TextureFormatFeatureFlags};
use crate::format::{TextureFormat, TextureFormatFeatures};
use crate::limits::Limits;
use crate::units::is_multiple_of;

/// Shader stages a binding is visible from.
///
/// Mirrors `wgpu_types::ShaderStages` for the validation subset of this port.
/// The WebGPU bits match upstream exactly; the native stage bits are a
/// port-local single-word encoding (see the module documentation).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShaderStages(pub u32);

impl ShaderStages {
    /// Binding is not visible from any shader stage.
    pub const NONE: Self = Self(0);

    /// Binding is visible from the vertex shader of a render pipeline.
    pub const VERTEX: Self = Self(1 << 0);

    /// Binding is visible from the fragment shader of a render pipeline.
    pub const FRAGMENT: Self = Self(1 << 1);

    /// Binding is visible from the compute shader of a compute pipeline.
    pub const COMPUTE: Self = Self(1 << 2);

    /// Binding is visible from the vertex and fragment shaders.
    pub const VERTEX_FRAGMENT: Self = Self(Self::VERTEX.0 | Self::FRAGMENT.0);

    /// Binding is visible from the task shader of a mesh pipeline.
    ///
    /// Port-local bit position (upstream keeps this bit in the second word).
    pub const TASK: Self = Self(1 << 3);

    /// Binding is visible from the mesh shader of a mesh pipeline.
    ///
    /// Port-local bit position (upstream keeps this bit in the second word).
    pub const MESH: Self = Self(1 << 4);

    /// Binding is visible from the ray generation shader.
    ///
    /// Port-local bit position (upstream keeps this bit in the second word).
    pub const RAY_GENERATION: Self = Self(1 << 5);

    /// Binding is visible from the ray any-hit shader.
    ///
    /// Port-local bit position (upstream keeps this bit in the second word).
    pub const ANY_HIT: Self = Self(1 << 6);

    /// Binding is visible from the ray closest-hit shader.
    ///
    /// Port-local bit position (upstream keeps this bit in the second word).
    pub const CLOSEST_HIT: Self = Self(1 << 7);

    /// Binding is visible from the ray miss shader.
    ///
    /// Port-local bit position (upstream keeps this bit in the second word).
    pub const MISS: Self = Self(1 << 8);

    /// Every stage bit known to this port.
    pub const KNOWN: Self = Self(
        Self::VERTEX.0
            | Self::FRAGMENT.0
            | Self::COMPUTE.0
            | Self::TASK.0
            | Self::MESH.0
            | Self::RAY_GENERATION.0
            | Self::ANY_HIT.0
            | Self::CLOSEST_HIT.0
            | Self::MISS.0,
    );

    /// No stage bits set; same as [`ShaderStages::NONE`].
    pub fn empty() -> Self {
        Self(0)
    }

    /// All known stage bits set.
    pub fn all() -> Self {
        Self::KNOWN
    }

    /// The raw bit representation.
    pub fn bits(self) -> u32 {
        self.0
    }

    /// Build a `ShaderStages` from raw bits, rejecting unknown bits.
    pub fn from_bits(bits: u32) -> Option<Self> {
        if (bits & !Self::KNOWN.0) == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    /// Build a `ShaderStages` from raw bits, dropping unknown bits.
    pub fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & Self::KNOWN.0)
    }

    /// `true` when no stage bit is set.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// `true` when every bit in `other` is set in `self`.
    pub fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// `true` when any bit in `other` is set in `self`.
    pub fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Set union: bits set in either operand.
    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Set intersection: bits set in both operands.
    pub fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Set difference: bits set in `self` but not in `other`.
    pub fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Known bits not set in `self`.
    pub fn complement(self) -> Self {
        Self(!self.0 & Self::KNOWN.0)
    }

    /// `true` when at least one bit outside [`ShaderStages::KNOWN`] is set.
    ///
    /// This is the predicate upstream's layout validation uses to reject an
    /// invalid `visibility`; the raw bits are preserved in the error.
    pub fn contains_unknown_bits(self) -> bool {
        (self.0 & !Self::KNOWN.0) != 0
    }

    /// The bits outside [`ShaderStages::KNOWN`] that are set in `self`.
    pub fn unknown_bits(self) -> Self {
        Self(self.0 & !Self::KNOWN.0)
    }
}

/// Specific type of a sampler binding.
///
/// Corresponds to WebGPU `GPUSamplerBindingType` and
/// `wgpu_types::SamplerBindingType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplerBindingType {
    /// The sampling result is produced from more than one color sample, e.g.
    /// with bilinear filtering.
    Filtering,
    /// The sampling result is produced from a single color sample.
    NonFiltering,
    /// Used as a comparison sampler.
    Comparison,
}

/// Specific type of a sample in a texture binding.
///
/// Corresponds to WebGPU `GPUTextureSampleType` and
/// `wgpu_types::TextureSampleType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureSampleType {
    /// Sampling returns floats.
    Float {
        /// If `false`, the texture cannot be sampled with a filtering sampler.
        /// Even when `true`, a non-filtering sampler is allowed.
        filterable: bool,
    },
    /// Sampling performs the depth reference comparison.
    Depth,
    /// Sampling returns signed integers.
    Sint,
    /// Sampling returns unsigned integers.
    Uint,
}

impl Default for TextureSampleType {
    fn default() -> Self {
        Self::Float { filterable: true }
    }
}

/// Allowed access to a storage texture binding.
///
/// Corresponds to WebGPU `GPUStorageTextureAccess` and
/// `wgpu_types::StorageTextureAccess`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StorageTextureAccess {
    /// The texture can only be written.
    WriteOnly,
    /// The texture can only be read. Requires
    /// `Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` upstream.
    ReadOnly,
    /// The texture can be read and written. Native-only upstream.
    ReadWrite,
    /// The texture is accessed with atomics. Requires
    /// [`Features::TEXTURE_ATOMIC`].
    Atomic,
}

/// Type of a binding in a bind-group layout entry.
///
/// Mirrors `wgpu_types::BindingType` in full.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingType {
    /// A uniform or storage buffer binding.
    Buffer {
        /// Sub-type of the buffer binding.
        ty: BufferBindingType,
        /// Whether the binding has a dynamic offset.
        has_dynamic_offset: bool,
        /// Minimum binding size declared by the layout, if any.
        min_binding_size: Option<u64>,
    },
    /// A sampler binding.
    Sampler(SamplerBindingType),
    /// A sampled texture binding.
    Texture {
        /// Sample type of the texture binding.
        sample_type: TextureSampleType,
        /// Dimension of the texture view that is sampled.
        view_dimension: TextureViewDimension,
        /// Whether the texture is multisampled (sample count greater than 1).
        multisampled: bool,
    },
    /// A storage texture binding.
    StorageTexture {
        /// Allowed access to the texture.
        access: StorageTextureAccess,
        /// Format of the texture.
        format: TextureFormat,
        /// Dimension of the texture view.
        view_dimension: TextureViewDimension,
    },
    /// A ray-tracing acceleration structure binding.
    ///
    /// Requires `EXPERIMENTAL_RAY_QUERY` or
    /// `EXPERIMENTAL_RAY_TRACING_PIPELINES` (upstream
    /// `require_acceleration_structures`). `vertex_return: true` additionally
    /// requires [`Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN`].
    AccelerationStructure {
        /// Whether the acceleration structure may be used by a ray query with
        /// the vertex-return flag.
        vertex_return: bool,
    },
    /// An external texture binding.
    ///
    /// Requires [`Features::EXTERNAL_TEXTURE`]. External textures do not
    /// support binding arrays: `count.is_some()` is
    /// [`BindGroupLayoutEntryError::ArrayUnsupported`].
    ExternalTexture,
}

impl BindingType {
    /// Returns `true` for buffer bindings with dynamic offsets enabled.
    pub fn has_dynamic_offset(&self) -> bool {
        match *self {
            BindingType::Buffer {
                has_dynamic_offset, ..
            } => has_dynamic_offset,
            _ => false,
        }
    }
}

/// A single binding inside a bind-group layout.
///
/// Corresponds to WebGPU `GPUBindGroupLayoutEntry` and
/// `wgpu_types::BindGroupLayoutEntry`. `count` is `Option<u32>` rather than
/// upstream's `Option<NonZeroU32>`; see the module documentation for the
/// `Some(0)` difference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindGroupLayoutEntry {
    /// Binding index; must be unique inside a layout and below
    /// `limits.max_bindings_per_bind_group`.
    pub binding: u32,
    /// Shader stages that can see this binding.
    pub visibility: ShaderStages,
    /// The type of the binding.
    pub ty: BindingType,
    /// `Some(count)` when the binding is an array of multiple resources.
    pub count: Option<u32>,
}

/// A required feature or downlevel capability is absent from the context.
///
/// Mirrors `wgpu_core::binding_model::BindGroupLayoutEntryError`. As usual in
/// this port, `MissingFeatures` and `MissingDownlevelFlags` carry the missing
/// bits rather than upstream's whole requested set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BindGroupLayoutEntryError {
    /// A multisampled `Texture` binding has `Float { filterable: true }`.
    SampleTypeFloatFilterableBindingMultisampled,
    /// A multisampled texture binding is not `D2`.
    Non2DMultisampled(TextureViewDimension),
    /// A storage texture has `Cube` or `CubeArray` view dimension.
    StorageTextureCube,
    /// An `Atomic` storage texture was requested without
    /// [`Features::TEXTURE_ATOMIC`].
    StorageTextureAtomic,
    /// Required device features were not enabled.
    MissingFeatures(Features),
    /// Required downlevel flags were not supported.
    MissingDownlevelFlags(DownlevelFlags),
    /// Arrays of bindings are unsupported for this binding type.
    ///
    /// Upstream returns this only for `ExternalTexture` with `count.is_some()`;
    /// every other binding type has an array feature.
    ArrayUnsupported,
}

/// Which shader-stage bucket (or whole-pipeline total) a count check failed in.
///
/// Mirrors `wgpu_core::binding_model::BindingZone` (a stage set when one or
/// more stages tie for the maximum count, or `Pipeline` for the two
/// per-pipeline-layout dynamic-buffer totals).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingZone {
    /// One or more shader stages, as reported by
    /// [`PerStageBindingTypeCounter::max`].
    Stage(ShaderStages),
    /// A whole-pipeline-layout total (dynamic uniform or storage buffers).
    Pipeline,
}

/// Which binding count a [`BindingTypeMaxCountError`] refers to.
///
/// Mirrors `wgpu_core::binding_model::BindingTypeMaxCountErrorKind` and its
/// order (which is also the order in which
/// [`BindingTypeMaxCountValidator::validate`] checks them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingTypeMaxCountErrorKind {
    /// `max_dynamic_uniform_buffers_per_pipeline_layout`.
    DynamicUniformBuffers,
    /// `max_dynamic_storage_buffers_per_pipeline_layout`.
    DynamicStorageBuffers,
    /// `max_sampled_textures_per_shader_stage`.
    SampledTextures,
    /// `max_samplers_per_shader_stage`.
    Samplers,
    /// `max_storage_buffers_per_shader_stage`.
    StorageBuffers,
    /// `max_storage_textures_per_shader_stage`.
    StorageTextures,
    /// `max_uniform_buffers_per_shader_stage`.
    UniformBuffers,
    /// `max_binding_array_elements_per_shader_stage`.
    BindingArrayElements,
    /// `max_binding_array_sampler_elements_per_shader_stage`.
    BindingArraySamplerElements,
    /// `max_binding_array_acceleration_structure_elements_per_shader_stage`.
    BindingArrayAccelerationStructureElements,
    /// `max_acceleration_structures_per_shader_stage`.
    AccelerationStructures,
    /// `max_buffers_and_acceleration_structures_per_shader_stage`.
    BuffersAndAccelerationStructures,
}

impl BindingTypeMaxCountErrorKind {
    /// The name of the `Limits` field checked for this kind.
    ///
    /// Upstream uses this string in the error's `Display` message (its private
    /// `to_config_str`); the port exposes the same mapping so callers can
    /// render equivalent diagnostics.
    pub fn limit_name(&self) -> &'static str {
        match *self {
            BindingTypeMaxCountErrorKind::DynamicUniformBuffers => {
                "max_dynamic_uniform_buffers_per_pipeline_layout"
            }
            BindingTypeMaxCountErrorKind::DynamicStorageBuffers => {
                "max_dynamic_storage_buffers_per_pipeline_layout"
            }
            BindingTypeMaxCountErrorKind::SampledTextures => {
                "max_sampled_textures_per_shader_stage"
            }
            BindingTypeMaxCountErrorKind::Samplers => "max_samplers_per_shader_stage",
            BindingTypeMaxCountErrorKind::StorageBuffers => {
                "max_storage_buffers_per_shader_stage"
            }
            BindingTypeMaxCountErrorKind::StorageTextures => {
                "max_storage_textures_per_shader_stage"
            }
            BindingTypeMaxCountErrorKind::UniformBuffers => {
                "max_uniform_buffers_per_shader_stage"
            }
            BindingTypeMaxCountErrorKind::BindingArrayElements => {
                "max_binding_array_elements_per_shader_stage"
            }
            BindingTypeMaxCountErrorKind::BindingArraySamplerElements => {
                "max_binding_array_sampler_elements_per_shader_stage"
            }
            BindingTypeMaxCountErrorKind::BindingArrayAccelerationStructureElements => {
                "max_binding_array_acceleration_structure_elements_per_shader_stage"
            }
            BindingTypeMaxCountErrorKind::AccelerationStructures => {
                "max_acceleration_structures_per_shader_stage"
            }
            BindingTypeMaxCountErrorKind::BuffersAndAccelerationStructures => {
                "max_buffers_and_acceleration_structures_per_shader_stage"
            }
        }
    }
}

/// A per-stage (or per-pipeline) binding count exceeds its device limit.
///
/// Mirrors `wgpu_core::binding_model::BindingTypeMaxCountError`; all four
/// payload fields are public and match upstream's names. `limit` is the value
/// from [`Limits`] and `count` is the observed maximum (or total for the
/// whole-pipeline dynamic-buffer checks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindingTypeMaxCountError {
    /// Which count exceeded its limit.
    pub kind: BindingTypeMaxCountErrorKind,
    /// Where the count was observed.
    pub zone: BindingZone,
    /// The relevant limit value from [`Limits`].
    pub limit: u32,
    /// The observed count.
    pub count: u32,
}

/// An error from [`validate_bind_group_layout_entry`],
/// [`validate_bind_group_layout`] or
/// [`BindingTypeMaxCountValidator::validate_binding_arrays`].
///
/// Mirrors the validation-relevant subset of
/// `wgpu_core::binding_model::CreateBindGroupLayoutError`; only upstream's
/// `Device` variant is omitted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CreateBindGroupLayoutError {
    /// Two entries use the same binding index.
    ///
    /// Upstream's name and message ("Conflicting binding at index {0}") are
    /// kept. The error is produced by the duplicate-binding pre-pass in
    /// [`validate_bind_group_layout`], before any per-entry validation.
    ConflictBinding(u32),
    /// The entry at `binding` is invalid for `error`.
    Entry {
        /// The offending binding index.
        binding: u32,
        /// The entry-level validation error.
        error: BindGroupLayoutEntryError,
    },
    /// The layout exceeds a binding count limit.
    ///
    /// Produced by [`BindingTypeMaxCountValidator::validate`] in
    /// [`validate_bind_group_layout`] after every per-entry check passed.
    TooManyBindings(BindingTypeMaxCountError),
    /// The layout contains both a binding array (`count.is_some()`) and a
    /// non-array dynamically offset buffer.
    ///
    /// Produced by
    /// [`BindingTypeMaxCountValidator::validate_binding_arrays`] after count
    /// validation passed.
    ContainsBothBindingArrayAndDynamicOffsetArray,
    /// The layout contains both a binding array (`count.is_some()`) and a
    /// non-array uniform buffer.
    ///
    /// Produced by
    /// [`BindingTypeMaxCountValidator::validate_binding_arrays`] after count
    /// validation passed.
    ContainsBothBindingArrayAndUniformBuffer,
    /// `binding` is not below `maximum` (`max_bindings_per_bind_group`).
    InvalidBindingIndex {
        /// The offending binding index.
        binding: u32,
        /// The configured `limits.max_bindings_per_bind_group`.
        maximum: u32,
    },
    /// `visibility` contains bits outside the known shader stages.
    InvalidVisibility(ShaderStages),
    /// The storage texture format's feature flags do not allow `access` for
    /// `format`.
    ///
    /// Upstream places this variant directly on `CreateBindGroupLayoutError`
    /// rather than inside `Entry`; that placement is preserved.
    UnsupportedStorageTextureAccess {
        /// The offending binding index.
        binding: u32,
        /// The requested access mode.
        access: StorageTextureAccess,
        /// The requested storage texture format.
        format: TextureFormat,
    },
}

/// Context for bind-group layout validation.
///
/// `limits`, `features` and `downlevel` are the device values that
/// `create_bind_group_layout_impl` reads. `format_features` stands in for
/// upstream's per-entry `describe_format_features(format)` call: it must
/// describe the storage texture format under validation. It is ignored for
/// non-storage-texture entries.
///
/// The context deliberately has no strict-compliance field: adding one would
/// break existing struct-literal callers. The one instance flag upstream
/// reads (`InstanceFlags::STRICT_WEBGPU_COMPLIANCE`) is supplied through
/// [`BindGroupLayoutValidationOptions`] to
/// [`validate_bind_group_layout_with_options`], and directly to
/// [`BindingTypeMaxCountValidator::validate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindGroupLayoutValidationContext {
    /// Device limits.
    pub limits: Limits,
    /// Enabled device features.
    pub features: Features,
    /// Supported downlevel flags.
    pub downlevel: DownlevelFlags,
    /// Resolved features of the storage texture format. See the module
    /// documentation for the single-format limitation.
    pub format_features: TextureFormatFeatures,
}

/// Instance-level options for whole-layout validation.
///
/// Upstream's `create_bind_group_layout_impl` passes `self.instance_flags` to
/// `BindingTypeMaxCountValidator::validate`, which reads exactly one bit:
/// `InstanceFlags::STRICT_WEBGPU_COMPLIANCE`. That flag is opt-in (off in
/// `InstanceFlags::default()`), so [`Default`] here is strict off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BindGroupLayoutValidationOptions {
    /// When `true`, the combined
    /// `max_buffers_and_acceleration_structures_per_shader_stage` check is
    /// skipped (the per-type checks still run). Mirrors
    /// `InstanceFlags::STRICT_WEBGPU_COMPLIANCE`.
    pub strict_webgpu_compliance: bool,
}

/// Validate one bind-group layout entry.
///
/// This is the body of upstream's `create_bind_group_layout_impl` loop for a
/// single entry, including the loop's first `binding` index limit check. The
/// check order is documented at the module level. A duplicate binding cannot
/// be detected from one entry; use [`validate_bind_group_layout`] for that.
///
/// The returned errors are:
///
/// * [`CreateBindGroupLayoutError::InvalidBindingIndex`];
/// * [`CreateBindGroupLayoutError::Entry`] wrapping
///   [`BindGroupLayoutEntryError::SampleTypeFloatFilterableBindingMultisampled`],
///   [`BindGroupLayoutEntryError::Non2DMultisampled`],
///   [`BindGroupLayoutEntryError::StorageTextureCube`],
///   [`BindGroupLayoutEntryError::StorageTextureAtomic`],
///   [`BindGroupLayoutEntryError::ArrayUnsupported`],
///   [`BindGroupLayoutEntryError::MissingFeatures`] or
///   [`BindGroupLayoutEntryError::MissingDownlevelFlags`];
/// * [`CreateBindGroupLayoutError::InvalidVisibility`];
/// * [`CreateBindGroupLayoutError::UnsupportedStorageTextureAccess`].
///
/// Acceleration-structure and external-texture entries can also return
/// [`BindGroupLayoutEntryError::MissingFeatures`] from the early feature
/// checks inside the `ty` match (see the module documentation), before
/// `count`, visibility or the accumulated feature set are examined. This
/// function does not run count or binding-array validation; use
/// [`validate_bind_group_layout`] for a complete layout verdict.
pub fn validate_bind_group_layout_entry(
    entry: &BindGroupLayoutEntry,
    ctx: &BindGroupLayoutValidationContext,
) -> Result<(), CreateBindGroupLayoutError> {
    // Upstream: each entry is checked against max_bindings_per_bind_group
    // before any other per-entry rule.
    if entry.binding >= ctx.limits.max_bindings_per_bind_group {
        return Err(CreateBindGroupLayoutError::InvalidBindingIndex {
            binding: entry.binding,
            maximum: ctx.limits.max_bindings_per_bind_group,
        });
    }

    let mut required_features = Features::empty();
    let mut required_downlevel_flags = DownlevelFlags::empty();

    // Mirrors upstream's `let (array_feature, writable_storage) = match
    // entry.ty { ... }`; the early returns are the error returns inside the
    // upstream match arms.
    let (array_feature, writable_storage) = match entry.ty {
        BindingType::Buffer { ty, .. } => match ty {
            BufferBindingType::Uniform => (Some(Features::BUFFER_BINDING_ARRAY), false),
            BufferBindingType::Storage { read_only } => (
                Some(
                    Features::BUFFER_BINDING_ARRAY
                        .union(Features::STORAGE_RESOURCE_BINDING_ARRAY),
                ),
                !read_only,
            ),
        },
        BindingType::Sampler(_) => (Some(Features::TEXTURE_BINDING_ARRAY), false),
        BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled,
        } => {
            // Upstream has a dedicated match arm for this combination, ahead
            // of the general texture arm.
            if multisampled && matches!(sample_type, TextureSampleType::Float { filterable: true }) {
                return Err(CreateBindGroupLayoutError::Entry {
                    binding: entry.binding,
                    error:
                        BindGroupLayoutEntryError::SampleTypeFloatFilterableBindingMultisampled,
                });
            }
            if multisampled && view_dimension != TextureViewDimension::D2 {
                return Err(CreateBindGroupLayoutError::Entry {
                    binding: entry.binding,
                    error: BindGroupLayoutEntryError::Non2DMultisampled(view_dimension),
                });
            }
            (Some(Features::TEXTURE_BINDING_ARRAY), false)
        }
        BindingType::StorageTexture {
            access,
            format,
            view_dimension,
        } => {
            match view_dimension {
                TextureViewDimension::Cube | TextureViewDimension::CubeArray => {
                    return Err(CreateBindGroupLayoutError::Entry {
                        binding: entry.binding,
                        error: BindGroupLayoutEntryError::StorageTextureCube,
                    });
                }
                _ => {}
            }

            // Atomic access without TEXTURE_ATOMIC is reported before the
            // format-feature lookup upstream.
            match access {
                StorageTextureAccess::Atomic
                    if !ctx.features.contains(Features::TEXTURE_ATOMIC) =>
                {
                    return Err(CreateBindGroupLayoutError::Entry {
                        binding: entry.binding,
                        error: BindGroupLayoutEntryError::StorageTextureAtomic,
                    });
                }
                _ => {}
            }

            let required_feature_flag = match access {
                StorageTextureAccess::WriteOnly => TextureFormatFeatureFlags::STORAGE_WRITE_ONLY,
                StorageTextureAccess::ReadOnly => TextureFormatFeatureFlags::STORAGE_READ_ONLY,
                StorageTextureAccess::ReadWrite => TextureFormatFeatureFlags::STORAGE_READ_WRITE,
                StorageTextureAccess::Atomic => TextureFormatFeatureFlags::STORAGE_ATOMIC,
            };

            if !ctx.format_features.flags.contains(required_feature_flag) {
                return Err(CreateBindGroupLayoutError::UnsupportedStorageTextureAccess {
                    binding: entry.binding,
                    access,
                    format,
                });
            }

            let writable_storage = match access {
                StorageTextureAccess::WriteOnly => true,
                StorageTextureAccess::ReadOnly => false,
                StorageTextureAccess::ReadWrite => true,
                StorageTextureAccess::Atomic => {
                    required_features = required_features.union(Features::TEXTURE_ATOMIC);
                    true
                }
            };

            (
                Some(
                    Features::TEXTURE_BINDING_ARRAY
                        .union(Features::STORAGE_RESOURCE_BINDING_ARRAY),
                ),
                writable_storage,
            )
        }
        BindingType::AccelerationStructure { vertex_return } => {
            // Upstream calls `require_acceleration_structures()` here, before
            // the vertex-return feature check and before count/visibility.
            // That helper accepts either EXPERIMENTAL_RAY_QUERY or
            // EXPERIMENTAL_RAY_TRACING_PIPELINES. Following the crate's
            // buffer-validation precedent, when neither is enabled the error
            // carries both missing bits (upstream would carry only the last
            // attempted feature, RAY_TRACING_PIPELINES).
            if !ctx.features.intersects(Features::ACCELERATION_STRUCTURES_ANY) {
                let missing = ctx
                    .features
                    .missing(Features::ACCELERATION_STRUCTURES_ANY);
                return Err(CreateBindGroupLayoutError::Entry {
                    binding: entry.binding,
                    error: BindGroupLayoutEntryError::MissingFeatures(missing),
                });
            }
            if vertex_return {
                let missing = ctx
                    .features
                    .missing(Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN);
                if !missing.is_empty() {
                    return Err(CreateBindGroupLayoutError::Entry {
                        binding: entry.binding,
                        error: BindGroupLayoutEntryError::MissingFeatures(missing),
                    });
                }
            }
            (
                Some(Features::ACCELERATION_STRUCTURE_BINDING_ARRAY),
                false,
            )
        }
        BindingType::ExternalTexture => {
            // Upstream calls `require_features(EXTERNAL_TEXTURE)` here,
            // before the count/ArrayUnsupported check and before visibility.
            let missing = ctx.features.missing(Features::EXTERNAL_TEXTURE);
            if !missing.is_empty() {
                return Err(CreateBindGroupLayoutError::Entry {
                    binding: entry.binding,
                    error: BindGroupLayoutEntryError::MissingFeatures(missing),
                });
            }
            (None, false)
        }
    };

    // Validate the count parameter. `ExternalTexture` is the only type with
    // no array feature, so `count.is_some()` there is `ArrayUnsupported`.
    if entry.count.is_some() {
        match array_feature {
            Some(feature) => {
                required_features = required_features.union(feature);
            }
            None => {
                return Err(CreateBindGroupLayoutError::Entry {
                    binding: entry.binding,
                    error: BindGroupLayoutEntryError::ArrayUnsupported,
                });
            }
        }
    }

    if entry.visibility.contains_unknown_bits() {
        return Err(CreateBindGroupLayoutError::InvalidVisibility(
            entry.visibility,
        ));
    }

    if entry
        .visibility
        .intersects(ShaderStages::TASK.union(ShaderStages::MESH))
    {
        required_features = required_features.union(Features::EXPERIMENTAL_MESH_SHADER);
    }

    if entry.visibility.intersects(
        ShaderStages::RAY_GENERATION
            .union(ShaderStages::ANY_HIT)
            .union(ShaderStages::CLOSEST_HIT)
            .union(ShaderStages::MISS),
    ) {
        required_features =
            required_features.union(Features::EXPERIMENTAL_RAY_TRACING_PIPELINES);
    }

    if entry.visibility.contains(ShaderStages::VERTEX) {
        if writable_storage {
            required_features =
                required_features.union(Features::VERTEX_WRITABLE_STORAGE);
        }
        match entry.ty {
            BindingType::Buffer {
                ty: BufferBindingType::Storage { .. },
                ..
            } => {
                required_downlevel_flags =
                    required_downlevel_flags.union(DownlevelFlags::VERTEX_STORAGE);
            }
            _ => {}
        }
    }

    if writable_storage && entry.visibility.contains(ShaderStages::FRAGMENT) {
        required_downlevel_flags =
            required_downlevel_flags.union(DownlevelFlags::FRAGMENT_WRITABLE_STORAGE);
    }

    // Upstream require_features: the error carries the requested feature set;
    // this port carries the missing bits, consistent with the crate's other
    // validators.
    let missing_features = ctx.features.missing(required_features);
    if !missing_features.is_empty() {
        return Err(CreateBindGroupLayoutError::Entry {
            binding: entry.binding,
            error: BindGroupLayoutEntryError::MissingFeatures(missing_features),
        });
    }

    // Upstream require_downlevel_flags. `DownlevelFlags` has no `missing`
    // helper in this crate, so compute the missing bits directly from the
    // public fields.
    let missing_downlevel_flags =
        DownlevelFlags(required_downlevel_flags.0 & !ctx.downlevel.0);
    if !missing_downlevel_flags.is_empty() {
        return Err(CreateBindGroupLayoutError::Entry {
            binding: entry.binding,
            error: BindGroupLayoutEntryError::MissingDownlevelFlags(missing_downlevel_flags),
        });
    }

    Ok(())
}

/// Per-shader-stage counts for one binding kind.
///
/// Mirrors `wgpu_core::binding_model::PerStageBindingTypeCounter` exactly.
/// The tracked field set is upstream's: vertex, fragment, compute and the
/// four ray-tracing stages (`ray_generation`, `miss`, `any_hit`,
/// `closest_hit`). **Upstream has no task/mesh fields**: a binding visible
/// only from [`ShaderStages::TASK`] or [`ShaderStages::MESH`] contributes to
/// no bucket here (the per-entry mesh feature requirement is unaffected),
/// and [`add`](Self::add) only tests the seven tracked stage bits with
/// [`ShaderStages::contains`].
///
/// [`max`](Self::max) reports every tracked stage whose count equals the
/// maximum, in upstream's order; when every count is zero all seven stage
/// bits are reported (upstream starts from `NONE` and ORs every field equal
/// to the zero maximum). Additions use saturating `u32` arithmetic, matching
/// upstream's `Saturating<u32>` fields.
///
/// [`merge`](Self::merge) reproduces upstream literally: it adds only the
/// vertex, fragment and compute counters and leaves the ray-tracing counters
/// untouched.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PerStageBindingTypeCounter {
    vertex: u32,
    fragment: u32,
    compute: u32,
    ray_generation: u32,
    miss: u32,
    any_hit: u32,
    closest_hit: u32,
}

impl PerStageBindingTypeCounter {
    /// Add `count` to every tracked stage contained in `stage`.
    pub fn add(&mut self, stage: ShaderStages, count: u32) {
        if stage.contains(ShaderStages::VERTEX) {
            self.vertex = self.vertex.saturating_add(count);
        }
        if stage.contains(ShaderStages::FRAGMENT) {
            self.fragment = self.fragment.saturating_add(count);
        }
        if stage.contains(ShaderStages::COMPUTE) {
            self.compute = self.compute.saturating_add(count);
        }
        if stage.contains(ShaderStages::RAY_GENERATION) {
            self.ray_generation = self.ray_generation.saturating_add(count);
        }
        if stage.contains(ShaderStages::MISS) {
            self.miss = self.miss.saturating_add(count);
        }
        if stage.contains(ShaderStages::ANY_HIT) {
            self.any_hit = self.any_hit.saturating_add(count);
        }
        if stage.contains(ShaderStages::CLOSEST_HIT) {
            self.closest_hit = self.closest_hit.saturating_add(count);
        }
    }

    /// The maximum count across the tracked stages and the set of stages
    /// that achieve it.
    ///
    /// Ties are reported as a union: every tracked stage whose count equals
    /// the maximum is included. If all counts are zero the returned stage set
    /// contains all seven tracked stages (upstream's exact tie semantics).
    pub fn max(&self) -> (BindingZone, u32) {
        let mut max_value = self.vertex;
        if self.fragment > max_value {
            max_value = self.fragment;
        }
        if self.compute > max_value {
            max_value = self.compute;
        }
        if self.ray_generation > max_value {
            max_value = self.ray_generation;
        }
        if self.miss > max_value {
            max_value = self.miss;
        }
        if self.any_hit > max_value {
            max_value = self.any_hit;
        }
        if self.closest_hit > max_value {
            max_value = self.closest_hit;
        }

        let mut stage = ShaderStages::NONE;
        if max_value == self.vertex {
            stage = stage.union(ShaderStages::VERTEX);
        }
        if max_value == self.fragment {
            stage = stage.union(ShaderStages::FRAGMENT);
        }
        if max_value == self.compute {
            stage = stage.union(ShaderStages::COMPUTE);
        }
        if max_value == self.ray_generation {
            stage = stage.union(ShaderStages::RAY_GENERATION);
        }
        if max_value == self.miss {
            stage = stage.union(ShaderStages::MISS);
        }
        if max_value == self.any_hit {
            stage = stage.union(ShaderStages::ANY_HIT);
        }
        if max_value == self.closest_hit {
            stage = stage.union(ShaderStages::CLOSEST_HIT);
        }
        (BindingZone::Stage(stage), max_value)
    }

    /// Add `other`'s vertex, fragment and compute counts (upstream's literal
    /// `merge`: ray-tracing-stage counters are not merged).
    pub fn merge(&mut self, other: &Self) {
        self.vertex = self.vertex.saturating_add(other.vertex);
        self.fragment = self.fragment.saturating_add(other.fragment);
        self.compute = self.compute.saturating_add(other.compute);
    }

    /// Check the maximum tracked stage count against `limit`.
    ///
    /// The limit is inclusive (`count == limit` is accepted), matching
    /// upstream's `if limit < count`.
    pub fn validate(
        &self,
        limit: u32,
        kind: BindingTypeMaxCountErrorKind,
    ) -> Result<(), BindingTypeMaxCountError> {
        let (zone, count) = self.max();
        if limit < count {
            Err(BindingTypeMaxCountError {
                kind,
                zone,
                limit,
                count,
            })
        } else {
            Ok(())
        }
    }
}

/// Accumulates all binding-count totals for one bind-group layout (or a
/// merged pipeline layout) and checks them against [`Limits`].
///
/// Mirrors `wgpu_core::binding_model::BindingTypeMaxCountValidator`, including
/// its exact allocation of entries to counters:
///
/// * A binding with `count.is_some()` is an **array**: it adds `count`
///   (`Some(0)` adds zero) to `binding_array_elements` for its visibility,
///   sets the bindless flag, and only additionally:
///   * a sampler array adds to `binding_array_sampler_elements`;
///   * an acceleration-structure array adds to
///     `binding_array_acceleration_structure_elements`.
///   An array does **not** increment its element type's ordinary counter
///   (`uniform_buffers`, `sampled_textures`, the dynamic-buffer totals, ...).
/// * A non-array binding (`count == None`, count 1) increments its type's
///   per-stage counter; dynamic uniform/storage buffers also increment the
///   whole-pipeline dynamic totals (regardless of visibility); an
///   `ExternalTexture` conservatively counts as 4 sampled textures, 1
///   sampler and 1 uniform buffer.
///
/// Upstream's [`merge`](Self::merge) leaves the bindless flag untouched (its
/// only upstream caller is pipeline-layout validation, which never calls
/// [`validate_binding_arrays`](Self::validate_binding_arrays)); the port
/// reproduces that literal behaviour. Unknown/huge counts saturate instead of
/// overflowing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BindingTypeMaxCountValidator {
    dynamic_uniform_buffers: u32,
    dynamic_storage_buffers: u32,
    sampled_textures: PerStageBindingTypeCounter,
    samplers: PerStageBindingTypeCounter,
    storage_buffers: PerStageBindingTypeCounter,
    storage_textures: PerStageBindingTypeCounter,
    uniform_buffers: PerStageBindingTypeCounter,
    acceleration_structures: PerStageBindingTypeCounter,
    binding_array_elements: PerStageBindingTypeCounter,
    binding_array_sampler_elements: PerStageBindingTypeCounter,
    binding_array_acceleration_structure_elements: PerStageBindingTypeCounter,
    has_bindless_array: bool,
}

impl BindingTypeMaxCountValidator {
    /// Account for one layout entry, exactly as upstream's `add_binding`.
    pub fn add_binding(&mut self, binding: &BindGroupLayoutEntry) {
        let count = match binding.count {
            Some(count) => count,
            None => 1,
        };

        if binding.count.is_some() {
            self.binding_array_elements
                .add(binding.visibility, count);
            self.has_bindless_array = true;

            match binding.ty {
                BindingType::Sampler(_) => {
                    self.binding_array_sampler_elements
                        .add(binding.visibility, count);
                }
                BindingType::AccelerationStructure { .. } => {
                    self.binding_array_acceleration_structure_elements
                        .add(binding.visibility, count);
                }
                _ => {}
            }
        } else {
            match binding.ty {
                BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset,
                    ..
                } => {
                    self.uniform_buffers.add(binding.visibility, count);
                    if has_dynamic_offset {
                        self.dynamic_uniform_buffers =
                            self.dynamic_uniform_buffers.saturating_add(count);
                    }
                }
                BindingType::Buffer {
                    ty: BufferBindingType::Storage { .. },
                    has_dynamic_offset,
                    ..
                } => {
                    self.storage_buffers.add(binding.visibility, count);
                    if has_dynamic_offset {
                        self.dynamic_storage_buffers =
                            self.dynamic_storage_buffers.saturating_add(count);
                    }
                }
                BindingType::Sampler(_) => {
                    self.samplers.add(binding.visibility, count);
                }
                BindingType::Texture { .. } => {
                    self.sampled_textures.add(binding.visibility, count);
                }
                BindingType::StorageTexture { .. } => {
                    self.storage_textures.add(binding.visibility, count);
                }
                BindingType::AccelerationStructure { .. } => {
                    self.acceleration_structures
                        .add(binding.visibility, count);
                }
                BindingType::ExternalTexture => {
                    // Upstream: https://www.w3.org/TR/webgpu/#gpuexternaltexture
                    // Conservatively: 3 sampled textures for up to 3 planes +
                    // 1 sampled texture for a 3D LUT, 1 sampler for the LUT,
                    // and 1 uniform buffer for metadata.
                    let sampled_count = count.saturating_mul(4);
                    self.sampled_textures
                        .add(binding.visibility, sampled_count);
                    self.samplers.add(binding.visibility, count);
                    self.uniform_buffers.add(binding.visibility, count);
                }
            }
        }
    }

    /// Add all totals from `other` to `self` (upstream's `merge`).
    ///
    /// The per-stage merges only sum vertex/fragment/compute counters, and
    /// the bindless flag is not propagated, matching upstream literally.
    pub fn merge(&mut self, other: &Self) {
        self.dynamic_uniform_buffers = self
            .dynamic_uniform_buffers
            .saturating_add(other.dynamic_uniform_buffers);
        self.dynamic_storage_buffers = self
            .dynamic_storage_buffers
            .saturating_add(other.dynamic_storage_buffers);
        self.sampled_textures.merge(&other.sampled_textures);
        self.samplers.merge(&other.samplers);
        self.storage_buffers.merge(&other.storage_buffers);
        self.storage_textures.merge(&other.storage_textures);
        self.uniform_buffers.merge(&other.uniform_buffers);
        self.acceleration_structures
            .merge(&other.acceleration_structures);
        self.binding_array_elements
            .merge(&other.binding_array_elements);
        self.binding_array_sampler_elements
            .merge(&other.binding_array_sampler_elements);
        self.binding_array_acceleration_structure_elements
            .merge(&other.binding_array_acceleration_structure_elements);
        // Upstream intentionally (or historically) does not merge
        // `has_bindless_array`; see the type-level documentation.
    }

    /// Check every count against `limits`, in upstream's exact order:
    ///
    /// 1. dynamic uniform buffers (pipeline total, `BindingZone::Pipeline`);
    /// 2. dynamic storage buffers (pipeline total, `BindingZone::Pipeline`);
    /// 3. sampled textures; 4. samplers; 5. storage buffers;
    /// 6. storage textures; 7. uniform buffers;
    /// 8. binding-array elements; 9. binding-array sampler elements;
    /// 10. binding-array acceleration-structure elements;
    /// 11. acceleration structures;
    /// 12. buffers + acceleration structures combined — **skipped** when
    ///     `strict_webgpu_compliance` is `true`.
    ///
    /// Each per-stage check uses the maximum across tracked stages and reports
    /// the winning stage set in `zone`. The combined check sums the
    /// uniform-buffer, storage-buffer and acceleration-structure counters via
    /// upstream's merge (which, literally, merges only vertex/fragment/compute
    /// buckets). Limits are inclusive: a count equal to its limit passes.
    pub fn validate(
        &self,
        limits: &Limits,
        strict_webgpu_compliance: bool,
    ) -> Result<(), BindingTypeMaxCountError> {
        if limits.max_dynamic_uniform_buffers_per_pipeline_layout < self.dynamic_uniform_buffers {
            return Err(BindingTypeMaxCountError {
                kind: BindingTypeMaxCountErrorKind::DynamicUniformBuffers,
                zone: BindingZone::Pipeline,
                limit: limits.max_dynamic_uniform_buffers_per_pipeline_layout,
                count: self.dynamic_uniform_buffers,
            });
        }
        if limits.max_dynamic_storage_buffers_per_pipeline_layout < self.dynamic_storage_buffers {
            return Err(BindingTypeMaxCountError {
                kind: BindingTypeMaxCountErrorKind::DynamicStorageBuffers,
                zone: BindingZone::Pipeline,
                limit: limits.max_dynamic_storage_buffers_per_pipeline_layout,
                count: self.dynamic_storage_buffers,
            });
        }
        self.sampled_textures.validate(
            limits.max_sampled_textures_per_shader_stage,
            BindingTypeMaxCountErrorKind::SampledTextures,
        )?;
        self.samplers.validate(
            limits.max_samplers_per_shader_stage,
            BindingTypeMaxCountErrorKind::Samplers,
        )?;
        self.storage_buffers.validate(
            limits.max_storage_buffers_per_shader_stage,
            BindingTypeMaxCountErrorKind::StorageBuffers,
        )?;
        // Upstream does not check `max_storage_buffers_in_vertex_stage` /
        // `..._in_fragment_stage` separately, nor the storage-texture stage
        // variants; the per-stage limits above are used for every stage.
        self.storage_textures.validate(
            limits.max_storage_textures_per_shader_stage,
            BindingTypeMaxCountErrorKind::StorageTextures,
        )?;
        self.uniform_buffers.validate(
            limits.max_uniform_buffers_per_shader_stage,
            BindingTypeMaxCountErrorKind::UniformBuffers,
        )?;
        self.binding_array_elements.validate(
            limits.max_binding_array_elements_per_shader_stage,
            BindingTypeMaxCountErrorKind::BindingArrayElements,
        )?;
        self.binding_array_sampler_elements.validate(
            limits.max_binding_array_sampler_elements_per_shader_stage,
            BindingTypeMaxCountErrorKind::BindingArraySamplerElements,
        )?;
        self.binding_array_acceleration_structure_elements.validate(
            limits.max_binding_array_acceleration_structure_elements_per_shader_stage,
            BindingTypeMaxCountErrorKind::BindingArrayAccelerationStructureElements,
        )?;
        self.acceleration_structures.validate(
            limits.max_acceleration_structures_per_shader_stage,
            BindingTypeMaxCountErrorKind::AccelerationStructures,
        )?;

        if !strict_webgpu_compliance {
            let combined = self.buffers_and_acceleration_structures();
            combined.validate(
                limits.max_buffers_and_acceleration_structures_per_shader_stage,
                BindingTypeMaxCountErrorKind::BuffersAndAccelerationStructures,
            )?;
        }

        Ok(())
    }

    /// The combined per-stage counter upstream uses for
    /// `max_buffers_and_acceleration_structures_per_shader_stage`:
    /// `uniform_buffers + storage_buffers + acceleration_structures`, each
    /// combined with upstream's literal `merge`.
    pub fn buffers_and_acceleration_structures(&self) -> PerStageBindingTypeCounter {
        let mut combined = PerStageBindingTypeCounter::default();
        combined.merge(&self.uniform_buffers);
        combined.merge(&self.storage_buffers);
        combined.merge(&self.acceleration_structures);
        combined
    }

    /// The combined buffers + acceleration-structures count in the vertex
    /// stage (upstream `buffers_and_acceleration_structures_in_vertex_stage`).
    pub fn buffers_and_acceleration_structures_in_vertex_stage(&self) -> u32 {
        self.buffers_and_acceleration_structures().vertex
    }

    /// Reject layouts that mix a binding array with dynamic offsets or with a
    /// uniform buffer.
    ///
    /// Mirrors upstream's `validate_binding_arrays`:
    ///
    /// 1. if the layout has any binding array (`count.is_some()`) and any
    ///    non-array dynamically offset buffer (dynamic uniform or dynamic
    ///    storage total > 0) ->
    ///    [`CreateBindGroupLayoutError::ContainsBothBindingArrayAndDynamicOffsetArray`];
    /// 2. otherwise, if it has any binding array and a non-array uniform
    ///    buffer (`uniform_buffers.max().1 > 0`) ->
    ///    [`CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer`].
    ///
    /// Note that array entries do not feed the dynamic totals or the uniform
    /// counter (see [`add_binding`](Self::add_binding)), so a dynamically
    /// offset uniform *array* does not trigger the dynamic-offset conflict,
    /// and an `ExternalTexture` (which adds one uniform buffer) does. These
    /// are upstream behaviours.
    pub fn validate_binding_arrays(&self) -> Result<(), CreateBindGroupLayoutError> {
        let has_dynamic_offset_array =
            self.dynamic_uniform_buffers > 0 || self.dynamic_storage_buffers > 0;
        let has_uniform_buffer = self.uniform_buffers.max().1 > 0;
        if self.has_bindless_array && has_dynamic_offset_array {
            return Err(
                CreateBindGroupLayoutError::ContainsBothBindingArrayAndDynamicOffsetArray,
            );
        }
        if self.has_bindless_array && has_uniform_buffer {
            return Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer);
        }
        Ok(())
    }
}

/// Validate a whole bind-group layout's entries, counts and arrays.
///
/// The order matches `Device::create_bind_group_layout_impl` after upstream's
/// `bgl::EntryMap::from_entries`:
///
/// 1. duplicate binding indices are checked in slice order (`ConflictBinding`);
/// 2. entries are validated in ascending `binding` order with
///    [`validate_bind_group_layout_entry`];
/// 3. after **all** entries pass, the same sorted entries are fed to a
///    [`BindingTypeMaxCountValidator`], which validates against `ctx.limits`
///    with `strict_webgpu_compliance = false` (upstream's default instance
///    flags), then calls
///    [`validate_binding_arrays`](BindingTypeMaxCountValidator::validate_binding_arrays).
///
/// Thus a duplicate or any per-entry error wins over a count or binding-array
/// conflict error; among count errors the earliest kind in
/// [`BindingTypeMaxCountValidator::validate`] wins; and a count error wins
/// over a binding-array conflict. Use
/// [`validate_bind_group_layout_with_options`] to set
/// `strict_webgpu_compliance`.
pub fn validate_bind_group_layout(
    entries: &[BindGroupLayoutEntry],
    ctx: &BindGroupLayoutValidationContext,
) -> Result<(), CreateBindGroupLayoutError> {
    let options = BindGroupLayoutValidationOptions::default();
    validate_bind_group_layout_with_options(entries, ctx, &options)
}

/// Validate a whole bind-group layout with explicit instance options.
///
/// Identical to [`validate_bind_group_layout`] except that
/// `options.strict_webgpu_compliance` is forwarded to
/// [`BindingTypeMaxCountValidator::validate`], where `true` skips the
/// combined `max_buffers_and_acceleration_structures_per_shader_stage` check.
pub fn validate_bind_group_layout_with_options(
    entries: &[BindGroupLayoutEntry],
    ctx: &BindGroupLayoutValidationContext,
    options: &BindGroupLayoutValidationOptions,
) -> Result<(), CreateBindGroupLayoutError> {
    // Upstream `EntryMap::from_entries` rejects conflicting binding indices
    // before `create_bind_group_layout_impl` runs its per-entry loop.
    let mut seen_bindings: Vec<u32> = Vec::new();
    for entry in entries {
        if seen_bindings.contains(&entry.binding) {
            return Err(CreateBindGroupLayoutError::ConflictBinding(entry.binding));
        }
        seen_bindings.push(entry.binding);
    }

    // `bgl::EntryMap::from_entries` sorts its keys after the duplicate
    // pre-pass, and `create_bind_group_layout_impl` iterates `entry_map.values()`
    // in ascending binding-index order. Sort an index list with a simple
    // insertion sort (Rattle-friendly, no closure); bindings are unique here.
    let mut order: Vec<usize> = Vec::new();
    let mut next_index: usize = 0;
    while next_index < entries.len() {
        order.push(next_index);
        next_index += 1;
    }
    let mut pass: usize = 1;
    while pass < order.len() {
        let key_index = order[pass];
        let key_binding = entries[key_index].binding;
        let mut slot = pass;
        while slot > 0 && entries[order[slot - 1]].binding > key_binding {
            order[slot] = order[slot - 1];
            slot -= 1;
        }
        order[slot] = key_index;
        pass += 1;
    }
    let mut pos: usize = 0;
    while pos < order.len() {
        validate_bind_group_layout_entry(&entries[order[pos]], ctx)?;
        pos += 1;
    }

    // Upstream's second pass: `count_validator.add_binding(entry)` for each
    // `entry_map.values()` (the same ascending binding order), then
    // `validate(&limits, instance_flags)` and `validate_binding_arrays()`.
    let mut count_validator = BindingTypeMaxCountValidator::default();
    let mut count_pos: usize = 0;
    while count_pos < order.len() {
        count_validator.add_binding(&entries[order[count_pos]]);
        count_pos += 1;
    }
    match count_validator.validate(&ctx.limits, options.strict_webgpu_compliance) {
        Ok(()) => {}
        Err(error) => {
            return Err(CreateBindGroupLayoutError::TooManyBindings(error));
        }
    }
    count_validator.validate_binding_arrays()?;

    Ok(())
}

/// The per-binding data needed to validate dynamic offsets.
///
/// Mirrors `wgpu_core::binding_model::BindGroupDynamicBindingData`, which is
/// built when a buffer binding with `has_dynamic_offset` is created:
/// `binding_range_start`/`binding_range_end` are the bound byte range
/// `offset..offset + size` in the buffer, `buffer_size` is the full buffer
/// size and `maximum_dynamic_offset` is `buffer_size - binding_range_end`.
/// Upstream stores `binding_range: Range<u64>`; the port uses two `u64` fields
/// to stay in the Rattle-friendly subset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindGroupDynamicBindingData {
    /// Index of the binding (for descriptive errors).
    pub binding_idx: u32,
    /// Size in bytes of the bound buffer.
    pub buffer_size: u64,
    /// First byte of the bound range (inclusive).
    pub binding_range_start: u64,
    /// End of the bound range (exclusive).
    pub binding_range_end: u64,
    /// Largest dynamic offset that keeps the range inside the buffer.
    pub maximum_dynamic_offset: u64,
    /// Alignment and limit-name source for this binding.
    pub binding_type: BufferBindingType,
}

/// Type of a dynamic offset supplied when binding a bind group.
pub type DynamicOffset = u32;

/// An error from [`validate_dynamic_bindings`].
///
/// Mirrors the dynamic-offset subset of `wgpu_core::binding_model::BindError`.
/// Upstream's `bind_group: ResourceErrorIdent` field is replaced by the plain
/// `group` index; `binding_range` is flattened into `binding_range_start` and
/// `binding_range_end`. Upstream's `DynamicOffsetCountNotZero` (null bind
/// group) is not part of this slice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BindError {
    /// The number of offsets does not match the number of dynamic bindings.
    MismatchedDynamicOffsetCount {
        /// Bind group index.
        group: u32,
        /// Expected number of offsets (`data.len()`).
        expected: usize,
        /// Actually supplied number of offsets (`offsets.len()`).
        actual: usize,
    },
    /// A dynamic offset is not a multiple of the binding type's alignment.
    UnalignedDynamicBinding {
        /// Bind group index.
        group: u32,
        /// Binding index of the offending dynamic binding.
        binding: u32,
        /// Position of the offending offset in the offsets slice.
        idx: usize,
        /// The offending offset.
        offset: u32,
        /// Required alignment from the device limits.
        alignment: u32,
        /// Name of the limit that supplied `alignment`.
        limit_name: &'static str,
    },
    /// A dynamic offset would make the bound range overrun the buffer.
    DynamicBindingOutOfBounds {
        /// Bind group index.
        group: u32,
        /// Binding index of the offending dynamic binding.
        binding: u32,
        /// Position of the offending offset in the offsets slice.
        idx: usize,
        /// The offending offset.
        offset: u32,
        /// Full size of the bound buffer.
        buffer_size: u64,
        /// First byte of the bound range (inclusive).
        binding_range_start: u64,
        /// End of the bound range (exclusive).
        binding_range_end: u64,
        /// Largest offset that would have been allowed.
        maximum_dynamic_offset: u64,
    },
}

/// Validate the dynamic offsets supplied for one bind group.
///
/// Mirrors `BindGroup::validate_dynamic_bindings` in
/// `wgpu-core/src/binding_model.rs`:
///
/// 1. a length mismatch is reported before any offset is inspected;
/// 2. for each `(data, offset)` pair in order, first the offset alignment for
///    `data.binding_type` (via
///    [`crate::binding::buffer_binding_type_alignment`]), then the
///    `offset > data.maximum_dynamic_offset` out-of-bounds check.
///
/// `data` must be in increasing binding-index order, as upstream's
/// `dynamic_binding_info` is; this function does not sort it. `group` is
/// echoed in errors. An empty `data` and empty `offsets` is valid. An
/// `offset == maximum_dynamic_offset` is allowed.
pub fn validate_dynamic_bindings(
    group: u32,
    offsets: &[u32],
    data: &[BindGroupDynamicBindingData],
    limits: &Limits,
) -> Result<(), BindError> {
    if data.len() != offsets.len() {
        return Err(BindError::MismatchedDynamicOffsetCount {
            group,
            expected: data.len(),
            actual: offsets.len(),
        });
    }

    let mut idx: usize = 0;
    while idx < data.len() {
        let info = &data[idx];
        let offset = offsets[idx];

        let (alignment, limit_name) = buffer_binding_type_alignment(limits, info.binding_type);
        if !is_multiple_of(offset as u64, alignment as u64) {
            return Err(BindError::UnalignedDynamicBinding {
                group,
                binding: info.binding_idx,
                idx,
                offset,
                alignment,
                limit_name,
            });
        }

        if offset as u64 > info.maximum_dynamic_offset {
            return Err(BindError::DynamicBindingOutOfBounds {
                group,
                binding: info.binding_idx,
                idx,
                offset,
                buffer_size: info.buffer_size,
                binding_range_start: info.binding_range_start,
                binding_range_end: info.binding_range_end,
                maximum_dynamic_offset: info.maximum_dynamic_offset,
            });
        }

        idx += 1;
    }

    Ok(())
}
