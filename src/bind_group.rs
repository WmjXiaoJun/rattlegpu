//! Bind-group layout entry and dynamic-offset validation (phase 1, batch 2).
//!
//! This module ports the host-independent validation performed while creating a
//! bind group layout and while binding a bind group with dynamic offsets:
//!
//! * entry and layout validation from wgpu-core's
//!   `Device::create_bind_group_layout_impl` (`wgpu-core/src/device/resource.rs`)
//!   together with `bgl::EntryMap::from_entries`'s duplicate-binding check;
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
//! 3. `count.is_some()` adds the array feature for the binding type (an
//!    unsupported array type would be
//!    [`BindGroupLayoutEntryError::ArrayUnsupported`]);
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
//!
//! [`validate_bind_group_layout`] first rejects duplicate binding indices and
//! then runs the per-entry checks in **ascending binding-index order**.
//! Upstream's `EntryMap::from_entries` detects conflicts (in input order)
//! before sorting its keys, and `create_bind_group_layout_impl` then iterates
//! `entry_map.values()` in that sorted order. Thus a duplicate binding wins
//! over any per-entry error, and among per-entry errors the lowest binding
//! index wins regardless of slice order. The duplicate error is upstream's
//! [`CreateBindGroupLayoutError::ConflictBinding`] (named `DuplicateBinding` in
//! some informal descriptions).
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
//! # Data model and omissions
//!
//! * [`ShaderStages`] is a single `u32` wrapper rather than upstream's
//!   two-word `[u32; 2]` array. The WebGPU stage bits keep their upstream
//!   values (`VERTEX = 1 << 0`, `FRAGMENT = 1 << 1`, `COMPUTE = 1 << 2`); the
//!   native `TASK`/`MESH`/ray stage bits use port-local contiguous positions
//!   `1 << 3` through `1 << 8` (the encoding older wgpu releases used before
//!   the split into a WebGPU word and a WGPU word). Use the named constants,
//!   not integer literals. `contains_unknown_bits` tests against the port's
//!   known set.
//! * [`BindingType`] keeps the common buffer, sampler, texture and storage
//!   texture variants. Upstream's `AccelerationStructure { vertex_return }`
//!   and `ExternalTexture` variants are omitted: they require feature and
//!   downlevel constants outside this batch (`ACCELERATION_STRUCTURE_BINDING_ARRAY`,
//!   `EXPERIMENTAL_RAY_HIT_VERTEX_RETURN`, `EXTERNAL_TEXTURE`) and resource
//!   checking that is not part of this slice. As a consequence
//!   [`BindGroupLayoutEntryError::ArrayUnsupported`] is kept for API
//!   completeness but is currently unreachable: upstream only returns it for
//!   `ExternalTexture`, which is the one type whose `array_feature` is `None`.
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
//! * `BindingTypeMaxCountValidator` is not ported. Upstream's second pass over
//!   the layout validates per-stage binding counts against the `max_*` limits
//!   (including `max_binding_array_elements_per_shader_stage`, whose default
//!   is 0) and `validate_binding_arrays` rejects a layout that mixes a binding
//!   array with a dynamically offset buffer or a uniform buffer. Those checks
//!   need a larger error surface (`BindingTypeMaxCountError`, `BindingZone`,
//!   per-stage counters, `InstanceFlags`) and are deliberately outside this
//!   batch. Only the per-binding index limit from the upstream entry loop is
//!   implemented. Callers that need the full layout-creation verdict must not
//!   treat `Ok(())` here as proof that the layout respects binding counts.
//! * As elsewhere in the port, upstream's `MissingFeatures` and
//!   `MissingDownlevelFlags` wrappers hold the *whole* requested set; this
//!   port's variants carry only the bits missing from the context (the crate's
//!   established convention). For a single requirement the two are identical.
//! * `count` is `Option<u32>` (upstream is `Option<NonZeroU32>`), so `Some(0)`
//!   is representable. Like `Some(n)` for any `n`, it counts as "present" for
//!   the array-feature requirement; the port adds no zero-count rejection
//!   because upstream's type system already excludes it.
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
//!   module.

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
/// Mirrors the common variants of `wgpu_types::BindingType`. The
/// acceleration-structure and external-texture variants are omitted; see the
/// module documentation.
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
    /// Upstream returns this only for `ExternalTexture`, which this port
    /// omits; the variant is retained for API completeness.
    ArrayUnsupported,
}

/// An error from [`validate_bind_group_layout_entry`] or
/// [`validate_bind_group_layout`].
///
/// Mirrors the validation-relevant subset of
/// `wgpu_core::binding_model::CreateBindGroupLayoutError`. Upstream's
/// `Device`, `TooManyBindings`, `ContainsBothBindingArrayAndDynamicOffsetArray`
/// and `ContainsBothBindingArrayAndUniformBuffer` variants are omitted (see the
/// module documentation).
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindGroupLayoutValidationContext {
    /// Device limits (only `max_bindings_per_bind_group` is consulted).
    pub limits: Limits,
    /// Enabled device features.
    pub features: Features,
    /// Supported downlevel flags.
    pub downlevel: DownlevelFlags,
    /// Resolved features of the storage texture format. See the module
    /// documentation for the single-format limitation.
    pub format_features: TextureFormatFeatures,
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
    };

    // Validate the count parameter. Every BindingType kept by this port has
    // an array feature; the None arm exists for upstream's ExternalTexture.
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
    // helper in this crate (and flags.rs is outside this module's write
    // scope), so compute the missing bits directly from the public fields.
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

/// Validate a whole bind-group layout's entries.
///
/// First checks duplicate binding indices in slice order (upstream
/// `bgl::EntryMap::from_entries`, producing
/// [`CreateBindGroupLayoutError::ConflictBinding`] for the first repeated
/// index), then validates each entry in ascending `binding` order with
/// [`validate_bind_group_layout_entry`], matching `entry_map.values()` after
/// upstream's key sort. The first error is returned.
///
/// Only the layout-creation per-entry rules are covered; the upstream
/// `BindingTypeMaxCountValidator` pass and binding-array conflict checks are
/// not part of this batch (see the module documentation).
pub fn validate_bind_group_layout(
    entries: &[BindGroupLayoutEntry],
    ctx: &BindGroupLayoutValidationContext,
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
