//! Host-independent bind-group resource entry validation.
//!
//! This module ports the validation part of `Device::create_bind_group_inner`
//! (`wgpu-core/src/device/resource.rs`, pinned commit
//! `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`, ~3875-4136) together with the
//! per-resource helpers it dispatches to:
//!
//! * `create_buffer_binding` (~3411-3563);
//! * `create_sampler_binding` (~3565-3612);
//! * `create_texture_binding` (~3614-3657) and `texture_use_parameters`
//!   (~4171-4365);
//! * `create_tlas_binding` (~3659-3694);
//! * `create_external_texture_binding` (~3696-3775) and
//!   `create_external_texture_binding_from_view` (~3777-3873);
//! * `check_array_binding` (~4138-4169);
//! * `BindGroup::validate_dynamic_bindings` (`binding_model.rs` ~1858-1907),
//!   reached through [`BindGroupResourceValidation::validate_dynamic_offsets`].
//!
//! It takes plain resource metadata (sizes, usages, sampler flags, resolved
//! texture-view properties, TLAS flags) instead of device-owned resources.
//! It performs no GPU calls and has no dependency on `wgpu-core` or
//! `wgpu-hal`.
//!
//! # Check order
//!
//! Upstream order is preserved exactly for every check that survives in the
//! pure slice:
//!
//! 1. **Entry count**: `entries.len()` must equal `layout.len()`, else
//!    [`CreateBindGroupError::BindingsNumMismatch`] (actual, expected).
//!    This runs before any entry is inspected.
//! 2. **Descriptor entries in descriptor order**:
//!    * look up the declaration by `entry.binding`; absent ->
//!      [`CreateBindGroupError::MissingBindingDeclaration`];
//!    * dispatch on the *resource* kind:
//!      - `Buffer` -> buffer checks ([`validate_buffer_binding`]);
//!      - `BufferArray` -> `check_array_binding` first, then per-element
//!        buffer checks;
//!      - `Sampler` -> sampler kind/filtering/comparison checks;
//!      - `SamplerArray` -> array checks first, then per-element sampler
//!        checks;
//!      - `TextureView` -> `texture_use_parameters` (see below);
//!      - `TextureViewArray` -> array checks first, then per-element
//!        `texture_use_parameters`;
//!      - `AccelerationStructure` -> TLAS kind and vertex-return checks;
//!      - `AccelerationStructureArray` -> array checks first, then per-element
//!        TLAS checks;
//!      - `ExternalTexture` -> pre-built external-texture kind check only.
//! 3. **Duplicate binding indices**: only after *all* entries validated,
//!    entries are sorted by `binding` and adjacent duplicates are reported as
//!    [`CreateBindGroupError::DuplicateBinding`]. Duplicate detection therefore
//!    never pre-empts a per-entry error, and a missing declaration still wins
//!    because lookup happens per entry first.
//! 4. **Dynamic binding data**: collected during the entry pass and stably
//!    sorted by `binding_idx` (array elements keep element order within a
//!    binding).
//! 5. **Late-sized bindings**: after all entries pass, one entry per layout
//!    `BindingType::Buffer { min_binding_size: None, .. }` in ascending
//!    `binding` order (upstream `layout.late_sized_bindings`).
//!
//! `texture_use_parameters` itself checks, in order:
//!
//! 1. a view with both `DEPTH` and `STENCIL` aspects ->
//!    [`CreateBindGroupError::DepthStencilAspect`] (before the declaration
//!    match, so it also wins over `WrongBindingType`);
//! 2. `Texture` declaration: multisample flag, sample type, view dimension,
//!    `texture_binding_view_dimension`, `TEXTURE_BINDING` usage, resolved
//!    [`TextureBindingUse`];
//! 3. `StorageTexture` declaration: format, view dimension,
//!    `texture_binding_view_dimension`, mip level count == 1, identity swizzle,
//!    `STORAGE_BINDING` usage, resolved [`TextureBindingUse`] from `access`;
//! 4. `ExternalTexture` declaration: view dimension D2, mip level count == 1,
//!    format in `{Rgba8Unorm, Bgra8Unorm, Rgba16Float}`, sample count == 1,
//!    `TEXTURE_BINDING` usage;
//! 5. anything else -> `WrongBindingType` with upstream's
//!    `"SampledTexture, ReadonlyStorageTexture or WriteonlyStorageTexture"`
//!    expectation string.
//!
//! Buffer checks delegate to [`crate::binding::validate_buffer_binding`], which
//! already mirrors the exact `create_buffer_binding` order: offset alignment,
//! required usage, explicit zero size, range resolution, storage effective-size
//! alignment, size limit, `min_binding_size`. Only a successful validation
//! produces dynamic binding data or a late size, so the observable result is
//! the same as upstream (which pushes dynamic info just before the min-size
//! check but then returns `Err` on failure anyway).
//!
//! # Deviations and omissions
//!
//! Omitted (host/device state, not validatable from pure metadata):
//!
//! * `check_is_valid` / `layout.same_device` / `layout.check_is_valid` and all
//!   other device/resource validity, destroyed-resource and same-device checks
//!   (`Device`, `DestroyedResource`, `InvalidResource`);
//! * bind-group layout validation itself. Upstream assumes a valid layout;
//!   this module does too: layout entries are expected to have unique
//!   `binding` indices and to have passed
//!   [`crate::bind_group::validate_bind_group_layout`]. In particular, storage
//!   texture `access` vs `format_features` legality (and the feature gates for
//!   binding arrays) are checked when the layout is created, not when the bind
//!   group is created. Access is still processed here as upstream does:
//!   `texture_use_parameters` matches it and the resolved
//!   [`TextureBindingUse`] is reported in [`BindGroupEntryInfo::texture_uses`];
//!   `check_array_binding` still consults
//!   `Features::PARTIALLY_BOUND_BINDING_ARRAY` for length mismatches;
//! * texture view validity (`TextureView::check_valid`/same-device and all
//!   `create_view_inner` rules) and texture validity. [`TextureViewResource`]
//!   is expected to describe an already-validated view; mip counts, swizzle and
//!   `texture_binding_view_dimension` are extra metadata used for the bind
//!   group checks that read them;
//! * HAL bind-group creation (`hal::BindGroupDescriptor`), resource indexes,
//!   `BindGroupStates`/usage tracking (`used`), buffer/texture initialization
//!   tracker actions and `used.optimize()`;
//! * `layout.late_sized_bindings` vs shader requirements (a pipeline-layout
//!   concern) and the `assert_eq!(offset % COPY_BUFFER_ALIGNMENT, 0)` invariant;
//! * external-texture creation itself. A `BindingResource::ExternalTexture`
//!   represents an already-created external texture; upstream's
//!   `create_external_texture_binding` validates only the declaration kind
//!   before reading its planes/params (which are creation-time invariants), so
//!   only that kind check is ported. A `TextureView` bound to an
//!   `ExternalTexture` declaration does run the full
//!   `create_external_texture_binding_from_view` / `texture_use_parameters`
//!   checks above;
//! * labels, error-scope handling and HAL error mapping.
//!
//! Port-only choices:
//!
//! * **Resource identifiers** in errors are replaced by plain values (binding
//!   indices, sizes, offsets, formats), matching the crate's existing style.
//!   `MissingBufferUsage` and `MissingTextureUsage` carry
//!   `required`/`provided` usage sets.
//! * **`Some(0)` array counts**: `BindGroupLayoutEntry::count` is `Option<u32>`
//!   (upstream `Option<NonZeroU32>`), so `Some(0)` is representable. It acts as
//!   "an array is declared": an empty array gives
//!   [`CreateBindGroupError::BindingArrayZeroLength`], a non-empty array gives
//!   [`CreateBindGroupError::BindingArrayPartialLengthMismatch`]; a non-array
//!   resource still gives `SingleBindingExpected` only when `count` is `None`.
//!   Upstream cannot represent `Some(0)`, so these cases are port-only.
//! * **`float32_filterable`**: `Features::FLOAT32_FILTERABLE` is not present in
//!   this crate's `Features` bitset. [`BindGroupValidationContext`] carries a
//!   boolean standing in for it; `texture_sample_type` uses it for
//!   `R32Float`/`Rg32Float`/`Rgba32Float` exactly as upstream's
//!   `TextureFormat::sample_type` does, and `false` matches a device without
//!   the feature;
//! * **`format_features`** lives on the context instead of per view because
//!   [`TextureViewResource`] follows the task's requested minimal metadata
//!   shape. It is consulted only for the `TextureFormatFeatureFlags::FILTERABLE`
//!   override when a filterable `Float` declaration is paired with an
//!   inherently unfilterable float format. A layout entry with a storage
//!   format whose access needs format features is already rejected at layout
//!   time. For a bind group mixing texture formats use
//!   [`validate_bind_group_entry`] per entry with the matching context if the
//!   `FILTERABLE` flag differs between those formats;
//! * **`downlevel`** is carried on the context for symmetry with the crate's
//!   other validation contexts; upstream `create_bind_group_inner` reads no
//!   downlevel flags, so it is never consulted;
//! * **`TextureViewResource` extra fields**: `mip_level_count`, `swizzle` and
//!   `texture_binding_view_dimension` are needed for the storage-texture and
//!   external-texture checks. [`TextureViewResource::new`] defaults them to
//!   one mip, the identity swizzle and `None`;
//! * **`BindGroupEntryInfo` / `TextureBindingUse`** are port-only observation
//!   types: they expose what upstream computes internally (the equivalent of
//!   `hal::BindGroupEntry`'s count and the internal texture use that feeds the
//!   tracker), so callers and tests can inspect resolved sizes and storage
//!   access mapping without a HAL;
//! * **late sizes for buffer arrays**: upstream keys `late_sizes_by_binding` by
//!   binding index and inserts once per bound array element, so the last
//!   element's effective size wins. This module reproduces that behaviour
//!   literally ([`BindGroupEntryInfo::late_sized_buffer_size`] is overwritten
//!   per element, and the result has one late-sized entry per late layout
//!   entry);
//! * **defensive view-aspect error**: upstream calls `sample_type(...).unwrap()`
//!   after having rejected both depth+stencil aspects and after view creation
//!   rejected multi-planar `All` views. This module returns
//!   [`CreateBindGroupError::InvalidTextureViewAspect`] instead of panicking
//!   if a [`TextureViewResource`] carries an aspect set that has no single
//!   sample type (only possible for malformed metadata that view validation
//!   would have rejected);
//! * **`min_binding_size: Some(0)`** is treated as a present, trivially
//!   satisfied minimum and therefore does *not* produce a late-sized binding
//!   (upstream's `NonZeroU64` cannot represent zero). This matches
//!   `crate::binding::validate_buffer_binding`.

use crate::bind_group::{
    validate_dynamic_bindings, BindError, BindGroupDynamicBindingData, BindGroupLayoutEntry,
    BindingType, SamplerBindingType, StorageTextureAccess, TextureSampleType,
};
use crate::binding::{validate_buffer_binding, CreateBindGroupError as BufferBindingError};
use crate::extent::TextureViewDimension;
use crate::flags::{
    BufferUsages, DownlevelFlags, Features, TextureFormatFeatureFlags, TextureUsages,
};
use crate::format::{TextureFormat, TextureFormatFeatures};
use crate::limits::Limits;
use crate::view::{FormatAspects, TextureComponentSwizzle, TextureViewInfo};

// ---------------------------------------------------------------------------
// Resource metadata
// ---------------------------------------------------------------------------

/// The host-independent metadata of a bindable buffer.
///
/// Mirrors the buffer fields `create_buffer_binding` reads: its size and its
/// public usage flags. Validity and ownership are host state and omitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferResource {
    /// Size of the buffer in bytes.
    pub size: u64,
    /// Usage flags the buffer was created with.
    pub usage: BufferUsages,
}

impl BufferResource {
    /// Create buffer metadata from its size and usage flags.
    pub fn new(size: u64, usage: BufferUsages) -> Self {
        Self { size, usage }
    }
}

/// A buffer plus the range bound to one bind-group entry.
///
/// Mirrors `wgpu_core::binding_model::BufferBinding` without the `Arc<Buffer>`:
/// `size: None` means "from `offset` to the end of the buffer", while
/// `Some(0)` is representable and rejected as `BindingZeroSize`, as in
/// upstream core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferBinding {
    /// The buffer being bound.
    pub buffer: BufferResource,
    /// Offset in bytes of the start of the binding.
    pub offset: u64,
    /// Explicit binding size in bytes, or `None` for "the rest of the buffer".
    pub size: Option<u64>,
}

impl BufferBinding {
    /// Create a buffer binding from its resource, offset and optional size.
    pub fn new(buffer: BufferResource, offset: u64, size: Option<u64>) -> Self {
        Self {
            buffer,
            offset,
            size,
        }
    }
}

/// The host-independent metadata of a bindable sampler.
///
/// The only sampler fields `create_sampler_binding` reads are `filtering` and
/// `comparison`; address modes and LOD parameters are sampler-descriptor
/// validation concerns (`crate::sampler`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerResource {
    /// Whether the sampler uses a filtering filter mode.
    pub filtering: bool,
    /// Whether the sampler is a comparison sampler.
    pub comparison: bool,
}

impl SamplerResource {
    /// Create sampler metadata from its filtering and comparison flags.
    pub fn new(filtering: bool, comparison: bool) -> Self {
        Self {
            filtering,
            comparison,
        }
    }
}

/// The host-independent metadata of a bindable texture view.
///
/// Upstream `texture_use_parameters` reads the view's resolved format,
/// dimension, sample count, aspects, usage, mip count, swizzle and its
/// parent's `texture_binding_view_dimension`. All of these are plain values
/// available from a validated view (see [`TextureViewInfo`]).
///
/// The five fields named by the task come first; the remaining three are
/// optional metadata that [`TextureViewResource::new`] defaults sensibly
/// (one mip, identity swizzle, no texture-level binding-view-dimension
/// constraint). Set them explicitly when binding a view whose descriptor or
/// texture carries a non-default value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureViewResource {
    /// Resolved format of the view.
    pub format: TextureFormat,
    /// Resolved view dimension.
    pub dimension: TextureViewDimension,
    /// Sample count of the parent texture.
    pub sample_count: u32,
    /// Resolved aspect bits of the view (`FormatAspects::DEPTH_STENCIL` is
    /// rejected by [`CreateBindGroupError::DepthStencilAspect`]).
    pub aspects: FormatAspects,
    /// Resolved usage flags of the view (a subset of the texture's usages).
    pub usage: TextureUsages,
    /// Number of mip levels selected by the view. Defaults to 1.
    pub mip_level_count: u32,
    /// Component swizzle of the view. Defaults to the identity swizzle.
    pub swizzle: TextureComponentSwizzle,
    /// The parent texture's `texture_binding_view_dimension`, if specified.
    ///
    /// When `Some`, it must equal [`TextureViewResource::dimension`] for
    /// sampled and storage textures. The external-texture branch does not
    /// consult it (upstream behaviour).
    pub texture_binding_view_dimension: Option<TextureViewDimension>,
}

impl TextureViewResource {
    /// Create texture-view metadata with defaults for the optional fields.
    ///
    /// `mip_level_count` defaults to 1, `swizzle` to the identity swizzle and
    /// `texture_binding_view_dimension` to `None`.
    pub fn new(
        format: TextureFormat,
        dimension: TextureViewDimension,
        sample_count: u32,
        aspects: FormatAspects,
        usage: TextureUsages,
    ) -> Self {
        Self {
            format,
            dimension,
            sample_count,
            aspects,
            usage,
            mip_level_count: 1,
            swizzle: TextureComponentSwizzle::default(),
            texture_binding_view_dimension: None,
        }
    }

    /// Build metadata from a view validated by [`crate::view::validate_texture_view`].
    ///
    /// [`TextureViewInfo`] does not carry the descriptor's swizzle or the
    /// parent texture's `texture_binding_view_dimension`, so those remain at
    /// their defaults (identity / `None`). Set
    /// [`TextureViewResource::swizzle`] or
    /// [`TextureViewResource::texture_binding_view_dimension`] afterwards when
    /// the descriptor has a non-identity swizzle or the texture declares a
    /// binding view dimension.
    pub fn from_view_info(info: &TextureViewInfo) -> Self {
        let mut view = Self::new(
            info.format,
            info.dimension,
            info.sample_count,
            info.aspects,
            info.usage,
        );
        view.mip_level_count = info.mip_level_count;
        view
    }
}

/// The host-independent metadata of a bindable acceleration structure.
///
/// `create_tlas_binding` only reads the `ALLOW_RAY_HIT_VERTEX_RETURN` flag, so
/// that is the only field needed here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccelerationStructureResource {
    /// Whether the TLAS has `AccelerationStructureFlags::ALLOW_RAY_HIT_VERTEX_RETURN`.
    pub allow_ray_hit_vertex_return: bool,
}

impl AccelerationStructureResource {
    /// Create TLAS metadata from its vertex-return flag.
    pub fn new(allow_ray_hit_vertex_return: bool) -> Self {
        Self {
            allow_ray_hit_vertex_return,
        }
    }
}

/// Marker metadata for an already-created external texture.
///
/// Upstream's `create_external_texture_binding` does not inspect the external
/// texture's planes or parameters when creating a bind group: those were
/// validated when the external texture was created. It only checks that the
/// layout declaration is `BindingType::ExternalTexture`. A unit metadata type
/// is therefore all the pure port needs for this resource kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExternalTextureResource;

impl ExternalTextureResource {
    /// Create the (empty) external-texture metadata.
    pub fn new() -> Self {
        Self
    }
}

/// A bindable resource, mirroring `wgpu_core::binding_model::BindingResource`.
///
/// Arrays own a `Vec` rather than a `Cow` slice; the pre-built
/// `ExternalTexture` variant carries no data (see
/// [`ExternalTextureResource`]). Which declaration a resource may bind to is
/// checked by [`validate_bind_group`] / [`validate_bind_group_entry`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BindingResource {
    /// A single buffer binding.
    Buffer(BufferBinding),
    /// A buffer binding array.
    BufferArray(Vec<BufferBinding>),
    /// A single sampler.
    Sampler(SamplerResource),
    /// A sampler array.
    SamplerArray(Vec<SamplerResource>),
    /// A single texture view.
    TextureView(TextureViewResource),
    /// A texture view array.
    TextureViewArray(Vec<TextureViewResource>),
    /// A single acceleration structure.
    AccelerationStructure(AccelerationStructureResource),
    /// An acceleration-structure array.
    AccelerationStructureArray(Vec<AccelerationStructureResource>),
    /// An already-created external texture.
    ExternalTexture(ExternalTextureResource),
}

/// One bind-group descriptor entry: a binding index and the resource to bind.
///
/// Mirrors `wgpu_core::binding_model::BindGroupEntry` without the lifetime
/// and `Arc` payloads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindGroupEntry {
    /// Layout binding index this entry binds to.
    pub binding: u32,
    /// The resource to bind.
    pub resource: BindingResource,
}

impl BindGroupEntry {
    /// Create a bind-group entry.
    pub fn new(binding: u32, resource: BindingResource) -> Self {
        Self { binding, resource }
    }
}

// ---------------------------------------------------------------------------
// Validation context
// ---------------------------------------------------------------------------

/// Device capabilities and per-format data consulted during bind-group
/// resource validation.
///
/// `limits` drives buffer alignment/ranges and dynamic-offset validation;
/// `features` is read by `check_array_binding` for
/// `PARTIALLY_BOUND_BINDING_ARRAY`; `format_features` is the resolved format
/// features of the texture format under validation (only its `FILTERABLE` flag
/// is read, for the adapter-specific filterable-float exception);
/// `float32_filterable` stands in for `Features::FLOAT32_FILTERABLE`, which
/// has no bit in this crate's `Features`; `downlevel` is never read by upstream
/// `create_bind_group_inner` and is kept for context symmetry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindGroupValidationContext {
    /// Device limits.
    pub limits: Limits,
    /// Enabled device features.
    pub features: Features,
    /// Supported downlevel flags (unused by this validation slice).
    pub downlevel: DownlevelFlags,
    /// Resolved features of the texture format under validation.
    ///
    /// See the module documentation: for bind groups mixing texture formats
    /// that differ in `FILTERABLE`, validate entries separately with
    /// [`validate_bind_group_entry`] and a matching context.
    pub format_features: TextureFormatFeatures,
    /// Whether `FLOAT32_FILTERABLE` is enabled (port-local stand-in for the
    /// missing `Features::FLOAT32_FILTERABLE` bit).
    pub float32_filterable: bool,
}

// ---------------------------------------------------------------------------
// Resolved per-entry data
// ---------------------------------------------------------------------------

/// The resolved internal use of a texture-view binding.
///
/// Mirrors the subset of upstream `wgpu::TextureUses` that
/// `texture_use_parameters` returns. The tracker and HAL are out of scope, but
/// exposing the resolved use keeps the `StorageTextureAccess` mapping (which is
/// the only way `access` affects bind-group creation) observable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureBindingUse {
    /// `TextureUses::RESOURCE` for a sampled or external texture.
    Sampled,
    /// `TextureUses::RESOURCE | TextureUses::DEPTH_SAMPLED`.
    SampledDepth,
    /// `TextureUses::RESOURCE | TextureUses::STENCIL_SAMPLED`.
    SampledStencil,
    /// `TextureUses::STORAGE_READ_ONLY`.
    StorageReadOnly,
    /// `TextureUses::STORAGE_WRITE_ONLY`.
    StorageWriteOnly,
    /// `TextureUses::STORAGE_READ_WRITE`.
    StorageReadWrite,
    /// `TextureUses::STORAGE_ATOMIC`.
    StorageAtomic,
}

/// Host-independent result of validating one bind-group entry.
///
/// This is a port-only observation record: it collects the values upstream's
/// `create_bind_group_inner` computes while filling its HAL descriptor and
/// tracker (`hal::BindGroupEntry::count`, dynamic binding info, resolved
/// buffer sizes, internal texture uses and late-sized binding sizes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindGroupEntryInfo {
    /// Binding index of the entry.
    pub binding: u32,
    /// Number of resources in the binding: `1` for single resources, the array
    /// length for array resources (upstream's `hal::BindGroupEntry::count`).
    /// For partially-bound arrays this is the number of provided elements,
    /// not the declared `count`.
    pub count: usize,
    /// Dynamic-binding records created by this entry, in element order.
    ///
    /// One per dynamically offset buffer (for a `BufferArray`, one per
    /// element). Empty for non-dynamic bindings.
    pub dynamic_binding_info: Vec<BindGroupDynamicBindingData>,
    /// Effective binding sizes of the bound buffers, in element order. Empty
    /// for non-buffer resources.
    pub buffer_sizes: Vec<u64>,
    /// Internal texture uses resolved for the bound texture views, in element
    /// order. Empty for non-texture resources and for the pre-built
    /// `ExternalTexture` resource (whose planes are not part of the pure
    /// metadata).
    pub texture_uses: Vec<TextureBindingUse>,
    /// Effective size recorded for a late-sized buffer binding
    /// (`BindingType::Buffer { min_binding_size: None, .. }`).
    ///
    /// For a buffer array upstream inserts one map entry per element under the
    /// same binding index, so the last element's size wins; this field is
    /// overwritten in element order accordingly.
    pub late_sized_buffer_size: Option<u64>,
}

/// One late-sized buffer binding, in layout `late_sized_bindings` order.
///
/// Upstream's `BindGroup` stores `late_buffer_binding_sizes` as a plain
/// `Vec<BufferSize>` parallel to `layout.late_sized_bindings` (binding indices
/// sorted ascending). This struct keeps the binding index next to the size so
/// the result is self-describing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LateSizedBufferBinding {
    /// Binding index of the late-sized layout entry.
    pub binding: u32,
    /// Bound size resolved from the bound buffer.
    pub size: u64,
}

/// The host-independent result of [`validate_bind_group`].
///
/// It mirrors the pure data `create_bind_group_inner` stores in a `BindGroup`
/// (dynamic binding info and late-sized binding sizes) and additionally
/// exposes per-entry resolved data in [`BindGroupResourceValidation::entries`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BindGroupResourceValidation {
    /// Validated entries, sorted by ascending `binding` (upstream sorts
    /// `hal_entries` the same way before duplicate detection).
    pub entries: Vec<BindGroupEntryInfo>,
    /// Dynamic-binding data, stably sorted by `binding_idx`.
    pub dynamic_binding_info: Vec<BindGroupDynamicBindingData>,
    /// Effective sizes of late-sized buffer bindings, in ascending layout
    /// `binding` order (upstream `layout.late_sized_bindings`).
    pub late_sized_bindings: Vec<LateSizedBufferBinding>,
}

impl BindGroupResourceValidation {
    /// Validate dynamic offsets against the dynamic bindings found in this
    /// bind group.
    ///
    /// Forwards to [`crate::bind_group::validate_dynamic_bindings`] with the
    /// sorted `dynamic_binding_info`, preserving its checks and order: offset
    /// count mismatch, then per binding (in increasing binding order) the
    /// alignment check and the maximum-offset bound check. `group` is echoed
    /// in [`BindError`].
    pub fn validate_dynamic_offsets(
        &self,
        group: u32,
        offsets: &[u32],
        limits: &Limits,
    ) -> Result<(), BindError> {
        validate_dynamic_bindings(group, offsets, &self.dynamic_binding_info, limits)
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// An error from bind-group resource validation.
///
/// Mirrors `wgpu_core::binding_model::CreateBindGroupError`, with the
/// binding-level variants of [`crate::binding::CreateBindGroupError`] folded
/// in (upstream reaches those through `BindingError`/`MissingBufferUsage`).
/// Upstream's `Device`, `DestroyedResource`, `BindingError`, and
/// `ResourceUsageCompatibility` wrappers are omitted because the host state
/// they report is not part of the pure metadata model. Resource identifiers
/// are replaced by plain values (see the module documentation).
///
/// [`CreateBindGroupError::InvalidTextureViewAspect`] is a documented
/// defensive port-only variant; every other variant corresponds to upstream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CreateBindGroupError {
    /// The buffer lacks the usage required by its binding type.
    MissingBufferUsage {
        /// `UNIFORM` or `STORAGE`, depending on the buffer binding type.
        required: BufferUsages,
        /// The buffer's full usage set.
        provided: BufferUsages,
    },
    /// The texture view lacks the usage required by its binding type.
    MissingTextureUsage {
        /// `TEXTURE_BINDING` for sampled/storage/external texture bindings.
        required: TextureUsages,
        /// The view's full usage set.
        provided: TextureUsages,
    },
    /// The binding offset is not aligned to the applicable
    /// `min_*_buffer_offset_alignment`.
    UnalignedBufferOffset {
        /// Requested offset.
        offset: u64,
        /// Name of the limit supplying the alignment.
        limit_name: &'static str,
        /// Required alignment.
        alignment: u32,
    },
    /// An explicit binding size of zero was requested.
    BindingZeroSize,
    /// The requested buffer range overflows or extends past the buffer.
    BindingRangeTooLarge {
        /// Requested offset.
        offset: u64,
        /// Requested binding size.
        binding_size: u64,
        /// Full buffer size.
        buffer_size: u64,
    },
    /// The binding offset equals the buffer size (default size, zero remaining).
    BindingOffsetEqualsSize {
        /// Requested offset.
        offset: u64,
        /// Full buffer size.
        buffer_size: u64,
    },
    /// The binding offset is greater than the buffer size.
    BindingOffsetTooLarge {
        /// Requested offset.
        offset: u64,
        /// Full buffer size.
        buffer_size: u64,
    },
    /// A storage binding's effective size is not a multiple of
    /// `STORAGE_BINDING_SIZE_ALIGNMENT` (4).
    UnalignedEffectiveBufferBindingSizeForStorage {
        /// Effective binding size.
        size: u64,
        /// Required alignment (4).
        alignment: u32,
    },
    /// The effective binding size exceeds the `max_*_buffer_binding_size`
    /// limit.
    BufferRangeTooLarge {
        /// Binding index.
        binding: u32,
        /// Effective binding size.
        given: u64,
        /// Applicable limit.
        limit: u64,
    },
    /// The effective binding size is smaller than `min_binding_size`.
    BindingSizeTooSmall {
        /// Effective binding size.
        actual: u64,
        /// Declared minimum.
        min: u64,
    },
    /// Descriptor entry count differs from layout entry count.
    BindingsNumMismatch {
        /// Number of entries in the descriptor.
        actual: usize,
        /// Number of entries in the layout.
        expected: usize,
    },
    /// Two descriptor entries use the same binding index.
    ///
    /// Reported only after every entry has passed its own validation.
    DuplicateBinding(u32),
    /// No layout entry declares the descriptor entry's binding index.
    MissingBindingDeclaration(u32),
    /// The resource kind is incompatible with the layout declaration.
    WrongBindingType {
        /// Binding index.
        binding: u32,
        /// The layout declaration's type.
        actual: BindingType,
        /// Upstream's human-readable expectation string.
        expected: &'static str,
    },
    /// The layout's multisample flag does not match the view's sample count.
    InvalidTextureMultisample {
        /// Binding index.
        binding: u32,
        /// Whether the layout declaration is multisampled.
        layout_multisampled: bool,
        /// Sample count of the view.
        view_samples: u32,
    },
    /// The layout's sample type is incompatible with the view's format/aspect.
    InvalidTextureSampleType {
        /// Binding index.
        binding: u32,
        /// Sample type declared by the layout.
        layout_sample_type: TextureSampleType,
        /// Format of the view.
        view_format: TextureFormat,
        /// Sample type the view's format/aspect provides.
        view_sample_type: TextureSampleType,
    },
    /// The layout's view dimension differs from the view's dimension.
    InvalidTextureDimension {
        /// Binding index.
        binding: u32,
        /// Dimension declared by the layout.
        layout_dimension: TextureViewDimension,
        /// Dimension of the view.
        view_dimension: TextureViewDimension,
    },
    /// The view's dimension differs from its parent texture's
    /// `texture_binding_view_dimension`.
    InvalidTextureBindingViewDimension {
        /// Binding index.
        binding: u32,
        /// Dimension of the view.
        view_dimension: TextureViewDimension,
        /// Dimension declared on the parent texture.
        texture_binding_view_dimension: TextureViewDimension,
    },
    /// The layout's storage texture format differs from the view's format.
    InvalidStorageTextureFormat {
        /// Binding index.
        binding: u32,
        /// Format declared by the layout.
        layout_format: TextureFormat,
        /// Format of the view.
        view_format: TextureFormat,
    },
    /// A storage texture view selects more than one mip level.
    InvalidStorageTextureMipLevelCount {
        /// Binding index.
        binding: u32,
        /// Number of mip levels selected by the view.
        mip_level_count: u32,
    },
    /// A storage texture view has a non-identity component swizzle.
    InvalidStorageTextureSwizzle {
        /// The offending swizzle.
        swizzle: TextureComponentSwizzle,
    },
    /// An external-texture view selects more than one mip level.
    InvalidExternalTextureMipLevelCount {
        /// Binding index.
        binding: u32,
        /// Number of mip levels selected by the view.
        mip_level_count: u32,
    },
    /// An external-texture view has an unsupported format.
    InvalidExternalTextureFormat {
        /// Binding index.
        binding: u32,
        /// Format of the view.
        format: TextureFormat,
    },
    /// A sampler's comparison flag disagrees with the declaration.
    WrongSamplerComparison {
        /// Binding index.
        binding: u32,
        /// Comparison flag required by the layout declaration.
        layout_cmp: bool,
        /// Comparison flag of the bound sampler.
        sampler_cmp: bool,
    },
    /// A sampler's filtering flag disagrees with the declaration.
    WrongSamplerFiltering {
        /// Binding index.
        binding: u32,
        /// Filtering flag required by the layout declaration.
        layout_flt: bool,
        /// Filtering flag of the bound sampler.
        sampler_flt: bool,
    },
    /// A TLAS binding requires vertex-return support the TLAS does not have.
    MissingTLASVertexReturn {
        /// Binding index.
        binding: u32,
    },
    /// A bound texture view has both depth and stencil aspects enabled.
    DepthStencilAspect,
    /// An array declaration received more elements than its `count`.
    BindingArrayPartialLengthMismatch {
        /// Number of provided elements.
        actual: usize,
        /// Declared maximum (`count`).
        expected: usize,
    },
    /// An array declaration received fewer elements than its `count` and
    /// `PARTIALLY_BOUND_BINDING_ARRAY` is not enabled.
    BindingArrayLengthMismatch {
        /// Number of provided elements.
        actual: usize,
        /// Declared `count`.
        expected: usize,
    },
    /// An array binding provided zero elements.
    BindingArrayZeroLength,
    /// An array resource was bound to a declaration with `count: None`.
    SingleBindingExpected,
    /// A texture-view resource carries an aspect set with no single sample
    /// type (only possible for malformed metadata; upstream would panic in
    /// `sample_type(...).unwrap()`).
    InvalidTextureViewAspect {
        /// Binding index.
        binding: u32,
        /// Format of the view.
        format: TextureFormat,
        /// Aspect bits of the view.
        aspects: FormatAspects,
    },
}

// ---------------------------------------------------------------------------
// Sample type helper
// ---------------------------------------------------------------------------

/// The sample type a texture view's format and aspects provide.
///
/// Ports `wgpu_types::TextureFormat::sample_type(Some(aspect), features)` for
/// the resolved aspect set of a view. The `aspects` bitset determines the
/// effective aspect exactly as the view descriptor does:
///
/// * a combined depth-stencil format yields `Depth` for depth-only views,
///   `Uint` for stencil-only views and `None` when both aspects are selected
///   (`TextureAspect::All`);
/// * a multi-planar format (`NV12`/`P010`) yields
///   `Float { filterable: false }` for a single plane and `None` for both
///   planes (or no plane);
/// * every other format ignores the aspect bits, matching upstream, which
///   returns its fixed sample type for any aspect.
///
/// `float32_filterable` stands in for `Features::FLOAT32_FILTERABLE`: it
/// selects `Float { filterable: true }` for `R32Float`, `Rg32Float` and
/// `Rgba32Float`; when `false`, those formats produce
/// `Float { filterable: false }`.
///
/// Returns `None` only for the invalid/mixed aspect cases described above.
pub fn texture_sample_type(
    format: TextureFormat,
    aspects: FormatAspects,
    float32_filterable: bool,
) -> Option<TextureSampleType> {
    let float = TextureSampleType::Float { filterable: true };
    let unfilterable_float = TextureSampleType::Float { filterable: false };
    let float32_sample_type = TextureSampleType::Float {
        filterable: float32_filterable,
    };
    let depth = TextureSampleType::Depth;
    let uint = TextureSampleType::Uint;
    let sint = TextureSampleType::Sint;

    match format {
        TextureFormat::R8Unorm
        | TextureFormat::R8Snorm
        | TextureFormat::Rg8Unorm
        | TextureFormat::Rg8Snorm
        | TextureFormat::Rgba8Unorm
        | TextureFormat::Rgba8UnormSrgb
        | TextureFormat::Rgba8Snorm
        | TextureFormat::Bgra8Unorm
        | TextureFormat::Bgra8UnormSrgb
        | TextureFormat::R16Float
        | TextureFormat::Rg16Float
        | TextureFormat::Rgba16Float
        | TextureFormat::Rgb10a2Unorm
        | TextureFormat::Rg11b10Ufloat => Some(float),

        TextureFormat::R32Float | TextureFormat::Rg32Float | TextureFormat::Rgba32Float => {
            Some(float32_sample_type)
        }

        TextureFormat::R8Uint
        | TextureFormat::Rg8Uint
        | TextureFormat::Rgba8Uint
        | TextureFormat::R16Uint
        | TextureFormat::Rg16Uint
        | TextureFormat::Rgba16Uint
        | TextureFormat::R32Uint
        | TextureFormat::R64Uint
        | TextureFormat::Rg32Uint
        | TextureFormat::Rgba32Uint
        | TextureFormat::Rgb10a2Uint => Some(uint),

        TextureFormat::R8Sint
        | TextureFormat::Rg8Sint
        | TextureFormat::Rgba8Sint
        | TextureFormat::R16Sint
        | TextureFormat::Rg16Sint
        | TextureFormat::Rgba16Sint
        | TextureFormat::R32Sint
        | TextureFormat::Rg32Sint
        | TextureFormat::Rgba32Sint => Some(sint),

        TextureFormat::Stencil8 => Some(uint),
        TextureFormat::Depth16Unorm
        | TextureFormat::Depth24Plus
        | TextureFormat::Depth32Float => Some(depth),
        TextureFormat::Depth24PlusStencil8 | TextureFormat::Depth32FloatStencil8 => {
            let has_depth = aspects.contains(FormatAspects::DEPTH);
            let has_stencil = aspects.contains(FormatAspects::STENCIL);
            if has_depth && has_stencil {
                None
            } else if has_depth {
                Some(depth)
            } else if has_stencil {
                Some(uint)
            } else {
                None
            }
        }

        TextureFormat::NV12 | TextureFormat::P010 => {
            let has_plane0 = aspects.contains(FormatAspects::PLANE_0);
            let has_plane1 = aspects.contains(FormatAspects::PLANE_1);
            if has_plane0 && has_plane1 {
                None
            } else if has_plane0 || has_plane1 {
                Some(unfilterable_float)
            } else {
                None
            }
        }

        TextureFormat::R16Unorm
        | TextureFormat::R16Snorm
        | TextureFormat::Rg16Unorm
        | TextureFormat::Rg16Snorm
        | TextureFormat::Rgba16Unorm
        | TextureFormat::Rgba16Snorm => Some(float),

        TextureFormat::Rgb9e5Ufloat => Some(float),

        TextureFormat::Bc1RgbaUnorm
        | TextureFormat::Bc1RgbaUnormSrgb
        | TextureFormat::Bc2RgbaUnorm
        | TextureFormat::Bc2RgbaUnormSrgb
        | TextureFormat::Bc3RgbaUnorm
        | TextureFormat::Bc3RgbaUnormSrgb
        | TextureFormat::Bc4RUnorm
        | TextureFormat::Bc4RSnorm
        | TextureFormat::Bc5RgUnorm
        | TextureFormat::Bc5RgSnorm
        | TextureFormat::Bc6hRgbUfloat
        | TextureFormat::Bc6hRgbFloat
        | TextureFormat::Bc7RgbaUnorm
        | TextureFormat::Bc7RgbaUnormSrgb => Some(float),

        TextureFormat::Etc2Rgb8Unorm
        | TextureFormat::Etc2Rgb8UnormSrgb
        | TextureFormat::Etc2Rgb8A1Unorm
        | TextureFormat::Etc2Rgb8A1UnormSrgb
        | TextureFormat::Etc2Rgba8Unorm
        | TextureFormat::Etc2Rgba8UnormSrgb
        | TextureFormat::EacR11Unorm
        | TextureFormat::EacR11Snorm
        | TextureFormat::EacRg11Unorm
        | TextureFormat::EacRg11Snorm => Some(float),

        TextureFormat::Astc { .. } => Some(float),
    }
}

// ---------------------------------------------------------------------------
// Buffer error mapping
// ---------------------------------------------------------------------------

/// Lift a [`crate::binding::CreateBindGroupError`] into this module's unified
/// bind-group creation error.
fn map_buffer_binding_error(error: BufferBindingError) -> CreateBindGroupError {
    match error {
        BufferBindingError::MissingBufferUsage { required, provided } => {
            CreateBindGroupError::MissingBufferUsage { required, provided }
        }
        BufferBindingError::UnalignedBufferOffset {
            offset,
            limit_name,
            alignment,
        } => CreateBindGroupError::UnalignedBufferOffset {
            offset,
            limit_name,
            alignment,
        },
        BufferBindingError::BindingZeroSize => CreateBindGroupError::BindingZeroSize,
        BufferBindingError::BindingRangeTooLarge {
            offset,
            binding_size,
            buffer_size,
        } => CreateBindGroupError::BindingRangeTooLarge {
            offset,
            binding_size,
            buffer_size,
        },
        BufferBindingError::BindingOffsetEqualsSize {
            offset,
            buffer_size,
        } => CreateBindGroupError::BindingOffsetEqualsSize {
            offset,
            buffer_size,
        },
        BufferBindingError::BindingOffsetTooLarge {
            offset,
            buffer_size,
        } => CreateBindGroupError::BindingOffsetTooLarge {
            offset,
            buffer_size,
        },
        BufferBindingError::UnalignedEffectiveBufferBindingSizeForStorage {
            size,
            alignment,
        } => CreateBindGroupError::UnalignedEffectiveBufferBindingSizeForStorage {
            size,
            alignment,
        },
        BufferBindingError::BufferRangeTooLarge {
            binding,
            given,
            limit,
        } => CreateBindGroupError::BufferRangeTooLarge {
            binding,
            given,
            limit,
        },
        BufferBindingError::BindingSizeTooSmall { actual, min } => {
            CreateBindGroupError::BindingSizeTooSmall { actual, min }
        }
    }
}

// ---------------------------------------------------------------------------
// Array binding checks
// ---------------------------------------------------------------------------

/// Port of `Device::check_array_binding`.
///
/// Order:
///
/// 1. `count: None` -> [`CreateBindGroupError::SingleBindingExpected`];
/// 2. `count < num_bindings` ->
///    [`CreateBindGroupError::BindingArrayPartialLengthMismatch`];
/// 3. `count != num_bindings` without `PARTIALLY_BOUND_BINDING_ARRAY` ->
///    [`CreateBindGroupError::BindingArrayLengthMismatch`];
/// 4. `num_bindings == 0` -> [`CreateBindGroupError::BindingArrayZeroLength`].
///
/// Note that step 3 precedes step 4, so with the partial-binding feature
/// enabled a declared non-zero count with zero provided elements is
/// `BindingArrayZeroLength`, while without the feature it is a length
/// mismatch. `count == Some(0)` is a port-only representable value; see the
/// module documentation.
fn check_array_binding(
    features: Features,
    count: Option<u32>,
    num_bindings: usize,
) -> Result<(), CreateBindGroupError> {
    match count {
        Some(declared) => {
            let expected = declared as usize;
            if expected < num_bindings {
                return Err(CreateBindGroupError::BindingArrayPartialLengthMismatch {
                    actual: num_bindings,
                    expected,
                });
            }
            if expected != num_bindings
                && !features.contains(Features::PARTIALLY_BOUND_BINDING_ARRAY)
            {
                return Err(CreateBindGroupError::BindingArrayLengthMismatch {
                    actual: num_bindings,
                    expected,
                });
            }
            if num_bindings == 0 {
                return Err(CreateBindGroupError::BindingArrayZeroLength);
            }
            Ok(())
        }
        None => Err(CreateBindGroupError::SingleBindingExpected),
    }
}

// ---------------------------------------------------------------------------
// Per-resource element validation
// ---------------------------------------------------------------------------

fn validate_buffer_element(
    binding: u32,
    layout_entry: &BindGroupLayoutEntry,
    buffer_binding: &BufferBinding,
    ctx: &BindGroupValidationContext,
    info: &mut BindGroupEntryInfo,
) -> Result<(), CreateBindGroupError> {
    let (buffer_ty, has_dynamic_offset, min_binding_size) = match layout_entry.ty {
        BindingType::Buffer {
            ty,
            has_dynamic_offset,
            min_binding_size,
        } => (ty, has_dynamic_offset, min_binding_size),
        _ => {
            return Err(CreateBindGroupError::WrongBindingType {
                binding,
                actual: layout_entry.ty,
                expected: "UniformBuffer, StorageBuffer or ReadonlyStorageBuffer",
            });
        }
    };

    let bind_size = match validate_buffer_binding(
        buffer_binding.buffer.size,
        buffer_binding.buffer.usage,
        buffer_binding.offset,
        buffer_binding.size,
        buffer_ty,
        min_binding_size,
        &ctx.limits,
        binding,
    ) {
        Ok(size) => size,
        Err(error) => return Err(map_buffer_binding_error(error)),
    };

    info.buffer_sizes.push(bind_size);

    if has_dynamic_offset {
        // `validate_buffer_binding` already proved `offset + size <= buffer_size`
        // without overflow; keep checked arithmetic so a broken invariant can
        // never trap in the Rattle dialect.
        let bind_end = match buffer_binding.offset.checked_add(bind_size) {
            Some(end) => end,
            None => {
                return Err(CreateBindGroupError::BindingRangeTooLarge {
                    offset: buffer_binding.offset,
                    binding_size: bind_size,
                    buffer_size: buffer_binding.buffer.size,
                });
            }
        };
        let maximum_dynamic_offset = match buffer_binding.buffer.size.checked_sub(bind_end) {
            Some(maximum) => maximum,
            None => {
                return Err(CreateBindGroupError::BindingRangeTooLarge {
                    offset: buffer_binding.offset,
                    binding_size: bind_size,
                    buffer_size: buffer_binding.buffer.size,
                });
            }
        };
        info.dynamic_binding_info.push(BindGroupDynamicBindingData {
            binding_idx: binding,
            buffer_size: buffer_binding.buffer.size,
            binding_range_start: buffer_binding.offset,
            binding_range_end: bind_end,
            maximum_dynamic_offset,
            binding_type: buffer_ty,
        });
    }

    if min_binding_size.is_none() {
        // Upstream inserts into `late_sizes_by_binding`, keyed by binding, so
        // for a buffer array the last element's size wins.
        info.late_sized_buffer_size = Some(bind_size);
    }

    Ok(())
}

fn validate_sampler_element(
    binding: u32,
    layout_entry: &BindGroupLayoutEntry,
    sampler: &SamplerResource,
) -> Result<(), CreateBindGroupError> {
    match layout_entry.ty {
        BindingType::Sampler(sampler_ty) => {
            let (allowed_filtering, allowed_comparison) = match sampler_ty {
                SamplerBindingType::Filtering => (None, false),
                SamplerBindingType::NonFiltering => (Some(false), false),
                SamplerBindingType::Comparison => (None, true),
            };
            if let Some(allowed_filtering) = allowed_filtering {
                if allowed_filtering != sampler.filtering {
                    return Err(CreateBindGroupError::WrongSamplerFiltering {
                        binding,
                        layout_flt: allowed_filtering,
                        sampler_flt: sampler.filtering,
                    });
                }
            }
            if allowed_comparison != sampler.comparison {
                return Err(CreateBindGroupError::WrongSamplerComparison {
                    binding,
                    layout_cmp: allowed_comparison,
                    sampler_cmp: sampler.comparison,
                });
            }
            Ok(())
        }
        _ => Err(CreateBindGroupError::WrongBindingType {
            binding,
            actual: layout_entry.ty,
            expected: "Sampler",
        }),
    }
}

fn check_texture_usage(
    view: &TextureViewResource,
    required: TextureUsages,
) -> Result<(), CreateBindGroupError> {
    if view.usage.contains(required) {
        Ok(())
    } else {
        Err(CreateBindGroupError::MissingTextureUsage {
            required,
            provided: view.usage,
        })
    }
}

fn check_texture_binding_view_dimension(
    binding: u32,
    view: &TextureViewResource,
) -> Result<(), CreateBindGroupError> {
    match view.texture_binding_view_dimension {
        Some(texture_binding_view_dimension) => {
            if texture_binding_view_dimension != view.dimension {
                return Err(CreateBindGroupError::InvalidTextureBindingViewDimension {
                    binding,
                    view_dimension: view.dimension,
                    texture_binding_view_dimension,
                });
            }
            Ok(())
        }
        None => Ok(()),
    }
}

/// Port of `Device::texture_use_parameters`.
///
/// See the module documentation for the exact check order.
fn texture_use_parameters(
    binding: u32,
    layout_entry: &BindGroupLayoutEntry,
    view: &TextureViewResource,
    ctx: &BindGroupValidationContext,
) -> Result<TextureBindingUse, CreateBindGroupError> {
    if view.aspects.contains(FormatAspects::DEPTH_STENCIL) {
        return Err(CreateBindGroupError::DepthStencilAspect);
    }

    match layout_entry.ty {
        BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled,
        } => {
            if multisampled != (view.sample_count != 1) {
                return Err(CreateBindGroupError::InvalidTextureMultisample {
                    binding,
                    layout_multisampled: multisampled,
                    view_samples: view.sample_count,
                });
            }

            let compatible_sample_type =
                match texture_sample_type(view.format, view.aspects, ctx.float32_filterable) {
                    Some(sample_type) => sample_type,
                    None => {
                        return Err(CreateBindGroupError::InvalidTextureViewAspect {
                            binding,
                            format: view.format,
                            aspects: view.aspects,
                        });
                    }
                };

            let compatible = match (sample_type, compatible_sample_type) {
                (TextureSampleType::Uint, TextureSampleType::Uint)
                | (TextureSampleType::Sint, TextureSampleType::Sint)
                | (TextureSampleType::Depth, TextureSampleType::Depth)
                | (TextureSampleType::Float { filterable: false }, TextureSampleType::Float { .. })
                | (TextureSampleType::Float { filterable: true }, TextureSampleType::Float { filterable: true })
                | (TextureSampleType::Float { filterable: false }, TextureSampleType::Depth) => true,
                (TextureSampleType::Float { filterable: true }, TextureSampleType::Float { .. })
                    if ctx
                        .format_features
                        .flags
                        .contains(TextureFormatFeatureFlags::FILTERABLE) =>
                {
                    true
                }
                _ => false,
            };

            if !compatible {
                return Err(CreateBindGroupError::InvalidTextureSampleType {
                    binding,
                    layout_sample_type: sample_type,
                    view_format: view.format,
                    view_sample_type: compatible_sample_type,
                });
            }

            if view_dimension != view.dimension {
                return Err(CreateBindGroupError::InvalidTextureDimension {
                    binding,
                    layout_dimension: view_dimension,
                    view_dimension: view.dimension,
                });
            }

            check_texture_binding_view_dimension(binding, view)?;

            check_texture_usage(view, TextureUsages::TEXTURE_BINDING)?;

            if view.aspects == FormatAspects::DEPTH {
                return Ok(TextureBindingUse::SampledDepth);
            }
            if view.aspects == FormatAspects::STENCIL {
                return Ok(TextureBindingUse::SampledStencil);
            }
            Ok(TextureBindingUse::Sampled)
        }
        BindingType::StorageTexture {
            access,
            format,
            view_dimension,
        } => {
            if format != view.format {
                return Err(CreateBindGroupError::InvalidStorageTextureFormat {
                    binding,
                    layout_format: format,
                    view_format: view.format,
                });
            }
            if view_dimension != view.dimension {
                return Err(CreateBindGroupError::InvalidTextureDimension {
                    binding,
                    layout_dimension: view_dimension,
                    view_dimension: view.dimension,
                });
            }

            check_texture_binding_view_dimension(binding, view)?;

            if view.mip_level_count != 1 {
                return Err(CreateBindGroupError::InvalidStorageTextureMipLevelCount {
                    binding,
                    mip_level_count: view.mip_level_count,
                });
            }

            if !view.swizzle.is_identity() {
                return Err(CreateBindGroupError::InvalidStorageTextureSwizzle {
                    swizzle: view.swizzle,
                });
            }

            check_texture_usage(view, TextureUsages::STORAGE_BINDING)?;

            Ok(match access {
                StorageTextureAccess::ReadOnly => TextureBindingUse::StorageReadOnly,
                StorageTextureAccess::WriteOnly => TextureBindingUse::StorageWriteOnly,
                StorageTextureAccess::ReadWrite => TextureBindingUse::StorageReadWrite,
                StorageTextureAccess::Atomic => TextureBindingUse::StorageAtomic,
            })
        }
        BindingType::ExternalTexture => {
            if view.dimension != TextureViewDimension::D2 {
                return Err(CreateBindGroupError::InvalidTextureDimension {
                    binding,
                    layout_dimension: TextureViewDimension::D2,
                    view_dimension: view.dimension,
                });
            }

            if view.mip_level_count != 1 {
                return Err(CreateBindGroupError::InvalidExternalTextureMipLevelCount {
                    binding,
                    mip_level_count: view.mip_level_count,
                });
            }

            if view.format != TextureFormat::Rgba8Unorm
                && view.format != TextureFormat::Bgra8Unorm
                && view.format != TextureFormat::Rgba16Float
            {
                return Err(CreateBindGroupError::InvalidExternalTextureFormat {
                    binding,
                    format: view.format,
                });
            }

            if view.sample_count != 1 {
                return Err(CreateBindGroupError::InvalidTextureMultisample {
                    binding,
                    layout_multisampled: false,
                    view_samples: view.sample_count,
                });
            }

            check_texture_usage(view, TextureUsages::TEXTURE_BINDING)?;

            Ok(TextureBindingUse::Sampled)
        }
        _ => Err(CreateBindGroupError::WrongBindingType {
            binding,
            actual: layout_entry.ty,
            expected: "SampledTexture, ReadonlyStorageTexture or WriteonlyStorageTexture",
        }),
    }
}

fn validate_texture_element(
    binding: u32,
    layout_entry: &BindGroupLayoutEntry,
    view: &TextureViewResource,
    ctx: &BindGroupValidationContext,
    info: &mut BindGroupEntryInfo,
) -> Result<(), CreateBindGroupError> {
    let texture_use = texture_use_parameters(binding, layout_entry, view, ctx)?;
    info.texture_uses.push(texture_use);
    Ok(())
}

fn validate_acceleration_structure_element(
    binding: u32,
    layout_entry: &BindGroupLayoutEntry,
    tlas: &AccelerationStructureResource,
) -> Result<(), CreateBindGroupError> {
    match layout_entry.ty {
        BindingType::AccelerationStructure { vertex_return } => {
            if vertex_return && !tlas.allow_ray_hit_vertex_return {
                return Err(CreateBindGroupError::MissingTLASVertexReturn { binding });
            }
            Ok(())
        }
        _ => Err(CreateBindGroupError::WrongBindingType {
            binding,
            actual: layout_entry.ty,
            expected: "Tlas",
        }),
    }
}

fn validate_external_texture_element(
    binding: u32,
    layout_entry: &BindGroupLayoutEntry,
) -> Result<(), CreateBindGroupError> {
    match layout_entry.ty {
        BindingType::ExternalTexture => Ok(()),
        _ => Err(CreateBindGroupError::WrongBindingType {
            binding,
            actual: layout_entry.ty,
            expected: "ExternalTexture",
        }),
    }
}

// ---------------------------------------------------------------------------
// Entry-level validation
// ---------------------------------------------------------------------------

/// Validate one bind-group entry against its layout declaration.
///
/// This is the pure equivalent of the resource dispatch in
/// `create_bind_group_inner` plus the per-resource helpers: it performs the
/// array checks and the buffer/sampler/texture/TLAS/external checks for
/// `entry`, using `layout_entry` as the resolved declaration for
/// `entry.binding`. It does not check that the declaration exists in a layout,
/// nor duplicate binding indices; use [`validate_bind_group`] for those
/// whole-bind-group rules.
///
/// `layout_entry.binding` is not compared with `entry.binding`: callers pass
/// the declaration found for `entry.binding`, exactly as upstream's dispatch
/// does. All error payloads use `entry.binding`.
///
/// On success, returns the resolved count, buffer sizes, dynamic binding
/// records, texture uses and late-sized buffer size for this entry.
pub fn validate_bind_group_entry(
    layout_entry: &BindGroupLayoutEntry,
    entry: &BindGroupEntry,
    ctx: &BindGroupValidationContext,
) -> Result<BindGroupEntryInfo, CreateBindGroupError> {
    let binding = entry.binding;
    let mut info = BindGroupEntryInfo {
        binding,
        count: 0,
        dynamic_binding_info: Vec::new(),
        buffer_sizes: Vec::new(),
        texture_uses: Vec::new(),
        late_sized_buffer_size: None,
    };

    match &entry.resource {
        BindingResource::Buffer(buffer_binding) => {
            validate_buffer_element(binding, layout_entry, buffer_binding, ctx, &mut info)?;
            info.count = 1;
        }
        BindingResource::BufferArray(buffer_bindings) => {
            let num_bindings = buffer_bindings.len();
            check_array_binding(ctx.features, layout_entry.count, num_bindings)?;
            info.count = num_bindings;
            let mut i = 0;
            while i < num_bindings {
                validate_buffer_element(
                    binding,
                    layout_entry,
                    &buffer_bindings[i],
                    ctx,
                    &mut info,
                )?;
                i += 1;
            }
        }
        BindingResource::Sampler(sampler) => {
            validate_sampler_element(binding, layout_entry, sampler)?;
            info.count = 1;
        }
        BindingResource::SamplerArray(samplers) => {
            let num_bindings = samplers.len();
            check_array_binding(ctx.features, layout_entry.count, num_bindings)?;
            info.count = num_bindings;
            let mut i = 0;
            while i < num_bindings {
                validate_sampler_element(binding, layout_entry, &samplers[i])?;
                i += 1;
            }
        }
        BindingResource::TextureView(view) => {
            validate_texture_element(binding, layout_entry, view, ctx, &mut info)?;
            info.count = 1;
        }
        BindingResource::TextureViewArray(views) => {
            let num_bindings = views.len();
            check_array_binding(ctx.features, layout_entry.count, num_bindings)?;
            info.count = num_bindings;
            let mut i = 0;
            while i < num_bindings {
                validate_texture_element(binding, layout_entry, &views[i], ctx, &mut info)?;
                i += 1;
            }
        }
        BindingResource::AccelerationStructure(tlas) => {
            validate_acceleration_structure_element(binding, layout_entry, tlas)?;
            info.count = 1;
        }
        BindingResource::AccelerationStructureArray(tlas_array) => {
            let num_bindings = tlas_array.len();
            check_array_binding(ctx.features, layout_entry.count, num_bindings)?;
            info.count = num_bindings;
            let mut i = 0;
            while i < num_bindings {
                validate_acceleration_structure_element(binding, layout_entry, &tlas_array[i])?;
                i += 1;
            }
        }
        BindingResource::ExternalTexture(_external_texture) => {
            validate_external_texture_element(binding, layout_entry)?;
            info.count = 1;
        }
    }

    Ok(info)
}

// ---------------------------------------------------------------------------
// Whole bind-group validation
// ---------------------------------------------------------------------------

fn find_layout_entry(
    layout: &[BindGroupLayoutEntry],
    binding: u32,
) -> Option<&BindGroupLayoutEntry> {
    let mut i = 0;
    while i < layout.len() {
        if layout[i].binding == binding {
            return Some(&layout[i]);
        }
        i += 1;
    }
    None
}

/// Stable insertion sort of entry infos by `binding` (Rattle-friendly: no
/// closure-taking `sort_by_key`). Equal bindings keep descriptor order.
fn sorted_entry_infos_by_binding(infos: &[BindGroupEntryInfo]) -> Vec<BindGroupEntryInfo> {
    let mut order: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < infos.len() {
        order.push(i);
        i += 1;
    }
    let mut pass = 1;
    while pass < order.len() {
        let key_index = order[pass];
        let key_binding = infos[key_index].binding;
        let mut slot = pass;
        while slot > 0 && infos[order[slot - 1]].binding > key_binding {
            order[slot] = order[slot - 1];
            slot -= 1;
        }
        order[slot] = key_index;
        pass += 1;
    }
    let mut sorted: Vec<BindGroupEntryInfo> = Vec::new();
    let mut p = 0;
    while p < order.len() {
        sorted.push(infos[order[p]].clone());
        p += 1;
    }
    sorted
}

/// Stable insertion sort of dynamic binding records by `binding_idx`.
fn sort_dynamic_binding_info(info: &mut Vec<BindGroupDynamicBindingData>) {
    let mut pass = 1;
    while pass < info.len() {
        let key = info[pass];
        let mut slot = pass;
        while slot > 0 && info[slot - 1].binding_idx > key.binding_idx {
            info[slot] = info[slot - 1];
            slot -= 1;
        }
        info[slot] = key;
        pass += 1;
    }
}

/// Ascending layout indices by `binding` (stable insertion sort).
fn sorted_layout_indices(layout: &[BindGroupLayoutEntry]) -> Vec<usize> {
    let mut order: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < layout.len() {
        order.push(i);
        i += 1;
    }
    let mut pass = 1;
    while pass < order.len() {
        let key_index = order[pass];
        let key_binding = layout[key_index].binding;
        let mut slot = pass;
        while slot > 0 && layout[order[slot - 1]].binding > key_binding {
            order[slot] = order[slot - 1];
            slot -= 1;
        }
        order[slot] = key_index;
        pass += 1;
    }
    order
}

/// Validate a complete bind group descriptor against a bind-group layout.
///
/// `layout` is the list of layout declarations (upstream's
/// `layout.entries` map, here a slice: layout entries are expected to have
/// unique binding indices, as layout validation guarantees). `entries` are
/// the descriptor entries in descriptor order. See the module documentation
/// for the exact check order, omitted device/HAL/tracker work and deviations.
///
/// On success the returned [`BindGroupResourceValidation`] contains:
///
/// * `entries`: one [`BindGroupEntryInfo`] per descriptor entry, sorted by
///   ascending `binding` (upstream `hal_entries` order);
/// * `dynamic_binding_info`: records with `has_dynamic_offset`, stably sorted
///   by `binding_idx` (upstream order for dynamic-offset validation);
/// * `late_sized_bindings`: one resolved size per layout entry whose buffer
///   declaration has `min_binding_size: None`, in ascending `binding` order
///   (upstream `layout.late_sized_bindings` order).
///
/// Call [`BindGroupResourceValidation::validate_dynamic_offsets`] on the
/// result to validate the offsets supplied when binding the group.
pub fn validate_bind_group(
    layout: &[BindGroupLayoutEntry],
    entries: &[BindGroupEntry],
    ctx: &BindGroupValidationContext,
) -> Result<BindGroupResourceValidation, CreateBindGroupError> {
    // 1. Entry count is checked before anything else.
    let expected = layout.len();
    let actual = entries.len();
    if actual != expected {
        return Err(CreateBindGroupError::BindingsNumMismatch { actual, expected });
    }

    // 2. Validate descriptor entries in descriptor order.
    let mut entry_infos: Vec<BindGroupEntryInfo> = Vec::new();
    let mut all_dynamic_binding_info: Vec<BindGroupDynamicBindingData> = Vec::new();
    let mut late_sizes: Vec<LateSizedBufferBinding> = Vec::new();

    let mut i = 0;
    while i < entries.len() {
        let entry = &entries[i];
        let binding = entry.binding;
        let layout_entry = match find_layout_entry(layout, binding) {
            Some(layout_entry) => layout_entry,
            None => return Err(CreateBindGroupError::MissingBindingDeclaration(binding)),
        };

        let info = validate_bind_group_entry(layout_entry, entry, ctx)?;

        let mut d = 0;
        while d < info.dynamic_binding_info.len() {
            all_dynamic_binding_info.push(info.dynamic_binding_info[d]);
            d += 1;
        }

        if let Some(size) = info.late_sized_buffer_size {
            // Upstream's `late_sizes_by_binding` map is keyed by binding; on
            // success bindings are unique, but keep last-write-wins semantics
            // anyway (relevant only for invalid duplicate-binding descriptors,
            // which fail below).
            let mut found = false;
            let mut l = 0;
            while l < late_sizes.len() {
                if late_sizes[l].binding == binding {
                    late_sizes[l].size = size;
                    found = true;
                }
                l += 1;
            }
            if !found {
                late_sizes.push(LateSizedBufferBinding { binding, size });
            }
        }

        entry_infos.push(info);
        i += 1;
    }

    // 3. Sort entries by binding and detect duplicate binding indices only
    //    after every entry validated (upstream `hal_entries.sort_by_key` +
    //    adjacent duplicate scan). The sort is stable, so the first duplicate
    //    in ascending binding order is reported.
    let sorted_entries = sorted_entry_infos_by_binding(&entry_infos);
    let mut dup = 1;
    while dup < sorted_entries.len() {
        if sorted_entries[dup - 1].binding == sorted_entries[dup].binding {
            return Err(CreateBindGroupError::DuplicateBinding(
                sorted_entries[dup].binding,
            ));
        }
        dup += 1;
    }

    // 4. Dynamic binding info is stably sorted by binding index.
    sort_dynamic_binding_info(&mut all_dynamic_binding_info);

    // 5. Early sizes are emitted in `layout.late_sized_bindings` order:
    //    ascending layout binding index, one per
    //    `BindingType::Buffer { min_binding_size: None, .. }` declaration.
    let mut late_sized_bindings: Vec<LateSizedBufferBinding> = Vec::new();
    let layout_order = sorted_layout_indices(layout);
    let mut o = 0;
    while o < layout_order.len() {
        let layout_entry = &layout[layout_order[o]];
        let is_late_sized = match layout_entry.ty {
            BindingType::Buffer {
                min_binding_size: None,
                ..
            } => true,
            _ => false,
        };
        if is_late_sized {
            let mut found_size = false;
            let mut size: u64 = 0;
            let mut l = 0;
            while l < late_sizes.len() {
                if late_sizes[l].binding == layout_entry.binding {
                    size = late_sizes[l].size;
                    found_size = true;
                }
                l += 1;
            }
            if found_size {
                late_sized_bindings.push(LateSizedBufferBinding {
                    binding: layout_entry.binding,
                    size,
                });
            }
        }
        o += 1;
    }

    Ok(BindGroupResourceValidation {
        entries: sorted_entries,
        dynamic_binding_info: all_dynamic_binding_info,
        late_sized_bindings,
    })
}
