//! Bit-flag types used by wgpu's validation code.
//!
//! Upstream uses the `bitflags` crate, which expands to ordinary integer
//! wrappers. Rattle has no procedural macros, so the wrappers and their
//! operations are written out by hand. Constants and operations match
//! `wgpu-types`; `Features` and `DownlevelFlags` intentionally contain only
//! the subset relevant to the validation slice in this crate, so their bit
//! positions are private to this port (they are not ABI-compatible with
//! `wgpu-types`). `Features::ACCELERATION_STRUCTURES_ANY` is a port helper for
//! the upstream `require_acceleration_structures` disjunction, not an upstream
//! feature name.

/// Different ways a texture may be used. Mirrors `wgpu_types::TextureUsages`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureUsages(pub u32);

impl TextureUsages {
    pub const COPY_SRC: Self = Self(1 << 0);
    pub const COPY_DST: Self = Self(1 << 1);
    pub const TEXTURE_BINDING: Self = Self(1 << 2);
    pub const STORAGE_BINDING: Self = Self(1 << 3);
    pub const RENDER_ATTACHMENT: Self = Self(1 << 4);
    pub const TRANSIENT_ATTACHMENT: Self = Self(1 << 5);
    pub const STORAGE_ATOMIC: Self = Self(1 << 16);

    pub const KNOWN: Self = Self(
        Self::COPY_SRC.0
            | Self::COPY_DST.0
            | Self::TEXTURE_BINDING.0
            | Self::STORAGE_BINDING.0
            | Self::RENDER_ATTACHMENT.0
            | Self::TRANSIENT_ATTACHMENT.0
            | Self::STORAGE_ATOMIC.0,
    );

    pub fn empty() -> Self {
        Self(0)
    }

    pub fn all() -> Self {
        Self::KNOWN
    }

    pub fn bits(self) -> u32 {
        self.0
    }

    pub fn from_bits(bits: u32) -> Option<Self> {
        if (bits & !Self::KNOWN.0) == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    pub fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & Self::KNOWN.0)
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Set difference: bits in `self` that are not in `other`.
    pub fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    pub fn complement(self) -> Self {
        Self(!self.0 & Self::KNOWN.0)
    }

    pub fn contains_unknown_bits(self) -> bool {
        (self.0 & !Self::KNOWN.0) != 0
    }

    pub fn unknown_bits(self) -> Self {
        Self(self.0 & !Self::KNOWN.0)
    }
}

/// Additional properties of a texture format, as reported by an adapter.
/// Mirrors `wgpu_types::TextureFormatFeatureFlags`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureFormatFeatureFlags(pub u32);

impl TextureFormatFeatureFlags {
    pub const FILTERABLE: Self = Self(1 << 0);
    pub const MULTISAMPLE_X2: Self = Self(1 << 1);
    pub const MULTISAMPLE_X4: Self = Self(1 << 2);
    pub const MULTISAMPLE_X8: Self = Self(1 << 3);
    pub const MULTISAMPLE_X16: Self = Self(1 << 4);
    pub const MULTISAMPLE_RESOLVE: Self = Self(1 << 5);
    pub const STORAGE_READ_ONLY: Self = Self(1 << 6);
    pub const STORAGE_WRITE_ONLY: Self = Self(1 << 7);
    pub const STORAGE_READ_WRITE: Self = Self(1 << 8);
    pub const STORAGE_ATOMIC: Self = Self(1 << 9);
    pub const BLENDABLE: Self = Self(1 << 10);

    pub const KNOWN: Self = Self(
        Self::FILTERABLE.0
            | Self::MULTISAMPLE_X2.0
            | Self::MULTISAMPLE_X4.0
            | Self::MULTISAMPLE_X8.0
            | Self::MULTISAMPLE_X16.0
            | Self::MULTISAMPLE_RESOLVE.0
            | Self::STORAGE_READ_ONLY.0
            | Self::STORAGE_WRITE_ONLY.0
            | Self::STORAGE_READ_WRITE.0
            | Self::STORAGE_ATOMIC.0
            | Self::BLENDABLE.0,
    );

    pub fn empty() -> Self {
        Self(0)
    }

    pub fn bits(self) -> u32 {
        self.0
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// `true` when `count` is a sample count this format can be used with.
    ///
    /// Sample count 1 is always supported. The other values map to the
    /// `MULTISAMPLE_X*` flags exactly as upstream does.
    pub fn sample_count_supported(self, count: u32) -> bool {
        match count {
            1 => true,
            2 => self.contains(Self::MULTISAMPLE_X2),
            4 => self.contains(Self::MULTISAMPLE_X4),
            8 => self.contains(Self::MULTISAMPLE_X8),
            16 => self.contains(Self::MULTISAMPLE_X16),
            _ => false,
        }
    }

    pub fn supported_sample_counts(self) -> Vec<u32> {
        let mut counts = Vec::new();
        for count in [1u32, 2, 4, 8, 16] {
            if self.sample_count_supported(count) {
                counts.push(count);
            }
        }
        counts
    }
}

/// Different ways a buffer may be used. Mirrors the WebGPU-defined and native
/// bits of `wgpu_types::BufferUsages`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BufferUsages(pub u32);

impl BufferUsages {
    pub const MAP_READ: Self = Self(1 << 0);
    pub const MAP_WRITE: Self = Self(1 << 1);
    pub const COPY_SRC: Self = Self(1 << 2);
    pub const COPY_DST: Self = Self(1 << 3);
    pub const INDEX: Self = Self(1 << 4);
    pub const VERTEX: Self = Self(1 << 5);
    pub const UNIFORM: Self = Self(1 << 6);
    pub const STORAGE: Self = Self(1 << 7);
    pub const INDIRECT: Self = Self(1 << 8);
    pub const QUERY_RESOLVE: Self = Self(1 << 9);
    pub const BLAS_INPUT: Self = Self(1 << 16);
    pub const TLAS_INPUT: Self = Self(1 << 17);

    pub const KNOWN: Self = Self(
        Self::MAP_READ.0
            | Self::MAP_WRITE.0
            | Self::COPY_SRC.0
            | Self::COPY_DST.0
            | Self::INDEX.0
            | Self::VERTEX.0
            | Self::UNIFORM.0
            | Self::STORAGE.0
            | Self::INDIRECT.0
            | Self::QUERY_RESOLVE.0
            | Self::BLAS_INPUT.0
            | Self::TLAS_INPUT.0,
    );

    pub fn empty() -> Self {
        Self(0)
    }

    pub fn bits(self) -> u32 {
        self.0
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    pub fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    pub fn contains_unknown_bits(self) -> bool {
        (self.0 & !Self::KNOWN.0) != 0
    }
}

/// Device features consulted by this validation slice.
///
/// This is a deliberately small, semantic subset of `wgpu_types::Features`.
/// The bit positions are local to this port; use the named constants rather
/// than integer literals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Features(pub u32);

impl Features {
    pub const TEXTURE_FORMAT_16BIT_NORM: Self = Self(1 << 0);
    pub const TEXTURE_COMPRESSION_ASTC_HDR: Self = Self(1 << 1);
    pub const TEXTURE_COMPRESSION_ASTC: Self = Self(1 << 2);
    pub const TEXTURE_COMPRESSION_BC: Self = Self(1 << 3);
    pub const TEXTURE_COMPRESSION_ETC2: Self = Self(1 << 4);
    pub const TEXTURE_COMPRESSION_BC_SLICED_3D: Self = Self(1 << 5);
    pub const TEXTURE_COMPRESSION_ASTC_SLICED_3D: Self = Self(1 << 6);
    pub const TEXTURE_FORMAT_NV12: Self = Self(1 << 7);
    pub const TEXTURE_FORMAT_P010: Self = Self(1 << 8);
    pub const TEXTURE_INT64_ATOMIC: Self = Self(1 << 9);
    pub const DEPTH32FLOAT_STENCIL8: Self = Self(1 << 10);
    pub const MULTISAMPLE_ARRAY: Self = Self(1 << 11);
    pub const MAPPABLE_PRIMARY_BUFFERS: Self = Self(1 << 12);
    pub const UNRESTRICTED_BYTES_PER_ROW: Self = Self(1 << 13);
    /// Upstream `Features::EXPERIMENTAL_RAY_TRACING_PIPELINES`.
    pub const EXPERIMENTAL_RAY_TRACING_PIPELINES: Self = Self(1 << 14);
    /// Upstream `Features::EXPERIMENTAL_RAY_QUERY`.
    pub const EXPERIMENTAL_RAY_QUERY: Self = Self(1 << 15);
    pub const TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES: Self = Self(1 << 16);
    /// Sampling with `AddressMode::ClampToBorder` (see [`crate::sampler`]).
    pub const ADDRESS_MODE_CLAMP_TO_BORDER: Self = Self(1 << 17);
    /// Sampling with `SamplerBorderColor::Zero` (see [`crate::sampler`]).
    pub const ADDRESS_MODE_CLAMP_TO_ZERO: Self = Self(1 << 18);
    /// Non-identity component swizzle on a texture view.
    pub const TEXTURE_COMPONENT_SWIZZLE: Self = Self(1 << 19);
    /// Multiview render attachment on a texture view.
    pub const MULTIVIEW: Self = Self(1 << 20);
    /// 64-bit float vertex attributes.
    pub const VERTEX_ATTRIBUTE_64BIT: Self = Self(1 << 21);
    /// The buffer binding array feature for bind group layout entries.
    pub const BUFFER_BINDING_ARRAY: Self = Self(1 << 22);
    /// Storage resource binding arrays.
    pub const STORAGE_RESOURCE_BINDING_ARRAY: Self = Self(1 << 23);
    /// Texture/sampler binding arrays.
    pub const TEXTURE_BINDING_ARRAY: Self = Self(1 << 24);
    /// Atomic storage texture access.
    pub const TEXTURE_ATOMIC: Self = Self(1 << 25);
    /// Writable storage in vertex shaders.
    pub const VERTEX_WRITABLE_STORAGE: Self = Self(1 << 26);
    /// Partially bound binding arrays.
    pub const PARTIALLY_BOUND_BINDING_ARRAY: Self = Self(1 << 27);
    /// Experimental mesh shader pipelines. Required for bind-group layout
    /// entries visible from [`crate::bind_group::ShaderStages::TASK`] or
    /// [`crate::bind_group::ShaderStages::MESH`].
    pub const EXPERIMENTAL_MESH_SHADER: Self = Self(1 << 28);
    /// External textures (`BindingType::ExternalTexture`). Upstream
    /// `Features::EXTERNAL_TEXTURE`.
    pub const EXTERNAL_TEXTURE: Self = Self(1u32 << 29);
    /// Binding arrays of acceleration structures. Upstream
    /// `Features::ACCELERATION_STRUCTURE_BINDING_ARRAY`.
    pub const ACCELERATION_STRUCTURE_BINDING_ARRAY: Self = Self(1u32 << 30);
    /// Vertex return from acceleration-structure bindings
    /// (`BindingType::AccelerationStructure { vertex_return: true }`).
    /// Upstream `Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN`.
    pub const EXPERIMENTAL_RAY_HIT_VERTEX_RETURN: Self = Self(1u32 << 31);

    /// The two features of which upstream's `require_acceleration_structures`
    /// needs at least one (`wgpu-core/src/device/ray_tracing.rs`).
    pub const ACCELERATION_STRUCTURES_ANY: Self = Self(
        Self::EXPERIMENTAL_RAY_TRACING_PIPELINES.0 | Self::EXPERIMENTAL_RAY_QUERY.0,
    );

    pub fn empty() -> Self {
        Self(0)
    }

    pub fn bits(self) -> u32 {
        self.0
    }

    pub fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The bits required by `required` that are missing from `self`.
    pub fn missing(self, required: Self) -> Self {
        Self(required.0 & !self.0)
    }
}

/// Downlevel capability flags consulted by this validation slice.
///
/// As with [`Features`], these are a semantic subset with port-local bit
/// positions rather than `wgpu_types::DownlevelFlags`' numeric encoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DownlevelFlags(pub u32);

impl DownlevelFlags {
    pub const VIEW_FORMATS: Self = Self(1 << 0);
    pub const ARBITRARY_BINDING_VIEW_DIMENSIONS: Self = Self(1 << 1);
    pub const CUBE_ARRAY_TEXTURES: Self = Self(1 << 2);
    pub const UNRESTRICTED_INDEX_BUFFER: Self = Self(1 << 3);
    pub const INDIRECT_EXECUTION: Self = Self(1 << 4);
    /// Anisotropic filtering is supported by the adapter.
    pub const ANISOTROPIC_FILTERING: Self = Self(1 << 5);
    /// Storage buffers accessible from vertex shaders.
    pub const VERTEX_STORAGE: Self = Self(1 << 6);
    /// Writable storage resources accessible from fragment shaders.
    pub const FRAGMENT_WRITABLE_STORAGE: Self = Self(1 << 7);

    pub fn empty() -> Self {
        Self(0)
    }

    pub fn bits(self) -> u32 {
        self.0
    }

    pub fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}
