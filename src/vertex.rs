//! Vertex formats and vertex-buffer layout validation (phase 1, batch 2).
//!
//! This module ports the host-independent part of wgpu's vertex state:
//!
//! * [`VertexFormat`]: all 46 variants of `naga_types::VertexFormat`
//!   (re-exported by `wgpu-types` as `wgpu_types::VertexFormat`) and its exact
//!   byte-size table, from `naga-types/src/lib.rs` lines 129-299 of pinned
//!   commit `cf742e1dc3c66830644fee5e7ce2b97712ecc64a`;
//! * [`VertexStepMode`], [`VertexAttribute`] and [`VertexBufferLayout`]: the
//!   layout data model from `wgpu-types/src/vertex.rs`;
//! * [`validate_vertex_buffers`]: the vertex-buffer block of
//!   `Device::create_render_pipeline_or_error_inner` in
//!   `wgpu-core/src/device/resource.rs` (upstream lines ~4790-4920).
//!
//! The rest of render-pipeline validation (shader interfaces, primitive state,
//! color/depth targets, ...) is out of scope for this batch.
//!
//! # Validation order
//!
//! [`validate_vertex_buffers`] performs exactly the checks of the upstream
//! vertex-buffer block, in this order:
//!
//! 1. `buffers.len() > limits.max_vertex_buffers` ->
//!    [`VertexValidationError::TooManyVertexBuffers`]. `None` slots count
//!    toward this limit.
//! 2. For each buffer in input order (`None` slots are skipped; the buffer
//!    index is its position in the slice):
//!    a. `array_stride > limits.max_vertex_buffer_array_stride` ->
//!       [`VertexValidationError::VertexStrideTooLarge`];
//!    b. `array_stride % VERTEX_ALIGNMENT != 0` (4) ->
//!       [`VertexValidationError::UnalignedVertexStride`];
//!    c. `max_stride = array_stride`, except that a zero stride means
//!       `limits.max_vertex_buffer_array_stride`;
//!    d. first pass over `attributes`, in order:
//!       * `end = offset + format.size()`; `end > max_stride` ->
//!         [`VertexValidationError::VertexAttributeStrideTooLarge`];
//!       * `offset % format.size().min(4) != 0` ->
//!         [`VertexValidationError::InvalidVertexAttributeOffset`];
//!       * `shader_location >= limits.max_vertex_attributes` ->
//!         [`VertexValidationError::VertexAttributeLocationTooLarge`];
//!       * `last_stride = max(last_stride, end)` (kept for
//!         [`validate_vertex_steps`]).
//!    e. second pass over `attributes`, in order (so *all* first-pass checks
//!       of this buffer, and all earlier buffers' second-pass checks, take
//!       precedence):
//!       * `offset >= 0x10000000` ->
//!         [`VertexValidationError::InvalidVertexAttributeOffset`];
//!       * a `Float64`, `Float64x2`, `Float64x3` or `Float64x4` attribute
//!         without `Features::VERTEX_ATTRIBUTE_64BIT` ->
//!         [`VertexValidationError::MissingFeatures`];
//!       * a `shader_location` already seen in **any** buffer (including an
//!         earlier attribute of the same buffer) ->
//!         [`VertexValidationError::ShaderLocationClash`];
//!       * the attribute is then recorded as seen.
//!    f. this buffer's attribute count is added to the running total.
//! 3. `total_attributes > limits.max_vertex_attributes` ->
//!    [`VertexValidationError::TooManyVertexAttributes`].
//!
//! Two consequences of this order are worth spelling out because tests pin
//! them:
//!
//! * The `offset >= 0x10000000` check is in the second pass, so it is only
//!   reachable when `max_stride` is large enough for `offset + size` to fit
//!   (for example under [`Limits::unlimited`]). With the default stride limit
//!   of 2048 the end-offset check always fires first. Likewise, the 64-bit
//!   feature and duplicate-location checks run only after every attribute of
//!   the same buffer has passed the first pass.
//! * Upstream's final `TooManyVertexAttributes` check is defensive and, for
//!   any consistent `Limits`, unreachable: every attribute must have
//!   `shader_location < max_vertex_attributes`, and locations must be unique
//!   across all buffers, so there can be at most `max_vertex_attributes`
//!   attributes. The check is retained verbatim for fidelity.
//!
//! # Adaptations for this port
//!
//! Upstream reports these failures through `wgpu_core::pipeline::RenderError`
//! variants (several nested inside `CreatePipelineError`). This module mirrors
//! the validation-relevant variants in [`VertexValidationError`], with these
//! documented payload differences:
//!
//! * Stride payloads keep full `u64` values. Upstream's
//!   `VertexStrideTooLarge{ given, limit }` and
//!   `VertexAttributeStrideTooLarge{ given, limit }` truncate the byte counts
//!   with `as u32`; this port reports `given: u64` (and `limit: u64` for the
//!   attribute-stride case) so the reported numbers are the actual values.
//! * `offset + format.size()` is evaluated with checked arithmetic. Upstream
//!   panics in debug builds (and wraps in release builds) when a `u64` offset
//!   plus the format size overflows. This port instead reports
//!   [`VertexValidationError::VertexAttributeStrideTooLarge`] with
//!   `given = u64::MAX` and the applicable `max_stride`; an overflowed end is
//!   necessarily larger than `max_stride` (a `u32`-bounded value). For every
//!   non-overflowing input the behaviour is identical.
//! * `MissingFeatures` carries the missing [`Features`] bits (a single
//!   `VERTEX_ATTRIBUTE_64BIT` bit here), following the convention of the other
//!   validation modules in this crate; upstream wraps one feature in its
//!   `MissingFeatures` error type.
//! * [`VertexValidationError`] is also exported under the alias
//!   [`CreateVertexStateError`].
//! * [`validate_vertex_steps`] is an additional entry point that returns the
//!   upstream `pipeline::VertexStep { stride, last_stride, mode }` values that
//!   `validate_vertex_buffers` computes but discards.
//!
//! `VertexBufferLayout` owns its attributes in a `Vec`, so unlike upstream's
//! borrowed `Cow<'a, [VertexAttribute]>` it has no lifetime parameter.
//! `VertexBufferLayout` also derives `Default` (zero stride, `Vertex` step
//! mode, no attributes) as a port convenience; upstream does not.
//! `VertexFormat::min_acceleration_structure_vertex_stride` and
//! `VertexFormat::acceleration_structure_stride_alignment` (ray-tracing helper
//! methods, which panic via `unreachable!()` for formats they do not support)
//! are not ported: they are not consulted by vertex-layout validation.
//!
//! The source deliberately avoids `unsafe`, closures and procedural macros so
//! it stays in the Rattle Rust dialect. Duplicate shader locations are tracked
//! in a `Vec<u32>` rather than a hash set.

use crate::flags::Features;
use crate::limits::Limits;
use crate::units::BufferAddress;

/// Byte alignment required of every vertex-buffer `array_stride`.
///
/// Mirrors `wgpu_types::VERTEX_ALIGNMENT` (`wgpu-types/src/lib.rs`).
pub const VERTEX_ALIGNMENT: u64 = 4;

/// The first offset that upstream rejects in its second attribute pass.
///
/// This is a literal in `wgpu-core/src/device/resource.rs`; it is named here
/// only to document the bound used by [`validate_vertex_buffers`].
pub const MAX_VERTEX_ATTRIBUTE_OFFSET: u64 = 0x10000000;

/// Vertex attribute data format.
///
/// Corresponds to WebGPU `GPUVertexFormat` and to `naga_types::VertexFormat`
/// (re-exported as `wgpu_types::VertexFormat`). Every upstream variant is
/// present, in upstream declaration order, so the implicit discriminants are
/// `0..=45` just like upstream's `#[repr(u32)]` values.
///
/// `size()` is the byte size of one attribute value. A 3-component 32-bit
/// format (`Float32x3`, `Uint32x3`, `Sint32x3`) occupies 12 bytes and
/// `Float64x3` occupies 24 bytes; there is no padding to a power of two.
/// The four `Float64*` formats require `Features::VERTEX_ATTRIBUTE_64BIT` when
/// used as vertex attributes.
#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
pub enum VertexFormat {
    /// One unsigned byte (`u8`), `u32` in shaders.
    Uint8,
    /// Two unsigned bytes (`u8`), `vec2<u32>` in shaders.
    Uint8x2,
    /// Four unsigned bytes (`u8`), `vec4<u32>` in shaders.
    Uint8x4,
    /// One signed byte (`i8`), `i32` in shaders.
    Sint8,
    /// Two signed bytes (`i8`), `vec2<i32>` in shaders.
    Sint8x2,
    /// Four signed bytes (`i8`), `vec4<i32>` in shaders.
    Sint8x4,
    /// One unsigned byte (`u8`), [0, 255] converted to float [0, 1] `f32`.
    Unorm8,
    /// Two unsigned bytes (`u8`), [0, 255] converted to float [0, 1] `vec2<f32>`.
    Unorm8x2,
    /// Four unsigned bytes (`u8`), [0, 255] converted to float [0, 1] `vec4<f32>`.
    Unorm8x4,
    /// One signed byte (`i8`), [-127, 127] converted to float [-1, 1] `f32`.
    Snorm8,
    /// Two signed bytes (`i8`), [-127, 127] converted to float [-1, 1] `vec2<f32>`.
    Snorm8x2,
    /// Four signed bytes (`i8`), [-127, 127] converted to float [-1, 1] `vec4<f32>`.
    Snorm8x4,
    /// One unsigned short (`u16`), `u32` in shaders.
    Uint16,
    /// Two unsigned shorts (`u16`), `vec2<u32>` in shaders.
    Uint16x2,
    /// Four unsigned shorts (`u16`), `vec4<u32>` in shaders.
    Uint16x4,
    /// One signed short (`i16`), `i32` in shaders.
    Sint16,
    /// Two signed shorts (`i16`), `vec2<i32>` in shaders.
    Sint16x2,
    /// Four signed shorts (`i16`), `vec4<i32>` in shaders.
    Sint16x4,
    /// One unsigned short (`u16`), [0, 65535] converted to normed `f32`.
    Unorm16,
    /// Two unsigned shorts (`u16`), [0, 65535] converted to normed `vec2<f32>`.
    Unorm16x2,
    /// Four unsigned shorts (`u16`), [0, 65535] converted to normed `vec4<f32>`.
    Unorm16x4,
    /// One signed short (`i16`), [-32767, 32767] converted to normed `f32`.
    Snorm16,
    /// Two signed shorts (`i16`), [-32767, 32767] converted to normed `vec2<f32>`.
    Snorm16x2,
    /// Four signed shorts (`i16`), [-32767, 32767] converted to normed `vec4<f32>`.
    Snorm16x4,
    /// One half-precision float, `f32` in shaders.
    Float16,
    /// Two half-precision floats, `vec2<f32>` in shaders.
    Float16x2,
    /// Four half-precision floats, `vec4<f32>` in shaders.
    Float16x4,
    /// One single-precision float (`f32`).
    Float32,
    /// Two single-precision floats (`f32`), `vec2<f32>`.
    Float32x2,
    /// Three single-precision floats (`f32`), `vec3<f32>`.
    Float32x3,
    /// Four single-precision floats (`f32`), `vec4<f32>`.
    Float32x4,
    /// One unsigned int (`u32`).
    Uint32,
    /// Two unsigned ints (`u32`), `vec2<u32>`.
    Uint32x2,
    /// Three unsigned ints (`u32`), `vec3<u32>`.
    Uint32x3,
    /// Four unsigned ints (`u32`), `vec4<u32>`.
    Uint32x4,
    /// One signed int (`i32`).
    Sint32,
    /// Two signed ints (`i32`), `vec2<i32>`.
    Sint32x2,
    /// Three signed ints (`i32`), `vec3<i32>`.
    Sint32x3,
    /// Four signed ints (`i32`), `vec4<i32>`.
    Sint32x4,
    /// One double-precision float (`f64`), requires `VERTEX_ATTRIBUTE_64BIT`.
    Float64,
    /// Two double-precision floats (`f64`), requires `VERTEX_ATTRIBUTE_64BIT`.
    Float64x2,
    /// Three double-precision floats (`f64`), requires `VERTEX_ATTRIBUTE_64BIT`.
    Float64x3,
    /// Four double-precision floats (`f64`), requires `VERTEX_ATTRIBUTE_64BIT`.
    Float64x4,
    /// Three unsigned 10-bit ints and one 2-bit int packed into 32 bits.
    Unorm10_10_10_2,
    /// Four unsigned 8-bit ints in BGRA order, `vec4<f32>` RGBA in shaders.
    Unorm8x4Bgra,
    /// Three signed 10-bit ints and one 2-bit int packed into 32 bits.
    Snorm10_10_10_2,
}

impl VertexFormat {
    /// Returns the byte size of one value of this format.
    ///
    /// Exact port of upstream `VertexFormat::size()`. The result is always
    /// one of 1, 2, 4, 8, 12, 16, 24 or 32; the size is *not* padded.
    #[must_use]
    pub fn size(&self) -> u64 {
        match self {
            Self::Uint8 | Self::Sint8 | Self::Unorm8 | Self::Snorm8 => 1,
            Self::Uint8x2
            | Self::Sint8x2
            | Self::Unorm8x2
            | Self::Snorm8x2
            | Self::Uint16
            | Self::Sint16
            | Self::Unorm16
            | Self::Snorm16
            | Self::Float16 => 2,
            Self::Uint8x4
            | Self::Sint8x4
            | Self::Unorm8x4
            | Self::Snorm8x4
            | Self::Uint16x2
            | Self::Sint16x2
            | Self::Unorm16x2
            | Self::Snorm16x2
            | Self::Float16x2
            | Self::Float32
            | Self::Uint32
            | Self::Sint32
            | Self::Unorm10_10_10_2
            | Self::Unorm8x4Bgra
            | Self::Snorm10_10_10_2 => 4,
            Self::Uint16x4
            | Self::Sint16x4
            | Self::Unorm16x4
            | Self::Snorm16x4
            | Self::Float16x4
            | Self::Float32x2
            | Self::Uint32x2
            | Self::Sint32x2
            | Self::Float64 => 8,
            Self::Float32x3 | Self::Uint32x3 | Self::Sint32x3 => 12,
            Self::Float32x4 | Self::Uint32x4 | Self::Sint32x4 | Self::Float64x2 => 16,
            Self::Float64x3 => 24,
            Self::Float64x4 => 32,
        }
    }

    /// Returns every [`VertexFormat`] in upstream declaration order.
    ///
    /// This is a port helper (not an upstream method) used by tests and
    /// callers that need to enumerate formats; the result has no duplicates.
    pub fn all_formats() -> Vec<VertexFormat> {
        let mut formats: Vec<VertexFormat> = Vec::new();

        for format in [
            Self::Uint8,
            Self::Uint8x2,
            Self::Uint8x4,
            Self::Sint8,
            Self::Sint8x2,
            Self::Sint8x4,
            Self::Unorm8,
            Self::Unorm8x2,
            Self::Unorm8x4,
            Self::Snorm8,
            Self::Snorm8x2,
            Self::Snorm8x4,
            Self::Uint16,
            Self::Uint16x2,
            Self::Uint16x4,
            Self::Sint16,
            Self::Sint16x2,
            Self::Sint16x4,
            Self::Unorm16,
            Self::Unorm16x2,
            Self::Unorm16x4,
            Self::Snorm16,
            Self::Snorm16x2,
            Self::Snorm16x4,
            Self::Float16,
            Self::Float16x2,
            Self::Float16x4,
            Self::Float32,
            Self::Float32x2,
            Self::Float32x3,
            Self::Float32x4,
            Self::Uint32,
            Self::Uint32x2,
            Self::Uint32x3,
            Self::Uint32x4,
            Self::Sint32,
            Self::Sint32x2,
            Self::Sint32x3,
            Self::Sint32x4,
            Self::Float64,
            Self::Float64x2,
            Self::Float64x3,
            Self::Float64x4,
            Self::Unorm10_10_10_2,
            Self::Unorm8x4Bgra,
            Self::Snorm10_10_10_2,
        ] {
            formats.push(format);
        }

        formats
    }

    /// Returns `true` for the four formats that require
    /// `Features::VERTEX_ATTRIBUTE_64BIT`.
    ///
    /// Port helper; upstream spells this out as an inline `if let` in the
    /// validation code.
    #[must_use]
    pub fn requires_vertex_attribute_64bit(&self) -> bool {
        match self {
            Self::Float64 | Self::Float64x2 | Self::Float64x3 | Self::Float64x4 => true,
            _ => false,
        }
    }
}

/// How a vertex buffer advances as vertices are drawn.
///
/// Corresponds to WebGPU `GPUVertexStepMode`. The default is
/// [`VertexStepMode::Vertex`], matching upstream's `#[custom(default)]`.
#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
pub enum VertexStepMode {
    /// Vertex data is advanced every vertex.
    Vertex,
    /// Vertex data is advanced every instance.
    Instance,
}

impl Default for VertexStepMode {
    /// Upstream marks `Vertex` as the default step mode.
    fn default() -> Self {
        VertexStepMode::Vertex
    }
}

/// One vertex input attribute within a [`VertexBufferLayout`].
///
/// Mirrors `wgpu_types::VertexAttribute`: `format` is the attribute's data
/// format, `offset` is its byte offset inside the buffer, and
/// `shader_location` is the `@location(...)` it feeds in the vertex shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexAttribute {
    /// Format of the input.
    pub format: VertexFormat,
    /// Byte offset of the start of the input.
    pub offset: BufferAddress,
    /// Location for this input; must match the vertex shader.
    pub shader_location: u32,
}

/// The layout of one vertex buffer.
///
/// Mirrors the fields of `wgpu_types::VertexBufferLayout`, except that
/// `attributes` is an owned `Vec` instead of a borrowed `Cow` slice (so there
/// is no lifetime parameter). `array_stride` is the byte distance between
/// consecutive vertices (or instances), and a stride of `0` is accepted by
/// validation: attributes are then bounded by
/// `limits.max_vertex_buffer_array_stride` instead.
///
/// `Default` (a port convenience, not upstream) is a zero stride,
/// [`VertexStepMode::Vertex`] and no attributes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VertexBufferLayout {
    /// Byte distance between consecutive vertices (or instances).
    pub array_stride: BufferAddress,
    /// Whether the buffer advances per vertex or per instance.
    pub step_mode: VertexStepMode,
    /// The attributes read from this buffer.
    pub attributes: Vec<VertexAttribute>,
}

/// The derived `pipeline::VertexStep` values for one buffer.
///
/// `stride` is the layout's `array_stride`; `last_stride` is the largest
/// `offset + format.size()` over the buffer's attributes (0 when the buffer
/// has no attributes); `mode` is the layout's `step_mode`. Upstream builds
/// these values during validation and uses them for stride validation and
/// draw-time clamping; [`validate_vertex_buffers`] discards them, while
/// [`validate_vertex_steps`] returns them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexStep {
    /// The buffer's declared `array_stride`.
    pub stride: BufferAddress,
    /// Maximum attribute end offset, or 0 when there are no attributes.
    pub last_stride: BufferAddress,
    /// The buffer's step mode.
    pub mode: VertexStepMode,
}

/// Everything [`validate_vertex_buffers`] needs beyond the buffer layouts.
///
/// `limits` is the device's [`Limits`] and `features` its enabled
/// [`Features`]. Only `max_vertex_buffers`, `max_vertex_buffer_array_stride`,
/// `max_vertex_attributes` and (via `Features::VERTEX_ATTRIBUTE_64BIT`)
/// `features` are consulted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VertexValidationContext {
    /// Device limits.
    pub limits: Limits,
    /// Enabled device features.
    pub features: Features,
}

/// An error from [`validate_vertex_buffers`] / [`validate_vertex_steps`].
///
/// Mirrors the validation-relevant `wgpu_core::pipeline::RenderError`
/// variants produced by the vertex-buffer block of
/// `Device::create_render_pipeline_or_error_inner`. See the module
/// documentation for the payload adaptations (`u64` byte counts instead of
/// upstream's truncating `as u32` casts, and missing-feature bits inside
/// `MissingFeatures`).
///
/// This type is also exported under the alias [`CreateVertexStateError`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VertexValidationError {
    /// More buffer entries (including `None` slots) than
    /// `limits.max_vertex_buffers`.
    TooManyVertexBuffers {
        /// `buffers.len()` from the request.
        given: u32,
        /// `limits.max_vertex_buffers`.
        limit: u32,
    },
    /// A buffer's `array_stride` exceeds
    /// `limits.max_vertex_buffer_array_stride`.
    VertexStrideTooLarge {
        /// Index of the offending buffer in the input slice.
        index: u32,
        /// The offending `array_stride` (full `u64`; upstream truncates to
        /// `u32` in the error payload).
        given: u64,
        /// `limits.max_vertex_buffer_array_stride`.
        limit: u32,
    },
    /// A buffer's `array_stride` is not a multiple of [`VERTEX_ALIGNMENT`].
    UnalignedVertexStride {
        /// Index of the offending buffer in the input slice.
        index: u32,
        /// The offending `array_stride`.
        stride: u64,
    },
    /// An attribute's `offset + format.size()` exceeds the buffer's effective
    /// maximum stride (`array_stride`, or `limits.max_vertex_buffer_array_stride`
    /// when `array_stride == 0`).
    ///
    /// Upstream reports `given` and `limit` as `u32`; this port keeps the
    /// full `u64` values. If `offset + size` overflows `u64`, the port reports
    /// this variant with `given = u64::MAX` instead of panicking/wrapping as
    /// upstream would.
    VertexAttributeStrideTooLarge {
        /// `shader_location` of the offending attribute.
        location: u32,
        /// The attribute end offset (`offset + format.size()`), saturated to
        /// `u64::MAX` on overflow.
        given: u64,
        /// The effective maximum stride (`max_stride`).
        limit: u64,
    },
    /// An attribute is misaligned or its offset is outside the permitted
    /// range.
    ///
    /// Upstream uses this same variant both for a misaligned offset
    /// (`offset % format.size().min(4) != 0`) and for an offset at or above
    /// `0x10000000`.
    InvalidVertexAttributeOffset {
        /// `shader_location` of the offending attribute.
        location: u32,
        /// The offending `offset`.
        offset: u64,
    },
    /// An attribute's `shader_location` is at or above
    /// `limits.max_vertex_attributes`.
    VertexAttributeLocationTooLarge {
        /// The offending `shader_location`.
        given: u32,
        /// `limits.max_vertex_attributes`.
        limit: u32,
    },
    /// A required device feature is not enabled. For this validator the only
    /// kind of missing feature is `Features::VERTEX_ATTRIBUTE_64BIT`,
    /// reported when a `Float64*` attribute is used.
    MissingFeatures(Features),
    /// Two attributes (in the same buffer or in different buffers) use the
    /// same `shader_location`.
    ShaderLocationClash(u32),
    /// More attributes in total than `limits.max_vertex_attributes`.
    ///
    /// Retained for upstream fidelity; as in upstream, this is unreachable
    /// for consistent limits because every attribute must have a unique
    /// shader location below `limits.max_vertex_attributes`. See the module
    /// documentation.
    TooManyVertexAttributes {
        /// Total attribute count across all `Some` buffers.
        given: u32,
        /// `limits.max_vertex_attributes`.
        limit: u32,
    },
}

/// Alias for [`VertexValidationError`] under the "create vertex state" name.
pub type CreateVertexStateError = VertexValidationError;

/// Validate the vertex-buffer layouts of a render pipeline.
///
/// `buffers` is the pipeline's `vertex.buffers` slice; a `None` entry means
/// that slot is unused and imposes no layout checks (but still counts toward
/// `limits.max_vertex_buffers`). See the module documentation for the exact
/// check order and the error payload adaptations.
///
/// This is an exact port of the vertex-buffer section of
/// `Device::create_render_pipeline_or_error_inner`
/// (`wgpu-core/src/device/resource.rs` around lines 4790-4920), stopping
/// before any non-vertex-state checks. The derived `VertexStep` values that
/// upstream computes are discarded here; call [`validate_vertex_steps`] to
/// obtain them.
pub fn validate_vertex_buffers(
    buffers: &[Option<VertexBufferLayout>],
    ctx: &VertexValidationContext,
) -> Result<(), VertexValidationError> {
    match validate_vertex_steps(buffers, ctx) {
        Ok(_steps) => Ok(()),
        Err(error) => Err(error),
    }
}

/// Validate the vertex-buffer layouts and return the derived [`VertexStep`]s.
///
/// This performs exactly the same checks, in the same order, as
/// [`validate_vertex_buffers`]; the returned vector has one entry per input
/// buffer (`Some(step)` for `Some(layout)`, preserving `None` slots), matching
/// the `vertex_steps` vector upstream builds alongside its validation.
pub fn validate_vertex_steps(
    buffers: &[Option<VertexBufferLayout>],
    ctx: &VertexValidationContext,
) -> Result<Vec<Option<VertexStep>>, VertexValidationError> {
    // 1. Buffer-count check. Every slot counts, including `None`.
    if buffers.len() as u64 > ctx.limits.max_vertex_buffers as u64 {
        return Err(VertexValidationError::TooManyVertexBuffers {
            given: buffers.len() as u32,
            limit: ctx.limits.max_vertex_buffers,
        });
    }

    let mut steps: Vec<Option<VertexStep>> = Vec::new();
    // Shader locations seen so far, across all buffers. A `Vec` keeps this
    // hash-free and Rattle friendly; the attribute count is small (bounded by
    // `max_vertex_attributes`).
    let mut seen_locations: Vec<u32> = Vec::new();
    let mut total_attributes: u64 = 0;

    let mut index: usize = 0;
    while index < buffers.len() {
        let layout = match &buffers[index] {
            None => {
                steps.push(None);
                index += 1;
                continue;
            }
            Some(layout) => layout,
        };

        // https://gpuweb.github.io/gpuweb/#abstract-opdef-validating-gpuvertexbufferlayout

        // 2a. Stride limit. `array_stride` is u64, the limit u32.
        if layout.array_stride > ctx.limits.max_vertex_buffer_array_stride as u64 {
            return Err(VertexValidationError::VertexStrideTooLarge {
                index: index as u32,
                given: layout.array_stride,
                limit: ctx.limits.max_vertex_buffer_array_stride,
            });
        }
        // 2b. Stride alignment.
        if layout.array_stride % VERTEX_ALIGNMENT != 0 {
            return Err(VertexValidationError::UnalignedVertexStride {
                index: index as u32,
                stride: layout.array_stride,
            });
        }

        // 2c. A zero stride is bounded by the limit instead of by itself.
        let max_stride: u64 = if layout.array_stride == 0 {
            ctx.limits.max_vertex_buffer_array_stride as u64
        } else {
            layout.array_stride
        };

        // 2d. First attribute pass: end offset, offset alignment, location
        // limit, and the running `last_stride`.
        let mut last_stride: u64 = 0;
        let mut attribute_index: usize = 0;
        while attribute_index < layout.attributes.len() {
            let attribute = &layout.attributes[attribute_index];
            let format_size = attribute.format.size();
            // Upstream writes `attribute.offset + attribute.format.size()`.
            // Use checked arithmetic so an overflowing offset is a validation
            // error (with `given = u64::MAX`) rather than a panic/wrap.
            let attribute_stride = match attribute.offset.checked_add(format_size) {
                Some(end) => end,
                None => u64::MAX,
            };
            if attribute_stride > max_stride {
                return Err(VertexValidationError::VertexAttributeStrideTooLarge {
                    location: attribute.shader_location,
                    given: attribute_stride,
                    limit: max_stride,
                });
            }

            // Upstream: `attribute.format.size().min(4)`.
            let required_offset_alignment = if format_size < 4 { format_size } else { 4 };
            if attribute.offset % required_offset_alignment != 0 {
                return Err(VertexValidationError::InvalidVertexAttributeOffset {
                    location: attribute.shader_location,
                    offset: attribute.offset,
                });
            }

            if attribute.shader_location >= ctx.limits.max_vertex_attributes {
                return Err(VertexValidationError::VertexAttributeLocationTooLarge {
                    given: attribute.shader_location,
                    limit: ctx.limits.max_vertex_attributes,
                });
            }

            if attribute_stride > last_stride {
                last_stride = attribute_stride;
            }
            attribute_index += 1;
        }

        // Upstream pushes the step and the HAL layout here, before the second
        // attribute pass. The HAL layout is not modelled; the step is kept.
        steps.push(Some(VertexStep {
            stride: layout.array_stride,
            last_stride,
            mode: layout.step_mode,
        }));

        // 2e. Second attribute pass: the 0x10000000 offset bound, the 64-bit
        // feature gate, and global shader-location uniqueness.
        attribute_index = 0;
        while attribute_index < layout.attributes.len() {
            let attribute = &layout.attributes[attribute_index];
            if attribute.offset >= MAX_VERTEX_ATTRIBUTE_OFFSET {
                return Err(VertexValidationError::InvalidVertexAttributeOffset {
                    location: attribute.shader_location,
                    offset: attribute.offset,
                });
            }

            if attribute.format.requires_vertex_attribute_64bit()
                && !ctx.features.contains(Features::VERTEX_ATTRIBUTE_64BIT)
            {
                return Err(VertexValidationError::MissingFeatures(
                    Features::VERTEX_ATTRIBUTE_64BIT,
                ));
            }

            if seen_locations.contains(&attribute.shader_location) {
                return Err(VertexValidationError::ShaderLocationClash(
                    attribute.shader_location,
                ));
            }
            seen_locations.push(attribute.shader_location);
            attribute_index += 1;
        }

        // 2f. Count the buffer's attributes toward the pipeline total.
        total_attributes = total_attributes.saturating_add(layout.attributes.len() as u64);
        index += 1;
    }

    // 3. Total attribute count. (See the module docs: unreachable for
    // consistent limits, retained because upstream has it.)
    if total_attributes > ctx.limits.max_vertex_attributes as u64 {
        return Err(VertexValidationError::TooManyVertexAttributes {
            given: total_attributes as u32,
            limit: ctx.limits.max_vertex_attributes,
        });
    }

    Ok(steps)
}
