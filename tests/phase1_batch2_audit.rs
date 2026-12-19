//! Independent audit oracle for the phase-1 batch-2 modules.
//!
//! Written by the independent reviewer. It adds a second implementation of the
//! three non-trivial batch-2 algorithms, without calling the port's validation
//! predicates and without a `wgpu-types`/`wgpu-core` dependency:
//!
//! * `validate_texture_view` (`wgpu-core/src/resource.rs::create_view_inner`,
//!   pinned `C-resource:2108-2470`), with a hand-written 19-format metadata
//!   table (aspects, aspect-specific formats, required features, planar /
//!   combined-DS classification);
//! * `validate_vertex_buffers` / `validate_vertex_steps` (vertex state block
//!   of `Device::create_render_pipeline_or_error_inner`, pinned
//!   `C-device:4790-4920`), with its own 46-entry `VertexFormat::size` table;
//! * `validate_bind_group_layout_entry` / `validate_bind_group_layout` /
//!   `validate_dynamic_bindings` (pinned `C-device:3106-3375`,
//!   `C-binding:1858-1910`), with its own required-feature / downlevel-flag
//!   accumulation and error-order model.
//!
//! Bit masks for the new batch-2 flags are literal values copied from the
//! port's documented private layout (and are cross-checked against the port's
//! named constants in `batch2_flag_constants_match_the_audit_model`).
//!
//! The existing `tests/view_tests.rs` (82), `tests/vertex_tests.rs` (67) and
//! `tests/bind_group_tests.rs` remain the detailed golden suites; this
//! file is the independent cross-check and the place where the binding-order
//! finding from the review is pinned.

use wgpu_rattle::bind_group::{
    validate_bind_group_layout, validate_bind_group_layout_entry, validate_dynamic_bindings,
    BindError, BindGroupDynamicBindingData, BindGroupLayoutEntry, BindGroupLayoutEntryError,
    BindGroupLayoutValidationContext, BindingType, CreateBindGroupLayoutError, SamplerBindingType,
    ShaderStages, StorageTextureAccess, TextureSampleType,
};
use wgpu_rattle::binding::BufferBindingType;
use wgpu_rattle::extent::{Extent3d, TextureDimension as Dim, TextureViewDimension as View};
use wgpu_rattle::flags::{DownlevelFlags, Features, TextureFormatFeatureFlags, TextureUsages};
use wgpu_rattle::format::{TextureAspect as A, TextureFormat as F, TextureFormatFeatures};
use wgpu_rattle::limits::Limits;
use wgpu_rattle::texture::TextureDescriptor;
use wgpu_rattle::vertex::{
    validate_vertex_steps, VertexAttribute, VertexBufferLayout, VertexFormat, VertexStep,
    VertexStepMode, VertexValidationContext, VertexValidationError,
};
use wgpu_rattle::view::{
    compatible_texture_dimension, resolve_texture_view_defaults, validate_texture_view,
    ComponentSwizzle, CreateTextureViewError, FormatAspects, ImageSubresourceRange,
    TextureComponentSwizzle, TextureViewDescriptor, TextureViewInfo,
    TextureViewNotRenderableReason, TextureViewSelector,
};

// ===========================================================================
// Deterministic PRNG
// ===========================================================================

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Rng { state: seed }
    }

    fn next(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % (n as u64)) as usize
    }

    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len())]
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
}

// ===========================================================================
// Literal bit masks of the batch-2 flag layout (private to this port)
// ===========================================================================

// Features
const F_SWIZZLE: u32 = 1 << 19;
const F_MULTIVIEW: u32 = 1 << 20;
const F_VERTEX_64BIT: u32 = 1 << 21;
const F_BUFFER_ARRAY: u32 = 1 << 22;
const F_STORAGE_RESOURCE_ARRAY: u32 = 1 << 23;
const F_TEXTURE_ARRAY: u32 = 1 << 24;
const F_TEXTURE_ATOMIC: u32 = 1 << 25;
const F_VERTEX_WRITABLE: u32 = 1 << 26;
const F_PARTIALLY_BOUND: u32 = 1 << 27;
const F_MESH: u32 = 1 << 28;
const F_EXTERNAL: u32 = 1 << 29;
const F_AS_ARRAY: u32 = 1 << 30;
const F_VERTEX_RETURN: u32 = 1 << 31;
const F_RAY: u32 = 1 << 14;
const F_RAY_QUERY: u32 = 1 << 15;
const F_MULTISAMPLE_ARRAY: u32 = 1 << 11;
const F_16BIT: u32 = 1 << 0;
const F_BC: u32 = 1 << 3;
const F_NV12: u32 = 1 << 7;
const F_P010: u32 = 1 << 8;
const F_INT64: u32 = 1 << 9;
const F_DEPTH32F_STENCIL8: u32 = 1 << 10;

// Downlevel flags
const D_VERTEX_STORAGE: u32 = 1 << 6;
const D_FRAGMENT_WRITABLE: u32 = 1 << 7;

// Texture usages
const T_COPY_SRC: u32 = 1 << 0;
const T_COPY_DST: u32 = 1 << 1;
const T_TEXTURE_BINDING: u32 = 1 << 2;
const T_STORAGE_BINDING: u32 = 1 << 3;
const T_RENDER_ATTACHMENT: u32 = 1 << 4;
const T_TRANSIENT: u32 = 1 << 5;

// TextureFormatFeatureFlags
const FF_STORAGE_RO: u32 = 1 << 6;
const FF_STORAGE_WO: u32 = 1 << 7;
const FF_STORAGE_RW: u32 = 1 << 8;
const FF_STORAGE_ATOMIC: u32 = 1 << 9;
const FF_KNOWN: u32 = (1 << 11) - 1;

// ShaderStages (port-local native bits 3..8; WebGPU bits match upstream)
const S_VERTEX: u32 = 1 << 0;
const S_FRAGMENT: u32 = 1 << 1;
const S_COMPUTE: u32 = 1 << 2;
const S_TASK: u32 = 1 << 3;
const S_MESH: u32 = 1 << 4;
const S_RAY_GENERATION: u32 = 1 << 5;
const S_ANY_HIT: u32 = 1 << 6;
const S_CLOSEST_HIT: u32 = 1 << 7;
const S_MISS: u32 = 1 << 8;
const S_KNOWN: u32 = (1 << 9) - 1;

#[test]
fn batch2_flag_constants_match_the_audit_model() {
    // Features
    assert_eq!(Features::TEXTURE_COMPONENT_SWIZZLE.bits(), F_SWIZZLE);
    assert_eq!(Features::MULTIVIEW.bits(), F_MULTIVIEW);
    assert_eq!(Features::VERTEX_ATTRIBUTE_64BIT.bits(), F_VERTEX_64BIT);
    assert_eq!(Features::BUFFER_BINDING_ARRAY.bits(), F_BUFFER_ARRAY);
    assert_eq!(
        Features::STORAGE_RESOURCE_BINDING_ARRAY.bits(),
        F_STORAGE_RESOURCE_ARRAY
    );
    assert_eq!(Features::TEXTURE_BINDING_ARRAY.bits(), F_TEXTURE_ARRAY);
    assert_eq!(Features::TEXTURE_ATOMIC.bits(), F_TEXTURE_ATOMIC);
    assert_eq!(
        Features::VERTEX_WRITABLE_STORAGE.bits(),
        F_VERTEX_WRITABLE
    );
    assert_eq!(
        Features::PARTIALLY_BOUND_BINDING_ARRAY.bits(),
        F_PARTIALLY_BOUND
    );
    assert_eq!(Features::EXPERIMENTAL_MESH_SHADER.bits(), F_MESH);
    assert_eq!(Features::EXTERNAL_TEXTURE.bits(), F_EXTERNAL);
    assert_eq!(
        Features::ACCELERATION_STRUCTURE_BINDING_ARRAY.bits(),
        F_AS_ARRAY
    );
    assert_eq!(
        Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN.bits(),
        F_VERTEX_RETURN
    );
    assert_eq!(Features::EXPERIMENTAL_RAY_QUERY.bits(), F_RAY_QUERY);
    assert_eq!(
        Features::EXPERIMENTAL_RAY_TRACING_PIPELINES.bits(),
        F_RAY
    );
    assert_eq!(Features::MULTISAMPLE_ARRAY.bits(), F_MULTISAMPLE_ARRAY);
    assert_eq!(Features::TEXTURE_FORMAT_16BIT_NORM.bits(), F_16BIT);
    assert_eq!(Features::TEXTURE_COMPRESSION_BC.bits(), F_BC);
    assert_eq!(Features::TEXTURE_FORMAT_NV12.bits(), F_NV12);
    assert_eq!(Features::TEXTURE_FORMAT_P010.bits(), F_P010);
    assert_eq!(Features::TEXTURE_INT64_ATOMIC.bits(), F_INT64);
    assert_eq!(
        Features::DEPTH32FLOAT_STENCIL8.bits(),
        F_DEPTH32F_STENCIL8
    );
    assert_eq!(DownlevelFlags::VERTEX_STORAGE.bits(), D_VERTEX_STORAGE);
    assert_eq!(
        DownlevelFlags::FRAGMENT_WRITABLE_STORAGE.bits(),
        D_FRAGMENT_WRITABLE
    );

    // The new feature bits are all distinct and none collides with a bit
    // used by the phase-0/phase-1 slice.
    let new_bits = [
        F_SWIZZLE,
        F_MULTIVIEW,
        F_VERTEX_64BIT,
        F_BUFFER_ARRAY,
        F_STORAGE_RESOURCE_ARRAY,
        F_TEXTURE_ARRAY,
        F_TEXTURE_ATOMIC,
        F_VERTEX_WRITABLE,
        F_PARTIALLY_BOUND,
        F_MESH,
        F_EXTERNAL,
        F_AS_ARRAY,
        F_VERTEX_RETURN,
    ];
    let mut i = 0;
    while i < new_bits.len() {
        assert_eq!(new_bits[i] & ((1 << 19) - 1), 0);
        let mut j = i + 1;
        while j < new_bits.len() {
            assert_ne!(new_bits[i], new_bits[j]);
            j += 1;
        }
        i += 1;
    }
    assert_eq!(F_MULTISAMPLE_ARRAY & ((1 << 19) - 1), F_MULTISAMPLE_ARRAY);

    // ShaderStages: WebGPU bits match upstream values; native stage bits are
    // the documented contiguous port encoding 3..8.
    assert_eq!(ShaderStages::VERTEX.bits(), S_VERTEX);
    assert_eq!(ShaderStages::FRAGMENT.bits(), S_FRAGMENT);
    assert_eq!(ShaderStages::COMPUTE.bits(), S_COMPUTE);
    assert_eq!(ShaderStages::VERTEX_FRAGMENT.bits(), S_VERTEX | S_FRAGMENT);
    assert_eq!(ShaderStages::TASK.bits(), S_TASK);
    assert_eq!(ShaderStages::MESH.bits(), S_MESH);
    assert_eq!(ShaderStages::RAY_GENERATION.bits(), S_RAY_GENERATION);
    assert_eq!(ShaderStages::ANY_HIT.bits(), S_ANY_HIT);
    assert_eq!(ShaderStages::CLOSEST_HIT.bits(), S_CLOSEST_HIT);
    assert_eq!(ShaderStages::MISS.bits(), S_MISS);
    assert_eq!(ShaderStages::KNOWN.bits(), S_KNOWN);
    assert_eq!(ShaderStages::all().bits(), S_KNOWN);
    assert!(ShaderStages::empty().is_empty());
    assert_eq!(
        ShaderStages::from_bits(S_VERTEX | S_MESH | S_MISS),
        Some(ShaderStages(S_VERTEX | S_MESH | S_MISS))
    );
    assert_eq!(ShaderStages::from_bits(1 << 31), None);
    assert!(ShaderStages(1 << 31).contains_unknown_bits());
    assert!(!ShaderStages(S_KNOWN).contains_unknown_bits());
    assert_eq!(
        ShaderStages::from_bits_truncate(S_KNOWN | (1 << 31)).bits(),
        S_KNOWN
    );
    assert_eq!(
        ShaderStages::VERTEX_FRAGMENT.intersection(ShaderStages::FRAGMENT).bits(),
        S_FRAGMENT
    );
    assert_eq!(
        ShaderStages(S_KNOWN).difference(ShaderStages::COMPUTE).bits(),
        S_KNOWN & !S_COMPUTE
    );
    assert_eq!(ShaderStages::VERTEX.union(ShaderStages::COMPUTE).bits(), S_VERTEX | S_COMPUTE);
}

// ===========================================================================
// Vertex oracle
// ===========================================================================

/// `naga-types` `VertexFormat::size()` table, transcribed from the 31.0.1
/// `naga-types` crate (the `wgpu-types` 31.0.1 re-export) and the port's
/// hard-coded table. Not derived from the port.
fn oracle_vertex_size(format: VertexFormat) -> u64 {
    use VertexFormat as V;
    match format {
        V::Uint8 | V::Sint8 | V::Unorm8 | V::Snorm8 => 1,
        V::Uint8x2
        | V::Sint8x2
        | V::Unorm8x2
        | V::Snorm8x2
        | V::Uint16
        | V::Sint16
        | V::Unorm16
        | V::Snorm16
        | V::Float16 => 2,
        V::Uint8x4
        | V::Sint8x4
        | V::Unorm8x4
        | V::Snorm8x4
        | V::Uint16x2
        | V::Sint16x2
        | V::Unorm16x2
        | V::Snorm16x2
        | V::Float16x2
        | V::Float32
        | V::Uint32
        | V::Sint32
        | V::Unorm10_10_10_2
        | V::Unorm8x4Bgra
        | V::Snorm10_10_10_2 => 4,
        V::Uint16x4
        | V::Sint16x4
        | V::Unorm16x4
        | V::Snorm16x4
        | V::Float16x4
        | V::Float32x2
        | V::Uint32x2
        | V::Sint32x2
        | V::Float64 => 8,
        V::Float32x3 | V::Uint32x3 | V::Sint32x3 => 12,
        V::Float32x4 | V::Uint32x4 | V::Sint32x4 | V::Float64x2 => 16,
        V::Float64x3 => 24,
        V::Float64x4 => 32,
    }
}

fn oracle_is_float64(format: VertexFormat) -> bool {
    matches!(
        format,
        VertexFormat::Float64
            | VertexFormat::Float64x2
            | VertexFormat::Float64x3
            | VertexFormat::Float64x4
    )
}

fn oracle_vertex_steps(
    buffers: &[Option<VertexBufferLayout>],
    limits: &Limits,
    features: u32,
) -> Result<Vec<Option<VertexStep>>, VertexValidationError> {
    use VertexValidationError as E;

    if buffers.len() as u64 > limits.max_vertex_buffers as u64 {
        return Err(E::TooManyVertexBuffers {
            given: buffers.len() as u32,
            limit: limits.max_vertex_buffers,
        });
    }

    let mut steps: Vec<Option<VertexStep>> = Vec::new();
    let mut seen: Vec<u32> = Vec::new();
    let mut total: u64 = 0;

    let mut i: usize = 0;
    while i < buffers.len() {
        let layout = match &buffers[i] {
            None => {
                steps.push(None);
                i += 1;
                continue;
            }
            Some(layout) => layout,
        };

        if layout.array_stride > limits.max_vertex_buffer_array_stride as u64 {
            return Err(E::VertexStrideTooLarge {
                index: i as u32,
                given: layout.array_stride,
                limit: limits.max_vertex_buffer_array_stride,
            });
        }
        if layout.array_stride % 4 != 0 {
            return Err(E::UnalignedVertexStride {
                index: i as u32,
                stride: layout.array_stride,
            });
        }
        let max_stride: u64 = if layout.array_stride == 0 {
            limits.max_vertex_buffer_array_stride as u64
        } else {
            layout.array_stride
        };

        let mut last_stride: u64 = 0;
        let mut a: usize = 0;
        while a < layout.attributes.len() {
            let attribute = &layout.attributes[a];
            let size = oracle_vertex_size(attribute.format);
            let end = match attribute.offset.checked_add(size) {
                Some(end) => end,
                None => u64::MAX,
            };
            if end > max_stride {
                return Err(E::VertexAttributeStrideTooLarge {
                    location: attribute.shader_location,
                    given: end,
                    limit: max_stride,
                });
            }
            let alignment = if size < 4 { size } else { 4 };
            if attribute.offset % alignment != 0 {
                return Err(E::InvalidVertexAttributeOffset {
                    location: attribute.shader_location,
                    offset: attribute.offset,
                });
            }
            if attribute.shader_location >= limits.max_vertex_attributes {
                return Err(E::VertexAttributeLocationTooLarge {
                    given: attribute.shader_location,
                    limit: limits.max_vertex_attributes,
                });
            }
            if end > last_stride {
                last_stride = end;
            }
            a += 1;
        }

        steps.push(Some(VertexStep {
            stride: layout.array_stride,
            last_stride,
            mode: layout.step_mode,
        }));

        a = 0;
        while a < layout.attributes.len() {
            let attribute = &layout.attributes[a];
            if attribute.offset >= 0x1000_0000 {
                return Err(E::InvalidVertexAttributeOffset {
                    location: attribute.shader_location,
                    offset: attribute.offset,
                });
            }
            if oracle_is_float64(attribute.format) && (features & F_VERTEX_64BIT) == 0 {
                return Err(E::MissingFeatures(Features(F_VERTEX_64BIT)));
            }
            if seen.contains(&attribute.shader_location) {
                return Err(E::ShaderLocationClash(attribute.shader_location));
            }
            seen.push(attribute.shader_location);
            a += 1;
        }

        total = total.saturating_add(layout.attributes.len() as u64);
        i += 1;
    }

    if total > limits.max_vertex_attributes as u64 {
        return Err(E::TooManyVertexAttributes {
            given: total as u32,
            limit: limits.max_vertex_attributes,
        });
    }
    Ok(steps)
}

fn vattr(format: VertexFormat, offset: u64, shader_location: u32) -> VertexAttribute {
    VertexAttribute {
        format,
        offset,
        shader_location,
    }
}

#[test]
fn vertex_matrix_matches_independent_oracle() {
    use VertexFormat as V;

    let formats = [
        V::Uint8,
        V::Uint8x2,
        V::Uint16,
        V::Float16,
        V::Float32,
        V::Float32x3,
        V::Float32x4,
        V::Float64,
        V::Float64x2,
        V::Float64x3,
        V::Float64x4,
        V::Unorm10_10_10_2,
        V::Unorm8x4Bgra,
        V::Snorm10_10_10_2,
        V::Uint32,
        V::Sint8,
        V::Unorm8,
        V::Float16x4,
        V::Float32x2,
    ];
    let strides = [
        0u64, 1, 2, 3, 4, 8, 12, 16, 24, 32, 64, 256, 2048, 4096, u64::MAX,
    ];
    let offsets = [
        0u64,
        1,
        2,
        3,
        4,
        8,
        12,
        16,
        0x0FFF_FFF8,
        0x1000_0000,
        0x1000_0004,
        u64::MAX - 3,
        u64::MAX,
    ];
    let locations = [0u32, 1, 2, 3, 4, 15, 16, 17, 100, u32::MAX];
    let max_buffers = [0u32, 1, 2, 4, 8, 16];
    let max_strides = [0u32, 4, 16, 64, 2048, 0x1000_0000, u32::MAX];
    let max_attrs = [0u32, 1, 2, 4, 16, 64];

    let mut rng = Rng::new(0x5eed_1234_abcd_0031);
    let mut accepted = 0usize;
    let samples = 25_000usize;

    for sample in 0..samples {
        let mut limits = Limits::defaults();
        match rng.below(10) {
            0..=5 => {}
            6..=7 => {
                limits.max_vertex_buffers = rng.pick(&max_buffers);
                limits.max_vertex_buffer_array_stride = rng.pick(&max_strides);
                limits.max_vertex_attributes = rng.pick(&max_attrs);
            }
            _ => {
                // Huge limits, so the second-pass offset threshold and the
                // 64-bit feature/duplicate checks dominate.
                limits.max_vertex_buffers = 16;
                limits.max_vertex_buffer_array_stride = 0x1000_0000;
                limits.max_vertex_attributes = 64;
            }
        }
        let features = if rng.chance(60) {
            F_VERTEX_64BIT
        } else {
            0
        };

        let buffer_count = match rng.below(10) {
            0..=6 => rng.below(6),
            _ => rng.below(11),
        };
        let mut buffers: Vec<Option<VertexBufferLayout>> = Vec::new();
        let mut b = 0;
        while b < buffer_count {
            if rng.chance(25) {
                buffers.push(None);
                b += 1;
                continue;
            }
            let attribute_count = match rng.below(10) {
                0..=3 => 0,
                4..=7 => rng.below(3),
                _ => rng.below(6),
            };
            let mut attributes: Vec<VertexAttribute> = Vec::new();
            let mut a = 0;
            while a < attribute_count {
                attributes.push(vattr(
                    rng.pick(&formats),
                    rng.pick(&offsets),
                    rng.pick(&locations),
                ));
                a += 1;
            }
            buffers.push(Some(VertexBufferLayout {
                array_stride: rng.pick(&strides),
                step_mode: if rng.chance(50) {
                    VertexStepMode::Vertex
                } else {
                    VertexStepMode::Instance
                },
                attributes,
            }));
            b += 1;
        }

        let context = VertexValidationContext {
            limits: limits.clone(),
            features: Features(features),
        };
        let expected = oracle_vertex_steps(&buffers, &limits, features);
        let got = validate_vertex_steps(&buffers, &context);
        assert_eq!(
            got, expected,
            "vertex matrix sample {}: buffers={:?} limits={:?} features={:#x}",
            sample, buffers, limits, features
        );
        if got.is_ok() {
            accepted += 1;
        }
    }

    assert!(
        accepted > 100,
        "expected a meaningful number of accepted vertex layouts, got {}",
        accepted
    );
    assert!(accepted < samples, "expected rejected layouts in the matrix");
}

#[test]
fn vertex_oracle_edges_are_pinned() {
    use VertexFormat as V;
    let default = VertexValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
    };

    // Empty layouts / None slots: valid, steps preserve positions.
    let steps = validate_vertex_steps(&[None, None], &default).expect("None slots are valid");
    assert_eq!(steps, vec![None, None]);
    let steps = validate_vertex_steps(
        &[
            None,
            Some(VertexBufferLayout {
                array_stride: 8,
                step_mode: VertexStepMode::Instance,
                attributes: vec![vattr(V::Float32x2, 0, 3)],
            }),
            None,
        ],
        &default,
    )
    .expect("valid layout");
    assert_eq!(
        steps,
        vec![
            None,
            Some(VertexStep {
                stride: 8,
                last_stride: 8,
                mode: VertexStepMode::Instance,
            }),
            None
        ]
    );

    // Zero stride uses the stride limit as max_stride.
    let zero_stride = VertexValidationContext {
        limits: {
            let mut l = Limits::defaults();
            l.max_vertex_buffer_array_stride = 16;
            l
        },
        features: Features::empty(),
    };
    assert_eq!(
        validate_vertex_steps(
            &[Some(VertexBufferLayout {
                array_stride: 0,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![vattr(V::Float32x4, 0, 0)],
            })],
            &zero_stride
        ),
        Ok(vec![Some(VertexStep {
            stride: 0,
            last_stride: 16,
            mode: VertexStepMode::Vertex,
        })])
    );

    // The port's documented overflow adaptation: offset + size overflowing
    // u64 is a VertexAttributeStrideTooLarge with given = u64::MAX.
    let huge = VertexValidationContext {
        limits: {
            let mut l = Limits::defaults();
            l.max_vertex_buffer_array_stride = u32::MAX;
            l
        },
        features: Features::empty(),
    };
    assert_eq!(
        validate_vertex_steps(
            &[Some(VertexBufferLayout {
                array_stride: 16,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![vattr(V::Float32, u64::MAX, 0)],
            })],
            &huge
        ),
        Err(VertexValidationError::VertexAttributeStrideTooLarge {
            location: 0,
            given: u64::MAX,
            limit: 16,
        })
    );

    // The second-pass 0x10000000 offset bound needs a stride/limit large
    // enough for offset + size to pass the first pass.
    let wide = VertexValidationContext {
        limits: {
            let mut l = Limits::defaults();
            l.max_vertex_buffer_array_stride = 0x1000_0008;
            l
        },
        features: Features::empty(),
    };
    assert_eq!(
        validate_vertex_steps(
            &[Some(VertexBufferLayout {
                array_stride: 0x1000_0008,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![vattr(V::Float32, 0x1000_0000, 0)],
            })],
            &wide
        ),
        Err(VertexValidationError::InvalidVertexAttributeOffset {
            location: 0,
            offset: 0x1000_0000,
        })
    );

    // Duplicate location across buffers, after the first pass of the second
    // buffer: binding 0's first-pass error wins over the clash.
    let dup = validate_vertex_steps(
        &[
            Some(VertexBufferLayout {
                array_stride: 4,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![vattr(V::Float32, 0, 5)],
            }),
            Some(VertexBufferLayout {
                array_stride: 4,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![vattr(V::Float32, 0, 5)],
            }),
        ],
        &default,
    );
    assert_eq!(dup, Err(VertexValidationError::ShaderLocationClash(5)));
}

// ===========================================================================
// Bind-group layout entry oracle
// ===========================================================================

fn oracle_bgl_entry(
    entry: &BindGroupLayoutEntry,
    max_bindings: u32,
    features: u32,
    downlevel: u32,
    format_flags: u32,
) -> Result<(), CreateBindGroupLayoutError> {
    use BindGroupLayoutEntryError as E;
    use CreateBindGroupLayoutError as CE;

    if entry.binding >= max_bindings {
        return Err(CE::InvalidBindingIndex {
            binding: entry.binding,
            maximum: max_bindings,
        });
    }

    let mut required_features: u32 = 0;
    let mut required_downlevel: u32 = 0;

    let (array_feature, writable_storage): (Option<u32>, bool) = match entry.ty {
        BindingType::Buffer { ty, .. } => match ty {
            BufferBindingType::Uniform => (Some(F_BUFFER_ARRAY), false),
            BufferBindingType::Storage { read_only } => (
                Some(F_BUFFER_ARRAY | F_STORAGE_RESOURCE_ARRAY),
                !read_only,
            ),
        },
        BindingType::Sampler(_) => (Some(F_TEXTURE_ARRAY), false),
        BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled,
        } => {
            if multisampled
                && matches!(sample_type, TextureSampleType::Float { filterable: true })
            {
                return Err(CE::Entry {
                    binding: entry.binding,
                    error: E::SampleTypeFloatFilterableBindingMultisampled,
                });
            }
            if multisampled && view_dimension != View::D2 {
                return Err(CE::Entry {
                    binding: entry.binding,
                    error: E::Non2DMultisampled(view_dimension),
                });
            }
            (Some(F_TEXTURE_ARRAY), false)
        }
        BindingType::StorageTexture {
            access,
            format,
            view_dimension,
        } => {
            if view_dimension == View::Cube || view_dimension == View::CubeArray {
                return Err(CE::Entry {
                    binding: entry.binding,
                    error: E::StorageTextureCube,
                });
            }
            if access == StorageTextureAccess::Atomic && (features & F_TEXTURE_ATOMIC) == 0 {
                return Err(CE::Entry {
                    binding: entry.binding,
                    error: E::StorageTextureAtomic,
                });
            }
            let required_flag = match access {
                StorageTextureAccess::WriteOnly => FF_STORAGE_WO,
                StorageTextureAccess::ReadOnly => FF_STORAGE_RO,
                StorageTextureAccess::ReadWrite => FF_STORAGE_RW,
                StorageTextureAccess::Atomic => FF_STORAGE_ATOMIC,
            };
            if (format_flags & required_flag) == 0 {
                return Err(CE::UnsupportedStorageTextureAccess {
                    binding: entry.binding,
                    access,
                    format,
                });
            }
            if access == StorageTextureAccess::Atomic {
                required_features |= F_TEXTURE_ATOMIC;
            }
            (
                Some(F_TEXTURE_ARRAY | F_STORAGE_RESOURCE_ARRAY),
                access != StorageTextureAccess::ReadOnly,
            )
        }
        BindingType::AccelerationStructure { vertex_return } => {
            // Upstream `require_acceleration_structures`: either ray feature.
            // The port reports the full missing disjunction when neither bit
            // is set (documented deviation, same as buffer.rs).
            if (features & (F_RAY_QUERY | F_RAY)) == 0 {
                return Err(CE::Entry {
                    binding: entry.binding,
                    error: E::MissingFeatures(Features(F_RAY_QUERY | F_RAY)),
                });
            }
            if vertex_return && (features & F_VERTEX_RETURN) == 0 {
                return Err(CE::Entry {
                    binding: entry.binding,
                    error: E::MissingFeatures(Features(F_VERTEX_RETURN)),
                });
            }
            (Some(F_AS_ARRAY), false)
        }
        BindingType::ExternalTexture => {
            if (features & F_EXTERNAL) == 0 {
                return Err(CE::Entry {
                    binding: entry.binding,
                    error: E::MissingFeatures(Features(F_EXTERNAL)),
                });
            }
            (None, false)
        }
    };

    if entry.count.is_some() {
        match array_feature {
            Some(feature) => required_features |= feature,
            None => {
                return Err(CE::Entry {
                    binding: entry.binding,
                    error: E::ArrayUnsupported,
                });
            }
        }
    }

    let visibility = entry.visibility.bits();
    if (visibility & !S_KNOWN) != 0 {
        return Err(CE::InvalidVisibility(entry.visibility));
    }
    if (visibility & (S_TASK | S_MESH)) != 0 {
        required_features |= F_MESH;
    }
    if (visibility & (S_RAY_GENERATION | S_ANY_HIT | S_CLOSEST_HIT | S_MISS)) != 0 {
        required_features |= F_RAY;
    }
    if (visibility & S_VERTEX) != 0 {
        if writable_storage {
            required_features |= F_VERTEX_WRITABLE;
        }
        if matches!(
            entry.ty,
            BindingType::Buffer {
                ty: BufferBindingType::Storage { .. },
                ..
            }
        ) {
            required_downlevel |= D_VERTEX_STORAGE;
        }
    }
    if writable_storage && (visibility & S_FRAGMENT) != 0 {
        required_downlevel |= D_FRAGMENT_WRITABLE;
    }

    let missing_features = required_features & !features;
    if missing_features != 0 {
        return Err(CE::Entry {
            binding: entry.binding,
            error: E::MissingFeatures(Features(missing_features)),
        });
    }
    let missing_downlevel = required_downlevel & !downlevel;
    if missing_downlevel != 0 {
        return Err(CE::Entry {
            binding: entry.binding,
            error: E::MissingDownlevelFlags(DownlevelFlags(missing_downlevel)),
        });
    }
    Ok(())
}

fn oracle_bgl_layout(
    entries: &[BindGroupLayoutEntry],
    max_bindings: u32,
    features: u32,
    downlevel: u32,
    format_flags: u32,
) -> Result<(), CreateBindGroupLayoutError> {
    // EntryMap::from_entries: duplicate detection in slice order, before any
    // per-entry validation; then `inner.sort_unstable_keys()`; then
    // create_bind_group_layout_impl iterates `entry_map.values()` (ascending
    // binding index).
    let mut seen: Vec<u32> = Vec::new();
    let mut i = 0;
    while i < entries.len() {
        if seen.contains(&entries[i].binding) {
            return Err(CreateBindGroupLayoutError::ConflictBinding(
                entries[i].binding,
            ));
        }
        seen.push(entries[i].binding);
        i += 1;
    }
    let mut order: Vec<usize> = Vec::new();
    i = 0;
    while i < entries.len() {
        order.push(i);
        i += 1;
    }
    order.sort_by_key(|&idx| entries[idx].binding);
    for idx in order {
        oracle_bgl_entry(
            &entries[idx],
            max_bindings,
            features,
            downlevel,
            format_flags,
        )?;
    }

    // Upstream's BindingTypeMaxCountValidator::validate_binding_arrays pass.
    // Count limits are permissive in this matrix (see `random_bgl_context`);
    // these two conflicts are the remaining whole-layout checks.
    let mut has_bindless = false;
    let mut has_dynamic_nonarray = false;
    let mut has_uniform_nonarray = false;
    i = 0;
    while i < entries.len() {
        if entries[i].count.is_some() {
            has_bindless = true;
        } else {
            match entries[i].ty {
                BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset,
                    ..
                } => {
                    has_uniform_nonarray = true;
                    if has_dynamic_offset {
                        has_dynamic_nonarray = true;
                    }
                }
                BindingType::Buffer {
                    ty: BufferBindingType::Storage { .. },
                    has_dynamic_offset,
                    ..
                } => {
                    if has_dynamic_offset {
                        has_dynamic_nonarray = true;
                    }
                }
                BindingType::ExternalTexture => {
                    // Conservative 1 uniform buffer per external texture.
                    has_uniform_nonarray = true;
                }
                _ => {}
            }
        }
        i += 1;
    }
    if has_bindless && has_dynamic_nonarray {
        return Err(
            CreateBindGroupLayoutError::ContainsBothBindingArrayAndDynamicOffsetArray,
        );
    }
    if has_bindless && has_uniform_nonarray {
        return Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer);
    }
    Ok(())
}

fn random_binding_type(rng: &mut Rng) -> BindingType {
    match rng.below(12) {
        0 => BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: rng.chance(50),
            min_binding_size: None,
        },
        1 => BindingType::Buffer {
            ty: BufferBindingType::Storage {
                read_only: rng.chance(50),
            },
            has_dynamic_offset: rng.chance(50),
            min_binding_size: Some(0),
        },
        2 => BindingType::Sampler(rng.pick(&[
            SamplerBindingType::Filtering,
            SamplerBindingType::NonFiltering,
            SamplerBindingType::Comparison,
        ])),
        3 | 4 => BindingType::Texture {
            sample_type: rng.pick(&[
                TextureSampleType::Float { filterable: true },
                TextureSampleType::Float { filterable: false },
                TextureSampleType::Depth,
                TextureSampleType::Sint,
                TextureSampleType::Uint,
            ]),
            view_dimension: rng.pick(&[
                View::D1,
                View::D2,
                View::D2Array,
                View::Cube,
                View::CubeArray,
                View::D3,
            ]),
            multisampled: rng.chance(40),
        },
        10 => BindingType::AccelerationStructure {
            vertex_return: rng.chance(50),
        },
        11 => BindingType::ExternalTexture,
        _ => BindingType::StorageTexture {
            access: rng.pick(&[
                StorageTextureAccess::WriteOnly,
                StorageTextureAccess::ReadOnly,
                StorageTextureAccess::ReadWrite,
                StorageTextureAccess::Atomic,
            ]),
            format: rng.pick(&[
                F::Rgba8Unorm,
                F::Rgba32Uint,
                F::R64Uint,
                F::Bc1RgbaUnorm,
                F::Rgba16Float,
            ]),
            view_dimension: rng.pick(&[
                View::D1,
                View::D2,
                View::D2Array,
                View::Cube,
                View::CubeArray,
                View::D3,
            ]),
        },
    }
}

fn random_visibility(rng: &mut Rng) -> ShaderStages {
    let stages = [
        S_VERTEX,
        S_FRAGMENT,
        S_COMPUTE,
        S_TASK,
        S_MESH,
        S_RAY_GENERATION,
        S_ANY_HIT,
        S_CLOSEST_HIT,
        S_MISS,
    ];
    let mut bits: u32 = 0;
    let mut i = 0;
    while i < stages.len() {
        if rng.chance(35) {
            bits |= stages[i];
        }
        i += 1;
    }
    if rng.chance(15) {
        bits |= 1 << 31;
    }
    ShaderStages(bits)
}

fn random_bgl_context(rng: &mut Rng) -> (BindGroupLayoutValidationContext, u32) {
    let max_bindings = rng.pick(&[1000u32, 1000, 4, 0, u32::MAX]);
    let mut limits = Limits::defaults();
    limits.max_bindings_per_bind_group = max_bindings;
    // The layout matrix checks per-entry rules and binding-array conflicts;
    // binding-count limits are covered in `tests/bind_group_tests.rs`. Raise
    // every count ceiling so this oracle does not need a second count model.
    limits.max_dynamic_uniform_buffers_per_pipeline_layout = u32::MAX;
    limits.max_dynamic_storage_buffers_per_pipeline_layout = u32::MAX;
    limits.max_sampled_textures_per_shader_stage = u32::MAX;
    limits.max_samplers_per_shader_stage = u32::MAX;
    limits.max_storage_buffers_per_shader_stage = u32::MAX;
    limits.max_storage_textures_per_shader_stage = u32::MAX;
    limits.max_uniform_buffers_per_shader_stage = u32::MAX;
    limits.max_binding_array_elements_per_shader_stage = u32::MAX;
    limits.max_binding_array_acceleration_structure_elements_per_shader_stage = u32::MAX;
    limits.max_binding_array_sampler_elements_per_shader_stage = u32::MAX;
    limits.max_acceleration_structures_per_shader_stage = u32::MAX;
    limits.max_buffers_and_acceleration_structures_per_shader_stage = u32::MAX;

    let relevant_features = [
        F_RAY,
        F_RAY_QUERY,
        F_BUFFER_ARRAY,
        F_STORAGE_RESOURCE_ARRAY,
        F_TEXTURE_ARRAY,
        F_TEXTURE_ATOMIC,
        F_VERTEX_WRITABLE,
        F_MESH,
        F_EXTERNAL,
        F_AS_ARRAY,
        F_VERTEX_RETURN,
    ];
    let mut features: u32 = 0;
    let mut i = 0;
    while i < relevant_features.len() {
        if rng.chance(55) {
            features |= relevant_features[i];
        }
        i += 1;
    }
    if rng.chance(15) {
        // Unrelated feature bits must not matter.
        features |= F_MULTIVIEW | F_SWIZZLE | F_16BIT;
    }

    let mut downlevel: u32 = 0;
    if rng.chance(50) {
        downlevel |= D_VERTEX_STORAGE;
    }
    if rng.chance(50) {
        downlevel |= D_FRAGMENT_WRITABLE;
    }
    let format_flags = if rng.chance(50) {
        FF_KNOWN
    } else {
        rng.next() as u32 & FF_KNOWN
    };

    (
        BindGroupLayoutValidationContext {
            limits,
            features: Features(features),
            downlevel: DownlevelFlags(downlevel),
            format_features: TextureFormatFeatures {
                allowed_usages: TextureUsages::all(),
                flags: TextureFormatFeatureFlags(format_flags),
            },
        },
        format_flags,
    )
}

#[test]
fn bind_group_entry_matrix_matches_independent_oracle() {
    let bindings = [0u32, 1, 2, 3, 999, 1000, 1001];
    let counts = [None, None, None, Some(0u32), Some(2), Some(4)];

    let mut rng = Rng::new(0x5eed_1234_abcd_0041);
    let mut accepted = 0usize;
    let samples = 30_000usize;

    for sample in 0..samples {
        let entry = BindGroupLayoutEntry {
            binding: rng.pick(&bindings),
            visibility: random_visibility(&mut rng),
            ty: random_binding_type(&mut rng),
            count: rng.pick(&counts),
        };
        let (ctx, format_flags) = random_bgl_context(&mut rng);

        let expected = oracle_bgl_entry(
            &entry,
            ctx.limits.max_bindings_per_bind_group,
            ctx.features.bits(),
            ctx.downlevel.bits(),
            format_flags,
        );
        let got = validate_bind_group_layout_entry(&entry, &ctx);
        assert_eq!(
            got, expected,
            "bgl entry matrix sample {}: entry={:?} ctx={:?}",
            sample, entry, ctx
        );
        if got.is_ok() {
            accepted += 1;
        }
    }

    assert!(
        accepted > 100,
        "expected a meaningful number of accepted entries, got {}",
        accepted
    );
    assert!(accepted < samples, "expected rejected entries in the matrix");
}

#[test]
fn bind_group_layout_matrix_matches_independent_oracle() {
    let bindings = [0u32, 1, 2, 3, 4];

    let mut rng = Rng::new(0x5eed_1234_abcd_0042);
    let mut accepted = 0usize;
    let samples = 20_000usize;

    for sample in 0..samples {
        let count = rng.below(6);
        let mut entries: Vec<BindGroupLayoutEntry> = Vec::new();
        let mut i = 0;
        while i < count {
            entries.push(BindGroupLayoutEntry {
                binding: rng.pick(&bindings),
                visibility: random_visibility(&mut rng),
                ty: random_binding_type(&mut rng),
                count: if rng.chance(30) {
                    Some(rng.below(4) as u32)
                } else {
                    None
                },
            });
            i += 1;
        }
        let (ctx, format_flags) = random_bgl_context(&mut rng);
        let expected = oracle_bgl_layout(
            &entries,
            ctx.limits.max_bindings_per_bind_group,
            ctx.features.bits(),
            ctx.downlevel.bits(),
            format_flags,
        );
        let got = validate_bind_group_layout(&entries, &ctx);
        assert_eq!(
            got, expected,
            "bgl layout matrix sample {}: entries={:?} ctx={:?}",
            sample, entries, ctx
        );
        if got.is_ok() {
            accepted += 1;
        }
    }

    assert!(
        accepted > 100,
        "expected accepted layouts in the matrix, got {}",
        accepted
    );
    assert!(accepted < samples, "expected rejected layouts in the matrix");
}

/// Regression test for the batch-2 review finding B2-1.
///
/// Upstream `bgl::EntryMap::from_entries` builds a `FastIndexMap` in slice
/// order (duplicate check) and then calls `inner.sort_unstable_keys()`;
/// `create_bind_group_layout_impl` iterates `entry_map.values()`, so per-entry
/// validation happens in **ascending binding index order**, not slice order.
/// See the audit report for the upstream source evidence.
#[test]
fn bind_group_layout_validates_in_ascending_binding_order() {
    use BindGroupLayoutEntryError as E;
    use CreateBindGroupLayoutError as CE;

    let mut features = F_RAY
        | F_BUFFER_ARRAY
        | F_STORAGE_RESOURCE_ARRAY
        | F_TEXTURE_ARRAY
        | F_TEXTURE_ATOMIC
        | F_VERTEX_WRITABLE
        | F_MESH;
    features |= F_MULTISAMPLE_ARRAY; // unrelated
    let ctx = BindGroupLayoutValidationContext {
        limits: Limits::defaults(),
        features: Features(features),
        downlevel: DownlevelFlags(D_VERTEX_STORAGE | D_FRAGMENT_WRITABLE),
        format_features: TextureFormatFeatures {
            allowed_usages: TextureUsages::all(),
            flags: TextureFormatFeatureFlags(FF_KNOWN),
        },
    };

    // Binding 5 is an invalid visibility; binding 2 is a multisampled
    // filterable Float texture. Upstream sorts by binding index, so binding 2
    // (a lower index) is validated first.
    let bad_visibility = ShaderStages(S_VERTEX | (1 << 31));
    let bad_texture = BindGroupLayoutEntry {
        binding: 2,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: true },
            view_dimension: View::D2,
            multisampled: true,
        },
        count: None,
    };
    let bad_vis_entry = BindGroupLayoutEntry {
        binding: 5,
        visibility: bad_visibility,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };

    assert_eq!(
        validate_bind_group_layout(&[bad_vis_entry, bad_texture], &ctx),
        Err(CE::Entry {
            binding: 2,
            error: E::SampleTypeFloatFilterableBindingMultisampled,
        })
    );
    assert_eq!(
        validate_bind_group_layout(&[bad_texture, bad_vis_entry], &ctx),
        Err(CE::Entry {
            binding: 2,
            error: E::SampleTypeFloatFilterableBindingMultisampled,
        })
    );

    // Binding 1 is a storage texture Cube (type-level); binding 0 is an
    // InvalidBindingIndex when the limit is 4. Sorted: binding 0's index limit
    // is checked first.
    let mut tight = ctx.clone();
    tight.limits.max_bindings_per_bind_group = 4;
    let cube_storage = BindGroupLayoutEntry {
        binding: 3,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::StorageTexture {
            access: StorageTextureAccess::ReadWrite,
            format: F::Rgba8Unorm,
            view_dimension: View::Cube,
        },
        count: None,
    };
    let over_limit = BindGroupLayoutEntry {
        binding: 4,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Sampler(SamplerBindingType::Filtering),
        count: None,
    };
    assert_eq!(
        validate_bind_group_layout(&[over_limit, cube_storage], &tight),
        Err(CE::Entry {
            binding: 3,
            error: E::StorageTextureCube,
        })
    );

    // Duplicate detection still runs before sorting, in slice order.
    let dup_a = BindGroupLayoutEntry {
        binding: 1,
        visibility: bad_visibility,
        ty: BindingType::Sampler(SamplerBindingType::Filtering),
        count: None,
    };
    let dup_b = BindGroupLayoutEntry {
        binding: 1,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Sampler(SamplerBindingType::Filtering),
        count: None,
    };
    assert_eq!(
        validate_bind_group_layout(&[dup_a, dup_b], &ctx),
        Err(CE::ConflictBinding(1))
    );
}

// ===========================================================================
// Dynamic-offset oracle
// ===========================================================================

fn oracle_dynamic(
    group: u32,
    offsets: &[u32],
    data: &[BindGroupDynamicBindingData],
    limits: &Limits,
) -> Result<(), BindError> {
    use BindError as E;

    if data.len() != offsets.len() {
        return Err(E::MismatchedDynamicOffsetCount {
            group,
            expected: data.len(),
            actual: offsets.len(),
        });
    }

    let mut idx: usize = 0;
    while idx < data.len() {
        let info = &data[idx];
        let offset = offsets[idx];
        let (alignment, limit_name) = match info.binding_type {
            BufferBindingType::Uniform => (
                limits.min_uniform_buffer_offset_alignment,
                "min_uniform_buffer_offset_alignment",
            ),
            BufferBindingType::Storage { .. } => (
                limits.min_storage_buffer_offset_alignment,
                "min_storage_buffer_offset_alignment",
            ),
        };
        let aligned = if alignment == 0 {
            offset == 0
        } else {
            offset % alignment == 0
        };
        if !aligned {
            return Err(E::UnalignedDynamicBinding {
                group,
                binding: info.binding_idx,
                idx,
                offset,
                alignment,
                limit_name,
            });
        }
        if offset as u64 > info.maximum_dynamic_offset {
            return Err(E::DynamicBindingOutOfBounds {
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

#[test]
fn dynamic_bindings_matrix_matches_independent_oracle() {
    let offsets_pool = [
        0u32, 1, 32, 64, 128, 255, 256, 257, 512, 1024, 65536, u32::MAX - 255, u32::MAX,
    ];
    let maximums = [0u64, 1, 256, 1024, 65536, u32::MAX as u64, u64::MAX];
    let buffer_sizes = [0u64, 16, 256, 1024, 1 << 20, 1 << 40];
    let alignments = [0u32, 1, 32, 64, 256, 65536];
    let groups = [0u32, 3, 7];

    let mut rng = Rng::new(0x5eed_1234_abcd_0051);
    let mut accepted = 0usize;
    let samples = 20_000usize;

    for sample in 0..samples {
        let data_len = rng.below(5);
        let offsets_len = if rng.chance(80) {
            data_len
        } else {
            rng.below(6)
        };
        let mut data: Vec<BindGroupDynamicBindingData> = Vec::new();
        let mut i = 0;
        while i < data_len {
            let start = rng.next() % 4096;
            let end = start + (rng.next() % 2048);
            data.push(BindGroupDynamicBindingData {
                binding_idx: rng.pick(&[0u32, 1, 2, 7]),
                buffer_size: rng.pick(&buffer_sizes),
                binding_range_start: start,
                binding_range_end: end,
                maximum_dynamic_offset: rng.pick(&maximums),
                binding_type: rng.pick(&[
                    BufferBindingType::Uniform,
                    BufferBindingType::Storage { read_only: true },
                    BufferBindingType::Storage { read_only: false },
                ]),
            });
            i += 1;
        }
        let mut offsets: Vec<u32> = Vec::new();
        i = 0;
        while i < offsets_len {
            offsets.push(rng.pick(&offsets_pool));
            i += 1;
        }
        let mut limits = Limits::defaults();
        limits.min_uniform_buffer_offset_alignment = rng.pick(&alignments);
        limits.min_storage_buffer_offset_alignment = rng.pick(&alignments);
        let group = rng.pick(&groups);

        let expected = oracle_dynamic(group, &offsets, &data, &limits);
        let got = validate_dynamic_bindings(group, &offsets, &data, &limits);
        assert_eq!(
            got, expected,
            "dynamic matrix sample {}: group={} offsets={:?} data={:?} limits_align=({},{})",
            sample,
            group,
            offsets,
            data,
            limits.min_uniform_buffer_offset_alignment,
            limits.min_storage_buffer_offset_alignment
        );
        if got.is_ok() {
            accepted += 1;
        }
    }

    assert!(
        accepted > 100,
        "expected accepted dynamic offsets, got {}",
        accepted
    );
    assert!(accepted < samples, "expected rejected dynamic offsets");
}

// ===========================================================================
// Texture view oracle
// ===========================================================================

// FormatAspects bit masks (local layout of the port's FormatAspects; the
// semantics of COLOR/DEPTH/STENCIL/PLANE_0/PLANE_1 match wgpu-hal).
const FA_COLOR: u8 = 1 << 0;
const FA_DEPTH: u8 = 1 << 1;
const FA_STENCIL: u8 = 1 << 2;
const FA_PLANE_0: u8 = 1 << 3;
const FA_PLANE_1: u8 = 1 << 4;
const FA_PLANE_2: u8 = 1 << 5;

const VIEW_FORMATS: [F; 19] = [
    F::Rgba8Unorm,
    F::Rgba8UnormSrgb,
    F::Bgra8Unorm,
    F::Bgra8UnormSrgb,
    F::Rgba16Float,
    F::R8Unorm,
    F::Rg8Unorm,
    F::Rg16Unorm,
    F::R16Unorm,
    F::R64Uint,
    F::Depth16Unorm,
    F::Depth24Plus,
    F::Depth32Float,
    F::Depth24PlusStencil8,
    F::Depth32FloatStencil8,
    F::Stencil8,
    F::NV12,
    F::P010,
    F::Bc1RgbaUnorm,
];

fn v_is_multi(format: F) -> bool {
    matches!(format, F::NV12 | F::P010)
}

fn v_aspects(format: F) -> u8 {
    match format {
        F::Stencil8 => FA_STENCIL,
        F::Depth16Unorm | F::Depth24Plus | F::Depth32Float => FA_DEPTH,
        F::Depth24PlusStencil8 | F::Depth32FloatStencil8 => FA_DEPTH | FA_STENCIL,
        F::NV12 | F::P010 => FA_PLANE_0 | FA_PLANE_1,
        _ => FA_COLOR,
    }
}

fn v_required(format: F) -> u32 {
    match format {
        F::R16Unorm | F::Rg16Unorm => F_16BIT,
        F::Bc1RgbaUnorm => F_BC,
        F::NV12 => F_NV12,
        F::P010 => F_P010,
        F::R64Uint => F_INT64,
        F::Depth32FloatStencil8 => F_DEPTH32F_STENCIL8,
        _ => 0,
    }
}

/// `TextureFormat::aspect_specific_format` for the audit formats.
fn v_aspect_specific(format: F, aspect: A) -> Option<F> {
    if aspect == A::All {
        return if v_is_multi(format) {
            None
        } else {
            Some(format)
        };
    }
    match (format, aspect) {
        (F::Stencil8, A::StencilOnly) => Some(F::Stencil8),
        (F::Depth16Unorm, A::DepthOnly) => Some(F::Depth16Unorm),
        (F::Depth24Plus, A::DepthOnly) => Some(F::Depth24Plus),
        (F::Depth32Float, A::DepthOnly) => Some(F::Depth32Float),
        (F::Depth24PlusStencil8, A::StencilOnly) => Some(F::Stencil8),
        (F::Depth24PlusStencil8, A::DepthOnly) => Some(F::Depth24Plus),
        (F::Depth32FloatStencil8, A::StencilOnly) => Some(F::Stencil8),
        (F::Depth32FloatStencil8, A::DepthOnly) => Some(F::Depth32Float),
        (F::NV12, A::Plane0) => Some(F::R8Unorm),
        (F::NV12, A::Plane1) => Some(F::Rg8Unorm),
        (F::P010, A::Plane0) => Some(F::R16Unorm),
        (F::P010, A::Plane1) => Some(F::Rg16Unorm),
        _ => None,
    }
}

fn v_aspect_mask(aspect: A) -> u8 {
    match aspect {
        A::All => FA_COLOR | FA_DEPTH | FA_STENCIL | FA_PLANE_0 | FA_PLANE_1 | FA_PLANE_2,
        A::DepthOnly => FA_DEPTH,
        A::StencilOnly => FA_STENCIL,
        A::Plane0 => FA_PLANE_0,
        A::Plane1 => FA_PLANE_1,
        A::Plane2 => FA_PLANE_2,
    }
}

fn v_aspects_new(format: F, aspect: A) -> u8 {
    v_aspects(format) & v_aspect_mask(aspect)
}

fn v_aspect_to_plane(aspect: A) -> Option<u32> {
    match aspect {
        A::Plane0 => Some(0),
        A::Plane1 => Some(1),
        A::Plane2 => Some(2),
        _ => None,
    }
}

fn v_ds_component(view_format: F, texture_format: F) -> bool {
    matches!(
        (texture_format, view_format),
        (F::Depth24PlusStencil8, F::Depth24Plus | F::Stencil8)
            | (F::Depth32FloatStencil8, F::Depth32Float | F::Stencil8)
    )
}

fn oracle_array_layer_count(texture: &TextureDescriptor) -> u32 {
    match texture.dimension {
        Dim::D1 | Dim::D3 => 1,
        Dim::D2 => texture.size.depth_or_array_layers,
    }
}

fn oracle_default_view_dimension(texture: &TextureDescriptor) -> View {
    match texture.dimension {
        Dim::D1 => View::D1,
        Dim::D3 => View::D3,
        Dim::D2 => {
            if oracle_array_layer_count(texture) == 1 {
                View::D2
            } else {
                View::D2Array
            }
        }
    }
}

fn oracle_compatible_texture_dimension(view: View) -> Dim {
    match view {
        View::D1 => Dim::D1,
        View::D2 | View::D2Array | View::Cube | View::CubeArray => Dim::D2,
        View::D3 => Dim::D3,
    }
}

fn oracle_swizzle_identity(swizzle: TextureComponentSwizzle) -> bool {
    swizzle.r == ComponentSwizzle::R
        && swizzle.g == ComponentSwizzle::G
        && swizzle.b == ComponentSwizzle::B
        && swizzle.a == ComponentSwizzle::A
}

fn oracle_mip_size(size: Extent3d, dim: Dim, level: u32) -> Extent3d {
    let shr = |v: u32| -> u32 {
        let s = if level >= 32 { 0 } else { v >> level };
        if s < 1 {
            1
        } else {
            s
        }
    };
    match dim {
        Dim::D1 => Extent3d {
            width: shr(size.width),
            height: 1,
            depth_or_array_layers: 1,
        },
        Dim::D2 => Extent3d {
            width: shr(size.width),
            height: shr(size.height),
            depth_or_array_layers: size.depth_or_array_layers,
        },
        Dim::D3 => Extent3d {
            width: shr(size.width),
            height: shr(size.height),
            depth_or_array_layers: shr(size.depth_or_array_layers),
        },
    }
}

/// Resolve the non-failing view defaults (`create_view_inner` defaults block).
fn oracle_view_defaults(texture: &TextureDescriptor, view: &TextureViewDescriptor) -> (F, View, u32, u32) {
    let format = match view.format {
        Some(format) => format,
        None => match v_aspect_specific(texture.format, view.range.aspect) {
            Some(aspect_format) => aspect_format,
            None => texture.format,
        },
    };
    let dimension = match view.dimension {
        Some(dimension) => dimension,
        None => oracle_default_view_dimension(texture),
    };
    let mip_level_count = match view.range.mip_level_count {
        Some(count) => count,
        None => texture
            .mip_level_count
            .saturating_sub(view.range.base_mip_level),
    };
    let array_layer_count = match view.range.array_layer_count {
        Some(count) => count,
        None => match dimension {
            View::D1 | View::D2 | View::D3 => 1,
            View::Cube => 6,
            View::D2Array | View::CubeArray => oracle_array_layer_count(texture)
                .saturating_sub(view.range.base_array_layer),
        },
    };
    (format, dimension, mip_level_count, array_layer_count)
}

fn oracle_render_extent(
    texture: &TextureDescriptor,
    view: &TextureViewDescriptor,
    resolved_usage: u32,
    dimension: View,
    mip_level_count: u32,
    array_layer_count: u32,
    aspects_bits: u8,
    features: u32,
) -> Result<Extent3d, TextureViewNotRenderableReason> {
    if (resolved_usage & T_RENDER_ATTACHMENT) == 0 {
        return Err(TextureViewNotRenderableReason::Usage(TextureUsages(
            resolved_usage,
        )));
    }
    if !matches!(dimension, View::D2 | View::D2Array | View::D3) {
        return Err(TextureViewNotRenderableReason::Dimension(dimension));
    }
    if mip_level_count != 1 {
        return Err(TextureViewNotRenderableReason::MipLevelCount(
            mip_level_count,
        ));
    }
    if array_layer_count != 1 && (features & F_MULTIVIEW) == 0 {
        return Err(TextureViewNotRenderableReason::ArrayLayerCount(
            array_layer_count,
        ));
    }
    if !v_is_multi(texture.format) && aspects_bits != v_aspects(texture.format) {
        return Err(TextureViewNotRenderableReason::Aspects(FormatAspects(
            aspects_bits,
        )));
    }
    if !oracle_swizzle_identity(view.swizzle) {
        return Err(TextureViewNotRenderableReason::Swizzle(view.swizzle));
    }

    let mip = oracle_mip_size(texture.size, texture.dimension, view.range.base_mip_level);
    let (sw, sh) = match v_aspect_to_plane(view.range.aspect) {
        Some(1) if v_is_multi(texture.format) => (2u32, 2u32),
        _ => (1u32, 1u32),
    };
    Ok(Extent3d {
        width: mip.width / sw,
        height: mip.height / sh,
        depth_or_array_layers: 1,
    })
}

fn oracle_view(
    texture: &TextureDescriptor,
    view: &TextureViewDescriptor,
    texture_view_formats: &[F],
    features: u32,
    allowed_usages: u32,
) -> Result<TextureViewInfo, CreateTextureViewError> {
    use CreateTextureViewError as E;

    // 1. swizzle feature
    if !oracle_swizzle_identity(view.swizzle) && (features & F_SWIZZLE) == 0 {
        return Err(E::MissingFeatures(Features(F_SWIZZLE)));
    }

    // 2. defaults
    let (resolved_format, resolved_dimension, resolved_mips, resolved_layers) =
        oracle_view_defaults(texture, view);

    // 3. usage
    let requested = view.usage.map(|usage| usage.bits()).unwrap_or(0);
    let texture_usage = texture.usage.bits();
    let resolved_usage: u32 = if requested == 0 {
        texture_usage
    } else if (texture_usage & requested) == requested {
        if (texture_usage & T_TRANSIENT) != 0 && texture_usage != requested {
            return Err(E::InvalidTransientTextureViewUsage {
                texture: TextureUsages(texture_usage),
                view: TextureUsages(requested),
            });
        }
        requested
    } else {
        return Err(E::InvalidTextureViewUsage {
            view: TextureUsages(requested),
            texture: TextureUsages(texture_usage),
        });
    };

    // 4. required features of the resolved format; then allowed usages
    let required = v_required(resolved_format);
    let missing = required & !features;
    if missing != 0 {
        return Err(E::MissingFeatures(Features(missing)));
    }
    if (resolved_usage & T_RENDER_ATTACHMENT) != 0
        && (allowed_usages & T_RENDER_ATTACHMENT) == 0
    {
        return Err(E::TextureViewFormatNotRenderable(resolved_format));
    }
    if (resolved_usage & T_STORAGE_BINDING) != 0 && (allowed_usages & T_STORAGE_BINDING) == 0 {
        return Err(E::TextureViewFormatNotStorage(resolved_format));
    }

    // 5. aspect validity
    let aspects_bits = v_aspects_new(texture.format, view.range.aspect);
    if aspects_bits == 0 {
        return Err(E::InvalidAspect {
            texture_format: texture.format,
            requested_aspect: view.range.aspect,
        });
    }

    // 6. All on a multi-planar resolved format
    if view.range.aspect == A::All && v_is_multi(resolved_format) {
        return Err(E::MultiplanarFullTexture(resolved_format));
    }

    // 7. view format membership / aspect-specific format equality
    if view.range.aspect == A::All {
        if resolved_format != texture.format
            && !texture_view_formats.contains(&resolved_format)
        {
            return Err(E::FormatReinterpretation {
                texture: texture.format,
                view: resolved_format,
            });
        }
    } else {
        match v_aspect_specific(texture.format, view.range.aspect) {
            Some(aspect_format) => {
                if aspect_format != resolved_format {
                    return Err(E::WrongAspectReinterpretation {
                        texture: texture.format,
                        aspect: view.range.aspect,
                        aspect_format,
                        requested_format: resolved_format,
                    });
                }
            }
            None => {}
        }
    }

    // 8. multisampled dimension
    if texture.sample_count > 1 && resolved_dimension != View::D2 {
        let exception = resolved_dimension == View::D2Array
            && (features & F_MULTISAMPLE_ARRAY) != 0;
        if !exception {
            return Err(E::InvalidMultisampledTextureViewDimension(
                resolved_dimension,
            ));
        }
    }

    // 9. dimension compatibility
    if texture.dimension != oracle_compatible_texture_dimension(resolved_dimension) {
        return Err(E::InvalidTextureViewDimension {
            view: resolved_dimension,
            texture: texture.dimension,
        });
    }

    // 10. layer counts
    match resolved_dimension {
        View::D1 | View::D2 | View::D3 => {
            if resolved_layers != 1 {
                return Err(E::InvalidArrayLayerCount {
                    requested: resolved_layers,
                    dim: resolved_dimension,
                });
            }
        }
        View::Cube => {
            if resolved_layers != 6 {
                return Err(E::InvalidCubemapTextureDepth {
                    depth: resolved_layers,
                });
            }
        }
        View::CubeArray => {
            if resolved_layers % 6 != 0 {
                return Err(E::InvalidCubemapArrayTextureDepth {
                    depth: resolved_layers,
                });
            }
        }
        View::D2Array => {}
    }

    // 11. cube square check on the base texture
    if (resolved_dimension == View::Cube || resolved_dimension == View::CubeArray)
        && texture.size.width != texture.size.height
    {
        return Err(E::InvalidCubeTextureViewSize);
    }

    // 12. mip count
    if resolved_mips == 0 {
        return Err(E::ZeroMipLevelCount);
    }
    let mip_end = view.range.base_mip_level.saturating_add(resolved_mips);
    if mip_end > texture.mip_level_count {
        return Err(E::TooManyMipLevels {
            base_mip_level: view.range.base_mip_level,
            mip_level_count: resolved_mips,
            total: texture.mip_level_count,
        });
    }

    // 13. array layer count
    if resolved_layers == 0 {
        return Err(E::ZeroArrayLayerCount);
    }
    let layer_end = view.range.base_array_layer.saturating_add(resolved_layers);
    let layer_total = oracle_array_layer_count(texture);
    if layer_end > layer_total {
        return Err(E::TooManyArrayLayers {
            base_array_layer: view.range.base_array_layer,
            array_layer_count: resolved_layers,
            total: layer_total,
        });
    }

    // 14. render extent / not-renderable reason
    let render_extent = oracle_render_extent(
        texture,
        view,
        resolved_usage,
        resolved_dimension,
        resolved_mips,
        resolved_layers,
        aspects_bits,
        features,
    );

    let hal_format = if v_ds_component(resolved_format, texture.format) {
        texture.format
    } else {
        resolved_format
    };

    Ok(TextureViewInfo {
        texture_format: texture.format,
        format: resolved_format,
        hal_format,
        dimension: resolved_dimension,
        usage: TextureUsages(resolved_usage),
        range: ImageSubresourceRange {
            aspect: view.range.aspect,
            base_mip_level: view.range.base_mip_level,
            mip_level_count: Some(resolved_mips),
            base_array_layer: view.range.base_array_layer,
            array_layer_count: Some(resolved_layers),
        },
        aspects: FormatAspects(aspects_bits),
        sample_count: texture.sample_count,
        mip_level_count: resolved_mips,
        array_layer_count: resolved_layers,
        mip_level_end: mip_end,
        array_layer_end: layer_end,
        selector: TextureViewSelector {
            base_mip_level: view.range.base_mip_level,
            mip_level_end: mip_end,
            base_array_layer: view.range.base_array_layer,
            array_layer_end: layer_end,
        },
        render_extent,
    })
}

fn sibling_format(format: F) -> Option<F> {
    match format {
        F::Rgba8Unorm => Some(F::Rgba8UnormSrgb),
        F::Rgba8UnormSrgb => Some(F::Rgba8Unorm),
        F::Bgra8Unorm => Some(F::Bgra8UnormSrgb),
        F::Bgra8UnormSrgb => Some(F::Bgra8Unorm),
        _ => None,
    }
}

fn random_swizzle(rng: &mut Rng) -> TextureComponentSwizzle {
    if rng.chance(70) {
        return TextureComponentSwizzle::default();
    }
    let components = [
        ComponentSwizzle::Zero,
        ComponentSwizzle::One,
        ComponentSwizzle::R,
        ComponentSwizzle::G,
        ComponentSwizzle::B,
        ComponentSwizzle::A,
    ];
    TextureComponentSwizzle {
        r: rng.pick(&components),
        g: rng.pick(&components),
        b: rng.pick(&components),
        a: rng.pick(&components),
    }
}

fn random_view_desc(rng: &mut Rng, texture: &TextureDescriptor) -> TextureViewDescriptor {
    let aspects = [A::All, A::All, A::All, A::DepthOnly, A::StencilOnly, A::Plane0, A::Plane1, A::Plane2];
    let format = if rng.chance(60) {
        None
    } else {
        Some(rng.pick(&VIEW_FORMATS))
    };
    let dimension = if rng.chance(40) {
        None
    } else {
        Some(rng.pick(&[
            View::D1,
            View::D2,
            View::D2Array,
            View::Cube,
            View::CubeArray,
            View::D3,
        ]))
    };
    let usage = match rng.below(10) {
        0..=5 => None,
        6 => Some(TextureUsages::empty()),
        7 | 8 => {
            // A random subset of the texture usage.
            Some(TextureUsages(
                texture.usage.bits() & (rng.next() as u32 & 0x1F),
            ))
        }
        _ => Some(TextureUsages(rng.next() as u32 & 0x3F)),
    };
    let aspect = rng.pick(&aspects);
    let base_mip_level = rng.pick(&[0u32, 0, 0, 1, 2, 3, 4, texture.mip_level_count]);
    let mip_level_count = rng.pick(&[
        None,
        None,
        None,
        Some(0u32),
        Some(1),
        Some(2),
        Some(3),
        Some(u32::MAX),
    ]);
    let base_array_layer = rng.pick(&[0u32, 0, 0, 1, 2, 6]);
    let array_layer_count = rng.pick(&[
        None,
        None,
        None,
        Some(0u32),
        Some(1),
        Some(2),
        Some(6),
        Some(7),
        Some(12),
    ]);
    TextureViewDescriptor {
        format,
        dimension,
        usage,
        range: ImageSubresourceRange {
            aspect,
            base_mip_level,
            mip_level_count,
            base_array_layer,
            array_layer_count,
        },
        swizzle: random_swizzle(rng),
    }
}

#[test]
fn view_matrix_matches_independent_oracle() {
    let source_formats = [
        F::Rgba8Unorm,
        F::Rgba8UnormSrgb,
        F::Bgra8Unorm,
        F::Bgra8UnormSrgb,
        F::Rgba16Float,
        F::R16Unorm,
        F::R64Uint,
        F::Bc1RgbaUnorm,
        F::Depth16Unorm,
        F::Depth24Plus,
        F::Depth32Float,
        F::Depth24PlusStencil8,
        F::Depth32FloatStencil8,
        F::Stencil8,
        F::NV12,
        F::P010,
    ];
    let widths = [1u32, 2, 4, 8, 3, 5, 12, 16];
    let heights = [1u32, 2, 4, 8, 3, 5, 12, 16];
    let d2_layers = [1u32, 1, 2, 6, 7, 12];
    let d3_depth = [1u32, 1, 2, 4, 8];
    let mip_counts = [0u32, 1, 1, 1, 2, 3, 4];
    let sample_counts = [1u32, 1, 1, 1, 2, 4];
    let usages = [
        T_COPY_DST | T_TEXTURE_BINDING | T_RENDER_ATTACHMENT,
        T_COPY_DST | T_TEXTURE_BINDING,
        T_COPY_SRC | T_COPY_DST,
        T_RENDER_ATTACHMENT | T_STORAGE_BINDING | T_COPY_SRC,
        T_TRANSIENT | T_RENDER_ATTACHMENT,
        T_COPY_DST | T_TEXTURE_BINDING | T_RENDER_ATTACHMENT | T_STORAGE_BINDING,
    ];

    let mut rng = Rng::new(0x5eed_1234_abcd_0061);
    let mut accepted = 0usize;
    let samples = 25_000usize;

    for sample in 0..samples {
        let format = rng.pick(&source_formats);
        let dimension = rng.pick(&[Dim::D2, Dim::D2, Dim::D2, Dim::D2, Dim::D1, Dim::D3]);
        let width = rng.pick(&widths);
        let height = rng.pick(&heights);
        let size = match dimension {
            Dim::D1 => Extent3d {
                width,
                height: 1,
                depth_or_array_layers: 1,
            },
            Dim::D2 => Extent3d {
                width,
                height,
                depth_or_array_layers: rng.pick(&d2_layers),
            },
            Dim::D3 => Extent3d {
                width,
                height,
                depth_or_array_layers: rng.pick(&d3_depth),
            },
        };
        let texture = TextureDescriptor {
            size,
            mip_level_count: rng.pick(&mip_counts),
            sample_count: rng.pick(&sample_counts),
            dimension,
            format,
            usage: TextureUsages(rng.pick(&usages)),
            texture_binding_view_dimension: None,
        };

        // view_formats: empty, self, sRGB sibling, or an unrelated format
        // (which only matters for explicit view.format reinterpretations).
        let view_formats: Vec<F> = match rng.below(8) {
            0..=4 => Vec::new(),
            5 => vec![format],
            6 => match sibling_format(format) {
                Some(sibling) => vec![sibling],
                None => vec![format],
            },
            _ => vec![F::Rgba8Unorm, F::Bgra8Unorm],
        };

        let view = random_view_desc(&mut rng, &texture);

        let features = if rng.chance(55) {
            F_SWIZZLE
                | F_MULTIVIEW
                | F_MULTISAMPLE_ARRAY
                | F_16BIT
                | F_BC
                | F_NV12
                | F_P010
                | F_INT64
                | F_DEPTH32F_STENCIL8
        } else {
            (rng.next() as u32)
                & (F_SWIZZLE
                    | F_MULTIVIEW
                    | F_MULTISAMPLE_ARRAY
                    | F_16BIT
                    | F_BC
                    | F_NV12
                    | F_P010
                    | F_INT64
                    | F_DEPTH32F_STENCIL8)
        };
        let allowed_usages = if rng.chance(55) {
            T_COPY_SRC
                | T_COPY_DST
                | T_TEXTURE_BINDING
                | T_STORAGE_BINDING
                | T_RENDER_ATTACHMENT
        } else {
            rng.next() as u32
                & (T_COPY_SRC
                    | T_COPY_DST
                    | T_TEXTURE_BINDING
                    | T_STORAGE_BINDING
                    | T_RENDER_ATTACHMENT)
        };

        let expected = oracle_view(&texture, &view, &view_formats, features, allowed_usages);
        let ctx = wgpu_rattle::view::TextureViewValidationContext {
            features: Features(features),
            format_features: TextureFormatFeatures {
                allowed_usages: TextureUsages(allowed_usages),
                flags: TextureFormatFeatureFlags(FF_KNOWN),
            },
        };
        let got = validate_texture_view(&texture, &view, &view_formats, &ctx);
        assert_eq!(
            got, expected,
            "view matrix sample {}: texture={:?} view={:?} view_formats={:?} features={:#x} allowed={:#x}",
            sample, texture, view, view_formats, features, allowed_usages
        );
        if got.is_ok() {
            accepted += 1;
        }
    }

    assert!(
        accepted > 100,
        "expected a meaningful number of accepted views, got {}",
        accepted
    );
    assert!(accepted < samples, "expected rejected views in the matrix");
}

#[test]
fn view_helpers_match_independent_oracle() {
    // FormatAspects metadata for all audit formats x all aspects.
    let aspects = [
        A::All,
        A::DepthOnly,
        A::StencilOnly,
        A::Plane0,
        A::Plane1,
        A::Plane2,
    ];
    for &format in &VIEW_FORMATS {
        assert_eq!(
            FormatAspects::from_format(format).bits(),
            v_aspects(format),
            "FormatAspects::from_format({format:?})"
        );
        for &aspect in &aspects {
            assert_eq!(
                FormatAspects::new(format, aspect).bits(),
                v_aspects_new(format, aspect),
                "FormatAspects::new({format:?}, {aspect:?})"
            );
            assert_eq!(
                format.aspect_specific_format(aspect),
                v_aspect_specific(format, aspect),
                "aspect_specific_format({format:?}, {aspect:?})"
            );
        }
        assert_eq!(
            FormatAspects::from_format(format).is_empty(),
            v_aspects(format) == 0
        );
    }
    for &(view_dim, expected) in &[
        (View::D1, Dim::D1),
        (View::D2, Dim::D2),
        (View::D2Array, Dim::D2),
        (View::Cube, Dim::D2),
        (View::CubeArray, Dim::D2),
        (View::D3, Dim::D3),
    ] {
        assert_eq!(compatible_texture_dimension(view_dim), expected);
    }
    assert_eq!(FormatAspects::COLOR.bits(), FA_COLOR);
    assert_eq!(FormatAspects::DEPTH.bits(), FA_DEPTH);
    assert_eq!(FormatAspects::STENCIL.bits(), FA_STENCIL);
    assert_eq!(FormatAspects::PLANE_0.bits(), FA_PLANE_0);
    assert_eq!(FormatAspects::PLANE_1.bits(), FA_PLANE_1);
    assert_eq!(FormatAspects::PLANE_2.bits(), FA_PLANE_2);
    assert!(FormatAspects::COLOR.is_one());
    assert!(!FormatAspects::empty().is_one());
    assert!(!FormatAspects::DEPTH
        .union(FormatAspects::STENCIL)
        .is_one());

    // Defaults resolution for a spread of textures/views.
    let mut rng = Rng::new(0x5eed_1234_abcd_0062);
    let textures = [
        TextureDescriptor {
            size: Extent3d {
                width: 8,
                height: 8,
                depth_or_array_layers: 1,
            },
            mip_level_count: 4,
            sample_count: 1,
            dimension: Dim::D2,
            format: F::Rgba8Unorm,
            usage: TextureUsages(T_COPY_DST | T_TEXTURE_BINDING),
            texture_binding_view_dimension: None,
        },
        TextureDescriptor {
            size: Extent3d {
                width: 8,
                height: 4,
                depth_or_array_layers: 6,
            },
            mip_level_count: 2,
            sample_count: 1,
            dimension: Dim::D2,
            format: F::Rgba8Unorm,
            usage: TextureUsages(T_COPY_DST | T_TEXTURE_BINDING),
            texture_binding_view_dimension: None,
        },
        TextureDescriptor {
            size: Extent3d {
                width: 8,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: Dim::D1,
            format: F::Rgba8Unorm,
            usage: TextureUsages(T_COPY_DST | T_TEXTURE_BINDING),
            texture_binding_view_dimension: None,
        },
        TextureDescriptor {
            size: Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 4,
            },
            mip_level_count: 2,
            sample_count: 1,
            dimension: Dim::D3,
            format: F::Rgba8Unorm,
            usage: TextureUsages(T_COPY_DST | T_TEXTURE_BINDING),
            texture_binding_view_dimension: None,
        },
        TextureDescriptor {
            size: Extent3d {
                width: 8,
                height: 8,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: Dim::D2,
            format: F::Depth24PlusStencil8,
            usage: TextureUsages(T_COPY_DST | T_TEXTURE_BINDING),
            texture_binding_view_dimension: None,
        },
        TextureDescriptor {
            size: Extent3d {
                width: 8,
                height: 8,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: Dim::D2,
            format: F::NV12,
            usage: TextureUsages(T_COPY_DST | T_TEXTURE_BINDING),
            texture_binding_view_dimension: None,
        },
    ];
    for texture in &textures {
        let mut i = 0;
        while i < 20 {
            let view = random_view_desc(&mut rng, &texture);
            let (format, dimension, mips, layers) = oracle_view_defaults(&texture, &view);
            let resolved = resolve_texture_view_defaults(&texture, &view);
            assert_eq!(resolved.format, format);
            assert_eq!(resolved.dimension, dimension);
            assert_eq!(resolved.mip_level_count, mips);
            assert_eq!(resolved.array_layer_count, layers);
            i += 1;
        }
    }

    // is_full_resource matches upstream's definition.
    let mut i = 0;
    while i < 2000 {
        let range = ImageSubresourceRange {
            aspect: rng.pick(&[A::All, A::DepthOnly, A::StencilOnly, A::Plane0, A::Plane1]),
            base_mip_level: rng.pick(&[0u32, 0, 1]),
            mip_level_count: rng.pick(&[None, Some(0u32), Some(2), Some(4)]),
            base_array_layer: rng.pick(&[0u32, 0, 1]),
            array_layer_count: rng.pick(&[None, Some(0u32), Some(1), Some(6)]),
        };
        let format = rng.pick(&VIEW_FORMATS);
        let mip_levels = rng.pick(&[0u32, 1, 2, 4]);
        let array_layers = rng.pick(&[0u32, 1, 2, 6]);
        let mips = match range.mip_level_count {
            Some(count) => count,
            None => mip_levels,
        };
        let layers = match range.array_layer_count {
            Some(count) => count,
            None => array_layers,
        };
        let expected = match v_aspect_specific(format, range.aspect) {
            Some(aspect_format) => aspect_format == format,
            None => false,
        } && range.base_mip_level == 0
            && mips == mip_levels
            && range.base_array_layer == 0
            && layers == array_layers;
        assert_eq!(
            range.is_full_resource(format, mip_levels, array_layers),
            expected,
            "is_full_resource({range:?}, {format:?}, {mip_levels}, {array_layers})"
        );
        i += 1;
    }

    // Swizzle helpers: default identity, is_identity, compose order.
    assert!(TextureComponentSwizzle::default().is_identity());
    assert_eq!(
        TextureComponentSwizzle::identity(),
        TextureComponentSwizzle::default()
    );
    assert_eq!(TextureViewDescriptor::default().swizzle, TextureComponentSwizzle::default());
    assert!(TextureViewDescriptor::default().format.is_none());
    assert!(TextureViewDescriptor::default().dimension.is_none());
    assert!(TextureViewDescriptor::default().usage.is_none());
    assert_eq!(TextureViewDescriptor::default().range, ImageSubresourceRange::default());
    let not_identity = TextureComponentSwizzle {
        r: ComponentSwizzle::G,
        ..TextureComponentSwizzle::default()
    };
    assert!(!not_identity.is_identity());
    // compose(self, other) applies self first, then other (WGSL order).
    let a = TextureComponentSwizzle {
        r: ComponentSwizzle::G,
        g: ComponentSwizzle::B,
        b: ComponentSwizzle::A,
        a: ComponentSwizzle::R,
    };
    let b = TextureComponentSwizzle {
        r: ComponentSwizzle::A,
        g: ComponentSwizzle::R,
        b: ComponentSwizzle::Zero,
        a: ComponentSwizzle::One,
    };
    let composed = a.compose(b);
    assert_eq!(composed.r, ComponentSwizzle::R);
    assert_eq!(composed.g, ComponentSwizzle::G);
    assert_eq!(composed.b, ComponentSwizzle::Zero);
    assert_eq!(composed.a, ComponentSwizzle::One);
}
