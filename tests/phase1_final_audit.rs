//! Independent audit checks for the final batch.
//!
//! Written by the independent reviewer (`auditor`) for `docs/phase1-final-review.md`.
//! These are second implementations of the upstream rules, not calls into the
//! port's validation predicates:
//!
//! * `bind_count_validator_matches_independent_oracle` — a from-scratch model of
//!   upstream `BindingTypeMaxCountValidator::add_binding` / `validate` /
//!   `merge` / `validate_binding_arrays` over random entries and random count
//!   limits;
//! * `buffer_to_buffer_matrix_matches_independent_oracle` — random
//!   `copy_buffer_to_buffer` inputs against an independent transcription of
//!   `wgpu-core/src/command/transfer.rs:1102-1258`;
//! * `same_texture_overlap_matrix_matches_independent_oracle` — random
//!   `validate_copy_within_same_texture` inputs with a hand aspect table;
//! * `pipeline_orchestrator_order_probes` — independent order vectors for
//!   `validate_render_pipeline_state` derived from
//!   `create_render_pipeline_or_error_inner`.
//!
//! Literal bit values used by the oracle are the port's documented private
//! feature/usage layouts; the new feature bits (29..31) and the pipeline data
//! model constants are asserted in `pipeline_orchestrator_order_probes`.
//!
//! No `src/` file was modified for this file.

use wgpu_rattle::bind_group::{
    BindGroupLayoutEntry, BindingType, BindingTypeMaxCountError, BindingTypeMaxCountErrorKind as K,
    BindingTypeMaxCountValidator, BindingZone, CreateBindGroupLayoutError,
    PerStageBindingTypeCounter, SamplerBindingType, ShaderStages, StorageTextureAccess,
    TextureSampleType,
};
use wgpu_rattle::binding::BufferBindingType;
use wgpu_rattle::copy_command::{
    validate_buffer_to_buffer, validate_copy_within_same_texture, BufferInfo, CopyCommandContext,
    CopyCommandError, CopySide, TexelCopyTextureInfo,
};
use wgpu_rattle::extent::TextureViewDimension as View;
use wgpu_rattle::flags::{
    BufferUsages, DownlevelFlags, Features, TextureFormatFeatureFlags, TextureUsages,
};
use wgpu_rattle::format::{TextureAspect, TextureFormat as F, TextureFormatFeatures};
use wgpu_rattle::limits::Limits;
use wgpu_rattle::origin::Origin3d;
use wgpu_rattle::pipeline::{
    check_color_attachment_count, validate_render_pipeline_state, BlendFactor, BlendOperation,
    BlendState, ColorAttachmentError, ColorStateError, ColorTargetState, ColorWrites, DepthBiasState,
    DepthStencilState,
    FormatFeaturesEntry, MultisampleState, PipelineCapabilities, PipelineCapability,
    PipelineValidationContext, PipelineValidationError, PrimitiveState, PrimitiveTopology,
    RenderPipelineStateDescriptor, StencilState,
};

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
        (self.next() % n as u64) as usize
    }
    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len())]
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
}

// ===========================================================================
// 1. New feature bits 29..31
// ===========================================================================

#[test]
fn final_feature_bits_29_to_31_are_distinct_and_named() {
    assert_eq!(Features::EXTERNAL_TEXTURE.bits(), 1u32 << 29);
    assert_eq!(
        Features::ACCELERATION_STRUCTURE_BINDING_ARRAY.bits(),
        1u32 << 30
    );
    assert_eq!(
        Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN.bits(),
        1u32 << 31
    );
    let new_bits = Features::EXTERNAL_TEXTURE.bits()
        | Features::ACCELERATION_STRUCTURE_BINDING_ARRAY.bits()
        | Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN.bits();
    assert_eq!(new_bits & ((1u32 << 29) - 1), 0);
    for (a, b) in [
        (Features::EXTERNAL_TEXTURE.bits(), Features::ACCELERATION_STRUCTURE_BINDING_ARRAY.bits()),
        (Features::EXTERNAL_TEXTURE.bits(), Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN.bits()),
        (Features::ACCELERATION_STRUCTURE_BINDING_ARRAY.bits(), Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN.bits()),
    ] {
        assert_ne!(a, b);
    }
}

// ===========================================================================
// 2. Bind count validator independent oracle
// ===========================================================================

// Port ShaderStages bit positions (WebGPU bits 0..2, native bits 3..8).
const SV: u32 = 1 << 0;
const SF: u32 = 1 << 1;
const SC: u32 = 1 << 2;
const ST: u32 = 1 << 3;
const SM: u32 = 1 << 4;
const SRG: u32 = 1 << 5;
const SAH: u32 = 1 << 6;
const SCH: u32 = 1 << 7;
const SMS: u32 = 1 << 8;

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Cnt {
    v: u32,
    f: u32,
    c: u32,
    rg: u32,
    miss: u32,
    ah: u32,
    ch: u32,
}

impl Cnt {
    fn add(&mut self, vis: u32, n: u32) {
        if vis & SV != 0 {
            self.v = self.v.saturating_add(n);
        }
        if vis & SF != 0 {
            self.f = self.f.saturating_add(n);
        }
        if vis & SC != 0 {
            self.c = self.c.saturating_add(n);
        }
        if vis & SRG != 0 {
            self.rg = self.rg.saturating_add(n);
        }
        if vis & SMS != 0 {
            self.miss = self.miss.saturating_add(n);
        }
        if vis & SAH != 0 {
            self.ah = self.ah.saturating_add(n);
        }
        if vis & SCH != 0 {
            self.ch = self.ch.saturating_add(n);
        }
    }
    fn max(&self) -> (u32, u32) {
        let mut mv = self.v;
        for x in [self.f, self.c, self.rg, self.miss, self.ah, self.ch] {
            if x > mv {
                mv = x;
            }
        }
        let mut stage = 0u32;
        if mv == self.v {
            stage |= SV;
        }
        if mv == self.f {
            stage |= SF;
        }
        if mv == self.c {
            stage |= SC;
        }
        if mv == self.rg {
            stage |= SRG;
        }
        if mv == self.miss {
            stage |= SMS;
        }
        if mv == self.ah {
            stage |= SAH;
        }
        if mv == self.ch {
            stage |= SCH;
        }
        (stage, mv)
    }
    fn merge(&mut self, o: &Cnt) {
        self.v = self.v.saturating_add(o.v);
        self.f = self.f.saturating_add(o.f);
        self.c = self.c.saturating_add(o.c);
    }
}

#[derive(Clone, Default)]
struct CntModel {
    du: u32,
    ds: u32,
    sampled: Cnt,
    samplers: Cnt,
    storage_buffers: Cnt,
    storage_textures: Cnt,
    uniform: Cnt,
    accel: Cnt,
    ba: Cnt,
    ba_sampler: Cnt,
    ba_accel: Cnt,
    bindless: bool,
}

impl CntModel {
    fn add(&mut self, e: &BindGroupLayoutEntry) {
        let vis = e.visibility.bits();
        let n = match e.count {
            Some(n) => n,
            None => 1,
        };
        if e.count.is_some() {
            self.ba.add(vis, n);
            self.bindless = true;
            match e.ty {
                BindingType::Sampler(_) => self.ba_sampler.add(vis, n),
                BindingType::AccelerationStructure { .. } => self.ba_accel.add(vis, n),
                _ => {}
            }
        } else {
            match e.ty {
                BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset,
                    ..
                } => {
                    self.uniform.add(vis, n);
                    if has_dynamic_offset {
                        self.du = self.du.saturating_add(n);
                    }
                }
                BindingType::Buffer {
                    ty: BufferBindingType::Storage { .. },
                    has_dynamic_offset,
                    ..
                } => {
                    self.storage_buffers.add(vis, n);
                    if has_dynamic_offset {
                        self.ds = self.ds.saturating_add(n);
                    }
                }
                BindingType::Sampler(_) => self.samplers.add(vis, n),
                BindingType::Texture { .. } => self.sampled.add(vis, n),
                BindingType::StorageTexture { .. } => self.storage_textures.add(vis, n),
                BindingType::AccelerationStructure { .. } => self.accel.add(vis, n),
                BindingType::ExternalTexture => {
                    self.sampled.add(vis, n.saturating_mul(4));
                    self.samplers.add(vis, n);
                    self.uniform.add(vis, n);
                }
            }
        }
    }

    fn merge(&mut self, o: &CntModel) {
        self.du = self.du.saturating_add(o.du);
        self.ds = self.ds.saturating_add(o.ds);
        self.sampled.merge(&o.sampled);
        self.samplers.merge(&o.samplers);
        self.storage_buffers.merge(&o.storage_buffers);
        self.storage_textures.merge(&o.storage_textures);
        self.uniform.merge(&o.uniform);
        self.accel.merge(&o.accel);
        self.ba.merge(&o.ba);
        self.ba_sampler.merge(&o.ba_sampler);
        self.ba_accel.merge(&o.ba_accel);
        // has_bindless_array is intentionally not propagated (upstream merge).
    }

    fn validate(
        &self,
        limits: &Limits,
        strict: bool,
    ) -> Result<(), BindingTypeMaxCountError> {
        if limits.max_dynamic_uniform_buffers_per_pipeline_layout < self.du {
            return Err(BindingTypeMaxCountError {
                kind: K::DynamicUniformBuffers,
                zone: BindingZone::Pipeline,
                limit: limits.max_dynamic_uniform_buffers_per_pipeline_layout,
                count: self.du,
            });
        }
        if limits.max_dynamic_storage_buffers_per_pipeline_layout < self.ds {
            return Err(BindingTypeMaxCountError {
                kind: K::DynamicStorageBuffers,
                zone: BindingZone::Pipeline,
                limit: limits.max_dynamic_storage_buffers_per_pipeline_layout,
                count: self.ds,
            });
        }
        chk(&self.sampled, limits.max_sampled_textures_per_shader_stage, K::SampledTextures)?;
        chk(&self.samplers, limits.max_samplers_per_shader_stage, K::Samplers)?;
        chk(&self.storage_buffers, limits.max_storage_buffers_per_shader_stage, K::StorageBuffers)?;
        chk(&self.storage_textures, limits.max_storage_textures_per_shader_stage, K::StorageTextures)?;
        chk(&self.uniform, limits.max_uniform_buffers_per_shader_stage, K::UniformBuffers)?;
        chk(&self.ba, limits.max_binding_array_elements_per_shader_stage, K::BindingArrayElements)?;
        chk(
            &self.ba_sampler,
            limits.max_binding_array_sampler_elements_per_shader_stage,
            K::BindingArraySamplerElements,
        )?;
        chk(
            &self.ba_accel,
            limits.max_binding_array_acceleration_structure_elements_per_shader_stage,
            K::BindingArrayAccelerationStructureElements,
        )?;
        chk(&self.accel, limits.max_acceleration_structures_per_shader_stage, K::AccelerationStructures)?;
        if !strict {
            let mut combined = Cnt::default();
            combined.merge(&self.uniform);
            combined.merge(&self.storage_buffers);
            combined.merge(&self.accel);
            chk(
                &combined,
                limits.max_buffers_and_acceleration_structures_per_shader_stage,
                K::BuffersAndAccelerationStructures,
            )?;
        }
        Ok(())
    }

    fn arrays(&self) -> Result<(), CreateBindGroupLayoutError> {
        let has_dyn = self.du > 0 || self.ds > 0;
        let has_uniform = self.uniform.max().1 > 0;
        if self.bindless && has_dyn {
            return Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndDynamicOffsetArray);
        }
        if self.bindless && has_uniform {
            return Err(CreateBindGroupLayoutError::ContainsBothBindingArrayAndUniformBuffer);
        }
        Ok(())
    }
}

fn chk(c: &Cnt, limit: u32, kind: K) -> Result<(), BindingTypeMaxCountError> {
    let (stage, count) = c.max();
    if limit < count {
        Err(BindingTypeMaxCountError {
            kind,
            zone: BindingZone::Stage(ShaderStages(stage)),
            limit,
            count,
        })
    } else {
        Ok(())
    }
}

fn rand_vis(rng: &mut Rng) -> ShaderStages {
    let bits = [SV, SF, SC, ST, SM, SRG, SAH, SCH, SMS];
    let mut v = 0u32;
    for b in bits {
        if rng.chance(35) {
            v |= b;
        }
    }
    ShaderStages(v)
}

fn rand_entry(rng: &mut Rng) -> BindGroupLayoutEntry {
    let ty = match rng.below(12) {
        0 => BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: rng.chance(50),
            min_binding_size: None,
        },
        1 | 2 => BindingType::Buffer {
            ty: BufferBindingType::Storage {
                read_only: rng.chance(50),
            },
            has_dynamic_offset: rng.chance(50),
            min_binding_size: None,
        },
        3 => BindingType::Sampler(rng.pick(&[
            SamplerBindingType::Filtering,
            SamplerBindingType::NonFiltering,
            SamplerBindingType::Comparison,
        ])),
        4 | 5 => BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: true },
            view_dimension: View::D2,
            multisampled: false,
        },
        6 | 7 => BindingType::StorageTexture {
            access: StorageTextureAccess::WriteOnly,
            format: F::Rgba8Unorm,
            view_dimension: View::D2,
        },
        8 | 9 => BindingType::AccelerationStructure {
            vertex_return: rng.chance(50),
        },
        10 => BindingType::ExternalTexture,
        _ => BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
    };
    BindGroupLayoutEntry {
        binding: rng.below(8) as u32,
        visibility: rand_vis(rng),
        ty,
        count: if rng.chance(32) {
            Some(rng.below(5) as u32)
        } else {
            None
        },
    }
}

fn rand_limits(rng: &mut Rng) -> Limits {
    let mut l = Limits::defaults();
    let pool = [0u32, 1, 2, 3, 4, 8, 16, 64, u32::MAX];
    l.max_dynamic_uniform_buffers_per_pipeline_layout = rng.pick(&pool);
    l.max_dynamic_storage_buffers_per_pipeline_layout = rng.pick(&pool);
    l.max_sampled_textures_per_shader_stage = rng.pick(&pool);
    l.max_samplers_per_shader_stage = rng.pick(&pool);
    l.max_storage_buffers_per_shader_stage = rng.pick(&pool);
    l.max_storage_textures_per_shader_stage = rng.pick(&pool);
    l.max_uniform_buffers_per_shader_stage = rng.pick(&pool);
    l.max_binding_array_elements_per_shader_stage = rng.pick(&pool);
    l.max_binding_array_sampler_elements_per_shader_stage = rng.pick(&pool);
    l.max_binding_array_acceleration_structure_elements_per_shader_stage = rng.pick(&pool);
    l.max_acceleration_structures_per_shader_stage = rng.pick(&pool);
    l.max_buffers_and_acceleration_structures_per_shader_stage = rng.pick(&pool);
    l
}

#[test]
fn bind_count_validator_matches_independent_oracle() {
    let mut rng = Rng::new(0xfeed_f00d_2026_0001);
    let mut errs = 0usize;
    let samples = 20_000usize;
    for sample in 0..samples {
        let n = rng.below(7);
        let mut entries: Vec<BindGroupLayoutEntry> = Vec::new();
        for _ in 0..n {
            entries.push(rand_entry(&mut rng));
        }
        let limits = rand_limits(&mut rng);
        let strict = rng.chance(50);

        let mut v = BindingTypeMaxCountValidator::default();
        let mut m = CntModel::default();
        for e in &entries {
            v.add_binding(e);
            m.add(e);
        }
        let got = v.validate(&limits, strict);
        let exp = m.validate(&limits, strict);
        assert_eq!(
            got, exp,
            "count validate sample {} entries={:?} limits={:?} strict={}",
            sample, entries, limits, strict
        );
        if got.is_err() {
            errs += 1;
        }
        let got_a = v.validate_binding_arrays();
        let exp_a = m.arrays();
        assert_eq!(
            got_a, exp_a,
            "count arrays sample {} entries={:?}",
            sample, entries
        );
    }
    assert!(errs > 100, "expected count errors in matrix, got {}", errs);

    // merge: random a and b, compare validate + arrays against the model.
    let mut merge_errs = 0usize;
    for sample in 0..5_000usize {
        let mut a = BindingTypeMaxCountValidator::default();
        let mut ma = CntModel::default();
        for _ in 0..rng.below(4) {
            let e = rand_entry(&mut rng);
            a.add_binding(&e);
            ma.add(&e);
        }
        let mut b = BindingTypeMaxCountValidator::default();
        let mut mb = CntModel::default();
        for _ in 0..rng.below(4) {
            let e = rand_entry(&mut rng);
            b.add_binding(&e);
            mb.add(&e);
        }
        a.merge(&b);
        ma.merge(&mb);
        let limits = rand_limits(&mut rng);
        let strict = rng.chance(50);
        let got = a.validate(&limits, strict);
        let exp = ma.validate(&limits, strict);
        assert_eq!(got, exp, "count merge sample {} limits={:?}", sample, limits);
        if got.is_err() {
            merge_errs += 1;
        }
        assert_eq!(a.validate_binding_arrays(), ma.arrays());
    }
    assert!(merge_errs > 100, "expected merged count errors, got {}", merge_errs);

    // PerStageBindingTypeCounter standalone checks: ties, default, saturation.
    let mut c = PerStageBindingTypeCounter::default();
    assert_eq!(
        c.max(),
        (
            BindingZone::Stage(ShaderStages(SV | SF | SC | SRG | SAH | SCH | SMS)),
            0
        )
    );
    c.add(ShaderStages(SV | SF), 3);
    c.add(ShaderStages(SF | SC), 3);
    // v=3, f=6, c=3 after the second add: the maximum is the fragment count.
    assert_eq!(
        c.max(),
        (BindingZone::Stage(ShaderStages(SF)), 6)
    );
    c.add(ShaderStages(SMS), 7);
    assert_eq!(c.max(), (BindingZone::Stage(ShaderStages(SMS)), 7));
    let mut d = PerStageBindingTypeCounter::default();
    d.add(ShaderStages(SRG | SAH | SCH), 5);
    c.merge(&d); // merge only v/f/c: the ray-only counter is not merged
    assert_eq!(c.max(), (BindingZone::Stage(ShaderStages(SMS)), 7));
}

// ===========================================================================
// 3. copy_buffer_to_buffer independent oracle
// ===========================================================================

const BU_MAP_READ: u32 = 1 << 0;
const BU_MAP_WRITE: u32 = 1 << 1;
const BU_COPY_SRC: u32 = 1 << 2;
const BU_COPY_DST: u32 = 1 << 3;
const BU_INDEX: u32 = 1 << 4;
const BU_VERTEX: u32 = 1 << 5;
const BU_UNIFORM: u32 = 1 << 6;
const BU_STORAGE: u32 = 1 << 7;
const BU_INDIRECT: u32 = 1 << 8;
const DL_UNRESTRICTED_INDEX_BUFFER: u32 = 1 << 3;

fn oracle_b2b(
    src: &BufferInfo,
    src_offset: u64,
    dst: &BufferInfo,
    dst_offset: u64,
    size: Option<u64>,
    same_buffer: bool,
    downlevel: u32,
) -> Result<(), CopyCommandError> {
    use CopyCommandError as E;
    let su = src.usage.bits();
    let du = dst.usage.bits();
    if same_buffer {
        return Err(E::SameSourceDestinationBuffer);
    }
    if su & BU_COPY_SRC == 0 {
        return Err(E::MissingBufferUsage {
            side: CopySide::Src,
            actual: src.usage,
            expected: BufferUsages::COPY_SRC,
        });
    }
    if du & BU_COPY_DST == 0 {
        return Err(E::MissingBufferUsage {
            side: CopySide::Dst,
            actual: dst.usage,
            expected: BufferUsages::COPY_DST,
        });
    }
    if src_offset > src.size {
        return Err(E::BufferStartOffsetOverrun {
            start_offset: src_offset,
            buffer_size: src.size,
            side: CopySide::Src,
        });
    }
    let size = match size {
        Some(s) => s,
        None => src.size - src_offset,
    };
    if size % 4 != 0 {
        return Err(E::UnalignedCopySize(size));
    }
    if src_offset % 4 != 0 {
        return Err(E::UnalignedBufferOffset(src_offset));
    }
    if dst_offset % 4 != 0 {
        return Err(E::UnalignedBufferOffset(dst_offset));
    }
    if downlevel & DL_UNRESTRICTED_INDEX_BUFFER == 0
        && ((su | du) & BU_INDEX != 0)
        && ((su | du) & (BU_VERTEX | BU_UNIFORM | BU_INDIRECT | BU_STORAGE) != 0)
    {
        return Err(E::MissingDownlevelFlags(
            DownlevelFlags::UNRESTRICTED_INDEX_BUFFER,
        ));
    }
    if size > src.size - src_offset {
        return Err(E::BufferEndOffsetOverrun {
            start_offset: src_offset,
            size,
            buffer_size: src.size,
            side: CopySide::Src,
        });
    }
    if dst_offset > dst.size {
        return Err(E::BufferStartOffsetOverrun {
            start_offset: dst_offset,
            buffer_size: dst.size,
            side: CopySide::Dst,
        });
    }
    if size > dst.size - dst_offset {
        return Err(E::BufferEndOffsetOverrun {
            start_offset: dst_offset,
            size,
            buffer_size: dst.size,
            side: CopySide::Dst,
        });
    }
    Ok(())
}

#[test]
fn buffer_to_buffer_matrix_matches_independent_oracle() {
    let sizes = [0u64, 1, 4, 16, 64, 256, 1024, 4096, u64::MAX];
    let offsets = [
        0u64, 1, 2, 3, 4, 8, 12, 16, 60, 64, 256, 1020, 4096, 4097, u64::MAX - 3, u64::MAX,
    ];
    let some_sizes = [
        None,
        None,
        None,
        Some(0u64),
        Some(1),
        Some(4),
        Some(16),
        Some(64),
        Some(256),
        Some(1024),
        Some(4096),
        Some(u32::MAX as u64),
        Some(u64::MAX),
    ];
    let usage_sets = [
        BU_COPY_SRC | BU_COPY_DST,
        BU_COPY_SRC,
        BU_COPY_DST,
        BU_COPY_SRC | BU_COPY_DST | BU_INDEX,
        BU_COPY_SRC | BU_COPY_DST | BU_INDEX | BU_VERTEX,
        BU_COPY_SRC | BU_COPY_DST | BU_VERTEX | BU_UNIFORM,
        BU_COPY_SRC | BU_COPY_DST | BU_STORAGE,
        BU_COPY_SRC | BU_COPY_DST | BU_INDIRECT,
        BU_COPY_SRC | BU_INDEX | BU_VERTEX | BU_COPY_DST,
        BU_COPY_SRC | BU_COPY_DST | BU_MAP_READ | BU_MAP_WRITE,
        0,
    ];
    let mut rng = Rng::new(0xfeed_f00d_2026_0002);
    let mut accepted = 0usize;
    let mut errors = 0usize;
    for sample in 0..20_000usize {
        let src = BufferInfo::new(rng.pick(&sizes), BufferUsages(rng.pick(&usage_sets)));
        let dst = BufferInfo::new(rng.pick(&sizes), BufferUsages(rng.pick(&usage_sets)));
        let src_offset = rng.pick(&offsets);
        let dst_offset = rng.pick(&offsets);
        let size = rng.pick(&some_sizes);
        let same = rng.chance(8);
        let downlevel = if rng.chance(50) {
            DL_UNRESTRICTED_INDEX_BUFFER
        } else {
            0
        };
        let ctx = CopyCommandContext {
            features: Features::empty(),
            downlevel: DownlevelFlags(downlevel),
            depth_texture_and_buffer_copies: true,
        };
        let got = validate_buffer_to_buffer(&src, src_offset, &dst, dst_offset, size, same, &ctx);
        let exp = oracle_b2b(&src, src_offset, &dst, dst_offset, size, same, downlevel);
        assert_eq!(
            got, exp,
            "b2b sample {} src={:?}@{} dst={:?}@{} size={:?} same={} downlevel={:#x}",
            sample, src, src_offset, dst, dst_offset, size, same, downlevel
        );
        if got.is_ok() {
            accepted += 1;
        } else {
            errors += 1;
        }
    }
    assert!(accepted > 100, "expected accepted b2b copies, got {}", accepted);
    assert!(errors > 100, "expected rejected b2b copies, got {}", errors);
}

// ===========================================================================
// 4. Same-texture overlap helper oracle
// ===========================================================================

const FA_COLOR: u8 = 1 << 0;
const FA_DEPTH: u8 = 1 << 1;
const FA_STENCIL: u8 = 1 << 2;
const FA_PLANE_0: u8 = 1 << 3;
const FA_PLANE_1: u8 = 1 << 4;
const FA_PLANE_2: u8 = 1 << 5;

fn oracle_format_aspects(f: F) -> u8 {
    match f {
        F::Stencil8 => FA_STENCIL,
        F::Depth16Unorm | F::Depth24Plus | F::Depth32Float => FA_DEPTH,
        F::Depth24PlusStencil8 | F::Depth32FloatStencil8 => FA_DEPTH | FA_STENCIL,
        F::NV12 | F::P010 => FA_PLANE_0 | FA_PLANE_1,
        _ => FA_COLOR,
    }
}

fn oracle_aspect_mask(a: TextureAspect) -> u8 {
    match a {
        TextureAspect::All => 0x3F,
        TextureAspect::DepthOnly => FA_DEPTH,
        TextureAspect::StencilOnly => FA_STENCIL,
        TextureAspect::Plane0 => FA_PLANE_0,
        TextureAspect::Plane1 => FA_PLANE_1,
        TextureAspect::Plane2 => FA_PLANE_2,
    }
}

fn oracle_overlap(
    src: &TexelCopyTextureInfo,
    dst: &TexelCopyTextureInfo,
    format: F,
    array_layer_count: u32,
) -> Result<(), CopyCommandError> {
    let sa = oracle_format_aspects(format) & oracle_aspect_mask(src.aspect);
    let da = oracle_format_aspects(format) & oracle_aspect_mask(dst.aspect);
    if sa & da == 0 {
        return Ok(());
    }
    let src_end = src.origin.z.saturating_add(array_layer_count);
    let dst_end = dst.origin.z.saturating_add(array_layer_count);
    if src.origin.z >= dst_end || dst.origin.z >= src_end {
        return Ok(());
    }
    if src.mip_level != dst.mip_level {
        return Ok(());
    }
    Err(CopyCommandError::InvalidCopyWithinSameTexture {
        src_aspects: src.aspect,
        dst_aspects: dst.aspect,
        src_origin_z: src.origin.z,
        dst_origin_z: dst.origin.z,
        array_layer_count,
    })
}

#[test]
fn same_texture_overlap_matrix_matches_independent_oracle() {
    let formats = [
        F::Rgba8Unorm,
        F::Depth24PlusStencil8,
        F::Depth32Float,
        F::Depth16Unorm,
        F::Stencil8,
        F::NV12,
        F::P010,
        F::Depth32FloatStencil8,
    ];
    let aspects = [
        TextureAspect::All,
        TextureAspect::DepthOnly,
        TextureAspect::StencilOnly,
        TextureAspect::Plane0,
        TextureAspect::Plane1,
        TextureAspect::Plane2,
    ];
    let zs = [0u32, 0, 1, 2, 3, 6, 11, u32::MAX - 1, u32::MAX];
    let counts = [0u32, 1, 2, 3, 6, 11, u32::MAX - 1, u32::MAX];
    let mips = [0u32, 0, 1, 2, 3];
    let mut rng = Rng::new(0xfeed_f00d_2026_0003);
    let mut accepted = 0usize;
    let mut rejected = 0usize;
    for sample in 0..20_000usize {
        let format = rng.pick(&formats);
        let src = TexelCopyTextureInfo {
            mip_level: rng.pick(&mips),
            origin: Origin3d {
                x: 0,
                y: 0,
                z: rng.pick(&zs),
            },
            aspect: rng.pick(&aspects),
        };
        let dst = TexelCopyTextureInfo {
            mip_level: rng.pick(&mips),
            origin: Origin3d {
                x: 0,
                y: 0,
                z: rng.pick(&zs),
            },
            aspect: rng.pick(&aspects),
        };
        let count = rng.pick(&counts);
        let got = validate_copy_within_same_texture(&src, &dst, format, count);
        let exp = oracle_overlap(&src, &dst, format, count);
        assert_eq!(
            got, exp,
            "overlap sample {} format={:?} src={:?} dst={:?} count={}",
            sample, format, src, dst, count
        );
        if got.is_ok() {
            accepted += 1;
        } else {
            rejected += 1;
        }
    }
    assert!(accepted > 100, "expected accepted overlaps, got {}", accepted);
    assert!(rejected > 100, "expected rejected overlaps, got {}", rejected);

    // D3 quirk: array_layer_count is 1, so distinct depth z values do not
    // overlap according to the helper (upstream behaviour).
    let a = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d { x: 0, y: 0, z: 0 },
        aspect: TextureAspect::All,
    };
    let b = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d { x: 0, y: 0, z: 1 },
        aspect: TextureAspect::All,
    };
    assert_eq!(
        validate_copy_within_same_texture(&a, &b, F::Rgba8Unorm, 1),
        Ok(())
    );
    assert_eq!(
        validate_copy_within_same_texture(&a, &b, F::Rgba8Unorm, 2),
        Err(CopyCommandError::InvalidCopyWithinSameTexture {
            src_aspects: TextureAspect::All,
            dst_aspects: TextureAspect::All,
            src_origin_z: 0,
            dst_origin_z: 1,
            array_layer_count: 2,
        })
    );
}

// ===========================================================================
// 5. Pipeline orchestrator: independent order probes
// ===========================================================================

fn fmt_entry(format: F, blendable: bool, msaa_x4: bool) -> FormatFeaturesEntry {
    let mut flags = TextureFormatFeatureFlags::empty();
    if blendable {
        flags = flags.union(TextureFormatFeatureFlags::BLENDABLE);
    }
    if msaa_x4 {
        flags = flags.union(TextureFormatFeatureFlags::MULTISAMPLE_X4);
    }
    FormatFeaturesEntry {
        format,
        features: TextureFormatFeatures {
            allowed_usages: TextureUsages::all(),
            flags,
        },
    }
}

fn pipeline_ctx(caps: PipelineCapabilities) -> PipelineValidationContext {
    PipelineValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
        capabilities: caps,
        format_features: vec![
            fmt_entry(F::Rgba8Unorm, true, true),
            fmt_entry(F::Bgra8Unorm, true, true),
            fmt_entry(F::Rgba16Float, true, true),
            fmt_entry(F::Rgba32Float, true, true),
            fmt_entry(F::Depth24Plus, false, true),
            fmt_entry(F::Depth32Float, false, true),
            fmt_entry(F::Depth32FloatStencil8, false, true),
        ],
    }
}

fn target(format: F) -> ColorTargetState {
    ColorTargetState {
        format,
        blend: None,
        write_mask: ColorWrites::ALL,
    }
}

fn descriptor(colors: Vec<Option<ColorTargetState>>) -> RenderPipelineStateDescriptor {
    RenderPipelineStateDescriptor {
        primitive: PrimitiveState::default(),
        multisample: MultisampleState::default(),
        color_targets: colors,
        depth_stencil: None,
    }
}

#[test]
fn pipeline_orchestrator_order_probes() {
    use ColorStateError as CE;
    use ColorAttachmentError as CA;
    use PipelineValidationError as PE;

    let all = PipelineCapabilities::all();

    // Sanity: default state with one valid target passes.
    assert_eq!(
        validate_render_pipeline_state(&descriptor(vec![Some(target(F::Rgba8Unorm))]), &pipeline_ctx(all)),
        Ok(())
    );

    // (a) color attachment count runs before independent blend.
    let mut ctx = pipeline_ctx(PipelineCapabilities::default());
    ctx.limits.max_color_attachments = 1;
    let mut second = target(F::Rgba8Unorm);
    second.write_mask = ColorWrites::RED;
    assert_eq!(
        validate_render_pipeline_state(
            &descriptor(vec![Some(target(F::Rgba8Unorm)), Some(second.clone())]),
            &ctx
        ),
        Err(PE::ColorAttachment(CA::TooMany { given: 2, limit: 1 }))
    );

    // (b) independent blend runs before primitive state.
    let mut d = descriptor(vec![Some(target(F::Rgba8Unorm)), Some(second.clone())]);
    d.primitive.strip_index_format = Some(wgpu_rattle::pipeline::IndexFormat::Uint16);
    d.primitive.topology = PrimitiveTopology::TriangleList;
    assert_eq!(
        validate_render_pipeline_state(&d, &pipeline_ctx(PipelineCapabilities::default())),
        Err(PE::MissingCapability(PipelineCapability::IndependentBlend))
    );

    // (c) primitive state runs before color state.
    let mut bad_mask = target(F::Rgba8Unorm);
    bad_mask.write_mask = ColorWrites(0x80);
    let mut d = descriptor(vec![Some(bad_mask.clone())]);
    d.primitive.strip_index_format = Some(wgpu_rattle::pipeline::IndexFormat::Uint16);
    assert_eq!(
        validate_render_pipeline_state(&d, &pipeline_ctx(all)),
        Err(PE::StripIndexFormatForNonStripTopology {
            strip_index_format: Some(wgpu_rattle::pipeline::IndexFormat::Uint16),
            topology: PrimitiveTopology::TriangleList,
        })
    );

    // (d) color state runs before bytes-per-sample and depth state.
    let mut ctx = pipeline_ctx(all);
    ctx.limits.max_color_attachment_bytes_per_sample = 4;
    let mut d = descriptor(vec![Some(bad_mask.clone())]);
    d.depth_stencil = Some(DepthStencilState {
        format: F::Rgba8Unorm, // not a depth/stencil format: would error later
        depth_write_enabled: None,
        depth_compare: None,
        stencil: StencilState::default(),
        bias: DepthBiasState::default(),
    });
    assert_eq!(
        validate_render_pipeline_state(&d, &ctx),
        Err(PE::ColorState {
            target: 0,
            error: CE::InvalidWriteMask(ColorWrites(0x80)),
        })
    );

    // (e) bytes-per-sample runs before depth/stencil state.
    let d2 = descriptor(vec![Some(target(F::Rgba8Unorm))]);
    let mut d = d2;
    d.depth_stencil = Some(DepthStencilState {
        format: F::Rgba8Unorm,
        depth_write_enabled: None,
        depth_compare: None,
        stencil: StencilState::default(),
        bias: DepthBiasState::default(),
    });
    assert_eq!(
        validate_render_pipeline_state(&d, &ctx),
        Err(PE::ColorAttachment(CA::TooManyBytesPerSample {
            total: 8,
            limit: 4,
        }))
    );

    // (f) NoTargetSpecified runs before the pipeline-wide sample count check.
    let mut d = descriptor(Vec::new());
    d.multisample.count = 3;
    assert_eq!(
        validate_render_pipeline_state(&d, &pipeline_ctx(all)),
        Err(PE::NoTargetSpecified)
    );

    // (g) top-level sample count runs last; with a target, the per-format
    //     sample-count check is reported first for count > 1.
    let mut d = descriptor(vec![Some(target(F::Rgba8Unorm))]);
    d.multisample.count = 0;
    assert_eq!(
        validate_render_pipeline_state(&d, &pipeline_ctx(all)),
        Err(PE::InvalidSampleCount(0))
    );
    let mut d = descriptor(vec![Some(target(F::Rgba8Unorm))]);
    d.multisample.count = 3;
    assert_eq!(
        validate_render_pipeline_state(&d, &pipeline_ctx(all)),
        Err(PE::ColorState {
            target: 0,
            error: CE::InvalidSampleCount {
                count: 3,
                format: F::Rgba8Unorm,
                supported: vec![1, 4],
            },
        })
    );

    // (h) dual-source blend on a non-zero target index (index counts None slots).
    let mut blend = BlendState::REPLACE;
    blend.color.src_factor = BlendFactor::Src1;
    let mut dual = target(F::Rgba8Unorm);
    dual.blend = Some(blend);
    let d = descriptor(vec![None, Some(dual)]);
    assert_eq!(
        validate_render_pipeline_state(&d, &pipeline_ctx(all)),
        Err(PE::ColorState {
            target: 1,
            error: CE::BlendFactorOnUnsupportedTarget {
                factor: BlendFactor::Src1,
                target: 1,
            },
        })
    );

    // (i) dual-source on target 0 with any extra target slot (even None).
    let mut blend = BlendState::REPLACE;
    blend.color.dst_factor = BlendFactor::OneMinusSrc1Alpha;
    let mut dual = target(F::Rgba8Unorm);
    dual.blend = Some(blend);
    let d = descriptor(vec![Some(dual), None]);
    assert_eq!(
        validate_render_pipeline_state(&d, &pipeline_ctx(all)),
        Err(PE::DualSourceBlendingWithMultipleColorTargets { count: 2 })
    );

    // (j) Min/Max blend ops require factor One.
    let mut blend = BlendState::REPLACE;
    blend.color.dst_factor = BlendFactor::One; // color Min(One, One) passes
    blend.color.operation = BlendOperation::Min;
    blend.alpha.src_factor = BlendFactor::Src;
    blend.alpha.operation = BlendOperation::Max;
    let mut t = target(F::Rgba8Unorm);
    t.blend = Some(blend);
    assert_eq!(
        validate_render_pipeline_state(&descriptor(vec![Some(t)]), &pipeline_ctx(all)),
        Err(PE::ColorState {
            target: 0,
            error: CE::InvalidMinMaxBlendFactor {
                factor: BlendFactor::Src,
                target: 0,
            },
        })
    );

    // (k) depth bias clamp gate, then topology check, after the depth block.
    let mut ds = DepthStencilState {
        format: F::Depth24Plus,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu_rattle::sampler::CompareFunction::Less),
        stencil: StencilState::default(),
        bias: DepthBiasState {
            constant: 0,
            slope_scale: 0.0,
            clamp: 1.0,
        },
    };
    let mut d = descriptor(vec![Some(target(F::Rgba8Unorm))]);
    d.depth_stencil = Some(ds.clone());
    let mut no_clamp = all;
    no_clamp.depth_bias_clamp = false;
    assert_eq!(
        validate_render_pipeline_state(&d, &pipeline_ctx(no_clamp)),
        Err(PE::MissingCapability(PipelineCapability::DepthBiasClamp))
    );
    // with the clamp gate available, a non-triangle topology fails.
    d.primitive.topology = PrimitiveTopology::PointList;
    assert_eq!(
        validate_render_pipeline_state(&d, &pipeline_ctx(all)),
        Err(PE::DepthStencilState(
            wgpu_rattle::pipeline::DepthStencilStateError::DepthBiasWithIncompatibleTopology(
                PrimitiveTopology::PointList
            )
        ))
    );
    // Without clamp, a disabled bias on a point topology is fine.
    ds.bias = DepthBiasState::default();
    let mut d = descriptor(vec![Some(target(F::Rgba8Unorm))]);
    d.depth_stencil = Some(ds);
    d.primitive.topology = PrimitiveTopology::PointList;
    assert_eq!(validate_render_pipeline_state(&d, &pipeline_ctx(all)), Ok(()));

    // check_color_attachment_count is a thin usize boundary helper.
    assert_eq!(check_color_attachment_count(8, 8), Ok(()));
    assert_eq!(
        check_color_attachment_count(9, 8),
        Err(CA::TooMany {
            given: 9,
            limit: 8
        })
    );
}
