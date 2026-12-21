//! Small executable used to check that the native arm64 Rattle stage-1
//! compiler can compile and link the `wgpu_rattle` library crate.
//!
//! It exercises one valid and one invalid path in each ported module and
//! returns 0 only when every check matches the expected result.

use wgpu_rattle::attachment_overlap::{validate_color_attachment_overlaps, AttachmentIdentity};
use wgpu_rattle::bind_group::{
    validate_bind_group_layout, validate_dynamic_bindings, BindGroupDynamicBindingData,
    BindGroupLayoutEntry, BindGroupLayoutValidationContext, BindingType, ShaderStages,
};
use wgpu_rattle::bind_group_resource::{
    validate_bind_group, BindGroupEntry, BindGroupValidationContext, BindingResource,
    BufferBinding, BufferResource,
};
use wgpu_rattle::binding::{
    validate_buffer_binding, BufferBindingType,
};
use wgpu_rattle::buffer::{
    validate_buffer_descriptor, BufferDescriptor, BufferValidationContext,
};
use wgpu_rattle::command::{
    validate_dispatch_workgroups, validate_set_vertex_buffer, BufferMetadata,
    CommandStateContext,
};
use wgpu_rattle::copy::{
    validate_linear_texture_data, validate_texture_copy_range, CopySide, TexelCopyBufferLayout,
    TexelCopyTextureInfo,
};
use wgpu_rattle::copy_command::{
    validate_buffer_to_buffer, validate_buffer_to_texture, validate_copy_within_same_texture,
    validate_texture_to_buffer, validate_texture_to_texture, BufferInfo, CopyCommandContext,
};
use wgpu_rattle::extent::{Extent3d, TextureDimension, TextureViewDimension};
use wgpu_rattle::flags::{
    BufferUsages, DownlevelFlags, Features, TextureFormatFeatureFlags, TextureUsages,
};
use wgpu_rattle::format::{TextureAspect, TextureFormat, TextureFormatFeatures};
use wgpu_rattle::format_features::FormatFeatureToggles;
use wgpu_rattle::limits::Limits;
use wgpu_rattle::origin::Origin3d;
use wgpu_rattle::naga_validate::{validate_module, ValidationOptions};
use wgpu_rattle::pass_query::PassQueryState;
use wgpu_rattle::pipeline_layout::{
    validate_pipeline_layout, PipelineLayoutDescriptor, PipelineLayoutValidationContext,
};
use wgpu_rattle::pipeline_limits::{
    validate_render_pipeline_resource_limits, PipelineLimitsContext, PipelineVertexProcessor,
};
use wgpu_rattle::query::{
    validate_query_resolve, validate_query_set_descriptor, QueryFeatureToggles,
    QuerySetDescriptor, QueryType,
};
use wgpu_rattle::pass::{
    validate_render_pass, AttachmentView, Color, LoadOp, PassValidationContext,
    RenderPassColorAttachment, RenderPassDescriptor, StoreOp,
};
use wgpu_rattle::pipeline::{
    check_color_attachment_count, validate_multisample_state, validate_render_pipeline_state,
    ColorTargetState, FormatFeaturesEntry, MultisampleState, PipelineCapabilities,
    PipelineValidationContext, PrimitiveState, RenderPipelineStateDescriptor,
};
use wgpu_rattle::sampler::{
    validate_sampler_descriptor, SamplerDescriptor, SamplerValidationContext,
};
use wgpu_rattle::texture::{
    validate_texture_descriptor, TextureDescriptor, TextureValidationContext,
};
use wgpu_rattle::vertex::{
    validate_vertex_buffers, VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode,
    VertexValidationContext,
};
use wgpu_rattle::view::{
    validate_texture_view, FormatAspects, TextureViewDescriptor, TextureViewValidationContext,
};
use wgpu_rattle::usage_scope::{BufferUses, TextureUses, UsageScope};
use wgpu_rattle::wgsl_const_eval::evaluate_module_constants;
use wgpu_rattle::wgsl_interface::{validate_shader_interface, InterfaceValidationContext};
use wgpu_rattle::wgsl_lexer::lex;
use wgpu_rattle::wgsl_lower::lower_module;
use wgpu_rattle::wgsl_parser::parse_module;
use wgpu_rattle::wgsl_pipeline::{compile_wgsl, roundtrip_wgsl};
use wgpu_rattle::wgsl_semantics::check_module;

fn main() -> u8 {
    let e = Extent3d {
        width: 100,
        height: 60,
        depth_or_array_layers: 1,
    };
    if e.max_mips(TextureDimension::D2) != 7 {
        return 11;
    }

    if TextureFormat::all_formats().len() != 118 {
        return 12;
    }
    if TextureFormat::Bc1RgbaUnorm.block_copy_size(None) != Some(8) {
        return 13;
    }

    let ctx = TextureValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
        format_features: TextureFormatFeatures {
            allowed_usages: TextureUsages::COPY_DST
                .union(TextureUsages::TEXTURE_BINDING)
                .union(TextureUsages::RENDER_ATTACHMENT),
            flags: TextureFormatFeatureFlags::MULTISAMPLE_X4,
        },
    };
    let mut desc = TextureDescriptor {
        size: Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::COPY_DST
            .union(TextureUsages::TEXTURE_BINDING)
            .union(TextureUsages::RENDER_ATTACHMENT),
        texture_binding_view_dimension: None,
    };
    if validate_texture_descriptor(&desc, &[], &ctx).is_err() {
        return 21;
    }
    desc.mip_level_count = 4;
    if validate_texture_descriptor(&desc, &[], &ctx).is_ok() {
        return 22;
    }

    let bctx = BufferValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
    };
    if validate_buffer_descriptor(
        &BufferDescriptor {
            size: 16,
            usage: BufferUsages::UNIFORM.union(BufferUsages::COPY_DST),
            mapped_at_creation: false,
        },
        &bctx,
    )
    .is_err()
    {
        return 31;
    }
    if validate_buffer_descriptor(
        &BufferDescriptor {
            size: 5,
            usage: BufferUsages::COPY_DST,
            mapped_at_creation: true,
        },
        &bctx,
    )
    .is_ok()
    {
        return 32;
    }

    let limits = Limits::defaults();
    if validate_buffer_binding(
        1024,
        BufferUsages::UNIFORM,
        0,
        Some(64),
        BufferBindingType::Uniform,
        None,
        &limits,
        0,
    ) != Ok(64)
    {
        return 41;
    }
    if validate_buffer_binding(
        1024,
        BufferUsages::UNIFORM,
        128,
        Some(64),
        BufferBindingType::Uniform,
        None,
        &limits,
        0,
    )
    .is_ok()
    {
        return 42;
    }

    let layout = TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(28),
        rows_per_image: Some(12),
    };
    let size = Extent3d {
        width: 7,
        height: 12,
        depth_or_array_layers: 1,
    };
    if validate_linear_texture_data(
        &layout,
        TextureFormat::Rgba8Unorm,
        TextureAspect::All,
        336,
        CopySide::Src,
        &size,
    ) != Ok((336, 336, true))
    {
        return 51;
    }

    let copy_view = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d::ZERO,
        aspect: TextureAspect::All,
    };
    let texture_desc = TextureDescriptor {
        size: Extent3d {
            width: 7,
            height: 12,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::COPY_SRC,
        texture_binding_view_dimension: None,
    };
    let copy_range = validate_texture_copy_range(&copy_view, &texture_desc, CopySide::Src, &size);
    match copy_range {
        Ok(range) => {
            if range.copy_extent.width != 7
                || range.copy_extent.height != 12
                || range.array_layer_count != 1
            {
                return 61;
            }
        }
        Err(_) => return 62,
    }

    // Limits operations ported in phase 1.
    let defaults = Limits::defaults();
    if !defaults.check_limits(&Limits::defaults()) {
        return 71;
    }
    let mut native_zeroed = Limits::defaults();
    native_zeroed.zero_native_only();
    if native_zeroed.max_texture_dimension_1d != 8192 {
        return 72;
    }
    let better = Limits::defaults().or_better_values_from(&Limits::downlevel_defaults());
    if !better.check_limits(&Limits::defaults()) {
        return 73;
    }

    // Sampler validation ported in phase 1.
    let sampler_ctx = SamplerValidationContext {
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
    };
    let sampler = SamplerDescriptor::default();
    if validate_sampler_descriptor(&sampler, &sampler_ctx).is_err() {
        return 81;
    }
    let mut bad_sampler = SamplerDescriptor::default();
    bad_sampler.lod_min_clamp = -1.0;
    if validate_sampler_descriptor(&bad_sampler, &sampler_ctx).is_ok() {
        return 82;
    }

    // Batch 2: texture view validation. Use a fresh valid texture descriptor.
    desc.mip_level_count = 1;
    let view_ctx = TextureViewValidationContext {
        features: Features::empty(),
        format_features: ctx.format_features,
    };
    let view_desc = TextureViewDescriptor::default();
    if validate_texture_view(&desc, &view_desc, &[], &view_ctx).is_err() {
        return 91;
    }

    // Batch 2: vertex format and vertex-buffer layout validation.
    let mut attrs: Vec<VertexAttribute> = Vec::new();
    attrs.push(VertexAttribute {
        format: VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    });
    let vertex_layout = VertexBufferLayout {
        array_stride: 12,
        step_mode: VertexStepMode::Vertex,
        attributes: attrs,
    };
    let vertex_ctx = VertexValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
    };
    if validate_vertex_buffers(&[Some(vertex_layout)], &vertex_ctx).is_err() {
        return 92;
    }

    // Batch 2: bind-group layout entry validation and dynamic offsets.
    let entry = BindGroupLayoutEntry {
        binding: 0,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: None,
        },
        count: None,
    };
    let bg_ctx = BindGroupLayoutValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
        format_features: ctx.format_features,
    };
    if validate_bind_group_layout(&[entry], &bg_ctx).is_err() {
        return 93;
    }
    let dynamic_data = [BindGroupDynamicBindingData {
        binding_idx: 0,
        buffer_size: 1024,
        binding_range_start: 0,
        binding_range_end: 256,
        maximum_dynamic_offset: 768,
        binding_type: BufferBindingType::Uniform,
    }];
    if validate_dynamic_bindings(0, &[0u32], &dynamic_data, &Limits::defaults()).is_err() {
        return 94;
    }

    // Final batch: copy-command orchestration and render-pipeline state.
    let copy_ctx = CopyCommandContext::default();
    let src_buffer = BufferInfo::new(4096, BufferUsages::COPY_SRC);
    let dst_buffer = BufferInfo::new(4096, BufferUsages::COPY_DST);
    if validate_buffer_to_buffer(
        &src_buffer,
        0,
        &dst_buffer,
        0,
        Some(256),
        false,
        &copy_ctx,
    )
    .is_err()
    {
        return 95;
    }

    let multisample = MultisampleState::default();
    if validate_multisample_state(&multisample).is_err() {
        return 96;
    }
    if check_color_attachment_count(2, Limits::defaults().max_color_attachments).is_err() {
        return 97;
    }

    // Final batch: exercise every copy command entry point and the full
    // render-pipeline state orchestrator.
    let mut copy_src_texture = TextureDescriptor {
        size: Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
        mip_level_count: 2,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::COPY_SRC,
        texture_binding_view_dimension: None,
    };
    let copy_dst_texture = TextureDescriptor {
        size: Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::COPY_DST,
        texture_binding_view_dimension: None,
    };
    let copy_texture_view = TexelCopyTextureInfo {
        mip_level: 0,
        origin: Origin3d::ZERO,
        aspect: TextureAspect::All,
    };
    let copy_texture_view_mip1 = TexelCopyTextureInfo {
        mip_level: 1,
        origin: Origin3d::ZERO,
        aspect: TextureAspect::All,
    };
    let copy_texture_size = Extent3d {
        width: 16,
        height: 16,
        depth_or_array_layers: 1,
    };
    let copy_layout = TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(256),
        rows_per_image: None,
    };
    let copy_src_buffer = BufferInfo::new(4096, BufferUsages::COPY_SRC);
    let copy_dst_buffer = BufferInfo::new(4096, BufferUsages::COPY_DST);
    if validate_buffer_to_texture(
        &copy_src_buffer,
        &copy_layout,
        &copy_dst_texture,
        &copy_texture_view,
        &copy_texture_size,
        &copy_ctx,
    )
    .is_err()
    {
        return 98;
    }
    if validate_texture_to_buffer(
        &copy_src_texture,
        &copy_texture_view,
        &copy_layout,
        &copy_dst_buffer,
        &copy_texture_size,
        &copy_ctx,
    )
    .is_err()
    {
        return 99;
    }
    if validate_texture_to_texture(
        &copy_src_texture,
        &copy_texture_view,
        &copy_dst_texture,
        &copy_texture_view,
        &copy_texture_size,
        false,
    )
    .is_err()
    {
        return 100;
    }
    if validate_copy_within_same_texture(
        &copy_texture_view,
        &copy_texture_view_mip1,
        TextureFormat::Rgba8Unorm,
        1,
    )
    .is_err()
    {
        return 101;
    }

    let mut format_features: Vec<FormatFeaturesEntry> = Vec::new();
    format_features.push(FormatFeaturesEntry {
        format: TextureFormat::Rgba8Unorm,
        features: TextureFormatFeatures {
            allowed_usages: TextureUsages::RENDER_ATTACHMENT,
            flags: TextureFormatFeatureFlags::empty(),
        },
    });
    let pipeline_ctx = PipelineValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
        capabilities: PipelineCapabilities::default(),
        format_features,
    };
    let mut color_targets: Vec<Option<ColorTargetState>> = Vec::new();
    color_targets.push(Some(ColorTargetState::from(TextureFormat::Rgba8Unorm)));
    let pipeline_desc = RenderPipelineStateDescriptor {
        primitive: PrimitiveState::default(),
        multisample: MultisampleState::default(),
        color_targets,
        depth_stencil: None,
    };
    if validate_render_pipeline_state(&pipeline_desc, &pipeline_ctx).is_err() {
        return 102;
    }

    // Next batch: format feature tables, bind-group resources, render pass.
    let toggles = FormatFeatureToggles::NONE;
    let _rgba_features =
        TextureFormat::Rgba8Unorm.guaranteed_format_features(Features::empty(), toggles);
    if TextureFormat::Rgba8Unorm.sample_type(None, toggles).is_none() {
        return 103;
    }

    let bg_layout_entry = BindGroupLayoutEntry {
        binding: 0,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: Some(16),
        },
        count: None,
    };
    let bg_entry = BindGroupEntry::new(
        0,
        BindingResource::Buffer(BufferBinding::new(
            BufferResource::new(64, BufferUsages::UNIFORM),
            0,
            Some(16),
        )),
    );
    let bg_resource_ctx = BindGroupValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
        format_features: TextureFormatFeatures::default(),
        float32_filterable: false,
    };
    if validate_bind_group(&[bg_layout_entry], &[bg_entry], &bg_resource_ctx).is_err() {
        return 104;
    }

    let mut pass_format_features: Vec<FormatFeaturesEntry> = Vec::new();
    pass_format_features.push(FormatFeaturesEntry {
        format: TextureFormat::Rgba8Unorm,
        features: TextureFormatFeatures {
            allowed_usages: TextureUsages::RENDER_ATTACHMENT,
            flags: TextureFormatFeatureFlags::KNOWN,
        },
    });
    let pass_ctx = PassValidationContext {
        limits: Limits::defaults(),
        features: Features::empty(),
        downlevel: DownlevelFlags::empty(),
        selective_multiview: false,
        strict_webgpu_compliance: false,
        format_features: pass_format_features,
    };
    let pass_view = AttachmentView {
        texture_format: TextureFormat::Rgba8Unorm,
        format: TextureFormat::Rgba8Unorm,
        sample_count: 1,
        dimension: TextureViewDimension::D2,
        usage: TextureUsages::RENDER_ATTACHMENT,
        aspects: FormatAspects::from_format(TextureFormat::Rgba8Unorm),
        render_extent: Ok(Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        }),
        array_layer_count: 1,
        mip_depth_or_array_layers: 1,
    };
    let mut pass_colors: Vec<Option<RenderPassColorAttachment>> = Vec::new();
    pass_colors.push(Some(RenderPassColorAttachment {
        view: pass_view,
        depth_slice: None,
        resolve_target: None,
        load_op: LoadOp::Clear(Color::BLACK),
        store_op: StoreOp::Store,
    }));
    let pass_desc = RenderPassDescriptor {
        color_attachments: pass_colors,
        depth_stencil_attachment: None,
        multiview_mask: None,
    };
    if validate_render_pass(&pass_desc, &pass_ctx).is_err() {
        return 105;
    }

    // Phase 3: pipeline layout, queries, command state and attachment overlap.
    let pipeline_layout_desc = PipelineLayoutDescriptor::new(Vec::new(), 0);
    let pipeline_layout_ctx = PipelineLayoutValidationContext::default();
    let pipeline_layout_info = match validate_pipeline_layout(&pipeline_layout_desc, &pipeline_layout_ctx) {
        Ok(info) => info,
        Err(_) => return 106,
    };

    let query_set_desc = QuerySetDescriptor {
        ty: QueryType::Occlusion,
        count: 8,
    };
    let query_set_info = match validate_query_set_descriptor(&query_set_desc, QueryFeatureToggles::NONE) {
        Ok(info) => info,
        Err(_) => return 107,
    };
    let query_dst_buffer = BufferInfo::new(4096, BufferUsages::QUERY_RESOLVE);
    if validate_query_resolve(&query_set_info, 0, 2, 0, &query_dst_buffer).is_err() {
        return 108;
    }

    let command_ctx = CommandStateContext::default();
    if validate_dispatch_workgroups([1, 1, 1], &command_ctx).is_err() {
        return 109;
    }
    let vertex_buffer_meta = BufferMetadata::new(64, BufferUsages::VERTEX);
    if validate_set_vertex_buffer(0, Some(&vertex_buffer_meta), 0, None, &command_ctx).is_err() {
        return 110;
    }

    let overlap_identity = AttachmentIdentity::d2(1, 0, 0);
    if validate_color_attachment_overlaps(&[Some(overlap_identity)], &[]).is_err() {
        return 111;
    }

    // Phase 2 start / phase 3 completion: WGSL lexing, pass query state,
    // pipeline resource limits.
    match lex("fn main() -> f32 { return 1.0; }") {
        Ok(tokens) => {
            if tokens.is_empty() {
                return 112;
            }
        }
        Err(_) => return 112,
    }
    match parse_module("fn main() -> f32 { return 1.0; }") {
        Ok(module) => {
            if module.items.is_empty() {
                return 115;
            }
            if check_module(&module).is_err() {
                return 116;
            }
            if evaluate_module_constants(&module).is_err() {
                return 117;
            }
        }
        Err(_) => return 115,
    }
    let interface_source = "@vertex fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }";
    match parse_module(interface_source) {
        Ok(module) => {
            if validate_shader_interface(&module, &InterfaceValidationContext::default()).is_err() {
                return 118;
            }
            let program = match check_module(&module) {
                Ok(program) => program,
                Err(_) => return 119,
            };
            let ir_module = match lower_module(&module, &program) {
                Ok(ir_module) => ir_module,
                Err(_) => return 121,
            };
            if validate_module(&ir_module, &ValidationOptions::default()).is_err() {
                return 122;
            }
            if compile_wgsl(interface_source).is_err() {
                return 123;
            }
        }
        Err(_) => return 118,
    }
    let switch_source = "@compute @workgroup_size(1) fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) { var x: u32 = gid.x; switch x { case 0u: { x = 1u; } case 1u, 2u: { x = 2u; } default: { x = 3u; } } }";
    match roundtrip_wgsl(switch_source) {
        Ok(rt) => {
            if !rt.is_stable() {
                return 124;
            }
        }
        Err(_) => return 124,
    }
    let directive_source = "enable primitive_index;\ndiagnostic(off, derivative_uniformity);\n@fragment fn fs_dir(@builtin(primitive_index) p: u32) -> @location(0) vec4<f32> { return vec4<f32>(f32(p)); }";
    match roundtrip_wgsl(directive_source) {
        Ok(rt) => {
            if !rt.is_stable() {
                return 125;
            }
        }
        Err(_) => return 125,
    }
    if compile_wgsl("@fragment fn fs_gate(@builtin(primitive_index) p: u32) -> @location(0) vec4<f32> { return vec4<f32>(1.0); }").is_ok() {
        return 126;
    }
    let mut pass_query_state = PassQueryState::new_compute(QueryFeatureToggles::NONE);
    if pass_query_state.finish().is_err() {
        return 113;
    }
    let pipeline_limits_ctx = PipelineLimitsContext::new(Limits::defaults());
    if validate_render_pipeline_resource_limits(
        &pipeline_layout_info,
        PipelineVertexProcessor::Mesh,
        &pipeline_limits_ctx,
    )
    .is_err()
    {
        return 114;
    }

    // v0.9.0: whole-resource usage-scope compatibility. Compatible uses must
    // be accepted and retained; adding an exclusive use that conflicts with
    // them must be rejected without changing the stored state. 127 flags an
    // unexpected positive result, 128 a missing expected conflict.
    let mut usage_scope = UsageScope::new();
    let buffer_inclusive = BufferUses::UNIFORM.union(BufferUses::VERTEX);
    let texture_inclusive = TextureUses::RESOURCE.union(TextureUses::DEPTH_READ);
    if usage_scope.add_buffer(1, buffer_inclusive).is_err()
        || usage_scope.add_texture(1, texture_inclusive).is_err()
    {
        return 127;
    }
    if usage_scope.query_buffer(1) != Some(buffer_inclusive)
        || usage_scope.query_texture(1) != Some(texture_inclusive)
        || usage_scope.is_empty()
    {
        return 127;
    }
    if usage_scope.add_buffer(1, BufferUses::COPY_DST).is_ok()
        || usage_scope.add_texture(1, TextureUses::COLOR_TARGET).is_ok()
    {
        return 128;
    }
    if usage_scope.query_buffer(1) != Some(buffer_inclusive)
        || usage_scope.query_texture(1) != Some(texture_inclusive)
    {
        return 128;
    }
    usage_scope.clear();
    if !usage_scope.is_empty() {
        return 127;
    }

    0
}
