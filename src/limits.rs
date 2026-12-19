//! Device limits consumed by validation, mirroring `wgpu_types::Limits`.
//!
//! All 61 fields and their WebGPU default values are copied from the pinned
//! upstream source (wgpu 31.0.x / trunk commit `cf742e1d`). This module also
//! ports the pure `Limits` operations: the downlevel / WebGL2 / unlimited
//! presets, the `using_*` adapters, `check_limits` /
//! `check_limits_with_fail_fn`, `or_better_values_from`,
//! `or_worse_values_from` and `zero_native_only`.
//!
//! The upstream `with_limits!` metadata (field order, and whether a field is a
//! maximum or a minimum) is written out explicitly in each method instead of
//! with a macro, keeping the source in the Rattle Rust dialect. The two
//! alignment limits are the only "minimum" limits; every other field is a
//! maximum. `const fn` is omitted throughout (Rattle evaluates the defaults in
//! ordinary functions).

/// Limits requested for a device. Defaults match `wgpu_types::Limits::defaults()`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_texture_dimension_1d: u32,
    pub max_texture_dimension_2d: u32,
    pub max_texture_dimension_3d: u32,
    pub max_texture_array_layers: u32,
    pub max_bind_groups: u32,
    pub max_bind_groups_plus_vertex_buffers: u32,
    pub max_bindings_per_bind_group: u32,
    pub max_dynamic_uniform_buffers_per_pipeline_layout: u32,
    pub max_dynamic_storage_buffers_per_pipeline_layout: u32,
    pub max_sampled_textures_per_shader_stage: u32,
    pub max_samplers_per_shader_stage: u32,
    pub max_storage_buffers_per_shader_stage: u32,
    pub max_storage_buffers_in_vertex_stage: u32,
    pub max_storage_buffers_in_fragment_stage: u32,
    pub max_storage_textures_per_shader_stage: u32,
    pub max_storage_textures_in_vertex_stage: u32,
    pub max_storage_textures_in_fragment_stage: u32,
    pub max_uniform_buffers_per_shader_stage: u32,
    pub max_binding_array_elements_per_shader_stage: u32,
    pub max_binding_array_acceleration_structure_elements_per_shader_stage: u32,
    pub max_binding_array_sampler_elements_per_shader_stage: u32,
    pub max_uniform_buffer_binding_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub max_vertex_buffers: u32,
    pub max_buffer_size: u64,
    pub max_vertex_attributes: u32,
    pub max_vertex_buffer_array_stride: u32,
    pub max_inter_stage_shader_variables: u32,
    pub min_uniform_buffer_offset_alignment: u32,
    pub min_storage_buffer_offset_alignment: u32,
    pub max_color_attachments: u32,
    pub max_color_attachment_bytes_per_sample: u32,
    pub max_compute_workgroup_storage_size: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_workgroup_size_y: u32,
    pub max_compute_workgroup_size_z: u32,
    pub max_compute_workgroups_per_dimension: u32,
    pub max_immediate_size: u32,
    pub max_non_sampler_bindings: u32,
    pub max_task_workgroup_total_count: u32,
    pub max_task_workgroups_per_dimension: u32,
    pub max_mesh_workgroup_total_count: u32,
    pub max_mesh_workgroups_per_dimension: u32,
    pub max_task_invocations_per_workgroup: u32,
    pub max_task_invocations_per_dimension: u32,
    pub max_mesh_invocations_per_workgroup: u32,
    pub max_mesh_invocations_per_dimension: u32,
    pub max_task_payload_size: u32,
    pub max_mesh_output_vertices: u32,
    pub max_mesh_output_primitives: u32,
    pub max_mesh_output_layers: u32,
    pub max_mesh_multiview_view_count: u32,
    pub max_blas_primitive_count: u32,
    pub max_blas_geometry_count: u32,
    pub max_tlas_instance_count: u32,
    pub max_acceleration_structures_per_shader_stage: u32,
    pub max_buffers_and_acceleration_structures_per_shader_stage: u32,
    pub max_multiview_view_count: u32,
    pub max_ray_dispatch_count: u32,
    pub max_ray_recursion_depth: u32,
}

impl Limits {
    /// The WebGPU-guaranteed default limits; identical to upstream `Limits::defaults()`.
    #[must_use]
    pub fn defaults() -> Self {
        Self {
            max_texture_dimension_1d: 8192u32,
            max_texture_dimension_2d: 8192u32,
            max_texture_dimension_3d: 2048u32,
            max_texture_array_layers: 256u32,
            max_bind_groups: 4u32,
            max_bind_groups_plus_vertex_buffers: 24u32,
            max_bindings_per_bind_group: 1000u32,
            max_dynamic_uniform_buffers_per_pipeline_layout: 8u32,
            max_dynamic_storage_buffers_per_pipeline_layout: 4u32,
            max_sampled_textures_per_shader_stage: 16u32,
            max_samplers_per_shader_stage: 16u32,
            max_storage_buffers_per_shader_stage: 8u32,
            max_storage_buffers_in_vertex_stage: 8u32,
            max_storage_buffers_in_fragment_stage: 8u32,
            max_storage_textures_per_shader_stage: 4u32,
            max_storage_textures_in_vertex_stage: 4u32,
            max_storage_textures_in_fragment_stage: 4u32,
            max_uniform_buffers_per_shader_stage: 12u32,
            max_binding_array_elements_per_shader_stage: 0u32,
            max_binding_array_acceleration_structure_elements_per_shader_stage: 0u32,
            max_binding_array_sampler_elements_per_shader_stage: 0u32,
            max_uniform_buffer_binding_size: 64 << 10u64,
            max_storage_buffer_binding_size: 128 << 20u64,
            max_vertex_buffers: 8u32,
            max_buffer_size: 256 << 20u64,
            max_vertex_attributes: 16u32,
            max_vertex_buffer_array_stride: 2048u32,
            max_inter_stage_shader_variables: 16u32,
            min_uniform_buffer_offset_alignment: 256u32,
            min_storage_buffer_offset_alignment: 256u32,
            max_color_attachments: 8u32,
            max_color_attachment_bytes_per_sample: 32u32,
            max_compute_workgroup_storage_size: 16384u32,
            max_compute_invocations_per_workgroup: 256u32,
            max_compute_workgroup_size_x: 256u32,
            max_compute_workgroup_size_y: 256u32,
            max_compute_workgroup_size_z: 64u32,
            max_compute_workgroups_per_dimension: 65535u32,
            max_immediate_size: 0u32,
            max_non_sampler_bindings: 1000000u32,
            max_task_workgroup_total_count: 0u32,
            max_task_workgroups_per_dimension: 0u32,
            max_mesh_workgroup_total_count: 0u32,
            max_mesh_workgroups_per_dimension: 0u32,
            max_task_invocations_per_workgroup: 0u32,
            max_task_invocations_per_dimension: 0u32,
            max_mesh_invocations_per_workgroup: 0u32,
            max_mesh_invocations_per_dimension: 0u32,
            max_task_payload_size: 0u32,
            max_mesh_output_vertices: 0u32,
            max_mesh_output_primitives: 0u32,
            max_mesh_output_layers: 0u32,
            max_mesh_multiview_view_count: 0u32,
            max_blas_primitive_count: 0u32,
            max_blas_geometry_count: 0u32,
            max_tlas_instance_count: 0u32,
            max_acceleration_structures_per_shader_stage: 0u32,
            max_buffers_and_acceleration_structures_per_shader_stage: 28u32,
            max_multiview_view_count: 0u32,
            max_ray_dispatch_count: 0u32,
            max_ray_recursion_depth: 0u32,
        }
    }

    /// These default limits are guaranteed to be compatible with GLES-3.1.
    ///
    /// Identical field-by-field to upstream `Limits::downlevel_defaults()`.
    #[must_use]
    pub fn downlevel_defaults() -> Self {
        let mut limits = Self::defaults();
        limits.max_texture_dimension_1d = 2048u32;
        limits.max_texture_dimension_2d = 2048u32;
        limits.max_texture_dimension_3d = 256u32;
        limits.max_storage_buffers_per_shader_stage = 4u32;
        limits.max_storage_buffers_in_vertex_stage = 4u32;
        limits.max_storage_buffers_in_fragment_stage = 4u32;
        limits.max_uniform_buffer_binding_size = 16u64 << 10;
        limits.max_inter_stage_shader_variables = 15u32;
        limits.max_color_attachments = 4u32;
        limits.max_compute_workgroup_storage_size = 16352u32;
        limits.max_buffers_and_acceleration_structures_per_shader_stage = 24u32;
        limits
    }

    /// These default limits are guaranteed to be compatible with GLES-3.0 and WebGL2.
    ///
    /// Identical field-by-field to upstream `Limits::downlevel_webgl2_defaults()`.
    #[must_use]
    pub fn downlevel_webgl2_defaults() -> Self {
        let mut limits = Self::downlevel_defaults();
        limits.max_uniform_buffers_per_shader_stage = 11u32;
        limits.max_storage_buffers_per_shader_stage = 0u32;
        limits.max_storage_buffers_in_vertex_stage = 0u32;
        limits.max_storage_buffers_in_fragment_stage = 0u32;
        limits.max_storage_textures_per_shader_stage = 0u32;
        limits.max_storage_textures_in_vertex_stage = 0u32;
        limits.max_storage_textures_in_fragment_stage = 0u32;
        limits.max_dynamic_storage_buffers_per_pipeline_layout = 0u32;
        limits.max_storage_buffer_binding_size = 0u64;
        limits.max_vertex_buffer_array_stride = 255u32;
        limits.max_compute_workgroup_storage_size = 0u32;
        limits.max_compute_invocations_per_workgroup = 0u32;
        limits.max_compute_workgroup_size_x = 0u32;
        limits.max_compute_workgroup_size_y = 0u32;
        limits.max_compute_workgroup_size_z = 0u32;
        limits.max_compute_workgroups_per_dimension = 0u32;
        limits.max_inter_stage_shader_variables = 15u32;
        limits.max_buffers_and_acceleration_structures_per_shader_stage = 19u32;
        limits
    }

    /// Sets each maximum limit to `i32::MAX`, and each minimum limit to 32.
    ///
    /// Identical to upstream `Limits::unlimited()` at pinned trunk `cf742e1d`;
    /// used by the noop backend.
    ///
    /// Version note: crates.io `wgpu-types` 31.0.1 still sets the two alignment
    /// minimums to `1`; the pinned trunk changed them to `32` (and added a test
    /// that they are at least 32). This port follows the pinned source.
    #[must_use]
    pub fn unlimited() -> Self {
        // `i32::MAX` (not `u32::MAX`) so the values fit in an allocation length.
        let alloc_max_u32: u32 = i32::MAX as u32;
        let alloc_max_u64: u64 = i32::MAX as u64;
        Self {
            max_texture_dimension_1d: alloc_max_u32,
            max_texture_dimension_2d: alloc_max_u32,
            max_texture_dimension_3d: alloc_max_u32,
            max_texture_array_layers: alloc_max_u32,
            max_bind_groups: alloc_max_u32,
            max_bind_groups_plus_vertex_buffers: alloc_max_u32,
            max_bindings_per_bind_group: alloc_max_u32,
            max_dynamic_uniform_buffers_per_pipeline_layout: alloc_max_u32,
            max_dynamic_storage_buffers_per_pipeline_layout: alloc_max_u32,
            max_sampled_textures_per_shader_stage: alloc_max_u32,
            max_samplers_per_shader_stage: alloc_max_u32,
            max_storage_buffers_per_shader_stage: alloc_max_u32,
            max_storage_buffers_in_vertex_stage: alloc_max_u32,
            max_storage_buffers_in_fragment_stage: alloc_max_u32,
            max_storage_textures_per_shader_stage: alloc_max_u32,
            max_storage_textures_in_vertex_stage: alloc_max_u32,
            max_storage_textures_in_fragment_stage: alloc_max_u32,
            max_uniform_buffers_per_shader_stage: alloc_max_u32,
            max_binding_array_elements_per_shader_stage: alloc_max_u32,
            max_binding_array_acceleration_structure_elements_per_shader_stage: alloc_max_u32,
            max_binding_array_sampler_elements_per_shader_stage: alloc_max_u32,
            max_uniform_buffer_binding_size: alloc_max_u64,
            max_storage_buffer_binding_size: alloc_max_u64,
            max_vertex_buffers: alloc_max_u32,
            max_buffer_size: alloc_max_u64,
            max_vertex_attributes: alloc_max_u32,
            max_vertex_buffer_array_stride: alloc_max_u32,
            max_inter_stage_shader_variables: alloc_max_u32,
            min_uniform_buffer_offset_alignment: 32u32,
            min_storage_buffer_offset_alignment: 32u32,
            max_color_attachments: alloc_max_u32,
            max_color_attachment_bytes_per_sample: alloc_max_u32,
            max_compute_workgroup_storage_size: alloc_max_u32,
            max_compute_invocations_per_workgroup: alloc_max_u32,
            max_compute_workgroup_size_x: alloc_max_u32,
            max_compute_workgroup_size_y: alloc_max_u32,
            max_compute_workgroup_size_z: alloc_max_u32,
            max_compute_workgroups_per_dimension: alloc_max_u32,
            max_immediate_size: alloc_max_u32,
            max_non_sampler_bindings: alloc_max_u32,
            max_task_workgroup_total_count: alloc_max_u32,
            max_task_workgroups_per_dimension: alloc_max_u32,
            max_mesh_workgroup_total_count: alloc_max_u32,
            max_mesh_workgroups_per_dimension: alloc_max_u32,
            max_task_invocations_per_workgroup: alloc_max_u32,
            max_task_invocations_per_dimension: alloc_max_u32,
            max_mesh_invocations_per_workgroup: alloc_max_u32,
            max_mesh_invocations_per_dimension: alloc_max_u32,
            max_task_payload_size: alloc_max_u32,
            max_mesh_output_vertices: alloc_max_u32,
            max_mesh_output_primitives: alloc_max_u32,
            max_mesh_output_layers: alloc_max_u32,
            max_mesh_multiview_view_count: alloc_max_u32,
            max_blas_primitive_count: alloc_max_u32,
            max_blas_geometry_count: alloc_max_u32,
            max_tlas_instance_count: alloc_max_u32,
            max_acceleration_structures_per_shader_stage: alloc_max_u32,
            max_buffers_and_acceleration_structures_per_shader_stage: alloc_max_u32,
            max_multiview_view_count: alloc_max_u32,
            max_ray_dispatch_count: alloc_max_u32,
            max_ray_recursion_depth: alloc_max_u32,
        }
    }

    /// Modify the current limits to use the resolution limits of the other.
    #[must_use]
    pub fn using_resolution(self, other: Self) -> Self {
        let mut limits = self;
        limits.max_texture_dimension_1d = other.max_texture_dimension_1d;
        limits.max_texture_dimension_2d = other.max_texture_dimension_2d;
        limits.max_texture_dimension_3d = other.max_texture_dimension_3d;
        limits
    }

    /// Modify the current limits to use the buffer alignment limits of the other.
    #[must_use]
    pub fn using_alignment(self, other: Self) -> Self {
        let mut limits = self;
        limits.min_uniform_buffer_offset_alignment = other.min_uniform_buffer_offset_alignment;
        limits.min_storage_buffer_offset_alignment = other.min_storage_buffer_offset_alignment;
        limits
    }

    /// The minimum guaranteed limits for acceleration structures when
    /// `Features::EXPERIMENTAL_RAY_QUERY` is enabled.
    #[must_use]
    pub fn using_minimum_supported_acceleration_structure_values(self) -> Self {
        let mut limits = self;
        limits.max_blas_geometry_count = (1u32 << 24) - 1;
        limits.max_tlas_instance_count = (1u32 << 24) - 1;
        limits.max_blas_primitive_count = 1u32 << 28;
        limits.max_acceleration_structures_per_shader_stage = 1u32;
        limits.max_buffers_and_acceleration_structures_per_shader_stage = 29u32;
        limits
    }

    /// Modify the current limits to use the acceleration structure limits of `other`.
    #[must_use]
    pub fn using_acceleration_structure_values(self, other: Self) -> Self {
        let mut limits = self;
        limits.max_blas_geometry_count = other.max_blas_geometry_count;
        limits.max_tlas_instance_count = other.max_tlas_instance_count;
        limits.max_blas_primitive_count = other.max_blas_primitive_count;
        limits.max_acceleration_structures_per_shader_stage = other.max_acceleration_structures_per_shader_stage;
        limits.max_buffers_and_acceleration_structures_per_shader_stage = other.max_buffers_and_acceleration_structures_per_shader_stage;
        limits
    }

    /// The minimum guaranteed limits for acceleration structures when
    /// `Features::EXPERIMENTAL_RAY_TRACING_PIPELINES` is enabled.
    #[must_use]
    pub fn using_minimum_supported_ray_tracing_pipeline_values(self) -> Self {
        let mut limits = self;
        limits.max_ray_dispatch_count = 1u32 << 30;
        limits.max_ray_recursion_depth = 1u32;
        limits
    }

    /// The recommended minimum limits for mesh shaders when
    /// `Features::EXPERIMENTAL_MESH_SHADER` is enabled.
    #[must_use]
    pub fn using_recommended_minimum_mesh_shader_values(self) -> Self {
        let mut limits = self;
        limits.max_task_workgroup_total_count = 4194304u32; // 2^22
        limits.max_task_workgroups_per_dimension = 65535u32;
        limits.max_mesh_workgroup_total_count = 1024u32;
        limits.max_mesh_workgroups_per_dimension = 1024u32;
        limits.max_task_invocations_per_workgroup = 128u32;
        limits.max_task_invocations_per_dimension = 64u32;
        limits.max_mesh_invocations_per_workgroup = 128u32;
        limits.max_mesh_invocations_per_dimension = 128u32;
        limits.max_task_payload_size = 16352u32; // 16384 - 32
        limits.max_mesh_output_vertices = 256u32;
        limits.max_mesh_output_primitives = 256u32;
        limits.max_mesh_output_layers = 8u32;
        limits.max_mesh_multiview_view_count = 0u32;
        limits
    }

    /// Compares every limit within `self` against `allowed`.
    ///
    /// Mirrors upstream `Limits::check_limits`: `true` iff `self` is within
    /// every limit of `allowed`. Maximum limits must be `<=` allowed and
    /// minimum limits (alignments) must be `>=` allowed.
    #[must_use]
    pub fn check_limits(&self, allowed: &Self) -> bool {
        if self.max_texture_dimension_1d > allowed.max_texture_dimension_1d {
            return false;
        }
        if self.max_texture_dimension_2d > allowed.max_texture_dimension_2d {
            return false;
        }
        if self.max_texture_dimension_3d > allowed.max_texture_dimension_3d {
            return false;
        }
        if self.max_texture_array_layers > allowed.max_texture_array_layers {
            return false;
        }
        if self.max_bind_groups > allowed.max_bind_groups {
            return false;
        }
        if self.max_bind_groups_plus_vertex_buffers > allowed.max_bind_groups_plus_vertex_buffers {
            return false;
        }
        if self.max_bindings_per_bind_group > allowed.max_bindings_per_bind_group {
            return false;
        }
        if self.max_dynamic_uniform_buffers_per_pipeline_layout > allowed.max_dynamic_uniform_buffers_per_pipeline_layout {
            return false;
        }
        if self.max_dynamic_storage_buffers_per_pipeline_layout > allowed.max_dynamic_storage_buffers_per_pipeline_layout {
            return false;
        }
        if self.max_sampled_textures_per_shader_stage > allowed.max_sampled_textures_per_shader_stage {
            return false;
        }
        if self.max_samplers_per_shader_stage > allowed.max_samplers_per_shader_stage {
            return false;
        }
        if self.max_storage_buffers_per_shader_stage > allowed.max_storage_buffers_per_shader_stage {
            return false;
        }
        if self.max_storage_buffers_in_vertex_stage > allowed.max_storage_buffers_in_vertex_stage {
            return false;
        }
        if self.max_storage_buffers_in_fragment_stage > allowed.max_storage_buffers_in_fragment_stage {
            return false;
        }
        if self.max_storage_textures_per_shader_stage > allowed.max_storage_textures_per_shader_stage {
            return false;
        }
        if self.max_storage_textures_in_vertex_stage > allowed.max_storage_textures_in_vertex_stage {
            return false;
        }
        if self.max_storage_textures_in_fragment_stage > allowed.max_storage_textures_in_fragment_stage {
            return false;
        }
        if self.max_uniform_buffers_per_shader_stage > allowed.max_uniform_buffers_per_shader_stage {
            return false;
        }
        if self.max_binding_array_elements_per_shader_stage > allowed.max_binding_array_elements_per_shader_stage {
            return false;
        }
        if self.max_binding_array_acceleration_structure_elements_per_shader_stage > allowed.max_binding_array_acceleration_structure_elements_per_shader_stage {
            return false;
        }
        if self.max_binding_array_sampler_elements_per_shader_stage > allowed.max_binding_array_sampler_elements_per_shader_stage {
            return false;
        }
        if self.max_uniform_buffer_binding_size > allowed.max_uniform_buffer_binding_size {
            return false;
        }
        if self.max_storage_buffer_binding_size > allowed.max_storage_buffer_binding_size {
            return false;
        }
        if self.max_vertex_buffers > allowed.max_vertex_buffers {
            return false;
        }
        if self.max_buffer_size > allowed.max_buffer_size {
            return false;
        }
        if self.max_vertex_attributes > allowed.max_vertex_attributes {
            return false;
        }
        if self.max_vertex_buffer_array_stride > allowed.max_vertex_buffer_array_stride {
            return false;
        }
        if self.max_inter_stage_shader_variables > allowed.max_inter_stage_shader_variables {
            return false;
        }
        if self.min_uniform_buffer_offset_alignment < allowed.min_uniform_buffer_offset_alignment {
            return false;
        }
        if self.min_storage_buffer_offset_alignment < allowed.min_storage_buffer_offset_alignment {
            return false;
        }
        if self.max_color_attachments > allowed.max_color_attachments {
            return false;
        }
        if self.max_color_attachment_bytes_per_sample > allowed.max_color_attachment_bytes_per_sample {
            return false;
        }
        if self.max_compute_workgroup_storage_size > allowed.max_compute_workgroup_storage_size {
            return false;
        }
        if self.max_compute_invocations_per_workgroup > allowed.max_compute_invocations_per_workgroup {
            return false;
        }
        if self.max_compute_workgroup_size_x > allowed.max_compute_workgroup_size_x {
            return false;
        }
        if self.max_compute_workgroup_size_y > allowed.max_compute_workgroup_size_y {
            return false;
        }
        if self.max_compute_workgroup_size_z > allowed.max_compute_workgroup_size_z {
            return false;
        }
        if self.max_compute_workgroups_per_dimension > allowed.max_compute_workgroups_per_dimension {
            return false;
        }
        if self.max_immediate_size > allowed.max_immediate_size {
            return false;
        }
        if self.max_non_sampler_bindings > allowed.max_non_sampler_bindings {
            return false;
        }
        if self.max_task_workgroup_total_count > allowed.max_task_workgroup_total_count {
            return false;
        }
        if self.max_task_workgroups_per_dimension > allowed.max_task_workgroups_per_dimension {
            return false;
        }
        if self.max_mesh_workgroup_total_count > allowed.max_mesh_workgroup_total_count {
            return false;
        }
        if self.max_mesh_workgroups_per_dimension > allowed.max_mesh_workgroups_per_dimension {
            return false;
        }
        if self.max_task_invocations_per_workgroup > allowed.max_task_invocations_per_workgroup {
            return false;
        }
        if self.max_task_invocations_per_dimension > allowed.max_task_invocations_per_dimension {
            return false;
        }
        if self.max_mesh_invocations_per_workgroup > allowed.max_mesh_invocations_per_workgroup {
            return false;
        }
        if self.max_mesh_invocations_per_dimension > allowed.max_mesh_invocations_per_dimension {
            return false;
        }
        if self.max_task_payload_size > allowed.max_task_payload_size {
            return false;
        }
        if self.max_mesh_output_vertices > allowed.max_mesh_output_vertices {
            return false;
        }
        if self.max_mesh_output_primitives > allowed.max_mesh_output_primitives {
            return false;
        }
        if self.max_mesh_output_layers > allowed.max_mesh_output_layers {
            return false;
        }
        if self.max_mesh_multiview_view_count > allowed.max_mesh_multiview_view_count {
            return false;
        }
        if self.max_blas_primitive_count > allowed.max_blas_primitive_count {
            return false;
        }
        if self.max_blas_geometry_count > allowed.max_blas_geometry_count {
            return false;
        }
        if self.max_tlas_instance_count > allowed.max_tlas_instance_count {
            return false;
        }
        if self.max_acceleration_structures_per_shader_stage > allowed.max_acceleration_structures_per_shader_stage {
            return false;
        }
        if self.max_buffers_and_acceleration_structures_per_shader_stage > allowed.max_buffers_and_acceleration_structures_per_shader_stage {
            return false;
        }
        if self.max_multiview_view_count > allowed.max_multiview_view_count {
            return false;
        }
        if self.max_ray_dispatch_count > allowed.max_ray_dispatch_count {
            return false;
        }
        if self.max_ray_recursion_depth > allowed.max_ray_recursion_depth {
            return false;
        }
        true
    }

    /// Compares every limit within `self` against `allowed`, calling
    /// `fail_fn(name, self_value, allowed_value)` for each violation.
    ///
    /// The callback order and field values match upstream
    /// `Limits::check_limits_with_fail_fn` exactly (the `with_limits!` order).
    /// With `fatal == true`, the first failure returns immediately.
    pub fn check_limits_with_fail_fn<F: FnMut(&'static str, u64, u64)>(
        &self,
        allowed: &Self,
        fatal: bool,
        mut fail_fn: F,
    ) {
        if self.max_texture_dimension_1d > allowed.max_texture_dimension_1d {
            fail_fn("max_texture_dimension_1d", self.max_texture_dimension_1d as u64, allowed.max_texture_dimension_1d as u64);
            if fatal {
                return;
            }
        }
        if self.max_texture_dimension_2d > allowed.max_texture_dimension_2d {
            fail_fn("max_texture_dimension_2d", self.max_texture_dimension_2d as u64, allowed.max_texture_dimension_2d as u64);
            if fatal {
                return;
            }
        }
        if self.max_texture_dimension_3d > allowed.max_texture_dimension_3d {
            fail_fn("max_texture_dimension_3d", self.max_texture_dimension_3d as u64, allowed.max_texture_dimension_3d as u64);
            if fatal {
                return;
            }
        }
        if self.max_texture_array_layers > allowed.max_texture_array_layers {
            fail_fn("max_texture_array_layers", self.max_texture_array_layers as u64, allowed.max_texture_array_layers as u64);
            if fatal {
                return;
            }
        }
        if self.max_bind_groups > allowed.max_bind_groups {
            fail_fn("max_bind_groups", self.max_bind_groups as u64, allowed.max_bind_groups as u64);
            if fatal {
                return;
            }
        }
        if self.max_bind_groups_plus_vertex_buffers > allowed.max_bind_groups_plus_vertex_buffers {
            fail_fn("max_bind_groups_plus_vertex_buffers", self.max_bind_groups_plus_vertex_buffers as u64, allowed.max_bind_groups_plus_vertex_buffers as u64);
            if fatal {
                return;
            }
        }
        if self.max_bindings_per_bind_group > allowed.max_bindings_per_bind_group {
            fail_fn("max_bindings_per_bind_group", self.max_bindings_per_bind_group as u64, allowed.max_bindings_per_bind_group as u64);
            if fatal {
                return;
            }
        }
        if self.max_dynamic_uniform_buffers_per_pipeline_layout > allowed.max_dynamic_uniform_buffers_per_pipeline_layout {
            fail_fn("max_dynamic_uniform_buffers_per_pipeline_layout", self.max_dynamic_uniform_buffers_per_pipeline_layout as u64, allowed.max_dynamic_uniform_buffers_per_pipeline_layout as u64);
            if fatal {
                return;
            }
        }
        if self.max_dynamic_storage_buffers_per_pipeline_layout > allowed.max_dynamic_storage_buffers_per_pipeline_layout {
            fail_fn("max_dynamic_storage_buffers_per_pipeline_layout", self.max_dynamic_storage_buffers_per_pipeline_layout as u64, allowed.max_dynamic_storage_buffers_per_pipeline_layout as u64);
            if fatal {
                return;
            }
        }
        if self.max_sampled_textures_per_shader_stage > allowed.max_sampled_textures_per_shader_stage {
            fail_fn("max_sampled_textures_per_shader_stage", self.max_sampled_textures_per_shader_stage as u64, allowed.max_sampled_textures_per_shader_stage as u64);
            if fatal {
                return;
            }
        }
        if self.max_samplers_per_shader_stage > allowed.max_samplers_per_shader_stage {
            fail_fn("max_samplers_per_shader_stage", self.max_samplers_per_shader_stage as u64, allowed.max_samplers_per_shader_stage as u64);
            if fatal {
                return;
            }
        }
        if self.max_storage_buffers_per_shader_stage > allowed.max_storage_buffers_per_shader_stage {
            fail_fn("max_storage_buffers_per_shader_stage", self.max_storage_buffers_per_shader_stage as u64, allowed.max_storage_buffers_per_shader_stage as u64);
            if fatal {
                return;
            }
        }
        if self.max_storage_buffers_in_vertex_stage > allowed.max_storage_buffers_in_vertex_stage {
            fail_fn("max_storage_buffers_in_vertex_stage", self.max_storage_buffers_in_vertex_stage as u64, allowed.max_storage_buffers_in_vertex_stage as u64);
            if fatal {
                return;
            }
        }
        if self.max_storage_buffers_in_fragment_stage > allowed.max_storage_buffers_in_fragment_stage {
            fail_fn("max_storage_buffers_in_fragment_stage", self.max_storage_buffers_in_fragment_stage as u64, allowed.max_storage_buffers_in_fragment_stage as u64);
            if fatal {
                return;
            }
        }
        if self.max_storage_textures_per_shader_stage > allowed.max_storage_textures_per_shader_stage {
            fail_fn("max_storage_textures_per_shader_stage", self.max_storage_textures_per_shader_stage as u64, allowed.max_storage_textures_per_shader_stage as u64);
            if fatal {
                return;
            }
        }
        if self.max_storage_textures_in_vertex_stage > allowed.max_storage_textures_in_vertex_stage {
            fail_fn("max_storage_textures_in_vertex_stage", self.max_storage_textures_in_vertex_stage as u64, allowed.max_storage_textures_in_vertex_stage as u64);
            if fatal {
                return;
            }
        }
        if self.max_storage_textures_in_fragment_stage > allowed.max_storage_textures_in_fragment_stage {
            fail_fn("max_storage_textures_in_fragment_stage", self.max_storage_textures_in_fragment_stage as u64, allowed.max_storage_textures_in_fragment_stage as u64);
            if fatal {
                return;
            }
        }
        if self.max_uniform_buffers_per_shader_stage > allowed.max_uniform_buffers_per_shader_stage {
            fail_fn("max_uniform_buffers_per_shader_stage", self.max_uniform_buffers_per_shader_stage as u64, allowed.max_uniform_buffers_per_shader_stage as u64);
            if fatal {
                return;
            }
        }
        if self.max_binding_array_elements_per_shader_stage > allowed.max_binding_array_elements_per_shader_stage {
            fail_fn("max_binding_array_elements_per_shader_stage", self.max_binding_array_elements_per_shader_stage as u64, allowed.max_binding_array_elements_per_shader_stage as u64);
            if fatal {
                return;
            }
        }
        if self.max_binding_array_acceleration_structure_elements_per_shader_stage > allowed.max_binding_array_acceleration_structure_elements_per_shader_stage {
            fail_fn("max_binding_array_acceleration_structure_elements_per_shader_stage", self.max_binding_array_acceleration_structure_elements_per_shader_stage as u64, allowed.max_binding_array_acceleration_structure_elements_per_shader_stage as u64);
            if fatal {
                return;
            }
        }
        if self.max_binding_array_sampler_elements_per_shader_stage > allowed.max_binding_array_sampler_elements_per_shader_stage {
            fail_fn("max_binding_array_sampler_elements_per_shader_stage", self.max_binding_array_sampler_elements_per_shader_stage as u64, allowed.max_binding_array_sampler_elements_per_shader_stage as u64);
            if fatal {
                return;
            }
        }
        if self.max_uniform_buffer_binding_size > allowed.max_uniform_buffer_binding_size {
            fail_fn("max_uniform_buffer_binding_size", self.max_uniform_buffer_binding_size as u64, allowed.max_uniform_buffer_binding_size as u64);
            if fatal {
                return;
            }
        }
        if self.max_storage_buffer_binding_size > allowed.max_storage_buffer_binding_size {
            fail_fn("max_storage_buffer_binding_size", self.max_storage_buffer_binding_size as u64, allowed.max_storage_buffer_binding_size as u64);
            if fatal {
                return;
            }
        }
        if self.max_vertex_buffers > allowed.max_vertex_buffers {
            fail_fn("max_vertex_buffers", self.max_vertex_buffers as u64, allowed.max_vertex_buffers as u64);
            if fatal {
                return;
            }
        }
        if self.max_buffer_size > allowed.max_buffer_size {
            fail_fn("max_buffer_size", self.max_buffer_size as u64, allowed.max_buffer_size as u64);
            if fatal {
                return;
            }
        }
        if self.max_vertex_attributes > allowed.max_vertex_attributes {
            fail_fn("max_vertex_attributes", self.max_vertex_attributes as u64, allowed.max_vertex_attributes as u64);
            if fatal {
                return;
            }
        }
        if self.max_vertex_buffer_array_stride > allowed.max_vertex_buffer_array_stride {
            fail_fn("max_vertex_buffer_array_stride", self.max_vertex_buffer_array_stride as u64, allowed.max_vertex_buffer_array_stride as u64);
            if fatal {
                return;
            }
        }
        if self.max_inter_stage_shader_variables > allowed.max_inter_stage_shader_variables {
            fail_fn("max_inter_stage_shader_variables", self.max_inter_stage_shader_variables as u64, allowed.max_inter_stage_shader_variables as u64);
            if fatal {
                return;
            }
        }
        if self.min_uniform_buffer_offset_alignment < allowed.min_uniform_buffer_offset_alignment {
            fail_fn("min_uniform_buffer_offset_alignment", self.min_uniform_buffer_offset_alignment as u64, allowed.min_uniform_buffer_offset_alignment as u64);
            if fatal {
                return;
            }
        }
        if self.min_storage_buffer_offset_alignment < allowed.min_storage_buffer_offset_alignment {
            fail_fn("min_storage_buffer_offset_alignment", self.min_storage_buffer_offset_alignment as u64, allowed.min_storage_buffer_offset_alignment as u64);
            if fatal {
                return;
            }
        }
        if self.max_color_attachments > allowed.max_color_attachments {
            fail_fn("max_color_attachments", self.max_color_attachments as u64, allowed.max_color_attachments as u64);
            if fatal {
                return;
            }
        }
        if self.max_color_attachment_bytes_per_sample > allowed.max_color_attachment_bytes_per_sample {
            fail_fn("max_color_attachment_bytes_per_sample", self.max_color_attachment_bytes_per_sample as u64, allowed.max_color_attachment_bytes_per_sample as u64);
            if fatal {
                return;
            }
        }
        if self.max_compute_workgroup_storage_size > allowed.max_compute_workgroup_storage_size {
            fail_fn("max_compute_workgroup_storage_size", self.max_compute_workgroup_storage_size as u64, allowed.max_compute_workgroup_storage_size as u64);
            if fatal {
                return;
            }
        }
        if self.max_compute_invocations_per_workgroup > allowed.max_compute_invocations_per_workgroup {
            fail_fn("max_compute_invocations_per_workgroup", self.max_compute_invocations_per_workgroup as u64, allowed.max_compute_invocations_per_workgroup as u64);
            if fatal {
                return;
            }
        }
        if self.max_compute_workgroup_size_x > allowed.max_compute_workgroup_size_x {
            fail_fn("max_compute_workgroup_size_x", self.max_compute_workgroup_size_x as u64, allowed.max_compute_workgroup_size_x as u64);
            if fatal {
                return;
            }
        }
        if self.max_compute_workgroup_size_y > allowed.max_compute_workgroup_size_y {
            fail_fn("max_compute_workgroup_size_y", self.max_compute_workgroup_size_y as u64, allowed.max_compute_workgroup_size_y as u64);
            if fatal {
                return;
            }
        }
        if self.max_compute_workgroup_size_z > allowed.max_compute_workgroup_size_z {
            fail_fn("max_compute_workgroup_size_z", self.max_compute_workgroup_size_z as u64, allowed.max_compute_workgroup_size_z as u64);
            if fatal {
                return;
            }
        }
        if self.max_compute_workgroups_per_dimension > allowed.max_compute_workgroups_per_dimension {
            fail_fn("max_compute_workgroups_per_dimension", self.max_compute_workgroups_per_dimension as u64, allowed.max_compute_workgroups_per_dimension as u64);
            if fatal {
                return;
            }
        }
        if self.max_immediate_size > allowed.max_immediate_size {
            fail_fn("max_immediate_size", self.max_immediate_size as u64, allowed.max_immediate_size as u64);
            if fatal {
                return;
            }
        }
        if self.max_non_sampler_bindings > allowed.max_non_sampler_bindings {
            fail_fn("max_non_sampler_bindings", self.max_non_sampler_bindings as u64, allowed.max_non_sampler_bindings as u64);
            if fatal {
                return;
            }
        }
        if self.max_task_workgroup_total_count > allowed.max_task_workgroup_total_count {
            fail_fn("max_task_workgroup_total_count", self.max_task_workgroup_total_count as u64, allowed.max_task_workgroup_total_count as u64);
            if fatal {
                return;
            }
        }
        if self.max_task_workgroups_per_dimension > allowed.max_task_workgroups_per_dimension {
            fail_fn("max_task_workgroups_per_dimension", self.max_task_workgroups_per_dimension as u64, allowed.max_task_workgroups_per_dimension as u64);
            if fatal {
                return;
            }
        }
        if self.max_mesh_workgroup_total_count > allowed.max_mesh_workgroup_total_count {
            fail_fn("max_mesh_workgroup_total_count", self.max_mesh_workgroup_total_count as u64, allowed.max_mesh_workgroup_total_count as u64);
            if fatal {
                return;
            }
        }
        if self.max_mesh_workgroups_per_dimension > allowed.max_mesh_workgroups_per_dimension {
            fail_fn("max_mesh_workgroups_per_dimension", self.max_mesh_workgroups_per_dimension as u64, allowed.max_mesh_workgroups_per_dimension as u64);
            if fatal {
                return;
            }
        }
        if self.max_task_invocations_per_workgroup > allowed.max_task_invocations_per_workgroup {
            fail_fn("max_task_invocations_per_workgroup", self.max_task_invocations_per_workgroup as u64, allowed.max_task_invocations_per_workgroup as u64);
            if fatal {
                return;
            }
        }
        if self.max_task_invocations_per_dimension > allowed.max_task_invocations_per_dimension {
            fail_fn("max_task_invocations_per_dimension", self.max_task_invocations_per_dimension as u64, allowed.max_task_invocations_per_dimension as u64);
            if fatal {
                return;
            }
        }
        if self.max_mesh_invocations_per_workgroup > allowed.max_mesh_invocations_per_workgroup {
            fail_fn("max_mesh_invocations_per_workgroup", self.max_mesh_invocations_per_workgroup as u64, allowed.max_mesh_invocations_per_workgroup as u64);
            if fatal {
                return;
            }
        }
        if self.max_mesh_invocations_per_dimension > allowed.max_mesh_invocations_per_dimension {
            fail_fn("max_mesh_invocations_per_dimension", self.max_mesh_invocations_per_dimension as u64, allowed.max_mesh_invocations_per_dimension as u64);
            if fatal {
                return;
            }
        }
        if self.max_task_payload_size > allowed.max_task_payload_size {
            fail_fn("max_task_payload_size", self.max_task_payload_size as u64, allowed.max_task_payload_size as u64);
            if fatal {
                return;
            }
        }
        if self.max_mesh_output_vertices > allowed.max_mesh_output_vertices {
            fail_fn("max_mesh_output_vertices", self.max_mesh_output_vertices as u64, allowed.max_mesh_output_vertices as u64);
            if fatal {
                return;
            }
        }
        if self.max_mesh_output_primitives > allowed.max_mesh_output_primitives {
            fail_fn("max_mesh_output_primitives", self.max_mesh_output_primitives as u64, allowed.max_mesh_output_primitives as u64);
            if fatal {
                return;
            }
        }
        if self.max_mesh_output_layers > allowed.max_mesh_output_layers {
            fail_fn("max_mesh_output_layers", self.max_mesh_output_layers as u64, allowed.max_mesh_output_layers as u64);
            if fatal {
                return;
            }
        }
        if self.max_mesh_multiview_view_count > allowed.max_mesh_multiview_view_count {
            fail_fn("max_mesh_multiview_view_count", self.max_mesh_multiview_view_count as u64, allowed.max_mesh_multiview_view_count as u64);
            if fatal {
                return;
            }
        }
        if self.max_blas_primitive_count > allowed.max_blas_primitive_count {
            fail_fn("max_blas_primitive_count", self.max_blas_primitive_count as u64, allowed.max_blas_primitive_count as u64);
            if fatal {
                return;
            }
        }
        if self.max_blas_geometry_count > allowed.max_blas_geometry_count {
            fail_fn("max_blas_geometry_count", self.max_blas_geometry_count as u64, allowed.max_blas_geometry_count as u64);
            if fatal {
                return;
            }
        }
        if self.max_tlas_instance_count > allowed.max_tlas_instance_count {
            fail_fn("max_tlas_instance_count", self.max_tlas_instance_count as u64, allowed.max_tlas_instance_count as u64);
            if fatal {
                return;
            }
        }
        if self.max_acceleration_structures_per_shader_stage > allowed.max_acceleration_structures_per_shader_stage {
            fail_fn("max_acceleration_structures_per_shader_stage", self.max_acceleration_structures_per_shader_stage as u64, allowed.max_acceleration_structures_per_shader_stage as u64);
            if fatal {
                return;
            }
        }
        if self.max_buffers_and_acceleration_structures_per_shader_stage > allowed.max_buffers_and_acceleration_structures_per_shader_stage {
            fail_fn("max_buffers_and_acceleration_structures_per_shader_stage", self.max_buffers_and_acceleration_structures_per_shader_stage as u64, allowed.max_buffers_and_acceleration_structures_per_shader_stage as u64);
            if fatal {
                return;
            }
        }
        if self.max_multiview_view_count > allowed.max_multiview_view_count {
            fail_fn("max_multiview_view_count", self.max_multiview_view_count as u64, allowed.max_multiview_view_count as u64);
            if fatal {
                return;
            }
        }
        if self.max_ray_dispatch_count > allowed.max_ray_dispatch_count {
            fail_fn("max_ray_dispatch_count", self.max_ray_dispatch_count as u64, allowed.max_ray_dispatch_count as u64);
            if fatal {
                return;
            }
        }
        if self.max_ray_recursion_depth > allowed.max_ray_recursion_depth {
            fail_fn("max_ray_recursion_depth", self.max_ray_recursion_depth as u64, allowed.max_ray_recursion_depth as u64);
            if fatal {
                return;
            }
        }
    }

    /// For each limit in `other` that is better than the value in `self`,
    /// replace the value in `self` with the value from `other`.
    ///
    /// A maximum limit is better when larger; a minimum limit (alignment) is
    /// better when smaller. Matches upstream `or_better_values_from`.
    #[must_use]
    pub fn or_better_values_from(mut self, other: &Self) -> Self {
        if other.max_texture_dimension_1d > self.max_texture_dimension_1d {
            self.max_texture_dimension_1d = other.max_texture_dimension_1d;
        }
        if other.max_texture_dimension_2d > self.max_texture_dimension_2d {
            self.max_texture_dimension_2d = other.max_texture_dimension_2d;
        }
        if other.max_texture_dimension_3d > self.max_texture_dimension_3d {
            self.max_texture_dimension_3d = other.max_texture_dimension_3d;
        }
        if other.max_texture_array_layers > self.max_texture_array_layers {
            self.max_texture_array_layers = other.max_texture_array_layers;
        }
        if other.max_bind_groups > self.max_bind_groups {
            self.max_bind_groups = other.max_bind_groups;
        }
        if other.max_bind_groups_plus_vertex_buffers > self.max_bind_groups_plus_vertex_buffers {
            self.max_bind_groups_plus_vertex_buffers = other.max_bind_groups_plus_vertex_buffers;
        }
        if other.max_bindings_per_bind_group > self.max_bindings_per_bind_group {
            self.max_bindings_per_bind_group = other.max_bindings_per_bind_group;
        }
        if other.max_dynamic_uniform_buffers_per_pipeline_layout > self.max_dynamic_uniform_buffers_per_pipeline_layout {
            self.max_dynamic_uniform_buffers_per_pipeline_layout = other.max_dynamic_uniform_buffers_per_pipeline_layout;
        }
        if other.max_dynamic_storage_buffers_per_pipeline_layout > self.max_dynamic_storage_buffers_per_pipeline_layout {
            self.max_dynamic_storage_buffers_per_pipeline_layout = other.max_dynamic_storage_buffers_per_pipeline_layout;
        }
        if other.max_sampled_textures_per_shader_stage > self.max_sampled_textures_per_shader_stage {
            self.max_sampled_textures_per_shader_stage = other.max_sampled_textures_per_shader_stage;
        }
        if other.max_samplers_per_shader_stage > self.max_samplers_per_shader_stage {
            self.max_samplers_per_shader_stage = other.max_samplers_per_shader_stage;
        }
        if other.max_storage_buffers_per_shader_stage > self.max_storage_buffers_per_shader_stage {
            self.max_storage_buffers_per_shader_stage = other.max_storage_buffers_per_shader_stage;
        }
        if other.max_storage_buffers_in_vertex_stage > self.max_storage_buffers_in_vertex_stage {
            self.max_storage_buffers_in_vertex_stage = other.max_storage_buffers_in_vertex_stage;
        }
        if other.max_storage_buffers_in_fragment_stage > self.max_storage_buffers_in_fragment_stage {
            self.max_storage_buffers_in_fragment_stage = other.max_storage_buffers_in_fragment_stage;
        }
        if other.max_storage_textures_per_shader_stage > self.max_storage_textures_per_shader_stage {
            self.max_storage_textures_per_shader_stage = other.max_storage_textures_per_shader_stage;
        }
        if other.max_storage_textures_in_vertex_stage > self.max_storage_textures_in_vertex_stage {
            self.max_storage_textures_in_vertex_stage = other.max_storage_textures_in_vertex_stage;
        }
        if other.max_storage_textures_in_fragment_stage > self.max_storage_textures_in_fragment_stage {
            self.max_storage_textures_in_fragment_stage = other.max_storage_textures_in_fragment_stage;
        }
        if other.max_uniform_buffers_per_shader_stage > self.max_uniform_buffers_per_shader_stage {
            self.max_uniform_buffers_per_shader_stage = other.max_uniform_buffers_per_shader_stage;
        }
        if other.max_binding_array_elements_per_shader_stage > self.max_binding_array_elements_per_shader_stage {
            self.max_binding_array_elements_per_shader_stage = other.max_binding_array_elements_per_shader_stage;
        }
        if other.max_binding_array_acceleration_structure_elements_per_shader_stage > self.max_binding_array_acceleration_structure_elements_per_shader_stage {
            self.max_binding_array_acceleration_structure_elements_per_shader_stage = other.max_binding_array_acceleration_structure_elements_per_shader_stage;
        }
        if other.max_binding_array_sampler_elements_per_shader_stage > self.max_binding_array_sampler_elements_per_shader_stage {
            self.max_binding_array_sampler_elements_per_shader_stage = other.max_binding_array_sampler_elements_per_shader_stage;
        }
        if other.max_uniform_buffer_binding_size > self.max_uniform_buffer_binding_size {
            self.max_uniform_buffer_binding_size = other.max_uniform_buffer_binding_size;
        }
        if other.max_storage_buffer_binding_size > self.max_storage_buffer_binding_size {
            self.max_storage_buffer_binding_size = other.max_storage_buffer_binding_size;
        }
        if other.max_vertex_buffers > self.max_vertex_buffers {
            self.max_vertex_buffers = other.max_vertex_buffers;
        }
        if other.max_buffer_size > self.max_buffer_size {
            self.max_buffer_size = other.max_buffer_size;
        }
        if other.max_vertex_attributes > self.max_vertex_attributes {
            self.max_vertex_attributes = other.max_vertex_attributes;
        }
        if other.max_vertex_buffer_array_stride > self.max_vertex_buffer_array_stride {
            self.max_vertex_buffer_array_stride = other.max_vertex_buffer_array_stride;
        }
        if other.max_inter_stage_shader_variables > self.max_inter_stage_shader_variables {
            self.max_inter_stage_shader_variables = other.max_inter_stage_shader_variables;
        }
        if other.min_uniform_buffer_offset_alignment < self.min_uniform_buffer_offset_alignment {
            self.min_uniform_buffer_offset_alignment = other.min_uniform_buffer_offset_alignment;
        }
        if other.min_storage_buffer_offset_alignment < self.min_storage_buffer_offset_alignment {
            self.min_storage_buffer_offset_alignment = other.min_storage_buffer_offset_alignment;
        }
        if other.max_color_attachments > self.max_color_attachments {
            self.max_color_attachments = other.max_color_attachments;
        }
        if other.max_color_attachment_bytes_per_sample > self.max_color_attachment_bytes_per_sample {
            self.max_color_attachment_bytes_per_sample = other.max_color_attachment_bytes_per_sample;
        }
        if other.max_compute_workgroup_storage_size > self.max_compute_workgroup_storage_size {
            self.max_compute_workgroup_storage_size = other.max_compute_workgroup_storage_size;
        }
        if other.max_compute_invocations_per_workgroup > self.max_compute_invocations_per_workgroup {
            self.max_compute_invocations_per_workgroup = other.max_compute_invocations_per_workgroup;
        }
        if other.max_compute_workgroup_size_x > self.max_compute_workgroup_size_x {
            self.max_compute_workgroup_size_x = other.max_compute_workgroup_size_x;
        }
        if other.max_compute_workgroup_size_y > self.max_compute_workgroup_size_y {
            self.max_compute_workgroup_size_y = other.max_compute_workgroup_size_y;
        }
        if other.max_compute_workgroup_size_z > self.max_compute_workgroup_size_z {
            self.max_compute_workgroup_size_z = other.max_compute_workgroup_size_z;
        }
        if other.max_compute_workgroups_per_dimension > self.max_compute_workgroups_per_dimension {
            self.max_compute_workgroups_per_dimension = other.max_compute_workgroups_per_dimension;
        }
        if other.max_immediate_size > self.max_immediate_size {
            self.max_immediate_size = other.max_immediate_size;
        }
        if other.max_non_sampler_bindings > self.max_non_sampler_bindings {
            self.max_non_sampler_bindings = other.max_non_sampler_bindings;
        }
        if other.max_task_workgroup_total_count > self.max_task_workgroup_total_count {
            self.max_task_workgroup_total_count = other.max_task_workgroup_total_count;
        }
        if other.max_task_workgroups_per_dimension > self.max_task_workgroups_per_dimension {
            self.max_task_workgroups_per_dimension = other.max_task_workgroups_per_dimension;
        }
        if other.max_mesh_workgroup_total_count > self.max_mesh_workgroup_total_count {
            self.max_mesh_workgroup_total_count = other.max_mesh_workgroup_total_count;
        }
        if other.max_mesh_workgroups_per_dimension > self.max_mesh_workgroups_per_dimension {
            self.max_mesh_workgroups_per_dimension = other.max_mesh_workgroups_per_dimension;
        }
        if other.max_task_invocations_per_workgroup > self.max_task_invocations_per_workgroup {
            self.max_task_invocations_per_workgroup = other.max_task_invocations_per_workgroup;
        }
        if other.max_task_invocations_per_dimension > self.max_task_invocations_per_dimension {
            self.max_task_invocations_per_dimension = other.max_task_invocations_per_dimension;
        }
        if other.max_mesh_invocations_per_workgroup > self.max_mesh_invocations_per_workgroup {
            self.max_mesh_invocations_per_workgroup = other.max_mesh_invocations_per_workgroup;
        }
        if other.max_mesh_invocations_per_dimension > self.max_mesh_invocations_per_dimension {
            self.max_mesh_invocations_per_dimension = other.max_mesh_invocations_per_dimension;
        }
        if other.max_task_payload_size > self.max_task_payload_size {
            self.max_task_payload_size = other.max_task_payload_size;
        }
        if other.max_mesh_output_vertices > self.max_mesh_output_vertices {
            self.max_mesh_output_vertices = other.max_mesh_output_vertices;
        }
        if other.max_mesh_output_primitives > self.max_mesh_output_primitives {
            self.max_mesh_output_primitives = other.max_mesh_output_primitives;
        }
        if other.max_mesh_output_layers > self.max_mesh_output_layers {
            self.max_mesh_output_layers = other.max_mesh_output_layers;
        }
        if other.max_mesh_multiview_view_count > self.max_mesh_multiview_view_count {
            self.max_mesh_multiview_view_count = other.max_mesh_multiview_view_count;
        }
        if other.max_blas_primitive_count > self.max_blas_primitive_count {
            self.max_blas_primitive_count = other.max_blas_primitive_count;
        }
        if other.max_blas_geometry_count > self.max_blas_geometry_count {
            self.max_blas_geometry_count = other.max_blas_geometry_count;
        }
        if other.max_tlas_instance_count > self.max_tlas_instance_count {
            self.max_tlas_instance_count = other.max_tlas_instance_count;
        }
        if other.max_acceleration_structures_per_shader_stage > self.max_acceleration_structures_per_shader_stage {
            self.max_acceleration_structures_per_shader_stage = other.max_acceleration_structures_per_shader_stage;
        }
        if other.max_buffers_and_acceleration_structures_per_shader_stage > self.max_buffers_and_acceleration_structures_per_shader_stage {
            self.max_buffers_and_acceleration_structures_per_shader_stage = other.max_buffers_and_acceleration_structures_per_shader_stage;
        }
        if other.max_multiview_view_count > self.max_multiview_view_count {
            self.max_multiview_view_count = other.max_multiview_view_count;
        }
        if other.max_ray_dispatch_count > self.max_ray_dispatch_count {
            self.max_ray_dispatch_count = other.max_ray_dispatch_count;
        }
        if other.max_ray_recursion_depth > self.max_ray_recursion_depth {
            self.max_ray_recursion_depth = other.max_ray_recursion_depth;
        }
        self
    }

    /// For each limit in `other` that is worse than the value in `self`,
    /// replace the value in `self` with the value from `other`.
    ///
    /// A maximum limit is worse when smaller; a minimum limit (alignment) is
    /// worse when larger. Matches upstream `or_worse_values_from`.
    #[must_use]
    pub fn or_worse_values_from(mut self, other: &Self) -> Self {
        if other.max_texture_dimension_1d < self.max_texture_dimension_1d {
            self.max_texture_dimension_1d = other.max_texture_dimension_1d;
        }
        if other.max_texture_dimension_2d < self.max_texture_dimension_2d {
            self.max_texture_dimension_2d = other.max_texture_dimension_2d;
        }
        if other.max_texture_dimension_3d < self.max_texture_dimension_3d {
            self.max_texture_dimension_3d = other.max_texture_dimension_3d;
        }
        if other.max_texture_array_layers < self.max_texture_array_layers {
            self.max_texture_array_layers = other.max_texture_array_layers;
        }
        if other.max_bind_groups < self.max_bind_groups {
            self.max_bind_groups = other.max_bind_groups;
        }
        if other.max_bind_groups_plus_vertex_buffers < self.max_bind_groups_plus_vertex_buffers {
            self.max_bind_groups_plus_vertex_buffers = other.max_bind_groups_plus_vertex_buffers;
        }
        if other.max_bindings_per_bind_group < self.max_bindings_per_bind_group {
            self.max_bindings_per_bind_group = other.max_bindings_per_bind_group;
        }
        if other.max_dynamic_uniform_buffers_per_pipeline_layout < self.max_dynamic_uniform_buffers_per_pipeline_layout {
            self.max_dynamic_uniform_buffers_per_pipeline_layout = other.max_dynamic_uniform_buffers_per_pipeline_layout;
        }
        if other.max_dynamic_storage_buffers_per_pipeline_layout < self.max_dynamic_storage_buffers_per_pipeline_layout {
            self.max_dynamic_storage_buffers_per_pipeline_layout = other.max_dynamic_storage_buffers_per_pipeline_layout;
        }
        if other.max_sampled_textures_per_shader_stage < self.max_sampled_textures_per_shader_stage {
            self.max_sampled_textures_per_shader_stage = other.max_sampled_textures_per_shader_stage;
        }
        if other.max_samplers_per_shader_stage < self.max_samplers_per_shader_stage {
            self.max_samplers_per_shader_stage = other.max_samplers_per_shader_stage;
        }
        if other.max_storage_buffers_per_shader_stage < self.max_storage_buffers_per_shader_stage {
            self.max_storage_buffers_per_shader_stage = other.max_storage_buffers_per_shader_stage;
        }
        if other.max_storage_buffers_in_vertex_stage < self.max_storage_buffers_in_vertex_stage {
            self.max_storage_buffers_in_vertex_stage = other.max_storage_buffers_in_vertex_stage;
        }
        if other.max_storage_buffers_in_fragment_stage < self.max_storage_buffers_in_fragment_stage {
            self.max_storage_buffers_in_fragment_stage = other.max_storage_buffers_in_fragment_stage;
        }
        if other.max_storage_textures_per_shader_stage < self.max_storage_textures_per_shader_stage {
            self.max_storage_textures_per_shader_stage = other.max_storage_textures_per_shader_stage;
        }
        if other.max_storage_textures_in_vertex_stage < self.max_storage_textures_in_vertex_stage {
            self.max_storage_textures_in_vertex_stage = other.max_storage_textures_in_vertex_stage;
        }
        if other.max_storage_textures_in_fragment_stage < self.max_storage_textures_in_fragment_stage {
            self.max_storage_textures_in_fragment_stage = other.max_storage_textures_in_fragment_stage;
        }
        if other.max_uniform_buffers_per_shader_stage < self.max_uniform_buffers_per_shader_stage {
            self.max_uniform_buffers_per_shader_stage = other.max_uniform_buffers_per_shader_stage;
        }
        if other.max_binding_array_elements_per_shader_stage < self.max_binding_array_elements_per_shader_stage {
            self.max_binding_array_elements_per_shader_stage = other.max_binding_array_elements_per_shader_stage;
        }
        if other.max_binding_array_acceleration_structure_elements_per_shader_stage < self.max_binding_array_acceleration_structure_elements_per_shader_stage {
            self.max_binding_array_acceleration_structure_elements_per_shader_stage = other.max_binding_array_acceleration_structure_elements_per_shader_stage;
        }
        if other.max_binding_array_sampler_elements_per_shader_stage < self.max_binding_array_sampler_elements_per_shader_stage {
            self.max_binding_array_sampler_elements_per_shader_stage = other.max_binding_array_sampler_elements_per_shader_stage;
        }
        if other.max_uniform_buffer_binding_size < self.max_uniform_buffer_binding_size {
            self.max_uniform_buffer_binding_size = other.max_uniform_buffer_binding_size;
        }
        if other.max_storage_buffer_binding_size < self.max_storage_buffer_binding_size {
            self.max_storage_buffer_binding_size = other.max_storage_buffer_binding_size;
        }
        if other.max_vertex_buffers < self.max_vertex_buffers {
            self.max_vertex_buffers = other.max_vertex_buffers;
        }
        if other.max_buffer_size < self.max_buffer_size {
            self.max_buffer_size = other.max_buffer_size;
        }
        if other.max_vertex_attributes < self.max_vertex_attributes {
            self.max_vertex_attributes = other.max_vertex_attributes;
        }
        if other.max_vertex_buffer_array_stride < self.max_vertex_buffer_array_stride {
            self.max_vertex_buffer_array_stride = other.max_vertex_buffer_array_stride;
        }
        if other.max_inter_stage_shader_variables < self.max_inter_stage_shader_variables {
            self.max_inter_stage_shader_variables = other.max_inter_stage_shader_variables;
        }
        if other.min_uniform_buffer_offset_alignment > self.min_uniform_buffer_offset_alignment {
            self.min_uniform_buffer_offset_alignment = other.min_uniform_buffer_offset_alignment;
        }
        if other.min_storage_buffer_offset_alignment > self.min_storage_buffer_offset_alignment {
            self.min_storage_buffer_offset_alignment = other.min_storage_buffer_offset_alignment;
        }
        if other.max_color_attachments < self.max_color_attachments {
            self.max_color_attachments = other.max_color_attachments;
        }
        if other.max_color_attachment_bytes_per_sample < self.max_color_attachment_bytes_per_sample {
            self.max_color_attachment_bytes_per_sample = other.max_color_attachment_bytes_per_sample;
        }
        if other.max_compute_workgroup_storage_size < self.max_compute_workgroup_storage_size {
            self.max_compute_workgroup_storage_size = other.max_compute_workgroup_storage_size;
        }
        if other.max_compute_invocations_per_workgroup < self.max_compute_invocations_per_workgroup {
            self.max_compute_invocations_per_workgroup = other.max_compute_invocations_per_workgroup;
        }
        if other.max_compute_workgroup_size_x < self.max_compute_workgroup_size_x {
            self.max_compute_workgroup_size_x = other.max_compute_workgroup_size_x;
        }
        if other.max_compute_workgroup_size_y < self.max_compute_workgroup_size_y {
            self.max_compute_workgroup_size_y = other.max_compute_workgroup_size_y;
        }
        if other.max_compute_workgroup_size_z < self.max_compute_workgroup_size_z {
            self.max_compute_workgroup_size_z = other.max_compute_workgroup_size_z;
        }
        if other.max_compute_workgroups_per_dimension < self.max_compute_workgroups_per_dimension {
            self.max_compute_workgroups_per_dimension = other.max_compute_workgroups_per_dimension;
        }
        if other.max_immediate_size < self.max_immediate_size {
            self.max_immediate_size = other.max_immediate_size;
        }
        if other.max_non_sampler_bindings < self.max_non_sampler_bindings {
            self.max_non_sampler_bindings = other.max_non_sampler_bindings;
        }
        if other.max_task_workgroup_total_count < self.max_task_workgroup_total_count {
            self.max_task_workgroup_total_count = other.max_task_workgroup_total_count;
        }
        if other.max_task_workgroups_per_dimension < self.max_task_workgroups_per_dimension {
            self.max_task_workgroups_per_dimension = other.max_task_workgroups_per_dimension;
        }
        if other.max_mesh_workgroup_total_count < self.max_mesh_workgroup_total_count {
            self.max_mesh_workgroup_total_count = other.max_mesh_workgroup_total_count;
        }
        if other.max_mesh_workgroups_per_dimension < self.max_mesh_workgroups_per_dimension {
            self.max_mesh_workgroups_per_dimension = other.max_mesh_workgroups_per_dimension;
        }
        if other.max_task_invocations_per_workgroup < self.max_task_invocations_per_workgroup {
            self.max_task_invocations_per_workgroup = other.max_task_invocations_per_workgroup;
        }
        if other.max_task_invocations_per_dimension < self.max_task_invocations_per_dimension {
            self.max_task_invocations_per_dimension = other.max_task_invocations_per_dimension;
        }
        if other.max_mesh_invocations_per_workgroup < self.max_mesh_invocations_per_workgroup {
            self.max_mesh_invocations_per_workgroup = other.max_mesh_invocations_per_workgroup;
        }
        if other.max_mesh_invocations_per_dimension < self.max_mesh_invocations_per_dimension {
            self.max_mesh_invocations_per_dimension = other.max_mesh_invocations_per_dimension;
        }
        if other.max_task_payload_size < self.max_task_payload_size {
            self.max_task_payload_size = other.max_task_payload_size;
        }
        if other.max_mesh_output_vertices < self.max_mesh_output_vertices {
            self.max_mesh_output_vertices = other.max_mesh_output_vertices;
        }
        if other.max_mesh_output_primitives < self.max_mesh_output_primitives {
            self.max_mesh_output_primitives = other.max_mesh_output_primitives;
        }
        if other.max_mesh_output_layers < self.max_mesh_output_layers {
            self.max_mesh_output_layers = other.max_mesh_output_layers;
        }
        if other.max_mesh_multiview_view_count < self.max_mesh_multiview_view_count {
            self.max_mesh_multiview_view_count = other.max_mesh_multiview_view_count;
        }
        if other.max_blas_primitive_count < self.max_blas_primitive_count {
            self.max_blas_primitive_count = other.max_blas_primitive_count;
        }
        if other.max_blas_geometry_count < self.max_blas_geometry_count {
            self.max_blas_geometry_count = other.max_blas_geometry_count;
        }
        if other.max_tlas_instance_count < self.max_tlas_instance_count {
            self.max_tlas_instance_count = other.max_tlas_instance_count;
        }
        if other.max_acceleration_structures_per_shader_stage < self.max_acceleration_structures_per_shader_stage {
            self.max_acceleration_structures_per_shader_stage = other.max_acceleration_structures_per_shader_stage;
        }
        if other.max_buffers_and_acceleration_structures_per_shader_stage < self.max_buffers_and_acceleration_structures_per_shader_stage {
            self.max_buffers_and_acceleration_structures_per_shader_stage = other.max_buffers_and_acceleration_structures_per_shader_stage;
        }
        if other.max_multiview_view_count < self.max_multiview_view_count {
            self.max_multiview_view_count = other.max_multiview_view_count;
        }
        if other.max_ray_dispatch_count < self.max_ray_dispatch_count {
            self.max_ray_dispatch_count = other.max_ray_dispatch_count;
        }
        if other.max_ray_recursion_depth < self.max_ray_recursion_depth {
            self.max_ray_recursion_depth = other.max_ray_recursion_depth;
        }
        self
    }

    /// Sets all native-only limits to zero, except for `max_non_sampler_bindings`.
    ///
    /// Matches upstream `Limits::zero_native_only` (24 native-only fields,
    /// including `max_buffers_and_acceleration_structures_per_shader_stage`).
    pub fn zero_native_only(&mut self) {
        self.max_binding_array_elements_per_shader_stage = 0;
        self.max_binding_array_acceleration_structure_elements_per_shader_stage = 0;
        self.max_binding_array_sampler_elements_per_shader_stage = 0;
        self.max_task_workgroup_total_count = 0;
        self.max_task_workgroups_per_dimension = 0;
        self.max_mesh_workgroup_total_count = 0;
        self.max_mesh_workgroups_per_dimension = 0;
        self.max_task_invocations_per_workgroup = 0;
        self.max_task_invocations_per_dimension = 0;
        self.max_mesh_invocations_per_workgroup = 0;
        self.max_mesh_invocations_per_dimension = 0;
        self.max_task_payload_size = 0;
        self.max_mesh_output_vertices = 0;
        self.max_mesh_output_primitives = 0;
        self.max_mesh_output_layers = 0;
        self.max_mesh_multiview_view_count = 0;
        self.max_blas_primitive_count = 0;
        self.max_blas_geometry_count = 0;
        self.max_tlas_instance_count = 0;
        self.max_acceleration_structures_per_shader_stage = 0;
        self.max_buffers_and_acceleration_structures_per_shader_stage = 0;
        self.max_multiview_view_count = 0;
        self.max_ray_dispatch_count = 0;
        self.max_ray_recursion_depth = 0;
    }
}

impl Default for Limits {
    fn default() -> Self {
        Self::defaults()
    }
}
