//! Differential tests for `src/limits.rs` against `wgpu-types` 31.0.1.
//!
//! The port intentionally carries all 61 field names and default values so that
//! a later adapter-limits layer can be ported without reshaping this type.

use wgpu_rattle::limits::Limits;

#[test]
fn defaults_match_wgpu_types_field_by_field() {
    let ours = Limits::defaults();
    let theirs = wgpu_types::Limits::defaults();

    assert_eq!(ours.max_texture_dimension_1d, theirs.max_texture_dimension_1d, "default mismatch for max_texture_dimension_1d");
    assert_eq!(ours.max_texture_dimension_2d, theirs.max_texture_dimension_2d, "default mismatch for max_texture_dimension_2d");
    assert_eq!(ours.max_texture_dimension_3d, theirs.max_texture_dimension_3d, "default mismatch for max_texture_dimension_3d");
    assert_eq!(ours.max_texture_array_layers, theirs.max_texture_array_layers, "default mismatch for max_texture_array_layers");
    assert_eq!(ours.max_bind_groups, theirs.max_bind_groups, "default mismatch for max_bind_groups");
    assert_eq!(ours.max_bind_groups_plus_vertex_buffers, theirs.max_bind_groups_plus_vertex_buffers, "default mismatch for max_bind_groups_plus_vertex_buffers");
    assert_eq!(ours.max_bindings_per_bind_group, theirs.max_bindings_per_bind_group, "default mismatch for max_bindings_per_bind_group");
    assert_eq!(ours.max_dynamic_uniform_buffers_per_pipeline_layout, theirs.max_dynamic_uniform_buffers_per_pipeline_layout, "default mismatch for max_dynamic_uniform_buffers_per_pipeline_layout");
    assert_eq!(ours.max_dynamic_storage_buffers_per_pipeline_layout, theirs.max_dynamic_storage_buffers_per_pipeline_layout, "default mismatch for max_dynamic_storage_buffers_per_pipeline_layout");
    assert_eq!(ours.max_sampled_textures_per_shader_stage, theirs.max_sampled_textures_per_shader_stage, "default mismatch for max_sampled_textures_per_shader_stage");
    assert_eq!(ours.max_samplers_per_shader_stage, theirs.max_samplers_per_shader_stage, "default mismatch for max_samplers_per_shader_stage");
    assert_eq!(ours.max_storage_buffers_per_shader_stage, theirs.max_storage_buffers_per_shader_stage, "default mismatch for max_storage_buffers_per_shader_stage");
    assert_eq!(ours.max_storage_buffers_in_vertex_stage, theirs.max_storage_buffers_in_vertex_stage, "default mismatch for max_storage_buffers_in_vertex_stage");
    assert_eq!(ours.max_storage_buffers_in_fragment_stage, theirs.max_storage_buffers_in_fragment_stage, "default mismatch for max_storage_buffers_in_fragment_stage");
    assert_eq!(ours.max_storage_textures_per_shader_stage, theirs.max_storage_textures_per_shader_stage, "default mismatch for max_storage_textures_per_shader_stage");
    assert_eq!(ours.max_storage_textures_in_vertex_stage, theirs.max_storage_textures_in_vertex_stage, "default mismatch for max_storage_textures_in_vertex_stage");
    assert_eq!(ours.max_storage_textures_in_fragment_stage, theirs.max_storage_textures_in_fragment_stage, "default mismatch for max_storage_textures_in_fragment_stage");
    assert_eq!(ours.max_uniform_buffers_per_shader_stage, theirs.max_uniform_buffers_per_shader_stage, "default mismatch for max_uniform_buffers_per_shader_stage");
    assert_eq!(ours.max_binding_array_elements_per_shader_stage, theirs.max_binding_array_elements_per_shader_stage, "default mismatch for max_binding_array_elements_per_shader_stage");
    assert_eq!(ours.max_binding_array_acceleration_structure_elements_per_shader_stage, theirs.max_binding_array_acceleration_structure_elements_per_shader_stage, "default mismatch for max_binding_array_acceleration_structure_elements_per_shader_stage");
    assert_eq!(ours.max_binding_array_sampler_elements_per_shader_stage, theirs.max_binding_array_sampler_elements_per_shader_stage, "default mismatch for max_binding_array_sampler_elements_per_shader_stage");
    assert_eq!(ours.max_uniform_buffer_binding_size, theirs.max_uniform_buffer_binding_size, "default mismatch for max_uniform_buffer_binding_size");
    assert_eq!(ours.max_storage_buffer_binding_size, theirs.max_storage_buffer_binding_size, "default mismatch for max_storage_buffer_binding_size");
    assert_eq!(ours.max_vertex_buffers, theirs.max_vertex_buffers, "default mismatch for max_vertex_buffers");
    assert_eq!(ours.max_buffer_size, theirs.max_buffer_size, "default mismatch for max_buffer_size");
    assert_eq!(ours.max_vertex_attributes, theirs.max_vertex_attributes, "default mismatch for max_vertex_attributes");
    assert_eq!(ours.max_vertex_buffer_array_stride, theirs.max_vertex_buffer_array_stride, "default mismatch for max_vertex_buffer_array_stride");
    assert_eq!(ours.max_inter_stage_shader_variables, theirs.max_inter_stage_shader_variables, "default mismatch for max_inter_stage_shader_variables");
    assert_eq!(ours.min_uniform_buffer_offset_alignment, theirs.min_uniform_buffer_offset_alignment, "default mismatch for min_uniform_buffer_offset_alignment");
    assert_eq!(ours.min_storage_buffer_offset_alignment, theirs.min_storage_buffer_offset_alignment, "default mismatch for min_storage_buffer_offset_alignment");
    assert_eq!(ours.max_color_attachments, theirs.max_color_attachments, "default mismatch for max_color_attachments");
    assert_eq!(ours.max_color_attachment_bytes_per_sample, theirs.max_color_attachment_bytes_per_sample, "default mismatch for max_color_attachment_bytes_per_sample");
    assert_eq!(ours.max_compute_workgroup_storage_size, theirs.max_compute_workgroup_storage_size, "default mismatch for max_compute_workgroup_storage_size");
    assert_eq!(ours.max_compute_invocations_per_workgroup, theirs.max_compute_invocations_per_workgroup, "default mismatch for max_compute_invocations_per_workgroup");
    assert_eq!(ours.max_compute_workgroup_size_x, theirs.max_compute_workgroup_size_x, "default mismatch for max_compute_workgroup_size_x");
    assert_eq!(ours.max_compute_workgroup_size_y, theirs.max_compute_workgroup_size_y, "default mismatch for max_compute_workgroup_size_y");
    assert_eq!(ours.max_compute_workgroup_size_z, theirs.max_compute_workgroup_size_z, "default mismatch for max_compute_workgroup_size_z");
    assert_eq!(ours.max_compute_workgroups_per_dimension, theirs.max_compute_workgroups_per_dimension, "default mismatch for max_compute_workgroups_per_dimension");
    assert_eq!(ours.max_immediate_size, theirs.max_immediate_size, "default mismatch for max_immediate_size");
    assert_eq!(ours.max_non_sampler_bindings, theirs.max_non_sampler_bindings, "default mismatch for max_non_sampler_bindings");
    assert_eq!(ours.max_task_workgroup_total_count, theirs.max_task_workgroup_total_count, "default mismatch for max_task_workgroup_total_count");
    assert_eq!(ours.max_task_workgroups_per_dimension, theirs.max_task_workgroups_per_dimension, "default mismatch for max_task_workgroups_per_dimension");
    assert_eq!(ours.max_mesh_workgroup_total_count, theirs.max_mesh_workgroup_total_count, "default mismatch for max_mesh_workgroup_total_count");
    assert_eq!(ours.max_mesh_workgroups_per_dimension, theirs.max_mesh_workgroups_per_dimension, "default mismatch for max_mesh_workgroups_per_dimension");
    assert_eq!(ours.max_task_invocations_per_workgroup, theirs.max_task_invocations_per_workgroup, "default mismatch for max_task_invocations_per_workgroup");
    assert_eq!(ours.max_task_invocations_per_dimension, theirs.max_task_invocations_per_dimension, "default mismatch for max_task_invocations_per_dimension");
    assert_eq!(ours.max_mesh_invocations_per_workgroup, theirs.max_mesh_invocations_per_workgroup, "default mismatch for max_mesh_invocations_per_workgroup");
    assert_eq!(ours.max_mesh_invocations_per_dimension, theirs.max_mesh_invocations_per_dimension, "default mismatch for max_mesh_invocations_per_dimension");
    assert_eq!(ours.max_task_payload_size, theirs.max_task_payload_size, "default mismatch for max_task_payload_size");
    assert_eq!(ours.max_mesh_output_vertices, theirs.max_mesh_output_vertices, "default mismatch for max_mesh_output_vertices");
    assert_eq!(ours.max_mesh_output_primitives, theirs.max_mesh_output_primitives, "default mismatch for max_mesh_output_primitives");
    assert_eq!(ours.max_mesh_output_layers, theirs.max_mesh_output_layers, "default mismatch for max_mesh_output_layers");
    assert_eq!(ours.max_mesh_multiview_view_count, theirs.max_mesh_multiview_view_count, "default mismatch for max_mesh_multiview_view_count");
    assert_eq!(ours.max_blas_primitive_count, theirs.max_blas_primitive_count, "default mismatch for max_blas_primitive_count");
    assert_eq!(ours.max_blas_geometry_count, theirs.max_blas_geometry_count, "default mismatch for max_blas_geometry_count");
    assert_eq!(ours.max_tlas_instance_count, theirs.max_tlas_instance_count, "default mismatch for max_tlas_instance_count");
    assert_eq!(ours.max_acceleration_structures_per_shader_stage, theirs.max_acceleration_structures_per_shader_stage, "default mismatch for max_acceleration_structures_per_shader_stage");
    assert_eq!(ours.max_buffers_and_acceleration_structures_per_shader_stage, theirs.max_buffers_and_acceleration_structures_per_shader_stage, "default mismatch for max_buffers_and_acceleration_structures_per_shader_stage");
    assert_eq!(ours.max_multiview_view_count, theirs.max_multiview_view_count, "default mismatch for max_multiview_view_count");
    assert_eq!(ours.max_ray_dispatch_count, theirs.max_ray_dispatch_count, "default mismatch for max_ray_dispatch_count");
    assert_eq!(ours.max_ray_recursion_depth, theirs.max_ray_recursion_depth, "default mismatch for max_ray_recursion_depth");
}

#[test]
fn default_trait_is_defaults() {
    assert_eq!(Limits::default(), Limits::defaults());
}

#[test]
fn defaults_cover_the_validation_relevant_fields() {
    let l = Limits::defaults();
    assert_eq!(l.max_texture_dimension_1d, 8192);
    assert_eq!(l.max_texture_dimension_2d, 8192);
    assert_eq!(l.max_texture_dimension_3d, 2048);
    assert_eq!(l.max_texture_array_layers, 256);
    assert_eq!(l.max_buffer_size, 256 << 20);
    assert_eq!(l.max_uniform_buffer_binding_size, 64 << 10);
    assert_eq!(l.max_storage_buffer_binding_size, 128 << 20);
    assert_eq!(l.min_uniform_buffer_offset_alignment, 256);
    assert_eq!(l.min_storage_buffer_offset_alignment, 256);
}
