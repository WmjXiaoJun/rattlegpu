//! Differential tests for `src/limits.rs` against `wgpu-types` 31.0.1.
//!
//! Covers the full 61-field `Limits` shape, all three upstream default sets,
//! `unlimited`, the `using_*` adapters, `check_limits`,
//! `check_limits_with_fail_fn` (callback order/values/fatal),
//! `or_better_values_from`, `or_worse_values_from` and `zero_native_only`.
//!
//! Every per-field loop uses the upstream `with_limits!` metadata: the two
//! alignment limits are "min" limits and everything else is a "max" limit.

use wgpu_rattle::limits::Limits;

/// The 61 `Limits` fields in upstream `with_limits!` order, tagged with the
/// upstream ordering: `max` for `Ordering::Less` (larger is better) and `min`
/// for `Ordering::Greater` (smaller is better; the two alignments).
macro_rules! each_limit {
    ($mac:ident) => {
        $mac!(max_texture_dimension_1d, max);
        $mac!(max_texture_dimension_2d, max);
        $mac!(max_texture_dimension_3d, max);
        $mac!(max_texture_array_layers, max);
        $mac!(max_bind_groups, max);
        $mac!(max_bind_groups_plus_vertex_buffers, max);
        $mac!(max_bindings_per_bind_group, max);
        $mac!(max_dynamic_uniform_buffers_per_pipeline_layout, max);
        $mac!(max_dynamic_storage_buffers_per_pipeline_layout, max);
        $mac!(max_sampled_textures_per_shader_stage, max);
        $mac!(max_samplers_per_shader_stage, max);
        $mac!(max_storage_buffers_per_shader_stage, max);
        $mac!(max_storage_buffers_in_vertex_stage, max);
        $mac!(max_storage_buffers_in_fragment_stage, max);
        $mac!(max_storage_textures_per_shader_stage, max);
        $mac!(max_storage_textures_in_vertex_stage, max);
        $mac!(max_storage_textures_in_fragment_stage, max);
        $mac!(max_uniform_buffers_per_shader_stage, max);
        $mac!(max_binding_array_elements_per_shader_stage, max);
        $mac!(max_binding_array_acceleration_structure_elements_per_shader_stage, max);
        $mac!(max_binding_array_sampler_elements_per_shader_stage, max);
        $mac!(max_uniform_buffer_binding_size, max);
        $mac!(max_storage_buffer_binding_size, max);
        $mac!(max_vertex_buffers, max);
        $mac!(max_buffer_size, max);
        $mac!(max_vertex_attributes, max);
        $mac!(max_vertex_buffer_array_stride, max);
        $mac!(max_inter_stage_shader_variables, max);
        $mac!(min_uniform_buffer_offset_alignment, min);
        $mac!(min_storage_buffer_offset_alignment, min);
        $mac!(max_color_attachments, max);
        $mac!(max_color_attachment_bytes_per_sample, max);
        $mac!(max_compute_workgroup_storage_size, max);
        $mac!(max_compute_invocations_per_workgroup, max);
        $mac!(max_compute_workgroup_size_x, max);
        $mac!(max_compute_workgroup_size_y, max);
        $mac!(max_compute_workgroup_size_z, max);
        $mac!(max_compute_workgroups_per_dimension, max);
        $mac!(max_immediate_size, max);
        $mac!(max_non_sampler_bindings, max);
        $mac!(max_task_workgroup_total_count, max);
        $mac!(max_task_workgroups_per_dimension, max);
        $mac!(max_mesh_workgroup_total_count, max);
        $mac!(max_mesh_workgroups_per_dimension, max);
        $mac!(max_task_invocations_per_workgroup, max);
        $mac!(max_task_invocations_per_dimension, max);
        $mac!(max_mesh_invocations_per_workgroup, max);
        $mac!(max_mesh_invocations_per_dimension, max);
        $mac!(max_task_payload_size, max);
        $mac!(max_mesh_output_vertices, max);
        $mac!(max_mesh_output_primitives, max);
        $mac!(max_mesh_output_layers, max);
        $mac!(max_mesh_multiview_view_count, max);
        $mac!(max_blas_primitive_count, max);
        $mac!(max_blas_geometry_count, max);
        $mac!(max_tlas_instance_count, max);
        $mac!(max_acceleration_structures_per_shader_stage, max);
        $mac!(max_buffers_and_acceleration_structures_per_shader_stage, max);
        $mac!(max_multiview_view_count, max);
        $mac!(max_ray_dispatch_count, max);
        $mac!(max_ray_recursion_depth, max);
    };
}

/// The 24 native-only fields that upstream `zero_native_only` clears.
macro_rules! each_native_only_field {
    ($mac:ident) => {
        $mac!(max_binding_array_elements_per_shader_stage);
        $mac!(max_binding_array_acceleration_structure_elements_per_shader_stage);
        $mac!(max_binding_array_sampler_elements_per_shader_stage);
        $mac!(max_task_workgroup_total_count);
        $mac!(max_task_workgroups_per_dimension);
        $mac!(max_mesh_workgroup_total_count);
        $mac!(max_mesh_workgroups_per_dimension);
        $mac!(max_task_invocations_per_workgroup);
        $mac!(max_task_invocations_per_dimension);
        $mac!(max_mesh_invocations_per_workgroup);
        $mac!(max_mesh_invocations_per_dimension);
        $mac!(max_task_payload_size);
        $mac!(max_mesh_output_vertices);
        $mac!(max_mesh_output_primitives);
        $mac!(max_mesh_output_layers);
        $mac!(max_mesh_multiview_view_count);
        $mac!(max_blas_primitive_count);
        $mac!(max_blas_geometry_count);
        $mac!(max_tlas_instance_count);
        $mac!(max_acceleration_structures_per_shader_stage);
        $mac!(max_buffers_and_acceleration_structures_per_shader_stage);
        $mac!(max_multiview_view_count);
        $mac!(max_ray_dispatch_count);
        $mac!(max_ray_recursion_depth);
    };
}

/// Explicit copy of the upstream `with_limits!` order, spelled out in
/// `wgpu-types/src/limits.rs`. Used to pin the fail-callback order.
const UPSTREAM_WITH_LIMITS_ORDER: [&str; 61] = [
    "max_texture_dimension_1d",
    "max_texture_dimension_2d",
    "max_texture_dimension_3d",
    "max_texture_array_layers",
    "max_bind_groups",
    "max_bind_groups_plus_vertex_buffers",
    "max_bindings_per_bind_group",
    "max_dynamic_uniform_buffers_per_pipeline_layout",
    "max_dynamic_storage_buffers_per_pipeline_layout",
    "max_sampled_textures_per_shader_stage",
    "max_samplers_per_shader_stage",
    "max_storage_buffers_per_shader_stage",
    "max_storage_buffers_in_vertex_stage",
    "max_storage_buffers_in_fragment_stage",
    "max_storage_textures_per_shader_stage",
    "max_storage_textures_in_vertex_stage",
    "max_storage_textures_in_fragment_stage",
    "max_uniform_buffers_per_shader_stage",
    "max_binding_array_elements_per_shader_stage",
    "max_binding_array_acceleration_structure_elements_per_shader_stage",
    "max_binding_array_sampler_elements_per_shader_stage",
    "max_uniform_buffer_binding_size",
    "max_storage_buffer_binding_size",
    "max_vertex_buffers",
    "max_buffer_size",
    "max_vertex_attributes",
    "max_vertex_buffer_array_stride",
    "max_inter_stage_shader_variables",
    "min_uniform_buffer_offset_alignment",
    "min_storage_buffer_offset_alignment",
    "max_color_attachments",
    "max_color_attachment_bytes_per_sample",
    "max_compute_workgroup_storage_size",
    "max_compute_invocations_per_workgroup",
    "max_compute_workgroup_size_x",
    "max_compute_workgroup_size_y",
    "max_compute_workgroup_size_z",
    "max_compute_workgroups_per_dimension",
    "max_immediate_size",
    "max_non_sampler_bindings",
    "max_task_workgroup_total_count",
    "max_task_workgroups_per_dimension",
    "max_mesh_workgroup_total_count",
    "max_mesh_workgroups_per_dimension",
    "max_task_invocations_per_workgroup",
    "max_task_invocations_per_dimension",
    "max_mesh_invocations_per_workgroup",
    "max_mesh_invocations_per_dimension",
    "max_task_payload_size",
    "max_mesh_output_vertices",
    "max_mesh_output_primitives",
    "max_mesh_output_layers",
    "max_mesh_multiview_view_count",
    "max_blas_primitive_count",
    "max_blas_geometry_count",
    "max_tlas_instance_count",
    "max_acceleration_structures_per_shader_stage",
    "max_buffers_and_acceleration_structures_per_shader_stage",
    "max_multiview_view_count",
    "max_ray_dispatch_count",
    "max_ray_recursion_depth",
];

/// Copy every field into the upstream oracle type.
fn to_oracle(ours: &Limits) -> wgpu_types::Limits {
    let mut out = wgpu_types::Limits::defaults();
    macro_rules! copy {
        ($name:ident, $kind:ident) => {
            out.$name = ours.$name;
        };
    }
    each_limit!(copy);
    out
}

/// Field-by-field equality against the oracle, with the mismatching field named.
fn assert_limits_eq(ours: &Limits, theirs: &wgpu_types::Limits, label: &str) {
    macro_rules! check {
        ($name:ident, $kind:ident) => {
            assert_eq!(
                ours.$name,
                theirs.$name,
                "{} mismatch for {}",
                label,
                stringify!($name)
            );
        };
    }
    each_limit!(check);
}

/// `self.or_better_values_from(other)` compared field-by-field to the oracle.
fn assert_or_better_match(self_limits: &Limits, other: &Limits, label: &str) {
    let ours = self_limits.clone().or_better_values_from(other);
    let theirs = to_oracle(self_limits).or_better_values_from(&to_oracle(other));
    assert_limits_eq(&ours, &theirs, label);
}

/// `self.or_worse_values_from(other)` compared field-by-field to the oracle.
fn assert_or_worse_match(self_limits: &Limits, other: &Limits, label: &str) {
    let ours = self_limits.clone().or_worse_values_from(other);
    let theirs = to_oracle(self_limits).or_worse_values_from(&to_oracle(other));
    assert_limits_eq(&ours, &theirs, label);
}

#[test]
fn defaults_match_wgpu_types_field_by_field() {
    assert_limits_eq(
        &Limits::defaults(),
        &wgpu_types::Limits::defaults(),
        "defaults",
    );
}

#[test]
fn downlevel_defaults_match_wgpu_types_field_by_field() {
    let ours = Limits::downlevel_defaults();
    let theirs = wgpu_types::Limits::downlevel_defaults();
    assert_limits_eq(&ours, &theirs, "downlevel_defaults");

    // Spot-check the documented differences from `Limits::defaults()`.
    let defaults = Limits::defaults();
    assert_eq!(ours.max_texture_dimension_1d, 2048);
    assert_eq!(ours.max_texture_dimension_2d, 2048);
    assert_eq!(ours.max_texture_dimension_3d, 256);
    assert_eq!(ours.max_storage_buffers_per_shader_stage, 4);
    assert_eq!(ours.max_storage_buffers_in_vertex_stage, 4);
    assert_eq!(ours.max_storage_buffers_in_fragment_stage, 4);
    assert_eq!(ours.max_uniform_buffer_binding_size, 16 << 10);
    assert_eq!(ours.max_inter_stage_shader_variables, 15);
    assert_eq!(ours.max_color_attachments, 4);
    assert_eq!(ours.max_compute_workgroup_storage_size, 16352);
    assert_eq!(ours.max_buffers_and_acceleration_structures_per_shader_stage, 24);
    assert_ne!(ours.max_texture_dimension_1d, defaults.max_texture_dimension_1d);
    // Fields not in the override list equal the WebGPU defaults.
    assert_eq!(ours.max_bind_groups, defaults.max_bind_groups);
    assert_eq!(ours.max_buffer_size, defaults.max_buffer_size);
    assert_eq!(
        ours.min_uniform_buffer_offset_alignment,
        defaults.min_uniform_buffer_offset_alignment
    );
    assert_eq!(ours.max_storage_buffer_binding_size, defaults.max_storage_buffer_binding_size);
}

#[test]
fn downlevel_webgl2_defaults_match_wgpu_types_field_by_field() {
    let ours = Limits::downlevel_webgl2_defaults();
    let theirs = wgpu_types::Limits::downlevel_webgl2_defaults();
    assert_limits_eq(&ours, &theirs, "downlevel_webgl2_defaults");

    let downlevel = Limits::downlevel_defaults();
    assert_eq!(ours.max_uniform_buffers_per_shader_stage, 11);
    assert_eq!(ours.max_storage_buffers_per_shader_stage, 0);
    assert_eq!(ours.max_storage_buffers_in_vertex_stage, 0);
    assert_eq!(ours.max_storage_buffers_in_fragment_stage, 0);
    assert_eq!(ours.max_storage_textures_per_shader_stage, 0);
    assert_eq!(ours.max_storage_textures_in_vertex_stage, 0);
    assert_eq!(ours.max_storage_textures_in_fragment_stage, 0);
    assert_eq!(ours.max_dynamic_storage_buffers_per_pipeline_layout, 0);
    assert_eq!(ours.max_storage_buffer_binding_size, 0);
    assert_eq!(ours.max_vertex_buffer_array_stride, 255);
    assert_eq!(ours.max_compute_workgroup_storage_size, 0);
    assert_eq!(ours.max_compute_invocations_per_workgroup, 0);
    assert_eq!(ours.max_compute_workgroup_size_x, 0);
    assert_eq!(ours.max_compute_workgroup_size_y, 0);
    assert_eq!(ours.max_compute_workgroup_size_z, 0);
    assert_eq!(ours.max_compute_workgroups_per_dimension, 0);
    assert_eq!(ours.max_inter_stage_shader_variables, 15);
    assert_eq!(ours.max_buffers_and_acceleration_structures_per_shader_stage, 19);
    // Inherited from the downlevel defaults.
    assert_eq!(ours.max_texture_dimension_1d, 2048);
    assert_eq!(ours.max_texture_dimension_2d, 2048);
    assert_eq!(ours.max_texture_dimension_3d, 256);
    assert_eq!(ours.max_storage_buffers_per_shader_stage, 0);
    assert_eq!(ours.max_uniform_buffer_binding_size, 16 << 10);
    assert_eq!(ours.max_color_attachments, 4);
    assert_eq!(ours.max_buffer_size, downlevel.max_buffer_size);
    assert_eq!(
        ours.max_non_sampler_bindings,
        downlevel.max_non_sampler_bindings
    );
}

#[test]
fn unlimited_matches_upstream_maxima_and_pinned_alignment() {
    let ours = Limits::unlimited();
    let theirs = wgpu_types::Limits::unlimited();

    // Every maximum limit matches crates.io `wgpu-types` 31.0.1 field-by-field.
    macro_rules! check_max {
        ($name:ident, max) => {
            assert_eq!(
                ours.$name,
                theirs.$name,
                "unlimited mismatch for {}",
                stringify!($name)
            );
        };
        ($name:ident, min) => {
            // Pinned trunk cf742e1d sets every alignment to 32; crates.io
            // 31.0.1 still sets them to 1. We follow the pinned source.
            assert_eq!(
                ours.$name,
                32u32,
                "pinned unlimited sets {} to 32",
                stringify!($name)
            );
        };
    }
    each_limit!(check_max);
    assert_eq!(theirs.min_uniform_buffer_offset_alignment, 1);
    assert_eq!(theirs.min_storage_buffer_offset_alignment, 1);
    assert_eq!(ours.max_texture_dimension_1d, i32::MAX as u32);
    assert_eq!(ours.max_uniform_buffer_binding_size, i32::MAX as u64);
    assert_eq!(ours.max_buffer_size, i32::MAX as u64);
    // `to_oracle` reproduces the pinned `unlimited()` exactly, so it is the
    // oracle input used by the `using_*` / `zero_native_only` tests below.
    assert_limits_eq(
        &ours,
        &to_oracle(&ours),
        "pinned unlimited vs oracle-view-of-pinned-unlimited",
    );
}

#[test]
fn using_helpers_match_oracle() {
    let base = Limits::defaults();
    let obase = wgpu_types::Limits::defaults();

    // using_resolution: only the three texture dimensions come from `other`.
    {
        let mut other = Limits::defaults();
        other.max_texture_dimension_1d = 123;
        other.max_texture_dimension_2d = 456;
        other.max_texture_dimension_3d = 789;
        other.max_buffer_size = 999; // must be ignored
        other.min_uniform_buffer_offset_alignment = 64; // must be ignored
        let mut oother = wgpu_types::Limits::defaults();
        oother.max_texture_dimension_1d = 123;
        oother.max_texture_dimension_2d = 456;
        oother.max_texture_dimension_3d = 789;
        oother.max_buffer_size = 999;
        oother.min_uniform_buffer_offset_alignment = 64;
        let ours = base.clone().using_resolution(other.clone());
        let theirs = obase.clone().using_resolution(oother);
        assert_limits_eq(&ours, &theirs, "using_resolution");
        assert_eq!(ours.max_texture_dimension_1d, 123);
        assert_eq!(ours.max_texture_dimension_2d, 456);
        assert_eq!(ours.max_texture_dimension_3d, 789);
        assert_eq!(ours.max_buffer_size, base.max_buffer_size);
        assert_eq!(
            ours.min_uniform_buffer_offset_alignment,
            base.min_uniform_buffer_offset_alignment
        );
        // `other` values that happen to be better are copied verbatim.
        let ours2 = Limits::unlimited().using_resolution(base.clone());
        let theirs2 = to_oracle(&Limits::unlimited()).using_resolution(obase.clone());
        assert_limits_eq(&ours2, &theirs2, "using_resolution(unlimited, defaults)");
    }

    // using_alignment: only the two offset alignments come from `other`.
    {
        let mut other = Limits::defaults();
        other.min_uniform_buffer_offset_alignment = 32;
        other.min_storage_buffer_offset_alignment = 64;
        other.max_buffer_size = 999; // must be ignored
        other.max_texture_dimension_1d = 7; // must be ignored
        let mut oother = wgpu_types::Limits::defaults();
        oother.min_uniform_buffer_offset_alignment = 32;
        oother.min_storage_buffer_offset_alignment = 64;
        oother.max_buffer_size = 999;
        oother.max_texture_dimension_1d = 7;
        let ours = base.clone().using_alignment(other.clone());
        let theirs = obase.clone().using_alignment(oother);
        assert_limits_eq(&ours, &theirs, "using_alignment");
        assert_eq!(ours.min_uniform_buffer_offset_alignment, 32);
        assert_eq!(ours.min_storage_buffer_offset_alignment, 64);
        assert_eq!(ours.max_buffer_size, base.max_buffer_size);
        assert_eq!(ours.max_texture_dimension_1d, base.max_texture_dimension_1d);
    }

    // using_minimum_supported_acceleration_structure_values
    {
        let ours = base.clone().using_minimum_supported_acceleration_structure_values();
        let theirs = obase
            .clone()
            .using_minimum_supported_acceleration_structure_values();
        assert_limits_eq(&ours, &theirs, "using_minimum_supported_acceleration_structure_values");
        assert_eq!(ours.max_blas_geometry_count, (1 << 24) - 1);
        assert_eq!(ours.max_tlas_instance_count, (1 << 24) - 1);
        assert_eq!(ours.max_blas_primitive_count, 1 << 28);
        assert_eq!(ours.max_acceleration_structures_per_shader_stage, 1);
        assert_eq!(
            ours.max_buffers_and_acceleration_structures_per_shader_stage,
            29
        );
        assert_eq!(ours.max_buffer_size, base.max_buffer_size);
        let ours2 = Limits::unlimited().using_minimum_supported_acceleration_structure_values();
        let theirs2 = to_oracle(&Limits::unlimited())
            .using_minimum_supported_acceleration_structure_values();
        assert_limits_eq(
            &ours2,
            &theirs2,
            "using_minimum_supported_acceleration_structure_values(unlimited)",
        );
    }

    // using_acceleration_structure_values
    {
        let mut other = Limits::defaults();
        other.max_blas_geometry_count = 11;
        other.max_tlas_instance_count = 22;
        other.max_blas_primitive_count = 33;
        other.max_acceleration_structures_per_shader_stage = 44;
        other.max_buffers_and_acceleration_structures_per_shader_stage = 55;
        other.max_buffer_size = 999; // must be ignored
        let mut oother = wgpu_types::Limits::defaults();
        oother.max_blas_geometry_count = 11;
        oother.max_tlas_instance_count = 22;
        oother.max_blas_primitive_count = 33;
        oother.max_acceleration_structures_per_shader_stage = 44;
        oother.max_buffers_and_acceleration_structures_per_shader_stage = 55;
        oother.max_buffer_size = 999;
        let ours = base
            .clone()
            .using_acceleration_structure_values(other.clone());
        let theirs = obase.clone().using_acceleration_structure_values(oother);
        assert_limits_eq(&ours, &theirs, "using_acceleration_structure_values");
        assert_eq!(ours.max_blas_geometry_count, 11);
        assert_eq!(ours.max_tlas_instance_count, 22);
        assert_eq!(ours.max_blas_primitive_count, 33);
        assert_eq!(ours.max_acceleration_structures_per_shader_stage, 44);
        assert_eq!(
            ours.max_buffers_and_acceleration_structures_per_shader_stage,
            55
        );
        assert_eq!(ours.max_buffer_size, base.max_buffer_size);
    }

    // using_minimum_supported_ray_tracing_pipeline_values
    {
        let ours = base
            .clone()
            .using_minimum_supported_ray_tracing_pipeline_values();
        let theirs = obase
            .clone()
            .using_minimum_supported_ray_tracing_pipeline_values();
        assert_limits_eq(
            &ours,
            &theirs,
            "using_minimum_supported_ray_tracing_pipeline_values",
        );
        assert_eq!(ours.max_ray_dispatch_count, 1 << 30);
        assert_eq!(ours.max_ray_recursion_depth, 1);
        let ours2 = Limits::unlimited().using_minimum_supported_ray_tracing_pipeline_values();
        let theirs2 = to_oracle(&Limits::unlimited())
            .using_minimum_supported_ray_tracing_pipeline_values();
        assert_limits_eq(
            &ours2,
            &theirs2,
            "using_minimum_supported_ray_tracing_pipeline_values(unlimited)",
        );
    }

    // using_recommended_minimum_mesh_shader_values
    {
        let ours = base
            .clone()
            .using_recommended_minimum_mesh_shader_values();
        let theirs = obase
            .clone()
            .using_recommended_minimum_mesh_shader_values();
        assert_limits_eq(
            &ours,
            &theirs,
            "using_recommended_minimum_mesh_shader_values",
        );
        assert_eq!(ours.max_task_workgroup_total_count, 1 << 22);
        assert_eq!(ours.max_task_workgroups_per_dimension, 65535);
        assert_eq!(ours.max_mesh_workgroup_total_count, 1024);
        assert_eq!(ours.max_mesh_workgroups_per_dimension, 1024);
        assert_eq!(ours.max_task_invocations_per_workgroup, 128);
        assert_eq!(ours.max_task_invocations_per_dimension, 64);
        assert_eq!(ours.max_mesh_invocations_per_workgroup, 128);
        assert_eq!(ours.max_mesh_invocations_per_dimension, 128);
        assert_eq!(ours.max_task_payload_size, 16384 - 32);
        assert_eq!(ours.max_mesh_output_vertices, 256);
        assert_eq!(ours.max_mesh_output_primitives, 256);
        assert_eq!(ours.max_mesh_output_layers, 8);
        assert_eq!(ours.max_mesh_multiview_view_count, 0);
        assert_eq!(ours.max_buffer_size, base.max_buffer_size);
        let ours2 = Limits::unlimited().using_recommended_minimum_mesh_shader_values();
        let theirs2 = to_oracle(&Limits::unlimited())
            .using_recommended_minimum_mesh_shader_values();
        assert_limits_eq(
            &ours2,
            &theirs2,
            "using_recommended_minimum_mesh_shader_values(unlimited)",
        );
    }

    // Chaining several adapters in sequence.
    let ours = base
        .clone()
        .using_resolution(Limits::downlevel_defaults())
        .using_alignment(Limits::unlimited())
        .using_minimum_supported_acceleration_structure_values()
        .using_minimum_supported_ray_tracing_pipeline_values()
        .using_recommended_minimum_mesh_shader_values();
    let theirs = obase
        .clone()
        .using_resolution(to_oracle(&Limits::downlevel_defaults()))
        .using_alignment(to_oracle(&Limits::unlimited()))
        .using_minimum_supported_acceleration_structure_values()
        .using_minimum_supported_ray_tracing_pipeline_values()
        .using_recommended_minimum_mesh_shader_values();
    assert_limits_eq(&ours, &theirs, "chained using_* adapters");
}

#[test]
fn check_limits_true_and_false_match_oracle_for_every_field() {
    let base = Limits::defaults();
    let obase = wgpu_types::Limits::defaults();
    assert!(base.check_limits(&base));
    assert!(obase.check_limits(&obase));
    assert!(base.clone().or_better_values_from(&base).check_limits(&base));

    macro_rules! one_field {
        ($name:ident, max) => {{
            // Requesting more than allowed fails.
            let mut worse_self = base.clone();
            worse_self.$name = base.$name + 1;
            let mut oworse_self = obase.clone();
            oworse_self.$name = obase.$name + 1;
            assert!(
                !worse_self.check_limits(&base),
                "{}: value above the allowed maximum must fail",
                stringify!($name)
            );
            assert_eq!(
                worse_self.check_limits(&base),
                oworse_self.check_limits(&obase),
                "check_limits mismatch for {}",
                stringify!($name)
            );

            // Allowing one more passes.
            let mut worse_allowed = base.clone();
            worse_allowed.$name = base.$name + 1;
            let mut oworse_allowed = obase.clone();
            oworse_allowed.$name = obase.$name + 1;
            assert!(
                base.check_limits(&worse_allowed),
                "{}: default is within a larger allowed maximum",
                stringify!($name)
            );
            assert_eq!(
                base.check_limits(&worse_allowed),
                obase.check_limits(&oworse_allowed),
                "check_limits mismatch (allowed side) for {}",
                stringify!($name)
            );

            // Allowing one less fails when the default is nonzero.
            if base.$name > 0 {
                let mut tighter_allowed = base.clone();
                tighter_allowed.$name = base.$name - 1;
                let mut otighter_allowed = obase.clone();
                otighter_allowed.$name = obase.$name - 1;
                assert!(
                    !base.check_limits(&tighter_allowed),
                    "{}: default above a smaller allowed maximum must fail",
                    stringify!($name)
                );
                assert_eq!(
                    base.check_limits(&tighter_allowed),
                    obase.check_limits(&otighter_allowed),
                    "check_limits mismatch (tighter allowed) for {}",
                    stringify!($name)
                );
            }
        }};
        ($name:ident, min) => {{
            // The minimum alignment limits invert the comparison: a smaller
            // requested alignment than allowed is not within the allowed set.
            let mut worse_self = base.clone();
            worse_self.$name = base.$name - 1;
            let mut oworse_self = obase.clone();
            oworse_self.$name = obase.$name - 1;
            assert!(
                !worse_self.check_limits(&base),
                "{}: value below the allowed minimum must fail",
                stringify!($name)
            );
            assert_eq!(
                worse_self.check_limits(&base),
                oworse_self.check_limits(&obase),
                "check_limits mismatch for {}",
                stringify!($name)
            );

            // A larger (looser) requested alignment passes.
            let mut looser_self = base.clone();
            looser_self.$name = base.$name + 1;
            let mut olooser_self = obase.clone();
            olooser_self.$name = obase.$name + 1;
            assert!(
                looser_self.check_limits(&base),
                "{}: larger alignment is within the allowed minimum",
                stringify!($name)
            );
            assert_eq!(
                looser_self.check_limits(&base),
                olooser_self.check_limits(&obase),
                "check_limits mismatch (looser self) for {}",
                stringify!($name)
            );

            // A looser allowed minimum fails for the default self.
            let mut looser_allowed = base.clone();
            looser_allowed.$name = base.$name + 1;
            let mut olooser_allowed = obase.clone();
            olooser_allowed.$name = obase.$name + 1;
            assert!(
                !base.check_limits(&looser_allowed),
                "{}: default below a larger allowed minimum must fail",
                stringify!($name)
            );
            assert_eq!(
                base.check_limits(&looser_allowed),
                obase.check_limits(&olooser_allowed),
                "check_limits mismatch (looser allowed) for {}",
                stringify!($name)
            );

            // A stricter (smaller) allowed minimum accepts the default self.
            let mut stricter_allowed = base.clone();
            stricter_allowed.$name = base.$name - 1;
            let mut ostricter_allowed = obase.clone();
            ostricter_allowed.$name = obase.$name - 1;
            assert!(
                base.check_limits(&stricter_allowed),
                "{}: default is within a stricter allowed minimum",
                stringify!($name)
            );
            assert_eq!(
                base.check_limits(&stricter_allowed),
                obase.check_limits(&ostricter_allowed),
                "check_limits mismatch (stricter allowed) for {}",
                stringify!($name)
            );
        }};
    }
    each_limit!(one_field);
}

#[test]
fn check_limits_with_fail_fn_order_values_and_check_limits_agreement() {
    // Build the same all-fields-worse input in both types.
    let base = Limits::defaults();
    let obase = wgpu_types::Limits::defaults();
    let mut ours_all_worse = Limits::defaults();
    let mut oracle_all_worse = wgpu_types::Limits::defaults();
    macro_rules! make_worse {
        ($name:ident, max) => {
            ours_all_worse.$name = ours_all_worse.$name + 1;
            oracle_all_worse.$name = oracle_all_worse.$name + 1;
        };
        ($name:ident, min) => {
            ours_all_worse.$name = ours_all_worse.$name - 1;
            oracle_all_worse.$name = oracle_all_worse.$name - 1;
        };
    }
    each_limit!(make_worse);

    // The expected callback sequence: upstream with_limits! order and
    // (self, allowed) values.
    let mut expected: Vec<(&'static str, u64, u64)> = Vec::new();
    macro_rules! expected_worse {
        ($name:ident, max) => {
            expected.push((
                stringify!($name),
                (base.$name + 1) as u64,
                base.$name as u64,
            ));
        };
        ($name:ident, min) => {
            expected.push((
                stringify!($name),
                (base.$name - 1) as u64,
                base.$name as u64,
            ));
        };
    }
    each_limit!(expected_worse);
    assert_eq!(expected.len(), 61);

    let mut ours_calls: Vec<(&'static str, u64, u64)> = Vec::new();
    let mut oracle_calls: Vec<(&'static str, u64, u64)> = Vec::new();
    ours_all_worse.check_limits_with_fail_fn(&base, false, |name, value, allowed| {
        ours_calls.push((name, value, allowed));
    });
    oracle_all_worse.check_limits_with_fail_fn(&obase, false, |name, value, allowed| {
        oracle_calls.push((name, value, allowed));
    });

    assert_eq!(ours_calls, oracle_calls);
    assert_eq!(ours_calls, expected);
    let ours_names: Vec<&str> = ours_calls.iter().map(|call| call.0).collect();
    let oracle_names: Vec<&str> = oracle_calls.iter().map(|call| call.0).collect();
    assert_eq!(ours_names, UPSTREAM_WITH_LIMITS_ORDER);
    assert_eq!(oracle_names, UPSTREAM_WITH_LIMITS_ORDER);
    // The two minimum (alignment) limits are reported with self < allowed.
    assert_eq!(
        ours_calls[28],
        ("min_uniform_buffer_offset_alignment", 255, 256)
    );
    assert_eq!(
        ours_calls[29],
        ("min_storage_buffer_offset_alignment", 255, 256)
    );

    // check_limits agrees with "no failure callbacks".
    assert!(!ours_all_worse.check_limits(&base));
    assert!(!oracle_all_worse.check_limits(&obase));

    // fatal = true stops after the first failure.
    let mut fatal_ours: Vec<(&'static str, u64, u64)> = Vec::new();
    let mut fatal_oracle: Vec<(&'static str, u64, u64)> = Vec::new();
    ours_all_worse.check_limits_with_fail_fn(&base, true, |name, value, allowed| {
        fatal_ours.push((name, value, allowed));
    });
    oracle_all_worse.check_limits_with_fail_fn(&obase, true, |name, value, allowed| {
        fatal_oracle.push((name, value, allowed));
    });
    assert_eq!(fatal_ours, fatal_oracle);
    assert_eq!(fatal_ours.len(), 1);
    assert_eq!(fatal_ours, expected[0..1].to_vec());
    assert_eq!(fatal_ours[0], ("max_texture_dimension_1d", 8193, 8192));

    // fatal = false continues through all 61 failures.
    assert_eq!(ours_calls.len(), 61);

    // Equal limits never invoke the callback, with either fatal setting.
    for fatal in [false, true] {
        let mut calls = 0u32;
        base.check_limits_with_fail_fn(&base, fatal, |_, _, _| calls += 1);
        assert_eq!(calls, 0);
    }
}

#[test]
fn check_limits_with_fail_fn_per_field_matches_oracle() {
    macro_rules! one_field {
        ($name:ident, max) => {{
            let mut ours = Limits::defaults();
            ours.$name = ours.$name + 1;
            let mut oracle = wgpu_types::Limits::defaults();
            oracle.$name = oracle.$name + 1;
            assert_eq!(ours.check_limits(&Limits::defaults()), oracle.check_limits(&wgpu_types::Limits::defaults()));
            for fatal in [false, true] {
                let mut ours_calls: Vec<(&'static str, u64, u64)> = Vec::new();
                let mut oracle_calls: Vec<(&'static str, u64, u64)> = Vec::new();
                ours.check_limits_with_fail_fn(&Limits::defaults(), fatal, |n, v, a| {
                    ours_calls.push((n, v, a));
                });
                oracle.check_limits_with_fail_fn(&wgpu_types::Limits::defaults(), fatal, |n, v, a| {
                    oracle_calls.push((n, v, a));
                });
                assert_eq!(ours_calls, oracle_calls, "{} (fatal={})", stringify!($name), fatal);
                assert_eq!(ours_calls.len(), 1, "{} (fatal={})", stringify!($name), fatal);
                assert_eq!(ours_calls[0].0, stringify!($name));
                assert_eq!(
                    ours_calls[0],
                    (
                        stringify!($name),
                        (Limits::defaults().$name + 1) as u64,
                        Limits::defaults().$name as u64,
                    )
                );
            }
        }};
        ($name:ident, min) => {{
            let mut ours = Limits::defaults();
            ours.$name = ours.$name - 1;
            let mut oracle = wgpu_types::Limits::defaults();
            oracle.$name = oracle.$name - 1;
            assert_eq!(ours.check_limits(&Limits::defaults()), oracle.check_limits(&wgpu_types::Limits::defaults()));
            for fatal in [false, true] {
                let mut ours_calls: Vec<(&'static str, u64, u64)> = Vec::new();
                let mut oracle_calls: Vec<(&'static str, u64, u64)> = Vec::new();
                ours.check_limits_with_fail_fn(&Limits::defaults(), fatal, |n, v, a| {
                    ours_calls.push((n, v, a));
                });
                oracle.check_limits_with_fail_fn(&wgpu_types::Limits::defaults(), fatal, |n, v, a| {
                    oracle_calls.push((n, v, a));
                });
                assert_eq!(ours_calls, oracle_calls, "{} (fatal={})", stringify!($name), fatal);
                assert_eq!(ours_calls.len(), 1, "{} (fatal={})", stringify!($name), fatal);
                assert_eq!(ours_calls[0].0, stringify!($name));
                assert_eq!(
                    ours_calls[0],
                    (
                        stringify!($name),
                        (Limits::defaults().$name - 1) as u64,
                        Limits::defaults().$name as u64,
                    )
                );
            }
        }};
    }
    each_limit!(one_field);
}

#[test]
fn check_limits_with_fail_fn_non_fatal_continues_past_early_failures() {
    // Mutate a few fields spread across the with_limits! order: first, one
    // min-alignment limit, a middle field, and the last field.
    let base = Limits::defaults();
    let mut ours = Limits::defaults();
    ours.max_texture_dimension_1d = base.max_texture_dimension_1d + 1;
    ours.min_storage_buffer_offset_alignment = base.min_storage_buffer_offset_alignment - 1;
    ours.max_buffers_and_acceleration_structures_per_shader_stage =
        base.max_buffers_and_acceleration_structures_per_shader_stage + 1;
    ours.max_ray_recursion_depth = base.max_ray_recursion_depth + 1;

    let mut oracle = wgpu_types::Limits::defaults();
    oracle.max_texture_dimension_1d = base.max_texture_dimension_1d + 1;
    oracle.min_storage_buffer_offset_alignment = base.min_storage_buffer_offset_alignment - 1;
    oracle.max_buffers_and_acceleration_structures_per_shader_stage =
        base.max_buffers_and_acceleration_structures_per_shader_stage + 1;
    oracle.max_ray_recursion_depth = base.max_ray_recursion_depth + 1;

    let mut ours_calls: Vec<(&'static str, u64, u64)> = Vec::new();
    let mut oracle_calls: Vec<(&'static str, u64, u64)> = Vec::new();
    ours.check_limits_with_fail_fn(&base, false, |n, v, a| ours_calls.push((n, v, a)));
    oracle.check_limits_with_fail_fn(&wgpu_types::Limits::defaults(), false, |n, v, a| {
        oracle_calls.push((n, v, a))
    });
    assert_eq!(ours_calls, oracle_calls);
    let names: Vec<&str> = ours_calls.iter().map(|c| c.0).collect();
    assert_eq!(
        names,
        vec![
            "max_texture_dimension_1d",
            "min_storage_buffer_offset_alignment",
            "max_buffers_and_acceleration_structures_per_shader_stage",
            "max_ray_recursion_depth",
        ]
    );

    // Fatal stops at the first of those.
    let mut fatal_calls: Vec<(&'static str, u64, u64)> = Vec::new();
    ours.check_limits_with_fail_fn(&base, true, |n, v, a| fatal_calls.push((n, v, a)));
    assert_eq!(fatal_calls.len(), 1);
    assert_eq!(fatal_calls[0].0, "max_texture_dimension_1d");
    assert_eq!(fatal_calls[0], ("max_texture_dimension_1d", 8193, 8192));

    // Sanity: check_limits is false, and a single failure is enough.
    assert!(!ours.check_limits(&base));
    assert!(!oracle.check_limits(&wgpu_types::Limits::defaults()));
}

#[test]
fn or_better_and_or_worse_match_oracle_for_every_field() {
    macro_rules! one_field {
        ($name:ident, max) => {{
            // Pick a positive anchor so that both a better (larger) and a
            // worse (smaller) maximum value are representable, even when the
            // WebGPU default is 0.
            let default_val = Limits::defaults().$name;
            let anchor = default_val + 1;
            let better_val = anchor + 1;
            let worse_val = anchor - 1;

            let mut start = Limits::defaults();
            start.$name = anchor;
            let mut other_better = Limits::defaults();
            other_better.$name = better_val;
            let mut other_worse = Limits::defaults();
            other_worse.$name = worse_val;

            // or_better_values_from
            let r = start.clone().or_better_values_from(&other_better);
            assert_or_better_match(&start, &other_better, "better(start, other_better)");
            assert_eq!(r.$name, better_val, "{} better(start, other_better)", stringify!($name));

            let r = start.clone().or_better_values_from(&other_worse);
            assert_or_better_match(&start, &other_worse, "better(start, other_worse)");
            assert_eq!(r.$name, anchor, "{} better(start, other_worse)", stringify!($name));

            let r = other_better.clone().or_better_values_from(&start);
            assert_or_better_match(&other_better, &start, "better(other_better, start)");
            assert_eq!(r.$name, better_val, "{} better(other_better, start)", stringify!($name));

            let r = other_worse.clone().or_better_values_from(&start);
            assert_or_better_match(&other_worse, &start, "better(other_worse, start)");
            assert_eq!(r.$name, anchor, "{} better(other_worse, start)", stringify!($name));

            // or_worse_values_from
            let r = start.clone().or_worse_values_from(&other_worse);
            assert_or_worse_match(&start, &other_worse, "worse(start, other_worse)");
            assert_eq!(r.$name, worse_val, "{} worse(start, other_worse)", stringify!($name));

            let r = start.clone().or_worse_values_from(&other_better);
            assert_or_worse_match(&start, &other_better, "worse(start, other_better)");
            assert_eq!(r.$name, anchor, "{} worse(start, other_better)", stringify!($name));

            let r = other_worse.clone().or_worse_values_from(&start);
            assert_or_worse_match(&other_worse, &start, "worse(other_worse, start)");
            assert_eq!(r.$name, worse_val, "{} worse(other_worse, start)", stringify!($name));

            let r = other_better.clone().or_worse_values_from(&start);
            assert_or_worse_match(&other_better, &start, "worse(other_better, start)");
            assert_eq!(r.$name, anchor, "{} worse(other_better, start)", stringify!($name));
        }};
        ($name:ident, min) => {{
            // For minimum (alignment) limits, smaller is better. The default
            // alignment is 256, so both directions are representable.
            let anchor = Limits::defaults().$name;
            let better_val = anchor - 1;
            let worse_val = anchor + 1;

            let mut start = Limits::defaults();
            start.$name = anchor;
            let mut other_better = Limits::defaults();
            other_better.$name = better_val;
            let mut other_worse = Limits::defaults();
            other_worse.$name = worse_val;

            // or_better_values_from
            let r = start.clone().or_better_values_from(&other_better);
            assert_or_better_match(&start, &other_better, "better(start, other_better)");
            assert_eq!(r.$name, better_val, "{} better(start, other_better)", stringify!($name));

            let r = start.clone().or_better_values_from(&other_worse);
            assert_or_better_match(&start, &other_worse, "better(start, other_worse)");
            assert_eq!(r.$name, anchor, "{} better(start, other_worse)", stringify!($name));

            let r = other_better.clone().or_better_values_from(&start);
            assert_or_better_match(&other_better, &start, "better(other_better, start)");
            assert_eq!(r.$name, better_val, "{} better(other_better, start)", stringify!($name));

            let r = other_worse.clone().or_better_values_from(&start);
            assert_or_better_match(&other_worse, &start, "better(other_worse, start)");
            assert_eq!(r.$name, anchor, "{} better(other_worse, start)", stringify!($name));

            // or_worse_values_from
            let r = start.clone().or_worse_values_from(&other_worse);
            assert_or_worse_match(&start, &other_worse, "worse(start, other_worse)");
            assert_eq!(r.$name, worse_val, "{} worse(start, other_worse)", stringify!($name));

            let r = start.clone().or_worse_values_from(&other_better);
            assert_or_worse_match(&start, &other_better, "worse(start, other_better)");
            assert_eq!(r.$name, anchor, "{} worse(start, other_better)", stringify!($name));

            let r = other_worse.clone().or_worse_values_from(&start);
            assert_or_worse_match(&other_worse, &start, "worse(other_worse, start)");
            assert_eq!(r.$name, worse_val, "{} worse(other_worse, start)", stringify!($name));

            let r = other_better.clone().or_worse_values_from(&start);
            assert_or_worse_match(&other_better, &start, "worse(other_better, start)");
            assert_eq!(r.$name, anchor, "{} worse(other_better, start)", stringify!($name));
        }};
    }
    each_limit!(one_field);
}

#[test]
fn or_better_or_worse_full_struct_against_oracle() {
    let base = Limits::defaults();
    let unlimited = Limits::unlimited();
    let webgl2 = Limits::downlevel_webgl2_defaults();
    let downlevel = Limits::downlevel_defaults();

    // Every limit of `unlimited` is better than or equal to the defaults.
    let r = base.clone().or_better_values_from(&unlimited);
    assert_limits_eq(&r, &to_oracle(&unlimited), "base.or_better(unlimited)");
    assert_eq!(r, unlimited);

    // Defaults are worse than `unlimited` in every field, so worse-from
    // unlimited clamps all the way down to the defaults.
    let r = unlimited.clone().or_worse_values_from(&base);
    assert_limits_eq(&r, &to_oracle(&base), "unlimited.or_worse(base)");
    assert_eq!(r, base);

    // WebGL2 defaults are never better than the WebGPU defaults.
    let r = base.clone().or_better_values_from(&webgl2);
    assert_limits_eq(&r, &to_oracle(&base), "base.or_better(webgl2)");
    assert_eq!(r, base);
    let r = base.clone().or_worse_values_from(&webgl2);
    assert_limits_eq(&r, &to_oracle(&webgl2), "base.or_worse(webgl2)");
    assert_eq!(r, webgl2);
    let r = webgl2.clone().or_better_values_from(&base);
    assert_limits_eq(&r, &to_oracle(&base), "webgl2.or_better(base)");
    assert_eq!(r, base);

    // Downlevel defaults sit between WebGPU defaults and WebGL2.
    let r = base.clone().or_worse_values_from(&downlevel);
    assert_limits_eq(&r, &to_oracle(&downlevel), "base.or_worse(downlevel)");
    assert_eq!(r, downlevel);
    let r = downlevel.clone().or_better_values_from(&base);
    assert_limits_eq(&r, &to_oracle(&base), "downlevel.or_better(base)");
    assert_eq!(r, base);
    let r = webgl2.clone().or_better_values_from(&downlevel);
    assert_limits_eq(&r, &to_oracle(&downlevel), "webgl2.or_better(downlevel)");
    assert_eq!(r, downlevel);
    let r = downlevel.clone().or_worse_values_from(&webgl2);
    assert_limits_eq(&r, &to_oracle(&webgl2), "downlevel.or_worse(webgl2)");
    assert_eq!(r, webgl2);

    // `other == self` is a no-op for both operations.
    let r = base.clone().or_better_values_from(&base);
    assert_limits_eq(&r, &to_oracle(&base), "base.or_better(base)");
    assert_eq!(r, base);
    let r = base.clone().or_worse_values_from(&base);
    assert_limits_eq(&r, &to_oracle(&base), "base.or_worse(base)");
    assert_eq!(r, base);
}

/// Apply `zero_native_only` to one start state in both types and check the
/// exact result field-by-field, plus the native-only field set.
fn check_zero_native_only(ours_start: &Limits, oracle_start: &wgpu_types::Limits, label: &str) {
    let mut ours = ours_start.clone();
    let mut oracle = oracle_start.clone();
    ours.zero_native_only();
    oracle.zero_native_only();
    assert_limits_eq(&ours, &oracle, &format!("zero_native_only({})", label));

    macro_rules! check_native_zeroed {
        ($name:ident) => {
            assert_eq!(ours.$name, 0, "{}: {} must be zeroed", label, stringify!($name));
            assert_eq!(oracle.$name, 0);
        };
    }
    each_native_only_field!(check_native_zeroed);

    // Non-native-only fields are untouched.
    assert_eq!(
        ours.max_non_sampler_bindings, ours_start.max_non_sampler_bindings,
        "{}: max_non_sampler_bindings is never zeroed",
        label
    );
    assert_eq!(ours.max_immediate_size, ours_start.max_immediate_size);
    assert_eq!(
        ours.max_texture_dimension_1d,
        ours_start.max_texture_dimension_1d
    );
    assert_eq!(ours.max_buffer_size, ours_start.max_buffer_size);
    assert_eq!(
        ours.min_uniform_buffer_offset_alignment,
        ours_start.min_uniform_buffer_offset_alignment
    );
    assert_eq!(
        ours.min_storage_buffer_offset_alignment,
        ours_start.min_storage_buffer_offset_alignment
    );
    assert_eq!(ours.max_bind_groups, ours_start.max_bind_groups);
    assert_eq!(ours.max_compute_workgroup_size_x, ours_start.max_compute_workgroup_size_x);
    assert_eq!(
        ours.max_vertex_buffer_array_stride,
        ours_start.max_vertex_buffer_array_stride
    );
}

#[test]
fn zero_native_only_matches_oracle_exactly() {
    check_zero_native_only(
        &Limits::unlimited(),
        &to_oracle(&Limits::unlimited()),
        "pinned unlimited",
    );
    check_zero_native_only(
        &Limits::defaults(),
        &wgpu_types::Limits::defaults(),
        "defaults",
    );
    check_zero_native_only(
        &Limits::downlevel_defaults(),
        &wgpu_types::Limits::downlevel_defaults(),
        "downlevel_defaults",
    );
    check_zero_native_only(
        &Limits::downlevel_webgl2_defaults(),
        &wgpu_types::Limits::downlevel_webgl2_defaults(),
        "downlevel_webgl2_defaults",
    );

    // From `unlimited`, only the 24 native-only fields change; each becomes 0.
    let mut ours = Limits::unlimited();
    ours.zero_native_only();
    assert_eq!(ours.max_binding_array_elements_per_shader_stage, 0);
    assert_eq!(
        ours.max_binding_array_acceleration_structure_elements_per_shader_stage,
        0
    );
    assert_eq!(ours.max_binding_array_sampler_elements_per_shader_stage, 0);
    assert_eq!(
        ours.max_buffers_and_acceleration_structures_per_shader_stage,
        0
    );
    assert_eq!(ours.max_multiview_view_count, 0);
    assert_eq!(ours.max_ray_dispatch_count, 0);
    assert_eq!(ours.max_ray_recursion_depth, 0);
    // `zero_native_only` is idempotent.
    let mut again = ours.clone();
    again.zero_native_only();
    assert_eq!(again, ours);
}

#[test]
fn each_limit_macro_covers_exact_upstream_order_and_kinds() {
    let mut names: Vec<&str> = Vec::new();
    let mut minima: Vec<&str> = Vec::new();
    macro_rules! collect {
        ($name:ident, max) => {
            names.push(stringify!($name));
        };
        ($name:ident, min) => {
            names.push(stringify!($name));
            minima.push(stringify!($name));
        };
    }
    each_limit!(collect);
    assert_eq!(names, UPSTREAM_WITH_LIMITS_ORDER);
    assert_eq!(
        minima,
        vec![
            "min_uniform_buffer_offset_alignment",
            "min_storage_buffer_offset_alignment",
        ]
    );
    // 61 fields, all distinct.
    let mut unique = names.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), 61);
    // `UPSTREAM_WITH_LIMITS_ORDER` is also exactly what the oracle reports
    // when every field fails, in `check_limits_with_fail_fn_order_values_and_check_limits_agreement`.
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
