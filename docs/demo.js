/* ==========================================================================
   RattleGPU — offline Validation Lab
   --------------------------------------------------------------------------
   This file has two layers:

   1. A small, dependency-free JavaScript mirror of selected validators from
      the Rust/Rattle crate in ../src/. It covers:
        * texture descriptor validation (13 ordered checks, formats:
          Rgba8Unorm, Rgba8UnormSrgb, Bgra8Unorm, Rg8Unorm, Rgba16Float,
          Bc1RgbaUnorm, Depth24Plus, Depth32Float, Depth24PlusStencil8, NV12);
        * the copy-layout pipeline: validate_texture_buffer_copy (alignment)
          followed by validate_linear_texture_data (layout + bounds);
        * Limits::check_limits over all 61 fields, with the four profile
          presets from src/limits.rs.
      The Rust implementation (and Rattle's verdict over it) is authoritative.
      This mirror exists to make the rules explorable; it is not a proof and
      it is not a re-implementation of all of wgpu.

   2. Progressive-enhancement UI wiring for docs/index.html. Nothing here
      runs unless a DOM exists, so the model can be exercised from Node:

        const model = require('./docs/demo.js');
        model.validateTexture({...});

   No network access, no external libraries, no storage.
   ========================================================================== */

(function () {
  'use strict';

  /* ========================================================================
     1. Constants shared by the models
     ======================================================================== */

  // TextureUsages bits — same values as src/flags.rs. The lab exposes the six
  // classic bits; STORAGE_ATOMIC is intentionally not offered.
  var USAGE = Object.freeze({
    COPY_SRC: 1 << 0,
    COPY_DST: 1 << 1,
    TEXTURE_BINDING: 1 << 2,
    STORAGE_BINDING: 1 << 3,
    RENDER_ATTACHMENT: 1 << 4,
    TRANSIENT_ATTACHMENT: 1 << 5
  });
  var USAGE_ORDER = [
    'COPY_SRC',
    'COPY_DST',
    'TEXTURE_BINDING',
    'STORAGE_BINDING',
    'RENDER_ATTACHMENT',
    'TRANSIENT_ATTACHMENT'
  ];
  var KNOWN_USAGE_MASK =
    USAGE.COPY_SRC |
    USAGE.COPY_DST |
    USAGE.TEXTURE_BINDING |
    USAGE.STORAGE_BINDING |
    USAGE.RENDER_ATTACHMENT |
    USAGE.TRANSIENT_ATTACHMENT;

  // Feature bits used by the lab (same bit positions as src/flags.rs).
  var FEATURE = Object.freeze({
    TEXTURE_COMPRESSION_BC: 1 << 3,
    TEXTURE_FORMAT_NV12: 1 << 7
  });
  // The lab context: BC + NV12 only. No MSAA-array, no 3D-compression feature.
  var LAB_FEATURES = FEATURE.TEXTURE_COMPRESSION_BC | FEATURE.TEXTURE_FORMAT_NV12;

  var BASIC_USAGES = USAGE.COPY_SRC | USAGE.COPY_DST | USAGE.TEXTURE_BINDING;
  var ATTACHMENT_USAGES =
    BASIC_USAGES | USAGE.RENDER_ATTACHMENT | USAGE.TRANSIENT_ATTACHMENT;
  var ALL_CONTENT_USAGES = ATTACHMENT_USAGES | USAGE.STORAGE_BINDING;

  var COPY_BYTES_PER_ROW_ALIGNMENT = 256;

  // WebGPU-guaranteed per-format usage / MSAA table for the lab's formats,
  // mirroring docs/upstream-semantics.md §4 and examples/demo.rs's
  // format_features_for(). `msaa` lists the sample counts the guaranteed
  // baseline property flags support (x4 only, plus MULTISAMPLE_RESOLVE where
  // the arrow was relevant for rendering; only sample counts matter here).
  var FORMAT_META = Object.freeze({
    Rgba8Unorm: Object.freeze({
      blockW: 1, blockH: 1, blockBytes: 4,
      compressed: false, depth: false, stencil: false, planes: 1,
      sizeMultiple: [1, 1],
      allowedUsages: ALL_CONTENT_USAGES,
      msaa: [4],
      requiredFeature: 0,
      requiredFeatureLabel: 'none',
      bcn: false
    }),
    Rgba8UnormSrgb: Object.freeze({
      blockW: 1, blockH: 1, blockBytes: 4,
      compressed: false, depth: false, stencil: false, planes: 1,
      sizeMultiple: [1, 1],
      allowedUsages: ATTACHMENT_USAGES,
      msaa: [4],
      requiredFeature: 0,
      requiredFeatureLabel: 'none',
      bcn: false
    }),
    Bgra8Unorm: Object.freeze({
      blockW: 1, blockH: 1, blockBytes: 4,
      compressed: false, depth: false, stencil: false, planes: 1,
      sizeMultiple: [1, 1],
      allowedUsages: ATTACHMENT_USAGES,
      msaa: [4],
      requiredFeature: 0,
      requiredFeatureLabel: 'none',
      bcn: false
    }),
    Rg8Unorm: Object.freeze({
      blockW: 1, blockH: 1, blockBytes: 2,
      compressed: false, depth: false, stencil: false, planes: 1,
      sizeMultiple: [1, 1],
      allowedUsages: ATTACHMENT_USAGES,
      msaa: [4],
      requiredFeature: 0,
      requiredFeatureLabel: 'none',
      bcn: false
    }),
    Rgba16Float: Object.freeze({
      blockW: 1, blockH: 1, blockBytes: 8,
      compressed: false, depth: false, stencil: false, planes: 1,
      sizeMultiple: [1, 1],
      allowedUsages: ALL_CONTENT_USAGES,
      msaa: [4],
      requiredFeature: 0,
      requiredFeatureLabel: 'none',
      bcn: false
    }),
    Bc1RgbaUnorm: Object.freeze({
      blockW: 4, blockH: 4, blockBytes: 8,
      compressed: true, depth: false, stencil: false, planes: 1,
      sizeMultiple: [4, 4],
      allowedUsages: BASIC_USAGES,
      msaa: [],
      requiredFeature: FEATURE.TEXTURE_COMPRESSION_BC,
      requiredFeatureLabel: 'TEXTURE_COMPRESSION_BC',
      bcn: true
    }),
    Depth24Plus: Object.freeze({
      blockW: 1, blockH: 1, blockBytes: null,
      compressed: false, depth: true, stencil: false, planes: 1,
      sizeMultiple: [1, 1],
      allowedUsages: ATTACHMENT_USAGES,
      msaa: [4],
      requiredFeature: 0,
      requiredFeatureLabel: 'none',
      bcn: false
    }),
    Depth32Float: Object.freeze({
      blockW: 1, blockH: 1, blockBytes: null,
      compressed: false, depth: true, stencil: false, planes: 1,
      sizeMultiple: [1, 1],
      allowedUsages: ATTACHMENT_USAGES,
      msaa: [4],
      requiredFeature: 0,
      requiredFeatureLabel: 'none',
      bcn: false
    }),
    Depth24PlusStencil8: Object.freeze({
      blockW: 1, blockH: 1, blockBytes: null,
      compressed: false, depth: true, stencil: true, planes: 1,
      sizeMultiple: [1, 1],
      allowedUsages: ATTACHMENT_USAGES,
      msaa: [4],
      requiredFeature: 0,
      requiredFeatureLabel: 'none',
      bcn: false
    }),
    NV12: Object.freeze({
      blockW: 1, blockH: 1, blockBytes: null,
      compressed: false, depth: false, stencil: false, planes: 2,
      sizeMultiple: [2, 2],
      allowedUsages: ATTACHMENT_USAGES,
      msaa: [],
      requiredFeature: FEATURE.TEXTURE_FORMAT_NV12,
      requiredFeatureLabel: 'TEXTURE_FORMAT_NV12',
      bcn: false
    })
  });

  var TEXTURE_FORMAT_NAMES = Object.keys(FORMAT_META);
  // Formats whose texel-block layout the copy calculator understands.
  var COPY_FORMAT_NAMES = [
    'Rgba8Unorm',
    'Rgba8UnormSrgb',
    'Rg8Unorm',
    'Rgba16Float',
    'Bc1RgbaUnorm'
  ];

  /* ========================================================================
     2. Limits: all 61 fields in check_limits() order
     ------------------------------------------------------------------------
     These constants were transcribed from src/limits.rs (Limits::defaults,
     downlevel_defaults, downlevel_webgl2_defaults, unlimited). Keep them in
     sync with that file if the Rust field list ever changes.
     ======================================================================== */

  var LIMIT_KEYS = [
    ['max_texture_dimension_1d', 'max'],
    ['max_texture_dimension_2d', 'max'],
    ['max_texture_dimension_3d', 'max'],
    ['max_texture_array_layers', 'max'],
    ['max_bind_groups', 'max'],
    ['max_bind_groups_plus_vertex_buffers', 'max'],
    ['max_bindings_per_bind_group', 'max'],
    ['max_dynamic_uniform_buffers_per_pipeline_layout', 'max'],
    ['max_dynamic_storage_buffers_per_pipeline_layout', 'max'],
    ['max_sampled_textures_per_shader_stage', 'max'],
    ['max_samplers_per_shader_stage', 'max'],
    ['max_storage_buffers_per_shader_stage', 'max'],
    ['max_storage_buffers_in_vertex_stage', 'max'],
    ['max_storage_buffers_in_fragment_stage', 'max'],
    ['max_storage_textures_per_shader_stage', 'max'],
    ['max_storage_textures_in_vertex_stage', 'max'],
    ['max_storage_textures_in_fragment_stage', 'max'],
    ['max_uniform_buffers_per_shader_stage', 'max'],
    ['max_binding_array_elements_per_shader_stage', 'max'],
    ['max_binding_array_acceleration_structure_elements_per_shader_stage', 'max'],
    ['max_binding_array_sampler_elements_per_shader_stage', 'max'],
    ['max_uniform_buffer_binding_size', 'max'],
    ['max_storage_buffer_binding_size', 'max'],
    ['max_vertex_buffers', 'max'],
    ['max_buffer_size', 'max'],
    ['max_vertex_attributes', 'max'],
    ['max_vertex_buffer_array_stride', 'max'],
    ['max_inter_stage_shader_variables', 'max'],
    ['min_uniform_buffer_offset_alignment', 'min'],
    ['min_storage_buffer_offset_alignment', 'min'],
    ['max_color_attachments', 'max'],
    ['max_color_attachment_bytes_per_sample', 'max'],
    ['max_compute_workgroup_storage_size', 'max'],
    ['max_compute_invocations_per_workgroup', 'max'],
    ['max_compute_workgroup_size_x', 'max'],
    ['max_compute_workgroup_size_y', 'max'],
    ['max_compute_workgroup_size_z', 'max'],
    ['max_compute_workgroups_per_dimension', 'max'],
    ['max_immediate_size', 'max'],
    ['max_non_sampler_bindings', 'max'],
    ['max_task_workgroup_total_count', 'max'],
    ['max_task_workgroups_per_dimension', 'max'],
    ['max_mesh_workgroup_total_count', 'max'],
    ['max_mesh_workgroups_per_dimension', 'max'],
    ['max_task_invocations_per_workgroup', 'max'],
    ['max_task_invocations_per_dimension', 'max'],
    ['max_mesh_invocations_per_workgroup', 'max'],
    ['max_mesh_invocations_per_dimension', 'max'],
    ['max_task_payload_size', 'max'],
    ['max_mesh_output_vertices', 'max'],
    ['max_mesh_output_primitives', 'max'],
    ['max_mesh_output_layers', 'max'],
    ['max_mesh_multiview_view_count', 'max'],
    ['max_blas_primitive_count', 'max'],
    ['max_blas_geometry_count', 'max'],
    ['max_tlas_instance_count', 'max'],
    ['max_acceleration_structures_per_shader_stage', 'max'],
    ['max_buffers_and_acceleration_structures_per_shader_stage', 'max'],
    ['max_multiview_view_count', 'max'],
    ['max_ray_dispatch_count', 'max'],
    ['max_ray_recursion_depth', 'max']
  ];

  var LIMIT_DEFAULTS = {
    max_texture_dimension_1d: 8192,
    max_texture_dimension_2d: 8192,
    max_texture_dimension_3d: 2048,
    max_texture_array_layers: 256,
    max_bind_groups: 4,
    max_bind_groups_plus_vertex_buffers: 24,
    max_bindings_per_bind_group: 1000,
    max_dynamic_uniform_buffers_per_pipeline_layout: 8,
    max_dynamic_storage_buffers_per_pipeline_layout: 4,
    max_sampled_textures_per_shader_stage: 16,
    max_samplers_per_shader_stage: 16,
    max_storage_buffers_per_shader_stage: 8,
    max_storage_buffers_in_vertex_stage: 8,
    max_storage_buffers_in_fragment_stage: 8,
    max_storage_textures_per_shader_stage: 4,
    max_storage_textures_in_vertex_stage: 4,
    max_storage_textures_in_fragment_stage: 4,
    max_uniform_buffers_per_shader_stage: 12,
    max_binding_array_elements_per_shader_stage: 0,
    max_binding_array_acceleration_structure_elements_per_shader_stage: 0,
    max_binding_array_sampler_elements_per_shader_stage: 0,
    max_uniform_buffer_binding_size: 65536,
    max_storage_buffer_binding_size: 134217728,
    max_vertex_buffers: 8,
    max_buffer_size: 268435456,
    max_vertex_attributes: 16,
    max_vertex_buffer_array_stride: 2048,
    max_inter_stage_shader_variables: 16,
    min_uniform_buffer_offset_alignment: 256,
    min_storage_buffer_offset_alignment: 256,
    max_color_attachments: 8,
    max_color_attachment_bytes_per_sample: 32,
    max_compute_workgroup_storage_size: 16384,
    max_compute_invocations_per_workgroup: 256,
    max_compute_workgroup_size_x: 256,
    max_compute_workgroup_size_y: 256,
    max_compute_workgroup_size_z: 64,
    max_compute_workgroups_per_dimension: 65535,
    max_immediate_size: 0,
    max_non_sampler_bindings: 1000000,
    max_task_workgroup_total_count: 0,
    max_task_workgroups_per_dimension: 0,
    max_mesh_workgroup_total_count: 0,
    max_mesh_workgroups_per_dimension: 0,
    max_task_invocations_per_workgroup: 0,
    max_task_invocations_per_dimension: 0,
    max_mesh_invocations_per_workgroup: 0,
    max_mesh_invocations_per_dimension: 0,
    max_task_payload_size: 0,
    max_mesh_output_vertices: 0,
    max_mesh_output_primitives: 0,
    max_mesh_output_layers: 0,
    max_mesh_multiview_view_count: 0,
    max_blas_primitive_count: 0,
    max_blas_geometry_count: 0,
    max_tlas_instance_count: 0,
    max_acceleration_structures_per_shader_stage: 0,
    max_buffers_and_acceleration_structures_per_shader_stage: 28,
    max_multiview_view_count: 0,
    max_ray_dispatch_count: 0,
    max_ray_recursion_depth: 0
  };

  var LIMIT_DOWNLEVEL_OVERRIDES = {
    max_texture_dimension_1d: 2048,
    max_texture_dimension_2d: 2048,
    max_texture_dimension_3d: 256,
    max_storage_buffers_per_shader_stage: 4,
    max_storage_buffers_in_vertex_stage: 4,
    max_storage_buffers_in_fragment_stage: 4,
    max_uniform_buffer_binding_size: 16384,
    max_inter_stage_shader_variables: 15,
    max_color_attachments: 4,
    max_compute_workgroup_storage_size: 16352,
    max_buffers_and_acceleration_structures_per_shader_stage: 24
  };

  var LIMIT_WEBGL2_OVERRIDES = {
    max_uniform_buffers_per_shader_stage: 11,
    max_storage_buffers_per_shader_stage: 0,
    max_storage_buffers_in_vertex_stage: 0,
    max_storage_buffers_in_fragment_stage: 0,
    max_storage_textures_per_shader_stage: 0,
    max_storage_textures_in_vertex_stage: 0,
    max_storage_textures_in_fragment_stage: 0,
    max_dynamic_storage_buffers_per_pipeline_layout: 0,
    max_storage_buffer_binding_size: 0,
    max_vertex_buffer_array_stride: 255,
    max_compute_workgroup_storage_size: 0,
    max_compute_invocations_per_workgroup: 0,
    max_compute_workgroup_size_x: 0,
    max_compute_workgroup_size_y: 0,
    max_compute_workgroup_size_z: 0,
    max_compute_workgroups_per_dimension: 0,
    max_inter_stage_shader_variables: 15,
    max_buffers_and_acceleration_structures_per_shader_stage: 19
  };

  function assign(base) {
    var out = {};
    var args = arguments;
    for (var a = 1; a < args.length; a++) {
      var source = args[a];
      if (!source) continue;
      var keys = Object.keys(source);
      for (var k = 0; k < keys.length; k++) {
        out[keys[k]] = source[keys[k]];
      }
    }
    return out;
  }

  function buildUnlimitedProfile() {
    var profile = {};
    for (var i = 0; i < LIMIT_KEYS.length; i++) {
      var name = LIMIT_KEYS[i][0];
      profile[name] = name.indexOf('min_') === 0 ? 32 : 2147483647;
    }
    return profile;
  }

  var LIMIT_PROFILES = Object.freeze({
    defaults: Object.freeze(assign({}, LIMIT_DEFAULTS)),
    downlevel: Object.freeze(assign({}, LIMIT_DEFAULTS, LIMIT_DOWNLEVEL_OVERRIDES)),
    webgl2: Object.freeze(
      assign({}, LIMIT_DEFAULTS, LIMIT_DOWNLEVEL_OVERRIDES, LIMIT_WEBGL2_OVERRIDES)
    ),
    unlimited: Object.freeze(buildUnlimitedProfile())
  });

  var LIMIT_PROFILE_LABELS = Object.freeze({
    defaults: 'WebGPU defaults',
    downlevel: 'Downlevel (GLES 3.1)',
    webgl2: 'WebGL2 downlevel',
    unlimited: 'Unlimited (noop backend)'
  });

  /* ========================================================================
     3. Small helpers
     ======================================================================== */

  function toU32(value) {
    var n = Number(value);
    if (!Number.isFinite(n)) return 0;
    return Math.max(0, Math.min(4294967295, Math.trunc(n)));
  }

  function toSafeU64(value) {
    var n = Number(value);
    if (!Number.isFinite(n)) return 0;
    return Math.max(0, Math.min(Number.MAX_SAFE_INTEGER, Math.trunc(n)));
  }

  function isPowerOfTwo(value) {
    if (!Number.isInteger(value) || value <= 0) return false;
    // Values here are <= 2^32-1; the bitwise test is exact for that range.
    return (value & (value - 1)) === 0;
  }

  function usageNames(bits) {
    var out = [];
    for (var i = 0; i < USAGE_ORDER.length; i++) {
      var name = USAGE_ORDER[i];
      if ((bits & USAGE[name]) !== 0) out.push(name);
    }
    return out;
  }

  function usageText(bits) {
    var names = usageNames(bits);
    return names.length ? names.join(' | ') : 'none';
  }

  // Rust: 32 - max_dim.leading_zeros(); zero extent yields zero.
  function maxMipsFor(width, height, depth, dimension) {
    if (dimension === 'D1') return 1;
    var maxDim =
      dimension === 'D2' ? Math.max(width, height) : Math.max(width, height, depth);
    if (maxDim === 0) return 0;
    // Math.clz32 is defined for the unsigned 32-bit range, as are Rust's u32s.
    return 32 - Math.clz32(maxDim >>> 0);
  }

  function capMips(dimension, width, height, depth) {
    var m = maxMipsFor(width, height, depth, dimension);
    return Math.min(m, 16);
  }

  function defaultViewDimension(dimension, layers) {
    if (dimension === 'D1') return 'D1';
    if (dimension === 'D3') return 'D3';
    return layers === 1 ? 'D2' : 'D2Array';
  }

  function mipChainText(width, height, layers, dimension, maxMips) {
    if (maxMips <= 0) return '—';
    var parts = [];
    var shown = Math.min(maxMips, 5);
    for (var level = 0; level < shown; level++) {
      var factor = Math.pow(2, level);
      var w = Math.max(1, Math.floor(width / factor));
      var h = dimension === 'D1' ? 1 : Math.max(1, Math.floor(height / factor));
      var d =
        dimension === 'D3'
          ? Math.max(1, Math.floor(layers / factor))
          : dimension === 'D2'
            ? layers
            : 1;
      parts.push(dimension === 'D3' ? w + 'x' + h + 'x' + d : w + 'x' + h);
    }
    return parts.join(' → ') + (maxMips > shown ? ' → …' : '');
  }

  function fmtInt(n) {
    return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  }

  function fmtBig(n) {
    return fmtInt(n.toString());
  }

  function errorObject(name, payload, message) {
    return { name: name, payload: payload, message: message };
  }

  /* ========================================================================
     4. Texture descriptor model
     ------------------------------------------------------------------------
     Mirrors validate_texture_descriptor (src/texture.rs) for the lab's
     formats and fixed context:
       · Limits::defaults()
       · all downlevel flags (none are consulted by the checks below)
       · features = TEXTURE_COMPRESSION_BC | TEXTURE_FORMAT_NV12
       · per-format usage/MSAA table in FORMAT_META
       · view_formats = [] and texture_binding_view_dimension = None
     The 13 trace steps follow the numbered comments in src/texture.rs.
     ======================================================================== */

  var TEXTURE_STEPS = [
    'usage non-empty, known bits',
    'extent & sample count within limits',
    'depth / transient require D2',
    'D1 restrictions: compressed, render attachment',
    'compressed: block-aligned size, 3D feature',
    'mip_level_count in 1..=max_mips',
    'width / height size multiple',
    'transient: exact usage, 1 mip, 1 layer',
    'format required features (incl. planes)',
    'multisampled rules',
    'usage allowed for this format',
    'view_formats (none in lab)',
    'texture_binding_view_dimension (none in lab)'
  ];

  function validateTexture(input) {
    input = input || {};
    var formatName = FORMAT_META[input.format] ? input.format : 'Rgba8Unorm';
    var meta = FORMAT_META[formatName];
    var dimension = input.dimension === 'D1' || input.dimension === 'D3' ? input.dimension : 'D2';
    var width = toU32(input.width);
    var height = toU32(input.height);
    var layers = toU32(input.layers);
    var mips = toU32(input.mips);
    var sampleCount = toU32(input.sampleCount);
    var usageBits = (Number(input.usageBits) || 0) >>> 0;

    var maxMips = capMips(dimension, width, height, layers);
    var facts = {
      format: formatName,
      dimension: dimension,
      maxMips: maxMips,
      blockW: meta.blockW,
      blockH: meta.blockH,
      blockBytes: meta.blockBytes,
      allowedUsages: usageNames(meta.allowedUsages),
      requiredFeature: meta.requiredFeatureLabel,
      defaultViewDimension: defaultViewDimension(dimension, layers),
      mipChain: mipChainText(width, height, layers, dimension, maxMips)
    };

    var trace = [];

    function pass(step, note) {
      trace.push({ step: step, status: 'pass', title: TEXTURE_STEPS[step - 1], note: note || '' });
    }
    function reject(step, name, payload, message) {
      trace.push({ step: step, status: 'fail', title: TEXTURE_STEPS[step - 1], note: message });
      for (var s = step + 1; s <= TEXTURE_STEPS.length; s++) {
        trace.push({ step: s, status: 'skip', title: TEXTURE_STEPS[s - 1], note: 'not reached' });
      }
      return {
        verdict: 'reject',
        error: errorObject(name, payload, message),
        trace: trace,
        facts: facts
      };
    }

    // 1. Usage must be non-empty and contain only known bits.
    if (usageBits === 0) {
      return reject(1, 'InvalidUsage', 'InvalidUsage(0)', 'usage is empty: at least one usage flag is required');
    }
    if ((usageBits & ~KNOWN_USAGE_MASK) !== 0) {
      return reject(
        1,
        'InvalidUsage',
        'InvalidUsage(unknown bits: ' + (usageBits & ~KNOWN_USAGE_MASK) + ')',
        'usage contains bits outside the known TextureUsages set'
      );
    }
    pass(1, usageText(usageBits));

    // 2. Dimension extents and sample count.
    var extentLimits;
    var sampleLimit;
    if (dimension === 'D1') {
      extentLimits = [8192, 1, 1];
      sampleLimit = 1;
    } else if (dimension === 'D2') {
      extentLimits = [8192, 8192, 256];
      sampleLimit = 32;
    } else {
      extentLimits = [2048, 2048, 2048];
      sampleLimit = 1;
    }
    var values = [width, height, layers];
    var axes = ['X', 'Y', 'Z'];
    var axisLabels = ['width', 'height', 'depth_or_array_layers'];
    for (var axis = 0; axis < 3; axis++) {
      if (values[axis] === 0) {
        return reject(
          2,
          'InvalidDimension',
          'Zero(' + axes[axis] + ')',
          axisLabels[axis] + ' is 0; zero-sized extents are rejected on axis ' + axes[axis]
        );
      }
      if (values[axis] > extentLimits[axis]) {
        return reject(
          2,
          'InvalidDimension',
          'LimitExceeded { dim: ' + axes[axis] + ', given: ' + values[axis] + ', limit: ' + extentLimits[axis] + ' }',
          axisLabels[axis] + ' ' + values[axis] + ' exceeds the ' + dimension + ' limit ' + extentLimits[axis]
        );
      }
    }
    if (sampleCount === 0 || sampleCount > sampleLimit || !isPowerOfTwo(sampleCount)) {
      return reject(
        2,
        'InvalidDimension',
        'InvalidSampleCount(' + sampleCount + ')',
        'sample_count ' + sampleCount + ' is invalid for ' + dimension +
          ': it must be a non-zero power of two and at most ' + sampleLimit
      );
    }
    pass(2, width + 'x' + height + 'x' + layers + '; sample_count ' + sampleCount + ' <= ' + sampleLimit);

    // 3. Depth/stencil and transient attachments require D2.
    if (dimension !== 'D2') {
      if (meta.depth) {
        return reject(
          3,
          'InvalidDepthDimension',
          'InvalidDepthDimension(' + dimension + ', ' + formatName + ')',
          formatName + ' is a depth/stencil format and requires D2, not ' + dimension
        );
      }
      if ((usageBits & USAGE.TRANSIENT_ATTACHMENT) !== 0) {
        return reject(
          3,
          'InvalidDimensionUsages',
          'InvalidDimensionUsages(TRANSIENT_ATTACHMENT, ' + dimension + ')',
          'transient attachments require D2, not ' + dimension
        );
      }
      pass(3, dimension + ': no depth or transient dimension conflict');
    } else {
      pass(3, 'D2: depth/stencil and transient attachments allowed');
    }

    // 4. D1 cannot be compressed and cannot be a render attachment.
    if (dimension === 'D1') {
      if (meta.compressed) {
        return reject(
          4,
          'InvalidCompressedDimension',
          'InvalidCompressedDimension(D1, ' + formatName + ')',
          'compressed format ' + formatName + ' requires D2 or D3, not D1'
        );
      }
      if ((usageBits & USAGE.RENDER_ATTACHMENT) !== 0) {
        return reject(
          4,
          'InvalidDimensionUsages',
          'InvalidDimensionUsages(RENDER_ATTACHMENT, D1)',
          'D1 textures cannot be used as render attachments'
        );
      }
      pass(4, 'D1: not compressed, no RENDER_ATTACHMENT usage');
    } else {
      pass(4, dimension + ': compressed formats and render attachments are allowed');
    }

    // 5. Compressed formats: block-aligned extents; 3D needs a sliced feature.
    if (meta.compressed) {
      if (width % meta.blockW !== 0) {
        return reject(
          5,
          'InvalidDimension',
          'NotMultipleOfBlockWidth { width: ' + width + ', block_width: ' + meta.blockW + ', format: ' + formatName + ' }',
          'width ' + width + ' is not a multiple of the ' + formatName + ' block width ' + meta.blockW
        );
      }
      if (height % meta.blockH !== 0) {
        return reject(
          5,
          'InvalidDimension',
          'NotMultipleOfBlockHeight { height: ' + height + ', block_height: ' + meta.blockH + ', format: ' + formatName + ' }',
          'height ' + height + ' is not a multiple of the ' + formatName + ' block height ' + meta.blockH
        );
      }
      if (dimension === 'D3' && meta.bcn) {
        // Rust checks the missing sliced-3D feature *after* block alignment.
        return reject(
          5,
          'MissingFeatures',
          'MissingFeatures(' + formatName + ', TEXTURE_COMPRESSION_BC_SLICED_3D)',
          '3D ' + formatName + ' textures require TEXTURE_COMPRESSION_BC_SLICED_3D, which the lab does not enable'
        );
      }
      pass(5, width + 'x' + height + ' is block-aligned (' + meta.blockW + 'x' + meta.blockH + ' texel blocks)');
    } else {
      pass(5, 'format is not compressed');
    }

    // 6. Mip count, capped at 16 by the backends.
    if (mips === 0 || mips > maxMips) {
      return reject(
        6,
        'InvalidMipLevelCount',
        'InvalidMipLevelCount { requested: ' + mips + ', maximum: ' + maxMips + ' }',
        'mip_level_count ' + mips + ' is outside the allowed range 1..=' + maxMips + ' for this extent'
      );
    }
    pass(6, mips + ' mip level(s); max for this extent is ' + maxMips);

    // 7. Width/height multiple requirement. Multi-planar formats shift the
    //    requirement up by (mip_level_count - 1).
    var multipleW = meta.sizeMultiple[0];
    var multipleH = meta.sizeMultiple[1];
    if (meta.planes > 1) {
      var shift = Math.max(0, mips - 1);
      multipleW = multipleW * Math.pow(2, shift);
      multipleH = multipleH * Math.pow(2, shift);
    }
    if (width % multipleW !== 0) {
      return reject(
        7,
        'InvalidDimension',
        'WidthNotMultipleOf { width: ' + width + ', multiple: ' + multipleW + ', format: ' + formatName + ' }',
        'width ' + width + ' is not a multiple of ' + multipleW +
          (meta.planes > 1 ? ' (multi-planar requirement 2 << (mip_level_count - 1))' : '')
      );
    }
    if (height % multipleH !== 0) {
      return reject(
        7,
        'InvalidDimension',
        'HeightNotMultipleOf { height: ' + height + ', multiple: ' + multipleH + ', format: ' + formatName + ' }',
        'height ' + height + ' is not a multiple of ' + multipleH +
          (meta.planes > 1 ? ' (multi-planar requirement 2 << (mip_level_count - 1))' : '')
      );
    }
    pass(
      7,
      multipleW === 1 && multipleH === 1
        ? 'no size-multiple requirement'
        : width + 'x' + height + ' is a multiple of ' + multipleW + 'x' + multipleH
    );

    // 8. Transient attachment: exact usage, one mip, one layer.
    if ((usageBits & USAGE.TRANSIENT_ATTACHMENT) !== 0) {
      var transientUsage = USAGE.TRANSIENT_ATTACHMENT | USAGE.RENDER_ATTACHMENT;
      if (usageBits !== transientUsage) {
        return reject(
          8,
          'InvalidTransientTextureUsage',
          'InvalidTransientTextureUsage(' + usageText(usageBits) + ')',
          'transient textures need exactly TRANSIENT_ATTACHMENT | RENDER_ATTACHMENT; got ' + usageText(usageBits)
        );
      }
      if (mips !== 1) {
        return reject(
          8,
          'InvalidTransientTextureMipLevelCount',
          'InvalidTransientTextureMipLevelCount(' + mips + ')',
          'transient textures must have exactly one mip level; got ' + mips
        );
      }
      if (layers !== 1) {
        return reject(
          8,
          'InvalidTransientTextureLayerCount',
          'InvalidTransientTextureLayerCount(' + layers + ')',
          'transient textures must have exactly one layer; got ' + layers
        );
      }
      pass(8, 'exact transient usage, 1 mip, 1 layer');
    } else {
      pass(8, 'not a transient attachment');
    }

    // 9. Required features for the format (and each plane's format).
    if (meta.requiredFeature !== 0 && (LAB_FEATURES & meta.requiredFeature) === 0) {
      return reject(
        9,
        'MissingFeatures',
        'MissingFeatures(' + formatName + ', ' + meta.requiredFeatureLabel + ')',
        formatName + ' requires ' + meta.requiredFeatureLabel + ', which is not enabled in the lab context'
      );
    }
    pass(9, meta.requiredFeature === 0 ? 'format has no required feature' : meta.requiredFeatureLabel + ' is enabled');

    // 10. Multisampled rules, in upstream order.
    if (sampleCount > 1) {
      if (mips !== 1) {
        return reject(
          10,
          'InvalidMipLevelCount',
          'InvalidMipLevelCount { requested: ' + mips + ', maximum: 1 }',
          'multisampled textures must have exactly one mip level; got ' + mips
        );
      }
      if (layers !== 1) {
        return reject(
          10,
          'InvalidDimension',
          'MultisampledDepthOrArrayLayer(' + layers + ')',
          'multisampled textures cannot have ' + layers + ' array layers (MULTISAMPLE_ARRAY is not enabled)'
        );
      }
      if ((usageBits & USAGE.STORAGE_BINDING) !== 0) {
        return reject(
          10,
          'InvalidMultisampledStorageBinding',
          'InvalidMultisampledStorageBinding',
          'multisampled textures cannot be used as storage bindings'
        );
      }
      if ((usageBits & USAGE.RENDER_ATTACHMENT) === 0) {
        return reject(
          10,
          'MultisampledNotRenderAttachment',
          'MultisampledNotRenderAttachment',
          'multisampled textures must have RENDER_ATTACHMENT usage'
        );
      }
      if (meta.msaa.length === 0) {
        return reject(
          10,
          'InvalidMultisampledFormat',
          'InvalidMultisampledFormat(' + formatName + ')',
          formatName + ' has no MSAA property flags, so it cannot be multisampled'
        );
      }
      if (meta.msaa.indexOf(sampleCount) === -1) {
        return reject(
          10,
          'InvalidSampleCount',
          'InvalidSampleCount(' + sampleCount + ', ' + formatName + ')',
          'guaranteed baseline MSAA flags for ' + formatName + ' support only sample_count 1 and 4; got ' + sampleCount
        );
      }
      pass(10, 'sample_count ' + sampleCount + ' is supported for ' + formatName);
    } else {
      pass(10, 'sample_count 1: no multisample restrictions');
    }

    // 11. Usage allowed by the supplied format-feature table.
    var missingUsages = usageBits & ~meta.allowedUsages;
    if (missingUsages !== 0) {
      return reject(
        11,
        'InvalidFormatUsages',
        'InvalidFormatUsages(' + usageText(missingUsages) + ', ' + formatName + ')',
        formatName + ' does not allow ' + usageText(missingUsages) + '; allowed: ' + usageText(meta.allowedUsages)
      );
    }
    pass(11, 'usage ' + usageText(usageBits) + ' is allowed for ' + formatName);

    // 12/13. Not exposed by the lab; the descriptor has no view_formats and
    //        texture_binding_view_dimension = None.
    pass(12, 'view_formats = [] (not exposed by the lab)');
    pass(13, 'texture_binding_view_dimension = None (not exposed by the lab)');

    return { verdict: 'accept', error: null, trace: trace, facts: facts };
  }

  /* ========================================================================
     5. Copy-layout model
     ------------------------------------------------------------------------
     Pipeline order matches the wgpu-core call order documented in
     docs/upstream-semantics.md §9.4:

       1. validate_texture_buffer_copy  — aspect, block size, offset and
          bytes_per_row alignment (src/copy.rs);
       2. validate_linear_texture_data   — get_buffer_texture_copy_info then
          block extents, "must be specified" rules and buffer bounds.

     Lab context: aspect = All, sample_count = 1, aligned = true, and only the
     UNRESTRICTED_BYTES_PER_ROW feature is switchable. Arithmetic is done in
     BigInt so the checked-u64 behaviour is mirrored exactly for the
     calculator's inputs. `fields` values are BigInt; the UI formats them with
     fmtBig(). The copy calculator does not model texture creation (e.g. BC1
     still needs TEXTURE_COMPRESSION_BC to create the texture).
     ======================================================================== */

  var U64_MAX = (1n << 64n) - 1n;
  var COPY_ALIGNMENT = 256n;

  var COPY_STEPS = [
    'validate_texture_buffer_copy — aspect, block size, offset & BPR alignment',
    'get_buffer_texture_copy_info — checked u64 arithmetic',
    'validate_linear_texture_data — block extents, required BPR/RPI, buffer bounds'
  ];

  function mulU64(a, b) {
    var product = a * b;
    return product > U64_MAX ? null : product;
  }

  function addU64(a, b) {
    var sum = a + b;
    return sum > U64_MAX ? null : sum;
  }

  function ceilDiv(a, b) {
    return (a + b - 1n) / b;
  }

  // Raw `get_buffer_texture_copy_info` arithmetic. Returns {ok:true, fields}
  // or {ok:false, error}. It performs the same checks, in the same order, as
  // the Rust method; it does *not* perform the alignment checks (step 1).
  function computeCopyInfo(formatName, meta, width, height, depth, bpr, rpi) {
    var bw = BigInt(meta.blockW);
    var bh = BigInt(meta.blockH);
    var bsz = BigInt(meta.blockBytes);

    var widthBlocks = ceilDiv(width, bw);
    var heightBlocks = ceilDiv(height, bh);
    var rowDense = widthBlocks * bsz; // cannot overflow u64 for u32 inputs

    var rowStride;
    if (bpr !== null) {
      if (bpr < rowDense) {
        return {
          ok: false,
          error: errorObject(
            'InvalidBytesPerRow',
            'InvalidBytesPerRow',
            'bytes_per_row ' + bpr + ' is smaller than row_bytes_dense ' + rowDense +
              ' (width_blocks ' + widthBlocks + ' x block size ' + bsz + ')'
          )
        };
      }
      rowStride = bpr;
    } else {
      rowStride = rowDense;
    }

    var imageRowsDense = heightBlocks;
    var imageStrideRows;
    if (rpi !== null) {
      if (rpi < imageRowsDense) {
        return {
          ok: false,
          error: errorObject(
            'InvalidRowsPerImage',
            'InvalidRowsPerImage',
            'rows_per_image ' + rpi + ' is smaller than image_rows_dense ' + imageRowsDense
          )
        };
      }
      imageStrideRows = rpi;
    } else {
      imageStrideRows = imageRowsDense;
    }

    var imageBytesDense = 0n;
    if (imageRowsDense !== 0n) {
      var rowsMinusOne = imageRowsDense - 1n;
      var rowsTimesStride = mulU64(rowsMinusOne, rowStride);
      if (rowsTimesStride === null) {
        return {
          ok: false,
          error: errorObject('SizeOverflow', 'ImageBytesOverflow(false)', 'image byte size overflows u64 (row multiplication)')
        };
      }
      imageBytesDense = addU64(rowsTimesStride, rowDense);
      if (imageBytesDense === null) {
        return {
          ok: false,
          error: errorObject('SizeOverflow', 'ImageBytesOverflow(true)', 'image byte size overflows u64 (row addition)')
        };
      }
    }

    var imageStrideBytes = mulU64(rowStride, imageStrideRows);
    if (imageStrideBytes === null) {
      return {
        ok: false,
        error: errorObject('SizeOverflow', 'ImageStrideOverflow', 'image_stride_bytes = row_stride * image_stride_rows overflows u64')
      };
    }

    var bytesInCopy;
    if (depth <= 1n) {
      bytesInCopy = depth * imageBytesDense;
    } else {
      var extra = mulU64(depth - 1n, imageStrideBytes);
      if (extra === null) {
        return {
          ok: false,
          error: errorObject('SizeOverflow', 'ArraySizeOverflow(false)', 'bytes_in_copy overflows u64 (extra-layer multiplication)')
        };
      }
      bytesInCopy = addU64(extra, imageBytesDense);
      if (bytesInCopy === null) {
        return {
          ok: false,
          error: errorObject('SizeOverflow', 'ArraySizeOverflow(true)', 'bytes_in_copy overflows u64 (extra-layer addition)')
        };
      }
    }

    var requiresMultipleRows = depth > 1n || heightBlocks > 1n;
    var requiresMultipleImages = depth > 1n;
    var contiguous =
      (rowStride === rowDense || !requiresMultipleRows) &&
      (imageStrideBytes === imageBytesDense || !requiresMultipleImages);

    return {
      ok: true,
      fields: {
        widthBlocks: widthBlocks,
        heightBlocks: heightBlocks,
        rowDense: rowDense,
        rowStride: rowStride,
        imageRowsDense: imageRowsDense,
        imageStrideRows: imageStrideRows,
        imageBytesDense: imageBytesDense,
        imageStrideBytes: imageStrideBytes,
        bytesInCopy: bytesInCopy,
        contiguous: contiguous,
        requiresMultipleRows: requiresMultipleRows,
        requiresMultipleImages: requiresMultipleImages
      }
    };
  }

  function calcCopyLayout(input) {
    input = input || {};
    var formatName = COPY_FORMAT_NAMES.indexOf(input.format) !== -1 ? input.format : 'Rgba8Unorm';
    var meta = FORMAT_META[formatName];

    var width = BigInt(toU32(input.width));
    var height = BigInt(toU32(input.height));
    var depth = BigInt(toU32(input.depth));
    var offset = BigInt(toSafeU64(input.offset));
    var bufferSize = BigInt(toSafeU64(input.bufferSize));
    var bpr = input.bytesPerRow === null || input.bytesPerRow === undefined || input.bytesPerRow === ''
      ? null
      : BigInt(toU32(input.bytesPerRow));
    var rpi = input.rowsPerImage === null || input.rowsPerImage === undefined || input.rowsPerImage === ''
      ? null
      : BigInt(toU32(input.rowsPerImage));
    var unrestricted = !!input.unrestricted;
    var bsz = BigInt(meta.blockBytes);

    var raw = computeCopyInfo(formatName, meta, width, height, depth, bpr, rpi);
    var trace = [];

    function pass(step, note) {
      trace.push({ step: step, status: 'pass', title: COPY_STEPS[step - 1], note: note || '' });
    }
    function rejectAt(step, error, fields, provisional) {
      trace.push({ step: step, status: 'fail', title: COPY_STEPS[step - 1], note: error.message });
      for (var s = step + 1; s <= COPY_STEPS.length; s++) {
        trace.push({ step: s, status: 'skip', title: COPY_STEPS[s - 1], note: 'not reached' });
      }
      return {
        verdict: 'reject',
        error: error,
        trace: trace,
        fields: fields || null,
        provisional: !!provisional
      };
    }

    // Step 1: validate_texture_buffer_copy. Aspect All is a single aspect for
    // every copy format above, sample_count is 1, so only alignment applies.
    if (offset % bsz !== 0n) {
      return rejectAt(
        1,
        errorObject(
          'UnalignedBufferOffset',
          'UnalignedBufferOffset(' + offset + ')',
          'offset ' + offset + ' is not a multiple of the ' + bsz + '-byte texel-block alignment for ' + formatName
        ),
        raw.ok ? raw.fields : null,
        true
      );
    }
    if (bpr !== null) {
      var rowAlignment = unrestricted ? bsz : COPY_ALIGNMENT;
      if (bpr % rowAlignment !== 0n) {
        return rejectAt(
          1,
          errorObject(
            'UnalignedBytesPerRow',
            'UnalignedBytesPerRow { bytes_per_row: ' + bpr + ', alignment: ' + rowAlignment + ' }',
            'bytes_per_row ' + bpr + ' is not a multiple of ' + rowAlignment +
              (unrestricted
                ? ' (texel-block size; UNRESTRICTED_BYTES_PER_ROW is on)'
                : ' (COPY_BYTES_PER_ROW_ALIGNMENT; turn on UNRESTRICTED_BYTES_PER_ROW to relax to the texel-block size)')
          ),
          raw.ok ? raw.fields : null,
          true
        );
      }
    }
    pass(
      1,
      'offset aligned to ' + bsz + ' B' +
        (bpr === null ? '; bytes_per_row not supplied' : '; bytes_per_row aligned to ' + (unrestricted ? bsz : COPY_ALIGNMENT) + ' B')
    );

    // Step 2: get_buffer_texture_copy_info. A failure here is reported as the
    // matching TransferError variant (InvalidBytesPerRow, InvalidRowsPerImage,
    // SizeOverflow), exactly as validate_linear_texture_data maps it.
    if (!raw.ok) {
      return rejectAt(2, raw.error, null, false);
    }
    var fields = raw.fields;
    pass(
      2,
      'wide ' + fields.widthBlocks + ' blocks, high ' + fields.heightBlocks + ' blocks; row_bytes_dense ' +
        fmtBig(fields.rowDense) + '; image_stride_bytes ' + fmtBig(fields.imageStrideBytes)
    );

    // Step 3: validate_linear_texture_data.
    if (width % BigInt(meta.blockW) !== 0n) {
      return rejectAt(
        3,
        errorObject(
          'UnalignedCopyWidth',
          'UnalignedCopyWidth',
          'copy width ' + width + ' is not a multiple of the ' + meta.blockW + '-texel block width (' + formatName + ')'
        ),
        fields,
        false
      );
    }
    if (height % BigInt(meta.blockH) !== 0n) {
      return rejectAt(
        3,
        errorObject(
          'UnalignedCopyHeight',
          'UnalignedCopyHeight',
          'copy height ' + height + ' is not a multiple of the ' + meta.blockH + '-texel block height (' + formatName + ')'
        ),
        fields,
        false
      );
    }
    if (bpr === null && fields.requiresMultipleRows) {
      return rejectAt(
        3,
        errorObject(
          'UnspecifiedBytesPerRow',
          'UnspecifiedBytesPerRow',
          'this copy spans multiple rows (height_blocks ' + fields.heightBlocks +
            '), so bytes_per_row must be specified; it may only be blank for a single-row copy'
        ),
        fields,
        false
      );
    }
    if (rpi === null && fields.requiresMultipleImages) {
      return rejectAt(
        3,
        errorObject(
          'UnspecifiedRowsPerImage',
          'UnspecifiedRowsPerImage',
          'this copy spans ' + depth + ' images, so rows_per_image must be specified'
        ),
        fields,
        false
      );
    }
    if (offset > bufferSize) {
      return rejectAt(
        3,
        errorObject(
          'BufferStartOffsetOverrun',
          'BufferStartOffsetOverrun { start_offset: ' + offset + ', buffer_size: ' + bufferSize + ', side: Dst }',
          'buffer offset ' + offset + ' starts past the end of a ' + bufferSize + '-byte buffer'
        ),
        fields,
        false
      );
    }
    if (fields.bytesInCopy > bufferSize - offset) {
      return rejectAt(
        3,
        errorObject(
          'BufferEndOffsetOverrun',
          'BufferEndOffsetOverrun { start_offset: ' + offset + ', size: ' + fields.bytesInCopy +
            ', buffer_size: ' + bufferSize + ', side: Dst }',
          'copy needs ' + fields.bytesInCopy + ' bytes at offset ' + offset + ', ending at ' +
            (offset + fields.bytesInCopy) + ', but buffer_size is ' + bufferSize
        ),
        fields,
        false
      );
    }
    pass(
      3,
      'block extents, BPR/RPI requirements and buffer bounds pass; contiguous ' + (fields.contiguous ? 'true' : 'false')
    );

    return {
      verdict: 'accept',
      error: null,
      trace: trace,
      fields: fields,
      provisional: false
    };
  }

  /* ========================================================================
     6. Limits check model
     ------------------------------------------------------------------------
     Mirrors Limits::check_limits exactly: every maximum limit must be <= the
     allowed value and both alignment minimums must be >= the allowed value.
     Rust short-circuits at the first failure; this model collects every
     violation in the same field order, so the first item is the one Rust
     would report first.
     ======================================================================== */

  function checkLimits(required, allowed) {
    var violations = [];
    for (var i = 0; i < LIMIT_KEYS.length; i++) {
      var field = LIMIT_KEYS[i][0];
      var kind = LIMIT_KEYS[i][1];
      var req = Number(required[field]);
      var allow = Number(allowed[field]);
      var bad = kind === 'max' ? req > allow : req < allow;
      if (bad) {
        violations.push({ field: field, kind: kind, required: req, allowed: allow });
      }
    }
    var checked = LIMIT_KEYS.length;
    if (violations.length === 0) {
      return { verdict: 'accept', error: null, violations: violations, checked: checked, first: null };
    }
    var first = violations[0];
    var relation = first.kind === 'max' ? '>' : '<';
    var firstText =
      first.field + ': required ' + fmtInt(first.required) + ' ' + relation +
      ' allowed ' + fmtInt(first.allowed);
    return {
      verdict: 'reject',
      error: errorObject(
        'LimitExceeded',
        'check_limits() = false · first: ' + firstText,
        violations.length + ' of ' + checked + ' limits are out of bounds. First violation: ' + firstText
      ),
      violations: violations,
      checked: checked,
      first: first
    };
  }

  /* ========================================================================
     7. Presets (shared with the UI and usable from the Node self-test)
     ======================================================================== */

  function usageBitsFrom(list) {
    var bits = 0;
    for (var i = 0; i < list.length; i++) {
      if (USAGE[list[i]]) bits |= USAGE[list[i]];
    }
    return bits >>> 0;
  }

  var TEXTURE_PRESETS = Object.freeze({
    'valid-rgba8': Object.freeze({
      label: 'valid RGBA8 texture',
      state: Object.freeze({
        format: 'Rgba8Unorm', dimension: 'D2', width: 64, height: 64, layers: 1,
        mips: 7, sampleCount: 1,
        usage: Object.freeze(['RENDER_ATTACHMENT', 'TEXTURE_BINDING', 'COPY_DST'])
      })
    }),
    'bc1-bad-width': Object.freeze({
      label: 'compressed BC1 bad width',
      state: Object.freeze({
        format: 'Bc1RgbaUnorm', dimension: 'D2', width: 63, height: 64, layers: 1,
        mips: 1, sampleCount: 1,
        usage: Object.freeze(['TEXTURE_BINDING', 'COPY_DST'])
      })
    }),
    'depth-d1': Object.freeze({
      label: 'depth D1 invalid',
      state: Object.freeze({
        format: 'Depth24Plus', dimension: 'D1', width: 64, height: 1, layers: 1,
        mips: 1, sampleCount: 1,
        usage: Object.freeze(['RENDER_ATTACHMENT', 'TEXTURE_BINDING'])
      })
    }),
    'transient-misconfigured': Object.freeze({
      label: 'transient misconfigured',
      state: Object.freeze({
        format: 'Rgba8Unorm', dimension: 'D2', width: 64, height: 64, layers: 1,
        mips: 1, sampleCount: 1,
        usage: Object.freeze(['TRANSIENT_ATTACHMENT'])
      })
    }),
    'nv12-valid': Object.freeze({
      label: 'valid NV12, 2 mips',
      state: Object.freeze({
        format: 'NV12', dimension: 'D2', width: 64, height: 64, layers: 1,
        mips: 2, sampleCount: 1,
        usage: Object.freeze(['TEXTURE_BINDING', 'COPY_DST'])
      })
    }),
    'bc1-render-target': Object.freeze({
      label: 'BC1 as render target',
      state: Object.freeze({
        format: 'Bc1RgbaUnorm', dimension: 'D2', width: 64, height: 64, layers: 1,
        mips: 1, sampleCount: 1,
        usage: Object.freeze(['RENDER_ATTACHMENT', 'TEXTURE_BINDING'])
      })
    })
  });

  var COPY_PRESETS = Object.freeze({
    'valid-copy': Object.freeze({
      label: 'valid copy layout',
      state: Object.freeze({
        format: 'Rgba8Unorm', width: 64, height: 8, depth: 1,
        bytesPerRow: 256, rowsPerImage: 8, offset: 0, bufferSize: 2048, unrestricted: false
      })
    }),
    'unaligned-bpr': Object.freeze({
      label: 'unaligned bytes-per-row',
      state: Object.freeze({
        format: 'Rgba8Unorm', width: 64, height: 8, depth: 1,
        bytesPerRow: 260, rowsPerImage: 8, offset: 0, bufferSize: 4096, unrestricted: false
      })
    }),
    'missing-bpr': Object.freeze({
      label: 'missing bytes_per_row',
      state: Object.freeze({
        format: 'Rgba8Unorm', width: 64, height: 8, depth: 1,
        bytesPerRow: null, rowsPerImage: null, offset: 0, bufferSize: 4096, unrestricted: false
      })
    }),
    'overrun': Object.freeze({
      label: 'buffer end overrun',
      state: Object.freeze({
        format: 'Rgba8Unorm', width: 64, height: 8, depth: 1,
        bytesPerRow: 256, rowsPerImage: 8, offset: 256, bufferSize: 2048, unrestricted: false
      })
    }),
    'bc1-unaligned-width': Object.freeze({
      label: 'BC1 unaligned width',
      state: Object.freeze({
        format: 'Bc1RgbaUnorm', width: 6, height: 8, depth: 1,
        bytesPerRow: 256, rowsPerImage: 8, offset: 0, bufferSize: 4096, unrestricted: false
      })
    }),
    'feature-relaxed': Object.freeze({
      label: 'feature-relaxed row stride',
      state: Object.freeze({
        format: 'Rgba8Unorm', width: 4, height: 4, depth: 1,
        bytesPerRow: 20, rowsPerImage: 4, offset: 0, bufferSize: 4096, unrestricted: true
      })
    }),
    'offset-unaligned': Object.freeze({
      label: 'offset not block-aligned',
      state: Object.freeze({
        format: 'Rgba16Float', width: 8, height: 4, depth: 1,
        bytesPerRow: 256, rowsPerImage: 4, offset: 4, bufferSize: 4096, unrestricted: false
      })
    })
  });

  var LIMITS_PRESETS = Object.freeze({
    'webgl2-fits': Object.freeze({
      label: 'WebGL2 fits WebGPU defaults',
      state: Object.freeze({ required: 'webgl2', allowed: 'defaults', overrideField: '', overrideValue: '' })
    }),
    'defaults-vs-webgl2': Object.freeze({
      label: 'WebGPU defaults vs WebGL2',
      state: Object.freeze({ required: 'defaults', allowed: 'webgl2', overrideField: '', overrideValue: '' })
    }),
    'require-16k': Object.freeze({
      label: 'require 16K 2D texture',
      state: Object.freeze({
        required: 'defaults', allowed: 'defaults',
        overrideField: 'max_texture_dimension_2d', overrideValue: 16384
      })
    }),
    'tight-alignment': Object.freeze({
      label: 'require 64-byte alignment',
      state: Object.freeze({
        required: 'defaults', allowed: 'defaults',
        overrideField: 'min_uniform_buffer_offset_alignment', overrideValue: 64
      })
    }),
    'unlimited-adapter': Object.freeze({
      label: 'unlimited adapter',
      state: Object.freeze({ required: 'defaults', allowed: 'unlimited', overrideField: '', overrideValue: '' })
    })
  });

  // Resolve a limits-tab state to {required, allowed, override} where the
  // override (when present) replaces one field of the required profile.
  function resolveLimitsState(state) {
    state = state || {};
    var requiredName = LIMIT_PROFILES[state.required] ? state.required : 'webgl2';
    var allowedName = LIMIT_PROFILES[state.allowed] ? state.allowed : 'defaults';
    var required = assign({}, LIMIT_PROFILES[requiredName]);
    var allowed = assign({}, LIMIT_PROFILES[allowedName]);
    var overrideField = state.overrideField || '';
    var hasOverride = false;
    var hasOverrideValue =
      state.overrideValue !== '' && state.overrideValue !== null && state.overrideValue !== undefined;
    if (overrideField && LIMIT_DEFAULTS.hasOwnProperty(overrideField) && hasOverrideValue) {
      var value = Number(state.overrideValue);
      if (Number.isFinite(value)) {
        value = Math.max(0, Math.min(2147483647, Math.trunc(value)));
        required[overrideField] = value;
        hasOverride = true;
      }
    }
    return {
      requiredName: requiredName,
      allowedName: allowedName,
      required: required,
      allowed: allowed,
      override: hasOverride ? { field: overrideField, value: required[overrideField] } : null
    };
  }

  function runTexturePreset(name) {
    var preset = TEXTURE_PRESETS[name] || TEXTURE_PRESETS['valid-rgba8'];
    var s = preset.state;
    return validateTexture({
      format: s.format,
      dimension: s.dimension,
      width: s.width,
      height: s.height,
      layers: s.layers,
      mips: s.mips,
      sampleCount: s.sampleCount,
      usageBits: usageBitsFrom(s.usage)
    });
  }

  function runCopyPreset(name) {
    return calcCopyLayout(COPY_PRESETS[name] ? COPY_PRESETS[name].state : COPY_PRESETS['valid-copy'].state);
  }

  function runLimitsPreset(name) {
    var s = LIMITS_PRESETS[name] ? LIMITS_PRESETS[name].state : LIMITS_PRESETS['webgl2-fits'].state;
    var resolved = resolveLimitsState(s);
    var result = checkLimits(resolved.required, resolved.allowed);
    result.resolved = resolved;
    return result;
  }

  /* ========================================================================
     8. Public model API (also used by the Node self-test harness)
     ======================================================================== */

  var api = {
    USAGE: USAGE,
    USAGE_ORDER: USAGE_ORDER,
    USAGE_LABELS: Object.freeze({
      COPY_SRC: 'COPY_SRC',
      COPY_DST: 'COPY_DST',
      TEXTURE_BINDING: 'TEXTURE_BINDING',
      STORAGE_BINDING: 'STORAGE_BINDING',
      RENDER_ATTACHMENT: 'RENDER_ATTACHMENT',
      TRANSIENT_ATTACHMENT: 'TRANSIENT_ATTACHMENT'
    }),
    LAB_FEATURES: LAB_FEATURES,
    FORMAT_META: FORMAT_META,
    TEXTURE_FORMAT_NAMES: TEXTURE_FORMAT_NAMES,
    COPY_FORMAT_NAMES: COPY_FORMAT_NAMES,
    TEXTURE_STEPS: TEXTURE_STEPS,
    COPY_STEPS: COPY_STEPS,
    LIMIT_KEYS: LIMIT_KEYS,
    LIMIT_PROFILES: LIMIT_PROFILES,
    LIMIT_PROFILE_LABELS: LIMIT_PROFILE_LABELS,
    TEXTURE_PRESETS: TEXTURE_PRESETS,
    COPY_PRESETS: COPY_PRESETS,
    LIMITS_PRESETS: LIMITS_PRESETS,
    usageBitsFrom: usageBitsFrom,
    validateTexture: validateTexture,
    calcCopyLayout: calcCopyLayout,
    checkLimits: checkLimits,
    resolveLimitsState: resolveLimitsState,
    runTexturePreset: runTexturePreset,
    runCopyPreset: runCopyPreset,
    runLimitsPreset: runLimitsPreset,
    fmtBig: fmtBig,
    fmtInt: fmtInt,
    toU32: toU32
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (typeof window !== 'undefined') {
    window.RattleGPU = api;
  }
  if (typeof document === 'undefined') {
    return;
  }

  /* ========================================================================
     9. UI wiring (only runs in a browser; the model above is Node-testable)
     ======================================================================== */

  var TAB_NAMES = ['texture', 'copy', 'limits'];
  var SAMPLE_COUNTS = [0, 1, 2, 4, 8, 16];
  var state = null;
  var hashTimer = 0;

  // The three newer Validation Labs (texture view, vertex layout, render
  // pipeline) live in docs/labs.js. They register here before init(); this
  // core keeps tab switching, state, presets and the URL hash in one place.
  var externalLabs = {};
  var externalOrder = [];

  function registerLab(name, lab) {
    if (!name || !lab || externalLabs[name]) return;
    externalLabs[name] = lab;
    externalOrder.push(name);
    if (TAB_NAMES.indexOf(name) === -1) TAB_NAMES.push(name);
    if (state) {
      // Late registration (after init): adopt the default state and wire up
      // the lab's own listeners now; the normal path registers before init()
      // and initForms() attaches the listeners instead.
      state[name] = lab.normalize(state[name]);
      lab.applyToDom(state[name]);
      lab.render(state[name]);
      lab.updatePresets(state[name]);
      lab.init(function () {
        state[name] = lab.readFromDom();
        lab.updatePresets(state[name]);
        lab.render(state[name]);
        scheduleHash();
      });
    }
  }
  api.registerLab = registerLab;

  function byId(id) {
    return document.getElementById(id);
  }

  function all(selector, root) {
    return Array.prototype.slice.call((root || document).querySelectorAll(selector));
  }

  function esc(value) {
    return String(value).replace(/[&<>"']/g, function (ch) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch];
    });
  }

  function has(object, key) {
    return Object.prototype.hasOwnProperty.call(object, key);
  }

  function cloneTextureState(source) {
    return {
      format: source.format,
      dimension: source.dimension,
      width: source.width,
      height: source.height,
      layers: source.layers,
      mips: source.mips,
      sampleCount: source.sampleCount,
      usage: (source.usage || []).slice()
    };
  }

  function cloneCopyState(source) {
    return {
      format: source.format,
      width: source.width,
      height: source.height,
      depth: source.depth,
      bytesPerRow: source.bytesPerRow,
      rowsPerImage: source.rowsPerImage,
      offset: source.offset,
      bufferSize: source.bufferSize,
      unrestricted: !!source.unrestricted
    };
  }

  function cloneLimitsState(source) {
    return {
      required: source.required,
      allowed: source.allowed,
      overrideField: source.overrideField || '',
      overrideValue:
        source.overrideValue === null || source.overrideValue === undefined ? '' : source.overrideValue
    };
  }

  var DEFAULT_TEXTURE_STATE = cloneTextureState(TEXTURE_PRESETS['valid-rgba8'].state);
  var DEFAULT_COPY_STATE = cloneCopyState(COPY_PRESETS['valid-copy'].state);
  var DEFAULT_LIMITS_STATE = cloneLimitsState(LIMITS_PRESETS['webgl2-fits'].state);
  var DEFAULT_TAB = 'texture';

  function freshState() {
    var fresh = {
      tab: DEFAULT_TAB,
      texture: cloneTextureState(DEFAULT_TEXTURE_STATE),
      copy: cloneCopyState(DEFAULT_COPY_STATE),
      limits: cloneLimitsState(DEFAULT_LIMITS_STATE)
    };
    for (var i = 0; i < externalOrder.length; i++) {
      fresh[externalOrder[i]] = externalLabs[externalOrder[i]].defaultState();
    }
    return fresh;
  }

  function normalizeTextureState(raw) {
    var d = cloneTextureState(DEFAULT_TEXTURE_STATE);
    if (!raw || typeof raw !== 'object') return d;
    if (has(FORMAT_META, raw.format)) d.format = raw.format;
    if (raw.dimension === 'D1' || raw.dimension === 'D2' || raw.dimension === 'D3') {
      d.dimension = raw.dimension;
    }
    if (has(raw, 'width')) d.width = toU32(raw.width);
    if (has(raw, 'height')) d.height = toU32(raw.height);
    if (has(raw, 'layers')) d.layers = toU32(raw.layers);
    if (has(raw, 'mips')) d.mips = toU32(raw.mips);
    if (has(raw, 'sampleCount')) {
      var sampleCount = toU32(raw.sampleCount);
      if (SAMPLE_COUNTS.indexOf(sampleCount) !== -1) d.sampleCount = sampleCount;
    }
    if (Array.isArray(raw.usage)) {
      d.usage = raw.usage.filter(function (name) {
        return USAGE_ORDER.indexOf(name) !== -1;
      });
    }
    return d;
  }

  function normalizeCopyState(raw) {
    var d = cloneCopyState(DEFAULT_COPY_STATE);
    if (!raw || typeof raw !== 'object') return d;
    if (COPY_FORMAT_NAMES.indexOf(raw.format) !== -1) d.format = raw.format;
    if (has(raw, 'width')) d.width = toU32(raw.width);
    if (has(raw, 'height')) d.height = toU32(raw.height);
    if (has(raw, 'depth')) d.depth = toU32(raw.depth);
    if (has(raw, 'bytesPerRow')) {
      d.bytesPerRow =
        raw.bytesPerRow === null || raw.bytesPerRow === '' ? null : toU32(raw.bytesPerRow);
    }
    if (has(raw, 'rowsPerImage')) {
      d.rowsPerImage =
        raw.rowsPerImage === null || raw.rowsPerImage === '' ? null : toU32(raw.rowsPerImage);
    }
    if (has(raw, 'offset')) d.offset = toSafeU64(raw.offset);
    if (has(raw, 'bufferSize')) d.bufferSize = toSafeU64(raw.bufferSize);
    if (has(raw, 'unrestricted')) d.unrestricted = !!raw.unrestricted;
    return d;
  }

  function normalizeLimitsState(raw) {
    var d = cloneLimitsState(DEFAULT_LIMITS_STATE);
    if (!raw || typeof raw !== 'object') return d;
    if (has(LIMIT_PROFILES, raw.required)) d.required = raw.required;
    if (has(LIMIT_PROFILES, raw.allowed)) d.allowed = raw.allowed;
    if (has(LIMIT_DEFAULTS, raw.overrideField)) d.overrideField = raw.overrideField;
    if (has(raw, 'overrideValue')) {
      if (raw.overrideValue === '' || raw.overrideValue === null || raw.overrideValue === undefined) {
        d.overrideValue = '';
      } else {
        var n = Number(raw.overrideValue);
        d.overrideValue = Number.isFinite(n) ? Math.max(0, Math.min(2147483647, Math.trunc(n))) : '';
      }
    }
    if (!d.overrideField) d.overrideValue = '';
    return d;
  }

  function parseHashState() {
    if (typeof location === 'undefined' || !location.hash || location.hash.indexOf('#lab=') !== 0) {
      return null;
    }
    try {
      var parsed = JSON.parse(decodeURIComponent(location.hash.slice(5)));
      if (!parsed || typeof parsed !== 'object') return null;
      var out = freshState();
      if (TAB_NAMES.indexOf(parsed.tab) !== -1) out.tab = parsed.tab;
      out.texture = normalizeTextureState(parsed.texture);
      out.copy = normalizeCopyState(parsed.copy);
      out.limits = normalizeLimitsState(parsed.limits);
      for (var e = 0; e < externalOrder.length; e++) {
        out[externalOrder[e]] = externalLabs[externalOrder[e]].normalize(parsed[externalOrder[e]]);
      }
      return out;
    } catch (error) {
      return null;
    }
  }

  function stateHash() {
    var payload = {
      v: 1,
      tab: state.tab,
      texture: state.texture,
      copy: state.copy,
      limits: state.limits
    };
    for (var i = 0; i < externalOrder.length; i++) {
      payload[externalOrder[i]] = state[externalOrder[i]];
    }
    return '#lab=' + encodeURIComponent(JSON.stringify(payload));
  }

  function writeHashNow() {
    if (typeof history === 'undefined' || !history.replaceState) return;
    try {
      history.replaceState(null, '', stateHash());
    } catch (error) {
      /* file:// or a host that forbids replaceState: the lab still works. */
    }
  }

  function scheduleHash() {
    clearTimeout(hashTimer);
    hashTimer = setTimeout(writeHashNow, 120);
  }

  /* ---- state comparison (for the pressed/preset chips) ------------------ */

  function sameUsage(a, b) {
    if (a.length !== b.length) return false;
    for (var i = 0; i < a.length; i++) {
      if (b.indexOf(a[i]) === -1) return false;
    }
    return true;
  }

  function sameTextureState(a, b) {
    return (
      a.format === b.format &&
      a.dimension === b.dimension &&
      a.width === b.width &&
      a.height === b.height &&
      a.layers === b.layers &&
      a.mips === b.mips &&
      a.sampleCount === b.sampleCount &&
      sameUsage(a.usage, b.usage)
    );
  }

  function sameCopyState(a, b) {
    return (
      a.format === b.format &&
      a.width === b.width &&
      a.height === b.height &&
      a.depth === b.depth &&
      a.bytesPerRow === b.bytesPerRow &&
      a.rowsPerImage === b.rowsPerImage &&
      a.offset === b.offset &&
      a.bufferSize === b.bufferSize &&
      a.unrestricted === b.unrestricted
    );
  }

  function limitsValueKey(value) {
    return value === '' || value === null || value === undefined ? '' : String(Number(value));
  }

  function sameLimitsState(a, b) {
    return (
      a.required === b.required &&
      a.allowed === b.allowed &&
      (a.overrideField || '') === (b.overrideField || '') &&
      limitsValueKey(a.overrideValue) === limitsValueKey(b.overrideValue)
    );
  }

  /* ---- apply state to the DOM ------------------------------------------- */

  function applyTextureToDom() {
    var t = state.texture;
    byId('tex-format').value = t.format;
    all('input[name="tex-dim"]').forEach(function (radio) {
      radio.checked = radio.value === t.dimension;
    });
    byId('tex-width').value = String(t.width);
    byId('tex-height').value = String(t.height);
    byId('tex-layers').value = String(t.layers);
    byId('tex-mips').value = String(t.mips);
    byId('tex-samples').value = String(t.sampleCount);
    all('input[name="tex-usage"]').forEach(function (checkbox) {
      checkbox.checked = t.usage.indexOf(checkbox.value) !== -1;
    });
  }

  function applyCopyToDom() {
    var c = state.copy;
    byId('copy-format').value = c.format;
    byId('copy-width').value = String(c.width);
    byId('copy-height').value = String(c.height);
    byId('copy-depth').value = String(c.depth);
    byId('copy-bpr').value = c.bytesPerRow === null ? '' : String(c.bytesPerRow);
    byId('copy-rpi').value = c.rowsPerImage === null ? '' : String(c.rowsPerImage);
    byId('copy-offset').value = String(c.offset);
    byId('copy-buffer').value = String(c.bufferSize);
    byId('copy-unrestricted').checked = !!c.unrestricted;
  }

  function applyLimitsToDom() {
    var l = state.limits;
    byId('limits-required').value = l.required;
    byId('limits-allowed').value = l.allowed;
    var fieldSelect = byId('limits-field');
    fieldSelect.value = l.overrideField || '';
    fieldSelect.setAttribute('data-prev', l.overrideField || '');
    var valueInput = byId('limits-value');
    var enabled = !!l.overrideField;
    valueInput.disabled = !enabled;
    valueInput.value = enabled ? (l.overrideValue === '' ? '' : String(l.overrideValue)) : '';
    valueInput.placeholder = enabled ? 'value' : 'choose a field first';
  }

  function applyAllToDom() {
    applyTextureToDom();
    applyCopyToDom();
    applyLimitsToDom();
    for (var i = 0; i < externalOrder.length; i++) {
      var name = externalOrder[i];
      externalLabs[name].applyToDom(state[name]);
    }
  }

  /* ---- read the DOM back into state ------------------------------------- */

  function readOptionalU32(value) {
    var text = String(value).trim();
    if (text === '') return null;
    return toU32(text);
  }

  function readTextureFromDom() {
    var checked = document.querySelector('input[name="tex-dim"]:checked');
    var usage = all('input[name="tex-usage"]:checked').map(function (checkbox) {
      return checkbox.value;
    });
    state.texture = {
      format: byId('tex-format').value,
      dimension: checked ? checked.value : 'D2',
      width: toU32(byId('tex-width').value),
      height: toU32(byId('tex-height').value),
      layers: toU32(byId('tex-layers').value),
      mips: toU32(byId('tex-mips').value),
      sampleCount: toU32(byId('tex-samples').value),
      usage: usage
    };
  }

  function readCopyFromDom() {
    state.copy = {
      format: byId('copy-format').value,
      width: toU32(byId('copy-width').value),
      height: toU32(byId('copy-height').value),
      depth: toU32(byId('copy-depth').value),
      bytesPerRow: readOptionalU32(byId('copy-bpr').value),
      rowsPerImage: readOptionalU32(byId('copy-rpi').value),
      offset: toSafeU64(byId('copy-offset').value),
      bufferSize: toSafeU64(byId('copy-buffer').value),
      unrestricted: byId('copy-unrestricted').checked
    };
  }

  function readLimitsFromDom() {
    var field = byId('limits-field').value;
    var rawValue = String(byId('limits-value').value).trim();
    var value = '';
    if (field !== '' && rawValue !== '') {
      var n = Number(rawValue);
      if (Number.isFinite(n)) value = Math.max(0, Math.min(2147483647, Math.trunc(n)));
    }
    state.limits = {
      required: byId('limits-required').value,
      allowed: byId('limits-allowed').value,
      overrideField: field,
      overrideValue: value
    };
  }

  /* ---- rendering helpers ------------------------------------------------ */

  function badgeHtml(isPass) {
    return (
      '<span class="verdict-badge ' +
      (isPass ? 'is-pass' : 'is-fail') +
      '"><span class="badge-icon" aria-hidden="true">' +
      (isPass ? '✓' : '✕') +
      '</span> ' +
      (isPass ? 'ACCEPTED' : 'REJECTED') +
      '</span>'
    );
  }

  function errorBlockHtml(error, prefix) {
    var nameHtml =
      (prefix ? '<span class="error-prefix">' + esc(prefix) + '::</span>' : '') +
      '<code class="error-name">' +
      esc(error.name) +
      '</code>';
    return (
      '<div class="error-block">' +
      '<p class="error-line">' +
      nameHtml +
      '</p>' +
      '<p class="error-reason">' +
      esc(error.message) +
      '</p>' +
      '<p class="error-payload"><span class="payload-label">payload</span>' +
      esc(error.payload) +
      '</p>' +
      '</div>'
    );
  }

  function acceptLineHtml(text) {
    return (
      '<p class="accept-line"><span class="accept-mark" aria-hidden="true">✓</span><span>' +
      esc(text) +
      '</span></p>'
    );
  }

  function factItem(label, value, options) {
    options = options || {};
    var classes = 'fact';
    if (options.wide) classes += ' fact-wide';
    if (options.accent) classes += ' fact-accent';
    if (options.danger) classes += ' fact-danger';
    return (
      '<div class="' +
      classes +
      '"><dt>' +
      esc(label) +
      '</dt><dd>' +
      esc(value) +
      '</dd></div>'
    );
  }

  function traceHtml(trace) {
    var failed = null;
    for (var i = 0; i < trace.length; i++) {
      if (trace[i].status === 'fail') {
        failed = trace[i];
        break;
      }
    }
    var summary = failed
      ? 'failed at step ' + failed.step + ' of ' + trace.length
      : trace.length + '/' + trace.length + ' checks passed';
    var html =
      '<details class="trace"' +
      (failed ? ' open' : '') +
      '>' +
      '<summary><span class="trace-title">Validation trace</span><span class="trace-status ' +
      (failed ? 'is-fail' : 'is-pass') +
      '">' +
      esc(summary) +
      '</span></summary>' +
      '<ol class="trace-list">';
    for (var j = 0; j < trace.length; j++) {
      var step = trace[j];
      var sr = step.status === 'pass' ? 'passed' : step.status === 'fail' ? 'failed' : 'skipped';
      var icon = step.status === 'pass' ? '✓' : step.status === 'fail' ? '✕' : '·';
      html +=
        '<li class="trace-step is-' +
        step.status +
        '">' +
        '<span class="trace-num">' +
        (step.step < 10 ? '0' : '') +
        step.step +
        '</span>' +
        '<span class="trace-icon" aria-hidden="true">' +
        icon +
        '</span>' +
        '<span class="trace-body"><span class="trace-step-title"><span class="sr-only">' +
        sr +
        ': </span>' +
        esc(step.title) +
        '</span>' +
        (step.note ? '<span class="trace-note">' + esc(step.note) + '</span>' : '') +
        '</span></li>';
    }
    html += '</ol></details>';
    return html;
  }

  function textureResultHtml(result) {
    var isPass = result.verdict === 'accept';
    var facts = result.facts;
    var factHtml = '';
    factHtml += factItem('format', facts.format);
    factHtml += factItem('dimension', facts.dimension);
    factHtml += factItem('max mip levels', String(facts.maxMips));
    factHtml += factItem(
      'texel block',
      facts.blockW + ' x ' + facts.blockH + (facts.blockBytes !== null ? ' · ' + facts.blockBytes + ' B' : '')
    );
    factHtml += factItem('default view', facts.defaultViewDimension);
    factHtml += factItem('required feature', facts.requiredFeature);
    factHtml += factItem('allowed usages', facts.allowedUsages.join(' · '), { wide: true });
    factHtml += factItem('mip chain', facts.mipChain, { wide: true });

    var html = '<div class="result-card" data-verdict="' + result.verdict + '">';
    html +=
      '<div class="verdict-top">' +
      badgeHtml(isPass) +
      '<span class="verdict-rule">CreateTextureError</span></div>';
    html += isPass
      ? acceptLineHtml('Descriptor accepted — all 13 ordered checks passed.')
      : errorBlockHtml(result.error, 'CreateTextureError');
    html +=
      '<div class="result-facts"><h4 class="result-subtitle">Live computed fields</h4><dl class="fact-grid">' +
      factHtml +
      '</dl></div>';
    html += traceHtml(result.trace);
    html += '</div>';
    return html;
  }

  function copyResultHtml(result) {
    var isPass = result.verdict === 'accept';
    var fields = result.fields;
    var html = '<div class="result-card" data-verdict="' + result.verdict + '">';
    html +=
      '<div class="verdict-top">' +
      badgeHtml(isPass) +
      '<span class="verdict-rule">TransferError</span></div>';
    html += isPass
      ? acceptLineHtml('Copy layout accepted — alignment and linear-data checks passed.')
      : errorBlockHtml(result.error, 'TransferError');
    html += '<div class="result-facts"><h4 class="result-subtitle">Live computed fields</h4>';
    if (fields) {
      html += '<dl class="fact-grid">';
      html += factItem('row_dense', fmtBig(fields.rowDense), { accent: true });
      html += factItem('row_stride', fmtBig(fields.rowStride), { accent: true });
      html += factItem('image_stride_bytes', fmtBig(fields.imageStrideBytes), { accent: true });
      html += factItem('bytes_in_copy', fmtBig(fields.bytesInCopy), { accent: true });
      html += factItem(
        'contiguous',
        String(fields.contiguous),
        fields.contiguous ? { accent: true } : null
      );
      html += factItem('width_blocks', fmtBig(fields.widthBlocks));
      html += factItem('height_blocks', fmtBig(fields.heightBlocks));
      html += factItem('image_bytes_dense', fmtBig(fields.imageBytesDense));
      html += factItem('image_stride_rows', fmtBig(fields.imageStrideRows));
      html += '</dl>';
      if (result.provisional) {
        html +=
          '<p class="provisional-note">Layout arithmetic is shown for insight only — the pipeline rejects in step 1 before validating it.</p>';
      }
    } else {
      html +=
        '<p class="result-footnote">Layout arithmetic is unavailable because the copy info could not be computed.</p>';
    }
    html += '</div>';
    html += traceHtml(result.trace);
    html += '</div>';
    return html;
  }

  function limitsResultHtml(result, resolved) {
    var isPass = result.verdict === 'accept';
    var html = '<div class="result-card" data-verdict="' + result.verdict + '">';
    html +=
      '<div class="verdict-top">' +
      badgeHtml(isPass) +
      '<span class="verdict-rule">Limits::check_limits</span></div>';
    html += isPass
      ? acceptLineHtml('check_limits() returned true — the required profile fits inside the allowed profile.')
      : errorBlockHtml(result.error, '');
    html += '<div class="result-facts"><h4 class="result-subtitle">Live computed fields</h4><dl class="fact-grid">';
    html += factItem('fields compared', String(result.checked));
    html += factItem(
      'violations',
      String(result.violations.length),
      result.violations.length ? { danger: true } : { accent: true }
    );
    html += factItem('required profile', LIMIT_PROFILE_LABELS[resolved.requiredName]);
    html += factItem('allowed profile', LIMIT_PROFILE_LABELS[resolved.allowedName]);
    html += factItem(
      'override',
      resolved.override
        ? resolved.override.field + ' = ' + fmtInt(resolved.override.value)
        : 'none',
      { wide: true }
    );
    if (!isPass && result.first) {
      html += factItem('first violation (Rust order)', result.first.field, { wide: true, danger: true });
    }
    html += '</dl></div>';

    if (result.violations.length) {
      html += '<div class="violations">';
      html +=
        '<div class="violations-head"><h4>All out-of-bounds limits</h4><span class="violations-count">' +
        result.violations.length +
        ' of ' +
        result.checked +
        '</span></div>';
      html +=
        '<div class="violations-scroll" role="region" aria-label="Out-of-bounds limits" tabindex="0">';
      html +=
        '<div class="violation-row is-head"><span>limit field</span><span class="v-num">required</span><span class="v-num v-allow">allowed</span><span class="v-rule">needs</span></div>';
      for (var i = 0; i < result.violations.length; i++) {
        var v = result.violations[i];
        var first = i === 0;
        var rule = v.kind === 'max' ? '≤' : '≥';
        html +=
          '<div class="violation-row' +
          (first ? ' is-first' : '') +
          '">' +
          '<span class="v-field"><code>' +
          esc(v.field) +
          '</code>' +
          (first ? '<span class="first-tag">first</span>' : '') +
          '</span>' +
          '<span class="v-num">' +
          fmtInt(v.required) +
          '</span>' +
          '<span class="v-num v-allow">' +
          fmtInt(v.allowed) +
          '</span>' +
          '<span class="v-rule" title="required must be ' +
          rule +
          ' allowed">' +
          rule +
          '</span></div>';
      }
      html += '</div>';
      html +=
        '<p class="violations-note">Rust\'s <code>check_limits()</code> returns <code>false</code> at the first violation (highlighted). This table lists every out-of-bounds field in the same check order.</p>';
      html += '</div>';
    }
    html += '</div>';
    return html;
  }

  /* ---- top-level render -------------------------------------------------- */

  function renderTexture() {
    var t = state.texture;
    var result = validateTexture({
      format: t.format,
      dimension: t.dimension,
      width: t.width,
      height: t.height,
      layers: t.layers,
      mips: t.mips,
      sampleCount: t.sampleCount,
      usageBits: usageBitsFrom(t.usage)
    });
    byId('tex-result').innerHTML = textureResultHtml(result);
    byId('tex-live').textContent =
      result.verdict === 'accept'
        ? 'Accepted: the texture descriptor is valid.'
        : 'Rejected with CreateTextureError::' + result.error.name + '. ' + result.error.message;
  }

  function renderCopy() {
    var c = state.copy;
    var result = calcCopyLayout({
      format: c.format,
      width: c.width,
      height: c.height,
      depth: c.depth,
      bytesPerRow: c.bytesPerRow,
      rowsPerImage: c.rowsPerImage,
      offset: c.offset,
      bufferSize: c.bufferSize,
      unrestricted: c.unrestricted
    });
    byId('copy-result').innerHTML = copyResultHtml(result);
    byId('copy-live').textContent =
      result.verdict === 'accept'
        ? 'Accepted: the copy layout is valid.'
        : 'Rejected with TransferError::' + result.error.name + '. ' + result.error.message;
  }

  function renderLimits() {
    var resolved = resolveLimitsState(state.limits);
    var result = checkLimits(resolved.required, resolved.allowed);
    byId('limits-result').innerHTML = limitsResultHtml(result, resolved);
    byId('limits-live').textContent =
      result.verdict === 'accept'
        ? 'Accepted: check_limits returned true for all 61 fields.'
        : 'Rejected: ' +
          result.violations.length +
          ' limit' +
          (result.violations.length === 1 ? '' : 's') +
          ' out of bounds. First: ' +
          result.error.message;
  }

  function renderAll() {
    renderTexture();
    renderCopy();
    renderLimits();
    for (var i = 0; i < externalOrder.length; i++) {
      var name = externalOrder[i];
      externalLabs[name].render(state[name]);
      externalLabs[name].updatePresets(state[name]);
    }
  }

  /* ---- tabs, presets, forms --------------------------------------------- */

  function switchTab(name, focusTab) {
    if (TAB_NAMES.indexOf(name) === -1) name = 'texture';
    state.tab = name;
    all('[role="tab"]').forEach(function (tabButton) {
      var active = tabButton.getAttribute('data-tab') === name;
      tabButton.setAttribute('aria-selected', active ? 'true' : 'false');
      tabButton.setAttribute('tabindex', active ? '0' : '-1');
      if (active && focusTab) tabButton.focus();
    });
    TAB_NAMES.forEach(function (tabName) {
      var panel = byId('panel-' + tabName);
      if (panel) panel.hidden = tabName !== name;
    });
  }

  function updatePresetButtons(tab) {
    if (tab === 'texture') {
      all('[data-tex-preset]').forEach(function (button) {
        var preset = TEXTURE_PRESETS[button.getAttribute('data-tex-preset')];
        button.setAttribute(
          'aria-pressed',
          preset && sameTextureState(state.texture, normalizeTextureState(preset.state)) ? 'true' : 'false'
        );
      });
    } else if (tab === 'copy') {
      all('[data-copy-preset]').forEach(function (button) {
        var preset = COPY_PRESETS[button.getAttribute('data-copy-preset')];
        button.setAttribute(
          'aria-pressed',
          preset && sameCopyState(state.copy, normalizeCopyState(preset.state)) ? 'true' : 'false'
        );
      });
    } else if (tab === 'limits') {
      all('[data-limits-preset]').forEach(function (button) {
        var preset = LIMITS_PRESETS[button.getAttribute('data-limits-preset')];
        button.setAttribute(
          'aria-pressed',
          preset && sameLimitsState(state.limits, normalizeLimitsState(preset.state)) ? 'true' : 'false'
        );
      });
    } else if (externalLabs[tab]) {
      externalLabs[tab].updatePresets(state[tab]);
    }
  }

  function updateAllPresetButtons() {
    updatePresetButtons('texture');
    updatePresetButtons('copy');
    updatePresetButtons('limits');
    for (var i = 0; i < externalOrder.length; i++) {
      updatePresetButtons(externalOrder[i]);
    }
  }

  function selectPreset(tab, name) {
    if (tab === 'texture') {
      var t = TEXTURE_PRESETS[name];
      if (!t) return;
      state.texture = normalizeTextureState(t.state);
      applyTextureToDom();
    } else if (tab === 'copy') {
      var c = COPY_PRESETS[name];
      if (!c) return;
      state.copy = normalizeCopyState(c.state);
      applyCopyToDom();
    } else if (tab === 'limits') {
      var l = LIMITS_PRESETS[name];
      if (!l) return;
      state.limits = normalizeLimitsState(l.state);
      applyLimitsToDom();
    } else if (externalLabs[tab]) {
      var nextState = externalLabs[tab].presetState(name);
      if (!nextState) return;
      state[tab] = nextState;
      externalLabs[tab].applyToDom(nextState);
    } else {
      return;
    }
    updatePresetButtons(tab);
    renderAll();
    scheduleHash();
  }

  function initLimitsFieldOptions() {
    var fieldSelect = byId('limits-field');
    if (!fieldSelect) return;
    for (var i = 0; i < LIMIT_KEYS.length; i++) {
      var option = document.createElement('option');
      option.value = LIMIT_KEYS[i][0];
      option.textContent =
        LIMIT_KEYS[i][0] + (LIMIT_KEYS[i][1] === 'min' ? '  (min alignment)' : '');
      fieldSelect.appendChild(option);
    }
  }

  function initTabs() {
    var tablist = document.querySelector('.tab-list');
    var tabs = all('[role="tab"]', tablist);
    tabs.forEach(function (tabButton) {
      tabButton.addEventListener('click', function () {
        switchTab(tabButton.getAttribute('data-tab'), false);
        scheduleHash();
      });
    });
    tablist.addEventListener('keydown', function (event) {
      var index = tabs.indexOf(document.activeElement);
      if (index === -1) return;
      var next = index;
      if (event.key === 'ArrowRight' || event.key === 'ArrowDown') {
        next = (index + 1) % tabs.length;
      } else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') {
        next = (index - 1 + tabs.length) % tabs.length;
      } else if (event.key === 'Home') {
        next = 0;
      } else if (event.key === 'End') {
        next = tabs.length - 1;
      } else {
        return;
      }
      event.preventDefault();
      switchTab(tabs[next].getAttribute('data-tab'), true);
      scheduleHash();
    });
  }

  function initForms() {
    // --- texture ---
    var textureForm = byId('texture-form');
    var onTexture = function () {
      readTextureFromDom();
      updatePresetButtons('texture');
      renderTexture();
      scheduleHash();
    };
    textureForm.addEventListener('input', onTexture);
    textureForm.addEventListener('change', onTexture);
    byId('tex-presets').addEventListener('click', function (event) {
      var button = event.target.closest ? event.target.closest('[data-tex-preset]') : null;
      if (button) selectPreset('texture', button.getAttribute('data-tex-preset'));
    });
    byId('tex-reset').addEventListener('click', function () {
      selectPreset('texture', 'valid-rgba8');
    });

    // --- copy ---
    var copyForm = byId('copy-form');
    var onCopy = function () {
      readCopyFromDom();
      updatePresetButtons('copy');
      renderCopy();
      scheduleHash();
    };
    copyForm.addEventListener('input', onCopy);
    copyForm.addEventListener('change', onCopy);
    byId('copy-presets').addEventListener('click', function (event) {
      var button = event.target.closest ? event.target.closest('[data-copy-preset]') : null;
      if (button) selectPreset('copy', button.getAttribute('data-copy-preset'));
    });
    byId('copy-reset').addEventListener('click', function () {
      selectPreset('copy', 'valid-copy');
    });

    // --- limits ---
    var limitsForm = byId('limits-form');
    var onLimits = function () {
      readLimitsFromDom();
      updatePresetButtons('limits');
      renderLimits();
      scheduleHash();
    };
    limitsForm.addEventListener('input', onLimits);
    limitsForm.addEventListener('change', onLimits);

    var limitsField = byId('limits-field');
    limitsField.addEventListener('change', function () {
      var field = limitsField.value;
      var valueInput = byId('limits-value');
      var previous = limitsField.getAttribute('data-prev') || '';
      if (field === '') {
        valueInput.value = '';
        valueInput.disabled = true;
        valueInput.placeholder = 'choose a field first';
      } else {
        valueInput.disabled = false;
        valueInput.placeholder = 'value';
        if (previous !== field || String(valueInput.value).trim() === '') {
          var base = resolveLimitsState({
            required: byId('limits-required').value,
            allowed: byId('limits-allowed').value,
            overrideField: '',
            overrideValue: ''
          });
          valueInput.value = String(base.required[field]);
        }
      }
      limitsField.setAttribute('data-prev', field);
    });
    byId('limits-presets').addEventListener('click', function (event) {
      var button = event.target.closest ? event.target.closest('[data-limits-preset]') : null;
      if (button) selectPreset('limits', button.getAttribute('data-limits-preset'));
    });
    byId('limits-reset').addEventListener('click', function () {
      selectPreset('limits', 'webgl2-fits');
    });

    // --- labs registered by docs/labs.js (view / vertex / pipeline) ---
    externalOrder.forEach(function (name) {
      var lab = externalLabs[name];
      lab.init(function () {
        state[name] = lab.readFromDom();
        lab.updatePresets(state[name]);
        lab.render(state[name]);
        scheduleHash();
      });
    });

    // Preset chips and reset links for the registered labs share the same
    // selectPreset path as the built-in tabs. data-lab-preset is
    // "<lab>:<preset>"; data-lab-reset names the lab's default preset.
    var shell = document.querySelector('.lab-shell');
    if (shell) {
      shell.addEventListener('click', function (event) {
        var target = event.target;
        if (!target || !target.closest) return;
        var presetButton = target.closest('[data-lab-preset]');
        if (presetButton) {
          var spec = (presetButton.getAttribute('data-lab-preset') || '').split(':');
          if (spec.length === 2 && externalLabs[spec[0]]) selectPreset(spec[0], spec[1]);
          return;
        }
        var resetButton = target.closest('[data-lab-reset]');
        if (resetButton) {
          var labName = resetButton.getAttribute('data-lab-reset');
          if (externalLabs[labName]) selectPreset(labName, externalLabs[labName].defaultPreset);
        }
      });
    }
  }

  function initPermalink() {
    var button = byId('copy-permalink');
    if (!button) return;
    var label = byId('copy-permalink-label');
    var original = label ? label.textContent : 'Copy permalink';
    var timer = 0;
    button.addEventListener('click', function () {
      writeHashNow();
      var done = function (copied) {
        button.classList.add('is-done');
        if (label) label.textContent = copied ? 'Copied link' : 'Link in address bar';
        clearTimeout(timer);
        timer = setTimeout(function () {
          button.classList.remove('is-done');
          if (label) label.textContent = original;
        }, 2200);
      };
      var copy = function () {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          return navigator.clipboard.writeText(location.href).then(
            function () {
              done(true);
            },
            function () {
              done(false);
            }
          );
        }
        done(false);
        return Promise.resolve();
      };
      copy();
    });
  }

  function restoreFromHash() {
    var restored = parseHashState();
    if (!restored) return false;
    state = restored;
    applyAllToDom();
    switchTab(state.tab, false);
    renderAll();
    updateAllPresetButtons();
    return true;
  }

  function init() {
    state = freshState();
    initLimitsFieldOptions();
    initTabs();
    initForms();
    initPermalink();

    var restored = restoreFromHash();
    if (!restored) {
      applyAllToDom();
      switchTab(state.tab, false);
      renderAll();
      updateAllPresetButtons();
    }

    window.addEventListener('hashchange', function () {
      if (location.hash.indexOf('#lab=') === 0) {
        restoreFromHash();
      }
    });

    if (restored) {
      var lab = byId('lab');
      if (lab && window.requestAnimationFrame) {
        window.requestAnimationFrame(function () {
          lab.scrollIntoView({ block: 'start' });
        });
      }
    }
  }

  // Deferred scripts run at readyState "interactive", after parsing but
  // *before* DOMContentLoaded. Wait for DOMContentLoaded so docs/labs.js has
  // registered its three tabs first; a dynamic late load falls back to the
  // load event (or an immediate boot when the document is already complete).
  var booted = false;
  function boot() {
    if (booted) return;
    booted = true;
    init();
  }

  if (document.readyState === 'complete') {
    boot();
  } else {
    document.addEventListener('DOMContentLoaded', boot);
    window.addEventListener('load', boot);
  }
})();
