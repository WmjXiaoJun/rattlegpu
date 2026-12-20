/* ==========================================================================
   RattleGPU — three more offline Validation Labs
   --------------------------------------------------------------------------
   A second, independent JavaScript mirror next to docs/demo.js:

     1. Texture View Lab      — mirrors validate_texture_view (src/view.rs),
                                 its 15 ordered checks and resolved
                                 TextureViewInfo (format, dimension, range,
                                 aspects, usage, render extent);
     2. Vertex Layout Lab     — mirrors validate_vertex_buffers / _steps
                                 (src/vertex.rs): buffer count, strides,
                                 attribute ends / alignment / locations,
                                 the 64-bit feature and duplicate locations;
     3. Render Pipeline Lab   — mirrors validate_render_pipeline_state and
                                 its sub-validators (src/pipeline.rs):
                                 primitive state, colour targets
                                 (write mask / blend), multiview-free MSAA
                                 count, depth/stencil state and depth bias.

   The Rust validators in ../src/ (and Rattle's verdict over them) are
   authoritative. This file is a teaching model, not a proof and not a full
   re-implementation of wgpu. It is deliberately dependency-free and works
   offline.

   Fixed lab context (shared with docs/demo.js where it overlaps):
     · Limits::defaults()
     · features: TEXTURE_COMPRESSION_BC | TEXTURE_FORMAT_NV12 (base)
     · all downlevel flags (so INDEPENDENT_BLEND and DEPTH_BIAS_CLAMP start on)
     · WebGPU-guaranteed format feature table (docs/upstream-semantics.md §4.6)
   Feature / capability toggles expose the remaining gates; the source
   texture of the Texture View tab is assumed to exist — this lab mirrors
   view creation, not texture creation.

   Layer 1 (this section) is the pure model and is Node-testable:

       const labs = require('./docs/labs.js');
       labs.runViewPreset('cube-view');
       labs.validateTextureView({ texture: {...}, view: {...}, viewFormats: [], features: ... });
       labs.runVertexPreset('duplicate-location');
       labs.runPipelinePreset('bytes-per-sample');

   Layer 2 (the tail of the file) is progressive-enhancement UI wiring. It
   registers three tabs with the Validation Lab core in docs/demo.js via
   window.RattleGPU.registerLab and never runs under Node.
   ========================================================================== */

(function () {
  'use strict';

  /* ========================================================================
     1. Shared constants and tables
     ======================================================================== */

  // TextureUsages bits — same values as src/flags.rs.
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
  var BASIC_USAGES = USAGE.COPY_SRC | USAGE.COPY_DST | USAGE.TEXTURE_BINDING;
  var ATTACHMENT_USAGES = BASIC_USAGES | USAGE.RENDER_ATTACHMENT | USAGE.TRANSIENT_ATTACHMENT;
  var ALL_CONTENT_USAGES = ATTACHMENT_USAGES | USAGE.STORAGE_BINDING;

  // Feature bits used by these labs — same positions as src/flags.rs.
  var FEATURE = Object.freeze({
    TEXTURE_COMPRESSION_BC: 1 << 3,
    TEXTURE_FORMAT_NV12: 1 << 7,
    MULTISAMPLE_ARRAY: 1 << 11,
    TEXTURE_COMPONENT_SWIZZLE: 1 << 19,
    MULTIVIEW: 1 << 20,
    VERTEX_ATTRIBUTE_64BIT: 1 << 21
  });
  var FEATURE_LABELS = Object.freeze({
    8: 'TEXTURE_COMPRESSION_BC',
    128: 'TEXTURE_FORMAT_NV12',
    2048: 'MULTISAMPLE_ARRAY',
    524288: 'TEXTURE_COMPONENT_SWIZZLE',
    1048576: 'MULTIVIEW',
    2097152: 'VERTEX_ATTRIBUTE_64BIT'
  });
  // Base lab features: BC + NV12, exactly the fixed context advertised by
  // docs/demo.js; the three new tabs add only the gates they expose.
  var LAB_FEATURES = FEATURE.TEXTURE_COMPRESSION_BC | FEATURE.TEXTURE_FORMAT_NV12;

  function toU32(value) {
    var n = Number(value);
    if (!Number.isFinite(n)) return 0;
    return Math.max(0, Math.min(4294967295, Math.trunc(n)));
  }

  function toI32(value) {
    var n = Number(value);
    if (!Number.isFinite(n)) return 0;
    return Math.max(-2147483648, Math.min(2147483647, Math.trunc(n)));
  }

  function toFiniteNumber(value, fallback) {
    var n = Number(value);
    return Number.isFinite(n) ? n : fallback;
  }

  function has(object, key) {
    return Object.prototype.hasOwnProperty.call(object, key);
  }

  function usageNames(bits) {
    var names = [];
    for (var i = 0; i < USAGE_ORDER.length; i++) {
      if ((bits & USAGE[USAGE_ORDER[i]]) !== 0) names.push(USAGE_ORDER[i]);
    }
    return names;
  }

  function usageText(bits) {
    var names = usageNames(bits);
    return names.length ? names.join(' | ') : '(empty)';
  }

  function featureNames(bits) {
    var names = [];
    var keys = [8, 128, 2048, 524288, 1048576, 2097152];
    for (var j = 0; j < keys.length; j++) {
      if ((bits & keys[j]) !== 0) names.push(FEATURE_LABELS[keys[j]]);
    }
    return names;
  }

  /* ------------------------------------------------------------------------
     1a. WebGPU-guaranteed format features (docs/upstream-semantics.md §4.6)
     ------------------------------------------------------------------------
     Transcribed from wgpu-types' guaranteed_format_features table (and
     checked against src/format_features.rs via a temporary probe). Fields:
       allowedUsages  TextUsages::allowed_usages
       blendable      TextureFormatFeatureFlags::BLENDABLE
       msaa           guaranteed MULTISAMPLE_X4 (x2/x8/x16 are never guaranteed)
       color/depth/stencil/planes   aspect shape for FormatAspects / pipeline
       requiredFeature  TextureFormat::required_features()
       byteCost / alignment  target_pixel_byte_cost / target_component_alignment
                              (null where the format cannot be a colour target).
                              NOTE: the WebGPU target byte-cost table assigns 8
                              (not 4) to Rgba8Unorm, Rgba8UnormSrgb and
                              Bgra8Unorm — an RGBA8 texel is 4 B, but
                              src/pipeline.rs::target_pixel_byte_cost returns
                              Some(8) for these, so 5 Rgba8Unorm targets cost
                              40 B/sample and 8 cost 64 B/sample. Do not
                              "correct" these to 4.
     ------------------------------------------------------------------------ */

  function fmtInfo(o) {
    return Object.freeze(o);
  }

  var FORMAT_NAMES = [
    'Rgba8Unorm',
    'Rgba8UnormSrgb',
    'Bgra8Unorm',
    'Rg8Unorm',
    'Rgba16Float',
    'Bc1RgbaUnorm',
    'Depth24Plus',
    'Depth32Float',
    'Depth24PlusStencil8',
    'NV12',
    'Stencil8',
    'R8Unorm'
  ];

  var FORMATS = Object.freeze({
    Rgba8Unorm: fmtInfo({
      color: true, depth: false, stencil: false, planes: 0,
      allowedUsages: ALL_CONTENT_USAGES, blendable: true, msaa: true,
      requiredFeature: 0, byteCost: 8, alignment: 1,
      blockW: 1, blockH: 1, blockBytes: 4
    }),
    Rgba8UnormSrgb: fmtInfo({
      color: true, depth: false, stencil: false, planes: 0,
      allowedUsages: ATTACHMENT_USAGES, blendable: true, msaa: true,
      requiredFeature: 0, byteCost: 8, alignment: 1,
      blockW: 1, blockH: 1, blockBytes: 4
    }),
    Bgra8Unorm: fmtInfo({
      color: true, depth: false, stencil: false, planes: 0,
      allowedUsages: ATTACHMENT_USAGES, blendable: true, msaa: true,
      requiredFeature: 0, byteCost: 8, alignment: 1,
      blockW: 1, blockH: 1, blockBytes: 4
    }),
    Rg8Unorm: fmtInfo({
      color: true, depth: false, stencil: false, planes: 0,
      allowedUsages: ATTACHMENT_USAGES, blendable: true, msaa: true,
      requiredFeature: 0, byteCost: 2, alignment: 1,
      blockW: 1, blockH: 1, blockBytes: 2
    }),
    Rgba16Float: fmtInfo({
      color: true, depth: false, stencil: false, planes: 0,
      allowedUsages: ALL_CONTENT_USAGES, blendable: true, msaa: true,
      requiredFeature: 0, byteCost: 8, alignment: 2,
      blockW: 1, blockH: 1, blockBytes: 8
    }),
    Bc1RgbaUnorm: fmtInfo({
      color: true, depth: false, stencil: false, planes: 0,
      allowedUsages: BASIC_USAGES, blendable: true, msaa: false,
      requiredFeature: FEATURE.TEXTURE_COMPRESSION_BC, byteCost: null, alignment: null,
      blockW: 4, blockH: 4, blockBytes: 8
    }),
    Depth24Plus: fmtInfo({
      color: false, depth: true, stencil: false, planes: 0,
      allowedUsages: ATTACHMENT_USAGES, blendable: false, msaa: true,
      requiredFeature: 0, byteCost: null, alignment: null,
      blockW: 1, blockH: 1, blockBytes: null
    }),
    Depth32Float: fmtInfo({
      color: false, depth: true, stencil: false, planes: 0,
      allowedUsages: ATTACHMENT_USAGES, blendable: false, msaa: true,
      requiredFeature: 0, byteCost: null, alignment: null,
      blockW: 1, blockH: 1, blockBytes: null
    }),
    Depth24PlusStencil8: fmtInfo({
      color: false, depth: true, stencil: true, planes: 0,
      allowedUsages: ATTACHMENT_USAGES, blendable: false, msaa: true,
      requiredFeature: 0, byteCost: null, alignment: null,
      blockW: 1, blockH: 1, blockBytes: null
    }),
    NV12: fmtInfo({
      color: false, depth: false, stencil: false, planes: 2,
      allowedUsages: ATTACHMENT_USAGES, blendable: false, msaa: false,
      requiredFeature: FEATURE.TEXTURE_FORMAT_NV12, byteCost: null, alignment: null,
      blockW: 1, blockH: 1, blockBytes: null
    }),
    Stencil8: fmtInfo({
      color: false, depth: false, stencil: true, planes: 0,
      allowedUsages: ATTACHMENT_USAGES, blendable: false, msaa: true,
      requiredFeature: 0, byteCost: null, alignment: null,
      blockW: 1, blockH: 1, blockBytes: null
    }),
    R8Unorm: fmtInfo({
      color: true, depth: false, stencil: false, planes: 0,
      allowedUsages: ATTACHMENT_USAGES, blendable: true, msaa: true,
      requiredFeature: 0, byteCost: 1, alignment: 1,
      blockW: 1, blockH: 1, blockBytes: 1
    })
  });

  function formatMeta(name) {
    return has(FORMATS, name) ? FORMATS[name] : FORMATS.Rgba8Unorm;
  }

  function isMultiPlanar(name) {
    return formatMeta(name).planes > 0;
  }

  function isDepthStencilFormat(name) {
    var m = formatMeta(name);
    return m.depth || m.stencil;
  }

  function sampleCountSupported(formatName, count) {
    if (count === 1) return true;
    if (count === 4) return formatMeta(formatName).msaa;
    return false;
  }

  function supportedSampleCounts(formatName) {
    return formatMeta(formatName).msaa ? [1, 4] : [1];
  }

  /* ========================================================================
     2. Texture View Lab — mirror of src/view.rs
     ------------------------------------------------------------------------
     validate_texture_view() check order (src/view.rs):
       1  non-identity swizzle requires TEXTURE_COMPONENT_SWIZZLE
       2  resolve defaults: format, dimension, mip count, array layer count
       3  resolve usage: empty => texture usage; explicit subset; transient
          texture requires view usage == texture usage exactly
       4  resolved format required features
       5  resolved format allowed usages: RENDER_ATTACHMENT / STORAGE_BINDING
       6  aspect valid for the source texture format
       7  TextureAspect::All on a multi-planar resolved format
       8  view format membership (All) / aspect-specific format equality
       9  multisampled view dimension (D2, or D2Array + MULTISAMPLE_ARRAY)
      10  view/texture dimension compatibility
      11  layer count per view dimension (1, 6, multiple of 6)
      12  Cube / CubeArray require square base texture width == height
      13  mip level count: zero, then range end <= texture mip count
      14  array layer count: zero, then range end <= texture layer count
      15  render extent result, reasons in order: usage, dimension, mip count,
          array layer count, aspects, swizzle
     ======================================================================== */

  var ASPECT_BITS = Object.freeze({
    COLOR: 1 << 0,
    DEPTH: 1 << 1,
    STENCIL: 1 << 2,
    PLANE_0: 1 << 3,
    PLANE_1: 1 << 4,
    PLANE_2: 1 << 5
  });
  var ASPECT_NAMES = ['All', 'DepthOnly', 'StencilOnly', 'Plane0', 'Plane1', 'Plane2'];
  var ASPECT_MASKS = Object.freeze({
    All: 63,
    DepthOnly: ASPECT_BITS.DEPTH,
    StencilOnly: ASPECT_BITS.STENCIL,
    Plane0: ASPECT_BITS.PLANE_0,
    Plane1: ASPECT_BITS.PLANE_1,
    Plane2: ASPECT_BITS.PLANE_2
  });
  var VIEW_DIMENSION_NAMES = ['D1', 'D2', 'D2Array', 'D3', 'Cube', 'CubeArray'];
  var TEXTURE_DIMENSION_NAMES = ['D1', 'D2', 'D3'];

  // Swizzle presets. Identity is R,G,B,A; any other value is non-identity.
  var SWIZZLES = Object.freeze({
    identity: Object.freeze({ r: 'R', g: 'G', b: 'B', a: 'A', label: 'identity' }),
    bgra: Object.freeze({ r: 'B', g: 'G', b: 'R', a: 'A', label: 'R<-B, G<-G, B<-R, A<-A' }),
    'alpha-to-red': Object.freeze({ r: 'A', g: 'Zero', b: 'Zero', a: 'One', label: 'R<-A, G<-0, B<-0, A<-1' })
  });
  var SWIZZLE_NAMES = ['identity', 'bgra', 'alpha-to-red'];

  function isIdentitySwizzle(name) {
    var s = SWIZZLES[name] || SWIZZLES.identity;
    return s.r === 'R' && s.g === 'G' && s.b === 'B' && s.a === 'A';
  }

  function swizzleText(name) {
    var s = SWIZZLES[name] || SWIZZLES.identity;
    return 'R:' + s.r + ' G:' + s.g + ' B:' + s.b + ' A:' + s.a;
  }

  // Source texture usage choices offered by the lab (the view lab does not
  // re-validate the source texture; these are its usage bits).
  var VIEW_TEXTURE_USAGES = Object.freeze({
    'render-binding': USAGE.RENDER_ATTACHMENT | USAGE.TEXTURE_BINDING | USAGE.COPY_DST,
    'binding-copy': USAGE.TEXTURE_BINDING | USAGE.COPY_DST,
    'storage-binding': USAGE.RENDER_ATTACHMENT | USAGE.TEXTURE_BINDING | USAGE.STORAGE_BINDING,
    transient: USAGE.RENDER_ATTACHMENT | USAGE.TRANSIENT_ATTACHMENT
  });
  var VIEW_TEXTURE_USAGE_KEYS = ['render-binding', 'binding-copy', 'storage-binding', 'transient'];
  // Short labels for the select; the full usage bits are shown after
  // resolution in the result panel (RA = RENDER_ATTACHMENT, TB = TEXTURE_BINDING).
  var VIEW_TEXTURE_USAGE_LABELS = Object.freeze({
    'render-binding': 'RA | TB | COPY_DST',
    'binding-copy': 'TB | COPY_DST',
    'storage-binding': 'RA | TB | STORAGE_BINDING',
    transient: 'RA | TRANSIENT_ATTACHMENT'
  });

  // Explicit view usage choices ('' = None, i.e. the texture's full usage).
  var VIEW_VIEW_USAGES = Object.freeze({
    RENDER_ATTACHMENT: USAGE.RENDER_ATTACHMENT,
    TEXTURE_BINDING: USAGE.TEXTURE_BINDING,
    STORAGE_BINDING: USAGE.STORAGE_BINDING,
    TRANSIENT_ATTACHMENT: USAGE.TRANSIENT_ATTACHMENT
  });
  var VIEW_VIEW_USAGE_KEYS = ['', 'RENDER_ATTACHMENT', 'TEXTURE_BINDING', 'STORAGE_BINDING', 'TRANSIENT_ATTACHMENT'];

  var VIEW_STEPS = [
    'non-identity swizzle requires TEXTURE_COMPONENT_SWIZZLE',
    'resolve defaults: format, dimension, mip count, layer count',
    'resolve usage: default / subset / transient equality',
    'resolved view format required features',
    'resolved view format allowed usages (renderable / storage)',
    'aspect is valid for the texture format',
    'TextureAspect::All is invalid on a multi-planar resolved format',
    'view format membership / aspect-specific format equality',
    'multisampled view dimension (D2, or D2Array + feature)',
    'view dimension compatible with the texture dimension',
    'array layer count allowed for the view dimension',
    'Cube / CubeArray require square width and height',
    'mip level count non-zero and range end <= texture mip count',
    'array layer count non-zero and range end <= texture layer count',
    'render extent result (not-renderable reasons in order)'
  ];

  function aspectsFromFormat(formatName) {
    var m = formatMeta(formatName);
    if (m.planes > 0) return ASPECT_BITS.PLANE_0 | ASPECT_BITS.PLANE_1;
    if (m.depth && m.stencil) return ASPECT_BITS.DEPTH | ASPECT_BITS.STENCIL;
    if (m.depth) return ASPECT_BITS.DEPTH;
    if (m.stencil) return ASPECT_BITS.STENCIL;
    return ASPECT_BITS.COLOR;
  }

  // FormatAspects::new(format, aspect): intersection of the format's aspects
  // with the requested aspect mask; 0 means the aspect is invalid.
  function aspectsFor(formatName, aspect) {
    return aspectsFromFormat(formatName) & (ASPECT_MASKS[aspect] || 0);
  }

  function aspectsText(bits) {
    var names = [];
    if (bits & ASPECT_BITS.COLOR) names.push('COLOR');
    if (bits & ASPECT_BITS.DEPTH) names.push('DEPTH');
    if (bits & ASPECT_BITS.STENCIL) names.push('STENCIL');
    if (bits & ASPECT_BITS.PLANE_0) names.push('PLANE_0');
    if (bits & ASPECT_BITS.PLANE_1) names.push('PLANE_1');
    if (bits & ASPECT_BITS.PLANE_2) names.push('PLANE_2');
    return names.length ? names.join(' | ') : '(empty)';
  }

  // TextureFormat::aspect_specific_format (src/format.rs).
  function aspectSpecificFormat(formatName, aspect) {
    if (aspect === 'StencilOnly') {
      if (formatName === 'Stencil8') return 'Stencil8';
      if (formatName === 'Depth24PlusStencil8') return 'Stencil8';
      if (formatName === 'Depth32FloatStencil8') return 'Stencil8';
      return null;
    }
    if (aspect === 'DepthOnly') {
      if (formatName === 'Depth24Plus') return 'Depth24Plus';
      if (formatName === 'Depth32Float') return 'Depth32Float';
      if (formatName === 'Depth24PlusStencil8') return 'Depth24Plus';
      if (formatName === 'Depth32FloatStencil8') return 'Depth32Float';
      return null;
    }
    if (aspect === 'Plane0') {
      if (formatName === 'NV12') return 'R8Unorm';
      return null;
    }
    if (aspect === 'Plane1') {
      if (formatName === 'NV12') return 'Rg8Unorm';
      return null;
    }
    if (aspect === 'Plane2') return null;
    // TextureAspect::All: only a whole non-multi-planar format.
    if (aspect === 'All' && !isMultiPlanar(formatName)) return formatName;
    return null;
  }

  // TextureFormat::is_depth_stencil_component (src/format.rs).
  function isDepthStencilComponent(resolvedFormat, textureFormat) {
    return (
      (textureFormat === 'Depth24PlusStencil8' &&
        (resolvedFormat === 'Depth24Plus' || resolvedFormat === 'Stencil8')) ||
      (textureFormat === 'Depth32FloatStencil8' &&
        (resolvedFormat === 'Depth32Float' || resolvedFormat === 'Stencil8'))
    );
  }

  // TextureDescriptor::default_view_dimension (src/texture.rs).
  function defaultViewDimension(textureDimension, layers) {
    if (textureDimension === 'D1') return 'D1';
    if (textureDimension === 'D3') return 'D3';
    return textureArrayLayers(textureDimension, layers) === 1 ? 'D2' : 'D2Array';
  }

  // Extent3d::array_layer_count (src/extent.rs): D1 and D3 have one layer.
  function textureArrayLayers(textureDimension, layers) {
    return textureDimension === 'D2' ? layers : 1;
  }

  // TextureViewDimension::compatible_texture_dimension (src/view.rs).
  function compatibleTextureDimension(viewDimension) {
    if (viewDimension === 'D1') return 'D1';
    if (viewDimension === 'D3') return 'D3';
    return 'D2';
  }

  // Extent3d::mip_level_size (src/extent.rs).
  function mipLevelSize(texture, level) {
    var shift = Math.min(31, level);
    var divisor = Math.pow(2, shift);
    var width = Math.max(1, Math.floor(texture.width / divisor));
    var height;
    var depth;
    if (texture.dimension === 'D1') {
      height = 1;
      depth = 1;
    } else if (texture.dimension === 'D2') {
      height = Math.max(1, Math.floor(texture.height / divisor));
      depth = texture.layers;
    } else {
      height = Math.max(1, Math.floor(texture.height / divisor));
      depth = Math.max(1, Math.floor(texture.layers / divisor));
    }
    return { width: width, height: height, depth: depth };
  }

  // plane_size (src/origin.rs) + the total fallback documented in
  // compute_render_extent (src/view.rs).
  function planeSize(texture, level, aspect) {
    var size = mipLevelSize(texture, level);
    var plane = null;
    if (aspect === 'Plane0') plane = 0;
    else if (aspect === 'Plane1') plane = 1;
    else if (aspect === 'Plane2') plane = 2;

    var multi = isMultiPlanar(texture.format);
    if (multi) {
      if (plane === null || plane >= formatMeta(texture.format).planes) return null;
    } else if (plane !== null) {
      return null;
    }

    var subsampleW = 1;
    var subsampleH = 1;
    if (texture.format === 'NV12' && plane === 1) {
      subsampleW = 2;
      subsampleH = 2;
    }
    return {
      width: Math.floor(size.width / subsampleW),
      height: Math.floor(size.height / subsampleH),
      depth: size.depth
    };
  }

  // compute_render_extent: full logical extent of base_mip_level with
  // depth_or_array_layers forced to 1. Total fallback when plane_size is None.
  function computeRenderExtent(texture, baseMipLevel, aspect) {
    var size = planeSize(texture, baseMipLevel, aspect);
    if (!size) size = mipLevelSize(texture, baseMipLevel);
    return { width: size.width, height: size.height, depth: 1 };
  }

  function extentText(extent) {
    return extent.width + ' x ' + extent.height + ' x ' + extent.depth;
  }

  // Render-extent not-renderable reason text (src/view.rs enum order).
  function notRenderableReason(view, texture, aspects, resolved) {
    if ((resolved.usage & USAGE.RENDER_ATTACHMENT) === 0) {
      return 'Usage(' + usageText(resolved.usage) + ')';
    }
    if (resolved.dimension !== 'D2' && resolved.dimension !== 'D2Array' && resolved.dimension !== 'D3') {
      return 'Dimension(' + resolved.dimension + ')';
    }
    if (resolved.mipLevelCount !== 1) {
      return 'MipLevelCount(' + resolved.mipLevelCount + ')';
    }
    if (resolved.arrayLayerCount !== 1 && !(resolved.features & FEATURE.MULTIVIEW)) {
      return 'ArrayLayerCount(' + resolved.arrayLayerCount + ')';
    }
    if (!isMultiPlanar(texture.format) && aspects !== aspectsFromFormat(texture.format)) {
      return 'Aspects(' + aspectsText(aspects) + ')';
    }
    if (!isIdentitySwizzle(view.swizzle)) {
      return 'Swizzle(' + swizzleText(view.swizzle) + ')';
    }
    return null;
  }

  function normalizeViewInput(input) {
    input = input || {};
    var tex = input.texture || {};
    var view = input.view || {};
    var formatName = has(FORMATS, tex.format) ? tex.format : 'Rgba8Unorm';
    var dimension = TEXTURE_DIMENSION_NAMES.indexOf(tex.dimension) !== -1 ? tex.dimension : 'D2';
    var texture = {
      format: formatName,
      dimension: dimension,
      width: toU32(tex.width),
      height: toU32(tex.height),
      layers: has(tex, 'layers') ? toU32(tex.layers) : 1,
      mipLevelCount: has(tex, 'mipLevelCount') ? toU32(tex.mipLevelCount) : (has(tex, 'mips') ? toU32(tex.mips) : 1),
      sampleCount: has(tex, 'sampleCount') ? toU32(tex.sampleCount) : (has(tex, 'samples') ? toU32(tex.samples) : 1),
      usage: toU32(tex.usage)
    };
    var viewFormat = has(FORMATS, view.format) ? view.format : null;
    var viewDimension = VIEW_DIMENSION_NAMES.indexOf(view.dimension) !== -1 ? view.dimension : null;
    var aspect = ASPECT_NAMES.indexOf(view.aspect) !== -1 ? view.aspect : 'All';
    var swizzle = SWIZZLE_NAMES.indexOf(view.swizzle) !== -1 ? view.swizzle : 'identity';
    var normalizedView = {
      format: viewFormat,
      dimension: viewDimension,
      usage: view.usage === null || view.usage === undefined ? null : toU32(view.usage),
      aspect: aspect,
      baseMipLevel: toU32(view.baseMipLevel),
      mipLevelCount:
        view.mipLevelCount === null || view.mipLevelCount === undefined || view.mipLevelCount === ''
          ? null
          : toU32(view.mipLevelCount),
      baseArrayLayer: toU32(view.baseArrayLayer),
      arrayLayerCount:
        view.arrayLayerCount === null || view.arrayLayerCount === undefined || view.arrayLayerCount === ''
          ? null
          : toU32(view.arrayLayerCount),
      swizzle: swizzle
    };
    var viewFormats = [];
    if (Array.isArray(input.viewFormats)) {
      for (var i = 0; i < input.viewFormats.length; i++) {
        if (has(FORMATS, input.viewFormats[i])) viewFormats.push(input.viewFormats[i]);
      }
    }
    var features = input.features === undefined ? LAB_FEATURES : toU32(input.features);
    return { texture: texture, view: normalizedView, viewFormats: viewFormats, features: features };
  }

  function validateTextureView(input) {
    var norm = normalizeViewInput(input);
    var texture = norm.texture;
    var view = norm.view;
    var viewFormats = norm.viewFormats;
    var features = norm.features;

    var trace = [];
    for (var t = 0; t < VIEW_STEPS.length; t++) {
      trace.push({ step: t + 1, title: VIEW_STEPS[t], status: 'pending', note: '' });
    }
    var cursor = 0;

    // Fact fields are filled in as values are resolved; the same object is
    // returned on reject so the result panel can show what was computed.
    var facts = {
      textureFormat: texture.format,
      textureDimension: texture.dimension,
      sampleCount: texture.sampleCount,
      resolvedFormat: null,
      resolvedDimension: null,
      halFormat: null,
      resolvedUsageBits: null,
      aspects: null,
      mipLevelCount: null,
      arrayLayerCount: null,
      baseMipLevel: view.baseMipLevel,
      baseArrayLayer: view.baseArrayLayer,
      mipEnd: null,
      layerEnd: null,
      renderExtent: null,
      renderable: false,
      notRenderable: null,
      swizzle: view.swizzle
    };

    function pass(note) {
      trace[cursor].status = 'pass';
      trace[cursor].note = note || '';
      cursor++;
    }
    function fail(name, payload, message) {
      trace[cursor].status = 'fail';
      trace[cursor].note = message;
      for (var i = cursor + 1; i < trace.length; i++) {
        trace[i].status = 'skip';
        trace[i].note = 'not reached';
      }
      return {
        verdict: 'reject',
        error: { prefix: 'CreateTextureViewError', name: name, variant: name, inner: '', payload: payload, message: message },
        trace: trace,
        facts: facts
      };
    }

    // Resolve the non-failing defaults first (src/view.rs step 2). They are
    // also shown on rejection, so compute them before the first check.
    var resolvedFormat = view.format || aspectSpecificFormat(texture.format, view.aspect) || texture.format;
    var resolvedDimension = view.dimension || defaultViewDimension(texture.dimension, texture.layers);
    var resolvedMipCount =
      view.mipLevelCount !== null ? view.mipLevelCount : Math.max(0, texture.mipLevelCount - view.baseMipLevel);
    var resolvedLayerCount;
    if (view.arrayLayerCount !== null) {
      resolvedLayerCount = view.arrayLayerCount;
    } else if (resolvedDimension === 'D1' || resolvedDimension === 'D2' || resolvedDimension === 'D3') {
      resolvedLayerCount = 1;
    } else if (resolvedDimension === 'Cube') {
      resolvedLayerCount = 6;
    } else {
      resolvedLayerCount = Math.max(
        0,
        textureArrayLayers(texture.dimension, texture.layers) - view.baseArrayLayer
      );
    }
    facts.resolvedFormat = resolvedFormat;
    facts.resolvedDimension = resolvedDimension;
    facts.halFormat = isDepthStencilComponent(resolvedFormat, texture.format) ? texture.format : resolvedFormat;
    facts.mipLevelCount = resolvedMipCount;
    facts.arrayLayerCount = resolvedLayerCount;

    // 1. Non-identity swizzle requires TEXTURE_COMPONENT_SWIZZLE.
    if (!isIdentitySwizzle(view.swizzle) && (features & FEATURE.TEXTURE_COMPONENT_SWIZZLE) === 0) {
      return fail(
        'MissingFeatures',
        'MissingFeatures(TEXTURE_COMPONENT_SWIZZLE)',
        'a non-identity swizzle (' + swizzleText(view.swizzle) + ') requires TEXTURE_COMPONENT_SWIZZLE, which is not enabled'
      );
    }
    pass(isIdentitySwizzle(view.swizzle) ? 'identity swizzle' : 'non-identity swizzle, feature enabled');

    // 2. Defaults resolved above.
    pass(
      'format ' + resolvedFormat + ' · dimension ' + resolvedDimension + ' · ' + resolvedMipCount +
        ' mip(s) · ' + resolvedLayerCount + ' layer(s)'
    );

    // 3. Resolve usage: absent/empty = texture usage; explicit = subset;
    //    transient texture requires exact equality.
    var requestedUsage = view.usage === null ? 0 : view.usage;
    var resolvedUsage;
    if (requestedUsage === 0) {
      resolvedUsage = texture.usage;
      pass('view usage empty → texture usage ' + usageText(resolvedUsage));
    } else if ((texture.usage & requestedUsage) === requestedUsage) {
      if ((texture.usage & USAGE.TRANSIENT_ATTACHMENT) !== 0 && texture.usage !== requestedUsage) {
        return fail(
          'InvalidTransientTextureViewUsage',
          'InvalidTransientTextureViewUsage { texture: ' + usageText(texture.usage) + ', view: ' + usageText(requestedUsage) + ' }',
          'a transient texture\'s view must use exactly the texture usage ' + usageText(texture.usage) + '; got ' + usageText(requestedUsage)
        );
      }
      resolvedUsage = requestedUsage;
      pass('explicit view usage ' + usageText(resolvedUsage) + ' ⊆ texture usage');
    } else {
      return fail(
        'InvalidTextureViewUsage',
        'InvalidTextureViewUsage { view: ' + usageText(requestedUsage) + ', texture: ' + usageText(texture.usage) + ' }',
        'view usage ' + usageText(requestedUsage) + ' is not a subset of texture usage ' + usageText(texture.usage)
      );
    }
    facts.resolvedUsageBits = resolvedUsage;

    // 4. Resolved format required features.
    var required = formatMeta(resolvedFormat).requiredFeature;
    if ((features & required) !== required) {
      return fail(
        'MissingFeatures',
        'MissingFeatures(' + featureNames(required & ~features).join(' | ') + ')',
        resolvedFormat + ' requires ' + featureNames(required & ~features).join(' | ') + ', which is not enabled'
      );
    }
    pass(required === 0 ? 'format requires no feature' : featureNames(required).join(' | ') + ' enabled');

    // 5. Resolved format allowed usages.
    var allowed = formatMeta(resolvedFormat).allowedUsages;
    if ((resolvedUsage & USAGE.RENDER_ATTACHMENT) !== 0 && (allowed & USAGE.RENDER_ATTACHMENT) === 0) {
      return fail(
        'TextureViewFormatNotRenderable',
        'TextureViewFormatNotRenderable(' + resolvedFormat + ')',
        'view usage includes RENDER_ATTACHMENT but ' + resolvedFormat + ' is not allowed as a render attachment'
      );
    }
    if ((resolvedUsage & USAGE.STORAGE_BINDING) !== 0 && (allowed & USAGE.STORAGE_BINDING) === 0) {
      return fail(
        'TextureViewFormatNotStorage',
        'TextureViewFormatNotStorage(' + resolvedFormat + ')',
        'view usage includes STORAGE_BINDING but ' + resolvedFormat + ' is not allowed as a storage binding'
      );
    }
    pass('usage ' + usageText(resolvedUsage) + ' allowed for ' + resolvedFormat);

    // 6. Aspect validity (FormatAspects::new(texture.format, aspect)).
    var aspects = aspectsFor(texture.format, view.aspect);
    facts.aspects = aspects;
    if (aspects === 0) {
      return fail(
        'InvalidAspect',
        'InvalidAspect { texture_format: ' + texture.format + ', requested_aspect: ' + view.aspect + ' }',
        view.aspect + ' is not a valid aspect of ' + texture.format
      );
    }
    pass(view.aspect + ' → ' + aspectsText(aspects));

    // 7. TextureAspect::All on a multi-planar resolved format.
    if (view.aspect === 'All' && isMultiPlanar(resolvedFormat)) {
      return fail(
        'MultiplanarFullTexture',
        'MultiplanarFullTexture(' + resolvedFormat + ')',
        'TextureAspect::All cannot view the multi-planar format ' + resolvedFormat + '; pick a plane aspect'
      );
    }
    pass(view.aspect === 'All' ? 'All on non-multi-planar ' + resolvedFormat : 'sub-aspect ' + view.aspect);

    // 8. View format membership / aspect-specific format equality.
    if (view.aspect === 'All') {
      if (resolvedFormat !== texture.format && viewFormats.indexOf(resolvedFormat) === -1) {
        return fail(
          'FormatReinterpretation',
          'FormatReinterpretation { texture: ' + texture.format + ', view: ' + resolvedFormat + ' }',
          'view format ' + resolvedFormat + ' differs from ' + texture.format + ' and is not listed in texture.view_formats'
        );
      }
      pass(
        resolvedFormat === texture.format
          ? 'view format equals texture format'
          : resolvedFormat + ' is listed in texture.view_formats'
      );
    } else {
      var aspectFormat = aspectSpecificFormat(texture.format, view.aspect);
      if (aspectFormat !== null && aspectFormat !== resolvedFormat) {
        return fail(
          'WrongAspectReinterpretation',
          'WrongAspectReinterpretation { texture: ' + texture.format + ', aspect: ' + view.aspect +
            ', aspect_format: ' + aspectFormat + ', requested_format: ' + resolvedFormat + ' }',
          'the ' + view.aspect + ' aspect of ' + texture.format + ' must resolve to ' + aspectFormat +
            ', not ' + resolvedFormat
        );
      }
      pass(view.aspect + ' of ' + texture.format + ' resolves to ' + resolvedFormat);
    }

    // 9. Multisampled textures: only D2, or D2Array with MULTISAMPLE_ARRAY.
    if (texture.sampleCount > 1 && resolvedDimension !== 'D2') {
      var multisampleArrayException =
        resolvedDimension === 'D2Array' && (features & FEATURE.MULTISAMPLE_ARRAY) !== 0;
      if (!multisampleArrayException) {
        return fail(
          'InvalidMultisampledTextureViewDimension',
          'InvalidMultisampledTextureViewDimension(' + resolvedDimension + ')',
          'multisampled textures may only be viewed as D2' +
            (resolvedDimension === 'D2Array' ? ' or D2Array with MULTISAMPLE_ARRAY' : '') +
            '; requested ' + resolvedDimension
        );
      }
      pass('multisampled D2Array view allowed by MULTISAMPLE_ARRAY');
    } else {
      pass(texture.sampleCount > 1 ? 'multisampled texture viewed as D2' : 'sample_count 1: no MSAA dimension rule');
    }

    // 10. Dimension compatibility.
    var compatible = compatibleTextureDimension(resolvedDimension);
    if (texture.dimension !== compatible) {
      return fail(
        'InvalidTextureViewDimension',
        'InvalidTextureViewDimension { view: ' + resolvedDimension + ', texture: ' + texture.dimension + ' }',
        'view dimension ' + resolvedDimension + ' requires a ' + compatible + ' texture, not ' + texture.dimension
      );
    }
    pass(resolvedDimension + ' is compatible with ' + texture.dimension);

    // 11. Layer counts per view dimension.
    if (resolvedDimension === 'D1' || resolvedDimension === 'D2' || resolvedDimension === 'D3') {
      if (resolvedLayerCount !== 1) {
        return fail(
          'InvalidArrayLayerCount',
          'InvalidArrayLayerCount { requested: ' + resolvedLayerCount + ', dim: ' + resolvedDimension + ' }',
          resolvedDimension + ' views must select exactly 1 array layer; got ' + resolvedLayerCount
        );
      }
    } else if (resolvedDimension === 'Cube') {
      if (resolvedLayerCount !== 6) {
        return fail(
          'InvalidCubemapTextureDepth',
          'InvalidCubemapTextureDepth { depth: ' + resolvedLayerCount + ' }',
          'Cube views must select exactly 6 array layers; got ' + resolvedLayerCount
        );
      }
    } else if (resolvedDimension === 'CubeArray') {
      if (resolvedLayerCount % 6 !== 0) {
        return fail(
          'InvalidCubemapArrayTextureDepth',
          'InvalidCubemapArrayTextureDepth { depth: ' + resolvedLayerCount + ' }',
          'CubeArray views must select a multiple of 6 array layers; got ' + resolvedLayerCount
        );
      }
    }
    pass(resolvedDimension + ' view selects ' + resolvedLayerCount + ' array layer(s)');

    // 12. Cube / CubeArray require square base texture width and height.
    if (resolvedDimension === 'Cube' || resolvedDimension === 'CubeArray') {
      if (texture.width !== texture.height) {
        return fail(
          'InvalidCubeTextureViewSize',
          'InvalidCubeTextureViewSize',
          'Cube views require a square base texture; got ' + texture.width + ' x ' + texture.height
        );
      }
      pass('square base texture ' + texture.width + ' x ' + texture.height);
    } else {
      pass('not a cube view');
    }

    // 13. Mip level count and range.
    if (resolvedMipCount === 0) {
      return fail(
        'ZeroMipLevelCount',
        'ZeroMipLevelCount',
        'the resolved mip level count is zero'
      );
    }
    var mipEnd = Math.min(4294967295, view.baseMipLevel + resolvedMipCount);
    facts.mipEnd = mipEnd;
    if (mipEnd > texture.mipLevelCount) {
      return fail(
        'TooManyMipLevels',
        'TooManyMipLevels { base_mip_level: ' + view.baseMipLevel + ', mip_level_count: ' + resolvedMipCount +
          ', total: ' + texture.mipLevelCount + ' }',
        'mip range ' + view.baseMipLevel + '..' + mipEnd + ' extends past the texture\'s ' + texture.mipLevelCount + ' mip level(s)'
      );
    }
    pass('mip range ' + view.baseMipLevel + '..' + mipEnd + ' within ' + texture.mipLevelCount);

    // 14. Array layer count and range.
    if (resolvedLayerCount === 0) {
      return fail(
        'ZeroArrayLayerCount',
        'ZeroArrayLayerCount',
        'the resolved array layer count is zero'
      );
    }
    var layerTotal = textureArrayLayers(texture.dimension, texture.layers);
    var layerEnd = Math.min(4294967295, view.baseArrayLayer + resolvedLayerCount);
    facts.layerEnd = layerEnd;
    if (layerEnd > layerTotal) {
      return fail(
        'TooManyArrayLayers',
        'TooManyArrayLayers { base_array_layer: ' + view.baseArrayLayer + ', array_layer_count: ' + resolvedLayerCount +
          ', total: ' + layerTotal + ' }',
        'array layer range ' + view.baseArrayLayer + '..' + layerEnd + ' extends past the texture\'s ' + layerTotal + ' layer(s)'
      );
    }
    pass('array layer range ' + view.baseArrayLayer + '..' + layerEnd + ' within ' + layerTotal);

    // 15. Render extent / not-renderable reason.
    var reason = notRenderableReason(view, texture, aspects, {
      usage: resolvedUsage,
      dimension: resolvedDimension,
      mipLevelCount: resolvedMipCount,
      arrayLayerCount: resolvedLayerCount,
      features: features
    });
    var renderExtent = null;
    if (reason === null) {
      renderExtent = computeRenderExtent(texture, view.baseMipLevel, view.aspect);
      facts.renderExtent = renderExtent;
      facts.renderable = true;
      facts.notRenderable = null;
      pass('renderable: ' + extentText(renderExtent));
    } else {
      facts.renderable = false;
      facts.notRenderable = reason;
      pass('accepted — not renderable: ' + reason);
    }

    // Assemble resolved TextureViewInfo facts.
    if (facts.mipEnd === null) facts.mipEnd = Math.min(4294967295, view.baseMipLevel + resolvedMipCount);
    if (facts.layerEnd === null) {
      facts.layerEnd = Math.min(4294967295, view.baseArrayLayer + resolvedLayerCount);
    }

    return { verdict: 'accept', error: null, trace: trace, facts: facts };
  }

  /* ========================================================================
     3. Vertex Layout Lab — mirror of src/vertex.rs
     ------------------------------------------------------------------------
     validate_vertex_buffers() check order (src/vertex.rs):
       1  buffers.len() > limits.max_vertex_buffers (None slots count)
       2  per buffer in input order (None slots skipped):
          a  array_stride > limits.max_vertex_buffer_array_stride
          b  array_stride % VERTEX_ALIGNMENT (4) != 0
          c  max_stride = array_stride, or the stride limit when stride == 0
          d  first attribute pass: offset + size <= max_stride; offset %
             min(size, 4) == 0; shader_location < max_vertex_attributes
          e  second attribute pass: offset < 0x10000000; Float64* needs
             VERTEX_ATTRIBUTE_64BIT; shader_location not seen in any buffer
       3  total attributes > limits.max_vertex_attributes
     The lab fixes Limits::defaults(): max_vertex_buffers 8,
     max_vertex_attributes 16, max_vertex_buffer_array_stride 2048.
     ======================================================================== */

  var VERTEX_ALIGNMENT = 4;
  var MAX_VERTEX_ATTRIBUTE_OFFSET = 0x10000000; // 268435456
  var VERTEX_LIMITS = Object.freeze({
    maxVertexBuffers: 8,
    maxVertexAttributes: 16,
    maxVertexBufferArrayStride: 2048
  });

  // All 46 VertexFormat variants in upstream declaration order and their
  // exact byte sizes (src/vertex.rs VertexFormat::size()).
  var VERTEX_FORMAT_SIZES = Object.freeze({
    Uint8: 1,
    Uint8x2: 2,
    Uint8x4: 4,
    Sint8: 1,
    Sint8x2: 2,
    Sint8x4: 4,
    Unorm8: 1,
    Unorm8x2: 2,
    Unorm8x4: 4,
    Snorm8: 1,
    Snorm8x2: 2,
    Snorm8x4: 4,
    Uint16: 2,
    Uint16x2: 4,
    Uint16x4: 8,
    Sint16: 2,
    Sint16x2: 4,
    Sint16x4: 8,
    Unorm16: 2,
    Unorm16x2: 4,
    Unorm16x4: 8,
    Snorm16: 2,
    Snorm16x2: 4,
    Snorm16x4: 8,
    Float16: 2,
    Float16x2: 4,
    Float16x4: 8,
    Float32: 4,
    Float32x2: 8,
    Float32x3: 12,
    Float32x4: 16,
    Uint32: 4,
    Uint32x2: 8,
    Uint32x3: 12,
    Uint32x4: 16,
    Sint32: 4,
    Sint32x2: 8,
    Sint32x3: 12,
    Sint32x4: 16,
    Float64: 8,
    Float64x2: 16,
    Float64x3: 24,
    Float64x4: 32,
    Unorm10_10_10_2: 4,
    Unorm8x4Bgra: 4,
    Snorm10_10_10_2: 4
  });
  var VERTEX_FORMAT_NAMES = Object.keys(VERTEX_FORMAT_SIZES);

  function requiresVertexAttribute64Bit(formatName) {
    return formatName === 'Float64' || formatName === 'Float64x2' || formatName === 'Float64x3' || formatName === 'Float64x4';
  }

  function vertexFormatSize(formatName) {
    return has(VERTEX_FORMAT_SIZES, formatName) ? VERTEX_FORMAT_SIZES[formatName] : 12;
  }

  function cloneVertexBuffer(buffer) {
    return {
      enabled: buffer.enabled !== false,
      stride: toU32(buffer.stride),
      stepMode: buffer.stepMode === 'Instance' ? 'Instance' : 'Vertex',
      attributes: (buffer.attributes || []).map(function (attribute) {
        return {
          format: has(VERTEX_FORMAT_SIZES, attribute.format) ? attribute.format : 'Float32x3',
          offset: toU32(attribute.offset),
          location: toU32(attribute.location)
        };
      })
    };
  }

  function normalizeVertexInput(input) {
    input = input || {};
    var buffers = [];
    if (Array.isArray(input.buffers)) {
      for (var i = 0; i < input.buffers.length; i++) {
        var buffer = input.buffers[i];
        if (buffer === null || buffer === undefined) {
          buffers.push(null);
          continue;
        }
        var attributes = [];
        if (Array.isArray(buffer.attributes)) {
          for (var j = 0; j < buffer.attributes.length; j++) {
            var a = buffer.attributes[j] || {};
            attributes.push({
              format: has(VERTEX_FORMAT_SIZES, a.format) ? a.format : 'Float32x3',
              offset: toU32(a.offset),
              shaderLocation: toU32(a.shaderLocation)
            });
          }
        }
        buffers.push({
          arrayStride: toU32(buffer.arrayStride),
          stepMode: buffer.stepMode === 'Instance' ? 'Instance' : 'Vertex',
          attributes: attributes
        });
      }
    }
    return {
      buffers: buffers,
      features: input.features === undefined ? LAB_FEATURES : toU32(input.features)
    };
  }

  function validateVertexLayout(input) {
    var norm = normalizeVertexInput(input);
    var buffers = norm.buffers;
    var features = norm.features;
    var limits = VERTEX_LIMITS;

    // ---- Build the trace plan in exact evaluation order -------------------
    var titles = ['buffers.len() ≤ max_vertex_buffers (' + limits.maxVertexBuffers + ', None slots count)'];
    for (var bi = 0; bi < buffers.length; bi++) {
      var b = buffers[bi];
      if (b === null) {
        titles.push('buffer ' + bi + ' · None slot (no layout checks)');
        continue;
      }
      titles.push('buffer ' + bi + ' · array_stride ≤ max_vertex_buffer_array_stride (' + limits.maxVertexBufferArrayStride + ')');
      titles.push('buffer ' + bi + ' · array_stride % ' + VERTEX_ALIGNMENT + ' == 0');
      for (var ai = 0; ai < b.attributes.length; ai++) {
        titles.push(
          'buffer ' + bi + ' · attribute ' + ai + ': end ≤ max_stride, offset alignment, location < ' + limits.maxVertexAttributes
        );
      }
      for (var si = 0; si < b.attributes.length; si++) {
        titles.push(
          'buffer ' + bi + ' · attribute ' + si + ': offset < 0x10000000, 64-bit feature, unique location'
        );
      }
    }
    titles.push('total attributes ≤ max_vertex_attributes (' + limits.maxVertexAttributes + ')');

    var trace = [];
    for (var ti = 0; ti < titles.length; ti++) {
      trace.push({ step: ti + 1, title: titles[ti], status: 'pending', note: '' });
    }
    var cursor = 0;

    // ---- Derived fields for the result panel ------------------------------
    var facts = {
      limits: limits,
      bufferSlots: buffers.length,
      usedBuffers: 0,
      attributeCount: 0,
      feature64: (features & FEATURE.VERTEX_ATTRIBUTE_64BIT) !== 0,
      derived: []
    };
    for (var fi = 0; fi < buffers.length; fi++) {
      var fb = buffers[fi];
      if (fb === null) {
        facts.derived.push({ index: fi, none: true });
        continue;
      }
      facts.usedBuffers++;
      facts.attributeCount += fb.attributes.length;
      var maxStridePreview = fb.arrayStride === 0 ? limits.maxVertexBufferArrayStride : fb.arrayStride;
      var lastStridePreview = 0;
      var attrPreview = [];
      for (var af = 0; af < fb.attributes.length; af++) {
        var afAttr = fb.attributes[af];
        var afEnd = afAttr.offset + vertexFormatSize(afAttr.format);
        if (afEnd > lastStridePreview) lastStridePreview = afEnd;
        attrPreview.push({
          format: afAttr.format,
          offset: afAttr.offset,
          location: afAttr.shaderLocation,
          size: vertexFormatSize(afAttr.format),
          end: afEnd
        });
      }
      facts.derived.push({
        index: fi,
        none: false,
        stride: fb.arrayStride,
        lastStride: lastStridePreview,
        mode: fb.stepMode,
        maxStride: maxStridePreview,
        attributes: attrPreview
      });
    }

    function pass(note) {
      trace[cursor].status = 'pass';
      trace[cursor].note = note || '';
      cursor++;
    }
    function fail(name, payload, message) {
      trace[cursor].status = 'fail';
      trace[cursor].note = message;
      for (var i = cursor + 1; i < trace.length; i++) {
        trace[i].status = 'skip';
        trace[i].note = 'not reached';
      }
      return {
        verdict: 'reject',
        error: { prefix: 'VertexValidationError', name: name, variant: name, inner: '', payload: payload, message: message },
        trace: trace,
        facts: facts
      };
    }

    // 1. Buffer-count check. Every slot counts, including None.
    if (buffers.length > limits.maxVertexBuffers) {
      return fail(
        'TooManyVertexBuffers',
        'TooManyVertexBuffers { given: ' + buffers.length + ', limit: ' + limits.maxVertexBuffers + ' }',
        buffers.length + ' vertex buffer slots exceed max_vertex_buffers ' + limits.maxVertexBuffers +
          ' (None slots count toward the limit)'
      );
    }
    pass(buffers.length + ' slot(s) ≤ ' + limits.maxVertexBuffers);

    var seenLocations = [];
    var totalAttributes = 0;

    for (var index = 0; index < buffers.length; index++) {
      var layout = buffers[index];
      if (layout === null) {
        pass('None slot: no stride or attribute checks (still counted above)');
        continue;
      }

      // 2a. Stride limit.
      if (layout.arrayStride > limits.maxVertexBufferArrayStride) {
        return fail(
          'VertexStrideTooLarge',
          'VertexStrideTooLarge { index: ' + index + ', given: ' + layout.arrayStride + ', limit: ' +
            limits.maxVertexBufferArrayStride + ' }',
          'buffer ' + index + ': array_stride ' + layout.arrayStride + ' exceeds max_vertex_buffer_array_stride ' +
            limits.maxVertexBufferArrayStride
        );
      }
      pass('stride ' + layout.arrayStride + ' ≤ ' + limits.maxVertexBufferArrayStride);

      // 2b. Stride alignment.
      if (layout.arrayStride % VERTEX_ALIGNMENT !== 0) {
        return fail(
          'UnalignedVertexStride',
          'UnalignedVertexStride { index: ' + index + ', stride: ' + layout.arrayStride + ' }',
          'buffer ' + index + ': array_stride ' + layout.arrayStride + ' is not a multiple of VERTEX_ALIGNMENT (' +
            VERTEX_ALIGNMENT + ')'
        );
      }
      pass('stride ' + layout.arrayStride + ' is a multiple of ' + VERTEX_ALIGNMENT);

      // 2c. A zero stride is bounded by the stride limit instead.
      var maxStride = layout.arrayStride === 0 ? limits.maxVertexBufferArrayStride : layout.arrayStride;

      // 2d. First attribute pass.
      var firstPassNotes = [];
      for (var a = 0; a < layout.attributes.length; a++) {
        var attribute = layout.attributes[a];
        var formatSize = vertexFormatSize(attribute.format);
        var attributeEnd = attribute.offset + formatSize;
        if (attributeEnd > maxStride) {
          return fail(
            'VertexAttributeStrideTooLarge',
            'VertexAttributeStrideTooLarge { location: ' + attribute.shaderLocation + ', given: ' + attributeEnd +
              ', limit: ' + maxStride + ' }',
            'buffer ' + index + ' attribute ' + a + ': offset ' + attribute.offset + ' + ' + attribute.format +
              ' size ' + formatSize + ' = ' + attributeEnd + ' exceeds max_stride ' + maxStride
          );
        }
        var requiredAlignment = Math.min(formatSize, 4);
        if (attribute.offset % requiredAlignment !== 0) {
          return fail(
            'InvalidVertexAttributeOffset',
            'InvalidVertexAttributeOffset { location: ' + attribute.shaderLocation + ', offset: ' + attribute.offset + ' }',
            'buffer ' + index + ' attribute ' + a + ': offset ' + attribute.offset + ' is not aligned to ' +
              requiredAlignment + ' bytes (min(' + attribute.format + ' size ' + formatSize + ', 4))'
          );
        }
        if (attribute.shaderLocation >= limits.maxVertexAttributes) {
          return fail(
            'VertexAttributeLocationTooLarge',
            'VertexAttributeLocationTooLarge { given: ' + attribute.shaderLocation + ', limit: ' +
              limits.maxVertexAttributes + ' }',
            'buffer ' + index + ' attribute ' + a + ': shader_location ' + attribute.shaderLocation +
              ' is not below max_vertex_attributes ' + limits.maxVertexAttributes
          );
        }
        firstPassNotes.push('loc ' + attribute.shaderLocation + ' ends at ' + attributeEnd);
      }
      if (layout.attributes.length > 0) {
        pass(firstPassNotes.join(' · ') + '; max_stride ' + maxStride);
      }

      // 2e. Second attribute pass.
      for (var s = 0; s < layout.attributes.length; s++) {
        var second = layout.attributes[s];
        if (second.offset >= MAX_VERTEX_ATTRIBUTE_OFFSET) {
          return fail(
            'InvalidVertexAttributeOffset',
            'InvalidVertexAttributeOffset { location: ' + second.shaderLocation + ', offset: ' + second.offset + ' }',
            'buffer ' + index + ' attribute ' + s + ': offset ' + second.offset +
              ' is at or above 0x10000000'
          );
        }
        if (requiresVertexAttribute64Bit(second.format) && (features & FEATURE.VERTEX_ATTRIBUTE_64BIT) === 0) {
          return fail(
            'MissingFeatures',
            'MissingFeatures(VERTEX_ATTRIBUTE_64BIT)',
            'buffer ' + index + ' attribute ' + s + ': ' + second.format +
              ' requires VERTEX_ATTRIBUTE_64BIT, which is not enabled'
          );
        }
        if (seenLocations.indexOf(second.shaderLocation) !== -1) {
          return fail(
            'ShaderLocationClash',
            'ShaderLocationClash(' + second.shaderLocation + ')',
            'buffer ' + index + ' attribute ' + s + ': shader_location ' + second.shaderLocation +
              ' was already used by an earlier attribute'
          );
        }
        seenLocations.push(second.shaderLocation);
      }
      if (layout.attributes.length > 0) {
        pass(
          'all offsets < 0x10000000; 64-bit gates applied; locations ' +
            layout.attributes.map(function (x) { return x.shaderLocation; }).join(', ') + ' unique'
        );
      }

      totalAttributes += layout.attributes.length;
    }

    // 3. Total attribute count (defensive upstream check; unreachable for
    //    consistent limits because locations are unique and < 16).
    if (totalAttributes > limits.maxVertexAttributes) {
      return fail(
        'TooManyVertexAttributes',
        'TooManyVertexAttributes { given: ' + totalAttributes + ', limit: ' + limits.maxVertexAttributes + ' }',
        totalAttributes + ' attributes exceed max_vertex_attributes ' + limits.maxVertexAttributes
      );
    }
    pass(totalAttributes + ' attribute(s) ≤ ' + limits.maxVertexAttributes);

    return { verdict: 'accept', error: null, trace: trace, facts: facts };
  }

  /* ========================================================================
     4. Render Pipeline Lab — mirror of src/pipeline.rs
     ------------------------------------------------------------------------
     validate_render_pipeline_state() order (src/pipeline.rs):
       1  color target count (None slots count) ≤ max_color_attachments
       2  independent blending when Some targets differ in write_mask / blend
       3  primitive: strip_index_format only on strip topologies; then
          DEPTH_CLIP_CONTROL, POLYGON_MODE_LINE, POLYGON_MODE_POINT,
          CONSERVATIVE_RASTERIZATION gates; conservative requires Fill
       4  per Some color target: write mask; format required features;
          RENDER_ATTACHMENT allowed; BLENDABLE; colour aspect; sample count;
          blend factors (Src1 gate/target, Min/Max One)
       5  dual-source blending with > 1 target slot
       6  color attachment bytes per sample ≤ limit
       7  depth/stencil state: format; required features; RENDER_ATTACHMENT;
          depth_write_enabled / depth_compare; stencil aspect; sample count;
          bias.clamp gate; bias requires a triangle topology
       8  at least one target specified
       9  multisample.count: 0, > 32 or non-power-of-two rejected last
     Fixed lab context: Limits::defaults() (max_color_attachments 8,
     max_color_attachment_bytes_per_sample 32), features BC + NV12,
     all downlevel flags (INDEPENDENT_BLEND + DEPTH_BIAS_CLAMP start on).
     ======================================================================== */

  var PIPELINE_LIMITS = Object.freeze({
    maxColorAttachments: 8,
    maxColorAttachmentBytesPerSample: 32
  });

  var TOPOLOGY_NAMES = ['PointList', 'LineList', 'LineStrip', 'TriangleList', 'TriangleStrip'];
  var FRONT_FACE_NAMES = ['Ccw', 'Cw'];
  var CULL_MODE_NAMES = ['None', 'Front', 'Back'];
  var POLYGON_MODE_NAMES = ['Fill', 'Line', 'Point'];
  var COMPARE_NAMES = ['Never', 'Less', 'Equal', 'LessEqual', 'Greater', 'GreaterEqual', 'NotEqual', 'Always'];
  var STENCIL_MODES = ['disabled', 'enabled', 'depth-fail-replace'];
  var STRIP_INDEX_NAMES = ['', 'Uint16', 'Uint32'];
  var SAMPLE_COUNT_CHOICES = [0, 1, 2, 3, 4, 8, 16, 32];

  // Blend presets. Each value is a BlendState { color, alpha } with
  // BlendComponent { src_factor, dst_factor, operation } names.
  var BLEND_STATES = Object.freeze({
    alpha: Object.freeze({
      color: Object.freeze({ src: 'SrcAlpha', dst: 'OneMinusSrcAlpha', op: 'Add' }),
      alpha: Object.freeze({ src: 'One', dst: 'OneMinusSrcAlpha', op: 'Add' })
    }),
    premultiplied: Object.freeze({
      color: Object.freeze({ src: 'One', dst: 'OneMinusSrcAlpha', op: 'Add' }),
      alpha: Object.freeze({ src: 'One', dst: 'OneMinusSrcAlpha', op: 'Add' })
    }),
    additive: Object.freeze({
      color: Object.freeze({ src: 'One', dst: 'One', op: 'Add' }),
      alpha: Object.freeze({ src: 'One', dst: 'One', op: 'Add' })
    }),
    'dual-source': Object.freeze({
      color: Object.freeze({ src: 'Src1', dst: 'One', op: 'Add' }),
      alpha: Object.freeze({ src: 'One', dst: 'Zero', op: 'Add' })
    }),
    'min-invalid': Object.freeze({
      color: Object.freeze({ src: 'One', dst: 'Zero', op: 'Min' }),
      alpha: Object.freeze({ src: 'One', dst: 'Zero', op: 'Add' })
    }),
    constant: Object.freeze({
      color: Object.freeze({ src: 'Constant', dst: 'OneMinusConstant', op: 'Add' }),
      alpha: Object.freeze({ src: 'One', dst: 'Zero', op: 'Add' })
    })
  });
  var BLEND_NAMES = ['none', 'alpha', 'premultiplied', 'additive', 'dual-source', 'min-invalid', 'constant'];
  var BLEND_LABELS = Object.freeze({
    none: 'none',
    alpha: 'alpha blend',
    premultiplied: 'premultiplied alpha',
    additive: 'additive',
    'dual-source': 'dual-source (Src1)',
    'min-invalid': 'Min with Zero (invalid)',
    constant: 'blend constant'
  });

  var DUAL_SOURCE_FACTORS = ['Src1', 'OneMinusSrc1', 'Src1Alpha', 'OneMinusSrc1Alpha'];

  var CAPABILITY_NAMES = [
    'depthClipControl',
    'polygonModeLine',
    'polygonModePoint',
    'conservativeRasterization',
    'independentBlend',
    'dualSourceBlending',
    'depthBiasClamp'
  ];
  var CAPABILITY_LABELS = Object.freeze({
    depthClipControl: 'DEPTH_CLIP_CONTROL',
    polygonModeLine: 'POLYGON_MODE_LINE',
    polygonModePoint: 'POLYGON_MODE_POINT',
    conservativeRasterization: 'CONSERVATIVE_RASTERIZATION',
    independentBlend: 'INDEPENDENT_BLEND (downlevel)',
    dualSourceBlending: 'DUAL_SOURCE_BLENDING',
    depthBiasClamp: 'DEPTH_BIAS_CLAMP (downlevel)'
  });
  var CAPABILITY_UPSTREAM = Object.freeze({
    depthClipControl: 'Features::DEPTH_CLIP_CONTROL',
    polygonModeLine: 'Features::POLYGON_MODE_LINE',
    polygonModePoint: 'Features::POLYGON_MODE_POINT',
    conservativeRasterization: 'Features::CONSERVATIVE_RASTERIZATION',
    independentBlend: 'DownlevelFlags::INDEPENDENT_BLEND',
    dualSourceBlending: 'Features::DUAL_SOURCE_BLENDING',
    depthBiasClamp: 'DownlevelFlags::DEPTH_BIAS_CLAMP'
  });

  // Everything off except the two downlevel gates the shared "all downlevel
  // flags" lab context enables.
  function defaultCapabilities() {
    return {
      depthClipControl: false,
      polygonModeLine: false,
      polygonModePoint: false,
      conservativeRasterization: false,
      independentBlend: true,
      dualSourceBlending: false,
      depthBiasClamp: true
    };
  }

  function cloneCapabilities(raw) {
    var caps = defaultCapabilities();
    if (raw && typeof raw === 'object') {
      for (var i = 0; i < CAPABILITY_NAMES.length; i++) {
        var key = CAPABILITY_NAMES[i];
        if (has(raw, key)) caps[key] = !!raw[key];
      }
    }
    return caps;
  }

  function cloneColorTarget(target) {
    return {
      enabled: target && target.enabled !== false,
      format: target && has(FORMATS, target.format) ? target.format : 'Rgba8Unorm',
      writeMask: target ? (has(target, 'writeMask') ? Math.max(0, Math.min(65535, Math.trunc(Number(target.writeMask) || 0))) : 15) : 15,
      blend: target && BLEND_NAMES.indexOf(target.blend) !== -1 ? target.blend : 'none'
    };
  }

  function emptyDepthState() {
    return {
      enabled: false,
      format: 'Depth24Plus',
      depthWriteEnabled: 'unset',
      depthCompare: 'unset',
      stencil: 'disabled',
      biasConstant: 0,
      biasSlopeScale: 0,
      biasClamp: 0
    };
  }

  function cloneDepthState(raw) {
    var d = emptyDepthState();
    raw = raw && typeof raw === 'object' ? raw : {};
    d.enabled = !!raw.enabled;
    if (has(FORMATS, raw.format)) d.format = raw.format;
    if (raw.depthWriteEnabled === 'true' || raw.depthWriteEnabled === true) d.depthWriteEnabled = 'true';
    else if (raw.depthWriteEnabled === 'false' || raw.depthWriteEnabled === false) d.depthWriteEnabled = 'false';
    if (COMPARE_NAMES.indexOf(raw.depthCompare) !== -1) d.depthCompare = raw.depthCompare;
    if (STENCIL_MODES.indexOf(raw.stencil) !== -1) d.stencil = raw.stencil;
    d.biasConstant = toI32(raw.biasConstant);
    d.biasSlopeScale = toFiniteNumber(raw.biasSlopeScale, 0);
    d.biasClamp = toFiniteNumber(raw.biasClamp, 0);
    return d;
  }

  function stencilFromMode(mode) {
    var ignore = { compare: 'Always', failOp: 'Keep', depthFailOp: 'Keep', passOp: 'Keep' };
    if (mode === 'enabled') {
      return {
        front: { compare: 'Equal', failOp: 'Keep', depthFailOp: 'Keep', passOp: 'Keep' },
        back: ignore,
        readMask: 255,
        writeMask: 255
      };
    }
    if (mode === 'depth-fail-replace') {
      return {
        front: { compare: 'Always', failOp: 'Keep', depthFailOp: 'Replace', passOp: 'Keep' },
        back: ignore,
        readMask: 255,
        writeMask: 255
      };
    }
    return { front: ignore, back: ignore, readMask: 0, writeMask: 0 };
  }

  function stencilFaceIsIgnore(face) {
    return face.compare === 'Always' && face.failOp === 'Keep' && face.depthFailOp === 'Keep' && face.passOp === 'Keep';
  }

  function stencilIsEnabled(state) {
    var changed = !stencilFaceIsIgnore(state.front) || !stencilFaceIsIgnore(state.back);
    return changed && (state.readMask !== 0 || state.writeMask !== 0);
  }

  function depthIsEnabled(depthState, compareName, writeEnabled) {
    var compare = compareName === null ? 'Always' : compareName;
    var write = writeEnabled === true;
    return compare !== 'Always' || write;
  }

  function isTriangleTopology(topology) {
    return topology === 'TriangleList' || topology === 'TriangleStrip';
  }

  function isPowerOfTwo(value) {
    return value !== 0 && (value & (value - 1)) === 0;
  }

  function normalizePipelineInput(input) {
    input = input || {};
    var primitive = input.primitive || {};
    var multisample = input.multisample || {};
    var capabilities = cloneCapabilities(input.capabilities);
    var colorTargets = [];
    if (Array.isArray(input.colorTargets)) {
      for (var i = 0; i < input.colorTargets.length; i++) {
        var target = input.colorTargets[i];
        if (target === null || target === undefined) {
          colorTargets.push(null);
          continue;
        }
        var blend = target.blend;
        if (blend === undefined || blend === null) blend = 'none';
        if (BLEND_NAMES.indexOf(blend) === -1) blend = 'none';
        colorTargets.push({
          format: has(FORMATS, target.format) ? target.format : 'Rgba8Unorm',
          writeMask: toU32(target.writeMask),
          blend: blend
        });
      }
    }
    var depthStencil = null;
    if (input.depthStencil) {
      var ds = input.depthStencil;
      var bias = ds.bias || {};
      depthStencil = {
        format: has(FORMATS, ds.format) ? ds.format : 'Depth24Plus',
        depthWriteEnabled: ds.depthWriteEnabled === undefined ? null : ds.depthWriteEnabled,
        depthCompare: ds.depthCompare === undefined ? null : ds.depthCompare,
        stencil: STENCIL_MODES.indexOf(ds.stencil) !== -1 ? ds.stencil : 'disabled',
        bias: {
          constant: toI32(bias.constant),
          slopeScale: toFiniteNumber(bias.slopeScale, 0),
          clamp: toFiniteNumber(bias.clamp, 0)
        }
      };
    }
    return {
      primitive: {
        topology: TOPOLOGY_NAMES.indexOf(primitive.topology) !== -1 ? primitive.topology : 'TriangleList',
        stripIndexFormat:
          primitive.stripIndexFormat === 'Uint16' || primitive.stripIndexFormat === 'Uint32'
            ? primitive.stripIndexFormat
            : null,
        frontFace: FRONT_FACE_NAMES.indexOf(primitive.frontFace) !== -1 ? primitive.frontFace : 'Ccw',
        cullMode: CULL_MODE_NAMES.indexOf(primitive.cullMode) !== -1 ? primitive.cullMode : 'None',
        unclippedDepth: !!primitive.unclippedDepth,
        polygonMode: POLYGON_MODE_NAMES.indexOf(primitive.polygonMode) !== -1 ? primitive.polygonMode : 'Fill',
        conservative: !!primitive.conservative
      },
      multisample: { count: toU32(multisample.count === undefined ? 1 : multisample.count) },
      colorTargets: colorTargets,
      depthStencil: depthStencil,
      capabilities: capabilities,
      features: input.features === undefined ? LAB_FEATURES : toU32(input.features)
    };
  }

  function blendTargetKey(target) {
    return target.blend === 'none' ? 'none' : target.blend;
  }

  function formatBlend(label) {
    return label === 'none' ? 'none' : label;
  }

  function validateRenderPipeline(input) {
    var norm = normalizePipelineInput(input);
    var primitive = norm.primitive;
    var multisample = norm.multisample;
    var targets = norm.colorTargets;
    var depthStencil = norm.depthStencil;
    var caps = norm.capabilities;
    var features = norm.features;
    var limits = PIPELINE_LIMITS;

    // ---- Trace plan: evaluation order with one step per contiguous check --
    var titles = [
      'color target count ≤ max_color_attachments (' + limits.maxColorAttachments + ', None slots count)',
      'independent blending for targets that differ in write_mask / blend',
      'strip_index_format only with a strip topology',
      'unclipped_depth requires DEPTH_CLIP_CONTROL',
      'polygon_mode Line / Point requires its feature gate',
      'conservative rasterization: feature gate, then Fill polygon only'
    ];
    for (var pi = 0; pi < targets.length; pi++) {
      if (targets[pi] === null) continue;
      titles.push(
        'target ' + pi + ' · write mask, format features, RENDER_ATTACHMENT, BLENDABLE, colour aspect, sample count'
      );
      titles.push('target ' + pi + ' · blend factors (second-source gate/target, Min/Max One)');
    }
    titles.push('dual-source blending with multiple color targets');
    titles.push('color attachment bytes per sample ≤ max_color_attachment_bytes_per_sample (' +
      limits.maxColorAttachmentBytesPerSample + ')');
    titles.push(
      'depth/stencil state: format, required features, RENDER_ATTACHMENT, depth write/compare, stencil aspect, sample count'
    );
    titles.push('depth bias clamp requires DEPTH_BIAS_CLAMP');
    titles.push('depth bias (enabled or clamp) requires a triangle topology');
    titles.push('at least one color target or depth/stencil state specified');
    titles.push('multisample.count is non-zero, ≤ 32 and a power of two');

    var trace = [];
    for (var ti = 0; ti < titles.length; ti++) {
      trace.push({ step: ti + 1, title: titles[ti], status: 'pending', note: '' });
    }
    var cursor = 0;

    // ---- Derived facts for the result panel ------------------------------
    var usedTargets = [];
    for (var ui = 0; ui < targets.length; ui++) {
      if (targets[ui] !== null) usedTargets.push(ui);
    }
    var bytesTotalPreview = 0;
    var bytesExplain = [];
    for (var bi = 0; bi < usedTargets.length; bi++) {
      var bf = targets[usedTargets[bi]].format;
      if (FORMATS[bf].byteCost !== null) {
        var align = FORMATS[bf].alignment;
        var padded = Math.ceil(bytesTotalPreview / align) * align;
        bytesTotalPreview = padded + FORMATS[bf].byteCost;
        bytesExplain.push(usedTargets[bi] + ': ' + FORMATS[bf].byteCost + ' B (align ' + align + ') → ' + bytesTotalPreview);
      }
    }

    var facts = {
      limits: limits,
      colorTargetSlots: targets.length,
      usedColorTargets: usedTargets.length,
      bytesPerSample: bytesTotalPreview,
      bytesExplain: bytesExplain,
      sampleCount: multisample.count,
      topology: primitive.topology,
      cullMode: primitive.cullMode,
      frontFace: primitive.frontFace,
      polygonMode: primitive.polygonMode,
      unclippedDepth: primitive.unclippedDepth,
      conservative: primitive.conservative,
      hasDepthStencil: depthStencil !== null,
      depthFormat: depthStencil ? depthStencil.format : '',
      depthWriteEnabled: depthStencil ? depthStencil.depthWriteEnabled : null,
      depthCompare: depthStencil ? depthStencil.depthCompare : null,
      stencil: depthStencil ? depthStencil.stencil : 'disabled',
      capabilities: caps,
      targets: []
    };
    for (var tj = 0; tj < targets.length; tj++) {
      var tjTarget = targets[tj];
      facts.targets.push(
        tjTarget === null
          ? { index: tj, none: true }
          : {
              index: tj,
              none: false,
              format: tjTarget.format,
              writeMask: tjTarget.writeMask,
              blend: tjTarget.blend
            }
      );
    }

    function pass(note) {
      trace[cursor].status = 'pass';
      trace[cursor].note = note || '';
      cursor++;
    }
    function fail(name, payload, message, options) {
      trace[cursor].status = 'fail';
      trace[cursor].note = message;
      for (var i = cursor + 1; i < trace.length; i++) {
        trace[i].status = 'skip';
        trace[i].note = 'not reached';
      }
      options = options || {};
      var variant = options.variant || name;
      var inner = options.inner || '';
      return {
        verdict: 'reject',
        error: {
          prefix: 'PipelineValidationError',
          name: name,
          variant: variant,
          inner: inner,
          payload: payload,
          message: message
        },
        trace: trace,
        facts: facts
      };
    }

    // 1. Color target count (all slots, including None).
    if (targets.length > limits.maxColorAttachments) {
      return fail(
        'ColorAttachment::TooMany',
        'ColorAttachment(TooMany { given: ' + targets.length + ', limit: ' + limits.maxColorAttachments + ' })',
        targets.length + ' color target slots exceed max_color_attachments ' + limits.maxColorAttachments +
          ' (None slots count)',
        { variant: 'ColorAttachment', inner: 'TooMany' }
      );
    }
    pass(targets.length + ' slot(s), ' + usedTargets.length + ' used ≤ ' + limits.maxColorAttachments);

    // 2. Independent blending.
    var firstTarget = null;
    var differs = false;
    for (var ib = 0; ib < targets.length; ib++) {
      var it = targets[ib];
      if (it === null) continue;
      if (firstTarget === null) firstTarget = it;
      else if (it.writeMask !== firstTarget.writeMask || blendTargetKey(it) !== blendTargetKey(firstTarget)) differs = true;
    }
    if (differs && !caps.independentBlend) {
      return fail(
        'MissingCapability',
        'MissingCapability(IndependentBlend)',
        'color targets differ in write_mask or blend, which requires DownlevelFlags::INDEPENDENT_BLEND (not enabled)'
      );
    }
    pass(differs ? 'targets differ; INDEPENDENT_BLEND is enabled' : 'targets agree (or fewer than two targets)');

    // 3. Primitive state.
    if (primitive.stripIndexFormat !== null && primitive.topology !== 'LineStrip' && primitive.topology !== 'TriangleStrip') {
      return fail(
        'StripIndexFormatForNonStripTopology',
        'StripIndexFormatForNonStripTopology { strip_index_format: ' + primitive.stripIndexFormat +
          ', topology: ' + primitive.topology + ' }',
        'strip_index_format ' + primitive.stripIndexFormat + ' is only allowed on a strip topology; got ' + primitive.topology
      );
    }
    pass(primitive.stripIndexFormat === null ? 'strip_index_format None' : primitive.stripIndexFormat + ' on ' + primitive.topology);

    if (primitive.unclippedDepth && !caps.depthClipControl) {
      return fail(
        'MissingCapability',
        'MissingCapability(DepthClipControl)',
        'unclipped_depth requires Features::DEPTH_CLIP_CONTROL, which is not enabled'
      );
    }
    pass(primitive.unclippedDepth ? 'unclipped_depth with DEPTH_CLIP_CONTROL' : 'unclipped_depth false');

    if (primitive.polygonMode === 'Line' && !caps.polygonModeLine) {
      return fail(
        'MissingCapability',
        'MissingCapability(PolygonModeLine)',
        'polygon_mode Line requires Features::POLYGON_MODE_LINE, which is not enabled'
      );
    }
    if (primitive.polygonMode === 'Point' && !caps.polygonModePoint) {
      return fail(
        'MissingCapability',
        'MissingCapability(PolygonModePoint)',
        'polygon_mode Point requires Features::POLYGON_MODE_POINT, which is not enabled'
      );
    }
    pass('polygon_mode ' + primitive.polygonMode + ' allowed by the capability set');

    if (primitive.conservative && !caps.conservativeRasterization) {
      return fail(
        'MissingCapability',
        'MissingCapability(ConservativeRasterization)',
        'conservative rasterization requires Features::CONSERVATIVE_RASTERIZATION, which is not enabled'
      );
    }
    if (primitive.conservative && primitive.polygonMode !== 'Fill') {
      return fail(
        'ConservativeRasterizationNonFillPolygonMode',
        'ConservativeRasterizationNonFillPolygonMode',
        'conservative rasterization requires polygon_mode Fill; got ' + primitive.polygonMode
      );
    }
    pass(primitive.conservative ? 'conservative rasterization, Fill polygon' : 'conservative false');

    // 4. Per-target colour state + blend factors.
    var dualSourceBlending = false;
    for (var ci = 0; ci < targets.length; ci++) {
      var ct = targets[ci];
      if (ct === null) continue;
      var fmt = formatMeta(ct.format);

      // 4a. Unknown write-mask bits (before describe_format_features).
      if ((ct.writeMask & ~15) !== 0) {
        return fail(
          'ColorState::InvalidWriteMask',
          'ColorState { target: ' + ci + ', error: InvalidWriteMask(ColorWrites(' + ct.writeMask + ')) }',
          'target ' + ci + ': write_mask ' + ct.writeMask + ' has bits outside ColorWrites::ALL (15)',
          { variant: 'ColorState', inner: 'InvalidWriteMask' }
        );
      }

      // 4b. describe_format_features: required features first.
      var missing = fmt.requiredFeature & ~features;
      if (missing !== 0) {
        return fail(
          'MissingFeatures',
          'MissingFeatures(' + featureNames(missing).join(' | ') + ')',
          'target ' + ci + ': ' + ct.format + ' requires ' + featureNames(missing).join(' | ') + ', which is not enabled'
        );
      }

      // 4c. RENDER_ATTACHMENT allowed usage.
      if ((fmt.allowedUsages & USAGE.RENDER_ATTACHMENT) === 0) {
        return fail(
          'ColorState::FormatNotRenderable',
          'ColorState { target: ' + ci + ', error: FormatNotRenderable(' + ct.format + ') }',
          'target ' + ci + ': ' + ct.format + ' is not allowed as a render attachment',
          { variant: 'ColorState', inner: 'FormatNotRenderable' }
        );
      }

      // 4d. Blending requires BLENDABLE.
      if (ct.blend !== 'none' && !fmt.blendable) {
        return fail(
          'ColorState::FormatNotBlendable',
          'ColorState { target: ' + ci + ', error: FormatNotBlendable(' + ct.format + ') }',
          'target ' + ci + ': blend is requested but ' + ct.format + ' is not BLENDABLE',
          { variant: 'ColorState', inner: 'FormatNotBlendable' }
        );
      }

      // 4e. The format must have a color aspect.
      if (!fmt.color) {
        return fail(
          'ColorState::FormatNotColor',
          'ColorState { target: ' + ci + ', error: FormatNotColor(' + ct.format + ') }',
          'target ' + ci + ': ' + ct.format + ' has no colour aspect and cannot be a colour target',
          { variant: 'ColorState', inner: 'FormatNotColor' }
        );
      }

      // 4f. Sample count support (only checked when count > 1).
      if (multisample.count > 1 && !sampleCountSupported(ct.format, multisample.count)) {
        return fail(
          'ColorState::InvalidSampleCount',
          'ColorState { target: ' + ci + ', error: InvalidSampleCount { count: ' + multisample.count + ', format: ' +
            ct.format + ', supported: [' + supportedSampleCounts(ct.format).join(', ') + '] } }',
          'target ' + ci + ': ' + ct.format + ' does not support sample_count ' + multisample.count +
            ' (guaranteed counts: ' + supportedSampleCounts(ct.format).join(', ') + ')',
          { variant: 'ColorState', inner: 'InvalidSampleCount' }
        );
      }
      pass(
        'target ' + ci + ': ' + ct.format + ' · write_mask ' + ct.writeMask + ' · blend ' + ct.blend +
          ' · ' + (ct.blend === 'none' ? 'no blend checks' : 'BLENDABLE')
      );

      // 4g. Blend factors.
      var usedDual = false;
      if (ct.blend !== 'none') {
        var blend = BLEND_STATES[ct.blend];
        var components = [
          { name: 'color', c: blend.color },
          { name: 'alpha', c: blend.alpha }
        ];
        for (var cm = 0; cm < components.length; cm++) {
          var component = components[cm].c;
          var factors = [
            { name: 'src_factor', f: component.src },
            { name: 'dst_factor', f: component.dst }
          ];
          for (var fk = 0; fk < factors.length; fk++) {
            var factor = factors[fk].f;
            if (DUAL_SOURCE_FACTORS.indexOf(factor) !== -1) {
              if (!caps.dualSourceBlending) {
                return fail(
                  'MissingCapability',
                  'MissingCapability(DualSourceBlending)',
                  'target ' + ci + ': blend factor ' + factor + ' requires Features::DUAL_SOURCE_BLENDING, which is not enabled',
                  { variant: 'MissingCapability', inner: 'DualSourceBlending' }
                );
              }
              if (ci === 0) {
                usedDual = true;
              } else {
                return fail(
                  'ColorState::BlendFactorOnUnsupportedTarget',
                  'ColorState { target: ' + ci + ', error: BlendFactorOnUnsupportedTarget { factor: ' + factor +
                    ', target: ' + ci + ' } }',
                  'target ' + ci + ': blend factor ' + factor + ' (second blend source) is only allowed on target 0',
                  { variant: 'ColorState', inner: 'BlendFactorOnUnsupportedTarget' }
                );
              }
            }
            if ((component.op === 'Min' || component.op === 'Max') && factor !== 'One') {
              return fail(
                'ColorState::InvalidMinMaxBlendFactor',
                'ColorState { target: ' + ci + ', error: InvalidMinMaxBlendFactor { factor: ' + factor +
                  ', target: ' + ci + ' } }',
                'target ' + ci + ': ' + component.op + ' blend operation requires factor One; got ' + factor,
                { variant: 'ColorState', inner: 'InvalidMinMaxBlendFactor' }
              );
            }
          }
        }
        if (usedDual) dualSourceBlending = true;
        pass('target ' + ci + ': ' + BLEND_LABELS[ct.blend] + ' factors and operations allowed');
      } else {
        pass('target ' + ci + ': blend none (no factor checks)');
      }
    }

    // 5. Dual-source blending with multiple color target slots.
    if (dualSourceBlending && targets.length > 1) {
      return fail(
        'DualSourceBlendingWithMultipleColorTargets',
        'DualSourceBlendingWithMultipleColorTargets { count: ' + targets.length + ' }',
        'target 0 uses a second blend source but ' + targets.length + ' color target slots are present'
      );
    }
    pass(dualSourceBlending ? 'dual-source blending on a single target slot' : 'dual-source blending not used');

    // 6. Color attachment bytes per sample.
    var totalBytes = 0;
    for (var by = 0; by < usedTargets.length; by++) {
      var bfmt = formatMeta(targets[usedTargets[by]].format);
      if (bfmt.byteCost === null || bfmt.alignment === null) {
        return fail(
          'ColorAttachment::UnsupportedTargetFormat',
          'ColorAttachment(UnsupportedTargetFormat(' + targets[usedTargets[by]].format + '))',
          'target ' + usedTargets[by] + ': ' + targets[usedTargets[by]].format +
            ' has no target pixel byte cost or component alignment',
          { variant: 'ColorAttachment', inner: 'UnsupportedTargetFormat' }
        );
      }
      var remainder = totalBytes % bfmt.alignment;
      if (remainder !== 0) totalBytes += bfmt.alignment - remainder;
      totalBytes += bfmt.byteCost;
    }
    if (totalBytes > limits.maxColorAttachmentBytesPerSample) {
      return fail(
        'ColorAttachment::TooManyBytesPerSample',
        'ColorAttachment(TooManyBytesPerSample { total: ' + totalBytes + ', limit: ' +
          limits.maxColorAttachmentBytesPerSample + ' })',
        'color targets need ' + totalBytes + ' bytes per sample, above max_color_attachment_bytes_per_sample ' +
          limits.maxColorAttachmentBytesPerSample,
        { variant: 'ColorAttachment', inner: 'TooManyBytesPerSample' }
      );
    }
    pass(totalBytes + ' bytes per sample ≤ ' + limits.maxColorAttachmentBytesPerSample);

    // 7. Depth/stencil state (including depth bias gates).
    if (depthStencil !== null) {
      var ds = depthStencil;
      if (!isDepthStencilFormat(ds.format)) {
        return fail(
          'DepthStencilState::FormatNotDepthOrStencil',
          'DepthStencilState(FormatNotDepthOrStencil(' + ds.format + '))',
          ds.format + ' is neither a depth nor a stencil format',
          { variant: 'DepthStencilState', inner: 'FormatNotDepthOrStencil' }
        );
      }
      var dsMissing = formatMeta(ds.format).requiredFeature & ~features;
      if (dsMissing !== 0) {
        return fail(
          'MissingFeatures',
          'MissingFeatures(' + featureNames(dsMissing).join(' | ') + ')',
          ds.format + ' requires ' + featureNames(dsMissing).join(' | ') + ', which is not enabled'
        );
      }
      if ((formatMeta(ds.format).allowedUsages & USAGE.RENDER_ATTACHMENT) === 0) {
        return fail(
          'DepthStencilState::FormatNotRenderable',
          'DepthStencilState(FormatNotRenderable(' + ds.format + '))',
          ds.format + ' is not allowed as a render attachment',
          { variant: 'DepthStencilState', inner: 'FormatNotRenderable' }
        );
      }

      var dsMeta = formatMeta(ds.format);
      var stencil = stencilFromMode(ds.stencil);
      var hasDepth = dsMeta.depth;
      var hasStencil = dsMeta.stencil;
      if (hasDepth) {
        if (ds.depthWriteEnabled === null || ds.depthWriteEnabled === undefined) {
          return fail(
            'DepthStencilState::MissingDepthWriteEnabled',
            'DepthStencilState(MissingDepthWriteEnabled(' + ds.format + '))',
            ds.format + ' has a depth aspect, so depth_write_enabled must be Some(_); it is unset',
            { variant: 'DepthStencilState', inner: 'MissingDepthWriteEnabled' }
          );
        }
        var compareRequired =
          ds.depthWriteEnabled === true ||
          stencil.front.depthFailOp !== 'Keep' ||
          stencil.back.depthFailOp !== 'Keep';
        if (compareRequired && (ds.depthCompare === null || ds.depthCompare === undefined)) {
          return fail(
            'DepthStencilState::MissingDepthCompare',
            'DepthStencilState(MissingDepthCompare(' + ds.format + '))',
            'depth comparison is required when depth_write_enabled is true or a stencil face\'s depth_fail_op is not Keep',
            { variant: 'DepthStencilState', inner: 'MissingDepthCompare' }
          );
        }
      } else if (depthIsEnabled(ds, ds.depthCompare === undefined ? null : ds.depthCompare, ds.depthWriteEnabled === true)) {
        return fail(
          'DepthStencilState::FormatNotDepth',
          'DepthStencilState(FormatNotDepth(' + ds.format + '))',
          ds.format + ' has no depth aspect but depth testing/writing is enabled',
          { variant: 'DepthStencilState', inner: 'FormatNotDepth' }
        );
      }

      if (stencilIsEnabled(stencil) && !hasStencil) {
        return fail(
          'DepthStencilState::FormatNotStencil',
          'DepthStencilState(FormatNotStencil(' + ds.format + '))',
          'stencil testing is enabled but ' + ds.format + ' has no stencil aspect',
          { variant: 'DepthStencilState', inner: 'FormatNotStencil' }
        );
      }

      if (multisample.count > 1 && !sampleCountSupported(ds.format, multisample.count)) {
        return fail(
          'DepthStencilState::InvalidSampleCount',
          'DepthStencilState(InvalidSampleCount { count: ' + multisample.count + ', format: ' + ds.format +
            ', supported: [' + supportedSampleCounts(ds.format).join(', ') + '] })',
          ds.format + ' does not support sample_count ' + multisample.count +
            ' (guaranteed counts: ' + supportedSampleCounts(ds.format).join(', ') + ')',
          { variant: 'DepthStencilState', inner: 'InvalidSampleCount' }
        );
      }
      pass(
        ds.format + ' · depth_write_enabled ' + ds.depthWriteEnabled + ' · depth_compare ' + ds.depthCompare +
          ' · stencil ' + ds.stencil
      );

      // 7b. Depth bias clamp capability.
      if (ds.bias.clamp !== 0 && !caps.depthBiasClamp) {
        return fail(
          'MissingCapability',
          'MissingCapability(DepthBiasClamp)',
          'bias.clamp ' + ds.bias.clamp + ' requires DownlevelFlags::DEPTH_BIAS_CLAMP, which is not enabled'
        );
      }
      pass(ds.bias.clamp === 0 ? 'bias.clamp is 0' : 'bias.clamp ' + ds.bias.clamp + ' with DEPTH_BIAS_CLAMP');

      // 7c. Depth bias topology.
      var biasEnabled = ds.bias.constant !== 0 || ds.bias.slopeScale !== 0;
      if ((biasEnabled || ds.bias.clamp !== 0) && !isTriangleTopology(primitive.topology)) {
        return fail(
          'DepthStencilState::DepthBiasWithIncompatibleTopology',
          'DepthStencilState(DepthBiasWithIncompatibleTopology(' + primitive.topology + '))',
          'depth bias is enabled (or bias.clamp is non-zero) but topology ' + primitive.topology + ' is not a triangle topology',
          { variant: 'DepthStencilState', inner: 'DepthBiasWithIncompatibleTopology' }
        );
      }
      pass(
        biasEnabled || ds.bias.clamp !== 0
          ? 'bias active on triangle topology ' + primitive.topology
          : 'depth bias is zero'
      );
    } else {
      pass('no depth/stencil state');
      pass('no depth bias state');
      pass('no depth bias state');
    }

    // 8. At least one target specified.
    if (depthStencil === null && usedTargets.length === 0) {
      return fail(
        'NoTargetSpecified',
        'NoTargetSpecified',
        'neither a colour target nor a depth/stencil state is specified'
      );
    }
    pass((usedTargets.length ? usedTargets.length + ' colour target(s)' : 'no colour target') +
      (depthStencil !== null ? ' + depth/stencil state' : ''));

    // 9. Pipeline-wide sample count validity (last).
    if (multisample.count === 0 || multisample.count > 32 || !isPowerOfTwo(multisample.count)) {
      return fail(
        'InvalidSampleCount',
        'InvalidSampleCount(' + multisample.count + ')',
        'multisample.count ' + multisample.count + ' must be a non-zero power of two at most 32'
      );
    }
    pass('multisample.count ' + multisample.count + ' is valid');

    return { verdict: 'accept', error: null, trace: trace, facts: facts };
  }

  /* ========================================================================
     5. Presets
     ======================================================================== */

  function viewPresetState(overrides) {
    var state = {
      textureFormat: 'Rgba8Unorm',
      textureDimension: 'D2',
      width: 64,
      height: 64,
      layers: 1,
      mips: 1,
      samples: 1,
      textureUsage: 'render-binding',
      viewFormat: '',
      viewDimension: '',
      aspect: 'All',
      baseMip: 0,
      mipCount: '',
      baseLayer: 0,
      layerCount: '',
      viewUsage: '',
      swizzle: 'identity',
      swizzleFeature: false,
      multisampleArray: false,
      multiview: false,
      viewFormats: ''
    };
    if (overrides) {
      for (var key in overrides) {
        if (has(overrides, key)) state[key] = overrides[key];
      }
    }
    return state;
  }

  var VIEW_PRESETS = Object.freeze({
    'valid-rgba8': {
      label: 'valid RGBA8 view',
      state: Object.freeze(viewPresetState())
    },
    'srgb-reinterpret': {
      label: 'sRGB reinterpret (listed)',
      state: Object.freeze(viewPresetState({ viewFormat: 'Rgba8UnormSrgb', viewFormats: 'Rgba8UnormSrgb' }))
    },
    'reinterpret-unlisted': {
      label: 'sRGB reinterpret (not listed)',
      state: Object.freeze(viewPresetState({ viewFormat: 'Rgba8UnormSrgb' }))
    },
    'mip-chain-view': {
      label: 'full mip chain (not renderable)',
      state: Object.freeze(viewPresetState({ mips: 4 }))
    },
    'cube-view': {
      label: 'cube view, 6 layers',
      state: Object.freeze(viewPresetState({ layers: 6, viewDimension: 'Cube' }))
    },
    'cube-nonsquare': {
      label: 'cube on non-square texture',
      state: Object.freeze(viewPresetState({ height: 32, layers: 6, viewDimension: 'Cube' }))
    },
    'mip-overrun': {
      label: 'mip range past base',
      state: Object.freeze(viewPresetState({ mips: 1, mipCount: 3 }))
    },
    'msaa-d2array': {
      label: 'MSAA array view (no feature)',
      state: Object.freeze(viewPresetState({ layers: 2, samples: 4, mips: 1, viewDimension: 'D2Array' }))
    },
    'swizzle-no-feature': {
      label: 'swizzle without feature',
      state: Object.freeze(viewPresetState({ mips: 1, swizzle: 'bgra', swizzleFeature: false }))
    },
    'depth-aspect': {
      label: 'depth aspect of D24S8',
      state: Object.freeze(viewPresetState({ textureFormat: 'Depth24PlusStencil8', aspect: 'DepthOnly', mips: 1 }))
    },
    'nv12-plane0': {
      label: 'NV12 plane 0 view',
      state: Object.freeze(viewPresetState({ textureFormat: 'NV12', aspect: 'Plane0', mips: 2, mipCount: 1 }))
    },
    'transient-narrowed': {
      label: 'transient texture, narrowed usage',
      state: Object.freeze(
        viewPresetState({ textureUsage: 'transient', viewUsage: 'RENDER_ATTACHMENT', mips: 1 })
      )
    },
    'srgb-storage': {
      label: 'storage view of sRGB format',
      state: Object.freeze(
        viewPresetState({
          textureFormat: 'Rgba8UnormSrgb',
          textureUsage: 'storage-binding',
          viewUsage: 'STORAGE_BINDING',
          mips: 1
        })
      )
    },
    'invalid-aspect': {
      label: 'invalid aspect for format',
      state: Object.freeze(viewPresetState({ mips: 1, aspect: 'DepthOnly' }))
    }
  });

  function vertexAttribute(format, offset, location) {
    return { format: format, offset: offset, location: location };
  }

  function vertexBuffer(stride, stepMode, attributes, enabled) {
    return {
      enabled: enabled !== false,
      stride: stride,
      stepMode: stepMode || 'Vertex',
      attributes: attributes || []
    };
  }

  function vertexPresetState(overrides) {
    var state = {
      feature64: false,
      buffers: [
        vertexBuffer(20, 'Vertex', [vertexAttribute('Float32x3', 0, 0), vertexAttribute('Float32x2', 12, 1)])
      ]
    };
    if (overrides) {
      for (var key in overrides) {
        if (has(overrides, key)) state[key] = overrides[key];
      }
    }
    return state;
  }

  var NINE_BUFFERS = [];
  for (var nb = 0; nb < 8; nb++) NINE_BUFFERS.push(vertexBuffer(4, 'Vertex', []));
  NINE_BUFFERS.push(vertexBuffer(4, 'Vertex', [], false));

  var VERTEX_PRESETS = Object.freeze({
    'valid-interleaved': {
      label: 'valid interleaved layout',
      state: Object.freeze(vertexPresetState())
    },
    'valid-instanced': {
      label: 'vertex + instanced buffers',
      state: Object.freeze(
        vertexPresetState({
          buffers: [
            vertexBuffer(24, 'Vertex', [vertexAttribute('Float32x3', 0, 0), vertexAttribute('Float32x3', 12, 1)]),
            vertexBuffer(16, 'Instance', [vertexAttribute('Float32x4', 0, 2)])
          ]
        })
      )
    },
    'zero-stride': {
      label: 'zero stride (bounded by limit)',
      state: Object.freeze(vertexPresetState({ buffers: [vertexBuffer(0, 'Vertex', [vertexAttribute('Float32x3', 0, 0)])] }))
    },
    'unaligned-stride': {
      label: 'unaligned stride (18)',
      state: Object.freeze(vertexPresetState({ buffers: [vertexBuffer(18, 'Vertex', [vertexAttribute('Float32x3', 0, 0)])] }))
    },
    'stride-too-large': {
      label: 'stride 2052 > 2048',
      state: Object.freeze(vertexPresetState({ buffers: [vertexBuffer(2052, 'Vertex', [vertexAttribute('Float32x3', 0, 0)])] }))
    },
    'attribute-overrun': {
      label: 'attribute past stride',
      state: Object.freeze(vertexPresetState({ buffers: [vertexBuffer(20, 'Vertex', [vertexAttribute('Float32x3', 12, 0)])] }))
    },
    'misaligned-offset': {
      label: 'misaligned attribute offset',
      state: Object.freeze(vertexPresetState({ buffers: [vertexBuffer(20, 'Vertex', [vertexAttribute('Float32x2', 2, 0)])] }))
    },
    'duplicate-location': {
      label: 'duplicate location across buffers',
      state: Object.freeze(
        vertexPresetState({
          buffers: [
            vertexBuffer(12, 'Vertex', [vertexAttribute('Float32x3', 0, 0)]),
            vertexBuffer(8, 'Vertex', [vertexAttribute('Float32x2', 0, 0)])
          ]
        })
      )
    },
    'float64-without-feature': {
      label: 'Float64 without feature',
      state: Object.freeze(
        vertexPresetState({ buffers: [vertexBuffer(16, 'Vertex', [vertexAttribute('Float64x2', 0, 0)])] })
      )
    },
    'location-over-limit': {
      label: 'shader location 16',
      state: Object.freeze(
        vertexPresetState({ buffers: [vertexBuffer(16, 'Vertex', [vertexAttribute('Float32x4', 0, 16)])] })
      )
    },
    'nine-buffers': {
      label: '9 slots (one None) > 8',
      state: Object.freeze(vertexPresetState({ buffers: NINE_BUFFERS.map(cloneVertexBuffer) }))
    }
  });

  function colorTarget(format, writeMask, blend) {
    return {
      enabled: true,
      format: format || 'Rgba8Unorm',
      writeMask: writeMask === undefined ? 15 : writeMask,
      blend: blend || 'none'
    };
  }

  function depthPreset(overrides) {
    var state = emptyDepthState();
    state.enabled = true;
    if (overrides) {
      for (var key in overrides) {
        if (has(overrides, key)) state[key] = overrides[key];
      }
    }
    return state;
  }

  function pipePresetState(overrides) {
    var state = {
      topology: 'TriangleList',
      stripIndexFormat: '',
      frontFace: 'Ccw',
      cullMode: 'None',
      polygonMode: 'Fill',
      unclippedDepth: false,
      conservative: false,
      sampleCount: 1,
      colorTargets: [colorTarget('Rgba8Unorm', 15, 'none')],
      depthStencil: emptyDepthState(),
      caps: defaultCapabilities()
    };
    if (overrides) {
      for (var key in overrides) {
        if (has(overrides, key)) state[key] = overrides[key];
      }
    }
    return state;
  }

  function capsWith(overrides) {
    var c = defaultCapabilities();
    if (overrides) {
      for (var key in overrides) {
        if (has(overrides, key)) c[key] = !!overrides[key];
      }
    }
    return c;
  }

  var NINE_TARGETS = [];
  for (var nt = 0; nt < 9; nt++) NINE_TARGETS.push(colorTarget('Rgba8Unorm', 15, 'none'));
  var FIVE_FLOAT_TARGETS = [];
  for (var ft = 0; ft < 5; ft++) FIVE_FLOAT_TARGETS.push(colorTarget('Rgba16Float', 15, 'none'));
  var FIVE_RGBA8_TARGETS = [];
  for (var rt = 0; rt < 5; rt++) FIVE_RGBA8_TARGETS.push(colorTarget('Rgba8Unorm', 15, 'none'));
  var EIGHT_RGBA8_TARGETS = [];
  for (var et = 0; et < 8; et++) EIGHT_RGBA8_TARGETS.push(colorTarget('Rgba8Unorm', 15, 'none'));

  var PIPELINE_PRESETS = Object.freeze({
    'valid-triangle': {
      label: 'valid triangle + RGBA8 target',
      state: Object.freeze(pipePresetState({ cullMode: 'Back' }))
    },
    'valid-strip-depth': {
      label: 'valid strip + depth 24',
      state: Object.freeze(
        pipePresetState({
          topology: 'TriangleStrip',
          stripIndexFormat: 'Uint16',
          cullMode: 'Back',
          colorTargets: [colorTarget('Rgba8UnormSrgb', 15, 'none')],
          depthStencil: depthPreset({ format: 'Depth24Plus', depthWriteEnabled: 'true', depthCompare: 'Less' })
        })
      )
    },
    'strip-index-on-list': {
      label: 'strip index on TriangleList',
      state: Object.freeze(pipePresetState({ topology: 'TriangleList', stripIndexFormat: 'Uint16' }))
    },
    'unclipped-no-feature': {
      label: 'unclipped depth, no feature',
      state: Object.freeze(pipePresetState({ unclippedDepth: true }))
    },
    'conservative-nonfill': {
      label: 'conservative + Line polygon',
      state: Object.freeze(
        pipePresetState({
          polygonMode: 'Line',
          conservative: true,
          caps: capsWith({ polygonModeLine: true, conservativeRasterization: true })
        })
      )
    },
    'no-targets': {
      label: 'no color target, no depth',
      state: Object.freeze(
        pipePresetState({ colorTargets: [{ enabled: false, format: 'Rgba8Unorm', writeMask: 15, blend: 'none' }] })
      )
    },
    'max-color-targets': {
      label: '9 color targets > 8',
      state: Object.freeze(pipePresetState({ colorTargets: NINE_TARGETS.map(function (t) { return colorTarget(t.format, t.writeMask, t.blend); }) }))
    },
    'bytes-per-sample': {
      label: '5 x Rgba8Unorm = 40 B > 32',
      state: Object.freeze(pipePresetState({ colorTargets: FIVE_RGBA8_TARGETS.map(function (t) { return colorTarget(t.format, t.writeMask, t.blend); }) }))
    },
    'bytes-per-sample-eight': {
      label: '8 x Rgba8Unorm = 64 B > 32',
      state: Object.freeze(pipePresetState({ colorTargets: EIGHT_RGBA8_TARGETS.map(function (t) { return colorTarget(t.format, t.writeMask, t.blend); }) }))
    },
    'bytes-per-sample-float': {
      label: '5 x Rgba16Float = 40 B > 32',
      state: Object.freeze(pipePresetState({ colorTargets: FIVE_FLOAT_TARGETS.map(function (t) { return colorTarget(t.format, t.writeMask, t.blend); }) }))
    },
    'independent-blend': {
      label: 'write masks differ, no independent blend',
      state: Object.freeze(
        pipePresetState({
          colorTargets: [colorTarget('Rgba8Unorm', 15, 'none'), colorTarget('Rgba8Unorm', 7, 'none')],
          caps: capsWith({ independentBlend: false })
        })
      )
    },
    'msaa-x8': {
      label: 'sample count 8 (x8 not guaranteed)',
      state: Object.freeze(pipePresetState({ sampleCount: 8 }))
    },
    'msaa-zero': {
      label: 'sample count 0',
      state: Object.freeze(pipePresetState({ sampleCount: 0 }))
    },
    'dual-source-two-targets': {
      label: 'dual-source + 2 targets',
      state: Object.freeze(
        pipePresetState({
          colorTargets: [colorTarget('Rgba8Unorm', 15, 'dual-source'), colorTarget('Rgba8Unorm', 15, 'none')],
          caps: capsWith({ dualSourceBlending: true })
        })
      )
    },
    'depth-missing-write': {
      label: 'depth_write_enabled unset',
      state: Object.freeze(
        pipePresetState({ depthStencil: depthPreset({ format: 'Depth24Plus', depthCompare: 'Less' }) })
      )
    },
    'depth-write-no-compare': {
      label: 'depth writes without compare',
      state: Object.freeze(
        pipePresetState({ depthStencil: depthPreset({ format: 'Depth24Plus', depthWriteEnabled: 'true' }) })
      )
    },
    'stencil-on-depth-only': {
      label: 'stencil on Depth24Plus',
      state: Object.freeze(
        pipePresetState({
          depthStencil: depthPreset({ format: 'Depth24Plus', depthWriteEnabled: 'false', stencil: 'enabled' })
        })
      )
    },
    'blend-on-depth-format': {
      label: 'blend on Depth24Plus target',
      state: Object.freeze(pipePresetState({ colorTargets: [colorTarget('Depth24Plus', 15, 'alpha')] }))
    },
    'write-mask-unknown': {
      label: 'write mask with unknown bits',
      state: Object.freeze(pipePresetState({ colorTargets: [colorTarget('Rgba8Unorm', 31, 'none')] }))
    },
    'depth-bias-non-triangle': {
      label: 'depth bias on LineList',
      state: Object.freeze(
        pipePresetState({
          topology: 'LineList',
          depthStencil: depthPreset({
            format: 'Depth24Plus',
            depthWriteEnabled: 'true',
            depthCompare: 'Less',
            biasConstant: 1
          })
        })
      )
    }
  });

  /* ========================================================================
     6. State <-> model-input adapters, normalizers and preset runners
     ======================================================================== */

  function cloneViewState(source) {
    var state = viewPresetState();
    if (source && typeof source === 'object') {
      for (var key in state) {
        if (has(source, key)) state[key] = source[key];
      }
    }
    return state;
  }

  function normalizeViewState(raw) {
    var d = cloneViewState(VIEW_PRESETS['valid-rgba8'].state);
    if (!raw || typeof raw !== 'object') return d;
    if (has(FORMATS, raw.textureFormat)) d.textureFormat = raw.textureFormat;
    if (TEXTURE_DIMENSION_NAMES.indexOf(raw.textureDimension) !== -1) d.textureDimension = raw.textureDimension;
    if (has(raw, 'width')) d.width = toU32(raw.width);
    if (has(raw, 'height')) d.height = toU32(raw.height);
    if (has(raw, 'layers')) d.layers = toU32(raw.layers);
    if (has(raw, 'mips')) d.mips = toU32(raw.mips);
    if (has(raw, 'samples')) d.samples = toU32(raw.samples);
    if (VIEW_TEXTURE_USAGE_KEYS.indexOf(raw.textureUsage) !== -1) d.textureUsage = raw.textureUsage;
    d.viewFormat = has(FORMATS, raw.viewFormat) ? raw.viewFormat : '';
    d.viewDimension = VIEW_DIMENSION_NAMES.indexOf(raw.viewDimension) !== -1 ? raw.viewDimension : '';
    if (ASPECT_NAMES.indexOf(raw.aspect) !== -1) d.aspect = raw.aspect;
    if (has(raw, 'baseMip')) d.baseMip = toU32(raw.baseMip);
    if (has(raw, 'baseLayer')) d.baseLayer = toU32(raw.baseLayer);
    d.mipCount = raw.mipCount === '' || raw.mipCount === null || raw.mipCount === undefined ? '' : toU32(raw.mipCount);
    d.layerCount =
      raw.layerCount === '' || raw.layerCount === null || raw.layerCount === undefined ? '' : toU32(raw.layerCount);
    d.viewUsage = VIEW_VIEW_USAGE_KEYS.indexOf(raw.viewUsage) !== -1 ? raw.viewUsage : '';
    if (SWIZZLE_NAMES.indexOf(raw.swizzle) !== -1) d.swizzle = raw.swizzle;
    d.swizzleFeature = !!raw.swizzleFeature;
    d.multisampleArray = !!raw.multisampleArray;
    d.multiview = !!raw.multiview;
    d.viewFormats = has(FORMATS, raw.viewFormats) ? raw.viewFormats : '';
    return d;
  }

  function viewInputFromState(state) {
    var s = normalizeViewState(state);
    var features = LAB_FEATURES;
    if (s.swizzleFeature) features |= FEATURE.TEXTURE_COMPONENT_SWIZZLE;
    if (s.multisampleArray) features |= FEATURE.MULTISAMPLE_ARRAY;
    if (s.multiview) features |= FEATURE.MULTIVIEW;
    return {
      texture: {
        format: s.textureFormat,
        dimension: s.textureDimension,
        width: s.width,
        height: s.height,
        layers: s.layers,
        mipLevelCount: s.mips,
        sampleCount: s.samples,
        usage: VIEW_TEXTURE_USAGES[s.textureUsage]
      },
      view: {
        format: s.viewFormat || null,
        dimension: s.viewDimension || null,
        usage: s.viewUsage ? VIEW_VIEW_USAGES[s.viewUsage] : null,
        aspect: s.aspect,
        baseMipLevel: s.baseMip,
        mipLevelCount: s.mipCount === '' ? null : s.mipCount,
        baseArrayLayer: s.baseLayer,
        arrayLayerCount: s.layerCount === '' ? null : s.layerCount,
        swizzle: s.swizzle
      },
      viewFormats: s.viewFormats ? [s.viewFormats] : [],
      features: features
    };
  }

  function runViewPreset(name) {
    var preset = VIEW_PRESETS[name] || VIEW_PRESETS['valid-rgba8'];
    return validateTextureView(viewInputFromState(preset.state));
  }

  function cloneVertexState(source) {
    var state = { feature64: false, buffers: [] };
    if (source && typeof source === 'object') {
      state.feature64 = !!source.feature64;
      var buffers = Array.isArray(source.buffers) ? source.buffers : [];
      for (var i = 0; i < buffers.length; i++) state.buffers.push(cloneVertexBuffer(buffers[i]));
    }
    return state;
  }

  function normalizeVertexState(raw) {
    var d = cloneVertexState(VERTEX_PRESETS['valid-interleaved'].state);
    if (!raw || typeof raw !== 'object') return d;
    d.feature64 = !!raw.feature64;
    if (Array.isArray(raw.buffers)) {
      var out = [];
      for (var i = 0; i < raw.buffers.length && i < 24; i++) {
        var b = raw.buffers[i];
        if (!b || typeof b !== 'object') {
          out.push({ enabled: false, stride: 0, stepMode: 'Vertex', attributes: [] });
          continue;
        }
        var attributes = [];
        var rawAttributes = Array.isArray(b.attributes) ? b.attributes : [];
        for (var j = 0; j < rawAttributes.length && j < 32; j++) {
          var a = rawAttributes[j] || {};
          attributes.push({
            format: has(VERTEX_FORMAT_SIZES, a.format) ? a.format : 'Float32x3',
            offset: toU32(a.offset),
            location: toU32(a.location !== undefined ? a.location : a.shaderLocation)
          });
        }
        out.push({
          enabled: b.enabled !== false,
          stride: toU32(b.stride !== undefined ? b.stride : b.arrayStride),
          stepMode: b.stepMode === 'Instance' ? 'Instance' : 'Vertex',
          attributes: attributes
        });
      }
      d.buffers = out;
    }
    return d;
  }

  function vertexInputFromState(state) {
    var s = normalizeVertexState(state);
    return {
      buffers: s.buffers.map(function (b) {
        if (!b.enabled) return null;
        return {
          arrayStride: b.stride,
          stepMode: b.stepMode,
          attributes: b.attributes.map(function (a) {
            return { format: a.format, offset: a.offset, shaderLocation: a.location };
          })
        };
      }),
      features: LAB_FEATURES | (s.feature64 ? FEATURE.VERTEX_ATTRIBUTE_64BIT : 0)
    };
  }

  function runVertexPreset(name) {
    var preset = VERTEX_PRESETS[name] || VERTEX_PRESETS['valid-interleaved'];
    return validateVertexLayout(vertexInputFromState(preset.state));
  }

  function clonePipelineState(source) {
    var state = pipePresetState();
    if (source && typeof source === 'object') {
      for (var key in state) {
        if (!has(source, key)) continue;
        if (key === 'colorTargets') {
          state.colorTargets = Array.isArray(source.colorTargets)
            ? source.colorTargets.map(cloneColorTarget)
            : state.colorTargets;
        } else if (key === 'depthStencil') {
          state.depthStencil = cloneDepthState(source.depthStencil);
        } else if (key === 'caps') {
          state.caps = cloneCapabilities(source.caps);
        } else {
          state[key] = source[key];
        }
      }
    }
    return state;
  }

  function normalizePipelineState(raw) {
    var d = clonePipelineState(PIPELINE_PRESETS['valid-triangle'].state);
    if (!raw || typeof raw !== 'object') return d;
    if (TOPOLOGY_NAMES.indexOf(raw.topology) !== -1) d.topology = raw.topology;
    if (STRIP_INDEX_NAMES.indexOf(raw.stripIndexFormat) !== -1) d.stripIndexFormat = raw.stripIndexFormat;
    if (FRONT_FACE_NAMES.indexOf(raw.frontFace) !== -1) d.frontFace = raw.frontFace;
    if (CULL_MODE_NAMES.indexOf(raw.cullMode) !== -1) d.cullMode = raw.cullMode;
    if (POLYGON_MODE_NAMES.indexOf(raw.polygonMode) !== -1) d.polygonMode = raw.polygonMode;
    d.unclippedDepth = !!raw.unclippedDepth;
    d.conservative = !!raw.conservative;
    d.sampleCount = toU32(raw.sampleCount === undefined ? 1 : raw.sampleCount);
    if (Array.isArray(raw.colorTargets)) {
      var targets = [];
      for (var i = 0; i < raw.colorTargets.length && i < 12; i++) {
        var t = raw.colorTargets[i];
        if (t === null || t === undefined) {
          targets.push({ enabled: false, format: 'Rgba8Unorm', writeMask: 15, blend: 'none' });
          continue;
        }
        targets.push(cloneColorTarget(t));
      }
      d.colorTargets = targets;
    }
    d.depthStencil = cloneDepthState(raw.depthStencil);
    d.caps = cloneCapabilities(raw.caps);
    return d;
  }

  function pipelineInputFromState(state) {
    var s = normalizePipelineState(state);
    var ds = s.depthStencil;
    return {
      primitive: {
        topology: s.topology,
        stripIndexFormat: s.stripIndexFormat === '' ? null : s.stripIndexFormat,
        frontFace: s.frontFace,
        cullMode: s.cullMode,
        unclippedDepth: s.unclippedDepth,
        polygonMode: s.polygonMode,
        conservative: s.conservative
      },
      multisample: { count: s.sampleCount },
      colorTargets: s.colorTargets.map(function (t) {
        if (!t.enabled) return null;
        return { format: t.format, writeMask: t.writeMask, blend: t.blend === 'none' ? null : t.blend };
      }),
      depthStencil: ds.enabled
        ? {
            format: ds.format,
            depthWriteEnabled:
              ds.depthWriteEnabled === 'unset' ? null : ds.depthWriteEnabled === 'true',
            depthCompare: ds.depthCompare === 'unset' ? null : ds.depthCompare,
            stencil: ds.stencil,
            bias: { constant: ds.biasConstant, slopeScale: ds.biasSlopeScale, clamp: ds.biasClamp }
          }
        : null,
      capabilities: s.caps,
      features: LAB_FEATURES
    };
  }

  function runPipelinePreset(name) {
    var preset = PIPELINE_PRESETS[name] || PIPELINE_PRESETS['valid-triangle'];
    return validateRenderPipeline(pipelineInputFromState(preset.state));
  }

  /* ========================================================================
     7. Public model API (also used by the Node self-test harness)
     ======================================================================== */

  var api = {
    USAGE: USAGE,
    USAGE_ORDER: USAGE_ORDER,
    FEATURE: FEATURE,
    LAB_FEATURES: LAB_FEATURES,
    FORMATS: FORMATS,
    FORMAT_NAMES: FORMAT_NAMES,
    ASPECT_NAMES: ASPECT_NAMES,
    VIEW_DIMENSION_NAMES: VIEW_DIMENSION_NAMES,
    TEXTURE_DIMENSION_NAMES: TEXTURE_DIMENSION_NAMES,
    SWIZZLES: SWIZZLES,
    SWIZZLE_NAMES: SWIZZLE_NAMES,
    VIEW_TEXTURE_USAGES: VIEW_TEXTURE_USAGES,
    VIEW_TEXTURE_USAGE_KEYS: VIEW_TEXTURE_USAGE_KEYS,
    VIEW_VIEW_USAGES: VIEW_VIEW_USAGES,
    VIEW_VIEW_USAGE_KEYS: VIEW_VIEW_USAGE_KEYS,
    VIEW_STEPS: VIEW_STEPS,
    VIEW_PRESETS: VIEW_PRESETS,
    VERTEX_LIMITS: VERTEX_LIMITS,
    VERTEX_FORMAT_SIZES: VERTEX_FORMAT_SIZES,
    VERTEX_FORMAT_NAMES: VERTEX_FORMAT_NAMES,
    VERTEX_PRESETS: VERTEX_PRESETS,
    PIPELINE_LIMITS: PIPELINE_LIMITS,
    TOPOLOGY_NAMES: TOPOLOGY_NAMES,
    FRONT_FACE_NAMES: FRONT_FACE_NAMES,
    CULL_MODE_NAMES: CULL_MODE_NAMES,
    POLYGON_MODE_NAMES: POLYGON_MODE_NAMES,
    COMPARE_NAMES: COMPARE_NAMES,
    STENCIL_MODES: STENCIL_MODES,
    SAMPLE_COUNT_CHOICES: SAMPLE_COUNT_CHOICES,
    BLEND_STATES: BLEND_STATES,
    BLEND_NAMES: BLEND_NAMES,
    BLEND_LABELS: BLEND_LABELS,
    CAPABILITY_NAMES: CAPABILITY_NAMES,
    CAPABILITY_LABELS: CAPABILITY_LABELS,
    CAPABILITY_UPSTREAM: CAPABILITY_UPSTREAM,
    PIPELINE_PRESETS: PIPELINE_PRESETS,
    validateTextureView: validateTextureView,
    validateVertexLayout: validateVertexLayout,
    validateRenderPipeline: validateRenderPipeline,
    viewInputFromState: viewInputFromState,
    vertexInputFromState: vertexInputFromState,
    pipelineInputFromState: pipelineInputFromState,
    normalizeViewState: normalizeViewState,
    normalizeVertexState: normalizeVertexState,
    normalizePipelineState: normalizePipelineState,
    runViewPreset: runViewPreset,
    runVertexPreset: runVertexPreset,
    runPipelinePreset: runPipelinePreset,
    toU32: toU32
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (typeof window !== 'undefined') {
    window.RattleLabs = api;
  }
  if (typeof document === 'undefined') {
    return;
  }

  /* ========================================================================
     8. UI wiring — registers three tabs with docs/demo.js
     ======================================================================== */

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

  function acceptLineHtml(text, warn) {
    return (
      '<p class="accept-line' +
      (warn ? ' is-warn' : '') +
      '"><span class="accept-mark" aria-hidden="true">' +
      (warn ? '!' : '✓') +
      '</span><span>' +
      esc(text) +
      '</span></p>'
    );
  }

  function errorBlockHtml(error) {
    return (
      '<div class="error-block">' +
      '<p class="error-line"><span class="error-prefix error-prefix-block">' +
      esc(error.prefix) +
      '::</span><code class="error-name">' +
      esc(error.name) +
      '</code></p>' +
      '<p class="error-reason">' +
      esc(error.message) +
      '</p>' +
      '<p class="error-payload"><span class="payload-label">payload</span>' +
      esc(error.payload) +
      '</p></div>'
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
      ? 'failed at check ' + failed.step + ' of ' + trace.length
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

  function optionListHtml(names, labels, selected) {
    var html = '';
    for (var i = 0; i < names.length; i++) {
      var name = names[i];
      var label = labels ? labels[name] : name;
      if (label === undefined) label = name;
      html +=
        '<option value="' +
        esc(name) +
        '"' +
        (name === selected ? ' selected' : '') +
        '>' +
        esc(label) +
        '</option>';
    }
    return html;
  }

  function fillSelect(id, entries) {
    var select = byId(id);
    if (!select || select.options.length) return;
    var html = '';
    for (var i = 0; i < entries.length; i++) {
      html +=
        '<option value="' + esc(entries[i][0]) + '">' + esc(entries[i][1]) + '</option>';
    }
    select.innerHTML = html;
  }

  function pad2(n) {
    return (n < 10 ? '0' : '') + n;
  }

  /* ------------------------------------------------------------------------
     8a. Texture View tab
     ------------------------------------------------------------------------ */

  function ensureViewOptions() {
    if (!byId('view-tex-format') || byId('view-tex-format').options.length) return;
    var formatEntries = FORMAT_NAMES.map(function (name) {
      return [name, name];
    });
    fillSelect('view-tex-format', formatEntries);
    fillSelect('view-tex-dim', TEXTURE_DIMENSION_NAMES.map(function (name) { return [name, name]; }));
    fillSelect('view-samples', [1, 2, 4, 8].map(function (n) { return [String(n), String(n)]; }));
    fillSelect(
      'view-tex-usage',
      VIEW_TEXTURE_USAGE_KEYS.map(function (key) { return [key, VIEW_TEXTURE_USAGE_LABELS[key]]; })
    );
    fillSelect('view-format', [['', 'None — aspect default']].concat(formatEntries));
    fillSelect(
      'view-dim',
      [['', 'None — default dimension']].concat(
        VIEW_DIMENSION_NAMES.map(function (name) { return [name, name]; })
      )
    );
    fillSelect('view-aspect', ASPECT_NAMES.map(function (name) { return [name, name]; }));
    fillSelect(
      'view-usage',
      VIEW_VIEW_USAGE_KEYS.map(function (key) {
        return [key, key === '' ? 'None — texture usage' : key];
      })
    );
    fillSelect(
      'view-swizzle',
      SWIZZLE_NAMES.map(function (key) { return [key, SWIZZLES[key].label]; })
    );
    fillSelect('view-view-formats', [['', 'None — not listed']].concat(formatEntries));
  }

  function applyViewToDom(source) {
    ensureViewOptions();
    var s = normalizeViewState(source);
    byId('view-tex-format').value = s.textureFormat;
    byId('view-tex-dim').value = s.textureDimension;
    byId('view-width').value = String(s.width);
    byId('view-height').value = String(s.height);
    byId('view-layers').value = String(s.layers);
    byId('view-mips').value = String(s.mips);
    byId('view-samples').value = String(s.samples);
    byId('view-tex-usage').value = s.textureUsage;
    byId('view-format').value = s.viewFormat;
    byId('view-dim').value = s.viewDimension;
    byId('view-aspect').value = s.aspect;
    byId('view-base-mip').value = String(s.baseMip);
    byId('view-mip-count').value = s.mipCount === '' ? '' : String(s.mipCount);
    byId('view-base-layer').value = String(s.baseLayer);
    byId('view-layer-count').value = s.layerCount === '' ? '' : String(s.layerCount);
    byId('view-usage').value = s.viewUsage;
    byId('view-swizzle').value = s.swizzle;
    byId('view-view-formats').value = s.viewFormats;
    byId('view-swizzle-feature').checked = s.swizzleFeature;
    byId('view-msaa-array').checked = s.multisampleArray;
    byId('view-multiview').checked = s.multiview;
  }

  function readViewFromDom() {
    return normalizeViewState({
      textureFormat: byId('view-tex-format').value,
      textureDimension: byId('view-tex-dim').value,
      width: toU32(byId('view-width').value),
      height: toU32(byId('view-height').value),
      layers: toU32(byId('view-layers').value),
      mips: toU32(byId('view-mips').value),
      samples: toU32(byId('view-samples').value),
      textureUsage: byId('view-tex-usage').value,
      viewFormat: byId('view-format').value,
      viewDimension: byId('view-dim').value,
      aspect: byId('view-aspect').value,
      baseMip: toU32(byId('view-base-mip').value),
      mipCount: String(byId('view-mip-count').value).trim() === '' ? '' : toU32(byId('view-mip-count').value),
      baseLayer: toU32(byId('view-base-layer').value),
      layerCount: String(byId('view-layer-count').value).trim() === '' ? '' : toU32(byId('view-layer-count').value),
      viewUsage: byId('view-usage').value,
      swizzle: byId('view-swizzle').value,
      swizzleFeature: byId('view-swizzle-feature').checked,
      multisampleArray: byId('view-msaa-array').checked,
      multiview: byId('view-multiview').checked,
      viewFormats: byId('view-view-formats').value
    });
  }

  function initView(onChange) {
    ensureViewOptions();
    var form = byId('view-form');
    if (!form) return;
    var handler = function () {
      onChange();
    };
    form.addEventListener('input', handler);
    form.addEventListener('change', handler);
  }

  function viewPresetStateFor(name) {
    if (!VIEW_PRESETS[name]) return null;
    return normalizeViewState(VIEW_PRESETS[name].state);
  }

  function updateViewPresets(source) {
    var key = JSON.stringify(normalizeViewState(source));
    all('[data-lab-preset^="view:"]').forEach(function (button) {
      var name = button.getAttribute('data-lab-preset').slice(5);
      var preset = VIEW_PRESETS[name];
      button.setAttribute(
        'aria-pressed',
        preset && JSON.stringify(normalizeViewState(preset.state)) === key ? 'true' : 'false'
      );
    });
  }

  function viewResultHtml(result) {
    var isPass = result.verdict === 'accept';
    var f = result.facts;
    var html = '<div class="result-card" data-verdict="' + result.verdict + '">';
    html +=
      '<div class="verdict-top">' +
      badgeHtml(isPass) +
      '<span class="verdict-rule">validate_texture_view · src/view.rs</span></div>';
    if (isPass) {
      if (f.renderable) {
        html += acceptLineHtml(
          'View accepted — all ' + result.trace.length + ' ordered checks passed. Render extent ' +
            extentText(f.renderExtent) + '.'
        );
      } else {
        html += acceptLineHtml(
          'View accepted by all ' + result.trace.length +
            ' checks, but the render extent is Err: ' + f.notRenderable + '.',
          true
        );
      }
    } else {
      html += errorBlockHtml(result.error);
    }
    html += '<div class="result-facts"><h4 class="result-subtitle">Resolved fields (TextureViewInfo)</h4><dl class="fact-grid">';
    html += factItem('resolved format', f.resolvedFormat || '—');
    html += factItem('resolved dimension', f.resolvedDimension || '—');
    html += factItem('hal_format', f.halFormat || '—');
    html += factItem('aspects', f.aspects === null ? '—' : aspectsText(f.aspects));
    html += factItem('resolved usage', f.resolvedUsageBits === null ? '—' : usageText(f.resolvedUsageBits), {
      wide: true
    });
    html += factItem(
      'mip range',
      f.mipEnd === null
        ? '—'
        : f.baseMipLevel + '..' + f.mipEnd + '  (' + f.mipLevelCount + ' level' + (f.mipLevelCount === 1 ? '' : 's') + ')'
    );
    html += factItem(
      'layer range',
      f.layerEnd === null
        ? '—'
        : f.baseArrayLayer + '..' + f.layerEnd + '  (' + f.arrayLayerCount + ' layer' + (f.arrayLayerCount === 1 ? '' : 's') + ')'
    );
    html += factItem('sample_count', String(f.sampleCount));
    html += factItem(
      'render extent',
      f.renderable ? extentText(f.renderExtent) : 'not renderable',
      f.renderable ? { accent: true } : { danger: true }
    );
    html += factItem('not-renderable reason', f.notRenderable || '—', f.notRenderable ? { wide: true, danger: true } : null);
    html += factItem('swizzle', swizzleText(f.swizzle), { wide: true });
    html += '</dl></div>';
    html += traceHtml(result.trace);
    html += '</div>';
    return html;
  }

  function viewLiveText(result) {
    if (result.verdict === 'accept') {
      if (result.facts.renderable) {
        return (
          'Accepted: view resolves to ' + result.facts.resolvedFormat + ' ' + result.facts.resolvedDimension +
          ' with render extent ' + extentText(result.facts.renderExtent) + '.'
        );
      }
      return 'Accepted, but the view is not renderable: ' + result.facts.notRenderable + '.';
    }
    return 'Rejected with CreateTextureViewError::' + result.error.name + '. ' + result.error.message;
  }

  function renderView(source) {
    var result = validateTextureView(viewInputFromState(source));
    byId('view-result').innerHTML = viewResultHtml(result);
    byId('view-live').textContent = viewLiveText(result);
  }

  /* ------------------------------------------------------------------------
     8b. Vertex Layout tab
     ------------------------------------------------------------------------ */

  function nextFreeLocation(buffers) {
    var used = [];
    for (var i = 0; i < buffers.length; i++) {
      var attrs = buffers[i].attributes || [];
      for (var j = 0; j < attrs.length; j++) {
        if (used.indexOf(attrs[j].location) === -1) used.push(attrs[j].location);
      }
    }
    for (var loc = 0; loc < VERTEX_LIMITS.maxVertexAttributes; loc++) {
      if (used.indexOf(loc) === -1) return loc;
    }
    return 0;
  }

  function vertexBufferHtml(buffer, index) {
    var html =
      '<section class="entity-card' +
      (buffer.enabled ? '' : ' is-slot-none') +
      '" data-vbuf="' +
      index +
      '" aria-label="Vertex buffer ' +
      index +
      '">';
    html +=
      '<div class="entity-head">' +
      '<span class="entity-title"><span class="entity-index">' +
      pad2(index) +
      '</span> buffer ' +
      index +
      '</span>' +
      '<label class="check check-inline"><input type="checkbox" data-vfield="enabled" id="v-b' +
      index +
      '-enabled"' +
      (buffer.enabled ? ' checked' : '') +
      '><span>slot used (Some)</span></label>' +
      '<button type="button" class="text-btn entity-remove" data-vertex-remove-buffer="' +
      index +
      '" aria-label="Remove vertex buffer ' +
      index +
      '">Remove</button>' +
      '</div>';
    html += '<div class="field-grid field-grid-3">';
    html +=
      '<div class="field"><label class="field-label" for="v-b' +
      index +
      '-stride">array_stride <span class="field-tag">bytes</span></label>' +
      '<input class="control" id="v-b' +
      index +
      '-stride" data-vfield="stride" type="number" inputmode="numeric" min="0" max="4294967295" step="1" value="' +
      buffer.stride +
      '"></div>';
    html +=
      '<div class="field"><label class="field-label" for="v-b' +
      index +
      '-step">step_mode</label><select class="control select" id="v-b' +
      index +
      '-step" data-vfield="stepMode">' +
      optionListHtml(['Vertex', 'Instance'], null, buffer.stepMode) +
      '</select></div>';
    html +=
      '<div class="field field-note"><span class="field-label">slot</span><p class="field-help">' +
      (buffer.enabled
        ? 'Some(layout): stride, attributes and the 64-bit gate apply.'
        : 'None: no stride or attribute checks; the slot still counts toward max_vertex_buffers.') +
      '</p></div>';
    html += '</div>';
    html += '<div class="attr-list">';
    html +=
      '<div class="attr-row attr-row-head" aria-hidden="true"><span>format</span><span>offset</span><span>shader location</span><span></span></div>';
    if (buffer.attributes.length === 0) {
      html += '<p class="attr-empty">No attributes in this buffer.</p>';
    }
    for (var a = 0; a < buffer.attributes.length; a++) {
      var attr = buffer.attributes[a];
      html += '<div class="attr-row" data-vattr="' + a + '">';
      html +=
        '<select class="control select" id="v-b' +
        index +
        '-a' +
        a +
        '-format" data-vattr-field="format" aria-label="Buffer ' +
        index +
        ' attribute ' +
        a +
        ' format">' +
        optionListHtml(VERTEX_FORMAT_NAMES, null, attr.format) +
        '</select>';
      html +=
        '<input class="control" data-vattr-field="offset" aria-label="Buffer ' +
        index +
        ' attribute ' +
        a +
        ' offset in bytes" type="number" inputmode="numeric" min="0" max="4294967295" step="1" value="' +
        attr.offset +
        '">';
      html +=
        '<input class="control" data-vattr-field="location" aria-label="Buffer ' +
        index +
        ' attribute ' +
        a +
        ' shader location" type="number" inputmode="numeric" min="0" max="4294967295" step="1" value="' +
        attr.location +
        '">';
      html +=
        '<button type="button" class="text-btn entity-remove" data-vertex-remove-attr="' +
        a +
        '" data-buffer="' +
        index +
        '" aria-label="Remove buffer ' +
        index +
        ' attribute ' +
        a +
        '">Remove</button>';
      html += '</div>';
    }
    html += '</div>';
    html +=
      '<button type="button" class="add-btn add-btn-small" data-vertex-add-attr="' +
      index +
      '">+ attribute</button>';
    html += '</section>';
    return html;
  }

  function applyVertexToDom(source) {
    var s = normalizeVertexState(source);
    byId('vertex-feature64').checked = s.feature64;
    byId('vertex-buffers').innerHTML = s.buffers.length
      ? s.buffers.map(vertexBufferHtml).join('')
      : '<p class="entity-empty">No vertex buffers. A pipeline with zero vertex buffers is valid — add one to start.</p>';
  }

  function readVertexFromDom() {
    var buffers = all('[data-vbuf]', byId('vertex-buffers')).map(function (card) {
      return {
        enabled: card.querySelector('[data-vfield="enabled"]').checked,
        stride: toU32(card.querySelector('[data-vfield="stride"]').value),
        stepMode: card.querySelector('[data-vfield="stepMode"]').value,
        attributes: all('[data-vattr]', card).map(function (row) {
          return {
            format: row.querySelector('[data-vattr-field="format"]').value,
            offset: toU32(row.querySelector('[data-vattr-field="offset"]').value),
            location: toU32(row.querySelector('[data-vattr-field="location"]').value)
          };
        })
      };
    });
    return normalizeVertexState({ feature64: byId('vertex-feature64').checked, buffers: buffers });
  }

  function initVertex(onChange) {
    var form = byId('vertex-form');
    if (!form) return;
    form.addEventListener('input', function () {
      onChange();
    });
    form.addEventListener('change', function () {
      onChange();
    });
    form.addEventListener('click', function (event) {
      var target = event.target;
      if (!target || !target.closest) return;
      var addBuffer = target.closest('[data-vertex-add-buffer]');
      var addAttr = target.closest('[data-vertex-add-attr]');
      var removeBuffer = target.closest('[data-vertex-remove-buffer]');
      var removeAttr = target.closest('[data-vertex-remove-attr]');
      if (!addBuffer && !addAttr && !removeBuffer && !removeAttr) return;

      var state = readVertexFromDom();
      var focusId = null;

      if (addBuffer) {
        if (state.buffers.length >= 12) return;
        state.buffers.push({
          enabled: true,
          stride: 16,
          stepMode: 'Vertex',
          attributes: [{ format: 'Float32x3', offset: 0, location: nextFreeLocation(state.buffers) }]
        });
        focusId = 'v-b' + (state.buffers.length - 1) + '-stride';
      } else if (addAttr) {
        var bufferIndex = Number(addAttr.getAttribute('data-vertex-add-attr'));
        var buffer = state.buffers[bufferIndex];
        if (!buffer || buffer.attributes.length >= 16) return;
        buffer.attributes.push({
          format: 'Float32x3',
          offset: 0,
          location: nextFreeLocation(state.buffers)
        });
        focusId = 'v-b' + bufferIndex + '-a' + (buffer.attributes.length - 1) + '-format';
      } else if (removeBuffer) {
        var removeIndex = Number(removeBuffer.getAttribute('data-vertex-remove-buffer'));
        state.buffers.splice(removeIndex, 1);
      } else if (removeAttr) {
        var removeBufIndex = Number(removeAttr.getAttribute('data-buffer'));
        var removeAttrIndex = Number(removeAttr.getAttribute('data-vertex-remove-attr'));
        if (!state.buffers[removeBufIndex]) return;
        state.buffers[removeBufIndex].attributes.splice(removeAttrIndex, 1);
      }

      applyVertexToDom(state);
      onChange();
      if (focusId) {
        var focusTarget = byId(focusId);
        if (focusTarget) focusTarget.focus();
      }
    });
  }

  function vertexPresetStateFor(name) {
    if (!VERTEX_PRESETS[name]) return null;
    return normalizeVertexState(VERTEX_PRESETS[name].state);
  }

  function updateVertexPresets(source) {
    var key = JSON.stringify(normalizeVertexState(source));
    all('[data-lab-preset^="vertex:"]').forEach(function (button) {
      var name = button.getAttribute('data-lab-preset').slice(7);
      var preset = VERTEX_PRESETS[name];
      button.setAttribute(
        'aria-pressed',
        preset && JSON.stringify(normalizeVertexState(preset.state)) === key ? 'true' : 'false'
      );
    });
  }

  function vertexDerivedHtml(facts) {
    var html = '<div class="derived-block" role="list" aria-label="Derived vertex steps">';
    for (var i = 0; i < facts.derived.length; i++) {
      var d = facts.derived[i];
      if (d.none) {
        html +=
          '<div class="derived-item is-none" role="listitem"><div class="derived-head"><code>buffer ' +
          d.index +
          '</code><span class="derived-tag">None slot — skipped</span></div></div>';
        continue;
      }
      html += '<div class="derived-item" role="listitem"><div class="derived-head">';
      html += '<code>buffer ' + d.index + '</code>';
      html += '<span class="derived-tag">' + esc(d.mode) + '</span>';
      html += '<span class="derived-tag">stride ' + d.stride + '</span>';
      html += '<span class="derived-tag">max_stride ' + d.maxStride + '</span>';
      html += '<span class="derived-tag is-accent">last_stride ' + d.lastStride + '</span>';
      html += '</div>';
      html += '<div class="derived-attrs">';
      if (d.attributes.length === 0) {
        html += '<span class="derived-empty">no attributes</span>';
      }
      for (var a = 0; a < d.attributes.length; a++) {
        var attr = d.attributes[a];
        html +=
          '<span class="derived-attr"><code>loc ' +
          attr.location +
          '</code> ' +
          esc(attr.format) +
          ' @ ' +
          attr.offset +
          ' → end <strong>' +
          attr.end +
          '</strong></span>';
      }
      html += '</div></div>';
    }
    html += '</div>';
    return html;
  }

  function vertexResultHtml(result) {
    var isPass = result.verdict === 'accept';
    var f = result.facts;
    var html = '<div class="result-card" data-verdict="' + result.verdict + '">';
    html +=
      '<div class="verdict-top">' +
      badgeHtml(isPass) +
      '<span class="verdict-rule">validate_vertex_buffers · src/vertex.rs</span></div>';
    html += isPass
      ? acceptLineHtml('Vertex layout accepted — all ' + result.trace.length + ' ordered checks passed.')
      : errorBlockHtml(result.error);
    html += '<div class="result-facts"><h4 class="result-subtitle">Live computed fields</h4><dl class="fact-grid">';
    html += factItem(
      'buffer slots',
      f.bufferSlots + ' / ' + f.limits.maxVertexBuffers + ' max',
      f.bufferSlots > f.limits.maxVertexBuffers ? { danger: true } : null
    );
    html += factItem(
      'attributes',
      f.attributeCount + ' / ' + f.limits.maxVertexAttributes + ' max',
      f.attributeCount > f.limits.maxVertexAttributes ? { danger: true } : null
    );
    html += factItem(
      'VERTEX_ATTRIBUTE_64BIT',
      f.feature64 ? 'enabled' : 'disabled',
      f.feature64 ? { accent: true } : null
    );
    html += factItem('limits', 'Limits::defaults()');
    html += '</dl>';
    html += '<h4 class="result-subtitle derived-title">Derived VertexStep values</h4>';
    html += vertexDerivedHtml(f);
    html += '</div>';
    html += traceHtml(result.trace);
    html += '</div>';
    return html;
  }

  function vertexLiveText(result) {
    if (result.verdict === 'accept') {
      return (
        'Accepted: ' + result.facts.usedBuffers + ' buffer(s), ' + result.facts.attributeCount +
        ' attribute(s) within the default limits.'
      );
    }
    return 'Rejected with VertexValidationError::' + result.error.name + '. ' + result.error.message;
  }

  function renderVertex(source) {
    var result = validateVertexLayout(vertexInputFromState(source));
    byId('vertex-result').innerHTML = vertexResultHtml(result);
    byId('vertex-live').textContent = vertexLiveText(result);
  }

  /* ------------------------------------------------------------------------
     8c. Render Pipeline tab
     ------------------------------------------------------------------------ */

  function ensurePipelineOptions() {
    if (!byId('pipe-topology') || byId('pipe-topology').options.length) return;
    fillSelect('pipe-topology', TOPOLOGY_NAMES.map(function (n) { return [n, n]; }));
    fillSelect('pipe-strip-index', [
      ['', 'None'],
      ['Uint16', 'Uint16'],
      ['Uint32', 'Uint32']
    ]);
    fillSelect('pipe-front-face', FRONT_FACE_NAMES.map(function (n) { return [n, n]; }));
    fillSelect('pipe-cull-mode', CULL_MODE_NAMES.map(function (n) { return [n, n]; }));
    fillSelect('pipe-polygon-mode', POLYGON_MODE_NAMES.map(function (n) { return [n, n]; }));
    fillSelect('pipe-sample-count', SAMPLE_COUNT_CHOICES.map(function (n) { return [String(n), String(n)]; }));
    fillSelect('pipe-depth-format', FORMAT_NAMES.map(function (n) { return [n, n]; }));
    fillSelect('pipe-depth-write', [
      ['unset', 'unset (None)'],
      ['false', 'false'],
      ['true', 'true']
    ]);
    fillSelect(
      'pipe-depth-compare',
      [['unset', 'unset (None)']].concat(COMPARE_NAMES.map(function (n) { return [n, n]; }))
    );
    fillSelect('pipe-stencil', [
      ['disabled', 'disabled'],
      ['enabled', 'enabled'],
      ['depth-fail-replace', 'depth-fail-replace']
    ]);
  }

  function pipelineTargetHtml(target, index) {
    var html =
      '<section class="entity-card entity-target' +
      (target.enabled ? '' : ' is-slot-none') +
      '" data-ptarget="' +
      index +
      '" aria-label="Color target ' +
      index +
      '">';
    html +=
      '<div class="entity-head">' +
      '<span class="entity-title"><span class="entity-index">' +
      pad2(index) +
      '</span> target ' +
      index +
      '</span>' +
      '<label class="check check-inline"><input type="checkbox" data-pfield="enabled" id="p-t' +
      index +
      '-enabled"' +
      (target.enabled ? ' checked' : '') +
      '><span>slot used (Some)</span></label>' +
      '<button type="button" class="text-btn entity-remove" data-pipeline-remove-target="' +
      index +
      '" aria-label="Remove color target ' +
      index +
      '">Remove</button></div>';
    html += '<div class="field-grid field-grid-3">';
    html +=
      '<div class="field"><label class="field-label" for="p-t' +
      index +
      '-format">format</label><select class="control select" id="p-t' +
      index +
      '-format" data-pfield="format">' +
      optionListHtml(FORMAT_NAMES, null, target.format) +
      '</select></div>';
    html +=
      '<div class="field"><label class="field-label" for="p-t' +
      index +
      '-mask">write_mask <span class="field-tag">bits</span></label>' +
      '<input class="control" id="p-t' +
      index +
      '-mask" data-pfield="writeMask" type="number" inputmode="numeric" min="0" max="65535" step="1" value="' +
      target.writeMask +
      '"><p class="field-help">1 R · 2 G · 4 B · 8 A · 15 ALL</p></div>';
    html +=
      '<div class="field"><label class="field-label" for="p-t' +
      index +
      '-blend">blend</label><select class="control select" id="p-t' +
      index +
      '-blend" data-pfield="blend">' +
      optionListHtml(BLEND_NAMES, BLEND_LABELS, target.blend) +
      '</select></div>';
    html += '</div></section>';
    return html;
  }

  function syncDepthVisibility() {
    var enabled = byId('pipe-depth-enabled');
    var fields = byId('pipe-depth-fields');
    if (enabled && fields) fields.hidden = !enabled.checked;
  }

  function applyPipelineToDom(source) {
    ensurePipelineOptions();
    var s = normalizePipelineState(source);
    byId('pipe-topology').value = s.topology;
    byId('pipe-strip-index').value = s.stripIndexFormat;
    byId('pipe-front-face').value = s.frontFace;
    byId('pipe-cull-mode').value = s.cullMode;
    byId('pipe-polygon-mode').value = s.polygonMode;
    byId('pipe-unclipped').checked = s.unclippedDepth;
    byId('pipe-conservative').checked = s.conservative;
    byId('pipe-sample-count').value = String(s.sampleCount);
    byId('pipe-depth-enabled').checked = s.depthStencil.enabled;
    byId('pipe-depth-format').value = s.depthStencil.format;
    byId('pipe-depth-write').value = s.depthStencil.depthWriteEnabled;
    byId('pipe-depth-compare').value = s.depthStencil.depthCompare;
    byId('pipe-stencil').value = s.depthStencil.stencil;
    byId('pipe-bias-constant').value = String(s.depthStencil.biasConstant);
    byId('pipe-bias-slope').value = String(s.depthStencil.biasSlopeScale);
    byId('pipe-bias-clamp').value = String(s.depthStencil.biasClamp);
    all('[data-cap]', byId('pipeline-caps')).forEach(function (checkbox) {
      checkbox.checked = !!s.caps[checkbox.getAttribute('data-cap')];
    });
    byId('pipeline-targets').innerHTML = s.colorTargets.length
      ? s.colorTargets.map(pipelineTargetHtml).join('')
      : '<p class="entity-empty">No color targets. Add one, or enable a depth/stencil state — an empty pipeline is NoTargetSpecified.</p>';
    syncDepthVisibility();
  }

  function readPipelineFromDom() {
    var targets = all('[data-ptarget]', byId('pipeline-targets')).map(function (card) {
      return {
        enabled: card.querySelector('[data-pfield="enabled"]').checked,
        format: card.querySelector('[data-pfield="format"]').value,
        writeMask: Math.max(
          0,
          Math.min(65535, Math.trunc(Number(card.querySelector('[data-pfield="writeMask"]').value) || 0))
        ),
        blend: card.querySelector('[data-pfield="blend"]').value
      };
    });
    var caps = {};
    all('[data-cap]', byId('pipeline-caps')).forEach(function (checkbox) {
      caps[checkbox.getAttribute('data-cap')] = checkbox.checked;
    });
    return normalizePipelineState({
      topology: byId('pipe-topology').value,
      stripIndexFormat: byId('pipe-strip-index').value,
      frontFace: byId('pipe-front-face').value,
      cullMode: byId('pipe-cull-mode').value,
      polygonMode: byId('pipe-polygon-mode').value,
      unclippedDepth: byId('pipe-unclipped').checked,
      conservative: byId('pipe-conservative').checked,
      sampleCount: toU32(byId('pipe-sample-count').value),
      colorTargets: targets,
      depthStencil: {
        enabled: byId('pipe-depth-enabled').checked,
        format: byId('pipe-depth-format').value,
        depthWriteEnabled: byId('pipe-depth-write').value,
        depthCompare: byId('pipe-depth-compare').value,
        stencil: byId('pipe-stencil').value,
        biasConstant: toI32(byId('pipe-bias-constant').value),
        biasSlopeScale: toFiniteNumber(byId('pipe-bias-slope').value, 0),
        biasClamp: toFiniteNumber(byId('pipe-bias-clamp').value, 0)
      },
      caps: caps
    });
  }

  function initPipeline(onChange) {
    ensurePipelineOptions();
    var form = byId('pipeline-form');
    if (!form) return;
    form.addEventListener('input', function () {
      syncDepthVisibility();
      onChange();
    });
    form.addEventListener('change', function () {
      syncDepthVisibility();
      onChange();
    });
    form.addEventListener('click', function (event) {
      var target = event.target;
      if (!target || !target.closest) return;
      var addTarget = target.closest('[data-pipeline-add-target]');
      var removeTarget = target.closest('[data-pipeline-remove-target]');
      if (!addTarget && !removeTarget) return;

      var state = readPipelineFromDom();
      var focusId = null;
      if (addTarget) {
        if (state.colorTargets.length >= 10) return;
        state.colorTargets.push({ enabled: true, format: 'Rgba8Unorm', writeMask: 15, blend: 'none' });
        focusId = 'p-t' + (state.colorTargets.length - 1) + '-format';
      } else {
        var removeIndex = Number(removeTarget.getAttribute('data-pipeline-remove-target'));
        state.colorTargets.splice(removeIndex, 1);
      }

      applyPipelineToDom(state);
      onChange();
      if (focusId) {
        var focusTarget = byId(focusId);
        if (focusTarget) focusTarget.focus();
      }
    });
  }

  function pipelinePresetStateFor(name) {
    if (!PIPELINE_PRESETS[name]) return null;
    return normalizePipelineState(PIPELINE_PRESETS[name].state);
  }

  function updatePipelinePresets(source) {
    var key = JSON.stringify(normalizePipelineState(source));
    all('[data-lab-preset^="pipeline:"]').forEach(function (button) {
      var name = button.getAttribute('data-lab-preset').slice(9);
      var preset = PIPELINE_PRESETS[name];
      button.setAttribute(
        'aria-pressed',
        preset && JSON.stringify(normalizePipelineState(preset.state)) === key ? 'true' : 'false'
      );
    });
  }

  function capabilitySummary(caps) {
    var on = [];
    for (var i = 0; i < CAPABILITY_NAMES.length; i++) {
      if (caps[CAPABILITY_NAMES[i]]) on.push(CAPABILITY_LABELS[CAPABILITY_NAMES[i]]);
    }
    return on.length ? on.join(' · ') : 'none';
  }

  function pipelineTargetsHtml(facts) {
    var html = '<div class="derived-block" role="list" aria-label="Color target summary">';
    for (var i = 0; i < facts.targets.length; i++) {
      var t = facts.targets[i];
      if (t.none) {
        html +=
          '<div class="derived-item is-none" role="listitem"><div class="derived-head"><code>target ' +
          t.index +
          '</code><span class="derived-tag">None slot — skipped by per-target checks; counts toward limits</span></div></div>';
        continue;
      }
      html +=
        '<div class="derived-item" role="listitem"><div class="derived-head"><code>target ' +
        t.index +
        '</code><span class="derived-tag">' +
        esc(t.format) +
        '</span><span class="derived-tag">write_mask ' +
        t.writeMask +
        '</span><span class="derived-tag is-accent">blend ' +
        esc(t.blend) +
        '</span></div>';
      html +=
        '<div class="derived-attrs"><span class="derived-attr">bytes/sample ' +
        (FORMATS[t.format] && FORMATS[t.format].byteCost !== null ? FORMATS[t.format].byteCost : '—') +
        ' · alignment ' +
        (FORMATS[t.format] && FORMATS[t.format].alignment !== null ? FORMATS[t.format].alignment : '—') +
        ' · colour aspect ' +
        (FORMATS[t.format] && FORMATS[t.format].color ? 'yes' : 'no') +
        '</span></div>';
      html += '</div>';
    }
    html += '</div>';
    return html;
  }

  function pipelineResultHtml(result) {
    var isPass = result.verdict === 'accept';
    var f = result.facts;
    var html = '<div class="result-card" data-verdict="' + result.verdict + '">';
    html +=
      '<div class="verdict-top">' +
      badgeHtml(isPass) +
      '<span class="verdict-rule">validate_render_pipeline_state · src/pipeline.rs</span></div>';
    html += isPass
      ? acceptLineHtml('Render-pipeline state accepted — all ' + result.trace.length + ' ordered checks passed.')
      : errorBlockHtml(result.error);
    html += '<div class="result-facts"><h4 class="result-subtitle">Live computed fields</h4><dl class="fact-grid">';
    html += factItem(
      'color targets',
      f.usedColorTargets + ' used / ' + f.colorTargetSlots + ' slot' + (f.colorTargetSlots === 1 ? '' : 's'),
      f.colorTargetSlots > f.limits.maxColorAttachments ? { danger: true } : null
    );
    html += factItem(
      'bytes per sample',
      f.bytesPerSample + ' / ' + f.limits.maxColorAttachmentBytesPerSample,
      f.bytesPerSample > f.limits.maxColorAttachmentBytesPerSample ? { danger: true } : { accent: true }
    );
    html += factItem('multisample.count', String(f.sampleCount));
    html += factItem('topology', f.topology);
    html += factItem(
      'cull / front face',
      f.cullMode + ' / ' + f.frontFace
    );
    html += factItem('polygon mode', f.polygonMode);
    html += factItem('unclipped / conservative', String(f.unclippedDepth) + ' / ' + String(f.conservative));
    html += factItem(
      'depth / stencil',
      f.hasDepthStencil
        ? f.depthFormat + ' · write ' +
          (f.depthWriteEnabled === null ? 'unset' : f.depthWriteEnabled) +
          ' · compare ' + (f.depthCompare === null ? 'unset' : f.depthCompare) +
          ' · stencil ' + f.stencil
        : 'none',
      { wide: true }
    );
    html += factItem('capabilities on', capabilitySummary(f.capabilities), { wide: true });
    html += '</dl>';
    html += '<h4 class="result-subtitle derived-title">Color target summary</h4>';
    html += pipelineTargetsHtml(f);
    html += '</div>';
    html += traceHtml(result.trace);
    html += '</div>';
    return html;
  }

  function pipelineLiveText(result) {
    if (result.verdict === 'accept') {
      return (
        'Accepted: ' + result.facts.usedColorTargets + ' color target(s), ' + result.facts.bytesPerSample +
        ' bytes per sample, sample_count ' + result.facts.sampleCount + '.'
      );
    }
    return 'Rejected with PipelineValidationError::' + result.error.name + '. ' + result.error.message;
  }

  function renderPipeline(source) {
    var result = validateRenderPipeline(pipelineInputFromState(source));
    byId('pipeline-result').innerHTML = pipelineResultHtml(result);
    byId('pipeline-live').textContent = pipelineLiveText(result);
  }

  /* ------------------------------------------------------------------------
     8d. Register the three tabs with the docs/demo.js Validation Lab core
     ------------------------------------------------------------------------ */

  function makeViewLab() {
    return {
      name: 'view',
      defaultPreset: 'valid-rgba8',
      defaultState: function () {
        return normalizeViewState(VIEW_PRESETS['valid-rgba8'].state);
      },
      normalize: normalizeViewState,
      presetState: viewPresetStateFor,
      applyToDom: applyViewToDom,
      readFromDom: readViewFromDom,
      render: renderView,
      init: initView,
      updatePresets: updateViewPresets
    };
  }

  function makeVertexLab() {
    return {
      name: 'vertex',
      defaultPreset: 'valid-interleaved',
      defaultState: function () {
        return normalizeVertexState(VERTEX_PRESETS['valid-interleaved'].state);
      },
      normalize: normalizeVertexState,
      presetState: vertexPresetStateFor,
      applyToDom: applyVertexToDom,
      readFromDom: readVertexFromDom,
      render: renderVertex,
      init: initVertex,
      updatePresets: updateVertexPresets
    };
  }

  function makePipelineLab() {
    return {
      name: 'pipeline',
      defaultPreset: 'valid-triangle',
      defaultState: function () {
        return normalizePipelineState(PIPELINE_PRESETS['valid-triangle'].state);
      },
      normalize: normalizePipelineState,
      presetState: pipelinePresetStateFor,
      applyToDom: applyPipelineToDom,
      readFromDom: readPipelineFromDom,
      render: renderPipeline,
      init: initPipeline,
      updatePresets: updatePipelinePresets
    };
  }

  if (window.RattleGPU && typeof window.RattleGPU.registerLab === 'function') {
    window.RattleGPU.registerLab('view', makeViewLab());
    window.RattleGPU.registerLab('vertex', makeVertexLab());
    window.RattleGPU.registerLab('pipeline', makePipelineLab());
  }
})();
