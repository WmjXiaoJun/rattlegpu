/* ==========================================================================
   RattleGPU — Render Lab
   --------------------------------------------------------------------------
   A real, self-contained GPU gallery rendered in the browser:

     1. WebGPU   — WGSL vertex/fragment shaders, 4x MSAA, depth buffer
     2. WebGL2   — automatic fallback: GLSL ES 3.00, MSAA, depth buffer
     3. Canvas 2D — painter's-algorithm fallback if neither GPU API is present

   Scene 01 (default) is the 24-facet "RattleGPU crystal", three orbit rings,
   a starfield and a fading ground grid (all in this file). Scenes 02-04 are
   registered by docs/scenes.js and share the same controller, badges, quality
   and fallback chain:

     02  Wave grid         animated heightfield + additive lattice wireframe
     03  Particle vortex   thousands of additive instanced spiral sprites
     04  Fractal plasma    full-screen animated Julia set

   Geometry, lighting, matrices and all shaders are generated in these two
   files; there are no libraries, models, textures, fonts or network requests.

   Scope: this is the browser's real rasterised output, not a mockup. It is
   NOT rendered or validated by the Rust/Rattle crate. RattleGPU validates
   CPU-side WebGPU descriptors (formats, copy layouts, vertex strides,
   pipeline state) — the GPU rasteriser that lights these pixels is the
   browser's own.

   URL hooks (also useful for testing):
     ?scene=crystal | wave | galaxy | plasma   start on a gallery scene
     ?renderer=webgpu | webgl2 | 2d    force a backend first
     window.RattleRenderLab.state()     live state (backend, fps, resolution…)
     window.RattleRenderLab.probe()     tiny luminance sample of the canvas
     window.RattleRenderLab.setScene(id) switch gallery scene programmatically

   No network access, no external libraries, no storage.
   ========================================================================== */

(function () {
  'use strict';

  if (typeof document === 'undefined') return;

  /* ========================================================================
     1. Constants and small math helpers
     ======================================================================== */

  var TAU = Math.PI * 2;
  var FOV_Y = 36 * Math.PI / 180;
  var CAM_DISTANCE = 8.6;
  var CAM_TARGET = [0, 0.02, 0];
  var DEFAULT_YAW = 0.26;
  var DEFAULT_PITCH = 0.13;
  var PITCH_MIN = -0.38;
  var PITCH_MAX = 0.92;
  var STAR_COUNT = 520;
  var RING_MAJOR_SEGMENTS = 72;
  var RING_MINOR_SEGMENTS = 6;
  var GRID_Y = -1.82;

  var QUALITY = {
    auto: { density: 0.85, label: 'Auto' },
    high: { density: 1.0, label: 'High' },
    medium: { density: 0.6, label: 'Medium' },
    low: { density: 0.35, label: 'Low' }
  };
  var QUALITY_ORDER = ['auto', 'high', 'medium', 'low'];

  function clamp(x, lo, hi) {
    return x < lo ? lo : x > hi ? hi : x;
  }

  function mulberry32(seed) {
    var s = seed >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) | 0;
      var t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function vecSub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function vecDot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function vecCross(a, b) {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  }
  function vecNormalize(a) {
    var l = Math.sqrt(vecDot(a, a)) || 1;
    return [a[0] / l, a[1] / l, a[2] / l];
  }
  function vecMix(a, b, t) {
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
  }

  /* Column-major 4x4 matrices (the layout both WebGL and WGSL expect). */

  function mat4Identity() {
    return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  }

  function mat4Mul(a, b) {
    var out = new Array(16);
    for (var c = 0; c < 4; c++) {
      for (var r = 0; r < 4; r++) {
        out[c * 4 + r] =
          a[r] * b[c * 4] +
          a[4 + r] * b[c * 4 + 1] +
          a[8 + r] * b[c * 4 + 2] +
          a[12 + r] * b[c * 4 + 3];
      }
    }
    return out;
  }

  function mat4Translate(x, y, z) {
    return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1];
  }

  function mat4RotX(a) {
    var c = Math.cos(a), s = Math.sin(a);
    return [1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1];
  }

  function mat4RotY(a) {
    var c = Math.cos(a), s = Math.sin(a);
    return [c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1];
  }

  function mat4RotZ(a) {
    var c = Math.cos(a), s = Math.sin(a);
    return [c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  }

  function mat4Perspective(fovY, aspect, near, far, zeroToOne) {
    var f = 1 / Math.tan(fovY / 2);
    var out = new Array(16);
    out.fill(0);
    out[0] = f / aspect;
    out[5] = f;
    out[11] = -1;
    if (zeroToOne) {
      out[10] = far / (near - far);
      out[14] = (far * near) / (near - far);
    } else {
      out[10] = (far + near) / (near - far);
      out[14] = (2 * far * near) / (near - far);
    }
    return out;
  }

  function mat4LookAt(eye, target, up) {
    var z = vecNormalize(vecSub(eye, target));
    var x = vecNormalize(vecCross(up, z));
    var y = vecCross(z, x);
    return [
      x[0], y[0], z[0], 0,
      x[1], y[1], z[1], 0,
      x[2], y[2], z[2], 0,
      -vecDot(x, eye), -vecDot(y, eye), -vecDot(z, eye), 1
    ];
  }

  function cameraEye(yaw, pitch) {
    var cp = Math.cos(pitch);
    return [
      CAM_TARGET[0] + Math.sin(yaw) * cp * CAM_DISTANCE,
      CAM_TARGET[1] + Math.sin(pitch) * CAM_DISTANCE,
      CAM_TARGET[2] + Math.cos(yaw) * cp * CAM_DISTANCE
    ];
  }

  /* Frame-wide transforms shared by all three renderers. `zeroToOne` selects
     the WebGPU clip-space depth convention; WebGL2 and the 2D fallback use
     the OpenGL [-1, 1] range. */
  function computeFrame(state, aspect, zeroToOne) {
    var eye = cameraEye(state.yaw, state.pitch);
    var view = mat4LookAt(eye, CAM_TARGET, [0, 1, 0]);
    var proj = mat4Perspective(FOV_Y, aspect, 0.1, 90, zeroToOne);
    var viewProj = mat4Mul(proj, view);

    var spin = state.time * 0.42;
    var bob = 0.06 + Math.sin(state.time * 0.85) * 0.07;
    var crystal = mat4Mul(
      mat4Translate(0, bob, 0),
      mat4Mul(mat4RotX(0.2), mat4Mul(mat4RotY(spin), mat4RotZ(-0.1)))
    );
    var rings = mat4Mul(mat4RotY(state.time * 0.17), mat4RotX(0.08 * Math.sin(state.time * 0.45)));

    return { eye: eye, view: view, viewProj: viewProj, crystal: crystal, rings: rings };
  }

  /* Shared helpers handed to the extra gallery scenes in docs/scenes.js.
     They reuse exactly the same maths as the crystal so the whole gallery
     shares one camera, one projection and one quality scale. */
  var sceneKit = {
    clamp: clamp,
    mulberry32: mulberry32,
    mat4Identity: mat4Identity,
    mat4Mul: mat4Mul,
    mat4Perspective: mat4Perspective,
    mat4LookAt: mat4LookAt,
    mat4Translate: mat4Translate,
    mat4RotX: mat4RotX,
    mat4RotY: mat4RotY,
    mat4RotZ: mat4RotZ,
    cameraEye: cameraEye
  };

  /* ========================================================================
     2. Scene geometry (built once, shared by every backend)
     ======================================================================== */

  var PALETTE = {
    mint: [0.43, 0.95, 0.71],
    aqua: [0.36, 0.93, 0.91],
    cyan: [0.32, 0.78, 1.0],
    sky: [0.48, 0.69, 1.0],
    violet: [0.72, 0.62, 1.0],
    orchid: [0.95, 0.56, 0.94],
    amber: [1.0, 0.82, 0.52],
    white: [0.9, 0.96, 1.0]
  };

  function facetColor(base, factor) {
    return [base[0] * factor, base[1] * factor, base[2] * factor];
  }

  /* 24 triangular facets: a hexagonal crown, a twisted girdle band and a
     hexagonal pavilion. Normals are flat (one per triangle) so every facet
     catches the key light differently. */
  function buildCrystalTriangles() {
    var rng = mulberry32(0x52617474);
    var top = [0, 1.92, 0];
    var bottom = [0, -1.72, 0];
    var upper = [];
    var lower = [];
    var k, a;

    for (k = 0; k < 6; k++) {
      a = k * Math.PI / 3 + Math.PI / 6;
      upper.push([Math.cos(a) * 0.9, 0.74, Math.sin(a) * 0.9]);
      a += Math.PI / 6;
      lower.push([Math.cos(a) * 0.86, -0.46, Math.sin(a) * 0.86]);
    }

    var topCols = ['mint', 'aqua', 'cyan', 'mint', 'sky', 'aqua'];
    var bandACols = ['cyan', 'sky', 'violet', 'cyan', 'mint', 'violet'];
    var bandBCols = ['sky', 'violet', 'orchid', 'aqua', 'violet', 'cyan'];
    var bottomCols = ['violet', 'orchid', 'violet', 'sky', 'orchid', 'violet'];
    var tris = [];

    function add(a, b, c, name) {
      var ab = vecSub(b, a);
      var ac = vecSub(c, a);
      var n = vecNormalize(vecCross(ab, ac));
      var centroid = [(a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3, (a[2] + b[2] + c[2]) / 3];
      if (vecDot(n, centroid) < 0) n = [-n[0], -n[1], -n[2]];
      var color = facetColor(PALETTE[name], 0.86 + rng() * 0.26);
      tris.push({ a: a, b: b, c: c, normal: n, color: color });
    }

    for (k = 0; k < 6; k++) {
      add(top, upper[k], upper[(k + 1) % 6], topCols[k]);
    }
    for (k = 0; k < 6; k++) {
      add(upper[k], lower[k], upper[(k + 1) % 6], bandACols[k]);
      add(upper[(k + 1) % 6], lower[k], lower[(k + 1) % 6], bandBCols[k]);
    }
    for (k = 0; k < 6; k++) {
      add(bottom, lower[(k + 1) % 6], lower[k], bottomCols[k]);
    }
    return tris;
  }

  /* Three thin tori, each baked with its own tilt, sharing one model matrix. */
  function buildRings() {
    var rng = mulberry32(0x72696e67);
    var specs = [
      { radius: 1.78, tube: 0.03, color: PALETTE.mint, tilt: mat4Mul(mat4RotX(1.12), mat4RotZ(0.32)) },
      { radius: 2.08, tube: 0.022, color: PALETTE.cyan, tilt: mat4Mul(mat4RotX(-0.55), mat4RotZ(0.95)) },
      { radius: 2.38, tube: 0.016, color: PALETTE.violet, tilt: mat4Mul(mat4RotX(1.98), mat4RotZ(-0.62)) }
    ];
    var tris = [];
    var paths = [];
    var ringIndex, i, j;

    function tiltPoint(m, p) {
      return [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2]
      ];
    }

    for (ringIndex = 0; ringIndex < specs.length; ringIndex++) {
      var spec = specs[ringIndex];
      var m = spec.tilt;
      var N = RING_MAJOR_SEGMENTS;
      var M = RING_MINOR_SEGMENTS;
      var path = [];

      for (i = 0; i < N; i++) {
        var u = (i / N) * TAU;
        path.push(tiltPoint(m, [Math.cos(u) * spec.radius, 0, Math.sin(u) * spec.radius]));
      }
      paths.push(path);

      function pointAt(ii, jj) {
        var uu = ((ii % N) / N) * TAU;
        var vv = ((jj % M) / M) * TAU;
        var rr = spec.radius + Math.cos(vv) * spec.tube;
        return {
          p: tiltPoint(m, [Math.cos(uu) * rr, Math.sin(vv) * spec.tube, Math.sin(uu) * rr]),
          n: tiltPoint(m, [Math.cos(vv) * Math.cos(uu), Math.sin(vv), Math.cos(vv) * Math.sin(uu)])
        };
      }

      function addQuad(a, b, c, d, shade) {
        var col = facetColor(spec.color, shade + rng() * 0.18);
        var n0 = vecNormalize([a.n[0] + b.n[0] + c.n[0] + d.n[0], a.n[1] + b.n[1] + c.n[1] + d.n[1], a.n[2] + b.n[2] + c.n[2] + d.n[2]]);
        tris.push({ a: a.p, b: b.p, c: c.p, normal: n0, color: col });
        tris.push({ a: a.p, b: c.p, c: d.p, normal: n0, color: col });
      }

      for (i = 0; i < N; i++) {
        var shade = 0.82 + 0.30 * Math.sin((i / N) * TAU * 2 + ringIndex * 1.7);
        for (j = 0; j < M; j++) {
          var p00 = pointAt(i, j);
          var p10 = pointAt(i + 1, j);
          var p11 = pointAt(i + 1, j + 1);
          var p01 = pointAt(i, j + 1);
          addQuad(p00, p10, p11, p01, shade);
        }
      }
    }
    return { tris: tris, paths: paths };
  }

  /* Starfield: two big soft halo quads around the crystal, then STAR_COUNT
     tiny additive quads scattered through a shell around the scene. Sizes are
     in NDC half-extents, so the whole composition scales with the canvas. */
  function buildStars() {
    var rng = mulberry32(0x5a7a7264);
    var stars = [
      { center: [0, 0.16, 0], size: 0.68, color: [0.075, 0.24, 0.19], phase: 0, halo: true },
      { center: [0.05, 0.1, 0], size: 0.44, color: [0.07, 0.14, 0.25], phase: 0, halo: true }
    ];
    var palette = [
      [0.72, 0.84, 1.0],
      [0.43, 0.95, 0.71],
      [0.32, 0.78, 1.0],
      [0.72, 0.62, 1.0],
      [1.0, 0.82, 0.52],
      [0.9, 0.96, 1.0]
    ];
    var weights = [0.4, 0.18, 0.14, 0.12, 0.05, 0.11];

    for (var i = 0; i < STAR_COUNT; i++) {
      var u = rng() * 2 - 1;
      var theta = rng() * TAU;
      var s = Math.sqrt(1 - u * u);
      var radius = 7.5 + rng() * 15;
      var center = [
        Math.cos(theta) * s * radius,
        u * radius * 0.62 + 1.1,
        Math.sin(theta) * s * radius
      ];
      var pick = rng();
      var acc = 0;
      var ci = 0;
      for (var w = 0; w < weights.length; w++) {
        acc += weights[w];
        if (pick <= acc) { ci = w; break; }
      }
      var base = palette[ci];
      var bright = 0.5 + rng() * 0.5;
      var size = 0.0026 + Math.pow(rng(), 2.0) * 0.0082;
      if (rng() < 0.08) size *= 1.9;
      stars.push({
        center: center,
        size: size,
        color: [base[0] * bright, base[1] * bright, base[2] * bright],
        phase: rng() * TAU,
        halo: false
      });
    }
    return stars;
  }

  function buildGeometry() {
    var crystal = buildCrystalTriangles();
    var rings = buildRings();
    var stars = buildStars();
    return {
      crystal: crystal,
      rings: rings.tris,
      ringPaths: rings.paths,
      stars: stars,
      ringCount: rings.tris.length
    };
  }

  /* Interleaved vertex formats, shared by WebGL2 attrib pointers and WebGPU
     vertex buffer layouts.

     solid (64 B): pos vec3 @0, normal vec3 @16, color vec3 @32, bary vec3 @48
     star  (48 B): centerSize vec4 @0, colorPhase vec4 @16, corner vec2 @32
     grid  (16 B): position vec4 @0                                               */

  function solidVertexData(tris) {
    var data = new Float32Array(tris.length * 3 * 16);
    var o = 0;
    var bary = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    for (var t = 0; t < tris.length; t++) {
      var tri = tris[t];
      var pts = [tri.a, tri.b, tri.c];
      for (var v = 0; v < 3; v++) {
        var p = pts[v];
        data[o++] = p[0]; data[o++] = p[1]; data[o++] = p[2];
        o++; /* pad: each vec3 lives at a 16-byte boundary (see layout above) */
        data[o++] = tri.normal[0]; data[o++] = tri.normal[1]; data[o++] = tri.normal[2];
        o++;
        data[o++] = tri.color[0]; data[o++] = tri.color[1]; data[o++] = tri.color[2];
        o++;
        data[o++] = bary[v][0]; data[o++] = bary[v][1]; data[o++] = bary[v][2];
        o++;
      }
    }
    return data;
  }

  function starVertexData(stars) {
    var quads = stars.length;
    var data = new Float32Array(quads * 6 * 12);
    var o = 0;
    var corners = [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]];
    for (var i = 0; i < quads; i++) {
      var st = stars[i];
      for (var c = 0; c < 6; c++) {
        data[o++] = st.center[0]; data[o++] = st.center[1]; data[o++] = st.center[2]; data[o++] = st.size;
        data[o++] = st.color[0]; data[o++] = st.color[1]; data[o++] = st.color[2]; data[o++] = st.phase;
        data[o++] = corners[c][0]; data[o++] = corners[c][1];
        o += 2;
      }
    }
    return data;
  }

  function gridVertexData() {
    var S = 16;
    return new Float32Array([
      -S, GRID_Y, -S, 0,
      S, GRID_Y, -S, 0,
      S, GRID_Y, S, 0,
      -S, GRID_Y, -S, 0,
      S, GRID_Y, S, 0,
      -S, GRID_Y, S, 0
    ]);
  }

  function ringVertexCount(geometry) {
    return geometry.ringCount * 3;
  }

  /* ========================================================================
     3. WGSL shaders (WebGPU)
     ======================================================================== */

  var WGSL = [
    'struct Uniforms {',
    '  viewProj: mat4x4<f32>,',
    '  model: mat4x4<f32>,',
    '  eyeTime: vec4<f32>,',
    '  params: vec4<f32>,',
    '  viewport: vec4<f32>,',
    '};',
    '@group(0) @binding(0) var<uniform> U: Uniforms;',
    '',
    '/* ---------- background: gradient, glows, vignette ---------- */',
    '@vertex fn vsBg(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {',
    '  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));',
    '  return vec4<f32>(p[i32(vi)], 0.0, 1.0);',
    '}',
    '@fragment fn fsBg(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {',
    '  var p = (pos.xy / U.viewport.xy) * 2.0 - vec2<f32>(1.0);',
    '  var col = mix(vec3<f32>(0.018, 0.030, 0.058), vec3<f32>(0.008, 0.014, 0.030), smoothstep(-0.8, 0.9, p.y));',
    '  let g1 = p - vec2<f32>(-0.85, 0.55);',
    '  col += vec3<f32>(0.43, 0.95, 0.71) * 0.16 * exp(-dot(g1, g1) * 2.3);',
    '  let g2 = p - vec2<f32>(0.85, -0.10);',
    '  col += vec3<f32>(0.32, 0.78, 1.0) * 0.11 * exp(-dot(g2, g2) * 3.0);',
    '  let g3 = p - vec2<f32>(0.15, -0.75);',
    '  col += vec3<f32>(0.72, 0.62, 1.0) * 0.09 * exp(-dot(g3, g3) * 2.6);',
    '  let gc = p - vec2<f32>(0.0, 0.03);',
    '  col += vec3<f32>(0.07, 0.20, 0.26) * 0.40 * exp(-dot(gc, gc) * 1.2);',
    '  let vig = length(p * vec2<f32>(0.82, 0.95));',
    '  col *= 1.0 - 0.45 * smoothstep(0.45, 1.35, vig);',
    '  return vec4<f32>(col, 1.0);',
    '}',
    '',
    '/* ---------- starfield + soft halo (additive billboards) ---------- */',
    'struct StarIn {',
    '  @location(0) centerSize: vec4<f32>,',
    '  @location(1) colorPhase: vec4<f32>,',
    '  @location(2) corner: vec2<f32>,',
    '};',
    'struct StarOut {',
    '  @builtin(position) position: vec4<f32>,',
    '  @location(0) uv: vec2<f32>,',
    '  @location(1) color: vec3<f32>,',
    '  @location(2) phase: f32,',
    '};',
    '@vertex fn vsStar(v: StarIn) -> StarOut {',
    '  var o: StarOut;',
    '  let clip = U.viewProj * vec4<f32>(v.centerSize.xyz, 1.0);',
    '  o.position = vec4<f32>(clip.xy + v.corner * v.centerSize.w * clip.w, clip.z, clip.w);',
    '  o.uv = v.corner;',
    '  o.color = v.colorPhase.rgb;',
    '  o.phase = v.colorPhase.w;',
    '  return o;',
    '}',
    '@fragment fn fsStar(i: StarOut) -> @location(0) vec4<f32> {',
    '  let d = length(i.uv);',
    '  if (d > 1.0) { discard; }',
    '  let hash = fract(sin(i.phase * 91.7) * 43758.5453);',
    '  if (hash > U.params.z) { discard; }',
    '  let r = pow(max(1.0 - d, 0.0), 2.4);',
    '  let tw = 0.72 + 0.28 * sin(U.eyeTime.w * 1.6 + i.phase * 3.0);',
    '  return vec4<f32>(i.color * r * tw, 1.0);',
    '}',
    '',
    '/* ---------- fading ground grid (additive) ---------- */',
    'struct GridIn { @location(0) pos: vec4<f32>, };',
    'struct GridOut {',
    '  @builtin(position) position: vec4<f32>,',
    '  @location(0) world: vec3<f32>,',
    '};',
    '@vertex fn vsGrid(v: GridIn) -> GridOut {',
    '  var o: GridOut;',
    '  o.position = U.viewProj * vec4<f32>(v.pos.xyz, 1.0);',
    '  o.world = v.pos.xyz;',
    '  return o;',
    '}',
    '@fragment fn fsGrid(i: GridOut) -> @location(0) vec4<f32> {',
    '  let xz = i.world.xz;',
    '  let dist = length(xz);',
    '  let c = xz / 0.72;',
    '  let fw = max(fwidth(c), vec2<f32>(0.00001));',
    '  let g = abs(fract(c - vec2<f32>(0.5)) - vec2<f32>(0.5)) / fw;',
    '  let line = 1.0 - clamp(min(g.x, g.y), 0.0, 1.0);',
    '  var fade = 1.0 - smoothstep(2.0, 15.0, dist);',
    '  fade = fade * fade;',
    '  let pulse = 0.78 + 0.22 * sin(U.eyeTime.w * 0.8 + dist * 0.55);',
    '  let mint = vec3<f32>(0.43, 0.95, 0.71);',
    '  let cyan = vec3<f32>(0.32, 0.78, 1.0);',
    '  var col = mix(cyan, mint, 0.5 + 0.5 * sin(dist * 0.7 + 1.0)) * line * 0.34 * fade * pulse;',
    '  let rad = 1.0 - smoothstep(0.0, 0.05, abs(dist - 1.62));',
    '  col += mint * rad * 0.38 * fade;',
    '  col += mint * 0.028 * exp(-dist * dist * 0.25) * fade;',
    '  return vec4<f32>(col, 1.0);',
    '}',
    '',
    '/* ---------- lit crystal + emissive rings ---------- */',
    'struct SolidIn {',
    '  @location(0) pos: vec3<f32>,',
    '  @location(1) normal: vec3<f32>,',
    '  @location(2) color: vec3<f32>,',
    '  @location(3) bary: vec3<f32>,',
    '};',
    'struct SolidOut {',
    '  @builtin(position) position: vec4<f32>,',
    '  @location(0) world: vec3<f32>,',
    '  @location(1) normal: vec3<f32>,',
    '  @location(2) color: vec3<f32>,',
    '  @location(3) bary: vec3<f32>,',
    '};',
    '@vertex fn vsSolid(v: SolidIn) -> SolidOut {',
    '  let world = U.model * vec4<f32>(v.pos, 1.0);',
    '  var o: SolidOut;',
    '  o.position = U.viewProj * world;',
    '  o.world = world.xyz;',
    '  o.normal = normalize((U.model * vec4<f32>(v.normal, 0.0)).xyz);',
    '  o.color = v.color;',
    '  o.bary = v.bary;',
    '  return o;',
    '}',
    '@fragment fn fsSolid(i: SolidOut) -> @location(0) vec4<f32> {',
    '  let N = normalize(i.normal);',
    '  let V = normalize(U.eyeTime.xyz - i.world);',
    '  let L1 = normalize(vec3<f32>(0.45, 0.85, 0.70));',
    '  let L2 = normalize(vec3<f32>(-0.70, -0.25, 0.35));',
    '  let ndl = max(dot(N, L1), 0.0);',
    '  let ndl2 = max(dot(N, L2), 0.0);',
    '  let H = normalize(L1 + V);',
    '  let spec = pow(max(dot(N, H), 0.0), 64.0);',
    '  let fres = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.6);',
    '  let rim = vec3<f32>(0.42, 0.95, 0.86);',
    '  let base = i.color;',
    '  let wire = clamp(U.params.x, 0.0, 1.0);',
    '  let d = min(min(i.bary.x, i.bary.y), i.bary.z);',
    '  let aa = max(fwidth(d), 0.00001);',
    '  let edge = 1.0 - smoothstep(aa * 0.5, aa * 2.2, d);',
    '  var col: vec3<f32>;',
    '  if (U.params.y < 0.5) {',
    '    var lit = base * (0.34 + 0.92 * ndl + 0.22 * ndl2);',
    '    lit += vec3<f32>(1.0, 0.98, 0.94) * spec * 0.62;',
    '    lit += mix(rim, base, 0.35) * fres * 1.10;',
    '    lit += rim * edge * 0.22;',
    '    let wireLit = base * 0.10 + vec3<f32>(0.015, 0.03, 0.05) + mix(base, vec3<f32>(0.82, 1.0, 0.95), 0.55) * edge * 2.2 + rim * edge * 0.8;',
    '    col = mix(lit, wireLit, wire);',
    '  } else {',
    '    col = base * (0.52 + 0.62 * ndl + 0.40 * ndl2) + vec3<f32>(1.0) * spec * 0.55 + mix(rim, base, 0.6) * fres * 1.25;',
    '  }',
    '  col = col / (1.0 + col * 0.22);',
    '  return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);',
    '}'
  ].join('\n');

  /* ========================================================================
     4. GLSL ES 3.00 shaders (WebGL2)
     ======================================================================== */

  var GLSL_BG_VS = [
    '#version 300 es',
    'precision highp float;',
    'void main() {',
    '  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));',
    '  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);',
    '}'
  ].join('\n');

  var GLSL_BG_FS = [
    '#version 300 es',
    'precision highp float;',
    'uniform vec2 uResolution;',
    'out vec4 outColor;',
    'void main() {',
    '  vec2 p = gl_FragCoord.xy / uResolution * 2.0 - 1.0;',
    '  p.y = -p.y;',
    '  vec3 col = mix(vec3(0.018, 0.030, 0.058), vec3(0.008, 0.014, 0.030), smoothstep(-0.8, 0.9, p.y));',
    '  vec2 g1 = p - vec2(-0.85, 0.55);',
    '  col += vec3(0.43, 0.95, 0.71) * 0.16 * exp(-dot(g1, g1) * 2.3);',
    '  vec2 g2 = p - vec2(0.85, -0.10);',
    '  col += vec3(0.32, 0.78, 1.0) * 0.11 * exp(-dot(g2, g2) * 3.0);',
    '  vec2 g3 = p - vec2(0.15, -0.75);',
    '  col += vec3(0.72, 0.62, 1.0) * 0.09 * exp(-dot(g3, g3) * 2.6);',
    '  vec2 gc = p - vec2(0.0, 0.03);',
    '  col += vec3(0.07, 0.20, 0.26) * 0.40 * exp(-dot(gc, gc) * 1.2);',
    '  float vig = length(p * vec2(0.82, 0.95));',
    '  col *= 1.0 - 0.45 * smoothstep(0.45, 1.35, vig);',
    '  outColor = vec4(col, 1.0);',
    '}'
  ].join('\n');

  var GLSL_STAR_VS = [
    '#version 300 es',
    'precision highp float;',
    'layout(location=0) in vec4 aCenterSize;',
    'layout(location=1) in vec4 aColorPhase;',
    'layout(location=2) in vec2 aCorner;',
    'uniform mat4 uViewProj;',
    'out vec2 vUv;',
    'out vec3 vColor;',
    'out float vPhase;',
    'void main() {',
    '  vec4 clip = uViewProj * vec4(aCenterSize.xyz, 1.0);',
    '  float sz = aCenterSize.w;',
    '  gl_Position = vec4(clip.xy + aCorner * sz * clip.w, clip.z, clip.w);',
    '  vUv = aCorner;',
    '  vColor = aColorPhase.rgb;',
    '  vPhase = aColorPhase.w;',
    '}'
  ].join('\n');

  var GLSL_STAR_FS = [
    '#version 300 es',
    'precision highp float;',
    'in vec2 vUv;',
    'in vec3 vColor;',
    'in float vPhase;',
    'uniform float uTime;',
    'uniform float uDensity;',
    'out vec4 outColor;',
    'void main() {',
    '  float d = length(vUv);',
    '  if (d > 1.0) discard;',
    '  float hash = fract(sin(vPhase * 91.7) * 43758.5453);',
    '  if (hash > uDensity) discard;',
    '  float r = pow(max(1.0 - d, 0.0), 2.4);',
    '  float tw = 0.72 + 0.28 * sin(uTime * 1.6 + vPhase * 3.0);',
    '  outColor = vec4(vColor * r * tw, 1.0);',
    '}'
  ].join('\n');

  var GLSL_GRID_VS = [
    '#version 300 es',
    'precision highp float;',
    'layout(location=0) in vec4 aPos;',
    'uniform mat4 uViewProj;',
    'out vec3 vWorld;',
    'void main() {',
    '  vWorld = aPos.xyz;',
    '  gl_Position = uViewProj * vec4(aPos.xyz, 1.0);',
    '}'
  ].join('\n');

  var GLSL_GRID_FS = [
    '#version 300 es',
    'precision highp float;',
    'in vec3 vWorld;',
    'uniform float uTime;',
    'out vec4 outColor;',
    'void main() {',
    '  vec2 xz = vWorld.xz;',
    '  float dist = length(xz);',
    '  vec2 c = xz / 0.72;',
    '  vec2 fw = max(fwidth(c), vec2(0.00001));',
    '  vec2 g = abs(fract(c - 0.5) - 0.5) / fw;',
    '  float line = 1.0 - clamp(min(g.x, g.y), 0.0, 1.0);',
    '  float fade = 1.0 - smoothstep(2.0, 15.0, dist);',
    '  fade *= fade;',
    '  float pulse = 0.78 + 0.22 * sin(uTime * 0.8 + dist * 0.55);',
    '  vec3 mint = vec3(0.43, 0.95, 0.71);',
    '  vec3 cyan = vec3(0.32, 0.78, 1.0);',
    '  vec3 col = mix(cyan, mint, 0.5 + 0.5 * sin(dist * 0.7 + 1.0)) * line * 0.34 * fade * pulse;',
    '  float rad = 1.0 - smoothstep(0.0, 0.05, abs(dist - 1.62));',
    '  col += mint * rad * 0.38 * fade;',
    '  col += mint * 0.028 * exp(-dist * dist * 0.25) * fade;',
    '  outColor = vec4(col, 1.0);',
    '}'
  ].join('\n');

  var GLSL_SOLID_VS = [
    '#version 300 es',
    'precision highp float;',
    'layout(location=0) in vec3 aPos;',
    'layout(location=1) in vec3 aNormal;',
    'layout(location=2) in vec3 aColor;',
    'layout(location=3) in vec3 aBary;',
    'uniform mat4 uViewProj;',
    'uniform mat4 uModel;',
    'out vec3 vWorld;',
    'out vec3 vNormal;',
    'out vec3 vColor;',
    'out vec3 vBary;',
    'void main() {',
    '  vec4 world = uModel * vec4(aPos, 1.0);',
    '  vWorld = world.xyz;',
    '  vNormal = mat3(uModel) * aNormal;',
    '  vColor = aColor;',
    '  vBary = aBary;',
    '  gl_Position = uViewProj * world;',
    '}'
  ].join('\n');

  var GLSL_SOLID_FS = [
    '#version 300 es',
    'precision highp float;',
    'in vec3 vWorld;',
    'in vec3 vNormal;',
    'in vec3 vColor;',
    'in vec3 vBary;',
    'uniform vec3 uEye;',
    'uniform float uTime;',
    'uniform float uWire;',
    'uniform float uMode;',
    'out vec4 outColor;',
    'void main() {',
    '  vec3 N = normalize(vNormal);',
    '  vec3 V = normalize(uEye - vWorld);',
    '  vec3 L1 = normalize(vec3(0.45, 0.85, 0.70));',
    '  vec3 L2 = normalize(vec3(-0.70, -0.25, 0.35));',
    '  float ndl = max(dot(N, L1), 0.0);',
    '  float ndl2 = max(dot(N, L2), 0.0);',
    '  vec3 H = normalize(L1 + V);',
    '  float spec = pow(max(dot(N, H), 0.0), 64.0);',
    '  float fres = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.6);',
    '  vec3 rim = vec3(0.42, 0.95, 0.86);',
    '  vec3 base = vColor;',
    '  float wire = clamp(uWire, 0.0, 1.0);',
    '  float d = min(min(vBary.x, vBary.y), vBary.z);',
    '  float aa = max(fwidth(d), 0.00001);',
    '  float edge = 1.0 - smoothstep(aa * 0.5, aa * 2.2, d);',
    '  vec3 col;',
    '  if (uMode < 0.5) {',
    '    vec3 lit = base * (0.34 + 0.92 * ndl + 0.22 * ndl2);',
    '    lit += vec3(1.0, 0.98, 0.94) * spec * 0.62;',
    '    lit += mix(rim, base, 0.35) * fres * 1.10;',
    '    lit += rim * edge * 0.22;',
    '    vec3 wireLit = base * 0.10 + vec3(0.015, 0.03, 0.05) + mix(base, vec3(0.82, 1.0, 0.95), 0.55) * edge * 2.2 + rim * edge * 0.8;',
    '    col = mix(lit, wireLit, wire);',
    '  } else {',
    '    col = base * (0.52 + 0.62 * ndl + 0.40 * ndl2) + vec3(1.0) * spec * 0.55 + mix(rim, base, 0.6) * fres * 1.25;',
    '  }',
    '  col = col / (1.0 + col * 0.22);',
    '  outColor = vec4(clamp(col, 0.0, 1.0), 1.0);',
    '}'
  ].join('\n');

  /* ========================================================================
     5. WebGL2 renderer
     ======================================================================== */

  function createWebGL2Renderer(canvas, state, geometry) {
    var gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: true,
      depth: true,
      stencil: false,
      premultipliedAlpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false
    });
    if (!gl) return null;

    function compile(type, source) {
      var sh = gl.createShader(type);
      gl.shaderSource(sh, source);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        var log = gl.getShaderInfoLog(sh) || 'unknown shader error';
        gl.deleteShader(sh);
        throw new Error('WebGL2 shader: ' + log);
      }
      return sh;
    }

    function program(vsSource, fsSource, uniforms) {
      var vs = compile(gl.VERTEX_SHADER, vsSource);
      var fs = compile(gl.FRAGMENT_SHADER, fsSource);
      var prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        var log = gl.getProgramInfoLog(prog) || 'unknown link error';
        gl.deleteProgram(prog);
        throw new Error('WebGL2 program: ' + log);
      }
      var u = {};
      for (var i = 0; i < uniforms.length; i++) u[uniforms[i]] = gl.getUniformLocation(prog, uniforms[i]);
      return { program: prog, u: u };
    }

    var bgProg = program(GLSL_BG_VS, GLSL_BG_FS, ['uResolution']);
    var starProg = program(GLSL_STAR_VS, GLSL_STAR_FS, ['uViewProj', 'uTime', 'uDensity']);
    var gridProg = program(GLSL_GRID_VS, GLSL_GRID_FS, ['uViewProj', 'uTime']);
    var solidProg = program(GLSL_SOLID_VS, GLSL_SOLID_FS, ['uViewProj', 'uModel', 'uEye', 'uTime', 'uWire', 'uMode']);

    function buffer(data) {
      var buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      return buf;
    }

    function vaoFrom(buf, attrs) {
      var vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      for (var i = 0; i < attrs.length; i++) {
        var a = attrs[i];
        gl.enableVertexAttribArray(a.location);
        gl.vertexAttribPointer(a.location, a.size, gl.FLOAT, false, a.stride, a.offset);
      }
      gl.bindVertexArray(null);
      return vao;
    }

    var solidAttrs = [
      { location: 0, size: 3, offset: 0, stride: 64 },
      { location: 1, size: 3, offset: 16, stride: 64 },
      { location: 2, size: 3, offset: 32, stride: 64 },
      { location: 3, size: 3, offset: 48, stride: 64 }
    ];
    var starAttrs = [
      { location: 0, size: 4, offset: 0, stride: 48 },
      { location: 1, size: 4, offset: 16, stride: 48 },
      { location: 2, size: 2, offset: 32, stride: 48 }
    ];

    var crystalData = solidVertexData(geometry.crystal);
    var ringData = solidVertexData(geometry.rings);
    var starData = starVertexData(geometry.stars);
    var gridData = gridVertexData();

    var crystalVao = vaoFrom(buffer(crystalData), solidAttrs);
    var ringVao = vaoFrom(buffer(ringData), solidAttrs);
    var starVao = vaoFrom(buffer(starData), starAttrs);
    var gridVao = vaoFrom(buffer(gridData), [{ location: 0, size: 4, offset: 0, stride: 16 }]);
    var emptyVao = gl.createVertexArray();
    var crystalVerts = crystalData.length / 16;
    var ringVerts = ringData.length / 16;
    var starVerts = starData.length / 12;

    var detail = 'WebGL2';
    try {
      var dbg = gl.getExtension('WEBGL_debug_renderer_info');
      if (dbg) detail = String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || 'WebGL2');
      else detail = String(gl.getParameter(gl.RENDERER) || 'WebGL2');
    } catch (e) { /* keep default detail */ }

    var disposed = false;

    function resize(w, h) {
      gl.viewport(0, 0, w, h);
    }

    function render() {
      if (disposed) return;
      var w = canvas.width;
      var h = canvas.height;
      if (!w || !h) return;
      var aspect = w / h;
      var f = computeFrame(state, aspect, false);

      gl.viewport(0, 0, w, h);
      gl.disable(gl.BLEND);
      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.clearColor(0.012, 0.018, 0.035, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      /* Fullscreen background triangle. */
      gl.useProgram(bgProg.program);
      gl.uniform2f(bgProg.u.uResolution, w, h);
      gl.bindVertexArray(emptyVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      /* Additive starfield (including the soft halo quads). */
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.useProgram(starProg.program);
      gl.uniformMatrix4fv(starProg.u.uViewProj, false, f.viewProj);
      gl.uniform1f(starProg.u.uTime, state.time);
      gl.uniform1f(starProg.u.uDensity, state.starDensity);
      gl.bindVertexArray(starVao);
      gl.drawArrays(gl.TRIANGLES, 0, starVerts);

      /* Additive ground grid. */
      gl.useProgram(gridProg.program);
      gl.uniformMatrix4fv(gridProg.u.uViewProj, false, f.viewProj);
      gl.uniform1f(gridProg.u.uTime, state.time);
      gl.bindVertexArray(gridVao);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      /* Opaque, depth-tested crystal then rings. */
      gl.disable(gl.BLEND);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LESS);
      gl.depthMask(true);
      gl.useProgram(solidProg.program);
      gl.uniformMatrix4fv(solidProg.u.uViewProj, false, f.viewProj);
      gl.uniform3f(solidProg.u.uEye, f.eye[0], f.eye[1], f.eye[2]);
      gl.uniform1f(solidProg.u.uTime, state.time);
      gl.uniform1f(solidProg.u.uWire, state.wireMix);

      gl.uniformMatrix4fv(solidProg.u.uModel, false, f.crystal);
      gl.uniform1f(solidProg.u.uMode, 0);
      gl.bindVertexArray(crystalVao);
      gl.drawArrays(gl.TRIANGLES, 0, crystalVerts);

      gl.uniformMatrix4fv(solidProg.u.uModel, false, f.rings);
      gl.uniform1f(solidProg.u.uMode, 1);
      gl.bindVertexArray(ringVao);
      gl.drawArrays(gl.TRIANGLES, 0, ringVerts);

      gl.bindVertexArray(null);
    }

    function dispose() {
      if (disposed) return;
      disposed = true;
      try {
        gl.deleteVertexArray(crystalVao);
        gl.deleteVertexArray(ringVao);
        gl.deleteVertexArray(starVao);
        gl.deleteVertexArray(gridVao);
        gl.deleteVertexArray(emptyVao);
        gl.deleteProgram(bgProg.program);
        gl.deleteProgram(starProg.program);
        gl.deleteProgram(gridProg.program);
        gl.deleteProgram(solidProg.program);
      } catch (e) { /* context may already be gone */ }
    }

    return {
      kind: 'webgl2',
      detail: detail,
      resize: resize,
      render: render,
      dispose: dispose
    };
  }

  /* ========================================================================
     6. WebGPU renderer
     ======================================================================== */

  async function createWebGPURenderer(canvas, state, geometry, onFatal) {
    if (!navigator.gpu) return null;

    var adapter = null;
    try {
      adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    } catch (e) { adapter = null; }
    if (!adapter) {
      try { adapter = await navigator.gpu.requestAdapter(); } catch (e) { adapter = null; }
    }
    if (!adapter) return null;

    var device = null;
    try {
      device = await adapter.requestDevice();
    } catch (e) {
      return null;
    }

    var format = navigator.gpu.getPreferredCanvasFormat();
    var MSAA = 4;
    var DEPTH_FORMAT = 'depth24plus';

    var adapterDetail = '';
    try {
      var info = adapter.info || {};
      adapterDetail = [info.vendor, info.architecture, info.device, info.description]
        .filter(function (s) { return s; }).join(' · ');
    } catch (e) { adapterDetail = ''; }

    /* Compile first, before touching the canvas context: a WGSL/pipeline
       failure here leaves the canvas free for the WebGL2 fallback. */
    var module = device.createShaderModule({ code: WGSL });
    if (module.getCompilationInfo) {
      var comp = await module.getCompilationInfo();
      var messages = comp.messages || [];
      for (var mi = 0; mi < messages.length; mi++) {
        if (messages[mi].type === 'error') {
          try { device.destroy(); } catch (e) {}
          throw new Error('WGSL ' + (messages[mi].lineNum || '?') + ': ' + messages[mi].message);
        }
      }
    }

    device.pushErrorScope('validation');

    var uniformLayout = device.createBindGroupLayout({
      entries: [{
        binding: 0,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform' }
      }]
    });
    var pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [uniformLayout] });

    var additiveBlend = {
      color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }
    };

    function pipeline(vertexEntry, fragmentEntry, buffers, options) {
      options = options || {};
      return device.createRenderPipeline({
        layout: pipelineLayout,
        vertex: { module: module, entryPoint: vertexEntry, buffers: buffers || [] },
        fragment: {
          module: module,
          entryPoint: fragmentEntry,
          targets: [{ format: format, blend: options.blend }]
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: {
          format: DEPTH_FORMAT,
          depthWriteEnabled: !!options.depthWrite,
          depthCompare: options.depthTest ? 'less' : 'always'
        },
        multisample: { count: MSAA }
      });
    }

    var solidBuffers = [{
      arrayStride: 64,
      stepMode: 'vertex',
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 16, format: 'float32x3' },
        { shaderLocation: 2, offset: 32, format: 'float32x3' },
        { shaderLocation: 3, offset: 48, format: 'float32x3' }
      ]
    }];
    var starBuffers = [{
      arrayStride: 48,
      stepMode: 'vertex',
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x4' },
        { shaderLocation: 1, offset: 16, format: 'float32x4' },
        { shaderLocation: 2, offset: 32, format: 'float32x2' }
      ]
    }];
    var gridBuffers = [{
      arrayStride: 16,
      stepMode: 'vertex',
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }]
    }];

    var bgPipeline = pipeline('vsBg', 'fsBg');
    var starPipeline = pipeline('vsStar', 'fsStar', starBuffers, { blend: additiveBlend });
    var gridPipeline = pipeline('vsGrid', 'fsGrid', gridBuffers, { blend: additiveBlend });
    var solidPipeline = pipeline('vsSolid', 'fsSolid', solidBuffers, { depthWrite: true, depthTest: true });

    var scopeError = await device.popErrorScope();
    if (scopeError) {
      try { device.destroy(); } catch (e) {}
      throw new Error('WebGPU validation: ' + scopeError.message);
    }

    var context = canvas.getContext('webgpu');
    if (!context) {
      try { device.destroy(); } catch (e) {}
      return null;
    }

    try {
      context.configure({ device: device, format: format, alphaMode: 'opaque' });
    } catch (e) {
      try { device.destroy(); } catch (e2) {}
      return null;
    }

    function gpuBuffer(data, usage) {
      var size = Math.max(4, Math.ceil(data.byteLength / 4) * 4);
      var buf = device.createBuffer({ size: size, usage: usage | GPUBufferUsage.COPY_DST });
      if (data.byteLength) device.queue.writeBuffer(buf, 0, data);
      return buf;
    }

    var crystalData = solidVertexData(geometry.crystal);
    var ringData = solidVertexData(geometry.rings);
    var starData = starVertexData(geometry.stars);
    var gridData = gridVertexData();

    var crystalBuffer = gpuBuffer(crystalData, GPUBufferUsage.VERTEX);
    var ringBuffer = gpuBuffer(ringData, GPUBufferUsage.VERTEX);
    var starBuffer = gpuBuffer(starData, GPUBufferUsage.VERTEX);
    var gridBuffer = gpuBuffer(gridData, GPUBufferUsage.VERTEX);

    var crystalVerts = crystalData.length / 16;
    var ringVerts = ringData.length / 16;
    var starVerts = starData.length / 12;

    function uniformBuffer() {
      return device.createBuffer({
        size: 256,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      });
    }

    var uniformBuffers = {
      bg: uniformBuffer(),
      stars: uniformBuffer(),
      grid: uniformBuffer(),
      crystal: uniformBuffer(),
      rings: uniformBuffer()
    };
    var bindGroups = {};
    Object.keys(uniformBuffers).forEach(function (key) {
      bindGroups[key] = device.createBindGroup({
        layout: uniformLayout,
        entries: [{ binding: 0, resource: { buffer: uniformBuffers[key], size: 256 } }]
      });
    });

    var uniformScratch = new Float32Array(64);
    var identity = mat4Identity();

    function writeUniform(key, viewProj, model, eye, time, wire, mode, density, w, h, dpr) {
      var o = uniformScratch;
      o.set(viewProj, 0);
      o.set(model, 16);
      o[32] = eye[0]; o[33] = eye[1]; o[34] = eye[2]; o[35] = time;
      o[36] = wire; o[37] = mode; o[38] = density; o[39] = w / h;
      o[40] = w; o[41] = h; o[42] = dpr; o[43] = 0;
      device.queue.writeBuffer(uniformBuffers[key], 0, o);
    }

    var msaaTexture = null;
    var msaaView = null;
    var depthTexture = null;
    var depthView = null;
    var currentW = 0;
    var currentH = 0;
    var disposed = false;

    function resize(w, h) {
      if (disposed) return;
      if (w === currentW && h === currentH && msaaTexture) return;
      currentW = w;
      currentH = h;
      if (msaaTexture) msaaTexture.destroy();
      if (depthTexture) depthTexture.destroy();
      msaaTexture = device.createTexture({
        size: [w, h],
        sampleCount: MSAA,
        format: format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT
      });
      msaaView = msaaTexture.createView();
      depthTexture = device.createTexture({
        size: [w, h],
        sampleCount: MSAA,
        format: DEPTH_FORMAT,
        usage: GPUTextureUsage.RENDER_ATTACHMENT
      });
      depthView = depthTexture.createView();
      try {
        context.configure({ device: device, format: format, alphaMode: 'opaque' });
      } catch (e) { /* if this fails the next render throws and the controller can fall back */ }
    }

    function render() {
      if (disposed) return;
      var w = canvas.width;
      var h = canvas.height;
      if (!w || !h || !msaaTexture) return;
      var aspect = w / h;
      var f = computeFrame(state, aspect, true);
      var eye = f.eye;
      var time = state.time;
      var density = state.starDensity;
      var dpr = state.dpr || 1;

      writeUniform('bg', identity, identity, eye, time, 0, 0, density, w, h, dpr);
      writeUniform('stars', f.viewProj, identity, eye, time, 0, 0, density, w, h, dpr);
      writeUniform('grid', f.viewProj, identity, eye, time, 0, 0, density, w, h, dpr);
      writeUniform('crystal', f.viewProj, f.crystal, eye, time, state.wireMix, 0, density, w, h, dpr);
      writeUniform('rings', f.viewProj, f.rings, eye, time, 0, 1, density, w, h, dpr);

      var current = context.getCurrentTexture();
      var resolveView = current.createView();
      var encoder = device.createCommandEncoder();
      var pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: msaaView,
          resolveTarget: resolveView,
          clearValue: { r: 0.012, g: 0.018, b: 0.035, a: 1.0 },
          loadOp: 'clear',
          storeOp: 'discard'
        }],
        depthStencilAttachment: {
          view: depthView,
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'discard'
        }
      });

      pass.setPipeline(bgPipeline);
      pass.setBindGroup(0, bindGroups.bg);
      pass.draw(3);

      pass.setPipeline(starPipeline);
      pass.setBindGroup(0, bindGroups.stars);
      pass.setVertexBuffer(0, starBuffer);
      pass.draw(starVerts);

      pass.setPipeline(gridPipeline);
      pass.setBindGroup(0, bindGroups.grid);
      pass.setVertexBuffer(0, gridBuffer);
      pass.draw(6);

      pass.setPipeline(solidPipeline);
      pass.setBindGroup(0, bindGroups.crystal);
      pass.setVertexBuffer(0, crystalBuffer);
      pass.draw(crystalVerts);

      pass.setBindGroup(0, bindGroups.rings);
      pass.setVertexBuffer(0, ringBuffer);
      pass.draw(ringVerts);

      pass.end();
      device.queue.submit([encoder.finish()]);
    }

    function dispose() {
      if (disposed) return;
      disposed = true;
      try {
        if (msaaTexture) msaaTexture.destroy();
        if (depthTexture) depthTexture.destroy();
        crystalBuffer.destroy();
        ringBuffer.destroy();
        starBuffer.destroy();
        gridBuffer.destroy();
        Object.keys(uniformBuffers).forEach(function (k) { uniformBuffers[k].destroy(); });
        device.destroy();
      } catch (e) { /* best effort */ }
    }

    /* An unexpected device loss should not leave a frozen, unexplained canvas.
       Report it so the controller can try the WebGL2 fallback. */
    var lostReported = false;
    if (device.lost && device.lost.then) {
      device.lost.then(function (info) {
        if (disposed || lostReported) return;
        lostReported = true;
        if (onFatal) onFatal(new Error('WebGPU device lost: ' + ((info && info.message) || 'unknown')));
      });
    }

    resize(canvas.width, canvas.height);

    return {
      kind: 'webgpu',
      detail: adapterDetail || 'WebGPU',
      resize: resize,
      render: render,
      dispose: dispose
    };
  }

  /* ========================================================================
     7. Canvas 2D fallback renderer
     ------------------------------------------------------------------------
     If neither WebGPU nor WebGL2 can be created, the same geometry is painted
     with the Canvas 2D API: projected triangles sorted back-to-front, projected
     ring paths, star dots and a projected ground grid over a gradient sky.
     ======================================================================== */

  function createCanvas2DRenderer(canvas, state, geometry) {
    var ctx = null;
    try {
      ctx = canvas.getContext('2d', { alpha: false });
    } catch (e) { ctx = null; }
    if (!ctx) return null;

    var disposed = false;

    function project(viewProj, p) {
      var x = viewProj[0] * p[0] + viewProj[4] * p[1] + viewProj[8] * p[2] + viewProj[12];
      var y = viewProj[1] * p[0] + viewProj[5] * p[1] + viewProj[9] * p[2] + viewProj[13];
      var w = viewProj[3] * p[0] + viewProj[7] * p[1] + viewProj[11] * p[2] + viewProj[15];
      return [x, y, w];
    }

    function toScreen(w, h, x, y, ww) {
      return [(x / ww * 0.5 + 0.5) * w, (0.5 - y / ww * 0.5) * h];
    }

    function transformPoint(m, p) {
      return [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]
      ];
    }

    function transformDir(m, p) {
      return [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2]
      ];
    }

    function viewDepth(view, p) {
      return view[2] * p[0] + view[6] * p[1] + view[10] * p[2] + view[14];
    }

    function css(c, alpha) {
      var r = Math.round(clamp(c[0], 0, 1) * 255);
      var g = Math.round(clamp(c[1], 0, 1) * 255);
      var b = Math.round(clamp(c[2], 0, 1) * 255);
      return 'rgba(' + r + ',' + g + ',' + b + ',' + clamp(alpha, 0, 1).toFixed(3) + ')';
    }

    function render() {
      if (disposed) return;
      var w = canvas.width;
      var h = canvas.height;
      if (!w || !h) return;
      var aspect = w / h;
      var f = computeFrame(state, aspect, false);
      var dpr = state.dpr || 1;
      var unit = Math.max(1, h / 650);

      /* sky gradient */
      var sky = ctx.createLinearGradient(0, 0, 0, h);
      sky.addColorStop(0, '#081426');
      sky.addColorStop(0.55, '#050b17');
      sky.addColorStop(1, '#02040a');
      ctx.fillStyle = sky;
      ctx.fillRect(0, 0, w, h);

      function glow(x, y, r, color, alpha) {
        var g = ctx.createRadialGradient(x, y, 0, x, y, r);
        g.addColorStop(0, css(color, alpha));
        g.addColorStop(1, css(color, 0));
        ctx.fillStyle = g;
        ctx.fillRect(0, 0, w, h);
      }
      glow(w * 0.08, h * 0.86, h * 0.95, [0.43, 0.95, 0.71], 0.14);
      glow(w * 0.92, h * 0.42, h * 0.8, [0.32, 0.78, 1.0], 0.1);
      glow(w * 0.55, h * 0.05, h * 0.7, [0.72, 0.62, 1.0], 0.09);
      glow(w * 0.5, h * 0.5, h * 0.62, [0.1, 0.32, 0.38], 0.32);

      /* stars */
      var projectedStars = [];
      for (var si = 0; si < geometry.stars.length; si++) {
        var st = geometry.stars[si];
        if (st.halo) continue;
        var hash = (Math.sin(st.phase * 91.7) * 43758.5453) % 1;
        hash = hash < 0 ? hash + 1 : hash;
        if (hash > state.starDensity) continue;
        var sc = project(f.viewProj, st.center);
        if (sc[2] <= 0.2) continue;
        var sp = toScreen(w, h, sc[0], sc[1], sc[2]);
        if (sp[0] < -12 || sp[0] > w + 12 || sp[1] < -12 || sp[1] > h + 12) continue;
        var tw = 0.72 + 0.28 * Math.sin(state.time * 1.6 + st.phase * 3);
        projectedStars.push({ x: sp[0], y: sp[1], r: Math.max(0.7, st.size * h * 0.5), color: st.color, alpha: 0.55 * tw + 0.25, tw: tw });
      }
      for (var sj = 0; sj < projectedStars.length; sj++) {
        var ps = projectedStars[sj];
        ctx.beginPath();
        ctx.arc(ps.x, ps.y, Math.max(0.65, ps.r * 0.62), 0, TAU);
        ctx.fillStyle = css(ps.color, ps.alpha);
        ctx.fill();
      }

      /* ground grid, projected from the same plane as the GPU grid */
      ctx.save();
      ctx.lineWidth = Math.max(1, 0.85 * dpr);
      var gs = 0.72;
      for (var gi = -14; gi <= 14; gi++) {
        var fa = Math.max(0, 1 - Math.abs(gi) / 14);
        ctx.strokeStyle = 'rgba(86, 178, 255, ' + (0.14 * fa * fa).toFixed(3) + ')';
        var a0 = project(f.viewProj, [gi * gs, GRID_Y, -11]);
        var a1 = project(f.viewProj, [gi * gs, GRID_Y, 11]);
        if (a0[2] > 0.15 && a1[2] > 0.15) {
          var p0 = toScreen(w, h, a0[0], a0[1], a0[2]);
          var p1 = toScreen(w, h, a1[0], a1[1], a1[2]);
          ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
        }
        var b0 = project(f.viewProj, [-11, GRID_Y, gi * gs]);
        var b1 = project(f.viewProj, [11, GRID_Y, gi * gs]);
        if (b0[2] > 0.15 && b1[2] > 0.15) {
          var q0 = toScreen(w, h, b0[0], b0[1], b0[2]);
          var q1 = toScreen(w, h, b1[0], b1[1], b1[2]);
          ctx.beginPath(); ctx.moveTo(q0[0], q0[1]); ctx.lineTo(q1[0], q1[1]); ctx.stroke();
        }
      }
      ctx.restore();

      /* rings behind the crystal */
      var ringCols = ['rgba(110, 242, 182, ', 'rgba(82, 200, 255, ', 'rgba(182, 156, 255, '];
      for (var ri = 0; ri < geometry.ringPaths.length; ri++) {
        var path = geometry.ringPaths[ri];
        var pts = [];
        var ok = true;
        for (var pi = 0; pi < path.length; pi++) {
          var wp = transformPoint(f.rings, path[pi]);
          var rp = project(f.viewProj, wp);
          if (rp[2] <= 0.2) { ok = false; break; }
          pts.push(toScreen(w, h, rp[0], rp[1], rp[2]));
        }
        if (!ok || pts.length < 2) continue;
        function strokePath(width, alpha, colorPrefix) {
          ctx.beginPath();
          ctx.moveTo(pts[0][0], pts[0][1]);
          for (var k = 1; k < pts.length; k++) ctx.lineTo(pts[k][0], pts[k][1]);
          ctx.closePath();
          ctx.lineWidth = width;
          ctx.strokeStyle = colorPrefix + alpha.toFixed(3) + ')';
          ctx.stroke();
        }
        ctx.save();
        ctx.shadowColor = ringCols[ri] + '0.65)';
        ctx.shadowBlur = 12 * unit;
        strokePath(3.4 * unit, 0.35, ringCols[ri]);
        ctx.shadowBlur = 0;
        strokePath(1.2 * unit, 0.95, ringCols[ri]);
        ctx.restore();
      }

      /* crystal: project, cull back faces, light, sort back-to-front */
      var view = f.view;
      var eye = f.eye;
      var L = vecNormalize([0.45, 0.85, 0.7]);
      var rim = [0.42, 0.95, 0.86];
      var faces = [];
      for (var ti = 0; ti < geometry.crystal.length; ti++) {
        var tri = geometry.crystal[ti];
        var aw = transformPoint(f.crystal, tri.a);
        var bw = transformPoint(f.crystal, tri.b);
        var cw = transformPoint(f.crystal, tri.c);
        var nw = vecNormalize(transformDir(f.crystal, tri.normal));
        var centroid = [(aw[0] + bw[0] + cw[0]) / 3, (aw[1] + bw[1] + cw[1]) / 3, (aw[2] + bw[2] + cw[2]) / 3];
        var toEye = vecNormalize(vecSub(eye, centroid));
        var facing = vecDot(nw, toEye);
        if (facing <= 0.02) continue;
        var ap = project(f.viewProj, aw);
        var bp = project(f.viewProj, bw);
        var cp = project(f.viewProj, cw);
        if (ap[2] <= 0.2 || bp[2] <= 0.2 || cp[2] <= 0.2) continue;
        var ndl = Math.max(0, vecDot(nw, L));
        var H = vecNormalize([L[0] + toEye[0], L[1] + toEye[1], L[2] + toEye[2]]);
        var spec = Math.pow(Math.max(0, vecDot(nw, H)), 48);
        var fres = Math.pow(1 - Math.max(0, facing), 2.6);
        var base = tri.color;
        var lit = [
          base[0] * (0.34 + 0.92 * ndl) + spec * 0.6 + (rim[0] * 0.65 + base[0] * 0.35) * fres * 1.1,
          base[1] * (0.34 + 0.92 * ndl) + spec * 0.6 + (rim[1] * 0.65 + base[1] * 0.35) * fres * 1.1,
          base[2] * (0.34 + 0.92 * ndl) + spec * 0.6 + (rim[2] * 0.65 + base[2] * 0.35) * fres * 1.1
        ];
        var A = toScreen(w, h, ap[0], ap[1], ap[2]);
        var B = toScreen(w, h, bp[0], bp[1], bp[2]);
        var C = toScreen(w, h, cp[0], cp[1], cp[2]);
        faces.push({ depth: viewDepth(view, centroid), A: A, B: B, C: C, color: lit, base: base });
      }
      faces.sort(function (x, y) { return x.depth - y.depth; });

      var wire = state.wireMix;
      for (var fi = 0; fi < faces.length; fi++) {
        var face = faces[fi];
        ctx.beginPath();
        ctx.moveTo(face.A[0], face.A[1]);
        ctx.lineTo(face.B[0], face.B[1]);
        ctx.lineTo(face.C[0], face.C[1]);
        ctx.closePath();
        var fill = wire > 0.5
          ? [face.base[0] * 0.12, face.base[1] * 0.12, face.base[2] * 0.16]
          : face.color;
        ctx.fillStyle = css(fill, 1);
        ctx.fill();
        ctx.lineJoin = 'round';
        ctx.lineWidth = (wire > 0.5 ? 1.7 : 0.8) * unit;
        ctx.strokeStyle = wire > 0.5 ? 'rgba(170, 255, 232, 0.95)' : 'rgba(200, 255, 240, 0.20)';
        ctx.stroke();
      }

      /* vignette */
      var vg = ctx.createRadialGradient(w / 2, h / 2, Math.min(w, h) * 0.3, w / 2, h / 2, Math.max(w, h) * 0.75);
      vg.addColorStop(0, 'rgba(0,0,0,0)');
      vg.addColorStop(1, 'rgba(0,0,0,0.46)');
      ctx.fillStyle = vg;
      ctx.fillRect(0, 0, w, h);
    }

    function dispose() { disposed = true; }

    return {
      kind: '2d',
      detail: 'Canvas 2D painter fallback',
      resize: function () {},
      render: render,
      dispose: dispose
    };
  }

  /* ========================================================================
     8. Controller: sizing, render loop, controls, badges
     ======================================================================== */

  function init() {
    var stage = document.getElementById('render-stage');
    var initialCanvas = document.getElementById('render-canvas');
    var shell = document.getElementById('render-shell');
    if (!stage || !initialCanvas || !shell) return;

    var canvas = initialCanvas;
    var geometry = buildGeometry();

    function byId(id) { return document.getElementById(id); }
    var els = {
      backend: byId('render-backend'),
      fps: byId('render-fps'),
      res: byId('render-res'),
      note: byId('render-scene-note'),
      pause: byId('render-pause'),
      wire: byId('render-wire'),
      quality: byId('render-quality'),
      reset: byId('render-reset'),
      live: byId('render-live-scene'),
      status: byId('render-status')
    };
    var readouts = Array.prototype.slice.call(document.querySelectorAll('.render-readout'));
    var tabButtons = Array.prototype.slice.call(document.querySelectorAll('.scene-tab[data-scene]'));

    var prefersReduced = false;
    try {
      prefersReduced = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
    } catch (e) { prefersReduced = false; }

    /* Scene metadata: the crystal lives here, scenes 02-04 register theirs in
       docs/scenes.js. `wire`, `pitchMin`/`pitchMax` and `readout` let each
       scene reuse the same controls with scene-appropriate behaviour. */
    var extraDefs = (window.RattleSceneDefs && typeof window.RattleSceneDefs === 'object') ? window.RattleSceneDefs : {};
    var SCENE_META = {
      crystal: {
        label: 'Crystal',
        live: 'rattle crystal',
        aria: 'A live 3D render: a faceted mint, cyan and violet RattleGPU crystal with rim light, three orbit rings, a starfield and a fading ground grid, slowly rotating above a dark blue glow. Drag, or use the arrow keys when focused, to orbit the camera.',
        yaw: DEFAULT_YAW,
        pitch: DEFAULT_PITCH,
        pitchMin: PITCH_MIN,
        pitchMax: PITCH_MAX,
        wire: true,
        wgsl: 'WGSL · 4× MSAA',
        glsl: 'GLSL ES 3.00',
        readout: function (s) {
          return 'yaw ' + Math.round(s.yaw * 180 / Math.PI) + '° · pitch ' + Math.round(s.pitch * 180 / Math.PI) + '°';
        }
      }
    };
    var SCENE_ORDER = ['crystal'];
    Object.keys(extraDefs).forEach(function (id) {
      var def = extraDefs[id];
      if (!def || !def.meta) return;
      SCENE_META[id] = def.meta;
      SCENE_ORDER.push(id);
    });
    var sceneId = 'crystal';
    try {
      var wantedScene = (new URLSearchParams(window.location.search).get('scene') || '').toLowerCase();
      if (wantedScene && SCENE_META[wantedScene]) sceneId = wantedScene;
    } catch (e) { /* keep the crystal */ }

    var state = {
      time: 1.35,
      paused: prefersReduced,
      wireTarget: 0,
      wireMix: 0,
      yaw: SCENE_META[sceneId].yaw,
      pitch: SCENE_META[sceneId].pitch,
      quality: 'auto',
      starDensity: QUALITY.auto.density,
      dpr: 1,
      cssW: 0,
      cssH: 0,
      width: 0,
      height: 0,
      fps: 0,
      frames: 0
    };

    var renderer = null;
    var activeKind = 'boot';
    var backendDetail = '';
    var rafId = 0;
    var running = false;
    var lastNow = 0;
    var fpsSince = 0;
    var fpsFrames = 0;
    var pendingProbe = null;
    var probeCanvas = null;
    var probeCtx = null;
    var switching = false;
    var disposed = false;
    var lostHandled = false;
    var sceneToken = 0;

    function setStatus(text) {
      if (els.status) els.status.textContent = text;
    }

    function backendLabel(kind) {
      if (kind === 'webgpu') return 'WebGPU';
      if (kind === 'webgl2') return 'WebGL2';
      if (kind === '2d') return 'Canvas 2D';
      if (kind === 'failed') return 'no renderer';
      return 'probing GPU…';
    }

    function currentMeta() {
      return SCENE_META[sceneId] || SCENE_META.crystal;
    }

    function clampPitch(p) {
      var meta = currentMeta();
      var lo = meta.pitchMin !== undefined ? meta.pitchMin : PITCH_MIN;
      var hi = meta.pitchMax !== undefined ? meta.pitchMax : PITCH_MAX;
      return clamp(p, lo, hi);
    }

    function sceneNote(kind) {
      var meta = currentMeta();
      if (kind === 'webgpu') return (meta.wgsl || 'WGSL') + ' · WebGPU raster';
      if (kind === 'webgl2') return (meta.glsl || 'GLSL ES 3.00') + ' · WebGL2 raster';
      if (kind === '2d') return 'Canvas 2D painter · fallback';
      return 'awaiting GPU';
    }

    function updateBackendChrome(kind, detail) {
      activeKind = kind;
      backendDetail = detail || '';
      shell.setAttribute('data-backend', kind);
      if (els.backend) {
        els.backend.setAttribute('data-backend', kind);
        els.backend.textContent = backendLabel(kind);
        els.backend.title = detail ? backendLabel(kind) + ' — ' + detail : backendLabel(kind);
      }
      if (els.note) els.note.textContent = sceneNote(kind);
      if (kind !== 'boot' && kind !== 'failed') {
        setStatus(currentMeta().label + ' scene · ' + backendLabel(kind) + ' renderer active' + (detail ? ' (' + detail + ')' : '') + '.');
      }
    }

    function updateFpsBadge() {
      if (!els.fps) return;
      if (state.paused) {
        els.fps.textContent = 'paused';
      } else {
        els.fps.textContent = state.fps ? Math.round(state.fps) + ' fps' : '— fps';
      }
    }

    function updateCameraReadout() {
      var meta = currentMeta();
      var text = meta.readout ? meta.readout(state) : '';
      for (var i = 0; i < readouts.length; i++) readouts[i].textContent = text;
    }

    /* Reflect the active scene in tabs, HUD copy, legend (CSS), canvas label
       and the Wireframe button's visibility. */
    function updateSceneChrome(id) {
      var meta = SCENE_META[id] || SCENE_META.crystal;
      shell.setAttribute('data-scene', id);
      for (var i = 0; i < tabButtons.length; i++) {
        var tab = tabButtons[i];
        var on = tab.getAttribute('data-scene') === id;
        tab.setAttribute('aria-selected', on ? 'true' : 'false');
        tab.setAttribute('tabindex', on ? '0' : '-1');
      }
      if (els.live) els.live.textContent = meta.live;
      if (canvas && canvas.setAttribute) canvas.setAttribute('aria-label', meta.aria);
      if (els.wire) {
        els.wire.hidden = !meta.wire;
        if (!meta.wire) els.wire.setAttribute('aria-pressed', 'false');
      }
      updateCameraReadout();
    }

    function currentDpr() {
      var device = window.devicePixelRatio || 1;
      var q = state.quality;
      if (q === 'high') return 2;
      if (q === 'medium') return 1.25;
      if (q === 'low') return 1;
      return clamp(device, 1, 2);
    }

    function applySize() {
      var rect = stage.getBoundingClientRect();
      var cssW = Math.round(rect.width);
      var cssH = Math.round(rect.height);
      if (cssW < 2 || cssH < 2) return false;
      var dpr = currentDpr();
      /* Keep the drawing buffer under ~3.6M pixels even on very large screens. */
      var maxPixels = 3600000;
      if (cssW * cssH * dpr * dpr > maxPixels) {
        dpr = Math.sqrt(maxPixels / (cssW * cssH));
      }
      var w = Math.max(1, Math.round(cssW * dpr));
      var h = Math.max(1, Math.round(cssH * dpr));
      var changed = w !== state.width || h !== state.height || dpr !== state.dpr;
      state.cssW = cssW;
      state.cssH = cssH;
      state.dpr = dpr;
      state.width = w;
      state.height = h;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      if (els.res) {
        els.res.textContent = w + ' × ' + h;
        els.res.title = 'Canvas drawing buffer: ' + w + ' × ' + h + ' px (' + cssW + ' × ' + cssH + ' CSS px @ ' + (Math.round(dpr * 100) / 100) + '×)';
      }
      if (renderer) renderer.resize(w, h);
      if (changed && state.paused && renderer) renderFrame();
      return true;
    }

    function applyQuality() {
      var q = QUALITY[state.quality] ? state.quality : 'auto';
      state.quality = q;
      state.starDensity = QUALITY[q].density;
      if (els.quality && els.quality.value !== q) els.quality.value = q;
      applySize();
      if (state.paused && renderer) renderFrame();
    }

    function renderFrame() {
      if (!renderer || disposed) {
        if (pendingProbe) {
          var early = pendingProbe;
          pendingProbe = null;
          early({ error: 'renderer not ready', backend: activeKind });
        }
        return;
      }
      try {
        renderer.render();
        state.frames++;
      } catch (err) {
        handleRenderError(err);
        return;
      }
      if (pendingProbe) {
        var resolve = pendingProbe;
        pendingProbe = null;
        try { resolve(sampleCanvas()); } catch (e) { resolve({ error: String(e) }); }
      }
    }

    /* A small luminance sample of the current canvas, for automated checks.
       Called synchronously right after render so WebGL's default framebuffer
       and the WebGPU swap-chain image are both still readable. */
    function sampleCanvas() {
      var w = 64;
      var h = 36;
      if (!probeCanvas) {
        probeCanvas = document.createElement('canvas');
        probeCanvas.width = w;
        probeCanvas.height = h;
        probeCtx = probeCanvas.getContext('2d', { willReadFrequently: true });
      }
      if (!probeCtx) return { error: '2d probe unavailable', backend: activeKind };
      probeCtx.drawImage(canvas, 0, 0, w, h);
      var data = probeCtx.getImageData(0, 0, w, h).data;
      var n = w * h;
      var sum = 0, sum2 = 0, min = 255, max = 0, dark = 0;
      var seen = {};
      var unique = 0;
      for (var i = 0; i < n; i++) {
        var r = data[i * 4], g = data[i * 4 + 1], b = data[i * 4 + 2];
        var lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sum += lum;
        sum2 += lum * lum;
        if (lum < min) min = lum;
        if (lum > max) max = lum;
        if (lum < 12) dark++;
        var key = (r >> 3) + ',' + (g >> 3) + ',' + (b >> 3);
        if (!seen[key]) { seen[key] = 1; unique++; }
      }
      var mean = sum / n;
      var variance = Math.max(0, sum2 / n - mean * mean);
      return {
        backend: activeKind,
        width: canvas.width,
        height: canvas.height,
        sampledWidth: w,
        sampledHeight: h,
        samples: n,
        meanLuminance: Math.round(mean * 100) / 100,
        varianceLuminance: Math.round(variance * 100) / 100,
        stdLuminance: Math.round(Math.sqrt(variance) * 100) / 100,
        minLuminance: Math.round(min * 100) / 100,
        maxLuminance: Math.round(max * 100) / 100,
        darkFraction: Math.round((dark / n) * 1000) / 1000,
        uniqueColorBuckets: unique
      };
    }

    /* ---- loop ---------------------------------------------------------- */

    function frame(now) {
      if (!running) return;
      var dt = lastNow ? Math.min((now - lastNow) / 1000, 0.06) : 0.016;
      lastNow = now;
      state.time += dt;
      var d = state.wireTarget - state.wireMix;
      state.wireMix += d * Math.min(1, dt * 9);
      if (Math.abs(state.wireTarget - state.wireMix) < 0.001) state.wireMix = state.wireTarget;

      renderFrame();

      if (!fpsSince) { fpsSince = now; fpsFrames = 0; }
      fpsFrames++;
      var elapsed = now - fpsSince;
      if (elapsed >= 500) {
        state.fps = (fpsFrames * 1000) / elapsed;
        fpsSince = now;
        fpsFrames = 0;
        updateFpsBadge();
      }

      rafId = window.requestAnimationFrame(frame);
    }

    function startLoop() {
      if (running || !renderer) return;
      running = true;
      lastNow = 0;
      fpsSince = 0;
      fpsFrames = 0;
      state.fps = 0;
      updateFpsBadge();
      rafId = window.requestAnimationFrame(frame);
    }

    function stopLoop() {
      running = false;
      if (rafId) window.cancelAnimationFrame(rafId);
      rafId = 0;
      lastNow = 0;
    }

    function setPaused(paused, announce) {
      state.paused = !!paused;
      if (els.pause) {
        els.pause.textContent = state.paused ? 'Resume motion' : 'Pause motion';
        els.pause.title = state.paused ? 'Resume the scene animation' : 'Pause the scene animation';
      }
      if (state.paused) {
        stopLoop();
        state.wireMix = state.wireTarget;
        updateFpsBadge();
        renderFrame();
        if (announce) setStatus('Scene paused.');
      } else {
        startLoop();
        if (announce) setStatus('Scene resumed.');
      }
    }

    /* ---- controls ------------------------------------------------------ */

    if (els.pause) {
      els.pause.addEventListener('click', function () {
        setPaused(!state.paused, true);
      });
    }

    if (els.wire) {
      els.wire.addEventListener('click', function () {
        state.wireTarget = state.wireTarget > 0.5 ? 0 : 1;
        els.wire.setAttribute('aria-pressed', state.wireTarget > 0.5 ? 'true' : 'false');
        if (state.paused) {
          state.wireMix = state.wireTarget;
          renderFrame();
        }
        setStatus(state.wireTarget > 0.5 ? 'Wireframe on.' : 'Wireframe off.');
      });
    }

    if (els.quality) {
      els.quality.addEventListener('change', function () {
        state.quality = els.quality.value;
        applyQuality();
        setStatus('Quality: ' + QUALITY[state.quality].label + '.');
      });
    }

    function resetView(announce) {
      var meta = currentMeta();
      state.yaw = meta.yaw;
      state.pitch = meta.pitch;
      updateCameraReadout();
      if (state.paused) renderFrame();
      if (announce) setStatus(meta.label + ' view reset.');
    }

    if (els.reset) {
      els.reset.addEventListener('click', function () { resetView(true); });
    }

    /* ---- pointer orbit (on the stage, so it survives a canvas swap) ---- */

    var dragging = false;
    var dragId = null;
    var dragX = 0, dragY = 0, dragYaw = 0, dragPitch = 0;

    function orbitChanged() {
      state.pitch = clampPitch(state.pitch);
      updateCameraReadout();
      if (state.paused) renderFrame();
    }

    stage.addEventListener('pointerdown', function (event) {
      if (event.button !== undefined && event.button !== 0) return;
      if (event.target && event.target.closest && event.target.closest('a,button,select,input,label')) return;
      dragging = true;
      dragId = event.pointerId;
      dragX = event.clientX;
      dragY = event.clientY;
      dragYaw = state.yaw;
      dragPitch = state.pitch;
      try { stage.setPointerCapture(event.pointerId); } catch (e) {}
      canvas.classList.add('is-dragging');
      stage.classList.add('is-dragging');
    });

    stage.addEventListener('pointermove', function (event) {
      if (!dragging || event.pointerId !== dragId) return;
      state.yaw = dragYaw - (event.clientX - dragX) * 0.0075;
      state.pitch = clampPitch(dragPitch + (event.clientY - dragY) * 0.0055);
      orbitChanged();
    });

    function endDrag(event) {
      if (!dragging || (event && event.pointerId !== dragId)) return;
      dragging = false;
      try { stage.releasePointerCapture(dragId); } catch (e) {}
      dragId = null;
      canvas.classList.remove('is-dragging');
      stage.classList.remove('is-dragging');
    }
    stage.addEventListener('pointerup', endDrag);
    stage.addEventListener('pointercancel', endDrag);
    stage.addEventListener('lostpointercapture', function () { if (dragging) endDrag(null); });

    stage.addEventListener('keydown', function (event) {
      var step = event.shiftKey ? 0.18 : 0.08;
      var handled = true;
      if (event.key === 'ArrowLeft') state.yaw -= step;
      else if (event.key === 'ArrowRight') state.yaw += step;
      else if (event.key === 'ArrowUp') state.pitch = clampPitch(state.pitch + step);
      else if (event.key === 'ArrowDown') state.pitch = clampPitch(state.pitch - step);
      else if (event.key === 'Home' || event.key === '0') {
        var meta = currentMeta();
        state.yaw = meta.yaw;
        state.pitch = meta.pitch;
      }
      else handled = false;
      if (!handled) return;
      event.preventDefault();
      orbitChanged();
    });

    /* ---- backend selection & graceful fallback ------------------------- */

    function requestedOrder() {
      var wanted = '';
      try {
        wanted = (new URLSearchParams(window.location.search).get('renderer') || '').toLowerCase();
      } catch (e) { wanted = ''; }
      if (wanted === 'canvas2d') wanted = '2d';
      var base = ['webgpu', 'webgl2', '2d'];
      if (base.indexOf(wanted) === -1) return base;
      var order = [wanted];
      for (var i = 0; i < base.length; i++) if (base[i] !== wanted) order.push(base[i]);
      return order;
    }

    /* A canvas can only ever hand out one context type. If a GPU attempt has
       claimed (or half-claimed) the canvas, swap in a clean clone before the
       next backend tries. The stage, listeners and ResizeObserver are outside
       the canvas so nothing else needs rebinding. */
    function replaceCanvas() {
      var fresh = canvas.cloneNode(true);
      fresh.width = canvas.width;
      fresh.height = canvas.height;
      if (canvas.parentNode) canvas.parentNode.replaceChild(fresh, canvas);
      canvas = fresh;
    }

    async function createFor(kind) {
      if (sceneId === 'crystal') {
        if (kind === 'webgpu') {
          return createWebGPURenderer(canvas, state, geometry, function (err) { onRuntimeFatal(err); });
        }
        if (kind === 'webgl2') return createWebGL2Renderer(canvas, state, geometry);
        return createCanvas2DRenderer(canvas, state, geometry);
      }
      var def = extraDefs[sceneId];
      if (!def) return null;
      var api = {
        kit: sceneKit,
        onFatal: function (err) { onRuntimeFatal(err); }
      };
      try {
        if (kind === 'webgpu') return await def.createWebGPU(canvas, state, api);
        if (kind === 'webgl2') return def.createWebGL2(canvas, state, api);
        return def.createCanvas2D(canvas, state, api);
      } catch (err) {
        if (window.console && console.warn) {
          console.warn('Render Lab: ' + sceneId + ' ' + kind + ' renderer unavailable — ' + (err && err.message ? err.message : err));
        }
        return null;
      }
    }

    function installRenderer(next, kind) {
      if (renderer && renderer.dispose) {
        try { renderer.dispose(); } catch (e) {}
      }
      renderer = next;
      backendDetail = next.detail || '';
      updateBackendChrome(kind, backendDetail);
      applySize();
      state.frames = 0;
      switching = false;
      if (state.paused) {
        stopLoop();
        updateFpsBadge();
        renderFrame();
      } else {
        startLoop();
      }
    }

    async function bootBackends(order, startIndex) {
      var token = sceneToken;
      for (var i = startIndex; i < order.length; i++) {
        if (token !== sceneToken) return false;
        var kind = order[i];
        var next = null;
        try {
          next = await createFor(kind);
        } catch (err) {
          next = null;
        }
        if (token !== sceneToken) {
          if (next && next.dispose) { try { next.dispose(); } catch (e) {} }
          return false;
        }
        if (next) {
          installRenderer(next, kind);
          return true;
        }
        /* The failed attempt may have claimed the canvas for a context type. */
        replaceCanvas();
      }
      return false;
    }

    /* If a running WebGPU device is lost (or a frame throws), try WebGL2 and
       then the 2D painter on a fresh canvas rather than leaving a dead scene. */
    async function onRuntimeFatal(err) {
      if (disposed || switching || lostHandled) return;
      lostHandled = true;
      switching = true;
      var token = sceneToken;
      try {
        stopLoop();
        if (renderer && renderer.dispose) { try { renderer.dispose(); } catch (e) {} }
        renderer = null;
        replaceCanvas();
        var fallbacks = activeKind === 'webgpu' ? ['webgl2', '2d'] : ['2d'];
        var ok = await bootBackends(fallbacks, 0);
        if (token !== sceneToken) return;
        if (!ok) {
          updateBackendChrome('failed', '');
          shell.setAttribute('data-backend', 'failed');
        }
      } finally {
        if (token === sceneToken) switching = false;
      }
    }

    function handleRenderError(err) {
      /* One retry through the fallback chain; avoid a render-error loop. */
      if (!lostHandled) onRuntimeFatal(err);
    }

    /* ---- scene switching ------------------------------------------------ */

    function setScene(id) {
      if (!SCENE_META[id] || id === sceneId) return Promise.resolve(false);
      sceneId = id;
      var token = ++sceneToken;
      var meta = SCENE_META[id];
      stopLoop();
      if (renderer && renderer.dispose) { try { renderer.dispose(); } catch (e) {} }
      renderer = null;
      lostHandled = false;
      switching = false;
      replaceCanvas();
      state.yaw = meta.yaw;
      state.pitch = meta.pitch;
      state.wireTarget = 0;
      state.wireMix = 0;
      state.frames = 0;
      state.fps = 0;
      if (els.wire) els.wire.setAttribute('aria-pressed', 'false');
      updateSceneChrome(id);
      updateBackendChrome('boot', '');
      applySize();
      updateFpsBadge();
      setStatus(meta.label + ' scene — loading renderer…');
      switching = true;
      var bootPromise = bootBackends(requestedOrder(), 0);
      return bootPromise.then(function (ok) {
        if (token !== sceneToken) return false;
        switching = false;
        if (!ok) {
          updateBackendChrome('failed', '');
          shell.setAttribute('data-backend', 'failed');
          if (els.backend) els.backend.textContent = 'no canvas backend';
          setStatus('No 3D renderer available for the ' + meta.label + ' scene.');
        }
        return ok;
      }, function () {
        if (token !== sceneToken) return false;
        switching = false;
        updateBackendChrome('failed', '');
        shell.setAttribute('data-backend', 'failed');
        return false;
      });
    }

    for (var ti = 0; ti < tabButtons.length; ti++) {
      (function (tab) {
        tab.addEventListener('click', function () {
          setScene(tab.getAttribute('data-scene'));
        });
        tab.addEventListener('keydown', function (event) {
          var idx = tabButtons.indexOf(tab);
          var next = -1;
          if (event.key === 'ArrowRight' || event.key === 'ArrowDown') next = (idx + 1) % tabButtons.length;
          else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') next = (idx - 1 + tabButtons.length) % tabButtons.length;
          else if (event.key === 'Home') next = 0;
          else if (event.key === 'End') next = tabButtons.length - 1;
          if (next < 0) return;
          event.preventDefault();
          var nextTab = tabButtons[next];
          if (nextTab) {
            nextTab.focus();
            setScene(nextTab.getAttribute('data-scene'));
          }
        });
      })(tabButtons[ti]);
    }

    /* ---- boot ---------------------------------------------------------- */

    var ro = null;
    if (typeof ResizeObserver !== 'undefined') {
      ro = new ResizeObserver(function () { applySize(); });
      ro.observe(stage);
    }
    window.addEventListener('resize', function () { applySize(); });
    document.addEventListener('visibilitychange', function () {
      /* Returning to a background tab should not report one giant "slow"
         frame: restart the FPS window from the next rendered frame. */
      if (!document.hidden) {
        lastNow = 0;
        fpsSince = 0;
        fpsFrames = 0;
      }
    });

    updateSceneChrome(sceneId);
    updateBackendChrome('boot', '');
    if (els.pause) {
      els.pause.textContent = state.paused ? 'Resume motion' : 'Pause motion';
      els.pause.title = state.paused ? 'Resume the scene animation' : 'Pause the scene animation';
    }
    updateFpsBadge();
    applySize();

    if (typeof window.RattleRenderLab === 'undefined') {
      window.RattleRenderLab = {
        state: function () {
          return {
            ready: !!renderer,
            scene: sceneId,
            sceneLabel: currentMeta().label,
            backend: activeKind,
            backendLabel: backendLabel(activeKind),
            backendDetail: backendDetail,
            width: state.width,
            height: state.height,
            cssWidth: state.cssW,
            cssHeight: state.cssH,
            dpr: state.dpr,
            fps: Math.round(state.fps * 10) / 10,
            frames: state.frames,
            paused: state.paused,
            wireframe: state.wireTarget > 0.5,
            wireAvailable: !!currentMeta().wire,
            wireMix: Math.round(state.wireMix * 1000) / 1000,
            quality: state.quality,
            starDensity: state.starDensity,
            yaw: state.yaw,
            pitch: state.pitch,
            time: Math.round(state.time * 1000) / 1000,
            canvasWidth: canvas.width,
            canvasHeight: canvas.height
          };
        },
        probe: function () {
          return new Promise(function (resolve) {
            if (!renderer) { resolve({ error: 'renderer not ready', backend: activeKind }); return; }
            pendingProbe = resolve;
            if (state.paused || !running) renderFrame();
          });
        },
        backends: ['webgpu', 'webgl2', '2d'],
        scenes: SCENE_ORDER.slice(),
        setScene: function (id) { return setScene(id); }
      };
    }

    var order = requestedOrder();
    var bootToken = sceneToken;
    bootBackends(order, 0).then(function (ok) {
      if (bootToken !== sceneToken) return;
      if (!ok) {
        updateBackendChrome('failed', '');
        shell.setAttribute('data-backend', 'failed');
        if (els.backend) els.backend.textContent = 'no canvas backend';
        setStatus('No 3D renderer available on this browser.');
      }
    }, function () {
      if (bootToken !== sceneToken) return;
      updateBackendChrome('failed', '');
      shell.setAttribute('data-backend', 'failed');
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
