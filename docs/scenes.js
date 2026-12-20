/* ==========================================================================
   RattleGPU — Render Lab gallery scenes
   --------------------------------------------------------------------------
   Three extra live scenes that plug into the Render Lab controller in scene.js:

     wave    — an animated, glowing wave-grid terrain (heightfield surface +
               additive lattice wireframe)
     galaxy  — a spiral particle vortex: thousands of additive instanced
               sprites turning around a warm core
     plasma  — a full-screen fractal plasma: an animated Julia set with orbit
               traps and flowing colour bands

   Each scene ships three renderers:
     1. WebGPU  — WGSL pipelines
     2. WebGL2  — GLSL ES 3.00, same maths / palette
     3. Canvas 2D — a painter fallback (projected grid, additive sprites, a
                    low-resolution Julia field)

   This file only defines window.RattleSceneDefs. docs/scene.js owns the scene
   selector, the crystal (default scene), controls, resize/FPS badges and the
   WebGPU -> WebGL2 -> Canvas 2D fallback controller. Everything here is local:
   no libraries, no external assets, no network requests.

   URL hook added by the controller: ?scene=wave | galaxy | plasma | crystal
   ========================================================================== */

(function () {
  'use strict';

  if (typeof window === 'undefined') return;

  var TAU = Math.PI * 2;
  var FOV_WAVE = 40 * Math.PI / 180;
  var FOV_GALAXY = 38 * Math.PI / 180;
  var WAVE_HALF = 6.4;

  /* Per-quality sizes. Order: low, medium, auto, high. */
  var WAVE_GRID = [48, 72, 96, 112];
  var WAVE_GRID_2D = [14, 18, 22, 28];
  var GALAXY_COUNT = [4000, 6500, 9000, 14000];
  var GALAXY_COUNT_2D = [700, 1000, 1400, 1900];
  var PLASMA_ITER = [44, 64, 80, 112];
  var PLASMA_ITER_2D = [10, 14, 18, 24];

  function qualityRank(q) {
    if (q === 'high') return 3;
    if (q === 'medium') return 1;
    if (q === 'low') return 0;
    return 2; /* auto */
  }

  function fract(x) {
    return x - Math.floor(x);
  }

  function smoothstep(lo, hi, x) {
    var t = (x - lo) / (hi - lo);
    if (t < 0) t = 0;
    if (t > 1) t = 1;
    return t * t * (3 - 2 * t);
  }

  /* Project a world point with a column-major 4x4 view-projection matrix. */
  function projectPoint(vp, x, y, z) {
    return {
      x: vp[0] * x + vp[4] * y + vp[8] * z + vp[12],
      y: vp[1] * x + vp[5] * y + vp[9] * z + vp[13],
      z: vp[2] * x + vp[6] * y + vp[10] * z + vp[14],
      w: vp[3] * x + vp[7] * y + vp[11] * z + vp[15]
    };
  }

  function orbitView(kit, state, aspect, zeroToOne, fov, distance, targetY) {
    var yaw = state.yaw;
    var pitch = state.pitch;
    var cp = Math.cos(pitch);
    var ty = targetY || 0;
    var eye = [
      Math.sin(yaw) * cp * distance,
      ty + Math.sin(pitch) * distance,
      Math.cos(yaw) * cp * distance
    ];
    var view = kit.mat4LookAt(eye, [0, ty, 0], [0, 1, 0]);
    var proj = kit.mat4Perspective(fov, aspect, 0.1, 90, zeroToOne);
    return { eye: eye, viewProj: kit.mat4Mul(proj, view) };
  }

  function webgl2Context(canvas) {
    return canvas.getContext('webgl2', {
      alpha: false,
      antialias: true,
      depth: true,
      stencil: false,
      premultipliedAlpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false
    });
  }

  function webgl2Detail(gl) {
    try {
      var dbg = gl.getExtension('WEBGL_debug_renderer_info');
      if (dbg) return String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || 'WebGL2');
      return String(gl.getParameter(gl.RENDERER) || 'WebGL2');
    } catch (e) {
      return 'WebGL2';
    }
  }

  function makeGLProgram(gl, vsSource, fsSource, uniformNames) {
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
    for (var i = 0; i < uniformNames.length; i++) {
      u[uniformNames[i]] = gl.getUniformLocation(prog, uniformNames[i]);
    }
    return { program: prog, u: u };
  }

  function makeEmptyVao(gl) {
    var vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindVertexArray(null);
    return vao;
  }

  /* ========================================================================
     Shared shader fragments
     ======================================================================== */

  /* Fullscreen triangle. GLSL uses gl_VertexID; WGSL uses @builtin(vertex_index). */
  var FS_TRI_GLSL_VS = [
    '#version 300 es',
    'precision highp float;',
    'void main() {',
    '  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));',
    '  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);',
    '}'
  ].join('\n');

  function fsTriWgsl(label) {
    return [
      '@vertex fn vs' + label + '(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {',
      '  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));',
      '  return vec4<f32>(p[vi], 0.0, 1.0);',
      '}'
    ].join('\n');
  }

  /* Shared hash + star specks, GLSL. */
  function glslStarField(hashName) {
    return [
      'float ' + hashName + '(vec2 p) {',
      '  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);',
      '}'
    ].join('\n');
  }

  /* ========================================================================
     1. WAVE GRID — shared geometry + height function
     ======================================================================== */

  function waveHeightJS(x, z, t) {
    var d = Math.sqrt(x * x + z * z);
    var h = 0.55 * Math.sin(x * 0.62 + t * 0.85) * Math.cos(z * 0.52 - t * 0.65 + 0.6);
    h += 0.42 * Math.sin(d * 1.12 - t * 1.35) * Math.exp(-d * 0.14);
    h += 0.18 * Math.sin(d * 2.2 - t * 2.0) * Math.exp(-d * 0.42);
    h += 0.12 * Math.sin((x * 1.3 - z) * 1.2 + t * 0.8);
    return h;
  }

  function waveView(kit, state, aspect, zeroToOne) {
    return orbitView(kit, state, aspect, zeroToOne, FOV_WAVE, 10.2, -0.2);
  }

  function waveGridData(n) {
    var side = n + 1;
    var verts = new Float32Array(side * side * 2);
    var k = 0;
    var i, j;
    for (j = 0; j < side; j++) {
      for (i = 0; i < side; i++) {
        verts[k++] = (i / n * 2 - 1) * WAVE_HALF;
        verts[k++] = (j / n * 2 - 1) * WAVE_HALF;
      }
    }
    var tri = new Uint16Array(n * n * 6);
    var p = 0;
    for (j = 0; j < n; j++) {
      for (i = 0; i < n; i++) {
        var a = j * side + i;
        var b = a + 1;
        var c = a + side;
        var d = c + 1;
        tri[p++] = a; tri[p++] = c; tri[p++] = b;
        tri[p++] = b; tri[p++] = c; tri[p++] = d;
      }
    }
    var edges = n * side * 2;
    var wire = new Uint16Array(edges * 2);
    p = 0;
    for (j = 0; j <= n; j++) {
      for (i = 0; i < n; i++) {
        var h0 = j * side + i;
        wire[p++] = h0; wire[p++] = h0 + 1;
      }
    }
    for (j = 0; j < n; j++) {
      for (i = 0; i <= n; i++) {
        var v0 = j * side + i;
        wire[p++] = v0; wire[p++] = v0 + side;
      }
    }
    return { verts: verts, tri: tri, wire: wire, triCount: tri.length, wireCount: wire.length };
  }

  /* ========================================================================
     2. WAVE GRID — WGSL
     ======================================================================== */

  var WAVE_WGSL = [
    'struct WaveU {',
    '  viewProj: mat4x4<f32>,',
    '  camera: vec4<f32>,',
    '  params: vec4<f32>,',
    '  viewport: vec4<f32>,',
    '};',
    '@group(0) @binding(0) var<uniform> U: WaveU;',
    '',
    'fn waveHeight(p: vec2<f32>, t: f32) -> f32 {',
    '  let d = length(p);',
    '  var h = 0.55 * sin(p.x * 0.62 + t * 0.85) * cos(p.y * 0.52 - t * 0.65 + 0.6);',
    '  h = h + 0.42 * sin(d * 1.12 - t * 1.35) * exp(-d * 0.14);',
    '  h = h + 0.18 * sin(d * 2.2 - t * 2.0) * exp(-d * 0.42);',
    '  h = h + 0.12 * sin((p.x * 1.3 - p.y) * 1.2 + t * 0.8);',
    '  return h;',
    '}',
    '',
    'fn hash21(p: vec2<f32>) -> f32 {',
    '  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);',
    '}',
    '',
    '/* ---------- sky: night gradient, horizon glow, sparse stars ---------- */',
    fsTriWgsl('Sky'),
    '@fragment fn fsSky(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {',
    '  let res = U.viewport.xy;',
    '  var p = (pos.xy / res) * 2.0 - vec2<f32>(1.0);',
    '  p.y = -p.y;',
    '  let aspect = res.x / res.y;',
    '  let t = U.camera.w;',
    '  let q = vec2<f32>(p.x * aspect, p.y);',
    '  var col = mix(vec3<f32>(0.008, 0.014, 0.034), vec3<f32>(0.030, 0.026, 0.085), smoothstep(-0.9, 0.8, p.y));',
    '  let dy = p.y + 0.12;',
    '  col = col + vec3<f32>(0.34, 0.22, 0.68) * 0.32 * exp(-dy * dy * 5.76);',
    '  let dy2 = p.y + 0.34;',
    '  col = col + vec3<f32>(0.10, 0.50, 0.52) * 0.18 * exp(-dy2 * dy2 * 9.0);',
    '  col = col + vec3<f32>(0.28, 0.65, 1.0) * 0.05 * exp(-dot(q, q) * 1.4);',
    '  let gp = q * vec2<f32>(150.0, 110.0);',
    '  let cell = floor(gp);',
    '  let h = hash21(cell);',
    '  let h2 = hash21(cell + vec2<f32>(37.0, 11.0));',
    '  let star = (1.0 - smoothstep(0.0, 0.14, length(fract(gp) - vec2<f32>(0.5)))) * step(0.979, h) * (0.55 + 0.45 * sin(t * 1.2 + h2 * 40.0));',
    '  col = col + vec3<f32>(0.72, 0.86, 1.0) * star * 0.9;',
    '  let vig = length(vec2<f32>(p.x * 0.82, p.y * 0.95));',
    '  col = col * (1.0 - 0.38 * smoothstep(0.45, 1.35, vig));',
    '  return vec4<f32>(col, 1.0);',
    '}',
    '',
    '/* ---------- wave surface + additive lattice ---------- */',
    'struct WaveIn {',
    '  @location(0) xz: vec2<f32>,',
    '};',
    'struct WaveOut {',
    '  @builtin(position) pos: vec4<f32>,',
    '  @location(0) world: vec3<f32>,',
    '};',
    '@vertex fn vsSurface(v: WaveIn) -> WaveOut {',
    '  let t = U.camera.w;',
    '  let h = waveHeight(v.xz, t);',
    '  let world = vec3<f32>(v.xz.x, h, v.xz.y);',
    '  var o: WaveOut;',
    '  o.pos = U.viewProj * vec4<f32>(world, 1.0);',
    '  o.world = world;',
    '  return o;',
    '}',
    '@fragment fn fsSurface(i: WaveOut) -> @location(0) vec4<f32> {',
    '  let t = U.camera.w;',
    '  let wire = clamp(U.params.x, 0.0, 1.0);',
    '  var N = normalize(cross(dpdx(i.world), dpdy(i.world)));',
    '  if (N.y < 0.0) { N = -N; }',
    '  let V = normalize(U.camera.xyz - i.world);',
    '  let L = normalize(vec3<f32>(0.35, 0.82, 0.48));',
    '  let diff = max(dot(N, L), 0.0);',
    '  let fres = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.0);',
    '  let hn = smoothstep(-0.75, 0.95, i.world.y);',
    '  let deep = vec3<f32>(0.012, 0.036, 0.075);',
    '  let mid = vec3<f32>(0.045, 0.20, 0.30);',
    '  let crest = vec3<f32>(0.43, 0.95, 0.71);',
    '  let cyan = vec3<f32>(0.32, 0.78, 1.0);',
    '  let violet = vec3<f32>(0.72, 0.62, 1.0);',
    '  var col = mix(deep, mid, hn);',
    '  col = col + crest * 0.30 * pow(hn, 1.8);',
    '  col = col + mix(cyan, violet, 0.5 + 0.5 * sin(i.world.x * 0.5 + i.world.z * 0.4 + t * 0.4)) * fres * 0.55;',
    '  col = col * (0.42 + 0.80 * diff);',
    '  let band = 0.5 + 0.5 * sin(i.world.y * 7.0 - t * 2.2 + i.world.x * 0.6);',
    '  col = col + mix(cyan, crest, hn) * 0.10 * pow(band, 4.0);',
    '  let gx = i.world.xz * 1.15;',
    '  let gw = max(fwidth(gx), vec2<f32>(0.00001));',
    '  let gd = abs(fract(gx - vec2<f32>(0.5)) - vec2<f32>(0.5)) / gw;',
    '  let line = 1.0 - clamp(min(gd.x, gd.y), 0.0, 1.0);',
    '  col = col + mix(cyan, crest, hn) * line * mix(0.24, 0.62, wire) * (0.75 + 0.25 * sin(t * 0.9 + i.world.x * 0.7));',
    '  let d = length(i.world.xz);',
    '  let edgeFade = 1.0 - smoothstep(4.0, 7.2, d);',
    '  col = col * mix(1.0, 0.45, wire) * edgeFade;',
    '  col = col / (1.0 + col * 0.28);',
    '  return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);',
    '}',
    '@vertex fn vsWire(v: WaveIn) -> WaveOut {',
    '  let t = U.camera.w;',
    '  let h = waveHeight(v.xz, t);',
    '  let world = vec3<f32>(v.xz.x, h + 0.045, v.xz.y);',
    '  var o: WaveOut;',
    '  o.pos = U.viewProj * vec4<f32>(world, 1.0);',
    '  o.world = world;',
    '  return o;',
    '}',
    '@fragment fn fsWire(i: WaveOut) -> @location(0) vec4<f32> {',
    '  let t = U.camera.w;',
    '  let wire = clamp(U.params.x, 0.0, 1.0);',
    '  let hn = smoothstep(-0.75, 0.95, i.world.y);',
    '  let cyan = vec3<f32>(0.32, 0.78, 1.0);',
    '  let crest = vec3<f32>(0.43, 0.95, 0.71);',
    '  let violet = vec3<f32>(0.72, 0.62, 1.0);',
    '  var col = mix(cyan, crest, hn);',
    '  col = mix(col, violet, 0.35 * (0.5 + 0.5 * sin(i.world.x * 0.35 + i.world.z * 0.3 + t * 0.25)));',
    '  let d = length(i.world.xz);',
    '  let fade = (1.0 - smoothstep(4.6, 7.2, d)) * (0.65 + 0.35 * sin(t * 0.9 + d * 1.1));',
    '  col = col * mix(0.42, 1.15, wire) * fade;',
    '  return vec4<f32>(col, 1.0);',
    '}'
  ].join('\n');

  var WAVE_SKY_GLSL_FS = [
    '#version 300 es',
    'precision highp float;',
    'uniform vec2 uRes;',
    'uniform float uTime;',
    'out vec4 outColor;',
    glslStarField('hash21'),
    'void main() {',
    '  vec2 p = (gl_FragCoord.xy / uRes) * 2.0 - 1.0;',
    '  float aspect = uRes.x / uRes.y;',
    '  vec2 q = vec2(p.x * aspect, p.y);',
    '  float t = uTime;',
    '  vec3 col = mix(vec3(0.008, 0.014, 0.034), vec3(0.030, 0.026, 0.085), smoothstep(-0.9, 0.8, p.y));',
    '  float dy = p.y + 0.12;',
    '  col += vec3(0.34, 0.22, 0.68) * 0.32 * exp(-dy * dy * 5.76);',
    '  float dy2 = p.y + 0.34;',
    '  col += vec3(0.10, 0.50, 0.52) * 0.18 * exp(-dy2 * dy2 * 9.0);',
    '  col += vec3(0.28, 0.65, 1.0) * 0.05 * exp(-dot(q, q) * 1.4);',
    '  vec2 gp = q * vec2(150.0, 110.0);',
    '  vec2 cell = floor(gp);',
    '  float h = hash21(cell);',
    '  float h2 = hash21(cell + vec2(37.0, 11.0));',
    '  float star = (1.0 - smoothstep(0.0, 0.14, length(fract(gp) - 0.5))) * step(0.979, h) * (0.55 + 0.45 * sin(t * 1.2 + h2 * 40.0));',
    '  col += vec3(0.72, 0.86, 1.0) * star * 0.9;',
    '  float vig = length(vec2(p.x * 0.82, p.y * 0.95));',
    '  col *= 1.0 - 0.38 * smoothstep(0.45, 1.35, vig);',
    '  outColor = vec4(col, 1.0);',
    '}'
  ].join('\n');

  var WAVE_GLSL_VS = [
    '#version 300 es',
    'precision highp float;',
    'layout(location=0) in vec2 aXZ;',
    'uniform mat4 uViewProj;',
    'uniform float uTime;',
    'uniform float uLift;',
    'out vec3 vWorld;',
    'float waveHeight(vec2 p, float t) {',
    '  float d = length(p);',
    '  float h = 0.55 * sin(p.x * 0.62 + t * 0.85) * cos(p.y * 0.52 - t * 0.65 + 0.6);',
    '  h += 0.42 * sin(d * 1.12 - t * 1.35) * exp(-d * 0.14);',
    '  h += 0.18 * sin(d * 2.2 - t * 2.0) * exp(-d * 0.42);',
    '  h += 0.12 * sin((p.x * 1.3 - p.y) * 1.2 + t * 0.8);',
    '  return h;',
    '}',
    'void main() {',
    '  float h = waveHeight(aXZ, uTime);',
    '  vec3 w = vec3(aXZ.x, h + uLift, aXZ.y);',
    '  vWorld = w;',
    '  gl_Position = uViewProj * vec4(w, 1.0);',
    '}'
  ].join('\n');

  var WAVE_SURFACE_GLSL_FS = [
    '#version 300 es',
    'precision highp float;',
    'in vec3 vWorld;',
    'uniform float uTime;',
    'uniform float uWire;',
    'uniform vec3 uEye;',
    'out vec4 outColor;',
    'void main() {',
    '  float t = uTime;',
    '  float wire = clamp(uWire, 0.0, 1.0);',
    '  vec3 N = normalize(cross(dFdx(vWorld), dFdy(vWorld)));',
    '  if (N.y < 0.0) N = -N;',
    '  vec3 V = normalize(uEye - vWorld);',
    '  vec3 L = normalize(vec3(0.35, 0.82, 0.48));',
    '  float diff = max(dot(N, L), 0.0);',
    '  float fres = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.0);',
    '  float hn = smoothstep(-0.75, 0.95, vWorld.y);',
    '  vec3 deep = vec3(0.012, 0.036, 0.075);',
    '  vec3 mid = vec3(0.045, 0.20, 0.30);',
    '  vec3 crest = vec3(0.43, 0.95, 0.71);',
    '  vec3 cyan = vec3(0.32, 0.78, 1.0);',
    '  vec3 violet = vec3(0.72, 0.62, 1.0);',
    '  vec3 col = mix(deep, mid, hn);',
    '  col += crest * 0.30 * pow(hn, 1.8);',
    '  col += mix(cyan, violet, 0.5 + 0.5 * sin(vWorld.x * 0.5 + vWorld.z * 0.4 + t * 0.4)) * fres * 0.55;',
    '  col *= 0.42 + 0.80 * diff;',
    '  float band = 0.5 + 0.5 * sin(vWorld.y * 7.0 - t * 2.2 + vWorld.x * 0.6);',
    '  col += mix(cyan, crest, hn) * 0.10 * pow(band, 4.0);',
    '  vec2 gx = vWorld.xz * 1.15;',
    '  vec2 gw = max(fwidth(gx), vec2(0.00001));',
    '  vec2 gd = abs(fract(gx - 0.5) - 0.5) / gw;',
    '  float line = 1.0 - clamp(min(gd.x, gd.y), 0.0, 1.0);',
    '  col += mix(cyan, crest, hn) * line * mix(0.24, 0.62, wire) * (0.75 + 0.25 * sin(t * 0.9 + vWorld.x * 0.7));',
    '  float d = length(vWorld.xz);',
    '  float edgeFade = 1.0 - smoothstep(4.0, 7.2, d);',
    '  col *= mix(1.0, 0.45, wire) * edgeFade;',
    '  col = col / (1.0 + col * 0.28);',
    '  outColor = vec4(clamp(col, 0.0, 1.0), 1.0);',
    '}'
  ].join('\n');

  var WAVE_WIRE_GLSL_FS = [
    '#version 300 es',
    'precision highp float;',
    'in vec3 vWorld;',
    'uniform float uTime;',
    'uniform float uWire;',
    'out vec4 outColor;',
    'void main() {',
    '  float t = uTime;',
    '  float wire = clamp(uWire, 0.0, 1.0);',
    '  float hn = smoothstep(-0.75, 0.95, vWorld.y);',
    '  vec3 cyan = vec3(0.32, 0.78, 1.0);',
    '  vec3 crest = vec3(0.43, 0.95, 0.71);',
    '  vec3 violet = vec3(0.72, 0.62, 1.0);',
    '  vec3 col = mix(cyan, crest, hn);',
    '  col = mix(col, violet, 0.35 * (0.5 + 0.5 * sin(vWorld.x * 0.35 + vWorld.z * 0.3 + t * 0.25)));',
    '  float d = length(vWorld.xz);',
    '  float fade = (1.0 - smoothstep(4.6, 7.2, d)) * (0.65 + 0.35 * sin(t * 0.9 + d * 1.1));',
    '  col *= mix(0.42, 1.15, wire) * fade;',
    '  outColor = vec4(col, 1.0);',
    '}'
  ].join('\n');

  /* ---- wave / WebGL2 ---- */

  function createWaveWebGL2(canvas, state, api) {
    var kit = api.kit;
    var gl = webgl2Context(canvas);
    if (!gl) return null;

    var skyProg = makeGLProgram(gl, FS_TRI_GLSL_VS, WAVE_SKY_GLSL_FS, ['uRes', 'uTime']);
    var surfProg = makeGLProgram(gl, WAVE_GLSL_VS, WAVE_SURFACE_GLSL_FS, ['uViewProj', 'uTime', 'uLift', 'uWire', 'uEye']);
    var wireProg = makeGLProgram(gl, WAVE_GLSL_VS, WAVE_WIRE_GLSL_FS, ['uViewProj', 'uTime', 'uLift', 'uWire']);
    var emptyVao = makeEmptyVao(gl);

    var gridN = 0;
    var gridVao = null;
    var wireVao = null;
    var gridVbo = null;
    var triIbo = null;
    var wireIbo = null;
    var triCount = 0;
    var wireCount = 0;
    var disposed = false;

    function destroyGrid() {
      if (gridVao) gl.deleteVertexArray(gridVao);
      if (wireVao) gl.deleteVertexArray(wireVao);
      if (gridVbo) gl.deleteBuffer(gridVbo);
      if (triIbo) gl.deleteBuffer(triIbo);
      if (wireIbo) gl.deleteBuffer(wireIbo);
      gridVao = wireVao = gridVbo = triIbo = wireIbo = null;
      gridN = 0;
    }

    function buildGrid(n) {
      destroyGrid();
      var data = waveGridData(n);
      gridVbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, gridVbo);
      gl.bufferData(gl.ARRAY_BUFFER, data.verts, gl.STATIC_DRAW);
      triIbo = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, triIbo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, data.tri, gl.STATIC_DRAW);
      wireIbo = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireIbo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, data.wire, gl.STATIC_DRAW);

      gridVao = gl.createVertexArray();
      gl.bindVertexArray(gridVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, gridVbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, triIbo);

      wireVao = gl.createVertexArray();
      gl.bindVertexArray(wireVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, gridVbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireIbo);
      gl.bindVertexArray(null);

      gridN = n;
      triCount = data.triCount;
      wireCount = data.wireCount;
    }

    function resize(w, h) {
      gl.viewport(0, 0, w, h);
    }

    function render() {
      if (disposed) return;
      var w = canvas.width;
      var h = canvas.height;
      if (!w || !h) return;
      var rank = qualityRank(state.quality);
      var wantN = WAVE_GRID[rank];
      if (gridN !== wantN) buildGrid(wantN);
      var t = state.time;
      var v = waveView(kit, state, w / h, false);
      gl.viewport(0, 0, w, h);
      gl.disable(gl.BLEND);
      gl.disable(gl.CULL_FACE);
      gl.depthMask(true);
      gl.clearColor(0.008, 0.014, 0.034, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      gl.disable(gl.DEPTH_TEST);
      gl.useProgram(skyProg.program);
      gl.uniform2f(skyProg.u.uRes, w, h);
      gl.uniform1f(skyProg.u.uTime, t);
      gl.bindVertexArray(emptyVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LESS);
      gl.depthMask(true);
      gl.useProgram(surfProg.program);
      gl.uniformMatrix4fv(surfProg.u.uViewProj, false, v.viewProj);
      gl.uniform1f(surfProg.u.uTime, t);
      gl.uniform1f(surfProg.u.uLift, 0.0);
      gl.uniform1f(surfProg.u.uWire, state.wireMix);
      gl.uniform3f(surfProg.u.uEye, v.eye[0], v.eye[1], v.eye[2]);
      gl.bindVertexArray(gridVao);
      gl.drawElements(gl.TRIANGLES, triCount, gl.UNSIGNED_SHORT, 0);

      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.depthMask(false);
      gl.depthFunc(gl.LEQUAL);
      gl.useProgram(wireProg.program);
      gl.uniformMatrix4fv(wireProg.u.uViewProj, false, v.viewProj);
      gl.uniform1f(wireProg.u.uTime, t);
      gl.uniform1f(wireProg.u.uLift, 0.045);
      gl.uniform1f(wireProg.u.uWire, state.wireMix);
      gl.bindVertexArray(wireVao);
      gl.drawElements(gl.LINES, wireCount, gl.UNSIGNED_SHORT, 0);

      gl.bindVertexArray(null);
      gl.disable(gl.BLEND);
      gl.depthMask(true);
      gl.depthFunc(gl.LESS);
    }

    function dispose() {
      if (disposed) return;
      disposed = true;
      try {
        destroyGrid();
        gl.deleteVertexArray(emptyVao);
        gl.deleteProgram(skyProg.program);
        gl.deleteProgram(surfProg.program);
        gl.deleteProgram(wireProg.program);
      } catch (e) { /* context may already be gone */ }
    }

    return { kind: 'webgl2', detail: webgl2Detail(gl), resize: resize, render: render, dispose: dispose };
  }

  /* ---- wave / WebGPU ---- */

  async function createWaveWebGPU(canvas, state, api) {
    if (!navigator.gpu) return null;
    var kit = api.kit;
    var adapter = null;
    try { adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); } catch (e) { adapter = null; }
    if (!adapter) { try { adapter = await navigator.gpu.requestAdapter(); } catch (e) { adapter = null; } }
    if (!adapter) return null;
    var device = null;
    try { device = await adapter.requestDevice(); } catch (e) { return null; }
    var format = navigator.gpu.getPreferredCanvasFormat();
    var detail = '';
    try {
      var info = adapter.info || {};
      detail = [info.vendor, info.architecture, info.device, info.description].filter(function (s) { return s; }).join(' · ');
    } catch (e) { detail = ''; }

    try {
      var module = device.createShaderModule({ code: WAVE_WGSL });
      if (module.getCompilationInfo) {
        var comp = await module.getCompilationInfo();
        var messages = comp.messages || [];
        for (var mi = 0; mi < messages.length; mi++) {
          if (messages[mi].type === 'error') throw new Error('WGSL ' + (messages[mi].lineNum || '?') + ': ' + messages[mi].message);
        }
      }
      device.pushErrorScope('validation');
      var layout = device.createBindGroupLayout({
        entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }]
      });
      var pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
      var vertexBuffers = [{ arrayStride: 8, stepMode: 'vertex', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] }];
      var skyPipeline = device.createRenderPipeline({
        layout: pipelineLayout,
        vertex: { module: module, entryPoint: 'vsSky' },
        fragment: { module: module, entryPoint: 'fsSky', targets: [{ format: format }] },
        primitive: { topology: 'triangle-list' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'always' }
      });
      var surfacePipeline = device.createRenderPipeline({
        layout: pipelineLayout,
        vertex: { module: module, entryPoint: 'vsSurface', buffers: vertexBuffers },
        fragment: { module: module, entryPoint: 'fsSurface', targets: [{ format: format }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' }
      });
      var additiveBlend = {
        color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }
      };
      var wirePipeline = device.createRenderPipeline({
        layout: pipelineLayout,
        vertex: { module: module, entryPoint: 'vsWire', buffers: vertexBuffers },
        fragment: { module: module, entryPoint: 'fsWire', targets: [{ format: format, blend: additiveBlend }] },
        primitive: { topology: 'line-list' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' }
      });
      var uniformBuffer = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      var bindGroup = device.createBindGroup({ layout: layout, entries: [{ binding: 0, resource: { buffer: uniformBuffer, size: 128 } }] });
      var scopeError = await device.popErrorScope();
      if (scopeError) throw new Error('WebGPU validation: ' + scopeError.message);

      var context = canvas.getContext('webgpu');
      if (!context) { device.destroy(); return null; }
      context.configure({ device: device, format: format, alphaMode: 'opaque' });

      var gridN = 0;
      var gridBuffer = null;
      var triBuffer = null;
      var wireBuffer = null;
      var triCount = 0;
      var wireCount = 0;
      var depthTexture = null;
      var depthView = null;
      var currentW = 0;
      var currentH = 0;
      var disposed = false;
      var uniformScratch = new Float32Array(32);

      function destroyGrid() {
        if (gridBuffer) gridBuffer.destroy();
        if (triBuffer) triBuffer.destroy();
        if (wireBuffer) wireBuffer.destroy();
        gridBuffer = triBuffer = wireBuffer = null;
        gridN = 0;
      }

      function gpuBuffer(data, usage) {
        var buf = device.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(buf, 0, data);
        return buf;
      }

      function buildGrid(n) {
        destroyGrid();
        var data = waveGridData(n);
        gridBuffer = gpuBuffer(data.verts, GPUBufferUsage.VERTEX);
        triBuffer = gpuBuffer(data.tri, GPUBufferUsage.INDEX);
        wireBuffer = gpuBuffer(data.wire, GPUBufferUsage.INDEX);
        gridN = n;
        triCount = data.triCount;
        wireCount = data.wireCount;
      }

      function resize(w, h) {
        if (disposed) return;
        if (w === currentW && h === currentH && depthTexture) return;
        currentW = w;
        currentH = h;
        if (depthTexture) depthTexture.destroy();
        depthTexture = device.createTexture({ size: [w, h], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
        depthView = depthTexture.createView();
        try { context.configure({ device: device, format: format, alphaMode: 'opaque' }); } catch (e) { /* next frame falls back */ }
      }

      function render() {
        if (disposed) return;
        var w = canvas.width;
        var h = canvas.height;
        if (!w || !h || !depthTexture) return;
        var rank = qualityRank(state.quality);
        var wantN = WAVE_GRID[rank];
        if (gridN !== wantN) buildGrid(wantN);
        var t = state.time;
        var v = waveView(kit, state, w / h, true);
        var o = uniformScratch;
        o.set(v.viewProj, 0);
        o[16] = v.eye[0]; o[17] = v.eye[1]; o[18] = v.eye[2]; o[19] = t;
        o[20] = state.wireMix; o[21] = w / h; o[22] = t; o[23] = 0;
        o[24] = w; o[25] = h; o[26] = state.dpr || 1; o[27] = rank;
        device.queue.writeBuffer(uniformBuffer, 0, o);

        var encoder = device.createCommandEncoder();
        var pass = encoder.beginRenderPass({
          colorAttachments: [{
            view: context.getCurrentTexture().createView(),
            clearValue: { r: 0.008, g: 0.014, b: 0.034, a: 1.0 },
            loadOp: 'clear',
            storeOp: 'store'
          }],
          depthStencilAttachment: {
            view: depthView,
            depthClearValue: 1.0,
            depthLoadOp: 'clear',
            depthStoreOp: 'discard'
          }
        });
        pass.setBindGroup(0, bindGroup);
        pass.setPipeline(skyPipeline);
        pass.draw(3);
        pass.setPipeline(surfacePipeline);
        pass.setVertexBuffer(0, gridBuffer);
        pass.setIndexBuffer(triBuffer, 'uint16');
        pass.drawIndexed(triCount);
        pass.setPipeline(wirePipeline);
        pass.setVertexBuffer(0, gridBuffer);
        pass.setIndexBuffer(wireBuffer, 'uint16');
        pass.drawIndexed(wireCount);
        pass.end();
        device.queue.submit([encoder.finish()]);
      }

      function dispose() {
        if (disposed) return;
        disposed = true;
        try {
          destroyGrid();
          if (depthTexture) depthTexture.destroy();
          uniformBuffer.destroy();
          device.destroy();
        } catch (e) { /* best effort */ }
      }

      var lostReported = false;
      if (device.lost && device.lost.then) {
        device.lost.then(function (info) {
          if (disposed || lostReported) return;
          lostReported = true;
          if (api.onFatal) api.onFatal(new Error('WebGPU device lost: ' + ((info && info.message) || 'unknown')));
        });
      }

      resize(canvas.width, canvas.height);
      return { kind: 'webgpu', detail: detail || 'WebGPU', resize: resize, render: render, dispose: dispose };
    } catch (err) {
      try { device.destroy(); } catch (e) { /* ignore */ }
      throw err;
    }
  }

  /* ---- wave / Canvas 2D ---- */

  function createWaveCanvas2D(canvas, state, api) {
    var kit = api.kit;
    var ctx = null;
    try { ctx = canvas.getContext('2d', { alpha: false }); } catch (e) { ctx = null; }
    if (!ctx) return null;

    var rank = 2;
    var gridCache = null;
    var palette = [];
    var stars = [];
    var starRng = apiMulberry32(0x73746172);
    for (var sk = 0; sk < 96; sk++) {
      stars.push([starRng(), starRng() * 0.62, 0.5 + starRng() * 1.2, 0.25 + starRng() * 0.55]);
    }
    for (var pk = 0; pk < 64; pk++) {
      var pt = pk / 63;
      var pr = Math.round(255 * (0.012 + 0.045 * pt + 0.25 * pt * pt * pt));
      var pg = Math.round(255 * (0.036 + 0.20 * pt + 0.40 * pt * pt * pt));
      var pb = Math.round(255 * (0.075 + 0.30 * pt + 0.30 * pt * pt));
      palette.push('rgb(' + pr + ',' + pg + ',' + pb + ')');
    }

    function ensureGrid(r) {
      var n = WAVE_GRID_2D[r];
      if (gridCache && gridCache.n === n) return;
      var side = n + 1;
      var count = side * side;
      var cells = [];
      for (var j = 0; j < n; j++) {
        for (var i = 0; i < n; i++) {
          var a = j * side + i;
          cells.push([a, a + 1, a + side + 1, a + side]);
        }
      }
      gridCache = {
        n: n,
        side: side,
        cells: cells,
        depth: new Float32Array(cells.length),
        order: cells.map(function (_, k) { return k; }),
        sx: new Float32Array(count),
        sy: new Float32Array(count),
        sw: new Float32Array(count),
        hs: new Float32Array(count),
        ok: new Uint8Array(count)
      };
    }

    function paintSky(w, h) {
      var g = ctx.createLinearGradient(0, 0, 0, h);
      g.addColorStop(0, '#050912');
      g.addColorStop(0.52, '#0a0d24');
      g.addColorStop(0.72, '#1b1646');
      g.addColorStop(1, '#07101d');
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
      var glow = ctx.createRadialGradient(w * 0.5, h * 0.66, 0, w * 0.5, h * 0.66, h * 0.72);
      glow.addColorStop(0, 'rgba(96, 68, 190, 0.35)');
      glow.addColorStop(0.55, 'rgba(36, 112, 140, 0.16)');
      glow.addColorStop(1, 'rgba(0, 0, 0, 0)');
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, w, h);
      var t2 = state.time;
      for (var st = 0; st < stars.length; st++) {
        var sp = stars[st];
        var twk = 0.55 + 0.45 * Math.sin(t2 * 1.1 + sp[3] * 20.0);
        ctx.fillStyle = 'rgba(200, 224, 255, ' + (sp[2] * twk * 0.75).toFixed(3) + ')';
        ctx.fillRect(sp[0] * w, sp[1] * h, sp[2], sp[2]);
      }
    }

    function resize(w, h) {
      ctx = canvas.getContext('2d', { alpha: false }) || ctx;
    }

    function render() {
      var w = canvas.width;
      var h = canvas.height;
      if (!w || !h) return;
      var r = qualityRank(state.quality);
      ensureGrid(r);
      var g = gridCache;
      var n = g.n;
      var side = g.side;
      var t = state.time;
      var v = waveView(kit, state, w / h, false);
      var vp = v.viewProj;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = 1;

      paintSky(w, h);

      var i, j, idx;
      for (j = 0; j < side; j++) {
        for (i = 0; i < side; i++) {
          idx = j * side + i;
          var x = (i / n * 2 - 1) * WAVE_HALF;
          var z = (j / n * 2 - 1) * WAVE_HALF;
          var hh = waveHeightJS(x, z, t);
          g.hs[idx] = hh;
          var c = projectPoint(vp, x, hh, z);
          if (c.w <= 0.01) { g.ok[idx] = 0; continue; }
          g.ok[idx] = 1;
          g.sx[idx] = (c.x / c.w * 0.5 + 0.5) * w;
          g.sy[idx] = (1 - (c.y / c.w * 0.5 + 0.5)) * h;
          g.sw[idx] = c.w;
        }
      }

      /* Sort cells back-to-front (larger clip w is farther away). */
      for (var ci = 0; ci < g.cells.length; ci++) {
        var cell = g.cells[ci];
        g.depth[ci] = (g.sw[cell[0]] + g.sw[cell[1]] + g.sw[cell[2]] + g.sw[cell[3]]) * 0.25;
      }
      g.order.sort(function (a, b) { return g.depth[b] - g.depth[a]; });

      var wire = state.wireMix;
      for (var oi = 0; oi < g.order.length; oi++) {
        var cc = g.cells[g.order[oi]];
        var a0 = cc[0], b0 = cc[1], c0 = cc[2], d0 = cc[3];
        if (!g.ok[a0] || !g.ok[b0] || !g.ok[c0] || !g.ok[d0]) continue;
        var avgY = (g.hs[a0] + g.hs[b0] + g.hs[c0] + g.hs[d0]) * 0.25;
        var pi = Math.max(0, Math.min(63, Math.floor((avgY + 0.8) / 1.7 * 63)));
        ctx.beginPath();
        ctx.moveTo(g.sx[a0], g.sy[a0]);
        ctx.lineTo(g.sx[b0], g.sy[b0]);
        ctx.lineTo(g.sx[c0], g.sy[c0]);
        ctx.lineTo(g.sx[d0], g.sy[d0]);
        ctx.closePath();
        ctx.fillStyle = palette[pi];
        ctx.globalAlpha = 1;
        ctx.fill();
      }

      /* Additive wire lattice: one path per colour bucket. */
      ctx.globalCompositeOperation = 'lighter';
      var paths = [new Path2D(), new Path2D(), new Path2D()];
      var colors = ['rgba(82, 200, 255, 0.55)', 'rgba(110, 242, 182, 0.6)', 'rgba(182, 156, 255, 0.55)'];
      for (j = 0; j <= n; j++) {
        for (i = 0; i < n; i++) {
          idx = j * side + i;
          var i2 = idx + 1;
          if (!g.ok[idx] || !g.ok[i2]) continue;
          var bucket = (j + i) % 3;
          paths[bucket].moveTo(g.sx[idx], g.sy[idx]);
          paths[bucket].lineTo(g.sx[i2], g.sy[i2]);
        }
      }
      for (j = 0; j < n; j++) {
        for (i = 0; i <= n; i++) {
          idx = j * side + i;
          var i3 = idx + side;
          if (!g.ok[idx] || !g.ok[i3]) continue;
          var bucket2 = (j + i + 2) % 3;
          paths[bucket2].moveTo(g.sx[idx], g.sy[idx]);
          paths[bucket2].lineTo(g.sx[i3], g.sy[i3]);
        }
      }
      ctx.lineWidth = 0.9;
      ctx.globalAlpha = 0.35 + 0.55 * wire;
      for (var pi2 = 0; pi2 < 3; pi2++) {
        ctx.strokeStyle = colors[pi2];
        ctx.stroke(paths[pi2]);
      }
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = 'source-over';
    }

    function dispose() {
      gridCache = null;
      ctx = null;
    }

    return { kind: '2d', detail: 'Canvas 2D', resize: resize, render: render, dispose: dispose };
  }

  /* ========================================================================
     3. PARTICLE VORTEX — shared instance data
     ======================================================================== */

  function galaxyView(kit, state, aspect, zeroToOne) {
    return orbitView(kit, state, aspect, zeroToOne, FOV_GALAXY, 9.8, 0.0);
  }

  function buildGalaxyInstances(count) {
    var rng = apiMulberry32(0x47414c58);
    var data = new Float32Array(count * 8);
    var k = 0;
    var i;
    /* a few large soft glows make the core glow without a separate pass */
    var coreSizes = [132, 74, 42, 22];
    var coreBright = [0.078, 0.12, 0.17, 0.24];
    for (i = 0; i < count; i++) {
      var r, theta, y, size, bright, phase;
      if (i < coreSizes.length) {
        r = 0.02 + 0.012 * i;
        theta = i * 1.9;
        y = 0;
        size = coreSizes[i];
        bright = coreBright[i];
        phase = i * 0.37;
      } else {
        var u = rng();
        r = 0.18 + Math.pow(u, 1.35) * 4.9;
        var dust = rng() < 0.24;
        var arm = i % 3;
        theta = dust ? rng() * TAU : arm * TAU / 3 + r * 0.92 + (rng() - 0.5) * (0.50 + r * 0.12);
        y = (rng() - 0.5) * (0.16 + 0.9 * Math.exp(-r * 0.8));
        size = 1.05 + Math.pow(rng(), 2) * 2.5 + 2.4 * Math.exp(-r * 1.25);
        if (dust) size *= 0.8;
        bright = (dust ? 0.28 : 0.52) + 0.42 * Math.exp(-r * 0.9) + 0.20 * rng();
        phase = rng();
      }
      data[k++] = r;
      data[k++] = theta;
      data[k++] = y;
      data[k++] = size;
      data[k++] = bright;
      data[k++] = phase;
      data[k++] = i % 3;
      data[k++] = 0;
    }
    return data;
  }

  /* scene.js exposes mulberry32 through api.kit; this indirection keeps the
     generator usable in tests that build instances without a renderer. */
  var apiMulberry32 = function (seed) {
    var s = seed >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) | 0;
      var t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };

  /* ========================================================================
     4. PARTICLE VORTEX — WGSL
     ======================================================================== */

  var GALAXY_WGSL = [
    'struct GalaxyU {',
    '  viewProj: mat4x4<f32>,',
    '  camera: vec4<f32>,',
    '  viewport: vec4<f32>,',
    '  params: vec4<f32>,',
    '};',
    '@group(0) @binding(0) var<uniform> U: GalaxyU;',
    '',
    'fn hash21(p: vec2<f32>) -> f32 {',
    '  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);',
    '}',
    '',
    '/* ---------- sky: deep-space gradient, violet band, stars ---------- */',
    fsTriWgsl('Sky'),
    '@fragment fn fsSky(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {',
    '  let res = U.viewport.xy;',
    '  var p = (pos.xy / res) * 2.0 - vec2<f32>(1.0);',
    '  p.y = -p.y;',
    '  let aspect = res.x / res.y;',
    '  let t = U.camera.w;',
    '  let q = vec2<f32>(p.x * aspect, p.y);',
    '  let rr = length(q);',
    '  var col = mix(vec3<f32>(0.012, 0.016, 0.045), vec3<f32>(0.003, 0.005, 0.015), smoothstep(0.0, 1.3, rr));',
    '  col = col + vec3<f32>(0.20, 0.48, 0.85) * 0.12 * exp(-rr * rr * 2.2);',
    '  let band = p.y + 0.10;',
    '  col = col + vec3<f32>(0.48, 0.38, 0.85) * 0.10 * exp(-band * band * 4.84) * (0.7 + 0.3 * sin(p.x * 2.0 + t * 0.17));',
    '  let gp = q * 130.0;',
    '  let cell = floor(gp);',
    '  let h = hash21(cell);',
    '  let h2 = hash21(cell + vec2<f32>(37.0, 11.0));',
    '  let star = (1.0 - smoothstep(0.0, 0.14, length(fract(gp) - vec2<f32>(0.5)))) * step(0.982, h) * (0.5 + 0.5 * sin(t * 1.3 + h2 * 40.0));',
    '  col = col + vec3<f32>(0.72, 0.86, 1.0) * star * 0.9;',
    '  let vig = length(vec2<f32>(p.x * 0.78, p.y * 0.92));',
    '  col = col * (1.0 - 0.42 * smoothstep(0.35, 1.3, vig));',
    '  return vec4<f32>(col, 1.0);',
    '}',
    '',
    '/* ---------- additive spiral sprites ---------- */',
    'struct ParticleIn {',
    '  @location(0) angle: vec4<f32>,',
    '  @location(1) tint: vec4<f32>,',
    '};',
    'struct ParticleOut {',
    '  @builtin(position) pos: vec4<f32>,',
    '  @location(0) uv: vec2<f32>,',
    '  @location(1) color: vec3<f32>,',
    '};',
    '@vertex fn vsParticle(@location(2) corner: vec2<f32>, inst: ParticleIn) -> ParticleOut {',
    '  let t = U.camera.w;',
    '  let r0 = inst.angle.x;',
    '  let theta0 = inst.angle.y;',
    '  let y0 = inst.angle.z;',
    '  let size = inst.angle.w;',
    '  let bright = inst.tint.x;',
    '  let phase = inst.tint.y;',
    '  let speed = 0.42 * (0.40 + 0.85 / (0.55 + r0 * 0.55));',
    '  let theta = theta0 + t * speed;',
    '  let r = r0 + 0.06 * sin(t * 0.65 + phase * 6.2831853 + r0 * 1.4);',
    '  let y = y0 + 0.05 * sin(t * 0.9 + phase * 6.2831853 + r0 * 2.0);',
    '  let world = vec3<f32>(cos(theta) * r, y, sin(theta) * r);',
    '  let clip = U.viewProj * vec4<f32>(world, 1.0);',
    '  let sizePx = size * U.viewport.z;',
    '  var o: ParticleOut;',
    '  o.pos = vec4<f32>(clip.xy + corner * vec2<f32>(2.0 / U.viewport.x, 2.0 / U.viewport.y) * sizePx * clip.w, clip.z, clip.w);',
    '  o.uv = corner;',
    '  let warm = vec3<f32>(1.0, 0.84, 0.58);',
    '  let mint = vec3<f32>(0.43, 0.95, 0.71);',
    '  let cyan = vec3<f32>(0.32, 0.78, 1.0);',
    '  let violet = vec3<f32>(0.72, 0.62, 1.0);',
    '  var col = mix(warm, mint, smoothstep(0.15, 1.2, r));',
    '  col = mix(col, cyan, smoothstep(0.9, 2.6, r));',
    '  col = mix(col, violet, smoothstep(2.4, 4.8, r));',
    '  let tw = 0.68 + 0.32 * sin(t * 1.7 + phase * 6.2831853);',
    '  o.color = col * bright * tw;',
    '  return o;',
    '}',
    '@fragment fn fsParticle(i: ParticleOut) -> @location(0) vec4<f32> {',
    '  let d2 = dot(i.uv, i.uv);',
    '  if (d2 > 1.0) { discard; }',
    '  let a = clamp(exp(-d2 * 4.2) - 0.015, 0.0, 1.0) * 0.8 + exp(-d2 * 24.0) * 0.8;',
    '  return vec4<f32>(i.color * a, 1.0);',
    '}'
  ].join('\n');

  var GALAXY_SKY_GLSL_FS = [
    '#version 300 es',
    'precision highp float;',
    'uniform vec2 uRes;',
    'uniform float uTime;',
    'out vec4 outColor;',
    glslStarField('hash21'),
    'void main() {',
    '  vec2 p = (gl_FragCoord.xy / uRes) * 2.0 - 1.0;',
    '  float aspect = uRes.x / uRes.y;',
    '  vec2 q = vec2(p.x * aspect, p.y);',
    '  float t = uTime;',
    '  float rr = length(q);',
    '  vec3 col = mix(vec3(0.012, 0.016, 0.045), vec3(0.003, 0.005, 0.015), smoothstep(0.0, 1.3, rr));',
    '  col += vec3(0.20, 0.48, 0.85) * 0.12 * exp(-rr * rr * 2.2);',
    '  float band = p.y + 0.10;',
    '  col += vec3(0.48, 0.38, 0.85) * 0.10 * exp(-band * band * 4.84) * (0.7 + 0.3 * sin(p.x * 2.0 + t * 0.17));',
    '  vec2 gp = q * 130.0;',
    '  vec2 cell = floor(gp);',
    '  float h = hash21(cell);',
    '  float h2 = hash21(cell + vec2(37.0, 11.0));',
    '  float star = (1.0 - smoothstep(0.0, 0.14, length(fract(gp) - 0.5))) * step(0.982, h) * (0.5 + 0.5 * sin(t * 1.3 + h2 * 40.0));',
    '  col += vec3(0.72, 0.86, 1.0) * star * 0.9;',
    '  float vig = length(vec2(p.x * 0.78, p.y * 0.92));',
    '  col *= 1.0 - 0.42 * smoothstep(0.35, 1.3, vig);',
    '  outColor = vec4(col, 1.0);',
    '}'
  ].join('\n');

  var GALAXY_PARTICLE_GLSL_VS = [
    '#version 300 es',
    'precision highp float;',
    'layout(location=0) in vec2 aCorner;',
    'layout(location=1) in vec4 aAngle;',
    'layout(location=2) in vec4 aTint;',
    'uniform mat4 uViewProj;',
    'uniform vec3 uViewport;',
    'uniform float uTime;',
    'out vec2 vUv;',
    'out vec3 vColor;',
    'void main() {',
    '  float t = uTime;',
    '  float r0 = aAngle.x;',
    '  float theta0 = aAngle.y;',
    '  float y0 = aAngle.z;',
    '  float size = aAngle.w;',
    '  float bright = aTint.x;',
    '  float phase = aTint.y;',
    '  float speed = 0.42 * (0.40 + 0.85 / (0.55 + r0 * 0.55));',
    '  float theta = theta0 + t * speed;',
    '  float r = r0 + 0.06 * sin(t * 0.65 + phase * 6.2831853 + r0 * 1.4);',
    '  float y = y0 + 0.05 * sin(t * 0.9 + phase * 6.2831853 + r0 * 2.0);',
    '  vec3 world = vec3(cos(theta) * r, y, sin(theta) * r);',
    '  vec4 clip = uViewProj * vec4(world, 1.0);',
    '  float sizePx = size * uViewport.z;',
    '  gl_Position = vec4(clip.xy + aCorner * vec2(2.0 / uViewport.x, 2.0 / uViewport.y) * sizePx * clip.w, clip.z, clip.w);',
    '  vUv = aCorner;',
    '  vec3 warm = vec3(1.0, 0.84, 0.58);',
    '  vec3 mint = vec3(0.43, 0.95, 0.71);',
    '  vec3 cyan = vec3(0.32, 0.78, 1.0);',
    '  vec3 violet = vec3(0.72, 0.62, 1.0);',
    '  vec3 col = mix(warm, mint, smoothstep(0.15, 1.2, r));',
    '  col = mix(col, cyan, smoothstep(0.9, 2.6, r));',
    '  col = mix(col, violet, smoothstep(2.4, 4.8, r));',
    '  float tw = 0.68 + 0.32 * sin(t * 1.7 + phase * 6.2831853);',
    '  vColor = col * bright * tw;',
    '}'
  ].join('\n');

  var GALAXY_PARTICLE_GLSL_FS = [
    '#version 300 es',
    'precision highp float;',
    'in vec2 vUv;',
    'in vec3 vColor;',
    'out vec4 outColor;',
    'void main() {',
    '  float d2 = dot(vUv, vUv);',
    '  if (d2 > 1.0) discard;',
    '  float a = clamp(exp(-d2 * 4.2) - 0.015, 0.0, 1.0) * 0.8 + exp(-d2 * 24.0) * 0.8;',
    '  outColor = vec4(vColor * a, 1.0);',
    '}'
  ].join('\n');

  var QUAD_CORNERS = new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]);

  /* ---- galaxy / WebGL2 ---- */

  function createGalaxyWebGL2(canvas, state, api) {
    var kit = api.kit;
    var gl = webgl2Context(canvas);
    if (!gl) return null;

    var skyProg = makeGLProgram(gl, FS_TRI_GLSL_VS, GALAXY_SKY_GLSL_FS, ['uRes', 'uTime']);
    var particleProg = makeGLProgram(gl, GALAXY_PARTICLE_GLSL_VS, GALAXY_PARTICLE_GLSL_FS, ['uViewProj', 'uViewport', 'uTime']);
    var emptyVao = makeEmptyVao(gl);

    var cornerVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, cornerVbo);
    gl.bufferData(gl.ARRAY_BUFFER, QUAD_CORNERS, gl.STATIC_DRAW);
    var instVbo = gl.createBuffer();
    var instVao = gl.createVertexArray();
    gl.bindVertexArray(instVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, cornerVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, instVbo);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 32, 16);
    gl.vertexAttribDivisor(2, 1);
    gl.bindVertexArray(null);

    var instRank = -1;
    var instCount = 0;
    var disposed = false;

    function ensureInstances(rank) {
      if (instRank === rank) return;
      var count = GALAXY_COUNT[rank];
      var data = buildGalaxyInstances(count);
      gl.bindBuffer(gl.ARRAY_BUFFER, instVbo);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      instRank = rank;
      instCount = count;
    }

    function resize(w, h) {
      gl.viewport(0, 0, w, h);
    }

    function render() {
      if (disposed) return;
      var w = canvas.width;
      var h = canvas.height;
      if (!w || !h) return;
      var rank = qualityRank(state.quality);
      ensureInstances(rank);
      var t = state.time;
      var v = galaxyView(kit, state, w / h, false);
      gl.viewport(0, 0, w, h);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.CULL_FACE);
      gl.depthMask(false);
      gl.disable(gl.BLEND);
      gl.clearColor(0.006, 0.008, 0.022, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      gl.useProgram(skyProg.program);
      gl.uniform2f(skyProg.u.uRes, w, h);
      gl.uniform1f(skyProg.u.uTime, t);
      gl.bindVertexArray(emptyVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      gl.enable(gl.BLEND);
      gl.blendEquation(gl.FUNC_ADD);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.useProgram(particleProg.program);
      gl.uniformMatrix4fv(particleProg.u.uViewProj, false, v.viewProj);
      gl.uniform3f(particleProg.u.uViewport, w, h, state.dpr || 1);
      gl.uniform1f(particleProg.u.uTime, t);
      gl.bindVertexArray(instVao);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, instCount);
      gl.bindVertexArray(null);
      gl.disable(gl.BLEND);
      gl.depthMask(true);
    }

    function dispose() {
      if (disposed) return;
      disposed = true;
      try {
        gl.deleteVertexArray(instVao);
        gl.deleteVertexArray(emptyVao);
        gl.deleteBuffer(cornerVbo);
        gl.deleteBuffer(instVbo);
        gl.deleteProgram(skyProg.program);
        gl.deleteProgram(particleProg.program);
      } catch (e) { /* context may already be gone */ }
    }

    return { kind: 'webgl2', detail: webgl2Detail(gl), resize: resize, render: render, dispose: dispose };
  }

  /* ---- galaxy / WebGPU ---- */

  async function createGalaxyWebGPU(canvas, state, api) {
    if (!navigator.gpu) return null;
    var kit = api.kit;
    var adapter = null;
    try { adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); } catch (e) { adapter = null; }
    if (!adapter) { try { adapter = await navigator.gpu.requestAdapter(); } catch (e) { adapter = null; } }
    if (!adapter) return null;
    var device = null;
    try { device = await adapter.requestDevice(); } catch (e) { return null; }
    var format = navigator.gpu.getPreferredCanvasFormat();
    var detail = '';
    try {
      var info = adapter.info || {};
      detail = [info.vendor, info.architecture, info.device, info.description].filter(function (s) { return s; }).join(' · ');
    } catch (e) { detail = ''; }

    try {
      var module = device.createShaderModule({ code: GALAXY_WGSL });
      if (module.getCompilationInfo) {
        var comp = await module.getCompilationInfo();
        var messages = comp.messages || [];
        for (var mi = 0; mi < messages.length; mi++) {
          if (messages[mi].type === 'error') throw new Error('WGSL ' + (messages[mi].lineNum || '?') + ': ' + messages[mi].message);
        }
      }
      device.pushErrorScope('validation');
      var layout = device.createBindGroupLayout({
        entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }]
      });
      var pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
      var additiveBlend = {
        color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }
      };
      var skyPipeline = device.createRenderPipeline({
        layout: pipelineLayout,
        vertex: { module: module, entryPoint: 'vsSky' },
        fragment: { module: module, entryPoint: 'fsSky', targets: [{ format: format }] },
        primitive: { topology: 'triangle-list' }
      });
      var particlePipeline = device.createRenderPipeline({
        layout: pipelineLayout,
        vertex: {
          module: module,
          entryPoint: 'vsParticle',
          buffers: [
            { arrayStride: 8, stepMode: 'vertex', attributes: [{ shaderLocation: 2, offset: 0, format: 'float32x2' }] },
            {
              arrayStride: 32,
              stepMode: 'instance',
              attributes: [
                { shaderLocation: 0, offset: 0, format: 'float32x4' },
                { shaderLocation: 1, offset: 16, format: 'float32x4' }
              ]
            }
          ]
        },
        fragment: { module: module, entryPoint: 'fsParticle', targets: [{ format: format, blend: additiveBlend }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' }
      });
      var uniformBuffer = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      var bindGroup = device.createBindGroup({ layout: layout, entries: [{ binding: 0, resource: { buffer: uniformBuffer, size: 128 } }] });
      var cornerBuffer = device.createBuffer({ size: QUAD_CORNERS.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(cornerBuffer, 0, QUAD_CORNERS);
      var scopeError = await device.popErrorScope();
      if (scopeError) throw new Error('WebGPU validation: ' + scopeError.message);

      var context = canvas.getContext('webgpu');
      if (!context) { device.destroy(); return null; }
      context.configure({ device: device, format: format, alphaMode: 'opaque' });

      var instRank = -1;
      var instBuffer = null;
      var instCount = 0;
      var disposed = false;
      var uniformScratch = new Float32Array(32);

      function ensureInstances(rank) {
        if (instRank === rank && instBuffer) return;
        if (instBuffer) instBuffer.destroy();
        var data = buildGalaxyInstances(GALAXY_COUNT[rank]);
        instBuffer = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(instBuffer, 0, data);
        instRank = rank;
        instCount = GALAXY_COUNT[rank];
      }

      function resize(w, h) {
        if (disposed) return;
        try { context.configure({ device: device, format: format, alphaMode: 'opaque' }); } catch (e) { /* fallback on next frame */ }
      }

      function render() {
        if (disposed) return;
        var w = canvas.width;
        var h = canvas.height;
        if (!w || !h) return;
        var rank = qualityRank(state.quality);
        ensureInstances(rank);
        var t = state.time;
        var v = galaxyView(kit, state, w / h, true);
        var o = uniformScratch;
        o.set(v.viewProj, 0);
        o[16] = v.eye[0]; o[17] = v.eye[1]; o[18] = v.eye[2]; o[19] = t;
        o[20] = w; o[21] = h; o[22] = state.dpr || 1; o[23] = w / h;
        o[24] = t; o[25] = rank; o[26] = 0; o[27] = 0;
        device.queue.writeBuffer(uniformBuffer, 0, o);

        var encoder = device.createCommandEncoder();
        var pass = encoder.beginRenderPass({
          colorAttachments: [{
            view: context.getCurrentTexture().createView(),
            clearValue: { r: 0.006, g: 0.008, b: 0.022, a: 1.0 },
            loadOp: 'clear',
            storeOp: 'store'
          }]
        });
        pass.setBindGroup(0, bindGroup);
        pass.setPipeline(skyPipeline);
        pass.draw(3);
        pass.setPipeline(particlePipeline);
        pass.setVertexBuffer(0, cornerBuffer);
        pass.setVertexBuffer(1, instBuffer);
        pass.draw(6, instCount);
        pass.end();
        device.queue.submit([encoder.finish()]);
      }

      function dispose() {
        if (disposed) return;
        disposed = true;
        try {
          if (instBuffer) instBuffer.destroy();
          cornerBuffer.destroy();
          uniformBuffer.destroy();
          device.destroy();
        } catch (e) { /* best effort */ }
      }

      var lostReported = false;
      if (device.lost && device.lost.then) {
        device.lost.then(function (info) {
          if (disposed || lostReported) return;
          lostReported = true;
          if (api.onFatal) api.onFatal(new Error('WebGPU device lost: ' + ((info && info.message) || 'unknown')));
        });
      }

      resize(canvas.width, canvas.height);
      return { kind: 'webgpu', detail: detail || 'WebGPU', resize: resize, render: render, dispose: dispose };
    } catch (err) {
      try { device.destroy(); } catch (e) { /* ignore */ }
      throw err;
    }
  }

  /* ---- galaxy / Canvas 2D ---- */

  function createGalaxyCanvas2D(canvas, state, api) {
    var kit = api.kit;
    var ctx = null;
    try { ctx = canvas.getContext('2d', { alpha: false }); } catch (e) { ctx = null; }
    if (!ctx) return null;

    var spriteSize = 32;
    var sprites = [];
    var spriteColors = [
      [255, 224, 166],
      [138, 244, 200],
      [106, 202, 255],
      [190, 166, 255]
    ];
    for (var si = 0; si < spriteColors.length; si++) {
      var sc = document.createElement('canvas');
      sc.width = spriteSize;
      sc.height = spriteSize;
      var sctx = sc.getContext('2d');
      var gr = sctx.createRadialGradient(16, 16, 0, 16, 16, 16);
      var col = spriteColors[si];
      gr.addColorStop(0, 'rgba(255, 255, 255, 1)');
      gr.addColorStop(0.16, 'rgba(' + col[0] + ',' + col[1] + ',' + col[2] + ', 0.92)');
      gr.addColorStop(0.4, 'rgba(' + col[0] + ',' + col[1] + ',' + col[2] + ', 0.32)');
      gr.addColorStop(0.62, 'rgba(' + col[0] + ',' + col[1] + ',' + col[2] + ', 0)');
      gr.addColorStop(1, 'rgba(' + col[0] + ',' + col[1] + ',' + col[2] + ', 0)');
      sctx.fillStyle = gr;
      sctx.fillRect(0, 0, spriteSize, spriteSize);
      sprites.push(sc);
    }

    var instRank = -1;
    var instData = null;
    var instCount = 0;

    function ensureInstances(rank) {
      if (instRank === rank) return;
      instCount = GALAXY_COUNT_2D[rank];
      instData = buildGalaxyInstances(instCount);
      instRank = rank;
    }

    function resize(w, h) {
      ctx = canvas.getContext('2d', { alpha: false }) || ctx;
    }

    function paintSky(w, h) {
      var g = ctx.createLinearGradient(0, 0, 0, h);
      g.addColorStop(0, '#04060f');
      g.addColorStop(0.55, '#080a20');
      g.addColorStop(1, '#03040b');
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
      var glow = ctx.createRadialGradient(w * 0.5, h * 0.5, 0, w * 0.5, h * 0.5, h * 0.75);
      glow.addColorStop(0, 'rgba(64, 112, 190, 0.22)');
      glow.addColorStop(0.5, 'rgba(72, 56, 150, 0.12)');
      glow.addColorStop(1, 'rgba(0, 0, 0, 0)');
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, w, h);
    }

    function render() {
      var w = canvas.width;
      var h = canvas.height;
      if (!w || !h) return;
      var rank = qualityRank(state.quality);
      ensureInstances(rank);
      var t = state.time;
      var v = galaxyView(kit, state, w / h, false);
      var vp = v.viewProj;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = 1;
      paintSky(w, h);
      ctx.globalCompositeOperation = 'lighter';
      var dpr = state.dpr || 1;
      var data = instData;
      for (var i = 0; i < instCount; i++) {
        var o = i * 8;
        var r0 = data[o];
        var theta0 = data[o + 1];
        var y0 = data[o + 2];
        var size = data[o + 3];
        var bright = data[o + 4];
        var phase = data[o + 5];
        var speed = 0.42 * (0.40 + 0.85 / (0.55 + r0 * 0.55));
        var theta = theta0 + t * speed;
        var r = r0 + 0.06 * Math.sin(t * 0.65 + phase * TAU + r0 * 1.4);
        var y = y0 + 0.05 * Math.sin(t * 0.9 + phase * TAU + r0 * 2.0);
        var c = projectPoint(vp, Math.cos(theta) * r, y, Math.sin(theta) * r);
        if (c.w <= 0.01) continue;
        var sx = (c.x / c.w * 0.5 + 0.5) * w;
        var sy = (1 - (c.y / c.w * 0.5 + 0.5)) * h;
        var tw = 0.68 + 0.32 * Math.sin(t * 1.7 + phase * TAU);
        var alpha = bright * tw * 0.72;
        if (alpha > 1) alpha = 1;
        if (alpha < 0.012) continue;
        var sprite = sprites[r < 0.8 ? 0 : r < 1.7 ? 1 : r < 3.2 ? 2 : 3];
        var d = size * dpr * 3.4;
        ctx.globalAlpha = alpha;
        ctx.drawImage(sprite, sx - d * 0.5, sy - d * 0.5, d, d);
      }
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = 'source-over';
    }

    function dispose() {
      instData = null;
      sprites = [];
      ctx = null;
    }

    return { kind: '2d', detail: 'Canvas 2D', resize: resize, render: render, dispose: dispose };
  }

  /* ========================================================================
     5. FRACTAL PLASMA — WGSL
     ======================================================================== */

  var PLASMA_WGSL = [
    'struct PlasmaU {',
    '  viewport: vec4<f32>,',
    '  params: vec4<f32>,',
    '};',
    '@group(0) @binding(0) var<uniform> U: PlasmaU;',
    '',
    'fn plasmaPalette(band: f32) -> vec3<f32> {',
    '  let violet = vec3<f32>(0.42, 0.25, 0.92);',
    '  let cyan = vec3<f32>(0.18, 0.58, 1.0);',
    '  let mint = vec3<f32>(0.36, 0.88, 0.68);',
    '  let amber = vec3<f32>(1.0, 0.74, 0.42);',
    '  var c = mix(vec3<f32>(0.02, 0.03, 0.09), violet, smoothstep(0.0, 0.35, band));',
    '  c = mix(c, cyan, smoothstep(0.30, 0.52, band));',
    '  c = mix(c, mint, smoothstep(0.52, 0.74, band));',
    '  c = mix(c, amber, smoothstep(0.78, 0.98, band));',
    '  return c;',
    '}',
    '',
    fsTriWgsl('Fs'),
    '@fragment fn fsPlasma(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {',
    '  let res = U.viewport.xy;',
    '  let t = U.viewport.z;',
    '  var p = (pos.xy - 0.5 * res) / res.y;',
    '  let ca = cos(t * 0.04);',
    '  let sa = sin(t * 0.04);',
    '  p = vec2<f32>(p.x * ca - p.y * sa, p.x * sa + p.y * ca);',
    '  let zoom = 2.55 + 0.30 * sin(t * 0.07);',
    '  var z = p * zoom;',
    '  let c = vec2<f32>(-0.745, 0.186) + (U.params.xy - vec2<f32>(0.26, 0.13)) * 0.42 + 0.028 * vec2<f32>(cos(t * 0.13), sin(t * 0.17));',
    '  var trap = 1.0e9;',
    '  var trap2 = 0.0;',
    '  var r2 = 0.0;',
    '  var i = 0.0;',
    '  var escaped = false;',
    '  let n = i32(U.params.z);',
    '  for (var k = 0; k < n; k = k + 1) {',
    '    z = vec2<f32>(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c;',
    '    r2 = dot(z, z);',
    '    trap = min(trap, abs(z.x * z.y));',
    '    trap2 = trap2 + 1.0 / (1.0 + r2 * 12.0);',
    '    i = f32(k);',
    '    if (r2 > 64.0) { escaped = true; break; }',
    '  }',
    '  var col = vec3<f32>(0.0);',
    '  if (!escaped) {',
    '    let w = trap2;',
    '    col = vec3<f32>(0.012, 0.016, 0.050);',
    '    col = col + vec3<f32>(0.30, 0.22, 0.75) * 0.26 * smoothstep(0.0, 8.0, w) * (0.7 + 0.3 * sin(t * 0.5));',
    '    col = col + vec3<f32>(0.10, 0.35, 0.45) * 0.14 * (0.5 + 0.5 * sin(w * 1.4 - t * 0.8));',
    '  } else {',
    '    let mu = i + 1.0 - log2(log2(r2));',
    '    let s = clamp(mu / U.params.z, 0.0, 1.0);',
    '    let band = fract(mu * 0.045 + 0.5 + 0.08 * sin(t * 0.22));',
    '    col = plasmaPalette(band) * (0.28 + 0.72 * pow(s, 0.6));',
    '    col = col + vec3<f32>(0.75, 0.95, 1.0) * exp(-trap * 22.0) * 0.5;',
    '    col = col + vec3<f32>(0.30, 0.45, 1.0) * 0.24 * smoothstep(0.55, 1.0, s);',
    '  }',
    '  let vein = 0.5 + 0.5 * sin(p.x * 9.0 + sin(p.y * 7.0 + t * 0.35) * 2.0 + t * 0.5);',
    '  col = col + vec3<f32>(0.25, 0.55, 0.85) * 0.045 * vein * (0.6 + 0.4 * sin(t * 0.3 + p.y * 4.0));',
    '  col = col * (1.0 - 0.45 * smoothstep(0.35, 1.15, length(p * vec2<f32>(0.85, 1.0))));',
    '  col = col / (1.0 + col * 0.22);',
    '  return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);',
    '}'
  ].join('\n');

  var PLASMA_GLSL_FS = [
    '#version 300 es',
    'precision highp float;',
    'uniform vec2 uRes;',
    'uniform float uTime;',
    'uniform vec2 uParam;',
    'uniform float uIter;',
    'out vec4 outColor;',
    'vec3 plasmaPalette(float band) {',
    '  vec3 violet = vec3(0.42, 0.25, 0.92);',
    '  vec3 cyan = vec3(0.18, 0.58, 1.0);',
    '  vec3 mint = vec3(0.36, 0.88, 0.68);',
    '  vec3 amber = vec3(1.0, 0.74, 0.42);',
    '  vec3 c = mix(vec3(0.02, 0.03, 0.09), violet, smoothstep(0.0, 0.35, band));',
    '  c = mix(c, cyan, smoothstep(0.30, 0.52, band));',
    '  c = mix(c, mint, smoothstep(0.52, 0.74, band));',
    '  c = mix(c, amber, smoothstep(0.78, 0.98, band));',
    '  return c;',
    '}',
    'void main() {',
    '  float t = uTime;',
    '  vec2 p = (gl_FragCoord.xy - 0.5 * uRes) / uRes.y;',
    '  float ca = cos(t * 0.04), sa = sin(t * 0.04);',
    '  p = vec2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);',
    '  float zoom = 2.55 + 0.30 * sin(t * 0.07);',
    '  vec2 z = p * zoom;',
    '  vec2 c = vec2(-0.745, 0.186) + (uParam - vec2(0.26, 0.13)) * 0.42 + 0.028 * vec2(cos(t * 0.13), sin(t * 0.17));',
    '  float trap = 1.0e9;',
    '  float trap2 = 0.0;',
    '  float r2 = 0.0;',
    '  float i = 0.0;',
    '  bool escaped = false;',
    '  int n = int(uIter);',
    '  for (int k = 0; k < 128; k++) {',
    '    if (k >= n) break;',
    '    z = vec2(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c;',
    '    r2 = dot(z, z);',
    '    trap = min(trap, abs(z.x * z.y));',
    '    trap2 += 1.0 / (1.0 + r2 * 12.0);',
    '    i = float(k);',
    '    if (r2 > 64.0) { escaped = true; break; }',
    '  }',
    '  vec3 col;',
    '  if (!escaped) {',
    '    float w = trap2;',
    '    col = vec3(0.012, 0.016, 0.050);',
    '    col += vec3(0.30, 0.22, 0.75) * 0.26 * smoothstep(0.0, 8.0, w) * (0.7 + 0.3 * sin(t * 0.5));',
    '    col += vec3(0.10, 0.35, 0.45) * 0.14 * (0.5 + 0.5 * sin(w * 1.4 - t * 0.8));',
    '  } else {',
    '    float mu = i + 1.0 - log2(log2(r2));',
    '    float s = clamp(mu / uIter, 0.0, 1.0);',
    '    float band = fract(mu * 0.045 + 0.5 + 0.08 * sin(t * 0.22));',
    '    col = plasmaPalette(band) * (0.28 + 0.72 * pow(s, 0.6));',
    '    col += vec3(0.75, 0.95, 1.0) * exp(-trap * 22.0) * 0.5;',
    '    col += vec3(0.30, 0.45, 1.0) * 0.24 * smoothstep(0.55, 1.0, s);',
    '  }',
    '  float vein = 0.5 + 0.5 * sin(p.x * 9.0 + sin(p.y * 7.0 + t * 0.35) * 2.0 + t * 0.5);',
    '  col += vec3(0.25, 0.55, 0.85) * 0.045 * vein * (0.6 + 0.4 * sin(t * 0.3 + p.y * 4.0));',
    '  col *= 1.0 - 0.45 * smoothstep(0.35, 1.15, length(p * vec2(0.85, 1.0)));',
    '  col = col / (1.0 + col * 0.22);',
    '  outColor = vec4(clamp(col, 0.0, 1.0), 1.0);',
    '}'
  ].join('\n');

  /* ---- plasma / WebGL2 ---- */

  function createPlasmaWebGL2(canvas, state, api) {
    var gl = webgl2Context(canvas);
    if (!gl) return null;
    var prog = makeGLProgram(gl, FS_TRI_GLSL_VS, PLASMA_GLSL_FS, ['uRes', 'uTime', 'uParam', 'uIter']);
    var emptyVao = makeEmptyVao(gl);
    var disposed = false;

    function resize(w, h) {
      gl.viewport(0, 0, w, h);
    }

    function render() {
      if (disposed) return;
      var w = canvas.width;
      var h = canvas.height;
      if (!w || !h) return;
      var rank = qualityRank(state.quality);
      gl.viewport(0, 0, w, h);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      gl.disable(gl.CULL_FACE);
      gl.depthMask(false);
      gl.clearColor(0.008, 0.012, 0.03, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.useProgram(prog.program);
      gl.uniform2f(prog.u.uRes, w, h);
      gl.uniform1f(prog.u.uTime, state.time);
      gl.uniform2f(prog.u.uParam, state.yaw, state.pitch);
      gl.uniform1f(prog.u.uIter, PLASMA_ITER[rank]);
      gl.bindVertexArray(emptyVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
      gl.depthMask(true);
    }

    function dispose() {
      if (disposed) return;
      disposed = true;
      try {
        gl.deleteVertexArray(emptyVao);
        gl.deleteProgram(prog.program);
      } catch (e) { /* context may already be gone */ }
    }

    return { kind: 'webgl2', detail: webgl2Detail(gl), resize: resize, render: render, dispose: dispose };
  }

  /* ---- plasma / WebGPU ---- */

  async function createPlasmaWebGPU(canvas, state, api) {
    if (!navigator.gpu) return null;
    var adapter = null;
    try { adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); } catch (e) { adapter = null; }
    if (!adapter) { try { adapter = await navigator.gpu.requestAdapter(); } catch (e) { adapter = null; } }
    if (!adapter) return null;
    var device = null;
    try { device = await adapter.requestDevice(); } catch (e) { return null; }
    var format = navigator.gpu.getPreferredCanvasFormat();
    var detail = '';
    try {
      var info = adapter.info || {};
      detail = [info.vendor, info.architecture, info.device, info.description].filter(function (s) { return s; }).join(' · ');
    } catch (e) { detail = ''; }

    try {
      var module = device.createShaderModule({ code: PLASMA_WGSL });
      if (module.getCompilationInfo) {
        var comp = await module.getCompilationInfo();
        var messages = comp.messages || [];
        for (var mi = 0; mi < messages.length; mi++) {
          if (messages[mi].type === 'error') throw new Error('WGSL ' + (messages[mi].lineNum || '?') + ': ' + messages[mi].message);
        }
      }
      device.pushErrorScope('validation');
      var layout = device.createBindGroupLayout({
        entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }]
      });
      var pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
      var pipeline = device.createRenderPipeline({
        layout: pipelineLayout,
        vertex: { module: module, entryPoint: 'vsFs' },
        fragment: { module: module, entryPoint: 'fsPlasma', targets: [{ format: format }] },
        primitive: { topology: 'triangle-list' }
      });
      var uniformBuffer = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      var bindGroup = device.createBindGroup({ layout: layout, entries: [{ binding: 0, resource: { buffer: uniformBuffer, size: 64 } }] });
      var scopeError = await device.popErrorScope();
      if (scopeError) throw new Error('WebGPU validation: ' + scopeError.message);

      var context = canvas.getContext('webgpu');
      if (!context) { device.destroy(); return null; }
      context.configure({ device: device, format: format, alphaMode: 'opaque' });

      var disposed = false;
      var uniformScratch = new Float32Array(16);

      function resize(w, h) {
        if (disposed) return;
        try { context.configure({ device: device, format: format, alphaMode: 'opaque' }); } catch (e) { /* fallback next frame */ }
      }

      function render() {
        if (disposed) return;
        var w = canvas.width;
        var h = canvas.height;
        if (!w || !h) return;
        var rank = qualityRank(state.quality);
        var o = uniformScratch;
        o[0] = w; o[1] = h; o[2] = state.time; o[3] = 0;
        o[4] = state.yaw; o[5] = state.pitch; o[6] = PLASMA_ITER[rank]; o[7] = 0;
        o[8] = 0; o[9] = 0; o[10] = 0; o[11] = 0;
        device.queue.writeBuffer(uniformBuffer, 0, o);
        var encoder = device.createCommandEncoder();
        var pass = encoder.beginRenderPass({
          colorAttachments: [{
            view: context.getCurrentTexture().createView(),
            clearValue: { r: 0.008, g: 0.012, b: 0.03, a: 1.0 },
            loadOp: 'clear',
            storeOp: 'store'
          }]
        });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.draw(3);
        pass.end();
        device.queue.submit([encoder.finish()]);
      }

      function dispose() {
        if (disposed) return;
        disposed = true;
        try {
          uniformBuffer.destroy();
          device.destroy();
        } catch (e) { /* best effort */ }
      }

      var lostReported = false;
      if (device.lost && device.lost.then) {
        device.lost.then(function (info) {
          if (disposed || lostReported) return;
          lostReported = true;
          if (api.onFatal) api.onFatal(new Error('WebGPU device lost: ' + ((info && info.message) || 'unknown')));
        });
      }

      resize(canvas.width, canvas.height);
      return { kind: 'webgpu', detail: detail || 'WebGPU', resize: resize, render: render, dispose: dispose };
    } catch (err) {
      try { device.destroy(); } catch (e) { /* ignore */ }
      throw err;
    }
  }

  /* ---- plasma / Canvas 2D ---- */

  function mix3(a, b, t) {
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
  }

  function plasmaPaletteJS(band) {
    var violet = [0.42, 0.25, 0.92];
    var cyan = [0.18, 0.58, 1.0];
    var mint = [0.36, 0.88, 0.68];
    var amber = [1.0, 0.74, 0.42];
    var c = mix3([0.02, 0.03, 0.09], violet, smoothstep(0.0, 0.35, band));
    c = mix3(c, cyan, smoothstep(0.30, 0.52, band));
    c = mix3(c, mint, smoothstep(0.52, 0.74, band));
    c = mix3(c, amber, smoothstep(0.78, 0.98, band));
    return c;
  }

  function createPlasmaCanvas2D(canvas, state, api) {
    var ctx = null;
    try { ctx = canvas.getContext('2d', { alpha: false }); } catch (e) { ctx = null; }
    if (!ctx) return null;

    var field = document.createElement('canvas');
    var fctx = field.getContext('2d');
    var image = null;
    var fw = 0;
    var fh = 0;

    function ensureField(w, h) {
      var wantW = Math.max(104, Math.min(280, Math.round(w * 0.23)));
      var wantH = Math.max(54, Math.round(wantW * h / w));
      if (wantW === fw && wantH === fh && image) return;
      fw = wantW;
      fh = wantH;
      field.width = fw;
      field.height = fh;
      image = fctx.createImageData(fw, fh);
    }

    function resize(w, h) {
      ctx = canvas.getContext('2d', { alpha: false }) || ctx;
    }

    function render() {
      var w = canvas.width;
      var h = canvas.height;
      if (!w || !h) return;
      ensureField(w, h);
      var rank = qualityRank(state.quality);
      var iter = PLASMA_ITER_2D[rank];
      var t = state.time;
      var data = image.data;
      var ca = Math.cos(t * 0.04);
      var sa = Math.sin(t * 0.04);
      var zoom = 2.55 + 0.30 * Math.sin(t * 0.07);
      var cx = -0.745 + (state.yaw - 0.26) * 0.42 + 0.028 * Math.cos(t * 0.13);
      var cy = 0.186 + (state.pitch - 0.13) * 0.42 + 0.028 * Math.sin(t * 0.17);
      var px = 0;
      var x, y, k;
      for (y = 0; y < fh; y++) {
        for (x = 0; x < fw; x++) {
          var fx = (x + 0.5 - fw * 0.5) / fh;
          var fy = (fh * 0.5 - (y + 0.5)) / fh;
          var rx = fx * ca - fy * sa;
          var ry = fx * sa + fy * ca;
          var zx = rx * zoom;
          var zy = ry * zoom;
          var r2 = 0;
          var trap = 1e9;
          var trap2 = 0;
          var escaped = false;
          var last = 0;
          for (k = 0; k < iter; k++) {
            var nx = zx * zx - zy * zy + cx;
            zy = 2 * zx * zy + cy;
            zx = nx;
            r2 = zx * zx + zy * zy;
            var at = Math.abs(zx * zy);
            if (at < trap) trap = at;
            trap2 += 1 / (1 + r2 * 12);
            last = k;
            if (r2 > 64) { escaped = true; break; }
          }
          var cr, cg, cb;
          if (!escaped) {
            var ww = trap2;
            cr = 0.012 + 0.30 * 0.26 * smoothstep(0.0, 8.0, ww) * (0.7 + 0.3 * Math.sin(t * 0.5));
            cg = 0.016 + 0.22 * 0.26 * smoothstep(0.0, 8.0, ww) * (0.7 + 0.3 * Math.sin(t * 0.5)) +
                 0.10 * 0.14 * (0.5 + 0.5 * Math.sin(ww * 1.4 - t * 0.8));
            cb = 0.050 + 0.75 * 0.26 * smoothstep(0.0, 8.0, ww) * (0.7 + 0.3 * Math.sin(t * 0.5)) +
                 0.35 * 0.14 * (0.5 + 0.5 * Math.sin(ww * 1.4 - t * 0.8));
          } else {
            var mu = last + 1 - Math.log2(Math.log2(r2));
            var s = mu / iter;
            if (s < 0) s = 0;
            if (s > 1) s = 1;
            var band = fract(mu * 0.045 + 0.5 + 0.08 * Math.sin(t * 0.22));
            var pc = plasmaPaletteJS(band);
            var gain = 0.28 + 0.72 * Math.pow(s, 0.6);
            cr = pc[0] * gain;
            cg = pc[1] * gain;
            cb = pc[2] * gain;
            var fil = Math.exp(-trap * 22) * 0.5;
            cr += 0.75 * fil;
            cg += 0.95 * fil;
            cb += 1.0 * fil;
            var bound = 0.24 * smoothstep(0.55, 1.0, s);
            cr += 0.30 * bound;
            cg += 0.45 * bound;
            cb += 1.0 * bound;
          }
          var vein = 0.5 + 0.5 * Math.sin(rx * 9.0 + Math.sin(ry * 7.0 + t * 0.35) * 2.0 + t * 0.5);
          var vg = 0.045 * vein * (0.6 + 0.4 * Math.sin(t * 0.3 + ry * 4.0));
          cr += 0.25 * vg;
          cg += 0.55 * vg;
          cb += 0.85 * vg;
          var vig = 1.0 - 0.45 * smoothstep(0.35, 1.15, Math.sqrt(rx * rx * 0.7225 + ry * ry));
          cr *= vig;
          cg *= vig;
          cb *= vig;
          var ton = 1 + 0.22 * (cr * 0.3 + cg * 0.5 + cb * 0.2);
          cr /= ton; cg /= ton; cb /= ton;
          data[px++] = cr <= 0 ? 0 : cr >= 1 ? 255 : Math.round(cr * 255);
          data[px++] = cg <= 0 ? 0 : cg >= 1 ? 255 : Math.round(cg * 255);
          data[px++] = cb <= 0 ? 0 : cb >= 1 ? 255 : Math.round(cb * 255);
          data[px++] = 255;
        }
      }
      fctx.putImageData(image, 0, 0);
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = 1;
      ctx.imageSmoothingEnabled = true;
      try { ctx.imageSmoothingQuality = 'high'; } catch (e) { /* older browsers */ }
      ctx.drawImage(field, 0, 0, w, h);
    }

    function dispose() {
      image = null;
      ctx = null;
    }

    return { kind: '2d', detail: 'Canvas 2D', resize: resize, render: render, dispose: dispose };
  }

  /* ========================================================================
     6. Scene registry
     ======================================================================== */

  function orbitReadout(s) {
    return 'yaw ' + Math.round(s.yaw * 180 / Math.PI) + '° · pitch ' + Math.round(s.pitch * 180 / Math.PI) + '°';
  }

  window.RattleSceneDefs = {
    wave: {
      meta: {
        label: 'Wave grid',
        live: 'wave grid',
        aria: 'A live 3D render: an animated glowing wave-grid terrain — a flowing heightfield of mint, cyan and violet lattice lines over dark water. Drag, or use the arrow keys when focused, to orbit the camera.',
        yaw: 0.62,
        pitch: 0.50,
        pitchMin: 0.06,
        pitchMax: 0.92,
        wire: true,
        wgsl: 'WGSL · wave lattice',
        glsl: 'GLSL ES 3.00 · wave lattice',
        readout: orbitReadout
      },
      createWebGL2: createWaveWebGL2,
      createWebGPU: createWaveWebGPU,
      createCanvas2D: createWaveCanvas2D
    },
    galaxy: {
      meta: {
        label: 'Particle vortex',
        live: 'particle vortex',
        aria: 'A live 3D render: a spiral particle vortex of thousands of additive mint, cyan and violet particles turning around a warm glowing core. Drag, or use the arrow keys when focused, to orbit the camera.',
        yaw: 0.42,
        pitch: 0.52,
        pitchMin: 0.02,
        pitchMax: 1.02,
        wire: false,
        wgsl: 'WGSL · additive sprites',
        glsl: 'GLSL ES 3.00 · additive sprites',
        readout: orbitReadout
      },
      createWebGL2: createGalaxyWebGL2,
      createWebGPU: createGalaxyWebGPU,
      createCanvas2D: createGalaxyCanvas2D
    },
    plasma: {
      meta: {
        label: 'Fractal plasma',
        live: 'fractal plasma',
        aria: 'A live full-screen fractal plasma: an animated Julia set with mint, cyan, violet and amber filaments and flowing colour bands on a dark blue field. Drag, or use the arrow keys when focused, to steer the Julia parameter.',
        yaw: 0.26,
        pitch: 0.13,
        pitchMin: -0.6,
        pitchMax: 1.2,
        wire: false,
        wgsl: 'WGSL · Julia plasma',
        glsl: 'GLSL ES 3.00 · Julia plasma',
        readout: function (s) {
          var cx = -0.745 + (s.yaw - 0.26) * 0.42 + 0.028 * Math.cos(s.time * 0.13);
          var cy = 0.186 + (s.pitch - 0.13) * 0.42 + 0.028 * Math.sin(s.time * 0.17);
          return 'c ' + (cx < 0 ? '-' : '') + Math.abs(cx).toFixed(2) + (cy < 0 ? ' - ' : ' + ') + Math.abs(cy).toFixed(2) + 'i';
        }
      },
      createWebGL2: createPlasmaWebGL2,
      createWebGPU: createPlasmaWebGPU,
      createCanvas2D: createPlasmaCanvas2D
    }
  };
})();
